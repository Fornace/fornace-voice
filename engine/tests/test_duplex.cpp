// Verification of the Fornace Voice Duplex 80 ms tick loop.
//
//   test_duplex [--cpu|--gpu] [--dtype bf16|fp32] [--ticks N] [--no-c-abi]
//   (default: GPU, bf16 on the GPU and fp32 on the CPU, 12 ticks)
//
// What it measures:
//   1. PBFDAF linear AEC: echo-return-loss enhancement on a simulated
//      speaker -> room -> mic echo, and the near-end level change (must stay
//      inside 0.2 dB: the AEC is linear and never AGCs the capture).
//   2. Stateful 48 kHz <-> 44.1 kHz polyphase resampler: 100 consecutive 80 ms
//      ticks, exact 3840 -> 3528 sample mapping, and the boundary discontinuity
//      against one uninterrupted pass (a reset-per-tick control shows the metric
//      is sensitive to a phase reset).
//   2b. kappa_t against the duplex trainer's kappa_series.
//   3. Full duplex ticks from mic audio: AEC, kappa_t, streaming encoder, 4 causal
//      slots, all 6 behavioural heads, 5-step DiT, silence-prototype gate, KV ring
//      sink rotation and the rendered speaker block, checked for NaN/Inf.
//   3b. KV-ring compaction: every retained key must carry the rebased RoPE phase,
//       so a probe rotated at p and then by -drop equals a probe rotated at p-drop.
//   4. C ABI from mic PCM in to speaker PCM out, against an offline decode.
//   5. duplex_heads.safetensors loading: a missing or incomplete checkpoint fails
//      before the trunk load, and loaded tensors reach the decoded act, the
//      silence prototype, the slot path and the reflex override.
//
// Every stage is the production path: real trunk, flow DiT, heads, AudioVAE
// encoder and decoder, AEC and resamplers.

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <mlx/device.h>
#include <mlx/mlx.h>

#include "check.h"
#include "duplex/duplex.h"
#include "model/vae_decoder.h"
#include "model/vae_encoder.h"
#include "model/weights.h"
#include "fornace_voice_duplex.h"

namespace {

using test::check;

constexpr int kMicRate = 48000;
constexpr int kTickRate = 44100;
constexpr int kTickIn = 3840;   // 80 ms at 48 kHz
constexpr int kTickOut = 3528;  // 80 ms at 44.1 kHz
constexpr double kPi = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Deterministic signal generation
// ---------------------------------------------------------------------------

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
  uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(s >> 33);
  }
  float uniform() { return (next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

// Speech-like far-end: broadband excitation plus a voiced harmonic, two formant
// resonators, syllable envelope and short gaps.
std::vector<float> speech_like(int n, Rng& rng, double f0_hz = 175.0) {
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  double p1 = 0, p2 = 0, p3 = 0, p4 = 0, ph = 0;
  for (int i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / kMicRate;
    const double voiced = 0.55 + 0.45 * std::sin(2 * kPi * 1.3 * t);
    const double syl = std::max(0.0, std::sin(2 * kPi * 3.1 * t));
    const double gate = (std::fmod(t, 1.7) < 0.25) ? 0.0 : 1.0;
    const double src = 0.72 * rng.uniform() + 0.28 * std::sin(ph);
    ph += 2 * kPi * f0_hz * (1.0 + 0.08 * std::sin(2 * kPi * 0.6 * t)) / kMicRate;
    auto reson = [&](double& z1, double& z2, double r, double f) {
      const double w = 2 * kPi * f / kMicRate;
      const double y = src + 2 * r * std::cos(w) * z1 - r * r * z2;
      z2 = z1;
      z1 = y;
      return y;
    };
    const double y1 = reson(p1, p2, 0.96, 650.0);
    const double y2 = reson(p3, p4, 0.93, 1180.0);
    out[static_cast<size_t>(i)] = static_cast<float>((0.6 * y1 + 0.4 * y2) *
                                                     (0.4 + 0.6 * voiced) * syl * gate);
  }
  float peak = 1e-9f;
  for (float v : out) peak = std::max(peak, std::fabs(v));
  const float g = 0.5f / peak;
  for (auto& v : out) v *= g;
  return out;
}

std::vector<float> room_impulse(int len, int bulk_delay, double rt60_s, Rng& rng) {
  std::vector<float> h(static_cast<size_t>(len), 0.0f);
  const double decay = 6.9078 / (rt60_s * kMicRate);
  double energy = 0.0;
  for (int i = 0; i < len; ++i) {
    const float v = static_cast<float>(rng.uniform() * std::exp(-decay * i));
    h[static_cast<size_t>(i)] = v;
    energy += static_cast<double>(v) * v;
  }
  h[static_cast<size_t>(bulk_delay)] += 0.8f;
  const double norm = 1.0 / std::sqrt(energy + 0.64);
  for (auto& v : h) v = static_cast<float>(v * norm);
  return h;
}

std::vector<float> convolve(const std::vector<float>& x, const std::vector<float>& h) {
  std::vector<float> y(x.size(), 0.0f);
  for (size_t n = 0; n < x.size(); ++n) {
    double acc = 0.0;
    const size_t k = std::min(h.size(), n + 1);
    for (size_t j = 0; j < k; ++j) acc += static_cast<double>(h[j]) * x[n - j];
    y[n] = static_cast<float>(acc);
  }
  return y;
}

double rms_range(const std::vector<float>& v, size_t from, size_t to) {
  double e = 0.0;
  for (size_t i = from; i < to; ++i) e += static_cast<double>(v[i]) * v[i];
  return std::sqrt(e / static_cast<double>(to - from));
}

double max_abs_diff_db(const std::vector<float>& a, const std::vector<float>& b, double ref_rms) {
  double m = 0.0;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
  }
  return 20.0 * std::log10(std::max(m, 1e-30) / std::max(ref_rms, 1e-30));
}

std::vector<float> vec_of(const mx::array& a) {
  mx::array f = mx::astype(mx::reshape(a, {static_cast<int>(a.size())}), mx::float32);
  f.eval();
  const float* p = f.data<float>();
  return std::vector<float>(p, p + f.size());
}

bool all_finite(const std::vector<float>& v) {
  for (float x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 1. Linear AEC
// ---------------------------------------------------------------------------

void test_aec() {
  std::printf("\n[1] PBFDAF linear AEC (8 partitions x 512 taps)\n");
  const int seconds = 5;
  const int n = kMicRate * seconds;
  Rng far_rng(4242);
  std::vector<float> far = speech_like(n, far_rng);
  Rng ir_rng(99);
  std::vector<float> rir = room_impulse(1800, 180, 0.25, ir_rng);
  std::vector<float> echo = convolve(far, rir);
  Rng mic_rng(7);
  std::vector<float> mic(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) mic[static_cast<size_t>(i)] = echo[static_cast<size_t>(i)] +
                                                           2e-5f * mic_rng.uniform();

  fornace_voice::AecConfig cfg;
  fornace_voice::PartitionedBlockAec aec;
  aec.init(cfg);
  std::printf("  taps=%d (%.1f ms @48k)  mu=%.2f  partitions=%d  block=%d\n", aec.filter_len(),
              1000.0 * aec.filter_len() / kMicRate, cfg.mu, aec.partitions(), aec.block());

  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  const int B = aec.block();
  const int settle_blocks = (kMicRate * 2) / B;  // measure after 2 s of adaptation
  aec.reset_stats();
  int blocks = 0;
  for (int i = 0; i + B <= n; i += B, ++blocks) {
    if (blocks == settle_blocks) aec.reset_stats();
    aec.process_block(&far[static_cast<size_t>(i)], &mic[static_cast<size_t>(i)],
                      &out[static_cast<size_t>(i)]);
  }
  const double windows_erle = aec.cumulative_erle_db();
  std::printf("  ERLE over the measured window (t=2..5 s): %.2f dB\n", windows_erle);
  check(windows_erle > 25.0, "linear AEC ERLE > 25 dB");

  // Near-end preservation: far-end silent for 150 ms, then user speech only.
  const int settle = kMicRate / 2;
  std::vector<float> zero_far(static_cast<size_t>(settle), 0.0f);
  std::vector<float> zero_mic(static_cast<size_t>(settle), 0.0f);
  std::vector<float> scratch(static_cast<size_t>(settle), 0.0f);
  for (int i = 0; i + B <= settle; i += B) {
    aec.process_block(&zero_far[static_cast<size_t>(i)], &zero_mic[static_cast<size_t>(i)],
                      &scratch[static_cast<size_t>(i)]);
  }
  Rng near_rng(1234);
  std::vector<float> near_end = speech_like(kMicRate, near_rng, 128.0);
  const size_t full = (near_end.size() / static_cast<size_t>(B)) * static_cast<size_t>(B);
  std::vector<float> ne_out(near_end.size(), 0.0f);
  for (size_t i = 0; i + static_cast<size_t>(B) <= full; i += static_cast<size_t>(B)) {
    aec.process_block(zero_far.data(), &near_end[i], &ne_out[i]);
  }
  const size_t m_from = kMicRate / 4;
  const double ne_in = rms_range(near_end, m_from, full);
  const double ne_out_rms = rms_range(ne_out, m_from, full);
  const double level_change_db = 20.0 * std::log10(ne_out_rms / ne_in);
  std::printf("  near-end level change: %+.4f dB (in %.5f, out %.5f)\n", level_change_db, ne_in,
              ne_out_rms);
  check(std::fabs(level_change_db) <= 0.2,
               "near-end speech level preserved within 0.2 dB");

  // The AEC must be exactly transparent when there is no far-end reference.
  fornace_voice::PartitionedBlockAec fresh;
  fresh.init(cfg);
  std::vector<float> passthrough(static_cast<size_t>(kMicRate), 0.0f);
  for (size_t i = 0; i + static_cast<size_t>(B) <= passthrough.size(); i += static_cast<size_t>(B)) {
    fresh.process_block(nullptr, &near_end[i], &passthrough[i]);
  }
  double worst = 0.0;
  for (size_t i = 0; i + static_cast<size_t>(B) <= passthrough.size(); ++i) {
    worst = std::max(worst, std::fabs(static_cast<double>(passthrough[i]) - near_end[i]));
  }
  check(worst == 0.0, "null far-end reference is bit-exact passthrough");
}

// ---------------------------------------------------------------------------
// 1b. Linear AEC double-talk guard (Geigel)
// ---------------------------------------------------------------------------

void test_aec_double_talk() {
  std::printf("\n[1b] PBFDAF double-talk guard (Geigel detector)\n");
  const int B = 512;
  const double seg_adapt_s = 2.5, seg_dt_s = 1.5, seg_measure_s = 2.0;
  const int n_adapt = static_cast<int>(seg_adapt_s * kMicRate);
  const int n_dt = static_cast<int>(seg_dt_s * kMicRate);
  const int n_meas = static_cast<int>(seg_measure_s * kMicRate);
  const int n = n_adapt + n_dt + n_meas;

  Rng far_rng(20240607);
  std::vector<float> far = speech_like(n, far_rng);
  Rng ir_rng(2024);
  std::vector<float> rir = room_impulse(1400, 120, 0.22, ir_rng);
  std::vector<float> echo = convolve(far, rir);
  Rng near_rng(555);
  std::vector<float> near_end = speech_like(n, near_rng, 132.0);
  // Double talk means the user is active at the microphone at the same order of
  // level as the echo arriving there, so normalise the near-end speech against
  // the echo level of the double-talk segment (+6 dB: the user talks over Fornace Voice).
  {
    double echo_e = 0.0, near_e = 0.0;
    for (int i = n_adapt; i < n_adapt + n_dt; ++i) {
      echo_e += static_cast<double>(echo[static_cast<size_t>(i)]) * echo[static_cast<size_t>(i)];
      near_e += static_cast<double>(near_end[static_cast<size_t>(i)]) *
                near_end[static_cast<size_t>(i)];
    }
    const double gain = 2.0 * std::sqrt(echo_e / std::max(near_e, 1e-30));
    for (float& v : near_end) v = static_cast<float>(v * gain);
  }

  // mic = echo (+ loud near-end speech during the double-talk segment).
  std::vector<float> mic_dt(static_cast<size_t>(n));
  std::vector<float> mic_ideal(static_cast<size_t>(n));  // identical far, never interrupted
  for (int i = 0; i < n; ++i) {
    const bool dt = i >= n_adapt && i < n_adapt + n_dt;
    mic_ideal[static_cast<size_t>(i)] = echo[static_cast<size_t>(i)];
    mic_dt[static_cast<size_t>(i)] =
        echo[static_cast<size_t>(i)] + (dt ? near_end[static_cast<size_t>(i)] : 0.0f);
  }

  fornace_voice::AecConfig guarded_cfg;  // Geigel detector on (default)
  fornace_voice::AecConfig open_cfg;
  open_cfg.dtd = false;  // control: keeps adapting through the double talk

  fornace_voice::PartitionedBlockAec guarded, open, ideal;
  guarded.init(guarded_cfg);
  open.init(open_cfg);
  ideal.init(guarded_cfg);

  double guarded_dt_blocks = 0.0;
  double open_dt_blocks = 0.0;
  const int measure_from = n_adapt + n_dt;  // multiple of the 512-sample grain
  for (int i = 0; i + B <= n; i += B) {
    const bool in_dt = i >= n_adapt && i < n_adapt + n_dt;
    if (in_dt) {
      guarded.process_block(&far[i], &mic_dt[i], nullptr);
      open.process_block(&far[i], &mic_dt[i], nullptr);
      ideal.process_block(&far[i], &mic_ideal[i], nullptr);
      if (guarded.stats().double_talk) guarded_dt_blocks += 1.0;
      if (open.stats().double_talk) open_dt_blocks += 1.0;
    } else {
      if (i == measure_from) {
        guarded.reset_stats();
        open.reset_stats();
        ideal.reset_stats();
      }
      guarded.process_block(&far[i], &mic_ideal[i], nullptr);
      open.process_block(&far[i], &mic_ideal[i], nullptr);
      ideal.process_block(&far[i], &mic_ideal[i], nullptr);
    }
  }
  const int dt_blocks_total = n_dt / B;
  const double guarded_erle = guarded.cumulative_erle_db();
  const double open_erle = open.cumulative_erle_db();
  const double ideal_erle = ideal.cumulative_erle_db();
  std::printf("  double talk %.1f s at +6 dB over the echo, measured window %.1f s\n", seg_dt_s,
              seg_measure_s);
  std::printf("  frozen blocks %d/%d, ERLE after double talk: guarded %.2f dB, "
              "unguarded %.2f dB, never-interrupted %.2f dB\n",
              static_cast<int>(guarded_dt_blocks), dt_blocks_total, guarded_erle, open_erle,
              ideal_erle);
  // The far-end gate already stops adaptation on the remaining (far-silent) double
  // talk blocks, so the detector only has to cover the far-active ones.
  check(guarded_dt_blocks > 0.25 * static_cast<double>(dt_blocks_total),
               "Geigel detector freezes adaptation through double talk");
  check(guarded_dt_blocks > 0.0 && open_dt_blocks == 0.0,
               "double-talk statistic is per-engine (control never frozen)");
  check(guarded_erle >= ideal_erle - 6.0,
               "guarded filter keeps the echo model it had before double talk");
  check(guarded_erle > open_erle + 10.0,
               "the guard measurably protects the filter (vs unguarded control)");

  // Echo-only material must keep adapting: the detector may catch a stray block but
  // must never dominate the run.
  fornace_voice::PartitionedBlockAec echo_only;
  echo_only.init(guarded_cfg);
  int false_blocks = 0;
  for (int i = 0; i + B <= n; i += B) {
    echo_only.process_block(&far[i], &mic_ideal[i], nullptr);
    if (echo_only.stats().double_talk) ++false_blocks;
  }
  const int total_blocks = n / B;
  std::printf("  echo-only control: %d/%d blocks classified as double talk (%.1f%%)\n",
              false_blocks, total_blocks, 100.0 * false_blocks / total_blocks);
  check(false_blocks <= total_blocks / 33,
               "echo-only material keeps adapting (<= 3% frozen blocks)");

  // The freeze cap is a real safety valve: with a permanently hot residual the
  // adaptation must resume at least every `dtd_max_freeze` blocks, so a stale
  // estimate or a changed echo path can never freeze the filter for the rest of
  // the call. Uses a continuously active far-end so the far gate never masks it.
  {
    fornace_voice::AecConfig cfg;
    cfg.dtd_max_freeze = 20;
    fornace_voice::PartitionedBlockAec capped;
    capped.init(cfg);
    const int m = 3 * kMicRate;
    std::vector<float> far_hot(static_cast<size_t>(m));
    Rng hot_rng(4711);
    for (int i = 0; i < m; ++i) {
      const double t = static_cast<double>(i) / kMicRate;
      far_hot[static_cast<size_t>(i)] = static_cast<float>(
          0.25 * std::sin(2 * kPi * 173.0 * t) + 0.15 * std::sin(2 * kPi * 941.0 * t) +
          0.1 * std::sin(2 * kPi * 2600.0 * t) + 0.05 * hot_rng.uniform());
    }
    std::vector<float> echo_hot = convolve(far_hot, rir);
    const int converge = kMicRate;  // 1 s of echo-only: the latch arms
    for (int i = 0; i + B <= converge; i += B) {
      capped.process_block(&far_hot[static_cast<size_t>(i)], &echo_hot[static_cast<size_t>(i)],
                           nullptr);
    }
    // From here the capture is uncorrelated near-end speech: permanently hot.
    std::vector<float> hot(static_cast<size_t>(m));
    for (auto& v : hot) v = 0.5f * hot_rng.uniform();
    int streak = 0, max_streak = 0, allowed = 0;
    for (int i = converge; i + B <= m; i += B) {
      capped.process_block(&far_hot[static_cast<size_t>(i)], &hot[static_cast<size_t>(i)], nullptr);
      if (capped.stats().double_talk) {
        ++streak;
        max_streak = std::max(max_streak, streak);
      } else {
        streak = 0;
        ++allowed;
      }
    }
    std::printf("  freeze cap %d blocks: longest frozen run %d, adaptation allowed on %d/%d blocks\n",
                cfg.dtd_max_freeze, max_streak, allowed, (m - converge) / B);
    check(max_streak > 0 && max_streak <= cfg.dtd_max_freeze + 1 && allowed > 0,
                 "freeze cap bounds a permanent double-talk freeze");
  }
}

// ---------------------------------------------------------------------------
// 2. Stateful polyphase resampler + front end
// ---------------------------------------------------------------------------

void test_resampler() {
  std::printf("\n[2] stateful polyphase 48 kHz <-> 44.1 kHz (147/160)\n");
  const int ticks = 100;
  fornace_voice::PolyphaseResampler down;
  down.init(kMicRate, kTickRate);
  std::printf("  down: up=%d down=%d taps/phase=%d  group delay %.2f input samples (%.2f ms)\n",
              down.up(), down.down(), down.taps_per_phase(), down.latency_input_samples(),
              1000.0 * down.latency_input_samples() / kMicRate);

  std::vector<float> sig(static_cast<size_t>(ticks * kTickIn));
  for (size_t i = 0; i < sig.size(); ++i) {
    const double t = static_cast<double>(i) / kMicRate;
    sig[i] = static_cast<float>(0.4 * std::sin(2 * kPi * 441.0 * t) +
                                0.2 * std::sin(2 * kPi * 3171.0 * t) +
                                0.05 * std::sin(2 * kPi * 19.0 * t));
  }

  std::vector<float> chained;
  chained.reserve(static_cast<size_t>(ticks * kTickOut));
  bool exact_counts = true;
  for (int t = 0; t < ticks; ++t) {
    const size_t before = chained.size();
    down.process(&sig[static_cast<size_t>(t * kTickIn)], kTickIn, chained);
    if (chained.size() - before != static_cast<size_t>(kTickOut)) exact_counts = false;
  }
  check(exact_counts && chained.size() == static_cast<size_t>(ticks * kTickOut),
               "100 ticks: exactly 3840 in / 3528 out each");

  fornace_voice::PolyphaseResampler reference;
  reference.init(kMicRate, kTickRate);
  std::vector<float> single;
  reference.process(sig.data(), sig.size(), single);
  const double ref_rms = rms_range(single, 0, single.size());
  const double continuity_db = max_abs_diff_db(chained, single, ref_rms);
  std::printf("  tick-chained vs one uninterrupted pass: %.1f dB max deviation\n", continuity_db);
  check(continuity_db < -90.0, "tick boundary discontinuity < -90 dB");

  // Control: the same metric on a resampler that is reset every tick. If this
  // were also below the threshold the metric would be measuring nothing.
  fornace_voice::PolyphaseResampler broken;
  broken.init(kMicRate, kTickRate);
  std::vector<float> broken_out;
  broken_out.reserve(static_cast<size_t>(ticks * kTickOut));
  for (int t = 0; t < ticks; ++t) {
    broken.process(&sig[static_cast<size_t>(t * kTickIn)], kTickIn, broken_out);
    broken.reset();
  }
  const double broken_db = max_abs_diff_db(broken_out, single, ref_rms);
  std::printf("  control (phase reset each tick): %.1f dB max deviation\n", broken_db);
  check(broken_db > -40.0, "control is clearly worse than the stateful path");

  // The full front end (AEC -> ASRC -> FIFO) must emit exactly one tick of 44.1 kHz
  // audio per 3840-sample HAL block, and with no far-end reference the AEC is an
  // exact identity, so the whole chain must match a single uninterrupted resample.
  fornace_voice::DuplexFrontEnd fe;
  fe.init(kMicRate, kTickIn, kTickOut);
  std::vector<float> fe_out;
  fe_out.reserve(static_cast<size_t>(ticks * kTickOut));
  std::vector<float> tick44;
  std::vector<float> mic_stream(sig.begin(), sig.end());
  bool fe_counts = true;
  for (int t = 0; t < ticks; ++t) {
    fe.process(&mic_stream[static_cast<size_t>(t * kTickIn)], nullptr, kTickIn, tick44);
    if (tick44.size() != static_cast<size_t>(kTickOut)) fe_counts = false;
    fe_out.insert(fe_out.end(), tick44.begin(), tick44.end());
  }
  check(fe_counts && fe_out.size() == static_cast<size_t>(ticks * kTickOut),
               "front end: exactly 3528 samples per tick");
  // The AEC grain (512) does not divide the tick, so the front end carries a fixed
  // one-block delay; compare against the same reference shifted by that delay.
  fornace_voice::PolyphaseResampler fe_ref;
  fe_ref.init(kMicRate, kTickRate);
  std::vector<float> fe_ref_out;
  std::vector<float> prime(static_cast<size_t>(512), 0.0f);
  fe_ref.process(prime.data(), prime.size(), fe_ref_out);
  fe_ref.process(mic_stream.data(), mic_stream.size(), fe_ref_out);
  const double fe_db = max_abs_diff_db(fe_out, fe_ref_out, ref_rms);
  std::printf("  front end (AEC + ASRC + FIFO) vs primed single pass: %.1f dB\n", fe_db);
  check(fe_db < -90.0, "front end stream continuity < -90 dB");

  // DAC direction: 44.1 kHz -> 48 kHz.
  fornace_voice::PolyphaseResampler up;
  up.init(kTickRate, kMicRate);
  std::vector<float> up_chained;
  std::vector<float> up_single;
  bool up_counts = true;
  fornace_voice::PolyphaseResampler up_ref;
  up_ref.init(kTickRate, kMicRate);
  up_ref.process(chained.data(), chained.size(), up_single);
  for (int t = 0; t < ticks; ++t) {
    const size_t before = up_chained.size();
    up.process(&chained[static_cast<size_t>(t * kTickOut)], kTickOut, up_chained);
    if (up_chained.size() - before != static_cast<size_t>(kTickIn)) up_counts = false;
  }
  const double up_rms = rms_range(up_single, 0, up_single.size());
  const double up_db = max_abs_diff_db(up_chained, up_single, up_rms);
  std::printf("  DAC 44.1->48: %zu samples, tick-chained vs single pass %.1f dB\n",
              up_chained.size(), up_db);
  check(up_counts && up_chained.size() == static_cast<size_t>(ticks * kTickIn) &&
                   up_db < -90.0,
               "DAC direction exact counts and continuity");
}

// ---------------------------------------------------------------------------
// 2b. kappa_t against the duplex trainer
// ---------------------------------------------------------------------------

// Reference values: fornace-voice-duplex duplex_dsp.kappa_series(x, n_ticks=1) on the
// same 3528-sample ticks at 44.1 kHz.
void test_kappa() {
  std::printf("\n[2b] kappa_t of a 44.1 kHz tick against the trainer's kappa_series\n");
  std::vector<float> sine(kTickOut), click(kTickOut, 0.0f), silence(kTickOut, 0.0f),
      noise(kTickOut), burst(kTickOut);
  for (int i = 0; i < kTickOut; ++i) {
    const double t = static_cast<double>(i) / kTickRate;
    sine[static_cast<size_t>(i)] = static_cast<float>(0.5 * std::sin(2 * kPi * 440.0 * t));
    burst[static_cast<size_t>(i)] =
        static_cast<float>(std::exp(-t / 0.015) * 0.6 * std::sin(2 * kPi * 1000.0 * t) +
                           0.01 * std::sin(2 * kPi * 8000.0 * t));
  }
  click[0] = 1.0f;
  uint32_t lcg = 12345u;
  for (auto& v : noise) {
    lcg = lcg * 1664525u + 1013904223u;
    v = 0.1f * (static_cast<float>(lcg >> 8) / 8388608.0f - 1.0f);
  }
  struct Case {
    const char* name;
    const std::vector<float>* pcm;
    std::array<float, 4> want;
  };
  const Case cases[] = {
      {"sine 440 Hz", &sine, {-9.03778f, 3.01718f, 60.0f, -0.06025f}},
      {"click", &click, {-35.47528f, 35.47528f, 0.0f, 20.0f}},
      {"silence", &silence, {-90.0f, 0.0f, 0.0f, 0.0f}},
      {"noise", &noise, {-24.79502f, 4.79399f, -3.36505f, -0.02794f}},
      {"decaying burst", &burst, {-17.71530f, 13.16908f, 17.03958f, 17.11625f}},
  };
  double worst = 0.0;
  for (const Case& c : cases) {
    fornace_voice::AcousticCondition k;
    k.compute(c.pcm->data());
    const std::array<float, 4> got = k.as_array();
    for (int i = 0; i < 4; ++i) {
      worst = std::max(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(i)]) -
                                        c.want[static_cast<size_t>(i)]));
    }
    std::printf("  %-15s [%9.4f %8.4f %8.4f %8.4f]\n", c.name, got[0], got[1], got[2], got[3]);
  }
  std::printf("  max |kappa - kappa_series| = %.2e dB\n", worst);
  check(worst < 1e-3, "kappa_t equals the trainer's kappa_series (< 1e-3 dB)");
}

// ---------------------------------------------------------------------------
// 3b. KV-ring compaction keeps every retained RoPE phase exact and contiguous
// ---------------------------------------------------------------------------

constexpr double kRopeTheta = 1000000.0;

// Lm rotary convention (non-traditional / rotate-half) evaluated in double
// precision, so it is an independent reference for the engine's float32
// rotation: angle_i = position * theta^(-2i/D), pairs (i, i + D/2).
std::vector<float> rope_reference(const float* v, int D, int position) {
  const int half = D / 2;
  std::vector<float> out(static_cast<size_t>(D));
  for (int i = 0; i < half; ++i) {
    const double freq =
        std::pow(kRopeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(D));
    const double a = static_cast<double>(position) * freq;
    const double c = std::cos(a), s = std::sin(a);
    const double lo = v[i], hi = v[i + half];
    out[static_cast<size_t>(i)] = static_cast<float>(lo * c - hi * s);
    out[static_cast<size_t>(i + half)] = static_cast<float>(hi * c + lo * s);
  }
  return out;
}

std::vector<float> live_window(const mx::array& store, int offset) {
  const int h = store.shape(1), d = store.shape(3);
  return vec_of(mx::slice(store, {0, 0, 0, 0}, {1, h, offset, d}));
}

void test_kv_ring_rope() {
  std::printf("\n[3b] KV-ring compaction: RoPE phases stay contiguous and monotonic\n");
  const int D = 64, KVH = 2, LAYERS = 2;
  const int n_sinks = 4, capacity = 32, headroom = 8;
  const int keep = capacity - n_sinks - headroom;  // 20 retained tail tokens

  fornace_voice::DuplexKvRing ring;
  ring.configure(capacity, n_sinks, headroom);

  // Ground truth: the pre-RoPE K projection of the token sitting in each slot
  // (what the trunk rotates before writing) and its unrotated V row.
  using Row = std::array<float, 64>;
  std::vector<std::vector<std::vector<Row>>> kbase(
      LAYERS, std::vector<std::vector<Row>>(KVH, std::vector<Row>(capacity)));
  std::vector<std::vector<std::vector<Row>>> vbase(
      LAYERS, std::vector<std::vector<Row>>(KVH, std::vector<Row>(capacity)));
  Rng rng(987654321);
  auto new_token = [&](Row& k, Row& v) {
    for (int i = 0; i < D; ++i) {
      k[static_cast<size_t>(i)] = rng.uniform();
      v[static_cast<size_t>(i)] = rng.uniform();
    }
  };

  fornace_voice::KVCache cache;
  cache.alloc_step = capacity;
  cache.keys.assign(static_cast<size_t>(LAYERS), mx::array(0.0f));
  cache.values.assign(static_cast<size_t>(LAYERS), mx::array(0.0f));

  auto write_slots = [&](int offset, int T) {
    for (int s = 0; s < T; ++s) {
      for (int l = 0; l < LAYERS; ++l) {
        for (int h = 0; h < KVH; ++h) new_token(kbase[l][h][offset + s], vbase[l][h][offset + s]);
      }
    }
    // Keys are written exactly like LmBackbone::forward_step: the chunk is
    // rotated at the running cache offset, token j landing at offset + j.
    for (int l = 0; l < LAYERS; ++l) {
      std::vector<float> kb(static_cast<size_t>(KVH * T * D));
      std::vector<float> vb(static_cast<size_t>(KVH * T * D));
      for (int h = 0; h < KVH; ++h) {
        for (int s = 0; s < T; ++s) {
          const Row& k = kbase[l][h][offset + s];
          const Row& v = vbase[l][h][offset + s];
          const std::vector<float> rk = rope_reference(k.data(), D, offset + s);
          for (int i = 0; i < D; ++i) {
            kb[static_cast<size_t>((h * T + s) * D + i)] = rk[static_cast<size_t>(i)];
            vb[static_cast<size_t>((h * T + s) * D + i)] = v[static_cast<size_t>(i)];
          }
        }
      }
      mx::array ka(kb.data(), mx::Shape{1, KVH, T, D}, mx::float32);
      mx::array va(vb.data(), mx::Shape{1, KVH, T, D}, mx::float32);
      fornace_voice::kv_cache_append(cache.keys[static_cast<size_t>(l)], ka, offset, capacity);
      fornace_voice::kv_cache_append(cache.values[static_cast<size_t>(l)], va, offset, capacity);
    }
    cache.offset = offset + T;
  };

  // Sinks first (persona/voice), then the ring binds them like prefill does.
  write_slots(0, n_sinks);
  ring.bind(cache);

  double worst_phase = 0.0;    // |compacted key - R(p_new) * base|
  double worst_control = 0.0;  // |unshifted slice - R(p_new) * base| (no rotation)
  double worst_value = 0.0;    // values must never be rotated
  double probe_step = 0.0;     // R(p) then R(-drop) vs R(p - drop) on a probe
  int compactions = 0;
  int drop_runs = 0;
  int last_drop = 0;
  int last_post = 0;
  bool sink_ok = true;
  bool window_ok = true;
  bool batch_ok = true;
  bool bookkeeping_ok = true;
  int64_t evicted = 0;

  std::vector<float> snapshot(static_cast<size_t>(LAYERS * KVH * capacity * D));
  for (int tick = 0; tick < 8; ++tick) {
    const int offset = cache.offset;
    const int pre = offset + 4;
    const bool will_compact = pre + headroom > capacity && pre >= n_sinks + keep;
    write_slots(offset, 4);
    if (will_compact) {
      // Pre-compaction content, exactly as the ring is about to slice it.
      for (int l = 0; l < LAYERS; ++l) {
        const std::vector<float> k = live_window(cache.keys[static_cast<size_t>(l)], pre);
        const std::vector<float> v = live_window(cache.values[static_cast<size_t>(l)], pre);
        for (int h = 0; h < KVH; ++h) {
          for (int p = 0; p < pre; ++p) {
            for (int i = 0; i < D; ++i) {
              const size_t src = static_cast<size_t>((h * pre + p) * D + i);
              snapshot[static_cast<size_t>((l * KVH + h) * capacity * D + p * D + i)] = k[src];
            }
          }
        }
      }
    }
    if (!ring.maybe_compact(cache)) continue;
    ++compactions;
    const int post = cache.offset;
    const int drop = pre - post;
    if (drop > 0) ++drop_runs;
    evicted += drop;
    last_drop = drop;
    last_post = post;

    // Host mirror of the compaction: the tail token that was in slot s + drop is
    // now in slot s.
    for (int l = 0; l < LAYERS; ++l) {
      for (int h = 0; h < KVH; ++h) {
        for (int s = n_sinks; s < post; ++s) {
          kbase[l][h][s] = kbase[l][h][s + drop];
          vbase[l][h][s] = vbase[l][h][s + drop];
        }
      }
    }

    // 1. Every retained key must sit at its new position p with phase R(p * freq),
    //    i.e. rotating the probe at p_old and then by -drop equals rotating it
    //    directly at p_new = p_old - drop.
    for (int l = 0; l < LAYERS; ++l) {
      const std::vector<float> k = live_window(cache.keys[static_cast<size_t>(l)], post);
      const std::vector<float> v = live_window(cache.values[static_cast<size_t>(l)], post);
      for (int h = 0; h < KVH; ++h) {
        for (int p = 0; p < post; ++p) {
          const std::vector<float> want = rope_reference(kbase[l][h][p].data(), D, p);
          for (int i = 0; i < D; ++i) {
            const size_t idx = static_cast<size_t>((h * post + p) * D + i);
            worst_phase = std::max(worst_phase, double(std::fabs(k[idx] - want[static_cast<size_t>(i)])));
            worst_value = std::max(worst_value, double(std::fabs(v[idx] - vbase[l][h][p][static_cast<size_t>(i)])));
          }
        }
      }
    }
    // 2. Control on the tail: what a plain slice copy (no re-rotation) leaves.
    for (int l = 0; l < LAYERS; ++l) {
      for (int h = 0; h < KVH; ++h) {
        for (int p = n_sinks; p < post; ++p) {
          const std::vector<float> want = rope_reference(kbase[l][h][p].data(), D, p);
          for (int i = 0; i < D; ++i) {
            const float unshifted = snapshot[static_cast<size_t>((l * KVH + h) * capacity * D +
                                                                 (p + drop) * D + i)];
            worst_control =
                std::max(worst_control, double(std::fabs(unshifted - want[static_cast<size_t>(i)])));
          }
        }
      }
    }
    // 3. Bookkeeping. The ring evicts in batches: `drop` must be the batched
    //    amount (need, or a quarter of the live window, whichever is larger),
    //    after which the ring sits off the trigger instead of re-compacting on
    //    the very next tick.
    const int avail = pre - n_sinks;
    const int need = pre + headroom - capacity;
    const int min_batch = std::min(512, std::max(1, avail / 4));
    const int want_drop = std::min(avail, std::max(need, min_batch));
    if (drop != want_drop) batch_ok = false;
    if (post + headroom > capacity) window_ok = false;
    if (post <= n_sinks) window_ok = false;
    if (ring.evicted_tokens() != evicted) bookkeeping_ok = false;
    if (!ring.sinks_intact(cache)) sink_ok = false;
  }

  // 4. The literal probe identity: R(p) then R(-drop) == R(p - drop).
  {
    Row probe{};
    for (int i = 0; i < D; ++i) probe[static_cast<size_t>(i)] = 0.3f * static_cast<float>(i % 7) - 1.0f;
    for (int p : {4, 9, 17, 23}) {
      const std::vector<float> at_p = rope_reference(probe.data(), D, p);
      std::vector<float> twice(static_cast<size_t>(D));
      const int half = D / 2;
      for (int i = 0; i < half; ++i) {
        const double freq =
            std::pow(kRopeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(D));
        const double a = -4.0 * freq;
        const double c = std::cos(a), s = std::sin(a);
        const double lo = at_p[static_cast<size_t>(i)], hi = at_p[static_cast<size_t>(i + half)];
        twice[static_cast<size_t>(i)] = static_cast<float>(lo * c - hi * s);
        twice[static_cast<size_t>(i + half)] = static_cast<float>(hi * c + lo * s);
      }
      const std::vector<float> direct = rope_reference(probe.data(), D, p - 4);
      for (int i = 0; i < D; ++i) {
        probe_step = std::max(probe_step, double(std::fabs(twice[static_cast<size_t>(i)] -
                                                            direct[static_cast<size_t>(i)])));
      }
    }
  }

  // 4b. Production-size ring: capacity 8192, 4 tokens per tick. A ring that has
  //     just overflowed must evict a 512-token batch and then stay quiet for 128
  //     ticks. Evicting only the overflowing token would copy the whole ring on
  //     every tick.
  {
    const int prod_capacity = 8192, prod_sinks = 4, prod_headroom = 8;
    const int prod_offset = prod_capacity - prod_headroom + 1;
    fornace_voice::DuplexKvRing prod;
    prod.configure(prod_capacity, prod_sinks, prod_headroom);
    fornace_voice::KVCache pc;
    pc.alloc_step = prod_capacity;
    const mx::Shape prod_shape{1, KVH, prod_capacity, D};
    pc.keys.assign(static_cast<size_t>(LAYERS), mx::zeros(prod_shape, mx::float32));
    pc.values.assign(static_cast<size_t>(LAYERS), mx::zeros(prod_shape, mx::float32));
    pc.offset = prod_offset;
    prod.bind(pc);
    const bool c1 = prod.maybe_compact(pc);
    const int batch = prod_offset - pc.offset;
    const bool c2 = prod.maybe_compact(pc);  // must be a no-op right after a batch
    const int ticks_to_trigger = (prod_capacity - prod_headroom + 1 - pc.offset) / 4;
    std::printf("  capacity %d, offset %d: batch drop %d -> offset %d, immediate re-compaction %d,"
                " %d ticks (4 tokens each) until the next one\n",
                prod_capacity, prod_offset, batch, pc.offset, c2 ? 1 : 0, ticks_to_trigger);
    check(c1 && !c2 && batch == 512 && pc.offset == prod_offset - 512 &&
                     ticks_to_trigger == 128 && prod.sinks_intact(pc),
                 "production ring evicts a 512-token batch, then 128 quiet ticks");
  }

  std::printf("  %d compactions (%d with a non-zero drop), capacity %d, sinks %d, "
              "max tail (keep) %d, last batch drop %d -> offset %d\n",
              compactions, drop_runs, capacity, n_sinks, keep, last_drop, last_post);
  std::printf("  probe R(p) then R(-drop) vs R(p-drop):       max |err| %.3e (float32 store)\n",
              probe_step);
  std::printf("  compacted cache vs R(p_new) * probe (%d retained positions): %.3e\n",
              last_post, worst_phase);
  std::printf("  control (slice copy, no re-rotation):         max |err| %.3e\n", worst_control);
  std::printf("  values untouched by the rotation:            max |err| %.3e\n", worst_value);
  check(drop_runs > 0 && worst_phase < 1e-5,
               "every retained key has an exact contiguous RoPE phase (< 1e-5)");
  check(worst_control > 1e-2 && worst_control > 100.0 * worst_phase,
               "control: the unrotated slice copy is far off");
  check(probe_step < 1e-5, "R(p) then R(-drop) == R(p - drop) on a probe (< 1e-5)");
  check(worst_value == 0.0, "compaction never touches value phases");
  check(sink_ok, "pinned sinks bitwise intact through every compaction");
  check(window_ok && batch_ok && bookkeeping_ok,
               "batched eviction, tail window and evicted-token accounting stay exact");
}

// ---------------------------------------------------------------------------
// 3. Full duplex ticks
// ---------------------------------------------------------------------------

struct TickLog {
  int64_t tick = 0;
  int act = 0;
  int natural_act = 0;
  int slots = 0;
  bool forced = false;
  bool dit_ran = false;
  bool silent = false;
  float gain_db = 0.0f;
  int user_presence = 0;
  int emotion = 0;
  int32_t covert = -1;
  int reflex_best = -1;
  int reflex_act = -1;
  bool reflex_fired = false;
  int kv_offset = 0;
  int kv_compactions = 0;
  double tick_ms = 0.0;
  double aec_erle_db = 0.0;
  size_t user_44k_len = 0;
};

void test_duplex_ticks(const std::string& model_dir, const std::string& duplex_dir,
                       const char* dtype, int n_ticks) {
  std::printf("\n[3] full duplex 80 ms ticks (dtype %s, %d ticks)\n", dtype, n_ticks);
  fornace_voice::DuplexConfig cfg;
  cfg.model_dir = model_dir;
  cfg.duplex_dir = duplex_dir;
  cfg.dtype = (std::string(dtype) == "fp32") ? mx::float32 : mx::bfloat16;
  cfg.flow_steps = 5;
  // Small ring: forces real rotations inside the run instead of after 2000 ticks.
  cfg.kv_capacity = 32;
  cfg.kv_sinks = 4;
  cfg.kv_headroom = 8;

  fornace_voice::FornaceVoiceDuplex engine;
  const auto t_load = std::chrono::steady_clock::now();
  engine.load(cfg);
  const double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load).count();
  std::printf("  loaded in %.0f ms, head params %.3fM\n", load_ms,
              static_cast<double>(engine.head_parameter_count()) / 1e6);
  check(engine.loaded(), "trunk, flow DiT and aggregator loaded");

  engine.prefill(nullptr);
  std::printf("  prefill: %d persona sink tokens pinned, kv offset %d\n", engine.ring().sinks(),
              engine.ring().offset());
  check(engine.ring().offset() == cfg.kv_sinks, "4 sink tokens prefilled");

  // Mic/far audio: real speech through a real room response, so the tick loop sees
  // genuine echo (the AEC runs in the production position).
  Rng far_rng(11);
  const int audio_len = kMicRate * (n_ticks + 2);
  std::vector<float> far = speech_like(audio_len, far_rng);
  Rng ir_rng(5);
  std::vector<float> rir = room_impulse(1600, 150, 0.2, ir_rng);
  std::vector<float> echo = convolve(far, rir);
  Rng near_rng(3);
  std::vector<float> near_end = speech_like(audio_len, near_rng, 140.0);
  std::vector<float> mic(far.size());
  for (size_t i = 0; i < mic.size(); ++i) {
    mic[i] = echo[i] + near_end[i] * 0.35f;
  }

  // A standalone encoder stream over the tick's own AEC'd audio: the tick's u_t,
  // h_50hz and kappa_t must be exactly that tick's.
  fornace_voice::VaeEncoder reference_encoder;
  reference_encoder.load(fornace_voice::load_model_weights(model_dir), cfg.dtype);
  fornace_voice::EncoderStreamState reference_state;
  bool encoder_wired = true;
  bool render_ok = true;
  std::vector<float> pcm48;
  std::vector<double> render_ms;

  std::vector<TickLog> logs;
  logs.reserve(static_cast<size_t>(n_ticks));

  bool shapes_ok = true;
  bool finite_ok = true;
  bool slots_ok = true;
  bool gate_ok = true;
  bool dit_ok = true;
  bool silent_proto_ok = true;
  bool sink_ok = true;
  bool covert_ok = true;
  bool head_range_ok = true;
  bool kv_bound_ok = true;
  int dit_ticks = 0;
  int silent_ticks = 0;
  int reflex_fired_ticks = 0;
  const std::vector<float> mu_sil = vec_of(engine.silence_prototype());

  for (int t = 0; t < n_ticks; ++t) {
    fornace_voice::DuplexTickInput in;
    in.mic_48k = &mic[static_cast<size_t>(t * kTickIn)];
    in.far_48k = &far[static_cast<size_t>(t * kTickIn)];
    // Alternate forced acts so both the silence gate and the DiT run every other
    // tick; -1 on the last third lets the heads decide for themselves.
    if (t % 3 == 0) in.force_act = fornace_voice::kVocalActSilent;
    else if (t % 3 == 1) in.force_act = fornace_voice::kVocalActBackchannel;
    // System-2 queue: one covert token every other tick.
    if (t % 2 == 0) {
      in.n_covert = 1;
      in.covert_ids[0] = 1000 + t;
      in.covert_ids[1] = -1;
    }

    int prev_offset = engine.ring().offset();
    fornace_voice::DuplexTickOutput out;
    try {
      out = engine.tick(in);
      const auto t_render = std::chrono::steady_clock::now();
      engine.render_output(pcm48);
      render_ms.push_back(std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_render).count());
    } catch (const std::exception& e) {
      std::printf("  FAIL tick %d threw: %s\n", t, e.what());
      ++test::g_failures;
      ++test::g_checks;
      break;
    }
    render_ok = render_ok && pcm48.size() == static_cast<size_t>(kTickIn) && all_finite(pcm48);
    {
      const mx::array u_ref = reference_encoder.encode_tick_80ms(out.user_44k, reference_state);
      fornace_voice::AcousticCondition k_ref;
      k_ref.compute(out.user_44k);
      encoder_wired = encoder_wired && vec_of(out.u_t) == vec_of(u_ref) &&
                      vec_of(out.h_50hz) == vec_of(reference_state.h_50hz) &&
                      out.kappa.as_array() == k_ref.as_array();
    }

    TickLog lg;
    lg.tick = out.tick;
    lg.act = out.heads.act;
    lg.natural_act = out.heads.natural_act;
    lg.slots = out.slots;
    lg.forced = out.heads.forced;
    lg.dit_ran = out.dit_ran;
    lg.silent = out.heads.silent;
    lg.gain_db = out.heads.gain_db;
    lg.user_presence = out.heads.user_presence;
    lg.emotion = out.heads.emotion;
    lg.covert = out.heads.covert_token;
    lg.reflex_best = out.heads.reflex_best_act;
    lg.reflex_act = out.heads.reflex_act;
    lg.reflex_fired = out.heads.reflex_fired;
    lg.kv_offset = out.kv_offset;
    lg.kv_compactions = out.kv_compactions;
    lg.tick_ms = out.tick_ms;
    lg.aec_erle_db = out.aec_erle_db;
    lg.user_44k_len = out.user_44k_len;
    logs.push_back(lg);

    if (out.latent.shape() != mx::Shape{1, 1, 64} || out.z.shape() != mx::Shape{1, 1, 896} ||
        out.heads.act_logits.size() != 8 || out.heads.user_probs.size() != 3 ||
        out.heads.emotion_probs.size() != 7 || out.user_44k_len != kTickOut) {
      shapes_ok = false;
    }
    if (out.slots != 4) slots_ok = false;
    if (out.dit_ran == out.heads.silent) dit_ok = false;
    if (!all_finite(vec_of(out.latent)) || !all_finite(vec_of(out.z)) ||
        !all_finite(out.heads.act_logits) || !all_finite(out.heads.act_scores) ||
        !all_finite(out.heads.user_probs) || !all_finite(out.heads.emotion_probs) ||
        !std::isfinite(out.heads.gain_db) || !std::isfinite(out.aec_erle_db)) {
      finite_ok = false;
    }
    for (int i = 0; i < 4; ++i) {
      const float f = out.heads.f0_hz[static_cast<size_t>(i)];
      if (!std::isfinite(f) || f < 60.0f || f > 1100.0f) head_range_ok = false;
    }
    if (out.heads.gain_db < -20.0f || out.heads.gain_db > 12.0f) head_range_ok = false;
    if (out.heads.act < 0 || out.heads.act >= fornace_voice::kNumVocalActs) head_range_ok = false;
    if (out.heads.user_presence < 0 || out.heads.user_presence >= fornace_voice::kNumUserPresence) {
      head_range_ok = false;
    }
    if (out.heads.emotion < 0 || out.heads.emotion >= fornace_voice::kNumEmotions) head_range_ok = false;
    if (out.heads.response_emotion != fornace_voice::empathy_response(out.heads.emotion)) {
      head_range_ok = false;
    }
    if (out.heads.covert_token < -1 || out.heads.covert_token > 151935) covert_ok = false;
    if (out.heads.covert_prob < 0.0f || out.heads.covert_prob > 1.0f) covert_ok = false;
    if (out.heads.reflex_best_act < -1 || out.heads.reflex_best_act >= fornace_voice::kNumVocalActs) {
      covert_ok = false;
    }
    // Gate invariants.
    if (out.heads.silent == fornace_voice::act_emits_audio(out.heads.act)) gate_ok = false;
    if (out.heads.silent) {
      ++silent_ticks;
      const std::vector<float> lat = vec_of(out.latent);
      for (size_t i = 0; i < lat.size(); ++i) {
        if (std::fabs(lat[i] - mu_sil[i]) > 0.0f) silent_proto_ok = false;
      }
    } else {
      ++dit_ticks;
    }
    if (out.heads.reflex_fired) {
      ++reflex_fired_ticks;
      if (out.heads.act != out.heads.reflex_act) gate_ok = false;
    }
    if (out.kv_offset > cfg.kv_capacity) kv_bound_ok = false;
    const bool compacted = out.kv_compactions > (logs.size() > 1 ? logs[logs.size() - 2].kv_compactions : 0);
    if (!compacted && prev_offset > 0 && out.kv_offset != prev_offset + 4) slots_ok = false;
    if (!engine.kv_sinks_intact()) sink_ok = false;
  }

  // RoPE phases after a real compaction of the trained trunk's own cache: every
  // retained key must move from position p to p - drop, so rotating it by -drop
  // reproduces the key the position p would have been written with. The ring is
  // sized one token past the live cache, so this compaction has to evict a batch
  // and then stay off the trigger.
  {
    fornace_voice::KVCache work = engine.kv_cache();  // value copy of the array handles
    const int O = work.offset;
    const int work_headroom = 4;
    const int work_cap = O + work_headroom - 1;
    fornace_voice::DuplexKvRing work_ring;
    work_ring.configure(work_cap, cfg.kv_sinks, work_headroom);
    std::vector<std::vector<float>> pre_keys;
    for (const auto& k : work.keys) pre_keys.push_back(live_window(k, O));
    work_ring.bind(work);
    const bool compacted = work_ring.maybe_compact(work);
    const int drop = O - work.offset;
    const int retained = work.offset;
    // A second call on the just-compacted ring must be a no-op: batching, not
    // one token of eviction per tick.
    const int compactions_after = work_ring.compactions();
    const bool recompacted = work_ring.maybe_compact(work);
    const bool no_thrash = !recompacted && work.offset == retained &&
                           work_ring.compactions() == compactions_after;
    double e_shift = 0.0, e_plain = 0.0, scale = 0.0;
    for (size_t l = 0; l < work.keys.size(); ++l) {
      const mx::array& pk = work.keys[l];
      const int h = pk.shape(1), d = pk.shape(3);
      const std::vector<float> post_k = live_window(pk, work.offset);
      const std::vector<float>& sk = pre_keys[l];
      for (int hh = 0; hh < h; ++hh) {
        for (int p = cfg.kv_sinks; p < work.offset; ++p) {
          const int old = p + drop;
          const float* srow = &sk[static_cast<size_t>((hh * O + old) * d)];
          const std::vector<float> want = rope_reference(srow, d, -drop);
          for (int i = 0; i < d; ++i) {
            const float got = post_k[static_cast<size_t>((hh * work.offset + p) * d + i)];
            e_shift = std::max(e_shift, double(std::fabs(got - want[static_cast<size_t>(i)])));
            e_plain = std::max(e_plain, double(std::fabs(srow[i] - want[static_cast<size_t>(i)])));
            scale = std::max(scale, double(std::fabs(srow[i])));
          }
        }
      }
    }
    // Stored keys are in the compute dtype, so the tolerance is relative to the key
    // magnitude: one bf16 quantum is 2^-8, float32 is 2^-24.
    const double rel = (cfg.dtype == mx::float32) ? 1e-4 : 1e-2;
    const double shift_rel = e_shift / std::max(scale, 1e-30);
    const double plain_rel = e_plain / std::max(scale, 1e-30);
    std::printf(
        "  real trunk cache, drop %d -> offset %d of %d (sinks %d), no thrash %d:\n"
        "    |key(p+drop) rotated by -drop - key(p)| = %.3e (%.2e relative, |key|max %.2f),\n"
        "    slice-copy control %.3e (%.2f relative), sinks intact %d\n",
        drop, retained, O, cfg.kv_sinks, no_thrash ? 1 : 0, e_shift, shift_rel, scale, e_plain,
        plain_rel, work_ring.sinks_intact(work) ? 1 : 0);
    check(compacted && drop > 0 && retained > cfg.kv_sinks &&
                     retained + work_headroom <= work_cap && no_thrash && shift_rel <= rel &&
                     plain_rel > 0.2 && work_ring.sinks_intact(work),
                 "real KV cache carries rebased RoPE phases after a batched compaction");
  }

  std::vector<double> latencies;
  for (const auto& l : logs) latencies.push_back(l.tick_ms);
  std::sort(latencies.begin(), latencies.end());
  const double mean_ms =
      latencies.empty() ? 0.0
                        : std::accumulate(latencies.begin(), latencies.end(), 0.0) /
                              static_cast<double>(latencies.size());
  const double median_ms = latencies.empty() ? 0.0 : latencies[latencies.size() / 2];
  std::printf("  tick latency: min %.1f / median %.1f / mean %.1f / max %.1f ms "
              "(80 ms deadline, RTF %.3f)\n",
              latencies.empty() ? 0.0 : latencies.front(), median_ms, mean_ms,
              latencies.empty() ? 0.0 : latencies.back(), mean_ms / 80.0);
  std::sort(render_ms.begin(), render_ms.end());
  if (!render_ms.empty()) {
    std::printf("  render (decoder + gain + DAC resample): median %.1f / max %.1f ms\n",
                render_ms[render_ms.size() / 2], render_ms.back());
  }
  const int compactions = logs.empty() ? 0 : logs.back().kv_compactions;
  std::printf("  DiT ticks %d, silence-prototype ticks %d, reflex-fired ticks %d, "
              "KV compactions %d\n",
              dit_ticks, silent_ticks, reflex_fired_ticks, compactions);

  std::printf("  per-tick acts:");
  for (const auto& l : logs) {
    std::printf(" %s%s", fornace_voice::vocal_act_name(l.act), l.forced ? "*" : "");
  }
  std::printf("   (* = forced)\n");

  check(shapes_ok, "all 4 slots / 6 heads / [1,1,64] + [1,1,896] shapes");
  check(slots_ok, "4 causal slots per tick and a bounded KV ring offset");
  check(finite_ok, "no NaN/Inf in latent, z, logits, gain, ERLE");
  check(head_range_ok, "head outputs inside their declared ranges");
  check(gate_ok, "gate invariants (silent == !emits_audio, reflex override)");
  check(dit_ok, "5-step DiT skipped exactly on SILENT ticks");
  check(silent_proto_ok, "SILENT ticks emit the learned silence prototype");
  check(sink_ok, "4 pinned sink tokens bitwise intact across ring rotations");
  check(kv_bound_ok, "KV offset never exceeds capacity");
  check(covert_ok, "covert token / completion probability in range");
  check(dit_ticks > 0 && silent_ticks > 0, "both DiT and silence paths exercised");
  check(compactions > 0, "KV ring rotated at least once during the run");
  check(encoder_wired,
        "each tick's u_t, h_50hz and kappa_t come from its own AEC'd 44.1 kHz audio");
  check(render_ok, "render_output returns one finite 3840-sample DAC block per tick");
  {
    std::vector<float> extra;
    bool refused = false;
    try {
      engine.render_output(extra);
    } catch (const std::logic_error&) {
      refused = true;
    }
    check(refused, "a second render_output without a tick is refused");
  }
  {
    double norm = 0.0;
    for (float v : mu_sil) norm += static_cast<double>(v) * v;
    std::printf("  silence prototype |mu_sil| = %.4f (never raw zeros)\n", std::sqrt(norm));
    check(std::sqrt(norm) > 1e-3 && all_finite(mu_sil),
                 "learned silence prototype is non-degenerate");
  }

  // Reflex head at the 50 Hz cadence: the four-sub-frame readout and the single
  // 20 ms sub-frame readout agree on the sub-frame that wins. The override of a
  // real tick is checked in [5] with a checkpoint whose act head says SILENT.
  {
    Rng probe_rng(777);
    fornace_voice::ReflexProbe hit;
    std::vector<float> buf(4 * 896);
    for (int trial = 0; trial < 200 && hit.best_act < 0; ++trial) {
      for (auto& v : buf) v = 3.0f * probe_rng.uniform();
      hit = engine.probe_reflex(mx::array(buf.data(), mx::Shape{1, 4, 896}, mx::float32));
    }
    bool reflex_ok = hit.best_act >= 0;
    if (reflex_ok) {
      std::vector<float> row(buf.begin() + static_cast<long>(hit.subframe * 896),
                             buf.begin() + static_cast<long>((hit.subframe + 1) * 896));
      const fornace_voice::ReflexProbe one =
          engine.reflex_step(mx::array(row.data(), mx::Shape{1, 1, 896}, mx::float32));
      std::printf("  reflex probe: best %s %.3f at sub-frame %d; reflex_step on that sub-frame: "
                  "%s %.3f\n",
                  fornace_voice::vocal_act_name(hit.best_act), static_cast<double>(hit.best_score),
                  hit.subframe, fornace_voice::vocal_act_name(one.best_act),
                  static_cast<double>(one.best_score));
      reflex_ok = one.n_subframes == 1 && one.best_act == hit.best_act &&
                  std::fabs(one.best_score - hit.best_score) < 1e-3f;
    }
    check(reflex_ok, "reflex head reads the same sub-frame at the 20 ms cadence");
  }

  // The AEC inside the tick must actually be cancelling the injected echo.
  if (logs.size() >= 8) {
    double tail = 0.0;
    const size_t tail_n = std::min<size_t>(4, logs.size());
    for (size_t i = logs.size() - tail_n; i < logs.size(); ++i) tail += logs[i].aec_erle_db;
    tail /= static_cast<double>(tail_n);
    std::printf("  AEC ERLE inside the tick: %.1f dB (mean of the last %zu ticks)\n", tail, tail_n);
    check(tail > 8.0, "in-tick AEC cancels the injected speaker echo");
  }
}

// ---------------------------------------------------------------------------
// 4. C ABI: mic PCM in, speaker PCM out
// ---------------------------------------------------------------------------

// Near-end speech plus the echo of the engine's own voice: each tick's far-end
// reference is the block the previous render produced, and the mic hears it
// through a room response. The speaker stream must be the offline decode of the
// latents the ticks returned, shaped by their v_t decisions and resampled the
// same way, one tick late (the decoder's lookahead).
void test_c_abi(const std::string& model_dir, const std::string& duplex_dir, const char* dtype) {
  std::printf("\n[4] C ABI (fvd_*): mic PCM in, speaker PCM out\n");
  fvd_config_t cfg = fvd_config_default();
  cfg.model_dir = model_dir.c_str();
  cfg.duplex_dir = duplex_dir.c_str();
  cfg.dtype = dtype;
  char err[512] = {0};
  fvd_engine_t* eng = fvd_engine_create(&cfg, err, sizeof(err));
  if (eng == nullptr || !fvd_prefill(eng, nullptr, err, sizeof(err))) {
    std::printf("  FAIL fvd_engine_create/fvd_prefill: %s\n", err);
    ++test::g_checks;
    ++test::g_failures;
    fvd_engine_destroy(eng);
    return;
  }

  constexpr int kTicks = 10;
  constexpr int kSilentTick = 6;
  Rng audio_rng(77);
  const std::vector<float> near_end = speech_like(kTicks * kTickIn, audio_rng, 140.0);
  Rng ir_rng(9);
  const std::vector<float> rir = room_impulse(800, 96, 0.15, ir_rng);
  std::vector<float> played(kTickIn, 0.0f);  // the speaker stream; block t plays during tick t
  std::vector<float> mic(kTickIn);
  std::vector<float> pcm48(kTickIn);
  std::vector<float> latents;
  std::vector<float> gain_db;
  std::vector<int> silent;
  bool ticks_ok = true;
  bool blocks_ok = true;
  int32_t covert[2] = {42, -1};
  for (int t = 0; t < kTicks; ++t) {
    for (int i = 0; i < kTickIn; ++i) {
      const int64_t at = static_cast<int64_t>(t) * kTickIn + i;
      double echo = 0.0;
      for (size_t j = 0; j < rir.size() && static_cast<int64_t>(j) <= at; ++j) {
        echo += static_cast<double>(rir[j]) * played[static_cast<size_t>(at - static_cast<int64_t>(j))];
      }
      mic[static_cast<size_t>(i)] =
          0.4f * near_end[static_cast<size_t>(at)] + static_cast<float>(echo);
    }
    fvd_tick_in_t in{};
    in.mic_48k = mic.data();
    in.mic_len = mic.size();
    in.far_48k = played.data() + static_cast<size_t>(t) * kTickIn;
    in.covert_ids = covert;
    in.n_covert = t % 2 == 0 ? 1 : 0;
    in.force_act = t == kSilentTick ? fornace_voice::kVocalActSilent : fornace_voice::kVocalActBackchannel;
    fvd_tick_out_t out{};
    const bool ok = fvd_tick(eng, &in, &out, err, sizeof(err)) != 0;
    if (!ok) std::printf("  FAIL fvd_tick %d: %s\n", t, err);
    const bool finite = all_finite(std::vector<float>(out.latent, out.latent + 64)) &&
                        all_finite(std::vector<float>(out.kappa, out.kappa + 4));
    ticks_ok = ticks_ok && ok && finite && out.slots == 4 && out.tick == t &&
               out.dit_ran == (t != kSilentTick ? 1 : 0) &&
               out.user_44k_len == static_cast<size_t>(kTickOut);
    latents.insert(latents.end(), out.latent, out.latent + 64);
    gain_db.push_back(out.gain_db);
    silent.push_back(out.silent);

    size_t len = 0;
    const bool rendered =
        fvd_render_output(eng, pcm48.data(), pcm48.size(), &len, err, sizeof(err)) != 0;
    if (!rendered) std::printf("  FAIL fvd_render_output %d: %s\n", t, err);
    blocks_ok = blocks_ok && rendered && len == static_cast<size_t>(kTickIn) &&
                all_finite(std::vector<float>(pcm48.begin(), pcm48.begin() + static_cast<long>(len)));
    played.insert(played.end(), pcm48.begin(), pcm48.begin() + static_cast<long>(len));
  }
  {
    size_t len = 0;
    const bool again =
        fvd_render_output(eng, pcm48.data(), pcm48.size(), &len, err, sizeof(err)) != 0;
    check(!again && std::string(err).find("render_output") != std::string::npos,
          "fvd_render_output without a new tick is refused through err_buf");
  }
  fvd_engine_destroy(eng);
  check(ticks_ok, "fvd_tick runs 10 ticks on mic PCM alone (4 slots, finite m_t and kappa_t)");
  check(blocks_ok, "fvd_render_output returns one finite 3840-sample block per tick");

  // played = [reference of tick 0 | block rendered after tick 0 | ...].
  const std::vector<float> speaker(played.begin() + kTickIn, played.end());
  double first_peak = 0.0;
  for (int i = 0; i < kTickIn; ++i) {
    first_peak = std::max(first_peak, static_cast<double>(std::fabs(speaker[static_cast<size_t>(i)])));
  }
  check(first_peak == 0.0, "the first speaker block is silence (one latent of decoder lookahead)");

  fornace_voice::VaeDecoder decoder;
  decoder.load(fornace_voice::load_model_weights(model_dir),
               std::string(dtype) == "fp32" ? mx::float32 : mx::bfloat16);
  const std::vector<float> full =
      decoder.decode_full(mx::array(latents.data(), mx::Shape{1, kTicks, 64}, mx::float32));
  fornace_voice::OutputGainStage gain;
  gain.init(kTickRate);
  std::vector<float> ref44(static_cast<size_t>(kTickOut), 0.0f);
  for (int k = 0; k + 1 < kTicks; ++k) {
    std::vector<float> block(full.begin() + static_cast<long>(k) * kTickOut,
                             full.begin() + static_cast<long>(k + 1) * kTickOut);
    gain.update(gain_db[static_cast<size_t>(k)], silent[static_cast<size_t>(k)] != 0);
    gain.apply(block.data(), block.size());
    ref44.insert(ref44.end(), block.begin(), block.end());
  }
  fornace_voice::PolyphaseResampler up;
  up.init(kTickRate, kMicRate);
  std::vector<float> ref48;
  up.process(ref44.data(), ref44.size(), ref48);
  double energy = 0.0, noise = 0.0, voiced = 0.0;
  for (size_t i = 0; i < std::min(ref48.size(), speaker.size()); ++i) {
    const double d = static_cast<double>(speaker[i]) - ref48[i];
    energy += static_cast<double>(ref48[i]) * ref48[i];
    noise += d * d;
  }
  for (int k = 1; k < kTicks; ++k) {
    if (k - 1 == kSilentTick) continue;
    voiced = std::max(voiced, rms_range(speaker, static_cast<size_t>(k) * kTickIn,
                                        static_cast<size_t>(k + 1) * kTickIn));
  }
  const double snr = 10.0 * std::log10(energy / std::max(noise, 1e-30));
  std::printf("  speaker stream %zu samples, loudest voiced block rms %.4f; vs offline "
              "decode_full + v_t gain + 44.1 -> 48 kHz: SNR %.2f dB\n",
              speaker.size(), voiced, snr);
  check(ref48.size() == speaker.size() && voiced > 1e-3 && snr > 30.0,
        "speaker PCM is the decoded m_t stream with its v_t gain (SNR > 30 dB)");
}

// ---------------------------------------------------------------------------
// 5. Head checkpoint loading
// ---------------------------------------------------------------------------

// The shipped checkpoint with `overrides` replacing (or, when null, removing) tensors.
std::unordered_map<std::string, mx::array> heads_with(
    const std::string& duplex_dir,
    const std::vector<std::pair<std::string, std::optional<mx::array>>>& overrides) {
  auto t = mx::load_safetensors(duplex_dir + "/duplex_heads.safetensors").first;
  for (const auto& [key, value] : overrides) {
    t.erase(key);
    if (value) t.emplace(key, *value);
  }
  return t;
}

void test_head_checkpoint(const std::string& model_dir, const std::string& duplex_dir,
                          const char* dtype) {
  namespace fs = std::filesystem;
  std::printf("\n[5] duplex_heads.safetensors loading\n");
  const fs::path root = fs::temp_directory_path() / "fornace-voice-test-duplex-heads";
  std::error_code ec;
  fs::remove_all(root, ec);
  for (const char* sub : {"incomplete", "loaded", "biased", "silent"}) {
    fs::create_directories(root / sub, ec);
  }
  if (ec) {
    std::printf("  FAIL cannot create %s: %s\n", root.c_str(), ec.message().c_str());
    ++test::g_checks;
    ++test::g_failures;
    return;
  }
  const mx::Dtype dt = (std::string(dtype) == "fp32") ? mx::float32 : mx::bfloat16;

  // A missing or incomplete checkpoint must fail before the trunk is loaded.
  mx::save_safetensors((root / "incomplete/duplex_heads.safetensors").string(),
                       heads_with(duplex_dir, {{"mu_sil", std::nullopt}}));
  for (const char* sub : {"absent", "incomplete"}) {
    fornace_voice::DuplexConfig bad;
    bad.model_dir = model_dir;
    bad.duplex_dir = (root / sub).string();
    bad.dtype = dt;
    bool threw = false;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      fornace_voice::FornaceVoiceDuplex probe;
      probe.load(bad);
    } catch (const std::exception&) {
      threw = true;
    }
    const double fail_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  %s checkpoint: threw after %.1f ms\n", sub, fail_ms);
    check(threw && fail_ms < 250.0, std::string(sub) + " head checkpoint fails fast");
  }

  // Overrides: zero act weights with a YIELD bias, a known prior and silence prototype.
  std::vector<float> mu(64, 0.5f);
  std::vector<float> act_w(8 * 896, 0.0f);
  std::vector<float> bias(8, 0.0f);
  bias[3] = 5.0f;  // YIELD
  std::vector<float> prior(8);
  for (int i = 0; i < 8; ++i) prior[static_cast<size_t>(i)] = -0.1f * static_cast<float>(i);
  std::vector<std::pair<std::string, std::optional<mx::array>>> overrides = {
      {"mu_sil", mx::array(mu.data(), mx::Shape{1, 1, 64}, mx::float32)},
      {"vocal_act.weight", mx::array(act_w.data(), mx::Shape{8, 896}, mx::float32)},
      {"vocal_act.bias", mx::array(bias.data(), mx::Shape{8}, mx::float32)},
      {"act_prior_log", mx::array(prior.data(), mx::Shape{8}, mx::float32)}};
  mx::save_safetensors((root / "loaded/duplex_heads.safetensors").string(),
                       heads_with(duplex_dir, overrides));
  std::vector<float> silent_bias(8, 0.0f);
  silent_bias[fornace_voice::kVocalActSilent] = 5.0f;
  auto silent_overrides = overrides;
  silent_overrides[2].second = mx::array(silent_bias.data(), mx::Shape{8}, mx::float32);
  mx::save_safetensors((root / "silent/duplex_heads.safetensors").string(),
                       heads_with(duplex_dir, silent_overrides));
  std::vector<float> big(896, 8.0f);
  overrides.emplace_back("E_kappa.bias", mx::array(big.data(), mx::Shape{896}, mx::float32));
  overrides.emplace_back("E_f0.bias", mx::array(big.data(), mx::Shape{896}, mx::float32));
  mx::save_safetensors((root / "biased/duplex_heads.safetensors").string(),
                       heads_with(duplex_dir, overrides));

  // reflex_override off isolates the act decision from the reflex gate.
  auto load = [&](const char* sub, bool reflex_override) {
    fornace_voice::DuplexConfig cfg;
    cfg.model_dir = model_dir;
    cfg.duplex_dir = (root / sub).string();
    cfg.dtype = dt;
    cfg.reflex_override = reflex_override;
    auto engine = std::make_unique<fornace_voice::FornaceVoiceDuplex>();
    engine->load(cfg);
    engine->prefill(nullptr);
    return engine;
  };
  Rng rng(5);
  const std::vector<float> mic = speech_like(kTickIn, rng);
  const std::vector<float> far(kTickIn, 0.0f);
  auto run_tick = [&](fornace_voice::FornaceVoiceDuplex& engine) {
    fornace_voice::DuplexTickInput in;
    in.mic_48k = mic.data();
    in.far_48k = far.data();
    return engine.tick(in);
  };

  auto engine = load("loaded", false);
  const std::vector<float> mu_loaded = vec_of(engine->silence_prototype());
  bool mu_ok = mu_loaded.size() == 64;
  for (float v : mu_loaded) mu_ok = mu_ok && v == 0.5f;
  check(mu_ok, "mu_sil round-trips exactly from the checkpoint");

  const std::vector<float>& prior_loaded = engine->act_prior_log();
  bool prior_ok = prior_loaded.size() == 8;
  for (int i = 0; i < 8 && prior_ok; ++i) {
    prior_ok = std::fabs(prior_loaded[static_cast<size_t>(i)] - prior[static_cast<size_t>(i)]) <
               1e-6f;
  }
  check(prior_ok, "act prior log round-trips exactly");

  // The loaded act bias must reach the decision path: YIELD wins on its own.
  fornace_voice::DuplexTickOutput out = run_tick(*engine);
  std::printf("  loaded-bias act: natural %s, emitted %s, DiT ran %d\n",
              fornace_voice::vocal_act_name(out.heads.natural_act), fornace_voice::vocal_act_name(out.heads.act),
              out.dit_ran ? 1 : 0);
  check(out.heads.natural_act == fornace_voice::kVocalActYield && out.dit_ran && !out.heads.silent,
        "loaded act bias changes the decoded act and runs the DiT");
  check(out.heads.covert_token == -1 && out.heads.covert_prob == 0.0f &&
            !out.heads.covert_complete,
        "without covert_text.weight the covert readout stays off");

  // E_kappa.bias / E_f0.bias must reach the slot construction: the only difference
  // between the two checkpoints is those two 896-wide bias vectors.
  auto biased = load("biased", false);
  fornace_voice::DuplexTickOutput out_b = run_tick(*biased);
  const std::vector<float> z_plain = vec_of(out.z);
  const std::vector<float> z_b = vec_of(out_b.z);
  double diff = 0.0;
  for (size_t i = 0; i < std::min(z_plain.size(), z_b.size()); ++i) {
    diff = std::max(diff, std::fabs(static_cast<double>(z_plain[i]) - z_b[i]));
  }
  std::printf("  E_kappa/E_f0 bias shipped vs 8: max |z difference| %.4f\n", diff);
  check(diff > 0.01, "E_kappa.bias / E_f0.bias enter the slot path");

  // Reflex override on a real tick: the act head says SILENT, so the gate would
  // emit the silence prototype. A first pass with an unreachable threshold reads
  // the 20 ms head on the encoder's own 50 Hz states; after a reset the same tick
  // runs with the threshold just under that score, and the pre-trigger must beat
  // the gate and run the DiT.
  {
    auto quiet = load("silent", true);
    quiet->set_reflex_threshold(1.01f);
    const fornace_voice::DuplexTickOutput gated = run_tick(*quiet);
    quiet->reset();
    quiet->prefill(nullptr);
    quiet->set_reflex_threshold(gated.heads.reflex_best_score - 1e-4f);
    const fornace_voice::DuplexTickOutput fired = run_tick(*quiet);
    std::printf("  gated tick: %s, best reflex %s %.3f at sub-frame %d -> fired %s at sub-frame "
                "%d, act %s, DiT ran %d\n",
                fornace_voice::vocal_act_name(gated.heads.act),
                fornace_voice::vocal_act_name(gated.heads.reflex_best_act),
                static_cast<double>(gated.heads.reflex_best_score), gated.heads.reflex_subframe,
                fornace_voice::vocal_act_name(fired.heads.reflex_act), fired.heads.reflex_subframe,
                fornace_voice::vocal_act_name(fired.heads.act), fired.dit_ran ? 1 : 0);
    check(gated.heads.silent && !gated.dit_ran && gated.heads.reflex_best_act >= 0 &&
              fired.heads.natural_act == fornace_voice::kVocalActSilent && fired.heads.reflex_fired &&
              fired.heads.act == gated.heads.reflex_best_act && fired.dit_ran &&
              !fired.heads.silent,
          "a reflex hit on the encoder's 50 Hz states overrides the silence gate");
  }

  fs::remove_all(root, ec);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model_dir = test::model_dir();
  const std::string duplex_dir = test::duplex_dir();
  std::string dtype = "";
  int n_ticks = 12;
  bool use_cpu = false;
  bool run_c_abi = true;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dtype" && i + 1 < argc) dtype = argv[++i];
    else if (a == "--ticks" && i + 1 < argc) n_ticks = std::max(2, std::atoi(argv[++i]));
    else if (a == "--no-c-abi") run_c_abi = false;
    else if (a == "--cpu") use_cpu = true;
    else if (a == "--gpu") use_cpu = false;
    else {
      std::printf("usage: %s [--cpu|--gpu] [--dtype bf16|fp32] [--ticks N] [--no-c-abi]\n",
                  argv[0]);
      return 2;
    }
  }

  if (use_cpu) mx::set_default_device(mx::Device(mx::Device::cpu));
  if (dtype.empty()) dtype = use_cpu ? "fp32" : "bf16";

  std::printf("mlx %s, default device %s\n", mx::version(),
              mx::default_device().type == mx::Device::cpu ? "cpu" : "gpu");
  std::printf("model %s\nduplex %s\n", model_dir.c_str(), duplex_dir.c_str());

  test_aec();
  test_aec_double_talk();
  test_resampler();
  test_kappa();
  test_duplex_ticks(model_dir, duplex_dir, dtype.c_str(), n_ticks);
  test_kv_ring_rope();
  if (run_c_abi) {
    test_c_abi(model_dir, duplex_dir, dtype.c_str());
    test_head_checkpoint(model_dir, duplex_dir, dtype.c_str());
  }
  return test::summary();
}
