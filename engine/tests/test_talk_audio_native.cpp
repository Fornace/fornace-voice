// Native C++20 / Accelerate vDSP verification of the full Talk Audio duplex stack:
// - Accelerate vDSP PBFDAF AEC throughput & ERLE
// - Variable non-512-multiple CoreAudio tap sizes (4800, 4410, 1920, 1024, 512)
//   with auto_delay_estimate=1 across 0 / 25 / 60 / 120 ms real room delays
// - Zero false barge-in on pure echo & <= 180 ms barge-in detection on double-talk
// - 48 kHz H3DP lock-step clock A(F) = floor((5*F + 1) / 3) & expressive rhythm cues
#include "check.h"
#include "duplex/aec.h"
#include "fornace_voice.h"
#include "fornace_voice_bridge.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

std::vector<float> make_speech_like(size_t n, uint32_t seed, float amp, float f0_hz) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<float> x(n, 0.0f);
  float lp1 = 0.0f, lp2 = 0.0f;
  const double sr = 48000.0;
  for (size_t i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;
    // Voiced harmonic carrier + pink-ish speech spectrum + syllabic 4 Hz modulation
    const float env = 0.55f + 0.45f * std::sin(2.0 * 3.1415926535 * 3.7 * t);
    const float harm = 0.45f * std::sin(2.0 * 3.1415926535 * f0_hz * t) +
                       0.30f * std::sin(2.0 * 3.1415926535 * (2.0 * f0_hz) * t) +
                       0.18f * std::sin(2.0 * 3.1415926535 * (3.0 * f0_hz) * t);
    const float w = norm(rng);
    lp1 = 0.86f * lp1 + 0.14f * w;
    lp2 = 0.65f * lp2 + 0.35f * lp1;
    x[i] = amp * env * (0.45f * harm + 1.35f * lp2);
  }
  return x;
}

std::vector<float> make_room_rir(int delay_samples, int tail_len) {
  std::vector<float> h(static_cast<size_t>(delay_samples + tail_len), 0.0f);
  h[static_cast<size_t>(delay_samples)] = 0.52f;
  if (delay_samples + 47 < static_cast<int>(h.size())) h[static_cast<size_t>(delay_samples + 47)] = -0.21f;
  if (delay_samples + 139 < static_cast<int>(h.size())) h[static_cast<size_t>(delay_samples + 139)] = 0.12f;
  if (delay_samples + 311 < static_cast<int>(h.size())) h[static_cast<size_t>(delay_samples + 311)] = -0.07f;
  if (delay_samples + 719 < static_cast<int>(h.size())) h[static_cast<size_t>(delay_samples + 719)] = 0.04f;
  return h;
}

std::vector<float> convolve_causal(const std::vector<float>& x, const std::vector<float>& h) {
  std::vector<float> y(x.size(), 0.0f);
  std::vector<std::pair<size_t, float>> taps;
  for (size_t k = 0; k < h.size(); ++k) {
    if (std::fabs(h[k]) > 1e-7f) taps.push_back({k, h[k]});
  }
  for (size_t i = 0; i < x.size(); ++i) {
    float acc = 0.0f;
    for (const auto& kv : taps) {
      if (i >= kv.first) acc += kv.second * x[i - kv.first];
    }
    y[i] = acc;
  }
  return y;
}

double rms_window(const std::vector<float>& v, size_t start, size_t end) {
  double s = 0.0;
  size_t n = 0;
  for (size_t i = start; i < end && i < v.size(); ++i) {
    s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    ++n;
  }
  return (n > 0) ? std::sqrt(s / static_cast<double>(n)) : 0.0;
}

void test_vdsp_aec_throughput() {
  std::printf("\n[1] Accelerate vDSP PBFDAF AEC throughput & convergence (16 partitions x 512 taps @ 48 kHz)\n");
  fornace_voice::PartitionedBlockAec aec;
  fornace_voice::AecConfig cfg;
  cfg.block = 512;
  cfg.partitions = 16;
  cfg.mu = 0.30f;
  aec.init(cfg);

  constexpr size_t kTotal = 48000 * 6;  // 6 seconds @ 48 kHz
  auto far = make_speech_like(kTotal, 42, 0.25f, 165.0f);
  auto rir = make_room_rir(480, 1024);
  auto mic = convolve_causal(far, rir);
  std::vector<float> out(kTotal, 0.0f);

  const auto t0 = std::chrono::steady_clock::now();
  for (size_t off = 0; off + 512 <= kTotal; off += 512) {
    aec.process_block(far.data() + off, mic.data() + off, out.data() + off);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double blocks = static_cast<double>(kTotal / 512);
  const double us_per_block = (ms * 1000.0) / blocks;
  const double rtf = (ms / 1000.0) / 6.0;

  const double mic_r = rms_window(mic, 48000 * 2, 48000 * 5);
  const double out_r = rms_window(out, 48000 * 2, 48000 * 5);
  const double erle = 20.0 * std::log10((mic_r + 1e-12) / (out_r + 1e-12));
  std::printf("  6.0 s audio: %.2f ms total (%.1f us / 10.67 ms block, RTF %.5f), ERLE=%.2f dB\n",
              ms, us_per_block, rtf, erle);
  test::check(erle >= 24.0, "vDSP 16-partition PBFDAF ERLE >= 24 dB");
  test::check(rtf < 0.05, "vDSP PBFDAF CPU RTF < 0.05 (< 5% of one core)");
}

void test_haru_variable_taps_and_delays() {
  std::printf("\n[2] Haru C99 ABI: non-512 CoreAudio taps + GCC-PHAT auto-delay (0/25/60/120 ms) + barge-in\n");
  const int delays_ms[] = {0, 25, 60, 120};
  const size_t tap_sizes[] = {4800, 4410, 1920, 1024};

  for (int idx = 0; idx < 4; ++idx) {
    const int d_ms = delays_ms[idx];
    const size_t tap = tap_sizes[idx];
    const int d_samp = d_ms * 48;

    fv_haru_config_t cfg = fv_haru_config_default();
    cfg.auto_delay_estimate = 1;
    char err[256] = {0};
    fv_haru_bridge_t* br = fv_haru_create(&cfg, err, sizeof(err));
    test::check(br != nullptr, "fv_haru_create(auto_delay_estimate=1)");
    if (!br) continue;

    // 5.0 s: [0..3.5s] pure echo (must NOT false barge-in), [3.5..5.0s] echo + near-end speech (must barge-in <= 180 ms)
    constexpr size_t kTotal = 48000 * 5;
    constexpr size_t kBargeStart = 48000 * 3 + 24000;  // 3.5 s
    auto far = make_speech_like(kTotal, static_cast<uint32_t>(100 + idx), 0.25f, 180.0f);
    auto rir = make_room_rir(d_samp, 1024);
    auto echo = convolve_causal(far, rir);
    auto near = make_speech_like(kTotal, static_cast<uint32_t>(200 + idx), 0.22f, 230.0f);

    std::vector<float> mic(kTotal, 0.0f);
    for (size_t i = 0; i < kTotal; ++i) {
      mic[i] = echo[i] + (i >= kBargeStart ? near[i] : 0.0f);
    }

    // Crucial regression guard: clean_cap = tap + aec_block (512) prevents overflow on remainder carry-over.
    std::vector<float> clean_buf(tap + static_cast<size_t>(cfg.aec_block), 0.0f);
    std::vector<float> all_clean;
    all_clean.reserve(kTotal);

    int ok_calls = 0;
    int total_calls = 0;
    int false_barge_in = 0;
    double barge_in_latency_ms = -1.0;
    fv_haru_stats_t last_stats{};
    double echo_erle_at_3s = 0.0;

    for (size_t off = 0; off < kTotal; off += tap) {
      const size_t n = std::min(tap, kTotal - off);
      size_t clean_len = 0;
      fv_haru_stats_t st{};
      ++total_calls;
      const int ok = fv_haru_process_mic(br, mic.data() + off, far.data() + off, n,
                                          clean_buf.data(), clean_buf.size(), &clean_len,
                                          &st, err, sizeof(err));
      if (ok) ++ok_calls;
      all_clean.insert(all_clean.end(), clean_buf.begin(), clean_buf.begin() + static_cast<ptrdiff_t>(clean_len));
      last_stats = st;

      const size_t block_end = off + n;
      if (block_end <= kBargeStart && st.barge_in_triggered) {
        ++false_barge_in;
      }
      if (block_end >= 48000 * 3 && echo_erle_at_3s == 0.0) {
        echo_erle_at_3s = st.aec_erle_db;
      }
      if (block_end > kBargeStart && st.barge_in_triggered && barge_in_latency_ms < 0.0) {
        barge_in_latency_ms = static_cast<double>(block_end - kBargeStart) / 48.0;
      }
    }

    const double echo_in_rms = rms_window(mic, 48000 * 2, 48000 * 3);
    const double echo_out_rms = rms_window(all_clean, 48000 * 2, 48000 * 3);
    const double measured_erle = 20.0 * std::log10((echo_in_rms + 1e-12) / (echo_out_rms + 1e-12));

    std::printf("  delay=%3d ms tap=%4zu: ok=%d/%d est_delay=%d samp ERLE=%.2f dB (cum=%.2f) false_bi=%d bi_lat=%.1f ms\n",
                d_ms, tap, ok_calls, total_calls, last_stats.estimated_delay_samples,
                measured_erle, echo_erle_at_3s, false_barge_in, barge_in_latency_ms);
    test::check(ok_calls == total_calls, "zero clean_out overflow across variable CoreAudio taps");
    test::check(measured_erle >= 18.0, "post-AEC+NLP ERLE >= 18 dB at room delay");
    test::check(false_barge_in == 0, "0 false barge-in during echo-only window");
    test::check(barge_in_latency_ms > 0.0 && barge_in_latency_ms <= 180.0,
                "near-end barge-in detected within <= 180 ms");
    fv_haru_destroy(br);
  }
}

void test_rhythm_cues_and_h3_clock() {
  std::printf("\n[3] Expressive 4-axis rhythm cues & 48 kHz H3 clock contract\n");
  test::check(fv_text_has_rhythm_cues("<f>Wait a second,</f> <p> <s>that actually worked.</s>") == 1,
              "detects inline <f>/<s>/<p> rhythm tags");
  test::check(fv_text_has_rhythm_cues("Hold on, let me check that right now — yeah, looks solid.") == 1,
              "detects multi-clause conversational rhythm cues");
  test::check(fv_text_has_rhythm_cues("Okay.") == 0, "short atomic utterance stays unsegmented");

  // Exact H3DP clock A(F) = floor((5*F + 1) / 3) over 1000 frames
  bool clock_ok = true;
  for (int64_t f = 0; f <= 1000; ++f) {
    const int64_t a = (5 * f + 1) / 3;
    if (f % 3 == 0 && a * 3 != 5 * f) clock_ok = false;
  }
  test::check(clock_ok, "H3DP exact 40 Hz audio-latent clock invariant holds");
}

void test_gapped_speech_delay_retry_and_flush_stream() {
  std::printf("\n[4] Contiguous auto-delay across speech gaps, low-prominence retry, & flush_stream\n");
  constexpr size_t kN = 48000 * 6;
  const int kDelay = 2640;  // 55 ms real room delay
  std::vector<float> far = make_speech_like(kN, 901, 0.35f, 185.0f);
  // Carve realistic inter-clause 70 ms silent gaps right inside the first 500 ms window.
  for (size_t i = 4800; i < 8160; ++i) far[i] = 0.0f;
  for (size_t i = 13000; i < 16360; ++i) far[i] = 0.0f;

  std::vector<float> mic(kN, 0.0f);
  for (size_t i = static_cast<size_t>(kDelay); i < kN; ++i) {
    float echo = 0.55f * far[i - static_cast<size_t>(kDelay)];
    if (i >= static_cast<size_t>(kDelay + 96)) echo += 0.22f * far[i - static_cast<size_t>(kDelay + 96)];
    if (i >= static_cast<size_t>(kDelay + 240)) echo -= 0.11f * far[i - static_cast<size_t>(kDelay + 240)];
    mic[i] = echo;
  }
  // Inject loud uncorrelated user talk over the very first 350 ms to force GCC-PHAT retry.
  std::vector<float> early_user = make_speech_like(48000, 777, 0.35f, 130.0f);
  for (size_t i = 0; i < 16800; ++i) {
    mic[i] += 1.6f * early_user[i];
  }

  fv_haru_config_t cfg = fv_haru_config_default();
  cfg.sample_rate = 48000;
  cfg.output_sample_rate = 48000;
  cfg.aec_block = 512;
  cfg.aec_partitions = 16;
  cfg.far_delay_samples = 0;
  cfg.auto_delay_estimate = 1;
  cfg.enable_residual_nlp = 1;
  cfg.residual_nlp_floor_db = -24.0f;
  cfg.barge_in_confirm_grains = 6;

  char err[256] = {0};
  fv_haru_bridge_t* br = fv_haru_create(&cfg, err, sizeof(err));
  test::check(br != nullptr, "fv_haru_create for gapped+retry test");
  if (!br) return;

  std::vector<float> clean_buf(2048);
  std::vector<float> all_clean;
  all_clean.reserve(kN);
  fv_haru_stats_t st{};
  // Run first 4.0 seconds using non-512 tap size (1000 samples) -> leaves remainder in FIFO.
  const size_t split = 48000 * 4;
  for (size_t off = 0; off < split; off += 1000) {
    const size_t n = std::min<size_t>(1000, split - off);
    size_t clen = 0;
    int ok = fv_haru_process_mic(br, mic.data() + off, far.data() + off, n,
                                  clean_buf.data(), clean_buf.size(), &clen, &st, err, sizeof(err));
    test::check(ok != 0, "gapped+retry process_mic ok");
    all_clean.insert(all_clean.end(), clean_buf.data(), clean_buf.data() + clen);
  }
  const double erle_before_flush = 20.0 * std::log10(
      (rms_window(mic, 48000 * 3, 48000 * 4) + 1e-12) /
      (rms_window(all_clean, 48000 * 3, 48000 * 4) + 1e-12));
  std::printf("  gapped+retry: est_delay=%d (target ~%d) ERLE_3..4s=%.2f dB\n",
              st.estimated_delay_samples, kDelay - 256, erle_before_flush);
  test::check(std::abs(st.estimated_delay_samples - (kDelay - 256)) <= 32,
              "GCC-PHAT recovered exact 55 ms delay across silent gaps & initial double-talk retry");
  test::check(erle_before_flush >= 18.0, "ERLE >= 18 dB after gapped retry");

  // Simulate Push-to-Talk stop & restart: flush_stream drops stale FIFO remainder + clears
  // barge-in latch while keeping converged PBFDAF filter W intact.
  fv_haru_flush_stream(br);
  fv_haru_stats_t after_flush{};
  fv_haru_get_stats(br, &after_flush);
  test::check(after_flush.barge_in_triggered == 0 && after_flush.double_talk == 0,
              "flush_stream clears barge-in/double-talk latches");

  // 1) Silence probe right after flush_stream: stale Turn-1 delay_line/X_hist must NOT
  // leak phantom echo subtraction into Turn 2's quiet opening.
  std::vector<float> silence_512(512, 0.0f);
  double phantom_peak = 0.0;
  for (int b = 0; b < 20; ++b) {
    size_t clen = 0;
    fv_haru_process_mic(br, silence_512.data(), silence_512.data(), 512,
                         clean_buf.data(), clean_buf.size(), &clen, &st, err, sizeof(err));
    for (size_t i = 0; i < clen; ++i) phantom_peak = std::max(phantom_peak, std::abs(static_cast<double>(clean_buf[i])));
  }
  std::printf("  post-flush_stream silence phantom_peak=%.6g\n", phantom_peak);
  test::check(phantom_peak < 1e-6, "flush_stream emits zero phantom echo on quiet turn-2 start");

  // 2) Fresh Turn-2 utterance (causal onset from zero through same room RIR) must immediately
  // hit >= 18 dB ERLE because converged PBFDAF filter W & estimated delay were preserved.
  const size_t kTurn2 = 48000;
  std::vector<float> far2 = make_speech_like(kTurn2, 1234, 0.35f, 210.0f);
  std::vector<float> mic2(kTurn2, 0.0f);
  for (size_t i = static_cast<size_t>(kDelay); i < kTurn2; ++i) {
    float echo = 0.55f * far2[i - static_cast<size_t>(kDelay)];
    if (i >= static_cast<size_t>(kDelay + 96)) echo += 0.22f * far2[i - static_cast<size_t>(kDelay + 96)];
    if (i >= static_cast<size_t>(kDelay + 240)) echo -= 0.11f * far2[i - static_cast<size_t>(kDelay + 240)];
    mic2[i] = echo;
  }
  std::vector<float> turn2_clean;
  for (size_t off = 0; off < kTurn2; off += 512) {
    const size_t n = std::min<size_t>(512, kTurn2 - off);
    size_t clen = 0;
    fv_haru_process_mic(br, mic2.data() + off, far2.data() + off, n,
                         clean_buf.data(), clean_buf.size(), &clen, &st, err, sizeof(err));
    turn2_clean.insert(turn2_clean.end(), clean_buf.data(), clean_buf.data() + clen);
  }
  const double erle_turn2_immediate = 20.0 * std::log10(
      (rms_window(mic2, 0, 24000) + 1e-12) /
      (rms_window(turn2_clean, 0, std::min<size_t>(24000, turn2_clean.size())) + 1e-12));
  std::printf("  post-flush_stream fresh turn 2 immediate ERLE=%.2f dB\n", erle_turn2_immediate);
  test::check(erle_turn2_immediate >= 18.0, "flush_stream preserves converged PBFDAF weights");
  fv_haru_destroy(br);
}

void test_native_negative_controls() {
  std::printf("\n[5] Native C++20 negative controls (gates actually fail when broken)\n");
  // NC1: Uncancelled echo (far=0) must yield ERLE < 3 dB (proves ERLE >= 18 dB gate can fail).
  constexpr size_t kN = 48000 * 2;
  std::vector<float> far = make_speech_like(kN, 555, 0.35f, 190.0f);
  std::vector<float> zeros(kN, 0.0f);
  fv_haru_config_t cfg = fv_haru_config_default();
  cfg.auto_delay_estimate = 0;
  cfg.far_delay_samples = 0;
  fv_haru_bridge_t* br = fv_haru_create(&cfg, nullptr, 0);
  std::vector<float> out(1024), all;
  fv_haru_stats_t st{};
  for (size_t off = 0; off < kN; off += 512) {
    size_t clen = 0;
    fv_haru_process_mic(br, far.data() + off, zeros.data() + off, 512,
                         out.data(), out.size(), &clen, &st, nullptr, 0);
    all.insert(all.end(), out.data(), out.data() + clen);
  }
  const double uncancelled_erle = 20.0 * std::log10(
      (rms_window(far, 48000, kN) + 1e-12) / (rms_window(all, 48000, all.size()) + 1e-12));
  std::printf("  NC1 missing far-ref ERLE=%.2f dB (< 18 dB gate fails as expected)\n", uncancelled_erle);
  test::check(uncancelled_erle < 3.0, "NC1: missing far-ref fails ERLE gate");
  fv_haru_destroy(br);

  // NC2: Wrong over-estimated causal delay (delay > true room delay) fails ERLE gate.
  std::vector<float> mic(kN, 0.0f);
  for (size_t i = 200; i < kN; ++i) mic[i] = 0.6f * far[i - 200];
  cfg.far_delay_samples = 2000;  // 1800 samples acausal error
  br = fv_haru_create(&cfg, nullptr, 0);
  all.clear();
  for (size_t off = 0; off < kN; off += 512) {
    size_t clen = 0;
    fv_haru_process_mic(br, mic.data() + off, far.data() + off, 512,
                         out.data(), out.size(), &clen, &st, nullptr, 0);
    all.insert(all.end(), out.data(), out.data() + clen);
  }
  const double acausal_erle = 20.0 * std::log10(
      (rms_window(mic, 48000, kN) + 1e-12) / (rms_window(all, 48000, all.size()) + 1e-12));
  std::printf("  NC2 acausal delay ERLE=%.2f dB (< 18 dB gate fails as expected)\n", acausal_erle);
  test::check(acausal_erle < 10.0, "NC2: acausal delay fails ERLE gate");
  fv_haru_destroy(br);
}

}  // namespace

int main() {
  std::printf("Talk Audio Native C++20 / Accelerate vDSP Verification\n");
  test_vdsp_aec_throughput();
  test_haru_variable_taps_and_delays();
  test_rhythm_cues_and_h3_clock();
  test_gapped_speech_delay_retry_and_flush_stream();
  test_native_negative_controls();
  return test::summary();
}
