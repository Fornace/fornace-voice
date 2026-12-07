// Streaming AudioVAE encoder/decoder against the MLX reference encoder probes
// ($FORNACE_VOICE_ENCODER_ORACLE), produced by fornace_voice from the canonical weights:
//   waveform [1, 28224] (32 frames of 882) -> frames, h_fc1, h_fc2, h_enc,
//   h_patched [1, 40, 896], h_agg, h_cls [1, 8, 896], h_fc3 [1, 8, 128],
//   latent [1, 8, 64] (with noise [1, 64, 8]), dec_wav [28224].
//
// The streaming decode is verified against decode_full of the same decoder on
// the same latents: the emitted stream is the reference y[:, pad:-pad] grid, so
// the two waveforms must agree sample for sample (corr > 0.9999, SNR > 60 dB,
// and > 100 dB in FP32).
//
// The fp32 sections run on the CPU device by default, where the fp32 probes
// were recorded, so the bit-level oracle gates are active; --gpu runs them on
// Metal and skips those gates. The bf16 section always runs on the GPU, the
// device bf16 serves on.
//
//   test_stream_vae [--cpu|--gpu]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "model/vae_decoder.h"
#include "model/vae_encoder.h"
#include "model/weights.h"

namespace {

struct Metrics {
  size_t n = 0;
  double corr = 0.0;
  double snr_db = -1.0;
  double max_abs = 0.0;
  double ref_peak = 0.0;
};

std::vector<float> to_vec(const mx::array& a) {
  mx::array f = mx::contiguous(mx::astype(a, mx::float32));
  mx::eval(f);
  const float* p = f.data<float>();
  return std::vector<float>(p, p + f.size());
}

Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
  Metrics m;
  if (got.size() != ref.size() || ref.empty()) return m;
  m.n = ref.size();
  double sum_g = 0.0, sum_r = 0.0;
  for (size_t i = 0; i < m.n; ++i) {
    sum_g += got[i];
    sum_r += ref[i];
  }
  const double mean_g = sum_g / m.n, mean_r = sum_r / m.n;
  double cov = 0.0, var_g = 0.0, var_r = 0.0, energy = 0.0, noise = 0.0;
  for (size_t i = 0; i < m.n; ++i) {
    const double g = got[i], r = ref[i];
    cov += (g - mean_g) * (r - mean_r);
    var_g += (g - mean_g) * (g - mean_g);
    var_r += (r - mean_r) * (r - mean_r);
    energy += r * r;
    const double d = g - r;
    noise += d * d;
    m.max_abs = std::max(m.max_abs, std::fabs(d));
    m.ref_peak = std::max(m.ref_peak, std::fabs(r));
  }
  m.corr = (var_g > 0.0 && var_r > 0.0) ? cov / std::sqrt(var_g * var_r) : 0.0;
  m.snr_db = noise > 0.0 ? 10.0 * std::log10(energy / noise)
                         : std::numeric_limits<double>::infinity();
  return m;
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// Independent reference for the model's ISTFT (audio_vae.py istft_reconstruct):
// irfft every frame, overlap-add with the periodic Hann window of length
// n_fft = 4 * hop in double precision, divide by the window envelope, trim
// `pad` = (n_fft-hop)/2 at both ends. mag/phase are [1765, frames] in the
// decoder's layout.
std::vector<float> reference_istft(const std::vector<float>& mag, const std::vector<float>& phase,
                                   int frames) {
  const int n_fft = fornace_voice::kNfft;
  const int hop = fornace_voice::kHop;
  const int pad = fornace_voice::kIstftPad;
  std::vector<float> win(static_cast<size_t>(n_fft));
  for (int n = 0; n < n_fft; ++n) win[static_cast<size_t>(n)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * M_PI * n / n_fft));

  mx::array mg(mag.data(), mx::Shape{1, fornace_voice::kMagBins, frames}, mx::float32);
  mx::array ph(phase.data(), mx::Shape{1, fornace_voice::kMagBins, frames}, mx::float32);
  mx::array re = mx::multiply(mg, mx::cos(ph));
  mx::array im = mx::multiply(mg, mx::sin(ph));
  const mx::array i_unit(mlx::core::complex64_t(0.0f, 1.0f));
  mx::array spec =
      mx::add(mx::astype(re, mx::complex64), mx::multiply(mx::astype(im, mx::complex64), i_unit));
  mx::array ifft = mx::fft::irfft(spec, n_fft, 1);
  const std::vector<float> frame_buf = to_vec(mx::transpose(ifft, {0, 2, 1}));  // [frames][n_fft]

  const int size = (frames - 1) * hop + n_fft;
  std::vector<double> acc(static_cast<size_t>(size), 0.0), env(static_cast<size_t>(size), 0.0);
  for (int t = 0; t < frames; ++t) {
    const int base = t * hop;
    for (int i = 0; i < n_fft; ++i) {
      const double w = win[static_cast<size_t>(i)];
      acc[static_cast<size_t>(base + i)] +=
          static_cast<double>(frame_buf[static_cast<size_t>(t) * n_fft + i]) * w;
      env[static_cast<size_t>(base + i)] += w * w;
    }
  }
  std::vector<float> out(static_cast<size_t>(frames * hop), 0.0f);
  for (int n = 0; n < frames * hop; ++n) {
    out[static_cast<size_t>(n)] =
        static_cast<float>(acc[static_cast<size_t>(n + pad)] /
                           std::max(env[static_cast<size_t>(n + pad)], 1e-11));
  }
  return out;
}

// Streams `latents` [L * 64] through decode_tick_80ms + decode_flush_80ms.
struct Streamed {
  std::vector<float> pcm;
  bool priming_empty = false;  // the first tick only stages frame 0
  bool sizes_ok = true;        // every emission is exactly one tick
  bool finite = true;
  int emissions = 0;
  int64_t tick = 0;
  int64_t emit_tick = 0;
};

Streamed stream_decode(const fornace_voice::VaeDecoder& dec, const std::vector<float>& latents, int rows) {
  Streamed s;
  fornace_voice::DecoderStreamState state;
  std::vector<float> out;
  auto take = [&]() {
    s.sizes_ok = s.sizes_ok && out.size() == static_cast<size_t>(fornace_voice::kTickSamples);
    for (float v : out) s.finite = s.finite && std::isfinite(v);
    s.pcm.insert(s.pcm.end(), out.begin(), out.end());
    ++s.emissions;
  };
  for (int k = 0; k < rows; ++k) {
    mx::array lat(latents.data() + static_cast<size_t>(k) * fornace_voice::kLatentDim,
                  mx::Shape{1, 1, fornace_voice::kLatentDim}, mx::float32);
    dec.decode_tick_80ms(lat, state, out);
    if (out.empty()) {
      if (k == 0) s.priming_empty = true;
      continue;
    }
    take();
  }
  dec.decode_flush_80ms(state, out);
  if (!out.empty()) take();
  s.tick = state.tick;
  s.emit_tick = state.emit_tick;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model_dir = test::model_dir();
  const std::string oracle_path = test::encoder_oracle();
  bool use_gpu = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--gpu") {
      use_gpu = true;
    } else if (a == "--cpu") {
      use_gpu = false;
    } else {
      printf("usage: %s [--cpu|--gpu]\n", argv[0]);
      return 2;
    }
  }

  mx::set_default_device(mx::Device(use_gpu ? mx::Device::gpu : mx::Device::cpu));
  printf("device: %s\nmodel : %s\noracle: %s\n\n", use_gpu ? "gpu" : "cpu",
         model_dir.c_str(), oracle_path.c_str());

  // The fp32 oracle probes were recorded on the CPU device. Metal's fp32 matmul
  // and SDPA kernels reduce in a different order, which measures 2.5e-3 max on
  // the latent (corr 0.9999997) on the same weights - a property of the device,
  // not of the streaming math. Bit-level oracle gates therefore run on the CPU
  // device and are reported as not measured on the GPU rather than loosened into
  // a pass. Self-consistency gates (streaming vs full-sequence on the *same*
  // device) stay active with the device's own kernel-rounding floor.
  const bool cpu_device = !use_gpu;
  const double kernel_tol = cpu_device ? 2e-5 : 1e-2;      // streaming vs full, latent
  const double kernel_rel = cpu_device ? 1e-5 : 5e-3;      // ... relative to the peak
  const double kernel_tol_wide = cpu_device ? 3e-5 : 1e-2;  // 128-frame window eviction
  const double kernel_tol_h50 = cpu_device ? 4e-4 : 1e-2;   // 50 Hz hidden state
  auto gate_oracle = [&](bool ok, const char* what) {
    if (cpu_device) {
      test::check(ok, what);
      return;
    }
    printf("  [SKIP] %s (cpu-device fp32 oracle; not measured on gpu)\n", what);
  };

  auto oracle_load = mx::load_safetensors(oracle_path);
  auto& oracle = oracle_load.first;
  auto field = [&oracle](const std::string& name) -> mx::array {
    auto it = oracle.find(name);
    if (it == oracle.end()) throw std::runtime_error("oracle missing tensor " + name);
    return it->second;
  };
  const fornace_voice::WeightMap weights = fornace_voice::load_model_weights(model_dir);

  const std::vector<float> waveform = to_vec(field("waveform"));
  const std::vector<float> noise = to_vec(field("noise"));  // [1, 64, 8]
  const int frames_ref = field("h_enc").shape(1);
  const int patches_ref = field("latent").shape(1);
  printf("oracle: waveform %zu samples, %d frames, %d patches\n\n", waveform.size(), frames_ref,
         patches_ref);
  mx::array wf(waveform.data(), mx::Shape{1, static_cast<int>(waveform.size())}, mx::float32);
  mx::array nz(noise.data(), mx::Shape{1, fornace_voice::kLatentDim, patches_ref}, mx::float32);
  const std::vector<float> ref_latent = to_vec(field("latent"));

  // -------------------------------------------------------------------------
  // 1. Full-sequence encode against every oracle intermediate (FP32).
  // -------------------------------------------------------------------------
  {
    fornace_voice::VaeEncoder enc;
    fornace_voice::VaeDecoder dec;
    auto t = std::chrono::steady_clock::now();
    enc.load(weights, mx::float32);
    dec.load(weights, mx::float32);
    printf("load (fp32 encoder + decoder): %.1f ms\n", ms_since(t));

    fornace_voice::EncodeProbe probe;
    t = std::chrono::steady_clock::now();
    mx::array latent = enc.encode_full(wf, &nz, &probe);
    printf("\nencode_full: %.1f ms\n", ms_since(t));

    struct Stage {
      const char* name;
      const mx::array* got;
    };
    const std::vector<float> got_latent = to_vec(latent);
    const Stage stages[] = {
        {"frames", &probe.frames},   {"h_fc1", &probe.h_fc1},   {"h_fc2", &probe.h_fc2},
        {"h_enc", &probe.h_enc},     {"h_patched", &probe.h_patched},
        {"h_agg", &probe.h_agg},     {"h_cls", &probe.h_cls},   {"h_fc3", &probe.h_fc3},
        {"latent", &latent},
    };
    for (const Stage& s : stages) {
      const std::vector<float> ref = to_vec(field(s.name));
      const Metrics m = compare(to_vec(*s.got), ref);
      printf("  %-10s max|diff|=%.3e peak=%.3e corr=%.7f\n", s.name, m.max_abs, m.ref_peak, m.corr);
      char msg[160];
      std::snprintf(msg, sizeof(msg), "encode_full %s matches oracle (max|diff| < 1e-4, fp32)",
                    s.name);
      gate_oracle(m.n == ref.size() && m.max_abs < 1e-4, msg);
    }

    // -----------------------------------------------------------------------
    // 2. Streaming encode: 8 ticks of 80 ms must reproduce the full encode.
    // -----------------------------------------------------------------------
    fornace_voice::EncoderStreamState st;
    std::vector<float> stream_latent;
    std::vector<float> stream_h50;
    bool finite = true;
    t = std::chrono::steady_clock::now();
    for (int k = 0; k < patches_ref; ++k) {
      mx::array tick_noise = mx::slice(nz, {0, 0, k}, {1, fornace_voice::kLatentDim, k + 1});
      const std::vector<float> host = to_vec(enc.encode_tick_80ms(
          waveform.data() + static_cast<size_t>(k) * fornace_voice::kTickSamples, st, &tick_noise));
      stream_latent.insert(stream_latent.end(), host.begin(), host.end());
      const std::vector<float> h50 = to_vec(st.h_50hz);
      if (static_cast<int>(h50.size()) != fornace_voice::kEncodeFramesPerTick * fornace_voice::kLmHidden) finite = false;
      stream_h50.insert(stream_h50.end(), h50.begin(), h50.end());
      for (float v : host) finite = finite && std::isfinite(v);
    }
    printf("\nencode_tick_80ms x %d: %.1f ms (%.2f ms/tick)\n", patches_ref, ms_since(t),
           ms_since(t) / patches_ref);

    {
      const Metrics m = compare(stream_latent, got_latent);
      printf("  stream vs full   max|diff|=%.3e corr=%.7f\n", m.max_abs, m.corr);
      // FP32 accumulation order differs between a 4-row and a 32-row matmul, so
      // the residual is rounding noise, not a cache/window error. The per-tick
      // divergence below has to stay flat for the streaming math to be exact.
      test::check(m.n == got_latent.size() && m.max_abs < kernel_tol &&
               m.max_abs < kernel_rel * m.ref_peak,
           cpu_device
               ? "streaming latents equal encode_full latents (max|diff| < 2e-5, < 1e-5 relative)"
               : "streaming latents equal encode_full latents (max|diff| < 1e-2, < 5e-3 relative)");
      const Metrics mo = compare(stream_latent, ref_latent);
      printf("  stream vs oracle max|diff|=%.3e corr=%.7f\n", mo.max_abs, mo.corr);
      gate_oracle(mo.n == ref_latent.size() && mo.max_abs < 1e-4,
                  "streaming latents match oracle (max|diff| < 1e-4)");
    }
    {
      // The 50 Hz frame hidden state is the encoder trunk output, so the
      // concatenation of the ticks must reproduce the oracle h_enc exactly.
      const std::vector<float> ref_enc = to_vec(field("h_enc"));
      const Metrics m = compare(stream_h50, ref_enc);
      printf("  stream h_50hz    max|diff|=%.3e corr=%.7f\n", m.max_abs, m.corr);
      gate_oracle(m.n == ref_enc.size() && m.max_abs < 1e-4,
                  "streaming h_50hz [1, 32, 896] matches oracle h_enc");
      // Divergence from the full-sequence path per tick: a cache, RoPE-offset or
      // sliding-window defect would grow with the tick index.
      double first_tick = 0.0, last_tick = 0.0, all_ticks = 0.0;
      for (int k = 0; k < patches_ref; ++k) {
        double md = 0.0;
        const size_t base = static_cast<size_t>(k) * fornace_voice::kEncodeFramesPerTick * fornace_voice::kLmHidden;
        for (size_t i = 0; i < static_cast<size_t>(fornace_voice::kEncodeFramesPerTick) * fornace_voice::kLmHidden; ++i) {
          md = std::max(md, std::fabs(static_cast<double>(stream_h50[base + i]) -
                                      static_cast<double>(ref_enc[base + i])));
        }
        all_ticks = std::max(all_ticks, md);
        if (k == 0) first_tick = md;
        if (k == patches_ref - 1) last_tick = md;
        printf("  tick %d h_50hz max|diff|=%.2e\n", k, md);
      }
      printf("  h_50hz divergence: tick0=%.2e tick%d=%.2e max=%.2e\n", first_tick,
             patches_ref - 1, last_tick, all_ticks);
      test::check(last_tick <= 4.0 * first_tick + 1e-7,
           "streaming divergence does not grow across ticks (KV cache / RoPE offset exact)");
      test::check(finite, "streaming latents and h_50hz are finite");
      test::check(st.tick == patches_ref, "encoder state advanced exactly 8 ticks");
    }

    // -----------------------------------------------------------------------
    // 2a. n_samples: a short tail is zero padded to the full 4-frame tick.
    // -----------------------------------------------------------------------
    {
      fornace_voice::EncoderStreamState padded_state, short_state;
      std::vector<float> padded(static_cast<size_t>(fornace_voice::kTickSamples), 0.0f);
      std::memcpy(padded.data(), waveform.data(), sizeof(float) * fornace_voice::kFrameSamples);
      mx::array lat_padded = enc.encode_tick_80ms(padded.data(), padded_state);
      mx::array lat_short =
          enc.encode_tick_80ms(waveform.data(), short_state, nullptr, fornace_voice::kFrameSamples);
      const Metrics m = compare(to_vec(lat_short), to_vec(lat_padded));
      printf("\nencode_tick_80ms n_samples=%d: latent max|diff|=%.3e vs zero-padded tick\n",
             fornace_voice::kFrameSamples, m.max_abs);
      test::check(m.n > 0 && m.max_abs == 0.0,
           "n_samples zero padding reproduces the explicitly padded tick bit-exactly");
    }

    // -----------------------------------------------------------------------
    // 2b. Sliding-window eviction: 128 frames (> sliding_window = 64) forces
    // the KV rings of both trunks to drop their oldest entries, and the
    // full-sequence mask now genuinely hides frames older than 64. Streaming
    // must still reproduce the full-sequence latent sequence.
    // -----------------------------------------------------------------------
    {
      const int reps = 4;
      std::vector<float> long_wave = waveform;
      for (int r = 1; r < reps; ++r) long_wave.insert(long_wave.end(), waveform.begin(), waveform.end());
      mx::array wl(long_wave.data(), mx::Shape{1, static_cast<int>(long_wave.size())}, mx::float32);
      mx::array long_noise = mx::tile(nz, {1, 1, reps});
      const int long_patches = patches_ref * reps;

      fornace_voice::EncodeProbe probe_long;
      auto t2 = std::chrono::steady_clock::now();
      const std::vector<float> ref_long = to_vec(enc.encode_full(wl, &long_noise, &probe_long));
      const std::vector<float> ref_long_h50 = to_vec(probe_long.h_enc);
      const double t_full = ms_since(t2);

      fornace_voice::EncoderStreamState st2;
      std::vector<float> got_long, got_long_h50;
      t2 = std::chrono::steady_clock::now();
      for (int k = 0; k < long_patches; ++k) {
        mx::array tick_noise = mx::slice(long_noise, {0, 0, k}, {1, fornace_voice::kLatentDim, k + 1});
        const std::vector<float> host = to_vec(enc.encode_tick_80ms(
            long_wave.data() + static_cast<size_t>(k) * fornace_voice::kTickSamples, st2, &tick_noise));
        got_long.insert(got_long.end(), host.begin(), host.end());
        const std::vector<float> h50 = to_vec(st2.h_50hz);
        got_long_h50.insert(got_long_h50.end(), h50.begin(), h50.end());
      }
      const double t_stream = ms_since(t2);
      printf("\nsliding-window check: %d frames / %d patches (window=64 evicts after tick 16)\n",
             frames_ref * reps, long_patches);
      printf("  encode_full %.1f ms, encode_tick_80ms x%d %.1f ms\n", t_full, long_patches,
             t_stream);
      const Metrics ml = compare(got_long, ref_long);
      const Metrics mh = compare(got_long_h50, ref_long_h50);
      printf("  latents  max|diff|=%.3e rel=%.2e (peak %.3e)\n", ml.max_abs,
             ml.max_abs / ml.ref_peak, ml.ref_peak);
      printf("  h_50hz   max|diff|=%.3e rel=%.2e (peak %.3e)\n", mh.max_abs,
             mh.max_abs / mh.ref_peak, mh.ref_peak);
      test::check(ml.n == ref_long.size() && ml.max_abs < kernel_tol_wide,
           cpu_device
               ? "128-frame streaming latents equal encode_full with eviction active (< 3e-5)"
               : "128-frame streaming latents equal encode_full with eviction active (< 1e-2)");
      test::check(mh.n == ref_long_h50.size() && mh.max_abs < kernel_tol_h50,
           cpu_device
               ? "128-frame streaming h_50hz equals encode_full (< 4e-4)"
               : "128-frame streaming h_50hz equals encode_full (< 1e-2)");
    }

    // -----------------------------------------------------------------------
    // 3. Streaming decode: one latent of lookahead plus one emitted tick of
    //    latency (the flush releases the last tick), on the reference
    //    y[:, pad:-pad] grid of decode_full.
    // -----------------------------------------------------------------------
    t = std::chrono::steady_clock::now();
    const Streamed sd = stream_decode(dec, stream_latent, patches_ref);
    float peak = 0.0f;
    for (float v : sd.pcm) peak = std::max(peak, std::fabs(v));
    printf("\ndecode_tick_80ms x %d + flush: %.1f ms (%.2f ms/tick), %d emissions, "
           "%zu samples, peak %.3e\n", patches_ref, ms_since(t), ms_since(t) / patches_ref,
           sd.emissions, sd.pcm.size(), peak);
    test::check(sd.priming_empty, "the first decode tick only stages frame 0 (one latent of lookahead)");
    test::check(sd.sizes_ok, "every emitted tick is exactly 3528 samples");
    test::check(sd.finite, "streaming decode output is finite (no NaN/Inf)");
    test::check(sd.emissions == patches_ref &&
                    sd.pcm.size() == static_cast<size_t>(frames_ref) * fornace_voice::kHop,
                "streaming decode emits 8 ticks covering 32 frames of 882 samples");
    test::check(sd.emit_tick == patches_ref && sd.tick == patches_ref,
                "decoder state advanced exactly 8 latent frames / 8 emitted ticks");

    // decode_full of the same decoder on the same latents: any difference is the
    // streaming mechanics (upsampler lookahead, KV advance, overlap-add ring).
    mx::array lat_all(stream_latent.data(), mx::Shape{1, patches_ref, fornace_voice::kLatentDim},
                      mx::float32);
    t = std::chrono::steady_clock::now();
    const std::vector<float> ref_pcm = dec.decode_full(lat_all);
    printf("decode_full (same latents, %.1f ms): %zu samples\n", ms_since(t), ref_pcm.size());
    {
      const Metrics m = compare(sd.pcm, ref_pcm);
      printf("  streamed vs decode_full: n=%zu corr=%.7f snr=%.2f dB max|diff|=%.3e\n", m.n,
             m.corr, m.snr_db, m.max_abs);
      test::check(m.n == ref_pcm.size() && m.corr > 0.9999 && m.snr_db > 60.0,
           "streamed decode matches decode_full (corr > 0.9999, SNR > 60 dB)");
      gate_oracle(m.n == ref_pcm.size() && m.corr > 0.9999 && m.snr_db > 100.0,
                  "streamed decode matches decode_full in FP32 (corr > 0.9999, SNR > 100 dB)");
      const Metrics mo = compare(sd.pcm, to_vec(field("dec_wav")));
      printf("  streamed vs oracle dec_wav: corr=%.7f snr=%.2f dB max|diff|=%.3e\n", mo.corr,
             mo.snr_db, mo.max_abs);
    }

    // Continuity: a click at a tick boundary would show up as a first-difference
    // far outside the signal's own distribution.
    {
      double max_step = 0.0, max_boundary = 0.0;
      for (size_t i = 1; i < sd.pcm.size(); ++i) {
        const double d = std::fabs(static_cast<double>(sd.pcm[i]) - static_cast<double>(sd.pcm[i - 1]));
        max_step = std::max(max_step, d);
        if (i % fornace_voice::kTickSamples == 0) max_boundary = std::max(max_boundary, d);
      }
      printf("  continuity: max interior step=%.3e, max tick-boundary step=%.3e\n", max_step,
             max_boundary);
      test::check(max_boundary <= std::max(3.0 * max_step, 1e-6),
           "no discontinuity at tick boundaries (boundary step <= 3x interior max)");
      double head_rms = 0.0;
      for (size_t i = 0; i < static_cast<size_t>(fornace_voice::kIstftPad) && i < sd.pcm.size(); ++i) {
        head_rms += sd.pcm[i] * sd.pcm[i];
      }
      printf("  first hop rms=%.3e over the first %d samples (reference head, not zeroed)\n",
             std::sqrt(head_rms / static_cast<double>(fornace_voice::kIstftPad)), fornace_voice::kIstftPad);
      test::check(head_rms > 0.0, "the emitted head is real audio (no zeroed preroll gate)");
    }

    // Full-sequence decode parity: project_spectrogram against the oracle
    // dec_wav through the independent double-precision ISTFT validates the
    // weights, the trunk, the head and the full upsampler; the decoder's own
    // istft against that ISTFT isolates its overlap-add.
    {
      auto [mag, phase] = dec.project_spectrogram(field("latent"));
      const std::vector<float> mag_full = to_vec(mag);
      const std::vector<float> phase_full = to_vec(phase);
      const std::vector<float> dec_ref = to_vec(field("dec_wav"));
      const std::vector<float> full = reference_istft(mag_full, phase_full, frames_ref);
      const Metrics m = compare(full, dec_ref);
      printf("  full decode (project_spectrogram + ISTFT) vs oracle dec_wav: "
             "max|diff|=%.3e corr=%.7f\n", m.max_abs, m.corr);
      test::check(m.n == dec_ref.size() && m.max_abs < 1e-2 && m.corr > 0.9999,
           "full-sequence decoder reproduces oracle dec_wav (max|diff| < 1e-2, corr > 0.9999)");
      const Metrics mi = compare(dec.istft(mag, phase), full);
      printf("  decoder istft vs reference ISTFT: max|diff|=%.3e snr=%.2f dB\n", mi.max_abs,
             mi.snr_db);
      test::check(mi.n == full.size() && mi.max_abs < 1e-5,
                  "decoder overlap-add equals the reference same-padded ISTFT (max|diff| < 1e-5)");
    }
  }

  // -------------------------------------------------------------------------
  // 4. BF16 on the GPU: encoder against the fp32 oracle, streaming against the
  //    full sequence, and the streaming decoder against its own decode_full.
  // -------------------------------------------------------------------------
  {
    mx::set_default_device(mx::Device(mx::Device::gpu));
    fornace_voice::VaeEncoder enc;
    fornace_voice::VaeDecoder dec;
    auto t = std::chrono::steady_clock::now();
    enc.load(weights, mx::bfloat16);
    dec.load(weights, mx::bfloat16);
    printf("\nload (bf16, gpu): %.1f ms\n", ms_since(t));
    const std::vector<float> got = to_vec(enc.encode_full(wf, &nz));
    const Metrics m = compare(got, ref_latent);
    printf("encode_full (bf16) latent: max|diff|=%.3e peak=%.3e corr=%.7f\n", m.max_abs,
           m.ref_peak, m.corr);
    test::check(m.n == ref_latent.size() && m.max_abs < 5e-2,
         "encode_full latent matches oracle in BF16 (max|diff| < 5e-2)");

    fornace_voice::EncoderStreamState st;
    std::vector<float> stream;
    for (int k = 0; k < patches_ref; ++k) {
      mx::array tick_noise = mx::slice(nz, {0, 0, k}, {1, fornace_voice::kLatentDim, k + 1});
      const std::vector<float> host = to_vec(enc.encode_tick_80ms(
          waveform.data() + static_cast<size_t>(k) * fornace_voice::kTickSamples, st, &tick_noise));
      stream.insert(stream.end(), host.begin(), host.end());
    }
    const Metrics ms = compare(stream, got);
    const Metrics mo = compare(stream, ref_latent);
    printf("streaming (bf16) vs full (bf16): max|diff|=%.3e\n", ms.max_abs);
    printf("streaming (bf16) vs oracle    : max|diff|=%.3e\n", mo.max_abs);
    test::check(ms.max_abs < 5e-2, "streaming BF16 equals full-sequence BF16 (max|diff| < 5e-2)");
    test::check(mo.max_abs < 5e-2, "streaming BF16 latent matches oracle (max|diff| < 5e-2)");

    const Streamed sd = stream_decode(dec, ref_latent, patches_ref);
    const std::vector<float> full = dec.decode_full(
        mx::array(ref_latent.data(), mx::Shape{1, patches_ref, fornace_voice::kLatentDim}, mx::float32));
    const Metrics md = compare(sd.pcm, full);
    printf("streamed decode (bf16) vs decode_full (bf16): corr=%.7f snr=%.2f dB\n", md.corr,
           md.snr_db);
    test::check(sd.sizes_ok && sd.finite && md.n == full.size() && md.snr_db > 40.0,
                "streamed BF16 decode matches BF16 decode_full (SNR > 40 dB)");
  }

  return test::summary();
}
