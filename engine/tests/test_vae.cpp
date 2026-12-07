// AudioVAE decoder (the engine's full-sequence decode) against the MLX reference
// probes ($FORNACE_VOICE_ORACLE): lat_seq [1, 8, 64] -> spec_mag/spec_phase [1, 1765, 32]
// -> wav_out [28224], plus the trailing-silence trim and the WAV writer.
//
//   test_vae [--wav-out FILE]   (default: a temporary file, removed afterwards)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/wav.h"
#include "model/vae_decoder.h"
#include "model/weights.h"

namespace {

struct Metrics {
  size_t n = 0;
  double corr = 0.0;
  double cosine = 0.0;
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
  double dot = 0.0, norm_g = 0.0;
  for (size_t i = 0; i < m.n; ++i) {
    const double g = got[i], r = ref[i];
    cov += (g - mean_g) * (r - mean_r);
    var_g += (g - mean_g) * (g - mean_g);
    var_r += (r - mean_r) * (r - mean_r);
    dot += g * r;
    norm_g += g * g;
    energy += r * r;
    const double d = g - r;
    noise += d * d;
    m.max_abs = std::max(m.max_abs, std::fabs(d));
    m.ref_peak = std::max(m.ref_peak, std::fabs(r));
  }
  m.corr = (var_g > 0.0 && var_r > 0.0) ? cov / std::sqrt(var_g * var_r) : 0.0;
  m.cosine = (norm_g > 0.0 && energy > 0.0) ? dot / std::sqrt(norm_g * energy) : 0.0;
  m.snr_db = noise > 0.0 ? 10.0 * std::log10(energy / noise)
                         : std::numeric_limits<double>::infinity();
  return m;
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  const std::string model_dir = test::model_dir();
  const std::string oracle_path = test::oracle();
  std::string wav_path;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--wav-out" && i + 1 < argc) {
      wav_path = argv[++i];
    } else {
      std::printf("usage: %s [--wav-out FILE]\n", argv[0]);
      return 2;
    }
  }
  const bool keep_wav = !wav_path.empty();
  if (!keep_wav) {
    wav_path = (std::filesystem::temp_directory_path() / "fornace_voice_test_vae.wav").string();
  }

  mx::set_default_device(mx::Device(mx::Device::gpu));
  const mx::Device& dev = mx::default_device();
  printf("device: %s[%d]\n", dev == mx::Device::gpu ? "gpu" : "cpu", dev.index);

  printf("model   : %s\noracle  : %s\nwav out : %s\n\n", model_dir.c_str(), oracle_path.c_str(),
         wav_path.c_str());

  fornace_voice::VaeDecoder decoder;
  auto t_load = std::chrono::steady_clock::now();
  decoder.load(fornace_voice::load_model_weights(model_dir), mx::float32);
  printf("load: %.1f ms\n", ms_since(t_load));

  auto oracle_load = mx::load_safetensors(oracle_path);
  auto& oracle = oracle_load.first;
  auto field = [&oracle](const std::string& name) -> mx::array {
    auto it = oracle.find(name);
    if (it == oracle.end()) throw std::runtime_error("oracle missing tensor " + name);
    return it->second;
  };
  mx::array latents = field("lat_seq");
  const std::vector<float> mag_ref = to_vec(field("spec_mag"));
  const std::vector<float> phase_ref = to_vec(field("spec_phase"));
  const std::vector<float> wav_ref = to_vec(field("wav_out"));
  printf("oracle: lat %d x %d x %d, spec %zu values, wav %zu samples\n", latents.shape(0),
         latents.shape(1), latents.shape(2), mag_ref.size(), wav_ref.size());

  // 1. Spectrogram projection: fc1 -> 4x upsample -> 24 layers -> head.
  auto t_proj = std::chrono::steady_clock::now();
  auto spec = decoder.project_spectrogram(latents);
  mx::eval(spec.first, spec.second);
  printf("\nproject_spectrogram: %.1f ms\n", ms_since(t_proj));
  const std::vector<float> mag = to_vec(spec.first);
  const std::vector<float> phase = to_vec(spec.second);
  Metrics mm = compare(mag, mag_ref);
  Metrics pm = compare(phase, phase_ref);
  printf("  mag   max|diff|=%.3e rel=%.2e corr=%.9f\n", mm.max_abs,
         mm.ref_peak > 0.0 ? mm.max_abs / mm.ref_peak : 0.0, mm.corr);
  printf("  phase max|diff|=%.3e corr=%.9f\n", pm.max_abs, pm.corr);
  test::check(mag.size() == mag_ref.size() && mm.max_abs / mm.ref_peak <= 1e-3 && mm.corr > 0.9999,
       "spec_mag matches oracle (rel <= 1e-3, corr > 0.9999)");
  test::check(phase.size() == phase_ref.size() && pm.max_abs <= 5e-3 && pm.corr > 0.9999,
       "spec_phase matches oracle (abs <= 5e-3, corr > 0.9999)");

  // 2. ISTFT reconstruction straight from the oracle spectrum.
  auto t_istft = std::chrono::steady_clock::now();
  const std::vector<float> pcm_spec =
      decoder.istft(field("spec_mag"), field("spec_phase"));
  printf("\nistft: %.1f ms (%zu samples)\n", ms_since(t_istft), pcm_spec.size());
  Metrics im = compare(pcm_spec, wav_ref);
  printf("  corr=%.10f cosine=%.10f snr=%.2f dB max|diff|=%.3e\n", im.corr, im.cosine,
         im.snr_db, im.max_abs);
  test::check(im.n == wav_ref.size() && im.corr > 0.99999, "istft correlation > 0.99999");
  test::check(im.snr_db > 50.0, "istft SNR > 50 dB");

  // 3. End-to-end decode of the latent sequence.
  auto t_dec = std::chrono::steady_clock::now();
  const std::vector<float> pcm = decoder.decode_full(latents);
  printf("\ndecode_full: %.1f ms (%zu samples)\n", ms_since(t_dec), pcm.size());
  Metrics em = compare(pcm, wav_ref);
  printf("  corr=%.10f cosine=%.10f snr=%.2f dB max|diff|=%.3e\n", em.corr, em.cosine,
         em.snr_db, em.max_abs);
  test::check(em.n == wav_ref.size() && em.corr > 0.99999, "decode_full correlation > 0.99999");
  test::check(em.snr_db > 50.0, "decode_full SNR > 50 dB");

  // 4. Trailing-silence trim on a known-content signal (0.5 s tone + 0.5 s silence).
  {
    std::vector<float> tone(44100, 0.0f);
    for (int i = 0; i < 22050; ++i) {
      tone[i] = 0.5f * std::sin(6.2831853f * 440.0f * static_cast<float>(i) / 44100.0f);
    }
    const std::vector<float> trimmed = fornace_voice::VaeDecoder::trim_trailing_silence(tone);
    const std::vector<float> silent =
        fornace_voice::VaeDecoder::trim_trailing_silence(std::vector<float>(44100, 0.0f));
    const std::vector<float> probe = fornace_voice::VaeDecoder::trim_trailing_silence(pcm);
    printf("\ntrim_trailing_silence: tone 44100 -> %zu (expect 35280), silent -> %zu (expect 13230), probe -> %zu\n",
           trimmed.size(), silent.size(), probe.size());
    test::check(trimmed.size() == 35280, "trim keeps one 0.3 s tail past the last voiced frame");
    test::check(silent.size() == 13230, "all-silent buffer keeps the declared 0.3 s tail");
  }

  // 5. Shape and finiteness across chunk lengths used by streaming decode.
  {
    bool ok = true;
    for (int frames : {1, 5, 64}) {
      const int reps = (frames + 7) / 8;
      mx::array tiled = mx::tile(latents, {1, reps, 1});
      tiled = mx::slice(tiled, {0, 0, 0}, {1, frames, 64});
      const std::vector<float> out = decoder.decode_full(tiled);
      float peak = 0.0f;
      bool finite = true;
      for (float v : out) {
        if (!std::isfinite(v)) finite = false;
        peak = std::max(peak, std::fabs(v));
      }
      const bool size_ok = out.size() == static_cast<size_t>(frames) * 4 * 882;
      printf("\ndecode_full L=%-3d -> %zu samples (expect %d), finite=%d peak=%.3e\n", frames,
             out.size(), frames * 4 * 882, finite ? 1 : 0, peak);
      ok = ok && size_ok && finite;
    }
    test::check(ok, "decode_full keeps hop-882 length and finite output for L=1,5,64");
  }

  // 6. 16-bit PCM WAV output and container readback.
  {
    const bool saved = fornace_voice::save_wav(wav_path, pcm.data(), pcm.size(), 44100);
    printf("\nsave_wav: %s (%zu samples, peak %.3e)\n", saved ? "ok" : "failed", pcm.size(),
           em.ref_peak);
    test::check(saved, "save_wav writes the file");

    std::ifstream in(wav_path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    const bool header_ok =
        bytes.size() >= 44 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(bytes.data() + 8, "WAVE", 4) == 0 &&
        std::memcmp(bytes.data() + 12, "fmt ", 4) == 0 &&
        std::memcmp(bytes.data() + 36, "data", 4) == 0;
    uint32_t sample_rate = 0, data_bytes = 0;
    uint16_t channels = 0, bits = 0;
    if (header_ok) {
      std::memcpy(&channels, bytes.data() + 22, 2);
      std::memcpy(&sample_rate, bytes.data() + 24, 4);
      std::memcpy(&bits, bytes.data() + 34, 2);
      std::memcpy(&data_bytes, bytes.data() + 40, 4);
    }
    printf("  header: %s rate=%u ch=%u bits=%u data=%u file=%zu\n", header_ok ? "valid" : "invalid",
           sample_rate, channels, bits, data_bytes, bytes.size());
    test::check(header_ok && sample_rate == 44100 && channels == 1 && bits == 16 &&
             data_bytes == pcm.size() * 2 && bytes.size() == 44 + pcm.size() * 2,
         "wav is 16-bit mono 44.1 kHz with an exact payload");
  }

  if (!keep_wav) std::filesystem::remove(wav_path);
  return test::summary();
}
