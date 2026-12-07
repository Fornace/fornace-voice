#include "duplex/kappa_gain.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/dims.h"
#include "duplex/fft.h"

namespace fornace_voice {
namespace {

constexpr int kN = kTickSamples;  // 3528
constexpr int kM = 8192;          // power of two >= 2 * kN - 1
constexpr int kDirect = 1323;     // int(0.030 * 44100): the DRR windows
constexpr double kPi = 3.14159265358979323846;

float db_to_linear(float db) { return std::pow(10.0f, db / 20.0f); }

double rms_of(const float* x, int n) {
  double e = 0.0;
  for (int i = 0; i < n; ++i) e += static_cast<double>(x[i]) * x[i];
  return std::sqrt(e / n);
}

double dbfs(double rms) { return 20.0 * std::log10(rms + 1e-12); }

// Power spectrum of the Hann-windowed tick, |rfft(np.hanning(N) * x)|^2. The
// N = 3528 point DFT runs as Bluestein's chirp convolution on the radix-2 FFT:
// X_k = conj(c_k) sum_j (x_j conj(c_j)) c_(k - j) with c_m = exp(i pi m^2 / N),
// and |c_k| = 1, so |X_k|^2 is the squared magnitude of the convolution.
class TickSpectrum {
 public:
  TickSpectrum() {
    fft_.init(kM);
    window_.resize(kN);
    chirp_re_.resize(kN);
    chirp_im_.resize(kN);
    kernel_re_.assign(kM, 0.0f);
    kernel_im_.assign(kM, 0.0f);
    for (int j = 0; j < kN; ++j) {
      window_[static_cast<size_t>(j)] =
          static_cast<float>(0.5 + 0.5 * std::cos(kPi * (2 * j + 1 - kN) / (kN - 1)));
      const int64_t m2 = (static_cast<int64_t>(j) * j) % (2 * kN);
      const double angle = kPi * static_cast<double>(m2) / kN;
      chirp_re_[static_cast<size_t>(j)] = static_cast<float>(std::cos(angle));
      chirp_im_[static_cast<size_t>(j)] = static_cast<float>(std::sin(angle));
      kernel_re_[static_cast<size_t>(j)] = chirp_re_[static_cast<size_t>(j)];
      kernel_im_[static_cast<size_t>(j)] = chirp_im_[static_cast<size_t>(j)];
      if (j > 0) {
        kernel_re_[static_cast<size_t>(kM - j)] = chirp_re_[static_cast<size_t>(j)];
        kernel_im_[static_cast<size_t>(kM - j)] = chirp_im_[static_cast<size_t>(j)];
      }
    }
    fft_.forward(kernel_re_.data(), kernel_im_.data());
    re_.resize(kM);
    im_.resize(kM);
  }

  // Loads one tick; band_db then reads its spectrum.
  void load(const float* x) {
    std::fill(re_.begin(), re_.end(), 0.0f);
    std::fill(im_.begin(), im_.end(), 0.0f);
    for (size_t j = 0; j < static_cast<size_t>(kN); ++j) {
      const float v = x[j] * window_[j];
      re_[j] = v * chirp_re_[j];
      im_[j] = -v * chirp_im_[j];
    }
    fft_.forward(re_.data(), im_.data());
    for (size_t i = 0; i < static_cast<size_t>(kM); ++i) {
      const float r = re_[i] * kernel_re_[i] - im_[i] * kernel_im_[i];
      im_[i] = re_[i] * kernel_im_[i] + im_[i] * kernel_re_[i];
      re_[i] = r;
    }
    fft_.inverse(re_.data(), im_.data());
  }

  // band_energy_db: 10 log10 of the power in [lo, hi) Hz, with numpy's
  // rfftfreq bin frequencies k / (N / sr).
  double band_db(double lo, double hi) const {
    const double per_bin = 1.0 / (kN * (1.0 / kSampleRate));
    double sum = 0.0;
    for (int k = 0; k <= kN / 2; ++k) {
      const double f = k * per_bin;
      if (f >= lo && f < hi) {
        sum += static_cast<double>(re_[static_cast<size_t>(k)]) * re_[static_cast<size_t>(k)] +
               static_cast<double>(im_[static_cast<size_t>(k)]) * im_[static_cast<size_t>(k)];
      }
    }
    return 10.0 * std::log10(sum + 1e-18);
  }

 private:
  ComplexFft fft_;
  std::vector<float> window_;                 // np.hanning(N)
  std::vector<float> chirp_re_, chirp_im_;    // c_m, m < N
  std::vector<float> kernel_re_, kernel_im_;  // FFT of c over m in (-N, N), wrapped
  std::vector<float> re_, im_;                // convolution workspace
};

}  // namespace

void AcousticCondition::compute(const float* pcm) {
  if (pcm == nullptr) throw std::invalid_argument("AcousticCondition: null tick");
  const double rms = rms_of(pcm, kN);
  float peak = 0.0f;
  for (int i = 0; i < kN; ++i) peak = std::max(peak, std::fabs(pcm[i]));
  static thread_local TickSpectrum spectrum;
  spectrum.load(pcm);
  const double band = spectrum.band_db(300.0, 3400.0) - spectrum.band_db(6000.0, 12000.0);
  const double drr = std::clamp(dbfs(rms_of(pcm, kDirect)) - dbfs(rms_of(pcm + kDirect, kDirect)),
                                -20.0, 20.0);
  log_rms_dbfs = static_cast<float>(std::clamp(dbfs(rms), -90.0, 0.0));
  crest_db = static_cast<float>(
      std::clamp(20.0 * std::log10((peak + 1e-12) / (rms + 1e-12)), 0.0, 40.0));
  band_snr_db = static_cast<float>(std::clamp(band, -40.0, 60.0));
  drr_proxy_db = static_cast<float>(drr);
}

// ---------------------------------------------------------------------------
// OutputGainStage
// ---------------------------------------------------------------------------

void OutputGainStage::init(int sample_rate, float smoothing_tau_ms, float ramp_ms) {
  if (sample_rate <= 0) throw std::invalid_argument("OutputGainStage: bad sample rate");
  sr_ = sample_rate;
  tau_ms_ = std::max(1.0f, smoothing_tau_ms);
  ramp_len_ = std::max(1, static_cast<int>(std::lround(ramp_ms * 0.001f * sr_)));
  reset();
}

void OutputGainStage::reset() {
  gain_ = 1.0f;
  ramp_from_ = 1.0f;
  ramp_pos_ = ramp_len_;
}

void OutputGainStage::update(float target_db, bool silent) {
  // 1-pole smoothing over one 80 ms tick: alpha = 1 - exp(-tick/tau).
  const float alpha = 1.0f - std::exp(-tick_ms_ / tau_ms_);
  const float wanted = silent ? 0.0f : db_to_linear(target_db);
  const float previous = gain_;
  gain_ += alpha * (wanted - gain_);
  if (silent && gain_ < 1e-4f) gain_ = 0.0f;
  ramp_from_ = previous;
  ramp_pos_ = 0;
}

void OutputGainStage::apply(float* pcm, size_t n) {
  if (pcm == nullptr || n == 0) return;
  for (size_t i = 0; i < n; ++i) {
    float env;
    if (ramp_pos_ < ramp_len_) {
      const float t = static_cast<float>(ramp_pos_ + 1) / static_cast<float>(ramp_len_);
      env = ramp_from_ + (gain_ - ramp_from_) * t;
      ++ramp_pos_;
    } else {
      env = gain_;
    }
    pcm[i] *= env;
  }
}

}  // namespace fornace_voice
