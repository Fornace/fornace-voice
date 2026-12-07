#include "kaldi_fbank.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace fornace_voice {
namespace {

constexpr double kPi = 3.14159265358979323846;

double mel_scale(double freq) { return 1127.0 * std::log(1.0 + freq / 700.0); }

// Kaldi mel filterbank with vtln_warp = 1: triangular in the mel domain over
// the rfft bin centre frequencies, 80 bins, low 20 Hz, high = Nyquist.
// Row j has kFbankFftBins entries; the Nyquist column is zero (kaldi builds
// bins for window_length_padded / 2 and pads one zero column).
std::vector<float> make_mel_bank() {
  const int num_bins = kFbankNumBins;
  const double sample_freq = kFbankSampleRate;
  const double low_freq = 20.0;
  const double high_freq = sample_freq / 2.0;  // high_freq=0 -> Nyquist
  const double nyquist = 0.5 * sample_freq;
  if (!(low_freq < high_freq && high_freq <= nyquist)) {
    throw std::runtime_error("fbank: invalid mel frequency range");
  }
  const double fft_bin_width = sample_freq / kFbankPadded;
  const double mel_low = mel_scale(low_freq);
  const double mel_high = mel_scale(high_freq);
  const double delta = (mel_high - mel_low) / (num_bins + 1);

  // Only the first kFbankPadded/2 bins get a bank column; the last is padded.
  const int bank_bins = kFbankPadded / 2;
  std::vector<float> bank(static_cast<size_t>(num_bins) * kFbankFftBins, 0.0f);
  for (int j = 0; j < num_bins; ++j) {
    const double left = mel_low + j * delta;
    const double center = mel_low + (j + 1.0) * delta;
    const double right = mel_low + (j + 2.0) * delta;
    for (int b = 0; b < bank_bins; ++b) {
      const double mel = mel_scale(fft_bin_width * b);
      const double up = (mel - left) / (center - left);
      const double down = (right - mel) / (right - center);
      bank[static_cast<size_t>(j) * kFbankFftBins + b] =
          static_cast<float>(std::max(0.0, std::min(up, down)));
    }
  }
  return bank;
}

std::vector<float> make_povey_window() {
  std::vector<float> w(kFbankWindow);
  const double a = 2.0 * kPi / (kFbankWindow - 1);
  for (int n = 0; n < kFbankWindow; ++n) {
    w[static_cast<size_t>(n)] =
        static_cast<float>(std::pow(0.5 - 0.5 * std::cos(a * n), 0.85));
  }
  return w;
}

// In-place iterative radix-2 FFT of a fixed power-of-two length.
class Fft {
 public:
  explicit Fft(int n) : n_(n), tw_(static_cast<size_t>(n / 2)) {
    for (int i = 0; i < n / 2; ++i) {
      const double a = -2.0 * kPi * i / n;
      tw_[static_cast<size_t>(i)] = std::complex<double>(std::cos(a), std::sin(a));
    }
  }

  void forward(std::complex<double>* x) const {
    for (int i = 1, j = 0; i < n_; ++i) {
      int bit = n_ >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) std::swap(x[i], x[j]);
    }
    for (int len = 2; len <= n_; len <<= 1) {
      const int half = len / 2;
      const int step = n_ / len;
      for (int i = 0; i < n_; i += len) {
        for (int k = 0; k < half; ++k) {
          const std::complex<double> u = x[i + k];
          const std::complex<double> v = x[i + k + half] * tw_[static_cast<size_t>(k * step)];
          x[i + k] = u + v;
          x[i + k + half] = u - v;
        }
      }
    }
  }

 private:
  int n_;
  std::vector<std::complex<double>> tw_;
};

}  // namespace

int64_t kaldi_fbank_frames(int64_t n) {
  if (n < kFbankWindow) return 0;
  return 1 + (n - kFbankWindow) / kFbankShift;
}

std::vector<float> kaldi_fbank80(const float* pcm, int64_t n) {
  const int64_t frames = kaldi_fbank_frames(n);
  if (frames <= 0) return {};
  if (pcm == nullptr) throw std::runtime_error("fbank: null input");

  static const std::vector<float> bank = make_mel_bank();
  static const std::vector<float> window = make_povey_window();
  static const Fft fft(kFbankPadded);
  static const float kEps = std::numeric_limits<float>::epsilon();

  std::vector<float> out(static_cast<size_t>(frames) * kFbankNumBins);
  std::vector<double> frame(kFbankPadded);
  std::vector<std::complex<double>> spec(kFbankPadded);
  std::vector<double> power(kFbankFftBins);

  for (int64_t f = 0; f < frames; ++f) {
    const int64_t start = f * kFbankShift;
    double mean = 0.0;
    for (int i = 0; i < kFbankWindow; ++i) mean += pcm[start + i];
    mean /= kFbankWindow;
    // remove_dc_offset, then preemphasis with x[0] scaled by (1 - coef),
    // then the Povey window, then zero padding to the padded FFT length.
    double prev = pcm[start] - mean;
    for (int i = 0; i < kFbankWindow; ++i) {
      const double cur = pcm[start + i] - mean;
      const double value = (i == 0 ? cur : cur - 0.97 * prev);
      prev = cur;
      frame[static_cast<size_t>(i)] = value * window[static_cast<size_t>(i)];
    }
    for (int i = kFbankWindow; i < kFbankPadded; ++i) frame[static_cast<size_t>(i)] = 0.0;

    for (int i = 0; i < kFbankPadded; ++i) {
      spec[static_cast<size_t>(i)] = std::complex<double>(frame[static_cast<size_t>(i)], 0.0);
    }
    fft.forward(spec.data());
    for (int b = 0; b < kFbankFftBins; ++b) {
      const std::complex<double>& c = spec[static_cast<size_t>(b)];
      power[static_cast<size_t>(b)] = c.real() * c.real() + c.imag() * c.imag();
    }

    float* row = out.data() + static_cast<size_t>(f) * kFbankNumBins;
    for (int j = 0; j < kFbankNumBins; ++j) {
      const float* w = bank.data() + static_cast<size_t>(j) * kFbankFftBins;
      double acc = 0.0;
      for (int b = 0; b < kFbankFftBins; ++b) acc += w[b] * power[static_cast<size_t>(b)];
      row[j] = std::log(std::max(static_cast<float>(acc), kEps));
    }
  }

  // The bridge subtracts the per-bin mean over the utterance.
  std::vector<double> mean(kFbankNumBins, 0.0);
  for (int64_t f = 0; f < frames; ++f) {
    for (int j = 0; j < kFbankNumBins; ++j) {
      mean[static_cast<size_t>(j)] += out[static_cast<size_t>(f) * kFbankNumBins + j];
    }
  }
  for (int j = 0; j < kFbankNumBins; ++j) mean[static_cast<size_t>(j)] /= static_cast<double>(frames);
  for (int64_t f = 0; f < frames; ++f) {
    float* row = out.data() + static_cast<size_t>(f) * kFbankNumBins;
    for (int j = 0; j < kFbankNumBins; ++j) {
      row[j] = static_cast<float>(row[j] - mean[static_cast<size_t>(j)]);
    }
  }
  return out;
}

}  // namespace fornace_voice
