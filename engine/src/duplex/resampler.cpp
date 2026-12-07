#include "duplex/resampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "duplex/fft.h"

namespace fornace_voice {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Blackman window over [0, n-1].
double blackman(size_t i, size_t n) {
  if (n <= 1) return 1.0;
  const double x = static_cast<double>(i) / static_cast<double>(n - 1);
  return 0.42 - 0.5 * std::cos(2.0 * kPi * x) + 0.08 * std::cos(4.0 * kPi * x);
}

}  // namespace

void PolyphaseResampler::init(int in_rate, int out_rate, int taps_per_phase) {
  if (in_rate <= 0 || out_rate <= 0) {
    throw std::invalid_argument("PolyphaseResampler: rates must be > 0");
  }
  if (taps_per_phase < 4) {
    throw std::invalid_argument("PolyphaseResampler: taps_per_phase must be >= 4");
  }
  const int g = std::gcd(in_rate, out_rate);
  up_ = out_rate / g;     // output = input * up_ / down_
  down_ = in_rate / g;
  taps_ = taps_per_phase;
  n_h_ = up_ * taps_;

  // Prototype: Blackman-windowed sinc lowpass at the lower Nyquist, expressed in
  // the upsampled-rate domain, scaled so the polyphase sum has exact unity DC
  // gain (interpolation gain up_).
  const double upsampled_rate = static_cast<double>(in_rate) * static_cast<double>(up_);
  const double cutoff = 0.5 * static_cast<double>(std::min(in_rate, out_rate)) / upsampled_rate;
  const double center = 0.5 * static_cast<double>(n_h_ - 1);
  std::vector<double> h(static_cast<size_t>(n_h_), 0.0);
  double sum = 0.0;
  for (int i = 0; i < n_h_; ++i) {
    const double t = static_cast<double>(i) - center;
    double s;
    if (std::fabs(t) < 1e-12) {
      s = 2.0 * cutoff;
    } else {
      s = std::sin(2.0 * kPi * cutoff * t) / (kPi * t);
    }
    h[static_cast<size_t>(i)] = s * blackman(static_cast<size_t>(i), static_cast<size_t>(n_h_));
    sum += h[static_cast<size_t>(i)];
  }
  if (!(std::fabs(sum) > 0.0)) throw std::runtime_error("PolyphaseResampler: degenerate prototype");
  const double gain = static_cast<double>(up_) / sum;
  coef_.assign(static_cast<size_t>(up_) * static_cast<size_t>(taps_), 0.0f);
  for (int phase = 0; phase < up_; ++phase) {
    for (int p = 0; p < taps_; ++p) {
      coef_[static_cast<size_t>(phase) * static_cast<size_t>(taps_) + static_cast<size_t>(p)] =
          static_cast<float>(h[static_cast<size_t>(phase + p * up_)] * gain);
    }
  }

  // History ring: must hold the filter support plus one push chunk.
  const size_t need = static_cast<size_t>(2 * (taps_ + down_) + 16);
  const size_t size = next_pow2(need);
  hist_.assign(size, 0.0f);
  hist_mask_ = static_cast<int64_t>(size - 1);
  reset();
}

void PolyphaseResampler::reset() {
  std::fill(hist_.begin(), hist_.end(), 0.0f);
  n_in_ = 0;
  n_out_ = 0;
}

double PolyphaseResampler::latency_input_samples() const {
  return 0.5 * static_cast<double>(n_h_ - 1) / static_cast<double>(up_);
}

void PolyphaseResampler::push(const float* in, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    hist_[static_cast<size_t>((n_in_ + static_cast<int64_t>(i)) & hist_mask_)] = in[i];
  }
  n_in_ += static_cast<int64_t>(n);
}

void PolyphaseResampler::drain(std::vector<float>& out) {
  while (true) {
    const int64_t q = n_out_ * static_cast<int64_t>(down_);
    const int64_t base = q / static_cast<int64_t>(up_);
    if (base >= n_in_) break;  // needs a sample that has not arrived yet
    const int phase = static_cast<int>(q % static_cast<int64_t>(up_));
    const float* c = coef_.data() + static_cast<size_t>(phase) * static_cast<size_t>(taps_);
    float acc = 0.0f;
    if (base >= static_cast<int64_t>(taps_) - 1) {
      for (int p = 0; p < taps_; ++p) {
        acc += c[p] * hist_[static_cast<size_t>((base - p) & hist_mask_)];
      }
    } else {
      // Initial transient: x[i] = 0 for i < 0.
      for (int p = 0; p < taps_; ++p) {
        const int64_t idx = base - p;
        if (idx < 0) break;
        acc += c[p] * hist_[static_cast<size_t>(idx & hist_mask_)];
      }
    }
    out.push_back(acc);
    ++n_out_;
  }
}

void PolyphaseResampler::process(const float* in, size_t n_in, std::vector<float>& out) {
  if (in == nullptr || n_in == 0) return;
  // Push then drain in bounded chunks so the history ring always still holds the
  // oldest tap the next output needs. A given output is always computed from the
  // same input samples, so chunked and single-pass calls are bitwise identical.
  const size_t chunk = hist_.size() / 2;
  size_t i = 0;
  while (i < n_in) {
    const size_t n = std::min(n_in - i, chunk);
    push(in + i, n);
    i += n;
    drain(out);
  }
}

}  // namespace fornace_voice
