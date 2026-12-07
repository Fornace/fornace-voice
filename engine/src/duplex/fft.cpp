#include "duplex/fft.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace fornace_voice {

#if !defined(__APPLE__)
namespace {
constexpr double kPi = 3.14159265358979323846;
}  // namespace
#endif

ComplexFft::~ComplexFft() {
#if defined(__APPLE__)
  if (vdsp_setup_ != nullptr) {
    vDSP_destroy_fftsetup(static_cast<FFTSetup>(vdsp_setup_));
    vdsp_setup_ = nullptr;
  }
#endif
}

ComplexFft::ComplexFft(ComplexFft&& other) noexcept
    : n_(other.n_), log2n_(other.log2n_)
#if defined(__APPLE__)
      , vdsp_setup_(other.vdsp_setup_)
#else
      , cos_(std::move(other.cos_)), sin_(std::move(other.sin_)), rev_(std::move(other.rev_))
#endif
{
  other.n_ = 0;
  other.log2n_ = 0;
#if defined(__APPLE__)
  other.vdsp_setup_ = nullptr;
#endif
}

ComplexFft& ComplexFft::operator=(ComplexFft&& other) noexcept {
  if (this == &other) return *this;
#if defined(__APPLE__)
  if (vdsp_setup_ != nullptr) {
    vDSP_destroy_fftsetup(static_cast<FFTSetup>(vdsp_setup_));
  }
  vdsp_setup_ = other.vdsp_setup_;
  other.vdsp_setup_ = nullptr;
#else
  cos_ = std::move(other.cos_);
  sin_ = std::move(other.sin_);
  rev_ = std::move(other.rev_);
#endif
  n_ = other.n_;
  log2n_ = other.log2n_;
  other.n_ = 0;
  other.log2n_ = 0;
  return *this;
}

void ComplexFft::init(size_t n) {
  if (n < 2 || (n & (n - 1)) != 0) {
    throw std::invalid_argument("ComplexFft: size must be a power of two >= 2");
  }
  n_ = n;
  log2n_ = 0;
  while ((size_t{1} << log2n_) < n) ++log2n_;
#if defined(__APPLE__)
  if (vdsp_setup_ != nullptr) {
    vDSP_destroy_fftsetup(static_cast<FFTSetup>(vdsp_setup_));
    vdsp_setup_ = nullptr;
  }
  vdsp_setup_ = static_cast<void*>(vDSP_create_fftsetup(static_cast<vDSP_Length>(log2n_), kFFTRadix2));
  if (vdsp_setup_ == nullptr) {
    throw std::runtime_error("ComplexFft: vDSP_create_fftsetup failed");
  }
#else
  rev_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    uint32_t r = 0;
    for (int b = 0; b < log2n_; ++b) {
      if (i & (size_t{1} << b)) r |= 1u << (log2n_ - 1 - b);
    }
    rev_[i] = r;
  }
  cos_.resize(n / 2);
  sin_.resize(n / 2);
  for (size_t i = 0; i < n / 2; ++i) {
    const double a = -2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
    cos_[i] = static_cast<float>(std::cos(a));
    sin_[i] = static_cast<float>(std::sin(a));
  }
#endif
}

void ComplexFft::forward(float* re, float* im) const {
#if defined(__APPLE__)
  DSPSplitComplex split{re, im};
  vDSP_fft_zip(static_cast<FFTSetup>(vdsp_setup_), &split, 1,
               static_cast<vDSP_Length>(log2n_), kFFTDirection_Forward);
#else
  for (size_t i = 0; i < n_; ++i) {
    const size_t j = rev_[i];
    if (j > i) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (size_t len = 2; len <= n_; len <<= 1) {
    const size_t half = len >> 1;
    const size_t step = n_ / len;
    for (size_t base = 0; base < n_; base += len) {
      for (size_t k = 0; k < half; ++k) {
        const float wr = cos_[k * step];
        const float wi = sin_[k * step];
        const size_t a = base + k;
        const size_t b = a + half;
        const float xr = re[b] * wr - im[b] * wi;
        const float xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
#endif
}

void ComplexFft::inverse(float* re, float* im) const {
#if defined(__APPLE__)
  DSPSplitComplex split{re, im};
  vDSP_fft_zip(static_cast<FFTSetup>(vdsp_setup_), &split, 1,
               static_cast<vDSP_Length>(log2n_), kFFTDirection_Inverse);
  const float scale = 1.0f / static_cast<float>(n_);
  vDSP_vsmul(re, 1, &scale, re, 1, static_cast<vDSP_Length>(n_));
  vDSP_vsmul(im, 1, &scale, im, 1, static_cast<vDSP_Length>(n_));
#else
  // conj -> forward -> conj -> scale
  for (size_t i = 0; i < n_; ++i) im[i] = -im[i];
  forward(re, im);
  const float scale = 1.0f / static_cast<float>(n_);
  for (size_t i = 0; i < n_; ++i) {
    re[i] *= scale;
    im[i] = -im[i] * scale;
  }
#endif
}

}  // namespace fornace_voice
