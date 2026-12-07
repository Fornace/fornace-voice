// In-place radix-2 complex FFT used by the echo canceller and the kappa_t band split.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fornace_voice {

inline size_t next_pow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

// forward() is the unnormalised DFT, inverse() is scaled by 1/n, which is the
// convention the PBFDAF normalisation is derived for.
class ComplexFft {
 public:
  ComplexFft() = default;
  ~ComplexFft();
  ComplexFft(const ComplexFft&) = delete;
  ComplexFft& operator=(const ComplexFft&) = delete;
  ComplexFft(ComplexFft&& other) noexcept;
  ComplexFft& operator=(ComplexFft&& other) noexcept;

  void init(size_t n);  // n: power of two >= 2
  size_t size() const { return n_; }
  void forward(float* re, float* im) const;
  void inverse(float* re, float* im) const;

 private:
  size_t n_ = 0;
  int log2n_ = 0;
#if defined(__APPLE__)
  void* vdsp_setup_ = nullptr;
#else
  std::vector<float> cos_;
  std::vector<float> sin_;
  std::vector<uint32_t> rev_;
#endif
};

}  // namespace fornace_voice
