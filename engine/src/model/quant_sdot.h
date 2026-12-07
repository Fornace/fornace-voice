#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY

#include <arm_neon.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fornace_voice {
namespace qdot {

inline constexpr int kGroup = 32;

inline float bf16_to_f32(uint16_t u) {
  return std::bit_cast<float>(static_cast<uint32_t>(u) << 16);
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = std::bit_cast<uint32_t>(f);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// Quantize one FP32 activation row [K] (K % 32 == 0) into per-32 symmetric int8 + float scale.
inline void quantize_row_f32(const float* x, int K, int8_t* xq, float* xsc) {
  const int ng = K / kGroup;
  const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  for (int g = 0; g < ng; ++g) {
    const float* p = x + g * 32;
    float32x4_t v0 = vld1q_f32(p + 0);
    float32x4_t v1 = vld1q_f32(p + 4);
    float32x4_t v2 = vld1q_f32(p + 8);
    float32x4_t v3 = vld1q_f32(p + 12);
    float32x4_t v4 = vld1q_f32(p + 16);
    float32x4_t v5 = vld1q_f32(p + 20);
    float32x4_t v6 = vld1q_f32(p + 24);
    float32x4_t v7 = vld1q_f32(p + 28);
    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                               vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                               vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
    const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    xsc[g] = sc;
    const float32x4_t vinv = vdupq_n_f32(inv);
    auto cvt4 = [&](float32x4_t v) -> int16x4_t {
      float32x4_t q = vmaxq_f32(vmin_q, vminq_f32(vmax_q, vmulq_f32(v, vinv)));
      return vmovn_s32(vcvtnq_s32_f32(q));
    };
    int16x8_t q01 = vcombine_s16(cvt4(v0), cvt4(v1));
    int16x8_t q23 = vcombine_s16(cvt4(v2), cvt4(v3));
    int16x8_t q45 = vcombine_s16(cvt4(v4), cvt4(v5));
    int16x8_t q67 = vcombine_s16(cvt4(v6), cvt4(v7));
    vst1q_s8(xq + g * 32 + 0, vcombine_s8(vmovn_s16(q01), vmovn_s16(q23)));
    vst1q_s8(xq + g * 32 + 16, vcombine_s8(vmovn_s16(q45), vmovn_s16(q67)));
  }
}

// Quantize one BF16 activation row [K] (K % 32 == 0) into per-32 symmetric int8 + float scale.
inline void quantize_row_bf16(const uint16_t* x, int K, int8_t* xq, float* xsc) {
  const int ng = K / kGroup;
  const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  for (int g = 0; g < ng; ++g) {
    const uint16_t* p = x + g * 32;
    uint16x8_t r0 = vld1q_u16(p + 0);
    uint16x8_t r1 = vld1q_u16(p + 8);
    uint16x8_t r2 = vld1q_u16(p + 16);
    uint16x8_t r3 = vld1q_u16(p + 24);
    float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r0), 16));
    float32x4_t v1 = vreinterpretq_f32_u32(vshll_high_n_u16(r0, 16));
    float32x4_t v2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r1), 16));
    float32x4_t v3 = vreinterpretq_f32_u32(vshll_high_n_u16(r1, 16));
    float32x4_t v4 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r2), 16));
    float32x4_t v5 = vreinterpretq_f32_u32(vshll_high_n_u16(r2, 16));
    float32x4_t v6 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r3), 16));
    float32x4_t v7 = vreinterpretq_f32_u32(vshll_high_n_u16(r3, 16));
    float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                               vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
    float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                               vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
    const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
    const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    xsc[g] = sc;
    const float32x4_t vinv = vdupq_n_f32(inv);
    auto cvt4 = [&](float32x4_t v) -> int16x4_t {
      float32x4_t q = vmaxq_f32(vmin_q, vminq_f32(vmax_q, vmulq_f32(v, vinv)));
      return vmovn_s32(vcvtnq_s32_f32(q));
    };
    int16x8_t q01 = vcombine_s16(cvt4(v0), cvt4(v1));
    int16x8_t q23 = vcombine_s16(cvt4(v2), cvt4(v3));
    int16x8_t q45 = vcombine_s16(cvt4(v4), cvt4(v5));
    int16x8_t q67 = vcombine_s16(cvt4(v6), cvt4(v7));
    vst1q_s8(xq + g * 32 + 0, vcombine_s8(vmovn_s16(q01), vmovn_s16(q23)));
    vst1q_s8(xq + g * 32 + 16, vcombine_s8(vmovn_s16(q45), vmovn_s16(q67)));
  }
}

struct AlignedBuf {
  uint8_t* ptr = nullptr;
  size_t bytes = 0;
  AlignedBuf() = default;
  ~AlignedBuf() {
    if (ptr) std::free(ptr);
  }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  AlignedBuf& operator=(AlignedBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) std::free(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  void alloc(size_t nbytes) {
    if (ptr) std::free(ptr);
    ptr = nullptr;
    bytes = nbytes;
    if (nbytes == 0) return;
    if (posix_memalign(reinterpret_cast<void**>(&ptr), 128, nbytes) != 0) {
      throw std::bad_alloc();
    }
  }
};

// 4-row interleaved Q8_0 (g=32, fp16 scale) weight matrix [N, K].
// Each 4-row tile has (K/32) groups of 136 bytes: [4 x fp16 scales (8B)] + [4 x 32 int8 (128B)].
struct Q8Matrix {
  int N = 0;
  int K = 0;
  int ng = 0;
  AlignedBuf data;

  static constexpr size_t kGroupBytes = 8 + 4 * 32;  // 136 bytes

  void pack_from_bf16_strided(const uint16_t* base, int n, int k, int64_t row_stride,
                              int64_t col_stride) {
    if (n % 4 != 0 || k % kGroup != 0) {
      throw std::runtime_error("Q8Matrix requires N%4==0 and K%32==0");
    }
    N = n;
    K = k;
    ng = k / kGroup;
    const size_t n4 = static_cast<size_t>(n / 4);
    data.alloc(n4 * static_cast<size_t>(ng) * kGroupBytes);
    uint8_t* dst = data.ptr;
    for (size_t b = 0; b < n4; ++b) {
      for (int g = 0; g < ng; ++g) {
        auto* sc_out = reinterpret_cast<__fp16*>(dst);
        auto* q_out = reinterpret_cast<int8_t*>(dst + 8);
        for (int r = 0; r < 4; ++r) {
          const int row = static_cast<int>(b * 4 + r);
          float vals[32];
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float v = bf16_to_f32(
                base[static_cast<size_t>(row) * row_stride + static_cast<size_t>(g * 32 + i) * col_stride]);
            vals[i] = v;
            amax = std::max(amax, std::abs(v));
          }
          const __fp16 sc_h = static_cast<__fp16>(amax > 0.0f ? (amax / 127.0f) : 0.0f);
          const float sc = static_cast<float>(sc_h);
          const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
          sc_out[r] = sc_h;
          // 4x4 block-interleaved for zero-vpaddq vdotq_laneq_s32:
          // quad q=0..7 holds [row0[4q..4q+3], row1[4q..4q+3], row2[4q..4q+3], row3[4q..4q+3]].
          for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lrintf(vals[i] * inv));
            q_out[(i >> 2) * 16 + r * 4 + (i & 3)] = static_cast<int8_t>(std::clamp(q, -127, 127));
          }
        }
        dst += kGroupBytes;
      }
    }
  }

  // Pack from MLX weight w_kn of shape [K, N] (bf16).
  void pack_from_mx_kn(const mlx::core::array& w_kn) {
    if (w_kn.ndim() != 2 || w_kn.dtype() != mlx::core::bfloat16) {
      throw std::runtime_error("Q8Matrix::pack_from_mx_kn expects 2D bf16");
    }
    const int k = w_kn.shape(0);
    const int n = w_kn.shape(1);
    const auto* p = reinterpret_cast<const uint16_t*>(w_kn.data<mlx::core::bfloat16_t>());
    // Row in [N, K] corresponds to dim 1 (stride[1]), col in [N, K] corresponds to dim 0 (stride[0]).
    pack_from_bf16_strided(p, n, k, w_kn.strides()[1], w_kn.strides()[0]);
  }

  // Compute y[m, (r0..r1) - y_row_offset] = (add_to_y ? existing : 0) + x[m] @ W[r0..r1]^T (+ bias).
  // r0, r1 must be multiples of 4.
  template <int M, bool AddInPlace = false>
  inline void gemm_rows(const int8_t* xq, const float* xsc, float* y, int y_stride, int r0, int r1,
                        const float* bias = nullptr, int y_row_offset = 0) const {
    const size_t tile_bytes = static_cast<size_t>(ng) * kGroupBytes;
    const int b0 = r0 >> 2;
    const int b1 = r1 >> 2;
    const uint8_t* p = data.ptr + static_cast<size_t>(b0) * tile_bytes;

    for (int b = b0; b < b1; ++b) {
      float32x4_t acc[M];
      if (bias) {
        float32x4_t bv = vld1q_f32(bias + b * 4);
        for (int m = 0; m < M; ++m) acc[m] = bv;
      } else {
        for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
      }

      for (int g = 0; g < ng; ++g) {
        __builtin_prefetch(p + 2 * kGroupBytes, 0, 1);
        const float32x4_t wsc = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(p)));
        const int8_t* qp = reinterpret_cast<const int8_t*>(p + 8);
        if constexpr (M <= 4) {
          const int8x16_t w0 = vld1q_s8(qp + 0);
          const int8x16_t w1 = vld1q_s8(qp + 16);
          const int8x16_t w2 = vld1q_s8(qp + 32);
          const int8x16_t w3 = vld1q_s8(qp + 48);
          const int8x16_t w4 = vld1q_s8(qp + 64);
          const int8x16_t w5 = vld1q_s8(qp + 80);
          const int8x16_t w6 = vld1q_s8(qp + 96);
          const int8x16_t w7 = vld1q_s8(qp + 112);
          #pragma unroll
          for (int m = 0; m < M; ++m) {
            const int8_t* xm = xq + static_cast<size_t>(m) * K + g * 32;
            const int8x16_t x0 = vld1q_s8(xm);
            const int8x16_t x1 = vld1q_s8(xm + 16);
            int32x4_t sa = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);
            int32x4_t sb = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0);
            sa = vdotq_laneq_s32(sa, w1, x0, 1);
            sb = vdotq_laneq_s32(sb, w5, x1, 1);
            sa = vdotq_laneq_s32(sa, w2, x0, 2);
            sb = vdotq_laneq_s32(sb, w6, x1, 2);
            sa = vdotq_laneq_s32(sa, w3, x0, 3);
            sb = vdotq_laneq_s32(sb, w7, x1, 3);
            acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(vaddq_s32(sa, sb)),
                               vmulq_n_f32(wsc, xsc[static_cast<size_t>(m) * ng + g]));
          }
        } else {
          // Two-phase 4-weight-register split eliminates AArch64 NEON register spills for M=6,8,9,12!
          int32x4_t s[M];
          {
            const int8x16_t w0 = vld1q_s8(qp + 0);
            const int8x16_t w1 = vld1q_s8(qp + 16);
            const int8x16_t w2 = vld1q_s8(qp + 32);
            const int8x16_t w3 = vld1q_s8(qp + 48);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
              const int8x16_t x0 = vld1q_s8(xq + static_cast<size_t>(m) * K + g * 32);
              int32x4_t sa = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);
              sa = vdotq_laneq_s32(sa, w1, x0, 1);
              sa = vdotq_laneq_s32(sa, w2, x0, 2);
              s[m] = vdotq_laneq_s32(sa, w3, x0, 3);
            }
          }
          {
            const int8x16_t w4 = vld1q_s8(qp + 64);
            const int8x16_t w5 = vld1q_s8(qp + 80);
            const int8x16_t w6 = vld1q_s8(qp + 96);
            const int8x16_t w7 = vld1q_s8(qp + 112);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
              const int8x16_t x1 = vld1q_s8(xq + static_cast<size_t>(m) * K + g * 32 + 16);
              int32x4_t sb = vdotq_laneq_s32(s[m], w4, x1, 0);
              sb = vdotq_laneq_s32(sb, w5, x1, 1);
              sb = vdotq_laneq_s32(sb, w6, x1, 2);
              sb = vdotq_laneq_s32(sb, w7, x1, 3);
              acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(sb),
                                 vmulq_n_f32(wsc, xsc[static_cast<size_t>(m) * ng + g]));
            }
          }
        }
        p += kGroupBytes;
      }

      const int dst_col = b * 4 - y_row_offset;
      for (int m = 0; m < M; ++m) {
        float* dst = y + static_cast<size_t>(m) * y_stride + dst_col;
        if constexpr (AddInPlace) {
          vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc[m]));
        } else {
          vst1q_f32(dst, acc[m]);
        }
      }
    }
  }
};

// 4-row interleaved Q4_0 (g=32, fp16 scale, signed [-8..7] stored +8 as unsigned nibble) [N, K].
// Each 4-row tile has (K/32) groups of 72 bytes: [4 x fp16 scales (8B)] + [4 x 16 uint8 (64B)].
// Low nibbles encode elements 0..15, high nibbles encode elements 16..31.
struct Q4Matrix {
  int N = 0;
  int K = 0;
  int ng = 0;
  AlignedBuf data;

  static constexpr size_t kGroupBytes = 8 + 4 * 16;  // 72 bytes

  void pack_from_bf16_strided(const uint16_t* base, int n, int k, int64_t row_stride,
                              int64_t col_stride) {
    if (n % 4 != 0 || k % kGroup != 0) {
      throw std::runtime_error("Q4Matrix requires N%4==0 and K%32==0");
    }
    N = n;
    K = k;
    ng = k / kGroup;
    const size_t n4 = static_cast<size_t>(n / 4);
    data.alloc(n4 * static_cast<size_t>(ng) * kGroupBytes);
    uint8_t* dst = data.ptr;
    for (size_t b = 0; b < n4; ++b) {
      for (int g = 0; g < ng; ++g) {
        auto* sc_out = reinterpret_cast<__fp16*>(dst);
        uint8_t* q_out = dst + 8;
        for (int r = 0; r < 4; ++r) {
          const int row = static_cast<int>(b * 4 + r);
          float vals[32];
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float v = bf16_to_f32(
                base[static_cast<size_t>(row) * row_stride + static_cast<size_t>(g * 32 + i) * col_stride]);
            vals[i] = v;
            amax = std::max(amax, std::abs(v));
          }
          const __fp16 sc_h = static_cast<__fp16>(amax > 0.0f ? (amax / 7.0f) : 0.0f);
          const float sc = static_cast<float>(sc_h);
          const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
          sc_out[r] = sc_h;
          // 4x4 block-interleaved for zero-vpaddq vdotq_laneq_s32:
          // q_out[q*16 + r*4 + (0..3)] holds low=elems[4q..4q+3], high=elems[16+4q..16+4q+3].
          for (int i = 0; i < 16; ++i) {
            int qlo = std::clamp(static_cast<int>(std::lrintf(vals[i] * inv)), -7, 7) + 8;
            int qhi = std::clamp(static_cast<int>(std::lrintf(vals[i + 16] * inv)), -7, 7) + 8;
            q_out[(i >> 2) * 16 + r * 4 + (i & 3)] =
                static_cast<uint8_t>((qlo & 0x0f) | ((qhi & 0x0f) << 4));
          }
        }
        dst += kGroupBytes;
      }
    }
  }

  void pack_from_mx_kn(const mlx::core::array& w_kn) {
    if (w_kn.ndim() != 2 || w_kn.dtype() != mlx::core::bfloat16) {
      throw std::runtime_error("Q4Matrix::pack_from_mx_kn expects 2D bf16");
    }
    const int k = w_kn.shape(0);
    const int n = w_kn.shape(1);
    const auto* p = reinterpret_cast<const uint16_t*>(w_kn.data<mlx::core::bfloat16_t>());
    pack_from_bf16_strided(p, n, k, w_kn.strides()[1], w_kn.strides()[0]);
  }

  template <int M, bool AddInPlace = false>
  inline void gemm_rows(const int8_t* xq, const float* xsc, float* y, int y_stride, int r0, int r1,
                        const float* bias = nullptr, int y_col_offset = 0) const {
    const size_t tile_bytes = static_cast<size_t>(ng) * kGroupBytes;
    const int b0 = r0 >> 2;
    const int b1 = r1 >> 2;
    const uint8_t* p = data.ptr + static_cast<size_t>(b0) * tile_bytes;
    const uint8x16_t mask0f = vdupq_n_u8(0x0f);
    const int8x16_t bias8 = vdupq_n_s8(8);

    for (int b = b0; b < b1; ++b) {
      float32x4_t acc[M];
      if (bias) {
        float32x4_t bv = vld1q_f32(bias + b * 4);
        for (int m = 0; m < M; ++m) acc[m] = bv;
      } else {
        for (int m = 0; m < M; ++m) acc[m] = vdupq_n_f32(0.0f);
      }

      for (int g = 0; g < ng; ++g) {
        __builtin_prefetch(p + 2 * kGroupBytes, 0, 1);
        const float32x4_t wsc = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(p)));
        const uint8_t* qp = p + 8;
        const uint8x16_t p0 = vld1q_u8(qp + 0);
        const uint8x16_t p1 = vld1q_u8(qp + 16);
        const uint8x16_t p2 = vld1q_u8(qp + 32);
        const uint8x16_t p3 = vld1q_u8(qp + 48);
        const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
        const int8x16_t w4 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
        const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
        const int8x16_t w5 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);
        const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), bias8);
        const int8x16_t w6 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), bias8);
        const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), bias8);
        const int8x16_t w7 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), bias8);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
          const int8_t* xm = xq + static_cast<size_t>(m) * K + g * 32;
          const int8x16_t x0 = vld1q_s8(xm);
          const int8x16_t x1 = vld1q_s8(xm + 16);
          int32x4_t sa = vdotq_laneq_s32(vdupq_n_s32(0), w0, x0, 0);
          int32x4_t sb = vdotq_laneq_s32(vdupq_n_s32(0), w4, x1, 0);
          sa = vdotq_laneq_s32(sa, w1, x0, 1);
          sb = vdotq_laneq_s32(sb, w5, x1, 1);
          sa = vdotq_laneq_s32(sa, w2, x0, 2);
          sb = vdotq_laneq_s32(sb, w6, x1, 2);
          sa = vdotq_laneq_s32(sa, w3, x0, 3);
          sb = vdotq_laneq_s32(sb, w7, x1, 3);
          acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(vaddq_s32(sa, sb)),
                             vmulq_n_f32(wsc, xsc[static_cast<size_t>(m) * ng + g]));
        }
        p += kGroupBytes;
      }

      for (int m = 0; m < M; ++m) {
        float* yp = y + static_cast<size_t>(m) * y_stride + (b * 4 - y_col_offset);
        if constexpr (AddInPlace) {
          vst1q_f32(yp, vaddq_f32(vld1q_f32(yp), acc[m]));
        } else {
          vst1q_f32(yp, acc[m]);
        }
      }
    }
  }
};

}  // namespace qdot
}  // namespace fornace_voice
#endif
