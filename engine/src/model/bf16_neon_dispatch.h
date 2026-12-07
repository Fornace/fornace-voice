#pragma once

#include <arm_neon.h>
#include <cstdint>

namespace fornace_voice::bf16_neon {

// Baseline armv8.5-a (M1+) NEON FP32 fallback for packed 16-col BF16 tile dot products
// (layout: w packed in blocks of 4 K-elements x 16 cols -> 64 uint16 per K-step of 4).
inline void dot16_tile_f32_fallback(const uint16_t* x, const uint16_t* w, int K,
                                    float out16[16]) {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  for (int ki = 0; ki < K; ki += 4) {
    const float32x4_t xv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + ki), 16));
    // Packed layout matches vbfdotq_f32: each output col c has 4 consecutive bf16 values
    // stored at w[c*4 .. c*4+3] for this 4-element K slice.
    float tmp[16];
    for (int c = 0; c < 16; ++c) {
      const float32x4_t wv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + c * 4), 16));
      tmp[c] = vaddvq_f32(vmulq_f32(xv, wv));
    }
    acc0 = vaddq_f32(acc0, vld1q_f32(tmp + 0));
    acc1 = vaddq_f32(acc1, vld1q_f32(tmp + 4));
    acc2 = vaddq_f32(acc2, vld1q_f32(tmp + 8));
    acc3 = vaddq_f32(acc3, vld1q_f32(tmp + 12));
    w += 64;
  }
  vst1q_f32(out16 + 0, acc0);
  vst1q_f32(out16 + 4, acc1);
  vst1q_f32(out16 + 8, acc2);
  vst1q_f32(out16 + 12, acc3);
}

inline void dot32_tile_f32_fallback(const uint16_t* x, const uint16_t* w, int K,
                                    float out32[32]) {
  float32x4_t acc[8];
  for (int g = 0; g < 8; ++g) acc[g] = vdupq_n_f32(0.0f);
  for (int ki = 0; ki < K; ki += 4) {
    const float32x4_t xv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + ki), 16));
    float tmp[32];
    for (int c = 0; c < 32; ++c) {
      const float32x4_t wv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w + c * 4), 16));
      tmp[c] = vaddvq_f32(vmulq_f32(xv, wv));
    }
    for (int g = 0; g < 8; ++g) acc[g] = vaddq_f32(acc[g], vld1q_f32(tmp + g * 4));
    w += 128;
  }
  for (int g = 0; g < 8; ++g) vst1q_f32(out32 + g * 4, acc[g]);
}

// Isolated FEAT_BF16 (+bf16 TU) fast kernels — ONLY call when fornace_voice::cpu_caps::has_bf16() is true!
void dot16_tile_bf16(const uint16_t* x, const uint16_t* w, int K, float out16[16]);
void dot32_tile_bf16(const uint16_t* x, const uint16_t* w, int K, float out32[32]);

// Isolated FEAT_BF16 kernel for BoundaryRepair::apply_m1 (4 packed rows x K -> 4 FP32 dots).
void boundary_m1_row4_bf16(const uint16_t* x, const uint16_t* w0, int k_pad, float out4[4]);
void boundary_m1_row8_bf16(const uint16_t* x, const uint16_t* w0, const uint16_t* w1,
                           int k_pad, float out8[8]);

inline void boundary_m1_row4_f32_fallback(const uint16_t* x, const uint16_t* w0, int k_pad,
                                          float out4[4]) {
  float32x4_t acc = vdupq_n_f32(0.0f);
  for (int ki = 0; ki < k_pad; ki += 4) {
    const float32x4_t xv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + ki), 16));
    float d[4];
    for (int r = 0; r < 4; ++r) {
      const float32x4_t wv = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w0 + r * 4), 16));
      d[r] = vaddvq_f32(vmulq_f32(xv, wv));
    }
    acc = vaddq_f32(acc, vld1q_f32(d));
    w0 += 16;
  }
  vst1q_f32(out4, acc);
}

}  // namespace fornace_voice::bf16_neon
