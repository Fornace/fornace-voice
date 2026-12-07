// Dedicated FEAT_BF16 translation unit (-march=armv8.6-a+bf16 on arm64).
// NEVER called unless fornace_voice::cpu_caps::has_bf16() returns true at runtime.

#include "model/bf16_neon_dispatch.h"

namespace fornace_voice::bf16_neon {

#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC) || defined(__ARM_FEATURE_BF16)

void dot16_tile_bf16(const uint16_t* x, const uint16_t* w_u16, int K, float out16[16]) {
  const auto* xbf = reinterpret_cast<const __bf16*>(x);
  const auto* w = reinterpret_cast<const __bf16*>(w_u16);
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
  float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
  float32x4_t c0 = vdupq_n_f32(0.0f), c1 = vdupq_n_f32(0.0f);
  float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
  int ki = 0;
  for (; ki + 7 < K; ki += 8) {
    bfloat16x8_t x8 = vld1q_bf16(xbf + ki);
    bfloat16x4_t xl = vget_low_bf16(x8), xh = vget_high_bf16(x8);
    bfloat16x8_t vxl = vcombine_bf16(xl, xl), vxh = vcombine_bf16(xh, xh);
    bfloat16x8x4_t w0 = vld1q_bf16_x4(w + 0);
    bfloat16x8x4_t w1 = vld1q_bf16_x4(w + 32);
    a0 = vbfdotq_f32(a0, vxl, w0.val[0]);
    a1 = vbfdotq_f32(a1, vxl, w0.val[1]);
    b0 = vbfdotq_f32(b0, vxl, w0.val[2]);
    b1 = vbfdotq_f32(b1, vxl, w0.val[3]);
    c0 = vbfdotq_f32(c0, vxl, w1.val[0]);
    c1 = vbfdotq_f32(c1, vxl, w1.val[1]);
    d0 = vbfdotq_f32(d0, vxl, w1.val[2]);
    d1 = vbfdotq_f32(d1, vxl, w1.val[3]);
    bfloat16x8x4_t w2 = vld1q_bf16_x4(w + 64);
    bfloat16x8x4_t w3 = vld1q_bf16_x4(w + 96);
    a0 = vbfdotq_f32(a0, vxh, w2.val[0]);
    a1 = vbfdotq_f32(a1, vxh, w2.val[1]);
    b0 = vbfdotq_f32(b0, vxh, w2.val[2]);
    b1 = vbfdotq_f32(b1, vxh, w2.val[3]);
    c0 = vbfdotq_f32(c0, vxh, w3.val[0]);
    c1 = vbfdotq_f32(c1, vxh, w3.val[1]);
    d0 = vbfdotq_f32(d0, vxh, w3.val[2]);
    d1 = vbfdotq_f32(d1, vxh, w3.val[3]);
    w += 128;
  }
  for (; ki < K; ki += 4) {
    bfloat16x4_t xl = vld1_bf16(xbf + ki);
    bfloat16x8_t vxl = vcombine_bf16(xl, xl);
    bfloat16x8x4_t w0 = vld1q_bf16_x4(w + 0);
    bfloat16x8x4_t w1 = vld1q_bf16_x4(w + 32);
    a0 = vbfdotq_f32(a0, vxl, w0.val[0]);
    a1 = vbfdotq_f32(a1, vxl, w0.val[1]);
    b0 = vbfdotq_f32(b0, vxl, w0.val[2]);
    b1 = vbfdotq_f32(b1, vxl, w0.val[3]);
    c0 = vbfdotq_f32(c0, vxl, w1.val[0]);
    c1 = vbfdotq_f32(c1, vxl, w1.val[1]);
    d0 = vbfdotq_f32(d0, vxl, w1.val[2]);
    d1 = vbfdotq_f32(d1, vxl, w1.val[3]);
    w += 64;
  }
  vst1q_f32(out16 + 0, vpaddq_f32(a0, a1));
  vst1q_f32(out16 + 4, vpaddq_f32(b0, b1));
  vst1q_f32(out16 + 8, vpaddq_f32(c0, c1));
  vst1q_f32(out16 + 12, vpaddq_f32(d0, d1));
}

void dot32_tile_bf16(const uint16_t* x, const uint16_t* w_u16, int K, float out32[32]) {
  const auto* xbf = reinterpret_cast<const __bf16*>(x);
  const auto* w = reinterpret_cast<const __bf16*>(w_u16);
  float32x4_t ga0 = vdupq_n_f32(0.0f), ga1 = vdupq_n_f32(0.0f);
  float32x4_t gb0 = vdupq_n_f32(0.0f), gb1 = vdupq_n_f32(0.0f);
  float32x4_t gc0 = vdupq_n_f32(0.0f), gc1 = vdupq_n_f32(0.0f);
  float32x4_t gd0 = vdupq_n_f32(0.0f), gd1 = vdupq_n_f32(0.0f);
  float32x4_t ua0 = vdupq_n_f32(0.0f), ua1 = vdupq_n_f32(0.0f);
  float32x4_t ub0 = vdupq_n_f32(0.0f), ub1 = vdupq_n_f32(0.0f);
  float32x4_t uc0 = vdupq_n_f32(0.0f), uc1 = vdupq_n_f32(0.0f);
  float32x4_t ud0 = vdupq_n_f32(0.0f), ud1 = vdupq_n_f32(0.0f);
  for (int ki = 0; ki < K; ki += 4) {
    bfloat16x4_t xl = vld1_bf16(xbf + ki);
    bfloat16x8_t vx = vcombine_bf16(xl, xl);
    bfloat16x8x4_t w0 = vld1q_bf16_x4(w + 0);
    bfloat16x8x4_t w1 = vld1q_bf16_x4(w + 32);
    bfloat16x8x4_t w2 = vld1q_bf16_x4(w + 64);
    bfloat16x8x4_t w3 = vld1q_bf16_x4(w + 96);
    ga0 = vbfdotq_f32(ga0, vx, w0.val[0]);
    ga1 = vbfdotq_f32(ga1, vx, w0.val[1]);
    gb0 = vbfdotq_f32(gb0, vx, w0.val[2]);
    gb1 = vbfdotq_f32(gb1, vx, w0.val[3]);
    gc0 = vbfdotq_f32(gc0, vx, w1.val[0]);
    gc1 = vbfdotq_f32(gc1, vx, w1.val[1]);
    gd0 = vbfdotq_f32(gd0, vx, w1.val[2]);
    gd1 = vbfdotq_f32(gd1, vx, w1.val[3]);
    ua0 = vbfdotq_f32(ua0, vx, w2.val[0]);
    ua1 = vbfdotq_f32(ua1, vx, w2.val[1]);
    ub0 = vbfdotq_f32(ub0, vx, w2.val[2]);
    ub1 = vbfdotq_f32(ub1, vx, w2.val[3]);
    uc0 = vbfdotq_f32(uc0, vx, w3.val[0]);
    uc1 = vbfdotq_f32(uc1, vx, w3.val[1]);
    ud0 = vbfdotq_f32(ud0, vx, w3.val[2]);
    ud1 = vbfdotq_f32(ud1, vx, w3.val[3]);
    w += 128;
  }
  vst1q_f32(out32 + 0, vpaddq_f32(ga0, ga1));
  vst1q_f32(out32 + 4, vpaddq_f32(gb0, gb1));
  vst1q_f32(out32 + 8, vpaddq_f32(gc0, gc1));
  vst1q_f32(out32 + 12, vpaddq_f32(gd0, gd1));
  vst1q_f32(out32 + 16, vpaddq_f32(ua0, ua1));
  vst1q_f32(out32 + 20, vpaddq_f32(ub0, ub1));
  vst1q_f32(out32 + 24, vpaddq_f32(uc0, uc1));
  vst1q_f32(out32 + 28, vpaddq_f32(ud0, ud1));
}

void boundary_m1_row4_bf16(const uint16_t* x, const uint16_t* w0_u16, int k_pad, float out4[4]) {
  const auto* xbf = reinterpret_cast<const __bf16*>(x);
  const auto* w0 = reinterpret_cast<const __bf16*>(w0_u16);
  float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
  for (int ki = 0; ki < k_pad; ki += 4) {
    bfloat16x4_t x4 = vld1_bf16(xbf + ki);
    bfloat16x8_t vx = vcombine_bf16(x4, x4);
    a0 = vbfdotq_f32(a0, vx, vld1q_bf16(w0));
    a1 = vbfdotq_f32(a1, vx, vld1q_bf16(w0 + 8));
    w0 += 16;
  }
  vst1q_f32(out4, vpaddq_f32(a0, a1));
}

void boundary_m1_row8_bf16(const uint16_t* x, const uint16_t* w0_u16, const uint16_t* w1_u16,
                           int k_pad, float out8[8]) {
  const auto* xbf = reinterpret_cast<const __bf16*>(x);
  const auto* w0 = reinterpret_cast<const __bf16*>(w0_u16);
  const auto* w1 = reinterpret_cast<const __bf16*>(w1_u16);
  float32x4_t a0 = vdupq_n_f32(0.f), a1 = vdupq_n_f32(0.f);
  float32x4_t b0 = vdupq_n_f32(0.f), b1 = vdupq_n_f32(0.f);
  for (int ki = 0; ki < k_pad; ki += 4) {
    bfloat16x4_t x4 = vld1_bf16(xbf + ki);
    bfloat16x8_t vx = vcombine_bf16(x4, x4);
    a0 = vbfdotq_f32(a0, vx, vld1q_bf16(w0));
    a1 = vbfdotq_f32(a1, vx, vld1q_bf16(w0 + 8));
    b0 = vbfdotq_f32(b0, vx, vld1q_bf16(w1));
    b1 = vbfdotq_f32(b1, vx, vld1q_bf16(w1 + 8));
    w0 += 16;
    w1 += 16;
  }
  vst1q_f32(out8 + 0, vpaddq_f32(a0, a1));
  vst1q_f32(out8 + 4, vpaddq_f32(b0, b1));
}

#else

void dot16_tile_bf16(const uint16_t* x, const uint16_t* w, int K, float out16[16]) {
  dot16_tile_f32_fallback(x, w, K, out16);
}
void dot32_tile_bf16(const uint16_t* x, const uint16_t* w, int K, float out32[32]) {
  dot32_tile_f32_fallback(x, w, K, out32);
}
void boundary_m1_row4_bf16(const uint16_t* x, const uint16_t* w0, int k_pad, float out4[4]) {
  boundary_m1_row4_f32_fallback(x, w0, k_pad, out4);
}
void boundary_m1_row8_bf16(const uint16_t* x, const uint16_t* w0, const uint16_t* w1,
                           int k_pad, float out8[8]) {
  boundary_m1_row4_f32_fallback(x, w0, k_pad, out8 + 0);
  boundary_m1_row4_f32_fallback(x, w1, k_pad, out8 + 4);
}

#endif

}  // namespace fornace_voice::bf16_neon
