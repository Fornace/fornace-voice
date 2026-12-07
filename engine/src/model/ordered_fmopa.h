#pragma once
#include <arm_sme.h>
#include <arm_sve.h>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fornace_voice {
// [tiles,K,64] BF16 column panels. The reference FP32 GEMM starts at bias
// and applies one FMA per K, in order. Never round the (FP32) activations.
// This entry requires a 64-byte streaming vector and 2 or 3 activation rows.
__arm_locally_streaming __arm_new("za")
inline void ordered_fmopa64(const float* x4,const uint16_t* packed,const float* bias,float* y,
                            int m,int n,int k,int first,int end) {
  auto pg=svptrue_b32(); auto rows=svwhilelt_b32(uint64_t(0),uint64_t(m));
  for(int tile=first;tile<end;++tile){
    const int col=tile*64;
    auto b0=svld1_f32(pg,bias+col),b1=svld1_f32(pg,bias+col+16);
    auto b2=svld1_f32(pg,bias+col+32),b3=svld1_f32(pg,bias+col+48);
    for(int r=0;r<m;++r){svwrite_hor_za32_f32_m(0,r,pg,b0);svwrite_hor_za32_f32_m(1,r,pg,b1);svwrite_hor_za32_f32_m(2,r,pg,b2);svwrite_hor_za32_f32_m(3,r,pg,b3);}
    auto w=packed+size_t(tile)*k*64;
    for(int a=0;a<k;++a,w+=64){auto x=svld1_f32(rows,x4+4*a);
      auto v0=svreinterpret_f32(svlsl_n_u32_x(pg,svld1uh_u32(pg,w),16));
      auto v1=svreinterpret_f32(svlsl_n_u32_x(pg,svld1uh_u32(pg,w+16),16));
      auto v2=svreinterpret_f32(svlsl_n_u32_x(pg,svld1uh_u32(pg,w+32),16));
      auto v3=svreinterpret_f32(svlsl_n_u32_x(pg,svld1uh_u32(pg,w+48),16));
      svmopa_za32_f32_m(0,rows,pg,x,v0);svmopa_za32_f32_m(1,rows,pg,x,v1);
      svmopa_za32_f32_m(2,rows,pg,x,v2);svmopa_za32_f32_m(3,rows,pg,x,v3);
    }
    for(int r=0;r<m;++r){auto out=y+size_t(r)*n+col;
      svst1_hor_za32(0,r,pg,out);svst1_hor_za32(1,r,pg,out+16);
      svst1_hor_za32(2,r,pg,out+32);svst1_hor_za32(3,r,pg,out+48);}
  }
}

#ifdef __ARM_FEATURE_SME2
namespace detail {

#define FORNACE_VOICE_SME2_ZA4_STEP(L)                                              \
  do {                                                                     \
    svuint16x2_t ww = svld1_u16_x2(pn16, w);                               \
    w += 64;                                                               \
    svuint16x2_t z01 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww, 0))); \
    svuint16x2_t z23 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww, 1))); \
    svfloat32x4_t f = svcreate4_f32(                                       \
        svreinterpret_f32_u16(svget2_u16(z01, 0)),                         \
        svreinterpret_f32_u16(svget2_u16(z01, 1)),                         \
        svreinterpret_f32_u16(svget2_u16(z23, 0)),                         \
        svreinterpret_f32_u16(svget2_u16(z23, 1)));                        \
    svmla_lane_za32_f32_vg1x4(0, f, xv0, L);                               \
    if constexpr (M >= 2) svmla_lane_za32_f32_vg1x4(1, f, xv1, L);         \
    if constexpr (M >= 3) svmla_lane_za32_f32_vg1x4(2, f, xv2, L);         \
  } while (0)

// Bit-exact streaming SME2 multi-vector widening + indexed ZA FMLA over
// immutable [tiles, K, 64] BF16 weight panels, reading row-major FP32 x
// directly (no x4 transpose/pack) with dynamic 64-col tile claiming.
// Accumulates from bias[col..col+64) in strict K order (0..K-1), matching
// ordered_fmopa64 and sequential IEEE-754 FMA bit-for-bit.
template <int M>
__arm_locally_streaming __arm_new("za")
inline int ordered_sme2_vg1x4_dyn_m(const float* x, const uint16_t* packed, const float* bias,
                                    float* y, int n, int k, std::atomic<int>& cursor,
                                    int total_tiles, int* claimed) {
  auto pn16 = svptrue_c16();
  auto pn32 = svptrue_c32();
  auto pg = svptrue_b32();
  auto zero = svdup_u16(0);
  const float* x0 = x;
  const float* x1 = x + k;
  const float* x2 = x + 2 * k;
  int nclaimed = 0;

  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= total_tiles) break;
    if (claimed != nullptr) claimed[nclaimed++] = tile;
    const int col = tile * 64;
    svfloat32x4_t b = svld1_f32_x4(pn32, bias + col);
    svwrite_za32_f32_vg1x4(0, b);
    if constexpr (M >= 2) svwrite_za32_f32_vg1x4(1, b);
    if constexpr (M >= 3) svwrite_za32_f32_vg1x4(2, b);

    const uint16_t* w = packed + size_t(tile) * size_t(k) * 64;
    int a = 0;
    for (; a + 4 <= k; a += 4) {
      svfloat32_t xv0 = svld1rq_f32(pg, x0 + a);
      svfloat32_t xv1, xv2;
      if constexpr (M >= 2) xv1 = svld1rq_f32(pg, x1 + a);
      if constexpr (M >= 3) xv2 = svld1rq_f32(pg, x2 + a);
      FORNACE_VOICE_SME2_ZA4_STEP(0);
      FORNACE_VOICE_SME2_ZA4_STEP(1);
      FORNACE_VOICE_SME2_ZA4_STEP(2);
      FORNACE_VOICE_SME2_ZA4_STEP(3);
    }
    for (; a < k; ++a) {
      svfloat32_t xv0 = svdup_f32(x0[a]);
      svfloat32_t xv1, xv2;
      if constexpr (M >= 2) xv1 = svdup_f32(x1[a]);
      if constexpr (M >= 3) xv2 = svdup_f32(x2[a]);
      FORNACE_VOICE_SME2_ZA4_STEP(0);
    }

    svst1_f32_x4(pn32, y + col, svread_za32_f32_vg1x4(0));
    if constexpr (M >= 2) svst1_f32_x4(pn32, y + size_t(n) + col, svread_za32_f32_vg1x4(1));
    if constexpr (M >= 3) svst1_f32_x4(pn32, y + 2 * size_t(n) + col, svread_za32_f32_vg1x4(2));
  }
  return nclaimed;
}

#undef FORNACE_VOICE_SME2_ZA4_STEP

}  // namespace detail

inline int ordered_sme2_vg1x4_dyn(const float* x, const uint16_t* packed, const float* bias,
                                  float* y, int m, int n, int k, std::atomic<int>& cursor,
                                  int total_tiles, int* claimed = nullptr) {
  if (m == 1) {
    return detail::ordered_sme2_vg1x4_dyn_m<1>(x, packed, bias, y, n, k, cursor, total_tiles, claimed);
  }
  if (m == 2) {
    return detail::ordered_sme2_vg1x4_dyn_m<2>(x, packed, bias, y, n, k, cursor, total_tiles, claimed);
  }
  return detail::ordered_sme2_vg1x4_dyn_m<3>(x, packed, bias, y, n, k, cursor, total_tiles, claimed);
}
#endif  // __ARM_FEATURE_SME2

}  // namespace fornace_voice
