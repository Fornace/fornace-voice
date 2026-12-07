#include "model/lm_native_step.h"

#ifdef FORNACE_VOICE_CPU_ONLY

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <simd/math.h>
#include <simd/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "model/bf16_neon_dispatch.h"
#include "model/cpu_caps.h"
#include "model/quant_sdot.h"
#include "model/lm_trunk.h"
#include "model/sme_dispatch.h"
#include "model/vendor_team.h"

namespace fornace_voice {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace {

static_assert(kLmLayers == 24);
static_assert(kLmHidden == 896);
static_assert(kLmIntermediate == 4864);
static_assert(kLmHeads == 14);
static_assert(kLmKvHeads == 2);
static_assert(kLmHeadDim == 64);

constexpr int kH = kLmHidden;           // 896
constexpr int kInter = kLmIntermediate; // 4864
constexpr int kQkvOut = kLmQkvDim;      // 1152
constexpr int kQDim = kLmHidden;        // 896
constexpr int kKVDim = kLmKvDim;        // 128
constexpr float kRmsEps = 1.0e-6f;
constexpr float kRopeTheta = 1000000.0f;
constexpr int kRepairCols = 64;
constexpr float kTolScale896 = 6.0e-7f;
constexpr float kTolScale4864 = 1.2e-6f;
constexpr float kBiasF32Margin = 2.5e-7f;

using U = uint16_t;

static void* alloc_aligned_128(size_t bytes) {
  size_t aligned = (bytes + 127) & ~size_t(127);
  void* p = nullptr;
  if (posix_memalign(&p, 128, aligned ? aligned : 128) != 0 || !p) {
    throw std::bad_alloc();
  }
  return p;
}

static inline float widen_bf16(U x) {
  return std::bit_cast<float>(static_cast<uint32_t>(x) << 16);
}

static inline U narrow_bf16(float x) {
  if (std::isnan(x)) return 0x7FC0u;
  uint32_t u = std::bit_cast<uint32_t>(x);
  u += ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<U>(u >> 16);
}

#pragma clang fp contract(off)
static inline U bf16_add(U a, U b) { return narrow_bf16(widen_bf16(a) + widen_bf16(b)); }
static inline U bf16_sub(U a, U b) { return narrow_bf16(widen_bf16(a) - widen_bf16(b)); }
static inline U bf16_mul(U a, U b) { return narrow_bf16(widen_bf16(a) * widen_bf16(b)); }

// Exact MLX simd::exp<float, 1> (mlx/backend/cpu/simd/math.h)
static inline float mlx_exp_f32_scalar(float x_init) {
  float x = x_init * 1.442695f;
  float ipart = std::floor(x + 0.5f);
  float fpart = x - ipart;
  x = 1.535336188319500e-4f;
  x = std::fma(x, fpart, 1.339887440266574e-3f);
  x = std::fma(x, fpart, 9.618437357674640e-3f);
  x = std::fma(x, fpart, 5.550332471162809e-2f);
  x = std::fma(x, fpart, 2.402264791363012e-1f);
  x = std::fma(x, fpart, 6.931472028550421e-1f);
  x = std::fma(x, fpart, 1.000000000000000f);
  int32_t epart = (static_cast<int32_t>(ipart) + 127) << 23;
  float res = std::isnan(x_init) ? x_init : (std::bit_cast<float>(epart) * x);
  if (x_init > 88.0f) res = std::numeric_limits<float>::infinity();
  if (x_init < -88.0f) res = 0.0f;
  return res;
}

// Exact MLX simd::exp<float, 8>
static inline simd_float8 mlx_exp_f32_8(simd_float8 x_init) {
  simd_float8 x = x_init * 1.442695f;
  simd_float8 ipart = simd::floor(x + 0.5f);
  simd_float8 fpart = x - ipart;
  x = simd_float8(1.535336188319500e-4f);
  x = simd::muladd(x, fpart, simd_float8(1.339887440266574e-3f));
  x = simd::muladd(x, fpart, simd_float8(9.618437357674640e-3f));
  x = simd::muladd(x, fpart, simd_float8(5.550332471162809e-2f));
  x = simd::muladd(x, fpart, simd_float8(2.402264791363012e-1f));
  x = simd::muladd(x, fpart, simd_float8(6.931472028550421e-1f));
  x = simd::muladd(x, fpart, simd_float8(1.000000000000000f));
  simd_int8 epart = (simd::convert<int>(ipart) + 127) << 23;
  simd_float8 eflt;
  std::memcpy(&eflt, &epart, sizeof(eflt));
  simd_float8 res =
      simd::bitselect(eflt * x, x_init, simd::convert<int>(x_init != x_init));
  res = simd::bitselect(res, simd_float8(std::numeric_limits<float>::infinity()),
                        simd::convert<int>(x_init > 88.0f));
  res = simd::bitselect(res, simd_float8(0.0f), simd::convert<int>(x_init < -88.0f));
  return res;
}

// Exact MLX simd::sincos<Sine, float, 8>
template <bool Sine>
static inline simd_float8 mlx_sincos_f32_8(simd_float8 in) {
  if (simd::any(simd::abs(in) > 8388608.0f)) {
    float tmp[8];
    std::memcpy(tmp, &in, sizeof(tmp));
    for (float& v : tmp) v = Sine ? std::sin(v) : std::cos(v);
    simd_float8 out;
    std::memcpy(&out, tmp, sizeof(tmp));
    return out;
  }
  auto sign_mask_sin = simd::convert<int>(in < 0.0f);
  simd_float8 x = simd::abs(in);
  simd_float8 y = x * 1.27323954473516f;
  simd_uint8 emm2 = simd::convert<uint32_t>(y);
  emm2 = (emm2 + 1u) & ~1u;
  y = simd::convert<float>(emm2);
  auto poly_mask = simd::convert<int>((emm2 & 2u) != 0u);
  x = simd::muladd(y, simd_float8(-0.78515625f), x);
  x = simd::muladd(y, simd_float8(-2.4187564849853515625e-4f), x);
  x = simd::muladd(y, simd_float8(-3.77489497744594108e-8f), x);
  sign_mask_sin = sign_mask_sin ^ simd::convert<int>((emm2 & 4u) != 0u);
  auto sign_mask_cos = simd::convert<int>(((emm2 - 2u) & 4u) != 0u);
  simd_float8 z = x * x;
  simd_float8 y1 =
      simd::muladd(z, simd_float8(2.443315711809948e-5f), simd_float8(-1.388731625493765e-3f));
  simd_float8 y2 =
      simd::muladd(z, simd_float8(-1.9515295891e-4f), simd_float8(8.3321608736e-3f));
  y1 = simd::muladd(y1, z, simd_float8(4.166664568298827e-2f));
  y2 = simd::muladd(y2, z, simd_float8(-1.6666654611e-1f));
  y1 = (y1 * z) * z;
  y2 = y2 * z;
  y2 = simd::muladd(x, y2, x);
  y1 = simd::muladd(z, simd_float8(-0.5f), y1) + 1.0f;
  if constexpr (Sine) {
    simd_float8 ys = simd::bitselect(y2, y1, poly_mask);
    return simd::bitselect(ys, -ys, sign_mask_sin);
  } else {
    simd_float8 yc = simd::bitselect(y1, y2, poly_mask);
    return simd::bitselect(-yc, yc, sign_mask_cos);
  }
}

// Exact MLX mx::fast::rms_norm(x, w, 1e-6f) on BF16 [896] + returns L2 norm of output.
static inline float rms_norm_896_and_l2(const U* x, const U* w, U* out) {
  simd_float8 acc = simd_float8(0.0f);
  for (int i = 0; i < kH; i += 8) {
    simd_float8 v = {widen_bf16(x[i]),     widen_bf16(x[i + 1]), widen_bf16(x[i + 2]),
                     widen_bf16(x[i + 3]), widen_bf16(x[i + 4]), widen_bf16(x[i + 5]),
                     widen_bf16(x[i + 6]), widen_bf16(x[i + 7])};
    acc = acc + v * v;
  }
  const float mean = simd::reduce_add(acc) * (1.0f / static_cast<float>(kH));
  const float inv = 1.0f / std::sqrt(mean + kRmsEps);
  float32x4_t l2 = vdupq_n_f32(0.0f);
  for (int i = 0; i < kH; i += 4) {
    U o0 = bf16_mul(narrow_bf16(widen_bf16(x[i + 0]) * inv), w[i + 0]);
    U o1 = bf16_mul(narrow_bf16(widen_bf16(x[i + 1]) * inv), w[i + 1]);
    U o2 = bf16_mul(narrow_bf16(widen_bf16(x[i + 2]) * inv), w[i + 2]);
    U o3 = bf16_mul(narrow_bf16(widen_bf16(x[i + 3]) * inv), w[i + 3]);
    out[i + 0] = o0;
    out[i + 1] = o1;
    out[i + 2] = o2;
    out[i + 3] = o3;
    float32x4_t f = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(out + i), 16));
    l2 = vfmaq_f32(l2, f, f);
  }
  return std::sqrt(vaddvq_f32(l2));
}

static inline float l2_norm_bf16(const U* x, int k) {
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < k; i += 8) {
    uint16x8_t raw = vld1q_u16(x + i);
    float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
    float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
    s0 = vfmaq_f32(s0, f0, f0);
    s1 = vfmaq_f32(s1, f1, f1);
  }
  return std::sqrt(vaddvq_f32(vaddq_f32(s0, s1)));
}

static void rope_cos_sin_bf16(int offset, U coss[32], U sins[32]) {
  static const std::array<float, 32> inv_freqs = []() {
    std::array<float, 32> f{};
    const float c = std::log(kRopeTheta) / 32.0f;
    for (int i = 0; i < 32; i += 8) {
      simd_float8 ar = {-float(i),     -float(i + 1), -float(i + 2), -float(i + 3),
                        -float(i + 4), -float(i + 5), -float(i + 6), -float(i + 7)};
      simd_float8 e = mlx_exp_f32_8(ar * c);
      std::memcpy(f.data() + i, &e, 32);
    }
    return f;
  }();
  const float pos = static_cast<float>(offset);
  for (int i = 0; i < 32; i += 8) {
    simd_float8 iv;
    std::memcpy(&iv, inv_freqs.data() + i, 32);
    simd_float8 th = pos * iv;
    simd_float8 cc = mlx_sincos_f32_8<false>(th);
    simd_float8 ss = mlx_sincos_f32_8<true>(th);
    float cf[8], sf[8];
    std::memcpy(cf, &cc, 32);
    std::memcpy(sf, &ss, 32);
    for (int j = 0; j < 8; ++j) {
      coss[i + j] = narrow_bf16(cf[j]);
      sins[i + j] = narrow_bf16(sf[j]);
    }
  }
}

static inline void rope_apply_head(const U* in, U* out, const U coss[32], const U sins[32]) {
  for (int d = 0; d < 32; ++d) {
    const U x1 = in[d], x2 = in[d + 32], c = coss[d], s = sins[d];
    out[d] = bf16_sub(bf16_mul(x1, c), bf16_mul(x2, s));
    out[d + 32] = bf16_add(bf16_mul(x1, s), bf16_mul(x2, c));
  }
}

// Exact 65536-entry LUT for BF16 silu(x) = bf16(x * sigmoid(x)) matching MLX compiled SwiGLU.
static const std::array<U, 65536>& silu_bf16_lut() {
  static const auto lut = []() {
    std::array<U, 65536> t{};
    for (uint32_t bits = 0; bits < 65536; ++bits) {
      U g = static_cast<U>(bits);
      float gf = widen_bf16(g);
      U abs_g = narrow_bf16(std::abs(gf));
      U exp_g = narrow_bf16(mlx_exp_f32_scalar(widen_bf16(abs_g)));
      float y = 1.0f / (1.0f + widen_bf16(exp_g));
      U sig = (gf < 0.0f) ? narrow_bf16(y) : narrow_bf16(1.0f - y);
      t[bits] = bf16_mul(g, sig);
    }
    return t;
  }();
  return lut;
}

static void softmax_bf16_precise(const U* in, U* out, int L) {
  float m = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < L; ++i) {
    float v = widen_bf16(in[i]);
    if (std::isnan(v)) {
      m = v;
    } else if (!std::isnan(m) && v > m) {
      m = v;
    }
  }
  float norm = 0.0f;
  for (int i = 0; i < L; ++i) {
    norm += mlx_exp_f32_scalar(widen_bf16(in[i]) - m);
  }
  const float inv = 1.0f / norm;
  for (int i = 0; i < L; ++i) {
    out[i] = narrow_bf16(mlx_exp_f32_scalar(widen_bf16(in[i]) - m) * inv);
  }
}

static BNNSNDArrayDescriptor bnns_desc(size_t rows, size_t cols, const void* ptr = nullptr) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = cols;
  d.size[1] = rows;
  d.stride[0] = 1;
  d.stride[1] = cols;
  d.data_type = BNNSDataTypeBFloat16;
  d.data = const_cast<void*>(ptr);
  d.data_scale = 1.0f;
  return d;
}

// Thread-local 1-slot BNNS filter cache for the rare SDPA QK^T midpoint-sensitive fallback.
struct SdpaQkBnnsCache {
  int cached_L = -1;
  BNNSFilter filter = nullptr;
  ~SdpaQkBnnsCache() {
    if (filter) BNNSFilterDestroy(filter);
  }
  BNNSFilter get(int L) {
    if (cached_L == L && filter) return filter;
    if (filter) {
      BNNSFilterDestroy(filter);
      filter = nullptr;
    }
    BNNSLayerParametersBroadcastMatMul p{};
    p.alpha = 1.0f;
    p.transA = false;
    p.transB = true;
    p.iA_desc = bnns_desc(1, kLmHeadDim);
    p.iB_desc = bnns_desc(static_cast<size_t>(L), kLmHeadDim);
    p.o_desc = bnns_desc(1, static_cast<size_t>(L));
    filter = BNNSFilterCreateLayerBroadcastMatMul(&p, nullptr);
    if (!filter) throw std::runtime_error("BNNS SDPA QKT fallback filter creation failed");
    cached_L = L;
    return filter;
  }
};

// Thread-local 1-slot BNNS filter cache for the rare SDPA SV midpoint-sensitive fallback.
struct SdpaSvBnnsCache {
  int cached_L = 0;
  BNNSFilter filter = nullptr;
  ~SdpaSvBnnsCache() {
    if (filter) BNNSFilterDestroy(filter);
  }
  BNNSFilter get(int L) {
    if (filter && cached_L == L) return filter;
    if (filter) {
      BNNSFilterDestroy(filter);
      filter = nullptr;
    }
    BNNSLayerParametersBroadcastMatMul p{};
    p.alpha = 1.0f;
    p.beta = 0.0f;
    p.transB = false;
    p.iA_desc = bnns_desc(1, static_cast<size_t>(L));
    p.iB_desc = bnns_desc(static_cast<size_t>(L), kLmHeadDim);
    p.o_desc = bnns_desc(1, kLmHeadDim);
    p.iA_desc.flags = p.iB_desc.flags = p.o_desc.flags = BNNSNDArrayFlagBackpropSet;
    BNNSFilterParameters opt{};
    opt.n_threads = 1;
    filter = BNNSFilterCreateLayerBroadcastMatMul(&p, &opt);
    if (!filter) throw std::runtime_error("BNNS SDPA SV fallback filter creation failed");
    cached_L = L;
    return filter;
  }
};

// Exact BF16 SDPA for one query head: B=1, T=1, D=64, scale=0.125.
static void sdpa_head_bf16(const U* q_head, const U* k_kv, const U* v_kv, int L, U* out_head) {
  U qs[kLmHeadDim];
  const U sc = narrow_bf16(0.125f);
  for (int d = 0; d < kLmHeadDim; ++d) qs[d] = bf16_mul(sc, q_head[d]);

  U scores_stack[1024];
  U probs_stack[1024];
  std::vector<U> scores_heap, probs_heap;
  U* scores = scores_stack;
  U* probs = probs_stack;
  if (L > 1024) {
    scores_heap.resize(static_cast<size_t>(L));
    probs_heap.resize(static_cast<size_t>(L));
    scores = scores_heap.data();
    probs = probs_heap.data();
  }

  // QK^T: [1, 64] @ [L, 64]^T using 8-lane NEON with exact midpoint guard + rare BNNS fallback
  // (BNNS uses a different reduction tree on tail columns of L, e.g. t=172 of L=174).
  bool need_qkt_bnns = false;
  for (int t = 0; t < L; ++t) {
    const U* kt = k_kv + static_cast<size_t>(t) * kLmHeadDim;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < kLmHeadDim; i += 8) {
      uint16x8_t qv = vld1q_u16(qs + i);
      uint16x8_t kv = vld1q_u16(kt + i);
      float32x4_t q0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(qv), 16));
      float32x4_t k0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kv), 16));
      float32x4_t q1 = vreinterpretq_f32_u32(vshll_high_n_u16(qv, 16));
      float32x4_t k1 = vreinterpretq_f32_u32(vshll_high_n_u16(kv, 16));
      a0 = vfmaq_f32(a0, q0, k0);
      a1 = vfmaq_f32(a1, q1, k1);
      b0 = vfmaq_f32(b0, vabsq_f32(q0), vabsq_f32(k0));
      b1 = vfmaq_f32(b1, vabsq_f32(q1), vabsq_f32(k1));
    }
    const float sum = vaddvq_f32(vaddq_f32(a0, a1));
    scores[t] = narrow_bf16(sum);
    const uint32_t u = std::bit_cast<uint32_t>(sum);
    const float mid = std::bit_cast<float>((u & 0xffff0000u) | 0x8000u);
    const float abs_sum = vaddvq_f32(vaddq_f32(b0, b1));
    const float tol = std::max(1.0e-12f, 5.0e-6f * abs_sum);
    if (__builtin_expect(std::abs(sum - mid) <= tol, 0)) need_qkt_bnns = true;
  }
  if (__builtin_expect(need_qkt_bnns, 0)) {
    thread_local SdpaQkBnnsCache qk_cache;
    BNNSFilter f = qk_cache.get(L);
    if (BNNSFilterApplyTwoInput(f, qs, k_kv, scores) != 0) {
      throw std::runtime_error("BNNS SDPA QKT fallback apply failed");
    }
  }

  softmax_bf16_precise(scores, probs, L);

  // SV: [1, L] @ [L, 64] with exact condition-number midpoint guard + rare BNNS fallback.
  float32x4_t acc[16], abs_acc[16];
  for (int j = 0; j < 16; ++j) {
    acc[j] = vdupq_n_f32(0.0f);
    abs_acc[j] = vdupq_n_f32(0.0f);
  }
  for (int t = 0; t < L; ++t) {
    const float pt = widen_bf16(probs[t]);
    const float32x4_t vp = vdupq_n_f32(pt);
    const float32x4_t vap = vdupq_n_f32(std::abs(pt));
    const U* vt = v_kv + static_cast<size_t>(t) * kLmHeadDim;
    for (int j = 0; j < 16; j += 2) {
      uint16x8_t raw = vld1q_u16(vt + j * 4);
      float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
      float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
      acc[j] = vfmaq_f32(acc[j], vp, f0);
      acc[j + 1] = vfmaq_f32(acc[j + 1], vp, f1);
      abs_acc[j] = vfmaq_f32(abs_acc[j], vap, vabsq_f32(f0));
      abs_acc[j + 1] = vfmaq_f32(abs_acc[j + 1], vap, vabsq_f32(f1));
    }
  }
  const float32x4_t vscale = vdupq_n_f32(4.0e-7f * static_cast<float>(L) + 1.0e-6f);
  const float32x4_t vmin_tol = vdupq_n_f32(1.0e-12f);
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  const uint32x4_t vmask_hi = vdupq_n_u32(0xffff0000u);
  const uint32x4_t v8000 = vdupq_n_u32(0x8000u);
  bool need_bnns = false;
  for (int j = 0; j < 16; ++j) {
    uint32x4_t u = vreinterpretq_u32_f32(acc[j]);
    uint32x4_t r = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
    vst1_u16(out_head + j * 4, vshrn_n_u32(r, 16));
    float32x4_t tol = vmaxq_f32(vmin_tol, vmulq_f32(vscale, abs_acc[j]));
    float32x4_t mid = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(u, vmask_hi), v8000));
    if (vmaxvq_u32(vcleq_f32(vabdq_f32(acc[j], mid), tol))) need_bnns = true;
  }
  if (__builtin_expect(need_bnns, 0)) {
    thread_local SdpaSvBnnsCache sv_cache;
    BNNSFilter f = sv_cache.get(L);
    if (BNNSFilterApplyTwoInput(f, probs, v_kv, out_head) != 0) {
      throw std::runtime_error("BNNS SDPA SV fallback apply failed");
    }
  }
}

// Exact short-K (K=896, unbiased, transB=true) FP32 sum reading directly from a packed
// NEON-16 (StepStride=64) or paired 32-row gate+up (StepStride=128) tile.
template <int StepStride>
__attribute__((noinline)) static float exact_896_f32_from_packed(const U* x, const U* tile,
                                                                 int local_r) {
  float32x4_t acc[8];
  for (auto& a : acc) a = vdupq_n_f32(0.0f);
  const U* p = tile + local_r * 4;
  for (int q = 0; q < kH; q += 32) {
    for (int j = 0; j < 8; ++j) {
      float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + q + 4 * j), 16));
      float32x4_t b = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
      acc[j] = vfmaq_f32(acc[j], a, b);
      p += StepStride;
    }
  }
  float z = 0.0f;
  for (int j = 0; j < 4; ++j) {
    float s[4];
    vst1q_f32(s, vaddq_f32(acc[j], acc[j + 4]));
    for (float t : s) z += t;
  }
  return z;
}

template <int StepStride>
static inline U exact_896_from_packed(const U* x, const U* tile, int local_r) {
  return narrow_bf16(exact_896_f32_from_packed<StepStride>(x, tile, local_r));
}

// Exact long-K (K=4864, unbiased) reading directly from a packed NEON-16 tile (StepStride=64).
template <int V>
__attribute__((noinline)) static U exact_4864_vec_from_packed(const U* x, const U* tile,
                                                              int local_r) {
  float32x4_t acc[V];
  for (auto& a : acc) a = vdupq_n_f32(0.0f);
  const U* p = tile + local_r * 4;
  for (int q = 0; q < kInter; q += 4 * V) {
    for (int j = 0; j < V; ++j) {
      float32x4_t a = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(x + q + 4 * j), 16));
      float32x4_t b = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16));
      acc[j] = vfmaq_f32(acc[j], a, b);
      p += 64;
    }
  }
  for (int step = V / 2; step > 0; step /= 2) {
    for (int j = 0; j < step; ++j) acc[j] = vaddq_f32(acc[j], acc[j + step]);
  }
  return narrow_bf16(vaddvq_f32(acc[0]));
}

__attribute__((noinline)) static U exact_4864_from_packed(const U* x, const U* tile, int local_r,
                                                          int col) {
  const int lane = col % 13;
  if (lane < 8) return exact_4864_vec_from_packed<2>(x, tile, local_r);
  if (lane < 12) return exact_4864_vec_from_packed<4>(x, tile, local_r);
  return exact_4864_vec_from_packed<16>(x, tile, local_r);
}

// Unpack one row `col` from a packed NEON-16 tile [N/16, K/4, 16, 4] into contiguous [K].
static void unpack_row_16(const U* packed, int col, int k, U* dst) {
  const int tile_idx = col >> 4;
  const int local_r = col & 15;
  const U* p = packed + static_cast<size_t>(tile_idx) * static_cast<size_t>(k) * 16 + local_r * 4;
  for (int ki = 0; ki < k; ki += 4, p += 64) {
    std::memcpy(dst + ki, p, 8);
  }
}

struct SpinBarrier {
  size_t total = 1;
  alignas(64) std::atomic<size_t> arrived{0};
  alignas(64) std::atomic<uint32_t> gen{0};
  alignas(64) std::atomic<uint32_t> sleepers{0};

  void wait() {
    if (total <= 1) return;
    const uint32_t g = gen.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      arrived.store(0, std::memory_order_relaxed);
      gen.fetch_add(1, std::memory_order_seq_cst);
      if (__builtin_expect(sleepers.load(std::memory_order_seq_cst) != 0, 0)) {
        gen.notify_all();
      }
    } else {
      for (int spin = 0; spin < 256; ++spin) {
        if (gen.load(std::memory_order_acquire) != g) return;
        __builtin_arm_yield();
      }
      for (int y = 0; y < 8; ++y) {
        if (gen.load(std::memory_order_acquire) != g) return;
        std::this_thread::yield();
      }
      sleepers.fetch_add(1, std::memory_order_seq_cst);
      while (gen.load(std::memory_order_seq_cst) == g) {
        gen.wait(g, std::memory_order_acquire);
      }
      sleepers.fetch_sub(1, std::memory_order_release);
    }
  }
};

// Packed weight layout for one Lm layer:
// - qkv:  [1152/16, 896/4, 16, 4]
// - o:    [896/16,  896/4, 16, 4]
// - gu:   [4864/16, 896/4, 32, 4] (16 gate rows + 16 up rows interleaved per K/4 block)
// - down: [896/16, 4864/4, 16, 4]
struct PackedLayer {
  U* qkv_p = nullptr;
  U* o_p = nullptr;
  U* gu_p = nullptr;
  U* down_p = nullptr;

  qdot::Q8Matrix qkv_q8;
  qdot::Q8Matrix o_q8;
  qdot::Q8Matrix gu_q8;   // [2*kInter, kH] packed in 8-row tiles: 4 gate rows + 4 up rows
  qdot::Q8Matrix down_q8;
  qdot::Q4Matrix gu_q4;   // Optional Q4_0 FFN (FORNACE_VOICE_LM_FFN_Q4=1)
  qdot::Q4Matrix down_q4;
  sme_bf16::SmeInt8Matrix qkv_sme;
  sme_bf16::SmeInt8Matrix o_sme;
  sme_bf16::SmeInt8Matrix gu_sme;
  sme_bf16::SmeBf16Matrix down_sme;
  sme_bf16::SmeInt8Matrix down_sme_i8;
  alignas(64) float input_ln_f32[kH]{};
  alignas(64) float post_ln_f32[kH]{};
  alignas(64) float qkv_b_f32[kQkvOut]{};

  alignas(64) U input_ln[kH]{};
  alignas(64) U post_ln[kH]{};
  alignas(64) U qkv_b[kQkvOut]{};
  alignas(64) float qkv_wn[kQkvOut]{};
  alignas(64) float o_wn[kH]{};
  alignas(64) float gate_wn[kInter]{};
  alignas(64) float up_wn[kInter]{};
  alignas(64) float down_wn[kH]{};

  ~PackedLayer() {
    std::free(qkv_p);
    std::free(o_p);
    std::free(gu_p);
    std::free(down_p);
  }
  PackedLayer() = default;
  PackedLayer(const PackedLayer&) = delete;
  PackedLayer& operator=(const PackedLayer&) = delete;
};

static bool use_cpu_q8() {
  static const bool enabled = []() {
    const char* env = std::getenv("FORNACE_VOICE_CPU_Q8");
    if (!env || !*env) return true;
    return std::atoi(env) != 0;
  }();
  return enabled;
}

// 0 = 100% Q8_0, 1 = all 24 layers Q4_0 FFN, 2 = hybrid (L0,L1,L22,L23 in Q8_0; L2..L21 in Q4_0)
static int lm_ffn_q4_mode() {
  static const int mode = []() {
    const char* env = std::getenv("FORNACE_VOICE_LM_FFN_Q4");
    if (!env || !*env) return 0;
    return std::atoi(env);
  }();
  return mode;
}

static void pack_q4_matrix_parallel(const mx::array& w_kn, int k, int n, qdot::Q4Matrix& dst,
                                    bool interleave_gate_up = false) {
  const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
  const int64_t sk = w_kn.strides(0);
  const int64_t sn = w_kn.strides(1);
  dst.N = n;
  dst.K = k;
  dst.ng = k / qdot::kGroup;
  const int n4 = n / 4;
  dst.data.alloc(static_cast<size_t>(n4) * static_cast<size_t>(dst.ng) * qdot::Q4Matrix::kGroupBytes);

  struct Job {
    const U* base;
    uint8_t* out;
    int n4, ng, k;
    int64_t sk, sn;
    bool interleave_gu;
    size_t active;
  };
  const size_t active = VendorTeam::get().size();
  Job job{base, dst.data.ptr, n4, dst.ng, k, sk, sn, interleave_gate_up, active};
  VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
    const auto& j = *static_cast<const Job*>(ptr);
    const int b0 = static_cast<int>(static_cast<size_t>(j.n4) * tid / j.active);
    const int b1 = static_cast<int>(static_cast<size_t>(j.n4) * (tid + 1) / j.active);
    for (int b = b0; b < b1; ++b) {
      int src_row_base = b * 4;
      if (j.interleave_gu) {
        const int pair = b >> 1;
        src_row_base = (b & 1) ? (kInter + pair * 4) : (pair * 4);
      }
      uint8_t* block_dst = j.out + static_cast<size_t>(b) * static_cast<size_t>(j.ng) *
                                       qdot::Q4Matrix::kGroupBytes;
      for (int g = 0; g < j.ng; ++g) {
        uint8_t* gd = block_dst + static_cast<size_t>(g) * qdot::Q4Matrix::kGroupBytes;
        auto* sc_dst = reinterpret_cast<__fp16*>(gd);
        uint8_t* q_dst = gd + 8;
        for (int r = 0; r < 4; ++r) {
          const int row = src_row_base + r;
          float vals[32];
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float v = qdot::bf16_to_f32(
                j.base[static_cast<int64_t>(g * 32 + i) * j.sk + static_cast<int64_t>(row) * j.sn]);
            vals[i] = v;
            amax = std::max(amax, std::abs(v));
          }
          const float sc = amax > 0.0f ? (amax * (1.0f / 7.0f)) : 0.0f;
          const float inv = amax > 0.0f ? (7.0f / amax) : 0.0f;
          sc_dst[r] = static_cast<__fp16>(sc);
          for (int i = 0; i < 16; ++i) {
            int q0 = std::clamp(static_cast<int>(std::lrintf(vals[i] * inv)), -7, 7) + 8;
            int q1 = std::clamp(static_cast<int>(std::lrintf(vals[i + 16] * inv)), -7, 7) + 8;
            q_dst[(i >> 2) * 16 + r * 4 + (i & 3)] =
                static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
          }
        }
      }
    }
  });
}

static void pack_q8_matrix_parallel(const mx::array& w_kn, int k, int n, qdot::Q8Matrix& dst,
                                    bool interleave_gate_up = false) {
  const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
  const int64_t sk = w_kn.strides(0);
  const int64_t sn = w_kn.strides(1);
  dst.N = n;
  dst.K = k;
  dst.ng = k / qdot::kGroup;
  const int n4 = n / 4;
  dst.data.alloc(static_cast<size_t>(n4) * static_cast<size_t>(dst.ng) * qdot::Q8Matrix::kGroupBytes);

  struct Job {
    const U* base;
    uint8_t* out;
    int n4, ng, k;
    int64_t sk, sn;
    bool interleave_gu;
    size_t active;
  };
  const size_t active = VendorTeam::get().size();
  Job job{base, dst.data.ptr, n4, dst.ng, k, sk, sn, interleave_gate_up, active};
  VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
    const auto& j = *static_cast<const Job*>(ptr);
    const int b0 = static_cast<int>(static_cast<size_t>(j.n4) * tid / j.active);
    const int b1 = static_cast<int>(static_cast<size_t>(j.n4) * (tid + 1) / j.active);
    const size_t tile_bytes = static_cast<size_t>(j.ng) * qdot::Q8Matrix::kGroupBytes;
    for (int b = b0; b < b1; ++b) {
      uint8_t* p = j.out + static_cast<size_t>(b) * tile_bytes;
      int src_row_base = b * 4;
      if (j.interleave_gu) {
        const int pair = b >> 1;
        src_row_base = (b & 1) ? (kInter + pair * 4) : (pair * 4);
      }
      for (int g = 0; g < j.ng; ++g) {
        auto* sc_out = reinterpret_cast<__fp16*>(p);
        auto* q_out = reinterpret_cast<int8_t*>(p + 8);
        for (int r = 0; r < 4; ++r) {
          const int row = src_row_base + r;
          float vals[32];
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            const float v = widen_bf16(
                j.base[static_cast<int64_t>(g * 32 + i) * j.sk + static_cast<int64_t>(row) * j.sn]);
            vals[i] = v;
            amax = std::max(amax, std::abs(v));
          }
          const __fp16 sc_h = static_cast<__fp16>(amax > 0.0f ? (amax / 127.0f) : 0.0f);
          const float sc = static_cast<float>(sc_h);
          const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
          sc_out[r] = sc_h;
          for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lrintf(vals[i] * inv));
            q_out[(i >> 2) * 16 + r * 4 + (i & 3)] = static_cast<int8_t>(std::clamp(q, -127, 127));
          }
        }
        p += qdot::Q8Matrix::kGroupBytes;
      }
    }
  });
}

// Read element (row=c, col=k_idx) from an MLX weight array of logical shape [K, N]
// (either col-contiguous [N, K] or row-contiguous [K, N] or general strided).
static inline U read_w_kn(const U* base, int k_idx, int c, int64_t sk, int64_t sn) {
  return base[static_cast<int64_t>(k_idx) * sk + static_cast<int64_t>(c) * sn];
}

static void pack_matrix_16(const mx::array& w_kn, int k, int n, U* dst, float* wn) {
  const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
  const int64_t sk = w_kn.strides(0);
  const int64_t sn = w_kn.strides(1);
  const bool is_nk_contig = (sk == 1 && sn == k);
  const int n_tiles = n / 16;

  struct Job {
    const U* base;
    U* dst;
    float* wn;
    int k, n_tiles;
    int64_t sk, sn;
    bool is_nk_contig;
    size_t active;
  };
  const size_t active = VendorTeam::get().size();
  Job job{base, dst, wn, k, n_tiles, sk, sn, is_nk_contig, active};
  VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
    const auto& j = *static_cast<const Job*>(ptr);
    const int t0 = static_cast<int>(static_cast<size_t>(j.n_tiles) * tid / j.active);
    const int t1 = static_cast<int>(static_cast<size_t>(j.n_tiles) * (tid + 1) / j.active);
    for (int t = t0; t < t1; ++t) {
      U* out = j.dst + static_cast<size_t>(t) * static_cast<size_t>(j.k) * 16;
      const int c0 = t * 16;
      if (j.is_nk_contig) {
        for (int r = 0; r < 16; ++r) {
          j.wn[c0 + r] = l2_norm_bf16(j.base + static_cast<size_t>(c0 + r) * j.k, j.k);
        }
        for (int ki = 0; ki < j.k; ki += 4) {
          for (int r = 0; r < 16; ++r) {
            std::memcpy(out + r * 4, j.base + static_cast<size_t>(c0 + r) * j.k + ki, 8);
          }
          out += 64;
        }
      } else {
        float sq[16]{};
        for (int ki = 0; ki < j.k; ki += 4) {
          for (int r = 0; r < 16; ++r) {
            for (int d = 0; d < 4; ++d) {
              U v = read_w_kn(j.base, ki + d, c0 + r, j.sk, j.sn);
              out[r * 4 + d] = v;
              float fv = widen_bf16(v);
              sq[r] = std::fma(fv, fv, sq[r]);
            }
          }
          out += 64;
        }
        for (int r = 0; r < 16; ++r) j.wn[c0 + r] = std::sqrt(sq[r]);
      }
    }
  });
}

static void pack_gate_up_32(const mx::array& w_kn, U* dst, float* gate_wn, float* up_wn) {
  const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
  const int64_t sk = w_kn.strides(0);
  const int64_t sn = w_kn.strides(1);
  const bool is_nk_contig = (sk == 1 && sn == kH);
  constexpr int n_tiles = kInter / 16;  // 304

  struct Job {
    const U* base;
    U* dst;
    float* gate_wn;
    float* up_wn;
    int64_t sk, sn;
    bool is_nk_contig;
    size_t active;
  };
  const size_t active = VendorTeam::get().size();
  Job job{base, dst, gate_wn, up_wn, sk, sn, is_nk_contig, active};
  VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
    const auto& j = *static_cast<const Job*>(ptr);
    const int t0 = static_cast<int>(static_cast<size_t>(n_tiles) * tid / j.active);
    const int t1 = static_cast<int>(static_cast<size_t>(n_tiles) * (tid + 1) / j.active);
    for (int t = t0; t < t1; ++t) {
      U* out = j.dst + static_cast<size_t>(t) * static_cast<size_t>(kH) * 32;
      const int g0 = t * 16;
      const int u0 = kInter + t * 16;
      if (j.is_nk_contig) {
        for (int r = 0; r < 16; ++r) {
          j.gate_wn[g0 + r] = l2_norm_bf16(j.base + static_cast<size_t>(g0 + r) * kH, kH);
          j.up_wn[g0 + r] = l2_norm_bf16(j.base + static_cast<size_t>(u0 + r) * kH, kH);
        }
        for (int ki = 0; ki < kH; ki += 4) {
          for (int r = 0; r < 16; ++r) {
            std::memcpy(out + r * 4, j.base + static_cast<size_t>(g0 + r) * kH + ki, 8);
          }
          for (int r = 0; r < 16; ++r) {
            std::memcpy(out + (16 + r) * 4, j.base + static_cast<size_t>(u0 + r) * kH + ki, 8);
          }
          out += 128;
        }
      } else {
        float gsq[16]{}, usq[16]{};
        for (int ki = 0; ki < kH; ki += 4) {
          for (int r = 0; r < 16; ++r) {
            for (int d = 0; d < 4; ++d) {
              U vg = read_w_kn(j.base, ki + d, g0 + r, j.sk, j.sn);
              out[r * 4 + d] = vg;
              float fg = widen_bf16(vg);
              gsq[r] = std::fma(fg, fg, gsq[r]);
            }
          }
          for (int r = 0; r < 16; ++r) {
            for (int d = 0; d < 4; ++d) {
              U vu = read_w_kn(j.base, ki + d, u0 + r, j.sk, j.sn);
              out[(16 + r) * 4 + d] = vu;
              float fu = widen_bf16(vu);
              usq[r] = std::fma(fu, fu, usq[r]);
            }
          }
          out += 128;
        }
        for (int r = 0; r < 16; ++r) {
          j.gate_wn[g0 + r] = std::sqrt(gsq[r]);
          j.up_wn[g0 + r] = std::sqrt(usq[r]);
        }
      }
    }
  });
}

static void copy_1d_bf16(const mx::array& arr, U* dst, int n) {
  const U* src = reinterpret_cast<const U*>(arr.data<mx::bfloat16_t>());
  const int64_t stride = arr.strides().empty() ? 1 : arr.strides().back();
  if (stride == 1) {
    std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(U));
  } else {
    for (int i = 0; i < n; ++i) dst[i] = src[static_cast<int64_t>(i) * stride];
  }
}

// Copy [1, 2, offset, 64] from potentially strided MLX array into contiguous [1, 2, new_cap, 64]
// and zero-fill [offset+1 .. new_cap-1] for both KV heads.
static void copy_kv_slice_bf16(const mx::array& src, U* dst, int offset, int new_cap) {
  const size_t head_stride_dst = static_cast<size_t>(new_cap) * kLmHeadDim;
  if (offset > 0) {
    const U* sp = reinterpret_cast<const U*>(src.data<mx::bfloat16_t>());
    const int64_t sh = src.strides(1);
    const int64_t st = src.strides(2);
    const int64_t sd = src.strides(3);
    for (int h = 0; h < kLmKvHeads; ++h) {
      U* dh = dst + static_cast<size_t>(h) * head_stride_dst;
      if (sd == 1 && st == kLmHeadDim) {
        std::memcpy(dh, sp + static_cast<int64_t>(h) * sh,
                    static_cast<size_t>(offset) * kLmHeadDim * sizeof(U));
      } else {
        for (int t = 0; t < offset; ++t) {
          const U* row = sp + static_cast<int64_t>(h) * sh + static_cast<int64_t>(t) * st;
          U* out_row = dh + static_cast<size_t>(t) * kLmHeadDim;
          if (sd == 1) {
            std::memcpy(out_row, row, kLmHeadDim * sizeof(U));
          } else {
            for (int d = 0; d < kLmHeadDim; ++d) out_row[d] = row[static_cast<int64_t>(d) * sd];
          }
        }
      }
    }
  }
  const int tail = new_cap - (offset + 1);
  if (tail > 0) {
    for (int h = 0; h < kLmKvHeads; ++h) {
      std::memset(dst + static_cast<size_t>(h) * head_stride_dst +
                      static_cast<size_t>(offset + 1) * kLmHeadDim,
                  0, static_cast<size_t>(tail) * kLmHeadDim * sizeof(U));
    }
  }
}

}  // namespace

struct LmNativeStepCache {
  std::once_flag init_once;
  bool supported = false;
  bool q8_mode = false;
  std::array<PackedLayer, kLmLayers> layers;
  alignas(64) U final_norm_w[kH]{};
  alignas(64) float final_norm_f32[kH]{};
  BNNSFilter f64_bias = nullptr;
  std::vector<U> repair_bank64;
  std::array<U, kRepairCols> repair_corr64{};

  ~LmNativeStepCache() {
    if (f64_bias) BNNSFilterDestroy(f64_bias);
  }

  void ensure_ready(const std::vector<LmNativeLayerInput>& src_layers, const mx::array& norm_w) {
    std::call_once(init_once, [&]() {
      // Touch silu LUT once during init.
      (void)silu_bf16_lut();
      q8_mode = use_cpu_q8();

      std::vector<mx::array> to_eval;
      to_eval.reserve(static_cast<size_t>(kLmLayers) * 7 + 1);
      for (int i = 0; i < kLmLayers; ++i) {
        to_eval.push_back(src_layers[i].input_ln_w);
        to_eval.push_back(src_layers[i].qkv_w);
        to_eval.push_back(src_layers[i].qkv_b);
        to_eval.push_back(src_layers[i].o_w);
        to_eval.push_back(src_layers[i].post_ln_w);
        to_eval.push_back(src_layers[i].gate_up_w);
        to_eval.push_back(src_layers[i].down_w);
      }
      to_eval.push_back(norm_w);
      mx::eval(to_eval);

      auto is_trans_contig = [](const mx::array& w) {
        return w.ndim() == 2 && w.dtype() == mx::bfloat16 && !w.flags().row_contiguous &&
               w.strides(0) == 1 && w.strides(1) == w.shape(0);
      };
      for (int i = 0; i < kLmLayers; ++i) {
        const auto& src = src_layers[i];
        if (!is_trans_contig(src.qkv_w) || !is_trans_contig(src.o_w) ||
            !is_trans_contig(src.gate_up_w) || !is_trans_contig(src.down_w)) {
          supported = false;
          return;
        }
      }
      supported = true;

      copy_1d_bf16(norm_w, final_norm_w, kH);
      for (int d = 0; d < kH; ++d) final_norm_f32[d] = widen_bf16(final_norm_w[d]);
      for (int i = 0; i < kLmLayers; ++i) {
        auto& dst = layers[i];
        const auto& src = src_layers[i];
        copy_1d_bf16(src.input_ln_w, dst.input_ln, kH);
        copy_1d_bf16(src.post_ln_w, dst.post_ln, kH);
        copy_1d_bf16(src.qkv_b, dst.qkv_b, kQkvOut);
        for (int d = 0; d < kH; ++d) {
          dst.input_ln_f32[d] = widen_bf16(dst.input_ln[d]);
          dst.post_ln_f32[d] = widen_bf16(dst.post_ln[d]);
        }
        for (int d = 0; d < kQkvOut; ++d) dst.qkv_b_f32[d] = widen_bf16(dst.qkv_b[d]);

        if (q8_mode) {
          pack_q8_matrix_parallel(src.qkv_w, kH, kQkvOut, dst.qkv_q8, false);
          pack_q8_matrix_parallel(src.o_w, kH, kH, dst.o_q8, false);
          const int q4m = lm_ffn_q4_mode();
          const bool layer_q4 = (q4m == 1) || (q4m == 2 && i >= 2 && i <= 21);
          if (layer_q4) {
            pack_q4_matrix_parallel(src.gate_up_w, kH, 2 * kInter, dst.gu_q4, true);
            pack_q4_matrix_parallel(src.down_w, kInter, kH, dst.down_q4, false);
          } else {
            pack_q8_matrix_parallel(src.gate_up_w, kH, 2 * kInter, dst.gu_q8, true);
            pack_q8_matrix_parallel(src.down_w, kInter, kH, dst.down_q8, false);
          }
          if (cpu_caps::has_sme2()) {
            dst.qkv_sme.pack_parallel(src.qkv_w, kH, kQkvOut);
            dst.o_sme.pack_parallel(src.o_w, kH, kH);
            dst.gu_sme.pack_parallel(src.gate_up_w, kH, 2 * kInter);
            dst.down_sme.pack_parallel(src.down_w, kInter, kH);
            dst.down_sme_i8.pack_parallel(src.down_w, kInter, kH);
          }
        } else {
          dst.qkv_p = static_cast<U*>(
              alloc_aligned_128(static_cast<size_t>(kQkvOut) * kH * sizeof(U)));
          dst.o_p = static_cast<U*>(
              alloc_aligned_128(static_cast<size_t>(kH) * kH * sizeof(U)));
          dst.gu_p = static_cast<U*>(
              alloc_aligned_128(static_cast<size_t>(2 * kInter) * kH * sizeof(U)));
          dst.down_p = static_cast<U*>(
              alloc_aligned_128(static_cast<size_t>(kH) * kInter * sizeof(U)));

          pack_matrix_16(src.qkv_w, kH, kQkvOut, dst.qkv_p, dst.qkv_wn);
          pack_matrix_16(src.o_w, kH, kH, dst.o_p, dst.o_wn);
          pack_gate_up_32(src.gate_up_w, dst.gu_p, dst.gate_wn, dst.up_wn);
          pack_matrix_16(src.down_w, kInter, kH, dst.down_p, dst.down_wn);
        }
      }

      if (!q8_mode) {
        BNNSLayerParametersBroadcastMatMul p{};
        p.alpha = 1.0f;
        p.beta = 1.0f;
        p.transB = true;
        p.iA_desc = bnns_desc(1, kH);
        p.iB_desc = bnns_desc(kRepairCols, kH);
        p.o_desc = bnns_desc(1, kRepairCols);
        p.iA_desc.flags = p.iB_desc.flags = p.o_desc.flags = BNNSNDArrayFlagBackpropSet;
        BNNSFilterParameters opt{};
        opt.n_threads = 1;
        f64_bias = BNNSFilterCreateLayerBroadcastMatMul(&p, &opt);
        if (!f64_bias) {
          throw std::runtime_error("BNNS 64-col bias repair filter creation failed");
        }
        repair_bank64.assign(static_cast<size_t>(kRepairCols) * kH, 0);
      }
    });
  }
};

std::shared_ptr<LmNativeStepCache> make_lm_native_step_cache() {
  return std::make_shared<LmNativeStepCache>();
}

namespace {

// Per-token worker state shared across VendorTeam::get() for all 24 layers.
struct StepJob {
  LmNativeStepCache* cache = nullptr;
  int offset = 0;
  size_t active = 1;

  // KV pointers & capacities (outputs[1..24] for K, outputs[25..48] for V)
  std::array<U*, kLmLayers> out_k{};
  std::array<U*, kLmLayers> out_v{};
  std::array<int, kLmLayers> cap_k{};
  std::array<int, kLmLayers> cap_v{};

  // Optional non-donated KV source copy descriptors (copied in parallel before layer 0)
  struct KvCopyTask {
    const mx::array* src = nullptr;
    U* dst = nullptr;
    int new_cap = 0;
  };
  std::array<KvCopyTask, kLmLayers * 2> copy_tasks{};
  int num_copy_tasks = 0;

  alignas(64) U x[kH]{};
  alignas(64) U qkv_out[kQkvOut]{};
  alignas(64) U attn_out[kQDim]{};
  alignas(64) U mid[kInter]{};
  alignas(64) U coss[32]{};
  alignas(64) U sins[32]{};
  U* z_diff_out = nullptr;

  // Fast Q8_0 FP32 scratch + per-layer dynamic cursors (work-stealing across Super + Perf cores)
  alignas(64) float x_f32[kH]{};
  alignas(64) float qkv_f32[kQkvOut]{};
  alignas(64) float attn_f32[kQDim]{};
  alignas(64) float coss_f32[32]{};
  alignas(64) float sins_f32[32]{};
  alignas(64) int8_t mid_q[kInter]{};
  alignas(64) float mid_sc[kInter / qdot::kGroup]{};
  struct alignas(64) AlignedCursor {
    std::atomic<int> v{0};
  };
  std::array<AlignedCursor, kLmLayers * 5> cursors{};

  // Overflow-proof per-tile (16-col) QKV sensitive bitmask & per-thread partial mid L2 sums
  alignas(64) std::array<uint16_t, kQkvOut / 16> qkv_sens_mask{};
  struct alignas(64) TidScratch {
    bool any_qkv_sens = false;
    float mid_sq = 0.0f;
  };
  std::array<TidScratch, VendorTeam::width> tid_scratch{};

  SpinBarrier bar;
};

static void neon16_qkv(const U* x, const PackedLayer& L,
                       U* y, float c_xnorm,
                       uint16_t* sens_mask,
                       StepJob::TidScratch& scratch,
                       size_t tid, size_t active) {
  constexpr int kTiles = kQkvOut / 16;  // 72
  const int t0 = static_cast<int>(static_cast<size_t>(kTiles) * tid / active);
  const int t1 = static_cast<int>(static_cast<size_t>(kTiles) * (tid + 1) / active);
  const bool use_bf16 = cpu_caps::has_bf16();

  const float32x4_t vcx = vdupq_n_f32(c_xnorm);
  const float32x4_t vmin_tol = vdupq_n_f32(1.0e-12f);
  const float32x4_t vbias_m = vdupq_n_f32(kBiasF32Margin);
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  const uint32x4_t vmask_hi = vdupq_n_u32(0xffff0000u);
  const uint32x4_t v8000 = vdupq_n_u32(0x8000u);

  bool any_sens = false;

  for (int t = t0; t < t1; ++t) {
    const int col = t * 16;
    const U* tile = L.qkv_p + static_cast<size_t>(t) * static_cast<size_t>(kH) * 16;
    alignas(64) float out16[16];
    if (use_bf16) {
      bf16_neon::dot16_tile_bf16(x, tile, kH, out16);
    } else {
      bf16_neon::dot16_tile_f32_fallback(x, tile, kH, out16);
    }

    uint16_t tile_mask = 0;
    auto finish4 = [&](int off, float32x4_t z) {
      z = vaddq_f32(z, vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(L.qkv_b + col + off), 16)));
      uint32x4_t u = vreinterpretq_u32_f32(z);
      uint32x4_t r = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
      vst1_u16(y + col + off, vshrn_n_u32(r, 16));
      float32x4_t tol = vfmaq_f32(vmulq_f32(vcx, vld1q_f32(L.qkv_wn + col + off)),
                                  vbias_m, vabsq_f32(z));
      tol = vmaxq_f32(vmin_tol, tol);
      float32x4_t mid = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(u, vmask_hi), v8000));
      uint32x4_t mask = vcleq_f32(vabdq_f32(z, mid), tol);
      if (__builtin_expect(vmaxvq_u32(mask) != 0, 0)) {
        uint32_t lane[4];
        vst1q_u32(lane, mask);
        for (int s = 0; s < 4; ++s) {
          if (lane[s]) {
            const float dot = exact_896_f32_from_packed<64>(x, tile, off + s);
            const float bf = widen_bf16(L.qkv_b[col + off + s]);
            const float z2 = dot + bf;
            y[col + off + s] = narrow_bf16(z2);
            const uint32_t u2 = std::bit_cast<uint32_t>(z2);
            const float mid2 = std::bit_cast<float>((u2 & 0xffff0000u) | 0x8000u);
            const float tol2 = 4.0e-6f * (std::abs(dot) + std::abs(bf)) +
                               (c_xnorm * (1.0f / 6.0f)) * L.qkv_wn[col + off + s] + 1.0e-12f;
            if (std::abs(z2 - mid2) <= tol2) {
              tile_mask |= static_cast<uint16_t>(1u << (off + s));
            }
          }
        }
      }
    };
    finish4(0, vld1q_f32(out16 + 0));
    finish4(4, vld1q_f32(out16 + 4));
    finish4(8, vld1q_f32(out16 + 8));
    finish4(12, vld1q_f32(out16 + 12));
    sens_mask[t] = tile_mask;
    if (tile_mask != 0) any_sens = true;
  }
  scratch.any_qkv_sens = any_sens;
}

static void neon16_out_add_res(const U* attn, const PackedLayer& L,
                               U* x_inout, float c_xnorm,
                               size_t tid, size_t active) {
  constexpr int kTiles = kH / 16;  // 56
  const int t0 = static_cast<int>(static_cast<size_t>(kTiles) * tid / active);
  const int t1 = static_cast<int>(static_cast<size_t>(kTiles) * (tid + 1) / active);
  const bool use_bf16 = cpu_caps::has_bf16();

  const float32x4_t vcx = vdupq_n_f32(c_xnorm);
  const float32x4_t vmin_tol = vdupq_n_f32(1.0e-12f);
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  const uint32x4_t vmask_hi = vdupq_n_u32(0xffff0000u);
  const uint32x4_t v8000 = vdupq_n_u32(0x8000u);

  for (int t = t0; t < t1; ++t) {
    const int col = t * 16;
    const U* tile = L.o_p + static_cast<size_t>(t) * static_cast<size_t>(kH) * 16;
    alignas(64) float out16[16];
    if (use_bf16) {
      bf16_neon::dot16_tile_bf16(attn, tile, kH, out16);
    } else {
      bf16_neon::dot16_tile_f32_fallback(attn, tile, kH, out16);
    }

    auto finish4 = [&](int off, float32x4_t z) {
      uint32x4_t u = vreinterpretq_u32_f32(z);
      uint32x4_t r = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
      U proj[4];
      vst1_u16(proj, vshrn_n_u32(r, 16));
      float32x4_t tol = vmaxq_f32(vmin_tol, vmulq_f32(vcx, vld1q_f32(L.o_wn + col + off)));
      float32x4_t mid = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(u, vmask_hi), v8000));
      uint32x4_t mask = vcleq_f32(vabdq_f32(z, mid), tol);
      if (__builtin_expect(vmaxvq_u32(mask) != 0, 0)) {
        uint32_t lane[4];
        vst1q_u32(lane, mask);
        for (int s = 0; s < 4; ++s) {
          if (lane[s]) proj[s] = exact_896_from_packed<64>(attn, tile, off + s);
        }
      }
      for (int s = 0; s < 4; ++s) {
        x_inout[col + off + s] = bf16_add(x_inout[col + off + s], proj[s]);
      }
    };
    finish4(0, vld1q_f32(out16 + 0));
    finish4(4, vld1q_f32(out16 + 4));
    finish4(8, vld1q_f32(out16 + 8));
    finish4(12, vld1q_f32(out16 + 12));
  }
}

// Fused gate_up [896 -> 2*4864] + SwiGLU [4864] + partial L2 norm^2 of mid.
static void neon32_gate_up_swiglu(const U* h, const PackedLayer& L,
                                  U* mid_out, float c_xnorm,
                                  float& out_mid_sq,
                                  size_t tid, size_t active) {
  constexpr int kTiles = kInter / 16;  // 304 paired tiles (16 gate + 16 up each)
  const int t0 = static_cast<int>(static_cast<size_t>(kTiles) * tid / active);
  const int t1 = static_cast<int>(static_cast<size_t>(kTiles) * (tid + 1) / active);
  const bool use_bf16 = cpu_caps::has_bf16();
  const auto& lut = silu_bf16_lut();

  const float32x4_t vcx = vdupq_n_f32(c_xnorm);
  const float32x4_t vmin_tol = vdupq_n_f32(1.0e-12f);
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  const uint32x4_t vmask_hi = vdupq_n_u32(0xffff0000u);
  const uint32x4_t v8000 = vdupq_n_u32(0x8000u);

  float32x4_t sq_acc = vdupq_n_f32(0.0f);

  for (int t = t0; t < t1; ++t) {
    const int col = t * 16;
    const U* tile = L.gu_p + static_cast<size_t>(t) * static_cast<size_t>(kH) * 32;
    alignas(64) float out32[32];
    if (use_bf16) {
      bf16_neon::dot32_tile_bf16(h, tile, kH, out32);
    } else {
      bf16_neon::dot32_tile_f32_fallback(h, tile, kH, out32);
    }

    auto finish4 = [&](int off, float32x4_t zg, float32x4_t zu) {
      uint32x4_t ug = vreinterpretq_u32_f32(zg);
      uint32x4_t uu = vreinterpretq_u32_f32(zu);
      uint32x4_t rg = vaddq_u32(ug, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(ug, 16), v1)));
      uint32x4_t ru = vaddq_u32(uu, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(uu, 16), v1)));
      U gv[4], uv[4];
      vst1_u16(gv, vshrn_n_u32(rg, 16));
      vst1_u16(uv, vshrn_n_u32(ru, 16));

      float32x4_t tolg = vmaxq_f32(vmin_tol, vmulq_f32(vcx, vld1q_f32(L.gate_wn + col + off)));
      float32x4_t midg = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(ug, vmask_hi), v8000));
      uint32x4_t maskg = vcleq_f32(vabdq_f32(zg, midg), tolg);
      if (__builtin_expect(vmaxvq_u32(maskg) != 0, 0)) {
        uint32_t lane[4];
        vst1q_u32(lane, maskg);
        for (int s = 0; s < 4; ++s) {
          if (lane[s]) gv[s] = exact_896_from_packed<128>(h, tile, off + s);
        }
      }

      float32x4_t tolu = vmaxq_f32(vmin_tol, vmulq_f32(vcx, vld1q_f32(L.up_wn + col + off)));
      float32x4_t midu = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(uu, vmask_hi), v8000));
      uint32x4_t masku = vcleq_f32(vabdq_f32(zu, midu), tolu);
      if (__builtin_expect(vmaxvq_u32(masku) != 0, 0)) {
        uint32_t lane[4];
        vst1q_u32(lane, masku);
        for (int s = 0; s < 4; ++s) {
          if (lane[s]) uv[s] = exact_896_from_packed<128>(h, tile, 16 + off + s);
        }
      }

      U mv[4];
      for (int s = 0; s < 4; ++s) {
        mv[s] = bf16_mul(lut[gv[s]], uv[s]);
        mid_out[col + off + s] = mv[s];
      }
      float32x4_t mf = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(mv), 16));
      sq_acc = vfmaq_f32(sq_acc, mf, mf);
    };

    finish4(0, vld1q_f32(out32 + 0), vld1q_f32(out32 + 16));
    finish4(4, vld1q_f32(out32 + 4), vld1q_f32(out32 + 20));
    finish4(8, vld1q_f32(out32 + 8), vld1q_f32(out32 + 24));
    finish4(12, vld1q_f32(out32 + 12), vld1q_f32(out32 + 28));
  }
  out_mid_sq = vaddvq_f32(sq_acc);
}

static void neon16_down_add_res(const U* mid, const PackedLayer& L,
                                U* x_inout, float c_xnorm,
                                size_t tid, size_t active) {
  constexpr int kTiles = kH / 16;  // 56
  const int t0 = static_cast<int>(static_cast<size_t>(kTiles) * tid / active);
  const int t1 = static_cast<int>(static_cast<size_t>(kTiles) * (tid + 1) / active);
  const bool use_bf16 = cpu_caps::has_bf16();

  const float32x4_t vcx = vdupq_n_f32(c_xnorm);
  const float32x4_t vmin_tol = vdupq_n_f32(1.0e-12f);
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  const uint32x4_t vmask_hi = vdupq_n_u32(0xffff0000u);
  const uint32x4_t v8000 = vdupq_n_u32(0x8000u);

  for (int t = t0; t < t1; ++t) {
    const int col = t * 16;
    const U* tile = L.down_p + static_cast<size_t>(t) * static_cast<size_t>(kInter) * 16;
    alignas(64) float out16[16];
    if (use_bf16) {
      bf16_neon::dot16_tile_bf16(mid, tile, kInter, out16);
    } else {
      bf16_neon::dot16_tile_f32_fallback(mid, tile, kInter, out16);
    }

    auto finish4 = [&](int off, float32x4_t z) {
      uint32x4_t u = vreinterpretq_u32_f32(z);
      uint32x4_t r = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
      U proj[4];
      vst1_u16(proj, vshrn_n_u32(r, 16));
      float32x4_t tol = vmaxq_f32(vmin_tol, vmulq_f32(vcx, vld1q_f32(L.down_wn + col + off)));
      float32x4_t midv = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(u, vmask_hi), v8000));
      uint32x4_t mask = vcleq_f32(vabdq_f32(z, midv), tol);
      if (__builtin_expect(vmaxvq_u32(mask) != 0, 0)) {
        uint32_t lane[4];
        vst1q_u32(lane, mask);
        for (int s = 0; s < 4; ++s) {
          if (lane[s]) proj[s] = exact_4864_from_packed(mid, tile, off + s, col + off + s);
        }
      }
      for (int s = 0; s < 4; ++s) {
        x_inout[col + off + s] = bf16_add(x_inout[col + off + s], proj[s]);
      }
    };
    finish4(0, vld1q_f32(out16 + 0));
    finish4(4, vld1q_f32(out16 + 4));
    finish4(8, vld1q_f32(out16 + 8));
    finish4(12, vld1q_f32(out16 + 12));
  }
}

__attribute__((noinline)) static void repair_qkv_sensitive(StepJob& j, const U* h,
                                                           const PackedLayer& L,
                                                           const int* cols, int count) {
  auto* cache = j.cache;
  for (int off = 0; off < count; off += kRepairCols) {
    const int cnt = std::min(kRepairCols, count - off);
    for (int p = 0; p < cnt; ++p) {
      const int c = cols[off + p];
      unpack_row_16(L.qkv_p, c, kH, cache->repair_bank64.data() + static_cast<size_t>(p) * kH);
      cache->repair_corr64[p] = L.qkv_b[c];
    }
    if (BNNSFilterApplyTwoInput(cache->f64_bias, h, cache->repair_bank64.data(),
                                cache->repair_corr64.data()) != 0) {
      throw std::runtime_error("BNNS 64-col qkv bias repair apply failed");
    }
    for (int p = 0; p < cnt; ++p) {
      j.qkv_out[cols[off + p]] = cache->repair_corr64[p];
    }
  }
}

static void run_24_layers_worker(void* ptr, size_t tid) {
  auto& j = *static_cast<StepJob*>(ptr);
  const size_t active = j.active;

  // Step 0: finish any non-donated KV copies in parallel across workers before layer 0.
  if (j.num_copy_tasks > 0) {
    for (int i = static_cast<int>(tid); i < j.num_copy_tasks; i += static_cast<int>(active)) {
      const auto& task = j.copy_tasks[i];
      if (task.src) {
        copy_kv_slice_bf16(*task.src, task.dst, j.offset, task.new_cap);
      } else {
        std::memset(task.dst, 0,
                    static_cast<size_t>(kLmKvHeads) * static_cast<size_t>(task.new_cap) *
                        kLmHeadDim * sizeof(U));
      }
    }
    j.bar.wait();
  }

  alignas(64) U h_local[kH];
  const int seq_len = j.offset + 1;

  for (int l = 0; l < kLmLayers; ++l) {
    const PackedLayer& L = j.cache->layers[l];

    // 1. Thread-local input RMSNorm + L2 norm (1.8 KB in L1, saves a barrier!)
    const float xnorm_h = rms_norm_896_and_l2(j.x, L.input_ln, h_local);

    // 2. Parallel QKV projection [896 -> 1152 + bias]
    neon16_qkv(h_local, L, j.qkv_out, kTolScale896 * xnorm_h, j.qkv_sens_mask.data(),
               j.tid_scratch[tid], tid, active);
    j.bar.wait();

    // 3. Thread 0 repairs any rare sensitive QKV channel, applies RoPE(K), and writes K & V to cache.
    if (tid == 0) {
      bool any_sens = false;
      for (size_t t = 0; t < active; ++t) any_sens |= j.tid_scratch[t].any_qkv_sens;
      if (__builtin_expect(any_sens, 0)) {
        std::array<int, kQkvOut> sens_merged;
        int total_sens = 0;
        for (int tile = 0; tile < kQkvOut / 16; ++tile) {
          uint16_t m = j.qkv_sens_mask[tile];
          while (m != 0) {
            int bit = __builtin_ctz(m);
            sens_merged[total_sens++] = tile * 16 + bit;
            m &= static_cast<uint16_t>(m - 1);
          }
        }
        if (total_sens > 0) {
          repair_qkv_sensitive(j, h_local, L, sens_merged.data(), total_sens);
        }
      }
      const U* k_raw = j.qkv_out + kQDim;
      const U* v_raw = j.qkv_out + kQDim + kKVDim;
      const size_t k_head_stride = static_cast<size_t>(j.cap_k[l]) * kLmHeadDim;
      const size_t v_head_stride = static_cast<size_t>(j.cap_v[l]) * kLmHeadDim;
      for (int kh = 0; kh < kLmKvHeads; ++kh) {
        U* k_dst = j.out_k[l] + static_cast<size_t>(kh) * k_head_stride +
                   static_cast<size_t>(j.offset) * kLmHeadDim;
        U* v_dst = j.out_v[l] + static_cast<size_t>(kh) * v_head_stride +
                   static_cast<size_t>(j.offset) * kLmHeadDim;
        rope_apply_head(k_raw + kh * kLmHeadDim, k_dst, j.coss, j.sins);
        std::memcpy(v_dst, v_raw + kh * kLmHeadDim, kLmHeadDim * sizeof(U));
      }
    }
    j.bar.wait();

    // 4. Parallel RoPE(Q) + SDPA across 14 query heads
    {
      const int h0 = static_cast<int>(static_cast<size_t>(kLmHeads) * tid / active);
      const int h1 = static_cast<int>(static_cast<size_t>(kLmHeads) * (tid + 1) / active);
      const size_t k_head_stride = static_cast<size_t>(j.cap_k[l]) * kLmHeadDim;
      const size_t v_head_stride = static_cast<size_t>(j.cap_v[l]) * kLmHeadDim;
      U q_rot[kLmHeadDim];
      for (int h = h0; h < h1; ++h) {
        rope_apply_head(j.qkv_out + h * kLmHeadDim, q_rot, j.coss, j.sins);
        const int kh = h / (kLmHeads / kLmKvHeads);
        const U* k_kv = j.out_k[l] + static_cast<size_t>(kh) * k_head_stride;
        const U* v_kv = j.out_v[l] + static_cast<size_t>(kh) * v_head_stride;
        sdpa_head_bf16(q_rot, k_kv, v_kv, seq_len, j.attn_out + h * kLmHeadDim);
      }
    }
    j.bar.wait();

    // 5. Parallel output projection [896 -> 896] + fused residual add into j.x
    const float xnorm_attn = l2_norm_bf16(j.attn_out, kQDim);
    neon16_out_add_res(j.attn_out, L, j.x, kTolScale896 * xnorm_attn, tid, active);
    j.bar.wait();

    // 6. Thread-local post-attention RMSNorm + fused gate_up + SwiGLU [896 -> 4864]
    const float xnorm_post = rms_norm_896_and_l2(j.x, L.post_ln, h_local);
    neon32_gate_up_swiglu(h_local, L, j.mid, kTolScale896 * xnorm_post,
                          j.tid_scratch[tid].mid_sq, tid, active);
    j.bar.wait();

    // 7. Parallel down projection [4864 -> 896] + fused residual add into j.x
    float total_mid_sq = 0.0f;
    for (size_t t = 0; t < active; ++t) total_mid_sq += j.tid_scratch[t].mid_sq;
    const float xnorm_mid = std::sqrt(total_mid_sq);
    neon16_down_add_res(j.mid, L, j.x, kTolScale4864 * xnorm_mid, tid, active);
    j.bar.wait();
  }

  // Final RMSNorm after layer 23
  if (tid == 0) {
    (void)rms_norm_896_and_l2(j.x, j.cache->final_norm_w, j.z_diff_out);
  }
}

static inline void rms_norm_f32_896(const float* x, const float* w, float* out) {
  float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
  for (int i = 0; i < kH; i += 8) {
    float32x4_t v0 = vld1q_f32(x + i);
    float32x4_t v1 = vld1q_f32(x + i + 4);
    a0 = vfmaq_f32(a0, v0, v0);
    a1 = vfmaq_f32(a1, v1, v1);
  }
  const float inv = 1.0f / std::sqrt(vaddvq_f32(vaddq_f32(a0, a1)) * (1.0f / float(kH)) + kRmsEps);
  const float32x4_t vinv = vdupq_n_f32(inv);
  for (int i = 0; i < kH; i += 8) {
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
  }
}

static inline void rope_f32_to_bf16(const float* src, U* dst, const float* coss, const float* sins) {
  for (int i = 0; i < 32; ++i) {
    const float x1 = src[i];
    const float x2 = src[i + 32];
    const float c = coss[i];
    const float s = sins[i];
    dst[i] = narrow_bf16(x1 * c - x2 * s);
    dst[i + 32] = narrow_bf16(x2 * c + x1 * s);
  }
}

static inline void rope_f32_to_f32(const float* src, float* dst, const float* coss,
                                   const float* sins) {
  for (int i = 0; i < 32; ++i) {
    const float x1 = src[i];
    const float x2 = src[i + 32];
    const float c = coss[i];
    const float s = sins[i];
    dst[i] = x1 * c - x2 * s;
    dst[i + 32] = x2 * c + x1 * s;
  }
}

static void sdpa_head_f32(const float* q_rot, const U* k_kv, const U* v_kv, int L,
                          float* out_head) {
  alignas(64) float qs[kLmHeadDim];
  const float32x4_t vs = vdupq_n_f32(0.125f);
  for (int i = 0; i < kLmHeadDim; i += 4) {
    vst1q_f32(qs + i, vmulq_f32(vld1q_f32(q_rot + i), vs));
  }
  float scores_stack[512];
  std::vector<float> scores_heap;
  float* scores = scores_stack;
  if (L > 512) {
    scores_heap.resize(static_cast<size_t>(L));
    scores = scores_heap.data();
  }
  float mxv = -std::numeric_limits<float>::infinity();
  for (int t = 0; t < L; ++t) {
    const U* kt = k_kv + static_cast<size_t>(t) * kLmHeadDim;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < kLmHeadDim; i += 8) {
      uint16x8_t kv = vld1q_u16(kt + i);
      a0 = vfmaq_f32(a0, vld1q_f32(qs + i),
                     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kv), 16)));
      a1 = vfmaq_f32(a1, vld1q_f32(qs + i + 4),
                     vreinterpretq_f32_u32(vshll_high_n_u16(kv, 16)));
    }
    const float sc = vaddvq_f32(vaddq_f32(a0, a1));
    scores[t] = sc;
    if (sc > mxv) mxv = sc;
  }
  float sum = 0.0f;
  int t = 0;
  for (; t + 8 <= L; t += 8) {
    ::simd::float8 sv;
    std::memcpy(&sv, scores + t, sizeof(sv));
    ::simd::float8 ev = ::simd::exp(sv - mxv);
    std::memcpy(scores + t, &ev, sizeof(ev));
    sum += ::simd::reduce_add(ev);
  }
  for (; t < L; ++t) {
    const float e = std::exp(scores[t] - mxv);
    scores[t] = e;
    sum += e;
  }
  const float inv = 1.0f / sum;
  float32x4_t acc[16];
  for (int j = 0; j < 16; ++j) acc[j] = vdupq_n_f32(0.0f);
  for (int ti = 0; ti < L; ++ti) {
    const float32x4_t vp = vdupq_n_f32(scores[ti] * inv);
    const U* vt = v_kv + static_cast<size_t>(ti) * kLmHeadDim;
    for (int j = 0; j < 16; j += 2) {
      uint16x8_t raw = vld1q_u16(vt + j * 4);
      acc[j] = vfmaq_f32(acc[j], vp, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
      acc[j + 1] = vfmaq_f32(acc[j + 1], vp, vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
    }
  }
  for (int j = 0; j < 16; ++j) vst1q_f32(out_head + j * 4, acc[j]);
}

static void run_24_layers_q8_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<StepJob*>(ctx);
  const size_t active = j.active;
  const int seq_len = j.offset + 1;

  if (j.num_copy_tasks > 0) {
    const int n = j.num_copy_tasks;
    for (int idx = static_cast<int>(tid); idx < n; idx += static_cast<int>(active)) {
      const auto& task = j.copy_tasks[idx];
      if (task.src) {
        copy_kv_slice_bf16(*task.src, task.dst, j.offset, task.new_cap);
      } else {
        std::memset(task.dst, 0,
                    static_cast<size_t>(kLmKvHeads) * static_cast<size_t>(task.new_cap) *
                        kLmHeadDim * sizeof(U));
      }
    }
    j.bar.wait();
  }

  alignas(64) float h_f32[kH];
  alignas(64) int8_t h_q[kH];
  alignas(64) float h_sc[kH / qdot::kGroup];

  for (int l = 0; l < kLmLayers; ++l) {
    const PackedLayer& L = j.cache->layers[l];
    auto& c_qkv = j.cursors[l * 5 + 0].v;
    auto& c_sdpa = j.cursors[l * 5 + 1].v;
    auto& c_o = j.cursors[l * 5 + 2].v;
    auto& c_gu = j.cursors[l * 5 + 3].v;
    auto& c_dn = j.cursors[l * 5 + 4].v;

    // 1. Thread-local input RMSNorm + Q8 quantize -> dynamic QKV [896 -> 1152]
    rms_norm_f32_896(j.x_f32, L.input_ln_f32, h_f32);
    qdot::quantize_row_f32(h_f32, kH, h_q, h_sc);
    for (int r0; (r0 = c_qkv.fetch_add(16, std::memory_order_relaxed)) < kQkvOut;) {
      const int r1 = std::min(kQkvOut, r0 + 16);
      L.qkv_q8.gemm_rows<1>(h_q, h_sc, j.qkv_f32, kQkvOut, r0, r1, L.qkv_b_f32);
    }
    j.bar.wait();

    // 2. Thread 0 writes RoPE(K) and V to BF16 KV cache
    if (tid == 0) {
      const float* k_raw = j.qkv_f32 + kQDim;
      const float* v_raw = j.qkv_f32 + kQDim + kKVDim;
      const size_t k_head_stride = static_cast<size_t>(j.cap_k[l]) * kLmHeadDim;
      const size_t v_head_stride = static_cast<size_t>(j.cap_v[l]) * kLmHeadDim;
      for (int kh = 0; kh < kLmKvHeads; ++kh) {
        U* k_dst = j.out_k[l] + static_cast<size_t>(kh) * k_head_stride +
                   static_cast<size_t>(j.offset) * kLmHeadDim;
        U* v_dst = j.out_v[l] + static_cast<size_t>(kh) * v_head_stride +
                   static_cast<size_t>(j.offset) * kLmHeadDim;
        rope_f32_to_bf16(k_raw + kh * kLmHeadDim, k_dst, j.coss_f32, j.sins_f32);
        const float* vs = v_raw + kh * kLmHeadDim;
        for (int d = 0; d < kLmHeadDim; ++d) v_dst[d] = narrow_bf16(vs[d]);
      }
    }
    j.bar.wait();

    // 3. Dynamic RoPE(Q) + FP32 SDPA across 14 query heads
    {
      const size_t k_head_stride = static_cast<size_t>(j.cap_k[l]) * kLmHeadDim;
      const size_t v_head_stride = static_cast<size_t>(j.cap_v[l]) * kLmHeadDim;
      alignas(64) float q_rot[kLmHeadDim];
      for (int h; (h = c_sdpa.fetch_add(1, std::memory_order_relaxed)) < kLmHeads;) {
        rope_f32_to_f32(j.qkv_f32 + h * kLmHeadDim, q_rot, j.coss_f32, j.sins_f32);
        const int kh = h / (kLmHeads / kLmKvHeads);
        const U* k_kv = j.out_k[l] + static_cast<size_t>(kh) * k_head_stride;
        const U* v_kv = j.out_v[l] + static_cast<size_t>(kh) * v_head_stride;
        sdpa_head_f32(q_rot, k_kv, v_kv, seq_len, j.attn_f32 + h * kLmHeadDim);
      }
    }
    j.bar.wait();

    // 4. Output projection [896 -> 896] + fused residual add into j.x_f32
    qdot::quantize_row_f32(j.attn_f32, kQDim, h_q, h_sc);
    for (int r0; (r0 = c_o.fetch_add(16, std::memory_order_relaxed)) < kH;) {
      const int r1 = std::min(kH, r0 + 16);
      L.o_q8.gemm_rows<1, true>(h_q, h_sc, j.x_f32, kH, r0, r1, nullptr, 0);
    }
    j.bar.wait();

    // 5. Post-attention RMSNorm + fused gate_up + SwiGLU + per-32 Q8 quantize into j.mid_q/sc
    rms_norm_f32_896(j.x_f32, L.post_ln_f32, h_f32);
    qdot::quantize_row_f32(h_f32, kH, h_q, h_sc);
    for (int g32; (g32 = c_gu.fetch_add(1, std::memory_order_relaxed)) < (kInter / 32);) {
      // One 32-element SwiGLU group = 8 interleaved 4-row pairs (64 rows of gu_q8).
      alignas(64) float gu_tmp[64];
      const int row_start = g32 * 64;
      if (L.gu_q4.N > 0) {
        L.gu_q4.gemm_rows<1, false>(h_q, h_sc, gu_tmp, 64, row_start, row_start + 64, nullptr,
                                    row_start);
      } else {
        L.gu_q8.gemm_rows<1, false>(h_q, h_sc, gu_tmp, 64, row_start, row_start + 64, nullptr,
                                    row_start);
      }
      alignas(64) float mid32[32];
      for (int p = 0; p < 8; ++p) {
        ::simd::float4 gv, uv;
        std::memcpy(&gv, gu_tmp + p * 8, sizeof(gv));
        std::memcpy(&uv, gu_tmp + p * 8 + 4, sizeof(uv));
        ::simd::float4 mv = (gv / (1.0f + ::simd::exp(-gv))) * uv;
        std::memcpy(mid32 + p * 4, &mv, sizeof(mv));
      }
      qdot::quantize_row_f32(mid32, 32, j.mid_q + g32 * 32, j.mid_sc + g32);
    }
    j.bar.wait();

    // 6. Down projection [4864 -> 896] + fused residual add into j.x_f32
    for (int r0; (r0 = c_dn.fetch_add(16, std::memory_order_relaxed)) < kH;) {
      const int r1 = std::min(kH, r0 + 16);
      if (L.down_q4.N > 0) {
        L.down_q4.gemm_rows<1, true>(j.mid_q, j.mid_sc, j.x_f32, kH, r0, r1, nullptr, 0);
      } else {
        L.down_q8.gemm_rows<1, true>(j.mid_q, j.mid_sc, j.x_f32, kH, r0, r1, nullptr, 0);
      }
    }
    j.bar.wait();
  }

  if (tid == 0) {
    alignas(64) float out_f32[kH];
    rms_norm_f32_896(j.x_f32, j.cache->final_norm_f32, out_f32);
    for (int d = 0; d < kH; ++d) j.z_diff_out[d] = narrow_bf16(out_f32[d]);
  }
}

class LmNativeStepPrimitive : public mx::Primitive {
 public:
  LmNativeStepPrimitive(mx::Stream stream, std::shared_ptr<LmNativeStepCache> cache,
                           int offset, bool has_prev_kv)
      : mx::Primitive(stream),
        cache_(std::move(cache)),
        offset_(offset),
        has_prev_kv_(has_prev_kv) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    // outputs[0] = z_diff [1, 1, 896]
    // outputs[1..24] = keys [1, 2, cap, 64]
    // outputs[25..48] = values [1, 2, cap, 64]
    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));

    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(inputs[0]);
    enc.set_output_array(outputs[0]);

    std::array<bool, kLmLayers * 2> donated{};
    for (int i = 0; i < kLmLayers * 2; ++i) {
      mx::array& out_kv = outputs[1 + i];
      if (has_prev_kv_) {
        const mx::array& in_kv = inputs[1 + i];
        enc.set_input_array(in_kv);
        if (in_kv.is_donatable() && in_kv.flags().row_contiguous &&
            in_kv.shape() == out_kv.shape() && in_kv.dtype() == out_kv.dtype()) {
          out_kv.copy_shared_buffer(in_kv);
          donated[i] = true;
        } else {
          out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
        }
      } else {
        out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
      }
      enc.set_output_array(out_kv);
    }

    std::vector<mx::array> weak_in;
    weak_in.reserve(inputs.size());
    for (const auto& a : inputs) weak_in.push_back(mx::array::unsafe_weak_copy(a));

    std::vector<mx::array> weak_out;
    weak_out.reserve(outputs.size());
    for (const auto& a : outputs) weak_out.push_back(mx::array::unsafe_weak_copy(a));

    enc.dispatch([cache = cache_, offset = offset_, has_prev_kv = has_prev_kv_, donated,
                  in = std::move(weak_in), out = std::move(weak_out)]() mutable {
      StepJob job{};
      job.cache = cache.get();
      job.offset = offset;
      job.active = VendorTeam::get().active_size();
      job.bar.total = job.active;
      job.z_diff_out = reinterpret_cast<U*>(out[0].data<mx::bfloat16_t>());

      // Read input embedding [1, 1, 896] (handles strided input cleanly)
      copy_1d_bf16(in[0], job.x, kH);
      rope_cos_sin_bf16(offset, job.coss, job.sins);
      if (cache->q8_mode) {
        for (int d = 0; d < kH; ++d) job.x_f32[d] = widen_bf16(job.x[d]);
        for (int i = 0; i < 32; ++i) {
          job.coss_f32[i] = widen_bf16(job.coss[i]);
          job.sins_f32[i] = widen_bf16(job.sins[i]);
        }
      }

      // Prepare KV output pointers and schedule any non-donated KV copies for workers
      for (int l = 0; l < kLmLayers; ++l) {
        const int ki = l;
        const int vi = kLmLayers + l;
        job.out_k[l] = reinterpret_cast<U*>(out[1 + ki].data<mx::bfloat16_t>());
        job.out_v[l] = reinterpret_cast<U*>(out[1 + vi].data<mx::bfloat16_t>());
        job.cap_k[l] = out[1 + ki].shape(2);
        job.cap_v[l] = out[1 + vi].shape(2);

        if (!donated[ki]) {
          job.copy_tasks[job.num_copy_tasks++] = {
              has_prev_kv ? &in[1 + ki] : nullptr, job.out_k[l], job.cap_k[l]};
        }
        if (!donated[vi]) {
          job.copy_tasks[job.num_copy_tasks++] = {
              has_prev_kv ? &in[1 + vi] : nullptr, job.out_v[l], job.cap_v[l]};
        }
      }

      VendorTeam::get().run(job.active, &job,
                            cache->q8_mode ? run_24_layers_q8_worker : run_24_layers_worker);
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("LmNativeStepPrimitive is CPU-only");
  }

  const char* name() const override { return "LmNativeStep"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const LmNativeStepPrimitive*>(&other);
    return o && o->cache_.get() == cache_.get() && o->offset_ == offset_ &&
           o->has_prev_kv_ == has_prev_kv_;
  }

 private:
  std::shared_ptr<LmNativeStepCache> cache_;
  int offset_;
  bool has_prev_kv_;
};



// ============================================================================
// Lockstep multi-clause batched Q8 AR decode (B = 2..4 independent clauses!)
// ============================================================================

constexpr int kMaxStepBatch = 4;

struct StepBatchJob {
  const LmNativeStepCache* cache = nullptr;
  int B = 1;
  int offset[kMaxStepBatch]{};
  int cap_k[kMaxStepBatch][kLmLayers]{};
  int cap_v[kMaxStepBatch][kLmLayers]{};
  U* out_k[kMaxStepBatch][kLmLayers]{};
  U* out_v[kMaxStepBatch][kLmLayers]{};
  U* z_diff_out = nullptr;  // [B, kH]

  alignas(128) float x_f32[kMaxStepBatch * kH];
  alignas(128) float qkv_f32[kMaxStepBatch * kQkvOut];
  alignas(128) float attn_f32[kMaxStepBatch * kH];
  alignas(128) int8_t h_q[kMaxStepBatch * kH];
  alignas(128) float h_sc[kMaxStepBatch * (kH / qdot::kGroup)];
  alignas(128) int8_t mid_q[kMaxStepBatch * kInter];
  alignas(128) float mid_sc[kMaxStepBatch * (kInter / qdot::kGroup)];
  alignas(64) float coss_f32[kMaxStepBatch][32];
  alignas(64) float sins_f32[kMaxStepBatch][32];

  alignas(128) std::atomic<int> cursors[kLmLayers * 8];
  SpinBarrier bar;
  size_t active = 1;
};

template <int B>
static void run_24_layers_q8_batch_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<StepBatchJob*>(ctx);
  const size_t active = j.active;
  constexpr int kHG = kH / qdot::kGroup;
  constexpr int kMidG = kInter / qdot::kGroup;

  for (int l = 0; l < kLmLayers; ++l) {
    const auto& L = j.cache->layers[l];
    auto& c_qkv = j.cursors[l * 8 + 0];
    auto& c_o   = j.cursors[l * 8 + 1];
    auto& c_gu  = j.cursors[l * 8 + 2];
    auto& c_dn  = j.cursors[l * 8 + 3];
    auto& c_sdpa = j.cursors[l * 8 + 4];

    alignas(64) float h_tmp[kH];
    for (int bi = static_cast<int>(tid); bi < B; bi += static_cast<int>(active)) {
      rms_norm_f32_896(j.x_f32 + bi * kH, L.input_ln_f32, h_tmp);
      qdot::quantize_row_f32(h_tmp, kH, j.h_q + bi * kH, j.h_sc + bi * kHG);
    }
    j.bar.wait();

    for (int r0; (r0 = c_qkv.fetch_add(16, std::memory_order_relaxed)) < kQkvOut;) {
      L.qkv_q8.gemm_rows<B, false>(j.h_q, j.h_sc, j.qkv_f32, kQkvOut, r0,
                                   std::min(kQkvOut, r0 + 16), L.qkv_b_f32, 0);
    }
    j.bar.wait();

    for (int idx = static_cast<int>(tid); idx < B * kLmKvHeads; idx += static_cast<int>(active)) {
      const int bi = idx / kLmKvHeads;
      const int kh = idx % kLmKvHeads;
      const float* qr = j.qkv_f32 + bi * kQkvOut;
      const float* k_raw = qr + kQDim;
      const float* v_raw = k_raw + kKVDim;
      const size_t k_hs = static_cast<size_t>(j.cap_k[bi][l]) * kLmHeadDim;
      const size_t v_hs = static_cast<size_t>(j.cap_v[bi][l]) * kLmHeadDim;
      U* k_dst = j.out_k[bi][l] + static_cast<size_t>(kh) * k_hs +
                 static_cast<size_t>(j.offset[bi]) * kLmHeadDim;
      U* v_dst = j.out_v[bi][l] + static_cast<size_t>(kh) * v_hs +
                 static_cast<size_t>(j.offset[bi]) * kLmHeadDim;
      rope_f32_to_bf16(k_raw + kh * kLmHeadDim, k_dst, j.coss_f32[bi], j.sins_f32[bi]);
      const float* vs = v_raw + kh * kLmHeadDim;
      for (int d = 0; d < kLmHeadDim; ++d) v_dst[d] = narrow_bf16(vs[d]);
    }
    j.bar.wait();

    {
      const int total_h = B * kLmHeads;
      alignas(64) float q_rot[kLmHeadDim];
      for (int idx; (idx = c_sdpa.fetch_add(1, std::memory_order_relaxed)) < total_h;) {
        const int bi = idx / kLmHeads;
        const int h = idx % kLmHeads;
        rope_f32_to_f32(j.qkv_f32 + bi * kQkvOut + h * kLmHeadDim, q_rot, j.coss_f32[bi],
                        j.sins_f32[bi]);
        const int kh = h / (kLmHeads / kLmKvHeads);
        const size_t k_hs = static_cast<size_t>(j.cap_k[bi][l]) * kLmHeadDim;
        const size_t v_hs = static_cast<size_t>(j.cap_v[bi][l]) * kLmHeadDim;
        const U* k_kv = j.out_k[bi][l] + static_cast<size_t>(kh) * k_hs;
        const U* v_kv = j.out_v[bi][l] + static_cast<size_t>(kh) * v_hs;
        sdpa_head_f32(q_rot, k_kv, v_kv, j.offset[bi] + 1,
                      j.attn_f32 + bi * kH + h * kLmHeadDim);
      }
    }
    j.bar.wait();

    for (int bi = static_cast<int>(tid); bi < B; bi += static_cast<int>(active)) {
      qdot::quantize_row_f32(j.attn_f32 + bi * kH, kH, j.h_q + bi * kH, j.h_sc + bi * kHG);
    }
    j.bar.wait();
    for (int r0; (r0 = c_o.fetch_add(16, std::memory_order_relaxed)) < kH;) {
      L.o_q8.gemm_rows<B, true>(j.h_q, j.h_sc, j.x_f32, kH, r0, std::min(kH, r0 + 16), nullptr, 0);
    }
    j.bar.wait();

    for (int bi = static_cast<int>(tid); bi < B; bi += static_cast<int>(active)) {
      rms_norm_f32_896(j.x_f32 + bi * kH, L.post_ln_f32, h_tmp);
      qdot::quantize_row_f32(h_tmp, kH, j.h_q + bi * kH, j.h_sc + bi * kHG);
    }
    j.bar.wait();

    // Fused Gate+Up [B, 896 -> 4864*2] (interleaved 4-row gate/up pairs!) + SwiGLU + Q8 quant
    for (int g32; (g32 = c_gu.fetch_add(1, std::memory_order_relaxed)) < (kInter / 32);) {
      const int row_start = g32 * 64;
      alignas(64) float gu_buf[B * 64];
      if (L.gu_q4.N > 0) {
        L.gu_q4.gemm_rows<B, false>(j.h_q, j.h_sc, gu_buf, 64, row_start, row_start + 64, nullptr,
                                    row_start);
      } else {
        L.gu_q8.gemm_rows<B, false>(j.h_q, j.h_sc, gu_buf, 64, row_start, row_start + 64, nullptr,
                                    row_start);
      }
      for (int bi = 0; bi < B; ++bi) {
        const float* gb = gu_buf + bi * 64;
        alignas(64) float m_buf[32];
        for (int p = 0; p < 8; ++p) {
          ::simd::float4 gv, uv;
          std::memcpy(&gv, gb + p * 8, sizeof(gv));
          std::memcpy(&uv, gb + p * 8 + 4, sizeof(uv));
          ::simd::float4 mv = (gv / (1.0f + ::simd::exp(-gv))) * uv;
          std::memcpy(m_buf + p * 4, &mv, sizeof(mv));
        }
        qdot::quantize_row_f32(m_buf, 32, j.mid_q + bi * kInter + g32 * 32,
                               j.mid_sc + bi * kMidG + g32);
      }
    }
    j.bar.wait();

    for (int r0; (r0 = c_dn.fetch_add(16, std::memory_order_relaxed)) < kH;) {
      if (L.down_q4.N > 0) {
        L.down_q4.gemm_rows<B, true>(j.mid_q, j.mid_sc, j.x_f32, kH, r0, std::min(kH, r0 + 16),
                                     nullptr, 0);
      } else {
        L.down_q8.gemm_rows<B, true>(j.mid_q, j.mid_sc, j.x_f32, kH, r0, std::min(kH, r0 + 16),
                                     nullptr, 0);
      }
    }
    j.bar.wait();
  }

  for (int bi = static_cast<int>(tid); bi < B; bi += static_cast<int>(active)) {
    alignas(64) float out_f32[kH];
    rms_norm_f32_896(j.x_f32 + bi * kH, j.cache->final_norm_f32, out_f32);
    U* dst = j.z_diff_out + bi * kH;
    for (int d = 0; d < kH; ++d) dst[d] = narrow_bf16(out_f32[d]);
  }
}

static void copy_kv_prefix_step(const mx::array& src, U* dst, int offset, int new_cap) {
  const size_t head_stride_dst = static_cast<size_t>(new_cap) * kLmHeadDim;
  const U* sp = reinterpret_cast<const U*>(src.data<mx::bfloat16_t>());
  const int64_t sh = src.strides(1);
  const int64_t st = src.strides(2);
  const int64_t sd = src.strides(3);
  for (int h = 0; h < kLmKvHeads; ++h) {
    U* dh = dst + static_cast<size_t>(h) * head_stride_dst;
    const U* sh_p = sp + static_cast<int64_t>(h) * sh;
    if (st == kLmHeadDim && sd == 1) {
      std::memcpy(dh, sh_p, static_cast<size_t>(offset) * kLmHeadDim * sizeof(U));
    } else {
      for (int t = 0; t < offset; ++t) {
        const U* row = sh_p + static_cast<int64_t>(t) * st;
        U* out_row = dh + static_cast<size_t>(t) * kLmHeadDim;
        for (int d = 0; d < kLmHeadDim; ++d) out_row[d] = row[static_cast<int64_t>(d) * sd];
      }
    }
  }
}

class LmNativeStepBatchPrimitive : public mx::Primitive {
 public:
  LmNativeStepBatchPrimitive(mx::Stream stream, std::shared_ptr<LmNativeStepCache> cache,
                                int B, std::array<int, kMaxStepBatch> offsets)
      : mx::Primitive(stream), cache_(std::move(cache)), B_(B), offsets_(offsets) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(inputs[0]);
    enc.set_output_array(outputs[0]);

    const int kv_total = B_ * kLmLayers * 2;
    std::vector<bool> donated(kv_total, false);
    for (int i = 0; i < kv_total; ++i) {
      const mx::array& in_kv = inputs[1 + i];
      mx::array& out_kv = outputs[1 + i];
      enc.set_input_array(in_kv);
      if (in_kv.is_donatable() && in_kv.flags().row_contiguous &&
          in_kv.shape() == out_kv.shape() && in_kv.dtype() == out_kv.dtype()) {
        out_kv.copy_shared_buffer(in_kv);
        donated[i] = true;
      } else {
        out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
      }
      enc.set_output_array(out_kv);
    }

    std::vector<mx::array> weak_in, weak_out;
    weak_in.reserve(inputs.size());
    weak_out.reserve(outputs.size());
    for (const auto& a : inputs) weak_in.push_back(mx::array::unsafe_weak_copy(a));
    for (const auto& a : outputs) weak_out.push_back(mx::array::unsafe_weak_copy(a));

    enc.dispatch([cache = cache_, B = B_, offsets = offsets_, donated = std::move(donated),
                  in = std::move(weak_in), out = std::move(weak_out)]() mutable {
      static thread_local StepBatchJob job;
      job.cache = cache.get();
      job.B = B;
      job.z_diff_out = reinterpret_cast<U*>(out[0].data<mx::bfloat16_t>());

      const mx::array& x_arr = in[0];
      const auto* x_base = reinterpret_cast<const U*>(x_arr.data<mx::bfloat16_t>());
      const int64_t sb = x_arr.strides(0);
      const int64_t sd = x_arr.strides().back();
      const float log_base = std::log(kRopeTheta) / static_cast<float>(kLmHeadDim);
      for (int bi = 0; bi < B; ++bi) {
        job.offset[bi] = offsets[bi];
        const U* row = x_base + static_cast<int64_t>(bi) * sb;
        float* dst = job.x_f32 + bi * kH;
        for (int d = 0; d < kH; ++d) dst[d] = widen_bf16(row[static_cast<int64_t>(d) * sd]);
        const float pos = static_cast<float>(offsets[bi]);
        for (int d = 0; d < 32; ++d) {
          const float inv_freq = std::exp(-static_cast<float>(2 * d) * log_base);
          const float th = pos * inv_freq;
          job.coss_f32[bi][d] = std::cos(th);
          job.sins_f32[bi][d] = std::sin(th);
        }
      }

      for (int bi = 0; bi < B; ++bi) {
        const int base = bi * kLmLayers * 2;
        for (int l = 0; l < kLmLayers; ++l) {
          const int ki = base + l;
          const int vi = base + kLmLayers + l;
          const mx::array& ik = in[1 + ki];
          const mx::array& iv = in[1 + vi];
          mx::array& ok = out[1 + ki];
          mx::array& ov = out[1 + vi];
          job.cap_k[bi][l] = ok.shape(2);
          job.cap_v[bi][l] = ov.shape(2);
          job.out_k[bi][l] = reinterpret_cast<U*>(ok.data<mx::bfloat16_t>());
          job.out_v[bi][l] = reinterpret_cast<U*>(ov.data<mx::bfloat16_t>());
          if (!donated[ki] && offsets[bi] > 0) {
            copy_kv_prefix_step(ik, job.out_k[bi][l], offsets[bi], job.cap_k[bi][l]);
          }
          if (!donated[vi] && offsets[bi] > 0) {
            copy_kv_prefix_step(iv, job.out_v[bi][l], offsets[bi], job.cap_v[bi][l]);
          }
        }
      }

      for (int i = 0; i < kLmLayers * 8; ++i) job.cursors[i].store(0, std::memory_order_relaxed);
      job.active = VendorTeam::get().active_size();
      job.bar.total = job.active;
      switch (B) {
        case 2: VendorTeam::get().run(job.active, &job, run_24_layers_q8_batch_worker<2>); break;
        case 3: VendorTeam::get().run(job.active, &job, run_24_layers_q8_batch_worker<3>); break;
        case 4: VendorTeam::get().run(job.active, &job, run_24_layers_q8_batch_worker<4>); break;
        default: break;
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("LmNativeStepBatchPrimitive is CPU-only");
  }
  const char* name() const override { return "LmNativeStepBatch"; }
  bool is_equivalent(const mx::Primitive&) const override { return false; }

 private:
  std::shared_ptr<LmNativeStepCache> cache_;
  int B_;
  std::array<int, kMaxStepBatch> offsets_;
};

struct PrefillJob {
  const LmNativeStepCache* cache = nullptr;
  int B = 1;
  int offset = 0;
  int T = 0;
  int m16 = 0;
  int clause_off[kMaxStepBatch]{};
  int clause_row0[kMaxStepBatch]{};
  int clause_T[kMaxStepBatch]{};
  std::vector<int> row_clause;
  std::vector<int> row_local_t;
  size_t active = 1;
  SpinBarrier bar;
  alignas(64) std::atomic<int> cursors[kLmLayers * 8]{};

  std::vector<float> x_f32;       // [T, kH]
  std::vector<float> qkv_f32;     // [T, kQkvOut]
  std::vector<float> attn_f32;    // [T, kH]
  std::vector<int8_t> x_sme;     // [m16, kH/4, 64] int8_t
  std::vector<float> gate_f32;   // [T, kInter] fp32 gate output
  std::vector<float> up_f32;     // [T, kInter] fp32 up output
  std::vector<uint16_t> mid_sme; // [m16, kInter/2, 32] __bf16 (exact BF16 path)
  std::vector<int8_t> mid_i8;    // [m16, kInter/4, 64] int8_t (top-8 outlier INT8 path)
  std::vector<float> mid_sc;     // [T] per-token int8 scale for down_sme_i8
  std::vector<int> out_idx;      // [T * 8] top-8 outlier indices per token
  std::vector<float> out_val;    // [T * 8] top-8 outlier fp32 values per token
  std::vector<float> x_sc;       // [T] per-token fp32 scale
  std::vector<float> coss_f32;    // [T, 32]
  std::vector<float> sins_f32;    // [T, 32]

  U* z_diff_out = nullptr;
  std::array<U*, kLmLayers> out_k{};
  std::array<U*, kLmLayers> out_v{};
  std::array<int, kLmLayers> cap_k{};
  std::array<int, kLmLayers> cap_v{};
  U* out_k_b[kMaxStepBatch][kLmLayers]{};
  U* out_v_b[kMaxStepBatch][kLmLayers]{};
  int cap_k_b[kMaxStepBatch][kLmLayers]{};
  int cap_v_b[kMaxStepBatch][kLmLayers]{};

  struct KvCopyTask {
    const mx::array* src = nullptr;
    U* dst = nullptr;
    int new_cap = 0;
    int offset = 0;
    int need = 0;
  };
  std::array<KvCopyTask, kMaxStepBatch * kLmLayers * 2> copy_tasks{};
  int num_copy_tasks = 0;
};

static void copy_kv_prefix_bf16(const mx::array& src, U* dst, int offset, int new_cap, int need) {
  const size_t head_stride_dst = static_cast<size_t>(new_cap) * kLmHeadDim;
  if (offset > 0) {
    const U* sp = reinterpret_cast<const U*>(src.data<mx::bfloat16_t>());
    const int64_t sh = src.strides(1);
    const int64_t st = src.strides(2);
    const int64_t sd = src.strides(3);
    for (int h = 0; h < kLmKvHeads; ++h) {
      U* dh = dst + static_cast<size_t>(h) * head_stride_dst;
      if (sd == 1 && st == kLmHeadDim) {
        std::memcpy(dh, sp + static_cast<int64_t>(h) * sh,
                    static_cast<size_t>(offset) * kLmHeadDim * sizeof(U));
      } else {
        for (int t = 0; t < offset; ++t) {
          const U* row = sp + static_cast<int64_t>(h) * sh + static_cast<int64_t>(t) * st;
          U* out_row = dh + static_cast<size_t>(t) * kLmHeadDim;
          if (sd == 1) {
            std::memcpy(out_row, row, kLmHeadDim * sizeof(U));
          } else {
            for (int d = 0; d < kLmHeadDim; ++d) out_row[d] = row[static_cast<int64_t>(d) * sd];
          }
        }
      }
    }
  }
  const int tail = new_cap - need;
  if (tail > 0) {
    for (int h = 0; h < kLmKvHeads; ++h) {
      std::memset(dst + static_cast<size_t>(h) * head_stride_dst +
                      static_cast<size_t>(need) * kLmHeadDim,
                  0, static_cast<size_t>(tail) * kLmHeadDim * sizeof(U));
    }
  }
}

static void run_24_layers_prefill_sme_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<PrefillJob*>(ctx);
  int T = j.T;
  int eff_offset_single = j.offset;
  static const int down_i8_mode = []() {
    const char* e = std::getenv("FORNACE_VOICE_PREFILL_DOWN_I8");
    if (!e || !*e) return 2;  // auto: exact BF16 for short prefills (T <= 64), top-8 INT8 for T > 64
    return std::atoi(e) != 0 ? 1 : 0;
  }();
  const bool use_down_i8 = (down_i8_mode == 1) || (down_i8_mode == 2 && T > 64);
  const int m16 = j.m16;
  const size_t active = j.active;
  constexpr int kH4 = kH / 4;                     // 224
  constexpr size_t kHTileBytes = kH4 * 64;        // 14336 int8_t
  constexpr int kInter2 = kInter / 2;             // 2432
  constexpr size_t kMidTileElems = kInter2 * 32;  // 77824 __bf16
  constexpr int kInter4 = kInter / 4;             // 1216
  constexpr size_t kMidI8TileBytes = kInter4 * 64;// 77824 int8_t
  constexpr int kTopOut = 8;

  if (j.num_copy_tasks > 0) {
    for (int idx = static_cast<int>(tid); idx < j.num_copy_tasks; idx += static_cast<int>(active)) {
      const auto& task = j.copy_tasks[idx];
      if (task.src) {
        const int off = (j.B == 1) ? j.offset : task.offset;
        const int nd = (j.B == 1) ? (j.offset + T) : task.need;
        copy_kv_prefix_bf16(*task.src, task.dst, off, task.new_cap, nd);
      } else {
        std::memset(task.dst, 0,
                    static_cast<size_t>(kLmKvHeads) * static_cast<size_t>(task.new_cap) *
                        kLmHeadDim * sizeof(U));
      }
    }
    j.bar.wait();
  }

  for (int l = 0; l < kLmLayers; ++l) {
    const PackedLayer& L = j.cache->layers[l];
    auto& c_qkv = j.cursors[l * 8 + 0];
    auto& c_sdpa = j.cursors[l * 8 + 1];
    auto& c_o = j.cursors[l * 8 + 2];
    auto& c_gu = j.cursors[l * 8 + 3];
    auto& c_dn = j.cursors[l * 8 + 4];

    // 1. Round residual stream to BF16 + input RMSNorm + pack into x_sme [m16, kH/4, 64] INT8
    alignas(64) float h_tmp[kH];
    for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
      float* xr = j.x_f32.data() + static_cast<size_t>(t) * kH;
      if (l > 0) {
        for (int d = 0; d < kH; ++d) xr[d] = widen_bf16(narrow_bf16(xr[d]));
      }
      rms_norm_f32_896(xr, L.input_ln_f32, h_tmp);
      j.x_sc[t] = sme_bf16::pack_f32_to_int8_tile_row(
          h_tmp, kH, j.x_sme.data() + static_cast<size_t>(t >> 4) * kHTileBytes, t & 15);
    }
    j.bar.wait();

    // 2. Single-streaming-entry SME2 INT8 smopa QKV [T, 896] -> [T, 1152]
    sme_bf16::smopa_proj_worker_dispatch(j.x_sme.data(), j.x_sc.data(), L.qkv_sme, L.qkv_b_f32,
                                         j.qkv_f32.data(), kQkvOut, T, false, c_qkv);
    j.bar.wait();

    // 3. Parallel RoPE(K) + store K, V into BF16 KV cache (B=1 and B=2..4!)
    {
      for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
        const int bi = (j.B == 1) ? 0 : j.row_clause[t];
        const int pos = (j.B == 1) ? (eff_offset_single + t) : (j.clause_off[bi] + j.row_local_t[t]);
        const size_t k_head_stride =
            static_cast<size_t>((j.B == 1) ? j.cap_k[l] : j.cap_k_b[bi][l]) * kLmHeadDim;
        const size_t v_head_stride =
            static_cast<size_t>((j.B == 1) ? j.cap_v[l] : j.cap_v_b[bi][l]) * kLmHeadDim;
        U* ok_base = (j.B == 1) ? j.out_k[l] : j.out_k_b[bi][l];
        U* ov_base = (j.B == 1) ? j.out_v[l] : j.out_v_b[bi][l];
        float* qr = j.qkv_f32.data() + static_cast<size_t>(t) * kQkvOut;
        for (int d = 0; d < kQkvOut; ++d) qr[d] = widen_bf16(narrow_bf16(qr[d]));
        const float* k_raw = qr + kQDim;
        const float* v_raw = k_raw + kKVDim;
        const float* coss = j.coss_f32.data() + static_cast<size_t>(t) * 32;
        const float* sins = j.sins_f32.data() + static_cast<size_t>(t) * 32;
        for (int kh = 0; kh < kLmKvHeads; ++kh) {
          U* k_dst = ok_base + static_cast<size_t>(kh) * k_head_stride +
                     static_cast<size_t>(pos) * kLmHeadDim;
          U* v_dst = ov_base + static_cast<size_t>(kh) * v_head_stride +
                     static_cast<size_t>(pos) * kLmHeadDim;
          rope_f32_to_bf16(k_raw + kh * kLmHeadDim, k_dst, coss, sins);
          const float* vs = v_raw + kh * kLmHeadDim;
          for (int d = 0; d < kLmHeadDim; ++d) v_dst[d] = narrow_bf16(vs[d]);
        }
      }
    }
    j.bar.wait();

    // Layer-23 exact dead-token skip: K[23] and V[23] are already stored for all T tokens!
    // Downstream z_diff ONLY reads the last token of each clause (1..B rows instead of T=135..355!).
    if (l + 1 == kLmLayers && T > j.B) {
      if (tid == 0) {
        if (j.B == 1) {
          const int last_t = T - 1;
          std::memcpy(j.qkv_f32.data(), j.qkv_f32.data() + static_cast<size_t>(last_t) * kQkvOut, kQkvOut * sizeof(float));
          std::memcpy(j.x_f32.data(), j.x_f32.data() + static_cast<size_t>(last_t) * kH, kH * sizeof(float));
          std::memcpy(j.coss_f32.data(), j.coss_f32.data() + static_cast<size_t>(last_t) * 32, 32 * sizeof(float));
          std::memcpy(j.sins_f32.data(), j.sins_f32.data() + static_cast<size_t>(last_t) * 32, 32 * sizeof(float));
        } else {
          for (int bi = 0; bi < j.B; ++bi) {
            const int last_t = j.clause_row0[bi] + j.clause_T[bi] - 1;
            if (last_t != bi) {
              std::memcpy(j.qkv_f32.data() + static_cast<size_t>(bi) * kQkvOut,
                          j.qkv_f32.data() + static_cast<size_t>(last_t) * kQkvOut, kQkvOut * sizeof(float));
              std::memcpy(j.x_f32.data() + static_cast<size_t>(bi) * kH,
                          j.x_f32.data() + static_cast<size_t>(last_t) * kH, kH * sizeof(float));
              std::memcpy(j.coss_f32.data() + static_cast<size_t>(bi) * 32,
                          j.coss_f32.data() + static_cast<size_t>(last_t) * 32, 32 * sizeof(float));
              std::memcpy(j.sins_f32.data() + static_cast<size_t>(bi) * 32,
                          j.sins_f32.data() + static_cast<size_t>(last_t) * 32, 32 * sizeof(float));
              j.row_clause[bi] = bi;
              j.row_local_t[bi] = j.clause_T[bi] - 1;
            }
          }
        }
      }
      j.bar.wait();
      if (j.B == 1) eff_offset_single = j.offset + (T - 1);
      T = j.B;
    }

    // 4. Parallel causal GQA SDPA across (T * 14) query heads (independent per clause!)
    {
      const int total_tasks = T * kLmHeads;
      alignas(64) float q_rot[kLmHeadDim];
      for (int idx; (idx = c_sdpa.fetch_add(4, std::memory_order_relaxed)) < total_tasks;) {
        const int end = std::min(total_tasks, idx + 4);
        for (int k = idx; k < end; ++k) {
          const int t = k / kLmHeads;
          const int h = k % kLmHeads;
          const int bi = (j.B == 1) ? 0 : j.row_clause[t];
          const int seq_len = (j.B == 1) ? (eff_offset_single + t + 1)
                                         : (j.clause_off[bi] + j.row_local_t[t] + 1);
          const size_t k_head_stride =
              static_cast<size_t>((j.B == 1) ? j.cap_k[l] : j.cap_k_b[bi][l]) * kLmHeadDim;
          const size_t v_head_stride =
              static_cast<size_t>((j.B == 1) ? j.cap_v[l] : j.cap_v_b[bi][l]) * kLmHeadDim;
          const U* ok_base = (j.B == 1) ? j.out_k[l] : j.out_k_b[bi][l];
          const U* ov_base = (j.B == 1) ? j.out_v[l] : j.out_v_b[bi][l];
          const float* coss = j.coss_f32.data() + static_cast<size_t>(t) * 32;
          const float* sins = j.sins_f32.data() + static_cast<size_t>(t) * 32;
          rope_f32_to_f32(j.qkv_f32.data() + static_cast<size_t>(t) * kQkvOut + h * kLmHeadDim,
                          q_rot, coss, sins);
          const int kh = h / (kLmHeads / kLmKvHeads);
          const U* k_kv = ok_base + static_cast<size_t>(kh) * k_head_stride;
          const U* v_kv = ov_base + static_cast<size_t>(kh) * v_head_stride;
          sdpa_head_f32(q_rot, k_kv, v_kv, seq_len,
                        j.attn_f32.data() + static_cast<size_t>(t) * kH + h * kLmHeadDim);
        }
      }
    }
    j.bar.wait();

    // 5. Pack attn_f32 -> x_sme INT8
    for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
      j.x_sc[t] = sme_bf16::pack_f32_to_int8_tile_row(
          j.attn_f32.data() + static_cast<size_t>(t) * kH, kH,
          j.x_sme.data() + static_cast<size_t>(t >> 4) * kHTileBytes, t & 15);
    }
    j.bar.wait();

    // 6. Single-streaming-entry SME2 INT8 smopa O [T, 896] -> [T, 896] + residual
    sme_bf16::smopa_proj_worker_dispatch(j.x_sme.data(), j.x_sc.data(), L.o_sme, nullptr,
                                         j.x_f32.data(), kH, T, true, c_o);
    j.bar.wait();

    // 7. Round residual stream to BF16 + post-attention RMSNorm + pack -> x_sme INT8
    for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
      float* xr = j.x_f32.data() + static_cast<size_t>(t) * kH;
      for (int d = 0; d < kH; ++d) xr[d] = widen_bf16(narrow_bf16(xr[d]));
      rms_norm_f32_896(xr, L.post_ln_f32, h_tmp);
      j.x_sc[t] = sme_bf16::pack_f32_to_int8_tile_row(
          h_tmp, kH, j.x_sme.data() + static_cast<size_t>(t >> 4) * kHTileBytes, t & 15);
    }
    j.bar.wait();

    // 8. Gate+Up + SwiGLU -> BF16 mid_sme (exact) OR top-8 outlier-split INT8 mid_i8 (2x faster Down!)
    if (use_down_i8) {
      const int8_t* xb = j.x_sme.data();
      const auto* wb = reinterpret_cast<const int8_t*>(L.gu_sme.data.ptr);
      constexpr int kUpBaseTile16 = kInter / 16;
      static thread_local std::vector<float> g_blk;
      static thread_local std::vector<float> u_blk;
      if (g_blk.size() < static_cast<size_t>(T) * 32) {
        g_blk.resize(static_cast<size_t>(T) * 32);
        u_blk.resize(static_cast<size_t>(T) * 32);
      }
      for (int col32; (col32 = c_gu.fetch_add(1, std::memory_order_relaxed)) < (kInter / 32);) {
        const int8_t* ga = wb + static_cast<size_t>(col32 * 2) * kHTileBytes;
        const int8_t* gb = ga + kHTileBytes;
        const int8_t* ua = wb + static_cast<size_t>(kUpBaseTile16 + col32 * 2) * kHTileBytes;
        const int8_t* ub = ua + kHTileBytes;
        sme_bf16::smopa_all_m_x32_dispatch(xb, j.x_sc.data(), ga, gb,
                                           L.gu_sme.scales.data() + col32 * 32, nullptr,
                                           g_blk.data(), 32, kH4, T, false);
        sme_bf16::smopa_all_m_x32_dispatch(xb, j.x_sc.data(), ua, ub,
                                           L.gu_sme.scales.data() + kInter + col32 * 32, nullptr,
                                           u_blk.data(), 32, kH4, T, false);
        const int col0 = col32 * 32;
        for (int t = 0; t < T; ++t) {
          const float* gr = g_blk.data() + static_cast<size_t>(t) * 32;
          const float* ur = u_blk.data() + static_cast<size_t>(t) * 32;
          float* dst = j.gate_f32.data() + static_cast<size_t>(t) * kInter + col0;
          for (int d = 0; d < 32; d += 8) {
            ::simd::float8 gv, uv;
            std::memcpy(&gv, gr + d, sizeof(gv));
            std::memcpy(&uv, ur + d, sizeof(uv));
            ::simd::float8 res = (gv / (1.0f + ::simd::exp(-gv))) * uv;
            std::memcpy(dst + d, &res, sizeof(res));
          }
        }
      }
      j.bar.wait();

      // Top-8 outlier extraction + tight INT8 packing into mid_i8 (zero-loss dynamic range!)
      for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
        float* row = j.gate_f32.data() + static_cast<size_t>(t) * kInter;
        int* oidx = j.out_idx.data() + static_cast<size_t>(t) * kTopOut;
        float* oval = j.out_val.data() + static_cast<size_t>(t) * kTopOut;
        float oabs[kTopOut] = {};
        for (int s = 0; s < kTopOut; ++s) { oidx[s] = -1; oval[s] = 0.0f; }
        float min_top = 0.0f;
        int min_slot = 0;
        for (int k = 0; k < kInter; ++k) {
          const float a = std::abs(row[k]);
          if (a > min_top) {
            oabs[min_slot] = a;
            oidx[min_slot] = k;
            oval[min_slot] = row[k];
            min_top = oabs[0];
            min_slot = 0;
            for (int s = 1; s < kTopOut; ++s) {
              if (oabs[s] < min_top) { min_top = oabs[s]; min_slot = s; }
            }
          }
        }
        for (int s = 0; s < kTopOut; ++s) {
          if (oidx[s] >= 0) row[oidx[s]] = 0.0f;
        }
        j.mid_sc[t] = sme_bf16::pack_f32_to_int8_tile_row(
            row, kInter, j.mid_i8.data() + static_cast<size_t>(t >> 4) * kMidI8TileBytes, t & 15);
      }
      j.bar.wait();

      // 9a. Single-streaming-entry INT8 smopa Down (2x faster than BF16!)
      sme_bf16::smopa_proj_worker_dispatch(j.mid_i8.data(), j.mid_sc.data(), L.down_sme_i8, nullptr,
                                           j.x_f32.data(), kH, T, true, c_dn);
      j.bar.wait();

      // 9b. Add back exact top-8 BF16 outlier columns (8 columns per token = 0.16% of work!)
      const auto* dbf = reinterpret_cast<const uint16_t*>(L.down_sme.data.ptr);
      for (int t = static_cast<int>(tid); t < T; t += static_cast<int>(active)) {
        float* xr = j.x_f32.data() + static_cast<size_t>(t) * kH;
        const int* oidx = j.out_idx.data() + static_cast<size_t>(t) * kTopOut;
        const float* oval = j.out_val.data() + static_cast<size_t>(t) * kTopOut;
        for (int s = 0; s < kTopOut; ++s) {
          const int k = oidx[s];
          const float v = oval[s];
          if (k < 0 || v == 0.0f) continue;
          const int k2 = k >> 1;
          const int p = k & 1;
          for (int nt16 = 0; nt16 < (kH / 16); ++nt16) {
            const uint16_t* wp = dbf + static_cast<size_t>(nt16) * kMidTileElems +
                                 static_cast<size_t>(k2) * 32;
            float* dst = xr + nt16 * 16;
            for (int r = 0; r < 16; ++r) {
              dst[r] += v * widen_bf16(wp[r * 2 + p]);
            }
          }
        }
      }
      j.bar.wait();
    } else {
      const int8_t* xb = j.x_sme.data();
      const auto* wb = reinterpret_cast<const int8_t*>(L.gu_sme.data.ptr);
      constexpr int kUpBaseTile16 = kInter / 16;
      static thread_local std::vector<float> g_blk;
      static thread_local std::vector<float> u_blk;
      if (g_blk.size() < static_cast<size_t>(T) * 32) {
        g_blk.resize(static_cast<size_t>(T) * 32);
        u_blk.resize(static_cast<size_t>(T) * 32);
      }
      for (int col32; (col32 = c_gu.fetch_add(1, std::memory_order_relaxed)) < (kInter / 32);) {
        const int8_t* ga = wb + static_cast<size_t>(col32 * 2) * kHTileBytes;
        const int8_t* gb = ga + kHTileBytes;
        const int8_t* ua = wb + static_cast<size_t>(kUpBaseTile16 + col32 * 2) * kHTileBytes;
        const int8_t* ub = ua + kHTileBytes;
        sme_bf16::smopa_all_m_x32_dispatch(xb, j.x_sc.data(), ga, gb,
                                           L.gu_sme.scales.data() + col32 * 32, nullptr,
                                           g_blk.data(), 32, kH4, T, false);
        sme_bf16::smopa_all_m_x32_dispatch(xb, j.x_sc.data(), ua, ub,
                                           L.gu_sme.scales.data() + kInter + col32 * 32, nullptr,
                                           u_blk.data(), 32, kH4, T, false);
        const int k2_base = col32 * 16;
        for (int t = 0; t < T; ++t) {
          const float* gr = g_blk.data() + static_cast<size_t>(t) * 32;
          const float* ur = u_blk.data() + static_cast<size_t>(t) * 32;
          uint16_t* dst_tile = j.mid_sme.data() + static_cast<size_t>(t >> 4) * kMidTileElems +
                               static_cast<size_t>(k2_base) * 32;
          const int r_sub = t & 15;
          alignas(64) float mv32[32];
          for (int d = 0; d < 32; d += 8) {
            ::simd::float8 gv, uv;
            std::memcpy(&gv, gr + d, sizeof(gv));
            std::memcpy(&uv, ur + d, sizeof(uv));
            ::simd::float8 res = (gv / (1.0f + ::simd::exp(-gv))) * uv;
            std::memcpy(mv32 + d, &res, sizeof(res));
          }
          for (int k2i = 0; k2i < 16; ++k2i) {
            dst_tile[static_cast<size_t>(k2i) * 32 + r_sub * 2 + 0] =
                qdot::f32_to_bf16(mv32[k2i * 2 + 0]);
            dst_tile[static_cast<size_t>(k2i) * 32 + r_sub * 2 + 1] =
                qdot::f32_to_bf16(mv32[k2i * 2 + 1]);
          }
        }
      }
      j.bar.wait();

      const uint16_t* mb = j.mid_sme.data();
      const auto* wb2_all = reinterpret_cast<const uint16_t*>(L.down_sme.data.ptr);
      for (int nt32; (nt32 = c_dn.fetch_add(1, std::memory_order_relaxed)) < (kH / 32);) {
        const uint16_t* wa = wb2_all + static_cast<size_t>(nt32 * 2) * kMidTileElems;
        const uint16_t* wb2 = wa + kMidTileElems;
        sme_bf16::bfmopa_all_m_x32_dispatch(mb, wa, wb2, nullptr, j.x_f32.data() + nt32 * 32, kH,
                                            kInter2, T, true);
      }
      j.bar.wait();
    }
  }

  if (tid == 0) {
    alignas(64) float out_f32[kH];
    if (j.B == 1) {
      rms_norm_f32_896(j.x_f32.data() + static_cast<size_t>(T - 1) * kH, j.cache->final_norm_f32,
                       out_f32);
      for (int d = 0; d < kH; ++d) j.z_diff_out[d] = narrow_bf16(out_f32[d]);
    } else {
      for (int bi = 0; bi < j.B; ++bi) {
        const int last_row = (j.T > j.B) ? bi : (j.clause_row0[bi] + j.clause_T[bi] - 1);
        rms_norm_f32_896(j.x_f32.data() + static_cast<size_t>(last_row) * kH,
                         j.cache->final_norm_f32, out_f32);
        U* dst = j.z_diff_out + bi * kH;
        for (int d = 0; d < kH; ++d) dst[d] = narrow_bf16(out_f32[d]);
      }
    }
  }
}

class LmNativePrefillPrimitive : public mx::Primitive {
 public:
  LmNativePrefillPrimitive(mx::Stream stream, std::shared_ptr<LmNativeStepCache> cache,
                              int offset, int T, bool has_prev_kv)
      : mx::Primitive(stream),
        cache_(std::move(cache)),
        offset_(offset),
        T_(T),
        has_prev_kv_(has_prev_kv) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(inputs[0]);
    enc.set_output_array(outputs[0]);

    std::array<bool, kLmLayers * 2> donated{};
    for (int i = 0; i < kLmLayers * 2; ++i) {
      mx::array& out_kv = outputs[1 + i];
      if (has_prev_kv_) {
        const mx::array& in_kv = inputs[1 + i];
        enc.set_input_array(in_kv);
        if (in_kv.is_donatable() && in_kv.flags().row_contiguous &&
            in_kv.shape() == out_kv.shape() && in_kv.dtype() == out_kv.dtype()) {
          out_kv.copy_shared_buffer(in_kv);
          donated[i] = true;
        } else {
          out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
        }
      } else {
        out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
      }
      enc.set_output_array(out_kv);
    }

    std::vector<mx::array> weak_in;
    weak_in.reserve(inputs.size());
    for (const auto& a : inputs) weak_in.push_back(mx::array::unsafe_weak_copy(a));
    std::vector<mx::array> weak_out;
    weak_out.reserve(outputs.size());
    for (const auto& a : outputs) weak_out.push_back(mx::array::unsafe_weak_copy(a));

    enc.dispatch([cache = cache_, offset = offset_, T = T_, has_prev_kv = has_prev_kv_, donated,
                  in = std::move(weak_in), out = std::move(weak_out)]() mutable {
      static thread_local PrefillJob job;
      job.cache = cache.get();
      job.B = 1;
      job.offset = offset;
      job.T = T;
      job.m16 = (T + 15) / 16;
      job.active = VendorTeam::get().size();
      job.bar.total = job.active;
      job.bar.arrived.store(0, std::memory_order_relaxed);
      job.bar.gen.store(0, std::memory_order_relaxed);
      for (auto& c : job.cursors) c.store(0, std::memory_order_relaxed);

      const size_t t_sz = static_cast<size_t>(T);
      const size_t m16_sz = static_cast<size_t>(job.m16);
      job.x_f32.resize(t_sz * kH);
      job.qkv_f32.resize(t_sz * kQkvOut);
      job.attn_f32.resize(t_sz * kH);
      job.x_sme.assign(m16_sz * (kH / 4) * 64, 0);
      job.gate_f32.resize(t_sz * kInter);
      job.up_f32.resize(t_sz * kInter);
      job.mid_sme.assign(m16_sz * (kInter / 2) * 32, 0);
      job.mid_i8.assign(m16_sz * (kInter / 4) * 64, 0);
      job.mid_sc.resize(T);
      job.out_idx.resize(t_sz * 8);
      job.out_val.resize(t_sz * 8);
      job.x_sc.resize(T);
      job.coss_f32.resize(t_sz * 32);
      job.sins_f32.resize(t_sz * 32);

      // Copy & widen inputs_embeds [1, T, 896] (handles strided slices!)
      const auto* sp = reinterpret_cast<const U*>(in[0].data<mx::bfloat16_t>());
      const int64_t st = in[0].strides(1);
      const int64_t sd = in[0].strides(2);
      for (int t = 0; t < T; ++t) {
        float* dst = job.x_f32.data() + static_cast<size_t>(t) * kH;
        const U* row = sp + static_cast<int64_t>(t) * st;
        if (sd == 1) {
          for (int d = 0; d < kH; ++d) dst[d] = widen_bf16(row[d]);
        } else {
          for (int d = 0; d < kH; ++d) dst[d] = widen_bf16(row[static_cast<int64_t>(d) * sd]);
        }
        U cb[32], sb[32];
        rope_cos_sin_bf16(offset + t, cb, sb);
        for (int i = 0; i < 32; ++i) {
          job.coss_f32[static_cast<size_t>(t) * 32 + i] = widen_bf16(cb[i]);
          job.sins_f32[static_cast<size_t>(t) * 32 + i] = widen_bf16(sb[i]);
        }
      }

      job.z_diff_out = reinterpret_cast<U*>(out[0].data<mx::bfloat16_t>());
      job.num_copy_tasks = 0;
      for (int l = 0; l < kLmLayers; ++l) {
        const int ki = l;
        const int vi = kLmLayers + l;
        job.out_k[l] = reinterpret_cast<U*>(out[1 + ki].data<mx::bfloat16_t>());
        job.out_v[l] = reinterpret_cast<U*>(out[1 + vi].data<mx::bfloat16_t>());
        job.cap_k[l] = out[1 + ki].shape(2);
        job.cap_v[l] = out[1 + vi].shape(2);
        if (!donated[ki]) {
          job.copy_tasks[job.num_copy_tasks++] = {
              has_prev_kv ? &in[1 + ki] : nullptr, job.out_k[l], job.cap_k[l]};
        }
        if (!donated[vi]) {
          job.copy_tasks[job.num_copy_tasks++] = {
              has_prev_kv ? &in[1 + vi] : nullptr, job.out_v[l], job.cap_v[l]};
        }
      }

      const auto tp0 = std::chrono::steady_clock::now();
      VendorTeam::get().run(job.active, &job, run_24_layers_prefill_sme_worker);
      if (std::getenv("FORNACE_VOICE_PROF_DETAIL")) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "[PREFILL_1 T=%d off=%d] %.2f ms\n", job.T, job.offset, ms);
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("LmNativePrefillPrimitive is CPU-only");
  }
  const char* name() const override { return "LmNativePrefillSme"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const LmNativePrefillPrimitive*>(&other);
    return o && o->cache_.get() == cache_.get() && o->offset_ == offset_ && o->T_ == T_ &&
           o->has_prev_kv_ == has_prev_kv_;
  }

 private:
  std::shared_ptr<LmNativeStepCache> cache_;
  int offset_;
  int T_;
  bool has_prev_kv_;
};

class LmNativePrefillBatchPrimitive : public mx::Primitive {
 public:
  LmNativePrefillBatchPrimitive(mx::Stream stream, std::shared_ptr<LmNativeStepCache> cache,
                                   int B, std::array<int, kMaxStepBatch> offsets,
                                   std::array<int, kMaxStepBatch> Ts,
                                   std::array<bool, kMaxStepBatch> has_prev)
      : mx::Primitive(stream),
        cache_(std::move(cache)),
        B_(B),
        offsets_(offsets),
        Ts_(Ts),
        has_prev_(has_prev) {}

  void eval_cpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    outputs[0].set_data(mx::allocator::malloc(outputs[0].nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    for (int bi = 0; bi < B_; ++bi) enc.set_input_array(inputs[bi]);
    enc.set_output_array(outputs[0]);

    const int kv_total = B_ * kLmLayers * 2;
    std::vector<bool> donated(kv_total, false);
    int in_idx = B_;
    for (int bi = 0; bi < B_; ++bi) {
      const int base = bi * kLmLayers * 2;
      for (int i = 0; i < kLmLayers * 2; ++i) {
        mx::array& out_kv = outputs[1 + base + i];
        if (has_prev_[bi]) {
          const mx::array& in_kv = inputs[in_idx++];
          enc.set_input_array(in_kv);
          if (in_kv.is_donatable() && in_kv.flags().row_contiguous &&
              in_kv.shape() == out_kv.shape() && in_kv.dtype() == out_kv.dtype()) {
            out_kv.copy_shared_buffer(in_kv);
            donated[base + i] = true;
          } else {
            out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
          }
        } else {
          out_kv.set_data(mx::allocator::malloc(out_kv.nbytes()));
        }
        enc.set_output_array(out_kv);
      }
    }

    std::vector<mx::array> weak_in, weak_out;
    weak_in.reserve(inputs.size());
    weak_out.reserve(outputs.size());
    for (const auto& a : inputs) weak_in.push_back(mx::array::unsafe_weak_copy(a));
    for (const auto& a : outputs) weak_out.push_back(mx::array::unsafe_weak_copy(a));

    enc.dispatch([cache = cache_, B = B_, offsets = offsets_, Ts = Ts_, has_prev = has_prev_,
                  donated = std::move(donated), in = std::move(weak_in),
                  out = std::move(weak_out)]() mutable {
      static thread_local PrefillJob job;
      job.cache = cache.get();
      job.B = B;
      int T_tot = 0;
      for (int bi = 0; bi < B; ++bi) {
        job.clause_off[bi] = offsets[bi];
        job.clause_row0[bi] = T_tot;
        job.clause_T[bi] = Ts[bi];
        T_tot += Ts[bi];
      }
      job.T = T_tot;
      job.m16 = (T_tot + 15) / 16;
      job.offset = offsets[0];
      job.z_diff_out = reinterpret_cast<U*>(out[0].data<mx::bfloat16_t>());
      job.x_f32.resize(static_cast<size_t>(T_tot) * kH);
      job.qkv_f32.resize(static_cast<size_t>(T_tot) * kQkvOut);
      job.attn_f32.resize(static_cast<size_t>(T_tot) * kH);
      job.x_sme.assign(static_cast<size_t>(job.m16) * (kH / 4) * 64, 0);
      job.gate_f32.resize(static_cast<size_t>(T_tot) * kInter);
      job.up_f32.resize(static_cast<size_t>(T_tot) * kInter);
      job.mid_sme.assign(static_cast<size_t>(job.m16) * (kInter / 2) * 32, 0);
      job.mid_i8.assign(static_cast<size_t>(job.m16) * (kInter / 4) * 64, 0);
      job.mid_sc.resize(T_tot);
      job.out_idx.resize(static_cast<size_t>(T_tot) * 8);
      job.out_val.resize(static_cast<size_t>(T_tot) * 8);
      job.x_sc.resize(T_tot);
      job.coss_f32.resize(static_cast<size_t>(T_tot) * 32);
      job.sins_f32.resize(static_cast<size_t>(T_tot) * 32);
      job.row_clause.resize(T_tot);
      job.row_local_t.resize(T_tot);

      const float log_base = std::log(kRopeTheta) / static_cast<float>(kLmHeadDim);
      float inv_f[32];
      for (int d = 0; d < 32; ++d) inv_f[d] = std::exp(-static_cast<float>(2 * d) * log_base);

      for (int bi = 0; bi < B; ++bi) {
        const mx::array& x_arr = in[bi];
        const auto* x_base = reinterpret_cast<const U*>(x_arr.data<mx::bfloat16_t>());
        const int64_t st = x_arr.strides(1);
        const int64_t sd = x_arr.strides(2);
        const int r0 = job.clause_row0[bi];
        for (int lt = 0; lt < Ts[bi]; ++lt) {
          const int t = r0 + lt;
          job.row_clause[t] = bi;
          job.row_local_t[t] = lt;
          const U* src = x_base + static_cast<int64_t>(lt) * st;
          float* dst = job.x_f32.data() + static_cast<size_t>(t) * kH;
          for (int d = 0; d < kH; ++d) dst[d] = widen_bf16(src[static_cast<int64_t>(d) * sd]);
          const float pos = static_cast<float>(offsets[bi] + lt);
          float* cp = job.coss_f32.data() + static_cast<size_t>(t) * 32;
          float* sp = job.sins_f32.data() + static_cast<size_t>(t) * 32;
          for (int d = 0; d < 32; ++d) {
            const float th = pos * inv_f[d];
            cp[d] = std::cos(th);
            sp[d] = std::sin(th);
          }
        }
      }

      job.num_copy_tasks = 0;
      int in_idx = B;
      for (int bi = 0; bi < B; ++bi) {
        const int base = bi * kLmLayers * 2;
        for (int l = 0; l < kLmLayers; ++l) {
          mx::array& ok = out[1 + base + l];
          job.cap_k_b[bi][l] = ok.shape(2);
          job.out_k_b[bi][l] = reinterpret_cast<U*>(ok.data<mx::bfloat16_t>());
          if (has_prev[bi]) {
            const mx::array& ik = in[in_idx++];
            if (!donated[base + l]) {
              job.copy_tasks[job.num_copy_tasks++] = {&ik, job.out_k_b[bi][l], job.cap_k_b[bi][l],
                                                      offsets[bi], offsets[bi] + Ts[bi]};
            }
          } else {
            job.copy_tasks[job.num_copy_tasks++] = {nullptr, job.out_k_b[bi][l], job.cap_k_b[bi][l],
                                                    0, Ts[bi]};
          }
        }
        for (int l = 0; l < kLmLayers; ++l) {
          mx::array& ov = out[1 + base + kLmLayers + l];
          job.cap_v_b[bi][l] = ov.shape(2);
          job.out_v_b[bi][l] = reinterpret_cast<U*>(ov.data<mx::bfloat16_t>());
          if (has_prev[bi]) {
            const mx::array& iv = in[in_idx++];
            if (!donated[base + kLmLayers + l]) {
              job.copy_tasks[job.num_copy_tasks++] = {&iv, job.out_v_b[bi][l], job.cap_v_b[bi][l],
                                                      offsets[bi], offsets[bi] + Ts[bi]};
            }
          } else {
            job.copy_tasks[job.num_copy_tasks++] = {nullptr, job.out_v_b[bi][l], job.cap_v_b[bi][l],
                                                    0, Ts[bi]};
          }
        }
      }

      for (int i = 0; i < kLmLayers * 8; ++i) job.cursors[i].store(0, std::memory_order_relaxed);
      job.active = VendorTeam::get().size();
      job.bar.total = job.active;
      const auto tp0 = std::chrono::steady_clock::now();
      VendorTeam::get().run(job.active, &job, run_24_layers_prefill_sme_worker);
      if (std::getenv("FORNACE_VOICE_PROF_DETAIL")) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        std::fprintf(stderr, "[PREFILL_B B=%d T_tot=%d] %.2f ms\n", job.B, job.T, ms);
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("LmNativePrefillBatchPrimitive is CPU-only");
  }
  const char* name() const override { return "LmNativePrefillBatch"; }
  bool is_equivalent(const mx::Primitive&) const override { return false; }

 private:
  std::shared_ptr<LmNativeStepCache> cache_;
  int B_;
  std::array<int, kMaxStepBatch> offsets_;
  std::array<int, kMaxStepBatch> Ts_;
  std::array<bool, kMaxStepBatch> has_prev_;
};

}  // namespace

bool lm_native_step_cpu(std::shared_ptr<LmNativeStepCache>& state,
                           const std::vector<LmNativeLayerInput>& layers,
                           const mx::array& norm_w,
                           const mx::array& inputs_embeds,
                           KVCache& cache,
                           mx::array& out) {
  if (mx::default_device() != mx::Device::cpu) return false;
  if (layers.size() != kLmLayers) return false;
  if (inputs_embeds.dtype() != mx::bfloat16 || norm_w.dtype() != mx::bfloat16) return false;
  if (inputs_embeds.ndim() != 3 || inputs_embeds.shape(0) != 1 || inputs_embeds.shape(1) != 1 ||
      inputs_embeds.shape(2) != kH) {
    return false;
  }
  if (cache.offset < 0) return false;

  const int offset = cache.offset;
  const int need = offset + 1;
  const int step = cache.alloc_step > 0 ? cache.alloc_step : 256;

  bool has_prev_kv = (offset > 0);
  if (has_prev_kv) {
    if (cache.keys.size() != kLmLayers || cache.values.size() != kLmLayers) return false;
    for (int i = 0; i < kLmLayers; ++i) {
      const auto& k = cache.keys[i];
      const auto& v = cache.values[i];
      if (k.ndim() != 4 || v.ndim() != 4 || k.dtype() != mx::bfloat16 ||
          v.dtype() != mx::bfloat16) {
        return false;
      }
      if (k.shape(0) != 1 || k.shape(1) != kLmKvHeads || k.shape(2) < offset ||
          k.shape(3) != kLmHeadDim) {
        return false;
      }
      if (v.shape(0) != 1 || v.shape(1) != kLmKvHeads || v.shape(2) < offset ||
          v.shape(3) != kLmHeadDim) {
        return false;
      }
    }
  } else {
    if (cache.keys.size() != kLmLayers) cache.keys.assign(kLmLayers, mx::array(0.0f));
    if (cache.values.size() != kLmLayers) cache.values.assign(kLmLayers, mx::array(0.0f));
  }

  if (!state) state = make_lm_native_step_cache();
  state->ensure_ready(layers, norm_w);
  if (!state->supported) return false;

  std::vector<mx::array> inputs;
  inputs.reserve(has_prev_kv ? (1 + kLmLayers * 2) : 1);
  inputs.push_back(inputs_embeds);
  if (has_prev_kv) {
    for (int i = 0; i < kLmLayers; ++i) inputs.push_back(cache.keys[i]);
    for (int i = 0; i < kLmLayers; ++i) inputs.push_back(cache.values[i]);
  }

  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  shapes.reserve(1 + kLmLayers * 2);
  dtypes.reserve(1 + kLmLayers * 2);
  shapes.push_back({1, 1, kH});
  dtypes.push_back(mx::bfloat16);

  const int grown_cap = ((need + step - 1) / step) * step;
  for (int i = 0; i < kLmLayers; ++i) {
    int cap_k = (has_prev_kv && cache.keys[i].shape(2) >= need) ? cache.keys[i].shape(2) : grown_cap;
    shapes.push_back({1, kLmKvHeads, cap_k, kLmHeadDim});
    dtypes.push_back(mx::bfloat16);
  }
  for (int i = 0; i < kLmLayers; ++i) {
    int cap_v =
        (has_prev_kv && cache.values[i].shape(2) >= need) ? cache.values[i].shape(2) : grown_cap;
    shapes.push_back({1, kLmKvHeads, cap_v, kLmHeadDim});
    dtypes.push_back(mx::bfloat16);
  }

  auto prim = std::make_shared<LmNativeStepPrimitive>(
      mx::default_stream(mx::Device::cpu), state, offset, has_prev_kv);
  auto outs = mx::array::make_arrays(std::move(shapes), std::move(dtypes), std::move(prim),
                                     std::move(inputs));

  for (int i = 0; i < kLmLayers; ++i) {
    cache.keys[i] = std::move(outs[1 + i]);
    cache.values[i] = std::move(outs[1 + kLmLayers + i]);
  }
  cache.offset = need;
  out = std::move(outs[0]);
  return true;
}

bool lm_native_prefill_cpu(std::shared_ptr<LmNativeStepCache>& state,
                              const std::vector<LmNativeLayerInput>& layers,
                              const mx::array& norm_w,
                              const mx::array& inputs_embeds,
                              KVCache& cache,
                              mx::array& out) {
  if (!cpu_caps::has_sme2()) return false;
  if (mx::default_device() != mx::Device::cpu) return false;
  if (layers.size() != kLmLayers) return false;
  if (inputs_embeds.dtype() != mx::bfloat16 || norm_w.dtype() != mx::bfloat16) return false;
  if (inputs_embeds.ndim() != 3 || inputs_embeds.shape(0) != 1 || inputs_embeds.shape(1) < 2 ||
      inputs_embeds.shape(2) != kH) {
    return false;
  }
  if (cache.offset < 0) return false;

  if (!state) state = make_lm_native_step_cache();
  state->ensure_ready(layers, norm_w);
  if (const char* e = std::getenv("FORNACE_VOICE_PREFILL_SME"); e && *e && std::atoi(e) == 0) return false;
  if (!state->supported || !state->q8_mode) return false;

  const int offset = cache.offset;
  const int T = inputs_embeds.shape(1);
  const int need = offset + T;
  const int step = cache.alloc_step > 0 ? cache.alloc_step : 256;
  const bool has_prev_kv = (offset > 0);
  if (has_prev_kv) {
    if (cache.keys.size() != kLmLayers || cache.values.size() != kLmLayers) return false;
    for (int i = 0; i < kLmLayers; ++i) {
      const auto& k = cache.keys[i];
      const auto& v = cache.values[i];
      if (k.ndim() != 4 || v.ndim() != 4 || k.dtype() != mx::bfloat16 ||
          v.dtype() != mx::bfloat16) return false;
      if (k.shape(0) != 1 || k.shape(1) != kLmKvHeads || k.shape(2) < offset ||
          k.shape(3) != kLmHeadDim) return false;
      if (v.shape(0) != 1 || v.shape(1) != kLmKvHeads || v.shape(2) < offset ||
          v.shape(3) != kLmHeadDim) return false;
    }
  } else {
    if (cache.keys.size() != kLmLayers) cache.keys.assign(kLmLayers, mx::array(0.0f));
    if (cache.values.size() != kLmLayers) cache.values.assign(kLmLayers, mx::array(0.0f));
  }

  std::vector<mx::array> inputs;
  inputs.reserve(has_prev_kv ? (1 + kLmLayers * 2) : 1);
  inputs.push_back(inputs_embeds);
  if (has_prev_kv) {
    for (int i = 0; i < kLmLayers; ++i) inputs.push_back(cache.keys[i]);
    for (int i = 0; i < kLmLayers; ++i) inputs.push_back(cache.values[i]);
  }

  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  shapes.reserve(1 + kLmLayers * 2);
  dtypes.reserve(1 + kLmLayers * 2);
  shapes.push_back({1, 1, kH});
  dtypes.push_back(mx::bfloat16);

  const int grown_cap = ((need + step - 1) / step) * step;
  for (int i = 0; i < kLmLayers; ++i) {
    int cap_k = (has_prev_kv && cache.keys[i].shape(2) >= need) ? cache.keys[i].shape(2) : grown_cap;
    shapes.push_back({1, kLmKvHeads, cap_k, kLmHeadDim});
    dtypes.push_back(mx::bfloat16);
  }
  for (int i = 0; i < kLmLayers; ++i) {
    int cap_v = (has_prev_kv && cache.values[i].shape(2) >= need) ? cache.values[i].shape(2) : grown_cap;
    shapes.push_back({1, kLmKvHeads, cap_v, kLmHeadDim});
    dtypes.push_back(mx::bfloat16);
  }

  auto prim = std::make_shared<LmNativePrefillPrimitive>(
      mx::default_stream(mx::Device::cpu), state, offset, T, has_prev_kv);
  auto outs = mx::array::make_arrays(std::move(shapes), std::move(dtypes), std::move(prim),
                                     std::move(inputs));
  for (int i = 0; i < kLmLayers; ++i) {
    cache.keys[i] = std::move(outs[1 + i]);
    cache.values[i] = std::move(outs[1 + kLmLayers + i]);
  }
  cache.offset = need;
  out = std::move(outs[0]);
  return true;
}


bool lm_native_step_batch_cpu(std::shared_ptr<LmNativeStepCache>& state,
                                 const std::vector<LmNativeLayerInput>& layers,
                                 const mx::array& norm_w,
                                 const mx::array& inputs_embeds,
                                 std::vector<KVCache*>& caches,
                                 mx::array& out) {
  const int B = static_cast<int>(caches.size());
  if (B < 2 || B > kMaxStepBatch) return false;
  if (mx::default_device() != mx::Device::cpu) return false;
  if (layers.size() != kLmLayers) return false;
  if (inputs_embeds.dtype() != mx::bfloat16 || norm_w.dtype() != mx::bfloat16) return false;
  if (inputs_embeds.ndim() != 3 || inputs_embeds.shape(0) != B || inputs_embeds.shape(1) != 1 ||
      inputs_embeds.shape(2) != kH) {
    return false;
  }
  if (!state) state = make_lm_native_step_cache();
  state->ensure_ready(layers, norm_w);
  if (!state->supported || !state->q8_mode) return false;

  std::array<int, kMaxStepBatch> offsets{};
  std::vector<mx::array> inputs;
  inputs.reserve(1 + static_cast<size_t>(B) * kLmLayers * 2);
  inputs.push_back(inputs_embeds);

  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  shapes.reserve(1 + static_cast<size_t>(B) * kLmLayers * 2);
  dtypes.reserve(1 + static_cast<size_t>(B) * kLmLayers * 2);
  shapes.push_back({B, 1, kH});
  dtypes.push_back(mx::bfloat16);

  for (int bi = 0; bi < B; ++bi) {
    const auto& cache = *caches[bi];
    if (cache.offset <= 0 || cache.keys.size() != kLmLayers ||
        cache.values.size() != kLmLayers) {
      return false;
    }
    offsets[bi] = cache.offset;
    const int need = cache.offset + 1;
    const int step = cache.alloc_step > 0 ? cache.alloc_step : 256;
    const int grown_cap = ((need + step - 1) / step) * step;
    for (int l = 0; l < kLmLayers; ++l) {
      const auto& k = cache.keys[l];
      if (k.ndim() != 4 || k.dtype() != mx::bfloat16 || k.shape(0) != 1 ||
          k.shape(1) != kLmKvHeads || k.shape(2) < cache.offset || k.shape(3) != kLmHeadDim) {
        return false;
      }
      inputs.push_back(k);
      shapes.push_back({1, kLmKvHeads, (k.shape(2) >= need) ? k.shape(2) : grown_cap, kLmHeadDim});
      dtypes.push_back(mx::bfloat16);
    }
    for (int l = 0; l < kLmLayers; ++l) {
      const auto& v = cache.values[l];
      if (v.ndim() != 4 || v.dtype() != mx::bfloat16 || v.shape(0) != 1 ||
          v.shape(1) != kLmKvHeads || v.shape(2) < cache.offset || v.shape(3) != kLmHeadDim) {
        return false;
      }
      inputs.push_back(v);
      shapes.push_back({1, kLmKvHeads, (v.shape(2) >= need) ? v.shape(2) : grown_cap, kLmHeadDim});
      dtypes.push_back(mx::bfloat16);
    }
  }

  auto prim = std::make_shared<LmNativeStepBatchPrimitive>(
      mx::default_stream(mx::Device::cpu), state, B, offsets);
  auto outs = mx::array::make_arrays(std::move(shapes), std::move(dtypes), std::move(prim),
                                     std::move(inputs));
  for (int bi = 0; bi < B; ++bi) {
    const int base = bi * kLmLayers * 2;
    for (int l = 0; l < kLmLayers; ++l) {
      caches[bi]->keys[l] = std::move(outs[1 + base + l]);
      caches[bi]->values[l] = std::move(outs[1 + base + kLmLayers + l]);
    }
    caches[bi]->offset = offsets[bi] + 1;
  }
  out = std::move(outs[0]);
  return true;
}

bool lm_native_prefill_batch_cpu(std::shared_ptr<LmNativeStepCache>& state,
                                    const std::vector<LmNativeLayerInput>& layers,
                                    const mx::array& norm_w,
                                    const std::vector<mx::array>& inputs_embeds,
                                    std::vector<KVCache*>& caches,
                                    mx::array& out) {
  if (!cpu_caps::has_sme2()) return false;
  const int B = static_cast<int>(caches.size());
  if (B < 2 || B > kMaxStepBatch || static_cast<int>(inputs_embeds.size()) != B) return false;
  if (mx::default_device() != mx::Device::cpu) return false;
  if (layers.size() != kLmLayers || norm_w.dtype() != mx::bfloat16) return false;
  if (!state) state = make_lm_native_step_cache();
  state->ensure_ready(layers, norm_w);
  if (const char* e = std::getenv("FORNACE_VOICE_PREFILL_SME"); e && *e && std::atoi(e) == 0) return false;
  if (!state->supported || !state->q8_mode) return false;

  std::array<int, kMaxStepBatch> offsets{};
  std::array<int, kMaxStepBatch> Ts{};
  std::array<bool, kMaxStepBatch> has_prev{};
  std::vector<mx::array> inputs;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  shapes.push_back({B, 1, kH});
  dtypes.push_back(mx::bfloat16);

  for (int bi = 0; bi < B; ++bi) {
    const auto& emb = inputs_embeds[bi];
    if (emb.dtype() != mx::bfloat16 || emb.ndim() != 3 || emb.shape(0) != 1 || emb.shape(1) < 2 ||
        emb.shape(2) != kH) {
      return false;
    }
    inputs.push_back(emb);
    Ts[bi] = emb.shape(1);
    offsets[bi] = caches[bi]->offset;
    has_prev[bi] = (offsets[bi] > 0);
  }
  for (int bi = 0; bi < B; ++bi) {
    auto& cache = *caches[bi];
    const int need = offsets[bi] + Ts[bi];
    const int step = cache.alloc_step > 0 ? cache.alloc_step : 256;
    const int grown_cap = ((need + step - 1) / step) * step;
    if (has_prev[bi]) {
      if (cache.keys.size() != kLmLayers || cache.values.size() != kLmLayers) return false;
      for (int l = 0; l < kLmLayers; ++l) {
        const auto& k = cache.keys[l];
        if (k.ndim() != 4 || k.dtype() != mx::bfloat16 || k.shape(0) != 1 ||
            k.shape(1) != kLmKvHeads || k.shape(2) < offsets[bi] || k.shape(3) != kLmHeadDim) {
          return false;
        }
        inputs.push_back(k);
        shapes.push_back({1, kLmKvHeads, (k.shape(2) >= need) ? k.shape(2) : grown_cap, kLmHeadDim});
        dtypes.push_back(mx::bfloat16);
      }
      for (int l = 0; l < kLmLayers; ++l) {
        const auto& v = cache.values[l];
        if (v.ndim() != 4 || v.dtype() != mx::bfloat16 || v.shape(0) != 1 ||
            v.shape(1) != kLmKvHeads || v.shape(2) < offsets[bi] || v.shape(3) != kLmHeadDim) {
          return false;
        }
        inputs.push_back(v);
        shapes.push_back({1, kLmKvHeads, (v.shape(2) >= need) ? v.shape(2) : grown_cap, kLmHeadDim});
        dtypes.push_back(mx::bfloat16);
      }
    } else {
      if (cache.keys.size() != kLmLayers) cache.keys.assign(kLmLayers, mx::array(0.0f));
      if (cache.values.size() != kLmLayers) cache.values.assign(kLmLayers, mx::array(0.0f));
      for (int l = 0; l < kLmLayers * 2; ++l) {
        shapes.push_back({1, kLmKvHeads, grown_cap, kLmHeadDim});
        dtypes.push_back(mx::bfloat16);
      }
    }
  }

  auto prim = std::make_shared<LmNativePrefillBatchPrimitive>(
      mx::default_stream(mx::Device::cpu), state, B, offsets, Ts, has_prev);
  auto outs = mx::array::make_arrays(std::move(shapes), std::move(dtypes), std::move(prim),
                                     std::move(inputs));
  for (int bi = 0; bi < B; ++bi) {
    const int base = bi * kLmLayers * 2;
    for (int l = 0; l < kLmLayers; ++l) {
      caches[bi]->keys[l] = std::move(outs[1 + base + l]);
      caches[bi]->values[l] = std::move(outs[1 + base + kLmLayers + l]);
    }
    caches[bi]->offset = offsets[bi] + Ts[bi];
  }
  out = std::move(outs[0]);
  return true;
}

#pragma clang diagnostic pop

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
