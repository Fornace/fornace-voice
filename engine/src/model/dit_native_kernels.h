#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <simd/math.h>
#include <simd/vector.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "model/cpu_caps.h"
#include "model/quant_sdot.h"
#include "model/sme_dispatch.h"

namespace fornace_voice {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace dit_native {

inline constexpr int kH = 1024;
inline constexpr int kQkv = 3072;
inline constexpr int kFF = 4096;
inline constexpr int kHeads = 16;
inline constexpr int kHeadDim = 64;
inline constexpr int kMaxRows = 3;
inline constexpr float kRmsEps = 1.0e-6f;
inline constexpr float kAttnScale = 0.125f;
inline constexpr float kGeluScale = 0.7978845608028654f;

inline float widen_bf16(uint16_t x) {
  return std::bit_cast<float>(static_cast<uint32_t>(x) << 16);
}

inline uint16_t narrow_bf16(float x) {
  if (std::isnan(x)) return 0x7FC0u;
  uint32_t u = std::bit_cast<uint32_t>(x);
  u += ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<uint16_t>(u >> 16);
}

#pragma clang fp contract(off)
inline uint16_t bf16_add(uint16_t a, uint16_t b) {
  return narrow_bf16(widen_bf16(a) + widen_bf16(b));
}
inline uint16_t bf16_sub(uint16_t a, uint16_t b) {
  return narrow_bf16(widen_bf16(a) - widen_bf16(b));
}
inline uint16_t bf16_mul(uint16_t a, uint16_t b) {
  return narrow_bf16(widen_bf16(a) * widen_bf16(b));
}
inline float f32_add_exact(float a, float b) { return a + b; }
inline float f32_mul_exact(float a, float b) { return a * b; }
#pragma clang fp contract(on)

// Exact MLX CPU FP32 RMSNorm (8-lane simd::reduce_add, matches mx::fast::rms_norm)
#pragma clang fp contract(off)
inline void exact_rms_norm_f32_row(const float* src, const float* w_f32, float* dst) {
  simd_float8 acc = 0.0f;
  for (int i = 0; i < kH; i += 8) {
    simd_float8 v;
    std::memcpy(&v, src + i, sizeof(v));
    acc += v * v;
  }
  const float sum = simd::reduce_add(acc);
  const float inv = 1.0f / std::sqrt(sum * (1.0f / static_cast<float>(kH)) + kRmsEps);
  const simd_float8 vinv(inv);
  for (int i = 0; i < kH; i += 8) {
    simd_float8 v, w;
    std::memcpy(&v, src + i, sizeof(v));
    std::memcpy(&w, w_f32 + i, sizeof(w));
    simd_float8 y = (v * vinv) * w;
    std::memcpy(dst + i, &y, sizeof(y));
  }
}

// Exact MLX CPU BF16 RMSNorm (FP32 variance -> narrow to BF16 -> BF16 mul weight)
inline void exact_rms_norm_bf16_row(const uint16_t* src, const uint16_t* w_bf16, uint16_t* dst) {
  simd_float8 acc = 0.0f;
  for (int i = 0; i < kH; i += 8) {
    simd_float8 v;
    for (int l = 0; l < 8; ++l) v[l] = widen_bf16(src[i + l]);
    acc += v * v;
  }
  const float sum = simd::reduce_add(acc);
  const float inv = 1.0f / std::sqrt(sum * (1.0f / static_cast<float>(kH)) + kRmsEps);
  for (int i = 0; i < kH; ++i) {
    dst[i] = bf16_mul(narrow_bf16(widen_bf16(src[i]) * inv), w_bf16[i]);
  }
}

inline void exact_gelu_f32_compiled_slice(const float* src, float* dst, int len) {
  for (int i = 0; i < len; ++i) {
    const float x = src[i];
    const float x3 = (x * x) * x;
    const float inner = kGeluScale * (x + 0.044715f * x3);
    dst[i] = (0.5f * x) * (1.0f + std::tanh(inner));
  }
}

inline void exact_gelu_f32_eager_slice(const float* src, float* dst, int len) {
  int i = 0;
  for (; i + 8 <= len; i += 8) {
    ::simd::float8 x;
    std::memcpy(&x, src + i, sizeof(x));
    ::simd::float8 x3 = (x * x) * x;
    ::simd::float8 y = (0.5f * x) * (1.0f + ::simd::tanh(kGeluScale * (x + 0.044715f * x3)));
    std::memcpy(dst + i, &y, sizeof(y));
  }
  for (; i < len; ++i) {
    const float x = src[i];
    const float x3 = (x * x) * x;
    const float inner = kGeluScale * (x + 0.044715f * x3);
    dst[i] = (0.5f * x) * (1.0f + std::tanh(inner));
  }
}

// Exact gelu_tanh on BF16 input: x3 = bf16(bf16(x*x)*x), then FP32 tanh-GELU!
inline void exact_gelu_bf16_to_f32_slice(const uint16_t* src, float* dst, int len, bool compiled) {
  if (compiled) {
    for (int i = 0; i < len; ++i) {
      const uint16_t xb = src[i];
      const uint16_t x3b = bf16_mul(bf16_mul(xb, xb), xb);
      const float x = widen_bf16(xb);
      const float x3 = widen_bf16(x3b);
      const float inner = kGeluScale * (x + 0.044715f * x3);
      dst[i] = (0.5f * x) * (1.0f + std::tanh(inner));
    }
  } else {
    int i = 0;
    for (; i + 8 <= len; i += 8) {
      ::simd::float8 x, x3;
      for (int l = 0; l < 8; ++l) {
        const uint16_t xb = src[i + l];
        x[l] = widen_bf16(xb);
        x3[l] = widen_bf16(bf16_mul(bf16_mul(xb, xb), xb));
      }
      ::simd::float8 y = (0.5f * x) * (1.0f + ::simd::tanh(kGeluScale * (x + 0.044715f * x3)));
      std::memcpy(dst + i, &y, sizeof(y));
    }
    for (; i < len; ++i) {
      const uint16_t xb = src[i];
      const float x = widen_bf16(xb);
      const float x3 = widen_bf16(bf16_mul(bf16_mul(xb, xb), xb));
      const float inner = kGeluScale * (x + 0.044715f * x3);
      dst[i] = (0.5f * x) * (1.0f + std::tanh(inner));
    }
  }
}
#pragma clang fp contract(on)

// Cache-line-separated reusable spin barrier for active VendorTeam workers.
struct SpinBarrier {
  alignas(128) std::atomic<size_t> arrived{0};
  alignas(128) std::atomic<uint64_t> phase{0};
  size_t total = 1;

  void wait(uint64_t& local_phase) {
    if (total <= 1) return;
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      arrived.store(0, std::memory_order_relaxed);
      phase.store(local_phase + 1, std::memory_order_release);
    } else {
      while (phase.load(std::memory_order_acquire) == local_phase) {
        __builtin_arm_yield();
      }
    }
    ++local_phase;
  }
};

enum class NeonEpilogue {
  Store,
  AddInPlace,
  AddFromBf16,
  GeluCompiled,
  GeluEager,
};

// Bit-exact K-order NEON 16-column FP32 GEMM over immutable [N/16, K, 16] BF16
// panels. Accumulates bias[col..col+16) + sum_{a=0..K-1} x[r,a] * W[a,col]
// using vfmaq_laneq_f32 (0 bit diffs vs ordered_fmopa64 / ordered_sme2_vg1x4).
template <int M, NeonEpilogue Ep>
inline void ordered_neon16_tile(const float* x0, const float* x1, const float* x2,
                                const uint16_t* w, const float* bias, float* y,
                                const uint16_t* res_bf16, int n, int k, int col) {
  float32x4_t a00 = vld1q_f32(bias + col);
  float32x4_t a01 = vld1q_f32(bias + col + 4);
  float32x4_t a02 = vld1q_f32(bias + col + 8);
  float32x4_t a03 = vld1q_f32(bias + col + 12);
  float32x4_t a10 = a00, a11 = a01, a12 = a02, a13 = a03;
  float32x4_t a20 = a00, a21 = a01, a22 = a02, a23 = a03;

  int a = 0;
  for (; a + 4 <= k; a += 4) {
    float32x4_t xv0 = vld1q_f32(x0 + a);
    float32x4_t xv1 = vdupq_n_f32(0.0f);
    float32x4_t xv2 = vdupq_n_f32(0.0f);
    if constexpr (M >= 2) xv1 = vld1q_f32(x1 + a);
    if constexpr (M >= 3) xv2 = vld1q_f32(x2 + a);
#define FORNACE_VOICE_NEON16_STEP(L)                                                        \
  do {                                                                             \
    uint16x8_t w0 = vld1q_u16(w);                                                  \
    uint16x8_t w1 = vld1q_u16(w + 8);                                              \
    w += 16;                                                                       \
    float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16));     \
    float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16));    \
    float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16));     \
    float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16));    \
    a00 = vfmaq_laneq_f32(a00, f0, xv0, L);                                        \
    a01 = vfmaq_laneq_f32(a01, f1, xv0, L);                                        \
    a02 = vfmaq_laneq_f32(a02, f2, xv0, L);                                        \
    a03 = vfmaq_laneq_f32(a03, f3, xv0, L);                                        \
    if constexpr (M >= 2) {                                                        \
      a10 = vfmaq_laneq_f32(a10, f0, xv1, L);                                      \
      a11 = vfmaq_laneq_f32(a11, f1, xv1, L);                                      \
      a12 = vfmaq_laneq_f32(a12, f2, xv1, L);                                      \
      a13 = vfmaq_laneq_f32(a13, f3, xv1, L);                                      \
    }                                                                              \
    if constexpr (M >= 3) {                                                        \
      a20 = vfmaq_laneq_f32(a20, f0, xv2, L);                                      \
      a21 = vfmaq_laneq_f32(a21, f1, xv2, L);                                      \
      a22 = vfmaq_laneq_f32(a22, f2, xv2, L);                                      \
      a23 = vfmaq_laneq_f32(a23, f3, xv2, L);                                      \
    }                                                                              \
  } while (0)
    FORNACE_VOICE_NEON16_STEP(0);
    FORNACE_VOICE_NEON16_STEP(1);
    FORNACE_VOICE_NEON16_STEP(2);
    FORNACE_VOICE_NEON16_STEP(3);
#undef FORNACE_VOICE_NEON16_STEP
  }
  for (; a < k; ++a) {
    uint16x8_t w0 = vld1q_u16(w);
    uint16x8_t w1 = vld1q_u16(w + 8);
    w += 16;
    float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16));
    float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w0), 16));
    float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16));
    float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w1), 16));
    const float s0 = x0[a];
    a00 = vfmaq_n_f32(a00, f0, s0);
    a01 = vfmaq_n_f32(a01, f1, s0);
    a02 = vfmaq_n_f32(a02, f2, s0);
    a03 = vfmaq_n_f32(a03, f3, s0);
    if constexpr (M >= 2) {
      const float s1 = x1[a];
      a10 = vfmaq_n_f32(a10, f0, s1);
      a11 = vfmaq_n_f32(a11, f1, s1);
      a12 = vfmaq_n_f32(a12, f2, s1);
      a13 = vfmaq_n_f32(a13, f3, s1);
    }
    if constexpr (M >= 3) {
      const float s2 = x2[a];
      a20 = vfmaq_n_f32(a20, f0, s2);
      a21 = vfmaq_n_f32(a21, f1, s2);
      a22 = vfmaq_n_f32(a22, f2, s2);
      a23 = vfmaq_n_f32(a23, f3, s2);
    }
  }

  auto finish_row = [&](int r, float32x4_t v0, float32x4_t v1, float32x4_t v2, float32x4_t v3) {
    float* dst = y + static_cast<size_t>(r) * n + col;
    if constexpr (Ep == NeonEpilogue::Store) {
      vst1q_f32(dst, v0);
      vst1q_f32(dst + 4, v1);
      vst1q_f32(dst + 8, v2);
      vst1q_f32(dst + 12, v3);
    } else if constexpr (Ep == NeonEpilogue::AddInPlace) {
      vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), v0));
      vst1q_f32(dst + 4, vaddq_f32(vld1q_f32(dst + 4), v1));
      vst1q_f32(dst + 8, vaddq_f32(vld1q_f32(dst + 8), v2));
      vst1q_f32(dst + 12, vaddq_f32(vld1q_f32(dst + 12), v3));
    } else if constexpr (Ep == NeonEpilogue::AddFromBf16) {
      const uint16_t* rsrc = res_bf16 + static_cast<size_t>(r) * n + col;
      uint16x8_t r0 = vld1q_u16(rsrc);
      uint16x8_t r1 = vld1q_u16(rsrc + 8);
      vst1q_f32(dst, vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r0), 16)), v0));
      vst1q_f32(dst + 4, vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r0), 16)), v1));
      vst1q_f32(dst + 8, vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(r1), 16)), v2));
      vst1q_f32(dst + 12, vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(r1), 16)), v3));
    } else if constexpr (Ep == NeonEpilogue::GeluCompiled) {
      float tmp[16];
      vst1q_f32(tmp, v0);
      vst1q_f32(tmp + 4, v1);
      vst1q_f32(tmp + 8, v2);
      vst1q_f32(tmp + 12, v3);
      exact_gelu_f32_compiled_slice(tmp, dst, 16);
    } else {
      float tmp[16];
      vst1q_f32(tmp, v0);
      vst1q_f32(tmp + 4, v1);
      vst1q_f32(tmp + 8, v2);
      vst1q_f32(tmp + 12, v3);
      exact_gelu_f32_eager_slice(tmp, dst, 16);
    }
  };
  finish_row(0, a00, a01, a02, a03);
  if constexpr (M >= 2) finish_row(1, a10, a11, a12, a13);
  if constexpr (M >= 3) finish_row(2, a20, a21, a22, a23);
}

template <NeonEpilogue Ep>
inline void ordered_neon16_dyn(const float* x, const uint16_t* packed16, const float* bias,
                               float* y, int m, int n, int k, std::atomic<int>& cursor,
                               int total_tiles, const uint16_t* res_bf16 = nullptr) {
  const float* x0 = x;
  const float* x1 = x + k;
  const float* x2 = x + 2 * k;
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= total_tiles) break;
    const uint16_t* w = packed16 + static_cast<size_t>(tile) * static_cast<size_t>(k) * 16;
    const int col = tile * 16;
    if (m == 1) {
      ordered_neon16_tile<1, Ep>(x0, x1, x2, w, bias, y, res_bf16, n, k, col);
    } else if (m == 2) {
      ordered_neon16_tile<2, Ep>(x0, x1, x2, w, bias, y, res_bf16, n, k, col);
    } else {
      ordered_neon16_tile<3, Ep>(x0, x1, x2, w, bias, y, res_bf16, n, k, col);
    }
  }
}

// Block 7 QKV with proven dead-Q pruning:
// Tiles 0..63 (Q, cols 0..1023) only compute `live_row` (1 row, exact K-order FMA).
// Tiles 64..191 (K, V, cols 1024..3071) compute all `m` rows for exact bidirectional attention.
inline void ordered_neon16_qkv_pruned_dyn(const float* x, const uint16_t* packed16,
                                          const float* bias, float* qkv, int m, int live_row,
                                          std::atomic<int>& cursor) {
  const float* x0 = x;
  const float* x1 = x + kH;
  const float* x2 = x + 2 * kH;
  const float* x_live = x + static_cast<size_t>(live_row) * kH;
  float* qkv_live = qkv + static_cast<size_t>(live_row) * kQkv;
  constexpr int kTotalTiles = kQkv / 16;  // 192
  constexpr int kQTiles = kH / 16;        // 64
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kTotalTiles) break;
    const uint16_t* w = packed16 + static_cast<size_t>(tile) * static_cast<size_t>(kH) * 16;
    const int col = tile * 16;
    if (tile < kQTiles) {
      ordered_neon16_tile<1, NeonEpilogue::Store>(x_live, x_live, x_live, w, bias, qkv_live,
                                                  nullptr, kQkv, kH, col);
    } else if (m == 2) {
      ordered_neon16_tile<2, NeonEpilogue::Store>(x0, x1, x2, w, bias, qkv, nullptr, kQkv, kH,
                                                  col);
    } else {
      ordered_neon16_tile<3, NeonEpilogue::Store>(x0, x1, x2, w, bias, qkv, nullptr, kQkv, kH,
                                                  col);
    }
  }
}

inline BNNSNDArrayDescriptor bf16_matrix_desc(size_t rows, size_t cols, const void* ptr = nullptr) {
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

// Reusable 32-column-aligned sharded BNNS BF16 projection bound once per
// (weight, M). Preserves exact Apple BNNS single-call BF16 addmm semantics
// (0 diffs verified on M=1,2,3 across all DiT/Flow shapes) while executing
// inside the active VendorTeam with zero filter create/destroy overhead.
struct DitBnnsProj {
  struct Shard {
    int off = 0;
    int len = 0;
    BNNSFilter filter = nullptr;
  };
  int m = 0;
  int k = 0;
  int n = 0;
  std::vector<Shard> shards;

  DitBnnsProj() = default;
  DitBnnsProj(const DitBnnsProj&) = delete;
  DitBnnsProj& operator=(const DitBnnsProj&) = delete;
  DitBnnsProj(DitBnnsProj&& o) noexcept : m(o.m), k(o.k), n(o.n), shards(std::move(o.shards)) {
    o.m = o.k = o.n = 0;
  }
  DitBnnsProj& operator=(DitBnnsProj&& o) noexcept {
    if (this != &o) {
      clear();
      m = o.m;
      k = o.k;
      n = o.n;
      shards = std::move(o.shards);
      o.m = o.k = o.n = 0;
    }
    return *this;
  }
  ~DitBnnsProj() { clear(); }

  void clear() {
    for (auto& s : shards) {
      if (s.filter) BNNSFilterDestroy(s.filter);
    }
    shards.clear();
    m = k = n = 0;
  }

  void init(const uint16_t* w_nk, int rows, int in_k, int out_n, size_t max_shards) {
    clear();
    m = rows;
    k = in_k;
    n = out_n;
    const int units = (out_n + 31) / 32;
    const size_t ns = std::max<size_t>(1, std::min<size_t>(max_shards, static_cast<size_t>(units)));
    shards.resize(ns);
    BNNSLayerParametersBroadcastMatMul p{};
    p.alpha = 1.0f;
    p.beta = 1.0f;
    p.b_is_weights = true;
    p.transB = true;
    p.iA_desc = bf16_matrix_desc(static_cast<size_t>(rows), static_cast<size_t>(in_k));
    BNNSFilterParameters opt{};
    opt.flags = BNNSFlagsUseClientPtr;
    opt.n_threads = 1;
    for (size_t s = 0; s < ns; ++s) {
      const int a = static_cast<int>((static_cast<size_t>(units) * s / ns) * 32);
      const int e = std::min(out_n, static_cast<int>((static_cast<size_t>(units) * (s + 1) / ns) * 32));
      shards[s].off = a;
      shards[s].len = e - a;
      p.iB_desc = bf16_matrix_desc(static_cast<size_t>(shards[s].len), static_cast<size_t>(in_k),
                                   w_nk + static_cast<size_t>(a) * static_cast<size_t>(in_k));
      p.o_desc = bf16_matrix_desc(static_cast<size_t>(rows), static_cast<size_t>(shards[s].len));
      shards[s].filter = BNNSFilterCreateLayerBroadcastMatMul(&p, &opt);
      if (!shards[s].filter) {
        clear();
        throw std::runtime_error("DitBnnsProj: BNNSFilterCreateLayerBroadcastMatMul failed");
      }
    }
  }

  // Run all shards claimed by `tid` (strided if active < shards.size()).
  bool apply_worker(size_t tid, size_t active, const uint16_t* x, const uint16_t* bias,
                    uint16_t* y, uint16_t* scratch) const {
    for (size_t s = tid; s < shards.size(); s += active) {
      const auto& sh = shards[s];
      uint16_t* dst = scratch + static_cast<size_t>(sh.off) * static_cast<size_t>(m);
      for (int r = 0; r < m; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * sh.len, bias + sh.off,
                    static_cast<size_t>(sh.len) * 2);
      }
      if (BNNSFilterApply(sh.filter, x, dst) != 0) return false;
      if (m == 1) {
        std::memcpy(y + sh.off, dst, static_cast<size_t>(sh.len) * 2);
      } else {
        for (int r = 0; r < m; ++r) {
          std::memcpy(y + static_cast<size_t>(r) * n + sh.off,
                      dst + static_cast<size_t>(r) * sh.len,
                      static_cast<size_t>(sh.len) * 2);
        }
      }
    }
    return true;
  }

  // Residual-add variant: y[r, col] = bf16_add(y[r, col], bnns_out[r, col]).
  bool apply_worker_add_inplace(size_t tid, size_t active, const uint16_t* x, const uint16_t* bias,
                                uint16_t* y, uint16_t* scratch) const {
    for (size_t s = tid; s < shards.size(); s += active) {
      const auto& sh = shards[s];
      uint16_t* dst = scratch + static_cast<size_t>(sh.off) * static_cast<size_t>(m);
      for (int r = 0; r < m; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * sh.len, bias + sh.off,
                    static_cast<size_t>(sh.len) * 2);
      }
      if (BNNSFilterApply(sh.filter, x, dst) != 0) return false;
      for (int r = 0; r < m; ++r) {
        uint16_t* yr = y + static_cast<size_t>(r) * n + sh.off;
        const uint16_t* dr = dst + static_cast<size_t>(r) * sh.len;
        for (int i = 0; i < sh.len; ++i) {
          yr[i] = bf16_add(yr[i], dr[i]);
        }
      }
    }
    return true;
  }

  // Fused FF0 -> FP32 GELU variant for Block 0 BF16 -> FP32 transition!
  bool apply_worker_gelu_f32(size_t tid, size_t active, const uint16_t* x, const uint16_t* bias,
                             float* y_f32, uint16_t* scratch, bool compiled) const {
    for (size_t s = tid; s < shards.size(); s += active) {
      const auto& sh = shards[s];
      uint16_t* dst = scratch + static_cast<size_t>(sh.off) * static_cast<size_t>(m);
      for (int r = 0; r < m; ++r) {
        std::memcpy(dst + static_cast<size_t>(r) * sh.len, bias + sh.off,
                    static_cast<size_t>(sh.len) * 2);
      }
      if (BNNSFilterApply(sh.filter, x, dst) != 0) return false;
      for (int r = 0; r < m; ++r) {
        exact_gelu_bf16_to_f32_slice(dst + static_cast<size_t>(r) * sh.len,
                                     y_f32 + static_cast<size_t>(r) * n + sh.off, sh.len, compiled);
      }
    }
    return true;
  }
};

// Reusable BNNS filters for BF16 Block 0 SDPA (M in {2, 3}, 16 heads).
struct DitBf16SdpaFilters {
  BNNSFilter qk = nullptr;  // [M, 64] @ [M, 64]^T -> [M, M]
  BNNSFilter pv = nullptr;  // [M, M] @ [M, 64] -> [M, 64]
  int m = 0;

  DitBf16SdpaFilters() = default;
  DitBf16SdpaFilters(const DitBf16SdpaFilters&) = delete;
  DitBf16SdpaFilters& operator=(const DitBf16SdpaFilters&) = delete;
  ~DitBf16SdpaFilters() { clear(); }

  void clear() {
    if (qk) {
      BNNSFilterDestroy(qk);
      qk = nullptr;
    }
    if (pv) {
      BNNSFilterDestroy(pv);
      pv = nullptr;
    }
    m = 0;
  }

  void init(int rows) {
    if (m == rows && qk && pv) return;
    clear();
    m = rows;
    BNNSFilterParameters opt{};
    opt.flags = BNNSFlagsUseClientPtr;
    opt.n_threads = 1;
    BNNSLayerParametersBroadcastMatMul p1{};
    p1.alpha = 1.0f;
    p1.beta = 0.0f;
    p1.transB = true;
    p1.iA_desc = bf16_matrix_desc(static_cast<size_t>(rows), kHeadDim);
    p1.iB_desc = bf16_matrix_desc(static_cast<size_t>(rows), kHeadDim);
    p1.o_desc = bf16_matrix_desc(static_cast<size_t>(rows), static_cast<size_t>(rows));
    qk = BNNSFilterCreateLayerBroadcastMatMul(&p1, &opt);

    BNNSLayerParametersBroadcastMatMul p2{};
    p2.alpha = 1.0f;
    p2.beta = 0.0f;
    p2.transB = false;
    p2.iA_desc = bf16_matrix_desc(static_cast<size_t>(rows), static_cast<size_t>(rows));
    p2.iB_desc = bf16_matrix_desc(static_cast<size_t>(rows), kHeadDim);
    p2.o_desc = bf16_matrix_desc(static_cast<size_t>(rows), kHeadDim);
    pv = BNNSFilterCreateLayerBroadcastMatMul(&p2, &opt);
    if (!qk || !pv) {
      clear();
      throw std::runtime_error("DitBf16SdpaFilters: BNNSFilterCreateLayerBroadcastMatMul failed");
    }
  }
};

// Exact BF16 traditional RoPE + SDPA across 16 heads (matches MLX 0.32.4 CPU bit-for-bit).
inline bool exact_rope_sdpa_bf16_heads(const uint16_t* qkv, const uint16_t* rcos_bf16,
                                       const uint16_t* rsin_bf16, const DitBf16SdpaFilters& sdpa,
                                       uint16_t* attn_out, int m, std::atomic<int>& head_cursor) {
  const uint16_t scale_bf16 = narrow_bf16(kAttnScale);
  for (;;) {
    const int h = head_cursor.fetch_add(1, std::memory_order_relaxed);
    if (h >= kHeads) break;
    uint16_t q_rot[kMaxRows * kHeadDim];
    uint16_t k_rot[kMaxRows * kHeadDim];
    uint16_t v_buf[kMaxRows * kHeadDim];
    for (int t = 0; t < m; ++t) {
      const uint16_t* qsrc = qkv + t * kQkv + h * kHeadDim;
      const uint16_t* ksrc = qkv + t * kQkv + kH + h * kHeadDim;
      const uint16_t* vsrc = qkv + t * kQkv + 2 * kH + h * kHeadDim;
      uint16_t* qdst = q_rot + t * kHeadDim;
      uint16_t* kdst = k_rot + t * kHeadDim;
      std::memcpy(v_buf + t * kHeadDim, vsrc, kHeadDim * sizeof(uint16_t));
      const uint16_t* cp = rcos_bf16 + t * (kHeadDim / 2);
      const uint16_t* sp = rsin_bf16 + t * (kHeadDim / 2);
      for (int d = 0; d < kHeadDim / 2; ++d) {
        const uint16_t c = cp[d];
        const uint16_t s = sp[d];
        const uint16_t qe = bf16_sub(bf16_mul(qsrc[2 * d], c), bf16_mul(qsrc[2 * d + 1], s));
        const uint16_t qo = bf16_add(bf16_mul(qsrc[2 * d], s), bf16_mul(qsrc[2 * d + 1], c));
        qdst[2 * d] = bf16_mul(qe, scale_bf16);
        qdst[2 * d + 1] = bf16_mul(qo, scale_bf16);
        kdst[2 * d] = bf16_sub(bf16_mul(ksrc[2 * d], c), bf16_mul(ksrc[2 * d + 1], s));
        kdst[2 * d + 1] = bf16_add(bf16_mul(ksrc[2 * d], s), bf16_mul(ksrc[2 * d + 1], c));
      }
    }
    uint16_t scores_bf16[kMaxRows * kMaxRows];
    uint16_t probs_bf16[kMaxRows * kMaxRows];
    uint16_t out_h[kMaxRows * kHeadDim];
    if (BNNSFilterApplyTwoInput(sdpa.qk, q_rot, k_rot, scores_bf16) != 0) return false;
    for (int r = 0; r < m; ++r) {
      float mxv = widen_bf16(scores_bf16[r * m]);
      for (int c = 1; c < m; ++c) mxv = std::max(mxv, widen_bf16(scores_bf16[r * m + c]));
      float ex[kMaxRows];
      float sum = 0.0f;
      for (int c = 0; c < m; ++c) {
        ex[c] = std::exp(widen_bf16(scores_bf16[r * m + c]) - mxv);
        sum += ex[c];
      }
      const float inv = 1.0f / sum;
      for (int c = 0; c < m; ++c) probs_bf16[r * m + c] = narrow_bf16(ex[c] * inv);
    }
    if (BNNSFilterApplyTwoInput(sdpa.pv, probs_bf16, v_buf, out_h) != 0) return false;
    for (int t = 0; t < m; ++t) {
      std::memcpy(attn_out + t * kH + h * kHeadDim, out_h + t * kHeadDim,
                  kHeadDim * sizeof(uint16_t));
    }
  }
  return true;
}

// Exact FP32 traditional RoPE + SDPA across 16 heads (matches MLX 0.32.4 CPU bit-for-bit).
// When `live_row >= 0`, dead rows' Q are zeroed (not read from qkv) so dead-Q pruning is
// bit-identical on `live_row` while preserving exact [m, m] cblas_sgemm reduction order.
#pragma clang fp contract(off)
inline void exact_rope_sdpa_f32_heads(const float* qkv, const float* rcos, const float* rsin,
                                      float* attn_out, int m, int live_row,
                                      std::atomic<int>& head_cursor) {
  for (;;) {
    const int h = head_cursor.fetch_add(1, std::memory_order_relaxed);
    if (h >= kHeads) break;
    float q_rot[kMaxRows * kHeadDim];
    float k_rot[kMaxRows * kHeadDim];
    float v_buf[kMaxRows * kHeadDim];
    for (int t = 0; t < m; ++t) {
      const float* qsrc = qkv + t * kQkv + h * kHeadDim;
      const float* ksrc = qkv + t * kQkv + kH + h * kHeadDim;
      const float* vsrc = qkv + t * kQkv + 2 * kH + h * kHeadDim;
      float* qdst = q_rot + t * kHeadDim;
      float* kdst = k_rot + t * kHeadDim;
      std::memcpy(v_buf + t * kHeadDim, vsrc, kHeadDim * sizeof(float));
      const float* cp = rcos + t * (kHeadDim / 2);
      const float* sp = rsin + t * (kHeadDim / 2);
      const bool need_q = (live_row < 0 || t == live_row);
      if (!need_q) std::memset(qdst, 0, kHeadDim * sizeof(float));
      for (int d = 0; d < kHeadDim / 2; ++d) {
        const float c = cp[d];
        const float s = sp[d];
        if (need_q) {
          const float q0 = qsrc[2 * d];
          const float q1 = qsrc[2 * d + 1];
          qdst[2 * d] = (q0 * c - q1 * s) * kAttnScale;
          qdst[2 * d + 1] = (q0 * s + q1 * c) * kAttnScale;
        }
        const float k0 = ksrc[2 * d];
        const float k1 = ksrc[2 * d + 1];
        kdst[2 * d] = k0 * c - k1 * s;
        kdst[2 * d + 1] = k0 * s + k1 * c;
      }
    }
    float scores[kMaxRows * kMaxRows];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, kHeadDim, 1.0f, q_rot, kHeadDim,
                k_rot, kHeadDim, 0.0f, scores, m);
    for (int r = 0; r < m; ++r) {
      if (live_row >= 0 && r != live_row) {
        for (int c = 0; c < m; ++c) scores[r * m + c] = 0.0f;
        continue;
      }
      float mxv = scores[r * m];
      for (int c = 1; c < m; ++c) mxv = std::max(mxv, scores[r * m + c]);
      float sum = 0.0f;
      for (int c = 0; c < m; ++c) {
        scores[r * m + c] = std::exp(scores[r * m + c] - mxv);
        sum += scores[r * m + c];
      }
      const float inv = 1.0f / sum;
      for (int c = 0; c < m; ++c) scores[r * m + c] *= inv;
    }
    float out_h[kMaxRows * kHeadDim];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, kHeadDim, m, 1.0f, scores, m, v_buf,
                kHeadDim, 0.0f, out_h, kHeadDim);
    if (live_row >= 0) {
      std::memcpy(attn_out + h * kHeadDim, out_h + live_row * kHeadDim, kHeadDim * sizeof(float));
    } else {
      for (int t = 0; t < m; ++t) {
        std::memcpy(attn_out + t * kH + h * kHeadDim, out_h + t * kHeadDim,
                    kHeadDim * sizeof(float));
      }
    }
  }
}
#pragma clang fp contract(on)

struct BlockPtrs {
  const uint16_t* w[4];      // [N/16, K, 16] BF16 ordered panels: qkv, out, ff0, ff2
  const qdot::Q8Matrix* q8[4]{};  // Optional Q8_0 (g=32) packed weights: qkv, out, ff0, ff2
  const qdot::Q4Matrix* q4_ffn[2]{};  // Optional Q4_0 (g=32) packed FFN weights: ff0, ff2
  const sme_bf16::SmeInt8Matrix* sme[4]{};  // Optional SME2 INT8 smopa weights (only non-null when has_sme2())
  const float* b_f32[4];     // [N] FP32 biases
  const uint16_t* b_bf16[4]; // [N] BF16 biases (block 0 BF16 path)
  const float* norm1_f32;    // [1024] FP32
  const float* norm2_f32;    // [1024] FP32
  const uint16_t* norm1_bf16;// [1024] BF16
  const uint16_t* norm2_bf16;// [1024] BF16
};

struct Block0Bf16Cache {
  DitBnnsProj qkv;
  DitBnnsProj out;
  DitBnnsProj ff0;
  DitBf16SdpaFilters sdpa;
};

struct StackWorkspace {
  alignas(128) float cur_f32[kMaxRows * kH];
  alignas(128) uint16_t cur_bf16[kMaxRows * kH];
  alignas(128) uint16_t norm_bf16[kMaxRows * kH];
  alignas(128) float qkv_f32[kMaxRows * kQkv];
  alignas(128) uint16_t qkv_bf16[kMaxRows * kQkv];
  alignas(128) float attn_f32[kMaxRows * kH];
  alignas(128) uint16_t attn_bf16[kMaxRows * kH];
  alignas(128) float ff_f32[kMaxRows * kFF];
  alignas(128) uint16_t bnns_scratch[kMaxRows * kFF];
  alignas(128) int8_t ff_q[kMaxRows * kFF];
  alignas(128) float ff_sc[kMaxRows * (kFF / qdot::kGroup)];
  alignas(128) int8_t h_sme[16 * kH];
  alignas(64) float h_sme_sc[16];
  alignas(128) int8_t ff_sme[16 * kFF];
  alignas(64) float ff_sme_sc[16];
};

struct StageCursors {
  alignas(128) std::atomic<int> qkv{0};
  alignas(128) std::atomic<int> head{0};
  alignas(128) std::atomic<int> out{0};
  alignas(128) std::atomic<int> ff0{0};
  alignas(128) std::atomic<int> ff2{0};
};

// Execute Block 0 starting from BF16 `ws.cur_bf16[m, 1024]` and leaving FP32
// output in `ws.cur_f32[m, 1024]`. Called by all active workers inside one team.
inline void run_block0_bf16_worker(size_t tid, size_t active, StackWorkspace& ws,
                                   const BlockPtrs& blk, const Block0Bf16Cache& b0,
                                   const uint16_t* rcos_bf16, const uint16_t* rsin_bf16, int m,
                                   bool compiled, SpinBarrier& bar, uint64_t& ph,
                                   StageCursors& cur, std::atomic<bool>& failed) {
  // 1. norm1 (BF16) across rows (m <= 3) -> barrier
  if (tid < static_cast<size_t>(m)) {
    exact_rms_norm_bf16_row(ws.cur_bf16 + tid * kH, blk.norm1_bf16, ws.norm_bf16 + tid * kH);
  }
  if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
  bar.wait(ph);

  // 2. qkv (ShardedBNNS BF16) -> barrier
  if (!b0.qkv.apply_worker(tid, active, ws.norm_bf16, blk.b_bf16[0], ws.qkv_bf16, ws.bnns_scratch)) {
    failed.store(true, std::memory_order_relaxed);
  }
  bar.wait(ph);

  // 3. RoPE + SDPA (BF16, 16 heads dynamic) -> barrier
  if (!failed.load(std::memory_order_relaxed)) {
    if (!exact_rope_sdpa_bf16_heads(ws.qkv_bf16, rcos_bf16, rsin_bf16, b0.sdpa, ws.attn_bf16, m,
                                    cur.head)) {
      failed.store(true, std::memory_order_relaxed);
    }
  }
  bar.wait(ph);

  // 4. out (ShardedBNNS BF16) + residual bf16_add into ws.cur_bf16 -> barrier
  if (!failed.load(std::memory_order_relaxed)) {
    if (!b0.out.apply_worker_add_inplace(tid, active, ws.attn_bf16, blk.b_bf16[1], ws.cur_bf16,
                                         ws.bnns_scratch)) {
      failed.store(true, std::memory_order_relaxed);
    }
  }
  bar.wait(ph);

  // 5. norm2 (BF16) across rows -> barrier
  if (!failed.load(std::memory_order_relaxed) && tid < static_cast<size_t>(m)) {
    exact_rms_norm_bf16_row(ws.cur_bf16 + tid * kH, blk.norm2_bf16, ws.norm_bf16 + tid * kH);
  }
  if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
  bar.wait(ph);

  // 6. ff0 (ShardedBNNS BF16) + fused BF16->FP32 GELU into ws.ff_f32 -> barrier
  if (!failed.load(std::memory_order_relaxed)) {
    if (!b0.ff0.apply_worker_gelu_f32(tid, active, ws.norm_bf16, blk.b_bf16[2], ws.ff_f32,
                                      ws.bnns_scratch, compiled)) {
      failed.store(true, std::memory_order_relaxed);
    }
  }
  if (tid == 0) cur.qkv.store(0, std::memory_order_relaxed);
  bar.wait(ph);

  // 7. ff2 (NEON-16 FP32) + residual add from ws.cur_bf16 -> ws.cur_f32 -> barrier
  if (!failed.load(std::memory_order_relaxed)) {
    ordered_neon16_dyn<NeonEpilogue::AddFromBf16>(ws.ff_f32, blk.w[3], blk.b_f32[3], ws.cur_f32, m,
                                                  kH, kFF, cur.ff2, kH / 16, ws.cur_bf16);
  }
  bar.wait(ph);
}

// Execute consecutive FP32 DiT blocks `b_start .. nblocks-1` inside one team.
// Precondition: `cur.qkv == 0` before entry.
// Input/output live in `ws.cur_f32[m, 1024]`. When `last_live_row >= 0`, the last
// block prunes dead Q rows and dead tail rows, leaving the live row in
// `ws.cur_f32[last_live_row * 1024]`.
inline void run_fp32_blocks_worker(size_t tid, StackWorkspace& ws, const BlockPtrs* blocks,
                                   int b_start, int nblocks, const float* rcos, const float* rsin,
                                   int m_full, int last_live_row, bool compiled, SpinBarrier& bar,
                                   uint64_t& ph, StageCursors& cur) {
  // Thread-local L1 buffer for RMSNorm eliminates 2 cross-cluster barriers per block!
  alignas(64) float norm_local[kMaxRows * kH];

  for (int b = b_start; b < nblocks; ++b) {
    const BlockPtrs& blk = blocks[b];
    const bool prune_tail = (b + 1 == nblocks) && (last_live_row >= 0) && (last_live_row < m_full);
    const int m_tail = prune_tail ? 1 : m_full;
    const int live = prune_tail ? last_live_row : -1;

    // 1. Local norm1 (L1, 0 barriers!) + QKV (NEON-16, pruned Q on last block) -> barrier
    for (int r = 0; r < m_full; ++r) {
      exact_rms_norm_f32_row(ws.cur_f32 + r * kH, blk.norm1_f32, norm_local + r * kH);
    }
    if (prune_tail) {
      ordered_neon16_qkv_pruned_dyn(norm_local, blk.w[0], blk.b_f32[0], ws.qkv_f32, m_full, live,
                                    cur.qkv);
    } else {
      ordered_neon16_dyn<NeonEpilogue::Store>(norm_local, blk.w[0], blk.b_f32[0], ws.qkv_f32,
                                              m_full, kQkv, kH, cur.qkv, kQkv / 16);
    }
    if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 2. RoPE + SDPA (16 heads dynamic) -> barrier
    exact_rope_sdpa_f32_heads(ws.qkv_f32, rcos, rsin, ws.attn_f32, m_full, live, cur.head);
    if (tid == 0) cur.out.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 3. out (NEON-16) + fused in-place residual add into cur_f32 -> barrier
    float* cur_tail = prune_tail ? (ws.cur_f32 + live * kH) : ws.cur_f32;
    ordered_neon16_dyn<NeonEpilogue::AddInPlace>(ws.attn_f32, blk.w[1], blk.b_f32[1], cur_tail,
                                                 m_tail, kH, kH, cur.out, kH / 16);
    if (tid == 0) cur.ff0.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 4. Local norm2 (L1, 0 barriers!) + ff0 + fused exact GELU -> barrier
    for (int r = 0; r < m_tail; ++r) {
      exact_rms_norm_f32_row(cur_tail + r * kH, blk.norm2_f32, norm_local + r * kH);
    }
    if (compiled) {
      ordered_neon16_dyn<NeonEpilogue::GeluCompiled>(norm_local, blk.w[2], blk.b_f32[2], ws.ff_f32,
                                                     m_tail, kFF, kH, cur.ff0, kFF / 16);
    } else {
      ordered_neon16_dyn<NeonEpilogue::GeluEager>(norm_local, blk.w[2], blk.b_f32[2], ws.ff_f32,
                                                  m_tail, kFF, kH, cur.ff0, kFF / 16);
    }
    if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 5. ff2 (NEON-16) + fused in-place residual add into cur_tail -> barrier
    ordered_neon16_dyn<NeonEpilogue::AddInPlace>(ws.ff_f32, blk.w[3], blk.b_f32[3], cur_tail,
                                                 m_tail, kH, kFF, cur.ff2, kH / 16);
    if (tid == 0) cur.qkv.store(0, std::memory_order_relaxed);
    bar.wait(ph);
  }
}

// Execute blocks [start_blk, nblocks) in FP32 activations with Q8_0 sdot weights (M in {1, 2, 3}).
// All M rows reuse the exact same weight registers from DRAM.
inline void run_q8_blocks_worker(size_t tid, StackWorkspace& ws, const BlockPtrs* blocks,
                                 int start_blk, int nblocks, const float* rcos, const float* rsin,
                                 int m, int last_live_row, bool /*compiled*/, SpinBarrier& bar,
                                 uint64_t& ph, StageCursors& cur) {
  if (blocks[start_blk].sme[0] != nullptr && fornace_voice::cpu_caps::has_sme2()) {
    for (int b = start_blk; b < nblocks; ++b) {
      const BlockPtrs& blk = blocks[b];
      const bool prune_last = (b == nblocks - 1 && last_live_row >= 0 && last_live_row < m);

      // 1. Parallel norm1 + pack into single SME2 16-row tile [kH/4, 64]
      if (tid < static_cast<size_t>(m)) {
        const int r = static_cast<int>(tid);
        alignas(64) float hn[kH];
        exact_rms_norm_f32_row(ws.cur_f32 + r * kH, blk.norm1_f32, hn);
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(hn, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      // 2. SME2 smopa QKV [m, 1024 -> 3072] (all 4 ZA tiles = 64 cols at once!)
      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[0], blk.b_f32[0],
                                              ws.qkv_f32, kQkv, m, false, cur.qkv);
      bar.wait(ph);

      // 3. RoPE + SDPA (16 heads dynamic)
      if (tid == 0) cur.out.store(0, std::memory_order_relaxed);
      exact_rope_sdpa_f32_heads(ws.qkv_f32, rcos, rsin, ws.attn_f32, m,
                                prune_last ? last_live_row : -1, cur.head);
      bar.wait(ph);

      // 4. Pack attn_f32 -> SME2 out [eff_m, 1024 -> 1024] + residual
      const int eff_m = prune_last ? 1 : m;
      const int row_base = prune_last ? last_live_row : 0;
      if (tid < static_cast<size_t>(eff_m)) {
        const int r = static_cast<int>(tid);
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(ws.attn_f32 + r * kH, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.ff0.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[1], blk.b_f32[1],
                                              ws.cur_f32 + row_base * kH, kH, eff_m, true, cur.out);
      bar.wait(ph);

      // 5. Parallel norm2 + pack -> SME2 ff0 [eff_m, 1024 -> 4096]
      if (tid < static_cast<size_t>(eff_m)) {
        const int r = static_cast<int>(tid);
        alignas(64) float hn[kH];
        exact_rms_norm_f32_row(ws.cur_f32 + (row_base + r) * kH, blk.norm2_f32, hn);
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(hn, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[2], blk.b_f32[2],
                                              ws.ff_f32, kFF, eff_m, false, cur.ff0);
      bar.wait(ph);

      // 6. Parallel GELU + pack into ws.ff_sme [kFF/4, 64]
      if (tid < static_cast<size_t>(eff_m)) {
        const int r = static_cast<int>(tid);
        alignas(64) float g_row[kFF];
        exact_gelu_f32_eager_slice(ws.ff_f32 + r * kFF, g_row, kFF);
        ws.ff_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(g_row, kFF, ws.ff_sme, r);
      }
      if (tid == 0 && b + 1 < nblocks) cur.qkv.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      // 7. SME2 ff2 [eff_m, 4096 -> 1024] + residual
      sme_bf16::smopa_m16_x64_worker_dispatch(ws.ff_sme, ws.ff_sme_sc, *blk.sme[3], blk.b_f32[3],
                                              ws.cur_f32 + row_base * kH, kH, eff_m, true, cur.ff2);
      bar.wait(ph);
    }
    return;
  }

  alignas(64) float h_norm[kMaxRows * kH];
  alignas(64) int8_t h_q[kMaxRows * kH];
  alignas(64) float h_sc[kMaxRows * (kH / qdot::kGroup)];

  auto run_q8_proj = [&](const qdot::Q8Matrix& W, int rows, const int8_t* xq, const float* xsc,
                         float* y, int y_stride, const float* bias, std::atomic<int>& cursor,
                         int total_n, bool add_in_place) {
    for (int r0; (r0 = cursor.fetch_add(16, std::memory_order_relaxed)) < total_n;) {
      const int r1 = std::min(total_n, r0 + 16);
      if (add_in_place) {
        if (rows == 1) W.gemm_rows<1, true>(xq, xsc, y, y_stride, r0, r1, bias, 0);
        else if (rows == 2) W.gemm_rows<2, true>(xq, xsc, y, y_stride, r0, r1, bias, 0);
        else W.gemm_rows<3, true>(xq, xsc, y, y_stride, r0, r1, bias, 0);
      } else {
        if (rows == 1) W.gemm_rows<1, false>(xq, xsc, y, y_stride, r0, r1, bias, 0);
        else if (rows == 2) W.gemm_rows<2, false>(xq, xsc, y, y_stride, r0, r1, bias, 0);
        else W.gemm_rows<3, false>(xq, xsc, y, y_stride, r0, r1, bias, 0);
      }
    }
  };

  for (int b = start_blk; b < nblocks; ++b) {
    const BlockPtrs& blk = blocks[b];
    const bool prune_last = (b == nblocks - 1 && last_live_row >= 0 && last_live_row < m);

    // 1. Thread-local norm1 + Q8 quantize across all m rows -> QKV [m, 1024] -> [m, 3072]
    for (int r = 0; r < m; ++r) {
      exact_rms_norm_f32_row(ws.cur_f32 + r * kH, blk.norm1_f32, h_norm + r * kH);
      qdot::quantize_row_f32(h_norm + r * kH, kH, h_q + r * kH, h_sc + r * (kH / qdot::kGroup));
    }
    if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
    if (prune_last) {
      const int8_t* xq_live = h_q + last_live_row * kH;
      const float* xsc_live = h_sc + last_live_row * (kH / qdot::kGroup);
      float* qkv_live = ws.qkv_f32 + last_live_row * kQkv;
      for (int r0; (r0 = cur.qkv.fetch_add(16, std::memory_order_relaxed)) < kQkv;) {
        const int r1 = std::min(kQkv, r0 + 16);
        if (r0 < kH) {
          blk.q8[0]->gemm_rows<1, false>(xq_live, xsc_live, qkv_live, kQkv, r0, r1, blk.b_f32[0], 0);
        } else if (m == 2) {
          blk.q8[0]->gemm_rows<2, false>(h_q, h_sc, ws.qkv_f32, kQkv, r0, r1, blk.b_f32[0], 0);
        } else {
          blk.q8[0]->gemm_rows<3, false>(h_q, h_sc, ws.qkv_f32, kQkv, r0, r1, blk.b_f32[0], 0);
        }
      }
    } else {
      run_q8_proj(*blk.q8[0], m, h_q, h_sc, ws.qkv_f32, kQkv, blk.b_f32[0], cur.qkv, kQkv, false);
    }
    bar.wait(ph);

    // 2. RoPE + SDPA (16 heads dynamic)
    if (tid == 0) cur.out.store(0, std::memory_order_relaxed);
    exact_rope_sdpa_f32_heads(ws.qkv_f32, rcos, rsin, ws.attn_f32, m,
                              prune_last ? last_live_row : -1, cur.head);
    bar.wait(ph);

    // 3. out [m, 1024 -> 1024] + residual add into cur_f32
    if (tid == 0) cur.ff0.store(0, std::memory_order_relaxed);
    if (prune_last) {
      qdot::quantize_row_f32(ws.attn_f32, kH, h_q, h_sc);
      run_q8_proj(*blk.q8[1], 1, h_q, h_sc, ws.cur_f32 + last_live_row * kH, kH, blk.b_f32[1],
                  cur.out, kH, true);
    } else {
      for (int r = 0; r < m; ++r) {
        qdot::quantize_row_f32(ws.attn_f32 + r * kH, kH, h_q + r * kH,
                               h_sc + r * (kH / qdot::kGroup));
      }
      run_q8_proj(*blk.q8[1], m, h_q, h_sc, ws.cur_f32, kH, blk.b_f32[1], cur.out, kH, true);
    }
    bar.wait(ph);

    // 4. norm2 + ff0 [m, 1024 -> 4096] + fused GELU + per-32 Q8 quantize into ws.ff_q/sc
    const int eff_m = prune_last ? 1 : m;
    const int row_base = prune_last ? last_live_row : 0;
    for (int r = 0; r < eff_m; ++r) {
      exact_rms_norm_f32_row(ws.cur_f32 + (row_base + r) * kH, blk.norm2_f32, h_norm + r * kH);
      qdot::quantize_row_f32(h_norm + r * kH, kH, h_q + r * kH, h_sc + r * (kH / qdot::kGroup));
    }
    if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
    for (int g32; (g32 = cur.ff0.fetch_add(1, std::memory_order_relaxed)) < (kFF / 32);) {
      const int r0 = g32 * 32;
      alignas(64) float ff_tmp[kMaxRows * 32];
      if (blk.q4_ffn[0] != nullptr) {
        if (eff_m == 1) blk.q4_ffn[0]->gemm_rows<1, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
        else if (eff_m == 2) blk.q4_ffn[0]->gemm_rows<2, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
        else blk.q4_ffn[0]->gemm_rows<3, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
      } else {
        if (eff_m == 1) blk.q8[2]->gemm_rows<1, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
        else if (eff_m == 2) blk.q8[2]->gemm_rows<2, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
        else blk.q8[2]->gemm_rows<3, false>(h_q, h_sc, ff_tmp, 32, r0, r0 + 32, blk.b_f32[2], r0);
      }
      for (int r = 0; r < eff_m; ++r) {
        alignas(64) float g_out[32];
        exact_gelu_f32_eager_slice(ff_tmp + r * 32, g_out, 32);
        qdot::quantize_row_f32(g_out, 32, ws.ff_q + r * kFF + r0,
                               ws.ff_sc + r * (kFF / qdot::kGroup) + g32);
      }
    }
    bar.wait(ph);

    // 5. ff2 [eff_m, 4096 -> 1024] + residual add into cur_f32
    if (tid == 0 && b + 1 < nblocks) cur.qkv.store(0, std::memory_order_relaxed);
    if (blk.q4_ffn[1] != nullptr) {
      for (int r0; (r0 = cur.ff2.fetch_add(16, std::memory_order_relaxed)) < kH;) {
        const int r1 = std::min(kH, r0 + 16);
        if (eff_m == 1) blk.q4_ffn[1]->gemm_rows<1, true>(ws.ff_q, ws.ff_sc, ws.cur_f32 + row_base * kH, kH, r0, r1, blk.b_f32[3], 0);
        else if (eff_m == 2) blk.q4_ffn[1]->gemm_rows<2, true>(ws.ff_q, ws.ff_sc, ws.cur_f32 + row_base * kH, kH, r0, r1, blk.b_f32[3], 0);
        else blk.q4_ffn[1]->gemm_rows<3, true>(ws.ff_q, ws.ff_sc, ws.cur_f32 + row_base * kH, kH, r0, r1, blk.b_f32[3], 0);
      }
    } else {
      run_q8_proj(*blk.q8[3], eff_m, ws.ff_q, ws.ff_sc, ws.cur_f32 + row_base * kH, kH,
                  blk.b_f32[3], cur.ff2, kH, true);
    }
    bar.wait(ph);
  }
}


// ============================================================================
// Lockstep multi-clause batched Q8 DiT stack (B = 2..4 independent clauses!)
// ============================================================================

constexpr int kMaxBatch = 4;
constexpr int kMaxBatchRows = kMaxBatch * kMaxRows;  // 12 rows

struct BatchStackWorkspace {
  alignas(128) float cur_f32[kMaxBatchRows * kH];
  alignas(128) float qkv_f32[kMaxBatchRows * kQkv];
  alignas(128) float attn_f32[kMaxBatchRows * kH];
  alignas(128) int8_t ff_q[kMaxBatchRows * kFF];
  alignas(128) float ff_sc[kMaxBatchRows * (kFF / qdot::kGroup)];
  alignas(128) int8_t h_q[kMaxBatchRows * kH];
  alignas(128) float h_sc[kMaxBatchRows * (kH / qdot::kGroup)];
  alignas(128) float live_cur_f32[kMaxBatch * kH];
  alignas(128) float ff_f32[kMaxBatchRows * kFF];
  alignas(128) int8_t h_sme[16 * kH];
  alignas(64) float h_sme_sc[16];
  alignas(128) int8_t ff_sme[16 * kFF];
  alignas(64) float ff_sme_sc[16];
};

template <bool AddInPlace>
inline void dispatch_q8_gemm_m(const qdot::Q8Matrix& mat, int m, const int8_t* xq,
                               const float* xsc, float* y, int y_stride, int r0, int r1,
                               const float* bias, int y_col_offset = 0) {
  switch (m) {
    case 1: mat.gemm_rows<1, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 2: mat.gemm_rows<2, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 3: mat.gemm_rows<3, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 4: mat.gemm_rows<4, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 6: mat.gemm_rows<6, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 8: mat.gemm_rows<8, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 9: mat.gemm_rows<9, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 12: mat.gemm_rows<12, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    default: {
      for (int off = 0; off < m; off += 4) {
        const int rem = std::min(4, m - off);
        dispatch_q8_gemm_m<AddInPlace>(
            mat, rem, xq + static_cast<size_t>(off) * mat.K,
            xsc + static_cast<size_t>(off) * mat.ng,
            y + static_cast<size_t>(off) * y_stride, y_stride, r0, r1, bias, y_col_offset);
      }
      break;
    }
  }
}

inline void run_q8_proj_batch(const qdot::Q8Matrix& mat, int m, const int8_t* xq, const float* xsc,
                              float* y, int y_stride, const float* bias, std::atomic<int>& cur,
                              int n_rows, bool add_in_place) {
  for (int r0; (r0 = cur.fetch_add(16, std::memory_order_relaxed)) < n_rows;) {
    const int r1 = std::min(n_rows, r0 + 16);
    if (add_in_place) {
      dispatch_q8_gemm_m<true>(mat, m, xq, xsc, y, y_stride, r0, r1, bias, 0);
    } else {
      dispatch_q8_gemm_m<false>(mat, m, xq, xsc, y, y_stride, r0, r1, bias, 0);
    }
  }
}

#pragma clang fp contract(off)
inline void exact_rope_sdpa_f32_batch_heads(const float* qkv, const float* rcos, const float* rsin,
                                            float* attn_out, int B, int m, int live_row,
                                            std::atomic<int>& head_cursor) {
  const int total_tasks = B * kHeads;
  for (;;) {
    const int idx = head_cursor.fetch_add(1, std::memory_order_relaxed);
    if (idx >= total_tasks) break;
    const int bi = idx / kHeads;
    const int h = idx % kHeads;
    const float* qkv_b = qkv + static_cast<size_t>(bi * m) * kQkv;
    float q_rot[kMaxRows * kHeadDim];
    float k_rot[kMaxRows * kHeadDim];
    float v_buf[kMaxRows * kHeadDim];
    for (int t = 0; t < m; ++t) {
      const float* qsrc = qkv_b + t * kQkv + h * kHeadDim;
      const float* ksrc = qkv_b + t * kQkv + kH + h * kHeadDim;
      const float* vsrc = qkv_b + t * kQkv + 2 * kH + h * kHeadDim;
      float* qdst = q_rot + t * kHeadDim;
      float* kdst = k_rot + t * kHeadDim;
      std::memcpy(v_buf + t * kHeadDim, vsrc, kHeadDim * sizeof(float));
      const float* cp = rcos + t * (kHeadDim / 2);
      const float* sp = rsin + t * (kHeadDim / 2);
      const bool need_q = (live_row < 0 || t == live_row);
      if (!need_q) std::memset(qdst, 0, kHeadDim * sizeof(float));
      for (int d = 0; d < kHeadDim / 2; ++d) {
        const float c = cp[d];
        const float s = sp[d];
        if (need_q) {
          const float q0 = qsrc[2 * d];
          const float q1 = qsrc[2 * d + 1];
          qdst[2 * d] = f32_add_exact(f32_mul_exact(q0, c), -f32_mul_exact(q1, s));
          qdst[2 * d + 1] = f32_add_exact(f32_mul_exact(q1, c), f32_mul_exact(q0, s));
        }
        const float k0 = ksrc[2 * d];
        const float k1 = ksrc[2 * d + 1];
        kdst[2 * d] = f32_add_exact(f32_mul_exact(k0, c), -f32_mul_exact(k1, s));
        kdst[2 * d + 1] = f32_add_exact(f32_mul_exact(k1, c), f32_mul_exact(k0, s));
      }
    }
    float scores[kMaxRows * kMaxRows];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, m, kHeadDim, kAttnScale, q_rot, kHeadDim,
                k_rot, kHeadDim, 0.0f, scores, m);
    float probs[kMaxRows * kMaxRows];
    for (int r = 0; r < m; ++r) {
      float mxv = scores[r * m];
      for (int c = 1; c < m; ++c) mxv = std::max(mxv, scores[r * m + c]);
      float sum = 0.0f;
      for (int c = 0; c < m; ++c) {
        probs[r * m + c] = std::exp(scores[r * m + c] - mxv);
        sum += probs[r * m + c];
      }
      const float inv = 1.0f / sum;
      for (int c = 0; c < m; ++c) probs[r * m + c] *= inv;
    }
    float out_h[kMaxRows * kHeadDim];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, kHeadDim, m, 1.0f, probs, m, v_buf,
                kHeadDim, 0.0f, out_h, kHeadDim);
    if (live_row >= 0) {
      std::memcpy(attn_out + bi * kH + h * kHeadDim, out_h + live_row * kHeadDim,
                  kHeadDim * sizeof(float));
    } else {
      for (int t = 0; t < m; ++t) {
        std::memcpy(attn_out + (bi * m + t) * kH + h * kHeadDim, out_h + t * kHeadDim,
                    kHeadDim * sizeof(float));
      }
    }
  }
}
#pragma clang fp contract(on)

// Batched Q8_0 (g=32) DiT block stack for B in [1..4] independent clauses (m in {2, 3}).
// Reads every block's Q8 weights ONCE across all B clauses!
// When last_live_row >= 0, the final block outputs ONLY [B, kH] into ws.live_cur_f32.

template <bool AddInPlace>
inline void dispatch_q4_gemm_m(const qdot::Q4Matrix& mat, int m, const int8_t* xq,
                               const float* xsc, float* y, int y_stride, int r0, int r1,
                               const float* bias, int y_col_offset) {
  switch (m) {
    case 1: mat.gemm_rows<1, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 2: mat.gemm_rows<2, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 3: mat.gemm_rows<3, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 4: mat.gemm_rows<4, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 6: mat.gemm_rows<6, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 8: mat.gemm_rows<8, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 9: mat.gemm_rows<9, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    case 12: mat.gemm_rows<12, AddInPlace>(xq, xsc, y, y_stride, r0, r1, bias, y_col_offset); break;
    default:
      for (int i = 0; i < m; ++i) {
        mat.gemm_rows<1, AddInPlace>(xq + static_cast<size_t>(i) * mat.K,
                                     xsc + static_cast<size_t>(i) * mat.ng,
                                     y + static_cast<size_t>(i) * y_stride, y_stride, r0, r1,
                                     bias, y_col_offset);
      }
      break;
  }
}

inline void run_q4_proj_batch(const qdot::Q4Matrix& mat, int m, const int8_t* xq, const float* xsc,
                              float* y, int y_stride, const float* bias, std::atomic<int>& cursor,
                              int N, bool add_in_place) {
  for (int r0; (r0 = cursor.fetch_add(16, std::memory_order_relaxed)) < N;) {
    const int r1 = std::min(N, r0 + 16);
    if (add_in_place) {
      dispatch_q4_gemm_m<true>(mat, m, xq, xsc, y, y_stride, r0, r1, bias, 0);
    } else {
      dispatch_q4_gemm_m<false>(mat, m, xq, xsc, y, y_stride, r0, r1, bias, 0);
    }
  }
}

inline void run_q8_blocks_batch_worker(size_t tid, size_t active, BatchStackWorkspace& ws,
                                       const BlockPtrs* blocks, int start_b, int nblocks,
                                       const float* rcos, const float* rsin, int B, int m,
                                       int last_live_row, SpinBarrier& bar, uint64_t& ph,
                                       StageCursors& cur) {
  const int total_m = B * m;
  constexpr int kHG = kH / qdot::kGroup;
  constexpr int kFFG = kFF / qdot::kGroup;
  if (blocks[start_b].sme[0] != nullptr && total_m <= 16 && fornace_voice::cpu_caps::has_sme2()) {
    for (int b = start_b; b < nblocks; ++b) {
      const BlockPtrs& blk = blocks[b];
      const bool prune_last = (b + 1 == nblocks) && (last_live_row >= 0) && (last_live_row < m);

      // 1. Parallel norm1 + pack into single 16-row SME2 tile [kH/4, 64]
      alignas(64) float h_norm[kH];
      for (int r = static_cast<int>(tid); r < total_m; r += static_cast<int>(active)) {
        exact_rms_norm_f32_row(ws.cur_f32 + r * kH, blk.norm1_f32, h_norm);
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(h_norm, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      // 2. SME2 smopa QKV [total_m, 1024 -> 3072] (ONE 16-row tile for all B clauses!)
      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[0], blk.b_f32[0],
                                              ws.qkv_f32, kQkv, total_m, false, cur.qkv);
      bar.wait(ph);

      // 3. RoPE + SDPA (B * 16 independent clause-heads!)
      if (tid == 0) cur.out.store(0, std::memory_order_relaxed);
      exact_rope_sdpa_f32_batch_heads(ws.qkv_f32, rcos, rsin, ws.attn_f32, B, m,
                                      prune_last ? last_live_row : -1, cur.head);
      bar.wait(ph);

      // 4. Pack attn_f32 -> SME2 out [eff_m, 1024 -> 1024] + residual
      const int eff_m = prune_last ? B : total_m;
      float* res_dst = prune_last ? ws.live_cur_f32 : ws.cur_f32;
      for (int r = static_cast<int>(tid); r < eff_m; r += static_cast<int>(active)) {
        if (prune_last) {
          std::memcpy(ws.live_cur_f32 + r * kH, ws.cur_f32 + (r * m + last_live_row) * kH,
                      kH * sizeof(float));
        }
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(ws.attn_f32 + r * kH, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.ff0.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[1], blk.b_f32[1],
                                              res_dst, kH, eff_m, true, cur.out);
      bar.wait(ph);

      // 5. Parallel norm2 + pack -> SME2 ff0 [eff_m, 1024 -> 4096]
      for (int r = static_cast<int>(tid); r < eff_m; r += static_cast<int>(active)) {
        exact_rms_norm_f32_row(res_dst + r * kH, blk.norm2_f32, h_norm);
        ws.h_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(h_norm, kH, ws.h_sme, r);
      }
      if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      sme_bf16::smopa_m16_x64_worker_dispatch(ws.h_sme, ws.h_sme_sc, *blk.sme[2], blk.b_f32[2],
                                              ws.ff_f32, kFF, eff_m, false, cur.ff0);
      bar.wait(ph);

      // 6. Parallel GELU + pack into ws.ff_sme [kFF/4, 64]
      for (int r = static_cast<int>(tid); r < eff_m; r += static_cast<int>(active)) {
        alignas(64) float g_row[kFF];
        exact_gelu_f32_eager_slice(ws.ff_f32 + r * kFF, g_row, kFF);
        ws.ff_sme_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(g_row, kFF, ws.ff_sme, r);
      }
      if (tid == 0 && b + 1 < nblocks) cur.qkv.store(0, std::memory_order_relaxed);
      bar.wait(ph);

      // 7. SME2 ff2 [eff_m, 4096 -> 1024] + residual
      sme_bf16::smopa_m16_x64_worker_dispatch(ws.ff_sme, ws.ff_sme_sc, *blk.sme[3], blk.b_f32[3],
                                              res_dst, kH, eff_m, true, cur.ff2);
      bar.wait(ph);
    }
    return;
  }


  for (int b = start_b; b < nblocks; ++b) {
    const BlockPtrs& blk = blocks[b];
    const bool prune_last = (b + 1 == nblocks) && (last_live_row >= 0) && (last_live_row < m);

    // 1. Parallel norm1 + Q8 quantize across total_m rows
    alignas(64) float h_norm[kH];
    for (int r = static_cast<int>(tid); r < total_m; r += static_cast<int>(active)) {
      exact_rms_norm_f32_row(ws.cur_f32 + r * kH, blk.norm1_f32, h_norm);
      qdot::quantize_row_f32(h_norm, kH, ws.h_q + r * kH, ws.h_sc + r * kHG);
    }
    if (tid == 0) cur.head.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 2. qkv [total_m, 1024 -> 3072] (ONE weight pass for all B clauses!)
    run_q8_proj_batch(*blk.q8[0], total_m, ws.h_q, ws.h_sc, ws.qkv_f32, kQkv, blk.b_f32[0],
                      cur.qkv, kQkv, false);
    bar.wait(ph);

    // 3. RoPE + SDPA (B * 16 independent clause-heads!)
    if (tid == 0) cur.out.store(0, std::memory_order_relaxed);
    exact_rope_sdpa_f32_batch_heads(ws.qkv_f32, rcos, rsin, ws.attn_f32, B, m,
                                    prune_last ? last_live_row : -1, cur.head);
    bar.wait(ph);

    // 4. Quantize attn_f32 + out projection + residual add
    const int eff_m = prune_last ? B : total_m;
    float* res_dst = prune_last ? ws.live_cur_f32 : ws.cur_f32;
    for (int r = static_cast<int>(tid); r < eff_m; r += static_cast<int>(active)) {
      if (prune_last) {
        std::memcpy(ws.live_cur_f32 + r * kH, ws.cur_f32 + (r * m + last_live_row) * kH,
                    kH * sizeof(float));
      }
      qdot::quantize_row_f32(ws.attn_f32 + r * kH, kH, ws.h_q + r * kH, ws.h_sc + r * kHG);
    }
    if (tid == 0) cur.ff0.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    run_q8_proj_batch(*blk.q8[1], eff_m, ws.h_q, ws.h_sc, res_dst, kH, blk.b_f32[1], cur.out, kH,
                      true);
    bar.wait(ph);

    // 5. Parallel norm2 + Q8 quantize across eff_m rows
    for (int r = static_cast<int>(tid); r < eff_m; r += static_cast<int>(active)) {
      exact_rms_norm_f32_row(res_dst + r * kH, blk.norm2_f32, h_norm);
      qdot::quantize_row_f32(h_norm, kH, ws.h_q + r * kH, ws.h_sc + r * kHG);
    }
    if (tid == 0) cur.ff2.store(0, std::memory_order_relaxed);
    bar.wait(ph);

    // 6. ff0 [eff_m, 1024 -> 4096] (Q4_0 or Q8_0) + fused GELU + per-32 Q8 quantize
    for (int g32; (g32 = cur.ff0.fetch_add(1, std::memory_order_relaxed)) < (kFF / 32);) {
      const int r0 = g32 * 32;
      alignas(64) float ff_tmp[kMaxBatchRows * 32];
      if (blk.q4_ffn[0]) {
        dispatch_q4_gemm_m<false>(*blk.q4_ffn[0], eff_m, ws.h_q, ws.h_sc, ff_tmp, 32, r0, r0 + 32,
                                  blk.b_f32[2], r0);
      } else {
        dispatch_q8_gemm_m<false>(*blk.q8[2], eff_m, ws.h_q, ws.h_sc, ff_tmp, 32, r0, r0 + 32,
                                  blk.b_f32[2], r0);
      }
      for (int r = 0; r < eff_m; ++r) {
        alignas(64) float g_out[32];
        exact_gelu_f32_eager_slice(ff_tmp + r * 32, g_out, 32);
        qdot::quantize_row_f32(g_out, 32, ws.ff_q + r * kFF + r0, ws.ff_sc + r * kFFG + g32);
      }
    }
    bar.wait(ph);

    // 7. ff2 [eff_m, 4096 -> 1024] (Q4_0 or Q8_0) + residual add
    if (tid == 0 && b + 1 < nblocks) cur.qkv.store(0, std::memory_order_relaxed);
    if (blk.q4_ffn[1]) {
      run_q4_proj_batch(*blk.q4_ffn[1], eff_m, ws.ff_q, ws.ff_sc, res_dst, kH, blk.b_f32[3],
                        cur.ff2, kH, true);
    } else {
      run_q8_proj_batch(*blk.q8[3], eff_m, ws.ff_q, ws.ff_sc, res_dst, kH, blk.b_f32[3], cur.ff2,
                        kH, true);
    }
    bar.wait(ph);
  }
}

}  // namespace dit_native

#pragma clang diagnostic pop

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
