#pragma once
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME)

#include <arm_neon.h>
#include <arm_sme.h>
#include <mlx/mlx.h>
#include <simd/math.h>
#include <simd/vector.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common/dims.h"
#include "model/quant_sdot.h"
#include "model/vendor_team.h"

namespace fornace_voice {
namespace sme_bf16 {

#ifndef FORNACE_VOICE_SME_TYPES_DEFINED
// Per-channel INT8 SME2 matrix [N, K] packed as [N/16, K/4, 16, 4] int8_t for svmopa_za32_s8_m,
// plus per-output-channel fp32 scales [N]. Half the bytes and 2x the MAC throughput of BF16 bfmopa!
struct SmeInt8Matrix {
  int N = 0;
  int K = 0;
  qdot::AlignedBuf data;
  std::vector<float> scales;

  void pack_parallel(const mlx::core::array& w_kn, int k, int n) {
    if (n % 16 != 0 || k % 4 != 0) throw std::runtime_error("SmeInt8Matrix bad dims");
    N = n;
    K = k;
    const int n16 = n / 16;
    const int k4 = k / 4;
    const size_t tile_bytes = static_cast<size_t>(k4) * 64;
    data.alloc(static_cast<size_t>(n16) * tile_bytes);
    scales.assign(static_cast<size_t>(n), 0.0f);
    const auto* base = reinterpret_cast<const uint16_t*>(w_kn.data<mlx::core::bfloat16_t>());
    const int64_t sk = w_kn.strides(0);
    const int64_t sn = w_kn.strides(1);

    struct Job {
      const uint16_t* base;
      int8_t* out;
      float* scales;
      int n16, k, k4;
      int64_t sk, sn;
      size_t active;
    };
    const size_t active = VendorTeam::get().size();
    Job job{base, reinterpret_cast<int8_t*>(data.ptr), scales.data(), n16, k, k4, sk, sn, active};
    VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
      const auto& j = *static_cast<const Job*>(ptr);
      const int t0 = static_cast<int>(static_cast<size_t>(j.n16) * tid / j.active);
      const int t1 = static_cast<int>(static_cast<size_t>(j.n16) * (tid + 1) / j.active);
      const size_t tbytes = static_cast<size_t>(j.k4) * 64;
      const bool contig_k = (j.sk == 1);
      std::vector<float> tmp(static_cast<size_t>(j.k));
      for (int t = t0; t < t1; ++t) {
        int8_t* dst = j.out + static_cast<size_t>(t) * tbytes;
        for (int r = 0; r < 16; ++r) {
          const int row = t * 16 + r;
          float amax = 0.0f;
          if (contig_k) {
            const uint16_t* src_row = j.base + static_cast<int64_t>(row) * j.sn;
            for (int i = 0; i < j.k; ++i) {
              const float v = qdot::bf16_to_f32(src_row[i]);
              tmp[i] = v;
              amax = std::max(amax, std::abs(v));
            }
          } else {
            for (int i = 0; i < j.k; ++i) {
              const float v = qdot::bf16_to_f32(
                  j.base[static_cast<int64_t>(i) * j.sk + static_cast<int64_t>(row) * j.sn]);
              tmp[i] = v;
              amax = std::max(amax, std::abs(v));
            }
          }
          const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
          const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
          j.scales[row] = sc;
          for (int k4i = 0; k4i < j.k4; ++k4i) {
            int8_t* d = dst + static_cast<size_t>(k4i) * 64 + r * 4;
            d[0] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 0] * inv)), -127, 127));
            d[1] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 1] * inv)), -127, 127));
            d[2] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 2] * inv)), -127, 127));
            d[3] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 3] * inv)), -127, 127));
          }
        }
      }
    });
  }
};

// Quantize one FP32 activation row [K] into SME2 INT8 tile [K/4, 16, 4] at row r (0..15)
// and return its per-row fp32 scale.
inline float pack_f32_to_int8_tile_row(const float* x, int K, int8_t* tile_dst, int r) {
  float32x4_t vamax = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 16 <= K; i += 16) {
    vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(x + i)));
    vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(x + i + 4)));
    vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(x + i + 8)));
    vamax = vmaxq_f32(vamax, vabsq_f32(vld1q_f32(x + i + 12)));
  }
  float amax = vmaxvq_f32(vamax);
  for (; i < K; ++i) amax = std::max(amax, std::abs(x[i]));
  const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
  const float32x4_t vinv = vdupq_n_f32(inv);
  const int k4 = K >> 2;
  for (int k4i = 0; k4i < k4; ++k4i) {
    const float32x4_t vf = vmulq_f32(vld1q_f32(x + k4i * 4), vinv);
    const int32x4_t vi = vcvtnq_s32_f32(vf);
    int8_t* d = tile_dst + static_cast<size_t>(k4i) * 64 + r * 4;
    d[0] = static_cast<int8_t>(std::clamp(vgetq_lane_s32(vi, 0), -127, 127));
    d[1] = static_cast<int8_t>(std::clamp(vgetq_lane_s32(vi, 1), -127, 127));
    d[2] = static_cast<int8_t>(std::clamp(vgetq_lane_s32(vi, 2), -127, 127));
    d[3] = static_cast<int8_t>(std::clamp(vgetq_lane_s32(vi, 3), -127, 127));
  }
  return sc;
}
#endif  // FORNACE_VOICE_SME_TYPES_DEFINED

// Compute ALL M rows (0..T-1) for one 32-col output tile (wa, wb) inside ONE __arm_locally_streaming
// block (eliminates >90% of smstart/smstop transitions AND uses 2x-throughput INT8 svmopa_za32_s8_m!).
__arm_locally_streaming __arm_new("za")
inline void smopa_all_m_x32(const int8_t* x_tiles, const float* x_sc,
                            const int8_t* wa, const int8_t* wb,
                            const float* w_sc, const float* bias,
                            float* y, int y_stride, int k4_cnt, int T,
                            bool add_in_place) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const svfloat32_t vw0 = svld1_f32(pg32, w_sc);
  const svfloat32_t vw1 = svld1_f32(pg32, w_sc + 16);
  const svfloat32_t vb0 = bias ? svld1_f32(pg32, bias) : svdup_f32(0.0f);
  const svfloat32_t vb1 = bias ? svld1_f32(pg32, bias + 16) : svdup_f32(0.0f);
  const int m16 = (T + 15) >> 4;
  const size_t x_tile_bytes = static_cast<size_t>(k4_cnt) * 64;

  for (int mt = 0; mt < m16; mt += 2) {
    const int row0 = mt * 16;
    const int m_valid = std::min(32, T - row0);
    const int8_t* xa = x_tiles + static_cast<size_t>(mt) * x_tile_bytes;
    svzero_za();

    if (mt + 1 < m16) {
      const int8_t* xb = xa + x_tile_bytes;
      for (int k4 = 0; k4 < k4_cnt; ++k4) {
        const size_t off = static_cast<size_t>(k4) * 64;
        const svint8_t x0 = svld1_s8(pg8, xa + off);
        const svint8_t x1 = svld1_s8(pg8, xb + off);
        const svint8_t w0 = svld1_s8(pg8, wa + off);
        const svint8_t w1 = svld1_s8(pg8, wb + off);
        svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
        svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
        svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
        svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
      }
      const int r0_end = std::min(16, m_valid);
      const int r1_end = std::max(0, std::min(16, m_valid - 16));
      for (int r = 0; r < r0_end; ++r) {
        const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
        const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
        const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
        svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
        svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
        float* dst = y + static_cast<size_t>(row0 + r) * y_stride;
        if (add_in_place) {
          v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
          v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
          if (bias) {
            v0 = svadd_f32_x(pg32, v0, vb0);
            v1 = svadd_f32_x(pg32, v1, vb1);
          }
        } else if (bias) {
          v0 = svmla_f32_x(pg32, vb0, v0, s0);
          v1 = svmla_f32_x(pg32, vb1, v1, s1);
        } else {
          v0 = svmul_f32_x(pg32, v0, s0);
          v1 = svmul_f32_x(pg32, v1, s1);
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
      for (int r = 0; r < r1_end; ++r) {
        const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
        const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
        const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
        svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r));
        svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r));
        float* dst = y + static_cast<size_t>(row0 + 16 + r) * y_stride;
        if (add_in_place) {
          v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
          v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
          if (bias) {
            v0 = svadd_f32_x(pg32, v0, vb0);
            v1 = svadd_f32_x(pg32, v1, vb1);
          }
        } else if (bias) {
          v0 = svmla_f32_x(pg32, vb0, v0, s0);
          v1 = svmla_f32_x(pg32, vb1, v1, s1);
        } else {
          v0 = svmul_f32_x(pg32, v0, s0);
          v1 = svmul_f32_x(pg32, v1, s1);
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
    } else {
      for (int k4 = 0; k4 < k4_cnt; ++k4) {
        const size_t off = static_cast<size_t>(k4) * 64;
        const svint8_t x0 = svld1_s8(pg8, xa + off);
        const svint8_t w0 = svld1_s8(pg8, wa + off);
        const svint8_t w1 = svld1_s8(pg8, wb + off);
        svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
        svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
      }
      for (int r = 0; r < m_valid; ++r) {
        const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
        const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
        const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
        svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
        svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
        float* dst = y + static_cast<size_t>(row0 + r) * y_stride;
        if (add_in_place) {
          v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
          v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
          if (bias) {
            v0 = svadd_f32_x(pg32, v0, vb0);
            v1 = svadd_f32_x(pg32, v1, vb1);
          }
        } else if (bias) {
          v0 = svmla_f32_x(pg32, vb0, v0, s0);
          v1 = svmla_f32_x(pg32, vb1, v1, s1);
        } else {
          v0 = svmul_f32_x(pg32, v0, s0);
          v1 = svmul_f32_x(pg32, v1, s1);
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
    }
  }
}


#ifndef FORNACE_VOICE_SME_TYPES_DEFINED
// Exact BF16 SME2 matrix [N, K] packed as [N/16, K/2, 16, 2] __bf16 (used for SwiGLU down_proj
// where activation outliers benefit from full BF16 dynamic range, with zero smstart thrashing).
struct SmeBf16Matrix {
  int N = 0;
  int K = 0;
  qdot::AlignedBuf data;

  void pack_parallel(const mlx::core::array& w_kn, int k, int n) {
    if (n % 16 != 0 || k % 2 != 0) throw std::runtime_error("SmeBf16Matrix bad dims");
    N = n;
    K = k;
    const int n16 = n / 16;
    const int k2 = k / 2;
    const size_t tile_elems = static_cast<size_t>(k2) * 32;
    data.alloc(static_cast<size_t>(n16) * tile_elems * sizeof(uint16_t));
    const auto* base = reinterpret_cast<const uint16_t*>(w_kn.data<mlx::core::bfloat16_t>());
    const int64_t sk = w_kn.strides(0);
    const int64_t sn = w_kn.strides(1);

    struct Job {
      const uint16_t* base;
      uint16_t* out;
      int n16, k2;
      int64_t sk, sn;
      size_t active;
    };
    const size_t active = VendorTeam::get().size();
    Job job{base, reinterpret_cast<uint16_t*>(data.ptr), n16, k2, sk, sn, active};
    VendorTeam::get().run(active, &job, [](void* ptr, size_t tid) {
      const auto& j = *static_cast<const Job*>(ptr);
      const int t0 = static_cast<int>(static_cast<size_t>(j.n16) * tid / j.active);
      const int t1 = static_cast<int>(static_cast<size_t>(j.n16) * (tid + 1) / j.active);
      const size_t telems = static_cast<size_t>(j.k2) * 32;
      const bool contig_k = (j.sk == 1);
      for (int t = t0; t < t1; ++t) {
        uint16_t* dst = j.out + static_cast<size_t>(t) * telems;
        for (int r = 0; r < 16; ++r) {
          const int row = t * 16 + r;
          const uint16_t* src_row = j.base + static_cast<int64_t>(row) * j.sn;
          if (contig_k) {
            for (int k2i = 0; k2i < j.k2; ++k2i) {
              dst[static_cast<size_t>(k2i) * 32 + r * 2 + 0] = src_row[k2i * 2 + 0];
              dst[static_cast<size_t>(k2i) * 32 + r * 2 + 1] = src_row[k2i * 2 + 1];
            }
          } else {
            for (int k2i = 0; k2i < j.k2; ++k2i) {
              dst[static_cast<size_t>(k2i) * 32 + r * 2 + 0] =
                  j.base[static_cast<int64_t>(k2i * 2 + 0) * j.sk + static_cast<int64_t>(row) * j.sn];
              dst[static_cast<size_t>(k2i) * 32 + r * 2 + 1] =
                  j.base[static_cast<int64_t>(k2i * 2 + 1) * j.sk + static_cast<int64_t>(row) * j.sn];
            }
          }
        }
      }
    });
  }
};
#endif  // FORNACE_VOICE_SME_TYPES_DEFINED

__arm_locally_streaming __arm_new("za")
inline void bfmopa_all_m_x32(const __bf16* x_tiles, const __bf16* wa, const __bf16* wb,
                             const float* bias, float* y, int y_stride, int k2_cnt, int T,
                             bool add_in_place) {
  const svbool_t pg = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  const svfloat32_t vb0 = bias ? svld1_f32(pg32, bias) : svdup_f32(0.0f);
  const svfloat32_t vb1 = bias ? svld1_f32(pg32, bias + 16) : svdup_f32(0.0f);
  const int m16 = (T + 15) >> 4;
  const size_t x_tile_elems = static_cast<size_t>(k2_cnt) * 32;

  for (int mt = 0; mt < m16; mt += 2) {
    const int row0 = mt * 16;
    const int m_valid = std::min(32, T - row0);
    const __bf16* xa = x_tiles + static_cast<size_t>(mt) * x_tile_elems;
    svzero_za();
    if (mt + 1 < m16) {
      const __bf16* xb = xa + x_tile_elems;
      for (int k2 = 0; k2 < k2_cnt; ++k2) {
        const size_t off = static_cast<size_t>(k2) * 32;
        svbfloat16_t x0 = svld1_bf16(pg, xa + off);
        svbfloat16_t x1 = svld1_bf16(pg, xb + off);
        svbfloat16_t w0 = svld1_bf16(pg, wa + off);
        svbfloat16_t w1 = svld1_bf16(pg, wb + off);
        svmopa_za32_bf16_m(0, pg, pg, x0, w0);
        svmopa_za32_bf16_m(1, pg, pg, x0, w1);
        svmopa_za32_bf16_m(2, pg, pg, x1, w0);
        svmopa_za32_bf16_m(3, pg, pg, x1, w1);
      }
      const int r0_end = std::min(16, m_valid);
      const int r1_end = std::max(0, std::min(16, m_valid - 16));
      for (int r = 0; r < r0_end; ++r) {
        svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
        svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
        if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
        float* dst = y + static_cast<size_t>(row0 + r) * y_stride;
        if (add_in_place) {
          v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
          v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
      for (int r = 0; r < r1_end; ++r) {
        svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
        svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
        if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
        float* dst = y + static_cast<size_t>(row0 + 16 + r) * y_stride;
        if (add_in_place) {
          v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
          v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
    } else {
      for (int k2 = 0; k2 < k2_cnt; ++k2) {
        const size_t off = static_cast<size_t>(k2) * 32;
        svbfloat16_t x0 = svld1_bf16(pg, xa + off);
        svbfloat16_t w0 = svld1_bf16(pg, wa + off);
        svbfloat16_t w1 = svld1_bf16(pg, wb + off);
        svmopa_za32_bf16_m(0, pg, pg, x0, w0);
        svmopa_za32_bf16_m(1, pg, pg, x0, w1);
      }
      for (int r = 0; r < m_valid; ++r) {
        svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
        svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
        if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
        float* dst = y + static_cast<size_t>(row0 + r) * y_stride;
        if (add_in_place) {
          v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
          v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
      }
    }
  }
}


// Single-streaming-entry worker loop over all dynamic 32-col output tiles (eliminates >99% of
// smstart/smstop transitions vs calling smopa_all_m_x32 per tile!) with 4x k4 unroll + prefetch.
__arm_locally_streaming __arm_new("za")
inline void smopa_proj_worker(const int8_t* x_tiles, const float* x_sc,
                              const SmeInt8Matrix& mat, const float* bias,
                              float* y, int y_stride, int T, bool add_in_place,
                              std::atomic<int>& cursor) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k4_cnt = mat.K >> 2;
  const int n32_cnt = mat.N >> 5;
  const int m16 = (T + 15) >> 4;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const auto* wb_all = reinterpret_cast<const int8_t*>(mat.data.ptr);
  const float* w_sc_all = mat.scales.data();

  for (int nt32; (nt32 = cursor.fetch_add(1, std::memory_order_relaxed)) < n32_cnt;) {
    const int col0 = nt32 * 32;
    const int8_t* wa = wb_all + static_cast<size_t>(nt32 * 2) * tile_bytes;
    const int8_t* wb = wa + tile_bytes;
    const svfloat32_t vw0 = svld1_f32(pg32, w_sc_all + col0);
    const svfloat32_t vw1 = svld1_f32(pg32, w_sc_all + col0 + 16);
    const svfloat32_t vb0 = bias ? svld1_f32(pg32, bias + col0) : svdup_f32(0.0f);
    const svfloat32_t vb1 = bias ? svld1_f32(pg32, bias + col0 + 16) : svdup_f32(0.0f);

    for (int mt = 0; mt < m16; mt += 2) {
      const int row0 = mt * 16;
      const int m_valid = std::min(32, T - row0);
      const int8_t* xa = x_tiles + static_cast<size_t>(mt) * tile_bytes;
      svzero_za();

      if (mt + 1 < m16) {
        const int8_t* xb = xa + tile_bytes;
        int k4 = 0;
        for (; k4 + 3 < k4_cnt; k4 += 4) {
          const size_t off = static_cast<size_t>(k4) * 64;
          __builtin_prefetch(wa + off + 512, 0, 1);
          __builtin_prefetch(wb + off + 512, 0, 1);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const size_t o = off + static_cast<size_t>(u) * 64;
            const svint8_t x0 = svld1_s8(pg8, xa + o);
            const svint8_t x1 = svld1_s8(pg8, xb + o);
            const svint8_t w0 = svld1_s8(pg8, wa + o);
            const svint8_t w1 = svld1_s8(pg8, wb + o);
            svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
            svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
            svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
            svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
          }
        }
        for (; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t x1 = svld1_s8(pg8, xb + o);
          const svint8_t w0 = svld1_s8(pg8, wa + o);
          const svint8_t w1 = svld1_s8(pg8, wb + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
          svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        for (int r = 0; r < r0_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
          const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
          svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
          svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
          float* dst = y + static_cast<size_t>(row0 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
            v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
            if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          } else if (bias) {
            v0 = svmla_f32_x(pg32, vb0, v0, s0);
            v1 = svmla_f32_x(pg32, vb1, v1, s1);
          } else {
            v0 = svmul_f32_x(pg32, v0, s0);
            v1 = svmul_f32_x(pg32, v1, s1);
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
        for (int r = 0; r < r1_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
          const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
          const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
          svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r));
          svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r));
          float* dst = y + static_cast<size_t>(row0 + 16 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
            v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
            if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          } else if (bias) {
            v0 = svmla_f32_x(pg32, vb0, v0, s0);
            v1 = svmla_f32_x(pg32, vb1, v1, s1);
          } else {
            v0 = svmul_f32_x(pg32, v0, s0);
            v1 = svmul_f32_x(pg32, v1, s1);
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
      } else {
        int k4 = 0;
        for (; k4 + 3 < k4_cnt; k4 += 4) {
          const size_t off = static_cast<size_t>(k4) * 64;
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const size_t o = off + static_cast<size_t>(u) * 64;
            const svint8_t x0 = svld1_s8(pg8, xa + o);
            const svint8_t w0 = svld1_s8(pg8, wa + o);
            const svint8_t w1 = svld1_s8(pg8, wb + o);
            svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
            svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          }
        }
        for (; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t w0 = svld1_s8(pg8, wa + o);
          const svint8_t w1 = svld1_s8(pg8, wb + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
        }
        for (int r = 0; r < m_valid; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
          const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
          svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
          svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
          float* dst = y + static_cast<size_t>(row0 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
            v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
            if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          } else if (bias) {
            v0 = svmla_f32_x(pg32, vb0, v0, s0);
            v1 = svmla_f32_x(pg32, vb1, v1, s1);
          } else {
            v0 = svmul_f32_x(pg32, v0, s0);
            v1 = svmul_f32_x(pg32, v1, s1);
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
      }
    }
  }
}

// Single-streaming-entry BF16 bfmopa worker loop (for SwiGLU down_proj in prefill).
__arm_locally_streaming __arm_new("za")
inline void bfmopa_proj_worker(const __bf16* x_tiles, const SmeBf16Matrix& mat,
                               const float* bias, float* y, int y_stride, int T,
                               bool add_in_place, std::atomic<int>& cursor) {
  const svbool_t pg = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  const int k2_cnt = mat.K >> 1;
  const int n32_cnt = mat.N >> 5;
  const int m16 = (T + 15) >> 4;
  const size_t tile_elems = static_cast<size_t>(k2_cnt) * 32;
  const auto* wb_all = reinterpret_cast<const __bf16*>(mat.data.ptr);

  for (int nt32; (nt32 = cursor.fetch_add(1, std::memory_order_relaxed)) < n32_cnt;) {
    const int col0 = nt32 * 32;
    const __bf16* wa = wb_all + static_cast<size_t>(nt32 * 2) * tile_elems;
    const __bf16* wb = wa + tile_elems;
    const svfloat32_t vb0 = bias ? svld1_f32(pg32, bias + col0) : svdup_f32(0.0f);
    const svfloat32_t vb1 = bias ? svld1_f32(pg32, bias + col0 + 16) : svdup_f32(0.0f);

    for (int mt = 0; mt < m16; mt += 2) {
      const int row0 = mt * 16;
      const int m_valid = std::min(32, T - row0);
      const __bf16* xa = x_tiles + static_cast<size_t>(mt) * tile_elems;
      svzero_za();
      if (mt + 1 < m16) {
        const __bf16* xb = xa + tile_elems;
        int k2 = 0;
        for (; k2 + 3 < k2_cnt; k2 += 4) {
          const size_t off = static_cast<size_t>(k2) * 32;
          __builtin_prefetch(wa + off + 256, 0, 1);
          __builtin_prefetch(wb + off + 256, 0, 1);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const size_t o = off + static_cast<size_t>(u) * 32;
            svbfloat16_t x0 = svld1_bf16(pg, xa + o);
            svbfloat16_t x1 = svld1_bf16(pg, xb + o);
            svbfloat16_t w0 = svld1_bf16(pg, wa + o);
            svbfloat16_t w1 = svld1_bf16(pg, wb + o);
            svmopa_za32_bf16_m(0, pg, pg, x0, w0);
            svmopa_za32_bf16_m(1, pg, pg, x0, w1);
            svmopa_za32_bf16_m(2, pg, pg, x1, w0);
            svmopa_za32_bf16_m(3, pg, pg, x1, w1);
          }
        }
        for (; k2 < k2_cnt; ++k2) {
          const size_t o = static_cast<size_t>(k2) * 32;
          svbfloat16_t x0 = svld1_bf16(pg, xa + o);
          svbfloat16_t x1 = svld1_bf16(pg, xb + o);
          svbfloat16_t w0 = svld1_bf16(pg, wa + o);
          svbfloat16_t w1 = svld1_bf16(pg, wb + o);
          svmopa_za32_bf16_m(0, pg, pg, x0, w0);
          svmopa_za32_bf16_m(1, pg, pg, x0, w1);
          svmopa_za32_bf16_m(2, pg, pg, x1, w0);
          svmopa_za32_bf16_m(3, pg, pg, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        for (int r = 0; r < r0_end; ++r) {
          svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
          svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
          if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          float* dst = y + static_cast<size_t>(row0 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
            v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
        for (int r = 0; r < r1_end; ++r) {
          svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
          svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
          if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          float* dst = y + static_cast<size_t>(row0 + 16 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
            v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
      } else {
        for (int k2 = 0; k2 < k2_cnt; ++k2) {
          const size_t o = static_cast<size_t>(k2) * 32;
          svbfloat16_t x0 = svld1_bf16(pg, xa + o);
          svbfloat16_t w0 = svld1_bf16(pg, wa + o);
          svbfloat16_t w1 = svld1_bf16(pg, wb + o);
          svmopa_za32_bf16_m(0, pg, pg, x0, w0);
          svmopa_za32_bf16_m(1, pg, pg, x0, w1);
        }
        for (int r = 0; r < m_valid; ++r) {
          svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
          svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
          if (bias) { v0 = svadd_f32_x(pg32, v0, vb0); v1 = svadd_f32_x(pg32, v1, vb1); }
          float* dst = y + static_cast<size_t>(row0 + r) * y_stride + col0;
          if (add_in_place) {
            v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
            v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
          }
          svst1_f32(pg32, dst, v0);
          svst1_f32(pg32, dst + 16, v1);
        }
      }
    }
  }
}

// Fused Gate+Up single-streaming-entry worker: loads x0 ONCE and computes BOTH gate (ZA 0,1)
// and up (ZA 2,3) simultaneously in ONE streaming entry across all dynamic col32 tiles!
// Writes g_out[T, 32] and u_out[T, 32] per col32? Even better: computes fast rational/poly SiLU
// OR writes mid_f32[T, inter] directly using fast SVE sigmoid approximation? No - exact exp via
// fast Cody-Waite polynomial in SVE f32 (max error < 1e-6, zero streaming-mode exit!!)!
inline svfloat32_t sve_silu_mul(svbool_t pg32, svfloat32_t g, svfloat32_t u) __arm_streaming {
  const svfloat32_t v_log2e = svdup_f32(1.44269504f);
  const svfloat32_t v_c5 = svdup_f32(1.535336188319500e-4f);
  const svfloat32_t v_c4 = svdup_f32(1.339887440266574e-3f);
  const svfloat32_t v_c3 = svdup_f32(9.618437357674640e-3f);
  const svfloat32_t v_c2 = svdup_f32(5.550332471162809e-2f);
  const svfloat32_t v_c1 = svdup_f32(2.402264791363012e-1f);
  const svfloat32_t v_c0 = svdup_f32(6.931472028550421e-1f);
  const svfloat32_t v_one = svdup_f32(1.0f);
  const svfloat32_t v_lo = svdup_f32(-88.0f);
  const svfloat32_t v_hi = svdup_f32(88.0f);
  svfloat32_t ng = svmin_f32_x(pg32, svmax_f32_x(pg32, svneg_f32_x(pg32, g), v_lo), v_hi);
  svfloat32_t x = svmul_f32_x(pg32, ng, v_log2e);
  svfloat32_t ip = svrinta_f32_x(pg32, x);
  svfloat32_t fp = svsub_f32_x(pg32, x, ip);
  svfloat32_t p = svmla_f32_x(pg32, v_c4, v_c5, fp);
  p = svmla_f32_x(pg32, v_c3, p, fp);
  p = svmla_f32_x(pg32, v_c2, p, fp);
  p = svmla_f32_x(pg32, v_c1, p, fp);
  p = svmla_f32_x(pg32, v_c0, p, fp);
  p = svmla_f32_x(pg32, v_one, p, fp);
  svint32_t e = svcvt_s32_f32_x(pg32, ip);
  svfloat32_t scale = svreinterpret_f32_s32(svlsl_n_s32_x(pg32, svadd_n_s32_x(pg32, e, 127), 23));
  svfloat32_t exp_ng = svmul_f32_x(pg32, p, scale);
  svfloat32_t denom = svadd_f32_x(pg32, v_one, exp_ng);
  return svmul_f32_x(pg32, svdiv_f32_x(pg32, g, denom), u);
}

__arm_locally_streaming __arm_new("za")
inline void smopa_gu_swiglu_f32_worker(const int8_t* x_tiles, const float* x_sc,
                                       const SmeInt8Matrix& gu_mat, float* mid_f32,
                                       int inter, int T, std::atomic<int>& cursor) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k4_cnt = gu_mat.K >> 2;
  const int col32_cnt = inter >> 5;
  const int up_base_tile16 = inter >> 4;
  const int m16 = (T + 15) >> 4;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const auto* wb_all = reinterpret_cast<const int8_t*>(gu_mat.data.ptr);
  const float* w_sc = gu_mat.scales.data();

  alignas(64) float g_buf[32 * 32];
  for (int col32; (col32 = cursor.fetch_add(1, std::memory_order_relaxed)) < col32_cnt;) {
    const int col0 = col32 * 32;
    const int8_t* ga = wb_all + static_cast<size_t>(col32 * 2) * tile_bytes;
    const int8_t* gb = ga + tile_bytes;
    const int8_t* ua = wb_all + static_cast<size_t>(up_base_tile16 + col32 * 2) * tile_bytes;
    const int8_t* ub = ua + tile_bytes;
    const svfloat32_t vwg0 = svld1_f32(pg32, w_sc + col0);
    const svfloat32_t vwg1 = svld1_f32(pg32, w_sc + col0 + 16);
    const svfloat32_t vwu0 = svld1_f32(pg32, w_sc + inter + col0);
    const svfloat32_t vwu1 = svld1_f32(pg32, w_sc + inter + col0 + 16);

    for (int mt = 0; mt < m16; mt += 2) {
      const int row0 = mt * 16;
      const int m_valid = std::min(32, T - row0);
      const int8_t* xa = x_tiles + static_cast<size_t>(mt) * tile_bytes;
      const bool has_b = (mt + 1 < m16);
      const int8_t* xb = has_b ? (xa + tile_bytes) : nullptr;

      svzero_za();
      if (has_b) {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t x1 = svld1_s8(pg8, xb + o);
          const svint8_t w0 = svld1_s8(pg8, ga + o);
          const svint8_t w1 = svld1_s8(pg8, gb + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
          svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        for (int r = 0; r < r0_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svst1_f32(pg32, g_buf + r * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + r * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
        for (int r = 0; r < r1_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
          svst1_f32(pg32, g_buf + (16 + r) * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + (16 + r) * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
      } else {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ga + o));
          svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, gb + o));
        }
        for (int r = 0; r < m_valid; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svst1_f32(pg32, g_buf + r * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + r * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
      }

      svzero_za();
      if (has_b) {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t x1 = svld1_s8(pg8, xb + o);
          const svint8_t w0 = svld1_s8(pg8, ua + o);
          const svint8_t w1 = svld1_s8(pg8, ub + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
          svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        for (int r = 0; r < r0_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwu1, sx));
          float* dst = mid_f32 + static_cast<size_t>(row0 + r) * inter + col0;
          svst1_f32(pg32, dst, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32), u0));
          svst1_f32(pg32, dst + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32 + 16), u1));
        }
        for (int r = 0; r < r1_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r)), svmul_f32_x(pg32, vwu1, sx));
          float* dst = mid_f32 + static_cast<size_t>(row0 + 16 + r) * inter + col0;
          svst1_f32(pg32, dst, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + (16 + r) * 32), u0));
          svst1_f32(pg32, dst + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + (16 + r) * 32 + 16), u1));
        }
      } else {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ua + o));
          svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, ub + o));
        }
        for (int r = 0; r < m_valid; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwu1, sx));
          float* dst = mid_f32 + static_cast<size_t>(row0 + r) * inter + col0;
          svst1_f32(pg32, dst, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32), u0));
          svst1_f32(pg32, dst + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32 + 16), u1));
        }
      }
    }
  }
}

__arm_locally_streaming __arm_new("za")
inline void smopa_gu_swiglu_bf16_worker(const int8_t* x_tiles, const float* x_sc,
                                        const SmeInt8Matrix& gu_mat, uint16_t* mid_sme,
                                        int inter, int T, std::atomic<int>& cursor) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k4_cnt = gu_mat.K >> 2;
  const int col32_cnt = inter >> 5;
  const int up_base_tile16 = inter >> 4;
  const int m16 = (T + 15) >> 4;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const size_t mid_tile_elems = static_cast<size_t>(inter >> 1) * 32;
  const auto* wb_all = reinterpret_cast<const int8_t*>(gu_mat.data.ptr);
  const float* w_sc = gu_mat.scales.data();

  alignas(64) float g_buf[32 * 32];
  alignas(64) float mv32[32];
  for (int col32; (col32 = cursor.fetch_add(1, std::memory_order_relaxed)) < col32_cnt;) {
    const int col0 = col32 * 32;
    const int k2_base = col32 * 16;
    const int8_t* ga = wb_all + static_cast<size_t>(col32 * 2) * tile_bytes;
    const int8_t* gb = ga + tile_bytes;
    const int8_t* ua = wb_all + static_cast<size_t>(up_base_tile16 + col32 * 2) * tile_bytes;
    const int8_t* ub = ua + tile_bytes;
    const svfloat32_t vwg0 = svld1_f32(pg32, w_sc + col0);
    const svfloat32_t vwg1 = svld1_f32(pg32, w_sc + col0 + 16);
    const svfloat32_t vwu0 = svld1_f32(pg32, w_sc + inter + col0);
    const svfloat32_t vwu1 = svld1_f32(pg32, w_sc + inter + col0 + 16);

    for (int mt = 0; mt < m16; mt += 2) {
      const int row0 = mt * 16;
      const int m_valid = std::min(32, T - row0);
      const int8_t* xa = x_tiles + static_cast<size_t>(mt) * tile_bytes;
      const bool has_b = (mt + 1 < m16);
      const int8_t* xb = has_b ? (xa + tile_bytes) : nullptr;

      svzero_za();
      if (has_b) {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t x1 = svld1_s8(pg8, xb + o);
          const svint8_t w0 = svld1_s8(pg8, ga + o);
          const svint8_t w1 = svld1_s8(pg8, gb + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
          svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        for (int r = 0; r < r0_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svst1_f32(pg32, g_buf + r * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + r * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
        for (int r = 0; r < r1_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
          svst1_f32(pg32, g_buf + (16 + r) * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + (16 + r) * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
      } else {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ga + o));
          svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, gb + o));
        }
        for (int r = 0; r < m_valid; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svst1_f32(pg32, g_buf + r * 32, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwg0, sx)));
          svst1_f32(pg32, g_buf + r * 32 + 16, svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwg1, sx)));
        }
      }

      svzero_za();
      if (has_b) {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          const svint8_t x1 = svld1_s8(pg8, xb + o);
          const svint8_t w0 = svld1_s8(pg8, ua + o);
          const svint8_t w1 = svld1_s8(pg8, ub + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, w0);
          svmopa_za32_s8_m(1, pg8, pg8, x0, w1);
          svmopa_za32_s8_m(2, pg8, pg8, x1, w0);
          svmopa_za32_s8_m(3, pg8, pg8, x1, w1);
        }
        const int r0_end = std::min(16, m_valid);
        const int r1_end = std::max(0, std::min(16, m_valid - 16));
        uint16_t* dst0 = mid_sme + static_cast<size_t>(mt) * mid_tile_elems + static_cast<size_t>(k2_base) * 32;
        uint16_t* dst1 = mid_sme + static_cast<size_t>(mt + 1) * mid_tile_elems + static_cast<size_t>(k2_base) * 32;
        for (int r = 0; r < r0_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwu1, sx));
          svst1_f32(pg32, mv32, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32), u0));
          svst1_f32(pg32, mv32 + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32 + 16), u1));
          for (int k2i = 0; k2i < 16; ++k2i) {
            dst0[static_cast<size_t>(k2i) * 32 + r * 2 + 0] = qdot::f32_to_bf16(mv32[k2i * 2 + 0]);
            dst0[static_cast<size_t>(k2i) * 32 + r * 2 + 1] = qdot::f32_to_bf16(mv32[k2i * 2 + 1]);
          }
        }
        for (int r = 0; r < r1_end; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + 16 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r)), svmul_f32_x(pg32, vwu1, sx));
          svst1_f32(pg32, mv32, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + (16 + r) * 32), u0));
          svst1_f32(pg32, mv32 + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + (16 + r) * 32 + 16), u1));
          for (int k2i = 0; k2i < 16; ++k2i) {
            dst1[static_cast<size_t>(k2i) * 32 + r * 2 + 0] = qdot::f32_to_bf16(mv32[k2i * 2 + 0]);
            dst1[static_cast<size_t>(k2i) * 32 + r * 2 + 1] = qdot::f32_to_bf16(mv32[k2i * 2 + 1]);
          }
        }
      } else {
        for (int k4 = 0; k4 < k4_cnt; ++k4) {
          const size_t o = static_cast<size_t>(k4) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ua + o));
          svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, ub + o));
        }
        uint16_t* dst0 = mid_sme + static_cast<size_t>(mt) * mid_tile_elems + static_cast<size_t>(k2_base) * 32;
        for (int r = 0; r < m_valid; ++r) {
          const svfloat32_t sx = svdup_f32(x_sc[row0 + r]);
          svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwu0, sx));
          svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwu1, sx));
          svst1_f32(pg32, mv32, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32), u0));
          svst1_f32(pg32, mv32 + 16, sve_silu_mul(pg32, svld1_f32(pg32, g_buf + r * 32 + 16), u1));
          for (int k2i = 0; k2i < 16; ++k2i) {
            dst0[static_cast<size_t>(k2i) * 32 + r * 2 + 0] = qdot::f32_to_bf16(mv32[k2i * 2 + 0]);
            dst0[static_cast<size_t>(k2i) * 32 + r * 2 + 1] = qdot::f32_to_bf16(mv32[k2i * 2 + 1]);
          }
        }
      }
    }
  }
}


// Ultra-fast single-tile (M <= 16) SME2 INT8 worker using ALL 4 ZA tiles for 64 output cols at once!
// Built for DiT MeanFlow & Aggregator (M = 1..12): zero m16 loop, 4x weight reuse of x0 in L1,
// ONE single streaming-mode entry per projection per thread!
__arm_locally_streaming __arm_new("za")
inline void smopa_m16_x64_worker(const int8_t* x_tile, const float* x_sc,
                                 const SmeInt8Matrix& mat, const float* bias,
                                 float* y, int y_stride, int M, bool add_in_place,
                                 std::atomic<int>& cursor) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k4_cnt = mat.K >> 2;
  const int n64_cnt = mat.N >> 6;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const auto* wb_all = reinterpret_cast<const int8_t*>(mat.data.ptr);
  const float* w_sc_all = mat.scales.data();

  for (int nt64; (nt64 = cursor.fetch_add(1, std::memory_order_relaxed)) < n64_cnt;) {
    const int col0 = nt64 * 64;
    const int8_t* w0p = wb_all + static_cast<size_t>(nt64 * 4 + 0) * tile_bytes;
    const int8_t* w1p = w0p + tile_bytes;
    const int8_t* w2p = w1p + tile_bytes;
    const int8_t* w3p = w2p + tile_bytes;

    svzero_za();
    int k4 = 0;
    for (; k4 + 3 < k4_cnt; k4 += 4) {
      const size_t off = static_cast<size_t>(k4) * 64;
      __builtin_prefetch(w0p + off + 512, 0, 1);
      __builtin_prefetch(w1p + off + 512, 0, 1);
      __builtin_prefetch(w2p + off + 512, 0, 1);
      __builtin_prefetch(w3p + off + 512, 0, 1);
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const size_t o = off + static_cast<size_t>(u) * 64;
        const svint8_t x0 = svld1_s8(pg8, x_tile + o);
        svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, w0p + o));
        svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, w1p + o));
        svmopa_za32_s8_m(2, pg8, pg8, x0, svld1_s8(pg8, w2p + o));
        svmopa_za32_s8_m(3, pg8, pg8, x0, svld1_s8(pg8, w3p + o));
      }
    }
    for (; k4 < k4_cnt; ++k4) {
      const size_t o = static_cast<size_t>(k4) * 64;
      const svint8_t x0 = svld1_s8(pg8, x_tile + o);
      svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, w0p + o));
      svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, w1p + o));
      svmopa_za32_s8_m(2, pg8, pg8, x0, svld1_s8(pg8, w2p + o));
      svmopa_za32_s8_m(3, pg8, pg8, x0, svld1_s8(pg8, w3p + o));
    }

    const svfloat32_t vw0 = svld1_f32(pg32, w_sc_all + col0);
    const svfloat32_t vw1 = svld1_f32(pg32, w_sc_all + col0 + 16);
    const svfloat32_t vw2 = svld1_f32(pg32, w_sc_all + col0 + 32);
    const svfloat32_t vw3 = svld1_f32(pg32, w_sc_all + col0 + 48);
    const svfloat32_t vb0 = bias ? svld1_f32(pg32, bias + col0) : svdup_f32(0.0f);
    const svfloat32_t vb1 = bias ? svld1_f32(pg32, bias + col0 + 16) : svdup_f32(0.0f);
    const svfloat32_t vb2 = bias ? svld1_f32(pg32, bias + col0 + 32) : svdup_f32(0.0f);
    const svfloat32_t vb3 = bias ? svld1_f32(pg32, bias + col0 + 48) : svdup_f32(0.0f);

    for (int r = 0; r < M; ++r) {
      const svfloat32_t sx = svdup_f32(x_sc[r]);
      const svfloat32_t s0 = svmul_f32_x(pg32, vw0, sx);
      const svfloat32_t s1 = svmul_f32_x(pg32, vw1, sx);
      const svfloat32_t s2 = svmul_f32_x(pg32, vw2, sx);
      const svfloat32_t s3 = svmul_f32_x(pg32, vw3, sx);
      svfloat32_t v0 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r));
      svfloat32_t v1 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r));
      svfloat32_t v2 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r));
      svfloat32_t v3 = svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r));
      float* dst = y + static_cast<size_t>(r) * y_stride + col0;
      if (add_in_place) {
        v0 = svmla_f32_x(pg32, svld1_f32(pg32, dst), v0, s0);
        v1 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 16), v1, s1);
        v2 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 32), v2, s2);
        v3 = svmla_f32_x(pg32, svld1_f32(pg32, dst + 48), v3, s3);
        if (bias) {
          v0 = svadd_f32_x(pg32, v0, vb0);
          v1 = svadd_f32_x(pg32, v1, vb1);
          v2 = svadd_f32_x(pg32, v2, vb2);
          v3 = svadd_f32_x(pg32, v3, vb3);
        }
      } else if (bias) {
        v0 = svmla_f32_x(pg32, vb0, v0, s0);
        v1 = svmla_f32_x(pg32, vb1, v1, s1);
        v2 = svmla_f32_x(pg32, vb2, v2, s2);
        v3 = svmla_f32_x(pg32, vb3, v3, s3);
      } else {
        v0 = svmul_f32_x(pg32, v0, s0);
        v1 = svmul_f32_x(pg32, v1, s1);
        v2 = svmul_f32_x(pg32, v2, s2);
        v3 = svmul_f32_x(pg32, v3, s3);
      }
      svst1_f32(pg32, dst, v0);
      svst1_f32(pg32, dst + 16, v1);
      svst1_f32(pg32, dst + 32, v2);
      svst1_f32(pg32, dst + 48, v3);
    }
  }
}


// 4-ZA-tile single-streaming-entry Gate+Up worker: loads x0 ONCE and computes BOTH
// gate[col0..col0+31] (ZA0, ZA1) AND up[col0..col0+31] (ZA2, ZA3) in ONE pass!
// Cuts x_sme traffic 2x and eliminates all per-tile smstart/smstop transitions.
// SwiGLU + BF16 pack runs outside streaming mode using fast NEON simd::float8.
__arm_locally_streaming __arm_new("za")
inline void smopa_gu_split_worker(const int8_t* x_tiles, const float* x_sc,
                                  const SmeInt8Matrix& gu_mat,
                                  float* gate_out, float* up_out,
                                  int inter, int T, std::atomic<int>& cursor) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int k4_cnt = gu_mat.K >> 2;
  const int col32_cnt = inter >> 5;
  const int up_base_tile16 = inter >> 4;
  const int m16 = (T + 15) >> 4;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const auto* wb_all = reinterpret_cast<const int8_t*>(gu_mat.data.ptr);
  const float* w_sc = gu_mat.scales.data();

  for (int col32; (col32 = cursor.fetch_add(1, std::memory_order_relaxed)) < col32_cnt;) {
    const int col0 = col32 * 32;
    const int8_t* ga = wb_all + static_cast<size_t>(col32 * 2) * tile_bytes;
    const int8_t* gb = ga + tile_bytes;
    const int8_t* ua = wb_all + static_cast<size_t>(up_base_tile16 + col32 * 2) * tile_bytes;
    const int8_t* ub = ua + tile_bytes;
    const svfloat32_t vwg0 = svld1_f32(pg32, w_sc + col0);
    const svfloat32_t vwg1 = svld1_f32(pg32, w_sc + col0 + 16);
    const svfloat32_t vwu0 = svld1_f32(pg32, w_sc + inter + col0);
    const svfloat32_t vwu1 = svld1_f32(pg32, w_sc + inter + col0 + 16);

    for (int mt = 0; mt < m16; ++mt) {
      const int row0 = mt * 16;
      const int m_valid = std::min(16, T - row0);
      const int8_t* xa = x_tiles + static_cast<size_t>(mt) * tile_bytes;
      svzero_za();
      int k4 = 0;
      for (; k4 + 3 < k4_cnt; k4 += 4) {
        const size_t off = static_cast<size_t>(k4) * 64;
        __builtin_prefetch(ga + off + 512, 0, 1);
        __builtin_prefetch(gb + off + 512, 0, 1);
        __builtin_prefetch(ua + off + 512, 0, 1);
        __builtin_prefetch(ub + off + 512, 0, 1);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const size_t o = off + static_cast<size_t>(u) * 64;
          const svint8_t x0 = svld1_s8(pg8, xa + o);
          svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ga + o));
          svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, gb + o));
          svmopa_za32_s8_m(2, pg8, pg8, x0, svld1_s8(pg8, ua + o));
          svmopa_za32_s8_m(3, pg8, pg8, x0, svld1_s8(pg8, ub + o));
        }
      }
      for (; k4 < k4_cnt; ++k4) {
        const size_t o = static_cast<size_t>(k4) * 64;
        const svint8_t x0 = svld1_s8(pg8, xa + o);
        svmopa_za32_s8_m(0, pg8, pg8, x0, svld1_s8(pg8, ga + o));
        svmopa_za32_s8_m(1, pg8, pg8, x0, svld1_s8(pg8, gb + o));
        svmopa_za32_s8_m(2, pg8, pg8, x0, svld1_s8(pg8, ua + o));
        svmopa_za32_s8_m(3, pg8, pg8, x0, svld1_s8(pg8, ub + o));
      }
      for (int r = 0; r < m_valid; ++r) {
        const int t = row0 + r;
        const svfloat32_t sx = svdup_f32(x_sc[t]);
        svfloat32_t g0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r)), svmul_f32_x(pg32, vwg0, sx));
        svfloat32_t g1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r)), svmul_f32_x(pg32, vwg1, sx));
        svfloat32_t u0 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r)), svmul_f32_x(pg32, vwu0, sx));
        svfloat32_t u1 = svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r)), svmul_f32_x(pg32, vwu1, sx));
        float* gd = gate_out + static_cast<size_t>(t) * inter + col0;
        float* ud = up_out + static_cast<size_t>(t) * inter + col0;
        svst1_f32(pg32, gd, g0);
        svst1_f32(pg32, gd + 16, g1);
        svst1_f32(pg32, ud, u0);
        svst1_f32(pg32, ud + 16, u1);
      }
    }
  }
}

// 4-ZA-tile single-streaming-entry exact BF16 Down worker (64 cols at once -> 2x less mid_sme traffic!).
__arm_locally_streaming __arm_new("za")
inline void bfmopa_x64_worker(const __bf16* x_tiles, const SmeBf16Matrix& mat,
                              float* y, int y_stride, int T,
                              bool add_in_place, std::atomic<int>& cursor) {
  const svbool_t pg = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  const int k2_cnt = mat.K >> 1;
  const int n64_cnt = mat.N >> 6;
  const int m16 = (T + 15) >> 4;
  const size_t tile_elems = static_cast<size_t>(k2_cnt) * 32;
  const auto* wb_all = reinterpret_cast<const __bf16*>(mat.data.ptr);

  for (int nt64; (nt64 = cursor.fetch_add(1, std::memory_order_relaxed)) < n64_cnt;) {
    const int col0 = nt64 * 64;
    const __bf16* w0p = wb_all + static_cast<size_t>(nt64 * 4 + 0) * tile_elems;
    const __bf16* w1p = w0p + tile_elems;
    const __bf16* w2p = w1p + tile_elems;
    const __bf16* w3p = w2p + tile_elems;

    for (int mt = 0; mt < m16; ++mt) {
      const int row0 = mt * 16;
      const int m_valid = std::min(16, T - row0);
      const __bf16* xa = x_tiles + static_cast<size_t>(mt) * tile_elems;
      svzero_za();
      int k2 = 0;
      for (; k2 + 3 < k2_cnt; k2 += 4) {
        const size_t off = static_cast<size_t>(k2) * 32;
        __builtin_prefetch(w0p + off + 256, 0, 1);
        __builtin_prefetch(w1p + off + 256, 0, 1);
        __builtin_prefetch(w2p + off + 256, 0, 1);
        __builtin_prefetch(w3p + off + 256, 0, 1);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const size_t o = off + static_cast<size_t>(u) * 32;
          const svbfloat16_t x0 = svld1_bf16(pg, xa + o);
          svmopa_za32_bf16_m(0, pg, pg, x0, svld1_bf16(pg, w0p + o));
          svmopa_za32_bf16_m(1, pg, pg, x0, svld1_bf16(pg, w1p + o));
          svmopa_za32_bf16_m(2, pg, pg, x0, svld1_bf16(pg, w2p + o));
          svmopa_za32_bf16_m(3, pg, pg, x0, svld1_bf16(pg, w3p + o));
        }
      }
      for (; k2 < k2_cnt; ++k2) {
        const size_t o = static_cast<size_t>(k2) * 32;
        const svbfloat16_t x0 = svld1_bf16(pg, xa + o);
        svmopa_za32_bf16_m(0, pg, pg, x0, svld1_bf16(pg, w0p + o));
        svmopa_za32_bf16_m(1, pg, pg, x0, svld1_bf16(pg, w1p + o));
        svmopa_za32_bf16_m(2, pg, pg, x0, svld1_bf16(pg, w2p + o));
        svmopa_za32_bf16_m(3, pg, pg, x0, svld1_bf16(pg, w3p + o));
      }
      for (int r = 0; r < m_valid; ++r) {
        svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
        svfloat32_t v1 = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
        svfloat32_t v2 = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
        svfloat32_t v3 = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
        float* dst = y + static_cast<size_t>(row0 + r) * y_stride + col0;
        if (add_in_place) {
          v0 = svadd_f32_x(pg32, v0, svld1_f32(pg32, dst));
          v1 = svadd_f32_x(pg32, v1, svld1_f32(pg32, dst + 16));
          v2 = svadd_f32_x(pg32, v2, svld1_f32(pg32, dst + 32));
          v3 = svadd_f32_x(pg32, v3, svld1_f32(pg32, dst + 48));
        }
        svst1_f32(pg32, dst, v0);
        svst1_f32(pg32, dst + 16, v1);
        svst1_f32(pg32, dst + 32, v2);
        svst1_f32(pg32, dst + 48, v3);
      }
    }
  }
}


// 4m x 1n (64 rows x 16 cols) single-streaming-entry BF16 bfmopa worker:
// Loads weight tile w0 (209 MB down_w!) ONCE for 64 rows (x0..x3 -> ZA0..ZA3), cutting weight DRAM reads 2x!
__arm_locally_streaming __arm_new("za")
inline void bfmopa_4m_x16_worker(const __bf16* x_tiles, const SmeBf16Matrix& mat,
                                 float* y, int y_stride, int T,
                                 bool add_in_place, std::atomic<int>& cursor) {
  const svbool_t pg = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  const int k2_cnt = mat.K >> 1;
  const int n16_cnt = mat.N >> 4;
  const int m16 = (T + 15) >> 4;
  const size_t tile_elems = static_cast<size_t>(k2_cnt) * 32;
  const auto* wb_all = reinterpret_cast<const __bf16*>(mat.data.ptr);

  for (int nt16; (nt16 = cursor.fetch_add(1, std::memory_order_relaxed)) < n16_cnt;) {
    const int col0 = nt16 * 16;
    const __bf16* wp = wb_all + static_cast<size_t>(nt16) * tile_elems;

    for (int mt = 0; mt < m16; mt += 4) {
      const int rem_tiles = std::min(4, m16 - mt);
      const __bf16* x0p = x_tiles + static_cast<size_t>(mt + 0) * tile_elems;
      const __bf16* x1p = (rem_tiles > 1) ? (x0p + tile_elems) : x0p;
      const __bf16* x2p = (rem_tiles > 2) ? (x1p + tile_elems) : x0p;
      const __bf16* x3p = (rem_tiles > 3) ? (x2p + tile_elems) : x0p;

      svzero_za();
      if (rem_tiles == 4) {
        int k2 = 0;
        for (; k2 + 3 < k2_cnt; k2 += 4) {
          const size_t off = static_cast<size_t>(k2) * 32;
          __builtin_prefetch(wp + off + 256, 0, 1);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const size_t o = off + static_cast<size_t>(u) * 32;
            const svbfloat16_t w0 = svld1_bf16(pg, wp + o);
            svmopa_za32_bf16_m(0, pg, pg, svld1_bf16(pg, x0p + o), w0);
            svmopa_za32_bf16_m(1, pg, pg, svld1_bf16(pg, x1p + o), w0);
            svmopa_za32_bf16_m(2, pg, pg, svld1_bf16(pg, x2p + o), w0);
            svmopa_za32_bf16_m(3, pg, pg, svld1_bf16(pg, x3p + o), w0);
          }
        }
        for (; k2 < k2_cnt; ++k2) {
          const size_t o = static_cast<size_t>(k2) * 32;
          const svbfloat16_t w0 = svld1_bf16(pg, wp + o);
          svmopa_za32_bf16_m(0, pg, pg, svld1_bf16(pg, x0p + o), w0);
          svmopa_za32_bf16_m(1, pg, pg, svld1_bf16(pg, x1p + o), w0);
          svmopa_za32_bf16_m(2, pg, pg, svld1_bf16(pg, x2p + o), w0);
          svmopa_za32_bf16_m(3, pg, pg, svld1_bf16(pg, x3p + o), w0);
        }
      } else {
        for (int k2 = 0; k2 < k2_cnt; ++k2) {
          const size_t o = static_cast<size_t>(k2) * 32;
          const svbfloat16_t w0 = svld1_bf16(pg, wp + o);
          svmopa_za32_bf16_m(0, pg, pg, svld1_bf16(pg, x0p + o), w0);
          if (rem_tiles > 1) svmopa_za32_bf16_m(1, pg, pg, svld1_bf16(pg, x1p + o), w0);
          if (rem_tiles > 2) svmopa_za32_bf16_m(2, pg, pg, svld1_bf16(pg, x2p + o), w0);
        }
      }
      for (int ti = 0; ti < rem_tiles; ++ti) {
        const int r0 = (mt + ti) * 16;
        const int rv = std::min(16, T - r0);
        for (int r = 0; r < rv; ++r) {
          svfloat32_t v;
          if (ti == 0) v = svread_hor_za32_f32_m(svundef_f32(), pg32, 0, r);
          else if (ti == 1) v = svread_hor_za32_f32_m(svundef_f32(), pg32, 1, r);
          else if (ti == 2) v = svread_hor_za32_f32_m(svundef_f32(), pg32, 2, r);
          else v = svread_hor_za32_f32_m(svundef_f32(), pg32, 3, r);
          float* dst = y + static_cast<size_t>(r0 + r) * y_stride + col0;
          if (add_in_place) v = svadd_f32_x(pg32, v, svld1_f32(pg32, dst));
          svst1_f32(pg32, dst, v);
        }
      }
    }
  }
}

// 4m x 1n (64 rows x 16 cols) INT8 smopa helper: 2x fewer weight reads for large T (>= 64)!
__arm_locally_streaming __arm_new("za")
inline void smopa_all_m_4x16(const int8_t* x_tiles, const float* x_sc,
                             const int8_t* wp, const float* w_sc,
                             float* y, int y_stride, int k4_cnt, int T) {
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const int m16 = (T + 15) >> 4;
  const size_t tile_bytes = static_cast<size_t>(k4_cnt) * 64;
  const svfloat32_t vw = svld1_f32(pg32, w_sc);

  for (int mt = 0; mt < m16; mt += 4) {
    const int rem_tiles = std::min(4, m16 - mt);
    const int8_t* x0p = x_tiles + static_cast<size_t>(mt + 0) * tile_bytes;
    const int8_t* x1p = (rem_tiles > 1) ? (x0p + tile_bytes) : x0p;
    const int8_t* x2p = (rem_tiles > 2) ? (x1p + tile_bytes) : x0p;
    const int8_t* x3p = (rem_tiles > 3) ? (x2p + tile_bytes) : x0p;
    svzero_za();
    if (rem_tiles == 4) {
      int k4 = 0;
      for (; k4 + 3 < k4_cnt; k4 += 4) {
        const size_t off = static_cast<size_t>(k4) * 64;
        __builtin_prefetch(wp + off + 512, 0, 1);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const size_t o = off + static_cast<size_t>(u) * 64;
          const svint8_t w0 = svld1_s8(pg8, wp + o);
          svmopa_za32_s8_m(0, pg8, pg8, svld1_s8(pg8, x0p + o), w0);
          svmopa_za32_s8_m(1, pg8, pg8, svld1_s8(pg8, x1p + o), w0);
          svmopa_za32_s8_m(2, pg8, pg8, svld1_s8(pg8, x2p + o), w0);
          svmopa_za32_s8_m(3, pg8, pg8, svld1_s8(pg8, x3p + o), w0);
        }
      }
      for (; k4 < k4_cnt; ++k4) {
        const size_t o = static_cast<size_t>(k4) * 64;
        const svint8_t w0 = svld1_s8(pg8, wp + o);
        svmopa_za32_s8_m(0, pg8, pg8, svld1_s8(pg8, x0p + o), w0);
        svmopa_za32_s8_m(1, pg8, pg8, svld1_s8(pg8, x1p + o), w0);
        svmopa_za32_s8_m(2, pg8, pg8, svld1_s8(pg8, x2p + o), w0);
        svmopa_za32_s8_m(3, pg8, pg8, svld1_s8(pg8, x3p + o), w0);
      }
    } else {
      for (int k4 = 0; k4 < k4_cnt; ++k4) {
        const size_t o = static_cast<size_t>(k4) * 64;
        const svint8_t w0 = svld1_s8(pg8, wp + o);
        svmopa_za32_s8_m(0, pg8, pg8, svld1_s8(pg8, x0p + o), w0);
        if (rem_tiles > 1) svmopa_za32_s8_m(1, pg8, pg8, svld1_s8(pg8, x1p + o), w0);
        if (rem_tiles > 2) svmopa_za32_s8_m(2, pg8, pg8, svld1_s8(pg8, x2p + o), w0);
      }
    }
    for (int ti = 0; ti < rem_tiles; ++ti) {
      const int r0 = (mt + ti) * 16;
      const int rv = std::min(16, T - r0);
      for (int r = 0; r < rv; ++r) {
        svint32_t vi;
        if (ti == 0) vi = svread_hor_za32_s32_m(svundef_s32(), pg32, 0, r);
        else if (ti == 1) vi = svread_hor_za32_s32_m(svundef_s32(), pg32, 1, r);
        else if (ti == 2) vi = svread_hor_za32_s32_m(svundef_s32(), pg32, 2, r);
        else vi = svread_hor_za32_s32_m(svundef_s32(), pg32, 3, r);
        const svfloat32_t sc = svmul_f32_x(pg32, vw, svdup_f32(x_sc[r0 + r]));
        svst1_f32(pg32, y + static_cast<size_t>(r0 + r) * y_stride,
                  svmul_f32_x(pg32, svcvt_f32_s32_x(pg32, vi), sc));
      }
    }
  }
}

}  // namespace sme_bf16
}  // namespace fornace_voice
#endif
