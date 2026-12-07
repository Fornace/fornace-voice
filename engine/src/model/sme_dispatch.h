#pragma once

// Baseline armv8.5-a (M1+) header declaring SME/SME2 matrix layouts and out-of-line
// kernel entrypoints implemented strictly in sme_dispatch_kernels.cpp (-march=...+sme+sme2).
// ZERO <arm_sme.h>, ZERO <arm_sve.h>, ZERO __bf16 in this header.

#include <arm_neon.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include <mlx/mlx.h>

#include "model/quant_sdot.h"
#include "model/vendor_team.h"

#ifdef FORNACE_VOICE_CPU_ONLY
namespace fornace_voice::sme_bf16 {

// Weight layout for SME2 int8 smopa:
// W [N, K] (stored as w_kn [K, N]) quantized per output column to int8.
// Packed into N/16 vertical tiles of 16 cols x K (in K/4 blocks of 4 consecutive K elements).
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
    scales.resize(static_cast<size_t>(n));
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
      std::vector<float> row_f32(static_cast<size_t>(j.k));
      const bool contig_k = (j.sk == 1);
      for (int t = t0; t < t1; ++t) {
        int8_t* dst = j.out + static_cast<size_t>(t) * tbytes;
        for (int r = 0; r < 16; ++r) {
          const int row = t * 16 + r;
          const uint16_t* src_row = j.base + static_cast<int64_t>(row) * j.sn;
          float amax = 0.0f;
          if (contig_k) {
            float32x4_t vmax = vdupq_n_f32(0.0f);
            for (int ki = 0; ki < j.k; ki += 4) {
              uint16x4_t u = vld1_u16(src_row + ki);
              float32x4_t f = vreinterpretq_f32_u32(vshll_n_u16(u, 16));
              vst1q_f32(row_f32.data() + ki, f);
              vmax = vmaxq_f32(vmax, vabsq_f32(f));
            }
            amax = vmaxvq_f32(vmax);
          } else {
            for (int ki = 0; ki < j.k; ++ki) {
              uint32_t bits = static_cast<uint32_t>(
                  j.base[static_cast<int64_t>(ki) * j.sk + static_cast<int64_t>(row) * j.sn]) << 16;
              float f;
              std::memcpy(&f, &bits, 4);
              row_f32[ki] = f;
              amax = std::max(amax, std::fabs(f));
            }
          }
          const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
          const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          j.scales[row] = sc;
          const float32x4_t vinv = vdupq_n_f32(inv);
          for (int k4i = 0; k4i < j.k4; ++k4i) {
            float32x4_t f = vmulq_f32(vld1q_f32(row_f32.data() + k4i * 4), vinv);
            int32x4_t q32 = vcvtnq_s32_f32(f);
            int16x4_t q16 = vqmovn_s32(q32);
            int8x8_t q8 = vqmovn_s16(vcombine_s16(q16, q16));
            uint32_t packed4 = vget_lane_u32(vreinterpret_u32_s8(q8), 0);
            std::memcpy(dst + static_cast<size_t>(k4i) * 64 + r * 4, &packed4, 4);
          }
        }
      }
    });
  }
};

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

// Baseline armv8.5-a NEON row packer for SME2 int8 tiles (no SME instructions).
inline float pack_f32_to_int8_tile_row(const float* x, int K, int8_t* tile_dst, int r) {
  float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
  int ki = 0;
  for (; ki + 7 < K; ki += 8) {
    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + ki)));
    vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + ki + 4)));
  }
  vmax0 = vmaxq_f32(vmax0, vmax1);
  for (; ki < K; ki += 4) vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + ki)));
  const float amax = vmaxvq_f32(vmax0);
  const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const float32x4_t vinv = vdupq_n_f32(inv);
  const int k4 = K >> 2;
  for (int k4i = 0; k4i < k4; ++k4i) {
    float32x4_t f = vmulq_f32(vld1q_f32(x + k4i * 4), vinv);
    int32x4_t q32 = vcvtnq_s32_f32(f);
    int16x4_t q16 = vqmovn_s32(q32);
    int8x8_t q8 = vqmovn_s16(vcombine_s16(q16, q16));
    uint32_t packed4 = vget_lane_u32(vreinterpret_u32_s8(q8), 0);
    std::memcpy(tile_dst + static_cast<size_t>(k4i) * 64 + r * 4, &packed4, 4);
  }
  return sc;
}

// Out-of-line SME2 kernels defined ONLY in sme_dispatch_kernels.cpp (-march=...+sme+sme2).
// Callers MUST verify fornace_voice::cpu_caps::has_sme2() before calling!
void smopa_m16_x64_worker_dispatch(const int8_t* x_tile, const float* x_sc,
                                   const SmeInt8Matrix& mat, const float* bias,
                                   float* y, int y_stride, int M, bool add_in_place,
                                   std::atomic<int>& cursor);

void smopa_proj_worker_dispatch(const int8_t* x_tiles, const float* x_sc,
                                const SmeInt8Matrix& mat, const float* bias,
                                float* y, int y_stride, int T, bool add_in_place,
                                std::atomic<int>& cursor);

void smopa_all_m_x32_dispatch(const int8_t* x_tiles, const float* x_sc,
                              const int8_t* wa, const int8_t* wb,
                              const float* w_sc, const float* bias,
                              float* y, int y_stride, int k4_cnt, int T,
                              bool add_in_place);

void bfmopa_all_m_x32_dispatch(const uint16_t* x_tiles, const uint16_t* wa, const uint16_t* wb,
                               const float* bias, float* y, int y_stride, int k2_cnt, int T,
                               bool add_in_place);

}  // namespace fornace_voice::sme_bf16

namespace fornace_voice::vae_matrix_dispatch {

// Out-of-line SME kernels defined ONLY in sme_dispatch_kernels.cpp (-march=...+sme+sme2).
// Callers MUST verify fornace_voice::cpu_caps::has_sme() before calling!
void pack_weights(const uint16_t* w, uint16_t* dst, int k, int n);
void pack_rows(const uint16_t* x, uint16_t* dst, int m, int k);
void tile_ordered(const uint16_t* a, const uint16_t* w, const uint16_t* bias,
                  uint16_t* out, int rows, int k, int stride, int bias_stride);

}  // namespace fornace_voice::vae_matrix_dispatch
#endif  // FORNACE_VOICE_CPU_ONLY
