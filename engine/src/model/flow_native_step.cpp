#include "model/flow_native_step.h"
#ifdef FORNACE_VOICE_CPU_ONLY

#include <Accelerate/Accelerate.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "model/dit_native_kernels.h"
#include "model/vendor_team.h"

namespace fornace_voice {
namespace mx = mlx::core;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

namespace {

constexpr int kCondDim = 896;
constexpr int kLatDim = 64;

inline mx::array ensure_nk_bf16(const mx::array& w_kn) {
  const int k = w_kn.shape(0);
  if (w_kn.dtype() == mx::bfloat16 && w_kn.ndim() == 2 && w_kn.strides()[0] == 1 &&
      w_kn.strides()[1] == k) {
    return w_kn;
  }
  return mx::contiguous(mx::transpose(w_kn, {1, 0}));
}

inline void copy_1d_bf16(const mx::array& src, uint16_t* dst, int len) {
  const uint16_t* p = reinterpret_cast<const uint16_t*>(src.data<mx::bfloat16_t>());
  if (src.flags().row_contiguous) {
    std::memcpy(dst, p, static_cast<size_t>(len) * sizeof(uint16_t));
    return;
  }
  const int64_t s = src.strides().back();
  for (int i = 0; i < len; ++i) dst[i] = p[static_cast<size_t>(i) * s];
}

inline void copy_1d_f32(const mx::array& src, float* dst, int len) {
  const float* p = src.data<float>();
  if (src.flags().row_contiguous) {
    std::memcpy(dst, p, static_cast<size_t>(len) * sizeof(float));
    return;
  }
  const int64_t s = src.strides().back();
  for (int i = 0; i < len; ++i) dst[i] = p[static_cast<size_t>(i) * s];
}

struct FlowWorkspace {
  dit_native::StackWorkspace stack;
  alignas(128) uint16_t z_diff_bf16[kCondDim];
  alignas(128) uint16_t hist_bf16[kLatDim];
  alignas(128) float hist_f32[kLatDim];
  alignas(128) uint16_t noise_bf16[kLatDim];
  alignas(128) uint16_t omega_bf16[dit_native::kH];
  alignas(128) uint16_t c_proj_bf16[dit_native::kH];
  alignas(128) uint16_t h_proj_bf16[dit_native::kH];
  alignas(128) float h_proj_f32[dit_native::kH];
  alignas(128) uint16_t x_proj0_bf16[dit_native::kH];
  alignas(128) uint16_t y_cond1_bf16[dit_native::kH];
  alignas(128) float final_norm_f32[dit_native::kH];
  alignas(128) float y_f32[kLatDim];
  alignas(128) uint16_t next_emb_bf16[kCondDim];
};

}  // namespace

struct FlowMeanFlowNativeCache {
  std::vector<mx::array> keep_alive;

  // Pre-bound sharded BNNS BF16 projections
  dit_native::DitBnnsProj c_proj;       // [1, 896] @ [896, 1024] -> [1, 1024] BF16
  dit_native::DitBnnsProj x_proj_bf16;  // [1, 64]  @ [64, 1024]  -> [1, 1024] BF16
  dit_native::Block0Bf16Cache b0_bf16;  // Block 0 M=3 BF16 (Tick 0 when lat_hist is BF16)

  // Raw weight/bias pointers
  const uint16_t* dit_c_b_bf16 = nullptr;
  const uint16_t* dit_x_b_bf16 = nullptr;
  const float* dit_c_w_f32 = nullptr;       // [1024, 896] row-major FP32 (for B=2..4)
  const float* dit_c_b_f32 = nullptr;       // [1024] FP32
  const float* dit_x_w_f32 = nullptr;       // [1024, 64] row-major FP32 (256 KB)
  const float* dit_x_b_f32 = nullptr;       // [1024] FP32
  const float* dit_norm_w_f32 = nullptr;    // [1024] FP32
  const uint16_t* dit_final_w_p16 = nullptr;// [64/16, 1024, 16] BF16 packed
  const float* dit_final_b_f32 = nullptr;   // [64] FP32

  const uint16_t* th1_bf16[1] = {nullptr};
  const uint16_t* th2_bf16[2] = {nullptr, nullptr};

  const float* rcos = nullptr;
  const float* rsin = nullptr;
  const uint16_t* rcos_bf16 = nullptr;
  const uint16_t* rsin_bf16 = nullptr;
  dit_native::BlockPtrs blocks[kDitDepth];

  // Fused LatentAggregator (4 DiT blocks) — executed inside the SAME VendorTeam::get().run()!
  bool has_agg = false;
  int agg_nblocks = 0;
  const float* agg_cls_f32 = nullptr;       // [1024]
  const float* agg_x_w_f32 = nullptr;       // [1024, 64]
  const float* agg_x_b_f32 = nullptr;       // [1024]
  const float* agg_norm_w_f32 = nullptr;    // [1024]
  const float* agg_final_w_f32 = nullptr;   // [896, 1024]
  const float* agg_final_b_f32 = nullptr;   // [896]
  const float* agg_rcos = nullptr;
  const float* agg_rsin = nullptr;
  dit_native::BlockPtrs agg_blocks[kDitDepth];
};

namespace {

struct FlowNativeJob {
  const FlowMeanFlowNativeCache* cache = nullptr;
  FlowWorkspace* ws = nullptr;
  size_t active = 1;
  int n_steps = 2;
  bool hist_is_f32 = false;
  bool run_agg = false;
  dit_native::SpinBarrier bar;
  dit_native::StageCursors cur;
  std::atomic<bool> failed{false};
};

inline void run_final_head_row2(const FlowMeanFlowNativeCache& c, FlowWorkspace& ws, int n_steps) {
  const float* row2 = ws.stack.cur_f32 + 2 * dit_native::kH;
  dit_native::exact_rms_norm_f32_row(row2, c.dit_norm_w_f32, ws.final_norm_f32);
  alignas(64) float u_pred[kLatDim];
  for (int tile = 0; tile < kLatDim / 16; ++tile) {
    const uint16_t* w = c.dit_final_w_p16 + static_cast<size_t>(tile) * dit_native::kH * 16;
    dit_native::ordered_neon16_tile<1, dit_native::NeonEpilogue::Store>(
        ws.final_norm_f32, ws.final_norm_f32, ws.final_norm_f32, w, c.dit_final_b_f32, u_pred,
        nullptr, kLatDim, dit_native::kH, tile * 16);
  }
  if (n_steps == 1) {
    for (int i = 0; i < kLatDim; ++i) {
      ws.y_f32[i] = dit_native::f32_add_exact(ws.y_f32[i], u_pred[i]);
    }
  } else {
    for (int i = 0; i < kLatDim; ++i) {
      ws.y_f32[i] = dit_native::f32_add_exact(ws.y_f32[i], dit_native::f32_mul_exact(0.5f, u_pred[i]));
    }
  }
}

static void run_meanflow_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<FlowNativeJob*>(ctx);
  const auto& c = *j.cache;
  auto& ws = *j.ws;
  uint64_t ph = 0;
  const uint16_t* th0 = (j.n_steps == 1) ? c.th1_bf16[0] : c.th2_bf16[0];
  const uint16_t* th1 = (j.n_steps == 2) ? c.th2_bf16[1] : nullptr;

  // Stage 0: All 3 pre-projections + conditioning + Step 0 token assembly in 1 barrier!
  // (a) c_proj [1, 896] -> [1, 1024] BF16 + conditioning -> row 0 of Step 0 + y_cond1
  for (size_t s = tid; s < c.c_proj.shards.size(); s += j.active) {
    const auto& sh = c.c_proj.shards[s];
    uint16_t* dst = ws.stack.bnns_scratch + static_cast<size_t>(sh.off);
    std::memcpy(dst, c.dit_c_b_bf16 + sh.off, static_cast<size_t>(sh.len) * 2);
    if (BNNSFilterApply(sh.filter, ws.z_diff_bf16, dst) != 0) {
      j.failed.store(true, std::memory_order_relaxed);
      break;
    }
    for (int i = 0; i < sh.len; ++i) {
      const int col = sh.off + i;
      const uint16_t base = dit_native::bf16_add(dst[i], ws.omega_bf16[col]);
      const uint16_t yc0 = dit_native::bf16_add(base, th0[col]);
      if (j.hist_is_f32) {
        ws.stack.cur_f32[col] = dit_native::widen_bf16(yc0);
      } else {
        ws.stack.cur_bf16[col] = yc0;
      }
      if (th1) {
        ws.y_cond1_bf16[col] = dit_native::bf16_add(base, th1[col]);
      }
    }
  }

  // (b) x_proj_0 [1, 64] -> [1, 1024] BF16 -> row 2 of Step 0
  if (!j.failed.load(std::memory_order_relaxed)) {
    for (size_t s = tid; s < c.x_proj_bf16.shards.size(); s += j.active) {
      const auto& sh = c.x_proj_bf16.shards[s];
      uint16_t* dst = ws.stack.bnns_scratch + dit_native::kH + static_cast<size_t>(sh.off);
      std::memcpy(dst, c.dit_x_b_bf16 + sh.off, static_cast<size_t>(sh.len) * 2);
      if (BNNSFilterApply(sh.filter, ws.noise_bf16, dst) != 0) {
        j.failed.store(true, std::memory_order_relaxed);
        break;
      }
      if (j.hist_is_f32) {
        float* row2 = ws.stack.cur_f32 + 2 * dit_native::kH + sh.off;
        for (int i = 0; i < sh.len; ++i) row2[i] = dit_native::widen_bf16(dst[i]);
      } else {
        std::memcpy(ws.stack.cur_bf16 + 2 * dit_native::kH + sh.off, dst,
                    static_cast<size_t>(sh.len) * 2);
      }
    }
  }

  // (c) h_proj [1, 64] -> [1, 1024] (FP32 cblas_sgemm on Ticks 1..N, BF16 BNNS on Tick 0)
  if (!j.failed.load(std::memory_order_relaxed)) {
    if (j.hist_is_f32) {
      if (tid == 0) {
        std::memcpy(ws.h_proj_f32, c.dit_x_b_f32, dit_native::kH * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, dit_native::kH, kLatDim, 1.0f,
                    ws.hist_f32, kLatDim, c.dit_x_w_f32, kLatDim, 1.0f, ws.h_proj_f32,
                    dit_native::kH);
        std::memcpy(ws.stack.cur_f32 + dit_native::kH, ws.h_proj_f32,
                    dit_native::kH * sizeof(float));
      }
    } else {
      for (size_t s = tid; s < c.x_proj_bf16.shards.size(); s += j.active) {
        const auto& sh = c.x_proj_bf16.shards[s];
        uint16_t* dst = ws.stack.bnns_scratch + 2 * dit_native::kH + static_cast<size_t>(sh.off);
        std::memcpy(dst, c.dit_x_b_bf16 + sh.off, static_cast<size_t>(sh.len) * 2);
        if (BNNSFilterApply(sh.filter, ws.hist_bf16, dst) != 0) {
          j.failed.store(true, std::memory_order_relaxed);
          break;
        }
        std::memcpy(ws.stack.cur_bf16 + dit_native::kH + sh.off, dst,
                    static_cast<size_t>(sh.len) * 2);
        if (j.n_steps == 2) {
          for (int i = 0; i < sh.len; ++i) {
            ws.h_proj_f32[sh.off + i] = dit_native::widen_bf16(dst[i]);
          }
        }
      }
    }
  }
  if (tid == 0) {
    for (int i = 0; i < kLatDim; ++i) ws.y_f32[i] = dit_native::widen_bf16(ws.noise_bf16[i]);
    j.cur.qkv.store(0, std::memory_order_relaxed);
  }
  j.bar.wait(ph);
  if (j.failed.load(std::memory_order_relaxed)) return;

  // Stage 1: Step 0 8-block DiT stack (m = 3, last_live_row = 2, compiled = true)
  const bool q8_on = (c.blocks[0].q8[0] != nullptr);
  if (q8_on) {
    if (!j.hist_is_f32) {
      if (tid == 0) {
        for (int i = 0; i < 3 * dit_native::kH; ++i) {
          ws.stack.cur_f32[i] = dit_native::widen_bf16(ws.stack.cur_bf16[i]);
        }
      }
      j.bar.wait(ph);
    }
    dit_native::run_q8_blocks_worker(tid, ws.stack, c.blocks, 0, kDitDepth, c.rcos, c.rsin, 3,
                                     /*last_live_row=*/2, /*compiled=*/true, j.bar, ph, j.cur);
  } else {
    int step0_fp32_start = 0;
    if (!j.hist_is_f32) {
      dit_native::run_block0_bf16_worker(tid, j.active, ws.stack, c.blocks[0], c.b0_bf16,
                                         c.rcos_bf16, c.rsin_bf16, 3, /*compiled=*/true, j.bar, ph,
                                         j.cur, j.failed);
      if (j.failed.load(std::memory_order_relaxed)) return;
      step0_fp32_start = 1;
    }
    dit_native::run_fp32_blocks_worker(tid, ws.stack, c.blocks, step0_fp32_start, kDitDepth, c.rcos,
                                       c.rsin, 3, /*last_live_row=*/2, /*compiled=*/true, j.bar, ph,
                                       j.cur);
  }

  // Stage 2: Step 0 final head (row 2 only) + Euler update (+ Step 1 token assembly if n_steps==2)
  if (tid == 0) {
    run_final_head_row2(c, ws, j.n_steps);
    if (j.n_steps == 2) {
      // Row 0: y_cond_1 widened from BF16
      for (int i = 0; i < dit_native::kH; ++i) {
        ws.stack.cur_f32[i] = dit_native::widen_bf16(ws.y_cond1_bf16[i]);
      }
      // Row 1: h_proj_f32 REUSED directly from Step 0!
      std::memcpy(ws.stack.cur_f32 + dit_native::kH, ws.h_proj_f32,
                  dit_native::kH * sizeof(float));
      // Row 2: x_proj_1 = cblas_sgemm(y_1_f32, dit_x_w_f32, dit_x_b_f32)
      float* row2 = ws.stack.cur_f32 + 2 * dit_native::kH;
      std::memcpy(row2, c.dit_x_b_f32, dit_native::kH * sizeof(float));
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, dit_native::kH, kLatDim, 1.0f,
                  ws.y_f32, kLatDim, c.dit_x_w_f32, kLatDim, 1.0f, row2, dit_native::kH);
      j.cur.qkv.store(0, std::memory_order_relaxed);
    }
  }
  if (j.n_steps > 1) {
    j.bar.wait(ph);

    // Stage 3: Step 1 8-block DiT stack (ALL 8 blocks, m = 3, last_live_row = 2)
    if (q8_on) {
      dit_native::run_q8_blocks_worker(tid, ws.stack, c.blocks, 0, kDitDepth, c.rcos, c.rsin, 3,
                                       /*last_live_row=*/2, /*compiled=*/true, j.bar, ph, j.cur);
    } else {
      dit_native::run_fp32_blocks_worker(tid, ws.stack, c.blocks, 0, kDitDepth, c.rcos, c.rsin, 3,
                                         /*last_live_row=*/2, /*compiled=*/true, j.bar, ph, j.cur);
    }

    // Stage 4: Step 1 final head (row 2 only) + Euler update -> final ws.y_f32[64]
    if (tid == 0) {
      run_final_head_row2(c, ws, j.n_steps);
    }
  }

  // Stage 5 (fused!): LatentAggregator (4 DiT blocks, m=2, last_live_row=0) inside SAME VendorTeam::run()!
  if (j.run_agg && c.has_agg) {
    if (tid == 0) {
      std::memcpy(ws.stack.cur_f32, c.agg_cls_f32, dit_native::kH * sizeof(float));
      float* row1 = ws.stack.cur_f32 + dit_native::kH;
      std::memcpy(row1, c.agg_x_b_f32, dit_native::kH * sizeof(float));
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, dit_native::kH, kLatDim, 1.0f,
                  ws.y_f32, kLatDim, c.agg_x_w_f32, kLatDim, 1.0f, row1, dit_native::kH);
      j.cur.qkv.store(0, std::memory_order_relaxed);
    }
    j.bar.wait(ph);
    if (c.agg_blocks[0].q8[0] != nullptr) {
      dit_native::run_q8_blocks_worker(tid, ws.stack, c.agg_blocks, 0, c.agg_nblocks, c.agg_rcos,
                                       c.agg_rsin, 2, /*last_live_row=*/0, /*compiled=*/true,
                                       j.bar, ph, j.cur);
    } else {
      dit_native::run_fp32_blocks_worker(tid, ws.stack, c.agg_blocks, 0, c.agg_nblocks, c.agg_rcos,
                                         c.agg_rsin, 2, /*last_live_row=*/0, /*compiled=*/true,
                                         j.bar, ph, j.cur);
    }
    if (tid == 0) {
      alignas(64) float norm_f32[dit_native::kH];
      alignas(64) float emb_f32[kCondDim];
      dit_native::exact_rms_norm_f32_row(ws.stack.cur_f32, c.agg_norm_w_f32, norm_f32);
      std::memcpy(emb_f32, c.agg_final_b_f32, kCondDim * sizeof(float));
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 1, kCondDim, dit_native::kH, 1.0f,
                  norm_f32, dit_native::kH, c.agg_final_w_f32, dit_native::kH, 1.0f, emb_f32,
                  kCondDim);
      for (int i = 0; i < kCondDim; ++i) ws.next_emb_bf16[i] = dit_native::narrow_bf16(emb_f32[i]);
    }
  }
}


struct FlowBatchWorkspace {
  dit_native::BatchStackWorkspace stack;
  alignas(128) float z_diff_f32[dit_native::kMaxBatch * kCondDim];
  alignas(128) float hist_f32[dit_native::kMaxBatch * kLatDim];
  alignas(128) float noise_f32[dit_native::kMaxBatch * kLatDim];
  alignas(128) float omega_f32[dit_native::kH];
  alignas(128) float c_proj_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float h_proj_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float x_proj_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float y_cond1_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float y_f32[dit_native::kMaxBatch * kLatDim];
  alignas(128) float agg_x_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float agg_norm_f32[dit_native::kMaxBatch * dit_native::kH];
  alignas(128) float agg_emb_f32[dit_native::kMaxBatch * kCondDim];
  alignas(128) uint16_t next_emb_bf16[dit_native::kMaxBatch * kCondDim];
};

struct FlowBatchJob {
  const FlowMeanFlowNativeCache* cache = nullptr;
  FlowBatchWorkspace* ws = nullptr;
  int B = 1;
  int n_steps = 2;
  bool run_agg = false;
  size_t active = 1;
  dit_native::SpinBarrier bar;
  dit_native::StageCursors cur;
};

inline void run_final_head_batch(const FlowMeanFlowNativeCache& c, FlowBatchWorkspace& ws, int B,
                                 int n_steps) {
  alignas(64) float norm_f32[dit_native::kH];
  alignas(64) float u_pred[kLatDim];
  for (int bi = 0; bi < B; ++bi) {
    const float* row = ws.stack.live_cur_f32 + bi * dit_native::kH;
    dit_native::exact_rms_norm_f32_row(row, c.dit_norm_w_f32, norm_f32);
    for (int tile = 0; tile < kLatDim / 16; ++tile) {
      const uint16_t* w = c.dit_final_w_p16 + static_cast<size_t>(tile) * dit_native::kH * 16;
      dit_native::ordered_neon16_tile<1, dit_native::NeonEpilogue::Store>(
          norm_f32, norm_f32, norm_f32, w, c.dit_final_b_f32, u_pred, nullptr, kLatDim,
          dit_native::kH, tile * 16);
    }
    float* yd = ws.y_f32 + bi * kLatDim;
    if (n_steps == 1) {
      for (int i = 0; i < kLatDim; ++i) yd[i] = dit_native::f32_add_exact(yd[i], u_pred[i]);
    } else {
      for (int i = 0; i < kLatDim; ++i) {
        yd[i] = dit_native::f32_add_exact(yd[i], dit_native::f32_mul_exact(0.5f, u_pred[i]));
      }
    }
  }
}

static void run_meanflow_batch_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<FlowBatchJob*>(ctx);
  const auto& c = *j.cache;
  auto& ws = *j.ws;
  const int B = j.B;
  uint64_t ph = 0;
  const uint16_t* th0 = (j.n_steps == 1) ? c.th1_bf16[0] : c.th2_bf16[0];
  const uint16_t* th1 = (j.n_steps == 2) ? c.th2_bf16[1] : nullptr;

  if (tid == 0) {
    for (int bi = 0; bi < B; ++bi) {
      std::memcpy(ws.c_proj_f32 + bi * dit_native::kH, c.dit_c_b_f32, dit_native::kH * sizeof(float));
      std::memcpy(ws.h_proj_f32 + bi * dit_native::kH, c.dit_x_b_f32, dit_native::kH * sizeof(float));
      std::memcpy(ws.x_proj_f32 + bi * dit_native::kH, c.dit_x_b_f32, dit_native::kH * sizeof(float));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, dit_native::kH, kCondDim, 1.0f,
                ws.z_diff_f32, kCondDim, c.dit_c_w_f32, kCondDim, 1.0f, ws.c_proj_f32,
                dit_native::kH);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, dit_native::kH, kLatDim, 1.0f,
                ws.hist_f32, kLatDim, c.dit_x_w_f32, kLatDim, 1.0f, ws.h_proj_f32, dit_native::kH);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, dit_native::kH, kLatDim, 1.0f,
                ws.noise_f32, kLatDim, c.dit_x_w_f32, kLatDim, 1.0f, ws.x_proj_f32, dit_native::kH);
    std::memcpy(ws.y_f32, ws.noise_f32, static_cast<size_t>(B) * kLatDim * sizeof(float));

    for (int bi = 0; bi < B; ++bi) {
      float* row0 = ws.stack.cur_f32 + (bi * 3 + 0) * dit_native::kH;
      float* row1 = ws.stack.cur_f32 + (bi * 3 + 1) * dit_native::kH;
      float* row2 = ws.stack.cur_f32 + (bi * 3 + 2) * dit_native::kH;
      const float* cp = ws.c_proj_f32 + bi * dit_native::kH;
      float* yc1 = ws.y_cond1_f32 + bi * dit_native::kH;
      for (int i = 0; i < dit_native::kH; ++i) {
        const float base = cp[i] + ws.omega_f32[i];
        row0[i] = base + dit_native::widen_bf16(th0[i]);
        if (th1) yc1[i] = base + dit_native::widen_bf16(th1[i]);
      }
      std::memcpy(row1, ws.h_proj_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
      std::memcpy(row2, ws.x_proj_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
    }
    j.cur.qkv.store(0, std::memory_order_relaxed);
  }
  j.bar.wait(ph);

  // Step 0: 8 DiT blocks across all B clauses (3*B rows -> pruned B rows)
  dit_native::run_q8_blocks_batch_worker(tid, j.active, ws.stack, c.blocks, 0, kDitDepth, c.rcos,
                                         c.rsin, B, 3, /*last_live_row=*/2, j.bar, ph, j.cur);

  if (tid == 0) {
    run_final_head_batch(c, ws, B, j.n_steps);
    if (j.n_steps == 2) {
      for (int bi = 0; bi < B; ++bi) {
        std::memcpy(ws.x_proj_f32 + bi * dit_native::kH, c.dit_x_b_f32, dit_native::kH * sizeof(float));
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, dit_native::kH, kLatDim, 1.0f,
                  ws.y_f32, kLatDim, c.dit_x_w_f32, kLatDim, 1.0f, ws.x_proj_f32, dit_native::kH);
      for (int bi = 0; bi < B; ++bi) {
        std::memcpy(ws.stack.cur_f32 + (bi * 3 + 0) * dit_native::kH,
                    ws.y_cond1_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
        std::memcpy(ws.stack.cur_f32 + (bi * 3 + 1) * dit_native::kH,
                    ws.h_proj_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
        std::memcpy(ws.stack.cur_f32 + (bi * 3 + 2) * dit_native::kH,
                    ws.x_proj_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
      }
      j.cur.qkv.store(0, std::memory_order_relaxed);
    }
  }
  if (j.n_steps > 1) {
    j.bar.wait(ph);

    // Step 1: 8 DiT blocks across all B clauses
    dit_native::run_q8_blocks_batch_worker(tid, j.active, ws.stack, c.blocks, 0, kDitDepth, c.rcos,
                                           c.rsin, B, 3, /*last_live_row=*/2, j.bar, ph, j.cur);
    if (tid == 0) {
      run_final_head_batch(c, ws, B, j.n_steps);
    }
  }

  // Fused LatentAggregator (4 DiT blocks, m=2, last_live_row=0) inside SAME VendorTeam::run()!
  if (j.run_agg && c.has_agg) {
    if (tid == 0) {
      for (int bi = 0; bi < B; ++bi) {
        std::memcpy(ws.agg_x_f32 + bi * dit_native::kH, c.agg_x_b_f32, dit_native::kH * sizeof(float));
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, dit_native::kH, kLatDim, 1.0f,
                  ws.y_f32, kLatDim, c.agg_x_w_f32, kLatDim, 1.0f, ws.agg_x_f32, dit_native::kH);
      for (int bi = 0; bi < B; ++bi) {
        std::memcpy(ws.stack.cur_f32 + (bi * 2 + 0) * dit_native::kH, c.agg_cls_f32,
                    dit_native::kH * sizeof(float));
        std::memcpy(ws.stack.cur_f32 + (bi * 2 + 1) * dit_native::kH,
                    ws.agg_x_f32 + bi * dit_native::kH, dit_native::kH * sizeof(float));
      }
      j.cur.qkv.store(0, std::memory_order_relaxed);
    }
    j.bar.wait(ph);
    dit_native::run_q8_blocks_batch_worker(tid, j.active, ws.stack, c.agg_blocks, 0, c.agg_nblocks,
                                           c.agg_rcos, c.agg_rsin, B, 2, /*last_live_row=*/0,
                                           j.bar, ph, j.cur);
    if (tid == 0) {
      for (int bi = 0; bi < B; ++bi) {
        dit_native::exact_rms_norm_f32_row(ws.stack.live_cur_f32 + bi * dit_native::kH,
                                           c.agg_norm_w_f32, ws.agg_norm_f32 + bi * dit_native::kH);
        std::memcpy(ws.agg_emb_f32 + bi * kCondDim, c.agg_final_b_f32, kCondDim * sizeof(float));
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, kCondDim, dit_native::kH, 1.0f,
                  ws.agg_norm_f32, dit_native::kH, c.agg_final_w_f32, dit_native::kH, 1.0f,
                  ws.agg_emb_f32, kCondDim);
      for (int i = 0; i < B * kCondDim; ++i) {
        ws.next_emb_bf16[i] = dit_native::narrow_bf16(ws.agg_emb_f32[i]);
      }
    }
  }
}

class FlowMeanFlowNativePrimitive final : public mx::Primitive {
 public:
  FlowMeanFlowNativePrimitive(mx::Stream s, std::shared_ptr<FlowMeanFlowNativeCache> cache,
                              int batch, int n_steps, bool hist_is_f32, bool run_agg = false)
      : mx::Primitive(s),
        cache_(std::move(cache)),
        batch_(batch),
        n_steps_(n_steps),
        hist_is_f32_(hist_is_f32),
        run_agg_(run_agg) {}

  void eval_cpu(const std::vector<mx::array>& ins, std::vector<mx::array>& outs) override {
    const auto& z_diff = ins[0];
    const auto& lat_hist = ins[1];
    const auto& noise = ins[2];
    const auto& omega = ins[3];
    auto& out = outs[0];

    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    for (const auto& a : ins) enc.set_input_array(a);
    enc.set_output_array(out);
    if (run_agg_) {
      outs[1].set_data(mx::allocator::malloc(outs[1].nbytes()));
      enc.set_output_array(outs[1]);
    }

    auto w_z = mx::array::unsafe_weak_copy(z_diff);
    auto w_h = mx::array::unsafe_weak_copy(lat_hist);
    auto w_n = mx::array::unsafe_weak_copy(noise);
    auto w_o = mx::array::unsafe_weak_copy(omega);
    auto w_out = mx::array::unsafe_weak_copy(out);
    auto w_emb = run_agg_ ? mx::array::unsafe_weak_copy(outs[1]) : mx::array(0.0f);
    const int batch = batch_;
    const int n_steps = n_steps_;
    const bool hist_is_f32 = hist_is_f32_;
    const bool run_agg = run_agg_;

    enc.dispatch([cache = cache_, z = std::move(w_z), h = std::move(w_h), n = std::move(w_n),
                  o = std::move(w_o), y = std::move(w_out), emb = std::move(w_emb),
                  batch, n_steps, hist_is_f32, run_agg]() mutable {
      if (batch == 1) {
        static thread_local FlowWorkspace ws;
        copy_1d_bf16(z, ws.z_diff_bf16, kCondDim);
        if (hist_is_f32) {
          copy_1d_f32(h, ws.hist_f32, kLatDim);
        } else {
          copy_1d_bf16(h, ws.hist_bf16, kLatDim);
        }
        copy_1d_bf16(n, ws.noise_bf16, kLatDim);
        copy_1d_bf16(o, ws.omega_bf16, dit_native::kH);

        FlowNativeJob job{};
        job.cache = cache.get();
        job.ws = &ws;
        job.active = VendorTeam::get().active_size();
        job.n_steps = n_steps;
        job.hist_is_f32 = hist_is_f32;
        job.run_agg = run_agg;
        job.bar.total = job.active;
        VendorTeam::get().run(job.active, &job, run_meanflow_worker);
        if (job.failed.load(std::memory_order_relaxed)) {
          throw std::runtime_error("FlowMeanFlowNative: BNNS filter execution failed");
        }
        std::memcpy(y.data<float>(), ws.y_f32, kLatDim * sizeof(float));
        if (run_agg) {
          std::memcpy(emb.data<mx::bfloat16_t>(), ws.next_emb_bf16, kCondDim * sizeof(uint16_t));
        }
        return;
      }

      // Batched B = 2..4 Q8 MeanFlow!
      static thread_local FlowBatchWorkspace bws;
      auto copy_bf16_rows = [](const mx::array& src, float* dst, int B, int D) {
        const auto* p = reinterpret_cast<const uint16_t*>(src.data<mx::bfloat16_t>());
        const int64_t sb = src.strides(0);
        const int64_t sd = src.strides().back();
        for (int bi = 0; bi < B; ++bi) {
          const uint16_t* row = p + static_cast<int64_t>(bi) * sb;
          float* out_r = dst + bi * D;
          for (int d = 0; d < D; ++d) out_r[d] = dit_native::widen_bf16(row[static_cast<int64_t>(d) * sd]);
        }
      };
      copy_bf16_rows(z, bws.z_diff_f32, batch, kCondDim);
      if (hist_is_f32) {
        const float* hp = h.data<float>();
        const int64_t sb = h.strides(0);
        const int64_t sd = h.strides().back();
        for (int bi = 0; bi < batch; ++bi) {
          const float* row = hp + static_cast<int64_t>(bi) * sb;
          float* out_r = bws.hist_f32 + bi * kLatDim;
          for (int d = 0; d < kLatDim; ++d) out_r[d] = row[static_cast<int64_t>(d) * sd];
        }
      } else {
        copy_bf16_rows(h, bws.hist_f32, batch, kLatDim);
      }
      copy_bf16_rows(n, bws.noise_f32, batch, kLatDim);
      {
        uint16_t om_tmp[dit_native::kH];
        copy_1d_bf16(o, om_tmp, dit_native::kH);
        for (int i = 0; i < dit_native::kH; ++i) bws.omega_f32[i] = dit_native::widen_bf16(om_tmp[i]);
      }

      FlowBatchJob job{};
      job.cache = cache.get();
      job.ws = &bws;
      job.B = batch;
      job.n_steps = n_steps;
      job.run_agg = run_agg;
      job.active = VendorTeam::get().active_size();
      job.bar.total = job.active;
      VendorTeam::get().run(job.active, &job, run_meanflow_batch_worker);
      std::memcpy(y.data<float>(), bws.y_f32, static_cast<size_t>(batch) * kLatDim * sizeof(float));
      if (run_agg) {
        std::memcpy(emb.data<mx::bfloat16_t>(), bws.next_emb_bf16,
                    static_cast<size_t>(batch) * kCondDim * sizeof(uint16_t));
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("FlowMeanFlowNativePrimitive is CPU-only");
  }

  const char* name() const override { return run_agg_ ? "FlowMeanFlowAndAggNative" : "FlowMeanFlowNative"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlowMeanFlowNativePrimitive*>(&other);
    return o && o->cache_.get() == cache_.get() && o->batch_ == batch_ &&
           o->n_steps_ == n_steps_ && o->hist_is_f32_ == hist_is_f32_ && o->run_agg_ == run_agg_;
  }

 private:
  std::shared_ptr<FlowMeanFlowNativeCache> cache_;
  int batch_;
  int n_steps_;
  bool hist_is_f32_;
  bool run_agg_;
};

}  // namespace

std::shared_ptr<FlowMeanFlowNativeCache> build_flow_meanflow_native_cache(
    const mx::array& dit_c_w, const mx::array& dit_c_b,
    const mx::array& dit_x_w, const mx::array& dit_x_b,
    const mx::array& dit_norm_w,
    const mx::array& dit_final_w, const mx::array& dit_final_b,
    const std::vector<DitBlockWeights>& dit_blocks,
    const std::vector<mx::array>& mf_th_1,
    const std::vector<mx::array>& mf_th_2,
    const LatentAggregator* aggregator) {
  if (dit_blocks.size() != kDitDepth || mf_th_1.size() != 1 || mf_th_2.size() != 2) {
    return nullptr;
  }
  for (const auto& bw : dit_blocks) {
    if (bw.ordered_weights.size() != 4 || bw.promoted.size() != 4 ||
        bw.norm1_w_f32.size() != dit_native::kH || bw.norm2_w_f32.size() != dit_native::kH) {
      return nullptr;
    }
  }

  auto cache = std::make_shared<FlowMeanFlowNativeCache>();
  std::vector<mx::array> to_eval;
  auto keep = [&](mx::array a) -> mx::array {
    to_eval.push_back(a);
    cache->keep_alive.push_back(a);
    return a;
  };

  auto c_w_nk = keep(ensure_nk_bf16(dit_c_w));
  auto c_b = keep(mx::contiguous(dit_c_b));
  auto x_w_nk = keep(ensure_nk_bf16(dit_x_w));
  auto x_b = keep(mx::contiguous(dit_x_b));
  auto c_w_f32 = keep(mx::contiguous(mx::astype(mx::transpose(dit_c_w, {1, 0}), mx::float32)));
  auto c_b_f32 = keep(mx::contiguous(mx::astype(dit_c_b, mx::float32)));
  auto x_w_f32 = keep(mx::contiguous(mx::astype(mx::transpose(dit_x_w, {1, 0}), mx::float32)));
  auto x_b_f32 = keep(mx::contiguous(mx::astype(dit_x_b, mx::float32)));
  auto norm_w_f32 = keep(mx::contiguous(mx::astype(dit_norm_w, mx::float32)));

  // Pack dit_final_w [1024, 64] -> [64/16, 1024, 16] BF16 for exact K-order NEON-16 FMA!
  auto fw_nk = mx::transpose(dit_final_w, {1, 0});  // [64, 1024]
  auto fw_p16 = keep(mx::contiguous(mx::transpose(mx::reshape(fw_nk, {kLatDim / 16, 16, dit_native::kH}),
                                                  {0, 2, 1})));
  auto fb_f32 = keep(mx::contiguous(mx::astype(dit_final_b, mx::float32)));

  auto th1_0 = keep(mx::contiguous(mf_th_1[0]));
  auto th2_0 = keep(mx::contiguous(mf_th_2[0]));
  auto th2_1 = keep(mx::contiguous(mf_th_2[1]));

  auto rcos = keep(dit_blocks[0].rope_cos);
  auto rsin = keep(dit_blocks[0].rope_sin);
  auto rcos_bf16 = keep(dit_blocks[0].rope_cos_bf16);
  auto rsin_bf16 = keep(dit_blocks[0].rope_sin_bf16);

  auto b0_qkv_nk = keep(ensure_nk_bf16(dit_blocks[0].qkv_w));
  auto b0_out_nk = keep(ensure_nk_bf16(dit_blocks[0].out_w));
  auto b0_ff0_nk = keep(ensure_nk_bf16(dit_blocks[0].ff0_w));

  for (int b = 0; b < kDitDepth; ++b) {
    const auto& bw = dit_blocks[b];
    for (int s = 0; s < 4; ++s) {
      keep(bw.ordered_weights[s]);
      keep(bw.promoted[s]);
    }
    keep(bw.norm1_w_f32);
    keep(bw.norm2_w_f32);
    if (b == 0) {
      keep(bw.norm1_w);
      keep(bw.norm2_w);
      keep(bw.qkv_b);
      keep(bw.out_b);
      keep(bw.ff0_b);
      keep(bw.ff2_b);
    }
  }
  if (!to_eval.empty()) mx::eval(to_eval);

  cache->dit_c_b_bf16 = reinterpret_cast<const uint16_t*>(c_b.data<mx::bfloat16_t>());
  cache->dit_x_b_bf16 = reinterpret_cast<const uint16_t*>(x_b.data<mx::bfloat16_t>());
  cache->dit_c_w_f32 = c_w_f32.data<float>();
  cache->dit_c_b_f32 = c_b_f32.data<float>();
  cache->dit_x_w_f32 = x_w_f32.data<float>();
  cache->dit_x_b_f32 = x_b_f32.data<float>();
  cache->dit_norm_w_f32 = norm_w_f32.data<float>();
  cache->dit_final_w_p16 = reinterpret_cast<const uint16_t*>(fw_p16.data<mx::bfloat16_t>());
  cache->dit_final_b_f32 = fb_f32.data<float>();
  cache->th1_bf16[0] = reinterpret_cast<const uint16_t*>(th1_0.data<mx::bfloat16_t>());
  cache->th2_bf16[0] = reinterpret_cast<const uint16_t*>(th2_0.data<mx::bfloat16_t>());
  cache->th2_bf16[1] = reinterpret_cast<const uint16_t*>(th2_1.data<mx::bfloat16_t>());
  cache->rcos = rcos.data<float>();
  cache->rsin = rsin.data<float>();
  cache->rcos_bf16 = reinterpret_cast<const uint16_t*>(rcos_bf16.data<mx::bfloat16_t>());
  cache->rsin_bf16 = reinterpret_cast<const uint16_t*>(rsin_bf16.data<mx::bfloat16_t>());

  for (int b = 0; b < kDitDepth; ++b) {
    const auto& bw = dit_blocks[b];
    auto& dst = cache->blocks[b];
    for (int s = 0; s < 4; ++s) {
      dst.w[s] = reinterpret_cast<const uint16_t*>(bw.ordered_weights[s].data<mx::bfloat16_t>());
      dst.q8[s] = bw.q8_weights ? &(*bw.q8_weights)[s] : nullptr;
      dst.sme[s] = bw.sme_weights ? &(*bw.sme_weights)[s] : nullptr;
      dst.b_f32[s] = bw.promoted[s].data<float>();
    }
    if (bw.q4_ffn_weights) {
      dst.q4_ffn[0] = &(*bw.q4_ffn_weights)[0];
      dst.q4_ffn[1] = &(*bw.q4_ffn_weights)[1];
    }
    dst.norm1_f32 = bw.norm1_w_f32.data<float>();
    dst.norm2_f32 = bw.norm2_w_f32.data<float>();
    if (b == 0) {
      dst.norm1_bf16 = reinterpret_cast<const uint16_t*>(bw.norm1_w.data<mx::bfloat16_t>());
      dst.norm2_bf16 = reinterpret_cast<const uint16_t*>(bw.norm2_w.data<mx::bfloat16_t>());
      dst.b_bf16[0] = reinterpret_cast<const uint16_t*>(bw.qkv_b.data<mx::bfloat16_t>());
      dst.b_bf16[1] = reinterpret_cast<const uint16_t*>(bw.out_b.data<mx::bfloat16_t>());
      dst.b_bf16[2] = reinterpret_cast<const uint16_t*>(bw.ff0_b.data<mx::bfloat16_t>());
      dst.b_bf16[3] = reinterpret_cast<const uint16_t*>(bw.ff2_b.data<mx::bfloat16_t>());
    } else {
      dst.norm1_bf16 = nullptr;
      dst.norm2_bf16 = nullptr;
      for (int s = 0; s < 4; ++s) dst.b_bf16[s] = nullptr;
    }
  }

  const size_t nshards = VendorTeam::get().size();
  cache->c_proj.init(reinterpret_cast<const uint16_t*>(c_w_nk.data<mx::bfloat16_t>()), 1, kCondDim,
                     dit_native::kH, nshards);
  cache->x_proj_bf16.init(reinterpret_cast<const uint16_t*>(x_w_nk.data<mx::bfloat16_t>()), 1,
                          kLatDim, dit_native::kH, nshards);
  cache->b0_bf16.qkv.init(reinterpret_cast<const uint16_t*>(b0_qkv_nk.data<mx::bfloat16_t>()), 3,
                          dit_native::kH, dit_native::kQkv, nshards);
  cache->b0_bf16.out.init(reinterpret_cast<const uint16_t*>(b0_out_nk.data<mx::bfloat16_t>()), 3,
                          dit_native::kH, dit_native::kH, nshards);
  cache->b0_bf16.ff0.init(reinterpret_cast<const uint16_t*>(b0_ff0_nk.data<mx::bfloat16_t>()), 3,
                          dit_native::kH, dit_native::kFF, nshards);
  cache->b0_bf16.sdpa.init(3);

  if (aggregator && !aggregator->blocks().empty() &&
      static_cast<int>(aggregator->blocks().size()) <= kDitDepth) {
    auto a_cls = keep(mx::contiguous(mx::astype(mx::reshape(aggregator->cls(), {dit_native::kH}), mx::float32)));
    auto a_xw = keep(mx::contiguous(mx::astype(mx::transpose(aggregator->x_w(), {1, 0}), mx::float32)));
    auto a_xb = keep(mx::contiguous(mx::astype(aggregator->x_b(), mx::float32)));
    auto a_nw = keep(mx::contiguous(mx::astype(aggregator->norm_w(), mx::float32)));
    auto a_fw = keep(mx::contiguous(mx::astype(mx::transpose(aggregator->final_w(), {1, 0}), mx::float32)));
    auto a_fb = keep(mx::contiguous(mx::astype(aggregator->final_b(), mx::float32)));
    auto a_rcos = keep(aggregator->blocks()[0].rope_cos);
    auto a_rsin = keep(aggregator->blocks()[0].rope_sin);
    std::vector<mx::array> agg_ev{a_cls, a_xw, a_xb, a_nw, a_fw, a_fb, a_rcos, a_rsin};
    for (const auto& bw : aggregator->blocks()) {
      for (int s = 0; s < 4; ++s) { keep(bw.ordered_weights[s]); keep(bw.promoted[s]); }
      keep(bw.norm1_w_f32);
      keep(bw.norm2_w_f32);
    }
    mx::eval(agg_ev);

    bool all_q8 = true;
    cache->agg_nblocks = static_cast<int>(aggregator->blocks().size());
    for (int b = 0; b < cache->agg_nblocks; ++b) {
      const auto& bw = aggregator->blocks()[b];
      auto& dst = cache->agg_blocks[b];
      for (int s = 0; s < 4; ++s) {
        dst.w[s] = reinterpret_cast<const uint16_t*>(bw.ordered_weights[s].data<mx::bfloat16_t>());
        dst.q8[s] = bw.q8_weights ? &(*bw.q8_weights)[s] : nullptr;
        if (!dst.q8[s]) all_q8 = false;
        dst.sme[s] = bw.sme_weights ? &(*bw.sme_weights)[s] : nullptr;
        dst.b_f32[s] = bw.promoted[s].data<float>();
      }
      if (bw.q4_ffn_weights) {
        dst.q4_ffn[0] = &(*bw.q4_ffn_weights)[0];
        dst.q4_ffn[1] = &(*bw.q4_ffn_weights)[1];
      }
      dst.norm1_f32 = bw.norm1_w_f32.data<float>();
      dst.norm2_f32 = bw.norm2_w_f32.data<float>();
    }
    if (all_q8) {
      cache->has_agg = true;
      cache->agg_cls_f32 = a_cls.data<float>();
      cache->agg_x_w_f32 = a_xw.data<float>();
      cache->agg_x_b_f32 = a_xb.data<float>();
      cache->agg_norm_w_f32 = a_nw.data<float>();
      cache->agg_final_w_f32 = a_fw.data<float>();
      cache->agg_final_b_f32 = a_fb.data<float>();
      cache->agg_rcos = a_rcos.data<float>();
      cache->agg_rsin = a_rsin.data<float>();
    }
  }

  return cache;
}

mx::array flow_meanflow_native_cpu(const std::shared_ptr<FlowMeanFlowNativeCache>& cache,
                                   const mx::array& z_diff, const mx::array& latent_history,
                                   const mx::array& initial_noise, const mx::array& omega_emb,
                                   int n_steps) {
  const int B = z_diff.shape(0);
  const bool hist_is_f32 = (latent_history.dtype() == mx::float32);
  auto outs = mx::array::make_arrays(
      {mx::Shape{B, 1, kLatDim}}, {mx::float32},
      std::make_shared<FlowMeanFlowNativePrimitive>(mx::default_stream(mx::Device::cpu), cache, B,
                                                    n_steps, hist_is_f32),
      {z_diff, latent_history, initial_noise, omega_emb});
  return outs[0];
}

std::pair<mx::array, mx::array> flow_meanflow_and_agg_native_cpu(
    const std::shared_ptr<FlowMeanFlowNativeCache>& cache,
    const mx::array& z_diff, const mx::array& latent_history,
    const mx::array& initial_noise, const mx::array& omega_emb, int n_steps) {
  const int B = z_diff.shape(0);
  const bool hist_is_f32 = (latent_history.dtype() == mx::float32);
  auto outs = mx::array::make_arrays(
      {mx::Shape{B, 1, kLatDim}, mx::Shape{B, 1, kCondDim}}, {mx::float32, mx::bfloat16},
      std::make_shared<FlowMeanFlowNativePrimitive>(mx::default_stream(mx::Device::cpu), cache, B,
                                                    n_steps, hist_is_f32, /*run_agg=*/true),
      {z_diff, latent_history, initial_noise, omega_emb});
  return {outs[0], outs[1]};
}

#pragma clang diagnostic pop

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
