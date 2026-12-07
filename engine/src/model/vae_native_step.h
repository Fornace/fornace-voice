#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY

#include <mlx/mlx.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "model/vae_trunk.h"

namespace mx = mlx::core;

namespace fornace_voice {

struct VaeNativeDecoderCache;
struct VaeNativeKvState;

// Returns a lazy-packed native CPU AudioVAE decoder cache when running on
// CPU with BF16 weights and 64-byte Apple Silicon SME vectors, or nullptr
// when preconditions are not met.
std::shared_ptr<VaeNativeDecoderCache> make_vae_native_decoder_cache(
    const VaeTrunk& trunk, const mx::array& head_w, const mx::array& head_b, mx::Dtype dtype);

// Reset streaming KV state (retaining allocated capacity for reuse across turns).
void reset_vae_native_kv(const std::shared_ptr<VaeNativeKvState>& kv);

// Synchronize KV caches when switching between native and fallback MLX paths.
void sync_vae_native_kv_to_mlx(const std::shared_ptr<VaeNativeKvState>& native_kv,
                               std::vector<TrunkKV>& mlx_kv);

// Single-command, single-VendorTeam native CPU AudioVAE decoder:
// runs all 24 trunk layers (exact per-chunk RMSNorm, QKV+bias, RoPE, causal
// sliding-window SDPA without repeat_kv, O+residual, fused SwiGLU FFN+residual),
// final RMSNorm, head projection+bias, exp/clamp, and complex spectrogram
// synthesis into [1, 1765, M] complex64, bit-exact with the MLX CPU path.
// Returns true and writes `out_spec` on success, or returns false if
// preconditions are not met so the caller can fall back to the MLX path.
bool vae_decoder_native_spec_cpu(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                 const mx::array& rows,
                                 const std::vector<int>& chunk_sizes,
                                 int64_t abs_row0,
                                 std::shared_ptr<VaeNativeKvState>& native_kv,
                                 std::vector<TrunkKV>& mlx_kv,
                                 mx::array& out_spec);

// Direct SME2 INT8 smopa + parallel pocketfft::c2r(3528) frames output [1, M, 3528] fp32.
bool vae_decoder_native_frames_cpu(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                   const mx::array& rows,
                                   const std::vector<int>& chunk_sizes,
                                   int64_t abs_row0,
                                   std::shared_ptr<VaeNativeKvState>& native_kv,
                                   std::vector<TrunkKV>& mlx_kv,
                                   mx::array& out_frames);

// Zero-MLX, 100% thread-safe pure-C++ AudioVAE frames decode on VendorTeam::vae_team().
// Safe to run concurrently with MLX AR+Flow on the main thread!
bool vae_decoder_native_frames_direct(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                      const uint16_t* rows_bf16, int M,
                                      const int* chunk_sizes, int n_chunks,
                                      int64_t abs_row0,
                                      std::shared_ptr<VaeNativeKvState>& native_kv,
                                      float* out_frames_f32,
                                      bool use_dedicated_vae_team = true);

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
