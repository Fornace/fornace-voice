#pragma once

#include <mlx/mlx.h>

#include <memory>
#include <vector>

#include "common/dims.h"

namespace mx = mlx::core;

namespace fornace_voice {

struct KVCache;

#ifdef FORNACE_VOICE_CPU_ONLY

struct LmNativeLayerInput {
  mx::array input_ln_w;
  mx::array qkv_w;
  mx::array qkv_b;
  mx::array o_w;
  mx::array post_ln_w;
  mx::array gate_up_w;
  mx::array down_w;
};

struct LmNativeStepCache;

std::shared_ptr<LmNativeStepCache> make_lm_native_step_cache();

// Fused 24-layer single-token (B=1, T=1, mask=nullptr) BF16 CPU Lm step.
// Returns true and writes z_diff into `out` while updating `cache` (donating
// owned KV buffers zero-copy when possible), or returns false if preconditions
// are not met so the caller can run the generic MLX path.
bool lm_native_step_cpu(std::shared_ptr<LmNativeStepCache>& state,
                           const std::vector<LmNativeLayerInput>& layers,
                           const mx::array& norm_w,
                           const mx::array& inputs_embeds,
                           KVCache& cache,
                           mx::array& out);

bool lm_native_prefill_cpu(std::shared_ptr<LmNativeStepCache>& state,
                              const std::vector<LmNativeLayerInput>& layers,
                              const mx::array& norm_w,
                              const mx::array& inputs_embeds,
                              KVCache& cache,
                              mx::array& out);

// Lockstep multi-clause batched AR decode (B = 2..4 independent clauses sharing ONE weight pass).
bool lm_native_step_batch_cpu(std::shared_ptr<LmNativeStepCache>& state,
                                 const std::vector<LmNativeLayerInput>& layers,
                                 const mx::array& norm_w,
                                 const mx::array& inputs_embeds,
                                 std::vector<KVCache*>& caches,
                                 mx::array& out);

// Lockstep multi-clause batched SME2 bfmopa prefill (B = 2..4 independent clauses sharing ONE weight pass).
bool lm_native_prefill_batch_cpu(std::shared_ptr<LmNativeStepCache>& state,
                                    const std::vector<LmNativeLayerInput>& layers,
                                    const mx::array& norm_w,
                                    const std::vector<mx::array>& inputs_embeds,
                                    std::vector<KVCache*>& caches,
                                    mx::array& out);

#endif  // FORNACE_VOICE_CPU_ONLY

}  // namespace fornace_voice
