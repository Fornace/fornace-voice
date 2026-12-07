#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY

#include <mlx/mlx.h>

#include <memory>
#include <vector>

#include <utility>

#include "model/aggregator.h"
#include "model/dit_block.h"

namespace fornace_voice {

struct FlowMeanFlowNativeCache;

std::shared_ptr<FlowMeanFlowNativeCache> build_flow_meanflow_native_cache(
    const mx::array& dit_c_w, const mx::array& dit_c_b,
    const mx::array& dit_x_w, const mx::array& dit_x_b,
    const mx::array& dit_norm_w,
    const mx::array& dit_final_w, const mx::array& dit_final_b,
    const std::vector<DitBlockWeights>& dit_blocks,
    const std::vector<mx::array>& mf_th_1,
    const std::vector<mx::array>& mf_th_2,
    const LatentAggregator* aggregator = nullptr);

mx::array flow_meanflow_native_cpu(
    const std::shared_ptr<FlowMeanFlowNativeCache>& cache,
    const mx::array& z_diff,
    const mx::array& latent_history,
    const mx::array& initial_noise,
    const mx::array& omega_emb,
    int n_steps);

// Execute MeanFlow (1/2 steps, 8 DiT blocks) + LatentAggregator (4 DiT blocks)
// in ONE native CPU primitive and ONE VendorTeam::get().run() dispatch!
// Returns {sampled_f32 [B, 1, 64], next_emb_bf16 [B, 1, 896]}.
std::pair<mx::array, mx::array> flow_meanflow_and_agg_native_cpu(
    const std::shared_ptr<FlowMeanFlowNativeCache>& cache,
    const mx::array& z_diff,
    const mx::array& latent_history,
    const mx::array& initial_noise,
    const mx::array& omega_emb,
    int n_steps);

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
