#pragma once

#include <mlx/mlx.h>

#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/dims.h"
#include "model/aggregator.h"
#include "model/dit_block.h"
#include "model/weights.h"

namespace mx = mlx::core;

namespace fornace_voice {
#ifdef FORNACE_VOICE_CPU_ONLY
struct FlowMeanFlowNativeCache;
#endif

// Flow-matching DiT of Fornace Voice 0.5B (flowloss.cfm.model.). Mirrors
// fornace_voice/models/flow.py: CFM Euler solver and DiT with x_transformers
// interleaved RoPE.
class FlowDiT {
 public:
  // Compiled graphs exist for the EPSS grids of these step counts with the sway
  // coefficient below; they take no sigma or temperature (deterministic ODE).
  static constexpr float kCompiledSwayCoef = -1.0f;
  static bool has_compiled_graph(int steps) { return steps == 5 || steps == 10; }
  // True when the loaded checkpoint carries MeanFlow h_embedder + omega_embedder
  // weights for 1-step / 2-step CFG-distilled single-branch synthesis.
  bool has_meanflow() const { return has_meanflow_; }
  bool supports_compiled_graph(int steps) const {
    return has_compiled_graph(steps) || (has_meanflow_ && (steps == 1 || steps == 2));
  }
  // Fornace Voice excess cfg_scale -> MeanFlow omega = 1 - 1 / (1 + cfg_scale) in [0, 1).
  static float cfg_to_meanflow_omega(float cfg_scale) {
    const float g = cfg_scale > 0.0f ? cfg_scale : 0.0f;
    return g / (1.0f + g);
  }

  // `aggregator`, when given, is fused into the compiled sample-and-aggregate
  // graphs and must outlive this object.
  void load(const WeightMap& weights, mx::Dtype compute_dtype,
            const LatentAggregator* aggregator = nullptr,
            std::vector<mx::array>* pending = nullptr);

  // ODE sampling of one latent patch. `initial_noise` is [B, 64, 1] (stochastic
  // noise layout of flow.py) or [B, 1, 64]. Returns [B, 1, 64], including the
  // last step's SDE draw when temperature > 0, as fm/CFM.py does.
  mx::array sample_latent(
      const mx::array& z_diff,
      const mx::array& latent_history,
      const mx::array& initial_noise,
      int steps = 10,
      float cfg_scale = 2.0f,
      float sigma = 0.25f,
      float temperature = 0.0f,
      float sway_coef = -1.0f,
      bool use_epss = true) const;

  // Compiled flow + aggregator in one fused Metal graph (see has_compiled_graph;
  // needs the aggregator given to load). `cfg_scale` is a runtime graph input
  // and uses the official equation. Returns {sampled_latent [B, 1, 64],
  // next_inputs_embeds [B, 1, 896]}.
  //
  // B = 1 runs the graph traced once at load (the single-fragment path, which
  // keeps its exact shape and stays byte-identical). B > 1 is the batched
  // fragment path: the same Euler solve over B independent rows in each
  // classifier-free-guidance branch, on a graph traced on first use for that
  // batch. The solve is pure weight bandwidth - measured 17.0 ms per step at
  // B = 1 and 18.0 ms at B = 8 on bf16 - so batching B fragments costs almost
  // nothing more than one.
  mx::array meanflow_guidance(float cfg_scale) const;
  std::pair<mx::array, mx::array> sample_and_aggregate_compiled(
      const mx::array& z_diff,
      const mx::array& latent_history,
      const mx::array& initial_noise,
      int steps = 10,
      float cfg_scale = 2.0f,
      const mx::array* guidance = nullptr) const;

  // Compiled flow only: returns the sampled latent [1, 1, 64].
  mx::array sample_latent_compiled(const mx::array& z_diff,
                                   const mx::array& latent_history,
                                   const mx::array& initial_noise,
                                   int steps = 5,
                                   float cfg_scale = 2.0f) const;

 private:
  static constexpr int kTimeEmbDim = 256;

  using Graph = std::function<std::vector<mx::array>(const std::vector<mx::array>&)>;

  // One traced Metal graph for the whole Euler solve of `n_steps` steps, with
  // the `fused` aggregator inlined as its last op. `unit` broadcasts the
  // [1, 1, 1024] timestep embedding to the 2 * `batch` guidance rows.
  Graph build_graph(const std::vector<float>& grid, const std::vector<mx::array>& t_embs,
                    int n_steps, const LatentAggregator* fused, bool unit, int batch) const;
  // Single-branch CFG-distilled MeanFlow compiled graph (1-step or 2-step, zero
  // 2x CFG doubling). Takes {z_diff [B,1,896], latent_history [B,1,64],
  // initial_noise [B,1,64], omega_emb [B,1,1024]}.
  Graph build_meanflow_graph(int n_steps, const LatentAggregator* fused, int batch) const;
  mx::array embed_scalar_mlp(float value, const mx::array& w0, const mx::array& b0,
                             const mx::array& w2, const mx::array& b2, int batch) const;
  mx::array meanflow_step_reference(const mx::array& x, float t_scalar, float h_scalar,
                                    float omega_scalar, const mx::array& c_cond,
                                    const mx::array& latent_history) const;

  // DiT velocity with classifier-free guidance. Conditioning is batched (index
  // 0) with zero conditioning (index 1) and combined exactly as official
  // fm/CFM.py: pred + (pred - null_pred) * cfg.
  mx::array dit_velocity_cfg(const mx::array& x, float t_scalar, const mx::array& c_cond,
                             const mx::array& latent_history, float cfg_scale) const;
  // Timestep MLP: [N, 256] sinus embedding -> [N, hidden].
  mx::array time_mlp(const mx::array& t_in) const;
  mx::array dit_forward(const mx::array& x,
                        float t_scalar,
                        const mx::array& c_cond,
                        const mx::array& latent_history) const;

  mx::Dtype dtype_ = mx::float32;

  mx::array t_mlp0_w_ = mx::array(0.0f), t_mlp0_b_ = mx::array(0.0f);
  mx::array t_mlp2_w_ = mx::array(0.0f), t_mlp2_b_ = mx::array(0.0f);
  // Optional MeanFlow conditioning MLPs (present in MeanFlow-distilled checkpoints).
  bool has_meanflow_ = false;
  mx::array h_mlp0_w_ = mx::array(0.0f), h_mlp0_b_ = mx::array(0.0f);
  mx::array h_mlp2_w_ = mx::array(0.0f), h_mlp2_b_ = mx::array(0.0f);
  mx::array omega_mlp0_w_ = mx::array(0.0f), omega_mlp0_b_ = mx::array(0.0f);
  mx::array omega_mlp2_w_ = mx::array(0.0f), omega_mlp2_b_ = mx::array(0.0f);
  mx::array dit_x_w_ = mx::array(0.0f), dit_x_b_ = mx::array(0.0f);
  mx::array dit_c_w_ = mx::array(0.0f), dit_c_b_ = mx::array(0.0f);
  std::vector<DitBlockWeights> dit_blocks_;
  mx::array dit_norm_w_ = mx::array(0.0f);
  mx::array dit_final_w_ = mx::array(0.0f), dit_final_b_ = mx::array(0.0f);
  std::vector<mx::array> t_emb_10_;  // precomputed [2, 1, 1024] for 10 EPSS+sway steps
  std::vector<mx::array> t_emb_5_;   // precomputed [2, 1, 1024] for 5 EPSS+sway steps
  std::vector<mx::array> mf_th_1_;   // precomputed [1, 1, 1024] (t_emb(0)+h_emb(1))
  std::vector<mx::array> mf_th_2_;   // precomputed [1, 1, 1024] for (t=0,h=0.5), (t=0.5,h=0.5)
  Graph compiled_step10_;
  Graph compiled_step5_;
  Graph compiled_latent10_;
  Graph compiled_latent5_;
  Graph compiled_meanflow1_;
  Graph compiled_meanflow2_;
  Graph compiled_mf_latent1_;
  Graph compiled_mf_latent2_;
  // [1, 1, 1024] timestep embeddings (row 0 of the [2, 1, 1024] pair above),
  // broadcast to any batch inside the traced graph.
  std::vector<mx::array> t_emb10_unit_;
  std::vector<mx::array> t_emb5_unit_;
  // The ODE breakpoints the graphs were traced with and the aggregator they
  // inline, so a batch shape can be traced later, on its first use.
  std::vector<float> grid10_;
  std::vector<float> grid5_;
  const LatentAggregator* aggregator_ = nullptr;
  // Batched-fragment graphs, keyed by `steps * 256 + batch`. A batch shape is
  // traced on its first use, so this map is written after load() returned: the
  // mutex makes that safe, and the graph is copied out before it is invoked.
  mutable std::mutex batch_mu_;
  mutable std::unordered_map<int, Graph> compiled_batch_;
#ifdef FORNACE_VOICE_CPU_ONLY
  std::shared_ptr<FlowMeanFlowNativeCache> ensure_mf_native_cache() const;
  mutable std::shared_ptr<FlowMeanFlowNativeCache> mf_native_cache_;
#endif
};

}  // namespace fornace_voice
