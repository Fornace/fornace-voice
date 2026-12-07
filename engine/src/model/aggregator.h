// Latent aggregator of Fornace Voice (linear_proj_audio.): projects 64-d
// latents back into the 896-d LLM input space through a cls token and the DiT
// blocks (fornace_voice/models/flow.py Aggregator).
#pragma once

#include <mlx/mlx.h>

#include <functional>
#include <vector>

#include "model/dit_block.h"
#include "model/weights.h"

namespace mx = mlx::core;

namespace fornace_voice {

class LatentAggregator {
 public:
  void load(const WeightMap& weights, mx::Dtype compute_dtype,
            std::vector<mx::array>* pending = nullptr);

  // Latents [B, T, 64] -> cls row [B, 1, 896].
  mx::array aggregate(const mx::array& latents) const;
  // Same as aggregate() when called inside an outer mx::compile graph.
  mx::array aggregate_in_graph(const mx::array& latents) const;
  // The same projection through a compiled Metal graph, traced on first use
  // for its input shape. The duplex tick runs it on the batch-2 pair
  // [u_t ; m_{t-1}] every 80 ms, where the blocks are launch-bound.
  mx::array aggregate_compiled(const mx::array& latents) const;

  const mx::array& cls() const { return cls_; }
  const mx::array& x_w() const { return x_w_; }
  const mx::array& x_b() const { return x_b_; }
  const std::vector<DitBlockWeights>& blocks() const { return blocks_; }
  const mx::array& norm_w() const { return norm_w_; }
  const mx::array& final_w() const { return final_w_; }
  const mx::array& final_b() const { return final_b_; }

 private:
  mx::array aggregate_impl(const mx::array& latents, bool compiled) const;
  mx::Dtype dtype_ = mx::float32;
  mx::array cls_ = mx::array(0.0f);  // [1, 1, 1024]
  mx::array x_w_ = mx::array(0.0f), x_b_ = mx::array(0.0f);
  std::vector<DitBlockWeights> blocks_;
  mx::array norm_w_ = mx::array(0.0f);
  mx::array final_w_ = mx::array(0.0f), final_b_ = mx::array(0.0f);
  mutable std::function<std::vector<mx::array>(const std::vector<mx::array>&)> compiled_;
};

}  // namespace fornace_voice
