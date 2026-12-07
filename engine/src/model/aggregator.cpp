#include "model/aggregator.h"

#include <mlx/fast.h>

#include "common/dims.h"

namespace fornace_voice {
namespace {

constexpr float kRmsEps = 1e-6f;

}  // namespace

void LatentAggregator::load(const WeightMap& w, mx::Dtype compute_dtype,
                            std::vector<mx::array>* pending) {
  dtype_ = compute_dtype;
  const std::string p = "linear_proj_audio.";
  cls_ = mx::reshape(dit_weight(w, p + "word_embedder.weight", false, dtype_), {1, 1, kDitHidden});
  x_w_ = dit_weight(w, p + "x_embedder.weight", true, dtype_);
  x_b_ = dit_weight(w, p + "x_embedder.bias", false, dtype_);
  blocks_ = load_dit_blocks(w, p, dtype_);
  norm_w_ = dit_weight(w, p + "final_layer.norm_final.weight", false, dtype_);
  final_w_ = dit_weight(w, p + "final_layer.linear.weight", true, dtype_);
  final_b_ = dit_weight(w, p + "final_layer.linear.bias", false, dtype_);
  std::vector<mx::array> all{cls_, x_w_, x_b_, norm_w_, final_w_, final_b_};
  append_block_arrays(blocks_, all);
  materialize(all, pending);
}

mx::array LatentAggregator::aggregate_impl(const mx::array& latents, bool compiled) const {
  const int B = latents.shape(0);
  const bool fused = dtype_ != mx::float32;
  auto h = fused ? mx::addmm(x_b_, latents, x_w_) : dit_linear(latents, x_w_, x_b_);
  h = mx::concatenate({mx::broadcast_to(cls_, {B, 1, kDitHidden}), h}, 1);
  h = dit_block_stack(h, blocks_, dtype_, 0, compiled);
  auto normed = fused ? mx::fast::rms_norm(h, norm_w_, kRmsEps) : dit_rms_norm(h, norm_w_);
  h = fused ? mx::addmm(final_b_, normed, final_w_) : dit_linear(normed, final_w_, final_b_);
  return mx::slice(h, {0, 0, 0}, {B, 1, kLmHidden});  // cls position only
}

mx::array LatentAggregator::aggregate(const mx::array& latents) const {
  return aggregate_impl(latents, /*compiled=*/false);
}

mx::array LatentAggregator::aggregate_in_graph(const mx::array& latents) const {
  return aggregate_impl(latents, /*compiled=*/true);
}

mx::array LatentAggregator::aggregate_compiled(const mx::array& latents) const {
  if (!compiled_) {
    // Shape-specialised: the slices take their extents from the input shape,
    // which a shapeless trace cannot infer.
    compiled_ = mx::compile([this](const std::vector<mx::array>& in) -> std::vector<mx::array> {
      return {aggregate_in_graph(in[0])};
    });
  }
  return compiled_({latents})[0];
}

}  // namespace fornace_voice
