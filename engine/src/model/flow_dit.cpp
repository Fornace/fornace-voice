#include "model/flow_dit.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/flow_native_step.h"
#endif

#include <mlx/fast.h>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace fornace_voice {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kHalfPi = static_cast<float>(kPi / 2.0);  // 1.5707964f
constexpr float kRmsEps = 1e-6f;
constexpr float kTimeScale = 1000.0f;  // SinusPositionEmbedding(scale=1000)

// The timestep embedding and the ODE grid exist twice: the reference form
// (MLX float32 ops, so the float32 path matches flow.py bit for bit) and the
// host form (computed on the CPU, for the fused bf16/fp16 path and the
// precomputed compiled-graph embeddings).

// SinusPositionEmbedding(256)(t, scale=1000), host form, [1, 256] in `dt`.
mx::array sinus_embed_host(float t, mx::Dtype dt) {
  constexpr int half = 256 / 2;
  const float log_step = static_cast<float>(-std::log(10000.0) / (half - 1));
  float buf[256];
  for (int i = 0; i < half; ++i) {
    float ang = (kTimeScale * t) * std::exp(static_cast<float>(i) * log_step);
    buf[i] = std::sin(ang);
    buf[half + i] = std::cos(ang);
  }
  return mx::astype(mx::array(buf, mx::Shape{1, 256}, mx::float32), dt);
}

// SinusPositionEmbedding(256)(t, scale=1000), reference form, [256].
mx::array sinus_embed_reference(float t) {
  const int half = 256 / 2;
  const float log_step = static_cast<float>(-std::log(10000.0) / (half - 1));
  auto freqs = mx::exp(mx::arange(half, mx::float32) * log_step);
  auto angles = (kTimeScale * t) * freqs;
  return mx::concatenate({mx::sin(angles), mx::cos(angles)});
}

// flow.py get_epss_timesteps: fixed Euler grids expressed in 1/32 units.
const std::vector<int>* epss_grid(int steps) {
  static const std::vector<int> g5{0, 2, 4, 8, 16, 32};
  static const std::vector<int> g6{0, 2, 4, 6, 8, 16, 32};
  static const std::vector<int> g7{0, 2, 4, 6, 8, 16, 24, 32};
  static const std::vector<int> g10{0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32};
  static const std::vector<int> g12{0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32};
  static const std::vector<int> g16{0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};
  switch (steps) {
    case 5: return &g5;
    case 6: return &g6;
    case 7: return &g7;
    case 10: return &g10;
    case 12: return &g12;
    case 16: return &g16;
    default: return nullptr;
  }
}

// EPSS grid (or linspace) plus the sway transform, host form.
std::vector<float> timesteps_host(int steps, bool use_epss, float sway_coef) {
  const std::vector<int>* grid = use_epss ? epss_grid(steps) : nullptr;
  std::vector<float> out;
  if (grid != nullptr) {
    out.resize(grid->size());
    for (size_t i = 0; i < grid->size(); ++i) {
      float ti = (1.0f / 32.0f) * static_cast<float>((*grid)[i]);
      out[i] = ti + sway_coef * (std::cos(kHalfPi * ti) - 1.0f + ti);
    }
  } else {
    out.resize(steps + 1);
    for (int i = 0; i <= steps; ++i) {
      float ti = static_cast<float>(i) / static_cast<float>(steps);
      out[i] = ti + sway_coef * (std::cos(kHalfPi * ti) - 1.0f + ti);
    }
  }
  return out;
}

// EPSS grid (or linspace) plus the sway transform, reference form: evaluated in
// float32 MLX ops like flow.py so the ODE breakpoints match bit for bit.
std::vector<float> timesteps_reference(int steps, bool use_epss, float sway_coef) {
  mx::array t = mx::array(0.0f);
  const std::vector<int>* grid = use_epss ? epss_grid(steps) : nullptr;
  if (grid != nullptr) {
    std::vector<float> scaled(grid->size());
    for (size_t i = 0; i < grid->size(); ++i) {
      scaled[i] = (1.0f / 32.0f) * static_cast<float>((*grid)[i]);
    }
    t = mx::array(scaled.data(), mx::Shape{static_cast<int>(scaled.size())}, mx::float32);
  } else {
    t = mx::linspace(0.0f, 1.0f, steps + 1);
  }
  t = t + sway_coef * (mx::cos(kHalfPi * t) - 1.0f + t);
  mx::eval(t);
  const float* data = t.data<float>();
  return std::vector<float>(data, data + t.size());
}

mx::array to_row_layout(const mx::array& noise) {
  // [B, 64, 1] (flow.py stochastic noise layout) -> [B, 1, 64]
  if (noise.ndim() == 3 && noise.shape(1) == kLatentDim) return mx::transpose(noise, {0, 2, 1});
  return noise;
}

}  // namespace

void FlowDiT::load(const WeightMap& w, mx::Dtype compute_dtype,
                   const LatentAggregator* aggregator, std::vector<mx::array>* pending) {
  dtype_ = compute_dtype;
  const std::string dp = "flowloss.cfm.model.";
  t_mlp0_w_ = dit_weight(w, dp + "t_embedder.time_mlp.0.weight", true, dtype_);
  t_mlp0_b_ = dit_weight(w, dp + "t_embedder.time_mlp.0.bias", false, dtype_);
  t_mlp2_w_ = dit_weight(w, dp + "t_embedder.time_mlp.2.weight", true, dtype_);
  t_mlp2_b_ = dit_weight(w, dp + "t_embedder.time_mlp.2.bias", false, dtype_);
  dit_x_w_ = dit_weight(w, dp + "x_embedder.weight", true, dtype_);
  dit_x_b_ = dit_weight(w, dp + "x_embedder.bias", false, dtype_);
  dit_c_w_ = dit_weight(w, dp + "c_embedder.cond_embedder.weight", true, dtype_);
  dit_c_b_ = dit_weight(w, dp + "c_embedder.cond_embedder.bias", false, dtype_);
  dit_blocks_ = load_dit_blocks(w, dp, dtype_);
  dit_norm_w_ = dit_weight(w, dp + "final_layer.norm_final.weight", false, dtype_);
  dit_final_w_ = dit_weight(w, dp + "final_layer.linear.weight", true, dtype_);
  dit_final_b_ = dit_weight(w, dp + "final_layer.linear.bias", false, dtype_);

  // Materialize the compute-dtype copies before the checkpoint map goes away.
  std::vector<mx::array> all{t_mlp0_w_, t_mlp0_b_, t_mlp2_w_, t_mlp2_b_,
                             dit_x_w_, dit_x_b_, dit_c_w_, dit_c_b_,
                             dit_norm_w_, dit_final_w_, dit_final_b_};
  append_block_arrays(dit_blocks_, all);

  // Strict all-or-none detection of optional MeanFlow h_embedder + omega_embedder adapters.
  const std::string mf_keys[8] = {
      dp + "h_embedder.time_mlp.0.weight",     dp + "h_embedder.time_mlp.0.bias",
      dp + "h_embedder.time_mlp.2.weight",     dp + "h_embedder.time_mlp.2.bias",
      dp + "omega_embedder.time_mlp.0.weight", dp + "omega_embedder.time_mlp.0.bias",
      dp + "omega_embedder.time_mlp.2.weight", dp + "omega_embedder.time_mlp.2.bias",
  };
  int mf_present = 0;
  for (const auto& k : mf_keys) {
    if (w.find(k) != w.end()) ++mf_present;
  }
  if (mf_present > 0 && mf_present < 8) {
    throw std::runtime_error("FlowDiT: partial MeanFlow embedder tensors (" +
                             std::to_string(mf_present) + "/8); checkpoint is incomplete");
  }
  has_meanflow_ = (mf_present == 8);
  if (has_meanflow_) {
    h_mlp0_w_ = dit_weight(w, mf_keys[0], true, dtype_);
    h_mlp0_b_ = dit_weight(w, mf_keys[1], false, dtype_);
    h_mlp2_w_ = dit_weight(w, mf_keys[2], true, dtype_);
    h_mlp2_b_ = dit_weight(w, mf_keys[3], false, dtype_);
    omega_mlp0_w_ = dit_weight(w, mf_keys[4], true, dtype_);
    omega_mlp0_b_ = dit_weight(w, mf_keys[5], false, dtype_);
    omega_mlp2_w_ = dit_weight(w, mf_keys[6], true, dtype_);
    omega_mlp2_b_ = dit_weight(w, mf_keys[7], false, dtype_);
    all.insert(all.end(), {h_mlp0_w_, h_mlp0_b_, h_mlp2_w_, h_mlp2_b_,
                           omega_mlp0_w_, omega_mlp0_b_, omega_mlp2_w_, omega_mlp2_b_});
  }

  // Timestep embeddings [2, 1, 1024] of the compiled 10-step and 5-step grids.
  const std::vector<float> grid10 = timesteps_host(10, true, kCompiledSwayCoef);
  const std::vector<float> grid5 = timesteps_host(5, true, kCompiledSwayCoef);
  auto embed_grid = [&](const std::vector<float>& grid, int n_steps, std::vector<mx::array>& out) {
    out.clear();
    for (int idx = 0; idx < n_steps; ++idx) {
      mx::array t_in = mx::broadcast_to(sinus_embed_host(grid[idx], dtype_), {2, kTimeEmbDim});
      mx::array t_e = mx::addmm(t_mlp0_b_, t_in, t_mlp0_w_);
      t_e = mx::addmm(t_mlp2_b_, t_e * mx::sigmoid(t_e), t_mlp2_w_);
      t_e = mx::reshape(t_e, {2, 1, kDitHidden});
      out.push_back(t_e);
      all.push_back(t_e);
    }
  };
  embed_grid(grid10, 10, t_emb_10_);
  embed_grid(grid5, 5, t_emb_5_);

  mf_th_1_.clear();
  mf_th_2_.clear();
#ifdef FORNACE_VOICE_CPU_ONLY
  {
    const std::lock_guard<std::mutex> lock(batch_mu_);
    mf_native_cache_.reset();
  }
#endif
  if (has_meanflow_) {
    auto eval_th = [&](float t_val, float h_val) {
      mx::array te = embed_scalar_mlp(t_val, t_mlp0_w_, t_mlp0_b_, t_mlp2_w_, t_mlp2_b_, 1);
      mx::array he = embed_scalar_mlp(h_val, h_mlp0_w_, h_mlp0_b_, h_mlp2_w_, h_mlp2_b_, 1);
      mx::array sum = mx::reshape(te + he, {1, 1, kDitHidden});
      all.push_back(sum);
      return sum;
    };
    mf_th_1_.push_back(eval_th(0.0f, 1.0f));
    mf_th_2_.push_back(eval_th(0.0f, 0.5f));
    mf_th_2_.push_back(eval_th(0.5f, 0.5f));
  }
  materialize(all, pending);

  aggregator_ = aggregator;
  grid10_ = grid10;
  grid5_ = grid5;
  if (aggregator != nullptr) {
    compiled_step10_ = build_graph(grid10, t_emb_10_, 10, aggregator, false, 1);
    compiled_step5_ = build_graph(grid5, t_emb_5_, 5, aggregator, false, 1);
  }
  compiled_latent10_ = build_graph(grid10, t_emb_10_, 10, nullptr, false, 1);
  compiled_latent5_ = build_graph(grid5, t_emb_5_, 5, nullptr, false, 1);
  if (has_meanflow_) {
    if (aggregator != nullptr) {
      compiled_meanflow1_ = build_meanflow_graph(1, aggregator, 1);
      compiled_meanflow2_ = build_meanflow_graph(2, aggregator, 1);
    }
    compiled_mf_latent1_ = build_meanflow_graph(1, nullptr, 1);
    compiled_mf_latent2_ = build_meanflow_graph(2, nullptr, 1);
  }

  // Row 0 of the pair layout: both guidance branches take the same timestep
  // embedding, so it broadcasts to any batch size.
  auto unit_of = [](const std::vector<mx::array>& pairs, std::vector<mx::array>& out) {
    out.clear();
    for (const mx::array& t : pairs) out.push_back(mx::slice(t, {0, 0, 0}, {1, 1, kDitHidden}));
  };
  unit_of(t_emb_10_, t_emb10_unit_);
  unit_of(t_emb_5_, t_emb5_unit_);
}

FlowDiT::Graph FlowDiT::build_graph(const std::vector<float>& grid,
                                    const std::vector<mx::array>& t_embs, int n_steps,
                                    const LatentAggregator* fused, bool unit, int batch) const {
  return mx::compile([this, grid, t_embs, n_steps, fused, unit, batch](
                         const std::vector<mx::array>& in) -> std::vector<mx::array> {
    const int B = batch > 0 ? batch : in[0].shape(0);
    const int BB = 2 * B;
    const mx::array& z_diff = in[0];          // [B, 1, 896]
    const mx::array& latent_history = in[1];  // [B, 1, 64]
    mx::array y = in[2];                      // [B, 1, 64]

    // Both guidance branches take the same history row and the same patch row,
    // so project B rows and duplicate the result: the fused graph then runs
    // those two embeddings at half the rows.
    mx::array c_in = mx::concatenate({z_diff, mx::zeros_like(z_diff)}, 0);
    mx::array c_proj = mx::addmm(dit_c_b_, c_in, dit_c_w_);
    mx::array h_row = mx::addmm(dit_x_b_, latent_history, dit_x_w_);  // [B, 1, 1024]
    mx::array h_proj = mx::concatenate({h_row, h_row}, 0);
    auto t_emb = [&](int idx) {
      return unit ? mx::broadcast_to(t_embs[idx], {BB, 1, kDitHidden}) : t_embs[idx];
    };

    for (int idx = 0; idx < n_steps; ++idx) {
      const float dt = grid[idx + 1] - grid[idx];
      mx::array y_cond = t_emb(idx) + c_proj;
      mx::array x_row = mx::addmm(dit_x_b_, y, dit_x_w_);  // [B, 1, 1024]
      mx::array tokens = mx::concatenate({y_cond, h_proj, mx::concatenate({x_row, x_row}, 0)}, 1);
      tokens = dit_block_stack(tokens, dit_blocks_, dtype_, -1, /*compiled=*/true);
      mx::array out = mx::addmm(dit_final_b_, mx::fast::rms_norm(tokens, dit_norm_w_, kRmsEps), dit_final_w_);
      mx::array pred = mx::slice(out, {0, 2, 0}, {BB, 3, kLatentDim});
      mx::array cond = mx::slice(pred, {0, 0, 0}, {B, 1, kLatentDim});
      mx::array uncond = mx::slice(pred, {B, 0, 0}, {BB, 1, kLatentDim});
      // Official fm/CFM.py: pred + (pred - null_pred) * cfg_scale.
      mx::array vel = cond + (cond - uncond) * in[3];
      y = y + dt * vel;
    }

    if (fused == nullptr) return {y};
    return {y, fused->aggregate_in_graph(y)};
  });
}

mx::array FlowDiT::embed_scalar_mlp(float value, const mx::array& w0, const mx::array& b0,
                                    const mx::array& w2, const mx::array& b2, int batch) const {
  mx::array in = (dtype_ == mx::float32)
                     ? mx::broadcast_to(mx::reshape(sinus_embed_reference(value), {1, kTimeEmbDim}),
                                        {batch, kTimeEmbDim})
                     : mx::broadcast_to(sinus_embed_host(value, dtype_), {batch, kTimeEmbDim});
  mx::array h = mx::addmm(b0, in, w0);
  return mx::addmm(b2, h * mx::sigmoid(h), w2);
}

#ifdef FORNACE_VOICE_CPU_ONLY
std::shared_ptr<FlowMeanFlowNativeCache> FlowDiT::ensure_mf_native_cache() const {
  const std::lock_guard<std::mutex> lock(batch_mu_);
  if (!mf_native_cache_ && has_meanflow_ && dtype_ == mx::bfloat16 &&
      mx::default_device() == mx::Device::cpu) {
    mf_native_cache_ = build_flow_meanflow_native_cache(
        dit_c_w_, dit_c_b_, dit_x_w_, dit_x_b_, dit_norm_w_, dit_final_w_, dit_final_b_,
        dit_blocks_, mf_th_1_, mf_th_2_, aggregator_);
  }
  return mf_native_cache_;
}
#endif

FlowDiT::Graph FlowDiT::build_meanflow_graph(int n_steps, const LatentAggregator* fused,
                                             int batch) const {
  const std::vector<mx::array>& th = (n_steps == 1) ? mf_th_1_ : mf_th_2_;
  const float step_dt = 1.0f / static_cast<float>(n_steps);
  return mx::compile([this, th, n_steps, step_dt, fused, batch](
                         const std::vector<mx::array>& in) -> std::vector<mx::array> {
    const int B = batch > 0 ? batch : in[0].shape(0);
    const mx::array& z_diff = in[0];          // [B, 1, 896]
    const mx::array& latent_history = in[1];  // [B, 1, 64]
    mx::array y = in[2];                      // [B, 1, 64]
    const mx::array& omega_emb = in[3];       // [1, 1, 1024]

#ifdef FORNACE_VOICE_CPU_ONLY
    if (B >= 1 && B <= 4 && (n_steps == 1 || n_steps == 2) && dtype_ == mx::bfloat16 &&
        mx::default_device() == mx::Device::cpu && z_diff.ndim() == 3 && z_diff.shape(1) == 1 &&
        z_diff.shape(2) == kLmHidden && z_diff.dtype() == mx::bfloat16 &&
        (latent_history.dtype() == mx::bfloat16 || latent_history.dtype() == mx::float32) &&
        y.dtype() == mx::bfloat16 && omega_emb.dtype() == mx::bfloat16) {
      auto cache = ensure_mf_native_cache();
      if (cache) {
        mx::array y_out =
            flow_meanflow_native_cpu(cache, z_diff, latent_history, y, omega_emb, n_steps);
        if (fused == nullptr) return {y_out};
        return {y_out, fused->aggregate_in_graph(y_out)};
      }
    }
#endif

    // Single-branch CFG-distilled MeanFlow: no 2x batch doubling!
    mx::array c_proj = mx::addmm(dit_c_b_, z_diff, dit_c_w_);
    mx::array h_proj = mx::addmm(dit_x_b_, latent_history, dit_x_w_);
    mx::array base_cond = c_proj + mx::broadcast_to(omega_emb, {B, 1, kDitHidden});

    for (int idx = 0; idx < n_steps; ++idx) {
      mx::array y_cond = base_cond + mx::broadcast_to(th[idx], {B, 1, kDitHidden});
      mx::array x_proj = mx::addmm(dit_x_b_, y, dit_x_w_);
      mx::array tokens = mx::concatenate({y_cond, h_proj, x_proj}, 1);
      tokens = dit_block_stack(tokens, dit_blocks_, dtype_, 2, /*compiled=*/true);
      mx::array out = mx::addmm(dit_final_b_, mx::fast::rms_norm(tokens, dit_norm_w_, kRmsEps),
                                dit_final_w_);
      mx::array u_pred = mx::slice(out, {0, 2, 0}, {B, 3, kLatentDim});
      y = (n_steps == 1) ? (y + u_pred) : (y + step_dt * u_pred);
    }

    if (fused == nullptr) return {y};
    return {y, fused->aggregate_in_graph(y)};
  });
}

mx::array FlowDiT::meanflow_step_reference(const mx::array& x, float t_scalar, float h_scalar,
                                           float omega_scalar, const mx::array& c_cond,
                                           const mx::array& latent_history) const {
  const int B = x.shape(0);
  const int c_len = c_cond.shape(1);
  mx::array t_emb = embed_scalar_mlp(t_scalar, t_mlp0_w_, t_mlp0_b_, t_mlp2_w_, t_mlp2_b_, B);
  mx::array h_emb = embed_scalar_mlp(h_scalar, h_mlp0_w_, h_mlp0_b_, h_mlp2_w_, h_mlp2_b_, B);
  mx::array w_emb =
      embed_scalar_mlp(omega_scalar, omega_mlp0_w_, omega_mlp0_b_, omega_mlp2_w_, omega_mlp2_b_, B);
  mx::array sum_emb = mx::reshape(t_emb + h_emb + w_emb, {B, 1, kDitHidden});
  mx::array y_cond = mx::broadcast_to(sum_emb, {B, c_len, kDitHidden}) +
                     dit_linear(c_cond, dit_c_w_, dit_c_b_);
  mx::array tokens = mx::concatenate(
      {y_cond, dit_linear(latent_history, dit_x_w_, dit_x_b_), dit_linear(x, dit_x_w_, dit_x_b_)},
      1);
  for (const auto& bw : dit_blocks_) tokens = dit_block(tokens, bw, dtype_);
  mx::array out = dit_linear(dit_rms_norm(tokens, dit_norm_w_), dit_final_w_, dit_final_b_);
  const int T = out.shape(1);
  return mx::slice(out, {0, T - 1, 0}, {B, T, kLatentDim});
}

mx::array FlowDiT::time_mlp(const mx::array& t_in) const {
  auto t_emb = dit_linear(t_in, t_mlp0_w_, t_mlp0_b_);
  return dit_linear(t_emb * mx::sigmoid(t_emb), t_mlp2_w_, t_mlp2_b_);  // SiLU
}

mx::array FlowDiT::dit_forward(const mx::array& x,
                               float t_scalar,
                               const mx::array& c_cond,
                               const mx::array& latent_history) const {
  const int B = x.shape(0);
  const int c_len = c_cond.shape(1);

  // flow.py broadcasts the scalar t to (B,) before the timestep MLP, so the MLP
  // runs on B rows; MLX dispatches a different matmul kernel for M == 1 vs M > 1,
  // so keeping the reference batch shape matters for bit-level agreement.
  auto t_in = mx::broadcast_to(mx::reshape(sinus_embed_reference(t_scalar), {1, kTimeEmbDim}),
                               {B, kTimeEmbDim});
  auto t_emb = time_mlp(t_in);

  // [y(cond) | history | patch] through the blocks and the final layer.
  auto y = mx::broadcast_to(mx::reshape(t_emb, {B, 1, kDitHidden}), {B, c_len, kDitHidden}) +
           dit_linear(c_cond, dit_c_w_, dit_c_b_);
  auto tokens = mx::concatenate(
      {y, dit_linear(latent_history, dit_x_w_, dit_x_b_), dit_linear(x, dit_x_w_, dit_x_b_)}, 1);
  for (const auto& bw : dit_blocks_) tokens = dit_block(tokens, bw, dtype_);
  return dit_linear(dit_rms_norm(tokens, dit_norm_w_), dit_final_w_, dit_final_b_);
}

mx::array FlowDiT::dit_velocity_cfg(const mx::array& x,
                                    float t_scalar,
                                    const mx::array& c_cond,
                                    const mx::array& latent_history,
                                    float cfg_scale) const {
  // Official fm/dit.py:forward_with_cfg computes both branches unconditionally;
  // a scale of 1 still needs the null prediction. Index 0 is the real
  // conditioning, index 1 the null (zero) conditioning.
  mx::array x_in = mx::concatenate({x, x}, 0);
  mx::array h_in = mx::concatenate({latent_history, latent_history}, 0);
  mx::array c_in = mx::concatenate({c_cond, mx::zeros_like(c_cond)}, 0);
  auto out = dit_forward(x_in, t_scalar, c_in, h_in);
  const int B = out.shape(0);
  const int T = out.shape(1);
  const int C = out.shape(2);
  auto pred = mx::slice(out, {0, T - 1, 0}, {B, T, C});  // patch_size = 1
  auto cond = mx::slice(pred, {0, 0, 0}, {1, 1, C});
  auto uncond = mx::slice(pred, {1, 0, 0}, {2, 1, C});
  return cond + (cond - uncond) * cfg_scale;
}

mx::array FlowDiT::sample_latent(const mx::array& z_diff,
                                 const mx::array& latent_history,
                                 const mx::array& initial_noise,
                                 int steps,
                                 float cfg_scale,
                                 float sigma,
                                 float temperature,
                                 float sway_coef,
                                 bool use_epss) const {
  if (steps < 1) {
    throw std::invalid_argument("sample_latent: steps must be >= 1");
  }
  mx::array y = to_row_layout(initial_noise);

  // CFG-distilled MeanFlow path: 1-step (t=0, h=1) or 2-step (t=0,0.5, h=0.5).
  if (has_meanflow_ && (steps == 1 || steps == 2)) {
    const float omega = cfg_to_meanflow_omega(cfg_scale);
    const float h = 1.0f / static_cast<float>(steps);
    for (int idx = 0; idx < steps; ++idx) {
      const float t0 = static_cast<float>(idx) * h;
      mx::array u = meanflow_step_reference(y, t0, h, omega, z_diff, latent_history);
      y = (steps == 1) ? (y + u) : (y + h * u);
      if (temperature > 0.0f) {
        const float shift = sigma * std::sqrt(temperature) * std::sqrt(h);
        y = y + shift * mx::random::normal(y.shape(), y.dtype());
      }
    }
    return y;
  }

  if (dtype_ != mx::float32) {
    const std::vector<float> grid = timesteps_host(steps, use_epss, sway_coef);
    const int n = static_cast<int>(grid.size());
    // Both guidance branches take the same history row and the same patch row,
    // so project B rows and duplicate the result: the fused graph then runs
    // those two embeddings at half the rows.
    mx::array c_in = mx::concatenate({z_diff, mx::zeros_like(z_diff)}, 0);
    mx::array c_proj = mx::addmm(dit_c_b_, c_in, dit_c_w_);
    mx::array h_row = mx::addmm(dit_x_b_, latent_history, dit_x_w_);  // [B, 1, 1024]
    mx::array h_proj = mx::concatenate({h_row, h_row}, 0);
    const int B = c_in.shape(0);
    const int c_len = c_in.shape(1);

    for (int idx = 0; idx + 1 < n; ++idx) {
      const float t0 = grid[idx];
      const float t1 = grid[idx + 1];
      const float dt = t1 - t0;

      mx::array t_in = mx::broadcast_to(sinus_embed_host(t0, dtype_), {B, kTimeEmbDim});
      mx::array t_emb = mx::addmm(t_mlp0_b_, t_in, t_mlp0_w_);
      t_emb = mx::addmm(t_mlp2_b_, t_emb * mx::sigmoid(t_emb), t_mlp2_w_);
      mx::array y_cond = mx::broadcast_to(mx::reshape(t_emb, {B, 1, kDitHidden}), {B, c_len, kDitHidden}) + c_proj;

      mx::array x_row = mx::addmm(dit_x_b_, y, dit_x_w_);  // [B, 1, 1024]
      mx::array tokens = mx::concatenate({y_cond, h_proj, mx::concatenate({x_row, x_row}, 0)}, 1);
      for (const auto& bw : dit_blocks_) tokens = dit_block(tokens, bw, dtype_);
      mx::array out = mx::addmm(dit_final_b_, mx::fast::rms_norm(tokens, dit_norm_w_, kRmsEps), dit_final_w_);
      const int T = out.shape(1);
      mx::array pred = mx::slice(out, {0, T - 1, 0}, {B, T, kLatentDim});
      // Official fm/CFM.py: pred + (pred - null_pred) * cfg_scale.
      auto cond = mx::slice(pred, {0, 0, 0}, {1, 1, kLatentDim});
      auto uncond = mx::slice(pred, {1, 0, 0}, {2, 1, kLatentDim});
      mx::array vel = cond + (cond - uncond) * cfg_scale;
      mx::array y1 = y + dt * vel;
      if (temperature > 0.0f) {
        const float shift = sigma * std::sqrt(temperature) * std::sqrt(std::fabs(dt));
        y = y1 + shift * mx::random::normal(y.shape(), y.dtype());
      } else {
        y = y1;
      }
    }
    return y;
  }

  const std::vector<float> grid = timesteps_reference(steps, use_epss, sway_coef);
  const int n = static_cast<int>(grid.size());
  for (int idx = 0; idx + 1 < n; ++idx) {
    const float t0 = grid[idx];
    const float dt = grid[idx + 1] - t0;
    auto y1 = y + dt * dit_velocity_cfg(y, t0, z_diff, latent_history, cfg_scale);
    if (temperature > 0.0f) {
      const float shift = sigma * std::sqrt(temperature) * std::sqrt(std::fabs(dt));
      y = y1 + shift * mx::random::normal(y.shape(), y.dtype());
    } else {
      y = y1;  // noise shift is exactly zero when temperature == 0
    }
  }
  return y;
}

mx::array FlowDiT::meanflow_guidance(float cfg_scale) const {
  return mx::reshape(embed_scalar_mlp(cfg_to_meanflow_omega(cfg_scale), omega_mlp0_w_, omega_mlp0_b_,
                                     omega_mlp2_w_, omega_mlp2_b_, 1), {1, 1, kDitHidden});
}

std::pair<mx::array, mx::array> FlowDiT::sample_and_aggregate_compiled(
    const mx::array& z_diff,
    const mx::array& latent_history,
    const mx::array& initial_noise,
    int steps,
    float cfg_scale, const mx::array* guidance) const {
  if (!compiled_step5_) {
    throw std::logic_error("FlowDiT: sample_and_aggregate_compiled needs the aggregator given to load");
  }
  mx::array y0 = to_row_layout(initial_noise);
  const int B = z_diff.shape(0);

  if (steps == 1 || steps == 2) {
    if (!has_meanflow_) {
      throw std::logic_error("FlowDiT: 1/2-step compiled solve requires MeanFlow weights");
    }
    mx::array omega_emb = guidance ? *guidance : meanflow_guidance(cfg_scale);
#ifdef FORNACE_VOICE_CPU_ONLY
    if (aggregator_ != nullptr && B >= 1 && B <= 4 && dtype_ == mx::bfloat16 &&
        mx::default_device() == mx::Device::cpu && z_diff.ndim() == 3 && z_diff.shape(1) == 1 &&
        z_diff.shape(2) == kLmHidden && z_diff.dtype() == mx::bfloat16 &&
        (latent_history.dtype() == mx::bfloat16 || latent_history.dtype() == mx::float32) &&
        y0.dtype() == mx::bfloat16 && omega_emb.dtype() == mx::bfloat16) {
      auto cache = ensure_mf_native_cache();
      if (cache) {
        return flow_meanflow_and_agg_native_cpu(cache, z_diff, latent_history, y0, omega_emb, steps);
      }
    }
#endif
    if (B == 1) {
      auto outs = (steps == 1) ? compiled_meanflow1_({z_diff, latent_history, y0, omega_emb})
                               : compiled_meanflow2_({z_diff, latent_history, y0, omega_emb});
      return {outs[0], outs[1]};
    }
    if (aggregator_ == nullptr) {
      throw std::logic_error("FlowDiT: batched MeanFlow solve needs the aggregator given to load");
    }
    const int key = steps * 256 + B;
    Graph graph;
    {
      const std::lock_guard<std::mutex> lock(batch_mu_);
      auto it = compiled_batch_.find(key);
      if (it == compiled_batch_.end()) {
        it = compiled_batch_.emplace(key, build_meanflow_graph(steps, aggregator_, B)).first;
      }
      graph = it->second;
    }
    auto outs = graph({z_diff, latent_history, y0, omega_emb});
    return {outs[0], outs[1]};
  }

  mx::array cfg = mx::astype(mx::array(cfg_scale), dtype_);
  if (B == 1) {
    auto outs = (steps == 5) ? compiled_step5_({z_diff, latent_history, y0, cfg})
                             : compiled_step10_({z_diff, latent_history, y0, cfg});
    return {outs[0], outs[1]};
  }
  if (aggregator_ == nullptr) {
    throw std::logic_error("FlowDiT: batched solve needs the aggregator given to load");
  }
  const int key = steps * 256 + B;
  Graph graph;
  {
    const std::lock_guard<std::mutex> lock(batch_mu_);
    auto it = compiled_batch_.find(key);
    if (it == compiled_batch_.end()) {
      const std::vector<float>& grid = (steps == 5) ? grid5_ : grid10_;
      const std::vector<mx::array>& t_emb = (steps == 5) ? t_emb5_unit_ : t_emb10_unit_;
      it = compiled_batch_.emplace(key, build_graph(grid, t_emb, steps, aggregator_, true, B)).first;
    }
    graph = it->second;
  }
  auto outs = graph({z_diff, latent_history, y0, cfg});
  return {outs[0], outs[1]};
}

mx::array FlowDiT::sample_latent_compiled(const mx::array& z_diff,
                                          const mx::array& latent_history,
                                          const mx::array& initial_noise,
                                          int steps,
                                          float cfg_scale) const {
  mx::array y0 = to_row_layout(initial_noise);
  if (steps == 1 || steps == 2) {
    if (!has_meanflow_) {
      throw std::logic_error("FlowDiT: 1/2-step compiled latent solve requires MeanFlow weights");
    }
    mx::array omega_emb = mx::reshape(
        embed_scalar_mlp(cfg_to_meanflow_omega(cfg_scale), omega_mlp0_w_, omega_mlp0_b_,
                         omega_mlp2_w_, omega_mlp2_b_, 1),
        {1, 1, kDitHidden});
    auto outs = (steps == 1) ? compiled_mf_latent1_({z_diff, latent_history, y0, omega_emb})
                             : compiled_mf_latent2_({z_diff, latent_history, y0, omega_emb});
    return outs[0];
  }
  mx::array cfg = mx::astype(mx::array(cfg_scale), dtype_);
  auto outs = (steps == 5) ? compiled_latent5_({z_diff, latent_history, y0, cfg})
                           : compiled_latent10_({z_diff, latent_history, y0, cfg});
  return outs[0];
}

}  // namespace fornace_voice
