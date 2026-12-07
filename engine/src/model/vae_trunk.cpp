// AudioVAE Lm trunk (fornace_voice/models/lm_trunk.py with the audio_tokenizer
// backbone: rope_theta 1e6, sliding_window 64, causal).

#include "model/vae_trunk.h"

#include <mlx/fast.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/util.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/cpu_caps.h"
#endif

namespace fornace_voice {
namespace {

constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 1000000.0f;

// Reference RMSNorm (fornace_voice ops/norm.py): float32 variance, the normalized
// value cast back to the input dtype, then scaled by the weight. A float32 input
// therefore stays float32 whatever the weight dtype.
mx::array rms_norm(const mx::array& x, const mx::array& w, mx::Dtype dtype,
                   const std::vector<int>* chunks = nullptr) {
  if (dtype == mx::float32) return mx::fast::rms_norm(x, w, kRmsEps);
  const mx::array x32 = mx::astype(x, mx::float32);
  const mx::array var =
      mx::add(mx::mean(mx::multiply(x32, x32), -1, true), mx::array(kRmsEps, mx::float32));
  mx::array inv = mx::array(0.0f);
  // MLX CPU rsqrt switches from scalar/NEON to Accelerate vvrsqrtf at >= 8 elements,
  // introducing a 1-ULP float32 difference. Slice the tiny [1, M, 1] variance vector
  // into the original chunk shapes so rsqrt matches single-tick execution bit-for-bit.
  if (chunks && chunks->size() > 1 && x.shape(1) >= 8) {
    std::vector<mx::array> parts;
    parts.reserve(chunks->size());
    int off = 0;
    for (int cn : *chunks) {
      parts.push_back(mx::rsqrt(mx::slice(var, {0, off, 0}, {1, off + cn, 1})));
      off += cn;
    }
    inv = mx::concatenate(parts, 1);
  } else {
    inv = mx::rsqrt(var);
  }
  return mx::multiply(mx::astype(mx::multiply(x32, inv), x.dtype()), w);
}

// (1, n_kv, T, D) -> (1, n_kv * rep, T, D) in repeat_kv head order.
mx::array repeat_kv(const mx::array& x) {
  const int h = x.shape(1), t = x.shape(2), d = x.shape(3);
  constexpr int rep = kLmHeads / kLmKvHeads;
  return mx::reshape(mx::broadcast_to(mx::expand_dims(x, 2), {1, h, rep, t, d}),
                     {1, h * rep, t, d});
}

// Additive mask [n, cached + n]: query i (absolute q0 + i) keeps key j (absolute
// q0 - cached + j) when 0 <= i + cached - j <= window.
mx::array sliding_mask(int n, int cached, mx::Dtype dtype) {
  const int total = cached + n;
  std::vector<float> mask(static_cast<size_t>(n) * static_cast<size_t>(total));
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < total; ++j) {
      const int off = i + cached - j;
      mask[static_cast<size_t>(i) * static_cast<size_t>(total) + j] =
          (off >= 0 && off <= kVaeWindow) ? 0.0f : neg_inf;
    }
  }
  return mx::astype(mx::array(mask.data(), mx::Shape{n, total}, mx::float32), dtype);
}

// One layer. The residual stream `x` is float32 for every compute dtype: the
// matmuls read weights and activations at the compute dtype (the bandwidth that
// motivates bf16) and each block output is added back in float32. Against the
// fp32 decode of the same latents, the bf16 decoder lands at 29.1 dB SNR this
// way and at 20.7 dB with a bf16 residual (9 latent sets, pooled).
//
// Without a cache the layer attends over its own n rows from position 0; with
// one it appends this step's keys and values to the cached window, keeps the
// last kVaeWindow of them and queues them on `pending`.
mx::array layer_forward(const VaeLayer& l, const mx::array& x, const mx::array& mask, int rope_off,
                        TrunkKV* kv, std::vector<mx::array>* pending, mx::Dtype dtype) {
  const int n = x.shape(1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kLmHeadDim));
  const mx::array h = mx::astype(rms_norm(x, l.input_ln_w, dtype), dtype);
  const mx::array qkv = mx::add(l.qkv(h, l.qkv_w), l.qkv_b);
  auto heads = [&](int offset, int width, int n_heads) {
    const mx::array part = mx::slice(qkv, {0, 0, offset}, {1, n, offset + width});
    return mx::transpose(mx::reshape(part, {1, n, n_heads, kLmHeadDim}), {0, 2, 1, 3});
  };
  const mx::array q = mx::fast::rope(heads(0, kLmHidden, kLmHeads), kLmHeadDim, false,
                                     kRopeTheta, 1.0f, rope_off);
  mx::array k = mx::fast::rope(heads(kLmHidden, kLmKvDim, kLmKvHeads), kLmHeadDim,
                               false, kRopeTheta, 1.0f, rope_off);
  mx::array v = heads(kLmHidden + kLmKvDim, kLmKvDim, kLmKvHeads);

  if (kv != nullptr) {
    mx::array k_all = mx::contiguous(mx::astype(k, mx::float32));
    mx::array v_all = mx::contiguous(mx::astype(v, mx::float32));
    if (kv->count > 0) {
      k_all = mx::concatenate({kv->k, k_all}, 2);
      v_all = mx::concatenate({kv->v, v_all}, 2);
    }
    const int total = kv->count + n;
    const int keep = std::min(kVaeWindow, total);
    const mx::Shape stop{1, kLmKvHeads, total, kLmHeadDim};
    kv->k = mx::contiguous(mx::slice(k_all, {0, 0, total - keep, 0}, stop));
    kv->v = mx::contiguous(mx::slice(v_all, {0, 0, total - keep, 0}, stop));
    kv->count = keep;
    pending->push_back(kv->k);
    pending->push_back(kv->v);
    k = mx::astype(k_all, dtype);
    v = mx::astype(v_all, dtype);
  }

  mx::array attn = mx::fast::scaled_dot_product_attention(q, repeat_kv(k), repeat_kv(v), scale,
                                                          "", mask);
  attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n, kLmHidden});
  const mx::array x1 = mx::add(x, mx::astype(l.output(attn, l.o_w), mx::float32));

  const mx::array nh = mx::astype(rms_norm(x1, l.post_ln_w, dtype), dtype);
  const mx::array gate_up = l.gate_up(nh, l.gate_up_w);
  const mx::array gate = mx::slice(gate_up, {0, 0, 0}, {1, n, kLmIntermediate});
  const mx::array up = mx::slice(gate_up, {0, 0, kLmIntermediate}, {1, n, kLmGateUpDim});
  const mx::array act = mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up);
  return mx::add(x1, mx::astype(l.down(act, l.down_w), mx::float32));
}

mx::array layer_forward_chunks(const VaeLayer& l, const mx::array& x, int rope_off,
                               const std::vector<int>& chunk_sizes,
                               const std::vector<mx::array>& chunk_masks, TrunkKV& kv,
                               std::vector<mx::array>& pending, mx::Dtype dtype) {
  const int n = x.shape(1);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kLmHeadDim));
  const mx::array h = mx::astype(rms_norm(x, l.input_ln_w, dtype, &chunk_sizes), dtype);
  const mx::array qkv = mx::add(l.qkv(h, l.qkv_w), l.qkv_b);
  auto heads = [&](int offset, int width, int n_heads) {
    const mx::array part = mx::slice(qkv, {0, 0, offset}, {1, n, offset + width});
    return mx::transpose(mx::reshape(part, {1, n, n_heads, kLmHeadDim}), {0, 2, 1, 3});
  };
  const mx::array q = mx::fast::rope(heads(0, kLmHidden, kLmHeads), kLmHeadDim, false,
                                     kRopeTheta, 1.0f, rope_off);
  const mx::array k_new = mx::fast::rope(heads(kLmHidden, kLmKvDim, kLmKvHeads),
                                         kLmHeadDim, false, kRopeTheta, 1.0f, rope_off);
  const mx::array v_new = heads(kLmHidden + kLmKvDim, kLmKvDim, kLmKvHeads);

  const int c0 = kv.count;
  const mx::array k_seq = c0 > 0 ? mx::concatenate({mx::astype(kv.k, dtype), k_new}, 2) : k_new;
  const mx::array v_seq = c0 > 0 ? mx::concatenate({mx::astype(kv.v, dtype), v_new}, 2) : v_new;
  const mx::array k_rep = repeat_kv(k_seq);
  const mx::array v_rep = repeat_kv(v_seq);

  std::vector<mx::array> attn_parts;
  attn_parts.reserve(chunk_sizes.size());
  int off = 0;
  for (size_t ci = 0; ci < chunk_sizes.size(); ++ci) {
    const int cn = chunk_sizes[ci];
    const int cur_total = c0 + off;
    const int cur_cached = std::min(kVaeWindow, cur_total);
    const int k_start = cur_total - cur_cached;
    const int k_end = cur_total + cn;
    const mx::array qc = mx::slice(q, {0, 0, off, 0}, {1, kLmHeads, off + cn, kLmHeadDim});
    const mx::array kc =
        mx::slice(k_rep, {0, 0, k_start, 0}, {1, kLmHeads, k_end, kLmHeadDim});
    const mx::array vc =
        mx::slice(v_rep, {0, 0, k_start, 0}, {1, kLmHeads, k_end, kLmHeadDim});
    attn_parts.push_back(
        mx::fast::scaled_dot_product_attention(qc, kc, vc, scale, "", chunk_masks[ci]));
    off += cn;
  }

  const int total = c0 + n;
  const int keep = std::min(kVaeWindow, total);
  const mx::Shape stop{1, kLmKvHeads, total, kLmHeadDim};
  kv.k = mx::contiguous(mx::astype(mx::slice(k_seq, {0, 0, total - keep, 0}, stop), mx::float32));
  kv.v = mx::contiguous(mx::astype(mx::slice(v_seq, {0, 0, total - keep, 0}, stop), mx::float32));
  kv.count = keep;
  pending.push_back(kv.k);
  pending.push_back(kv.v);

  mx::array attn = attn_parts.size() == 1 ? attn_parts[0] : mx::concatenate(attn_parts, 2);
  attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, n, kLmHidden});
  const mx::array x1 = mx::add(x, mx::astype(l.output(attn, l.o_w), mx::float32));

  const mx::array nh = mx::astype(rms_norm(x1, l.post_ln_w, dtype, &chunk_sizes), dtype);
#ifdef FORNACE_VOICE_CPU_ONLY
  if(l.temporal_ffn && n>=2 && n<=20)return mx::add(x1,mx::astype(vae_ffn_cpu(l.temporal_ffn,nh),mx::float32));
#endif
  const mx::array gate_up = l.gate_up(nh, l.gate_up_w);
  const mx::array gate = mx::slice(gate_up, {0, 0, 0}, {1, n, kLmIntermediate});
  const mx::array up = mx::slice(gate_up, {0, 0, kLmIntermediate}, {1, n, kLmGateUpDim});
  const mx::array act = mx::multiply(mx::multiply(gate, mx::sigmoid(gate)), up);
  return mx::add(x1, mx::astype(l.down(act, l.down_w), mx::float32));
}

}  // namespace

mx::array vae_matrix(const WeightMap& w, const std::string& name, const mx::Shape& out_in,
                     mx::Dtype dtype) {
  return mx::transpose(vae_vector(w, name, out_in, dtype));
}

mx::array vae_vector(const WeightMap& w, const std::string& name, const mx::Shape& want,
                     mx::Dtype dtype) {
  const auto it = w.find(name);
  if (it == w.end()) throw std::runtime_error("AudioVAE: missing tensor " + name);
  require_shape(it->second, want, "AudioVAE: " + name);
  return owned_weight_as(it->second, dtype);
}

VaeTrunk load_vae_trunk(const WeightMap& w, const std::string& prefix, int n_layers,
                        mx::Dtype dtype, std::vector<mx::array>* pending) {
  // Linear layers stacked along the output axis: `<p><name>.weight` [out, 896]
  // or `<p><name>.bias` [out] for each (name, out).
  using Parts = std::vector<std::pair<std::string, int>>;
  auto stacked = [&](const std::string& p, const Parts& parts, bool bias) {
    std::vector<mx::array> rows;
    for (const auto& [name, out] : parts) {
      rows.push_back(bias ? vae_vector(w, p + name + ".bias", {out}, dtype)
                          : vae_vector(w, p + name + ".weight", {out, kLmHidden}, dtype));
    }
    return mx::concatenate(std::move(rows), 0);
  };
  const Parts qkv = {{"self_attn.q_proj", kLmHidden},
                     {"self_attn.k_proj", kLmKvDim},
                     {"self_attn.v_proj", kLmKvDim}};
  const Parts gate_up = {{"mlp.gate_proj", kLmIntermediate}, {"mlp.up_proj", kLmIntermediate}};
  VaeTrunk t;
  t.layers.resize(static_cast<size_t>(n_layers));
  std::vector<mx::array> all;
  for (int i = 0; i < n_layers; ++i) {
    VaeLayer& l = t.layers[static_cast<size_t>(i)];
    const std::string p = prefix + "layers." + std::to_string(i) + ".";
    l.input_ln_w = vae_vector(w, p + "input_layernorm.weight", {kLmHidden}, dtype);
    l.post_ln_w = vae_vector(w, p + "post_attention_layernorm.weight", {kLmHidden}, dtype);
    l.qkv_w = mx::transpose(stacked(p, qkv, false));
    l.qkv_b = stacked(p, qkv, true);
    l.o_w = vae_matrix(w, p + "self_attn.o_proj.weight", {kLmHidden, kLmHidden}, dtype);
    l.gate_up_w = mx::transpose(stacked(p, gate_up, false));
    l.down_w = vae_matrix(w, p + "mlp.down_proj.weight", {kLmHidden, kLmIntermediate}, dtype);
    all.insert(all.end(), {l.input_ln_w, l.post_ln_w, l.qkv_w, l.qkv_b, l.o_w, l.gate_up_w, l.down_w});
#ifdef FORNACE_VOICE_CPU_ONLY
    if (cpu_caps::has_sme()) l.temporal_ffn=prepare_vae_ffn_cpu(l.gate_up_w,l.down_w);
#endif
  }
  t.norm_w = vae_vector(w, prefix + "norm.weight", {kLmHidden}, dtype);
  all.push_back(t.norm_w);
  materialize(all, pending);
  return t;
}

const mx::array& TrunkStepMask::get(int n, int cached, mx::Dtype dtype) {
  if (n <= 0 || cached < 0) throw std::runtime_error("TrunkStepMask: bad advance geometry");
  for (const Entry& e : slots_) {
    if (e.n == n && e.cached == cached && e.dtype == dtype) return e.mask;
  }
  Entry& e = slots_[next_];
  next_ = (next_ + 1) % kSlots;
  e.n = n;
  e.cached = cached;
  e.dtype = dtype;
  e.mask = sliding_mask(n, cached, dtype);
  // Evaluated once, so the mask never joins a step's lazy graph.
  mx::eval(e.mask);
  return e.mask;
}

void TrunkStepMask::clear() {
  for (Entry& e : slots_) e = Entry{};
  next_ = 0;
}

mx::array vae_trunk_full(const VaeTrunk& trunk, const mx::array& input, mx::Dtype dtype) {
  const mx::array mask = sliding_mask(input.shape(1), 0, dtype);
  mx::array x = mx::astype(input, mx::float32);
  for (const VaeLayer& l : trunk.layers) x = layer_forward(l, x, mask, 0, nullptr, nullptr, dtype);
  return mx::astype(rms_norm(x, trunk.norm_w, dtype), mx::float32);
}

mx::array vae_trunk_step(const VaeTrunk& trunk, const mx::array& input,
                         std::vector<TrunkKV>& cache, TrunkStepMask& masks,
                         std::vector<mx::array>& pending, int64_t abs_start, mx::Dtype dtype) {
  if (cache.size() != trunk.layers.size()) {
    throw std::runtime_error("AudioVAE: KV cache size does not match the trunk");
  }
  // Every layer advances by the same rows over the same cached count, so one
  // mask serves the whole trunk.
  const mx::array& mask = masks.get(input.shape(1), cache.front().count, dtype);
  mx::array x = mx::astype(input, mx::float32);
  for (size_t i = 0; i < trunk.layers.size(); ++i) {
    x = layer_forward(trunk.layers[i], x, mask, static_cast<int>(abs_start), &cache[i], &pending,
                      dtype);
  }
  return mx::astype(rms_norm(x, trunk.norm_w, dtype), mx::float32);
}

mx::array vae_trunk_step_chunks(const VaeTrunk& trunk, const mx::array& input,
                                const std::vector<int>& chunk_sizes,
                                std::vector<TrunkKV>& cache, TrunkStepMask& masks,
                                std::vector<mx::array>& pending, int64_t abs_start,
                                mx::Dtype dtype) {
  if (chunk_sizes.size() <= 1) {
    return vae_trunk_step(trunk, input, cache, masks, pending, abs_start, dtype);
  }
  if (cache.size() != trunk.layers.size()) {
    throw std::runtime_error("AudioVAE: KV cache size does not match the trunk");
  }
  int sum = 0;
  for (int cn : chunk_sizes) sum += cn;
  if (sum != input.shape(1)) {
    throw std::runtime_error("AudioVAE: chunk_sizes sum does not match input rows");
  }
  // Store mx::array handles by value (never raw pointers into TrunkStepMask's fixed ring
  // buffer, which would alias/overwrite when chunk_sizes.size() > TrunkStepMask::kSlots!).
  std::vector<mx::array> chunk_masks;
  chunk_masks.reserve(chunk_sizes.size());
  const int c0 = cache.front().count;
  int off = 0;
  for (int cn : chunk_sizes) {
    const int cur_cached = std::min(kVaeWindow, c0 + off);
    chunk_masks.push_back(masks.get(cn, cur_cached, dtype));
    off += cn;
  }
  mx::array x = mx::astype(input, mx::float32);
  for (size_t i = 0; i < trunk.layers.size(); ++i) {
    x = layer_forward_chunks(trunk.layers[i], x, static_cast<int>(abs_start), chunk_sizes,
                             chunk_masks, cache[i], pending, dtype);
  }
  return mx::astype(rms_norm(x, trunk.norm_w, dtype, &chunk_sizes), mx::float32);
}

}  // namespace fornace_voice
