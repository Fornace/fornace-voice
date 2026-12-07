// The float32 op graph follows fornace_voice.models.lm /
// prepare_input_embed primitive for primitive. That matters: the
// 24-layer trunk is chaotic, so a single float32 ulp of deviation in an
// intermediate grows past 1e-2 at z_diff (engine/tests/test_llm.cpp checks every
// tensor against the reference oracle bitwise). Cost of each fused shortcut on
// z_diff0:
//   fused QKV GEMM (1152-wide)          1 ulp on K/V -> 1.2e-2
//   fused RMSNorm kernel                1.1e-2
//   mx.fast::rope (fast-math sin/cos)   2.1e-2
//   plain x*sigmoid instead of mlx.nn's compiled silu -> 1.1e-2
// so on float32 Q/K/V and both RMSNorms stay on the reference's own primitives,
// RoPE uses the float32 cos/sin tables built here, and silu is mx::compile'd
// like nn.silu. Fusing gate+up is bitwise free and is kept. bf16/fp16 take the
// fused kernels.

#include "model/lm_trunk.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/cpu_caps.h"
#endif

#include <mlx/fast.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/util.h"

namespace fornace_voice {
namespace {

constexpr int kHalfDim = kLmHeadDim / 2;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 1000000.0f;
constexpr int kMissingId = -1;
// Added-token ids the speaker and audio slots are anchored on.
constexpr int32_t kVisionStartId = 151652;  // <|vision_start|>
constexpr int32_t kAudioOpenId = 151706;    // <audio>

mx::array weight_raw(const WeightMap& w, const std::string& key) {
  auto it = w.find(key);
  if (it == w.end()) {
    throw std::runtime_error("LmBackbone: missing weight '" + key + "'");
  }
  return it->second;
}

mx::array weight_as(const WeightMap& w, const std::string& key, mx::Dtype dt) {
  return owned_weight_as(weight_raw(w, key), dt);
}

void check(const mx::array& a, const mx::Shape& want, const std::string& key) {
  require_shape(a, want, "LmBackbone: " + key);
}

int first_index(const std::vector<int32_t>& ids, int32_t token) {
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == token) return static_cast<int>(i);
  }
  return kMissingId;
}

// Added tokens live in the tokenizer's added-token set, so they resolve through
// encode() as a single id rather than through the base vocabulary lookup.
int32_t added_token_id(const BpeTokenizer& tok, const char* text) {
  std::vector<int32_t> v = tok.encode(text);
  if (v.size() != 1) {
    throw std::runtime_error(std::string("LmBackbone: '") + text +
                             "' is not a single added token");
  }
  return v[0];
}

// RMSNorm exactly as fornace_voice.ops.norm.RMSNorm: float32 variance, then the
// normalized value cast back to the compute dtype and scaled by the weight (not
// a fused fast::rms_norm kernel).
mx::array rms_norm_ref(const mx::array& x, const mx::array& weight, mx::Dtype dt) {
  mx::array xf = mx::astype(x, mx::float32);
  mx::array variance = mx::mean(mx::multiply(xf, xf), std::vector<int>{-1}, true);
  mx::array inv = mx::rsqrt(mx::add(variance, mx::array(kRmsEps)));
  return mx::multiply(weight, mx::astype(mx::multiply(xf, inv), dt));
}

// mlx.nn.silu is an mx.compile'd x * sigmoid(x); its fused kernel rounds the
// last bit differently from the two separate ops, and the trunk amplifies that
// past the oracle tolerance, so compile the same graph here.
mx::array silu(const mx::array& x) {
  static const auto fn = mx::compile(
      [](const std::vector<mx::array>& in) {
        return std::vector<mx::array>{mx::multiply(in[0], mx::sigmoid(in[0]))};
      },
      /*shapeless=*/true);
  return fn({x})[0];
}

// Rotary tables for [offset, offset + T): cos/sin of concatenated float32 freqs.
std::pair<mx::array, mx::array> rope_tables(const mx::array& inv_freq, int offset, int T) {
  mx::array pos = mx::astype(mx::arange(offset, offset + T), mx::float32);
  mx::array freqs = mx::multiply(mx::expand_dims(pos, 1), mx::expand_dims(inv_freq, 0));
  mx::array emb = mx::concatenate({freqs, freqs}, 1);  // [T, 64]
  return {mx::reshape(mx::cos(emb), {1, 1, T, kLmHeadDim}),
          mx::reshape(mx::sin(emb), {1, 1, T, kLmHeadDim})};
}

// q * cos + rotate_half(q) * sin (HF rotate-half convention).
mx::array rope_apply(const mx::array& t, const mx::array& cos, const mx::array& sin) {
  const mx::Shape& s = t.shape();
  const int D = s[3];
  mx::array lo = mx::slice(t, {0, 0, 0, 0}, {s[0], s[1], s[2], D / 2});
  mx::array hi = mx::slice(t, {0, 0, 0, D / 2}, {s[0], s[1], s[2], D});
  mx::array rotated = mx::concatenate({mx::negative(hi), lo}, 3);
  return mx::add(mx::multiply(t, cos), mx::multiply(rotated, sin));
}

// Additive causal mask for T queries against (offset + T) cached keys.
mx::array causal_mask(int T, int offset, mx::Dtype dt) {
  mx::array q = mx::reshape(mx::arange(offset, offset + T), {T, 1});
  mx::array k = mx::reshape(mx::arange(0, offset + T), {1, offset + T});
  mx::array keep = mx::less_equal(k, q);
  return mx::where(keep, mx::array(0.0f, dt), mx::array(-std::numeric_limits<float>::infinity(), dt));
}

}  // namespace

void KVCache::reset() {
  keys.clear();
  values.clear();
  offset = 0;
}

mx::array kv_cache_append(mx::array& store, const mx::array& v, int offset, int step) {
  const mx::Shape& vs = v.shape();
  const int T = vs[2];
  int cap = store.ndim() == 4 ? store.shape()[2] : 0;
  if (cap < offset + T) {
    cap = ((offset + T + step - 1) / step) * step;
    mx::Shape grow = vs;
    grow[2] = cap;
    mx::array next = mx::zeros(grow, v.dtype());
    if (store.ndim() == 4 && offset > 0) {
      next = mx::slice_update(next, mx::slice(store, {0, 0, 0, 0}, {vs[0], vs[1], offset, vs[3]}),
                              {0, 0, 0, 0}, {vs[0], vs[1], offset, vs[3]});
    }
    store = next;
  }
  store = mx::slice_update(store, v, {0, 0, offset, 0}, {vs[0], vs[1], offset + T, vs[3]});
  return mx::slice(store, {0, 0, 0, 0}, {vs[0], vs[1], offset + T, vs[3]});
}

void SpeakerHead::load(const WeightMap& weights, mx::Dtype dtype,
                      std::vector<mx::array>* pending) {
  dtype_ = dtype;
  w_ = mx::transpose(weight_as(weights, "spk_head.weight", dtype_));
  b_ = weight_as(weights, "spk_head.bias", dtype_);
  require_shape(w_, {kSpeakerDim, kLmHidden}, "spk_head.weight.T");
  require_shape(b_, {kLmHidden}, "spk_head.bias");
  std::vector<mx::array> all{w_, b_};
  materialize(all, pending);
}

void SpeakerHead::load(const std::string& model_dir, mx::Dtype dtype) {
  load(load_model_weights(model_dir), dtype);
}

mx::array SpeakerHead::project(const mx::array& spk_emb) const {
  mx::array x = mx::astype(spk_emb, dtype_);
  if (x.ndim() == 1) x = mx::reshape(x, {1, kSpeakerDim});
  require_shape(x, {1, kSpeakerDim}, "speaker embedding");
  return mx::addmm(b_, x, w_);  // [1, 896]
}

void LmBackbone::load(const std::string& model_dir, mx::Dtype compute_dtype) {
  load(load_model_weights(model_dir), model_dir, compute_dtype);
}

void LmBackbone::load(const WeightMap& w, const std::string& model_dir,
                         mx::Dtype compute_dtype, std::vector<mx::array>* pending) {
  dtype_ = compute_dtype;
  tok_.load(model_dir + "/tokenizer.json");
  auto transposed = [&](const std::string& key) { return mx::transpose(weight_as(w, key, dtype_)); };
  const bool fused = dtype_ != mx::float32;

  embed_tokens_ = weight_as(w, "model.model.embed_tokens.weight", dtype_);
  norm_w_ = weight_as(w, "model.model.norm.weight", dtype_);
  stop_w_ = mx::transpose(weight_as(w, "stop_head.weight", dtype_));
  stop_b_ = weight_as(w, "stop_head.bias", dtype_);
  spk_.load(w, dtype_, pending);

  check(embed_tokens_, {kLmVocab, kLmHidden}, "embed_tokens");
  check(norm_w_, {kLmHidden}, "norm");
  check(stop_w_, {kLmHidden, 2}, "stop_head.weight.T");
  check(stop_b_, {2}, "stop_head.bias");

  // RoPE inverse frequencies, same float32 primitive sequence as the reference.
  mx::array k_over_half = mx::divide(mx::astype(mx::arange(0, kHalfDim), mx::float32),
                                     mx::array(static_cast<float>(kHalfDim)));
  inv_freq_ = mx::divide(mx::array(1.0f), mx::power(mx::array(kRopeTheta), k_over_half));

  std::vector<mx::array> all = {embed_tokens_, norm_w_, inv_freq_, stop_w_, stop_b_};

  layers_.clear();
  layers_.resize(kLmLayers);
#ifdef FORNACE_VOICE_CPU_ONLY
  native_step_cache_ = (dtype_ == mx::bfloat16) ? make_lm_native_step_cache() : nullptr;
#endif
  for (int i = 0; i < kLmLayers; ++i) {
    const std::string p = "model.model.layers." + std::to_string(i) + ".";
    Layer& L = layers_[i];
    L.input_ln_w = weight_as(w, p + "input_layernorm.weight", dtype_);
    L.post_ln_w = weight_as(w, p + "post_attention_layernorm.weight", dtype_);
    mx::array q_w = transposed(p + "self_attn.q_proj.weight");
    mx::array q_b = weight_as(w, p + "self_attn.q_proj.bias", dtype_);
    mx::array k_w = transposed(p + "self_attn.k_proj.weight");
    mx::array k_b = weight_as(w, p + "self_attn.k_proj.bias", dtype_);
    mx::array v_w = transposed(p + "self_attn.v_proj.weight");
    mx::array v_b = weight_as(w, p + "self_attn.v_proj.bias", dtype_);
    check(q_w, {kLmHidden, kLmHidden}, p + "q_w");
    check(q_b, {kLmHidden}, p + "q_b");
    check(k_w, {kLmHidden, kLmKvDim}, p + "k_w");
    check(k_b, {kLmKvDim}, p + "k_b");
    check(v_w, {kLmHidden, kLmKvDim}, p + "v_w");
    check(v_b, {kLmKvDim}, p + "v_b");
    if (fused) {
      std::vector<mx::array> qkv_rows = {weight_as(w, p + "self_attn.q_proj.weight", dtype_),
                                         weight_as(w, p + "self_attn.k_proj.weight", dtype_),
                                         weight_as(w, p + "self_attn.v_proj.weight", dtype_)};
      L.qkv_w = mx::transpose(mx::concatenate(std::move(qkv_rows), 0));  // [896, 1152], transB
      L.qkv_b = mx::concatenate({q_b, k_b, v_b}, 0);                     // [1152]
      all.insert(all.end(), {L.qkv_w, L.qkv_b});
    } else {
      L.q_w = q_w;
      L.q_b = q_b;
      L.k_w = k_w;
      L.k_b = k_b;
      L.v_w = v_w;
      L.v_b = v_b;
      all.insert(all.end(), {L.q_w, L.q_b, L.k_w, L.k_b, L.v_w, L.v_b});
    }
    L.o_w = transposed(p + "self_attn.o_proj.weight");
    std::vector<mx::array> gate_up = {weight_as(w, p + "mlp.gate_proj.weight", dtype_),
                                      weight_as(w, p + "mlp.up_proj.weight", dtype_)};
    L.gate_up_w = mx::transpose(mx::concatenate(std::move(gate_up), 0));       // [896, 9728]
    L.down_w = mx::transpose(weight_as(w, p + "mlp.down_proj.weight", dtype_));  // [4864, 896]

#ifdef FORNACE_VOICE_CPU_ONLY
    const bool q8_on = []() {
      const char* env = std::getenv("FORNACE_VOICE_CPU_Q8");
      return (!env || !*env) ? true : (std::atoi(env) != 0);
    }();
    if (!q8_on && cpu_caps::has_sme()) L.packed_prompt_ffn = prepare_vae_ffn_cpu(L.gate_up_w, L.down_w);
#endif
    check(L.input_ln_w, {kLmHidden}, p + "input_layernorm");
    check(L.post_ln_w, {kLmHidden}, p + "post_attention_layernorm");
    check(L.o_w, {kLmHidden, kLmHidden}, p + "o_w");
    check(L.gate_up_w, {kLmHidden, kLmGateUpDim}, p + "gate_up_w");
    check(L.down_w, {kLmIntermediate, kLmHidden}, p + "down_w");
    all.insert(all.end(), {L.input_ln_w, L.post_ln_w, L.o_w, L.gate_up_w, L.down_w});
  }

  materialize(all, pending);
}

PromptInput LmBackbone::prepare_input_embed(
    const std::string& prompt,
    const std::string& text,
    const std::string& instruction,
    const mx::array* spk_proj,
    bool use_zero_spk_emb,
    const mx::array* prompt_latent,
    const mx::array* prompt_hidden,
    const std::string& prompt_text) const {
  const int32_t vision_start = added_token_id(tok_, "<|vision_start|>");
  const int32_t audio_open = added_token_id(tok_, "<audio>");
  const int32_t patch_id = added_token_id(tok_, "<audioPatch>");
  if (vision_start != kVisionStartId || audio_open != kAudioOpenId) {
    throw std::runtime_error("LmBackbone: tokenizer contract changed (speaker/audio anchors)");
  }

  const bool with_spk = spk_proj != nullptr || use_zero_spk_emb;
  const bool with_audio = prompt_latent != nullptr && !prompt_text.empty();
  if (with_audio && prompt_hidden == nullptr) {
    throw std::runtime_error("LmBackbone: prompt_latent requires prompt_hidden embeddings");
  }

  std::vector<int32_t> ids;
  auto add = [&](const std::string& s) {
    std::vector<int32_t> v = tok_.encode(s);
    ids.insert(ids.end(), v.begin(), v.end());
  };

  add("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
  add("<|im_start|>user\n");
  add(prompt);
  const size_t shared_text_rows = ids.size();
  if (with_spk) {
    add("  speaker_1:");
    add("<|vision_start|>");
    add("<|vision_pad|>");
    add("<|vision_end|>\n");
  }
  // BGM descriptions already carry the structured fields; the text block is then omitted.
  const bool bgm_block = text.find("Genre: ") != std::string::npos &&
                         text.find("Mood: ") != std::string::npos &&
                         text.find("Instrument: ") != std::string::npos &&
                         text.find("Theme: ") != std::string::npos &&
                         text.find("Duration: ") != std::string::npos;
  if (!bgm_block) add(" Text input:\n");
  if (with_audio) add(prompt_text);
  const size_t voice_prefix_rows = ids.size();
  add(text);
  add("<|im_end|>\n");
  add("<|im_start|>assistant\n");
  if (!instruction.empty()) {
    add(instruction);
    add("<|im_end|>");
  }
  add("<audio>");
  int n_patches = 0;
  if (with_audio) {
    n_patches = prompt_hidden->shape()[1];
    ids.insert(ids.end(), static_cast<size_t>(n_patches), patch_id);
  }

  PromptInput out;
  out.input_ids = ids;
  out.shared_text_rows = shared_text_rows;
  out.voice_prefix_rows = voice_prefix_rows;
  mx::array ids_arr(ids.begin(), mx::Shape{1, static_cast<int>(ids.size())}, mx::int32);
  mx::array embeds = mx::take(embed_tokens_, ids_arr, 0);  // [1, T, 896]

  if (with_spk) {
    const int start = first_index(ids, vision_start);
    if (start < 0) throw std::runtime_error("LmBackbone: no <|vision_start|> token in prompt");
    const int pos = start + 1;
    out.spk_pos = pos;
    mx::array row = use_zero_spk_emb ? mx::zeros({1, 1, kLmHidden}, dtype_)
                                     : mx::reshape(mx::astype(*spk_proj, dtype_), {1, 1, kLmHidden});
    embeds = mx::slice_update(embeds, row, {0, pos, 0}, {1, pos + 1, kLmHidden});
  }

  if (with_audio) {
    const int anchor = first_index(ids, audio_open);
    if (anchor < 0) throw std::runtime_error("LmBackbone: no <audio> token in prompt");
    mx::array patch = mx::astype(*prompt_hidden, dtype_);
    check(patch, {1, n_patches, kLmHidden}, "prompt_hidden");
    embeds = mx::slice_update(embeds, patch, {0, anchor + 1, 0},
                              {1, anchor + 1 + n_patches, kLmHidden});
  }
  out.inputs_embeds = embeds;

  out.initial_history = mx::zeros({1, 1, kLatentDim}, dtype_);
  if (with_audio) {
    mx::array latent = mx::astype(*prompt_latent, dtype_);
    const int n = latent.shape()[1];
    check(latent, {1, n, kLatentDim}, "prompt_latent");
    out.initial_history = mx::slice(latent, {0, n - 1, 0}, {1, n, kLatentDim});
  }

  mx::eval(out.inputs_embeds, out.initial_history);
  return out;
}

#ifdef FORNACE_VOICE_CPU_ONLY
KVCache LmBackbone::prepare_voice_prefix(const PromptInput& input, bool& hit) {
  const int vn = static_cast<int>(input.voice_prefix_rows);
  const int t = input.inputs_embeds.shape(1);
  if (dtype_ != mx::bfloat16 || mx::default_device() != mx::Device::cpu || vn <= 0 || vn >= t) {
    throw std::invalid_argument("Invalid CPU voice prefix");
  }
  const std::vector<int32_t> vids(input.input_ids.begin(), input.input_ids.begin() + vn);
  std::vector<uint16_t> spk_row;
  if (input.spk_pos >= 0 && input.spk_pos < vn) {
    mx::array emb = input.inputs_embeds;
    mx::eval(emb);
    spk_row.resize(kLmHidden);
    const auto* base = reinterpret_cast<const uint16_t*>(emb.data<mx::bfloat16_t>());
    const int64_t st = input.inputs_embeds.strides(1);
    const int64_t sd = input.inputs_embeds.strides(2);
    const uint16_t* row = base + static_cast<int64_t>(input.spk_pos) * st;
    if (sd == 1) {
      std::memcpy(spk_row.data(), row, kLmHidden * sizeof(uint16_t));
    } else {
      for (int d = 0; d < kLmHidden; ++d) spk_row[d] = row[static_cast<int64_t>(d) * sd];
    }
  }
  hit = false;
  KVCache prefix;
  {
    std::lock_guard lock(shared_mutex_);
    for (auto it = voice_prefix_cache_.begin(); it != voice_prefix_cache_.end(); ++it) {
      if (it->ids == vids && it->spk_row == spk_row) {
        prefix = it->kv;
        hit = true;
        break;
      }
    }
  }
  if (!hit) {
    auto rows = mx::contiguous(mx::slice(input.inputs_embeds, {0, 0, 0}, {1, vn, kLmHidden}));
    mx::eval(rows);
    prefix.alloc_step = vn;
    auto z = forward_step(rows, prefix);
    mx::eval(z);
    mx::eval(prefix.keys);
    mx::eval(prefix.values);
    std::lock_guard lock(shared_mutex_);
    bool exists = false;
    for (const auto& e : voice_prefix_cache_) {
      if (e.ids == vids && e.spk_row == spk_row) { exists = true; break; }
    }
    if (!exists) {
      if (voice_prefix_cache_.size() >= 16) voice_prefix_cache_.erase(voice_prefix_cache_.begin());
      voice_prefix_cache_.push_back({vids, spk_row, prefix});
    }
  }
  return prefix;
}
#endif

mx::array LmBackbone::prefill_shared_prompt(const PromptInput& input, KVCache& cache) {
  const int t = input.inputs_embeds.shape(1);
  const int vn = static_cast<int>(input.voice_prefix_rows);
  const int sn = static_cast<int>(input.shared_text_rows);
  if (mx::default_device() != mx::Device::cpu || sn <= 0 || sn >= t)
    return forward_step(input.inputs_embeds, cache);

  auto slice_kv_prefix = [](const KVCache& src, int n) {
    KVCache p;
    p.offset = n;
    for (auto* v : {&src.keys, &src.values}) {
      auto& dst = (v == &src.keys) ? p.keys : p.values;
      dst.reserve(v->size());
      for (const auto& layer : *v) {
        auto s = layer.shape();
        s[2] = n;
        dst.push_back(mx::contiguous(mx::slice(layer, {0, 0, 0, 0}, s)));
      }
    }
    mx::eval(p.keys);
    mx::eval(p.values);
    return p;
  };

  // Exact causal voice-prefix cache (system + prompt + speaker emb + prompt_text, strictly before clause text).
  if (vn > sn && vn < t && input.inputs_embeds.dtype() == mx::bfloat16) {
    const std::vector<int32_t> vids(input.input_ids.begin(), input.input_ids.begin() + vn);
    std::vector<uint16_t> spk_row;
    if (input.spk_pos >= 0 && input.spk_pos < vn) {
      mx::array emb = input.inputs_embeds;
      mx::eval(emb);
      spk_row.resize(kLmHidden);
      const auto* base = reinterpret_cast<const uint16_t*>(emb.data<mx::bfloat16_t>());
      const int64_t st = input.inputs_embeds.strides(1);
      const int64_t sd = input.inputs_embeds.strides(2);
      const uint16_t* row = base + static_cast<int64_t>(input.spk_pos) * st;
      if (sd == 1) {
        std::memcpy(spk_row.data(), row, kLmHidden * sizeof(uint16_t));
      } else {
        for (int d = 0; d < kLmHidden; ++d) spk_row[d] = row[static_cast<int64_t>(d) * sd];
      }
    }
    {
      std::lock_guard lock(shared_mutex_);
      for (auto it = voice_prefix_cache_.begin(); it != voice_prefix_cache_.end(); ++it) {
        if (it->ids == vids && it->spk_row == spk_row) {
          cache = it->kv;
          break;
        }
      }
    }
    if (cache.offset == vn) {
      auto suffix = mx::slice(input.inputs_embeds, {0, vn, 0}, {1, t, kLmHidden});
      return forward_step(suffix, cache);
    }
    const std::vector<int32_t> sids(input.input_ids.begin(), input.input_ids.begin() + sn);
    {
      std::lock_guard lock(shared_mutex_);
      if (shared_ids_ == sids) cache = shared_kv_;
    }
    mx::array result = (cache.offset == sn)
                           ? forward_step(mx::slice(input.inputs_embeds, {0, sn, 0}, {1, t, kLmHidden}),
                                          cache)
                           : forward_step(input.inputs_embeds, cache);
    KVCache vp = slice_kv_prefix(cache, vn);
    KVCache sp_kv;
    bool save_shared = false;
    {
      std::lock_guard lock(shared_mutex_);
      save_shared = (shared_ids_ != sids);
    }
    if (save_shared) sp_kv = slice_kv_prefix(cache, sn);
    {
      std::lock_guard lock(shared_mutex_);
      if (save_shared && shared_ids_ != sids) {
        shared_ids_ = sids;
        shared_kv_ = std::move(sp_kv);
      }
      bool exists = false;
      for (const auto& e : voice_prefix_cache_) {
        if (e.ids == vids && e.spk_row == spk_row) { exists = true; break; }
      }
      if (!exists) {
        if (voice_prefix_cache_.size() >= 16) voice_prefix_cache_.erase(voice_prefix_cache_.begin());
        voice_prefix_cache_.push_back({vids, spk_row, std::move(vp)});
      }
    }
    return result;
  }

  const std::vector<int32_t> ids(input.input_ids.begin(), input.input_ids.begin() + sn);
  {
    std::lock_guard lock(shared_mutex_);
    if (shared_ids_ == ids) cache = shared_kv_;
  }
  if (cache.offset == sn) {
    auto suffix = mx::slice(input.inputs_embeds, {0, sn, 0}, {1, t, kLmHidden});
    return forward_step(suffix, cache);
  }
  auto result = forward_step(input.inputs_embeds, cache);
  KVCache prefix = slice_kv_prefix(cache, sn);
  std::lock_guard lock(shared_mutex_);
  shared_ids_ = ids;
  shared_kv_ = std::move(prefix);
  return result;
}


mx::array LmBackbone::forward_step_batch(const mx::array& inputs_embeds,
                                            std::vector<KVCache*>& caches) const {
  const int B = static_cast<int>(caches.size());
  if (B == 1) return forward_step(inputs_embeds, *caches[0]);
#ifdef FORNACE_VOICE_CPU_ONLY
  mx::array x = mx::astype(inputs_embeds, dtype_);
  if (dtype_ == mx::bfloat16 && B >= 2 && B <= 4 && mx::default_device() == mx::Device::cpu) {
    std::vector<LmNativeLayerInput> native_layers;
    native_layers.reserve(kLmLayers);
    for (int i = 0; i < kLmLayers; ++i) {
      const Layer& L = layers_[i];
      native_layers.push_back(
          {L.input_ln_w, L.qkv_w, L.qkv_b, L.o_w, L.post_ln_w, L.gate_up_w, L.down_w});
    }
    mx::array native_out = mx::array(0.0f);
    if (lm_native_step_batch_cpu(native_step_cache_, native_layers, norm_w_, x, caches,
                                    native_out)) {
      return native_out;
    }
  }
#endif
  std::vector<mx::array> outs;
  outs.reserve(B);
  for (int bi = 0; bi < B; ++bi) {
    auto xi = mx::slice(inputs_embeds, {bi, 0, 0}, {bi + 1, 1, kLmHidden});
    outs.push_back(forward_step(xi, *caches[bi]));
  }
  return mx::concatenate(outs, 0);
}

mx::array LmBackbone::prefill_shared_prompt_batch(const std::vector<PromptInput>& inputs,
                                                     std::vector<KVCache*>& caches) {
  const int B = static_cast<int>(inputs.size());
  if (B == 1) return prefill_shared_prompt(inputs[0], *caches[0]);
#ifdef FORNACE_VOICE_CPU_ONLY
  if (mx::default_device() == mx::Device::cpu && dtype_ == mx::bfloat16 && B >= 2 && B <= 4) {
    auto slice_kv_prefix = [](const KVCache& src, int n) {
      KVCache p;
      p.offset = n;
      for (auto* v : {&src.keys, &src.values}) {
        auto& dst = (v == &src.keys) ? p.keys : p.values;
        dst.reserve(v->size());
        for (const auto& layer : *v) {
          auto s = layer.shape();
          s[2] = n;
          dst.push_back(mx::contiguous(mx::slice(layer, {0, 0, 0, 0}, s)));
        }
      }
      mx::eval(p.keys);
      mx::eval(p.values);
      return p;
    };

    std::vector<mx::array> suffixes;
    suffixes.reserve(B);
    bool all_native_ok = true;
    bool need_save_voice0 = false;
    bool need_save_shared0 = false;
    std::vector<int32_t> vids0, sids0;
    std::vector<uint16_t> spk_row0;
    int vn0 = 0, sn0 = 0;

    for (int bi = 0; bi < B; ++bi) {
      const auto& inp = inputs[bi];
      const int t = inp.inputs_embeds.shape(1);
      const int vn = static_cast<int>(inp.voice_prefix_rows);
      const int sn = static_cast<int>(inp.shared_text_rows);
      if (inp.inputs_embeds.dtype() != mx::bfloat16) {
        all_native_ok = false;
        break;
      }
      bool hit_voice = false;
      std::vector<int32_t> vids;
      std::vector<uint16_t> spk_row;
      if (vn > sn && vn < t) {
        vids.assign(inp.input_ids.begin(), inp.input_ids.begin() + vn);
        if (inp.spk_pos >= 0 && inp.spk_pos < vn) {
          mx::array emb = inp.inputs_embeds;
          mx::eval(emb);
          spk_row.resize(kLmHidden);
          const auto* base = reinterpret_cast<const uint16_t*>(emb.data<mx::bfloat16_t>());
          const int64_t st = emb.strides(1);
          const int64_t sd = emb.strides(2);
          const uint16_t* row = base + static_cast<int64_t>(inp.spk_pos) * st;
          if (sd == 1) {
            std::memcpy(spk_row.data(), row, kLmHidden * sizeof(uint16_t));
          } else {
            for (int d = 0; d < kLmHidden; ++d) spk_row[d] = row[static_cast<int64_t>(d) * sd];
          }
        }
        {
          std::lock_guard lock(shared_mutex_);
          for (const auto& e : voice_prefix_cache_) {
            if (e.ids == vids && e.spk_row == spk_row) {
              *caches[bi] = e.kv;
              hit_voice = true;
              break;
            }
          }
        }
      }
      if (hit_voice && caches[bi]->offset == vn) {
        suffixes.push_back(mx::slice(inp.inputs_embeds, {0, vn, 0}, {1, t, kLmHidden}));
      } else if (sn > 0 && sn < t) {
        const std::vector<int32_t> sids(inp.input_ids.begin(), inp.input_ids.begin() + sn);
        {
          std::lock_guard lock(shared_mutex_);
          if (shared_ids_ == sids) *caches[bi] = shared_kv_;
        }
        if (caches[bi]->offset == sn) {
          suffixes.push_back(mx::slice(inp.inputs_embeds, {0, sn, 0}, {1, t, kLmHidden}));
        } else {
          suffixes.push_back(inp.inputs_embeds);
          if (bi == 0) {
            need_save_shared0 = true;
            sids0 = sids;
            sn0 = sn;
          }
        }
        if (bi == 0 && vn > sn && vn < t) {
          need_save_voice0 = true;
          vids0 = std::move(vids);
          spk_row0 = std::move(spk_row);
          vn0 = vn;
        }
      } else {
        suffixes.push_back(inp.inputs_embeds);
      }
      if (suffixes.back().shape(1) < 2) {
        all_native_ok = false;
        break;
      }
    }

    if (all_native_ok) {
      std::vector<LmNativeLayerInput> native_layers;
      native_layers.reserve(kLmLayers);
      for (int i = 0; i < kLmLayers; ++i) {
        const Layer& L = layers_[i];
        native_layers.push_back(
            {L.input_ln_w, L.qkv_w, L.qkv_b, L.o_w, L.post_ln_w, L.gate_up_w, L.down_w});
      }
      if (std::getenv("FORNACE_VOICE_PROF_DETAIL")) {
        std::fprintf(stderr, "[PREFILL_BATCH B=%d] sn=%d vn=%d lens=", B,
                     static_cast<int>(inputs[0].shared_text_rows),
                     static_cast<int>(inputs[0].voice_prefix_rows));
        for (int bi = 0; bi < B; ++bi) {
          std::fprintf(stderr, "%d(off=%d)%s", suffixes[bi].shape(1), caches[bi]->offset,
                       bi + 1 < B ? "," : "\n");
        }
      }
      mx::array native_out = mx::array(0.0f);
      if (lm_native_prefill_batch_cpu(native_step_cache_, native_layers, norm_w_, suffixes,
                                         caches, native_out)) {
        if (need_save_voice0 || need_save_shared0) {
          mx::eval(native_out);
          KVCache vp, sp;
          if (need_save_voice0) vp = slice_kv_prefix(*caches[0], vn0);
          if (need_save_shared0) sp = slice_kv_prefix(*caches[0], sn0);
          std::lock_guard lock(shared_mutex_);
          if (need_save_shared0 && shared_ids_ != sids0) {
            shared_ids_ = std::move(sids0);
            shared_kv_ = std::move(sp);
          }
          if (need_save_voice0) {
            bool exists = false;
            for (const auto& e : voice_prefix_cache_) {
              if (e.ids == vids0 && e.spk_row == spk_row0) { exists = true; break; }
            }
            if (!exists) {
              if (voice_prefix_cache_.size() >= 16) voice_prefix_cache_.erase(voice_prefix_cache_.begin());
              voice_prefix_cache_.push_back({std::move(vids0), std::move(spk_row0), std::move(vp)});
            }
          }
        }
        return native_out;
      }
    }
  }
#endif
  std::vector<mx::array> outs;
  outs.reserve(B);
  for (int bi = 0; bi < B; ++bi) {
    caches[bi]->reset();
    outs.push_back(prefill_shared_prompt(inputs[bi], *caches[bi]));
  }
  return mx::concatenate(outs, 0);
}

mx::array LmBackbone::forward_step(const mx::array& inputs_embeds, KVCache& cache,
                                      const mx::array* mask) const {
  mx::array x = mx::astype(inputs_embeds, dtype_);
  if (x.ndim() != 3) throw std::runtime_error("LmBackbone: inputs_embeds must be [B, T, hidden]");
  const int B = x.shape()[0];
  const int T = x.shape()[1];
  const int offset = cache.offset;
  if (cache.keys.size() != static_cast<size_t>(kLmLayers)) {
    cache.keys.assign(kLmLayers, mx::array(0.0f));
    cache.values.assign(kLmLayers, mx::array(0.0f));
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(kLmHeadDim));
  auto heads = [B, T](const mx::array& a, int n_heads) {
    return mx::transpose(mx::reshape(a, {B, T, n_heads, kLmHeadDim}), {0, 2, 1, 3});
  };

  if (dtype_ != mx::float32) {
#ifdef FORNACE_VOICE_CPU_ONLY
    if (dtype_ == mx::bfloat16 && B == 1 && mask == nullptr &&
        mx::default_device() == mx::Device::cpu) {
      std::vector<LmNativeLayerInput> native_layers;
      native_layers.reserve(kLmLayers);
      for (int i = 0; i < kLmLayers; ++i) {
        const Layer& L = layers_[i];
        native_layers.push_back(
            {L.input_ln_w, L.qkv_w, L.qkv_b, L.o_w, L.post_ln_w, L.gate_up_w, L.down_w});
      }
      mx::array native_out = mx::array(0.0f);
      if (T == 1) {
        if (lm_native_step_cpu(native_step_cache_, native_layers, norm_w_, x, cache, native_out)) {
          return native_out;
        }
      } else if (T >= 2) {
        if (lm_native_prefill_cpu(native_step_cache_, native_layers, norm_w_, x, cache, native_out)) {
          return native_out;
        }
      }
    }
#endif
    static const auto swiglu_fn = mx::compile(
        [](const std::vector<mx::array>& in) {
          return std::vector<mx::array>{mx::multiply(mx::multiply(in[0], mx::sigmoid(in[0])), in[1])};
        },
        /*shapeless=*/true);

    std::string mask_mode = mask != nullptr ? "array" : ((T > 1) ? "causal" : "");
    for (int i = 0; i < kLmLayers; ++i) {
      const Layer& L = layers_[i];
      mx::array h = mx::fast::rms_norm(x, L.input_ln_w, kRmsEps);
      mx::array qkv = L.qkv(h, L.qkv_w, L.qkv_b);
      mx::array q = heads(mx::slice(qkv, {0, 0, 0}, {B, T, kLmHidden}), kLmHeads);
      mx::array k = heads(mx::slice(qkv, {0, 0, kLmHidden}, {B, T, kLmHidden + kLmKvDim}),
                          kLmKvHeads);
      mx::array v = heads(mx::slice(qkv, {0, 0, kLmHidden + kLmKvDim}, {B, T, kLmQkvDim}),
                          kLmKvHeads);

      q = mx::fast::rope(q, kLmHeadDim, /*traditional=*/false, kRopeTheta, 1.0f, offset);
      k = mx::fast::rope(k, kLmHeadDim, /*traditional=*/false, kRopeTheta, 1.0f, offset);

      mx::array keys = kv_cache_append(cache.keys[i], k, offset, cache.alloc_step);
      mx::array values = kv_cache_append(cache.values[i], v, offset, cache.alloc_step);

      mx::array attn = mask != nullptr
                           ? mx::fast::scaled_dot_product_attention(q, keys, values, scale,
                                                                    mask_mode, *mask)
                           : mx::fast::scaled_dot_product_attention(q, keys, values, scale,
                                                                    mask_mode);
      attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, T, kLmHidden});
      x = mx::add(x, L.output(attn, L.o_w));

      mx::array h2 = mx::fast::rms_norm(x, L.post_ln_w, kRmsEps);
      auto ffn=[&](const mx::array& rows){
        auto parts=mx::split(L.gate_up(rows,L.gate_up_w),mx::Shape{kLmIntermediate},2);
        return L.down(swiglu_fn({parts[0],parts[1]})[0],L.down_w);
      };
#ifdef FORNACE_VOICE_CPU_ONLY
      if (B == 1 && T > 20 && dtype_ == mx::bfloat16) {
        auto y = L.packed_prompt_ffn ? prompt_suffix_ffn_cpu(L.packed_prompt_ffn, h2)
                                     : L.gate_up.prompt_ffn(h2,L.gate_up_w,L.down,L.down_w,L.prompt_ffn);
        x = mx::add(x, y);
        continue;
      }
#endif
      x=mx::add(x,ffn(h2));
    }
    cache.offset = offset + T;
    mx::array last = (T == 1) ? x : mx::slice(x, {0, T - 1, 0}, {B, T, kLmHidden});
    return mx::fast::rms_norm(last, norm_w_, kRmsEps);
  }

  mx::array causal = mask != nullptr ? *mask : causal_mask(T, offset, dtype_);
  auto [cos, sin] = rope_tables(inv_freq_, offset, T);

  for (int i = 0; i < kLmLayers; ++i) {
    const Layer& L = layers_[i];
    mx::array h = rms_norm_ref(x, L.input_ln_w, dtype_);
    mx::array q = heads(mx::addmm(L.q_b, h, L.q_w), kLmHeads);
    mx::array k = heads(mx::addmm(L.k_b, h, L.k_w), kLmKvHeads);
    mx::array v = heads(mx::addmm(L.v_b, h, L.v_w), kLmKvHeads);

    q = rope_apply(q, cos, sin);
    k = rope_apply(k, cos, sin);

    mx::array keys = kv_cache_append(cache.keys[i], k, offset, cache.alloc_step);
    mx::array values = kv_cache_append(cache.values[i], v, offset, cache.alloc_step);

    // GQA: MLX broadcasts the 2 KV heads across the 14 query heads.
    mx::array attn = mx::fast::scaled_dot_product_attention(q, keys, values, scale, "array", causal);
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, T, kLmHidden});
    x = mx::add(x, mx::matmul(attn, L.o_w));

    mx::array h2 = rms_norm_ref(x, L.post_ln_w, dtype_);
    std::vector<mx::array> parts =
        mx::split(mx::matmul(h2, L.gate_up_w), mx::Shape{kLmIntermediate}, 2);
    x = mx::add(x, mx::matmul(mx::multiply(silu(parts[0]), parts[1]), L.down_w));
  }
  cache.offset = offset + T;

  mx::array last = mx::slice(x, {0, T - 1, 0}, {B, T, kLmHidden});
  return rms_norm_ref(last, norm_w_, dtype_);  // [B, 1, 896]
}

mx::array LmBackbone::stop_logits(const mx::array& z_diff) const {
  mx::array z = mx::astype(z_diff, dtype_);
  return mx::reshape(mx::addmm(stop_b_, z, stop_w_), {2});  // [2]
}

mx::array LmBackbone::stop_probs(const mx::array& z_diff) const {
  mx::array z = mx::astype(z_diff, dtype_);
  const int rows = z.shape(0);
  mx::array logits = mx::reshape(mx::addmm(stop_b_, z, stop_w_), {rows, 2});
  return mx::astype(mx::softmax(logits, std::vector<int>{1}), mx::float32);  // [rows, 2]
}

void LmBackbone::stop_probs_direct(const mx::array& z_diff, float* out_p1, int B) const {
  if (!stop_host_ready_) {
    mx::array sw = mx::contiguous(mx::astype(stop_w_, mx::float32));
    mx::array sb = mx::contiguous(mx::astype(stop_b_, mx::float32));
    mx::eval({sw, sb});
    const float* wp = sw.data<float>();
    const float* bp = sb.data<float>();
    stop_w0_f32_.resize(kLmHidden);
    stop_w1_f32_.resize(kLmHidden);
    for (int d = 0; d < kLmHidden; ++d) {
      stop_w0_f32_[d] = wp[d * 2 + 0];
      stop_w1_f32_[d] = wp[d * 2 + 1];
    }
    stop_b_f32_[0] = bp[0];
    stop_b_f32_[1] = bp[1];
    stop_host_ready_ = true;
  }
  mx::array z = z_diff;
  z.eval();
  const bool is_bf16 = (z.dtype() == mx::bfloat16);
  const int64_t sb = z.strides(0);
  const int64_t sd = z.strides().back();
  const auto* p_bf16 = is_bf16 ? reinterpret_cast<const uint16_t*>(z.data<mx::bfloat16_t>()) : nullptr;
  const float* p_f32 = is_bf16 ? nullptr : z.data<float>();
  const float* w0 = stop_w0_f32_.data();
  const float* w1 = stop_w1_f32_.data();
  for (int bi = 0; bi < B; ++bi) {
    float l0 = stop_b_f32_[0];
    float l1 = stop_b_f32_[1];
    if (is_bf16) {
      const uint16_t* row = p_bf16 + static_cast<int64_t>(bi) * sb;
      for (int d = 0; d < kLmHidden; ++d) {
        uint32_t u = static_cast<uint32_t>(row[static_cast<int64_t>(d) * sd]) << 16;
        float v;
        std::memcpy(&v, &u, sizeof(v));
        l0 += v * w0[d];
        l1 += v * w1[d];
      }
    } else {
      const float* row = p_f32 + static_cast<int64_t>(bi) * sb;
      for (int d = 0; d < kLmHidden; ++d) {
        const float v = row[static_cast<int64_t>(d) * sd];
        l0 += v * w0[d];
        l1 += v * w1[d];
      }
    }
    const float m = std::max(l0, l1);
    const float e0 = std::exp(l0 - m);
    const float e1 = std::exp(l1 - m);
    out_p1[bi] = e1 / (e0 + e1);
  }
}

}  // namespace fornace_voice
