// Lm.5-0.5B trunk of Fornace Voice 0.5B: prompt assembly, the cached
// autoregressive step, the stop head and the speaker projection.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/dims.h"
#include "model/weights.h"
#include "model/cpu_projection.h"
#include "model/prompt_ffn_rows.h"
#include "model/lm_native_step.h"
#include "model/vae_ffn_cpu.h"
#include "text/voice_bpe.h"

namespace mx = mlx::core;

namespace fornace_voice {

// Per-layer key/value history. Keys are stored with their RoPE phase applied.
struct KVCache {
  std::vector<mx::array> keys;    // kLmLayers x [B, 2, allocated, 64]
  std::vector<mx::array> values;  // kLmLayers x [B, 2, allocated, 64]
  int offset = 0;                 // filled positions
  // One chunk more than the declared max_cache_len (512) of generation.json, so a
  // synthesis that reaches the last budgeted position grows to 544 rows instead of
  // doubling to 1024 and copying the window again.
  int alloc_step = 544;           // storage grows in chunks of this many positions

  void reset();
};

// Writes `v` [B, H, T, D] at position `offset` of `store`, growing the storage
// in chunks of `step` positions, and returns the live window [B, H, offset + T, D].
mx::array kv_cache_append(mx::array& store, const mx::array& v, int offset, int step);

struct PromptInput {
  std::vector<int32_t> input_ids;
  size_t shared_text_rows = 0; // stops before any text, speaker or audio slot
  size_t voice_prefix_rows = 0; // stops right before clause text (system+prompt+spk+prompt_text)
  int spk_pos = -1;
  mx::array inputs_embeds = mx::array(0.0f);   // [1, T, 896]
  mx::array initial_history = mx::array(0.0f); // [1, 1, 64]
};

// spk_head: raw CAMPPlus embedding [1, 192] -> speaker slot row [1, 896].
class SpeakerHead {
 public:
  void load(const WeightMap& weights, mx::Dtype dtype, std::vector<mx::array>* pending = nullptr);
  void load(const std::string& model_dir, mx::Dtype dtype);  // reads <model_dir>/model.safetensors
  mx::array project(const mx::array& spk_emb) const;          // [1, 192] or [192] -> [1, 896]

 private:
  mx::Dtype dtype_ = mx::float32;
  mx::array w_ = mx::array(0.0f);  // [192, 896]
  mx::array b_ = mx::array(0.0f);  // [896]
};

class LmBackbone {
 public:
  // float32 is the oracle-verified path and matches the reference bitwise.
  // bfloat16/float16 keep activations in that dtype (RMSNorm still accumulates
  // in float32) on fused kernels and are not bitwise-comparable to the reference.
  void load(const std::string& model_dir, mx::Dtype compute_dtype = mx::float32);
  // Same, over an already-parsed checkpoint map (one load_model_weights for the
  // whole engine) and with the weight materialisation handed to the caller. The
  // tokenizer still comes from <model_dir>/tokenizer.json.
  void load(const WeightMap& weights, const std::string& model_dir,
            mx::Dtype compute_dtype = mx::float32,
            std::vector<mx::array>* pending = nullptr);

  PromptInput prepare_input_embed(
      const std::string& prompt,
      const std::string& text,
      const std::string& instruction = "",
      const mx::array* spk_proj = nullptr,
      bool use_zero_spk_emb = false,
      const mx::array* prompt_latent = nullptr,
      const mx::array* prompt_hidden = nullptr,
      const std::string& prompt_text = "") const;

  // Advances the cache by the T rows of `inputs_embeds` [B, T, 896] and returns
  // the final-norm hidden state of the last row, z_diff [B, 1, 896].
  //
  // `mask` is an additive attention mask [B, 1, T, offset + T] in the compute
  // dtype; it carries both the causal triangle and, for the batched-fragment
  // path, the left padding of each row. Without it the single-row path keeps its
  // own causal mask, which is what the oracle-verified float32 graph matches.
  mx::array forward_step(const mx::array& inputs_embeds, KVCache& cache,
                         const mx::array* mask = nullptr) const;
  mx::array forward_step_batch(const mx::array& inputs_embeds, std::vector<KVCache*>& caches) const;
  mx::array prefill_shared_prompt(const PromptInput& input, KVCache& cache);
#ifdef FORNACE_VOICE_CPU_ONLY
  KVCache prepare_voice_prefix(const PromptInput& input, bool& hit);
#endif
  mx::array prefill_shared_prompt_batch(const std::vector<PromptInput>& inputs,
                                        std::vector<KVCache*>& caches);
  mx::array stop_logits(const mx::array& z_diff) const;  // [2] for [1, 1, 896]
  // Per-row stop distribution, float32 [B, 2].
  mx::array stop_probs(const mx::array& z_diff) const;
  // Direct CPU stop-probability (index 1 = stop prob) for [B, 1, 896] bf16/f32, zero MLX ops!
  void stop_probs_direct(const mx::array& z_diff, float* out_p1, int B) const;

  const BpeTokenizer& tokenizer() const { return tok_; }
  const SpeakerHead& speaker_head() const { return spk_; }
  const mx::array& embed_tokens() const { return embed_tokens_; }  // [151936, 896]

 private:
  struct VoicePrefixEntry {
    std::vector<int32_t> ids;
    std::vector<uint16_t> spk_row;
    KVCache kv;
  };
  std::mutex shared_mutex_;
  std::vector<int32_t> shared_ids_;
  KVCache shared_kv_;
  std::vector<VoicePrefixEntry> voice_prefix_cache_;
  // q/k/v projections are stored separately on the float32 reference path and
  // pre-fused (qkv_w/qkv_b) on the fused-kernel path; the unused form stays empty.
  struct Layer {
#ifdef FORNACE_VOICE_CPU_ONLY
    CpuProjection qkv, output, gate_up{false}, down{false};
    std::shared_ptr<VaeFfnCPU> packed_prompt_ffn;
    std::shared_ptr<PromptFfnRows> prompt_ffn=std::make_shared<PromptFfnRows>();
#else
    CpuProjection qkv, output, gate_up, down;
#endif
    mx::array input_ln_w = mx::array(0.0f);
    mx::array post_ln_w = mx::array(0.0f);
    mx::array q_w = mx::array(0.0f);   // [896, 896]   (float32 path)
    mx::array q_b = mx::array(0.0f);   // [896]
    mx::array k_w = mx::array(0.0f);   // [896, 128]
    mx::array k_b = mx::array(0.0f);   // [128]
    mx::array v_w = mx::array(0.0f);   // [896, 128]
    mx::array v_b = mx::array(0.0f);   // [128]
    mx::array qkv_w = mx::array(0.0f); // [896, 1152] (fused path)
    mx::array qkv_b = mx::array(0.0f); // [1152]
    mx::array o_w = mx::array(0.0f);   // [896, 896]
    mx::array gate_up_w = mx::array(0.0f); // [896, 9728]
    mx::array down_w = mx::array(0.0f);    // [4864, 896]
  };

  mx::Dtype dtype_ = mx::float32;
  BpeTokenizer tok_;
  mx::array embed_tokens_ = mx::array(0.0f);  // [151936, 896]
  std::vector<Layer> layers_;                 // kLmLayers
  mx::array norm_w_ = mx::array(0.0f);        // [896]
  mx::array inv_freq_ = mx::array(0.0f);      // [32] RoPE frequencies
  mx::array stop_w_ = mx::array(0.0f);        // [896, 2]
  mx::array stop_b_ = mx::array(0.0f);        // [2]
  mutable std::vector<float> stop_w0_f32_;    // [896] class 0
  mutable std::vector<float> stop_w1_f32_;    // [896] class 1
  mutable float stop_b_f32_[2] = {0.0f, 0.0f};
  mutable bool stop_host_ready_ = false;
  SpeakerHead spk_;
#ifdef FORNACE_VOICE_CPU_ONLY
  mutable std::shared_ptr<LmNativeStepCache> native_step_cache_;
#endif
};

}  // namespace fornace_voice
