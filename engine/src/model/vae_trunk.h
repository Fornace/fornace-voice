// Lm trunk of the AudioVAE: the encoder (24 layers at 50 Hz), its patch
// aggregator (4 layers at 12.5 Hz) and the decoder (24 layers at 50 Hz) share
// the layer struct, the loader and the layer arithmetic below. A full-sequence
// pass and a cached streaming advance run the same layer function.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <string>
#include <vector>

#include "common/dims.h"
#include "model/weights.h"
#include "model/cpu_projection.h"
#include "model/vae_ffn_cpu.h"

namespace mx = mlx::core;

namespace fornace_voice {

inline constexpr int kVaeWindow = 64;  // sliding_window of every AudioVAE trunk
inline constexpr int kPatchSize = 4;   // 50 Hz frames per 12.5 Hz latent

struct VaeLayer {
  CpuProjection qkv, output, gate_up, down;
#ifdef FORNACE_VOICE_CPU_ONLY
  std::shared_ptr<VaeFfnCPU> temporal_ffn;
#endif
  mx::array input_ln_w = mx::array(0.0f);  // [896]
  mx::array post_ln_w = mx::array(0.0f);   // [896]
  mx::array qkv_w = mx::array(0.0f);       // [896, 1152] (q|k|v fused, [in, out])
  mx::array qkv_b = mx::array(0.0f);       // [1152]
  mx::array o_w = mx::array(0.0f);         // [896, 896]
  mx::array gate_up_w = mx::array(0.0f);   // [896, 9728] (gate|up fused, [in, out])
  mx::array down_w = mx::array(0.0f);      // [4864, 896]
};

struct VaeTrunk {
  std::vector<VaeLayer> layers;
  mx::array norm_w = mx::array(0.0f);  // [896]
};

// Checkpoint linear weight `name` stored [out, in] -> [in, out] in `dtype`.
mx::array vae_matrix(const WeightMap& w, const std::string& name, const mx::Shape& out_in,
                     mx::Dtype dtype);
// Checkpoint tensor `name` of shape `want` in `dtype`.
mx::array vae_vector(const WeightMap& w, const std::string& name, const mx::Shape& want,
                     mx::Dtype dtype);
// `<prefix>layers.<i>.*` and `<prefix>norm.weight`, q/k/v and gate/up fused.
VaeTrunk load_vae_trunk(const WeightMap& w, const std::string& prefix, int n_layers,
                        mx::Dtype dtype, std::vector<mx::array>* pending = nullptr);

// Device-resident post-RoPE key/value cache of one layer: [1, kLmKvHeads,
// count, kLmHeadDim], the contiguous suffix of `count` <= kVaeWindow tokens
// that ends at the current absolute position. Entries are float32, which holds
// every compute dtype exactly.
struct TrunkKV {
  int count = 0;
  mx::array k = mx::array(0.0f);
  mx::array v = mx::array(0.0f);
};

// Memo of the additive sliding-window masks of a streaming advance. Entry (i, j)
// keeps key j for query i when 0 <= i + cached - j <= window, so the mask depends
// on (n, cached, window) only: a live stream revisits a handful of shapes.
class TrunkStepMask {
 public:
  // The additive mask [n, cached + n] in `dtype`, built on first request.
  const mx::array& get(int n, int cached, mx::Dtype dtype);
  void clear();

 private:
  struct Entry {
    int n = 0;
    int cached = 0;
    mx::Dtype dtype = mx::float32;
    mx::array mask = mx::array(0.0f);
  };
  static constexpr int kSlots = 8;
  Entry slots_[kSlots];
  int next_ = 0;
};

// Full sequence [1, T, 896] -> final-norm hidden state [1, T, 896], float32,
// causal with a kVaeWindow sliding window, RoPE from position 0.
mx::array vae_trunk_full(const VaeTrunk& trunk, const mx::array& input, mx::Dtype dtype);

// Advances the trunk by the n rows of `input` [1, n, 896] at absolute position
// `abs_start`, attending to the cached window, and returns the float32 final-norm
// hidden state [1, n, 896]. The updated cache arrays are appended to `pending`
// unevaluated, so the caller materialises them with the step's outputs in one
// submission.
mx::array vae_trunk_step(const VaeTrunk& trunk, const mx::array& input,
                         std::vector<TrunkKV>& cache, TrunkStepMask& masks,
                         std::vector<mx::array>& pending, int64_t abs_start, mx::Dtype dtype);

// Horizon-batched streaming advance: `input` [1, M, 896] where M = sum(chunk_sizes).
// Row-independent linear projections (qkv, output, gate_up, down) run once across
// all M rows for temporal weight reuse, while causal KV/SDPA and rms_norm's rsqrt
// preserve the exact per-chunk shapes in `chunk_sizes` for bit-identical reduction.
mx::array vae_trunk_step_chunks(const VaeTrunk& trunk, const mx::array& input,
                                const std::vector<int>& chunk_sizes,
                                std::vector<TrunkKV>& cache, TrunkStepMask& masks,
                                std::vector<mx::array>& pending, int64_t abs_start,
                                mx::Dtype dtype);

}  // namespace fornace_voice
