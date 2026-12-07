// AudioVAE encoder of Fornace Voice (audio.encoder.*):
//   882-sample frames -> fc1 -> fc2 -> 24-layer trunk at 50 Hz -> [f0..f3, cls]
//   -> 4-layer aggregator at 12.5 Hz -> cls readout -> fc3 -> (mean, scale)
//   -> latent = mean + (softplus(scale) + 1e-4) * noise, 64-d at 12.5 Hz.
//
// encode_full mirrors fornace_voice AudioVAE.encode_latent; encode_tick_80ms
// runs the same arithmetic on one 80 ms tick with persistent KV caches, so a
// stream of ticks reproduces encode_full to float32 matmul rounding.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <vector>

#include "common/dims.h"
#include "model/vae_trunk.h"
#include "model/weights.h"

namespace mx = mlx::core;

namespace fornace_voice {

inline constexpr int kFrameSamples = 882;  // encoder input_dim == hop_size
inline constexpr int kEncodeFramesPerTick = kTickSamples / kFrameSamples;  // 4

// Intermediates of one encode_full, for oracle parity checks (float32).
struct EncodeProbe {
  mx::array frames = mx::array(0.0f);
  mx::array h_fc1 = mx::array(0.0f);
  mx::array h_fc2 = mx::array(0.0f);
  mx::array h_enc = mx::array(0.0f);
  mx::array h_patched = mx::array(0.0f);
  mx::array h_agg = mx::array(0.0f);
  mx::array h_cls = mx::array(0.0f);
  mx::array h_fc3 = mx::array(0.0f);
};

// Encoder stream: both trunk caches, the 50 Hz hidden states of the last tick
// and the scratch that keeps a stream allocation-free after its first tick.
struct EncoderStreamState {
  int64_t tick = 0;                    // ticks consumed
  std::vector<TrunkKV> encoder_kv;     // 24 layers
  std::vector<TrunkKV> aggregator_kv;  // 4 layers
  mx::array h_50hz = mx::array(0.0f);  // [1, 4, 896] float32, valid after a tick
  TrunkStepMask mask;
  std::vector<float> pad_scratch;      // zero-padded short tick
  std::vector<mx::array> pending;      // arrays materialised at the end of a tick

  void reset();
};

class VaeEncoder {
 public:
  void load(const WeightMap& weights, mx::Dtype compute_dtype);
  bool loaded() const { return !trunk_.layers.empty(); }

  // `waveform` is [1, T] or [T] at 44.1 kHz. `noise` is the posterior noise in
  // the reference layout [1, 64, P] (or [1, P, 64]); nullptr is the posterior
  // mean. Returns the float32 latent [1, P, 64], P = ceil(ceil(T / 882) / 4).
  mx::array encode_full(const mx::array& waveform, const mx::array* noise = nullptr,
                        EncodeProbe* probe = nullptr) const;

  // One 80 ms tick: up to kTickSamples samples of `pcm`, a shorter tail zero
  // padded to the full tick. Returns the float32 latent [1, 1, 64] and leaves
  // the tick's 50 Hz hidden states in state.h_50hz. `noise` is [1, 64, 1] or
  // [1, 1, 64]; nullptr is the posterior mean.
  mx::array encode_tick_80ms(const float* pcm, EncoderStreamState& state,
                             const mx::array* noise = nullptr,
                             int n_samples = kTickSamples) const;

 private:
  // cls hidden state [1, rows, 896] -> (mean | scale) [1, rows, 128].
  mx::array fc3(const mx::array& cls) const;
  // mean + (softplus(scale) + 1e-4) * noise, or the mean without noise.
  static mx::array posterior(const mx::array& proj, const mx::array* noise, int rows);

  mx::Dtype dtype_ = mx::float32;
  // The input (fc1, fc2) and posterior (fc3) projections and cls run in float32
  // for every compute dtype: rounding the waveform frames and fc3 (peak ~10,
  // where a bf16 half-ulp is 3e-2) to bf16 doubled the bf16 latent error against
  // the fp32 oracle (5.0e-2 against 2.1e-2) for three small matmuls per tick.
  mx::array fc1_w_ = mx::array(0.0f);  // [882, 896]
  mx::array fc2_w_ = mx::array(0.0f);  // [896, 896]
  mx::array fc2_b_ = mx::array(0.0f);  // [896]
  mx::array fc3_w_ = mx::array(0.0f);  // [896, 128]
  mx::array fc3_b_ = mx::array(0.0f);  // [128]
  mx::array cls_ = mx::array(0.0f);    // [1, 1, 896]
  VaeTrunk trunk_;                     // 24 layers
  VaeTrunk aggregator_;                // 4 layers
};

}  // namespace fornace_voice
