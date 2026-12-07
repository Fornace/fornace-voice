// AudioVAE decoder of Fornace Voice (audio.decoder.*):
//   latent 64 -> fc1 -> 4x linear upsample -> 24-layer trunk at 50 Hz ->
//   head.out -> exp(mag) / phase -> irfft -> overlap-add ISTFT (periodic Hann,
//   n_fft 3528, hop 882, "same" padding) -> 44.1 kHz.
//
// decode_full is the whole utterance in one trunk pass. decode_tick_80ms is the
// same decoder one latent at a time: the same layers advance a KV cache, the
// same head and irfft produce the frames and the same overlap-add emits the
// reference y[:, pad:-pad] grid, so the concatenated ticks are decode_full.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common/dims.h"
#include "model/vae_trunk.h"
#include "model/weights.h"

namespace mx = mlx::core;

namespace fornace_voice {

#ifdef FORNACE_VOICE_CPU_ONLY
struct VaeNativeDecoderCache;
struct VaeNativeKvState;
#endif

inline constexpr int kNfft = 3528;
inline constexpr int kHop = 882;
inline constexpr int kMagBins = kNfft / 2 + 1;  // 1765
// "same" ISTFT trims (n_fft - hop) / 2 samples from each end of the overlap-add
// grid: emitted sample m is window position m + kIstftPad.
inline constexpr int kIstftPad = (kNfft - kHop) / 2;  // 1323

// Decoder stream. The upsampler interpolates each frame towards fc1 of the next
// latent and the last 1323 samples of a tick also take the frames of the next
// latent, so the stream holds one latent of lookahead: latent k completes and
// emits tick k - 1. The overlap-add ring spans three ticks of window positions.
struct DecoderStreamState {
  int64_t tick = 0;       // latents consumed
  int64_t emit_tick = 0;  // ticks emitted
  std::vector<TrunkKV> kv;              // 24 layers
  mx::array fc1_last = mx::array(0.0f);  // [1, 1, 896] fc1 of the newest latent
  std::vector<float> ola_acc;           // windowed frame sum, kOlaRing
  std::vector<float> ola_env;           // window-square envelope, kOlaRing
  TrunkStepMask mask;
  std::vector<mx::array> pending;       // caches and frames materialised per tick

  struct Block { mx::array frames; int64_t row; };
  std::vector<Block> ready;  // queued in causal order, drained by the next callback
#ifdef FORNACE_VOICE_CPU_ONLY
  std::shared_ptr<VaeNativeKvState> native_kv;
  std::vector<float> fc1_last_f32;
#endif
  void reset();
};

class VaeDecoder {
 public:
  void load(const WeightMap& weights, mx::Dtype compute_dtype,
            std::vector<mx::array>* pending = nullptr);
  bool loaded() const { return !trunk_.layers.empty(); }

  // Latents [1, L, 64] -> (mag, phase) [1, 1765, 4L], evaluated and contiguous.
  std::pair<mx::array, mx::array> project_spectrogram(const mx::array& latents) const;
  // "same" ISTFT of (mag, phase) [1, 1765, T] -> 882 * T samples.
  std::vector<float> istft(const mx::array& mag, const mx::array& phase) const;
  // Latents [1, L, 64] -> 3528 * L samples.
  std::vector<float> decode_full(const mx::array& latents) const;

  // Consumes latent [1, 1, 64] and writes the 3528 samples of tick k - 1 into
  // `out` (resized; its capacity is reused). The first latent of a stream only
  // stages frame 0 and leaves `out` empty.
  void decode_tick_80ms(const mx::array& latent, DecoderStreamState& state,
                        std::vector<float>& out, bool asynchronous = false, bool drain = true) const;
  // Complete the final latent with the reference right-edge clamp and emit
  // its tick (empty when nothing is held). Ends the stream: reset() the state
  // before the next one.
  void decode_flush_80ms(DecoderStreamState& state, std::vector<float>& out) const;

  // Consumes a callback-horizon batch of latents (each [1, 1, 64]) and
  // optionally appends the right-edge clamp flush (`flush == true`) in ONE
  // trunk + head + irfft pass, reusing all 24 layers' weights across the
  // horizon while preserving causal KV, original chunk reduction shapes and
  // overlap-add order. Writes all completed 80 ms ticks into `out` (resized).
  void decode_horizon_80ms(const std::vector<mx::array>& latents, DecoderStreamState& state,
                           std::vector<float>& out, bool flush = false) const;
  // Zero-MLX, 100% thread-safe pure-C++ decode on VendorTeam::vae_team().
  bool can_decode_pure_cpu() const;
  bool decode_latents_pure_cpu(const float* latents_f32, int n_latents,
                               DecoderStreamState& state, std::vector<float>& out,
                               bool flush = false, bool full_width = false) const;

  // fornace_voice.py trim_trailing_silence: 0.1 s frames scored by mean |x|, cut a
  // fixed tail after the last voiced frame.
  static std::vector<float> trim_trailing_silence(const std::vector<float>& pcm,
                                                  int sample_rate = kSampleRate,
                                                  float threshold = 1e-3f,
                                                  float tail_seconds = 0.3f,
                                                  float frame_seconds = 0.1f);

 private:
  // (mag, phase) [1, 1765, n] in the compute dtype for the trunk output [1, n, 896].
  std::pair<mx::array, mx::array> head(const mx::array& hidden) const;
  // Streams `rows` [1, n, 896] (upsampled rows starting at absolute row
  // `abs_row`) through the trunk and adds their frames to the ring.
  void commit_rows(DecoderStreamState& state, const mx::array& rows, int64_t abs_row,
                   bool asynchronous = false) const;
  void deposit(DecoderStreamState& state, const mx::array& frames, int64_t abs_row) const;
  void deposit_frames(DecoderStreamState& state, const float* src, int n_frames,
                      int64_t abs_row) const;
  // Writes tick state.emit_tick out of the ring and advances it.
  void emit(DecoderStreamState& state, std::vector<float>& out) const;
  void emit_append(DecoderStreamState& state, std::vector<float>& out) const;

  mx::Dtype dtype_ = mx::float32;
  mx::array fc1_w_ = mx::array(0.0f);   // [64, 896]
  mx::array fc1_b_ = mx::array(0.0f);   // [896]
  mx::array head_w_ = mx::array(0.0f);  // [896, 3530]
  mx::array head_b_ = mx::array(0.0f);  // [3530]
  CpuProjection head_proj_;
  VaeTrunk trunk_;                      // 24 layers
#ifdef FORNACE_VOICE_CPU_ONLY
  std::shared_ptr<VaeNativeDecoderCache> native_cache_;
  std::vector<float> fc1_w_f32_;
  std::vector<float> fc1_b_f32_;
#endif
  std::vector<float> window_;           // periodic Hann [3528]
  std::vector<float> window_sq_;        // its square, the envelope increment
};

}  // namespace fornace_voice
