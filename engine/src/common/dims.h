// Geometry of Fornace Voice 0.5B shared by the engine, the duplex, the tools and the tests.
#pragma once

namespace fornace_voice {

// Lm.5-0.5B layer geometry: the LLM trunk and the AudioVAE encoder,
// aggregator and decoder trunks all use it.
inline constexpr int kLmHidden = 896;
inline constexpr int kLmHeads = 14;
inline constexpr int kLmKvHeads = 2;
inline constexpr int kLmHeadDim = 64;
inline constexpr int kLmKvDim = kLmKvHeads * kLmHeadDim;    // 128
inline constexpr int kLmQkvDim = kLmHidden + 2 * kLmKvDim;  // 1152, fused q|k|v
inline constexpr int kLmIntermediate = 4864;
inline constexpr int kLmGateUpDim = 2 * kLmIntermediate;       // 9728, fused gate|up
inline constexpr int kLmLayers = 24;
inline constexpr int kLmVocab = 151936;

// Audio and conditioning.
inline constexpr int kSampleRate = 44100;
inline constexpr int kLatentDim = 64;      // one continuous latent per 80 ms
inline constexpr int kTickSamples = 3528;  // 80 ms at 44.1 kHz: one latent row
inline constexpr int kSpeakerDim = 192;    // CAMPPlus speaker embedding

}  // namespace fornace_voice
