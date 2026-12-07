// Kaldi-compatible log-mel fbank for the CAMPPlus speaker front end.
//
// Matches torchaudio.compliance.kaldi.fbank with the parameters the official
// Fornace Voice speaker bridge uses (spkemb_extractor.py):
//
//   kaldi.fbank(speech, num_mel_bins=80, dither=0, sample_frequency=16000)
//   feat = feat - feat.mean(dim=0, keepdim=True)
//
// i.e. the kaldi defaults for everything else: 25 ms / 10 ms frames,
// snip_edges=True, remove_dc_offset, preemphasis 0.97, Povey window,
// round_to_power_of_two (400 -> 512), rfft magnitude squared, 80 triangular
// mel bins over [20, 8000] Hz with the kaldi mel scale, natural log with the
// float32 epsilon floor, no mean subtraction inside fbank.
#pragma once

#include <cstdint>
#include <vector>

namespace fornace_voice {

inline constexpr int kFbankSampleRate = 16000;
inline constexpr int kFbankNumBins = 80;
inline constexpr int kFbankWindow = 400;    // 25 ms
inline constexpr int kFbankShift = 160;     // 10 ms
inline constexpr int kFbankPadded = 512;    // next power of two
inline constexpr int kFbankFftBins = kFbankPadded / 2 + 1;

// Number of complete frames for `n` samples with snip_edges=True.
int64_t kaldi_fbank_frames(int64_t n);

// Returns [frames * 80] row-major float32 with the per-utterance bin mean
// removed. Returns an empty vector when the input is shorter than one frame.
std::vector<float> kaldi_fbank80(const float* pcm, int64_t n);

}  // namespace fornace_voice
