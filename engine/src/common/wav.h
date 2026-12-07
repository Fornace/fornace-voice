#pragma once

#include <cstddef>
#include <string>

namespace fornace_voice {

// Writes mono 16-bit PCM WAV; samples are clamped to [-1, 1] and rounded.
bool save_wav(const std::string& path, const float* pcm, size_t n, int sample_rate);

}  // namespace fornace_voice
