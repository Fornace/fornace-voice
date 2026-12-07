#include "common/wav.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

namespace fornace_voice {

bool save_wav(const std::string& path, const float* pcm, size_t n, int sample_rate) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  const uint32_t data_bytes = static_cast<uint32_t>(n * sizeof(int16_t));
  auto u32 = [&out](uint32_t v) {
    char b[4] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF),
                 static_cast<char>((v >> 16) & 0xFF), static_cast<char>((v >> 24) & 0xFF)};
    out.write(b, 4);
  };
  auto u16 = [&out](uint16_t v) {
    char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF)};
    out.write(b, 2);
  };
  out.write("RIFF", 4);
  u32(36u + data_bytes);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  u32(16);
  u16(1);  // PCM
  u16(1);  // mono
  u32(static_cast<uint32_t>(sample_rate));
  u32(static_cast<uint32_t>(sample_rate * 2));
  u16(2);   // block align
  u16(16);  // bits
  out.write("data", 4);
  u32(data_bytes);

  std::vector<int16_t> pcm16(n);
  for (size_t i = 0; i < n; ++i) {
    const float s = std::min(1.0f, std::max(-1.0f, pcm[i]));
    pcm16[i] = static_cast<int16_t>(std::lround(s * 32767.0f));
  }
  if (!pcm16.empty()) {
    out.write(reinterpret_cast<const char*>(pcm16.data()),
              static_cast<std::streamsize>(pcm16.size() * sizeof(int16_t)));
  }
  out.flush();
  return static_cast<bool>(out);
}

}  // namespace fornace_voice
