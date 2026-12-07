// Stateful phase-continuous rational polyphase resampler (147/160 for 48 kHz ->
// 44.1 kHz, 160/147 for the DAC direction). Filter state carries across calls,
// so 3840 samples at 48 kHz <-> 3528 samples at 44.1 kHz per 80 ms tick have no
// phase reset and no boundary discontinuity.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fornace_voice {

// Ratio out/in = up/down in lowest terms, 128 taps per phase by default
// (128 * down input samples of support).
class PolyphaseResampler {
 public:
  void init(int in_rate, int out_rate, int taps_per_phase = 128);
  void reset();

  int up() const { return up_; }      // output_rate = input_rate * up_ / down_
  int down() const { return down_; }
  int taps_per_phase() const { return taps_; }
  // Group delay expressed in input samples ((n_h - 1) / 2 / up_).
  double latency_input_samples() const;

  // Pushes n_in samples and appends every output sample that becomes computable.
  void process(const float* in, size_t n_in, std::vector<float>& out);

 private:
  void push(const float* in, size_t n);
  void drain(std::vector<float>& out);

  int up_ = 1;
  int down_ = 1;
  int taps_ = 0;
  int n_h_ = 0;
  std::vector<float> coef_;      // [up_][taps_]
  std::vector<float> hist_;      // ring buffer of recent input samples
  int64_t hist_mask_ = 0;
  int64_t n_in_ = 0;
  int64_t n_out_ = 0;
};

}  // namespace fornace_voice
