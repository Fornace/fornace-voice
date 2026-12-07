// Duplex audio front end: AEC + 48 -> 44.1 kHz resampling on the capture side,
// output gain + 44.1 -> 48 kHz on the playback side. CPU only and
// allocation-free in the steady state; it must never block the audio thread.
#pragma once

#include <cstddef>
#include <vector>

#include "duplex/aec.h"
#include "duplex/kappa_gain.h"
#include "duplex/resampler.h"

namespace fornace_voice {

class DuplexFrontEnd {
 public:
  void init(int sample_rate = 48000, int tick_in = 3840, int tick_out = 3528);
  void reset();

  int tick_in() const { return tick_in_; }

  // Feeds one HAL block (tick_in samples of mic and far-end reference) and
  // produces exactly tick_out AEC'd, resampled 44.1 kHz samples.
  void process(const float* mic, const float* far, size_t n_in, std::vector<float>& user_44k);

  // 44.1 kHz decoder output -> 48 kHz HAL ring.
  void to_dac(const float* pcm_44k, size_t n, std::vector<float>& pcm_48k);

  // Accumulated echo-return-loss enhancement since the last stats reset.
  float aec_erle_db() const { return static_cast<float>(aec_.cumulative_erle_db()); }
  OutputGainStage& gain() { return gain_; }

 private:
  int sample_rate_ = 48000;
  int tick_in_ = 3840;
  int tick_out_ = 3528;
  PartitionedBlockAec aec_;
  PolyphaseResampler down_;  // 48 kHz -> 44.1 kHz
  PolyphaseResampler up_;    // 44.1 kHz -> 48 kHz
  OutputGainStage gain_;
  // Fixed-capacity FIFOs: process() copies one 80 ms block in, hands whole AEC
  // grains out and compacts with memmove. Both are consumed in lockstep, so one
  // count tracks both.
  std::vector<float> mic_fifo_;    // tick_in + block samples
  std::vector<float> far_fifo_;    // tick_in + block samples
  size_t fifo_cap_ = 0;            // mic_fifo_/far_fifo_ capacity in samples
  size_t fifo_count_ = 0;          // valid samples, head at index 0 (< block)
  std::vector<float> silence_;     // [block] zero far-end reference
  std::vector<float> resampled_;   // reserved output FIFO, head + compaction
  size_t resampled_head_ = 0;
  std::vector<float> block_out_;
};

}  // namespace fornace_voice
