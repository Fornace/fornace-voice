// Partitioned-Block Frequency-Domain Adaptive Filter (PBFDAF) linear echo
// canceller: 8 partitions of 512 samples (4096 taps = 85.3 ms of room response
// at 48 kHz). Purely linear: no AGC, no noise suppression, no limiter, so the raw
// capture level survives for the acoustic condition kappa_t. CPU only and
// allocation-free in the steady state.
#pragma once

#include <cstdint>
#include <vector>

#include "duplex/fft.h"

namespace fornace_voice {

struct AecConfig {
  int block = 512;       // samples per partition (overlap-save frame is 2x)
  int partitions = 8;    // 8 x 512 = 4096 taps
  float mu = 0.3f;       // NLMS step as a fraction of the optimal step
  float delta = 1e-3f;   // level-relative per-bin regularisation
  // Adaptation gate: the filter only adapts while the far-end block is within
  // `adapt_gate_rel` (-40 dB in power) of the recent far-end peak. The
  // cancellation path is unaffected: the echo estimate is always subtracted.
  float adapt_gate_rel = 1e-4f;
  // Temporal smoothing of the per-bin normaliser (0 = instantaneous bin power).
  float norm_smoothing = 0.6f;
  // Geigel-family double-talk detector referenced to the AEC's own echo estimate.
  // Adaptation freezes while the capture/residual is significantly hotter than the
  // echo the filter predicts:
  //   peak   max_mic  > dtd_ratio       * max_echo_estimate
  //   power  resid_pw > dtd_power_ratio * echo_estimate_power
  // Both statistics are measured against the AEC's own prediction for the same
  // block, so they are invariant to the speaker-to-mic gain (a raw far-end
  // reference cannot be used: the DAC level carries no path gain, and a path that
  // does not attenuate would freeze adaptation on every echo-only block).
  // The prediction is trusted only after the filter has explained the capture
  // once, so the first blocks of a stream always adapt. `dtd_max_freeze`
  // force-enables one adaptation block after that many consecutive frozen
  // blocks, so a path change or a stale estimate can never freeze the filter.
  bool dtd = true;
  float dtd_ratio = 1.5f;         // capture peak / predicted echo peak
  float dtd_power_ratio = 0.25f;  // residual power / predicted echo power
  float dtd_silence = 1e-9f;      // echo power below this carries no double-talk evidence
  int dtd_max_freeze = 200;       // blocks (~2.1 s at 512/48k) before a probe update
  int dtd_converge_blocks = 12;   // good echo-model blocks before arming Geigel freeze latch
};

struct AecStats {
  double mic_energy = 0.0;    // sum of mic^2 since reset_stats()
  double err_energy = 0.0;    // sum of (mic - echo)^2 since reset_stats()
  double blocks = 0.0;
  float erle_db = 0.0f;             // last block's echo-return-loss enhancement
  float cumulative_erle_db = 0.0f;  // accumulated 10*log10(mic/err)
  bool double_talk = false;         // last block was classified as double talk
  bool dtd_converged = false;       // Geigel convergence latch is armed
  float echo_rms = 0.0f;            // last block's predicted echo RMS
  float resid_rms = 0.0f;           // last block's post-AEC residual RMS
  double double_talk_blocks = 0.0;  // blocks the adaptation was frozen for
};

// Speaker-to-mic linear echo canceller. `far` is the exact post-gain DAC ring
// buffer (the same samples that leave the speaker), `mic` the raw HAL capture.
class PartitionedBlockAec {
 public:
  void init(const AecConfig& cfg = AecConfig{});
  void reset();          // clears the adaptive filter and the far-end history
  void flush_history();  // clears far-end delay/spectra history while preserving learned filter W
  void reset_stats();    // clears only the ERLE accumulators

  int block() const { return cfg_.block; }
  int partitions() const { return cfg_.partitions; }
  int filter_len() const { return cfg_.block * cfg_.partitions; }

  // Block processing: out[i] = mic[i] - echo_estimate[i]. `out` may alias `mic`
  // or be null. A null `far` is treated as a silent reference.
  void process_block(const float* far, const float* mic, float* out);

  const AecStats& stats() const { return stats_; }
  float erle_db() const { return stats_.erle_db; }
  // Accumulated ERLE since reset_stats(); the per-block figure swings across
  // speech gaps, so this is the number to report.
  double cumulative_erle_db() const;

 private:
  AecConfig cfg_;
  int frame_ = 0;    // 2 * block
  int64_t pos_ = 0;  // block counter
  int freeze_streak_ = 0;
  int converge_blocks_ = 0;     // blocks where echo model achieved >= 13 dB ERLE
  bool dtd_converged_ = false;  // the echo model has explained the capture reliably
  double far_peak_ = 0.0;       // slow-decaying far-end block power peak

  ComplexFft fft_;

  std::vector<float> x_frame_;          // [frame_] last 2*block far samples
  std::vector<float> re_, im_;          // FFT scratch
  std::vector<std::vector<float>> xr_;  // far spectra ring, [partitions][frame_]
  std::vector<std::vector<float>> xi_;
  std::vector<std::vector<float>> wr_;  // adaptive filter partitions
  std::vector<std::vector<float>> wi_;
  std::vector<float> yr_, yi_;          // echo spectrum scratch
  std::vector<float> er_, ei_;          // error spectrum [0_B ; e_B]
  std::vector<float> err_;              // [block] residual (for the gradient)
  std::vector<float> power_;            // [frame_] smoothed per-bin power (sum over partitions)
  std::vector<float> norm_;             // [frame_] per-bin normaliser scratch
  std::vector<float> grad_r_, grad_i_;  // [frame_] pre-scaled error spectrum scratch
  std::vector<float> tmp_r_, tmp_i_;    // [frame_] vDSP partition scratch
  AecStats stats_;
};

}  // namespace fornace_voice
