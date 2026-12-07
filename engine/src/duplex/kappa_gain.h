// Acoustic condition kappa_t of the user tick and the output gain of the
// decoded voice.
#pragma once

#include <array>
#include <cstddef>

namespace fornace_voice {

// kappa_t: the duplex trainer's kappa_series (fornace-voice-duplex duplex_dsp.py) of one
// 80 ms tick at 44.1 kHz, the samples the encoder turns into u_t. E_kappa reads
// it raw: the checkpoint's kappa_mean/kappa_std only normalise the trainer's
// kappa_hat regression target, which the engine does not read.
struct AcousticCondition {
  float log_rms_dbfs = -90.0f;  // 20 log10(rms), [-90, 0]
  float crest_db = 0.0f;        // 20 log10(peak / rms), [0, 40]
  float band_snr_db = 0.0f;     // Hann-windowed spectrum, E[300, 3400) / E[6, 12) kHz in dB, [-40, 60]
  float drr_proxy_db = 0.0f;    // rms dB of the first 30 ms minus the next 30 ms, [-20, 20]

  // `pcm` holds kTickSamples samples at 44.1 kHz.
  void compute(const float* pcm);
  std::array<float, 4> as_array() const {
    return {log_rms_dbfs, crest_db, band_snr_db, drr_proxy_db};
  }
};

// Output gain of the decoded voice: tracks the v_t dBFS head output with a
// 40 ms 1-pole and ramps to zero over 25 ms when the vocal-act head says
// SILENT, so whisper-to-shout changes and the silence gate never click.
class OutputGainStage {
 public:
  void init(int sample_rate = 44100, float smoothing_tau_ms = 40.0f, float ramp_ms = 25.0f);
  void reset();

  // Per 80 ms tick: `target_db` is v_t, `silent` forces a ramp to 0.
  void update(float target_db, bool silent);
  // Applies the current envelope to n samples in place (44.1 kHz).
  void apply(float* pcm, size_t n);

 private:
  int sr_ = 44100;
  float tick_ms_ = 80.0f;
  float tau_ms_ = 40.0f;
  int ramp_len_ = 0;
  float gain_ = 1.0f;
  float ramp_from_ = 1.0f;
  int ramp_pos_ = 0;
};

}  // namespace fornace_voice
