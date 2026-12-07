#include "duplex/aec.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace fornace_voice {

void PartitionedBlockAec::init(const AecConfig& cfg) {
  if (cfg.block <= 0) throw std::invalid_argument("PartitionedBlockAec: block must be > 0");
  if (cfg.partitions <= 0) {
    throw std::invalid_argument("PartitionedBlockAec: partitions must be > 0");
  }
  cfg_ = cfg;
  frame_ = 2 * cfg_.block;

  fft_.init(static_cast<size_t>(frame_));
  x_frame_.assign(frame_, 0.0f);
  re_.assign(frame_, 0.0f);
  im_.assign(frame_, 0.0f);
  er_.assign(frame_, 0.0f);
  ei_.assign(frame_, 0.0f);
  yr_.assign(frame_, 0.0f);
  yi_.assign(frame_, 0.0f);
  power_.assign(frame_, 0.0f);
  norm_.assign(frame_, 0.0f);
  grad_r_.assign(frame_, 0.0f);
  grad_i_.assign(frame_, 0.0f);
  tmp_r_.assign(frame_, 0.0f);
  tmp_i_.assign(frame_, 0.0f);
  err_.assign(cfg_.block, 0.0f);
  xr_.assign(cfg_.partitions, std::vector<float>(frame_, 0.0f));
  xi_.assign(cfg_.partitions, std::vector<float>(frame_, 0.0f));
  wr_.assign(cfg_.partitions, std::vector<float>(frame_, 0.0f));
  wi_.assign(cfg_.partitions, std::vector<float>(frame_, 0.0f));
  reset();
}

void PartitionedBlockAec::reset() {
  std::fill(x_frame_.begin(), x_frame_.end(), 0.0f);
  for (int p = 0; p < cfg_.partitions; ++p) {
    std::fill(xr_[p].begin(), xr_[p].end(), 0.0f);
    std::fill(xi_[p].begin(), xi_[p].end(), 0.0f);
    std::fill(wr_[p].begin(), wr_[p].end(), 0.0f);
    std::fill(wi_[p].begin(), wi_[p].end(), 0.0f);
  }
  std::fill(err_.begin(), err_.end(), 0.0f);
  std::fill(power_.begin(), power_.end(), 0.0f);
  std::fill(norm_.begin(), norm_.end(), 0.0f);
  far_peak_ = 0.0;
  freeze_streak_ = 0;
  converge_blocks_ = 0;
  dtd_converged_ = false;
  pos_ = 0;
  reset_stats();
}

void PartitionedBlockAec::flush_history() {
  std::fill(x_frame_.begin(), x_frame_.end(), 0.0f);
  for (int p = 0; p < cfg_.partitions; ++p) {
    std::fill(xr_[p].begin(), xr_[p].end(), 0.0f);
    std::fill(xi_[p].begin(), xi_[p].end(), 0.0f);
  }
  std::fill(err_.begin(), err_.end(), 0.0f);
  freeze_streak_ = 0;
  pos_ = 0;
}

void PartitionedBlockAec::reset_stats() { stats_ = AecStats{}; }

double PartitionedBlockAec::cumulative_erle_db() const {
  const double mic = std::max(stats_.mic_energy, 1e-20);
  const double err = std::max(stats_.err_energy, 1e-20);
  return 10.0 * std::log10(mic / err);
}

void PartitionedBlockAec::process_block(const float* far, const float* mic, float* out) {
  const int B = cfg_.block;
  const int N = frame_;
  const int P = cfg_.partitions;

  // 1. Overlap-save far-end frame: [previous block ; current block].
  std::copy(x_frame_.begin() + B, x_frame_.end(), x_frame_.begin());
  if (far != nullptr) {
    std::copy(far, far + B, x_frame_.begin() + B);
  } else {
    std::fill(x_frame_.begin() + B, x_frame_.end(), 0.0f);
  }

  const int64_t cur = pos_ % P;
  std::copy(x_frame_.begin(), x_frame_.end(), re_.begin());
  std::fill(im_.begin(), im_.end(), 0.0f);
  fft_.forward(re_.data(), im_.data());
  std::copy(re_.begin(), re_.end(), xr_[cur].begin());
  std::copy(im_.begin(), im_.end(), xi_[cur].begin());

  // 2. Echo estimate: sum_p W_p * X_{t-p}, valid tail in the last B samples.
#if defined(__APPLE__)
  DSPSplitComplex y_split{yr_.data(), yi_.data()};
  for (int p = 0; p < P; ++p) {
    const int s = static_cast<int>((cur - p + P) % P);
    DSPSplitComplex x_split{xr_[s].data(), xi_[s].data()};
    DSPSplitComplex w_split{wr_[p].data(), wi_[p].data()};
    if (p == 0) {
      vDSP_zvmul(&w_split, 1, &x_split, 1, &y_split, 1, static_cast<vDSP_Length>(N), +1);
    } else {
      vDSP_zvma(&w_split, 1, &x_split, 1, &y_split, 1, &y_split, 1, static_cast<vDSP_Length>(N));
    }
  }
#else
  std::fill(yr_.begin(), yr_.end(), 0.0f);
  std::fill(yi_.begin(), yi_.end(), 0.0f);
  for (int p = 0; p < P; ++p) {
    const int s = static_cast<int>((cur - p + P) % P);
    const float* xrp = xr_[s].data();
    const float* xip = xi_[s].data();
    const float* wrp = wr_[p].data();
    const float* wip = wi_[p].data();
    float* yrp = yr_.data();
    float* yip = yi_.data();
    for (int k = 0; k < N; ++k) {
      const float xr = xrp[k];
      const float xi = xip[k];
      const float wr = wrp[k];
      const float wi = wip[k];
      yrp[k] += wr * xr - wi * xi;
      yip[k] += wr * xi + wi * xr;
    }
  }
#endif
  fft_.inverse(yr_.data(), yi_.data());

  // 3. Residual: out = mic - echo over the current block.
#if defined(__APPLE__)
  vDSP_vsub(yr_.data() + B, 1, mic, 1, err_.data(), 1, static_cast<vDSP_Length>(B));
  if (out != nullptr) {
    std::copy(err_.begin(), err_.end(), out);
  }
  float mic_pow_f = 0.0f, err_pow_f = 0.0f, echo_pow_f = 0.0f;
  float max_mic_f = 0.0f, max_echo_f = 0.0f;
  vDSP_svesq(mic, 1, &mic_pow_f, static_cast<vDSP_Length>(B));
  vDSP_svesq(err_.data(), 1, &err_pow_f, static_cast<vDSP_Length>(B));
  vDSP_svesq(yr_.data() + B, 1, &echo_pow_f, static_cast<vDSP_Length>(B));
  vDSP_maxmgv(mic, 1, &max_mic_f, static_cast<vDSP_Length>(B));
  vDSP_maxmgv(yr_.data() + B, 1, &max_echo_f, static_cast<vDSP_Length>(B));
  const double mic_power = static_cast<double>(mic_pow_f);
  const double err_power = static_cast<double>(err_pow_f);
  const double echo_power = static_cast<double>(echo_pow_f);
  const double max_mic = static_cast<double>(max_mic_f);
  const double max_echo = static_cast<double>(max_echo_f);
#else
  double mic_power = 0.0;
  double err_power = 0.0;
  double echo_power = 0.0;
  double max_mic = 0.0;
  double max_echo = 0.0;
  for (int i = 0; i < B; ++i) {
    const float m = mic[i];
    const float y = yr_[B + i];
    const float e = m - y;
    err_[i] = e;
    if (out != nullptr) out[i] = e;
    mic_power += static_cast<double>(m) * m;
    err_power += static_cast<double>(e) * e;
    echo_power += static_cast<double>(y) * y;
    max_mic = std::max(max_mic, static_cast<double>(std::fabs(m)));
    max_echo = std::max(max_echo, static_cast<double>(std::fabs(y)));
  }
#endif

  // 4. Frequency-domain NLMS update of every partition with the error block
  //    [0_B ; e_B], unconstrained (projecting each partition back onto B taps
  //    destabilises correlated far-end material such as a held note). The
  //    per-bin normaliser is a smoothed sum over partitions plus a
  //    level-relative floor: an instantaneous power estimate blows up the step
  //    inside a spectral null, which makes a naive PBFDAF diverge on strongly
  //    correlated far-end material.
  double far_pow = 0.0;
  if (far != nullptr) {
    for (int i = 0; i < B; ++i) far_pow += static_cast<double>(far[i]) * far[i];
    far_pow /= static_cast<double>(B);
  }
  far_peak_ = std::max(far_pow, far_peak_ * 0.9995);

  // Scale-invariant divergence guard: compare against peak far-end energy (not
  // instantaneous far_pow, which drops during consonant pauses while reverb rings)
  // so normal echo tails never false-reset, while genuine PBFDAF blowup on
  // uncorrelated headphone mics or non-causal jitter is stopped before reaching
  // far-end peak level.
  double effective_err_power = err_power;
  const double far_ref_energy = std::max(far_pow, far_peak_) * static_cast<double>(B);
  const bool diverged = !std::isfinite(err_power) || !std::isfinite(echo_power) ||
                        (far_pow > 1e-12 &&
                         err_power > 25.0 * mic_power &&
                         err_power > 0.5 * far_ref_energy);
  if (diverged) {
    for (int p = 0; p < P; ++p) {
      std::fill(wr_[p].begin(), wr_[p].end(), 0.0f);
      std::fill(wi_[p].begin(), wi_[p].end(), 0.0f);
    }
    std::copy(mic, mic + B, err_.begin());
    if (out != nullptr) {
      std::copy(mic, mic + B, out);
    }
    effective_err_power = mic_power;
    converge_blocks_ = 0;
    dtd_converged_ = false;
    freeze_streak_ = 0;
  }

  // Geigel-family double-talk detector in the cancelled domain. The echo estimate
  // is the only reference that already contains the speaker-to-mic path gain, so
  // "the capture is hotter than the echo can explain" is the gain-invariant form
  // of the classic Geigel peak/power test. Freezing adaptation on those blocks is
  // what keeps near-end speech from de-converging the filter.
  const double echo_pow = diverged ? 0.0 : (echo_power / static_cast<double>(B));
  const double resid_pow = effective_err_power / static_cast<double>(B);
  const bool far_active = far != nullptr && far_pow > 1e-12;
  // The detector only has to protect the blocks that could adapt, so it is
  // evaluated on the same far-end activity as the adaptation gate, plus an
  // absolute floor so near-silent blocks carry no double-talk evidence.
  const double silence = static_cast<double>(cfg_.dtd_silence);
  const bool voiced_block = far_pow > static_cast<double>(cfg_.adapt_gate_rel) * far_peak_ &&
                            echo_pow > silence;
  // Convergence latch: evaluate ONLY on voiced far-end blocks (never decrement on
  // silence/noise-floor gaps). Requiring >= 10 dB linear block ERLE
  // (resid_pow < 0.10 * echo_pow) across dtd_converge_blocks voiced blocks leaves
  // >= 4 dB headroom above dtd_power_ratio (0.25 = 6 dB) while preventing the
  // 13 dB knife-edge starvation on reverberant real human speech.
  if (!dtd_converged_ && far_active && voiced_block && echo_pow > 10.0 * silence) {
    if (resid_pow < 0.10 * echo_pow) {
      ++converge_blocks_;
      if (converge_blocks_ >= std::max(1, cfg_.dtd_converge_blocks)) {
        dtd_converged_ = true;
      }
    } else if (resid_pow > 0.25 * echo_pow && converge_blocks_ > 0) {
      --converge_blocks_;
    }
  }
  bool double_talk = false;
  if (cfg_.dtd && far_active && dtd_converged_ && voiced_block) {
    double_talk = (max_mic > static_cast<double>(cfg_.dtd_ratio) * max_echo) ||
                  (resid_pow > static_cast<double>(cfg_.dtd_power_ratio) * echo_pow);
    if (double_talk) {
      ++freeze_streak_;
      if (cfg_.dtd_max_freeze > 0 && freeze_streak_ > cfg_.dtd_max_freeze) {
        // Divergence probe: one adaptation block after a long frozen run, so a
        // changed echo path or a stale estimate can always recover.
        double_talk = false;
        freeze_streak_ = 0;
      }
    } else {
      freeze_streak_ = 0;
    }
  } else {
    freeze_streak_ = 0;
  }
  stats_.double_talk = double_talk;
  stats_.dtd_converged = dtd_converged_;
  stats_.echo_rms = static_cast<float>(std::sqrt(echo_pow));
  stats_.resid_rms = static_cast<float>(std::sqrt(resid_pow));
  if (double_talk) stats_.double_talk_blocks += 1.0;

  const bool adapt = !diverged && !double_talk && far_pow > 1e-12 &&
                     far_pow > static_cast<double>(cfg_.adapt_gate_rel) * far_peak_;

  if (adapt) {
    // Only run the error FFT when weights will actually update; during silence
    // and double-talk freezes this avoids an unused N-point FFT every block.
    std::fill(er_.begin(), er_.begin() + B, 0.0f);
    std::copy(err_.begin(), err_.end(), er_.begin() + B);
    std::fill(ei_.begin(), ei_.end(), 0.0f);
    fft_.forward(er_.data(), ei_.data());

    // Per-bin power summed over the partition delay line, then smoothed in time.
    // Clamp denominator >= instantaneous norm_[k] so transient speech onsets after
    // reset() never divide step_mu by (1 - alpha) * norm_[k] and destabilize PBFDAF.
    const float step_mu = dtd_converged_ ? cfg_.mu : std::min(0.45f, 1.5f * cfg_.mu);
#if defined(__APPLE__)
    std::fill(norm_.begin(), norm_.end(), 0.0f);
    for (int p = 0; p < P; ++p) {
      const int s = static_cast<int>((cur - p + P) % P);
      DSPSplitComplex x_split{xr_[s].data(), xi_[s].data()};
      vDSP_zvmags(&x_split, 1, tmp_r_.data(), 1, static_cast<vDSP_Length>(N));
      vDSP_vadd(norm_.data(), 1, tmp_r_.data(), 1, norm_.data(), 1, static_cast<vDSP_Length>(N));
    }
    float sum_norm = 0.0f;
    vDSP_sve(norm_.data(), 1, &sum_norm, static_cast<vDSP_Length>(N));
    const float floor_level = static_cast<float>(cfg_.delta * (static_cast<double>(sum_norm) / static_cast<double>(N))) + 1e-12f;
    const float alpha = cfg_.norm_smoothing;
    const float one_minus_alpha = 1.0f - alpha;
    for (int k = 0; k < N; ++k) {
      const float smoothed = alpha * power_[k] + one_minus_alpha * norm_[k];
      power_[k] = smoothed;
      const float denom = std::max(std::max(smoothed, norm_[k]), floor_level);
      const float g = step_mu / denom;
      grad_r_[k] = g * er_[k];
      grad_i_[k] = g * ei_[k];
    }
    DSPSplitComplex ge_split{grad_r_.data(), grad_i_.data()};
    DSPSplitComplex tmp_split{tmp_r_.data(), tmp_i_.data()};
    for (int p = 0; p < P; ++p) {
      const int s = static_cast<int>((cur - p + P) % P);
      DSPSplitComplex x_split{xr_[s].data(), xi_[s].data()};
      DSPSplitComplex w_split{wr_[p].data(), wi_[p].data()};
      // W_p += conj(X_s) * (step_mu * E / norm)
      vDSP_zvmul(&x_split, 1, &ge_split, 1, &tmp_split, 1, static_cast<vDSP_Length>(N), -1);
      vDSP_zvadd(&w_split, 1, &tmp_split, 1, &w_split, 1, static_cast<vDSP_Length>(N));
    }
#else
    std::fill(norm_.begin(), norm_.end(), 0.0f);
    double level = 0.0;
    for (int p = 0; p < P; ++p) {
      const int s = static_cast<int>((cur - p + P) % P);
      const float* xrp = xr_[s].data();
      const float* xip = xi_[s].data();
      float* pr = norm_.data();
      for (int k = 0; k < N; ++k) {
        const float v = xrp[k] * xrp[k] + xip[k] * xip[k];
        pr[k] += v;
        level += v;
      }
    }
    level /= static_cast<double>(N);
    const float floor_level = static_cast<float>(cfg_.delta * level) + 1e-12f;
    for (int k = 0; k < N; ++k) {
      const float smoothed = cfg_.norm_smoothing * power_[k] + (1.0f - cfg_.norm_smoothing) * norm_[k];
      power_[k] = smoothed;
      const float g = step_mu / std::max(std::max(smoothed, norm_[k]), floor_level);
      grad_r_[k] = g * er_[k];
      grad_i_[k] = g * ei_[k];
    }
    for (int p = 0; p < P; ++p) {
      const int s = static_cast<int>((cur - p + P) % P);
      const float* xrp = xr_[s].data();
      const float* xip = xi_[s].data();
      float* wrp = wr_[p].data();
      float* wip = wi_[p].data();
      const float* gr = grad_r_.data();
      const float* gi = grad_i_.data();
      for (int k = 0; k < N; ++k) {
        const float xr = xrp[k];
        const float xi = xip[k];
        wrp[k] += xr * gr[k] + xi * gi[k];
        wip[k] += xr * gi[k] - xi * gr[k];
      }
    }
#endif
    // Soft round-robin causal alias damping (1 partition/block): gently leaks
    // circular-convolution tail energy in [B..2B-1] without hard-projecting the
    // frequency-preconditioned NLMS step (hard projection P*D^-1 loses positive-
    // definiteness on resonant formants, while damped leakage removes aliasing
    // for +10 dB multi-partition ERLE and keeps resonant speech/tones >28 dB).
    const int pc = static_cast<int>(cur);
    fft_.inverse(wr_[pc].data(), wi_[pc].data());
    constexpr float kAliasTailDecay = 0.5f;
    for (int i = B; i < N; ++i) {
      wr_[pc][i] *= kAliasTailDecay;
    }
    std::fill(wi_[pc].begin(), wi_[pc].end(), 0.0f);
    fft_.forward(wr_[pc].data(), wi_[pc].data());
  }
  pos_ += 1;

  stats_.mic_energy += mic_power;
  stats_.err_energy += effective_err_power;
  stats_.blocks += 1.0;
  stats_.erle_db = 10.0f * static_cast<float>(
                                std::log10((mic_power + 1e-20) / (effective_err_power + 1e-20)));
  stats_.cumulative_erle_db = static_cast<float>(cumulative_erle_db());
}

}  // namespace fornace_voice
