#include "duplex/haru_bridge.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/util.h"
#include "duplex/fft.h"

namespace fornace_voice {
namespace {

constexpr size_t kMaxWirePayloadBytes = 4u * 1024u * 1024u;  // 4 MiB hard cap
constexpr float kFarActiveThreshRms = 1e-3f;                 // -60 dBFS

float rms_of(const float* x, size_t n) {
  if (!x || n == 0) return 0.0f;
  double e = 0.0;
  for (size_t i = 0; i < n; ++i) e += static_cast<double>(x[i]) * x[i];
  return static_cast<float>(std::sqrt(e / static_cast<double>(n)));
}

float to_dbfs(float rms) {
  return static_cast<float>(20.0 * std::log10(static_cast<double>(rms) + 1e-12));
}

bool contains_laugh_marker(const std::string& s) {
  std::string low;
  low.reserve(s.size());
  for (unsigned char c : s) {
    low.push_back(c < 128 ? static_cast<char>(std::tolower(c)) : static_cast<char>(c));
  }
  // Covers all 8 fornace-voice languages (en, it, es, fr, de, ja, ko, zh).
  static const char* kMarkers[] = {
      "[laugh", "<laugh", "haha", "ahah", "jaja", "hihi",
      "\xe7\xac\x91",          // 笑 (ja/zh)
      "\xe3\x85\x8b\xe3\x85\x8b",  // ㅋㅋ (ko)
      "\xe3\x85\x8e\xe3\x85\x8e",  // ㅎㅎ (ko)
      "\xe5\x93\x88\xe5\x93\x88",  // 哈哈 (zh)
      "\xe5\x91\xb5\xe5\x91\xb5",  // 呵呵 (zh)
  };
  for (const char* m : kMarkers) {
    if (low.find(m) != std::string::npos) return true;
  }
  return false;
}

void configure_unix_socket(int fd) {
#ifdef SO_NOSIGPIPE
  int one = 1;
  (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  // macOS defaults AF_UNIX SO_SNDBUF/SO_RCVBUF to 8 KiB, smaller than a single
  // 25.6 KiB Haru 0x11 FRAME. Raise to 256 KiB to avoid bidirectional deadlock.
  int buf_sz = 262144;
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

}  // namespace

void encode_haru_frame_header(uint8_t msg_type, uint32_t payload_bytes, bool big_endian,
                              uint8_t out_header[5]) {
  out_header[0] = msg_type;
  if (big_endian) {
    out_header[1] = static_cast<uint8_t>((payload_bytes >> 24) & 0xFFu);
    out_header[2] = static_cast<uint8_t>((payload_bytes >> 16) & 0xFFu);
    out_header[3] = static_cast<uint8_t>((payload_bytes >> 8) & 0xFFu);
    out_header[4] = static_cast<uint8_t>(payload_bytes & 0xFFu);
  } else {
    out_header[1] = static_cast<uint8_t>(payload_bytes & 0xFFu);
    out_header[2] = static_cast<uint8_t>((payload_bytes >> 8) & 0xFFu);
    out_header[3] = static_cast<uint8_t>((payload_bytes >> 16) & 0xFFu);
    out_header[4] = static_cast<uint8_t>((payload_bytes >> 24) & 0xFFu);
  }
}

void decode_haru_frame_header(const uint8_t header[5], bool big_endian,
                              uint8_t& msg_type, uint32_t& payload_bytes) {
  msg_type = header[0];
  if (big_endian) {
    payload_bytes = (static_cast<uint32_t>(header[1]) << 24) |
                    (static_cast<uint32_t>(header[2]) << 16) |
                    (static_cast<uint32_t>(header[3]) << 8) |
                    static_cast<uint32_t>(header[4]);
  } else {
    payload_bytes = static_cast<uint32_t>(header[1]) |
                    (static_cast<uint32_t>(header[2]) << 8) |
                    (static_cast<uint32_t>(header[3]) << 16) |
                    (static_cast<uint32_t>(header[4]) << 24);
  }
}

HaruAecBridge::~HaruAecBridge() { disconnect(); }

void HaruAecBridge::init(const HaruBridgeConfig& cfg) {
  if (cfg.sample_rate <= 0 || cfg.output_sample_rate <= 0) {
    throw std::invalid_argument("HaruAecBridge: sample rates must be > 0");
  }
  if (cfg.aec_block <= 0 || cfg.aec_partitions <= 0) {
    throw std::invalid_argument("HaruAecBridge: invalid AEC block/partitions");
  }
  if (cfg.far_delay_samples < 0 || cfg.far_delay_samples > cfg.sample_rate / 2) {
    throw std::invalid_argument("HaruAecBridge: far_delay_samples out of range [0, sample_rate/2]");
  }
  cfg_ = cfg;

  AecConfig ac;
  ac.block = cfg_.aec_block;
  ac.partitions = cfg_.aec_partitions;
  ac.dtd_converge_blocks = 8;
  aec_.init(ac);

  need_resample_ = (cfg_.output_sample_rate != cfg_.sample_rate);
  if (need_resample_) {
    resampler_.init(cfg_.sample_rate, cfg_.output_sample_rate, 64);
  }

  // Up to 4 seconds of paced far-end playback reference.
  far_ring_.assign(static_cast<size_t>(cfg_.sample_rate) * 4u, 0.0f);
  // Up to 500 ms bulk-delay ring.
  delay_line_.assign(static_cast<size_t>(cfg_.sample_rate / 2) + 1u, 0.0f);
  grain_far_delayed_.assign(static_cast<size_t>(cfg_.aec_block), 0.0f);
  grain_clean_.assign(static_cast<size_t>(cfg_.aec_block), 0.0f);
  mic_fifo_.reserve(static_cast<size_t>(cfg_.sample_rate));
  far_fifo_.reserve(static_cast<size_t>(cfg_.sample_rate));
  clean_48k_scratch_.reserve(static_cast<size_t>(cfg_.sample_rate));

  nlp_floor_lin_ = std::pow(10.0f, std::clamp(cfg_.residual_nlp_floor_db, -60.0f, 0.0f) / 20.0f);
  initialized_ = true;
  reset();
}

void HaruAecBridge::reset() {
  if (!initialized_) return;
  aec_.reset();
  if (need_resample_) resampler_.reset();
  mic_fifo_.clear();
  far_fifo_.clear();
  std::fill(far_ring_.begin(), far_ring_.end(), 0.0f);
  far_ring_head_ = 0;
  far_ring_size_ = 0;
  std::fill(delay_line_.begin(), delay_line_.end(), 0.0f);
  delay_pos_ = 0;
  active_delay_ = cfg_.far_delay_samples;
  est_far_.clear();
  est_mic_.clear();
  est_active_samples_ = 0;
  est_attempts_ = 0;
  delay_estimated_ = !cfg_.auto_delay_estimate || cfg_.far_delay_samples > 0;
  nlp_gain_ = 1.0f;
  dt_streak_ = 0;
  far_active_hangover_ = 0;
  laugh_hangover_ = 0;
  stats_ = HaruBridgeStats{};
  stats_.estimated_delay_samples = active_delay_;
}

void HaruAecBridge::flush_stream() {
  if (!initialized_) return;
  mic_fifo_.clear();
  far_fifo_.clear();
  std::fill(delay_line_.begin(), delay_line_.end(), 0.0f);
  delay_pos_ = 0;
  aec_.flush_history();
  est_far_.clear();
  est_mic_.clear();
  est_active_samples_ = 0;
  nlp_gain_ = 1.0f;
  dt_streak_ = 0;
  far_active_hangover_ = 0;
  laugh_hangover_ = 0;
  stats_.double_talk = false;
  stats_.barge_in_triggered = false;
  stats_.state = FV_DUPLEX_STATE_LISTENING;
}

void HaruAecBridge::connect_unix(const std::string& sock_path) {
  disconnect();
  if (sock_path.empty()) throw std::invalid_argument("HaruAecBridge: empty unix socket path");
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    throw std::invalid_argument("HaruAecBridge: unix socket path too long");
  }
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("HaruAecBridge: socket() failed: ") + std::strerror(errno));
  }
  configure_unix_socket(fd);
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int e = errno;
    ::close(fd);
    throw std::runtime_error("HaruAecBridge: connect(" + sock_path + ") failed: " + std::strerror(e));
  }
  sock_fd_ = fd;
}

void HaruAecBridge::attach_fd(int fd) {
  disconnect();
  if (fd < 0) throw std::invalid_argument("HaruAecBridge: invalid fd");
  configure_unix_socket(fd);
  sock_fd_ = fd;
}

void HaruAecBridge::disconnect() {
  if (sock_fd_ >= 0) {
    ::close(sock_fd_);
    sock_fd_ = -1;
  }
}

void HaruAecBridge::push_far_reference(const float* far_48k, size_t n_samples) {
  if (!initialized_) throw std::logic_error("HaruAecBridge::push_far_reference before init");
  if (!far_48k || n_samples == 0) return;
  const size_t cap = far_ring_.size();
  for (size_t i = 0; i < n_samples; ++i) {
    if (far_ring_size_ == cap) {
      far_ring_head_ = (far_ring_head_ + 1) % cap;
      --far_ring_size_;
    }
    const size_t tail = (far_ring_head_ + far_ring_size_) % cap;
    far_ring_[tail] = far_48k[i];
    ++far_ring_size_;
  }
}

size_t HaruAecBridge::far_reference_available() const { return far_ring_size_; }

void HaruAecBridge::pop_far_ring(float* dst, size_t n) {
  const size_t cap = far_ring_.size();
  const size_t take = std::min(n, far_ring_size_);
  for (size_t i = 0; i < take; ++i) {
    dst[i] = far_ring_[(far_ring_head_ + i) % cap];
  }
  far_ring_head_ = (far_ring_head_ + take) % cap;
  far_ring_size_ -= take;
  if (take < n) {
    std::memset(dst + take, 0, sizeof(float) * (n - take));
  }
}

void HaruAecBridge::apply_delay_line(const float* in, float* out, size_t n) {
  // Always record incoming far-end samples into the circular delay buffer even
  // when active_delay_ == 0 so switching to an estimated bulk delay mid-stream
  // reads the exact unbroken past history with zero startup gap or NLMS spike.
  const size_t cap = delay_line_.size();
  const size_t d = (active_delay_ > 0)
                       ? std::min<size_t>(static_cast<size_t>(active_delay_), cap - 1u)
                       : 0u;
  for (size_t i = 0; i < n; ++i) {
    delay_line_[delay_pos_] = in[i];
    if (d == 0u) {
      out[i] = in[i];
    } else {
      const size_t read_pos = (delay_pos_ + cap - d) % cap;
      out[i] = delay_line_[read_pos];
    }
    delay_pos_ = (delay_pos_ + 1u) % cap;
  }
}

int HaruAecBridge::estimate_bulk_delay(const float* far, const float* mic, size_t n, int max_lag) {
  if (!far || !mic || n < 64 || max_lag <= 0) return 0;
  // GCC-PHAT (Generalized Cross-Correlation with Phase Transform):
  // Whitening the cross-power spectrum Y(f)*conj(X(f)) / (|Y*conj(X)| + floor)
  // removes speech pitch periodicity and formant coloration so the true direct
  // acoustic arrival stands out as a sharp peak at lag d (mic[t] ~= far[t - d]).
  const size_t fft_n = next_pow2(2u * n);
  ComplexFft fft;
  fft.init(fft_n);

  std::vector<float> xr(fft_n, 0.0f), xi(fft_n, 0.0f);
  std::vector<float> yr(fft_n, 0.0f), yi(fft_n, 0.0f);
  constexpr double kPi = 3.14159265358979323846;
  for (size_t i = 0; i < n; ++i) {
    const float w = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / (n - 1)));
    xr[i] = far[i] * w;
    yr[i] = mic[i] * w;
  }
  fft.forward(xr.data(), xi.data());
  fft.forward(yr.data(), yi.data());

  // Cross-spectrum G = Y * conj(X), track mean magnitude for noise-bin floor.
  std::vector<float> gr(fft_n, 0.0f), gi(fft_n, 0.0f);
  double mag_sum = 0.0;
  for (size_t k = 0; k < fft_n; ++k) {
    const float r = yr[k] * xr[k] + yi[k] * xi[k];
    const float im = yi[k] * xr[k] - yr[k] * xi[k];
    gr[k] = r;
    gi[k] = im;
    mag_sum += std::sqrt(static_cast<double>(r) * r + static_cast<double>(im) * im);
  }
  const float floor_mag = static_cast<float>((mag_sum / static_cast<double>(fft_n)) * 1e-3) + 1e-12f;
  for (size_t k = 0; k < fft_n; ++k) {
    const float mag = std::sqrt(gr[k] * gr[k] + gi[k] * gi[k]) + floor_mag;
    gr[k] /= mag;
    gi[k] /= mag;
  }
  fft.inverse(gr.data(), gi.data());

  const int lim = std::min<int>(max_lag, static_cast<int>(n - 1));
  double best_val = -1.0;
  double energy = 0.0;
  int best_lag = 0;
  for (int lag = 0; lag <= lim; ++lag) {
    const double v = std::fabs(static_cast<double>(gr[static_cast<size_t>(lag)]));
    energy += v * v;
    if (v > best_val) {
      best_val = v;
      best_lag = lag;
    }
  }
  const double rms = std::sqrt(energy / static_cast<double>(lim + 1)) + 1e-18;
  // Require peak-to-RMS prominence >= 4.0 so uncorrelated noise or simultaneous
  // double-talk does not lock a bogus delay; return -1 to signal retry.
  return (best_val / rms >= 4.0) ? best_lag : -1;
}

void HaruAecBridge::process_grain(const float* far_grain, const float* mic_grain,
                                  float* clean_grain) {
  const size_t B = static_cast<size_t>(cfg_.aec_block);

  if (!delay_estimated_) {
    const float f_rms = rms_of(far_grain, B);
    const bool far_on = f_rms > kFarActiveThreshRms;
    // Record a strictly contiguous time window once far-end onset begins so natural
    // inter-syllable silent gaps never splice non-contiguous grains into GCC-PHAT
    // or the PBFDAF warm-start loop.
    if (far_on || !est_far_.empty()) {
      est_far_.insert(est_far_.end(), far_grain, far_grain + B);
      est_mic_.insert(est_mic_.end(), mic_grain, mic_grain + B);
      if (far_on) est_active_samples_ += B;

      const size_t target_active = static_cast<size_t>(cfg_.sample_rate / 4);  // 250 ms active speech
      const size_t max_window = static_cast<size_t>(cfg_.sample_rate);         // 1.0 s contiguous cap
      if (est_active_samples_ >= target_active) {
        const int max_lag = std::min<int>(cfg_.sample_rate / 5,
                                          static_cast<int>(delay_line_.size() - 1));
        const int lag = estimate_bulk_delay(est_far_.data(), est_mic_.data(),
                                            est_far_.size(), max_lag);
        if (lag >= 0) {
          // Leave 256 samples (~5.3 ms @ 48 kHz) of causal pre-cursor margin so the
          // adaptive filter always sees the direct path + early reflections causally
          // inside partition 0 (overestimating by even 1 sample kills causal ERLE).
          active_delay_ = std::max(0, lag - 256);
          stats_.estimated_delay_samples = active_delay_;
          delay_estimated_ = true;
          aec_.reset();
          dt_streak_ = 0;
          // Warm-start the PBFDAF filter on prior grains in the contiguous
          // delay-estimation window, aligned backwards from warm_end so the final
          // warm-start block ends at the exact sample index where the live grain
          // below begins (zero phase jump in the overlap-save delay line).
          const size_t warm_delay = static_cast<size_t>(active_delay_);
          const size_t warm_end = (est_far_.size() > B) ? (est_far_.size() - B) : 0;
          const size_t n_warm = (warm_end > warm_delay) ? ((warm_end - warm_delay) / B) : 0;
          const size_t first_off = warm_end - n_warm * B;
          for (size_t off = first_off; off < warm_end; off += B) {
            aec_.process_block(est_far_.data() + (off - warm_delay), est_mic_.data() + off, nullptr);
          }
          aec_.reset_stats();
        } else {
          // Low GCC-PHAT prominence (e.g., initial double-talk or headphones): retry
          // on subsequent clean windows before settling at 0 delay.
          ++est_attempts_;
          if (est_attempts_ >= 4) {
            active_delay_ = 0;
            stats_.estimated_delay_samples = 0;
            delay_estimated_ = true;
          }
        }
        est_far_.clear();
        est_mic_.clear();
        est_active_samples_ = 0;
      } else if (est_far_.size() >= max_window) {
        est_far_.clear();
        est_mic_.clear();
        est_active_samples_ = 0;
      }
    }
  }

  apply_delay_line(far_grain, grain_far_delayed_.data(), B);
  aec_.process_block(grain_far_delayed_.data(), mic_grain, clean_grain);

  const float far_rms = rms_of(grain_far_delayed_.data(), B);
  const float mic_rms = rms_of(mic_grain, B);
  const float clean_rms = rms_of(clean_grain, B);
  const bool far_active = far_rms > kFarActiveThreshRms;
  if (far_active) {
    far_active_hangover_ = 8;  // ~85 ms reverb tail hangover
  } else if (far_active_hangover_ > 0) {
    --far_active_hangover_;
  }
  const bool far_window = far_active || far_active_hangover_ > 0;
  const auto& aec_st = aec_.stats();
  const bool aec_dt = aec_st.double_talk;

  // Near-end speech override for hangover / soft-far-end consonant gaps where
  // aec_.stats().double_talk is false (below adapt_gate_rel or during hangover),
  // whenever post-AEC residual is loud speech well above the predicted echo.
  constexpr float kNearEndFloorRms = 0.015f;  // ~-36.5 dBFS near-end speech onset
  // Only evaluate the echo-estimate comparison once the AEC has converged
  // (before convergence echo_rms starts near 0 and would false-fire on pure echo).
  const bool hangover_near_end =
      aec_st.dtd_converged && far_window && !aec_dt && clean_rms > kNearEndFloorRms &&
      clean_rms > 1.5f * aec_st.echo_rms;
  const bool dt = aec_dt || hangover_near_end;
  // Separate AEC adaptation freeze (dt, sensitive even during soft troughs)
  // from audible barge-in/backchannel detection (requires post-AEC residual
  // above near-end speech floor so -45 dBFS inter-syllable echo troughs never
  // false-trigger BARGE_IN_YIELD).
  const bool barge_dt = dt && (clean_rms > kNearEndFloorRms);

  if (far_window && barge_dt) {
    ++dt_streak_;
  } else if (!far_window) {
    dt_streak_ = 0;
  } else if (dt_streak_ > 0) {
    --dt_streak_;
  }

  // Smooth residual NLP: only attenuates residual speaker nonlinearity when the
  // linear AEC is converged (or actively cancelling >= 6 dB), far-end is active,
  // AND neither Geigel double-talk nor near-end speech override is active.
  // Never mutes an unconverged barge-in or a hangover-window interruption.
  if (cfg_.enable_residual_nlp) {
    const bool linear_cancelling = aec_st.dtd_converged || (clean_rms < 0.65f * mic_rms);
    const float target_gain = (far_window && !dt && linear_cancelling) ? nlp_floor_lin_ : 1.0f;
    const float attack = (target_gain > nlp_gain_) ? 0.65f : 0.18f;
    for (size_t i = 0; i < B; ++i) {
      nlp_gain_ += attack * (target_gain - nlp_gain_);
      clean_grain[i] *= nlp_gain_;
    }
  }

  // Duplex state tag (honoring fornace-voice-duplex 4x backchannel yield guard: brief
  // overlap stays BACKCHANNEL; sustained double-talk yields the floor).
  if (laugh_hangover_ > 0) {
    --laugh_hangover_;
    stats_.state = FV_DUPLEX_STATE_LAUGH;
  } else if (far_window && dt_streak_ >= cfg_.barge_in_confirm_grains) {
    stats_.state = FV_DUPLEX_STATE_BARGE_IN_YIELD;
    stats_.barge_in_triggered = true;
  } else if (far_window && dt_streak_ >= cfg_.backchannel_min_grains) {
    stats_.state = FV_DUPLEX_STATE_BACKCHANNEL;
  } else if (far_window) {
    stats_.state = FV_DUPLEX_STATE_SPEAKING;
  } else {
    stats_.state = FV_DUPLEX_STATE_LISTENING;
  }

  stats_.aec_erle_db = aec_.cumulative_erle_db();
  stats_.block_erle_db = aec_.erle_db();
  stats_.residual_rms_dbfs = to_dbfs(rms_of(clean_grain, B));
  stats_.far_rms_dbfs = to_dbfs(far_rms);
  stats_.double_talk = dt;
}

void HaruAecBridge::process_mic(const float* mic_48k, const float* far_48k, size_t n_in,
                                std::vector<float>& clean_out) {
  if (!initialized_) throw std::logic_error("HaruAecBridge::process_mic before init");
  if (!mic_48k && n_in > 0) throw std::invalid_argument("HaruAecBridge: null mic buffer");
  clean_out.clear();
  stats_.barge_in_triggered = false;
  if (n_in == 0) return;

  const size_t old_sz = mic_fifo_.size();
  mic_fifo_.resize(old_sz + n_in);
  far_fifo_.resize(old_sz + n_in);
  std::memcpy(mic_fifo_.data() + old_sz, mic_48k, sizeof(float) * n_in);
  if (far_48k != nullptr) {
    std::memcpy(far_fifo_.data() + old_sz, far_48k, sizeof(float) * n_in);
  } else {
    pop_far_ring(far_fifo_.data() + old_sz, n_in);
  }

  const size_t B = static_cast<size_t>(cfg_.aec_block);
  clean_48k_scratch_.clear();
  size_t consumed = 0;
  while (mic_fifo_.size() - consumed >= B) {
    process_grain(far_fifo_.data() + consumed, mic_fifo_.data() + consumed, grain_clean_.data());
    clean_48k_scratch_.insert(clean_48k_scratch_.end(), grain_clean_.begin(), grain_clean_.end());
    consumed += B;
  }
  if (consumed > 0) {
    const size_t left = mic_fifo_.size() - consumed;
    if (left > 0) {
      std::memmove(mic_fifo_.data(), mic_fifo_.data() + consumed, sizeof(float) * left);
      std::memmove(far_fifo_.data(), far_fifo_.data() + consumed, sizeof(float) * left);
    }
    mic_fifo_.resize(left);
    far_fifo_.resize(left);
  }

  if (clean_48k_scratch_.empty()) return;

  if (need_resample_) {
    resampler_.process(clean_48k_scratch_.data(), clean_48k_scratch_.size(), clean_out);
  } else {
    clean_out.assign(clean_48k_scratch_.begin(), clean_48k_scratch_.end());
  }

  if (sock_fd_ >= 0 && !clean_out.empty()) {
    send_frame(static_cast<uint8_t>(FV_HARU_MSG_AUDIO), clean_out.data(),
               clean_out.size() * sizeof(float));
  }
}

bool HaruAecBridge::write_all(int fd, const uint8_t* data, size_t len) {
  using Clock = std::chrono::steady_clock;
  const auto deadline = Clock::now() + std::chrono::milliseconds(2000);
  size_t off = 0;
  while (off < len) {
    const auto now = Clock::now();
    if (now >= deadline) return false;
    const int wait_ms = std::max(
        1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                                .count()));
    pollfd pfd{fd, POLLOUT, 0};
    const int prc = ::poll(&pfd, 1, wait_ms);
    if (prc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool HaruAecBridge::read_exact(int fd, uint8_t* data, size_t len) {
  using Clock = std::chrono::steady_clock;
  const auto deadline = Clock::now() + std::chrono::milliseconds(2000);
  size_t off = 0;
  while (off < len) {
    const auto now = Clock::now();
    if (now >= deadline) return false;
    const int wait_ms = std::max(
        1, static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
                                .count()));
    pollfd pfd{fd, POLLIN, 0};
    const int prc = ::poll(&pfd, 1, wait_ms);
    if (prc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
    const ssize_t n = ::read(fd, data + off, len - off);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

void HaruAecBridge::send_frame(uint8_t msg_type, const void* payload, size_t payload_bytes) {
  if (sock_fd_ < 0) throw std::logic_error("HaruAecBridge::send_frame: socket not connected");
  if (payload_bytes > kMaxWirePayloadBytes) {
    throw std::invalid_argument("HaruAecBridge::send_frame: payload exceeds 4 MiB limit");
  }
  uint8_t hdr[5];
  encode_haru_frame_header(msg_type, static_cast<uint32_t>(payload_bytes),
                           cfg_.wire_big_endian, hdr);
  if (!write_all(sock_fd_, hdr, sizeof(hdr))) {
    throw std::runtime_error(std::string("HaruAecBridge: header write failed: ") +
                             std::strerror(errno));
  }
  if (payload_bytes > 0 &&
      !write_all(sock_fd_, static_cast<const uint8_t*>(payload), payload_bytes)) {
    throw std::runtime_error(std::string("HaruAecBridge: payload write failed: ") +
                             std::strerror(errno));
  }
  ++stats_.frames_sent;
}

void HaruAecBridge::send_text_injection(const std::string& utf8_text) {
  send_frame(static_cast<uint8_t>(FV_HARU_MSG_INJECT_TEXT), utf8_text.data(), utf8_text.size());
}

void HaruAecBridge::send_control(const std::string& json_payload) {
  send_frame(static_cast<uint8_t>(FV_HARU_MSG_CONTROL), json_payload.data(), json_payload.size());
}

bool HaruAecBridge::poll_incoming(int timeout_ms, uint8_t& msg_type,
                                  std::vector<uint8_t>& payload) {
  if (sock_fd_ < 0) throw std::logic_error("HaruAecBridge::poll_incoming: socket not connected");
  pollfd pfd{};
  pfd.fd = sock_fd_;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, timeout_ms);
  if (rc < 0) {
    if (errno == EINTR) return false;
    throw std::runtime_error(std::string("HaruAecBridge: poll failed: ") + std::strerror(errno));
  }
  if (rc == 0) return false;
  if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
    throw std::runtime_error("HaruAecBridge: socket error on poll");
  }
  uint8_t hdr[5];
  if (!read_exact(sock_fd_, hdr, sizeof(hdr))) {
    throw std::runtime_error("HaruAecBridge: peer closed connection while reading header");
  }
  uint32_t len = 0;
  decode_haru_frame_header(hdr, cfg_.wire_big_endian, msg_type, len);
  if (len > kMaxWirePayloadBytes) {
    throw std::runtime_error("HaruAecBridge: incoming frame exceeds 4 MiB safety limit");
  }
  payload.resize(len);
  if (len > 0 && !read_exact(sock_fd_, payload.data(), len)) {
    throw std::runtime_error("HaruAecBridge: peer closed connection while reading payload");
  }
  ++stats_.frames_received;

  if (msg_type == static_cast<uint8_t>(FV_HARU_MSG_FRAME)) {
    if ((len % sizeof(float)) != 0) {
      throw std::runtime_error("HaruAecBridge: 0x11 FRAME payload length is not a multiple of 4 bytes");
    }
    push_far_reference(reinterpret_cast<const float*>(payload.data()), len / sizeof(float));
  } else if (msg_type == static_cast<uint8_t>(FV_HARU_MSG_TEXT)) {
    observe_haru_text(std::string(reinterpret_cast<const char*>(payload.data()), len));
  }
  return true;
}

void HaruAecBridge::observe_haru_text(const std::string& utf8_text) {
  if (contains_laugh_marker(utf8_text)) {
    laugh_hangover_ = 25;  // ~267 ms laugh window
    stats_.state = FV_DUPLEX_STATE_LAUGH;
  }
}

}  // namespace fornace_voice

// ---------------------------------------------------------------------------
// C99 ABI wrapper
// ---------------------------------------------------------------------------

struct fv_haru_bridge {
  fornace_voice::HaruAecBridge impl;
  std::vector<float> clean_scratch;
  std::vector<uint8_t> rx_scratch;
};

static void copy_stats(const fornace_voice::HaruBridgeStats& s, fv_haru_stats_t* out) {
  if (!out) return;
  out->aec_erle_db = s.aec_erle_db;
  out->block_erle_db = s.block_erle_db;
  out->residual_rms_dbfs = s.residual_rms_dbfs;
  out->far_rms_dbfs = s.far_rms_dbfs;
  out->double_talk = s.double_talk ? 1 : 0;
  out->barge_in_triggered = s.barge_in_triggered ? 1 : 0;
  out->estimated_delay_samples = s.estimated_delay_samples;
  out->state = s.state;
  out->frames_sent = s.frames_sent;
  out->frames_received = s.frames_received;
}

extern "C" fv_haru_config_t fv_haru_config_default(void) {
  const fornace_voice::HaruBridgeConfig d;
  fv_haru_config_t c{};
  c.sample_rate = d.sample_rate;
  c.output_sample_rate = d.output_sample_rate;
  c.aec_block = d.aec_block;
  c.aec_partitions = d.aec_partitions;
  c.far_delay_samples = d.far_delay_samples;
  c.auto_delay_estimate = d.auto_delay_estimate ? 1 : 0;
  c.enable_residual_nlp = d.enable_residual_nlp ? 1 : 0;
  c.residual_nlp_floor_db = d.residual_nlp_floor_db;
  c.barge_in_confirm_grains = d.barge_in_confirm_grains;
  c.backchannel_min_grains = d.backchannel_min_grains;
  c.wire_big_endian = d.wire_big_endian ? 1 : 0;
  return c;
}

extern "C" fv_haru_bridge_t* fv_haru_create(const fv_haru_config_t* cfg,
                                              char* err_buf, size_t err_cap) {
  const fv_haru_config_t c = cfg ? *cfg : fv_haru_config_default();
  auto* br = new fv_haru_bridge();
  try {
    fornace_voice::HaruBridgeConfig d;
    if (c.sample_rate > 0) d.sample_rate = c.sample_rate;
    if (c.output_sample_rate > 0) d.output_sample_rate = c.output_sample_rate;
    if (c.aec_block > 0) d.aec_block = c.aec_block;
    if (c.aec_partitions > 0) d.aec_partitions = c.aec_partitions;
    d.far_delay_samples = c.far_delay_samples;
    d.auto_delay_estimate = c.auto_delay_estimate != 0;
    d.enable_residual_nlp = c.enable_residual_nlp != 0;
    d.residual_nlp_floor_db = c.residual_nlp_floor_db;
    if (c.barge_in_confirm_grains > 0) d.barge_in_confirm_grains = c.barge_in_confirm_grains;
    if (c.backchannel_min_grains > 0) d.backchannel_min_grains = c.backchannel_min_grains;
    d.wire_big_endian = c.wire_big_endian != 0;
    br->impl.init(d);
    return br;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    delete br;
    return nullptr;
  }
}

extern "C" void fv_haru_destroy(fv_haru_bridge_t* br) { delete br; }

extern "C" void fv_haru_reset(fv_haru_bridge_t* br) {
  if (br) br->impl.reset();
}

extern "C" void fv_haru_flush_stream(fv_haru_bridge_t* br) {
  if (br) br->impl.flush_stream();
}

extern "C" int fv_haru_connect(fv_haru_bridge_t* br, const char* unix_sock_path,
                                char* err_buf, size_t err_cap) {
  if (!br || !unix_sock_path) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_connect: null argument");
    return 0;
  }
  try {
    br->impl.connect_unix(unix_sock_path);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" void fv_haru_disconnect(fv_haru_bridge_t* br) {
  if (br) br->impl.disconnect();
}

extern "C" int fv_haru_push_far_reference(fv_haru_bridge_t* br, const float* far_48k,
                                           size_t n_samples, char* err_buf, size_t err_cap) {
  if (!br) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_push_far_reference: null bridge");
    return 0;
  }
  try {
    br->impl.push_far_reference(far_48k, n_samples);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fv_haru_process_mic(fv_haru_bridge_t* br, const float* mic_48k,
                                    const float* far_48k, size_t n_in,
                                    float* clean_out, size_t clean_cap, size_t* clean_len,
                                    fv_haru_stats_t* stats, char* err_buf, size_t err_cap) {
  if (!br || !clean_len) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_process_mic: null argument");
    return 0;
  }
  try {
    br->impl.process_mic(mic_48k, far_48k, n_in, br->clean_scratch);
    if (clean_out != nullptr) {
      if (br->clean_scratch.size() > clean_cap) {
        throw std::runtime_error("fv_haru_process_mic: clean_out buffer too small");
      }
      if (!br->clean_scratch.empty()) {
        std::memcpy(clean_out, br->clean_scratch.data(),
                    br->clean_scratch.size() * sizeof(float));
      }
    }
    *clean_len = br->clean_scratch.size();
    copy_stats(br->impl.stats(), stats);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fv_haru_poll_incoming(fv_haru_bridge_t* br, int timeout_ms,
                                      fv_haru_msg_type_t* out_type,
                                      void* payload_buf, size_t payload_cap, size_t* payload_len,
                                      char* err_buf, size_t err_cap) {
  if (!br || !out_type || !payload_len) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_poll_incoming: null argument");
    return -1;
  }
  try {
    uint8_t mt = 0;
    const bool got = br->impl.poll_incoming(timeout_ms, mt, br->rx_scratch);
    if (!got) {
      *payload_len = 0;
      return 0;
    }
    if (payload_buf != nullptr && br->rx_scratch.size() > payload_cap) {
      throw std::runtime_error("fv_haru_poll_incoming: payload buffer too small");
    }
    if (payload_buf != nullptr && !br->rx_scratch.empty()) {
      std::memcpy(payload_buf, br->rx_scratch.data(), br->rx_scratch.size());
    }
    *out_type = static_cast<fv_haru_msg_type_t>(mt);
    *payload_len = br->rx_scratch.size();
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return -1;
  }
}

extern "C" int fv_haru_send_text_injection(fv_haru_bridge_t* br, const char* utf8_text,
                                            char* err_buf, size_t err_cap) {
  if (!br || !utf8_text) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_send_text_injection: null argument");
    return 0;
  }
  try {
    br->impl.send_text_injection(utf8_text);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fv_haru_send_control(fv_haru_bridge_t* br, const char* json_payload,
                                     char* err_buf, size_t err_cap) {
  if (!br || !json_payload) {
    fornace_voice::set_err(err_buf, err_cap, "fv_haru_send_control: null argument");
    return 0;
  }
  try {
    br->impl.send_control(json_payload);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" void fv_haru_get_stats(const fv_haru_bridge_t* br, fv_haru_stats_t* stats) {
  if (!br || !stats) return;
  copy_stats(br->impl.stats(), stats);
}

extern "C" const char* fv_duplex_state_name(fv_duplex_state_t state) {
  switch (state) {
    case FV_DUPLEX_STATE_LISTENING: return "LISTENING";
    case FV_DUPLEX_STATE_SPEAKING: return "SPEAKING";
    case FV_DUPLEX_STATE_BARGE_IN_YIELD: return "BARGE_IN_YIELD";
    case FV_DUPLEX_STATE_LAUGH: return "LAUGH";
    case FV_DUPLEX_STATE_BACKCHANNEL: return "BACKCHANNEL";
    default: return "UNKNOWN";
  }
}
