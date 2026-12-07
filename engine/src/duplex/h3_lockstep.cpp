#include "duplex/h3_lockstep.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/util.h"
#include "duplex/haru_bridge.h"

namespace fornace_voice {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kRingCapacity = 1u << 18;  // 262,144 samples (~8.19 s @ 32 kHz)

void configure_h3_unix_sock(int fd) {
#ifdef SO_NOSIGPIPE
  int one = 1;
  (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
  int buf_sz = 524288;  // 512 KiB comfortably holds multiple 96 KiB H3 chunks
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

using SteadyClock = std::chrono::steady_clock;

int remaining_ms(SteadyClock::time_point deadline) {
  const auto now = SteadyClock::now();
  if (now >= deadline) return 0;
  const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
  return rem <= 0 ? 1 : static_cast<int>(std::min<int64_t>(rem, 600000));
}

bool write_all_deadline(int fd, const uint8_t* data, size_t len, SteadyClock::time_point deadline) {
  size_t off = 0;
  while (off < len) {
    const int wait_ms = remaining_ms(deadline);
    if (wait_ms <= 0) return false;
    pollfd pfd{fd, POLLOUT, 0};
    const int prc = ::poll(&pfd, 1, wait_ms);
    if (prc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (prc == 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool read_exact_deadline(int fd, uint8_t* data, size_t len, SteadyClock::time_point deadline) {
  size_t off = 0;
  while (off < len) {
    const int wait_ms = remaining_ms(deadline);
    if (wait_ms <= 0) return false;
    pollfd pfd{fd, POLLIN, 0};
    const int prc = ::poll(&pfd, 1, wait_ms);
    if (prc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (prc == 0) return false;
    if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
    const ssize_t n = ::read(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
      return false;
    }
    if (n == 0) return false;  // peer closed before full frame arrived
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

H3LockstepBridge::~H3LockstepBridge() { disconnect(); }

void H3LockstepBridge::connect_unix(const std::string& sock_path) {
  disconnect();
  if (sock_path.empty()) throw std::invalid_argument("H3LockstepBridge: empty unix socket path");
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    throw std::invalid_argument("H3LockstepBridge: unix socket path too long");
  }
  int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("H3LockstepBridge: socket() failed: ") + std::strerror(errno));
  }
  configure_h3_unix_sock(fd);
  addr.sun_family = AF_UNIX;
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int e = errno;
    ::close(fd);
    throw std::runtime_error("H3LockstepBridge: connect(" + sock_path + ") failed: " + std::strerror(e));
  }
  sock_fd_ = fd;
}

void H3LockstepBridge::attach_fd(int fd) {
  disconnect();
  if (fd < 0) throw std::invalid_argument("H3LockstepBridge: invalid fd");
  configure_h3_unix_sock(fd);
  sock_fd_ = fd;
}

void H3LockstepBridge::disconnect() {
  if (sock_fd_ >= 0) {
    ::close(sock_fd_);
    sock_fd_ = -1;
  }
}

fv_h3_wire_header_t H3LockstepBridge::make_wire_header(const fv_h3_chunk_t& chunk) const {
  fv_h3_wire_header_t h{};
  h.magic = FV_H3_WIRE_MAGIC;
  h.version = FV_H3_WIRE_VERSION;
  h.duplex_state = static_cast<uint8_t>(chunk.duplex_state);
  uint8_t flags = FV_H3_FLAG_CLAMP_SA_ZERO_PINNED;  // Mandatory sa=0.0 @ t=1.0
  if (chunk.barge_in_flushed) flags |= FV_H3_FLAG_BARGE_IN_FLUSHED;
  if (cfg_.cadence == FV_H3_CADENCE_UNIFORM_5) flags |= FV_H3_FLAG_CADENCE_UNIFORM_5;
  if (output_sample_rate_ == FV_H3_AUDIO_SAMPLE_RATE_48K) flags |= FV_H3_FLAG_PCM_48KHZ;
  h.flags = flags;
  h.chunk_index = chunk.chunk_index;
  h.frame_start = chunk.frame_start;
  h.audio_latent_start = chunk.audio_latent_start;
  h.video_latents = static_cast<uint16_t>(chunk.video_latents);
  h.video_frames = static_cast<uint16_t>(chunk.video_frames);
  h.audio_latent_count = static_cast<uint16_t>(chunk.audio_latent_count);
  h.reserved0 = 0;
  h.boundary_max_step = chunk.boundary_max_step;
  h.payload_float_count = static_cast<uint32_t>(chunk.stereo_frames * 2u);
  h.audio_ctx_sigma = 0.0f;  // Strictly 0.0f per H3DP contract
  h.reserved1 = 0;
  h.reserved2 = 0;
  return h;
}

void H3LockstepBridge::send_chunk_wire(const fv_h3_chunk_t& chunk, int ack_timeout_ms,
                                       fv_h3_wire_ack_t* out_ack) {
  if (sock_fd_ < 0) throw std::logic_error("H3LockstepBridge::send_chunk_wire: not connected");
  if (!chunk.pcm32_stereo || chunk.stereo_frames == 0) {
    throw std::invalid_argument("H3LockstepBridge::send_chunk_wire: empty chunk PCM");
  }
  const fv_h3_wire_header_t wh = make_wire_header(chunk);
  for (uint32_t i = 0; i < wh.payload_float_count; ++i) {
    if (!std::isfinite(chunk.pcm32_stereo[i])) {
      throw std::runtime_error("H3LockstepBridge::send_chunk_wire: non-finite PCM sample");
    }
  }
  const size_t pcm_bytes = static_cast<size_t>(wh.payload_float_count) * sizeof(float);
  const uint32_t total_payload = static_cast<uint32_t>(sizeof(wh) + pcm_bytes);
  uint8_t fh[5];
  encode_haru_frame_header(FV_H3_MSG_AUDIO_CHUNK, total_payload, /*big_endian=*/false, fh);

  const auto write_deadline = SteadyClock::now() + std::chrono::milliseconds(2000);
  if (!write_all_deadline(sock_fd_, fh, sizeof(fh), write_deadline) ||
      !write_all_deadline(sock_fd_, reinterpret_cast<const uint8_t*>(&wh), sizeof(wh),
                          write_deadline) ||
      !write_all_deadline(sock_fd_, reinterpret_cast<const uint8_t*>(chunk.pcm32_stereo),
                          pcm_bytes, write_deadline)) {
    throw std::runtime_error("H3LockstepBridge: AF_UNIX 0x21 H3DP chunk write failed/timed out");
  }

  if (out_ack != nullptr) {
    if (!poll_ack_wire(ack_timeout_ms > 0 ? ack_timeout_ms : 2000, *out_ack)) {
      throw std::runtime_error("H3LockstepBridge: timed out waiting for 0x22 H3DP ack");
    }
  }
}

bool H3LockstepBridge::poll_ack_wire(int timeout_ms, fv_h3_wire_ack_t& out_ack) {
  if (sock_fd_ < 0) return false;
  pollfd pfd{sock_fd_, POLLIN, 0};
  const int rc = ::poll(&pfd, 1, timeout_ms);
  if (rc <= 0 || (pfd.revents & POLLIN) == 0) return false;
  // Once any byte is readable, enforce a single monotonic deadline across the full 5+24 byte ack.
  const int frame_budget_ms = timeout_ms > 0 ? timeout_ms : 2000;
  const auto deadline = SteadyClock::now() + std::chrono::milliseconds(frame_budget_ms);
  uint8_t ah[5];
  if (!read_exact_deadline(sock_fd_, ah, sizeof(ah), deadline)) {
    throw std::runtime_error("H3LockstepBridge: peer closed/timed out reading 0x22 H3DP ack header");
  }
  uint8_t mt = 0;
  uint32_t alen = 0;
  decode_haru_frame_header(ah, /*big_endian=*/false, mt, alen);
  if (mt != FV_H3_MSG_CHUNK_ACK || alen != sizeof(fv_h3_wire_ack_t)) {
    throw std::runtime_error("H3LockstepBridge: malformed 0x22 H3DP ack frame");
  }
  if (!read_exact_deadline(sock_fd_, reinterpret_cast<uint8_t*>(&out_ack), sizeof(out_ack),
                           deadline)) {
    throw std::runtime_error("H3LockstepBridge: truncated/timed out reading 0x22 H3DP ack body");
  }
  return true;
}

int64_t H3LockstepBridge::audio_latents_for_frame(int64_t frame_count) {
  if (frame_count <= 0) return 0;
  return (5 * frame_count + 1) / 3;
}

int H3LockstepBridge::state_priority(fv_duplex_state_t s) {
  switch (s) {
    case FV_DUPLEX_STATE_BARGE_IN_YIELD: return 4;
    case FV_DUPLEX_STATE_LAUGH: return 3;
    case FV_DUPLEX_STATE_SPEAKING: return 2;
    case FV_DUPLEX_STATE_BACKCHANNEL: return 1;
    case FV_DUPLEX_STATE_LISTENING:
    default: return 0;
  }
}

void H3LockstepBridge::init(const H3LockstepConfig& cfg) {
  if (cfg.input_sample_rate <= 0) {
    throw std::invalid_argument("H3LockstepBridge: input_sample_rate must be > 0");
  }
  const int out_sr =
      (cfg.output_sample_rate == 0) ? FV_H3_AUDIO_SAMPLE_RATE_48K : cfg.output_sample_rate;
  if (out_sr != FV_H3_AUDIO_SAMPLE_RATE && out_sr != FV_H3_AUDIO_SAMPLE_RATE_48K) {
    throw std::invalid_argument("H3LockstepBridge: output_sample_rate must be 32000 or 48000");
  }
  cfg_ = cfg;
  cfg_.output_sample_rate = out_sr;
  output_sample_rate_ = out_sr;
  samples_per_latent_ = (out_sr == FV_H3_AUDIO_SAMPLE_RATE_48K)
                            ? FV_H3_SAMPLES_PER_AUDIO_LATENT_48K
                            : FV_H3_SAMPLES_PER_AUDIO_LATENT;
  need_resample_ = (cfg_.input_sample_rate != output_sample_rate_);
  if (need_resample_) {
    resampler_.init(cfg_.input_sample_rate, output_sample_rate_, 64);
  }
  pcm32_ring_.assign(kRingCapacity, 0.0f);
  state_ring_.assign(kRingCapacity, 0u);
  ring_mask_ = kRingCapacity - 1u;
  stereo_out_.assign(static_cast<size_t>(FV_H3_MAX_AUDIO_LATENTS) * samples_per_latent_ * 2u, 0.0f);
  resampled_scratch_.reserve(65536);
  initialized_ = true;
  reset();
}

void H3LockstepBridge::reset() {
  if (!initialized_) return;
  if (need_resample_) resampler_.reset();
  ring_head_ = 0;
  ring_size_ = 0;
  chunk_index_ = 0;
  frame_cursor_ = 0;
  audio_latent_cursor_ = 0;
  barge_in_pending_ = false;
  last_emitted_sample_ = 0.0f;
  have_prev_chunk_ = false;
}

int H3LockstepBridge::next_video_latents() const {
  if (cfg_.cadence == FV_H3_CADENCE_UNIFORM_5) return 5;
  return (chunk_index_ % 2 == 0) ? 3 : 2;
}

int H3LockstepBridge::next_video_frames() const {
  if (cfg_.cadence == FV_H3_CADENCE_UNIFORM_5) return 17;
  return (chunk_index_ % 2 == 0) ? 9 : 8;
}

int H3LockstepBridge::next_audio_latents() const {
  const int64_t next_f = frame_cursor_ + next_video_frames();
  return static_cast<int>(audio_latents_for_frame(next_f) - audio_latent_cursor_);
}

void H3LockstepBridge::ring_push(float sample, uint8_t tag) {
  if (ring_size_ == kRingCapacity) {
    // Drop oldest sample on ring overflow to keep real-time latency bounded.
    ring_head_ = (ring_head_ + 1u) & ring_mask_;
    --ring_size_;
  }
  const size_t tail = (ring_head_ + ring_size_) & ring_mask_;
  pcm32_ring_[tail] = sample;
  state_ring_[tail] = tag;
  ++ring_size_;
}

void H3LockstepBridge::push_audio(const float* mono_pcm, size_t n_samples,
                                  fv_duplex_state_t state) {
  if (!initialized_) throw std::logic_error("H3LockstepBridge::push_audio before init");
  if (!mono_pcm && n_samples > 0) throw std::invalid_argument("H3LockstepBridge: null mono_pcm");
  if (n_samples == 0) return;

  const uint8_t tag = static_cast<uint8_t>(state);
  if (need_resample_) {
    resampled_scratch_.clear();
    resampler_.process(mono_pcm, n_samples, resampled_scratch_);
    for (float s : resampled_scratch_) ring_push(s, tag);
  } else {
    for (size_t i = 0; i < n_samples; ++i) ring_push(mono_pcm[i], tag);
  }
}

void H3LockstepBridge::on_barge_in() {
  if (!initialized_) return;
  barge_in_pending_ = true;
  if (ring_size_ == 0) return;

  const size_t fade_len = std::max<size_t>(
      1u, static_cast<size_t>(std::max(1, cfg_.barge_in_fade_ms)) *
              static_cast<size_t>(output_sample_rate_ / 1000));
  const size_t ramp = std::min(ring_size_, fade_len);
  for (size_t i = 0; i < ramp; ++i) {
    const size_t idx = (ring_head_ + i) & ring_mask_;
    const float w = 0.5f * (1.0f + static_cast<float>(std::cos(kPi * static_cast<double>(i + 1) /
                                                               static_cast<double>(ramp))));
    pcm32_ring_[idx] *= w;
    state_ring_[idx] = static_cast<uint8_t>(FV_DUPLEX_STATE_BARGE_IN_YIELD);
  }
  for (size_t i = ramp; i < ring_size_; ++i) {
    const size_t idx = (ring_head_ + i) & ring_mask_;
    pcm32_ring_[idx] = 0.0f;
    state_ring_[idx] = static_cast<uint8_t>(FV_DUPLEX_STATE_BARGE_IN_YIELD);
  }
}

bool H3LockstepBridge::chunk_ready() const {
  if (!initialized_) return false;
  const size_t need = static_cast<size_t>(next_audio_latents()) * samples_per_latent_;
  return ring_size_ >= need;
}

bool H3LockstepBridge::pop_chunk(fv_h3_chunk_t& out) {
  if (!initialized_) throw std::logic_error("H3LockstepBridge::pop_chunk before init");
  const int v_lats = next_video_latents();
  const int v_frames = next_video_frames();
  const int a_lats = next_audio_latents();
  const size_t n_frames = static_cast<size_t>(a_lats) * samples_per_latent_;
  if (ring_size_ < n_frames) return false;

  std::memset(&out, 0, sizeof(out));
  out.chunk_index = chunk_index_;
  out.video_latents = v_lats;
  out.video_frames = v_frames;
  out.frame_start = frame_cursor_;
  out.audio_latent_start = audio_latent_cursor_;
  out.audio_latent_count = a_lats;
  out.video_start_sec = static_cast<double>(frame_cursor_) / 24.0;
  out.video_end_sec = static_cast<double>(frame_cursor_ + v_frames) / 24.0;
  out.audio_start_sec = static_cast<double>(audio_latent_cursor_) / 40.0;
  out.audio_end_sec = static_cast<double>(audio_latent_cursor_ + a_lats) / 40.0;
  for (int i = 0; i < v_frames; ++i) {
    out.video_t_sec[i] = static_cast<double>(frame_cursor_ + i) / 24.0;
  }
  for (int k = 0; k < a_lats; ++k) {
    out.audio_t_sec[k] = static_cast<double>(audio_latent_cursor_ + k) / 40.0;
  }

  fv_duplex_state_t best_state = FV_DUPLEX_STATE_LISTENING;
  int best_prio = -1;
  out.stereo_frames = n_frames;
  float* dst = stereo_out_.data();

  float first_sample = 0.0f;
  float last_sample = 0.0f;
  for (size_t i = 0; i < n_frames; ++i) {
    const size_t idx = (ring_head_ + i) & ring_mask_;
    const float s = pcm32_ring_[idx];
    const auto st = static_cast<fv_duplex_state_t>(state_ring_[idx]);

    if (i == 0) first_sample = s;
    last_sample = s;

    dst[2 * i] = s;
    dst[2 * i + 1] = s;

    const int pr = state_priority(st);
    if (pr > best_prio) {
      best_prio = pr;
      best_state = st;
    }
  }
  ring_head_ = (ring_head_ + n_frames) & ring_mask_;
  ring_size_ -= n_frames;

  if (barge_in_pending_) {
    best_state = FV_DUPLEX_STATE_BARGE_IN_YIELD;
    out.barge_in_flushed = 1;
    barge_in_pending_ = false;
  }
  out.duplex_state = best_state;
  out.boundary_max_step = have_prev_chunk_ ? std::fabs(first_sample - last_emitted_sample_) : 0.0f;
  out.pcm32_stereo = dst;
  out.output_sample_rate = output_sample_rate_;
  last_emitted_sample_ = last_sample;
  have_prev_chunk_ = true;

  frame_cursor_ += v_frames;
  audio_latent_cursor_ += a_lats;
  ++chunk_index_;
  return true;
}

}  // namespace fornace_voice

// ---------------------------------------------------------------------------
// C99 ABI wrapper
// ---------------------------------------------------------------------------

struct fv_h3_bridge {
  fornace_voice::H3LockstepBridge impl;
};

extern "C" int64_t fv_h3_audio_latents_for_frame(int64_t frame_count) {
  return fornace_voice::H3LockstepBridge::audio_latents_for_frame(frame_count);
}

extern "C" fv_h3_config_t fv_h3_config_default(void) {
  const fornace_voice::H3LockstepConfig d;
  fv_h3_config_t c{};
  c.input_sample_rate = d.input_sample_rate;
  c.cadence = d.cadence;
  c.barge_in_fade_ms = d.barge_in_fade_ms;
  c.output_sample_rate = d.output_sample_rate;
  return c;
}

extern "C" fv_h3_bridge_t* fv_h3_create(const fv_h3_config_t* cfg,
                                          char* err_buf, size_t err_cap) {
  const fv_h3_config_t c = cfg ? *cfg : fv_h3_config_default();
  auto* br = new fv_h3_bridge();
  try {
    fornace_voice::H3LockstepConfig d;
    if (c.input_sample_rate > 0) d.input_sample_rate = c.input_sample_rate;
    d.cadence = c.cadence;
    if (c.barge_in_fade_ms > 0) d.barge_in_fade_ms = c.barge_in_fade_ms;
    if (c.output_sample_rate > 0) d.output_sample_rate = c.output_sample_rate;
    br->impl.init(d);
    return br;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    delete br;
    return nullptr;
  }
}

extern "C" void fv_h3_destroy(fv_h3_bridge_t* br) { delete br; }

extern "C" void fv_h3_reset(fv_h3_bridge_t* br) {
  if (br) br->impl.reset();
}

extern "C" int fv_h3_connect(fv_h3_bridge_t* br, const char* unix_sock_path,
                              char* err_buf, size_t err_cap) {
  if (!br || !unix_sock_path) {
    fornace_voice::set_err(err_buf, err_cap, "fv_h3_connect: null argument");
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

extern "C" void fv_h3_disconnect(fv_h3_bridge_t* br) {
  if (br) br->impl.disconnect();
}

extern "C" int fv_h3_push_audio(fv_h3_bridge_t* br, const float* mono_pcm, size_t n_samples,
                                 fv_duplex_state_t state, char* err_buf, size_t err_cap) {
  if (!br) {
    fornace_voice::set_err(err_buf, err_cap, "fv_h3_push_audio: null bridge");
    return 0;
  }
  try {
    br->impl.push_audio(mono_pcm, n_samples, state);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" void fv_h3_on_barge_in(fv_h3_bridge_t* br) {
  if (br) br->impl.on_barge_in();
}

extern "C" int fv_h3_chunk_ready(const fv_h3_bridge_t* br) {
  return (br && br->impl.chunk_ready()) ? 1 : 0;
}

extern "C" int fv_h3_pop_chunk(fv_h3_bridge_t* br, fv_h3_chunk_t* out,
                                char* err_buf, size_t err_cap) {
  if (!br || !out) {
    fornace_voice::set_err(err_buf, err_cap, "fv_h3_pop_chunk: null argument");
    return -1;
  }
  try {
    return br->impl.pop_chunk(*out) ? 1 : 0;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return -1;
  }
}

extern "C" int fv_h3_send_chunk(fv_h3_bridge_t* br, const fv_h3_chunk_t* chunk,
                                 int ack_timeout_ms, fv_h3_wire_ack_t* out_ack,
                                 char* err_buf, size_t err_cap) {
  if (!br || !chunk) {
    fornace_voice::set_err(err_buf, err_cap, "fv_h3_send_chunk: null argument");
    return 0;
  }
  try {
    br->impl.send_chunk_wire(*chunk, ack_timeout_ms, out_ack);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}
