// Imagineer H3 V3-CLEAN lock-step conversational video ring buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "duplex/resampler.h"
#include "fornace_voice_bridge.h"

namespace fornace_voice {

static_assert(sizeof(fv_h3_wire_header_t) == 64, "H3DP wire header must be exactly 64 bytes");
static_assert(sizeof(fv_h3_wire_ack_t) == 24, "H3DP wire ack must be exactly 24 bytes");

struct H3LockstepConfig {
  int input_sample_rate = 48000;
  fv_h3_cadence_t cadence = FV_H3_CADENCE_INTERACTIVE_3_2;
  int barge_in_fade_ms = 10;
  int output_sample_rate = FV_H3_AUDIO_SAMPLE_RATE_48K;  // 48000 (default native H3DP) or 32000 (legacy)
};

class H3LockstepBridge {
 public:
  H3LockstepBridge() = default;
  ~H3LockstepBridge();
  H3LockstepBridge(const H3LockstepBridge&) = delete;
  H3LockstepBridge& operator=(const H3LockstepBridge&) = delete;

  void init(const H3LockstepConfig& cfg = H3LockstepConfig{});
  void reset();

  // AF_UNIX H3DP wire transport (exact fornace-engine h3_duplex_wire.h contract).
  void connect_unix(const std::string& sock_path);
  void attach_fd(int fd);
  void disconnect();
  bool connected() const { return sock_fd_ >= 0; }

  void push_audio(const float* mono_pcm, size_t n_samples, fv_duplex_state_t state);
  void on_barge_in();

  bool chunk_ready() const;
  // Pop the next exact H3 chunk. out.pcm32_stereo points into internal storage
  // valid until the next pop_chunk / reset / destroy call (zero stack bloat).
  bool pop_chunk(fv_h3_chunk_t& out);

  // Build exact 64-byte H3DP header from a popped chunk.
  fv_h3_wire_header_t make_wire_header(const fv_h3_chunk_t& chunk) const;
  // Send 0x21 H3DP chunk over connected AF_UNIX socket; optionally wait for 0x22 ack.
  void send_chunk_wire(const fv_h3_chunk_t& chunk, int ack_timeout_ms = 0,
                       fv_h3_wire_ack_t* out_ack = nullptr);
  // Non-blocking (timeout_ms=0) or bounded poll for an incoming 0x22 H3DP ack.
  bool poll_ack_wire(int timeout_ms, fv_h3_wire_ack_t& out_ack);

  static int64_t audio_latents_for_frame(int64_t frame_count);
  static int state_priority(fv_duplex_state_t s);

  size_t buffered_32k_samples() const { return ring_size_; }
  uint64_t chunks_emitted() const { return chunk_index_; }
  int64_t frame_cursor() const { return frame_cursor_; }
  int64_t audio_latent_cursor() const { return audio_latent_cursor_; }

 private:
  int next_video_latents() const;
  int next_video_frames() const;
  int next_audio_latents() const;
  void ring_push(float sample, uint8_t tag);

  H3LockstepConfig cfg_;
  bool initialized_ = false;
  int sock_fd_ = -1;
  int output_sample_rate_ = FV_H3_AUDIO_SAMPLE_RATE_48K;
  size_t samples_per_latent_ = FV_H3_SAMPLES_PER_AUDIO_LATENT_48K;
  bool need_resample_ = false;
  PolyphaseResampler resampler_;

  std::vector<float> resampled_scratch_;
  // Allocation-free power-of-two ring buffer (~8 s @ 32 kHz = 262144 samples).
  std::vector<float> pcm32_ring_;
  std::vector<uint8_t> state_ring_;
  size_t ring_mask_ = 0;
  size_t ring_head_ = 0;
  size_t ring_size_ = 0;

  // Reusable interleaved stereo output for the most recently popped chunk.
  std::vector<float> stereo_out_;

  uint64_t chunk_index_ = 0;
  int64_t frame_cursor_ = 0;
  int64_t audio_latent_cursor_ = 0;

  bool barge_in_pending_ = false;
  float last_emitted_sample_ = 0.0f;
  bool have_prev_chunk_ = false;
};

}  // namespace fornace_voice
