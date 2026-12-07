// Speaker-safe 48 kHz AEC -> Haru-4B INT8 full-duplex bridge.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "duplex/aec.h"
#include "duplex/resampler.h"
#include "fornace_voice_bridge.h"

namespace fornace_voice {

struct HaruBridgeConfig {
  int sample_rate = 48000;
  int output_sample_rate = 48000;  // 48000 for haru_mlx/native.py, 24000 for VibeVoice direct
  int aec_block = 512;             // 10.67 ms @ 48 kHz
  int aec_partitions = 16;         // 170.7 ms room impulse tail @ 48 kHz
  int far_delay_samples = 0;       // explicit hardware speaker->mic delay in samples
  bool auto_delay_estimate = false;
  bool enable_residual_nlp = true;
  float residual_nlp_floor_db = -24.0f;
  int barge_in_confirm_grains = 6;  // ~64 ms sustained near-end -> BARGE_IN_YIELD
  int backchannel_min_grains = 2;   // ~21 ms brief overlap -> BACKCHANNEL (4x yield guard)
  bool wire_big_endian = false;
};

struct HaruBridgeStats {
  double aec_erle_db = 0.0;
  float block_erle_db = 0.0f;
  float residual_rms_dbfs = -90.0f;
  float far_rms_dbfs = -90.0f;
  bool double_talk = false;
  bool barge_in_triggered = false;
  int estimated_delay_samples = 0;
  fv_duplex_state_t state = FV_DUPLEX_STATE_LISTENING;
  uint64_t frames_sent = 0;
  uint64_t frames_received = 0;
};

// Binary wire framing helpers (exposed for unit tests and tools).
void encode_haru_frame_header(uint8_t msg_type, uint32_t payload_bytes, bool big_endian,
                              uint8_t out_header[5]);
void decode_haru_frame_header(const uint8_t header[5], bool big_endian,
                              uint8_t& msg_type, uint32_t& payload_bytes);

class HaruAecBridge {
 public:
  HaruAecBridge() = default;
  ~HaruAecBridge();

  HaruAecBridge(const HaruAecBridge&) = delete;
  HaruAecBridge& operator=(const HaruAecBridge&) = delete;

  void init(const HaruBridgeConfig& cfg = HaruBridgeConfig{});
  void reset();
  void flush_stream();

  // Unix domain socket transport (haru_mlx/native.py wire protocol).
  void connect_unix(const std::string& sock_path);
  void attach_fd(int fd);  // takes ownership; useful for socketpair() tests
  void disconnect();
  bool connected() const { return sock_fd_ >= 0; }

  // Feed Haru playback PCM into the paced far-end reference ring (48 kHz).
  void push_far_reference(const float* far_48k, size_t n_samples);
  size_t far_reference_available() const;

  // Run linear PBFDAF AEC + bulk-delay alignment + optional residual NLP +
  // optional 48 -> 24 kHz polyphase resampling. If far_48k is null, pops
  // exact aligned reference samples from the paced playback ring (zero-filled
  // on underrun). If connected, transmits 0x01 AUDIO over the Unix socket.
  void process_mic(const float* mic_48k, const float* far_48k, size_t n_in,
                   std::vector<float>& clean_out);

  // Send framed messages over the Unix socket.
  void send_frame(uint8_t msg_type, const void* payload, size_t payload_bytes);
  void send_text_injection(const std::string& utf8_text);
  void send_control(const std::string& json_payload);

  // Non-blocking / bounded poll for one incoming Haru message (0x11 FRAME or
  // 0x12 TEXT). Returns true if a frame arrived, false on timeout; throws on
  // socket error or EOF.
  bool poll_incoming(int timeout_ms, uint8_t& msg_type, std::vector<uint8_t>& payload);

  // Update duplex state based on Haru emitted text (e.g. detecting [Laughter]).
  void observe_haru_text(const std::string& utf8_text);

  // Cross-correlation bulk delay estimator on a pair of buffers (CPU, pure C++).
  static int estimate_bulk_delay(const float* far, const float* mic, size_t n, int max_lag);

  const HaruBridgeStats& stats() const { return stats_; }
  const PartitionedBlockAec& aec() const { return aec_; }
  void reset_aec_stats() { aec_.reset_stats(); }

 private:
  void process_grain(const float* far_grain, const float* mic_grain, float* clean_grain);
  void pop_far_ring(float* dst, size_t n);
  void apply_delay_line(const float* in, float* out, size_t n);
  static bool write_all(int fd, const uint8_t* data, size_t len);
  static bool read_exact(int fd, uint8_t* data, size_t len);

  HaruBridgeConfig cfg_;
  bool initialized_ = false;
  int sock_fd_ = -1;

  PartitionedBlockAec aec_;
  PolyphaseResampler resampler_;
  bool need_resample_ = false;

  // Grain assembly FIFOs (sample_rate, usually 48 kHz).
  std::vector<float> mic_fifo_;
  std::vector<float> far_fifo_;

  // Paced far-end playback reference ring (holds up to 4 s of 48 kHz audio).
  std::vector<float> far_ring_;
  size_t far_ring_head_ = 0;
  size_t far_ring_size_ = 0;

  // Bulk-delay ring for speaker->mic hardware latency compensation.
  std::vector<float> delay_line_;
  size_t delay_pos_ = 0;
  int active_delay_ = 0;

  // Contiguous bootstrap capture buffers for optional auto bulk-delay estimation.
  std::vector<float> est_far_;
  std::vector<float> est_mic_;
  size_t est_active_samples_ = 0;
  int est_attempts_ = 0;
  bool delay_estimated_ = false;

  // Scratch buffers (allocation-free in steady state).
  std::vector<float> grain_far_delayed_;
  std::vector<float> grain_clean_;
  std::vector<float> clean_48k_scratch_;

  // Residual NLP smooth envelope & barge-in state machine.
  float nlp_gain_ = 1.0f;
  float nlp_floor_lin_ = 0.0630957f;  // -24 dB
  int dt_streak_ = 0;
  int far_active_hangover_ = 0;
  int laugh_hangover_ = 0;

  HaruBridgeStats stats_;
};

}  // namespace fornace_voice
