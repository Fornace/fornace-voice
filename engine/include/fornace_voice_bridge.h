/* fornace-voice full-duplex & live-video bridges, C99 ABI.
 *
 * Single, Swift/C-interop-clean header exposing three composable CPU-only
 * bridges linked inside libfornace_voice.dylib:
 *
 *   1. fv_haru_*   : 48 kHz PBFDAF AEC + GCC-PHAT delay + asymmetric barge-in
 *                     -> Haru-4B INT8 Unix domain socket (0x01 / 0x11 / 0x12).
 *   2. fv_duopra_* : Non-blocking async loopback HTTP/SSE dispatcher to
 *                     Scintilla (sc11_serve :8089, sc11_jev :8129) or Eugeny
 *                     (:8000) with epoch-based barge-in socket cancellation
 *                     and multilingual (en/it/es/fr/de/ja/ko/zh) clause output.
 *   3. fv_h3_*     : Lock-step 32 kHz stereo ring mapping Haru / fornace-voice
 *                     PCM + 1-token duplex state onto Imagineer H3 V3-CLEAN
 *                     exact A(F) = floor((5*F + 1) / 3) 40 Hz audio blocks.
 *
 * All returned buffer pointers (pcm32_stereo, injection text) point into
 * handle-owned storage valid until the next call on that handle (zero giant
 * stack structs; safe for Swift C-interop value bridging).
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Shared 1-token duplex state
 * ========================================================================= */

typedef enum {
  FV_DUPLEX_STATE_LISTENING = 0,
  FV_DUPLEX_STATE_SPEAKING = 1,
  FV_DUPLEX_STATE_BARGE_IN_YIELD = 2,
  FV_DUPLEX_STATE_LAUGH = 3,
  FV_DUPLEX_STATE_BACKCHANNEL = 4
} fv_duplex_state_t;

const char* fv_duplex_state_name(fv_duplex_state_t state);

/* =========================================================================
 * 1. Haru-4B 48 kHz speaker-safe AEC bridge (fv_haru_*)
 * ========================================================================= */

typedef enum {
  FV_HARU_MSG_AUDIO = 0x01,        /* client -> Haru: float32 mono PCM */
  FV_HARU_MSG_INJECT_TEXT = 0x02,  /* client -> Haru: Duopra verified text */
  FV_HARU_MSG_CONTROL = 0x03,      /* client -> Haru: JSON control */
  FV_HARU_MSG_FRAME = 0x11,        /* Haru -> client: 48 kHz float32 mono PCM */
  FV_HARU_MSG_TEXT = 0x12          /* Haru -> client: UTF-8 emitted text */
} fv_haru_msg_type_t;

typedef struct fv_haru_bridge fv_haru_bridge_t;

typedef struct {
  int sample_rate;                 /* Input/reference sample rate (default 48000) */
  int output_sample_rate;          /* Output rate to Haru: 48000 or 24000 */
  int aec_block;                   /* PBFDAF grain size (default 512 = 10.67 ms @48k) */
  int aec_partitions;              /* PBFDAF partitions (default 16 = 170.7 ms @48k) */
  int far_delay_samples;           /* Explicit speaker->mic hardware delay (0 = auto/none) */
  int auto_delay_estimate;         /* 1 = GCC-PHAT auto bulk-delay estimation */
  int enable_residual_nlp;         /* 1 = smooth residual echo attenuation during far-only */
  float residual_nlp_floor_db;     /* Floor attenuation during far-only (default -24 dB) */
  int barge_in_confirm_grains;     /* Sustained double-talk grains -> yield (default 6) */
  int backchannel_min_grains;      /* Brief overlap grains -> BACKCHANNEL (default 2) */
  int wire_big_endian;             /* 0 = little-endian u32 length (default), 1 = big-endian */
} fv_haru_config_t;

typedef struct {
  double aec_erle_db;
  float block_erle_db;
  float residual_rms_dbfs;
  float far_rms_dbfs;
  int double_talk;
  int barge_in_triggered;
  int estimated_delay_samples;
  fv_duplex_state_t state;
  uint64_t frames_sent;
  uint64_t frames_received;
} fv_haru_stats_t;

fv_haru_config_t fv_haru_config_default(void);
fv_haru_bridge_t* fv_haru_create(const fv_haru_config_t* cfg, char* err_buf, size_t err_cap);
void fv_haru_destroy(fv_haru_bridge_t* br);
void fv_haru_reset(fv_haru_bridge_t* br);
/* Flush streaming grain FIFOs & barge-in latch between capture turns while
 * preserving the converged PBFDAF room filter weights and estimated bulk delay. */
void fv_haru_flush_stream(fv_haru_bridge_t* br);

int fv_haru_connect(fv_haru_bridge_t* br, const char* unix_sock_path,
                     char* err_buf, size_t err_cap);
void fv_haru_disconnect(fv_haru_bridge_t* br);

int fv_haru_push_far_reference(fv_haru_bridge_t* br, const float* far_48k, size_t n_samples,
                                char* err_buf, size_t err_cap);

int fv_haru_process_mic(fv_haru_bridge_t* br, const float* mic_48k, const float* far_48k,
                         size_t n_in, float* clean_out, size_t clean_cap, size_t* clean_len,
                         fv_haru_stats_t* stats, char* err_buf, size_t err_cap);

int fv_haru_poll_incoming(fv_haru_bridge_t* br, int timeout_ms,
                           fv_haru_msg_type_t* out_type,
                           void* payload_buf, size_t payload_cap, size_t* payload_len,
                           char* err_buf, size_t err_cap);

int fv_haru_send_text_injection(fv_haru_bridge_t* br, const char* utf8_text,
                                 char* err_buf, size_t err_cap);
int fv_haru_send_control(fv_haru_bridge_t* br, const char* json_payload,
                          char* err_buf, size_t err_cap);
void fv_haru_get_stats(const fv_haru_bridge_t* br, fv_haru_stats_t* stats);

/* =========================================================================
 * 2. Duopra async Eugeny / Scintilla loopback dispatcher (fv_duopra_*)
 * ========================================================================= */

typedef enum {
  FV_DUOPRA_BACKEND_SCINTILLA = 0,  /* 127.0.0.1:8089 + optional sc11_jev :8129 */
  FV_DUOPRA_BACKEND_EUGENY = 1      /* 127.0.0.1:8000 + ~/.config/eugeny/serve.token */
} fv_duopra_backend_t;

typedef struct fv_duopra_bridge fv_duopra_bridge_t;

typedef struct {
  fv_duopra_backend_t backend;
  const char* host;                /* NULL -> "127.0.0.1" (loopback enforced) */
  int port;                        /* 0 -> 8089 (Scintilla) or 8000 (Eugeny) */
  const char* model;               /* NULL -> "scintilla-direct" or "eugeny" */
  const char* system_prompt;       /* NULL -> default concise multilingual voice prompt */
  const char* bearer_token_file;   /* NULL -> none (Scintilla) or ~/.config/eugeny/serve.token */
  int enable_jev_router;           /* 1 = query sc11_jev /v1/systemone before chat */
  const char* jev_host;            /* NULL -> "127.0.0.1" */
  int jev_port;                    /* 0 -> 8129 */
  int max_tokens;                  /* 0 -> 256 */
  float temperature;               /* < 0 -> 0.2 */
  int connect_timeout_ms;          /* 0 -> 500 */
  int read_timeout_ms;             /* 0 -> 8000 */
} fv_duopra_config_t;

typedef struct {
  uint64_t turn_epoch;
  const char* text;                /* Owned by bridge until next poll_injection() */
  int is_final;
  int is_error;
  const char* error_msg;           /* Owned by bridge until next poll_injection() */
  double latency_ms;
} fv_duopra_injection_t;

fv_duopra_config_t fv_duopra_config_default(fv_duopra_backend_t backend);
fv_duopra_bridge_t* fv_duopra_create(const fv_duopra_config_t* cfg,
                                       char* err_buf, size_t err_cap);
void fv_duopra_destroy(fv_duopra_bridge_t* br);
uint64_t fv_duopra_submit_turn(fv_duopra_bridge_t* br, const char* user_utf8);
uint64_t fv_duopra_on_barge_in(fv_duopra_bridge_t* br);
/* Returns 1 if an injection for the current epoch was popped, 0 if queue empty. */
int fv_duopra_poll_injection(fv_duopra_bridge_t* br, fv_duopra_injection_t* out);

/* =========================================================================
 * 3. Imagineer H3 V3-CLEAN lock-step conversational video bridge (fv_h3_*)
 * ========================================================================= */

#define FV_H3_AUDIO_SAMPLE_RATE 32000
#define FV_H3_AUDIO_SAMPLE_RATE_48K 48000
#define FV_H3_AUDIO_LATENT_HZ 40
#define FV_H3_SAMPLES_PER_AUDIO_LATENT 800
#define FV_H3_SAMPLES_PER_AUDIO_LATENT_48K 1200
#define FV_H3_MAX_VIDEO_FRAMES 17
#define FV_H3_MAX_AUDIO_LATENTS 29

typedef enum {
  FV_H3_CADENCE_INTERACTIVE_3_2 = 0,  /* [3-lat 9f (375 ms), 2-lat 8f (333.3 ms)] */
  FV_H3_CADENCE_UNIFORM_5 = 1         /* [5-lat 17f (708.3 ms)] */
} fv_h3_cadence_t;

typedef struct fv_h3_bridge fv_h3_bridge_t;

typedef struct {
  int input_sample_rate;       /* 48000, 24000, 44100, or 32000 Hz */
  fv_h3_cadence_t cadence;    /* Default: FV_H3_CADENCE_INTERACTIVE_3_2 */
  int barge_in_fade_ms;        /* Cosine fade-out on barge-in (default 10 ms) */
  int output_sample_rate;      /* Append-only: 0 or 48000 (default native 48 kHz H3DP), or 32000 (legacy) */
} fv_h3_config_t;

typedef struct {
  uint64_t chunk_index;
  int video_latents;           /* 3 or 2 (interactive), or 5 (uniform) */
  int video_frames;            /* 9 or 8 (interactive), or 17 (uniform) */
  int64_t frame_start;
  int64_t audio_latent_start;
  int audio_latent_count;      /* Exact A(F_end) - A(F_start): 15/13/14 or 28/29 */
  double video_start_sec;
  double video_end_sec;
  double audio_start_sec;
  double audio_end_sec;
  double video_t_sec[FV_H3_MAX_VIDEO_FRAMES];
  double audio_t_sec[FV_H3_MAX_AUDIO_LATENTS];
  fv_duplex_state_t duplex_state;
  int barge_in_flushed;
  float boundary_max_step;
  size_t stereo_frames;        /* audio_latent_count * (800 @ 32 kHz or 1200 @ 48 kHz) */
  /* Interleaved L,R float32 @ output_sample_rate (2 * stereo_frames floats). Owned by the
   * bridge handle and valid until the next fv_h3_pop_chunk / reset / destroy. */
  const float* pcm32_stereo;
  int output_sample_rate;      /* Append-only: 32000 or 48000 Hz */
} fv_h3_chunk_t;

/* Binary AF_UNIX wire contract shared byte-for-byte with
 * fornace-engine/Sources/EngineDuplexBridge/include/h3_duplex_wire.h.
 * 5-byte frame header: [uint8_t msg_type, uint32_t payload_bytes (LE)]. */
#define FV_H3_WIRE_MAGIC 0x48334450u /* 'H3DP' */
#define FV_H3_WIRE_VERSION 1u
#define FV_H3_MSG_AUDIO_CHUNK 0x21u
#define FV_H3_MSG_CHUNK_ACK 0x22u
#define FV_H3_FLAG_BARGE_IN_FLUSHED (1u << 0)
#define FV_H3_FLAG_PREENCODED_LATENT (1u << 1)
#define FV_H3_FLAG_CADENCE_UNIFORM_5 (1u << 2)
#define FV_H3_FLAG_CLAMP_SA_ZERO_PINNED (1u << 3)
#define FV_H3_FLAG_PCM_48KHZ (1u << 4) /* 1 = 48 kHz stereo [A*1200*2]; 0 = 32 kHz [A*800*2] */

typedef struct __attribute__((packed)) {
  uint32_t magic;
  uint16_t version;
  uint8_t duplex_state;
  uint8_t flags;
  uint64_t chunk_index;
  int64_t frame_start;
  int64_t audio_latent_start;
  uint16_t video_latents;
  uint16_t video_frames;
  uint16_t audio_latent_count;
  uint16_t reserved0;
  float boundary_max_step;
  uint32_t payload_float_count;
  float audio_ctx_sigma;
  uint32_t reserved1;
  uint64_t reserved2;
} fv_h3_wire_header_t;

typedef struct __attribute__((packed)) {
  uint64_t chunk_index;
  uint32_t video_frames_rendered;
  float render_wall_ms;
  uint8_t duplex_state_applied;
  uint8_t flags;
  uint16_t reserved0;
  uint32_t reserved1;
} fv_h3_wire_ack_t;

int64_t fv_h3_audio_latents_for_frame(int64_t frame_count);
fv_h3_config_t fv_h3_config_default(void);
fv_h3_bridge_t* fv_h3_create(const fv_h3_config_t* cfg, char* err_buf, size_t err_cap);
void fv_h3_destroy(fv_h3_bridge_t* br);
void fv_h3_reset(fv_h3_bridge_t* br);
int fv_h3_connect(fv_h3_bridge_t* br, const char* unix_sock_path,
                   char* err_buf, size_t err_cap);
void fv_h3_disconnect(fv_h3_bridge_t* br);
int fv_h3_push_audio(fv_h3_bridge_t* br, const float* mono_pcm, size_t n_samples,
                      fv_duplex_state_t state, char* err_buf, size_t err_cap);
void fv_h3_on_barge_in(fv_h3_bridge_t* br);
int fv_h3_chunk_ready(const fv_h3_bridge_t* br);
int fv_h3_pop_chunk(fv_h3_bridge_t* br, fv_h3_chunk_t* out, char* err_buf, size_t err_cap);
/* Send a popped H3 chunk over the connected AF_UNIX socket using the exact
 * 0x21 H3DP wire contract (optional ack read if out_ack != NULL). */
int fv_h3_send_chunk(fv_h3_bridge_t* br, const fv_h3_chunk_t* chunk,
                      int ack_timeout_ms, fv_h3_wire_ack_t* out_ack,
                      char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
