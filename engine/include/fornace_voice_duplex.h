/* Fornace Voice Duplex full-duplex tick engine, C ABI.
 *
 * Per 80 ms CoreAudio HAL block: fvd_tick() consumes 3840 samples at 48 kHz of
 * mic capture and of the post-gain DAC reference and produces the next 12.5 Hz
 * latent m_t plus every behavioural readout; fvd_render_output() then returns
 * the 3840-sample speaker block for the DAC.
 *
 * The AEC, the 48 kHz <-> 44.1 kHz polyphase conversion, the kappa_t acoustic
 * condition, the streaming AudioVAE encoder (u_t and the 50 Hz hidden states
 * from the AEC'd capture), the streaming AudioVAE decoder (m_t to audio) and
 * the v_t output gain all run inside the engine, so the audio thread only moves
 * linear float buffers.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fvd_engine fvd_engine_t;

typedef struct {
  const char* model_dir;    /* NULL or "": $HOME/Models/fornace-voice-current */
  const char* duplex_dir;   /* NULL or "": $HOME/Models/fornace-voice-duplex-current (duplex_heads.safetensors) */
  const char* dtype;        /* "bf16" (default), "fp16", "fp32" */
  int kv_capacity;          /* Rolling KV ring capacity in tokens (default 8192) */
  int flow_steps;           /* EPSS flow steps (default 5; 5/10 compiled, 1/2 compiled with MeanFlow) */
  float cfg_scale;          /* CFG scale (default 2.0) */
  int covert_vocab;         /* Sub-vocab rows of a covert text head (default 512) */
  float reflex_threshold;   /* Reflex probability that stops the silence gate */
  int reflex_override;      /* 1 = a reflex hit runs the DiT on a silent tick */
  uint64_t seed;
  int slot_mode;            /* Append-only ABI: 0 or 4 = legacy 4-slot; 1 = Haru 1-slot 3-stream additive */
} fvd_config_t;

typedef struct {
  /* One 80 ms tick of raw 48 kHz capture (3840 samples) and DAC reference
   * (3840 samples, or NULL for a silent reference). */
  const float* mic_48k;
  size_t mic_len;           /* must be 3840 */
  const float* far_48k;

  /* System-2 covert text queue (max 2 ids, -1 = <|empty|>). */
  const int32_t* covert_ids;
  int n_covert;

  /* -1 = let the heads decide; otherwise a forced vocal act (0..7). */
  int force_act;
} fvd_tick_in_t;

typedef struct {
  float latent[64];         /* m_t, the 80 ms latent fvd_render_output decodes */
  float kappa[4];           /* log RMS dBFS, crest dB, band SNR dB, DRR proxy dB */
  float gain_db;            /* v_t target offset, [-20 .. +12] dB */
  float f0_hz[4];           /* sub-patch F0 contour */
  float act_logits[8];
  float act_scores[8];      /* prior-adjusted, yield-cost-subtracted */
  int act;                  /* pi_t, 0..7 */
  int natural_act;          /* pi_t before any forced/reflex override */
  int forced_act;
  int user_presence;        /* a_t, 0..2 */
  int emotion;              /* e_t, 0..6 */
  int response_emotion;     /* empathy(e_t), 0..6 */
  int32_t covert_token;     /* c_{t+1}; -1 = <|empty|>, completion, or no covert head */
  float covert_prob;
  int covert_complete;      /* completion trigger */
  int reflex_best_act;      /* best non-NONE reflex class, -1 when inert */
  float reflex_best_score;
  int reflex_act;           /* triggered class, -1 when under threshold */
  float reflex_score;
  int reflex_subframe;      /* 0..3 */
  int silent;               /* pi_t == SILENT (silence prototype emitted) */
  int dit_ran;              /* 1 when the 5-step DiT ran this tick */
  int kv_offset;            /* current KV ring occupancy */
  int kv_compactions;       /* compactions since reset */
  int slots;                /* causal slots pushed into the trunk this tick */
  int64_t tick;
  double aec_erle_db;
  double tick_ms;
  /* AEC'd, resampled 44.1 kHz capture for this tick (owned by the engine, valid
   * until the next fvd_tick call). 3528 samples. */
  const float* user_44k;
  size_t user_44k_len;
} fvd_tick_out_t;

fvd_config_t fvd_config_default(void);

/* Loads <duplex_dir>/duplex_heads.safetensors, the trunk, the flow DiT and the
 * AudioVAE. Returns NULL and fills err_buf on failure (a missing head
 * checkpoint fails before the trunk is loaded). */
fvd_engine_t* fvd_engine_create(const fvd_config_t* cfg, char* err_buf, size_t err_cap);
void fvd_engine_destroy(fvd_engine_t* eng);

/* Pins the 4 persona/voice sink tokens and starts the KV ring. `sink_embeds` is
 * 4 x 896 floats, or NULL to embed the first four tokens of the persona prompt. */
int fvd_prefill(fvd_engine_t* eng, const float* sink_embeds, char* err_buf, size_t err_cap);

/* Runs one 80 ms duplex tick. */
int fvd_tick(fvd_engine_t* eng, const fvd_tick_in_t* in, fvd_tick_out_t* out,
              char* err_buf, size_t err_cap);

/* Speaker block of the last fvd_tick, once per tick: decodes m_t through the
 * streaming AudioVAE decoder, applies the v_t gain envelope and resamples to
 * 48 kHz. The decoder holds one latent of lookahead, so the block is the audio
 * of the previous tick's latent (silence after fvd_prefill). Writes 3840
 * samples; `pcm48_cap` must be at least 3840. */
int fvd_render_output(fvd_engine_t* eng, float* pcm48, size_t pcm48_cap, size_t* pcm48_len,
                       char* err_buf, size_t err_cap);

/* Clears the KV ring, the front end and the tick state; call fvd_prefill again. */
int fvd_reset(fvd_engine_t* eng, char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
