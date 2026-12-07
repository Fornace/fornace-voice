/* Fornace Voice 0.5B synthesis engine, C ABI. */
#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Sentinel values for fv_request_t generation knobs: the engine substitutes
// the corresponding value from the model's generation.json. Any other value is
// an explicit per-call override.
#define FV_GENERATION_INHERIT_FLOAT (-INFINITY)
#define FV_GENERATION_INHERIT_INT (-2147483647 - 1)

// fv_request_t.speaker_slot values.
#define FV_SPEAKER_DEFAULT 0    // the task's own layout (see speaker_slot)
#define FV_SPEAKER_ZERO 1       // speaker block with a zeroed slot
#define FV_SPEAKER_NONE (-1)    // no speaker block

// fv_request_t.use_prompt_latent values.
// Undirected TTS clones both timbre and cadence from the cached voice's reference
// recording (1); directed requests (freeform, emotion, basic, voice_design, ip,
// dialect) were trained without <audioPatch> tokens and default to speaker
// embedding only (0) so the reference clip's prosody does not override direction.
#define FV_PROMPT_LATENT_DEFAULT (-1)

// An engine holds the mapped checkpoint, the compiled graphs and the KV cache of
// the synthesis in flight: it runs one fv_synthesize call at a time. Give each
// thread its own engine: fv_engine_create maps the checkpoint rather than
// copying it, so a second engine costs the weights' page cache, not another copy.
typedef struct fv_engine fv_engine_t;

typedef struct {
  const char* model_dir;   // NULL or "": $HOME/Models/fornace-voice-current
  const char* dtype;       // "bf16" (default), "fp16" or "fp32"
} fv_config_t;

typedef struct {
  // Case-insensitive: "tts" (default) and "multilingual" are plain synthesis;
  // "freeform", "voice_design", "ip", "emotion", "basic", "dialect" add an
  // instruction. Any other name is rejected.
  const char* task;
  // Text to synthesize (may include [Laughter], [Sigh], [Breathing], etc.). Text over about 12 words (24 CJK
  // characters) is synthesized in fragments cut at its punctuation and joined: in one piece the model starts to
  // hold narrow tones after about 4 s. Every fragment before the last is trimmed of trailing silence.
  const char* text;
  const char* language_id;   // "en", "zh", "ja", "ko", "de", "fr", "es", "it" (or the full name), or NULL
  const char* voice_ref;     // Voice from <model_dir>/voices/voices_manifest.json (e.g. "en-claire", "it-chiara"), or NULL
  int use_prompt_latent;     // FV_PROMPT_LATENT_DEFAULT (-1): 1 for undirected TTS, 0 when directed; 1 or 0 forces
  // FV_SPEAKER_DEFAULT: freeform without a voice_ref gets no speaker block, ip and
  // voice_design get a zeroed slot; otherwise a voice_ref fills the slot with its
  // speaker row, and without one there is no speaker block.
  int speaker_slot;
  const char* ip_voice;      // Built-in IP voice e.g. "US_Emma", "US_James", "US_Stella", "UK_George", "UK_Charlotte", "灵小萌", "灵信远_高兴"
  const char* instruction;   // Raw freeform instruction (for task="freeform")
  const char* style;         // Style description (for task="voice_design")
  const char* emotion;       // happy/sad/angry/fearful/disgusted/surprised/neutral (or Italian/Mandarin: "高兴", "悲伤", "愤怒", "恐惧", "厌恶", "惊讶", "中性")
  const char* speed;         // slow/medium/fast (or Italian/Mandarin: "慢速", "中速", "快速")
  const char* pitch;         // low/medium/high (or Italian/Mandarin: "低", "中", "高")
  const char* volume;        // low/medium/high (or Italian/Mandarin: "低", "中", "高")
  const char* dialect;       // "cantonese" or "chuanyu dialect"
  float cfg_scale;           // Inherit from generation.json unless set explicitly
  int flow_steps;            // Inherit from generation.json unless set explicitly
  float sigma;               // Inherit from generation.json unless set explicitly
  float temperature;         // Inherit from generation.json unless set explicitly
  int max_decode_steps;      // Inherit from generation.json unless set explicitly
  uint64_t seed;             // Default: 42
  int trim_silence;          // Default: 1 (settings come from generation.json)
} fv_request_t;

typedef struct {
  int sample_rate;
  float cfg_scale;
  int flow_steps;
  float sigma;
  float temperature;
  float sway_sampling_coef;
  int use_epss;
  int max_decode_steps;
  int max_cache_len;
  float stop_threshold;
  int min_decode_steps;
  float silence_frame_seconds;
  float silence_threshold;
  float silence_tail_seconds;
  // Decode steps actually available for this request: min(max_decode_steps,
  // max_cache_len - prompt tokens), the smallest over the fragments. max_decode_steps
  // above is the declared ceiling; this is the applied budget.
  int applied_decode_steps;
} fv_generation_t;

typedef struct {
  float* pcm;                // Caller frees with fv_free_pcm()
  size_t num_samples;        // At 44100 Hz
  int sample_rate;           // 44100
  int latent_steps;          // Number of 80 ms latent steps generated
  int text_fragments;        // Pieces the text was synthesized in (1: not split)
  double prefill_ms;
  double ar_flow_ms;
  double vae_decode_ms;
  double total_ms;
  double duration_s;
  double rtf;
  fv_generation_t generation;  // Effective settings used for this synthesis
} fv_result_t;

fv_config_t fv_config_default(void);
fv_request_t fv_request_default(void);
fv_engine_t* fv_engine_create(const fv_config_t* cfg, char* err_buf, size_t err_cap);
void fv_engine_destroy(fv_engine_t* eng);
// Expressive prosody is always active in fv_synthesize_expressive* (strict 2-step MeanFlow,
// emotion-coherent 4-axis cadence, inline <f>/<s>/<p> rhythm tags, and 5 ms cosine joins).
#define FV_RHYTHM_CONVERSATIONAL 1

// Streaming clause callback. Returning 0 aborts remaining clauses immediately (e.g. barge-in).
typedef int (*fv_pcm_chunk_cb_t)(const float* pcm, size_t num_samples, int sample_rate,
                                  int clause_index, int is_final, void* user);

int fv_synthesize(fv_engine_t* eng, const fv_request_t* req, fv_result_t* out, char* err_buf, size_t err_cap);
// True sub-clause frame-streaming synthesis using VaeDecoder::decode_tick_80ms live inside the AR loop.
// Emits bit-exact 44.1 kHz PCM after `emit_ticks` 80 ms ticks (<=0 defaults to 2 = 160 ms first grain)
// and aborts immediately between 80 ms steps when `cb` returns 0.
int fv_synthesize_stream(fv_engine_t* eng, const fv_request_t* req, int emit_ticks,
                          fv_pcm_chunk_cb_t cb, void* user, fv_result_t* out_summary,
                          char* err_buf, size_t err_cap);
// Prepare only causal pre-utterance rows at character selection. No text or audio is generated.
int fv_prepare_expressive_voice(fv_engine_t* eng, const fv_request_t* req,
                                 char* err_buf, size_t err_cap);
int fv_synthesize_expressive(fv_engine_t* eng, const fv_request_t* req, int rhythm_mode,
                              fv_result_t* out, char* err_buf, size_t err_cap);
int fv_synthesize_expressive_stream(fv_engine_t* eng, const fv_request_t* req, int rhythm_mode,
                                     fv_pcm_chunk_cb_t cb, void* user, fv_result_t* out_summary,
                                     char* err_buf, size_t err_cap);
// Returns 1 if text has inline rhythm tags (<f>/<s>/<p>) or multi-clause conversational structure.
int fv_text_has_rhythm_cues(const char* utf8_text);
// Seconds of audio in each spliced piece of the last synthesis on this engine, in order. Returns the number of pieces
// and writes at most `cap` of them to `out` (which may be null). A piece that runs past about 3 s is where the voice
// starts to degrade: callers that hand audio to a listener check the longest value (docs/engine.md, "Long text").
int fv_last_piece_seconds(const fv_engine_t* eng, float* out, int cap);
int fv_save_wav(const char* path, const float* pcm, size_t num_samples, int sample_rate);
void fv_free_pcm(float* pcm);

// External 896-d FlowDiT conditioning stream (e.g. Scintilla PLATOKEY v2 10240->896 projections).
// Reuses the loaded fv_engine_t (FlowDiT + LatentAggregator + AudioVAE + stop_head) while
// bypassing Lm trunk execution completely. Pure C ABI with zero external runtime dependencies.
typedef struct fv_cond_stream fv_cond_stream_t;

typedef struct {
  float cfg_scale;        // FV_GENERATION_INHERIT_FLOAT -> generation.json cfg_scale
  int flow_steps;         // FV_GENERATION_INHERIT_INT   -> generation.json flow_steps (2 for MeanFlow)
  float sigma;            // FV_GENERATION_INHERIT_FLOAT -> generation.json sigma
  float temperature;      // FV_GENERATION_INHERIT_FLOAT -> generation.json temperature
  uint64_t seed;          // PRNG seed for FlowDiT noise [1,1,64] (default: 42)
  int emit_ticks;         // <=0 defaults to 1 on CPU (immediate 80ms+80ms opening pair), 2 on GPU
  int trim_silence;       // 0 for live Talk (consumer trims), 1 for offline trailing-silence trim
  int use_native_stop;    // 1 = evaluate Fornace Voice stop_head on cond_896 via stop_probs_direct; 0 = caller stop only
} fv_cond_stream_opts_t;

fv_cond_stream_opts_t fv_cond_stream_opts_default(void);

fv_cond_stream_t* fv_cond_stream_begin(fv_engine_t* eng,
                                         const fv_cond_stream_opts_t* opts,
                                         fv_pcm_chunk_cb_t cb, void* user,
                                         char* err_buf, size_t err_cap);

// Push one 896-d FlowDiT conditioning vector (float32[896]).
// Optional nullable outputs: out_stop_prob (float), out_latent_64 (float[64]),
// out_next_embed_896 (float[896], aggregated audio context embedding for closed-loop next-tick feeding).
// Passing cond_896 == NULL with is_final != 0 flushes previously pushed latents without adding a new step.
// Returns: 1 = continue, 0 = callback aborted (barge-in) or stream finished (is_final != 0), -1 = error.
int fv_cond_stream_step_f32(fv_cond_stream_t* s, const float* cond_896,
                             int is_final, float* out_stop_prob, float* out_latent_64,
                             float* out_next_embed_896,
                             char* err_buf, size_t err_cap);

// IEEE-754 binary16 variant (uint16_t[896]) of fv_cond_stream_step_f32.
int fv_cond_stream_step_f16(fv_cond_stream_t* s, const uint16_t* cond_896_fp16,
                             int is_final, float* out_stop_prob, float* out_latent_64,
                             float* out_next_embed_896,
                             char* err_buf, size_t err_cap);

// Convenience batch entry point for precomputed [n_steps, 896] float32 conditioning.
// Returns 1 on success (including clean barge-in abort), 0 on error.
int fv_synthesize_from_cond_f32(fv_engine_t* eng, const float* cond_n_x_896, int n_steps,
                                 const fv_cond_stream_opts_t* opts,
                                 fv_pcm_chunk_cb_t cb, void* user,
                                 fv_result_t* out_summary, char* err_buf, size_t err_cap);

void fv_cond_stream_end(fv_cond_stream_t* s);

#ifdef __cplusplus
}
#endif
