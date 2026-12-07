// Fornace Voice Duplex: native 80 ms (12.5 Hz) full-duplex tick engine.
//
// Per tick t (one 80 ms CoreAudio block):
//
//   raw mic 48 kHz ──► PBFDAF linear AEC ──► 147/160 polyphase ASRC ──► 3528
//   raw far 48 kHz ──┘   (linear, no AGC)      (phase continuous)     samples
//                                                                        │
//      kappa_t of the tick (log RMS dBFS, crest, band SNR, DRR proxy)  ◄─┤
//      streaming AudioVAE encoder: u_t [1,1,64], h_50hz [1,4,896]      ◄─┘
//                    │
//   X_t = [ A(u_t) + E_kappa(kappa_t) + s_user ,                      slot 0
//           E_text(c_{t,1}) + s_s2 ,                                  slot 1
//           E_text(c_{t,2}) + s_s2 ,                                  slot 2
//           A(m_{t-1}) + E_pi(pi_{t-1}) + E_f0(f0_{t-1}) + s_self ]   last slot
//                    │  batch-2 aggregator on [u_t ; m_{t-1}]
//                    ▼
//   24L Lm trunk, 8k rolling KV ring with 4 pinned sink tokens ──► z_t [1,1,896]
//                    │
//   heads: vocal act pi_t (8) | user state a_t (3) | loudness v_t (dBFS)
//          | sub-patch F0 contour [4] | user emotion e_t (7)
//          | covert text token c_{t+1} + completion trigger (when the checkpoint has one)
//          | 50 Hz reflex pre-trigger on h_50hz
//                    │
//   pi_t == SILENT  ->  learned silence prototype mu_sil [1,1,64], no DiT
//   otherwise       ->  5-step EPSS flow DiT (CFG 2.0) conditioned on
//                       z_t + E_pi(pi_t) + E_f0(f0_t) + E_emo(empathy(e_t))
//                    │
//   render: streaming AudioVAE decoder (one latent of lookahead: m_t completes
//   the audio of tick t-1) ──► v_t gain envelope ──► 44.1 -> 48 kHz DAC block

#pragma once

#include <mlx/mlx.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "common/util.h"
#include "duplex/front_end.h"
#include "duplex/kv_ring.h"
#include "model/aggregator.h"
#include "model/flow_dit.h"
#include "model/lm_trunk.h"
#include "model/vae_decoder.h"
#include "model/vae_encoder.h"

namespace mx = mlx::core;

namespace fornace_voice {

// ---------------------------------------------------------------------------
// Behavioural vocabulary
// ---------------------------------------------------------------------------

// 8-class vocal act.
enum VocalAct : int {
  kVocalActSilent = 0,
  kVocalActBackchannel = 1,
  kVocalActHoldFloor = 2,
  kVocalActYield = 3,
  kVocalActLaughGasp = 4,
  kVocalActComplete = 5,
  kVocalActSelfRepair = 6,
  kVocalActMimic = 7,
  kNumVocalActs = 8,
};

// 3-class user state (nothing / listener noise / turn claim).
enum UserPresence : int {
  kUserPresenceNone = 0,
  kUserPresenceBackchannel = 1,
  kUserPresenceTurnClaim = 2,
  kNumUserPresence = 3,
};

// 7 user emotions carried by the acoustics alone.
enum UserEmotion : int {
  kEmotionNeutral = 0,
  kEmotionJoy = 1,
  kEmotionAmusement = 2,
  kEmotionSadness = 3,
  kEmotionStress = 4,
  kEmotionAnger = 5,
  kEmotionTired = 6,
  kNumEmotions = 7,
};

// 7 response emotions: the DiT conditioning target that e_t maps onto, so the
// model answers a sad user with a warm/calm voice instead of imitating the
// sadness.
enum ResponseEmotion : int {
  kResponseNeutral = 0,
  kResponseWarmCalm = 1,
  kResponseEnthusiastic = 2,
  kResponseGentle = 3,
  kResponsePlayful = 4,
  kResponseSteadySupport = 5,
  kResponseDefusing = 6,
  kNumResponseEmotions = 7,
};

// Reflex head classes.
enum ReflexClass : int {
  kReflexNone = 0,
  kReflexLaughGasp = 1,
  kReflexComplete = 2,
  kNumReflexClasses = 3,
};

const char* vocal_act_name(int act);
// Empathetic response conditioning for a perceived user emotion.
int empathy_response(int user_emotion);
// True when pi_t makes the model emit audio (everything except SILENT).
bool act_emits_audio(int act);

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct DuplexConfig {
  std::string model_dir = default_model_dir();
  std::string duplex_dir = default_duplex_dir();  // holds duplex_heads.safetensors
  mx::Dtype dtype = mx::bfloat16;

  int kv_capacity = 8192;  // rolling KV ring capacity in tokens
  int kv_sinks = 4;        // pinned persona/voice sink tokens at indices [0..3]
  int kv_headroom = 8;     // slots reserved per tick before a compaction

  int flow_steps = 5;      // EPSS steps (5/10 compiled; 1/2 compiled when MeanFlow weights loaded)
  float cfg_scale = 2.0f;  // CFG scale
  int covert_slots = 2;    // System-2 text slots per tick (k <= 2, used in 4-slot mode)
  int covert_vocab = 512;  // conversational sub-vocab rows of a covert text head
  int slot_mode = 4;       // 4 = legacy 4-slot interleaved; 1 = Haru-style 1-slot 3-stream additive

  float reflex_threshold = 0.55f;   // softmax probability that pre-empts the gate
  bool reflex_override = true;      // let a reflex hit run the DiT on a silent tick
  float yield_cost_lambda = 1.0f;   // weight of the asymmetric yield cost
  // System-2 self-feed: re-inject the previous covert token into slot 1 when the
  // queue is idle. Slot 1 carries the trunk's own <|endoftext|> embedding when
  // nothing is queued.
  bool self_feed_covert = false;

  uint64_t seed = 42;
  std::string persona =
      "You are Fornace Voice, a warm Italian and English conversation partner.";
};

// ---------------------------------------------------------------------------
// Tick I/O
// ---------------------------------------------------------------------------

struct DuplexHeadsOut {
  int act = kVocalActSilent;               // pi_t (after override)
  int natural_act = kVocalActSilent;       // pi_t the head/prior/cost chose
  bool forced = false;                     // act came from DuplexTickInput::force_act
  std::vector<float> act_logits;           // [8] raw head logits
  std::vector<float> act_scores;           // [8] logits + act prior - yield cost
  int user_presence = kUserPresenceNone;   // a_t
  std::vector<float> user_probs;           // [3]
  float gain_db = 0.0f;                    // v_t, [-20, +12]
  std::array<float, 4> f0_hz{{0.0f, 0.0f, 0.0f, 0.0f}};  // sub-patch F0 contour
  int emotion = kEmotionNeutral;              // e_t (user)
  int response_emotion = kResponseNeutral;    // empathy(e_t) DiT conditioning
  std::vector<float> emotion_probs;        // [7]
  int32_t covert_token = -1;               // c_{t+1}; -1 = <|empty|>, completion or no covert head
  float covert_prob = 0.0f;
  bool covert_complete = false;            // completion trigger
  int reflex_best_act = -1;                // best non-NONE class (-1 when NONE wins)
  float reflex_best_score = 0.0f;          // its softmax probability
  int reflex_act = -1;                     // == reflex_best_act once triggered
  float reflex_score = 0.0f;
  int reflex_subframe = -1;                // 0..3 within the 80 ms tick
  bool reflex_fired = false;               // overrode the silence gate
  bool silent = false;                     // pi_t == SILENT
};

struct DuplexTickInput {
  // One 80 ms HAL block of raw mic and the post-gain DAC reference (48 kHz).
  const float* mic_48k = nullptr;
  const float* far_48k = nullptr;
  // System-2 covert text queue for this tick; -1 means <|empty|>.
  int32_t covert_ids[2] = {-1, -1};
  int n_covert = 0;
  // Forced vocal act (-1 = let the heads decide), for recovery rollouts and to
  // drive the DiT and silence paths deterministically.
  int force_act = -1;
};

// Readout of the 50 Hz reflex head (no trunk, no DiT).
struct ReflexProbe {
  int best_act = -1;      // -1, LAUGH_GASP or COMPLETE
  float best_score = 0.0f;
  int subframe = -1;
  int n_subframes = 0;
  std::array<std::array<float, kNumReflexClasses>, 4> probs{};
};

struct DuplexTickOutput {
  DuplexHeadsOut heads;
  mx::array latent = mx::array(0.0f);  // m_t [1,1,64]
  mx::array z = mx::array(0.0f);       // z_t [1,1,896]
  mx::array u_t = mx::array(0.0f);     // encoder latent of the user tick [1,1,64]
  mx::array h_50hz = mx::array(0.0f);  // encoder 50 Hz hidden states [1,4,896]
  std::array<float, 64> latent_values{};
  int64_t tick = 0;
  int slots = 0;          // causal slots pushed into the trunk this tick
  bool dit_ran = false;
  AcousticCondition kappa;
  double aec_erle_db = 0.0;
  int kv_offset = 0;
  int kv_compactions = 0;
  // AEC'd, resampled user audio for this tick (owned by the engine, valid until
  // the next tick call).
  const float* user_44k = nullptr;
  size_t user_44k_len = 0;
  double tick_ms = 0.0;
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

class FornaceVoiceDuplex {
 public:
  // Loads <duplex_dir>/duplex_heads.safetensors, the trunk, the flow DiT, the
  // aggregator and the AudioVAE encoder and decoder; throws (before the trunk
  // load) when the head checkpoint is missing or incomplete.
  void load(const DuplexConfig& cfg);
  void reset();
  // Pins the 4 persona/voice sink tokens. `sink_embeds` is [1,4,896]; when null
  // the first four tokens of `cfg.persona` are embedded through the trunk's own
  // tokenizer and embedding table.
  void prefill(const mx::array* sink_embeds = nullptr);

  // One 80 ms tick, written into `out`, whose vectors keep their capacity across
  // ticks (the C ABI reuses one output, so a live loop never allocates).
  void tick_into(const DuplexTickInput& in, DuplexTickOutput& out);
  // Convenience wrapper returning a fresh output.
  DuplexTickOutput tick(const DuplexTickInput& in);

  // Reflex head readout on the four sub-frames of a tick ([1,4,896]).
  ReflexProbe probe_reflex(const mx::array& h_50hz) const;
  // Same head on a single 20 ms sub-frame ([1,1,896] or [896]), for running the
  // pre-trigger at the full 50 Hz cadence as the encoder emits it.
  ReflexProbe reflex_step(const mx::array& h_subframe) const;
  void set_reflex_threshold(float threshold) { cfg_.reflex_threshold = threshold; }

  // Speaker block of the last tick, once per tick: decodes m_t through the
  // streaming AudioVAE decoder, whose lookahead completes the audio of the
  // previous latent (silence on the first tick after a reset), applies that
  // latent's v_t gain envelope and resamples to one 48 kHz HAL block.
  void render_output(std::vector<float>& pcm48);

  bool loaded() const { return loaded_; }
  const DuplexKvRing& ring() const { return ring_; }
  // Number of parameters owned by the duplex heads (excludes trunk/flow/embed).
  int64_t head_parameter_count() const;
  // Bitwise check that the 4 pinned sink tokens survived every ring rotation.
  bool kv_sinks_intact() const { return ring_.sinks_intact(cache_); }
  // Live rolling KV cache (read-only; diagnostics and phase checks).
  const KVCache& kv_cache() const { return cache_; }
  const mx::array& silence_prototype() const { return mu_sil_; }
  const std::vector<float>& act_prior_log() const { return act_prior_log_; }

 private:
  struct HeadWeights {
    mx::array act_w = mx::array(0.0f), act_b = mx::array(0.0f);    // [896,8]  [8]
    mx::array user_w = mx::array(0.0f), user_b = mx::array(0.0f);  // [896,3]  [3]
    mx::array loud_w = mx::array(0.0f), loud_b = mx::array(0.0f);  // [896,1]  [1]
    mx::array f0_w = mx::array(0.0f), f0_b = mx::array(0.0f);      // [896,4]  [4]
    mx::array emo_w = mx::array(0.0f), emo_b = mx::array(0.0f);    // [896,7]  [7]
    mx::array covert_w = mx::array(0.0f);                          // [896,V+2], optional
    mx::array reflex_w0 = mx::array(0.0f), reflex_b0 = mx::array(0.0f);  // [896,H] [H]
    mx::array reflex_w1 = mx::array(0.0f), reflex_b1 = mx::array(0.0f);  // [H,3]   [3]
    mx::array e_kappa = mx::array(0.0f);    // [4,896]
    mx::array e_kappa_b = mx::array(0.0f);  // [896]
    mx::array e_pi = mx::array(0.0f);       // [8,896]
    mx::array e_f0 = mx::array(0.0f);       // [4,896]
    mx::array e_f0_b = mx::array(0.0f);     // [896]
    mx::array e_emo = mx::array(0.0f);      // [7,896]
  };

  void load_heads();
  void load_covert_vocab();
  // Builds the fused readout graphs: one [896, act|user|loud|f0|emo(|covert)]
  // projection for every behavioural head plus the compiled reflex MLP.
  void build_readout_graphs();
  mx::array embed_text_row(int32_t id) const;
  mx::array e_pi_row(int act) const;
  mx::array e_emo_row(int emotion) const;
  int decode_act(const float* logits, int user_presence) const;
  mx::array reflex_logits_of(const mx::array& h_in) const;
  ReflexProbe decode_reflex(const float* logits, int n) const;

  DuplexConfig cfg_;
  bool loaded_ = false;
  bool prefilled_ = false;
  bool has_covert_head_ = false;
  int64_t ticks_ = 0;

  LmBackbone trunk_;
  FlowDiT flow_;
  LatentAggregator aggregator_;
  VaeEncoder encoder_;
  VaeDecoder decoder_;
  KVCache cache_;
  DuplexKvRing ring_;
  DuplexFrontEnd front_;
  EncoderStreamState encoder_state_;
  DecoderStreamState decoder_state_;

  std::vector<int32_t> covert_ids_;          // covert head row -> vocabulary id

  HeadWeights heads_;
  mx::array s_user_ = mx::array(0.0f);       // [1,1,896]
  mx::array s_s2_ = mx::array(0.0f);         // [1,1,896]
  mx::array s_self_ = mx::array(0.0f);       // [1,1,896]
  mx::array empty_embed_ = mx::array(0.0f);  // [1,1,896] learned <|empty|>
  mx::array mu_sil_ = mx::array(0.0f);       // [1,1,64] learned silence prototype
  std::vector<float> act_prior_log_;         // [8]
  // [act][user state] decision-theoretic cost subtracted from the act score.
  std::array<std::array<float, kNumUserPresence>, kNumVocalActs> yield_cost_{{}};

  mx::array prev_latent_ = mx::array(0.0f);  // [1,1,64]
  mx::array prev_f0_ = mx::array(0.0f);      // [1,1,4] f0_{t-1} for slot 3
  bool have_prev_ = false;
  int prev_act_ = kVocalActSilent;
  int32_t prev_covert_ = -1;

  std::vector<float> user_44k_;
  AcousticCondition kappa_;
  int32_t tick_seed_state_ = 0;

  // Render state: the latent of the last tick with its v_t decision, waiting
  // for render_output, and the decision of the latent whose audio the decoder
  // completes next (one latent behind).
  struct GainDecision {
    float gain_db = 0.0f;
    bool silent = false;
  };
  bool render_pending_ = false;
  GainDecision tick_gain_;
  GainDecision held_gain_;
  std::vector<float> speaker_44k_;

  // Head widths of the fused readout, in embedding order; the covert head, when
  // present, is last and takes the remainder of the row.
  static constexpr int kHeadSlots = static_cast<int>(kNumVocalActs) +
                                    static_cast<int>(kNumUserPresence) + 1 + 4 +
                                    static_cast<int>(kNumEmotions);  // act|user|loud|f0|emo = 23
  int head_logits_width_ = 0;
  // Compiled single-addmm head projection and compiled reflex MLP, traced once
  // at load so a tick is one Metal program per stage.
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> head_proj_;
  std::function<std::vector<mx::array>(const std::vector<mx::array>&)> reflex_mlp_;
  // slot_parts reused across ticks (capacity 4 after the first tick).
  std::vector<mx::array> slot_parts_;
};

}  // namespace fornace_voice
