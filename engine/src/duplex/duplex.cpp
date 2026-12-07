#include "duplex/duplex.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/dims.h"
#include "common/json.h"

namespace fornace_voice {
namespace {

constexpr int kSubframes = 4;

// Slot 1 carries the trunk's own <|endoftext|> embedding when the System-2
// queue is idle, as the head trainer does (empty_text_emb = embed_tokens[151643]).
constexpr int32_t kEmptyTextToken = 151643;

std::vector<float> to_vec(const mx::array& a) {
  mx::array f = mx::astype(mx::reshape(a, {static_cast<int>(a.size())}), mx::float32);
  f.eval();
  const float* p = f.data<float>();
  return std::vector<float>(p, p + f.size());
}

// Softmax into a caller buffer; the tick reads every head logit straight out of
// one host flat buffer, so nothing on this path may allocate.
void softmax_into(const float* logits, int n, float* out) {
  if (n <= 0) return;
  float m = logits[0];
  for (int i = 1; i < n; ++i) m = std::max(m, logits[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    out[i] = std::exp(logits[i] - m);
    sum += out[i];
  }
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(out[i] / sum);
}

int argmax(const std::vector<float>& v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

// Empathy map: answer a sad user with a warm/calm voice, never imitate.
constexpr int kEmpathyMap[kNumEmotions] = {
    kResponseNeutral,        // neutral
    kResponseEnthusiastic,   // joy
    kResponsePlayful,        // amusement
    kResponseWarmCalm,       // sadness
    kResponseSteadySupport,  // stress
    kResponseDefusing,       // anger
    kResponseGentle,         // tired
};

}  // namespace

const char* vocal_act_name(int act) {
  switch (act) {
    case kVocalActSilent: return "SILENT";
    case kVocalActBackchannel: return "BACKCHANNEL";
    case kVocalActHoldFloor: return "HOLD_FLOOR";
    case kVocalActYield: return "YIELD";
    case kVocalActLaughGasp: return "LAUGH_GASP";
    case kVocalActComplete: return "COMPLETE";
    case kVocalActSelfRepair: return "SELF_REPAIR";
    case kVocalActMimic: return "MIMIC";
    default: return "?";
  }
}

int empathy_response(int user_emotion) {
  if (user_emotion < 0 || user_emotion >= kNumEmotions) return kResponseNeutral;
  return kEmpathyMap[user_emotion];
}

bool act_emits_audio(int act) { return act != kVocalActSilent; }

// ---------------------------------------------------------------------------
// FornaceVoiceDuplex
// ---------------------------------------------------------------------------

void FornaceVoiceDuplex::load(const DuplexConfig& cfg) {
  cfg_ = cfg;
  loaded_ = false;
  prefilled_ = false;

  // Asymmetric yield cost: giving up the floor while the user only backchannels
  // is four times more expensive than yielding to a real turn claim.
  for (auto& row : yield_cost_) row.fill(0.0f);
  yield_cost_[kVocalActYield][kUserPresenceNone] = 2.0f;
  yield_cost_[kVocalActYield][kUserPresenceBackchannel] = 4.0f;
  yield_cost_[kVocalActYield][kUserPresenceTurnClaim] = 1.0f;

  // The head checkpoint is read first, so a missing or incomplete one fails
  // before the 2.8 GB trunk load.
  load_heads();
  trunk_.load(cfg_.model_dir, cfg_.dtype);
  {
    const WeightMap weights = load_model_weights(cfg_.model_dir);
    flow_.load(weights, cfg_.dtype);
    aggregator_.load(weights, cfg_.dtype);
    encoder_.load(weights, cfg_.dtype);
    decoder_.load(weights, cfg_.dtype);
  }
  load_covert_vocab();
  build_readout_graphs();

  front_.init(48000, 3840, kTickSamples);

  // Warm the compiled flow graphs once. mx::compile materialises its Metal
  // program on the first call, so without this the first speaking tick after the
  // prefill carries the whole compile cost. Running the graph on zeros is a
  // pure warm-up: no state, no RNG, no output is kept.
  if (flow_.supports_compiled_graph(cfg_.flow_steps)) {
    mx::array zc = mx::zeros({1, 1, kLmHidden}, cfg_.dtype);
    mx::array hc = mx::zeros({1, 1, kLatentDim}, cfg_.dtype);
    mx::array nc = mx::zeros({1, 1, kLatentDim}, cfg_.dtype);
    auto warm_latent = flow_.sample_latent_compiled(zc, hc, nc, cfg_.flow_steps, cfg_.cfg_scale);
    // The tick's batch-2 aggregator pair: traced once here, reused by every tick.
    auto warm_agg = aggregator_.aggregate_compiled(mx::zeros({2, 1, kLatentDim}, cfg_.dtype));
    mx::eval({warm_latent, warm_agg});
  }
  loaded_ = true;
  reset();
}

// duplex_heads.safetensors, one key per tensor ([out, in] for Linear weights):
//   vocal_act.{weight,bias}  user_state.{weight,bias}  loudness.{weight,bias}
//   f0.{weight,bias}  emotion.{weight,bias}  reflex.{w0,b0,w1,b1} (SiLU MLP)
//   E_kappa.{weight,bias}  E_pi.weight  E_f0.{weight,bias}  e_emo
//   s_user  s_s2  s_self  empty_s2_emb  mu_sil  act_prior_log
//   covert_text.weight (optional; without it the covert readout is off)
void FornaceVoiceDuplex::load_heads() {
  const std::string path = cfg_.duplex_dir + "/duplex_heads.safetensors";
  if (!std::ifstream(path, std::ios::binary).good()) {
    throw std::runtime_error("FornaceVoiceDuplex: head checkpoint missing: " + path);
  }
  auto loaded = mx::load_safetensors(path);
  const auto& w = loaded.first;
  const mx::Dtype dt = cfg_.dtype;

  auto find = [&](const char* key) -> const mx::array& {
    auto it = w.find(key);
    if (it == w.end()) {
      throw std::runtime_error("FornaceVoiceDuplex: " + path + " has no tensor '" + key + "'");
    }
    return it->second;
  };
  auto get = [&](const char* key, const mx::Shape& shape) {
    const mx::array& src = find(key);
    require_shape(src, shape, std::string("FornaceVoiceDuplex: head tensor '") + key + "'");
    return mx::astype(src, dt);
  };
  // Linear weight [out, in] -> [in, out] for addmm.
  auto linear_w = [&](const char* key, int out_rows, int in_cols) {
    return mx::transpose(get(key, {out_rows, in_cols}));
  };
  // Row tables: (n,) or [1, 1, n] -> [1, 1, n].
  auto row = [&](const char* key, int n) {
    const mx::array& src = find(key);
    if (src.size() != static_cast<size_t>(n) || src.ndim() < 1 || src.ndim() > 3) {
      throw std::runtime_error(std::string("FornaceVoiceDuplex: head tensor '") + key + "' must hold " +
                               std::to_string(n) + " values");
    }
    return mx::reshape(mx::astype(src, dt), {1, 1, n});
  };

  heads_.act_w = linear_w("vocal_act.weight", kNumVocalActs, kLmHidden);
  heads_.act_b = get("vocal_act.bias", {kNumVocalActs});
  heads_.user_w = linear_w("user_state.weight", kNumUserPresence, kLmHidden);
  heads_.user_b = get("user_state.bias", {kNumUserPresence});
  heads_.loud_w = linear_w("loudness.weight", 1, kLmHidden);
  heads_.loud_b = get("loudness.bias", {1});
  heads_.f0_w = linear_w("f0.weight", kSubframes, kLmHidden);
  heads_.f0_b = get("f0.bias", {kSubframes});
  heads_.emo_w = linear_w("emotion.weight", kNumEmotions, kLmHidden);
  heads_.emo_b = get("emotion.bias", {kNumEmotions});
  const int reflex_hidden = find("reflex.w0").ndim() == 2 ? find("reflex.w0").shape(0) : 0;
  heads_.reflex_w0 = linear_w("reflex.w0", reflex_hidden, kLmHidden);
  heads_.reflex_b0 = get("reflex.b0", {reflex_hidden});
  heads_.reflex_w1 = linear_w("reflex.w1", kNumReflexClasses, reflex_hidden);
  heads_.reflex_b1 = get("reflex.b1", {kNumReflexClasses});
  heads_.e_kappa = linear_w("E_kappa.weight", kLmHidden, 4);
  heads_.e_kappa_b = get("E_kappa.bias", {kLmHidden});
  heads_.e_pi = get("E_pi.weight", {kNumVocalActs, kLmHidden});
  heads_.e_f0 = linear_w("E_f0.weight", kLmHidden, kSubframes);
  heads_.e_f0_b = get("E_f0.bias", {kLmHidden});
  heads_.e_emo = get("e_emo", {kNumResponseEmotions, kLmHidden});
  s_user_ = row("s_user", kLmHidden);
  s_s2_ = row("s_s2", kLmHidden);
  s_self_ = row("s_self", kLmHidden);
  empty_embed_ = row("empty_s2_emb", kLmHidden);
  mu_sil_ = row("mu_sil", kLatentDim);
  // The prior enters the host-side act score in float32, never the compute dtype.
  const mx::array& prior = find("act_prior_log");
  require_shape(prior, {kNumVocalActs}, "FornaceVoiceDuplex: head tensor 'act_prior_log'");
  act_prior_log_ = to_vec(mx::astype(prior, mx::float32));

  has_covert_head_ = w.count("covert_text.weight") > 0;
  std::vector<mx::array> all = {
      heads_.act_w, heads_.act_b, heads_.user_w, heads_.user_b, heads_.loud_w, heads_.loud_b,
      heads_.f0_w, heads_.f0_b, heads_.emo_w, heads_.emo_b,
      heads_.reflex_w0, heads_.reflex_b0, heads_.reflex_w1, heads_.reflex_b1,
      heads_.e_kappa, heads_.e_kappa_b, heads_.e_pi, heads_.e_f0, heads_.e_f0_b, heads_.e_emo,
      s_user_, s_s2_, s_self_, empty_embed_, mu_sil_};
  if (has_covert_head_) {
    heads_.covert_w = linear_w("covert_text.weight", cfg_.covert_vocab + 2, kLmHidden);
    all.push_back(heads_.covert_w);
  }
  mx::eval(all);
}

void FornaceVoiceDuplex::load_covert_vocab() {
  covert_ids_.clear();
  if (!has_covert_head_) return;
  const int V = cfg_.covert_vocab;
  covert_ids_.resize(static_cast<size_t>(V));
  std::iota(covert_ids_.begin(), covert_ids_.end(), 0);
  const std::string path = cfg_.duplex_dir + "/covert_vocab.json";
  if (!std::ifstream(path).good()) return;  // row i <-> vocabulary id i
  std::string err;
  Json::Ptr root = Json::parse(read_text_file(path), err);
  if (!root || !root->is_obj()) {
    throw std::runtime_error("FornaceVoiceDuplex: covert_vocab.json parse failed: " + err);
  }
  const Json& ids = (*root)["ids"];
  if (!ids.is_arr() || static_cast<int>(ids.arr.size()) != V) {
    throw std::runtime_error("FornaceVoiceDuplex: covert_vocab.json must list exactly covert_vocab ids");
  }
  for (int i = 0; i < V; ++i) {
    covert_ids_[static_cast<size_t>(i)] = static_cast<int32_t>(ids[static_cast<size_t>(i)].int_value());
  }
}

int64_t FornaceVoiceDuplex::head_parameter_count() const {
  auto n = [](const mx::array& a) { return a.ndim() == 0 ? int64_t{0} : static_cast<int64_t>(a.size()); };
  return n(heads_.act_w) + n(heads_.act_b) + n(heads_.user_w) + n(heads_.user_b) +
         n(heads_.loud_w) + n(heads_.loud_b) + n(heads_.f0_w) + n(heads_.f0_b) +
         n(heads_.emo_w) + n(heads_.emo_b) + n(heads_.covert_w) + n(heads_.reflex_w0) +
         n(heads_.reflex_b0) + n(heads_.reflex_w1) + n(heads_.reflex_b1) + n(heads_.e_kappa) +
         n(heads_.e_kappa_b) + n(heads_.e_pi) + n(heads_.e_f0) + n(heads_.e_f0_b) +
         n(heads_.e_emo) + n(s_user_) + n(s_s2_) + n(s_self_) + n(empty_embed_) + n(mu_sil_);
}

mx::array FornaceVoiceDuplex::embed_text_row(int32_t id) const {
  const mx::array& table = trunk_.embed_tokens();
  const int32_t idx = std::max<int32_t>(0, std::min<int32_t>(id, table.shape(0) - 1));
  mx::array rows = mx::take(table, mx::array(&idx, {1}, mx::int32), 0);  // [1, 896]
  return mx::reshape(rows, {1, 1, kLmHidden});
}

mx::array FornaceVoiceDuplex::e_pi_row(int act) const {
  const int a = std::max(0, std::min(act, kNumVocalActs - 1));
  return mx::reshape(mx::slice(heads_.e_pi, {a, 0}, {a + 1, kLmHidden}), {1, 1, kLmHidden});
}

mx::array FornaceVoiceDuplex::e_emo_row(int emotion) const {
  const int e = std::max(0, std::min(emotion, kNumResponseEmotions - 1));
  return mx::reshape(mx::slice(heads_.e_emo, {e, 0}, {e + 1, kLmHidden}), {1, 1, kLmHidden});
}

// Act score: logits + act_prior_log - yield_cost_lambda * yield_cost[act][user state].
int FornaceVoiceDuplex::decode_act(const float* logits, int user_presence) const {
  const int up = std::max(0, std::min(user_presence, kNumUserPresence - 1));
  int best = kVocalActSilent;
  float best_score = -std::numeric_limits<float>::infinity();
  for (int a = 0; a < kNumVocalActs; ++a) {
    const float score = logits[a] + act_prior_log_[static_cast<size_t>(a)] -
                        cfg_.yield_cost_lambda * yield_cost_[static_cast<size_t>(a)]
                                                              [static_cast<size_t>(up)];
    if (score > best_score) {
      best_score = score;
      best = a;
    }
  }
  return best;
}

void FornaceVoiceDuplex::reset() {
  if (!loaded_) throw std::runtime_error("FornaceVoiceDuplex::reset before load");
  cache_.reset();
  cache_.alloc_step = cfg_.kv_capacity;
  ring_.configure(cfg_.kv_capacity, cfg_.kv_sinks, cfg_.kv_headroom);
  front_.reset();
  encoder_state_.reset();
  decoder_state_.reset();
  prev_latent_ = mx::array(0.0f);
  // f0_{t-1} for slot 3: the previous tick's F0 contour (zero on the first tick).
  prev_f0_ = mx::zeros({1, 1, kSubframes}, mx::float32);
  have_prev_ = false;
  prev_act_ = kVocalActSilent;
  prev_covert_ = -1;
  ticks_ = 0;
  tick_seed_state_ = 0;
  render_pending_ = false;
  tick_gain_ = GainDecision{};
  held_gain_ = GainDecision{};
  prefilled_ = false;
}

void FornaceVoiceDuplex::prefill(const mx::array* sink_embeds) {
  if (!loaded_) throw std::runtime_error("FornaceVoiceDuplex::prefill before load");
  const int n = cfg_.kv_sinks;
  mx::array x = mx::array(0.0f);
  if (sink_embeds != nullptr) {
    require_shape(*sink_embeds, {1, n, kLmHidden}, "FornaceVoiceDuplex: sink_embeds");
    x = mx::astype(*sink_embeds, cfg_.dtype);
  } else {
    // Persona/voice sink tokens: the first `n` tokens of the persona sentence,
    // embedded through the trunk's own tokenizer and embedding table.
    std::vector<int32_t> ids = trunk_.tokenizer().encode(cfg_.persona);
    if (ids.empty()) throw std::runtime_error("FornaceVoiceDuplex: empty persona prompt");
    while (static_cast<int>(ids.size()) < n) ids.push_back(ids.back());
    ids.resize(static_cast<size_t>(n));
    mx::array acc = embed_text_row(ids[0]);
    for (int i = 1; i < n; ++i) {
      acc = mx::concatenate({acc, embed_text_row(ids[static_cast<size_t>(i)])}, 1);
    }
    x = mx::astype(acc, cfg_.dtype);
  }
  cache_.reset();
  cache_.alloc_step = cfg_.kv_capacity;
  mx::array sink_z = trunk_.forward_step(x, cache_);
  mx::eval(sink_z);
  mx::eval(cache_.keys);
  mx::eval(cache_.values);
  ring_.bind(cache_);
  prefilled_ = true;
}

mx::array FornaceVoiceDuplex::reflex_logits_of(const mx::array& h_in) const {
  if (!reflex_mlp_) throw std::runtime_error("FornaceVoiceDuplex: readout graph not built");
  const int T = h_in.shape(1);
  return reflex_mlp_({mx::reshape(h_in, {T, kLmHidden})})[0];  // [T, 3]
}

void FornaceVoiceDuplex::build_readout_graphs() {
  const int covert = has_covert_head_ ? cfg_.covert_vocab + 2 : 0;
  head_logits_width_ = kHeadSlots + covert;
  std::vector<mx::array> ws = {heads_.act_w, heads_.user_w, heads_.loud_w, heads_.f0_w, heads_.emo_w};
  std::vector<mx::array> bs = {heads_.act_b, heads_.user_b, heads_.loud_b, heads_.f0_b, heads_.emo_b};
  if (has_covert_head_) {
    ws.push_back(heads_.covert_w);
    bs.push_back(mx::zeros({covert}, cfg_.dtype));
  }
  const mx::array hw = mx::concatenate(ws, 1);
  const mx::array hb = mx::concatenate(bs, 0);
  mx::eval(hw, hb);
  require_shape(hw, {kLmHidden, head_logits_width_}, "FornaceVoiceDuplex: fused head projection");
  require_shape(hb, {head_logits_width_}, "FornaceVoiceDuplex: fused head bias");

  // One addmm for act | user | loudness | f0 | emotion (| covert), traced once.
  head_proj_ = mx::compile([hw, hb](const std::vector<mx::array>& in) -> std::vector<mx::array> {
    return {mx::addmm(hb, in[0], hw)};
  });

  // Reflex MLP: Linear -> SiLU -> Linear on each 20 ms sub-frame.
  const mx::array rw0 = heads_.reflex_w0;
  const mx::array rb0 = heads_.reflex_b0;
  const mx::array rw1 = heads_.reflex_w1;
  const mx::array rb1 = heads_.reflex_b1;
  reflex_mlp_ = mx::compile(
      [rw0, rb0, rw1, rb1](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        mx::array pre = mx::addmm(rb0, in[0], rw0);
        mx::array h = mx::multiply(pre, mx::sigmoid(pre));
        return {mx::addmm(rb1, h, rw1)};
      },
      /*shapeless=*/true);

  // Warm both graphs on zeros so the first tick never pays the Metal compile.
  mx::array lg = head_proj_({mx::zeros({1, 1, kLmHidden}, cfg_.dtype)})[0];
  mx::array rf = reflex_mlp_({mx::zeros({kSubframes, kLmHidden}, cfg_.dtype)})[0];
  mx::eval(lg, rf);
}

ReflexProbe FornaceVoiceDuplex::decode_reflex(const float* logits, int n) const {
  ReflexProbe probe;
  constexpr int C = kNumReflexClasses;
  if (n < C) throw std::runtime_error("FornaceVoiceDuplex: reflex logits shorter than one row");
  probe.n_subframes = n / C;
  std::array<float, C> p{};
  for (int s = 0; s < probe.n_subframes; ++s) {
    softmax_into(logits + static_cast<size_t>(s) * static_cast<size_t>(C), C, p.data());
    for (int c = 0; c < C; ++c) {
      probe.probs[static_cast<size_t>(s)][static_cast<size_t>(c)] = p[static_cast<size_t>(c)];
    }
    for (int cls = kReflexLaughGasp; cls < C; ++cls) {
      if (p[static_cast<size_t>(cls)] > probe.best_score) {
        probe.best_score = p[static_cast<size_t>(cls)];
        probe.subframe = s;
        probe.best_act = (cls == kReflexLaughGasp) ? kVocalActLaughGasp : kVocalActComplete;
      }
    }
  }
  return probe;
}

ReflexProbe FornaceVoiceDuplex::probe_reflex(const mx::array& h_50hz) const {
  mx::array h_in = mx::astype(h_50hz, cfg_.dtype);
  require_shape(h_in, {1, kSubframes, kLmHidden}, "FornaceVoiceDuplex: h_50hz");
  mx::array logits = mx::contiguous(mx::astype(reflex_logits_of(h_in), mx::float32));
  mx::eval(logits);
  return decode_reflex(logits.data<float>(), static_cast<int>(logits.size()));
}

ReflexProbe FornaceVoiceDuplex::reflex_step(const mx::array& h_subframe) const {
  mx::array h_in = mx::astype(h_subframe, cfg_.dtype);
  if (h_in.ndim() == 1 || h_in.ndim() == 2) h_in = mx::reshape(h_in, {1, 1, kLmHidden});
  require_shape(h_in, {1, 1, kLmHidden}, "FornaceVoiceDuplex: h_subframe");
  mx::array logits = mx::contiguous(mx::astype(reflex_logits_of(h_in), mx::float32));
  mx::eval(logits);
  return decode_reflex(logits.data<float>(), static_cast<int>(logits.size()));
}

DuplexTickOutput FornaceVoiceDuplex::tick(const DuplexTickInput& in) {
  DuplexTickOutput out;
  tick_into(in, out);
  return out;
}

// One 80 ms tick. The front end FIFOs, the encoder stream, the slot assembly
// vector and the head readout all reuse storage, and the tick pays three device
// syncs: the encoder tick, the behavioural readout and the latent read.
void FornaceVoiceDuplex::tick_into(const DuplexTickInput& in, DuplexTickOutput& out) {
  if (!loaded_) throw std::runtime_error("FornaceVoiceDuplex::tick before load");
  if (!prefilled_) throw std::runtime_error("FornaceVoiceDuplex::tick before prefill");
  const double t_start = now_ms();
  const mx::Dtype dt = cfg_.dtype;

  // Reset the readout (the vectors keep their capacity for the next tick).
  out.heads.act = kVocalActSilent;
  out.heads.natural_act = kVocalActSilent;
  out.heads.forced = false;
  out.heads.user_presence = kUserPresenceNone;
  out.heads.gain_db = 0.0f;
  out.heads.f0_hz = {{0.0f, 0.0f, 0.0f, 0.0f}};
  out.heads.emotion = kEmotionNeutral;
  out.heads.response_emotion = kResponseNeutral;
  out.heads.covert_token = -1;
  out.heads.covert_prob = 0.0f;
  out.heads.covert_complete = false;
  out.heads.reflex_best_act = -1;
  out.heads.reflex_best_score = 0.0f;
  out.heads.reflex_act = -1;
  out.heads.reflex_score = 0.0f;
  out.heads.reflex_subframe = -1;
  out.heads.reflex_fired = false;
  out.heads.silent = false;
  out.dit_ran = false;

  // ---- 1. front end, kappa_t and the streaming encoder ---------------------
  front_.process(in.mic_48k, in.far_48k, static_cast<size_t>(front_.tick_in()), user_44k_);
  kappa_.compute(user_44k_.data());
  out.kappa = kappa_;
  out.aec_erle_db = front_.aec_erle_db();
  out.user_44k = user_44k_.data();
  out.user_44k_len = user_44k_.size();
  out.u_t = encoder_.encode_tick_80ms(user_44k_.data(), encoder_state_);
  out.h_50hz = encoder_state_.h_50hz;

  // ---- 2. batch-2 aggregator on [u_t ; m_{t-1}] ---------------------------
  mx::array u_t = mx::astype(out.u_t, dt);
  mx::array m_prev = have_prev_ ? mx::astype(prev_latent_, dt) : mx::astype(mu_sil_, dt);
  require_shape(m_prev, {1, 1, kLatentDim}, "FornaceVoiceDuplex: m_{t-1}");
  mx::array pair = mx::concatenate({u_t, m_prev}, 0);  // [2, 1, 64]
  mx::array agg = aggregator_.aggregate_compiled(pair);  // [2, 1, 896]
  mx::array a_u = mx::slice(agg, {0, 0, 0}, {1, 1, kLmHidden});
  mx::array a_m = mx::slice(agg, {1, 0, 0}, {2, 1, kLmHidden});

  // ---- 3. causal slot assembly (4-slot legacy vs Haru 1-slot 3-stream additive)
  std::array<float, 4> kappa_arr = kappa_.as_array();
  mx::array kappa_vec =
      mx::astype(mx::array(kappa_arr.data(), mx::Shape{1, 1, 4}, mx::float32), dt);
  mx::array slot0 = mx::add(mx::add(mx::add(a_u, mx::matmul(kappa_vec, heads_.e_kappa)),
                                   heads_.e_kappa_b),
                            s_user_);

  // Self stream: A(m_{t-1}) + E_pi(pi_{t-1}) + E_f0(f0_{t-1}) + s_self.
  mx::array slot_last = mx::add(
      mx::add(mx::add(mx::add(a_m, e_pi_row(prev_act_)),
                      mx::matmul(mx::astype(prev_f0_, dt), heads_.e_f0)),
              heads_.e_f0_b),
      s_self_);

  mx::array x = mx::array(0.0f);
  if (cfg_.slot_mode == 1) {
    // Haru-4B 1-slot 3-stream additive fusion (haru.py:86):
    //   x_t = E_text(c_t) + s_s2 + user_stream + model_stream  ([1, 1, 896])
    // Gives 4x shorter KV sequence length and uninterrupted text stream.
    int32_t id = -1;
    if (in.n_covert > 0) {
      id = in.covert_ids[0];
    } else if (cfg_.self_feed_covert && prev_covert_ >= 0) {
      id = prev_covert_;
    }
    mx::array text_row =
        (id >= 0) ? mx::astype(embed_text_row(id), dt)
                  : mx::astype(embed_text_row(kEmptyTextToken), dt);
    mx::array text_stream = mx::add(text_row, s_s2_);
    x = mx::add(mx::add(text_stream, slot0), slot_last);  // [1, 1, 896]
  } else {
    const int slots = std::max(1, std::min(cfg_.covert_slots, 2));
    slot_parts_.clear();
    slot_parts_.push_back(slot0);
    for (int i = 0; i < slots; ++i) {
      int32_t id = -1;
      if (i < in.n_covert) {
        id = in.covert_ids[i];
      } else if (i == 0 && cfg_.self_feed_covert && prev_covert_ >= 0) {
        id = prev_covert_;
      }
      // An idle slot 1 carries the trunk's own <|endoftext|> embedding, an idle
      // slot 2 the learned empty_s2_emb.
      mx::array row = (id >= 0)
                          ? mx::astype(embed_text_row(id), dt)
                          : (i == 0 ? mx::astype(embed_text_row(kEmptyTextToken), dt)
                                    : mx::astype(empty_embed_, dt));
      slot_parts_.push_back(mx::add(row, s_s2_));
    }
    slot_parts_.push_back(slot_last);
    x = mx::concatenate(slot_parts_, 1);  // [1, 1 + slots + 1, 896]
  }
  const int n_slots = x.shape(1);

  // ---- 4. trunk advance + rolling KV ring --------------------------------
  mx::array z = trunk_.forward_step(x, cache_);  // [1, 1, 896]
  ring_.maybe_compact(cache_);
  out.kv_offset = cache_.offset;
  out.kv_compactions = ring_.compactions();
  out.slots = n_slots;

  // ---- 5. behavioural readout: one fused projection, one host read --------
  mx::array reflex_logits = reflex_logits_of(mx::astype(out.h_50hz, dt));  // [4, 3]
  if (!head_proj_) throw std::runtime_error("FornaceVoiceDuplex: readout graph not built");
  mx::array head_logits = head_proj_({z})[0];  // [1, 1, head_logits_width_]
  require_shape(head_logits, {1, 1, head_logits_width_}, "FornaceVoiceDuplex: fused head logits");
  const int n_reflex = static_cast<int>(reflex_logits.size());
  mx::array flat = mx::concatenate(
      {mx::astype(mx::reshape(head_logits, {head_logits_width_}), mx::float32),
       mx::astype(mx::reshape(reflex_logits, {n_reflex}), mx::float32)},
      0);
  mx::eval(flat);
  const float* act_raw = flat.data<float>();
  const float* user_raw = act_raw + kNumVocalActs;
  const float* loud_raw = user_raw + kNumUserPresence;
  const float* f0_raw = loud_raw + 1;
  const float* emo_raw = f0_raw + kSubframes;
  const float* covert_raw = emo_raw + kNumEmotions;
  const float* reflex_raw = act_raw + head_logits_width_;

  // ---- 6. decisions ------------------------------------------------------
  auto& h = out.heads;
  h.act_logits.assign(act_raw, act_raw + kNumVocalActs);
  h.user_probs.assign(kNumUserPresence, 0.0f);
  softmax_into(user_raw, kNumUserPresence, h.user_probs.data());
  h.user_presence = argmax(h.user_probs);
  h.emotion_probs.assign(kNumEmotions, 0.0f);
  softmax_into(emo_raw, kNumEmotions, h.emotion_probs.data());
  h.emotion = argmax(h.emotion_probs);
  h.response_emotion = empathy_response(h.emotion);

  // Loudness offset v_t in dBFS: [-20 whisper .. +12 shout].
  h.gain_db = -4.0f + 16.0f * std::tanh(loud_raw[0]);
  // Sub-patch F0 contour: 60 .. 1100 Hz.
  for (int i = 0; i < kSubframes; ++i) {
    h.f0_hz[static_cast<size_t>(i)] =
        60.0f + 1040.0f / (1.0f + std::exp(-f0_raw[static_cast<size_t>(i)]));
  }

  // Covert token: argmax plus the softmax mass at that argmax (the argmax is
  // the shifted maximum, so p = 1 / sum). Rows V and V+1 are <|empty|> and the
  // completion trigger.
  if (has_covert_head_) {
    const int V = cfg_.covert_vocab;
    const int covert_cls_count = V + 2;
    int covert_cls = 0;
    float covert_max = covert_raw[0];
    for (int i = 1; i < covert_cls_count; ++i) {
      if (covert_raw[i] > covert_max) {
        covert_max = covert_raw[i];
        covert_cls = i;
      }
    }
    double covert_sum = 0.0;
    for (int i = 0; i < covert_cls_count; ++i) covert_sum += std::exp(covert_raw[i] - covert_max);
    h.covert_prob = static_cast<float>(1.0 / covert_sum);
    if (covert_cls < V) {
      h.covert_token = covert_ids_[static_cast<size_t>(covert_cls)];
    } else {
      h.covert_complete = (covert_cls == V + 1);
    }
  }

  // Reflex pre-trigger across the four 20 ms sub-frames. Latency first: the
  // earliest sub-frame that clears the threshold wins, not the most confident
  // one, otherwise a punchline peaked at sub-frame 3 would give away 40 ms.
  const ReflexProbe probe = decode_reflex(reflex_raw, n_reflex);
  h.reflex_best_act = probe.best_act;
  h.reflex_best_score = probe.best_score;
  h.reflex_subframe = probe.subframe;
  for (int sf = 0; sf < probe.n_subframes && h.reflex_act < 0; ++sf) {
    for (int cls = kReflexLaughGasp; cls <= kReflexComplete; ++cls) {
      const float p = probe.probs[static_cast<size_t>(sf)][static_cast<size_t>(cls)];
      if (p >= cfg_.reflex_threshold) {
        h.reflex_act = (cls == kReflexLaughGasp) ? kVocalActLaughGasp : kVocalActComplete;
        h.reflex_score = p;
        h.reflex_subframe = sf;
        break;
      }
    }
  }

  // Act: logits plus the act prior, minus the asymmetric yield cost.
  int act = decode_act(act_raw, h.user_presence);
  h.natural_act = act;
  if (in.force_act >= 0) {
    if (in.force_act >= kNumVocalActs) {
      throw std::invalid_argument("FornaceVoiceDuplex::tick: force_act out of range");
    }
    act = in.force_act;
    h.forced = true;
  }
  h.act_scores.assign(kNumVocalActs, 0.0f);
  for (int a = 0; a < kNumVocalActs; ++a) {
    h.act_scores[static_cast<size_t>(a)] =
        act_raw[a] + act_prior_log_[static_cast<size_t>(a)] -
        cfg_.yield_cost_lambda *
            yield_cost_[static_cast<size_t>(a)][static_cast<size_t>(h.user_presence)];
  }
  if (cfg_.reflex_override && h.reflex_act >= 0 && !act_emits_audio(act) && in.force_act < 0) {
    act = h.reflex_act;  // 20 ms pre-trigger beats the 80 ms gate
    h.reflex_fired = true;
  }
  h.act = act;
  h.silent = !act_emits_audio(act);

  // ---- 7. silence prototype gate or flow DiT -----------------------------
  mx::array f0_vec = mx::astype(
      mx::array(h.f0_hz.data(), mx::Shape{1, 1, kSubframes}, mx::float32), dt);
  // The DiT is conditioned on E_f0(f0_t); slot 3 of the next tick carries this
  // tick's contour as f0_{t-1}, kept in float32.
  prev_f0_ = mx::array(h.f0_hz.data(), mx::Shape{1, 1, kSubframes}, mx::float32);
  mx::array latent = mx::array(0.0f);
  if (h.silent) {
    latent = mx::astype(mu_sil_, dt);  // learned prototype, never raw zeros
    out.dit_ran = false;
  } else {
    mx::array c_cond = mx::add(mx::add(mx::add(z, e_pi_row(act)), mx::matmul(f0_vec, heads_.e_f0)),
                               e_emo_row(h.response_emotion));
    mx::random::seed(cfg_.seed + static_cast<uint64_t>(tick_seed_state_) * 0x9E3779B97F4A7C15ULL);
    ++tick_seed_state_;
    mx::array noise = mx::astype(mx::random::normal({1, 1, kLatentDim}, mx::float32), dt);
    if (flow_.supports_compiled_graph(cfg_.flow_steps)) {
      latent = flow_.sample_latent_compiled(c_cond, m_prev, noise, cfg_.flow_steps,
                                            cfg_.cfg_scale > 0.0f ? cfg_.cfg_scale : 2.0f);
    } else {
      latent = flow_.sample_latent(c_cond, m_prev, noise, cfg_.flow_steps,
                                  cfg_.cfg_scale > 0.0f ? cfg_.cfg_scale : 2.0f,
                                  /*sigma=*/0.25f, /*temperature=*/0.0f,
                                  FlowDiT::kCompiledSwayCoef, /*use_epss=*/true);
    }
    out.dit_ran = true;
  }
  require_shape(latent, {1, 1, kLatentDim}, "FornaceVoiceDuplex: m_t");
  out.latent = latent;
  {
    // Same eval as the DiT graph: one sync produces the latent and its host copy.
    mx::array latent_flat = mx::astype(mx::reshape(latent, {kLatentDim}), mx::float32);
    mx::eval(latent_flat);
    std::memcpy(out.latent_values.data(), latent_flat.data<float>(),
                sizeof(float) * kLatentDim);
  }
  out.z = z;

  // ---- 8. state carry-over ----------------------------------------------
  prev_latent_ = latent;
  have_prev_ = true;
  prev_act_ = act;
  prev_covert_ = h.covert_complete ? -1 : h.covert_token;
  tick_gain_ = GainDecision{h.gain_db, h.silent};
  render_pending_ = true;

  out.tick = ticks_++;
  out.tick_ms = now_ms() - t_start;
}

void FornaceVoiceDuplex::render_output(std::vector<float>& pcm48) {
  if (!render_pending_) {
    throw std::logic_error("FornaceVoiceDuplex::render_output: one render per tick, after the tick");
  }
  render_pending_ = false;
  decoder_.decode_tick_80ms(prev_latent_, decoder_state_, speaker_44k_);
  if (speaker_44k_.empty()) {
    // First latent of the stream: the decoder holds it as lookahead.
    speaker_44k_.assign(kTickSamples, 0.0f);
  } else {
    // The audio is the previous latent's, so its v_t decision shapes it.
    front_.gain().update(held_gain_.gain_db, held_gain_.silent);
    front_.gain().apply(speaker_44k_.data(), speaker_44k_.size());
  }
  held_gain_ = tick_gain_;
  front_.to_dac(speaker_44k_.data(), speaker_44k_.size(), pcm48);
}

}  // namespace fornace_voice
