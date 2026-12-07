// fvd_* C ABI over fornace_voice::FornaceVoiceDuplex.

#include "fornace_voice_duplex.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/util.h"
#include "duplex/duplex.h"

struct fvd_engine {
  fornace_voice::FornaceVoiceDuplex impl;
  // Reused across ticks, so neither the tick nor the DAC path allocates.
  fornace_voice::DuplexTickOutput out;
  std::vector<float> pcm48_scratch;
};

extern "C" fvd_config_t fvd_config_default(void) {
  const fornace_voice::DuplexConfig d;
  fvd_config_t c{};
  c.model_dir = nullptr;
  c.duplex_dir = nullptr;
  c.dtype = "bf16";
  c.kv_capacity = d.kv_capacity;
  c.flow_steps = d.flow_steps;
  c.cfg_scale = d.cfg_scale;
  c.covert_vocab = d.covert_vocab;
  c.slot_mode = d.slot_mode;
  c.reflex_threshold = d.reflex_threshold;
  c.reflex_override = d.reflex_override ? 1 : 0;
  c.seed = d.seed;
  return c;
}

extern "C" fvd_engine_t* fvd_engine_create(const fvd_config_t* cfg, char* err_buf,
                                             size_t err_cap) {
  const fvd_config_t c = cfg != nullptr ? *cfg : fvd_config_default();
  auto* eng = new fvd_engine();
  try {
    fornace_voice::DuplexConfig d;
    if (c.model_dir != nullptr && c.model_dir[0]) d.model_dir = c.model_dir;
    if (c.duplex_dir != nullptr && c.duplex_dir[0]) d.duplex_dir = c.duplex_dir;
    d.dtype = fornace_voice::parse_dtype((c.dtype != nullptr && c.dtype[0]) ? c.dtype : "bf16");
    if (c.kv_capacity > 0) d.kv_capacity = c.kv_capacity;
    if (c.flow_steps > 0) d.flow_steps = c.flow_steps;
    if (c.cfg_scale > 0.0f) d.cfg_scale = c.cfg_scale;
    if (c.covert_vocab > 0) d.covert_vocab = c.covert_vocab;
    if (c.slot_mode == 1 || c.slot_mode == 4) d.slot_mode = c.slot_mode;
    d.reflex_threshold = c.reflex_threshold;
    d.reflex_override = c.reflex_override != 0;
    d.seed = c.seed;
    eng->impl.load(d);
    return eng;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    delete eng;
    return nullptr;
  }
}

extern "C" void fvd_engine_destroy(fvd_engine_t* eng) { delete eng; }

extern "C" int fvd_prefill(fvd_engine_t* eng, const float* sink_embeds, char* err_buf,
                            size_t err_cap) {
  if (eng == nullptr) {
    fornace_voice::set_err(err_buf, err_cap, "fvd_prefill: null engine");
    return 0;
  }
  try {
    if (sink_embeds != nullptr) {
      mx::array x(sink_embeds, mx::Shape{1, 4, fornace_voice::kLmHidden}, mx::float32);
      eng->impl.prefill(&x);
    } else {
      eng->impl.prefill(nullptr);
    }
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fvd_tick(fvd_engine_t* eng, const fvd_tick_in_t* in, fvd_tick_out_t* out,
                         char* err_buf, size_t err_cap) {
  if (eng == nullptr || in == nullptr || out == nullptr) {
    fornace_voice::set_err(err_buf, err_cap, "fvd_tick: null argument");
    return 0;
  }
  if (in->mic_48k == nullptr || in->mic_len != 3840) {
    fornace_voice::set_err(err_buf, err_cap, "fvd_tick: mic_48k must hold exactly 3840 samples (80 ms @48k)");
    return 0;
  }
  try {
    fornace_voice::DuplexTickInput ti;
    ti.force_act = in->force_act;
    ti.mic_48k = in->mic_48k;
    ti.far_48k = in->far_48k;
    ti.n_covert = std::max(0, std::min(in->n_covert, 2));
    if (in->covert_ids != nullptr) {
      for (int i = 0; i < ti.n_covert; ++i) ti.covert_ids[i] = in->covert_ids[i];
    }

    fornace_voice::DuplexTickOutput& r = eng->out;
    eng->impl.tick_into(ti, r);
    std::memset(out, 0, sizeof(*out));
    std::copy(r.latent_values.begin(), r.latent_values.end(), out->latent);
    const std::array<float, 4> kappa = r.kappa.as_array();
    std::copy(kappa.begin(), kappa.end(), out->kappa);
    out->gain_db = r.heads.gain_db;
    for (int i = 0; i < 4; ++i) out->f0_hz[i] = r.heads.f0_hz[static_cast<size_t>(i)];
    for (int i = 0; i < 8; ++i) {
      out->act_logits[i] = i < static_cast<int>(r.heads.act_logits.size())
                               ? r.heads.act_logits[static_cast<size_t>(i)]
                               : 0.0f;
      out->act_scores[i] = i < static_cast<int>(r.heads.act_scores.size())
                               ? r.heads.act_scores[static_cast<size_t>(i)]
                               : 0.0f;
    }
    out->act = r.heads.act;
    out->user_presence = r.heads.user_presence;
    out->emotion = r.heads.emotion;
    out->response_emotion = r.heads.response_emotion;
    out->covert_token = r.heads.covert_token;
    out->covert_prob = r.heads.covert_prob;
    out->covert_complete = r.heads.covert_complete ? 1 : 0;
    out->natural_act = r.heads.natural_act;
    out->forced_act = r.heads.forced ? 1 : 0;
    out->reflex_best_act = r.heads.reflex_best_act;
    out->reflex_best_score = r.heads.reflex_best_score;
    out->reflex_act = r.heads.reflex_act;
    out->reflex_score = r.heads.reflex_score;
    out->reflex_subframe = r.heads.reflex_subframe;
    out->silent = r.heads.silent ? 1 : 0;
    out->dit_ran = r.dit_ran ? 1 : 0;
    out->kv_offset = r.kv_offset;
    out->kv_compactions = r.kv_compactions;
    out->slots = r.slots;
    out->tick = r.tick;
    out->aec_erle_db = r.aec_erle_db;
    out->user_44k = r.user_44k;
    out->user_44k_len = r.user_44k_len;
    out->tick_ms = r.tick_ms;
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fvd_render_output(fvd_engine_t* eng, float* pcm48, size_t pcm48_cap,
                                  size_t* pcm48_len, char* err_buf, size_t err_cap) {
  if (eng == nullptr || pcm48 == nullptr || pcm48_len == nullptr) {
    fornace_voice::set_err(err_buf, err_cap, "fvd_render_output: null argument");
    return 0;
  }
  try {
    eng->impl.render_output(eng->pcm48_scratch);
    const std::vector<float>& tmp = eng->pcm48_scratch;
    if (tmp.size() > pcm48_cap) {
      throw std::runtime_error("fvd_render_output: output buffer too small");
    }
    std::copy(tmp.begin(), tmp.end(), pcm48);
    *pcm48_len = tmp.size();
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fvd_reset(fvd_engine_t* eng, char* err_buf, size_t err_cap) {
  if (eng == nullptr) {
    fornace_voice::set_err(err_buf, err_cap, "fvd_reset: null engine");
    return 0;
  }
  try {
    eng->impl.reset();
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}
