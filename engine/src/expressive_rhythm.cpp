// Nora-class expressive variable-rhythm clause scheduler & 4-axis prosody engine.
// Shared natively across libfornace_voice.dylib, fornace-voice, Imagineer, and Favilla.

#include "fornace_voice.h"
#include "expressive_lockstep.h"
#include "text/segment.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Clause {
  std::string text;
  std::string speed;  // "fast", "medium", "slow"
  int pause_after_ms = 0;
};

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

std::string trim_ws(const std::string& s) {
  size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

size_t count_words(const std::string& s) {
  size_t n = 0;
  bool in_word = false;
  for (unsigned char c : s) {
    if (std::isspace(c)) {
      in_word = false;
    } else if (!in_word) {
      in_word = true;
      ++n;
    }
  }
  return n;
}

bool contains_explicit_rhythm_tags(const std::string& raw) {
  std::string lo = to_lower_ascii(raw);
  return lo.find("<f>") != std::string::npos || lo.find("<s>") != std::string::npos ||
         lo.find("<p>") != std::string::npos;
}

std::string strip_rhythm_tags(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    if (raw[i] == '<') {
      auto match_tag = [&](const char* tag) -> size_t {
        size_t len = std::strlen(tag);
        if (i + len > raw.size()) return 0;
        for (size_t k = 0; k < len; ++k) {
          if (std::tolower(static_cast<unsigned char>(raw[i + k])) != tag[k]) return 0;
        }
        return len;
      };
      size_t skip = 0;
      for (const char* t : {"<f>", "</f>", "<s>", "</s>", "<p>"}) {
        if ((skip = match_tag(t)) != 0) break;
      }
      if (skip) {
        out.push_back(' ');
        i += skip;
        continue;
      }
    }
    out.push_back(raw[i++]);
  }
  // Collapse whitespace
  std::string collapsed;
  collapsed.reserve(out.size());
  bool prev_space = true;
  for (unsigned char c : out) {
    if (std::isspace(c)) {
      if (!prev_space) {
        collapsed.push_back(' ');
        prev_space = true;
      }
    } else {
      collapsed.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  return trim_ws(collapsed);
}

std::vector<std::string> split_sentences(const std::string& text) {
  std::vector<std::string> out;
  std::string cur;
  for (size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    cur.push_back(c);
    if ((c == '.' || c == '?' || c == '!' || c == ';') &&
        (i + 1 >= text.size() || std::isspace(static_cast<unsigned char>(text[i + 1])))) {
      std::string t = trim_ws(cur);
      if (!t.empty()) out.push_back(std::move(t));
      cur.clear();
    }
  }
  std::string tail = trim_ws(cur);
  if (!tail.empty()) out.push_back(std::move(tail));
  return out;
}

bool split_single_long_clause(const std::string& clean, std::vector<std::string>& out) {
  static const char* const kConjs[] = {
      "but", "and", "so", "because", "while", "then",
      "ma", "però", "quindi", "perché", "mentre", "allora"
  };
  // Try first comma with >=3 words on both sides, or conjunction break.
  size_t best_pos = std::string::npos;
  size_t best_skip = 0;
  for (size_t i = 0; i + 1 < clean.size(); ++i) {
    if (clean[i] == ',' && std::isspace(static_cast<unsigned char>(clean[i + 1]))) {
      std::string left = trim_ws(clean.substr(0, i + 1));
      std::string right = trim_ws(clean.substr(i + 1));
      if (count_words(left) >= 3 && count_words(right) >= 2) {
        best_pos = i + 1;
        best_skip = 0;
        break;
      }
    }
  }
  if (best_pos == std::string::npos) {
    std::string lo = to_lower_ascii(clean);
    for (size_t i = 1; i + 2 < lo.size(); ++i) {
      if (!std::isspace(static_cast<unsigned char>(lo[i - 1]))) continue;
      for (const char* w : kConjs) {
        size_t wlen = std::strlen(w);
        if (i + wlen < lo.size() && lo.compare(i, wlen, w) == 0 &&
            std::isspace(static_cast<unsigned char>(lo[i + wlen]))) {
          std::string left = trim_ws(clean.substr(0, i));
          std::string right = trim_ws(clean.substr(i));
          if (count_words(left) >= 3 && count_words(right) >= 2) {
            best_pos = i;
            best_skip = 0;
            break;
          }
        }
      }
      if (best_pos != std::string::npos) break;
    }
  }
  if (best_pos == std::string::npos) return false;
  out.push_back(trim_ws(clean.substr(0, best_pos)));
  out.push_back(trim_ws(clean.substr(best_pos + best_skip)));
  return true;
}

std::vector<Clause> parse_explicit_tags(const std::string& raw) {
  std::vector<Clause> segs;
  std::string lo = to_lower_ascii(raw);
  size_t i = 0;
  while (i < raw.size()) {
    size_t next_tag = raw.size();
    int kind = 0;  // 1=<f>, 2=<s>, 3=<p>
    for (const auto& kv : std::vector<std::pair<const char*, int>>{{"<f>", 1}, {"<s>", 2}, {"<p>", 3}}) {
      size_t pos = lo.find(kv.first, i);
      if (pos != std::string::npos && pos < next_tag) {
        next_tag = pos;
        kind = kv.second;
      }
    }
    if (next_tag > i) {
      std::string plain = strip_rhythm_tags(raw.substr(i, next_tag - i));
      if (!plain.empty()) segs.push_back(Clause{plain, "medium", 0});
    }
    if (next_tag == raw.size()) break;
    if (kind == 3) {
      if (!segs.empty()) segs.back().pause_after_ms = std::max(segs.back().pause_after_ms, 280);
      i = next_tag + 3;
      continue;
    }
    const char* close_tag = (kind == 1) ? "</f>" : "</s>";
    size_t close_pos = lo.find(close_tag, next_tag + 3);
    size_t body_end = (close_pos == std::string::npos) ? raw.size() : close_pos;
    std::string body = strip_rhythm_tags(raw.substr(next_tag + 3, body_end - (next_tag + 3)));
    if (!body.empty()) segs.push_back(Clause{body, kind == 1 ? "fast" : "slow", 0});
    i = (close_pos == std::string::npos) ? raw.size() : close_pos + 4;
  }
  return segs;
}

std::vector<Clause> schedule_clauses(const std::string& raw) {
  if (contains_explicit_rhythm_tags(raw)) {
    auto tagged = parse_explicit_tags(raw);
    if (!tagged.empty()) return tagged;
  }
  // Verified n27_auto_4axis champion: auto_rhythm_contrast
  std::string clean = strip_rhythm_tags(raw);
  if (clean.empty()) return {};
  std::vector<std::string> raw_parts = split_sentences(clean);
  if (raw_parts.size() == 1 && count_words(clean) >= 8) {
    std::vector<std::string> split2;
    if (split_single_long_clause(clean, split2)) raw_parts = std::move(split2);
  }
  // Always enforce Fornace Voice's <= 20-unit (~10 words / <= 3.5 s) splice ceiling at the
  // clause level so every spliced fragment gets its own clause_idx, silence trim,
  // and 4 ms/5 ms boundary splice instead of splitting silently inside fv_synthesize_stream.
  std::vector<std::string> parts;
  parts.reserve(raw_parts.size());
  for (const std::string& p : raw_parts) {
    auto frags = fornace_voice::split_text(p, 20);
    for (auto& f : frags) {
      std::string tf = trim_ws(f);
      if (!tf.empty()) parts.push_back(std::move(tf));
    }
  }
  if (parts.empty()) return {};
  std::vector<Clause> segs;
  segs.reserve(parts.size());
  for (size_t idx = 0; idx < parts.size(); ++idx) {
    // Preserve natural cadence on untagged prose; only explicit <f>/<s>/<p> tags inject gear shifts.
    segs.push_back(Clause{parts[idx], "medium", 0});
  }
  return segs;
}

void condition_pcm(std::vector<float>& pcm) {
  if (pcm.empty()) return;
  double mean = 0.0;
  for (float x : pcm) mean += static_cast<double>(x);
  mean /= static_cast<double>(pcm.size());
  float peak = 0.0f;
  for (float& x : pcm) {
    x -= static_cast<float>(mean);
    peak = std::max(peak, std::fabs(x));
  }
  // Soft peak ceiling <= -0.5 dBFS (0.94)
  if (peak > 0.94f) {
    float g = 0.92f / peak;
    for (float& x : pcm) x *= g;
  }
}

void append_with_crossfade(std::vector<float>& dst, const float* src, size_t n, int sr) {
  if (!src || n == 0) return;
  const size_t xfade = std::min<size_t>({static_cast<size_t>(sr / 200), dst.size(), n});  // 5 ms
  if (xfade > 0 && !dst.empty()) {
    size_t base = dst.size() - xfade;
    for (size_t i = 0; i < xfade; ++i) {
      float t = static_cast<float>(i) / static_cast<float>(xfade);
      float w_out = 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
      float w_in = 1.0f - w_out;
      dst[base + i] = dst[base + i] * w_out + src[i] * w_in;
    }
    dst.insert(dst.end(), src + xfade, src + n);
  } else {
    dst.insert(dst.end(), src, src + n);
  }
}

}  // namespace

extern "C" int fv_text_has_rhythm_cues(const char* utf8_text) {
  if (!utf8_text || !utf8_text[0]) return 0;
  std::string raw(utf8_text);
  if (contains_explicit_rhythm_tags(raw)) return 1;
  std::string clean = strip_rhythm_tags(raw);
  if (count_words(clean) >= 8) return 1;
  return split_sentences(clean).size() >= 2 ? 1 : 0;
}

extern "C" void fv_internal_piece_log(fv_engine_t* eng, int keep);  // engine.cpp

namespace {
// One piece list for the whole line: every clause below is its own synthesis.
struct PieceLogScope {
  fv_engine_t* eng;
  explicit PieceLogScope(fv_engine_t* e) : eng(e) { fv_internal_piece_log(eng, 1); }
  ~PieceLogScope() { fv_internal_piece_log(eng, 0); }
};
}  // namespace

extern "C" int fv_synthesize_expressive_stream(fv_engine_t* eng, const fv_request_t* req,
                                                int /*rhythm_mode*/, fv_pcm_chunk_cb_t cb, void* user,
                                                fv_result_t* out_summary, char* err_buf,
                                                size_t err_cap) {
  if (!eng || !req || !req->text || !req->text[0]) {
    set_err(err_buf, err_cap, "invalid arguments to fv_synthesize_expressive_stream");
    return 0;
  }

  std::vector<Clause> clauses = schedule_clauses(req->text);
  if (clauses.empty()) {
    set_err(err_buf, err_cap, "empty text after rhythm parsing");
    return 0;
  }
  const PieceLogScope piece_log(eng);

  const bool has_explicit_freeform = req->instruction && req->instruction[0];
  const bool has_explicit_style = req->style && req->style[0];
  const bool has_explicit_ip = req->ip_voice && req->ip_voice[0];
  const bool has_explicit_dialect =
      (req->dialect && req->dialect[0]) || (req->task && std::strcmp(req->task, "dialect") == 0);
  const bool has_explicit_emotion = req->emotion && req->emotion[0];
  const bool has_explicit_speed = req->speed && req->speed[0];
  const bool has_explicit_pitch = req->pitch && req->pitch[0];
  const bool has_explicit_volume = req->volume && req->volume[0];

  auto configure_clause_prosody = [&](fv_request_t& sub, const Clause& cl) {
    if (has_explicit_style) {
      sub.task = "voice_design";
    } else if (has_explicit_ip) {
      sub.task = "ip";
    } else if (has_explicit_freeform) {
      sub.task = "freeform";
    } else if (has_explicit_dialect) {
      sub.task = "dialect";
    } else if (has_explicit_emotion) {
      // Preserve the caller's explicit emotion and shape 4-axis prosody coherently with it:
      // upbeat emotions stay bright/elevated, intense emotions stay punchy, somber emotions
      // stay tender/deliberate instead of getting inverted by alternating clauses.
      sub.task = "emotion";
      sub.emotion = req->emotion;
      std::string em_lo(req->emotion);
      for (char& c : em_lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      const bool high_arousal =
          (em_lo == "happy" || em_lo == "joy" || em_lo == "excited" || em_lo == "surprised" ||
           em_lo == "surprise" || em_lo == "felice" || em_lo == "gioia" || em_lo == "sorpreso");
      const bool intense =
          (em_lo == "angry" || em_lo == "anger" || em_lo == "arrabbiato" || em_lo == "disgusted");
      const bool somber =
          (em_lo == "sad" || em_lo == "sadness" || em_lo == "triste" || em_lo == "fearful" ||
           em_lo == "fear" || em_lo == "spaventato");
      if (high_arousal) {
        sub.speed = has_explicit_speed ? req->speed : (cl.speed == "slow" ? "medium" : "fast");
        sub.pitch = has_explicit_pitch ? req->pitch : "high";
        sub.volume = has_explicit_volume ? req->volume : (cl.speed == "slow" ? "normal" : "high");
      } else if (intense) {
        sub.speed = has_explicit_speed ? req->speed : (cl.speed == "slow" ? "medium" : "fast");
        sub.pitch = has_explicit_pitch ? req->pitch : (cl.speed == "fast" ? "high" : "medium");
        sub.volume = has_explicit_volume ? req->volume : "high";
      } else if (somber) {
        sub.speed = has_explicit_speed ? req->speed : (cl.speed == "fast" ? "medium" : "slow");
        sub.pitch = has_explicit_pitch ? req->pitch : (cl.speed == "fast" ? "medium" : "low");
        sub.volume = has_explicit_volume ? req->volume : (cl.speed == "fast" ? "normal" : "low");
      } else {
        sub.speed = has_explicit_speed ? req->speed : cl.speed.c_str();
        sub.pitch = has_explicit_pitch ? req->pitch : (cl.speed == "fast" ? "high" : (cl.speed == "slow" ? "low" : "medium"));
        sub.volume = has_explicit_volume ? req->volume : "normal";
      }
    } else {
      // Always-on 4-axis conversational contrast anchored to the speaker's clean studio room:
      // keeps volume steady across clauses so multi-sentence speech sounds like one continuous
      // take while varying pace, pitch, and bright fast-clause animation.
      sub.speed = has_explicit_speed ? req->speed : cl.speed.c_str();
      sub.volume = has_explicit_volume ? req->volume : "normal";
      if (cl.speed == "fast") {
        sub.task = "emotion";
        sub.emotion = "happy";
        sub.pitch = has_explicit_pitch ? req->pitch : "high";
      } else if (cl.speed == "slow") {
        sub.task = "basic";
        sub.pitch = has_explicit_pitch ? req->pitch : "low";
      } else {
        sub.task = "basic";
        sub.pitch = has_explicit_pitch ? req->pitch : "medium";
      }
    }
  };

  // Explicit emotion-only requests release the neutral studio prompt_latent so strong acting
  // (happy, sad, angry, surprised) is never damped; conversational prose and freeform direction
  // keep the clean dry studio anchor so clauses share one cohesive room/mic with zero pipe reverb.
  auto prepare_clause_request = [&](const Clause& cl) -> fv_request_t {
    fv_request_t sub = *req;
    sub.text = cl.text.c_str();
    sub.seed = req->seed;
    if (sub.use_prompt_latent == FV_PROMPT_LATENT_DEFAULT) {
      sub.use_prompt_latent = (has_explicit_emotion && !has_explicit_freeform) ? 0 : 1;
    }
    if (sub.flow_steps == FV_GENERATION_INHERIT_INT) {
      const char* fse = std::getenv("FORNACE_VOICE_FLOW_STEPS");
      sub.flow_steps = (fse && *fse && std::atoi(fse) >= 1) ? std::atoi(fse) : 2;
    }
    if (sub.cfg_scale == FV_GENERATION_INHERIT_FLOAT) {
      sub.cfg_scale = 1.65f;
    }
    configure_clause_prosody(sub, cl);
    return sub;
  };

  std::vector<float> full_pcm;
  fv_result_t agg{};
  agg.sample_rate = 44100;
  int aborted = 0;

  if (cb && clauses.size() >= 2) {
    std::vector<fv_request_t> sub_reqs;
    std::vector<int> pauses;
    sub_reqs.reserve(clauses.size());
    pauses.reserve(clauses.size());
    for (const Clause& cl : clauses) {
      sub_reqs.push_back(prepare_clause_request(cl));
      pauses.push_back(cl.pause_after_ms);
    }
    const int ls_rc = fv_synthesize_clauses_lockstep_stream(
        eng, sub_reqs, pauses, /*emit_ticks=*/2, cb, user, &agg, err_buf, err_cap);
    if (ls_rc >= 0) {
      if (ls_rc == 1 && out_summary) *out_summary = agg;
      return ls_rc;
    }
  }

  for (size_t idx = 0; idx < clauses.size(); ++idx) {
    const Clause& cl = clauses[idx];
    fv_request_t sub = prepare_clause_request(cl);

    const bool is_last_clause = (idx + 1 == clauses.size());
    fv_result_t part{};
    if (cb) {
      // Stream 80 ms AudioVAE grains live inside the AR loop (~70-120 ms TTFA instead of waiting for whole clause).
      struct GrainBridge {
        fv_pcm_chunk_cb_t outer_cb;
        void* outer_user;
        int clause_idx;
        bool is_last_clause;
        int pause_after_ms;
        int grain_idx = 0;
        size_t delivered = 0;
        int aborted = 0;
      } bridge{cb, user, static_cast<int>(idx), is_last_clause, cl.pause_after_ms, 0, 0, 0};

      auto grain_cb = [](const float* pcm, size_t n, int sr, int /*seq*/, int inner_final, void* u) -> int {
        auto* b = static_cast<GrainBridge*>(u);
        std::vector<float> buf(pcm, pcm + n);
        // Gentle per-grain soft limiter (preserves continuity without altering gain floor).
        for (float& x : buf) {
          if (x > 0.94f) x = 0.94f + 0.05f * std::tanh((x - 0.94f) / 0.05f);
          else if (x < -0.94f) x = -0.94f + 0.05f * std::tanh((x + 0.94f) / 0.05f);
        }
        // 4 ms fade-in on grain 0 of each clause to avoid onset clicks.
        if (b->grain_idx == 0 && !buf.empty()) {
          const size_t fade = std::min<size_t>(static_cast<size_t>(sr / 250), buf.size());
          for (size_t i = 0; i < fade; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fade));
            buf[i] *= 0.5f * (1.0f - std::cos(3.14159265f * t));
          }
        }
        if (inner_final && !buf.empty()) {
          const size_t fade = std::min<size_t>(static_cast<size_t>(sr / 250), buf.size());
          for (size_t i = 0; i < fade; ++i) {
            float t = static_cast<float>(i + 1) / static_cast<float>(std::max<size_t>(1, fade));
            buf[buf.size() - fade + i] *= 0.5f * (1.0f + std::cos(3.14159265f * t));
          }
          if (b->pause_after_ms > 0) {
            size_t pad = static_cast<size_t>((static_cast<int64_t>(sr) * b->pause_after_ms) / 1000);
            buf.resize(buf.size() + pad, 0.0f);
          }
        }
        const int outer_final = (inner_final && b->is_last_clause) ? 1 : 0;
        b->grain_idx++;
        b->delivered += buf.size();
        const int cont = b->outer_cb(buf.data(), buf.size(), sr, b->clause_idx, outer_final, b->outer_user);
        if (!cont) b->aborted = 1;
        return cont;
      };

#ifdef FORNACE_VOICE_CPU_ONLY
      constexpr int first_ticks = 1;
#else
      constexpr int first_ticks = 2;
#endif
      if (!fv_synthesize_stream(eng, &sub, first_ticks, grain_cb, &bridge, &part, err_buf, err_cap)) {
        return 0;
      }
      agg.sample_rate = part.sample_rate > 0 ? part.sample_rate : 44100;
      agg.latent_steps += part.latent_steps;
      agg.text_fragments += std::max(1, part.text_fragments);
      agg.prefill_ms += part.prefill_ms;
      agg.ar_flow_ms += part.ar_flow_ms;
      agg.vae_decode_ms += part.vae_decode_ms;
      agg.total_ms += part.total_ms;
      agg.generation = part.generation;
      agg.num_samples += bridge.delivered;
      if (bridge.aborted) {
        aborted = 1;
        break;
      }
    } else {
      if (!fv_synthesize(eng, &sub, &part, err_buf, err_cap)) {
        return 0;
      }
      agg.sample_rate = part.sample_rate > 0 ? part.sample_rate : 44100;
      agg.latent_steps += part.latent_steps;
      agg.text_fragments += std::max(1, part.text_fragments);
      agg.prefill_ms += part.prefill_ms;
      agg.ar_flow_ms += part.ar_flow_ms;
      agg.vae_decode_ms += part.vae_decode_ms;
      agg.total_ms += part.total_ms;
      agg.generation = part.generation;

      std::vector<float> clause_pcm(part.pcm, part.pcm + part.num_samples);
      fv_free_pcm(part.pcm);
      condition_pcm(clause_pcm);
      // Trim excess dead silence at explicit rhythm clause joins so <p> gives an exact
      // natural pause instead of stacking 300 ms tail + 220 ms pause + 200 ms head.
      const size_t frame = static_cast<size_t>(std::max(1, agg.sample_rate / 50));  // 20 ms
      if (idx > 0 && clause_pcm.size() > frame) {
        size_t first_voiced = clause_pcm.size();
        for (size_t f = 0; f < clause_pcm.size() / frame; ++f) {
          float sum = 0.0f;
          const size_t base = f * frame;
          for (size_t i = 0; i < frame; ++i) sum += std::fabs(clause_pcm[base + i]);
          if (sum / static_cast<float>(frame) > 0.003f) {
            first_voiced = base;
            break;
          }
        }
        if (first_voiced < clause_pcm.size() && first_voiced > frame) {
          clause_pcm.erase(clause_pcm.begin(),
                           clause_pcm.begin() + static_cast<long>(first_voiced - frame));
        }
      }
      if (idx + 1 < clauses.size() && clause_pcm.size() > frame) {
        size_t last_voiced_end = clause_pcm.size();
        for (size_t f = clause_pcm.size() / frame; f > 0; --f) {
          float sum = 0.0f;
          const size_t base = (f - 1) * frame;
          for (size_t i = 0; i < frame; ++i) sum += std::fabs(clause_pcm[base + i]);
          if (sum / static_cast<float>(frame) > 0.003f) {
            last_voiced_end = f * frame;
            break;
          }
        }
        const size_t tail_keep = (cl.pause_after_ms > 0) ? (frame * 2) : (frame * 6);
        const size_t new_len = std::min(clause_pcm.size(), last_voiced_end + tail_keep);
        if (new_len < clause_pcm.size()) clause_pcm.resize(new_len);
      }
      if (cl.pause_after_ms > 0) {
        size_t pad = static_cast<size_t>((static_cast<int64_t>(agg.sample_rate) * cl.pause_after_ms) / 1000);
        clause_pcm.resize(clause_pcm.size() + pad, 0.0f);
      }
      append_with_crossfade(full_pcm, clause_pcm.data(), clause_pcm.size(), agg.sample_rate);
    }
  }

  if (!cb) {
    // 5 ms raised-cosine tail fade for zero click on speech end.
    const size_t fade = std::min<size_t>(static_cast<size_t>(agg.sample_rate / 200), full_pcm.size());
    for (size_t i = 0; i < fade; ++i) {
      float t = static_cast<float>(i) / static_cast<float>(fade);
      float w = 0.5f * (1.0f + std::cos(3.14159265358979323846f * t));
      full_pcm[full_pcm.size() - fade + i] *= w;
    }
    agg.num_samples = full_pcm.size();
    agg.pcm = static_cast<float*>(std::malloc(full_pcm.size() * sizeof(float)));
    if (!agg.pcm && !full_pcm.empty()) {
      set_err(err_buf, err_cap, "out of memory allocating expressive PCM");
      return 0;
    }
    if (!full_pcm.empty()) {
      std::memcpy(agg.pcm, full_pcm.data(), full_pcm.size() * sizeof(float));
    }
  }

  agg.duration_s = agg.sample_rate > 0 ? static_cast<double>(agg.num_samples) / agg.sample_rate : 0.0;
  agg.rtf = agg.duration_s > 0.0 ? (agg.total_ms / 1000.0) / agg.duration_s : 0.0;
  if (out_summary) *out_summary = agg;
  else if (agg.pcm) fv_free_pcm(agg.pcm);
  return aborted ? 1 : 1;
}

extern "C" int fv_synthesize_expressive(fv_engine_t* eng, const fv_request_t* req,
                                         int rhythm_mode, fv_result_t* out, char* err_buf,
                                         size_t err_cap) {
  return fv_synthesize_expressive_stream(eng, req, rhythm_mode, nullptr, nullptr, out, err_buf,
                                          err_cap);
}
