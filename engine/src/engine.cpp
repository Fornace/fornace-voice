// fv_* C ABI: request -> prompt -> autoregressive trunk + flow head -> AudioVAE decode.

#include "fornace_voice.h"
#include "expressive_lockstep.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

#include <mlx/backend/metal/metal.h>
#include <mlx/device.h>
#include <mlx/memory.h>

#include "common/json.h"
#include "common/util.h"
#include "common/wav.h"
#include "engine_internal.h"
#include "model/aggregator.h"
#include "model/flow_dit.h"
#include "model/lm_trunk.h"
#include "model/vae_decoder.h"
#include "model/weights.h"
#include "text/segment.h"

using fornace_voice::CachedVoice;
using fornace_voice::GenerationSettings;
using fornace_voice::Json;
#ifdef FORNACE_VOICE_CPU_ONLY
using fornace_voice::AsyncVaeLane;
#endif

namespace {

constexpr size_t kCoResidentCacheLimitBytes = 256ULL * 1024 * 1024;
constexpr size_t kMinWiredResidencyBytes = 1536ULL * 1024 * 1024;
constexpr size_t kMaxWiredResidencyBytes = 3072ULL * 1024 * 1024;
constexpr size_t kWiredHeadroomBytes = 512ULL * 1024 * 1024;

// Enable MLX's native Metal ResidencySets periodic requestResidency() refresh
// before mlx::core::metal::allocator() initializes its singleton, so macOS AGX
// never demotes Fornace Voice's wired weight sets while a co-resident GPU engine (H3 Blaze)
// runs across multi-second idle gaps.
__attribute__((constructor)) void enable_mlx_residency_refresh_early() {
  setenv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "250", 0);
}

size_t query_safe_wired_cap() {
  if (!mx::metal::is_available()) return 0;
  const auto& info = mx::device_info(mx::Device::gpu);
  auto it = info.find("max_recommended_working_set_size");
  if (it == info.end()) return kMaxWiredResidencyBytes;
  if (const auto* ws = std::get_if<size_t>(&it->second)) {
    const size_t quarter = (*ws) / 4;
    if (quarter > 0) return std::min(kMaxWiredResidencyBytes, quarter);
  }
  return kMaxWiredResidencyBytes;
}

void configure_metal_residency(size_t target_wired_bytes) {
  setenv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "250", 0);
  if (!mx::metal::is_available()) return;
  mx::set_cache_limit(kCoResidentCacheLimitBytes);
  const size_t cap = query_safe_wired_cap();
  if (cap > 0) {
    const size_t wired = std::min(cap, std::max(kMinWiredResidencyBytes, target_wired_bytes));
    mx::set_wired_limit(wired);
  }
}

std::string json_val_or_null(const char* v) {
  if (!v || !v[0]) return "null";
  return std::string("\"") + fornace_voice::json_escape(v) + "\"";
}

// Build exact structured instruction JSON matching tts_tasks.py:build_structured_instruction
std::string build_structured_instruction(
    const char* dialect,
    const char* style,
    const char* speed,
    const char* pitch,
    const char* volume,
    const char* emotion,
    const char* ip,
    bool en_schema) {
  std::ostringstream oss;
  if (en_schema) {
    oss << "{\"audio_sequence\": [{\"id\": 1, \"speaker\": \"speaker_1\", "
        << "\"dialect\": " << json_val_or_null(dialect) << ", "
        << "\"style\": " << json_val_or_null(style) << ", "
        << "\"speed\": " << json_val_or_null(speed) << ", "
        << "\"pitch\": " << json_val_or_null(pitch) << ", "
        << "\"volume\": " << json_val_or_null(volume) << ", "
        << "\"emotion\": " << json_val_or_null(emotion) << ", "
        << "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, "
        << "\"ip\": " << json_val_or_null(ip) << "}]}";
  } else {
    oss << "{\"audio_sequence\": [{\"序号\": 1, \"说话人\": \"speaker_1\", "
        << "\"方言\": " << json_val_or_null(dialect) << ", "
        << "\"风格\": " << json_val_or_null(style) << ", "
        << "\"语速\": " << json_val_or_null(speed) << ", "
        << "\"基频\": " << json_val_or_null(pitch) << ", "
        << "\"音量\": " << json_val_or_null(volume) << ", "
        << "\"情感\": " << json_val_or_null(emotion) << ", "
        << "\"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, "
        << "\"IP\": " << json_val_or_null(ip) << "}]}";
  }
  return oss.str();
}

std::string trim_lower_ascii(const char* raw) {
  if (!raw) return "";
  std::string s(raw);
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  s = s.substr(a, b - a);
  for (char& c : s) {
    if (static_cast<unsigned char>(c) < 128) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  return s;
}

// Canonical English emotion/prosody normalization for unified v2 English direction prompts.
std::string normalize_emotion_en(const char* raw) {
  std::string s = trim_lower_ascii(raw);
  if (s.empty()) return "";
  if (s == "\xe9\xab\x98\xe5\x85\xb4" || s == "happy" || s == "joy" || s == "joyful" ||
      s == "cheerful" || s == "amused" || s == "playful" || s == "elated" ||
      s == "felice" || s == "allegro" || s == "allegra" || s == "gioia") {
    return "happy";
  }
  if (s == "\xe6\x82\xb2\xe4\xbc\xa4" || s == "sad" || s == "sadness" || s == "sorrow" ||
      s == "melancholy" || s == "grief" || s == "triste" || s == "tristezza") {
    return "sad";
  }
  if (s == "\xe6\x84\xa4\xe6\x80\x92" || s == "angry" || s == "anger" || s == "furious" ||
      s == "mad" || s == "irritated" || s == "arrabbiato" || s == "arrabbiata" || s == "rabbia") {
    return "angry";
  }
  if (s == "\xe6\x81\x90\xe6\x83\xa7" || s == "fear" || s == "fearful" || s == "afraid" ||
      s == "scared" || s == "terrified" || s == "anxious" || s == "paura" ||
      s == "spaventato" || s == "spaventata") {
    return "fearful";
  }
  if (s == "\xe5\x8e\x8c\xe6\x81\xb6" || s == "disgust" || s == "disgusted" || s == "contempt" ||
      s == "disprezzo" || s == "disgusto") {
    return "disgusted";
  }
  if (s == "\xe6\x83\x8a\xe8\xae\xb6" || s == "surprise" || s == "surprised" || s == "shocked" ||
      s == "astonished" || s == "sorpreso" || s == "sorpresa") {
    return "surprised";
  }
  if (s == "\xe4\xb8\xad\xe6\x80\xa7" || s == "neutral" || s == "calm" || s == "even" ||
      s == "matter-of-fact" || s == "neutro" || s == "neutra" || s == "calmo" || s == "calma") {
    return "neutral";
  }
  throw std::runtime_error(
      "fv_synthesize: unknown emotion '" + std::string(raw) +
      "' (happy, sad, angry, fearful, disgusted, surprised, neutral)");
}

std::string normalize_speed_en(const char* raw) {
  std::string s = trim_lower_ascii(raw);
  if (s.empty()) return "";
  if (s == "\xe6\x85\xa2\xe9\x80\x9f" || s == "\xe6\x85\xa2" || s == "slow" || s == "low" ||
      s == "unhurried" || s == "lento" || s == "lenta") {
    return "slow";
  }
  if (s == "\xe4\xb8\xad\xe9\x80\x9f" || s == "\xe4\xb8\xad" || s == "medium" || s == "normal" ||
      s == "moderate" || s == "medio" || s == "media" || s == "normale") {
    return "medium";
  }
  if (s == "\xe5\xbf\xab\xe9\x80\x9f" || s == "\xe5\xbf\xab" || s == "fast" || s == "high" ||
      s == "quick" || s == "brisk" || s == "rapid" || s == "veloce" || s == "rapido" || s == "rapida") {
    return "fast";
  }
  throw std::runtime_error(
      "fv_synthesize: unknown speed '" + std::string(raw) + "' (slow, medium, fast)");
}

std::string normalize_level_en(const char* raw, const char* field_name) {
  std::string s = trim_lower_ascii(raw);
  if (s.empty()) return "";
  if (s == "\xe4\xbd\x8e" || s == "low" || s == "deep" || s == "quiet" || s == "soft" ||
      s == "basso" || s == "bassa" || s == "piano") {
    return "low";
  }
  if (s == "\xe4\xb8\xad" || s == "medium" || s == "normal" || s == "moderate" ||
      s == "medio" || s == "media" || s == "normale") {
    return "medium";
  }
  if (s == "\xe9\xab\x98" || s == "high" || s == "bright" || s == "loud" ||
      s == "alto" || s == "alta" || s == "forte") {
    return "high";
  }
  throw std::runtime_error(std::string("fv_synthesize: unknown ") + field_name + " '" +
                           std::string(raw) + "' (low, medium, high)");
}

std::string emotion_en_to_zh(const std::string& e) {
  if (e == "happy") return "\xe9\xab\x98\xe5\x85\xb4";
  if (e == "sad") return "\xe6\x82\xb2\xe4\xbc\xa4";
  if (e == "angry") return "\xe6\x84\xa4\xe6\x80\x92";
  if (e == "fearful") return "\xe6\x81\x90\xe6\x83\xa7";
  if (e == "disgusted") return "\xe5\x8e\x8c\xe6\x81\xb6";
  if (e == "surprised") return "\xe6\x83\x8a\xe8\xae\xb6";
  if (e == "neutral") return "\xe4\xb8\xad\xe6\x80\xa7";
  return "";
}

std::string speed_en_to_zh(const std::string& s) {
  if (s == "slow") return "\xe6\x85\xa2\xe9\x80\x9f";
  if (s == "medium") return "\xe4\xb8\xad\xe9\x80\x9f";
  if (s == "fast") return "\xe5\xbf\xab\xe9\x80\x9f";
  return "";
}

std::string level_en_to_zh(const std::string& l) {
  if (l == "low") return "\xe4\xbd\x8e";
  if (l == "medium") return "\xe4\xb8\xad";
  if (l == "high") return "\xe9\xab\x98";
  return "";
}

// Compile explicit acting/prosody controls into one natural English direction string
// matching the v2 8-language manifest contract (zero Chinese keys, zero basic task).
std::string build_english_direction(const char* style, const char* freeform,
                                    const std::string& emotion, const std::string& speed,
                                    const std::string& pitch, const std::string& volume) {
  std::vector<std::string> parts;
  if (freeform && freeform[0]) {
    std::string base(freeform);
    while (!base.empty() && (base.back() == ' ' || base.back() == '.')) base.pop_back();
    if (!base.empty()) parts.push_back(std::move(base));
  } else if (style && style[0]) {
    parts.push_back(std::string(style));
  }
  if (!emotion.empty()) {
    if (emotion == "happy") parts.push_back("warm, cheerful, happy delivery");
    else if (emotion == "sad") parts.push_back("tender, somber, sad delivery");
    else if (emotion == "angry") parts.push_back("firm, intense, angry delivery");
    else if (emotion == "fearful") parts.push_back("tense, anxious, fearful delivery");
    else if (emotion == "disgusted") parts.push_back("sharp, disdainful, disgusted delivery");
    else if (emotion == "surprised") parts.push_back("animated, startled, surprised delivery");
    else parts.push_back("natural, calm conversational delivery");
  } else if (parts.empty()) {
    parts.push_back("natural, expressive conversational delivery");
  }
  if (!speed.empty()) {
    if (speed == "fast") parts.push_back("brisk pace");
    else if (speed == "slow") parts.push_back("unhurried, slow pace");
    else parts.push_back("medium pace");
  }
  if (!pitch.empty() && pitch != "medium") {
    parts.push_back(pitch == "high" ? "elevated pitch inflection" : "lower pitch inflection");
  }
  if (!volume.empty() && volume != "medium") {
    parts.push_back(volume == "high" ? "high vocal energy" : "soft, restrained energy");
  }
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += ", ";
    out += parts[i];
  }
  if (!out.empty()) {
    out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
    if (out.back() != '.' && out.back() != '!' && out.back() != '?') out.push_back('.');
  }
  return out;
}

std::string resolve_target_language(const char* lang) {
  if (!lang || !lang[0]) return "";
  std::string s = trim_lower_ascii(lang);
  if (s == "zh" || s == "zh-cn" || s == "chinese") return "Chinese";
  if (s == "en" || s == "english") return "English";
  if (s == "ja" || s == "japanese") return "Japanese";
  if (s == "ko" || s == "korean") return "Korean";
  if (s == "de" || s == "german") return "German";
  if (s == "fr" || s == "french") return "French";
  if (s == "es" || s == "spanish") return "Spanish";
  if (s == "it" || s == "italian") return "Italian";
  return std::string(lang);
}

std::string resolve_target_language_for_request(const char* lang, const char* voice_ref) {
  std::string resolved = resolve_target_language(lang);
  if (!resolved.empty()) return resolved;
  if (!voice_ref || !voice_ref[0]) return "";
  std::string vr(voice_ref);
  if (vr.size() > 3 && vr[2] == '-') {
    const std::string pref = vr.substr(0, 2);
    const std::string inferred = resolve_target_language(pref.c_str());
    if (inferred != pref) return inferred;
  }
  return "";
}

// Count voiced latent steps in a decoded slice so voice_design continuation carries real
// speech (+ at most 1 breath tick) and never contaminates the next slice with 0.5-0.9 s
// of dead trailing silence.
int count_voiced_latent_steps(const std::vector<float>& piece, size_t total_steps,
                              float threshold) {
  if (total_steps <= 1) return static_cast<int>(total_steps);
  const size_t hop = static_cast<size_t>(fornace_voice::kTickSamples);
  if (piece.size() < hop) {
    return (total_steps > 2) ? static_cast<int>(total_steps - 1) : static_cast<int>(total_steps);
  }
  const size_t decoded_ticks = piece.size() / hop;
  size_t silent_tail = 0;
  for (size_t t = decoded_ticks; t > 0; --t) {
    const float* p = piece.data() + (t - 1) * hop;
    float sum = 0.0f;
    for (size_t i = 0; i < hop; ++i) sum += std::fabs(p[i]);
    if (sum / static_cast<float>(hop) <= threshold) {
      ++silent_tail;
    } else {
      break;
    }
  }
  // Keep up to 1 trailing tick past the last voiced tick; always drop at least the stop tick.
  const size_t drop = std::max<size_t>(1, silent_tail);
  const size_t keep = (total_steps > drop) ? (total_steps - drop) : 1;
  return static_cast<int>(keep);
}

// Append a decoded fragment to `dst` with a 5 ms raised-cosine crossfade so adjacent
// fragments join cleanly without clicks or truncated consonants.
void append_fragment_crossfade(std::vector<float>& dst, const std::vector<float>& src,
                               int sample_rate) {
  if (src.empty()) return;
  if (dst.empty()) {
    dst.insert(dst.end(), src.begin(), src.end());
    return;
  }
  const size_t xfade = std::min<size_t>(
      static_cast<size_t>(std::max(1, sample_rate / 200)),  // 5 ms
      std::min(dst.size(), src.size()));
  const size_t dst_start = dst.size() - xfade;
  for (size_t i = 0; i < xfade; ++i) {
    const float a = 0.5f * (1.0f - std::cos(3.14159265358979323846f *
                                            static_cast<float>(i + 1) / static_cast<float>(xfade)));
    dst[dst_start + i] = dst[dst_start + i] * (1.0f - a) + src[i] * a;
  }
  dst.insert(dst.end(), src.begin() + static_cast<long>(xfade), src.end());
}

// Plain synthesis tasks (no instruction) and the instruction tasks, lowercase.
const char* const kTasks[] = {"tts", "multilingual", "freeform", "voice_design",
                              "ip", "emotion", "basic", "dialect"};

std::string resolve_task(const char* task) {
  std::string t = (task && task[0]) ? task : "tts";
  std::transform(t.begin(), t.end(), t.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  for (const char* known : kTasks) {
    if (t == known) return t;
  }
  throw std::runtime_error("fv_synthesize: unknown task '" + std::string(task) +
                           "' (tts, multilingual, freeform, voice_design, ip, emotion, basic, dialect)");
}

// Fragment length for long text, in the units of text/segment.h: 12 words or 24 CJK characters, about 4 s. Measured
// on the 13 s test sentence (4 voices, 2 seeds, cfg 2): in one piece 50% of the frames after 8 s carry a steady
// narrow tone; in fragments of this length, none.
constexpr int kMaxTextUnits = 20;

// Fragments synthesized together. With a cached voice every fragment is independent, and one autoregressive step
// reads every weight of the trunk and of the flow head whatever the batch: measured on M5 Max the 10-step flow graph
// costs 16.9 ms at batch 1, 17.9 ms at batch 8, 20.0 ms at batch 16 and 23.7 ms at batch 24. Batching therefore makes
// a paragraph cost one fragment's per-step time instead of one per fragment, and sixteen fragments still cost barely
// more than one, which keeps a long text to a couple of groups.
constexpr int kMaxFragmentBatch = 16;

GenerationSettings load_generation_settings(const std::string& model_dir) {
  const std::string path = model_dir + "/generation.json";
  if (!std::ifstream(path).good()) {
    throw std::runtime_error("missing required " + path + " (generation contract)");
  }
  std::string jerr;
  Json::Ptr root = Json::parse(fornace_voice::read_text_file(path), jerr);
  if (!root || !root->is_obj()) {
    throw std::runtime_error("Failed to parse " + path + ": " + jerr);
  }

  static const char* const kKeys[] = {
      "sample_rate", "cfg_scale", "flow_steps", "sigma", "temperature",
      "sway_sampling_coef", "use_epss", "max_decode_steps", "max_cache_len",
      "stop_threshold", "min_decode_steps", "silence_frame_seconds",
      "silence_threshold", "silence_tail_seconds", "meanflow", "prompt_schema"};
  for (const auto& kv : root->obj) {
    bool known = false;
    for (const char* key : kKeys) {
      if (kv.first == key) {
        known = true;
        break;
      }
    }
    if (!known) {
      throw std::runtime_error("generation.json: unsupported option '" + kv.first + "'");
    }
  }

  auto field = [&](const char* key) -> const Json& {
    Json::Ptr v = root->get(key);
    if (!v) throw std::runtime_error(std::string("generation.json: missing '") + key + "'");
    return *v;
  };
  auto number = [&](const char* key) -> double {
    const Json& v = field(key);
    if (!v.is_num() || !std::isfinite(v.num)) {
      throw std::runtime_error(std::string("generation.json: '") + key + "' must be a finite number");
    }
    return v.num;
  };
  auto integer = [&](const char* key) -> int {
    const double d = number(key);
    if (d != std::floor(d) || d < INT32_MIN || d > INT32_MAX) {
      throw std::runtime_error(std::string("generation.json: '") + key + "' must be an integer");
    }
    return static_cast<int>(d);
  };
  auto boolean = [&](const char* key) -> bool {
    const Json& v = field(key);
    if (v.type != Json::BOOL) {
      throw std::runtime_error(std::string("generation.json: '") + key + "' must be a boolean");
    }
    return v.b;
  };

  GenerationSettings g;
  g.sample_rate = integer("sample_rate");
  g.cfg_scale = static_cast<float>(number("cfg_scale"));
  g.flow_steps = integer("flow_steps");
  g.sigma = static_cast<float>(number("sigma"));
  g.temperature = static_cast<float>(number("temperature"));
  const Json& sway = field("sway_sampling_coef");
  if (sway.is_null()) {
    g.sway_sampling_coef = 0.0f;  // official None means no sway transform
  } else {
    if (!sway.is_num() || !std::isfinite(sway.num)) {
      throw std::runtime_error("generation.json: 'sway_sampling_coef' must be a finite number or null");
    }
    g.sway_sampling_coef = static_cast<float>(sway.num);
  }
  g.use_epss = boolean("use_epss");
  g.max_decode_steps = integer("max_decode_steps");
  g.max_cache_len = integer("max_cache_len");
  g.stop_threshold = static_cast<float>(number("stop_threshold"));
  g.min_decode_steps = integer("min_decode_steps");
  g.silence_frame_seconds = static_cast<float>(number("silence_frame_seconds"));
  g.silence_threshold = static_cast<float>(number("silence_threshold"));
  g.silence_tail_seconds = static_cast<float>(number("silence_tail_seconds"));

  if (Json::Ptr mf = root->get("meanflow")) {
    if (!mf->is_obj()) {
      throw std::runtime_error("generation.json: 'meanflow' must be an object");
    }
    for (const auto& kv : mf->obj) {
      if (kv.first == "steps" || kv.first == "fallback_steps") {
        if (!kv.second || !kv.second->is_num() || !std::isfinite(kv.second->num) ||
            kv.second->num != std::floor(kv.second->num) || kv.second->num < 1) {
          throw std::runtime_error("generation.json: meanflow." + kv.first + " must be a positive integer");
        }
      } else if (kv.first == "omega_convention") {
        if (!kv.second || !kv.second->is_str() || kv.second->str != "cfg/(1+cfg)") {
          throw std::runtime_error("generation.json: unsupported meanflow.omega_convention");
        }
      } else {
        throw std::runtime_error("generation.json: unsupported meanflow option '" + kv.first + "'");
      }
    }
  }

  if (Json::Ptr ps = root->get("prompt_schema")) {
    if (!ps->is_str() || (ps->str != "legacy_zh" && ps->str != "english_freeform")) {
      throw std::runtime_error(
          "generation.json: 'prompt_schema' must be 'legacy_zh' or 'english_freeform'");
    }
    g.prompt_schema = ps->str;
  }

  if (g.sample_rate != 44100) {
    throw std::runtime_error("generation.json: sample_rate=" + std::to_string(g.sample_rate) +
                             " is unsupported by the 44100 Hz native AudioVAE decoder");
  }
  if (g.flow_steps < 1) {
    throw std::runtime_error("generation.json: flow_steps must be >= 1");
  }
  if (g.sigma < 0.0f) {
    throw std::runtime_error("generation.json: sigma must be >= 0");
  }
  if (g.temperature < 0.0f) {
    throw std::runtime_error("generation.json: temperature must be >= 0");
  }
  if (g.max_decode_steps < 1) {
    throw std::runtime_error("generation.json: max_decode_steps must be >= 1");
  }
  if (g.max_cache_len < 1) {
    throw std::runtime_error("generation.json: max_cache_len must be >= 1");
  }
  if (g.stop_threshold < 0.0f || g.stop_threshold > 1.0f) {
    throw std::runtime_error("generation.json: stop_threshold must be in [0, 1]");
  }
  if (g.min_decode_steps < 0 || g.min_decode_steps > g.max_decode_steps) {
    throw std::runtime_error(
        "generation.json: min_decode_steps must be in [0, max_decode_steps]");
  }
  if (g.silence_frame_seconds <= 0.0f) {
    throw std::runtime_error("generation.json: silence_frame_seconds must be > 0");
  }
  if (g.silence_threshold < 0.0f) {
    throw std::runtime_error("generation.json: silence_threshold must be >= 0");
  }
  if (g.silence_tail_seconds < 0.0f) {
    throw std::runtime_error("generation.json: silence_tail_seconds must be >= 0");
  }
  return g;
}

void fill_generation(fv_generation_t* out, const GenerationSettings& g,
                     float cfg_scale, int flow_steps, float sigma,
                     float temperature, int max_decode_steps, int applied_decode_steps) {
  out->sample_rate = g.sample_rate;
  out->cfg_scale = cfg_scale;
  out->flow_steps = flow_steps;
  out->sigma = sigma;
  out->temperature = temperature;
  out->sway_sampling_coef = g.sway_sampling_coef;
  out->use_epss = g.use_epss ? 1 : 0;
  out->max_decode_steps = max_decode_steps;
  out->max_cache_len = g.max_cache_len;
  out->stop_threshold = g.stop_threshold;
  out->min_decode_steps = g.min_decode_steps;
  out->silence_frame_seconds = g.silence_frame_seconds;
  out->silence_threshold = g.silence_threshold;
  out->silence_tail_seconds = g.silence_tail_seconds;
  out->applied_decode_steps = applied_decode_steps;
}

struct PreparedConditioning {
  std::string task;
  std::string prompt;
  std::string instr;
  bool use_zero_spk = false;
  const mx::array* spk_proj_ptr = nullptr;
  const mx::array* prompt_lat_ptr = nullptr;
  const mx::array* prompt_hid_ptr = nullptr;
  std::string prompt_text;
};

// Single canonical prompt + speaker-conditioning resolver shared by non-streaming, streaming,
// expressive, and lockstep paths. Owns all constructed strings cleanly with zero lifetime UB.
PreparedConditioning prepare_conditioning(const fv_engine_t* eng, const fv_request_t* req) {
  PreparedConditioning pc;
  pc.task = resolve_task(req->task);
  pc.prompt = "Please generate speech based on the following description.\n";
  const std::string lang = resolve_target_language_for_request(req->language_id, req->voice_ref);
  if (!lang.empty() && pc.task != "dialect") {
    pc.prompt += "Target language: " + lang + ".\n";
  }

  const bool no_spk_block = req->speaker_slot == FV_SPEAKER_NONE;
  pc.use_zero_spk = req->speaker_slot == FV_SPEAKER_ZERO;
  const bool has_freeform = (req->instruction && req->instruction[0]);
  const bool has_ip = (req->ip_voice && req->ip_voice[0]);
  const bool has_style = (req->style && req->style[0]);
  const bool has_dialect = (req->dialect && req->dialect[0]);
  const std::string em_en = normalize_emotion_en(req->emotion);
  const std::string sp_en = normalize_speed_en(req->speed);
  const std::string pi_en = normalize_level_en(req->pitch, "pitch");
  const std::string vo_en = normalize_level_en(req->volume, "volume");
  const bool has_non_default_prosody =
      (!sp_en.empty() && sp_en != "medium") ||
      (!pi_en.empty() && pi_en != "medium") ||
      (!vo_en.empty() && vo_en != "medium");

  if (eng->gen.prompt_schema == "english_freeform") {
    // Unified v2 English direction contract: zero basic task, zero Chinese JSON keys/values.
    // Plain TTS (task=="tts" without explicit direction/style/emotion or non-default prosody)
    // keeps pc.instr empty so it stays strictly on the plain-TTS training distribution.
    if ((pc.task == "voice_design" || has_style || pc.task == "ip" || has_ip) && !no_spk_block) {
      pc.use_zero_spk = true;
    }
    if (pc.task == "ip" || has_ip) {
      pc.instr = build_structured_instruction(nullptr, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, has_ip ? req->ip_voice : nullptr, true);
    } else if (pc.task == "freeform" || has_freeform || pc.task == "voice_design" || has_style ||
        pc.task == "emotion" || !em_en.empty() || pc.task == "basic" || has_non_default_prosody) {
      pc.instr = build_english_direction(has_style ? req->style : nullptr,
                                         has_freeform ? req->instruction : nullptr,
                                         em_en, sp_en, pi_en, vo_en);
    } else if (pc.task == "dialect" || has_dialect) {
      pc.instr = build_structured_instruction(req->dialect, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, nullptr, true);
    }
  } else {
    // Legacy v1 checkpoint contract (20261207b): Chinese structured JSON + English freeform.
    const bool has_basic_legacy = pc.task == "basic" || has_non_default_prosody;
    std::string sp_zh = speed_en_to_zh(sp_en);
    std::string pi_zh = level_en_to_zh(pi_en);
    std::string vo_zh = level_en_to_zh(vo_en);
    const std::string em_zh = emotion_en_to_zh(em_en);
    if (has_basic_legacy) {
      if (sp_zh.empty()) sp_zh = "\xe4\xb8\xad\xe9\x80\x9f";  // 中速
      if (pi_zh.empty()) pi_zh = "\xe4\xb8\xad";              // 中
      if (vo_zh.empty()) vo_zh = "\xe4\xb8\xad";              // 中
    }
    if (pc.task == "freeform" || has_freeform) {
      pc.instr = req->instruction ? req->instruction : "";
    } else if (pc.task == "dialect" || has_dialect) {
      pc.instr = build_structured_instruction(req->dialect, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, nullptr, true);
    } else if (pc.task == "ip" || has_ip || pc.task == "voice_design" || has_style ||
               pc.task == "emotion" || !em_zh.empty() || has_basic_legacy) {
      if ((pc.task == "ip" || has_ip || pc.task == "voice_design" || has_style) && !no_spk_block) {
        pc.use_zero_spk = true;
      }
      pc.instr = build_structured_instruction(
          nullptr,
          has_style ? req->style : nullptr,
          has_basic_legacy ? sp_zh.c_str() : nullptr,
          has_basic_legacy ? pi_zh.c_str() : nullptr,
          has_basic_legacy ? vo_zh.c_str() : nullptr,
          !em_zh.empty() ? em_zh.c_str() : nullptr,
          has_ip ? req->ip_voice : nullptr,
          false);
    }
  }

  const bool want_prompt_latent = (req->use_prompt_latent == FV_PROMPT_LATENT_DEFAULT)
                                      ? pc.instr.empty()
                                      : (req->use_prompt_latent != 0);
  if (req->voice_ref && req->voice_ref[0] && !pc.use_zero_spk) {
    auto it = eng->voices.find(req->voice_ref);
    if (it == eng->voices.end()) {
      throw std::runtime_error(std::string("Unknown cached voice_ref: ") + req->voice_ref);
    }
    if (!no_spk_block) pc.spk_proj_ptr = &it->second.spk_proj;
    if (want_prompt_latent && !it->second.text.empty()) {
      pc.prompt_lat_ptr = &it->second.prompt_latent;
      pc.prompt_hid_ptr = &it->second.prompt_hidden;
      pc.prompt_text = it->second.text;
      if (eng->gen.prompt_schema == "english_freeform" &&
          lang != "Japanese" && lang != "Chinese" && pc.prompt_text.back() != ' ') {
        pc.prompt_text.push_back(' ');
      }
    }
  }
  return pc;
}

}  // namespace

extern "C" fv_config_t fv_config_default(void) {
  fv_config_t c{};
  c.model_dir = nullptr;  // $HOME/Models/fornace-voice-current
  c.dtype = "bf16";
  return c;
}

extern "C" fv_request_t fv_request_default(void) {
  fv_request_t r{};
  r.task = "tts";
  r.text = "";
  r.language_id = nullptr;
  r.voice_ref = nullptr;
  r.use_prompt_latent = FV_PROMPT_LATENT_DEFAULT;
  r.speaker_slot = FV_SPEAKER_DEFAULT;
  r.ip_voice = nullptr;
  r.instruction = nullptr;
  r.style = nullptr;
  r.emotion = nullptr;
  r.speed = nullptr;
  r.pitch = nullptr;
  r.volume = nullptr;
  r.dialect = nullptr;
  r.cfg_scale = FV_GENERATION_INHERIT_FLOAT;
  r.flow_steps = FV_GENERATION_INHERIT_INT;
  r.sigma = FV_GENERATION_INHERIT_FLOAT;
  r.temperature = FV_GENERATION_INHERIT_FLOAT;
  r.max_decode_steps = FV_GENERATION_INHERIT_INT;
  r.seed = 42;
  r.trim_silence = 1;
  return r;
}

extern "C" fv_engine_t* fv_engine_create(const fv_config_t* cfg, char* err_buf, size_t err_cap) {
  const fv_config_t c = cfg ? *cfg : fv_config_default();
  auto* eng = new fv_engine();
  try {
#ifdef FORNACE_VOICE_CPU_ONLY
    if (!mx::is_available(mx::Device::cpu) || mx::is_available(mx::Device::gpu) ||
        mx::default_device() != mx::Device::cpu) {
      throw std::runtime_error("Fornace Voice CPU requires CPU-only MLX with the CPU default device");
    }
#endif
    eng->model_dir = (c.model_dir && c.model_dir[0]) ? c.model_dir : fornace_voice::default_model_dir();
    eng->dtype = fornace_voice::parse_dtype((c.dtype && c.dtype[0]) ? c.dtype : "bf16");
    eng->gen = load_generation_settings(eng->model_dir);
    // Keep Fornace Voice weights & active KV/VAE buffers wired in Metal residency and cap dead MLX cache
    // so co-resident GPU workloads (H3 Blaze) never page out Fornace Voice or get displaced by stale buffers.
    configure_metal_residency(kMaxWiredResidencyBytes);
    // One checkpoint parse, one materialising eval. Each component hands its
    // compute-dtype copies to `pending` instead of running its own mx::eval, so
    // engine creation costs a single GPU round trip for ~14 GB of weights reads
    // instead of thirteen.
    {
      const fornace_voice::WeightMap weights = fornace_voice::load_model_weights(eng->model_dir);
      std::vector<mx::array> pending;
      eng->llm.load(weights, eng->model_dir, eng->dtype, &pending);
      eng->aggregator.load(weights, eng->dtype, &pending);
      eng->flow.load(weights, eng->dtype, &eng->aggregator, &pending);
      eng->vae.load(weights, eng->dtype, &pending);

      // Pre-encoded voices: <model_dir>/voices/voices_manifest.json + voices_cache.safetensors.
      const std::string vman_path = eng->model_dir + "/voices/voices_manifest.json";
      if (std::ifstream(vman_path).good()) {
        std::string jerr;
        Json::Ptr root = Json::parse(fornace_voice::read_text_file(vman_path), jerr);
        if (!root || !root->is_obj()) {
          throw std::runtime_error("Failed to parse voices_manifest.json: " + jerr);
        }
        auto [tensors, _] = mx::load_safetensors(eng->model_dir + "/voices/voices_cache.safetensors");
        for (const auto& [vname, meta] : root->obj) {
          CachedVoice cv;
          cv.text = (*meta)["text"].str;
          cv.spk_proj = mx::astype(tensors.at(vname + ".spk_proj"), eng->dtype);
          cv.prompt_latent = mx::astype(tensors.at(vname + ".prompt_latent"), eng->dtype);
          cv.prompt_hidden = mx::astype(tensors.at(vname + ".prompt_hidden"), eng->dtype);
          pending.insert(pending.end(), {cv.spk_proj, cv.prompt_latent, cv.prompt_hidden});
          eng->voices[vname] = std::move(cv);
        }
      }
      if (!pending.empty()) mx::eval(pending);
    }
    if (mx::metal::is_available()) {
      mx::clear_cache();
      configure_metal_residency(mx::get_active_memory() + kWiredHeadroomBytes);
    }
    return eng;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    delete eng;
    return nullptr;
  }
}

extern "C" void fv_engine_destroy(fv_engine_t* eng) {
  delete eng;
  if (mx::metal::is_available()) {
    mx::clear_cache();
  }
}

static int fv_synthesize_impl(fv_engine_t* eng, const fv_request_t* req, int emit_ticks,
                               fv_pcm_chunk_cb_t cb, void* user, fv_result_t* out,
                               char* err_buf, size_t err_cap, bool prepare_only = false) {
  if (!eng || !req || (!prepare_only && ((!out && !cb) || !req->text || !req->text[0]))) {
    fornace_voice::set_err(err_buf, err_cap, "Invalid arguments or empty text");
    return 0;
  }
  fv_result_t local_out{};
  fv_result_t* target_out = out ? out : &local_out;
  std::memset(target_out, 0, sizeof(*target_out));
  try {
    const GenerationSettings& g = eng->gen;
    auto resolve_int = [](int value, int declared) {
      return value == FV_GENERATION_INHERIT_INT ? declared : value;
    };
    auto resolve_float = [](float value, float declared) {
      return value == FV_GENERATION_INHERIT_FLOAT ? declared : value;
    };
    const int default_flow_steps =
        (eng->flow.has_meanflow() && g.flow_steps < 2) ? 2 : g.flow_steps;
    const int flow_steps = resolve_int(req->flow_steps, default_flow_steps);
    const float cfg_scale = resolve_float(req->cfg_scale, g.cfg_scale);
    const float sigma = resolve_float(req->sigma, g.sigma);
    const float temperature = resolve_float(req->temperature, g.temperature);
    const int requested_max_steps = resolve_int(req->max_decode_steps, g.max_decode_steps);
    if (flow_steps < 1) {
      throw std::runtime_error("fv_synthesize: flow_steps must be >= 1");
    }
    if (!std::isfinite(cfg_scale)) {
      throw std::runtime_error("fv_synthesize: cfg_scale must be finite");
    }
    if (!std::isfinite(sigma) || sigma < 0.0f) {
      throw std::runtime_error("fv_synthesize: sigma must be a finite value >= 0");
    }
    if (!std::isfinite(temperature) || temperature < 0.0f) {
      throw std::runtime_error("fv_synthesize: temperature must be a finite value >= 0");
    }
    if (requested_max_steps < 1) {
      throw std::runtime_error("fv_synthesize: max_decode_steps must be >= 1");
    }

    double t_start = fornace_voice::now_ms();
    PreparedConditioning pc = prepare_conditioning(eng, req);
    const std::string& prompt = pc.prompt;
    const std::string& instr = pc.instr;
    const bool use_zero_spk = pc.use_zero_spk;
    const mx::array* spk_proj_ptr = pc.spk_proj_ptr;
    const mx::array* prompt_lat_ptr = pc.prompt_lat_ptr;
    const mx::array* prompt_hid_ptr = pc.prompt_hid_ptr;
    std::string& prompt_text = pc.prompt_text;
    if (prepare_only) {
#ifdef FORNACE_VOICE_CPU_ONLY
      if (req->text && *req->text) {
        throw std::invalid_argument("Do not supply utterance text when preparing a voice");
      }
      auto input = eng->llm.prepare_input_embed(prompt, "", instr, spk_proj_ptr, use_zero_spk,
                                                prompt_lat_ptr, prompt_hid_ptr, prompt_text);
      bool hit = false;
      eng->llm.prepare_voice_prefix(input, hit);
      return 1;
#else
      throw std::runtime_error("Character prefix preparation requires CPU Talk");
#endif
    }
    // Long text is always synthesized in fragments and joined (text/segment.h). With a cached voice every fragment
    // takes that voice. Without one, the first fragment's own audio becomes the prompt of the fragments after it
    // (upstream does the same for split Voice Design), so the voice it drew carries through.
    const std::vector<std::string> fragments = fornace_voice::split_text(req->text, kMaxTextUnits);
    if (!eng->piece_seconds_keep) eng->piece_seconds.clear();
    const auto log_piece = [&](size_t samples) {
      eng->piece_seconds.push_back(static_cast<float>(samples) / static_cast<float>(g.sample_rate));
    };
    // Carry slice 0's audio ONLY when there is neither a reference clip nor a speaker
    // embedding (voice_design / -v none). When a speaker embedding is present (directed,
    // emotion, whisper, or plain TTS), never inject out-of-distribution <audioPatch>
    // latents from slice 0 into subsequent slices.
    const bool carry_voice = (prompt_lat_ptr == nullptr && spk_proj_ptr == nullptr);
    mx::array carried_latent = mx::array(0.0f), carried_hidden = mx::array(0.0f);

    std::vector<float> pcm;
    int latent_steps = 0, applied_steps = requested_max_steps;
    double prefill_ms = 0.0, ar_flow_ms = 0.0, vae_decode_ms = 0.0;
    const bool use_compiled_meanflow =
        (eng->dtype != mx::float32) &&
        eng->flow.has_meanflow() &&
        (flow_steps == 1 || flow_steps == 2) &&
        (temperature <= 0.0f);
    const bool use_compiled_flow =
        use_compiled_meanflow ||
        ((eng->dtype != mx::float32) &&
         fornace_voice::FlowDiT::has_compiled_graph(flow_steps) &&
         (temperature <= 0.0f) &&
         g.use_epss &&
         (g.sway_sampling_coef == fornace_voice::FlowDiT::kCompiledSwayCoef));

    std::optional<mx::array> guidance;
    if (use_compiled_meanflow && mx::default_device() == mx::Device::cpu) {
      guidance = eng->flow.meanflow_guidance(cfg_scale);
      mx::eval(*guidance);
    }

    // One fragment through the autoregressive loop, decoded with its own clean AudioVAE pass.
    auto synthesize_one = [&](const std::string& fragment, size_t index) -> std::vector<float> {
      const bool is_last_fragment = (index + 1 == fragments.size());
      const double t_fragment = fornace_voice::now_ms();
      fornace_voice::PromptInput pin = eng->llm.prepare_input_embed(
          prompt, fragment, instr, spk_proj_ptr, use_zero_spk, prompt_lat_ptr, prompt_hid_ptr, prompt_text);

      fornace_voice::KVCache cache;
      cache.reset();
      mx::random::seed(req->seed);

      int max_steps = requested_max_steps;
      const int budget = g.max_cache_len - static_cast<int>(pin.input_ids.size());
      if (budget < 1) {
        throw std::runtime_error("fv_synthesize: prompt consumes the declared max_cache_len=" +
                                 std::to_string(g.max_cache_len) + " plus one decode step");
      }
      if (max_steps > budget) max_steps = budget;

      mx::array lat_hist = mx::astype(pin.initial_history, eng->dtype);
      // Anchor-to-slice-0 continuation: when slice 0 has no reference prompt latent (directed/
      // speaker-only tasks), carry slice 0's voiced latents into all subsequent slices so
      // timbre/cadence stay locked without generational telephone-game drift across 3+ slices.
      // When slice 0 already has a recorded reference prompt latent (undirected TTS), keep that
      // clean recorded anchor across slices.
      const bool keep_embeds = (carry_voice && index == 0) && !is_last_fragment;
      std::vector<mx::array> sampled_list, embeds_list;
      sampled_list.reserve(max_steps);
      if (keep_embeds) embeds_list.reserve(max_steps);

      double t_prefill_done = 0.0;
      bool stopped_on_prob = false;
      // One blocking wait per step: the stop head. It reads z_diff and nothing else, so waiting on it parks for the
      // previous trunk row alone while the previous step's flow solve is still in flight, and the flow plus the next
      // trunk row are chained into a single mx::async_eval so neither is ever waited on. The latent of the step that
      // stops is kept, as the release does: the flag ends generation after that frame, not before it.
      mx::array z_diff = eng->llm.prefill_shared_prompt(pin, cache);
      for (int step = 0; step < max_steps; ++step) {
        if (step == 0) {
          mx::eval(z_diff);
          t_prefill_done = fornace_voice::now_ms();
        }
        mx::array noise = mx::random::normal({1, 1, 64}, eng->dtype);
        mx::array sampled = mx::array(0.0f);
        mx::array next_embeds = mx::array(0.0f);

        if (use_compiled_flow) {
          auto pair = eng->flow.sample_and_aggregate_compiled(z_diff, lat_hist, noise, flow_steps,
                                                              cfg_scale, guidance ? &*guidance : nullptr);
          sampled = pair.first;
          next_embeds = pair.second;
        } else {
          sampled = eng->flow.sample_latent(z_diff, lat_hist, noise, flow_steps, cfg_scale, sigma,
                                            temperature, g.sway_sampling_coef, g.use_epss);
          next_embeds = eng->aggregator.aggregate(sampled);
        }
        sampled_list.push_back(sampled);
        if (keep_embeds) embeds_list.push_back(next_embeds);

        float stop_p = 0.0f;
        if (mx::default_device() == mx::Device::cpu) {
          eng->llm.stop_probs_direct(z_diff, &stop_p, 1);
        } else {
          mx::array stop_probs = mx::astype(mx::softmax(eng->llm.stop_logits(z_diff), std::vector<int>{0}), mx::float32);
          mx::eval(stop_probs);
          stop_p = stop_probs.data<float>()[1];
        }
        if (!std::isfinite(stop_p)) {
          throw std::runtime_error("fv_synthesize: stop probability is not finite at step " +
                                   std::to_string(step));
        }
        if (step >= g.min_decode_steps && stop_p > g.stop_threshold) {
          if (keep_embeds) {
            mx::eval({sampled, next_embeds});
          } else {
            mx::eval(sampled);
          }
          stopped_on_prob = true;
          break;
        }
        z_diff = eng->llm.forward_step(next_embeds, cache);
        mx::async_eval({next_embeds, z_diff});
        lat_hist = sampled;
      }

      if (!stopped_on_prob) {
        throw std::runtime_error("decode budget exhausted without stop token (" +
                                 std::to_string(sampled_list.size()) + "/" +
                                 std::to_string(max_steps) + " steps)");
      }
      double t_ar_done = fornace_voice::now_ms();

      mx::array full_latents = mx::concatenate(sampled_list, 1);
      mx::eval(full_latents);
      std::vector<float> piece = eng->vae.decode_full(full_latents);
      if (keep_embeds && !sampled_list.empty()) {
        const int voiced_keep =
            count_voiced_latent_steps(piece, sampled_list.size(), g.silence_threshold);
        const int keep = std::clamp(voiced_keep, 1, static_cast<int>(sampled_list.size()));
        carried_latent = mx::slice(full_latents, {0, 0, 0}, {1, keep, fornace_voice::kLatentDim});
        embeds_list.erase(embeds_list.begin() + keep, embeds_list.end());
        carried_hidden = mx::concatenate(embeds_list, 1);
        mx::eval({carried_latent, carried_hidden});
        prompt_lat_ptr = &carried_latent;
        prompt_hid_ptr = &carried_hidden;
        prompt_text = fragment;
      }
      if (req->trim_silence || !is_last_fragment) {
        piece = fornace_voice::VaeDecoder::trim_trailing_silence(
            piece, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
            g.silence_frame_seconds);
      }
      latent_steps += static_cast<int>(sampled_list.size());
      applied_steps = std::min(applied_steps, max_steps);
      prefill_ms += t_prefill_done - t_fragment;
      ar_flow_ms += t_ar_done - t_prefill_done;
      vae_decode_ms += fornace_voice::now_ms() - t_ar_done;
      return piece;
    };

    // The same loop over `group.size()` independent fragments at once. Every fragment keeps its own row: prompts are
    // left-padded so their last token always sits at column `t_max - 1`, keys below a row's own padding are masked to
    // -inf, and since RoPE only ever enters through relative key-query offsets a common left shift of a row leaves
    // every attention weight mathematically unchanged. It is not bitwise: the shifted offsets round the RoPE tables
    // differently and the softmax spans a wider column range, so a batched row tracks its serial result to bf16
    // accuracy rather than exactly. The noise draw is one [1, 1, 64] per step broadcast over the batch, which is
    // exactly the sequence the serial loop reseeds for each fragment, so a batched row sees the same draws it would
    // have seen alone.
    auto synthesize_batch = [&](const std::vector<std::string>& group) -> std::vector<std::vector<float>> {
      const int F = static_cast<int>(group.size());
      const int kHidden = fornace_voice::kLmHidden;
      const int kLat = fornace_voice::kLatentDim;
      const double t_group = fornace_voice::now_ms();
      std::vector<fornace_voice::PromptInput> pins;
      pins.reserve(group.size());
      int t_max = 0;
      for (const std::string& text : group) {
        pins.push_back(eng->llm.prepare_input_embed(prompt, text, instr, spk_proj_ptr, use_zero_spk,
                                                    prompt_lat_ptr, prompt_hid_ptr, prompt_text));
        t_max = std::max(t_max, static_cast<int>(pins.back().input_ids.size()));
      }

      int max_steps = requested_max_steps;
      const int budget = g.max_cache_len - t_max;
      if (budget < 1) {
        throw std::runtime_error("fv_synthesize: prompt consumes the declared max_cache_len=" +
                                 std::to_string(g.max_cache_len) + " plus one decode step");
      }
      if (max_steps > budget) max_steps = budget;

      std::vector<int> pad(static_cast<size_t>(F));
      mx::array embeds = mx::zeros({F, t_max, kHidden}, eng->dtype);
      mx::array hist = mx::zeros({F, 1, kLat}, eng->dtype);
      for (int f = 0; f < F; ++f) {
        pad[static_cast<size_t>(f)] = t_max - static_cast<int>(pins[static_cast<size_t>(f)].input_ids.size());
        embeds = mx::slice_update(embeds, pins[static_cast<size_t>(f)].inputs_embeds,
                                  {f, pad[static_cast<size_t>(f)], 0}, {f + 1, t_max, kHidden});
        hist = mx::slice_update(hist, pins[static_cast<size_t>(f)].initial_history, {f, 0, 0},
                                {f + 1, 1, kLat});
      }

      const float kZero = 0.0f;
      const float kMask = -std::numeric_limits<float>::infinity();
      mx::array rows = mx::reshape(mx::arange(0, t_max), {1, 1, t_max, 1});
      mx::array cols = mx::reshape(mx::arange(0, t_max), {1, 1, 1, t_max});
      mx::array pad_arr(pad.data(), mx::Shape{F, 1, 1, 1}, mx::int32);
      // Causal, and no key below a row's own padding. A padding row (rows < pad) would then have no key at all,
      // which is a fully masked softmax: undefined on the CPU path and only saved by Metal's guard. Such a row is
      // a zero embedding that never contributes to anything, so it attends to column 0 alone - a finite weight on
      // a zero key - while every real row still masks the padded keys of its own row.
      mx::array keep = mx::logical_and(mx::less_equal(cols, rows), mx::greater_equal(cols, pad_arr));
      keep = mx::logical_or(keep, mx::logical_and(mx::less(rows, pad_arr),
                                                  mx::equal(cols, mx::array(0, mx::int32))));
      mx::array prefill_mask = mx::where(keep, mx::array(kZero, eng->dtype), mx::array(kMask, eng->dtype));
      mx::array cols_full = mx::reshape(mx::arange(0, g.max_cache_len),
                                        {1, 1, 1, g.max_cache_len});
      mx::array decode_mask_full =
          mx::where(mx::greater_equal(cols_full, pad_arr), mx::array(kZero, eng->dtype),
                    mx::array(kMask, eng->dtype));

      fornace_voice::KVCache cache;
      cache.reset();
      mx::random::seed(req->seed);

      mx::array lat_hist = hist;
      std::vector<mx::array> sampled_list;
      sampled_list.reserve(max_steps);
      std::vector<int> steps_done(static_cast<size_t>(F), -1);
      int alive = F;

      mx::array z_diff = eng->llm.forward_step(embeds, cache, &prefill_mask);
      mx::eval(z_diff);
      const double t_prefill_done = fornace_voice::now_ms();

      bool stopped_on_prob = false;
      for (int step = 0; step < max_steps; ++step) {
        // Same order as the single-fragment loop, so a batched row keeps exactly the latents it would have kept
        // alone: a row stops after the step whose flag crosses the threshold, not before it. Only the stop head is
        // waited on; the flow solve and the next trunk row stay in flight under mx::async_eval.
        mx::array noise = mx::random::normal({1, 1, 64}, eng->dtype);
        noise = mx::broadcast_to(noise, {F, 1, kLat});
        auto pair = eng->flow.sample_and_aggregate_compiled(z_diff, lat_hist, noise, flow_steps,
                                                            cfg_scale);
        mx::array sampled = pair.first;
        mx::array next_embeds = pair.second;
        sampled_list.push_back(sampled);

        mx::array probs = eng->llm.stop_probs(z_diff);  // [F, 2]
        mx::eval(probs);
        const float* pr = probs.data<float>();
        for (int f = 0; f < F; ++f) {
          const float p = pr[2 * f + 1];
          if (!std::isfinite(p)) {
            // A non-finite probability never crosses the threshold, so without this the row would silently run to
            // the decode budget and be reported as a missing stop token.
            throw std::runtime_error("fv_synthesize: stop probability of fragment " +
                                     std::to_string(f) + " is not finite at step " +
                                     std::to_string(step));
          }
          if (steps_done[static_cast<size_t>(f)] >= 0) continue;
          if (step >= g.min_decode_steps && p > g.stop_threshold) {
            steps_done[static_cast<size_t>(f)] = step + 1;
            --alive;
          }
        }
        if (alive == 0) {
          stopped_on_prob = true;
          break;
        }

        const int live = cache.offset + 1;
        mx::array decode_mask = mx::slice(decode_mask_full, {0, 0, 0, 0}, {F, 1, 1, live});
        z_diff = eng->llm.forward_step(next_embeds, cache, &decode_mask);
        mx::async_eval({next_embeds, z_diff});
        lat_hist = sampled;
      }

      if (!stopped_on_prob) {
        throw std::runtime_error("decode budget exhausted without stop token (" +
                                 std::to_string(sampled_list.size()) + "/" +
                                 std::to_string(max_steps) + " steps)");
      }
      mx::array full_latents = mx::concatenate(sampled_list, 1);  // [F, S, 64]
      mx::eval(full_latents);
      const double t_ar_done = fornace_voice::now_ms();

      std::vector<std::vector<float>> pieces;
      pieces.reserve(group.size());
      for (int f = 0; f < F; ++f) {
        mx::array one = mx::slice(full_latents, {f, 0, 0},
                                  {f + 1, steps_done[static_cast<size_t>(f)], kLat});
        std::vector<float> piece = eng->vae.decode_full(one);
        pieces.push_back(std::move(piece));
        latent_steps += steps_done[static_cast<size_t>(f)];
      }
      applied_steps = std::min(applied_steps, max_steps);
      prefill_ms += t_prefill_done - t_group;
      ar_flow_ms += t_ar_done - t_prefill_done;
      vae_decode_ms += fornace_voice::now_ms() - t_ar_done;
      return pieces;
    };

    size_t streamed_samples = 0;
    if (cb != nullptr) {
      const int first_grain_ticks = emit_ticks > 0 ? emit_ticks : 2;
      int steady_grain_ticks = std::max(first_grain_ticks, (mx::default_device() == mx::Device::cpu) ? 36 : 4);
      if (const char* st_env = std::getenv("FORNACE_VOICE_STEADY_TICKS"); st_env && *st_env) {
        const int v = std::atoi(st_env);
        if (v >= first_grain_ticks) steady_grain_ticks = v;
      }
      const bool pipeline = first_grain_ticks == 2 && mx::default_device() == mx::Device::cpu;
      int emit_seq = 0;
      bool aborted = false;

      const bool use_lockstep =
          (mx::default_device() == mx::Device::cpu && !carry_voice && use_compiled_flow &&
           fragments.size() > 1 &&
           !(std::getenv("FORNACE_VOICE_LOCKSTEP") && std::atoi(std::getenv("FORNACE_VOICE_LOCKSTEP")) == 0));

      if (use_lockstep) {
        constexpr size_t kMaxLockstep = 4;
        // Max latents per decode_horizon_80ms call (M = 4*L + 2 <= kMaxRows=160)
        int max_vae_latents = 38;
        if (const char* mv_env = std::getenv("FORNACE_VOICE_VAE_MAX_LATENTS"); mv_env && *mv_env) {
          const int v = std::atoi(mv_env);
          if (v >= 4) max_vae_latents = v;
        }
        auto flush_pending_chunked = [&](std::vector<mx::array>& pend, fornace_voice::DecoderStreamState& vs,
                                         std::vector<float>& out_pcm, bool final_flush) {
          std::vector<float> tmp;
          while (!pend.empty()) {
            const bool last_chunk = (static_cast<int>(pend.size()) <= max_vae_latents);
            if (last_chunk) {
              eng->vae.decode_horizon_80ms(pend, vs, tmp, final_flush);
              out_pcm.insert(out_pcm.end(), tmp.begin(), tmp.end());
              pend.clear();
            } else {
              std::vector<mx::array> sub(pend.begin(), pend.begin() + max_vae_latents);
              pend.erase(pend.begin(), pend.begin() + max_vae_latents);
              eng->vae.decode_horizon_80ms(sub, vs, tmp, false);
              out_pcm.insert(out_pcm.end(), tmp.begin(), tmp.end());
            }
          }
        };

        for (size_t g_first = 0; g_first < fragments.size() && !aborted; g_first += kMaxLockstep) {
          const size_t F = std::min(kMaxLockstep, fragments.size() - g_first);
          const double t_group = fornace_voice::now_ms();

          std::vector<fornace_voice::PromptInput> pins;
          pins.reserve(F);
          std::vector<fornace_voice::KVCache> caches(F);
          std::vector<fornace_voice::KVCache*> cache_ptrs(F);
          std::vector<int> max_steps_v(F, requested_max_steps);
          int group_max_steps = 0;

          for (size_t bi = 0; bi < F; ++bi) {
            pins.push_back(eng->llm.prepare_input_embed(
                prompt, fragments[g_first + bi], instr, spk_proj_ptr, use_zero_spk, prompt_lat_ptr,
                prompt_hid_ptr, prompt_text));
            caches[bi].reset();
            cache_ptrs[bi] = &caches[bi];
            const int budget = g.max_cache_len - static_cast<int>(pins[bi].input_ids.size());
            if (budget < 1) {
              throw std::runtime_error("fv_synthesize_stream: prompt consumes max_cache_len=" +
                                       std::to_string(g.max_cache_len) + " plus one decode step");
            }
            if (max_steps_v[bi] > budget) max_steps_v[bi] = budget;
            group_max_steps = std::max(group_max_steps, max_steps_v[bi]);
          }

          mx::array z_batch = eng->llm.prefill_shared_prompt_batch(pins, cache_ptrs);
          mx::eval(z_batch);
          const double t_prefill_done = fornace_voice::now_ms();

          std::vector<mx::array> z_cur;
          std::vector<mx::array> h_cur;
          z_cur.reserve(F);
          h_cur.reserve(F);
          for (size_t bi = 0; bi < F; ++bi) {
            z_cur.push_back(mx::slice(z_batch, {static_cast<int>(bi), 0, 0},
                                      {static_cast<int>(bi + 1), 1, fornace_voice::kLmHidden}));
            h_cur.push_back(mx::astype(pins[bi].initial_history, eng->dtype));
          }

          std::vector<bool> done(F, false);
          std::vector<bool> stopped_on_prob(F, false);
          std::vector<int> frag_steps(F, 0);
          std::vector<std::vector<mx::array>> pending_latents(F);
          std::vector<fornace_voice::DecoderStreamState> vae_streams(F);
          std::vector<int> ticks_in_grain(F, 0);
          std::vector<int> frag_emits(F, 0);
          size_t front = 0;
          double group_vae_ms = 0.0;

          // Identical per-fragment RNG sequence as sequential execution!
          mx::random::seed(req->seed);

          for (int step = 0; step < group_max_steps && !aborted; ++step) {
            std::vector<size_t> act;
            act.reserve(F);
            for (size_t bi = 0; bi < F; ++bi) {
              if (!done[bi]) act.push_back(bi);
            }
            if (act.empty()) break;

            const int A = static_cast<int>(act.size());
            mx::array noise_one = mx::random::normal({1, 1, 64}, eng->dtype);
            mx::array z_in = (A == 1) ? z_cur[act[0]] : [&]() {
              std::vector<mx::array> zs;
              zs.reserve(A);
              for (size_t bi : act) zs.push_back(z_cur[bi]);
              return mx::concatenate(zs, 0);
            }();
            mx::array h_in = (A == 1) ? h_cur[act[0]] : [&]() {
              std::vector<mx::array> hs;
              hs.reserve(A);
              for (size_t bi : act) hs.push_back(h_cur[bi]);
              return mx::concatenate(hs, 0);
            }();
            mx::array n_in = (A == 1) ? noise_one : mx::broadcast_to(noise_one, {A, 1, 64});

            auto pair = eng->flow.sample_and_aggregate_compiled(
                z_in, h_in, n_in, flow_steps, cfg_scale, guidance ? &*guidance : nullptr);
            mx::array stop_p_arr = eng->llm.stop_probs(z_in);
            mx::eval({pair.first, pair.second, stop_p_arr});
            const float* sp_ptr = stop_p_arr.data<float>();

            std::vector<size_t> act_next;
            act_next.reserve(A);
            std::vector<mx::array> next_embs;
            next_embs.reserve(A);
            std::vector<fornace_voice::KVCache*> next_caches;
            next_caches.reserve(A);

            for (int ai = 0; ai < A; ++ai) {
              const size_t bi = act[ai];
              mx::array sampled_i = (A == 1) ? pair.first
                                             : mx::slice(pair.first, {ai, 0, 0},
                                                         {ai + 1, 1, fornace_voice::kLatentDim});
              mx::array next_e_i = (A == 1) ? pair.second
                                            : mx::slice(pair.second, {ai, 0, 0},
                                                        {ai + 1, 1, fornace_voice::kLmHidden});
              const float stop_p = sp_ptr[ai * 2 + 1];
              if (!std::isfinite(stop_p)) {
                throw std::runtime_error("fv_synthesize_stream: non-finite stop prob at step " +
                                         std::to_string(step));
              }
              frag_steps[bi] = step + 1;
              pending_latents[bi].push_back(sampled_i);
              if (step > 0) ++ticks_in_grain[bi];

              const bool should_stop = (step >= g.min_decode_steps && stop_p > g.stop_threshold);
              if (should_stop || step + 1 >= max_steps_v[bi]) {
                done[bi] = true;
                stopped_on_prob[bi] = should_stop;
              } else {
                h_cur[bi] = sampled_i;
                act_next.push_back(bi);
                next_embs.push_back(next_e_i);
                next_caches.push_back(&caches[bi]);
              }
            }

            // Stream front fragment immediately in exact original callback order!
            while (front < F && !aborted) {
              const bool is_last_frag = (g_first + front + 1 == fragments.size());
              if (!done[front]) {
                const int target_ticks =
                    (g_first + front == 0 && frag_emits[front] == 0) ? first_grain_ticks
                                                                     : steady_grain_ticks;
                if (ticks_in_grain[front] >= target_ticks) {
                  std::vector<float> grain_pcm;
                  const double t_v0 = fornace_voice::now_ms();
                  flush_pending_chunked(pending_latents[front], vae_streams[front], grain_pcm, false);
                  group_vae_ms += fornace_voice::now_ms() - t_v0;
                  const int cont =
                      cb(grain_pcm.data(), grain_pcm.size(), g.sample_rate, emit_seq++, 0, user);
                  streamed_samples += grain_pcm.size();
                  ticks_in_grain[front] = 0;
                  ++frag_emits[front];
                  if (!cont) aborted = true;
                }
                break;
              }
              // front is done: flush all remaining buffered latents and advance!
              if (!stopped_on_prob[front]) {
                throw std::runtime_error("decode budget exhausted without stop token (" +
                                         std::to_string(frag_steps[front]) + "/" +
                                         std::to_string(max_steps_v[front]) + " steps)");
              }
              std::vector<float> tail_pcm;
              const double t_v0 = fornace_voice::now_ms();
              flush_pending_chunked(pending_latents[front], vae_streams[front], tail_pcm, true);
              group_vae_ms += fornace_voice::now_ms() - t_v0;
              if (!tail_pcm.empty() && (req->trim_silence || !is_last_frag)) {
                tail_pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
                    tail_pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
                    g.silence_frame_seconds);
              }
              if (!tail_pcm.empty() || is_last_frag) {
                const int cont = cb(tail_pcm.data(), tail_pcm.size(), g.sample_rate, emit_seq++,
                                    is_last_frag ? 1 : 0, user);
                streamed_samples += tail_pcm.size();
                if (!cont) aborted = true;
              }
              ++front;
            }

            if (aborted || act_next.empty()) break;

            // Advance Lm for all still-active clauses in ONE weight pass!
            const int A2 = static_cast<int>(act_next.size());
            if (A2 == 1) {
              z_cur[act_next[0]] = eng->llm.forward_step(next_embs[0], *next_caches[0]);
              mx::async_eval({z_cur[act_next[0]]});
            } else {
              mx::array emb_cat = mx::concatenate(next_embs, 0);
              mx::array z_next = eng->llm.forward_step_batch(emb_cat, next_caches);
              mx::async_eval({z_next});
              for (int ai = 0; ai < A2; ++ai) {
                z_cur[act_next[ai]] = mx::slice(z_next, {ai, 0, 0},
                                                {ai + 1, 1, fornace_voice::kLmHidden});
              }
            }
          }

          const double t_group_end = fornace_voice::now_ms();
          for (size_t bi = 0; bi < F; ++bi) {
            latent_steps += frag_steps[bi];
            applied_steps = std::min(applied_steps, max_steps_v[bi]);
          }
          prefill_ms += t_prefill_done - t_group;
          ar_flow_ms += std::max(0.0, (t_group_end - t_prefill_done) - group_vae_ms);
          vae_decode_ms += group_vae_ms;
        }

        double t_end = fornace_voice::now_ms();
        target_out->num_samples = streamed_samples;
        target_out->sample_rate = g.sample_rate;
        target_out->latent_steps = latent_steps;
        target_out->text_fragments = static_cast<int>(fragments.size());
        target_out->pcm = nullptr;
        target_out->prefill_ms = prefill_ms;
        target_out->ar_flow_ms = ar_flow_ms;
        target_out->vae_decode_ms = vae_decode_ms;
        target_out->total_ms = t_end - t_start;
        target_out->duration_s = static_cast<double>(streamed_samples) / g.sample_rate;
        target_out->rtf = target_out->duration_s > 0.0
                              ? (target_out->total_ms / 1000.0) / target_out->duration_s
                              : 0.0;
        fill_generation(&target_out->generation, g, cfg_scale, flow_steps, sigma, temperature,
                        requested_max_steps, applied_steps);
        return 1;
      }


      for (size_t index = 0; index < fragments.size() && !aborted; ++index) {
        const std::string& fragment = fragments[index];
        const bool is_last_fragment = (index + 1 == fragments.size());
        const double t_fragment = fornace_voice::now_ms();
        fornace_voice::PromptInput pin = eng->llm.prepare_input_embed(
            prompt, fragment, instr, spk_proj_ptr, use_zero_spk, prompt_lat_ptr, prompt_hid_ptr, prompt_text);

        fornace_voice::KVCache cache;
        cache.reset();
        mx::random::seed(req->seed);

        int max_steps = requested_max_steps;
        const int budget = g.max_cache_len - static_cast<int>(pin.input_ids.size());
        if (budget < 1) {
          throw std::runtime_error("fv_synthesize_stream: prompt consumes max_cache_len=" +
                                   std::to_string(g.max_cache_len) + " plus one decode step");
        }
        if (max_steps > budget) max_steps = budget;

        mx::array lat_hist = mx::astype(pin.initial_history, eng->dtype);
        const bool keep_embeds = (carry_voice && index == 0) && !is_last_fragment;
        std::vector<mx::array> sampled_list, embeds_list;
        if (keep_embeds) {
          sampled_list.reserve(max_steps);
          embeds_list.reserve(max_steps);
        }

        // Fresh AudioVAE stream per independent AR fragment so sliding-window KV and
        // overlap-add state never smear across discontinuous fragment boundaries.
        fornace_voice::DecoderStreamState vae_stream;
        const bool horizon_cpu = (mx::default_device() == mx::Device::cpu);
#ifdef FORNACE_VOICE_CPU_ONLY
        const bool async_vae = horizon_cpu && eng->vae.can_decode_pure_cpu() &&
                               !(std::getenv("FORNACE_VOICE_ASYNC_VAE") && std::atoi(std::getenv("FORNACE_VOICE_ASYNC_VAE")) == 0);
        int async_vae_chunk = 10;
        if (const char* e = std::getenv("FORNACE_VOICE_ASYNC_VAE_CHUNK"); e && *e) {
          int v = std::atoi(e);
          if (v >= 4 && v <= 36) async_vae_chunk = v;
        }
        std::vector<fornace_voice::DecoderStreamState> single_vae_streams(async_vae ? 1 : 0);
        std::unique_ptr<AsyncVaeLane> single_async_vae;
        if (async_vae) {
          single_async_vae = std::make_unique<AsyncVaeLane>(&eng->vae, &single_vae_streams);
        }
        std::vector<float> pending_lats_f32;
        int pending_lats_cnt = 0;
        int opening_emits_done = 0;
        const int opening_sync_target = (first_grain_ticks == 1) ? 2 : 1;
#endif
        std::vector<mx::array> pending_latents;
        if (horizon_cpu) {
          pending_latents.reserve(static_cast<size_t>(steady_grain_ticks) + 2);
        }

        std::vector<float> tick_pcm;
        std::vector<float> grain_pcm;
        grain_pcm.reserve(static_cast<size_t>(steady_grain_ticks) * 3528);
        int ticks_in_grain = 0;
        int frag_emits = 0;
        size_t frag_samples = 0;
        int frag_steps = 0;

        double t_prefill_done = 0.0;
        double frag_vae_ms = 0.0;
        bool stopped_on_prob = false;

        // Splitting the prefill changes the vendor matrix shape on warm cache hits.
        mx::array z_diff = eng->llm.prefill_shared_prompt(pin, cache);
        for (int step = 0; step < max_steps; ++step) {
          if (step == 0) {
            mx::eval(z_diff);
            t_prefill_done = fornace_voice::now_ms();
          }
          mx::array noise = mx::random::normal({1, 1, 64}, eng->dtype);
          mx::array sampled = mx::array(0.0f);
          mx::array next_embeds = mx::array(0.0f);

          if (use_compiled_flow) {
            auto pair = eng->flow.sample_and_aggregate_compiled(z_diff, lat_hist, noise, flow_steps,
                                                                cfg_scale, guidance ? &*guidance : nullptr);
            sampled = pair.first;
            next_embeds = pair.second;
          } else {
            sampled = eng->flow.sample_latent(z_diff, lat_hist, noise, flow_steps, cfg_scale, sigma,
                                              temperature, g.sway_sampling_coef, g.use_epss);
            next_embeds = eng->aggregator.aggregate(sampled);
          }
          if (keep_embeds) {
            sampled_list.push_back(sampled);
            embeds_list.push_back(next_embeds);
          }
          frag_steps = step + 1;

          float stop_p = 0.0f;
          if (mx::default_device() == mx::Device::cpu) {
            eng->llm.stop_probs_direct(z_diff, &stop_p, 1);
          } else {
            mx::array stop_probs = mx::astype(mx::softmax(eng->llm.stop_logits(z_diff), std::vector<int>{0}), mx::float32);
            mx::eval(stop_probs);
            stop_p = stop_probs.data<float>()[1];
          }
          if (!std::isfinite(stop_p)) {
            throw std::runtime_error("fv_synthesize_stream: non-finite stop prob at step " + std::to_string(step));
          }
          const bool should_stop = (step >= g.min_decode_steps && stop_p > g.stop_threshold);

          if (horizon_cpu) {
#ifdef FORNACE_VOICE_CPU_ONLY
            if (single_async_vae) {
              mx::eval({sampled});
              AsyncVaeLane::append_latent_row_f32(sampled, 0, pending_lats_f32);
              ++pending_lats_cnt;
              if (step > 0) ++ticks_in_grain;

              AsyncVaeLane::Result res;
              while (!should_stop && single_async_vae->try_pop(0, res)) {
                if (!res.pcm.empty()) {
                  const int cont = cb(res.pcm.data(), res.pcm.size(), g.sample_rate, emit_seq++, 0, user);
                  streamed_samples += res.pcm.size();
                  frag_samples += res.pcm.size();
                  ++frag_emits;
                  if (!cont) {
                    aborted = true;
                    break;
                  }
                }
              }
              if (aborted) break;

              if (!should_stop) {
                if (opening_emits_done < opening_sync_target && ticks_in_grain >= first_grain_ticks) {
                  // Immediate 12-core SME2 AudioVAE decode for opening 80ms (+80ms onset pair) grains!
                  // Delivers sustained -50 dBFS speech onset in ~20-35ms before switching to async chunks.
                  const double t_v0 = fornace_voice::now_ms();
                  grain_pcm.clear();
                  eng->vae.decode_latents_pure_cpu(pending_lats_f32.data(), pending_lats_cnt,
                                                   single_vae_streams[0], grain_pcm,
                                                   /*flush=*/false, /*full_width=*/true);
                  frag_vae_ms += fornace_voice::now_ms() - t_v0;
                  pending_lats_f32.clear();
                  pending_lats_cnt = 0;
                  ticks_in_grain = 0;
                  ++opening_emits_done;
                  if (!grain_pcm.empty()) {
                    const int cont = cb(grain_pcm.data(), grain_pcm.size(), g.sample_rate, emit_seq++, 0, user);
                    streamed_samples += grain_pcm.size();
                    frag_samples += grain_pcm.size();
                    grain_pcm.clear();
                    ++frag_emits;
                    if (!cont) {
                      aborted = true;
                      break;
                    }
                  }
                } else if (opening_emits_done >= opening_sync_target && pending_lats_cnt >= async_vae_chunk) {
                  single_async_vae->enqueue(0, std::move(pending_lats_f32), pending_lats_cnt, false);
                  pending_lats_f32.clear();
                  pending_lats_cnt = 0;
                  ticks_in_grain = 0;
                }
                z_diff = eng->llm.forward_step(next_embeds, cache);
                mx::async_eval({next_embeds, z_diff});
                lat_hist = sampled;
              } else {
                if (keep_embeds) mx::eval({next_embeds});
                stopped_on_prob = true;
                break;
              }
              continue;
            }
#endif
            // Buffer latents across the callback horizon and run AudioVAE once per
            // callback (plus once at final flush), reusing all 24 layers' weights across
            // ticks without changing callback/cancel order, causal KV, or overlap-add.
            pending_latents.push_back(sampled);
            if (step > 0) ++ticks_in_grain;
            const bool onset_pair = (first_grain_ticks == 1 && frag_emits == 1);
            const int target_ticks = (frag_emits == 0 || onset_pair) ? first_grain_ticks : steady_grain_ticks;
            if (!should_stop && ticks_in_grain >= target_ticks) {
              // Materialise compiled flow+aggregator output once before AudioVAE so the
              // callback fires without waiting on the next AR step and cancellation skips it.
              mx::eval({sampled, next_embeds});
              const double t_v0 = fornace_voice::now_ms();
              eng->vae.decode_horizon_80ms(pending_latents, vae_stream, grain_pcm, false);
              frag_vae_ms += fornace_voice::now_ms() - t_v0;
              pending_latents.clear();
              const int cont =
                  cb(grain_pcm.data(), grain_pcm.size(), g.sample_rate, emit_seq++, 0, user);
              streamed_samples += grain_pcm.size();
              frag_samples += grain_pcm.size();
              grain_pcm.clear();
              ticks_in_grain = 0;
              ++frag_emits;
              if (!cont) {
                aborted = true;
                break;
              }
              z_diff = eng->llm.forward_step(next_embeds, cache);
              mx::async_eval({next_embeds, z_diff});
              lat_hist = sampled;
            } else if (!should_stop) {
              z_diff = eng->llm.forward_step(next_embeds, cache);
              mx::async_eval({sampled, next_embeds, z_diff});
              lat_hist = sampled;
            } else {
              // Final stop step: fuse remaining buffered latents with the right-edge
              // clamp flush in one AudioVAE pass right after the loop.
              if (keep_embeds) {
                mx::eval({sampled, next_embeds});
              } else {
                mx::eval(sampled);
              }
              stopped_on_prob = true;
              break;
            }
            continue;
          }

          if (!should_stop) {
            if (pipeline) mx::async_eval({sampled});
            z_diff = eng->llm.forward_step(next_embeds, cache);
            mx::async_eval({next_embeds, z_diff});
            lat_hist = sampled;
          }

          // Decode this 80 ms latent immediately via causal streaming AudioVAE (bit-exact with decode_full).
          const double t_v0 = fornace_voice::now_ms();
          if (pipeline) {
            // The AR stream only consumes latent embeddings, never decoded PCM.
            // Fence and deposit the original VAE blocks at their callback horizon.
            static thread_local auto decoder_stream = mx::new_stream(mx::Device::cpu);
            mx::StreamContext context(decoder_stream);
            const bool drain = should_stop || (step >= 2 && (step - 2) % steady_grain_ticks == 0);
            eng->vae.decode_tick_80ms(sampled, vae_stream, tick_pcm, true, drain);
          } else {
            eng->vae.decode_tick_80ms(sampled, vae_stream, tick_pcm);
          }
          frag_vae_ms += fornace_voice::now_ms() - t_v0;
          if (!tick_pcm.empty()) {
            grain_pcm.insert(grain_pcm.end(), tick_pcm.begin(), tick_pcm.end());
            ticks_in_grain += static_cast<int>(tick_pcm.size()) / fornace_voice::kTickSamples;
            const int target_ticks = (frag_emits == 0) ? first_grain_ticks : steady_grain_ticks;
            if (!should_stop && ticks_in_grain >= target_ticks) {
              const int cont = cb(grain_pcm.data(), grain_pcm.size(), g.sample_rate, emit_seq++, 0, user);
              streamed_samples += grain_pcm.size();
              frag_samples += grain_pcm.size();
              grain_pcm.clear();
              ticks_in_grain = 0;
              ++frag_emits;
              if (!cont) {
                aborted = true;
                break;
              }
            }
          }

          if (should_stop) {
            stopped_on_prob = true;
            break;
          }
        }

        if (!aborted) {
          if (!stopped_on_prob) {
            throw std::runtime_error("decode budget exhausted without stop token (" +
                                     std::to_string(frag_steps) + "/" +
                                     std::to_string(max_steps) + " steps)");
          }
          const double t_f0 = fornace_voice::now_ms();
#ifdef FORNACE_VOICE_CPU_ONLY
          if (single_async_vae) {
            single_async_vae->set_full_width(true);
            single_async_vae->enqueue(0, std::move(pending_lats_f32), pending_lats_cnt, true);
            pending_lats_f32.clear();
            pending_lats_cnt = 0;
            AsyncVaeLane::Result res;
            while (single_async_vae->wait_pop(0, res)) {
              if (!res.pcm.empty()) {
                if (!res.flush) {
                  const int cont = cb(res.pcm.data(), res.pcm.size(), g.sample_rate, emit_seq++, 0, user);
                  streamed_samples += res.pcm.size();
                  frag_samples += res.pcm.size();
                  ++frag_emits;
                  if (!cont) { aborted = true; break; }
                } else {
                  grain_pcm.insert(grain_pcm.end(), res.pcm.begin(), res.pcm.end());
                }
              }
              if (res.flush) break;
            }
            single_async_vae->shutdown(aborted);
            single_async_vae.reset();
            frag_vae_ms += fornace_voice::now_ms() - t_f0;
          } else
#endif
          if (horizon_cpu) {
            eng->vae.decode_horizon_80ms(pending_latents, vae_stream, tick_pcm, true);
            pending_latents.clear();
            frag_vae_ms += fornace_voice::now_ms() - t_f0;
          } else {
            eng->vae.decode_flush_80ms(vae_stream, tick_pcm);
            frag_vae_ms += fornace_voice::now_ms() - t_f0;
          }
          if (!tick_pcm.empty()) {
            grain_pcm.insert(grain_pcm.end(), tick_pcm.begin(), tick_pcm.end());
          }
          if (!grain_pcm.empty() && (req->trim_silence || !is_last_fragment)) {
            grain_pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
                grain_pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
                g.silence_frame_seconds);
          }
          if (!aborted && (!grain_pcm.empty() || is_last_fragment)) {
            const int cont = cb(grain_pcm.data(), grain_pcm.size(), g.sample_rate,
                                emit_seq++, is_last_fragment ? 1 : 0, user);
            streamed_samples += grain_pcm.size();
            frag_samples += grain_pcm.size();
            if (!cont) aborted = true;
          }
          if (!aborted && keep_embeds && !sampled_list.empty()) {
            const int keep = (sampled_list.size() > 2)
                                 ? static_cast<int>(sampled_list.size()) - 1
                                 : static_cast<int>(sampled_list.size());
            mx::array full_latents = mx::concatenate(sampled_list, 1);
            carried_latent = mx::slice(full_latents, {0, 0, 0}, {1, keep, fornace_voice::kLatentDim});
            embeds_list.erase(embeds_list.begin() + keep, embeds_list.end());
            carried_hidden = mx::concatenate(embeds_list, 1);
            mx::eval({carried_latent, carried_hidden});
            prompt_lat_ptr = &carried_latent;
            prompt_hid_ptr = &carried_hidden;
            prompt_text = fragment;
          }
        }
#ifdef FORNACE_VOICE_CPU_ONLY
        if (single_async_vae) {
          single_async_vae->shutdown(true);
          single_async_vae.reset();
        }
#endif

        const double t_frag_end = fornace_voice::now_ms();
        log_piece(frag_samples);
        latent_steps += frag_steps;
        applied_steps = std::min(applied_steps, max_steps);
        if (t_prefill_done > 0.0) {
          prefill_ms += t_prefill_done - t_fragment;
          ar_flow_ms += std::max(0.0, (t_frag_end - t_prefill_done) - frag_vae_ms);
        }
        vae_decode_ms += frag_vae_ms;
      }

      double t_end = fornace_voice::now_ms();
      target_out->num_samples = streamed_samples;
      target_out->sample_rate = g.sample_rate;
      target_out->latent_steps = latent_steps;
      target_out->text_fragments = static_cast<int>(fragments.size());
      target_out->pcm = nullptr;
      target_out->prefill_ms = prefill_ms;
      target_out->ar_flow_ms = ar_flow_ms;
      target_out->vae_decode_ms = vae_decode_ms;
      target_out->total_ms = t_end - t_start;
      target_out->duration_s = static_cast<double>(streamed_samples) / g.sample_rate;
      target_out->rtf = target_out->duration_s > 0.0 ? (target_out->total_ms / 1000.0) / target_out->duration_s : 0.0;
      fill_generation(&target_out->generation, g, cfg_scale, flow_steps, sigma, temperature,
                      requested_max_steps, applied_steps);
      return 1;
    }

    // Non-streaming synthesis: each fragment decodes independently with full-context AudioVAE
    // (batched when fragments are independent) and joins cleanly via 5 ms raised-cosine crossfade.
    const size_t chunk = (!carry_voice && use_compiled_flow && fragments.size() > 1)
                             ? static_cast<size_t>(kMaxFragmentBatch)
                             : 1;
    for (size_t first = 0; first < fragments.size(); first += chunk) {
      const size_t count = std::min(chunk, fragments.size() - first);
      if (count == 1) {
        std::vector<float> piece = synthesize_one(fragments[first], first);
        log_piece(piece.size());
        append_fragment_crossfade(pcm, piece, g.sample_rate);
        continue;
      }
      std::vector<std::string> group(fragments.begin() + static_cast<long>(first),
                                     fragments.begin() + static_cast<long>(first + count));
      std::vector<std::vector<float>> pieces = synthesize_batch(group);
      for (size_t g_i = 0; g_i < pieces.size(); ++g_i) {
        std::vector<float>& piece = pieces[g_i];
        if (req->trim_silence || first + g_i + 1 < fragments.size()) {
          piece = fornace_voice::VaeDecoder::trim_trailing_silence(
              piece, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
              g.silence_frame_seconds);
        }
        log_piece(piece.size());
        append_fragment_crossfade(pcm, piece, g.sample_rate);
      }
    }
    double t_end = fornace_voice::now_ms();

    target_out->num_samples = pcm.size();
    target_out->sample_rate = g.sample_rate;
    target_out->latent_steps = latent_steps;
    target_out->text_fragments = static_cast<int>(fragments.size());
    target_out->pcm = static_cast<float*>(std::malloc(pcm.size() * sizeof(float)));
    std::memcpy(target_out->pcm, pcm.data(), pcm.size() * sizeof(float));
    target_out->prefill_ms = prefill_ms;
    target_out->ar_flow_ms = ar_flow_ms;
    target_out->vae_decode_ms = vae_decode_ms;
    target_out->total_ms = t_end - t_start;
    target_out->duration_s = static_cast<double>(pcm.size()) / g.sample_rate;
    target_out->rtf = target_out->duration_s > 0.0 ? (target_out->total_ms / 1000.0) / target_out->duration_s : 0.0;
    // requested_max_steps is the declared ceiling; applied_steps is what the longest prompt
    // leaves room for under the declared cache length.
    fill_generation(&target_out->generation, g, cfg_scale, flow_steps, sigma, temperature,
                    requested_max_steps, applied_steps);
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}


int fv_synthesize_clauses_lockstep_stream(
    fv_engine_t* eng,
    const std::vector<fv_request_t>& clause_reqs,
    const std::vector<int>& pause_after_ms,
    int emit_ticks,
    fv_pcm_chunk_cb_t cb,
    void* user,
    fv_result_t* out_summary,
    char* err_buf,
    size_t err_cap) {
  if (!eng || !cb || clause_reqs.size() < 2) return -1;
  if (mx::default_device() != mx::Device::cpu || eng->dtype != mx::bfloat16) return -1;
  if (!eng->flow.has_meanflow()) return -1;
  if (const char* ls = std::getenv("FORNACE_VOICE_LOCKSTEP"); ls && *ls && std::atoi(ls) == 0) return -1;

  try {
    const double t_start = fornace_voice::now_ms();
    const GenerationSettings& g = eng->gen;
    auto resolve_int = [](int value, int declared) {
      return value == FV_GENERATION_INHERIT_INT ? declared : value;
    };
    auto resolve_float = [](float value, float declared) {
      return value == FV_GENERATION_INHERIT_FLOAT ? declared : value;
    };
    const size_t N = clause_reqs.size();

    // Validate uniform streaming-compatible parameters and prepare all PromptInputs.
    const int default_flow_steps =
        (eng->flow.has_meanflow() && g.flow_steps < 2) ? 2 : g.flow_steps;
    const float cfg_scale0 = resolve_float(clause_reqs[0].cfg_scale, g.cfg_scale);
    const int flow_steps0 = resolve_int(clause_reqs[0].flow_steps, default_flow_steps);
    const float sigma0 = resolve_float(clause_reqs[0].sigma, g.sigma);
    const float temperature0 = resolve_float(clause_reqs[0].temperature, g.temperature);
    const int requested_max_steps0 = resolve_int(clause_reqs[0].max_decode_steps, g.max_decode_steps);
    if ((flow_steps0 != 1 && flow_steps0 != 2) || temperature0 > 0.0f) return -1;

    struct ClausePlan {
      fornace_voice::PromptInput pin;
      int max_steps = 0;
      int pause_ms = 0;
      uint64_t seed = 0;
      bool trim_silence = false;
    };
    std::vector<ClausePlan> plans;
    plans.reserve(N);

    for (size_t i = 0; i < N; ++i) {
      const fv_request_t* req = &clause_reqs[i];
      if (!req->text || !req->text[0]) return -1;
      if (resolve_float(req->cfg_scale, g.cfg_scale) != cfg_scale0) return -1;
      if (resolve_int(req->flow_steps, default_flow_steps) != flow_steps0) return -1;
      if (resolve_float(req->temperature, g.temperature) > 0.0f) return -1;

      const auto frags = fornace_voice::split_text(req->text, kMaxTextUnits);
      if (frags.size() != 1) return -1;

      PreparedConditioning pc = prepare_conditioning(eng, req);

      ClausePlan pl;
      pl.pin = eng->llm.prepare_input_embed(pc.prompt, frags[0], pc.instr, pc.spk_proj_ptr,
                                            pc.use_zero_spk, pc.prompt_lat_ptr, pc.prompt_hid_ptr,
                                            pc.prompt_text);
      const int budget = g.max_cache_len - static_cast<int>(pl.pin.input_ids.size());
      if (budget < 1) return -1;
      int ms = resolve_int(req->max_decode_steps, g.max_decode_steps);
      if (ms > budget) ms = budget;
      pl.max_steps = ms;
      pl.pause_ms = (i < pause_after_ms.size()) ? pause_after_ms[i] : 0;
      pl.seed = req->seed;
      pl.trim_silence = (req->trim_silence != 0);
      plans.push_back(std::move(pl));
    }

    mx::array guidance = eng->flow.meanflow_guidance(cfg_scale0);
    mx::eval(guidance);

    const int first_grain_ticks = emit_ticks > 0 ? emit_ticks : 2;
    int steady_grain_ticks = std::max(first_grain_ticks, 36);
    if (const char* st_env = std::getenv("FORNACE_VOICE_STEADY_TICKS"); st_env && *st_env) {
      const int v = std::atoi(st_env);
      if (v >= first_grain_ticks) steady_grain_ticks = v;
    }
    int max_vae_latents = 38;
    if (const char* mv_env = std::getenv("FORNACE_VOICE_VAE_MAX_LATENTS"); mv_env && *mv_env) {
      const int v = std::atoi(mv_env);
      if (v >= 4) max_vae_latents = v;
    }

    auto flush_pending_chunked = [&](std::vector<mx::array>& pend, fornace_voice::DecoderStreamState& vs,
                                     std::vector<float>& out_pcm, bool final_flush) {
      std::vector<float> tmp;
      while (!pend.empty()) {
        const bool last_chunk = (static_cast<int>(pend.size()) <= max_vae_latents);
        if (last_chunk) {
          eng->vae.decode_horizon_80ms(pend, vs, tmp, final_flush);
          out_pcm.insert(out_pcm.end(), tmp.begin(), tmp.end());
          pend.clear();
        } else {
          std::vector<mx::array> sub(pend.begin(), pend.begin() + max_vae_latents);
          pend.erase(pend.begin(), pend.begin() + max_vae_latents);
          eng->vae.decode_horizon_80ms(sub, vs, tmp, false);
          out_pcm.insert(out_pcm.end(), tmp.begin(), tmp.end());
        }
      }
    };

    // Exact GrainBridge post-processing (limiter + 4ms fade-in/out + pause pad).
    auto emit_clause_grain = [&](std::vector<float>& buf, int clause_idx, int& grain_idx,
                                 bool inner_final, bool is_last_clause, int pause_ms,
                                 size_t& delivered, bool& aborted) {
      for (float& x : buf) {
        if (x > 0.94f) x = 0.94f + 0.05f * std::tanh((x - 0.94f) / 0.05f);
        else if (x < -0.94f) x = -0.94f + 0.05f * std::tanh((x + 0.94f) / 0.05f);
      }
      if (grain_idx == 0 && !buf.empty()) {
        const size_t fade = std::min<size_t>(static_cast<size_t>(g.sample_rate / 250), buf.size());
        for (size_t i = 0; i < fade; ++i) {
          const float t = static_cast<float>(i) / static_cast<float>(std::max<size_t>(1, fade));
          buf[i] *= 0.5f * (1.0f - std::cos(3.14159265f * t));
        }
      }
      if (inner_final && !buf.empty()) {
        const size_t fade = std::min<size_t>(static_cast<size_t>(g.sample_rate / 250), buf.size());
        for (size_t i = 0; i < fade; ++i) {
          const float t = static_cast<float>(i + 1) / static_cast<float>(std::max<size_t>(1, fade));
          buf[buf.size() - fade + i] *= 0.5f * (1.0f + std::cos(3.14159265f * t));
        }
        if (pause_ms > 0) {
          const size_t pad = static_cast<size_t>((static_cast<int64_t>(g.sample_rate) * pause_ms) / 1000);
          buf.resize(buf.size() + pad, 0.0f);
        }
      }
      const int outer_final = (inner_final && is_last_clause) ? 1 : 0;
      grain_idx++;
      delivered += buf.size();
      const int cont = cb(buf.data(), buf.size(), g.sample_rate, clause_idx, outer_final, user);
      if (!cont) aborted = true;
    };

    constexpr size_t kMaxLockstep = 4;
    size_t streamed_samples = 0;
    int latent_steps = 0;
    int applied_steps = requested_max_steps0;
    double prefill_ms = 0.0, ar_flow_ms = 0.0, vae_decode_ms = 0.0;
    bool aborted = false;

    for (size_t g_first = 0; g_first < N && !aborted; g_first += kMaxLockstep) {
      const size_t F = std::min(kMaxLockstep, N - g_first);
      const double t_group = fornace_voice::now_ms();

      std::vector<fornace_voice::PromptInput> group_pins;
      group_pins.reserve(F);
      std::vector<fornace_voice::KVCache> caches(F);
      std::vector<fornace_voice::KVCache*> cache_ptrs(F);
      int group_max_steps = 0;
      for (size_t bi = 0; bi < F; ++bi) {
        group_pins.push_back(plans[g_first + bi].pin);
        caches[bi].reset();
        cache_ptrs[bi] = &caches[bi];
        group_max_steps = std::max(group_max_steps, plans[g_first + bi].max_steps);
      }

      // Batched SME2 bfmopa prefill (ONE pass over 24 layers for all F clauses!)
      mx::array z_batch = eng->llm.prefill_shared_prompt_batch(group_pins, cache_ptrs);
      mx::eval(z_batch);
      const double t_prefill_done = fornace_voice::now_ms();

      // Pre-draw exact per-clause noise sequences with original per-clause seeds!
      // Guarantees bit-identical noise per clause vs sequential execution.
      std::vector<std::vector<mx::array>> noise_bank(F);
      const int predraw_n = std::min(group_max_steps, 64);
      for (size_t bi = 0; bi < F; ++bi) {
        mx::random::seed(plans[g_first + bi].seed);
        noise_bank[bi].reserve(predraw_n);
        for (int s = 0; s < predraw_n; ++s) {
          noise_bank[bi].push_back(mx::random::normal({1, 1, 64}, eng->dtype));
        }
      }

      std::vector<mx::array> z_cur, h_cur;
      z_cur.reserve(F);
      h_cur.reserve(F);
      for (size_t bi = 0; bi < F; ++bi) {
        z_cur.push_back(mx::slice(z_batch, {static_cast<int>(bi), 0, 0},
                                  {static_cast<int>(bi + 1), 1, fornace_voice::kLmHidden}));
        h_cur.push_back(mx::astype(group_pins[bi].initial_history, eng->dtype));
      }

      std::vector<bool> done(F, false);
      std::vector<bool> stopped_on_prob(F, false);
      std::vector<int> frag_steps(F, 0);
      std::vector<std::vector<mx::array>> pending_latents(F);
      std::vector<fornace_voice::DecoderStreamState> vae_streams(F);
      std::vector<int> ticks_in_grain(F, 0);
      std::vector<int> grain_emits(F, 0);
      size_t front = 0;
      double group_vae_ms = 0.0;

#ifdef FORNACE_VOICE_CPU_ONLY
      const bool async_vae = eng->vae.can_decode_pure_cpu() &&
                             !(std::getenv("FORNACE_VOICE_ASYNC_VAE") && std::atoi(std::getenv("FORNACE_VOICE_ASYNC_VAE")) == 0);
      int async_vae_chunk = 10;
      if (const char* e = std::getenv("FORNACE_VOICE_ASYNC_VAE_CHUNK"); e && *e) {
        int v = std::atoi(e);
        if (v >= 4 && v <= 36) async_vae_chunk = v;
      }
      std::unique_ptr<AsyncVaeLane> group_async_vae;
      if (async_vae) group_async_vae = std::make_unique<AsyncVaeLane>(&eng->vae, &vae_streams);
      std::vector<std::vector<float>> pending_lats_f32(F);
      std::vector<int> pending_lats_cnt(F, 0);
      std::vector<bool> first_grain_dispatched(F, false);
#endif

      for (int step = 0; step < group_max_steps && !aborted; ++step) {
        std::vector<size_t> act;
        act.reserve(F);
        for (size_t bi = 0; bi < F; ++bi) {
          if (!done[bi]) act.push_back(bi);
        }
        if (act.empty()) break;

        const int A = static_cast<int>(act.size());
        auto get_noise = [&](size_t bi) -> mx::array {
          if (step < static_cast<int>(noise_bank[bi].size())) return noise_bank[bi][step];
          mx::random::seed(plans[g_first + bi].seed ^ (static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ULL));
          return mx::random::normal({1, 1, 64}, eng->dtype);
        };
        mx::array z_in = (A == 1) ? z_cur[act[0]] : [&]() {
          std::vector<mx::array> zs;
          zs.reserve(A);
          for (size_t bi : act) zs.push_back(z_cur[bi]);
          return mx::concatenate(zs, 0);
        }();
        mx::array h_in = (A == 1) ? h_cur[act[0]] : [&]() {
          std::vector<mx::array> hs;
          hs.reserve(A);
          for (size_t bi : act) hs.push_back(h_cur[bi]);
          return mx::concatenate(hs, 0);
        }();
        mx::array n_in = (A == 1) ? get_noise(act[0]) : [&]() {
          std::vector<mx::array> ns;
          ns.reserve(A);
          for (size_t bi : act) ns.push_back(get_noise(bi));
          return mx::concatenate(ns, 0);
        }();

        auto pair = eng->flow.sample_and_aggregate_compiled(
            z_in, h_in, n_in, flow_steps0, cfg_scale0, &guidance);
        mx::eval({pair.first, pair.second});
        float stop_p1[8] = {};
        eng->llm.stop_probs_direct(z_in, stop_p1, A);

        std::vector<size_t> act_next;
        act_next.reserve(A);
        std::vector<mx::array> next_embs;
        next_embs.reserve(A);
        std::vector<fornace_voice::KVCache*> next_caches;
        next_caches.reserve(A);

        for (int ai = 0; ai < A; ++ai) {
          const size_t bi = act[ai];
          mx::array sampled_i = (A == 1) ? pair.first
                                         : mx::slice(pair.first, {ai, 0, 0},
                                                     {ai + 1, 1, fornace_voice::kLatentDim});
          mx::array next_e_i = (A == 1) ? pair.second
                                        : mx::slice(pair.second, {ai, 0, 0},
                                                    {ai + 1, 1, fornace_voice::kLmHidden});
          const float stop_p = stop_p1[ai];
          if (!std::isfinite(stop_p)) {
            throw std::runtime_error("fv_synthesize_clauses_lockstep: non-finite stop prob");
          }
          frag_steps[bi] = step + 1;
#ifdef FORNACE_VOICE_CPU_ONLY
          if (group_async_vae) {
            AsyncVaeLane::append_latent_row_f32(pair.first, ai, pending_lats_f32[bi]);
            ++pending_lats_cnt[bi];
          } else
#endif
          {
            pending_latents[bi].push_back(sampled_i);
          }
          if (step > 0) ++ticks_in_grain[bi];

          const bool should_stop = (step >= g.min_decode_steps && stop_p > g.stop_threshold);
          if (should_stop || step + 1 >= plans[g_first + bi].max_steps) {
            done[bi] = true;
            stopped_on_prob[bi] = should_stop;
#ifdef FORNACE_VOICE_CPU_ONLY
            if (group_async_vae && should_stop) {
              group_async_vae->enqueue(bi, std::move(pending_lats_f32[bi]), pending_lats_cnt[bi], true);
              pending_lats_f32[bi].clear();
              pending_lats_cnt[bi] = 0;
            }
#endif
          } else {
            h_cur[bi] = sampled_i;
            act_next.push_back(bi);
            next_embs.push_back(next_e_i);
            next_caches.push_back(&caches[bi]);
#ifdef FORNACE_VOICE_CPU_ONLY
            if (group_async_vae) {
              const size_t gidx = g_first + bi;
              if (gidx == 0 && !first_grain_dispatched[bi] && ticks_in_grain[bi] >= first_grain_ticks) {
                first_grain_dispatched[bi] = true;
                group_async_vae->enqueue(bi, std::move(pending_lats_f32[bi]), pending_lats_cnt[bi], false);
                pending_lats_f32[bi].clear();
                pending_lats_cnt[bi] = 0;
                ticks_in_grain[bi] = 0;
              } else if ((gidx != 0 || first_grain_dispatched[bi]) &&
                         pending_lats_cnt[bi] >= async_vae_chunk) {
                group_async_vae->enqueue(bi, std::move(pending_lats_f32[bi]), pending_lats_cnt[bi], false);
                pending_lats_f32[bi].clear();
                pending_lats_cnt[bi] = 0;
                ticks_in_grain[bi] = 0;
              }
            }
#endif
          }
        }

#ifdef FORNACE_VOICE_CPU_ONLY
        if (group_async_vae) {
          // Non-blocking drain of all finished chunks (including first grain — zero AR stall!)
          while (front < F && !aborted) {
            AsyncVaeLane::Result res;
            if (!group_async_vae->try_pop(front, res)) break;
            const size_t global_idx = g_first + front;
            const bool is_last_clause = (global_idx + 1 == N);
            const auto& pl = plans[global_idx];
            if (res.flush) {
              if (!stopped_on_prob[front]) {
                throw std::runtime_error("decode budget exhausted without stop token");
              }
              if (!res.pcm.empty() && pl.trim_silence) {
                res.pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
                    res.pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
                    g.silence_frame_seconds);
              }
              emit_clause_grain(res.pcm, static_cast<int>(global_idx), grain_emits[front],
                                /*inner_final=*/true, is_last_clause, pl.pause_ms,
                                streamed_samples, aborted);
              ++front;
            } else {
              emit_clause_grain(res.pcm, static_cast<int>(global_idx), grain_emits[front],
                                /*inner_final=*/false, is_last_clause, pl.pause_ms,
                                streamed_samples, aborted);
            }
          }
        } else
#endif
        // Stream front clause live in exact original callback order + instant cancel!
        while (front < F && !aborted) {
          const size_t global_idx = g_first + front;
          const bool is_last_clause = (global_idx + 1 == N);
          const auto& pl = plans[global_idx];
          if (!done[front]) {
            const int target_ticks =
                (global_idx == 0 && grain_emits[front] == 0) ? first_grain_ticks
                                                             : steady_grain_ticks;
            if (ticks_in_grain[front] >= target_ticks) {
              std::vector<float> grain_pcm;
              const double t_v0 = fornace_voice::now_ms();
              flush_pending_chunked(pending_latents[front], vae_streams[front], grain_pcm, false);
              group_vae_ms += fornace_voice::now_ms() - t_v0;
              ticks_in_grain[front] = 0;
              emit_clause_grain(grain_pcm, static_cast<int>(global_idx), grain_emits[front],
                                /*inner_final=*/false, is_last_clause, pl.pause_ms,
                                streamed_samples, aborted);
            }
            break;
          }
          if (!stopped_on_prob[front]) {
            throw std::runtime_error("decode budget exhausted without stop token");
          }
          std::vector<float> tail_pcm;
          const double t_v0 = fornace_voice::now_ms();
          flush_pending_chunked(pending_latents[front], vae_streams[front], tail_pcm, true);
          group_vae_ms += fornace_voice::now_ms() - t_v0;
          if (!tail_pcm.empty() && pl.trim_silence) {
            tail_pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
                tail_pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
                g.silence_frame_seconds);
          }
          emit_clause_grain(tail_pcm, static_cast<int>(global_idx), grain_emits[front],
                            /*inner_final=*/true, is_last_clause, pl.pause_ms,
                            streamed_samples, aborted);
          ++front;
        }

        if (aborted || act_next.empty()) break;

        // Advance Lm for all active clauses in ONE Q8 weight pass!
        const int A2 = static_cast<int>(act_next.size());
        if (A2 == 1) {
          z_cur[act_next[0]] = eng->llm.forward_step(next_embs[0], *next_caches[0]);
          mx::async_eval({z_cur[act_next[0]]});
        } else {
          mx::array emb_cat = mx::concatenate(next_embs, 0);
          mx::array z_next = eng->llm.forward_step_batch(emb_cat, next_caches);
          mx::async_eval({z_next});
          for (int ai = 0; ai < A2; ++ai) {
            z_cur[act_next[ai]] = mx::slice(z_next, {ai, 0, 0},
                                            {ai + 1, 1, fornace_voice::kLmHidden});
          }
        }
      }

#ifdef FORNACE_VOICE_CPU_ONLY
      if (group_async_vae) {
        group_async_vae->set_full_width(true);
        const double t_drain0 = fornace_voice::now_ms();
        while (front < F && !aborted) {
          if (!stopped_on_prob[front]) {
            throw std::runtime_error("decode budget exhausted without stop token");
          }
          AsyncVaeLane::Result res;
          if (!group_async_vae->wait_pop(front, res)) break;
          const size_t global_idx = g_first + front;
          const bool is_last_clause = (global_idx + 1 == N);
          const auto& pl = plans[global_idx];
          if (res.flush) {
            if (!res.pcm.empty() && pl.trim_silence) {
              res.pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
                  res.pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
                  g.silence_frame_seconds);
            }
            emit_clause_grain(res.pcm, static_cast<int>(global_idx), grain_emits[front],
                              /*inner_final=*/true, is_last_clause, pl.pause_ms,
                              streamed_samples, aborted);
            ++front;
          } else {
            emit_clause_grain(res.pcm, static_cast<int>(global_idx), grain_emits[front],
                              /*inner_final=*/false, is_last_clause, pl.pause_ms,
                              streamed_samples, aborted);
          }
        }
        group_async_vae->shutdown(aborted);
        group_async_vae.reset();
        group_vae_ms += fornace_voice::now_ms() - t_drain0;
      }
#endif

      const double t_group_end = fornace_voice::now_ms();
      for (size_t bi = 0; bi < F; ++bi) {
        latent_steps += frag_steps[bi];
        applied_steps = std::min(applied_steps, plans[g_first + bi].max_steps);
      }
      prefill_ms += t_prefill_done - t_group;
      ar_flow_ms += std::max(0.0, (t_group_end - t_prefill_done) - group_vae_ms);
      vae_decode_ms += group_vae_ms;
    }

    const double t_end = fornace_voice::now_ms();
    if (out_summary) {
      out_summary->num_samples = streamed_samples;
      out_summary->sample_rate = g.sample_rate;
      out_summary->latent_steps = latent_steps;
      out_summary->text_fragments = static_cast<int>(N);
      out_summary->pcm = nullptr;
      out_summary->prefill_ms = prefill_ms;
      out_summary->ar_flow_ms = ar_flow_ms;
      out_summary->vae_decode_ms = vae_decode_ms;
      out_summary->total_ms = t_end - t_start;
      out_summary->duration_s = static_cast<double>(streamed_samples) / g.sample_rate;
      out_summary->rtf = out_summary->duration_s > 0.0
                             ? (out_summary->total_ms / 1000.0) / out_summary->duration_s
                             : 0.0;
      fill_generation(&out_summary->generation, g, cfg_scale0, flow_steps0, sigma0, temperature0,
                      requested_max_steps0, applied_steps);
    }
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return 0;
  }
}

extern "C" int fv_prepare_expressive_voice(fv_engine_t* eng, const fv_request_t* req, char* err_buf, size_t err_cap) {
  return fv_synthesize_impl(eng, req, 0, nullptr, nullptr, nullptr, err_buf, err_cap, true);
}

extern "C" int fv_synthesize(fv_engine_t* eng, const fv_request_t* req, fv_result_t* out, char* err_buf, size_t err_cap) {
  return fv_synthesize_impl(eng, req, 0, nullptr, nullptr, out, err_buf, err_cap);
}

extern "C" int fv_synthesize_stream(fv_engine_t* eng, const fv_request_t* req, int emit_ticks,
                                     fv_pcm_chunk_cb_t cb, void* user, fv_result_t* out_summary,
                                     char* err_buf, size_t err_cap) {
  if (!cb) {
    fornace_voice::set_err(err_buf, err_cap, "fv_synthesize_stream requires a non-null callback");
    return 0;
  }
  return fv_synthesize_impl(eng, req, emit_ticks, cb, user, out_summary, err_buf, err_cap);
}

extern "C" int fv_last_piece_seconds(const fv_engine_t* eng, float* out, int cap) {
  if (!eng) return 0;
  const int n = static_cast<int>(eng->piece_seconds.size());
  for (int i = 0; out && i < n && i < cap; ++i) out[i] = eng->piece_seconds[static_cast<size_t>(i)];
  return n;
}

// keep = 1: empty the piece list and keep it across the syntheses that follow; keep = 0: back to one list per synthesis.
extern "C" void fv_internal_piece_log(fv_engine_t* eng, int keep) {
  if (!eng) return;
  if (keep) eng->piece_seconds.clear();
  eng->piece_seconds_keep = keep != 0;
}

extern "C" int fv_save_wav(const char* path, const float* pcm, size_t num_samples, int sample_rate) {
  if (!path || !pcm || num_samples == 0) return 0;
  return fornace_voice::save_wav(path, pcm, num_samples, sample_rate) ? 1 : 0;
}

extern "C" void fv_free_pcm(float* pcm) {
  std::free(pcm);
}
