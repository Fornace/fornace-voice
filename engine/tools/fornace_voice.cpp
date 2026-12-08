// fornace-voice: speak with the Fornace voice model. One binary beside its release: the model directory is the
// parent of bin/, so a symlink to this file (~/.local/bin/fornace-voice) finds the same release.

#include "common/json.h"
#include "fornace_voice.h"

#include <CoreFoundation/CoreFoundation.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

extern char** environ;

namespace {

[[noreturn]] void die(const std::string& m) {
  std::fprintf(stderr, "fornace-voice: %s\n", m.c_str());
  std::exit(1);
}

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) die("cannot read " + path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string release_dir() {
  if (const char* env = std::getenv("FORNACE_VOICE_DIR")) return env;
  char raw[4096];
  uint32_t n = sizeof(raw);
  if (_NSGetExecutablePath(raw, &n) != 0) die("cannot locate the executable");
  char real[PATH_MAX];
  if (!realpath(raw, real)) die("cannot resolve the executable path");
  std::string p = real;
  p.resize(p.rfind('/'));  // .../bin
  p.resize(p.rfind('/'));  // the release
  return p;
}

std::string tmp_path(const char* stem) {
  const char* t = std::getenv("TMPDIR");
  return std::string(t && *t ? t : "/tmp") + "/" + stem + "-" + std::to_string(getpid()) + ".wav";
}

fornace_voice::Json::Ptr load_card(const std::string& dir) {
  std::string err;
  auto card = fornace_voice::Json::parse(slurp(dir + "/fornace-voice.json"), err);
  if (!card || !card->is_obj()) die("fornace-voice.json: " + err);
  return card;
}

std::string normalize_supported_lang(const std::string& raw) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char c : raw) {
    if (c == '_' || c == '-' || c == '.') break;
    s.push_back((char)std::tolower(c));
  }
  if (s == "english") return "en";
  if (s == "italian") return "it";
  if (s == "spanish") return "es";
  if (s == "french") return "fr";
  if (s == "german") return "de";
  if (s == "japanese") return "ja";
  if (s == "korean") return "ko";
  if (s == "chinese" || s == "mandarin" || s == "cmn") return "zh";
  for (const char* ok : {"en", "it", "es", "fr", "de", "ja", "ko", "zh"}) {
    if (s == ok) return s;
  }
  return "";
}

std::string strip_inline_tags(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  bool in_bracket = false;
  for (char c : src) {
    if (c == '[') { in_bracket = true; continue; }
    if (c == ']' && in_bracket) { in_bracket = false; out.push_back(' '); continue; }
    if (!in_bracket) out.push_back(c);
  }
  return out;
}

std::string detect_language_from_text(const std::string& raw_text) {
  std::string clean = strip_inline_tags(raw_text);
  bool has_kana = false, has_hangul = false, has_han = false;
  const auto* p = reinterpret_cast<const unsigned char*>(clean.data());
  const auto* end = p + clean.size();
  while (p < end) {
    uint32_t cp = 0;
    if (*p < 0x80) {
      cp = *p++;
    } else if ((*p & 0xE0) == 0xC0 && p + 1 < end) {
      cp = ((p[0] & 0x1F) << 6) | (p[1] & 0x3F);
      p += 2;
    } else if ((*p & 0xF0) == 0xE0 && p + 2 < end) {
      cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
      p += 3;
    } else if ((*p & 0xF8) == 0xF0 && p + 3 < end) {
      cp = ((p[0] & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
      p += 4;
    } else {
      ++p;
    }
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF)) has_kana = true;
    else if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F)) has_hangul = true;
    else if (cp >= 0x4E00 && cp <= 0x9FFF) has_han = true;
  }
  if (has_kana) return "ja";
  if (has_hangul) return "ko";
  if (has_han) return "zh";

  CFStringRef cf = CFStringCreateWithBytes(kCFAllocatorDefault,
                                           reinterpret_cast<const UInt8*>(clean.data()),
                                           (CFIndex)clean.size(),
                                           kCFStringEncodingUTF8,
                                           false);
  if (!cf) return "";
  CFStringRef best = CFStringTokenizerCopyBestStringLanguage(cf, CFRangeMake(0, CFStringGetLength(cf)));
  CFRelease(cf);
  if (!best) return "";
  char buf[64] = {0};
  std::string result;
  if (CFStringGetCString(best, buf, sizeof(buf), kCFStringEncodingUTF8)) {
    result = normalize_supported_lang(buf);
  }
  CFRelease(best);
  return result;
}

std::string preferred_system_language(const std::string& fallback) {
  for (const char* env_key : {"LC_ALL", "LC_MESSAGES", "LANG"}) {
    if (const char* v = std::getenv(env_key); v && *v && std::string(v) != "C" && std::string(v) != "POSIX") {
      std::string code = normalize_supported_lang(v);
      if (!code.empty()) return code;
    }
  }
  CFArrayRef langs = CFLocaleCopyPreferredLanguages();
  if (langs) {
    CFIndex count = CFArrayGetCount(langs);
    for (CFIndex i = 0; i < count; ++i) {
      auto item = static_cast<CFStringRef>(CFArrayGetValueAtIndex(langs, i));
      char buf[64] = {0};
      if (item && CFStringGetCString(item, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        std::string code = normalize_supported_lang(buf);
        if (!code.empty()) {
          CFRelease(langs);
          return code;
        }
      }
    }
    CFRelease(langs);
  }
  std::string fb = normalize_supported_lang(fallback);
  return fb.empty() ? "en" : fb;
}

std::string default_voice_for_language(const fornace_voice::Json& card, const std::string& lang) {
  const auto& dv = card["default_voices"];
  if (dv.is_obj()) {
    const std::string mapped = dv[lang].str;
    if (!mapped.empty()) return mapped;
  }
  for (const auto& v : card["voices"].arr) {
    if ((*v)["language"].str == lang) return (*v)["id"].str;
  }
  return card["default_voice"].str;
}

void usage() {
  std::printf(
      "fornace-voice: speak with the Fornace voice model (44.1 kHz WAV)\n"
      "\n"
      "  fornace-voice say [TEXT...] [options]    TEXT, or --file, or standard input\n"
      "    -v, --voice ID         a voice from `fornace-voice voices`, or 'none' with -d/--style (default: automatic per language)\n"
      "    -l, --lang CODE        en it es fr de ja ko zh (default: detected from TEXT, else system locale)\n"
      "    -d, --direction TEXT   acting and prosody direction in English (also --instruct / --instruction)\n"
      "    -e, --emotion NAME     happy | sad | angry | fearful | disgusted | surprised | neutral\n"
      "        --speed LEVEL      slow | medium | fast\n"
      "        --pitch LEVEL      low | medium | high\n"
      "        --volume LEVEL     low | medium | high\n"
      "        --style TEXT       voice-design description (draws a synthetic voice without a preset)\n"
      "    -o, --out FILE         WAV to write (default speech.wav; with --play and no --out, none is kept)\n"
      "    -p, --play             play the result\n"
      "    -f, --file FILE        read the text from FILE (- is standard input)\n"
      "        --seed N           sampling seed (default: the card's)\n"
      "  fornace-voice serve [--gpu-lock FILE]    warm JSON-lines daemon on stdin/stdout (zero reload latency)\n"
      "  fornace-voice voices [--json]            list voices, languages, names and vocal descriptions\n"
      "  fornace-voice doctor                     load the model and speak one short line\n"
      "\n"
      "Inline rhythm tags: <f>fast clause</f>, <s>slow emphasis</s>, <p> (280 ms beat pause).\n"
      "Inline vocal tags: [Surprise-oh], [Surprise-ah], [Laughter], [Sigh], [Breathing].\n"
      "\n"
      "Speech is spliced from short pieces, cut at punctuation. `say` prints the longest one. Keep it under 3 s:\n"
      "sentences of about 8 words, one vocal tag each. Past 3 s in one piece the voice degrades and `say` warns.\n");
}

int cmd_voices(const std::string& dir, bool as_json) {
  if (as_json) {
    std::fputs(slurp(dir + "/fornace-voice.json").c_str(), stdout);
    return 0;
  }
  auto card = load_card(dir);
  const std::string def = (*card)["default_voice"].str;
  for (const auto& v : (*card)["voices"].arr) {
    const std::string id = (*v)["id"].str;
    const std::string lang = (*v)["language"].str;
    const std::string gender = (*v)["gender"].str;
    const std::string name = (*v)["name"].str;
    const std::string desc = !(*v)["description"].str.empty() ? (*v)["description"].str : (*v)["source"].str;
    if (!name.empty()) {
      std::printf("%-14s %-3s %-10s %-10s %s%s\n", id.c_str(), lang.c_str(), gender.c_str(), name.c_str(),
                  desc.c_str(), id == def ? "  (default)" : "");
    } else {
      std::printf("%-22s %-3s %s%s\n", id.c_str(), lang.c_str(), desc.c_str(), id == def ? "  (default)" : "");
    }
  }
  return 0;
}

int play(const std::string& wav) {
  const char* argv[] = {"afplay", wav.c_str(), nullptr};
  pid_t pid;
  if (posix_spawn(&pid, "/usr/bin/afplay", nullptr, nullptr, const_cast<char* const*>(argv), environ) != 0) return 1;
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

struct SayOptions {
  std::string direction;
  std::string emotion;
  std::string speed;
  std::string pitch;
  std::string volume;
  std::string style;
  bool cross_language = false;
  float cfg_scale = FV_GENERATION_INHERIT_FLOAT;
  int flow_steps = FV_GENERATION_INHERIT_INT;
  int use_prompt_latent = FV_PROMPT_LATENT_DEFAULT;
};

// The model is at its best for about 3 s per piece; the engine splices longer text from pieces (docs/engine.md).
constexpr float kMaxPieceSeconds = 3.0f;

struct PieceReport {
  int count = 0;
  int longest_index = 0;
  float longest_s = 0.0f;
};

PieceReport piece_report(const fv_engine_t* eng) {
  float s[256];
  PieceReport r;
  r.count = fv_last_piece_seconds(eng, s, 256);
  for (int i = 0; i < r.count && i < 256; ++i) {
    if (s[i] > r.longest_s) {
      r.longest_s = s[i];
      r.longest_index = i;
    }
  }
  return r;
}

bool synthesize_to_wav(fv_engine_t* eng, const std::string& text, const std::string& voice,
                       const std::string& lang, uint64_t seed, const SayOptions& opts,
                       const std::string& out, fv_result_t* out_res, std::string& err_out) {
  std::string merged_dir = opts.direction;
  if (!merged_dir.empty()) {
    std::string extra;
    if (!opts.emotion.empty()) extra += (extra.empty() ? "" : ", ") + std::string("emotion: ") + opts.emotion;
    if (!opts.speed.empty()) extra += (extra.empty() ? "" : ", ") + std::string("pace: ") + opts.speed;
    if (!opts.pitch.empty()) extra += (extra.empty() ? "" : ", ") + std::string("pitch: ") + opts.pitch;
    if (!opts.volume.empty()) extra += (extra.empty() ? "" : ", ") + std::string("energy: ") + opts.volume;
    if (!extra.empty()) merged_dir += " (" + extra + ")";
  }

  fv_request_t req = fv_request_default();
  const bool no_voice = voice.empty() || voice == "none";
  if (!opts.style.empty()) {
    req.task = "voice_design";
    req.style = opts.style.c_str();
  } else if (!merged_dir.empty()) {
    req.task = "freeform";
    req.instruction = merged_dir.c_str();
    if (no_voice) req.speaker_slot = FV_SPEAKER_NONE;
  } else if (!opts.emotion.empty()) {
    req.task = "emotion";
    req.emotion = opts.emotion.c_str();
    if (!opts.speed.empty()) req.speed = opts.speed.c_str();
    if (!opts.pitch.empty()) req.pitch = opts.pitch.c_str();
    if (!opts.volume.empty()) req.volume = opts.volume.c_str();
  } else if (!opts.speed.empty() || !opts.pitch.empty() || !opts.volume.empty()) {
    req.task = "basic";
    if (!opts.speed.empty()) req.speed = opts.speed.c_str();
    if (!opts.pitch.empty()) req.pitch = opts.pitch.c_str();
    if (!opts.volume.empty()) req.volume = opts.volume.c_str();
  } else {
    req.task = "tts";
  }

  req.text = text.c_str();
  req.language_id = lang.c_str();
  req.voice_ref = (!no_voice && opts.style.empty()) ? voice.c_str() : nullptr;
  if (opts.use_prompt_latent != FV_PROMPT_LATENT_DEFAULT) {
    req.use_prompt_latent = opts.use_prompt_latent;
  } else if (opts.cross_language) {
    req.use_prompt_latent = 0;
  }
  if (opts.cfg_scale != FV_GENERATION_INHERIT_FLOAT) req.cfg_scale = opts.cfg_scale;
  if (opts.flow_steps != FV_GENERATION_INHERIT_INT) req.flow_steps = opts.flow_steps;
  req.seed = seed;

  char err[512] = {0};
  fv_result_t res{};
  const int ok = fv_synthesize_expressive(eng, &req, FV_RHYTHM_CONVERSATIONAL, &res, err, sizeof(err));
  if (!ok) {
    err_out = std::string("synthesis failed: ") + err;
    return false;
  }
  if (!fv_save_wav(out.c_str(), res.pcm, res.num_samples, res.sample_rate)) {
    fv_free_pcm(res.pcm);
    err_out = "cannot write " + out;
    return false;
  }
  fv_free_pcm(res.pcm);
  res.pcm = nullptr;
  if (out_res) *out_res = res;
  return true;
}

int speak(const std::string& dir, const std::string& text, const std::string& voice, const std::string& lang,
          uint64_t seed, const SayOptions& opts, const std::string& out, bool do_play) {
  char err[512] = {0};
  fv_config_t cfg = fv_config_default();
  cfg.model_dir = dir.c_str();
  fv_engine_t* eng = fv_engine_create(&cfg, err, sizeof(err));
  if (!eng) die(std::string("cannot load the model: ") + err);

  fv_result_t res{};
  std::string err_str;
  if (!synthesize_to_wav(eng, text, voice, lang, seed, opts, out, &res, err_str)) {
    fv_engine_destroy(eng);
    die(err_str);
  }
  const bool no_voice = voice.empty() || voice == "none";
  const char* vlabel = !opts.style.empty() ? "voice_design" : (no_voice ? "none" : voice.c_str());
  const PieceReport pieces = piece_report(eng);
  std::printf("%s  %.1f s  voice %s  lang %s  fragments %d  longest %.1f s  synthesis %.2f s  RTF %.2f\n", out.c_str(),
              res.duration_s, vlabel, lang.c_str(), res.text_fragments, pieces.longest_s, res.total_ms / 1000.0, res.rtf);
  if (pieces.longest_s > kMaxPieceSeconds) {
    std::fprintf(stderr,
                 "fornace-voice: piece %d of %d runs %.1f s. Past %.0f s in one piece the voice degrades. Shorten that\n"
                 "sentence or end it with a full stop (about 8 words, one vocal tag at most), then render again.\n",
                 pieces.longest_index + 1, pieces.count, pieces.longest_s, kMaxPieceSeconds);
  }
  fv_engine_destroy(eng);
  return do_play ? play(out) : 0;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c >= 0x20) out.push_back(static_cast<char>(c));
  }
  return out;
}

// Optional per-request advisory flock (--gpu-lock <path>) so long-lived warm serve
// daemons serialize Metal GPU execution without holding the lock while idle, while
// never self-deadlocking when spawned inside an enclosing fornace-gpu-lock run.
class ScopedGpuLock {
 public:
  explicit ScopedGpuLock(const std::string& path) {
    if (path.empty()) return;
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR, 0644);
    if (fd_ >= 0) {
      while (::flock(fd_, LOCK_EX) != 0 && errno == EINTR) {}
    }
  }
  ~ScopedGpuLock() {
    if (fd_ >= 0) {
      ::flock(fd_, LOCK_UN);
      ::close(fd_);
    }
  }
  ScopedGpuLock(const ScopedGpuLock&) = delete;
  ScopedGpuLock& operator=(const ScopedGpuLock&) = delete;

 private:
  int fd_ = -1;
};

int cmd_serve(const std::string& dir, const fornace_voice::Json& card, const std::string& gpu_lock_path) {
  char err[512] = {0};
  fv_config_t cfg = fv_config_default();
  cfg.model_dir = dir.c_str();
  fv_engine_t* eng = nullptr;
  {
    ScopedGpuLock gpu_lock(gpu_lock_path);
    eng = fv_engine_create(&cfg, err, sizeof(err));
  }
  if (!eng) {
    std::printf("{\"ok\":false,\"error\":\"%s\"}\n", json_escape(err).c_str());
    std::fflush(stdout);
    return 1;
  }
  std::printf("{\"ok\":true,\"ready\":true,\"release\":\"%s\"}\n",
              json_escape(card["release"].str).c_str());
  std::fflush(stdout);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::string perr;
    auto msg = fornace_voice::Json::parse(line, perr);
    if (!msg || !msg->is_obj()) {
      std::printf("{\"ok\":false,\"error\":\"invalid json: %s\"}\n", json_escape(perr).c_str());
      std::fflush(stdout);
      continue;
    }
    const std::string cmd = (*msg)["cmd"].str;
    const std::string req_id = (*msg)["id"].str;
    if (cmd == "quit" || cmd == "exit") {
      std::printf("{\"ok\":true,\"id\":\"%s\",\"bye\":true}\n", json_escape(req_id).c_str());
      std::fflush(stdout);
      break;
    }
    if (cmd == "ping") {
      std::printf("{\"ok\":true,\"id\":\"%s\",\"pong\":true}\n", json_escape(req_id).c_str());
      std::fflush(stdout);
      continue;
    }
    if (cmd != "say") {
      std::printf("{\"ok\":false,\"id\":\"%s\",\"error\":\"unknown cmd\"}\n", json_escape(req_id).c_str());
      std::fflush(stdout);
      continue;
    }
    const std::string text = (*msg)["text"].str;
    const std::string out = (*msg)["out"].str;
    if (text.empty() || out.empty()) {
      std::printf("{\"ok\":false,\"id\":\"%s\",\"error\":\"say requires text and out\"}\n",
                  json_escape(req_id).c_str());
      std::fflush(stdout);
      continue;
    }
    std::string lang = (*msg)["lang"].str;
    if (lang.empty()) {
      lang = detect_language_from_text(text);
      if (lang.empty()) lang = preferred_system_language(card["default_language"].str);
    } else {
      std::string norm = normalize_supported_lang(lang);
      if (!norm.empty()) lang = norm;
    }
    std::string voice = (*msg)["voice"].str;
    if (voice.empty()) voice = default_voice_for_language(card, lang);
    uint64_t seed = static_cast<uint64_t>(card["seed"].int_value());
    if ((*msg)["seed"].is_num()) {
      double s = (*msg)["seed"].num;
      if (s >= 0.0 && s < 18446744073709551616.0) seed = static_cast<uint64_t>(s);
    } else if ((*msg)["seed"].is_str() && !(*msg)["seed"].str.empty()) {
      seed = std::strtoull((*msg)["seed"].str.c_str(), nullptr, 10);
    }
    SayOptions opts;
    opts.direction = (*msg)["direction"].str;
    opts.emotion = (*msg)["emotion"].str;
    opts.speed = (*msg)["speed"].str;
    opts.pitch = (*msg)["pitch"].str;
    opts.volume = (*msg)["volume"].str;
    opts.style = (*msg)["style"].str;
    if ((*msg)["cfg_scale"].is_num()) opts.cfg_scale = static_cast<float>((*msg)["cfg_scale"].num);
    if ((*msg)["flow_steps"].is_num()) opts.flow_steps = static_cast<int>((*msg)["flow_steps"].int_value());
    if ((*msg)["use_prompt_latent"].is_num()) {
      opts.use_prompt_latent = static_cast<int>((*msg)["use_prompt_latent"].int_value());
    }

    fv_result_t res{};
    std::string syn_err;
    bool syn_ok = false;
    {
      ScopedGpuLock gpu_lock(gpu_lock_path);
      syn_ok = synthesize_to_wav(eng, text, voice, lang, seed, opts, out, &res, syn_err);
    }
    if (!syn_ok) {
      std::printf("{\"ok\":false,\"id\":\"%s\",\"error\":\"%s\"}\n",
                  json_escape(req_id).c_str(), json_escape(syn_err).c_str());
      std::fflush(stdout);
      continue;
    }
    std::printf(
        "{\"ok\":true,\"id\":\"%s\",\"out\":\"%s\",\"voice\":\"%s\",\"lang\":\"%s\","
        "\"duration_s\":%.4f,\"total_ms\":%.2f,\"rtf\":%.4f,\"fragments\":%d,\"longest_piece_s\":%.3f}\n",
        json_escape(req_id).c_str(), json_escape(out).c_str(), json_escape(voice).c_str(),
        json_escape(lang).c_str(), res.duration_s, res.total_ms, res.rtf, res.text_fragments,
        static_cast<double>(piece_report(eng).longest_s));
    std::fflush(stdout);
  }

  fv_engine_destroy(eng);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help" || std::string(argv[1]) == "help") {
    usage();
    return argc < 2 ? 1 : 0;
  }
  const std::string cmd = argv[1];
  const std::string dir = release_dir();

  if (cmd == "voices") return cmd_voices(dir, argc > 2 && std::string(argv[2]) == "--json");

  auto card = load_card(dir);
  std::string voice = (*card)["default_voice"].str, lang = (*card)["default_language"].str;
  uint64_t seed = (uint64_t)(*card)["seed"].int_value();
  std::string out, file, text;
  bool do_play = false, lang_explicit = false;

  if (cmd == "doctor") {
    for (const char* f : {"model.safetensors", "voices/voices_cache.safetensors", "lib/mlx.metallib"}) {
      if (access((dir + "/" + f).c_str(), R_OK) != 0) die("missing " + dir + "/" + f);
    }
    std::printf("release %s\n", (*card)["release"].str.c_str());
    const std::string probe = tmp_path("fornace-voice-doctor");
    const std::string doc_lang = lang.empty() ? "en" : lang;
    const std::string doc_line = (doc_lang == "it") ? "Ciao, questa è la voce di Fornace." : "Hello, this is Fornace Voice.";
    int rc = speak(dir, doc_line, voice, doc_lang, seed, SayOptions{}, probe, false);
    unlink(probe.c_str());
    if (rc == 0) std::printf("ok\n");
    return rc;
  }
  if (cmd == "serve") {
    std::string gpu_lock_path;
    for (int i = 2; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "-h" || a == "--help") { usage(); return 0; }
      if (a == "--gpu-lock") {
        if (i + 1 >= argc) die("missing value for --gpu-lock");
        gpu_lock_path = argv[++i];
      } else {
        die("unknown serve option " + a);
      }
    }
    return cmd_serve(dir, *card, gpu_lock_path);
  }
  if (cmd != "say") die("unknown command '" + cmd + "' (say, serve, voices, doctor)");

  SayOptions opts;
  bool voice_explicit = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for " + a);
      return argv[++i];
    };
    if (a == "-h" || a == "--help") { usage(); return 0; }
    else if (a == "-v" || a == "--voice") { voice = next(); voice_explicit = true; }
    else if (a == "-l" || a == "--lang") { lang = next(); lang_explicit = true; }
    else if (a == "-d" || a == "--direction" || a == "--instruct" || a == "--instruction") opts.direction = next();
    else if (a == "-e" || a == "--emotion") opts.emotion = next();
    else if (a == "--speed") opts.speed = next();
    else if (a == "--pitch") opts.pitch = next();
    else if (a == "--volume") opts.volume = next();
    else if (a == "--style") opts.style = next();
    else if (a == "-o" || a == "--out") out = next();
    else if (a == "-f" || a == "--file") file = next();
    else if (a == "-p" || a == "--play") do_play = true;
    else if (a == "--seed") seed = std::strtoull(next().c_str(), nullptr, 10);
    else if (a.size() > 1 && a[0] == '-') die("unknown option " + a);
    else text += (text.empty() ? "" : " ") + a;
  }
  if (!opts.style.empty() && !opts.direction.empty()) {
    die("--style and --direction cannot be combined; use --direction with -v none for freeform voice + acting");
  }
  if (!opts.style.empty() && voice_explicit && voice != "none") {
    die("--style draws a synthetic voice and cannot be combined with --voice " + voice);
  }
  if (!file.empty()) {
    text = file == "-" ? std::string(std::istreambuf_iterator<char>(std::cin), {}) : slurp(file);
  } else if (text.empty() && isatty(0) == 0) {
    text.assign(std::istreambuf_iterator<char>(std::cin), {});
  }
  while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
  if (text.empty()) die("no text: pass it as arguments, with --file, or on standard input");

  const bool no_voice = (voice == "none" || !opts.style.empty());
  if (voice == "none" && opts.direction.empty() && opts.style.empty()) {
    die("--voice none requires --direction or --style");
  }

  const fornace_voice::Json* explicit_chosen = nullptr;
  if (!no_voice && voice_explicit) {
    for (const auto& v : (*card)["voices"].arr) {
      if ((*v)["id"].str == voice) explicit_chosen = v.get();
    }
    if (!explicit_chosen) die("unknown voice '" + voice + "' (see `fornace-voice voices`)");
  }

  if (lang_explicit) {
    std::string norm = normalize_supported_lang(lang);
    if (!norm.empty()) lang = norm;
  } else {
    std::string detected = detect_language_from_text(text);
    if (!detected.empty()) {
      lang = detected;
    } else if (explicit_chosen && !(*explicit_chosen)["language"].str.empty()) {
      lang = (*explicit_chosen)["language"].str;
    } else {
      lang = preferred_system_language((*card)["default_language"].str);
    }
  }

  if (!no_voice) {
    if (!voice_explicit) {
      voice = default_voice_for_language(*card, lang);
    }
    const fornace_voice::Json* chosen = nullptr;
    for (const auto& v : (*card)["voices"].arr) {
      if ((*v)["id"].str == voice) chosen = v.get();
    }
    if (!chosen) die("unknown voice '" + voice + "' (see `fornace-voice voices`)");
    const std::string only_lang = (*chosen)["only_language"].str;
    if (!only_lang.empty()) {
      if (!lang_explicit) {
        lang = only_lang;
      } else if (lang != only_lang) {
        die("voice '" + voice + "' is " + only_lang + "-only (see `fornace-voice voices`)");
      }
    }
    // Cross-language voice transfer uses speaker-only conditioning so reference phonetics
    // from another language never bleed into the target language.
    if (!(*chosen)["language"].str.empty() && (*chosen)["language"].str != lang) {
      opts.cross_language = true;
    }
  }

  bool temp_out = out.empty() && do_play;
  if (out.empty()) out = temp_out ? tmp_path("fornace-voice") : "speech.wav";
  int rc = speak(dir, text, voice, lang, seed, opts, out, do_play);
  if (temp_out) unlink(out.c_str());
  return rc;
}
