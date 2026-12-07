#include "common/util.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fornace_voice {

std::string home_path(const std::string& relative) {
  const char* home = std::getenv("HOME");
  return std::string(home != nullptr && home[0] != '\0' ? home : ".") + "/" + relative;
}

std::string default_model_dir() { return home_path("Models/fornace-voice-current"); }

std::string default_duplex_dir() { return home_path("Models/fornace-voice-duplex-current"); }

std::string env_or(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] != '\0') ? std::string(v) : fallback;
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (buf == nullptr || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

std::string read_text_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::ostringstream buffer;
  buffer << in.rdbuf();
  return buffer.str();
}

mx::Dtype parse_dtype(const std::string& name) {
  if (name == "bf16" || name == "bfloat16") return mx::bfloat16;
  if (name == "fp16" || name == "float16") return mx::float16;
  if (name == "fp32" || name == "float32") return mx::float32;
  throw std::runtime_error("dtype must be bf16, fp16 or fp32, got '" + name + "'");
}

void require_shape(const mx::array& a, const mx::Shape& want, const std::string& what) {
  if (a.shape() == want) return;
  auto str = [](const mx::Shape& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) out += (i ? ", " : "") + std::to_string(s[i]);
    return out;
  };
  throw std::runtime_error(what + ": shape [" + str(a.shape()) + "] but expected [" + str(want) +
                           "]");
}

}  // namespace fornace_voice
