// Helpers shared by the engine, the duplex ABI, the tools and the tests.
#pragma once

#include <mlx/mlx.h>

#include <cstddef>
#include <string>

namespace mx = mlx::core;

namespace fornace_voice {

// Default locations. Every default path is $HOME-relative and defined here.
std::string home_path(const std::string& relative);  // $HOME/<relative>
std::string default_model_dir();                     // $HOME/Models/fornace-voice-current
std::string default_duplex_dir();                    // $HOME/Models/fornace-voice-duplex-current
// Value of environment variable `name`, or `fallback` when it is unset or empty.
std::string env_or(const char* name, const std::string& fallback);

// Monotonic wall clock in milliseconds.
double now_ms();

// Writes `msg` into a C ABI error buffer (truncated to `cap`, always terminated).
void set_err(char* buf, size_t cap, const std::string& msg);

// JSON string escaping as Python json.dumps(..., ensure_ascii=False) writes it.
std::string json_escape(const std::string& s);

std::string read_text_file(const std::string& path);

// "bf16" / "bfloat16", "fp16" / "float16", "fp32" / "float32"; throws otherwise.
mx::Dtype parse_dtype(const std::string& name);

// Throws "<what>: shape [..] but expected [..]" unless `a` has exactly `want`.
void require_shape(const mx::array& a, const mx::Shape& want, const std::string& what);

}  // namespace fornace_voice
