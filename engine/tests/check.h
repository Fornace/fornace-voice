// Pass/fail bookkeeping and input locations shared by the tests (`make test`).
#pragma once

#include <cstdio>
#include <string>

#include "common/util.h"

namespace test {

inline int g_checks = 0;
inline int g_failures = 0;

inline void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

// Prints the totals and returns the process exit code.
inline int summary() {
  std::printf("\n%s: %d checks, %d failure%s\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_checks,
              g_failures, g_failures == 1 ? "" : "s");
  return g_failures == 0 ? 0 : 1;
}

// Inputs: environment variables (set by `make test`), $HOME defaults otherwise.
inline std::string model_dir() { return fornace_voice::env_or("FORNACE_VOICE_MODEL_DIR", fornace_voice::default_model_dir()); }
inline std::string duplex_dir() { return fornace_voice::env_or("FORNACE_VOICE_DUPLEX_DIR", fornace_voice::default_duplex_dir()); }
// MLX reference probes: prompt/trunk/flow/aggregator tensors and the decoder spectrogram.
inline std::string oracle() {
  return fornace_voice::env_or("FORNACE_VOICE_ORACLE",
                      fornace_voice::home_path("works/artifacts/fornace-voice/probes/oracle.safetensors"));
}
// MLX reference probes of the AudioVAE encoder.
inline std::string encoder_oracle() {
  return fornace_voice::env_or("FORNACE_VOICE_ENCODER_ORACLE",
                      fornace_voice::home_path("works/artifacts/fornace-voice/oracle/oracle_encoder_probes.safetensors"));
}

}  // namespace test
