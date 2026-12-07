#pragma once

#include <cstdlib>
#include <cstring>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace fornace_voice::cpu_caps {

inline bool env_truthy(const char* name) {
  if (!name) return false;
  const char* v = std::getenv(name);
  return v && v[0] && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
         std::strcmp(v, "off") != 0;
}

inline int sysctl_int(const char* key) {
#ifdef __APPLE__
  int val = 0;
  size_t len = sizeof(val);
  if (sysctlbyname(key, &val, &len, nullptr, 0) == 0) return val;
#else
  (void)key;
#endif
  return 0;
}

inline bool has_dotprod() {
  static const bool cached = []() {
    if (env_truthy("FORNACE_VOICE_DISABLE_DOTPROD")) return false;
    return sysctl_int("hw.optional.arm.FEAT_DotProd") == 1;
  }();
  return cached;
}

inline bool has_bf16() {
  static const bool cached = []() {
    if (env_truthy("FORNACE_VOICE_DISABLE_BF16")) return false;
    return sysctl_int("hw.optional.arm.FEAT_BF16") == 1;
  }();
  return cached;
}

inline bool has_i8mm() {
  static const bool cached = []() {
    if (env_truthy("FORNACE_VOICE_DISABLE_I8MM")) return false;
    return sysctl_int("hw.optional.arm.FEAT_I8MM") == 1;
  }();
  return cached;
}

// Apple M4/M5 expose SME with 64-byte (512-bit) streaming vector length.
inline bool has_sme() {
  static const bool cached = []() {
    if (env_truthy("FORNACE_VOICE_DISABLE_SME")) return false;
    return sysctl_int("hw.optional.arm.FEAT_SME") == 1 &&
           sysctl_int("hw.optional.arm.sme_max_svl_b") == 64;
  }();
  return cached;
}

inline bool has_sme2() {
  static const bool cached = []() {
    if (!has_sme()) return false;
    if (env_truthy("FORNACE_VOICE_DISABLE_SME2")) return false;
    return sysctl_int("hw.optional.arm.FEAT_SME2") == 1;
  }();
  return cached;
}

}  // namespace fornace_voice::cpu_caps
