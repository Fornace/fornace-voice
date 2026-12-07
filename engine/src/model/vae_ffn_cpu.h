#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY
#include <mlx/mlx.h>
#include <memory>
namespace fornace_voice {
struct VaeFfnCPU;
std::shared_ptr<VaeFfnCPU> prepare_vae_ffn_cpu(const mlx::core::array&,const mlx::core::array&);
mlx::core::array prompt_suffix_ffn_cpu(const std::shared_ptr<VaeFfnCPU>&, const mlx::core::array& x);
mlx::core::array vae_ffn_cpu(const std::shared_ptr<VaeFfnCPU>&, const mlx::core::array& x);
}
#endif
