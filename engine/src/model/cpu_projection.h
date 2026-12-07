#pragma once
#include <mlx/mlx.h>
#include <memory>

namespace fornace_voice {
// Model-owned, immutable right operand. Accelerates CPU BF16 linear projections
// (with or without fused addmm bias) across prefill (M>=16), VAE (M=2,4), and AR
// (M=1) using packed NEON/SME2 kernels with exact norm-bound BNNS boundary repair.
#ifdef FORNACE_VOICE_CPU_ONLY
struct PromptFfnRows;
class CpuProjection {
 public:
  explicit CpuProjection(bool cache_prefill_rows=true);
  mlx::core::array prompt_ffn(const mlx::core::array& x,const mlx::core::array& gate_w,
      const CpuProjection& down,const mlx::core::array& down_w,std::shared_ptr<PromptFfnRows> rows) const;
  mlx::core::array operator()(const mlx::core::array& x, const mlx::core::array& w) const;
  mlx::core::array operator()(const mlx::core::array& x, const mlx::core::array& w,
                              const mlx::core::array& bias) const;

 private:
  struct State;
  class Op;
  class FfnOp;
  std::shared_ptr<State> state_;
};
#else
struct CpuProjection {
  mlx::core::array operator()(const mlx::core::array& x, const mlx::core::array& w) const {
    return mlx::core::matmul(x, w);
  }
  mlx::core::array operator()(const mlx::core::array& x, const mlx::core::array& w,
                              const mlx::core::array& bias) const {
    return mlx::core::addmm(bias, x, w);
  }
};
#endif
}  // namespace fornace_voice
