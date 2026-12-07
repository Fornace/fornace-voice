// Pre-norm DiT block shared by the flow-matching DiT (flowloss.cfm.model.) and
// the latent aggregator (linear_proj_audio.) of Fornace Voice: RMSNorm + RoPE
// attention, RMSNorm + tanh-GELU MLP (fornace_voice/models/flow.py).
#pragma once

#include <mlx/mlx.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/quant_sdot.h"
#include "model/sme_dispatch.h"
#endif
#include "model/weights.h"

namespace mx = mlx::core;

namespace fornace_voice {

inline constexpr int kDitHidden = 1024;
inline constexpr int kDitDepth = 8;

// All matrices are [in, out]; QKV is fused to [in, 3 * hidden].
struct DitBlockWeights {
  // Exact FP32 promotions reused when addmm already promotes its inputs.
  std::vector<mx::array> promoted;  // qkv, out, ff0, ff2
  std::vector<mx::array> ordered_weights; // CPU only: immutable [N/16,K,16] BF16
  mx::array rope_cos = mx::array(0.0f);       // CPU only (block 0): [3, 32] FP32
  mx::array rope_sin = mx::array(0.0f);       // CPU only (block 0): [3, 32] FP32
  mx::array rope_cos_bf16 = mx::array(0.0f);  // CPU only (block 0): [3, 32] BF16
  mx::array rope_sin_bf16 = mx::array(0.0f);  // CPU only (block 0): [3, 32] BF16
  mx::array norm1_w_f32 = mx::array(0.0f);    // CPU only: [1024] FP32
  mx::array norm2_w_f32 = mx::array(0.0f);    // CPU only: [1024] FP32
  mx::array norm1_w = mx::array(0.0f);
  mx::array norm2_w = mx::array(0.0f);
  mx::array qkv_w = mx::array(0.0f);  // [1024, 3072]
  mx::array qkv_b = mx::array(0.0f);  // [3072]
  mx::array out_w = mx::array(0.0f);  // [1024, 1024]
  mx::array out_b = mx::array(0.0f);  // [1024]
  mx::array ff0_w = mx::array(0.0f);  // [1024, 4096]
  mx::array ff0_b = mx::array(0.0f);  // [4096]
  mx::array ff2_w = mx::array(0.0f);  // [4096, 1024]
  mx::array ff2_b = mx::array(0.0f);  // [1024]
#ifdef FORNACE_VOICE_CPU_ONLY
  std::shared_ptr<std::array<qdot::Q8Matrix, 4>> q8_weights;
  std::shared_ptr<std::array<qdot::Q4Matrix, 2>> q4_ffn_weights;
  std::shared_ptr<std::array<sme_bf16::SmeInt8Matrix, 4>> sme_weights;
#endif
};

// weights[key] in `dtype`, transposed to [in, out] when `transpose`.
mx::array dit_weight(const WeightMap& w, const std::string& key, bool transpose, mx::Dtype dtype);
// `<prefix>blocks.<i>.*` for the kDitDepth blocks.
std::vector<DitBlockWeights> load_dit_blocks(const WeightMap& w, const std::string& prefix,
                                             mx::Dtype dtype);
// Every array of `blocks`, for one materialising eval.
void append_block_arrays(const std::vector<DitBlockWeights>& blocks, std::vector<mx::array>& out);

mx::array dit_linear(const mx::array& x, const mx::array& w, const mx::array& b);
// flow.py RMSNorm (float32 variance, scaled in the input dtype), the reference
// form of the float32 path; the fused path uses mx::fast::rms_norm.
mx::array dit_rms_norm(const mx::array& x, const mx::array& w);
// One block [B, T, 1024] -> [B, T, 1024]. float32 mirrors flow.py bit for bit;
// other dtypes run fused kernels.
mx::array dit_block(const mx::array& x, const DitBlockWeights& bw, mx::Dtype dtype, int live_row=-1);
// Contiguous stack of blocks; on CPU with SME2-64, fuses consecutive FP32
// B=1, T in {2,3} blocks into one dispatch with shared activation workspace.
mx::array dit_block_stack(const mx::array& x, const std::vector<DitBlockWeights>& blocks,
                          mx::Dtype dtype, int last_live_row = -1, bool compiled = false);

}  // namespace fornace_voice
