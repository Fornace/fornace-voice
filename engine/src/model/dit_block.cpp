#include "model/dit_block.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/cpu_caps.h"
namespace fornace_voice {
bool has_ordered_sme64();
mlx::core::array vendor_sgemm(const mlx::core::array&, const mlx::core::array&,
                              const mlx::core::array&);
mlx::core::array dit_block_stack_cpu(const mlx::core::array& x,
                                     const std::vector<DitBlockWeights>& blocks,
                                     size_t first_block, const mlx::core::array& rope_cos,
                                     const mlx::core::array& rope_sin,
                                     const mlx::core::array& rope_cos_bf16,
                                     const mlx::core::array& rope_sin_bf16, int last_live_row,
                                     bool compiled);
}  // namespace fornace_voice
#endif

#include <mlx/fast.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace fornace_voice {
namespace {

constexpr int kDitHeads = 16;
constexpr int kDitHeadDim = 64;
constexpr double kPi = 3.14159265358979323846;
const float kGeluScale = static_cast<float>(std::sqrt(2.0 / kPi));  // sqrt(2/pi)
constexpr float kRopeBase = 10000.0f;
constexpr float kRmsEps = 1e-6f;
constexpr float kAttnScale = 0.125f;  // 1 / sqrt(head_dim 64)

// nn.GELU(approx="tanh") == mlx.nn.gelu_approx:
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
mx::array gelu_tanh(const mx::array& x) {
  auto x3 = x * x * x;
  return (0.5f * x) * (1.0f + mx::tanh(kGeluScale * (x + 0.044715f * x3)));
}

// x_transformers interleaved RoPE exactly as ops/rope.py apply_xt_rope: adjacent
// pairs (r=2), base 10000, scale 1. mx::fast::rope agrees only to ~1e-6 and that
// difference amplifies through the DiT stack.
mx::array rope(const mx::array& x) {
  const int B = x.shape(0);
  const int H = x.shape(1);
  const int T = x.shape(2);
  const int D = x.shape(3);
  const int half = D / 2;

  auto idx = mx::arange(0, D, 2, mx::float32);
  auto inv_freq = 1.0f / mx::power(mx::array(kRopeBase), idx / static_cast<float>(D));
  auto pos = mx::astype(mx::arange(T), mx::float32);
  auto freqs = mx::multiply(mx::expand_dims(pos, 1), mx::expand_dims(inv_freq, 0));  // [T, D/2]
  auto angles = mx::reshape(mx::stack({freqs, freqs}, -1), {T, D});
  auto cos = mx::expand_dims(mx::expand_dims(mx::cos(angles), 0), 0);  // [1, 1, T, D]
  auto sin = mx::expand_dims(mx::expand_dims(mx::sin(angles), 0), 0);

  auto pairs = mx::reshape(x, {B, H, T, half, 2});
  auto even = mx::slice(pairs, {0, 0, 0, 0, 0}, {B, H, T, half, 1});
  auto odd = mx::slice(pairs, {0, 0, 0, 0, 1}, {B, H, T, half, 2});
  auto rotated = mx::reshape(mx::concatenate({mx::negative(odd), even}, 4), {B, H, T, D});
  return x * cos + rotated * sin;
}

}  // namespace

mx::array dit_weight(const WeightMap& w, const std::string& key, bool transpose, mx::Dtype dtype) {
  const auto it = w.find(key);
  if (it == w.end()) throw std::runtime_error("DiT: missing weight '" + key + "'");
  const mx::array value = owned_weight_as(it->second, dtype);
  return transpose ? mx::transpose(value, {1, 0}) : value;
}

std::vector<DitBlockWeights> load_dit_blocks(const WeightMap& w, const std::string& prefix,
                                             mx::Dtype dtype) {
  std::vector<DitBlockWeights> blocks;
  blocks.reserve(kDitDepth);
  for (int i = 0; i < kDitDepth; ++i) {
    const std::string p = prefix + "blocks." + std::to_string(i) + ".";
    DitBlockWeights bw;
    bw.norm1_w = dit_weight(w, p + "norm1.weight", false, dtype);
    bw.norm2_w = dit_weight(w, p + "norm2.weight", false, dtype);
    auto q = dit_weight(w, p + "attn.to_q.weight", false, dtype);  // [hidden, hidden]
    auto k = dit_weight(w, p + "attn.to_k.weight", false, dtype);
    auto v = dit_weight(w, p + "attn.to_v.weight", false, dtype);
    bw.qkv_w = mx::transpose(mx::concatenate({q, k, v}, 0), {1, 0});  // [1024, 3072]
    bw.qkv_b = mx::concatenate({dit_weight(w, p + "attn.to_q.bias", false, dtype),
                                dit_weight(w, p + "attn.to_k.bias", false, dtype),
                                dit_weight(w, p + "attn.to_v.bias", false, dtype)},
                               0);
    bw.out_w = dit_weight(w, p + "attn.to_out.0.weight", true, dtype);
    bw.out_b = dit_weight(w, p + "attn.to_out.0.bias", false, dtype);
    bw.ff0_w = dit_weight(w, p + "mlp.ff.0.0.weight", true, dtype);
    bw.ff0_b = dit_weight(w, p + "mlp.ff.0.0.bias", false, dtype);
    bw.ff2_w = dit_weight(w, p + "mlp.ff.2.weight", true, dtype);
    bw.ff2_b = dit_weight(w, p + "mlp.ff.2.bias", false, dtype);
    if (dtype == mx::bfloat16 && mx::default_device() == mx::Device::cpu) {
#ifdef FORNACE_VOICE_CPU_ONLY
      const bool q8_on = []() {
        const char* env = std::getenv("FORNACE_VOICE_CPU_Q8");
        return (!env || !*env) ? true : (std::atoi(env) != 0);
      }();
      if (q8_on) {
        mx::eval({bw.qkv_w, bw.out_w, bw.ff0_w, bw.ff2_w});
        const bool dit_sme = []() {
          if (!cpu_caps::has_sme2()) return false;
          const char* e = std::getenv("FORNACE_VOICE_DIT_SME");
          return (e && *e && std::atoi(e) != 0);
        }();
        if (dit_sme) {
          bw.sme_weights = std::make_shared<std::array<sme_bf16::SmeInt8Matrix, 4>>();
          (*bw.sme_weights)[0].pack_parallel(bw.qkv_w, bw.qkv_w.shape(0), bw.qkv_w.shape(1));
          (*bw.sme_weights)[1].pack_parallel(bw.out_w, bw.out_w.shape(0), bw.out_w.shape(1));
          (*bw.sme_weights)[2].pack_parallel(bw.ff0_w, bw.ff0_w.shape(0), bw.ff0_w.shape(1));
          (*bw.sme_weights)[3].pack_parallel(bw.ff2_w, bw.ff2_w.shape(0), bw.ff2_w.shape(1));
        }
        bw.q8_weights = std::make_shared<std::array<qdot::Q8Matrix, 4>>();
        (*bw.q8_weights)[0].pack_from_mx_kn(bw.qkv_w);
        (*bw.q8_weights)[1].pack_from_mx_kn(bw.out_w);
        const bool dit_ffn_q4 = []() {
          const char* e = std::getenv("FORNACE_VOICE_DIT_FFN_Q4");
          return (e && *e && std::atoi(e) != 0);
        }();
        if (dit_ffn_q4) {
          bw.q4_ffn_weights = std::make_shared<std::array<qdot::Q4Matrix, 2>>();
          (*bw.q4_ffn_weights)[0].pack_from_mx_kn(bw.ff0_w);
          (*bw.q4_ffn_weights)[1].pack_from_mx_kn(bw.ff2_w);
        } else {
          (*bw.q8_weights)[2].pack_from_mx_kn(bw.ff0_w);
          (*bw.q8_weights)[3].pack_from_mx_kn(bw.ff2_w);
        }
        // Keep minimal placeholder ordered_weights so existing size==4 checks stay valid.
        for (int s = 0; s < 4; ++s) bw.ordered_weights.push_back(mx::array(0.0f, mx::bfloat16));
      } else {
        for (const auto& w : {bw.qkv_w, bw.out_w, bw.ff0_w, bw.ff2_w}) {
          auto nk = mx::transpose(w);
          auto t = mx::reshape(nk, {w.shape(1) / 16, 16, w.shape(0)});
          bw.ordered_weights.push_back(mx::contiguous(mx::transpose(t, {0, 2, 1})));
        }
      }
      bw.norm1_w_f32 = mx::contiguous(mx::astype(bw.norm1_w, mx::float32));
      bw.norm2_w_f32 = mx::contiguous(mx::astype(bw.norm2_w, mx::float32));
      if (i == 0) {
        auto positions = mx::arange(3, mx::float32);
        auto inv_freqs = mx::exp(mx::multiply(
            mx::arange(0, -(kDitHeadDim / 2), -1, mx::float32),
            mx::array(std::log(kRopeBase) / static_cast<float>(kDitHeadDim / 2), mx::float32)));
        auto theta = mx::multiply(mx::expand_dims(positions, -1), inv_freqs);
        bw.rope_cos = mx::contiguous(mx::cos(theta));
        bw.rope_sin = mx::contiguous(mx::sin(theta));
        bw.rope_cos_bf16 = mx::contiguous(mx::astype(bw.rope_cos, mx::bfloat16));
        bw.rope_sin_bf16 = mx::contiguous(mx::astype(bw.rope_sin, mx::bfloat16));
      }
      for (const auto& bias : {bw.qkv_b, bw.out_b, bw.ff0_b, bw.ff2_b})
        bw.promoted.push_back(mx::contiguous(mx::astype(bias, mx::float32)));
#else
      for (const auto& weight : {bw.qkv_w, bw.out_w, bw.ff0_w, bw.ff2_w})
        bw.promoted.push_back(mx::astype(weight, mx::float32));
      for (const auto& bias : {bw.qkv_b, bw.out_b, bw.ff0_b, bw.ff2_b})
        bw.promoted.push_back(mx::astype(bias, mx::float32));
#endif
    }
    blocks.push_back(std::move(bw));
  }
  return blocks;
}

void append_block_arrays(const std::vector<DitBlockWeights>& blocks, std::vector<mx::array>& out) {
  for (const auto& bw : blocks) {
    out.insert(out.end(), bw.promoted.begin(), bw.promoted.end());
    out.insert(out.end(), bw.ordered_weights.begin(), bw.ordered_weights.end());
    if (bw.rope_cos.size() > 1) out.push_back(bw.rope_cos);
    if (bw.rope_sin.size() > 1) out.push_back(bw.rope_sin);
    if (bw.rope_cos_bf16.size() > 1) out.push_back(bw.rope_cos_bf16);
    if (bw.rope_sin_bf16.size() > 1) out.push_back(bw.rope_sin_bf16);
    if (bw.norm1_w_f32.size() > 1) out.push_back(bw.norm1_w_f32);
    if (bw.norm2_w_f32.size() > 1) out.push_back(bw.norm2_w_f32);
    out.insert(out.end(), {bw.norm1_w, bw.norm2_w, bw.qkv_w, bw.qkv_b, bw.out_w, bw.out_b,
                           bw.ff0_w, bw.ff0_b, bw.ff2_w, bw.ff2_b});
  }
}

mx::array dit_linear(const mx::array& x, const mx::array& w, const mx::array& b) {
  return mx::add(mx::matmul(x, w), b);
}

// Mirrors the reference exactly; mx::fast::rms_norm differs by ~1 ulp and that
// drifts through the 8-block stack.
mx::array dit_rms_norm(const mx::array& x, const mx::array& w) {
  auto x32 = mx::astype(x, mx::float32);
  auto variance = mx::mean(x32 * x32, /*axis=*/-1, /*keepdims=*/true);
  auto normed = x32 * mx::rsqrt(variance + kRmsEps);
  return w * mx::astype(normed, x.dtype());
}

mx::array dit_block(const mx::array& x, const DitBlockWeights& bw, mx::Dtype dtype, int live_row) {
  const int B = x.shape(0);
  const int T = x.shape(1);
  auto heads = [&](const mx::array& qkv, int offset) {
    auto part = mx::slice(qkv, {0, 0, offset}, {B, T, offset + kDitHidden});
    return mx::transpose(mx::reshape(part, {B, T, kDitHeads, kDitHeadDim}), {0, 2, 1, 3});
  };

  if (dtype != mx::float32) {
    // Plain arithmetic on purpose: FlowDiT and the aggregator run inside their
    // own mx::compile, and a nested mx::compile of the GELU would put an opaque
    // kernel in the middle of the fused chain instead of letting the outer graph
    // fuse the whole MLP tail into one dispatch.
    auto linear = [&](int slot, const mx::array& b, const mx::array& input, const mx::array& w) {
#ifdef FORNACE_VOICE_CPU_ONLY
      if (!bw.promoted.empty() && input.dtype() == mx::float32) {
        auto rows=input.size()/input.shape(-1);
        bool packed=!bw.ordered_weights.empty() && (rows>=1 && rows<=3);
        return vendor_sgemm(input, packed ? bw.ordered_weights[slot] : w, bw.promoted[slot]);
      }
#endif
      const auto& rhs = !bw.promoted.empty() && input.dtype() == mx::float32 ? bw.promoted[slot] : w;
      return mx::addmm(b, input, rhs);
    };
    auto qkv = linear(0, bw.qkv_b, mx::fast::rms_norm(x, bw.norm1_w, kRmsEps), bw.qkv_w);
    auto q = mx::fast::rope(heads(qkv, 0), kDitHeadDim, /*traditional=*/true, kRopeBase, 1.0f, 0);
    auto k = mx::fast::rope(heads(qkv, kDitHidden), kDitHeadDim, /*traditional=*/true, kRopeBase, 1.0f, 0);
    auto v = heads(qkv, 2 * kDitHidden);
    auto attn = mx::fast::scaled_dot_product_attention(q, k, v, kAttnScale);
    attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, T, kDitHidden});
    const bool prune=(live_row>=0 && live_row<T && B==1 && x.dtype()==mx::float32 && !bw.ordered_weights.empty());
    auto row=[&](const mx::array& a){return prune? mx::slice(a,{0,live_row,0},{B,live_row+1,kDitHidden}):a;};
    auto h = row(x) + linear(1, bw.out_b, row(attn), bw.out_w);

    auto ff_in = linear(2, bw.ff0_b, mx::fast::rms_norm(h, bw.norm2_w, kRmsEps), bw.ff0_w);
    auto mlp = linear(3, bw.ff2_b, gelu_tanh(ff_in), bw.ff2_w);
    // The following readout keeps its original M, including the target row index.
    return prune ? mx::contiguous(mx::broadcast_to(h+mlp,{B,T,kDitHidden})) : h+mlp;
  }

  auto qkv = dit_linear(dit_rms_norm(x, bw.norm1_w), bw.qkv_w, bw.qkv_b);  // [B, T, 3 * hidden]
  auto q = rope(heads(qkv, 0));
  auto k = rope(heads(qkv, kDitHidden));
  auto v = heads(qkv, 2 * kDitHidden);
  auto attn = mx::fast::scaled_dot_product_attention(q, k, v, kAttnScale);
  attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, T, kDitHidden});
  auto h = x + dit_linear(attn, bw.out_w, bw.out_b);

  auto mlp = dit_linear(gelu_tanh(dit_linear(dit_rms_norm(h, bw.norm2_w), bw.ff0_w, bw.ff0_b)),
                        bw.ff2_w, bw.ff2_b);
  return h + mlp;
}

mx::array dit_block_stack(const mx::array& x, const std::vector<DitBlockWeights>& blocks,
                          mx::Dtype dtype, int last_live_row, bool /*compiled*/) {
  mx::array cur = x;
  const size_t nblocks = blocks.size();
#ifdef FORNACE_VOICE_CPU_ONLY
  const bool cpu_eligible =
      (dtype == mx::bfloat16) && !blocks.empty() && (nblocks <= kDitDepth) &&
      (mx::default_device() == mx::Device::cpu) &&
      (cur.ndim() == 3) && ((cur.shape(0) == 1) || (cur.shape(0) >= 2 && cur.shape(0) <= 4 && blocks[0].q8_weights != nullptr)) && (cur.shape(1) == 2 || cur.shape(1) == 3) &&
      (cur.shape(2) == kDitHidden);
#endif
  for (size_t i = 0; i < nblocks; ++i) {
#ifdef FORNACE_VOICE_CPU_ONLY
    const bool bf16_entry = (cur.dtype() == mx::bfloat16) && (i == 0) && (nblocks >= 2);
    if (cpu_eligible && (cur.dtype() == mx::float32 || bf16_entry)) {
      bool ready = true;
      for (size_t j = i; j < nblocks; ++j) {
        if (blocks[j].ordered_weights.size() != 4 || blocks[j].promoted.size() != 4 ||
            blocks[j].norm1_w.dtype() != mx::bfloat16 ||
            blocks[j].norm2_w.dtype() != mx::bfloat16 ||
            blocks[j].norm1_w_f32.size() != kDitHidden ||
            blocks[j].norm2_w_f32.size() != kDitHidden) {
          ready = false;
          break;
        }
      }
      if (ready) {
        mx::array rcos = blocks[0].rope_cos;
        mx::array rsin = blocks[0].rope_sin;
        mx::array rcos_bf16 = blocks[0].rope_cos_bf16;
        mx::array rsin_bf16 = blocks[0].rope_sin_bf16;
        if (rcos.size() != 3 * (kDitHeadDim / 2) || rsin.size() != 3 * (kDitHeadDim / 2)) {
          auto positions = mx::arange(3, mx::float32);
          auto inv_freqs = mx::exp(mx::multiply(
              mx::arange(0, -(kDitHeadDim / 2), -1, mx::float32),
              mx::array(std::log(kRopeBase) / static_cast<float>(kDitHeadDim / 2), mx::float32)));
          auto theta = mx::multiply(mx::expand_dims(positions, -1), inv_freqs);
          rcos = mx::contiguous(mx::cos(theta));
          rsin = mx::contiguous(mx::sin(theta));
          rcos_bf16 = mx::contiguous(mx::astype(rcos, mx::bfloat16));
          rsin_bf16 = mx::contiguous(mx::astype(rsin, mx::bfloat16));
        }
        return dit_block_stack_cpu(cur, blocks, i, rcos, rsin, rcos_bf16, rsin_bf16,
                                   last_live_row, compiled);
      }
    }
#endif
    cur = dit_block(cur, blocks[i], dtype, (i + 1 == nblocks) ? last_live_row : -1);
  }
  return cur;
}

}  // namespace fornace_voice
