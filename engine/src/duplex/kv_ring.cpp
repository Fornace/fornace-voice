#include "duplex/kv_ring.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fornace_voice {
namespace {

// ---------------------------------------------------------------------------
// Rotary phase rebasing
// ---------------------------------------------------------------------------

// Lm trunk rotary base (lm_trunk.cpp: kRopeTheta); the head dimension is
// derived from the key tensor, which is always [B, H, T, 64] here.
constexpr double kRopeTheta = 1000000.0;

// Rotates every position of `x` ([B, H, T, D]) by the *same* angle
// shift * freq_i with freq_i = theta^(-2i/D): x -> R(shift * f) x, accumulated
// in float32 and cast back to the input dtype. This is the Lm / HF "rotate
// half" convention (mx::fast::rope with traditional = false) that
// LmBackbone bakes into the cached keys.
//
// A single mx::fast::rope call cannot express this on a multi-token slice: its
// offset is per tensor, so token i would receive position offset + i instead of
// the same shift for every token. The rotation matrix is therefore built here.
mx::array rope_shift_uniform(const mx::array& x, int shift) {
  if (shift == 0) return x;
  const int D = x.shape(3);
  const int half = D / 2;
  std::vector<float> cosv(static_cast<size_t>(D));
  std::vector<float> sinv(static_cast<size_t>(D));
  for (int i = 0; i < half; ++i) {
    const double freq = std::pow(kRopeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(D));
    const double angle = static_cast<double>(shift) * freq;
    const float c = static_cast<float>(std::cos(angle));
    const float s = static_cast<float>(std::sin(angle));
    cosv[static_cast<size_t>(i)] = c;
    cosv[static_cast<size_t>(i + half)] = c;
    sinv[static_cast<size_t>(i)] = s;
    sinv[static_cast<size_t>(i + half)] = s;
  }
  mx::array xf = mx::astype(x, mx::float32);
  const int b = xf.shape(0), h = xf.shape(1), t = xf.shape(2);
  mx::array cos = mx::array(cosv.data(), {1, 1, 1, D}, mx::float32);
  mx::array sin = mx::array(sinv.data(), {1, 1, 1, D}, mx::float32);
  mx::array lo = mx::slice(xf, {0, 0, 0, 0}, {b, h, t, half});
  mx::array hi = mx::slice(xf, {0, 0, 0, half}, {b, h, t, D});
  mx::array rot_half = mx::concatenate({mx::negative(hi), lo}, 3);  // rotate-half
  mx::array out = mx::add(mx::multiply(xf, cos), mx::multiply(rot_half, sin));
  return mx::astype(out, x.dtype());
}

float scalar(const mx::array& a) {
  mx::array f = mx::astype(mx::reshape(a, {1}), mx::float32);
  f.eval();
  return f.data<float>()[0];
}

}  // namespace

void DuplexKvRing::configure(int capacity, int n_sinks, int headroom) {
  if (capacity < n_sinks + headroom + 1) {
    throw std::invalid_argument("DuplexKvRing: capacity must exceed sinks + headroom");
  }
  capacity_ = capacity;
  n_sinks_ = n_sinks;
  headroom_ = headroom;
  offset_ = 0;
  compactions_ = 0;
  evicted_ = 0;
  bound_ = false;
  sink_keys_.clear();
  sink_values_.clear();
}

void DuplexKvRing::bind(const KVCache& cache) {
  if (cache.keys.size() != cache.values.size() || cache.keys.empty()) {
    throw std::runtime_error("DuplexKvRing::bind: empty KV cache");
  }
  if (cache.offset < n_sinks_) {
    throw std::runtime_error("DuplexKvRing::bind: prefill produced fewer tokens than the sink count");
  }
  sink_keys_.clear();
  sink_values_.clear();
  for (size_t i = 0; i < cache.keys.size(); ++i) {
    const auto& ks = cache.keys[i];
    const int b = ks.shape(0), h = ks.shape(1), d = ks.shape(3);
    mx::array sk = mx::slice(ks, {0, 0, 0, 0}, {b, h, n_sinks_, d});
    mx::array sv = mx::slice(cache.values[i], {0, 0, 0, 0}, {b, h, n_sinks_, d});
    sk.eval();
    sv.eval();
    sink_keys_.push_back(sk);
    sink_values_.push_back(sv);
  }
  offset_ = cache.offset;
  bound_ = true;
}

bool DuplexKvRing::maybe_compact(KVCache& cache) {
  if (cache.keys.size() != cache.values.size()) {
    throw std::runtime_error("DuplexKvRing: KV cache half-initialised");
  }
  offset_ = cache.offset;
  if (cache.keys.empty()) return false;
  if (cache.offset + headroom_ <= capacity_) return false;

  const int keep = capacity_ - n_sinks_ - headroom_;
  if (keep <= 0) throw std::runtime_error("DuplexKvRing: no room for a tail window");
  if (cache.offset < n_sinks_ + keep) return false;  // not full enough yet

  // Tokens dropped between the sinks and the retained tail. The retained tail
  // keys were written with RoPE phase p = n_sinks + drop + j and land at index
  // n_sinks + j, so each of them needs the rotation R(-drop * freq) applied for
  // the compacted cache to carry contiguous, monotonic positions 0..offset-1.
  //
  // Eviction is batched: dropping only the single token that overflows would
  // re-trigger on the next tick and copy the whole ~100 MB ring every 80 ms
  // forever. `need` is the amount that brings the ring back under `capacity`,
  // `min_batch` is at least a quarter of the live window (capped at 512 tokens,
  // ~128 ticks of 4 tokens), so compaction runs once per batch instead of every
  // tick while still retaining most of the window.
  const int avail = cache.offset - n_sinks_;              // tokens above the sinks
  const int need = cache.offset + headroom_ - capacity_;  // minimum eviction
  const int min_batch = std::min(512, std::max(1, avail / 4));
  const int drop = std::min(avail, std::max(need, min_batch));
  const int retained = cache.offset - drop;  // new offset: sinks + kept tail
  if (retained <= n_sinks_) {
    throw std::runtime_error("DuplexKvRing: batch eviction would leave no tail tokens");
  }

  std::vector<mx::array> pending;
  for (size_t i = 0; i < cache.keys.size(); ++i) {
    auto& ks = cache.keys[i];
    auto& vs = cache.values[i];
    const int b = ks.shape(0), h = ks.shape(1), d = ks.shape(3);
    mx::array sink_k = mx::slice(ks, {0, 0, 0, 0}, {b, h, n_sinks_, d});
    mx::array tail_k = mx::slice(ks, {0, 0, n_sinks_ + drop, 0}, {b, h, cache.offset, d});
    if (drop > 0) tail_k = rope_shift_uniform(tail_k, -drop);
    mx::array sink_v = mx::slice(vs, {0, 0, 0, 0}, {b, h, n_sinks_, d});
    mx::array tail_v = mx::slice(vs, {0, 0, n_sinks_ + drop, 0}, {b, h, cache.offset, d});
    ks = mx::concatenate({sink_k, tail_k}, 2);
    vs = mx::concatenate({sink_v, tail_v}, 2);
    pending.push_back(ks);
    pending.push_back(vs);
  }
  evicted_ += static_cast<int64_t>(drop);
  cache.offset = retained;
  offset_ = cache.offset;
  ++compactions_;
  mx::eval(pending);  // materialise once: the ring copy is ~100 MB at capacity 8192
  return true;
}

bool DuplexKvRing::sinks_intact(const KVCache& cache) const {
  if (!bound_ || cache.keys.size() != sink_keys_.size()) return false;
  for (size_t i = 0; i < cache.keys.size(); ++i) {
    const auto& ks = cache.keys[i];
    const int b = ks.shape(0), h = ks.shape(1), d = ks.shape(3);
    mx::array sk = mx::slice(ks, {0, 0, 0, 0}, {b, h, n_sinks_, d});
    mx::array diff = mx::abs(mx::subtract(mx::astype(sk, mx::float32),
                                          mx::astype(sink_keys_[i], mx::float32)));
    if (scalar(mx::max(diff)) != 0.0f) return false;
    mx::array sv = mx::slice(cache.values[i], {0, 0, 0, 0}, {b, h, n_sinks_, d});
    mx::array vdiff = mx::abs(mx::subtract(mx::astype(sv, mx::float32),
                                           mx::astype(sink_values_[i], mx::float32)));
    if (scalar(mx::max(vdiff)) != 0.0f) return false;
  }
  return true;
}

}  // namespace fornace_voice
