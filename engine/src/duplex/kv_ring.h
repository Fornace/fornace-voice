// Rolling KV ring with pinned attention sinks for the duplex trunk.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <vector>

#include "model/lm_trunk.h"

namespace mx = mlx::core;

namespace fornace_voice {

// Keeps a KVCache inside `capacity` tokens by pinning the first `n_sinks`
// (persona/voice) tokens and sliding the tail. Keys carry their RoPE phase, so
// rebasing the tail is only exact when the retained tail keys are re-rotated by
// -drop (drop = dropped middle tokens): R(p*f) followed by R(-drop*f) equals
// R((p-drop)*f). maybe_compact applies that rotation, which leaves the
// compacted cache with contiguous, monotonic RoPE positions 0 .. offset-1
// (sinks at 0..n_sinks-1, tail at n_sinks..offset-1).
class DuplexKvRing {
 public:
  void configure(int capacity, int n_sinks, int headroom);
  // Called right after the sink prefill: snapshots the pins for verification.
  void bind(const KVCache& cache);
  // Compacts in place when the next tick would overflow. Returns true if it ran.
  bool maybe_compact(KVCache& cache);

  int sinks() const { return n_sinks_; }
  int offset() const { return offset_; }
  int compactions() const { return compactions_; }
  int64_t evicted_tokens() const { return evicted_; }
  // Bitwise check that the pinned sinks survived every compaction.
  bool sinks_intact(const KVCache& cache) const;

 private:
  int capacity_ = 8192;
  int n_sinks_ = 4;
  int headroom_ = 8;
  int offset_ = 0;
  int compactions_ = 0;
  int64_t evicted_ = 0;
  bool bound_ = false;
  std::vector<mx::array> sink_keys_;
  std::vector<mx::array> sink_values_;
};

}  // namespace fornace_voice
