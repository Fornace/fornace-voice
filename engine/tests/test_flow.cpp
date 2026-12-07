// Aggregator (linear_proj_audio) parity against the MLX reference probes
// ($FORNACE_VOICE_ORACLE, float32): sampled0 -> agg0.
//
// The probes' sampled0 was produced with a CFG combination that differs from
// official fm/CFM.py (pred + (pred - null_pred) * cfg, which the engine
// implements), so the flow sampler itself is not compared against it; sampled0
// is only used as the aggregator's input.

#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "check.h"
#include "model/aggregator.h"
#include "model/weights.h"

namespace {

constexpr float kTol = 1e-4f;

mx::array oracle_get(const std::unordered_map<std::string, mx::array>& w, const std::string& key) {
  auto it = w.find(key);
  if (it == w.end()) throw std::runtime_error("oracle missing tensor '" + key + "'");
  return mx::astype(it->second, mx::float32);
}

}  // namespace

int main() {
  try {
    const std::string model_dir = test::model_dir();
    auto loaded = mx::load_safetensors(test::oracle());
    const auto& oracle = loaded.first;

    fornace_voice::LatentAggregator aggregator;
    aggregator.load(fornace_voice::load_model_weights(model_dir), mx::float32);
    std::printf("model: %s (dtype float32)\n", model_dir.c_str());

    const mx::array want_sample = oracle_get(oracle, "sampled0");
    const mx::array want_agg = oracle_get(oracle, "agg0");
    const mx::array got = aggregator.aggregate(want_sample);
    mx::eval(got);
    const bool shape_ok = got.shape() == want_agg.shape();
    const float diff =
        shape_ok ? mx::max(mx::abs(mx::astype(got, mx::float32) - want_agg)).item<float>() : -1.0f;
    std::printf("aggregate(sampled0) max_abs_diff=%.3e  ref_max=%.3e\n", diff,
                mx::max(mx::abs(want_agg)).item<float>());
    test::check(shape_ok && diff < kTol, "aggregate(sampled0) matches agg0 (< 1e-4)");
    return test::summary();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_flow: %s\n", e.what());
    return 2;
  }
}
