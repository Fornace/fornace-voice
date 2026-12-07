// Checkpoint access shared by every model component.
#pragma once

#include <mlx/allocator.h>
#include <mlx/mlx.h>

#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mx = mlx::core;

namespace fornace_voice {

using WeightMap = std::unordered_map<std::string, mx::array>;

// A read-only memory map of a .safetensors checkpoint. Tensor arrays are views
// into it, so making the weights resident costs no copy at all (see .cpp); the
// mapping stays alive for as long as any tensor taken from it.
struct WeightStore {
  std::shared_ptr<void> mapping;  // mmap the tensors point into
  WeightMap tensors;
};

// Maps <dir>. Throws std::runtime_error when the file is missing, malformed or
// holds a dtype or shape the engine does not use.
WeightStore map_safetensors(const std::string& path);

// <model_dir>/model.safetensors. A tensor is read from disk when it is first
// evaluated, so a component only pays for the weights it takes. Parsing the
// header costs ~2 ms, so callers that build several components share one map.
inline WeightMap load_model_weights(const std::string& model_dir) {
  return map_safetensors(model_dir + "/model.safetensors").tensors;
}

// Copy a checkpoint tensor out of its read-only file mmap into an MLX-owned
// MetalAllocator buffer so mx::set_wired_limit pins it in MTL::ResidencySet
// and munmap releases model.safetensors as soon as WeightMap leaves scope.
// Note: mx::copy(a) in MLX shares the underlying buffer on contiguous arrays
// and does NOT detach from the mmap; allocator::malloc + memcpy allocates a
// true MLX-owned buffer (wired when wired_limit > 0) with zero GPU round-trip.
inline mx::array owned_weight_as(const mx::array& a, mx::Dtype dt) {
  if (a.dtype() != dt) return mx::astype(a, dt);
  // The mapped array retains its mapping. The CPU needs no Metal residency copy.
  if (mx::default_device() == mx::Device::cpu) return a;
  if (!a.is_available()) mx::eval(a);
  const mx::array src = a.flags().row_contiguous ? a : mx::contiguous(a);
  if (!src.is_available()) mx::eval(src);
  const size_t nbytes = src.nbytes();
  auto data = mx::allocator::malloc(nbytes);
  if (nbytes > 0) {
    std::memcpy(data.buffer().raw_ptr(), src.data<void>(), nbytes);
  }
  return mx::array(std::move(data), src.shape(), src.dtype());
}

// Every component load takes an optional `pending` list. Given one, the
// component appends its compute-dtype copies to it instead of paying its own
// mx::eval; fv_engine_create then materialises the whole engine with a single
// command buffer, which is ~13 GPU round trips cheaper than the per-component
// evals. Without one, the component materialises itself as before.
inline void materialize(std::vector<mx::array>& arrays, std::vector<mx::array>* pending) {
  if (pending != nullptr) {
    pending->insert(pending->end(), arrays.begin(), arrays.end());
    arrays.clear();
  } else if (!arrays.empty()) {
    mx::eval(arrays);
    arrays.clear();
  }
}

}  // namespace fornace_voice
