// mmap-backed .safetensors reader.
//
// mx::load_safetensors copies every tensor out of the file. For this checkpoint
// that is 2.2 GB of the 2.96 GB pack read and written again at engine creation,
// which measured ~100 ms of the CLI's cold start - for data that is only ever
// read. mx::array(void*, shape, dtype, deleter) wraps a pointer without copying,
// so mapping the file once and pointing the tensors into the mapping removes the
// whole copy (and 1.6 GB of resident duplicates). test_llm compares tensors read
// through the mapping against mx::load_safetensors; they are bit-identical. What
// MLX still copies is the head and tail page of a tensor whose address is not
// page-aligned, when it uploads to the GPU: a few KB, not gigabytes.
//
// The file is mapped PROT_READ: nothing in the engine writes into a weight, and a
// read-only mapping turns an accidental write into an immediate fault instead of
// silent corruption of live state.

#include "model/weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "common/json.h"

namespace fornace_voice {
namespace {

size_t dtype_bytes(const std::string& name) {
  if (name == "F64" || name == "I64" || name == "U64") return 8;
  if (name == "F32" || name == "I32" || name == "U32") return 4;
  if (name == "F16" || name == "BF16" || name == "I16" || name == "U16") return 2;
  return 1;
}

mx::Dtype to_dtype(const std::string& name) {
  if (name == "BF16") return mx::bfloat16;
  if (name == "F16") return mx::float16;
  if (name == "F32") return mx::float32;
  if (name == "I32") return mx::int32;
  if (name == "I64") return mx::int64;
  if (name == "U32") return mx::uint32;
  if (name == "I8") return mx::int8;
  if (name == "U8" || name == "BOOL") return mx::uint8;
  throw std::runtime_error("safetensors: unsupported dtype '" + name + "'");
}

// safetensors stores its header and its payload little-endian, and the tensors are
// wrapped in place, so the host must agree with the format.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "safetensors mapping assumes a little-endian host");

}  // namespace

WeightStore map_safetensors(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("safetensors: cannot open " + path + ": " + std::strerror(errno));
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 16) {
    close(fd);
    throw std::runtime_error("safetensors: cannot stat " + path);
  }
  const size_t size = static_cast<size_t>(st.st_size);
  // MAP_SHARED, not MAP_PRIVATE: the mapping is read-only and never written, and
  // MAP_PRIVATE on a 3 GB file costs 7-14 ms of copy-on-write bookkeeping while
  // MAP_SHARED maps it in under 0.1 ms (measured on M5 Max / APFS).
  void* base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  if (base == MAP_FAILED) {
    throw std::runtime_error("safetensors: cannot map " + path);
  }
  std::shared_ptr<void> mapping(base, [size](void* p) { munmap(p, size); });
  const auto* bytes = static_cast<const char*>(base);

  uint64_t header_len = 0;
  std::memcpy(&header_len, bytes, sizeof(header_len));
  if (header_len == 0 || header_len > size - 8) {
    throw std::runtime_error("safetensors: bad header length in " + path);
  }
  const char* data = bytes + 8 + header_len;

  std::string err;
  Json::Ptr root = Json::parse(std::string(bytes + 8, header_len), err);
  if (!root || !root->is_obj()) {
    throw std::runtime_error("safetensors: cannot parse the header of " + path + ": " + err);
  }

  WeightStore store;
  store.mapping = mapping;
  store.tensors.reserve(root->obj.size());
  for (const auto& kv : root->obj) {
    if (kv.first == "__metadata__") continue;
    const Json& t = *kv.second;
    const Json& dtype = t["dtype"];
    const Json& shape = t["shape"];
    const Json& offs = t["data_offsets"];
    if (!dtype.is_str() || !shape.is_arr() || !offs.is_arr() || offs.arr.size() != 2) {
      throw std::runtime_error("safetensors: malformed entry '" + kv.first + "' in " + path);
    }
    // Reject an unsupported dtype before it sizes anything.
    const mx::Dtype element_dtype = to_dtype(dtype.str);
    const size_t elem = dtype_bytes(dtype.str);
    const size_t data_bytes = size - 8 - header_len;
    mx::Shape dims;
    dims.reserve(shape.arr.size());
    size_t count = 1;
    for (const auto& d : shape.arr) {
      const int64_t v = d->int_value();
      if (v < 0 || v > INT32_MAX) {
        throw std::runtime_error("safetensors: bad shape for '" + kv.first + "' in " + path);
      }
      // Bounded by the payload before it is multiplied, so neither count nor the
      // element byte count below can wrap on a corrupt header.
      if (v > 0 && count > data_bytes / elem) {
        throw std::runtime_error("safetensors: shape of '" + kv.first + "' overflows " + path);
      }
      dims.push_back(static_cast<int>(v));
      count *= static_cast<size_t>(v);
    }
    const int64_t begin = offs.arr[0]->int_value();
    const int64_t end = offs.arr[1]->int_value();
    if (begin < 0 || end < begin) {
      throw std::runtime_error("safetensors: bad offsets for '" + kv.first + "' in " + path);
    }
    const size_t expect = count * elem;
    if (static_cast<size_t>(end - begin) != expect) {
      throw std::runtime_error("safetensors: '" + kv.first + "' is " +
                               std::to_string(end - begin) + " bytes, expected " +
                               std::to_string(expect) + " in " + path);
    }
    if (static_cast<size_t>(end) > data_bytes) {
      throw std::runtime_error("safetensors: '" + kv.first + "' runs past " + path);
    }
    char* p = const_cast<char*>(data) + begin;
    if ((reinterpret_cast<uintptr_t>(p) % elem) != 0) {
      throw std::runtime_error("safetensors: '" + kv.first + "' is not element aligned in " + path);
    }
    store.tensors.emplace(
        kv.first,
        mx::array(p, std::move(dims), element_dtype, [keep = store.mapping](void*) {}));
  }
  return store;
}

}  // namespace fornace_voice
