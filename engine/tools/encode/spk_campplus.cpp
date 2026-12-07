#include "spk_campplus.h"

#include <dlfcn.h>
#include <glob.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "onnxruntime/onnxruntime_c_api.h"

namespace fornace_voice {
namespace {

constexpr int kFbankBins = 80;
constexpr int64_t kEmbeddingDim = 192;

const OrtApi* g_api = nullptr;
std::string g_runtime;  // "<version> <path>" of the runtime g_api came from

// Installed runtimes in search order: Homebrew, then the pip onnxruntime
// package of the python.org framework, Homebrew and user Pythons.
std::vector<std::string> installed_runtimes() {
  const char* home = std::getenv("HOME");
  const std::string site = "/site-packages/onnxruntime/capi/libonnxruntime.*.dylib";
  const std::string patterns[] = {
      "/opt/homebrew/opt/onnxruntime/lib/libonnxruntime.dylib",
      "/Library/Frameworks/Python.framework/Versions/*/lib/python3*" + site,
      "/opt/homebrew/lib/python3*" + site,
      std::string(home != nullptr ? home : "") + "/Library/Python/3*/lib/python" + site,
  };
  std::vector<std::string> out;
  for (const std::string& pattern : patterns) {
    glob_t g{};
    if (glob(pattern.c_str(), 0, nullptr, &g) == 0) {
      for (size_t i = 0; i < g.gl_pathc; ++i) out.emplace_back(g.gl_pathv[i]);
    }
    globfree(&g);
  }
  return out;
}

// dlopens `path` and returns its API 28 table, or nullptr with `why` set.
// Nothing links against the runtime at build time.
const OrtApi* try_runtime(const std::string& path, std::string& why) {
  void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (lib == nullptr) {
    const char* err = dlerror();
    why = err != nullptr ? err : "dlopen failed";
    return nullptr;
  }
  using GetApiBaseFn = const OrtApiBase* (*)();
  auto get_api_base = reinterpret_cast<GetApiBaseFn>(dlsym(lib, "OrtGetApiBase"));
  if (get_api_base == nullptr) {
    why = "does not export OrtGetApiBase";
    dlclose(lib);
    return nullptr;
  }
  const OrtApiBase* base = get_api_base();
  const OrtApi* api = base->GetApi(ORT_API_VERSION);
  if (api == nullptr) {
    why = "ONNX Runtime " + std::string(base->GetVersionString()) + " lacks C API " +
          std::to_string(ORT_API_VERSION) + " (needs 1.28 or later)";
    dlclose(lib);
    return nullptr;
  }
  g_runtime = std::string(base->GetVersionString()) + " " + path;
  return api;
}

const OrtApi& open_runtime(const std::string& runtime_lib) {
  if (g_api != nullptr) return *g_api;
  std::string why;
  if (!runtime_lib.empty()) {
    g_api = try_runtime(runtime_lib, why);
    if (g_api == nullptr) throw std::runtime_error("CAMPPlus: --ort-lib " + runtime_lib + ": " + why);
    return *g_api;
  }
  std::string tried;
  for (const std::string& path : installed_runtimes()) {
    g_api = try_runtime(path, why);
    if (g_api != nullptr) return *g_api;
    tried += "\n  " + path + ": " + why;
  }
  throw std::runtime_error(
      "CAMPPlus: no installed ONNX Runtime 1.28 or later (Homebrew onnxruntime, or the pip "
      "onnxruntime package of a python.org, Homebrew or user Python)" +
      tried + "\nInstall one (brew install onnxruntime) or pass --ort-lib /path/to/libonnxruntime.dylib");
}

void check(const OrtApi& api, OrtStatus* status, const char* what) {
  if (status == nullptr) return;
  const std::string msg = api.GetErrorMessage(status);
  api.ReleaseStatus(status);
  throw std::runtime_error(std::string("CAMPPlus: ") + what + ": " + msg);
}

}  // namespace

struct CampplusSpeaker::Impl {
  const OrtApi* api = nullptr;
  OrtEnv* env = nullptr;
  OrtSessionOptions* options = nullptr;
  OrtSession* session = nullptr;
  OrtMemoryInfo* memory = nullptr;
  std::string input_name;
  std::string output_name;

  ~Impl() {
    if (api == nullptr) return;
    if (memory) api->ReleaseMemoryInfo(memory);
    if (session) api->ReleaseSession(session);
    if (options) api->ReleaseSessionOptions(options);
    if (env) api->ReleaseEnv(env);
  }
};

CampplusSpeaker::CampplusSpeaker() = default;
CampplusSpeaker::~CampplusSpeaker() = default;
CampplusSpeaker::CampplusSpeaker(CampplusSpeaker&&) noexcept = default;
CampplusSpeaker& CampplusSpeaker::operator=(CampplusSpeaker&&) noexcept = default;

const std::string& CampplusSpeaker::runtime() { return g_runtime; }

void CampplusSpeaker::load(const std::string& onnx_path, const std::string& runtime_lib) {
  const OrtApi& api = open_runtime(runtime_lib);
  auto impl = std::make_unique<Impl>();
  impl->api = &api;
  check(api, api.CreateEnv(ORT_LOGGING_LEVEL_ERROR, "fornace_voice_encode", &impl->env), "CreateEnv");
  check(api, api.CreateSessionOptions(&impl->options), "CreateSessionOptions");
  check(api, api.SetIntraOpNumThreads(impl->options, 2), "SetIntraOpNumThreads");
  // The graph as exported: ONNX Runtime 1.28.0's optimized graph returns a different embedding (cosine 0.93-0.99
  // against the plain one on macOS arm64; 1.31.1 returns the plain result either way).
  check(api, api.SetSessionGraphOptimizationLevel(impl->options, ORT_DISABLE_ALL),
        "SetSessionGraphOptimizationLevel");
  check(api, api.CreateSession(impl->env, onnx_path.c_str(), impl->options, &impl->session),
        "CreateSession");
  check(api, api.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl->memory),
        "CreateCpuMemoryInfo");

  OrtAllocator* allocator = nullptr;
  check(api, api.GetAllocatorWithDefaultOptions(&allocator), "GetAllocatorWithDefaultOptions");
  auto name_of = [&](bool input) {
    char* name = nullptr;
    check(api,
          input ? api.SessionGetInputName(impl->session, 0, allocator, &name)
                : api.SessionGetOutputName(impl->session, 0, allocator, &name),
          "Session{Input,Output}Name");
    std::string out(name);
    check(api, api.AllocatorFree(allocator, name), "AllocatorFree");
    return out;
  };
  impl->input_name = name_of(true);
  impl->output_name = name_of(false);
  if (impl->input_name != "input") {
    throw std::runtime_error("CAMPPlus: expected ONNX input 'input', got '" + impl->input_name + "'");
  }
  if (impl->output_name != "output") {
    throw std::runtime_error("CAMPPlus: expected ONNX output 'output', got '" +
                             impl->output_name + "'");
  }
  impl_ = std::move(impl);
}

std::vector<float> CampplusSpeaker::embed(const std::vector<float>& fbank, int frames) const {
  if (!impl_) throw std::runtime_error("CAMPPlus: load() must run before embed()");
  if (frames <= 0) throw std::runtime_error("CAMPPlus: empty fbank");
  if (fbank.size() != static_cast<size_t>(frames) * kFbankBins) {
    throw std::runtime_error("CAMPPlus: fbank shape does not match frames * 80");
  }
  const OrtApi& api = *impl_->api;
  const int64_t shape[3] = {1, frames, kFbankBins};
  OrtValue* input = nullptr;
  check(api,
        api.CreateTensorWithDataAsOrtValue(impl_->memory, const_cast<float*>(fbank.data()),
                                           fbank.size() * sizeof(float), shape, 3,
                                           ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input),
        "CreateTensorWithDataAsOrtValue");
  OrtValue* output = nullptr;
  const char* input_names[1] = {impl_->input_name.c_str()};
  const char* output_names[1] = {impl_->output_name.c_str()};
  OrtStatus* run = api.Run(impl_->session, nullptr, input_names, &input, 1, output_names, 1, &output);
  api.ReleaseValue(input);
  check(api, run, "Run");

  std::vector<float> embedding;
  OrtTensorTypeAndShapeInfo* info = nullptr;
  OrtStatus* status = api.GetTensorTypeAndShape(output, &info);
  size_t rank = 0;
  int64_t dims[2] = {0, 0};
  if (status == nullptr) status = api.GetDimensionsCount(info, &rank);
  if (status == nullptr && rank == 2) status = api.GetDimensions(info, dims, 2);
  if (info) api.ReleaseTensorTypeAndShapeInfo(info);
  float* data = nullptr;
  if (status == nullptr) status = api.GetTensorMutableData(output, reinterpret_cast<void**>(&data));
  if (status == nullptr && rank == 2 && dims[0] == 1 && dims[1] == kEmbeddingDim) {
    embedding.assign(data, data + kEmbeddingDim);
  }
  api.ReleaseValue(output);
  check(api, status, "read output");
  if (embedding.empty()) throw std::runtime_error("CAMPPlus: expected an output of shape [1, 192]");
  return embedding;
}

}  // namespace fornace_voice
