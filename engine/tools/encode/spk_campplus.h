// CAMPPlus speaker embedding through the installed ONNX Runtime C API.
//
// The base checkpoint ships campplus.onnx (3D-Speaker CAM++ speaker encoder).
// The official pipeline runs it with ONNX Runtime on CPU; this wrapper executes
// the same pretrained graph, so the embedding comes from the original weights
// rather than a re-implementation. The runtime is dlopen'ed at run time and must
// provide the C API of engine/third_party/onnxruntime (API 28: ONNX Runtime 1.28 or
// later).
//
// The embedding is returned raw: no L2 normalization. spk_head consumes the raw
// vector; unit normalization is only ever a cosine-analysis choice.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace fornace_voice {

class CampplusSpeaker {
 public:
  CampplusSpeaker();
  ~CampplusSpeaker();
  CampplusSpeaker(CampplusSpeaker&&) noexcept;
  CampplusSpeaker& operator=(CampplusSpeaker&&) noexcept;

  // An empty `runtime_lib` loads the first installed runtime that provides API
  // 28, searched in this order: Homebrew (/opt/homebrew/opt/onnxruntime/lib),
  // then the pip onnxruntime package of the python.org framework, Homebrew and
  // user Pythons. Throws, naming --ort-lib, when none qualifies.
  void load(const std::string& onnx_path, const std::string& runtime_lib);
  bool loaded() const { return static_cast<bool>(impl_); }
  // "<version> <path>" of the loaded runtime.
  static const std::string& runtime();

  // `fbank` is [frames * 80] row-major float32 (see kaldi_fbank.h). Returns the
  // raw 192-d embedding.
  std::vector<float> embed(const std::vector<float>& fbank, int frames) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fornace_voice
