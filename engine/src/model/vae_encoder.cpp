#include "model/vae_encoder.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace fornace_voice {
namespace {

constexpr int kEncoderLayers = 24;
constexpr int kAggregatorLayers = 4;
constexpr float kSoftplusEps = 1e-4f;

// Reference-layout noise [1, 64, n] or [1, n, 64] -> [1, n, 64] float32.
mx::array noise_rows(const mx::array& noise, int n) {
  if (noise.ndim() == 3 && noise.shape(1) == kLatentDim && noise.shape(2) == n) {
    return mx::astype(mx::transpose(noise, {0, 2, 1}), mx::float32);
  }
  if (noise.ndim() == 3 && noise.shape(1) == n && noise.shape(2) == kLatentDim) {
    return mx::astype(noise, mx::float32);
  }
  throw std::runtime_error("VaeEncoder: noise must be [1, 64, n] or [1, n, 64]");
}

}  // namespace

void EncoderStreamState::reset() {
  tick = 0;
  encoder_kv.clear();
  aggregator_kv.clear();
  h_50hz = mx::array(0.0f);
  mask.clear();
}

void VaeEncoder::load(const WeightMap& w, mx::Dtype compute_dtype) {
  dtype_ = compute_dtype;
  const std::string p = "audio.encoder.";
  fc1_w_ = vae_matrix(w, p + "fc1.weight", {kLmHidden, kFrameSamples}, mx::float32);
  fc2_w_ = vae_matrix(w, p + "fc2.weight", {kLmHidden, kLmHidden}, mx::float32);
  fc2_b_ = vae_vector(w, p + "fc2.bias", {kLmHidden}, mx::float32);
  fc3_w_ = vae_matrix(w, p + "fc3.weight", {2 * kLatentDim, kLmHidden}, mx::float32);
  fc3_b_ = vae_vector(w, p + "fc3.bias", {2 * kLatentDim}, mx::float32);
  cls_ = vae_vector(w, p + "cls_embed", {1, 1, kLmHidden}, mx::float32);
  mx::eval({fc1_w_, fc2_w_, fc2_b_, fc3_w_, fc3_b_, cls_});
  trunk_ = load_vae_trunk(w, p + "encoder.", kEncoderLayers, dtype_);
  aggregator_ = load_vae_trunk(w, p + "aggregator.", kAggregatorLayers, dtype_);
}

mx::array VaeEncoder::fc3(const mx::array& cls) const {
  return mx::add(mx::matmul(cls, fc3_w_), fc3_b_);
}

mx::array VaeEncoder::posterior(const mx::array& proj, const mx::array* noise, int rows) {
  const mx::array mean = mx::slice(proj, {0, 0, 0}, {1, rows, kLatentDim});
  if (noise == nullptr) return mean;
  const mx::array scale = mx::slice(proj, {0, 0, kLatentDim}, {1, rows, 2 * kLatentDim});
  const mx::array std = mx::add(mx::logaddexp(scale, mx::array(0.0f)), mx::array(kSoftplusEps));
  return mx::add(mean, mx::multiply(std, noise_rows(*noise, rows)));
}

mx::array VaeEncoder::encode_full(const mx::array& waveform, const mx::array* noise,
                                  EncodeProbe* probe) const {
  if (!loaded()) throw std::runtime_error("VaeEncoder: load() must run before encode_full");
  const mx::array wf = waveform.ndim() == 1 ? mx::expand_dims(waveform, 0) : waveform;
  if (wf.ndim() != 2 || wf.shape(0) != 1 || wf.shape(1) < 1) {
    throw std::runtime_error("VaeEncoder: waveform must be a non-empty [1, T] or [T]");
  }
  // get_frames: ceil(T / 882) frames, zero padded at the end.
  const int samples = wf.shape(1);
  const int frames = (samples + kFrameSamples - 1) / kFrameSamples;
  mx::array fr = mx::astype(wf, mx::float32);
  if (frames * kFrameSamples > samples) {
    fr = mx::concatenate({fr, mx::zeros({1, frames * kFrameSamples - samples}, mx::float32)}, 1);
  }
  fr = mx::reshape(fr, {1, frames, kFrameSamples});

  const mx::array h_fc1 = mx::matmul(fr, fc1_w_);
  const mx::array h_fc2 = mx::add(mx::matmul(h_fc1, fc2_w_), fc2_b_);
  const mx::array h_enc = vae_trunk_full(trunk_, h_fc2, dtype_);

  // pad_patch_insert_cls: [f0..f3, cls] per patch.
  const int patches = (frames + kPatchSize - 1) / kPatchSize;
  mx::array he = h_enc;
  if (patches * kPatchSize > frames) {
    he = mx::concatenate(
        {he, mx::zeros({1, patches * kPatchSize - frames, kLmHidden}, mx::float32)}, 1);
  }
  const mx::array patched = mx::reshape(
      mx::concatenate({mx::reshape(he, {patches, kPatchSize, kLmHidden}),
                       mx::broadcast_to(cls_, {patches, 1, kLmHidden})},
                      1),
      {1, patches * (kPatchSize + 1), kLmHidden});
  const mx::array h_agg = vae_trunk_full(aggregator_, patched, dtype_);
  const mx::array h_cls = mx::reshape(
      mx::slice(mx::reshape(h_agg, {patches, kPatchSize + 1, kLmHidden}), {0, kPatchSize, 0},
                {patches, kPatchSize + 1, kLmHidden}),
      {1, patches, kLmHidden});
  const mx::array h_fc3 = fc3(h_cls);
  const mx::array latent = posterior(h_fc3, noise, patches);
  mx::eval(latent);
  if (probe != nullptr) {
    *probe = {fr, h_fc1, h_fc2, h_enc, patched, h_agg, h_cls, h_fc3};
    mx::eval({probe->frames, probe->h_fc1, probe->h_fc2, probe->h_enc, probe->h_patched,
              probe->h_agg, probe->h_cls, probe->h_fc3});
  }
  return latent;
}

mx::array VaeEncoder::encode_tick_80ms(const float* pcm, EncoderStreamState& state,
                                       const mx::array* noise, int n_samples) const {
  if (!loaded()) throw std::runtime_error("VaeEncoder: load() must run before encode_tick_80ms");
  if (pcm == nullptr) throw std::runtime_error("VaeEncoder: null tick buffer");
  if (n_samples <= 0 || n_samples > kTickSamples) {
    throw std::runtime_error("VaeEncoder: n_samples must be in [1, kTickSamples]");
  }
  if (state.encoder_kv.empty()) {
    state.encoder_kv.assign(kEncoderLayers, TrunkKV{});
    state.aggregator_kv.assign(kAggregatorLayers, TrunkKV{});
  }
  const float* src = pcm;
  if (n_samples < kTickSamples) {
    state.pad_scratch.assign(kTickSamples, 0.0f);
    std::memcpy(state.pad_scratch.data(), pcm, sizeof(float) * static_cast<size_t>(n_samples));
    src = state.pad_scratch.data();
  }
  const mx::array fr(src, mx::Shape{1, kEncodeFramesPerTick, kFrameSamples}, mx::float32);
  const mx::array h = mx::add(mx::matmul(mx::matmul(fr, fc1_w_), fc2_w_), fc2_b_);

  const int64_t tick = state.tick;
  state.pending.clear();
  const mx::array h_50hz = vae_trunk_step(trunk_, h, state.encoder_kv, state.mask, state.pending,
                                          tick * kEncodeFramesPerTick, dtype_);
  const mx::array h_agg =
      vae_trunk_step(aggregator_, mx::concatenate({h_50hz, cls_}, 1), state.aggregator_kv,
                     state.mask, state.pending, tick * (kPatchSize + 1), dtype_);
  const mx::array latent = posterior(
      fc3(mx::slice(h_agg, {0, kPatchSize, 0}, {1, kPatchSize + 1, kLmHidden})), noise, 1);
  // One submission for the tick: latent, 50 Hz states and both caches.
  state.pending.push_back(latent);
  state.pending.push_back(h_50hz);
  mx::eval(state.pending);
  state.h_50hz = h_50hz;
  state.tick = tick + 1;
  return latent;
}

}  // namespace fornace_voice
