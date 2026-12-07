// Reference: fornace_voice/models/audio_vae.py (Decoder, linear_upsample,
// istft_reconstruct).

#include "model/vae_decoder.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "model/cpu_caps.h"
#include "model/vae_native_step.h"

namespace fornace_voice {
namespace {

constexpr int kDecoderLayers = 24;
constexpr int kPredDim = kNfft + 2;          // log-magnitude | phase
constexpr int kOlaRing = 3 * kTickSamples;   // window positions held by a stream
constexpr float kMagClip = 100.0f;
constexpr float kEnvFloor = 1e-11f;
constexpr double kPi = 3.14159265358979323846;

// torch Upsample(mode='linear', align_corners=False) along the frame axis, in
// the dtype of `x`. Row 4m + r interpolates fc1 rows m and m + 1 with weights
// that are multiples of 1/8 (exact in every dtype), clamped at both edges.
mx::array linear_upsample(const mx::array& x) {
  const int len = x.shape(1);
  const int out_len = len * kPatchSize;
  std::vector<int32_t> left(out_len), right(out_len);
  std::vector<float> frac(out_len);
  for (int i = 0; i < out_len; ++i) {
    float src = (static_cast<float>(i) + 0.5f) / static_cast<float>(kPatchSize) - 0.5f;
    src = std::min(std::max(src, 0.0f), static_cast<float>(len - 1));
    const int l = static_cast<int>(std::floor(src));
    left[i] = l;
    right[i] = std::min(l + 1, len - 1);
    frac[i] = src - static_cast<float>(l);
  }
  const mx::Shape idx{1, out_len, 1};
  const mx::array f = mx::astype(mx::array(frac.data(), idx, mx::float32), x.dtype());
  const mx::array xl = mx::take_along_axis(x, mx::array(left.data(), idx, mx::int32), 1);
  const mx::array xr = mx::take_along_axis(x, mx::array(right.data(), idx, mx::int32), 1);
  return mx::add(mx::multiply(xl, mx::subtract(mx::array(1.0f, x.dtype()), f)),
                 mx::multiply(xr, f));
}

// One upsampled row between fc1 rows `a` and `b`: the linear_upsample arithmetic
// for the weight pair (1 - f, f).
mx::array mix_rows(const mx::array& a, const mx::array& b, float wa, float wb) {
  return mx::add(mx::multiply(a, mx::array(wa, a.dtype())), mx::multiply(b, mx::array(wb, b.dtype())));
}

mx::array irfft_from_spec(const mx::array& spec) {
  return mx::contiguous(
      mx::astype(mx::transpose(mx::fft::irfft(spec, kNfft, 1), {0, 2, 1}), mx::float32));
}

// irfft of mag * exp(i * phase), [1, 1765, n] -> frames [1, n, 3528] float32,
// contiguous for the host overlap-add.
mx::array irfft_frames(const mx::array& mag, const mx::array& phase) {
  const mx::array m = mx::astype(mag, mx::float32);
  const mx::array p = mx::astype(phase, mx::float32);
  const mx::array i_unit(mlx::core::complex64_t(0.0f, 1.0f));
  const mx::array spec =
      mx::add(mx::astype(mx::multiply(m, mx::cos(p)), mx::complex64),
              mx::multiply(mx::astype(mx::multiply(m, mx::sin(p)), mx::complex64), i_unit));
  return irfft_from_spec(spec);
}

// acc += frame * w and env += w^2 over `len` contiguous window positions. The
// loop vectorises with a fused multiply-add, which is the rounding the decoder
// output is pinned to (vDSP_vma differs in the last bit).
void ola_add(float* acc, float* env, const float* frame, const float* w, const float* w_sq,
             int len) {
  for (int i = 0; i < len; ++i) {
    acc[i] += frame[i] * w[i];
    env[i] += w_sq[i];
  }
}

// out = acc / max(env, kEnvFloor).
void ola_divide(const float* acc, const float* env, float* out, int len) {
  for (int i = 0; i < len; ++i) out[i] = acc[i] / std::max(env[i], kEnvFloor);
}

}  // namespace

void DecoderStreamState::reset() {
  tick = 0;
  emit_tick = 0;
  kv.clear();
  fc1_last = mx::array(0.0f);
  ola_acc.clear();
  ola_env.clear();
  mask.clear();
  ready.clear();
#ifdef FORNACE_VOICE_CPU_ONLY
  if (native_kv) reset_vae_native_kv(native_kv);
  fc1_last_f32.clear();
#endif
}

void VaeDecoder::load(const WeightMap& w, mx::Dtype compute_dtype,
                      std::vector<mx::array>* pending) {
  dtype_ = compute_dtype;
  const std::string p = "audio.decoder.";
  fc1_w_ = vae_matrix(w, p + "fc1.weight", {kLmHidden, kLatentDim}, dtype_);
  fc1_b_ = vae_vector(w, p + "fc1.bias", {kLmHidden}, dtype_);
  head_w_ = vae_matrix(w, p + "head.out.weight", {kPredDim, kLmHidden}, dtype_);
  head_b_ = vae_vector(w, p + "head.out.bias", {kPredDim}, dtype_);
  trunk_ = load_vae_trunk(w, p + "decoder.", kDecoderLayers, dtype_, pending);
  std::vector<mx::array> head_arrays{fc1_w_, fc1_b_, head_w_, head_b_};
  materialize(head_arrays, pending);
#ifdef FORNACE_VOICE_CPU_ONLY
  native_cache_ =
      cpu_caps::has_sme2() ? make_vae_native_decoder_cache(trunk_, head_w_, head_b_, dtype_) : nullptr;
  if (native_cache_) {
    mx::array fw = mx::contiguous(mx::astype(fc1_w_, mx::float32));
    mx::array fb = mx::contiguous(mx::astype(fc1_b_, mx::float32));
    mx::eval(fw, fb);
    fc1_w_f32_.assign(fw.data<float>(), fw.data<float>() + static_cast<size_t>(kLatentDim) * kLmHidden);
    fc1_b_f32_.assign(fb.data<float>(), fb.data<float>() + kLmHidden);
  }
#endif
  window_.resize(kNfft);
  window_sq_.resize(kNfft);
  for (int n = 0; n < kNfft; ++n) {
    const float v = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * n / kNfft));
    window_[static_cast<size_t>(n)] = v;
    window_sq_[static_cast<size_t>(n)] = v * v;
  }
}

std::pair<mx::array, mx::array> VaeDecoder::head(const mx::array& hidden) const {
  const int n = hidden.shape(1);
  const mx::array pred = mx::transpose(
      mx::add(head_proj_(mx::astype(hidden, dtype_), head_w_), head_b_), {0, 2, 1});
  const mx::array mag = mx::minimum(mx::exp(mx::slice(pred, {0, 0, 0}, {1, kMagBins, n})),
                                    mx::array(kMagClip, dtype_));
  return {mag, mx::slice(pred, {0, kMagBins, 0}, {1, kPredDim, n})};
}

std::pair<mx::array, mx::array> VaeDecoder::project_spectrogram(const mx::array& latents) const {
  if (!loaded()) throw std::runtime_error("VaeDecoder: load() must run before decoding");
  const mx::array x = latents.ndim() == 2 ? mx::expand_dims(latents, 0) : latents;
  if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 || x.shape(2) != kLatentDim) {
    throw std::runtime_error("VaeDecoder: latents must be a non-empty [1, L, 64]");
  }
  const mx::array rows =
      linear_upsample(mx::add(mx::matmul(mx::astype(x, dtype_), fc1_w_), fc1_b_));
  auto [mag, phase] = head(vae_trunk_full(trunk_, rows, dtype_));
  mag = mx::contiguous(mag);
  phase = mx::contiguous(phase);
  mx::eval(mag, phase);
  return {mag, phase};
}

std::vector<float> VaeDecoder::istft(const mx::array& mag, const mx::array& phase) const {
  if (mag.ndim() != 3 || mag.shape(0) != 1 || mag.shape(1) != kMagBins ||
      phase.shape() != mag.shape()) {
    throw std::runtime_error("VaeDecoder: mag and phase must both be [1, 1765, T]");
  }
  const int frames = mag.shape(2);
  if (frames < 1) return {};
  const mx::array fr = irfft_frames(mag, phase);
  mx::eval(fr);
  const float* src = fr.data<float>();
  const size_t span = static_cast<size_t>(frames - 1) * kHop + kNfft;
  std::vector<float> acc(span, 0.0f), env(span, 0.0f);
  for (int t = 0; t < frames; ++t) {
    const size_t at = static_cast<size_t>(t) * kHop;
    ola_add(acc.data() + at, env.data() + at, src + static_cast<size_t>(t) * kNfft, window_.data(),
            window_sq_.data(), kNfft);
  }
  std::vector<float> pcm(static_cast<size_t>(frames) * kHop);
  ola_divide(acc.data() + kIstftPad, env.data() + kIstftPad, pcm.data(),
             static_cast<int>(pcm.size()));
  return pcm;
}

std::vector<float> VaeDecoder::decode_full(const mx::array& latents) const {
  const auto [mag, phase] = project_spectrogram(latents);
  return istft(mag, phase);
}

void VaeDecoder::commit_rows(DecoderStreamState& state, const mx::array& rows,
                             int64_t abs_row, bool asynchronous) const {
  mx::array frames = mx::array(0.0f);
#ifdef FORNACE_VOICE_CPU_ONLY
  mx::array native_spec = mx::array(0.0f);
  if (vae_decoder_native_frames_cpu(native_cache_, rows, {rows.shape(1)}, abs_row,
                                    state.native_kv, state.kv, frames)) {
  } else if (vae_decoder_native_spec_cpu(native_cache_, rows, {rows.shape(1)}, abs_row,
                                         state.native_kv, state.kv, native_spec)) {
    frames = irfft_from_spec(native_spec);
  } else {
    if (state.native_kv) sync_vae_native_kv_to_mlx(state.native_kv, state.kv);
    const auto [mag, phase] =
        head(vae_trunk_step(trunk_, rows, state.kv, state.mask, state.pending, abs_row, dtype_));
    frames = irfft_frames(mag, phase);
  }
#else
  const auto [mag, phase] =
      head(vae_trunk_step(trunk_, rows, state.kv, state.mask, state.pending, abs_row, dtype_));
  frames = irfft_frames(mag, phase);
#endif
  // One submission: the frames together with every cache the trunk advanced.
  state.pending.push_back(frames);
  if (asynchronous) {
    mx::async_eval(state.pending);
    state.pending.clear();
    state.ready.push_back({frames, abs_row});
    return;
  }
  mx::eval(state.pending);
  state.pending.clear();
  deposit(state, frames, abs_row);
}

void VaeDecoder::deposit(DecoderStreamState& state, const mx::array& frames, int64_t abs_row) const {
  deposit_frames(state, frames.data<float>(), frames.shape(1), abs_row);
}

void VaeDecoder::deposit_frames(DecoderStreamState& state, const float* src, int n_frames,
                                int64_t abs_row) const {
  // Frame t covers window positions [882 t, 882 t + 3528); the ring wraps them,
  // so a frame lands in at most two contiguous spans. Frames arrive in ascending
  // t, the reference accumulation order.
  for (int j = 0; j < n_frames; ++j) {
    const float* frame = src + static_cast<size_t>(j) * kNfft;
    int done = 0;
    int r = static_cast<int>(((abs_row + j) * kHop) % kOlaRing);
    while (done < kNfft) {
      const int len = std::min(kNfft - done, kOlaRing - r);
      ola_add(state.ola_acc.data() + r, state.ola_env.data() + r, frame + done,
              window_.data() + done, window_sq_.data() + done, len);
      done += len;
      r = 0;
    }
  }
}

void VaeDecoder::emit(DecoderStreamState& state, std::vector<float>& out) const {
  out.clear();
  emit_append(state, out);
}

void VaeDecoder::emit_append(DecoderStreamState& state, std::vector<float>& out) const {
  const size_t base = out.size();
  out.resize(base + kTickSamples);
  int done = 0;
  int r = static_cast<int>((state.emit_tick * kTickSamples + kIstftPad) % kOlaRing);
  while (done < kTickSamples) {
    const int len = std::min(kTickSamples - done, kOlaRing - r);
    float* acc = state.ola_acc.data() + r;
    float* env = state.ola_env.data() + r;
    ola_divide(acc, env, out.data() + base + done, len);
    vDSP_vclr(acc, 1, static_cast<vDSP_Length>(len));
    vDSP_vclr(env, 1, static_cast<vDSP_Length>(len));
    done += len;
    r = 0;
  }
  if (state.emit_tick == 0) {
    // Positions [0, kIstftPad) are the trimmed head: never emitted, and cleared
    // before a later tick wraps onto them.
    vDSP_vclr(state.ola_acc.data(), 1, static_cast<vDSP_Length>(kIstftPad));
    vDSP_vclr(state.ola_env.data(), 1, static_cast<vDSP_Length>(kIstftPad));
  }
  ++state.emit_tick;
}

void VaeDecoder::decode_tick_80ms(const mx::array& latent, DecoderStreamState& state,
                                  std::vector<float>& out, bool asynchronous, bool drain) const {
  if (!loaded()) throw std::runtime_error("VaeDecoder: load() must run before decoding");
  if (state.tick > 0 && state.emit_tick >= state.tick) {
    throw std::runtime_error("VaeDecoder: decode_tick_80ms after decode_flush_80ms (reset the stream)");
  }
  const mx::array lat = latent.ndim() == 2 ? mx::expand_dims(latent, 0) : latent;
  if (lat.shape() != mx::Shape{1, 1, kLatentDim}) {
    throw std::runtime_error("VaeDecoder: latent must be [1, 1, 64]");
  }
  if (state.kv.empty()) {
    state.kv.assign(kDecoderLayers, TrunkKV{});
    state.ola_acc.assign(kOlaRing, 0.0f);
    state.ola_env.assign(kOlaRing, 0.0f);
  }
  out.clear();
  const mx::array cur = mx::add(mx::matmul(mx::astype(lat, dtype_), fc1_w_), fc1_b_);
  if (!asynchronous) mx::eval(cur);
  const int64_t k = state.tick;
  if (k == 0) {
    // Rows 0, 1 of frame 0: the left edge clamps onto fc1 row 0 itself.
    commit_rows(state, mx::concatenate({cur, cur}, 1), 0, asynchronous);
  } else {
    // Rows 2, 3 of frame k - 1 and rows 0, 1 of frame k all interpolate
    // between fc1(k - 1) and fc1(k): one contiguous 4-row advance.
    const mx::array& prev = state.fc1_last;
    commit_rows(state,
                mx::concatenate({mix_rows(prev, cur, 0.875f, 0.125f),
                                 mix_rows(prev, cur, 0.625f, 0.375f),
                                 mix_rows(prev, cur, 0.375f, 0.625f),
                                 mix_rows(prev, cur, 0.125f, 0.875f)},
                                1),
                kPatchSize * (k - 1) + 2, asynchronous);
  }
  state.fc1_last = cur;
  state.tick = k + 1;
  if (!asynchronous) {
    if (k > 0) emit(state, out);
  } else if (drain) {
    mx::synchronize(mx::default_stream(mx::Device::cpu));
    std::vector<float> tick;
    for (const auto& block : state.ready) {
      deposit(state, block.frames, block.row);
      if (block.row != 0) {
        emit(state, tick);
        out.insert(out.end(), tick.begin(), tick.end());
      }
    }
    state.ready.clear();
  }
}

void VaeDecoder::decode_flush_80ms(DecoderStreamState& state, std::vector<float>& out) const {
  out.clear();
  if (state.tick <= state.emit_tick) return;
  // Rows 2, 3 of the final frame: the right edge clamps onto its own fc1 row.
  const mx::array& c = state.fc1_last;
  commit_rows(state, mx::concatenate({c, c}, 1), kPatchSize * (state.tick - 1) + 2);
  emit(state, out);
}

void VaeDecoder::decode_horizon_80ms(const std::vector<mx::array>& latents,
                                     DecoderStreamState& state, std::vector<float>& out,
                                     bool flush) const {
  if (!loaded()) throw std::runtime_error("VaeDecoder: load() must run before decoding");
  out.clear();
  if (!state.ready.empty()) {
    mx::synchronize(mx::default_stream(mx::Device::cpu));
    for (const auto& block : state.ready) {
      deposit(state, block.frames, block.row);
      if (block.row != 0) emit_append(state, out);
    }
    state.ready.clear();
  }
  if (latents.empty()) {
    if (flush && state.tick > state.emit_tick) {
      const mx::array& c = state.fc1_last;
      commit_rows(state, mx::concatenate({c, c}, 1), kPatchSize * (state.tick - 1) + 2);
      emit_append(state, out);
    }
    return;
  }
  if (state.tick > 0 && state.emit_tick >= state.tick) {
    throw std::runtime_error(
        "VaeDecoder: decode_horizon_80ms after decode_flush_80ms (reset the stream)");
  }
  if (state.kv.empty()) {
    state.kv.assign(kDecoderLayers, TrunkKV{});
    state.ola_acc.assign(kOlaRing, 0.0f);
    state.ola_env.assign(kOlaRing, 0.0f);
  }

  const int64_t abs_row0 =
      (state.tick == 0) ? 0 : (kPatchSize * (state.tick - 1) + 2);
  std::vector<mx::array> row_parts;
  std::vector<int> chunk_sizes;
  row_parts.reserve(latents.size() + (flush ? 1 : 0));
  chunk_sizes.reserve(latents.size() + (flush ? 1 : 0));

  mx::array prev = state.fc1_last;
  for (const mx::array& latent : latents) {
    const mx::array lat = latent.ndim() == 2 ? mx::expand_dims(latent, 0) : latent;
    if (lat.shape() != mx::Shape{1, 1, kLatentDim}) {
      throw std::runtime_error("VaeDecoder: latent must be [1, 1, 64]");
    }
    const mx::array cur = mx::add(mx::matmul(mx::astype(lat, dtype_), fc1_w_), fc1_b_);
    if (state.tick == 0) {
      row_parts.push_back(mx::concatenate({cur, cur}, 1));
      chunk_sizes.push_back(2);
    } else {
      row_parts.push_back(mx::concatenate({mix_rows(prev, cur, 0.875f, 0.125f),
                                           mix_rows(prev, cur, 0.625f, 0.375f),
                                           mix_rows(prev, cur, 0.375f, 0.625f),
                                           mix_rows(prev, cur, 0.125f, 0.875f)},
                                          1));
      chunk_sizes.push_back(4);
    }
    prev = cur;
    ++state.tick;
  }
  if (flush) {
    row_parts.push_back(mx::concatenate({prev, prev}, 1));
    chunk_sizes.push_back(2);
  }
  state.fc1_last = prev;

  const mx::array rows =
      (row_parts.size() == 1) ? row_parts[0] : mx::concatenate(row_parts, 1);

  state.pending.clear();
  mx::array frames = mx::array(0.0f);
#ifdef FORNACE_VOICE_CPU_ONLY
  mx::array native_spec = mx::array(0.0f);
  if (vae_decoder_native_frames_cpu(native_cache_, rows, chunk_sizes, abs_row0,
                                    state.native_kv, state.kv, frames)) {
  } else if (vae_decoder_native_spec_cpu(native_cache_, rows, chunk_sizes, abs_row0,
                                         state.native_kv, state.kv, native_spec)) {
    frames = irfft_from_spec(native_spec);
  } else {
    if (state.native_kv) sync_vae_native_kv_to_mlx(state.native_kv, state.kv);
    const mx::array hidden = vae_trunk_step_chunks(trunk_, rows, chunk_sizes, state.kv, state.mask,
                                                   state.pending, abs_row0, dtype_);
    const auto [mag, phase] = head(hidden);
    frames = irfft_frames(mag, phase);
  }
#else
  const mx::array hidden = vae_trunk_step_chunks(trunk_, rows, chunk_sizes, state.kv, state.mask,
                                                 state.pending, abs_row0, dtype_);
  const auto [mag, phase] = head(hidden);
  frames = irfft_frames(mag, phase);
#endif
  state.pending.push_back(frames);
  if (!flush) state.pending.push_back(state.fc1_last);
  mx::eval(state.pending);
  state.pending.clear();

  // Deposit and emit chunk-by-chunk in ascending abs_row order so the 3-tick
  // overlap-add ring never wraps onto un-emitted samples and accumulation order
  // is bit-identical to single-tick decoding.
  size_t n_emits = 0;
  int64_t check_off = 0;
  for (int cn : chunk_sizes) {
    if (abs_row0 + check_off != 0) ++n_emits;
    check_off += cn;
  }
  out.reserve(out.size() + n_emits * kTickSamples);

  const float* src = frames.data<float>();
  int off = 0;
  for (int cn : chunk_sizes) {
    deposit_frames(state, src + static_cast<size_t>(off) * kNfft, cn, abs_row0 + off);
    if (abs_row0 + off != 0) emit_append(state, out);
    off += cn;
  }
}


bool VaeDecoder::can_decode_pure_cpu() const {
#ifdef FORNACE_VOICE_CPU_ONLY
  return native_cache_ != nullptr && !fc1_w_f32_.empty();
#else
  return false;
#endif
}

bool VaeDecoder::decode_latents_pure_cpu(const float* latents_f32, int n_latents,
                                         DecoderStreamState& state, std::vector<float>& out,
                                         bool flush, bool full_width) const {
#ifdef FORNACE_VOICE_CPU_ONLY
  if (!can_decode_pure_cpu()) return false;
  out.clear();
  if (n_latents == 0 && !flush) return true;
  if (state.ola_acc.empty()) {
    state.ola_acc.assign(kOlaRing, 0.0f);
    state.ola_env.assign(kOlaRing, 0.0f);
  }
  const int64_t abs_row0 =
      (state.tick == 0) ? 0 : (kPatchSize * (state.tick - 1) + 2);

  auto f32_to_bf16_rne = [](float x) -> uint16_t {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u += ((u >> 16) & 1u) + 0x7FFFu;
    return static_cast<uint16_t>(u >> 16);
  };

  const int max_rows = n_latents * 4 + (flush ? 2 : 0);
  std::vector<uint16_t> rows_bf16;
  rows_bf16.reserve(static_cast<size_t>(max_rows) * kLmHidden);
  std::vector<int> chunk_sizes;
  chunk_sizes.reserve(static_cast<size_t>(n_latents) + (flush ? 1 : 0));

  auto append_row = [&](const float* r) {
    const size_t off = rows_bf16.size();
    rows_bf16.resize(off + kLmHidden);
    uint16_t* dst = rows_bf16.data() + off;
    for (int j = 0; j < kLmHidden; ++j) dst[j] = f32_to_bf16_rne(r[j]);
  };
  auto append_mix = [&](const float* a, const float* b, float wa, float wb) {
    const size_t off = rows_bf16.size();
    rows_bf16.resize(off + kLmHidden);
    uint16_t* dst = rows_bf16.data() + off;
    for (int j = 0; j < kLmHidden; ++j) dst[j] = f32_to_bf16_rne(a[j] * wa + b[j] * wb);
  };

  if (state.fc1_last_f32.size() != kLmHidden) state.fc1_last_f32.assign(kLmHidden, 0.0f);
  alignas(64) float cur[kLmHidden];
  for (int li = 0; li < n_latents; ++li) {
    const float* lat = latents_f32 + static_cast<size_t>(li) * kLatentDim;
    std::memcpy(cur, fc1_b_f32_.data(), kLmHidden * sizeof(float));
    for (int k = 0; k < kLatentDim; ++k) {
      const float lv = lat[k];
      const float* wrow = fc1_w_f32_.data() + static_cast<size_t>(k) * kLmHidden;
      for (int j = 0; j < kLmHidden; ++j) cur[j] += lv * wrow[j];
    }
    if (state.tick == 0) {
      append_row(cur);
      append_row(cur);
      chunk_sizes.push_back(2);
    } else {
      const float* prev = state.fc1_last_f32.data();
      append_mix(prev, cur, 0.875f, 0.125f);
      append_mix(prev, cur, 0.625f, 0.375f);
      append_mix(prev, cur, 0.375f, 0.625f);
      append_mix(prev, cur, 0.125f, 0.875f);
      chunk_sizes.push_back(4);
    }
    std::memcpy(state.fc1_last_f32.data(), cur, kLmHidden * sizeof(float));
    ++state.tick;
  }
  if (flush && state.tick > state.emit_tick) {
    append_row(state.fc1_last_f32.data());
    append_row(state.fc1_last_f32.data());
    chunk_sizes.push_back(2);
  }
  if (chunk_sizes.empty()) return true;

  const int M = static_cast<int>(rows_bf16.size() / kLmHidden);
  std::vector<float> frames_f32(static_cast<size_t>(M) * kNfft);
  if (!vae_decoder_native_frames_direct(native_cache_, rows_bf16.data(), M, chunk_sizes.data(),
                                        static_cast<int>(chunk_sizes.size()), abs_row0,
                                        state.native_kv, frames_f32.data(),
                                        /*use_dedicated_vae_team=*/!full_width)) {
    return false;
  }

  size_t n_emits = 0;
  int64_t check_off = 0;
  for (int cn : chunk_sizes) {
    if (abs_row0 + check_off != 0) ++n_emits;
    check_off += cn;
  }
  out.reserve(out.size() + n_emits * kTickSamples);
  int off = 0;
  for (int cn : chunk_sizes) {
    deposit_frames(state, frames_f32.data() + static_cast<size_t>(off) * kNfft, cn,
                   abs_row0 + off);
    if (abs_row0 + off != 0) emit_append(state, out);
    off += cn;
  }
  return true;
#else
  (void)latents_f32; (void)n_latents; (void)state; (void)out; (void)flush; (void)full_width;
  return false;
#endif
}

std::vector<float> VaeDecoder::trim_trailing_silence(const std::vector<float>& pcm,
                                                     int sample_rate, float threshold,
                                                     float tail_seconds, float frame_seconds) {
  // A sub-frame input returns its own [:tail]; an all-silent buffer of at least
  // one frame returns [:tail] of its whole-frame region, as fornace_voice.py does.
  const int n = static_cast<int>(pcm.size());
  if (n == 0) return {};
  const int frame = static_cast<int>(sample_rate * frame_seconds);
  const int tail = std::max(0, static_cast<int>(sample_rate * tail_seconds));
  auto head_of = [&](int count) {
    return std::vector<float>(pcm.begin(), pcm.begin() + std::min(n, count));
  };
  if (frame <= 0 || n < frame) return head_of(tail);

  const int num_frames = (n - frame) / frame + 1;
  int index = num_frames - 1;
  while (index >= 0) {
    const float* data = pcm.data() + static_cast<size_t>(index) * frame;
    float sum = 0.0f;
    for (int i = 0; i < frame; ++i) sum += std::fabs(data[i]);
    if (sum / static_cast<float>(frame) > threshold) break;
    --index;
  }
  if (index < 0) return head_of(std::min(num_frames * frame, tail));
  const int cut = std::min(num_frames * frame, (index + 1) * frame + tail);
  return std::vector<float>(pcm.begin(), pcm.begin() + cut);
}

}  // namespace fornace_voice
