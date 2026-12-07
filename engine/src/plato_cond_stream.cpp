// Pure-C external 896-d FlowDiT conditioning stream (e.g. Scintilla PLATOKEY v2).
// Reuses the loaded fv_engine_t (packed Q8_0 FlowDiT + LatentAggregator + SME2 AudioVAE +
// stop_head) while bypassing Lm trunk execution completely. Zero Objective-C++ or Scintilla deps.

#include "fornace_voice.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <mlx/device.h>
#include <mlx/mlx.h>

#include "common/util.h"
#include "engine_internal.h"

namespace mx = mlx::core;

namespace {

inline float resolve_f(float v, float fallback) {
  return std::isfinite(v) ? v : fallback;
}

inline int resolve_i(int v, int fallback) {
  return (v == FV_GENERATION_INHERIT_INT) ? fallback : v;
}

inline void copy_array_to_f32(const mx::array& arr, int count, float* dst) {
  if (!dst) return;
  if (arr.dtype() == mx::bfloat16 && arr.flags().row_contiguous) {
    const uint16_t* src = reinterpret_cast<const uint16_t*>(arr.data<mx::bfloat16_t>());
    for (int i = 0; i < count; ++i) {
      uint32_t u = static_cast<uint32_t>(src[i]) << 16;
      std::memcpy(dst + i, &u, sizeof(float));
    }
  } else if (arr.dtype() == mx::float32 && arr.flags().row_contiguous) {
    std::memcpy(dst, arr.data<float>(), static_cast<size_t>(count) * sizeof(float));
  } else {
    mx::array f = mx::contiguous(mx::astype(arr, mx::float32));
    mx::eval(f);
    std::memcpy(dst, f.data<float>(), static_cast<size_t>(count) * sizeof(float));
  }
}

inline float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      // Subnormal FP16 -> normalized FP32
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

inline void convert_fp16_to_f32(const uint16_t* src, int n, float* dst) {
  int i = 0;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  for (; i + 4 <= n; i += 4) {
    float16x4_t vh = vld1_f16(reinterpret_cast<const __fp16*>(src + i));
    float32x4_t vf = vcvt_f32_f16(vh);
    vst1q_f32(dst + i, vf);
  }
#endif
  for (; i < n; ++i) {
    dst[i] = fp16_bits_to_f32(src[i]);
  }
}

}  // namespace

struct fv_cond_stream {
  fv_engine_t* eng = nullptr;
  fv_pcm_chunk_cb_t cb = nullptr;
  void* user = nullptr;

  float cfg_scale = 2.0f;
  int flow_steps = 2;
  float sigma = 0.25f;
  float temperature = 0.0f;
  uint64_t seed = 42;
  int first_grain_ticks = 1;
  int steady_grain_ticks = 10;
  bool trim_silence = false;
  bool use_native_stop = true;
  bool use_compiled_meanflow = false;
  bool use_compiled_flow = false;
  std::optional<mx::array> guidance;

  mx::array lat_hist = mx::array(0.0f);
  int step = 0;
  int emit_seq = 0;
  int ticks_in_grain = 0;
  int opening_emits_done = 0;
  int opening_sync_target = 2;
  size_t streamed_samples = 0;
  double flow_ms = 0.0;
  double vae_ms = 0.0;
  double t_begin_ms = 0.0;
  bool aborted = false;
  bool finished = false;

  fornace_voice::DecoderStreamState vae_stream;
  std::vector<float> grain_pcm;
  std::vector<float> tick_pcm;

#ifdef FORNACE_VOICE_CPU_ONLY
  bool use_async_vae = false;
  int async_vae_chunk = 10;
  std::vector<fornace_voice::DecoderStreamState> async_streams;
  std::unique_ptr<fornace_voice::AsyncVaeLane> async_vae;
  std::vector<float> pending_lats_f32;
  int pending_lats_cnt = 0;
#endif
};

extern "C" fv_cond_stream_opts_t fv_cond_stream_opts_default(void) {
  fv_cond_stream_opts_t o{};
  o.cfg_scale = FV_GENERATION_INHERIT_FLOAT;
  o.flow_steps = FV_GENERATION_INHERIT_INT;
  o.sigma = FV_GENERATION_INHERIT_FLOAT;
  o.temperature = FV_GENERATION_INHERIT_FLOAT;
  o.seed = 42;
#ifdef FORNACE_VOICE_CPU_ONLY
  o.emit_ticks = 1;
#else
  o.emit_ticks = 2;
#endif
  o.trim_silence = 0;
  o.use_native_stop = 1;
  return o;
}

extern "C" fv_cond_stream_t* fv_cond_stream_begin(fv_engine_t* eng,
                                                    const fv_cond_stream_opts_t* opts_in,
                                                    fv_pcm_chunk_cb_t cb, void* user,
                                                    char* err_buf, size_t err_cap) {
  if (!eng || !cb) {
    fornace_voice::set_err(err_buf, err_cap, "fv_cond_stream_begin: eng and cb must be non-null");
    return nullptr;
  }
  try {
    const fv_cond_stream_opts_t opts = opts_in ? *opts_in : fv_cond_stream_opts_default();
    const fornace_voice::GenerationSettings& g = eng->gen;

    auto s = std::make_unique<fv_cond_stream>();
    s->eng = eng;
    s->cb = cb;
    s->user = user;
    s->cfg_scale = resolve_f(opts.cfg_scale, g.cfg_scale);
    s->flow_steps = resolve_i(opts.flow_steps, g.flow_steps);
    s->sigma = resolve_f(opts.sigma, g.sigma);
    s->temperature = resolve_f(opts.temperature, g.temperature);
    s->seed = opts.seed ? opts.seed : 42ULL;
    s->trim_silence = (opts.trim_silence != 0);
    s->use_native_stop = (opts.use_native_stop != 0);

    if (s->flow_steps <= 0 || s->flow_steps > 200) {
      throw std::invalid_argument("fv_cond_stream_begin: flow_steps must be in [1, 200]");
    }
    if (s->cfg_scale < 0.0f) {
      throw std::invalid_argument("fv_cond_stream_begin: cfg_scale must be >= 0");
    }

    const bool is_cpu = (mx::default_device() == mx::Device::cpu);
    s->first_grain_ticks = (opts.emit_ticks > 0) ? opts.emit_ticks : (is_cpu ? 1 : 2);
    s->opening_sync_target = (s->first_grain_ticks == 1) ? 2 : 1;
    s->steady_grain_ticks = std::max(s->first_grain_ticks, is_cpu ? 10 : 4);

    s->use_compiled_meanflow =
        (eng->dtype != mx::float32) &&
        eng->flow.has_meanflow() &&
        (s->flow_steps == 1 || s->flow_steps == 2) &&
        (s->temperature <= 0.0f);
    s->use_compiled_flow =
        s->use_compiled_meanflow ||
        ((eng->dtype != mx::float32) &&
         fornace_voice::FlowDiT::has_compiled_graph(s->flow_steps) &&
         (s->temperature <= 0.0f) &&
         g.use_epss &&
         (g.sway_sampling_coef == fornace_voice::FlowDiT::kCompiledSwayCoef));

    if (s->use_compiled_meanflow && is_cpu) {
      s->guidance = eng->flow.meanflow_guidance(s->cfg_scale);
      mx::eval(*s->guidance);
    }

    mx::random::seed(s->seed);
    s->lat_hist = mx::zeros({1, 1, fornace_voice::kLatentDim}, eng->dtype);
    mx::eval(s->lat_hist);
    s->grain_pcm.reserve(static_cast<size_t>(s->steady_grain_ticks) * fornace_voice::kTickSamples);
    s->t_begin_ms = fornace_voice::now_ms();

#ifdef FORNACE_VOICE_CPU_ONLY
    if (is_cpu && eng->vae.can_decode_pure_cpu() &&
        !(std::getenv("FORNACE_VOICE_ASYNC_VAE") && std::atoi(std::getenv("FORNACE_VOICE_ASYNC_VAE")) == 0)) {
      s->use_async_vae = true;
      if (const char* e = std::getenv("FORNACE_VOICE_ASYNC_VAE_CHUNK"); e && *e) {
        int v = std::atoi(e);
        if (v >= 4 && v <= 36) s->async_vae_chunk = v;
      }
      s->async_streams.resize(1);
      s->async_vae = std::make_unique<fornace_voice::AsyncVaeLane>(&eng->vae, &s->async_streams);
    }
#endif
    return s.release();
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    return nullptr;
  }
}

namespace {

int flush_cond_stream(fv_cond_stream_t* s) {
  const fornace_voice::GenerationSettings& g = s->eng->gen;
  const double t_f0 = fornace_voice::now_ms();
#ifdef FORNACE_VOICE_CPU_ONLY
  if (s->use_async_vae && s->async_vae) {
    s->async_vae->set_full_width(true);
    if (s->step > 0) {
      s->async_vae->enqueue(0, std::move(s->pending_lats_f32), s->pending_lats_cnt, true);
      s->pending_lats_f32.clear();
      s->pending_lats_cnt = 0;

      fornace_voice::AsyncVaeLane::Result res;
      while (s->async_vae->wait_pop(0, res)) {
        if (!res.pcm.empty()) {
          if (!res.flush) {
            const int cont = s->cb(res.pcm.data(), res.pcm.size(), g.sample_rate,
                                   s->emit_seq++, 0, s->user);
            s->streamed_samples += res.pcm.size();
            if (!cont) {
              s->aborted = true;
              break;
            }
          } else {
            s->grain_pcm.insert(s->grain_pcm.end(), res.pcm.begin(), res.pcm.end());
          }
        }
        if (res.flush) break;
      }
    }
    s->async_vae->shutdown(s->aborted);
    s->async_vae.reset();
    s->vae_ms += fornace_voice::now_ms() - t_f0;
  } else
#endif
  {
    if (s->step > 0) {
      s->eng->vae.decode_flush_80ms(s->vae_stream, s->tick_pcm);
      s->vae_ms += fornace_voice::now_ms() - t_f0;
      if (!s->tick_pcm.empty()) {
        s->grain_pcm.insert(s->grain_pcm.end(), s->tick_pcm.begin(), s->tick_pcm.end());
      }
    }
  }

  if (!s->aborted) {
    if (!s->grain_pcm.empty() && s->trim_silence) {
      s->grain_pcm = fornace_voice::VaeDecoder::trim_trailing_silence(
          s->grain_pcm, g.sample_rate, g.silence_threshold, g.silence_tail_seconds,
          g.silence_frame_seconds);
    }
    const int cont = s->cb(s->grain_pcm.data(), s->grain_pcm.size(), g.sample_rate,
                           s->emit_seq++, 1, s->user);
    s->streamed_samples += s->grain_pcm.size();
    s->grain_pcm.clear();
    if (!cont) s->aborted = true;
  }
  s->finished = true;
  return 0;
}

}  // namespace

extern "C" int fv_cond_stream_step_f32(fv_cond_stream_t* s, const float* cond_896,
                                        int is_final, float* out_stop_prob,
                                        float* out_latent_64, float* out_next_embed_896,
                                        char* err_buf, size_t err_cap) {
  if (!s) {
    fornace_voice::set_err(err_buf, err_cap, "fv_cond_stream_step_f32: null stream");
    return -1;
  }
  if (s->finished || s->aborted) {
    return 0;
  }
  if (!cond_896) {
    if (is_final) {
      try {
        return flush_cond_stream(s);
      } catch (const std::exception& e) {
        fornace_voice::set_err(err_buf, err_cap, e.what());
        s->finished = true;
        return -1;
      }
    }
    fornace_voice::set_err(err_buf, err_cap, "fv_cond_stream_step_f32: null cond_896 with is_final=0");
    return -1;
  }

  for (int i = 0; i < fornace_voice::kLmHidden; ++i) {
    if (!std::isfinite(cond_896[i])) {
      fornace_voice::set_err(err_buf, err_cap,
                    "fv_cond_stream_step_f32: non-finite value in cond_896 at index " +
                        std::to_string(i));
      return -1;
    }
  }

  try {
    fv_engine_t* eng = s->eng;
    const fornace_voice::GenerationSettings& g = eng->gen;

    const double t0 = fornace_voice::now_ms();
    mx::array z_f32(cond_896, {1, 1, fornace_voice::kLmHidden}, mx::float32);
    mx::array z_diff = (eng->dtype == mx::float32) ? z_f32 : mx::astype(z_f32, eng->dtype);
    mx::eval(z_diff);

    // Optional native stop_head evaluation directly on cond_896 (~5 us on CPU).
    if (s->use_native_stop && out_stop_prob) {
      float stop_p = 0.0f;
      if (mx::default_device() == mx::Device::cpu) {
        eng->llm.stop_probs_direct(z_diff, &stop_p, 1);
      } else {
        mx::array sp = mx::astype(mx::softmax(eng->llm.stop_logits(z_diff), std::vector<int>{0}),
                                  mx::float32);
        mx::eval(sp);
        stop_p = sp.data<float>()[1];
      }
      if (!std::isfinite(stop_p)) {
        throw std::runtime_error("fv_cond_stream_step_f32: non-finite native stop_prob");
      }
      *out_stop_prob = stop_p;
    }

    mx::array noise = mx::random::normal({1, 1, fornace_voice::kLatentDim}, eng->dtype);
    mx::array sampled = mx::array(0.0f);
    mx::array next_embeds = mx::array(0.0f);

    if (s->use_compiled_flow) {
      auto pair = eng->flow.sample_and_aggregate_compiled(
          z_diff, s->lat_hist, noise, s->flow_steps, s->cfg_scale,
          s->guidance ? &*s->guidance : nullptr);
      sampled = pair.first;
      next_embeds = pair.second;
    } else {
      sampled = eng->flow.sample_latent(z_diff, s->lat_hist, noise, s->flow_steps, s->cfg_scale,
                                        s->sigma, s->temperature, g.sway_sampling_coef, g.use_epss);
      if (out_next_embed_896) {
        next_embeds = eng->aggregator.aggregate(sampled);
      }
    }

    if (out_next_embed_896) {
      mx::eval({sampled, next_embeds});
      copy_array_to_f32(next_embeds, fornace_voice::kLmHidden, out_next_embed_896);
    } else {
      mx::eval(sampled);
    }
    if (out_latent_64) {
      copy_array_to_f32(sampled, fornace_voice::kLatentDim, out_latent_64);
    }
    s->flow_ms += fornace_voice::now_ms() - t0;

    s->lat_hist = sampled;
    [[maybe_unused]] const int cur_step = s->step++;

#ifdef FORNACE_VOICE_CPU_ONLY
    if (s->use_async_vae && s->async_vae) {
      fornace_voice::AsyncVaeLane::append_latent_row_f32(sampled, 0, s->pending_lats_f32);
      ++s->pending_lats_cnt;
      if (cur_step > 0) ++s->ticks_in_grain;

      // Drain any completed async AudioVAE chunks before enqueueing new work.
      fornace_voice::AsyncVaeLane::Result res;
      while (!is_final && s->async_vae->try_pop(0, res)) {
        if (!res.pcm.empty()) {
          const int cont = s->cb(res.pcm.data(), res.pcm.size(), g.sample_rate,
                                 s->emit_seq++, 0, s->user);
          s->streamed_samples += res.pcm.size();
          if (!cont) {
            s->aborted = true;
            break;
          }
        }
      }
      if (s->aborted) {
        s->async_vae->shutdown(true);
        s->async_vae.reset();
        s->finished = true;
        return 0;
      }

      if (is_final) {
        return flush_cond_stream(s);
      }

      if (s->opening_emits_done < s->opening_sync_target &&
          s->ticks_in_grain >= s->first_grain_ticks) {
        const double t_v0 = fornace_voice::now_ms();
        s->grain_pcm.clear();
        eng->vae.decode_latents_pure_cpu(s->pending_lats_f32.data(), s->pending_lats_cnt,
                                         s->async_streams[0], s->grain_pcm,
                                         /*flush=*/false, /*full_width=*/true);
        s->vae_ms += fornace_voice::now_ms() - t_v0;
        s->pending_lats_f32.clear();
        s->pending_lats_cnt = 0;
        s->ticks_in_grain = 0;
        ++s->opening_emits_done;
        if (!s->grain_pcm.empty()) {
          const int cont = s->cb(s->grain_pcm.data(), s->grain_pcm.size(), g.sample_rate,
                                 s->emit_seq++, 0, s->user);
          s->streamed_samples += s->grain_pcm.size();
          s->grain_pcm.clear();
          if (!cont) {
            s->aborted = true;
            s->async_vae->shutdown(true);
            s->async_vae.reset();
            s->finished = true;
            return 0;
          }
        }
      } else if (s->opening_emits_done >= s->opening_sync_target &&
                 s->pending_lats_cnt >= s->async_vae_chunk) {
        s->async_vae->enqueue(0, std::move(s->pending_lats_f32), s->pending_lats_cnt, false);
        s->pending_lats_f32.clear();
        s->pending_lats_cnt = 0;
        s->ticks_in_grain = 0;
      }
      return 1;
    }
#endif

    const double t_v0 = fornace_voice::now_ms();
    eng->vae.decode_tick_80ms(sampled, s->vae_stream, s->tick_pcm);
    s->vae_ms += fornace_voice::now_ms() - t_v0;
    if (!s->tick_pcm.empty()) {
      s->grain_pcm.insert(s->grain_pcm.end(), s->tick_pcm.begin(), s->tick_pcm.end());
      s->ticks_in_grain += static_cast<int>(s->tick_pcm.size()) / fornace_voice::kTickSamples;
      const bool onset_pair = (s->first_grain_ticks == 1 && s->opening_emits_done == 1);
      const int target = (s->opening_emits_done == 0 || onset_pair) ? s->first_grain_ticks
                                                                    : s->steady_grain_ticks;
      if (!is_final && s->ticks_in_grain >= target) {
        const int cont = s->cb(s->grain_pcm.data(), s->grain_pcm.size(), g.sample_rate,
                               s->emit_seq++, 0, s->user);
        s->streamed_samples += s->grain_pcm.size();
        s->grain_pcm.clear();
        s->ticks_in_grain = 0;
        ++s->opening_emits_done;
        if (!cont) {
          s->aborted = true;
          s->finished = true;
          return 0;
        }
      }
    }
    if (is_final) {
      return flush_cond_stream(s);
    }
    return 1;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    s->finished = true;
    return -1;
  }
}

extern "C" int fv_cond_stream_step_f16(fv_cond_stream_t* s, const uint16_t* cond_896_fp16,
                                        int is_final, float* out_stop_prob,
                                        float* out_latent_64, float* out_next_embed_896,
                                        char* err_buf, size_t err_cap) {
  if (!cond_896_fp16) {
    return fv_cond_stream_step_f32(s, nullptr, is_final, out_stop_prob, out_latent_64,
                                    out_next_embed_896, err_buf, err_cap);
  }
  float buf[fornace_voice::kLmHidden];
  convert_fp16_to_f32(cond_896_fp16, fornace_voice::kLmHidden, buf);
  return fv_cond_stream_step_f32(s, buf, is_final, out_stop_prob, out_latent_64,
                                  out_next_embed_896, err_buf, err_cap);
}

extern "C" void fv_cond_stream_end(fv_cond_stream_t* s) {
  if (!s) return;
#ifdef FORNACE_VOICE_CPU_ONLY
  if (s->async_vae) {
    s->async_vae->shutdown(true);
    s->async_vae.reset();
  }
#endif
  delete s;
}

extern "C" int fv_synthesize_from_cond_f32(fv_engine_t* eng, const float* cond_n_x_896,
                                            int n_steps, const fv_cond_stream_opts_t* opts_in,
                                            fv_pcm_chunk_cb_t cb, void* user,
                                            fv_result_t* out_summary,
                                            char* err_buf, size_t err_cap) {
  if (!eng || !cond_n_x_896 || n_steps <= 0 || (!cb && !out_summary)) {
    fornace_voice::set_err(err_buf, err_cap,
                  "fv_synthesize_from_cond_f32: invalid arguments (eng, cond_n_x_896, n_steps>0, cb or out_summary required)");
    return 0;
  }

  std::vector<float> collected;
  struct Collector {
    fv_pcm_chunk_cb_t user_cb = nullptr;
    void* user_ctx = nullptr;
    std::vector<float>* pcm = nullptr;
  } col{cb, user, cb ? nullptr : &collected};

  auto trampoline = [](const float* pcm, size_t n, int sr, int seq, int is_final, void* u) -> int {
    auto* c = static_cast<Collector*>(u);
    if (c->pcm && pcm && n > 0) {
      c->pcm->insert(c->pcm->end(), pcm, pcm + n);
    }
    if (c->user_cb) {
      return c->user_cb(pcm, n, sr, seq, is_final, c->user_ctx);
    }
    return 1;
  };

  fv_cond_stream_opts_t opts = opts_in ? *opts_in : fv_cond_stream_opts_default();
  fv_cond_stream_t* s = fv_cond_stream_begin(eng, &opts, trampoline, &col, err_buf, err_cap);
  if (!s) return 0;

  const fornace_voice::GenerationSettings& g = eng->gen;
  int rc = 1;
  for (int i = 0; i < n_steps; ++i) {
    const float* row = cond_n_x_896 + static_cast<size_t>(i) * fornace_voice::kLmHidden;
    const bool last_row = (i + 1 == n_steps);
    float stop_p = 0.0f;
    // When use_native_stop=1, check stop_head first (if >= min_decode_steps) so we can pass is_final=1 on the stop step.
    bool stop_now = last_row;
    if (!stop_now && s->use_native_stop && i >= g.min_decode_steps) {
      mx::array z_f32(row, {1, 1, fornace_voice::kLmHidden}, mx::float32);
      mx::array z_diff = (eng->dtype == mx::float32) ? z_f32 : mx::astype(z_f32, eng->dtype);
      mx::eval(z_diff);
      if (mx::default_device() == mx::Device::cpu) {
        eng->llm.stop_probs_direct(z_diff, &stop_p, 1);
      } else {
        mx::array sp = mx::astype(mx::softmax(eng->llm.stop_logits(z_diff), std::vector<int>{0}),
                                  mx::float32);
        mx::eval(sp);
        stop_p = sp.data<float>()[1];
      }
      if (std::isfinite(stop_p) && stop_p > g.stop_threshold) stop_now = true;
    }
    rc = fv_cond_stream_step_f32(s, row, stop_now ? 1 : 0, &stop_p, nullptr, nullptr,
                                  err_buf, err_cap);
    if (rc < 0) {
      fv_cond_stream_end(s);
      return 0;
    }
    if (rc == 0) break;
  }

  if (out_summary) {
    std::memset(out_summary, 0, sizeof(*out_summary));
    const double total_ms = fornace_voice::now_ms() - s->t_begin_ms;
    out_summary->sample_rate = g.sample_rate;
    out_summary->num_samples = s->streamed_samples;
    out_summary->latent_steps = s->step;
    out_summary->text_fragments = 1;
    out_summary->prefill_ms = 0.0;
    out_summary->ar_flow_ms = s->flow_ms;
    out_summary->vae_decode_ms = s->vae_ms;
    out_summary->total_ms = total_ms;
    out_summary->duration_s = static_cast<double>(s->streamed_samples) / g.sample_rate;
    out_summary->rtf =
        (out_summary->duration_s > 0.0) ? ((total_ms / 1000.0) / out_summary->duration_s) : 0.0;
    if (!cb && !collected.empty()) {
      float* buf = static_cast<float*>(std::malloc(collected.size() * sizeof(float)));
      if (!buf) {
        fv_cond_stream_end(s);
        fornace_voice::set_err(err_buf, err_cap, "fv_synthesize_from_cond_f32: malloc failed");
        return 0;
      }
      std::memcpy(buf, collected.data(), collected.size() * sizeof(float));
      out_summary->pcm = buf;
      out_summary->num_samples = collected.size();
    }
  }

  fv_cond_stream_end(s);
  return 1;
}
