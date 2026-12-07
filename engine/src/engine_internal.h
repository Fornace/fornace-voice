#pragma once

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <mlx/mlx.h>

#include "model/aggregator.h"
#include "model/flow_dit.h"
#include "model/lm_trunk.h"
#include "model/vae_decoder.h"

namespace fornace_voice {

struct CachedVoice {
  std::string text;
  mlx::core::array spk_proj = mlx::core::array(0.0f);       // [1, 896]
  mlx::core::array prompt_latent = mlx::core::array(0.0f);  // [1, T_lat, 64]
  mlx::core::array prompt_hidden = mlx::core::array(0.0f);  // [1, T_lat, 896]
};

struct GenerationSettings {
  int sample_rate = 44100;
  float cfg_scale = 2.0f;
  int flow_steps = 10;
  float sigma = 0.25f;
  float temperature = 0.0f;
  float sway_sampling_coef = -1.0f;
  bool use_epss = true;
  int max_decode_steps = 1000;
  int max_cache_len = 512;
  float stop_threshold = 0.5f;
  int min_decode_steps = 4;
  float silence_frame_seconds = 0.1f;
  float silence_threshold = 1e-3f;
  float silence_tail_seconds = 0.3f;
  std::string prompt_schema = "legacy_zh";  // "legacy_zh" (v1) or "english_freeform" (v2 8-lang)
};

#ifdef FORNACE_VOICE_CPU_ONLY
// Pure-C++ background AudioVAE lane running on dedicated VendorTeam::vae_team() (3 SME2 cores)
// concurrently with NEON AR+Flow on VendorTeam::get(). Zero MLX calls on the worker thread!
struct AsyncVaeLane {
  struct Job {
    size_t lane = 0;
    std::vector<float> latents_f32;
    int n_latents = 0;
    bool flush = false;
  };
  struct Result {
    size_t lane = 0;
    std::vector<float> pcm;
    bool flush = false;
  };

  const VaeDecoder* vae = nullptr;
  std::vector<DecoderStreamState>* streams = nullptr;
  std::mutex mu;
  std::condition_variable cv_job;
  std::condition_variable cv_res;
  std::deque<Job> jobs;
  std::vector<std::deque<Result>> done_q;
  std::vector<int> in_flight;
  bool stop = false;
  bool cancelled = false;
  std::atomic<bool> full_width{false};
  std::string error;

  void set_full_width(bool v) { full_width.store(v, std::memory_order_release); }
  std::thread worker;

  AsyncVaeLane(const VaeDecoder* v, std::vector<DecoderStreamState>* s)
      : vae(v), streams(s), done_q(s->size()), in_flight(s->size(), 0) {
    worker = std::thread([this] { run(); });
  }
  ~AsyncVaeLane() { shutdown(true); }

  static void append_latent_row_f32(const mlx::core::array& lat, int row, std::vector<float>& dst) {
    namespace mx = mlx::core;
    const size_t off = dst.size();
    dst.resize(off + kLatentDim);
    float* out = dst.data() + off;
    const size_t row_off = static_cast<size_t>(row) * kLatentDim;
    if (lat.dtype() == mx::bfloat16 && lat.flags().row_contiguous) {
      const uint16_t* src =
          reinterpret_cast<const uint16_t*>(lat.data<mx::bfloat16_t>()) + row_off;
      for (int i = 0; i < kLatentDim; ++i) {
        uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(out + i, &u, sizeof(float));
      }
    } else if (lat.dtype() == mx::float32 && lat.flags().row_contiguous) {
      std::memcpy(out, lat.data<float>() + row_off, kLatentDim * sizeof(float));
    } else {
      mx::array f = mx::contiguous(mx::astype(lat, mx::float32));
      mx::eval(f);
      std::memcpy(out, f.data<float>() + row_off, kLatentDim * sizeof(float));
    }
  }

  void enqueue(size_t lane, std::vector<float>&& lats, int n_lat, bool flush) {
    std::lock_guard<std::mutex> lk(mu);
    ++in_flight[lane];
    jobs.push_back(Job{lane, std::move(lats), n_lat, flush});
    cv_job.notify_one();
  }

  bool try_pop(size_t lane, Result& out) {
    std::lock_guard<std::mutex> lk(mu);
    if (!error.empty()) throw std::runtime_error(error);
    if (done_q[lane].empty()) return false;
    out = std::move(done_q[lane].front());
    done_q[lane].pop_front();
    return true;
  }

  bool wait_pop(size_t lane, Result& out) {
    std::unique_lock<std::mutex> lk(mu);
    cv_res.wait(lk, [&] {
      return !error.empty() || !done_q[lane].empty() || in_flight[lane] == 0;
    });
    if (!error.empty()) throw std::runtime_error(error);
    if (done_q[lane].empty()) return false;
    out = std::move(done_q[lane].front());
    done_q[lane].pop_front();
    return true;
  }

  void shutdown(bool cancel) {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (cancel) {
        cancelled = true;
        jobs.clear();
      }
      stop = true;
    }
    cv_job.notify_one();
    if (worker.joinable()) worker.join();
  }

 private:
  void run() {
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_job.wait(lk, [&] { return stop || !jobs.empty(); });
        if (cancelled) return;
        if (jobs.empty()) {
          if (stop) return;
          continue;
        }
        job = std::move(jobs.front());
        jobs.pop_front();
      }
      std::vector<float> pcm;
      try {
        if (!vae->decode_latents_pure_cpu(job.latents_f32.data(), job.n_latents,
                                          (*streams)[job.lane], pcm, job.flush,
                                          full_width.load(std::memory_order_acquire))) {
          throw std::runtime_error("AsyncVaeLane: decode_latents_pure_cpu returned false");
        }
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        error = e.what();
        --in_flight[job.lane];
        cv_res.notify_all();
        return;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        done_q[job.lane].push_back(Result{job.lane, std::move(pcm), job.flush});
        --in_flight[job.lane];
      }
      cv_res.notify_all();
    }
  }
};
#endif

}  // namespace fornace_voice

struct fv_engine {
  std::string model_dir;
  // Length of every spliced piece of the last synthesis (fv_last_piece_seconds). The rhythm scheduler runs one
  // synthesis per clause and keeps the list across them (fv_internal_piece_log).
  std::vector<float> piece_seconds;
  bool piece_seconds_keep = false;
  mlx::core::Dtype dtype = mlx::core::bfloat16;
  fornace_voice::GenerationSettings gen;
  fornace_voice::LmBackbone llm;
  fornace_voice::LatentAggregator aggregator;
  fornace_voice::FlowDiT flow;  // fuses `aggregator` into its compiled graphs
  fornace_voice::VaeDecoder vae;
  std::unordered_map<std::string, fornace_voice::CachedVoice> voices;
};
