#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fornace_voice {
// Dedicated adaptive-spin-then-park workers preserve Accelerate's per-thread
// settings without disturbing the MLX caller. Short spin (~100 us) eliminates
// kernel futex wakeups between consecutive layers; CV park drops idle CPU to 0%.
// An all-worker completion fence guarantees no worker reads job fields after return.
class VendorTeam {
 public:
  static constexpr size_t width = 12;
  using Apply = void (*)(void*, size_t);

  static VendorTeam& get() {
    static VendorTeam team([]() -> size_t {
      size_t w = 12;
      if (const char* e = std::getenv("FORNACE_VOICE_CPU_THREADS"); e && *e) {
        int v = std::atoi(e);
        if (v >= 1 && v <= 12) w = static_cast<size_t>(v);
      }
      return std::min(w, detect_width());
    }());
    return team;
  }

  // Dedicated background SME2 AudioVAE worker pool (independent of AR+Flow NEON VendorTeam::get()).
  static VendorTeam& vae_team() {
    static VendorTeam team([]() -> size_t {
      size_t w = 3;
      if (const char* e = std::getenv("FORNACE_VOICE_VAE_THREADS"); e && *e) {
        int v = std::atoi(e);
        if (v >= 1 && v <= 12) w = static_cast<size_t>(v);
      }
      return std::min(w, detect_width());
    }());
    return team;
  }

  size_t size() const { return nthreads_; }

  static std::atomic<size_t>& vae_busy_counter() {
    static std::atomic<size_t> c{0};
    return c;
  }

  struct VaeBusyGuard {
    bool active;
    VaeBusyGuard(bool on, size_t n) : active(on) {
      if (active) vae_busy_counter().fetch_add(n, std::memory_order_release);
    }
    ~VaeBusyGuard() {
      if (active) vae_busy_counter().store(0, std::memory_order_release);
    }
  };

  // Dynamic P-core-budgeted width for AR+Flow when AudioVAE is running on vae_team():
  // When vae_team() is idle -> full width (12 P-cores).
  // When vae_team() is active on V threads -> max(2, nthreads_ - V) so total active threads <= 12 P-cores!
  size_t active_size() const {
    static const bool throttle = (std::getenv("FORNACE_VOICE_THROTTLE_AR") && std::atoi(std::getenv("FORNACE_VOICE_THROTTLE_AR")) != 0);
    if (!throttle) return nthreads_;
    const size_t busy = vae_busy_counter().load(std::memory_order_acquire);
    if (busy == 0) return nthreads_;
    return (nthreads_ > busy + 2) ? (nthreads_ - busy) : std::min<size_t>(nthreads_, 2);
  }

  void run(void* context, Apply apply) { run(nthreads_, context, apply); }

  void run(size_t active, void* context, Apply apply) {
    if (active <= 1 || nthreads_ <= 1) {
      apply(context, 0);
      return;
    }
    std::lock_guard<std::mutex> lock(call_);
    if (failed_.load(std::memory_order_relaxed)) {
      throw std::runtime_error("setting private CPU worker BLAS threading failed");
    }
    const size_t use = std::min(active, nthreads_);
    context_ = context;
    apply_ = apply;
    active_ = use;
    done_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);
    if (sleeping_.load(std::memory_order_acquire) > 0) {
      std::lock_guard<std::mutex> lk(cv_mtx_);
      cv_.notify_all();
    }
    // Caller participates as lane 0; protect its Accelerate threading setting.
    const auto prev_blas = BLASGetThreading();
    const bool changed = (prev_blas != BLAS_THREADING_SINGLE_THREADED);
    if (changed) BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    apply(context, 0);
    if (changed) BLASSetThreading(prev_blas);

    const size_t expect = nthreads_ - 1;
    while (done_.load(std::memory_order_acquire) < expect) {
      __builtin_arm_yield();
    }
    if (failed_.load(std::memory_order_relaxed)) {
      throw std::runtime_error("setting private CPU worker BLAS threading failed");
    }
  }

  ~VendorTeam() {
    // Serialize teardown against any in-flight VendorTeam::run() on another thread.
    std::lock_guard<std::mutex> lock(call_);
    stop_.store(true, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(cv_mtx_);
      cv_.notify_all();
    }
    for (auto& t : workers_) t.join();
  }

 private:
  static constexpr int kSpinIters = 2500;

  static size_t detect_width() {
    int n = 1;
    size_t len = sizeof(n);
    if (sysctlbyname("hw.ncpu", &n, &len, nullptr, 0) != 0 || n < 1) n = 1;
    return std::min<size_t>(width, static_cast<size_t>(n));
  }

  size_t nthreads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex call_;
  std::mutex cv_mtx_;
  std::condition_variable cv_;
  alignas(128) std::atomic<uint64_t> epoch_{0};
  alignas(128) std::atomic<size_t> done_{0};
  alignas(128) std::atomic<size_t> sleeping_{0};
  std::atomic<bool> stop_{false};
  std::atomic<bool> failed_{false};
  Apply apply_{nullptr};
  void* context_{nullptr};
  size_t active_{1};

  explicit VendorTeam(size_t n) : nthreads_(n) {
    workers_.reserve(nthreads_ > 1 ? nthreads_ - 1 : 0);
    for (size_t i = 1; i < nthreads_; ++i) {
      workers_.emplace_back([this, i] {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        if (BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) != 0) {
          failed_.store(true, std::memory_order_relaxed);
        }
        uint64_t seen = 0;
        for (;;) {
          uint64_t g = epoch_.load(std::memory_order_acquire);
          if (g == seen) {
            bool woke = false;
            for (int spin = 0; spin < kSpinIters; ++spin) {
              __builtin_arm_yield();
              g = epoch_.load(std::memory_order_acquire);
              if (g != seen) {
                woke = true;
                break;
              }
            }
            if (!woke) {
              sleeping_.fetch_add(1, std::memory_order_acq_rel);
              std::unique_lock<std::mutex> lk(cv_mtx_);
              cv_.wait(lk, [&] {
                return stop_.load(std::memory_order_relaxed) ||
                       epoch_.load(std::memory_order_acquire) != seen;
              });
              sleeping_.fetch_sub(1, std::memory_order_relaxed);
              g = epoch_.load(std::memory_order_acquire);
            }
          }
          seen = g;
          if (stop_.load(std::memory_order_relaxed)) break;
          if (!failed_.load(std::memory_order_relaxed) && i < active_) {
            apply_(context_, i);
          }
          done_.fetch_add(1, std::memory_order_release);
        }
      });
    }
  }
};
}  // namespace fornace_voice
#endif
