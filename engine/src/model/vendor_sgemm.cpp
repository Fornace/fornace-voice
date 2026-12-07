#include "model/dit_block.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include <Accelerate/Accelerate.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "model/cpu_caps.h"
#include "model/dit_native_kernels.h"
#include "model/vendor_team.h"

namespace fornace_voice {
namespace mx = mlx::core;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

bool has_ordered_sme64() { return cpu_caps::has_sme2(); }

namespace {

inline mx::array ensure_nk_bf16(const mx::array& w_kn) {
  // dit_weight(..., transpose=true) returns a transposed view of a contiguous [N, K] array
  // with strides {1, K}. Reuse it with zero copy when possible.
  const int k = w_kn.shape(0);
  if (w_kn.dtype() == mx::bfloat16 && w_kn.ndim() == 2 && w_kn.strides()[0] == 1 &&
      w_kn.strides()[1] == k) {
    return w_kn;
  }
  return mx::contiguous(mx::transpose(w_kn, {1, 0}));
}

inline void copy_input_f32(const mx::array& src, float* dst, int m, int k) {
  const float* p = src.data<float>();
  if (src.flags().row_contiguous) {
    std::memcpy(dst, p, static_cast<size_t>(m) * k * sizeof(float));
    return;
  }
  const int64_t sr = src.strides()[1];
  const int64_t sc = src.strides()[2];
  for (int r = 0; r < m; ++r) {
    float* out = dst + static_cast<size_t>(r) * k;
    const float* in = p + static_cast<size_t>(r) * sr;
    if (sc == 1) {
      std::memcpy(out, in, static_cast<size_t>(k) * sizeof(float));
    } else {
      for (int c = 0; c < k; ++c) out[c] = in[static_cast<size_t>(c) * sc];
    }
  }
}

inline void copy_input_bf16(const mx::array& src, uint16_t* dst, int m, int k) {
  const uint16_t* p = reinterpret_cast<const uint16_t*>(src.data<mx::bfloat16_t>());
  if (src.flags().row_contiguous) {
    std::memcpy(dst, p, static_cast<size_t>(m) * k * sizeof(uint16_t));
    return;
  }
  const int64_t sr = src.strides()[1];
  const int64_t sc = src.strides()[2];
  for (int r = 0; r < m; ++r) {
    uint16_t* out = dst + static_cast<size_t>(r) * k;
    const uint16_t* in = p + static_cast<size_t>(r) * sr;
    if (sc == 1) {
      std::memcpy(out, in, static_cast<size_t>(k) * sizeof(uint16_t));
    } else {
      for (int c = 0; c < k; ++c) out[c] = in[static_cast<size_t>(c) * sc];
    }
  }
}

class ShardSG final : public mx::UnaryPrimitive {
 public:
  explicit ShardSG(mx::Stream s) : mx::UnaryPrimitive(s) {}

  void eval_cpu(const std::vector<mx::array>& ins, mx::array& out) override {
    const auto& x = ins[0];
    const auto& w = ins[1];
    const auto& b = ins[2];
    const int k = x.shape(-1);
    const int m = static_cast<int>(x.size() / k);
    const bool packed = (w.ndim() == 3);
    const int n = packed ? (w.shape(0) * w.shape(2)) : w.shape(1);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    for (const auto& a : ins) enc.set_input_array(a);
    enc.set_output_array(out);
    auto sx = x.strides()[x.ndim() - 2];
    auto sy = x.strides()[x.ndim() - 1];
    const auto* xp = x.data<float>();
    const auto* bp = b.data<float>();
    auto* yp = out.data<float>();
    const size_t t = std::min<size_t>(VendorTeam::get().size(), std::max(1, n / 16));
    if (packed) {
      const auto* wp = reinterpret_cast<const uint16_t*>(w.data<mx::bfloat16_t>());
      const int tw = w.shape(2);
      const bool row_contig = x.flags().row_contiguous;
      enc.dispatch([=] {
        std::vector<float> xbuf;
        const float* xptr = xp;
        if (!row_contig) {
          xbuf.resize(static_cast<size_t>(m) * k);
          for (int r = 0; r < m; ++r)
            for (int c = 0; c < k; ++c)
              xbuf[static_cast<size_t>(r) * k + c] = xp[r * sx + c * sy];
          xptr = xbuf.data();
        }
        struct Job {
          const float* x;
          const uint16_t* w;
          const float* b;
          float* y;
          int m, n, k, tiles;
          std::atomic<int> cursor{0};
        } job{xptr, wp, bp, yp, m, n, k, n / tw};
        if (tw != 16) {
          throw std::runtime_error("ShardSG: expected 16-column packed BF16 panels");
        }
        VendorTeam::get().run(t, &job, [](void* p, size_t) {
          auto& a = *static_cast<Job*>(p);
          dit_native::ordered_neon16_dyn<dit_native::NeonEpilogue::Store>(
              a.x, a.w, a.b, a.y, a.m, a.n, a.k, a.cursor, a.tiles);
        });
      });
      return;
    }

    const bool xt = (sx == 1 && sy == m);
    const bool xc = (sx == k && sy == 1);
    const auto lda = xt ? sy : (xc ? sx : static_cast<int64_t>(k));
    const bool wt = (w.strides()[0] == 1 && w.strides()[1] == k);
    const bool wc = (w.strides()[0] == n && w.strides()[1] == 1);
    const auto ldb = wt ? w.strides()[1] : w.strides()[0];
    if ((!wt && !wc) || (!xt && !xc && x.ndim() > 2)) {
      throw std::runtime_error("CPU SGEMM shard expects matrix layout");
    }
    const bool widen = (w.dtype() == mx::bfloat16);
    const auto* wptr = widen ? nullptr : w.data<float>();
    const auto* w16 = widen ? reinterpret_cast<const uint16_t*>(w.data<mx::bfloat16_t>()) : nullptr;
    enc.dispatch([=] {
      std::vector<float> tmp;
      const float* A = xp;
      auto a_ld = lda;
      bool a_tr = xt;
      if (!xt && !xc) {
        tmp.resize(static_cast<size_t>(m) * k);
        for (int r = 0; r < m; ++r)
          for (int c = 0; c < k; ++c) tmp[static_cast<size_t>(r) * k + c] = xp[r * sx + c * sy];
        A = tmp.data();
        a_ld = k;
        a_tr = false;
      }
      struct Job {
        const float* A;
        const float* B;
        const uint16_t* B16;
        const float* b;
        float* C;
        int m, n, k, a_ld, b_ld;
        bool a_tr, b_tr;
        size_t t;
      } job{A, wptr, w16, bp, yp, m, n, k, static_cast<int>(a_ld), static_cast<int>(ldb), a_tr, wt,
            t};
      VendorTeam::get().run(t, &job, [](void* p, size_t i) {
        auto& a = *static_cast<Job*>(p);
        const int u = (a.n + 63) / 64;
        const int s = static_cast<int>((static_cast<size_t>(u) * i / a.t) * 64);
        const int e = std::min(a.n, static_cast<int>((static_cast<size_t>(u) * (i + 1) / a.t) * 64));
        const int c = e - s;
        if (c <= 0) return;
        for (int r = 0; r < a.m; ++r)
          std::memcpy(a.C + r * a.n + s, a.b + s, static_cast<size_t>(c) * sizeof(float));
        if (a.B16) {
          std::vector<float> tile(static_cast<size_t>(c) * a.k);
          for (int col = 0; col < c; ++col) {
            const auto* src = a.B16 + static_cast<size_t>(s + col) * a.k;
            auto* dst = tile.data() + static_cast<size_t>(col) * a.k;
            for (int q = 0; q < a.k; ++q) dst[q] = dit_native::widen_bf16(src[q]);
          }
          cblas_sgemm(CblasRowMajor, a.a_tr ? CblasTrans : CblasNoTrans, CblasTrans, a.m, c, a.k,
                      1.0f, a.A, a.a_ld, tile.data(), a.k, 1.0f, a.C + s, a.n);
          return;
        }
        const float* Bs = a.b_tr ? (a.B + static_cast<size_t>(s) * a.b_ld) : (a.B + s);
        cblas_sgemm(CblasRowMajor, a.a_tr ? CblasTrans : CblasNoTrans,
                    a.b_tr ? CblasTrans : CblasNoTrans, a.m, c, a.k, 1.0f, a.A, a.a_ld, Bs, a.b_ld,
                    1.0f, a.C + s, a.n);
      });
    });
  }

  void eval_gpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("ShardSG is CPU-only");
  }
  const char* name() const override { return "ShardSG"; }
};

struct DitStackState {
  int nblocks = 0;
  int m = 0;
  bool bf16_entry = false;
  int last_live_row = -1;
  bool compiled = false;

  std::vector<mx::array> keep_alive;
  dit_native::BlockPtrs blocks[kDitDepth];
  const float* rcos = nullptr;
  const float* rsin = nullptr;
  const uint16_t* rcos_bf16 = nullptr;
  const uint16_t* rsin_bf16 = nullptr;
  dit_native::Block0Bf16Cache b0_bf16;

  // Key for deduplicating state across eager/compiled calls
  uintptr_t key_blk0_qkv = 0;
  size_t key_first = 0;
};

struct DitStackJob {
  const DitStackState* st = nullptr;
  dit_native::StackWorkspace* ws = nullptr;
  size_t active = 1;
  dit_native::SpinBarrier bar;
  dit_native::StageCursors cur;
  std::atomic<bool> failed{false};
};

static void run_dit_stack_worker(void* ctx, size_t tid) {
  auto& j = *static_cast<DitStackJob*>(ctx);
  const auto& st = *j.st;
  auto& ws = *j.ws;
  uint64_t ph = 0;
  if (st.blocks[0].q8[0] != nullptr) {
    if (st.bf16_entry) {
      if (tid == 0) {
        for (int i = 0; i < st.m * dit_native::kH; ++i) {
          ws.cur_f32[i] = dit_native::widen_bf16(ws.cur_bf16[i]);
        }
      }
      j.bar.wait(ph);
    }
    dit_native::run_q8_blocks_worker(tid, ws, st.blocks, 0, st.nblocks, st.rcos, st.rsin,
                                     st.m, st.last_live_row, st.compiled, j.bar, ph, j.cur);
    return;
  }
  int b_start = 0;
  if (st.bf16_entry) {
    dit_native::run_block0_bf16_worker(tid, j.active, ws, st.blocks[0], st.b0_bf16,
                                       st.rcos_bf16, st.rsin_bf16, st.m, st.compiled, j.bar, ph,
                                       j.cur, j.failed);
    if (j.failed.load(std::memory_order_relaxed)) return;
    b_start = 1;
  }
  dit_native::run_fp32_blocks_worker(tid, ws, st.blocks, b_start, st.nblocks, st.rcos, st.rsin,
                                     st.m, st.last_live_row, st.compiled, j.bar, ph, j.cur);
}

static std::shared_ptr<DitStackState> get_or_build_stack_state(
    const std::vector<DitBlockWeights>& blocks, size_t first_block, const mx::array& rope_cos,
    const mx::array& rope_sin, const mx::array& rope_cos_bf16, const mx::array& rope_sin_bf16,
    int m, bool bf16_entry, int last_live_row, bool compiled) {
  static std::mutex cache_mu;
  static std::vector<std::shared_ptr<DitStackState>> cache;

  const int nblocks = static_cast<int>(blocks.size() - first_block);
  const uintptr_t blk0_id = blocks[first_block].qkv_w.id();
  {
    std::lock_guard<std::mutex> lk(cache_mu);
    for (const auto& s : cache) {
      if (s->key_blk0_qkv == blk0_id && s->key_first == first_block && s->nblocks == nblocks &&
          s->m == m && s->bf16_entry == bf16_entry && s->last_live_row == last_live_row &&
          s->compiled == compiled) {
        return s;
      }
    }
  }

  auto st = std::make_shared<DitStackState>();
  st->nblocks = nblocks;
  st->m = m;
  st->bf16_entry = bf16_entry;
  st->last_live_row = last_live_row;
  st->compiled = compiled;
  st->key_blk0_qkv = blk0_id;
  st->key_first = first_block;

  std::vector<mx::array> eval_list;
  auto track = [&](mx::array a) -> mx::array {
    eval_list.push_back(a);
    st->keep_alive.push_back(a);
    return a;
  };

  auto rc = track(rope_cos);
  auto rs = track(rope_sin);
  auto rcb = track(rope_cos_bf16);
  auto rsb = track(rope_sin_bf16);

  std::vector<mx::array> b0_nk;
  for (int b = 0; b < nblocks; ++b) {
    const auto& bw = blocks[first_block + static_cast<size_t>(b)];
    for (int s = 0; s < 4; ++s) {
      track(bw.ordered_weights[s]);
      track(bw.promoted[s]);
    }
    track(bw.norm1_w_f32);
    track(bw.norm2_w_f32);
    if (bf16_entry && b == 0) {
      track(bw.norm1_w);
      track(bw.norm2_w);
      track(bw.qkv_b);
      track(bw.out_b);
      track(bw.ff0_b);
      track(bw.ff2_b);
      b0_nk.push_back(track(ensure_nk_bf16(bw.qkv_w)));
      b0_nk.push_back(track(ensure_nk_bf16(bw.out_w)));
      b0_nk.push_back(track(ensure_nk_bf16(bw.ff0_w)));
    }
  }
  if (!eval_list.empty()) mx::eval(eval_list);

  st->rcos = rc.data<float>();
  st->rsin = rs.data<float>();
  st->rcos_bf16 = reinterpret_cast<const uint16_t*>(rcb.data<mx::bfloat16_t>());
  st->rsin_bf16 = reinterpret_cast<const uint16_t*>(rsb.data<mx::bfloat16_t>());

  for (int b = 0; b < nblocks; ++b) {
    const auto& bw = blocks[first_block + static_cast<size_t>(b)];
    auto& dst = st->blocks[b];
    for (int s = 0; s < 4; ++s) {
      dst.w[s] = reinterpret_cast<const uint16_t*>(bw.ordered_weights[s].data<mx::bfloat16_t>());
      dst.q8[s] = bw.q8_weights ? &(*bw.q8_weights)[s] : nullptr;
      dst.sme[s] = bw.sme_weights ? &(*bw.sme_weights)[s] : nullptr;
      dst.b_f32[s] = bw.promoted[s].data<float>();
    }
    if (bw.q4_ffn_weights) {
      dst.q4_ffn[0] = &(*bw.q4_ffn_weights)[0];
      dst.q4_ffn[1] = &(*bw.q4_ffn_weights)[1];
    }
    dst.norm1_f32 = bw.norm1_w_f32.data<float>();
    dst.norm2_f32 = bw.norm2_w_f32.data<float>();
    if (bf16_entry && b == 0) {
      dst.norm1_bf16 = reinterpret_cast<const uint16_t*>(bw.norm1_w.data<mx::bfloat16_t>());
      dst.norm2_bf16 = reinterpret_cast<const uint16_t*>(bw.norm2_w.data<mx::bfloat16_t>());
      dst.b_bf16[0] = reinterpret_cast<const uint16_t*>(bw.qkv_b.data<mx::bfloat16_t>());
      dst.b_bf16[1] = reinterpret_cast<const uint16_t*>(bw.out_b.data<mx::bfloat16_t>());
      dst.b_bf16[2] = reinterpret_cast<const uint16_t*>(bw.ff0_b.data<mx::bfloat16_t>());
      dst.b_bf16[3] = reinterpret_cast<const uint16_t*>(bw.ff2_b.data<mx::bfloat16_t>());
    } else {
      dst.norm1_bf16 = nullptr;
      dst.norm2_bf16 = nullptr;
      for (int s = 0; s < 4; ++s) dst.b_bf16[s] = nullptr;
    }
  }

  if (bf16_entry) {
    const size_t nshards = VendorTeam::get().size();
    st->b0_bf16.qkv.init(reinterpret_cast<const uint16_t*>(b0_nk[0].data<mx::bfloat16_t>()), m,
                         dit_native::kH, dit_native::kQkv, nshards);
    st->b0_bf16.out.init(reinterpret_cast<const uint16_t*>(b0_nk[1].data<mx::bfloat16_t>()), m,
                         dit_native::kH, dit_native::kH, nshards);
    st->b0_bf16.ff0.init(reinterpret_cast<const uint16_t*>(b0_nk[2].data<mx::bfloat16_t>()), m,
                         dit_native::kH, dit_native::kFF, nshards);
    st->b0_bf16.sdpa.init(m);
  }

  std::lock_guard<std::mutex> lk(cache_mu);
  cache.push_back(st);
  return st;
}

class OrderedDitStack final : public mx::UnaryPrimitive {
 public:
  OrderedDitStack(mx::Stream s, std::shared_ptr<DitStackState> state)
      : mx::UnaryPrimitive(s), state_(std::move(state)) {}

  void eval_cpu(const std::vector<mx::array>& ins, mx::array& out) override {
    const auto& x = ins[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(x);
    enc.set_output_array(out);

    auto weak_x = mx::array::unsafe_weak_copy(x);
    auto weak_out = mx::array::unsafe_weak_copy(out);
    enc.dispatch([state = state_, in_x = std::move(weak_x), out_y = std::move(weak_out)]() mutable {
      const int B = in_x.shape(0);
      if (B == 1) {
        static thread_local dit_native::StackWorkspace ws;
        DitStackJob job{};
        job.st = state.get();
        job.ws = &ws;
        job.active = VendorTeam::get().active_size();
        job.bar.total = job.active;
        if (state->bf16_entry) {
          copy_input_bf16(in_x, ws.cur_bf16, state->m, dit_native::kH);
        } else {
          copy_input_f32(in_x, ws.cur_f32, state->m, dit_native::kH);
        }

        VendorTeam::get().run(job.active, &job, run_dit_stack_worker);
        if (job.failed.load(std::memory_order_relaxed)) {
          throw std::runtime_error("OrderedDitStack: BNNS filter execution failed");
        }

        float* dst = out_y.data<float>();
        const bool pruned = (state->last_live_row >= 0 && state->last_live_row < state->m);
        if (pruned) {
          const float* src = ws.cur_f32 + static_cast<size_t>(state->last_live_row) * dit_native::kH;
          for (int r = 0; r < state->m; ++r) {
            std::memcpy(dst + static_cast<size_t>(r) * dit_native::kH, src,
                        dit_native::kH * sizeof(float));
          }
        } else {
          std::memcpy(dst, ws.cur_f32,
                      static_cast<size_t>(state->m) * dit_native::kH * sizeof(float));
        }
        return;
      }

      // Batched B = 2..4 Q8 DiT stack (Aggregator)!
      struct BatchDitJob {
        const DitStackState* st = nullptr;
        dit_native::BatchStackWorkspace* ws = nullptr;
        int B = 1;
        size_t active = 1;
        dit_native::SpinBarrier bar;
        dit_native::StageCursors cur;
      };
      static thread_local dit_native::BatchStackWorkspace bws;
      const int m = state->m;
      const int64_t sb = in_x.strides(0);
      const int64_t st_s = in_x.strides(1);
      const int64_t sd = in_x.strides(2);
      if (state->bf16_entry) {
        const auto* p = reinterpret_cast<const uint16_t*>(in_x.data<mx::bfloat16_t>());
        for (int bi = 0; bi < B; ++bi) {
          for (int t = 0; t < m; ++t) {
            float* dst = bws.cur_f32 + (bi * m + t) * dit_native::kH;
            const uint16_t* row = p + static_cast<int64_t>(bi) * sb + static_cast<int64_t>(t) * st_s;
            for (int d = 0; d < dit_native::kH; ++d) {
              dst[d] = dit_native::widen_bf16(row[static_cast<int64_t>(d) * sd]);
            }
          }
        }
      } else {
        const float* p = in_x.data<float>();
        for (int bi = 0; bi < B; ++bi) {
          for (int t = 0; t < m; ++t) {
            float* dst = bws.cur_f32 + (bi * m + t) * dit_native::kH;
            const float* row = p + static_cast<int64_t>(bi) * sb + static_cast<int64_t>(t) * st_s;
            if (sd == 1) {
              std::memcpy(dst, row, dit_native::kH * sizeof(float));
            } else {
              for (int d = 0; d < dit_native::kH; ++d) dst[d] = row[static_cast<int64_t>(d) * sd];
            }
          }
        }
      }
      BatchDitJob bjob{};
      bjob.st = state.get();
      bjob.ws = &bws;
      bjob.B = B;
      bjob.active = VendorTeam::get().active_size();
      bjob.bar.total = bjob.active;
      VendorTeam::get().run(bjob.active, &bjob, [](void* ctx, size_t tid) {
        auto& j = *static_cast<BatchDitJob*>(ctx);
        uint64_t ph = 0;
        dit_native::run_q8_blocks_batch_worker(tid, j.active, *j.ws, j.st->blocks, 0, j.st->nblocks,
                                               j.st->rcos, j.st->rsin, j.B, j.st->m,
                                               j.st->last_live_row, j.bar, ph, j.cur);
      });
      float* dst = out_y.data<float>();
      const bool pruned = (state->last_live_row >= 0 && state->last_live_row < m);
      if (pruned) {
        for (int bi = 0; bi < B; ++bi) {
          const float* src = bws.live_cur_f32 + bi * dit_native::kH;
          for (int r = 0; r < m; ++r) {
            std::memcpy(dst + (bi * m + r) * dit_native::kH, src, dit_native::kH * sizeof(float));
          }
        }
      } else {
        std::memcpy(dst, bws.cur_f32, static_cast<size_t>(B * m) * dit_native::kH * sizeof(float));
      }
    });
  }

  void eval_gpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("OrderedDitStack is CPU-only");
  }

  const char* name() const override { return "OrderedDitStack"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const OrderedDitStack*>(&other);
    return o && o->state_.get() == state_.get();
  }

 private:
  std::shared_ptr<DitStackState> state_;
};

}  // namespace

mx::array vendor_sgemm(const mx::array& x, const mx::array& w, const mx::array& b) {
  auto s = x.shape();
  s.back() = (w.ndim() == 3) ? (w.shape(0) * w.shape(2)) : w.shape(1);
  return mx::array(s, mx::float32, std::make_shared<ShardSG>(mx::default_stream(mx::Device::cpu)),
                   {x, w, b});
}

mx::array dit_block_stack_cpu(const mx::array& x, const std::vector<DitBlockWeights>& blocks,
                              size_t first_block, const mx::array& rope_cos,
                              const mx::array& rope_sin, const mx::array& rope_cos_bf16,
                              const mx::array& rope_sin_bf16, int last_live_row, bool compiled) {
  const int m = x.shape(1);
  const bool bf16_entry = (x.dtype() == mx::bfloat16);
  auto state = get_or_build_stack_state(blocks, first_block, rope_cos, rope_sin, rope_cos_bf16,
                                        rope_sin_bf16, m, bf16_entry, last_live_row, compiled);
  return mx::array(x.shape(), mx::float32,
                   std::make_shared<OrderedDitStack>(mx::default_stream(mx::Device::cpu),
                                                     std::move(state)),
                   {x});
}

#pragma clang diagnostic pop
}  // namespace fornace_voice
#endif
