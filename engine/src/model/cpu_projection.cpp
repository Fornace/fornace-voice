#include "model/cpu_projection.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include <Accelerate/Accelerate.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "model/boundary_repair.h"
#include "model/cpu_caps.h"
#include "model/vendor_team.h"
#include "model/prompt_ffn_rows.h"
#include "model/sme_dispatch.h"

namespace fornace_voice {
namespace mx = mlx::core;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
namespace {
BNNSNDArrayDescriptor matrix(size_t rows, size_t cols, const void* data = nullptr) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = cols;
  d.size[1] = rows;
  d.stride[0] = 1;
  d.stride[1] = cols;
  d.data_type = BNNSDataTypeBFloat16;
  d.data = const_cast<void*>(data);
  d.data_scale = 1;
  return d;
}

// Reusable 12-shard BNNS output-column bank bound once per (weight, fixed_m, has_bias).
// Shards are 32-column aligned so Apple BNNS preserves exact single-call reduction
// semantics on M >= 2 (verified 0 diffs across >15M extreme-outlier outputs including
// AudioVAE M=2/4 gate_up, down K=4864, head N=3530 and Prefill M_chunk=64).
struct ShardedBnnsBank {
  size_t m = 0;
  size_t n = 0;
  size_t k = 0;
  bool has_bias = false;
  uintptr_t weight_id = 0;
  std::vector<std::pair<size_t, size_t>> spans;
  std::vector<BNNSFilter> filters;

  void clear() {
    for (auto f : filters) {
      if (f) BNNSFilterDestroy(f);
    }
    filters.clear();
    spans.clear();
    m = n = k = 0;
    weight_id = 0;
  }
  ~ShardedBnnsBank() { clear(); }

  void ensure(const mx::array& w, size_t fixed_m, bool bias_flag) {
    const size_t wk = w.shape(0), wn = w.shape(1);
    if (!filters.empty() && m == fixed_m && n == wn && k == wk && has_bias == bias_flag &&
        weight_id == w.id()) {
      return;
    }
    clear();
    const size_t units = (wn + 31) / 32;
    const size_t max_s = std::min<size_t>(VendorTeam::get().size(), units);
    for (size_t s = 0; s < max_s; ++s) {
      const size_t a = (units * s / max_s) * 32;
      const size_t e = std::min(wn, (units * (s + 1) / max_s) * 32);
      if (e > a) spans.push_back({a, e - a});
    }
    filters.resize(spans.size(), nullptr);
    BNNSLayerParametersBroadcastMatMul p{};
    p.alpha = 1.0f;
    p.beta = bias_flag ? 1.0f : 0.0f;
    p.b_is_weights = true;
    p.transB = true;
    p.iA_desc = matrix(fixed_m, wk);
    BNNSFilterParameters opt{};
    opt.flags = BNNSFlagsUseClientPtr;
    opt.n_threads = 1;
    const auto* wptr = w.data<uint16_t>();
    for (size_t s = 0; s < spans.size(); ++s) {
      p.iB_desc = matrix(spans[s].second, wk, wptr + spans[s].first * wk);
      p.o_desc = matrix(fixed_m, spans[s].second);
      filters[s] = BNNSFilterCreateLayerBroadcastMatMul(&p, &opt);
      if (!filters[s]) {
        clear();
        throw std::runtime_error("CPU projection: could not bind 12-shard BNNS bank");
      }
    }
    m = fixed_m;
    n = wn;
    k = wk;
    has_bias = bias_flag;
    weight_id = w.id();
  }

  void run_chunk(const uint16_t* x, const uint16_t* bias, uint16_t* y, size_t valid_rows,
                 std::vector<uint16_t>& tmp, std::vector<uint16_t>& xpad) {
    if (tmp.size() < m * n) tmp.resize(m * n);
    const uint16_t* xin = x;
    if (valid_rows < m) {
      if (xpad.size() < m * k) xpad.resize(m * k);
      std::memcpy(xpad.data(), x, valid_rows * k * sizeof(uint16_t));
      std::memset(xpad.data() + valid_rows * k, 0, (m - valid_rows) * k * sizeof(uint16_t));
      xin = xpad.data();
    }
    struct Job {
      const BNNSFilter* fs;
      const std::pair<size_t, size_t>* spans;
      const uint16_t* x;
      const uint16_t* b;
      uint16_t* y;
      uint16_t* tmp;
      size_t fm, vr, n;
      bool bias;
      std::atomic<int> err{0};
    };
    Job job{filters.data(), spans.data(), xin, bias, y, tmp.data(), m, valid_rows, n, has_bias};
    VendorTeam::get().run(filters.size(), &job, [](void* ptr, size_t s) {
      auto& j = *static_cast<Job*>(ptr);
      const size_t st = j.spans[s].first;
      const size_t len = j.spans[s].second;
      uint16_t* dst = j.tmp + st * j.fm;
      if (j.bias) {
        for (size_t r = 0; r < j.fm; ++r) {
          std::memcpy(dst + r * len, j.b + st, len * sizeof(uint16_t));
        }
      }
      if (BNNSFilterApply(j.fs[s], j.x, dst) != 0) {
        j.err.store(1, std::memory_order_relaxed);
        return;
      }
      for (size_t r = 0; r < j.vr; ++r) {
        std::memcpy(j.y + r * j.n + st, dst + r * len, len * sizeof(uint16_t));
      }
    });
    if (job.err.load(std::memory_order_relaxed)) {
      throw std::runtime_error("CPU projection: 12-shard BNNS apply failed");
    }
  }
};
}  // namespace

struct CpuProjection::State {
  static constexpr size_t kPrefillChunk = 64;
  static constexpr size_t kVaeHorizonMaxM = 20;
  static constexpr size_t kVaeBankSlots = 8;

  explicit State(bool keep_rows):cache_prefill_rows(keep_rows) {}
  const bool cache_prefill_rows;
  std::mutex mutex;
  BoundaryRepair repair;
  mx::array vae_source=mx::array(0.f);
  std::vector<uint16_t> vae_panel,vae_x;
  mx::array prefix_weight=mx::array(0.f);
  std::vector<uint16_t> prefix_in,prefix_out;
  size_t cached_rows=0;
  uint64_t matched_prompt_rows=0,all_prompt_rows=0;
  bool ordered_vae(const mx::array& w,const uint16_t* x,uint16_t* y,int m,int n,int k,bool prompt_tail=false){
    if(m < (prompt_tail ? 1 : 2) || m > (prompt_tail ? 63 : 20) || n%64 || (k!=896 && k!=4864))return false;
    if (!fornace_voice::cpu_caps::has_sme()) return false;
    if(vae_source.id()!=w.id()){
      vae_panel.resize(size_t(k)*n);fornace_voice::vae_matrix_dispatch::pack_weights(w.data<uint16_t>(),vae_panel.data(),k,n);vae_source=w;
    }
    vae_x.resize(size_t((m+15)/16)*16*k);fornace_voice::vae_matrix_dispatch::pack_rows(x,vae_x.data(),m,k);
    struct Job{const uint16_t* x;const uint16_t* w;uint16_t* y;int m,n,k,tiles;std::atomic<int> next{0};};
    Job j{vae_x.data(),vae_panel.data(),y,m,n,k,n/64};
    VendorTeam::get().run(std::min<size_t>(j.tiles,VendorTeam::get().size()),&j,[](void* ptr,size_t){auto& j=*static_cast<Job*>(ptr);
      for(int tile;(tile=j.next.fetch_add(1,std::memory_order_relaxed))<j.tiles;){const int col=tile*64;
        for(int r=0;r<j.m;r+=16){auto* a=j.x+size_t(r)*j.k;auto* w=j.w+size_t(col)*j.k;auto* y=j.y+size_t(r)*j.n+col;
          const int nr=std::min(j.m-r,16);const int step=j.k==4864?2432:j.k;
          fornace_voice::vae_matrix_dispatch::tile_ordered(a,w,nullptr,y,nr,step,j.n,0);
          if(step<j.k)fornace_voice::vae_matrix_dispatch::tile_ordered(a+16*step,w+64*step,y,y,nr,j.k-step,j.n,j.n);
        }
      }
    });return true;
  }
  std::vector<BNNSFilter> down_slices;
  mx::array down_weight=mx::array(0.f);

  // For the 1x4864x896 reference call, channels partition into 68 groups
  // of 13, then 12: eight use one reduction tree, four another and the 13th
  // a third. Preserve those exact positions rather than using even shards.
  void exact_down_slices(const mx::array& w,const void* x,void* y){
    constexpr int k=4864,n=896,cols=13;
    if(down_weight.id()!=w.id() || down_slices.empty()){
      for(auto f:down_slices)BNNSFilterDestroy(f);down_slices.clear();
      BNNSLayerParametersBroadcastMatMul op{};op.alpha=1;op.b_is_weights=true;op.transB=true;op.iA_desc=matrix(1,k);
      BNNSFilterParameters options{};options.n_threads=1;options.flags=BNNSFlagsUseClientPtr;
      for(int c=0;c<n;c+=cols){int count=std::min(cols,n-c);op.iB_desc=matrix(count,k,w.data<uint16_t>()+size_t(c)*k);op.o_desc=matrix(1,count);
        auto f=BNNSFilterCreateLayerBroadcastMatMul(&op,&options);if(!f)throw std::runtime_error("failed to bind ordered 13-output down slice");down_slices.push_back(f);
      }down_weight=w;
    }
    struct Job{const std::vector<BNNSFilter>& fs;const void* x;uint16_t* y;size_t active;std::atomic<int> error{0};};
    Job j{down_slices,x,static_cast<uint16_t*>(y),VendorTeam::get().size()};
    VendorTeam::get().run(j.active,&j,[](void* p,size_t lane){auto& j=*static_cast<Job*>(p);size_t start=j.fs.size()*lane/j.active,end=j.fs.size()*(lane+1)/j.active;
      for(size_t s=start;s<end;s++)if(BNNSFilterApply(j.fs[s],j.x,j.y+13*s)!=0)j.error.store(1,std::memory_order_relaxed);
    });if(j.error.load())throw std::runtime_error("ordered down slice failed");
  }
  ShardedBnnsBank prefill_bank;  // fixed M=64, never recreated across changing prompt lengths
  std::array<ShardedBnnsBank, kVaeBankSlots> vae_banks;  // caches M in {2,4,6,10,14,16,18,20}
  std::vector<uint16_t> shared_tmp;
  std::vector<uint16_t> shared_xpad;
  size_t vae_next = 0;
  BNNSFilter filter{};
  size_t rows = 0;
  bool filter_bias = false;
  mx::array weight = mx::array(0.f);

  void clear() {
    if (filter) {
      BNNSFilterDestroy(filter);
      filter = nullptr;
    }
    for(auto f:down_slices)BNNSFilterDestroy(f);down_slices.clear();
    prefill_bank.clear();
    for (auto& b : vae_banks) b.clear();
  }
  ~State() { clear();
    if(all_prompt_rows && std::getenv("FORNACE_VOICE_ROW_LEDGER"))std::fprintf(stderr,"[prompt-mat] matched=%llu total=%llu\n",(unsigned long long)matched_prompt_rows,(unsigned long long)all_prompt_rows);
  }

  ShardedBnnsBank& get_vae_bank(const mx::array& w, size_t m, bool has_bias) {
    for (auto& b : vae_banks) {
      if (!b.filters.empty() && b.m == m && b.has_bias == has_bias && b.weight_id == w.id()) {
        return b;
      }
    }
    for (auto& b : vae_banks) {
      if (b.filters.empty()) {
        b.ensure(w, m, has_bias);
        return b;
      }
    }
    ShardedBnnsBank& slot = vae_banks[vae_next++ % kVaeBankSlots];
    slot.ensure(w, m, has_bias);
    return slot;
  }

  void apply(const mx::array& w, const void* input, const void* bias, void* output, size_t m) {
    std::lock_guard<std::mutex> guard(mutex);
    const size_t k = w.shape(0), n = w.shape(1);
    const bool trans_contig =
        (!w.flags().row_contiguous && w.strides()[0] == 1 && w.strides()[1] == k);
    const bool has_bias = (bias != nullptr);
    if(trans_contig && !has_bias && ordered_vae(w,static_cast<const uint16_t*>(input),static_cast<uint16_t*>(output),m,n,k))return;
    if(m==1 && trans_contig && k==4864 && n==896 && !has_bias){repair.apply_m1(static_cast<const uint16_t*>(input),w.data<uint16_t>(),nullptr,static_cast<uint16_t*>(output),896,4864);return;}

    // 1. Lm AR (M == 1, K <= 1024: qkv+b, o, gate_up): packed NEON vbfdotq_f32
    //    on 12-thread adaptive-spin VendorTeam + conservative L2 norm-bound 1x64 repair.
    //    (Note: K == 4864 M == 1 uses full-width cached BNNS below because Apple BNNS
    //    changes internal K-blocking when N < 896.)
    if (m == 1 && trans_contig && k >= 256 && k <= 1024 && (k % 8 == 0) && n >= 64) {
      repair.apply_m1(static_cast<const uint16_t*>(input), w.data<uint16_t>(),
                      static_cast<const uint16_t*>(bias), static_cast<uint16_t*>(output),
                      static_cast<int>(n), static_cast<int>(k));
      return;
    }

    // 2. Lm Prefill (M > 20) heavy shapes (gate_up 9728x896, down 896x4864):
    //    fixed M_chunk=64 12-shard cached BNNS reused across EVERY prompt length M.
    if (m > kVaeHorizonMaxM && trans_contig && k * n >= 2 * 1024 * 1024) {
      prefill_bank.ensure(w, kPrefillChunk, has_bias);
      const auto* xin = static_cast<const uint16_t*>(input);
      const auto* bin = static_cast<const uint16_t*>(bias);
      auto* yout = static_cast<uint16_t*>(output);
      size_t start=0;
      const size_t retain=has_bias || !cache_prefill_rows?0:std::min<size_t>(m,256);
      if(prefix_weight.id()==w.id()){
        const size_t valid=std::min(cached_rows,retain);
        while(start<valid && std::memcmp(xin+start*k,prefix_in.data()+start*k,k*sizeof(*xin))==0)++start;
        if(start)std::memcpy(yout,prefix_out.data(),start*n*sizeof(*yout));
      }
      all_prompt_rows+=m;matched_prompt_rows+=start;
      for (size_t m0 = start; m0 < m; m0 += kPrefillChunk) {
        const size_t vr = std::min(kPrefillChunk, m - m0);
        if(vr<kPrefillChunk && !has_bias && ordered_vae(w,xin+m0*k,yout+m0*n,vr,n,k,true))continue;
        prefill_bank.run_chunk(xin + m0 * k, bin, yout + m0 * n, vr, shared_tmp, shared_xpad);
      }
      if(retain){prefix_in.resize(retain*k);prefix_out.resize(retain*n);
        if(retain>start){std::memcpy(prefix_in.data()+start*k,xin+start*k,(retain-start)*k*sizeof(*xin));std::memcpy(prefix_out.data()+start*n,yout+start*n,(retain-start)*n*sizeof(*yout));}
        prefix_weight=w;cached_rows=retain;
      }
      return;
    }

    // 3. AudioVAE M in [2..20]: exact-M 12-shard cached BNNS on 12-thread spin VendorTeam
    //    for heavy shapes (gate_up 9728x896, down 896x4864, head 3530x896) at M >= 2, and
    //    for qkv (1152x896) / output (896x896) at horizon sizes M >= 6. Zero padded rows,
    //    zero filter churn across M in {2,4,6,10,14,16,18}, exact 0 diffs vs reference BNNS.
    const bool vae_heavy = (k == 4864 || n >= 3072);
    const bool vae_attn_horizon = (m >= 6 && k == 896 && n >= 896);
    if (m >= 2 && m <= kVaeHorizonMaxM && trans_contig && (vae_heavy || vae_attn_horizon)) {
      auto& bank = get_vae_bank(w, m, has_bias);
      bank.run_chunk(static_cast<const uint16_t*>(input), static_cast<const uint16_t*>(bias),
                     static_cast<uint16_t*>(output), m, shared_tmp, shared_xpad);
      return;
    }

    // 4. Exact cached BNNS fallback: Lm AR down (1x896, K=4864), AudioVAE qkv/o (M=2,4),
    //    fc1 (K=64), or any non-transposed shape.
    if (!filter || rows != m || filter_bias != has_bias || w.id() != weight.id()) {
      if (filter) {
        BNNSFilterDestroy(filter);
        filter = nullptr;
      }
      BNNSLayerParametersBroadcastMatMul p{};
      p.alpha = 1.0f;
      p.beta = has_bias ? 1.0f : 0.0f;
      p.b_is_weights = true;
      p.transB = !w.flags().row_contiguous;
      p.iA_desc = matrix(m, k);
      p.iB_desc = p.transB ? matrix(n, k, w.data<void>()) : matrix(k, n, w.data<void>());
      p.o_desc = matrix(m, n);
      BNNSFilterParameters options{};
      options.flags = BNNSFlagsUseClientPtr;
      options.n_threads = (m == 1 && k == 4864) ? 0 : 2;
      filter = BNNSFilterCreateLayerBroadcastMatMul(&p, &options);
      if (!filter) throw std::runtime_error("CPU projection: BNNS could not bind BF16 weight");
      rows = m;
      filter_bias = has_bias;
      weight = w;
    }
    if (has_bias) {
      auto* dst = static_cast<uint16_t*>(output);
      for (size_t r = 0; r < m; ++r) {
        std::memcpy(dst + r * n, bias, n * sizeof(uint16_t));
      }
    }
    if (BNNSFilterApply(filter, input, output) != 0) {
      throw std::runtime_error("CPU projection: BNNS apply failed");
    }
  }
};
#pragma clang diagnostic pop

class CpuProjection::Op final : public mx::UnaryPrimitive {
 public:
  Op(mx::Stream s, std::shared_ptr<State> state, bool has_bias)
      : UnaryPrimitive(s), state_(std::move(state)), has_bias_(has_bias) {}
  const char* name() const override { return has_bias_ ? "CpuBF16AddMM" : "CpuBF16Projection"; }
  void eval_cpu(const std::vector<mx::array>& in, mx::array& out) override {
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& e = mx::cpu::get_command_encoder(stream());
    for (const auto& arr : in) e.set_input_array(arr);
    e.set_output_array(out);
    const void* bptr = has_bias_ ? in[2].data<void>() : nullptr;
    e.dispatch([state = state_, w = in[1], a = in[0].data<void>(), b = bptr, y = out.data<void>(),
                m = out.shape(1)] { state->apply(w, a, b, y, m); });
  }
  void eval_gpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::logic_error("CPU BF16 projection scheduled on GPU");
  }

 private:
  std::shared_ptr<State> state_;
  bool has_bias_ = false;
};

class CpuProjection::FfnOp final : public mx::UnaryPrimitive {
  std::shared_ptr<State> g_,d_;std::shared_ptr<PromptFfnRows> rows_;
 public:
  FfnOp(mx::Stream s,std::shared_ptr<State> g,std::shared_ptr<State> d,std::shared_ptr<PromptFfnRows> rows):UnaryPrimitive(s),g_(std::move(g)),d_(std::move(d)),rows_(std::move(rows)){}
  const char* name()const override{return "CpuPromptGatedRows";}
  bool is_equivalent(const mx::Primitive& p)const override{auto* v=dynamic_cast<const FfnOp*>(&p);return v && rows_==v->rows_;}
  void eval_cpu(const std::vector<mx::array>& in,mx::array& out)override{
    out.set_data(mx::allocator::malloc(out.nbytes()));auto& e=mx::cpu::get_command_encoder(stream());for(auto& a:in)e.set_input_array(a);e.set_output_array(out);
    e.dispatch([rows=rows_,g=g_,d=d_,gw=in[1],dw=in[2],x=in[0].data<uint16_t>(),lut=in[3].data<uint16_t>(),y=out.data<uint16_t>(),m=out.shape(1)]{
      rows->apply(x,y,m,lut,[&](auto a,auto b,int n){g->apply(gw,a,nullptr,b,n);},[&](auto a,auto b,int n){d->apply(dw,a,nullptr,b,n);});});
  }
  void eval_gpu(const std::vector<mx::array>&,mx::array&)override{throw std::logic_error("native CPU prompt FFN on GPU");}
};
mx::array CpuProjection::prompt_ffn(const mx::array& x,const mx::array& g,const CpuProjection& down,const mx::array& d,std::shared_ptr<PromptFfnRows> rows)const{
  if(x.ndim()!=3 || x.shape(0)!=1 || x.shape(2)!=896 || x.dtype()!=mx::bfloat16 || g.shape()!=mx::Shape{896,9728} || d.shape()!=mx::Shape{4864,896})throw std::logic_error("invalid resident gated prompt FFN");
  static const auto lut=[](){auto z=mx::view(mx::astype(mx::arange(0,65536),mx::uint16),mx::bfloat16);auto y=z*mx::sigmoid(z);mx::eval(y);return y;}();
  return mx::array(x.shape(),x.dtype(),std::make_shared<FfnOp>(mx::default_stream(mx::Device::cpu),state_,down.state_,rows),{mx::contiguous(x),g,d,lut});
}

CpuProjection::CpuProjection(bool cache_prefill_rows) : state_(std::make_shared<State>(cache_prefill_rows)) {}

mx::array CpuProjection::operator()(const mx::array& x, const mx::array& w) const {
  if (mx::default_device() != mx::Device::cpu || x.dtype() != mx::bfloat16 ||
      w.dtype() != x.dtype() || x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
      w.ndim() != 2 || w.shape(0) != x.shape(2) ||
      !(w.flags().row_contiguous || (w.strides()[0] == 1 && w.strides()[1] == w.shape(0)))) {
    return mx::matmul(x, w);
  }
  if (x.shape(1) > static_cast<int>(State::kVaeHorizonMaxM) &&
      static_cast<size_t>(w.shape(0)) * w.shape(1) < 2 * 1024 * 1024) {
    return mx::matmul(x, w);
  }
  auto s = mx::default_stream(mx::Device::cpu);
  return mx::array({1, x.shape(1), w.shape(1)}, x.dtype(),
                   std::make_shared<Op>(s, state_, false), {mx::contiguous(x), w});
}

mx::array CpuProjection::operator()(const mx::array& x, const mx::array& w,
                                    const mx::array& bias) const {
  if (mx::default_device() != mx::Device::cpu || x.dtype() != mx::bfloat16 ||
      w.dtype() != x.dtype() || bias.dtype() != x.dtype() || x.ndim() != 3 || x.shape(0) != 1 ||
      x.shape(1) < 1 || w.ndim() != 2 || w.shape(0) != x.shape(2) || bias.ndim() != 1 ||
      bias.shape(0) != w.shape(1) ||
      !(w.flags().row_contiguous || (w.strides()[0] == 1 && w.strides()[1] == w.shape(0)))) {
    return mx::addmm(bias, x, w);
  }
  if (x.shape(1) > static_cast<int>(State::kVaeHorizonMaxM) &&
      static_cast<size_t>(w.shape(0)) * w.shape(1) < 2 * 1024 * 1024) {
    return mx::addmm(bias, x, w);
  }
  auto s = mx::default_stream(mx::Device::cpu);
  return mx::array({1, x.shape(1), w.shape(1)}, x.dtype(),
                   std::make_shared<Op>(s, state_, true),
                   {mx::contiguous(x), w, mx::contiguous(bias)});
}

}  // namespace fornace_voice
#endif
