#include "model/cpu_caps.h"
#include "model/vae_ffn_cpu.h"
#ifdef FORNACE_VOICE_CPU_ONLY
#include "model/vae_matrix.h"
#include "model/vendor_team.h"
#include <mlx/backend/cpu/encoder.h>
#include <mlx/primitives.h>
#include <sys/sysctl.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <mutex>
#include <stdexcept>
namespace fornace_voice {
namespace mx=mlx::core;
namespace {
constexpr int H=896, I=4864;
using BF=uint16_t;
const mx::array& silu_lut(){
  static const mx::array lut=[](){auto x=mx::view(mx::astype(mx::arange(0,65536),mx::uint16),mx::bfloat16);auto y=x*mx::sigmoid(x);mx::eval(y);return y;}();return lut;
}
}
struct VaeFfnCPU {
  mx::array gu,down,lut;std::once_flag once;std::vector<BF> gup,dp;
  VaeFfnCPU(const mx::array& g,const mx::array& d):gu(g),down(d),lut(silu_lut()){}
  void prepare(){std::call_once(once,[this]{if(gu.strides()[0]!=1 || gu.strides()[1]!=H || down.strides()[0]!=1 || down.strides()[1]!=I)throw std::runtime_error("unexpected materialized VAE FFN weight layout");gup.resize(size_t(2)*I*H);dp.resize(size_t(H)*I);vae_matrix::pack_weights(gu.data<BF>(),gup.data(),H,I*2);vae_matrix::pack_weights(down.data<BF>(),dp.data(),I,H);});}
  // This state belongs to one immutable pair of prompt matrices. Compare the
  // actual normalized inputs, not token IDs, positions, or character names.
  std::mutex prefix_mutex;
  std::vector<BF> prefix_x, prefix_y;
  void prompt(const BF* x, BF* y, int rows) {
    std::lock_guard lock(prefix_mutex);
    const int keep = std::min(rows, 256);
    const int cap = std::min(keep, static_cast<int>(prefix_x.size()/H));
    int same=0;
    while (same < cap && !std::memcmp(x+size_t(same)*H, prefix_x.data()+size_t(same)*H, H*sizeof(BF))) ++same;
    if (same) std::copy_n(prefix_y.data(), size_t(same)*H, y);
    for (int r=same; r<rows; r+=32) run(x+size_t(r)*H, y+size_t(r)*H, std::min(rows-r,32));
    prefix_x.resize(size_t(keep)*H); prefix_y.resize(size_t(keep)*H);
    if (keep>same) {
      const size_t off=size_t(same)*H, n=size_t(keep-same)*H;
      std::copy_n(x+off,n,prefix_x.data()+off); std::copy_n(y+off,n,prefix_y.data()+off);
    }
  }
  void run(const BF* input,BF* out,int m){
    prepare();
    struct Workspace{alignas(64) BF x[32*H],a[32*I];};thread_local Workspace ws;
    vae_matrix::pack_rows(input,ws.x,m,H);
    struct Job{const BF* gu;const BF* d;const BF* lut;Workspace* ws;BF* out;int m;size_t workers;alignas(128) std::atomic<int> up{0},down{0};alignas(128) std::atomic<size_t> barrier{0};};
    auto& team=VendorTeam::get();Job job{gup.data(),dp.data(),lut.data<BF>(),&ws,out,m,team.size()};
    team.run(&job,[](void* p,size_t){auto& j=*static_cast<Job*>(p);alignas(64) BF g[16*64],u[16*64];
      for(int tile;(tile=j.up.fetch_add(1,std::memory_order_relaxed))<I/64;){const int col=tile*64;
        for(int r=0;r<j.m;r+=16){int rows=std::min(j.m-r,16);auto* x=j.ws->x+size_t(r)*H;auto* w=j.gu+size_t(col)*H;
          vae_matrix::tile<true>(x,w,nullptr,g,rows,H,64);vae_matrix::tile<true>(x,w+size_t(I)*H,nullptr,u,rows,H,64);
          auto* a=j.ws->a+size_t(r)*I+col*16;
          for(int rr=0;rr<rows;++rr)for(int c=0;c<64;++c){int ij=rr*64+c;
            const float s=std::bit_cast<float>(uint32_t(j.lut[g[ij]])<<16);const float v=std::bit_cast<float>(uint32_t(u[ij])<<16);
            a[(c/2)*32+rr*2+(c%2)]=std::bit_cast<BF>((__bf16)(s*v));
          }
        }
      }
      j.barrier.fetch_add(1,std::memory_order_acq_rel);while(j.barrier.load(std::memory_order_acquire)<j.workers)__builtin_arm_yield();
      for(int tile;(tile=j.down.fetch_add(1,std::memory_order_relaxed))<H/64;){int col=tile*64;
        for(int r=0;r<j.m;r+=16){int rows=std::min(j.m-r,16);auto* x=j.ws->a+size_t(r)*I;auto* w=j.d+size_t(col)*I;auto* y=j.out+size_t(r)*H+col;
          vae_matrix::tile<true>(x,w,nullptr,y,rows,I/2,H);vae_matrix::tile<true>(x+(I/2)*16,w+(I/2)*64,y,y,rows,I/2,H,H);
        }
      }
    });
  }
};
std::shared_ptr<VaeFfnCPU> prepare_vae_ffn_cpu(const mx::array& g,const mx::array& d){
  if(mx::default_device()!=mx::Device::cpu || g.dtype()!=mx::bfloat16 || d.dtype()!=mx::bfloat16 || !cpu_caps::has_sme())return {};
  if(g.shape()!=mx::Shape{H,I*2} || d.shape()!=mx::Shape{I,H})throw std::runtime_error("unexpected native VAE FFN weight layout");
  return std::make_shared<VaeFfnCPU>(g,d);
}
class VaeFfnOp final : public mx::UnaryPrimitive{
  std::shared_ptr<VaeFfnCPU> state_;
  bool prompt_;
 public:
  VaeFfnOp(mx::Stream s,std::shared_ptr<VaeFfnCPU> state,bool prompt=false):UnaryPrimitive(s),state_(std::move(state)),prompt_(prompt){}
  const char* name()const override{return prompt_ ? "LmFusedSuffixMLP" : "VaeFusedTemporalMLP";}
  void eval_cpu(const std::vector<mx::array>& in,mx::array& out)override{
    out.set_data(mx::allocator::malloc(out.nbytes()));auto& e=mx::cpu::get_command_encoder(stream());for(auto& i:in)e.set_input_array(i);e.set_output_array(out);
    e.dispatch([state=state_,prompt=prompt_,x=in[0].data<BF>(),y=out.data<BF>(),m=out.shape(1)]{if(prompt) state->prompt(x,y,m); else state->run(x,y,m);});
  }
  void eval_gpu(const std::vector<mx::array>&,mx::array&)override{throw std::logic_error("native CPU VAE MLP on GPU");}
};
mx::array prompt_suffix_ffn_cpu(const std::shared_ptr<VaeFfnCPU>& s, const mx::array& x) {
  if (x.ndim()!=3 || x.shape(0)!=1 || x.shape(2)!=H || x.shape(1)<=20 || x.dtype()!=mx::bfloat16) throw std::logic_error("unexpected native prompt FFN input");
  auto st=mx::default_stream(mx::Device::cpu);
  return mx::array(x.shape(),x.dtype(),std::make_shared<VaeFfnOp>(st,s,true),{mx::contiguous(x),s->gu,s->down,s->lut});
}
mx::array vae_ffn_cpu(const std::shared_ptr<VaeFfnCPU>& s,const mx::array& x){
  if(x.ndim()!=3 || x.shape(0)!=1 || x.shape(2)!=H || x.shape(1)<2 || x.shape(1)>20 || x.dtype()!=mx::bfloat16)throw std::logic_error("unexpected native VAE FFN input");
  auto st=mx::default_stream(mx::Device::cpu);return mx::array(x.shape(),x.dtype(),std::make_shared<VaeFfnOp>(st,s),{mx::contiguous(x),s->gu,s->down,s->lut});
}
}
#endif
