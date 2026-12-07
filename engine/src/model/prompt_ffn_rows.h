#pragma once
#ifdef FORNACE_VOICE_CPU_ONLY
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace fornace_voice {
// Owned by one immutable Lm layer. All cache and scratch access happens in
// the native CPU command, never by synchronizing the MLX graph's producer.
struct PromptFfnRows {
  std::mutex mutex;
  std::vector<uint16_t> previous_in,previous_out,gu,activated,padded,result;
  template<class Gate,class Down>
  void apply(const uint16_t* x,uint16_t* y,int m,const uint16_t* silu,Gate gate,Down down){
    constexpr int h=896,i=4864;
    std::lock_guard lock(mutex);
    const int keep=std::min(m,256), cap=std::min(keep,int(previous_in.size()/h));
    int same=0;
    while(same<cap && std::memcmp(x+size_t(same)*h,previous_in.data()+size_t(same)*h,h*2)==0)++same;
    if(same)std::memcpy(y,previous_out.data(),size_t(same)*h*2);
    for(int pos=same;pos<m;pos+=64){
      const int live=std::min(64,m-pos),n=std::max(live,21);
      auto* src=x+size_t(pos)*h;
      if(n!=live){padded.resize(n*h);std::copy_n(src,live*h,padded.data());std::fill(padded.begin()+live*h,padded.end(),0);src=padded.data();}
      gu.resize(n*i*2);activated.resize(n*i);gate(src,gu.data(),n);
      for(int r=0;r<n;++r){const auto* g=gu.data()+r*i*2;const auto* u=g+i;auto* a=activated.data()+r*i;
        for(int c=0;c<i;++c){auto s=std::bit_cast<float>(uint32_t(silu[g[c]])<<16);auto v=std::bit_cast<float>(uint32_t(u[c])<<16);a[c]=std::bit_cast<uint16_t>((__bf16)(s*v));}}
      if(n==live)down(activated.data(),y+size_t(pos)*h,n);
      else{result.resize(n*h);down(activated.data(),result.data(),n);std::copy_n(result.data(),live*h,y+size_t(pos)*h);}
    }
    previous_in.resize(keep*h);previous_out.resize(keep*h);
    if(keep>same){size_t off=size_t(same)*h,bytes=size_t(keep-same)*h*2;std::memcpy(previous_in.data()+off,x+off,bytes);std::memcpy(previous_out.data()+off,y+off,bytes);}
  }
};
}
#endif
