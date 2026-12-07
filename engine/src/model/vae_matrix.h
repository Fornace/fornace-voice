#pragma once
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#include <arm_sve.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fornace_voice::vae_matrix {
// 16 time rows by 64 output channels. Each word contains the two consecutive
// BF16 operands consumed by one widening outer product. No precision change at pack.
inline void pack_weights(const uint16_t* w,uint16_t* dst,int k,int n) {
  for(int t=0;t<n/64;++t) for(int col=0;col<64;++col){
    const auto* src=w+size_t(t*64+col)*k;
    auto* out=dst+size_t(t)*64*k+col*2;
    for(int p=0;p<k;p+=2,out+=128) std::memcpy(out,src+p,4);
  }
}
inline void pack_rows(const uint16_t* x,uint16_t* dst,int m,int k) {
  for(int r=0;r<m;++r){const auto* src=x+size_t(r)*k;
    auto* out=dst+size_t(r/16)*16*k+(r%16)*2;
    for(int p=0;p<k;p+=2,out+=32) std::memcpy(out,src+p,4);
  }
}
template<bool ordered=false>
__arm_locally_streaming __arm_new("za")
inline void tile(const uint16_t* a,const uint16_t* w,const uint16_t* bias,uint16_t* out,int rows,int k,int stride,int bias_stride=0) {
  auto pg=svptrue_b16(); auto p32=svptrue_b32(); svzero_za();
  for(int p=0;p<k;p+=2,a+=32,w+=128){
    if constexpr(ordered){
      auto xx=svreinterpret_u32(svld1_u16(pg,a));
      auto x0=svreinterpret_f32(svlsl_n_u32_x(p32,xx,16)); auto x1=svreinterpret_f32(svand_n_u32_x(p32,xx,0xffff0000u));
#define FORNACE_VOICE_FP32_PAIR(I) {auto yy=svreinterpret_u32(svld1_u16(pg,w+32*I)); svmopa_za32_f32_m(I,p32,p32,x0,svreinterpret_f32(svlsl_n_u32_x(p32,yy,16))); svmopa_za32_f32_m(I,p32,p32,x1,svreinterpret_f32(svand_n_u32_x(p32,yy,0xffff0000u)));}
      FORNACE_VOICE_FP32_PAIR(0) FORNACE_VOICE_FP32_PAIR(1) FORNACE_VOICE_FP32_PAIR(2) FORNACE_VOICE_FP32_PAIR(3)
#undef FORNACE_VOICE_FP32_PAIR
    }else{
    auto x=svreinterpret_bf16(svld1_u16(pg,a));
    svmopa_za32_bf16_m(0,pg,pg,x,svreinterpret_bf16(svld1_u16(pg,w)));
    svmopa_za32_bf16_m(1,pg,pg,x,svreinterpret_bf16(svld1_u16(pg,w+32)));
    svmopa_za32_bf16_m(2,pg,pg,x,svreinterpret_bf16(svld1_u16(pg,w+64)));
    svmopa_za32_bf16_m(3,pg,pg,x,svreinterpret_bf16(svld1_u16(pg,w+96)));}
  }
  for(int r=0;r<rows;++r){auto* y=out+size_t(r)*stride;
#define FORNACE_VOICE_STORE_BF_TILE(I) { auto v=svread_hor_za32_f32_m(svdup_f32(0.f),p32,I,r); if(bias) v=svadd_f32_x(p32,v,svreinterpret_f32(svlsl_n_u32_x(p32,svld1uh_u32(p32,bias+size_t(r)*bias_stride+I*16),16))); auto b=svcvt_bf16_f32_z(p32,v); svst1h_u32(p32,y+I*16,svreinterpret_u32(b)); }
    FORNACE_VOICE_STORE_BF_TILE(0) FORNACE_VOICE_STORE_BF_TILE(1) FORNACE_VOICE_STORE_BF_TILE(2) FORNACE_VOICE_STORE_BF_TILE(3)
#undef FORNACE_VOICE_STORE_BF_TILE
  }
}
} // namespace fornace_voice::vae_matrix
#endif
