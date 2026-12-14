#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace w2scat { struct Plan; }
namespace f40 {
using BF=__nv_bfloat16;
using U=unsigned;
struct Args {
    const U *w13,*s13,*w2,*s2;
    const BF* x;
    const int *jobs,*count;
    const float* route;
    BF* mid;
    float* out;
    int I,T,n;
    float scale;
};
int w4_down(const Args&,bool wide,cudaStream_t,const w2scat::Plan*);
}
extern "C" int f40_forward(const f40::Args&,bool wide,bool down2,cudaStream_t,const w2scat::Plan*);
extern "C" int f40_prefill_jobs(const int*,int*,int*,int,cudaStream_t);
extern "C" int f40_pack(int E,int I,bool gate,const __nv_bfloat16*,unsigned*,__nv_bfloat16*,cudaStream_t);
extern "C" int apex_pack_moe_w13_w2g64_gptq_bd128_bf16(const void*,const void*,void*,void*,
    const uint16_t*,const float*,int,int,cudaStream_t);
extern "C" int apex_w2_retile(const void*,const void*,void*,void*,int,int,cudaStream_t);
