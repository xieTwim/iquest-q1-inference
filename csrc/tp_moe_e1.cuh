#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace w2scat { struct Plan; }
extern "C" int e1_build_jobs(const int32_t* ids, int32_t* jobs, int32_t* n_jobs,
                             int tokens, cudaStream_t stream);
extern "C" int e1_forward(int inner, int tokens, int had, float out_scale,
    const uint32_t* w13, const __nv_bfloat16* s13, const uint32_t* w2, const __nv_bfloat16* s2,
    const __nv_bfloat16* x, const int32_t* ids, const float* route,
    int32_t* jobs, int32_t* n_jobs, __nv_bfloat16* mid, __nv_bfloat16* rotated,
    float* out, int top_k, cudaStream_t stream);
extern "C" int e1_forward_planned(int inner, int tokens, int had, float out_scale,
    const uint32_t* w13, const __nv_bfloat16* s13, const uint32_t* w2, const __nv_bfloat16* s2,
    const __nv_bfloat16* x, const float* route,
    int32_t* jobs, int32_t* n_jobs, __nv_bfloat16* mid,
    float* out, int top_k, cudaStream_t stream);
int e1_forward_planned(int inner, int tokens, int had, float out_scale,
    const uint32_t* w13, const __nv_bfloat16* s13, const uint32_t* w2, const __nv_bfloat16* s2,
    const __nv_bfloat16* x, const float* route,
    int32_t* jobs, int32_t* n_jobs, __nv_bfloat16* mid,
    float* out, int top_k, cudaStream_t stream, bool wide, const w2scat::Plan* scatter=nullptr);
int e1_plan_g64(const int*, int*, int*, int, float*, cudaStream_t);
extern "C" int e1_forward_g64(int inner, int tokens, float out_scale,
    const uint32_t* w13, const __nv_bfloat16* s13, const uint32_t* w2, const __nv_bfloat16* s2,
    const __nv_bfloat16* x, const float* route,
    int32_t* jobs, int32_t* n_jobs, float* out, int top_k, cudaStream_t stream);
struct E1SplitK;
int e1_forward_splitk(int inner,int tokens,float scale,
    const uint32_t* w13,const __nv_bfloat16* s13,const uint32_t* w2,const __nv_bfloat16* s2,
    const __nv_bfloat16* x,const float* route,int* jobs,int* count,
    __nv_bfloat16* mid,float* out,int top_k,cudaStream_t stream,E1SplitK* work,const int* ids);
