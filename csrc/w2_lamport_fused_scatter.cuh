#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif
namespace w2scat {
struct Mail {
    unsigned arrivals[24], slot[8];
    uint4 inbox[4][8][4][384];
};
struct Plan { Mail* peer[4]; int rank; };
constexpr unsigned Z=0x80008000u;
#ifdef __CUDACC__
__device__ __forceinline__ uint4 pack(const float *x) {
  uint4 v;
  #pragma unroll
  for (int i=0;i<4;++i)
    reinterpret_cast<__nv_bfloat162*>(&v)[i]=__floats2bfloat162_rn(x[i*2],x[i*2+1]);
  return v;
}
__device__ __forceinline__ unsigned finite16(unsigned u) {
  return (u&32767u)-1u<0x7f7fu ? u:0u;
}
__device__ __forceinline__ unsigned clean(unsigned x) {
  return finite16(x&65535u) | (finite16(x>>16)<<16);
}
__device__ __forceinline__ uint4 safe_pack(const float* x) {
  uint4 y=pack(x);
  return {clean(y.x),clean(y.y),clean(y.z),clean(y.w)};
}
__device__ __forceinline__ void put(uint4* p,uint4 x) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
    ::"l"(p),"r"(x.x),"r"(x.y),"r"(x.z),"r"(x.w):"memory");
}
__device__ __forceinline__ void ld_cg_f32x4(const float* p, float& a, float& b,
                                            float& c, float& d) {
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(a), "=f"(b), "=f"(c), "=f"(d) : "l"(p) : "memory");
}
__device__ __forceinline__ uint32_t arrive_inc(uint32_t* a,uint32_t wrap) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(a), "r"(wrap) : "memory");
    return old;
}
template<int Warps>
__device__ __forceinline__ void epilogue_scatter(const Plan& p,const float* out,int tile) {
    static_assert(Warps==2 || Warps==4);
    constexpr int group=128/(16*Warps);
    int ch=tile/group, tid=threadIdx.x;
    Mail* local=p.peer[p.rank];
    __shared__ unsigned last;
    asm volatile("fence.sc.gpu;" ::: "memory");
    __syncthreads();
    if(!tid) {
        unsigned wrap=group*gridDim.y-1;
        last=arrive_inc(local->arrivals+ch,wrap)==wrap;
    }
    __syncthreads();
    if(!last) return;
    int slot=local->slot[0];
    #pragma unroll 1
    for(int i=tid;i<8*16;i+=32*Warps) {
        int t=i/16, v=ch*16+(i&15);
        const float* q=out+8*(t*384+v);
        float x[8];
        ld_cg_f32x4(q,x[0],x[1],x[2],x[3]);
        ld_cg_f32x4(q+4,x[4],x[5],x[6],x[7]);
        uint4 y=safe_pack(x);
        #pragma unroll 1
        for(int d=1;d<=4;d++) {
            int peer=(p.rank+d)&3;
            put(&p.peer[peer]->inbox[slot][t][p.rank][v],y);
        }
    }
}
#endif
}
