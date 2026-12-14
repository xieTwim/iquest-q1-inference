#pragma once
#include "apex_rt.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
namespace apex::rt {
using BF=__nv_bfloat16;
using FP=__nv_fp8_e4m3;
constexpr unsigned ALL=0xffffffffu;
constexpr int N=H/8;
#define DEV __device__ __forceinline__
#define TRY(x) do { int _rc=(x); if (_rc) return _rc; } while(0)
struct Mail {
    unsigned seq[T],ready[2][T][8];
    uint4 data[2][T][8][N];
    unsigned head, posted[2][8];
    Stat result[2][8][T];
    unsigned epoch, decision[2], ack[8];
    unsigned active[2],round,reached[8];
    uint4 stripe[8][P*N/4],sum[P*N];
    unsigned e10_epoch, tokens, ready_epoch, routers;
    alignas(16) float logits[T*E];
};
DEV void publish(unsigned* p,unsigned x) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"::"l"(p),"r"(x):"memory");
}
DEV unsigned acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];":"=r"(v):"l"(p):"memory");
    return v;
}
DEV void await(const unsigned* p,unsigned seq) {
    auto t=clock64();
    while(int(acquire(p)-seq)<0) {
        if(clock64()-t>12000000000ull) asm volatile("trap;");
        __nanosleep(32);
    }
}
DEV uint4 load4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];":
        "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
    return v;
}
DEV void push4(uint4* p,uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"::
        "l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
DEV float rnd(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV float bf(const void* p,int i) { return float(((const BF*)p)[i]); }
DEV void put(void* p,int i,float v) { ((BF*)p)[i]=__float2bfloat16_rn(v); }
DEV float warp_sum(float x) {
    #pragma unroll
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(ALL,x,k);
    return x;
}
template<int W>
DEV float block_sum(float x,float* sm) {
    const int i=threadIdx.x, l=i&31;
    x=warp_sum(x);
    __syncthreads();
    if(!l) sm[i>>5]=x;
    __syncthreads();
    x=warp_sum(l<W?sm[l]:0.f);
    return x;
}
DEV float inv_rms(float (&x)[8],float* sm) {
    float s=0;
    #pragma unroll
    for(int k=0;k<8;k++) s=fmaf(x[k],x[k],s);
    return rsqrtf(block_sum<12>(s,sm)*(1.f/H)+1.e-6f);
}
DEV void quant(const float (&x)[8],uint8_t* out,float* scale,int t) {
    int i=threadIdx.x;
    float a=1.e-10f;
    #pragma unroll
    for(int k=0;k<8;k++) a=fmaxf(a,fabsf(x[k]));
    #pragma unroll
    for(int d=8;d;d>>=1) a=fmaxf(a,__shfl_xor_sync(ALL,a,d));
    if(!(i&15)) scale[t*24+i/16]=a*(1.f/448);
    uint2 q;
    #pragma unroll
    for(int k=0;k<8;k++) ((uint8_t*)&q)[k]=FP(x[k]*(448.f/a)).__x;
    ((uint2*)out)[t*N+i]=q;
}
DEV Stat empty_stat() {
    return {-INFINITY,-INFINITY,-INFINITY,0,-INFINITY,INT_MAX,INT_MAX};
}
DEV bool better(float x,int i,float y,int j) {
    return x>y || (x==y && i<j);
}
DEV void insert(Stat& s,float x,int id) {
    if(better(x,id,s.a,s.i)) { s.b=s.a;s.j=s.i;s.a=x;s.i=id; }
    else if(better(x,id,s.b,s.j)) { s.b=x;s.j=id; }
}
DEV void lse_add(Stat& s,float m,float v) {
    if(!v) return;
    if(m>s.ma) { s.sum=s.sum*__expf(s.ma-m)+v; s.ma=m; }
    else s.sum+=v*__expf(m-s.ma);
}
DEV void merge(Stat& s,Stat b) {
    insert(s,b.a,b.i); insert(s,b.b,b.j);
    lse_add(s,b.ma,b.sum);
    s.draft=fmaxf(s.draft,b.draft);
}
DEV float lse(Stat s) { return s.ma+logf(s.sum); }
int prewarm_e10(Rank&);
int launch_e10(P2P,int,const void*,const void*,const LayerWeights&,void*,
               void*,float*,int*,float*,int,cudaStream_t);
struct NoOverlap { DEV void operator()() const {} };
DEV uint4 pack_partial(const void* x,int i) {
    const float* v=(const float*)x+i*8;
    uint4 a;
    #pragma unroll
    for(int j=0;j<8;++j) put(&a,j,v[j]);
    return a;
}
template<int W,class Overlap=NoOverlap>
DEV uint4 striped_push(const Mesh& m,int rank,int t,uint4 mine,Overlap overlap={}) {
    int i=threadIdx.x;
    __shared__ unsigned seq;
    Mail* local=m.at[rank];
    if(i==0) seq=++local->seq[t];
    __syncthreads();
    int slot=seq&1;
    #pragma unroll
    for(int d=0;d<W-1;d++) {
        int p=(rank+1+(d+(i>>5)+t)%(W-1))&(W-1);
        push4(&m.at[p]->data[slot][t][rank][i],mine);
    }
    __syncthreads();
    if(i<W && i!=rank) publish(&m.at[i]->ready[slot][t][rank],seq);
    overlap();
    if(i<W && i!=rank) await(&local->ready[slot][t][i],seq);
    __syncthreads();
    float a[8]{};
    #pragma unroll
    for(int p=0;p<W;p++) {
        uint4 v=p==rank?mine:load4(&local->data[slot][t][p][i]);
        #pragma unroll
        for(int k=0;k<8;k++) a[k]=__fadd_rn(a[k],bf(&v,k));
    }
    uint4 out;
    #pragma unroll
    for(int k=0;k<8;k++) put(&out,k,a[k]);
    return out;
}
DEV void route(float* logits,int* ids,float* weights,float p,int limit=8) {
    int lane=threadIdx.x&31;
    float a[8];
    #pragma unroll
    for(int k=0;k<8;k++) a[k]=logits[lane+32*k];
    float best[8],sum=0;
    for(int j=0;j<8;j++) {
        int id=INT_MAX;
        float v=-INFINITY;
        #pragma unroll
        for(int k=0;k<8;k++) {
            int e=lane+k*32;
            if(better(a[k],e,v,id)) { v=a[k];id=e; }
        }
        #pragma unroll
        for(int d=16;d;d>>=1) {
            int t=__shfl_xor_sync(ALL,id,d);
            float x=__shfl_xor_sync(ALL,v,d);
            if(better(x,t,v,id)) { v=x;id=t; }
        }
        if(!lane) ids[j]=id;
        if((id&31)==lane) a[id>>5]=-INFINITY;
        best[j]=v;
    }
    if(!lane) {
        float mx=best[0];
        for(int k=0;k<8;k++) sum+=(best[k]=k<limit?expf(best[k]-mx):0.f);
        float keep=0;
        for(int k=0;k<8;k++) {
            if(k>=limit || (p>0 && p<1 && keep>=p*sum)) { ids[k]=-1; best[k]=0; }
            keep+=best[k];
        }
        for(int k=0;k<8;k++) weights[k]=best[k]/keep;
    }
}
}
