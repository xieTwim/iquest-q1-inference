#pragma once
#include <cmath>
#include <cfloat>
namespace apex::b2 {
#ifdef __CUDACC__
#define B2 __host__ __device__ __forceinline__
#else
#define B2 inline
#endif
B2 bool valid(double u) { return u==0 || (u>=8 && u<=256 && u==int(u)); }
B2 bool before(float x,int i,float y,int j) { return x>y || (x==y && i<j); }
B2 float prob(float v,float peak) { return expf(v-peak); }
#undef B2
#ifdef __CUDACC__
#define B2 __device__ __forceinline__
constexpr unsigned full=~0u;
B2 float load(const float* p) {
    float x;
    asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(x):"l"(p):"memory");
    return isfinite(x)?x:-FLT_MAX;
}
B2 unsigned key(float v) {
    unsigned u=v==0?0:__float_as_uint(v);
    return u^((u>>31)?full:0x80000000u);
}
B2 float sum(float v) {
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_xor_sync(full,v,d);
    return v;
}
B2 void route(const float* z,int* ids,float* weights,int T,int k,int cap,bool protect) {
    __shared__ float s[256];
    int i=threadIdx.x, lane=i&31, warp=i>>5, stride=blockDim.x>>5;
    for(int t=warp;t<T;t+=stride) {
        float x[8], peak=-FLT_MAX;
        #pragma unroll
        for(int j=0;j<8;j++) {
            x[j]=load(z+256*t+32*j+lane);
            peak=fmaxf(peak,x[j]);
        }
        #pragma unroll
        for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(full,peak,d));
        float den=0;
        int winner=256;
        #pragma unroll
        for(int j=0;j<8;j++) {
            den+=prob(x[j],peak);
            if(x[j]==peak) winner=min(winner,32*j+lane);
        }
        if(protect) winner=__reduce_min_sync(full,winner);
        den=sum(den);
        if(!lane) { s[t]=peak; s[t+32]=1.f/den; s[t+64]=winner; }
    }
    __syncthreads();
    float m=0;
    if(i<256) {
        #pragma unroll 4
        for(int t=0;t<T;t++) {
            m+=prob(load(z+256*t+i),s[t])*s[t+32];
            if(protect && i==int(s[t+64])) m=INFINITY;
        }
    }
    __syncthreads();
    if(i<256) s[i]=m;
    __syncthreads();
    int rank=0;
    if(i<256) {
        #pragma unroll 16
        for(int j=0;j<256;j++) rank+=before(s[j],j,m,i);
    }
    __syncthreads();
    if(i<256) s[i]=rank<cap;
    __syncthreads();
    for(int t=warp;t<T;t+=stride) {
        unsigned keys[8];
        #pragma unroll
        for(int j=0;j<8;j++) {
            int e=lane+32*j;
            keys[j]=s[e]?key(load(z+t*256+e)):0;
        }
        int chosen=-1;
        #pragma unroll 1
        for(int h=0;h<k;h++) {
            unsigned best=0;
            #pragma unroll
            for(int j=0;j<8;j++) best=max(best,keys[j]);
            best=__reduce_max_sync(full,best);
            int e=256;
            #pragma unroll
            for(int j=7;j>=0;j--) if(best==keys[j]) e=lane+32*j;
            e=__reduce_min_sync(full,e);
            if(lane==h) chosen=e;
            #pragma unroll
            for(int j=0;j<8;j++) if(e==lane+32*j) keys[j]=0;
        }
        float v=chosen<0?0.f:load(z+t*256+chosen);
        float peak=__shfl_sync(full,v,0);
        float w=chosen<0?0.f:prob(v,peak);
        float den=sum(w);
        if(lane<8) { ids[t*8+lane]=chosen; weights[t*8+lane]=w/den; }
    }
}
#undef B2
#endif
}
