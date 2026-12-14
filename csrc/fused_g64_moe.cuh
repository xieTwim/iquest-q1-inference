#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace g64 {
using U=unsigned;
using BF=__nv_bfloat16;
constexpr int H=3072;
#define GDEV __device__ __forceinline__
struct Args {
    const uint4 *w13,*w2;
    const U *s13,*s2;
    const BF *x;
    const int *jobs,*d_njobs;
    const float *route;
    float *out;
    int I,stride;
    float scale;
};
struct Frag { uint4 q; U scale; };
struct Dot { float a,b,c,d; };
GDEV Frag load(const uint4* w,const U* s,int i) {
    uint4 q;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "l"(w+32*i));
    U scale;
    asm volatile("ld.global.nc.u32 %0, [%1];":"=r"(scale):"l"(s+8*i));
    return {q,scale};
}
GDEV U lo(U x) {
    U a,b;
    asm("lop3.b32 %0,%1,0x000f000f,0x41804180,0xea;" : "=r"(a):"r"(x));
    asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(b):"r"(a),"r"(0x41884188u));
    return b;
}
GDEV U hi(U x) {
    U b;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(b):
        "r"(x&0x00f000f0u),"r"(0x7e807e80u),"r"(0xbf80bf80u));
    return b;
}
GDEV void mma(Dot& d,U q,U x,U y) {
    U v=__byte_perm(q,q,0x2301);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.a),"+f"(d.b),"+f"(d.c),"+f"(d.d)
        : "r"(lo(q)),"r"(hi(q)),"r"(lo(v)),"r"(hi(v)),"r"(x),"r"(y));
}
template<bool Shared>
GDEV uint4 read4(const uint4* x) {
    if constexpr(Shared) return *x;
    uint4 a;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "l"(x));
    return a;
}
template<bool Shared=false>
GDEV void step(Dot& z,Frag f,const uint4* x) {
    uint4 a=read4<Shared>(x);
    Dot d{};
    mma(d,f.q.x,a.x,a.y);
    mma(d,f.q.y,a.z,a.w);
    uint4 b=read4<Shared>(x+1);
    mma(d,f.q.z,b.x,b.y);
    mma(d,f.q.w,b.z,b.w);
    float u=__uint_as_float(f.scale<<16), v=__uint_as_float(f.scale&0xffff0000);
    z.a=fmaf(d.a,u,z.a); z.b=fmaf(d.b,u,z.b);
    z.c=fmaf(d.c,v,z.c); z.d=fmaf(d.d,v,z.d);
}
GDEV Dot dot13(const uint4* w,const U* s,const uint4* x,int count) {
    Dot z{};
    for(int g=0;g<count;g+=2) {
        Frag f=load(w,s,g),h=load(w,s,g+1);
        #pragma unroll 2
        for(int k=0;k<2;k++) step(z,k?h:f,x+8*(g+k));
    }
    return {8*z.a,8*z.b,8*z.c,8*z.d};
}
GDEV void merge(Dot& d,int m) {
    d.a+=__shfl_xor_sync(~0u,d.a,m);
    d.b+=__shfl_xor_sync(~0u,d.b,m);
    d.c+=__shfl_xor_sync(~0u,d.c,m);
    d.d+=__shfl_xor_sync(~0u,d.d,m);
}
template<int C,int W>
GDEV void up(Args a,const int* job,int start,BF* mid) {
    int l=threadIdx.x%32,r=l/4,c=2*(l%4);
    int n=job[1],R=n<=2?2:n<=4?4:8;
    int part=(r & -R)*6;
    int p=job[2+(r&(R-1))];
    auto x=(const uint4*)(a.x+(p<0?job[2]:p)/8*H+64*part)+2*(l%4);
    #pragma unroll 1
    for(int m=(threadIdx.x/32)*R;m<C;m+=W*R) {
        int row=m+(r&(R-1));
        int off=((job[0]*a.I+start+row)/8*48+part)*8+(row&7);
        Dot z=dot13(a.w13+4*off+(l%4),a.s13+off,x,6*R);
        if(R==2) merge(z,9);
        if(R<=4) merge(z,18);
        #pragma unroll
        for(int k=0;k<2;k++) if(r<R && c+k<n) {
            float g=k?z.b:z.a,u=k?z.d:z.c;
            mid[(c+k)*C+row]=__float2bfloat16_rn(__fdividef(g,1.f+__expf(-g))*u);
        }
    }
}
template<int C,int W>
GDEV void down(Args a,const int* job,int start,const BF* mid) {
    int tid; asm volatile("mov.u32 %0, %%tid.x;":"=r"(tid));
    int l=tid%32,r=l/4,c=2*(l%4),n=job[1];
    int G=a.I/64;
    int p0=c<n?job[2+c]:-1,p1=c+1<n?job[3+c]:-1;
    float r0=p0<0?0:a.route[p0],r1=p1<0?0:a.route[p1];
    auto x=(const uint4*)(mid+(r<n?r:0)*C)+2*(l%4);
    #pragma unroll 1
    for(int t=tid/32;t<192;t+=W) {
        int off=((job[0]*192+t)*G+start/64)*8+r;
        auto w=a.w2+4*off+(l%4);
        auto s=a.s2+off;
        Dot z{};
        #pragma unroll 1
        for(int g=0;g<C/64;++g)
            step<true>(z,load(w,s,g),x+8*g);
        #pragma unroll
        for(int k=0;k<2;k++) if((k?p1:p0)>=0) {
            int p=k?p1:p0;
            float wgt=(k?r1:r0)*a.scale;
            float* y=a.out+(p/8)*H+16*t+r;
            asm volatile("red.global.add.f32 [%0], %1;"::"l"(y),"f"(wgt*(8*(k?z.b:z.a))):"memory");
            asm volatile("red.global.add.f32 [%0], %1;"::"l"(y+8),"f"(wgt*(8*(k?z.d:z.c))):"memory");
        }
    }
}
template<int C,int W>
__global__ __launch_bounds__(W*32,32/W) void fused(Args a) {
    int j=blockIdx.y;
    if(a.d_njobs && j>=*a.d_njobs) return;
    auto job=a.jobs+j*a.stride;
    int start=blockIdx.x*C,len=C==64?64:min(C,a.I-start);
    extern __shared__ uint4 buf[];
    if(len==64) up<64,W>(a,job,start,(BF*)buf);
    else up<C,W>(a,job,start,(BF*)buf);
    __syncthreads();
    int b,i;
    asm volatile("mov.u32 %0, %%ctaid.y; mov.u32 %1, %%ctaid.x;":"=r"(b),"=r"(i));
    if(C==64 || a.I-i*C==64) down<64,W>(a,a.jobs+b*a.stride,i*C,(BF*)buf);
    else down<C,W>(a,a.jobs+b*a.stride,i*C,(BF*)buf);
}
#undef GDEV
}
