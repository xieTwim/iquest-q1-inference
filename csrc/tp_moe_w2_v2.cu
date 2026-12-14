#include "tp_moe_w2_v2.cuh"
#include <cmath>
extern "C" int e9_fwht(const __nv_bfloat16*,__nv_bfloat16*,int,int,int,cudaStream_t);
namespace f40 {
using Policy=unsigned long long;
constexpr int H=3072;
#define D __device__ __forceinline__
D int slot(const int* p,int i) {
    int id=p[i<p[-1]?i:0],first=__shfl_sync(~0u,id,0);
    return id<0?first:id;
}
struct Dot { float a,b,c,d; };
struct Frag { uint4 q,s; };
D Policy policy() {
    __shared__ Policy v;
    if(!threadIdx.x) {
        Policy h;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(h));
        v=h;
    }
    __syncthreads();
    return v;
}
template<int C=128>
D Frag fetch(const U* w,const U* s,int row,Policy pol) {
    constexpr int F=C/64,N=C/32;
    w+=(row*4+(threadIdx.x&3))*N;
    s+=row*F;
    uint4 q{},a{};
#define LD "ld.global.nc.L1::evict_first.L2::cache_hint."
    if constexpr(N==4)
        asm volatile(LD "v4.u32 {%0,%1,%2,%3}, [%4], %5;"
          :"=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w):"l"(w),"l"(pol));
    else
        asm volatile(LD "v2.u32 {%0,%1}, [%2], %3;"
          :"=r"(q.x),"=r"(q.y):"l"(w),"l"(pol));
#undef LD
    if constexpr(F==2) {
        uint2 t=__ldg((const uint2*)s);
        a.x=t.x; a.y=t.y;
    } else a.x=__ldg(s);
    return {q,a};
}
D void mma(Dot& d,U a,U b,U c,U e,U x,U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        :"+f"(d.a),"+f"(d.b),"+f"(d.c),"+f"(d.d)
        :"r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
}
template<int P> D U pair(U x) {
    U a,b;
    if constexpr(P==0) {
        asm("fma.rn.bf16x2 %0,%1,%2,%3;":"=r"(b):
            "r"(x&0x00030003u),"r"(0x7f007f00u),"r"(0xbcc0bcc0u));
    } else {
        asm("lop3.b32 %0,%1,%2,%3,0xea;":"=r"(a):"r"(x),
            "n"(P==2?0x000c000c:0x00300030),"n"(P==2?0x3f003f00:0x3e003e00));
        asm("sub.rn.bf16x2 %0,%1,%2;":"=r"(b):"r"(a),
            "r"(P==2?0x3f063f06u:0x3e183e18u));
    }
    return b;
}
D void w2(Dot& d,U q,uint4 x) {
    U u=q>>6,v=q>>12;
    mma(d,pair<0>(q),pair<2>(q),pair<4>(q),pair<0>(u),x.x,x.y);
    mma(d,pair<2>(u),pair<4>(u),pair<0>(v),pair<2>(v),x.z,x.w);
}
D void accum(Dot& z,Dot d,U s) {
    float u=__uint_as_float(s<<16),v=__uint_as_float(s&0xffff0000u);
    z.a=fmaf(d.a,u,z.a); z.b=fmaf(d.b,u,z.b);
    z.c=fmaf(d.c,v,z.c); z.d=fmaf(d.d,v,z.d);
}
template<int C=128>
D void step(Dot& z,Frag f,const uint4* x) {
    Dot d{};
    w2(d,f.q.x,x[0]);
    w2(d,f.q.y,x[1]);
    accum(z,d,f.s.x);
    if constexpr(C==128) {
        d={};
        w2(d,f.q.z,x[8]);
        w2(d,f.q.w,x[9]);
        accum(z,d,f.s.y);
    }
}
template<int I=0>
D Dot dot(const U* w,const U* s,int off,int r,const BF* x,int count,Policy pol) {
    auto xp=(const uint4*)x+2*(threadIdx.x&3);
    w+=off*8; s+=off;
    Dot z{};
    Frag a=fetch(w,s,r,pol);
    if constexpr(I==192) {
        Frag b=fetch<64>(w+128,s+16,r,pol);
        step(z,a,xp);
        step<64>(z,b,xp+16);
    } else if constexpr(I==384) {
        Frag b=fetch(w,s,r+8,pol),c=fetch(w,s,r+16,pol);
        step(z,a,xp);
        step(z,b,xp+16);
        step(z,c,xp+32);
    } else {
        Frag b=fetch(w,s,r+8,pol);
        for(int g=0;g<count;g+=2) {
            step(z,a,xp+16*g);
            if(g+2<count) a=fetch(w,s,r+8*(g+2),pol);
            step(z,b,xp+16*(g+1));
            if(g+2<count) b=fetch(w,s,r+8*(g+3),pol);
        }
    }
    return {64*z.a,64*z.b,64*z.c,64*z.d};
}
D void merge(Dot& d,int mask) {
    d.a+=__shfl_xor_sync(~0u,d.a,mask);
    d.b+=__shfl_xor_sync(~0u,d.b,mask);
    d.c+=__shfl_xor_sync(~0u,d.c,mask);
    d.d+=__shfl_xor_sync(~0u,d.d,mask);
}
__global__ __launch_bounds__(128, 8) void w13_silu(Args a) {
    int j=blockIdx.y,b=blockIdx.x;
    int idx=(j*gridDim.x+b)*128+threadIdx.x;
    if(idx<a.T*(H/4)) reinterpret_cast<float4*>(a.out)[idx]={};
    if(j>=*a.count) return;
    Policy pol=policy();
    const int* p=a.jobs+j*10+2;
    int R=p[-1]<=2?2:p[-1]<=4?4:8;
    int r=(threadIdx.x&31)/4,m=(4*b+threadIdx.x/32)*R;
    if(m>=a.I) return;
    int h=r&(R-1),row=m+h;
    int part=(r&-R)*(H/8);
    int off=((p[-2]*a.I+row)/8*(H/64)+part/64)*8;
    const BF* x=a.x+(slot(p,h)/8)*H+part;
    Dot z=dot(a.w13,a.s13,off,row&7,x,R*3,pol);
    if(R==2) merge(z,9);
    if(R<=4) merge(z,18);
    int c=2*(threadIdx.x&3);
    #pragma unroll
    for(int k=0;k<2;++k) if(r<R && c+k<p[-1] && p[c+k]>=0) {
        float gate=k?z.b:z.a, up=k?z.d:z.c;
        a.mid[p[c+k]*a.I+row]=__float2bfloat16_rn(__fdividef(gate,1.f+__expf(-gate))*up);
    }
}
template<int I>
__global__ __launch_bounds__(128, 8) void w2_reduce(Args a) {
    if(blockIdx.y>=*a.count) return;
    Policy pol=policy();
    int l=threadIdx.x&31,tile=4*blockIdx.x+threadIdx.x/32;
    const int* p=a.jobs+blockIdx.y*10+2;
    int off=(p[-2]*192+tile)*(I/64)*8;
    Dot z=dot<I>(a.w2,a.s2,off,l/4,a.mid+slot(p,l/4)*I,0,pol);
    #pragma unroll
    for(int k=0;k<2;k++) {
        int c=2*(l&3)+k;
        if(c<p[-1] && p[c]>=0) {
            int t=p[c];
            float* dst=a.out+(t/8)*H+tile*16+l/4;
            float r=a.route[t]*a.scale;
            atomicAdd(dst,r*(k?z.b:z.a));
            atomicAdd(dst+8,r*(k?z.d:z.c));
        }
    }
}
extern "C" int f40_forward(const Args& a,bool wide,bool down2,cudaStream_t st,const w2scat::Plan* scatter) {
    if((a.I!=192 && a.I!=384) || a.T<1 || a.T>256 || a.n<1 || a.n>8*a.T ||
       (wide && (a.I!=384 || a.T!=8)) || !a.count || !a.jobs || !a.route || !a.x ||
       !a.mid || !a.out || !a.w13 || !a.s13 || !a.w2 || !a.s2 || !std::isfinite(a.scale))
        return cudaErrorInvalidValue;
    int width=a.I/8,clear=(6*a.T+width-1)/width;
    w13_silu<<<dim3(width,a.n>clear?a.n:clear),128,0,st>>>(a);
    if(auto err=cudaGetLastError()) return err;
    if(!down2) return w4_down(a,wide,st,scatter);
    if(int rc=e9_fwht(a.mid,a.mid,8*a.T,a.I,128,st)) return rc;
    if(a.I==384) w2_reduce<384><<<dim3(48,a.n),128,0,st>>>(a);
    else w2_reduce<192><<<dim3(48,a.n),128,0,st>>>(a);
    return cudaGetLastError();
}
__global__ void prefill_jobs(const int* ids,int* jobs,int* count,int total) {
    constexpr int cap=4;
    __shared__ int hist[256],base[256],size;
    int i=threadIdx.x;
    if(i<256) hist[i]=0;
    if(!i) size=0;
    __syncthreads();
    int ranks[4]={};
    #pragma unroll
    for(int k=0;k<4;k++) {
        int j=i+k*512;
        if(j<total && U(ids[j])<256) ranks[k]=atomicAdd(hist+ids[j],1);
    }
    __syncthreads();
    if(i<256) base[i]=atomicAdd(&size,(hist[i]+cap-1)/cap);
    __syncthreads();
    if(!i) *count=size;
    #pragma unroll
    for(int k=0;k<4;k++) {
        int j=i+k*512;
        if(j<total && U(ids[j])<256) {
            int e=ids[j],r=ranks[k];
            int* p=jobs+10*(base[e]+r/cap);
            if(!(r%cap)) {
                p[0]=e; p[1]=min(cap,hist[e]-r);
                #pragma unroll
                for(int c=1;c<8;c++) if(c>=p[1]) p[2+c]=j;
            }
            p[2+r%cap]=j;
        }
    }
}
extern "C" int f40_prefill_jobs(const int* ids,int* jobs,int* count,int T,cudaStream_t st) {
    if(T<1 || T>256 || !ids || !jobs || !count) return cudaErrorInvalidValue;
    prefill_jobs<<<1,512,0,st>>>(ids,jobs,count,8*T);
    return cudaGetLastError();
}
#undef D
}
