#include "tp_moe_e1.cuh"
#include "w2_lamport_fused_scatter.cuh"
#include "tp_moe_w2_v2.cuh"
#include <cmath>
#include "splitk.cuh"
#include <cuda_bf16.h>
namespace v3 {
using U = unsigned;
using BF = __nv_bfloat16;
constexpr int H=3072;
#define DEV __device__ __forceinline__
struct Job {
    int e,n,p[8];
    DEV int at(int i) const {
        int v=((const volatile int*)p)[i&7];
        return n<=8?v:int(short(U(v)>>(i&8?16:0)));
    }
    DEV int split_slot(int i) const {
        int v=i<n?at(i):-1;
        return i<n && v>=0?v:at(0);
    }
    DEV int slot(int i) const {
        int id=p[i], first=__shfl_sync(~0u,id,0);
        return id<0?first:id;
    }
};
static_assert(sizeof(Job)==40);
struct Args {
    const uint4 *w13,*w2;
    const U *s13,*s2;
    const BF *x;
    const Job *jobs;
    const float *route;
    BF *mid;
    float *out;
    int I,T,n; const int* count; float scale;
};
struct Frag { uint4 q; U scale; };
struct Dot { float a,b,c,d; };
template<bool Coherent=false,bool Stream=false>
DEV Frag fetch(const uint4* w,const U* s,int g) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 q;
    asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 "
                 "{%0,%1,%2,%3}, [%4], %5;"
        : "=r"(q.x),"=r"(q.y),"=r"(q.z),"=r"(q.w) : "l"(w+32*g),"l"(policy));
    if constexpr(Stream) return {q,__ldcs(s+8*g)};
    return {q,Coherent?s[8*g]:__ldg(s+8*g)};
}
DEV U lo(U x) {
    U a,b;
    asm("lop3.b32 %0,%1,0x000f000f,0x41804180,0xea;" : "=r"(a):"r"(x));
    asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(b):"r"(a),"r"(0x41884188u));
    return b;
}
DEV U hi(U x) {
    U b;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(b):
        "r"(x&0x00f000f0u),"r"(0x7e807e80u),"r"(0xbf80bf80u));
    return b;
}
DEV void mma(Dot& d,U q,U x,U y) {
    U v=__byte_perm(q,q,0x2301);
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.a),"+f"(d.b),"+f"(d.c),"+f"(d.d)
        : "r"(lo(q)),"r"(hi(q)),"r"(lo(v)),"r"(hi(v)),"r"(x),"r"(y));
}
template<int L=4,int Offset=0>
DEV void step(Dot& z,Frag f,const uint4* x) {
    uint4 a{},b{};
    if((threadIdx.x&3)<L) { a=x[Offset]; b=x[Offset+1]; }
    Dot d{};
    mma(d,f.q.x,a.x,a.y);
    mma(d,f.q.y,a.z,a.w);
    mma(d,f.q.z,b.x,b.y);
    mma(d,f.q.w,b.z,b.w);
    float u=__uint_as_float(f.scale<<16), v=__uint_as_float(f.scale&0xffff0000);
    z.a=fmaf(d.a,u,z.a); z.b=fmaf(d.b,u,z.b);
    z.c=fmaf(d.c,v,z.c); z.d=fmaf(d.d,v,z.d);
}
DEV Dot scaled(Dot z) { return {8*z.a,8*z.b,8*z.c,8*z.d}; }
template<int I=0>
DEV Dot dot(const uint4* w,const U* s,const BF* x,int count) {
    auto xp=reinterpret_cast<const uint4*>(x)+2*(threadIdx.x&3);
    constexpr int G=(I+63)/64;
    Frag a=fetch<G==3>(w,s,0), b=fetch<G==3>(w,s,1);
    Dot z{};
    if constexpr(G==3 || G==2) {
        step(z,a,xp);
        if constexpr(G==3) a=fetch<true>(w,s,2);
        step(z,b,xp+8);
        if constexpr(G==3) step<(I-128)/16,16>(z,a,xp);
        return scaled(z);
    }
    if constexpr(G>=4) {
        #pragma unroll 2
        for(int g=0;g<G-2;++g) {
            step(z,a,xp+8*g);
            a=b;
            b=fetch(w,s,g+2);
        }
        step(z,a,xp+8*(G-2));
        step(z,b,xp+8*(G-1));
        return scaled(z);
    }
    int n=count;
    #pragma unroll 2
    for(int g=0;g<n-2;++g) {
        step(z,a,xp+8*g);
        a=b;
        b=fetch(w,s,g+2);
    }
    step(z,a,xp+8*(n-2));
    step(z,b,xp+8*(n-1));
    return scaled(z);
}
DEV void merge(Dot& d,int mask) {
    d.a+=__shfl_xor_sync(~0u,d.a,mask);
    d.b+=__shfl_xor_sync(~0u,d.b,mask);
    d.c+=__shfl_xor_sync(~0u,d.c,mask);
    d.d+=__shfl_xor_sync(~0u,d.d,mask);
}
__global__ __launch_bounds__(128, 8) void w13_silu_v3(Args a) {
    int j=blockIdx.y, b=blockIdx.x;
    int idx=(j*gridDim.x+b)*128+threadIdx.x;
    if (idx<a.T*(H/4)) reinterpret_cast<float4*>(a.out)[idx]={};
    if (j>=(a.count?*a.count:a.n)) return;
    const Job& job=a.jobs[j];
    int l=threadIdx.x&31, r=l/4, c=2*(l%4);
    int R=job.n<=2?2:job.n<=4?4:8;
    int m=(4*b+threadIdx.x/32)*R;
    if (m>=a.I) return;
    int part=(r & -R)*6, row=m+(r&(R-1));
    int tile=((job.e*a.I+row)/8)*48+part;
    int off=tile*8+(row&7);
    const BF* x=a.x+(job.slot(r&(R-1))/8)*H+64*part;
    Dot z=dot(a.w13+4*off+(l&3),a.s13+off,x,R*6);
    if (R==2) merge(z,9);
    if (R<=4) merge(z,18);
    #pragma unroll
    for(int k=0;k<2;k++) if(r<R && c<R && c+k<job.n && job.p[c+k]>=0) {
        float gate=k?z.b:z.a, up=k?z.d:z.c;
        float v=__fdividef(gate,1.f+__expf(-gate))*up;
        a.mid[job.p[c+k]*a.I+row]=__float2bfloat16_rn(v);
    }
}
template<int I>
__global__ __launch_bounds__(128, 8) void w2_reduce_v3(Args a) {
    int l=threadIdx.x&31, tile=4*blockIdx.x+threadIdx.x/32;
    int b=blockIdx.y, end=a.count?*a.count:a.n;
    if (b>=end) return;
    const Job& j=a.jobs[b];
    bool group=I==384 && a.T==8 && a.count;
    if (group && b && a.jobs[b-1].e==j.e) return;
    int n=j.n;
    if (group) {
        #pragma unroll
        for(int i=1;i<4;++i)
            if(n==2*i && b+i<end && a.jobs[b+i].e==j.e) n+=a.jobs[b+i].n;
    }
    auto slot=[&](int c) {
        if(!group) return j.p[c];
        return c<n ? a.jobs[b+(c>>1)].p[c&1] : j.p[0];
    };
    int off=(j.e*192+tile)*((I+63)/64)*8+l/4;
    Dot z=dot<I>(a.w2+4*off+(l&3),a.s2+off,a.mid+(group?slot(l/4):j.slot(l/4))*I,0);
    #pragma unroll
    for (int k=0;k<2;k++) {
        int c=2*(l&3)+k;
        if(c<n && slot(c)>=0) {
            int p=slot(c);
            float* dst=a.out+(p/8)*H+tile*16+l/4;
            float r=a.route[p]*a.scale;
            atomicAdd(dst,r*(k?z.b:z.a));
            atomicAdd(dst+8,r*(k?z.d:z.c));
        }
    }
}
#ifndef C176_CS
#define C176_CS 2
#endif
#ifndef C176_W
#define C176_W 2
#endif
static_assert(C176_W==2 || C176_W==4);
DEV Frag load8(const uint4* w,const U* s,int g) {
#if C176_CS==2
    return {__ldcs(w+32*g),__ldcs(s+8*g)};
#elif C176_CS==1
    return fetch<false,true>(w,s,g);
#else
    return fetch(w,s,g);
#endif
}
template<int G>
DEV Dot dot8(const uint4* w,const U* s,const BF* x) {
    auto p=reinterpret_cast<const uint4*>(x)+2*(threadIdx.x&3);
    Frag a=load8(w,s,0), b=load8(w,s,1);
    Dot z{};
    #pragma unroll 2
    for(int g=0;g<G-2;++g) {
        step(z,a,p+8*g);
        a=b;
        b=load8(w,s,g+2);
    }
    step(z,a,p+8*(G-2));
    step(z,b,p+8*(G-1));
    return scaled(z);
}
DEV Dot plus8(Dot x,float4 y) {
    return {x.a+y.x,x.b+y.y,x.c+y.z,x.d+y.w};
}
__global__ __launch_bounds__(128,8) void w13_t8(Args a) {
    int i=threadIdx.x, l=i&31, r=l/4, w=i/32, b=blockIdx.x, j=blockIdx.y;
    if(!j) reinterpret_cast<float4*>(a.out)[128*b+i]={};
    if(j>=*a.count) return;
    const Job& h=a.jobs[j];
    int off=((h.e*48+b)*48+w*12)*8+r;
    Dot z=dot8<12>(a.w13+4*off+(l&3),a.s13+off,a.x+(h.slot(r)/8)*H+w*768);
    __shared__ float4 tmp[3][32];
    if(w) tmp[w-1][l]={z.a,z.b,z.c,z.d};
    __syncthreads();
    if(w) return;
    z=plus8(z,tmp[0][l]);
    float4 v=tmp[1][l];
    Dot y=plus8({v.x,v.y,v.z,v.w},tmp[2][l]);
    #pragma unroll
    for(int k=0;k<2;k++) {
        int c=2*(l&3)+k;
        if(c<h.n && h.p[c]>=0) {
            float g=k?z.b+y.b:z.a+y.a, u=k?z.d+y.d:z.c+y.c;
            a.mid[h.p[c]*384+8*b+r]=__float2bfloat16_rn(__fdividef(g,1.f+__expf(-g))*u);
        }
    }
}
DEV void w2_t8_tile(const Args& a,int b,int job) {
    int l=threadIdx.x&31, tile=C176_W*b+threadIdx.x/32;
    if(job>=*a.count) return;
    const Job& j=a.jobs[job];
    int off=(j.e*192+tile)*6*8+l/4;
    Dot z=dot8<6>(a.w2+4*off+(l&3),a.s2+off,a.mid+j.slot(l/4)*384);
    #pragma unroll
    for(int k=0;k<2;++k) {
        int c=2*(l&3)+k;
        if(c<j.n && j.p[c]>=0) {
            int p=j.p[c];
            float* dst=a.out+(p/8)*H+tile*16+l/4;
            float r=a.route[p]*a.scale;
            atomicAdd(dst,r*(k?z.b:z.a));
            atomicAdd(dst+8,r*(k?z.d:z.c));
        }
    }
}
__global__ __launch_bounds__(128,8) void w2_t8(Args a) {
    w2_t8_tile(a,blockIdx.x,blockIdx.y);
}
__global__ void __maxnreg__(64) w2_t8_fused_scatter(
        const __grid_constant__ Args a,const __grid_constant__ w2scat::Plan p) {
    unsigned i=blockIdx.y*gridDim.x+blockIdx.x;
    unsigned tile=i/gridDim.y;
    w2_t8_tile(a,tile,i-tile*gridDim.y);
    w2scat::epilogue_scatter<C176_W>(p,a.out,tile);
}
static void down_t8(const Args& a,const w2scat::Plan* scatter,cudaStream_t st) {
    dim3 grid(192/C176_W,a.n);
    if(scatter) w2_t8_fused_scatter<<<grid,32*C176_W,0,st>>>(a,*scatter);
    else w2_t8<<<grid,32*C176_W,0,st>>>(a);
}
DEV void rotate(BF* p,float x,float y,bool full) {
    int l=threadIdx.x%32;
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        x=__shfl_xor_sync(~0u,x,d)+((l&d)?-x:x);
        y=__shfl_xor_sync(~0u,y,d)+((l&d)?-y:y);
    }
    p[l]=__float2bfloat16_rn(full?(x+y)*.125f:x*.1767766953f);
    if(full) p[l+32]=__float2bfloat16_rn((x-y)*.125f);
}
__global__ void __maxnreg__(48) fused(Args a) {
    __shared__ float buf[4][64];
    int j=blockIdx.y,b=blockIdx.x,t=threadIdx.x/32,l=threadIdx.x%32;
    int idx=(j*gridDim.x+b)*512+threadIdx.x;
    if(idx<a.T*(H/4)) reinterpret_cast<float4*>(a.out)[idx]={};
    if(j>=(a.count?*a.count:a.n)) return;
    const Job& job=a.jobs[j];
    int i=64*b,r=l/4,c=2*(l%4),h=4*t+r%4;
    if(i+h<a.I) {
        int part=(r&4)*6,row=job.e*a.I+i+h;
        int off=(row/8*48+part)*8+row%8;
        const BF* x=a.x+(job.slot(r%4)/8)*H+64*part;
        Dot z=dot(a.w13+4*off+l%4,a.s13+off,x,24);
        merge(z,18);
        #pragma unroll
        for(int k=0;k<2;k++) if(r<4 && c+k<job.n) {
            float g=k?z.b:z.a;
            buf[c+k][h]=__fdividef(g,1.f+__expf(-g))*(k?z.d:z.c);
        }
    }
    __syncthreads();
    if(t<job.n && job.p[t]>=0) {
        bool full=i+32<a.I;
        rotate(a.mid+job.p[t]*a.I+i,buf[t][l],full?buf[t][l+32]:0.f,full);
    }
}
constexpr U FULL=~0u;
constexpr int TOP=8,E=256;
template<bool Split=false>
DEV void plan(const int* ids, int* jobs, int* n_jobs, int T) {
    __shared__ U hits[8][256];
    __shared__ int starts[256], totals[8];
    int p = threadIdx.x, w = p >> 5, lane = p & 31, nw = blockDim.x >> 5;
    int e = p < TOP*T ? ids[p] : -1;
    bool live = U(e) < E;
    U mask = __match_any_sync(FULL, e);
    int rank = 0, count = live ? __popc(mask) : 0;
    if (nw > 1) {
        #pragma unroll
        for (int i = 0; i < 256; i += 32) hits[w][i+lane] = 0;
        __syncwarp();
        if (live && lane == __ffs(mask)-1) hits[w][e] = mask;
        __syncthreads();
        count = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            U bits = i < nw && live ? hits[i][e] : 0;
            int n = __popc(bits);
            count += n;
            if (i < w) rank += n;
        }
    }
    rank += __popc(mask & ((1u << lane) - 1));
    const int cap = Split ? 16 : T >= 12 ? 4 : 2;
    int chunks = rank == 0 ? (count+cap-1)/cap : 0;
    int scan = chunks;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int a = __shfl_up_sync(FULL, scan, d);
        if (lane >= d) scan += a;
    }
    int base;
    if (nw == 1) {
        base = __shfl_sync(FULL, scan-chunks, __ffs(mask)-1);
    } else {
        if (lane == 31) totals[w] = scan;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 7; ++i)
            if (i < w) scan += totals[i];
        if (chunks) starts[e] = scan - chunks;
        __syncthreads();
        base = live ? starts[e] : 0;
    }
    if (p+1 == int(blockDim.x)) *n_jobs = scan;
    if (!live) return;
    int* row = jobs + 10*(base + rank/cap);
    int col = rank % cap;
    if constexpr(Split) {
        split_job(row,e,min(16,count-rank+col),col,p);
        return;
    }
    row[2+col] = p;
    if (!col) {
        int used = min(cap, count-rank);
        row[0] = e;
        row[1] = used;
        #pragma unroll
        for (int i = 1; i < 8; ++i)
            if (i >= used) row[2+i] = p;
    }
}
extern "C" __global__ void e1_build_jobs_device(const int32_t* ids, int32_t* jobs,
                                                 int32_t* n_jobs, int T) {
    plan(ids,jobs,n_jobs,T);
}
__global__ void plan_split(const int* ids,int* jobs,int* count,int T) {
    plan<true>(ids,jobs,count,T);
}
__global__ void plan_and_clear(const int* ids,int* jobs,int* count,int T,float4* out) {
    if(!blockIdx.x) plan(ids,jobs,count,T);
    else out[(blockIdx.x-1)*blockDim.x+threadIdx.x]={};
}
#undef DEV
int run(Args a,cudaStream_t stream,int mode=0,bool wide=false,const w2scat::Plan* scatter=nullptr) {
    int width=a.I/8, clear=(6*a.T+width-1)/width;
    if(wide) {
        w13_t8<<<dim3(48,a.n),128,0,stream>>>(a);
        if(auto err=cudaGetLastError()) return err;
        down_t8(a,scatter,stream);
        return cudaGetLastError();
    }
    if(mode==1) {
        int g=a.I/64,z=(3*a.T+2*g-1)/(2*g);
        fused<<<dim3(g,a.n>z?a.n:z),512,0,stream>>>(a);
    } else {
        w13_silu_v3<<<dim3(width,a.n>clear?a.n:clear),128,0,stream>>>(a);
    }
    int err=cudaGetLastError();
    if(err || !a.n) return err;
#define W(I) case I: w2_reduce_v3<I><<<dim3(48,a.n),128,0,stream>>>(a); return cudaGetLastError()
    switch(a.I) { W(128); W(144); W(160); W(192); W(256); W(320); W(384); W(768); }
#undef W
    return cudaErrorInvalidValue;
}
bool width(int i) {
    return i==128||i==144||i==160||i==192||i==256||i==320||i==384||i==768;
}
__host__ __device__ constexpr int cap(int T) { return T<=8?2:4; }
__host__ __device__ inline int live_id(int p,const int* ids,const float* w) {
    return w && w[p]==0 ? -1 : ids[p];
}
}
using namespace v3;
extern "C" int v3_jobs(int T,const int* ids,const float* weights,Job* jobs) {
    if (T<1 || T>32 || !ids || !jobs) return -1;
    int last[256]{}, n=0;
    for (int p=0;p<8*T;++p) {
        int e=live_id(p,ids,weights);
        if (e==-1) continue;
        if (U(e)>=256) return -1;
        int& i=last[e];
        if (!i || jobs[i-1].n==cap(T)) {
            jobs[n++]={e,0,{p,p,p,p,p,p,p,p}};
            i=n;
        }
        Job& j=jobs[i-1];
        j.p[j.n++]=p;
    }
    return n;
}
extern "C" int v3_forward(int I,int n,int T,const uint4* w13,const U* s13,
    const uint4* w2,const U* s2,const BF* x,const Job* jobs,const float* route,
    BF* mid,float* out,cudaStream_t stream) {
    if(!width(I)||T<1||T>32||n<0||n>8*T||!out ||
       (n && (!w13||!s13||!w2||!s2||!x||!jobs||!route||!mid))) return cudaErrorInvalidValue;
    return run({w13,w2,s13,s2,x,jobs,route,mid,out,I,T,n,nullptr,1.f},stream);
}
extern "C" int e1_build_jobs(const int32_t* ids, int32_t* jobs, int32_t* n_jobs,
                              int tokens, cudaStream_t stream) {
    if (!ids || !jobs || !n_jobs || tokens < 1 || tokens > 32)
        return cudaErrorInvalidValue;
    e1_build_jobs_device<<<1,32*((tokens+3)/4),0,stream>>>(ids,jobs,n_jobs,tokens);
    return cudaGetLastError();
}
extern "C" int e1_forward_planned(int inner, int tokens, int had, float out_scale,
        const U* w13, const BF* s13, const U* w2, const BF* s2, const BF* x,
        const float* route, int* jobs, int* n_jobs,
        BF* mid, float* out, int top_k, cudaStream_t stream) {
    return e1_forward_planned(inner,tokens,had,out_scale,w13,s13,w2,s2,x,route,
                              jobs,n_jobs,mid,out,top_k,stream,false);
}
int e1_forward_planned(int inner, int tokens, int had, float out_scale,
        const U* w13, const BF* s13, const U* w2, const BF* s2, const BF* x,
        const float* route, int* jobs, int* n_jobs,
        BF* mid, float* out, int top_k, cudaStream_t stream,bool wide,const w2scat::Plan* scatter) {
    if(wide && (inner!=384 || tokens!=8 || had)) return cudaErrorInvalidValue;
    if (!width(inner) || tokens<1 || tokens>32 || (had && (had!=1 || inner%64)) || !std::isfinite(out_scale)
        || !jobs || !n_jobs || !w13 || !s13 || !w2 || !s2 || !x || !route || !mid || !out
        || top_k<1 || top_k>TOP) return cudaErrorInvalidValue;
    return run({(const uint4*)w13,(const uint4*)w2,(const U*)s13,(const U*)s2,
           x,(const Job*)jobs,route,mid,out,inner,tokens,top_k*tokens,n_jobs,out_scale},stream,had,wide,scatter);
}
extern "C" int e1_forward(int inner, int tokens, int had, float out_scale,
        const U* w13, const BF* s13, const U* w2, const BF* s2, const BF* x,
        const int* ids, const float* route, int* jobs, int* n_jobs,
        BF* mid, BF* rotated, float* out, int top_k, cudaStream_t stream) {
    if (!width(inner) || (had && (had!=1 || inner%64)) || !std::isfinite(out_scale) || !w13 || !s13 || !w2 ||
        !s2 || !x || !route || !mid || !out || top_k<1 || top_k>TOP) return cudaErrorInvalidValue;
    int rc=e1_build_jobs(ids,jobs,n_jobs,tokens,stream);
    if(rc) return rc;
    return e1_forward_planned(inner,tokens,had,out_scale,w13,s13,w2,s2,x,route,
                              jobs,n_jobs,mid,out,top_k,stream);
}
int e1_plan_g64(const int* ids,int* jobs,int* count,int T,float* out,cudaStream_t stream) {
    if(!ids || !jobs || !count || !out || T<1 || T>16) return cudaErrorInvalidValue;
    plan_and_clear<<<1+6*T,128,0,stream>>>(ids,jobs,count,T,(float4*)out);
    return cudaGetLastError();
}
#include "fused_g64_moe.cuh"
extern "C" int e1_forward_g64(int inner, int tokens, float out_scale,
    const uint32_t* w13, const __nv_bfloat16* s13, const uint32_t* w2, const __nv_bfloat16* s2,
    const __nv_bfloat16* x, const float* route,
    int32_t* jobs, int32_t* n_jobs, float* out, int top_k, cudaStream_t stream) {
    if ((inner!=192 && inner!=384) || tokens<1 || tokens>16 || !std::isfinite(out_scale) ||
        !jobs || !n_jobs || !w13 || !s13 || !w2 || !s2 || !x || !route || !out ||
        top_k<1 || top_k>8) return cudaErrorInvalidValue;
    constexpr int C=64,W=4;
    const int cap=tokens>=12?4:2;
    g64::Args a{(const uint4*)w13,(const uint4*)w2,(const unsigned*)s13,(const unsigned*)s2,
               x,jobs,n_jobs,route,out,inner,10,out_scale};
    g64::fused<C,W><<<dim3(inner/C,top_k*tokens),32*W,2*cap*C,stream>>>(a);
    return cudaGetLastError();
}
namespace v3::sk {
#define DEV __device__ __forceinline__
constexpr int S=2;
struct Args : v3::Args { E1SplitK* work; };
DEV uint4 loadB(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory");
    return v;
}
template<bool Pair=false>
DEV void sk_step(Dot& z, Frag f, const uint4* x) {
    uint4 a=Pair?loadB(x):x[0];
    Dot d{};
    mma(d,f.q.x,a.x,a.y);
    mma(d,f.q.y,a.z,a.w);
    uint4 b=Pair?loadB(x+1):x[1];
    mma(d,f.q.z,b.x,b.y);
    mma(d,f.q.w,b.z,b.w);
    float u=__uint_as_float(f.scale<<16), v=__uint_as_float(f.scale&0xffff0000);
    z.a=fmaf(d.a,u,z.a); z.b=fmaf(d.b,u,z.b);
    z.c=fmaf(d.c,v,z.c); z.d=fmaf(d.d,v,z.d);
}
template<int G,bool Pair>
DEV void sk_dot(Dot& z,Dot& h,const uint4* w,const U* s,const BF* x,int delta) {
    auto p=(const uint4*)x+2*(threadIdx.x&3);
    if constexpr(Pair || G==4) {
        Frag f=fetch(w,s,0);
        #pragma unroll 1
        for(int g=0;g<G;++g) {
            sk_step<true>(z,f,p+8*g);
            if constexpr(Pair) sk_step<true>(h,f,p+8*g+delta);
            if(g+1<G) f=fetch(w,s,g+1);
        }
        z=scaled(z); h=scaled(h);
        return;
    }
    Frag a=fetch(w,s,0),b=fetch(w,s,1);
    #pragma unroll 2
    for(int g=0;g<G-2;++g) {
        sk_step<false>(z,a,p+8*g);
        a=b;
        b=fetch(w,s,g+2);
    }
    sk_step<false>(z,a,p+8*(G-2));
    sk_step<false>(z,b,p+8*(G-1));
    z=scaled(z);
}
DEV void save(E1SplitK* work,const Job& j,Dot z,int c,int row,int sk) {
    #pragma unroll
    for(int k=0;k<2;++k) if(c+k<j.n) {
        int p=j.at(c+k);
        if(p>=0) work->parts[p][sk][row]=make_float2(k?z.b:z.a,k?z.d:z.c);
    }
}
DEV float silu(E1SplitK* work,int p,int row) {
    float2 t=work->parts[p][0][row];
    #pragma unroll
    for(int i=1;i<S;++i) {
        float2 v=work->parts[p][i][row];
        t.x+=v.x; t.y+=v.y;
    }
    return __fdividef(t.x,1.f+__expf(-t.x))*t.y;
}
__global__ void __launch_bounds__(128,8) w13(Args a) {
    __shared__ int last;
    int t=threadIdx.x,l=t%32,r=l/4,c=2*(l%4),b=blockIdx.x,sk=blockIdx.y;
    int row=b*32+8*(t/32)+r;
    int all=gridDim.x*S*gridDim.z*blockDim.x;
    int i=((blockIdx.z*S+sk)*gridDim.x+b)*blockDim.x+t;
    for(;i<a.T*(H/4);i+=all) ((float4*)a.out)[i]={};
    int id=blockIdx.z;
    if(id<*a.count) {
        const Job& j=a.jobs[id];
        int g=sk*(48/S),off=((j.e*a.I+row)/8*48+g)*8+r;
        int x=j.split_slot(r)/8;
        const BF* p=a.x+x*H+64*g;
        const uint4* w=a.w13+4*off+l%4;
        Dot z{},h{};
        if(j.n>8) sk_dot<48/S,true>(z,h,w,a.s13+off,p,(j.split_slot(r+8)/8-x)*(H/8));
        else sk_dot<48/S,false>(z,h,w,a.s13+off,p,0);
        save(a.work,j,z,c,row,sk);
        if(j.n>8) save(a.work,j,h,c+8,row,sk);
        __syncthreads();
        if(!t) {
            U old;
            asm volatile("atom.acq_rel.gpu.global.inc.u32 %0,[%1],%2;"
                : "=r"(old) : "l"(&a.work->done[id][b]),"r"(S-1) : "memory");
            last=old==S-1;
        }
        __syncthreads();
        if(last) for(int u=t/32;u<j.n;u+=4) {
            int slot=j.at(u);
            if(slot<0) continue;
            int m=b*32+l;
            BF* dst=a.mid+slot*a.I+m;
            float x=silu(a.work,slot,m);
            dst[0]=__float2bfloat16_rn(x);
        }
    }
}
DEV void add(Args a,const Job& j,Dot z,int c,int off) {
    #pragma unroll
    for(int k=0;k<2;k++) {
        int p=c+k<j.n?j.at(c+k):-1;
        if(p>=0) {
            float* dst=a.out+(p/8)*H+off;
            float r=a.route[p]*a.scale;
            atomicAdd(dst,r*(k?z.b:z.a));
            atomicAdd(dst+8,r*(k?z.d:z.c));
        }
    }
}
template<int I>
__global__ void __launch_bounds__(128,8) w2(Args a) {
    int l=threadIdx.x%32,tile=4*blockIdx.x+threadIdx.x/32,r=l/4,c=2*(l%4);
    int id=blockIdx.y;
    if(id<*a.count) {
        const Job& j=a.jobs[id];
        int off=(j.e*192+tile)*(I/64)*8+r,p=j.split_slot(r);
        auto w=a.w2+4*off+l%4;
        Dot z{},h{};
        if(j.n>8) sk_dot<I/64,true>(z,h,w,a.s2+off,a.mid+p*I,(j.split_slot(r+8)-p)*(I/8));
        else sk_dot<I/64,false>(z,h,w,a.s2+off,a.mid+p*I,0);
        asm volatile("" ::: "memory");
        add(a,j,z,c,tile*16+r);
        if(j.n>8) add(a,j,h,c+8,tile*16+r);
    }
}
#undef DEV
int run(Args a,cudaStream_t stream) {
    w13<<<dim3(a.I/32,S,a.n),128,0,stream>>>(a);
    int err=cudaGetLastError();
    if(err) return err;
    if(a.I==384) w2<384><<<dim3(48,a.n),128,0,stream>>>(a);
    else w2<192><<<dim3(48,a.n),128,0,stream>>>(a);
    return cudaGetLastError();
}
}
int e1_forward_splitk(int inner,int tokens,float scale,
    const U* w13,const BF* s13,const U* w2,const BF* s2,const BF* x,const float* route,
    int* jobs,int* count,BF* mid,float* out,int top_k,cudaStream_t stream,E1SplitK* work,const int* ids) {
    if((inner!=192 && inner!=384) || tokens<1 || tokens>24 || top_k<1 || top_k>8 ||
       !std::isfinite(scale) || !work || !jobs || !count || !w13 || !s13 || !w2 || !s2 ||
       !x || !route || !mid || !out) return cudaErrorInvalidValue;
    if(ids) {
        plan_split<<<1,32*((tokens+3)/4),0,stream>>>(ids,jobs,count,tokens);
        int err=cudaGetLastError();
        if(err) return err;
    }
    return sk::run({{(const uint4*)w13,(const uint4*)w2,(const U*)s13,(const U*)s2,
        x,(const Job*)jobs,route,mid,out,inner,tokens,top_k*tokens,count,scale},work},stream);
}
int f40::w4_down(const f40::Args& f,bool wide,cudaStream_t st,const w2scat::Plan* scatter) {
    v3::Args a{nullptr,(const uint4*)f.w2,nullptr,f.s2,nullptr,(const v3::Job*)f.jobs,
               f.route,f.mid,f.out,f.I,f.T,f.n,f.count,f.scale};
    if(wide) v3::down_t8(a,scatter,st);
    else if(a.I==384) v3::w2_reduce_v3<384><<<dim3(48,a.n),128,0,st>>>(a);
    else v3::w2_reduce_v3<192><<<dim3(48,a.n),128,0,st>>>(a);
    return cudaGetLastError();
}
