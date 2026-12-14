#include <cuda_runtime.h>
#include <cuda_bf16.h>
namespace f15 {
using B = __nv_bfloat16;
using U = unsigned;
constexpr int H=3072, E=256, Jobs=(512*8+15*E)/16;
struct Plan {
    int bad,count,info[Jobs],pair[Jobs][16];
};
static_assert(sizeof(Plan)<=32*3072*sizeof(B));
struct Args {
    const uint4 *w13,*w2;
    const U *s13,*s2;
    const B *x;
    const float *route;
    B *mid;
    float *out;
    const Plan *p;
    int t,i,mode; float scale;
};
__global__ void group(const int* ids,int total,Plan* p) {
    __shared__ int hist[E],base[E],size,bad;
    int i=threadIdx.x, lane=i&31;
    if (i<E) hist[i]=0;
    if (!i) size=bad=0;
    __syncthreads();
    int e[8],rank[8];
    #pragma unroll
    for (int k=0;k<8;k++) {
        int j=i+k*512;
        if (j<total) {
            int id=ids[j];
            if (U(id)>=E) { if(id!=-1) atomicExch(&bad,1); e[k]=-1; continue; }
            e[k]=id;
            rank[k]=atomicAdd(hist+id,1);
        }
    }
    __syncthreads();
    if (i<E) {
        int n=(hist[i]+15)/16, s=n;
        #pragma unroll
        for (int d=1;d<32;d*=2) {
            int v=__shfl_up_sync(~0u,s,d);
            if (lane>=d) s+=v;
        }
        int start=0;
        if (lane==31) start=atomicAdd(&size,s);
        base[i]=__shfl_sync(~0u,start,31)+s-n;
    }
    __syncthreads();
    if (!i) { p->bad=bad; p->count=size; }
    #pragma unroll
    for (int k=0;k<8;k++) if (i+k*512<total && e[k]>=0) {
        int id=e[k],r=rank[k],job=base[id]+r/16;
        p->pair[job][r&15]=i+k*512;
        if (!(r&15)) p->info[job]=id+256*min(16,hist[id]-r);
    }
}
#define D __device__ __forceinline__
struct Weight { uint4 q; U s,t; };
struct Vec { uint4 x,y; };
struct Dot { float a,b,c,d; };
struct Acc { Dot x,y; };
template<bool Wide,bool Direct>
D Weight fetch(const uint4* w,const U* s,int g,bool compact=false) {
    int l=threadIdx.x&31;
    auto p=w+32*g+(compact ? (l/4)*2+(l&1) : l);
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
    if constexpr (Wide && !Direct) {
        uint2 z=__ldg(reinterpret_cast<const uint2*>(s)+4*g+(l&3));
        return {v,z.x,z.y};
    } else return {v,__ldg(s+8*g+l/4),0};
}
D Vec read(const B* x,int g,bool tail) {
    int k=threadIdx.x&3;
    if (tail && k>1) return {};
    auto a=reinterpret_cast<const uint4*>(x+64*g+16*k);
    return {a[0],a[1]};
}
D U fma2(U a,U b,U c) {
    U t;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(t) : "r"(a),"r"(b),"r"(c));
    return t;
}
D U sub2(U a,U b) {
    U t;
    asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(t) : "r"(a),"r"(b));
    return t;
}
D U inject(U q,U base) {
    U t;
    asm("lop3.b32 %0,%1,0x000f000f,%2,0xea;" : "=r"(t) : "r"(q),"r"(base));
    return t;
}
D U low(U q) { return sub2(inject(q,0x41804180u),0x41884188u); }
D U high(U q) { return fma2(q&0x00f000f0u,0x7e807e80u,0xbf80bf80u); }
D void mma(Dot& z,U a,U b,U c,U d,U x,U y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(z.a),"+f"(z.b),"+f"(z.c),"+f"(z.d)
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(x),"r"(y));
}
template<bool Wide>
D void product(Acc& z,U a,U b,U c,U d,U x,U y,U v,U w) {
    if constexpr (Wide) {
        mma(z.x,x,v,y,w,a,c);
        mma(z.y,x,v,y,w,b,d);
    } else mma(z.x,a,b,c,d,x,y);
}
struct Split { U hi,lo; };
D Split dequant(U q,U s) {
    U a=inject(q,0x43004300u);
    U bias=fma2(s,0xc100c100u,0);
    U h=fma2(sub2(a,0x43004300u),s,bias);
    return {h,fma2(sub2(a,0x43084308u),s,h^0x80008000u)};
}
template<bool Wide,bool Direct>
D void step(Acc& z,U q,U s,U x,U y,U v,U w) {
    if constexpr (Direct) {
        U u=__byte_perm(s,s,0x1010),t=__byte_perm(s,s,0x3232);
        Split a=dequant(q,u), b=dequant(q>>4,t);
        Split c=dequant(q>>8,u),d=dequant(q>>12,t);
        product<Wide>(z,a.hi,b.hi,c.hi,d.hi,x,y,v,w);
        product<Wide>(z,a.lo,b.lo,c.lo,d.lo,x,y,v,w);
    } else {
        U r=__byte_perm(q,q,0x2301);
        product<Wide>(z,low(q),high(q),low(r),high(r),x,y,v,w);
    }
}
D float lo(U z) { return __uint_as_float(z<<16); }
D float hi(U z) { return __uint_as_float(z&0xffff0000u); }
D void add(Dot& d,Dot v,float a,float b,float c,float e) {
    d.a=fmaf(v.a,a,d.a); d.b=fmaf(v.b,b,d.b);
    d.c=fmaf(v.c,c,d.c); d.d=fmaf(v.d,e,d.d);
}
template<bool Wide,bool Direct>
D void consume(Acc& acc,Weight w,const B* x,const B* y,int g,bool tail=false) {
    Vec a=read(x,g,tail),b{};
    if constexpr (Wide) b=read(y,g,tail);
    Acc tmp{};
    Acc& z=Direct ? acc : tmp;
    step<Wide,Direct>(z,w.q.x,w.s,a.x.x,a.x.y,b.x.x,b.x.y);
    step<Wide,Direct>(z,w.q.y,w.s,a.x.z,a.x.w,b.x.z,b.x.w);
    step<Wide,Direct>(z,w.q.z,w.s,a.y.x,a.y.y,b.y.x,b.y.y);
    step<Wide,Direct>(z,w.q.w,w.s,a.y.z,a.y.w,b.y.z,b.y.w);
    if constexpr (!Direct) {
        if constexpr (Wide) {
            uint2 s={w.s,w.t};
            add(acc.x,tmp.x,lo(s.x),lo(s.y),lo(s.x),lo(s.y));
            add(acc.y,tmp.y,hi(s.x),hi(s.y),hi(s.x),hi(s.y));
        } else {
            add(acc.x,tmp.x,lo(w.s),lo(w.s),hi(w.s),hi(w.s));
        }
    }
}
D void merge(Dot& d) {
    d.a+=__shfl_xor_sync(~0u,d.a,18);
    d.b+=__shfl_xor_sync(~0u,d.b,18);
    d.c+=__shfl_xor_sync(~0u,d.c,18);
    d.d+=__shfl_xor_sync(~0u,d.d,18);
}
template<bool Gate,bool Direct>
D void store(const Args& a,int pair,int row,float u,float v) {
    constexpr float factor=Direct ? 1.f : 8.f;
    if constexpr (Gate) {
        u*=factor; v*=factor;
        a.mid[pair*a.i+row]=__float2bfloat16_rn(__fdividef(u,1.f+__expf(-u))*v);
    } else {
        float r=a.route[pair]*(a.scale*factor);
        float* p=a.out+pair/8*H+row;
        atomicAdd(p,r*u);
        atomicAdd(p+8,r*v);
    }
}
template<int I,bool Wide,bool Direct>
D void tile(const Args& a,int e,int n,const int* pairs) {
    constexpr bool gate=I==0;
    constexpr int G=gate?48:(I+63)/64;
    int l=threadIdx.x&31,r=l/4,c=2*(l&3);
    int warp=blockIdx.x*4+threadIdx.x/32;
    bool fold=gate && !Wide && n<=4;
    int m=warp*(fold?4:8);
    if (gate && m>=a.i) return;
    int part=fold ? (r/4)*24 : 0;
    int row=m+(fold ? r&3 : r);
    int idx=gate ? (e*a.i+row)/8 : e*(H/16)+warp;
    bool compact=I==160 && (a.mode&1);
    auto w=(gate?a.w13:a.w2)+idx*(compact?80:G*32)+32*part;
    auto s=(gate?a.s13:a.s2)+(idx*G+part)*8;
    if (fold) { w+=4*((row&7)-r); s+=(row&7)-r; }
    int p=pairs[min(fold?r&3:r,n-1)];
    auto x=gate ? a.x+p/8*H+64*part : a.mid+p*I;
    const B* y=nullptr;
    if constexpr (Wide) {
        int q=pairs[min(r+8,n-1)];
        y=gate ? a.x+q/8*H : a.mid+q*I;
    }
    Acc z{};
    Weight f=fetch<Wide,Direct>(w,s,0),h=fetch<Wide,Direct>(w,s,1);
    if constexpr (gate) {
        int end=fold?24:48;
        #pragma unroll 1
        for (int g=0;g<end-2;g+=2) {
            Weight u=fetch<Wide,Direct>(w,s,g+2),v=fetch<Wide,Direct>(w,s,g+3);
            consume<Wide,Direct>(z,f,x,y,g);
            consume<Wide,Direct>(z,h,x,y,g+1);
            f=u; h=v;
        }
        consume<Wide,Direct>(z,f,x,y,end-2);
        consume<Wide,Direct>(z,h,x,y,end-1);
        if (fold) merge(z.x);
    } else {
        #pragma unroll
        for (int g=0;g<G;g++) {
            Weight next{};
            if (g+2<G) next=fetch<Wide,Direct>(w,s,g+2,compact && g==0);
            consume<Wide,Direct>(z,f,x,y,g,I==160 && g==2);
            f=h; h=next;
        }
    }
    if constexpr (Wide) {
        int col=warp*(gate?8:16)+c;
        store<gate,Direct>(a,p,col,z.x.a,z.y.a);
        store<gate,Direct>(a,p,col+1,z.x.b,z.y.b);
        if (r+8<n) {
            int q=pairs[r+8];
            store<gate,Direct>(a,q,col,z.x.c,z.y.c);
            store<gate,Direct>(a,q,col+1,z.x.d,z.y.d);
        }
    } else {
        int col=gate ? row : warp*16+r;
        if ((!fold || r<4) && c<n)
            store<gate,Direct>(a,pairs[c],col,z.x.a,z.x.c);
        if ((!fold || r<4) && c+1<n)
            store<gate,Direct>(a,pairs[c+1],col,z.x.b,z.x.d);
    }
}
template<int I,bool Direct>
__global__ __launch_bounds__(128) void project(Args a) {
    if constexpr (!I) {
        int start=(blockIdx.y*gridDim.x+blockIdx.x)*128+threadIdx.x;
        for (int k=start;k<a.t*(H/4);k+=128*gridDim.x*gridDim.y)
            reinterpret_cast<float4*>(a.out)[k]={};
    }
    int j=blockIdx.y;
    if (j>=a.p->count) return;
    int h=a.p->info[j],n=h>>8,e=h&255;
    if (n>8) tile<I,true,Direct>(a,e,n,a.p->pair[j]);
    else tile<I,false,Direct>(a,e,n,a.p->pair[j]);
}
#undef D
extern "C" int e9_fwht(const B*,B*,int,int,int,cudaStream_t);
template<bool Direct>
int run(Args a,int jobs,cudaStream_t st) {
    project<0,Direct><<<dim3(a.i/16,jobs),128,0,st>>>(a);
    auto rc=cudaGetLastError();
    if (rc) return rc;
    if(a.mode&8) {
        int err=e9_fwht(a.mid,a.mid,8*a.t,a.i,64,st);
        if(err) return err;
    }
    switch(a.i) {
#define CASE(N) case N: project<N,Direct><<<dim3(H/64,jobs),128,0,st>>>(a); return cudaGetLastError()
        CASE(128); CASE(160); CASE(192); CASE(256); CASE(320); CASE(384);
#undef CASE
    }
    return cudaErrorInvalidValue;
}
extern "C" int f15_plan_bytes() { return sizeof(Plan); }
extern "C" const char* f15_error(int rc) { return cudaGetErrorString(cudaError_t(rc)); }
extern "C" int f15_group(int t,const int* ids,Plan* p,cudaStream_t st) {
    if (t<1 || t>512 || !p || !ids) return cudaErrorInvalidValue;
    group<<<1,512,0,st>>>(ids,t*8,p);
    return cudaGetLastError();
}
extern "C" int f15_forward(int t,int i,int mode,float scale,const int* ids,const float* route,
        const B* x,const uint4* w13,const U* s13,const uint4* w2,const U* s2,
        void* scratch,B* mid,float* out,cudaStream_t st) {
    auto p=(Plan*)scratch;
    if ((i!=128 && i!=160 && i!=192 && i!=256 && i!=320 && i!=384) ||
        (U(mode)>7 && (mode!=8 || i%64)) || ((mode&1) && i!=160) || !route || !x || !w13 || !s13 ||
        !w2 || !s2 || !mid || !out) return cudaErrorInvalidValue;
    int rc=f15_group(t,ids,p,st);
    if (rc) return rc;
    Args a{w13,w2,s13,s2,x,route,mid,out,p,t,i,mode,scale};
    int jobs=(8*t+15*E)/16;
    return mode&4 ? run<true>(a,jobs,st) : run<false>(a,jobs,st);
}
}
