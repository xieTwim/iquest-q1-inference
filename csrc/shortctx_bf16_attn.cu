#include "shortctx_bf16_attn.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
namespace iq1::sc {
namespace {
using BF=__nv_bfloat16;
using U=uint32_t;
#define DEV __device__ __forceinline__
constexpr U All=0xffffffffu;
constexpr int Tile=16*D*sizeof(BF);
struct alignas(16) Partial { float4 o[32]; float2 ml; };
static_assert(sizeof(Partial)==132*sizeof(float) && 2*2*12<=256/sizeof(U));
struct Args {
    Plan p;
    int pitch,pages,stride;
    float scale;
    const BF *query,*k,*v,*sink;
    const int *table,*lengths;
    const uint64_t* tree;
    BF* out;
    float *fp32,*stats;
    __nv_fp8x2_e4m3* fp8;
    float* scales;
    U* counters;
    DEV Partial* part(int group,int s,int r) const {
        auto base=reinterpret_cast<Partial*>(counters+64);
        return base+(group*stride+s)*Rows+r;
    }
};
struct alignas(128) Storage {
    unsigned char query[Rows*D*2];
    union {
        unsigned char buf[Warps][3][Tile];
        struct {
            float o[Warps][Rows][132];
            float2 ml[Warps][Rows];
        } reduce;
    };
};
DEV U addr(void* p) { return U(__cvta_generic_to_shared(p)); }
DEV void copy16(U dst,const BF* src,bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst),"l"(src),"r"(ok?16:0) : "memory");
}
DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template<int N> DEV void wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
    __syncwarp();
}
DEV size_t slot(const Args& a,int b,int t) {
    if (!a.table) return size_t(b)*(a.pitch?a.pitch:a.p.cap)+t;
    int id=a.table[size_t(b)*a.pitch+(t>>6)];
    if (U(id)>=U(a.pages)) __trap();
    return size_t(id)*64+(t&63);
}
DEV void stage(U dst,const BF* x,size_t start,int h,int g,int remain,int lane) {
    int ch=lane&15;
    #pragma unroll
    for (int i=0;i<8;++i) {
        int r=2*i+(lane>>4);
        size_t off=r<remain ? ((start+r)*h+g)*D+8*ch : 0;
        copy16(dst+swizzle(r,ch),x+off,r<remain);
    }
    commit();
}
DEV void mma(float* c,U* a,U b0,U b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
DEV float weight(float x,float top) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x-top));
    return x==-INFINITY ? 0.f : y;
}
DEV U transpose(float a,float b,int lane) {
    auto z=__floats2bfloat162_rn(a,b);
    U bits=*reinterpret_cast<U*>(&z);
    int src=8*(lane&3)+(lane>>3);
    return __byte_perm(__shfl_sync(All,bits,src),__shfl_sync(All,bits,src+4),
                       lane&4 ? 0x7632 : 0x5410);
}
struct State {
    float m[2],l[2],o[8][4];
};
DEV void stripe(State& s,U ka,U va,const U (&q)[8][2],int lane,int base,
                int prefix,const U (&bits)[2],float scale2,bool next) {
    float z[4]={};
    #pragma unroll
    for (int i=0;i<8;++i) {
        U k[4],ptr=ka+swizzle(lane&15,2*i+(lane>>4));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(k[0]),"=r"(k[1]),"=r"(k[2]),"=r"(k[3]) : "r"(ptr) : "memory");
        mma(z,k,q[i][0],q[i][1]);
    }
    float keep[2];
    #pragma unroll
    for (int j=0;j<2;++j) {
        U allow=visible(base,prefix,bits[j])>>(lane>>2);
        float x=(allow&1) ? z[j]*scale2 : -INFINITY;
        float y=(allow&256) ? z[j+2]*scale2 : -INFINITY;
        float high=fmaxf(x,y);
        #pragma unroll
        for (int d=4;d<=16;d*=2) high=fmaxf(high,__shfl_xor_sync(All,high,d));
        float top=fmaxf(s.m[j],high);
        keep[j]=weight(s.m[j],top);
        z[j]=weight(x,top);
        z[j+2]=weight(y,top);
        float sum=z[j]+z[j+2];
        #pragma unroll
        for (int d=4;d<=16;d*=2) sum+=__shfl_xor_sync(All,sum,d);
        s.l[j]=fmaf(s.l[j],keep[j],sum);
        s.m[j]=top;
    }
    U p[2];
    #pragma unroll
    for (int i=0;i<2;++i) {
        float x=z[2*i],y=z[2*i+1];
        p[i]=transpose(x,y,lane);
    }
    if (next) wait<1>(); else wait<0>();
    #pragma unroll
    for (int i=0;i<8;++i) {
        U v[4],ptr=va+swizzle((lane&7)+8*(lane>>4),2*i+((lane>>3)&1));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]) : "r"(ptr) : "memory");
        #pragma unroll
        for (int j=0;j<4;++j) s.o[i][j]*=keep[j&1];
        mma(s.o[i],v,p[0],p[1]);
    }
}
struct Result { float m,l; float4 x; };
DEV void add(Result& y,float2 ml,float4 x) {
    float w=weight(ml.x,y.m);
    y.l=fmaf(w,ml.y,y.l);
    y.x.x=fmaf(w,x.x,y.x.x);
    y.x.y=fmaf(w,x.y,y.x.y);
    y.x.z=fmaf(w,x.z,y.x.z);
    y.x.w=fmaf(w,x.w,y.x.w);
}
DEV Result local_reduce(Storage& sm,const State& s,int w,int lane) {
    int pair=2*(lane&3),quad=lane>>2;
    __syncthreads();
    #pragma unroll
    for (int j=0;j<2;++j) {
        int r=pair+j;
        if (!quad) sm.reduce.ml[w][r]=make_float2(s.m[j],s.l[j]);
        #pragma unroll
        for (int i=0;i<8;++i) {
            sm.reduce.o[w][r][16*i+quad]=s.o[i][j];
            sm.reduce.o[w][r][16*i+quad+8]=s.o[i][j+2];
        }
    }
    __syncthreads();
    Result y{-INFINITY,0,{}};
    #pragma unroll
    for (int i=0;i<Warps;++i) y.m=fmaxf(y.m,sm.reduce.ml[i][w].x);
    #pragma unroll
    for (int i=0;i<Warps;++i)
        add(y,sm.reduce.ml[i][w],reinterpret_cast<float4*>(sm.reduce.o[i][w])[lane]);
    return y;
}
DEV bool publish(Args& a,int group,int sid,int n,int w,int lane,Result& y) {
    Partial* dst=a.part(group,sid,w);
    dst->o[lane]=y.x;
    if (!lane) dst->ml=make_float2(y.m,y.l);
    __shared__ int last;
    __syncthreads();
    if (!threadIdx.x) {
        U old;
        asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
            : "=r"(old) : "l"(a.counters+group),"r"(n-1) : "memory");
        last=old==U(n-1);
    }
    __syncthreads();
    if (!last) return false;
    y={-INFINITY,0,{}};
    float2 ml[MaxSplits];
    float4 val[MaxSplits];
    #pragma unroll
    for (int i=0;i<MaxSplits;++i) {
        ml[i]=make_float2(-INFINITY,0);
        val[i]={};
        if (i<n) {
            Partial* t=a.part(group,i,w);
            ml[i]=t->ml;
            val[i]=t->o[lane];
        }
        y.m=fmaxf(y.m,ml[i].x);
    }
    #pragma unroll
    for (int i=0;i<MaxSplits;++i) add(y,ml[i],val[i]);
    return true;
}
DEV void emit(const Args& a,int row,int g,int lane,Result y) {
    int off=row*D+4*lane;
    float dot=0;
    #pragma unroll
    for (int i=0;i<4;++i)
        dot+=float(a.query[off+i])*float(a.sink[g*D+4*lane+i]);
    #pragma unroll
    for (int i=16;i;i>>=1) dot+=__shfl_xor_sync(All,dot,i);
    float sink=dot*(a.scale*1.4426950408889634f);
    float top=fmaxf(y.m,sink);
    float w=weight(y.m,top);
    float inv=w/(y.l*w+weight(sink,top));
    if (a.stats && !lane) {
        a.stats[2*row]=fmaf(y.m,0.6931471805599453f,logf(y.l));
        a.stats[2*row+1]=y.l*inv;
    }
    float4 z=make_float4(y.x.x*inv,y.x.y*inv,y.x.z*inv,y.x.w*inv);
    if (a.fp32) reinterpret_cast<float4*>(a.fp32)[off/4]=z;
    auto u=__floats2bfloat162_rn(z.x,z.y),v=__floats2bfloat162_rn(z.z,z.w);
    auto dst=reinterpret_cast<__nv_bfloat162*>(a.out)+off/2;
    dst[0]=u;
    dst[1]=v;
    if (a.fp8) {
        float2 x=__bfloat1622float2(u),y2=__bfloat1622float2(v);
        float peak=fmaxf(fmaxf(fabsf(x.x),fabsf(x.y)),fmaxf(fabsf(y2.x),fabsf(y2.y)));
        #pragma unroll
        for (int i=16;i;i>>=1) peak=fmaxf(peak,__shfl_xor_sync(All,peak,i));
        peak=fmaxf(peak,1.e-10f);
        float mul=448.f/peak;
        a.fp8[off/2]=__nv_fp8x2_e4m3(make_float2(x.x*mul,x.y*mul));
        a.fp8[off/2+1]=__nv_fp8x2_e4m3(make_float2(y2.x*mul,y2.y*mul));
        if (!lane) a.scales[row]=peak*(1.f/448.f);
    }
}
template<bool Split>
__global__ __launch_bounds__(256,2) void attention(Args a) {
    int sid=blockIdx.x,group=blockIdx.y,g=blockIdx.z%a.p.h,b=blockIdx.z/a.p.h;
    int first=group*Rows,len=a.lengths[b];
    if (U(len)>U(a.p.cap)) __trap();
    if (len<a.p.q) len=0;
    int n=Split ? a.p.splits(len) : 1;
    if (sid>=n) return;
    int tid=threadIdx.x,w=tid>>5,lane=tid&31;
    extern __shared__ __align__(128) unsigned char mem[];
    Storage& sm=*reinterpret_cast<Storage*>(mem);
    U qa=addr(sm.query);
    if (tid<128) {
        int r=first+tid/16;
        bool ok=r<6*a.p.q;
        int off=ok ? a.p.row(b,g,r)*D+8*(tid&15) : 0;
        copy16(qa+swizzle(tid/16,tid&15),a.query+off,ok);
    }
    commit();
    int base=16*(a.p.cut(len,sid,n)+w),hi=16*a.p.cut(len,sid+1,n);
    U ka=addr(sm.buf[w][0]),va=ka+Tile,spare=va+Tile;
    if (base<hi) {
        size_t start=slot(a,b,base);
        stage(ka,a.k,start,a.p.h,g,len-base,lane);
        stage(va,a.v,start,a.p.h,g,len-base,lane);
        wait<2>();
    } else wait<0>();
    __syncthreads();
    U q[8][2],bits[2];
    #pragma unroll
    for (int i=0;i<8;++i) {
        U ptr=qa+swizzle(lane&7,2*i+((lane>>3)&1));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
            : "=r"(q[i][0]),"=r"(q[i][1]) : "r"(ptr) : "memory");
    }
    #pragma unroll
    for (int i=0;i<2;++i) {
        int j=(first+2*(lane&3)+i)/6;
        bits[i]=j<a.p.q ? suffix(a.p.q,j,a.tree ? a.tree+b*a.p.q : nullptr) : 0;
    }
    State s{{-INFINITY,-INFINITY},{},{}};
    #pragma unroll 1
    for (;base<hi;base+=16*Warps) {
        int next=base+16*Warps;
        wait<1>();
        size_t start=0;
        if (next<hi) {
            start=slot(a,b,next);
            stage(spare,a.k,start,a.p.h,g,len-next,lane);
        }
        stripe(s,ka,va,q,lane,base,len-a.p.q,bits,a.scale*1.4426950408889634f,next<hi);
        __syncwarp();
        if (next<hi) {
            stage(ka,a.v,start,a.p.h,g,len-next,lane);
            U tmp=va;
            va=ka; ka=spare; spare=tmp;
        }
    }
    Result y=local_reduce(sm,s,w,lane);
    if constexpr (Split) {
        bool sink_owner=n==1?sid==0:publish(a,blockIdx.z*a.p.tiles()+group,sid,n,w,lane,y);
        if (!sink_owner) return;
    }
    if (first+w<6*a.p.q) emit(a,a.p.row(b,g,first+w),g,lane,y);
}
#undef DEV
}
}
extern "C" size_t iq1_sc_bytes(int b,int q,int h,int cap,int forced) {
    return iq1::sc::Plan{b,q,h,cap,forced}.bytes();
}
extern "C" int iq1_sc_prepare() {
    using namespace iq1::sc;
    auto attr=cudaFuncAttributeMaxDynamicSharedMemorySize;
    auto rc=cudaFuncSetAttribute(attention<true>,attr,sizeof(Storage));
    return rc==cudaSuccess ? cudaFuncSetAttribute(attention<false>,attr,sizeof(Storage)) : rc;
}
extern "C" int iq1_sc_run(int b,int q,int h,int cap,int forced,int pitch,int pages,float scale,
    const void* query,const void* k,const void* v,const void* sink,
    const int* table,const int* lengths,const uint64_t* tree,
    void* out,float* fp32,float* stats,void* fp8,float* scales,void* workspace,void* stream) {
    using namespace iq1::sc;
    Plan p{b,q,h,cap,forced};
    if (!p.valid() || !query || !k || !v || !sink || !lengths || !out ||
        (table && (pitch<(cap+63)/64 || pages<1)) || (!!fp8!=!!scales) ||
        (p.bytes() && !workspace) || !(scale>0 && std::isfinite(scale)) ||
        ((uintptr_t(query)|uintptr_t(k)|uintptr_t(v)|uintptr_t(sink)|uintptr_t(out)|
          uintptr_t(workspace)|uintptr_t(fp32)|uintptr_t(fp8))&15) ||
        (uintptr_t(tree)&7) || ((uintptr_t(lengths)|uintptr_t(table)|uintptr_t(stats)|
                                 uintptr_t(scales))&3)) return cudaErrorInvalidValue;
    int n=p.splits(cap);
    Args a{p,pitch,pages,n,scale,static_cast<const BF*>(query),static_cast<const BF*>(k),
           static_cast<const BF*>(v),static_cast<const BF*>(sink),table,lengths,tree,
           static_cast<BF*>(out),fp32,stats,static_cast<__nv_fp8x2_e4m3*>(fp8),scales,
           static_cast<U*>(workspace)};
    dim3 grid(n,p.tiles(),b*h);
    auto st=static_cast<cudaStream_t>(stream);
    if (n==1) attention<false><<<grid,256,sizeof(Storage),st>>>(a);
    else attention<true><<<grid,256,sizeof(Storage),st>>>(a);
    return cudaGetLastError();
}
