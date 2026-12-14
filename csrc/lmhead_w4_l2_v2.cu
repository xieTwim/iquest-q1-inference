#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <algorithm>
#include <math_constants.h>
#include <cstdint>
#include <cstring>
#include "head_v2.cuh"
namespace headv2 {
__device__ __forceinline__ Key pack(float f, int id) {
    U b = f == 0.f ? 0u : __float_as_uint(f);
    U ord = (b >> 31) ? ~b : (b ^ 0x80000000u);
    return (Key(ord) << 32) | ~U(id);
}
__device__ __forceinline__ float value(Key k) {
    U b = k >> 32;
    return __uint_as_float((b >> 31) ? (b ^ 0x80000000u) : ~b);
}
__device__ __forceinline__ Key larger(Key a, Key b) { return a > b ? a : b; }
__device__ __forceinline__ Key warp_max(Key x) {
    U hi = __reduce_max_sync(ALL, U(x >> 32));
    U lo = __reduce_max_sync(ALL, hi == U(x >> 32) ? U(x) : 0u);
    return (Key(hi) << 32) | lo;
}
template<int K> struct List {
    Key a[K];
    __device__ __forceinline__ void add(Key v) {
        #pragma unroll
        for (int j = 0; j < K; ++j) {
            Key old = a[j];
            a[j] = larger(v, old);
            v = v < old ? v : old;
        }
    }
    __device__ __forceinline__ void pop_if(Key winner) {
        if (winner == a[0]) {
            #pragma unroll
            for (int i = 0; i < K-1; ++i) a[i] = a[i+1];
            a[K-1] = 0;
        }
    }
};
template<class A, class B>
__device__ __forceinline__ A bits(B x) {
    static_assert(sizeof(A) == sizeof(B));
    A a;
    memcpy(&a, &x, sizeof(a));
    return a;
}
__device__ __forceinline__ float2 fp8pair(U x) {
    __nv_fp8x2_e4m3 q;
    q.__x = static_cast<unsigned short>(x);
    return static_cast<float2>(q);
}
__device__ __forceinline__ U bf_pair(float2 x) {
    return bits<U>(__float22bfloat162_rn(x));
}
__device__ __forceinline__ void mma(float* c, U a0, U a1, U a2, U a3, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int NW = 8, STRIDE = D/8+1, WG = 32;
constexpr int PIPE = 2*4*WG;
__device__ __forceinline__ void copy4(uint4* dst, const uint4* src) {
    unsigned a = __cvta_generic_to_shared(dst);
    #pragma unroll
    for (int i=0; i<4; ++i)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
            :: "r"(a+i*WG*16), "l"(src+i*2) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ U qpair(U q) {
    U r, v;
    asm("lop3.b32 %0,%1,0x000f000f,0x43004300,0xea;" : "=r"(r) : "r"(q));
    asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(v) : "r"(r),"r"(0x43084308u));
    return v;
}
__device__ __forceinline__ U e4(U q) {
    U a = ((q & 0x007f007f)<<4) | ((q & 0x00800080)<<8), v;
    asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(v) : "r"(a),"r"(0x7b807b80u));
    return v;
}
__device__ __forceinline__ uint4 load128(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
    return v;
}
template<int F>
__device__ __forceinline__ uint4 rearrange(uint4 a) {
    if constexpr (F==BF16) return a;
    U b=F==W4?a.z:a.y, c=F==W4?a.y:a.z;
    return make_uint4(__byte_perm(a.x,b,0x5410), __byte_perm(a.x,b,0x7632),
                      __byte_perm(c,a.w,0x5410), __byte_perm(c,a.w,0x7632));
}
__device__ __forceinline__ uint2 scale4(const BF* s) {
    if (!(uintptr_t(s)&7)) return __ldg(reinterpret_cast<const uint2*>(s));
    return make_uint2(__bfloat16_as_ushort(s[0])|(U(__bfloat16_as_ushort(s[1]))<<16),
                      __bfloat16_as_ushort(s[2])|(U(__bfloat16_as_ushort(s[3]))<<16));
}
__device__ __forceinline__ float element(uint2 q,int i) {
    U v=i<2?q.x:q.y;
    return __uint_as_float((i&1)?(v&0xffff0000u):(v<<16));
}
template<int F,int G>
__device__ __forceinline__ void dot(const Params& p, int lo,int hi, int begin,int count,
        const uint4* x, uint4* pipe, float (&out)[G][4]) {
    const int lane=threadIdx.x&31, t=lane&3, r=lane>>2;
    const auto w=static_cast<const uint4*>(p.w);
    if constexpr (F==W4) {
        const BF* scale=static_cast<const BF*>(p.scale);
        const int wr=(t<2?lo:hi)*96+(t&1);
        const int sw=(r^((t>>1)*2))*2+(t>>1)*16+(t&1);
        copy4(pipe+sw,w+wr+2*begin);
        #pragma unroll 1
        for (int g=begin; g<begin+count; g+=4) {
            uint2 ls=scale4(scale+lo*48+g), hs=scale4(scale+hi*48+g);
            int cur=(g&4)*WG, next=cur^(4*WG);
            if (g+4<begin+count) {
                copy4(pipe+next+sw,w+wr+2*g+8);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            #pragma unroll
            for (int i=0; i<4; ++i) {
                auto z=reinterpret_cast<const uint2*>(pipe+cur+i*WG);
                uint2 a=z[r*4+t], b=z[32+(r^2)*4+t];
                float sl=element(ls,i), sh=element(hs,i);
                float f[G][4]={};
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    U q=h?a.y:a.x, u=h?b.y:b.x;
                    #pragma unroll
                    for (int j=0;j<G;++j) {
                        uint4 y=x[min(r+j*8,p.m-1)*STRIDE+(g+i)*8+t*2+h];
                        mma(f[j],qpair(q),qpair(u),qpair(q>>4),qpair(u>>4),y.x,y.y);
                        mma(f[j],qpair(q>>8),qpair(u>>8),qpair(q>>12),qpair(u>>12),y.z,y.w);
                    }
                }
                #pragma unroll
                for (int j=0;j<G;++j)
                    #pragma unroll
                    for (int n=0;n<4;++n)
                        out[j][n]=fmaf(f[j][n],n<2?sl:sh,out[j][n]);
            }
            __syncwarp();
        }
    } else {
        constexpr int H=F==FP8?2:1, N=D/(8*H);
        auto a=w+lo*N+t+begin*8/H, b=w+hi*N+t+begin*8/H;
        uint4 A=load128(a), B=load128(b);
        #pragma unroll 2
        for (int i=0;i<count*8/H;i+=4) {
            uint4 u=A,v=B;
            if (i+4<count*8/H) {
                A=load128(a+i+4);
                B=load128(b+i+4);
            }
            #pragma unroll
            for (int h=0;h<H;++h) {
                U s=h?u.z:u.x, l=h?u.w:u.y, d=h?v.z:v.x, e=h?v.w:v.y;
                #pragma unroll
                for (int j=0;j<G;++j) {
                    uint4 y=x[min(r+j*8,p.m-1)*STRIDE+begin*8+(i+t)*H+h];
                    if constexpr (F==FP8) {
                        mma(out[j],e4(s),e4(d),e4(s>>8),e4(d>>8),y.x,y.y);
                        mma(out[j],e4(l),e4(e),e4(l>>8),e4(e>>8),y.z,y.w);
                    } else {
                        mma(out[j],u.x,v.x,u.y,v.y,y.x,y.y);
                        mma(out[j],u.z,v.z,u.w,v.w,y.z,y.w);
                    }
                }
            }
        }
    }
}
template<int K,int F,int S>
__device__ __forceinline__ void rank_cta(Params p,float* scores,int pitch,int start,int rows) {
    int l=threadIdx.x&31;
    for (int m=threadIdx.x/32;m<p.m;m+=NW) {
        int d=p.proposed?p.proposed[m]:-1;
        List<K> best={};
        for (int i=l;i<rows;i+=32) {
            int v=start+i, id=p.base+v;
            float y=scores[m*pitch+i];
            if constexpr (S==2) y+=scores[(p.m+m)*pitch+i];
            if constexpr (F==FP8) y*=__ldg(static_cast<const float*>(p.scale)+v);
            if (d==id) p.draft[m]=y;
            best.add(pack(y,id));
        }
        #pragma unroll
        for (int j=0;j<K;++j) {
            Key win=warp_max(best.a[0]);
            if (!l) p.partial[(m*K+j)*p.parts+blockIdx.x]=win;
            best.pop_if(win);
        }
    }
}
template<int F,int G,int S>
__global__ void project(Params p) {
    int b=blockIdx.x,n=p.parts;
    extern __shared__ uint4 mem[];
    int tid=threadIdx.x, warp=tid>>5, r=(tid&31)>>2, t=tid&3;
    for (int i=tid;i<p.m*(D/8);i+=NW*32)
        mem[i+i/(D/8)]=rearrange<F>(__ldg(reinterpret_cast<const uint4*>(p.x)+i));
    __syncthreads();
    uint4* buf=mem+p.m*STRIDE;
    auto scores=reinterpret_cast<float*>(buf+(F==W4?NW*PIPE:0));
    int u=(p.v+15)/16,first=u*b/n,last=u*(b+1)/n,start=16*first;
    int pitch=((last-first+1)/2)*32+4;
    int split=warp%S;
    for (int tile=warp/S;tile<last-first;tile+=NW/S) {
        int a=start+tile*16+r;
        float acc[G][4]={};
        dot<F,G>(p,min(a,p.v-1),min(a+8,p.v-1),split*(48/S),48/S,mem,
                 F==W4?buf+warp*PIPE:buf,acc);
        #pragma unroll
        for (int j=0;j<G;++j)
            #pragma unroll
            for (int n=0;n<4;++n) {
                int m=8*j+2*t+(n&1);
                if (m<p.m) scores[(m+split*p.m)*pitch+tile*16+r+(n/2)*8]=acc[j][n];
            }
    }
    __syncthreads();
    int rows=min(last*16,p.v)-start;
    if (p.k==1) rank_cta<1,F,S>(p,scores,pitch,start,rows);
    else if (p.k==2) rank_cta<2,F,S>(p,scores,pitch,start,rows);
    else rank_cta<4,F,S>(p,scores,pitch,start,rows);
}
template<int F>
__device__ __forceinline__ uint4 load8(const void* w, int vec) {
    if constexpr (F == BF16) return __ldg(static_cast<const uint4*>(w) + vec);
    uint2 z = __ldg(static_cast<const uint2*>(w) + vec);
    return make_uint4(bf_pair(fp8pair(z.x)), bf_pair(fp8pair(z.x>>16)),
                      bf_pair(fp8pair(z.y)), bf_pair(fp8pair(z.y>>16)));
}
template<int F, int R, bool Capture>
__global__ void fp32_project(Params p) {
    int lane = threadIdx.x & 31;
    int stripe = blockIdx.x*4 + threadIdx.x/32;
    int prop = Capture && lane < p.m ? __ldg(p.proposed+lane) : -1;
    Key best = 0;
    for (int v = stripe; v < p.v; v += p.parts) {
        float sum[R] = {};
        float rs = 1.f;
        if constexpr (F == FP8) rs = __ldg(static_cast<const float*>(p.scale)+v);
        #pragma unroll 1
        for (int vec = lane; vec < D/8; vec += 32) {
            int ix = v*(D/8) + vec;
            float w[8];
            if constexpr (F == W4) {
                U q = __ldg(static_cast<const U*>(p.w)+ix);
                float s = __bfloat162float(__ldg(static_cast<const BF*>(p.scale)+ix/8));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float z = __uint_as_float(((q >> (4*i)) & 15u) | 0x4b000000u);
                    w[i] = __fmul_rn(z-8388616.f,s);
                }
            } else {
                uint4 a = load8<F>(p.w,ix);
                U q[4] = {a.x,a.y,a.z,a.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(bits<__nv_bfloat162>(q[i]));
                    w[2*i] = __fmul_rn(f.x,rs);
                    w[2*i+1] = __fmul_rn(f.y,rs);
                }
            }
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                if (m < p.m) {
                    uint4 a = __ldg(reinterpret_cast<const uint4*>(p.x)+m*(D/8)+vec);
                    U x[4] = {a.x,a.y,a.z,a.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(bits<__nv_bfloat162>(x[i]));
                        sum[m] = __fmaf_rn(f.x,w[2*i],sum[m]);
                        sum[m] = __fmaf_rn(f.y,w[2*i+1],sum[m]);
                    }
                }
            }
        }
        float score = 0.f;
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            float x = sum[m];
            #pragma unroll
            for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(ALL,x,d);
            if (lane == m) score = x;
        }
        int id = p.base+v;
        if constexpr (Capture) {
            if (id == prop) p.draft[lane] = score;
        }
        best = larger(best,pack(score,id));
    }
    if (lane < p.m) p.partial[lane*p.parts+stripe] = best;
}
__device__ __forceinline__ void gate_row(const Params& p, int m, int a, float maximum) {
    int d = p.proposed[m];
    bool ok = false;
    if (U(d) < U(p.vocab) && U(a) < U(p.vocab) && isfinite(p.draft[m])) {
        bool greedy = p.seen[m] || p.strict[d] || p.strict[a];
        ok = greedy ? d == a : p.draft[m] >= maximum - p.delta;
    }
    p.accept[m] = uint8_t(ok);
}
template<int K>
__device__ __forceinline__ Key emit(List<K>& list, const Params& p, int m) {
    Key first = 0;
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        Key win = warp_max(list.a[0]);
        if (i == 0) first = win;
        if ((threadIdx.x&31) == 0) {
            p.ids[m*K+i] = int(~U(win));
            p.values[m*K+i] = value(win);
        }
        list.pop_if(win);
    }
    return first;
}
template<int K>
__global__ void finish(Params p) {
    __shared__ Key tmp[2*NW*K];
    int w=threadIdx.x/32, l=threadIdx.x&31;
    int n=p.m<=2?NW:1, m=w/n;
    List<K> top={};
    for (int i=threadIdx.x%(n*32);i<p.parts*K;i+=n*32)
        top.add(p.partial[m*K*p.parts+i]);
    if (n>1) {
        #pragma unroll
        for (int j=0;j<K;++j) {
            Key best=warp_max(top.a[0]);
            if (!l) tmp[w*K+j]=best;
            top.pop_if(best);
        }
        __syncthreads();
        if (w%NW) return;
        top={};
        if (l<NW*K) top.a[0]=tmp[w*K+l];
    }
    Key win=emit(top,p,m);
    if (!l && p.proposed) {
        int d=p.proposed[m];
        if (d<p.base || d>=p.base+p.v) p.draft[m]=-CUDART_INF_F;
        if (p.fuse_gate) gate_row(p,m,int(~U(win)),value(win));
    }
}
template<int K>
__global__ void merge(Params p, int ranks, const int* ids, const float* vals, const float* drafts) {
    int m = blockIdx.x, lane = threadIdx.x;
    List<K> candidates = {};
    if (lane < ranks*K) {
        int pos = (lane/K*p.m+m)*K + lane%K;
        candidates.a[0] = pack(vals[pos],ids[pos]);
    }
    emit(candidates,p,m);
    if (drafts) {
        float x = lane < ranks ? drafts[lane*p.m+m] : -CUDART_INF_F;
        #pragma unroll
        for (int d = 16; d; d >>= 1) x = fmaxf(x,__shfl_xor_sync(ALL,x,d));
        if (!lane) p.draft[m] = x;
    }
}
__global__ void verify(Params p) {
    int m = threadIdx.x;
    if (m >= p.m) return;
    gate_row(p,m,p.ids[m*p.k],p.values[m*p.k]);
}
int grid(int v,int m,int f) {
    if (v>40000) return SM*3;
#ifdef HEAD_GRID
    static_assert(HEAD_GRID==132 || HEAD_GRID==264 || HEAD_GRID==396);
    return HEAD_GRID;
#endif
    if (m>16 || (m>12 && f==W4)) return SM;
    if (m>=8 || v<=16896) return SM*2;
    return SM*3;
}
template<class Kernel>
int launch(Kernel kernel, Params p, cudaStream_t stream, int bytes=0) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(p.simt?p.parts/4:p.parts);
    cfg.blockDim=dim3(p.simt?128:NW*32);
    cfg.stream=stream;
    cfg.dynamicSmemBytes=bytes;
    if (bytes>49152) {
        int dev;
        auto rc=cudaGetDevice(&dev);
        if (rc) return rc;
        static thread_local const void* ready[32][16]={};
        int slot=p.format*4+(p.m-1)/8;
        const void* ptr=reinterpret_cast<const void*>(kernel);
        if (dev>=32 || ready[dev][slot]!=ptr) {
            rc=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,224*1024);
            if (rc) return rc;
            if (dev<32) ready[dev][slot]=ptr;
        }
    }
    cudaLaunchAttribute attr{};
    if (p.window_bytes>0 && p.budget_bytes>0) {
        attr.id=cudaLaunchAttributeAccessPolicyWindow;
        auto& win=attr.val.accessPolicyWindow;
        win.base_ptr=const_cast<void*>(p.w);
        win.num_bytes=p.window_bytes;
        win.hitRatio=fminf(1.f,float(p.budget_bytes)/p.window_bytes);
        win.hitProp=cudaAccessPropertyPersisting;
        win.missProp=cudaAccessPropertyNormal;
        cfg.attrs=&attr;
        cfg.numAttrs=1;
    }
    return cudaLaunchKernelEx(&cfg,kernel,p);
}
template<int F,int G>
int run(Params p,cudaStream_t stream) {
    int rc;
    if (p.simt) {
        constexpr int R=G==3?MAX_M:G*8;
        rc=launch(p.proposed?fp32_project<F,R,true>:fp32_project<F,R,false>,p,stream);
    } else {
        p.parts=std::min(p.parts,grid(p.v,p.m,F));
        const bool split=G==1 && p.v<=p.parts*64;
        int parts=p.parts;
        int tiles=((p.v+15)/16+parts-1)/parts;
        int pitch=((tiles+1)/2)*32+4;
        int bytes=16*(p.m*STRIDE+(F==W4?NW*PIPE:0))+4*pitch*p.m*(split?2:1);
        auto fn=project<F,G,1>;
        if constexpr (G==1) if (split) fn=project<F,G,2>;
        rc=launch(fn,p,stream,bytes);
    }
    if (rc) return rc;
    auto final=p.k==1?finish<1>:p.k==2?finish<2>:finish<4>;
    final<<<1,32*p.m*(p.m<=2?NW:1),0,stream>>>(p);
    return cudaGetLastError();
}
template<int F>
int dispatch(const Params& p,cudaStream_t s) {
    return p.m<=8?run<F,1>(p,s):p.m<=16?run<F,2>(p,s):run<F,3>(p,s);
}
bool valid(const Params& p) {
    return p.m > 0 && p.m <= MAX_M && p.vocab > 0 && p.vocab <= MAX_V &&
           p.v >= p.k && p.v <= p.vocab && p.base >= 0 && p.base <= p.vocab-p.v &&
           (p.k == 1 || ((p.k == 2 || p.k == 4) && !p.simt)) &&
           p.ids && p.values && bool(p.proposed) == bool(p.draft) && (!p.fuse_gate || p.accept) &&
           (!p.accept || (p.strict && p.seen && p.proposed && std::isfinite(p.delta) &&
                          p.delta >= 0 && p.v == p.vocab));
}
int gate(const Params& p, cudaStream_t stream, int rc) {
    if (rc || !p.accept || p.fuse_gate) return rc;
    verify<<<1,32,0,stream>>>(p);
    return cudaGetLastError();
}
}
extern "C" int head_grid(int v,int m,int f) { return headv2::grid(v,m,f); }
extern "C" int head_parts(int v, int simt) {
    if (v < 1 || v > headv2::MAX_V) return 0;
    return simt ? 4*std::min(headv2::SM*5,(v+31)/32) : headv2::SM*3;
}
extern "C" int head_run(const headv2::Params* args, cudaStream_t stream) {
    using namespace headv2;
    if (!args || !valid(*args)) return cudaErrorInvalidValue;
    const Params& p = *args;
    if (!p.x || !p.w || !p.partial || (p.format != BF16 && !p.scale) ||
        ((uintptr_t(p.x)|uintptr_t(p.w)) & 15) || (uintptr_t(p.partial) & 7) ||
        (p.parts != head_parts(p.v,p.simt) &&
         (p.simt || p.parts != std::min(SM*10,(p.v+15)/16))) || p.window_bytes < 0 ||
        p.window_bytes > p.v*D*(p.format == BF16 ? 2 : 1)/(p.format == W4 ? 2 : 1))
        return cudaErrorInvalidValue;
    int rc;
    switch (p.format) {
        case W4: rc = dispatch<W4>(p,stream); break;
        case FP8: rc = dispatch<FP8>(p,stream); break;
        case BF16: rc = dispatch<BF16>(p,stream); break;
        default: return cudaErrorInvalidValue;
    }
    return gate(p,stream,rc);
}
extern "C" int head_merge(const headv2::Params* args, int ranks, const int* ids, const float* vals,
                          const float* drafts, cudaStream_t stream) {
    using namespace headv2;
    if (!args || !valid(*args) || ranks < 1 || ranks > 8 || !ids || !vals ||
        args->fuse_gate || bool(args->draft) != bool(drafts)) return cudaErrorInvalidValue;
    const Params& p = *args;
    auto fn = p.k == 1 ? merge<1> : p.k == 2 ? merge<2> : merge<4>;
    fn<<<p.m,32,0,stream>>>(p,ranks,ids,vals,drafts);
    return gate(p,stream,cudaGetLastError());
}
extern "C" int head_cache(int requested, int* info) {
    if (!info) return cudaErrorInvalidValue;
    int dev;
    cudaError_t e = cudaGetDevice(&dev);
    if (e) return e;
    cudaDeviceAttr attrs[] = {cudaDevAttrL2CacheSize, cudaDevAttrMaxPersistingL2CacheSize,
                             cudaDevAttrMaxAccessPolicyWindowSize, cudaDevAttrMultiProcessorCount};
    for (int i = 0; i < 4; ++i) {
        e = cudaDeviceGetAttribute(info+i,attrs[i],dev);
        if (e) return e;
    }
    info[4] = 0;
    if (info[1] == 0) return 0;
    if (requested >= 0) {
        e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,std::min(info[1],requested));
        if (e) return e;
    }
    size_t actual = 0;
    e = cudaDeviceGetLimit(&actual,cudaLimitPersistingL2CacheSize);
    info[4] = int(actual);
    return e;
}
extern "C" int head_window(cudaStream_t s,const void* w,int bytes,int budget) {
    if (bytes<0 || budget<0 || (bytes && !w)) return cudaErrorInvalidValue;
    cudaStreamAttrValue attr{};
    auto& a=attr.accessPolicyWindow;
    a.base_ptr=const_cast<void*>(w);
    a.num_bytes=bytes;
    a.hitRatio=bytes?fminf(1.f,float(budget)/bytes):0.f;
    a.hitProp=cudaAccessPropertyPersisting;
    a.missProp=cudaAccessPropertyNormal;
    return cudaStreamSetAttribute(s,cudaStreamAttributeAccessPolicyWindow,&attr);
}
extern "C" const char* head_error(int code) { return cudaGetErrorString(cudaError_t(code)); }
extern "C" int head_params_size() { return sizeof(headv2::Params); }
