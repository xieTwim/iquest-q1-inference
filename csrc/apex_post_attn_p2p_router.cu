#include "p2p_h200.cuh"
#include "batch_cap.cuh"
namespace apex::rt {
namespace {
constexpr int CTAS=128;
static_assert(E==2*CTAS && N==384 && T==24);
struct Preload {
    uint4* sm;
    const uint4* src;
    DEV void operator()() const {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int k=j*N+threadIdx.x;
            unsigned dst=unsigned(__cvta_generic_to_shared(sm+k));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst),"l"(src+k) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
};
DEV unsigned arrive(unsigned* p) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(p) : "memory");
    return old;
}
DEV unsigned read_epoch(const unsigned* p) {
    unsigned x;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(x) : "l"(p) : "memory");
    return x;
}
DEV void signal_epoch(unsigned* p,unsigned x) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p),"r"(x) : "memory");
}
DEV float inv(float sq,float* bank) {
    int i=threadIdx.x,lane=i&31;
    sq=warp_sum(sq);
    if(!lane) bank[i>>5]=sq;
    __syncthreads();
    float total=warp_sum(lane<12?bank[lane]:0.f);
    return rsqrtf(__shfl_sync(ALL,total,0)*(1.f/H)+1.e-6f);
}
DEV void normalize(uint4 ar,uint4 residual,uint4 ao,uint4 fn,
                   uint4* mid,uint4* ffn,float* red,float (&x)[8]) {
    float sq=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        x[j]=bf(&ar,j);
        sq=fmaf(x[j],x[j],sq);
    }
    float scale=inv(sq,red);
    uint4 m,h;
    sq=0;
    #pragma unroll
    for(int j=0;j<8;j++) {
        float y=rnd(bf(&ao,j)*(x[j]*scale));
        x[j]=rnd(bf(&residual,j)+y);
        put(&m,j,x[j]);
        sq=fmaf(x[j],x[j],sq);
    }
    *mid=m;
    scale=inv(sq,red+12);
    #pragma unroll
    for(int j=0;j<8;j++) {
        x[j]=rnd(bf(&fn,j)*(x[j]*scale));
        put(&h,j,x[j]);
    }
    *ffn=h;
}
DEV void fp8_row(const float (&x)[8],uint8_t* fp,float* sx,int t) {
    int i=threadIdx.x;
    float a=1.e-10f;
    #pragma unroll
    for(int k=0;k<8;k++) a=fmaxf(a,fabsf(x[k]));
    #pragma unroll
    for(int d=8;d;d>>=1) a=fmaxf(a,__shfl_xor_sync(ALL,a,d,16));
    float s=__fdividef(448.f,a);
    union { uint2 v; unsigned short u[4]; } q;
    #pragma unroll
    for(int k=0;k<4;k++)
        q.u[k]=__nv_fp8x2_e4m3(make_float2(x[2*k]*s,x[2*k+1]*s)).__x;
    ((uint2*)fp)[t*N+i]=q.v;
    if(!(i&15)) sx[t*24+i/16]=a*(1.f/448);
}
template<int R>
DEV void gemv(const uint4* tile,const uint4* ffn,float* logits,int rows) {
    int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    int e=warp/6,start=warp%6;
    if(start>=rows) return;
    float dot[R]{};
    #pragma unroll 2
    for(int k=lane;k<N;k+=32) {
        uint4 w=tile[e*N+k];
        #pragma unroll
        for(int r=0;r<R;r++) {
            int t=start+6*r;
            if(t<rows) {
                uint4 h=load4(ffn+t*N+k);
                #pragma unroll
                for(int j=0;j<8;j++) dot[r]=__fmaf_rn(bf(&h,j),bf(&w,j),dot[r]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<R;r++) {
        int t=start+6*r;
        if(t<rows) {
            float v=warp_sum(dot[r]);
            if(!lane) logits[t*E+blockIdx.x*2+e]=v;
        }
    }
}
DEV float coherent(const float* p) {
    float x;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(x) : "l"(p) : "memory");
    return x;
}
DEV unsigned key(float v) {
    if(isnan(v)) return ~0u;
    unsigned u=v==0.f?0u:__float_as_uint(v);
    return u^((u>>31)?~0u:0x80000000u);
}
DEV float sum8(float v) {
    #pragma unroll
    for(int d=4;d;d>>=1) v+=__shfl_xor_sync(0xffu,v,d);
    return v;
}
DEV void select8(const float* z,int* ids,float* route,int limit,float p) {
    int lane=threadIdx.x&31,chosen=0;
    unsigned keys[8];
    bool bad=false;
    #pragma unroll
    for(int j=0;j<8;j++) {
        float v=coherent(z+lane+32*j);
        keys[j]=key(v);
        bad|=!isfinite(v);
    }
    unsigned empty=__any_sync(ALL,bad)?key(-INFINITY):0u;
    #pragma unroll 1
    for(int k=0;k<8;k++) {
        unsigned best=keys[0];
        int e=lane;
        #pragma unroll
        for(int j=1;j<8;j++) if(keys[j]>best) {
            best=keys[j]; e=lane+32*j;
        }
        unsigned mx=__reduce_max_sync(ALL,best);
        int winner=__reduce_min_sync(ALL,best==mx?e:E);
        if(k==lane) chosen=winner;
        #pragma unroll
        for(int j=0;j<8;j++) if(lane+32*j==winner) keys[j]=empty;
    }
    if(lane>=8) return;
    float v=coherent(z+chosen);
    float top=__shfl_sync(0xffu,v,0);
    float ex=lane<limit?expf(v-top):0.f;
    float prob=ex/sum8(ex);
    bool keep=lane<limit;
    if(p>0.f && p<1.f) {
        float prefix=prob;
        #pragma unroll
        for(int d=1;d<8;d<<=1) {
            float prev=__shfl_up_sync(0xffu,prefix,d);
            if(lane>=d) prefix+=prev;
        }
        float prior=__shfl_up_sync(0xffu,prefix,1);
        keep=keep && (!lane || prior<p);
        float mass=sum8(keep?prob:0.f);
        if(keep && mass>0) prob/=mass;
    }
    ids[lane]=keep?chosen:-1;
    route[lane]=keep?prob:0.f;
}
template<int W,int R>
__global__ __launch_bounds__(N,2)
void post(const __grid_constant__ P2P p,int rank,const uint4* o,const uint4* residual,
          const uint4* ao,const uint4* fn,const uint4* router,uint4* mid,
          uint8_t* fp,float* sx,int* ids,float* weights,int rows) {
    int b=blockIdx.x,i=threadIdx.x;
    Mail* m=p.mesh.at[rank];
    auto ffn=(uint4*)p.ffn;
    __shared__ uint4 tile[2*N];
    __shared__ float red[24];
    __shared__ unsigned seq;
    Preload load{tile,router+2*N*b};
    uint4 a{},f{};
    if(b<rows) { a=ao[i]; f=fn[i]; }
    else load();
    if(!i) seq=read_epoch(&m->e10_epoch)+1;
    __syncthreads();
    if(b<rows) {
        int idx=b*N+i;
        uint4 res=residual[idx];
        uint4 ar=striped_push<W>(p.mesh,rank,b,o[idx],load);
        float x[8];
        normalize(ar,res,a,f,mid+idx,ffn+idx,red,x);
        if(fp) fp8_row(x,fp,sx,b);
        __syncthreads();
        if(!i && arrive(&m->tokens)==unsigned(rows-1)) {
            m->tokens=0;
            signal_epoch(&m->ready_epoch,seq);
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if(!i) while(read_epoch(&m->ready_epoch)!=seq) __nanosleep(32);
    __syncthreads();
    gemv<R>(tile,ffn,m->logits,rows);
    __syncthreads();
    if(!__syncthreads_or(!i && arrive(&m->routers)==CTAS-1)) return;
    if(rows>=2 && rows<=16 && p.batch_expert_cap) {
        int g=p.group_size?p.group_size:rows;
        for(int t=0;t<rows;t+=g) {
            b2::route(m->logits+t*E,ids+8*t,weights+8*t,g,p.top_k,p.batch_expert_cap,p.protect_top1);
            __syncthreads();
        }
    } else for(int t=i>>5;t<rows;t+=12)
        select8(m->logits+t*E,ids+8*t,weights+8*t,p.top_k,p.top_p);
    __syncthreads();
    if(!i) {
        m->routers=0;
        signal_epoch(&m->e10_epoch,seq);
    }
}
using Kernel=decltype(&post<8,1>);
template<int W> Kernel pick(int rows) {
    return rows<=6?post<W,1>:rows<=12?post<W,2>:rows<=18?post<W,3>:post<W,4>;
}
Kernel kernel(int world,int rows) { return world==8?pick<8>(rows):pick<4>(rows); }
}
int prewarm_e10(Rank& r) {
    int coop,sms;
    TRY(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,r.device));
    TRY(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,r.device));
    if(!coop) return cudaErrorNotSupported;
    for(int t=6;t<=T;t+=6) {
        int active;
        TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel(r.c.world,t),N,0));
        if(active*sms<CTAS) return cudaErrorCooperativeLaunchTooLarge;
    }
    return 0;
}
int launch_e10(P2P p,int rank,const void* o,const void* residual,const LayerWeights& w,
               void* mid,void* fp,float* sx,int* ids,float* weights,int rows,cudaStream_t st) {
    if(!p.ffn || !p.mesh.at[rank] || p.top_k<1 || p.top_k>8) return cudaErrorInvalidValue;
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeCooperative;
    attr.val.cooperative=1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(CTAS); cfg.blockDim=dim3(N); cfg.stream=st;
    cfg.attrs=&attr; cfg.numAttrs=1;
    return cudaLaunchKernelEx(&cfg,kernel(p.world,rows),p,rank,(const uint4*)o,
        (const uint4*)residual,(const uint4*)w.attn_out_norm,(const uint4*)w.ffn_norm,
        (const uint4*)w.w_router,(uint4*)mid,(uint8_t*)fp,sx,ids,weights,rows);
}
}
