#include "p2p_h200.cuh"
#define NVLS_FUSED_AR_API_ONLY
#include "nvls_fused_ar.cu"
#undef NVLS_FUSED_AR_API_ONLY
namespace apex::rt {
__global__ void scatter(const __grid_constant__ Mesh m,int rank,int w,const uint4* x,const int* ord,bool fp32) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, t=i/N;
    uint4 v;
    if(!ord) v=fp32?pack_partial(x,i):x[i];
    else {
        float a[8]{};
        #pragma unroll
        for(int j=0;j<8;j++) {
            int src=ord[t*8+j];
            if(src>=0) {
                uint4 u=x[src*N+i%N];
                #pragma unroll
                for(int k=0;k<8;k++) a[k]+=bf(&u,k);
            }
        }
        #pragma unroll
        for(int k=0;k<8;k++) put(&v,k,a[k]);
    }
    int g=i/32;
    push4(m.at[g%w]->stripe[rank]+g/w*32+i%32,v);
}
__global__ void sync_mesh(const __grid_constant__ Mesh m,int rank,int w) {
    auto local=m.at[rank];
    int i=threadIdx.x;
    unsigned seq=0;
    if(!i) seq=++local->round;
    seq=__shfl_sync(ALL,seq,0);
    if(i<w && i!=rank) publish(&m.at[i]->reached[rank],seq);
    __syncwarp();
    if(i<w && i!=rank) await(&local->reached[i],seq);
}
__global__ void gather(const __grid_constant__ Mesh m,int rank,int w) {
    int j=blockIdx.x*32+threadIdx.x;
    int i=(blockIdx.x*w+rank)*32+threadIdx.x;
    float a[8]{};
    for(int p=0;p<w;p++) {
        auto u=load4(m.at[rank]->stripe[p]+j);
        #pragma unroll
        for(int k=0;k<8;k++) a[k]=__fadd_rn(a[k],bf(&u,k));
    }
    uint4 v;
    #pragma unroll
    for(int k=0;k<8;k++) put(&v,k,a[k]);
    for(int p=0;p<w;p++) push4(m.at[p]->sum+i,v);
}
static int bulk(P2P* p,int r,int rows,const void* x,const int* ord,bool fp32,cudaStream_t st) {
    int w=p->world;
    if(rows*N%(w*32)) return cudaErrorInvalidValue;
    scatter<<<rows*N/128,128,0,st>>>(p->mesh,r,w,(const uint4*)x,ord,fp32);
    sync_mesh<<<1,32,0,st>>>(p->mesh,r,w);
    gather<<<rows*N/(w*32),32,0,st>>>(p->mesh,r,w);
    sync_mesh<<<1,32,0,st>>>(p->mesh,r,w);
    return cudaGetLastError();
}
template<int W,bool Attn>
__global__ __launch_bounds__(384,1)
void boundary(const __grid_constant__ P2P p,int rank,const uint4* partial,const int* ord,const BF* base,
              const BF* w1,const BF* w2,BF* out,uint8_t* fp,float* scales,
              const BF* router,int* ids,float* weights) {
    int t=blockIdx.x,i=threadIdx.x,off=t*H+i*8;
    __shared__ int row[8];
    __shared__ float red[12],logit[256],ff[H];
    uint4 mine;
    if(gridDim.x>T) mine=load4(p.mesh.at[rank]->sum+t*N+i);
    else if(!Attn && p.float_partial) mine=pack_partial(partial,t*N+i);
    else if(!Attn && ord) {
        if(i<8) row[i]=ord[t*8+i];
        __syncthreads();
        float v[8]{};
        #pragma unroll
        for(int j=0;j<8;j++) if(row[j]>=0) {
            uint4 b=partial[row[j]*N+i];
            #pragma unroll
            for(int k=0;k<8;k++) v[k]+=bf(&b,k);
        }
        #pragma unroll
        for(int k=0;k<8;k++) put(&mine,k,v[k]);
    } else mine=partial[t*N+i];
    uint4 reduced=gridDim.x>T?mine:striped_push<W>(p.mesh,rank,t,mine);
    float x[8];
    #pragma unroll
    for(int k=0;k<8;k++) x[k]=bf(&reduced,k);
    float a=w1?inv_rms(x,red):1;
    #pragma unroll
    for(int k=0;k<8;k++) {
        float y=w1?rnd(x[k]*a*bf(w1,i*8+k)):x[k];
        x[k]=rnd(bf(base,off+k)+y);
        if(Attn) put(out,off+k,x[k]);
    }
    a=inv_rms(x,red);
    #pragma unroll
    for(int k=0;k<8;k++) {
        x[k]=rnd(x[k]*a*bf(w2,i*8+k));
        if(!Attn) put(out,off+k,x[k]);
        if(Attn && p.ffn) put(p.ffn,off+k,x[k]);
        if(Attn && router) ff[i*8+k]=x[k];
    }
    if(fp) quant(x,fp,scales,t);
    if(Attn && router) {
        __syncthreads();
        int lane=i&31;
        for(int e=i/32;e<E;e+=12) {
            float dot=0;
            #pragma unroll 4
            for(int j=lane;j<H;j+=32) dot=fmaf(bf(router,e*H+j),ff[j],dot);
            dot=warp_sum(dot);
            if(!lane) logit[e]=dot;
        }
        __syncthreads();
        if(i<32) route(logit,ids+8*t,weights+8*t,p.top_p,p.top_k);
    }
}
__global__ __launch_bounds__(128, 4)
void router_gemv_vec(const uint4* __restrict__ ffn, const uint4* __restrict__ router,
                     float* __restrict__ logits, int rows) {
    int e0 = blockIdx.x * 2;
    int offset = blockIdx.y*T;
    ffn += offset*N;
    logits += offset*E;
    rows=min(T,rows-offset);
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    float a0[T]{}, a1[T]{};
    #pragma unroll
    for (int i = tid; i < N; i += 128) {
        uint4 w0 = __ldg(router + size_t(e0) * N + i);
        uint4 w1 = __ldg(router + size_t(e0 + 1) * N + i);
        const BF* p0 = reinterpret_cast<const BF*>(&w0);
        const BF* p1 = reinterpret_cast<const BF*>(&w1);
        float fw0[8], fw1[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) { fw0[k] = float(p0[k]); fw1[k] = float(p1[k]); }
        for (int t = 0; t < rows; t++) {
            uint4 xv = __ldg(ffn + t * N + i);
            const BF* px = reinterpret_cast<const BF*>(&xv);
            float s0 = a0[t], s1 = a1[t];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float fx = float(px[k]);
                s0 = fmaf(fw0[k], fx, s0);
                s1 = fmaf(fw1[k], fx, s1);
            }
            a0[t] = s0; a1[t] = s1;
        }
    }
    __shared__ float sm0[T][4], sm1[T][4];
    for (int t = 0; t < rows; t++) {
        float v0 = warp_sum(a0[t]), v1 = warp_sum(a1[t]);
        if (!lane) { sm0[t][warp] = v0; sm1[t][warp] = v1; }
    }
    __syncthreads();
    for (int t = tid; t < rows; t += 128) {
        logits[t * E + e0]     = sm0[t][0] + sm0[t][1] + sm0[t][2] + sm0[t][3];
        logits[t * E + e0 + 1] = sm1[t][0] + sm1[t][1] + sm1[t][2] + sm1[t][3];
    }
}
__global__ __launch_bounds__(32, 8)
void router_topk_vec(float* __restrict__ logits, int* __restrict__ ids,
                     float* __restrict__ weights, float top_p, int top_k, const int* valid) {
    int t = blockIdx.x;
    if(valid && t>=*valid) {
        int j=threadIdx.x;
        if(j<8) { ids[8*t+j]=-1; weights[8*t+j]=0.f; }
        return;
    }
    route(logits + t * E, ids + 8 * t, weights + 8 * t, top_p, top_k);
}
template<int W>
__global__ void head_push(const __grid_constant__ Mesh m,int rank,Frame* f,int rows) {
    int i=threadIdx.x;
    Mail* local=m.at[rank];
    __shared__ unsigned seq;
    if(!i) seq=++local->head;
    __syncthreads();
    int slot=seq&1;
    if(i<rows) {
        Stat s=f->local[i];
        #pragma unroll
        for(int k=1;k<W;k++) m.at[(rank+k)&(W-1)]->result[slot][rank][i]=s;
    }
    __syncthreads();
    if(i<W && i!=rank) {
        publish(&m.at[i]->posted[slot][rank],seq);
        await(&local->posted[slot][i],seq);
    }
    __syncthreads();
    if(i<rows) {
        Stat s=empty_stat();
        #pragma unroll
        for(int k=0;k<W;k++) merge(s,k==rank?f->local[i]:local->result[slot][k][i]);
        f->global[i]=s;
    }
}
int exchange_stats(Rank& r,int rows) {
    auto fn=r.c.world==8?head_push<8>:head_push<4>;
    fn<<<1,32,0,r.st>>>(r.comm.mesh,r.r,r.f,rows);
    return cudaGetLastError();
}
int prewarm_p2p(Rank& r) {
    cudaFuncAttributes at{};
    TRY(prewarm_e10(r));
    TRY(cudaFuncGetAttributes(&at,sync_mesh));
    int blocks=0;
    TRY(cudaFuncGetAttributes(&at,router_gemv_vec));
    TRY(cudaFuncGetAttributes(&at,router_topk_vec));
    #define WARM(W) do { \
        TRY(cudaFuncGetAttributes(&at,boundary<W,true>)); \
        TRY(cudaFuncGetAttributes(&at,boundary<W,false>)); \
        TRY(cudaFuncGetAttributes(&at,head_push<W>)); \
        TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,boundary<W,true>,384,0)); \
        if(!blocks) return cudaErrorLaunchOutOfResources; \
        TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,boundary<W,false>,384,0)); \
        if(!blocks) return cudaErrorLaunchOutOfResources; \
    } while(0)
    if(r.c.world==8) WARM(8); else WARM(4);
    #undef WARM
    return 0;
}
bool valid(P2P* p,int rank,int rows,const void* a,const void* b,void* o,void* q,float* s) {
    return p && (p->world==4 || p->world==8) && unsigned(rank)<unsigned(p->world)
        && rows>0 && rows<=P && a && b && o && bool(q)==bool(s);
}
}
namespace apex {
using namespace rt;
extern "C" int e9_fwht(const BF*,BF*,int,int,int,cudaStream_t);
extern "C" int apex_p2p_post_attn_router(void* ctx,int rank,const void* o,const void* residual,
        const LayerWeights* w,void* mid,void* x8,float* sx,int32_t* ids,float* weights,
        int rows,bool first,cudaStream_t st) {
    auto p=(P2P*)ctx;
    if(!valid(p,rank,rows,o,residual,mid,x8,sx) || !w || !w->attn_out_norm || !w->ffn_norm ||
        bool(ids)!=bool(weights) || (!first && ids && !w->w_router)) return cudaErrorInvalidValue;
    const bool rotate=!first && ids && p->had128;
    if(rows<=T && p->use_nvls && p->nvls) {
        l1::Call c{};
        c.input=(const BF*)o; c.base=(const BF*)residual;
        c.first=w->attn_out_norm; c.next=w->ffn_norm;
        c.residual=(BF*)mid; c.out=(BF*)p->ffn;
        c.q=rotate?nullptr:(uint8_t*)x8; c.scales=rotate?nullptr:sx;
        c.rows=rows; c.sm=24; c.sg=1; c.scale=1.f; c.eps=1.e-6f;
        int rc=l1::nvls_run((l1::State*)p->nvls,l1::post_attn(rotate),rows,&c,st);
        if(rc) return rc<0?-rc:cudaErrorInvalidValue;
    } else {
        if(rows>T) TRY(bulk(p,rank,rows,o,nullptr,false,st));
        else if(!first && ids && !rotate)
            return launch_e10(*p,rank,o,residual,*w,mid,x8,sx,ids,weights,rows,st);
        auto fn=p->world==8?boundary<8,true>:boundary<4,true>;
        fn<<<rows,384,0,st>>>(*p,rank,(const uint4*)o,nullptr,(const BF*)residual,
            (const BF*)w->attn_out_norm,(const BF*)w->ffn_norm,(BF*)mid,(uint8_t*)x8,sx,
            nullptr,nullptr,nullptr);
        if(rotate) TRY(e9_fwht((BF*)p->ffn,(BF*)p->ffn,rows,H,128,st));
    }
    if(!first && ids) {
        router_gemv_vec<<<dim3(E/2,(rows+T-1)/T),128,0,st>>>((const uint4*)p->ffn,(const uint4*)w->w_router,
                                          p->router_logits,rows);
        if(rows>=2 && rows<=16 && p->batch_expert_cap) {
            TRY(cudaGetLastError());
            int g=p->group_size?p->group_size:rows;
            for(int t=0;t<rows;t+=g)
                TRY(capped_topk(p->router_logits+t*E,ids+8*t,weights+8*t,g,p->top_k,p->batch_expert_cap,p->protect_top1,st));
            return 0;
        }
        router_topk_vec<<<rows,32,0,st>>>(p->router_logits,ids,weights,p->top_p,p->top_k,p->prefill_valid);
    }
    return cudaGetLastError();
}
extern "C" int apex_p2p_post_mlp_next_norm(void* ctx,int rank,const void* partial,const int32_t* ordinal,
        const void* mid,const void* norm,void* out,void* fp,float* sx,int rows,cudaStream_t st) {
    auto p=(P2P*)ctx;
    if(!valid(p,rank,rows,partial,mid,out,fp,sx) || !norm) return cudaErrorInvalidValue;
    if(p->float_partial && (ordinal || (uintptr_t(partial)&15))) return cudaErrorInvalidValue;
    if(rows>T) TRY(bulk(p,rank,rows,partial,ordinal,p->float_partial,st));
    else if(p->nvls && p->use_nvls && p->scratch_res) {
        l1::Call c{};
        c.input=(const l1::B*)partial;
        c.base=(const l1::B*)mid;
        c.first=p->l0norm;
        c.next=norm;
        c.ordinal=ordinal;
        c.residual=(l1::B*)p->scratch_res;
        c.out=(l1::B*)out;
        c.q=(unsigned char*)fp;
        c.scales=sx;
        c.k=ordinal?8:0;
        c.rows=c.k?(T*8*8+64):rows;
        c.sm=24; c.sg=1;
        c.fp32_weights=p->float_partial?2:0; c.prescale=0;
        c.wire=p->float_partial?int(l1::Push):p->nvls_wire;
        c.scale=1.0f; c.eps=1.e-6f;
        if(p->scatter) return l1::nvls_recv_w2(*p->scatter,c,st);
        int rc=l1::nvls_run((l1::State*)p->nvls,l1::FFN,rows,&c,st);
        return rc?(rc<0?-rc:cudaErrorInvalidValue):cudaSuccess;
    }
    auto fn=p->world==8?boundary<8,false>:boundary<4,false>;
    fn<<<rows,384,0,st>>>(*p,rank,(const uint4*)partial,ordinal,(const BF*)mid,(const BF*)p->l0norm,
        (const BF*)norm,(BF*)out,(uint8_t*)fp,sx,nullptr,nullptr,nullptr);
    return cudaGetLastError();
}
}
