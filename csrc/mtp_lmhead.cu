#include "p2p_h200.cuh"
#include "head_v2.cuh"
#include <algorithm>
namespace apex::rt {
namespace head = ::headv2;
extern "C" int e9_quant(const __nv_bfloat16*,void*,void*,int,int,int,int,int,int,int,cudaStream_t);
__global__ void shortlist(const U* in,const int* ids,U* out) {
    auto row=blockIdx.x;
    for(int i=threadIdx.x;i<H;i+=blockDim.x) out[row*H+i]=in[ids[row]*H+i];
}
static int configure_l2_persist(Rank& r,size_t bytes,int& out_win,int& out_persist) {
    out_win=0; out_persist=0;
    int cap=0,window=0;
    TRY(cudaDeviceGetAttribute(&cap,cudaDevAttrMaxPersistingL2CacheSize,r.device));
    TRY(cudaDeviceGetAttribute(&window,cudaDevAttrMaxAccessPolicyWindowSize,r.device));
    if(cap>0 && window>0) {
        size_t clamped=std::min(bytes,size_t(window));
        out_win=int(clamped);
        out_persist=std::min(int(clamped),cap);
        size_t cur=0;
        if(cudaDeviceGetLimit(&cur,cudaLimitPersistingL2CacheSize)==cudaSuccess && cur<size_t(out_persist)) {
            auto rc=cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,out_persist);
            if(rc==cudaErrorUnsupportedLimit || rc==cudaErrorNotSupported) {
                cudaGetLastError(); out_persist=0;
            } else TRY(rc);
        }
    }
    return 0;
}
__global__ void pack_head8(const U* src,uint8_t* dst,float* scale) {
    int row=blockIdx.x, i=threadIdx.x;
    __shared__ float sm[8];
    float peak=1.e-10f;
    for(int j=i;j<H;j+=256) peak=fmaxf(peak,fabsf(bf(src,row*H+j)));
    for(int j=16;j;j/=2) peak=fmaxf(peak,__shfl_xor_sync(ALL,peak,j));
    if(!(i&31)) sm[i>>5]=peak;
    __syncthreads();
    peak=(i&31)<8?sm[i&31]:0.f;
    for(int j=4;j;j/=2) peak=fmaxf(peak,__shfl_xor_sync(ALL,peak,j));
    peak=__shfl_sync(ALL,peak,0);
    if(!i) scale[row]=peak/448.f;
    for(int j=i;j<H;j+=256) dst[row*H+j]=FP(bf(src,row*H+j)*(448.f/peak)).__x;
}
int pack_target_head_w4(Rank& r,const U* src,int local_v) {
    auto st=r.st;
    if(r.target_fp8) {
        r.head_w4=take<uint8_t>(r,size_t(local_v)*H);
        r.head_s8=take<float>(r,local_v);
        pack_head8<<<local_v,256,0,st>>>(src,r.head_w4,r.head_s8);
        return cudaGetLastError();
    }
    size_t w_bytes=size_t(local_v)*(H/2), s_elems=size_t(local_v)*(H/64);
    r.head_w4=take<uint8_t>(r,w_bytes);
    r.head_s4=take<U>(r,s_elems);
    TRY(e9_quant(reinterpret_cast<const BF*>(src),r.head_w4,r.head_s4,
                 1,local_v,H, 0, 64, 0, 1,st));
    TRY(configure_l2_persist(r,w_bytes,r.head_window,r.head_persist));
    return cudaGetLastError();
}
int draft_pack(Rank& r,const U* src) {
    auto& d=r.d;
    int n=draft_vocab(r.c.mtp_head)/r.c.world;
    d.head_vocab=n;
    size_t bytes=size_t(n)*H/2;
    d.head=take<uint8_t>(r,bytes+size_t(n)*(H/64)*sizeof(U));
    d.scale=(U*)(d.head+bytes);
    U* buf=nullptr;
    const U* input=src+size_t(r.r)*n*H;
    if(d.map) {
        TRY(cudaMallocAsync(&buf,size_t(n)*H*sizeof(U),r.st));
        shortlist<<<n,256,0,r.st>>>(src,d.map+r.r*n,buf);
        input=buf;
    }
    int rc=e9_quant((const BF*)input,d.head,d.scale,1,n,H,0,64,0,1,r.st);
    if(buf) TRY(cudaFreeAsync(buf,r.st));
    TRY(rc);
    if(d.map) bytes=size_t(n)*(1632+4*r.c.world)+H*H/16*17;
    return configure_l2_persist(r,bytes,d.head_window,d.persist);
}
DEV float decode_ob4(unsigned v) { return float(int(v&15u)-8); }
DEV float dot8_ob4(unsigned v,uint4 x,float acc) {
    #pragma unroll
    for(int k=0;k<8;k++) acc=fmaf(decode_ob4(v>>(k*4)),bf(&x,k),acc);
    return acc;
}
__global__ void copy_valid_row(const U* x,const Run* run,U* dst) {
    int i=threadIdx.x;
    int t=max(0,run->valid-1);
    ((uint4*)dst)[i]=((const uint4*)x)[t*N+i];
}
__global__ void pack_local_stat(const int* ids,const float* vals,const float* draft,
                                   Stat* local,int rows) {
    int t=threadIdx.x;
    if(t>=rows) return;
    Stat s=empty_stat();
    s.a=vals[t]; s.i=ids[t];
    s.ma=s.a; s.sum=1.f;
    s.draft=draft?draft[t]:-INFINITY;
    local[t]=s;
}
template<bool W4,int M>
__global__ void project(const U* x,const void* w,const U* sw,const int* ids,
        const Frame* f,const Run* run,Stat* partial,int rows,int base,int size,bool pre) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32,t0=blockIdx.y*M;
    int lo=blockIdx.x*size/PART,hi=(blockIdx.x+1)*size/PART;
    __shared__ Stat part[M][8];
    Stat best[M];
    int probe[M];
    #pragma unroll
    for(int j=0;j<M;j++) {
        best[j]=empty_stat();
        probe[j]=W4||pre||t0+j>=rows?-1:f->probe[t0+j];
    }
    for(int c=lo+warp;c<hi;c+=8) {
        float a[M]{};
        #pragma unroll 2
        for(int k=lane*8;k<H;k+=256) {
            int off=c*H+k;
            uint4 v{}; unsigned packed=0; float sc=1;
            if constexpr(W4) {
                packed=((const unsigned*)w)[off/8]; sc=bf(sw,off/64);
            } else v=((const uint4*)w)[off/8];
            #pragma unroll
            for(int j=0;j<M;j++) if(t0+j<rows) {
                int t=pre?run->valid-1:t0+j;
                uint4 b=((const uint4*)x)[t*N+k/8];
                if constexpr(W4) a[j]=fmaf(dot8_ob4(packed,b,0),sc,a[j]);
                else {
                    #pragma unroll
                    for(int i=0;i<8;i++) a[j]=fmaf(bf(&v,i),bf(&b,i),a[j]);
                }
            }
        }
        int id=(W4 && ids)?ids[c]:base+c;
        #pragma unroll
        for(int j=0;j<M;j++) {
            float v=warp_sum(a[j]);
            if(lane==0) {
                insert(best[j],v,id);
                lse_add(best[j],v,1.f);
                if(id==probe[j]) best[j].draft=v;
            }
        }
    }
    if(!lane) for(int j=0;j<M;j++) part[j][warp]=best[j];
    __syncthreads();
    if(threadIdx.x<M && t0+threadIdx.x<rows) {
        Stat s=empty_stat();
        for(int i=0;i<8;i++) merge(s,part[threadIdx.x][i]);
        partial[(t0+threadIdx.x)*PART+blockIdx.x]=s;
    }
}
__global__ void finish(const Stat* partial,Stat* dst) {
    __shared__ Stat a[128];
    int t=blockIdx.x,i=threadIdx.x;
    Stat s=empty_stat();
    for(int j=i;j<PART;j+=128) merge(s,partial[t*PART+j]);
    a[i]=s;
    for(int j=64;j;j/=2) {
        __syncthreads();
        if(i<j) { auto v=a[i];merge(v,a[i+j]); a[i]=v; }
    }
    if(!i) dst[t]=a[0];
}
static bool use_f4(const Rank& r) {
    return r.target_fp8 || r.opt.target_head_w4 || (r.opt.use_e3_head && r.opt.relaxed_margin<=0.f);
}
static head::Params target_params(Rank& r,const U* x,int rows) {
    head::Params p{};
    p.x=(const BF*)x;
    p.w=(r.target_fp8 || r.opt.target_head_w4)?(const void*)r.head_w4:(const void*)r.head;
    p.scale=r.target_fp8?(const void*)r.head_s8:r.opt.target_head_w4?(const void*)r.head_s4:nullptr;
    p.partial=(head::Key*)r.head_partial;
    p.ids=r.head_ids; p.values=r.head_vals;
    p.m=rows; p.v=V/r.c.world; p.base=r.r*p.v; p.vocab=V; p.k=1;
    p.format=r.target_fp8?head::FP8:r.opt.target_head_w4?head::W4:head::BF16;
    p.parts=head_parts(p.v,0);
    p.window_bytes=r.opt.target_head_w4?r.head_window:0;
    p.budget_bytes=r.opt.target_head_w4?r.head_persist:0;
    return p;
}
int target_head(Rank& r,int rows,int pre) {
    int n=V/r.c.world;
    if(pre) rows=1;
    if(use_f4(r)) {
        if(pre) {
            copy_valid_row<<<1,384,0,r.st>>>(r.x,r.run,r.head_in);
            TRY(cudaGetLastError());
        }
        for(int off=0;off<rows;off+=16) {
            int chunk=std::min(16,rows-off);
            auto p=target_params(r,pre?r.head_in:r.x+off*H,chunk);
            p.proposed=pre?nullptr:r.f->probe+off;
            p.draft=pre?nullptr:r.head_draft+off;
            p.ids+=off;
            p.values+=off;
            TRY(head_run(&p,r.st));
        }
        pack_local_stat<<<1,32,0,r.st>>>(r.head_ids,r.head_vals,
                                            pre?nullptr:r.head_draft,r.f->local,rows);
        TRY(cudaGetLastError());
        return exchange_stats(r,rows);
    }
    project<false,4><<<dim3(PART,(rows+3)/4),256,0,r.st>>>(r.x,r.head,nullptr,nullptr,
        r.f,r.run,r.stats,rows,r.r*n,n,pre);
    finish<<<rows,128,0,r.st>>>(r.stats,r.f->local);
    TRY(cudaGetLastError());
    return exchange_stats(r,rows);
}
__global__ void store_picks(const Frame* f,DWork* d,int depth,const int* map) {
    int b=threadIdx.x;
    Stat s=f->global[b];
    if(map) s.i=map[s.i];
    d->pick[b][depth]=s;
}
int draft_head(Rank& r,int batch,int depth,bool tree) {
    auto& d=r.d;
    int n=d.head_vocab,base=r.r*n;
    bool fast=r.opt.use_e3_head && !tree;
    if(fast) {
        head::Params p{};
        p.x=(const BF*)r.dw->h;
        p.w=d.head; p.scale=d.scale;
        p.partial=reinterpret_cast<head::Key*>(r.head_partial);
        p.ids=r.head_ids; p.values=r.head_vals;
        p.m=batch; p.v=n; p.base=base; p.vocab=n*r.c.world; p.k=1;
        p.format=head::W4; p.parts=head_parts(n,0);
        p.window_bytes=d.head_window; p.budget_bytes=d.persist;
        TRY(head_run(&p,r.st));
        pack_local_stat<<<1,32,0,r.st>>>(r.head_ids,r.head_vals,nullptr,r.f->local,batch);
    } else {
        project<true,2><<<PART,256,0,r.st>>>(r.dw->h,d.head,d.scale,
            d.map?d.map+base:nullptr,r.f,r.run,r.stats,batch,base,n,false);
        finish<<<batch,128,0,r.st>>>(r.stats,r.f->local);
    }
    TRY(cudaGetLastError());
    TRY(exchange_stats(r,batch));
    store_picks<<<1,batch,0,r.st>>>(r.f,r.dw,depth,fast?d.map:nullptr);
    return cudaGetLastError();
}
}
