#include "p2p_h200.cuh"
#include "schedule.h"
#include "iq1_gqa_bf16_h200_q16.cuh"
#include "shortctx_bf16_attn.cuh"
#include "tp_moe_e1.cuh"
#include "tp_moe_w2_v2.cuh"
#include <algorithm>
#include <cstdint>
namespace apex::rt {
extern "C" int apex_qkv_rope_kv_prepare();
__global__ void init_tables(float* full,float* swa,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*16) return;
    int p=i/16,d=i%16;
    for(int s=0;s<2;s++) {
        float t=p*powf(s?10000.f:1000000.f,-d/16.f);
        float* dest=(s?swa:full)+p*32+d;
        if(!(fabsf(t)>=105615.f)) sincosf(t,dest+16,dest);
    }
}
__global__ void prepare_rows(Frame* f,const Run* run,const int* prompt,int q,int cap,int ring,
                            const U* embed,const U* norm,U* raw,U* normalized,
                            uint8_t* x8,float* sx,int pre_slot) {
    int t=blockIdx.x,b=t/q,j=t%q,i=threadIdx.x;
    bool pre=pre_slot>=0;
    int row=pre_slot<=-2?-2-pre_slot:b;
    const Tree& tr=f->tree[row];
    int base=pre?run->start:(run->row[row].done?0:run->row[row].base);
    int token=pre?(j<run->valid?prompt[base+j]:0):tr.id[j];
    if(!i) {
        if(pre) f->pos[t]=base+j;
        else {
            f->mask[t]=tr.mask[j];
            int depth=__popcll(tr.mask[j])-1;
            f->pos[t]=base+depth;
        }
        int slot=pre?pre_slot:row;
        f->full[t]=slot*cap+base+j;
        f->swa[t]=slot*ring+(base+j)%ring;
        if(!j) f->len[b]=base+q;
        int candidate=-1;
        if(!pre) for(int k=j+1;k<q;k++) if(tr.parent[k]==j) {candidate=tr.id[k];break;}
        if(!pre) f->probe[t]=candidate;
    }
    __shared__ float sm[12];
    float x[8];
    uint4 emb=((const uint4*)embed)[token*N+i];
    ((uint4*)raw)[t*N+i]=emb;
    for(int k=0;k<8;k++) x[k]=bf(&emb,k);
    float inv=inv_rms(x,sm);
    for(int k=0;k<8;k++) {
        int a=i*8+k;
        x[k]=rnd(x[k]*inv*bf(norm,a));
        put(normalized,t*H+a,x[k]);
    }
    quant(x,x8,sx,t);
}
#include "relax.cuh"
__global__ void seed(Frame* f,Run* run,int slot,const uint8_t* ctx) {
    if(run->start+run->valid!=run->row[slot].base) return;
    Row& row=run->row[slot];
    row.current=f->global[0].i;
    if(ctx) row.closed=phase_after(row.closed,row.current,ctx);
    else row.closed|=row.current==25;
    row.emitted=1;
    row.done=row.current==0 || row.limit<=1;
}
DEV void deliver(Run* run,int b,int index,int id) {
    run->ring[b*run->stride+index]=id;
}
__global__ void verify(Frame* f,Run* run,int q,int rank,const uint8_t* strict,float delta,float think_delta,float margin,bool post,int first=0) {
    int b=blockIdx.x+first;
    Row& row=run->row[b];
    row.n=0;
    if(row.done) return;
    auto& tr=f->tree[b];
    int parent=0;
    for(int k=0;k<q;k++) {
        int t=blockIdx.x*q+parent;
        Stat z=f->global[t];
        int next=-1,probe=-1;
        for(int j=parent+1;j<q;j++) if(tr.parent[j]==parent) {
            if(probe<0) probe=j;
            if(tr.id[j]==z.i) { next=j;break; }
        }
        if(next<0 && probe>=0 && accept_relaxed(strict,row.closed,post,delta,think_delta,
                z.i,tr.id[probe],z.a-z.draft,z.a-z.b,margin)) next=probe;
        int id=next>=0?tr.id[next]:z.i;
        row.path[k]=parent;row.emit[k]=row.current=id;
        if(!rank) deliver(run,b,row.emitted,id);
        row.emitted++;row.n++;
        row.closed=post?phase_after(row.closed,id,strict):(id==24?0:(row.closed || id==25));
        row.done=!id || row.emitted>=row.limit;
        if(row.done || next<0) break;
        parent=next;
    }
    row.base+=row.n;
}
__global__ void compact(const KV* table,const Run* run) {
    auto& row=run->row[blockIdx.y];
    if(!row.n) return;
    KV kv=table[blockIdx.x];
    int i=threadIdx.x, width=kv.bytes/16;
    if(i>=width) return;
    int base=row.base-row.n;
    auto k=(uint4*)kv.k,v=(uint4*)kv.v;
    for(int j=0;j<row.n;j++) {
        int src=row.path[j];
        if(src==j) continue;
        int a=(blockIdx.y*kv.cap+(base+src)%kv.cap)*width+i;
        int b=(blockIdx.y*kv.cap+(base+j)%kv.cap)*width+i;
        k[b]=k[a];v[b]=v[a];
    }
}
__global__ void save_teacher(DWork* d,const Run* run,const U* x,int slot,int q) {
    slot+=blockIdx.y;
    auto& row=run->row[slot];
    int j=blockIdx.x;
    if(j>=row.n || row.done) return;
    auto a=(const uint4*)x+(slot*q+row.path[j])*N;
    for(int k=threadIdx.x;k<N;k+=blockDim.x) ((uint4*)d->teacher[slot])[j*N+k]=a[k];
}
__global__ void decide(const __grid_constant__ Mesh mesh,int world,int rank,int batch,Run* run,
                        cudaGraphConditionalHandle cond,bool init,int short_q) {
    int i=threadIdx.x;
    Mail* p=mesh.at[rank];
    unsigned seq=0,alive=0;
    if(!i) {
        seq=++p->epoch;
        if(!rank) {
            for(int b=0;b<batch;b++) {
                Row& row=run->row[b];
                if(!(run->live>>b&1)) continue;
                run->ctrl->positions[b]=row.base;
                if(init && !row.published) deliver(run,b,0,row.current);
                __threadfence_system();
                if((init && !row.published) || !acquire(run->stop+b)) publish((unsigned*)(run->counts+b),row.emitted);
            }
            for(int b=0;b<batch;b++) if((run->live>>b&1) && !run->row[b].done && !acquire(run->stop+b))
                alive|=1u<<b;
            if(run->yield && (acquire(run->yield) || (alive & run->live)!=unsigned(run->live))) alive|=256u;
            if(short_q) for(int b=0;b<batch;b++)
                if((alive>>b&1) && !fits_short(run->row[b].base,short_q)) alive|=256u;
        }
    }
    seq=__shfl_sync(ALL,seq,0); alive=__shfl_sync(ALL,alive,0);
    int slot=seq&1;
    if(!rank && i<world) {
        mesh.at[i]->active[slot]=alive;
        publish(mesh.at[i]->decision+slot,seq);
    }
    if(!i) { await(p->decision+slot,seq);alive=p->active[slot]; }
    alive=__shfl_sync(ALL,alive,0);
    if(i<world) {
        publish(mesh.at[i]->ack+rank,seq);
        await(p->ack+i,seq);
    }
    __syncwarp();
    if(!i) {
        for(int b=0;b<batch;b++) {
            Row& row=run->row[b];
            if(!(run->live>>b&1)) row=Row{};
            row.done=!(alive>>b&1);
            row.published=1;
        }
        run->iteration=init?0:run->iteration+1;
        bool again=alive!=0 && !(alive&256) && run->iteration<run->max_steps;
        if(!rank && !again) run->ctrl->positions[2]=run->iteration;
        cudaGraphSetConditional(cond,again);
    }
}
extern "C" int f15_forward(int,int,int,float,const int*,const float*,const BF*,
    const uint4*,const unsigned*,const uint4*,const unsigned*,void*,BF*,float*,cudaStream_t);
int moe_step_e1(Rank& r,int l,int rows) {
    static_assert(T==24 && H==3072 && E==256);
    static_assert(P*H + P*8*384 + 2*(P*8*10 + 1) <= P*12288);
    static_assert(2*P*H <= (P*8+7*E+64)*H);
    const auto& w=r.w[l];
    int il=1536/r.c.world;
    auto* rotated=reinterpret_cast<BF*>(r.activation);
    auto* mid=rotated+rows*H;
    auto* jobs=reinterpret_cast<int32_t*>(mid+rows*8*il);
    auto* n_jobs=jobs+rows*8*10;
    auto* partial=reinterpret_cast<float*>(r.partial);
    const bool low=r.two_bit(l);
    const bool g64=!low && use_g64(r.fused_g64_moe,w.moe_is_e1,r.w2_had64,rows,r.bd.valid && r.bd.down);
    const bool split=!low && use_splitk(r.moe_splitk,w.moe_is_e1,r.w2_had64,g64,rows,il);
    const bool fused=r.w22_ready && rows<=T;
    const bool wide=fused && use_c176(r.c.world,rows,r.comm.batch_expert_cap,r.w2_had64,g64,split);
    if(wide && r.scatter_plan.peer[0] && !r.two_bit(l,true))
        r.comm.scatter=&r.scatter_plan;
    if(fused) {
        TRY(w22_post(r,l,rows,jobs,n_jobs,g64?partial:nullptr,split));
    } else {
        TRY(apex_p2p_post_attn_router(&r.comm,r.r,r.o,r.x,&w,r.mid,r.x8,r.sx,
            r.f->ids,r.f->probs,rows,false,r.st));
    }
    if(low) {
        int limit=rows*r.comm.top_k;
        if(rows>T) {
            TRY(f40_prefill_jobs(r.f->ids,jobs,n_jobs,rows,r.st));
            limit=std::min(limit,(limit+3*E)/4);
        } else if(!fused) TRY(e1_build_jobs(r.f->ids,jobs,n_jobs,rows,r.st));
        return f40_forward({(const unsigned*)w.w13_packed,(const unsigned*)w.s13,
            (const unsigned*)w.w2_packed,(const unsigned*)w.s2,(const BF*)r.comm.ffn,
            jobs,n_jobs,r.f->probs,mid,partial,il,rows,limit,r.c.ffn_out_scale},
            wide,r.two_bit(l,true),r.st,r.comm.scatter);
    }
    if(rows>T) {
        if(rows%32 || rows>P) return cudaErrorInvalidValue;
        return f15_forward(rows,il,r.w2_had64?8:0,r.c.ffn_out_scale,r.f->ids,r.f->probs,
            (const BF*)r.comm.ffn,(const uint4*)w.w13_packed,(const unsigned*)w.s13,
            (const uint4*)w.w2_packed,(const unsigned*)w.s2,rotated,mid,partial,r.st);
    }
    if(g64) {
        if(!fused) TRY(e1_plan_g64(r.f->ids,jobs,n_jobs,rows,partial,r.st));
        return e1_forward_g64(il,rows,r.c.ffn_out_scale,
            static_cast<const uint32_t*>(w.w13_packed),reinterpret_cast<const BF*>(w.s13),
            static_cast<const uint32_t*>(w.w2_packed),reinterpret_cast<const BF*>(w.s2),
            reinterpret_cast<const BF*>(r.comm.ffn),r.f->probs,
            jobs,n_jobs,partial,r.comm.top_k,r.st);
    }
    if(split) {
        return e1_forward_splitk(il,rows,r.c.ffn_out_scale,
            static_cast<const uint32_t*>(w.w13_packed),reinterpret_cast<const BF*>(w.s13),
            static_cast<const uint32_t*>(w.w2_packed),reinterpret_cast<const BF*>(w.s2),
            reinterpret_cast<const BF*>(r.comm.ffn),r.f->probs,
            jobs,n_jobs,mid,partial,r.comm.top_k,r.st,r.split_work,fused?nullptr:r.f->ids);
    }
    if(!fused) TRY(e1_build_jobs(r.f->ids,jobs,n_jobs,rows,r.st));
    return e1_forward_planned(il,rows,int(r.w2_had64),r.c.ffn_out_scale,
        static_cast<const uint32_t*>(w.w13_packed),reinterpret_cast<const BF*>(w.s13),
        static_cast<const uint32_t*>(w.w2_packed),reinterpret_cast<const BF*>(w.s2),
        reinterpret_cast<const BF*>(r.comm.ffn),r.f->probs,
        jobs,n_jobs,mid,partial,r.comm.top_k,r.st,
        wide,r.comm.scatter);
}
DEV float dot_bf(const U* a,const U* x,int k) {
    float v=0;
    for(int j=threadIdx.x%32;j<k;j+=32) v=fmaf(bf(a,j),bf(x,j),v);
    return warp_sum(v);
}
__global__ void dense_up(const U* w,const U* x,U* out,int width) {
    int row=blockIdx.x*8+threadIdx.x/32,t=blockIdx.y;
    float g=rnd(dot_bf(w+row*H,x+t*H,H));
    float u=rnd(dot_bf(w+(row+width)*H,x+t*H,H));
    if(!(threadIdx.x&31)) put(out,t*width+row,rnd(g/(1+__expf(-g)))*u);
}
__global__ void dense_down(const U* w,const U* x,U* out,int width) {
    int row=blockIdx.x*8+threadIdx.x/32,t=blockIdx.y;
    float v=dot_bf(w+row*width,x+t*width,width);
    if(!(threadIdx.x&31)) put(out,t*H+row,v);
}
template<bool Gate>
__global__ void batch_linear(const U* x,const U* w,U* y,int n,int k,const int* live) {
    int lane=threadIdx.x&31, row=blockIdx.y*16;
    if(live && row>=*live) return;
    int col=blockIdx.x*128+threadIdx.x/32*32;
    constexpr int panels=Gate?8:4;
    float a[panels][4]={};
    for(int j=0;j<k;j+=16) {
        int off=j+2*(lane&3);
        const U* v=x+(row+lane/4)*k+off;
        auto ld=[](const U* p){return *(const unsigned*)p;};
        unsigned x0=ld(v),x1=ld(v+8*k),x2=ld(v+8),x3=ld(v+8*k+8);
        #pragma unroll
        for(int l=0;l<panels;l++) {
            auto b=w+(col+l%4*8+l/4*n+lane/4)*k+off;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(a[l][0]),"+f"(a[l][1]),"+f"(a[l][2]),"+f"(a[l][3])
                : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(ld(b)),"r"(ld(b+8)));
        }
    }
    #pragma unroll
    for(int l=0;l<4;l++) {
        #pragma unroll
        for(int z=0;z<4;z++) {
            float g=rnd(a[l][z]);
            if constexpr(Gate) g=rnd(g/(1+__expf(-g)))*rnd(a[l+4][z]);
            put(y,(row+lane/4+z/2*8)*n+col+8*l+2*(lane&3)+z%2,g);
        }
    }
}
int linear(Rank& r,const U* x,const void* w,U* y,int m,int n,int k,bool gate,const int* live) {
    auto fn=gate?batch_linear<true>:batch_linear<false>;
    fn<<<dim3(n/128,m/16),128,0,r.st>>>(x,(const U*)w,y,n,k,live);
    return cudaGetLastError();
}
template<bool GU>
__global__ void l0_eight(const U* x,const U* w,U* y) {
    constexpr int K=3072, M=GU?2:1;
    int t=threadIdx.x,l=t%32,warp=t/32,n=blockIdx.x*16+l/4;
    float a[M][4]={};
    #pragma unroll 2
    for(int j=warp*16+(l&3)*2;j<K;j+=128) {
        auto b=(const unsigned*)(x+(l/4)*K+j);
        unsigned b0=b[0],b1=b[4];
        #pragma unroll
        for(int p=0;p<M;++p) {
            auto u=(const unsigned*)(w+(p*K+n)*K+j);
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+f"(a[p][0]),"+f"(a[p][1]),"+f"(a[p][2]),"+f"(a[p][3])
                :"r"(u[0]),"r"(u[4*K]),"r"(u[4]),"r"(u[4*K+4]),"r"(b0),"r"(b1));
        }
    }
    __shared__ float sm[M][8][128];
    #pragma unroll
    for(int p=0;p<M;++p)
        #pragma unroll
        for(int j=0;j<4;++j) sm[p][warp][32*j+l]=a[p][j];
    __syncthreads();
    if(t>=128) return;
    float z[M]={};
    #pragma unroll
    for(int p=0;p<M;++p)
        #pragma unroll
        for(int j=0;j<8;++j) z[p]+=sm[p][j][t];
    float v=z[0];
    if constexpr(GU) {
        float g=rnd(v);
        v=rnd(g/(1+__expf(-g)))*rnd(z[1]);
    }
    int j=t/32,token=2*(l&3)+(j&1);
    put(y,token*K+n+8*(j/2),v);
}
constexpr int max_partial=T*12*264*132;
extern "C" int apex_accum_gram_bd128_bf16(const void*,float*,int,cudaStream_t);
extern "C" int apex_accum_gram_bd64_bf16(const void*,const int*,float*,int,int,int,cudaStream_t);
__global__ void calibration_o_fp8(const U* x,uint8_t* out,float* scales) {
    int row=blockIdx.x,lane=threadIdx.x,off=row*128+lane*4;
    float v[4],peak=1.e-10f;
    #pragma unroll
    for(int j=0;j<4;j++) {
        v[j]=bf(x,off+j);
        peak=fmaxf(peak,fabsf(v[j]));
    }
    for(int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(ALL,peak,d));
    float mul=__fdividef(448.f,peak);
    #pragma unroll
    for(int j=0;j<4;j++) out[off+j]=FP(v[j]*mul).__x;
    if(!lane) scales[row]=peak*(1.f/448.f);
}
int build_layers(Rank& r,int b,int q,int pre_slot,bool fast) {
    auto st=r.st; int world=r.c.world, rows=b*q;
    r.comm.prefill_valid=pre_slot>=0 && rows>T ? &r.run->valid : nullptr;
    auto f=r.f;
    prepare_rows<<<rows,384,0,st>>>(f,r.run,r.prompt,q,r.kv[0].cap,r.kv[2].cap,r.embed,
            (const U*)r.w[0].attn_norm,r.raw,r.x,r.x8,r.sx,pre_slot);
    for(int l=0;l<L;) {
        auto& w=r.w[l]; auto& kv=r.kv[l];
        int next=next_active(l,r.opt.skip_layer_mask);
        auto norm=next<L?r.w[next].attn_norm:r.norm;
        const bool use_qo=pre_slot<0 && rows<=16 && r.dense.enabled(l);
        const bool collect=r.bd.valid && r.bd.qo && r.dense.enabled(l);
        auto& a=r.qo[l];
        if(collect) TRY(apex_dense_gram(r.x,r.bd.dense_block(l,world,false),r.bd.valid,H,st));
        if(use_qo) {
            W4QkvEpi epi{w.q_norm,w.k_norm,r.rope[w.is_swa],f->pos,w.is_swa?f->swa:f->full,
                         kv.k,kv.v,r.c.rms_eps};
            TRY(w4_qkv_gemm(world,rows,r.dense.hyb,r.x,a.q,a.sq,a.kv,a.skv,r.q,&epi,0,st));
        } else {
            TRY(apex_qkv_rope_kv(world,r.x8,r.sx,&w,r.rope[w.is_swa],f->pos,w.is_swa?f->swa:f->full,
                r.q,kv.k,kv.v,nullptr,nullptr,rows,st));
        }
        int cap=r.kv[0].cap, window=w.is_swa?4096:0;
        int h=8/world, force=q>T?132/(h*((q+15)/16)):0;
        size_t off=(pre_slot==1 || pre_slot==-3)?size_t(kv.bytes)*kv.cap:0;
        auto k=(const U*)kv.k+off/2, v=(const U*)kv.v+off/2;
        constexpr float scale=0.08838834764831844f;
        if(fast) {
            TRY(iq1_sc_run(b,q,h,2048,0,kv.cap,0,scale,r.q,k,v,w.sink_k,
                nullptr,f->len,f->mask,r.activation,nullptr,nullptr,
                use_qo?nullptr:r.a8,use_qo?nullptr:r.as,r.staging_sc,st));
        } else {
            size_t need=iq1_bq_size(b,q,h,cap,window,force);
            if(!need || need>max_partial) return cudaErrorInvalidValue;
            const auto* mask=pre_slot<0?(const uint32_t*)f->mask:nullptr;
            bool bf_out=use_qo || collect;
            void* out=bf_out?(void*)r.activation:(void*)r.a8;
            TRY(iq1_bq_run(b,q,h,cap,window,force,kv.cap,0,2,bf_out?0:2,8|(window?4:0),
                scale,r.q,k,v,w.sink_k,nullptr,f->len,mask,f->pos,nullptr,
                out,bf_out?nullptr:r.as,(float*)r.scratch,nullptr,st));
        }
        if(collect) {
            TRY(apex_dense_gram(r.activation,r.bd.dense_block(l,world,true),r.bd.valid,6144/world,st));
            calibration_o_fp8<<<rows*6*h,32,0,st>>>(r.activation,r.a8,r.as);
            TRY(cudaGetLastError());
        }
        if(use_qo) {
            bool pdl=r.w22_ready && l && w.moe_is_e1 && !r.skip_moe[l];
            TRY(w4_o_gemm(world,rows,r.activation,a.o,a.so,r.o,pdl,st));
        } else {
            TRY(apex_lowt_o(world,r.a8,r.as,w.w_o,w.s_o,r.o,rows,st));
        }
        if(l && r.skip_moe[l]) {
            P2P p=r.comm;
            p.ffn=r.x;
            LayerWeights skip=w;
            skip.ffn_norm=norm;
            TRY(apex_p2p_post_attn_router(&p,r.r,r.o,r.x,&skip,r.mid,r.x8,r.sx,
                                          nullptr,nullptr,rows,true,st));
            l=next;
            continue;
        }
        r.comm.scatter=nullptr;
        r.comm.had128=l && w.moe_is_e1 && r.opt.e1_hadamard;
        if(!l || !w.moe_is_e1)
            TRY(apex_p2p_post_attn_router(&r.comm,r.r,r.o,l?r.x:r.raw,&w,r.mid,r.x8,r.sx,
                f->ids,f->probs,rows,l==0,st));
        if(l) {
            TRY(w.moe_is_e1?moe_step_e1(r,l,rows):moe_step(r,l,rows));
            if(r.bd.valid && r.dense.moe_bd && !w.moe_is_fp8){
                auto g=r.bd.block(l,world);
                int n=r.bd.valid;
                TRY(apex_accum_gram_bd128_bf16(r.comm.ffn,g,n,st));
                if(r.bd.down && !r.two_bit(l,true)){
                    U* mid=r.activation+rows*H;
                    if(!w.moe_is_e1) TRY(bd_mid(r.ctx[l],mid,8*n,st));
                    TRY(apex_accum_gram_bd64_bf16(mid,f->ids,g+BD_IN,8*n,1536/world,1,st));
                }
            }
        } else {
            int width=12288/world;
            if(rows>T) {
                TRY(linear(r,r.comm.ffn,w.w13_packed,r.activation,rows,width,H,true,nullptr));
                TRY(linear(r,r.activation,w.w2_packed,r.partial,rows,H,width,false,nullptr));
            } else if(pre_slot<0 && world==4 && rows==8) {
                static_assert(H==3072 && 12288/4==H);
                l0_eight<true><<<H/16,256,0,st>>>(r.comm.ffn,(const U*)w.w13_packed,r.activation);
                TRY(cudaGetLastError());
                l0_eight<false><<<H/16,256,0,st>>>(r.activation,(const U*)w.w2_packed,r.partial);
                TRY(cudaGetLastError());
            } else {
                dense_up<<<dim3(width/8,rows),256,0,st>>>((const U*)w.w13_packed,r.comm.ffn,r.activation,width);
                dense_down<<<dim3(H/8,rows),256,0,st>>>((const U*)w.w2_packed,r.activation,r.partial,width);
            }
        }
        r.comm.float_partial=l && w.moe_is_e1;
        r.comm.l0norm=w.ffn_out_norm;
        TRY(apex_p2p_post_mlp_next_norm(&r.comm,r.r,r.partial,l && !r.comm.float_partial?f->ord:nullptr,
                r.mid,norm,r.x,r.x8,r.sx,rows,st));
        l=next;
    }
    return target_head(r,rows,pre_slot>=0);
}
int init_rank(Rank& r) {
    auto& p=r.comm.mesh.at[r.r];
    p=take<Mail>(r,1);
    TRY(cudaMemsetAsync(p,0,sizeof(Mail),r.st));
    TRY(cudaMemsetAsync(r.f,0,sizeof(Frame),r.st));
    r.scratch=take<float>(r,max_partial);
    size_t sc=iq1_sc_bytes(2,16,2,2048,0);
    r.staging_sc=allocate(r,sc);
    TRY(cudaMemsetAsync(r.staging_sc,0,256,r.st));
    int n=r.c.max_ctx+P;
    init_tables<<<(n*16+255)/256,256,0,r.st>>>(r.rope[0],r.rope[1],n);
    cudaFuncAttributes at{};
    TRY(cudaFuncGetAttributes(&at,decide));
    TRY(apex_qkv_rope_kv_prepare());
    TRY(iq1_bq_prepare());
    TRY(iq1_sc_prepare());
    TRY(init_c5(r));
    return moe_init(r);
}
static int record(Rank& r,int batch,cudaGraphConditionalHandle cond,int width,bool fast) {
    r.routing_decode=batch>0;
    auto pool=decode_pool(batch,r.c.max_q,r.batch_expert_cap,r.per_req_expert_cap);
    r.comm.batch_expert_cap=pool.cap;
    r.comm.group_size=pool.group;
    r.comm.protect_top1=r.protect_top1 || pool.cap>0;
    if(batch<=0) {
        int slot=-batch;
        TRY(build_layers(r,1,width,slot,false));
        seed<<<1,1,0,r.st>>>(r.f,r.run,slot,r.strict);
        if(r.c.max_q>1) TRY(draft_prefill(r,slot,width));
    } else {
        int q=r.c.max_q;
        TRY(draft_steps(r,batch,q));
        bool split=batch*q>T;
        for(int first=0;first<(split?batch:1);first++) {
            int rows=split?1:batch;
            TRY(build_layers(r,rows,q,split?-2-first:-1,fast));
            verify<<<rows,1,0,r.st>>>(r.f,r.run,q,r.r,r.strict,r.opt.relaxed_delta,
                                       r.think_relaxed_delta,r.opt.relaxed_margin,r.relax_post,first);
            if(q>1) save_teacher<<<dim3(q,rows),128,0,r.st>>>(r.dw,r.run,r.x,first,split?0:q);
        }
        compact<<<dim3(L,batch),32,0,r.st>>>(r.table,r.run);
        decide<<<1,32,0,r.st>>>(r.comm.mesh,r.c.world,r.r,batch,r.run,cond,false,fast?q:0);
    }
    return cudaGetLastError();
}
struct Graph {
    cudaGraph_t root{};
    ~Graph(){ if(root) cudaGraphDestroy(root); }
};
int capture(Rank& r,int batch,int width,bool fast) {
    if(!batch && width==T) { TRY(moe_prepare(r)); TRY(pack_c5(r)); }
    Graph g;
    TRY(cudaGraphCreate(&g.root,0));
    cudaGraph_t body=g.root;
    cudaGraphConditionalHandle cond{};
    if(batch>0) {
        TRY(cudaGraphConditionalHandleCreate(&cond,g.root,0,cudaGraphCondAssignDefault));
        cudaGraphNode_t first{},loop{};
        cudaKernelNodeParams k{};
        k.func=(void*)decide; k.gridDim=dim3(1);k.blockDim=dim3(32);
        bool init=true; int short_q=fast?r.c.max_q:0;
        void* args[]={&r.comm.mesh,&r.c.world,&r.r,&batch,&r.run,&cond,&init,&short_q};
        k.kernelParams=args;
        TRY(cudaGraphAddKernelNode(&first,g.root,nullptr,0,&k));
        cudaGraphNodeParams np{};
        np.type=cudaGraphNodeTypeConditional;
        np.conditional.handle=cond;
        np.conditional.type=cudaGraphCondTypeWhile;
        np.conditional.size=1;
#if CUDART_VERSION >= 13000
        TRY(cudaGraphAddNode(&loop,g.root,&first,nullptr,1,&np));
#else
        TRY(cudaGraphAddNode(&loop,g.root,&first,1,&np));
#endif
        body=np.conditional.phGraph_out[0];
    }
    TRY(cudaStreamBeginCaptureToGraph(r.st,body,nullptr,nullptr,0,cudaStreamCaptureModeRelaxed));
    cudaGraph_t captured{};
    int rc=record(r,batch,cond,width,fast);
    auto done=cudaStreamEndCapture(r.st,&captured);
    if(rc) return rc;
    TRY(done);
    if(captured!=body) return cudaErrorInvalidValue;
    auto& exec=r.graph[graph_id(batch,width,fast)];
    TRY(cudaGraphInstantiate(&exec,g.root,0));
    return cudaGraphUpload(exec,r.st);
}
__global__ void tile(Run* run,int slot,int start,int valid) {
    run->slot=slot; run->start=start;run->valid=valid;
}
int run_prefill(Rank& r,int slot,int start,int valid,int) {
    tile<<<1,1,0,r.st>>>(r.run,slot,start,valid);
    int width=tile_width(valid);
    if(r.bd.gram && r.bd.seen<1024){
        r.bd.valid=std::min(valid,1024-r.bd.seen);
        int rc=record(r,-slot,{},width,false);
        r.bd.seen+=r.bd.valid;
        r.bd.valid=0;
        return rc;
    }
    return cudaGraphLaunch(r.graph[graph_id(-slot,width)],r.st);
}
}
