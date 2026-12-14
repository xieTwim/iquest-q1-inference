#pragma once
#include <cuda_runtime.h>
#include "w2_lamport_fused_scatter.cuh"
#include <cstdint>
#include <cstddef>
#include <memory>
struct E1SplitK;
namespace apex {
enum class QuantMode : int { FP8, W4_FP4, W4_HYBRID_HOT7, W3_LUT };
enum class MtpHeadMode : int { SHORTLIST_32K_L2, FULL_160K_TP, SHORTLIST_48K_L2, SHORTLIST_64K_L2 };
constexpr int draft_vocab(MtpHeadMode mode) {
    switch(mode) {
    case MtpHeadMode::SHORTLIST_32K_L2: return 32768;
    case MtpHeadMode::FULL_160K_TP: return 160000;
    case MtpHeadMode::SHORTLIST_48K_L2: return 49152;
    case MtpHeadMode::SHORTLIST_64K_L2: return 65536;
    }
    return 0;
}
struct EngineConfig {
    int world, gpu_ids[8], max_batch, max_ctx, max_q, swa_window;
    QuantMode quant;
    MtpHeadMode mtp_head;
    float ffn_out_scale, rms_eps;
};
static_assert(sizeof(EngineConfig)==68);
struct Options {
    float relaxed_delta=0.f, relaxed_margin=0.f, top_p_route=0.f;
    uint8_t skip_layer_mask[88]{};
    int use_e1_moe=1;
    int e1_hadamard=1;
    int use_nvls=1;
    int nvls_wire=3;
    int use_e3_head=1;
    int target_head_w4=0;
};
struct LayerWeights {
    const void *attn_norm, *attn_out_norm, *ffn_norm, *ffn_out_norm;
    const void *q_norm, *k_norm, *sink_k, *w_qkv;
    const float *s_qkv;
    const void *w_o;
    const float *s_o;
    const void *w_router, *w13_packed;
    const float *s13;
    const void *w2_packed;
    const float *s2;
    bool is_swa, kv_is_bf16, moe_is_fp8, moe_is_e1;
};
extern "C" {
void* apex_create(const EngineConfig*);
void apex_destroy(void*);
int apex_load_checkpoint(void*,void*,const char*,const char*,const int32_t*);
int apex_set_options(void*,const Options*,const uint8_t* strict);
int apex_warmup_bd(void*,void*,int,int,const char*);
int apex_capture_graphs(void*);
int apex_set_decode_caps(void*,int,int);
int apex_set_decode_routing(void*,int,int,float,float,int);
int apex_prefill(void*,int batch,const int32_t* ids,const int32_t* lengths,const int32_t* limits);
int apex_bind_host_rings(void*,int32_t**,volatile int32_t**,volatile uint32_t**,int*,int*);
int apex_prefill_tokens(void*,int slot,const int32_t*,int length,int limit);
int apex_release_slot(void*,int slot);
int apex_synchronize(void*);
int apex_last_steps(void*);
int apex_set_mask(void*,const char*,const char*,int64_t);
int apex_set_knob(void*,const char*,double);
int apex_run_decode_while(void*,int batch,int max_steps,volatile int32_t* counts,
                          int32_t* ring,volatile uint32_t* stop);
void* apex_host_alloc(size_t);
void apex_host_free(void*);
const char* apex_last_error();
int apex_qkv_rope_kv(int,const void*,const float*,const LayerWeights*,const float*,
    const int32_t*,const int32_t*,void*,void*,void*,const float*,const float*,int,cudaStream_t);
int apex_lowt_o_split3(int,const void*,const float*,const void*,const float*,void*,int,cudaStream_t);
int apex_lowt_o(int,const void*,const float*,const void*,const float*,void*,int,cudaStream_t);
int apex_p2p_post_attn_router(void*,int,const void*,const void*,const LayerWeights*,
    void*,void*,float*,int32_t*,float*,int,bool,cudaStream_t);
int apex_tp_moe_forward(void*,int,const void*,const int32_t*,const float*,void*,int,cudaStream_t);
int apex_p2p_post_mlp_next_norm(void*,int,const void*,const int32_t*,const void*,const void*,
    void*,void*,float*,int,cudaStream_t);
}
}
namespace apex::rt {
constexpr int H=3072, V=160000, S=32768, L=88, T=24, P=256, E=256, PART=396;
constexpr int E3_PARTS=1320, E3_MAX_K=2;
using U=uint16_t;
struct Stat {
    float a,b,ma,sum,draft;
    int i,j;
};
struct Tree {
    int id[T], parent[T];
    uint64_t mask[T];
};
struct Row {
    int base, limit, emitted, current, closed, done, published;
    int n, path[T], emit[T];
};
struct Control {
    int positions[3];
};
struct Run {
    Row row[2];
    int *counts,*ring,stride;
    const unsigned *stop;
    const unsigned* yield;
    int live,max_steps,iteration;
    Control* ctrl;
    int start, valid, slot;
};
struct KV { void *k,*v; int cap, bytes; };
struct Frame {
    Tree tree[2];
    int pos[P],full[P],swa[P],len[2],probe[T];
    uint64_t mask[T];
    Stat local[T],global[T];
    alignas(16) int ids[P*8],ord[P*8];
    float probs[P*8];
};
static_assert(offsetof(Frame,ids)%16==0);
struct Draft {
    LayerWeights w;
    U *embed,*en,*hn,*eh,*norm,*aux;
    uint8_t *head;
    U *scale;
    int *map;
    int head_vocab, head_window, persist;
};
struct alignas(16) DWork {
    int id[P],pos[P],last[2];
    alignas(16) U prev[P*H],pair[P*H*2],x[P*H],xn[P*H],qkv[P*2048];
    U teacher[2][T*H],att[2*1536],o[2*H],ff[2*H],h[2*H];
    float residual[2*H],logit[2*E],p[16],mix[2*H],tmp[24*8*130];
    int expert[16];
    U up[16*384];
    Stat pick[2][T];
};
static_assert(offsetof(DWork,mix)%16==0 && offsetof(DWork,up)%16==0);
static_assert(offsetof(DWork,h)%16==0 && offsetof(DWork,teacher)%16==0);
struct Mail;
struct Mesh { Mail *at[8]; };
struct P2P {
    const int* prefill_valid=nullptr;
    float* router_logits=nullptr;
    Mesh mesh;
    int world;
    float top_p;
    int top_k;
    int batch_expert_cap=0,group_size=0;
    bool protect_top1=false;
    U *ffn, *scratch_res;
    const void* l0norm;
    void* nvls;
    int use_nvls, nvls_wire;
    bool float_partial,had128;
    const w2scat::Plan* scatter=nullptr;
};
struct DenseQo {
    int hyb=0;
    bool cold80=false, gptq=false, moe_bd=true, cold85=false;
    bool enabled(int l) const {
        int last=cold85?85:cold80?80:0;
        return hyb && (last ? l>=1 && l<=last : unsigned(l)<L);
    }
    bool operator==(const DenseQo&) const = default;
};
struct DenseWeights {
    uint8_t *q=nullptr,*o=nullptr,*kv=nullptr;
    U *sq=nullptr,*so=nullptr,*skv=nullptr;
};
struct W4QkvEpi {
    const void *q_norm,*k_norm;
    const float *cs;
    const int32_t *pos,*slot;
    void *k_cache,*v_cache;
    float eps;
};
extern "C" {
int w4_pack_dense(int,int,int,const void*,const float*,void*,void*,cudaStream_t);
int w4_pack_fp8_g64(int,int,int,const void*,void*,void*,cudaStream_t);
int w4_qkv_gemm(int,int,int,const void*,const void*,const void*,const void*,const void*,
                void*,const W4QkvEpi*,int,cudaStream_t);
int w4_o_gemm(int,int,const void*,const void*,const void*,void*,int,cudaStream_t);
int apex_dense_gram(const void*,float*,int,int,cudaStream_t);
int apex_dense_inverse(float*,int,cudaStream_t);
}
constexpr int BD_IN=24*128*128;
struct BD {
    bool armed=false,down=false,repack=false,host_cache=false;
    int seen=0,valid=0;
    float *gram=nullptr,*broadcast=nullptr;
    U* host_src[L][4]{};
    U* src[L][2]{};
    U* qo_src[L][2]{};
    float* qo=nullptr;
    float* dense_block(int l,int world,bool o) {
        return qo+(l*(H+6144/world)+(o?H:0))*128;
    }
    float* block(int l,int world) {return gram+(l-1)*(BD_IN+1536/world*64);}
};
struct Rank {
    BD bd;
    DenseQo dense;
    DenseWeights qo[L];
    int r,device;
    EngineConfig c;
    Options opt;
    cudaStream_t st;
    cudaGraphExec_t graph[22];
    uint8_t skip_moe[L]{};
    int hot_layers=2;
    bool w13_w2=false;
    int w2_down_start=0, w2_down_stop=0;
    bool two_bit(int l,bool down=false) const {
        return w13_w2 && l>=1 && l<=80 && (!down || (l>=w2_down_start && l<w2_down_stop));
    }
    bool same_bits(const Rank& other) const {
        return w13_w2==other.w13_w2 && w2_down_start==other.w2_down_start &&
               w2_down_stop==other.w2_down_stop;
    }
    float mtp_hnorm_scale=1.0f;
    bool cache_w13_ram=true;
    int tile_max=P;
    int batch_expert_cap=0,per_req_expert_cap=0;
    bool short_ctx=true, target_fp8=false;
    float* head_s8;
    bool relax_post=false,w2_had64=false;
    bool fused_g64_moe=false, moe_splitk=false;
    float router_w_thresh=0.f;
    int router_k_min=4, c335_mode=0;
    bool routing_decode=false;
    E1SplitK* split_work=nullptr;
    int mtp_split_kv=1;
    float think_relaxed_delta=0;
    bool protect_top1=false;
    bool use_w22_post=true, w22_ready=false;
    bool fuse_w2_scatter=false;
    w2scat::Plan scatter_plan{};
    void* w22_mail[8]{};
    void *c5_mail[8]{}, *c5_work=nullptr;
    uint32_t *c5_head=nullptr;
    U *c5_scale=nullptr, *c5_eh=nullptr;
    float mtp_sa=1.f,mtp_sf=1.f;
    U* draft_kv;
    LayerWeights w[L];
    U *embed,*head,*norm;
    uint8_t *head_w4;
    U *head_s4;
    int head_window, head_persist;
    KV kv[L], *table;
    float *rope[2];
    Draft d;
    DWork *dw;
    P2P comm;
    Run *run;
    Frame *f;
    int *prompt;
    uint8_t *strict;
    U *raw,*x,*mid,*q,*o,*partial,*activation,*head_in;
    uint8_t *x8,*a8;
    float *sx,*as;
    Stat *stats;
    uint64_t *head_partial;
    int *head_ids;
    float *head_vals,*head_draft;
    void *scratch, *staging_sc, *owned, *moe, *ctx[L], *staging;
};
void* allocate(Rank&,size_t);
template<class A> A* take(Rank& r,size_t n) { return (A*)allocate(r,n*sizeof(A)); }
struct Engine;
Rank& get(Engine*,int);
void forget_checkpoint(Engine*);
void bd_finish(Engine*,Engine*,const char*);
void bd_clear(Rank&);
int bd_mid(void*,U*,int,cudaStream_t);
void clone_weights(Rank&,void*);
int state(Engine*,int next=-1);
int fail(const char*);
using Job = void(*)(Rank&,void*);
void each(Engine*,Job,void*);
void check(int);
bool prepare_w22(Rank&);
int w22_post(Rank&,int,int,int*,int*,float* clear=nullptr,bool split=false);
int capped_topk(const float*,int*,float*,int,int,int,bool,cudaStream_t);
int prewarm_p2p(Rank&);
int init_rank(Rank&);
int capture(Rank&,int,int=T,bool=false);
int run_prefill(Rank&,int,int,int,int);
int target_head(Rank&,int,int);
int init_c5(Rank&);
int pack_c5(Rank&);
int draft_prefill(Rank&,int,int);
int draft_steps(Rank&,int,int);
int draft_pack(Rank&,const U*);
int draft_head(Rank&,int,int,bool);
int linear(Rank&,const U*,const void*,U*,int,int,int,bool,const int*);
int pack_target_head_w4(Rank&,const U*,int);
int exchange_stats(Rank&,int);
int build_layers(Rank&,int,int,int,bool);
int moe_init(Rank&);
int moe_step(Rank&,int,int);
int moe_step_e1(Rank&,int,int);
int moe_prepare(Rank&);
int pack_weight(Rank&,int,int,U*,int,int,int);
}
