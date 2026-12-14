#include "apex_rt.h"
#include "head_v2.cuh"
#include "splitk.cuh"
#include "batch_cap.cuh"
#include "schedule.h"
#define NVLS_FUSED_AR_API_ONLY
#include "nvls_fused_ar.cu"
#undef NVLS_FUSED_AR_API_ONLY
#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unordered_map>
#include <type_traits>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
namespace apex::rt {
thread_local char msg[512]{};
int fail(const char* what) { std::snprintf(msg,sizeof(msg),"%s",what); return -1; }
void check(int rc) {
    if(rc) throw std::runtime_error(rc<0?"kernel dispatch failed":cudaGetErrorString(cudaError_t(rc)));
}
static void require(bool ok,const char* what) { if(!ok) throw std::runtime_error(what); }
static int env_int(const char* name,int def) {
    const char* v=std::getenv(name);
    if(!v || !v[0]) return def;
    return std::atoi(v);
}
static void pin(int id,int rank) {
#ifdef __linux__
    char pci[32]{};
    if(cudaDeviceGetPCIBusId(pci,sizeof(pci),id)!=cudaSuccess) return;
    for(auto& x:pci) if(x>='A' && x<='F') x+='a'-'A';
    std::ifstream in(std::string("/sys/bus/pci/devices/")+pci+"/local_cpulist");
    cpu_set_t permitted;
    if(!in || sched_getaffinity(0,sizeof(permitted),&permitted)) return;
    std::vector<int> cpus;
    int a,b;
    while(in>>a) {
        b=a;
        if(in.peek()=='-') { in.get(); if(!(in>>b)) break; }
        for(int i=a;i<=b && i<CPU_SETSIZE;i++) if(CPU_ISSET(i,&permitted)) cpus.push_back(i);
        if(in.get()!=',') break;
    }
    if(!cpus.empty()) {
        cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(cpus[id%cpus.size()],&mask);
        (void)pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask);
    }
#else
    (void)id;
#endif
    (void)rank;
}
struct Owned {
    std::vector<void*> allocations;
    std::unordered_map<const void*,size_t> bytes;
    uint8_t* next=nullptr;
    size_t left=0;
    void* block(size_t n) {
        allocations.push_back(nullptr);
        check(cudaMalloc(&allocations.back(),n));
        return allocations.back();
    }
};
void* allocate(Rank& r,size_t size) {
    auto& m=*(Owned*)r.owned;
    void* p;
    size_t n=(size+255)&~size_t(255);
    if(n>=(16<<20)) p=m.block(n);
    else {
        if(m.left<n) {
            m.left=64<<20;m.next=(uint8_t*)m.block(m.left);
        }
        p=m.next; m.next+=n; m.left-=n;
    }
    m.bytes.emplace(p,size);
    return p;
}
static void sync_layer_flags(Rank& r) {
    for(int l=1;l<L;l++) {
        auto& w=r.w[l];
        w.moe_is_fp8=r.c.quant==QuantMode::FP8 ||
            (r.c.quant==QuantMode::W4_HYBRID_HOT7 && l>=L-r.hot_layers);
        w.moe_is_e1=!w.moe_is_fp8 && r.opt.use_e1_moe &&
            (r.c.quant==QuantMode::W4_HYBRID_HOT7 || r.c.quant==QuantMode::W4_FP4);
    }
}
void clone_weights(Rank& dst,void* source) {
    auto& src=get((Engine*)source,dst.r);
    auto& sizes=((Owned*)src.owned)->bytes;
    auto rc=cudaDeviceEnablePeerAccess(src.device,0);
    if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
    else check(rc);
    auto copy=[&](auto& p) {
        if(!p) return;
        auto n=sizes.at(p);
        auto q=allocate(dst,n);
        check(cudaMemcpyPeerAsync(q,dst.device,p,src.device,n,dst.st));
        p=static_cast<std::remove_reference_t<decltype(p)>>(q);
    };
    auto layer=[&](LayerWeights& w) {
        copy(w.attn_norm); copy(w.attn_out_norm); copy(w.ffn_norm); copy(w.ffn_out_norm);
        copy(w.q_norm); copy(w.k_norm); copy(w.sink_k); copy(w.w_qkv); copy(w.s_qkv);
        copy(w.w_o); copy(w.s_o); copy(w.w_router);
        copy(w.w13_packed); copy(w.s13); copy(w.w2_packed); copy(w.s2);
    };
    for(int l=0;l<L;l++) {
        dst.w[l]=src.w[l]; layer(dst.w[l]);
        if(src.dense.enabled(l)) {
            auto& a=dst.qo[l];
            a=src.qo[l];
            copy(a.q); copy(a.sq); copy(a.o); copy(a.so); copy(a.kv); copy(a.skv);
        }
    }
    dst.embed=src.embed;dst.norm=src.norm;dst.head=src.head;
    dst.head_w4=src.head_w4;dst.head_s4=src.head_s4;dst.head_s8=src.head_s8;
    dst.head_window=src.head_window;dst.head_persist=src.head_persist;
    copy(dst.embed);copy(dst.norm);copy(dst.head);copy(dst.head_w4);copy(dst.head_s4);copy(dst.head_s8);
    int persist=dst.head_persist;
    {
        auto& d=dst.d;d=src.d;
        layer(d.w);copy(d.embed);copy(d.norm);copy(d.en);copy(d.hn);copy(d.eh);
        copy(d.map);copy(d.aux);copy(d.head);
        if(d.head) d.scale=(U*)(d.head+size_t(d.head_vocab)*H/2);
        persist=std::max(persist,d.persist);
    }
    if(persist>0) {
        auto lrc=cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,persist);
        if(lrc==cudaErrorUnsupportedLimit || lrc==cudaErrorNotSupported) cudaGetLastError();
        else check(lrc);
    }
    check(cudaStreamSynchronize(dst.st));
}
extern "C" {
size_t apex_tp_moe_workspace_bytes(int,int);
int apex_tp_moe_create(void**,int,int,int,int,const void*,const float*,const void*,const float*,
                       void*,size_t,int32_t*);
void apex_tp_moe_destroy(void*);
int apex_tp_moe_set_input_scales(void*,const float*);
}
int moe_init(Rank& r) {
    r.moe=allocate(r,apex_tp_moe_workspace_bytes(P,1536/r.c.world));
    return 0;
}
int moe_prepare(Rank& r) {
    auto size=apex_tp_moe_workspace_bytes(P,1536/r.c.world);
    for(int l=1;l<L;l++) if(!r.opt.skip_layer_mask[l] && !r.skip_moe[l]) {
        auto& w=r.w[l];
        if(w.moe_is_e1) continue;
        int fmt=w.moe_is_fp8?0:r.c.quant==QuantMode::W3_LUT?3:1;
        void*& ctx=r.ctx[l];
        int rc=apex_tp_moe_create(&ctx,r.c.world,fmt,P,1,w.w13_packed,w.s13,w.w2_packed,w.s2,
                                  r.moe,size,r.f->ord);
        if(rc) return rc;
        rc=apex_tp_moe_set_input_scales(ctx,r.sx);
        if(rc) return rc;
    }
    return 0;
}
int moe_step(Rank& r,int l,int rows) {
    return apex_tp_moe_forward(r.ctx[l],r.r,r.x8,r.f->ids,r.f->probs,r.partial,rows,r.st);
}
struct Engine {
    EngineConfig c;
    Rank rank[8]{};
    Owned mem[8];
    std::thread workers[8];
    std::exception_ptr err[8];
    std::barrier<> begin,end;
    std::mutex call;
    std::atomic<int> phase{0};
    int started=0,limit[2]{},busy=0;
    int *host=nullptr;
    Control* ctrl=nullptr;
    bool strict_set=false;
    Job fn=nullptr;
    void* arg=nullptr;
    explicit Engine(EngineConfig cfg):c(cfg),begin(c.world+1),end(c.world+1){}
    void start() {
        for(int i=0;i<c.world;i++) {
            Rank& r=rank[i];
            r.c=c;r.r=i;r.device=c.gpu_ids[i];r.owned=&mem[i];
            workers[i]=std::thread([this,i] {
                for(;;) {
                    begin.arrive_and_wait();
                    if(!fn) break;
                    err[i]=nullptr;
                    try { fn(rank[i],arg); }
                    catch(...) { err[i]=std::current_exception(); }
                    end.arrive_and_wait();
                }
            });
            ++started;
        }
    }
    ~Engine() {
        forget_checkpoint(this);
        fn=nullptr;
        for(int i=started;i<c.world;i++) begin.arrive_and_drop();
        begin.arrive_and_wait();
        for(int i=0;i<started;i++) workers[i].join();
        int prev=-1; cudaGetDevice(&prev);
        for(int i=0;i<started;i++) {
            Rank& r=rank[i];
            if(cudaSetDevice(r.device)!=cudaSuccess) continue;
            if(r.st) cudaStreamSynchronize(r.st);
            for(auto g:r.graph) if(g) cudaGraphExecDestroy(g);
        }
        for(int i=started-1;i>=0;i--) {
            Rank& r=rank[i];
            if(r.comm.nvls && cudaSetDevice(r.device)==cudaSuccess) {
                l1::nvls_destroy((l1::State*)r.comm.nvls);
                r.comm.nvls=nullptr;
            }
        }
        for(int i=0;i<started;i++) {
            Rank& r=rank[i];
            if(cudaSetDevice(r.device)!=cudaSuccess) continue;
            if(r.w22_mail[i]) cudaFree(r.w22_mail[i]);
            if(r.staging) cudaFree(r.staging);
            bd_clear(r);
            for(auto ctx:r.ctx) if(ctx) apex_tp_moe_destroy(ctx);
            for(auto p:mem[i].allocations) if(p) cudaFree(p);
            if(r.st) cudaStreamDestroy(r.st);
        }
        if(host) cudaFreeHost(host);
        if(ctrl) cudaFreeHost(ctrl);
        if(prev>=0) cudaSetDevice(prev);
    }
};
Rank& get(Engine* e,int r) { return e->rank[r]; }
int state(Engine* e,int next) {
    if(next!=-1) e->phase.store(next);
    return e->phase.load();
}
void each(Engine* e,Job job,void* arg) {
    e->fn=job;e->arg=arg;
    e->begin.arrive_and_wait();
    e->end.arrive_and_wait();
    for(int i=0;i<e->c.world;i++) if(e->err[i]) std::rethrow_exception(e->err[i]);
}
static void setup_nvls(Engine* e) {
    if(!e->rank[0].opt.use_nvls) return;
    auto cleanup=[&]() {
        int prev=-1; cudaGetDevice(&prev);
        for(int i=e->c.world-1;i>=0;i--) {
            Rank& r=e->rank[i];
            if(r.comm.nvls && cudaSetDevice(r.device)==cudaSuccess) {
                l1::nvls_destroy((l1::State*)r.comm.nvls);
                r.comm.nvls=nullptr;
            }
        }
        if(prev>=0) cudaSetDevice(prev);
    };
    std::atomic<int> rc{0};
    each(e,[](Rank& r,void* p){
        l1::State* st=nullptr; size_t sz[2]{};
        int err=l1::nvls_create(&st,r.r,r.c.world,0,0,sz);
        r.comm.nvls=st;
        if(err) ((std::atomic<int>*)p)->store(err);
    },&rc);
    if(rc.load()) { cleanup(); throw std::runtime_error(l1::nvls_error(rc.load())); }
    struct LinkCtx { Engine* e; std::atomic<int>* rc; } lctx{e,&rc};
    each(e,[](Rank& r,void* p){
        auto* c=(LinkCtx*)p;
        auto* self=(l1::State*)r.comm.nvls;
        for(int peer=0;peer<r.c.world;peer++) if(peer!=r.r) {
            int err=l1::nvls_link(self,peer,(l1::State*)c->e->rank[peer].comm.nvls,-1);
            if(err) { c->rc->store(err); return; }
        }
        if(r.r!=0) {
            int err=l1::nvls_link(self,-1,(l1::State*)c->e->rank[0].comm.nvls,-1);
            if(err) c->rc->store(err);
        }
    },&lctx);
    if(rc.load()) { cleanup(); throw std::runtime_error(l1::nvls_error(rc.load())); }
    each(e,[](Rank& r,void* p){
        int err=l1::nvls_join((l1::State*)r.comm.nvls);
        if(err) ((std::atomic<int>*)p)->store(err);
    },&rc);
    if(rc.load()) { cleanup(); throw std::runtime_error(l1::nvls_error(rc.load())); }
    each(e,[](Rank& r,void* p){
        int err=l1::nvls_bind((l1::State*)r.comm.nvls);
        if(err) ((std::atomic<int>*)p)->store(err);
    },&rc);
    if(rc.load()) { cleanup(); throw std::runtime_error(l1::nvls_error(rc.load())); }
    std::fprintf(stderr,"Lamport bound TP%d (push)\n",e->c.world);
}
static void setup_w22(Engine& e) {
    const auto& a=e.rank[0];
    if(!a.use_w22_post || !a.opt.use_nvls || !a.opt.use_e1_moe ||
       (e.c.world!=4 && e.c.world!=8) || !a.w[1].moe_is_e1 ||
       (a.comm.top_k!=7 && a.comm.top_k!=8)) return;
    std::atomic<bool> ready{true};
    each(&e,[](Rank& r,void* arg) {
        if(!r.comm.nvls || !prepare_w22(r)) static_cast<std::atomic<bool>*>(arg)->store(false);
    },&ready);
    if(!ready.load()) {
        each(&e,[](Rank& r,void*) {
            if(r.w22_mail[r.r]) check(cudaFree(r.w22_mail[r.r]));
            r.w22_mail[r.r]=nullptr;
        },nullptr);
        std::fprintf(stderr,"fused post-attn router unavailable, falling back to separate routing\n");
        return;
    }
    for(int i=0;i<e.c.world;i++) {
        auto& r=e.rank[i];
        for(int j=0;j<e.c.world;j++) r.w22_mail[j]=e.rank[j].w22_mail[j];
        r.w22_ready=true;
    }
    std::fprintf(stderr,"fused post-attn router bound TP%d\n",e.c.world);
}
static void init(Rank& r,void*) {
    check(cudaSetDevice(r.device));
    pin(r.device,r.r);
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p,r.device));
    require(p.major==9 && p.multiProcessorCount>=T && p.unifiedAddressing && p.canMapHostMemory,
            "requires Hopper, UVA and mapped host memory");
    check(cudaStreamCreateWithFlags(&r.st,cudaStreamNonBlocking));
    for(int i=0;i<r.c.world;i++) if(i!=r.r) {
        int id=r.c.gpu_ids[i],ok=0;
        check(cudaDeviceCanAccessPeer(&ok,r.device,id));
        require(ok,"incomplete P2P mesh");
        auto rc=cudaDeviceEnablePeerAccess(id,0);
        if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        else check(rc);
    }
    r.opt=Options{};
    r.opt.use_e1_moe=env_int("APEX_USE_E1",1)!=0;
    r.opt.e1_hadamard=env_int("APEX_E1_HADAMARD",1)!=0;
    r.opt.use_nvls=env_int("APEX_NVLS",1)!=0;
    r.opt.nvls_wire=std::clamp(env_int("APEX_NVLS_WIRE",3),0,3);
    r.opt.use_e3_head=env_int("APEX_USE_E3_HEAD",1)!=0;
    r.opt.target_head_w4=env_int("APEX_TARGET_HEAD_W4",0)!=0;
    r.comm.world=r.c.world; r.comm.top_k=8; r.comm.top_p=0.f;
    r.comm.use_nvls=r.opt.use_nvls; r.comm.nvls_wire=r.opt.nvls_wire;
    r.f=take<Frame>(r,1); r.run=take<Run>(r,1);
    r.prompt=take<int>(r,r.c.max_ctx+P);
    r.strict=take<uint8_t>(r,V/8+V);
    check(cudaMemsetAsync(r.strict+V/8,0,V,r.st));
    check(cudaMemsetAsync(r.strict,255,V/8,r.st));
    r.raw=take<U>(r,P*H); r.x=take<U>(r,P*H); r.mid=take<U>(r,P*H);
    r.comm.ffn=take<U>(r,P*H);
    r.comm.router_logits=take<float>(r,P*E);
    r.comm.scratch_res=take<U>(r,P*H);
    r.q=take<U>(r,P*6144); r.o=take<U>(r,P*H);
    r.partial=take<U>(r,(P*8+7*E+64)*H);
    r.activation=take<U>(r,P*12288);
    r.split_work=take<E1SplitK>(r,1);
    check(cudaMemsetAsync(r.split_work->done,0,sizeof(r.split_work->done),r.st));
    r.head_in=take<U>(r,H);
    r.x8=take<uint8_t>(r,P*H); r.a8=take<uint8_t>(r,P*6144);
    r.sx=take<float>(r,P*24); r.as=take<float>(r,P*48);
    r.stats=take<Stat>(r,T*PART);
    r.head_partial=take<uint64_t>(r,size_t(21)*E3_MAX_K*E3_PARTS);
    r.head_ids=take<int>(r,T*E3_MAX_K);
    r.head_vals=take<float>(r,P*E3_MAX_K);
    r.head_draft=take<float>(r,T);
    {
        r.draft_kv=take<U>(r,size_t(2)*r.c.max_batch*(r.c.max_ctx+T)*(1024/r.c.world));
        r.d.w.is_swa=r.d.w.kv_is_bf16=true;
        r.dw=take<DWork>(r,1);
        check(cudaMemsetAsync(r.dw,0,sizeof(DWork),r.st));
    }
    for(auto& b:r.rope) b=take<float>(r,(r.c.max_ctx+P)*32);
    r.table=take<KV>(r,L);
    for(int l=0;l<L;l++) {
        auto& w=r.w[l]; auto& kv=r.kv[l];
        w.is_swa=l>0 && l<=84 && l%4!=1;
        w.kv_is_bf16=true;
        kv.bytes=1024/r.c.world*(w.kv_is_bf16?2:1);
        kv.cap=(r.c.max_ctx+P+63)&~63;
        if(w.is_swa) kv.cap=std::min(4096+P,kv.cap);
        require(kv.cap>=std::min(r.c.max_ctx,4096)+P,"SWA KV");
        auto n=size_t(kv.bytes)*kv.cap*r.c.max_batch;
        kv.k=allocate(r,n);kv.v=allocate(r,n);
    }
    sync_layer_flags(r);
    check(cudaMemcpyAsync(r.table,r.kv,sizeof(r.kv),cudaMemcpyHostToDevice,r.st));
    check(init_rank(r));
    check(prewarm_p2p(r));
    check(cudaStreamSynchronize(r.st));
}
template<class F> static int invoke(void* h,F f) {
    if(!h) return fail("null engine");
    try {
        auto& e=*(Engine*)h;
        std::unique_lock lock(e.call,std::try_to_lock);
        require(lock.owns_lock(),"replica busy");
        f(e); return 0;
    } catch(const std::exception& x) {return fail(x.what());}
    catch(...) {return fail("runtime error");}
}
extern "C" const char* apex_last_error(){return msg;}
extern "C" void* apex_create(const EngineConfig* cfg) {
    try {
        require(cfg,"null config"); auto c=*cfg;
        require((c.world==4 || c.world==8) && c.max_batch>=1 && c.max_batch<=2 &&
            c.max_ctx>0 && c.max_ctx<=65536 && c.max_q>=1 && c.max_q<=T &&
            c.swa_window==4096 && draft_vocab(c.mtp_head)>0 &&
            unsigned(c.quant)<=3 && c.rms_eps==1.e-6f && std::isfinite(c.ffn_out_scale) &&
            c.ffn_out_scale>0,"invalid config or unsupported precision/head");
        int count=0;check(cudaGetDeviceCount(&count));
        for(int i=0;i<c.world;i++) {
            require(unsigned(c.gpu_ids[i])<unsigned(count),"invalid device id");
            for(int j=0;j<i;j++) require(c.gpu_ids[i]!=c.gpu_ids[j],"repeated device");
        }
        auto e=std::make_unique<Engine>(c);
        e->start(); each(e.get(),init,nullptr);
        e->ctrl=(Control*)apex_host_alloc(sizeof(Control));
        require(e->ctrl,"mapped control allocation");
        for(int i=0;i<c.world;i++) for(int j=0;j<c.world;j++)
        {
            e->rank[i].comm.mesh.at[j]=e->rank[j].comm.mesh.at[j];
            e->rank[i].c5_mail[j]=e->rank[j].c5_mail[j];
        }
        return e.release();
    } catch(const std::exception& x) { fail(x.what()); }
    catch(...) {fail("engine startup failed");}
    return nullptr;
}
extern "C" void apex_destroy(void* ptr) {
    if(!ptr) return;
    auto e=(Engine*)ptr;
    { std::lock_guard guard(e->call); e->phase=-2; }
    delete e;
}
extern "C" void* apex_host_alloc(size_t n) {
    void* p=nullptr;
    auto rc=cudaHostAlloc(&p,n,cudaHostAllocMapped|cudaHostAllocPortable);
    if(rc!=cudaSuccess) { fail(cudaGetErrorString(rc)); return nullptr; }
    return std::memset(p,0,n);
}
extern "C" void apex_host_free(void* p){if(p) cudaFreeHost(p);}
extern "C" int apex_set_options(void* h,const Options* opts,const uint8_t* strict) {
    return invoke(h,[&](Engine& e){
        require(e.phase==0 || e.phase==1,"configure before capture");
        Options v=opts?*opts:Options{};
        require(v.relaxed_delta>=0 && v.relaxed_margin>=0 && v.top_p_route>=0 && v.top_p_route<=1 &&
            std::isfinite(v.relaxed_delta) && std::isfinite(v.relaxed_margin) &&
            v.nvls_wire>=0 && v.nvls_wire<=3 &&
            !v.skip_layer_mask[0] && ((!v.relaxed_delta && !e.rank[0].think_relaxed_delta) || strict) && (!e.rank[0].target_fp8 || (!v.target_head_w4 && !v.relaxed_margin)),"invalid options or missing strict bitset");
        if(e.phase==1) {
            auto& cur=e.rank[0].opt;
            require(v.use_e1_moe==cur.use_e1_moe && v.e1_hadamard==cur.e1_hadamard &&
                    v.target_head_w4==cur.target_head_w4,"pack options must be set before load");
        }
        e.strict_set=strict!=nullptr;
        for(int i=0;i<e.c.world;i++) {
            auto& r=e.rank[i];
            r.opt=v;
            r.comm.top_p=0.f;
            r.comm.use_nvls=v.use_nvls;
            r.comm.nvls_wire=v.nvls_wire;
            if(e.phase==0) sync_layer_flags(r);
        }
        each(&e,[](Rank& r,void* ptr) {
            if(ptr) check(cudaMemcpy(r.strict,ptr,V/8,cudaMemcpyHostToDevice));
            else check(cudaMemset(r.strict,255,V/8));
        },const_cast<uint8_t*>(strict));
    });
}
extern "C" int apex_warmup_bd(void* h,void* replica,int op,int down,const char* model){
    return invoke(h,[&](Engine& e){
        require(!e.busy && e.phase==(op?2:0),"bad GPTQ phase");
        const auto& dense=e.rank[0].dense;
        require(dense.moe_bd ? (e.c.quant==QuantMode::W4_FP4 || e.c.quant==QuantMode::W4_HYBRID_HOT7)
                             : (dense.hyb && dense.gptq),"GPTQ requires W4");
        auto& b=e.rank[0].bd;
        if(op==0){
            require(!b.armed,"GPTQ already armed");
            for(int i=0;i<e.c.world;i++){
                e.rank[i].bd.armed=true;
                e.rank[i].bd.down=dense.moe_bd && down!=0;
            }
        } else if(op==1){
            require(b.armed && !b.gram,"GPTQ not armed");
            each(&e,[](Rank& r,void*){
                size_t moe=r.dense.moe_bd ? (L-1)*(BD_IN+1536/r.c.world*64) : 0;
                size_t qo=r.dense.hyb && r.dense.gptq ? L*(H+6144/r.c.world)*128 : 0;
                size_t bytes=(moe+qo)*sizeof(float);
                check(cudaMalloc((void**)&r.bd.gram,bytes));
                if(qo) r.bd.qo=r.bd.gram+moe;
                check(cudaMemsetAsync(r.bd.gram,0,bytes,r.st));
                if(r.bd.down && !r.opt.use_e1_moe)
                    check(cudaMalloc((void**)&r.bd.broadcast,E*1536/r.c.world*64*sizeof(float)));
            },nullptr);
        } else if(op==2){
            auto dst=(Engine*)replica;
            require(b.gram && b.seen==1024 && model && replica!=h,"incomplete GPTQ calibration");
            std::unique_lock<std::mutex> peer;
            if(dst){
                peer=std::unique_lock<std::mutex>(dst->call,std::try_to_lock);
                require(peer.owns_lock() && dst->phase==2 && !dst->busy && dst->c.world==4 &&
                        e.c.world==4 && dst->c.quant==e.c.quant &&
                        dst->rank[0].dense==dense &&
                        dst->rank[0].hot_layers==e.rank[0].hot_layers &&
                        dst->rank[0].same_bits(e.rank[0]) &&
                        dst->rank[0].opt.use_e1_moe==e.rank[0].opt.use_e1_moe &&
                        dst->rank[0].w2_had64==e.rank[0].w2_had64 &&
                        dst->rank[0].opt.e1_hadamard==e.rank[0].opt.e1_hadamard,"bad GPTQ replica");
            }
            e.phase=-2;
            if(dst) dst->phase=-2;
            bd_finish(&e,dst,model);
            if(dst) dst->phase=2;
            e.phase=2;
        } else if(op==3) each(&e,[](Rank& r,void*){bd_clear(r);},nullptr);
        else require(false,"bad GPTQ command");
    });
}
extern "C" int apex_capture_graphs(void* h) {
    return invoke(h,[](Engine& e) {
        require(e.phase==1,"load checkpoint before capture");
        e.phase=-2;
        setup_nvls(&e);
        setup_w22(e);
        if(e.c.world==4 && e.rank[0].w22_ready && e.rank[0].fuse_w2_scatter) {
            each(&e,[](Rank& r,void*) {
                auto m=take<w2scat::Mail>(r,1);
                r.scatter_plan.rank=r.r;
                r.scatter_plan.peer[r.r]=m;
                check(cudaMemsetAsync(m,0,offsetof(w2scat::Mail,inbox),r.st));
                require(cuMemsetD32Async(CUdeviceptr(m->inbox),w2scat::Z,sizeof(m->inbox)/4,r.st)
                        ==CUDA_SUCCESS,"cannot initialize W2 scatter ring");
                check(cudaStreamSynchronize(r.st));
            },nullptr);
            for(int i=0;i<4;i++) for(int j=0;j<4;j++)
                e.rank[i].scatter_plan.peer[j]=e.rank[j].scatter_plan.peer[j];
        }
        const auto& r=e.rank[0];
        require((!r.opt.top_p_route && !r.router_w_thresh) ||
                (r.w22_ready && !r.batch_expert_cap && !r.per_req_expert_cap),"dynamic routing needs uncapped W22");
        each(&e,[](Rank& r,void*) {
            for(int b=0;b<=r.c.max_batch;b++) check(capture(r,b));
            if(r.c.max_batch==2) check(capture(r,-1));
            for(int width=32;width<=r.tile_max;width+=32)
                for(int slot=0;slot<r.c.max_batch;slot++) check(capture(r,-slot,width));
            if(r.short_ctx && r.c.max_q<=16)
                for(int b=1;b<=r.c.max_batch;b++) check(capture(r,b,T,true));
            check(cudaStreamSynchronize(r.st));
        },nullptr);
        e.phase=2;
    });
}
static int recapture_decode(void* h,int cap,int req,float top_p,float thresh,int k_min,int c335=-1) {
    return invoke(h,[&](Engine& e){
        require(e.phase==2 && !e.busy && b2::valid(cap) &&
                (!req || req==14 || req==16 || req==24),"bad decode caps or busy engine");
        const auto& first=e.rank[0];
        if(c335>=0) {
            cap=first.batch_expert_cap;
            req=first.per_req_expert_cap;
        }
        if(k_min) require((k_min==4 || k_min==5) && top_p>=0 && top_p<=1 &&
                         thresh>=0 && std::isfinite(thresh),"bad router parameters");
        bool dynamic=k_min ? (top_p || thresh):(first.opt.top_p_route || first.router_w_thresh);
        require(!dynamic || (first.w22_ready && !cap && !req),"dynamic routing needs uncapped W22");
        e.phase=-2;
        for(int i=0;i<e.c.world;i++) {
            if(k_min) {
                e.rank[i].opt.top_p_route=top_p;
                e.rank[i].router_w_thresh=thresh;
                e.rank[i].router_k_min=k_min;
            }
            if(c335>=0) e.rank[i].c335_mode=c335;
            e.rank[i].batch_expert_cap=cap;
            e.rank[i].per_req_expert_cap=req;
        }
        each(&e,[](Rank& r,void*) {
            check(cudaStreamSynchronize(r.st));
            for(int b=1;b<=r.c.max_batch;b++) for(bool fast:{false,true}) {
                auto& g=r.graph[graph_id(b,T,fast)];
                if(!g) continue;
                check(cudaGraphExecDestroy(g));
                g=nullptr;
                check(capture(r,b,T,fast));
            }
            check(cudaStreamSynchronize(r.st));
        },nullptr);
        e.phase=2;
    });
}
extern "C" int apex_set_decode_caps(void* h,int cap,int req) {
    return recapture_decode(h,cap,req,0,0,0);
}
extern "C" int apex_set_decode_routing(void* h,int cap,int req,float top_p,float thresh,int k_min) {
    if(!k_min) return -1;
    return recapture_decode(h,cap,req,top_p,thresh,k_min);
}
extern "C" int apex_set_mask(void* h,const char* key,const char* data,int64_t n) {
    return invoke(h,[&](Engine& e){
        require((e.phase==0 || e.phase==1) && key && data,"configure before capture");
        if(!std::strcmp(key,"prose_context")) {
            require(n==V,"invalid context mask");
            each(&e,[](Rank& r,void* p){check(cudaMemcpy(r.strict+V/8,p,V,cudaMemcpyHostToDevice));},
                 const_cast<char*>(data));
        } else if(!std::strcmp(key,"strict")) {
            require(n==V/8,"strict bitset must be 20000 bytes");
            each(&e,[](Rank& r,void* p){check(cudaMemcpy(r.strict,p,V/8,cudaMemcpyHostToDevice));},
                 const_cast<char*>(data));
            e.strict_set=true;
        } else {
            bool moe=!std::strcmp(key,"skip_moe_layers");
            require((moe || !std::strcmp(key,"skip_layers")) && n==L && !data[0],"invalid skip mask");
            for(int i=0;i<e.c.world;i++) {
                auto& r=e.rank[i];
                std::memcpy(moe?r.skip_moe:r.opt.skip_layer_mask,data,L);
            }
        }
    });
}
extern "C" int apex_set_knob(void* h,const char* key,double x) {
    if(h && key && !std::strcmp(key,"c335_mode") && (x==0 || x==1 || x==2) &&
       state((Engine*)h)==2) return recapture_decode(h,0,0,0,0,0,int(x));
    return invoke(h,[&](Engine& e){
        require((e.phase==0 || e.phase==1) && key && std::isfinite(float(x)) && x>=0,"invalid knob");
        const bool pre_load=(e.phase==0);
        for(int i=0;i<e.c.world;i++) {
            auto& r=e.rank[i];
            if(!std::strcmp(key,"prefill_tile") && (x==T || (x>=32 && x<=P && int(x)%32==0))) {
                r.tile_max=int(x);
            } else if(!std::strcmp(key,"short_ctx")) {
                r.short_ctx=x!=0;
            } else if(!std::strcmp(key,"target_head_fp8")) {
                require(pre_load && (!x || (!r.opt.target_head_w4 && !r.opt.relaxed_margin)),"invalid FP8 head options");
                r.target_fp8=x!=0;
            } else if(!std::strcmp(key,"relax_post_think_prose")) {
                r.relax_post=x!=0;
            } else if(pre_load && !std::strcmp(key,"mtp_hnorm_scale") && x>=.25 && x<=4) {
                r.mtp_hnorm_scale=float(x);
            } else if(pre_load && !std::strcmp(key,"cache_w13_ram")) {
                r.cache_w13_ram=x!=0;
            } else if(!std::strcmp(key,"mtp_sa")) {
                r.mtp_sa=float(x);
            } else if(!std::strcmp(key,"mtp_sf")) {
                r.mtp_sf=float(x);
            } else if(!std::strcmp(key,"fused_g64_moe") && (x==0 || x==1)) {
                r.fused_g64_moe=x!=0;
            } else if(!std::strcmp(key,"moe_splitk") && (x==0 || x==1)) {
                r.moe_splitk=x!=0;
            } else if(!std::strcmp(key,"mtp_split_kv") && (x==1 || x==2 || x==4)) {
                r.mtp_split_kv=int(x);
            } else if(!std::strcmp(key,"w2_had64")) {
                require(pre_load && (!x || (r.opt.use_e1_moe && r.opt.e1_hadamard)),"invalid W2 Had64");
                r.w2_had64=x!=0;
            } else if(!std::strcmp(key,"think_relaxed_delta")) {
                require(x==0 || e.strict_set,"set strict bitset first"); r.think_relaxed_delta=float(x);
            } else if(!std::strcmp(key,"relaxed_delta")) {
                require(x==0 || e.strict_set,"set strict bitset first"); r.opt.relaxed_delta=float(x);
            } else if(!std::strcmp(key,"relaxed_margin") || !std::strcmp(key,"accept_margin")) {
                require(x==0 || (!r.opt.target_head_w4 && !r.target_fp8),"relaxed_margin requires BF16 target head");
                r.opt.relaxed_margin=float(x);
            } else if(!std::strcmp(key,"top_p_route") && x<=1) {
                r.opt.top_p_route=float(x);
            } else if(!std::strcmp(key,"router_w_thresh")) {
                r.router_w_thresh=float(x);
            } else if(!std::strcmp(key,"router_k_min") && (x==4 || x==5)) {
                r.router_k_min=int(x);
            } else if(!std::strcmp(key,"c335_mode") && (x==0 || x==1 || x==2)) {
                r.c335_mode=int(x);
            } else if(!std::strcmp(key,"router_top_k") && x>=4 && x<=8 && x==int(x)) {
                r.comm.top_k=int(x);
            } else if(!std::strcmp(key,"batch_expert_cap") && b2::valid(x)) {
                r.batch_expert_cap=int(x);
            } else if(!std::strcmp(key,"per_req_expert_cap") && (x==0 || x==14 || x==16 || x==24)) {
                r.per_req_expert_cap=int(x);
            } else if(!std::strcmp(key,"batch_expert_protect_top1") && (x==0 || x==1)) {
                r.protect_top1=bool(x);
            } else if(!std::strcmp(key,"w13_w2") && (x==0 || x==1)) {
                require(pre_load,"set w13_w2 before loading weights");
                r.w13_w2=bool(x);
            } else if(!std::strcmp(key,"w2_down_start") || !std::strcmp(key,"w2_down_stop")) {
                require(pre_load && x<=81 && x==int(x),"invalid 2-bit down boundary");
                (!std::strcmp(key,"w2_down_start") ? r.w2_down_start : r.w2_down_stop)=int(x);
            } else if(!std::strcmp(key,"dense_qo_hyb")) {
                require(pre_load && (x==1 || x==2),"invalid dense KV mode");
                r.dense.hyb=int(x);
            } else if(!std::strcmp(key,"dense_qo_cold80") && pre_load) {
                r.dense.cold80=x!=0;
            } else if(!std::strcmp(key,"dense_qo_cold85") && pre_load) {
                r.dense.cold85=x!=0;
            } else if(!std::strcmp(key,"dense_qo_gptq") && pre_load) {
                r.dense.gptq=x!=0;
            } else if(!std::strcmp(key,"moe_bd") && pre_load) {
                r.dense.moe_bd=x!=0;
            } else if(!std::strcmp(key,"hot_layers")) {
                require(pre_load && (x==0 || x==2 || x==7),"hot_layers must be 0, 2 or 7 before load");
                r.hot_layers=int(x); sync_layer_flags(r);
            } else if(!std::strcmp(key,"use_e1_moe")) {
                require(pre_load,"use_e1_moe must be set before checkpoint load");
                r.opt.use_e1_moe=x!=0; sync_layer_flags(r);
            } else if(!std::strcmp(key,"e1_hadamard")) {
                require(pre_load,"e1_hadamard must be set before checkpoint load");
                r.opt.e1_hadamard=x!=0;
            } else if(!std::strcmp(key,"target_head_w4")) {
                require(pre_load,"target_head_w4 must be set before checkpoint load");
                require(x==0 || (!r.target_fp8 && r.opt.relaxed_margin==0.f),"target_head_w4 incompatible with relaxed_margin");
                r.opt.target_head_w4=x!=0;
            } else if(!std::strcmp(key,"use_w22_post")) {
                r.use_w22_post=x!=0;
            } else if(!std::strcmp(key,"fuse_w2_scatter") && (x==0 || x==1)) {
                r.fuse_w2_scatter=x!=0;
            } else if(!std::strcmp(key,"use_nvls")) {
                r.opt.use_nvls=r.comm.use_nvls=x!=0;
            } else if(!std::strcmp(key,"nvls_wire") && x>=0 && x<=3 && x==int(x)) {
                r.opt.nvls_wire=r.comm.nvls_wire=int(x);
            } else if(!std::strcmp(key,"use_e3_head")) {
                require(x!=0 || !r.opt.target_head_w4,"target_head_w4 requires use_e3_head=1");
                r.opt.use_e3_head=x!=0;
            } else throw std::runtime_error("unsupported knob");
        }
    });
}
extern "C" int apex_bind_host_rings(void* h,int32_t** ring,volatile int32_t** counts,
                                  volatile uint32_t** stop,int* slots,int* stride) {
    return invoke(h,[&](Engine& e){
        require(ring && counts && stop && slots && stride && e.phase==2,"invalid ring binding");
        *slots=e.c.max_batch; *stride=e.c.max_ctx;
        if(!e.host) {
            check(cudaHostAlloc((void**)&e.host,4*(32+(*slots)*(*stride)),cudaHostAllocMapped|cudaHostAllocPortable));
            std::memset(e.host,0,4*32);
        }
        *counts=e.host;*stop=(unsigned*)(e.host+16);*ring=e.host+32;
    });
}
struct Prompt { int slot,n,limit; const int* ids; bool fresh=false; };
static int prompt_phase(const int* ids,int n) {
    while(n) {
        int id=ids[--n];
        if(id==24 || id==25) return id==25;
    }
    return 0;
}
static void admit(Engine& e,Prompt p) {
    require((e.phase==2 || e.phase==3) && unsigned(p.slot)<unsigned(e.c.max_batch) && !(e.busy>>p.slot&1),
            "invalid or occupied slot");
    require(p.ids && p.n>0 && p.n<=e.c.max_ctx && p.limit>0 && p.limit<=e.c.max_ctx-p.n,
            "prompt and budget exceed capacity");
    for(int j=0;j<p.n;j++) require(unsigned(p.ids[j])<V,"token outside vocabulary");
    e.phase=-2;
    p.fresh=!e.busy;
    e.ctrl->positions[p.slot]=p.n;
    if(e.host) e.host[p.slot]=e.host[16+p.slot]=0;
    each(&e,[](Rank& r,void* ptr){
        auto a=*(Prompt*)ptr;
        Row z{};z.limit=a.limit;z.base=a.n;
        z.closed=prompt_phase(a.ids,a.n);
        if(a.fresh) check(cudaMemsetAsync(r.run,0,sizeof(Run),r.st));
        check(cudaMemcpyAsync(r.run->row+a.slot,&z,sizeof(z),cudaMemcpyHostToDevice,r.st));
        check(cudaMemcpyAsync(r.prompt,a.ids,a.n*sizeof(int),cudaMemcpyHostToDevice,r.st));
        for(int start=0;start<a.n;start+=r.tile_max) {
            int valid=std::min(r.tile_max,a.n-start);
            check(run_prefill(r,a.slot,start,valid,a.n));
        }
        check(cudaStreamSynchronize(r.st));
    },&p);
    e.limit[p.slot]=p.limit;e.busy|=1<<p.slot;
    e.phase=3;
}
extern "C" int apex_prefill(void* h,int b,const int32_t* ids,const int32_t* lengths,const int32_t* limits) {
    return invoke(h,[&](Engine& e){
        require(e.phase==2 && b>=1 && b<=e.c.max_batch && ids && lengths && limits,"invalid prefill");
        for(int i=0;i<b;i++) {admit(e,{i,lengths[i],limits[i],ids});ids+=lengths[i];}
    });
}
extern "C" int apex_prefill_tokens(void* h,int slot,const int32_t* ids,int length,int limit) {
    return invoke(h,[&](Engine& e){ admit(e,{slot,length,limit,ids}); });
}
extern "C" int apex_release_slot(void* h,int slot) {
    return invoke(h,[&](Engine& e){
        require(e.phase==3 && unsigned(slot)<unsigned(e.c.max_batch) && (e.busy>>slot&1),"invalid slot");
        e.busy&=~(1<<slot);
        if(!e.busy) e.phase=2;
    });
}
extern "C" int apex_synchronize(void* h) {
    return invoke(h,[](Engine& e){
        each(&e,[](Rank& r,void*){check(cudaStreamSynchronize(r.st));},nullptr);
    });
}
extern "C" int apex_last_steps(void* h) {
    if(!h) return -1;
    auto& e=*(Engine*)h;
    std::lock_guard guard(e.call);
    return e.ctrl->positions[2];
}
struct Output { int b,stride,steps,live,*counts,*ring; Control* ctrl; unsigned* stop; bool bound; };
template<class A> static A* mapped(A* p) {
    void* dev=nullptr;
    check(cudaHostGetDevicePointer(&dev,p,0));
    return (A*)dev;
}
extern "C" int apex_run_decode_while(void* h,int b,int steps,volatile int32_t* counts,
                                      int32_t* ring,volatile uint32_t* stop) {
    return invoke(h,[&](Engine& e){
        require(e.phase==3 && b>0 && b<=e.c.max_batch && e.busy && !(e.busy>>b) && steps>0 && counts && ring && stop,
                "run requires prefill and mapped buffers");
        bool bound=e.host && counts==e.host && ring==e.host+32 && stop==(unsigned*)(e.host+16);
        int stride=bound?e.c.max_ctx:*std::max_element(e.limit,e.limit+b);
        Output out{e.busy==1?1:b,stride,steps,e.busy,const_cast<int*>(counts),ring,e.ctrl,const_cast<unsigned*>(stop),bound};
        each(&e,[](Rank& r,void* p){
            auto& o=*(Output*)p;
            Run z{};
            z.stride=o.stride;z.max_steps=o.steps;z.live=o.live;
            if(!r.r) z.ctrl=mapped(o.ctrl);
            if(!r.r) {
                z.counts=mapped(o.counts);
                z.ring=o.bound?z.counts+32:mapped(o.ring);
                z.stop=o.bound?(unsigned*)(z.counts+16):mapped(o.stop);
                z.yield=o.bound?z.stop+r.c.max_batch:nullptr;
            }
            constexpr auto off=offsetof(Run,counts);
            check(cudaMemcpyAsync((char*)r.run+off,(char*)&z+off,offsetof(Run,start)-off,
                                  cudaMemcpyHostToDevice,r.st));
            check(cudaStreamSynchronize(r.st));
        },&out);
        bool fast=e.rank[0].short_ctx && e.c.max_q<=16;
        for(int i=0;i<out.b;i++) if(e.busy>>i&1)
            fast=fast && fits_short(e.ctrl->positions[i],e.c.max_q);
        int graph=graph_id(out.b,T,fast);
        e.phase=-2;
        each(&e,[](Rank& r,void* p){
            check(cudaGraphLaunch(r.graph[*(int*)p],r.st));
            check(cudaStreamSynchronize(r.st));
        },&graph);
        e.phase=3;
    });
}
}
