#include "apex_rt.h"
#include "tp_moe_w2_v2.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cstdlib>
#include <cstdio>
#include <charconv>
#include <condition_variable>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <stdexcept>
#include <memory>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <atomic>
namespace apex::rt {
namespace {
using namespace std;
using Shape=vector<int64_t>;
constexpr size_t chunk=48<<20, max_header=8<<20;
void need(bool ok,const string& msg="invalid safetensors") {
    if(!ok) throw runtime_error(msg);
}
struct File {
    int fd;
    explicit File(string s):fd(open(s.c_str(),O_RDONLY|O_CLOEXEC)) {}
    ~File(){ if(fd>=0) close(fd); }
    uint64_t size() const {
        struct stat s;
        need(fd>=0 && fstat(fd,&s)==0 && s.st_size>0,"missing or empty checkpoint file");
        return s.st_size;
    }
};
bool read_all(int fd,void* dst,size_t n,uint64_t off) {
    auto p=(char*)dst;
    while(n) {
        auto k=pread(fd,p,n,off);
        if(k<0 && errno==EINTR) continue;
        if(k<=0) return false;
        p+=k; off+=k; n-=k;
    }
    return true;
}
string json_bytes(int fd,uint64_t off,size_t n) {
    need(n>0 && n<=max_header);
    string s(n,0);
    need(read_all(fd,s.data(),n,off));
    return s;
}
struct Json {
    const string& s; size_t i=0;
    char peek() {
        i=s.find_first_not_of(" \t\n\r",i);
        need(i<s.size()); return s[i];
    }
    bool take_c(char c) { if(peek()!=c) return false; i++; return true; }
    void req(char c) { need(take_c(c)); }
    string str() {
        req('"'); size_t start=i;
        while(i<s.size() && s[i]!='"') {
            need((unsigned char)s[i]>=32);
            if(s[i]=='\\') ++i;
            ++i;
        }
        need(i<s.size()); return s.substr(start,i++-start);
    }
    int64_t num() {
        int64_t v=0; peek();
        auto r=from_chars(s.data()+i,s.data()+s.size(),v);
        need(r.ec==errc{} && v>=0);
        i=r.ptr-s.data(); return v;
    }
    Shape shape() {
        Shape a; req('[');
        if(!take_c(']')) {
            do { need(a.size()<4); a.push_back(num()); } while(take_c(','));
            req(']');
        }
        return a;
    }
    template<class F> void object(F f) {
        req('{');
        if(!take_c('}')) {
            do { auto name=str(); req(':'); f(name); } while(take_c(','));
            req('}');
        }
    }
    void skip(int depth=0) {
        need(depth<16);
        if(peek()=='{') object([&](const string&){skip(depth+1);});
        else if(peek()=='"') str();
        else if(take_c('[')) {
            if(!take_c(']')) { do skip(depth+1); while(take_c(',')); req(']'); }
        } else {
            auto end=s.find_first_of(",]} \t\n\r",i);
            need(end!=i && end!=string::npos); i=end;
        }
    }
    void end(){ need(s.find_first_not_of(" \t\n\r",i)==string::npos); }
};
extern "C" int e9_fwht(const __nv_bfloat16*,__nv_bfloat16*,int,int,int,cudaStream_t);
enum Kind { AN,AO,FN,FO,QN,KN,SINK,Q,K,VAL,O,ROUTE,FC,DOWN,GATE,UP,EMB,HEAD,NORM,EN,HN,EH,AUX };
enum Split { REPL,ROWS,COLS,HALVES };
struct Item {
    int layer; Kind kind; Shape shape; Split split;
    size_t bytes() const {
        size_t b=2;
        for(auto n:shape) b*=n;
        return b;
    }
};
using Keys=map<string,Item>;
Keys inventory(bool draft) {
    Keys keys;
    int l=draft?L:0;
    auto add=[&](string name,Kind k,Shape a,Split split=REPL) {
        keys.emplace(name,Item{l,k,a,draft && k==HEAD?REPL:split});
    };
    add(draft?"embed_tokens.weight":"model.embed_tokens.weight",EMB,{V,H});
    add("lm_head.weight",HEAD,{V,H},ROWS);
    add(draft?"mtp.final_layernorm.weight":"model.norm.weight",NORM,{H});
    if(draft) {
        add("mtp.enorm.weight",EN,{H}); add("mtp.hnorm.weight",HN,{H});
        add("mtp.eh_proj.weight",EH,{H,2*H});
    }
    for(;l<(draft?L+1:L);l++) {
        string p=draft?"mtp.mtp_model_layer.":"model.layers."+to_string(l)+".";
        add(p+"attention_norm.weight",AN,{H});
        add(p+"attn_out_norm.weight",AO,{H});
        add(p+"feed_forward_norm.weight",FN,{H});
        if(l==0 || draft) add(p+"ffn_out_norm.weight",FO,{H});
        auto a=p+"self_attn.";
        add(a+"q_norm.weight",QN,{128}); add(a+"k_norm.weight",KN,{128});
        add(a+"sink_k",SINK,{8,128},ROWS);
        add(a+"q_proj.weight",Q,{6144,H},ROWS);
        add(a+"k_proj.weight",K,{1024,H},ROWS);
        add(a+"v_proj.weight",VAL,{1024,H},ROWS);
        add(a+"o_proj.weight",O,{H,6144},COLS);
        p+="mlp.";
        if(!l) {
            add(p+"gate_proj.weight",GATE,{12288,H},ROWS);
            add(p+"up_proj.weight",UP,{12288,H},ROWS);
            add(p+"down_proj.weight",DOWN,{H,12288},COLS);
        } else {
            add(p+"router.weight",ROUTE,{E,H});
            add(p+"experts.fc",FC,{E,3072,H},HALVES);
            add(p+"experts.proj",DOWN,{E,H,1536},COLS);
        }
    }
    return keys;
}
void scale_hnorm(U* p,size_t n,float scale) {
    if(scale==1.f) return;
    for(size_t i=0;i<n;i++) {
        float x=bit_cast<float>(uint32_t(p[i])<<16)*scale;
        uint32_t u=bit_cast<uint32_t>(x);
        p[i]=U((u+0x7fffu+((u>>16)&1))>>16);
    }
}
struct Reader {
    static constexpr int P=8;
    U* buf[2]{};
    int fd=-1; size_t n=0; uint64_t offset=0; U* dst=nullptr;
    atomic<bool> bad{false};
    barrier<> start{P+1},end{P+1};
    vector<thread> pool;
    bool busy=false;
    Reader() {
        try {
            for(auto& b:buf) check(cudaHostAlloc((void**)&b,chunk,cudaHostAllocPortable));
            pool.reserve(P);
            for(int k=0;k<P;k++) pool.emplace_back([this,k]{
                for(;;) {
                    start.arrive_and_wait();
                    if(fd<0) return;
                    size_t lo=n*k/P,hi=n*(k+1)/P;
                    auto out=(char*)dst+lo;
                    if(!read_all(fd,out,hi-lo,offset+lo)) bad=true;
                    end.arrive_and_wait();
                }
            });
        } catch(...) { close_pool(); throw; }
    }
    void launch(int f,int idx,uint64_t off,size_t len) {
        fd=f; dst=buf[idx]; offset=off; n=len; busy=true;
        start.arrive_and_wait();
    }
    void wait() { end.arrive_and_wait(); busy=false; need(!bad,"short file read"); }
    void close_pool() {
        if(busy) end.arrive_and_wait();
        fd=-1;
        for(int i=int(pool.size());i<P;i++) start.arrive_and_drop();
        start.arrive_and_wait();
        for(auto& t:pool) t.join();
        for(auto b:buf) if(b) cudaFreeHost(b);
    }
    ~Reader(){close_pool();}
};
constexpr size_t BD_HOST_FLOOR=512ull<<30, BD_HOST_RESERVE=64ull<<30;
size_t bd_host_meminfo(const char* path) {
    size_t kb=0; char line[256];
    if(FILE* f=fopen(path,"r")) {
        while(fgets(line,sizeof line,f))
            if(!strncmp(line,"MemAvailable:",13)) { kb=strtoull(line+13,nullptr,10); break; }
        fclose(f);
    }
    return kb<<10;
}
size_t bd_system_avail() {
    if(size_t m=bd_host_meminfo("/proc/meminfo")) return m;
#ifdef _SC_AVPHYS_PAGES
    long pg=sysconf(_SC_AVPHYS_PAGES),sz=sysconf(_SC_PAGESIZE);
    if(pg>0 && sz>0) return size_t(pg)*size_t(sz);
#endif
    return 0;
}
size_t bd_host_need(int world,bool down) {
    size_t il=1536/world;
    return size_t(L-1)*(size_t(E)*2*il*H+(down?size_t(E)*H*il:0))*sizeof(U)*size_t(world);
}
bool bd_host_fits(size_t need,size_t avail) { return need && avail>=BD_HOST_FLOOR && need<=avail-BD_HOST_RESERVE; }
bool bd_host_enabled() { const char* v=getenv("IQ1_BD_HOST_CACHE"); return !v || !*v || !strcmp(v,"1"); }
size_t bd_limit(size_t avail,const char* limit,const char* usage) {
    unsigned long long cap=0,used=0;
    FILE* f=fopen(limit,"r");
    if(!f) return avail;
    int rc=fscanf(f,"%llu",&cap);
    fclose(f);
    if(rc!=1) return avail;
    f=fopen(usage,"r");
    if(!f) return 0;
    rc=fscanf(f,"%llu",&used);
    fclose(f);
    if(rc!=1 || used>=cap) return 0;
    return avail<cap-used?avail:cap-used;
}
bool bd_all_nodes(const char* online,const char* status) {
    char nodes[512]{},line[1024],allowed[512]{};
    FILE* f=fopen(online,"r");
    if(!f) return true;
    int n=fscanf(f,"%511s",nodes);
    fclose(f);
    f=fopen(status,"r");
    if(!f) return false;
    while(fgets(line,sizeof line,f))
        if(sscanf(line,"Mems_allowed_list: %511s",allowed)==1) break;
    fclose(f);
    return n==1 && !strcmp(nodes,allowed);
}
size_t bd_host_avail() {
    if(!bd_all_nodes("/sys/devices/system/node/online","/proc/self/status")) return 0;
    size_t m=bd_system_avail();
    m=bd_limit(m,"/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current");
    return bd_limit(m,"/sys/fs/cgroup/memory/memory.limit_in_bytes","/sys/fs/cgroup/memory/memory.usage_in_bytes");
}
bool selected(const Rank& r,int l,int op){
    return r.dense.moe_bd && l>0 && l<L && !r.w[l].moe_is_fp8 && !r.skip_moe[l] && !r.opt.skip_layer_mask[l]
           && (op==4 || (op==5 && r.bd.down && !r.two_bit(l,true)));
}
bool calibrate_qo(const Rank& r,int l) {
    return r.dense.gptq && r.dense.enabled(l) && !r.opt.skip_layer_mask[l];
}
constexpr int bd_op[]={4,5,0,3};
bool bd_selected(const Rank& r,int l,int k) {
    return k<2 ? selected(r,l,bd_op[k]) : calibrate_qo(r,l);
}
static void bd_free_host(Rank& r) {
    for(auto& layer:r.bd.host_src) for(auto& p:layer) if(p) { free(p); p=nullptr; }
    r.bd.host_cache=false;
}
void bd_drop_cache(Engine* a) {
    for(int i=0;i<4;++i) bd_free_host(get(a,i));
}
void bd_prepare_cache(Engine* a) {
    auto& first=get(a,0);
    if(!first.bd.armed || first.c.world!=4 || !first.dense.moe_bd ||
       !first.cache_w13_ram || !bd_host_enabled()) return;
    size_t want=bd_host_need(4,first.bd.down),have=bd_host_avail();
    for(int l=0;l<L;l++) if(calibrate_qo(first,l))
        want+=size_t(2)*6144*H*sizeof(U);
    bool fits=bd_host_fits(want,have);
    printf("bd host cache %s need_gib %.1f avail_gib %.1f\n",fits?"on":"off",
           want/1073741824.,have/1073741824.); fflush(stdout);
    for(int i=0;i<4;i++) get(a,i).bd.host_cache=fits;
}
struct Scatter {
    Item t;
    const U* src=nullptr;
    size_t off=0,len=0;
    U* dst[16]{};
    void copy(Rank& r,bool other) {
        const bool d=t.layer==L;
        auto& w=d?r.d.w:r.w[t.layer];
        int world=r.c.world,rank=r.r;
        int cols=t.kind==AUX?1:t.shape.back(),width=t.split==COLS?cols/world:cols;
        size_t rows=t.bytes()/2/cols, local=t.split==ROWS||t.split==HALVES?rows/world:rows;
        auto& p=dst[r.r+8*other];
        bool temp=(!d && t.kind>=Q && t.kind<=O) || (t.layer && (t.kind==FC || t.kind==DOWN)) ||
                  (t.kind==HEAD && (d || r.opt.target_head_w4 || r.target_fp8));
        int k=t.kind==FC?0:t.kind==DOWN?1:t.kind==Q?2:t.kind==O?3:-1;
        U** hs=!other && !d && k>=0 && world==4 && r.bd.host_cache && !r.bd.repack &&
               bd_selected(r,t.layer,k) ? &r.bd.host_src[t.layer][k] : nullptr;
        if(!off) {
            if(hs) {
                need(!*hs,"duplicate GPTQ host shard");
                *hs=(U*)aligned_alloc(4096,(local*width*sizeof(U)+4095)&~size_t(4095));
                if(!*hs) r.bd.host_cache=false;
            }
            if(temp) {
                check(cudaMallocAsync((void**)&p,local*width*2,r.st));
                r.staging=p;
            }
            else if(d && t.kind>=Q && t.kind<=VAL) {
                if(!w.w_qkv) w.w_qkv=take<U>(r,8192*H/world);
                p=(U*)w.w_qkv+(t.kind==Q?0:t.kind==K?6144:7168)*H/world;
            }
            else if(t.kind==GATE || t.kind==UP) {
                if(!w.w13_packed) w.w13_packed=take<U>(r,2*local*width);
                p=(U*)w.w13_packed+(t.kind==UP?local*width:0);
            } else p=take<U>(r,local*width);
        }
        size_t begin=off/2/cols, end=(off+len)/2/cols;
        U* h=hs?*hs:nullptr;
        if(t.split==COLS) {
            check(cudaMemcpy2DAsync(p+begin*width,width*2,src+rank*width,cols*2,width*2,
                                    end-begin,cudaMemcpyHostToDevice,r.st));
            if(h) for(size_t y=begin;y<end;y++)
                memcpy(h+y*size_t(width),src+(y-begin)*size_t(cols)+rank*width,size_t(width)*2);
        } else {
            size_t span=t.split==HALVES?1536:rows;
            size_t step=t.split==REPL?span:span/world;
            for(size_t b=begin/span*span;b<end;b+=span) {
                size_t base=b+(t.split==REPL?0:rank*step);
                size_t lo=max(begin,base),hi=min(end,base+step);
                if(lo<hi) {
                    check(cudaMemcpyAsync(p+(b/span*step+lo-base)*cols,src+(lo-begin)*cols,
                                          (hi-lo)*cols*2,cudaMemcpyHostToDevice,r.st));
                    if(h) memcpy(h+(b/span*step+lo-base)*cols,src+(lo-begin)*cols,(hi-lo)*cols*2);
                }
            }
        }
        if(off+len==t.bytes()) {
            switch(t.kind) {
            case AN:w.attn_norm=p;break; case AO:w.attn_out_norm=p;break;
            case FN:w.ffn_norm=p;break; case FO:w.ffn_out_norm=p;break;
            case QN:w.q_norm=p;break; case KN:w.k_norm=p;break; case SINK:w.sink_k=p;break;
            case ROUTE:
                if(!d && w.moe_is_e1 && r.opt.e1_hadamard)
                    check(e9_fwht((__nv_bfloat16*)p,(__nv_bfloat16*)p,E,H,128,r.st));
                w.w_router=p;break;
            case EMB:(d?r.d.embed:r.embed)=p;break;
            case NORM:(d?r.d.norm:r.norm)=p;break;
            case AUX:r.d.aux=p;break;case EN:r.d.en=p;break;case HN:r.d.hn=p;break;case EH:r.d.eh=p;break;
            case HEAD:
                if(d) check(draft_pack(r,p));
                else if(r.opt.target_head_w4 || r.target_fp8) check(pack_target_head_w4(r,p,int(local)));
                else r.head=p;
                break;
            case DOWN:
                if(!t.layer) { w.w2_packed=p;break; }
                [[fallthrough]];
            case FC:case O:case Q:case K:case VAL:{
                int op=t.kind==FC?4:t.kind==DOWN?5:int(t.kind)-Q;
                if(d && op<4) {
                    if(op==3) w.w_o=p;
                } else check(pack_weight(r,t.layer,op,p,int(local),width,world));
                break;
            }
            default:break;
            }
            if(temp) {
                int op=t.kind==FC?4:t.kind==DOWN?5:0;
                if(world==8 && r.bd.armed && selected(r,t.layer,op))
                    r.bd.src[t.layer][op-4]=p;
                else if(world==8 && r.bd.armed && (t.kind==Q || t.kind==O) && calibrate_qo(r,t.layer))
                    r.bd.qo_src[t.layer][t.kind==O]=p;
                else check(cudaFreeAsync(p,r.st));
                r.staging=nullptr;
            }
        }
        check(cudaStreamSynchronize(r.st));
    }
};
void stream(Reader& io,Engine* a,Engine* b,const string& dir,bool d) {
    auto keys=inventory(d);
    bool extra=false;
    map<string,string> files;
    set<string> shards;
    {
        File f(dir+"/model.safetensors.index.json");
        if(f.fd<0) {
            need(errno==ENOENT,"cannot open checkpoint index");
            shards.insert("model.safetensors");
        } else {
            auto s=json_bytes(f.fd,0,f.size()); Json j{s};
            j.object([&](const string& k){
                if(k!="weight_map") { j.skip(); return; }
                j.object([&](const string& name){
                    string path=j.str();
                    need((keys.count(name) || d) && !path.empty() && path.front()!='/' &&
                        path.find("..")==string::npos && path.find('\\')==string::npos &&
                        files.emplace(name,path).second,"invalid weight map");
                    shards.insert(path);
                });
            });
            j.end(); need(files.size()==keys.size() || (d && files.size()==keys.size()+1),"incomplete weight map");
        }
    }
    struct Pending { string file; uint64_t offset; Item t; };
    vector<Pending> later;
    bool ready[L]{};
    auto transfer=[&](int fd,uint64_t at,const Item& t){
        Scatter x{t};
        auto total=t.bytes();
        need(t.kind==AUX || chunk%(2*t.shape.back())==0);
        auto& r=get(a,0);
        if(!d && !r.bd.repack && (t.kind==FC || t.kind==DOWN || t.kind==Q || t.kind==O) &&
           r.c.world==4 && r.bd.host_cache && bd_system_avail()<BD_HOST_RESERVE+total)
            bd_drop_cache(a);
        auto launch=[&](int i,size_t n){ io.launch(fd,i,at+n,min(chunk,total-n)); };
        launch(0,0);
        for(size_t n=0;n<total;n+=chunk) {
            int i=(n/chunk)&1;
            io.wait();
            if(n+chunk<total) launch(1-i,n+chunk);
            x.src=io.buf[i]; x.off=n;x.len=min(chunk,total-n);
            if(t.kind==HN) scale_hnorm(io.buf[i],x.len/2,r.mtp_hnorm_scale);
            bool check_cache=!n && r.bd.host_cache;
            each(a,[](Rank& r,void* arg){((Scatter*)arg)->copy(r,false);},&x);
            if(check_cache) for(int j=0;j<4;j++) if(!get(a,j).bd.host_cache) {
                bd_drop_cache(a);
                break;
            }
            if(b) each(b,[](Rank& r,void* arg){((Scatter*)arg)->copy(r,true);},&x);
        }
    };
    for(auto& file:shards) {
        File f(dir+"/"+file); auto size=f.size();
        uint64_t h=0; need(read_all(f.fd,&h,8,0) && h<=max_header && h+8<=size);
        auto s=json_bytes(f.fd,8,h); Json j{s};
        map<uint64_t,Item> layout;
        j.object([&](const string& name) {
            if(name=="__metadata__") {j.skip();return;}
            auto it=keys.find(name);
            need(files.empty() || files.at(name)==file,"wrong shard "+name);
            Shape shape,range; string dtype;
            j.object([&](const string& k){
                if(k=="dtype") dtype=j.str();
                else if(k=="shape") shape=j.shape();
                else if(k=="data_offsets") range=j.shape();
                else j.skip();
            });
            if(it==keys.end()) {
                need(d && !extra && name=="target_final_norm.weight" && shape==Shape{H},
                     "unknown/duplicate tensor "+name);
                extra=true;
                it=keys.emplace(name,Item{L,AUX,shape,REPL}).first;
            }
            auto& t=it->second;
            need(dtype=="BF16" && shape==t.shape && range.size()==2 && range[1]>=range[0] &&
                uint64_t(range[1]-range[0])==t.bytes() && layout.emplace(range[0],t).second,
                "invalid BF16 tensor "+name);
            keys.erase(it);
        });
        j.end();
        uint64_t at=0;
        for(auto& [off,t]:layout) {
            need(off==at && t.bytes()<=size-8-h-at,"invalid payload range");
            at+=t.bytes();
        }
        need(at==size-8-h,"trailing checkpoint data");
        for(auto& [off,t]:layout) {
            if(!d && get(a,0).bd.repack &&
               !((t.kind==Q || t.kind==O) && calibrate_qo(get(a,0),t.layer)) &&
               !selected(get(a,0),t.layer,t.kind==FC?4:t.kind==DOWN?5:0)) continue;
            if(!d && !get(a,0).bd.repack && t.layer && t.kind==DOWN && !ready[t.layer] &&
               (get(a,0).w[t.layer].moe_is_e1 || (b && get(b,0).w[t.layer].moe_is_e1))) {
                later.push_back({file,8+h+off,t});
                continue;
            }
            transfer(f.fd,8+h+off,t);
            if(!d && t.kind==FC) ready[t.layer]=true;
        }
    }
    need(keys.empty(),"missing checkpoint tensors");
    for(auto& z:later) {
        File f(dir+"/"+z.file);
        need(ready[z.t.layer] && f.size()>=z.offset+z.t.bytes(),"missing FC or short W2");
        transfer(f.fd,z.offset,z.t);
    }
}
}
struct Loaded {
    Engine* owner=nullptr;
    std::string model,mtp;
    std::vector<int> ids;
};
static Loaded last;
static std::mutex load_mu;
void forget_checkpoint(Engine* e) {
    std::lock_guard guard(load_mu);
    if(last.owner==e) last=Loaded{};
}
static bool can_clone(Engine* dst,const char* model,const std::string& mtp,const int* ids) {
    if(!last.owner || last.model!=model || last.mtp!=mtp || state(last.owner)<1) return false;
    auto& ar=get(last.owner,0); auto& br=get(dst,0);
    auto& a=ar.c; auto& b=br.c;
    if(b.world!=4 || a.world!=4 || a.quant!=b.quant || a.mtp_head!=b.mtp_head ||
       a.ffn_out_scale!=b.ffn_out_scale ||
       ar.mtp_hnorm_scale!=br.mtp_hnorm_scale || ar.dense!=br.dense || ar.hot_layers!=br.hot_layers || !ar.same_bits(br) || ar.opt.use_e1_moe!=br.opt.use_e1_moe ||
       ar.opt.e1_hadamard!=br.opt.e1_hadamard || ar.w2_had64!=br.w2_had64 ||
       ar.target_fp8!=br.target_fp8 || ar.opt.target_head_w4!=br.opt.target_head_w4) return false;
    if(draft_vocab(b.mtp_head)!=V &&
       (!ids || last.ids.size()!=size_t(draft_vocab(b.mtp_head)) || !std::equal(last.ids.begin(),last.ids.end(),ids))) return false;
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) if(a.gpu_ids[i]==b.gpu_ids[j]) return false;
    for(int i=0;i<4;++i) {
        int ok=0;check(cudaDeviceCanAccessPeer(&ok,b.gpu_ids[i],a.gpu_ids[i]));
        if(!ok) return false;
    }
    return true;
}
extern "C" int apex_load_checkpoint(void* ha,void* hb,const char* model,const char* mtp,
                                     const int32_t* ids) {
    std::lock_guard guard(load_mu);
    auto a=(Engine*)ha,b=(Engine*)hb;
    if(!a || a==b || !model || state(a)!=0 || (b && state(b)!=0))
        return fail("invalid loader arguments or already loaded");
    for(auto e:{a,b}) if(e) {
        auto& r=get(e,0);
        if(r.w13_w2 && (r.c.quant!=QuantMode::W4_HYBRID_HOT7 || !r.opt.use_e1_moe ||
                        !r.opt.e1_hadamard || r.w2_had64))
            return fail("2-bit gate/up requires E1 w4_hot7 with Had128 and no W2 Had64");
        int lo=r.w2_down_start,hi=r.w2_down_stop;
        if((lo || hi) && (!r.w13_w2 || lo<1 || hi<=lo || hi>81 || hi-lo>40))
            return fail("invalid 2-bit down range");
    }
    const int vocab=draft_vocab(get(a,0).c.mtp_head);
    const bool need_short=vocab!=V;
    if(b && draft_vocab(get(b,0).c.mtp_head)!=vocab) return fail("replica draft size mismatch");
    if(need_short && !ids) return fail("missing draft shortlist");
    if(b) {
        auto& x=get(a,0).c; auto& y=get(b,0).c;
        if(get(a,0).mtp_hnorm_scale!=get(b,0).mtp_hnorm_scale) return fail("replica hnorm scale mismatch");
        if(x.world!=4 || y.world!=4) return fail("two replicas require TP4");
        for(int i=0;i<4;i++) for(int j=0;j<4;j++)
            if(x.gpu_ids[i]==y.gpu_ids[j]) return fail("overlapping replicas");
    }
    try {
        if(need_short) {
            vector<bool> seen(V);
            for(int i=0;i<vocab;i++) {
                need(unsigned(ids[i])<V && !seen[ids[i]],"invalid shortlist");
                seen[ids[i]]=true;
            }
        }
        const std::string path=mtp?std::string(mtp):std::string(model)+"/mtp";
        if(!b && can_clone(a,model,path,ids)) {
            state(a,-2);
            each(a,clone_weights,last.owner);
            state(a,1);
            return 0;
        }
        for(auto e:{a,b}) if(e) {
            state(e,-2);
            each(e,[](Rank& r,void* arg){
                int total=draft_vocab(r.c.mtp_head);
                if(total!=V) {
                    r.d.map=take<int>(r,total);
                    check(cudaMemcpy(r.d.map,arg,total*sizeof(int),cudaMemcpyHostToDevice));
                }
            },const_cast<int32_t*>(ids));
        }
        bd_prepare_cache(a);
        Reader io;
        stream(io,a,b,model,false);
        stream(io,a,b,path,true);
        if(!b && get(a,0).c.world==4) {
            last=Loaded{a,model,path,
                        need_short?std::vector<int>(ids,ids+vocab):std::vector<int>{}};
        }
        state(a,1); if(b) state(b,1);
        return 0;
    } catch(const std::exception& e) { return fail(e.what()); }
    catch(...) { return fail("checkpoint load failed"); }
}
}
namespace apex::rt {
extern "C" {
int apex_quant_bf16_fp8_128x128(const void*,void*,float*,int,int,int,float,cudaStream_t);
int apex_pack_moe_w13_bf16(const void*,const void*,void*,float*,const U*,int,int,int,int,cudaStream_t);
int apex_pack_moe_w2_bf16(const void*,void*,float*,const U*,int,int,int,int,float,cudaStream_t);
int apex_gptq_invert_blocks_f32(const float*,float*,int,int,float,cudaStream_t);
int apex_pack_moe_w13_gptq_bd128_bf16(const void*,const void*,void*,float*,const U*,const float*,int,int,int,int,cudaStream_t);
int apex_pack_moe_w2_gptq_bd64_bf16(const void*,void*,float*,const U*,const float*,int,int,int,int,float,cudaStream_t);
int apex_e9_scales(const void*,void*,int,int,int,int,cudaStream_t);
int apex_e9_bd(const void*,uint8_t*,const void*,const float*,int,int,int,cudaStream_t);
int e9_quant(const __nv_bfloat16*,void*,void*,int,int,int,int,int,int,int,cudaStream_t);
int e9_cx96_norms(const __nv_bfloat16*,float*,int,cudaStream_t);
int e9_cx96_w2(__nv_bfloat16*,uint8_t*,__nv_bfloat16*,const float*,int,int,cudaStream_t);
int e9_retile(const uint8_t*,const __nv_bfloat16*,uint32_t*,__nv_bfloat16*,int,int,int,int,int,cudaStream_t);
}
static int pack_qo(Rank& r,int l,int op,U* src,int rows,int cols) {
    auto& a=r.qo[l];
    size_t n=size_t(rows)*cols;
    if(op==0 || op==3) {
        bool o=op==3;
        auto& q=o?a.o:a.q;
        auto& s=o?a.so:a.sq;
        float* u=nullptr;
        if(r.bd.repack) {
            u=r.bd.dense_block(l,r.c.world,o);
            check(apex_dense_inverse(u,cols,r.st));
        } else {
            q=take<uint8_t>(r,n/2);
            s=take<U>(r,n/64);
        }
        return w4_pack_dense(rows,cols,0,src,u,q,s,r.st);
    }
    size_t offset=op==2?n:0;
    if(r.dense.hyb==1) {
        if(!a.kv) {
            a.kv=take<uint8_t>(r,2*n);
            a.skv=take<U>(r,2*n/64);
        }
        return w4_pack_fp8_g64(rows,cols,0,src,a.kv+offset,a.skv+offset/64,r.st);
    }
    if(!a.kv) a.kv=take<uint8_t>(r,4*n);
    return cudaMemcpyAsync(a.kv+2*offset,src,2*n,cudaMemcpyDeviceToDevice,r.st);
}
int pack_weight(Rank& r,int l,int op,U* src,int rows,int cols,int world) {
    bool d=l==L;
    auto& w=d?r.d.w:r.w[l];
    if(op<4) {
        if(r.dense.enabled(l)) {
            check(pack_qo(r,l,op,src,rows,cols));
            if(r.bd.repack) return 0;
        }
        const void** p=op==3?&w.w_o:&w.w_qkv;
        const float** s=op==3?&w.s_o:&w.s_qkv;
        size_t count=op==3?rows*cols:8192*H/world;
        if(!*p) { *p=take<uint8_t>(r,count); *s=take<float>(r,count/16384); }
        size_t off=(op==1?6144:op==2?7168:0)*H/world;
        return apex_quant_bf16_fp8_128x128(src,(uint8_t*)*p+off,(float*)*s+off/16384,
                                          rows,cols,cols,1,r.st);
    }
    int il=1536/world;
    bool again=r.bd.repack;
    auto u=again?r.bd.block(l,world)+(op==4?0:BD_IN):nullptr;
    if(again){
        check(apex_gptq_invert_blocks_f32(u,u,op==4?24:il/64,op==4?128:64,.01f,r.st));
        if(!w.moe_is_e1){
            if(op==4) return apex_pack_moe_w13_gptq_bd128_bf16(src,nullptr,(void*)w.w13_packed,
                (float*)w.s13,nullptr,u,E,il,1,1,r.st);
            auto v=r.bd.broadcast;
            size_t n=il*64;
            check(cudaMemcpyAsync(v,u,n*4,cudaMemcpyDeviceToDevice,r.st));
            for(int i=1;i<E;i*=2)
                check(cudaMemcpyAsync(v+i*n,v,i*n*4,cudaMemcpyDeviceToDevice,r.st));
            return apex_pack_moe_w2_gptq_bd64_bf16(src,(void*)w.w2_packed,(float*)w.s2,
                    nullptr,v,E,il,1,1,r.c.ffn_out_scale,r.st);
        }
    }
    if(d || w.moe_is_e1) {
        const bool fc=(op==4);
        if(rows!=E*(fc?2*il:H) || cols!=(fc?H:il)) return cudaErrorInvalidValue;
        size_t n=size_t(rows)*cols;
        const bool down2=r.two_bit(l,true);
        const bool cx=!d && !again && !down2;
        if(cx && fc) {
            auto* v=take<float>(r,size_t(E)*H*il/128);
            w.s2=v;
            check(e9_cx96_norms((const __nv_bfloat16*)src,v,il,r.st));
        }
        if(cx && !fc && !w.s2) return cudaErrorInvalidValue;
        if(r.two_bit(l,!fc)) {
            auto bf=(__nv_bfloat16*)src;
            if(!again) {
                if(!fc) check(e9_fwht(bf,bf,rows,cols,128,r.st));
                auto words=take<unsigned>(r,n/16);
                auto scales=take<__nv_bfloat16>(r,n/64);
                (fc?w.w13_packed:w.w2_packed)=words;
                (fc?w.s13:w.s2)=(const float*)scales;
                return f40_pack(E,il,fc,bf,words,scales,r.st);
            }
            if(!fc) return cudaErrorInvalidValue;
            check(e9_fwht(bf,bf,rows,H,128,r.st));
            uint8_t* q=nullptr;
            int rc=cudaMallocAsync((void**)&q,n/4+n/32,r.st);
            if(rc) return rc;
            auto sc=q+n/4;
            rc=apex_pack_moe_w13_w2g64_gptq_bd128_bf16(bf,nullptr,q,sc,nullptr,u,E,il,r.st);
            if(!rc) rc=apex_w2_retile(q,sc,(void*)w.w13_packed,(void*)w.s13,E,il,r.st);
            int rel=cudaFreeAsync(q,r.st);
            return rc?rc:rel;
        }
        auto words=again?(uint32_t*)(fc?w.w13_packed:w.w2_packed):take<uint32_t>(r,n/8);
        auto scales=(again || (cx && !fc))?(__nv_bfloat16*)(fc?w.s13:w.s2):take<__nv_bfloat16>(r,n/64);
        uint8_t* q=nullptr;
        int rc=cudaMallocAsync((void**)&q,n/2+n/32,r.st);
        if(rc) return rc;
        auto* s=reinterpret_cast<__nv_bfloat16*>(q+n/2);
        if(!d && (fc?r.opt.e1_hadamard:again && r.w2_had64) && !(again && world==8))
            rc=e9_fwht((__nv_bfloat16*)src,(__nv_bfloat16*)src,rows,cols,fc?128:64,r.st);
        if(!rc && again) rc=apex_e9_scales(scales,s,E,rows/E,cols,fc,r.st);
        if(!rc && cx && !fc) rc=e9_cx96_w2((__nv_bfloat16*)src,q,s,w.s2,il,r.w2_had64,r.st);
        else if(!rc && !again) rc=e9_quant(reinterpret_cast<const __nv_bfloat16*>(src),q,s,
                    E,rows/E,cols, 0, 64,0, 1,r.st);
        if(!rc && again) rc=apex_e9_bd(src,q,s,u,rows,cols,fc,r.st);
        if(!rc) rc=e9_retile(q,s,words,scales,E,rows/E,cols, 4,fc?1:0,r.st);
        int rel=cudaFreeAsync(q,r.st);
        if(rc || rel) return rc?rc:rel;
        if(fc) { w.w13_packed=words; w.s13=reinterpret_cast<const float*>(scales); }
        else   { w.w2_packed=words;  w.s2=reinterpret_cast<const float*>(scales); }
        return 0;
    }
    int fmt=w.moe_is_fp8?0:(r.c.quant==QuantMode::W3_LUT?3:1);
    size_t n=size_t(rows)*cols;
    auto p=take<uint8_t>(r,n*(fmt==0?8:fmt==3?3:4)/8);
    auto s=take<float>(r,n/(fmt==0?8192:op==4?128:64));
    if(op==4) {
        w.w13_packed=p; w.s13=s;
        return apex_pack_moe_w13_bf16(src,nullptr,p,s,nullptr,E,il,fmt,1,r.st);
    }
    w.w2_packed=p;w.s2=s;
    return apex_pack_moe_w2_bf16(src,p,s,nullptr,E,il,fmt,1,r.c.ffn_out_scale,r.st);
}
}
namespace apex::rt {
void bd_clear(Rank& r){
    if(r.bd.gram) cudaFree(r.bd.gram);
    if(r.bd.broadcast) cudaFree(r.bd.broadcast);
    for(auto& layer:r.bd.src) for(auto p:layer) if(p) cudaFree(p);
    for(auto& layer:r.bd.qo_src) for(auto p:layer) if(p) cudaFree(p);
    bd_free_host(r);
    r.bd=BD{};
}
static void bd_host_repack(Rank& r,void*){
    constexpr int il=1536/4;
    U* stage=nullptr; void* bounce[2]{}; cudaEvent_t ev[2]{}; bool live[2]{};
    auto release=[&]{
        for(int i=0;i<2;i++) { if(ev[i]) cudaEventDestroy(ev[i]); if(bounce[i]) cudaFreeHost(bounce[i]); }
        if(stage) cudaFreeAsync(stage,r.st);
    };
    try {
        check(cudaMallocAsync((void**)&stage,size_t(E)*2*il*H*sizeof(U),r.st));
        for(int i=0;i<2;i++) {
            check(cudaHostAlloc(&bounce[i],chunk,cudaHostAllocPortable));
            check(cudaEventCreateWithFlags(&ev[i],cudaEventDisableTiming));
        }
        for(int l=0;l<L;l++) for(int k=0;k<4;k++) if(bd_selected(r,l,k)) {
            U*& h=r.bd.host_src[l][k];
            need(h!=nullptr,"missing GPTQ host shard");
            int rows=k<2 ? E*(k?H:2*il) : (k==2?6144/4:H);
            int cols=k<2 ? (k?il:H) : (k==2?H:6144/4);
            size_t bytes=size_t(rows)*size_t(cols)*sizeof(U);
            for(size_t n=0,i=0;n<bytes;n+=chunk,i^=1) {
                size_t m=min(chunk,bytes-n);
                if(live[i]) check(cudaEventSynchronize(ev[i]));
                memcpy(bounce[i],(const char*)h+n,m);
                check(cudaMemcpyAsync((char*)stage+n,bounce[i],m,cudaMemcpyHostToDevice,r.st));
                check(cudaEventRecord(ev[i],r.st)); live[i]=true;
            }
            check(pack_weight(r,l,bd_op[k],stage,rows,cols,4));
            check(cudaStreamSynchronize(r.st)); live[0]=live[1]=false;
            free(h); h=nullptr;
        }
    } catch(...) { release(); bd_free_host(r); throw; }
    release();
}
static bool bd_host_ready(Engine* a,int world){
    if(world!=4) return false;
    for(int i=0;i<world;i++) {
        Rank& r=get(a,i);
        if(!r.bd.host_cache) return false;
        for(int l=0;l<L;l++) for(int k=0;k<4;k++)
            if(bd_selected(r,l,k) && !r.bd.host_src[l][k]) return false;
    }
    return true;
}
void bd_finish(Engine* a,Engine* replica,const char* model){
    int world=get(a,0).c.world;
    for(int i=0;i<world;i++) get(a,i).bd.repack=true;
    if(world==8){
        each(a,[](Rank& r,void*){
            constexpr int il=1536/8;
            for(int l=0;l<L;l++) if(calibrate_qo(r,l)) {
                for(int o=0;o<2;o++) {
                    auto& p=r.bd.qo_src[l][o];
                    need(p!=nullptr,"missing dense GPTQ BF16");
                    check(pack_qo(r,l,o?3:0,p,o?H:768,o?768:H));
                    check(cudaFreeAsync(p,r.st));
                    p=nullptr;
                }
            }
            for(int l=1;l<L;l++) for(int k=0;k<2;k++) if(selected(r,l,4+k)){
                auto& p=r.bd.src[l][k];
                need(p!=nullptr,"missing GPTQ BF16");
                check(pack_weight(r,l,4+k,p,E*(k?H:2*il),k?il:H,8));
                check(cudaFreeAsync(p,r.st));
                p=nullptr;
            }
            check(cudaStreamSynchronize(r.st));
        },nullptr);
    } else {
        if(bd_host_ready(a,world)) each(a,bd_host_repack,nullptr);
        else {
            bd_drop_cache(a);
            Reader io;
            stream(io,a,nullptr,model,false);
        }
        if(replica) each(replica,[](Rank& dst,void* arg){
            auto& r=get((Engine*)arg,dst.r);
            auto copy=[&](const void* src,const void* out,size_t n){
                check(cudaMemcpyPeerAsync((void*)out,dst.device,src,r.device,n,dst.st));
            };
            for(int l=0;l<L;l++) if(calibrate_qo(r,l)) {
                auto& x=r.qo[l]; auto& y=dst.qo[l];
                constexpr size_t n=H*(6144/4);
                copy(x.q,y.q,n/2); copy(x.sq,y.sq,n/32);
                copy(x.o,y.o,n/2); copy(x.so,y.so,n/32);
            }
            for(int l=1;l<L;l++) for(int k=0;k<2;k++) if(selected(r,l,4+k)){
                auto& x=r.w[l]; auto& y=dst.w[l];
                size_t n=size_t(E)*H*384*(k?1:2);
                copy(k?x.w2_packed:x.w13_packed,k?y.w2_packed:y.w13_packed,n/(r.two_bit(l,k)?4:2));
                copy(k?x.s2:x.s13,k?y.s2:y.s13,x.moe_is_e1?n/32:n/(k?16:32));
            }
            check(cudaStreamSynchronize(dst.st));
        },a);
    }
    each(a,[](Rank& r,void*){bd_clear(r);},nullptr);
}
}
