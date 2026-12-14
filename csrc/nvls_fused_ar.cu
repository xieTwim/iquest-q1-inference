// Fused Lamport P2P AllReduce + RMSNorm protocol, adapted from vLLM / TensorRT-LLM (Apache-2.0).
#include <cuda.h>
#include "w2_lamport_fused_scatter.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <new>
#include <numeric>
#include <initializer_list>
#include <cstddef>
namespace l1 {
using B = __nv_bfloat16;
using U = unsigned long long;
constexpr int H=3072, V=H/8, TMAX=32;
constexpr auto FD=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
enum Wire { Push, BF16, F32, Acc32 };
struct Mail {
  U seq[TMAX], ready[TMAX][8];
  int slot[TMAX], failure;
  uint4 inbox[3][TMAX][8][V];
};
struct Mesh {
  Mail* peer[8];
  uint4 *uc, *mc;
  int rank;
};
struct Call {
  const B *input, *base;
  const void *first, *next;
  const float* weights;
  const int* ordinal;
  B *residual, *out;
  unsigned char* q;
  float* scales;
  int k, rows, sm, sg, fp32_weights, prescale, wire;
  float scale, eps;
};
static_assert(sizeof(Call)==120 && offsetof(Call,scale)==108);
static_assert(alignof(Call)==8 && offsetof(Call,fp32_weights)==96 && offsetof(Call,eps)==112);
enum Op { Plain, Attn, FFN, AttnHad128 };
constexpr Op post_attn(bool had128) { return had128 ? AttnHad128 : Attn; }
#ifdef NVLS_FUSED_AR_API_ONLY
struct State;
extern "C" {
const char* nvls_error(int);
int nvls_supported(int*);
int nvls_create(State**,int rank,int world,int nvls,int ipc,size_t sizes[2]);
int nvls_export(State*,int group,int* fd);
int nvls_link(State*,int peer,State* owner,int fd);
int nvls_join(State*);
int nvls_bind(State*);
int nvls_recv_w2(const w2scat::Plan&,const Call&,cudaStream_t);
int nvls_run(State*,int op,int t,const Call*,cudaStream_t);
int nvls_destroy(State*);
}
}
#else
#define D __device__ __forceinline__
#define EACH _Pragma("unroll") for (int i=0;i<8;++i)
D float bf(float x) {
  x=__bfloat162float(__float2bfloat16_rn(x));
  return (__float_as_uint(x)&0x7fffffffu)<0x7f800000u ? x:0.f;
}
using w2scat::pack;
D void unpack(uint4 v,float* x) {
  EACH x[i]=__bfloat162float(reinterpret_cast<B*>(&v)[i]);
}
D void load(const B* p,int off,float* x) {
  unpack(reinterpret_cast<const uint4*>(p)[off],x);
}
D void store(B* p,int off,const float* x) {
  reinterpret_cast<uint4*>(p)[off]=pack(x);
}
D void combine(const Call& a,int t,int v,float* x) {
  if (!a.k) {
    if (a.fp32_weights==2) {
      const float* p=reinterpret_cast<const float*>(a.input)+8*(t*V+v);
      EACH x[i]=p[i];
    } else load(a.input,t*V+v,x);
  }
  else {
    EACH x[i]=0;
    #pragma unroll 1
    for (int j=0;j<a.k;++j) {
      int n=t*a.k+j, row=a.ordinal ? a.ordinal[n] : n;
      if (row<0) continue;
      if (row>=a.rows) __trap();
      float p[8], w=a.weights ? a.weights[n] : 1.f;
      load(a.input,row*V+v,p);
      EACH x[i]=__fadd_rn(x[i],__fmul_rn(w,p[i]));
    }
  }
  if (a.prescale) { EACH x[i]*=a.scale; }
  else if (a.k && a.wire==F32) { EACH x[i]=bf(x[i]); }
}
using w2scat::Z;
using w2scat::safe_pack;
using w2scat::put;
template<int W>
D void receive(const uint4 (*row)[V],int v,int me,uint4 y,float* x) {
  uint4 parts[W];
  U start=clock64();
  for (;;) {
    bool pending=false;
    #pragma unroll
    for (int p=0;p<W;++p) {
      uint4 a=y;
      if (me!=p)
        asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
          :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w)
          :"l"(&row[p][v]):"memory");
      parts[p]=a;
      pending|=(a.x==Z)|(a.y==Z)|(a.z==Z)|(a.w==Z);
    }
    if (!pending) break;
    if (clock64()-start>50000000000ull) __trap();
  }
  EACH x[i]=0;
  #pragma unroll
  for (int p=0;p<W;++p) {
    float z[8];
    unpack(parts[p],z);
    EACH x[i]=__fadd_rn(x[i],z[i]);
  }
  unpack(safe_pack(x),x);
}
template<int W>
D void lamport(const Mesh& m,int t,int v,int slot,float* x) {
  uint4 y=safe_pack(x);
  int me=m.rank;
  Mail* local=m.peer[me];
  #pragma unroll
  for (int d=0;d<W-1;++d) {
    int p=(me+1+(d+t+(v>>5))%(W-1))&(W-1);
    put(&m.peer[p]->inbox[slot][t][me][v],y);
  }
  #pragma unroll
  for (int p=0;p<W;++p) if (p!=me)
    put(&local->inbox[slot?slot-1:2][t][p][v],{Z,Z,Z,Z});
  receive<W>(local->inbox[slot][t],v,me,y,x);
}
#ifdef C13_AUTO
D void alias() { asm volatile("fence.proxy.alias;" ::: "memory"); }
template<int W>
D void publish(const Mesh& m,int t,U e) {
  __syncthreads();
  int p=threadIdx.x;
  if (p<W && p!=m.rank) {
    U* dst=&m.peer[p]->ready[t][m.rank];
    U* src=&m.peer[m.rank]->ready[t][p];
    asm volatile("st.release.sys.global.u64 [%0], %1;"::"l"(dst),"l"(e):"memory");
    U start=clock64(), seen;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];":"=l"(seen):"l"(src):"memory");
      if (seen<e && clock64()-start>50000000000ull) __trap();
    } while (seen<e);
  }
  __syncthreads();
}
template<int W>
D void reduce(const Mesh& m,int wire,int t,int v,U e,float* x) {
  int off=((e&1)*TMAX+t)*2*V + (wire==F32 ? 2*v : v);
  alias();
  if (wire==F32) {
    auto p=reinterpret_cast<float4*>(m.uc+off);
    p[0]=make_float4(x[0],x[1],x[2],x[3]);
    p[1]=make_float4(x[4],x[5],x[6],x[7]);
  } else m.uc[off]=pack(x);
  alias();
  publish<W>(m,t,e);
  alias();
  auto p=m.mc+off;
  if (wire==F32) {
    #pragma unroll
    for (int i=0;i<8;i+=4)
      asm volatile("multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%0,%1,%2,%3}, [%4];"
        :"=f"(x[i]),"=f"(x[i+1]),"=f"(x[i+2]),"=f"(x[i+3]):"l"(p+i/4):"memory");
    EACH x[i]=bf(x[i]);
  } else {
    uint4 u;
#define MM(op) asm volatile("multimem.ld_reduce.relaxed.sys.global.add." op "v4.bf16x2 {%0,%1,%2,%3}, [%4];" \
        :"=r"(u.x),"=r"(u.y),"=r"(u.z),"=r"(u.w):"l"(p):"memory")
    if (wire==BF16) MM("");
    else MM("acc::f32.");
#undef MM
    unpack(u,x);
  }
  alias();
}
#endif
D float tree(float x) {
  #pragma unroll
  for (int j=16;j;j>>=1) x+=__shfl_xor_sync(0xffffffffu,x,j);
  return x;
}
D void rotate(float* x,int v) {
  #pragma unroll
  for (int j=1;j<8;j*=2) {
    EACH if (!(i&j)) {
      float a=x[i], b=x[i+j];
      x[i]=a+b;
      x[i+j]=a-b;
    }
  }
  #pragma unroll
  for (int j=1;j<16;j*=2) {
    EACH {
      float y=__shfl_xor_sync(0xffffffffu,x[i],j,16);
      x[i]=y+((v&j)?-x[i]:x[i]);
    }
  }
}
template<bool had128=false>
D void norm(float* x,const void* w,bool fp32,float eps,float* scratch) {
  int v=threadIdx.x, lane=v&31;
  float s=0, wt[8];
  EACH s=fmaf(x[i],x[i],s);
  s=tree(s);
  if (!lane) scratch[v/32]=s;
  if (fp32) {
    EACH wt[i]=static_cast<const float*>(w)[8*v+i];
  } else load(static_cast<const B*>(w),v,wt);
  __syncthreads();
  s=tree(lane<12 ? scratch[lane] : 0.f);
  s=__shfl_sync(0xffffffffu,s,0);
  float inv=__frsqrt_rn((had128?s*(128.f/H):s/H)+eps);
  if constexpr (had128) {
    EACH x[i]*=wt[i];
    rotate(x,v);
    EACH x[i]=bf(x[i]*inv);
  } else { EACH x[i]=bf(wt[i]*(x[i]*inv)); }
}
D void quant(const Call& a,int t,int v,const float* x) {
  float peak=1.e-10f;
  EACH peak=fmaxf(peak,fabsf(x[i]));
  #pragma unroll
  for (int j=8;j;j>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,j,16));
  if (!(v%16)) a.scales[t*a.sm+(v/16)*a.sg]=peak*(1.f/448.f);
  float mul=448.f/peak;
  uint2 q;
  #pragma unroll
  for (int j=0;j<4;++j)
    reinterpret_cast<uint16_t*>(&q)[j]=__nv_fp8x2_e4m3(make_float2(x[j*2]*mul,x[j*2+1]*mul)).__x;
  reinterpret_cast<uint2*>(a.q)[t*V+v]=q;
}
template<Op op>
D void finish(const Call& a,int t,int v,int off,float* x,const float* r,float* tmp,float e) {
  if (op!=FFN || a.first) norm(x,a.first,a.fp32_weights&1,a.eps,tmp);
  EACH x[i]=bf(r[i]+(a.prescale ? x[i] : bf(x[i]*a.scale)));
  store(a.residual,off,x);
  norm<op==AttnHad128>(x,a.next,a.fp32_weights&1,op==AttnHad128?e:a.eps,tmp+12);
  if (a.out) store(a.out,off,x);
  if (a.q) quant(a,t,v,x);
}
__global__ void __launch_bounds__(384) ffn_recv(
    const __grid_constant__ w2scat::Plan p,const __grid_constant__ Call a) {
  __shared__ float tmp[24];
  __shared__ unsigned slot;
  int t=blockIdx.x, v=threadIdx.x, off=t*V+v;
  auto h=p.peer[p.rank];
  if (!v) {
    unsigned j=h->slot[t];
    slot=j;
    h->slot[t]=(j+1)&3;
  }
  float x[8], r[8];
  load(a.base,off,r);
  __syncthreads();
  receive<4>(h->inbox[slot][t],v,-1,{},x);
  finish<FFN>(a,t,v,off,x,r,tmp,0.f);
  #pragma unroll
  for (int src=0;src<4;++src)
    put(&h->inbox[(slot+3)&3][t][src][v],{Z,Z,Z,Z});
}
extern "C" int nvls_recv_w2(const w2scat::Plan& p,const Call& a,cudaStream_t stream) {
  ffn_recv<<<8,V,0,stream>>>(p,a);
  return cudaPeekAtLastError();
}
template<int W, Op op>
D void boundary(const Mesh& m,const Call& a,float e=0) {
  __shared__ U generation;
  __shared__ float tmp[24];
  int t=blockIdx.x, v=threadIdx.x, off=t*V+v;
  if (!v) {
    auto h=m.peer[m.rank];
    if (a.wire) generation=++h->seq[t];
    else {
      int j=h->slot[t];
      generation=j;
      h->slot[t]=j==2?0:j+1;
    }
  }
  float x[8];
  float r[8];
  if constexpr (op!=Plain) load(a.base,off,r);
  if constexpr (op==FFN) combine(a,t,v,x);
  else load(a.input,off,x);
  __syncthreads();
#ifdef C13_AUTO
  if (a.wire) reduce<W>(m,a.wire,t,v,generation,x);
  else
#endif
  lamport<W>(m,t,v,generation,x);
  if constexpr (op==Plain) { store(a.out,off,x); return; }
  finish<op>(a,t,v,off,x,r,tmp,e);
}
#define KERNEL(name,kind) template<int W> __global__ void __launch_bounds__(384) name( \
    const __grid_constant__ Mesh m,const __grid_constant__ Call a) { boundary<W,kind>(m,a); }
KERNEL(plain,Plain)
KERNEL(attn,Attn)
KERNEL(ffn,FFN)
#undef KERNEL
template<int W> __global__ void __launch_bounds__(384) had(
    const __grid_constant__ Mesh m,const __grid_constant__ Call a,float e) {
  boundary<W,AttnHad128>(m,a,e);
}
#undef EACH
#undef D
using Handle=CUmemGenericAllocationHandle;
#define TRY(expr) do { CUresult err=(expr); if (err!=CUDA_SUCCESS) return int(err); } while(0)
struct Map {
  CUdeviceptr ptr{};
  size_t size{};
  bool mapped{};
  int allow(CUdevice dev) {
    CUmemAccessDesc a{};
    a.location={CU_MEM_LOCATION_TYPE_DEVICE,dev};
    a.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return cuMemSetAccess(ptr,size,&a,1);
  }
  int make(Handle h,size_t n,CUdevice dev) {
    size=n;
    TRY(cuMemAddressReserve(&ptr,n,0,0,0));
    TRY(cuMemMap(ptr,n,0,h,0));
    mapped=true;
    return allow(dev);
  }
  int close() {
    int rc=mapped ? cuMemUnmap(ptr,size) : 0;
    int e=ptr ? cuMemAddressFree(ptr,size) : 0;
    return rc ? rc : e;
  }
};
struct State {
  Mesh m{};
  Map mail[8], uc, mc;
  Handle local{}, group{}, physical{};
  CUmemAllocationProp prop{};
  CUdevice dev{};
  int world{},failure{};
  bool nvls{}, owns{}, bound{}, ready{};
  size_t bytes{};
};
extern "C" const char* nvls_error(int rc) {
  const char* s=nullptr;
  if (rc<0) return cudaGetErrorString(cudaError_t(-rc));
  cuGetErrorString(CUresult(rc),&s);
  return s ? s : "unknown driver error";
}
extern "C" int nvls_supported(int* yes) {
  *yes=0;
#ifdef C13_AUTO
  CUdevice d;
  TRY(cuCtxGetDevice(&d));
  auto rc=cuDeviceGetAttribute(yes,CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,d);
  if (rc && rc!=CUDA_ERROR_NOT_SUPPORTED && rc!=CUDA_ERROR_INVALID_VALUE) return rc;
#endif
  return 0;
}
extern "C" int nvls_create(State** out,int rank,int world,int nvls,int ipc,size_t* sizes) {
  if ((world!=4 && world!=8) || rank<0 || rank>=world) return CUDA_ERROR_INVALID_VALUE;
  State* s=*out=new(std::nothrow) State{};
  if (!s) return CUDA_ERROR_OUT_OF_MEMORY;
  s->world=world;
  s->m.rank=rank;
#ifdef C13_AUTO
  s->nvls=nvls;
#endif
  TRY(cuCtxGetDevice(&s->dev));
  auto& a=s->prop;
  a.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  a.location={CU_MEM_LOCATION_TYPE_DEVICE,s->dev};
  a.requestedHandleTypes=ipc ? FD : CU_MEM_HANDLE_TYPE_NONE;
  size_t g;
  TRY(cuMemGetAllocationGranularity(&g,&a,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  sizes[0]=(sizeof(Mail)+g-1)/g*g;
  TRY(cuMemCreate(&s->local,sizes[0],&a,0));
  auto& self=s->mail[rank];
  if (int rc=self.make(s->local,sizes[0],s->dev)) return rc;
  s->m.peer[rank]=reinterpret_cast<Mail*>(self.ptr);
  TRY(cuMemsetD8(self.ptr,0,offsetof(Mail,inbox)));
  TRY(cuMemsetD32(self.ptr+offsetof(Mail,inbox),Z,sizeof(Mail::inbox)/4));
  sizes[1]=0;
#ifdef C13_AUTO
  if (nvls) {
    CUmulticastObjectProp p{};
    p.numDevices=world;
    p.handleTypes=ipc ? FD : CU_MEM_HANDLE_TYPE_NONE;
    p.size=2*TMAX*H*sizeof(float);
    a.requestedHandleTypes=CU_MEM_HANDLE_TYPE_NONE;
    size_t mg;
    TRY(cuMemGetAllocationGranularity(&g,&a,CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    TRY(cuMulticastGetGranularity(&mg,&p,CU_MULTICAST_GRANULARITY_MINIMUM));
    g=std::lcm(g,mg);
    sizes[1]=s->bytes=p.size=(p.size+g-1)/g*g;
    if (!rank) {
      int e=cuMulticastCreate(&s->group,&p);
      if (e) {
        s->group=0;
        TRY(cuMemsetD32(self.ptr+offsetof(Mail,failure),e,1));
      } else s->owns=true;
    }
  }
#endif
  TRY(cuCtxSynchronize());
  return 0;
}
extern "C" int nvls_export(State* s,int group,int* fd) {
  return cuMemExportToShareableHandle(fd,group && s->group ? s->group : s->local,FD,0);
}
extern "C" int nvls_link(State* s,int peer,State* other,int fd) {
  if (peer>=s->world || peer==s->m.rank || peer< -1) return CUDA_ERROR_INVALID_VALUE;
  if (peer<0) {
    if (other) s->group=other->group;
    else {
      TRY(cuMemImportFromShareableHandle(&s->group,(void*)(intptr_t)fd,FD));
      s->owns=true;
    }
  } else if (other) {
    if (int rc=other->mail[peer].allow(s->dev)) return rc;
    s->m.peer[peer]=other->m.peer[peer];
  } else {
    Handle h;
    TRY(cuMemImportFromShareableHandle(&h,(void*)(intptr_t)fd,FD));
    auto& map=s->mail[peer];
    int rc=map.make(h,s->mail[s->m.rank].size,s->dev);
    int rel=cuMemRelease(h);
    if (rc || rel) return rc ? rc : rel;
    s->m.peer[peer]=reinterpret_cast<Mail*>(map.ptr);
  }
  return 0;
}
extern "C" int nvls_join(State* s) {
  for (int i=0;i<s->world;++i) if (!s->m.peer[i]) return CUDA_ERROR_INVALID_VALUE;
#ifdef C13_AUTO
  if (s->nvls) {
    TRY(cuMemcpyDtoH(&s->failure,(CUdeviceptr)&s->m.peer[0]->failure,sizeof(int)));
    if (!s->failure) return cuMulticastAddDevice(s->group,s->dev);
    s->nvls=false;
  }
#endif
  return 0;
}
template<int W>
int warm() {
  cudaFuncAttributes a;
  for (const void* fn : {(const void*)plain<W>,
             (const void*)attn<W>, (const void*)had<W>,
             (const void*)ffn<W>}) {
    if (auto e=cudaFuncGetAttributes(&a,fn)) return -int(e);
    int blocks=0;
    if (auto e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,V,0)) return -int(e);
    if (!blocks) return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
  }
  return 0;
}
extern "C" int nvls_bind(State* s) {
#ifdef C13_AUTO
  if (s->nvls) {
    TRY(cuMemCreate(&s->physical,s->bytes,&s->prop,0));
    TRY(cuMulticastBindMem(s->group,0,s->physical,0,s->bytes,0));
    s->bound=true;
    if (int rc=s->uc.make(s->physical,s->bytes,s->dev)) return rc;
    if (int rc=s->mc.make(s->group,s->bytes,s->dev)) return rc;
    s->m.uc=reinterpret_cast<uint4*>(s->uc.ptr);
    s->m.mc=reinterpret_cast<uint4*>(s->mc.ptr);
  }
#endif
  if (int rc=(s->world==4 ? warm<4>() : warm<8>())) return rc;
  s->ready=true;
  return 0;
}
extern "C" int c13_backend(State* s) { return s->nvls?1:-s->failure; }
extern "C" int nvls_destroy(State* s) {
  if (!s) return 0;
  int rc=0;
  auto check=[&](int e){ if (!rc) rc=e; };
  check(s->mc.close());
  check(s->uc.close());
#ifdef C13_AUTO
  if (s->bound) check(cuMulticastUnbind(s->group,s->dev,0,s->bytes));
#endif
  if (s->physical) check(cuMemRelease(s->physical));
  if (s->owns) check(cuMemRelease(s->group));
  for (auto& map:s->mail) check(map.close());
  if (s->local) check(cuMemRelease(s->local));
  delete s;
  return rc;
}
template<int W>
int launch(int op,int t,const Mesh& m,const Call& a,cudaStream_t stream) {
  if (op==Plain) plain<W><<<t,V,0,stream>>>(m,a);
  else if (op==Attn) attn<W><<<t,V,0,stream>>>(m,a);
  else if (op==AttnHad128) had<W><<<t,V,0,stream>>>(m,a,a.eps*128.f);
  else ffn<W><<<t,V,0,stream>>>(m,a);
  return 0;
}
extern "C" int nvls_run(State* s,int op,int t,const Call* a,cudaStream_t stream) {
  if (!s || !s->ready || !a || !a->input || t<1 || t>TMAX || op<0 || op>AttnHad128 ||
    a->wire<0 || a->wire>Acc32 ||
    unsigned(a->fp32_weights)>2 ||
    (a->fp32_weights==2 && (op!=FFN || a->k || a->ordinal || a->weights ||
      a->rows<t || a->wire!=Push || (uintptr_t(a->input)&15))) ||
    (op==Plain ? !a->out : (!a->base || !a->next || !a->residual ||
    (!a->out && !a->q) || bool(a->q)!=bool(a->scales) || !(a->eps>0))) ||
    ((op==Attn || op==AttnHad128) && !a->first) || a->k<0 || a->k>32 || (a->k && op!=FFN) ||
    (a->prescale && (op!=FFN || a->first))) return CUDA_ERROR_INVALID_VALUE;
  Call b=*a;
  if (!s->nvls) b.wire=Push;
  int rc=s->world==4 ? launch<4>(op,t,s->m,b,stream)
                     : launch<8>(op,t,s->m,b,stream);
  if (rc) return rc;
  return -int(cudaPeekAtLastError());
}
#if CUDART_VERSION >= 12040
__global__ void advance(B* in,B* out,int world,int* status,cudaGraphConditionalHandle h) {
  int i=status[0];
  float expected=float((i+1)*world+world*(world-1)/2);
  for (int j=threadIdx.x;j<H;j+=blockDim.x) {
    if (__bfloat162float(out[j])!=expected) atomicAdd(status+1,1);
    in[j]=__float2bfloat16_rn(__bfloat162float(in[j])+1.f);
  }
  __syncthreads();
  if (!threadIdx.x) {
    status[0]=i+1;
    cudaGraphSetConditional(h,(i+1)%7!=0);
  }
}
#endif
extern "C" int nvls_loop(State* s,int wire,B* in,B* out,int* status,cudaGraphExec_t* exec) {
#if CUDART_VERSION >= 12040
  if (!s->ready || wire<0 || wire>Acc32) return CUDA_ERROR_INVALID_VALUE;
  cudaGraph_t g{};
  cudaGraphConditionalHandle h;
  cudaGraphNode_t cond, ar, inc;
#define RT(f) do { cudaError_t e=(f); if (e) { if (g) cudaGraphDestroy(g); return -int(e); } } while(0)
  RT(cudaGraphCreate(&g,0));
  RT(cudaGraphConditionalHandleCreate(&h,g,1,cudaGraphCondAssignDefault));
  cudaGraphNodeParams np{};
  np.type=cudaGraphNodeTypeConditional;
  np.conditional.handle=h;
  np.conditional.type=cudaGraphCondTypeWhile;
  np.conditional.size=1;
#if CUDART_VERSION >= 13000
  RT(cudaGraphAddNode(&cond,g,nullptr,nullptr,0,&np));
#else
  RT(cudaGraphAddNode(&cond,g,nullptr,0,&np));
#endif
  auto body=np.conditional.phGraph_out[0];
  Call a{};
  a.input=in; a.out=out; a.wire=s->nvls ? wire : Push;
  void* args[]={&s->m,&a};
  cudaKernelNodeParams k{};
  k.func=s->world==4 ? (void*)plain<4> : (void*)plain<8>;
  k.gridDim=dim3(1); k.blockDim=dim3(V); k.kernelParams=args;
  RT(cudaGraphAddKernelNode(&ar,body,nullptr,0,&k));
  void* step[]={&in,&out,&s->world,&status,&h};
  k.func=(void*)advance; k.kernelParams=step;
  RT(cudaGraphAddKernelNode(&inc,body,&ar,1,&k));
  RT(cudaGraphInstantiate(exec,g,0));
  return -int(cudaGraphDestroy(g));
#undef RT
#else
  return CUDA_ERROR_NOT_SUPPORTED;
#endif
}
extern "C" int nvls_replay(cudaGraphExec_t exec,cudaStream_t stream) {
  return -int(cudaGraphLaunch(exec,stream));
}
extern "C" int nvls_free_loop(cudaGraphExec_t exec) {
  return -int(cudaGraphExecDestroy(exec));
}
}
#endif
