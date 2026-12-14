// Fused Lamport P2P post-attention AllReduce, RMSNorm, and MoE router (SM90a).
// Lamport transport protocol adapted from TensorRT-LLM / vLLM (Apache-2.0).
#include <cuda.h>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cstddef>
#include "apex_rt.h"
#include "splitk.cuh"
#include "batch_cap.cuh"
#include "schedule.h"
#include <type_traits>
#define NVLS_FUSED_AR_API_ONLY
#include "nvls_fused_ar.cu"
#undef NVLS_FUSED_AR_API_ONLY
namespace w22 {
using l1::Call;
using B=__nv_bfloat16;
using U=unsigned;
using L=unsigned long long;
namespace cg=cooperative_groups;
static_assert(sizeof(Call)==120 && offsetof(Call,scale)==108);
constexpr int V=384, H=3072, E=256;
constexpr U Z=0x80008000u, ALL=~0u;
struct Box {
  int slot[32][4];
  U finished, nonfinite;
  uint4 in[3][32][8][V];
};
struct Mesh { Box* peer[8]; int me; };
struct Route {
  const B* router;
  float* logits;
  int* ids; float* weights;
  int *jobs, *count;
  short k; unsigned short cap; unsigned char protect,group_size; bool split,wide;
  float* clear;
  float top_p,w_thresh; int k_min,c335_mode;
};
#define PDL_WAIT asm volatile("griddepcontrol.wait;":::"memory")
#define PDL_TRIGGER asm volatile("griddepcontrol.launch_dependents;":::"memory")
#define D __device__ __forceinline__
#define EACH _Pragma("unroll") for(int j=0;j<8;++j)
D float bf(float f) {
  f=__bfloat162float(__float2bfloat16_rn(f));
  return (__float_as_uint(f)&0x7fffffffu)<0x7f800000u ? f:0.f;
}
D void expand(uint4 b,float* x) {
  EACH x[j]=__bfloat162float(reinterpret_cast<B*>(&b)[j]);
}
D uint4 pack(const float* x) {
  uint4 b;
  #pragma unroll
  for(int j=0;j<4;++j)
    reinterpret_cast<__nv_bfloat162*>(&b)[j]=__floats2bfloat162_rn(x[2*j],x[2*j+1]);
  return b;
}
D uint4 load(const B* a,int i) { return reinterpret_cast<const uint4*>(a)[i]; }
D U halfword(U u) { return u & -U((u&32767u)-1u < 0x7f7fu); }
D U clean(U u) { return halfword(u&65535u) | (halfword(u>>16)<<16); }
D bool missing(uint4 a) { return (a.x==Z)|(a.y==Z)|(a.z==Z)|(a.w==Z); }
D int rotate(int* p) {
  int s=*p;
  *p=s==2 ? 0:s+1;
  return s;
}
D void put(uint4* p,uint4 a) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};"
    ::"l"(p),"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w):"memory");
}
D uint4 get(const uint4* p) {
  uint4 a;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
    :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p):"memory");
  return a;
}
template<int W>
D uint4 exchange(const Mesh& m,int t,int v,int s,uint4 raw) {
  int me=m.me;
  Box* b=m.peer[me];
  uint4 y={clean(raw.x),clean(raw.y),clean(raw.z),clean(raw.w)};
  int start=(t+v/32)%(W-1);
  #pragma unroll
  for(int d=0;d<W-1;++d) {
    int i=start+d;
    int p=(me+1+(i>=W-1 ? i-(W-1):i))&(W-1);
    put(&m.peer[p]->in[s][t][me][v],y);
  }
  #pragma unroll
  for(int p=0;p<W;++p) if(p!=me)
    put(&b->in[s?s-1:2][t][p][v],{Z,Z,Z,Z});
  L begin=clock64();
  float x[8]={};
  #pragma unroll
  for(int k=0;k<W;k+=4) {
    uint4 a[4];
    for(;;) {
      bool wait=false;
      #pragma unroll
      for(int i=0;i<4;++i) {
        a[i]=k+i==me ? y:get(&b->in[s][t][k+i][v]);
        wait|=missing(a[i]);
      }
      if(!wait) break;
      if(clock64()-begin>20000000000ull) __trap();
    }
    #pragma unroll
    for(int i=0;i<4;++i) {
      float f[8];
      expand(a[i],f);
      EACH x[j]=__fadd_rn(x[j],f[j]);
    }
  }
  uint4 z=pack(x);
  return {clean(z.x),clean(z.y),clean(z.z),clean(z.w)};
}
D float tree(float x) {
  #pragma unroll
  for(int d=16;d;d/=2) x+=__shfl_xor_sync(ALL,x,d);
  return x;
}
struct Red { int s; float tmp[24]; };
D void rotate(float* x,int v) {
  #pragma unroll
  for (int j=1;j<8;j*=2) {
    #pragma unroll
    for(int i=0;i<8;++i) if (!(i&j)) {
      float a=x[i], b=x[i+j];
      x[i]=a+b;
      x[i+j]=a-b;
    }
  }
  #pragma unroll
  for (int j=1;j<16;j*=2) {
    #pragma unroll
    for(int i=0;i<8;++i) {
      float y=__shfl_xor_sync(0xffffffffu,x[i],j,16);
      x[i]=y+((v&j)?-x[i]:x[i]);
    }
  }
}
template<bool Had,bool RN>
D void norm(const Call& a,int v,float* x,const void* w,float* sm) {
  int i=threadIdx.x,lane=i&31;
  if(i<V) {
    float z=0;
    EACH z=fmaf(x[j],x[j],z);
    z=tree(z);
    if(!lane) sm[i/32]=z;
  }
  __syncthreads();
  if(i<V) {
    float z=tree(lane<12 ? sm[lane]:0.f);
    float inv;
    if constexpr(RN) {
      z=__shfl_sync(ALL,z,0);
      inv=__frsqrt_rn((Had?z*(128.f/H):z/H)+(Had?a.eps*128.f:a.eps));
    } else inv=rsqrtf(__shfl_sync(ALL,z,0)*(Had?128.f/H:1.f/H)+(Had?a.eps*128.f:a.eps));
    float wt[8];
    expand(load(static_cast<const B*>(w),v),wt);
    if constexpr(Had) {
      EACH x[j]*=wt[j];
      rotate(x,v);
      EACH x[j]=bf(x[j]*inv);
    } else { EACH x[j]=bf(wt[j]*(x[j]*inv)); }
  }
}
template<int W,bool Had,bool RN>
D void boundary(const Mesh& m,const Call& a,Red& r) {
  int t=blockIdx.x,v=threadIdx.x,off=t*V+v;
  if(!v) r.s=rotate(&m.peer[m.me]->slot[t][0]);
  __syncthreads();
  float x[8];
  if(v<V) expand(exchange<W>(m,t,v,r.s,load(a.input,off)),x);
  norm<false,RN>(a,v,x,a.first,r.tmp);
  if(v<V) {
    float f[8];
    expand(load(a.base,off),f);
    EACH x[j]=bf(f[j]+x[j]);
    reinterpret_cast<uint4*>(a.residual)[off]=pack(x);
  }
  norm<Had,RN>(a,v,x,a.next,r.tmp+12);
  if(v<V) reinterpret_cast<uint4*>(a.out)[off]=pack(x);
}
D uint4 activation(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
    :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
  return v;
}
D void preload(uint4* w,const B* router,int i) {
  auto p=reinterpret_cast<const uint4*>(router)+blockIdx.x*2*V+i;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
      ::"r"(U(__cvta_generic_to_shared(w+i))),"l"(p):"memory");
}
template<int R>
D void dot(const uint4* w,const B* x,float* out,int T) {
  int i=threadIdx.x, lane=i&31, e=i/256, t=i/32%8;
  if(t>=T) return;
  float a[R]={};
  #pragma unroll 2
  for(int v=lane;v<V;v+=32) {
    float b[8];
    expand(w[e*V+v],b);
    #pragma unroll
    for(int r=0;r<R;++r) if(t+8*r<T) {
      float h[8];
      expand(activation(reinterpret_cast<const uint4*>(x)+(t+8*r)*V+v),h);
      EACH a[r]=__fmaf_rn(h[j],b[j],a[r]);
    }
  }
  #pragma unroll
  for(int r=0;r<R;++r) if(t+8*r<T) {
    float z=tree(a[r]);
    if(!lane) out[(t+8*r)*E+blockIdx.x*2+e]=z;
  }
}
struct Plan { int id[256], start[256], total[8]; U hits[256]; };
D float score(const float* p) {
  float z;
  asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(z):"l"(p):"memory");
  return isfinite(z) ? z:-FLT_MAX;
}
D U key(float z) {
  U u=z==0 ? 0:__float_as_uint(z);
  return u^((u>>31) ? ALL:0x80000000u);
}
D float value(U k) {
  return __uint_as_float(k^((k>>31) ? 0x80000000u:ALL));
}
D int take(U* keys,int lane,float* best=nullptr) {
  U k=keys[0];
  #pragma unroll
  for(int j=1;j<8;++j) k=max(k,keys[j]);
  k=__reduce_max_sync(ALL,k);
  if(best) *best=value(k);
  int e=E;
  #pragma unroll
  for(int j=7;j>=0;--j) if(keys[j]==k) e=lane+32*j;
  e=__reduce_min_sync(ALL,e);
  EACH if(lane+32*j==e) keys[j]=0;
  return k ? e:-1;
}
D float sum8(float x) {
  #pragma unroll
  for(int d=4;d;d/=2) x+=__shfl_xor_sync(255,x,d);
  return x;
}
// Adaptive verify-width expert pruning for TP4 Q8 speculative verification (non-bit-exact).
D int c335_width(int t,int k,int mode) {
  const U widths=mode==1 ? 0x22334588u : 0x33445688u;
  return min(k,int((widths>>(t*4))&15u));
}
D void softmax(const Route& a,Plan& p,int t,int lane) {
  int n=t*8+lane, e=p.id[n];
  float z=score(a.logits+t*E+e);
  float ex=expf(z-__shfl_sync(255,z,0)), w=ex/sum8(ex);
  if(a.k==7) {
    float all=sum8(w), kept=sum8(lane==7 ? 0.f:w);
    w*=all/kept;
  }
  int k=a.k;
  if(a.c335_mode) {
    bool keep=lane<k && (p.start[e]&((2<<t)-1));
    w=keep?w:0.f;
    float norm=sum8(w);
    if(t>=2) w=__fdiv_rn(w,norm);
    if(!keep) k=0;
  } else
  if(a.top_p>0 || a.w_thresh>0) {
    float c=w;
    #pragma unroll
    for(int d=1;d<8;d*=2) {
      float v=__shfl_up_sync(255,c,d);
      if(lane>=d) c=__fadd_rn(c,v);
    }
    U hit=__ballot_sync(255,lane+1>=a.k_min && a.top_p>0 && c>=a.top_p);
    int nw=__popc(__ballot_sync(255,w>=a.w_thresh));
    k=min(k,min(__ffs(hit|128),max(a.k_min,nw)));
    w=lane<k?w:0.f;
    w=__fdiv_rn(w,sum8(w));
  }
  if(lane>=k) { e=-1; w=0; p.id[n]=-1; }
  else atomicOr(p.hits+e,1u<<t);
  a.ids[n]=e;
  a.weights[n]=w;
}
D void jobs(const Route& a,Plan& p,int T) {
  int i=threadIdx.x, w=i/32, lane=i%32;
  int e=i<T*8 ? p.id[i]:-1;
  U hits=e<0 ? 0:p.hits[e];
  int n=__popc(hits), rank=__popc(hits&((1u<<((i/8)&31))-1));
  const int cap=a.split?16:T>=12?4:2;
  const int span=a.wide?8:cap, shift=__ffs(span)-1;
  int item=rank ? 0:((n+span-1)>>shift), scan=item;
  if(w<8) {
    #pragma unroll
    for(int d=1;d<32;d*=2) {
      int prev=__shfl_up_sync(ALL,scan,d);
      if(lane>=d) scan+=prev;
    }
    if(lane==31) p.total[w]=scan;
  }
  __syncthreads();
  if(w<8) {
    #pragma unroll
    for(int j=0;j<7;++j) if(j<w) scan+=p.total[j];
    if(item) p.start[e]=scan-item;
    if(i==255) *a.count=scan;
  }
  __syncthreads();
  if(e<0) return;
  int* row=a.jobs+10*(p.start[e]+(rank>>shift));
  int col=rank&(span-1);
  if(a.split) {
    split_job(row,e,min(16,n-rank+col),col,i);
    return;
  }
  row[2+col]=i;
  if(!col) {
    row[0]=e; row[1]=min(span,n-rank);
    #pragma unroll
    for(int j=1;j<8;++j) if(j>=row[1]) row[2+j]=i;
  }
}
D void finish(const Route& a,Plan& p,int T) {
  int i=threadIdx.x, lane=i%32;
  if(i<E) p.hits[i]=0;
  if(a.c335_mode && i<E) p.start[i]=0;
  __syncthreads();
  if(T>=2 && a.cap) {
    apex::b2::route(a.logits,p.id,a.weights,T,a.k,a.cap,a.protect);
    __syncthreads();
    if(i<T*8) {
      int e=p.id[i];
      a.ids[i]=e;
      if(e>=0) atomicOr(p.hits+e,1u<<(i/8));
    }
  } else for(int t=i/32;t<T;t+=16) {
    U keys[8];
    EACH keys[j]=key(score(a.logits+t*E+32*j+lane));
    #pragma unroll 1
    for(int h=0;h<8;++h) {
      int e=take(keys,lane);
      if(h==lane) p.id[t*8+h]=e;
    }
    __syncwarp();
    if(a.c335_mode) {
      if(lane<c335_width(t,a.k,a.c335_mode)) atomicOr(p.start+p.id[t*8+lane],1<<t);
    } else
    if(lane<8) softmax(a,p,t,lane);
  }
  if(a.c335_mode) {
    __syncthreads();
    if(i<256 && lane<8) softmax(a,p,i/32,lane);
  }
  __syncthreads();
  jobs(a,p,T);
}
#include "lamport_b2_24_plan.cuh"
template<int W,bool Had,bool Cap>
__global__ void __maxnreg__(56) ar(const __grid_constant__ Mesh m,
                                    const __grid_constant__ Call a) {
  __shared__ Red r;
  PDL_WAIT;
  PDL_TRIGGER;
  boundary<W,Had,Cap>(m,a,r);
}
template<int W,bool Had,bool Cap>
__global__ void __maxnreg__(56) lamport_post_attn_router_plan(
    const __grid_constant__ Mesh m,const __grid_constant__ Call a,
    const __grid_constant__ Route p,int T) {
  __shared__ Red r;
  using Scratch=std::conditional_t<Cap,f31::Capped,Plan>;
  __shared__ union { uint4 w[2*V]; Scratch plan; } s;
  int i=threadIdx.x;
  int index=blockIdx.x*512+i;
  if(p.clear && index<T*(H/4)) reinterpret_cast<float4*>(p.clear)[index]={};
  preload(s.w,p.router,i);
  if(i<256) preload(s.w,p.router,i+512);
  asm volatile("cp.async.commit_group;":::"memory");
  PDL_WAIT;
  if constexpr(W) { if(blockIdx.x<T) boundary<W,Had,Cap>(m,a,r); }
  asm volatile("cp.async.wait_group 0;":::"memory");
  if constexpr(W) cg::this_grid().sync();
  else __syncthreads();
  if(T<=8) dot<1>(s.w,a.out,p.logits,T);
  else {
    dot<2>(s.w,a.out,p.logits,T);
    if(T>16) dot<2>(s.w,a.out+16*H,p.logits+16*E,T-16);
  }
  __syncthreads();
  if(!i) {
    U n;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0,[%1],1;"
      :"=r"(n):"l"(&m.peer[m.me]->finished):"memory");
    r.s=n&127;
  }
  __syncthreads();
  if(r.s==127) {
    if constexpr(Cap) {
      if(i<E) s.plan.hits[i]=0;
      __syncthreads();
      f31::capped(p,s.plan,T);
      __syncthreads();
      jobs(p,s.plan,T);
    } else finish(p,s.plan,T);
  }
  PDL_TRIGGER;
}
#undef PDL_TRIGGER
#undef PDL_WAIT
#undef D
#undef EACH
static_assert(sizeof(Route)==80 && offsetof(Box,nonfinite)==516);
template<bool Cap> static auto kernel(int world,bool had) {
  return world==4 ? (had ? lamport_post_attn_router_plan<4,true,Cap>:lamport_post_attn_router_plan<4,false,Cap>)
                  : (had ? lamport_post_attn_router_plan<8,true,Cap>:lamport_post_attn_router_plan<8,false,Cap>);
}
}
namespace apex::rt {
bool prepare_w22(Rank& r) {
  int coop=0,sms=0,active=0;
  if(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,r.device) || !coop ||
     cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,r.device) ||
     cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,w22::kernel<false>(r.c.world,r.opt.e1_hadamard),512,0)
     || active*sms<128 ||
     cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,w22::kernel<true>(r.c.world,r.opt.e1_hadamard),512,0)
     || active*sms<128) { cudaGetLastError(); return false; }
  using Box=w22::Box;
  void* mem=nullptr;
  auto err=cudaMalloc(&mem,sizeof(Box));
  if(err==cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
  check(err);
  r.w22_mail[r.r]=mem;
  auto b=static_cast<Box*>(mem);
  check(cudaMemsetAsync(b,0,offsetof(Box,in),r.st));
  if(cuMemsetD32Async(CUdeviceptr(b->in),w22::Z,sizeof(b->in)/4,r.st))
    return false;
  check(cudaStreamSynchronize(r.st));
  return true;
}
int w22_post(Rank& r,int l,int rows,int* jobs,int* count,float* clear,bool split) {
  const auto& w=r.w[l];
  using B=w22::B;
  w22::Mesh m{};
  m.me=r.r;
  for(int i=0;i<r.c.world;++i) m.peer[i]=static_cast<w22::Box*>(r.w22_mail[i]);
  l1::Call a{};
  a.input=(const B*)r.o; a.base=(const B*)r.x;
  a.first=w.attn_out_norm; a.next=w.ffn_norm;
  a.residual=(B*)r.mid; a.out=(B*)r.comm.ffn;
  a.rows=rows; a.scale=1.f; a.eps=r.c.rms_eps;
  Pool pool{r.comm.batch_expert_cap,r.comm.group_size};
  const bool cold=r.routing_decode && l<L-r.hot_layers;
  float top_p=cold?r.opt.top_p_route:0.f;
  float threshold=cold?r.router_w_thresh:0.f;
  w22::Route p{(const B*)w.w_router,r.comm.router_logits,r.f->ids,r.f->probs,
               jobs,count,short(r.comm.top_k),(unsigned short)pool.cap,r.comm.protect_top1,
               (unsigned char)pool.group,split,
               use_c176(r.c.world,rows,pool.cap,r.w2_had64,clear!=nullptr,split),
               clear,top_p,threshold,r.router_k_min,0};
  if(r.c335_mode && r.routing_decode && r.c.world==4 && r.c.max_q==8 && rows==8 &&
     !pool.cap && (p.k==7 || p.k==8)) {
    if(top_p==1.f && threshold==0.f) p.top_p=0.f;
    if(p.wide && !split && !clear && l>=1 && l<=80) p.c335_mode=r.c335_mode;
  }
  cudaLaunchAttribute attr[2]{};
  attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed=1;
  attr[1].id=cudaLaunchAttributeCooperative;
  attr[1].val.cooperative=1;
  cudaLaunchConfig_t cfg{};
  cfg.attrs=attr; cfg.numAttrs=1; cfg.stream=r.st;
  bool h=r.comm.had128;
  int world=r.c.world;
  bool capped=pool.fused();
  auto k=(capped?w22::kernel<true>:w22::kernel<false>)(world,h);
  if(rows<=16) {
    using w22::ar;
    auto choose=[&]<bool C>() {
      return world==4 ? (h?ar<4,true,C>:ar<4,false,C>):(h?ar<8,true,C>:ar<8,false,C>);
    };
    auto f=capped?choose.operator()<true>():choose.operator()<false>();
    cfg.gridDim=dim3(rows); cfg.blockDim=dim3(w22::V);
    if(auto err=cudaLaunchKernelEx(&cfg,f,m,a)) return err;
    k=capped?w22::lamport_post_attn_router_plan<0,false,true>:w22::lamport_post_attn_router_plan<0,false,false>;
  } else cfg.numAttrs=2;
  cfg.gridDim=dim3(128); cfg.blockDim=dim3(512);
  return cudaLaunchKernelEx(&cfg,k,m,a,p,rows);
}
}
