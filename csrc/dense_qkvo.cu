#include "apex_rt.h"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
using U8=uint8_t;
#define DI __device__ __forceinline__
namespace apex::dense {
namespace cg=cooperative_groups;
using BF=__nv_bfloat16;
constexpr int kH=3072,kG=128,kKb=kH/kG;
constexpr float kEps=1e-6f;
constexpr unsigned kMask=0xffffffffu;
union alignas(16) VecBF8 { uint4 bits;BF v[8];};
struct alignas(8) FourBF16 { BF v[4];};
DI unsigned saddr(const void*p){
 return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
DI unsigned sw128(int r,int b){
 return unsigned(r*128+(b^((r&7)*16)));
}
DI uint64_t desc_sw128(const void*p){
 return ((uint64_t(saddr(p))>>4)&0x3fffULL)|(1ULL<<16)|(64ULL<<32)|(1ULL<<62);
}
DI void cp16(void*dst,const void*src,bool ok){
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
     :: "r"(saddr(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
DI float rcp_approx(float s){
 float r; asm("div.approx.ftz.f32 %0, 0f3f800000, %1;" : "=f"(r) : "f"(s)); return r;
}
DI uint64_t qfp8x8(VecBF8 v,float inv){
 uint64_t p=0;
 #pragma unroll
 for (int i=0;i<8;++i)
  p|=uint64_t(__nv_fp8_e4m3(fminf(448.f,fmaxf(-448.f,__bfloat162float(v.v[i])*inv))).__x)<<(8*i);
 return p;
}
#define FP8_WGMMA_4K(N, D_LIST, WA, XA) \
  "{ .reg .b64 wa, xa;\n" \
  "mov.b64 wa, %" #WA "; mov.b64 xa, %" #XA ";\n" \
  "wgmma.fence.sync.aligned;\n" \
  "wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" D_LIST "}, wa, xa, 0, 1, 1;\n" \
  "add.u64 wa, wa, 2; add.u64 xa, xa, 2;\n" \
  "wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" D_LIST "}, wa, xa, 1, 1, 1;\n" \
  "add.u64 wa, wa, 2; add.u64 xa, xa, 2;\n" \
  "wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" D_LIST "}, wa, xa, 1, 1, 1;\n" \
  "add.u64 wa, wa, 2; add.u64 xa, xa, 2;\n" \
  "wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" D_LIST "}, wa, xa, 1, 1, 1;\n" \
  "wgmma.commit_group.sync.aligned;\n" \
  "wgmma.wait_group.sync.aligned 0; }\n"
template<int Rows>DI void fp8_dot(float (&d)[Rows/2],uint64_t w,uint64_t x);
template<>DI void fp8_dot<8>(float (&d)[4],uint64_t w,uint64_t x){
 asm volatile(FP8_WGMMA_4K(8, "%0,%1,%2,%3", 4, 5)
   : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "l"(w), "l"(x) : "memory");
}
template<>DI void fp8_dot<16>(float (&d)[8],uint64_t w,uint64_t x){
 asm volatile(FP8_WGMMA_4K(16, "%0,%1,%2,%3,%4,%5,%6,%7", 8, 9)
   : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]) : "l"(w), "l"(x) : "memory");
}
template<>DI void fp8_dot<24>(float (&d)[12],uint64_t w,uint64_t x){
 asm volatile(FP8_WGMMA_4K(24, "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11", 12, 13)
   : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]),
        "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]) : "l"(w), "l"(x) : "memory");
}
#undef FP8_WGMMA_4K
DI VecBF8 norm_rope32(
  VecBF8 x,VecBF8 w,const float*cs,float eps,int lane,unsigned m){
 VecBF8 out;
 float raw[8],s8[8];
 #pragma unroll
 for (int i=0;i<8;++i){
  raw[i]=__bfloat162float(x.v[i]);
  float p=__shfl_xor_sync(m,raw[i],2,16);
  s8[i]=fmaf(raw[i],raw[i],__fmul_rn(p,p));
  s8[i]+=__shfl_xor_sync(m,s8[i],1,16);
 }
 float sum=((s8[0]+s8[4])+(s8[2]+s8[6]))+((s8[1]+s8[5])+(s8[3]+s8[7]));
 sum+=__shfl_xor_sync(m,sum,8,16);
 sum+=__shfl_xor_sync(m,sum,4,16);
 float inv;
 asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(sum * (1.f / 128.f) + eps));
 #pragma unroll
 for (int i=0;i<8;++i){
  float y=(raw[i]*inv)*__bfloat162float(w.v[i]);
  if (lane<4){
   float p=__shfl_xor_sync(0x0fu<<(threadIdx.x&16),y,2,16);
   int col=(lane&1)*8+i;
   y=fmaf(y,cs[col],__fmul_rn(lane<2?-p:p,cs[16+col]));
  }
  out.v[i]=__float2bfloat16_rn(y);
 }
 return out;
}
struct QkvProj { const U8*x,*w;const float*xs,*ws;int tokens;};
struct QkvWriter {
 uint4*q;void*k,*v;const uint4*qw,*kw;
 const float*cs,*kd,*vd;const int32_t*pos,*slot;float eps;
};
template<int Rows>
DI void stage_qkv(U8*tile,const QkvProj&a,int hd,int base,int g){
 int sec=threadIdx.x&7;
 #pragma unroll
 for (int r=threadIdx.x>>3;r<128+Rows;r+=32){
  bool is_w=r<128;
  int row=is_w?(hd*128+r):(base+r-128);
  bool ok=is_w||(row<a.tokens);
  cp16(tile+r*128+(sec^(r&7))*16,
    (is_w?a.w:a.x)+size_t(ok?row:0)*kH+g*kG+sec*16,ok);
 }
 asm volatile("cp.async.commit_group;" ::: "memory");
}
template<int HQ,int HKV,bool KvBf16>
DI void write_kv(const QkvWriter&b,VecBF8 x,int t,int hd,int lane){
 bool is_q=(hd<HQ);
 int dst=is_q?t:b.slot[t];
 if (dst<0) return;
 if (hd<HQ+HKV){
  VecBF8 w;w.bits=(is_q?b.qw:b.kw)[lane];
  x=norm_rope32(x,w,b.cs+int64_t(b.pos[t])*32,b.eps,lane,0xffffu<<(threadIdx.x&16));
 }
 if (is_q){ b.q[(int64_t(t)*HQ+hd)*16+lane]=x.bits;return;}
 bool is_k=(hd<HQ+HKV);
 int kvh=is_k?(hd-HQ):(hd-HQ-HKV);
 int64_t sv=(int64_t(dst)*HKV+kvh)*16+lane;
 if constexpr (KvBf16){
  reinterpret_cast<uint4*>(is_k?b.k:b.v)[sv]=x.bits;
 } else {
  const float*ds=is_k?b.kd:b.vd;
  float sc=ds?ds[kvh]:1.f;
  reinterpret_cast<uint64_t*>(is_k?b.k:b.v)[sv]=qfp8x8(x,sc>0.f?rcp_approx(sc):1.f);
 }
}
template<int Rows,int HQ,int HKV,bool KvBf16>
__global__ void __cluster_dims__(8,1,1) qkv_cluster_k(QkvProj a,QkvWriter b){
 constexpr int kBlk=8,kGpb=kKb/kBlk,kTB=(128+Rows)*128,kRpr=Rows/kBlk;
 __shared__ __align__(1024) U8 stor[2*kTB];
 __shared__ __align__(16) BF rnd[kRpr][128];
 auto cl=cg::this_cluster();
 int cid=cl.block_rank(),tid=threadIdx.x,hd=blockIdx.y,base=blockIdx.z*Rows;
 float acc[Rows/2]={};
 stage_qkv<Rows>(stor,a,hd,base,cid*kGpb);
 #pragma unroll
 for (int i=0;i<kGpb;++i){
  int g=cid*kGpb+i;
  U8*tile=stor+(i&1)*kTB;
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (i+1<kGpb) stage_qkv<Rows>(stor+((i+1)&1)*kTB,a,hd,base,g+1);
  float part[Rows/2];
  fp8_dot<Rows>(part,desc_sw128(tile+(tid>>7)*64*128),desc_sw128(tile+128*128));
  float sw=a.ws[hd*kKb+g];
  #pragma unroll
  for (int j=0;j<Rows/2;++j){
   int t=base+8*(j>>2)+2*(tid&3)+(j&1);
   float sx=(t<a.tokens)?a.xs[t*kKb+g]:0.f;
   acc[j]=__fmaf_rn(part[j],__fmul_rn(sx,sw),acc[j]);
  }
 }
 __syncthreads();
 float*part=reinterpret_cast<float*>(stor);
 #pragma unroll
 for (int j=0;j<Rows/2;++j){
  int row=8*(j>>2)+2*(tid&3)+(j&1);
  int col=(tid>>5)*16+((tid&31)>>2)+(j&2)*4;
  part[row*128+col]=acc[j];
 }
 cl.sync();
 #pragma unroll
 for (int r=tid>>7;r<kRpr;r+=2){
  int row=r*kBlk+cid,col=tid&127;
  float sum=0.f;
  #pragma unroll
  for (int s=0;s<kBlk;++s) sum=__fadd_rn(sum,cl.map_shared_rank(part,s)[row*128+col]);
  rnd[r][col]=__float2bfloat16_rn(sum);
 }
 cl.sync();
 int r=tid>>4,t=base+r*kBlk+cid;
 if (r<kRpr&&t<a.tokens){
  VecBF8 x;x.bits=reinterpret_cast<const uint4*>(rnd[r])[tid&15];
  write_kv<HQ,HKV,KvBf16>(b,x,t,hd,tid&15);
 }
}
template<int HQ,int HKV,bool BF16>
static cudaError_t launch_qkv(QkvProj a,QkvWriter b,cudaStream_t st){
 cudaLaunchConfig_t cfg{};
 cfg.gridDim=dim3(8,HQ+2*HKV,(a.tokens+23)/24);
 cfg.blockDim=dim3(256);
 cfg.stream=st;
 auto fn=a.tokens<=8?qkv_cluster_k<8,HQ,HKV,BF16>:
     a.tokens<=16?qkv_cluster_k<16,HQ,HKV,BF16>:qkv_cluster_k<24,HQ,HKV,BF16>;
 auto err=cudaLaunchKernelEx(&cfg,fn,a,b);
 return err==cudaSuccess?cudaPeekAtLastError():err;
}
DI void mma4(float*d,unsigned a,unsigned b,unsigned c,
     unsigned e,unsigned x,unsigned y){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
     : "r"(a), "r"(b), "r"(c), "r"(e), "r"(x), "r"(y));
}
template<int Rows,int Chunks,int kTG=6*Chunks>
__global__ __launch_bounds__(128) void lowt_o32_k(
  const U8*__restrict__ x,const float*__restrict__ xs,
  const U8*__restrict__ w,const float*__restrict__ ws,BF*__restrict__ out,int m){
 cudaTriggerProgrammaticLaunchCompletion();
 constexpr int kCG=6,kK=kTG*kG,kBN=32;
 __shared__ __align__(128) union { U8 w[kBN*kCG*kG];float hi[Rows/2][64];} s;
 __shared__ __align__(128) U8 act[Rows*kCG*kG];
 int tid=threadIdx.x,lane=tid&31,spl=tid>>6,sub=tid&63;
 int bn=blockIdx.x*kBN,bm=blockIdx.y*Rows;
 int c=((tid>>5)&1)*16+(lane>>2),pair=(lane&3)*2;
 float acc[Rows/2]={};
 #pragma unroll
 for (int ch=0;ch<Chunks;++ch){
  if constexpr (Chunks>1) if (ch>0) __syncthreads();
  #pragma unroll
  for (int i=0;i<3;++i){
   int lg=spl*3+i,g=ch*kCG+lg;
   if constexpr(kTG!=6*Chunks) if(g>=kTG) continue;
   #pragma unroll
   for (int r=sub>>3;r<kBN;r+=8){
    int b=(sub&7)*16;
    cp16(s.w+lg*kBN*kG+sw128(r,b),w+size_t(bn+r)*kK+g*kG+b,true);
   }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  #pragma unroll
  for (int i=0;i<3;++i){
   int lg=spl*3+i,g=ch*kCG+lg;
   if constexpr(kTG!=6*Chunks) if(g>=kTG) continue;
   for (int idx=sub;idx<Rows*8;idx+=64){
    int r=idx>>3,b=(idx&7)*16;
    bool ok=(bm+r)<m;
    cp16(act+lg*Rows*kG+sw128(r,b),ok?(x+size_t(bm+r)*kK+g*kG+b):x,ok);
   }
  }
  asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  #pragma unroll
  for (int i=0;i<3;++i){
   int lg=spl*3+i,g=ch*kCG+lg;
   if constexpr(kTG!=6*Chunks) if(g>=kTG) continue;
   float dot[Rows/2]={};
   const U8*wt=s.w+lg*kBN*kG,*xt=act+lg*Rows*kG;
   auto ld32=[](const U8*t,int r,int b){ return*reinterpret_cast<const uint32_t*>(t+sw128(r,b));};
   #pragma unroll
   for (int kk=0;kk<kG;kk+=32){
    int off=kk+(lane&3)*4;
    unsigned w0=ld32(wt,c,off),w1=ld32(wt,c+8,off);
    unsigned w2=ld32(wt,c,off+16),w3=ld32(wt,c+8,off+16);
    #pragma unroll
    for (int j=0;j<Rows/2;j+=4){
     int row=j*2+(lane>>2);
     unsigned b0=ld32(xt,row,off),b1=ld32(xt,row,off+16);
     mma4(dot+j,w0,w1,w2,w3,b0,b1);
    }
   }
   float sw=ws[(bn/kG)*kTG+g];
   #pragma unroll
   for (int j=0;j<Rows/2;++j){
    int r=bm+(j>>2)*8+pair+(j&1);
    float sx=(r<m)?xs[size_t(r)*kTG+g]:0.f;
    acc[j]=fmaf(dot[j],sx*sw,acc[j]);
   }
  }
 }
 __syncthreads();
 if (spl){
  #pragma unroll
  for (int j=0;j<Rows/2;++j) s.hi[j][tid-64]=acc[j];
 }
 __syncthreads();
 if (!spl){
  #pragma unroll
  for (int j=0;j<Rows/2;++j){
   int r=bm+(j>>2)*8+pair+(j&1),n=bn+c+((j>>1)&1)*8;
   if (r<m) out[size_t(r)*kH+n]=__float2bfloat16_rn(__fadd_rn(acc[j],s.hi[j][tid]));
  }
 }
}
template<int Rows,int Ch>
__global__ void __maxnreg__(64) lowt_o_k(
  const U8*__restrict__ x,const float*__restrict__ xs,
  const U8*__restrict__ w,const float*__restrict__ ws,BF*__restrict__ out,int m){
 cudaTriggerProgrammaticLaunchCompletion();
 constexpr int BN=16,TG=6*Ch,K=TG*kG,NT=Rows*8;
 constexpr int Stages=Ch==2&&Rows<=16?1:Ch,G=TG/Stages;
 constexpr int Pitch=BN+4,Planes=2;
 __shared__ __align__(128) union {
  U8 tile[G*(BN+Rows)*kG];
  float sums[Planes][Rows][Pitch];
 } sm;
 int tid=threadIdx.x,lane=tid&31,side=(tid>>5)&1;
 int bn=blockIdx.x*BN,bm=blockIdx.y*Rows;
 int r0=(tid>>6)*8;
 float acc[4]={};
 #pragma unroll 2
 for (int stage=0;stage<Stages;++stage){
  if (stage) __syncthreads();
  constexpr int Batches=G*BN>16*Rows?2:1,Batch=G*BN*8/Batches;
  #pragma unroll
  for (int batch=0;batch<Batches;++batch){
   #pragma unroll
   for (int p=tid+batch*Batch;p<(batch+1)*Batch;p+=NT){
    int lg=p/(BN*8),r=(p>>3)%BN,b=(p&7)*16;
    int g=stage*G+lg;
    cp16(sm.tile+lg*BN*kG+sw128(r,b),w+(bn+r)*K+g*kG+b,true);
   }
   asm volatile("cp.async.commit_group;" ::: "memory");
  }
  U8*act=sm.tile+G*BN*kG;
  #pragma unroll
  for (int lg=0;lg<G;++lg){
   int g=stage*G+lg,r=tid>>3,b=(tid&7)*16;
   bool ok=bm+r<m;
   cp16(act+lg*Rows*kG+sw128(r,b),ok?x+size_t(bm+r)*K+g*kG+b:x,ok);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  float scale[G/Planes][2];
  int row=bm+r0+(lane&3)*2;
  #pragma unroll
  for (int i=0;i<G/Planes;++i){
   int lg=(i/3)*6+side*3+i%3;
   int g=stage*G+lg;
   float sw=ws[(bn/kG)*TG+g];
   #pragma unroll
   for (int j=0;j<2;++j)
    scale[i][j]=(row+j<m)?__fmul_rn(xs[size_t(row+j)*TG+g],sw):0.f;
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  #pragma unroll
  for (int i=0;i<G/Planes;++i){
   int lg=(i/3)*6+side*3+i%3;
   float d[4]={};
   #pragma unroll (Stages>1?1:4)
   for (int k=0;k<kG;k+=32){
    unsigned wa=saddr(sm.tile+lg*BN*kG+sw128((lane&15),k+(lane&16)));
    unsigned xa=saddr(act+lg*Rows*kG+sw128(r0+(lane&7),k+(lane&8)*2));
    unsigned w0,w1,w2,w3,x0,x1;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
     : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "r"(wa) : "memory");
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
     : "=r"(x0), "=r"(x1) : "r"(xa) : "memory");
    mma4(d,w0,w1,w2,w3,x0,x1);
   }
   #pragma unroll
   for (int j=0;j<4;++j)
    acc[j]=__fmaf_rn(d[j],scale[i][j&1],acc[j]);
  }
 }
 __syncthreads();
 #pragma unroll
 for (int j=0;j<4;++j)
  sm.sums[side][r0+2*(lane&3)+(j&1)]
     [(lane>>2)+(j>>1)*8]=acc[j];
 __syncthreads();
 int r=tid/(BN/4),c=(tid*4)%BN;
 if (r>=Rows||bm+r>=m) return;
 size_t offset=size_t(bm+r)*kH+bn+c;
 float4 a=*reinterpret_cast<const float4*>(&sm.sums[0][r][c]);
 float4 b=*reinterpret_cast<const float4*>(&sm.sums[1][r][c]);
 FourBF16 v{{__float2bfloat16_rn(__fadd_rn(a.x,b.x)),__float2bfloat16_rn(__fadd_rn(a.y,b.y)),
     __float2bfloat16_rn(__fadd_rn(a.z,b.z)),__float2bfloat16_rn(__fadd_rn(a.w,b.w))}};
 *reinterpret_cast<FourBF16*>(out+offset)=v;
}
template<int W,bool Quant>
__global__ void post_sink_k(const BF*__restrict__ q,const BF*__restrict__ sink,
     const BF*__restrict__ o,const float*__restrict__ lse,
     void*__restrict__ out_buf,float*__restrict__ sc,
     int64_t groups,int qlen,int hq,int qpkv,int spitch,
     int64_t ob,int64_t ot,int64_t oh,
     int64_t lb,int64_t lh,int64_t lt,float sm_scale){
 int64_t grp=int64_t(blockIdx.x)*W+(threadIdx.x>>5);
 if (grp>=groups) return;
 int lane=threadIdx.x&31,hd=int(grp%hq);
 int64_t row=grp/hq,b=row/qlen;int tok=int(row%qlen);
 FourBF16 q4=reinterpret_cast<const FourBF16*>(q)[grp*32+lane];
 FourBF16 k4=reinterpret_cast<const FourBF16*>(sink)[(hd/qpkv)*32+lane];
 float p[4];
 #pragma unroll
 for (int i=0;i<4;++i) p[i]=__fmul_rn(__bfloat162float(q4.v[i]),__bfloat162float(k4.v[i]));
 float dot=((p[0]+p[1])+p[2])+p[3];
 #pragma unroll
 for (int d=16;d;d>>=1) dot+=__shfl_xor_sync(kMask,dot,d);
 float l=lse[b*lb+hd*lh+tok*lt];
 float fac=__fdiv_rn(1.f,1.f+expf(__fmul_rn(dot,sm_scale)-l));
 FourBF16 o4=reinterpret_cast<const FourBF16*>(o+b*ob+tok*ot+hd*oh)[lane];
 if constexpr (!Quant){
  FourBF16 out4;
  #pragma unroll
  for (int i=0;i<4;++i) out4.v[i]=__float2bfloat16_rn(__bfloat162float(o4.v[i])*fac);
  reinterpret_cast<FourBF16*>(out_buf)[grp*32+lane]=out4;
 } else {
  float v[4],mx=1e-10f;
  #pragma unroll
  for (int i=0;i<4;++i){
   v[i]=__bfloat162float(__float2bfloat16_rn(__bfloat162float(o4.v[i])*fac));
   mx=fmaxf(mx,fabsf(v[i]));
  }
  #pragma unroll
  for (int d=16;d;d>>=1) mx=fmaxf(mx,__shfl_xor_sync(kMask,mx,d));
  float mul=__fdividef(448.f,mx);
  uint32_t pk=0u;
  #pragma unroll
  for (int i=0;i<4;++i) pk|=uint32_t(__nv_fp8_e4m3(v[i]*mul).__x)<<(8*i);
  reinterpret_cast<uint32_t*>(out_buf)[grp*32+lane]=pk;
  if (!lane) sc[spitch>0?(hd*int64_t(spitch)+row):(row*hq+hd)]=mx*(1.f/448.f);
 }
}
}
namespace apex {
extern "C" int apex_qkv_rope_kv_prepare() {
 auto ok1=[](auto fn,int hds){
  cudaLaunchConfig_t cfg{};cfg.gridDim=dim3(8,hds,1);cfg.blockDim=dim3(256);
  int res=0;
  return cudaOccupancyMaxActiveClusters(&res,fn,&cfg)==cudaSuccess&&res>0;
 };
 using namespace apex::dense;
 auto ready=[&]<int Q,int K>(){
  constexpr int n=Q+2*K;
  return ok1(qkv_cluster_k<8,Q,K,false>,n)&&ok1(qkv_cluster_k<8,Q,K,true>,n)&&
     ok1(qkv_cluster_k<16,Q,K,false>,n)&&ok1(qkv_cluster_k<16,Q,K,true>,n)&&
     ok1(qkv_cluster_k<24,Q,K,false>,n)&&ok1(qkv_cluster_k<24,Q,K,true>,n);
 };
 bool ok=ready.operator()<6,1>()&&ready.operator()<12,2>();
 if (!ok){ cudaGetLastError();return cudaErrorLaunchOutOfResources;}
 return cudaSuccess;
}
extern "C" int apex_qkv_rope_kv(
  int world,const void*x_fp8,const float*sx,const LayerWeights*w,const float*cs,
  const int32_t*pos,const int32_t*slot,void*q_out,void*k_cache,void*v_cache,
  const float*kd,const float*vd,int T,cudaStream_t st){
 if ((world !=4&&world !=8)||!x_fp8||!sx||!w||!w->w_qkv||!w->s_qkv||
   !w->q_norm||!w->k_norm||!cs||!pos||!slot||!q_out||!k_cache||!v_cache||
   T<1||T>256||((uintptr_t(x_fp8)|uintptr_t(w->w_qkv)|uintptr_t(q_out)|
   uintptr_t(w->q_norm)|uintptr_t(w->k_norm))&15u)||
   ((uintptr_t(k_cache)|uintptr_t(v_cache))&(w->kv_is_bf16?15u:7u)))
  return cudaErrorInvalidValue;
 using namespace dense;
 QkvProj p{(const U8*)x_fp8,(const U8*)w->w_qkv,sx,w->s_qkv,T};
 QkvWriter wr{(uint4*)q_out,k_cache,v_cache,(const uint4*)w->q_norm,
     (const uint4*)w->k_norm,cs,kd,vd,pos,slot,kEps};
 auto run=[&]<int K>(){
  return w->kv_is_bf16?launch_qkv<6*K,K,true>(p,wr,st):launch_qkv<6*K,K,false>(p,wr,st);
 };
 return world==8?run.operator()<1>():run.operator()<2>();
}
extern "C" int apex_lowt_o(int world, const void* q8, const float* qs, const void* wo,
     const float*so,void*out,int T,cudaStream_t st){
 if ((world !=4&&world !=8)||!q8||!qs||!wo||!so||!out||T<1||
   ((uintptr_t(q8)|uintptr_t(wo)|uintptr_t(out))&15u))
  return cudaErrorInvalidValue;
 auto*x=(const U8*)q8,*w=(const U8*)wo;auto*y=(__nv_bfloat16*)out;
 using namespace apex::dense;
 if(world==8){
  if(T<=8) lowt_o32_k<8,1><<<96,128,0,st>>>(x,qs,w,so,y,T);
  else if(T<=11) lowt_o32_k<16,1><<<96,128,0,st>>>(x,qs,w,so,y,T);
  else if(T<=16) lowt_o_k<16,1><<<192,128,0,st>>>(x,qs,w,so,y,T);
  else if(T<=24) lowt_o_k<24,1><<<192,192,0,st>>>(x,qs,w,so,y,T);
  else lowt_o_k<32,1><<<dim3(192,1+(T-1)/32),256,0,st>>>(x,qs,w,so,y,T);
 } else {
  if(T<=8) lowt_o_k<8,2><<<192,64,0,st>>>(x,qs,w,so,y,T);
  else if(T<=16) lowt_o_k<16,2><<<192,128,0,st>>>(x,qs,w,so,y,T);
  else if(T<=19) lowt_o_k<24,2><<<192,192,0,st>>>(x,qs,w,so,y,T);
  else lowt_o32_k<24,2><<<dim3(96,1+(T-1)/24),128,0,st>>>(x,qs,w,so,y,T);
 }
 return cudaPeekAtLastError();
}
extern "C" int apex_lowt_o_split3(int K,const void* q8,const float* qs,const void* wo,
     const float*so,void*out,int T,cudaStream_t st){
 if(!q8||!qs||!wo||!so||!out||T<1||T>16||
  ((uintptr_t(q8)|uintptr_t(wo)|uintptr_t(out))&15u)) return cudaErrorInvalidValue;
 auto x=(const U8*)q8,w=(const U8*)wo;
 auto y=(__nv_bfloat16*)out;
 if(K==768||K==1536) return apex_lowt_o(6144/K,q8,qs,wo,so,out,T,st);
 if(K==512) dense::lowt_o32_k<16,1,4><<<96,128,0,st>>>(x,qs,w,so,y,T);
 else if(K==1024) dense::lowt_o32_k<16,2,8><<<96,128,0,st>>>(x,qs,w,so,y,T);
 else return cudaErrorInvalidValue;
 return cudaPeekAtLastError();
}
extern "C" int apex_post_sink_quant(
  const void*q,const void*sink,const void*o,const float*lse,void*out,float*sc,
  int b,int qlen,int hq,int hkv,int spitch,int64_t ob,int64_t ot,int64_t oh,
  int64_t lb,int64_t lh,int64_t lt,float sm_scale,cudaStream_t st){
 int64_t rows=int64_t(b)*qlen;bool qnt=(sc !=nullptr);
 if (!q||!sink||!o||!lse||!out||b<=0||qlen<=0||hq<=0||hkv<=0||
   (hq%hkv)||spitch<0||(spitch>0&&(spitch<rows||(spitch&3)))||
   rows>INT32_MAX/hq||((ob|ot|oh)&3)||
   ((uintptr_t(q)|uintptr_t(sink)|uintptr_t(o))&7u)||
   (uintptr_t(out)&(qnt?3u:7u)))
  return cudaErrorInvalidValue;
 int64_t grps=rows*hq;
 auto go=[&]<bool Q>(){
  using namespace dense;
  auto fn=grps<=128?post_sink_k<1,Q>:post_sink_k<4,Q>;
  int n=grps<=128?1:4;
  fn<<<(grps+n-1)/n,32*n,0,st>>>((const BF*)q,(const BF*)sink,(const BF*)o,lse,
    out,sc,grps,qlen,hq,hq/hkv,spitch,ob,ot,oh,lb,lh,lt,sm_scale);
 };
 if (qnt) go.operator()<true>();else go.operator()<false>();
 return cudaGetLastError();
}
}
