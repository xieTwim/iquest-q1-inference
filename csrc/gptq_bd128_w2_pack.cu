#include "tp_moe_w2_v2.cuh"
namespace apex::w2g64 {
using BF = __nv_bfloat16;
constexpr int H=3072;
constexpr unsigned ALL=0xffffffffu;
__device__ __forceinline__ unsigned code(float x,float s){
  float v=__fadd_rn(__fdiv_rn(x,s),1.5f);
  return __float2int_rn(fminf(fmaxf(v,0.f),3.f));
}
__device__ __forceinline__ float sum16(float x,unsigned mask){
  #pragma unroll
  for(int i=1;i<16;i*=2) x+=__shfl_xor_sync(mask,x,i,16);
  return x;
}
__device__ __forceinline__ float scale64(const float (&v)[4],unsigned mask){
  float a=0;
  #pragma unroll
  for(int k=0;k<4;k++) a=fmaxf(a,fabsf(v[k]));
  #pragma unroll
  for(int i=1;i<16;i*=2) a=fmaxf(a,__shfl_xor_sync(mask,a,i,16));
  float best=__int_as_float(0x7f800000),s=1;
  #pragma unroll 1
  for(int t=0;t<7;t++){
    float z;
    if(t<5){
      z=a*(t==0?float(.50/1.5):t==1?float(.62/1.5):t==2?float(.75/1.5):
           t==3?float(.88/1.5):float(1./1.5));
    }else{
      float wq=0,qq=0;
      #pragma unroll
      for(int k=0;k<4;k++){
        float q=code(v[k],s)-1.5f;
        wq+=__fmul_rn(q,v[k]);
        qq+=q*q;
      }
      z=__fdiv_rn(sum16(wq,mask),sum16(qq,mask));
    }
    z=float(__float2bfloat16_rn(fmaxf(z,1e-20f)));
    float err=0;
    #pragma unroll
    for(int k=0;k<4;k++){
      float d=v[k]-(code(v[k],z)-1.5f)*z;
      err+=__fmul_rn(d,d);
    }
    err=sum16(err,mask);
    if(err<best){best=err;s=z;}
  }
  return s;
}
__device__ __forceinline__ void encode(float (&v)[4],const float* u,int l,uint8_t* out,BF* sc){
  float s=1;
  unsigned byte=0;
  #pragma unroll 1
  for(int half=0;half<2;half++){
    if(l/16==half){
      s=scale64(v,half?0xffff0000u:0xffffu);
      if(!(l%16)) sc[half]=__float2bfloat16_rn(s);
    }
    #pragma unroll 1
    for(int p=16*half;p<16*half+16;p++){
      #pragma unroll
      for(int k=0;k<4;k++){
        int j=p*4+k;
        float e=0;
        if(l==p){
          unsigned q=code(v[k],s);
          byte|=q<<(2*k);
          e=__fdiv_rn(v[k]-(q-1.5f)*s,u[j*129]);
        }
        e=__shfl_sync(ALL,e,p);
        if(l>=p){
          const float* r=u+j*128+l*4;
          #pragma unroll
          for(int a=0;a<4;a++)
            if(l*4+a>j && r[a]!=0) v[a]=fmaf(-e,r[a],v[a]);
        }
      }
    }
  }
  out[l]=uint8_t(byte);
}
__global__ void pack(const BF* g,const BF* up,uint8_t* out,BF* sc,
                      const uint16_t* perm,const float* u,int il){
  int t=threadIdx.x,l=t%32,b=blockIdx.y,row=blockIdx.x*8+t/32;
  int e=row/(2*il),panel=row/il%2,ch=row%il;
  if(perm) ch=perm[e*il+ch];
  const BF* w=up?(panel?up:g)+(e*il+ch)*H:g+((2*e+panel)*il+ch)*H;
  float v[4];
  #pragma unroll
  for(int k=0;k<4;k++) v[k]=float(w[b*128+l*4+k]);
  int id=row*24+b;
  encode(v,u+b*128*128,l,out+id*32,sc+id*2);
}
}
extern "C" int apex_pack_moe_w13_w2g64_gptq_bd128_bf16(
    const void* g,const void* up,void* out,void* sc,const uint16_t* perm,
    const float* U_in_128,int E,int il,cudaStream_t st){
  using namespace apex::w2g64;
  if(!g||!out||!sc||!U_in_128||E<1||E>256||(il!=192&&il!=384))
    return cudaErrorInvalidValue;
  pack<<<dim3(E*il/4,24),256,0,st>>>((const BF*)g,(const BF*)up,(uint8_t*)out,
                                     (BF*)sc,perm,U_in_128,il);
  return cudaGetLastError();
}
namespace apex::w2g64 {
__device__ __forceinline__ unsigned spread(unsigned x) {
  return (x&0x33u)|((x&0xccu)<<14);
}
__device__ __forceinline__ unsigned interleave(unsigned a,unsigned b) {
  return spread(a)|(spread(b)<<2)|(spread(a>>8)<<8)|(spread(b>>8)<<10);
}
__global__ void retile(const unsigned* src,const unsigned* sc,uint4* dst,uint2* scales,int il) {
  int i=blockIdx.x*128+threadIdx.x;
  int tile=i/32,b=tile%24,r=tile/24*8+(i/4)%8,l=i%4;
  int id=((r/il)*il+r)*24+b;
  int up=id+il*24;
  unsigned a=src[id*8+l],c=src[id*8+4+l];
  unsigned g=src[up*8+l],h=src[up*8+4+l];
  dst[i]={interleave(a,g),interleave(a>>16,g>>16),
          interleave(c,h),interleave(c>>16,h>>16)};
  if(!l) {
    unsigned s=sc[id],t=sc[up];
    scales[i/4]={(s&65535u)|(t<<16),(s>>16)|(t&0xffff0000u)};
  }
}
}
extern "C" int apex_w2_retile(const void* q,const void* s,void* out,void* os,
                                int E,int il,cudaStream_t st) {
  if(!q||!s||!out||!os||E<1||E>256||(il!=192&&il!=384)) return cudaErrorInvalidValue;
  apex::w2g64::retile<<<E*il*3/4,128,0,st>>>((const unsigned*)q,(const unsigned*)s,
                                              (uint4*)out,(uint2*)os,il);
  return cudaGetLastError();
}
namespace f40 {
constexpr int H=3072;
#define D __device__ __forceinline__
D void had128(float* v,int lane) {
    #pragma unroll
    for(int d=1;d<4;d*=2) {
        #pragma unroll
        for(int i=0;i<4;i++) if(!(i&d)) {
            float a=v[i],b=v[i+d];
            v[i]=a+b; v[i+d]=a-b;
        }
    }
    #pragma unroll
    for(int d=1;d<32;d*=2) {
        #pragma unroll
        for(int i=0;i<4;i++)
            v[i]=__shfl_xor_sync(~0u,v[i],d)+((lane&d)?-v[i]:v[i]);
    }
    #pragma unroll
    for(int i=0;i<4;i++) v[i]*=0.08838834764831845f;
}
template<bool Gate>
__global__ __launch_bounds__(128, 8) void w2_pack_had128(
    const BF* a,U* q,BF* scales,int I) {
    constexpr int B=2,G=64;
    int l=threadIdx.x%32,r=4*(blockIdx.y%2)+threadIdx.x/32;
    int tile=blockIdx.z*(Gate?I/8:H/16)+blockIdx.y/2;
    int K=Gate?H:I,k=128*blockIdx.x+4*l;
    constexpr int C=256/B;
    int base=k/C*C,len=min(C,K-base),group=(k-base)/G;
    int off=(tile*K+base)*8+r*len;
    int scidx=off/G+group;
    U word=0;
    #pragma unroll
    for(int side=0;side<2;side++) {
        int row=tile*(Gate?8:16)+r+(Gate?0:8*side);
        if(Gate) row+=(blockIdx.z+side)*I;
        uint2 raw{};
        if(k<K) raw=*reinterpret_cast<const uint2*>(a+row*K+k);
        float v[4];
        #pragma unroll
        for(int i=0;i<4;i++)
            v[i]=__bfloat162float(__ushort_as_bfloat16((i<2?raw.x:raw.y)>>(16*(i%2))));
        float s=0;
        if constexpr(Gate) {
            had128(v,l);
            #pragma unroll
            for(int i=0;i<4;i++) s=fmaxf(s,fabsf(v[i])*(2.f/3));
            #pragma unroll
            for(int d=8;d;d/=2) s=fmaxf(s,__shfl_xor_sync(~0u,s,d,16));
        } else {
            s=apex::w2g64::scale64(v,l<16?0xffffu:0xffff0000u);
        }
        BF sc=__float2bfloat16_rn(s);
        if(k<K && !(k%G)) scales[scidx*2+side]=sc;
        s=__bfloat162float(sc);
        float inv=s>0?__frcp_rn(s):0;
        #pragma unroll
        for(int i=0;i<4;i++) {
            float z=__fmul_rn(v[i],inv);
            int val=__float2int_rn(z+1.5f);
            val=min((1<<B)-1,max(0,val));
            word|=U(val)<<(16*(i%2)+B*(2*(i/2)+side));
        }
    }
    constexpr int L=4/B;
    word|=__shfl_down_sync(~0u,word,1)<<8;
    if(k<K && !(l%L)) {
        int lane=k%G/(G/4),j=k%(G/4)/(4*L);
        q[off/(4*L)+lane*(len*B/64)+group*(G*B/64)+j]=word;
    }
}
extern "C" int f40_pack(int E,int I,bool gate,const BF* a,U* q,BF* s,cudaStream_t st) {
    if((I!=192 && I!=384) || E<1 || E>256 || !a || !q || !s) return cudaErrorInvalidValue;
    dim3 grid(gate?H/128:(I+127)/128,gate?I/4:H/8,E);
    if(gate) w2_pack_had128<true><<<grid,128,0,st>>>(a,q,s,I);
    else w2_pack_had128<false><<<grid,128,0,st>>>(a,q,s,I);
    return cudaGetLastError();
}
#undef D
}
