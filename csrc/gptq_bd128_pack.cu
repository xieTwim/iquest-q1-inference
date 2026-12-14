#include "quant_online.cu"
namespace apex::quant {
__device__ int at(int i,int j){return j*(j+1)/2+i;}
template<int B,bool Unit=false> __global__ void factor(const float* h,float* u,float damp){
  __shared__ float r[B*(B+1)/2],m;
  __shared__ int bad;
  int i=threadIdx.x;
  h+=size_t(blockIdx.x)*B*B;
  u+=size_t(blockIdx.x)*B*B;
  if(!i){
    float t=0;
    for(int k=0;k<B;k++) t+=h[k*(B+1)]/B;
    m=t;
  }
  __syncthreads();
  for(int a=0;a<3 && m>0 && isfinite(m);a++){
    if(!i) bad=0;
    __syncthreads();
    for(int j=B-1;j>=0;j--){
      float v=0;
      if(i<=j){
        v=h[i*B+j]+(i==j?m*damp:0.f);
        for(int k=B-1;k>j;k--) v=fmaf(-r[at(i,k)],r[at(j,k)],v);
        if(i==j){
          if(!(v>1e-8f*m && isfinite(v))) bad=1;
          r[at(j,j)]=sqrtf(v);
        }
      }
      __syncthreads();
      if(bad) break;
      if(i<j) r[at(i,j)]=v/r[at(j,j)];
      __syncthreads();
    }
    if(!bad){
      for(int j=B-1;j>=0;j--){
        float v=i==j;
        for(int k=j+1;k<=i;k++) v=fmaf(-r[at(j,k)],u[k*B+i],v);
        u[j*B+i]=v/r[at(j,j)];
        __syncthreads();
      }
      if constexpr(Unit) {
        for(int j=0;j<=i;j++) u[j*B+i]=i==j?1.f:u[j*B+i]*r[at(j,j)];
      }
      return;
    }
    damp=fmaxf(10*damp,a?.01f:.0001f);
    __syncthreads();
  }
  for(int j=0;j<B;j++) u[j*B+i]=i==j;
}
template<int B> __global__ void gram_bd(const BF* x,const int* ids,float* h,int n,int cols,int E){
  int t=threadIdx.x,i=blockIdx.x*16+t%16,j=blockIdx.y*16+t/16,b=blockIdx.z%(cols/B);
  if(blockIdx.y>blockIdx.x) return;
  int off=b*B*B+i*B+j;
  x+=b*B;
  if(E>1){
    for(int k=blockIdx.z/(cols/B);k<n;k+=gridDim.z/(cols/B)){
      int e=ids[k];
      if(unsigned(e)<unsigned(E)){
        float* p=h+size_t(e)*cols*B;
        float z=float(x[k*cols+i])*float(x[k*cols+j]);
        atomicAdd(p+off,z);
        if(blockIdx.x!=blockIdx.y) atomicAdd(p+b*B*B+j*B+i,z);
      }
    }
    return;
  }
  __shared__ float l[16][16],r[16][16];
  float v=h[off];
  for(int k=0;k<n;k+=16){
    int p=k+t/16;
    bool live=p<n && (!ids || unsigned(ids[p])<256);
    l[t/16][t%16]=live?float(x[p*cols+i]):0;
    r[t/16][t%16]=live?float(x[p*cols+blockIdx.y*16+t%16]):0;
    __syncthreads();
    #pragma unroll
    for(int q=0;q<16;q++) v=fmaf(l[q][t%16],r[q][t/16],v);
    __syncthreads();
  }
  h[off]=v;
  if(blockIdx.x!=blockIdx.y) h[b*B*B+j*B+i]=v;
}
template<int F,int B> __device__ void adjust(float (&v)[4],float s,const float* u,int lane,unsigned mask){
  float inv=1.f/s;
  #pragma unroll 1
  for(int p=0;p<B/4;p++){
    #pragma unroll
    for(int a=0;a<4;a++){
      int j=p*4+a;
      float err=0;
      if(lane==p){
        float x=v[a]*inv,q;
        if constexpr(F==0) q=fminf(7.f,fmaxf(-8.f,floorf(x+.5f)));
        else q=copysignf(qmag<F>(fabsf(x)),x);
        err=(v[a]-q*s)/u[j*B+j];
      }
      err=__shfl_sync(mask,err,p,B/4);
      if(lane>=p){
        float4 f=((const float4*)(u+j*B))[lane];
        #pragma unroll
        for(int k=0;k<4;k++){
          float z=((float*)&f)[k];
          if(lane*4+k>j && z!=0) v[k]=fmaf(-err,z,v[k]);
        }
      }
    }
  }
}
template<int F,bool M,bool FC> __global__ void pack_bd(const BF* g,const BF* up,uint8_t* out,
    float* sc,const uint16_t* perm,const float* u,int il,float fos){
  constexpr int B=FC?128:64,W=B/4;
  int t=threadIdx.x,l=t%W,b=blockIdx.y,S=il/64;
  int a=blockIdx.x*(256/W)+t/W;
  int e=a/(FC?2*il:kH),r=a%64,pan=a/64%2,s=a/128%S;
  int ch=s*64+r,idx=a*(FC?24:S)+b;
  unsigned m=FC?kMask:(t&16?0xffff0000u:65535u);
  float v[4];
  if constexpr(FC){
    if(perm) ch=perm[e*il+ch];
    const BF* row=up?(pan?up:g)+(e*il+ch)*kH:g+((2*e+pan)*il+ch)*kH;
    uint2 x=((const uint2*)(row+b*B))[l];
    #pragma unroll
    for(int k=0;k<4;k++) v[k]=float(((BF*)&x)[k]);
  } else {
    #pragma unroll
    for(int k=0;k<4;k++){
      int c=b*B+l*4+k;
      v[k]=float(g[size_t(a)*il+(perm?perm[e*il+c]:c)]);
    }
  }
  float z=find_scale<F,W,M>(v,m);
  if(!l) sc[idx]=z*fos*(F==kFp4?64.f:1.f);
  adjust<F,B>(v,z,u+(FC?b:e*S+b)*B*B,l,m);
  int wg=r/16*32+r%8*4+l%4;
  int tile=FC?(a/128*24+b):(a/256*S+b);
  int quad=FC?pan*256+l/16*128+wg:a/64%4*128+wg;
  emit_packed<F>(out,tile,quad,l/8%2*2+r/8%2,v,1.f/z,l,m);
}
template<bool FC> int launch_bd(const void* g,const void* up,void* out,float* s,
    const uint16_t* p,const float* u,int e,int il,int f,int mse,float fos,cudaStream_t st){
  if(!g||!out||!s||!u||e<1||e>256||(il!=192&&il!=384)) return cudaErrorInvalidValue;
  dim3 grid(e*(FC?il/4:kH/16),FC?24:il/64);
#define RUN(F,M) pack_bd<F,M,FC><<<grid,256,0,st>>>((const BF*)g,(const BF*)up,(uint8_t*)out,s,p,u,il,fos)
  if(f==kFp4){if(mse) RUN(kFp4,true); else RUN(kFp4,false);}
  else if(f==kInt4){if(mse) RUN(kInt4,true); else RUN(kInt4,false);}
  else return cudaErrorInvalidValue;
#undef RUN
  return cudaGetLastError();
}
__global__ void e9_scales(const BF* old,BF* sc,int rows,int groups,int fc){
  int i=blockIdx.x*256+threadIdx.x,row=i/groups,g=i%groups;
  int span=fc?rows/2:8;
  int tile=(row/(2*span)*(span/8)+row%span/8)*groups+g;
  sc[i]=old[tile*16+row%8*2+row/span%2];
}
template<int B> __global__ void e9_bd(const BF* w,uint8_t* out,const BF* sc,const float* u,int n){
  int t=threadIdx.x,l=t%(B/4),b=blockIdx.y;
  int id=(blockIdx.x*(1024/B)+t/(B/4))*n+b;
  unsigned mask=B==128?kMask:(t&16?0xffff0000u:65535u);
  float s=float(sc[id*(B/64)+l/16]),v[4];
  uint2 x=((const uint2*)w)[id*(B/4)+l];
  #pragma unroll
  for(int i=0;i<4;i++) v[i]=float(((BF*)&x)[i]);
  adjust<0,B>(v,s,u+b*B*B,l,mask);
  unsigned word=0;
  #pragma unroll
  for(int i=0;i<4;i++){
    float y=v[i]*(1.f/s);
    word|=unsigned(int(fminf(7.f,fmaxf(-8.f,floorf(y+.5f))))+8)<<(4*i);
  }
  ((uint16_t*)out)[id*(B/4)+l]=uint16_t(word);
}
}
extern "C" {
int apex_gptq_invert_blocks_f32(const float* h,float* u,int n,int B,float damp,cudaStream_t st){
  using namespace apex::quant;
  if(!h||!u||n<1||!(damp>=0)||!std::isfinite(damp)) return cudaErrorInvalidValue;
  if(B==128) factor<128><<<n,128,0,st>>>(h,u,damp);
  else if(B==64) factor<64><<<n,64,0,st>>>(h,u,damp);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
int apex_dense_inverse(float* gram,int cols,cudaStream_t st){
  if(!gram || (cols!=768 && cols!=1536 && cols!=3072)) return cudaErrorInvalidValue;
  apex::quant::factor<128,true><<<cols/128,128,0,st>>>(gram,gram,.01f);
  return cudaGetLastError();
}
int apex_dense_gram(const void* x,float* h,int n,int cols,cudaStream_t st){
  using namespace apex::quant;
  if(!x || !h || n<1 || (cols!=768 && cols!=1536 && cols!=kH)) return cudaErrorInvalidValue;
  gram_bd<128><<<dim3(8,8,cols/128),256,0,st>>>((const BF*)x,nullptr,h,n,cols,1);
  return cudaGetLastError();
}
int apex_accum_gram_bd128_bf16(const void* x,float* h,int n,cudaStream_t st){
  using namespace apex::quant;
  if(!x||!h||n<1||n>0x7fffffff/kH) return cudaErrorInvalidValue;
  gram_bd<128><<<dim3(8,8,24),256,0,st>>>((const BF*)x,nullptr,h,n,kH,1);
  return cudaGetLastError();
}
int apex_accum_gram_bd64_bf16(const void* x,const int* ids,float* h,int n,int il,int E,cudaStream_t st){
  using namespace apex::quant;
  if(!x||!h||n<1||(il!=192&&il!=384)||n>0x7fffffff/il||E<1||E>256||(!ids&&E>1))
    return cudaErrorInvalidValue;
  gram_bd<64><<<dim3(4,4,il/64*(E==1?1:32)),256,0,st>>>((const BF*)x,ids,h,n,il,E);
  return cudaGetLastError();
}
int apex_pack_moe_w13_gptq_bd128_bf16(const void* g,const void* up,void* out,float* s,
    const uint16_t* p,const float* u,int e,int il,int f,int mse,cudaStream_t st){
  return apex::quant::launch_bd<true>(g,up,out,s,p,u,e,il,f,mse,1.f,st);
}
int apex_pack_moe_w2_gptq_bd64_bf16(const void* w,void* out,float* s,const uint16_t* p,
    const float* u,int e,int il,int f,int mse,float fos,cudaStream_t st){
  return apex::quant::launch_bd<false>(w,nullptr,out,s,p,u,e,il,f,mse,fos,st);
}
int apex_e9_scales(const void* old,void* dst,int E,int rows,int cols,int fc,cudaStream_t st){
  using namespace apex::quant;
  if(E<1 || E>256 || (fc?(rows!=384&&rows!=768)||cols!=kH:rows!=kH||(cols!=192&&cols!=384)))
    return cudaErrorInvalidValue;
  int n=E*rows*(cols/64);
  if(!old||!dst||n%256) return cudaErrorInvalidValue;
  e9_scales<<<n/256,256,0,st>>>((const BF*)old,(BF*)dst,rows,cols/64,fc);
  return cudaGetLastError();
}
int apex_e9_bd(const void* w,uint8_t* q,const void* s,const float* u,int rows,int cols,int fc,cudaStream_t st){
  using namespace apex::quant;
  if(!w||!q||!s||!u||rows<=0||rows%16||cols<=0||cols%(fc?128:64)) return cudaErrorInvalidValue;
  if(fc) e9_bd<128><<<dim3(rows/8,cols/128),256,0,st>>>((const BF*)w,q,(const BF*)s,u,cols/128);
  else e9_bd<64><<<dim3(rows/16,cols/64),256,0,st>>>((const BF*)w,q,(const BF*)s,u,cols/64);
  return cudaGetLastError();
}
}
