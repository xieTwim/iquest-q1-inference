// Fused MTP recursive speculative drafting with Lamport P2P transport
// (transport protocol adapted from TensorRT-LLM / vLLM, Apache-2.0).
#include "p2p_h200.cuh"
#include "head_v2.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>
namespace apex::rt::c5 {
using B=__nv_bfloat16;
using U=unsigned;
constexpr int H=3072,V=384,N=396,EH=H*H/16*17;
#define D __device__ __forceinline__
#define K(name) __global__ void __maxnreg__(64) name(const __grid_constant__ A a)
#define EACH R for(int i=0;i<8;i++)
#define U1 _Pragma("unroll 1")
#define U2 _Pragma("unroll 2")
#define R _Pragma("unroll")
struct Mail{
 uint4 data[2][3][8][V],top[2][3][8];
 int seq[2][2];
};
struct W{uint4*w;U*s;};
struct Pair{float a,b,z;int i,j;};
struct Work{
 B x[2*H],u[2*H],qkv[4096],att[3072],o[2*H],mid[16*384];
 float res[2*H],mix[2*H],gate[512],route[16];
 int id[16];
 Pair part[2][N];
 float kv[4][12][130];
 int pos[2],tokens[2*T];
 alignas(16) B hidden[2*T*H];
 float norm[7][H],qn[128],kn[128],router[256*H];
};
struct A{
 Work*s; Mail*m[8];
 B *emb,*qkv,*o,*sink,*cache,*h;
 float *an,*ao,*mn,*mo,*qn,*kn,*router,*cs;
 DWork *draft;
 int local,*map,stripes,split;
 int *tok,*pos;
 W fc,down,head,eh;
 float *en,*hn,*fn;
 int n,tp,r,cap,k;
 float eps,scale,sa,sf;
};
static_assert(offsetof(Work,router)%16==0 && offsetof(Work,mix)%16==0);
D float sum(float x){
 R
 for(int i=16;i;i/=2)x+=__shfl_xor_sync(~0,x,i);
 return x;
}
template<int L=8>D float inv(float*x,float eps,float*buf){
 float f=0;
 R
 for(int i=0;i<L;i++)f=fmaf(x[i],x[i],f);
 int t=threadIdx.x,l=t%32;
 f=sum(f);
 if(!l)buf[t/32]=f;
 __syncthreads();
 f=sum(l<12*8/L?buf[l+(L==8?0:t/128*4)]:0.f);
 return rsqrtf(f/H+eps);
}
D void mma(float*c,U a,U b,U d,U e,U x,U y){
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
 :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
 :"r"(a),"r"(b),"r"(d),"r"(e),"r"(x),"r"(y));
}
template<int J>D U unpack(U v){
 constexpr int h=J?3:0;
 U u=(v>>(J*4-h)&(0xf000fu<<h))|0x43004300u,z;
 asm("fma.rn.bf16x2 %0,%1,%2,%3;":"=r"(z):"r"(u),
 "r"(J?0x3e003e00u:0x3f803f80u),"r"(J?0xc1c0c1c0u:0xc308c308u));
 return z;
}
D void dot(float*y,uint4 w,U sc,const B*x){
 U a[]={w.x,w.y,w.z,w.w};
 auto p=(const uint2*)(x+threadIdx.x%4*16);
 float f[4]={};
 R
 for(int j=0;j<4;j++){
  U u=a[j];
  mma(f,unpack<0>(u),unpack<1>(u),unpack<2>(u),unpack<3>(u),p[j].x,p[j].y);
 }
 R
 for(int i=0;i<4;i++)y[i]=fmaf(f[i],__uint_as_float(i<2?sc<<16:sc&0xffff0000),y[i]);
}
struct Tile{uint4 v;U sc;};
D Tile issue(W w,int i){
 int l=threadIdx.x%32;
 uint4 v;
 asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(w.w+32*i+l));
 return {v,w.s[i*8+l/4]};
}
template<int G,int S>D void pipe(float*y,W w,int i,const B*x){
 Tile u=issue(w,i);
 U2
 for(int j=1;j<G;j++){
  Tile v=issue(w,i+j*S);
  dot(y,u.v,u.sc,x+(j-1)*S*64);
  u=v;
 }
 dot(y,u.v,u.sc,x+(G-1)*S*64);
}
template<int J>D B* norm(const A&a,int b){
 __shared__ __align__(16) B y[2][H];
 __shared__ float u[8];
 int t=threadIdx.x,j=t%128,r=min(t/128,a.n-1);
 B*p=J==1?a.s->x+r*H:J==4?a.emb+a.tok[r]*H:a.h+r*H;
 float x[24];
 R
 for(int i=0;i<24;i++)x[i]=float(p[j+128*i]);
 float z=inv<24>(x,a.eps,u);
 R
 for(int i=0;i<24;i++){
  int v=j+128*i;
  y[t/128][v]=B(x[i]*z*(J==1?a.an:J==4?a.en:a.hn)[v]);
 }
 __syncthreads();
 return y[b];
}
template<int J>K(dense){
 auto s=a.s;
 int t=threadIdx.x,l=t%32,w=t/32,b=min(l/4,a.n-1);
 float f[4]={};
 if constexpr(J>=4){
  pipe<6,8>(f,a.eh,blockIdx.x*96+48*(J-4)+w,norm<J>(a,b)+w*64);
 }else{
  int c=J==2?6144/a.tp:H;
  B*m=J==2?a.o:a.qkv;
  int j=w*32+t%4*8;
  auto p=(uint4*)(m+(blockIdx.x*16+l/4)*c+j);
  uint4 u=p[0],v=p[c];
  B*x=J==1?norm<1>(a,b):s->att+b*c;
  U2
  for(;j<c;j+=256,p+=32){
   uint4 y=*(uint4*)(x+j);
   mma(f,u.x,v.x,u.y,v.y,y.x,y.y);
   mma(f,u.z,v.z,u.w,v.w,y.z,y.w);
   if(j+256<c){u=p[32];v=p[c+32];}
  }
 }
 __shared__ float tmp[8][32];
 if(!(l%4)){
  R
  for(int j=0;j<4;j++)tmp[w][l/4+j/2*8+j%2*16]=f[j];
 }
 __syncthreads();
 if(t<16*a.n){
  float z=0;
  EACH z+=tmp[i][t];
  int u=t/16*gridDim.x*16+blockIdx.x*16+t%16;
  if(J==5)s->res[u]=z;
  else (J==1?s->qkv:J==2?s->o:s->x)[u]=B(z+(J==4?s->res[u]:0));
 }
}
constexpr uint4 empty={~0u,~0u,~0u,~0u};
D void put(uint4*p,uint4 x){
 asm volatile("st.relaxed.sys.global.v4.u32 [%0],{%1,%2,%3,%4};"
 ::"l"(p),"r"(x.x),"r"(x.y),"r"(x.z),"r"(x.w):"memory");
}
D uint4 read4(uint4*p){
 uint4 v;
 asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3},[%4];"
 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
 return v;
}
D bool pending(uint4 v){return (v.x==~0u)|(v.y==~0u)|(v.z==~0u)|(v.w==~0u);}
#define TIMEOUT if(clock64()-start>30000000000ull)__trap()
D U scrub_bf16x2(U w){
 U lo=w&0xffffu, hi=w>>16;
 if((lo&0x7fffu)>=0x7f80u) lo=0;
 if((hi&0x7fffu)>=0x7f80u) hi=0;
 return lo|(hi<<16);
}
D int advance(int*p){
 int j=*p;
 *p=j==2?0:j+1;
 return j;
}
D uint4 get(uint4*p){
 auto start=clock64();
 for(;;){
  uint4 v=read4(p);
  if(v.x!=~0u&&v.y!=~0u&&v.z!=~0u&&v.w!=~0u)return v;
  TIMEOUT;
 }
}
template<int Wd,bool Vec>D void reduce(const A&a,float*x){
 int b=blockIdx.x,t=threadIdx.x,r=a.r;
 auto m=a.m[r];
 __shared__ int slot;
 if(!t)slot=advance(&m->seq[0][b]);
 uint4 v;
 EACH ((B*)&v)[i]=B(x[i]);
 v={scrub_bf16x2(v.x),scrub_bf16x2(v.y),scrub_bf16x2(v.z),scrub_bf16x2(v.w)};
 __syncthreads();
 int s=slot;
 R
 for(int j=0;j<Wd-1;j++){
  int p=(r+1+(j+t/32+b)%(Wd-1))&(Wd-1);
  put(&a.m[p]->data[b][s][r][t],v);
 }
 R
 for(int p=0;p<Wd;p++)
  if(p!=r)put(&m->data[b][s?s-1:2][p][t],empty);
 if constexpr(!Vec){
  EACH x[i]=0;
  U1
  for(int p=0;p<Wd;p++){
   uint4 z=p==r?v:get(&m->data[b][s][p][t]);
   EACH x[i]+=float(((B*)&z)[i]);
  }
 }else{
  uint4 u[Wd];
  auto start=clock64();
  for(;;){
   bool wait=false;
   R
   for(int p=0;p<Wd;p++){
    u[p]=p==r?v:read4(&m->data[b][s][p][t]);
    wait|=pending(u[p]);
   }
   if(!wait)break;
   TIMEOUT;
  }
  EACH x[i]=0;
  R
  for(int p=0;p<Wd;p++){
   EACH x[i]+=float(((B*)&u[p])[i]);
  }
 }
 EACH x[i]=float(B(x[i]));
}
template<int J,int TP,bool Vec=true>K(post){
 int t=threadIdx.x,b=blockIdx.x,d=Vec?t*8:t,o=b*H+d;
 const int S=Vec?1:V;
 auto s=a.s;
 __shared__ float buf[24];
 alignas(16) float f[8];
 uint4 v;
 if constexpr(!Vec){
  EACH f[i]=float(s->o[o+i*V]);
 }else if(J==3){
  R
  for(int i=0;i<2;i++)((float4*)f)[i]=((float4*)(s->mix+o))[i];
 }else{
  v=*(uint4*)(s->o+o);
  EACH f[i]=float(((B*)&v)[i]);
 }
 reduce<TP,Vec>(a,f);
 {
  float z=inv(f,a.eps,buf);
  EACH {
   int u=o+i*S;
   float x=float(B(f[i]*z*(J==2?a.ao:a.mo)[d+i*S]));
   f[i]=float(B(x*(J==2?a.sa:a.sf)))+(J==2?float(s->x[u]):s->res[u]);
   if(J==2)s->res[u]=f[i];
  }
 }
 float z=inv(f,a.eps,buf+12);
 EACH {
  B y=B(f[i]*z*(J==3?a.fn:a.mn)[d+i*S]);
  if(Vec)((B*)&v)[i]=y;
  else s->u[o+i*V]=y;
 }
 if(Vec)*(uint4*)((J==3?a.h+a.n*H:s->u)+o)=v;
}
template<bool Vec>K(router){
 int t=threadIdx.x,l=t%32,e=blockIdx.x*2+t/32;
 float *p=a.router+e*H;
 B*x=a.s->u+blockIdx.y*H;
 float f=0;
 if constexpr(Vec){
  U2
  for(int i=8*l;i<H;i+=256){
   uint4 v=*(uint4*)(x+i);
   float4 w[2]={*(float4*)(p+i),*(float4*)(p+i+4)};
   R
   for(int j=0;j<8;j++)f=fmaf(((float*)w)[j],float(((B*)&v)[j]),f);
  }
 }else{
  #pragma unroll 8
  for(int i=l;i<H;i+=32)f=fmaf(p[i],float(x[i]),f);
 }
 f=sum(f);
 if(!l)a.s->gate[blockIdx.y*256+e]=f;
}
template<int T>K(choose){
 int l=threadIdx.x,b=blockIdx.x;
 float f[8],z=0,top=0;
 __shared__ float w[8];
 EACH {float v=a.s->gate[b*256+l+32*i];f[i]=isfinite(v)?v:-3.402823466e38f;}
 U1
 for(int j=0;j<T;j++){
  float x=-CUDART_INF_F;
  int id=256;
  EACH if(f[i]>x){x=f[i];id=l+32*i;}
  float own=x;
  R
  for(int d=16;d;d/=2)x=fmaxf(x,__shfl_xor_sync(~0,x,d));
  int win=__reduce_min_sync(~0,own==x?id:256);
  EACH if(l+32*i==win)f[i]=-CUDART_INF_F;
  if(!j)top=x;
  float v=__expf(x-top);
  z+=v;
  if(!l){a.s->id[b*8+j]=win;w[j]=v;}
 }
 __syncwarp();
 if(l<T)a.s->route[b*8+l]=w[l]/z;
}
template<int T>D int slot(){return blockIdx.y+(8-T)*(blockIdx.y/T);}
template<int I,int T>K(fc){
 int p=slot<T>(),t=threadIdx.x,w=t/32,r=blockIdx.x,l=t%32;
 auto s=a.s;
 int base=(s->id[p]*(I/8)+r)*48+w;
 float f[4]={};
 pipe<6,8>(f,a.fc,base,s->u+p/8*H+w*64);
 __shared__ float2 tmp[8][8];
 if(!(l%4))tmp[w][l/4]={f[0],f[2]};
 if(!(p%8)&&r<24&&t<32)((float4*)s->mix)[p/8*768+r*32+t]={};
 __syncthreads();
 if(t<8){
  float x=0,y=0;
  EACH {x+=tmp[i][t].x;y+=tmp[i][t].y;}
  s->mid[p*I+r*8+t]=B(__fdividef(x,1+__expf(-x))*y);
 }
}
template<int I,int T>K(down){
 int p=slot<T>(),t=threadIdx.x,r=blockIdx.x*4+t/32;
 auto s=a.s;
 int i=(s->id[p]*(H/16)+r)*(I/64);
 float f[4]={};
 pipe<I/64,1>(f,a.down,i,s->mid+p*I);
 if(!(t%4)){
  auto dst=s->mix+p/8*H+r*16+t%32/4;
  atomicAdd(dst,s->route[p]*f[0]);
  atomicAdd(dst+8,s->route[p]*f[2]);
 }
}
D U pack(float x,float y){
 auto v=__floats2bfloat162_rn(x,y);
 return __bfloat16_as_ushort(v.x)|(U(__bfloat16_as_ushort(v.y))<<16);
}
template<int P,bool One>K(swa){
 constexpr int W=32/P;
 int cut=P==1?0:blockIdx.z,b=One?0:blockIdx.z,g=blockIdx.y,n=gridDim.y,c=blockIdx.x*8;
 int t=threadIdx.x,w=t/32,l=t%32,r=l/4,d=l%4;
 int p=a.pos[b]+a.k,stride=n*128;
 B*x=a.s->qkv+b*8*stride,*key=a.cache+((2*b*a.cap+p)*n+g)*128;
 B*val=key+a.cap*stride,*cur=x+7*stride+g*128;
 __shared__ __align__(16) B q[8][128],v[W][16][8];
 __shared__ float tmp[W][6][10];
 if(w<7){
  B*u=x+(w==6?6*n+g:6*g+w)*128;
  float f[4],z=0;
  R
  for(int i=0;i<4;i++){float h=f[i]=float(u[l+32*i]);z+=h*h;}
  z=rsqrtf(sum(z)/128+a.eps);
  R
  for(int i=0;i<4;i++){
   int j=l+32*i;
   B h=B(f[i]*z*(w==6?a.kn:a.qn)[j]);
   if(!i){
    auto cs=a.cs+p*32+l%16;
    float y=__shfl_xor_sync(~0,float(h),16);
    h=__hadd(__hmul(h,B(cs[0])),__hmul(B(l<16?-y:y),B(cs[16])));
   }
   q[w][j]=h;
   if(w==6&&!c&&!cut){key[j]=h;val[j]=cur[j];}
  }
 }
 int off=16*(cut*W+w),h=min(p,511)-off;
 if(l<16){
  uint4 u={};
  if(l<h)u=*(uint4*)(val-(1+off+l)*stride+c);
  *(uint4*)v[w][l]=u;
 }
 __syncthreads();
 float s[2][4]={};
 B*Q=q[min(r,5)]+8*d;
 U2
 for(int i=0;i<128;i+=32){
  uint4 u=*(uint4*)(Q+i);
  R
  for(int j=0;j<2;j++){
   int k=r+8*j;
   uint4 z={};
   if(k<h)z=*(uint4*)(key-(1+off+k)*stride+8*d+i);
   mma(s[j],u.x,0,u.y,0,z.x,z.y);
   mma(s[j],u.z,0,u.w,0,z.z,z.w);
  }
 }
 float m=-CUDART_INF_F;
 R
 for(int j=0;j<4;j++){
  float&z=s[j/2][j%2];
  z=(j/2*8+d*2+j%2)<h?z*a.scale:-CUDART_INF_F;
  m=fmaxf(m,z);
 }
 m=fmaxf(m,__shfl_xor_sync(~0,m,1));
 m=fmaxf(m,__shfl_xor_sync(~0,m,2));
 U prob[2],tail[2],u,y;
 float den=0,f[4]={};
 R
 for(int j=0;j<2;j++){
  float a0=h>0?__expf(s[j][0]-m):0,b0=h>0?__expf(s[j][1]-m):0;
  den+=a0+b0;
  prob[j]=pack(a0,b0);
  tail[j]=pack(a0-float(B(a0)),b0-float(B(b0)));
 }
 den+=__shfl_xor_sync(~0,den,1);
 den+=__shfl_xor_sync(~0,den,2);
 asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
 :"=r"(u),"=r"(y):"r"(U(__cvta_generic_to_shared(v[w][l%16]))):"memory");
 mma(f,prob[0],0,prob[1],0,u,y);
 mma(f,tail[0],0,tail[1],0,u,y);
 if(r<6){
  float*z=tmp[w][r];
  z[d*2]=f[0];z[d*2+1]=f[1];
  if(!d){z[8]=m;z[9]=den;}
 }
 __syncthreads();
 if(w<6){
  float sk=0,now=0;
  R
  for(int j=l;j<128;j+=32){
   sk+=float(q[w][j])*float(a.sink[g*128+j]);
   now+=float(q[w][j])*float(q[6][j]);
  }
  sk=sum(sk)*a.scale;now=sum(now)*a.scale;
  if(cut)sk=now=-CUDART_INF_F;
  float z=l<W?tmp[l][w][8]:-CUDART_INF_F,mx=fmaxf(sk,fmaxf(now,z));
  R
  for(int i=16;i;i/=2)mx=fmaxf(mx,__shfl_xor_sync(~0,mx,i));
  z=P>1&&mx==-CUDART_INF_F?0:__expf(z-mx);
  float wt=cut?0:__expf(now-mx);
  den=sum(l<W?tmp[l][w][9]*z:0)+wt+(cut?0:__expf(sk-mx));
  float out=wt*float(cur[c+l%8]);
  R
  for(int j=0;j<W;j++)out=fmaf(__shfl_sync(~0,z,j),tmp[j][w][l%8],out);
  int i=(b*n+g)*6+w;
  if constexpr(P==1){
   if(l<8)a.s->att[i*128+c+l]=B(out/den);
  }else{
   auto u=a.s->kv[cut][i];
   if(l<8)u[c+l]=out;
   if(!l&&!c){u[128]=mx;u[129]=den;}
  }
 }
}
template<int P>K(merge){
 int t=threadIdx.x,i=t/32;
 float m=-CUDART_INF_F,z=0,x[4]={};
 R
 for(int j=0;j<P;j++)m=fmaxf(m,a.s->kv[j][i][128]);
 R
 for(int j=0;j<P;j++){
  auto u=a.s->kv[j][i];
  float e=__expf(u[128]-m);
  z+=e*u[129];
  R
  for(int k=0;k<4;k++)x[k]+=e*u[t%32+k*32];
 }
 R
 for(int k=0;k<4;k++)a.s->att[i*128+t%32+k*32]=B(x[k]/z);
}
D Pair none(){return {-CUDART_INF_F,-CUDART_INF_F,0,200000,200000};}
D bool better(float a,int i,float b,int j){return a>b||(a==b&&i<j);}
D Pair join(Pair x,Pair y){
 if(better(y.a,y.i,x.a,x.i)){Pair z=x;x=y;y=z;}
 if(better(y.a,y.i,x.b,x.j)){x.b=y.a;x.j=y.i;}
 if(y.z)x.z+=__expf(y.a-x.a)*y.z;
 return x;
}
D uint4 wire(Pair x){
 return {__float_as_uint(x.a),__float_as_uint(x.b),__float_as_uint(x.z),U(x.i)|(U(x.j)<<16)};
}
D Pair parse(uint4 v,int base){
 return {__uint_as_float(v.x),__uint_as_float(v.y),__uint_as_float(v.z),
         base+int(v.w&65535),base+int(v.w>>16)};
}
D Pair warp(Pair p){
 #pragma unroll 1
 for(int j=16;j;j>>=1){
#define SH(x) __shfl_down_sync(~0,p.x,j)
  Pair q={SH(a),SH(b),SH(z),SH(i),SH(j)};
#undef SH
  p=join(p,q);
 }
 return p;
}
D void stage(uint4*dst,uint4*src){
 U addr=U(__cvta_generic_to_shared(dst));
 R
 for(int i=0;i<4;i++)
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;"::"r"(addr+i*512),"l"(src+i*32):"memory");
 asm volatile("cp.async.commit_group;":::"memory");
}
template<int S,int B,bool F>K(head){
 int b=B?1:a.n;
 __shared__ uint4 buf[8][2][128],x[B?1:2][384];
 __shared__ float scores[S][B?1:2][128/S];
 int t=threadIdx.x,w=t/32,l=t%32,r=l/4,z=w%S;
 int start=F?blockIdx.x*(8/S):10000/a.tp*blockIdx.x/N;
 int rows=F?8/S:10000/a.tp*(blockIdx.x+1)/N-start;
 int i=(start+w/S)*48+z*(48/S);
 bool live=w/S<rows;
 if(live)stage(buf[w][0]+l,a.head.w+i*32+l);
 for(int j=t;j<b*V;j+=256)
  x[j/V][j%V]=((uint4*)(a.h+b*H))[j];
 __syncthreads();
 if(live){
  float f[4]={};
  U1
  for(int g=0;g<48/S;g+=4){
   int cur=(g/4)&1;
   if(g+4<48/S){
    stage(buf[w][cur^1]+l,a.head.w+(i+g+4)*32+l);
    asm volatile("cp.async.wait_group 1;":::"memory");
   }else asm volatile("cp.async.wait_group 0;":::"memory");
   __syncwarp();
   R
   for(int j=0;j<4;j++)
    dot(f,buf[w][cur][j*32+l],a.head.s[(i+g+j)*8+r],
        (c5::B*)x[min(r,b-1)]+64*(z*48/S+g+j));
   __syncwarp();
  }
  if(!(l%4)){
   R
   for(int j=0;j<4;j+=B?2:1)scores[z][j%2][w/S*16+r+j/2*8]=f[j];
  }
 }
 __syncthreads();
 if(w<b){
  Pair p=none();
  for(int j=l;j<16*rows;j+=32){
   float f=scores[0][w][j];
   R
   for(int i=1;i<S;i++)f+=scores[i][w][j];
   if(!isfinite(f))f=-3.402823466e38f;
   p=join(p,{f,-CUDART_INF_F,1,16*start+j,200000});
  }
  p=warp(p);
  if(!l)a.s->part[w][blockIdx.x]=p;
 }
}
template<bool F>K(pick){
 __shared__ Pair buf[16];
 int b=blockIdx.x,t=threadIdx.x,r=a.r;
 Pair p=t<(F?a.stripes:N)?a.s->part[b][t]:none();
 p=warp(p);
 if(!(t%32))buf[t/32]=p;
 __syncthreads();
 if(t>=32)return;
 p=warp(t<16?buf[t]:none());
 auto m=a.m[r];
 int s=t?0:advance(&m->seq[1][b]);
 s=__shfl_sync(~0,s,0);
 uint4 v=wire(p);
 if(v.x==~0u)v.x=0;
 if(v.y==~0u)v.y=0;
 if(v.z==~0u)v.z=0;
 v.x=__shfl_sync(~0,v.x,0);v.y=__shfl_sync(~0,v.y,0);
 v.z=__shfl_sync(~0,v.z,0);v.w=__shfl_sync(~0,v.w,0);
 if(t<a.tp&&t!=r){
  put(&a.m[t]->top[b][s][r],v);
  put(&m->top[b][s?s-1:2][t],empty);
  v=get(&m->top[b][s][t]);
 }
 p=warp(t<a.tp?parse(v,t*(F?a.local:160000/a.tp)):none());
 if(!t){
  if constexpr(F){
   p.i=a.map[p.i];
   p.j=a.map[p.j];
  }
  a.tok[a.n+b]=p.i;
  a.draft->pick[b][a.k]={p.a,p.b,p.a,p.z,-CUDART_INF_F,p.i,p.j};
 }
}
struct Graph{
 cudaGraph_t g{};
 cudaGraphNode_t prev{},side{};
 int limit=0,budget=0;
 template<class F>int add(A&a,F f,dim3 grid,int t,void*p=nullptr,int bytes=0){
  cudaGraphNodeParams params{};
  void*args[]={&a};
  params.type=cudaGraphNodeTypeKernel;
  auto&k=params.kernel;
  k.func=(void*)f;k.kernelParams=args;
  k.gridDim=grid;k.blockDim=dim3(t);
  cudaGraphNode_t cur,deps[]={prev,side};
  cudaGraphEdgeData edges[2]{};
#if CUDART_VERSION >= 13000
  auto addNode=cudaGraphAddNode;
#else
  auto addNode=cudaGraphAddNode_v2;
#endif
  auto rc=addNode(&cur,g,deps,edges,side?2:1,&params);
  if(rc)return rc;
  prev=cur;side=nullptr;
  if(p&&limit&&budget){
   cudaKernelNodeAttrValue v{};
   auto&win=v.accessPolicyWindow;
   win.base_ptr=p;win.num_bytes=bytes<limit?bytes:limit;
   win.hitRatio=fminf(1.f,float(budget)/(a.map?a.local*(1632+4*a.tp)+EH:a.local*1536+H*H));
   win.hitProp=cudaAccessPropertyPersisting;
   win.missProp=cudaAccessPropertyNormal;
   return cudaGraphKernelNodeSetAttribute(cur,cudaKernelNodeAttributeAccessPolicyWindow,&v);
  }
  return 0;
 }
 template<int TP>int step(A&a,bool more){
  constexpr int I=1536/TP;
  int n=a.n;
  if(a.map && ((a.stripes!=128 && a.stripes!=192 && a.stripes!=256) ||
               a.local*TP!=256*a.stripes)) return cudaErrorInvalidValue;
  if(a.k){
   TRY(add(a,dense<4>,192,256,a.eh.w,a.map?EH:H*H));
   TRY(add(a,dense<1>,512/TP,256));
  }
  int d=a.split;
  if(n==1) {
   TRY(add(a,d==1?swa<1,true>:d==2?swa<2,true>:swa<4,true>,dim3(16,8/TP,d),1024/d));
   if(d>1) TRY(add(a,d==2?merge<2>:merge<4>,1,384*4/TP));
  } else TRY(add(a,swa<1,false>,dim3(16,8/TP,n),1024));
  TRY(add(a,dense<2>,192,256));
  TRY(add(a,post<2,TP>,n,V));
  TRY(add(a,router<true>,dim3(128,n),64));
  TRY(add(a,choose<8>,n,32));
  TRY(add(a,fc<I,8>,dim3(I/8,n*8),256));
  TRY(add(a,down<I,8>,dim3(48,n*8),128));
  TRY(add(a,post<3,TP>,n,V));
  auto root=prev;
  if(a.map){
   TRY(add(a,n==1?head<TP/2,1,true>:head<TP/2,0,true>,a.stripes,256,a.head.w,a.local*1632));
   TRY(add(a,pick<true>,n,512,a.map,4*a.local*TP));
  }else{
   TRY(add(a,n==1?head<TP/4,1,false>:head<TP/4,0,false>,N,256,a.head.w,a.local*1536));
   TRY(add(a,pick<false>,n,512));
  }
  if(more){
   auto join=prev;
   prev=root;
   A next=a;
   next.h+=n*H; next.tok+=n; ++next.k;
   TRY(add(next,dense<5>,192,256,next.eh.w,a.map?EH:H*H));
   side=prev; prev=join;
  }
  return 0;
 }
};
#undef K
#undef D
#undef R
#undef EACH
#undef U1
#undef U2
#undef TIMEOUT
__global__ void pack_eh(const B* in,U* words,B* scales){
 int tile=blockIdx.x,t=threadIdx.x,row=t/16,l=t%16;
 int base=(tile/96*16+row)*2*H+tile%96*64+4*l;
 U word=0;
 #pragma unroll
 for(int side=0;side<2;++side){
  float v[4],mx=0;
  #pragma unroll
  for(int j=0;j<4;++j){
   v[j]=float(in[base+side*8*2*H+j]);
   mx=fmaxf(mx,fabsf(v[j]));
  }
  #pragma unroll
  for(int d=8;d;d>>=1)mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,d,16));
  B sc=B(fmaxf(mx/7.f,1.e-30f));
  if(!l)scales[tile*16+2*row+side]=sc;
  #pragma unroll
  for(int j=0;j<4;++j){
   int q=__float2int_rn(v[j]/float(sc));
   word|=U(8+min(7,max(-8,q)))<<((j&1)*16+(j>>1)*8+side*4);
  }
 }
 words[tile*128+t]=word;
}
__global__ void widen(Draft d,Work* s){
 int i=blockIdx.x*256+threadIdx.x;
 if(i<128){s->qn[i]=bf(d.w.q_norm,i);s->kn[i]=bf(d.w.k_norm,i);}
 if(i<H){
  s->norm[0][i]=bf(d.en,i); s->norm[1][i]=bf(d.hn,i);
  s->norm[2][i]=bf(d.w.attn_norm,i); s->norm[3][i]=bf(d.w.attn_out_norm,i);
  s->norm[4][i]=bf(d.w.ffn_norm,i); s->norm[5][i]=bf(d.w.ffn_out_norm,i);
  s->norm[6][i]=bf(d.norm,i);
 }
 s->router[i]=bf(d.w.w_router,i);
}
__global__ void gather_last(Work* s,const DWork* d,int nk){
 int b=blockIdx.x,i=threadIdx.x,j=d->last[b];
 if(!i)s->pos[b]=d->pos[j];
 ((uint4*)s->x)[b*V+i]=((const uint4*)d->x)[j*V+i];
 int cols=nk*128;
 if(i<cols)((uint4*)s->qkv)[b*cols+i]=((const uint4*)d->qkv)[j*cols+i];
}
#define LOOP _Pragma("unroll")
DEV float sum32(float x){
    LOOP
    for(int d=16;d;d>>=1)x+=__shfl_xor_sync(~0,x,d);
    return x;
}
DEV float total(float x){
    __shared__ float tmp[8];
    int t=threadIdx.x;
    x=sum32(x);
    if(!(t%32))tmp[t/32]=x;
    __syncthreads();
    float s=sum32(t%32<blockDim.x/32?tmp[t%32]:0.f);
    __syncthreads();
    return s;
}
DEV float inv(const B*x,float eps){
    float s=0;
    LOOP
    for(int i=threadIdx.x;i<H;i+=256)s=fmaf(float(x[i]),float(x[i]),s);
    return rsqrtf(total(s)/H+eps);
}
__global__ void inputs(DWork* d,const Run* run,const int* prompt,const B* target,
                       int width,int pre) {
    int row=blockIdx.x,b=pre>=0?pre:row/width,j=row%width,t=threadIdx.x;
    const Row& r=run->row[b];
    int pos=-1,id=0;
    const B* h=nullptr;
    if(pre>=0) {
        int p=run->start+j;
        if(j<run->valid && p>=r.base-512) {
            pos=p;
            id=p+1<r.base?prompt[p+1]:r.current;
            h=target+j*H;
        }
    } else {
        int valid=!r.n || r.done?1:r.n;
        if(!j && !t) d->last[b]=b*width+valid-1;
        if(j<valid) {
            pos=r.done?0:r.base-valid+j;
            id=r.done?0:r.n?r.emit[j]:r.current;
            if(!r.done) h=(const B*)(!r.n?d->h+b*H:d->teacher[b]+j*H);
        }
    }
    if(!t) {d->pos[row]=pos;d->id[row]=id;}
    for(int i=t;i<H;i+=256) {
        B x=h?h[i]:B(0.f);
        ((B*)d->prev)[row*H+i]=x;
        if(pre>=0 && pos>=0 && pos+1==r.base) ((B*)d->h)[b*H+i]=x;
    }
}
__global__ void normalize(const B*x,const B*w,B*y,const int*ids,const B*emb,const B*en){
    int j=blockIdx.x;
    if(ids && !(j&1)){ x=emb+ids[j/2]*H; w=en; }
    else x+=(ids?j/2:j)*H;
    float a=inv(x,1.e-6f);
    LOOP
    for(int i=threadIdx.x;i<H;i+=256)y[j*H+i]=B(float(x[i])*a*float(w[i]));
}
__global__ void tiny(const B* x,const B* w,B* y,int m,int n,int k) {
    int t=threadIdx.x,l=t&31,warp=t>>5;
    int row=blockIdx.x*16+l/4,col=blockIdx.y*8+l/4;
    float f[4]={};
    for(int g=warp*16;g<k;g+=128) {
        int j=g+2*(l&3);
        auto a=(const unsigned*)(w+row*k+j);
        auto b=(const unsigned*)(x+min(col,m-1)*k+j);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            :"+f"(f[0]),"+f"(f[1]),"+f"(f[2]),"+f"(f[3])
            :"r"(a[0]),"r"(a[4*k]),"r"(a[4]),"r"(a[4*k+4]),"r"(b[0]),"r"(b[4]));
    }
    __shared__ float part[8][128];
    LOOP
    for(int j=0;j<4;j++) part[warp][j*32+l]=f[j];
    __syncthreads();
    if(t>=128) return;
    int j=t/32,c=blockIdx.y*8+2*(l&3)+(j&1);
    if(c>=m) return;
    float v=0;
    LOOP
    for(int i=0;i<8;i++) v+=part[i][t];
    y[c*n+row+8*(j>>1)]=B(v);
}
static int project(Rank& r,const uint16_t* x,const void* w,uint16_t* y,int m,int n,int k) {
    if(m>=16) return linear(r,x,w,y,(m+15)&~15,n,k,false,nullptr);
    tiny<<<dim3(n/16,(m+7)/8),256,0,r.st>>>((const B*)x,(const B*)w,(B*)y,m,n,k);
    return cudaGetLastError();
}
__global__ void rotary(B*x,const B*qn,const B*kn,const float*cs,const int*pos,
                       int width,int pre,B*cache,int nk,int cap,const int*last){
    int row=blockIdx.y,b=pre>=0?pre:row/width,p=pos[row],h=blockIdx.x,t=threadIdx.x;
    bool q=h<6*nk;
    if(p<0 || q || (pre<0 && row==last[b])) return;
    x+=((row*8*nk+h)*128);
    float f=float(x[t]);
    float z=rsqrtf(total(f*f)/128+1.e-6f);
    __shared__ B data[128];
    data[t]=B(f*z*float((q?qn:kn)[t]));
    __syncthreads();
    B u=data[t];
    if(t<32){
        auto rot=cs+p*32+t%16;
        B other=t<16?B(-float(data[t+16])):data[t-16];
        u=__hadd(__hmul(u,B(rot[0])),__hmul(other,B(rot[16])));
    }
    if(q)x[t]=u;
    else{
        auto dst=cache+(((2*b*cap+p)*nk+h-6*nk)*128+t);
        *dst=u;
        dst[cap*nk*128]=x[nk*128+t];
    }
}
static int prepare(Rank& r,int batch,int width,int slot) {
    auto d=r.dw; auto& w=r.d; auto st=r.st;
    int m=batch*width,nk=8/r.c.world,cap=r.c.max_ctx+T;
    inputs<<<m,256,0,st>>>(d,r.run,r.prompt,(const B*)r.x,width,slot);
    normalize<<<2*m,256,0,st>>>((B*)d->prev,(B*)w.hn,(B*)d->pair,d->id,(B*)w.embed,(B*)w.en);
    TRY(project(r,d->pair,w.eh,d->x,m,H,2*H));
    normalize<<<m,256,0,st>>>((B*)d->x,(const B*)w.w.attn_norm,(B*)d->xn,nullptr,nullptr,nullptr);
    TRY(project(r,d->xn,w.w.w_qkv,d->qkv,m,1024*nk,H));
    rotary<<<dim3(7*nk,m),128,0,st>>>((B*)d->qkv,(const B*)w.w.q_norm,
        (const B*)w.w.k_norm,r.rope[1],d->pos,width,slot,(B*)r.draft_kv,nk,cap,d->last);
    if(slot<0) gather_last<<<batch,V,0,st>>>((Work*)r.c5_work,d,nk);
    return cudaGetLastError();
}
#undef LOOP
static int append(Rank& r,int batch,int depth){
 Graph graph;
 cudaStreamCaptureStatus status{};
 const cudaGraphNode_t* deps=nullptr;
 size_t count=0;
#if CUDART_VERSION >= 13000
 TRY(cudaStreamGetCaptureInfo(r.st,&status,nullptr,&graph.g,&deps,nullptr,&count));
#else
 TRY(cudaStreamGetCaptureInfo_v3(r.st,&status,nullptr,&graph.g,&deps,nullptr,&count));
#endif
 if(status!=cudaStreamCaptureStatusActive || count!=1) return cudaErrorIllegalState;
 graph.prev=deps[0];
 auto& d=r.d; auto& w=d.w;
 graph.limit=d.head_window; graph.budget=d.persist;
 A a{};
 auto s=a.s=(Work*)r.c5_work;
 a.n=batch; a.tp=r.c.world; a.r=r.r; a.cap=r.c.max_ctx+T;
 for(int i=0;i<a.tp;i++) a.m[i]=(Mail*)r.c5_mail[i];
 a.emb=(B*)d.embed; a.qkv=(B*)w.w_qkv; a.o=(B*)w.w_o;
 a.sink=(B*)w.sink_k; a.cs=r.rope[1]; a.cache=(B*)r.draft_kv;
 a.en=s->norm[0]; a.hn=s->norm[1]; a.an=s->norm[2]; a.ao=s->norm[3];
 a.mn=s->norm[4]; a.mo=s->norm[5]; a.fn=s->norm[6];
 a.qn=s->qn; a.kn=s->kn; a.router=s->router;
 a.fc={(uint4*)w.w13_packed,(U*)w.s13};
 a.down={(uint4*)w.w2_packed,(U*)w.s2};
 a.eh={(uint4*)r.c5_eh,(U*)(r.c5_eh+H*H/2)}; a.head={(uint4*)r.c5_head,(U*)r.c5_scale};
 a.draft=r.dw; a.map=d.map; a.local=d.head_vocab;
 a.stripes=a.map?a.local*a.tp/256:N;
 a.split=batch==1?r.mtp_split_kv:1;
 a.pos=s->pos; a.eps=r.c.rms_eps; a.scale=0.08838834764831844f;
 a.sa=r.mtp_sa; a.sf=r.mtp_sf;
 for(a.k=0;a.k<depth;a.k++){
  a.h=s->hidden+a.k*batch*H; a.tok=s->tokens+a.k*batch;
  TRY(a.tp==8?graph.step<8>(a,a.k+1<depth):graph.step<4>(a,a.k+1<depth));
 }
#if CUDART_VERSION >= 13000
 return cudaStreamUpdateCaptureDependencies(r.st,&graph.prev,nullptr,1,cudaStreamSetCaptureDependencies);
#else
 return cudaStreamUpdateCaptureDependencies_v2(r.st,&graph.prev,nullptr,1,cudaStreamSetCaptureDependencies);
#endif
}
}
namespace apex::rt {
extern "C" int e9_retile(const uint8_t*,const BF*,uint32_t*,BF*,int,int,int,int,int,cudaStream_t);
int init_c5(Rank& r) {
    if(r.c.max_q==1) return 0;
    auto* m=take<c5::Mail>(r,1);
    r.c5_mail[r.r]=m;
    TRY(cudaMemsetAsync(m,255,sizeof(*m),r.st));
    TRY(cudaMemsetAsync(m->seq,0,sizeof(m->seq),r.st));
    r.c5_work=take<c5::Work>(r,1);
    return 0;
}
int pack_c5(Rank& r) {
    if(r.c.max_q==1) return 0;
    auto& d=r.d;
    r.c5_eh=take<U>(r,H*H/2+H*H/32);
    c5::pack_eh<<<H*H/512,128,0,r.st>>>((const BF*)d.eh,(uint32_t*)r.c5_eh,(BF*)(r.c5_eh+H*H/2));
    TRY(cudaGetLastError());
    c5::widen<<<H,256,0,r.st>>>(d,(c5::Work*)r.c5_work);
    TRY(cudaGetLastError());
    const size_t codes=size_t(d.head_vocab)*(H/8);
    r.c5_head=take<uint32_t>(r,codes+size_t(d.head_vocab)*(H/128));
    r.c5_scale=(U*)(r.c5_head+codes);
    return e9_retile(d.head,(const BF*)d.scale,r.c5_head,(BF*)r.c5_scale,1,d.head_vocab,H,4,0,r.st);
}
int draft_prefill(Rank& r,int slot,int width) { return c5::prepare(r,1,width,slot); }
__global__ void select_tree(Frame* f,const Run* run,const DWork* d,int q,int depth) {
    int slot=blockIdx.x;
    auto& tr=f->tree[slot];
    tr.id[0]=run->row[slot].current; tr.parent[0]=-1;tr.mask[0]=1;
    if(run->row[slot].done) {
        for(int j=1;j<q;j++) {tr.id[j]=0; tr.mask[j]=(1ull<<(j+1))-1;tr.parent[j]=j-1;}
        return;
    }
    if(q==1) return;
    bool tree=depth<q-1;
    if(!tree) {
        for(int j=1;j<q;j++) {
            tr.id[j]=d->pick[slot][j-1].i;
            tr.parent[j]=j-1;
            tr.mask[j]=(1ull<<(j+1))-1;
        }
        return;
    }
    __shared__ float score[2*T];
    float prefix=0;
    for(int i=0;i<depth;i++) {
        auto v=d->pick[slot][i];
        float den=lse(v);
        score[2*i]=prefix+fminf(0.f,v.a-den);
        score[2*i+1]=tree?prefix+fminf(0.f,v.b-den):-INFINITY;
        prefix=score[2*i];
    }
    uint64_t selected=0;
    for(int n=1;n<q;n++) {
        int win=-1;
        for(int i=0;i<2*depth;i++) if(!(selected>>i&1) && (tree || !(i&1)) &&
                (win<0 || score[i]>score[win])) win=i;
        selected|=1ull<<win;
    }
    int n=1,parent=0;
    for(int j=0;j<depth;j++) {
        int first=n;
        for(int k=0;k<2;k++) if(selected>>(2*j+k)&1) {
            tr.id[n]=k?d->pick[slot][j].j:d->pick[slot][j].i;
            tr.parent[n]=parent; tr.mask[n]=tr.mask[parent]|(1ull<<n);
            ++n;
        }
        parent=first;
    }
}
int draft_steps(Rank& r,int batch,int q) {
    int depth=q==10?7:q==16?9:q==21?11:q-1;
    if(depth) {
        TRY(c5::prepare(r,batch,q,-1));
        TRY(c5::append(r,batch,depth));
    }
    select_tree<<<batch,1,0,r.st>>>(r.f,r.run,r.dw,q,depth);
    return cudaGetLastError();
}
}
