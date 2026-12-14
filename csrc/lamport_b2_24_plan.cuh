namespace f31 {
struct Capped : Plan {
  float prob[32][E], mass[512];
  int id32[512], pool[8][32];
};
D bool before(float a,int i,float b,int j) {
  return a>b || (a==b && i<j);
}
D void merge32(float& v,int& e,int lane,int size) {
  #pragma unroll
  for(int d=size/2;d;d/=2) {
    float u=__shfl_xor_sync(ALL,v,d);
    int j=__shfl_xor_sync(ALL,e,d);
    bool high=bool(lane&d)^bool(lane&size);
    if(before(u,j,v,e)!=high) { v=u; e=j; }
  }
}
D void pools(const Route& a,Capped& p,int T,int g) {
  int i=threadIdx.x,lane=i%32;
  for(int t=i/32;t<T;t+=16) {
    float z[8],sum=0;
    U keys[8];
    EACH {
      z[j]=score(a.logits+t*E+32*j+lane);
      keys[j]=key(z[j]);
    }
    float m;
    int win=take(keys,lane,&m);
    EACH { z[j]=expf(z[j]-m); sum+=z[j]; }
    sum=tree(sum);
    EACH {
      int e=lane+32*j;
      p.prob[t][e]=e==win ? __int_as_float(0x7f800000):z[j]/sum;
    }
  }
  __syncthreads();
  for(int base=0;base*g<T;base+=2) {
    int group=base+i/E, e=i%E, start=group*g;
    float v=0;
    #pragma unroll 4
    for(int t=start;t<min(start+g,T);++t) v+=p.prob[t][e];
    #pragma unroll
    for(int n=2;n<=32;n*=2) merge32(v,e,lane,n);
    #pragma unroll
    for(int stride=32;stride<E;stride*=2) {
      if((i&(2*stride-1))>=stride && (i&(stride-1))<32) {
        p.mass[i]=v; p.id32[i]=e;
      }
      __syncthreads();
      if((i&(2*stride-1))<32) {
        int k=(i^31)+stride, j=p.id32[k];
        float u=p.mass[k];
        if(before(u,j,v,e)) { v=u; e=j; }
        merge32(v,e,lane,32);
      }
    }
    if(i%E<32 && start<T) p.pool[group][lane]=e;
    __syncthreads();
  }
}
D void capped(const Route& a,Capped& p,int T) {
  int i=threadIdx.x,lane=i%32,g=a.group_size ? a.group_size:T;
  pools(a,p,T,g);
  for(int t=i/32;t<T;t+=16) {
    int e=p.pool[t/g][lane];
    float z=score(a.logits+t*E+e);
    U k=lane<a.cap ? key(z):0;
    float first=0,chosen=0;
    int id=-1;
    #pragma unroll 1
    for(int h=0;h<a.k;++h) {
      U m=__reduce_max_sync(ALL,k);
      int win=__reduce_min_sync(ALL,k==m ? e:E);
      if(!h) first=value(m);
      if(h==lane) { id=win; chosen=value(m); }
      if(e==win) k=0;
    }
    if(lane<8) {
      int n=t*8+lane;
      float x=id<0 ? 0.f:expf(chosen-first);
      p.id[n]=a.ids[n]=id;
      a.weights[n]=x/sum8(x);
      if(id>=0) atomicOr(p.hits+id,1u<<t);
    }
  }
}
}
