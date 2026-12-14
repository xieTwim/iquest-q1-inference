#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __CUDACC__
#define SC_HD __host__ __device__ __forceinline__
#else
#define SC_HD inline
#endif
namespace iq1::sc {
constexpr int Rows=8, Warps=8, MaxSplits=8, D=128;
struct Plan {
    int b,q,h,cap,forced;
    SC_HD bool valid() const {
        return (b==1 || b==2) && (h==1 || h==2) &&
          (q>=1 && q<=16) &&
          cap>=64 && cap<=2048 && forced>=0 && forced<=MaxSplits;
    }
    SC_HD int tiles() const { return (6*q+Rows-1)/Rows; }
    SC_HD int groups() const { return b*h*tiles(); }
    SC_HD int splits(int len) const {
        int span=groups()>=24 ? 256 : 128;
        int n=forced ? forced : (len+span-1)/span;
        if (n>MaxSplits) n=MaxSplits;
        int stripes=(len+15)/16;
        if (n>stripes) n=stripes;
        return n>0 ? n : 1;
    }
    SC_HD int row(int batch,int g,int r) const {
        return ((batch*q+r/6)*h+g)*6+r%6;
    }
    SC_HD int cut(int len,int i,int n) const { return ((len+15)/16)*i/n; }
    SC_HD size_t bytes() const {
        if (!valid() || splits(cap)==1) return 0;
        return 256 + size_t(groups())*splits(cap)*Rows*132*sizeof(float);
    }
};
SC_HD uint32_t suffix(int q,int j,const uint64_t* mask) {
    return mask ? uint32_t(mask[j]) & ((1u<<q)-1) : (1u<<(j+1))-1;
}
SC_HD unsigned visible(int base,int prefix,unsigned bits) {
    int n=prefix-base;
    if (n>=16) return 65535;
    if (n<0) return n<=-16 ? 0 : bits>>(-n);
    return ((bits<<n) | ((1u<<n)-1)) & 65535;
}
SC_HD int swizzle(int r,int c) { return 16*(16*r+(c^(r&7))); }
}
#undef SC_HD
extern "C" {
size_t iq1_sc_bytes(int b,int q,int h,int cap,int forced);
int iq1_sc_prepare();
int iq1_sc_run(int b,int q,int h,int cap,int forced,int pitch,int pages,float scale,
    const void* query,const void* k,const void* v,const void* sink,
    const int* table,const int* lengths,const uint64_t* tree,
    void* out,float* fp32,float* stats,void* fp8,float* scales,void* workspace,void* stream);
}
