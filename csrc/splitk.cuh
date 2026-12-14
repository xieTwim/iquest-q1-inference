#pragma once
#include <cuda_runtime.h>
struct E1SplitK {
    float2 parts[24*8][2][384];
    unsigned done[24*8][12];
};
__host__ __device__ inline void split_job(int* row,int e,int n,int col,int p) {
    if(!col) { row[0]=e; row[1]=n; }
    if(col<8 && col+8>=n) row[2+col]=p;
    else reinterpret_cast<unsigned short*>(row+2)[2*(col&7)+(col>>3)]=p;
}
