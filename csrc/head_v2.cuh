#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace headv2 {
using BF = __nv_bfloat16;
using U = unsigned;
using Key = unsigned long long;
constexpr U ALL = 0xffffffffu;
constexpr int D = 3072, SM = 132, MAX_M = 21, MAX_V = 160000;
enum Format { W4, FP8, BF16 };
struct Params {
    const BF* x;
    const void* w;
    const void* scale;
    const int* proposed;
    const uint8_t* strict;
    const uint8_t* seen;
    Key* partial;
    int* ids;
    float* values;
    float* draft;
    uint8_t* accept;
    int m, v, base, vocab, k, format, simt, parts;
    float delta;
    int window_bytes, budget_bytes, fuse_gate;
};
}
extern "C" int head_parts(int,int);
extern "C" int head_run(const headv2::Params*,cudaStream_t);
