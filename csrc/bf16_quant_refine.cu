#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
namespace {
using B = __nv_bfloat16;
constexpr unsigned FULL = 0xffffffffu;
enum Kind { INT4 = 0, INT3 = 1, FP4 = 2, FP8 = 3, FP32 = 4 };
__device__ __forceinline__ float sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(FULL, v, d);
    return v;
}
__device__ __forceinline__ float max32(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, d));
    return v;
}
__device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
template<int N>
__device__ __forceinline__ void transform(float (&x)[N]) {
    #pragma unroll
    for (int d = 1; d < N; d *= 2) {
        #pragma unroll
        for (int j = 0; j < N; ++j) if (!(j & d)) {
            float a = x[j], b = x[j+d];
            x[j] = a+b; x[j+d] = a-b;
        }
    }
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            float b = __shfl_xor_sync(FULL, x[j], d);
            x[j] = (threadIdx.x & d) ? b-x[j] : x[j]+b;
        }
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) x[j] *= (N == 2 ? .125f : .08838834764831844f);
}
template<int N> struct alignas(2*N) Vec { B v[N]; };
template<int N>
__device__ __forceinline__ void load(const B* p, float (&v)[N]) {
    Vec<N> a = *reinterpret_cast<const Vec<N>*>(p + (threadIdx.x & 31)*N);
    #pragma unroll
    for (int j = 0; j < N; ++j) v[j] = __bfloat162float(a.v[j]);
}
template<int N>
__device__ __forceinline__ void online(const B* p, B* y) {
    float x[N];
    load(p, x);
    transform(x);
    Vec<N> a;
    #pragma unroll
    for (int j = 0; j < N; ++j) a.v[j] = __float2bfloat16_rn(x[j]);
    *reinterpret_cast<Vec<N>*>(y + (threadIdx.x & 31)*N) = a;
}
template<int G>
__global__ void fwht(const B* in, B* out, int cols, int groups) {
    int r = blockIdx.x / groups, k = (blockIdx.x % groups)*G;
    int64_t i = int64_t(r)*cols + k;
    if (G == 128 && k+128 <= cols) online<4>(in+i, out+i);
    else online<2>(in+i, out+i);
}
template<int F>
__device__ __forceinline__ float nearest(float z) {
    if constexpr (F == FP4) {
        float a = fabsf(z);
        unsigned u = __float_as_uint(fmaxf(a, 1.f));
        float m = fminf(__uint_as_float((u + 0x200000u) & 0xffc00000u), 6.f);
        return copysignf(a < .75f ? (a < .25f ? 0.f : .5f) : m, z);
    } else {
        constexpr int mid = F == INT3 ? 4 : 8;
        return fminf(mid-1.f, fmaxf(float(-mid), floorf(z + .5f)));
    }
}
template<int F>
__device__ __forceinline__ unsigned encode(float z) {
    if constexpr (F == FP4) {
        float a = fabsf(z);
        unsigned m = (a>=.25f)+(a>=.75f)+(a>=1.25f)+(a>=1.75f)+(a>=2.5f)+(a>=3.5f)+(a>=5.f);
        return m | (z < 0.f ? 8u : 0u);
    }
    return unsigned(int(nearest<F>(z)) + (F == INT3 ? 4 : 8));
}
template<int F, int N>
__device__ __forceinline__ float sse(const float (&x)[N], float s) {
    float inv = 1.f/s;
    float err = 0;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        float d = x[j] - s*nearest<F>(x[j]*inv);
        err += d*d;
    }
    return sum(err);
}
__device__ __forceinline__ float fitted(float xy, float yy, float fallback) {
    if (!(xy > 0.f && yy > 0.f)) return fallback;
    float c = rounded(xy/yy);
    return isfinite(c) && c >= rounded(1.e-30f) ? c : fallback;
}
template<int F, int N>
__device__ __forceinline__ float solve(const float (&x)[N], bool refine, float* last=nullptr) {
    constexpr float hi = F == FP4 ? 6.f : F == INT3 ? 3.f : 7.f;
    float mx = 0;
    #pragma unroll
    for (int j = 0; j < N; ++j) mx = fmaxf(mx, fabsf(x[j]));
    float base = fmaxf(max32(mx)/hi, 1.e-30f);
    float best = rounded(base);
    if (!refine) {
        if (last) *last = best;
        return best;
    }
    float loss = CUDART_INF_F;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float s = rounded(base * ((10-i)*.1f));
        float err = sse<F>(x, s);
        if (err < loss) { loss = err; best = s; }
    }
    float trial = best;
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        float xy = 0, yy = 0;
        float inv = 1.f/trial;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            float q = nearest<F>(x[j]*inv);
            xy += x[j]*q;
            yy += q*q;
        }
        float c = fitted(sum(xy), sum(yy), trial);
        if (c == trial) break;
        trial = c;
        float err = sse<F>(x, c);
        if (err < loss) { loss = err; best = c; }
    }
    if (last) *last = trial;
    return best;
}
template<int F, int N>
__device__ __forceinline__ void emit(const float (&x)[N], float s, uint8_t* dst, B* scale) {
    constexpr int bits = F == INT3 ? 3 : 4;
    constexpr int lanes = 8/N;
    int lane = threadIdx.x & 31;
    if (!lane) *scale = __float2bfloat16_rn(s);
    float inv = 1.f/s;
    unsigned packet = 0;
    #pragma unroll
    for (int j = 0; j < N; ++j) packet |= encode<F>(x[j]*inv) << (bits*j);
    #pragma unroll
    for (int d = 1; d < lanes; d *= 2)
        packet |= __shfl_xor_sync(FULL, packet, d) << (bits*N*d);
    if ((lane % lanes) == 0) {
        int off = lane/lanes;
        if constexpr (bits == 4) reinterpret_cast<unsigned*>(dst)[off] = packet;
        else {
            dst[3*off] = uint8_t(packet);
            dst[3*off+1] = uint8_t(packet >> 8);
            dst[3*off+2] = uint8_t(packet >> 16);
        }
    }
}
template<int F, int N>
__device__ __forceinline__ void pack(const B* in, uint8_t* dst, B* scale,
                                     bool had, bool refine) {
    float x[N];
    load(in, x);
    if (had) transform(x);
    emit<F>(x, solve<F>(x, refine), dst, scale);
}
template<bool Had, int N>
__device__ __forceinline__ float probe(const float (&x)[N], const float (&raw)[N],
    const float (&v)[N], float s, float& loss, float& best) {
    float q[N], inv = 1.f/s;
    #pragma unroll
    for (int j=0; j<N; ++j) q[j] = nearest<INT4>(x[j]*inv);
    if constexpr (Had) transform(q);
    float err = 0, xy = 0, yy = 0;
    #pragma unroll
    for (int j=0; j<N; ++j) {
        float d = raw[j] - s*q[j], vq = v[j]*q[j];
        err += (v[j]*d)*d;
        xy += raw[j]*vq;
        yy += q[j]*vq;
    }
    err = sum(err);
    if (err < loss) { loss = err; best = s; }
    return fitted(sum(xy), sum(yy), s);
}
template<bool Had, int N>
__device__ __forceinline__ float weighted(const float (&x)[N], const float (&raw)[N],
                                          float (&v)[N]) {
    float last;
    float best = solve<INT4>(x, true, &last);
    float peak = 0, mx = 0;
    bool valid = true;
    #pragma unroll
    for (int j=0; j<N; ++j) {
        valid &= isfinite(v[j]) && v[j] >= 0.f;
        peak = fmaxf(peak, v[j]);
        mx = fmaxf(mx, fabsf(x[j]));
    }
    peak = max32(peak);
    mx = max32(mx);
    if (!__all_sync(FULL, valid) || !(peak > 0.f) || mx == 0.f) return best;
    #pragma unroll
    for (int j=0; j<N; ++j) v[j] /= peak;
    float loss = CUDART_INF_F;
    probe<Had>(x, raw, v, best, loss, best);
    if (last != best) probe<Had>(x, raw, v, last, loss, best);
    #pragma unroll 1
    for (int i=0; i<4; ++i) {
        float alpha = i==0 ? 1.f : i==1 ? .88f : i==2 ? .76f : .64f;
        float s = rounded(fmaxf(mx*alpha/7.f, 1.e-30f));
        float c = probe<Had>(x, raw, v, s, loss, best);
        if (c != s) probe<Had>(x, raw, v, c, loss, best);
    }
    float c = probe<Had>(x, raw, v, best, loss, best);
    #pragma unroll 1
    for (int i=0; i<2 && c!=best; ++i) {
        float prev = best;
        c = probe<Had>(x, raw, v, c, loss, best);
        if (prev == best) break;
    }
    return best;
}
constexpr int Experts = 256, Hidden = 3072;
__global__ void norms(const B* src, float* teacher, int il) {
    int j = blockIdx.x*8 + threadIdx.x/32;
    int gate = (j/il*2*il + j%il)*Hidden;
    float gg = 0, uu = 0;
    #pragma unroll 4
    for (int k=0; k<Hidden; k+=128) {
        float g[4], u[4];
        load(src+gate+k, g);
        load(src+gate+il*Hidden+k, u);
        #pragma unroll
        for (int i=0; i<4; ++i) { gg += g[i]*g[i]; uu += u[i]*u[i]; }
    }
    gg = sum(gg); uu = sum(uu);
    if (!(threadIdx.x&31)) teacher[j] = sqrtf(gg)*sqrtf(uu);
}
template<bool Had>
__global__ void down(B* src, uint8_t* dst, B* scales, const float* teacher, int il) {
    int id = blockIdx.x*8 + threadIdx.x/32, off = id*64;
    int e = off/(Hidden*il), k = off%il + 2*(threadIdx.x&31);
    float raw[2];
    load(src+off, raw);
    float x[2] = {raw[0], raw[1]};
    if constexpr (Had) {
        transform(x);
        #pragma unroll
        for (int j=0; j<2; ++j) {
            B b = __float2bfloat16_rn(x[j]);
            src[off+2*(threadIdx.x&31)+j] = b;
            x[j] = __bfloat162float(b);
        }
    }
    float v[2] = {teacher[e*il+k], teacher[e*il+k+1]};
    emit<INT4>(x, weighted<Had>(x, raw, v), dst+id*32, scales+id);
}
template<int F>
__global__ void lowbit(const B* src, uint8_t* dst, B* scales, int cols, int g,
                       int groups, int count, bool had, bool refine) {
    int id = blockIdx.x*8 + threadIdx.x/32;
    if (id >= count) return;
    int k = id % groups * g;
    int64_t offset = int64_t(id/groups)*cols + k;
    dst += offset*(F == INT3 ? 3 : 4)/8;
    if (g == 128 && k+128 <= cols) pack<F,4>(src+offset, dst, scales+id, had, refine);
    else pack<F,2>(src+offset, dst, scales+id, had, refine);
}
__global__ void cast32(const B* src, float* dst, int64_t n) {
    int64_t i = int64_t(blockIdx.x)*256 + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}
__global__ void fp8(const B* src, uint8_t* dst, float* scales,
                    int rows, int cols, int tiles_m, int tiles_k) {
    int tile = blockIdx.x, t = threadIdx.x;
    int e = tile / (tiles_m*tiles_k);
    int r = (tile/tiles_k % tiles_m)*128;
    int c = (tile % tiles_k)*128;
    float mx = 0;
    for (int i = r + t/128; i < rows && i < r+128; i += 2) {
        if (c + t%128 < cols)
            mx = fmaxf(mx, fabsf(__bfloat162float(src[(int64_t(e)*rows+i)*cols+c+t%128])));
    }
    __shared__ float scratch[8];
    mx = max32(mx);
    if (!(t%32)) scratch[t/32] = mx;
    __syncthreads();
    if (t < 32) {
        float s = fmaxf(1.e-4f, max32(t < 8 ? scratch[t] : 0.f))/448.f;
        if (!t) { scales[tile] = s; scratch[0] = 1.f/s; }
    }
    __syncthreads();
    for (int i = r + t/128; i < rows && i < r+128; i += 2) {
        if (c + t%128 < cols) {
            int64_t pos = (int64_t(e)*rows+i)*cols+c+t%128;
            float x = __bfloat162float(src[pos])*scratch[0];
            dst[pos] = __nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f,x))).__x;
        }
    }
}
struct Targets { uint16_t* p[8]; };
template<class V, bool Replicate>
__global__ void distribute(const V* src, const __grid_constant__ Targets dest, unsigned begin, unsigned n,
                           unsigned inner, unsigned world) {
    unsigned i = blockIdx.x*256 + threadIdx.x;
    if (i >= n) return;
    unsigned ix = begin+i;
    V v = src[i];
    if constexpr (Replicate) {
        for (unsigned j = 0; j < world; ++j)
            reinterpret_cast<V*>(dest.p[j])[ix] = v;
    } else {
        unsigned part = ix / inner;
        unsigned rank = part % world;
        unsigned local = part/world*inner + ix%inner;
        reinterpret_cast<V*>(dest.p[rank])[local] = v;
    }
}
template<class V>
void scatter(const void* src, Targets dst, unsigned start, unsigned n,
             unsigned inner, int world, cudaStream_t st) {
    constexpr int width = sizeof(V)/2;
    n /= width;
    auto p = static_cast<const V*>(src);
    if (inner) distribute<V,false><<<(n+255)/256,256,0,st>>>(p,dst,start/width,n,inner/width,world);
    else distribute<V,true><<<(n+255)/256,256,0,st>>>(p,dst,start/width,n,0,world);
}
}
extern "C" int e9_cx96_norms(const B* src, float* v, int il, cudaStream_t st) {
    if (!src || !v || (il!=192 && il!=384) || (uintptr_t(src)&7) || (uintptr_t(v)&3))
        return cudaErrorInvalidValue;
    norms<<<Experts*il/8,256,0,st>>>(src,v,il);
    return cudaGetLastError();
}
extern "C" int e9_cx96_w2(B* src, uint8_t* q, B* s, const float* v,
                         int il, int had, cudaStream_t st) {
    if (!src || !v || !q || !s || (il!=192 && il!=384) || (uintptr_t(src)&3) ||
        (uintptr_t(q)&3) || (uintptr_t(v)&3) || (uintptr_t(s)&1)) return cudaErrorInvalidValue;
    int blocks = Experts*Hidden*il/512;
    if (had) down<true><<<blocks,256,0,st>>>(src,q,s,v,il);
    else down<false><<<blocks,256,0,st>>>(src,q,s,v,il);
    return cudaGetLastError();
}
extern "C" int e9_scatter(const void* src, void* const* host_ptrs, int world,
                          unsigned begin, unsigned length, unsigned inner, cudaStream_t st) {
    if (!src || !host_ptrs || world < 1 || world > 8 || !length || begin+length < begin ||
        length > 0x7fffffffu) return cudaErrorInvalidValue;
    Targets dst{};
    uintptr_t align = uintptr_t(src);
    for (int i = 0; i < world; ++i) {
        if (!host_ptrs[i]) return cudaErrorInvalidValue;
        dst.p[i] = static_cast<uint16_t*>(host_ptrs[i]);
        align |= uintptr_t(host_ptrs[i]);
    }
    if (align & 1) return cudaErrorInvalidValue;
    if (!(align & 15) && !((begin|length|inner)&7))
        scatter<uint4>(src,dst,begin,length,inner,world,st);
    else scatter<uint16_t>(src,dst,begin,length,inner,world,st);
    return cudaGetLastError();
}
extern "C" int e9_quant(const B* src, void* out, void* scale, int e, int rows, int cols,
                        int kind, int g, int had, int refine, cudaStream_t st) {
    if (!src || !out || e <= 0 || rows <= 0 || cols <= 0 || kind < 0 || kind > FP32 ||
        int64_t(e)*rows > 0xffffffffLL/cols || (kind != FP32 && !scale) ||
        (kind >= FP8 && had) || (uintptr_t(src)&1)) return cudaErrorInvalidValue;
    auto y = static_cast<uint8_t*>(out);
    int64_t n = int64_t(e)*rows*cols;
    if (kind == FP32) {
        if (uintptr_t(out)&3) return cudaErrorInvalidValue;
        cast32<<<(n+255)/256,256,0,st>>>(src,static_cast<float*>(out),n);
    } else if (kind == FP8) {
        if ((uintptr_t(scale)&3) || cols > 0x7fffff00 || rows > 0x7fffff00) return cudaErrorInvalidValue;
        int m = (rows+127)/128, k = (cols+127)/128;
        if (int64_t(e)*m*k > 0x7fffffff) return cudaErrorInvalidValue;
        fp8<<<e*m*k,256,0,st>>>(src,y,static_cast<float*>(scale),rows,cols,m,k);
    } else {
        if ((g != 64 && g != 128) || cols%64 || (uintptr_t(src)&7) ||
            (uintptr_t(out)&3) || (uintptr_t(scale)&1)) return cudaErrorInvalidValue;
        int groups = (cols-1)/g+1, count = e*rows*groups;
        auto s = static_cast<B*>(scale);
        int blocks = (count+7)/8;
        if (kind == INT4) lowbit<INT4><<<blocks,256,0,st>>>(src,y,s,cols,g,groups,count,had,refine);
        if (kind == INT3) lowbit<INT3><<<blocks,256,0,st>>>(src,y,s,cols,g,groups,count,had,refine);
        if (kind == FP4) lowbit<FP4><<<blocks,256,0,st>>>(src,y,s,cols,g,groups,count,had,refine);
    }
    return cudaGetLastError();
}
extern "C" int e9_fwht(const B* src, B* out, int rows, int cols, int g, cudaStream_t st) {
    if (!src || !out || rows <= 0 || cols <= 0 || cols%64 || (g != 64 && g != 128) ||
        ((uintptr_t(src)|uintptr_t(out)) & 7)) return cudaErrorInvalidValue;
    int groups = (cols-1)/g+1;
    if (int64_t(rows)*groups > 0x7fffffff) return cudaErrorInvalidValue;
    if (g == 64) fwht<64><<<rows*groups,32,0,st>>>(src,out,cols,groups);
    else fwht<128><<<rows*groups,32,0,st>>>(src,out,cols,groups);
    return cudaGetLastError();
}
namespace {
template<int Bits>
__global__ void retile(const uint8_t* src, const B* scales, uint32_t* words, B* os,
                       int rows, int groups, int tiles, bool fc) {
    int tile = blockIdx.x*4 + threadIdx.x/32;
    if (tile >= tiles) return;
    int lane = threadIdx.x % 32;
    int r = tile/groups * 16;
    int first = fc ? (r/rows)*rows + (r%rows)/2 : r;
    int delta = fc ? rows/2 : 8;
    int base = (first + lane/4)*groups + tile%groups;
    int q[16];
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        int idx = base + side*delta*groups;
        if (!(lane%4)) os[tile*16 + (lane/4)*2 + side] = scales[idx];
        auto p = src + (int64_t(idx)*4 + lane%4)*(2*Bits);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned v = 0;
            #pragma unroll
            for (int b = 0; b < Bits; ++b) v |= unsigned(p[half*Bits+b]) << (8*b);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned pair = (v >> (2*j*Bits)) & ((1u << (2*Bits))-1);
                q[8*half + 2*j + side] = int((pair & ((1u<<Bits)-1)) | ((pair >> Bits) << 16));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Bits; ++j) {
        unsigned v = 0;
        #pragma unroll
        for (int i = 0; i < 16/Bits; ++i) v |= unsigned(q[j*(16/Bits)+i]) << (Bits*i);
        if constexpr (Bits == 3) v |= ((unsigned(q[15]) >> j) & 0x10001u) << 15;
        words[tile*32*Bits + (Bits == 3 ? 32*j + lane : lane*4 + j)] = v;
    }
}
}
extern "C" int e9_retile(const uint8_t* src, const B* scales, uint32_t* dst, B* os,
                         int experts, int rows, int cols, int bits, int fc, cudaStream_t st) {
    if (!src || !scales || !dst || !os || (bits != 3 && bits != 4) || experts <= 0 ||
        rows <= 0 || cols <= 0 || rows%16 || cols%64 || int64_t(experts)*rows > 0xffffffffLL/cols ||
        ((uintptr_t(scales)|uintptr_t(os))&1) || (uintptr_t(dst)&3)) return cudaErrorInvalidValue;
    int tiles = int64_t(experts)*rows*cols/1024;
    int blocks = (tiles+3)/4;
    if (bits == 3) retile<3><<<blocks,128,0,st>>>(src,scales,dst,os,rows,cols/64,tiles,fc);
    else retile<4><<<blocks,128,0,st>>>(src,scales,dst,os,rows,cols/64,tiles,fc);
    return cudaGetLastError();
}
