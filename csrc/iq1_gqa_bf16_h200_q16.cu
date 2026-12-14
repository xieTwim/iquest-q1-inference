// Hopper BF16 GQA decode and prefill kernel with sliding-window attention and attention sinks.
#include "iq1_gqa_bf16_h200_q16.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
namespace iq1::bq16 {
namespace {
using BF = __nv_bfloat16;
using U = uint32_t;
using L = uint64_t;
#define DEV __device__ __forceinline__
constexpr int D = 128, TileBytes = 64 * D * 2;
struct Args {
    Plan p;
    int pitch, pages, mask_step, format, flags, stride;
    float scale;
    const BF *query, *k, *v, *sink;
    const int *table, *lengths;
    const U* mask;
    const int *pos, *full;
    void* out;
    float *scales, *partial, *stats;
    DEV float* part(int row, int s) const {
        return partial + (size_t(row) * stride + s) * kRecord;
    }
};
DEV float weight(float x, float m) {
    if (x == -INFINITY) return 0.f;
    float w;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(w) : "f"(x - m));
    return w;
}
DEV U packed(float x, float y) {
    __nv_bfloat162 z = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const U*>(&z);
}
DEV U swizzle(int r, int ch) {
    return (ch >> 3) * 8192 + (r * 8 + ((ch ^ r) & 7)) * 16;
}
DEV void copy16(U dst, const BF* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
DEV void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
DEV L desc(U addr, int leading) {
    return ((addr >> 4) & 16383u) | (L(leading) << 16) | (64ull << 32) | (1ull << 62);
}
#define R8(i) "+f"(d[i]),"+f"(d[i+1]),"+f"(d[i+2]),"+f"(d[i+3]), \
              "+f"(d[i+4]),"+f"(d[i+5]),"+f"(d[i+6]),"+f"(d[i+7])
#define R32 R8(0),R8(8),R8(16),R8(24)
#define D32 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
template<int N> DEV void pin(float (&d)[N]) {
    #pragma unroll
    for (int i=0; i<N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
template<int N> DEV void retire(float (&d)[N]) {
    asm volatile("wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;" ::: "memory");
    pin(d);
}
DEV void qk(float (&d)[32], U q, U k) {
    pin(d);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int i=0; i<8; ++i) {
        U off = (i >> 2) * 8192 + (i & 3) * 32;
        asm volatile(
            "{ .reg .pred accumulate; setp.ne.b32 accumulate, %34, 0; "
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{" D32 "}, %32, %33, accumulate, 1, 1, 0, 0; }"
            : R32 : "l"(desc(q+off, 1)), "l"(desc(k+off, 1)), "r"(i));
    }
    retire(d);
}
DEV void pv(float (&d)[64], const U prob[4][4], U v) {
    pin(d);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int i=0; i<4; ++i) {
        asm volatile(
            "{ .reg .pred accumulate; setp.ne.b32 accumulate, 1, 0; "
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
            "{" D32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
            "{%64,%65,%66,%67}, %68, accumulate, 1, 1, 1; }"
            : R32,R8(32),R8(40),R8(48),R8(56)
            : "r"(prob[i][0]), "r"(prob[i][1]), "r"(prob[i][2]), "r"(prob[i][3]),
              "l"(desc(v+i*2048, 512)));
    }
    retire(d);
}
#undef R8
#undef R32
#undef D32
DEV size_t page(const Args& a, int b, int t) {
    if (a.flags & 4) return size_t(b)*a.pitch + ((t & ~63) % a.pitch);
    if (!a.table) return size_t(b) * a.p.cap + (t & ~63);
    int id = a.table[size_t(b) * a.pitch + (t >> 6)];
    if (unsigned(id) >= unsigned(a.pages)) __trap();
    return size_t(id) * 64;
}
template<int Groups>
DEV void stage(const Args& a, int b, int g, int len, int base, U dst) {
    size_t lo = page(a, b, base);
    int next = (base & ~63) + 64;
    size_t hi = ((base & 63) && next < len) ? page(a, b, next) : 0;
    int ch = threadIdx.x & 15;
    #pragma unroll
    for (int i=0; i<8/Groups; ++i) {
        int r = i * 8 * Groups + (threadIdx.x >> 4);
        int t = base + r;
        size_t phys = (t < next ? lo : hi) + (t & 63);
        size_t off = t < len ? (phys * a.p.h + g) * D + ch * 8 : 0;
        U addr = dst + swizzle(r, ch);
        copy16(addr, a.k + off, t < len);
        copy16(addr + TileBytes, a.v + off, t < len);
    }
    commit();
}
template<int Groups>
__global__ __launch_bounds__(128 * Groups, 1) void verify(Args a) {
    const Plan p = a.p;
    int b = blockIdx.y / p.h, g = blockIdx.y % p.h, sid = blockIdx.x;
    int len = a.lengths[b];
    if (unsigned(len) > unsigned(p.cap)) __trap();
    int n = p.splits(len);
    if (sid >= n) return;
    int lo = p.tiles(len) * sid / n, hi = p.tiles(len) * (sid + 1) / n;
    int wg = threadIdx.x >> 7, tid = threadIdx.x & 127;
    int lane = tid & 31, pair = lane & 3, warp = tid >> 5;
    int first_q = blockIdx.z*16 + 8*wg;
    int local = warp * 16 + (lane >> 2), count = min(48, (p.q - first_q) * 6);
    int prefix = len - p.q;
    auto row = [&](int r) { return (((b * p.q + first_q + r / 6) * p.h + g) * 6 + r % 6); };
    extern __shared__ __align__(1024) unsigned char smem[];
    U start = U(__cvta_generic_to_shared(smem));
    U qa = start + wg * TileBytes, kv = start + Groups * TileBytes;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        int r = (tid >> 4) + 8 * i, ch = tid & 15;
        size_t off = r < count ? size_t(row(r)) * D + ch * 8 : 0;
        copy16(qa + swizzle(r, ch), a.query + off, r < count);
    }
    commit();
    int first = p.first(len);
    stage<Groups>(a, b, g, len, first + lo * 64, kv);
    U bits[2] = {};
    int pos[2] = {};
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int r = local + 8 * i;
        if (r < count) {
            int j = first_q + r / 6;
            int idx = (a.mask_step < 0 ? 0 : b * p.q) + j;
            U mask = a.mask ? a.mask[idx * abs(a.mask_step)] : 0;
            bits[i] = a.mask ? mask & ((1u << p.q) - 1) : 0;
            int depth = a.mask ? max(0, __popc(bits[i]) - 1) : j;
            int offset = a.full ? a.full[b] - len : 0;
            pos[i] = a.pos ? a.pos[b * p.q + j] - offset : prefix + depth;
        }
    }
    float m[2] = {-INFINITY,-INFINITY}, l[2] = {}, acc[64] = {};
    const float scale2 = a.scale * 1.4426950408889634f;
    #pragma unroll 1
    for (int tile=lo; tile<hi; ++tile) {
        int base = first + 64 * tile;
        U slot = ((tile - lo) & 1) * 2 * TileBytes;
        if (tile+1 < hi) {
            stage<Groups>(a, b, g, len, base+64, kv + 2*TileBytes - slot);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        float scores[32] = {};
        qk(scores, qa, kv + slot);
        U prob[4][4], residual[4][4];
        bool middle = (!p.window || base >= len - p.window) && base+64 <= prefix;
        #pragma unroll
        for (int i=0; i<2; ++i) {
            L valid = ~0ull;
            if (!middle) {
                if (a.mask) valid = visible(base, prefix, pos[i], p.window, bits[i]);
                else {
                    valid = below(pos[i]+1-base);
                    if (p.window) valid &= ~below(pos[i]+1-p.window-base);
                }
            }
            valid >>= pair * 2;
            float high = -INFINITY;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float* s = scores + 4*j + 2*i;
                s[0] = (valid & (1ull << (8*j))) ? s[0] * scale2 : -INFINITY;
                s[1] = (valid & (2ull << (8*j))) ? s[1] * scale2 : -INFINITY;
                high = fmaxf(high, fmaxf(s[0], s[1]));
            }
            high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, 1));
            high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, 2));
            float nm = fmaxf(m[i], high), sum = 0;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                float x = weight(scores[4*j+2*i], nm), y = weight(scores[4*j+2*i+1], nm);
                sum += x + y;
                int k = (j & 1)*2+i;
                prob[j/2][k] = packed(x, y);
                residual[j/2][k] = packed(x - float(__float2bfloat16_rn(x)),
                                          y - float(__float2bfloat16_rn(y)));
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            float keep = weight(m[i], nm);
            l[i] = fmaf(l[i], keep, sum);
            if (nm != m[i]) {
                #pragma unroll
                for (int j=0; j<16; ++j) {
                    acc[4*j+2*i] *= keep;
                    acc[4*j+2*i+1] *= keep;
                }
            }
            m[i] = nm;
        }
        pv(acc, prob, kv + slot + TileBytes);
        if (!(a.flags & 2)) pv(acc, residual, kv + slot + TileBytes);
        __syncthreads();
    }
    float* tmp = reinterpret_cast<float*>(smem) + wg * 48 * kRecord;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int r = local + i * 8;
        if (r < count) {
            float* dst = tmp + r * kRecord;
            #pragma unroll
            for (int j=0; j<16; ++j) {
                dst[8*j+2*pair] = acc[4*j+2*i];
                dst[8*j+2*pair+1] = acc[4*j+2*i+1];
            }
            if (!pair) { dst[D] = m[i]; dst[D+1] = l[i]; }
        }
    }
    __syncthreads();
    for (int r=warp; r<count; r+=4) {
        float* src = tmp + r * kRecord;
        float* dst = a.part(row(r), sid);
        reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<float4*>(src)[lane];
        if (!lane) *reinterpret_cast<float2*>(dst+D) = make_float2(src[D],src[D+1]);
    }
}
DEV void finish(Args a, int row, int lane, float m, float l, float4 x) {
    int g = (row / 6) % a.p.h;
    size_t off = size_t(row) * D + 4 * lane;
    float gate = 0, inv = 0, lse = -INFINITY;
    if (l > 0.f) {
        float dot = 0;
        #pragma unroll
        for (int j=0; j<4; ++j)
            dot += float(a.query[off+j]) * float(a.sink[g*D+4*lane+j]);
        #pragma unroll
        for (int d=16; d; d/=2) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        lse = fmaf(m, 0.6931471805599453f, logf(l));
        gate = __fdiv_rn(1.f, 1.f + expf(a.scale * dot - lse));
        inv = __fdividef(1.f, l) * gate;
    }
    if (a.stats && !lane) { a.stats[2*row] = lse; a.stats[2*row+1] = gate; }
    x = make_float4(x.x*inv, x.y*inv, x.z*inv, x.w*inv);
    if (a.format == 1) {
        reinterpret_cast<float4*>(a.out)[off/4] = x;
        return;
    }
    auto low = __floats2bfloat162_rn(x.x, x.y), high = __floats2bfloat162_rn(x.z, x.w);
    if (a.format == 0) {
        auto out = reinterpret_cast<__nv_bfloat162*>(a.out) + off/2;
        out[0] = low; out[1] = high;
    } else {
        float2 u = __bfloat1622float2(low), v = __bfloat1622float2(high);
        float peak = fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(v.x), fabsf(v.y)));
        #pragma unroll
        for (int d=16; d; d/=2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        peak = fmaxf(peak, 1.e-10f);
        float mul = __fdividef(448.f, peak);
        auto out = reinterpret_cast<__nv_fp8x2_e4m3*>(a.out) + off/2;
        out[0] = __nv_fp8x2_e4m3(make_float2(u.x*mul, u.y*mul));
        out[1] = __nv_fp8x2_e4m3(make_float2(v.x*mul, v.y*mul));
        int hq = a.p.h * 6, pad = (a.p.batch * a.p.q + 3) & ~3;
        if (!lane) a.scales[(a.flags & 8) ? row : row/hq + (row%hq)*pad] = peak * (1.f/448.f);
    }
}
template<bool UniformPair>
__global__ void merge(Args a) {
    int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n = a.p.splits(a.lengths[row / (a.p.q * a.p.h * 6)]);
    int warps = blockDim.x >> 5;
    float m = -INFINITY, l = 0;
    float4 acc = {};
    for (int i=warp; i<n; i+=warps) {
        const float* ptr = a.part(row, i);
        float4 x = reinterpret_cast<const float4*>(ptr)[lane];
        float2 ml;
        if constexpr (UniformPair) {
            ml = *reinterpret_cast<const float2*>(ptr+D);
        } else {
            ml.x = __shfl_sync(0xffffffffu, lane ? 0.f : ptr[D], 0);
            ml.y = __shfl_sync(0xffffffffu, lane ? 0.f : ptr[D+1], 0);
        }
        float nm = fmaxf(m, ml.x), f = weight(m, nm), w = weight(ml.x, nm);
        acc.x = fmaf(x.x, w, acc.x*f); acc.y = fmaf(x.y, w, acc.y*f);
        acc.z = fmaf(x.z, w, acc.z*f); acc.w = fmaf(x.w, w, acc.w*f);
        l = fmaf(ml.y, w, l*f);
        m = nm;
    }
    if (warps == 1) {
        finish(a, row, lane, m, l, acc);
        return;
    }
    __shared__ float2 ml[4];
    __shared__ float4 values[4][32];
    values[warp][lane] = acc;
    if (!lane) ml[warp] = make_float2(m,l);
    __syncthreads();
    if (warp) return;
    m = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
    acc = {};
    l = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float w = weight(ml[i].x, m);
        float4 x = values[i][lane];
        l = fmaf(ml[i].y, w, l);
        acc.x = fmaf(x.x, w, acc.x); acc.y = fmaf(x.y, w, acc.y);
        acc.z = fmaf(x.z, w, acc.z); acc.w = fmaf(x.w, w, acc.w);
    }
    finish(a, row, lane, m, l, acc);
}
#undef DEV
template<int Groups> constexpr int bytes = (Groups + 4) * TileBytes;
}
}
extern "C" size_t iq1_bq_size(int b, int q, int h, int cap, int window, int forced) {
    return iq1::bq16::Plan{b,q,h,cap,window,forced}.floats();
}
extern "C" int iq1_bq_prepare() {
    using namespace iq1::bq16;
    auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
    auto rc = cudaFuncSetAttribute(verify<1>, attr, bytes<1>);
    return rc == cudaSuccess ? cudaFuncSetAttribute(verify<2>, attr, bytes<2>) : rc;
}
extern "C" int iq1_bq_run(int b, int q, int h, int cap, int window, int forced,
                          int pitch, int pages, int mask_step, int format, int flags, float scale,
                          const void* query, const void* k, const void* v, const void* sink,
                          const int* table, const int* lengths, const uint32_t* mask,
                          const int* q_pos, const int* full_lengths, void* output,
                          float* scales, float* partial, float* stats, void* stream) {
    using namespace iq1::bq16;
    Plan p{b,q,h,cap,window,forced};
    if (!p.valid() || !query || !k || !v || !sink || !lengths || !output || !partial ||
        (table && (pitch < (cap+63)/64 || pages < 1)) ||
        (mask && (q>24 || !mask_step || mask_step < -2 || mask_step > 2)) ||
        format < 0 || format > 2 || (format == 2 && !scales) || (flags & ~15) ||
        ((flags & 4) && (table || !window || pitch < 1 || (pitch & 63) ||
                         pitch < (cap < window+q-1 ? cap : window+q-1))) ||
        ((uintptr_t(query) | uintptr_t(k) | uintptr_t(v) | uintptr_t(partial) |
          uintptr_t(output)) & 15)) return cudaErrorInvalidValue;
    int s = p.splits(cap);
    Args a{p,pitch,pages,mask_step,format,flags,s,scale,
           static_cast<const BF*>(query),static_cast<const BF*>(k),static_cast<const BF*>(v),
           static_cast<const BF*>(sink),table,lengths,mask,q_pos,full_lengths,output,scales,partial,stats};
    auto st = static_cast<cudaStream_t>(stream);
    dim3 grid(s, b*h, (q+15)/16);
    if (q <= 8) verify<1><<<grid,128,bytes<1>,st>>>(a);
    else verify<2><<<grid,256,bytes<2>,st>>>(a);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    int rows = b*q*h*6, threads = s < 8 ? 32 : 128;
    if (flags & 1) merge<false><<<rows,threads,0,st>>>(a);
    else merge<true><<<rows,threads,0,st>>>(a);
    return cudaGetLastError();
}
