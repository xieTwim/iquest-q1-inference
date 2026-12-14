#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#ifndef APEX_ENABLE_W3
#define APEX_ENABLE_W3 1
#endif
#ifndef APEX_WARP_SMEM_SWIZZLE
#define APEX_WARP_SMEM_SWIZZLE 1
#endif
namespace apex::moe {
using BF = __nv_bfloat16;
constexpr int kHidden = 3072, kExperts = 256, kKbW13 = kHidden / 128, kN256W2 = kHidden / 256;
constexpr int kMaxRows = 32, kThreads = 288, kUpStagesW4 = 4, kUpStagesFp8 = 3, kDownStages = 3;
enum WeightFmt : int { kFmtFp8 = 0, kFmtFp4 = 1, kFmtInt4 = 2, kFmtW3 = 3 };
template <int F> constexpr int tile_weight_bytes() {
  return (F == kFmtFp8) ? 16384 : (F == kFmtW3) ? 6144 : 8192;
}
template <int F> constexpr int up_stages() { return (F == kFmtFp8) ? kUpStagesFp8 : kUpStagesW4; }
__device__ __forceinline__ uint32_t saddr(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(saddr(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* m, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(saddr(m)), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(saddr(m)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, int ph) {
  asm volatile("{ .reg .pred P1; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1; @!P1 bra W_%=; }"
               :: "r"(saddr(m)), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t evict_first_pol() {
  uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* tm, int c0, int c1, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];"
               :: "r"(saddr(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(saddr(m)) : "memory");
}
__device__ __forceinline__ void tma_2d_hint(void* dst, const CUtensorMap* tm, int c0, int c1, uint64_t* m, uint64_t p) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
               "[%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(saddr(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(saddr(m)), "l"(p) : "memory");
}
__device__ __forceinline__ uint64_t desc128(uint32_t a) {
  return uint64_t((a >> 4) & 0x3FFF) | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}
__device__ __forceinline__ uint64_t desc64(uint32_t a) {
  return uint64_t((a >> 4) & 0x3FFF) | (1ULL << 16) | (32ULL << 32) | (2ULL << 62);
}
__device__ __forceinline__ unsigned pk_bf2(float a, float b) {
  unsigned p; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(a), "f"(b)); return p;
}
__device__ __forceinline__ uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
  uint32_t o; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o) : "r"(lo), "r"(hi), "r"(sel)); return o;
}
__device__ __forceinline__ uint2 unpack8_fp4(uint32_t w) {
  uint32_t x, yl, y;
  asm("and.b32 %0, %1, 0x9c9c9c9c;" : "=r"(x) : "r"(w));
  asm("and.b32 %0, %1, 0x8c8c8c8c;" : "=r"(yl) : "r"(w << 2));
  asm("lop3.b32 %0, %1, 0x10101010, %2, 0xea;" : "=r"(y) : "r"(w >> 2), "r"(yl));
  return make_uint2(x, y);
}
__device__ __forceinline__ uint32_t dec4_int4(uint32_t sel, uint32_t sgn) {
  uint32_t mag = prmt(0x44403800u | (threadIdx.x & 0x80u), 0x4e4c4a48u, sel), res;
  asm("lop3.b32 %0, %1, 0x80808080, %2, 0xb8;" : "=r"(res) : "r"(mag), "r"(sgn));
  return res;
}
__device__ __forceinline__ uint2 unpack8_int4(uint32_t w) {
  uint32_t s = w & 0x77777777u;
  return make_uint2(dec4_int4(s, w << 4), dec4_int4(s >> 16, w));
}
#if APEX_ENABLE_W3
__device__ __forceinline__ uint32_t dec4_w3(uint32_t b12) {
  uint32_t sel = (b12 & 0x7u) | ((b12 & 0x38u) << 1) | ((b12 & 0x1C0u) << 2) | ((b12 & 0xE00u) << 3);
  return prmt(0x4640382cu, 0xc6c0b8acu, sel);
}
__device__ __forceinline__ uint2 unpack8_w3(uint32_t w24) {
  return make_uint2(dec4_w3(w24 & 0xFFFu), dec4_w3((w24 >> 12) & 0xFFFu));
}
__device__ __forceinline__ uint4 load_w3_quad(const uint8_t* base, int q) {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(base + q * 12);
  uint32_t p0 = p[0], p1 = p[1], p2 = p[2];
  return make_uint4(p0 & 0xFFFFFFu, (p0 >> 24) | ((p1 & 0xFFFFu) << 8), (p1 >> 16) | ((p2 & 0xFFu) << 16), p2 >> 8);
}
#endif
template <int F> __device__ __forceinline__ uint2 unpack8(uint32_t w) {
  if constexpr (F == kFmtFp4) return unpack8_fp4(w);
  else if constexpr (F == kFmtInt4) return unpack8_int4(w);
#if APEX_ENABLE_W3
  else return unpack8_w3(w);
#else
  else return unpack8_fp4(w);
#endif
}
struct WarpA {
  uint2 x, y;
  __device__ __forceinline__ void retire() const {
    asm volatile("" :: "r"(x.x), "r"(x.y), "r"(y.x), "r"(y.y) : "memory");
  }
};
#define M4(C,i)  C(d[i]),C(d[i+1]),C(d[i+2]),C(d[i+3])
#define M8(C,i)  M4(C,i),M4(C,i+4)
#define M12(C,i) M8(C,i),M4(C,i+8)
#define M16(C,i) M8(C,i),M8(C,i+8)
#define MPL(x) "+f"(x)
#define MEQ(x) "=f"(x)
#define D4  "%0,%1,%2,%3"
#define D8  D4 ",%4,%5,%6,%7"
#define D12 D8 ",%8,%9,%10,%11"
#define D16 D12 ",%12,%13,%14,%15"
template <int R> __device__ __forceinline__ void packed_mma(float* d, uint2 x, uint2 y, uint64_t b, int k);
#define DEF_PMMA(R, DL, DM, A0, A1, A2, A3, B, K) \
  template <> __device__ __forceinline__ void packed_mma<R>(float* d, uint2 x, uint2 y, uint64_t b, int k) { \
    asm volatile("{.reg .pred p; setp.ne.u32 p, %" #K ", 0; wgmma.fence.sync.aligned;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, {%" #A0 ",%" #A1 ",%" #A2 ",%" #A3 "}, %" #B ", p, 1, 1;}" \
      : DM(MPL,0) : "r"(x.x), "r"(y.x), "r"(x.y), "r"(y.y), "l"(b), "r"(k) : "memory"); }
DEF_PMMA(8,  D4,  M4,  4,  5,  6,  7,  8,  9)
DEF_PMMA(16, D8,  M8,  8,  9,  10, 11, 12, 13)
DEF_PMMA(24, D12, M12, 12, 13, 14, 15, 16, 17)
DEF_PMMA(32, D16, M16, 16, 17, 18, 19, 20, 21)
#undef DEF_PMMA
template <int R, int K> __device__ __forceinline__ void fp8_ss(float* d, uint64_t w, uint64_t a);
#define DEF_SS4(R, DL, DM, WI, AI) \
  template <> __device__ __forceinline__ void fp8_ss<R, 4>(float* d, uint64_t w, uint64_t a) { \
    asm volatile("{.reg .b64 W, A; mov.b64 W, %" #WI "; mov.b64 A, %" #AI "; wgmma.fence.sync.aligned;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 0, 1, 1; add.u64 W,W,2; add.u64 A,A,2;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 1, 1, 1; add.u64 W,W,2; add.u64 A,A,2;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 1, 1, 1; add.u64 W,W,2; add.u64 A,A,2;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 1, 1, 1; wgmma.commit_group.sync.aligned;}" \
      : DM(MEQ,0) : "l"(w), "l"(a) : "memory"); }
#define DEF_SS2(R, DL, DM, WI, AI) \
  template <> __device__ __forceinline__ void fp8_ss<R, 2>(float* d, uint64_t w, uint64_t a) { \
    asm volatile("{.reg .b64 W, A; mov.b64 W, %" #WI "; mov.b64 A, %" #AI "; wgmma.fence.sync.aligned;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 0, 1, 1; add.u64 W,W,2; add.u64 A,A,2;" \
      "wgmma.mma_async.sync.aligned.m64n" #R "k32.f32.e4m3.e4m3 {" DL "}, W, A, 1, 1, 1; wgmma.commit_group.sync.aligned;}" \
      : DM(MEQ,0) : "l"(w), "l"(a) : "memory"); }
DEF_SS4(8, D4, M4, 4, 5)   DEF_SS4(16, D8, M8, 8, 9)   DEF_SS4(24, D12, M12, 12, 13) DEF_SS4(32, D16, M16, 16, 17)
DEF_SS2(8, D4, M4, 4, 5)   DEF_SS2(16, D8, M8, 8, 9)   DEF_SS2(24, D12, M12, 12, 13) DEF_SS2(32, D16, M16, 16, 17)
#undef DEF_SS4
#undef DEF_SS2
#undef M4
#undef M8
#undef M12
#undef M16
#undef MPL
#undef MEQ
#undef D4
#undef D8
#undef D12
#undef D16
template <int R, int F>
__device__ __forceinline__ void drain_w13(
    float (&part)[R / 2], const uint8_t* st, int pan, uint32_t addr, WarpA (&b)[2]) {
  uint64_t ad = desc128(addr + tile_weight_bytes<F>());
  if constexpr (F == kFmtFp8) {
    fp8_ss<R, 4>(part, desc128(addr + pan * 8192), ad);
  } else {
    int l128 = threadIdx.x & 127; uint4 v0, v1;
    if constexpr (F == kFmtW3) {
#if APEX_ENABLE_W3
      v0 = load_w3_quad(st, pan * 256 + l128); v1 = load_w3_quad(st, pan * 256 + 128 + l128);
#endif
    } else {
      const uint4* q = reinterpret_cast<const uint4*>(st) + pan * 256 + l128; v0 = q[0]; v1 = q[128];
    }
    b[0] = {unpack8<F>(v0.x), unpack8<F>(v0.y)};
    packed_mma<R>(part, b[0].x, b[0].y, ad, 0); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    b[1] = {unpack8<F>(v0.z), unpack8<F>(v0.w)};
    packed_mma<R>(part, b[1].x, b[1].y, ad | 2, 1); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); b[0].retire();
    b[0] = {unpack8<F>(v1.x), unpack8<F>(v1.y)};
    packed_mma<R>(part, b[0].x, b[0].y, ad | 4, 1); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); b[1].retire();
    b[1] = {unpack8<F>(v1.z), unpack8<F>(v1.w)};
    packed_mma<R>(part, b[1].x, b[1].y, ad | 6, 1); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
}
template <int R, int F>
__device__ __forceinline__ void drain_w2(
    float (&part)[2][R / 2], const uint8_t* st, int half, uint32_t addr, WarpA (&b)[2]) {
  uint64_t ad = desc64(addr + tile_weight_bytes<F>());
  if constexpr (F == kFmtFp8) {
    fp8_ss<R, 2>(part[0], desc64(addr + half * 4096), ad);
    fp8_ss<R, 2>(part[1], desc64(addr + 8192 + half * 4096), ad);
  } else {
    int l128 = threadIdx.x & 127; uint4 v0, v1;
    if constexpr (F == kFmtW3) {
#if APEX_ENABLE_W3
      v0 = load_w3_quad(st, half * 128 + l128); v1 = load_w3_quad(st, (2 + half) * 128 + l128);
#endif
    } else {
      const uint4* q = reinterpret_cast<const uint4*>(st); v0 = q[half * 128 + l128]; v1 = q[(2 + half) * 128 + l128];
    }
    b[0] = {unpack8<F>(v0.x), unpack8<F>(v0.y)};
    packed_mma<R>(part[0], b[0].x, b[0].y, ad, 0); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    b[1] = {unpack8<F>(v0.z), unpack8<F>(v0.w)};
    packed_mma<R>(part[0], b[1].x, b[1].y, ad | 2, 1); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); b[0].retire();
    b[0] = {unpack8<F>(v1.x), unpack8<F>(v1.y)};
    packed_mma<R>(part[1], b[0].x, b[0].y, ad, 0); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); b[1].retire();
    b[1] = {unpack8<F>(v1.z), unpack8<F>(v1.w)};
    packed_mma<R>(part[1], b[1].x, b[1].y, ad | 2, 1); asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
}
__device__ __forceinline__ void stm2(uint32_t dst, const float* v) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};"
               :: "r"(dst), "r"(pk_bf2(v[0], v[1])), "r"(pk_bf2(v[2], v[3])) : "memory");
}
__device__ __forceinline__ void stm4(uint32_t dst, const float* v) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
               :: "r"(dst), "r"(pk_bf2(v[0], v[1])), "r"(pk_bf2(v[2], v[3])),
                  "r"(pk_bf2(v[4], v[5])), "r"(pk_bf2(v[6], v[7])) : "memory");
}
template <int R, int C>
__device__ __forceinline__ void stmatrix_ep_swz(BF (&ep)[kMaxRows][C], const float* v, int c0, int wtid) {
  int lane = wtid & 31, col = c0 + (wtid >> 5) * 16 + (lane & 8);
#if APEX_WARP_SMEM_SWIZZLE
  int swz = col ^ ((lane & 7) * 8);
#else
  int swz = col;
#endif
  if constexpr (R == 8) {
    stm2(saddr(&ep[lane & 7][swz]), v);
  } else if constexpr (R == 16) {
    stm4(saddr(&ep[(lane >> 4) * 8 + (lane & 7)][swz]), v);
  } else if constexpr (R == 24) {
    stm4(saddr(&ep[(lane >> 4) * 8 + (lane & 7)][swz]), v);
    stm2(saddr(&ep[16 + (lane & 7)][swz]), v + 8);
  } else {
    stm4(saddr(&ep[(lane >> 4) * 8 + (lane & 7)][swz]), v);
    stm4(saddr(&ep[16 + (lane >> 4) * 8 + (lane & 7)][swz]), v + 8);
  }
}
}
