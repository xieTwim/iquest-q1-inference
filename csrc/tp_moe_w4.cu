#include "apex_rt.h"
#include "batch_cap.cuh"
#include "moe_w4.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
namespace apex::moe {
namespace {
struct Tile { int expert, start, live, rows; };
struct Meta { int counts[kExperts], starts[kExperts], ntiles; };
struct Data {
  const void* x; const float *x_sx, *s1, *s2;
  const int32_t* ids; const float* weights;
  Meta* meta; int32_t* ordinal; Tile* tiles;
  uint8_t *qx, *qm; float *sx, *sm, *sorted_w;
  BF *partial, *y;
};
struct Shape { CUtensorMap map_x, map_mid; int up_ctas, down_ctas; };
struct Context : Shape {
  Shape t8;
  CUtensorMap map_w1, map_w2;
  Data data;
  int world, i_local, fmt, max_tokens, cap;
  bool input_is_fp8;
};
union Bf8 { uint4 vec; uint16_t h[8]; };
union Fp16 { uint4 vec; uint16_t pair[8]; };
template <bool Tiny, bool InFp8, int B=kMaxRows>
__global__ __launch_bounds__(256, 4) void plan_quant_tp(Data d, int t) {
  __shared__ int hist[kExperts], start[kExperts], base[kExperts], rows[8];
  int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, slot = tok * 8 + tid;
  int own = (tid < 8) ? d.ids[slot] : -1;
  bool local = unsigned(own) < unsigned(kExperts);
  hist[tid] = 0;
  int hits = __syncthreads_count(local);
  if (!hits && tok) { if (tid < 8) d.ordinal[slot] = -1; return; }
  Bf8 lo{}, hi{};
  if constexpr (!Tiny && !InFp8) {
    if (hits && tid < 192) {
      auto* xp = reinterpret_cast<const uint4*>(static_cast<const BF*>(d.x) + size_t(tok) * kHidden) + tid * 2;
      lo.vec = xp[0]; hi.vec = xp[1];
    }
  }
  if constexpr (Tiny) {
    int e = (tid < t * 8) ? d.ids[tid] : -1;
    unsigned peers = __match_any_sync(0xffffffffu, e), prior = __ballot_sync(0xffffffffu, tid < tok * 8);
    if (unsigned(e) < unsigned(kExperts) && lane == __ffs(peers) - 1)
      atomicAdd(hist + e, __popc(peers) + (__popc(peers & prior) << 16));
  } else {
    #pragma unroll 1
    for (int idx = tid; idx < t * 2; idx += 256) {
      int4 v = reinterpret_cast<const int4*>(d.ids)[idx];
      if ((v.x & v.y & v.z & v.w) == -1) continue;
      int inc = (idx < tok * 2) ? 0x10001 : 1;
      if (unsigned(v.x) < unsigned(kExperts)) atomicAdd(hist + v.x, inc);
      if (unsigned(v.y) < unsigned(kExperts)) atomicAdd(hist + v.y, inc);
      if (unsigned(v.z) < unsigned(kExperts)) atomicAdd(hist + v.z, inc);
      if (unsigned(v.w) < unsigned(kExperts)) atomicAdd(hist + v.w, inc);
    }
  }
  __syncthreads();
  if (tid < 32) {
    int carry = 0, row = 0;
    #pragma unroll
    for (int g = 0; g < kExperts; g += 32) {
      int e = g + lane, h = hist[e], n = h & 65535;
      int pair = ((n + 7) & ~7) | (((n + B - 1) / B) << 16), sum = pair;
      #pragma unroll
      for (int k = 1; k < 32; k <<= 1) { int pr = __shfl_up_sync(0xffffffffu, sum, k); if (lane >= k) sum += pr; }
      sum += carry; carry = __shfl_sync(0xffffffffu, sum, 31);
      int first = (sum - pair) & 65535;
      if (!tok) { start[e] = d.meta->starts[e] = first; d.meta->counts[e] = n; base[e] = (sum - pair) >> 16; }
      int dst = __shfl_sync(0xffffffffu, first + (h >> 16), own & 31);
      if ((own & ~31) == g) row = dst;
    }
    if (!tok && !lane) d.meta->ntiles = carry >> 16;
    unsigned prev = (1u << lane) - 1u, peers = __match_any_sync(0xffffffffu, own), live = __ballot_sync(0xffffffffu, local);
    int r = row + __popc(peers & prev);
    if (tid < 8) d.ordinal[slot] = local ? r : -1;
    if (local) { rows[__popc(live & prev)] = r; d.sorted_w[r] = d.weights[slot]; }
  }
  __syncthreads();
  if (!tok) {
    int e = tid, n = hist[e] & 65535;
    #pragma unroll 1
    for (int j = 0; j * B < n; ++j) {
      int lv = min(B, n - j * B);
      d.tiles[base[e] + j] = {e, start[e] + j * B, lv, (lv + 7) & ~7};
    }
  }
  if (hits && tid < 192) {
    uint4 qv; float sc;
    if constexpr (InFp8) {
      qv = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(d.x) + size_t(tok) * kHidden)[tid];
      sc = !(tid & 7) ? d.x_sx[size_t(tok) * kKbW13 + (tid >> 3)] : 0.f;
    } else {
      if constexpr (Tiny) {
        auto* xp = reinterpret_cast<const uint4*>(static_cast<const BF*>(d.x) + size_t(tok) * kHidden) + tid * 2;
        lo.vec = xp[0]; hi.vec = xp[1];
      }
      float v[16], am = 1e-10f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(__ushort_as_bfloat16(lo.h[i]));
        v[i + 8] = __bfloat162float(__ushort_as_bfloat16(hi.h[i]));
        am = fmaxf(am, fmaxf(fabsf(v[i]), fabsf(v[i + 8])));
      }
      #pragma unroll
      for (int ds = 4; ds; ds >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, ds, 8));
      float inv = __fdividef(448.f, am); Fp16 q;
      #pragma unroll
      for (int i = 0; i < 8; ++i) q.pair[i] = __nv_fp8x2_e4m3(make_float2(v[2 * i] * inv, v[2 * i + 1] * inv)).__x;
      qv = q.vec; sc = am * (1.f / 448.f);
    }
    #pragma unroll 1
    for (int k = 0; k < hits; ++k) {
      int r = rows[k];
      reinterpret_cast<uint4*>(d.qx + size_t(r) * kHidden)[tid] = qv;
      if (!(tid & 7)) d.sx[size_t(r) * kKbW13 + (tid >> 3)] = sc;
    }
  }
}
template <int F> struct SharedUp {
  static constexpr int kW = tile_weight_bytes<F>(), kSt = up_stages<F>(), kS = kW + kMaxRows * 128;
  alignas(1024) uint8_t stage[kSt][kS];
  uint64_t full[kSt], empty[kSt];
  alignas(128) BF ep[2][kMaxRows][64];
};
template <int Rows, int IL, int F>
__device__ __forceinline__ void consume_w13(SharedUp<F>* sm, const Data& d, Tile tile, int s64, int ep) {
  constexpr int kS = IL / 64, kSt = SharedUp<F>::kSt;
  int tid = threadIdx.x, pan = tid >> 7, wt = tid & 127, lane = wt & 31;
  int feat = (wt >> 5) * 16 + (lane >> 2), rg = 2 * (lane & 3);
  const float* ax = d.sx + size_t(tile.start + rg) * kKbW13;
  const float* ws = (F == kFmtFp8) ? (d.s1 + (((size_t(tile.expert) * kS + s64) * 2 + pan) * kKbW13))
                                   : (d.s1 + ((((size_t(tile.expert) * kS + s64) * 2 + pan) * 64 + feat) * kKbW13));
  float acc[Rows / 2] = {};
  #pragma unroll 1
  for (int kb = 0; kb < kKbW13; ++kb) {
    int seq = ep * kKbW13 + kb, st = seq % kSt;
    mbar_wait(sm->full + st, (seq / kSt) & 1);
    float part[Rows / 2] = {}; WarpA b[2];
    drain_w13<Rows, F>(part, sm->stage[st], pan, saddr(sm->stage[st]), b);
    float sa[Rows / 4];
    #pragma unroll
    for (int i = 0; i < Rows / 4; ++i) sa[i] = ax[((i >> 1) * 8 + (i & 1)) * kKbW13 + kb];
    float w0 = ws[kb], w8 = (F == kFmtFp8) ? w0 : ws[8 * kKbW13 + kb];
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if constexpr (F != kFmtFp8) { b[0].retire(); b[1].retire(); }
    if (!lane) mbar_arrive(sm->empty + st);
    #pragma unroll
    for (int i = 0; i < Rows / 8; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[4 * i + j] = fmaf(part[4 * i + j], sa[i * 2 + (j & 1)] * ((j & 2) ? w8 : w0), acc[4 * i + j]);
  }
  stmatrix_ep_swz<Rows, 64>(sm->ep[pan], acc, 0, wt);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  int hl = tid & 15; unsigned hm = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  for (int hw = tid >> 4; hw < tile.live; hw += 16) {
    int col = hl * 4;
#if APEX_WARP_SMEM_SWIZZLE
    int swz = col ^ ((hw & 7) * 8);
#else
    int swz = col;
#endif
    uint2 g2 = *reinterpret_cast<const uint2*>(&sm->ep[0][hw][swz]);
    uint2 u2 = *reinterpret_cast<const uint2*>(&sm->ep[1][hw][swz]);
    float a[4], mx = 1e-10f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float g = __bfloat162float(reinterpret_cast<const BF*>(&g2)[j]);
      float u = __bfloat162float(reinterpret_cast<const BF*>(&u2)[j]);
      a[j] = __bfloat162float(__float2bfloat16_rn((g / (1.f + expf(-g))) * u));
      mx = fmaxf(mx, fabsf(a[j]));
    }
    #pragma unroll
    for (int ds = 8; ds; ds >>= 1) mx = fmaxf(mx, __shfl_xor_sync(hm, mx, ds, 16));
    float inv = __fdividef(448.f, mx);
    __nv_fp8x2_e4m3 lo(make_float2(a[0] * inv, a[1] * inv)), hi(make_float2(a[2] * inv, a[3] * inv));
    int dst = tile.start + hw;
    *reinterpret_cast<uint32_t*>(d.qm + size_t(dst) * IL + s64 * 64 + col) = uint32_t(lo.__x) | (uint32_t(hi.__x) << 16);
    if (!hl) d.sm[size_t(dst) * kS + s64] = mx * (1.f / 448.f);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
}
template <int F, bool IsW13>
__device__ __forceinline__ void tma_w(uint8_t* dst, const CUtensorMap* wm, int idx, uint64_t* bar, uint64_t wp) {
  if constexpr (F == kFmtFp8) {
    constexpr int s = IsW13 ? 128 : 256;
    tma_2d_hint(dst, wm, 0, idx * s, bar, wp);
    tma_2d_hint(dst + 8192, wm, 0, idx * s + s / 2, bar, wp);
  } else {
    tma_2d_hint(dst, wm, 0, idx * (F == kFmtW3 ? 48 : 64), bar, wp);
  }
}
template <int IL, int F, int B=kMaxRows>
__global__ __maxnreg__(80) void grouped_w13_tp(
    const __grid_constant__ CUtensorMap am, const __grid_constant__ CUtensorMap wm, Data d) {
  constexpr int kS = IL / 64, kSt = SharedUp<F>::kSt, kW = SharedUp<F>::kW;
  extern __shared__ __align__(1024) uint8_t raw[];
  auto* sm = reinterpret_cast<SharedUp<F>*>(raw);
  int tid = threadIdx.x;
  if (!tid) {
    #pragma unroll
    for (int i = 0; i < kSt; ++i) { mbar_init(sm->full + i, 1); mbar_init(sm->empty + i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  int limit = d.meta->ntiles * kS;
  if (int(blockIdx.x) >= limit) return;
  if (tid == 256) {
    uint64_t wp = evict_first_pol(); int seq = 0;
    for (int task = blockIdx.x; task < limit; task += gridDim.x) {
      Tile tile = d.tiles[task / kS]; int s64 = task % kS, wb = (tile.expert * kS + s64) * kKbW13;
      #pragma unroll 1
      for (int kb = 0; kb < kKbW13; ++kb, ++seq) {
        int st = seq % kSt;
        if (seq >= kSt) mbar_wait(sm->empty + st, (seq / kSt - 1) & 1);
        mbar_expect(sm->full + st, kW + B*128);
        tma_2d(sm->stage[st] + kW, &am, kb * 128, tile.start, sm->full + st);
        tma_w<F, true>(sm->stage[st], &wm, wb + kb, sm->full + st, wp);
      }
    }
  } else if (tid < 256) {
    int ep = 0;
    for (int task = blockIdx.x; task < limit; task += gridDim.x, ++ep) {
      Tile tile = d.tiles[task / kS]; int s64 = task % kS;
      if (B==8 || tile.live <= 8)       consume_w13<8,  IL, F>(sm, d, tile, s64, ep);
      else if (tile.live <= 16) consume_w13<16, IL, F>(sm, d, tile, s64, ep);
      else if (tile.live <= 24) consume_w13<24, IL, F>(sm, d, tile, s64, ep);
      else                      consume_w13<32, IL, F>(sm, d, tile, s64, ep);
    }
  }
}
template <int F> struct SharedDown {
  static constexpr int kW = tile_weight_bytes<F>(), kS = kW + kMaxRows * 64;
  alignas(1024) uint8_t stage[kDownStages][kS];
  uint64_t full[kDownStages], empty[kDownStages];
  alignas(128) BF ep[kMaxRows][128];
};
template <int Rows, int F>
__device__ __forceinline__ void store_w2_128(
    SharedDown<F>* sm, const Data& d, Tile tile, int n128, const float (&acc)[Rows / 2], int tid, int half, int wt) {
  int rg = 2 * (wt & 3); float wa[Rows / 2];
  #pragma unroll
  for (int j = 0; j < Rows / 2; ++j) {
    int r = (j >> 2) * 8 + rg + (j & 1);
    wa[j] = acc[j] * ((r < tile.live) ? d.sorted_w[tile.start + r] : 0.f);
  }
  stmatrix_ep_swz<Rows, 128>(sm->ep, wa, half * 64, wt);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  for (int idx = tid; idx < tile.live * 16; idx += 256) {
    int r = idx >> 4, c = (idx & 15) * 8;
#if APEX_WARP_SMEM_SWIZZLE
    int swz = c ^ ((r & 7) * 8);
#else
    int swz = c;
#endif
    *reinterpret_cast<uint4*>(d.partial + size_t(tile.start + r) * kHidden + n128 * 128 + c) =
        *reinterpret_cast<const uint4*>(&sm->ep[r][swz]);
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
}
template <int Rows, int IL, int F>
__device__ __forceinline__ void consume_w2(SharedDown<F>* sm, const Data& d, Tile tile, int n256, int ep) {
  constexpr int kKb2 = IL / 64;
  int tid = threadIdx.x, half = tid >> 7, wt = tid & 127, lane = wt & 31;
  int feat = half * 64 + (wt >> 5) * 16 + (lane >> 2), rg = 2 * (lane & 3);
  const float* ax = d.sm + size_t(tile.start + rg) * kKb2;
  const float* s2 = (F == kFmtFp8) ? (d.s2 + (size_t(tile.expert) * (kHidden / 128) + n256 * 2) * kKb2)
                                   : (d.s2 + (size_t(tile.expert) * kHidden + n256 * 256 + feat) * kKb2);
  float acc[2][Rows / 2] = {};
  #pragma unroll 2
  for (int ks = 0; ks < kKb2; ++ks) {
    int seq = ep * kKb2 + ks, st = seq % kDownStages;
    mbar_wait(sm->full + st, (seq / kDownStages) & 1);
    float part[2][Rows / 2] = {}; WarpA b[2];
    drain_w2<Rows, F>(part, sm->stage[st], half, saddr(sm->stage[st]), b);
    float sa[Rows / 4];
    #pragma unroll
    for (int i = 0; i < Rows / 4; ++i) sa[i] = ax[((i >> 1) * 8 + (i & 1)) * kKb2 + ks];
    float w0t = s2[ks], w0b = (F == kFmtFp8) ? w0t : s2[8 * kKb2 + ks];
    float w1t = (F == kFmtFp8) ? s2[kKb2 + ks] : s2[128 * kKb2 + ks];
    float w1b = (F == kFmtFp8) ? w1t : s2[136 * kKb2 + ks];
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if constexpr (F != kFmtFp8) { b[0].retire(); b[1].retire(); }
    if (!lane) mbar_arrive(sm->empty + st);
    #pragma unroll
    for (int i = 0; i < Rows / 8; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        float a = sa[i * 2 + (j & 1)];
        acc[0][4 * i + j] = fmaf(part[0][4 * i + j], a * ((j & 2) ? w0b : w0t), acc[0][4 * i + j]);
        acc[1][4 * i + j] = fmaf(part[1][4 * i + j], a * ((j & 2) ? w1b : w1t), acc[1][4 * i + j]);
      }
  }
  store_w2_128<Rows, F>(sm, d, tile, n256 * 2, acc[0], tid, half, wt);
  store_w2_128<Rows, F>(sm, d, tile, n256 * 2 + 1, acc[1], tid, half, wt);
}
template <int IL, int F, int B=kMaxRows>
__global__ __maxnreg__(168) void grouped_w2_tp(
    const __grid_constant__ CUtensorMap am, const __grid_constant__ CUtensorMap wm, Data d) {
  constexpr int kKb2 = IL / 64, kW = SharedDown<F>::kW;
  extern __shared__ __align__(1024) uint8_t raw[];
  auto* sm = reinterpret_cast<SharedDown<F>*>(raw);
  int tid = threadIdx.x, limit = d.meta->ntiles * kN256W2;
  if (int(blockIdx.x) >= limit) return;
  if (!tid) {
    #pragma unroll
    for (int k = 0; k < kDownStages; ++k) { mbar_init(sm->full + k, 1); mbar_init(sm->empty + k, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 256) {
    uint64_t wp = evict_first_pol(); int task = blockIdx.x, seq = 0;
    {
      Tile t0 = d.tiles[task / kN256W2]; int wb0 = (t0.expert * kN256W2 + task % kN256W2) * kKb2;
      #pragma unroll
      for (int k = 0; k < kDownStages; ++k) {
        mbar_expect(sm->full + k, kW + B*64);
        tma_w<F, false>(sm->stage[k], &wm, wb0 + k, sm->full + k, wp);
      }
      #pragma unroll
      for (int k = 0; k < kDownStages; ++k) tma_2d(sm->stage[k] + kW, &am, k * 64, t0.start, sm->full + k);
      seq = kDownStages;
      for (int k = kDownStages; k < kKb2; ++k, ++seq) {
        int st = seq % kDownStages;
        mbar_wait(sm->empty + st, (seq / kDownStages - 1) & 1);
        mbar_expect(sm->full + st, kW + B*64);
        tma_2d(sm->stage[st] + kW, &am, k * 64, t0.start, sm->full + st);
        tma_w<F, false>(sm->stage[st], &wm, wb0 + k, sm->full + st, wp);
      }
      task += gridDim.x;
    }
    for (; task < limit; task += gridDim.x) {
      Tile tile = d.tiles[task / kN256W2]; int wb = (tile.expert * kN256W2 + task % kN256W2) * kKb2;
      #pragma unroll 1
      for (int k = 0; k < kKb2; ++k, ++seq) {
        int st = seq % kDownStages;
        if (seq >= kDownStages) mbar_wait(sm->empty + st, (seq / kDownStages - 1) & 1);
        mbar_expect(sm->full + st, kW + B*64);
        tma_2d(sm->stage[st] + kW, &am, k * 64, tile.start, sm->full + st);
        tma_w<F, false>(sm->stage[st], &wm, wb + k, sm->full + st, wp);
      }
    }
  } else if (tid < 256) {
    int ep = 0;
    for (int task = blockIdx.x; task < limit; task += gridDim.x, ++ep) {
      Tile tile = d.tiles[task / kN256W2]; int n256 = task % kN256W2;
      if (B==8 || tile.live <= 8)       consume_w2<8,  IL, F>(sm, d, tile, n256, ep);
      else if (tile.live <= 16) consume_w2<16, IL, F>(sm, d, tile, n256, ep);
      else if (tile.live <= 24) consume_w2<24, IL, F>(sm, d, tile, n256, ep);
      else                      consume_w2<32, IL, F>(sm, d, tile, n256, ep);
    }
  }
}
__global__ __launch_bounds__(128, 4) void combine_tp_k(
    const BF* __restrict__ partial, const int32_t* __restrict__ ord, BF* __restrict__ y, int T) {
  int tok = blockIdx.x, col = blockIdx.y * 128 + threadIdx.x;
  if (tok >= T) return;
  float sum[8] = {};
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    int r = ord[size_t(tok) * 8 + k];
    if (r < 0) continue;
    Bf8 v; v.vec = reinterpret_cast<const uint4*>(partial + size_t(r) * kHidden)[col];
    #pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] = __fadd_rn(sum[j], __bfloat162float(__ushort_as_bfloat16(v.h[j])));
  }
  Bf8 o;
  #pragma unroll
  for (int j = 0; j < 8; ++j) o.h[j] = __bfloat16_as_ushort(__float2bfloat16_rn(sum[j]));
  reinterpret_cast<uint4*>(y + size_t(tok) * kHidden)[col] = o.vec;
}
__device__ __forceinline__ void upk8_bf(const uint4& v, float o[8]) {
  auto* b = reinterpret_cast<const __nv_bfloat162*>(&v);
  #pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(b[i]); o[2 * i] = f.x; o[2 * i + 1] = f.y; }
}
template <int TC>
__global__ __launch_bounds__(64, 4) void router_gemm_h200(
    const uint4* __restrict__ h, const uint4* __restrict__ w, float* __restrict__ logits, int T) {
  int lane = threadIdx.x & 31, exp = blockIdx.x * 2 + (threadIdx.x >> 5), t0 = blockIdx.y * TC, tm = min(TC, T - t0);
  if (exp >= kExperts || tm <= 0) return;
  float acc[TC] = {};
  const uint4* wr = w + size_t(exp) * (kHidden / 8);
  #pragma unroll 4
  for (int kt = 0; kt < 12; ++kt) {
    int kv = kt * 32 + lane; float wf[8]; upk8_bf(wr[kv], wf);
    #pragma unroll
    for (int lt = 0; lt < TC; ++lt) if (lt < tm) {
      float hf[8], d = acc[lt]; upk8_bf(__ldg(h + size_t(t0 + lt) * (kHidden / 8) + kv), hf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) d = fmaf(hf[j], wf[j], d);
      acc[lt] = d;
    }
  }
  #pragma unroll
  for (int lt = 0; lt < TC; ++lt) if (lt < tm) {
    float v = acc[lt];
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (!lane) logits[size_t(t0 + lt) * kExperts + exp] = v;
  }
}
__device__ __forceinline__ bool rbetter(float av, int ai, float bv, int bi) {
  bool an = isnan(av), bn = isnan(bv);
  return (an != bn) ? an : ((av > bv) || (av == bv && ai < bi));
}
__global__ __launch_bounds__(256, 4) void router_topk_prune_h200(
    const float* __restrict__ logits, int32_t* __restrict__ oids, float* __restrict__ ow,
    int T, int tk, float tp, float wth, int cap, bool protect) {
  if (T>=2 && T<=16 && cap) {
    if (!blockIdx.x) b2::route(logits,oids,ow,T,tk,cap,protect);
    return;
  }
  int tok = blockIdx.x; if (tok >= T) return;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float mv = logits[size_t(tok) * kExperts + tid];
  __shared__ float swv[8], stv[8]; __shared__ int swi[8], sti[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) if (k < tk) {
    float v = mv; int ix = tid;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, d); int oi = __shfl_xor_sync(0xffffffffu, ix, d);
      if (rbetter(ov, oi, v, ix)) { v = ov; ix = oi; }
    }
    if (!lane) { swv[warp] = v; swi[warp] = ix; }
    __syncthreads();
    if (!warp) {
      float bv = lane < 8 ? swv[lane] : -INFINITY; int bi = lane < 8 ? swi[lane] : 0x7fffffff;
      #pragma unroll
      for (int d = 4; d; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, d); int oi = __shfl_xor_sync(0xffffffffu, bi, d);
        if (rbetter(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (!lane) { stv[k] = bv; sti[k] = bi; }
    }
    __syncthreads();
    if (tid == sti[k]) mv = -INFINITY;
  }
  if (!tid) {
    float vm = stv[0], ex[8] = {}, sum = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) if (k < tk) sum += (ex[k] = expf(stv[k] - vm));
    float inv = sum > 0.f ? 1.f / sum : 0.f, pr[8] = {}, cum = 0.f, ksum = 0.f;
    int id[8]; bool utp = (tp > 0.f && tp < 1.f), uth = (wth > 0.f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (k >= tk) { id[k] = -1; pr[k] = 0.f; }
      else {
        float p = ex[k] * inv;
        bool drop = (k > 0) && ((utp && cum >= tp) || (uth && p < wth));
        cum += p;
        if (drop) { id[k] = -1; pr[k] = 0.f; }
        else { id[k] = sti[k]; pr[k] = p; ksum += p; }
      }
    }
    float rn = ksum > 0.f ? 1.f / ksum : 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      oids[size_t(tok) * 8 + k] = id[k];
      ow[size_t(tok) * 8 + k] = id[k] >= 0 ? pr[k] * rn : 0.f;
    }
  }
}
static int enc_act(CUtensorMap* m, void* p, int r, int c, int bc, CUtensorMapSwizzle sw, int rows=kMaxRows) {
  cuuint64_t dim[] = {cuuint64_t(c), cuuint64_t(r)}, st[] = {cuuint64_t(c)};
  cuuint32_t box[] = {cuuint32_t(bc), cuuint32_t(rows)}, el[] = {1, 1};
  return int(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, p, dim, st, box, el,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
static int enc_w(CUtensorMap* m, const void* p, uint64_t nt, int fmt, bool w13) {
  cuuint64_t d0 = (fmt == kFmtFp8 && !w13) ? 64 : 128;
  cuuint64_t mul = (fmt == kFmtFp8) ? (w13 ? 128 : 256) : (fmt == kFmtW3 ? 48 : 64);
  cuuint32_t b1 = (fmt == kFmtFp8) ? (w13 ? 64 : 128) : (fmt == kFmtW3 ? 48 : 64);
  CUtensorMapSwizzle sw = (fmt == kFmtFp8) ? (w13 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B) : CU_TENSOR_MAP_SWIZZLE_NONE;
  cuuint64_t dim[] = {d0, nt * mul}, st[] = {d0}; cuuint32_t box[] = {cuuint32_t(d0), b1}, el[] = {1, 1};
  return int(cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, el,
      CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template <int IL, int F, int B=kMaxRows> static int cfg_ctas(Shape* c) {
  auto up = grouped_w13_tp<IL, F, B>, dn = grouped_w2_tp<IL, F, B>;
  int rc = cudaFuncSetAttribute(up, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(SharedUp<F>)));
  if (!rc) rc = cudaFuncSetAttribute(dn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(SharedDown<F>)));
  int dev = 0, sm = 0, ou = 0, od = 0;
  if (!rc) rc = cudaGetDevice(&dev);
  if (!rc) rc = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
  if (!rc) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ou, up, kThreads, sizeof(SharedUp<F>));
  if (!rc) rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&od, dn, kThreads, sizeof(SharedDown<F>));
  c->up_ctas = std::min(4, ou) * sm; c->down_ctas = std::min(3, od) * sm;
  return (!rc && (!c->up_ctas || !c->down_ctas)) ? cudaErrorInvalidConfiguration : rc;
}
template <int IL, int F, int B=kMaxRows> static int run_fwd(const Context* ctx, const Data& d, int T, cudaStream_t st) {
  const Shape* c = B==8 ? &ctx->t8 : ctx;
  if (ctx->input_is_fp8) {
    if (T <= 32) plan_quant_tp<true,  true, B><<<T, 256, 0, st>>>(d, T);
    else         plan_quant_tp<false, true><<<T, 256, 0, st>>>(d, T);
  } else {
    if (T <= 32) plan_quant_tp<true,  false><<<T, 256, 0, st>>>(d, T);
    else         plan_quant_tp<false, false><<<T, 256, 0, st>>>(d, T);
  }
  int rc = int(cudaGetLastError()); if (rc) return rc;
  grouped_w13_tp<IL, F, B><<<c->up_ctas,kThreads,sizeof(SharedUp<F>),st>>>(c->map_x,ctx->map_w1,d);
  if ((rc = int(cudaGetLastError()))) return rc;
  grouped_w2_tp<IL, F, B><<<c->down_ctas,kThreads,sizeof(SharedDown<F>),st>>>(c->map_mid,ctx->map_w2,d);
  return int(cudaGetLastError());
}
template <int IL> static int disp_cfg(Context* c) {
  if (c->fmt == kFmtFp8)  return cfg_ctas<IL, kFmtFp8>(c);
#ifdef APEX_LEGACY_MOE
  if (c->fmt == kFmtFp4)  return cfg_ctas<IL, kFmtFp4>(c);
  if (c->fmt == kFmtInt4) return cfg_ctas<IL, kFmtInt4>(c);
#if APEX_ENABLE_W3
  if (c->fmt == kFmtW3)   return cfg_ctas<IL, kFmtW3>(c);
#endif
#endif
  return cudaErrorInvalidValue;
}
template <int IL> static int disp_fwd(const Context* c, const Data& d, int T, cudaStream_t st) {
  if constexpr (IL==384)
    if (T==8 && c->t8.up_ctas) return run_fwd<384,kFmtFp8,8>(c,d,T,st);
  if (c->fmt == kFmtFp8)  return run_fwd<IL, kFmtFp8>(c, d, T, st);
#ifdef APEX_LEGACY_MOE
  if (c->fmt == kFmtFp4)  return run_fwd<IL, kFmtFp4>(c, d, T, st);
  if (c->fmt == kFmtInt4) return run_fwd<IL, kFmtInt4>(c, d, T, st);
#if APEX_ENABLE_W3
  if (c->fmt == kFmtW3)   return run_fwd<IL, kFmtW3>(c, d, T, st);
#endif
#endif
  return cudaErrorInvalidValue;
}
static size_t a256(size_t n) { return (n + 255u) & ~size_t(255u); }
static int comp_cap(int mt) { int ae = std::min(8 * mt, kExperts); return ((8 * mt + 7 * ae + 64) + 63) & ~63; }
}
}
namespace apex {
extern "C" {
size_t apex_tp_moe_workspace_bytes(int max_tokens, int il) {
  using namespace apex::moe;
  if (max_tokens < 1 || (il != 192 && il != 384)) return 0;
  int cap = comp_cap(max_tokens), kb2 = il / 64;
  return a256(sizeof(Meta)) + a256(size_t(cap / 8 + kExperts) * sizeof(Tile)) +
         a256(size_t(cap) * kHidden) + a256(size_t(cap) * il) +
         a256(size_t(cap) * kKbW13 * sizeof(float)) + a256(size_t(cap) * kb2 * sizeof(float)) +
         a256(size_t(cap) * sizeof(float));
}
int apex_tp_moe_create(void** out_ctx, int world, int fmt, int max_tokens, int in_fp8,
                       const void* w13, const float* s13, const void* w2, const float* s2,
                       void* ws, size_t ws_bytes, int32_t* ord_out) {
  using namespace apex::moe;
  if (!out_ctx || (world != 4 && world != 8) || max_tokens < 1 || max_tokens > 256 ||
      !w13 || !s13 || !w2 || !s2 || !ws || !ord_out) return cudaErrorInvalidValue;
  int il = (world == 8) ? 192 : 384;
  if (ws_bytes < apex_tp_moe_workspace_bytes(max_tokens, il)) return cudaErrorInvalidValue;
  auto* c = new (std::nothrow) Context{};
  if (!c) return cudaErrorMemoryAllocation;
  c->world = world; c->i_local = il; c->fmt = fmt; c->max_tokens = max_tokens;
  c->cap = comp_cap(max_tokens); c->input_is_fp8 = (in_fp8 != 0);
  uint8_t* ptr = static_cast<uint8_t*>(ws);
  auto tk = [&](size_t nb) { void* r = ptr; ptr += a256(nb); return r; };
  int kb2 = il / 64;
  c->data.s1 = s13; c->data.s2 = s2; c->data.ordinal = ord_out;
  c->data.meta = (Meta*)tk(sizeof(Meta));
  c->data.tiles = (Tile*)tk(size_t(c->cap / 8 + kExperts) * sizeof(Tile));
  c->data.qx = (uint8_t*)tk(size_t(c->cap) * kHidden);
  c->data.qm = (uint8_t*)tk(size_t(c->cap) * il);
  c->data.sx = (float*)tk(size_t(c->cap) * kKbW13 * sizeof(float));
  c->data.sm = (float*)tk(size_t(c->cap) * kb2 * sizeof(float));
  c->data.sorted_w = (float*)tk(size_t(c->cap) * sizeof(float));
  int rc = enc_act(&c->map_x, c->data.qx, c->cap, kHidden, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!rc && il==384 && fmt==kFmtFp8 && in_fp8 && max_tokens>=8) {
    rc=enc_act(&c->t8.map_x,c->data.qx,c->cap,kHidden,128,CU_TENSOR_MAP_SWIZZLE_128B,8);
    if (!rc) rc=enc_act(&c->t8.map_mid,c->data.qm,c->cap,il,64,CU_TENSOR_MAP_SWIZZLE_64B,8);
    if (!rc) rc=cfg_ctas<384,kFmtFp8,8>(&c->t8);
  }
  if (!rc) rc = enc_act(&c->map_mid, c->data.qm, c->cap, il, 64, CU_TENSOR_MAP_SWIZZLE_64B);
  if (!rc) rc = enc_w(&c->map_w1, w13, uint64_t(kExperts) * kb2 * kKbW13, fmt, true);
  if (!rc) rc = enc_w(&c->map_w2, w2, uint64_t(kExperts) * kN256W2 * kb2, fmt, false);
  if (!rc) rc = (il == 192) ? disp_cfg<192>(c) : disp_cfg<384>(c);
  if (rc) { delete c; *out_ctx = nullptr; } else *out_ctx = c;
  return rc;
}
void apex_tp_moe_destroy(void* ctx) { delete static_cast<apex::moe::Context*>(ctx); }
int apex_tp_moe_set_input_scales(void* ctx, const float* sx) {
  if (!ctx) return cudaErrorInvalidValue;
  static_cast<apex::moe::Context*>(ctx)->data.x_sx = sx;
  return cudaSuccess;
}
int apex_tp_moe_forward(void* ctx, int rank, const void* x, const int32_t* ids,
                        const float* weights, void* partial_out, int T, cudaStream_t st) {
  (void)rank;
  auto* c = static_cast<apex::moe::Context*>(ctx);
  if (!c || !x || !ids || !weights || !partial_out || T < 1 || T > c->max_tokens ||
      (c->input_is_fp8 && !c->data.x_sx)) return cudaErrorInvalidValue;
  apex::moe::Data d = c->data;
  d.x = x; d.ids = ids; d.weights = weights; d.partial = static_cast<__nv_bfloat16*>(partial_out);
  return (c->i_local == 192) ? apex::moe::disp_fwd<192>(c, d, T, st) : apex::moe::disp_fwd<384>(c, d, T, st);
}
int apex_tp_moe_combine(void* ctx, const void* partial, void* y_bf16, int T, cudaStream_t st) {
  auto* c = static_cast<apex::moe::Context*>(ctx);
  if (!c || !partial || !y_bf16 || T < 1 || T > c->max_tokens) return cudaErrorInvalidValue;
  apex::moe::combine_tp_k<<<dim3(T, 3), 128, 0, st>>>(
      static_cast<const __nv_bfloat16*>(partial), c->data.ordinal, static_cast<__nv_bfloat16*>(y_bf16), T);
  return cudaGetLastError();
}
int apex_moe_router_fp32(const void* x, const void* w, float* logits, int32_t* ids, float* weights,
                         int T, int tk, float tp, float wth, cudaStream_t st) {
  if (!x || !w || !logits || !ids || !weights || T < 1 || T > 24 || tk < 4 || tk > 8)
    return cudaErrorInvalidValue;
  if (T <= 4) apex::moe::router_gemm_h200<4><<<dim3(128, 1), 64, 0, st>>>((const uint4*)x, (const uint4*)w, logits, T);
  else apex::moe::router_gemm_h200<8><<<dim3(128, (T + 7) / 8), 64, 0, st>>>((const uint4*)x, (const uint4*)w, logits, T);
  cudaError_t rc = cudaGetLastError();
  if (rc != cudaSuccess) return rc;
  apex::moe::router_topk_prune_h200<<<T, 256, 0, st>>>(logits, ids, weights, T, tk, tp, wth, 0, false);
  return cudaGetLastError();
}
}
}
namespace apex::rt {
__global__ void unpack_bd_mid(const uint8_t* q,const float* scales,const int* ord,U* dst,int il){
    int p=blockIdx.x,r=ord[p],i=threadIdx.x;
    if(i>=il || r<0) return;
    float a=float(((const __nv_fp8_e4m3*)q)[r*il+i])*scales[(r*il+i)/64];
    ((__nv_bfloat16*)dst)[p*il+i]=__float2bfloat16_rn(a);
}
int bd_mid(void* ctx,U* dst,int n,cudaStream_t st){
    auto c=static_cast<moe::Context*>(ctx);
    auto& d=c->data;
    unpack_bd_mid<<<n,c->i_local,0,st>>>(d.qm,d.sm,d.ordinal,dst,c->i_local);
    return cudaGetLastError();
}
int capped_topk(const float* z,int* ids,float* w,int rows,int k,int cap,bool protect,cudaStream_t st) {
    moe::router_topk_prune_h200<<<1,256,0,st>>>(z,ids,w,rows,k,0,0,cap,protect);
    return cudaGetLastError();
}
}
