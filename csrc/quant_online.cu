#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#ifndef APEX_ENABLE_W3
#define APEX_ENABLE_W3 1
#endif
namespace apex::quant {
using BF = __nv_bfloat16;
constexpr unsigned kMask = 0xffffffffu;
constexpr int kH = 3072, kSortN = 512;
enum Fmt : int { kFp8 = 0, kFp4 = 1, kInt4 = 2, kW3 = 3 };
template <int W = 32>
__device__ __forceinline__ float wmax(float v, unsigned m = kMask) {
  #pragma unroll
  for (int d = W >> 1; d; d >>= 1) v = fmaxf(v, __shfl_xor_sync(m, v, d, W));
  return v;
}
template <int W = 32>
__device__ __forceinline__ float wsum(float v, unsigned m = kMask) {
  #pragma unroll
  for (int d = W >> 1; d; d >>= 1) v += __shfl_xor_sync(m, v, d, W);
  return v;
}
__device__ __forceinline__ float rdiv(float a, float b) {
  float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
}
__device__ __forceinline__ float blk_fp8_inv(
    float mx, float* sm, float* out_s, float scale_mul, int tid) {
  mx = wmax<32>(mx);
  if (!(tid & 31)) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 32) {
    mx = wmax<32>(tid < 8 ? sm[tid] : 0.f);
    if (!tid) {
      float s = rdiv(fmaxf(mx, 1e-4f), 448.f);
      *out_s = (scale_mul == 1.f) ? s : (s * scale_mul);
      sm[0] = rdiv(1.f, s);
    }
  }
  __syncthreads();
  return sm[0];
}
__device__ __forceinline__ uint2 qbf8_fp8(uint4 pkt, float inv) {
  uint2 b{};
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x = float(reinterpret_cast<const BF*>(&pkt)[i]);
    reinterpret_cast<uint8_t*>(&b)[i] = __nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f, x * inv))).__x;
  }
  return b;
}
__device__ __forceinline__ float amax_bf8(uint4 pkt, float mx) {
  #pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(float(reinterpret_cast<const BF*>(&pkt)[i])));
  return mx;
}
__global__ void bf16_fp8_128_k(const BF* __restrict__ src, uint8_t* __restrict__ dst,
                               float* __restrict__ sc, int rows, int cols, int pitch, float smul) {
  __shared__ float sm[8];
  int t = threadIdx.x, c = blockIdx.x * 128 + (t & 15) * 8, r0 = blockIdx.y * 128 + (t >> 4);
  uint4 d[8];
  float mx = 0.f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int r = r0 + j * 16;
    uint4 pkt{};
    if (r < rows && c < cols) {
      const BF* p = src + int64_t(r) * pitch + c;
      if (c + 8 <= cols && !(uintptr_t(p) & 15u)) pkt = *reinterpret_cast<const uint4*>(p);
      else for (int i = 0; i < 8; ++i) if (c + i < cols) reinterpret_cast<BF*>(&pkt)[i] = p[i];
    }
    d[j] = pkt;
    mx = amax_bf8(pkt, mx);
  }
  float inv = blk_fp8_inv(mx, sm, sc + blockIdx.y * gridDim.x + blockIdx.x, smul, t);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int r = r0 + j * 16;
    if (r < rows && c < cols) {
      uint2 b = qbf8_fp8(d[j], inv);
      uint8_t* out = dst + int64_t(r) * cols + c;
      if (c + 8 <= cols && !(uintptr_t(out) & 7u)) *reinterpret_cast<uint2*>(out) = b;
      else for (int i = 0; i < 8; ++i) if (c + i < cols) out[i] = reinterpret_cast<uint8_t*>(&b)[i];
    }
  }
}
template <int F> __device__ __forceinline__ float qmag(float a) {
  if constexpr (F == kFp4) {
    if (a < 0.75f) return a >= 0.25f ? 0.5f : 0.f;
    a = __uint_as_float((__float_as_uint(fmaxf(a, 1.f)) + 0x200000u) & 0xffc00000u);
    return fminf(a, 6.f);
  } else if constexpr (F == kInt4) {
    return fminf(rintf(a), 7.f);
  } else {
    return (a < 0.6875f) ? 0.375f : (a < 1.5f) ? 1.f : (a < 2.75f) ? 2.f : 3.5f;
  }
}
template <int F> __device__ __forceinline__ unsigned qcode(float x) {
  float a = fabsf(x);
  if constexpr (F == kFp4) {
    unsigned m = unsigned(a >= 0.25f) + unsigned(a >= 0.75f) + unsigned(a >= 1.25f) +
                 unsigned(a >= 1.75f) + unsigned(a >= 2.5f) + unsigned(a >= 3.5f) + unsigned(a >= 5.f);
    return m | ((__float_as_uint(x) >> 28) & 8u);
  } else if constexpr (F == kInt4) {
    return unsigned(min(7, __float2int_rn(a))) | ((__float_as_uint(x) >> 28) & 8u);
  } else {
    unsigned m = unsigned(a >= 0.6875f) + unsigned(a >= 1.5f) + unsigned(a >= 2.75f);
    return m | ((__float_as_uint(x) >> 29) & 4u);
  }
}
template <int F> __device__ __forceinline__ constexpr float qtop() {
  return (F == kFp4) ? 6.f : (F == kInt4) ? 7.f : 3.5f;
}
template <int F, int W>
__device__ __forceinline__ float lloyd(const float (&a)[4], float s, unsigned m) {
  float inv = 1.f / s, wq = 0.f, qq = 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) { float q = qmag<F>(a[i] * inv); wq += a[i] * q; qq += q * q; }
  wq = wsum<W>(wq, m); qq = wsum<W>(qq, m);
  return (qq > 0.f && wq > 0.f) ? fmaxf(wq / qq, 1e-30f) : s;
}
template <int F, int W, bool Mse>
__device__ __forceinline__ float find_scale(const float (&v)[4], unsigned m) {
  float a[4], mx = 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) { a[i] = fabsf(v[i]); mx = fmaxf(mx, a[i]); }
  mx = wmax<W>(mx, m);
  if (mx == 0.f) return 1e-30f;
  constexpr float top = qtop<F>();
  float best = fmaxf(mx / top, 1e-30f);
  if constexpr (!Mse) return best;
  constexpr float seeds[4] = {1.f, 0.88f, 0.76f, 0.64f};
  float loss = 3.402823466e38f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float s1 = lloyd<F, W>(a, fmaxf((mx * seeds[j]) / top, 1e-30f), m);
    float inv = 1.f / s1, err = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float d = a[i] - qmag<F>(a[i] * inv) * s1; err += d * d; }
    err = wsum<W>(err, m);
    if (err < loss) { loss = err; best = s1; }
  }
  best = lloyd<F, W>(a, best, m);
  best = lloyd<F, W>(a, best, m);
  return fmaxf(best, 1e-30f);
}
template <int F>
__device__ __forceinline__ void emit_packed(
    uint8_t* out, int64_t tidx, int quad, int off, const float (&v)[4], float inv, int sub, unsigned m) {
  if constexpr (F == kW3) {
#if APEX_ENABLE_W3
    uint32_t b = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) b |= (qcode<kW3>(v[i] * inv) & 7u) << (3 * i);
    uint32_t w24 = b | (__shfl_xor_sync(m, b, 4) << 12);
    if (!(sub & 4)) {
      uint8_t* p = out + tidx * 6144 + int64_t(quad) * 12 + off * 3;
      p[0] = uint8_t(w24); p[1] = uint8_t(w24 >> 8); p[2] = uint8_t(w24 >> 16);
    }
#endif
  } else {
    uint32_t word = 0u;
    if constexpr (F == kFp4) {
      uint32_t px = 0u, py = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned c = qcode<kFp4>(v[i] * inv);
        px |= (((c & 8u) << 4) | ((c & 7u) << 2)) << (8 * i);
        py |= (((c & 4u) << 4) | ((c & 8u) << 2) | (c & 3u)) << (8 * i);
      }
      word = px | __shfl_xor_sync(m, py, 4);
    } else {
      uint32_t mag = 0u, bnk = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned c = qcode<kInt4>(v[i] * inv);
        mag |= (c & 7u) << (4 * i);
        bnk |= (c & 8u) << (8 * i);
      }
      word = mag | (__shfl_xor_sync(m, mag, 4) << 16) | bnk | (__shfl_xor_sync(m, bnk, 4) << 4);
    }
    if (!(sub & 4)) (reinterpret_cast<uint32_t*>(out) + tidx * 2048)[4 * quad + off] = word;
  }
}
template <int F, bool Mse>
__global__ void pack_w13_k(const BF* __restrict__ g, const BF* __restrict__ u,
                           uint8_t* __restrict__ out, float* __restrict__ s13,
                           const uint16_t* __restrict__ perm, int E, int il) {
  constexpr int kKb = kH / 128;
  int S = il / 64, grp = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (grp >= E * 2 * il * kKb) return;
  int lane = threadIdx.x & 31, kb = grp % kKb, t1 = grp / kKb;
  int r64 = t1 & 63, t2 = t1 >> 6, pan = t2 & 1, t3 = t2 >> 1, s64 = t3 % S, e = t3 / S;
  int och = s64 * 64 + r64, sch = perm ? int(perm[int64_t(e) * il + och]) : och;
  const BF* row = u ? ((pan ? u : g) + (int64_t(e) * il + sch) * kH)
                    : (g + (int64_t(e) * (2 * il) + pan * il + sch) * kH);
  uint2 raw = reinterpret_cast<const uint2*>(row)[kb * 32 + lane];
  float v[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = float(reinterpret_cast<const BF*>(&raw)[i]);
  float s = find_scale<F, 32, Mse>(v, kMask);
  if (!lane) s13[((((int64_t(e) * S + s64) * 2 + pan) * 64 + r64) * kKb) + kb] = (F == kFp4) ? s * 64.f : s;
  int64_t tidx = (int64_t(e) * S + s64) * kKb + kb;
  int wgl = (r64 >> 4) * 32 + (r64 & 7) * 4 + (lane & 3), k32 = lane >> 3;
  emit_packed<F>(out, tidx, pan * 256 + (k32 >> 1) * 128 + wgl, (k32 & 1) * 2 + ((r64 & 15) >> 3),
                 v, 1.f / s, lane, kMask);
}
template <int F, bool Mse>
__global__ void pack_w2_k(const BF* __restrict__ w2, uint8_t* __restrict__ out,
                          float* __restrict__ s2, const uint16_t* __restrict__ perm,
                          int E, int il, float fos) {
  int kb2 = il / 64, grp = blockIdx.x * 16 + (threadIdx.x >> 4);
  if (grp >= E * kH * kb2) return;
  int h = threadIdx.x & 15, ks = grp % kb2, ra = grp / kb2, row = ra % kH, e = ra / kH;
  unsigned hm = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  const BF* rp = w2 + (int64_t(e) * kH + row) * il;
  float v[4];
  if (!perm) {
    uint2 raw = reinterpret_cast<const uint2*>(rp + ks * 64)[h];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = float(reinterpret_cast<const BF*>(&raw)[i]);
  } else {
    const uint16_t* pe = perm + int64_t(e) * il + ks * 64 + h * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = float(rp[pe[i]]);
  }
  float s = find_scale<F, 16, Mse>(v, hm);
  if (!h) s2[(int64_t(e) * kH + row) * kb2 + ks] = s * fos * ((F == kFp4) ? 64.f : 1.f);
  int n256 = row >> 8, r256 = row & 255, r64 = r256 & 63;
  int64_t tidx = (int64_t(e) * (kH / 256) + n256) * kb2 + ks;
  int wgl = (r64 >> 4) * 32 + (r64 & 7) * 4 + (h & 3);
  emit_packed<F>(out, tidx, (r256 >> 6) * 128 + wgl, (h >> 3) * 2 + ((r64 & 15) >> 3),
                 v, 1.f / s, h, hm);
}
__global__ void pack_w13_fp8_k(const BF* __restrict__ g, const BF* __restrict__ u,
                               uint8_t* __restrict__ out, float* __restrict__ s13, int E, int il) {
  __shared__ float sm[8];
  constexpr int kKb = kH / 128;
  int S = il / 64, blk = blockIdx.x, pan = blk & 1, t1 = blk >> 1;
  int kb = t1 % kKb, t2 = t1 / kKb, s64 = t2 % S, e = t2 / S;
  if (e >= E) return;
  int tid = threadIdx.x, c = (tid & 15) * 8, r0 = tid >> 4;
  uint4 vals[4];
  float mx = 0.f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int ch = s64 * 64 + r0 + j * 16;
    const BF* p = u ? ((pan ? u : g) + (int64_t(e) * il + ch) * kH + kb * 128 + c)
                    : (g + (int64_t(e) * (2 * il) + pan * il + ch) * kH + kb * 128 + c);
    vals[j] = *reinterpret_cast<const uint4*>(p);
    mx = amax_bf8(vals[j], mx);
  }
  float inv = blk_fp8_inv(mx, sm, s13 + (((int64_t(e) * S + s64) * 2 + pan) * kKb) + kb, 1.f, tid);
  int64_t base = (((int64_t(e) * S + s64) * kKb + kb) * 2 + pan) * 8192;
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    *reinterpret_cast<uint2*>(out + base + (r0 + j * 16) * 128 + c) = qbf8_fp8(vals[j], inv);
}
__global__ void pack_w2_fp8_k(const BF* __restrict__ w2, uint8_t* __restrict__ out,
                              float* __restrict__ s2, int E, int il, float fos) {
  __shared__ float sm[8];
  int kb2 = il / 64, blk = blockIdx.x, ks = blk % kb2, t1 = blk / kb2;
  int n128 = t1 % (kH / 128), e = t1 / (kH / 128);
  if (e >= E) return;
  int tid = threadIdx.x, c = (tid & 7) * 8, r0 = tid >> 3;
  uint4 vals[4];
  float mx = 0.f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    int row = n128 * 128 + r0 + j * 32;
    vals[j] = *reinterpret_cast<const uint4*>(w2 + (int64_t(e) * kH + row) * il + ks * 64 + c);
    mx = amax_bf8(vals[j], mx);
  }
  float inv = blk_fp8_inv(mx, sm, s2 + (int64_t(e) * (kH / 128) + n128) * kb2 + ks, fos, tid);
  int64_t base = (((int64_t(e) * (kH / 256) + (n128 >> 1)) * kb2 + ks) * 2 + (n128 & 1)) * 8192;
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    *reinterpret_cast<uint2*>(out + base + (r0 + j * 32) * 64 + c) = qbf8_fp8(vals[j], inv);
}
template <int F, bool Mse>
__global__ void quant_dense_w4_k(const BF* __restrict__ src, uint8_t* __restrict__ dst,
                                 float* __restrict__ sc, int rows, int cols, float smul) {
  int gc = cols / 64, grp = blockIdx.x * 16 + (threadIdx.x >> 4);
  if (grp >= rows * gc) return;
  int h = threadIdx.x & 15, row = grp / gc, g = grp % gc;
  unsigned hm = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  uint2 raw = reinterpret_cast<const uint2*>(src + int64_t(row) * cols + g * 64)[h];
  float v[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = float(reinterpret_cast<const BF*>(&raw)[i]);
  float s = find_scale<F, 16, Mse>(v, hm), inv = 1.f / s;
  if (!h) sc[grp] = s * smul;
  uint16_t p = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) p |= uint16_t(qcode<F>(v[i] * inv) & 0xfu) << (4 * i);
  reinterpret_cast<uint16_t*>(dst + int64_t(row) * (cols / 2) + g * 32)[h] = p;
}
__global__ void compute_perm_k(const BF* __restrict__ w2, uint16_t* __restrict__ out, int il, int rms) {
  __shared__ float sc[kSortN];
  __shared__ uint16_t ix[kSortN];
  int e = blockIdx.x, tid = threadIdx.x;
  const BF* we = w2 + int64_t(e) * kH * il;
  for (int c = tid; c < il; c += blockDim.x) {
    float a = 0.f;
    for (int r = 0; r < kH; ++r) {
      float x = float(we[int64_t(r) * il + c]);
      a = rms ? fmaf(x, x, a) : fmaxf(a, fabsf(x));
    }
    sc[c] = a; ix[c] = uint16_t(c);
  }
  for (int i = il + tid; i < kSortN; i += blockDim.x) { sc[i] = -1.f; ix[i] = uint16_t(i); }
  __syncthreads();
  for (int k = 2; k <= kSortN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int p = tid; p < kSortN / 2; p += blockDim.x) {
        int lo = (p & ~(j - 1)) * 2 + (p & (j - 1)), hi = lo + j;
        bool ab = (sc[lo] > sc[hi]) || (sc[lo] == sc[hi] && ix[lo] < ix[hi]);
        if (((lo & k) == 0) ? !ab : ab) {
          float ts = sc[lo]; sc[lo] = sc[hi]; sc[hi] = ts;
          uint16_t ti = ix[lo]; ix[lo] = ix[hi]; ix[hi] = ti;
        }
      }
      __syncthreads();
    }
  }
  uint16_t* dst = out + int64_t(e) * il;
  for (int i = tid; i < il; i += blockDim.x) dst[i] = ix[i];
}
#define LAUNCH_MSE(K, F, M, B, S, ...) \
  do { if (M) K<F, true><<<B, 256, 0, S>>>(__VA_ARGS__); \
       else   K<F, false><<<B, 256, 0, S>>>(__VA_ARGS__); \
       return cudaGetLastError(); } while (0)
}
extern "C" {
int apex_quant_bf16_fp8_128x128(const void* src, void* dst, float* sc,
                                int rows, int cols, int pitch, float smul, cudaStream_t st) {
  if (!src || !dst || !sc || rows <= 0 || cols <= 0 || pitch < cols) return cudaErrorInvalidValue;
  apex::quant::bf16_fp8_128_k<<<dim3((cols + 127) / 128, (rows + 127) / 128), 256, 0, st>>>(
      (const __nv_bfloat16*)src, (uint8_t*)dst, sc, rows, cols, pitch, smul);
  return cudaGetLastError();
}
int apex_pack_moe_w13_bf16(const void* g, const void* u, void* out, float* s13,
                           const uint16_t* perm, int E, int il, int fmt, int mse, cudaStream_t st) {
  using namespace apex::quant;
  if (!g || !out || !s13 || E <= 0 || (il != 192 && il != 384)) return cudaErrorInvalidValue;
  auto *gb = (const BF*)g, *ub = (const BF*)u; auto* ob = (uint8_t*)out;
  if (fmt == kFp8) {
    pack_w13_fp8_k<<<E * (il / 64) * (kH / 128) * 2, 256, 0, st>>>(gb, ub, ob, s13, E, il);
    return cudaGetLastError();
  }
  int blk = (E * 2 * il * (kH / 128) + 7) / 8;
  if (fmt == kFp4)  LAUNCH_MSE(pack_w13_k, kFp4,  mse, blk, st, gb, ub, ob, s13, perm, E, il);
  if (fmt == kInt4) LAUNCH_MSE(pack_w13_k, kInt4, mse, blk, st, gb, ub, ob, s13, perm, E, il);
#if APEX_ENABLE_W3
  if (fmt == kW3)   LAUNCH_MSE(pack_w13_k, kW3,   mse, blk, st, gb, ub, ob, s13, perm, E, il);
#endif
  return cudaErrorInvalidValue;
}
int apex_pack_moe_w2_bf16(const void* w2, void* out, float* s2, const uint16_t* perm,
                          int E, int il, int fmt, int mse, float fos, cudaStream_t st) {
  using namespace apex::quant;
  if (!w2 || !out || !s2 || E <= 0 || (il != 192 && il != 384)) return cudaErrorInvalidValue;
  auto* wb = (const BF*)w2; auto* ob = (uint8_t*)out;
  if (fmt == kFp8) {
    pack_w2_fp8_k<<<E * (kH / 128) * (il / 64), 256, 0, st>>>(wb, ob, s2, E, il, fos);
    return cudaGetLastError();
  }
  int blk = (E * kH * (il / 64) + 15) / 16;
  if (fmt == kFp4)  LAUNCH_MSE(pack_w2_k, kFp4,  mse, blk, st, wb, ob, s2, perm, E, il, fos);
  if (fmt == kInt4) LAUNCH_MSE(pack_w2_k, kInt4, mse, blk, st, wb, ob, s2, perm, E, il, fos);
#if APEX_ENABLE_W3
  if (fmt == kW3)   LAUNCH_MSE(pack_w2_k, kW3,   mse, blk, st, wb, ob, s2, perm, E, il, fos);
#endif
  return cudaErrorInvalidValue;
}
int apex_quant_dense_w4_g64_bf16(const void* src, void* dst, float* sc,
                                 int rows, int cols, int fmt, int mse, float smul, cudaStream_t st) {
  using namespace apex::quant;
  if (!src || !dst || !sc || rows <= 0 || cols <= 0 || (cols & 63)) return cudaErrorInvalidValue;
  int blk = (rows * (cols / 64) + 15) / 16;
  auto* sb = (const BF*)src; auto* db = (uint8_t*)dst;
  if (fmt == kFp4)  LAUNCH_MSE(quant_dense_w4_k, kFp4,  mse, blk, st, sb, db, sc, rows, cols, smul);
  if (fmt == kInt4) LAUNCH_MSE(quant_dense_w4_k, kInt4, mse, blk, st, sb, db, sc, rows, cols, smul);
  return cudaErrorInvalidValue;
}
int apex_w4_compute_perm_bf16(const void* w2, uint16_t* out, int E, int il, int rms, cudaStream_t st) {
  if (!w2 || !out || E <= 0 || (il != 192 && il != 384)) return cudaErrorInvalidValue;
  apex::quant::compute_perm_k<<<E, 256, 0, st>>>((const __nv_bfloat16*)w2, out, il, rms ? 1 : 0);
  return cudaGetLastError();
}
}
