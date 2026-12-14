#include "apex_rt.h"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
using apex::rt::W4QkvEpi;
namespace w4d2 {
using U = unsigned;
using BF = __nv_bfloat16;
using C4 = const uint4 *;
using CS = cudaStream_t;
using CV = const void *;
using I6 = int64_t;
#define D __device__ __forceinline__
#define UN _Pragma("unroll")
#define F(i, n) UN for (int i = 0; i < (n); ++i)
#define R __restrict__
#define TX int(threadIdx.x)
#define SX(x, d) __shfl_xor_sync(kM, x, d, 16)
constexpr int kH = 3072, kBad = cudaErrorInvalidValue;
constexpr U kM = 0xffffffffu;
union alignas(16) Vec8 {
  uint4 b;
  BF v[8];
};
struct alignas(8) BF4 {
  BF v[4];
};
struct F4 {
  uint4 q;
  U s;
};
struct F8 {
  uint4 a, b;
  U s;
};
struct Dot {
  float a, b, c, d;
};
struct QA {
  C4 x0, wq;
  const U *sq;
  CV wkv;
  const U *skv;
  BF *out;
  W4QkvEpi epi;
  int T;
};
D BF bf(float x) {
  return __float2bfloat16_rn(x);
}
D float fl(BF x) {
  return __bfloat162float(x);
}
D float clp(float x, float a, float b) {
  return fminf(b, fmaxf(a, x));
}
D BF4 pbf4(float4 a) {
  return {{bf(a.x), bf(a.y), bf(a.z), bf(a.w)}};
}
D void add4(float4 &a, float4 b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}
D void pwp(int e) {
  if (e) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
D uint4 ldev(C4 p) {
  uint64_t pol;
  uint4 q;
  asm("createpolicy.fractional.L2::evict_first.b64 %0,1.0;" : "=l"(pol));
  asm volatile("ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;"
               : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
               : "l"(p), "l"(pol));
  return q;
}
D F4 f4(C4 w, const U *s, int g) {
  return {ldev(w + 32 * g), __ldg(s + 8 * g)};
}
D F8 f8(C4 w, const U *s, int g) {
  return {ldev(w + 64 * g), ldev(w + 64 * g + 32), __ldg(s + 8 * g)};
}
D U lo4(U x) {
  U a, b;
  asm("lop3.b32 %0,%1,0x000f000f,0x41804180,0xea;" : "=r"(a) : "r"(x));
  asm("sub.rn.bf16x2 %0,%1,%2;" : "=r"(b) : "r"(a), "r"(0x41884188u));
  return b;
}
D U hi4(U x) {
  U b;
  asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(b) : "r"(x & 0x00f000f0u), "r"(0x7e807e80u), "r"(0xbf80bf80u));
  return b;
}
D U e4bf(U q) {
  U a = ((q & 0x007f007fu) << 4) | ((q & 0x00800080u) << 8), v;
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(v) : "r"(a), "r"(0x7b807b80u));
  return v;
}
D void mma(Dot &d, U a0, U a1, U a2, U a3, U b0, U b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.a), "+f"(d.b), "+f"(d.c), "+f"(d.d)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int C> D void xmma(Dot (&d)[C], const C4 (&xp)[C], int g, int j, U a0, U a1, U a2, U a3) {
  F(c, C) {
    uint2 x = __ldg((const uint2 *)(xp[c] + 8 * g) + j);
    mma(d[c], a0, a1, a2, a3, x.x, x.y);
  }
}
template <int C> D void accs(Dot (&z)[C], const Dot (&d)[C], U s) {
  float u = __uint_as_float(s << 16), v = __uint_as_float(s & 0xffff0000u);
  F(c, C) {
    auto &y = z[c];
    auto x = d[c];
    y.a = fmaf(x.a, u, y.a);
    y.b = fmaf(x.b, u, y.b);
    y.c = fmaf(x.c, v, y.c);
    y.d = fmaf(x.d, v, y.d);
  }
}
template <int C, int K8> D void mkxp(C4 (&xp)[C], C4 x0, int T, int g0) {
  int l = TX & 31, r = l >> 2, c0 = 8 * g0 + 2 * (l & 3);
  F(c, C)
    xp[c] = x0 + size_t(min(c * 8 + r, T - 1)) * K8 + c0;
}
template <int Gw, class Ft, class St> D void pipe(Ft &&ft, St &&st, int p) {
  static_assert(Gw >= 2);
  {
    auto a = ft(0), B = ft(1);
    pwp(p);
    if constexpr (Gw == 3) {
      st(a, 0);
      a = ft(2);
      st(B, 1);
      st(a, 2);
    } else {
      if constexpr (Gw > 2) {
#pragma unroll 2
        for (int g = 0; g < Gw - 2; ++g) {
          st(a, g);
          a = B;
          B = ft(g + 2);
        }
      }
      st(a, Gw - 2);
      st(B, Gw - 1);
    }
  }
}
template <int C, int Gw> D void dot4(Dot (&z)[C], C4 w, const U *s, const C4 (&xp)[C], int p) {
  pipe<Gw>([&](int g) { return f4(w, s, g); },
           [&](F4 f, int g) {
             Dot d[C]{};
             U qw[4] = {f.q.x, f.q.y, f.q.z, f.q.w};
             F(j, 4) {
               U q = qw[j], vp = __byte_perm(q, q, 0x2301);
               xmma<C>(d, xp, g, j, lo4(q), hi4(q), lo4(vp), hi4(vp));
             }
             accs<C>(z, d, f.s);
           },
           p);
  F(c, C) {
    z[c].a *= 8.f;
    z[c].b *= 8.f;
    z[c].c *= 8.f;
    z[c].d *= 8.f;
  }
}
template <int C, bool Nx>
D void s8(Dot (&z)[C], F8 f, const C4 (&xp)[C], int g, C4 w, const U *s, int gn, F8 &nf) {
  Dot d[C]{};
  if constexpr (Nx) nf.a = ldev(w + 64 * gn);
  U u0[4] = {f.a.x, f.a.y, f.a.z, f.a.w}, u1[4] = {f.b.x, f.b.y, f.b.z, f.b.w};
  F(j, 4) {
    if constexpr (Nx)
      if (j == 2) {
        nf.b = ldev(w + 64 * gn + 32);
        nf.s = __ldg(s + 8 * gn);
      }
    xmma<C>(d, xp, g, j, e4bf(u0[j]), e4bf(u1[j]), e4bf(u0[j] >> 8), e4bf(u1[j] >> 8));
  }
  accs<C>(z, d, f.s);
}
template <int C, int Gw> D void dot8(Dot (&z)[C], C4 w, const U *s, const C4 (&xp)[C], int p) {
  if constexpr (C == 1) {
    pipe<Gw>([&](int g) { return f8(w, s, g); },
             [&](F8 f, int g) {
               F8 d;
               s8<1, false>(z, f, xp, g, w, s, 0, d);
             },
             p);
  } else {
    F8 f = f8(w, s, 0), nf{};
    pwp(p);
    if constexpr (Gw > 1) {
#pragma unroll 1
      for (int g = 0; g < Gw - 1; ++g) {
        s8<C, true>(z, f, xp, g, w, s, g + 1, nf);
        f = nf;
      }
    }
    s8<C, false>(z, f, xp, Gw - 1, w, s, 0, nf);
  }
}
template <int C, int K8, int Gw>
D void dot16(Dot (&z)[C], C4 wk, int r0, const C4 (&xp)[C], int g0, int p) {
  int l = TX & 31;
  pwp(p);
#pragma unroll 1
  for (int g = 0; g < Gw; ++g) {
    C4 p0 = wk + size_t(r0 + (l >> 2)) * K8 + 8 * (g0 + g) + 2 * (l & 3), p8 = p0 + 8 * K8;
    uint4 a0 = ldev(p0), b0 = ldev(p8), a1 = ldev(p0 + 1), b1 = ldev(p8 + 1);
    F(c, C) {
      uint4 xa = __ldg(xp[c] + 8 * g), xb = __ldg(xp[c] + 8 * g + 1);
      mma(z[c], a0.x, b0.x, a0.y, b0.y, xa.x, xa.y);
      mma(z[c], a0.z, b0.z, a0.w, b0.w, xa.z, xa.w);
      mma(z[c], a1.x, b1.x, a1.y, b1.y, xb.x, xb.y);
      mma(z[c], a1.z, b1.z, a1.w, b1.w, xb.z, xb.w);
    }
  }
}
D Vec8 nrope(Vec8 x, Vec8 w, const float *cs, float eps, int ln, U m) {
  Vec8 o;
  float rw[8], s8[8];
  F(i, 8) {
    rw[i] = fl(x.v[i]);
    float p = __shfl_xor_sync(m, rw[i], 2, 16);
    s8[i] = fmaf(rw[i], rw[i], __fmul_rn(p, p));
    s8[i] += __shfl_xor_sync(m, s8[i], 1, 16);
  }
  float sm = ((s8[0] + s8[4]) + (s8[2] + s8[6])) + ((s8[1] + s8[5]) + (s8[3] + s8[7]));
  sm += __shfl_xor_sync(m, sm, 8, 16);
  sm += __shfl_xor_sync(m, sm, 4, 16);
  float iv;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(iv) : "f"(sm * (1.f / 128.f) + eps));
  F(i, 8) {
    float y = (rw[i] * iv) * fl(w.v[i]);
    if (ln < 4) {
      float p = __shfl_xor_sync(0x0fu << (TX & 16), y, 2, 16);
      int c = (ln & 1) * 8 + i;
      y = fmaf(y, cs[c], __fmul_rn(ln < 2 ? -p : p, cs[16 + c]));
    }
    o.v[i] = bf(y);
  }
  return o;
}
template <int Q, int K> D void wkv_out(const W4QkvEpi &b, uint4 *qo, Vec8 x, int t, int hd, int ln) {
  bool iq = hd < Q;
  int d = iq ? t : b.slot[t];
  if (d < 0) return;
  if (hd < Q + K) {
    Vec8 w;
    w.b = ((C4)(iq ? b.q_norm : b.k_norm))[ln];
    x = nrope(x, w, b.cs + I6(b.pos[t]) * 32, b.eps, ln, 0xffffu << (TX & 16));
  }
  if (iq) {
    qo[(I6(t) * Q + hd) * 16 + ln] = x.b;
    return;
  }
  bool ik = hd < Q + K;
  ((uint4 *)(ik ? b.k_cache : b.v_cache))[(I6(d) * K + (ik ? hd - Q : hd - Q - K)) * 16 + ln] = x.b;
}
template <int C, int P> D void stz(float (&s)[C * 8][P], const Dot (&z)[C], int c0, int t) {
  F(c, C) {
    int r0 = c * 8 + 2 * t;
    s[r0][c0] = z[c].a;
    s[r0][c0 + 8] = z[c].c;
    s[r0 + 1][c0] = z[c].b;
    s[r0 + 1][c0 + 8] = z[c].d;
  }
}
template <int C, int Q, int K, int Hyb>
__global__ void __cluster_dims__(8, 1, 1) __maxnreg__(64) qkv_k(const __grid_constant__ QA a) {
  constexpr int WK = Hyb == 1 ? 1 : 2, NR = C * 8, G = 48, Gw = G / (8 * WK), K8 = kH / 8;
  __shared__ __align__(16) float part[WK][NR][132];
  __shared__ __align__(16) BF rnd[C][128];
  int tx = TX, w = (tx >> 5) & 7, wk = tx >> 8, l = tx & 31, r = l >> 2, t = l & 3, cid = blockIdx.x;
  int hd = (int(blockIdx.y) + Q) & (Q + 2 * K - 1), tl = hd * 8 + w, g0 = (cid * WK + wk) * Gw;
  C4 xp[C];
  mkxp<C, K8>(xp, a.x0, a.T, g0);
  Dot z[C]{};
  if (hd < Q)
    dot4<C, Gw>(z, a.wq + (tl * G + g0) * 32 + l, a.sq + (tl * G + g0) * 8 + r, xp, 0);
  else if constexpr (Hyb == 1) {
    int kt = (hd - Q) * 8 + w;
    dot8<C, Gw>(z, (C4)a.wkv + (kt * G + g0) * 64 + l, a.skv + (kt * G + g0) * 8 + r, xp, 0);
  } else
    dot16<C, K8, Gw>(z, (C4)a.wkv, (hd - Q) * 128 + w * 16, xp, g0, 0);
  stz<C, 132>(part[wk], z, w * 16 + r, t);
  if constexpr (WK == 2) {
    __syncthreads();
    if (tx < a.T * 32) {
      int rw = tx >> 5, c4 = (tx & 31) * 4;
      float4 s = *(const float4 *)&part[0][rw][c4];
      add4(s, *(const float4 *)&part[1][rw][c4]);
      *(float4 *)&part[0][rw][c4] = s;
    }
  }
  auto cl = cooperative_groups::this_cluster();
  cl.sync();
  if (tx < C * 128) {
    int rr = tx >> 7, c = tx & 127, rw = rr * 8 + cid;
    if (rw < a.T) {
      float sum = 0.f;
      F(k, 8)
        sum += cl.map_shared_rank(&part[0][0][0], k)[rw * 132 + c];
      rnd[rr][c] = bf(sum);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  int rr = tx >> 4, rw = rr * 8 + cid;
  if (rr < C && rw < a.T) {
    Vec8 x;
    x.b = ((C4)rnd[rr])[tx & 15];
    wkv_out<Q, K>(a.epi, (uint4 *)a.out, x, rw, hd, tx & 15);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
template <int C, int G, int WK>
__global__ void __maxnreg__(64) o_k(C4 R x0, C4 R wq, const U *R sq, BF *R out, int pdl, int T) {
  constexpr int NR = C * 8, Gw = G / WK, K8 = G * 8;
  __shared__ __align__(16) float sm[2][WK][NR][20];
  int tx = TX, w = tx >> 5, wn = w / WK, wk = w % WK, l = tx & 31, r = l >> 2, t = l & 3, bx = blockIdx.x,
      tl = bx * 2 + wn, g0 = wk * Gw;
  C4 xp[C];
  mkxp<C, K8>(xp, x0, T, g0);
  Dot z[C]{};
  dot4<C, Gw>(z, wq + (tl * G + g0) * 32 + l, sq + (tl * G + g0) * 8 + r, xp, pdl);
  stz<C, 20>(sm[wn][wk], z, r, t);
  __syncthreads();
  if (tx < T * 8) {
    int rw = tx >> 3, q = (tx >> 2) & 1, c4 = (tx & 3) * 4;
    float4 a = *(const float4 *)&sm[q][0][rw][c4];
    UN for (int k = 1; k < WK; ++k) add4(a, *(const float4 *)&sm[q][k][rw][c4]);
    *(BF4 *)(out + size_t(rw) * kH + (bx * 2 + q) * 16 + c4) = pbf4(a);
  }
}
template <bool Fp8>
__global__ void __maxnreg__(48) pack_dense_k(const BF *R w, const float *R u, U *R out, BF *R sc, int K) {
  int tx = TX, r = tx >> 5, s = (tx >> 4) & 1, l = tx & 15, tl = blockIdx.x, b2 = blockIdx.y, G = K / 64,
      rw = tl * 16 + r + 8 * s, c0 = b2 * 128 + 4 * l;
  float v[8];
  F(p, 2) {
    uint2 q = *(const uint2 *)(w + size_t(rw) * K + c0 + 64 * p);
    F(i, 4)
      v[4 * p + i] = fl(((const BF *)&q)[i]);
  }
  const float *ub = (!Fp8 && u) ? (u + size_t(b2) * 16384 + 4 * l) : nullptr;
  F(p, 2) {
    float *vp = v + 4 * p, m = 0.f;
    F(i, 4) {
      float x = vp[i];
      m = fmaxf(m, Fp8 ? fabsf(x) * (1.f / 448.f) : fmaxf(x * (1.f / 7.f), -x * 0.125f));
    }
    UN for (int d = 8; d; d >>= 1) m = fmaxf(m, SX(m, d));
    BF sb = bf(m);
    float sc0 = fl(sb), iv = sc0 > 0.f ? __frcp_rn(sc0) : 0.f;
    int gi = tl * G + 2 * b2 + p;
    if (!l) sc[(gi * 8 + r) * 2 + s] = sb;
    if constexpr (Fp8) {
      auto q8 = [&](float x) { return U(__nv_fp8_e4m3(clp(x * iv, -448.f, 448.f)).__x); };
      out[(gi * 2 + s) * 128 + r * 16 + l] =
          q8(vp[0]) | (q8(vp[2]) << 8) | (q8(vp[1]) << 16) | (q8(vp[3]) << 24);
    } else {
      U wd = 0u;
      if (!ub)
        F(i, 4)
          wd |= U(__float2int_rn(clp(vp[i] * iv, -8.f, 7.f)) + 8) << ((i & 1) * 16 + (i >> 1) * 8);
      else {
#pragma unroll 1
        for (int j = 0; j < 16; ++j)
          F(i, 4) {
            float x = vp[i];
            int q = __float2int_rn(clp(x * iv, -8.f, 7.f));
            if (l == j) wd |= U(q + 8) << ((i & 1) * 16 + (i >> 1) * 8);
            float e = __shfl_sync(kM, x - float(q) * sc0, j, 16);
            const float *f = ub + (64 * p + 4 * j + i) * 128;
            UN for (int h = p; h < 2; ++h) F(k, 4) v[4 * h + k] = fmaf(-e, f[64 * h + k], v[4 * h + k]);
          }
      }
      wd |= __shfl_xor_sync(kM, wd, 16) << 4;
      if (!s) out[gi * 128 + r * 16 + l] = wd;
    }
  }
}
template <class Fn, class... A> static cudaError_t lcfg(Fn fn, dim3 g, dim3 b, int p, CS st, A... a) {
  if (p) {
    cudaLaunchAttribute at{};
    at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t c{};
    c.gridDim = g;
    c.blockDim = b;
    c.stream = st;
    c.attrs = &at;
    c.numAttrs = 1;
    return cudaLaunchKernelEx(&c, fn, a...);
  }
  fn<<<g, b, 0, st>>>(a...);
  return cudaPeekAtLastError();
}
template <int Q, int K, int H> static int rq(QA a, CS st) {
  dim3 g(8, Q + 2 * K);
  constexpr int nt = H == 1 ? 256 : 512;
  if (a.T <= 8)
    qkv_k<1, Q, K, H><<<g, nt, 0, st>>>(a);
  else
    qkv_k<2, Q, K, H><<<g, nt, 0, st>>>(a);
  return cudaPeekAtLastError();
}
template <int G, int W> static int ro(C4 x, C4 w, const U *s, BF *o, int p, int T, CS st) {
  static_assert(G % W == 0);
  auto go = [&](auto f) { return lcfg(f, 96, W * 64, p, st, x, w, s, o, p, T); };
  return T <= 8 ? go(o_k<1, G, W>) : go(o_k<2, G, W>);
}
static bool b1(CV p) {
  return !p || (uintptr_t(p) & 15);
}
static bool b4(CV p) {
  return !p || (uintptr_t(p) & 3);
}
static bool b8(CV p) {
  return !p || (uintptr_t(p) & 7);
}
template <bool F> static int rpk(int N, int K, int h, CV w, const float *u, void *o, void *s, CS st) {
  if (h != 0 || N <= 0 || (N % 16) || K <= 0 || (K % 128) || b8(w) || b1(o) || b4(s)) return kBad;
  pack_dense_k<F><<<dim3(N / 16, K / 128), 256, 0, st>>>((const BF *)w, u, (U *)o, (BF *)s, K);
  return cudaPeekAtLastError();
}
#undef D
#undef UN
#undef F
#undef R
#undef TX
#undef SX
}
namespace apex::rt {
using namespace w4d2;
extern "C" {
int w4_qkv_gemm(int w, int T, int h, CV x, CV wq, CV sq, CV wk, CV sk, void *o, const W4QkvEpi *e, int p,
                CS st) {
  if ((w != 4 && w != 8) || T < 1 || T > 16 || h < 1 || h > 2 || p || b1(x) || b1(wq) || b4(sq) || b1(o) ||
      b1(wk) || (h == 1 && b4(sk)))
    return kBad;
  if (!e || b1(e->q_norm) || b1(e->k_norm) || !e->cs || !e->pos || !e->slot || b1(e->k_cache) ||
      b1(e->v_cache))
    return kBad;
  QA a{(C4)x, (C4)wq, (const unsigned *)sq, wk, (const unsigned *)sk, (BF *)o, *e, T};
  if (w == 8) return h == 1 ? rq<6, 1, 1>(a, st) : rq<6, 1, 2>(a, st);
  return h == 1 ? rq<12, 2, 1>(a, st) : rq<12, 2, 2>(a, st);
}
int w4_o_gemm(int w, int T, CV x, CV wq, CV sq, void *o, int p, CS st) {
  if ((w != 4 && w != 8) || T < 1 || T > 16 || b1(x) || b1(wq) || b4(sq) || b1(o)) return kBad;
  auto xp = (C4)x, wp = (C4)wq;
  auto sp = (const unsigned *)sq;
  auto y = (BF *)o;
  return w == 8 ? ro<12, 6>(xp, wp, sp, y, p, T, st) : ro<24, 8>(xp, wp, sp, y, p, T, st);
}
int w4_pack_dense(int N, int K, int h, CV w, const float *u, void *wq, void *sq, CS st) {
  return rpk<false>(N, K, h, w, u, wq, sq, st);
}
int w4_pack_fp8_g64(int N, int K, int h, CV w, void *wf, void *sf, CS st) {
  return rpk<true>(N, K, h, w, nullptr, wf, sf, st);
}
}
}
