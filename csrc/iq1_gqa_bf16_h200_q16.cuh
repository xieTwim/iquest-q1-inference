#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __CUDACC__
#define BQ_HD __host__ __device__ __forceinline__
#else
#define BQ_HD inline
#endif
namespace iq1::bq16 {
constexpr int kMaxSplits = 264, kRecord = 132;
struct Plan {
    int batch, q, h, cap, window, forced;
    BQ_HD bool valid() const {
        return batch >= 1 && batch <= 512 && q >= 1 && q <= 256 &&
               (h == 1 || h == 2) && cap >= q && cap <= (1 << 24) &&
               (window == 0 || window == 4096 || window == 512) &&
               forced >= 0 && forced <= kMaxSplits;
    }
    BQ_HD int first(int len) const {
        int left = len - q + 1 - window;
        return window && left > 0 ? left : 0;
    }
    BQ_HD int tiles(int len) const { return (len - first(len) + 63) / 64; }
    BQ_HD int splits(int len) const {
        if (len < q) return 0;
        int jobs = batch * h;
        int n = forced ? forced : (!window && len >= 65536 ? 132 : 132 / jobs);
        int limit = (256 << 20) / (jobs * q * 6 * kRecord * 4);
        if (n > limit) n = limit;
        if (n < 1) n = 1;
        return n < tiles(len) ? n : tiles(len);
    }
    BQ_HD size_t floats() const {
        return valid() ? size_t(batch) * q * h * 6 * splits(cap) * kRecord : 0;
    }
};
BQ_HD uint64_t below(int n) {
    return n <= 0 ? 0 : n >= 64 ? ~uint64_t(0) : (uint64_t(1) << n) - 1;
}
BQ_HD uint64_t visible(int base, int prefix, int pos, int window, uint32_t suffix) {
    int offset = prefix - base;
    uint64_t keys = below(offset);
    if (offset >= 0 && offset < 64) keys |= uint64_t(suffix) << offset;
    if (offset < 0 && offset > -32) keys |= suffix >> -offset;
    return window ? keys & ~below(pos + 1 - window - base) : keys;
}
}
#undef BQ_HD
extern "C" {
size_t iq1_bq_size(int b, int q, int h, int cap, int window, int forced);
int iq1_bq_prepare();
int iq1_bq_run(int b, int q, int h, int cap, int window, int forced,
               int pitch, int pages, int mask_step, int format, int flags, float scale,
               const void* query, const void* k, const void* v, const void* sink,
               const int* table, const int* lengths, const uint32_t* mask,
               const int* q_pos, const int* full_lengths, void* output,
               float* scales, float* partial, float* stats, void* stream);
}
