// Kernels of node D1 for one decode round (1 to 16 rows). Include this file in a CUDA translation unit after
// kernels/ref_kernels.cuh. Notes and numbers: docs/idea-log-D1.md.
//
// Measured limit of the small kernels of a round [M, docs/idea-log-D1.md]: one SM gets about 24 GB/s from the
// L2 cache. A GEMM with few output columns (controller down projection: 64 columns, router: 128 columns) has
// few column tiles; when they are in a few CTAs, a few SMs read all weight bytes (590 KB in 25 us). The kernels
// here give each SM a small part of the bytes: one small tile per CTA, and tiles with less than 8 columns and
// less than 16 rows when a GEMM has few columns.
//
// Quality rule: each output value is made by the statements of the present kernels in the same order
// (kernels/ref_kernels.cuh: gemm_tile, k_route).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxu {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

// ---------------------------------------------------------------------------------------------------------------
// Dense BF16 GEMMs with few rows, one small tile per warp (launch it with one warp per CTA).
// Source of the statements: kernels/decode_round.cuh, k_dec_mgemm (node N1), which has the reference order of
// mxk::gemm_tile: the FP32 accumulator of an output value starts at 0 and passes through one m16n8k16
// instruction per 16 values of k in ascending k; one rounding to the output type.
// What is different: a tile has `rows` rows (1..16) and `cols` columns (1..8) of the job; the other rows and
// columns of the 16 x 8 operands are zero. So a CTA reads (rows + cols) x K x 2 bytes, and the tiles of a GEMM
// with few columns go to more SMs. The operands of kFuPf instructions (a load block) are loaded one block
// ahead of their use, with no condition and no address arithmetic per load: one warp alone on an SM runs about
// 0.5 instructions per ns [M: 16.4 us for the 288 instructions of K = 4,608 with about 30 statements each in
// the first form of this kernel], so the statements per instruction are the limit of a small GEMM.
// A value does not depend on its row and column in the tile (hypothesis H1 of docs/ARCHITECTURE.md, checked
// on the card by tools/card_test.sh; the round path of N1 uses it too).
// Conditions: K is a multiple of 16; no row index; no scale; A and W rows are 4-byte aligned.
inline constexpr int kFuMaxJobs = 8;
inline constexpr int kFuPf = 8;
inline constexpr int kFuMaxK = 8192;
struct FuGemmJob {
    const uint16_t* A;   // [M, a_stride] BF16
    const uint16_t* W;   // [N, K] BF16
    void* C;             // [M, c_stride] BF16 or FP32
    int64_t a_stride, c_stride;
    int N, K;
    int out_bf16;
    int rows, cols;      // tile shape
    int tile0;           // first tile of the job in the grid (jobs in ascending tile0)
    int ctiles;          // column tiles of the job: ceil(N / cols); the job has ctiles x ceil(M / rows) tiles
};
struct FuGemmArgs {
    FuGemmJob job[kFuMaxJobs];
    const uint16_t* zero;   // kFuMaxK BF16 zeros (4-byte aligned): the operand of the lanes without a row or a column
    int jobs;
    int M;
};
MX_HD constexpr int fu_div_up(int a, int b) { return (a + b - 1) / b; }
MX_HD constexpr int fu_gemm_tiles(int M, int N, int rows, int cols) { return fu_div_up(N, cols) * fu_div_up(M, rows); }

// Tile shape for a GEMM of M rows (1..16), N columns and K: the shape with the lowest time bound of a simple
// model [E from M]: one SM reads 24 KB/us, the device 1,800 KB/us, 188 SMs.
//   bytes of a CTA = (rows + cols) x K x 2;  bound = max(bytes of the CTAs of one SM / 24, bytes of all CTAs / 1800)
struct FuTile {
    int rows, cols;
};
MX_HD constexpr double fu_tile_bound_us(int M, int N, int K, int rows, int cols) {
    const double per = static_cast<double>(rows + cols) * K * 2.0 / 1000.0;   // KB of one CTA
    const int ctas = fu_gemm_tiles(M, N, rows, cols);
    const double per_sm = per * static_cast<double>(fu_div_up(ctas, 188));
    const double a = per_sm / 24.0, b = per * ctas / 1800.0;
    return a > b ? a : b;
}
MX_HD constexpr FuTile fu_tile_shape(int M, int N, int K) {
    FuTile best{16, 8};
    double best_us = 1e30;
    for (int r = 16; r >= 1; r /= 2) {
        if (r >= 2 * M && r > 1) continue;          // a tile with more than twice the rows of the GEMM has no use
        for (int c = 8; c >= 1; c /= 2) {
            const double us = fu_tile_bound_us(M, N, K, r, c);
            if (us < best_us) {
                best_us = us;
                best = FuTile{r, c};
            }
        }
    }
    return best;
}
MX_HD constexpr bool fu_gemm_ok(int M, int N, int K) { return M >= 1 && M <= 16 && N >= 1 && K >= 16 && K <= kFuMaxK && K % 16 == 0; }

__global__ void k_fu_mgemm(FuGemmArgs q) {
    const int wt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int j = 0;
    while (j + 1 < q.jobs && wt >= q.job[j + 1].tile0) ++j;
    const FuGemmJob& b = q.job[j];
    const int tile = wt - b.tile0;
    const int n0 = (tile % b.ctiles) * b.cols, row0 = (tile / b.ctiles) * b.rows;
    if (row0 >= q.M) return;   // the same for all lanes of the warp
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tid = lane & 3;
    const int K = b.K;
    const bool v0 = g < b.rows && row0 + g < q.M, v1 = g + 8 < b.rows && row0 + g + 8 < q.M;
    const bool hi = b.rows > 8;   // the same for all lanes: the rows 8..15 of the operand are in use
    // A lane without a row or a column reads zeros from q.zero, so that no load has a condition.
    const uint16_t* pa0 = (v0 ? b.A + static_cast<int64_t>(row0 + g) * b.a_stride : q.zero) + tid * 2;
    const uint16_t* pa1 = (v1 ? b.A + static_cast<int64_t>(row0 + g + 8) * b.a_stride : q.zero) + tid * 2;
    const uint16_t* pw = ((g < b.cols && n0 + g < b.N) ? b.W + static_cast<int64_t>(n0 + g) * K : q.zero) + tid * 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int KB = 16 * kFuPf;   // values of k of one load block
    const int kfull = K / KB * KB;
    uint32_t x[6][kFuPf], y[6][kFuPf];   // two load blocks: operands a0..a3, b0, b1 of kFuPf instructions
    auto load = [&](uint32_t (*d)[kFuPf], int k0) {
        const uint16_t* a0 = pa0 + k0;
        const uint16_t* w = pw + k0;
#pragma unroll
        for (int s = 0; s < kFuPf; ++s) {
            d[0][s] = mxk::ld_pair(a0 + s * 16);
            d[2][s] = mxk::ld_pair(a0 + s * 16 + 8);
            d[4][s] = mxk::ld_pair(w + s * 16);
            d[5][s] = mxk::ld_pair(w + s * 16 + 8);
        }
        if (hi) {
            const uint16_t* a1 = pa1 + k0;
#pragma unroll
            for (int s = 0; s < kFuPf; ++s) {
                d[1][s] = mxk::ld_pair(a1 + s * 16);
                d[3][s] = mxk::ld_pair(a1 + s * 16 + 8);
            }
        } else {
#pragma unroll
            for (int s = 0; s < kFuPf; ++s) d[1][s] = d[3][s] = 0u;
        }
    };
    auto run = [&](uint32_t (*d)[kFuPf]) {
#pragma unroll
        for (int s = 0; s < kFuPf; ++s) mxk::mma_bf16(acc, d[0][s], d[1][s], d[2][s], d[3][s], d[4][s], d[5][s]);
    };
    // Full load blocks, two per turn: the loads of a block are issued before the instructions of the block before it.
    if (kfull > 0) load(x, 0);
    for (int k0 = 0; k0 < kfull; k0 += 2 * KB) {
        const bool two = k0 + KB < kfull;
        if (two) load(y, k0 + KB);
        run(x);
        if (two) {
            if (k0 + 2 * KB < kfull) load(x, k0 + 2 * KB);
            run(y);
        }
    }
    // The values of k after the last full block.
    for (int k0 = kfull; k0 < K; k0 += 16) {
        const uint32_t a0 = mxk::ld_pair(pa0 + k0), a2 = mxk::ld_pair(pa0 + k0 + 8);
        const uint32_t a1 = hi ? mxk::ld_pair(pa1 + k0) : 0u, a3 = hi ? mxk::ld_pair(pa1 + k0 + 8) : 0u;
        mxk::mma_bf16(acc, a0, a1, a2, a3, mxk::ld_pair(pw + k0), mxk::ld_pair(pw + k0 + 8));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = row0 + ((i < 2) ? g : g + 8);
        const int col = tid * 2 + (i & 1);
        const int n = n0 + col;
        if (!((i < 2) ? v0 : v1) || col >= b.cols || n >= b.N) continue;
        const int64_t o = static_cast<int64_t>(r) * b.c_stride + n;
        if (b.out_bf16) static_cast<uint16_t*>(b.C)[o] = f32_to_bf16(acc[i]);
        else static_cast<float*>(b.C)[o] = acc[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Router of a round: the top-8 experts of each row and their weights (replaces mxk::k_route, which has one
// thread per row and takes 41 us for any row count [M]). One CTA per row, kFuRouteThreads threads: thread e
// has expert e.
//   selection value  sel[e] = 1 / (1 + expf(-logit[e])) + bias[e]                   (the statement of k_route)
//   order            k_route takes 8 times the largest value that is left; a tie selects the lower index. That
//                    is the order by (value descending, index ascending). Here thread e counts the experts
//                    that are before it in this order; a count below 8 is its place k.
//   weights          the statements of k_route for the 8 selected experts, in one thread.
// Conditions: E <= kFuRouteThreads; no NaN in the selection values (k_route has the same result only then).
inline constexpr int kFuRouteThreads = 128;
__global__ void k_fu_route(const float* logits, const float* bias, int32_t* ids, float* gamma, int E, float route_scale) {
    __shared__ float ssel[kFuRouteThreads];
    __shared__ int32_t sid[8];
    __shared__ float slogp[8];
    const int t = blockIdx.x, e = threadIdx.x;
    const float* l = logits + static_cast<int64_t>(t) * E;
    const bool in = e < E;
    const float x = in ? l[e] : 0.0f;
    const float mine = in ? 1.0f / (1.0f + expf(-x)) + bias[e] : -INFINITY;
    ssel[e] = mine;
    __syncthreads();
    if (in) {
        int before = 0;
        for (int o = 0; o < E; ++o) {
            const float s = ssel[o];
            before += (s > mine || (s == mine && o < e)) ? 1 : 0;
        }
        if (before < 8) {
            sid[before] = e;
            slogp[before] = fminf(x, 0.0f) - log1pf(expf(-fabsf(x)));
        }
    }
    __syncthreads();
    if (e == 0) {
        float logp[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) logp[k] = slogp[k];
        float m = logp[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) m = fmaxf(m, logp[k]);
        float sh[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) sh[k] = expf(logp[k] - m);
        const float total = ((sh[0] + sh[2]) + (sh[1] + sh[3])) + ((sh[4] + sh[6]) + (sh[5] + sh[7]));
        const float lse = m + logf(total);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ids[t * 8 + k] = sid[k];
            gamma[t * 8 + k] = expf(logp[k] - lse) * route_scale;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Query clip, relative-vector clip and relative logits of a round in one launch (replaces 2 x mxk::k_l2_clip and
// mxk::k_rel_logits; the present round path has 3 launches of their fast forms: 16 us at 1 row, 27 us at
// 16 rows [M]). One CTA per (row, head), kFuQrThreads threads.
//   clip      v[d] = x[d] * scale[d]; ss = sum of v[d]^2 in ascending d (one thread adds the squares, which the
//             threads d made); norm = ss > 0 ? ss * rsqrt(ss) : 0; f = min(threshold / (norm + eps), 1);
//             y[d] = v[d] * f; with tau: y[d] = bf16(y[d]) * tau[row]; out[d] = bf16(y[d])      (mxk::k_l2_clip)
//   logits    rel[e] = bf16(sum over d of rc[d] * proj[d, e]), one fused multiply-add per d in ascending d,
//             with the clipped BF16 values rc                                                   (mxk::k_rel_logits)
// A thread has the query dimension d = thread (d < HD), the relative dimension d = thread (d < kFuRelDims) and
// the distances e = thread + 256 j; its projection values are loaded at the start.
// Conditions: HD <= kFuQrThreads; DR == kFuRelDims; E <= 4 x kFuQrThreads.
inline constexpr int kFuQrThreads = 256;
inline constexpr int kFuRelDims = 16;
inline constexpr int kFuRelPer = 4;   // most distances of one thread
struct FuQrArgs {
    const uint16_t *q, *q_scale, *r, *r_scale;   // [T, H, HD], [H, HD], [T, H, DR], [H, DR]
    const float* tau;                            // nullptr or [T]
    uint16_t *qc, *rc;                           // [T, H, HD], [T, H, DR]
    const uint16_t* proj;                        // [DR, E]
    uint16_t* rel;                               // [T, H, E]
    int H, HD, DR, E;
    float q_clip, r_clip, eps;
};
MX_HD constexpr bool fu_qr_ok(int T, int H, int HD, int DR, int E) {
    return T >= 1 && H >= 1 && HD >= 1 && HD <= kFuQrThreads && DR == kFuRelDims && E >= 1 && E <= kFuRelPer * kFuQrThreads;
}
__device__ __forceinline__ float fu_clip_factor(float ss, float threshold, float eps) {
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    return fminf(threshold / (norm + eps), 1.0f);
}
__global__ void k_fu_qr(FuQrArgs a) {
    __shared__ float sq[kFuQrThreads];    // squares of the scaled query values
    __shared__ float sr[kFuRelDims];      // squares of the scaled relative values
    __shared__ float sf[2];               // clip factors: query, relative
    __shared__ float src[kFuRelDims];     // clipped relative values (BF16 values as FP32)
    const int tid = threadIdx.x;
    const int64_t row = blockIdx.x;       // row * H + head
    const int t = static_cast<int>(row / a.H), h = static_cast<int>(row % a.H);
    // Loads of this thread.
    float pj[kFuRelPer][kFuRelDims];
#pragma unroll
    for (int j = 0; j < kFuRelPer; ++j) {
        const int e = tid + j * kFuQrThreads;
#pragma unroll
        for (int d = 0; d < kFuRelDims; ++d) pj[j][d] = e < a.E ? bf16_to_f32(a.proj[static_cast<int64_t>(d) * a.E + e]) : 0.0f;
    }
    float vq = 0.0f, vr = 0.0f;
    if (tid < a.HD) {
        vq = bf16_to_f32(a.q[row * a.HD + tid]) * bf16_to_f32(a.q_scale[static_cast<int64_t>(h) * a.HD + tid]);
        sq[tid] = vq * vq;
    }
    if (tid < kFuRelDims) {
        vr = bf16_to_f32(a.r[row * kFuRelDims + tid]) * bf16_to_f32(a.r_scale[static_cast<int64_t>(h) * kFuRelDims + tid]);
        sr[tid] = vr * vr;
    }
    const float tt = a.tau ? a.tau[t] : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int d = 0; d < a.HD; ++d) ss += sq[d];
        sf[0] = fu_clip_factor(ss, a.q_clip, a.eps);
    }
    if (tid == 32) {
        float ss = 0.0f;
        for (int d = 0; d < kFuRelDims; ++d) ss += sr[d];
        sf[1] = fu_clip_factor(ss, a.r_clip, a.eps);
    }
    __syncthreads();
    if (tid < a.HD) {
        float y = vq * sf[0];
        if (a.tau) y = bf16_to_f32(f32_to_bf16(y)) * tt;
        a.qc[row * a.HD + tid] = f32_to_bf16(y);
    }
    if (tid < kFuRelDims) {
        float y = vr * sf[1];
        if (a.tau) y = bf16_to_f32(f32_to_bf16(y)) * tt;
        const uint16_t o = f32_to_bf16(y);
        a.rc[row * kFuRelDims + tid] = o;
        src[tid] = bf16_to_f32(o);
    }
    __syncthreads();
    float rv[kFuRelDims];
#pragma unroll
    for (int d = 0; d < kFuRelDims; ++d) rv[d] = src[d];
#pragma unroll
    for (int j = 0; j < kFuRelPer; ++j) {
        const int e = tid + j * kFuQrThreads;
        if (e >= a.E) break;
        float acc = 0.0f;
#pragma unroll
        for (int d = 0; d < kFuRelDims; ++d) acc = fmaf(rv[d], pj[j][d], acc);
        a.rel[row * a.E + e] = f32_to_bf16(acc);
    }
}

}  // namespace mxu
