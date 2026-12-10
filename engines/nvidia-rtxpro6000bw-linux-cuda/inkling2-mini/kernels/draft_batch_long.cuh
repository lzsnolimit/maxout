// Block attention of the batched draft step at long context (node D6): two launches in place of
// mxd::k_draft_attn_b for the global layer of the draft model. Include after kernels/draft_batch.cuh.
// Notes and numbers: docs/idea-log-D6.md.
//
// Why: the 8 block rows of a stream read the same keys and values (the context of the stream, then the 8 block
// rows). k_draft_attn_b has one CTA per (block row, key group): the context of a stream is loaded 8 times, and
// each multiply-add has its own load from shared memory. k_draft_attn_s loads the context one time, but it has
// only streams x 8 CTAs of 128 threads that walk all keys in sequence.
// The two launches here read the context ONE time per stream and draft step, with the CTA structure of the
// verify attention of node D4 (kernels/decode_attn_spec.cuh): a worker thread holds 8 chains (8 of the 24
// (block row, head) pairs of a stream and key group) and loads the operand that the chains share one time;
// loader threads stage the next block of 128 keys while the workers compute on the present block.
//   k_draft_long_logits  one CTA per (stream, key group, stripe): stripe sg of ns has the key blocks sg, sg + ns, ...
//   k_draft_long_values  one CTA per (stream, key group, part of the 128 dimensions).
// Each of the 24 chains of a stream and key group uses ALL keys of the stream (context and block, in both
// directions), so there is no test per chain.
// The logits go to the attention scratch of the draft step, with another index order than k_draft_attn_b:
// the 24 values of one key and key group are adjacent (see draft_long_l).
// Each output value has the statements of k_draft_attn_b in the same order:
//   logit   dot product in ascending dimension with fmaf from 0, times the scaling;
//   maximum the largest logit of all keys (the maximum of the stripe maxima is the same value; a zero maximum
//           can have another sign: logit - maximum is then the same value or a zero of another sign, and expf
//           gives 1 for both zeros);
//   weight  expf(logit - maximum);
//   sums    weight sum and weighted value sum from 0 in ascending key order (context, then block);
//   output  f32_to_bf16(value sum / weight sum).
// So the output is equal bit for bit. Conditions: H = 3 * KH, key and value rows 16-byte aligned,
// n = context keys + 8 <= maxkeys, blockDim.x = kDlThreads.
// ABL (ablation, only for the benchmark tests/cpp/test_draft_long_card.cpp): 0 = the kernel.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/draft_batch.cuh"

namespace mxd {

inline constexpr int kDlKb = 128;        // keys of a staged block
inline constexpr int kDlWorkers = 384;   // worker threads of a CTA (12 warps)
inline constexpr int kDlLoaders = 256;   // loader threads of a CTA
inline constexpr int kDlThreads = kDlWorkers + kDlLoaders;
inline constexpr int kDlNq = 24;         // chains of a stream and key group: 8 block rows x 3 heads

// A CTA has 640 threads, so a thread can have 102 registers at most (the compiler must know the bound).
#ifdef __CUDACC__
#define MXDL_BOUNDS __launch_bounds__(640)
#else
#define MXDL_BOUNDS
#endif
static_assert(kDlThreads == 640, "MXDL_BOUNDS");

struct alignas(16) DlF4 {
    float v[4];
};
struct alignas(8) DlF2 {
    float v[2];
};
// C adjacent values (C = 2, 4 or 8) at a 16-byte aligned place (C = 2: 8-byte aligned).
template <int C>
__device__ __forceinline__ void dl_load(const float* p, float* w) {
    if constexpr (C == 2) {
        const DlF2 t = *reinterpret_cast<const DlF2*>(p);
        w[0] = t.v[0];
        w[1] = t.v[1];
    } else {
#pragma unroll
        for (int k = 0; k < C / 4; ++k) {
            const DlF4 t = reinterpret_cast<const DlF4*>(p)[k];
#pragma unroll
            for (int e = 0; e < 4; ++e) w[4 * k + e] = t.v[e];
        }
    }
}

// Place of the logit of (stream s of the step, key group g, key u, chain q = block row * 3 + head of the group)
// in the scratch [S * 8 * H, maxkeys] (H = 3 * KH heads): the scratch rows of a stream hold KH parts of
// 24 * maxkeys values.
MX_HD constexpr int64_t draft_long_l(int64_t s, int64_t g, int64_t u, int q, int64_t H, int64_t maxkeys) {
    return s * kDraftBlock * H * maxkeys + g * (kDlNq * maxkeys) + u * kDlNq + q;
}

// Logits of the keys of one stripe for the 8 block rows of a stream and the HG heads of a key group, and the
// maxima of the stripe. Grid (KH * ns, S): blockIdx.x = stripe * KH + key group. segmax: [S * 8 * H, ns]; a
// stripe with no key writes -inf.
// Threads 0 .. 383 are workers (plane p of 3, key i of the block): the chains q = 8 p .. 8 p + 7, chain q is
// (block row q / HG, head q mod HG). The last 256 threads are loaders (8 pieces of 16 B per block each).
// A staged key row has a stride of 130 values (260 B): the 32 threads of a warp then read 32 different banks.
// ABL 1: staging only (a worker reads one value per key). ABL 2: dot products only (no load after block 0).
template <int HG, int ABL = 0>
__global__ void MXDL_BOUNDS k_draft_long_logits(DraftAttnBArgs a, float* segmax, int ns) {
    static_assert(HG == 3, "k_draft_long_logits: 3 heads per key group");
    constexpr int KB = kDlKb, C = 8, NQ = kDraftBlock * HG, NW = NQ / C * KB, NL = kDlLoaders, RS = 130, LR = KB * 16 / NL;
    static_assert(NW == kDlWorkers && NQ == kDlNq, "k_draft_long_logits: workers");
    __shared__ __align__(16) uint16_t sk[2][KB * RS];
    __shared__ __align__(16) float qs[128][NQ];
    __shared__ float smax[NQ][KB];
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH, tid = threadIdx.x;
    const int s = blockIdx.y;
    const DraftStreamInfo si = a.info[s];
    const int64_t nctx = si.ctx_hi - si.ctx_lo;
    const int64_t n = nctx + kDraftBlock;
    const int64_t s0 = si.ctx_lo % a.cap;
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int p = loader ? 0 : tid / KB, i = loader ? 0 : tid % KB;   // worker: plane, key of the block
    const int64_t t0 = static_cast<int64_t>(s) * kDraftBlock;
    const int64_t hrow0 = t0 * a.H + static_cast<int64_t>(g) * HG;    // + block row * H + head: head row of a chain
    if (!loader) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int q = p * C + c;
            qs[i][q] = bf16_to_f32(a.q[(hrow0 + static_cast<int64_t>(q / HG) * a.H + q % HG) * 128 + i]);
        }
    }
    const uint16_t* kcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.kcache) + si.cache_off);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* blk_k = a.kb + (t0 * a.KH + g) * 128;
    float* L = a.scratch + draft_long_l(s, g, 0, 0, a.H, a.maxkeys);   // + u * NQ + q
    // Loader li: the pieces li + r * NL of the block at b0 (piece x: key x / 16, 16-byte part x mod 16) to buffer `buf`.
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[LR];
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            const int64_t u = b0 + (px >> 4);
            if (u < n) {
                int64_t slot = s0 + u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>(u < nctx ? kcache + slot * kstride + g * 128 : blk_k + (u - nctx) * kstride)[px & 15];
            }
        }
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            if (b0 + (px >> 4) < n) {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sk[buf][(px >> 4) * RS + (px & 15) * 8]);
                dst[0] = x[r].x;
                dst[1] = x[r].y;
                dst[2] = x[r].z;
                dst[3] = x[r].w;
            }
        }
    };
    const int64_t first = static_cast<int64_t>(sg) * KB;
    const int64_t step = static_cast<int64_t>(ns) * KB;
    if (loader) {
        stage(first, 0);
        if (ABL == 2) stage(first, 1);
    }
    __syncthreads();
    float mxv[C];
#pragma unroll
    for (int c = 0; c < C; ++c) mxv[c] = -INFINITY;
    int buf = 0;
    for (int64_t b0 = first; b0 < n; b0 += step, buf ^= 1) {
        if (loader) {
            if (ABL != 2) stage(b0 + step, buf ^ 1);
        } else {
            const int64_t u = b0 + i;
            if (u < n) {
                const uint16_t* k = &sk[buf][i * RS];
                float dot[C] = {};
                if (ABL == 1) {
#pragma unroll
                    for (int c = 0; c < C; ++c) dot[c] = static_cast<float>(k[(u + c) & 127]);
                } else {
#pragma unroll
                    for (int dd = 0; dd < 128; ++dd) {
                        const float kv = bf16_to_f32(k[dd]);
                        float qq[C];
                        dl_load<C>(&qs[dd][p * C], qq);
#pragma unroll
                        for (int c = 0; c < C; ++c) dot[c] = fmaf(qq[c], kv, dot[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const float l = dot[c] * a.scaling;
                    L[u * NQ + p * C + c] = l;
                    mxv[c] = fmaxf(mxv[c], l);
                }
            }
        }
        __syncthreads();
    }
    if (!loader) {
#pragma unroll
        for (int c = 0; c < C; ++c) smax[p * C + c][i] = mxv[c];
    }
    __syncthreads();
    if (tid < NQ) {
        float m = -INFINITY;
        for (int e = 0; e < KB; ++e) m = fmaxf(m, smax[tid][e]);
        segmax[(hrow0 + static_cast<int64_t>(tid / HG) * a.H + tid % HG) * ns + sg] = m;
    }
}

// Weighted value sums and the output of one part of the dimensions of a key group for the 8 block rows of a
// stream, after k_draft_long_logits with the same ns. Grid (KH * DS, S): blockIdx.x = key group * DS + part; a
// part has W = 128 / DS dimensions (DS = 1, 2, 4). Threads 0 .. 383 are workers (plane p of 3 DS, dimension d of
// the part): the chains q = C p .. C p + C - 1 with C = 8 / DS. The last 256 threads are loaders: pieces of the
// value rows and the weights of the next block; loader q < 24 also holds the weight sum of chain q.
// ABL 2: sums only (no load after block 0).
template <int HG, int DS, int ABL = 0>
__global__ void MXDL_BOUNDS k_draft_long_values(DraftAttnBArgs a, const float* segmax, int ns) {
    static_assert(HG == 3, "k_draft_long_values: 3 heads per key group");
    static_assert(DS == 1 || DS == 2 || DS == 4, "k_draft_long_values: DS");
    constexpr int KB = kDlKb, NQ = kDraftBlock * HG, C = 8 / DS, W = 128 / DS, NW = NQ / C * W, NL = kDlLoaders;
    constexpr int NP = 16 / DS, LR = KB * NP / NL, WR = KB * (NQ / 4) / NL;   // pieces per value row part; value pieces and weight pieces of a loader per block
    static_assert(NW == kDlWorkers && NQ == kDlNq, "k_draft_long_values: workers");
    __shared__ __align__(16) uint16_t sv[2][KB * W];
    __shared__ __align__(16) float sl[2][KB][NQ];
    __shared__ float sm[NQ];
    __shared__ float ss[NQ];
    const int g = blockIdx.x / DS, part = blockIdx.x % DS, tid = threadIdx.x;
    const int s = blockIdx.y;
    const DraftStreamInfo si = a.info[s];
    const int64_t nctx = si.ctx_hi - si.ctx_lo;
    const int64_t n = nctx + kDraftBlock;
    const int64_t s0 = si.ctx_lo % a.cap;
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int p = loader ? 0 : tid / W, d = loader ? 0 : tid % W;   // worker: plane, dimension of the part
    const int64_t t0 = static_cast<int64_t>(s) * kDraftBlock;
    const int64_t hrow0 = t0 * a.H + static_cast<int64_t>(g) * HG;
    if (tid < NQ) {
        float m = -INFINITY;
        const float* sx = segmax + (hrow0 + static_cast<int64_t>(tid / HG) * a.H + tid % HG) * ns;
        for (int sg = 0; sg < ns; ++sg) m = fmaxf(m, sx[sg]);
        sm[tid] = m;
    }
    __syncthreads();
    const uint16_t* vcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.vcache) + si.cache_off);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* blk_v = a.vb + (t0 * a.KH + g) * 128;
    const float* L = a.scratch + draft_long_l(s, g, 0, 0, a.H, a.maxkeys);   // + u * NQ + q
    // The 16-byte load of a weight piece needs a 16-byte aligned place. The engine gives one; a host test can
    // give a scratch that is not aligned.
    const bool l_al = (reinterpret_cast<uintptr_t>(L) & 15) == 0;
    // Loader li, block at b0, to buffer `buf`: the pieces li + r * NL of the value row parts (piece x: key x / NP,
    // 16-byte part x mod NP of the W dimensions), and the weight pieces li + r * NL (weight piece x: key x / 6,
    // chains 4 (x mod 6) .. + 3).
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[LR];
        DlF4 l[WR];
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            const int64_t u = b0 + px / NP;
            if (u < n) {
                int64_t slot = s0 + u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>((u < nctx ? vcache + slot * kstride + g * 128 : blk_v + (u - nctx) * kstride) + part * W)[px % NP];
            }
        }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const int wx = r * NL + li, q0 = (wx % (NQ / 4)) * 4;
            const int64_t u = b0 + wx / (NQ / 4);
            if (u < n) {
                if (l_al) {
                    l[r] = *reinterpret_cast<const DlF4*>(L + u * NQ + q0);
                } else {
#pragma unroll
                    for (int e = 0; e < 4; ++e) l[r].v[e] = L[u * NQ + q0 + e];
                }
            }
        }
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            if (b0 + px / NP < n) reinterpret_cast<uint4*>(&sv[buf][(px / NP) * W])[px % NP] = x[r];
        }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const int wx = r * NL + li, q0 = (wx % (NQ / 4)) * 4;
            if (b0 + wx / (NQ / 4) < n) {
                DlF4 w;
#pragma unroll
                for (int e = 0; e < 4; ++e) w.v[e] = expf(l[r].v[e] - sm[q0 + e]);
                *reinterpret_cast<DlF4*>(&sl[buf][wx / (NQ / 4)][q0]) = w;
            }
        }
    };
    if (loader) {
        stage(0, 0);
        if (ABL >= 2) stage(0, 1);
    }
    __syncthreads();
    const bool summer = loader && li < NQ;   // holds the weight sum of chain li
    float acc[C] = {};
    float wsum = 0.0f;
    int buf = 0;
    for (int64_t b0 = 0; b0 < n; b0 += KB, buf ^= 1) {
        const int cnt = n - b0 < KB ? static_cast<int>(n - b0) : KB;
        if (loader) {
            if (ABL < 2) stage(b0 + KB, buf ^ 1);
            if (summer) {
                for (int e = 0; e < cnt; ++e) wsum += sl[buf][e][li];
            }
        } else {
            const uint16_t* vv = sv[buf] + d;
            const float* wl = &sl[buf][0][p * C];
            if (cnt == KB) {
#pragma unroll
                for (int e = 0; e < KB; ++e) {
                    const float vf = bf16_to_f32(vv[e * W]);
                    float w[C];
                    dl_load<C>(wl + e * NQ, w);
#pragma unroll
                    for (int c = 0; c < C; ++c) acc[c] = fmaf(w[c], vf, acc[c]);
                }
            } else {
                for (int e = 0; e < cnt; ++e) {
                    const float vf = bf16_to_f32(vv[e * W]);
                    float w[C];
                    dl_load<C>(wl + e * NQ, w);
#pragma unroll
                    for (int c = 0; c < C; ++c) acc[c] = fmaf(w[c], vf, acc[c]);
                }
            }
        }
        __syncthreads();
    }
    if (summer) ss[li] = wsum;
    __syncthreads();
    if (!loader) {
        const int dim = part * W + d;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int q = p * C + c;
            a.out[(hrow0 + static_cast<int64_t>(q / HG) * a.H + q % HG) * 128 + dim] = f32_to_bf16(acc[c] / ss[q]);
        }
    }
}

}  // namespace mxd
