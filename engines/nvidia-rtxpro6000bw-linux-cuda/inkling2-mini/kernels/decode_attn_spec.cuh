// Attention of a verify round at long context (node D4): two launches in place of mxd::k_spec_attn_blk /
// mxd::k_spec_attn_run for a global layer. Include this file in a CUDA translation unit after
// kernels/decode_round.cuh. Notes and numbers: docs/idea-log-D4.md.
//
// Why: the rows of a run (up to 8 successive positions of one stream) read the same cache keys and values.
// The one-row kernel loads them one time per row (8 times), the kernel with parts of 4 rows 2 times. The kernel
// with one CTA per (run, key group) loads them one time, but it has only runs x 8 CTAs that walk all keys in
// sequence with 4 synchronisations per block, so most SMs have no work at long context.
// Here each key and value byte of a stream is read ONE time per layer application and all SMs have work:
//   k_spec_long_logits  one CTA per (run, key group, stripe): stripe s of ns has the key blocks s, s + ns, ...
//                       Thread (row j of the run, key i of the block): the dot products of the key with the
//                       queries of the HG heads of row j.
//   k_spec_long_values  one CTA per (run, key group, part of the 128 dimensions). Thread (row j, dimension d):
//                       the weighted value sums of the HG heads of row j. The weight sums are made one time per
//                       (row, head) by the first threads.
// In both launches each thread first issues the loads of the NEXT block of 128 keys (16-byte pieces; the 32
// threads of a warp read adjacent pieces, the map of node D3: docs/idea-log-D3.md), then computes on the
// present block in shared memory, then stores the loaded pieces (two buffers).
// Union of the keys of a run (global layer: the window is all positions): the cache keys 0 .. L0 - 1 of the
// stream (L0 = position of row 0), then the rows 0 .. len - 1 of the run from the round buffer. Row j uses the
// union keys u <= L0 + j.
// The logits go to the scratch of the engine: the logit of (row j, head h, union key u) of the run that starts
// at round row t0 is at t0 * H * maxkeys + u * len * H + j * H + h (inside the scratch rows of the run).
// Each output value has the statements of mxd::k_spec_attn_blk (and so of k_dec_attn) in the same order:
//   logit   dot product in ascending dimension with fmaf from 0, times the scaling, plus the relative logit;
//   maximum the largest logit of all keys of the row (the maximum of the stripe maxima is the same value; a
//           zero maximum can have another sign, which changes no later value, see k_dec_attn_grp);
//   weight  expf(logit - maximum);
//   sums    weight sum and weighted value sum from 0 in ascending key position, only the keys of the row (a key
//           that the row does not use is skipped, not added as zero);
//   output  the same last statements.
// So the output is equal bit for bit. Conditions: those of k_spec_attn_blk for a global layer (a.window == 0,
// H = HG * KH, positions <= cap, key and value rows 16-byte aligned), L0 + len <= maxkeys, len <= 8,
// blockDim.x = kSpecThreads.
// ABL (ablation, only for the benchmark tests/cpp/test_round_attn_spec_card.cpp): 0 = the kernel.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/decode_round.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxsl {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

inline constexpr int kSpecNr = 8;                        // rows of a run (planes of threads of a CTA)
inline constexpr int kSpecKb = 128;                      // keys of a staged block
inline constexpr int kSpecThreads = kSpecNr * kSpecKb;   // threads of a CTA of both kernels

// A CTA has 1,024 threads, so a thread can have 64 registers at most (the compiler must know the bound; without
// it the launch fails with "too many resources requested for launch").
#ifdef __CUDACC__
#define MXSL_BOUNDS __launch_bounds__(1024)
#else
#define MXSL_BOUNDS
#endif

// 4 values that a thread reads with one 16-byte load.
struct alignas(16) F4 {
    float v[4];
};

// Place of the logit of (row j of the run, head h, union key u) in the scratch.
MX_HD constexpr int64_t spec_l(int64_t t0, int len, int64_t u, int j, int h, int64_t H, int64_t maxkeys) {
    return t0 * H * maxkeys + u * (len * H) + j * H + h;
}

// Logits of the keys of one stripe for the rows of a run and the HG heads of a key group, and the maxima of
// the stripe. Grid (KH * ns, runs): blockIdx.x = stripe * KH + key group. run_t0[r], run_len[r]: first round
// row and row count (1..8) of run r. segmax: [rows * H, ns]; a stripe with no key of a row writes -inf.
// A staged key row has a stride of 130 values (260 B): the 32 threads of a warp then read 32 different banks
// (docs/idea-log-D3.md).
// ABL 1: staging only (a thread reads one value per key). ABL 2: dot products only (no load after block 0).
template <int HG, int ABL = 0>
__global__ void MXSL_BOUNDS k_spec_long_logits(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len,
                                   float* segmax, int ns) {
    static_assert(HG >= 1 && HG <= 4, "k_spec_long_logits: HG");
    constexpr int NR = kSpecNr, KB = kSpecKb, NT = kSpecThreads, RS = 130, LR = KB * 16 / NT;
    __shared__ __align__(16) uint16_t sk[2][KB * RS];
    __shared__ F4 qs[NR][128];
    __shared__ float smax[NR * HG][KB];
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH, tid = threadIdx.x;
    const int j = tid >> 7, i = tid & 127;   // row of the run, key of the block
    const int t0 = run_t0[blockIdx.y], len = run_len[blockIdx.y];
    const bool live = j < len;
    const int64_t nc = row_pos[t0];   // cache keys of the union
    const int64_t nu = nc + len;      // all keys of the union
    const int64_t last = nc + j;      // last union key of this row
    const int64_t row0 = (static_cast<int64_t>(t0) + j) * a.H + static_cast<int64_t>(g) * HG;
    {
        F4 qq{};
        if (live) {
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) qq.v[hh] = bf16_to_f32(a.q[(row0 + hh) * 128 + i]);
        }
        qs[j][i] = qq;
    }
    const uint16_t* kcache = mxd::at_off(a.kcache, row_off[t0]);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* run_k = a.kc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const int64_t ls = static_cast<int64_t>(len) * a.H;
    float* L = a.scratch + spec_l(t0, len, 0, j, g * HG, a.H, a.maxkeys);   // + u * ls + hh
    const uint16_t* rel = a.rel + row0 * a.extent;
    // Thread tid loads the pieces tid and tid + NT of a block (piece p: key p / 16, 16-byte part p mod 16).
    auto load = [&](int64_t b0, uint4* x) {
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int p = r * NT + tid;
            const int64_t u = b0 + (p >> 4);
            if (u < nu) {
                int64_t slot = u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>(u < nc ? kcache + slot * kstride + g * 128 : run_k + (u - nc) * kstride)[p & 15];
            }
        }
    };
    auto store = [&](int64_t b0, int buf, const uint4* x) {
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int p = r * NT + tid;
            if (b0 + (p >> 4) < nu) {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sk[buf][(p >> 4) * RS + (p & 15) * 8]);
                dst[0] = x[r].x;
                dst[1] = x[r].y;
                dst[2] = x[r].z;
                dst[3] = x[r].w;
            }
        }
    };
    const int64_t first = static_cast<int64_t>(sg) * KB;
    const int64_t step = static_cast<int64_t>(ns) * KB;
    uint4 x[LR];
    load(first, x);
    store(first, 0, x);
    if (ABL == 2) store(first, 1, x);
    __syncthreads();
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    int buf = 0;
    for (int64_t b0 = first; b0 < nu; b0 += step, buf ^= 1) {
        if (ABL != 2) load(b0 + step, x);
        const int64_t u = b0 + i;
        if (live && u <= last) {
            const uint16_t* k = &sk[buf][i * RS];
            float dot[HG] = {};
            if (ABL == 1) {
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) dot[hh] = static_cast<float>(k[(u + hh) & 127]);
            } else {
#pragma unroll
                for (int dd = 0; dd < 128; ++dd) {
                    const float kv = bf16_to_f32(k[dd]);
                    const F4 qq = qs[j][dd];
#pragma unroll
                    for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qq.v[hh], kv, dot[hh]);
                }
            }
            const int64_t dist = last - u;   // position of the row - position of the key
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                float l = dot[hh] * a.scaling;
                if (dist < a.extent) l = l + bf16_to_f32(rel[static_cast<int64_t>(hh) * a.extent + dist]);
                L[u * ls + hh] = l;
                mxv[hh] = fmaxf(mxv[hh], l);
            }
        }
        if (ABL != 2) store(b0 + step, buf ^ 1, x);
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) smax[j * HG + hh][i] = mxv[hh];
    __syncthreads();
    if (tid < NR * HG && tid / HG < len) {
        float m = -INFINITY;
        for (int e = 0; e < KB; ++e) m = fmaxf(m, smax[tid][e]);
        segmax[((static_cast<int64_t>(t0) + tid / HG) * a.H + static_cast<int64_t>(g) * HG + tid % HG) * ns + sg] = m;
    }
}

// Weighted value sums and the output of one part of the dimensions of a key group for the rows of a run, after
// k_spec_long_logits with the same ns. Grid (KH * DS, runs): blockIdx.x = key group * DS + part; a part has
// W = 128 / DS dimensions (DS = 1, 2, 4). Thread (j, d) with d < W is the worker of (row j, dimension d of the
// part). Thread (j, i) also makes the weights of (row j, key i of a block), and each thread loads pieces of the
// value rows. Thread q < 8 * HG also holds the weight sum of (row q / HG, head q mod HG).
// ABL 1: staging only (no sums). ABL 2: sums only (no load after block 0).
template <int HG, int DS, int ABL = 0>
__global__ void MXSL_BOUNDS k_spec_long_values(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len,
                                   const float* segmax, int ns) {
    static_assert(HG >= 1 && HG <= 4, "k_spec_long_values: HG");
    static_assert(DS == 1 || DS == 2 || DS == 4, "k_spec_long_values: DS");
    constexpr int NR = kSpecNr, KB = kSpecKb, NT = kSpecThreads, W = 128 / DS, NP = 16 / DS, NPB = KB * NP, LR = (NPB + NT - 1) / NT, NQ = NR * HG;
    __shared__ __align__(16) uint16_t sv[2][KB * W];
    __shared__ F4 sl[2][KB][NR];
    __shared__ float sm[NQ];
    __shared__ float ss[NQ];
    const int g = blockIdx.x / DS, part = blockIdx.x % DS, tid = threadIdx.x;
    const int j = tid >> 7, d = tid & 127;   // row of the run; dimension of the part (worker) and key of the block (weights)
    const int t0 = run_t0[blockIdx.y], len = run_len[blockIdx.y];
    const bool live = j < len;
    const int64_t nc = row_pos[t0];
    const int64_t nu = nc + len;
    const int64_t last = nc + j;
    const int64_t row0 = (static_cast<int64_t>(t0) + j) * a.H + static_cast<int64_t>(g) * HG;
    const bool summer = tid < NQ && tid / HG < len;   // holds the weight sum of (row jq, head hq)
    const int jq = tid / HG, hq = tid % HG;
    if (tid < NQ) {
        float m = -INFINITY;
        if (summer) {
            const float* sx = segmax + ((static_cast<int64_t>(t0) + jq) * a.H + static_cast<int64_t>(g) * HG + hq) * ns;
            for (int sg = 0; sg < ns; ++sg) m = fmaxf(m, sx[sg]);
        }
        sm[tid] = m;
    }
    __syncthreads();
    float m[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = sm[j * HG + hh];
    const uint16_t* vcache = mxd::at_off(a.vcache, row_off[t0]);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* run_v = a.vc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const int64_t ls = static_cast<int64_t>(len) * a.H;
    const float* L = a.scratch + spec_l(t0, len, 0, j, g * HG, a.H, a.maxkeys);   // + u * ls + hh
    // Thread tid loads the pieces tid (and tid + NT) of the value row parts of a block (piece p: key p / NP,
    // 16-byte part p mod NP of the W dimensions), and the logits of (row j, key d of the block).
    auto load = [&](int64_t b0, uint4* x, float* l) {
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int p = r * NT + tid;
            const int64_t u = b0 + p / NP;
            if (p < NPB && u < nu) {
                int64_t slot = u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>((u < nc ? vcache + slot * kstride + g * 128 : run_v + (u - nc) * kstride) + part * W)[p % NP];
            }
        }
        const int64_t u = b0 + d;
        if (live && u <= last) {
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) l[hh] = L[u * ls + hh];
        }
    };
    auto store = [&](int64_t b0, int buf, const uint4* x, const float* l) {
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int p = r * NT + tid;
            if (p < NPB && b0 + p / NP < nu) reinterpret_cast<uint4*>(&sv[buf][(p / NP) * W])[p % NP] = x[r];
        }
        if (live && b0 + d <= last) {
            F4 w{};
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) w.v[hh] = expf(l[hh] - m[hh]);
            sl[buf][d][j] = w;
        }
    };
    uint4 x[LR];
    float lg[HG];
    load(0, x, lg);
    store(0, 0, x, lg);
    if (ABL == 2) store(0, 1, x, lg);
    __syncthreads();
    const bool worker = live && d < W;
    float acc[HG] = {};
    float s = 0.0f;
    int buf = 0;
    for (int64_t b0 = 0; b0 < nu; b0 += KB, buf ^= 1) {
        if (ABL != 2) load(b0 + KB, x, lg);
        if (worker && ABL != 1) {
            const int64_t c = last - b0 + 1;   // keys of the block that this row uses
            const int cnt = c >= KB ? KB : static_cast<int>(c);
            const uint16_t* vv = sv[buf] + d;
            const F4* wl = &sl[buf][0][j];
            if (cnt == KB) {
#pragma unroll
                for (int e = 0; e < KB; ++e) {
                    const float vf = bf16_to_f32(vv[e * W]);
                    const F4 w = wl[e * NR];
#pragma unroll
                    for (int hh = 0; hh < HG; ++hh) acc[hh] = fmaf(w.v[hh], vf, acc[hh]);
                }
            } else {
                for (int e = 0; e < cnt; ++e) {
                    const float vf = bf16_to_f32(vv[e * W]);
                    const F4 w = wl[e * NR];
#pragma unroll
                    for (int hh = 0; hh < HG; ++hh) acc[hh] = fmaf(w.v[hh], vf, acc[hh]);
                }
            }
        }
        if (summer && ABL != 1) {
            const int64_t c = nc + jq - b0 + 1;
            const int cnt = c >= KB ? KB : static_cast<int>(c);
            for (int e = 0; e < cnt; ++e) s += sl[buf][e][jq].v[hq];
        }
        if (ABL != 2) store(b0 + KB, buf ^ 1, x, lg);
        __syncthreads();
    }
    if (tid < NQ) ss[tid] = s;
    __syncthreads();
    if (worker) {
        const int dim = part * W + d;
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float sum = ss[j * HG + hh];
            const float o = acc[hh] / sum;
            const float lse = m[hh] + logf(sum);
            float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[(row0 + hh) * 128 + dim]));
            res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row0 + hh]));
            a.out[(row0 + hh) * 128 + dim] = f32_to_bf16(res);
        }
    }
}

}  // namespace mxsl
