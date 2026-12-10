// Attention of a verify round at long context (node D4): two launches in place of mxd::k_spec_attn_blk /
// mxd::k_spec_attn_run for a global layer. Include this file in a CUDA translation unit after
// kernels/decode_round.cuh. Notes and numbers: docs/idea-log-D4.md.
//
// Why: the rows of a run (up to 8 successive positions of one stream) read the same cache keys and values.
// The one-row kernel loads them one time per row (8 times), the kernel with parts of 4 rows 2 times. The kernel
// with one CTA per (run, key group) loads them one time, but it has only runs x 8 CTAs that walk all keys in
// sequence with 4 synchronisations per block, so most SMs have no work at long context.
// Measured (docs/idea-log-D4.md): with one read per run the limit is the arithmetic (rows x heads x keys x 128
// multiply-adds for the logits and again for the sums), so the kernels below also keep the instructions per
// multiply-add low: a worker thread holds 8 chains (8 of the 24 (row, head) pairs of a run and key group) and
// loads the operand that the chains share one time.
//   k_spec_long_logits  one CTA per (run, key group, stripe): stripe s of ns has the key blocks s, s + ns, ...
//                       Worker (plane of 8 (row, head) pairs, key of the block): 8 dot products of the key.
//   k_spec_long_values  one CTA per (run, key group, part of the 128 dimensions). Worker (plane of 8 / DS
//                       (row, head) pairs, dimension): the weighted value sums. The weight sums are made one
//                       time per (row, head) by loader threads.
// In both launches loader threads (one 16-byte piece of a key each; the 32 threads of a warp read adjacent
// pieces, the map of node D3: docs/idea-log-D3.md) stage the NEXT block of 128 keys in shared memory while the
// worker threads compute on the present block (two buffers).
// Union of the keys of a run: the cache keys of row 0 (positions lo0 .. L0 - 1; L0 = position of row 0, lo0 = its
// first key position: 0 for a global layer, L0 - window + 1 for a local layer after the window is full), then
// the rows 0 .. len - 1 of the run from the round buffer. Row j uses the union keys skip_j <= u <= nc + j
// (nc = L0 - lo0, skip_j = first key position of row j - lo0: 0 for a global layer, up to j for a local one).
// The logits go to the scratch of the engine, inside the scratch rows of the run: the logits of one key group
// are adjacent (for union key u the len * 3 values of the (row, head) pairs), so a launch reads and writes each
// 32-byte sector one time (measured: with the values of the 8 key groups of a key mixed, the read of the logits
// cost more than the read of the values). The place of union key u is u mod maxkeys: a row uses at most maxkeys
// successive union keys, so two keys of one row never have the same place (the union of a local layer has up to
// window + 7 keys; the scratch has maxkeys >= window keys per row).
// Each output value has the statements of mxd::k_spec_attn_blk (and so of k_dec_attn) in the same order:
//   logit   dot product in ascending dimension with fmaf from 0, times the scaling, plus the relative logit;
//   maximum the largest logit of all keys of the row (the maximum of the stripe maxima is the same value; a
//           zero maximum can have another sign, which changes no later value, see k_dec_attn_grp);
//   weight  expf(logit - maximum);
//   sums    weight sum and weighted value sum from 0 in ascending key position, only the keys of the row (a key
//           that the row does not use is skipped, not added as zero);
//   output  the same last statements.
// So the output is equal bit for bit. Conditions: those of k_spec_attn_blk (H = 3 * KH, n - 1 <= cap, key and
// value rows 16-byte aligned), each row has at most maxkeys keys, nc < maxkeys, len <= 8, blockDim.x = kSpecThreads.
// ABL (ablation, only for the benchmark tests/cpp/test_round_attn_spec_card.cpp): 0 = the kernel.
// GLOB (node D7, docs/idea-log-D4.md part 2): compile-time case of both kernels.
//   0  the general instance: each layer kind.
//   1  the instance for a global layer: the window is 0 at compile time, so the compiler removes the code of the
//      local layers (window start of each row, keys that a row skips) from the loops. The general value kernel
//      had 49 loads and 42 stores of thread-local memory per block in its loader code (node D6). Measured
//      (docs/idea-log-D4.md part 2): 8.54 -> 5.62 ms per launch pair at 16 runs x 8 rows x 83,000 keys, and
//      10.77 -> 5.84 ms when one of the runs has 5 rows. The run length stays a run-time value (1 to 8 rows).
//      The statements of a value are those of the general instance for window 0, so the bits are the same.
//      The caller gives a global layer (a.window == 0).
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

inline constexpr int kSpecNr = 8;          // rows of a run
inline constexpr int kSpecKb = 128;        // keys of a staged block
inline constexpr int kSpecWorkers = 384;   // worker threads of a CTA (12 warps)
inline constexpr int kSpecLoaders = 256;   // loader threads of a CTA
inline constexpr int kSpecThreads = kSpecWorkers + kSpecLoaders;   // threads of a CTA of both kernels

// A CTA has 640 threads, so a thread can have 102 registers at most (the compiler must know the bound; above
// it the launch fails with "too many resources requested for launch").
#ifdef __CUDACC__
#define MXSL_BOUNDS __launch_bounds__(640)
#else
#define MXSL_BOUNDS
#endif
static_assert(kSpecThreads == 640, "MXSL_BOUNDS");

// Values that a thread reads with one 16-byte or 8-byte load.
struct alignas(16) F4 {
    float v[4];
};
struct alignas(8) F2 {
    float v[2];
};
// C adjacent values (C = 2, 4 or 8) at a 16-byte aligned place (C = 2: 8-byte aligned).
template <int C>
__device__ __forceinline__ void load_c(const float* p, float* w) {
    if constexpr (C == 2) {
        const F2 t = *reinterpret_cast<const F2*>(p);
        w[0] = t.v[0];
        w[1] = t.v[1];
    } else {
#pragma unroll
        for (int k = 0; k < C / 4; ++k) {
            const F4 t = reinterpret_cast<const F4*>(p)[k];
#pragma unroll
            for (int e = 0; e < 4; ++e) w[4 * k + e] = t.v[e];
        }
    }
}

// Place of the logit of (key group g, union key u, chain q = row of the run * hg + head of the group) in the
// scratch, for the run of len rows that starts at round row t0. H = KH * hg heads. u < 2 * maxkeys.
MX_HD constexpr int64_t spec_l(int64_t t0, int len, int64_t g, int64_t u, int q, int hg, int64_t H, int64_t maxkeys) {
    return t0 * H * maxkeys + g * (len * hg * maxkeys) + (u >= maxkeys ? u - maxkeys : u) * (len * hg) + q;
}

// Logits of the keys of one stripe for the rows of a run and the HG heads of a key group, and the maxima of
// the stripe. Grid (KH * ns, runs): blockIdx.x = stripe * KH + key group. run_t0[r], run_len[r]: first round
// row and row count (1..8) of run r. segmax: [rows * H, ns]; a stripe with no key of a row writes -inf.
// Threads 0 .. 383 are workers (plane p of 3, key i of the block): the chains q = 8 p .. 8 p + 7, chain q is
// (row q / HG, head q mod HG). The last 256 threads are loaders (8 pieces of 16 B per block each).
// A staged key row has a stride of 130 values (260 B): the 32 threads of a warp then read 32 different banks
// (docs/idea-log-D3.md).
// ABL 1: staging only (a worker reads one value per key). ABL 2: dot products only (no load after block 0).
template <int HG, int ABL = 0, int GLOB = 0>
__global__ void MXSL_BOUNDS k_spec_long_logits(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len,
                                   float* segmax, int ns) {
    static_assert(HG == 3, "k_spec_long_logits: 3 heads per key group");
    constexpr int NR = kSpecNr, KB = kSpecKb, C = 8, NQ = NR * HG, NW = NQ / C * KB, NL = kSpecLoaders, RS = 130, LR = KB * 16 / NL;
    static_assert(NW == kSpecWorkers, "k_spec_long_logits: workers");
    static_assert(GLOB == 0 || GLOB == 1, "k_spec_long_logits: GLOB");
    __shared__ __align__(16) uint16_t sk[2][KB * RS];
    __shared__ __align__(16) float qs[128][NQ];
    __shared__ float smax[NQ][KB];
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH, tid = threadIdx.x;
    const int t0 = run_t0[blockIdx.y], len = run_len[blockIdx.y];
    const int window = GLOB == 1 ? 0 : a.window;
    const int64_t pos0 = row_pos[t0];
    const int64_t lo0 = mx::key_range(pos0, window).lo;
    const int64_t nc = pos0 - lo0;    // cache keys of the union
    const int64_t nu = nc + len;      // all keys of the union
    const int64_t s0 = mx::cache_slot(lo0, a.cap);
    auto skip_of = [&](int jq) { return mx::key_range(pos0 + jq, window).lo - lo0; };   // first union key of row jq
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int p = loader ? 0 : tid / KB, i = loader ? 0 : tid % KB;   // worker: plane, key of the block
    const int64_t hrow0 = static_cast<int64_t>(t0) * a.H + static_cast<int64_t>(g) * HG;   // + jq * H + hq: head row of a chain
    if (!loader) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int q = p * C + c, jq = q / HG, hq = q % HG;
            qs[i][q] = jq < len ? bf16_to_f32(a.q[(hrow0 + static_cast<int64_t>(jq) * a.H + hq) * 128 + i]) : 0.0f;
        }
    }
    const uint16_t* kcache = mxd::at_off(a.kcache, row_off[t0]);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* run_k = a.kc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const int64_t ls = static_cast<int64_t>(len) * HG;
    float* L = a.scratch + spec_l(t0, len, g, 0, 0, HG, a.H, a.maxkeys);   // + u * ls + q
    // Loader li: the pieces li + r * NL of the block at b0 (piece x: key x / 16, 16-byte part x mod 16) to buffer `buf`.
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[LR];
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            const int64_t u = b0 + (px >> 4);
            if (u < nu) {
                int64_t slot = s0 + u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>(u < nc ? kcache + slot * kstride + g * 128 : run_k + (u - nc) * kstride)[px & 15];
            }
        }
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            if (b0 + (px >> 4) < nu) {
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
    for (int64_t b0 = first; b0 < nu; b0 += step, buf ^= 1) {
        if (loader) {
            if (ABL != 2) stage(b0 + step, buf ^ 1);
        } else {
            const int64_t u = b0 + i;
            if (u < nu) {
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
                        load_c<C>(&qs[dd][p * C], qq);
#pragma unroll
                        for (int c = 0; c < C; ++c) dot[c] = fmaf(qq[c], kv, dot[c]);
                    }
                }
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int q = p * C + c, jq = q / HG, hq = q % HG;
                    const int64_t dist = nc + jq - u;   // position of the row - position of the key
                    if (jq < len && dist >= 0 && u >= skip_of(jq)) {
                        float l = dot[c] * a.scaling;
                        if (dist < a.extent) l = l + bf16_to_f32(a.rel[(hrow0 + static_cast<int64_t>(jq) * a.H + hq) * a.extent + dist]);
                        L[(u >= a.maxkeys ? u - a.maxkeys : u) * ls + q] = l;
                        mxv[c] = fmaxf(mxv[c], l);
                    }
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
    if (tid < NQ && tid / HG < len) {
        float m = -INFINITY;
        for (int e = 0; e < KB; ++e) m = fmaxf(m, smax[tid][e]);
        segmax[(hrow0 + static_cast<int64_t>(tid / HG) * a.H + tid % HG) * ns + sg] = m;
    }
}

// Weighted value sums and the output of one part of the dimensions of a key group for the rows of a run, after
// k_spec_long_logits with the same ns. Grid (KH * DS, runs): blockIdx.x = key group * DS + part; a part has
// W = 128 / DS dimensions (DS = 1, 2, 4). Threads 0 .. 383 are workers (plane p of 3 DS, dimension d of the
// part): the chains q = C p .. C p + C - 1 with C = 8 / DS, chain q is (row q / HG, head q mod HG). The last
// 256 threads are loaders: pieces of the value rows and the weights of the next block; loader q < 8 HG also
// holds the weight sum of chain q.
// ABL 2: sums only (no load after block 0). ABL 3: as 2, and a worker loads its operands one time per block
// (the multiply-adds with operands from registers).
template <int HG, int DS, int ABL = 0, int GLOB = 0>
__global__ void MXSL_BOUNDS k_spec_long_values(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len,
                                   const float* segmax, int ns) {
    static_assert(HG == 3, "k_spec_long_values: 3 heads per key group");
    static_assert(DS == 1 || DS == 2 || DS == 4, "k_spec_long_values: DS");
    constexpr int NR = kSpecNr, KB = kSpecKb, NQ = NR * HG, C = 8 / DS, W = 128 / DS, NW = NQ / C * W, NL = kSpecLoaders;
    constexpr int NP = 16 / DS, LR = KB * NP / NL, WR = KB * (NQ / 4) / NL;   // pieces per value row part; value pieces and weight pieces of a loader per block
    static_assert(NW == kSpecWorkers, "k_spec_long_values: workers");
    static_assert(GLOB == 0 || GLOB == 1, "k_spec_long_values: GLOB");
    __shared__ __align__(16) uint16_t sv[2][KB * W];
    __shared__ __align__(16) float sl[2][KB][NQ];
    __shared__ float sm[NQ];
    __shared__ float ss[NQ];
    const int g = blockIdx.x / DS, part = blockIdx.x % DS, tid = threadIdx.x;
    const int t0 = run_t0[blockIdx.y], len = run_len[blockIdx.y];
    const int window = GLOB == 1 ? 0 : a.window;
    const int64_t pos0 = row_pos[t0];
    const int64_t lo0 = mx::key_range(pos0, window).lo;
    const int64_t nc = pos0 - lo0;
    const int64_t nu = nc + len;
    const int64_t s0 = mx::cache_slot(lo0, a.cap);
    auto skip_of = [&](int jq) { return mx::key_range(pos0 + jq, window).lo - lo0; };   // first union key of row jq
    const int64_t skip_all = skip_of(len - 1);   // each row of the run uses the union keys skip_all .. nc
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int p = loader ? 0 : tid / W, d = loader ? 0 : tid % W;   // worker: plane, dimension of the part
    const int64_t hrow0 = static_cast<int64_t>(t0) * a.H + static_cast<int64_t>(g) * HG;   // + jq * H + hq
    if (tid < NQ) {
        float m = -INFINITY;
        if (tid / HG < len) {
            const float* sx = segmax + (hrow0 + static_cast<int64_t>(tid / HG) * a.H + tid % HG) * ns;
            for (int sg = 0; sg < ns; ++sg) m = fmaxf(m, sx[sg]);
        }
        sm[tid] = m;
    }
    __syncthreads();
    const uint16_t* vcache = mxd::at_off(a.vcache, row_off[t0]);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* run_v = a.vc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const int64_t ls = static_cast<int64_t>(len) * HG;
    const float* L = a.scratch + spec_l(t0, len, g, 0, 0, HG, a.H, a.maxkeys);   // + u * ls + q
    // The 16-byte load of a weight piece needs a 16-byte aligned place. The engine gives one (H is a multiple of 4
    // and the scratch is aligned); a host test with another H can give a place that is not aligned.
    const bool l_al = (reinterpret_cast<uintptr_t>(L) & 15) == 0;
    // Loader li, block at b0, to buffer `buf`: the pieces li + r * NL of the value row parts (piece x: key x / NP,
    // 16-byte part x mod NP of the W dimensions), and the weight pieces li + r * NL (weight piece x: key x / 6,
    // chains 4 (x mod 6) .. + 3). A weight piece of a key that each row of a full run uses is one 16-byte load.
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[LR];
        F4 l[WR];
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            const int64_t u = b0 + px / NP;
            if (u < nu) {
                int64_t slot = s0 + u;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>((u < nc ? vcache + slot * kstride + g * 128 : run_v + (u - nc) * kstride) + part * W)[px % NP];
            }
        }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const int wx = r * NL + li, q0 = (wx % (NQ / 4)) * 4;
            const int64_t u = b0 + wx / (NQ / 4);
            if (l_al && len == NR && u >= skip_all && u <= nc) {
                l[r] = *reinterpret_cast<const F4*>(L + u * ls + q0);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int jq = (q0 + e) / HG;
                    l[r].v[e] = (jq < len && u >= skip_of(jq) && u <= nc + jq) ? L[(u >= a.maxkeys ? u - a.maxkeys : u) * ls + q0 + e] : 0.0f;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < LR; ++r) {
            const int px = r * NL + li;
            if (b0 + px / NP < nu) reinterpret_cast<uint4*>(&sv[buf][(px / NP) * W])[px % NP] = x[r];
        }
#pragma unroll
        for (int r = 0; r < WR; ++r) {
            const int wx = r * NL + li, q0 = (wx % (NQ / 4)) * 4;
            if (b0 + wx / (NQ / 4) < nu) {
                F4 w;
#pragma unroll
                for (int e = 0; e < 4; ++e) w.v[e] = expf(l[r].v[e] - sm[q0 + e]);
                *reinterpret_cast<F4*>(&sl[buf][wx / (NQ / 4)][q0]) = w;
            }
        }
    };
    if (loader) {
        stage(0, 0);
        if (ABL >= 2) stage(0, 1);
    }
    __syncthreads();
    const bool summer = loader && li < NQ && li / HG < len;   // holds the weight sum of chain li
    float acc[C] = {};
    float s = 0.0f;
    int buf = 0;
    for (int64_t b0 = 0; b0 < nu; b0 += KB, buf ^= 1) {
        if (loader) {
            if (ABL < 2) stage(b0 + KB, buf ^ 1);
            if (summer) {
                // The keys of the block that the row uses: e0 .. e1 - 1.
                const int64_t c0 = skip_of(li / HG) - b0, c1 = nc + li / HG - b0 + 1;
                const int e0 = c0 > 0 ? (c0 < KB ? static_cast<int>(c0) : KB) : 0;
                const int e1 = c1 >= KB ? KB : static_cast<int>(c1);
                for (int e = e0; e < e1; ++e) s += sl[buf][e][li];
            }
        } else {
            const uint16_t* vv = sv[buf] + d;
            const float* wl = &sl[buf][0][p * C];
            if (b0 >= skip_all && b0 + KB - 1 <= nc) {
                // Each row of the run uses each key of the block.
                if (ABL == 3) {
                    const float vf = bf16_to_f32(vv[0]);
                    float w[C];
                    load_c<C>(wl, w);
#pragma unroll
                    for (int e = 0; e < KB; ++e) {
#pragma unroll
                        for (int c = 0; c < C; ++c) acc[c] = fmaf(w[c], vf, acc[c]);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < KB; ++e) {
                        const float vf = bf16_to_f32(vv[e * W]);
                        float w[C];
                        load_c<C>(wl + e * NQ, w);
#pragma unroll
                        for (int c = 0; c < C; ++c) acc[c] = fmaf(w[c], vf, acc[c]);
                    }
                }
            } else {
                // Keys ea .. eb - 1 of the block: each row uses them. Before and after: a test per chain.
                const int cnt = nu - b0 < KB ? static_cast<int>(nu - b0) : KB;
                const int64_t ca = skip_all - b0, cb = nc - b0 + 1;
                const int ea = ca > 0 ? (ca < cnt ? static_cast<int>(ca) : cnt) : 0;
                const int eb = cb < ea ? ea : (cb < cnt ? static_cast<int>(cb) : cnt);
                auto some = [&](int e) {
                    const float vf = bf16_to_f32(vv[e * W]);
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        const int jq = (p * C + c) / HG;
                        if (jq < len && b0 + e >= skip_of(jq) && b0 + e <= nc + jq) acc[c] = fmaf(wl[e * NQ + c], vf, acc[c]);
                    }
                };
                for (int e = 0; e < ea; ++e) some(e);
                for (int e = ea; e < eb; ++e) {
                    const float vf = bf16_to_f32(vv[e * W]);
                    float w[C];
                    load_c<C>(wl + e * NQ, w);
#pragma unroll
                    for (int c = 0; c < C; ++c) acc[c] = fmaf(w[c], vf, acc[c]);
                }
                for (int e = eb; e < cnt; ++e) some(e);
            }
        }
        __syncthreads();
    }
    if (loader && li < NQ) ss[li] = s;
    __syncthreads();
    if (!loader) {
        const int dim = part * W + d;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int q = p * C + c, jq = q / HG;
            if (jq < len) {
                const int64_t row = hrow0 + static_cast<int64_t>(jq) * a.H + q % HG;
                const float sum = ss[q];
                const float m = sm[q];
                const float o = acc[c] / sum;
                const float lse = m + logf(sum);
                float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + dim]));
                res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
                a.out[row * 128 + dim] = f32_to_bf16(res);
            }
        }
    }
}

}  // namespace mxsl
