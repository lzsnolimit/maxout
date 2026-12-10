// Attention of a decode round and of a verify round with version 2 of the attention numerics (node D5), on the
// tensor cores. The launches below replace mxk::k_attn_v2 (kernels/ref_kernels.cuh) for the rows of a round and
// give the same bits for each output value. Notes and numbers: docs/idea-log-D5.md.
//
// A run = 1 to 8 successive rows of one stream in a round (a plain round: 1 row). The rows of a run read the same
// cache keys and values. Query q of a run and key group = (row q / 3 of the run, head q mod 3 of the group):
// at most 24 queries.
// Reference order of one output value (k_attn_v2; docs/ARCHITECTURE.md section 4.1), kept here:
//   dot_j = 8 tensor-core instructions (m16n8k16, BF16 operands, FP32 accumulator from 0) over the 128 dimensions
//   l_j   = bf16(bf16(bf16(dot_j) * scaling) + rel[distance])          (mxk::attn2_logit)
//   m     = max(max_j l_j, sink)
//   S     = block sums of 16 absolute key positions (mxk::attn2_sum16) added in ascending block, then expf(sink - m)
//   p_j   = bf16(expf(l_j - m) / S)                                    (mxk::attn2_prob)
//   o_d   = one tensor-core instruction per block of 16 absolute key positions, ascending, accumulator from 0,
//           from the block of the first key of the row to the block of the query position
//   out_d = bf16(bf16(o_d) * sigmoid(gate_d))                          (mxk::attn2_out)
// What the launches use (as kernels/fast_nodes_attn3r.cuh): H1 and H2 of the architecture file (one output value of
// the instruction does not depend on the other rows and columns of the tile; a key with p = +0 can have any
// finite value operand). The maximum is a maximum of the same values in another order (a zero maximum can have
// another sign; expf(l - m) and expf(sink - m) do not depend on it).
// A row whose block range does not hold a block of the run (the first and the last block of the run only) keeps
// its accumulator: the instruction result of that row is not taken (no add of zero products).
//
// Launches of one layer application (src/engine/round_attn_v2.cuh):
//   k_v2_logits  CTA = (run, key group, stripe of key tiles). A warp makes the score product of 24 queries x 8 keys
//                (2 A operands in registers, the B operand = 8 keys read from device memory, 4 bytes per lane and
//                load), the BF16 logits (to the scratch) and the maxima of the stripe.
//   k_v2_max     m of each query (maxima of the stripes and the sink).
//   k_v2_bsum    CTA = (run, key group, stripe of blocks): the block sums of expf(l - m).
//   k_v2_sum     S of each query (the block sums in ascending block, then the sink term).
//   k_v2_prob    CTA = (run, key group, stripe of tiles): the logits become the BF16 probabilities, in place.
//   k_v2_values  CTA = (run, key group); a warp has NTW tiles of 8 value dimensions x 24 queries: per block one
//                instruction per (A operand, dimension tile); the A operand is 6 words of the scratch.
// Scratch of a run (inside the scratch rows of its round rows, a.scratch + t0 * H * maxkeys floats), per key
// group v2_group_units() BF16 places: [tile of 8 keys on the absolute grid][query][key of the tile] (the word of
// a lane of the score instruction is the word of the same lane of the A operand of the value instruction), then
// the block sums [query][block] as FP32.
// Conditions (checked by the launch code): H = 3 * KH, head width 128, v2_fits, positions below 2^30, a row of a
// run at position pos0 + j with the keys of the rows of the run in the round buffer and the earlier keys in the
// cache of the stream (slot = position mod cap), scratch 16-byte aligned.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxv2 {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

inline constexpr int kV2Hg = 3;          // heads of a key group
inline constexpr int kV2MaxRows = 8;     // rows of a run
inline constexpr int kV2MaxWarps = 8;    // warps of a CTA of k_v2_logits (a CTA of 16 warps has too few registers per thread)
inline constexpr int kV2Nb = 8;          // k_v2_values_st: blocks of a stage
inline constexpr int kV2ValueWarps = 4;  // k_v2_values_st: warps that make the value product
inline constexpr int kV2LoaderWarps = 8; // k_v2_values_st<PF = 0>: warps that stage the next blocks
inline constexpr int kV2PfLoaderWarps = 4;   // k_v2_values_st<PF = 1>: warps that stage the values of the next blocks
inline constexpr int kV2ProbWarps = 8;   // k_v2_values_st<PF = 1>: warps that make the probabilities of the next blocks
inline constexpr int kV2StThreads = 32 * (kV2ValueWarps + kV2LoaderWarps);                     // PF = 0
// PF = 1: 512 threads (the kernel has 106 registers per thread; a CTA of 640 threads permits 102).
inline constexpr int kV2StPfThreads = 32 * (kV2ValueWarps + kV2PfLoaderWarps + kV2ProbWarps);

// Geometry of a run for one layer application.
struct V2Run {
    int t0, len, nq;    // first round row, rows, queries of a key group (3 * len)
    int pos0, plast;    // positions of the first and the last row
    int lo0;            // first key of the first row
    int blk0, nblk;     // first block of 16 absolute key positions, blocks (the tiles of 8 keys: 2 * nblk)
};
MX_HD constexpr V2Run v2_run_of(int t0, int len, int64_t pos0, int window) {
    V2Run r{};
    r.t0 = t0;
    r.len = len;
    r.nq = len * kV2Hg;
    r.pos0 = static_cast<int>(pos0);
    r.plast = r.pos0 + len - 1;
    r.lo0 = static_cast<int>(mx::key_range(pos0, window).lo);
    r.blk0 = r.lo0 >> 4;
    r.nblk = (r.plast >> 4) - r.blk0 + 1;
    return r;
}
// BF16 places of one key group in the scratch of a run of len rows (a multiple of 8: 16-byte loads).
MX_HD constexpr int64_t v2_group_units(int len, int64_t maxkeys) { return (static_cast<int64_t>(len) * 6 * maxkeys) & ~static_cast<int64_t>(7); }
// FP32 places of the block sums of one query (a multiple of 4).
MX_HD constexpr int64_t v2_bs_stride(int nblk) { return (static_cast<int64_t>(nblk) + 3) & ~static_cast<int64_t>(3); }
// True when the logits and the block sums of a run fit in the scratch of its rows.
MX_HD constexpr bool v2_fits(int nblk, int len, int64_t maxkeys) {
    return static_cast<int64_t>(len) * kV2Hg * (16 * static_cast<int64_t>(nblk) + 2 * v2_bs_stride(nblk)) <= v2_group_units(len, maxkeys);
}
// Row of q, rel, gate, sink, out and of the m and S buffers of query q of key group g.
MX_HD constexpr int64_t v2_rid(const V2Run& r, int q, int H, int g) { return static_cast<int64_t>(r.t0 + q / kV2Hg) * H + g * kV2Hg + q % kV2Hg; }

__device__ __forceinline__ const uint16_t* v2_off(const uint16_t* base, int64_t bytes) {
    return reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(base) + bytes);
}
// 16-byte load and store of scratch and cache places. On the device these places are 16-byte aligned (H = 24:
// the scratch of a row is a multiple of 96 bytes). The host emulation also runs shapes where they are not
// (H = 6 with an odd number of key places), and an aligned vector move faults on x86: it copies the bytes.
#ifdef __CUDACC__
__device__ __forceinline__ uint4 v2_ld16(const uint16_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ void v2_st16(uint16_t* p, const uint4& x) { *reinterpret_cast<uint4*>(p) = x; }
#else
inline uint4 v2_ld16(const uint16_t* p) {
    uint4 x;
    __builtin_memcpy(&x, p, 16);
    return x;
}
inline void v2_st16(uint16_t* p, const uint4& x) { __builtin_memcpy(p, &x, 16); }
#endif
__device__ __forceinline__ uint16_t* v2_scratch(const mxk::AttnArgs& a, const V2Run& r, int g) {
    return reinterpret_cast<uint16_t*>(a.scratch + static_cast<int64_t>(r.t0) * a.H * a.maxkeys) + g * v2_group_units(r.len, a.maxkeys);
}
__device__ __forceinline__ V2Run v2_run_at(const mxk::AttnArgs& a, const int64_t* row_pos, const int32_t* run_t0, const int32_t* run_len, int r) {
    const int t0 = run_t0[r];
    return v2_run_of(t0, run_len[r], row_pos[t0], a.window);
}
// Cache slot of key position j (below 2^30).
__device__ __forceinline__ int v2_slot(int j, int cap) { return j < cap ? j : j % cap; }

// Logits and stripe maxima. Grid (KH * ns, runs): blockIdx.x = stripe * KH + key group; 32 * nw threads
// (nw <= kV2MaxWarps). Unit u = stripe * nw + warp of ns * nw units has the tiles u * T / U .. (u + 1) * T / U - 1.
// The lane (lg, lt) holds the queries lg, lg + 8 (first A operand) and lg + 16 (second A operand) and the keys
// 2 lt, 2 lt + 1 of the tile; it reads the B operand words of key lg.
// segmax: [round rows * H, ns]; a stripe with no key of a query writes -inf.
// ABL (benchmark only, wrong output): 1 = no tensor-core instruction, 2 = no key load.
template <int ABL = 0>
__global__ void k_v2_logits(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len, float* segmax,
                            int ns) {
    __shared__ float smax[kV2MaxWarps][32][3];
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int nw = blockDim.x >> 5;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    const int nq = R.nq, extent = a.extent, cap = static_cast<int>(a.cap);
    const int qi[3] = {lg, lg + 8, lg + 16};
    uint32_t qx[8][4], qy[8][2];
    {
        const uint16_t* qr[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) qr[c] = qi[c] < nq ? a.q + v2_rid(R, qi[c], a.H, g) * 128 : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ka = 16 * s + 2 * lt;
            qx[s][0] = qr[0] ? mxk::ld_pair(qr[0] + ka) : 0u;
            qx[s][1] = qr[1] ? mxk::ld_pair(qr[1] + ka) : 0u;
            qx[s][2] = qr[0] ? mxk::ld_pair(qr[0] + ka + 8) : 0u;
            qx[s][3] = qr[1] ? mxk::ld_pair(qr[1] + ka + 8) : 0u;
            qy[s][0] = qr[2] ? mxk::ld_pair(qr[2] + ka) : 0u;
            qy[s][1] = qr[2] ? mxk::ld_pair(qr[2] + ka + 8) : 0u;
        }
    }
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* const kcache = v2_off(a.kcache, row_off[R.t0]) + g * 128;
    const uint16_t* const run_k = a.kc + (static_cast<int64_t>(R.t0) * a.KH + g) * 128;
    uint16_t* const L = v2_scratch(a, R, g);
    const int ntiles = 2 * R.nblk, U = ns * nw, u = sg * nw + w;
    const int tb = static_cast<int>(static_cast<int64_t>(u) * ntiles / U), te = static_cast<int>(static_cast<int64_t>(u + 1) * ntiles / U);
    const int lo_last = static_cast<int>(mx::key_range(R.plast, a.window).lo);
    const bool two = nq > 16;
    float mxv[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (int ti = tb; ti < te; ++ti) {
        const int j0 = 16 * R.blk0 + 8 * ti;   // first key of the tile
        // A far tile: each key is a cache key of each row of the run and has no relative term.
        const bool far = j0 >= lo_last && R.pos0 - (j0 + 7) >= extent;
        const int jk = j0 + lg;
        const uint16_t* k = nullptr;
        if (jk >= R.lo0 && jk <= R.plast)
            k = jk >= R.pos0 ? run_k + static_cast<int64_t>(jk - R.pos0) * kstride : kcache + static_cast<int64_t>(v2_slot(jk, cap)) * kstride;
        float ax[4] = {0.0f, 0.0f, 0.0f, 0.0f}, ay[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ka = 16 * s + 2 * lt;
            uint32_t b0 = 0u, b1 = 0u;
            if (ABL != 2 && k) {
                b0 = mxk::ld_pair(k + ka);
                b1 = mxk::ld_pair(k + ka + 8);
            }
            if (ABL == 1) {
                ax[0] = ax[0] + static_cast<float>((b0 ^ b1) & 1u);
            } else {
                mxk::mma_bf16(ax, qx[s][0], qx[s][1], qx[s][2], qx[s][3], b0, b1);
                if (two) mxk::mma_bf16(ay, qy[s][0], 0u, qy[s][1], 0u, b0, b1);
            }
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int q = qi[c];
            if (q >= nq) continue;
            const float* const acc = c == 0 ? ax : (c == 1 ? ax + 2 : ay);
            uint32_t word;
            if (far) {
                const uint16_t l0 = mxk::attn2_logit(acc[0], a.scaling, false, static_cast<uint16_t>(0));
                const uint16_t l1 = mxk::attn2_logit(acc[1], a.scaling, false, static_cast<uint16_t>(0));
                mxv[c] = fmaxf(mxv[c], fmaxf(bf16_to_f32(l0), bf16_to_f32(l1)));
                word = static_cast<uint32_t>(l0) | (static_cast<uint32_t>(l1) << 16);
            } else {
                const int pq = R.pos0 + q / kV2Hg;
                const int lq = static_cast<int>(mx::key_range(pq, a.window).lo);
                const uint16_t* const rel = a.rel + v2_rid(R, q, a.H, g) * extent;
                uint32_t l[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int j = j0 + 2 * lt + i;
                    const bool valid = j >= lq && j <= pq;
                    const int dist = pq - j;
                    const bool has = valid && dist < extent;
                    const uint16_t lv = mxk::attn2_logit(acc[i], a.scaling, has, has ? rel[dist] : static_cast<uint16_t>(0));
                    if (valid) mxv[c] = fmaxf(mxv[c], bf16_to_f32(lv));
                    l[i] = lv;
                }
                word = l[0] | (l[1] << 16);
            }
            *reinterpret_cast<uint32_t*>(L + (static_cast<int64_t>(ti) * nq + q) * 8 + 2 * lt) = word;
        }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) smax[w][lane][c] = mxv[c];
    __syncthreads();
    if (tid < nq) {
        const int c = tid >> 3, l0 = (tid & 7) * 4;
        float m = -INFINITY;
        for (int ww = 0; ww < nw; ++ww)
            for (int i = 0; i < 4; ++i) m = fmaxf(m, smax[ww][l0 + i][c]);
        segmax[v2_rid(R, tid, a.H, g) * ns + sg] = m;
    }
}

// m of each query: the maximum of the stripe maxima and the sink. Grid (KH, runs), 32 threads. d_m: [round rows * H].
__global__ void k_v2_max(mxk::AttnArgs a, const int64_t* row_pos, const int32_t* run_t0, const int32_t* run_len, const float* segmax, int ns, float* d_m) {
    const int g = blockIdx.x, q = threadIdx.x;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    if (q >= R.nq) return;
    const int64_t rid = v2_rid(R, q, a.H, g);
    float m = bf16_to_f32(a.sink[rid]);
    for (int s = 0; s < ns; ++s) m = fmaxf(m, segmax[rid * ns + s]);
    d_m[rid] = m;
}

__device__ __forceinline__ float v2_half(uint32_t w, int hi) { return bf16_to_f32(static_cast<uint16_t>(hi ? w >> 16 : w & 0xffffu)); }

// Block sums. Grid (KH * ns, runs), any thread count; stripe s has the blocks s * B / ns .. (s + 1) * B / ns - 1.
// One thread and step = one (block, query).
__global__ void k_v2_bsum(mxk::AttnArgs a, const int64_t* row_pos, const int32_t* run_t0, const int32_t* run_len, const float* d_m, int ns) {
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    const int nq = R.nq;
    const uint16_t* const L = v2_scratch(a, R, g);
    float* const BS = reinterpret_cast<float*>(v2_scratch(a, R, g) + 16 * static_cast<int64_t>(R.nblk) * nq);
    const int64_t stride = v2_bs_stride(R.nblk);
    const int bb = static_cast<int>(static_cast<int64_t>(sg) * R.nblk / ns), be = static_cast<int>(static_cast<int64_t>(sg + 1) * R.nblk / ns);
    const int n = (be - bb) * nq;
    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        const int bi = bb + idx / nq, q = idx % nq;
        const int pq = R.pos0 + q / kV2Hg;
        const int lq = static_cast<int>(mx::key_range(pq, a.window).lo);
        const float m = d_m[v2_rid(R, q, a.H, g)];
        const uint4 x0 = v2_ld16(L + (static_cast<int64_t>(2 * bi) * nq + q) * 8), x1 = v2_ld16(L + (static_cast<int64_t>(2 * bi + 1) * nq + q) * 8);
        const uint32_t wd[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float e[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j = 16 * (R.blk0 + bi) + i;
            e[i] = (j >= lq && j <= pq) ? expf(v2_half(wd[i >> 1], i & 1) - m) : 0.0f;
        }
        BS[q * stride + bi] = mxk::attn2_sum16(e);
    }
}

// S of each query. Grid (KH, runs), 32 threads. d_S: [round rows * H].
__global__ void k_v2_sum(mxk::AttnArgs a, const int64_t* row_pos, const int32_t* run_t0, const int32_t* run_len, const float* d_m, float* d_S) {
    const int g = blockIdx.x, q = threadIdx.x;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    if (q >= R.nq) return;
    const int64_t rid = v2_rid(R, q, a.H, g);
    const int pq = R.pos0 + q / kV2Hg;
    const int fb = (static_cast<int>(mx::key_range(pq, a.window).lo) >> 4) - R.blk0, lb = (pq >> 4) - R.blk0;   // blocks of the row
    const uint16_t* const row =
        v2_scratch(a, R, g) + 16 * static_cast<int64_t>(R.nblk) * R.nq + 2 * static_cast<int64_t>(q) * v2_bs_stride(R.nblk);
    float S = 0.0f;
    for (int b = 0; b < R.nblk; b += 4) {
        const uint4 x = v2_ld16(row + 2 * static_cast<int64_t>(b));
        const float v[4] = {mx::bits_to_f32(x.x), mx::bits_to_f32(x.y), mx::bits_to_f32(x.z), mx::bits_to_f32(x.w)};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (b + i >= fb && b + i <= lb) S = S + v[i];
    }
    const float m = d_m[rid];
    d_S[rid] = S + expf(bf16_to_f32(a.sink[rid]) - m);
}

// Probabilities, in place. Grid (KH * ns, runs), any thread count; one thread and step = one (tile, query).
__global__ void k_v2_prob(mxk::AttnArgs a, const int64_t* row_pos, const int32_t* run_t0, const int32_t* run_len, const float* d_m, const float* d_S, int ns) {
    const int g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    const int nq = R.nq, ntiles = 2 * R.nblk;
    uint16_t* const L = v2_scratch(a, R, g);
    const int tb = static_cast<int>(static_cast<int64_t>(sg) * ntiles / ns), te = static_cast<int>(static_cast<int64_t>(sg + 1) * ntiles / ns);
    const int n = (te - tb) * nq;
    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        const int ti = tb + idx / nq, q = idx % nq;
        const int pq = R.pos0 + q / kV2Hg;
        const int lq = static_cast<int>(mx::key_range(pq, a.window).lo);
        const int64_t rid = v2_rid(R, q, a.H, g);
        const float m = d_m[rid], S = d_S[rid];
        uint16_t* const p = L + (static_cast<int64_t>(ti) * nq + q) * 8;
        const uint4 x = v2_ld16(p);
        const uint32_t wd[4] = {x.x, x.y, x.z, x.w};
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = 16 * R.blk0 + 8 * ti + 2 * i;
            const uint32_t p0 = (j >= lq && j <= pq) ? static_cast<uint32_t>(mxk::attn2_prob(static_cast<uint16_t>(wd[i] & 0xffffu), m, S)) : 0u;
            const uint32_t p1 = (j + 1 >= lq && j + 1 <= pq) ? static_cast<uint32_t>(mxk::attn2_prob(static_cast<uint16_t>(wd[i] >> 16), m, S)) : 0u;
            r[i] = p0 | (p1 << 16);
        }
        v2_st16(p, uint4{r[0], r[1], r[2], r[3]});
    }
}

// Value product and output. Grid (KH, runs); 32 * 16 / NTW threads: warp w has the tiles of 8 dimensions
// NTW w .. NTW w + NTW - 1. The lane (lg, lt) holds the queries lg, lg + 8, lg + 16 (as in k_v2_logits) and
// reads, per block, the probabilities of the keys 2 lt, 2 lt + 1, 2 lt + 8, 2 lt + 9 of the block (A operand)
// and the values of these 4 keys at the dimension 8 nt + lg (B operand).
// ABL (benchmark only, wrong output): 1 = no tensor-core instruction, 2 = no value load.
template <int NTW, int ABL = 0>
__global__ void k_v2_values(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len) {
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    const int nq = R.nq, cap = static_cast<int>(a.cap);
    const int qi[3] = {lg, lg + 8, lg + 16};
    const bool live[3] = {qi[0] < nq, qi[1] < nq, qi[2] < nq};
    const bool two = nq > 16;
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* const vcache = v2_off(a.vcache, row_off[R.t0]) + g * 128;
    const uint16_t* const run_v = a.vc + (static_cast<int64_t>(R.t0) * a.KH + g) * 128;
    const uint16_t* const P = v2_scratch(a, R, g);
    int fbq[3], lbq[3];   // first and last block of each query of the lane (index from the first block of the run)
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int pq = R.pos0 + qi[c] / kV2Hg;
        fbq[c] = (static_cast<int>(mx::key_range(pq, a.window).lo) >> 4) - R.blk0;
        lbq[c] = (pq >> 4) - R.blk0;
    }
    float ox[NTW][4], oy[NTW][4];
#pragma unroll
    for (int nt = 0; nt < NTW; ++nt) ox[nt][0] = ox[nt][1] = ox[nt][2] = ox[nt][3] = oy[nt][0] = oy[nt][1] = oy[nt][2] = oy[nt][3] = 0.0f;
    const int d0 = 8 * NTW * w + lg;   // dimension of the B column of this lane in tile 0 of the warp
    for (int bi = 0; bi < R.nblk; ++bi) {
        const uint16_t* const t0p = P + static_cast<int64_t>(2 * bi) * nq * 8 + 2 * lt;
        const uint16_t* const t1p = t0p + nq * 8;
        const uint32_t a0 = live[0] ? mxk::ld_pair(t0p + qi[0] * 8) : 0u, a1 = live[1] ? mxk::ld_pair(t0p + qi[1] * 8) : 0u;
        const uint32_t a2 = live[0] ? mxk::ld_pair(t1p + qi[0] * 8) : 0u, a3 = live[1] ? mxk::ld_pair(t1p + qi[1] * 8) : 0u;
        const uint32_t y0 = live[2] ? mxk::ld_pair(t0p + qi[2] * 8) : 0u, y2 = live[2] ? mxk::ld_pair(t1p + qi[2] * 8) : 0u;
        const int jb = 16 * (R.blk0 + bi);
        const uint16_t* v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = jb + 2 * lt + (i & 1) + (i >> 1) * 8;
            v[i] = nullptr;
            if (j >= R.lo0 && j <= R.plast)
                v[i] = j >= R.pos0 ? run_v + static_cast<int64_t>(j - R.pos0) * kstride : vcache + static_cast<int64_t>(v2_slot(j, cap)) * kstride;
        }
        const bool edge = bi == 0 || bi == R.nblk - 1;
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
            const int d = d0 + 8 * nt;
            uint32_t b0 = 0u, b1 = 0u;
            if (ABL != 2) {
                b0 = (v[0] ? static_cast<uint32_t>(v[0][d]) : 0u) | ((v[1] ? static_cast<uint32_t>(v[1][d]) : 0u) << 16);
                b1 = (v[2] ? static_cast<uint32_t>(v[2][d]) : 0u) | ((v[3] ? static_cast<uint32_t>(v[3][d]) : 0u) << 16);
            }
            if (ABL == 1) {
                ox[nt][0] = ox[nt][0] + static_cast<float>((b0 ^ b1 ^ a0 ^ a1 ^ a2 ^ a3 ^ y0 ^ y2) & 1u);
            } else if (!edge) {
                mxk::mma_bf16(ox[nt], a0, a1, a2, a3, b0, b1);
                if (two) mxk::mma_bf16(oy[nt], y0, 0u, y2, 0u, b0, b1);
            } else {
                // The first or the last block of the run: a row keeps its accumulator when the block is not a block of the row.
                float tx[4] = {ox[nt][0], ox[nt][1], ox[nt][2], ox[nt][3]}, ty[4] = {oy[nt][0], oy[nt][1], oy[nt][2], oy[nt][3]};
                mxk::mma_bf16(tx, a0, a1, a2, a3, b0, b1);
                if (two) mxk::mma_bf16(ty, y0, 0u, y2, 0u, b0, b1);
                if (bi >= fbq[0] && bi <= lbq[0]) {
                    ox[nt][0] = tx[0];
                    ox[nt][1] = tx[1];
                }
                if (bi >= fbq[1] && bi <= lbq[1]) {
                    ox[nt][2] = tx[2];
                    ox[nt][3] = tx[3];
                }
                if (two && bi >= fbq[2] && bi <= lbq[2]) {
                    oy[nt][0] = ty[0];
                    oy[nt][1] = ty[1];
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (!live[c]) continue;
        const int64_t rid = v2_rid(R, qi[c], a.H, g);
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
            const float* const o = c == 0 ? ox[nt] : (c == 1 ? ox[nt] + 2 : oy[nt]);
            const int d = 8 * (NTW * w + nt) + 2 * lt;
            const uint32_t gw = mxk::ld_pair(a.gate + rid * 128 + d);
            const uint32_t r0 = mxk::attn2_out(o[0], static_cast<uint16_t>(gw & 0xffffu));
            const uint32_t r1 = mxk::attn2_out(o[1], static_cast<uint16_t>(gw >> 16));
            *reinterpret_cast<uint32_t*>(a.out + rid * 128 + d) = r0 | (r1 << 16);
        }
    }
}

// Value product and output with staged operands. Grid (KH, runs), kV2StThreads threads.
// Why (measured, docs/idea-log-D5.md): in k_v2_values a warp waits for each of its 22 loads of a block (2 bytes
// per lane from device memory); the launch was at 424 GB/s. Here the loader warps read the values with 16-byte
// loads (each loaded byte is used) and put the next stage of kV2Nb blocks into shared memory in the layout of the
// B operand ([block][dimension][pair of keys], as kernels/fast_nodes_attn3r.cuh), and the probabilities in the
// layout of the A operand, while the value warps (4 tiles of 8 dimensions each, lanes as in k_v2_values) make
// the instructions of the present stage. Two buffers, one barrier per stage.
// PF 0: the scratch holds the probabilities (k_v2_prob ran); kV2StThreads threads; d_m and d_S are not read.
// PF 1: the scratch holds the logits (no k_v2_prob launch): kV2ProbWarps more warps make the probabilities of
//       the next stage (one or two (tile, query) = 8 or 16 keys per thread and stage) with m and S from d_m and d_S;
//       kV2StPfThreads threads. The scratch is not written.
// ABL (benchmark only, wrong output): 1 = no tensor-core instruction, 2 = no value load.
template <int PF, int ABL = 0>
__global__ void k_v2_values_st(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* run_t0, const int32_t* run_len,
                               const float* d_m, const float* d_S) {
    constexpr int NB = kV2Nb, VW = kV2ValueWarps, NTW = 16 / VW, NL = 32 * (PF ? kV2PfLoaderWarps : kV2LoaderWarps), NP = PF ? 32 * kV2ProbWarps : NL;
    constexpr int kVItems = NB * 128, kPItems = 2 * NB * 24;
    constexpr int kVR = (kVItems + NL - 1) / NL, kPR = (kPItems + NP - 1) / NP;
    __shared__ __align__(16) uint32_t Vt[2][NB][128][8];
    __shared__ __align__(16) uint32_t Pa[2][2 * NB][24][4];
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const V2Run R = v2_run_at(a, row_pos, run_t0, run_len, blockIdx.y);
    const int nq = R.nq, cap = static_cast<int>(a.cap);
    const bool worker = tid < 32 * VW;
    const bool loader = !worker && tid < 32 * VW + NL;   // stages the values
    const bool prober = PF ? !worker && !loader : loader;   // stages the probabilities
    const int li = tid - 32 * VW, pi = PF ? li - NL : li;
    const int qi[3] = {lg, lg + 8, lg + 16};
    const bool two = nq > 16;
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* const vcache = v2_off(a.vcache, row_off[R.t0]) + g * 128;
    const uint16_t* const run_v = a.vc + (static_cast<int64_t>(R.t0) * a.KH + g) * 128;
    const uint16_t* const P = v2_scratch(a, R, g);
    const int nst = (R.nblk + NB - 1) / NB;
    // The probabilities of the stage s to buffer buf.
    auto stage_p = [&](int s, int buf) {
        uint4 px[kPR];
#pragma unroll
        for (int r = 0; r < kPR; ++r) {
            const int it = pi + r * NP;
            px[r] = uint4{0u, 0u, 0u, 0u};
            if (it < kPItems) {
                const int ti = 2 * s * NB + it / 24, q = it % 24;
                if (q < nq && ti < 2 * R.nblk) {
                    px[r] = v2_ld16(P + (static_cast<int64_t>(ti) * nq + q) * 8);
                    if (PF) {
                        const int pq = R.pos0 + q / kV2Hg;
                        const int lq = static_cast<int>(mx::key_range(pq, a.window).lo);
                        const int64_t rid = v2_rid(R, q, a.H, g);
                        const float m = d_m[rid], S = d_S[rid];
                        const uint32_t wd[4] = {px[r].x, px[r].y, px[r].z, px[r].w};
                        uint32_t o[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int j = 16 * R.blk0 + 8 * ti + 2 * i;
                            const uint32_t p0 = (j >= lq && j <= pq) ? static_cast<uint32_t>(mxk::attn2_prob(static_cast<uint16_t>(wd[i] & 0xffffu), m, S)) : 0u;
                            const uint32_t p1 =
                                (j + 1 >= lq && j + 1 <= pq) ? static_cast<uint32_t>(mxk::attn2_prob(static_cast<uint16_t>(wd[i] >> 16), m, S)) : 0u;
                            o[i] = p0 | (p1 << 16);
                        }
                        px[r] = uint4{o[0], o[1], o[2], o[3]};
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kPR; ++r) {
            const int it = pi + r * NP;
            if (it < kPItems) *reinterpret_cast<uint4*>(&Pa[buf][it / 24][it % 24][0]) = px[r];
        }
    };
    // The values of the stage s to buffer buf.
    auto stage = [&](int s, int buf) {
        uint4 vx[kVR], vy[kVR];
#pragma unroll
        for (int r = 0; r < kVR; ++r) {
            const int it = li + r * NL;
            vx[r] = vy[r] = uint4{0u, 0u, 0u, 0u};
            if (it < kVItems && ABL != 2) {
                const int blk = it >> 7, kp = it & 7, db = (it >> 3) & 15;
                const int j0 = 16 * (R.blk0 + s * NB + blk) + 2 * kp;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = j0 + e;
                    if (j >= R.lo0 && j <= R.plast) {
                        const uint16_t* const row = j >= R.pos0 ? run_v + static_cast<int64_t>(j - R.pos0) * kstride
                                                                : vcache + static_cast<int64_t>(v2_slot(j, cap)) * kstride;
                        if (e == 0) vx[r] = v2_ld16(row + db * 8);
                        else vy[r] = v2_ld16(row + db * 8);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kVR; ++r) {
            const int it = li + r * NL;
            if (it < kVItems) {
                const int blk = it >> 7, kp = it & 7, db = (it >> 3) & 15;
                const uint32_t xw[4] = {vx[r].x, vx[r].y, vx[r].z, vx[r].w}, yw[4] = {vy[r].x, vy[r].y, vy[r].z, vy[r].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Vt[buf][blk][8 * db + 2 * i][kp] = (xw[i] & 0xffffu) | (yw[i] << 16);
                    Vt[buf][blk][8 * db + 2 * i + 1][kp] = (xw[i] >> 16) | (yw[i] & 0xffff0000u);
                }
            }
        }
    };
    int fbq[3], lbq[3];   // first and last block of each query of the lane (index from the first block of the run)
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const int pq = R.pos0 + qi[c] / kV2Hg;
        fbq[c] = (static_cast<int>(mx::key_range(pq, a.window).lo) >> 4) - R.blk0;
        lbq[c] = (pq >> 4) - R.blk0;
    }
    float ox[NTW][4], oy[NTW][4];
#pragma unroll
    for (int nt = 0; nt < NTW; ++nt) ox[nt][0] = ox[nt][1] = ox[nt][2] = ox[nt][3] = oy[nt][0] = oy[nt][1] = oy[nt][2] = oy[nt][3] = 0.0f;
    const int d0 = worker ? 8 * NTW * w + lg : 0;   // dimension of the B column of this lane in tile 0 of the warp
    if (loader) stage(0, 0);
    if (prober) stage_p(0, 0);
    __syncthreads();
    for (int s = 0; s < nst; ++s) {
        if (!worker) {
            if (s + 1 < nst) {
                if (loader) stage(s + 1, (s + 1) & 1);
                if (prober) stage_p(s + 1, (s + 1) & 1);
            }
        } else {
            const int buf = s & 1;
            const int nb = R.nblk - s * NB < NB ? R.nblk - s * NB : NB;
            for (int blk = 0; blk < nb; ++blk) {
                const int bi = s * NB + blk;
                const uint32_t a0 = Pa[buf][2 * blk][qi[0]][lt], a1 = Pa[buf][2 * blk][qi[1]][lt];
                const uint32_t a2 = Pa[buf][2 * blk + 1][qi[0]][lt], a3 = Pa[buf][2 * blk + 1][qi[1]][lt];
                const uint32_t y0 = Pa[buf][2 * blk][qi[2]][lt], y2 = Pa[buf][2 * blk + 1][qi[2]][lt];
                const bool edge = bi == 0 || bi == R.nblk - 1;
#pragma unroll
                for (int nt = 0; nt < NTW; ++nt) {
                    const uint32_t b0 = Vt[buf][blk][d0 + 8 * nt][lt], b1 = Vt[buf][blk][d0 + 8 * nt][lt + 4];
                    if (ABL == 1) {
                        ox[nt][0] = ox[nt][0] + static_cast<float>((b0 ^ b1 ^ a0 ^ a1 ^ a2 ^ a3 ^ y0 ^ y2) & 1u);
                    } else if (!edge) {
                        mxk::mma_bf16(ox[nt], a0, a1, a2, a3, b0, b1);
                        if (two) mxk::mma_bf16(oy[nt], y0, 0u, y2, 0u, b0, b1);
                    } else {
                        // The first or the last block of the run: a row keeps its accumulator when the block is not a block of the row.
                        float tx[4] = {ox[nt][0], ox[nt][1], ox[nt][2], ox[nt][3]}, ty[4] = {oy[nt][0], oy[nt][1], oy[nt][2], oy[nt][3]};
                        mxk::mma_bf16(tx, a0, a1, a2, a3, b0, b1);
                        if (two) mxk::mma_bf16(ty, y0, 0u, y2, 0u, b0, b1);
                        if (bi >= fbq[0] && bi <= lbq[0]) {
                            ox[nt][0] = tx[0];
                            ox[nt][1] = tx[1];
                        }
                        if (bi >= fbq[1] && bi <= lbq[1]) {
                            ox[nt][2] = tx[2];
                            ox[nt][3] = tx[3];
                        }
                        if (two && bi >= fbq[2] && bi <= lbq[2]) {
                            oy[nt][0] = ty[0];
                            oy[nt][1] = ty[1];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!worker) return;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (qi[c] >= nq) continue;
        const int64_t rid = v2_rid(R, qi[c], a.H, g);
#pragma unroll
        for (int nt = 0; nt < NTW; ++nt) {
            const float* const o = c == 0 ? ox[nt] : (c == 1 ? ox[nt] + 2 : oy[nt]);
            const int d = 8 * (NTW * w + nt) + 2 * lt;
            const uint32_t gw = mxk::ld_pair(a.gate + rid * 128 + d);
            const uint32_t r0 = mxk::attn2_out(o[0], static_cast<uint16_t>(gw & 0xffffu));
            const uint32_t r1 = mxk::attn2_out(o[1], static_cast<uint16_t>(gw >> 16));
            *reinterpret_cast<uint32_t*>(a.out + rid * 128 + d) = r0 | (r1 << 16);
        }
    }
}

}  // namespace mxv2
