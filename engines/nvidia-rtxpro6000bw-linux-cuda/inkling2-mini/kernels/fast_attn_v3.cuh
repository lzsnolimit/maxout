// Far-key kernel for definition 3 of the attention numerics (node A3; docs/ARCHITECTURE.md section 4.2,
// docs/idea-log-A3.md). It makes the blocks of the far keys 0 .. nfar - 1 of a prefill chunk of a global layer in
// ONE pass and gives the state (m, l, the 128 value accumulators) of each (row, head) to the kernel that makes
// the other keys (mxk::k_attn_v3 with mxk::Attn3Start). The state has the bits that mxk::k_attn_v3 makes for the
// same blocks.
//
// Structure: the far kernel of version 2 (kernels/fast_nodes_attn4.cuh, sweep 3) with the block step of
// definition 3 in place of the arithmetic of version 2: one CTA = (KV group, 16 RT rows), 3 RT warps (head x tile
// of 16 rows); the keys and values of the NEXT stage go from device memory into registers before the products of
// the present stage start; the query operand is in shared memory. The far keys have no relative term and are in
// the key range of each row, so there is no test per key.
//
// The statements of one (row, head) and block, in the order of mxk::attn3_block:
//   s_j = dot_j * scaling                          (the dots: one chain of 8 instructions per key tile, from 0)
//   mb  = the maximum of the 16 s_j                (a maximum has no order; a zero maximum can have another
//                                                   sign than in the reference kernel: expf(s - m), expf(m - mb)
//                                                   and m + logf(l) do not depend on the sign of a zero m)
//   if mb > m: alpha = expf(m - mb); l = l * alpha; each accumulator = accumulator * alpha; m = mb
//   e_j = expf(s_j - m);  l = l + sum16 (the tree order of mxk::attn3_sum16: lane lt has the places 2 lt,
//         2 lt + 1, 8 + 2 lt, 8 + 2 lt + 1 of a row; the 4 lanes of a row add their part sums as a tree)
//   p_j = bf16(e_j);  one value instruction per tile of 8 dimensions with the accumulator as the input
// The rounding of e uses mxn::a4_rne (no NaN test) when the 8 values of the lane are not a NaN; else mx::f32_to_bf16.
//
// Conditions (checked by the launch code): global layer (window 0), H = 3 KH, head width 128,
// mx::attn_v3_far_ok, 16-byte addresses of the cache.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/attn_v3.hpp"
#include "kernels/attn_v3.cuh"
#include "kernels/fast_nodes_attn4.cuh"

namespace mxn {

// The block step for the two rows of a lane. acc[tile][2 * row + key]: the dots of the two key tiles of the
// block. m, l: the state of the two rows. o[nt][2 * row + e]: the value accumulators of the lane. pa: the A
// operand of the value instruction of the block. Each lane of the warp must call this function (lane exchange).
// no_scale (measurement only, wrong output): the accumulators are never multiplied by alpha.
__device__ __forceinline__ void a6_block(const float (*acc)[4], float scaling, float* m, float* l, float (*o)[4], float* xs, int lane, uint32_t* pa,
                                          bool no_scale) {
    float s[2][4], mb[2];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        s[0][v] = acc[0][v] * scaling;
        s[1][v] = acc[1][v] * scaling;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float t = fmaxf(fmaxf(s[0][2 * i], s[0][2 * i + 1]), fmaxf(s[1][2 * i], s[1][2 * i + 1]));
        t = fmaxf(t, a3r_xchg(t, 1, xs, lane));
        t = fmaxf(t, a3r_xchg(t, 2, xs, lane));
        mb[i] = t;
    }
    if (mb[0] > m[0] || mb[1] > m[1]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!(mb[i] > m[i])) continue;
            const float alpha = expf(m[i] - mb[i]);
            l[i] = l[i] * alpha;
            m[i] = mb[i];
            if (no_scale) continue;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][2 * i] = o[nt][2 * i] * alpha;
                o[nt][2 * i + 1] = o[nt][2 * i + 1] * alpha;
            }
        }
    }
    float e[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            e[half][2 * i] = expf(s[half][2 * i] - m[i]);
            e[half][2 * i + 1] = expf(s[half][2 * i + 1] - m[i]);
        }
        float u = (e[0][2 * i] + e[0][2 * i + 1]) + (e[1][2 * i] + e[1][2 * i + 1]);   // u_lt of mxk::attn3_sum16
        u = u + a3r_xchg(u, 1, xs, lane);
        u = u + a3r_xchg(u, 2, xs, lane);
        l[i] = l[i] + u;
    }
    // One NaN test for the 8 values of the lane: a sum of values >= 0 is a NaN only when one of them is a NaN.
    const float chk = ((e[0][0] + e[0][1]) + (e[0][2] + e[0][3])) + ((e[1][0] + e[1][1]) + (e[1][2] + e[1][3]));
    const bool plain = chk == chk;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t pr[4];
#pragma unroll
        for (int v = 0; v < 4; ++v)
            pr[v] = plain ? a4_rne(mx::f32_to_bits(e[half][v])) >> 16 : static_cast<uint32_t>(mx::f32_to_bf16(e[half][v]));
        pa[2 * half] = pr[0] | (pr[1] << 16);
        pa[2 * half + 1] = pr[2] | (pr[3] << 16);
    }
}

// Grid (KH, mx::attn4_blocks(rows, RT)); 96 RT threads; dynamic shared memory mx::attn4_smem(3, RT, NBK).
// NBK: blocks of 16 keys of one stage (p.nfar is a multiple of 16 NBK). The arguments are those of the far
// kernels of version 2: p.ms[2 r] = m and p.ms[2 r + 1] = l of row r = chunk row * H + head after the far keys,
// p.oacc[r][128] = its value accumulators. p.abl (measurement only, wrong output): bit 1 = no score
// instructions, bit 2 = no block step, bit 4 = no value instructions, bit 8 = no loads, bit 16 = no rescale.
template <int RT, int NBK>
__global__ void __launch_bounds__(96 * RT, RT >= 6 ? 1 : (RT >= 3 ? 2 : 3)) k_fast_attn_v3f(FastAttn4Args p) {
    constexpr int NW = 3 * RT, NTHR = 32 * NW, KS = 16 * NBK;
    constexpr int NJK = NBK * 128;                       // key jobs of one stage
    constexpr int NJ = 2 * NJK;                          // and its value jobs
    constexpr int JPT = (NJ + NTHR - 1) / NTHR;          // jobs of one thread
    constexpr int QB = NW * 4096, KB = NBK * 4096;
#ifdef __CUDACC__
    extern __shared__ __align__(16) unsigned char a6_smem[];
    float* const xs = nullptr;
#else
    alignas(16) static unsigned char a6_smem[QB + 2 * KB];
    static float xb[NW][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    uint4* const Qs = reinterpret_cast<uint4*>(a6_smem);                  // [warp][step][lane]: the 4 A words
    uint64_t* const Ks = reinterpret_cast<uint64_t*>(a6_smem + QB);       // [tile][step][lane]
    uint32_t* const Vs = reinterpret_cast<uint32_t*>(a6_smem + QB + KB);  // [block][pair of column tiles][lane][4]
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int row0 = (static_cast<int>(blockIdx.y) * RT + w / 3) * 16;   // first chunk row of the tile of this warp
    const bool wlive = row0 < p.rows;
    const bool no_dot = (p.abl & 1) != 0, no_elem = (p.abl & 2) != 0, no_val = (p.abl & 4) != 0, no_load = (p.abl & 8) != 0, no_scale = (p.abl & 16) != 0;
    // The two rows of the lane: rows lg and lg + 8 of the tile. A row outside the chunk is dead: zero query
    // operand, no store (H1: its values do not change the other rows).
    bool rlive[2];
    int64_t rid[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = row0 + lg + 8 * i;
        rlive[i] = r < p.rows;
        rid[i] = static_cast<int64_t>(rlive[i] ? r : (wlive ? row0 : 0)) * a.H + g * kAttnGroupHeads + w % 3;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int ka = 16 * s + 2 * lt;
        uint4 q{0u, 0u, 0u, 0u};
        if (rlive[0]) {
            q.x = mxk::ld_pair(a.q + rid[0] * 128 + ka);
            q.z = mxk::ld_pair(a.q + rid[0] * 128 + ka + 8);
        }
        if (rlive[1]) {
            q.y = mxk::ld_pair(a.q + rid[1] * 128 + ka);
            q.w = mxk::ld_pair(a.q + rid[1] * 128 + ka + 8);
        }
        Qs[(w * 8 + s) * 32 + lane] = q;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const uint4* const qs = Qs + w * 256 + lane;
    const int nst = p.nfar / KS;
    uint4 jx[JPT], jy[JPT];

// Loads the jobs of this thread for the stage at key st into registers.
#define MX_A6_LOAD(st)                                                                   \
    do {                                                                                 \
        _Pragma("unroll") for (int it = 0; it < JPT; ++it) {                             \
            const int jb = tid + it * NTHR;                                              \
            jx[it] = jy[it] = uint4{0u, 0u, 0u, 0u};                                     \
            if (jb < NJ && !no_load) a4_job_load(a, g, (st), jb, NJK, jx[it], jy[it]);   \
        }                                                                                \
    } while (0)
// Puts the loaded jobs into the stage in shared memory.
#define MX_A6_STORE()                                                                    \
    do {                                                                                 \
        _Pragma("unroll") for (int it = 0; it < JPT; ++it) {                             \
            const int jb = tid + it * NTHR;                                              \
            if (jb < NJ) a4_job_store(jb, NJK, jx[it], jy[it], Ks, Vs);                  \
        }                                                                                \
    } while (0)

    MX_A6_LOAD(0);
    MX_A6_STORE();
    __syncthreads();
    float o[16][4];   // the value accumulators of the lane
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    for (int st = 0; st < nst; ++st) {
        const bool more = st + 1 < nst;
        if (more) MX_A6_LOAD((st + 1) * KS);
        if (wlive) {
#pragma unroll
            for (int b0 = 0; b0 < NBK; ++b0) {
                float acc[2][4];
                a4_dots<2>(acc, qs, Ks + (2 * b0) * 256 + lane, !no_dot);
                uint32_t pa[4];
                if (no_elem) {
                    pa[0] = mx::f32_to_bits(acc[0][0]);
                    pa[1] = mx::f32_to_bits(acc[0][2]);
                    pa[2] = mx::f32_to_bits(acc[1][1]);
                    pa[3] = mx::f32_to_bits(acc[1][3]);
                } else {
                    a6_block(acc, a.scaling, m, l, o, xs, lane, pa, no_scale);
                }
                if (!no_val) {
                    const uint4* const vb = reinterpret_cast<const uint4*>(Vs) + b0 * 256 + lane;
#pragma unroll
                    for (int n2 = 0; n2 < 8; ++n2) {
                        const uint4 v = vb[32 * n2];
                        mxk::mma_bf16(o[2 * n2], pa[0], pa[1], pa[2], pa[3], v.x, v.y);
                        mxk::mma_bf16(o[2 * n2 + 1], pa[0], pa[1], pa[2], pa[3], v.z, v.w);
                    }
                } else {
                    o[0][0] += static_cast<float>(pa[0] ^ pa[1] ^ pa[2] ^ pa[3]);
                }
            }
        }
        __syncthreads();
        if (more) MX_A6_STORE();
        __syncthreads();
    }
#undef MX_A6_LOAD
#undef MX_A6_STORE
    if (!wlive) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!rlive[i]) continue;
        if (lt == 0) {
            p.ms[2 * rid[i]] = m[i];
            p.ms[2 * rid[i] + 1] = l[i];
        }
        float* const od = p.oacc + rid[i] * 128 + 2 * lt;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            od[8 * nt] = o[nt][2 * i];
            od[8 * nt + 1] = o[nt][2 * i + 1];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tile kernel for definition 3: the keys that the far kernel does not make (the near keys of a global layer), or
// all keys (a local layer; a global layer with no far part). It gives the bits of mxk::k_attn_v3 for each output
// value. One CTA = (KV group, tile of 16 chunk rows), 3 warps (one per head of the group). The CTA walks the
// blocks of 16 absolute key positions from the block of the first key of its first row to the block of the
// position of its last row. Per block: two chains of 8 score instructions (keys read from device memory, 4 bytes
// per lane and load), the block step of each row with its key range and its relative term, 16 value instructions.
// A row whose block range does not hold the block keeps its state and its accumulators: the instruction result
// of that row is not taken (no add of zero products), as in the reference kernel, which does not make this block.
//
// The arguments are those of the far kernel: p.nfar = the first key of this launch (a multiple of 16; each row
// has each key below it in its key range), with the state of the rows in p.ms and p.oacc; p.nfar = 0: no state.
// p.abl (measurement only, wrong output): bit 1 = no score instructions, bit 4 = no value instructions. Bit 32
// (test only): no output; the state of each row after its last block goes to p.ms and p.oacc (the layout of
// the far kernel), so that a test can compare the FP32 values.
// Grid (KH, mx::attn_v3_tiles(rows)); 96 threads. Conditions (launch code): H = 3 KH, mx::attn_v3_tile_ok.
__device__ __forceinline__ void a7_block(const float (*acc)[4], const mxk::AttnArgs& a, int j0, const int* rpos, const int* rk0, const int64_t* rid,
                                          float* m, float* l, float (*o)[4], float* xs, int lane, uint32_t* pa) {
    const int lt = lane & 3;
    float s[2][4], e[2][4], mb[2];
    bool valid[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float t = -INFINITY;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int j = j0 + 8 * half + 2 * lt + c, dist = rpos[i] - j;
                const bool ok = j >= rk0[i] && dist >= 0;
                float x = acc[half][2 * i + c] * a.scaling;
                if (ok && dist < a.extent) x = x + mx::bf16_to_f32(a.rel[rid[i] * a.extent + dist]);
                valid[half][2 * i + c] = ok;
                s[half][2 * i + c] = x;
                if (ok) t = fmaxf(t, x);
            }
        }
        t = fmaxf(t, a3r_xchg(t, 1, xs, lane));
        t = fmaxf(t, a3r_xchg(t, 2, xs, lane));
        mb[i] = t;
    }
    if (mb[0] > m[0] || mb[1] > m[1]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!(mb[i] > m[i])) continue;
            const float alpha = expf(m[i] - mb[i]);
            l[i] = l[i] * alpha;
            m[i] = mb[i];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][2 * i] = o[nt][2 * i] * alpha;
                o[nt][2 * i + 1] = o[nt][2 * i + 1] * alpha;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            e[half][2 * i] = valid[half][2 * i] ? expf(s[half][2 * i] - m[i]) : 0.0f;
            e[half][2 * i + 1] = valid[half][2 * i + 1] ? expf(s[half][2 * i + 1] - m[i]) : 0.0f;
        }
        float u = (e[0][2 * i] + e[0][2 * i + 1]) + (e[1][2 * i] + e[1][2 * i + 1]);   // u_lt of mxk::attn3_sum16
        u = u + a3r_xchg(u, 1, xs, lane);
        u = u + a3r_xchg(u, 2, xs, lane);
        // A row with no key in this block: u = +0 and l is not changed (the reference kernel has no statement here).
        if (j0 + 15 >= rk0[i] && j0 <= rpos[i]) l[i] = l[i] + u;
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t pr[4];
#pragma unroll
        for (int v = 0; v < 4; ++v) pr[v] = static_cast<uint32_t>(mx::f32_to_bf16(e[half][v]));
        pa[2 * half] = pr[0] | (pr[1] << 16);
        pa[2 * half + 1] = pr[2] | (pr[3] << 16);
    }
}

__global__ void __launch_bounds__(96, 4) k_fast_attn_v3t(FastAttn4Args p) {
    __shared__ __align__(16) uint4 Qs[3 * 8 * 32];   // [warp][step][lane]: the 4 A words of the score instruction
#ifdef __CUDACC__
    float* const xs = nullptr;
#else
    static float xb[3][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int pos0 = static_cast<int>(a.pos0), cap = static_cast<int>(a.cap), first = p.nfar;
    const bool no_dot = (p.abl & 1) != 0, no_val = (p.abl & 4) != 0;
    // The two rows of the lane: rows lg and lg + 8 of the tile. A row outside the chunk is dead: zero query
    // operand, the key range of the first row of the tile, no store (H1: its values do not change the other rows).
    bool rlive[2];
    int64_t rid[2];
    int rpos[2], rk0[2];   // position; first key of the row in this launch
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = row0 + lg + 8 * i;
        rlive[i] = r < p.rows;
        const int rr = rlive[i] ? r : row0;
        rid[i] = static_cast<int64_t>(rr) * a.H + g * kAttnGroupHeads + w;
        rpos[i] = pos0 + rr;
        const int lo = static_cast<int>(mx::key_range(rpos[i], a.window).lo);
        rk0[i] = lo > first ? lo : first;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int ka = 16 * s + 2 * lt;
        uint4 q{0u, 0u, 0u, 0u};
        if (rlive[0]) {
            q.x = mxk::ld_pair(a.q + rid[0] * 128 + ka);
            q.z = mxk::ld_pair(a.q + rid[0] * 128 + ka + 8);
        }
        if (rlive[1]) {
            q.y = mxk::ld_pair(a.q + rid[1] * 128 + ka);
            q.w = mxk::ld_pair(a.q + rid[1] * 128 + ka + 8);
        }
        Qs[(w * 8 + s) * 32 + lane] = q;   // read by this lane only: no barrier
    }
    const uint4* const qs = Qs + w * 256 + lane;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    if (first > 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!rlive[i]) continue;
            m[i] = p.ms[2 * rid[i]];
            l[i] = p.ms[2 * rid[i] + 1];
            const float* const od = p.oacc + rid[i] * 128 + 2 * lt;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][2 * i] = od[8 * nt];
                o[nt][2 * i + 1] = od[8 * nt + 1];
            }
        }
    }
    // The keys of the tile: from the first key of its first row to the position of its last row.
    const int last_row = row0 + 15 < p.rows - 1 ? row0 + 15 : p.rows - 1;
    const int lo_t = static_cast<int>(mx::key_range(pos0 + row0, a.window).lo);
    const int jmin = lo_t > first ? lo_t : first, jmax = pos0 + last_row;
    for (int j0 = jmin / 16 * 16; j0 <= jmax; j0 += 16) {
        float acc[2][4];
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            acc[tile][0] = acc[tile][1] = acc[tile][2] = acc[tile][3] = 0.0f;
            const int jk = j0 + 8 * tile + lg;   // key of the B column of this lane
            const uint16_t* k = nullptr;
            if (jk >= jmin && jk <= jmax)
                k = jk >= pos0 ? a.kc + (static_cast<int64_t>(jk - pos0) * a.KH + g) * 128
                               : a.kcache + (static_cast<int64_t>(jk < cap ? jk : jk % cap) * a.KH + g) * 128;
            if (no_dot) continue;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint4 q = qs[32 * s];
                const uint32_t b0 = k ? mxk::ld_pair(k + 16 * s + 2 * lt) : 0u;
                const uint32_t b1 = k ? mxk::ld_pair(k + 16 * s + 2 * lt + 8) : 0u;
                mxk::mma_bf16(acc[tile], q.x, q.y, q.z, q.w, b0, b1);
            }
        }
        uint32_t pa[4];
        a7_block(acc, a, j0, rpos, rk0, rid, m, l, o, xs, lane, pa);
        if (no_val) {
            o[0][0] += static_cast<float>(pa[0] ^ pa[1] ^ pa[2] ^ pa[3]);
            continue;
        }
        const uint16_t* v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = j0 + 2 * lt + (i & 1) + (i >> 1) * 8;
            v[i] = nullptr;
            if (j >= jmin && j <= jmax)
                v[i] = j >= pos0 ? a.vc + (static_cast<int64_t>(j - pos0) * a.KH + g) * 128
                                 : a.vcache + (static_cast<int64_t>(j < cap ? j : j % cap) * a.KH + g) * 128;
        }
        const bool in0 = j0 + 15 >= rk0[0] && j0 <= rpos[0], in1 = j0 + 15 >= rk0[1] && j0 <= rpos[1];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = 8 * nt + lg;
            const uint32_t b0 = (v[0] ? static_cast<uint32_t>(v[0][d]) : 0u) | ((v[1] ? static_cast<uint32_t>(v[1][d]) : 0u) << 16);
            const uint32_t b1 = (v[2] ? static_cast<uint32_t>(v[2][d]) : 0u) | ((v[3] ? static_cast<uint32_t>(v[3][d]) : 0u) << 16);
            float c[4] = {o[nt][0], o[nt][1], o[nt][2], o[nt][3]};
            mxk::mma_bf16(c, pa[0], pa[1], pa[2], pa[3], b0, b1);
            if (in0) {
                o[nt][0] = c[0];
                o[nt][1] = c[1];
            }
            if (in1) {
                o[nt][2] = c[2];
                o[nt][3] = c[3];
            }
        }
    }
    if ((p.abl & 32) != 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!rlive[i]) continue;
            if (lt == 0) {
                p.ms[2 * rid[i]] = m[i];
                p.ms[2 * rid[i] + 1] = l[i];
            }
            float* const od = p.oacc + rid[i] * 128 + 2 * lt;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                od[8 * nt] = o[nt][2 * i];
                od[8 * nt + 1] = o[nt][2 * i + 1];
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!rlive[i]) continue;
        const uint16_t sink = a.sink[rid[i]];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int d = 8 * nt + 2 * lt + c;
                a.out[rid[i] * 128 + d] = mxk::attn3_out(o[nt][2 * i + c], l[i], m[i], a.gate[rid[i] * 128 + d], sink);
            }
        }
    }
}

}  // namespace mxn
