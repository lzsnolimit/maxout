// Near-key attention kernel for version 2 of the attention numerics (node N7): k_fast_attn3r
// (kernels/fast_nodes_attn3r.cuh) as three launches that start at the key p.nfar and go on from the per-row state
// of the far kernels (kernels/fast_nodes_attn4.cuh; the launch order is in the head of that file).
// The statements of one output value and their order are those of k_fast_attn3r; this file changes only
//   - the first key of a CTA: max(first key of its rows, p.nfar) (p.nfar is a multiple of the stage of 32 keys);
//   - the start values: the maximum of the raw dots (part 1), the sum S (part 2) and the value accumulators
//     (part 3) come from the far kernels in place of -infinity, 0 and 0;
//   - the parts: one sweep per launch;
//   - the blocks with no relative term use the arithmetic helpers a4_sum and a4_probs of the far kernels.
// With p.nfar = 0 and start values -infinity, 0, 0 the three launches give the bits of k_fast_attn3r<0>.
// Conditions: those of k_fast_attn3r, and 16-byte loads of p.oacc are not used (4-byte loads).
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "engine/fast_nodes_attn4.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
#include "kernels/fast_nodes_attn4.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxn {

// Grid (KH, mx::attn3_blocks(pos0, rows)); kA3Threads threads. r = chunk row * H + head.
// PART 1: sweep 1. Start: p.ms[2 r] = the maximum of the raw dots of the far keys (-infinity: none). End: p.ms[2 r] = m.
// PART 2: sweep 2. Start: m, and p.ms[2 r + 1] = the sum of the far blocks (0: none). End: p.ms[2 r + 1] = S.
// PART 3: sweep 3. Start: m, S, and p.oacc[r][128] = the value accumulators after the far blocks (0: none). End: out.
// Parts 1 and 2 have no value accumulators and no value stage: fewer registers and less shared memory, so more
// of their CTAs run at the same time.
template <int PART>
__global__ void k_fast_attn4n(FastAttn4Args p) {
    constexpr int NB = 2;                     // blocks of 16 keys of one stage
    constexpr int KS = 16 * NB;               // keys of one stage
    // Keys of one stage, BF16: [tile of 8 keys][part of 8 dimensions][key of the tile]. A warp reads the B operand
    // of one instruction as 32 words in 32 different banks of the shared memory (word = part * 32 + lane). With the
    // order [key][part] the 32 lanes read only 4 banks (measured: the loads were the largest part of a sweep).
    __shared__ uint4 Ksh[2 * NB][16][8];
    // Parts 1 and 2 keep the query operand of each lane in shared memory, [warp][step][lane] = the 4 A words (one 16-byte
    // load per step; the 32 lanes of a warp read each bank 4 times, the least for 128 words): 64 registers and
    // 3 CTAs on one SM (with the operand in registers: 117 registers, 2 CTAs). Part 3 has 2 CTAs on one
    // SM in the two forms (value accumulators), so its operand is in registers.
    constexpr bool QSH = PART != 3;
    __shared__ uint4 Qsh[QSH ? mx::kA3Warps : 1][8][QSH ? 32 : 1];
    // Values of one stage, transposed: [block][dimension][pair of keys]; one word = the values of 2 keys for one
    // dimension. (The order [block][tile][half][dimension][pair], with no bank conflict on the reads and more on the
    // stores, gave no gain: 107.0 against 106.2 ms.)
    __shared__ uint32_t Vt[PART != 3 ? 1 : NB][PART != 3 ? 1 : 128][8];
#ifdef __CUDACC__
    float* const xs = nullptr;
#else
    __shared__ float xb[mx::kA3Warps][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    // Measurement only: not used in this kernel (the stage macros of k_fast_attn3r read it).
    constexpr int ablk = 0;
    const int pos0 = static_cast<int>(a.pos0), pend = pos0 + p.rows - 1, extent = a.extent;
    const int cta0 = pos0 / mx::kA3Rows * mx::kA3Rows + static_cast<int>(blockIdx.y) * mx::kA3Rows;
    const int pf = cta0 > pos0 ? cta0 : pos0;                     // first and last live position of the CTA
    const int pl = cta0 + mx::kA3Rows - 1 < pend ? cta0 + mx::kA3Rows - 1 : pend;
    const int ulo0 = static_cast<int>(mx::key_range(pf, a.window).lo);
    const int ulo = ulo0 > p.nfar ? ulo0 : p.nfar;                // the keys of the CTA: ulo .. pl (the far kernels made the keys before p.nfar)
    // The rows of this warp: positions w0 .. w0 + 15; live positions wf .. wl (none: wf > wl). A dead row has a
    // zero query operand and no store.
    const int w0 = cta0 + 16 * (w / 3);
    const int wf = w0 > pos0 ? w0 : pos0, wl = w0 + 15 < pend ? w0 + 15 : pend;
    const bool wlive = wf <= wl;
    const int clo0 = wlive ? static_cast<int>(mx::key_range(wf, a.window).lo) >> 4 : 0;
    const int clo = clo0 > (p.nfar >> 4) ? clo0 : (p.nfar >> 4);  // first and last block of the warp
    const int chi = w0 >> 4;
    const int lohi = static_cast<int>(mx::key_range(w0 + 15, a.window).lo);             // largest first key of the 16 grid rows
    // A zero that the compiler does not know. MX_A4N_T() is the thread index as a value that is computed again at
    // each use: the values of the two rows of the lane (positions, input rows, pointers) are then computed where
    // they are used (a block with a relative term, the stores) and hold no registers in the sweeps. This keeps
    // the kernel below the register count that lets 3 CTAs run on one SM.
    __shared__ int Zsh[mx::kA3Threads];
    Zsh[tid] = 0;
    const volatile int* const zp = &Zsh[tid];
#define MX_A4N_T() (tid + *zp)
    float sink[2] = {0.0f, 0.0f}, m[2] = {0.0f, 0.0f}, S[2] = {0.0f, 0.0f}, rmax0[2] = {-INFINITY, -INFINITY};
    uint32_t qa[8][4];                        // the query operand of the lane (QSH: only until it is in shared memory)
    const uint4* const qs = &Qsh[QSH ? w : 0][0][QSH ? lane : 0];
    {
        const A3rLane L = a3r_lane(tid, cta0, pos0, pend, pf, a.H, g);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (PART != 3) sink[i] = mx::bf16_to_f32(a.sink[L.rid[i]]);
            if (PART == 1) rmax0[i] = p.ms[2 * L.rid[i]];
            if (PART != 1) m[i] = p.ms[2 * L.rid[i]];
            if (PART != 1) S[i] = p.ms[2 * L.rid[i] + 1];
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ka = 16 * s + 2 * lt;
            qa[s][0] = L.rlive[0] ? mxk::ld_pair(a.q + L.rid[0] * 128 + ka) : 0u;
            qa[s][1] = L.rlive[1] ? mxk::ld_pair(a.q + L.rid[1] * 128 + ka) : 0u;
            qa[s][2] = L.rlive[0] ? mxk::ld_pair(a.q + L.rid[0] * 128 + ka + 8) : 0u;
            qa[s][3] = L.rlive[1] ? mxk::ld_pair(a.q + L.rid[1] * 128 + ka + 8) : 0u;
            if (QSH) Qsh[w][s][lane] = uint4{qa[s][0], qa[s][1], qa[s][2], qa[s][3]};   // only this lane reads these words
        }
    }
    // For the blocks with no relative term: the arithmetic helpers of the far kernels (fewer instructions, same bits).
    const bool scal_ok = a.scaling > 0.0f && a.scaling < INFINITY;
    const float rs[2] = {a4_recip(S[0]), a4_recip(S[1])};   // part 3: S is the sum of the row
// Positions, first keys and relative-term rows of the two rows of the lane (for a block that is not kA3rFar).
#define MX_A4N_ROWS(rp, rl, re)                                                    \
    do {                                                                           \
        const A3rLane L_ = a3r_lane(MX_A4N_T(), cta0, pos0, pend, pf, a.H, g);     \
        _Pragma("unroll") for (int i_ = 0; i_ < 2; ++i_) {                         \
            (rp)[i_] = L_.rpos[i_];                                                \
            (rl)[i_] = static_cast<int>(mx::key_range(L_.rpos[i_], a.window).lo);  \
            (re)[i_] = a.rel + L_.rid[i_] * extent;                                \
        }                                                                          \
    } while (0)
    const uint32_t* const K32 = reinterpret_cast<const uint32_t*>(&Ksh[0][0][0]);
    const int st0 = ulo / KS * KS;                                // first key of the first stage
    const int cap = static_cast<int>(a.cap);
    const int slot0 = st0 % cap;                                  // its cache slot

// Row of key j (KV group g) in the cache or in the chunk. sslot: the cache slot of the first key of the stage.
#define MX_A4N_ROW(cache, chunk, j, st, sslot, out)                                    \
    do {                                                                               \
        if ((j) >= pos0) {                                                             \
            (out) = (chunk) + (static_cast<int64_t>((j) - pos0) * a.KH + g) * 128;      \
        } else {                                                                       \
            int sl_ = (sslot) + ((j) - (st));                                          \
            if (sl_ >= cap) sl_ -= cap;                                                \
            if (sl_ >= cap) sl_ -= cap;                                                \
            (out) = (cache) + (static_cast<int64_t>(sl_) * a.KH + g) * 128;            \
        }                                                                              \
    } while (0)

// Puts the keys of the stage at st into shared memory (and its values, transposed, when vals is true).
#define MX_A4N_STAGE(st, sslot, vals)                                                                                   \
    do {                                                                                                                \
        __syncthreads();                                                                                                \
        constexpr int kItems = (KS * 16 + mx::kA3Threads - 1) / mx::kA3Threads;                                         \
        uint4 x[kItems];                                                                                                \
        /* A plain stage: all its keys are keys of the CTA and are one run of rows (chunk rows, or cache slots with */  \
        /* no wrap). Its loads need one row base and one offset per load. (The test is the same for the whole CTA.) */  \
        const bool plain_ = !(ablk & 4) && (st) >= ulo && (st) + KS - 1 <= pl &&                                        \
                            ((st) >= pos0 || ((st) + KS - 1 < pos0 && (sslot) + KS - 1 < cap));                         \
        const int64_t rb_ = static_cast<int64_t>((st) >= pos0 ? (st) - pos0 : (sslot)) * a.KH * 128;                    \
        if (plain_) {                                                                                                   \
            const uint16_t* const kr_ = ((st) >= pos0 ? a.kc : a.kcache) + rb_;                                         \
            _Pragma("unroll") for (int it = 0; it < kItems; ++it) {                                                     \
                const int idx = tid + it * mx::kA3Threads;                                                              \
                x[it] = uint4{0u, 0u, 0u, 0u};                                                                          \
                if (idx < KS * 16 && !(ablk & 1))                                                                       \
                    x[it] = ld16(kr_ + (((idx >> 7) * 8 + (idx & 7)) * a.KH + g) * 128 + ((idx >> 3) & 15) * 8);        \
            }                                                                                                           \
        } else {                                                                                                        \
        _Pragma("unroll") for (int it = 0; it < kItems; ++it) {                                                         \
            const int idx = tid + it * mx::kA3Threads;                                                                  \
            x[it] = uint4{0u, 0u, 0u, 0u};                                                                              \
            if (idx < KS * 16) {                                                                                        \
                const int j = (st) + (idx >> 7) * 8 + (idx & 7); /* key = tile * 8 + key of the tile */                 \
                if (j >= ulo && j <= pl && !(ablk & 1)) {                                                               \
                    const uint16_t* row;                                                                                \
                    MX_A4N_ROW(a.kcache, a.kc, j, st, sslot, row);                                                      \
                    x[it] = ld16(row + ((idx >> 3) & 15) * 8);                                                          \
                }                                                                                                       \
            }                                                                                                           \
        }                                                                                                               \
        }                                                                                                               \
        _Pragma("unroll") for (int it = 0; it < kItems; ++it) {                                                         \
            const int idx = tid + it * mx::kA3Threads;                                                                  \
            if (idx < KS * 16) Ksh[idx >> 7][(idx >> 3) & 15][idx & 7] = x[it];                                         \
        }                                                                                                               \
        if (vals) {                                                                                                     \
            constexpr int kVItems = (NB * 128 + mx::kA3Threads - 1) / mx::kA3Threads;                                    \
            uint4 vx[kVItems], vy[kVItems];                                                                             \
            if (plain_) {                                                                                               \
                const uint16_t* const vr_ = ((st) >= pos0 ? a.vc : a.vcache) + rb_;                                     \
                _Pragma("unroll") for (int it = 0; it < kVItems; ++it) {                                                \
                    const int idx = tid + it * mx::kA3Threads;                                                          \
                    vx[it] = vy[it] = uint4{0u, 0u, 0u, 0u};                                                            \
                    if (idx < NB * 128) {                                                                               \
                        const uint16_t* const v0_ = vr_ + ((16 * (idx >> 7) + 2 * (idx & 7)) * a.KH + g) * 128 + ((idx >> 3) & 15) * 8;\
                        vx[it] = ld16(v0_);                                                                             \
                        vy[it] = ld16(v0_ + a.KH * 128);                                                                \
                    }                                                                                                   \
                }                                                                                                       \
            } else {                                                                                                    \
            _Pragma("unroll") for (int it = 0; it < kVItems; ++it) {                                                    \
                const int idx = tid + it * mx::kA3Threads;                                                              \
                vx[it] = vy[it] = uint4{0u, 0u, 0u, 0u};                                                                \
                if (idx < NB * 128) {                                                                                    \
                    const int blk = idx >> 7, kp = idx & 7, db = (idx >> 3) & 15;                                       \
                    const int j0 = (st) + 16 * blk + 2 * kp;                                                            \
                    const uint16_t* row;                                                                                \
                    if (j0 >= ulo && j0 <= pl) {                                                                        \
                        MX_A4N_ROW(a.vcache, a.vc, j0, st, sslot, row);                                                 \
                        vx[it] = ld16(row + db * 8);                                                                    \
                    }                                                                                                   \
                    if (j0 + 1 >= ulo && j0 + 1 <= pl) {                                                                \
                        MX_A4N_ROW(a.vcache, a.vc, j0 + 1, st, sslot, row);                                             \
                        vy[it] = ld16(row + db * 8);                                                                    \
                    }                                                                                                   \
                }                                                                                                       \
            }                                                                                                           \
            }                                                                                                           \
            _Pragma("unroll") for (int it = 0; it < kVItems; ++it) {                                                    \
                const int idx = tid + it * mx::kA3Threads;                                                              \
                if (idx < NB * 128) {                                                                                    \
                    const int blk = idx >> 7, kp = idx & 7, db = (idx >> 3) & 15;                                       \
                    const uint32_t xw[4] = {vx[it].x, vx[it].y, vx[it].z, vx[it].w}, yw[4] = {vy[it].x, vy[it].y, vy[it].z, vy[it].w}; \
                    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                     \
                        Vt[blk][8 * db + 2 * i][kp] = (xw[i] & 0xffffu) | (yw[i] << 16);                                \
                        Vt[blk][8 * db + 2 * i + 1][kp] = (xw[i] >> 16) | (yw[i] & 0xffff0000u);                        \
                    }                                                                                                   \
                }                                                                                                       \
            }                                                                                                           \
        }                                                                                                               \
        __syncthreads();                                                                                                \
    } while (0)

// Score product of the 2 NB tiles of the stage -> acc[2 * NB][4] (tiles 2 b, 2 b + 1: block b).
#define MX_A4N_DOTS()                                                                      \
    do {                                                                                   \
        if (ablk & 2) {                                                                    \
            _Pragma("unroll") for (int t_ = 0; t_ < 2 * NB; ++t_) acc[t_][0] = acc[t_][1] = acc[t_][2] = acc[t_][3] = 0.0f; \
        } else {                                                                           \
            a3r_dots<2 * NB, QSH>(acc, qa, qs, K32 + lg * 4 + lt);                         \
        }                                                                                  \
    } while (0)

// Kind of block c for this warp.
#define MX_A4N_KIND(c)                                                                                 \
    ((16 * (c) >= lohi && 16 * (c) + 15 <= w0)                                                         \
         ? (w0 - (16 * (c) + 15) >= extent ? kA3rFar : (w0 + 15 - 16 * (c) < extent ? kA3rNear : kA3rGeneral)) \
         : kA3rGeneral)

    // ---- sweep 1: the maximum m of each row -------------------------------------------------------------------
    if (PART == 1) {
        float lmax[2] = {-INFINITY, -INFINITY}, rawmax[2] = {rmax0[0], rmax0[1]};
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A4N_STAGE(st, sslot, false);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A4N_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A4N_KIND(c), j0 = 16 * c + 2 * lt;
                if (kind == kA3rFar) {
                    a3r_max<kA3rFar>(acc + 2 * blk, a.scaling, j0, nullptr, nullptr, extent, nullptr, lmax, rawmax);
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A4N_ROWS(rp, rl, re);
                    if (kind == kA3rNear) a3r_max<kA3rNear>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, lmax, rawmax);
                    else a3r_max<kA3rGeneral>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, lmax, rawmax);
                }
            }
        }
        if (wlive) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float t = fmaxf(lmax[i], mx::bf16_to_f32(mxk::attn2_logit(rawmax[i], a.scaling, false, static_cast<uint16_t>(0))));
                t = fmaxf(t, a3r_xchg(t, 1, xs, lane));
                t = fmaxf(t, a3r_xchg(t, 2, xs, lane));
                m[i] = fmaxf(t, sink[i]);
            }
            if (lt == 0) {
                const A3rLane L = a3r_lane(MX_A4N_T(), cta0, pos0, pend, pf, a.H, g);
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    if (L.rlive[i]) p.ms[2 * L.rid[i]] = m[i];
            }
        }
        return;
    }

    // ---- sweep 2: the sum S of each row -------------------------------------------------------------------------
    if (PART == 2) {
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A4N_STAGE(st, sslot, false);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A4N_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A4N_KIND(c), j0 = 16 * c + 2 * lt;
                if (kind == kA3rFar) {
                    a4_sum(acc + 2 * blk, a.scaling, scal_ok, m, S, xs, lane);   // the bits of a3r_sum<kA3rFar>
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A4N_ROWS(rp, rl, re);
                    if (kind == kA3rNear) a3r_sum<kA3rNear>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, xs, lane);
                    else a3r_sum<kA3rGeneral>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, xs, lane);
                }
            }
        }
        S[0] = S[0] + expf(sink[0] - m[0]);
        S[1] = S[1] + expf(sink[1] - m[1]);
        if (wlive && lt == 0) {
            const A3rLane L = a3r_lane(MX_A4N_T(), cta0, pos0, pend, pf, a.H, g);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (L.rlive[i]) p.ms[2 * L.rid[i] + 1] = S[i];
        }
        return;
    }

    // ---- sweep 3: probabilities and the value product ---------------------------------------------------------
    float o[16][4];
    {
        // The accumulators after the far blocks (a dead row: 0).
        const A3rLane L = a3r_lane(MX_A4N_T(), cta0, pos0, pend, pf, a.H, g);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float* const os = p.oacc + L.rid[i] * 128 + 8 * nt + 2 * lt;
                o[nt][2 * i] = L.rlive[i] ? os[0] : 0.0f;
                o[nt][2 * i + 1] = L.rlive[i] ? os[1] : 0.0f;
            }
        }
    }
    {
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A4N_STAGE(st, sslot, true);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A4N_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A4N_KIND(c), j0 = 16 * c + 2 * lt;
                uint32_t pa[4];
                if (kind == kA3rFar) {
                    a4_probs(acc + 2 * blk, a.scaling, scal_ok, m, S, rs, pa);   // the bits of a3r_probs<kA3rFar>
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A4N_ROWS(rp, rl, re);
                    if (kind == kA3rNear) a3r_probs<kA3rNear>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, pa);
                    else a3r_probs<kA3rGeneral>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, pa);
                }
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) mxk::mma_bf16(o[nt], pa[0], pa[1], pa[2], pa[3], Vt[blk][8 * nt + lg][lt], Vt[blk][8 * nt + lg][lt + 4]);
            }
        }
    }
#undef MX_A4N_KIND
#undef MX_A4N_DOTS
#undef MX_A4N_STAGE
#undef MX_A4N_ROW
    const A3rLane L = a3r_lane(MX_A4N_T(), cta0, pos0, pend, pf, a.H, g);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!L.rlive[i]) continue;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = 8 * nt + 2 * lt;
            const uint32_t gw = mxk::ld_pair(a.gate + L.rid[i] * 128 + d);
            const uint32_t r0 = mxk::attn2_out(o[nt][2 * i], static_cast<uint16_t>(gw & 0xffffu));
            const uint32_t r1 = mxk::attn2_out(o[nt][2 * i + 1], static_cast<uint16_t>(gw >> 16));
            *reinterpret_cast<uint32_t*>(a.out + L.rid[i] * 128 + d) = r0 | (r1 << 16);
        }
    }
#undef MX_A4N_ROWS
#undef MX_A4N_T
}

}  // namespace mxn
