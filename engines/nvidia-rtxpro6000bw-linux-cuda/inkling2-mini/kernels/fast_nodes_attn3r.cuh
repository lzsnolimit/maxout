// Fast attention kernel for version 2 of the attention numerics, second kernel (node N4): no logit scratch.
// It replaces mxk::k_attn_v2 (kernels/ref_kernels.cuh) and gives the same bits for each output value.
//
// Why a second kernel (measured, docs/idea-log-P2.md part 3): the first kernel k_fast_attn3 writes each logit to
// device memory and reads it two times (6 bytes per (row, head, key)); that traffic alone is above the time
// target. Here a logit never leaves the registers: the score product runs three times (it is the cheap part on
// the tensor cores), and the lane that gets a logit from the score instruction is the lane that needs the
// probability of that logit as the A operand of the value instruction.
//
// Reference order of one output value (k_attn_v2; docs/ARCHITECTURE.md section 4.1), kept here:
//   dot_j = 8 tensor-core instructions (m16n8k16, BF16 operands, FP32 accumulator from 0) over the 128 dimensions
//   l_j   = bf16(bf16(bf16(dot_j) * scaling) + rel[distance])          (mxk::attn2_logit)
//   m     = max(max_j l_j, sink)
//   S     = block sums of 16 absolute key positions (mxk::attn2_sum16) added in ascending block, then expf(sink - m)
//   p_j   = bf16(expf(l_j - m) / S)                                    (mxk::attn2_prob)
//   o_d   = one tensor-core instruction per block of 16 absolute key positions, ascending, accumulator from 0
//   out_d = bf16(bf16(o_d) * sigmoid(gate_d))                          (mxk::attn2_out)
// What this kernel uses:
//   H1, H2 of the architecture file (as k_fast_attn3): one output value of the instruction does not depend on the
//     other rows and columns of the tile; a key with p = +0 can have any finite value operand.
//   The maximum of the keys with no relative term: l = bf16(bf16(bf16(dot)) * scaling) does not decrease when dot
//     increases (rounding to nearest and a product with a positive number keep the order), so the maximum of
//     these logits is the logit of the maximum dot. A NaN is left out by fmaxf in the two forms. The sign of a
//     zero maximum can differ; expf(l - m) and expf(sink - m) do not depend on it.
//   A block before the first block of a row adds +0 to S (S stays the same bits) and leaves the accumulator +0.
//
// Structure. One CTA = (KV group, 32 chunk rows on the absolute position grid), 6 warps; one warp = one head of
// the group x 16 rows (positions 16 n .. 16 n + 15). The CTA goes three times over its keys, in stages of 32
// keys (2 blocks) in shared memory:
//   sweep 1: score product -> m of each row (maximum of the raw dots where no key of the block has a relative term)
//   sweep 2: score product -> logits -> expf -> block sums (pairs in the lane, then two lane exchanges) -> S
//   sweep 3: score product -> logits -> probabilities (the A operand, in registers) -> value product
// The lane (lg, lt) holds the rows lg and lg + 8 of the warp and the keys 2 lt, 2 lt + 1 of each tile of 8 keys.
// What bounds the speed (measured, idea log part 3) and what the structure does for it: (1) the loads of the B
// operand from shared memory: the key stage has the order [tile][part][key], so that the 32 lanes of a warp read
// 32 different banks; (2) the latency of a warp's instruction stream: the 4 tiles of a stage are 4 independent
// accumulator chains, and a stage that is one run of rows takes its loads with one row base; (3) the count of
// warps on one SM: the default (PART 0, one launch) has 160 registers = 2 CTAs per SM. The two-launch form (PART 1:
// sweeps 1 and 2 with 64 registers = 3 CTAs per SM; PART 2: sweep 3) was slower when measured and is not the default.
// Conditions (checked by the launch code): H = 3 * KH, head width 128, 16-byte addresses of the keys and the
// values, mx::key_runs_ok, cap >= 16, positions below 2^30.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxn {

// The value that lane (lane ^ mask) of the warp gives. The host emulation has no lane exchange: it uses a slot
// array of the warp and the warp barrier.
#ifdef __CUDACC__
__device__ __forceinline__ float a3r_xchg(float v, int mask, float*, int) { return __shfl_xor_sync(0xffffffffu, v, mask); }
#else
inline float a3r_xchg(float v, int mask, float* slot, int lane) {
    slot[lane] = v;
    a3_warp_sync();
    const float r = slot[lane ^ mask];
    a3_warp_sync();
    return r;
}
#endif

// Score product of the NT tiles of 8 keys of one stage: NT accumulator chains of 8 instructions, in turn.
// The A operand words of this lane (8 steps): qa (registers; QSH false) or qs[32 * step] (shared memory; QSH true).
// kb: the B operand words of this lane for tile 0, step 0 of the stage (layout of the key stage: see the kernel).
template <int NT, bool QSH>
__device__ __forceinline__ void a3r_dots(float (*acc)[4], const uint32_t (*qa)[4], const uint4* qs, const uint32_t* kb) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint4 q;
        if (QSH) q = qs[32 * s];
        else q = uint4{qa[s][0], qa[s][1], qa[s][2], qa[s][3]};
#pragma unroll
        for (int t = 0; t < NT; ++t) mxk::mma_bf16(acc[t], q.x, q.y, q.z, q.w, kb[(16 * t + 2 * s) * 32], kb[(16 * t + 2 * s + 1) * 32]);
    }
}

// Kinds of a block of 16 keys for one warp.
inline constexpr int kA3rGeneral = 0;   // some key is outside the key range of some row, or the block has keys with and without a relative term
inline constexpr int kA3rNear = 1;      // all keys in range for all rows, all with a relative term
inline constexpr int kA3rFar = 2;       // all keys in range for all rows, none with a relative term

// The BF16 logit of key j for the row at rpos (first key rlo). valid: the key is in the key range of the row.
template <int KIND>
__device__ __forceinline__ uint16_t a3r_logit(float dot, float scaling, int j, int rpos, int rlo, int extent, const uint16_t* rel, bool& valid) {
    if (KIND == kA3rFar) {
        valid = true;
        return mxk::attn2_logit(dot, scaling, false, static_cast<uint16_t>(0));
    }
    if (KIND == kA3rNear) {
        valid = true;
        return mxk::attn2_logit(dot, scaling, true, rel[rpos - j]);
    }
    valid = j >= rlo && j <= rpos;
    const int dist = rpos - j;
    const bool has = valid && dist < extent;
    return mxk::attn2_logit(dot, scaling, has, has ? rel[dist] : static_cast<uint16_t>(0));
}

// Sweep 1 of one block: the maximum of the logits (lmax) or of the raw dots (rawmax, kind far) of the two rows.
template <int KIND>
__device__ __forceinline__ void a3r_max(const float (*acc)[4], float scaling, int j0, const int* rpos, const int* rlo, int extent,
                                         const uint16_t* const* rel, float* lmax, float* rawmax) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (KIND == kA3rFar) {
                rawmax[i] = fmaxf(rawmax[i], fmaxf(acc[half][2 * i], acc[half][2 * i + 1]));
                continue;
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                bool valid;
                const uint16_t l = a3r_logit<KIND>(acc[half][2 * i + n], scaling, j0 + 8 * half + n, rpos[i], rlo[i], extent, rel[i], valid);
                if (valid) lmax[i] = fmaxf(lmax[i], mx::bf16_to_f32(l));
            }
        }
    }
}

// Sweep 2 of one block: adds the block sum of each of the two rows to S.
template <int KIND>
__device__ __forceinline__ void a3r_sum(const float (*acc)[4], float scaling, int j0, const int* rpos, const int* rlo, int extent,
                                         const uint16_t* const* rel, const float* m, float* S, float* xs, int lane) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float y[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float e[2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                bool valid;
                const uint16_t l = a3r_logit<KIND>(acc[half][2 * i + n], scaling, j0 + 8 * half + n, rpos[i], rlo[i], extent, rel[i], valid);
                e[n] = valid ? expf(mx::bf16_to_f32(l) - m[i]) : 0.0f;
            }
            float t = e[0] + e[1];                // (e[2 lt] + e[2 lt + 1]) of mxk::attn2_sum16
            t = t + a3r_xchg(t, 1, xs, lane);     // the sum of 4 keys
            t = t + a3r_xchg(t, 2, xs, lane);     // the sum of the 8 keys of the tile
            y[half] = t;
        }
        S[i] = S[i] + (y[0] + y[1]);
    }
}

// Sweep 3 of one block: the A operand of the value instruction (the probabilities of the two rows). A dead row
// gets values that are not used (H1: they do not change the other rows).
template <int KIND>
__device__ __forceinline__ void a3r_probs(const float (*acc)[4], float scaling, int j0, const int* rpos, const int* rlo, int extent,
                                           const uint16_t* const* rel, const float* m, const float* S, uint32_t* pa) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t pr[2];
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                bool valid;
                const uint16_t l = a3r_logit<KIND>(acc[half][2 * i + n], scaling, j0 + 8 * half + n, rpos[i], rlo[i], extent, rel[i], valid);
                pr[n] = valid ? static_cast<uint32_t>(mxk::attn2_prob(l, m[i], S[i])) : 0u;
            }
            pa[2 * half + i] = pr[0] | (pr[1] << 16);
        }
    }
}

// The two rows of one lane (rows lg and lg + 8 of its warp) from the thread index t. A row outside the chunk is
// dead: zero query operand, no store; it reads the inputs of a live row (pf: the first live position of the CTA).
struct A3rLane {
    int rpos[2];
    bool rlive[2];
    int64_t rid[2];   // (chunk row) * H + head: the row of q, rel, gate, sink and out
};
__device__ __forceinline__ A3rLane a3r_lane(int t, int cta0, int pos0, int pend, int pf, int H, int g) {
    A3rLane r;
    const int w = t >> 5, lg = (t & 31) >> 2;
    const int w0 = cta0 + 16 * (w / 3);
    const int wf = w0 > pos0 ? w0 : pos0, wl = w0 + 15 < pend ? w0 + 15 : pend;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        r.rpos[i] = w0 + lg + 8 * i;
        r.rlive[i] = r.rpos[i] >= pos0 && r.rpos[i] <= pend;
        const int pr = r.rlive[i] ? r.rpos[i] : (wf <= wl ? wf : pf);
        r.rid[i] = static_cast<int64_t>(pr - pos0) * H + g * kAttnGroupHeads + w % 3;
    }
    return r;
}

// Grid (KH, mx::attn3_blocks(pos0, rows)); kA3Threads threads.
// PART 0: the three sweeps in one launch. PART 1: sweeps 1 and 2; m and S of each (row, head) go to
// p.rowmax[2 * (row * H + head)] and [.. + 1]. PART 2: sweep 3 with m and S from p.rowmax. Parts 1 and 2 give the
// bits of part 0. Part 1 has no value accumulators and no value stage: fewer registers and less shared memory,
// so more of its CTAs run at the same time.
template <int PART>
__global__ void k_fast_attn3r(FastAttnArgs p) {
    constexpr int NB = 2;                     // blocks of 16 keys of one stage
    constexpr int KS = 16 * NB;               // keys of one stage
    // Keys of one stage, BF16: [tile of 8 keys][part of 8 dimensions][key of the tile]. A warp reads the B operand
    // of one instruction as 32 words in 32 different banks of the shared memory (word = part * 32 + lane). With the
    // order [key][part] the 32 lanes read only 4 banks (measured: the loads were the largest part of a sweep).
    __shared__ uint4 Ksh[2 * NB][16][8];
    // Part 1 keeps the query operand of each lane in shared memory, [warp][step][lane] = the 4 A words (one 16-byte
    // load per step; the 32 lanes of a warp read each bank 4 times, the least for 128 words): 64 registers and
    // 3 CTAs on one SM (with the operand in registers: 117 registers, 2 CTAs). Parts 0 and 2 have 2 CTAs on one
    // SM in the two forms (value accumulators), so their operand is in registers.
    constexpr bool QSH = PART == 1;
    __shared__ uint4 Qsh[QSH ? mx::kA3Warps : 1][8][QSH ? 32 : 1];
    // Values of one stage, transposed: [block][dimension][pair of keys]; one word = the values of 2 keys for one
    // dimension. (The order [block][tile][half][dimension][pair], with no bank conflict on the reads and more on the
    // stores, gave no gain: 107.0 against 106.2 ms.)
    __shared__ uint32_t Vt[PART == 1 ? 1 : NB][PART == 1 ? 1 : 128][8];
#ifdef __CUDACC__
    float* const xs = nullptr;
#else
    __shared__ float xb[mx::kA3Warps][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int hh = w % 3;                                         // head of the group
    // Measurement only (MX_FAST_ATTN_ABL, wrong output): units digit 1 or 2 = stop after sweep 1 or 2; tens digit
    // bit 1 = no key loads from device memory, bit 2 = no score instructions, bit 4 = no plain stages (each load
    // of a stage computes its row; this bit gives the right output).
    const int ablr = p.abl % 10, ablk = p.abl / 10;
    const int pos0 = static_cast<int>(a.pos0), pend = pos0 + p.rows - 1, extent = a.extent;
    const int cta0 = pos0 / mx::kA3Rows * mx::kA3Rows + static_cast<int>(blockIdx.y) * mx::kA3Rows;
    const int pf = cta0 > pos0 ? cta0 : pos0;                     // first and last live position of the CTA
    const int pl = cta0 + mx::kA3Rows - 1 < pend ? cta0 + mx::kA3Rows - 1 : pend;
    const int ulo = static_cast<int>(mx::key_range(pf, a.window).lo);   // the keys of the CTA: ulo .. pl
    // The rows of this warp: positions w0 .. w0 + 15; live positions wf .. wl (none: wf > wl). A dead row has a
    // zero query operand and no store.
    const int w0 = cta0 + 16 * (w / 3);
    const int wf = w0 > pos0 ? w0 : pos0, wl = w0 + 15 < pend ? w0 + 15 : pend;
    const bool wlive = wf <= wl;
    const int clo = wlive ? static_cast<int>(mx::key_range(wf, a.window).lo) >> 4 : 0;   // first and last block of the warp
    const int chi = w0 >> 4;
    const int lohi = static_cast<int>(mx::key_range(w0 + 15, a.window).lo);             // largest first key of the 16 grid rows
    // A zero that the compiler does not know. MX_A3R_T() is the thread index as a value that is computed again at
    // each use: the values of the two rows of the lane (positions, input rows, pointers) are then computed where
    // they are used (a block with a relative term, the stores) and hold no registers in the sweeps. This keeps
    // the kernel below the register count that lets 3 CTAs run on one SM.
    __shared__ int Zsh[mx::kA3Threads];
    Zsh[tid] = 0;
    const volatile int* const zp = &Zsh[tid];
#define MX_A3R_T() (tid + *zp)
    float sink[2] = {0.0f, 0.0f}, m[2] = {0.0f, 0.0f}, S[2] = {0.0f, 0.0f};
    uint32_t qa[8][4];                        // the query operand of the lane (QSH: only until it is in shared memory)
    const uint4* const qs = &Qsh[QSH ? w : 0][0][QSH ? lane : 0];
    {
        const A3rLane L = a3r_lane(tid, cta0, pos0, pend, pf, a.H, g);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (PART != 2) {
                sink[i] = mx::bf16_to_f32(a.sink[L.rid[i]]);
            } else {
                m[i] = p.rowmax[2 * L.rid[i]];
                S[i] = p.rowmax[2 * L.rid[i] + 1];
            }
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
// Positions, first keys and relative-term rows of the two rows of the lane (for a block that is not kA3rFar).
#define MX_A3R_ROWS(rp, rl, re)                                                    \
    do {                                                                           \
        const A3rLane L_ = a3r_lane(MX_A3R_T(), cta0, pos0, pend, pf, a.H, g);     \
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
#define MX_A3R_ROW(cache, chunk, j, st, sslot, out)                                    \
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
#define MX_A3R_STAGE(st, sslot, vals)                                                                                   \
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
                    MX_A3R_ROW(a.kcache, a.kc, j, st, sslot, row);                                                      \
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
                        MX_A3R_ROW(a.vcache, a.vc, j0, st, sslot, row);                                                 \
                        vx[it] = ld16(row + db * 8);                                                                    \
                    }                                                                                                   \
                    if (j0 + 1 >= ulo && j0 + 1 <= pl) {                                                                \
                        MX_A3R_ROW(a.vcache, a.vc, j0 + 1, st, sslot, row);                                             \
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
#define MX_A3R_DOTS()                                                                      \
    do {                                                                                   \
        if (ablk & 2) {                                                                    \
            _Pragma("unroll") for (int t_ = 0; t_ < 2 * NB; ++t_) acc[t_][0] = acc[t_][1] = acc[t_][2] = acc[t_][3] = 0.0f; \
        } else {                                                                           \
            a3r_dots<2 * NB, QSH>(acc, qa, qs, K32 + lg * 4 + lt);                         \
        }                                                                                  \
    } while (0)

// Kind of block c for this warp.
#define MX_A3R_KIND(c)                                                                                 \
    ((16 * (c) >= lohi && 16 * (c) + 15 <= w0)                                                         \
         ? (w0 - (16 * (c) + 15) >= extent ? kA3rFar : (w0 + 15 - 16 * (c) < extent ? kA3rNear : kA3rGeneral)) \
         : kA3rGeneral)

    // ---- sweep 1: the maximum m of each row -------------------------------------------------------------------
    if (PART != 2) {
        float lmax[2] = {-INFINITY, -INFINITY}, rawmax[2] = {-INFINITY, -INFINITY};
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A3R_STAGE(st, sslot, false);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A3R_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A3R_KIND(c), j0 = 16 * c + 2 * lt;
                if (kind == kA3rFar) {
                    a3r_max<kA3rFar>(acc + 2 * blk, a.scaling, j0, nullptr, nullptr, extent, nullptr, lmax, rawmax);
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A3R_ROWS(rp, rl, re);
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
        }
    }
    if (ablr == 1) return;

    // ---- sweep 2: the sum S of each row -------------------------------------------------------------------------
    if (PART != 2) {
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A3R_STAGE(st, sslot, false);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A3R_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A3R_KIND(c), j0 = 16 * c + 2 * lt;
                if (kind == kA3rFar) {
                    a3r_sum<kA3rFar>(acc + 2 * blk, a.scaling, j0, nullptr, nullptr, extent, nullptr, m, S, xs, lane);
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A3R_ROWS(rp, rl, re);
                    if (kind == kA3rNear) a3r_sum<kA3rNear>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, xs, lane);
                    else a3r_sum<kA3rGeneral>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, xs, lane);
                }
            }
        }
        S[0] = S[0] + expf(sink[0] - m[0]);
        S[1] = S[1] + expf(sink[1] - m[1]);
    }
    if (ablr == 2) return;
    if (PART == 1) {
        if (wlive && lt == 0) {
            const A3rLane L = a3r_lane(MX_A3R_T(), cta0, pos0, pend, pf, a.H, g);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (!L.rlive[i]) continue;
                p.rowmax[2 * L.rid[i]] = m[i];
                p.rowmax[2 * L.rid[i] + 1] = S[i];
            }
        }
        return;
    }

    // ---- sweep 3: probabilities and the value product ---------------------------------------------------------
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    {
        int sslot = slot0;
        for (int st = st0; st <= pl; st += KS) {
            MX_A3R_STAGE(st, sslot, true);
            sslot += KS;
            if (sslot >= cap) sslot -= cap;
            if (sslot >= cap) sslot -= cap;
            if (!wlive) continue;
            const int c0 = st >> 4;
            if (c0 + NB - 1 < clo || c0 > chi) continue;
            float acc[2 * NB][4];
            MX_A3R_DOTS();
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                const int c = c0 + blk;
                if (c < clo || c > chi) continue;
                const int kind = MX_A3R_KIND(c), j0 = 16 * c + 2 * lt;
                uint32_t pa[4];
                if (kind == kA3rFar) {
                    a3r_probs<kA3rFar>(acc + 2 * blk, a.scaling, j0, nullptr, nullptr, extent, nullptr, m, S, pa);
                } else {
                    int rp[2], rl[2];
                    const uint16_t* re[2];
                    MX_A3R_ROWS(rp, rl, re);
                    if (kind == kA3rNear) a3r_probs<kA3rNear>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, pa);
                    else a3r_probs<kA3rGeneral>(acc + 2 * blk, a.scaling, j0, rp, rl, extent, re, m, S, pa);
                }
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) mxk::mma_bf16(o[nt], pa[0], pa[1], pa[2], pa[3], Vt[blk][8 * nt + lg][lt], Vt[blk][8 * nt + lg][lt + 4]);
            }
        }
    }
#undef MX_A3R_KIND
#undef MX_A3R_DOTS
#undef MX_A3R_STAGE
#undef MX_A3R_ROW
    const A3rLane L = a3r_lane(MX_A3R_T(), cta0, pos0, pend, pf, a.H, g);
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
#undef MX_A3R_ROWS
#undef MX_A3R_T
}

}  // namespace mxn
