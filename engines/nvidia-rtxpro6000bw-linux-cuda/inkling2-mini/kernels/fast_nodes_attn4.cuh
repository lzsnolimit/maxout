// Far-key attention kernels for version 2 of the attention numerics (node N7). With the near kernel
// (kernels/fast_nodes_attn4n.cuh) they replace mxk::k_attn_v2 for a chunk of a global layer at a long context and
// give the same bits for each output value. Design and numbers: docs/idea-log-N7.md.
//
// The far keys 0 .. nfar - 1 (mx::attn4_far_keys) have no relative term and are in the key range of each row of
// the chunk, so the problem is a plain rectangle: rows x far keys. The definition (docs/ARCHITECTURE.md section
// 4.1) needs three sweeps over the keys of a row (the maximum m, then the sum S, then the probabilities and the
// value sum), and each sweep goes on in the near keys. So one layer application is six launches:
//   k_fast_attn4f<1>  far: the maximum of the raw dots of each (row, head)                  -> ms[2 r]
//   k_fast_attn4n<1>  near: the maximum goes on, the sink; m                                -> ms[2 r]
//   k_fast_attn4f<2>  far: the block sums in ascending block from 0                         -> ms[2 r + 1]
//   k_fast_attn4n<2>  near: the block sums go on, then expf(sink - m); S                    -> ms[2 r + 1]
//   k_fast_attn4f<3>  far: probabilities and the value accumulators in ascending block      -> oacc[r][128]
//   k_fast_attn4n<3>  near: the accumulators go on; gate, rounding, output
// Each statement of one output value is the statement of k_fast_attn3r, in the same order: the score
// accumulator from 0 through 8 instructions in ascending dimension; the block sums of 16 absolute key positions
// added in ascending block; one value instruction per block in ascending block.
//
// r = chunk row * H + head is the row of the per-row state. The far sweeps 2 and 3 use the helpers a4_sum and
// a4_probs of this file: the arithmetic of a3r_sum and a3r_probs with fewer instructions and the same bits.
//
// Structure of a far kernel. One CTA = (KV group, 16 RT rows of the chunk), 3 RT warps; one warp = one head x one
// tile of 16 rows. One SM holds one CTA of RT = 6 (18 warps, 96 registers per thread), and 2,048 rows are
// 176 CTAs for 188 SMs: one wave. What the far kernels do for the bounds that were measured on k_fast_attn3r:
//   - the keys and values of the NEXT stage are loaded from device memory into registers before the products of
//     the present stage start, so the load latency is behind the products;
//   - one CTA of 96 rows reads the keys of its group one time for 18 warps (k_fast_attn3r: one time for 6);
//   - the query operand is in shared memory, one 16-byte load per step for all key tiles of a stage; the key
//     operand of one instruction is one 8-byte load, the value operand of two instructions is one 16-byte load;
//   - no test per key and no relative term.
// Conditions (checked by the launch code): global layer (window 0), H = 3 KH, head width 128, mx::attn4_ok,
// 16-byte addresses of the cache.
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
#include "kernels/ref_kernels.cuh"

namespace mxn {

#ifndef __CUDACC__
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif

struct FastAttn4Args {
    mxk::AttnArgs a;   // the arguments of the reference kernel
    float* ms;         // [2 * rows * H]: [2 r] the far maximum of the raw dots, then m; [2 r + 1] the far part of S, then S
    float* oacc;       // [rows * H * 128]: the value accumulators after the far keys
    int rows;          // rows of the chunk
    int nfar;          // far keys: 0 .. nfar - 1 (a multiple of the key stage of each far kernel and of 32)
    int abl;           // measurement only (wrong output). Far kernels: bit 1 = no score instructions, bit 2 = no logit
                       // and probability arithmetic, bit 4 = no value instructions, bit 8 = no loads of keys and
                       // values from device memory. 0 = the kernel. The engine passes 0.
};

// Load job jb of the stage that starts at key st. A key job (jb < njk) is the 32 dimensions 16 s .. 16 s + 15
// (twice 16 bytes) of one key; a value job is 8 dimensions of the two keys of one key pair.
__device__ __forceinline__ void a4_job_load(const mxk::AttnArgs& a, int g, int st, int jb, int njk, uint4& x, uint4& y) {
    if (jb < njk) {
        const int key = st + (jb >> 6) * 8 + (jb & 7), s = (jb >> 3) & 7;
        const uint16_t* const r = a.kcache + (static_cast<int64_t>(key) * a.KH + g) * 128 + s * 16;
        x = ld16(r);
        y = ld16(r + 8);
    } else {
        const int v = jb - njk, key = st + (v >> 7) * 16 + 2 * (v & 7), db = (v >> 3) & 15;
        const uint16_t* const r = a.vcache + (static_cast<int64_t>(key) * a.KH + g) * 128 + db * 8;
        x = ld16(r);
        y = ld16(r + static_cast<int64_t>(a.KH) * 128);
    }
}
// Puts a loaded job into the stage in shared memory.
//   Keys:   ks[(tile * 8 + step) * 32 + lane] = the B operand {b0, b1} of the lane (key of the tile = lane / 4) for
//           one score instruction (one 8-byte load).
//   Values: vs[((block * 8 + pair of column tiles) * 32 + lane) * 4 + ..] = the B operands {b0, b1} of two value
//           instructions (column tiles 2 n, 2 n + 1) of the lane (one 16-byte load).
__device__ __forceinline__ void a4_job_store(int jb, int njk, const uint4& x, const uint4& y, uint64_t* ks, uint32_t* vs) {
    const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, yw[4] = {y.x, y.y, y.z, y.w};
    if (jb < njk) {
        uint64_t* const d = ks + ((jb >> 6) * 8 + ((jb >> 3) & 7)) * 32 + (jb & 7) * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = static_cast<uint64_t>(xw[i]) | (static_cast<uint64_t>(yw[i]) << 32);
    } else {
        const int v = jb - njk, blk = v >> 7, db = (v >> 3) & 15, kp = v & 7;
        // The word of dimension 8 db + e and the keys (2 kp, 2 kp + 1): lane (e, kp mod 4), instruction db, operand
        // b0 (kp < 4) or b1.
        uint32_t* const d = vs + ((blk * 8 + (db >> 1)) * 32 + (kp & 3)) * 4 + (db & 1) * 2 + (kp >> 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d[(2 * i) * 16] = (xw[i] & 0xffffu) | (yw[i] << 16);
            d[(2 * i + 1) * 16] = (xw[i] >> 16) | (yw[i] & 0xffff0000u);
        }
    }
}

// Score product of NT tiles of 8 keys: NT accumulator chains of 8 instructions, in turn (ascending dimension).
// qs: the A operand of this lane for step 0 (step s: qs[32 s]). kb: the B operand of this lane for tile 0, step 0.
template <int NT>
__device__ __forceinline__ void a4_dots(float (*acc)[4], const uint4* qs, const uint64_t* kb, bool run) {
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    if (!run) return;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint4 q = qs[32 * s];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint64_t b = kb[(t * 8 + s) * 32];
            mxk::mma_bf16(acc[t], q.x, q.y, q.z, q.w, static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
        }
    }
}

// The arithmetic of the far sweeps 2 and 3 with fewer instructions and the same bits as the helpers of the
// reference kernel (mxk::attn2_logit, mxk::attn2_prob). Measured on the first form of the far kernels: this
// arithmetic, not the tensor cores, was the largest part of the time (docs/idea-log-N7.md).
//
// (1) Rounding. For a value that is not a NaN, mx::f32_to_bf16 is (u + 0x7fff + ((u >> 16) & 1)) >> 16 on the bits
//     u; a4_rne gives these 16 bits in the upper half of an FP32 (the value of bf16_to_f32 of them). It has no NaN test.
// (2) The far logit l = bf16(bf16(bf16(dot) * scaling)): when dot is not a NaN and 0 < scaling < infinity, no step
//     makes a NaN, each rounding is (1), and the third rounding is the identity (the lower half of the bits is 0,
//     so the add has no carry). a4_logits tests the 4 dots of a lane and tile with one sum (a NaN in a dot, or
//     +infinity and -infinity together, make the sum a NaN) and uses mxk::attn2_logit when the test fails.
// (3) The probability p = bf16(e / S), e = expf(l - m): with rs = 1 / S (one true division per row, S in
//     2^-100 .. 2^100, else rs is a NaN) the product e * rs is within 7 FP32 steps of the rounded quotient
//     [C: rs = (1 / S)(1 + d1), fl(e * rs) = (e / S)(1 + d1)(1 + d2), |d1|, |d2| <= 2^-24, so the product is within
//     2^-23 of the true quotient and within 1.5 * 2^-23 of the rounded quotient: 3 steps in one binade, 6 steps over
//     a power of two; a subnormal result: 1 step]. When the lower 16 bits of the product are more than 8 steps from
//     the rounding point 0x8000 and the product is finite, the quotient is on the same side of the rounding point
//     and has the same BF16 value. Else (17 of 65,536 values, and each value that is not finite) the true division
//     and mx::f32_to_bf16 run.
__device__ __forceinline__ uint32_t a4_rne(uint32_t u) { return (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; }
// The far logits of the 4 dots d[2 * row + key] of one lane and tile, as FP32 values (BF16 values), by rule (2).
// Returns false when the rule does not hold for these dots: the values of lf are then not valid.
__device__ __forceinline__ bool a4_logits(const float* d, float scaling, bool scal_ok, float* lf) {
    const float chk = (d[0] + d[1]) + (d[2] + d[3]);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const float y = mx::bits_to_f32(a4_rne(mx::f32_to_bits(d[v]))) * scaling;
        lf[v] = mx::bits_to_f32(a4_rne(mx::f32_to_bits(y)));
    }
    return scal_ok && chk == chk;
}
// Sweep 2 of one far block: adds the block sum of each of the two rows of the lane to S (the statements of
// a3r_sum<kA3rFar> in the same order per value). One test per lane and tile; the hot path has no branch.
__device__ __forceinline__ void a4_sum(const float (*acc)[4], float scaling, bool scal_ok, const float* m, float* S, float* xs, int lane) {
    float y[2][2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lf[4];
        if (!a4_logits(acc[half], scaling, scal_ok, lf)) {
#pragma unroll
            for (int v = 0; v < 4; ++v) lf[v] = mx::bf16_to_f32(mxk::attn2_logit(acc[half][v], scaling, false, static_cast<uint16_t>(0)));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float t = expf(lf[2 * i] - m[i]) + expf(lf[2 * i + 1] - m[i]);   // (e[2 lt] + e[2 lt + 1]) of mxk::attn2_sum16
            t = t + a3r_xchg(t, 1, xs, lane);                                // the sum of 4 keys
            t = t + a3r_xchg(t, 2, xs, lane);                                // the sum of the 8 keys of the tile
            y[i][half] = t;
        }
    }
    S[0] = S[0] + (y[0][0] + y[0][1]);
    S[1] = S[1] + (y[1][0] + y[1][1]);
}
// The reciprocal of S for a4_probs, or a NaN when the product rule of (3) does not hold for this S.
__device__ __forceinline__ float a4_recip(float S) { return (S >= 7.888609e-31f && S <= 1.2676506e30f) ? 1.0f / S : mx::bits_to_f32(0x7fc00000u); }
// True when rule (3) gives the BF16 value of the quotient from the bits u of the product e * rs.
__device__ __forceinline__ bool a4_prod_ok(uint32_t u) { return u < 0x7f800000u && ((u - 0x7ff8u) & 0xffffu) > 16u; }
// One probability: the bits of mxk::attn2_prob for the logit lf (an FP32 with a BF16 value).
__device__ __forceinline__ uint32_t a4_prob(float lf, float m, float S, float rs) {
    const float e = expf(lf - m);
    const uint32_t u = mx::f32_to_bits(e * rs);
    if (a4_prod_ok(u)) return a4_rne(u) >> 16;
    return static_cast<uint32_t>(mx::f32_to_bf16(e / S));
}
// Sweep 3 of one far block: the A operand of the value instruction (the layout of a3r_probs). The 4 values of a
// lane and tile are made by the rules (2) and (3) with no branch; one test per lane and tile then sends the 4
// values to the helpers of the reference kernel when a rule did not hold for one of them.
__device__ __forceinline__ void a4_probs(const float (*acc)[4], float scaling, bool scal_ok, const float* m, const float* S, const float* rs,
                                          uint32_t* pa) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lf[4];
        uint32_t pr[4];
        bool ok = a4_logits(acc[half], scaling, scal_ok, lf);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint32_t u = mx::f32_to_bits(expf(lf[v] - m[v >> 1]) * rs[v >> 1]);
            ok = ok & a4_prod_ok(u);
            pr[v] = a4_rne(u) >> 16;
        }
        if (!ok) {
#pragma unroll
            for (int v = 0; v < 4; ++v)
                pr[v] = mxk::attn2_prob(mxk::attn2_logit(acc[half][v], scaling, false, static_cast<uint16_t>(0)), m[v >> 1], S[v >> 1]);
        }
        pa[2 * half] = pr[0] | (pr[1] << 16);
        pa[2 * half + 1] = pr[2] | (pr[3] << 16);
    }
}

// Grid (KH, mx::attn4_blocks(rows, RT)); 96 RT threads; dynamic shared memory mx::attn4_smem(SWEEP, RT, NBK).
// SWEEP 1, 2, 3: see the head of this file. NBK: blocks of 16 keys of one stage (nfar is a multiple of 16 NBK).
template <int SWEEP, int RT, int NBK>
__global__ void __launch_bounds__(96 * RT, RT >= 6 ? 1 : (RT >= 3 ? 2 : 3)) k_fast_attn4f(FastAttn4Args p) {
    constexpr int NW = 3 * RT, NTHR = 32 * NW, KS = 16 * NBK;
    constexpr int NJK = NBK * 128;                       // key jobs of one stage
    constexpr int NJ = SWEEP == 3 ? 2 * NJK : NJK;       // and its value jobs
    constexpr int JPT = (NJ + NTHR - 1) / NTHR;          // jobs of one thread
    constexpr int BG = (SWEEP != 3 && NBK % 2 == 0) ? 2 : 1;   // blocks of one group of score chains
    constexpr int QB = NW * 4096, KB = NBK * 4096;
#ifdef __CUDACC__
    extern __shared__ __align__(16) unsigned char a4_smem[];
    float* const xs = nullptr;
#else
    alignas(16) static unsigned char a4_smem[QB + 2 * KB];
    static float xb[NW][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    uint4* const Qs = reinterpret_cast<uint4*>(a4_smem);                  // [warp][step][lane]: the 4 A words
    uint64_t* const Ks = reinterpret_cast<uint64_t*>(a4_smem + QB);       // [tile][step][lane]
    uint32_t* const Vs = reinterpret_cast<uint32_t*>(a4_smem + QB + KB);  // [block][pair of column tiles][lane][4]
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int row0 = (static_cast<int>(blockIdx.y) * RT + w / 3) * 16;   // first chunk row of the tile of this warp
    const bool wlive = row0 < p.rows;
    const bool no_dot = (p.abl & 1) != 0, no_elem = (p.abl & 2) != 0, no_val = (p.abl & 4) != 0, no_load = (p.abl & 8) != 0;
    // The two rows of the lane: rows lg and lg + 8 of the tile. A row outside the chunk is dead: zero query
    // operand, no store; it reads m and S of the first row of the tile (values that are not used, H1).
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
    float m[2] = {0.0f, 0.0f}, S[2] = {0.0f, 0.0f};
    if (SWEEP >= 2) {
        m[0] = p.ms[2 * rid[0]];
        m[1] = p.ms[2 * rid[1]];
    }
    if (SWEEP == 3) {
        S[0] = p.ms[2 * rid[0] + 1];
        S[1] = p.ms[2 * rid[1] + 1];
    }
    const float rs[2] = {a4_recip(S[0]), a4_recip(S[1])};
    const bool scal_ok = a.scaling > 0.0f && a.scaling < INFINITY;
    const uint4* const qs = Qs + w * 256 + lane;
    const int nst = p.nfar / KS;
    uint4 jx[JPT], jy[JPT];

// Loads the jobs of this thread for the stage at key st into registers.
#define MX_A4_LOAD(st)                                                                   \
    do {                                                                                 \
        _Pragma("unroll") for (int it = 0; it < JPT; ++it) {                             \
            const int jb = tid + it * NTHR;                                              \
            jx[it] = jy[it] = uint4{0u, 0u, 0u, 0u};                                     \
            if (jb < NJ && !no_load) a4_job_load(a, g, (st), jb, NJK, jx[it], jy[it]);   \
        }                                                                                \
    } while (0)
// Puts the loaded jobs into the stage in shared memory.
#define MX_A4_STORE()                                                                    \
    do {                                                                                 \
        _Pragma("unroll") for (int it = 0; it < JPT; ++it) {                             \
            const int jb = tid + it * NTHR;                                              \
            if (jb < NJ) a4_job_store(jb, NJK, jx[it], jy[it], Ks, Vs);                  \
        }                                                                                \
    } while (0)

    MX_A4_LOAD(0);
    MX_A4_STORE();
    __syncthreads();
    float rawmax[2] = {-INFINITY, -INFINITY};
    float o[16][4];   // the value accumulators of the lane (sweep 3)
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    for (int st = 0; st < nst; ++st) {
        const bool more = st + 1 < nst;
        if (more) MX_A4_LOAD((st + 1) * KS);
        if (wlive) {
#pragma unroll
            for (int b0 = 0; b0 < NBK; b0 += BG) {
                float acc[2 * BG][4];
                a4_dots<2 * BG>(acc, qs, Ks + (2 * b0) * 256 + lane, !no_dot);
#pragma unroll
                for (int bb = 0; bb < BG; ++bb) {
                    if (SWEEP == 1) {
                        a3r_max<kA3rFar>(acc + 2 * bb, a.scaling, 0, nullptr, nullptr, a.extent, nullptr, nullptr, rawmax);
                    } else if (SWEEP == 2) {
                        if (no_elem) {
                            S[0] = S[0] + (acc[2 * bb][0] + acc[2 * bb + 1][1]);
                            S[1] = S[1] + (acc[2 * bb][2] + acc[2 * bb + 1][3]);
                        } else {
                            a4_sum(acc + 2 * bb, a.scaling, scal_ok, m, S, xs, lane);
                        }
                    } else {
                        uint32_t pa[4];
                        if (no_elem) {
                            pa[0] = mx::f32_to_bits(acc[2 * bb][0]);
                            pa[1] = mx::f32_to_bits(acc[2 * bb][2]);
                            pa[2] = mx::f32_to_bits(acc[2 * bb + 1][1]);
                            pa[3] = mx::f32_to_bits(acc[2 * bb + 1][3]);
                        } else {
                            a4_probs(acc + 2 * bb, a.scaling, scal_ok, m, S, rs, pa);
                        }
                        if (!no_val) {
                            const uint4* const vb = reinterpret_cast<const uint4*>(Vs) + (b0 + bb) * 256 + lane;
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
            }
        }
        __syncthreads();
        if (more) MX_A4_STORE();
        __syncthreads();
    }
#undef MX_A4_LOAD
#undef MX_A4_STORE
    if (!wlive) return;
    if (SWEEP == 1) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float t = rawmax[i];
            t = fmaxf(t, a3r_xchg(t, 1, xs, lane));
            t = fmaxf(t, a3r_xchg(t, 2, xs, lane));
            if (lt == 0 && rlive[i]) p.ms[2 * rid[i]] = t;
        }
    } else if (SWEEP == 2) {
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (lt == 0 && rlive[i]) p.ms[2 * rid[i] + 1] = S[i];
    } else {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!rlive[i]) continue;
            float* const od = p.oacc + rid[i] * 128 + 2 * lt;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                od[8 * nt] = o[nt][2 * i];
                od[8 * nt + 1] = o[nt][2 * i + 1];
            }
        }
    }
}

}  // namespace mxn
