// Attention kernel for the LOCAL layers of a prefill chunk with version 2 of the attention numerics (node N8).
// It replaces mxn::k_fast_attn3r for a layer with a window (window > 0) and gives the same bits as the reference
// kernel mxk::k_attn_v2 for each output value. Design, bound and numbers: docs/idea-log-N8.md.
//
// Reference order of one output value (docs/ARCHITECTURE.md section 4.1; the head of kernels/fast_nodes_attn3r.cuh
// has the same list): the score accumulator from 0 through 8 instructions in ascending dimension; the logit
// bf16(bf16(bf16(dot) * scaling) + rel[distance]); m; the block sums of 16 absolute key positions added in
// ascending block, then expf(sink - m); p = bf16(expf(l - m) / S); one value instruction per block in ascending
// block; the gate and the last rounding. Each statement of one output value is here in that order.
//
// Why a new kernel (docs/idea-log-N8.md section 1): k_fast_attn3r has CTAs of 32 rows with 158 to 160 registers
// (2 CTAs on one SM and a second wave), each CTA reads all keys of its window again, a stage is loaded after the
// products of the stage before it, and each value has the helpers of the reference kernel (a NaN test per
// rounding, one FP32 division). This kernel takes the CTA structure of the far kernels of node N7
// (kernels/fast_nodes_attn4.cuh):
//   - one CTA = (KV group, 16 RT positions of the absolute position grid), 3 RT warps; one warp = one head x one
//     tile of 16 positions 16 n .. 16 n + 15. RT = 6: one CTA of 18 warps on one SM, one wave for 2,048 rows.
//     The compiler gives a CTA of 576 threads 96 registers per thread; the kernel needs more in sweep 3 (64
//     value accumulators), so that sweep has stack loads (docs/idea-log-N8.md section 4: the count per shape);
//   - the three sweeps of the definition in ONE launch (m and S stay in registers);
//   - the keys and values of the NEXT stage are loaded into registers before the products of the present stage;
//   - the query operand is in shared memory; the key operand of one instruction is one 8-byte load, the value
//     operand of two instructions is one 16-byte load (the stage layouts of the far kernels);
//   - block kinds per warp. The tile n of a layer with window W reads the blocks of 16 keys n - W / 16 .. n. A
//     block is NEAR when each of its keys is in the key range of each of the 16 grid rows of the tile and has a
//     relative term (63 of the 65 blocks for W = extent = 1,024). A near block has no test per key and the lean
//     arithmetic below. Each other block (the window edge, the block of the rows, the first rows of a sequence)
//     runs on the helpers of k_fast_attn3r for a general block (a test per key).
//
// Lean arithmetic of a near block, same bits as mxk::attn2_logit and mxk::attn2_prob:
//   (1) mxn::a4_rne is mx::f32_to_bf16 for a value that is not a NaN (proof: kernels/fast_nodes_attn4.cuh).
//   (2) The near logit l = bf16(y), y = bf16(bf16(dot) * scaling) + rel. When dot is not a NaN and
//       0 < scaling < infinity, bf16(dot) and the product are not a NaN; y is a NaN only when rel is a NaN or the
//       add is infinity - infinity. a5_logits adds the 4 dots and the 4 values y of a lane and tile to one sum:
//       the sum is a NaN when one of them is a NaN (and in some cases with two infinities of different sign,
//       which is safe). Then, and when the scaling is not usable, mxk::attn2_logit runs for the 4 values.
//   (3) The probability: rule (3) of kernels/fast_nodes_attn4.cuh (the product with 1 / S, the true division
//       near a rounding point and for each value that is not finite), with no change.
// Hypotheses H1 and H2 of docs/ARCHITECTURE.md are used as in k_fast_attn3r: a dead row of a tile does not
// change the other rows; a key with p = +0 can have any finite value operand.
// Conditions (checked by the launch code): window > 0, H = 3 KH, head width 128, mx::attn5_ok, mx::key_runs_ok,
// 16-byte addresses of the keys and the values.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "engine/fast_nodes_attn5.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
#include "kernels/fast_nodes_attn4.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxn {

struct FastAttn5Args {
    mxk::AttnArgs a;   // the arguments of the reference kernel (scratch is not used)
    int rows;          // rows of the chunk
    int abl;           // measurement only (wrong output): 1 = stop after sweep 1, 2 = stop after sweep 2. The engine passes 0.
};

// Row of key j (KV group g): a chunk row (j >= pos0) or the cache slot of j. st: the first key of the stage of
// j; ss: the cache slot of st (st mod cap). The stage has at most 96 keys and cap >= 96 (mx::attn5_ok).
__device__ __forceinline__ const uint16_t* a5_row(const uint16_t* cache, const uint16_t* chunk, int j, int st, int ss, int pos0, int cap, int KH, int g) {
    if (j >= pos0) return chunk + (static_cast<int64_t>(j - pos0) * KH + g) * 128;
    int sl = ss + (j - st);
    if (sl >= cap) sl -= cap;
    if (sl >= cap) sl -= cap;
    return cache + (static_cast<int64_t>(sl) * KH + g) * 128;
}
// Load job jb of the stage that starts at key st (the jobs of mxn::a4_job_load). A key outside ulo .. pl (the
// keys of the CTA) gives zeros and no load.
__device__ __forceinline__ void a5_job_load(const mxk::AttnArgs& a, int g, int st, int ss, int pos0, int cap, int ulo, int pl, int jb, int njk,
                                             uint4& x, uint4& y) {
    x = y = uint4{0u, 0u, 0u, 0u};
    if (jb < njk) {
        const int key = st + (jb >> 6) * 8 + (jb & 7), s = (jb >> 3) & 7;
        if (key >= ulo && key <= pl) {
            const uint16_t* const r = a5_row(a.kcache, a.kc, key, st, ss, pos0, cap, a.KH, g) + s * 16;
            x = ld16(r);
            y = ld16(r + 8);
        }
    } else {
        const int v = jb - njk, key = st + (v >> 7) * 16 + 2 * (v & 7), db = (v >> 3) & 15;
        if (key >= ulo && key <= pl) x = ld16(a5_row(a.vcache, a.vc, key, st, ss, pos0, cap, a.KH, g) + db * 8);
        if (key + 1 >= ulo && key + 1 <= pl) y = ld16(a5_row(a.vcache, a.vc, key + 1, st, ss, pos0, cap, a.KH, g) + db * 8);
    }
}

// The near logits of the 4 dots d[2 * row + key] of one lane and tile, as FP32 values (BF16 values), by rule (2).
// r0, r1: the relative term of key 0 of the tile for the two rows of the lane (key n: r[-n]).
// Returns false when the rule does not hold for these values: lf is then not valid.
__device__ __forceinline__ bool a5_logits(const float* d, float scaling, bool scal_ok, const uint16_t* r0, const uint16_t* r1, float* lf) {
    float chk = (d[0] + d[1]) + (d[2] + d[3]);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const uint16_t* const r = v < 2 ? r0 : r1;
        float y = mx::bits_to_f32(a4_rne(mx::f32_to_bits(d[v]))) * scaling;
        y = mx::bits_to_f32(a4_rne(mx::f32_to_bits(y))) + mx::bits_to_f32(static_cast<uint32_t>(r[-(v & 1)]) << 16);
        chk = chk + y;
        lf[v] = mx::bits_to_f32(a4_rne(mx::f32_to_bits(y)));
    }
    return scal_ok && chk == chk;
}
// The 4 logits of one lane and tile of a near block: rule (2), or the helper of the reference kernel.
__device__ __forceinline__ void a5_logits_any(const float* d, float scaling, bool scal_ok, const uint16_t* r0, const uint16_t* r1, float* lf) {
    if (a5_logits(d, scaling, scal_ok, r0, r1, lf)) return;
#pragma unroll
    for (int v = 0; v < 4; ++v) lf[v] = mx::bf16_to_f32(mxk::attn2_logit(d[v], scaling, true, (v < 2 ? r0 : r1)[-(v & 1)]));
}
// Sweep 1 of one near block: the maximum of the logits of the two rows of the lane (a NaN is left out, as in
// a3r_max). r0, r1: the relative term of key 0 of the first tile of the block (tile `half`: r - 8 half).
__device__ __forceinline__ void a5_max(const float (*acc)[4], float scaling, bool scal_ok, const uint16_t* r0, const uint16_t* r1, float* lmax) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lf[4];
        a5_logits_any(acc[half], scaling, scal_ok, r0 - 8 * half, r1 - 8 * half, lf);
        lmax[0] = fmaxf(lmax[0], fmaxf(lf[0], lf[1]));
        lmax[1] = fmaxf(lmax[1], fmaxf(lf[2], lf[3]));
    }
}
// Sweep 2 of one near block: adds the block sum of each of the two rows to S (the statements of
// a3r_sum<kA3rNear> in the same order per value).
__device__ __forceinline__ void a5_sum(const float (*acc)[4], float scaling, bool scal_ok, const uint16_t* r0, const uint16_t* r1, const float* m,
                                        float* S, float* xs, int lane) {
    float y[2][2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lf[4];
        a5_logits_any(acc[half], scaling, scal_ok, r0 - 8 * half, r1 - 8 * half, lf);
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
// Sweep 3 of one near block: the A operand of the value instruction (the layout of a3r_probs). The 4 values of
// a lane and tile are made by the rules (2) and (3) with no branch; one test per lane and tile then sends the
// 4 values to the helpers of the reference kernel when a rule did not hold for one of them.
__device__ __forceinline__ void a5_probs(const float (*acc)[4], float scaling, bool scal_ok, const uint16_t* r0, const uint16_t* r1, const float* m,
                                          const float* S, const float* rs, uint32_t* pa) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lf[4];
        uint32_t pr[4];
        const uint16_t* const q0 = r0 - 8 * half;
        const uint16_t* const q1 = r1 - 8 * half;
        bool ok = a5_logits(acc[half], scaling, scal_ok, q0, q1, lf);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint32_t u = mx::f32_to_bits(expf(lf[v] - m[v >> 1]) * rs[v >> 1]);
            ok = ok & a4_prod_ok(u);
            pr[v] = a4_rne(u) >> 16;
        }
        if (!ok) {
#pragma unroll
            for (int v = 0; v < 4; ++v)
                pr[v] = mxk::attn2_prob(mxk::attn2_logit(acc[half][v], scaling, true, (v < 2 ? q0 : q1)[-(v & 1)]), m[v >> 1], S[v >> 1]);
        }
        pa[2 * half] = pr[0] | (pr[1] << 16);
        pa[2 * half + 1] = pr[2] | (pr[3] << 16);
    }
}

// Grid (KH, mx::attn5_blocks(pos0, rows, RT)); 96 RT threads; dynamic shared memory mx::attn5_smem(RT, NBA, NBV).
// NBA: blocks of 16 keys of one stage of sweeps 1 and 2; NBV: the same for sweep 3 (with the value stage).
template <int RT, int NBA, int NBV>
__global__ void __launch_bounds__(96 * RT, RT >= 6 ? 1 : (RT >= 3 ? 2 : 3)) k_fast_attn5(FastAttn5Args p) {
    constexpr int NW = 3 * RT, NTHR = 32 * NW;
    constexpr int QB = NW * 4096;                                        // bytes of the query operands; then one stage (mx::attn5_smem)
    constexpr int JA = (NBA * 128 + NTHR - 1) / NTHR, JV = (2 * NBV * 128 + NTHR - 1) / NTHR;
    constexpr int JMAX = JA > JV ? JA : JV;                              // load jobs of one thread
    constexpr int BGA = NBA % 2 == 0 ? 2 : 1;                            // blocks of one group of score chains, sweeps 1 and 2
#ifdef __CUDACC__
    extern __shared__ __align__(16) unsigned char a5_smem[];
    float* const xs = nullptr;
#else
    alignas(16) static unsigned char a5_smem[QB + (NBA > 2 * NBV ? NBA : 2 * NBV) * 4096];
    static float xb[NW][32];
    float* const xs = xb[threadIdx.x >> 5];
#endif
    uint4* const Qs = reinterpret_cast<uint4*>(a5_smem);                          // [warp][step][lane]: the 4 A words
    uint64_t* const Ks = reinterpret_cast<uint64_t*>(a5_smem + QB);               // [tile][step][lane]
    uint32_t* const Vs = reinterpret_cast<uint32_t*>(a5_smem + QB + NBV * 4096);  // sweep 3: [block][pair of column tiles][lane][4]
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int pos0 = static_cast<int>(a.pos0), pend = pos0 + p.rows - 1, extent = a.extent, cap = static_cast<int>(a.cap);
    const int cta0 = (pos0 / 16 + static_cast<int>(blockIdx.y) * RT) * 16;         // first grid position of the CTA
    const int pf = cta0 > pos0 ? cta0 : pos0;                                     // first and last live position of the CTA
    const int pl = cta0 + 16 * RT - 1 < pend ? cta0 + 16 * RT - 1 : pend;
    const int ulo = static_cast<int>(mx::key_range(pf, a.window).lo);             // the keys of the CTA: ulo .. pl
    // The tile of this warp: positions w0 .. w0 + 15; live positions wf .. wl (none: wf > wl).
    const int w0 = cta0 + 16 * (w / 3);
    const int wf = w0 > pos0 ? w0 : pos0, wl = w0 + 15 < pend ? w0 + 15 : pend;
    const bool wlive = wf <= wl;
    const int clo = wlive ? static_cast<int>(mx::key_range(wf, a.window).lo) >> 4 : 0;   // first and last block of the warp
    const int chi = w0 >> 4;
    const int lohi = static_cast<int>(mx::key_range(w0 + 15, a.window).lo);             // largest first key of the 16 grid rows
    // The two rows of the lane: grid positions w0 + lg and w0 + lg + 8. A position outside the chunk is dead: zero
    // query operand, no store; it reads the inputs of a live row (values that are not used, H1).
    int rpos[2], rl[2];
    bool rlive[2];
    int64_t rid[2];
    const uint16_t* re[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        rpos[i] = w0 + lg + 8 * i;
        rl[i] = static_cast<int>(mx::key_range(rpos[i], a.window).lo);
        rlive[i] = rpos[i] >= pos0 && rpos[i] <= pend;
        const int pr = rlive[i] ? rpos[i] : (wlive ? wf : pf);
        rid[i] = static_cast<int64_t>(pr - pos0) * a.H + g * kAttnGroupHeads + w % 3;
        re[i] = a.rel + rid[i] * extent;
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
    const float sink[2] = {mx::bf16_to_f32(a.sink[rid[0]]), mx::bf16_to_f32(a.sink[rid[1]])};
    const bool scal_ok = a.scaling > 0.0f && a.scaling < INFINITY;
    const uint4* const qs = Qs + w * 256 + lane;
    float m[2] = {0.0f, 0.0f}, S[2] = {0.0f, 0.0f}, rs[2] = {0.0f, 0.0f};
    float lmax[2] = {-INFINITY, -INFINITY}, rawmax[2] = {-INFINITY, -INFINITY};
    uint4 jx[JMAX], jy[JMAX];

// Loads the jobs of this thread for the stage at key st_ (cache slot ss_) into registers.
#define MX_A5_LOAD(NJK_, NJ_, JPT_, st_, ss_)                                                                          \
    do {                                                                                                               \
        _Pragma("unroll") for (int it = 0; it < (JPT_); ++it) {                                                        \
            const int jb = tid + it * NTHR;                                                                            \
            jx[it] = jy[it] = uint4{0u, 0u, 0u, 0u};                                                                   \
            if (jb < (NJ_)) a5_job_load(a, g, (st_), (ss_), pos0, cap, ulo, pl, jb, (NJK_), jx[it], jy[it]);           \
        }                                                                                                              \
    } while (0)
// Puts the loaded jobs into the stage in shared memory (the layouts of mxn::a4_job_store).
#define MX_A5_STORE(NJK_, NJ_, JPT_)                                                                                   \
    do {                                                                                                               \
        _Pragma("unroll") for (int it = 0; it < (JPT_); ++it) {                                                        \
            const int jb = tid + it * NTHR;                                                                            \
            if (jb < (NJ_)) a4_job_store(jb, (NJK_), jx[it], jy[it], Ks, Vs);                                          \
        }                                                                                                              \
    } while (0)
// One sweep (SW_ = 1, 2 or 3) over the keys of the CTA in stages of NB_ blocks on the absolute key grid, with
// BG_ blocks in one group of score chains. A warp makes the blocks clo .. chi of its tile, in ascending block.
#define MX_A5_SWEEP(SW_, NB_, BG_)                                                                                     \
    do {                                                                                                               \
        constexpr int KS_ = 16 * (NB_), NJK_ = (NB_) * 128, NJ_ = (SW_) == 3 ? 2 * NJK_ : NJK_;                        \
        constexpr int JPT_ = (NJ_ + NTHR - 1) / NTHR;                                                                  \
        int st_ = ulo / KS_ * KS_;                                                                                     \
        int ss_ = st_ % cap;                                                                                           \
        MX_A5_LOAD(NJK_, NJ_, JPT_, st_, ss_);                                                                         \
        MX_A5_STORE(NJK_, NJ_, JPT_);                                                                                  \
        __syncthreads();                                                                                               \
        for (; st_ <= pl; st_ += KS_) {                                                                                \
            const bool more_ = st_ + KS_ <= pl;                                                                        \
            ss_ += KS_;                                                                                                \
            if (ss_ >= cap) ss_ -= cap;                                                                                \
            if (ss_ >= cap) ss_ -= cap;                                                                                \
            if (more_) MX_A5_LOAD(NJK_, NJ_, JPT_, st_ + KS_, ss_);                                                    \
            const int c0_ = st_ >> 4;                                                                                  \
            if (wlive && c0_ + (NB_) - 1 >= clo && c0_ <= chi) {                                                       \
                _Pragma("unroll") for (int b0_ = 0; b0_ < (NB_); b0_ += (BG_)) {                                       \
                    if (c0_ + b0_ + (BG_) - 1 < clo || c0_ + b0_ > chi) continue;                                      \
                    float acc[2 * (BG_)][4];                                                                           \
                    a4_dots<2 * (BG_)>(acc, qs, Ks + (2 * b0_) * 256 + lane, true);                                    \
                    _Pragma("unroll") for (int bb_ = 0; bb_ < (BG_); ++bb_) {                                          \
                        const int c = c0_ + b0_ + bb_;                                                                 \
                        if (c < clo || c > chi) continue;                                                              \
                        const float (*const ac)[4] = acc + 2 * bb_;                                                    \
                        const int j0 = 16 * c + 2 * lt;                                                                \
                        const bool near_ = 16 * c >= lohi && 16 * c + 15 <= w0 && w0 + 15 - 16 * c < extent;           \
                        const uint16_t* const r0 = re[0] + (rpos[0] - j0);                                             \
                        const uint16_t* const r1 = re[1] + (rpos[1] - j0);                                             \
                        if ((SW_) == 1) {                                                                              \
                            if (near_) a5_max(ac, a.scaling, scal_ok, r0, r1, lmax);                                   \
                            else a3r_max<kA3rGeneral>(ac, a.scaling, j0, rpos, rl, extent, re, lmax, rawmax);          \
                        } else if ((SW_) == 2) {                                                                       \
                            if (near_) a5_sum(ac, a.scaling, scal_ok, r0, r1, m, S, xs, lane);                         \
                            else a3r_sum<kA3rGeneral>(ac, a.scaling, j0, rpos, rl, extent, re, m, S, xs, lane);        \
                        } else {                                                                                       \
                            uint32_t pa[4];                                                                            \
                            if (near_) a5_probs(ac, a.scaling, scal_ok, r0, r1, m, S, rs, pa);                         \
                            else a3r_probs<kA3rGeneral>(ac, a.scaling, j0, rpos, rl, extent, re, m, S, pa);            \
                            const uint4* const vb = reinterpret_cast<const uint4*>(Vs) + (b0_ + bb_) * 256 + lane;     \
                            _Pragma("unroll") for (int n2 = 0; n2 < 8; ++n2) {                                         \
                                const uint4 v = vb[32 * n2];                                                           \
                                mxk::mma_bf16(o[2 * n2], pa[0], pa[1], pa[2], pa[3], v.x, v.y);                        \
                                mxk::mma_bf16(o[2 * n2 + 1], pa[0], pa[1], pa[2], pa[3], v.z, v.w);                    \
                            }                                                                                          \
                        }                                                                                              \
                    }                                                                                                  \
                }                                                                                                      \
            }                                                                                                          \
            __syncthreads();                                                                                           \
            if (more_) MX_A5_STORE(NJK_, NJ_, JPT_);                                                                   \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    } while (0)

    // The value accumulators of the lane. Only sweep 3 uses them (the sweeps 1 and 2 hold the constant 0).
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    // ---- sweep 1: the maximum m of each row ---------------------------------------------------------------------
    MX_A5_SWEEP(1, NBA, BGA);
    if (wlive) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float t = lmax[i];
            t = fmaxf(t, a3r_xchg(t, 1, xs, lane));
            t = fmaxf(t, a3r_xchg(t, 2, xs, lane));
            m[i] = fmaxf(t, sink[i]);
        }
    }
    if (p.abl == 1) return;
    // ---- sweep 2: the sum S of each row -------------------------------------------------------------------------
    MX_A5_SWEEP(2, NBA, BGA);
    S[0] = S[0] + expf(sink[0] - m[0]);
    S[1] = S[1] + expf(sink[1] - m[1]);
    rs[0] = a4_recip(S[0]);
    rs[1] = a4_recip(S[1]);
    if (p.abl == 2) return;
    // ---- sweep 3: probabilities and the value product -----------------------------------------------------------
    MX_A5_SWEEP(3, NBV, 1);
#undef MX_A5_SWEEP
#undef MX_A5_STORE
#undef MX_A5_LOAD
    if (!wlive) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (!rlive[i]) continue;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d = 8 * nt + 2 * lt;
            const uint32_t gw = mxk::ld_pair(a.gate + rid[i] * 128 + d);
            const uint32_t r0 = mxk::attn2_out(o[nt][2 * i], static_cast<uint16_t>(gw & 0xffffu));
            const uint32_t r1 = mxk::attn2_out(o[nt][2 * i + 1], static_cast<uint16_t>(gw >> 16));
            *reinterpret_cast<uint32_t*>(a.out + rid[i] * 128 + d) = r0 | (r1 << 16);
        }
    }
}

}  // namespace mxn
