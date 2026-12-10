// Fast attention kernel for version 2 of the attention numerics (node N4). It replaces mxk::k_attn_v2
// (kernels/ref_kernels.cuh) and gives the same bits for each output value. One launch per layer application.
//
// Reference order of one output value (k_attn_v2; docs/ARCHITECTURE.md section 4.1), kept here:
//   dot_j = 8 tensor-core instructions (m16n8k16, BF16 operands, FP32 accumulator from 0) over the 128 dimensions
//   l_j   = bf16(bf16(bf16(dot_j) * scaling) + rel[distance])          (mxk::attn2_logit)
//   m     = max(max_j l_j, sink)
//   S     = block sums of 16 absolute key positions (mxk::attn2_sum16) added in ascending block, then expf(sink - m)
//   p_j   = bf16(expf(l_j - m) / S)                                    (mxk::attn2_prob)
//   o_d   = one tensor-core instruction per block of 16 absolute key positions, ascending, accumulator from 0
//   out_d = bf16(bf16(o_d) * sigmoid(gate_d))                          (mxk::attn2_out)
// What this kernel uses [H1, H2 of the architecture file; the device compare mode tests them]: the result of one
// output value of the instruction does not depend on the other rows and columns of the tile, and a key with
// p = +0 can have any finite value operand. A step in which a row has only zero probabilities occurs here only
// before the first block of that row, when its accumulator is +0.
//
// Structure. One CTA = (KV group, 32 chunk rows on the absolute position grid: positions 32 n .. 32 n + 31), 6 warps.
// One warp = one head of the group x 16 rows (positions 16 n .. 16 n + 15): the 16 rows of the A operand. A row
// outside the chunk is dead (zero operand, no store). All rows of a warp have the same last block.
//   Pass 1 (logits): the CTA puts 32 keys (BF16) into shared memory; each warp makes 4 column tiles of 8 keys with
//     the query operand in registers; the BF16 logits go to the scratch row of the query
//     (slot = key position - 16 * floor(first key / 16)), the maxima to shared memory.
//   Pass 2 (sums): lane = (row, half): each lane makes the block sums of every second block; the lane of half 0
//     adds them in ascending block.
//   Pass 3 (values): the CTA puts the values of 16 keys, transposed (pairs of keys per dimension), into shared
//     memory; each warp makes the probabilities of its 16 rows x 16 keys from the logits (the A operand) and 16
//     instructions (8 value dimensions each).
// Conditions (checked by the launch code): H = 3 * KH, head width 128, 16-byte addresses of the keys, the values
// and the scratch rows, mx::key_runs_ok.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxn {

// All lanes of the warp reach this point before one of them goes on (a write to shared memory of one lane is
// then visible to the other lanes). The host emulation runs the lanes as threads: its warp barrier is the
// barrier of the tensor-core instruction.
#ifdef __CUDACC__
__device__ __forceinline__ void a3_warp_sync() { __syncwarp(); }
#else
inline void a3_warp_sync() {
    float d0, d1, d2, d3;
    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mx_emu::mma(d0, d1, d2, d3, 0u, 0u, 0u, 0u, 0u, 0u, c);
}
#endif

// Pointer to the first element of KV group g of the key or value at position j (cache slot or chunk row).
__device__ __forceinline__ const uint16_t* a3_kv_row(const uint16_t* cache, const uint16_t* chunk, int64_t j, int64_t pos0, int64_t cap, int KH,
                                                     int g) {
    return mx::key_in_chunk(j, pos0) ? chunk + ((j - pos0) * KH + g) * 128 : cache + (mx::cache_slot(j, cap) * KH + g) * 128;
}

// Grid (KH, mx::attn3_blocks(pos0, rows)); kA3Threads threads.
__global__ void k_fast_attn3(FastAttnArgs p) {
    constexpr int W = mx::kA3Warps, KS = mx::kA3KeyStage, VB = mx::kA3ValBlocks;
    __shared__ uint4 Ksh[KS][16];             // pass 1: keys of one stage, BF16 [key][128 dimensions]
    __shared__ uint32_t Vt[VB][128][8];       // pass 3: values of one block, transposed: [dimension][pair of keys]
    __shared__ float mred[W][2][32];          // maximum logit of the two rows of each lane
    __shared__ float msh[W][16], Ssh[W][16];  // maximum and sum S of each row of the warp
    __shared__ float sbuf[W][32];             // block sums of one step of pass 2
    const mxk::AttnArgs& a = p.a;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lg = lane >> 2, lt = lane & 3;
    const int hh = w % 3;                                         // head of the group
    const int64_t pend = a.pos0 + p.rows - 1;                     // last position of the chunk
    const int64_t cta0 = a.pos0 / mx::kA3Rows * mx::kA3Rows + static_cast<int64_t>(blockIdx.y) * mx::kA3Rows;
    const int64_t pf = cta0 > a.pos0 ? cta0 : a.pos0;             // first and last live position of the CTA
    const int64_t pl = cta0 + mx::kA3Rows - 1 < pend ? cta0 + mx::kA3Rows - 1 : pend;
    const int64_t ulo = mx::key_range(pf, a.window).lo;           // the keys of the CTA: ulo .. pl
    // The rows of this warp: positions w0 .. w0 + 15; live positions wf .. wl (none: wf > wl).
    const int64_t w0 = cta0 + 16 * (w / 3);
    const int64_t wf = w0 > a.pos0 ? w0 : a.pos0, wl = w0 + 15 < pend ? w0 + 15 : pend;
    const bool wlive = wf <= wl;
    const int64_t wlo = wlive ? mx::key_range(wf, a.window).lo : 0;   // the keys of the warp: wlo .. wl
    // The two rows of this lane in the instruction layout: rows lg and lg + 8 of the warp.
    int64_t rpos[2], rlo[2], rbase[2], rid[2];
    bool rlive[2];
    uint16_t* L[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        rpos[i] = w0 + lg + 8 * i;
        rlive[i] = rpos[i] >= a.pos0 && rpos[i] <= pend;
        const int64_t pr = rlive[i] ? rpos[i] : wf;               // a dead row gets the indices of a live row (not used)
        rlo[i] = mx::key_range(pr, a.window).lo;
        rbase[i] = rlo[i] / 16 * 16;
        rid[i] = (pr - a.pos0) * a.H + g * kAttnGroupHeads + hh;
        L[i] = reinterpret_cast<uint16_t*>(a.scratch + rid[i] * a.maxkeys);
    }

    // ---- pass 1: logits -------------------------------------------------------------------------------------
    {
        uint32_t qa[8][4];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int ka = 16 * s + 2 * lt;
            qa[s][0] = rlive[0] ? mxk::ld_pair(a.q + rid[0] * 128 + ka) : 0u;
            qa[s][1] = rlive[1] ? mxk::ld_pair(a.q + rid[1] * 128 + ka) : 0u;
            qa[s][2] = rlive[0] ? mxk::ld_pair(a.q + rid[0] * 128 + ka + 8) : 0u;
            qa[s][3] = rlive[1] ? mxk::ld_pair(a.q + rid[1] * 128 + ka + 8) : 0u;
        }
        const uint16_t* rel[2] = {a.rel + rid[0] * a.extent, a.rel + rid[1] * a.extent};
        float lmax[2] = {-INFINITY, -INFINITY};
        const uint32_t* K32 = reinterpret_cast<const uint32_t*>(&Ksh[0][0]);
        const int64_t ks0 = ulo / KS * KS;
        for (int64_t st = ks0; st <= pl; st += KS) {
            __syncthreads();
            // The loads from device memory first, then the stores to shared memory.
            constexpr int kItems = (KS * 16 + mx::kA3Threads - 1) / mx::kA3Threads;
            uint4 x[kItems];
#pragma unroll
            for (int it = 0; it < kItems; ++it) {
                const int idx = tid + it * mx::kA3Threads;
                x[it] = uint4{0u, 0u, 0u, 0u};
                if (idx < KS * 16) {
                    const int64_t j = st + (idx >> 4);
                    if (j >= ulo && j <= pl) x[it] = ld16(a3_kv_row(a.kcache, a.kc, j, a.pos0, a.cap, a.KH, g) + (idx & 15) * 8);
                }
            }
#pragma unroll
            for (int it = 0; it < kItems; ++it) {
                const int idx = tid + it * mx::kA3Threads;
                if (idx < KS * 16) Ksh[idx >> 4][idx & 15] = x[it];
            }
            __syncthreads();
            if (!wlive || st > wl || st + KS - 1 < wlo) continue;
#pragma unroll 1
            for (int ct = 0; ct < KS / 8; ++ct) {
                const int64_t j8 = st + 8 * ct;
                if (j8 > wl || j8 + 7 < wlo) continue;
                const uint32_t* kb = K32 + (8 * ct + lg) * 64 + lt;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 8; ++s) mxk::mma_bf16(acc, qa[s][0], qa[s][1], qa[s][2], qa[s][3], kb[8 * s], kb[8 * s + 4]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (!rlive[i]) continue;
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int64_t j = j8 + 2 * lt + n;
                        if (j < rlo[i] || j > rpos[i]) continue;
                        const int64_t dist = rpos[i] - j;
                        const uint16_t l = mxk::attn2_logit(acc[2 * i + n], a.scaling, dist < a.extent, dist < a.extent ? rel[i][dist] : static_cast<uint16_t>(0));
                        L[i][j - rbase[i]] = l;
                        lmax[i] = fmaxf(lmax[i], bf16_to_f32(l));
                    }
                }
            }
        }
        mred[w][0][lane] = lmax[0];
        mred[w][1][lane] = lmax[1];
    }
    __syncthreads();
    if (p.abl == 1) return;

    // ---- pass 2: maximum and sum S of each row; lane = (row r, half s) ----------------------------------------
    const int64_t chi = w0 / 16;                // last block of all rows of the warp
    const int64_t clo = wlo / 16;               // first block of the warp
    if (wlive) {
        const int r = lane & 15, s = lane >> 4;
        const int64_t pr = w0 + r;
        const bool live = pr >= a.pos0 && pr <= pend;
        const int64_t prl = live ? pr : wf;
        const int64_t lo = mx::key_range(prl, a.window).lo, base = lo / 16 * 16;
        const int64_t row = (prl - a.pos0) * a.H + g * kAttnGroupHeads + hh;
        const uint16_t* Lr = reinterpret_cast<const uint16_t*>(a.scratch + row * a.maxkeys);
        const float sink = bf16_to_f32(a.sink[row]);
        float m = sink;
#pragma unroll
        for (int i = 0; i < 4; ++i) m = fmaxf(m, mred[w][r >> 3][(r & 7) * 4 + i]);
        float S = 0.0f;
        for (int64_t cb = clo; cb <= chi; cb += 2) {
            const int64_t c = cb + s;
            float bs = 0.0f;
            if (live && c <= chi && c >= base / 16) {
                const uint4 x0 = ld16(Lr + (16 * c - base)), x1 = ld16(Lr + (16 * c - base) + 8);
                const uint32_t wd[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float e[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int64_t j = 16 * c + i;
                    const float l = (i & 1) ? bf_hi(wd[i >> 1]) : bf_lo(wd[i >> 1]);
                    e[i] = (j >= lo && j <= pr) ? expf(l - m) : 0.0f;
                }
                bs = mxk::attn2_sum16(e);
            }
            sbuf[w][lane] = bs;
            a3_warp_sync();
            if (s == 0) S = (S + sbuf[w][r]) + sbuf[w][r + 16];
            a3_warp_sync();
        }
        if (s == 0) {
            msh[w][r] = m;
            Ssh[w][r] = S + expf(sink - m);
        }
        a3_warp_sync();
    }
    if (p.abl == 2) return;

    // ---- pass 3: values -----------------------------------------------------------------------------------------
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    float rm[2] = {0.0f, 0.0f}, rS[2] = {1.0f, 1.0f};
    if (wlive) {
        rm[0] = msh[w][lg];
        rm[1] = msh[w][lg + 8];
        rS[0] = Ssh[w][lg];
        rS[1] = Ssh[w][lg + 8];
    }
    const int64_t cmin = ulo / 16, cmax = pl / 16;
    for (int64_t cs = cmin; cs <= cmax; cs += VB) {
        __syncthreads();
        constexpr int kVItems = (VB * 128 + mx::kA3Threads - 1) / mx::kA3Threads;
        uint4 vx[kVItems], vy[kVItems];
#pragma unroll
        for (int it = 0; it < kVItems; ++it) {
            const int idx = tid + it * mx::kA3Threads;
            vx[it] = vy[it] = uint4{0u, 0u, 0u, 0u};
            if (idx < VB * 128) {
                const int blk = idx >> 7, kp = idx & 7, db = (idx >> 3) & 15;
                const int64_t j0 = 16 * (cs + blk) + 2 * kp;
                if (j0 >= ulo && j0 <= pl) vx[it] = ld16(a3_kv_row(a.vcache, a.vc, j0, a.pos0, a.cap, a.KH, g) + db * 8);
                if (j0 + 1 >= ulo && j0 + 1 <= pl) vy[it] = ld16(a3_kv_row(a.vcache, a.vc, j0 + 1, a.pos0, a.cap, a.KH, g) + db * 8);
            }
        }
#pragma unroll
        for (int it = 0; it < kVItems; ++it) {
            const int idx = tid + it * mx::kA3Threads;
            if (idx < VB * 128) {
                const int blk = idx >> 7, kp = idx & 7, db = (idx >> 3) & 15;
                const uint32_t xw[4] = {vx[it].x, vx[it].y, vx[it].z, vx[it].w}, yw[4] = {vy[it].x, vy[it].y, vy[it].z, vy[it].w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Vt[blk][8 * db + 2 * i][kp] = (xw[i] & 0xffffu) | (yw[i] << 16);
                    Vt[blk][8 * db + 2 * i + 1][kp] = (xw[i] >> 16) | (yw[i] & 0xffff0000u);
                }
            }
        }
        __syncthreads();
        if (!wlive) continue;
#pragma unroll 1
        for (int blk = 0; blk < VB; ++blk) {
            const int64_t c = cs + blk;
            if (c < clo || c > chi) continue;
            // The A operand: probabilities of the rows lg and lg + 8 for the keys 2 lt, 2 lt + 1 (+ 8) of the block.
            uint32_t pa[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint32_t v = 0u;
                    if (rlive[i] && c >= rbase[i] / 16) {
                        const int64_t j = 16 * c + 2 * lt + 8 * half;
                        const uint32_t lw = *reinterpret_cast<const uint32_t*>(L[i] + (j - rbase[i]));
                        const uint32_t p0 = (j >= rlo[i] && j <= rpos[i]) ? mxk::attn2_prob(static_cast<uint16_t>(lw & 0xffffu), rm[i], rS[i]) : 0u;
                        const uint32_t p1 = (j + 1 >= rlo[i] && j + 1 <= rpos[i]) ? mxk::attn2_prob(static_cast<uint16_t>(lw >> 16), rm[i], rS[i]) : 0u;
                        v = p0 | (p1 << 16);
                    }
                    pa[2 * half + i] = v;
                }
            }
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) mxk::mma_bf16(o[nt], pa[0], pa[1], pa[2], pa[3], Vt[blk][8 * nt + lg][lt], Vt[blk][8 * nt + lg][lt + 4]);
        }
    }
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
