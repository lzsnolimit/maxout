// Fused fast attention kernel of the product path (node N2, second round of node P2). It replaces mxk::k_attn
// (kernels/ref_kernels.cuh) and gives the same bits for each output value. One launch per layer application.
//
// Reference order of one output value (k_attn), kept here statement for statement:
//   dot_j   = fmaf chain over the 128 dimensions in ascending order, start 0
//   l_j     = dot_j * scaling, then + rel[distance] when distance < extent
//   m       = max_j l_j                      (a maximum does not depend on the order; the sign of a zero maximum
//                                             does not change exp(l - m) or m + log(s))
//   w_j     = expf(l_j - m)
//   s       = sum of w_j in ascending j, start 0 (FP32 adds)
//   acc_d   = fmaf(w_j, v_j[d], acc_d) in ascending j, start 0
//   out_d   = bf16(((acc_d / s) * sigmoid(gate_d)) * sigmoid((m + logf(s)) - sink))
//
// Structure: the two sums are FP32 matrix products with a fixed order of the adds (the tensor cores cannot make
// them: their order and rounding inside one instruction are not the fmaf chain). So the kernel is a register-blocked
// FMA product with tiles in shared memory, as an SGEMM kernel:
//   Template parameter RW = rows of one warp (2 or 4). QW = 3 * RW queries of one warp (RW rows x the 3 heads of
//   the KV group). One CTA = (KV group, 8 * RW chunk rows), 8 warps. The numbers below are for RW = 4.
//   Pass 1 (logits). Lane = 4 keys; a thread has 48 chains (12 queries x 4 keys) in registers. A key tile of 128
//     keys (160 in the shifted mode) and the 96 queries of the CTA are put into shared memory as FP32, 32
//     dimensions at a time (the BF16 values are unpacked one time per tile, not one time per use). Per 4 dimensions
//     a thread makes 4 key loads and 12 query loads (all lanes read the same query: one access) for 192 fmaf.
//     Shifted mode (local layer, each row has a full window): row r of a thread reads the keys base + r + n, so
//     that each row reads exactly its own window and no dot product is thrown away.
//     The logits go to the logit scratch (one region per CTA: [32 keys][query][key]), the maxima to shared memory.
//   Pass 2 (values). Lane = 4 value dimensions; a thread has 48 chains (12 queries x 4 dimensions). 32 keys at a
//     time: the values as FP32 and the weights expf(l - m) of the 96 queries go to shared memory; a weight outside
//     the key range of its query is +0 (s + 0 is exact for s >= +0). Threads 0..95 make the sums s. Per 4 keys a
//     thread makes 4 value loads and 12 weight loads (same weight in all lanes) for 192 fmaf. A group of 4 keys
//     that is not inside the key range of all 4 rows of the warp runs with a test per (row, key): a key outside
//     the range makes no fmaf (fmaf(0, v, acc) can change the sign of a zero acc and makes NaN for an infinite v).
// Conditions (checked by the launch code): H = 3 * KH, head width 128, 16-byte addresses, mx::key_runs_ok.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxn {

#ifdef __CUDACC__
using F4 = float4;
__device__ __forceinline__ F4 f4(float a, float b, float c, float d) { return make_float4(a, b, c, d); }
#else
struct alignas(16) F4 {
    float x, y, z, w;
};
inline F4 f4(float a, float b, float c, float d) { return F4{a, b, c, d}; }
#endif

inline constexpr int kA2Warps = 8;         // warps of one CTA
inline constexpr int kA2Threads = 32 * kA2Warps;
inline constexpr int kA2TileKeys = 128;    // keys of one key tile of pass 1 (32 lanes x 4 keys)
inline constexpr int kA2Cols = 40;         // lane columns of the key tile: 32 + 8 for the warp and row offsets
inline constexpr int kA2SliceKeys = 32;    // keys of one slice of pass 2
inline constexpr int kA2EpiQ = 3;          // queries of one load group of the logit epilogue (the 3 heads of one row)
inline constexpr int kA2KStep = 4 * kA2Cols;   // F4 elements of the key tile between two groups of 4 dimensions

// 32 dimensions of the dot products of one thread. kp[e]: the 4-dimension group 0 of key e of this thread (the
// next group is kA2KStep elements later); Qw: [8][QW] (the queries of the warp). Row r reads the keys S * r + n.
template <int RW, int S>
__device__ __forceinline__ void a2_dot_slice(const F4* const* kp, const F4 (*Qw)[3 * RW], float (*acc)[4]) {
    constexpr int NK = 4 + (RW - 1) * S;
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
        float k[NK][4];
#pragma unroll
        for (int e = 0; e < NK; ++e) {
            const F4 v = kp[e][dp * kA2KStep];
            k[e][0] = v.x;
            k[e][1] = v.y;
            k[e][2] = v.z;
            k[e][3] = v.w;
        }
#pragma unroll
        for (int qi = 0; qi < 3 * RW; ++qi) {
            const F4 q = Qw[dp][qi];
            const float qd[4] = {q.x, q.y, q.z, q.w};
            const int r = qi / kAttnGroupHeads;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
#pragma unroll
                for (int n = 0; n < 4; ++n) acc[qi][n] = fmaf(qd[d], k[S * r + n][d], acc[qi][n]);
            }
        }
    }
}

// 4 keys of the value sums of one thread. Vq: [4][32] (key, lane; 4 dimensions each), Wq: [QW] (4 keys each).
// M: valid[row][key] is tested.
template <int RW, bool M>
__device__ __forceinline__ void a2_val_quad(const F4* Vq, const F4* Wq, int lane, float (*o)[4], const bool (*valid)[4]) {
    float v[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const F4 x = Vq[n * 32 + lane];
        v[n][0] = x.x;
        v[n][1] = x.y;
        v[n][2] = x.z;
        v[n][3] = x.w;
    }
#pragma unroll
    for (int qi = 0; qi < 3 * RW; ++qi) {
        const F4 wv = Wq[qi];
        const float wd[4] = {wv.x, wv.y, wv.z, wv.w};
        const int r = qi / kAttnGroupHeads;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (M && !valid[r][n]) continue;
#pragma unroll
            for (int d = 0; d < 4; ++d) o[qi][d] = fmaf(wd[n], v[n][d], o[qi][d]);
        }
    }
}

// Grid (KH, ceil(rows / (8 * RW))); 256 threads.
template <int RW>
__global__ void k_fast_attn2(FastAttnArgs p) {
    constexpr int QW = 3 * RW;            // queries of one warp
    constexpr int QC = kA2Warps * QW;     // queries of one CTA
    constexpr int RC = kA2Warps * RW;     // rows of one CTA
    constexpr int kA2FillB = RW == 4 ? 2 : 1;   // items of one thread in load group B of the tile fill (64 keys + 4 * QC query parts)
    __shared__ F4 Ksh[8][4][kA2Cols];     // pass 1: key tile slice [4 dimensions][key % 4][key / 4]; pass 2: values [32 keys][32 lanes]
    __shared__ F4 Qsh[kA2Warps][8][QW];   // pass 1: query slice; pass 2: weights [8 groups of 4 keys][QC queries]
    __shared__ float mred[QC][32];        // maximum logit of each query, per lane of its warp
    __shared__ float msh[QC];             // maximum logit of each query of the CTA
    __shared__ float ssh[QC];             // sum of the weights of each query of the CTA
    const mxk::AttnArgs& a = p.a;
    const int abl = p.abl;
    const int g = blockIdx.x, tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int tb = blockIdx.y * RC;
    const int last = tb + RC - 1 < p.rows - 1 ? tb + RC - 1 : p.rows - 1;
    const int64_t stride = static_cast<int64_t>(a.KH) * 128;
    // The rows of this warp. A row after the last row of the chunk is a copy of the last row and stores nothing.
    // Key positions in this kernel are relative to a.pos0 (32-bit values): position j is jr = j - a.pos0.
    int rid[RW], pos[RW], lo[RW];
    bool live[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int tr = tb + RW * w + r;
        live[r] = tr <= last;
        const int t = live[r] ? tr : last;
        pos[r] = t;
        lo[r] = static_cast<int>(mx::key_range(a.pos0 + t, a.window).lo - a.pos0);
        rid[r] = t * a.H + g * kAttnGroupHeads;
    }
    // The keys of the CTA: from the first key of the first row to the position of the last row.
    const int64_t pos_b = a.pos0 + tb;
    const int64_t ulo64 = mx::key_range(pos_b, a.window).lo;
    const mx::KeyRuns ur = mx::key_runs_from(ulo64, a.pos0 + last, a.pos0, a.cap);
    const int ulo = static_cast<int>(ulo64 - a.pos0);
    const int nun = static_cast<int>(ur.n);
    const bool shifted = a.window > 0 && pos_b >= a.window - 1;   // each row of the CTA has a full window
    const int ntiles = shifted ? (a.window + kA2TileKeys - 1) / kA2TileKeys : (nun + kA2TileKeys - 1) / kA2TileKeys;
    const int nk = shifted ? 4 * kA2Cols : kA2TileKeys;           // keys of one tile in shared memory
    const int koff = shifted ? RW * w : 0;                        // first key of this warp in the tile, before 4 * lane
    const uint16_t* kcache = a.kcache + static_cast<int64_t>(g) * 128;
    const uint16_t* kchunk = a.kc + static_cast<int64_t>(g) * 128;
    const uint16_t* vcache = a.vcache + static_cast<int64_t>(g) * 128;
    const uint16_t* vchunk = a.vc + static_cast<int64_t>(g) * 128;
    // Logit scratch of this CTA: [slice of 32 keys][query of the CTA][key of the slice]; key index = key - first key
    // of the CTA. Pass 2 reads one slice as one contiguous block.
    float* Lc = a.scratch + (static_cast<int64_t>(blockIdx.y) * a.KH + g) * QC * p.scrw;
    // Key e of this thread in the tile: key index koff + 4 * lane + e.
    const F4* kp[4 + (RW - 1)];
#pragma unroll
    for (int e = 0; e < 4 + (RW - 1); ++e) kp[e] = &Ksh[0][(koff + e) & 3][lane + ((koff + e) >> 2)];

    // ---- pass 1: logits -------------------------------------------------------------------------------------
#pragma unroll
    for (int qi = 0; qi < QW; ++qi) mred[w * QW + qi][lane] = -INFINITY;
    for (int T = 0; T < (abl == 8 ? 0 : ntiles); ++T) {
        const int u0 = T * kA2TileKeys;
        const bool act = live[0] && (shifted || ulo + u0 <= pos[RW - 1]);   // false: no row of this warp reads the tile
        float acc[QW][4];
#pragma unroll
        for (int qi = 0; qi < QW; ++qi) {
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[qi][n] = 0.0f;
        }
        for (int s = 0; s < 4; ++s) {
            const bool fill = (abl != 2 && abl != 3) || (T == 0 && s == 0);
            if (abl != 3 || fill) __syncthreads();
            // Two groups of loads from device memory, each one followed by its stores to shared memory. A load after
            // a store must wait for the loads before it (the compiler cannot move it), so loads in one group cost
            // one cache miss time, not one each. Two groups, not one: fewer registers (2 CTAs per SM for RW = 2).
            if (fill) {   // group A: key e = tid / 2, 16 dimensions
                const int e = tid >> 1, half = tid & 1;
                const int u = u0 + e < nun ? u0 + e : nun - 1;
                const uint16_t* src = attn_row(ur, u, kcache, kchunk, stride) + s * 32 + half * 16;
                const uint4 x0 = ld16(src), x1 = ld16(src + 8);
                Ksh[half * 4 + 0][e & 3][e >> 2] = f4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                Ksh[half * 4 + 1][e & 3][e >> 2] = f4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                Ksh[half * 4 + 2][e & 3][e >> 2] = f4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                Ksh[half * 4 + 3][e & 3][e >> 2] = f4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
            }
            // Group B: the other keys of the tile (shifted mode), then the queries (8 dimensions each).
            const int kextra = nk * 2 - kA2Threads;
            uint4 y0[kA2FillB], y1[kA2FillB];
#pragma unroll
            for (int it = 0; it < kA2FillB; ++it) {
                const int idx = tid + it * kA2Threads;
                if (!fill) continue;
                if (idx < kextra) {
                    const int e = (idx + kA2Threads) >> 1, half = idx & 1;
                    const int u = u0 + e < nun ? u0 + e : nun - 1;
                    const uint16_t* src = attn_row(ur, u, kcache, kchunk, stride) + s * 32 + half * 16;
                    y0[it] = ld16(src);
                    y1[it] = ld16(src + 8);
                } else if (idx - kextra < QC * 4) {
                    const int qq = (idx - kextra) >> 2, part = (idx - kextra) & 3;
                    const int wq = qq / QW, qi = qq % QW;
                    const int tr = tb + RW * wq + qi / kAttnGroupHeads;
                    const int t = tr <= last ? tr : last;
                    y0[it] = ld16(a.q + (static_cast<int64_t>(t) * a.H + g * kAttnGroupHeads + qi % kAttnGroupHeads) * 128 + s * 32 + part * 8);
                }
            }
#pragma unroll
            for (int it = 0; it < kA2FillB; ++it) {
                const int idx = tid + it * kA2Threads;
                if (!fill) continue;
                if (idx < kextra) {
                    const int e = (idx + kA2Threads) >> 1, half = idx & 1;
                    const uint4 x0 = y0[it], x1 = y1[it];
                    Ksh[half * 4 + 0][e & 3][e >> 2] = f4(bf_lo(x0.x), bf_hi(x0.x), bf_lo(x0.y), bf_hi(x0.y));
                    Ksh[half * 4 + 1][e & 3][e >> 2] = f4(bf_lo(x0.z), bf_hi(x0.z), bf_lo(x0.w), bf_hi(x0.w));
                    Ksh[half * 4 + 2][e & 3][e >> 2] = f4(bf_lo(x1.x), bf_hi(x1.x), bf_lo(x1.y), bf_hi(x1.y));
                    Ksh[half * 4 + 3][e & 3][e >> 2] = f4(bf_lo(x1.z), bf_hi(x1.z), bf_lo(x1.w), bf_hi(x1.w));
                } else if (idx - kextra < QC * 4) {
                    const int qq = (idx - kextra) >> 2, part = (idx - kextra) & 3;
                    const int wq = qq / QW, qi = qq % QW;
                    const uint4 x = y0[it];
                    Qsh[wq][part * 2 + 0][qi] = f4(bf_lo(x.x), bf_hi(x.x), bf_lo(x.y), bf_hi(x.y));
                    Qsh[wq][part * 2 + 1][qi] = f4(bf_lo(x.z), bf_hi(x.z), bf_lo(x.w), bf_hi(x.w));
                }
            }
            if (abl != 3 || fill) __syncthreads();
            if (act && abl != 4) {
                if (shifted) a2_dot_slice<RW, 1>(kp, Qsh[w], acc);
                else a2_dot_slice<RW, 0>(kp, Qsh[w], acc);
            }
        }
        if (!act) continue;
        // The relative logits of kA2EpiQ queries first (loads), then the stores of their logits.
#pragma unroll
        for (int q0 = 0; q0 < QW; q0 += kA2EpiQ) {
            uint16_t rl[kA2EpiQ][4];
#pragma unroll
            for (int qe = 0; qe < kA2EpiQ; ++qe) {
                const int qi = q0 + qe;
                const int r = qi / kAttnGroupHeads;
                const uint16_t* rel = a.rel + (static_cast<int64_t>(rid[r]) + qi % kAttnGroupHeads) * a.extent;
                const int jb = ulo + u0 + koff + 4 * lane + (shifted ? r : 0);
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int j = jb + n;
                    const int dist = pos[r] - j;
                    rl[qe][n] = (live[r] && j >= lo[r] && j <= pos[r] && dist < a.extent) ? rel[dist] : static_cast<uint16_t>(0);
                }
            }
#pragma unroll
            for (int qe = 0; qe < kA2EpiQ; ++qe) {
                const int qi = q0 + qe;
                const int r = qi / kAttnGroupHeads;
                if (!live[r]) continue;
                const int jb = ulo + u0 + koff + 4 * lane + (shifted ? r : 0);
                float lm = mred[w * QW + qi][lane];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int j = jb + n;
                    if (j < lo[r] || j > pos[r]) continue;
                    const int dist = pos[r] - j;
                    float l = acc[qi][n] * a.scaling;
                    if (dist < a.extent) l = l + bf16_to_f32(rl[qe][n]);
                    Lc[(((j - ulo) >> 5) * QC + w * QW + qi) * 32 + ((j - ulo) & 31)] = l;
                    lm = fmaxf(lm, l);
                }
                mred[w * QW + qi][lane] = lm;
            }
        }
    }
    // The maximum of each query over the lanes of its warp.
    __syncthreads();
    if (tid < QC) {
        float m = mred[tid][0];
        for (int l = 1; l < 32; ++l) m = fmaxf(m, mred[tid][l]);
        msh[tid] = m;
    }
    if (abl == 1) return;

    // ---- pass 2: weights, their sums, values ------------------------------------------------------------------
    F4* Vsh = &Ksh[0][0][0];                       // [key of the slice][lane]
    F4* Wsh = &Qsh[0][0][0];                       // [group of 4 keys][query of the CTA], 4 keys each
    float* Wf = reinterpret_cast<float*>(Wsh);
    float o[QW][4];
#pragma unroll
    for (int qi = 0; qi < QW; ++qi) {
#pragma unroll
        for (int d = 0; d < 4; ++d) o[qi][d] = 0.0f;
    }
    float s = 0.0f;
    const int lomin = lo[0], lomax = lo[RW - 1], pmin = pos[0], pmax = pos[RW - 1];
    const int nsl = (nun + kA2SliceKeys - 1) / kA2SliceKeys;
    for (int S = 0; S < nsl; ++S) {
        const int j0 = ulo + S * kA2SliceKeys;
        __syncthreads();
        // All loads from device memory first (values, logits), then the stores to shared memory.
        const bool fill2 = abl != 7 || S == 0;
        uint4 vx[2];
#pragma unroll
        for (int it = 0; it < 2; ++it) {   // key, 8 dimensions (32 keys x 16 parts = 2 per thread)
            const int idx = tid + it * kA2Threads;
            const int uu = S * kA2SliceKeys + (idx >> 4);
            const int u = uu < nun ? uu : nun - 1;
            if (fill2) vx[it] = ld16(attn_row(ur, u, vcache, vchunk, stride) + (idx & 15) * 8);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * kA2Threads;
            const int key = idx >> 4, part = idx & 15;
            if (fill2) {
                const uint4 x = vx[it];
                Vsh[key * 32 + part * 2 + 0] = f4(bf_lo(x.x), bf_hi(x.x), bf_lo(x.y), bf_hi(x.y));
                Vsh[key * 32 + part * 2 + 1] = f4(bf_lo(x.z), bf_hi(x.z), bf_lo(x.w), bf_hi(x.w));
            }
        }
#pragma unroll
        for (int i0 = 0; i0 < QW; i0 += 3) {
            float lg[3];
            bool lok[3];
#pragma unroll
            for (int ii = 0; ii < 3; ++ii) {
                const int qq = w + kA2Warps * (i0 + ii);
                const int tr = tb + RW * (qq / QW) + (qq % QW) / kAttnGroupHeads;
                lok[ii] = false;
                lg[ii] = 0.0f;
                if (fill2 && tr <= last) {
                    const int loq = static_cast<int>(mx::key_range(a.pos0 + tr, a.window).lo - a.pos0);
                    const int j = j0 + lane;
                    if (j >= loq && j <= tr) {
                        lok[ii] = true;
                        if (abl != 5) lg[ii] = Lc[(S * QC + qq) * 32 + lane];
                    }
                }
            }
#pragma unroll
            for (int ii = 0; fill2 && ii < 3; ++ii) {
                const int qq = w + kA2Warps * (i0 + ii);
                float wv = 0.0f;
                if (lok[ii]) wv = abl == 5 ? 1.0f : expf(lg[ii] - msh[qq]);
                Wf[((lane >> 2) * QC + qq) * 4 + (lane & 3)] = wv;
            }
        }
        __syncthreads();
        if (tid < QC)
            for (int k = 0; k < kA2SliceKeys; ++k) s += Wf[((k >> 2) * QC + tid) * 4 + (k & 3)];
        if (!live[0] || j0 > pmax || j0 + kA2SliceKeys - 1 < lomin || abl == 6) continue;
        for (int c = 0; c < kA2SliceKeys / 4; ++c) {
            const int jq = j0 + 4 * c;
            const F4* Vq = Vsh + c * 4 * 32;
            const F4* Wq = Wsh + c * QC + w * QW;
            if (jq >= lomax && jq + 3 <= pmin) {
                a2_val_quad<RW, false>(Vq, Wq, lane, o, nullptr);
            } else if (jq <= pmax && jq + 3 >= lomin) {
                bool valid[RW][4];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
#pragma unroll
                    for (int n = 0; n < 4; ++n) valid[r][n] = live[r] && jq + n >= lo[r] && jq + n <= pos[r];
                }
                a2_val_quad<RW, true>(Vq, Wq, lane, o, valid);
            }
        }
    }
    __syncthreads();
    if (tid < QC) ssh[tid] = s;
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < QW; ++qi) {
        const int r = qi / kAttnGroupHeads;
        if (!live[r]) continue;
        const int64_t row = rid[r] + qi % kAttnGroupHeads;
        const float sq = ssh[w * QW + qi], m = msh[w * QW + qi];
        const float lse = m + logf(sq);
        const float sg = mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            const float ov = o[qi][i] / sq;
            float res = ov * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
            res = res * sg;
            a.out[row * 128 + d] = f32_to_bf16(res);
        }
    }
}

}  // namespace mxn
