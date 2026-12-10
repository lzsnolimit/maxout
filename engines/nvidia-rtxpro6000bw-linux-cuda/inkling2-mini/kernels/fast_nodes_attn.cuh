// Fast attention kernels of the product path (node P2). They replace mxk::k_attn (kernels/ref_kernels.cuh)
// and give the same bits for each output value.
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
// Two kernels per chunk:
//   k_fast_attn_logits  one CTA of 16 warps (1 to 32, from the block size) per (head, block of 32 rows).
//                       Lane = one query; the warps of the CTA share the
//                       queries (BF16 in shared memory) and each warp takes one part of the key groups, so
//                       that many warps wait for key loads at the same time. All lanes of a warp read the same
//                       key (one 16-byte load of 8 BF16 values is the same address in each lane). 4 keys at a
//                       time: 16 chains in registers. The logits go to the logit scratch
//                       [row * H + head][key index], the maximum to rowmax.
//   k_fast_attn_values  one warp per (row, KV group). Lane i makes the value dimensions 4 i .. 4 i + 3 of the 3
//                       heads of the group (12 chains): one 8-byte value load and 3 weights per key. Each lane
//                       also makes the 3 sums s (the same adds in each lane). First it changes the logits of
//                       its 3 rows to the weights, in place.
// Conditions (checked by the launch code): H = 3 * KH, head width 128, 16-byte addresses, mx::key_runs_ok.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxn {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

inline constexpr int kAttnThreads = 32;        // threads of one CTA of the value kernel; rows of one block of the logit kernel
inline constexpr int kAttnLogitWarps = 16;     // warps of one CTA of the logit kernel (default; MX_FAST_ATTN_WARPS)
inline constexpr int kAttnLogitMaxWarps = 32;
inline constexpr int kAttnGroupHeads = 3;

struct FastAttnArgs {
    mxk::AttnArgs a;   // the arguments of the reference kernel
    float* rowmax;     // [rows * H]: maximum logit of each (row, head)
    int rows;          // rows of the chunk
    int scrw;          // fused kernel: keys of the logit scratch region of one CTA (a multiple of 32)
    int abl;           // measurement only (MX_FAST_ATTN_ABL): parts of the fused kernel are left out; 0 = the kernel
};

// BF16 element i (0..3) of an 8-byte load.
__device__ __forceinline__ float bf_of(uint64_t w, int i) { return mx::bits_to_f32(static_cast<uint32_t>((w >> (16 * i)) & 0xffffu) << 16); }
__device__ __forceinline__ uint64_t ld8(const uint16_t* p) { return *reinterpret_cast<const uint64_t*>(p); }
// 8 BF16 values as one 16-byte load. Element 2 i is the low half of word i, element 2 i + 1 the high half.
__device__ __forceinline__ uint4 ld16(const uint16_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return mx::bits_to_f32(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return mx::bits_to_f32(w & 0xffff0000u); }

// Row pointer (first element of the KV group of `cache` and `chunk`) of key index jj.
__device__ __forceinline__ const uint16_t* attn_row(const mx::KeyRuns& r, int64_t jj, const uint16_t* cache, const uint16_t* chunk,
                                                    int64_t stride) {
    bool from_chunk = false;
    const int64_t row = mx::key_row(r, jj, from_chunk);
    return (from_chunk ? chunk : cache) + row * stride;
}

// Grid (H, ceil(rows / 32)); 32 * W threads, W = 1 .. kAttnLogitMaxWarps warps. The output does not depend on W.
__global__ void k_fast_attn_logits(FastAttnArgs p) {
    __shared__ uint4 qs[16][kAttnThreads];                  // [8 dimensions][lane]: the query of each lane, BF16
    __shared__ float red[kAttnLogitMaxWarps][kAttnThreads];   // maximum of each warp, per lane
    const mxk::AttnArgs& a = p.a;
    const int h = blockIdx.x, g = h / kAttnGroupHeads;
    const int lane = threadIdx.x % kAttnThreads, warp = threadIdx.x / kAttnThreads, warps = blockDim.x / kAttnThreads;
    const int tb = blockIdx.y * kAttnThreads;                                              // first chunk row of the block
    const int last = tb + kAttnThreads - 1 < p.rows - 1 ? tb + kAttnThreads - 1 : p.rows - 1;
    const bool live = tb + lane <= last;
    const int t = live ? tb + lane : last;
    const int64_t pos = a.pos0 + t;
    const int64_t lo = mx::key_range(pos, a.window).lo;   // first key of this lane
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    if (warp == 0)
        for (int dp = 0; dp < 16; ++dp) qs[dp][lane] = ld16(a.q + row * 128 + dp * 8);
    __syncthreads();
    // The keys of all lanes of the block: from the first key of the first row to the position of the last row.
    const int64_t ulo = mx::key_range(a.pos0 + tb, a.window).lo;
    const mx::KeyRuns ur = mx::key_runs_from(ulo, a.pos0 + last, a.pos0, a.cap);
    const int64_t stride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* kcache = a.kcache + static_cast<int64_t>(g) * 128;
    const uint16_t* kchunk = a.kc + static_cast<int64_t>(g) * 128;
    const uint16_t* rel = a.rel + row * a.extent;
    float* L = a.scratch + row * a.maxkeys;
    float mxv = -INFINITY;
    // Warp w makes the key groups w, w + W, w + 2 W, ... (a group is 4 keys).
    for (int64_t u0 = static_cast<int64_t>(warp) * 4; u0 < ur.n; u0 += 4 * warps) {
        const uint16_t* kp[4];
        for (int i = 0; i < 4; ++i) kp[i] = attn_row(ur, u0 + i < ur.n ? u0 + i : ur.n - 1, kcache, kchunk, stride);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int dp = 0; dp < 16; ++dp) {
            const uint4 qw = qs[dp][lane];
            const float q0 = bf_lo(qw.x), q1 = bf_hi(qw.x), q2 = bf_lo(qw.y), q3 = bf_hi(qw.y);
            const float q4 = bf_lo(qw.z), q5 = bf_hi(qw.z), q6 = bf_lo(qw.w), q7 = bf_hi(qw.w);
            for (int i = 0; i < 4; ++i) {
                const uint4 kw = ld16(kp[i] + dp * 8);
                float x = acc[i];
                x = fmaf(q0, bf_lo(kw.x), x);
                x = fmaf(q1, bf_hi(kw.x), x);
                x = fmaf(q2, bf_lo(kw.y), x);
                x = fmaf(q3, bf_hi(kw.y), x);
                x = fmaf(q4, bf_lo(kw.z), x);
                x = fmaf(q5, bf_hi(kw.z), x);
                x = fmaf(q6, bf_lo(kw.w), x);
                x = fmaf(q7, bf_hi(kw.w), x);
                acc[i] = x;
            }
        }
        for (int i = 0; i < 4; ++i) {
            const int64_t j = ulo + u0 + i;
            if (!live || j < lo || j > pos) continue;
            const int64_t dist = pos - j;
            float l = acc[i] * a.scaling;
            if (dist < a.extent) l = l + bf16_to_f32(rel[dist]);
            L[j - lo] = l;
            mxv = fmaxf(mxv, l);
        }
    }
    red[warp][lane] = mxv;
    __syncthreads();
    if (warp == 0 && live) {
        float m = red[0][lane];
        for (int w = 1; w < warps; ++w) m = fmaxf(m, red[w][lane]);
        p.rowmax[row] = m;
    }
}

// Grid (KH, rows), 32 threads.
__global__ void k_fast_attn_values(FastAttnArgs p) {
    const mxk::AttnArgs& a = p.a;
    const int t = blockIdx.y, g = blockIdx.x, tid = threadIdx.x;
    const int64_t pos = a.pos0 + t;
    const mx::KeyRuns kr = mx::key_runs(pos, a.pos0, a.window, a.cap);
    const int64_t n = kr.n;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * kAttnGroupHeads;
    float* L0 = a.scratch + row0 * a.maxkeys;
    float* L1 = L0 + a.maxkeys;
    float* L2 = L1 + a.maxkeys;
    const float m0 = p.rowmax[row0], m1 = p.rowmax[row0 + 1], m2 = p.rowmax[row0 + 2];
    // Logits to weights, in place.
    for (int64_t jj = tid; jj < n; jj += kAttnThreads) {
        L0[jj] = expf(L0[jj] - m0);
        L1[jj] = expf(L1[jj] - m1);
        L2[jj] = expf(L2[jj] - m2);
    }
    __syncthreads();

    // Weighted sum of the values, and the sum of the weights.
    const int64_t stride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* vcache = a.vcache + static_cast<int64_t>(g) * 128 + tid * 4;
    const uint16_t* vchunk = a.vc + static_cast<int64_t>(g) * 128 + tid * 4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    float o[kAttnGroupHeads][4];
    for (int hl = 0; hl < kAttnGroupHeads; ++hl)
        for (int i = 0; i < 4; ++i) o[hl][i] = 0.0f;
    // The three key runs (mx::KeyRuns): two in the cache, one in the chunk buffer.
    const uint16_t* run_ptr[3] = {vcache + kr.s0 * stride, vcache, vchunk + kr.c0 * stride};
    const int64_t run_end[3] = {kr.n1, kr.ncache, n};
    int64_t jj = 0;
    for (int r = 0; r < 3; ++r) {
        const uint16_t* vp = run_ptr[r];
        for (; jj < run_end[r]; ++jj, vp += stride) {
            const uint64_t vw = ld8(vp);
            const float w0 = L0[jj], w1 = L1[jj], w2 = L2[jj];
            const float v0 = bf_of(vw, 0), v1 = bf_of(vw, 1), v2 = bf_of(vw, 2), v3 = bf_of(vw, 3);
            s0 += w0;
            s1 += w1;
            s2 += w2;
            o[0][0] = fmaf(w0, v0, o[0][0]);
            o[0][1] = fmaf(w0, v1, o[0][1]);
            o[0][2] = fmaf(w0, v2, o[0][2]);
            o[0][3] = fmaf(w0, v3, o[0][3]);
            o[1][0] = fmaf(w1, v0, o[1][0]);
            o[1][1] = fmaf(w1, v1, o[1][1]);
            o[1][2] = fmaf(w1, v2, o[1][2]);
            o[1][3] = fmaf(w1, v3, o[1][3]);
            o[2][0] = fmaf(w2, v0, o[2][0]);
            o[2][1] = fmaf(w2, v1, o[2][1]);
            o[2][2] = fmaf(w2, v2, o[2][2]);
            o[2][3] = fmaf(w2, v3, o[2][3]);
        }
    }
    const float s[kAttnGroupHeads] = {s0, s1, s2};
    const float m[kAttnGroupHeads] = {m0, m1, m2};
    for (int hl = 0; hl < kAttnGroupHeads; ++hl) {
        const int64_t row = row0 + hl;
        const float lse = m[hl] + logf(s[hl]);
        const float sg = mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
        for (int i = 0; i < 4; ++i) {
            const int d = tid * 4 + i;
            const float ov = o[hl][i] / s[hl];
            float res = ov * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
            res = res * sg;
            a.out[row * 128 + d] = f32_to_bf16(res);
        }
    }
}

// Compare of two BF16 buffers (MX_FAST_CHECK): adds the number of different values to *diff.
__global__ void k_cmp16(const uint16_t* x, const uint16_t* y, int64_t n, unsigned int* diff) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    unsigned int d = 0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) d += x[i] != y[i] ? 1u : 0u;
    if (d) atomicAdd(diff, d);
}

}  // namespace mxn
