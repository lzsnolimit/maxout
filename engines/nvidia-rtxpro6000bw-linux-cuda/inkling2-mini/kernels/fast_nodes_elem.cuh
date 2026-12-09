// Fast row-loop kernels of the product path (node P2). Each one replaces a reference kernel of
// kernels/ref_kernels.cuh that has one thread per output value, and gives the same bits: the arithmetic
// statements of one output value are the statements of the reference kernel, in the same order.
// What is different: one thread makes many output values of one column (a loop over rows), the index is
// 2-dimensional (no 64-bit division per value), values that the reference kernel loads again for each output
// (taps, the last 3 inputs, row indices) stay in registers, and the convolution kernel also writes the new
// convolution state (one launch in place of two).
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

inline constexpr int kConvRows = 32;   // rows of one CTA of the short convolution
inline constexpr int kActRows = 16;    // rows of one CTA of SwiGLU

// Short causal convolution (replaces mxk::k_sconv and mxk::k_state_update). Grid (ceil(C / threads),
// ceil(T / kConvRows)). Thread = one channel c; it walks the rows of its row block with the last 3 inputs in
// registers. The threads of row block 0 are the only readers of the old state of their channel and the only
// writers of the new state, so the state update needs no second launch.
// `state` is a.state (read and written).
__global__ void k_fast_sconv(mxk::ConvArgs a, uint16_t* state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.C) return;
    const int t0 = blockIdx.y * kConvRows;
    const int t1 = t0 + kConvRows < a.T ? t0 + kConvRows : a.T;
    const int64_t C = a.C;
    uint16_t old[3] = {0, 0, 0};
    if (t0 == 0)
        for (int i = 0; i < 3; ++i) old[i] = state[i * C + c];
    // Inputs at t0 - 3, t0 - 2, t0 - 1 (mxk::conv_x: the state for a row before the chunk).
    float xm3 = bf16_to_f32(t0 >= 3 ? a.x[(t0 - 3) * C + c] : old[t0]);
    float xm2 = bf16_to_f32(t0 >= 2 ? a.x[(t0 - 2) * C + c] : old[t0 + 1]);
    float xm1 = bf16_to_f32(t0 >= 1 ? a.x[(t0 - 1) * C + c] : old[t0 + 2]);
    float tap[4];
    for (int k = 0; k < 4; ++k) tap[k] = bf16_to_f32(a.dyn ? a.taps[k * C + c] : a.taps[c * 4 + k]);
    const int heads = a.dyn ? a.C / a.head_width : 0;
    const int head = a.dyn ? c / a.head_width : 0;
    for (int t = t0; t < t1; ++t) {
        const int64_t idx = t * C + c;
        const float xt = bf16_to_f32(a.x[idx]);
        float acc = 0.0f, y;
        if (a.dyn) {
            const uint16_t* dy = a.dyn + (static_cast<int64_t>(t) * heads + head) * 4;
            acc = fmaf(tap[0] + bf16_to_f32(dy[0]), xt, acc);
            acc = fmaf(tap[1] + bf16_to_f32(dy[1]), xm1, acc);
            acc = fmaf(tap[2] + bf16_to_f32(dy[2]), xm2, acc);
            acc = fmaf(tap[3] + bf16_to_f32(dy[3]), xm3, acc);
            y = (acc + xt) * 0.33333334f;   // 9^-0.5
        } else {
            acc = fmaf(tap[0], xm3, acc);
            acc = fmaf(tap[1], xm2, acc);
            acc = fmaf(tap[2], xm1, acc);
            acc = fmaf(tap[3], xt, acc);
            y = (acc + xt) * 0.4472136f;    // 5^-0.5
        }
        if (a.addend) {
            float base = bf16_to_f32(a.addend[idx]);
            if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
            y = base + y;
        }
        a.out[idx] = f32_to_bf16(y);
        xm3 = xm2;
        xm2 = xm1;
        xm1 = xt;
    }
    if (t0 == 0) {
        // New state: the inputs at the last 3 positions (mxk::k_state_update).
        for (int i = 0; i < 3; ++i) {
            const int t = a.T - 3 + i;
            state[i * C + c] = t >= 0 ? a.x[t * C + c] : old[i + a.T];
        }
    }
}

// Soft-capped SwiGLU times the routing weight (replaces mxk::k_swiglu). Grid (ceil(J / threads),
// ceil(R / kActRows)). Thread = one column j. The gate and up values of one output are one 4-byte load.
__global__ void k_fast_swiglu(const uint16_t* gu, const float* gamma, const int32_t* rowflat, uint16_t* act, int64_t R, int J,
                              float gate_cap, float up_cap) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= J) return;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * kActRows;
    const int64_t r1 = r0 + kActRows < R ? r0 + kActRows : R;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t idx = r * J + j;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(gu + idx * 2);
        const float g = mx::bits_to_f32((w & 0xffffu) << 16);
        const float u = mx::bits_to_f32(w & 0xffff0000u);
        const float gc = gate_cap * tanhf(g / gate_cap);
        const float uc = up_cap * tanhf(u / up_cap);
        const float y = ((gc * mxk::sigmoidf(g)) * uc) * gamma[rowflat[r]];
        act[idx] = f32_to_bf16(y);
    }
}

// 8 BF16 values of one 16-byte load, in element order.
__device__ __forceinline__ void unpack8(const uint4& w, float* v) {
    v[0] = mx::bits_to_f32(w.x << 16);
    v[1] = mx::bits_to_f32(w.x & 0xffff0000u);
    v[2] = mx::bits_to_f32(w.y << 16);
    v[3] = mx::bits_to_f32(w.y & 0xffff0000u);
    v[4] = mx::bits_to_f32(w.z << 16);
    v[5] = mx::bits_to_f32(w.z & 0xffff0000u);
    v[6] = mx::bits_to_f32(w.w << 16);
    v[7] = mx::bits_to_f32(w.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16(lo)) | (static_cast<uint32_t>(f32_to_bf16(hi)) << 16);
}

// Per-head L2 clip (replaces mxk::k_l2_clip). One thread per (token, head), as the reference kernel: the sum of
// squares is a serial sum in ascending dimension. Loads and stores of 16 bytes (8 BF16 values); W is a multiple
// of 8. Same grid as the reference kernel.
__global__ void k_fast_l2_clip(const uint16_t* x, const uint16_t* scale, const float* tau, uint16_t* out, int T, int H, int W,
                               float threshold, float eps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * H) return;
    const int t = static_cast<int>(idx / H), h = static_cast<int>(idx % H);
    const uint4* xi = reinterpret_cast<const uint4*>(x + idx * W);
    const uint4* si = reinterpret_cast<const uint4*>(scale + static_cast<int64_t>(h) * W);
    uint4* oi = reinterpret_cast<uint4*>(out + idx * W);
    const int words = W >> 3;
    float ss = 0.0f;
    for (int i = 0; i < words; ++i) {
        float a[8], b[8];
        unpack8(xi[i], a);
        unpack8(si[i], b);
        for (int d = 0; d < 8; ++d) {
            const float v = a[d] * b[d];
            ss += v * v;
        }
    }
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    const float f = fminf(threshold / (norm + eps), 1.0f);
    const float tt = tau ? tau[t] : 0.0f;
    for (int i = 0; i < words; ++i) {
        float a[8], b[8], y[8];
        unpack8(xi[i], a);
        unpack8(si[i], b);
        for (int d = 0; d < 8; ++d) {
            y[d] = a[d] * b[d] * f;
            if (tau) y[d] = bf16_to_f32(f32_to_bf16(y[d])) * tt;
        }
        uint4 o;
        o.x = pack2(y[0], y[1]);
        o.y = pack2(y[2], y[3]);
        o.z = pack2(y[4], y[5]);
        o.w = pack2(y[6], y[7]);
        oi[i] = o;
    }
}

inline constexpr int kRelRows = 64;   // (token, head) rows of one CTA of the relative logits
inline constexpr int kRelDims = 16;   // width of r (Model::kDRel)

// Relative position logits (replaces mxk::k_rel_logits): rel[row, e] = bf16(sum_d r[row, d] * proj[d, e]), the
// sum as an fmaf chain in ascending d. Grid (ceil(E / threads), ceil(rows / kRelRows)). Thread = one distance e
// with its 16 projection values in registers; the 16 values of r of one row are two 16-byte loads.
__global__ void k_fast_rel_logits(const uint16_t* r, const uint16_t* proj, uint16_t* rel, int64_t rows, int E) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float pj[kRelDims];
    for (int d = 0; d < kRelDims; ++d) pj[d] = bf16_to_f32(proj[static_cast<int64_t>(d) * E + e]);
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * kRelRows;
    const int64_t r1 = r0 + kRelRows < rows ? r0 + kRelRows : rows;
    for (int64_t row = r0; row < r1; ++row) {
        const uint4* rp = reinterpret_cast<const uint4*>(r + row * kRelDims);
        float a[8], b[8];
        unpack8(rp[0], a);
        unpack8(rp[1], b);
        float acc = 0.0f;
        for (int d = 0; d < 8; ++d) acc = fmaf(a[d], pj[d], acc);
        for (int d = 0; d < 8; ++d) acc = fmaf(b[d], pj[8 + d], acc);
        rel[row * E + e] = f32_to_bf16(acc);
    }
}

}  // namespace mxn
