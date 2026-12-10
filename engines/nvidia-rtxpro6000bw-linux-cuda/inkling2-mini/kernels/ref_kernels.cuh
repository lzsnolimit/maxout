// Reference kernels of the RTX PRO 6000 Blackwell engine for Inkling 2 Mini.
// Purpose: a clear and correct path (the later REF=1 path). Speed is not a goal.
// Rules of this file:
//  - Inputs and stored activations are BF16. Sums are FP32. Each stored result is rounded one time
//    (round to nearest, ties to even).
//  - The translation unit is compiled with -fmad=false: a fused multiply-add occurs only where fmaf is written.
//  - No native FP4 or FP8 tensor-core instruction is used (both operands of these are narrow).
//  - Each kernel has a fixed operation order per output value. The order does not depend on the chunk size,
//    except through the tile position inside the tensor-core GEMM (hypothesis H1 in docs/ARCHITECTURE.md,
//    checked on the card by tools/card_test.sh).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"

namespace mxk {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// Sum of one value per thread in a fixed tree order. blockDim.x is a power of two; sh has blockDim.x entries.
__device__ inline float block_sum(float v, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ inline float block_max(float v, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Loader check: position-dependent 64-bit checksum of full 8-byte words (same definition as
// mx::checksum_bytes; the host adds the last partial word).
__device__ inline uint64_t checksum_mix(uint64_t w, uint64_t index) {
    uint64_t x = w + (index + 1) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}
__global__ void k_checksum(const uint64_t* p, uint64_t words, unsigned long long* out) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint64_t sum = 0;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride)
        sum += checksum_mix(p[i], i);
    atomicAdd(out, static_cast<unsigned long long>(sum));
}

// ---------------------------------------------------------------------------------------------------------------
// Embedding lookup with the embedding RMSNorm. One block per token, 256 threads.
// y = bf16(x * rsqrt(mean(x^2) + eps) * w)
__global__ void k_embed_norm(const int32_t* tok, const uint16_t* embed, const uint16_t* w, uint16_t* out, int D, float eps) {
    __shared__ float sh[256];
    const int t = blockIdx.x;
    const uint16_t* x = embed + static_cast<int64_t>(tok[t]) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = bf16_to_f32(x[d]);
        ss += v * v;
    }
    const float rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = bf16_to_f32(x[d]) * rstd;
        y = y * bf16_to_f32(w[d]);
        out[static_cast<int64_t>(t) * D + d] = f32_to_bf16(y);
    }
}

// RMSNorm of BF16 rows. One block per row, 256 threads.
__global__ void k_rms_norm(const uint16_t* x, const uint16_t* w, uint16_t* out, int D, float eps) {
    __shared__ float sh[256];
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = bf16_to_f32(x[off + d]);
        ss += v * v;
    }
    const float rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = bf16_to_f32(x[off + d]) * rstd;
        y = y * bf16_to_f32(w[d]);
        out[off + d] = f32_to_bf16(y);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Block attention residual. Sources x_n (BF16 [T, D] each): n - 1 stored blocks, then the last source, which can
// have an addend (last + addend in FP32). For each pseudo-query q (FP32, already scaled by D^-0.5):
//   r_n = rsqrt(mean(x_n^2) + eps); logit_n = (q . x_n) * r_n; p = softmax(logit)
//   mix = (sum_n p_n * r_n * x_n) / sum_n(exp(logit_n - max))       (values are RMS-normalised)
// With a norm weight: out = bf16(mix * rsqrt(mean(mix^2) + norm_eps) * w). Without: out = mix (FP32).
// Grid (T, Q); 256 threads.
struct MixArgs {
    const uint16_t* src[6];
    const uint16_t* addend;      // nullptr or the addend of the last source
    int n;                       // number of sources
    const float* query;          // [Q, D]
    const uint16_t* normw[4];    // per query; nullptr = no norm
    void* out[4];                // per query: BF16 [T, D] with a norm weight, else FP32 [T, D]
    int D;
    float eps, norm_eps;
};
__device__ inline float mix_load(const MixArgs& a, int n, int64_t idx) {
    float x = bf16_to_f32(a.src[n][idx]);
    if (n == a.n - 1 && a.addend) x = x + bf16_to_f32(a.addend[idx]);
    return x;
}
__global__ void k_mix(MixArgs a) {
    __shared__ float sh[256];
    const int t = blockIdx.x, qi = blockIdx.y, D = a.D;
    const int64_t off = static_cast<int64_t>(t) * D;
    const float* q = a.query + static_cast<int64_t>(qi) * D;
    float p[6], rstd[6];
    float mx = -INFINITY;
    for (int n = 0; n < a.n; ++n) {
        float ss = 0.0f, dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float x = mix_load(a, n, off + d);
            ss = fmaf(x, x, ss);
            dot = fmaf(q[d], x, dot);
        }
        const float tss = block_sum(ss, sh);
        const float tdot = block_sum(dot, sh);
        rstd[n] = rsqrtf(fmaf(tss, 1.0f / static_cast<float>(D), a.eps));
        p[n] = tdot * rstd[n];
        mx = fmaxf(mx, p[n]);
    }
    float sum = 0.0f;
    for (int n = 0; n < a.n; ++n) {
        p[n] = expf(p[n] - mx);
        sum += p[n];
    }
    const float inv_sum = 1.0f / sum;
    for (int n = 0; n < a.n; ++n) p[n] = p[n] * rstd[n];
    const uint16_t* w = a.normw[qi];
    float out_rstd = 1.0f;
    if (w) {
        float ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < a.n; ++n) acc = fmaf(p[n], mix_load(a, n, off + d), acc);
            acc = acc * inv_sum;
            ss += acc * acc;
        }
        out_rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + a.norm_eps);
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int n = 0; n < a.n; ++n) acc = fmaf(p[n], mix_load(a, n, off + d), acc);
        acc = acc * inv_sum;
        if (w) {
            acc = acc * out_rstd * bf16_to_f32(w[d]);
            static_cast<uint16_t*>(a.out[qi])[off + d] = f32_to_bf16(acc);
        } else {
            static_cast<float*>(a.out[qi])[off + d] = acc;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Loop message controller, part 1: bf16([rms(dest), rms(message)]) of FP32 rows. One block per token, 256 threads.
__global__ void k_pair_rms(const float* dest, const float* msg, uint16_t* out, int D, float eps) {
    __shared__ float sh[256];
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float sd = 0.0f, sm = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sd += dest[off + d] * dest[off + d];
        sm += msg[off + d] * msg[off + d];
    }
    const float rd = rsqrtf(block_sum(sd, sh) / static_cast<float>(D) + eps);
    const float rm = rsqrtf(block_sum(sm, sh) / static_cast<float>(D) + eps);
    uint16_t* o = out + static_cast<int64_t>(blockIdx.x) * 2 * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        o[d] = f32_to_bf16(dest[off + d] * rd);
        o[D + d] = f32_to_bf16(msg[off + d] * rm);
    }
}

// Loop message controller, part 2: x = (1 - tanh(forget)) * dest + tanh(gain) * message (FP32, no fused
// multiply-add), then the RMSNorm of the sublayer: out = bf16(x * rsqrt(mean(x^2) + eps) * w).
__global__ void k_blend_norm(const float* dest, const float* msg, const float* gain, const float* forget, const uint16_t* w,
                             uint16_t* out, int D, float eps) {
    __shared__ float sh[256];
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float x = (1.0f - tanhf(forget[off + d])) * dest[off + d] + tanhf(gain[off + d]) * msg[off + d];
        ss += x * x;
    }
    const float rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float x = (1.0f - tanhf(forget[off + d])) * dest[off + d] + tanhf(gain[off + d]) * msg[off + d];
        out[off + d] = f32_to_bf16(x * rstd * bf16_to_f32(w[d]));
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GEMM: C[r, n] = scale * sum_k A[row(r), k] * W[n, k]. A and W are BF16; the sum is FP32.
// row(r) = rowidx ? rowidx[r] : r. K is a multiple of 16.
struct GemmArgs {
    const uint16_t* A;
    int64_t a_stride;          // elements between rows of A
    const int32_t* rowidx;     // nullptr or [M]
    const uint16_t* W;         // [N, K]
    int M, N, K;
    void* C;                   // BF16 or FP32, [M, c_stride]
    int64_t c_stride;
    int out_bf16;
    int use_scale;
    float scale;
};

__device__ inline void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0;
    c[1] = d1;
    c[2] = d2;
    c[3] = d3;
}
__device__ inline uint32_t ld_pair(const uint16_t* p) { return *reinterpret_cast<const uint32_t*>(p); }

// Reference order of one output value: the FP32 accumulator starts at 0 and passes through one m16n8k16
// tensor-core instruction per group of 16 values of k, in ascending k. Then the scale (when used), then one
// rounding to the output type.
// One warp makes a tile of 16 rows x (8 * MXK_GEMM_NT) columns: rows row0 .. row0 + rows - 1 (rows <= 16) of the
// output, columns from n0, with the weight rows W[n]. MXK_GEMM_NT = 1 gives the most warps per launch; the first
// build used 8 and was limited by the load latency of one warp (0.33 ms per launch at any row count [M]).
#define MXK_GEMM_NT 1
#define MXK_GEMM_COLS (8 * MXK_GEMM_NT)
__device__ inline void gemm_tile(const GemmArgs& p, const uint16_t* W, int row0, int rows, int n0, float scale) {
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tid = lane & 3;
    const int r0 = row0 + g, r1 = row0 + g + 8;
    const bool v0 = g < rows, v1 = g + 8 < rows;
    const uint16_t* a_r0 = nullptr;
    const uint16_t* a_r1 = nullptr;
    if (v0) a_r0 = p.A + static_cast<int64_t>(p.rowidx ? p.rowidx[r0] : r0) * p.a_stride;
    if (v1) a_r1 = p.A + static_cast<int64_t>(p.rowidx ? p.rowidx[r1] : r1) * p.a_stride;
    const uint16_t* wrow[MXK_GEMM_NT];
    float acc[MXK_GEMM_NT][4];
    for (int nt = 0; nt < MXK_GEMM_NT; ++nt) {
        const int n = n0 + nt * 8 + g;
        wrow[nt] = n < p.N ? W + static_cast<int64_t>(n) * p.K : nullptr;
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }
    for (int k0 = 0; k0 < p.K; k0 += 16) {
        const int ka = k0 + tid * 2;
        const uint32_t a0 = a_r0 ? ld_pair(a_r0 + ka) : 0u;
        const uint32_t a1 = a_r1 ? ld_pair(a_r1 + ka) : 0u;
        const uint32_t a2 = a_r0 ? ld_pair(a_r0 + ka + 8) : 0u;
        const uint32_t a3 = a_r1 ? ld_pair(a_r1 + ka + 8) : 0u;
        for (int nt = 0; nt < MXK_GEMM_NT; ++nt) {
            const uint32_t b0 = wrow[nt] ? ld_pair(wrow[nt] + ka) : 0u;
            const uint32_t b1 = wrow[nt] ? ld_pair(wrow[nt] + ka + 8) : 0u;
            mma_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
        }
    }
    for (int nt = 0; nt < MXK_GEMM_NT; ++nt) {
        for (int i = 0; i < 4; ++i) {
            const int r = (i < 2) ? r0 : r1;
            const int n = n0 + nt * 8 + tid * 2 + (i & 1);
            if (!((i < 2) ? v0 : v1) || n >= p.N) continue;
            float v = acc[nt][i];
            if (p.use_scale) v = v * scale;
            const int64_t o = static_cast<int64_t>(r) * p.c_stride + n;
            if (p.out_bf16) static_cast<uint16_t*>(p.C)[o] = f32_to_bf16(v);
            else static_cast<float*>(p.C)[o] = v;
        }
    }
}

// One weight matrix for all rows. Grid: (ceil(N / (MXK_GEMM_COLS * warps)), ceil(M / 16)).
__global__ void k_gemm_mma(GemmArgs p) {
    const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (8 * MXK_GEMM_NT);
    if (n0 >= p.N) return;
    const int row0 = blockIdx.y * 16;
    const int rows = p.M - row0 < 16 ? p.M - row0 : 16;
    gemm_tile(p, p.W, row0, rows, n0, p.scale);
}

// Grouped form for the experts: each row tile has its own weight matrix (slot) and scale. p.W is the first
// slot; slot s starts at p.W + s * N * K. p.M is not used. Grid: (ceil(N / (MXK_GEMM_COLS * warps)), number of tiles).
// The operation order of one output value is that of k_gemm_mma.
using mx::GemmTile;   // src/engine/expert_plan.hpp
__global__ void k_gemm_group(GemmArgs p, const GemmTile* tiles) {
    const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (8 * MXK_GEMM_NT);
    if (n0 >= p.N) return;
    const GemmTile t = tiles[blockIdx.y];
    gemm_tile(p, p.W + static_cast<int64_t>(t.slot) * p.N * p.K, t.row0, t.rows, n0, t.scale);
}

// Scalar check kernel (not the reference order): one thread per output value, fused multiply-add in ascending k.
// Used by the card test to check the tensor-core kernel, and by --scalar-gemm.
__global__ void k_gemm_scalar(GemmArgs p) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(p.M) * p.N;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / p.N), n = static_cast<int>(idx % p.N);
    const uint16_t* a = p.A + static_cast<int64_t>(p.rowidx ? p.rowidx[r] : r) * p.a_stride;
    const uint16_t* w = p.W + static_cast<int64_t>(n) * p.K;
    float acc = 0.0f;
    for (int k = 0; k < p.K; ++k) acc = fmaf(bf16_to_f32(a[k]), bf16_to_f32(w[k]), acc);
    if (p.use_scale) acc = acc * p.scale;
    const int64_t o = static_cast<int64_t>(r) * p.c_stride + n;
    if (p.out_bf16) static_cast<uint16_t*>(p.C)[o] = f32_to_bf16(acc);
    else static_cast<float*>(p.C)[o] = acc;
}

// ---------------------------------------------------------------------------------------------------------------
// Per-head L2 clip of x * scale: y = x * min(threshold / (norm + eps), 1), rounded to BF16. With tau (global
// layers): the rounded value times the FP32 tau of the token, rounded again.
// x, out: [T, H, W]; scale: [H, W]. One thread per (token, head).
__global__ void k_l2_clip(const uint16_t* x, const uint16_t* scale, const float* tau, uint16_t* out, int T, int H, int W,
                          float threshold, float eps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * H) return;
    const int t = static_cast<int>(idx / H), h = static_cast<int>(idx % H);
    const uint16_t* xi = x + idx * W;
    const uint16_t* si = scale + static_cast<int64_t>(h) * W;
    float ss = 0.0f;
    for (int d = 0; d < W; ++d) {
        const float v = bf16_to_f32(xi[d]) * bf16_to_f32(si[d]);
        ss += v * v;
    }
    const float norm = ss > 0.0f ? ss * rsqrtf(ss) : 0.0f;
    const float f = fminf(threshold / (norm + eps), 1.0f);
    for (int d = 0; d < W; ++d) {
        float y = bf16_to_f32(xi[d]) * bf16_to_f32(si[d]) * f;
        if (tau) y = bf16_to_f32(f32_to_bf16(y)) * tau[t];
        out[idx * W + d] = f32_to_bf16(y);
    }
}

// Relative position logits: rel[t, h, e] = bf16(sum_d r[t, h, d] * proj[d, e]) for distance e in [0, E).
__global__ void k_rel_logits(const uint16_t* r, const uint16_t* proj, uint16_t* rel, int64_t rows /* T * H */, int DR, int E) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * E) return;
    const int64_t row = idx / E;
    const int e = static_cast<int>(idx % E);
    float acc = 0.0f;
    for (int d = 0; d < DR; ++d) acc = fmaf(bf16_to_f32(r[row * DR + d]), bf16_to_f32(proj[static_cast<int64_t>(d) * E + e]), acc);
    rel[idx] = f32_to_bf16(acc);
}

// ---------------------------------------------------------------------------------------------------------------
// Short causal convolution over the last 4 inputs of one stream. state[3, C] holds the inputs at chunk
// positions -3, -2, -1 (zero before position 0).
// Static taps [C, 4] (tap 3 is the current token):  y = (sum_k w[c, k] * x[t - 3 + k] + x[t]) * 5^-0.5
// Dynamic taps (tap 0 is the current token): y = (sum_l (static_w[l, c] + dyn[t, head(c), l]) * x[t - l] + x[t]) * 9^-0.5
// Output: bf16(y), or with an addend bf16((residual + addend) + y) (residual can be nullptr).
struct ConvArgs {
    const uint16_t* x;         // [T, C]
    const uint16_t* state;     // [3, C]
    const uint16_t* taps;      // static: [C, 4]; dynamic: [4, C]
    const uint16_t* dyn;       // nullptr or [T, heads * 4]
    int head_width;
    const uint16_t* addend;    // nullptr or [T, C]
    const uint16_t* residual;  // nullptr or [T, C] (can be the same buffer as out)
    uint16_t* out;             // [T, C]
    int T, C;
};
__device__ inline float conv_x(const ConvArgs& a, int t, int c) {
    return bf16_to_f32(t >= 0 ? a.x[static_cast<int64_t>(t) * a.C + c] : a.state[static_cast<int64_t>(3 + t) * a.C + c]);
}
__global__ void k_sconv(ConvArgs a) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(a.T) * a.C) return;
    const int t = static_cast<int>(idx / a.C), c = static_cast<int>(idx % a.C);
    const float xt = conv_x(a, t, c);
    float acc = 0.0f, y;
    if (a.dyn) {
        const uint16_t* dy = a.dyn + (static_cast<int64_t>(t) * (a.C / a.head_width) + c / a.head_width) * 4;
        for (int l = 0; l < 4; ++l) {
            const float w = bf16_to_f32(a.taps[static_cast<int64_t>(l) * a.C + c]) + bf16_to_f32(dy[l]);
            acc = fmaf(w, conv_x(a, t - l, c), acc);
        }
        y = (acc + xt) * 0.33333334f;   // 9^-0.5
    } else {
        for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(a.taps[static_cast<int64_t>(c) * 4 + k]), conv_x(a, t - 3 + k, c), acc);
        y = (acc + xt) * 0.4472136f;    // 5^-0.5
    }
    if (a.addend) {
        float base = bf16_to_f32(a.addend[idx]);
        if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
        y = base + y;
    }
    a.out[idx] = f32_to_bf16(y);
}

// New conv state after a chunk of T rows: the inputs at the last 3 positions. One thread per channel.
__global__ void k_state_update(const uint16_t* x, uint16_t* state, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int i = 0; i < 3; ++i) {
        const int t = T - 3 + i;   // chunk row of the new state entry i
        state[static_cast<int64_t>(i) * C + c] = t >= 0 ? x[static_cast<int64_t>(t) * C + c] : state[static_cast<int64_t>(i + T) * C + c];
    }
}

// Keys: per-head L2 clip (no scale). Values: per-head RMS norm without weight. Input: conv outputs [T, H * W].
// One thread per (token, head, key or value).
__global__ void k_kv_finish(const uint16_t* yk, const uint16_t* yv, uint16_t* kc, uint16_t* vc, int T, int H, int W, float threshold,
                            float eps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t rows = static_cast<int64_t>(T) * H;
    if (idx >= 2 * rows) return;
    const bool is_v = idx >= rows;
    const int64_t row = is_v ? idx - rows : idx;
    const uint16_t* y = (is_v ? yv : yk) + row * W;
    uint16_t* o = (is_v ? vc : kc) + row * W;
    float ss = 0.0f;
    for (int d = 0; d < W; ++d) {
        const float v = bf16_to_f32(y[d]);
        ss += v * v;
    }
    float f;
    if (is_v) f = rsqrtf(ss / static_cast<float>(W) + eps);
    else f = fminf(threshold / (sqrtf(ss) + eps), 1.0f);
    for (int d = 0; d < W; ++d) o[d] = f32_to_bf16(bf16_to_f32(y[d]) * f);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention of one chunk for one layer application, with the relative term, the sink and the output gate.
// Query at position pos = pos0 + t reads the keys lo..pos (lo = 0, or pos - (window - 1) for a local layer).
// A key at position j >= pos0 is read from the chunk buffer, an earlier key from the cache slot j mod cap.
//   logit_j = (q . k_j) * scaling + rel[pos - j]     (rel is 0 at distances >= extent)
//   o = sum_j softmax_j * v_j (ascending j, FP32);  lse = log(sum_j exp(logit_j))
//   out = bf16(o * sigmoid(gate) * sigmoid(lse - sink))
// The sink is one more logit with a zero value: sigmoid(lse - sink) is the probability mass of the real keys.
// Grid (H, T), 128 threads (one per value dimension).
struct AttnArgs {
    const uint16_t* q;        // [T, H, 128]
    const uint16_t* rel;      // [T, H, extent]
    const uint16_t* gate;     // [T, H * 128]
    const uint16_t* sink;     // [T, H]
    const uint16_t* kc;       // chunk keys [T, KH, 128]
    const uint16_t* vc;
    const uint16_t* kcache;   // [cap, KH, 128]
    const uint16_t* vcache;
    float* scratch;           // [T * H, maxkeys]
    uint16_t* out;            // [T, H * 128]
    int64_t pos0, cap, maxkeys;
    int window, extent, H, KH;
    float scaling;
};
__global__ void k_attn(AttnArgs a) {
    __shared__ float qs[128];
    __shared__ float sh[128];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    qs[d] = bf16_to_f32(a.q[row * 128 + d]);
    __syncthreads();
    const int64_t pos = a.pos0 + t;
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    float* L = a.scratch + row * a.maxkeys;
    const uint16_t* rel = a.rel + row * a.extent;
    float mx = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        const int64_t j = lo + jj;
        const uint16_t* k = mx::key_in_chunk(j, a.pos0) ? a.kc + ((j - a.pos0) * a.KH + g) * 128
                                                        : a.kcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        float dot = 0.0f;
        for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[dd], bf16_to_f32(k[dd]), dot);
        float l = dot * a.scaling;
        const int64_t dist = pos - j;
        if (dist < a.extent) l = l + bf16_to_f32(rel[dist]);
        L[jj] = l;
        mx = fmaxf(mx, l);
    }
    const float m = block_max(mx, sh);
    for (int64_t jj = d; jj < n; jj += 128) L[jj] = expf(L[jj] - m);
    __syncthreads();
    float s = 0.0f, acc = 0.0f;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t j = lo + jj;
        const uint16_t* v = mx::key_in_chunk(j, a.pos0) ? a.vc + ((j - a.pos0) * a.KH + g) * 128
                                                        : a.vcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        const float w = L[jj];
        s += w;
        acc = fmaf(w, bf16_to_f32(v[d]), acc);
    }
    const float o = acc / s;
    const float lse = m + logf(s);
    float res = o * sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
    res = res * sigmoidf(lse - bf16_to_f32(a.sink[row]));
    a.out[row * 128 + d] = f32_to_bf16(res);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention, version 2 of the numerics (EngineOptions::attn_def = 2; docs/ARCHITECTURE.md section 4.1). The two
// products are tensor-core products with BF16 operands, and the rounding points are those of the Hugging Face
// implementation (modeling_inkling2_loop.py, eager_attention_forward). Same arguments and key range as k_attn.
//   dot_j = sum over the 128 dimensions of q * k_j: the FP32 accumulator starts at 0 and passes through one
//           m16n8k16 instruction per group of 16 dimensions, in ascending dimension (the order of the GEMM)
//   l_j   = bf16(bf16(bf16(dot_j) * scaling) + rel[pos - j])     (no add at distances >= extent)
//   m     = max(max_j l_j, sink);  e_j = expf(l_j - m)
//   S     = (sum of the block sums in ascending block) + expf(sink - m). A block is the 16 key positions
//           16 c .. 16 c + 15 (absolute positions); a key outside the key range gives +0; the sum of one block
//           has the tree order of attn2_sum16
//   p_j   = bf16(e_j / S)
//   o_d   = sum over the keys of p_j * v_j[d]: the FP32 accumulator starts at 0 and passes through one m16n8k16
//           instruction per block, in ascending block, from the block of the first key to the block of the
//           query position. A key of a block outside the key range has p = +0 (its value operand is +0 here;
//           hypothesis H2: the result does not depend on a finite value operand of such a key)
//   out_d = bf16(bf16(o_d) * sigmoid(gate_d))
// No value depends on the chunk size or on the row of the chunk: the grid of the blocks is on absolute positions.
// The scratch row of the query holds BF16 values: slot = key position - 16 * floor(first key / 16).
// Grid (H, T), 128 threads. The query is row 0 of the 16 x 16 A operand; the other rows are zero.
__device__ inline uint16_t attn2_logit(float dot, float scaling, bool has_rel, uint16_t rel) {
    float y = bf16_to_f32(f32_to_bf16(dot));
    y = bf16_to_f32(f32_to_bf16(y * scaling));
    if (has_rel) y = y + bf16_to_f32(rel);
    return f32_to_bf16(y);
}
__device__ inline float attn2_sum16(const float* e) {
    return (((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]))) +
           (((e[8] + e[9]) + (e[10] + e[11])) + ((e[12] + e[13]) + (e[14] + e[15])));
}
__device__ inline uint16_t attn2_prob(uint16_t logit, float m, float S) { return f32_to_bf16(expf(bf16_to_f32(logit) - m) / S); }
__device__ inline uint16_t attn2_out(float o, uint16_t gate) { return f32_to_bf16(bf16_to_f32(f32_to_bf16(o)) * sigmoidf(bf16_to_f32(gate))); }
__global__ void k_attn_v2(AttnArgs a) {
    __shared__ float sh[128];
    const int t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
    const int warp = tid >> 5, lg = (tid & 31) >> 2, lt = tid & 3;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    const int64_t pos = a.pos0 + t;
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t base = lo / 16 * 16;                 // first position of the block grid of this query
    const int64_t nb = (pos - base) / 16 + 1;          // blocks
    uint16_t* L = reinterpret_cast<uint16_t*>(a.scratch + row * a.maxkeys);
    const uint16_t* q = a.q + row * 128;
    const uint16_t* rel = a.rel + row * a.extent;
    const float sink = bf16_to_f32(a.sink[row]);
    // Logits. Warp w makes the key tiles w, w + 4, ... of 8 keys (key index from the first key).
    float mx = tid == 0 ? sink : -INFINITY;
    for (int64_t j0 = lo + 8 * warp; j0 <= pos; j0 += 32) {
        const int64_t jk = j0 + lg;                    // key of the B column of this lane
        const uint16_t* k = nullptr;
        if (jk <= pos)
            k = mx::key_in_chunk(jk, a.pos0) ? a.kc + ((jk - a.pos0) * a.KH + g) * 128 : a.kcache + (mx::cache_slot(jk, a.cap) * a.KH + g) * 128;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < 8; ++s) {
            const int ka = 16 * s + 2 * lt;
            const uint32_t a0 = lg == 0 ? ld_pair(q + ka) : 0u;
            const uint32_t a2 = lg == 0 ? ld_pair(q + ka + 8) : 0u;
            const uint32_t b0 = k ? ld_pair(k + ka) : 0u;
            const uint32_t b1 = k ? ld_pair(k + ka + 8) : 0u;
            mma_bf16(acc, a0, 0u, a2, 0u, b0, b1);
        }
        if (lg != 0) continue;
        for (int i = 0; i < 2; ++i) {
            const int64_t j = j0 + 2 * lt + i;
            if (j > pos) continue;
            const int64_t dist = pos - j;
            const uint16_t l = attn2_logit(acc[i], a.scaling, dist < a.extent, dist < a.extent ? rel[dist] : static_cast<uint16_t>(0));
            L[j - base] = l;
            mx = fmaxf(mx, bf16_to_f32(l));
        }
    }
    const float m = block_max(mx, sh);
    // The sum S: 128 blocks at a time; thread 0 adds the block sums in ascending block.
    float S = 0.0f;
    for (int64_t b0 = 0; b0 < nb; b0 += 128) {
        const int64_t b = b0 + tid;
        float bs = 0.0f;
        if (b < nb) {
            float e[16];
            for (int i = 0; i < 16; ++i) {
                const int64_t j = base + 16 * b + i;
                e[i] = (j >= lo && j <= pos) ? expf(bf16_to_f32(L[j - base]) - m) : 0.0f;
            }
            bs = attn2_sum16(e);
        }
        sh[tid] = bs;
        __syncthreads();
        if (tid == 0) {
            const int cnt = nb - b0 < 128 ? static_cast<int>(nb - b0) : 128;
            for (int i = 0; i < cnt; ++i) S += sh[i];
        }
        __syncthreads();
    }
    if (tid == 0) sh[0] = S + expf(sink - m);
    __syncthreads();
    S = sh[0];
    __syncthreads();
    // Probabilities, in place; +0 in the slots of the blocks that are outside the key range.
    for (int64_t slot = tid; slot < 16 * nb; slot += 128) {
        const int64_t j = base + slot;
        L[slot] = (j >= lo && j <= pos) ? attn2_prob(L[slot], m, S) : static_cast<uint16_t>(0);
    }
    __syncthreads();
    // Values. Warp w makes the value dimensions 32 w .. 32 w + 31 (4 column tiles of 8 dimensions).
    float o[4][4];
    for (int nt = 0; nt < 4; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint16_t* Lb = L + 16 * b;
        const uint32_t a0 = lg == 0 ? ld_pair(Lb + 2 * lt) : 0u;
        const uint32_t a2 = lg == 0 ? ld_pair(Lb + 2 * lt + 8) : 0u;
        const uint16_t* v[4];
        for (int i = 0; i < 4; ++i) {
            const int64_t j = base + 16 * b + 2 * lt + (i & 1) + (i >> 1) * 8;
            v[i] = nullptr;
            if (j >= lo && j <= pos)
                v[i] = mx::key_in_chunk(j, a.pos0) ? a.vc + ((j - a.pos0) * a.KH + g) * 128 : a.vcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        }
        for (int nt = 0; nt < 4; ++nt) {
            const int d = 32 * warp + 8 * nt + lg;
            const uint32_t b0 = (v[0] ? static_cast<uint32_t>(v[0][d]) : 0u) | ((v[1] ? static_cast<uint32_t>(v[1][d]) : 0u) << 16);
            const uint32_t b1 = (v[2] ? static_cast<uint32_t>(v[2][d]) : 0u) | ((v[3] ? static_cast<uint32_t>(v[3][d]) : 0u) << 16);
            mma_bf16(o[nt], a0, 0u, a2, 0u, b0, b1);
        }
    }
    if (lg != 0) return;
    for (int nt = 0; nt < 4; ++nt) {
        for (int i = 0; i < 2; ++i) {
            const int d = 32 * warp + 8 * nt + 2 * lt + i;
            a.out[row * 128 + d] = attn2_out(o[nt][i], a.gate[row * 128 + d]);
        }
    }
}

// Copy the keys and values of a chunk into the cache (slot = position mod cap). Rows before first_row are not
// written (a later row of the same chunk has the same slot). One thread per BF16 pair of K and V.
__global__ void k_kv_write(const uint16_t* kc, const uint16_t* vc, uint16_t* kcache, uint16_t* vcache, int64_t pos0, int first_row,
                           int T, int64_t cap, int row_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T - first_row) * row_elems) return;
    const int64_t t = first_row + idx / row_elems;
    const int64_t e = idx % row_elems;
    const int64_t slot = mx::cache_slot(pos0 + t, cap);
    kcache[slot * row_elems + e] = kc[t * row_elems + e];
    vcache[slot * row_elems + e] = vc[t * row_elems + e];
}

// ---------------------------------------------------------------------------------------------------------------
// Router: selection value = sigmoid(logit) + bias; the top-k experts in descending value (a tie selects the lower
// index). Weights: sigmoid(logit) of the selected experts, divided by their sum, times route_scale; computed
// through log-sigmoid, with the sum order ((0+2)+(1+3))+((4+6)+(5+7)). One thread per token. k = 8, E <= 128.
__global__ void k_route(const float* logits, const float* bias, int32_t* ids, float* gamma, int T, int E, float route_scale) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* l = logits + static_cast<int64_t>(t) * E;
    float sel[128];
    for (int e = 0; e < E; ++e) sel[e] = 1.0f / (1.0f + expf(-l[e])) + bias[e];
    float logp[8];
    for (int k = 0; k < 8; ++k) {
        int best = 0;
        for (int e = 1; e < E; ++e)
            if (sel[e] > sel[best]) best = e;
        ids[t * 8 + k] = best;
        const float x = l[best];
        logp[k] = fminf(x, 0.0f) - log1pf(expf(-fabsf(x)));
        sel[best] = -INFINITY;
    }
    float m = logp[0];
    for (int k = 1; k < 8; ++k) m = fmaxf(m, logp[k]);
    float sh[8];
    for (int k = 0; k < 8; ++k) sh[k] = expf(logp[k] - m);
    const float total = ((sh[0] + sh[2]) + (sh[1] + sh[3])) + ((sh[4] + sh[6]) + (sh[5] + sh[7]));
    const float lse = m + logf(total);
    for (int k = 0; k < 8; ++k) gamma[t * 8 + k] = expf(logp[k] - lse) * route_scale;
}

// NVFP4 expert rows to BF16 without the outer scale: value = E2M1 * E4M3 block scale (exact).
// w: [E, N, K / 2] bytes (two values per byte, low nibble first); sc: [E, N, K / 16].
// Slot s of the output [slots, N, K] gets expert slot_expert[s]. Grid: (ceil(N * K / 2 / threads), slots).
__global__ void k_dequant_nvfp4(const uint8_t* w, const uint8_t* sc, const int32_t* slot_expert, uint16_t* out, int N, int K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int half = K / 2;
    const int64_t per = static_cast<int64_t>(N) * half;
    if (idx >= per) return;
    const int64_t e = slot_expert[blockIdx.y];
    const int64_t n = idx / half;
    const int b = static_cast<int>(idx % half);
    const uint8_t byte = w[e * per + idx];
    const uint8_t s = sc[(e * N + n) * (K / 16) + b / 8];
    uint16_t* o = out + (static_cast<int64_t>(blockIdx.y) * per + idx) * 2;
    o[0] = f32_to_bf16(mx::nvfp4_inner(byte, 0, s));
    o[1] = f32_to_bf16(mx::nvfp4_inner(byte, 1, s));
}

// NVFP4 expert rows to BF16 with the outer scale in the weight: value = bf16(E2M1 * E4M3 block scale * slot_scale[slot])
// (one FP32 product of the exact inner value and the scale, one rounding). Same layout and grid as k_dequant_nvfp4.
__global__ void k_dequant_nvfp4_scaled(const uint8_t* w, const uint8_t* sc, const int32_t* slot_expert, const float* slot_scale,
                                       uint16_t* out, int N, int K) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int half = K / 2;
    const int64_t per = static_cast<int64_t>(N) * half;
    if (idx >= per) return;
    const int64_t e = slot_expert[blockIdx.y];
    const int64_t n = idx / half;
    const int b = static_cast<int>(idx % half);
    const uint8_t byte = w[e * per + idx];
    const uint8_t s = sc[(e * N + n) * (K / 16) + b / 8];
    const float os = slot_scale[blockIdx.y];
    uint16_t* o = out + (static_cast<int64_t>(blockIdx.y) * per + idx) * 2;
    o[0] = f32_to_bf16(mx::nvfp4_inner(byte, 0, s) * os);
    o[1] = f32_to_bf16(mx::nvfp4_inner(byte, 1, s) * os);
}

// MXFP8 expert rows to BF16: value = E4M3 * 2^(scale - 127). w: [E, N, K]; sc: [E, N, K / 32].
// inexact counts the values that are not exact in BF16 (expected 0). Grid: (ceil(N * K / threads), slots).
__global__ void k_dequant_mxfp8(const uint8_t* w, const uint8_t* sc, const int32_t* slot_expert, uint16_t* out, int N, int K,
                                unsigned int* inexact) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t per = static_cast<int64_t>(N) * K;
    if (idx >= per) return;
    const int64_t e = slot_expert[blockIdx.y];
    const int64_t n = idx / K;
    const int k = static_cast<int>(idx % K);
    const float v = mx::mxfp8_value(w[e * per + idx], sc[(e * N + n) * (K / 32) + k / 32]);
    const uint16_t h = f32_to_bf16(v);
    if (bf16_to_f32(h) != v && v == v) atomicAdd(inexact, 1u);
    out[static_cast<int64_t>(blockIdx.y) * per + idx] = h;
}

// Soft-capped SwiGLU of interleaved (gate, up) columns, times the routing weight of the row:
//   act[r, j] = bf16(((cap_g * tanh(g / cap_g)) * sigmoid(g)) * (cap_u * tanh(u / cap_u)) * gamma)
// gu: [R, 2 * J]; gamma is indexed by the flat (token * 8 + slot) index of the row.
__global__ void k_swiglu(const uint16_t* gu, const float* gamma, const int32_t* rowflat, uint16_t* act, int64_t R, int J, float gate_cap,
                         float up_cap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= R * J) return;
    const int64_t r = idx / J;
    const float g = bf16_to_f32(gu[idx * 2]);
    const float u = bf16_to_f32(gu[idx * 2 + 1]);
    const float gc = gate_cap * tanhf(g / gate_cap);
    const float uc = up_cap * tanhf(u / up_cap);
    const float y = ((gc * sigmoidf(g)) * uc) * gamma[rowflat[r]];
    act[idx] = f32_to_bf16(y);
}

// Sum of the 8 expert rows of each token in slot order (FP32), rounded one time to BF16.
__global__ void k_combine(const uint16_t* down, const int32_t* src2dst, uint16_t* out, int T, int D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * D) return;
    const int64_t t = idx / D;
    const int d = static_cast<int>(idx % D);
    float acc = 0.0f;
    for (int s = 0; s < 8; ++s) acc += bf16_to_f32(down[static_cast<int64_t>(src2dst[t * 8 + s]) * D + d]);
    out[idx] = f32_to_bf16(acc);
}

// Final soft cap of the logits: cap * tanh(x / cap), in place, for the first `vocab` columns of each row.
__global__ void k_softcap(float* logits, int64_t rows, int64_t stride, int vocab, float cap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * vocab) return;
    const int64_t o = (idx / vocab) * stride + idx % vocab;
    logits[o] = cap * tanhf(logits[o] / cap);
}

}  // namespace mxk
