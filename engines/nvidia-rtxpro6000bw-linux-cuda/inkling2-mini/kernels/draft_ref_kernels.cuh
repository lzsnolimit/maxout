// Reference kernels of the draft model (mtp.safetensors) of Inkling 2 Mini.
// Purpose: a clear and correct path. Speed is not a goal. The computation and its sources: docs/DRAFT_MODEL.md.
// Rules of this file (the rules of kernels/ref_kernels.cuh):
//  - Stored activations are BF16. Sums are FP32. The translation unit is compiled with -fmad=false.
//  - Each kernel has a fixed operation order per output value.
// Kernels of kernels/ref_kernels.cuh that the draft path uses without change: k_gemm_mma (all linear layers),
// k_rms_norm (first input norm), k_embed_norm (anchor embedding), k_kv_write (context K/V), k_checksum (loader).
// The element formulas (activation, recurrent head, draft logit, rotation) are in src/spec/draft_math.hpp and
// have host tests.
//
// Include rule: this file needs kernels/ref_kernels.cuh before it (namespace mxk: block_sum, block_max). It does
// not include that file itself, because the kernels of ref_kernels.cuh have external linkage and
// src/engine/ref_engine.cu defines them too: src/engine/draft_ref.cu includes both files inside an unnamed
// namespace (internal linkage), after the headers below.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "spec/draft_math.hpp"

namespace mxd {

using mx::bf16_to_f32;
using mx::f32_to_bf16;
using mxk::block_max;
using mxk::block_sum;

// ---------------------------------------------------------------------------------------------------------------
// Fuse of the target features and RMSNorm ("dflare" norm). feat: BF16 [T, taps, D]; alpha: FP32 [taps] (softmax
// of one row of fuse_weight); w: BF16 [D].
//   mixed = sum_tap feat[tap] * alpha[tap]   (FP32, ascending tap)
//   out = bf16(mixed * rsqrt(mean(mixed^2) + eps) * w)
// One block per row, 256 threads.
__global__ void k_fuse_norm(const uint16_t* feat, const float* alpha, const uint16_t* w, uint16_t* out, int taps, int D, float eps) {
    __shared__ float sh[256];
    const int64_t t = blockIdx.x;
    const uint16_t* x = feat + t * taps * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float m = 0.0f;
        for (int k = 0; k < taps; ++k) m += bf16_to_f32(x[static_cast<int64_t>(k) * D + d]) * alpha[k];
        ss += m * m;
    }
    const float rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float m = 0.0f;
        for (int k = 0; k < taps; ++k) m += bf16_to_f32(x[static_cast<int64_t>(k) * D + d]) * alpha[k];
        m = m * rstd;
        out[t * D + d] = f32_to_bf16(m * bf16_to_f32(w[d]));
    }
}

// Copies one BF16 row (the mask embedding) to rows row0..row0 + rows - 1 of out [*, D]. One thread per value.
__global__ void k_fill_rows(const uint16_t* src, uint16_t* out, int row0, int rows, int D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(rows) * D) return;
    out[static_cast<int64_t>(row0) * D + idx] = src[idx % D];
}

// Residual add and RMSNorm in one step:
//   s = residual + x (FP32); residual = bf16(s); out = bf16(s * rsqrt(mean(s^2) + eps) * w)
// The norm reads the sum before its rounding. out can be the same buffer as x. One block per row, 256 threads.
__global__ void k_add_norm(const uint16_t* x, uint16_t* residual, const uint16_t* w, uint16_t* out, int D, float eps) {
    __shared__ float sh[256];
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float s = bf16_to_f32(residual[off + d]) + bf16_to_f32(x[off + d]);
        ss += s * s;
    }
    const float rstd = rsqrtf(block_sum(ss, sh) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float s = bf16_to_f32(residual[off + d]) + bf16_to_f32(x[off + d]);
        float y = s * rstd;
        y = y * bf16_to_f32(w[d]);
        residual[off + d] = f32_to_bf16(s);
        out[off + d] = f32_to_bf16(y);
    }
}

// Per-head RMSNorm (when w is not null) and rotary position code, in place.
// x: BF16 rows of `stride` values; the heads start at column col0; each head has 128 values. w: BF16 [128].
// cos_sin: FP32 [T, 128] = 64 cosines then 64 sines of the position of each row.
//   with w:  y = bf16(x * (1 / sqrt(mean(x^2) + eps)) * w)     (sum in ascending index)
//   then:    o1 = y1 * cos - y2 * sin;  o2 = y2 * cos + y1 * sin   (y1 = first half, y2 = second half), to BF16
// One thread per (row, head).
__global__ void k_head_norm_rope(uint16_t* x, int64_t stride, int col0, int heads, const uint16_t* w, const float* cos_sin, int T,
                                 float eps) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * heads) return;
    const int64_t t = idx / heads;
    const int h = static_cast<int>(idx % heads);
    uint16_t* p = x + t * stride + col0 + static_cast<int64_t>(h) * 128;
    const float* cs = cos_sin + t * 128;
    float inv = 1.0f;
    if (w) {
        float ss = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float v = bf16_to_f32(p[d]);
            ss += v * v;
        }
        inv = 1.0f / sqrtf(ss / 128.0f + eps);
    }
    for (int i = 0; i < 64; ++i) {
        float y1 = bf16_to_f32(p[i]), y2 = bf16_to_f32(p[64 + i]);
        if (w) {
            y1 = mx::spec::round_bf16(y1 * inv * bf16_to_f32(w[i]));
            y2 = mx::spec::round_bf16(y2 * inv * bf16_to_f32(w[64 + i]));
        }
        const mx::spec::RopePair r = mx::spec::rope_rotate(y1, y2, cs[i], cs[64 + i]);
        p[i] = f32_to_bf16(r.o1);
        p[64 + i] = f32_to_bf16(r.o2);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Attention of one draft block (B rows of one stream). Each row reads the same keys: the context positions
// ctx_lo..ctx_hi - 1 from the cache (slot = position mod cap), then all B rows of the block (both directions).
// No relative logits, no gate, no sink.
//   logit_j = (q . k_j) * scaling;  out = bf16(sum_j softmax_j * v_j)   (FP32, keys in the order above)
// Grid (H, B), 128 threads (one per value dimension). scratch: FP32 [B * H, maxkeys].
struct DraftAttnArgs {
    const uint16_t* q;        // [B, H, 128]
    const uint16_t* kb;       // block keys [B, KH, 128]
    const uint16_t* vb;
    const uint16_t* kcache;   // [cap, KH, 128]
    const uint16_t* vcache;
    float* scratch;
    uint16_t* out;            // [B, H * 128]
    int64_t ctx_lo, ctx_hi, cap, maxkeys;
    int B, H, KH;
    float scaling;
};
__global__ void k_draft_attn(DraftAttnArgs a) {
    __shared__ float qs[128];
    __shared__ float sh[128];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    qs[d] = bf16_to_f32(a.q[row * 128 + d]);
    __syncthreads();
    const int64_t nctx = a.ctx_hi - a.ctx_lo;
    const int64_t n = nctx + a.B;
    float* L = a.scratch + row * a.maxkeys;
    float mx = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        const uint16_t* k = jj < nctx ? a.kcache + (((a.ctx_lo + jj) % a.cap) * a.KH + g) * 128 : a.kb + ((jj - nctx) * a.KH + g) * 128;
        float dot = 0.0f;
        for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[dd], bf16_to_f32(k[dd]), dot);
        const float l = dot * a.scaling;
        L[jj] = l;
        mx = fmaxf(mx, l);
    }
    const float m = block_max(mx, sh);
    for (int64_t jj = d; jj < n; jj += 128) L[jj] = expf(L[jj] - m);
    __syncthreads();
    float s = 0.0f, acc = 0.0f;
    for (int64_t jj = 0; jj < n; ++jj) {
        const uint16_t* v = jj < nctx ? a.vcache + (((a.ctx_lo + jj) % a.cap) * a.KH + g) * 128 : a.vb + ((jj - nctx) * a.KH + g) * 128;
        const float w = L[jj];
        s += w;
        acc = fmaf(w, bf16_to_f32(v[d]), acc);
    }
    a.out[row * 128 + d] = f32_to_bf16(acc / s);
}

// ---------------------------------------------------------------------------------------------------------------
// Dense MLP activation: out = bf16(silu(gate) * up). gate, up, out: BF16 [n]. One thread per value.
__global__ void k_silu_mul(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = mx::spec::silu_mul(gate[idx], up[idx]);
}

// ---------------------------------------------------------------------------------------------------------------
// Recurrent head.
// Input rows of the context part of rnn_proj: out[s] = [hidden[s], f_rnn], BF16 [S, 2 D]. One thread per value.
__global__ void k_cat_hidden_frnn(const uint16_t* hidden, const uint16_t* f_rnn, uint16_t* out, int S, int D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S) * 2 * D) return;
    const int64_t s = idx / (2 * D);
    const int c = static_cast<int>(idx % (2 * D));
    out[idx] = c < D ? hidden[s * D + c] : f_rnn[c - D];
}

// x[r, c] = x[r, c] + bias[c] (FP32; the bias is BF16 in the file and is used as FP32). One thread per value.
__global__ void k_add_bias(float* x, const uint16_t* bias, int rows, int n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(rows) * n) return;
    x[idx] = x[idx] + bf16_to_f32(bias[idx % n]);
}

// Input row of the step part of rnn_proj: out = [state, markov_w1[prev]], BF16 [2 R]. One thread per value.
__global__ void k_cat_state_prev(const uint16_t* state, const uint16_t* w1, int32_t prev, uint16_t* out, int R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 2 * R) return;
    out[c] = c < R ? state[c] : w1[static_cast<int64_t>(prev) * R + (c - R)];
}

// Gate of one step: raw = context + step (FP32 [3 R]: gate, candidate, output parts), then the element rule
// markov_gate_elem. state is read and written; latent is written. One thread per element.
__global__ void k_markov_gate(const float* context, const float* step, uint16_t* state, uint16_t* latent, int R) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= R) return;
    const float rg = context[c] + step[c];
    const float rc = context[R + c] + step[R + c];
    const float ro = context[2 * R + c] + step[2 * R + c];
    const mx::spec::MarkovElem e = mx::spec::markov_gate_elem(rg, rc, ro, state[c]);
    state[c] = e.state;
    latent[c] = e.latent;
}

// Draft logits of one step: out[v] = float(draft_logit(base[v], bias_sum[v], fold_bias[v], cap)). The output is
// the BF16 value as FP32 (the host reads it). One thread per token.
__global__ void k_draft_logits(const uint16_t* base, const float* bias_sum, const uint16_t* fold_bias, float* out, int V, float cap) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    out[v] = bf16_to_f32(mx::spec::draft_logit(base[v], bias_sum[v], fold_bias[v], cap));
}

}  // namespace mxd
