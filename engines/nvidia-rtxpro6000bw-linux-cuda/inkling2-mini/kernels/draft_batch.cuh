// Kernels of the batched draft step (node D2): the draft model of kernels/draft_ref_kernels.cuh for S streams
// in one forward (S x 8 block rows), with the context K/V of all streams at a fixed stride per stream.
// Include after kernels/ref_kernels.cuh. Formulas and sources: docs/DRAFT_MODEL.md section 3.
// The draft tokens decide only how many tokens a round gives. They can not change the output of the engine
// (each draft passes the accept rule), so this file has no bit rule against the reference path; the element
// formulas and the sum orders are those of the reference kernels all the same.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "kernels/draft_ref_kernels.cuh"
#include "spec/draft_math.hpp"

namespace mxd {

inline constexpr int kDraftBlock = 8;

// Block input: row s * 8 = the normalised embedding of the anchor of stream s (anchor [S, D]); rows s * 8 + 1..7
// = the mask embedding. One thread per value of x [S * 8, D].
__global__ void k_draft_block_in(const uint16_t* anchor, const uint16_t* mask, uint16_t* x, int S, int D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S) * kDraftBlock * D) return;
    const int64_t row = idx / D;
    const int d = static_cast<int>(idx % D);
    x[idx] = row % kDraftBlock == 0 ? anchor[row / kDraftBlock * D + d] : mask[d];
}

// Per stream of a draft step.
struct DraftStreamInfo {
    int64_t ctx_lo, ctx_hi;   // context positions ctx_lo..ctx_hi - 1 of this layer
    int64_t cache_off;        // bytes from the cache of stream slot 0 (this layer) to the cache of the stream
};

// Block attention for S streams with staged key and value blocks (structure of mxd::k_dec_attn_blk; the
// statements of one output value are those of k_draft_attn: dot product in ascending dimension, sums in the key
// order context then block). Row t = s * 8 + b reads the context keys of stream s and the 8 block rows of s.
// Grid (KH, S * 8), 128 threads; HG = H / KH query heads per key head. scratch: FP32 [S * 8 * H, maxkeys].
// The key and value rows are 16-byte aligned.
struct DraftAttnBArgs {
    const uint16_t* q;        // [S * 8, H, 128]
    const uint16_t* kb;       // block keys [S * 8, KH, 128]
    const uint16_t* vb;
    const uint16_t* kcache;   // cache of slot 0: [cap, KH, 128]
    const uint16_t* vcache;
    const DraftStreamInfo* info;   // [S]
    float* scratch;
    uint16_t* out;            // [S * 8, H * 128]
    int64_t cap, maxkeys;
    int H, KH;
    float scaling;
};
__device__ inline uint16_t draft_u4(const uint4& v, int e) {
    const uint32_t w = (e >> 1) == 0 ? v.x : ((e >> 1) == 1 ? v.y : ((e >> 1) == 2 ? v.z : v.w));
    return static_cast<uint16_t>((w >> (16 * (e & 1))) & 0xffffu);
}
template <int HG>
__global__ void k_draft_attn_b(DraftAttnBArgs a) {
    __shared__ __align__(16) uint16_t sv[128 * 128];
    __shared__ float sl[HG][128];
    __shared__ float qs[HG][128];
    __shared__ float sh[128];
    const int t = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int s = t / kDraftBlock;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[hh][d] = bf16_to_f32(a.q[(row0 + hh) * 128 + d]);
    __syncthreads();
    const DraftStreamInfo si = a.info[s];
    const uint16_t* kcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.kcache) + si.cache_off);
    const uint16_t* vcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.vcache) + si.cache_off);
    const int64_t nctx = si.ctx_hi - si.ctx_lo;
    const int64_t n = nctx + kDraftBlock;
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const int64_t s0 = si.ctx_lo % a.cap;
    const uint16_t* blk_k = a.kb + (static_cast<int64_t>(s) * kDraftBlock * a.KH + g) * 128;
    const uint16_t* blk_v = a.vb + (static_cast<int64_t>(s) * kDraftBlock * a.KH + g) * 128;
    float* L = a.scratch + row0 * a.maxkeys;
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        int64_t slot = s0 + jj;
        if (slot >= a.cap) slot -= a.cap;
        const uint4* k = reinterpret_cast<const uint4*>(jj < nctx ? kcache + slot * kstride + g * 128 : blk_k + (jj - nctx) * kstride);
        uint4 r[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = k[i];
        float dot[HG] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kv = bf16_to_f32(draft_u4(r[i], e));
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[hh][i * 8 + e], kv, dot[hh]);
            }
        }
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float l = dot[hh] * a.scaling;
            L[static_cast<int64_t>(hh) * a.maxkeys + jj] = l;
            mxv[hh] = fmaxf(mxv[hh], l);
        }
    }
    float m[HG] = {};
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = mxk::block_max(mxv[hh], sh);
    float sum[HG] = {}, acc[HG] = {};
    for (int64_t j0 = 0; j0 < n; j0 += 128) {
        const int cnt = n - j0 < 128 ? static_cast<int>(n - j0) : 128;
        if (d < cnt) {
            const int64_t jj = j0 + d;
            int64_t slot = s0 + jj;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* v = reinterpret_cast<const uint4*>(jj < nctx ? vcache + slot * kstride + g * 128 : blk_v + (jj - nctx) * kstride);
            uint4 r[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) r[i] = v[i];
            uint4* dst = reinterpret_cast<uint4*>(sv + d * 128);
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = r[i];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) sl[hh][d] = expf(L[static_cast<int64_t>(hh) * a.maxkeys + jj] - m[hh]);
        }
        __syncthreads();
        for (int i = 0; i < cnt; ++i) {
            const float vv = bf16_to_f32(sv[i * 128 + d]);
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                const float w = sl[hh][i];
                sum[hh] += w;
                acc[hh] = fmaf(w, vv, acc[hh]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) a.out[(row0 + hh) * 128 + d] = f32_to_bf16(acc[hh] / sum[hh]);
}

// Block attention with one CTA per (stream, key group) (idea F6): the 8 block rows of a stream read the same
// keys, so the 128 threads hold the sums of the 8 x HG query heads and load each key and value row one time
// (k_draft_attn_b loads them once per block row). The statements of each output value are those of
// k_draft_attn_b. Grid (KH, S), 128 threads.
template <int HG>
__global__ void k_draft_attn_s(DraftAttnBArgs a) {
    constexpr int NQ = HG * kDraftBlock;
    __shared__ __align__(16) uint16_t sv[128 * 128];
    __shared__ float sl[NQ][128];
    __shared__ float qs[NQ][128];
    __shared__ float sh[128];
    const int s = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int64_t t0 = static_cast<int64_t>(s) * kDraftBlock;
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) qs[qi][d] = bf16_to_f32(a.q[((t0 + qi / HG) * a.H + static_cast<int64_t>(g) * HG + qi % HG) * 128 + d]);
    __syncthreads();
    const DraftStreamInfo si = a.info[s];
    const uint16_t* kcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.kcache) + si.cache_off);
    const uint16_t* vcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(a.vcache) + si.cache_off);
    const int64_t nctx = si.ctx_hi - si.ctx_lo;
    const int64_t n = nctx + kDraftBlock;
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const int64_t s0 = si.ctx_lo % a.cap;
    const uint16_t* blk_k = a.kb + (t0 * a.KH + g) * 128;
    const uint16_t* blk_v = a.vb + (t0 * a.KH + g) * 128;
    float mxv[NQ];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) mxv[qi] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        int64_t slot = s0 + jj;
        if (slot >= a.cap) slot -= a.cap;
        const uint4* k = reinterpret_cast<const uint4*>(jj < nctx ? kcache + slot * kstride + g * 128 : blk_k + (jj - nctx) * kstride);
        uint4 r[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = k[i];
        float dot[NQ] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kv = bf16_to_f32(draft_u4(r[i], e));
#pragma unroll
                for (int qi = 0; qi < NQ; ++qi) dot[qi] = fmaf(qs[qi][i * 8 + e], kv, dot[qi]);
            }
        }
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            const float l = dot[qi] * a.scaling;
            a.scratch[((t0 + qi / HG) * a.H + static_cast<int64_t>(g) * HG + qi % HG) * a.maxkeys + jj] = l;
            mxv[qi] = fmaxf(mxv[qi], l);
        }
    }
    float m[NQ] = {};
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) m[qi] = mxk::block_max(mxv[qi], sh);
    float sum[NQ] = {}, acc[NQ] = {};
    for (int64_t j0 = 0; j0 < n; j0 += 128) {
        const int cnt = n - j0 < 128 ? static_cast<int>(n - j0) : 128;
        if (d < cnt) {
            const int64_t jj = j0 + d;
            int64_t slot = s0 + jj;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* v = reinterpret_cast<const uint4*>(jj < nctx ? vcache + slot * kstride + g * 128 : blk_v + (jj - nctx) * kstride);
            uint4 r[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) r[i] = v[i];
            uint4* dst = reinterpret_cast<uint4*>(sv + d * 128);
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = r[i];
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi)
                sl[qi][d] = expf(a.scratch[((t0 + qi / HG) * a.H + static_cast<int64_t>(g) * HG + qi % HG) * a.maxkeys + jj] - m[qi]);
        }
        __syncthreads();
        for (int i = 0; i < cnt; ++i) {
            const float vv = bf16_to_f32(sv[i * 128 + d]);
#pragma unroll
            for (int qi = 0; qi < NQ; ++qi) {
                const float w = sl[qi][i];
                sum[qi] += w;
                acc[qi] = fmaf(w, vv, acc[qi]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi) a.out[((t0 + qi / HG) * a.H + static_cast<int64_t>(g) * HG + qi % HG) * 128 + d] = f32_to_bf16(acc[qi] / sum[qi]);
}

// Input rows of the context part of rnn_proj for S streams: out[s * 7 + i] = [xn[s * 8 + 1 + i], f_rnn of the
// stream], BF16 [S * 7, 2 D]. f_rnn: [.., D] of slot 0; frnn_row[s] = slot of stream s. One thread per value.
__global__ void k_draft_cat_b(const uint16_t* xn, const uint16_t* f_rnn, const int32_t* frnn_row, uint16_t* out, int S, int D) {
    const int steps = kDraftBlock - 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(S) * steps * 2 * D) return;
    const int64_t r = idx / (2 * D);
    const int c = static_cast<int>(idx % (2 * D));
    const int64_t s = r / steps, i = r % steps;
    out[idx] = c < D ? xn[(s * kDraftBlock + 1 + i) * D + c] : f_rnn[static_cast<int64_t>(frnn_row[s]) * D + (c - D)];
}

// Step input for S streams: out[s] = [state[s], markov_w1[prev[s]]], BF16 [S, 2 R]. One thread per value.
__global__ void k_draft_cat_prev_b(const uint16_t* state, const uint16_t* w1, const int32_t* prev, uint16_t* out, int S, int R) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * 2 * R) return;
    const int s = idx / (2 * R), c = idx % (2 * R);
    out[idx] = c < R ? state[s * R + c] : w1[static_cast<int64_t>(prev[s]) * R + (c - R)];
}

// Gate of step i for S streams (k_markov_gate): context [S * 7, 3 R] row s * 7 + i; step [S, 3 R].
__global__ void k_draft_gate_b(const float* context, const float* step, uint16_t* state, uint16_t* latent, int S, int R, int i) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * R) return;
    const int s = idx / R, c = idx % R;
    const float* cx = context + static_cast<int64_t>(s * (kDraftBlock - 1) + i) * 3 * R;
    const float* st = step + static_cast<int64_t>(s) * 3 * R;
    const mx::spec::MarkovElem e = mx::spec::markov_gate_elem(cx[c] + st[c], cx[R + c] + st[R + c], cx[2 * R + c] + st[2 * R + c], state[idx]);
    state[idx] = e.state;
    latent[idx] = e.latent;
}

// Draft logits of step i and their argmax for S streams. base: BF16 [S * 7, base_stride], row s * 7 + i;
// bias_sum: FP32 [S, V]; fold_bias: BF16 [V]. tok[s] = index of the largest logit, the lowest index at a tie
// (the values are BF16 values, so ties are possible). One CTA per stream, 1024 threads.
__global__ void k_draft_pick_b(const uint16_t* base, int64_t base_stride, const float* bias_sum, const uint16_t* fold_bias, int32_t* tok, int V, float cap, int i) {
    __shared__ float bv[1024];
    __shared__ int32_t bi[1024];
    const int s = blockIdx.x, tid = threadIdx.x;
    const uint16_t* b = base + static_cast<int64_t>(s * (kDraftBlock - 1) + i) * base_stride;
    const float* bs = bias_sum + static_cast<int64_t>(s) * V;
    float best = -INFINITY;
    int32_t besti = 0x7fffffff;
    for (int v = tid; v < V; v += blockDim.x) {
        const float l = bf16_to_f32(mx::spec::draft_logit(b[v], bs[v], fold_bias[v], cap));
        if (l > best || besti == 0x7fffffff) {
            best = l;
            besti = v;
        }
    }
    bv[tid] = best;
    bi[tid] = besti;
    __syncthreads();
    for (int w = blockDim.x >> 1; w > 0; w >>= 1) {
        if (tid < w) {
            const float v = bv[tid + w];
            const int32_t j = bi[tid + w];
            if (j != 0x7fffffff && (bi[tid] == 0x7fffffff || v > bv[tid] || (v == bv[tid] && j < bi[tid]))) {
                bv[tid] = v;
                bi[tid] = j;
            }
        }
        __syncthreads();
    }
    if (tid == 0) tok[s] = bi[0];
}

// Context commit. One committed row: its row in the feature buffer and where its K/V go.
struct DraftCommitRow {
    int64_t local_off;    // bytes from the local ring of slot 0 to the ring slot of the row (same for both local layers)
    int64_t global_off;   // bytes from the global cache of slot 0 to the slot of the row
    int32_t src;          // row of the feature buffer [.., taps, D]
    int32_t write_local;  // 0: a later row of the same commit takes the same ring slot
};
// Fuse and norm (k_fuse_norm) of the rows rows[b].src of feat to row b of out. One block per row, 256 threads.
__global__ void k_draft_fuse_rows(const uint16_t* feat, const DraftCommitRow* rows, const float* alpha, const uint16_t* w, uint16_t* out, int taps, int D, float eps) {
    __shared__ float sh[256];
    const int64_t t = blockIdx.x;
    const uint16_t* x = feat + static_cast<int64_t>(rows[t].src) * taps * D;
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
// f_rnn of each stream of a commit: fuse and norm of feature row src[b] to f_rnn row dst[b]. One block per stream.
__global__ void k_draft_frnn(const uint16_t* feat, const int32_t* src, const int32_t* dst, const float* alpha, const uint16_t* w, uint16_t* f_rnn, int taps, int D, float eps) {
    __shared__ float sh[256];
    const uint16_t* x = feat + static_cast<int64_t>(src[blockIdx.x]) * taps * D;
    uint16_t* out = f_rnn + static_cast<int64_t>(dst[blockIdx.x]) * D;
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
        out[d] = f32_to_bf16(m * bf16_to_f32(w[d]));
    }
}
// Context K/V of the committed rows to the caches. ck, cv: [n, kv]; kcache, vcache: cache of slot 0 of this
// layer. One thread per value.
__global__ void k_draft_ctx_write(const uint16_t* ck, const uint16_t* cv, uint16_t* kcache, uint16_t* vcache, const DraftCommitRow* rows, int n, int kv, int local) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(n) * kv) return;
    const int64_t t = idx / kv, e = idx % kv;
    const DraftCommitRow r = rows[t];
    if (local && !r.write_local) return;
    const int64_t off = local ? r.local_off : r.global_off;
    reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(kcache) + off)[e] = ck[idx];
    reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(vcache) + off)[e] = cv[idx];
}

}  // namespace mxd
