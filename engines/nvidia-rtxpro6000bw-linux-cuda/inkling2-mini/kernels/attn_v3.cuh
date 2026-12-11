// Attention, definition 3 of the numerics (EngineOptions::attn_def = 3; docs/ARCHITECTURE.md section 4.2): the
// one-pass attention of the rival engine on this card (vLLM, ops/attention_sm90.py:82-257), written as a
// definition that the tensor cores compute exactly and that does not depend on the chunk, the row of the chunk
// or the batch. This file holds the reference kernels (the style of kernels/ref_kernels.cuh: clear and correct,
// speed is not a goal). Notes: docs/idea-log-A3.md.
//
// For the query at position pos (keys lo .. pos, lo as in k_attn):
//   dot_j = sum over the 128 dimensions of q * k_j: the FP32 accumulator starts at 0 and passes through one
//           m16n8k16 instruction (BF16 operands) per group of 16 dimensions, in ascending dimension
//   s_j   = dot_j * scaling + rel[pos - j]      FP32 multiply, then FP32 add; no add at distances >= extent;
//           NO rounding of the logit
//   A block is the 16 ABSOLUTE key positions 16 c .. 16 c + 15. State of the query: m = -infinity, l = +0,
//   acc_d = +0 (128 values). For each block from the block of lo to the block of pos, in ascending block:
//     mb    = the maximum of s_j of the keys of the block that are in the key range
//     if mb > m:  alpha = expf(m - mb);  l = l * alpha;  acc_d = acc_d * alpha (each d);  m = mb
//     e_j   = expf(s_j - m) for a key in the key range, +0 for another place of the block
//     l     = l + attn3_sum16(e)                (a fixed tree order over the 16 places)
//     p_j   = bf16(e_j)                         (the ONLY rounding before the value product; not normalised)
//     acc_d = one m16n8k16 instruction: sum over the 16 places of p_j * v_j[d], with acc_d as the accumulator
//             input (hypothesis H2 of the architecture file: a place with p = +0 can have any finite value)
//   o_d   = acc_d / l;   lse = m + logf(l)
//   out_d = bf16(o_d * sigmoid(gate_d) * sigmoid(lse - sink))      (two FP32 multiplies in this order, ONE rounding)
// The sink is a factor on the normalised output, as in k_attn (version 1) and in the rival; it is not a logit of
// the sum (version 2 has it as a logit).
//
// One CTA of 128 threads per (row, head), as k_attn_v2. The kernels need no key scratch, so they run for a chunk
// of any row count and for the rows of a round. Warp 0 makes the 16 dots of a block; thread 0 makes the block
// step (the scalar statements above); the 4 warps make the value instruction for 4 tiles of 8 dimensions each.
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxk {

// The logit of one key (FP32, not rounded).
__device__ inline float attn3_logit(float dot, float scaling, bool has_rel, uint16_t rel) {
    float s = dot * scaling;
    if (has_rel) s = s + bf16_to_f32(rel);
    return s;
}
// The sum of the 16 places of a block. Place i is key position 16 c + i. Order: the 4 places {2 u, 2 u + 1,
// 8 + 2 u, 8 + 2 u + 1} first (u = 0..3), then the 4 part sums as a tree.
__device__ inline float attn3_sum16(const float* e) {
    const float u0 = (e[0] + e[1]) + (e[8] + e[9]);
    const float u1 = (e[2] + e[3]) + (e[10] + e[11]);
    const float u2 = (e[4] + e[5]) + (e[12] + e[13]);
    const float u3 = (e[6] + e[7]) + (e[14] + e[15]);
    return (u0 + u1) + (u2 + u3);
}
// The step of one block. s: the 16 logits (a place that is not in the key range is not read); valid: bit i = place
// i is in the key range. m, l: the state of the query. Returns true when the maximum went up: the caller then
// multiplies each value accumulator of the query by alpha before the value instruction of the block.
// p: the 16 BF16 operands of the value instruction.
__device__ inline bool attn3_block(const float* s, uint32_t valid, float& m, float& l, float& alpha, uint16_t* p) {
    float mb = -INFINITY;
    for (int i = 0; i < 16; ++i)
        if ((valid >> i) & 1u) mb = fmaxf(mb, s[i]);
    const bool up = mb > m;
    alpha = 1.0f;
    if (up) {
        alpha = expf(m - mb);
        l = l * alpha;
        m = mb;
    }
    float e[16];
    for (int i = 0; i < 16; ++i) e[i] = ((valid >> i) & 1u) ? expf(s[i] - m) : 0.0f;
    l = l + attn3_sum16(e);
    for (int i = 0; i < 16; ++i) p[i] = f32_to_bf16(e[i]);
    return up;
}
// The output value of one dimension.
__device__ inline uint16_t attn3_out(float acc, float l, float m, uint16_t gate, uint16_t sink) {
    const float o = acc / l;
    const float lse = m + logf(l);
    float res = o * sigmoidf(bf16_to_f32(gate));
    res = res * sigmoidf(lse - bf16_to_f32(sink));
    return f32_to_bf16(res);
}

// The state of the rows of a chunk after the keys 0 .. first - 1 (a far kernel of kernels/fast_attn_v3.cuh made
// these blocks). first = 0: no start state (ms and oacc are not read). first is a multiple of 16, and each row of
// the chunk has each key below `first` in its key range.
struct Attn3Start {
    const float* ms;     // [rows * H][2]: m, l
    const float* oacc;   // [rows * H][128]: the value accumulators
    int64_t first;
};

__device__ inline const uint16_t* attn3_at(const uint16_t* base, int64_t bytes) {
    return reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(base) + bytes);
}

// The CTA of query (row t, head h) at position pos. A key at position j >= own0 is row t - (pos - j) of the
// buffer a.kc / a.vc (the chunk, or the run of a verify round); an earlier key is slot j mod cap of kcache / vcache.
// shf: 4 shared floats; shp: 16 shared BF16 values at a 16-byte address.
__device__ inline void attn3_cta(const AttnArgs& a, int t, int h, int64_t pos, int64_t own0, const uint16_t* kcache, const uint16_t* vcache,
                                 const Attn3Start& st, float* shs, float* shf, uint16_t* shp) {
    const int tid = threadIdx.x, warp = tid >> 5, lg = (tid & 31) >> 2, lt = tid & 3;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t kfirst = st.first > lo ? st.first : lo;   // first key of this launch
    const int64_t base = kfirst / 16 * 16;                  // first position of the block grid of this launch
    const int64_t nb = (pos - base) / 16 + 1;               // blocks
    const uint16_t* q = a.q + row * 128;
    const uint16_t* rel = a.rel + row * a.extent;
    float m = -INFINITY, l = 0.0f;
    float o[4][4];
    for (int nt = 0; nt < 4; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    if (st.first > 0) {
        if (tid == 0) {
            m = st.ms[2 * row];
            l = st.ms[2 * row + 1];
        }
        if (lg == 0)
            for (int nt = 0; nt < 4; ++nt)
                for (int i = 0; i < 2; ++i) o[nt][i] = st.oacc[row * 128 + 32 * warp + 8 * nt + 2 * lt + i];
    }
    for (int64_t b = 0; b < nb; ++b) {
        const int64_t j0 = base + 16 * b;
        // The 16 dots of the block: warp 0, two tiles of 8 keys. The query is row 0 of the A operand.
        if (warp == 0) {
            for (int tile = 0; tile < 2; ++tile) {
                const int64_t jk = j0 + 8 * tile + lg;   // key of the B column of this lane
                const uint16_t* k = nullptr;
                if (jk >= kfirst && jk <= pos)
                    k = jk >= own0 ? a.kc + ((t - (pos - jk)) * a.KH + g) * 128 : kcache + (mx::cache_slot(jk, a.cap) * a.KH + g) * 128;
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
                    const int64_t j = j0 + 8 * tile + 2 * lt + i;
                    float s = 0.0f;
                    if (j >= kfirst && j <= pos) {
                        const int64_t dist = pos - j;
                        s = attn3_logit(acc[i], a.scaling, dist < a.extent, dist < a.extent ? rel[dist] : static_cast<uint16_t>(0));
                    }
                    shs[8 * tile + 2 * lt + i] = s;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t valid = 0u;
            for (int i = 0; i < 16; ++i)
                if (j0 + i >= kfirst && j0 + i <= pos) valid |= 1u << i;
            float alpha;
            const bool up = attn3_block(shs, valid, m, l, alpha, shp);
            shf[0] = alpha;
            shf[1] = up ? 1.0f : 0.0f;
        }
        __syncthreads();
        if (shf[1] != 0.0f) {
            const float alpha = shf[0];
            for (int nt = 0; nt < 4; ++nt)
                for (int i = 0; i < 4; ++i) o[nt][i] = o[nt][i] * alpha;
        }
        {
            const uint32_t a0 = lg == 0 ? ld_pair(shp + 2 * lt) : 0u;
            const uint32_t a2 = lg == 0 ? ld_pair(shp + 2 * lt + 8) : 0u;
            const uint16_t* v[4];
            for (int i = 0; i < 4; ++i) {
                const int64_t j = j0 + 2 * lt + (i & 1) + (i >> 1) * 8;
                v[i] = nullptr;
                if (j >= kfirst && j <= pos)
                    v[i] = j >= own0 ? a.vc + ((t - (pos - j)) * a.KH + g) * 128 : vcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
            }
            for (int nt = 0; nt < 4; ++nt) {
                const int d = 32 * warp + 8 * nt + lg;
                const uint32_t b0 = (v[0] ? static_cast<uint32_t>(v[0][d]) : 0u) | ((v[1] ? static_cast<uint32_t>(v[1][d]) : 0u) << 16);
                const uint32_t b1 = (v[2] ? static_cast<uint32_t>(v[2][d]) : 0u) | ((v[3] ? static_cast<uint32_t>(v[3][d]) : 0u) << 16);
                mma_bf16(o[nt], a0, 0u, a2, 0u, b0, b1);
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        shf[2] = m;
        shf[3] = l;
    }
    __syncthreads();
    if (lg != 0) return;
    m = shf[2];
    l = shf[3];
    const uint16_t sink = a.sink[row];
    for (int nt = 0; nt < 4; ++nt) {
        for (int i = 0; i < 2; ++i) {
            const int d = 32 * warp + 8 * nt + 2 * lt + i;
            a.out[row * 128 + d] = attn3_out(o[nt][i], l, m, a.gate[row * 128 + d], sink);
        }
    }
}

// Attention of one chunk, definition 3. Same arguments and key range as k_attn (a.scratch and a.maxkeys are not
// used). Grid (H, T), 128 threads.
__global__ void k_attn_v3(AttnArgs a, Attn3Start st) {
    __shared__ float shs[16];
    __shared__ float shf[4];
    __shared__ __align__(16) uint16_t shp[16];
    const int t = blockIdx.y;
    attn3_cta(a, t, blockIdx.x, a.pos0 + t, a.pos0, a.kcache, a.vcache, st, shs, shf, shp);
}

// Attention of the rows of a round, definition 3 (a decode round, or a verify round). Row t is at position
// row_pos[t] and reads the cache of its stream (byte offset row_off[t]). row_j: nullptr (a decode round: the key
// of the row itself is row t of the round buffer) or the index of each row in its run (a verify round: the key
// of position p >= pos - row_j[t] is round row t - (pos - p)). These are the rules of mxd::k_dec_attn and
// mxd::k_spec_attn. Grid (H, rows), 128 threads.
__global__ void k_attn_v3_round(AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* row_j) {
    __shared__ float shs[16];
    __shared__ float shf[4];
    __shared__ __align__(16) uint16_t shp[16];
    const int t = blockIdx.y;
    const int64_t pos = row_pos[t];
    const Attn3Start none{nullptr, nullptr, 0};
    attn3_cta(a, t, blockIdx.x, pos, pos - (row_j ? row_j[t] : 0), attn3_at(a.kcache, row_off[t]), attn3_at(a.vcache, row_off[t]), none, shs, shf, shp);
}

}  // namespace mxk
