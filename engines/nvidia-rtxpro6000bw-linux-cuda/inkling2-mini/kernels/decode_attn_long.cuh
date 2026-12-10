// Attention of a decode round at long context (node D3): two launches in place of mxd::k_dec_attn_blk for a
// global layer. Include this file in a CUDA translation unit after kernels/decode_round.cuh.
// Notes and numbers: docs/idea-log-D3.md.
//
// Why (measured, docs/idea-log-D3.md): in k_dec_attn_blk a thread loads the 256 B of one key (16 loads of
// 16 B); the 32 threads of a warp then read 32 rows that are 2,048 B apart. This map gets 1,270 GB/s of the
// 1,536 GB/s of the device, and less with more threads. When 16 threads read the 16 pieces of one key (a warp
// reads 2 adjacent rows), the same bytes arrive at 1,524 GB/s. Also the value sum of k_dec_attn_blk is a
// serial program of 11 instructions per key and thread (3.8 ms per launch at 83K keys with any row count).
// Here, in both launches, loader threads (one 16-byte piece of a key each) stage the NEXT block of 128 keys in
// shared memory while worker threads compute on the present block:
//   k_long_logits  one CTA per (row, key group, stripe): stripe s of ns has the key blocks s, s + ns, ...
//                  Worker (head, key): the dot product of the key with the query of the head.
//   k_long_values  one CTA per (row, key group, part of the 128 dimensions). Worker (head, dimension): the
//                  weighted value sum, 4 instructions per key. The weight sum is made one time per head.
// The logits go to the scratch of the engine. aos = 1: the logits of key j of row t are 24 adjacent values
// (index t * H * maxkeys + j * H + head), so the CTAs of one row write and read the same pages; aos = 0: the
// layout of k_dec_attn_blk (one array per head).
// Each output value has the statements of k_dec_attn_blk (and so of k_dec_attn) in the same order:
//   logit   dot product in ascending dimension with fmaf from 0, times the scaling, plus the relative logit;
//   maximum the largest logit of all keys (the maximum of the stripe maxima is the same value; a zero maximum
//           can have another sign, which changes no later value, see k_dec_attn_grp);
//   weight  expf(logit - maximum);
//   sums    weight sum and weighted value sum from 0 in ascending key position;
//   output  the same last statements.
// So the output is equal bit for bit. Conditions: those of k_dec_attn_blk (H = HG * KH, n - 1 <= cap, key and
// value rows 16-byte aligned), blockDim as given below.
// ABL (ablation, only for the benchmark tests/cpp/test_round_attn_long_card.cpp): 0 = the kernel.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/decode_round.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxl {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

inline constexpr int kLongKb = 128;   // keys of a staged block
inline constexpr int kLongNl = 512;   // loader threads of a CTA
// Threads of k_long_logits<HG> and of k_long_values<HG, DS>.
MX_HD constexpr int long_logits_threads(int hg) { return hg * kLongKb + kLongNl; }
MX_HD constexpr int long_values_threads(int hg, int ds) { return hg * (128 / ds) + kLongNl; }

// Place of the logit of (head hh of the group, key jj) in the scratch: base + hh * sh + jj * sj.
struct LongL {
    int64_t base, sh, sj;
};
MX_HD constexpr LongL long_l(int aos, int64_t t, int64_t g, int hg, int64_t H, int64_t maxkeys) {
    return aos ? LongL{t * H * maxkeys + g * hg, 1, H} : LongL{(t * H + g * hg) * maxkeys, maxkeys, 1};
}

// Logits of the keys of one stripe for the HG heads of a key group, and the maximum of the stripe.
// Grid (KH * ns, R): blockIdx.x = stripe * KH + key group. blockDim.x = long_logits_threads(HG):
// threads 0 .. HG * 128 - 1 are workers (head, key of the block); the last 512 threads are loaders (key of a
// round of 32 keys, piece of 16 B). Stripe s has the key blocks b with b mod ns = s. segmax: [R * H, ns]; a
// stripe with no key writes -inf.
// A staged key row has a stride of 130 values (260 B): the 32 workers of a warp then read 32 different banks.
// ABL 1: staging only (a worker reads one value per block). ABL 2: dot products only (no load after block 0).
template <int HG, int ABL = 0>
__global__ void k_long_logits(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, float* segmax, int ns, int aos) {
    constexpr int KB = kLongKb, NW = HG * KB, KR = kLongNl / 16, ROUNDS = KB / KR, RS = 130;
    __shared__ __align__(16) uint16_t sk[2][KB * RS];
    __shared__ float qs[HG][128];
    __shared__ float smax[HG * KB];
    const int t = blockIdx.y, g = blockIdx.x % a.KH, sg = blockIdx.x / a.KH, tid = threadIdx.x;
    const int64_t pos = row_pos[t];
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
    if (tid < 128) {
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) qs[hh][tid] = bf16_to_f32(a.q[(row0 + hh) * 128 + tid]);
    }
    const uint16_t* kcache = mxd::at_off(a.kcache, row_off[t]);
    const int64_t s0 = mx::cache_slot(lo, a.cap);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* own_k = a.kc + (static_cast<int64_t>(t) * a.KH + g) * 128;
    const LongL lx = long_l(aos, t, g, HG, a.H, a.maxkeys);
    float* L = a.scratch + lx.base;
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int lk = li >> 4, lp = li & 15;            // loader: key of a round, piece
    const int hh = loader ? 0 : tid / KB;            // worker: head
    const int wi = loader ? 0 : tid % KB;            // worker: key of the block
    const uint16_t* rel = a.rel + (row0 + hh) * a.extent;
    // Loader: piece lp of the keys b0 + lk + r * KR to buffer `buf`.
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[ROUNDS];
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            const int64_t jj = b0 + r * KR + lk;
            if (jj < n) {
                int64_t slot = s0 + jj;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>(jj == n - 1 ? own_k : kcache + slot * kstride + g * 128)[lp];
            }
        }
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            if (b0 + r * KR + lk < n) {
                uint32_t* dst = reinterpret_cast<uint32_t*>(&sk[buf][(r * KR + lk) * RS + lp * 8]);
                dst[0] = x[r].x;
                dst[1] = x[r].y;
                dst[2] = x[r].z;
                dst[3] = x[r].w;
            }
        }
    };
    const int64_t first = static_cast<int64_t>(sg) * KB;
    const int64_t step = static_cast<int64_t>(ns) * KB;
    if (loader) {
        stage(first, 0);
        if (ABL == 2) stage(first, 1);
    }
    __syncthreads();
    float mxv = -INFINITY;
    int buf = 0;
    for (int64_t b0 = first; b0 < n; b0 += step, buf ^= 1) {
        if (loader) {
            if (ABL != 2) stage(b0 + step, buf ^ 1);
        } else {
            const int64_t jj = b0 + wi;
            if (jj < n) {
                const uint16_t* k = &sk[buf][wi * RS];
                float dot = 0.0f;
                if (ABL == 1) {
                    dot = static_cast<float>(k[jj & 127]);
                } else {
#pragma unroll
                    for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[hh][dd], bf16_to_f32(k[dd]), dot);
                }
                float l = dot * a.scaling;
                const int64_t dist = n - 1 - jj;
                if (dist < a.extent) l = l + bf16_to_f32(rel[dist]);
                L[hh * lx.sh + jj * lx.sj] = l;
                mxv = fmaxf(mxv, l);
            }
        }
        __syncthreads();
    }
    if (!loader) smax[tid] = mxv;
    __syncthreads();
    if (tid < HG) {
        float m = -INFINITY;
        for (int i = 0; i < KB; ++i) m = fmaxf(m, smax[tid * KB + i]);
        segmax[(row0 + tid) * ns + sg] = m;
    }
}

// Weighted value sums and the output of one part of the dimensions of a key group, after k_long_logits with
// the same ns and aos. Grid (KH * DS, R): blockIdx.x = key group * DS + part; a part has W = 128 / DS
// dimensions (DS = 1, 2, 4). blockDim.x = long_values_threads(HG, DS): threads 0 .. HG * W - 1 are workers
// (head, dimension); the last 512 threads are loaders (key of a round of 512 / NP keys, piece of 16 B; a row
// part has NP = 16 / DS pieces). The loader of piece hh < HG of a key also makes the weight of head hh of the
// key; loader hh < HG holds the weight sum of head hh.
// ABL 2: sums only (no load after block 0).
template <int HG, int DS, int ABL = 0>
__global__ void k_long_values(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const float* segmax, int ns, int aos) {
    static_assert(DS == 1 || DS == 2 || DS == 4, "k_long_values: DS");
    constexpr int KB = kLongKb, W = 128 / DS, NW = HG * W, NP = 16 / DS, KR = kLongNl / NP, ROUNDS = KB / KR;
    static_assert(NP >= HG, "k_long_values: one loader per head and key");
    __shared__ __align__(16) uint16_t sv[2][KB * W];
    __shared__ float sl[2][HG][KB];
    __shared__ float sm[HG];
    __shared__ float ss[HG];
    const int t = blockIdx.y, g = blockIdx.x / DS, part = blockIdx.x % DS, tid = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
    const int64_t pos = row_pos[t];
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    if (tid < HG) {
        float m = -INFINITY;
        for (int sg = 0; sg < ns; ++sg) m = fmaxf(m, segmax[(row0 + tid) * ns + sg]);
        sm[tid] = m;
    }
    __syncthreads();
    const uint16_t* vcache = mxd::at_off(a.vcache, row_off[t]);
    const int64_t s0 = mx::cache_slot(lo, a.cap);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* own_v = a.vc + (static_cast<int64_t>(t) * a.KH + g) * 128;
    const LongL lx = long_l(aos, t, g, HG, a.H, a.maxkeys);
    const float* L = a.scratch + lx.base;
    const bool loader = tid >= NW;
    const int li = tid - NW;
    const int lk = li / NP, lp = li % NP;            // loader: key of a round, piece
    const int hh_a = loader ? 0 : tid / W;           // worker: head
    const int dl = loader ? 0 : tid % W;             // worker: dimension in the part
    const float m = sm[loader ? (lp < HG ? lp : 0) : hh_a];
    // Loader: piece lp of the value row parts of the keys b0 + lk + r * KR to buffer `buf`, and the weights.
    auto stage = [&](int64_t b0, int buf) {
        uint4 x[ROUNDS];
        float l[ROUNDS];
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            const int64_t jj = b0 + r * KR + lk;
            l[r] = 0.0f;
            if (jj < n) {
                int64_t slot = s0 + jj;
                if (slot >= a.cap) slot -= a.cap;
                x[r] = reinterpret_cast<const uint4*>((jj == n - 1 ? own_v : vcache + slot * kstride + g * 128) + part * W)[lp];
                if (lp < HG) l[r] = L[lp * lx.sh + jj * lx.sj];
            }
        }
#pragma unroll
        for (int r = 0; r < ROUNDS; ++r) {
            if (b0 + r * KR + lk < n) {
                reinterpret_cast<uint4*>(&sv[buf][(r * KR + lk) * W])[lp] = x[r];
                if (lp < HG) sl[buf][lp][r * KR + lk] = expf(l[r] - m);
            }
        }
    };
    if (loader) {
        stage(0, 0);
        if (ABL == 2) stage(0, 1);
    }
    __syncthreads();
    float acc = 0.0f, s = 0.0f;
    int buf = 0;
    for (int64_t b0 = 0; b0 < n; b0 += KB, buf ^= 1) {
        const int cnt = n - b0 < KB ? static_cast<int>(n - b0) : KB;
        if (loader) {
            if (ABL != 2) stage(b0 + KB, buf ^ 1);
            if (li < HG) {
                const float* wl = sl[buf][li];
                if (cnt == KB) {
#pragma unroll
                    for (int i = 0; i < KB; ++i) s += wl[i];
                } else {
                    for (int i = 0; i < cnt; ++i) s += wl[i];
                }
            }
        } else {
            const float* wl = sl[buf][hh_a];
            const uint16_t* vv = sv[buf] + dl;
            if (cnt == KB) {
#pragma unroll
                for (int i = 0; i < KB; ++i) acc = fmaf(wl[i], bf16_to_f32(vv[i * W]), acc);
            } else {
                for (int i = 0; i < cnt; ++i) acc = fmaf(wl[i], bf16_to_f32(vv[i * W]), acc);
            }
        }
        __syncthreads();
    }
    if (loader && li < HG) ss[li] = s;
    __syncthreads();
    if (!loader) {
        const int64_t row = row0 + hh_a;
        const int d = part * W + dl;
        const float sum = ss[hh_a];
        const float o = acc / sum;
        const float lse = m + logf(sum);
        float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
        res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
        a.out[row * 128 + d] = f32_to_bf16(res);
    }
}

}  // namespace mxl
