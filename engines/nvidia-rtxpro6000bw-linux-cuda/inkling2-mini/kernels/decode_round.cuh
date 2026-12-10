// Kernels of one decode round (node N1): R rows, each row from a different stream at its own position.
// Include this file in a CUDA translation unit after kernels/ref_kernels.cuh.
//
// Each kernel here is the reference kernel of kernels/ref_kernels.cuh for a chunk of one row, applied to R
// rows that have their own state: the statements of one output value and their order are the same, so the
// output of row r is equal, bit for bit, to the output of the single-stream reference path for that stream.
// The state of a row is found with a byte offset per row:
//   address of row r = address of the base stream + row_off[r]
// The engine keeps the state of all streams at a fixed stride (src/engine/stream_store.hpp), so one offset
// table serves all buffers of one kind (slab: rings and convolution state; global: the global KV region).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "cache/kv_ring.hpp"
#include "core/hd.hpp"
#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxd {

using mx::bf16_to_f32;
using mx::f32_to_bf16;

__device__ inline const uint16_t* at_off(const uint16_t* base, int64_t bytes) {
    return reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(base) + bytes);
}
__device__ inline uint16_t* at_off(uint16_t* base, int64_t bytes) { return reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(base) + bytes); }

// ---------------------------------------------------------------------------------------------------------------
// Short convolution of R rows with the state update of each row (replaces k_sconv + k_state_update of a chunk
// of one row). a.T = R; a.state is the state [3, C] of the base stream; row t uses the state at row_off[t].
// One thread per (row, channel): it reads the 3 state values and x, writes the output, then the new state
// (state[0] = state[1], state[1] = state[2], state[2] = x). a.out can be a.residual; a.x is not a.out.
__global__ void k_dec_sconv(mxk::ConvArgs a, uint16_t* state, const int64_t* row_off) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(a.T) * a.C) return;
    const int t = static_cast<int>(idx / a.C), c = static_cast<int>(idx % a.C);
    uint16_t* st = at_off(state, row_off[t]);
    const uint16_t s0 = st[c], s1 = st[a.C + c], s2 = st[2 * static_cast<int64_t>(a.C) + c];
    const uint16_t xr = a.x[idx];
    // xs[i]: the input at position (current - 3 + i).
    const float xs[4] = {bf16_to_f32(s0), bf16_to_f32(s1), bf16_to_f32(s2), bf16_to_f32(xr)};
    const float xt = xs[3];
    float acc = 0.0f, y;
    if (a.dyn) {
        const uint16_t* dy = a.dyn + (static_cast<int64_t>(t) * (a.C / a.head_width) + c / a.head_width) * 4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float w = bf16_to_f32(a.taps[static_cast<int64_t>(l) * a.C + c]) + bf16_to_f32(dy[l]);
            acc = fmaf(w, xs[3 - l], acc);
        }
        y = (acc + xt) * 0.33333334f;   // 9^-0.5
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(a.taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
        y = (acc + xt) * 0.4472136f;    // 5^-0.5
    }
    if (a.addend) {
        float base = bf16_to_f32(a.addend[idx]);
        if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
        y = base + y;
    }
    a.out[idx] = f32_to_bf16(y);
    st[c] = s1;
    st[a.C + c] = s2;
    st[2 * static_cast<int64_t>(a.C) + c] = xr;
}

// ---------------------------------------------------------------------------------------------------------------
// Attention of R rows (replaces k_attn of a chunk of one row). Row t is the query of its stream at position
// row_pos[t]. It reads its own key and value from the round buffer (a.kc, a.vc, row t) and the earlier keys
// from the cache of its stream: a.kcache + row_off[t] (bytes), slot = position mod a.cap.
// a.pos0 is not used. Grid (H, R), 128 threads. The statements are those of mxk::k_attn.
__global__ void k_dec_attn(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off) {
    __shared__ float qs[128];
    __shared__ float sh[128];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    qs[d] = bf16_to_f32(a.q[row * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const uint16_t* kcache = at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t]);
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    float* L = a.scratch + row * a.maxkeys;
    const uint16_t* rel = a.rel + row * a.extent;
    float mx = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        const int64_t j = lo + jj;
        const uint16_t* k = j == pos ? a.kc + (static_cast<int64_t>(t) * a.KH + g) * 128 : kcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        float dot = 0.0f;
        for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[dd], bf16_to_f32(k[dd]), dot);
        float l = dot * a.scaling;
        const int64_t dist = pos - j;
        if (dist < a.extent) l = l + bf16_to_f32(rel[dist]);
        L[jj] = l;
        mx = fmaxf(mx, l);
    }
    const float m = mxk::block_max(mx, sh);
    for (int64_t jj = d; jj < n; jj += 128) L[jj] = expf(L[jj] - m);
    __syncthreads();
    float s = 0.0f, acc = 0.0f;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t j = lo + jj;
        const uint16_t* v = j == pos ? a.vc + (static_cast<int64_t>(t) * a.KH + g) * 128 : vcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        const float w = L[jj];
        s += w;
        acc = fmaf(w, bf16_to_f32(v[d]), acc);
    }
    const float o = acc / s;
    const float lse = m + logf(s);
    float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
    res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
    a.out[row * 128 + d] = f32_to_bf16(res);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention of R rows, one CTA per (row, key group): the fast form of k_dec_attn (idea G1, docs/DECODE_PATH.md).
// The heads of one key group (H / KH = 3) read the same keys and values. k_dec_attn has one CTA per head, so
// each key and value is read H / KH times from memory. Here the 128 threads of a CTA hold the sums of all
// heads of the group and read each key row and each value one time.
// Each output value has the statements of k_dec_attn in the same order: the dot product in ascending
// dimension, the sum of the weights and the weighted value sum in ascending key position. So the output is
// equal bit for bit. (The maximum logit is the same value; a zero maximum can have another sign, which does
// not change a later value: exp(l - (+-0)) and (+-0) + log(s) with s >= 1 are the same.)
// The cache slots are walked as runs (no division per key): slot = (lo mod cap) + index, minus cap after the
// end of the ring. This needs n - 1 <= cap (window <= cap + 1 for a local layer, position < cap for a global one).
// Grid (KH, R), 128 threads. H / KH = HG (the engine uses kDecGroup = 3).
// HG (heads per key group) is a template argument: the sums of the heads are then registers. With a run-time
// HG they are arrays in the local memory of the thread, and each step of a sum waits for a memory round trip
// (measured: 0.66 to 0.93 us per key in both kernels below, idea G3 in docs/DECODE_PATH.md).
inline constexpr int kDecGroup = 3;
template <int HG>
__global__ void k_dec_attn_grp(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off) {
    __shared__ float qs[HG][128];
    __shared__ float sh[128];
    const int t = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;   // first head of the group
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[hh][d] = bf16_to_f32(a.q[(row0 + hh) * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const uint16_t* kcache = at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t]);
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    const int64_t s0 = mx::cache_slot(lo, a.cap);   // slot of the first key
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    float* L = a.scratch + row0 * a.maxkeys;          // head hh: L + hh * maxkeys
    const uint16_t* rel = a.rel + row0 * a.extent;    // head hh: rel + hh * extent
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        int64_t slot = s0 + jj;
        if (slot >= a.cap) slot -= a.cap;
        const uint16_t* k = jj == n - 1 ? a.kc + (static_cast<int64_t>(t) * a.KH + g) * 128 : kcache + slot * kstride + g * 128;
        float dot[HG] = {};
        for (int dd = 0; dd < 128; ++dd) {
            const float kv = bf16_to_f32(k[dd]);
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[hh][dd], kv, dot[hh]);
        }
        const int64_t dist = n - 1 - jj;   // pos - j
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            float l = dot[hh] * a.scaling;
            if (dist < a.extent) l = l + bf16_to_f32(rel[static_cast<int64_t>(hh) * a.extent + dist]);
            L[static_cast<int64_t>(hh) * a.maxkeys + jj] = l;
            mxv[hh] = fmaxf(mxv[hh], l);
        }
    }
    float m[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = mxk::block_max(mxv[hh], sh);
    for (int64_t jj = d; jj < n; jj += 128)
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) L[static_cast<int64_t>(hh) * a.maxkeys + jj] = expf(L[static_cast<int64_t>(hh) * a.maxkeys + jj] - m[hh]);
    __syncthreads();
    float s[HG] = {}, acc[HG] = {};
    // The keys of the cache in ascending position: slots s0 .. end of the ring, then from slot 0. Then the own key.
    const int64_t cached = n - 1;
    const int64_t run1 = cached < a.cap - s0 ? cached : a.cap - s0;
    int64_t jj = 0;
    for (int run = 0; run < 2; ++run) {
        const int64_t cnt = run == 0 ? run1 : cached - run1;
        const uint16_t* v = vcache + (run == 0 ? s0 : 0) * kstride + g * 128 + d;
        for (int64_t i = 0; i < cnt; ++i, ++jj, v += kstride) {
            const float vv = bf16_to_f32(*v);
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                const float w = L[static_cast<int64_t>(hh) * a.maxkeys + jj];
                s[hh] += w;
                acc[hh] = fmaf(w, vv, acc[hh]);
            }
        }
    }
    {
        const float vv = bf16_to_f32(a.vc[(static_cast<int64_t>(t) * a.KH + g) * 128 + d]);
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            const float w = L[static_cast<int64_t>(hh) * a.maxkeys + jj];
            s[hh] += w;
            acc[hh] = fmaf(w, vv, acc[hh]);
        }
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        const float o = acc[hh] / s[hh];
        const float lse = m[hh] + logf(s[hh]);
        float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[(row0 + hh) * 128 + d]));
        res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row0 + hh]));
        a.out[(row0 + hh) * 128 + d] = f32_to_bf16(res);
    }
}
// ---------------------------------------------------------------------------------------------------------------
// Attention of R rows with staged key and value blocks (idea G2, docs/DECODE_PATH.md): the form of
// k_dec_attn_grp that is not bound by the latency of one memory load per key.
// Measured cause [M]: in k_dec_attn and k_dec_attn_grp each thread walks the values of all keys one after the
// other; each step needs one load from a new cache line and the device has no prefetch, so a step costs one
// memory latency (0.89 us per key at any context).
// Here a thread first issues all loads of a key row (16 loads of 16 bytes) and then computes:
//   logits  thread i of a block of 128 keys loads the key row of key i and makes the dot products of the
//           heads of the group (ascending dimension, as the reference), so 128 keys are in flight together;
//   values  thread i copies the value row and the weights of key i to shared memory; then thread d adds the
//           128 keys of the block in ascending key position from shared memory.
// Each output value has the statements of k_dec_attn in the same order (the weight exp(l - max) is computed
// when the block is staged; it is the value that the reference stores in the scratch).
// Conditions: those of k_dec_attn_grp; the key and value rows are 16-byte aligned. Grid (KH, R), 128 threads.
__device__ inline uint16_t u4_bf16(const uint4& v, int e) {
    const uint32_t w = (e >> 1) == 0 ? v.x : ((e >> 1) == 1 ? v.y : ((e >> 1) == 2 ? v.z : v.w));
    return static_cast<uint16_t>((w >> (16 * (e & 1))) & 0xffffu);
}
template <int HG>
__global__ void k_dec_attn_blk(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off) {
    __shared__ __align__(16) uint16_t sv[128 * 128];
    __shared__ float sl[HG][128];
    __shared__ float qs[HG][128];
    __shared__ float sh[128];
    const int t = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[hh][d] = bf16_to_f32(a.q[(row0 + hh) * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const uint16_t* kcache = at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t]);
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    const int64_t s0 = mx::cache_slot(lo, a.cap);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* own_k = a.kc + (static_cast<int64_t>(t) * a.KH + g) * 128;
    const uint16_t* own_v = a.vc + (static_cast<int64_t>(t) * a.KH + g) * 128;
    float* L = a.scratch + row0 * a.maxkeys;
    const uint16_t* rel = a.rel + row0 * a.extent;
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        int64_t slot = s0 + jj;
        if (slot >= a.cap) slot -= a.cap;
        const uint4* k = reinterpret_cast<const uint4*>(jj == n - 1 ? own_k : kcache + slot * kstride + g * 128);
        uint4 r[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = k[i];
        float dot[HG] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kv = bf16_to_f32(u4_bf16(r[i], e));
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[hh][i * 8 + e], kv, dot[hh]);
            }
        }
        const int64_t dist = n - 1 - jj;
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            float l = dot[hh] * a.scaling;
            if (dist < a.extent) l = l + bf16_to_f32(rel[static_cast<int64_t>(hh) * a.extent + dist]);
            L[static_cast<int64_t>(hh) * a.maxkeys + jj] = l;
            mxv[hh] = fmaxf(mxv[hh], l);
        }
    }
    float m[HG] = {};
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = mxk::block_max(mxv[hh], sh);
    float s[HG] = {}, acc[HG] = {};
    for (int64_t j0 = 0; j0 < n; j0 += 128) {
        const int cnt = n - j0 < 128 ? static_cast<int>(n - j0) : 128;
        if (d < cnt) {
            const int64_t jj = j0 + d;
            int64_t slot = s0 + jj;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* v = reinterpret_cast<const uint4*>(jj == n - 1 ? own_v : vcache + slot * kstride + g * 128);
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
                s[hh] += w;
                acc[hh] = fmaf(w, vv, acc[hh]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        const float o = acc[hh] / s[hh];
        const float lse = m[hh] + logf(s[hh]);
        float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[(row0 + hh) * 128 + d]));
        res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row0 + hh]));
        a.out[(row0 + hh) * 128 + d] = f32_to_bf16(res);
    }
}

// True when k_dec_attn_grp can run for these arguments and positions up to max_pos.
MX_HD constexpr bool dec_attn_grp_ok(int H, int KH, int window, int64_t cap, int64_t max_pos) {
    return KH >= 1 && H == kDecGroup * KH && (window > 0 ? window <= cap + 1 : max_pos <= cap);
}

// ---------------------------------------------------------------------------------------------------------------
// Cache write of a round: the key and the value of row t go to the cache of its stream at the slot of its
// position (replaces k_kv_write of a chunk of one row). write: nullptr (all rows) or one flag per row; a row
// with flag 0 is not written (a later stage commits a part of the rows after its accept rule).
// One thread per BF16 value of K and V of a row.
__global__ void k_dec_kv_write(const uint16_t* kc, const uint16_t* vc, uint16_t* kcache, uint16_t* vcache, const int64_t* row_pos,
                               const int64_t* row_off, const uint8_t* write, int T, int64_t cap, int row_elems) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * row_elems) return;
    const int64_t t = idx / row_elems;
    const int64_t e = idx % row_elems;
    if (write && !write[t]) return;
    const int64_t slot = mx::cache_slot(row_pos[t], cap);
    at_off(kcache, row_off[t])[slot * row_elems + e] = kc[t * row_elems + e];
    at_off(vcache, row_off[t])[slot * row_elems + e] = vc[t * row_elems + e];
}

// ---------------------------------------------------------------------------------------------------------------
// Several dense BF16 GEMMs with few rows in one launch (idea F1, docs/DECODE_PATH.md): the attention
// projections of one layer application (q, r, gate, sink, k, v and the two dynamic tap projections) are
// independent GEMMs with 1 to 16 rows. One launch each costs about 11 us on the device in sequence; here all
// column tiles of all jobs run in one grid.
// Each output value has the reference order of mxk::gemm_tile: the FP32 accumulator starts at 0 and passes
// through one m16n8k16 instruction per 16 values of k in ascending k; one rounding to the output type.
// A warp makes the tile of the M rows x 8 columns from n0. It loads the operands of kDecPf instruction groups
// first (the loads are then in flight together) and then runs the instructions.
// Conditions: M <= 16; K is a multiple of 16; no row index; no scale.
inline constexpr int kDecMaxJobs = 8;
inline constexpr int kDecPf = 8;
struct MGemmJob {
    const uint16_t* A;   // [M, a_stride] BF16
    const uint16_t* W;   // [N, K] BF16
    void* C;             // [M, c_stride] BF16 or FP32
    int64_t a_stride, c_stride;
    int N, K;
    int out_bf16;
    int tile0;           // first warp tile of the job in the grid (jobs in ascending tile0)
};
struct MGemmArgs {
    MGemmJob job[kDecMaxJobs];
    int jobs;
    int M;
};
// Warp tiles of a job with N columns.
MX_HD constexpr int mgemm_tiles(int N) { return (N + 7) / 8; }
__global__ void k_dec_mgemm(MGemmArgs q) {
    const int wt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int j = 0;
    while (j + 1 < q.jobs && wt >= q.job[j + 1].tile0) ++j;
    const MGemmJob& b = q.job[j];
    const int n0 = (wt - b.tile0) * 8;
    if (n0 >= b.N) return;   // the same for all lanes of the warp
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tid = lane & 3;
    const bool v0 = g < q.M, v1 = g + 8 < q.M;
    const uint16_t* a_r0 = v0 ? b.A + static_cast<int64_t>(g) * b.a_stride : nullptr;
    const uint16_t* a_r1 = v1 ? b.A + static_cast<int64_t>(g + 8) * b.a_stride : nullptr;
    const uint16_t* wrow = n0 + g < b.N ? b.W + static_cast<int64_t>(n0 + g) * b.K : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < b.K; k0 += 16 * kDecPf) {
        uint32_t a0[kDecPf], a1[kDecPf], a2[kDecPf], a3[kDecPf], b0[kDecPf], b1[kDecPf];
#pragma unroll
        for (int s = 0; s < kDecPf; ++s) {
            const int ka = k0 + s * 16 + tid * 2;
            const bool in = k0 + s * 16 < b.K;
            a0[s] = (in && a_r0) ? mxk::ld_pair(a_r0 + ka) : 0u;
            a1[s] = (in && a_r1) ? mxk::ld_pair(a_r1 + ka) : 0u;
            a2[s] = (in && a_r0) ? mxk::ld_pair(a_r0 + ka + 8) : 0u;
            a3[s] = (in && a_r1) ? mxk::ld_pair(a_r1 + ka + 8) : 0u;
            b0[s] = (in && wrow) ? mxk::ld_pair(wrow + ka) : 0u;
            b1[s] = (in && wrow) ? mxk::ld_pair(wrow + ka + 8) : 0u;
        }
#pragma unroll
        for (int s = 0; s < kDecPf; ++s)
            if (k0 + s * 16 < b.K) mxk::mma_bf16(acc, a0[s], a1[s], a2[s], a3[s], b0[s], b1[s]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = (i < 2) ? g : g + 8;
        const int n = n0 + tid * 2 + (i & 1);
        if (!((i < 2) ? v0 : v1) || n >= b.N) continue;
        const int64_t o = static_cast<int64_t>(r) * b.c_stride + n;
        if (b.out_bf16) static_cast<uint16_t*>(b.C)[o] = f32_to_bf16(acc[i]);
        else static_cast<float*>(b.C)[o] = acc[i];
    }
}

// k_dec_mgemm for more than 16 rows (idea F3, node D2: a verify round has up to 128 rows): grid
// (tile groups, row blocks of 16). The statements of each output value are those of k_dec_mgemm.
__global__ void k_dec_mgemm_rb(MGemmArgs q) {
    const int wt = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int j = 0;
    while (j + 1 < q.jobs && wt >= q.job[j + 1].tile0) ++j;
    const MGemmJob& b = q.job[j];
    const int n0 = (wt - b.tile0) * 8;
    if (n0 >= b.N) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, tid = lane & 3;
    const int r0 = blockIdx.y * 16;
    const bool v0 = r0 + g < q.M, v1 = r0 + g + 8 < q.M;
    const uint16_t* a_r0 = v0 ? b.A + static_cast<int64_t>(r0 + g) * b.a_stride : nullptr;
    const uint16_t* a_r1 = v1 ? b.A + static_cast<int64_t>(r0 + g + 8) * b.a_stride : nullptr;
    const uint16_t* wrow = n0 + g < b.N ? b.W + static_cast<int64_t>(n0 + g) * b.K : nullptr;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k0 = 0; k0 < b.K; k0 += 16 * kDecPf) {
        uint32_t a0[kDecPf], a1[kDecPf], a2[kDecPf], a3[kDecPf], b0[kDecPf], b1[kDecPf];
#pragma unroll
        for (int s = 0; s < kDecPf; ++s) {
            const int ka = k0 + s * 16 + tid * 2;
            const bool in = k0 + s * 16 < b.K;
            a0[s] = (in && a_r0) ? mxk::ld_pair(a_r0 + ka) : 0u;
            a1[s] = (in && a_r1) ? mxk::ld_pair(a_r1 + ka) : 0u;
            a2[s] = (in && a_r0) ? mxk::ld_pair(a_r0 + ka + 8) : 0u;
            a3[s] = (in && a_r1) ? mxk::ld_pair(a_r1 + ka + 8) : 0u;
            b0[s] = (in && wrow) ? mxk::ld_pair(wrow + ka) : 0u;
            b1[s] = (in && wrow) ? mxk::ld_pair(wrow + ka + 8) : 0u;
        }
#pragma unroll
        for (int s = 0; s < kDecPf; ++s)
            if (k0 + s * 16 < b.K) mxk::mma_bf16(acc, a0[s], a1[s], a2[s], a3[s], b0[s], b1[s]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ((i < 2) ? g : g + 8);
        const int n = n0 + tid * 2 + (i & 1);
        if (!((i < 2) ? v0 : v1) || n >= b.N) continue;
        const int64_t o = static_cast<int64_t>(r) * b.c_stride + n;
        if (b.out_bf16) static_cast<uint16_t*>(b.C)[o] = f32_to_bf16(acc[i]);
        else static_cast<float*>(b.C)[o] = acc[i];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fused kernels of a round (idea F2, docs/DECODE_PATH.md): launches that run one after the other for one
// layer application, in one launch. Each output value has the statements of the reference kernels in order.

// Pair norms of the 3 controller inputs (mxk::k_pair_rms for 3 streams). Grid (T, 3), 256 threads.
struct Pair3Args {
    const float* dest[3];
    const float* msg[3];
    uint16_t* out[3];     // [T, 2 D]
    int D;
    float eps;
};
__global__ void k_dec_pair3(Pair3Args a) {
    __shared__ float sh[256];
    const float* dest = a.dest[blockIdx.y];
    const float* msg = a.msg[blockIdx.y];
    const int D = a.D;
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float sd = 0.0f, sm = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        sd += dest[off + d] * dest[off + d];
        sm += msg[off + d] * msg[off + d];
    }
    const float rd = rsqrtf(mxk::block_sum(sd, sh) / static_cast<float>(D) + a.eps);
    const float rm = rsqrtf(mxk::block_sum(sm, sh) / static_cast<float>(D) + a.eps);
    uint16_t* o = a.out[blockIdx.y] + static_cast<int64_t>(blockIdx.x) * 2 * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        o[d] = f32_to_bf16(dest[off + d] * rd);
        o[D + d] = f32_to_bf16(msg[off + d] * rm);
    }
}

// Blend and norm of the 3 controller inputs (mxk::k_blend_norm for 3 streams). Grid (T, 3), 256 threads.
struct Blend3Args {
    const float* dest[3];
    const float* msg[3];
    const float* gain[3];
    const float* forget[3];
    const uint16_t* w[3];
    uint16_t* out[3];     // [T, D]
    int D;
    float eps;
};
__global__ void k_dec_blend3(Blend3Args a) {
    __shared__ float sh[256];
    const int st = blockIdx.y, D = a.D;
    const float *dest = a.dest[st], *msg = a.msg[st], *gain = a.gain[st], *forget = a.forget[st];
    const uint16_t* w = a.w[st];
    const int64_t off = static_cast<int64_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float x = (1.0f - tanhf(forget[off + d])) * dest[off + d] + tanhf(gain[off + d]) * msg[off + d];
        ss += x * x;
    }
    const float rstd = rsqrtf(mxk::block_sum(ss, sh) / static_cast<float>(D) + a.eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float x = (1.0f - tanhf(forget[off + d])) * dest[off + d] + tanhf(gain[off + d]) * msg[off + d];
        a.out[st][off + d] = f32_to_bf16(x * rstd * bf16_to_f32(w[d]));
    }
}

// Keys and values of a round: the short convolution of K and of V with the state update (k_dec_sconv), the
// key clip and the value norm per head (mxk::k_kv_finish) and the cache write (k_dec_kv_write): 4 launches in one.
// The cache write is before the attention of the round here. That is safe for one row per stream: a query
// reads its own key from the round buffer, and the slot of its position holds no key of its window.
// Grid (2 KH, T), 128 threads: one CTA per (row, side, key head); head width 128.
struct DecKvArgs {
    const uint16_t* x[2];       // K and V projections [T, KH * 128]
    uint16_t* state[2];         // convolution state of the base stream [3, KH * 128]
    const uint16_t* taps[2];    // static taps [C, 4], or with dyn: static_w [4, C]
    const uint16_t* dyn[2];     // nullptr or [T, KH * 4]
    uint16_t* out[2];           // kc, vc [T, KH * 128]
    uint16_t* cache[2];         // caches of the base stream; nullptr: no cache write
    const int64_t* row_pos;
    const int64_t* state_off;   // per row, bytes
    const int64_t* cache_off;   // per row, bytes
    const uint8_t* write;       // nullptr or one flag per row
    int64_t cap;
    int KH;
    float threshold, eps;
};
__global__ void k_dec_kv(DecKvArgs a) {
    __shared__ uint16_t sy[128];
    __shared__ float sf;
    const int t = blockIdx.y, side = blockIdx.x / a.KH, h = blockIdx.x % a.KH, d = threadIdx.x;
    const int C = a.KH * 128, c = h * 128 + d;
    uint16_t* st = at_off(a.state[side], a.state_off[t]);
    const uint16_t s0 = st[c], s1 = st[C + c], s2 = st[2 * static_cast<int64_t>(C) + c];
    const uint16_t xr = a.x[side][static_cast<int64_t>(t) * C + c];
    const float xs[4] = {bf16_to_f32(s0), bf16_to_f32(s1), bf16_to_f32(s2), bf16_to_f32(xr)};
    const float xt = xs[3];
    const uint16_t* taps = a.taps[side];
    float acc = 0.0f, y;
    if (a.dyn[side]) {
        const uint16_t* dy = a.dyn[side] + (static_cast<int64_t>(t) * a.KH + h) * 4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float w = bf16_to_f32(taps[static_cast<int64_t>(l) * C + c]) + bf16_to_f32(dy[l]);
            acc = fmaf(w, xs[3 - l], acc);
        }
        y = (acc + xt) * 0.33333334f;   // 9^-0.5
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
        y = (acc + xt) * 0.4472136f;    // 5^-0.5
    }
    const uint16_t y16 = f32_to_bf16(y);
    sy[d] = y16;
    st[c] = s1;
    st[C + c] = s2;
    st[2 * static_cast<int64_t>(C) + c] = xr;
    __syncthreads();
    if (d == 0) {
        float ss = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = bf16_to_f32(sy[i]);
            ss += v * v;
        }
        sf = side ? rsqrtf(ss / 128.0f + a.eps) : fminf(a.threshold / (sqrtf(ss) + a.eps), 1.0f);
    }
    __syncthreads();
    const uint16_t o = f32_to_bf16(bf16_to_f32(y16) * sf);
    a.out[side][static_cast<int64_t>(t) * C + c] = o;
    if (a.cache[side] && (!a.write || a.write[t]))
        at_off(a.cache[side], a.cache_off[t])[mx::cache_slot(a.row_pos[t], a.cap) * C + c] = o;
}

// Sum of the 8 expert rows of each row (mxk::k_combine) and the short convolution after the experts with its
// state update (k_dec_sconv), in one launch. a.x is not used: the input of the convolution is the sum.
// One thread per (row, channel).
__global__ void k_dec_combine_sconv(const uint16_t* down, const int32_t* src2dst, mxk::ConvArgs a, uint16_t* state, const int64_t* row_off) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(a.T) * a.C) return;
    const int t = static_cast<int>(idx / a.C), c = static_cast<int>(idx % a.C);
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) sum += bf16_to_f32(down[static_cast<int64_t>(src2dst[t * 8 + s]) * a.C + c]);
    const uint16_t xr = f32_to_bf16(sum);
    uint16_t* st = at_off(state, row_off[t]);
    const uint16_t s0 = st[c], s1 = st[a.C + c], s2 = st[2 * static_cast<int64_t>(a.C) + c];
    const float xs[4] = {bf16_to_f32(s0), bf16_to_f32(s1), bf16_to_f32(s2), bf16_to_f32(xr)};
    const float xt = xs[3];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(a.taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
    float y = (acc + xt) * 0.4472136f;    // 5^-0.5
    if (a.addend) {
        float base = bf16_to_f32(a.addend[idx]);
        if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
        y = base + y;
    }
    a.out[idx] = f32_to_bf16(y);
    st[c] = s1;
    st[a.C + c] = s2;
    st[2 * static_cast<int64_t>(a.C) + c] = xr;
}

// ---------------------------------------------------------------------------------------------------------------
// Greedy token of each row: the index of the largest logit of the first `vocab` columns; the lowest index wins
// a tie (as mx::argmax_lowest on the host; the rows hold no NaN). One CTA per row, blockDim.x a power of two
// (at most 1024).
__global__ void k_dec_argmax(const float* logits, int64_t stride, int vocab, int32_t* out) {
    __shared__ float bv[1024];
    __shared__ int32_t bi[1024];
    const float* row = logits + static_cast<int64_t>(blockIdx.x) * stride;
    const int tid = threadIdx.x;
    float best = -INFINITY;
    int32_t besti = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best || besti == 0x7fffffff) {
            best = v;
            besti = i;
        }
    }
    bv[tid] = best;
    bi[tid] = besti;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            const float v = bv[tid + s];
            const int32_t i = bi[tid + s];
            if (i != 0x7fffffff && (bi[tid] == 0x7fffffff || v > bv[tid] || (v == bv[tid] && i < bi[tid]))) {
                bv[tid] = v;
                bi[tid] = i;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = bi[0];
}

// ---------------------------------------------------------------------------------------------------------------
// Speculative verify round (node D2, docs/DECODE_PATH.md section 6). The rows of one stream are a run of
// successive positions (row_j[t] = index of row t in its run, 0..7; the rows of a run are adjacent in the round).
// A row reads the state of its stream from before the round and the rows before it in its run from the round
// buffers. No kernel of the round writes to the state of a stream (deferred commit): after the accept rule
// k_spec_kv_commit and k_spec_conv_commit write the kept rows only.
// Each output value has the statements of the plain round kernels in the same order, so a kept row is equal,
// bit for bit, to the row of a plain round at the same position.

// Short convolution of the rows of a verify round. The input at position (current - 3 + i) is the round row
// (t - 3 + i) when that row is in the run, else entry (i + j) of the state (oldest first). No state update.
// save: nullptr or [T, C]: a copy of the input rows for k_spec_conv_commit.
__global__ void k_spec_sconv(mxk::ConvArgs a, const uint16_t* state, const int64_t* row_off, const int32_t* row_j, uint16_t* save) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(a.T) * a.C) return;
    const int t = static_cast<int>(idx / a.C), c = static_cast<int>(idx % a.C);
    const int j = row_j[t];
    const uint16_t* st = at_off(state, row_off[t]);
    const uint16_t xr = a.x[idx];
    uint16_t in[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) in[i] = j >= 3 - i ? a.x[idx - static_cast<int64_t>(3 - i) * a.C] : st[static_cast<int64_t>(i + j) * a.C + c];
    const float xs[4] = {bf16_to_f32(in[0]), bf16_to_f32(in[1]), bf16_to_f32(in[2]), bf16_to_f32(xr)};
    const float xt = xs[3];
    float acc = 0.0f, y;
    if (a.dyn) {
        const uint16_t* dy = a.dyn + (static_cast<int64_t>(t) * (a.C / a.head_width) + c / a.head_width) * 4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float w = bf16_to_f32(a.taps[static_cast<int64_t>(l) * a.C + c]) + bf16_to_f32(dy[l]);
            acc = fmaf(w, xs[3 - l], acc);
        }
        y = (acc + xt) * 0.33333334f;   // 9^-0.5
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(a.taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
        y = (acc + xt) * 0.4472136f;    // 5^-0.5
    }
    if (a.addend) {
        float base = bf16_to_f32(a.addend[idx]);
        if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
        y = base + y;
    }
    a.out[idx] = f32_to_bf16(y);
    if (save) save[idx] = xr;
}

// Fused launches of a verify round (idea F4): k_dec_kv and k_dec_combine_sconv with the rules of k_spec_sconv
// (inputs of earlier positions from the run or from the state; no state update; no cache write).
// k_spec_kv: K and V of the rows: convolution, key clip or value norm. The finished rows also go to the round
// save buffer save_kv[side] [T, KH * 128], the convolution inputs to save_x[side] [T, KH * 128].
// a.cache, a.cache_off, a.row_pos, a.write and a.cap are not used. Grid (2 KH, T), 128 threads.
__global__ void k_spec_kv(DecKvArgs a, const int32_t* row_j, uint16_t* save_x0, uint16_t* save_x1, uint16_t* save_k, uint16_t* save_v) {
    __shared__ uint16_t sy[128];
    __shared__ float sf;
    const int t = blockIdx.y, side = blockIdx.x / a.KH, h = blockIdx.x % a.KH, d = threadIdx.x;
    const int C = a.KH * 128, c = h * 128 + d;
    const int j = row_j[t];
    const uint16_t* st = at_off(a.state[side], a.state_off[t]);
    const int64_t idx = static_cast<int64_t>(t) * C + c;
    const uint16_t xr = a.x[side][idx];
    uint16_t in[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) in[i] = j >= 3 - i ? a.x[side][idx - static_cast<int64_t>(3 - i) * C] : st[static_cast<int64_t>(i + j) * C + c];
    const float xs[4] = {bf16_to_f32(in[0]), bf16_to_f32(in[1]), bf16_to_f32(in[2]), bf16_to_f32(xr)};
    const float xt = xs[3];
    const uint16_t* taps = a.taps[side];
    float acc = 0.0f, y;
    if (a.dyn[side]) {
        const uint16_t* dy = a.dyn[side] + (static_cast<int64_t>(t) * a.KH + h) * 4;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float w = bf16_to_f32(taps[static_cast<int64_t>(l) * C + c]) + bf16_to_f32(dy[l]);
            acc = fmaf(w, xs[3 - l], acc);
        }
        y = (acc + xt) * 0.33333334f;   // 9^-0.5
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
        y = (acc + xt) * 0.4472136f;    // 5^-0.5
    }
    const uint16_t y16 = f32_to_bf16(y);
    sy[d] = y16;
    __syncthreads();
    if (d == 0) {
        float ss = 0.0f;
        for (int i = 0; i < 128; ++i) {
            const float v = bf16_to_f32(sy[i]);
            ss += v * v;
        }
        sf = side ? rsqrtf(ss / 128.0f + a.eps) : fminf(a.threshold / (sqrtf(ss) + a.eps), 1.0f);
    }
    __syncthreads();
    const uint16_t o = f32_to_bf16(bf16_to_f32(y16) * sf);
    a.out[side][idx] = o;
    (side ? save_v : save_k)[idx] = o;
    (side ? save_x1 : save_x0)[idx] = xr;
}

// Sum of the 8 expert rows and the short convolution after the experts for a verify round. The inputs of the
// earlier rows of the run are their sums (computed again here). save: [T, C] the sums, for the commit.
__global__ void k_spec_combine_sconv(const uint16_t* down, const int32_t* src2dst, mxk::ConvArgs a, const uint16_t* state, const int64_t* row_off,
                                     const int32_t* row_j, uint16_t* save) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(a.T) * a.C) return;
    const int t = static_cast<int>(idx / a.C), c = static_cast<int>(idx % a.C);
    const int j = row_j[t];
    const uint16_t* st = at_off(state, row_off[t]);
    uint16_t in[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int back = 3 - i;
        if (j >= back) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) sum += bf16_to_f32(down[static_cast<int64_t>(src2dst[(t - back) * 8 + s]) * a.C + c]);
            in[i] = f32_to_bf16(sum);
        } else {
            in[i] = st[static_cast<int64_t>(i + j) * a.C + c];
        }
    }
    const uint16_t xr = in[3];
    const float xs[4] = {bf16_to_f32(in[0]), bf16_to_f32(in[1]), bf16_to_f32(in[2]), bf16_to_f32(xr)};
    const float xt = xs[3];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc = fmaf(bf16_to_f32(a.taps[static_cast<int64_t>(c) * 4 + k]), xs[k], acc);
    float y = (acc + xt) * 0.4472136f;    // 5^-0.5
    if (a.addend) {
        float base = bf16_to_f32(a.addend[idx]);
        if (a.residual) base = bf16_to_f32(a.residual[idx]) + base;
        y = base + y;
    }
    a.out[idx] = f32_to_bf16(y);
    save[idx] = xr;
}

// Attention of a verify round, structure of the reference kernel (k_dec_attn). The keys at the positions of the
// run (from position pos - j) come from the round buffer: the key of position p is round row t - (pos - p).
__global__ void k_spec_attn(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* row_j) {
    __shared__ float qs[128];
    __shared__ float sh[128];
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int g = h / (a.H / a.KH);
    const int64_t row = static_cast<int64_t>(t) * a.H + h;
    qs[d] = bf16_to_f32(a.q[row * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const int64_t own0 = pos - row_j[t];
    const uint16_t* kcache = at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t]);
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    float* L = a.scratch + row * a.maxkeys;
    const uint16_t* rel = a.rel + row * a.extent;
    float mx = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        const int64_t j = lo + jj;
        const uint16_t* k = j >= own0 ? a.kc + ((t - (pos - j)) * a.KH + g) * 128 : kcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        float dot = 0.0f;
        for (int dd = 0; dd < 128; ++dd) dot = fmaf(qs[dd], bf16_to_f32(k[dd]), dot);
        float l = dot * a.scaling;
        const int64_t dist = pos - j;
        if (dist < a.extent) l = l + bf16_to_f32(rel[dist]);
        L[jj] = l;
        mx = fmaxf(mx, l);
    }
    const float m = mxk::block_max(mx, sh);
    for (int64_t jj = d; jj < n; jj += 128) L[jj] = expf(L[jj] - m);
    __syncthreads();
    float s = 0.0f, acc = 0.0f;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t j = lo + jj;
        const uint16_t* v = j >= own0 ? a.vc + ((t - (pos - j)) * a.KH + g) * 128 : vcache + (mx::cache_slot(j, a.cap) * a.KH + g) * 128;
        const float w = L[jj];
        s += w;
        acc = fmaf(w, bf16_to_f32(v[d]), acc);
    }
    const float o = acc / s;
    const float lse = m + logf(s);
    float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[row * 128 + d]));
    res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row]));
    a.out[row * 128 + d] = f32_to_bf16(res);
}

// Attention of a verify round with staged key and value blocks: k_dec_attn_blk with the keys of the run from
// the round buffer (key index jj >= n - 1 - j is round row t - (n - 1 - jj)). Conditions: those of k_dec_attn_blk.
template <int HG>
__global__ void k_spec_attn_blk(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* row_j) {
    __shared__ __align__(16) uint16_t sv[128 * 128];
    __shared__ float sl[HG][128];
    __shared__ float qs[HG][128];
    __shared__ float sh[128];
    const int t = blockIdx.y, g = blockIdx.x, d = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(t) * a.H + static_cast<int64_t>(g) * HG;
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[hh][d] = bf16_to_f32(a.q[(row0 + hh) * 128 + d]);
    __syncthreads();
    const int64_t pos = row_pos[t];
    const uint16_t* kcache = at_off(a.kcache, row_off[t]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t]);
    const int64_t lo = mx::key_range(pos, a.window).lo;
    const int64_t n = pos - lo + 1;
    const int64_t nc = n - 1 - row_j[t];              // keys from the cache; the others are round rows
    const int64_t s0 = mx::cache_slot(lo, a.cap);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* own_k = a.kc + ((static_cast<int64_t>(t) - (n - 1)) * a.KH + g) * 128;   // + jj * kstride: round row t - (n - 1 - jj)
    const uint16_t* own_v = a.vc + ((static_cast<int64_t>(t) - (n - 1)) * a.KH + g) * 128;
    float* L = a.scratch + row0 * a.maxkeys;
    const uint16_t* rel = a.rel + row0 * a.extent;
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    for (int64_t jj = d; jj < n; jj += 128) {
        int64_t slot = s0 + jj;
        if (slot >= a.cap) slot -= a.cap;
        const uint4* k = reinterpret_cast<const uint4*>(jj >= nc ? own_k + jj * kstride : kcache + slot * kstride + g * 128);
        uint4 r[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] = k[i];
        float dot[HG] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float kv = bf16_to_f32(u4_bf16(r[i], e));
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[hh][i * 8 + e], kv, dot[hh]);
            }
        }
        const int64_t dist = n - 1 - jj;
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            float l = dot[hh] * a.scaling;
            if (dist < a.extent) l = l + bf16_to_f32(rel[static_cast<int64_t>(hh) * a.extent + dist]);
            L[static_cast<int64_t>(hh) * a.maxkeys + jj] = l;
            mxv[hh] = fmaxf(mxv[hh], l);
        }
    }
    float m[HG] = {};
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) m[hh] = mxk::block_max(mxv[hh], sh);
    float s[HG] = {}, acc[HG] = {};
    for (int64_t j0 = 0; j0 < n; j0 += 128) {
        const int cnt = n - j0 < 128 ? static_cast<int>(n - j0) : 128;
        if (d < cnt) {
            const int64_t jj = j0 + d;
            int64_t slot = s0 + jj;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* v = reinterpret_cast<const uint4*>(jj >= nc ? own_v + jj * kstride : vcache + slot * kstride + g * 128);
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
                s[hh] += w;
                acc[hh] = fmaf(w, vv, acc[hh]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        const float o = acc[hh] / s[hh];
        const float lse = m[hh] + logf(s[hh]);
        float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[(row0 + hh) * 128 + d]));
        res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row0 + hh]));
        a.out[(row0 + hh) * 128 + d] = f32_to_bf16(res);
    }
}

// Attention of a verify round with one CTA per (run, key group) (idea F5): the rows of a run read the same cache
// keys (a later row reads up to 7 fewer of the oldest keys of a window and more keys of the run). k_spec_attn_blk
// has one CTA per (row, key group), so the cache keys and values of a stream are loaded from memory once per
// row (8 times; measured: the kernel is then bound by the memory traffic). Here a CTA of NR x 128 threads loads
// each block of 128 key rows and of 128 value rows one time into shared memory; plane j of the threads (128
// threads) then does the work of row j from shared memory: thread (j, i) makes the dot products of the HG heads
// of row j with key i of the block, and adds the 128 values of the block for dimension i.
// Union of the keys of a run: the cache keys of row 0 (positions lo0 .. L0 - 1), then the rows of the run. Row j
// uses the union keys u with skip_j <= u <= nc + j (skip_j = lo_j - lo0); its key index is u - skip_j.
// Each output value has the statements of k_dec_attn in the same order: the dot product in ascending dimension,
// the sums over the keys of the row in ascending position (a key that the row does not use is skipped, not
// added as zero). Conditions: those of k_dec_attn_blk. Grid (KH, parts), NR x 128 threads.
// A CTA does a part of a run: the rows j0 .. j0 + len - 1 of the run that starts at round row t0 (NR = 8: the
// whole run; NR = 4: two parts of 4 rows, idea F5c: 2 times the loads, 2 times the CTAs). sub_t0[p], sub_j0[p],
// sub_len[p] (1..NR): the parts. The union of a part starts at the oldest cache key of its first row.
template <int HG, int NR>
__global__ void k_spec_attn_run(mxk::AttnArgs a, const int64_t* row_pos, const int64_t* row_off, const int32_t* sub_t0, const int32_t* sub_j0,
                                const int32_t* sub_len) {
    constexpr int NQ = HG * NR;
    __shared__ __align__(16) uint16_t sb[128 * 128];   // one block of key rows, then of value rows
    __shared__ float sl[NQ][128];                      // per (row, head): maxima of the threads, then the weights of a block
    __shared__ float qs[NQ][128];
    const int g = blockIdx.x, j = threadIdx.x >> 7, d = threadIdx.x & 127;
    const int t0 = sub_t0[blockIdx.y], j0 = sub_j0[blockIdx.y], len = sub_len[blockIdx.y];
    const bool live = j < len;
    const int ja = j0 + j;   // row of the run
    const int64_t row0 = (static_cast<int64_t>(t0) + ja) * a.H + static_cast<int64_t>(g) * HG;   // first head of this plane
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) qs[j * HG + hh][d] = live ? bf16_to_f32(a.q[(row0 + hh) * 128 + d]) : 0.0f;
    const int64_t L0 = row_pos[t0];
    const uint16_t* kcache = at_off(a.kcache, row_off[t0]);
    const uint16_t* vcache = at_off(a.vcache, row_off[t0]);
    const int64_t lo0 = mx::key_range(L0 + j0, a.window).lo;
    const int64_t nc = L0 - lo0;        // cache keys of the union
    const int64_t nu = nc + j0 + len;   // all keys of the union: the cache keys, then the rows 0 .. j0 + len - 1 of the run
    const int64_t s0 = mx::cache_slot(lo0, a.cap);
    const int64_t kstride = static_cast<int64_t>(a.KH) * 128;
    const uint16_t* run_k = a.kc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const uint16_t* run_v = a.vc + (static_cast<int64_t>(t0) * a.KH + g) * 128;
    const int64_t skip = mx::key_range(L0 + ja, a.window).lo - lo0;   // first union key of this row
    const int64_t last = nc + ja;                                     // last union key of this row
    float* L = a.scratch + row0 * a.maxkeys;                          // head hh: L + hh * maxkeys
    const uint16_t* rel = a.rel + row0 * a.extent;
    // Thread (j, d) loads 16 / NR of the 16 parts of row d of a block, so the NR planes load all 16.
    constexpr int kParts = 16 / NR;
    float mxv[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) mxv[hh] = -INFINITY;
    __syncthreads();
    for (int64_t u0 = 0; u0 < nu; u0 += 128) {
        const int cnt = nu - u0 < 128 ? static_cast<int>(nu - u0) : 128;
        if (d < cnt) {
            const int64_t u = u0 + d;
            int64_t slot = s0 + u;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* k = reinterpret_cast<const uint4*>(u < nc ? kcache + slot * kstride + g * 128 : run_k + (u - nc) * kstride);
            uint4* dst = reinterpret_cast<uint4*>(sb + d * 128);
#pragma unroll
            for (int p = 0; p < kParts; ++p) dst[j * kParts + p] = k[j * kParts + p];
        }
        __syncthreads();
        if (live && d < cnt && u0 + d >= skip && u0 + d <= last) {
            const int64_t u = u0 + d;
            const uint4* k = reinterpret_cast<const uint4*>(sb + d * 128);
            float dot[HG] = {};
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint4 r = k[i];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kv = bf16_to_f32(u4_bf16(r, e));
#pragma unroll
                    for (int hh = 0; hh < HG; ++hh) dot[hh] = fmaf(qs[j * HG + hh][i * 8 + e], kv, dot[hh]);
                }
            }
            const int64_t dist = last - u;   // position of the row - position of the key
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                float l = dot[hh] * a.scaling;
                if (dist < a.extent) l = l + bf16_to_f32(rel[static_cast<int64_t>(hh) * a.extent + dist]);
                L[static_cast<int64_t>(hh) * a.maxkeys + (u - skip)] = l;
                mxv[hh] = fmaxf(mxv[hh], l);
            }
        }
        __syncthreads();
    }
    // Maximum of each (row, head) over the 128 threads of the plane.
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) sl[j * HG + hh][d] = mxv[hh];
    __syncthreads();
    float m[HG];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        float v = -INFINITY;
        for (int i = 0; i < 128; ++i) v = fmaxf(v, sl[j * HG + hh][i]);
        m[hh] = v;
    }
    __syncthreads();
    float s[HG] = {}, acc[HG] = {};
    for (int64_t u0 = 0; u0 < nu; u0 += 128) {
        const int cnt = nu - u0 < 128 ? static_cast<int>(nu - u0) : 128;
        if (d < cnt) {
            const int64_t u = u0 + d;
            int64_t slot = s0 + u;
            if (slot >= a.cap) slot -= a.cap;
            const uint4* v = reinterpret_cast<const uint4*>(u < nc ? vcache + slot * kstride + g * 128 : run_v + (u - nc) * kstride);
            uint4* dst = reinterpret_cast<uint4*>(sb + d * 128);
#pragma unroll
            for (int p = 0; p < kParts; ++p) dst[j * kParts + p] = v[j * kParts + p];
            const bool in = live && u >= skip && u <= last;
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) sl[j * HG + hh][d] = in ? expf(L[static_cast<int64_t>(hh) * a.maxkeys + (u - skip)] - m[hh]) : -1.0f;   // -1: the row does not use the key
        }
        __syncthreads();
        if (live) {
            for (int i = 0; i < cnt; ++i) {
                const float vv = bf16_to_f32(sb[i * 128 + d]);
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) {
                    const float w = sl[j * HG + hh][i];
                    if (w >= 0.0f) {
                        s[hh] += w;
                        acc[hh] = fmaf(w, vv, acc[hh]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!live) return;
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        const float o = acc[hh] / s[hh];
        const float lse = m[hh] + logf(s[hh]);
        float res = o * mxk::sigmoidf(bf16_to_f32(a.gate[(row0 + hh) * 128 + d]));
        res = res * mxk::sigmoidf(lse - bf16_to_f32(a.sink[row0 + hh]));
        a.out[(row0 + hh) * 128 + d] = f32_to_bf16(res);
    }
}

// The 4 hidden states that the draft model reads (taps), for all rows: dst [T, 4, D], src [T, D].
__global__ void k_spec_tap(const uint16_t* src, uint16_t* dst, int T, int D, int tap) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(T) * D) return;
    dst[(idx / D * 4 + tap) * D + idx % D] = src[idx];
}

// Commit of the kept rows of a verify round.
// Layout of the round save buffers (rmax = most rows of a round):
//   K/V   [visits][2 sides][rmax][kv] BF16: the finished key and value rows of each layer application
//   conv  for each layer application the 4 convolution inputs K, V (kv channels each), attention output and
//         expert output (hid channels each): the array of channel base cb is [rmax][C] at element cb * rmax;
//         cb = visit * (2 kv + 2 hid) + {0, kv, 2 kv, 2 kv + hid}
// The convolution state of a stream has the same order with 3 rows: array [3][C] at element 3 * cb.
struct SpecRow {
    int64_t pos;        // position of the row
    int64_t slab_off;   // bytes, slab of its stream
    int64_t glob_off;   // bytes, global region of its stream
    int32_t t;          // row of the round
    int32_t pad;
};
struct SpecRun {
    int64_t slab_off;
    int32_t t0;         // first row of the run
    int32_t kept;       // committed rows (1 or more)
};
inline constexpr int kSpecVisits = 48;
struct SpecKvCommitArgs {
    const uint16_t* save;
    char* slab;                           // slab of slot 0
    char* glob;                           // global region of slot 0
    int64_t cache_off[kSpecVisits * 2];   // bytes of cache (visit, side) in its region
    uint8_t global[kSpecVisits];
    int64_t ring_cap, glob_cap;
    int rmax, kv;
};
// Grid (kept rows, visits * 2), 256 threads.
__global__ void k_spec_kv_commit(SpecKvCommitArgs a, const SpecRow* rows) {
    const int vs = blockIdx.y, v = vs >> 1;
    const SpecRow r = rows[blockIdx.x];
    const bool gl = a.global[v] != 0;
    const uint16_t* src = a.save + (static_cast<int64_t>(vs) * a.rmax + r.t) * a.kv;
    uint16_t* dst = reinterpret_cast<uint16_t*>((gl ? a.glob + r.glob_off : a.slab + r.slab_off) + a.cache_off[vs]) +
                    mx::cache_slot(r.pos, gl ? a.glob_cap : a.ring_cap) * a.kv;
    for (int e = threadIdx.x; e < a.kv; e += blockDim.x) dst[e] = src[e];
}
// New convolution state of each run: entry i (oldest first) = input of run row (kept - 3 + i), or entry
// (i + kept) of the old state when that row index is below 0 (src/spec/rollback.hpp, conv_state_sources).
// conv: the convolution state of slot 0. One thread per (run, channel of all applications). Grid (.., runs).
__global__ void k_spec_conv_commit(uint16_t* conv, const uint16_t* save, const SpecRun* runs, int rmax, int visits, int kv, int hid) {
    const int per = 2 * kv + 2 * hid;
    const int64_t gch = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gch >= static_cast<int64_t>(visits) * per) return;
    const SpecRun r = runs[blockIdx.y];
    const int v = static_cast<int>(gch / per), q = static_cast<int>(gch % per);
    const int which = q < kv ? 0 : (q < 2 * kv ? 1 : (q < 2 * kv + hid ? 2 : 3));
    const int cb0 = which == 0 ? 0 : (which == 1 ? kv : (which == 2 ? 2 * kv : 2 * kv + hid));
    const int C = which < 2 ? kv : hid, c = q - cb0;
    const int64_t cb = static_cast<int64_t>(v) * per + cb0;
    uint16_t* st = at_off(conv, r.slab_off) + 3 * cb;
    const uint16_t* sv = save + cb * rmax + static_cast<int64_t>(r.t0) * C;
    uint16_t old[3], nw[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) old[i] = st[static_cast<int64_t>(i) * C + c];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int src = r.kept - 3 + i;
        nw[i] = src >= 0 ? sv[static_cast<int64_t>(src) * C + c] : old[i + r.kept];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) st[static_cast<int64_t>(i) * C + c] = nw[i];
}

}  // namespace mxd
