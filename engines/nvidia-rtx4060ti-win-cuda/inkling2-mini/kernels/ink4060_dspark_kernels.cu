#include "ink4060_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace ink4060 {

namespace {

__device__ __forceinline__ float bf_f(const __nv_bfloat16& v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 to_bf(float f) {
    return __float2bfloat16_rn(f);
}

__device__ __forceinline__ float bf_round(float f) {
    return __bfloat162float(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const float t = (lane < nwarps) ? sh[lane] : 0.0f;
    return __shfl_sync(0xffffffffu, warp_sum(t), 0);
}

// =============================================================================
// 1. Exact SWA-1024 Ring Backup / Restore & ShortConv 3-Tap History Rewind
// =============================================================================
__global__ void swa_backup_slots_kernel(
    const uint8_t* __restrict__ swa_rings,
    uint8_t* __restrict__ backup_buf,
    int pos0, int count, int num_local_visits, int window, int tok_bytes,
    const DecodeStepMeta* __restrict__ d_meta) {
    const int lv = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x);
    if (lv >= num_local_visits || i >= count) return;
    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int slot = (eff_pos0 + i) % window;
    const uint8_t* src = swa_rings + (static_cast<size_t>(lv) * window + slot) * tok_bytes;
    uint8_t* dst = backup_buf + (static_cast<size_t>(lv) * count + i) * tok_bytes;
    const int n4 = tok_bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

__global__ void swa_restore_slots_kernel(
    const uint8_t* __restrict__ backup_buf,
    uint8_t* __restrict__ swa_rings,
    int pos0, int accepted, int count, int num_local_visits, int window, int tok_bytes) {
    const int lv = static_cast<int>(blockIdx.y);
    const int i = accepted + static_cast<int>(blockIdx.x);
    if (lv >= num_local_visits || i >= count) return;
    const int slot = (pos0 + i) % window;
    const uint8_t* src = backup_buf + (static_cast<size_t>(lv) * count + i) * tok_bytes;
    uint8_t* dst = swa_rings + (static_cast<size_t>(lv) * window + slot) * tok_bytes;
    const int n4 = tok_bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) {
        d4[j] = s4[j];
    }
}

// Reconstruct exact 3-tap ShortConv FP32 state for all 4 sites (attn, mlp, k, v) of visit v.
// Layout of conv_state per visit: [attn: 3*C][mlp: 3*C][k: 3*KV][v: 3*KV]
// Layout of saved_x per visit:    [attn: max_count*C][mlp: max_count*C][k: max_count*KV][v: max_count*KV]
__global__ void sconv_rewind_from_history_kernel(
    float* __restrict__ conv_state,
    const float* __restrict__ conv_backup,
    const __nv_bfloat16* __restrict__ saved_x,
    int accepted, int max_count, int num_visits, int C, int kv_width) {
    const int v = static_cast<int>(blockIdx.y);
    if (v >= num_visits) return;
    const int total_ch = 2 * C + 2 * kv_width;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_ch) return;

    const size_t st_visit_stride = static_cast<size_t>(3) * total_ch;
    const size_t x_visit_stride = static_cast<size_t>(max_count) * total_ch;

    // Determine site (0=attn, 1=mlp, 2=k, 3=v) and channel within site
    int dim = C;
    size_t st_off = 0;
    size_t x_off = 0;
    int ch = idx;
    if (idx < C) {
        dim = C; st_off = 0; x_off = 0; ch = idx;
    } else if (idx < 2 * C) {
        dim = C; st_off = static_cast<size_t>(3) * C; x_off = static_cast<size_t>(max_count) * C; ch = idx - C;
    } else if (idx < 2 * C + kv_width) {
        dim = kv_width; st_off = static_cast<size_t>(6) * C; x_off = static_cast<size_t>(2 * max_count) * C; ch = idx - 2 * C;
    } else {
        dim = kv_width;
        st_off = static_cast<size_t>(6) * C + static_cast<size_t>(3) * kv_width;
        x_off = static_cast<size_t>(2 * max_count) * C + static_cast<size_t>(max_count) * kv_width;
        ch = idx - 2 * C - kv_width;
    }

    float* dst = conv_state + static_cast<size_t>(v) * st_visit_stride + st_off;
    const float* bak = conv_backup + static_cast<size_t>(v) * st_visit_stride + st_off;
    const __nv_bfloat16* sx = saved_x + static_cast<size_t>(v) * x_visit_stride + x_off;

    auto hist = [&](int k) -> float {
        if (k < 3) return bak[static_cast<size_t>(k) * dim + ch];
        return bf_f(sx[static_cast<size_t>(k - 3) * dim + ch]);
    };

    dst[static_cast<size_t>(0) * dim + ch] = hist(accepted + 0);
    dst[static_cast<size_t>(1) * dim + ch] = hist(accepted + 1);
    dst[static_cast<size_t>(2) * dim + ch] = hist(accepted + 2);
}

// =============================================================================
// 2. DSpark Tap Scatter, Mix+RMSNorm, Per-Head QK-Norm+RoPE, Add+RMSNorm, SiLU
// =============================================================================
__global__ void dspark_scatter_tap_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_taps,
    int rows, int tap_idx, int num_taps, int C) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || c >= C) return;
    dst_taps[(static_cast<size_t>(row) * num_taps + tap_idx) * C + c] =
        src[static_cast<size_t>(row) * C + c];
}

// One row of the tap mix + RMSNorm (the whole block); shared by the per-sequence and the gathered-row kernels.
__device__ __forceinline__ void dspark_mix_rmsnorm_row(
    const __nv_bfloat16* __restrict__ row_ptr, const float* __restrict__ alpha, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ dst, int num_taps, int C, float eps, float* sh) {

    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < num_taps; ++t) {
            m = __fmaf_rn(bf_f(row_ptr[static_cast<size_t>(t) * C + c]), alpha[t], m);
        }
        ss = __fmaf_rn(m, m, ss);
    }
    const float total_ss = block_sum(ss, sh);
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(total_ss, static_cast<float>(C)), eps));

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < num_taps; ++t) {
            m = __fmaf_rn(bf_f(row_ptr[static_cast<size_t>(t) * C + c]), alpha[t], m);
        }
        dst[c] = to_bf(__fmul_rn(__fmul_rn(m, inv_rms), bf_f(weight[c])));
    }
}

__global__ void __launch_bounds__(256) dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ targets,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_taps, int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    dspark_mix_rmsnorm_row(targets + row * static_cast<size_t>(num_taps) * C, alpha, weight, out + row * C,
                           num_taps, C, eps, sh);
}

// Gathered rows: block r mixes rows.src[r] into rows.dst[r].
__global__ void __launch_bounds__(256) dspark_mix_rmsnorm_rows_kernel(
    const DsparkMixRows rows, const float* __restrict__ alpha, const __nv_bfloat16* __restrict__ weight,
    int num_taps, int C, float eps) {
    __shared__ float sh[32];
    const int r = static_cast<int>(blockIdx.x);
    dspark_mix_rmsnorm_row(rows.src[r], alpha, weight, rows.dst[r], num_taps, C, eps, sh);
}

// Per-head Q/K RMSNorm (bf16 rounded) + NeoX half-split RoPE (head_dim <= 256, 1 warp = 32 lanes)
// One head vector: RMSNorm (bf16 rounded) + RoPE at position pos (int); shared by the per-sequence and row kernels.
__device__ __forceinline__ void dspark_norm_rope_vec(__nv_bfloat16* __restrict__ vec, const __nv_bfloat16* __restrict__ nw,
                                                     int pos, int head_dim, float rope_theta, float eps) {
    const int half_d = head_dim >> 1;
    const int tid = threadIdx.x;

    float v1 = bf_f(vec[tid]);
    float v2 = bf_f(vec[tid + half_d]);

    __shared__ float sh[8];
    float ss = __fmaf_rn(v1, v1, v2 * v2);
    // blockDim.x == half_d == 64 (2 warps)
    const float total_ss = block_sum(ss, sh);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total_ss, static_cast<float>(head_dim)), eps));

    // Exact match to vLLM _qk_norm_rope_kernel: round normalized value to BF16 before RoPE!
    const float x1 = bf_round(__fmul_rn(__fmul_rn(v1, inv), bf_f(nw[tid])));
    const float x2 = bf_round(__fmul_rn(__fmul_rn(v2, inv), bf_f(nw[tid + half_d])));

    const float pos_f = static_cast<float>(pos);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    const float angle = pos_f * inv_freq;
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);

    const float o1 = __fmaf_rn(x1, c_val, -x2 * s_val);
    const float o2 = __fmaf_rn(x2, c_val, x1 * s_val);
    vec[tid] = to_bf(o1);
    vec[tid + half_d] = to_bf(o2);
}

__global__ void __launch_bounds__(64) dspark_qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ q_bf16,
    __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    int pos0, int num_q_heads, int num_kv_heads, int head_dim,
    float rope_theta, float eps,
    const DecodeStepMeta* __restrict__ d_meta) {
    const int row = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int half_d = head_dim >> 1;  // 64 for head_dim=128
    if (static_cast<int>(threadIdx.x) >= half_d) return;
    const bool is_q = (q_bf16 != nullptr) && (h_idx < num_q_heads);
    __nv_bfloat16* vec = is_q
                             ? (q_bf16 + (static_cast<size_t>(row) * num_q_heads + h_idx) * head_dim)
                             : (k_bf16 + (static_cast<size_t>(row) * num_kv_heads + (q_bf16 ? (h_idx - num_q_heads) : h_idx)) * head_dim);
    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    dspark_norm_rope_vec(vec, is_q ? q_norm_w : k_norm_w, eff_pos0 + row, head_dim, rope_theta, eps);
}

// Gathered K rows (ingest): row r at rows.pos[r].
__global__ void __launch_bounds__(64) dspark_k_norm_rope_rows_kernel(
    __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ k_norm_w, const DsparkIngestRows rows,
    int num_kv_heads, int head_dim, float rope_theta, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    if (static_cast<int>(threadIdx.x) >= (head_dim >> 1)) return;
    dspark_norm_rope_vec(k_bf16 + (static_cast<size_t>(row) * num_kv_heads + h_idx) * head_dim, k_norm_w, rows.pos[row],
                         head_dim, rope_theta, eps);
}

__global__ void __launch_bounds__(256) dspark_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * C;
    __nv_bfloat16* rr = residual + row * C;
    __nv_bfloat16* oo = out + row * C;

    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float sum = __fadd_rn(bf_f(rr[c]), bf_f(xr[c]));
        ss = __fmaf_rn(sum, sum, ss);
    }
    const float total_ss = block_sum(ss, sh);
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(total_ss, static_cast<float>(C)), eps));

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float sum = __fadd_rn(bf_f(rr[c]), bf_f(xr[c]));
        rr[c] = to_bf(sum);
        oo[c] = to_bf(__fmul_rn(__fmul_rn(sum, inv), bf_f(norm_w[c])));
    }
}

__global__ void dspark_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = bf_f(gate[i]);
    const float u = bf_f(up[i]);
    const float silu = __fdiv_rn(g, 1.0f + expf(-g));
    out[i] = to_bf(silu * u);
}

// =============================================================================
// 3. DSpark Context KV Writers (Local BF16 SWA-1024 + Global Paged Q8_0)
// =============================================================================
__global__ void dspark_kv_write_local_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    __nv_bfloat16* __restrict__ local_ring,
    int pos0, int rows, int local_idx, int window, int kv_width) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || c >= kv_width) return;
    const int slot = (pos0 + row) % window;
    const size_t dst_base = (static_cast<size_t>(local_idx) * window + slot) * (2ULL * kv_width);
    local_ring[dst_base + c] = k_bf16[static_cast<size_t>(row) * kv_width + c];
    local_ring[dst_base + kv_width + c] = v_bf16[static_cast<size_t>(row) * kv_width + c];
}

// Global DSpark Q4_0 token layout (kv_heads=8, head_dim=128):
//   [K codes: kv_heads*64 B][K scales: kv_heads*4*2 B][V codes: kv_heads*64 B][V scales: kv_heads*4*2 B]
//   Total = kv_heads * 144 B/tok; 16-tok block = 16 * kv_heads * 144 B (18,432 B = 18.0 KiB for 8 KV heads).
//   Pairs (2*i, 2*i+1) within each 32-dim group are packed into 1 byte: lo nibble = q(2*i)+8, hi nibble = q(2*i+1)+8.
// One (row, kv head) of the global Q4 writer (128 threads); shared by the per-sequence and the row kernels.
__device__ __forceinline__ void dspark_kv_write_global_one(
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ global_kv_slab, const int32_t* __restrict__ block_table,
    int pos, int row, int kvh, int kv_heads) {
    const int tid = threadIdx.x;  // 0..127 (4 warps = 4 groups of 32 dims!)
    const int grp = tid >> 5;
    const int lane = tid & 31;

    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int32_t phys_blk = block_table[blk_idx];

    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 144ULL;
    const size_t blk_bytes = static_cast<size_t>(kDsparkBlockTokens) * tok_bytes;
    uint8_t* tok_ptr = global_kv_slab + static_cast<size_t>(phys_blk) * blk_bytes + static_cast<size_t>(tok_in_blk) * tok_bytes;

    const float kv = bf_f(k_bf16[(static_cast<size_t>(row) * kv_heads + kvh) * 128 + tid]);
    const float vv = bf_f(v_bf16[(static_cast<size_t>(row) * kv_heads + kvh) * 128 + tid]);

    const float k_amax = warp_max(fabsf(kv));
    const float v_amax = warp_max(fabsf(vv));
    const __half k_sc_h = __float2half_rn(k_amax / 7.0f);
    const __half v_sc_h = __float2half_rn(v_amax / 7.0f);
    const float k_sc = __half2float(k_sc_h);
    const float v_sc = __half2float(v_sc_h);
    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    int qk = __float2int_rn(kv * k_inv);
    int qv = __float2int_rn(vv * v_inv);
    qk = max(-8, min(7, qk)) + 8;
    qv = max(-8, min(7, qv)) + 8;

    const int qk_hi = __shfl_down_sync(0xffffffffu, qk, 1);
    const int qv_hi = __shfl_down_sync(0xffffffffu, qv, 1);

    const size_t k_sc_off = static_cast<size_t>(kv_heads) * 64ULL;
    const size_t v_c_off = static_cast<size_t>(kv_heads) * 72ULL;
    const size_t v_sc_off = static_cast<size_t>(kv_heads) * 136ULL;

    if ((lane & 1) == 0) {
        tok_ptr[kvh * 64 + (tid >> 1)] = static_cast<uint8_t>((qk & 0x0f) | ((qk_hi & 0x0f) << 4));
        (tok_ptr + v_c_off)[kvh * 64 + (tid >> 1)] = static_cast<uint8_t>((qv & 0x0f) | ((qv_hi & 0x0f) << 4));
    }
    if (lane == 0) {
        reinterpret_cast<__half*>(tok_ptr + k_sc_off)[kvh * 4 + grp] = k_sc_h;
        reinterpret_cast<__half*>(tok_ptr + v_sc_off)[kvh * 4 + grp] = v_sc_h;
    }
}

__global__ void __launch_bounds__(128) dspark_kv_write_global_q8_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ global_kv_slab,
    const int32_t* __restrict__ block_table,
    int pos0, int rows, int kv_heads) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    if (row >= rows || kvh >= kv_heads) return;
    dspark_kv_write_global_one(k_bf16, v_bf16, global_kv_slab, block_table, pos0 + row, row, kvh, kv_heads);
}

// Gathered rows: row r goes to stream rows.stream[r] (its block table) at relative position rows.rel_pos[r].
__global__ void __launch_bounds__(128) dspark_kv_write_global_q8_rows_kernel(
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ global_kv_slab, const DsparkIngestRows rows, int kv_heads) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    dspark_kv_write_global_one(k_bf16, v_bf16, global_kv_slab, rows.btab[rows.stream[row]], rows.rel_pos[row], row, kvh,
                               kv_heads);
}

// Gathered rows: row r goes to the local ring of stream rows.stream[r] at absolute position rows.pos[r].
__global__ void dspark_kv_write_local_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ k_bf16, const __nv_bfloat16* __restrict__ v_bf16, const DsparkIngestRows rows,
    int local_idx, int window, int kv_width) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= kv_width) return;
    const int slot = rows.pos[row] % window;
    __nv_bfloat16* local_ring = rows.ring[rows.stream[row]];
    const size_t dst_base = (static_cast<size_t>(local_idx) * window + slot) * (2ULL * kv_width);
    local_ring[dst_base + c] = k_bf16[static_cast<size_t>(row) * kv_width + c];
    local_ring[dst_base + kv_width + c] = v_bf16[static_cast<size_t>(row) * kv_width + c];
}

// =============================================================================
// 4. DSpark Bidirectional Block-8 Attention (Split-K FlashDecoding, 24x KV reuse!)
//    1 block = (kvh, split), 8 warps = 8 block query rows, each warp handles G=3 Q heads.
// =============================================================================
template <bool IS_LOCAL, int G>
__global__ void __launch_bounds__(256) dspark_block_attn_split_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ blk_k,
    const __nv_bfloat16* __restrict__ blk_v,
    const void* __restrict__ ctx_kv_base,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int ctx_start, int pos0, int block_size, int local_idx, int window,
    int heads, int kv_heads, int num_splits,
    const DecodeStepMeta* __restrict__ d_meta) {
    constexpr int kTileK = 16;
    __shared__ float sm_k[kTileK][128];
    __shared__ float sm_v[kTileK][128];

    const int eff_ctx_start = d_meta ? d_meta->seq_len : ctx_start;
    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;  // 0..7 = block query position b
    const int lane = threadIdx.x & 31;  // 0..31 = 4 dims per lane (128 total)
    const bool valid_q = (warp < block_size);

    const int ctx_lo = max(eff_ctx_start, IS_LOCAL ? max(0, eff_pos0 - window) : 0);
    const int ctx_len = max(0, eff_pos0 - ctx_lo);
    const int total_keys = ctx_len + block_size;
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    const float attn_scale = rsqrtf(128.0f);
    float qv[G][4];
    float m_w[G];
    float l_w[G];
    float o_w[G][4];

#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;
        if (valid_q) {
            const int h = kvh * G + g;
            const __nv_bfloat16* qp = q_bf16 + (static_cast<size_t>(warp) * heads + h) * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[g][i] = bf_f(__ldg(qp + lane * 4 + i)) * attn_scale;
        }
    }

    const int g_idx = lane >> 3;
    const int kv_width = kv_heads * 128;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 144ULL;
    const size_t blk_bytes = static_cast<size_t>(kDsparkBlockTokens) * tok_bytes;
    const size_t k_sc_off = static_cast<size_t>(kv_heads) * 64ULL;
    const size_t v_c_off = static_cast<size_t>(kv_heads) * 72ULL;
    const size_t v_sc_off = static_cast<size_t>(kv_heads) * 136ULL;

    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        // 8 warps cooperatively load up to 16 K/V tokens (2 tokens per warp)
        for (int t = warp; t < kTileK; t += 8) {
            const int ki = kt + t;
            if (ki < k_hi) {
                if (ki >= ctx_len) {
                    const int bi = ki - ctx_len;
                    const __nv_bfloat16* kp = blk_k + (static_cast<size_t>(bi) * kv_heads + kvh) * 128 + lane * 4;
                    const __nv_bfloat16* vp = blk_v + (static_cast<size_t>(bi) * kv_heads + kvh) * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sm_k[t][lane * 4 + i] = bf_f(__ldg(kp + i));
                        sm_v[t][lane * 4 + i] = bf_f(__ldg(vp + i));
                    }
                } else if constexpr (IS_LOCAL) {
                    const int kp_pos = ctx_lo + ki;
                    const int slot = kp_pos % window;
                    const auto* ring = static_cast<const __nv_bfloat16*>(ctx_kv_base);
                    const size_t base = (static_cast<size_t>(local_idx) * window + slot) * (2ULL * kv_width);
                    const __nv_bfloat16* kp = ring + base + kvh * 128 + lane * 4;
                    const __nv_bfloat16* vp = ring + base + kv_width + kvh * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sm_k[t][lane * 4 + i] = bf_f(__ldg(kp + i));
                        sm_v[t][lane * 4 + i] = bf_f(__ldg(vp + i));
                    }
                } else {
                    const int kp_pos = ctx_lo + ki;
                    const int rel_kp = kp_pos - eff_ctx_start;
                    const int blk_idx = rel_kp >> 4;
                    const int tok_in_blk = rel_kp & 15;
                    const int32_t phys_blk = __ldg(block_table + blk_idx);
                    const auto* slab = static_cast<const uint8_t*>(ctx_kv_base);
                    const uint8_t* tok_ptr = slab + static_cast<size_t>(phys_blk) * blk_bytes +
                                             static_cast<size_t>(tok_in_blk) * tok_bytes;
                    const float k_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + k_sc_off) + kvh * 4 + g_idx));
                    const uint16_t k_pk = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + kvh * 64 + lane * 2));
                    sm_k[t][lane * 4 + 0] = static_cast<float>(static_cast<int>(k_pk & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 1] = static_cast<float>(static_cast<int>((k_pk >> 4) & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 2] = static_cast<float>(static_cast<int>((k_pk >> 8) & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 3] = static_cast<float>(static_cast<int>((k_pk >> 12) & 0x0fu) - 8) * k_sc;

                    const float v_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + v_sc_off) + kvh * 4 + g_idx));
                    const uint16_t v_pk = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + v_c_off + kvh * 64 + lane * 2));
                    sm_v[t][lane * 4 + 0] = static_cast<float>(static_cast<int>(v_pk & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 1] = static_cast<float>(static_cast<int>((v_pk >> 4) & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 2] = static_cast<float>(static_cast<int>((v_pk >> 8) & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 3] = static_cast<float>(static_cast<int>((v_pk >> 12) & 0x0fu) - 8) * v_sc;
                }
            }
        }
        __syncthreads();

        if (valid_q) {
            const int t_max = min(kTileK, k_hi - kt);
            for (int t = 0; t < t_max; ++t) {
                const float4 kv4 = *reinterpret_cast<const float4*>(&sm_k[t][lane * 4]);
                const float4 vv4 = *reinterpret_cast<const float4*>(&sm_v[t][lane * 4]);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float dot = __fmaf_rn(qv[g][0], kv4.x,
                                                __fmaf_rn(qv[g][1], kv4.y,
                                                          __fmaf_rn(qv[g][2], kv4.z, qv[g][3] * kv4.w)));
                    const float score = warp_sum(dot);
                    const float m_new = fmaxf(m_w[g], score);
                    const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
                    const float b = expf(score - m_new);
                    l_w[g] = l_w[g] * a + b;
                    m_w[g] = m_new;
                    o_w[g][0] = __fmaf_rn(b, vv4.x, o_w[g][0] * a);
                    o_w[g][1] = __fmaf_rn(b, vv4.y, o_w[g][1] * a);
                    o_w[g][2] = __fmaf_rn(b, vv4.z, o_w[g][2] * a);
                    o_w[g][3] = __fmaf_rn(b, vv4.w, o_w[g][3] * a);
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kvh * G + g;
            const size_t idx = (static_cast<size_t>(warp) * heads + h) * kAttnMaxSplits + split;
            if (lane == 0) part_ml[idx] = make_float2(m_w[g], l_w[g]);
            float* dst_o = part_o + idx * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = o_w[g][i];
        }
    }
}

__global__ void __launch_bounds__(128) dspark_block_attn_merge_kernel(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    __nv_bfloat16* __restrict__ out,
    int heads, int num_splits) {
    const int b = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;

    float mf = -INFINITY;
    float2 ml[kAttnMaxSplits];
    const size_t base_idx = (static_cast<size_t>(b) * heads + h) * kAttnMaxSplits;
    for (int s = 0; s < num_splits; ++s) {
        ml[s] = __ldg(part_ml + base_idx + s);
        if (ml[s].y > 0.0f) mf = fmaxf(mf, ml[s].x);
    }
    float denom = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = expf(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = __fmaf_rn(__ldg(part_o + (base_idx + s) * 128 + d), w, acc);
        }
    }
    const float y = (denom > 0.0f) ? (acc / denom) : 0.0f;
    out[(static_cast<size_t>(b) * heads + h) * 128 + d] = to_bf(y);
}

// -----------------------------------------------------------------------------
// 4b. Fast block attention (same part_o / part_ml bits as dspark_block_attn_split_kernel<IS_LOCAL, 3>).
//
// The reference kernel gives each (query row, head) one warp that walks the keys one by one: every lane
// computes a 4-dim partial dot product, the warp adds the 32 partials with an xor tree (16, 8, 4, 2, 1), and
// every lane repeats the scalar online-softmax update. 30 of the 44 instructions per lane and key are this
// redundant scalar work and the shuffle latency. This kernel keeps every rounding step and changes only who
// computes it, in tiles of 32 keys:
//   S: scores. A thread computes 3 heads x 4 keys of one row over 8 of the 32 four-dim pieces of the dot
//      product (pieces L = quarter + 4 i). The pieces are added in the reference tree order:
//      ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)) is the reference sum after the xor 16, 8, 4 stages;
//      the xor 2 and xor 1 stages are the same two shuffles. Every piece is the same fma chain.
//   M: for each (row, head) a warp takes the 32 scores of the tile (lane = key): prefix max (fmaxf is exact),
//      e = expf(m_prev - m_new), b = expf(score - m_new), the same expf arguments as the reference.
//   O: warp = row, lane = 4 dims (the reference layout): l = l * a + b and o = fma(b, v, o * a), key by key.
//      o * a is skipped when a == 1 (exact: x * 1 == x).
// The reference takes a = 0 while l == 0 and a = expf(m_prev - m_new) after that. With finite scores, l >= 1
// after the first key, and for the first key e = expf(-inf - s) = 0, so a == e for every key. If a score of
// the split is not finite, the whole split is computed again with the reference loop (dspark_block_attn_ref_body).
// -----------------------------------------------------------------------------
constexpr int kBaTile = 32;   // keys per tile
constexpr int kBaQs = 400;    // sQ row stride in floats (3 x 128 + 16: rows alternate between the bank halves)
constexpr int kBaKs = 132;    // sK key stride in floats (keys 4 apart fall in different bank halves)
constexpr int kBaSmemFloats = 8 * kBaQs + kBaTile * kBaKs + kBaTile * 128 + 24 * kBaTile;  // 12288 = 48 KiB
constexpr size_t kBaSmemBytes = static_cast<size_t>(kBaSmemFloats) * sizeof(float);

// The reference loop of dspark_block_attn_split_kernel (G = 3) on caller smem; used only after a non-finite score.
template <bool IS_LOCAL>
__device__ __noinline__ void dspark_block_attn_ref_body(
    const __nv_bfloat16* __restrict__ q_bf16, const __nv_bfloat16* __restrict__ blk_k,
    const __nv_bfloat16* __restrict__ blk_v, const void* __restrict__ ctx_kv_base,
    const int32_t* __restrict__ block_table, float* __restrict__ part_o, float2* __restrict__ part_ml,
    float (*sm_k)[128], float (*sm_v)[128],
    int eff_ctx_start, int ctx_lo, int ctx_len, int k_lo, int k_hi, int block_size, int local_idx, int window,
    int heads, int kv_heads, int kvh, int split) {
    constexpr int G = 3;
    constexpr int kTileK = 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool valid_q = (warp < block_size);
    const float attn_scale = rsqrtf(128.0f);
    float qv[G][4];
    float m_w[G];
    float l_w[G];
    float o_w[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
        o_w[g][0] = o_w[g][1] = o_w[g][2] = o_w[g][3] = 0.0f;
        if (valid_q) {
            const int h = kvh * G + g;
            const __nv_bfloat16* qp = q_bf16 + (static_cast<size_t>(warp) * heads + h) * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) qv[g][i] = bf_f(__ldg(qp + lane * 4 + i)) * attn_scale;
        }
    }
    const int g_idx = lane >> 3;
    const int kv_width = kv_heads * 128;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 144ULL;
    const size_t blk_bytes = static_cast<size_t>(kDsparkBlockTokens) * tok_bytes;
    const size_t k_sc_off = static_cast<size_t>(kv_heads) * 64ULL;
    const size_t v_c_off = static_cast<size_t>(kv_heads) * 72ULL;
    const size_t v_sc_off = static_cast<size_t>(kv_heads) * 136ULL;
    for (int kt = k_lo; kt < k_hi; kt += kTileK) {
        for (int t = warp; t < kTileK; t += 8) {
            const int ki = kt + t;
            if (ki < k_hi) {
                if (ki >= ctx_len) {
                    const int bi = ki - ctx_len;
                    const __nv_bfloat16* kp = blk_k + (static_cast<size_t>(bi) * kv_heads + kvh) * 128 + lane * 4;
                    const __nv_bfloat16* vp = blk_v + (static_cast<size_t>(bi) * kv_heads + kvh) * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sm_k[t][lane * 4 + i] = bf_f(__ldg(kp + i));
                        sm_v[t][lane * 4 + i] = bf_f(__ldg(vp + i));
                    }
                } else if constexpr (IS_LOCAL) {
                    const int kp_pos = ctx_lo + ki;
                    const int slot = kp_pos % window;
                    const auto* ring = static_cast<const __nv_bfloat16*>(ctx_kv_base);
                    const size_t base = (static_cast<size_t>(local_idx) * window + slot) * (2ULL * kv_width);
                    const __nv_bfloat16* kp = ring + base + kvh * 128 + lane * 4;
                    const __nv_bfloat16* vp = ring + base + kv_width + kvh * 128 + lane * 4;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sm_k[t][lane * 4 + i] = bf_f(__ldg(kp + i));
                        sm_v[t][lane * 4 + i] = bf_f(__ldg(vp + i));
                    }
                } else {
                    const int kp_pos = ctx_lo + ki;
                    const int rel_kp = kp_pos - eff_ctx_start;
                    const int blk_idx = rel_kp >> 4;
                    const int tok_in_blk = rel_kp & 15;
                    const int32_t phys_blk = __ldg(block_table + blk_idx);
                    const auto* slab = static_cast<const uint8_t*>(ctx_kv_base);
                    const uint8_t* tok_ptr = slab + static_cast<size_t>(phys_blk) * blk_bytes +
                                             static_cast<size_t>(tok_in_blk) * tok_bytes;
                    const float k_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + k_sc_off) + kvh * 4 + g_idx));
                    const uint16_t k_pk = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + kvh * 64 + lane * 2));
                    sm_k[t][lane * 4 + 0] = static_cast<float>(static_cast<int>(k_pk & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 1] = static_cast<float>(static_cast<int>((k_pk >> 4) & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 2] = static_cast<float>(static_cast<int>((k_pk >> 8) & 0x0fu) - 8) * k_sc;
                    sm_k[t][lane * 4 + 3] = static_cast<float>(static_cast<int>((k_pk >> 12) & 0x0fu) - 8) * k_sc;
                    const float v_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + v_sc_off) + kvh * 4 + g_idx));
                    const uint16_t v_pk = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + v_c_off + kvh * 64 + lane * 2));
                    sm_v[t][lane * 4 + 0] = static_cast<float>(static_cast<int>(v_pk & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 1] = static_cast<float>(static_cast<int>((v_pk >> 4) & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 2] = static_cast<float>(static_cast<int>((v_pk >> 8) & 0x0fu) - 8) * v_sc;
                    sm_v[t][lane * 4 + 3] = static_cast<float>(static_cast<int>((v_pk >> 12) & 0x0fu) - 8) * v_sc;
                }
            }
        }
        __syncthreads();
        if (valid_q) {
            const int t_max = min(kTileK, k_hi - kt);
            for (int t = 0; t < t_max; ++t) {
                const float4 kv4 = *reinterpret_cast<const float4*>(&sm_k[t][lane * 4]);
                const float4 vv4 = *reinterpret_cast<const float4*>(&sm_v[t][lane * 4]);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float dot = __fmaf_rn(qv[g][0], kv4.x,
                                                __fmaf_rn(qv[g][1], kv4.y,
                                                          __fmaf_rn(qv[g][2], kv4.z, qv[g][3] * kv4.w)));
                    const float score = warp_sum(dot);
                    const float m_new = fmaxf(m_w[g], score);
                    const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
                    const float b = expf(score - m_new);
                    l_w[g] = l_w[g] * a + b;
                    m_w[g] = m_new;
                    o_w[g][0] = __fmaf_rn(b, vv4.x, o_w[g][0] * a);
                    o_w[g][1] = __fmaf_rn(b, vv4.y, o_w[g][1] * a);
                    o_w[g][2] = __fmaf_rn(b, vv4.z, o_w[g][2] * a);
                    o_w[g][3] = __fmaf_rn(b, vv4.w, o_w[g][3] * a);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int h = kvh * G + g;
            const size_t idx = (static_cast<size_t>(warp) * heads + h) * kAttnMaxSplits + split;
            if (lane == 0) part_ml[idx] = make_float2(m_w[g], l_w[g]);
            float* dst_o = part_o + idx * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst_o[lane * 4 + i] = o_w[g][i];
        }
    }
}

// 4 bf16 in a uint2 -> 4 floats (bf_f is a 16-bit shift, exact)
__device__ __forceinline__ float4 ba_bf16x4(uint32_t lo, uint32_t hi) {
    return make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                       __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
}

template <bool IS_LOCAL>
__global__ void __launch_bounds__(256, 2) dspark_block_attn_fast_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ blk_k,
    const __nv_bfloat16* __restrict__ blk_v,
    const void* __restrict__ ctx_kv_base,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int ctx_start, int pos0, int block_size, int local_idx, int window,
    int heads, int kv_heads, int num_splits,
    const DecodeStepMeta* __restrict__ d_meta) {
    extern __shared__ __align__(16) float ba_sm[];
    float* sQ = ba_sm;                     // [8][kBaQs]   q * attn_scale, rows >= block_size are 0
    float* sK = sQ + 8 * kBaQs;            // [kBaTile][kBaKs]
    float* sV = sK + kBaTile * kBaKs;      // [kBaTile][128]
    float* sS = sV + kBaTile * 128;        // [24 (row, head)][kBaTile] scores
    float* sAB = sK;                       // [8 rows][kBaTile][8] (a0 b0 a1 b1 a2 b2 - -), written after S

    const int eff_ctx_start = d_meta ? d_meta->seq_len : ctx_start;
    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int ctx_lo = max(eff_ctx_start, IS_LOCAL ? max(0, eff_pos0 - window) : 0);
    const int ctx_len = max(0, eff_pos0 - ctx_lo);
    const int total_keys = ctx_len + block_size;
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_lo = split * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    const float attn_scale = rsqrtf(128.0f);
    for (int i = tid; i < 8 * 384; i += 256) {
        const int r = i / 384;
        const int rem = i - r * 384;
        float v = 0.0f;
        if (r < block_size) {
            v = bf_f(__ldg(q_bf16 + (static_cast<size_t>(r) * heads + kvh * 3 + (rem >> 7)) * 128 + (rem & 127))) *
                attn_scale;
        }
        sQ[r * kBaQs + rem] = v;
    }

    const int kv_width = kv_heads * 128;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * 144ULL;
    const size_t blk_bytes = static_cast<size_t>(kDsparkBlockTokens) * tok_bytes;
    const size_t k_sc_off = static_cast<size_t>(kv_heads) * 64ULL;
    const size_t v_c_off = static_cast<size_t>(kv_heads) * 72ULL;
    const size_t v_sc_off = static_cast<size_t>(kv_heads) * 136ULL;

    // Tile load: thread = (key = tid / 8, piece = tid % 8); pieces 0..3 = K dims 32p..32p+31, 4..7 = V.
    const int ld_key = tid >> 3;
    const bool ld_v = (tid & 4) != 0;
    const int ld_part = tid & 3;
    uint4 raw[4];
    uint32_t raw_sc = 0;
    int raw_kind = 0;  // 0 none, 1 bf16, 2 q4 + fp16 scale
    auto issue = [&](int kt) {
        const int ki = kt + ld_key;
        raw_kind = 0;
        if (ki >= k_hi) return;
        if (ki >= ctx_len) {
            const int bi = ki - ctx_len;
            const uint4* src = reinterpret_cast<const uint4*>(
                (ld_v ? blk_v : blk_k) + (static_cast<size_t>(bi) * kv_heads + kvh) * 128 + ld_part * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) raw[i] = __ldg(src + i);
            raw_kind = 1;
        } else if constexpr (IS_LOCAL) {
            const int slot = (ctx_lo + ki) % window;
            const auto* ring = static_cast<const __nv_bfloat16*>(ctx_kv_base);
            const size_t base = (static_cast<size_t>(local_idx) * window + slot) * (2ULL * kv_width);
            const uint4* src = reinterpret_cast<const uint4*>(ring + base + (ld_v ? kv_width : 0) + kvh * 128 + ld_part * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) raw[i] = __ldg(src + i);
            raw_kind = 1;
        } else {
            const int rel_kp = ctx_lo + ki - eff_ctx_start;
            const int32_t phys_blk = __ldg(block_table + (rel_kp >> 4));
            const uint8_t* tok_ptr = static_cast<const uint8_t*>(ctx_kv_base) + static_cast<size_t>(phys_blk) * blk_bytes +
                                     static_cast<size_t>(rel_kp & 15) * tok_bytes;
            raw[0] = __ldg(reinterpret_cast<const uint4*>(tok_ptr + (ld_v ? v_c_off : 0) + kvh * 64 + ld_part * 16));
            raw_sc = __ldg(reinterpret_cast<const unsigned short*>(tok_ptr + (ld_v ? v_sc_off : k_sc_off)) + kvh * 4 + ld_part);
            raw_kind = 2;
        }
    };
    auto commit = [&]() {
        if (raw_kind == 0) return;
        float* dst = (ld_v ? (sV + ld_key * 128) : (sK + ld_key * kBaKs)) + ld_part * 32;
        if (raw_kind == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<float4*>(dst + 8 * i) = ba_bf16x4(raw[i].x, raw[i].y);
                *reinterpret_cast<float4*>(dst + 8 * i + 4) = ba_bf16x4(raw[i].z, raw[i].w);
            }
        } else {
            const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(raw_sc)));
            const uint32_t w[4] = {raw[0].x, raw[0].y, raw[0].z, raw[0].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // byte b of the piece: low nibble = dim 2b, high nibble = dim 2b + 1
                float4 f0, f1;
                f0.x = static_cast<float>(static_cast<int>(w[i] & 0x0fu) - 8) * sc;
                f0.y = static_cast<float>(static_cast<int>((w[i] >> 4) & 0x0fu) - 8) * sc;
                f0.z = static_cast<float>(static_cast<int>((w[i] >> 8) & 0x0fu) - 8) * sc;
                f0.w = static_cast<float>(static_cast<int>((w[i] >> 12) & 0x0fu) - 8) * sc;
                f1.x = static_cast<float>(static_cast<int>((w[i] >> 16) & 0x0fu) - 8) * sc;
                f1.y = static_cast<float>(static_cast<int>((w[i] >> 20) & 0x0fu) - 8) * sc;
                f1.z = static_cast<float>(static_cast<int>((w[i] >> 24) & 0x0fu) - 8) * sc;
                f1.w = static_cast<float>(static_cast<int>((w[i] >> 28) & 0x0fu) - 8) * sc;
                *reinterpret_cast<float4*>(dst + 8 * i) = f0;
                *reinterpret_cast<float4*>(dst + 8 * i + 4) = f1;
            }
        }
    };

    // Phase S map: warp = (row half, 8 keys), lane = (quarter, row, 4-key group)
    const int s_qd = lane & 3;
    const int s_row = (warp & 1) * 4 + ((lane >> 2) & 3);
    const int s_key0 = (warp >> 1) * 8 + (lane >> 4) * 4;
    const float* s_q = sQ + s_row * kBaQs + 4 * s_qd;
    const float* s_k = sK + s_key0 * kBaKs + 4 * s_qd;

    // Phase M state: pairs p = warp + 8 j (row = p / 3, head = p % 3), lane = key
    float m_run[3] = {-INFINITY, -INFINITY, -INFINITY};
    // Phase O state: row = warp, dims 4 lane .. 4 lane + 3
    float l_run[3] = {0.0f, 0.0f, 0.0f};
    float o_acc[3][4];
#pragma unroll
    for (int g = 0; g < 3; ++g) o_acc[g][0] = o_acc[g][1] = o_acc[g][2] = o_acc[g][3] = 0.0f;

    issue(k_lo);
    for (int kt = k_lo; kt < k_hi; kt += kBaTile) {
        const int t_max = min(kBaTile, k_hi - kt);
        commit();
        __syncthreads();
        if (kt + kBaTile < k_hi) issue(kt + kBaTile);

        // ---- S ----
        {
            float x[3][4];
            float y[3][4];
            auto piece = [&](int i, float (&p)[3][4]) {
                const int d = 16 * i;  // dims 4 (quarter + 4 i)
                float4 qv[3];
#pragma unroll
                for (int g = 0; g < 3; ++g) qv[g] = *reinterpret_cast<const float4*>(s_q + g * 128 + d);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float4 kv = *reinterpret_cast<const float4*>(s_k + c * kBaKs + d);
#pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        p[g][c] = __fmaf_rn(qv[g].x, kv.x, __fmaf_rn(qv[g].y, kv.y, __fmaf_rn(qv[g].z, kv.z, qv[g].w * kv.w)));
                    }
                }
            };
            auto pair_add = [&](int i0, int i1, float (&r)[3][4]) {
                float a[3][4], b[3][4];
                piece(i0, a);
                piece(i1, b);
#pragma unroll
                for (int g = 0; g < 3; ++g)
#pragma unroll
                    for (int c = 0; c < 4; ++c) r[g][c] = a[g][c] + b[g][c];
            };
            float t[3][4];
            pair_add(0, 4, x);
            pair_add(2, 6, t);
#pragma unroll
            for (int g = 0; g < 3; ++g)
#pragma unroll
                for (int c = 0; c < 4; ++c) x[g][c] = x[g][c] + t[g][c];
            pair_add(1, 5, y);
            pair_add(3, 7, t);
#pragma unroll
            for (int g = 0; g < 3; ++g)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    y[g][c] = y[g][c] + t[g][c];
                    float v = x[g][c] + y[g][c];
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    x[g][c] = v;
                }
#pragma unroll
            for (int g = 0; g < 3; ++g) {
                const float v = (s_qd == 0) ? x[g][0] : (s_qd == 1) ? x[g][1] : (s_qd == 2) ? x[g][2] : x[g][3];
                sS[(s_row * 3 + g) * kBaTile + s_key0 + s_qd] = v;
            }
        }
        __syncthreads();

        // ---- M ---- (the three (row, head) pairs of this warp are independent: interleaved for latency)
        bool bad = false;
        {
            const bool kv_ok = lane < t_max;
            float sc[3], mx[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                sc[j] = kv_ok ? sS[(warp + 8 * j) * kBaTile + lane] : -INFINITY;
                if (kv_ok && !isfinite(sc[j])) bad = true;
                mx[j] = sc[j];
            }
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float o[3];
#pragma unroll
                for (int j = 0; j < 3; ++j) o[j] = __shfl_up_sync(0xffffffffu, mx[j], off);
#pragma unroll
                for (int j = 0; j < 3; ++j)
                    if (lane >= off) mx[j] = fmaxf(mx[j], o[j]);
            }
            float m_new[3], m_prev[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) m_new[j] = fmaxf(m_run[j], mx[j]);
#pragma unroll
            for (int j = 0; j < 3; ++j) m_prev[j] = __shfl_up_sync(0xffffffffu, m_new[j], 1);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (lane == 0) m_prev[j] = m_run[j];
                const int p = warp + 8 * j;
                const int row = p / 3;
                const int g = p - row * 3;
                const float e = expf(m_prev[j] - m_new[j]);
                const float b = expf(sc[j] - m_new[j]);
                *reinterpret_cast<float2*>(sAB + (row * kBaTile + lane) * 8 + 2 * g) = make_float2(e, b);
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) m_run[j] = __shfl_sync(0xffffffffu, m_new[j], 31);
        }
        if (__syncthreads_or(bad)) {
            dspark_block_attn_ref_body<IS_LOCAL>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                reinterpret_cast<float (*)[128]>(sK), reinterpret_cast<float (*)[128]>(sV),
                eff_ctx_start, ctx_lo, ctx_len, k_lo, k_hi, block_size, local_idx, window, heads, kv_heads, kvh, split);
            return;
        }

        // ---- O ---- (keys in groups of 4: loads first; when all 12 a are 1, o * a == o is skipped)
        if (warp < block_size) {
            const float* ab = sAB + warp * kBaTile * 8;
            const float* vp = sV + lane * 4;
            auto step = [&](const float4& vv, const float4& ab01, const float2& ab2, bool ones) {
                const float av[3] = {ab01.x, ab01.z, ab2.x};
                const float bv[3] = {ab01.y, ab01.w, ab2.y};
#pragma unroll
                for (int g = 0; g < 3; ++g) {
                    const float a = av[g];
                    const float b = bv[g];
                    l_run[g] = l_run[g] * a + b;
                    if (ones) {
                        o_acc[g][0] = __fmaf_rn(b, vv.x, o_acc[g][0]);
                        o_acc[g][1] = __fmaf_rn(b, vv.y, o_acc[g][1]);
                        o_acc[g][2] = __fmaf_rn(b, vv.z, o_acc[g][2]);
                        o_acc[g][3] = __fmaf_rn(b, vv.w, o_acc[g][3]);
                    } else {
                        o_acc[g][0] = __fmaf_rn(b, vv.x, o_acc[g][0] * a);
                        o_acc[g][1] = __fmaf_rn(b, vv.y, o_acc[g][1] * a);
                        o_acc[g][2] = __fmaf_rn(b, vv.z, o_acc[g][2] * a);
                        o_acc[g][3] = __fmaf_rn(b, vv.w, o_acc[g][3] * a);
                    }
                }
            };
            int t = 0;
            for (; t + 4 <= t_max; t += 4) {
                float4 vv[4], ab01[4];
                float2 ab2[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    vv[u] = *reinterpret_cast<const float4*>(vp + (t + u) * 128);
                    ab01[u] = *reinterpret_cast<const float4*>(ab + (t + u) * 8);
                    ab2[u] = *reinterpret_cast<const float2*>(ab + (t + u) * 8 + 4);
                }
                bool ones = true;
#pragma unroll
                for (int u = 0; u < 4; ++u) ones = ones && ab01[u].x == 1.0f && ab01[u].z == 1.0f && ab2[u].x == 1.0f;
                if (ones) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) step(vv[u], ab01[u], ab2[u], true);
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) step(vv[u], ab01[u], ab2[u], false);
                }
            }
            for (; t < t_max; ++t) {
                step(*reinterpret_cast<const float4*>(vp + t * 128), *reinterpret_cast<const float4*>(ab + t * 8),
                     *reinterpret_cast<const float2*>(ab + t * 8 + 4), false);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int p = warp + 8 * j;
        const int row = p / 3;
        if (row < block_size && lane == 0) {
            const size_t idx = (static_cast<size_t>(row) * heads + kvh * 3 + (p - row * 3)) * kAttnMaxSplits + split;
            reinterpret_cast<float*>(part_ml)[2 * idx] = m_run[j];
        }
    }
    if (warp < block_size) {
#pragma unroll
        for (int g = 0; g < 3; ++g) {
            const size_t idx = (static_cast<size_t>(warp) * heads + kvh * 3 + g) * kAttnMaxSplits + split;
            if (lane == 0) reinterpret_cast<float*>(part_ml)[2 * idx + 1] = l_run[g];
            *reinterpret_cast<float4*>(part_o + idx * 128 + lane * 4) =
                make_float4(o_acc[g][0], o_acc[g][1], o_acc[g][2], o_acc[g][3]);
        }
    }
}

// =============================================================================
// 5. DSpark Init Helpers & Markov Head Kernels
// =============================================================================
__global__ void dspark_dequant_q6_rows_kernel(
    const uint8_t* __restrict__ lo4,
    const uint8_t* __restrict__ hi2,
    const __half* __restrict__ sc,
    __nv_bfloat16* __restrict__ out_bf16,
    int row_start, int num_rows, int K) {
    const int r = static_cast<int>(blockIdx.y);
    const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= num_rows || k >= K) return;
    const size_t gr = static_cast<size_t>(row_start + r);
    const int grp = k >> 5;
    const float s = __half2float(sc[gr * (K >> 5) + grp]);
    const uint8_t lb = lo4[gr * (K >> 1) + (k >> 1)];
    const uint32_t l4 = (k & 1) ? ((lb >> 4) & 0xfu) : (lb & 0xfu);
    const uint8_t hb = hi2[gr * (K >> 2) + (k >> 2)];
    const uint32_t h2 = (hb >> (2 * (k & 3))) & 0x3u;
    const int q = static_cast<int>(l4 | (h2 << 4)) - 32;
    out_bf16[static_cast<size_t>(r) * K + k] = to_bf(static_cast<float>(q) * s);
}

__global__ void dspark_dequant_q8_rows_kernel(
    const int8_t* __restrict__ codes,
    const __half* __restrict__ sc,
    __nv_bfloat16* __restrict__ out_bf16,
    int row_start, int num_rows, int K) {
    const int r = static_cast<int>(blockIdx.y);
    const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= num_rows || k >= K) return;
    const size_t gr = static_cast<size_t>(row_start + r);
    const int grp = k >> 5;
    const float s = __half2float(sc[gr * (K >> 5) + grp]);
    const float v = static_cast<float>(codes[gr * K + k]) * s;
    out_bf16[static_cast<size_t>(r) * K + k] = to_bf(v);
}

__global__ void __launch_bounds__(256) dspark_quant_fp32_to_q8_rows_kernel(
    const float* __restrict__ in_fp32,
    int8_t* __restrict__ out_codes,
    __half* __restrict__ out_sc,
    int row_start, int num_rows, int K) {
    // 1 warp = 1 group of 32 elements
    const int r = static_cast<int>(blockIdx.y);
    const int grp = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int ngrp = K >> 5;
    if (r >= num_rows || grp >= ngrp) return;

    const float v = in_fp32[static_cast<size_t>(r) * K + grp * 32 + lane];
    const float amax = warp_max(fabsf(v));
    const __half sc_h = __float2half_rn(amax / 127.0f);
    const float sc = __half2float(sc_h);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));

    const size_t gr = static_cast<size_t>(row_start + r);
    out_codes[gr * K + grp * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) out_sc[gr * ngrp + grp] = sc_h;
}

__global__ void dspark_transpose_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int rows, int cols) {
    const int r = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    out[static_cast<size_t>(c) * rows + r] = in[static_cast<size_t>(r) * cols + c];
}

__global__ void dspark_split_rnn_proj_q8_kernel(
    const int8_t* __restrict__ codes,
    const __half* __restrict__ sc,
    __nv_bfloat16* __restrict__ out_w_state,
    __nv_bfloat16* __restrict__ out_w_ctx,
    int out_rows, int two_r, int two_c) {
    const int r = static_cast<int>(blockIdx.y);
    const int k = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total_k = two_r + two_c;
    if (r >= out_rows || k >= total_k) return;
    const float s = __half2float(sc[static_cast<size_t>(r) * (total_k >> 5) + (k >> 5)]);
    const float val = static_cast<float>(codes[static_cast<size_t>(r) * total_k + k]) * s;
    if (k < two_r) {
        out_w_state[static_cast<size_t>(r) * two_r + k] = to_bf(val);
    } else {
        out_w_ctx[static_cast<size_t>(r) * two_c + (k - two_r)] = to_bf(val);
    }
}

__global__ void dspark_build_markov_ctx_inputs_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ f_rnn,
    __nv_bfloat16* __restrict__ out_concat,
    int n_spec, int C) {
    const int s = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s >= n_spec || c >= C) return;
    __nv_bfloat16* dst = out_concat + static_cast<size_t>(s) * (2 * C);
    dst[c] = hidden[static_cast<size_t>(s) * C + c];
    dst[C + c] = f_rnn[c];
}

__global__ void dspark_add_bias_bf16_to_fp32_kernel(
    float* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int rows, int cols) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    x[static_cast<size_t>(r) * cols + c] += bf_f(bias[c]);
}

__global__ void dspark_markov_w1_lookup_kernel(
    const int8_t* __restrict__ w1_codes,
    const __half* __restrict__ w1_sc,
    const __nv_bfloat16* __restrict__ w1_bf16,
    int32_t token_id, int vocab_size, int rank,
    __nv_bfloat16* __restrict__ out_vec,
    const int32_t* __restrict__ d_token_id) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= rank) return;
    const int32_t raw_id = d_token_id ? *d_token_id : token_id;
    const int tid = (raw_id >= 0 && raw_id < vocab_size) ? raw_id : 0;
    if (w1_bf16) {
        out_vec[c] = w1_bf16[static_cast<size_t>(tid) * rank + c];
    } else {
        const float s = __half2float(w1_sc[static_cast<size_t>(tid) * (rank >> 5) + (c >> 5)]);
        const float v = static_cast<float>(w1_codes[static_cast<size_t>(tid) * rank + c]) * s;
        out_vec[c] = to_bf(v);
    }
}

// Exact match to vLLM _markov_gate_kernel (ops/dspark.py):
// raw_total = ctx_step + raw_step (in FP32), then per-op bf16 rounding!
__global__ void dspark_markov_gate_kernel(
    const float* __restrict__ raw_step,
    const float* __restrict__ ctx_step,
    __nv_bfloat16* __restrict__ state_io,
    __nv_bfloat16* __restrict__ latent_out,
    int rank) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= rank) return;
    const float g_in = bf_round(__fadd_rn(ctx_step[c], raw_step[c]));
    const float c_in = bf_round(__fadd_rn(ctx_step[rank + c], raw_step[rank + c]));
    const float o_in = bf_round(__fadd_rn(ctx_step[2 * rank + c], raw_step[2 * rank + c]));
    const float st = bf_f(state_io[c]);

    const float gate = bf_round(__fdiv_rn(1.0f, 1.0f + expf(-g_in)));
    const float cand = bf_round(tanhf(c_in));
    const float keep = bf_round(gate * st);
    const float upd = bf_round(bf_round(1.0f - gate) * cand);
    state_io[c] = to_bf(keep + upd);
    latent_out[c] = to_bf(tanhf(o_in));
}

__global__ void dspark_add_softcap_fp32_kernel(
    const float* __restrict__ base_logits,
    const float* __restrict__ step_bias,
    const float* __restrict__ fold_bias,
    float* __restrict__ out_logits,
    int vocab, float softcap) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= vocab) return;
    const float a = bf_round(base_logits[i]);
    const float b = bf_round(step_bias[i] + fold_bias[i]);
    const float x = bf_round(a + b);
    out_logits[i] = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
}

__global__ void __launch_bounds__(256) dspark_markov_q8_block_top1_kernel(
    const __nv_bfloat16* __restrict__ latent,
    const int8_t* __restrict__ fold_codes,
    const __half* __restrict__ fold_sc,
    const float* __restrict__ base_logits,
    const float* __restrict__ fold_bias,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int vocab, int rank, float softcap) {
    extern __shared__ float sh_mem[];
    float* sx = sh_mem;  // [rank]
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        sx[i] = bf_f(__ldg(latent + i));
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..31 (32 rows per block!)
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;

    float row_score = -INFINITY;
    if (row < vocab) {
        const int num_groups = rank >> 5;
        const int8_t* r_codes = fold_codes + static_cast<size_t>(row) * rank;
        const __half* r_sc = fold_sc + static_cast<size_t>(row) * num_groups;
        float acc = 0.0f;
        for (int g = sub_lane; g < num_groups; g += W) {
            const float sc = __half2float(__ldg(r_sc + g));
            const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
            const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
            const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const float4* x4 = reinterpret_cast<const float4*>(sx + (g << 5));
            float loc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pk = w[i];
                const float4 xv = x4[i];
                loc = __fmaf_rn(static_cast<float>(static_cast<int8_t>(pk & 0xffu)), xv.x, loc);
                loc = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu)), xv.y, loc);
                loc = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu)), xv.z, loc);
                loc = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu)), xv.w, loc);
            }
            acc = __fmaf_rn(loc, sc, acc);
        }
#pragma unroll
        for (int off = W / 2; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(sub_mask, acc, off);
        }
        if (sub_lane == 0) {
            const float a = bf_round(__ldg(base_logits + row));
            const float b = bf_round(acc + __ldg(fold_bias + row));
            const float x = bf_round(a + b);
            row_score = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
        }
    }

    __shared__ float sh_v[32];
    __shared__ int32_t sh_i[32];
    if (sub_lane == 0) {
        sh_v[sub_in_blk] = row_score;
        sh_i[sub_in_blk] = row;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        float bv = sh_v[threadIdx.x];
        int32_t bi = sh_i[threadIdx.x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x == 0) {
            part_vals[blockIdx.x] = bv;
            part_ids[blockIdx.x] = bi;
        }
    }
}

__global__ void __launch_bounds__(256) dspark_markov_reduce_top1_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_id,
    int n_parts) {
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        const float v = __ldg(part_vals + i);
        const int32_t id = __ldg(part_ids + i);
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sh_v[lane] : -INFINITY;
        bi = (lane < 8) ? sh_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) *out_id = bi;
    }
}

__global__ void __launch_bounds__(256) dspark_markov_q8_pair_block_top1_kernel(
    const __nv_bfloat16* __restrict__ latentA,
    const __nv_bfloat16* __restrict__ latentB,
    const int8_t* __restrict__ fold_codes,
    const __half* __restrict__ fold_sc,
    const float* __restrict__ base_logitsA,
    const float* __restrict__ base_logitsB,
    const float* __restrict__ fold_bias,
    float* __restrict__ part_valsA,
    int32_t* __restrict__ part_idsA,
    float* __restrict__ part_valsB,
    int32_t* __restrict__ part_idsB,
    int vocab, int rank, float softcap) {
    extern __shared__ float sh_mem[];
    float* sxA = sh_mem;         // [rank]
    float* sxB = sh_mem + rank;  // [rank]
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        sxA[i] = bf_f(__ldg(latentA + i));
        sxB[i] = bf_f(__ldg(latentB + i));
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..31 (32 rows per block!)
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;

    float row_scoreA = -INFINITY;
    float row_scoreB = -INFINITY;
    if (row < vocab) {
        const int num_groups = rank >> 5;
        const int8_t* r_codes = fold_codes + static_cast<size_t>(row) * rank;
        const __half* r_sc = fold_sc + static_cast<size_t>(row) * num_groups;
        float accA = 0.0f;
        float accB = 0.0f;
        for (int g = sub_lane; g < num_groups; g += W) {
            const float sc = __half2float(__ldg(r_sc + g));
            const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
            const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
            const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const float4* x4A = reinterpret_cast<const float4*>(sxA + (g << 5));
            const float4* x4B = reinterpret_cast<const float4*>(sxB + (g << 5));
            float locA = 0.0f;
            float locB = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pk = w[i];
                const float c_0 = static_cast<float>(static_cast<int8_t>(pk & 0xffu));
                const float c_1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu));
                const float c_2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu));
                const float c_3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu));
                const float4 xvA = x4A[i];
                const float4 xvB = x4B[i];
                locA = __fmaf_rn(c_0, xvA.x, locA);
                locA = __fmaf_rn(c_1, xvA.y, locA);
                locA = __fmaf_rn(c_2, xvA.z, locA);
                locA = __fmaf_rn(c_3, xvA.w, locA);
                locB = __fmaf_rn(c_0, xvB.x, locB);
                locB = __fmaf_rn(c_1, xvB.y, locB);
                locB = __fmaf_rn(c_2, xvB.z, locB);
                locB = __fmaf_rn(c_3, xvB.w, locB);
            }
            accA = __fmaf_rn(locA, sc, accA);
            accB = __fmaf_rn(locB, sc, accB);
        }
#pragma unroll
        for (int off = W / 2; off > 0; off >>= 1) {
            accA += __shfl_xor_sync(sub_mask, accA, off);
            accB += __shfl_xor_sync(sub_mask, accB, off);
        }
        if (sub_lane == 0) {
            const float fb = __ldg(fold_bias + row);
            const float aA = bf_round(__ldg(base_logitsA + row));
            const float bA = bf_round(accA + fb);
            const float xA = bf_round(aA + bA);
            row_scoreA = (softcap > 0.0f) ? (softcap * tanhf(xA / softcap)) : xA;

            const float aB = bf_round(__ldg(base_logitsB + row));
            const float bB = bf_round(accB + fb);
            const float xB = bf_round(aB + bB);
            row_scoreB = (softcap > 0.0f) ? (softcap * tanhf(xB / softcap)) : xB;
        }
    }

    __shared__ float sh_vA[32];
    __shared__ int32_t sh_iA[32];
    __shared__ float sh_vB[32];
    __shared__ int32_t sh_iB[32];
    if (sub_lane == 0) {
        sh_vA[sub_in_blk] = row_scoreA;
        sh_iA[sub_in_blk] = row;
        sh_vB[sub_in_blk] = row_scoreB;
        sh_iB[sub_in_blk] = row;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        float bvA = sh_vA[threadIdx.x];
        int32_t biA = sh_iA[threadIdx.x];
        float bvB = sh_vB[threadIdx.x];
        int32_t biB = sh_iB[threadIdx.x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ovA = __shfl_xor_sync(0xffffffffu, bvA, off);
            const int32_t oiA = __shfl_xor_sync(0xffffffffu, biA, off);
            if (ovA > bvA || (ovA == bvA && oiA < biA)) {
                bvA = ovA;
                biA = oiA;
            }
            const float ovB = __shfl_xor_sync(0xffffffffu, bvB, off);
            const int32_t oiB = __shfl_xor_sync(0xffffffffu, biB, off);
            if (ovB > bvB || (ovB == bvB && oiB < biB)) {
                bvB = ovB;
                biB = oiB;
            }
        }
        if (threadIdx.x == 0) {
            part_valsA[blockIdx.x] = bvA;
            part_idsA[blockIdx.x] = biA;
            part_valsB[blockIdx.x] = bvB;
            part_idsB[blockIdx.x] = biB;
        }
    }
}

// int8 -> float. FAST: 2^23 + (c + 128) - (2^23 + 128) == c exactly (PRMT + FADD instead of the 1/8-rate I2F).
template <bool FAST>
__device__ __forceinline__ float mk_i8f(uint32_t pk, int byte) {
    if constexpr (FAST) {
        return __uint_as_float(__byte_perm(pk ^ 0x80808080u, 0x4b000000u, 0x7640u | static_cast<uint32_t>(byte))) - 8388736.0f;
    } else {
        return static_cast<float>(static_cast<int8_t>((pk >> (8 * byte)) & 0xffu));
    }
}

// FAST = 1: the latent of group g sits at g * 36 floats in smem (the 8 lanes of a row read 8 different groups;
// with a 32-float stride all 8 float4 reads hit the same 4 banks). Same values, same fma order: same bits.
template <int N_STREAMS, bool FAST>
__global__ void __launch_bounds__(256) dspark_markov_q8_multi_block_top1_kernel(
    const __nv_bfloat16* __restrict__ latent0,
    const __nv_bfloat16* __restrict__ latent1,
    const __nv_bfloat16* __restrict__ latent2,
    const __nv_bfloat16* __restrict__ latent3,
    const int8_t* __restrict__ fold_codes,
    const __half* __restrict__ fold_sc,
    const float* __restrict__ base_logits0,
    const float* __restrict__ base_logits1,
    const float* __restrict__ base_logits2,
    const float* __restrict__ base_logits3,
    const float* __restrict__ fold_bias,
    float* __restrict__ part_vals0,
    int32_t* __restrict__ part_ids0,
    float* __restrict__ part_vals1,
    int32_t* __restrict__ part_ids1,
    float* __restrict__ part_vals2,
    int32_t* __restrict__ part_ids2,
    float* __restrict__ part_vals3,
    int32_t* __restrict__ part_ids3,
    int vocab, int rank, float softcap) {
    extern __shared__ float sh_mem[];
    const __nv_bfloat16* lat_ptrs[4] = {latent0, latent1, latent2, latent3};
    const float* base_ptrs[4] = {base_logits0, base_logits1, base_logits2, base_logits3};
    float* pval_ptrs[4] = {part_vals0, part_vals1, part_vals2, part_vals3};
    int32_t* pid_ptrs[4] = {part_ids0, part_ids1, part_ids2, part_ids3};

    const int s_stride = FAST ? (rank >> 5) * 36 : rank;
#pragma unroll
    for (int s = 0; s < N_STREAMS; ++s) {
        float* sxs = sh_mem + s * s_stride;
        const __nv_bfloat16* lp = lat_ptrs[s];
        for (int i = threadIdx.x; i < rank; i += blockDim.x) {
            sxs[FAST ? ((i >> 5) * 36 + (i & 31)) : i] = bf_f(__ldg(lp + i));
        }
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..31 (32 rows per block!)
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;

    float row_score[N_STREAMS];
#pragma unroll
    for (int s = 0; s < N_STREAMS; ++s) row_score[s] = -INFINITY;

    if (row < vocab) {
        const int num_groups = rank >> 5;
        const int8_t* r_codes = fold_codes + static_cast<size_t>(row) * rank;
        const __half* r_sc = fold_sc + static_cast<size_t>(row) * num_groups;
        float acc[N_STREAMS];
#pragma unroll
        for (int s = 0; s < N_STREAMS; ++s) acc[s] = 0.0f;

        for (int g = sub_lane; g < num_groups; g += W) {
            const float sc = __half2float(__ldg(r_sc + g));
            const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
            const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
            const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            float loc[N_STREAMS];
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) loc[s] = 0.0f;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pk = w[i];
                const float c_0 = mk_i8f<FAST>(pk, 0);
                const float c_1 = mk_i8f<FAST>(pk, 1);
                const float c_2 = mk_i8f<FAST>(pk, 2);
                const float c_3 = mk_i8f<FAST>(pk, 3);
#pragma unroll
                for (int s = 0; s < N_STREAMS; ++s) {
                    const float4 xv = reinterpret_cast<const float4*>(sh_mem + s * s_stride + g * (FAST ? 36 : 32))[i];
                    loc[s] = __fmaf_rn(c_0, xv.x, loc[s]);
                    loc[s] = __fmaf_rn(c_1, xv.y, loc[s]);
                    loc[s] = __fmaf_rn(c_2, xv.z, loc[s]);
                    loc[s] = __fmaf_rn(c_3, xv.w, loc[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) acc[s] = __fmaf_rn(loc[s], sc, acc[s]);
        }
#pragma unroll
        for (int off = W / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) {
                acc[s] += __shfl_xor_sync(sub_mask, acc[s], off);
            }
        }
        if (sub_lane == 0) {
            const float fb = __ldg(fold_bias + row);
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) {
                const float a = bf_round(__ldg(base_ptrs[s] + row));
                const float b = bf_round(acc[s] + fb);
                const float x = bf_round(a + b);
                row_score[s] = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
            }
        }
    }

    __shared__ float sh_v[N_STREAMS][32];
    __shared__ int32_t sh_i[N_STREAMS][32];
    if (sub_lane == 0) {
#pragma unroll
        for (int s = 0; s < N_STREAMS; ++s) {
            sh_v[s][sub_in_blk] = row_score[s];
            sh_i[s][sub_in_blk] = row;
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
#pragma unroll
        for (int s = 0; s < N_STREAMS; ++s) {
            float bv = sh_v[s][threadIdx.x];
            int32_t bi = sh_i[s][threadIdx.x];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (threadIdx.x == 0) {
                pval_ptrs[s][blockIdx.x] = bv;
                pid_ptrs[s][blockIdx.x] = bi;
            }
        }
    }
}

// Persistent form of dspark_markov_q8_multi_block_top1_kernel<N, true> for rank == 256 (one 32-code group per
// lane): a block fills the latents once and walks 32-row groups grp = blockIdx.x, + gridDim.x, ..., with the codes
// of the next group loaded while the current one is computed. Each group writes part_vals / part_ids[grp] with
// the same arithmetic and the same block reduction as the per-group kernel: same bits.
template <int N_STREAMS>
__global__ void __launch_bounds__(256) dspark_markov_q8_persist_top1_kernel(
    const __nv_bfloat16* __restrict__ latent0, const __nv_bfloat16* __restrict__ latent1,
    const __nv_bfloat16* __restrict__ latent2, const __nv_bfloat16* __restrict__ latent3,
    const int8_t* __restrict__ fold_codes, const __half* __restrict__ fold_sc,
    const float* __restrict__ base_logits0, const float* __restrict__ base_logits1,
    const float* __restrict__ base_logits2, const float* __restrict__ base_logits3,
    const float* __restrict__ fold_bias,
    float* __restrict__ part_vals0, int32_t* __restrict__ part_ids0,
    float* __restrict__ part_vals1, int32_t* __restrict__ part_ids1,
    float* __restrict__ part_vals2, int32_t* __restrict__ part_ids2,
    float* __restrict__ part_vals3, int32_t* __restrict__ part_ids3,
    int vocab, float softcap, int n_groups) {
    constexpr int kRank = 256;
    constexpr int kStride = (kRank >> 5) * 36;
    extern __shared__ float sh_mem[];
    const __nv_bfloat16* lat_ptrs[4] = {latent0, latent1, latent2, latent3};
    const float* base_ptrs[4] = {base_logits0, base_logits1, base_logits2, base_logits3};
    float* pval_ptrs[4] = {part_vals0, part_vals1, part_vals2, part_vals3};
    int32_t* pid_ptrs[4] = {part_ids0, part_ids1, part_ids2, part_ids3};

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int g = sub_lane;

    uint4 c0n = make_uint4(0, 0, 0, 0), c1n = make_uint4(0, 0, 0, 0);
    unsigned short scn = 0;
    float basen[N_STREAMS];
    float fbn = 0.0f;
    auto prefetch = [&](int grp) {
        const int row = grp * 32 + sub_in_blk;
        if (grp >= n_groups || row >= vocab) return;
        const int8_t* r_codes = fold_codes + static_cast<size_t>(row) * kRank;
        scn = __ldg(reinterpret_cast<const unsigned short*>(fold_sc + static_cast<size_t>(row) * (kRank >> 5) + g));
        c0n = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
        c1n = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
        if (sub_lane == 0) {
            fbn = __ldg(fold_bias + row);
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) basen[s] = __ldg(base_ptrs[s] + row);
        }
    };
    prefetch(static_cast<int>(blockIdx.x));
#pragma unroll
    for (int s = 0; s < N_STREAMS; ++s) {
        float* sxs = sh_mem + s * kStride;
        const __nv_bfloat16* lp = lat_ptrs[s];
        for (int i = threadIdx.x; i < kRank; i += blockDim.x) sxs[(i >> 5) * 36 + (i & 31)] = bf_f(__ldg(lp + i));
    }
    __shared__ float sh_v[N_STREAMS][32];
    __shared__ int32_t sh_i[N_STREAMS][32];
    __syncthreads();

    for (int grp = static_cast<int>(blockIdx.x); grp < n_groups; grp += static_cast<int>(gridDim.x)) {
        const uint4 c0 = c0n, c1 = c1n;
        const unsigned short sc_bits = scn;
        float base[N_STREAMS];
#pragma unroll
        for (int s = 0; s < N_STREAMS; ++s) base[s] = basen[s];
        const float fb = fbn;
        prefetch(grp + static_cast<int>(gridDim.x));

        const int row = grp * 32 + sub_in_blk;
        float row_score[N_STREAMS];
#pragma unroll
        for (int s = 0; s < N_STREAMS; ++s) row_score[s] = -INFINITY;
        if (row < vocab) {
            float acc[N_STREAMS];
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) acc[s] = 0.0f;
            const float sc = __half2float(__ushort_as_half(sc_bits));
            const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            float loc[N_STREAMS];
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) loc[s] = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pk = w[i];
                const float c_0 = mk_i8f<true>(pk, 0);
                const float c_1 = mk_i8f<true>(pk, 1);
                const float c_2 = mk_i8f<true>(pk, 2);
                const float c_3 = mk_i8f<true>(pk, 3);
#pragma unroll
                for (int s = 0; s < N_STREAMS; ++s) {
                    const float4 xv = reinterpret_cast<const float4*>(sh_mem + s * kStride + g * 36)[i];
                    loc[s] = __fmaf_rn(c_0, xv.x, loc[s]);
                    loc[s] = __fmaf_rn(c_1, xv.y, loc[s]);
                    loc[s] = __fmaf_rn(c_2, xv.z, loc[s]);
                    loc[s] = __fmaf_rn(c_3, xv.w, loc[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) acc[s] = __fmaf_rn(loc[s], sc, acc[s]);
#pragma unroll
            for (int off = W / 2; off > 0; off >>= 1) {
#pragma unroll
                for (int s = 0; s < N_STREAMS; ++s) acc[s] += __shfl_xor_sync(sub_mask, acc[s], off);
            }
            if (sub_lane == 0) {
#pragma unroll
                for (int s = 0; s < N_STREAMS; ++s) {
                    const float a = bf_round(base[s]);
                    const float b = bf_round(acc[s] + fb);
                    const float x = bf_round(a + b);
                    row_score[s] = (softcap > 0.0f) ? (softcap * tanhf(x / softcap)) : x;
                }
            }
        }
        if (sub_lane == 0) {
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) {
                sh_v[s][sub_in_blk] = row_score[s];
                sh_i[s][sub_in_blk] = row;
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) {
#pragma unroll
            for (int s = 0; s < N_STREAMS; ++s) {
                float bv = sh_v[s][threadIdx.x];
                int32_t bi = sh_i[s][threadIdx.x];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (threadIdx.x == 0) {
                    pval_ptrs[s][grp] = bv;
                    pid_ptrs[s][grp] = bi;
                }
            }
        }
        __syncthreads();
    }
}

// dspark_markov_reduce_top1_kernel for up to 4 streams in one launch (block s = stream s, same code).
struct MarkovReduceArgs {
    const float* vals[4];
    const int32_t* ids[4];
    int32_t* out[4];
};
__global__ void __launch_bounds__(256) dspark_markov_reduce_top1_multi_kernel(MarkovReduceArgs args, int n_parts) {
    const float* __restrict__ part_vals = args.vals[blockIdx.x];
    const int32_t* __restrict__ part_ids = args.ids[blockIdx.x];
    int32_t* __restrict__ out_id = args.out[blockIdx.x];
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) {
        const float v = __ldg(part_vals + i);
        const int32_t id = __ldg(part_ids + i);
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sh_v[warp] = bv;
        sh_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sh_v[lane] : -INFINITY;
        bi = (lane < 8) ? sh_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) *out_id = bi;
    }
}

}  // namespace

// =============================================================================
// Host Launch Wrappers
// =============================================================================
void launch_swa_backup_slots(
    const uint8_t* swa_rings_vram, uint8_t* backup_buf,
    int pos0, int count, int num_local_visits, int window, int kv_heads, cudaStream_t stream, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (count <= 0) return;
    const int tok_bytes = kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208);
    dim3 grid(static_cast<unsigned>(count), static_cast<unsigned>(num_local_visits));
    swa_backup_slots_kernel<<<grid, 256, 0, stream>>>(swa_rings_vram, backup_buf, pos0, count, num_local_visits, window, tok_bytes, d_meta);
}

void launch_swa_restore_slots(
    const uint8_t* backup_buf, uint8_t* swa_rings_vram,
    int pos0, int accepted, int count, int num_local_visits, int window, int kv_heads, cudaStream_t stream, int kv_is_k4v4) {
    if (accepted >= count) return;
    const int tok_bytes = kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208);
    dim3 grid(static_cast<unsigned>(count - accepted), static_cast<unsigned>(num_local_visits));
    swa_restore_slots_kernel<<<grid, 256, 0, stream>>>(backup_buf, swa_rings_vram, pos0, accepted, count, num_local_visits, window, tok_bytes);
}

void launch_sconv_rewind_from_history(
    float* conv_state_vram, const float* conv_backup_vram, const __nv_bfloat16* saved_x,
    int accepted, int max_count, int num_visits, int C, int kv_width, cudaStream_t stream) {
    const int total_ch = 2 * C + 2 * kv_width;
    dim3 grid(static_cast<unsigned>((total_ch + 255) / 256), static_cast<unsigned>(num_visits));
    sconv_rewind_from_history_kernel<<<grid, 256, 0, stream>>>(
        conv_state_vram, conv_backup_vram, saved_x, accepted, max_count, num_visits, C, kv_width);
}

void launch_dspark_scatter_tap(
    const __nv_bfloat16* src_bf16, __nv_bfloat16* dst_taps,
    int rows, int tap_idx, int num_taps, int C, cudaStream_t stream) {
    if (rows <= 0) return;
    dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(rows));
    dspark_scatter_tap_kernel<<<grid, 256, 0, stream>>>(src_bf16, dst_taps, rows, tap_idx, num_taps, C);
}

void launch_dspark_mix_rmsnorm(
    const __nv_bfloat16* targets, const float* alpha, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int rows, int num_taps, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    dspark_mix_rmsnorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        targets, alpha, weight, out, num_taps, C, eps);
}

void launch_dspark_qk_norm_rope(
    __nv_bfloat16* q_bf16, __nv_bfloat16* k_bf16,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    int pos0, int rows, int num_q_heads, int num_kv_heads, int head_dim,
    float rope_theta, float eps, cudaStream_t stream,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    const int total_heads = (q_bf16 ? num_q_heads : 0) + num_kv_heads;
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(total_heads));
    dspark_qk_norm_rope_kernel<<<grid, static_cast<unsigned>(head_dim >> 1), 0, stream>>>(
        q_bf16, k_bf16, q_norm_w, k_norm_w, pos0, num_q_heads, num_kv_heads, head_dim, rope_theta, eps, d_meta);
}

void launch_dspark_add_rmsnorm(
    const __nv_bfloat16* x, __nv_bfloat16* residual, const __nv_bfloat16* norm_w,
    __nv_bfloat16* out, int rows, int C, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    dspark_add_rmsnorm_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        x, residual, norm_w, out, C, eps);
}

void launch_dspark_silu_mul(
    const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
    int64_t n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return;
    const unsigned blocks = static_cast<unsigned>((n_elems + 255) / 256);
    dspark_silu_mul_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, n_elems);
}

void launch_dspark_kv_write_local_bf16(
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16, __nv_bfloat16* local_ring,
    int pos0, int rows, int local_idx, int window, int kv_heads, int head_dim, cudaStream_t stream) {
    if (rows <= 0) return;
    const int kv_width = kv_heads * head_dim;
    dim3 grid(static_cast<unsigned>((kv_width + 255) / 256), static_cast<unsigned>(rows));
    dspark_kv_write_local_bf16_kernel<<<grid, 256, 0, stream>>>(
        k_bf16, v_bf16, local_ring, pos0, rows, local_idx, window, kv_width);
}

void launch_dspark_kv_write_global_q8(
    const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
    uint8_t* global_kv_slab, const int32_t* block_table,
    int rel_pos0, int rows, int kv_heads, int /*head_dim*/, cudaStream_t stream) {
    if (rows <= 0) return;
    dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(kv_heads));
    dspark_kv_write_global_q8_kernel<<<grid, 128, 0, stream>>>(
        k_bf16, v_bf16, global_kv_slab, block_table, rel_pos0, rows, kv_heads);
}

void launch_dspark_mix_rmsnorm_rows(const DsparkMixRows& rows, const float* alpha, const __nv_bfloat16* weight,
                                    int num_taps, int C, float eps, cudaStream_t stream) {
    if (rows.n <= 0) return;
    dspark_mix_rmsnorm_rows_kernel<<<static_cast<unsigned>(rows.n), 256, 0, stream>>>(rows, alpha, weight, num_taps, C, eps);
}

void launch_dspark_k_norm_rope_rows(__nv_bfloat16* k_bf16, const __nv_bfloat16* k_norm_w, const DsparkIngestRows& rows,
                                    int num_kv_heads, int head_dim, float rope_theta, float eps, cudaStream_t stream) {
    if (rows.n <= 0) return;
    dim3 grid(static_cast<unsigned>(rows.n), static_cast<unsigned>(num_kv_heads));
    dspark_k_norm_rope_rows_kernel<<<grid, static_cast<unsigned>(head_dim >> 1), 0, stream>>>(
        k_bf16, k_norm_w, rows, num_kv_heads, head_dim, rope_theta, eps);
}

void launch_dspark_kv_write_local_bf16_rows(const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
                                            const DsparkIngestRows& rows, int local_idx, int window, int kv_heads,
                                            int head_dim, cudaStream_t stream) {
    if (rows.n <= 0) return;
    const int kv_width = kv_heads * head_dim;
    dim3 grid(static_cast<unsigned>((kv_width + 255) / 256), static_cast<unsigned>(rows.n));
    dspark_kv_write_local_bf16_rows_kernel<<<grid, 256, 0, stream>>>(k_bf16, v_bf16, rows, local_idx, window, kv_width);
}

void launch_dspark_kv_write_global_q8_rows(const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
                                           uint8_t* global_kv_slab, const DsparkIngestRows& rows, int kv_heads,
                                           cudaStream_t stream) {
    if (rows.n <= 0) return;
    dim3 grid(static_cast<unsigned>(rows.n), static_cast<unsigned>(kv_heads));
    dspark_kv_write_global_q8_rows_kernel<<<grid, 128, 0, stream>>>(k_bf16, v_bf16, global_kv_slab, rows, kv_heads);
}

// INK4060_DSPARK_ATTN_FAST=0 keeps the reference drafter block attention (dspark_block_attn_split_kernel); the fast
// kernel writes the same part_o / part_ml bits (tests/test_dspark_kernels.cu compares the two). Override: -1 =
// environment, 0 = reference, 1 = fast. INK4060_REFERENCE_KERNELS=1 forces the reference. Verified on 8.9 only.
static std::atomic<int> g_dspark_attn_fast_override{-1};
static std::atomic<uint64_t> g_dspark_attn_fast_launches{0};
void set_dspark_attn_fast_override(int mode) { g_dspark_attn_fast_override.store(mode); }
uint64_t dspark_attn_fast_launches() { return g_dspark_attn_fast_launches.load(); }
static bool dspark_cc89() {
    static const bool ok = [] {
        int dev = 0, major = 0, minor = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && minor == 9;
    }();
    return ok;
}
static bool dspark_attn_fast_on() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_DSPARK_ATTN_FAST"); return !(e && e[0] == '0'); }();
    const int ov = g_dspark_attn_fast_override.load(std::memory_order_relaxed);
    return !reference_kernels_forced() && (ov < 0 ? env_on : ov != 0) && dspark_cc89();
}

void launch_dspark_block_attn(
    const __nv_bfloat16* q_bf16, const __nv_bfloat16* blk_k, const __nv_bfloat16* blk_v,
    const void* ctx_kv_base, const int32_t* block_table,
    float* part_o, float2* part_ml, __nv_bfloat16* out_bf16,
    int ctx_start, int pos0, int block_size, int is_local, int local_idx, int window,
    int heads, int kv_heads, cudaStream_t stream,
    const DecodeStepMeta* d_meta) {
    int num_splits = 1;
    if (d_meta) {
        num_splits = is_local ? 4 : kAttnMaxSplits;
    } else {
        const int ctx_lo = std::max(ctx_start, is_local ? std::max(0, pos0 - window) : 0);
        const int ctx_len = std::max(0, pos0 - ctx_lo);
        const int total_keys = ctx_len + block_size;
        if (total_keys >= 256) {
            num_splits = (total_keys + 255) / 256;
            if (num_splits > kAttnMaxSplits) num_splits = kAttnMaxSplits;
        }
    }
    const int G = heads / kv_heads;
    dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_splits));
    if (G == 3 && heads == 3 * kv_heads && (kv_heads & 1) == 0 && block_size >= 1 && block_size <= 8 && dspark_attn_fast_on()) {
        g_dspark_attn_fast_launches.fetch_add(1, std::memory_order_relaxed);
        if (is_local) {
            dspark_block_attn_fast_kernel<true><<<grid, 256, kBaSmemBytes, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        } else {
            dspark_block_attn_fast_kernel<false><<<grid, 256, kBaSmemBytes, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        }
    } else if (is_local) {
        if (G == 3) {
            dspark_block_attn_split_kernel<true, 3><<<grid, 256, 0, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        } else {
            dspark_block_attn_split_kernel<true, 1><<<grid, 256, 0, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        }
    } else {
        if (G == 3) {
            dspark_block_attn_split_kernel<false, 3><<<grid, 256, 0, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        } else {
            dspark_block_attn_split_kernel<false, 1><<<grid, 256, 0, stream>>>(
                q_bf16, blk_k, blk_v, ctx_kv_base, block_table, part_o, part_ml,
                ctx_start, pos0, block_size, local_idx, window, heads, kv_heads, num_splits, d_meta);
        }
    }
    dim3 mgrid(static_cast<unsigned>(heads), static_cast<unsigned>(block_size));
    dspark_block_attn_merge_kernel<<<mgrid, 128, 0, stream>>>(part_o, part_ml, out_bf16, heads, num_splits);
}

void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const __half* sc,
    __nv_bfloat16* out_bf16, int row_start, int num_rows, int K, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>((K + 255) / 256), static_cast<unsigned>(num_rows));
    dspark_dequant_q6_rows_kernel<<<grid, 256, 0, stream>>>(lo4, hi2, sc, out_bf16, row_start, num_rows, K);
}

void launch_dspark_dequant_q8_rows(
    const int8_t* codes, const __half* sc,
    __nv_bfloat16* out_bf16, int row_start, int num_rows, int K, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>((K + 255) / 256), static_cast<unsigned>(num_rows));
    dspark_dequant_q8_rows_kernel<<<grid, 256, 0, stream>>>(codes, sc, out_bf16, row_start, num_rows, K);
}

void launch_dspark_quant_fp32_to_q8_rows(
    const float* in_fp32, int8_t* out_codes, __half* out_sc,
    int row_start, int num_rows, int K, cudaStream_t stream) {
    const int ngrp = K >> 5;
    dim3 grid(static_cast<unsigned>((ngrp + 7) / 8), static_cast<unsigned>(num_rows));
    dspark_quant_fp32_to_q8_rows_kernel<<<grid, 256, 0, stream>>>(in_fp32, out_codes, out_sc, row_start, num_rows, K);
}

void launch_dspark_transpose_bf16(
    const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int cols, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((cols + 15) / 16), static_cast<unsigned>((rows + 15) / 16));
    dspark_transpose_bf16_kernel<<<grid, block, 0, stream>>>(in, out, rows, cols);
}

void launch_dspark_split_rnn_proj_q8(
    const int8_t* codes, const __half* sc,
    __nv_bfloat16* out_w_state, __nv_bfloat16* out_w_ctx,
    int out_rows, int two_r, int two_c, cudaStream_t stream) {
    const int total_k = two_r + two_c;
    dim3 grid(static_cast<unsigned>((total_k + 255) / 256), static_cast<unsigned>(out_rows));
    dspark_split_rnn_proj_q8_kernel<<<grid, 256, 0, stream>>>(codes, sc, out_w_state, out_w_ctx, out_rows, two_r, two_c);
}

void launch_dspark_build_markov_ctx_inputs(
    const __nv_bfloat16* hidden, const __nv_bfloat16* f_rnn, __nv_bfloat16* out_concat,
    int n_spec, int C, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>((C + 255) / 256), static_cast<unsigned>(n_spec));
    dspark_build_markov_ctx_inputs_kernel<<<grid, 256, 0, stream>>>(hidden, f_rnn, out_concat, n_spec, C);
}

void launch_dspark_add_bias_bf16_to_fp32(
    float* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>((cols + 255) / 256), static_cast<unsigned>(rows));
    dspark_add_bias_bf16_to_fp32_kernel<<<grid, 256, 0, stream>>>(x, bias, rows, cols);
}

void launch_dspark_markov_w1_lookup(
    const int8_t* w1_codes, const __half* w1_sc, const __nv_bfloat16* w1_bf16,
    int32_t token_id, int vocab_size, int rank, __nv_bfloat16* out_vec, cudaStream_t stream,
    const int32_t* d_token_id) {
    const unsigned blocks = static_cast<unsigned>((rank + 255) / 256);
    dspark_markov_w1_lookup_kernel<<<blocks, 256, 0, stream>>>(
        w1_codes, w1_sc, w1_bf16, token_id, vocab_size, rank, out_vec, d_token_id);
}

void launch_dspark_markov_gate(
    const float* raw_step, const float* ctx_step,
    __nv_bfloat16* state_io, __nv_bfloat16* latent_out, int rank, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((rank + 255) / 256);
    dspark_markov_gate_kernel<<<blocks, 256, 0, stream>>>(raw_step, ctx_step, state_io, latent_out, rank);
}

void launch_dspark_add_softcap_fp32(
    const float* base_logits, const float* step_bias, const float* fold_bias,
    float* out_logits, int vocab, float softcap, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((vocab + 255) / 256);
    dspark_add_softcap_fp32_kernel<<<blocks, 256, 0, stream>>>(
        base_logits, step_bias, fold_bias, out_logits, vocab, softcap);
}

void launch_dspark_markov_q8_top1(
    const __nv_bfloat16* latent, const int8_t* fold_codes, const __half* fold_sc,
    const float* base_logits, const float* fold_bias,
    float* scratch_part_vals, int32_t* scratch_part_ids, int32_t* out_top1_id,
    int vocab, int rank, float softcap, cudaStream_t stream) {
    if (vocab <= 0 || rank <= 0) return;
    const int n_blocks = (vocab + 31) / 32;
    dspark_markov_q8_block_top1_kernel<<<static_cast<unsigned>(n_blocks), 256,
                                         static_cast<size_t>(rank) * sizeof(float), stream>>>(
        latent, fold_codes, fold_sc, base_logits, fold_bias,
        scratch_part_vals, scratch_part_ids, vocab, rank, softcap);
    dspark_markov_reduce_top1_kernel<<<1, 256, 0, stream>>>(
        scratch_part_vals, scratch_part_ids, out_top1_id, n_blocks);
}

void launch_dspark_markov_q8_pair_top1(
    const __nv_bfloat16* latentA, const __nv_bfloat16* latentB,
    const int8_t* fold_codes, const __half* fold_sc,
    const float* base_logitsA, const float* base_logitsB, const float* fold_bias,
    float* scratch_part_valsA, int32_t* scratch_part_idsA,
    float* scratch_part_valsB, int32_t* scratch_part_idsB,
    int32_t* out_top1_idA, int32_t* out_top1_idB,
    int vocab, int rank, float softcap, cudaStream_t stream) {
    if (vocab <= 0 || rank <= 0) return;
    const int n_blocks = (vocab + 31) / 32;
    dspark_markov_q8_pair_block_top1_kernel<<<static_cast<unsigned>(n_blocks), 256,
                                              2ULL * static_cast<size_t>(rank) * sizeof(float), stream>>>(
        latentA, latentB, fold_codes, fold_sc, base_logitsA, base_logitsB, fold_bias,
        scratch_part_valsA, scratch_part_idsA, scratch_part_valsB, scratch_part_idsB,
        vocab, rank, softcap);
    dspark_markov_reduce_top1_kernel<<<1, 256, 0, stream>>>(
        scratch_part_valsA, scratch_part_idsA, out_top1_idA, n_blocks);
    dspark_markov_reduce_top1_kernel<<<1, 256, 0, stream>>>(
        scratch_part_valsB, scratch_part_idsB, out_top1_idB, n_blocks);
}

// =============================================================================
// 6. Coalesced 128-bit Multi-Row (2 <= rows <= 8) Dense & MoE Verify/Draft Kernels
// =============================================================================
namespace {

template <int WIDTH>
__device__ __forceinline__ float subwarp_sum_v(float v, unsigned sub_mask) {
#pragma unroll
    for (int o = WIDTH >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(sub_mask, v, o, WIDTH);
    return v;
}

__device__ __forceinline__ float e2m1_v(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u;
    const uint32_t m = n & 1u;
    if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0u));
    return __uint_as_float(s | ((e + 126u) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3_v(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u;
    const uint32_t m = n & 7u;
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7fc00000u);
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float nf3_v(uint32_t q) {
    const uint32_t neg = (q & 4u) ? 0u : 1u;
    const uint32_t m = (q & 3u) ^ (neg ? 3u : 0u);
    const float lo = (m & 1u) ? 0.3489056f : 0.1128678f;
    const float hi = (m & 1u) ? 1.0000000f : 0.6197732f;
    const float mag = (m & 2u) ? hi : lo;
    return neg ? -mag : mag;
}

// Zero-SMEM L1-broadcast helpers: 128-bit LDG (8 BF16 elements per load) — ZERO SMEM,
// ZERO __syncthreads(), ZERO bank conflicts, MAX occupancy on Ada sm_89!
__device__ __forceinline__ float fma8_bf16_u4(
    uint4 u,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    float acc) {
    acc = __fmaf_rn(w0, __uint_as_float((u.x & 0xffffu) << 16), acc);
    acc = __fmaf_rn(w1, __uint_as_float(u.x & 0xffff0000u), acc);
    acc = __fmaf_rn(w2, __uint_as_float((u.y & 0xffffu) << 16), acc);
    acc = __fmaf_rn(w3, __uint_as_float(u.y & 0xffff0000u), acc);
    acc = __fmaf_rn(w4, __uint_as_float((u.z & 0xffffu) << 16), acc);
    acc = __fmaf_rn(w5, __uint_as_float(u.z & 0xffff0000u), acc);
    acc = __fmaf_rn(w6, __uint_as_float((u.w & 0xffffu) << 16), acc);
    acc = __fmaf_rn(w7, __uint_as_float(u.w & 0xffff0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot16_nvfp4_ldg(const __nv_bfloat16* x_ptr, uint32_t lo_w, uint32_t hi_w) {
    const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(x_ptr));
    const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(x_ptr + 8));
    float local = fma8_bf16_u4(
        u0,
        e2m1_v((lo_w >> 0) & 15u), e2m1_v((lo_w >> 4) & 15u),
        e2m1_v((lo_w >> 8) & 15u), e2m1_v((lo_w >> 12) & 15u),
        e2m1_v((lo_w >> 16) & 15u), e2m1_v((lo_w >> 20) & 15u),
        e2m1_v((lo_w >> 24) & 15u), e2m1_v((lo_w >> 28) & 15u),
        0.0f);
    local = fma8_bf16_u4(
        u1,
        e2m1_v((hi_w >> 0) & 15u), e2m1_v((hi_w >> 4) & 15u),
        e2m1_v((hi_w >> 8) & 15u), e2m1_v((hi_w >> 12) & 15u),
        e2m1_v((hi_w >> 16) & 15u), e2m1_v((hi_w >> 20) & 15u),
        e2m1_v((hi_w >> 24) & 15u), e2m1_v((hi_w >> 28) & 15u),
        local);
    return local;
}

__device__ __forceinline__ float dot32_nf3_ldg(const __nv_bfloat16* x_ptr, uint2 lo, uint32_t hi) {
    const uint4* x8 = reinterpret_cast<const uint4*>(x_ptr);
    float local = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t lw = (p == 0) ? lo.x : lo.y;
        const int hbase = p * 16;
        local = fma8_bf16_u4(
            __ldg(x8 + 2 * p),
            nf3_v(((lw >> 0) & 3u) | (((hi >> (hbase + 0)) & 1u) << 2)),
            nf3_v(((lw >> 2) & 3u) | (((hi >> (hbase + 1)) & 1u) << 2)),
            nf3_v(((lw >> 4) & 3u) | (((hi >> (hbase + 2)) & 1u) << 2)),
            nf3_v(((lw >> 6) & 3u) | (((hi >> (hbase + 3)) & 1u) << 2)),
            nf3_v(((lw >> 8) & 3u) | (((hi >> (hbase + 4)) & 1u) << 2)),
            nf3_v(((lw >> 10) & 3u) | (((hi >> (hbase + 5)) & 1u) << 2)),
            nf3_v(((lw >> 12) & 3u) | (((hi >> (hbase + 6)) & 1u) << 2)),
            nf3_v(((lw >> 14) & 3u) | (((hi >> (hbase + 7)) & 1u) << 2)),
            local);
        local = fma8_bf16_u4(
            __ldg(x8 + 2 * p + 1),
            nf3_v(((lw >> 16) & 3u) | (((hi >> (hbase + 8)) & 1u) << 2)),
            nf3_v(((lw >> 18) & 3u) | (((hi >> (hbase + 9)) & 1u) << 2)),
            nf3_v(((lw >> 20) & 3u) | (((hi >> (hbase + 10)) & 1u) << 2)),
            nf3_v(((lw >> 22) & 3u) | (((hi >> (hbase + 11)) & 1u) << 2)),
            nf3_v(((lw >> 24) & 3u) | (((hi >> (hbase + 12)) & 1u) << 2)),
            nf3_v(((lw >> 26) & 3u) | (((hi >> (hbase + 13)) & 1u) << 2)),
            nf3_v(((lw >> 28) & 3u) | (((hi >> (hbase + 14)) & 1u) << 2)),
            nf3_v(((lw >> 30) & 3u) | (((hi >> (hbase + 15)) & 1u) << 2)),
            local);
    }
    return local;
}

__device__ __forceinline__ void accum32_nf3_pair(
    const __nv_bfloat16* x0, const __nv_bfloat16* x1,
    uint2 lo, uint32_t hi, float sc, float& acc0, float& acc1) {
    const uint4* x0_8 = reinterpret_cast<const uint4*>(x0);
    const uint4* x1_8 = reinterpret_cast<const uint4*>(x1);
    float loc0 = 0.0f, loc1 = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t lw = (p == 0) ? lo.x : lo.y;
        const int hbase = p * 16;
        {
            const float w0 = nf3_v(((lw >> 0) & 3u) | (((hi >> (hbase + 0)) & 1u) << 2));
            const float w1 = nf3_v(((lw >> 2) & 3u) | (((hi >> (hbase + 1)) & 1u) << 2));
            const float w2 = nf3_v(((lw >> 4) & 3u) | (((hi >> (hbase + 2)) & 1u) << 2));
            const float w3 = nf3_v(((lw >> 6) & 3u) | (((hi >> (hbase + 3)) & 1u) << 2));
            const float w4 = nf3_v(((lw >> 8) & 3u) | (((hi >> (hbase + 4)) & 1u) << 2));
            const float w5 = nf3_v(((lw >> 10) & 3u) | (((hi >> (hbase + 5)) & 1u) << 2));
            const float w6 = nf3_v(((lw >> 12) & 3u) | (((hi >> (hbase + 6)) & 1u) << 2));
            const float w7 = nf3_v(((lw >> 14) & 3u) | (((hi >> (hbase + 7)) & 1u) << 2));
            loc0 = fma8_bf16_u4(__ldg(x0_8 + 2 * p), w0, w1, w2, w3, w4, w5, w6, w7, loc0);
            loc1 = fma8_bf16_u4(__ldg(x1_8 + 2 * p), w0, w1, w2, w3, w4, w5, w6, w7, loc1);
        }
        {
            const float w0 = nf3_v(((lw >> 16) & 3u) | (((hi >> (hbase + 8)) & 1u) << 2));
            const float w1 = nf3_v(((lw >> 18) & 3u) | (((hi >> (hbase + 9)) & 1u) << 2));
            const float w2 = nf3_v(((lw >> 20) & 3u) | (((hi >> (hbase + 10)) & 1u) << 2));
            const float w3 = nf3_v(((lw >> 22) & 3u) | (((hi >> (hbase + 11)) & 1u) << 2));
            const float w4 = nf3_v(((lw >> 24) & 3u) | (((hi >> (hbase + 12)) & 1u) << 2));
            const float w5 = nf3_v(((lw >> 26) & 3u) | (((hi >> (hbase + 13)) & 1u) << 2));
            const float w6 = nf3_v(((lw >> 28) & 3u) | (((hi >> (hbase + 14)) & 1u) << 2));
            const float w7 = nf3_v(((lw >> 30) & 3u) | (((hi >> (hbase + 15)) & 1u) << 2));
            loc0 = fma8_bf16_u4(__ldg(x0_8 + 2 * p + 1), w0, w1, w2, w3, w4, w5, w6, w7, loc0);
            loc1 = fma8_bf16_u4(__ldg(x1_8 + 2 * p + 1), w0, w1, w2, w3, w4, w5, w6, w7, loc1);
        }
    }
    acc0 = __fmaf_rn(loc0, sc, acc0);
    acc1 = __fmaf_rn(loc1, sc, acc1);
}

__device__ __forceinline__ void accum32_nf3_many(
    const __nv_bfloat16* const* xptrs, int koff, int cnt,
    uint2 lo, uint32_t hi, float sc, float* acc) {
    float loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t lw = (p == 0) ? lo.x : lo.y;
        const int hbase = p * 16;
        {
            const float w0 = nf3_v(((lw >> 0) & 3u) | (((hi >> (hbase + 0)) & 1u) << 2));
            const float w1 = nf3_v(((lw >> 2) & 3u) | (((hi >> (hbase + 1)) & 1u) << 2));
            const float w2 = nf3_v(((lw >> 4) & 3u) | (((hi >> (hbase + 2)) & 1u) << 2));
            const float w3 = nf3_v(((lw >> 6) & 3u) | (((hi >> (hbase + 3)) & 1u) << 2));
            const float w4 = nf3_v(((lw >> 8) & 3u) | (((hi >> (hbase + 4)) & 1u) << 2));
            const float w5 = nf3_v(((lw >> 10) & 3u) | (((hi >> (hbase + 5)) & 1u) << 2));
            const float w6 = nf3_v(((lw >> 12) & 3u) | (((hi >> (hbase + 6)) & 1u) << 2));
            const float w7 = nf3_v(((lw >> 14) & 3u) | (((hi >> (hbase + 7)) & 1u) << 2));
            const int o = koff + p * 16;
            for (int r = 0; r < cnt; ++r) {
                loc[r] = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(xptrs[r] + o)),
                                      w0, w1, w2, w3, w4, w5, w6, w7, loc[r]);
            }
        }
        {
            const float w0 = nf3_v(((lw >> 16) & 3u) | (((hi >> (hbase + 8)) & 1u) << 2));
            const float w1 = nf3_v(((lw >> 18) & 3u) | (((hi >> (hbase + 9)) & 1u) << 2));
            const float w2 = nf3_v(((lw >> 20) & 3u) | (((hi >> (hbase + 10)) & 1u) << 2));
            const float w3 = nf3_v(((lw >> 22) & 3u) | (((hi >> (hbase + 11)) & 1u) << 2));
            const float w4 = nf3_v(((lw >> 24) & 3u) | (((hi >> (hbase + 12)) & 1u) << 2));
            const float w5 = nf3_v(((lw >> 26) & 3u) | (((hi >> (hbase + 13)) & 1u) << 2));
            const float w6 = nf3_v(((lw >> 28) & 3u) | (((hi >> (hbase + 14)) & 1u) << 2));
            const float w7 = nf3_v(((lw >> 30) & 3u) | (((hi >> (hbase + 15)) & 1u) << 2));
            const int o = koff + p * 16 + 8;
            for (int r = 0; r < cnt; ++r) {
                loc[r] = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(xptrs[r] + o)),
                                      w0, w1, w2, w3, w4, w5, w6, w7, loc[r]);
            }
        }
    }
    for (int r = 0; r < cnt; ++r) acc[r] = __fmaf_rn(loc[r], sc, acc[r]);
}

// Q6_G32 linear for 17..32 rows (the batched drafter layers: 4 streams x 8 rows; used for down only, see
// kDsparkM32MinK). launch_gemm_q6_g32_prefill sends
// these rows to the 64x64-tile kernel (N / 64 blocks: 36 for o and down). Its row tiles mt = 0 (rows 0..15) and
// mt = 1 (rows 16..31) issue, per 32-group, mma.m16n8k16 on the lo k16 and then on the hi k16 with B = the decoded
// weight pair, exactly as gemm_q6_g32_m16_smem_kernel does for 16 rows (bit-identical, tested there). This kernel
// is that m16 tile with both row tiles: one warp per n8 tile, weights staged with cp.async as in the m16 kernel,
// each B fragment decoded once and used by both row tiles. Same fragments, same mma order per output: same bits.
__device__ __forceinline__ uint32_t m32_pack_bf16_pair(float lo, float hi) {
    const uint32_t u0 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo)));
    const uint32_t u1 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi)));
    return u0 | (u1 << 16);
}
__device__ __forceinline__ uint32_t m32_q6_dec_pair(uint32_t lb, uint32_t hb, int sh, float sc) {
    const int q0 = static_cast<int>((lb & 0xfu) | (((hb >> sh) & 3u) << 4)) - 32;
    const int q1 = static_cast<int>(((lb >> 4) & 0xfu) | (((hb >> (sh + 2)) & 3u) << 4)) - 32;
    return m32_pack_bf16_pair(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc);
}
__device__ __forceinline__ void m32_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void m32_cp16(void* smem, const void* gmem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
}
// rows r0 = base + g and r1 = base + g + 8 of the n8 tile (same stores as q6_m16_store)
__device__ __forceinline__ void m32_store(const float (&acc)[4], __nv_bfloat16* __restrict__ out_bf16,
                                          float* __restrict__ out_fp32, int rows, int N, int n_base, int base, int g, int t) {
    const int c0 = n_base + 2 * t;
    const int r0 = base + g;
    const int r1 = base + g + 8;
    if (c0 + 1 < N) {
        if (r0 < rows) {
            const size_t idx0 = static_cast<size_t>(r0) * N + c0;
            if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx0) = __floats2bfloat162_rn(acc[0], acc[1]);
            if (out_fp32) { out_fp32[idx0] = acc[0]; out_fp32[idx0 + 1] = acc[1]; }
        }
        if (r1 < rows) {
            const size_t idx1 = static_cast<size_t>(r1) * N + c0;
            if (out_bf16) *reinterpret_cast<__nv_bfloat162*>(out_bf16 + idx1) = __floats2bfloat162_rn(acc[2], acc[3]);
            if (out_fp32) { out_fp32[idx1] = acc[2]; out_fp32[idx1 + 1] = acc[3]; }
        }
    } else if (c0 < N) {
        if (r0 < rows) {
            const size_t idx0 = static_cast<size_t>(r0) * N + c0;
            if (out_bf16) out_bf16[idx0] = to_bf(acc[0]);
            if (out_fp32) out_fp32[idx0] = acc[0];
        }
        if (r1 < rows) {
            const size_t idx1 = static_cast<size_t>(r1) * N + c0;
            if (out_bf16) out_bf16[idx1] = to_bf(acc[2]);
            if (out_fp32) out_fp32[idx1] = acc[2];
        }
    }
}

constexpr int kM32SmLo = 144, kM32SmHi = 80, kM32SmSc = 16;  // as kQ6SmLo / kQ6SmHi / kQ6SmSc
constexpr int kM32Stage = 8 * (kM32SmLo + kM32SmHi + kM32SmSc);

// SPLIT = true: two warps per n8 tile, warp & 1 = row tile (rows 0..15 or 16..31); each warp issues only the mma
// chain of its row tile (the same chain as SPLIT = false) and stages the weights itself (the partner reads hit L2).
template <int WPB, bool SPLIT>
__global__ void __launch_bounds__(32 * WPB) dspark_q6_m32_kernel(
    const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ lo4, const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales, __nv_bfloat16* __restrict__ out_bf16, float* __restrict__ out_fp32,
    int rows, int N, int K) {
    __shared__ __align__(16) uint8_t sm_all[WPB][2 * kM32Stage];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wid = static_cast<int>(blockIdx.x) * WPB + warp;
    const int n_base = (SPLIT ? (wid >> 1) : wid) * 8;
    const int half = SPLIT ? (wid & 1) : 0;
    if (n_base >= N) return;
    uint8_t* sm = sm_all[warp];
    const int g = lane >> 2;
    const int t = lane & 3;
    const int ng = K >> 5;
    auto rowp = [&](int r) { const int n = n_base + r; return static_cast<size_t>(n < N ? n : n_base); };
    const int lr = lane >> 3, lp = lane & 7, hr = lane >> 2, hp = lane & 3;
    const uint8_t* lo_g0 = lo4 + rowp(lr) * static_cast<size_t>(K >> 1) + lp * 16;
    const uint8_t* lo_g1 = lo4 + rowp(lr + 4) * static_cast<size_t>(K >> 1) + lp * 16;
    const uint8_t* hi_g = hi2 + rowp(hr) * static_cast<size_t>(K >> 2) + hp * 16;
    const uint8_t* sc_g = reinterpret_cast<const uint8_t*>(scales) + rowp(lane & 7) * static_cast<size_t>(ng * 2);
    auto issue = [&](int gi, int st) {
        uint8_t* b = sm + st * kM32Stage;
        m32_cp16(b + lr * kM32SmLo + lp * 16, lo_g0 + gi * 16);
        m32_cp16(b + (lr + 4) * kM32SmLo + lp * 16, lo_g1 + gi * 16);
        m32_cp16(b + 8 * kM32SmLo + hr * kM32SmHi + hp * 16, hi_g + gi * 8);
        if (lane < 8) m32_cp16(b + 8 * kM32SmLo + 8 * kM32SmHi + lane * kM32SmSc, sc_g + gi * 2);
        asm volatile("cp.async.commit_group;\n" ::);
    };
    bool ok[4];
    const uint32_t* xr[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = g + 8 * q + (SPLIT ? 16 * half : 0);  // q = 0, 1: rows g, g + 8 of the (first) row tile; 2, 3: second
        ok[q] = r < rows;
        xr[q] = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(ok[q] ? r : 0) * K);
    }
    const int bsh = 8 * t;
    const int hsh0 = 8 * (t >> 1);
    const int hsh1 = hsh0 + 16;
    const int sh = (t & 1) * 4;
    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    int st = 0;
    for (int gi = 0; gi < ng; gi += 8, st ^= 1) {
        if (gi + 8 < ng) {
            issue(gi + 8, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncwarp();
        const uint8_t* b = sm + st * kM32Stage;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 lv = *reinterpret_cast<const uint4*>(b + g * kM32SmLo + u * 16);
            const uint2 hv = *reinterpret_cast<const uint2*>(b + 8 * kM32SmLo + g * kM32SmHi + u * 8);
            const float sc = __half2float(*reinterpret_cast<const __half*>(b + 8 * kM32SmLo + 8 * kM32SmHi + g * kM32SmSc + u * 2));
            const int xo = (gi + u) * 16 + t;
            uint32_t a[4][4];
#pragma unroll
            for (int q = 0; q < (SPLIT ? 2 : 4); ++q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) a[q][j] = ok[q] ? __ldg(xr[q] + xo + 4 * j) : 0u;
            }
            const uint32_t b0 = m32_q6_dec_pair((lv.x >> bsh) & 0xffu, (hv.x >> hsh0) & 0xffu, sh, sc);
            const uint32_t b1 = m32_q6_dec_pair((lv.y >> bsh) & 0xffu, (hv.x >> hsh1) & 0xffu, sh, sc);
            const uint32_t b2 = m32_q6_dec_pair((lv.z >> bsh) & 0xffu, (hv.y >> hsh0) & 0xffu, sh, sc);
            const uint32_t b3 = m32_q6_dec_pair((lv.w >> bsh) & 0xffu, (hv.y >> hsh1) & 0xffu, sh, sc);
            // m16 fragment order: a0 = row g k 2t, a1 = row g+8 k 2t, a2 = row g k 2t+8, a3 = row g+8 k 2t+8 (lo k16);
            // a4..a7 the same 16 k later (hi k16)
            m32_mma(acc0, a[0][0], a[1][0], a[0][1], a[1][1], b0, b1);
            m32_mma(acc0, a[0][2], a[1][2], a[0][3], a[1][3], b2, b3);
            if (!SPLIT) {
                m32_mma(acc1, a[2][0], a[3][0], a[2][1], a[3][1], b0, b1);
                m32_mma(acc1, a[2][2], a[3][2], a[2][3], a[3][3], b2, b3);
            }
        }
        __syncwarp();
    }
    m32_store(acc0, out_bf16, out_fp32, rows, N, n_base, SPLIT ? 16 * half : 0, g, t);
    if (!SPLIT) m32_store(acc1, out_bf16, out_fp32, rows, N, n_base, 16, g, t);
}

// Kernel A: Zero-SMEM L1-Broadcast Multi-Row Q6_G32 GEMV (2 <= ROWS <= 8)
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_batch_q6_g32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ lo4,
    const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int N, int K) {
    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int out_row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (out_row >= N) return;

    const int num_groups = K >> 5;
    const uint8_t* r_lo4 = lo4 + static_cast<size_t>(out_row) * (K >> 1);
    const uint8_t* r_hi2 = hi2 + static_cast<size_t>(out_row) * (K >> 2);
    const __half* r_sc = scales + static_cast<size_t>(out_row) * num_groups;

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int g = sub_lane; g < num_groups; g += W) {
        const float sc = __half2float(__ldg(r_sc + g));
        const uint4 lo_v = __ldg(reinterpret_cast<const uint4*>(r_lo4 + static_cast<size_t>(g) * 16));
        const uint2 hi_v = __ldg(reinterpret_cast<const uint2*>(r_hi2 + static_cast<size_t>(g) * 8));
        const uint32_t lo_w[4] = {lo_v.x, lo_v.y, lo_v.z, lo_v.w};
        const uint32_t hi_w[2] = {hi_v.x, hi_v.y};
        const int kbase = g << 5;

        float loc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) loc[r] = 0.0f;

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t lw = lo_w[p];
            const uint32_t hw = (hi_w[p >> 1] >> ((p & 1) ? 16 : 0)) & 0xffffu;
            const float q0 = static_cast<float>(static_cast<int>(((lw >> 0) & 0xfu) | (((hw >> 0) & 3u) << 4)) - 32);
            const float q1 = static_cast<float>(static_cast<int>(((lw >> 4) & 0xfu) | (((hw >> 2) & 3u) << 4)) - 32);
            const float q2 = static_cast<float>(static_cast<int>(((lw >> 8) & 0xfu) | (((hw >> 4) & 3u) << 4)) - 32);
            const float q3 = static_cast<float>(static_cast<int>(((lw >> 12) & 0xfu) | (((hw >> 6) & 3u) << 4)) - 32);
            const float q4 = static_cast<float>(static_cast<int>(((lw >> 16) & 0xfu) | (((hw >> 8) & 3u) << 4)) - 32);
            const float q5 = static_cast<float>(static_cast<int>(((lw >> 20) & 0xfu) | (((hw >> 10) & 3u) << 4)) - 32);
            const float q6 = static_cast<float>(static_cast<int>(((lw >> 24) & 0xfu) | (((hw >> 12) & 3u) << 4)) - 32);
            const float q7 = static_cast<float>(static_cast<int>(((lw >> 28) & 0xfu) | (((hw >> 14) & 3u) << 4)) - 32);
            const int koff = kbase + p * 8;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + koff));
                loc[r] = fma8_bf16_u4(xv, q0, q1, q2, q3, q4, q5, q6, q7, loc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = __fmaf_rn(loc[r], sc, acc[r]);
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) {
            if (out_bf16) out_bf16[static_cast<size_t>(r) * N + out_row] = to_bf(v);
            if (out_fp32) out_fp32[static_cast<size_t>(r) * N + out_row] = v;
        }
    }
}

// Kernel B: Zero-SMEM L1-Broadcast Multi-Row Q8_G32 GEMV (2 <= ROWS <= 8)
template <int ROWS>
__global__ void __launch_bounds__(128) gemv_batch_q8_g32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int N, int K) {
    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int out_row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (out_row >= N) return;

    const int num_groups = K >> 5;
    const int8_t* r_codes = codes + static_cast<size_t>(out_row) * K;
    const __half* r_sc = scales + static_cast<size_t>(out_row) * num_groups;

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    for (int g = sub_lane; g < num_groups; g += W) {
        const float sc = __half2float(__ldg(r_sc + g));
        const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
        const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const int kbase = g << 5;

        float loc[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) loc[r] = 0.0f;

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t pk0 = w[2 * p];
            const uint32_t pk1 = w[2 * p + 1];
            const float q0 = static_cast<float>(static_cast<int8_t>(pk0 & 0xffu));
            const float q1 = static_cast<float>(static_cast<int8_t>((pk0 >> 8) & 0xffu));
            const float q2 = static_cast<float>(static_cast<int8_t>((pk0 >> 16) & 0xffu));
            const float q3 = static_cast<float>(static_cast<int8_t>((pk0 >> 24) & 0xffu));
            const float q4 = static_cast<float>(static_cast<int8_t>(pk1 & 0xffu));
            const float q5 = static_cast<float>(static_cast<int8_t>((pk1 >> 8) & 0xffu));
            const float q6 = static_cast<float>(static_cast<int8_t>((pk1 >> 16) & 0xffu));
            const float q7 = static_cast<float>(static_cast<int8_t>((pk1 >> 24) & 0xffu));
            const int koff = kbase + p * 8;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * K + koff));
                loc[r] = fma8_bf16_u4(xv, q0, q1, q2, q3, q4, q5, q6, q7, loc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = __fmaf_rn(loc[r], sc, acc[r]);
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) {
            if (out_bf16) out_bf16[static_cast<size_t>(r) * N + out_row] = to_bf(v);
            if (out_fp32) out_fp32[static_cast<size_t>(r) * N + out_row] = v;
        }
    }
}

// Kernel C1: Zero-SMEM L1-Broadcast NVFP4 MoE W13+SwiGLU for verify (cnt <= 8, max occupancy!)
__global__ void __launch_bounds__(128) moe_nvfp4_w13_swiglu_verify_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (m >= M) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    const int num_g16 = K >> 4;
    const size_t base_row = static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m);
    const uint8_t* gc = codes + base_row * (K >> 1);
    const uint8_t* gs = scales + base_row * num_g16;
    const uint8_t* uc = codes + (base_row + 1) * (K >> 1);
    const uint8_t* us = scales + (base_row + 1) * num_g16;

    if (cnt == 1) {
        const int pair0 = __ldg(members + first);
        const __nv_bfloat16* x0 = x + static_cast<size_t>(pair0 / top_k) * K;
        float ag = 0.0f, au = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const float gsc = __fmul_rn(e4m3_v(__ldg(gs + g)), outer);
            const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gc + static_cast<size_t>(g) * 8));
            ag = __fmaf_rn(dot16_nvfp4_ldg(x0 + (g << 4), gv.x, gv.y), gsc, ag);
            const float usc = __fmul_rn(e4m3_v(__ldg(us + g)), outer);
            const uint2 uv = __ldg(reinterpret_cast<const uint2*>(uc + static_cast<size_t>(g) * 8));
            au = __fmaf_rn(dot16_nvfp4_ldg(x0 + (g << 4), uv.x, uv.y), usc, au);
        }
        const float gsum = subwarp_sum_v<W>(ag, sub_mask);
        const float usum = subwarp_sum_v<W>(au, sub_mask);
        if (sub_lane == 0) {
            const float g_bf = bf_round(gsum), u_bf = bf_round(usum);
            act_out[static_cast<size_t>(pair0) * M + m] =
                to_bf((gate_cap * tanhf(g_bf / gate_cap)) * (1.0f / (1.0f + expf(-g_bf))) * (up_cap * tanhf(u_bf / up_cap)));
        }
        return;
    }

    if (cnt == 2) {
        const int pair0 = __ldg(members + first);
        const int pair1 = __ldg(members + first + 1);
        const __nv_bfloat16* x0 = x + static_cast<size_t>(pair0 / top_k) * K;
        const __nv_bfloat16* x1 = x + static_cast<size_t>(pair1 / top_k) * K;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const int koff = g << 4;
            const uint4 x0_0 = __ldg(reinterpret_cast<const uint4*>(x0 + koff));
            const uint4 x0_1 = __ldg(reinterpret_cast<const uint4*>(x0 + koff + 8));
            const uint4 x1_0 = __ldg(reinterpret_cast<const uint4*>(x1 + koff));
            const uint4 x1_1 = __ldg(reinterpret_cast<const uint4*>(x1 + koff + 8));

            const float gsc = __fmul_rn(e4m3_v(__ldg(gs + g)), outer);
            const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gc + static_cast<size_t>(g) * 8));
            {
                const float w0 = e2m1_v((gv.x >> 0) & 15u), w1 = e2m1_v((gv.x >> 4) & 15u),
                            w2 = e2m1_v((gv.x >> 8) & 15u), w3 = e2m1_v((gv.x >> 12) & 15u),
                            w4 = e2m1_v((gv.x >> 16) & 15u), w5 = e2m1_v((gv.x >> 20) & 15u),
                            w6 = e2m1_v((gv.x >> 24) & 15u), w7 = e2m1_v((gv.x >> 28) & 15u);
                float d0 = fma8_bf16_u4(x0_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
                float d1 = fma8_bf16_u4(x1_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
                const float u0 = e2m1_v((gv.y >> 0) & 15u), u1 = e2m1_v((gv.y >> 4) & 15u),
                            u2 = e2m1_v((gv.y >> 8) & 15u), u3 = e2m1_v((gv.y >> 12) & 15u),
                            u4 = e2m1_v((gv.y >> 16) & 15u), u5 = e2m1_v((gv.y >> 20) & 15u),
                            u6 = e2m1_v((gv.y >> 24) & 15u), u7 = e2m1_v((gv.y >> 28) & 15u);
                d0 = fma8_bf16_u4(x0_1, u0, u1, u2, u3, u4, u5, u6, u7, d0);
                d1 = fma8_bf16_u4(x1_1, u0, u1, u2, u3, u4, u5, u6, u7, d1);
                ag0 = __fmaf_rn(d0, gsc, ag0);
                ag1 = __fmaf_rn(d1, gsc, ag1);
            }
            const float usc = __fmul_rn(e4m3_v(__ldg(us + g)), outer);
            const uint2 uv = __ldg(reinterpret_cast<const uint2*>(uc + static_cast<size_t>(g) * 8));
            {
                const float w0 = e2m1_v((uv.x >> 0) & 15u), w1 = e2m1_v((uv.x >> 4) & 15u),
                            w2 = e2m1_v((uv.x >> 8) & 15u), w3 = e2m1_v((uv.x >> 12) & 15u),
                            w4 = e2m1_v((uv.x >> 16) & 15u), w5 = e2m1_v((uv.x >> 20) & 15u),
                            w6 = e2m1_v((uv.x >> 24) & 15u), w7 = e2m1_v((uv.x >> 28) & 15u);
                float d0 = fma8_bf16_u4(x0_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
                float d1 = fma8_bf16_u4(x1_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
                const float u0 = e2m1_v((uv.y >> 0) & 15u), u1 = e2m1_v((uv.y >> 4) & 15u),
                            u2 = e2m1_v((uv.y >> 8) & 15u), u3 = e2m1_v((uv.y >> 12) & 15u),
                            u4 = e2m1_v((uv.y >> 16) & 15u), u5 = e2m1_v((uv.y >> 20) & 15u),
                            u6 = e2m1_v((uv.y >> 24) & 15u), u7 = e2m1_v((uv.y >> 28) & 15u);
                d0 = fma8_bf16_u4(x0_1, u0, u1, u2, u3, u4, u5, u6, u7, d0);
                d1 = fma8_bf16_u4(x1_1, u0, u1, u2, u3, u4, u5, u6, u7, d1);
                au0 = __fmaf_rn(d0, usc, au0);
                au1 = __fmaf_rn(d1, usc, au1);
            }
        }
        const float gs0 = subwarp_sum_v<W>(ag0, sub_mask), us0 = subwarp_sum_v<W>(au0, sub_mask);
        const float gs1 = subwarp_sum_v<W>(ag1, sub_mask), us1 = subwarp_sum_v<W>(au1, sub_mask);
        if (sub_lane == 0) {
            const float g0b = bf_round(gs0), u0b = bf_round(us0);
            const float g1b = bf_round(gs1), u1b = bf_round(us1);
            act_out[static_cast<size_t>(pair0) * M + m] =
                to_bf((gate_cap * tanhf(g0b / gate_cap)) * (1.0f / (1.0f + expf(-g0b))) * (up_cap * tanhf(u0b / up_cap)));
            act_out[static_cast<size_t>(pair1) * M + m] =
                to_bf((gate_cap * tanhf(g1b / gate_cap)) * (1.0f / (1.0f + expf(-g1b))) * (up_cap * tanhf(u1b / up_cap)));
        }
        return;
    }

    if (cnt == 3) {
        const int pair0 = __ldg(members + first + 0);
        const int pair1 = __ldg(members + first + 1);
        const int pair2 = __ldg(members + first + 2);
        const __nv_bfloat16* x0 = x + static_cast<size_t>(pair0 / top_k) * K;
        const __nv_bfloat16* x1 = x + static_cast<size_t>(pair1 / top_k) * K;
        const __nv_bfloat16* x2 = x + static_cast<size_t>(pair2 / top_k) * K;
        float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const int koff = g << 4;
            const uint4 x0_0 = __ldg(reinterpret_cast<const uint4*>(x0 + koff)), x0_1 = __ldg(reinterpret_cast<const uint4*>(x0 + koff + 8));
            const uint4 x1_0 = __ldg(reinterpret_cast<const uint4*>(x1 + koff)), x1_1 = __ldg(reinterpret_cast<const uint4*>(x1 + koff + 8));
            const uint4 x2_0 = __ldg(reinterpret_cast<const uint4*>(x2 + koff)), x2_1 = __ldg(reinterpret_cast<const uint4*>(x2 + koff + 8));
            const float gsc = __fmul_rn(e4m3_v(__ldg(gs + g)), outer);
            const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gc + static_cast<size_t>(g) * 8));
            {
                const float w0 = e2m1_v((gv.x >> 0) & 15u), w1 = e2m1_v((gv.x >> 4) & 15u),
                            w2 = e2m1_v((gv.x >> 8) & 15u), w3 = e2m1_v((gv.x >> 12) & 15u),
                            w4 = e2m1_v((gv.x >> 16) & 15u), w5 = e2m1_v((gv.x >> 20) & 15u),
                            w6 = e2m1_v((gv.x >> 24) & 15u), w7 = e2m1_v((gv.x >> 28) & 15u);
                const float u0 = e2m1_v((gv.y >> 0) & 15u), u1 = e2m1_v((gv.y >> 4) & 15u),
                            u2 = e2m1_v((gv.y >> 8) & 15u), u3 = e2m1_v((gv.y >> 12) & 15u),
                            u4 = e2m1_v((gv.y >> 16) & 15u), u5 = e2m1_v((gv.y >> 20) & 15u),
                            u6 = e2m1_v((gv.y >> 24) & 15u), u7 = e2m1_v((gv.y >> 28) & 15u);
                ag0 = __fmaf_rn(fma8_bf16_u4(x0_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x0_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), gsc, ag0);
                ag1 = __fmaf_rn(fma8_bf16_u4(x1_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x1_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), gsc, ag1);
                ag2 = __fmaf_rn(fma8_bf16_u4(x2_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x2_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), gsc, ag2);
            }
            const float usc = __fmul_rn(e4m3_v(__ldg(us + g)), outer);
            const uint2 uv = __ldg(reinterpret_cast<const uint2*>(uc + static_cast<size_t>(g) * 8));
            {
                const float w0 = e2m1_v((uv.x >> 0) & 15u), w1 = e2m1_v((uv.x >> 4) & 15u),
                            w2 = e2m1_v((uv.x >> 8) & 15u), w3 = e2m1_v((uv.x >> 12) & 15u),
                            w4 = e2m1_v((uv.x >> 16) & 15u), w5 = e2m1_v((uv.x >> 20) & 15u),
                            w6 = e2m1_v((uv.x >> 24) & 15u), w7 = e2m1_v((uv.x >> 28) & 15u);
                const float u0 = e2m1_v((uv.y >> 0) & 15u), u1 = e2m1_v((uv.y >> 4) & 15u),
                            u2 = e2m1_v((uv.y >> 8) & 15u), u3 = e2m1_v((uv.y >> 12) & 15u),
                            u4 = e2m1_v((uv.y >> 16) & 15u), u5 = e2m1_v((uv.y >> 20) & 15u),
                            u6 = e2m1_v((uv.y >> 24) & 15u), u7 = e2m1_v((uv.y >> 28) & 15u);
                au0 = __fmaf_rn(fma8_bf16_u4(x0_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x0_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), usc, au0);
                au1 = __fmaf_rn(fma8_bf16_u4(x1_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x1_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), usc, au1);
                au2 = __fmaf_rn(fma8_bf16_u4(x2_1, u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(x2_0, w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), usc, au2);
            }
        }
        const float gs0 = subwarp_sum_v<W>(ag0, sub_mask), us0 = subwarp_sum_v<W>(au0, sub_mask);
        const float gs1 = subwarp_sum_v<W>(ag1, sub_mask), us1 = subwarp_sum_v<W>(au1, sub_mask);
        const float gs2 = subwarp_sum_v<W>(ag2, sub_mask), us2 = subwarp_sum_v<W>(au2, sub_mask);
        if (sub_lane == 0) {
            const float g0b = bf_round(gs0), u0b = bf_round(us0);
            const float g1b = bf_round(gs1), u1b = bf_round(us1);
            const float g2b = bf_round(gs2), u2b = bf_round(us2);
            act_out[static_cast<size_t>(pair0) * M + m] = to_bf((gate_cap * tanhf(g0b / gate_cap)) * (1.0f / (1.0f + expf(-g0b))) * (up_cap * tanhf(u0b / up_cap)));
            act_out[static_cast<size_t>(pair1) * M + m] = to_bf((gate_cap * tanhf(g1b / gate_cap)) * (1.0f / (1.0f + expf(-g1b))) * (up_cap * tanhf(u1b / up_cap)));
            act_out[static_cast<size_t>(pair2) * M + m] = to_bf((gate_cap * tanhf(g2b / gate_cap)) * (1.0f / (1.0f + expf(-g2b))) * (up_cap * tanhf(u2b / up_cap)));
        }
        return;
    }

    int pairs[16];
    const __nv_bfloat16* xptrs[16];
    float ag[16] = {};
    float au[16] = {};
    for (int r = 0; r < cnt; ++r) {
        pairs[r] = __ldg(members + first + r);
        xptrs[r] = x + static_cast<size_t>(pairs[r] / top_k) * K;
    }
    for (int g = sub_lane; g < num_g16; g += W) {
        const int koff = g << 4;
        const float gsc = __fmul_rn(e4m3_v(__ldg(gs + g)), outer);
        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gc + static_cast<size_t>(g) * 8));
        const float usc = __fmul_rn(e4m3_v(__ldg(us + g)), outer);
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(uc + static_cast<size_t>(g) * 8));

        const float gw0 = e2m1_v((gv.x >> 0) & 15u), gw1 = e2m1_v((gv.x >> 4) & 15u),
                    gw2 = e2m1_v((gv.x >> 8) & 15u), gw3 = e2m1_v((gv.x >> 12) & 15u),
                    gw4 = e2m1_v((gv.x >> 16) & 15u), gw5 = e2m1_v((gv.x >> 20) & 15u),
                    gw6 = e2m1_v((gv.x >> 24) & 15u), gw7 = e2m1_v((gv.x >> 28) & 15u);
        const float gu0 = e2m1_v((gv.y >> 0) & 15u), gu1 = e2m1_v((gv.y >> 4) & 15u),
                    gu2 = e2m1_v((gv.y >> 8) & 15u), gu3 = e2m1_v((gv.y >> 12) & 15u),
                    gu4 = e2m1_v((gv.y >> 16) & 15u), gu5 = e2m1_v((gv.y >> 20) & 15u),
                    gu6 = e2m1_v((gv.y >> 24) & 15u), gu7 = e2m1_v((gv.y >> 28) & 15u);

        const float uw0 = e2m1_v((uv.x >> 0) & 15u), uw1 = e2m1_v((uv.x >> 4) & 15u),
                    uw2 = e2m1_v((uv.x >> 8) & 15u), uw3 = e2m1_v((uv.x >> 12) & 15u),
                    uw4 = e2m1_v((uv.x >> 16) & 15u), uw5 = e2m1_v((uv.x >> 20) & 15u),
                    uw6 = e2m1_v((uv.x >> 24) & 15u), uw7 = e2m1_v((uv.x >> 28) & 15u);
        const float uu0 = e2m1_v((uv.y >> 0) & 15u), uu1 = e2m1_v((uv.y >> 4) & 15u),
                    uu2 = e2m1_v((uv.y >> 8) & 15u), uu3 = e2m1_v((uv.y >> 12) & 15u),
                    uu4 = e2m1_v((uv.y >> 16) & 15u), uu5 = e2m1_v((uv.y >> 20) & 15u),
                    uu6 = e2m1_v((uv.y >> 24) & 15u), uu7 = e2m1_v((uv.y >> 28) & 15u);

        for (int r = 0; r < cnt; ++r) {
            const uint4 x_0 = __ldg(reinterpret_cast<const uint4*>(xptrs[r] + koff));
            const uint4 x_1 = __ldg(reinterpret_cast<const uint4*>(xptrs[r] + koff + 8));
            float dg = fma8_bf16_u4(x_0, gw0, gw1, gw2, gw3, gw4, gw5, gw6, gw7, 0.0f);
            dg = fma8_bf16_u4(x_1, gu0, gu1, gu2, gu3, gu4, gu5, gu6, gu7, dg);
            ag[r] = __fmaf_rn(dg, gsc, ag[r]);

            float du = fma8_bf16_u4(x_0, uw0, uw1, uw2, uw3, uw4, uw5, uw6, uw7, 0.0f);
            du = fma8_bf16_u4(x_1, uu0, uu1, uu2, uu3, uu4, uu5, uu6, uu7, du);
            au[r] = __fmaf_rn(du, usc, au[r]);
        }
    }
    for (int r = 0; r < cnt; ++r) {
        const float gsum = subwarp_sum_v<W>(ag[r], sub_mask);
        const float usum = subwarp_sum_v<W>(au[r], sub_mask);
        if (sub_lane == 0) {
            const float g_bf = bf_round(gsum), u_bf = bf_round(usum);
            act_out[static_cast<size_t>(pairs[r]) * M + m] =
                to_bf((gate_cap * tanhf(g_bf / gate_cap)) * (1.0f / (1.0f + expf(-g_bf))) * (up_cap * tanhf(u_bf / up_cap)));
        }
    }
}

// Kernel C2: Zero-SMEM L1-Broadcast NVFP4 MoE W2 for verify (cnt <= 8, max occupancy!)
__global__ void __launch_bounds__(128) moe_nvfp4_w2_verify_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (row >= N) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    const int num_g16 = K >> 4;
    const size_t er = static_cast<size_t>(e) * N + row;
    const uint8_t* rc = codes + er * (K >> 1);
    const uint8_t* rs = scales + er * num_g16;

    if (cnt == 1) {
        const int pair0 = __ldg(members + first);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        float acc = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const float sc = __fmul_rn(e4m3_v(__ldg(rs + g)), outer);
            const uint2 cv = __ldg(reinterpret_cast<const uint2*>(rc + static_cast<size_t>(g) * 8));
            acc = __fmaf_rn(dot16_nvfp4_ldg(a0 + (g << 4), cv.x, cv.y), sc, acc);
        }
        const float v = subwarp_sum_v<W>(acc, sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v);
        return;
    }

    if (cnt == 2) {
        const int pair0 = __ldg(members + first);
        const int pair1 = __ldg(members + first + 1);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        const __nv_bfloat16* a1 = act + static_cast<size_t>(pair1) * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const int koff = g << 4;
            const float sc = __fmul_rn(e4m3_v(__ldg(rs + g)), outer);
            const uint2 cv = __ldg(reinterpret_cast<const uint2*>(rc + static_cast<size_t>(g) * 8));
            const float w0 = e2m1_v((cv.x >> 0) & 15u), w1 = e2m1_v((cv.x >> 4) & 15u),
                        w2 = e2m1_v((cv.x >> 8) & 15u), w3 = e2m1_v((cv.x >> 12) & 15u),
                        w4 = e2m1_v((cv.x >> 16) & 15u), w5 = e2m1_v((cv.x >> 20) & 15u),
                        w6 = e2m1_v((cv.x >> 24) & 15u), w7 = e2m1_v((cv.x >> 28) & 15u);
            float d0 = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a0 + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
            float d1 = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a1 + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
            const float u0 = e2m1_v((cv.y >> 0) & 15u), u1 = e2m1_v((cv.y >> 4) & 15u),
                        u2 = e2m1_v((cv.y >> 8) & 15u), u3 = e2m1_v((cv.y >> 12) & 15u),
                        u4 = e2m1_v((cv.y >> 16) & 15u), u5 = e2m1_v((cv.y >> 20) & 15u),
                        u6 = e2m1_v((cv.y >> 24) & 15u), u7 = e2m1_v((cv.y >> 28) & 15u);
            d0 = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a0 + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, d0);
            d1 = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a1 + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, d1);
            acc0 = __fmaf_rn(d0, sc, acc0);
            acc1 = __fmaf_rn(d1, sc, acc1);
        }
        const float v0 = subwarp_sum_v<W>(acc0, sub_mask);
        const float v1 = subwarp_sum_v<W>(acc1, sub_mask);
        if (sub_lane == 0) {
            scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v0);
            scratch_w2[static_cast<size_t>(pair1) * N + row] = to_bf(v1);
        }
        return;
    }

    if (cnt == 3) {
        const int pair0 = __ldg(members + first + 0);
        const int pair1 = __ldg(members + first + 1);
        const int pair2 = __ldg(members + first + 2);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        const __nv_bfloat16* a1 = act + static_cast<size_t>(pair1) * K;
        const __nv_bfloat16* a2 = act + static_cast<size_t>(pair2) * K;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int g = sub_lane; g < num_g16; g += W) {
            const int koff = g << 4;
            const float sc = __fmul_rn(e4m3_v(__ldg(rs + g)), outer);
            const uint2 cv = __ldg(reinterpret_cast<const uint2*>(rc + static_cast<size_t>(g) * 8));
            const float w0 = e2m1_v((cv.x >> 0) & 15u), w1 = e2m1_v((cv.x >> 4) & 15u),
                        w2 = e2m1_v((cv.x >> 8) & 15u), w3 = e2m1_v((cv.x >> 12) & 15u),
                        w4 = e2m1_v((cv.x >> 16) & 15u), w5 = e2m1_v((cv.x >> 20) & 15u),
                        w6 = e2m1_v((cv.x >> 24) & 15u), w7 = e2m1_v((cv.x >> 28) & 15u);
            const float u0 = e2m1_v((cv.y >> 0) & 15u), u1 = e2m1_v((cv.y >> 4) & 15u),
                        u2 = e2m1_v((cv.y >> 8) & 15u), u3 = e2m1_v((cv.y >> 12) & 15u),
                        u4 = e2m1_v((cv.y >> 16) & 15u), u5 = e2m1_v((cv.y >> 20) & 15u),
                        u6 = e2m1_v((cv.y >> 24) & 15u), u7 = e2m1_v((cv.y >> 28) & 15u);
            acc0 = __fmaf_rn(fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a0 + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a0 + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), sc, acc0);
            acc1 = __fmaf_rn(fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a1 + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a1 + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), sc, acc1);
            acc2 = __fmaf_rn(fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a2 + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(a2 + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f)), sc, acc2);
        }
        const float v0 = subwarp_sum_v<W>(acc0, sub_mask);
        const float v1 = subwarp_sum_v<W>(acc1, sub_mask);
        const float v2 = subwarp_sum_v<W>(acc2, sub_mask);
        if (sub_lane == 0) {
            scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v0);
            scratch_w2[static_cast<size_t>(pair1) * N + row] = to_bf(v1);
            scratch_w2[static_cast<size_t>(pair2) * N + row] = to_bf(v2);
        }
        return;
    }

    int pairs[16];
    const __nv_bfloat16* aptrs[16];
    float acc[16] = {};
    for (int r = 0; r < cnt; ++r) {
        pairs[r] = __ldg(members + first + r);
        aptrs[r] = act + static_cast<size_t>(pairs[r]) * K;
    }
    for (int g = sub_lane; g < num_g16; g += W) {
        const int koff = g << 4;
        const float sc = __fmul_rn(e4m3_v(__ldg(rs + g)), outer);
        const uint2 cv = __ldg(reinterpret_cast<const uint2*>(rc + static_cast<size_t>(g) * 8));
        const float w0 = e2m1_v((cv.x >> 0) & 15u), w1 = e2m1_v((cv.x >> 4) & 15u),
                    w2 = e2m1_v((cv.x >> 8) & 15u), w3 = e2m1_v((cv.x >> 12) & 15u),
                    w4 = e2m1_v((cv.x >> 16) & 15u), w5 = e2m1_v((cv.x >> 20) & 15u),
                    w6 = e2m1_v((cv.x >> 24) & 15u), w7 = e2m1_v((cv.x >> 28) & 15u);
        const float u0 = e2m1_v((cv.y >> 0) & 15u), u1 = e2m1_v((cv.y >> 4) & 15u),
                    u2 = e2m1_v((cv.y >> 8) & 15u), u3 = e2m1_v((cv.y >> 12) & 15u),
                    u4 = e2m1_v((cv.y >> 16) & 15u), u5 = e2m1_v((cv.y >> 20) & 15u),
                    u6 = e2m1_v((cv.y >> 24) & 15u), u7 = e2m1_v((cv.y >> 28) & 15u);
        for (int r = 0; r < cnt; ++r) {
            float d = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(aptrs[r] + koff)), w0, w1, w2, w3, w4, w5, w6, w7, 0.0f);
            d = fma8_bf16_u4(__ldg(reinterpret_cast<const uint4*>(aptrs[r] + koff + 8)), u0, u1, u2, u3, u4, u5, u6, u7, d);
            acc[r] = __fmaf_rn(d, sc, acc[r]);
        }
    }
    for (int r = 0; r < cnt; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pairs[r]) * N + row] = to_bf(v);
    }
}

// Kernel D1: Zero-SMEM L1-Broadcast NF3_G32 MoE W13+SwiGLU for verify (cnt <= 8, max occupancy!)
__global__ void __launch_bounds__(128) moe_nf3_w13_swiglu_verify_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer,
    __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (m >= M) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const float out_sc = __ldg(outer + e);
    const int num_g = K >> 5;
    const size_t base_row = static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m);
    const uint32_t* glo = lo2 + base_row * (K >> 4);
    const uint32_t* ghi = hi1 + base_row * num_g;
    const uint8_t* gsc = scales + base_row * num_g;
    const uint32_t* ulo = lo2 + (base_row + 1) * (K >> 4);
    const uint32_t* uhi = hi1 + (base_row + 1) * num_g;
    const uint8_t* usc = scales + (base_row + 1) * num_g;

    if (cnt == 1) {
        const int pair0 = __ldg(members + first);
        const __nv_bfloat16* x0 = x + static_cast<size_t>(pair0 / top_k) * K;
        float ag = 0.0f, au = 0.0f;
        for (int g = sub_lane; g < num_g; g += W) {
            const int koff = g << 5;
            const float sc_g = __fmul_rn(e4m3_v(__ldg(gsc + g)), out_sc);
            const uint2 gl2 = __ldg(reinterpret_cast<const uint2*>(glo + static_cast<size_t>(g) * 2));
            const uint32_t gh = __ldg(ghi + g);
            ag = __fmaf_rn(dot32_nf3_ldg(x0 + koff, gl2, gh), sc_g, ag);
            const float sc_u = __fmul_rn(e4m3_v(__ldg(usc + g)), out_sc);
            const uint2 ul2 = __ldg(reinterpret_cast<const uint2*>(ulo + static_cast<size_t>(g) * 2));
            const uint32_t uh = __ldg(uhi + g);
            au = __fmaf_rn(dot32_nf3_ldg(x0 + koff, ul2, uh), sc_u, au);
        }
        const float gsum = subwarp_sum_v<W>(ag, sub_mask);
        const float usum = subwarp_sum_v<W>(au, sub_mask);
        if (sub_lane == 0) {
            const float g_bf = bf_round(gsum), u_bf = bf_round(usum);
            act_out[static_cast<size_t>(pair0) * M + m] =
                to_bf((gate_cap * tanhf(g_bf / gate_cap)) * (1.0f / (1.0f + expf(-g_bf))) * (up_cap * tanhf(u_bf / up_cap)));
        }
        return;
    }

    if (cnt == 2) {
        const int pair0 = __ldg(members + first);
        const int pair1 = __ldg(members + first + 1);
        const __nv_bfloat16* x0 = x + static_cast<size_t>(pair0 / top_k) * K;
        const __nv_bfloat16* x1 = x + static_cast<size_t>(pair1 / top_k) * K;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (int g = sub_lane; g < num_g; g += W) {
            const int koff = g << 5;
            const float sc_g = __fmul_rn(e4m3_v(__ldg(gsc + g)), out_sc);
            const uint2 gl2 = __ldg(reinterpret_cast<const uint2*>(glo + static_cast<size_t>(g) * 2));
            const uint32_t gh = __ldg(ghi + g);
            accum32_nf3_pair(x0 + koff, x1 + koff, gl2, gh, sc_g, ag0, ag1);
            const float sc_u = __fmul_rn(e4m3_v(__ldg(usc + g)), out_sc);
            const uint2 ul2 = __ldg(reinterpret_cast<const uint2*>(ulo + static_cast<size_t>(g) * 2));
            const uint32_t uh = __ldg(uhi + g);
            accum32_nf3_pair(x0 + koff, x1 + koff, ul2, uh, sc_u, au0, au1);
        }
        const float gs0 = subwarp_sum_v<W>(ag0, sub_mask), us0 = subwarp_sum_v<W>(au0, sub_mask);
        const float gs1 = subwarp_sum_v<W>(ag1, sub_mask), us1 = subwarp_sum_v<W>(au1, sub_mask);
        if (sub_lane == 0) {
            const float g0b = bf_round(gs0), u0b = bf_round(us0);
            const float g1b = bf_round(gs1), u1b = bf_round(us1);
            act_out[static_cast<size_t>(pair0) * M + m] =
                to_bf((gate_cap * tanhf(g0b / gate_cap)) * (1.0f / (1.0f + expf(-g0b))) * (up_cap * tanhf(u0b / up_cap)));
            act_out[static_cast<size_t>(pair1) * M + m] =
                to_bf((gate_cap * tanhf(g1b / gate_cap)) * (1.0f / (1.0f + expf(-g1b))) * (up_cap * tanhf(u1b / up_cap)));
        }
        return;
    }

    int pairs[16];
    const __nv_bfloat16* xptrs[16];
    float ag[16] = {};
    float au[16] = {};
    for (int r = 0; r < cnt; ++r) {
        pairs[r] = __ldg(members + first + r);
        xptrs[r] = x + static_cast<size_t>(pairs[r] / top_k) * K;
    }
    for (int g = sub_lane; g < num_g; g += W) {
        const int koff = g << 5;
        const float sc_g = __fmul_rn(e4m3_v(__ldg(gsc + g)), out_sc);
        const uint2 gl2 = __ldg(reinterpret_cast<const uint2*>(glo + static_cast<size_t>(g) * 2));
        const uint32_t gh = __ldg(ghi + g);
        const float sc_u = __fmul_rn(e4m3_v(__ldg(usc + g)), out_sc);
        const uint2 ul2 = __ldg(reinterpret_cast<const uint2*>(ulo + static_cast<size_t>(g) * 2));
        const uint32_t uh = __ldg(uhi + g);
        for (int r = 0; r < cnt; ++r) {
            const uint4* xr8 = reinterpret_cast<const uint4*>(xptrs[r] + koff);
            float lg = 0.0f, lu = 0.0f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 xv0 = __ldg(xr8 + 2 * p);
                const uint4 xv1 = __ldg(xr8 + 2 * p + 1);
                const uint32_t glw = (p == 0) ? gl2.x : gl2.y;
                const uint32_t ulw = (p == 0) ? ul2.x : ul2.y;
                const int hbase = p * 16;
                lg = fma8_bf16_u4(
                    xv0,
                    nf3_v(((glw >> 0) & 3u) | (((gh >> (hbase + 0)) & 1u) << 2)),
                    nf3_v(((glw >> 2) & 3u) | (((gh >> (hbase + 1)) & 1u) << 2)),
                    nf3_v(((glw >> 4) & 3u) | (((gh >> (hbase + 2)) & 1u) << 2)),
                    nf3_v(((glw >> 6) & 3u) | (((gh >> (hbase + 3)) & 1u) << 2)),
                    nf3_v(((glw >> 8) & 3u) | (((gh >> (hbase + 4)) & 1u) << 2)),
                    nf3_v(((glw >> 10) & 3u) | (((gh >> (hbase + 5)) & 1u) << 2)),
                    nf3_v(((glw >> 12) & 3u) | (((gh >> (hbase + 6)) & 1u) << 2)),
                    nf3_v(((glw >> 14) & 3u) | (((gh >> (hbase + 7)) & 1u) << 2)),
                    lg);
                lg = fma8_bf16_u4(
                    xv1,
                    nf3_v(((glw >> 16) & 3u) | (((gh >> (hbase + 8)) & 1u) << 2)),
                    nf3_v(((glw >> 18) & 3u) | (((gh >> (hbase + 9)) & 1u) << 2)),
                    nf3_v(((glw >> 20) & 3u) | (((gh >> (hbase + 10)) & 1u) << 2)),
                    nf3_v(((glw >> 22) & 3u) | (((gh >> (hbase + 11)) & 1u) << 2)),
                    nf3_v(((glw >> 24) & 3u) | (((gh >> (hbase + 12)) & 1u) << 2)),
                    nf3_v(((glw >> 26) & 3u) | (((gh >> (hbase + 13)) & 1u) << 2)),
                    nf3_v(((glw >> 28) & 3u) | (((gh >> (hbase + 14)) & 1u) << 2)),
                    nf3_v(((glw >> 30) & 3u) | (((gh >> (hbase + 15)) & 1u) << 2)),
                    lg);
                lu = fma8_bf16_u4(
                    xv0,
                    nf3_v(((ulw >> 0) & 3u) | (((uh >> (hbase + 0)) & 1u) << 2)),
                    nf3_v(((ulw >> 2) & 3u) | (((uh >> (hbase + 1)) & 1u) << 2)),
                    nf3_v(((ulw >> 4) & 3u) | (((uh >> (hbase + 2)) & 1u) << 2)),
                    nf3_v(((ulw >> 6) & 3u) | (((uh >> (hbase + 3)) & 1u) << 2)),
                    nf3_v(((ulw >> 8) & 3u) | (((uh >> (hbase + 4)) & 1u) << 2)),
                    nf3_v(((ulw >> 10) & 3u) | (((uh >> (hbase + 5)) & 1u) << 2)),
                    nf3_v(((ulw >> 12) & 3u) | (((uh >> (hbase + 6)) & 1u) << 2)),
                    nf3_v(((ulw >> 14) & 3u) | (((uh >> (hbase + 7)) & 1u) << 2)),
                    lu);
                lu = fma8_bf16_u4(
                    xv1,
                    nf3_v(((ulw >> 16) & 3u) | (((uh >> (hbase + 8)) & 1u) << 2)),
                    nf3_v(((ulw >> 18) & 3u) | (((uh >> (hbase + 9)) & 1u) << 2)),
                    nf3_v(((ulw >> 20) & 3u) | (((uh >> (hbase + 10)) & 1u) << 2)),
                    nf3_v(((ulw >> 22) & 3u) | (((uh >> (hbase + 11)) & 1u) << 2)),
                    nf3_v(((ulw >> 24) & 3u) | (((uh >> (hbase + 12)) & 1u) << 2)),
                    nf3_v(((ulw >> 26) & 3u) | (((uh >> (hbase + 13)) & 1u) << 2)),
                    nf3_v(((ulw >> 28) & 3u) | (((uh >> (hbase + 14)) & 1u) << 2)),
                    nf3_v(((ulw >> 30) & 3u) | (((uh >> (hbase + 15)) & 1u) << 2)),
                    lu);
            }
            ag[r] = __fmaf_rn(lg, sc_g, ag[r]);
            au[r] = __fmaf_rn(lu, sc_u, au[r]);
        }
    }
    for (int r = 0; r < cnt; ++r) {
        const float gsum = subwarp_sum_v<W>(ag[r], sub_mask);
        const float usum = subwarp_sum_v<W>(au[r], sub_mask);
        if (sub_lane == 0) {
            const float g_bf = bf_round(gsum), u_bf = bf_round(usum);
            act_out[static_cast<size_t>(pairs[r]) * M + m] =
                to_bf((gate_cap * tanhf(g_bf / gate_cap)) * (1.0f / (1.0f + expf(-g_bf))) * (up_cap * tanhf(u_bf / up_cap)));
        }
    }
}

// Kernel D2: Zero-SMEM L1-Broadcast NF3_G32 MoE W2 for verify (cnt <= 8, 32 rows/block, max occupancy!)
__global__ void __launch_bounds__(128) moe_nf3_w2_verify_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= __ldg(item_count)) return;

    constexpr int W = 4;  // 36 groups / 4 = 9 exact! 32 rows/block!
    const int sub_in_blk = threadIdx.x >> 2;
    const int sub_in_warp = (threadIdx.x & 31) >> 2;
    const int sub_lane = threadIdx.x & 3;
    const unsigned sub_mask = 0xfu << (sub_in_warp * 4);
    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;
    if (row >= N) return;

    const int e = __ldg(items + 3 * it + 0);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);

    const float out_sc = __ldg(outer + e);
    const int num_g = K >> 5;
    const size_t er = static_cast<size_t>(e) * N + row;
    const uint32_t* rlo = lo2 + er * (K >> 4);
    const uint32_t* rhi = hi1 + er * num_g;
    const uint8_t* rsc = scales + er * num_g;

    if (cnt == 1) {
        const int pair0 = __ldg(members + first);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        float acc = 0.0f;
        for (int g = sub_lane; g < num_g; g += W) {
            const float sc = __fmul_rn(e4m3_v(__ldg(rsc + g)), out_sc);
            const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(rlo + static_cast<size_t>(g) * 2));
            const uint32_t h = __ldg(rhi + g);
            acc = __fmaf_rn(dot32_nf3_ldg(a0 + (g << 5), l2, h), sc, acc);
        }
        const float v = subwarp_sum_v<W>(acc, sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v);
        return;
    }

    if (cnt == 2) {
        const int pair0 = __ldg(members + first);
        const int pair1 = __ldg(members + first + 1);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        const __nv_bfloat16* a1 = act + static_cast<size_t>(pair1) * K;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = sub_lane; g < num_g; g += W) {
            const int koff = g << 5;
            const float sc = __fmul_rn(e4m3_v(__ldg(rsc + g)), out_sc);
            const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(rlo + static_cast<size_t>(g) * 2));
            const uint32_t h = __ldg(rhi + g);
            accum32_nf3_pair(a0 + koff, a1 + koff, l2, h, sc, acc0, acc1);
        }
        const float v0 = subwarp_sum_v<W>(acc0, sub_mask);
        const float v1 = subwarp_sum_v<W>(acc1, sub_mask);
        if (sub_lane == 0) {
            scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v0);
            scratch_w2[static_cast<size_t>(pair1) * N + row] = to_bf(v1);
        }
        return;
    }

    if (cnt == 3) {
        const int pair0 = __ldg(members + first + 0);
        const int pair1 = __ldg(members + first + 1);
        const int pair2 = __ldg(members + first + 2);
        const __nv_bfloat16* a0 = act + static_cast<size_t>(pair0) * K;
        const __nv_bfloat16* a1 = act + static_cast<size_t>(pair1) * K;
        const __nv_bfloat16* a2 = act + static_cast<size_t>(pair2) * K;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        for (int g = sub_lane; g < num_g; g += W) {
            const int koff = g << 5;
            const float sc = __fmul_rn(e4m3_v(__ldg(rsc + g)), out_sc);
            const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(rlo + static_cast<size_t>(g) * 2));
            const uint32_t h = __ldg(rhi + g);
            accum32_nf3_pair(a0 + koff, a1 + koff, l2, h, sc, acc0, acc1);
            acc2 = __fmaf_rn(dot32_nf3_ldg(a2 + koff, l2, h), sc, acc2);
        }
        const float v0 = subwarp_sum_v<W>(acc0, sub_mask);
        const float v1 = subwarp_sum_v<W>(acc1, sub_mask);
        const float v2 = subwarp_sum_v<W>(acc2, sub_mask);
        if (sub_lane == 0) {
            scratch_w2[static_cast<size_t>(pair0) * N + row] = to_bf(v0);
            scratch_w2[static_cast<size_t>(pair1) * N + row] = to_bf(v1);
            scratch_w2[static_cast<size_t>(pair2) * N + row] = to_bf(v2);
        }
        return;
    }

    int pairs[16];
    const __nv_bfloat16* aptrs[16];
    float acc[16] = {};
    for (int r = 0; r < cnt; ++r) {
        pairs[r] = __ldg(members + first + r);
        aptrs[r] = act + static_cast<size_t>(pairs[r]) * K;
    }
    for (int g = sub_lane; g < num_g; g += W) {
        const int koff = g << 5;
        const float sc = __fmul_rn(e4m3_v(__ldg(rsc + g)), out_sc);
        const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(rlo + static_cast<size_t>(g) * 2));
        const uint32_t h = __ldg(rhi + g);
        for (int r = 0; r < cnt; ++r) {
            acc[r] = __fmaf_rn(dot32_nf3_ldg(aptrs[r] + koff, l2, h), sc, acc[r]);
        }
    }
    for (int r = 0; r < cnt; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pairs[r]) * N + row] = to_bf(v);
    }
}

// ---- perf/pw-kmoe: FP32 MoE kernels of decode launches with 1..15 rows, second generation ----
// Same output bits as the moe_*_verify kernels above and as the 1-row decode kernels of ink4060_kernels.cu: the same
// FP32 operations in the same order and the same reduction trees:
//   local_g = FMA chain over the weights of group g in index order from 0.0f; acc_lane = fma(local_g, sc_g, acc_lane)
//   for g = lane, lane + W, ...; row value = xor-shuffle tree over the W lanes; SwiGLU on the bf16-rounded sums.
// Items: 1..16 rows (plan tile 16); the verify launchers pass every launch here, so also the rounds of 16 rows and
// more that INK4060_MOE16=verify sends to them.
// What is different (the reference kernels spend 14..17 instructions on the decode of each weight): the weights come
// from a shared-memory table (one load gives 2 decoded weights), the group scale comes from a table that holds
// fmul(e4m3(byte), outer) of the item, the row count of an item is a template value (accumulators in registers,
// no stack arrays), and the SwiGLU of row r runs in lane r (all rows at one time).

__device__ __forceinline__ uint2 kmoe_lut8(const uint2* __restrict__ lut, uint32_t w, int i) {
    const uint32_t off = (i == 0) ? ((w << 3) & 0x7f8u) : ((w >> (8 * i - 3)) & 0x7f8u);
    return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(lut) + off);
}

// NF3 pair j (0..3) of a block of 8 weights: lo bits at lsh + 4 j of lw, hi bits at hsh + 2 j of hi.
// Table index = lo nibble | hi pair << 4.
__device__ __forceinline__ uint2 kmoe_lut_nf3(const uint2* __restrict__ lut, uint32_t lw, uint32_t hi, int lsh, int hsh) {
    const uint32_t a = (lsh >= 3) ? ((lw >> (lsh - 3)) & 0x78u) : ((lw << (3 - lsh)) & 0x78u);
    const uint32_t b = (hsh >= 7) ? ((hi >> (hsh - 7)) & 0x180u) : ((hi << (7 - hsh)) & 0x180u);
    return *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(lut) + (a | b));
}

__device__ __forceinline__ float kmoe_fma8(uint4 u, uint2 p0, uint2 p1, uint2 p2, uint2 p3, float acc) {
    return fma8_bf16_u4(u, __uint_as_float(p0.x), __uint_as_float(p0.y), __uint_as_float(p1.x), __uint_as_float(p1.y),
                        __uint_as_float(p2.x), __uint_as_float(p2.y), __uint_as_float(p3.x), __uint_as_float(p3.y), acc);
}

__device__ __forceinline__ void kmoe_init_nvfp4(uint2* __restrict__ lut, float* __restrict__ sclut, float outer) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        lut[i] = make_uint2(__float_as_uint(e2m1_v(i & 15)), __float_as_uint(e2m1_v(i >> 4)));
        sclut[i] = __fmul_rn(e4m3_v(static_cast<uint32_t>(i)), outer);
    }
    __syncthreads();
}

__device__ __forceinline__ void kmoe_init_nf3(uint2* __restrict__ lut, float* __restrict__ sclut, float outer) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (i < 64) {
            lut[i] = make_uint2(__float_as_uint(nf3_v((i & 3) | (((i >> 4) & 1) << 2))),
                                __float_as_uint(nf3_v(((i >> 2) & 3) | (((i >> 5) & 1) << 2))));
        }
        sclut[i] = __fmul_rn(e4m3_v(static_cast<uint32_t>(i)), outer);
    }
    __syncthreads();
}

__device__ __forceinline__ float kmoe_swiglu(float gsum, float usum, float gate_cap, float up_cap) {
    const float g_bf = bf_round(gsum), u_bf = bf_round(usum);
    return (gate_cap * tanhf(g_bf / gate_cap)) * (1.0f / (1.0f + expf(-g_bf))) * (up_cap * tanhf(u_bf / up_cap));
}

// ---------------------------------------------------------------------------------------------------------------
// NVFP4 W13 + SwiGLU, CNT rows of one item (CNT <= 8). mem == nullptr: direct mode (pair = pair0).
template <int CNT>
__device__ __forceinline__ void kmoe_nvfp4_w13_run(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ mem, int pair0,
    const uint8_t* __restrict__ gc, const uint8_t* __restrict__ gs, const uint8_t* __restrict__ uc, const uint8_t* __restrict__ us,
    const uint2* __restrict__ lut, const float* __restrict__ sclut, __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, int m, int sub_lane, unsigned sub_mask, float gate_cap, float up_cap) {
    constexpr int W = 8;
    int pairs[CNT];
    uint32_t xo[CNT];   // element offset of the activation row: 32 bits are enough below 2^32 / K rows (W2: pairs)
    float ag[CNT], au[CNT];
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        pairs[r] = mem ? __ldg(mem + r) : pair0;
        xo[r] = static_cast<uint32_t>(pairs[r] / top_k) * static_cast<uint32_t>(K);
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    const int num_g16 = K >> 4;
    for (int g = sub_lane; g < num_g16; g += W) {
        const uint32_t koff = static_cast<uint32_t>(g) << 4;
        const float gsc = sclut[__ldg(gs + g)];
        const float usc = sclut[__ldg(us + g)];
        const uint2 gv = __ldg(reinterpret_cast<const uint2*>(gc + static_cast<size_t>(g) * 8));
        const uint2 uv = __ldg(reinterpret_cast<const uint2*>(uc + static_cast<size_t>(g) * 8));
        float lg[CNT], lu[CNT];
#pragma unroll
        for (int r = 0; r < CNT; ++r) { lg[r] = 0.0f; lu[r] = 0.0f; }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t gw = h ? gv.y : gv.x, uw = h ? uv.y : uv.x;
            const uint2 g0 = kmoe_lut8(lut, gw, 0), g1 = kmoe_lut8(lut, gw, 1), g2 = kmoe_lut8(lut, gw, 2), g3 = kmoe_lut8(lut, gw, 3);
            const uint2 u0 = kmoe_lut8(lut, uw, 0), u1 = kmoe_lut8(lut, uw, 1), u2 = kmoe_lut8(lut, uw, 2), u3 = kmoe_lut8(lut, uw, 3);
#pragma unroll
            for (int r = 0; r < CNT; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + xo[r] + koff + 8 * h));
                lg[r] = kmoe_fma8(xv, g0, g1, g2, g3, lg[r]);
                lu[r] = kmoe_fma8(xv, u0, u1, u2, u3, lu[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < CNT; ++r) {
            ag[r] = __fmaf_rn(lg[r], gsc, ag[r]);
            au[r] = __fmaf_rn(lu[r], usc, au[r]);
        }
    }
    float sel_g = 0.0f, sel_u = 0.0f;
    int sel_pair = 0;
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        const float gsum = subwarp_sum_v<W>(ag[r], sub_mask);
        const float usum = subwarp_sum_v<W>(au[r], sub_mask);
        if (sub_lane == r) { sel_g = gsum; sel_u = usum; sel_pair = pairs[r]; }
    }
    if (sub_lane < CNT) {
        const float v = kmoe_swiglu(sel_g, sel_u, gate_cap, up_cap);
        act_out[static_cast<size_t>(sel_pair) * M + m] = to_bf(v);
    }
}

template <int CNT>
__device__ __forceinline__ void kmoe_nvfp4_w2_run(
    const __nv_bfloat16* __restrict__ act, const int32_t* __restrict__ mem, int pair0,
    const uint8_t* __restrict__ rc, const uint8_t* __restrict__ rs,
    const uint2* __restrict__ lut, const float* __restrict__ sclut, __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K, int row, int sub_lane, unsigned sub_mask) {
    constexpr int W = 8;
    int pairs[CNT];
    uint32_t xo[CNT];
    float acc[CNT];
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        pairs[r] = mem ? __ldg(mem + r) : pair0;
        xo[r] = static_cast<uint32_t>(pairs[r]) * static_cast<uint32_t>(K);
        acc[r] = 0.0f;
    }
    const int num_g16 = K >> 4;
    for (int g = sub_lane; g < num_g16; g += W) {
        const uint32_t koff = static_cast<uint32_t>(g) << 4;
        const float sc = sclut[__ldg(rs + g)];
        const uint2 cv = __ldg(reinterpret_cast<const uint2*>(rc + static_cast<size_t>(g) * 8));
        float d[CNT];
#pragma unroll
        for (int r = 0; r < CNT; ++r) d[r] = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w = h ? cv.y : cv.x;
            const uint2 p0 = kmoe_lut8(lut, w, 0), p1 = kmoe_lut8(lut, w, 1), p2 = kmoe_lut8(lut, w, 2), p3 = kmoe_lut8(lut, w, 3);
#pragma unroll
            for (int r = 0; r < CNT; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(act + xo[r] + koff + 8 * h));
                d[r] = kmoe_fma8(xv, p0, p1, p2, p3, d[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < CNT; ++r) acc[r] = __fmaf_rn(d[r], sc, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pairs[r]) * N + row] = to_bf(v);
    }
}

// NF3: 32 weights for each group; quarter q (8 weights): lo word lo.x (q < 2) or lo.y, lo shift 16 (q & 1), hi shift 8 q.
template <int CNT>
__device__ __forceinline__ void kmoe_nf3_w13_run(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ mem, int pair0,
    const uint32_t* __restrict__ glo, const uint32_t* __restrict__ ghi, const uint8_t* __restrict__ gsc_p,
    const uint32_t* __restrict__ ulo, const uint32_t* __restrict__ uhi, const uint8_t* __restrict__ usc_p,
    const uint2* __restrict__ lut, const float* __restrict__ sclut, __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, int m, int sub_lane, unsigned sub_mask, float gate_cap, float up_cap) {
    constexpr int W = 8;
    int pairs[CNT];
    uint32_t xo[CNT];
    float ag[CNT], au[CNT];
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        pairs[r] = mem ? __ldg(mem + r) : pair0;
        xo[r] = static_cast<uint32_t>(pairs[r] / top_k) * static_cast<uint32_t>(K);
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    const int num_g = K >> 5;
    for (int g = sub_lane; g < num_g; g += W) {
        const uint32_t koff = static_cast<uint32_t>(g) << 5;
        const float sc_g = sclut[__ldg(gsc_p + g)];
        const uint2 gl2 = __ldg(reinterpret_cast<const uint2*>(glo + static_cast<size_t>(g) * 2));
        const uint32_t gh = __ldg(ghi + g);
        const float sc_u = sclut[__ldg(usc_p + g)];
        const uint2 ul2 = __ldg(reinterpret_cast<const uint2*>(ulo + static_cast<size_t>(g) * 2));
        const uint32_t uh = __ldg(uhi + g);
        float lg[CNT], lu[CNT];
#pragma unroll
        for (int r = 0; r < CNT; ++r) { lg[r] = 0.0f; lu[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t glw = (q < 2) ? gl2.x : gl2.y, ulw = (q < 2) ? ul2.x : ul2.y;
            const int lsh = 16 * (q & 1), hsh = 8 * q;
            const uint2 g0 = kmoe_lut_nf3(lut, glw, gh, lsh + 0, hsh + 0), g1 = kmoe_lut_nf3(lut, glw, gh, lsh + 4, hsh + 2),
                        g2 = kmoe_lut_nf3(lut, glw, gh, lsh + 8, hsh + 4), g3 = kmoe_lut_nf3(lut, glw, gh, lsh + 12, hsh + 6);
            const uint2 u0 = kmoe_lut_nf3(lut, ulw, uh, lsh + 0, hsh + 0), u1 = kmoe_lut_nf3(lut, ulw, uh, lsh + 4, hsh + 2),
                        u2 = kmoe_lut_nf3(lut, ulw, uh, lsh + 8, hsh + 4), u3 = kmoe_lut_nf3(lut, ulw, uh, lsh + 12, hsh + 6);
#pragma unroll
            for (int r = 0; r < CNT; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + xo[r] + koff + 8 * q));
                lg[r] = kmoe_fma8(xv, g0, g1, g2, g3, lg[r]);
                lu[r] = kmoe_fma8(xv, u0, u1, u2, u3, lu[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < CNT; ++r) {
            ag[r] = __fmaf_rn(lg[r], sc_g, ag[r]);
            au[r] = __fmaf_rn(lu[r], sc_u, au[r]);
        }
    }
    float sel_g = 0.0f, sel_u = 0.0f;
    int sel_pair = 0;
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        const float gsum = subwarp_sum_v<W>(ag[r], sub_mask);
        const float usum = subwarp_sum_v<W>(au[r], sub_mask);
        if (sub_lane == r) { sel_g = gsum; sel_u = usum; sel_pair = pairs[r]; }
    }
    if (sub_lane < CNT) {
        const float v = kmoe_swiglu(sel_g, sel_u, gate_cap, up_cap);
        act_out[static_cast<size_t>(sel_pair) * M + m] = to_bf(v);
    }
}

template <int CNT>
__device__ __forceinline__ void kmoe_nf3_w2_run(
    const __nv_bfloat16* __restrict__ act, const int32_t* __restrict__ mem, int pair0,
    const uint32_t* __restrict__ rlo, const uint32_t* __restrict__ rhi, const uint8_t* __restrict__ rsc,
    const uint2* __restrict__ lut, const float* __restrict__ sclut, __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K, int row, int sub_lane, unsigned sub_mask) {
    constexpr int W = 4;
    int pairs[CNT];
    uint32_t xo[CNT];
    float acc[CNT];
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        pairs[r] = mem ? __ldg(mem + r) : pair0;
        xo[r] = static_cast<uint32_t>(pairs[r]) * static_cast<uint32_t>(K);
        acc[r] = 0.0f;
    }
    const int num_g = K >> 5;
    for (int g = sub_lane; g < num_g; g += W) {
        const uint32_t koff = static_cast<uint32_t>(g) << 5;
        const float sc = sclut[__ldg(rsc + g)];
        const uint2 l2 = __ldg(reinterpret_cast<const uint2*>(rlo + static_cast<size_t>(g) * 2));
        const uint32_t hh = __ldg(rhi + g);
        float d[CNT];
#pragma unroll
        for (int r = 0; r < CNT; ++r) d[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t lw = (q < 2) ? l2.x : l2.y;
            const int lsh = 16 * (q & 1), hsh = 8 * q;
            const uint2 p0 = kmoe_lut_nf3(lut, lw, hh, lsh + 0, hsh + 0), p1 = kmoe_lut_nf3(lut, lw, hh, lsh + 4, hsh + 2),
                        p2 = kmoe_lut_nf3(lut, lw, hh, lsh + 8, hsh + 4), p3 = kmoe_lut_nf3(lut, lw, hh, lsh + 12, hsh + 6);
#pragma unroll
            for (int r = 0; r < CNT; ++r) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(act + xo[r] + koff + 8 * q));
                d[r] = kmoe_fma8(xv, p0, p1, p2, p3, d[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < CNT; ++r) acc[r] = __fmaf_rn(d[r], sc, acc[r]);
    }
#pragma unroll
    for (int r = 0; r < CNT; ++r) {
        const float v = subwarp_sum_v<W>(acc[r], sub_mask);
        if (sub_lane == 0) scratch_w2[static_cast<size_t>(pairs[r]) * N + row] = to_bf(v);
    }
}

// Row counts above 8 (items of 9..16 rows): a second pass over the weights of the item (the result of a row does
// not depend on the other rows).
#define KMOE_DISPATCH(FN, ...)                                                    \
    for (int off = 0; off < cnt; off += 8) {                                      \
        const int32_t* mp = mem0 ? mem0 + off : nullptr;                          \
        const int n = cnt - off;                                                  \
        if (n >= 8) { FN<8>(__VA_ARGS__); continue; }                             \
        switch (n) {                                                              \
            case 1: FN<1>(__VA_ARGS__); break;                                    \
            case 2: FN<2>(__VA_ARGS__); break;                                    \
            case 3: FN<3>(__VA_ARGS__); break;                                    \
            case 4: FN<4>(__VA_ARGS__); break;                                    \
            case 5: FN<5>(__VA_ARGS__); break;                                    \
            case 6: FN<6>(__VA_ARGS__); break;                                    \
            default: FN<7>(__VA_ARGS__); break;                                   \
        }                                                                         \
    }

// The item of a block. item_count == nullptr: direct mode of the 1-row decode step (items = the pick list, item it
// = slot it, one row, pair = it).
#define KMOE_ITEM                                                                 \
    const int it = static_cast<int>(blockIdx.y);                                  \
    int e, first = 0, cnt = 1;                                                    \
    if (item_count) {                                                             \
        if (it >= __ldg(item_count)) return;                                      \
        e = __ldg(items + 3 * it + 0);                                            \
        first = __ldg(items + 3 * it + 1);                                        \
        cnt = __ldg(items + 3 * it + 2);                                          \
    } else {                                                                      \
        e = __ldg(items + it);                                                    \
    }                                                                             \
    const int32_t* mem0 = item_count ? members + first : nullptr;

// Grid ((rows + 15) / 16, max_items) as the verify kernels ((rows + 31) / 32 for NF3 W2); one block = one item x 16 rows.
__global__ void __launch_bounds__(128) kmoe_nvfp4_w13_kernel(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ amax, const float* __restrict__ outer_den, __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    __shared__ uint2 lut[256];
    __shared__ float sclut[256];
    KMOE_ITEM
    kmoe_init_nvfp4(lut, sclut, __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den))));
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (m >= M) return;
    const int num_g16 = K >> 4;
    const size_t base_row = static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m);
    const uint8_t* gc = codes + base_row * (K >> 1);
    const uint8_t* gs = scales + base_row * num_g16;
    const uint8_t* uc = codes + (base_row + 1) * (K >> 1);
    const uint8_t* us = scales + (base_row + 1) * num_g16;
    KMOE_DISPATCH(kmoe_nvfp4_w13_run, x, mp, it, gc, gs, uc, us, lut, sclut, act_out, top_k, M, K, m, sub_lane, sub_mask, gate_cap, up_cap)
}

__global__ void __launch_bounds__(128) kmoe_nvfp4_w2_kernel(
    const __nv_bfloat16* __restrict__ act, const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ amax, const float* __restrict__ outer_den, __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    __shared__ uint2 lut[256];
    __shared__ float sclut[256];
    KMOE_ITEM
    kmoe_init_nvfp4(lut, sclut, __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den))));
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (row >= N) return;
    const int num_g16 = K >> 4;
    const size_t er = static_cast<size_t>(e) * N + row;
    const uint8_t* rc = codes + er * (K >> 1);
    const uint8_t* rs = scales + er * num_g16;
    KMOE_DISPATCH(kmoe_nvfp4_w2_run, act, mp, it, rc, rs, lut, sclut, scratch_w2, N, K, row, sub_lane, sub_mask)
}

__global__ void __launch_bounds__(128) kmoe_nf3_w13_kernel(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, const uint32_t* __restrict__ lo2, const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales, const float* __restrict__ outer, __nv_bfloat16* __restrict__ act_out,
    int top_k, int M, int K, float gate_cap, float up_cap) {
    __shared__ uint2 lut[64];
    __shared__ float sclut[256];
    KMOE_ITEM
    kmoe_init_nf3(lut, sclut, __ldg(outer + e));
    const int sub_in_blk = threadIdx.x >> 3;
    const int sub_in_warp = (threadIdx.x & 31) >> 3;
    const int sub_lane = threadIdx.x & 7;
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);
    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (m >= M) return;
    const int num_g = K >> 5;
    const size_t base_row = static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m);
    const uint32_t* glo = lo2 + base_row * (K >> 4);
    const uint32_t* ghi = hi1 + base_row * num_g;
    const uint8_t* gsc = scales + base_row * num_g;
    const uint32_t* ulo = lo2 + (base_row + 1) * (K >> 4);
    const uint32_t* uhi = hi1 + (base_row + 1) * num_g;
    const uint8_t* usc = scales + (base_row + 1) * num_g;
    KMOE_DISPATCH(kmoe_nf3_w13_run, x, mp, it, glo, ghi, gsc, ulo, uhi, usc, lut, sclut, act_out, top_k, M, K, m, sub_lane, sub_mask, gate_cap, up_cap)
}

__global__ void __launch_bounds__(128) kmoe_nf3_w2_kernel(
    const __nv_bfloat16* __restrict__ act, const int32_t* __restrict__ items, const int32_t* __restrict__ item_count,
    const int32_t* __restrict__ members, const uint32_t* __restrict__ lo2, const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales, const float* __restrict__ outer, __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    __shared__ uint2 lut[64];
    __shared__ float sclut[256];
    KMOE_ITEM
    kmoe_init_nf3(lut, sclut, __ldg(outer + e));
    const int sub_in_blk = threadIdx.x >> 2;
    const int sub_in_warp = (threadIdx.x & 31) >> 2;
    const int sub_lane = threadIdx.x & 3;
    const unsigned sub_mask = 0xfu << (sub_in_warp * 4);
    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;
    if (row >= N) return;
    const int num_g = K >> 5;
    const size_t er = static_cast<size_t>(e) * N + row;
    const uint32_t* rlo = lo2 + er * (K >> 4);
    const uint32_t* rhi = hi1 + er * num_g;
    const uint8_t* rsc = scales + er * num_g;
    KMOE_DISPATCH(kmoe_nf3_w2_run, act, mp, it, rlo, rhi, rsc, lut, sclut, scratch_w2, N, K, row, sub_lane, sub_mask)
}
#undef KMOE_DISPATCH
#undef KMOE_ITEM

}  // namespace

// INK4060_DSPARK_MARKOV_FAST=0 keeps the reference Markov top-1 kernels (32-float smem group stride, I2F).
// Override: -1 = environment, 0 = reference, 1 = fast. INK4060_REFERENCE_KERNELS=1 forces the reference.
static std::atomic<int> g_dspark_markov_fast_override{-1};
static std::atomic<uint64_t> g_dspark_markov_fast_launches{0};
void set_dspark_markov_fast_override(int mode) { g_dspark_markov_fast_override.store(mode); }
uint64_t dspark_markov_fast_launches() { return g_dspark_markov_fast_launches.load(); }
static bool dspark_markov_fast_on() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_DSPARK_MARKOV_FAST"); return !(e && e[0] == '0'); }();
    const int ov = g_dspark_markov_fast_override.load(std::memory_order_relaxed);
    return !reference_kernels_forced() && (ov < 0 ? env_on : ov != 0) && dspark_cc89();
}

// Grid of the persistent Markov kernel: resident blocks of the device (occupancy query, once per stream count).
static int markov_persist_grid(int n) {
    static int cached[5] = {0, 0, 0, 0, 0};
    if (cached[n] == 0) {
        int dev = 0, sms = 0, per_sm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        const size_t smem = static_cast<size_t>(n) * 8 * 36 * sizeof(float);
        switch (n) {
            case 1: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dspark_markov_q8_persist_top1_kernel<1>, 256, smem); break;
            case 2: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dspark_markov_q8_persist_top1_kernel<2>, 256, smem); break;
            case 3: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dspark_markov_q8_persist_top1_kernel<3>, 256, smem); break;
            default: cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dspark_markov_q8_persist_top1_kernel<4>, 256, smem); break;
        }
        cached[n] = std::max(1, sms) * std::max(1, per_sm);
    }
    return cached[n];
}
// INK4060_DSPARK_MARKOV_PERSIST=0: the fast per-group kernel and per-stream reduce launches instead of the persistent
// kernel and one reduce launch. Override: -1 = environment, 0 = off, 1 = on.
static std::atomic<int> g_dspark_markov_persist_override{-1};
void set_dspark_markov_persist_override(int mode) { g_dspark_markov_persist_override.store(mode); }
static bool markov_persist_on() {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_DSPARK_MARKOV_PERSIST"); return !(e && e[0] == '0'); }();
    const int ov = g_dspark_markov_persist_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_on : ov != 0;
}

template <int N, bool FAST>
static void launch_markov_multi_block(
    const __nv_bfloat16* const* lat, const int8_t* fold_codes, const __half* fold_sc,
    const float* const* base, const float* fold_bias, float* const* pvals, int32_t* const* pids,
    int n_blocks, int vocab, int rank, float softcap, cudaStream_t stream) {
    const size_t smem = static_cast<size_t>(N) * (FAST ? static_cast<size_t>(rank >> 5) * 36 : static_cast<size_t>(rank)) * sizeof(float);
    dspark_markov_q8_multi_block_top1_kernel<N, FAST><<<static_cast<unsigned>(n_blocks), 256, smem, stream>>>(
        lat[0], lat[1], lat[2], lat[3], fold_codes, fold_sc, base[0], base[1], base[2], base[3], fold_bias,
        pvals[0], pids[0], pvals[1], pids[1], pvals[2], pids[2], pvals[3], pids[3], vocab, rank, softcap);
}

void launch_dspark_markov_q8_multi_top1(
    int n_streams,
    const __nv_bfloat16* latent0, const __nv_bfloat16* latent1,
    const __nv_bfloat16* latent2, const __nv_bfloat16* latent3,
    const int8_t* fold_codes, const __half* fold_sc,
    const float* base_logits0, const float* base_logits1,
    const float* base_logits2, const float* base_logits3,
    const float* fold_bias,
    float* scratch_part_vals0, int32_t* scratch_part_ids0,
    float* scratch_part_vals1, int32_t* scratch_part_ids1,
    float* scratch_part_vals2, int32_t* scratch_part_ids2,
    float* scratch_part_vals3, int32_t* scratch_part_ids3,
    int32_t* out_top1_id0, int32_t* out_top1_id1,
    int32_t* out_top1_id2, int32_t* out_top1_id3,
    int vocab, int rank, float softcap, cudaStream_t stream) {
    if (vocab <= 0 || rank <= 0 || n_streams <= 0) return;
    const bool fast = (rank & 31) == 0 && dspark_markov_fast_on();
    if (n_streams == 1 && !fast) {
        launch_dspark_markov_q8_top1(
            latent0, fold_codes, fold_sc, base_logits0, fold_bias,
            scratch_part_vals0, scratch_part_ids0, out_top1_id0,
            vocab, rank, softcap, stream);
        return;
    }
    const int n_blocks = (vocab + 31) / 32;
    const int n = std::min(4, n_streams);
    const __nv_bfloat16* lat[4] = {latent0, n > 1 ? latent1 : nullptr, n > 2 ? latent2 : nullptr, n > 3 ? latent3 : nullptr};
    const float* base[4] = {base_logits0, n > 1 ? base_logits1 : nullptr, n > 2 ? base_logits2 : nullptr, n > 3 ? base_logits3 : nullptr};
    float* pvals[4] = {scratch_part_vals0, scratch_part_vals1, scratch_part_vals2, scratch_part_vals3};
    int32_t* pids[4] = {scratch_part_ids0, scratch_part_ids1, scratch_part_ids2, scratch_part_ids3};
    int32_t* outs[4] = {out_top1_id0, out_top1_id1, out_top1_id2, out_top1_id3};
    float* pv_arg[4] = {pvals[0], n > 1 ? pvals[1] : nullptr, n > 2 ? pvals[2] : nullptr, n > 3 ? pvals[3] : nullptr};
    int32_t* pi_arg[4] = {pids[0], n > 1 ? pids[1] : nullptr, n > 2 ? pids[2] : nullptr, n > 3 ? pids[3] : nullptr};
    if (fast && rank == 256 && markov_persist_on()) {
        g_dspark_markov_fast_launches.fetch_add(1, std::memory_order_relaxed);
        const int grid = std::min(n_blocks, markov_persist_grid(n));
        const size_t smem = static_cast<size_t>(n) * 8 * 36 * sizeof(float);
        switch (n) {
            case 1: dspark_markov_q8_persist_top1_kernel<1><<<grid, 256, smem, stream>>>(lat[0], lat[1], lat[2], lat[3], fold_codes, fold_sc, base[0], base[1], base[2], base[3], fold_bias, pv_arg[0], pi_arg[0], pv_arg[1], pi_arg[1], pv_arg[2], pi_arg[2], pv_arg[3], pi_arg[3], vocab, softcap, n_blocks); break;
            case 2: dspark_markov_q8_persist_top1_kernel<2><<<grid, 256, smem, stream>>>(lat[0], lat[1], lat[2], lat[3], fold_codes, fold_sc, base[0], base[1], base[2], base[3], fold_bias, pv_arg[0], pi_arg[0], pv_arg[1], pi_arg[1], pv_arg[2], pi_arg[2], pv_arg[3], pi_arg[3], vocab, softcap, n_blocks); break;
            case 3: dspark_markov_q8_persist_top1_kernel<3><<<grid, 256, smem, stream>>>(lat[0], lat[1], lat[2], lat[3], fold_codes, fold_sc, base[0], base[1], base[2], base[3], fold_bias, pv_arg[0], pi_arg[0], pv_arg[1], pi_arg[1], pv_arg[2], pi_arg[2], pv_arg[3], pi_arg[3], vocab, softcap, n_blocks); break;
            default: dspark_markov_q8_persist_top1_kernel<4><<<grid, 256, smem, stream>>>(lat[0], lat[1], lat[2], lat[3], fold_codes, fold_sc, base[0], base[1], base[2], base[3], fold_bias, pv_arg[0], pi_arg[0], pv_arg[1], pi_arg[1], pv_arg[2], pi_arg[2], pv_arg[3], pi_arg[3], vocab, softcap, n_blocks); break;
        }
        MarkovReduceArgs ra{};
        for (int s = 0; s < n; ++s) { ra.vals[s] = pvals[s]; ra.ids[s] = pids[s]; ra.out[s] = outs[s]; }
        dspark_markov_reduce_top1_multi_kernel<<<static_cast<unsigned>(n), 256, 0, stream>>>(ra, n_blocks);
        return;
    }
    if (fast) {
        g_dspark_markov_fast_launches.fetch_add(1, std::memory_order_relaxed);
        switch (n) {
            case 1: launch_markov_multi_block<1, true>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
            case 2: launch_markov_multi_block<2, true>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
            case 3: launch_markov_multi_block<3, true>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
            default: launch_markov_multi_block<4, true>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
        }
    } else {
        switch (n) {
            case 2: launch_markov_multi_block<2, false>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
            case 3: launch_markov_multi_block<3, false>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
            default: launch_markov_multi_block<4, false>(lat, fold_codes, fold_sc, base, fold_bias, pv_arg, pi_arg, n_blocks, vocab, rank, softcap, stream); break;
        }
    }
    for (int s = 0; s < n; ++s) {
        dspark_markov_reduce_top1_kernel<<<1, 256, 0, stream>>>(pvals[s], pids[s], outs[s], n_blocks);
    }
}

// INK4060_DSPARK_LINEAR_M32=0 keeps 17..32-row drafter Q6 linears on launch_gemm_q6_g32_prefill (64x64 tiles).
// Override: -1 = environment, 0 = off, 1 = on. INK4060_REFERENCE_KERNELS=1 forces off.
static std::atomic<int> g_dspark_m32_override{-1};
static std::atomic<uint64_t> g_dspark_m32_launches{0};
// Measured (bench d14, 32 rows, cold L2, against the 64x64-tile kernel and the wide-tile kernel of perf/node-p4):
// this kernel is faster only for down (N 2304, K 9216: 0.189 ms vs 0.30 / 0.22..0.26 ms); for q, k, v, o the wide
// kernel is as fast or faster, and for gate / up (N 9216) both other kernels are faster. So: N <= 4096, K >= 8192.
constexpr int kDsparkM32MaxN = 4096;
constexpr int kDsparkM32MinK = 8192;
static std::atomic<int> g_dspark_m32_split{1};  // bench A/B: 1 = two warps per n8 tile
void set_dspark_linear_m32_split(int on) { g_dspark_m32_split.store(on); }
void set_dspark_linear_m32_override(int mode) { g_dspark_m32_override.store(mode); }
uint64_t dspark_linear_m32_launches() { return g_dspark_m32_launches.load(); }
bool launch_dspark_q6_m32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    static const bool env_on = [] { const char* e = std::getenv("INK4060_DSPARK_LINEAR_M32"); return !(e && e[0] == '0'); }();
    const int ov = g_dspark_m32_override.load(std::memory_order_relaxed);
    const uintptr_t al = reinterpret_cast<uintptr_t>(lo4) | reinterpret_cast<uintptr_t>(hi2) | reinterpret_cast<uintptr_t>(scales);
    if (reference_kernels_forced() || !(ov < 0 ? env_on : ov != 0) || !dspark_cc89() || rows < 17 || rows > 32 ||
        N <= 0 || N > kDsparkM32MaxN || K < kDsparkM32MinK || (K & 255) != 0 || (al & 15u) != 0) {
        return false;
    }
    g_dspark_m32_launches.fetch_add(1, std::memory_order_relaxed);
    const int tiles = (N + 7) / 8;
    if (g_dspark_m32_split.load(std::memory_order_relaxed)) {
        dspark_q6_m32_kernel<4, true><<<(2 * tiles + 3) / 4, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
    } else {
        dspark_q6_m32_kernel<4, false><<<(tiles + 3) / 4, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K);
    }
    return true;
}

void launch_gemv_batch_q6_g32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    // INK4060_KDENSE: 2..8 rows on the row-tile kernel (same bits)
    if (rows >= 2 && rows <= kKdenseMaxRows && launch_gemv_q6_rt(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K, stream)) return;
    dim3 grid((N + 15) / 16);
    switch (rows) {
        case 2: gemv_batch_q6_g32_kernel<2><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 3: gemv_batch_q6_g32_kernel<3><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 4: gemv_batch_q6_g32_kernel<4><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 5: gemv_batch_q6_g32_kernel<5><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 6: gemv_batch_q6_g32_kernel<6><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 7: gemv_batch_q6_g32_kernel<7><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 8: gemv_batch_q6_g32_kernel<8><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 9: gemv_batch_q6_g32_kernel<9><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 10: gemv_batch_q6_g32_kernel<10><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 11: gemv_batch_q6_g32_kernel<11><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 12: gemv_batch_q6_g32_kernel<12><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 13: gemv_batch_q6_g32_kernel<13><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 14: gemv_batch_q6_g32_kernel<14><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        case 15: gemv_batch_q6_g32_kernel<15><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
        default: gemv_batch_q6_g32_kernel<16><<<grid, 128, 0, stream>>>(x, lo4, hi2, scales, out_bf16, out_fp32, N, K); break;
    }
}

void launch_gemv_batch_q8_g32(
    const __nv_bfloat16* x, const int8_t* codes, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16);
    switch (rows) {
        case 2: gemv_batch_q8_g32_kernel<2><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 3: gemv_batch_q8_g32_kernel<3><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 4: gemv_batch_q8_g32_kernel<4><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 5: gemv_batch_q8_g32_kernel<5><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 6: gemv_batch_q8_g32_kernel<6><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 7: gemv_batch_q8_g32_kernel<7><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 8: gemv_batch_q8_g32_kernel<8><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 9: gemv_batch_q8_g32_kernel<9><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 10: gemv_batch_q8_g32_kernel<10><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 11: gemv_batch_q8_g32_kernel<11><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 12: gemv_batch_q8_g32_kernel<12><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 13: gemv_batch_q8_g32_kernel<13><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 14: gemv_batch_q8_g32_kernel<14><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        case 15: gemv_batch_q8_g32_kernel<15><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
        default: gemv_batch_q8_g32_kernel<16><<<grid, 128, 0, stream>>>(x, codes, scales, out_bf16, out_fp32, N, K); break;
    }
}

// ---- perf/pw-kmoe: selection and counter of the kmoe kernels ----
// INK4060_KMOE=<mask>: bit 0 NVFP4 W13, bit 1 NVFP4 W2, bit 2 NF3 W13, bit 3 NF3 W2 (the verify launchers: 1..15
// rows in production; items of up to 16 rows and any row count when INK4060_MOE16=verify sends larger rounds to
// them), bit 4 the 1-row decode launchers of ink4060_kernels.cu (with the bit of the stage). Default 31 (also for
// an empty value); 0 = the reference kernels. set_kmoe_override: -1 = the environment value. INK4060_REFERENCE_KERNELS=1 forces 0. Selected
// on compute capability 8.9 only (bits verified there). kmoe_launches() counts the launches of a kmoe kernel.
constexpr int kKmoeDefaultMask = 31;
static std::atomic<int> g_kmoe_override{-1};
static std::atomic<uint64_t> g_kmoe_launches{0};
void set_kmoe_override(int mask) { g_kmoe_override.store(mask); }
uint64_t kmoe_launches() { return g_kmoe_launches.load(); }
static int kmoe_mask() {
    static const int env_mask = [] { const char* e = std::getenv("INK4060_KMOE"); return (e && e[0]) ? std::atoi(e) : kKmoeDefaultMask; }();
    if (reference_kernels_forced() || !dspark_cc89()) return 0;
    const int ov = g_kmoe_override.load(std::memory_order_relaxed);
    return ov < 0 ? env_mask : ov;
}
// Direct mode of the 1-row decode step: the kmoe kernels load the activation row with 16-byte loads.
static bool kmoe_decode_ok(int stage_bit, const void* act, int top_k, int N, int K) {
    return top_k > 0 && N > 0 && K > 0 && (kmoe_mask() & (16 | stage_bit)) == (16 | stage_bit) && (K & 7) == 0 &&
           (reinterpret_cast<uintptr_t>(act) & 15) == 0;
}

bool launch_kmoe_nvfp4_w13_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den, __nv_bfloat16* out, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (!kmoe_decode_ok(1, x, top_k, M, K)) return false;
    kmoe_nvfp4_w13_kernel<<<dim3((M + 15) / 16, top_k), 128, 0, stream>>>(
        x, expert_ids, nullptr, nullptr, codes, scales, amax, outer_den, out, top_k, M, K, gate_cap, up_cap);
    g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool launch_kmoe_nvfp4_w2_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den, __nv_bfloat16* scratch_w2, int top_k, int N, int K, cudaStream_t stream) {
    if (!kmoe_decode_ok(2, act, top_k, N, K)) return false;
    kmoe_nvfp4_w2_kernel<<<dim3((N + 15) / 16, top_k), 128, 0, stream>>>(
        act, expert_ids, nullptr, nullptr, codes, scales, amax, outer_den, scratch_w2, N, K);
    g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool launch_kmoe_nf3_w13_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids, const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales,
    const float* outer, __nv_bfloat16* out, int top_k, int M, int K, float gate_cap, float up_cap, cudaStream_t stream) {
    if (!kmoe_decode_ok(4, x, top_k, M, K)) return false;
    kmoe_nf3_w13_kernel<<<dim3((M + 15) / 16, top_k), 128, 0, stream>>>(
        x, expert_ids, nullptr, nullptr, lo2, hi1, scales, outer, out, top_k, M, K, gate_cap, up_cap);
    g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool launch_kmoe_nf3_w2_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales,
    const float* outer, __nv_bfloat16* scratch_w2, int top_k, int N, int K, cudaStream_t stream) {
    if (!kmoe_decode_ok(8, act, top_k, N, K)) return false;
    kmoe_nf3_w2_kernel<<<dim3((N + 31) / 32, top_k), 128, 0, stream>>>(
        act, expert_ids, nullptr, nullptr, lo2, hi1, scales, outer, scratch_w2, N, K);
    g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void launch_moe_nvfp4_w13_swiglu_verify(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((M + 15) / 16, max_items);
    if (kmoe_mask() & 1) {
        kmoe_nvfp4_w13_kernel<<<grid, 128, 0, stream>>>(
            x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
        g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    moe_nvfp4_w13_swiglu_verify_kernel<<<grid, 128, 0, stream>>>(
        x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_nvfp4_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16, max_items);
    if (kmoe_mask() & 2) {
        kmoe_nvfp4_w2_kernel<<<grid, 128, 0, stream>>>(
            act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
        g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    moe_nvfp4_w2_verify_kernel<<<grid, 128, 0, stream>>>(
        act, items, item_count, members, codes, scales, amax, outer_den, scratch_w2, N, K);
}

void launch_moe_nf3_w13_swiglu_verify(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((M + 15) / 16, max_items);
    if (kmoe_mask() & 4) {
        kmoe_nf3_w13_kernel<<<grid, 128, 0, stream>>>(
            x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
        g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    moe_nf3_w13_swiglu_verify_kernel<<<grid, 128, 0, stream>>>(
        x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_nf3_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 31) / 32, max_items);
    if (kmoe_mask() & 8) {
        kmoe_nf3_w2_kernel<<<grid, 128, 0, stream>>>(
            act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
        g_kmoe_launches.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    moe_nf3_w2_verify_kernel<<<grid, 128, 0, stream>>>(
        act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
}

}  // namespace ink4060
