#include "ink4060_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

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

__global__ void __launch_bounds__(256) dspark_mix_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ targets,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_taps, int C, float eps) {
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const __nv_bfloat16* row_ptr = targets + row * static_cast<size_t>(num_taps) * C;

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

    __nv_bfloat16* dst = out + row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float m = 0.0f;
        for (int t = 0; t < num_taps; ++t) {
            m = __fmaf_rn(bf_f(row_ptr[static_cast<size_t>(t) * C + c]), alpha[t], m);
        }
        dst[c] = to_bf(__fmul_rn(__fmul_rn(m, inv_rms), bf_f(weight[c])));
    }
}

// Per-head Q/K RMSNorm (bf16 rounded) + NeoX half-split RoPE (head_dim <= 256, 1 warp = 32 lanes)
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
    const int tid = threadIdx.x;
    if (tid >= half_d) return;

    const bool is_q = (q_bf16 != nullptr) && (h_idx < num_q_heads);
    __nv_bfloat16* vec = is_q
                             ? (q_bf16 + (static_cast<size_t>(row) * num_q_heads + h_idx) * head_dim)
                             : (k_bf16 + (static_cast<size_t>(row) * num_kv_heads + (q_bf16 ? (h_idx - num_q_heads) : h_idx)) * head_dim);
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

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

    const int eff_pos0 = d_meta ? d_meta->pos : pos0;
    const float pos_f = static_cast<float>(eff_pos0 + row);
    const float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    const float angle = pos_f * inv_freq;
    float s_val, c_val;
    sincosf(angle, &s_val, &c_val);

    const float o1 = __fmaf_rn(x1, c_val, -x2 * s_val);
    const float o2 = __fmaf_rn(x2, c_val, x1 * s_val);
    vec[tid] = to_bf(o1);
    vec[tid + half_d] = to_bf(o2);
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
__global__ void __launch_bounds__(128) dspark_kv_write_global_q8_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    uint8_t* __restrict__ global_kv_slab,
    const int32_t* __restrict__ block_table,
    int pos0, int rows, int kv_heads) {
    const int row = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    if (row >= rows || kvh >= kv_heads) return;
    const int tid = threadIdx.x;  // 0..127 (4 warps = 4 groups of 32 dims!)
    const int grp = tid >> 5;
    const int lane = tid & 31;

    const int pos = pos0 + row;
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

template <int N_STREAMS>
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

#pragma unroll
    for (int s = 0; s < N_STREAMS; ++s) {
        float* sxs = sh_mem + s * rank;
        const __nv_bfloat16* lp = lat_ptrs[s];
        for (int i = threadIdx.x; i < rank; i += blockDim.x) {
            sxs[i] = bf_f(__ldg(lp + i));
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
                const float c_0 = static_cast<float>(static_cast<int8_t>(pk & 0xffu));
                const float c_1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu));
                const float c_2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu));
                const float c_3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu));
#pragma unroll
                for (int s = 0; s < N_STREAMS; ++s) {
                    const float4 xv = reinterpret_cast<const float4*>(sh_mem + s * rank + (g << 5))[i];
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
    if (is_local) {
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

}  // namespace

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
    if (n_streams == 1) {
        launch_dspark_markov_q8_top1(
            latent0, fold_codes, fold_sc, base_logits0, fold_bias,
            scratch_part_vals0, scratch_part_ids0, out_top1_id0,
            vocab, rank, softcap, stream);
        return;
    }
    const int n_blocks = (vocab + 31) / 32;
    if (n_streams == 2) {
        dspark_markov_q8_multi_block_top1_kernel<2><<<static_cast<unsigned>(n_blocks), 256,
                                                      2ULL * static_cast<size_t>(rank) * sizeof(float), stream>>>(
            latent0, latent1, nullptr, nullptr, fold_codes, fold_sc,
            base_logits0, base_logits1, nullptr, nullptr, fold_bias,
            scratch_part_vals0, scratch_part_ids0,
            scratch_part_vals1, scratch_part_ids1,
            nullptr, nullptr, nullptr, nullptr,
            vocab, rank, softcap);
    } else if (n_streams == 3) {
        dspark_markov_q8_multi_block_top1_kernel<3><<<static_cast<unsigned>(n_blocks), 256,
                                                      3ULL * static_cast<size_t>(rank) * sizeof(float), stream>>>(
            latent0, latent1, latent2, nullptr, fold_codes, fold_sc,
            base_logits0, base_logits1, base_logits2, nullptr, fold_bias,
            scratch_part_vals0, scratch_part_ids0,
            scratch_part_vals1, scratch_part_ids1,
            scratch_part_vals2, scratch_part_ids2,
            nullptr, nullptr,
            vocab, rank, softcap);
    } else {
        dspark_markov_q8_multi_block_top1_kernel<4><<<static_cast<unsigned>(n_blocks), 256,
                                                      4ULL * static_cast<size_t>(rank) * sizeof(float), stream>>>(
            latent0, latent1, latent2, latent3, fold_codes, fold_sc,
            base_logits0, base_logits1, base_logits2, base_logits3, fold_bias,
            scratch_part_vals0, scratch_part_ids0,
            scratch_part_vals1, scratch_part_ids1,
            scratch_part_vals2, scratch_part_ids2,
            scratch_part_vals3, scratch_part_ids3,
            vocab, rank, softcap);
    }
    float* pvals[4] = {scratch_part_vals0, scratch_part_vals1, scratch_part_vals2, scratch_part_vals3};
    int32_t* pids[4] = {scratch_part_ids0, scratch_part_ids1, scratch_part_ids2, scratch_part_ids3};
    int32_t* outs[4] = {out_top1_id0, out_top1_id1, out_top1_id2, out_top1_id3};
    for (int s = 0; s < std::min(4, n_streams); ++s) {
        dspark_markov_reduce_top1_kernel<<<1, 256, 0, stream>>>(pvals[s], pids[s], outs[s], n_blocks);
    }
}

void launch_gemv_batch_q6_g32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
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

void launch_moe_nvfp4_w13_swiglu_verify(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (max_items <= 0 || M <= 0 || K <= 0) return;
    dim3 grid((M + 15) / 16, max_items);
    moe_nvfp4_w13_swiglu_verify_kernel<<<grid, 128, 0, stream>>>(
        x, items, item_count, members, codes, scales, amax, outer_den, act_out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_nvfp4_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16, max_items);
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
    moe_nf3_w13_swiglu_verify_kernel<<<grid, 128, 0, stream>>>(
        x, items, item_count, members, lo2, hi1, scales, outer, act_out, top_k, M, K, gate_cap, up_cap);
}

void launch_moe_nf3_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream) {
    if (max_items <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 31) / 32, max_items);
    moe_nf3_w2_verify_kernel<<<grid, 128, 0, stream>>>(
        act, items, item_count, members, lo2, hi1, scales, outer, scratch_w2, N, K);
}

}  // namespace ink4060
