#include "kernels/qwen4_ops.cuh"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_gemv_gemm.cuh"

#include <cuda_bf16.h>
#include <cmath>

namespace qwen4 {

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, s));
    return v;
}

// =============================================================================
// Hyper-Connection Kernels
// =============================================================================
__global__ void hc_expand_f32_kernel(const half* __restrict__ emb, float* __restrict__ streams, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * D;
    if (idx >= total) return;
    const int m = idx / D;
    const int d = idx % D;
    const float v = __half2float(emb[idx]);
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        streams[(static_cast<size_t>(m) * 4 + h) * D + d] = v;
    }
}

// Fused residual apply + per-stream GemmaRMSNorm (add_one=true) on [M, 4, 2048] FP32 -> [M, 8192] FP16 normed.
__global__ void hc_apply_and_norm_f32_to_f16_kernel(
    float* __restrict__ streams,
    const half* __restrict__ prev_branch,
    const float* __restrict__ prev_post,
    const uint16_t* __restrict__ norm_w_f16,
    half* __restrict__ normed,
    int M,
    int hc_count,
    int D,
    float eps
) {
    const int mh = blockIdx.x;
    if (mh >= M * hc_count) return;
    const int m = mh / hc_count;
    const int h = mh % hc_count;
    const int tid = threadIdx.x;

    float* x = streams + static_cast<size_t>(mh) * D;
    const half* b = prev_branch + static_cast<size_t>(m) * D;
    const float pw = prev_post[mh];

    float vals[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float v = fmaf(pw, __half2float(b[d]), x[d]);
        x[d] = v;
        vals[i] = v;
        sum_sq += v * v;
    }
    __shared__ float smem[8];
    float ws = warp_sum(sum_sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const half* nw = reinterpret_cast<const half*>(norm_w_f16) + h * D;
    half* out = normed + static_cast<size_t>(mh) * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        float scale = 1.0f + __half2float(nw[d]);
        out[d] = __float2half_rn(vals[i] * inv_rms * scale);
    }
}

// 1 block (256 threads) per (m, stream h) -> exact GemmaRMSNorm over D=2048 with add_one=true.
__global__ void hc_norm_f32_to_f16_kernel(
    const float* __restrict__ streams,
    const uint16_t* __restrict__ norm_w_f16,
    half* __restrict__ normed,
    int M,
    int hc_count,
    int D,
    float eps
) {
    const int mh = blockIdx.x;
    if (mh >= M * hc_count) return;
    const int m = mh / hc_count;
    const int h = mh % hc_count;
    const int tid = threadIdx.x;

    const float* x = streams + static_cast<size_t>(mh) * D;
    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x[d];
        sum_sq += v * v;
    }
    __shared__ float smem[8];
    float ws = warp_sum(sum_sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const half* nw = reinterpret_cast<const half*>(norm_w_f16) + h * D;
    half* out = normed + (static_cast<size_t>(m) * hc_count + h) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float scale = 1.0f + __half2float(nw[d]);
        out[d] = __float2half_rn(x[d] * inv_rms * scale);
    }
}

__global__ void hc_silu_div4_kernel(half* __restrict__ lowrank, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(lowrank[i]) * 0.25f;
    lowrank[i] = __float2half_rn(silu_f32(v));
}

__global__ void hc_post_sigmoid2_kernel(const half* __restrict__ inj_f16, float* __restrict__ post_f32, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    post_f32[i] = 2.0f * sigmoid_f32(__half2float(inj_f16[i]) * 0.25f);
}

__global__ void hc_collapse_mean_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ up_logits,
    half* __restrict__ mixed_out,
    int M,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * D;
    if (idx >= total) return;
    const int m = idx / D;
    const int d = idx % D;
    float acc = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * D + d;
        float w = sigmoid_f32(__half2float(up_logits[off]));
        acc += w * __half2float(normed[off]);
    }
    mixed_out[idx] = __float2half_rn(acc * 0.25f);
}

__global__ void hc_apply_f32_kernel(
    float* __restrict__ streams,
    const half* __restrict__ branch,
    const float* __restrict__ post,
    int M,
    int hc_count,
    int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * D;
    if (idx >= total) return;
    const int m = idx / D;
    const int d = idx % D;
    const float b = __half2float(branch[idx]);
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < hc_count) {
            streams[(static_cast<size_t>(m) * hc_count + h) * D + d] += post[m * hc_count + h] * b;
        }
    }
}

// =============================================================================
// Gated DeltaNet (GDN) Kernels
// =============================================================================
// Causal depthwise conv1d (K=4) + SiLU. 1 thread per channel across 8192 channels.
__global__ void gdn_conv1d_silu_kernel(
    const half* __restrict__ in_qkv,
    const uint16_t* __restrict__ conv_w_bf16,
    half* __restrict__ state_io,
    half* __restrict__ out_qkv,
    int T,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float w0 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 0]);
    const float w1 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 1]);
    const float w2 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 2]);
    const float w3 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 3]);

    float s0 = __half2float(state_io[c * 3 + 0]);
    float s1 = __half2float(state_io[c * 3 + 1]);
    float s2 = __half2float(state_io[c * 3 + 2]);

    for (int t = 0; t < T; ++t) {
        float x = __half2float(in_qkv[static_cast<size_t>(t) * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out_qkv[static_cast<size_t>(t) * C + c] = __float2half_rn(silu_f32(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    state_io[c * 3 + 0] = __float2half_rn(s0);
    state_io[c * 3 + 1] = __float2half_rn(s1);
    state_io[c * 3 + 2] = __float2half_rn(s2);
}

// Exact GDN recurrence: 1 block (128 threads, 1 thread per V-column dv=0..127) per value head hv=0..31.
// Holds q[128] and k[128] in shared memory; updates state[hv, dk, dv] in-place.
__global__ void gdn_recurrence_f32_kernel(
    const half* __restrict__ conv_qkv,
    const half* __restrict__ in_a,
    const half* __restrict__ in_b,
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ ssm_state,
    half* __restrict__ y_out,
    int T
) {
    const int hv = blockIdx.x;  // 0..31
    const int dv = threadIdx.x; // 0..127
    const int hk = hv >> 1;     // GQA-style 16 key heads -> 32 value heads (repeat 2x)

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    float* S = ssm_state + static_cast<size_t>(hv) * (128 * 128);
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_reduce[4];

    for (int t = 0; t < T; ++t) {
        const half* row = conv_qkv + static_cast<size_t>(t) * 8192;
        float qv = __half2float(row[hk * 128 + dv]);
        float kv = __half2float(row[2048 + hk * 128 + dv]);
        float vv = __half2float(row[4096 + hv * 128 + dv]);

        // L2-normalize Q and K across 128 dims
        float q_sq = warp_sum(qv * qv);
        float k_sq = warp_sum(kv * kv);
        if ((dv & 31) == 0) {
            s_reduce[dv >> 5] = q_sq;
        }
        __syncthreads();
        float q_inv = rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f);
        __syncthreads();
        if ((dv & 31) == 0) {
            s_reduce[dv >> 5] = k_sq;
        }
        __syncthreads();
        float k_inv = rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f);

        sq[dv] = qv * q_inv * q_scale;
        sk[dv] = kv * k_inv;
        __syncthreads();

        // Decay gate g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b)
        const float a_val = __half2float(in_a[t * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(in_b[t * 32 + hv]));

        // Pass 1: decay S[dv, :] and compute kv_mem = dot(S[dv, :], k[:]) (contiguous dv-major layout!)
        float* S_row = S + dv * 128;
        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int dk = 0; dk < 128; ++dk) {
            float s_val = S_row[dk] * decay;
            S_row[dk] = s_val;
            kv_mem = fmaf(s_val, sk[dk], kv_mem);
        }
        const float delta = (vv - kv_mem) * beta;

        // Pass 2: rank-1 update S[dv, :] += k[:] * delta and compute out = dot(S[dv, :], q[:])
        float out_v = 0.0f;
        #pragma unroll 4
        for (int dk = 0; dk < 128; ++dk) {
            float s_val = fmaf(sk[dk], delta, S_row[dk]);
            S_row[dk] = s_val;
            out_v = fmaf(s_val, sq[dk], out_v);
        }
        y_out[static_cast<size_t>(t) * 4096 + hv * 128 + dv] = __float2half_rn(out_v);
        __syncthreads();
    }
}

__global__ void gdn_gated_rmsnorm_kernel(
    half* __restrict__ y_io,
    const half* __restrict__ z_in,
    const uint16_t* __restrict__ norm_w_bf16,
    int M,
    float eps
) {
    const int mh = blockIdx.x;  // 0 .. M*32 - 1
    const int d = threadIdx.x;  // 0..127
    if (mh >= M * 32) return;

    half* y = y_io + static_cast<size_t>(mh) * 128;
    const half* z = z_in + static_cast<size_t>(mh) * 128;
    const float yv = __half2float(y[d]);
    float sq = warp_sum(yv * yv);
    __shared__ float s_red[4];
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
    float w = bf16_bits_to_f32(norm_w_bf16[d]);  // add_one = false!
    float gate = sigmoid_f32(__half2float(z[d]));
    y[d] = __float2half_rn(yv * inv_rms * w * gate);
}

// =============================================================================
// QSA Paged k4v4 KV Quantization (H32 Hadamard-Rotated Group-32!) + Partial RoPE
// =============================================================================
// Orthonormal 32-point Walsh-Hadamard transform across one warp (1 element/lane):
//   H32^T H32 = I -> dot(H32(Q), dequant(H32(K))) == dot(Q, K) with ZERO inverse in KV loop!
//   Eliminates 4-bit outlier distortion on Qwen4 QSA layers at ZERO extra VRAM bytes!
__device__ __forceinline__ float wht32_warp_norm(float v) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, v, s);
        v = (lane & s) ? (peer - v) : (v + peer);
    }
    return v * 0.17677669529663689f;  // 1 / sqrt(32)
}

// k4v4 layout per head (head_dim=256, 8 groups of 32, total 144 bytes):
//   bytes [0..15]   : 8 FP16 scales (1 per H32-rotated group of 32)
//   bytes [16..143] : 128 bytes of packed signed 4-bit nibbles (val in [-8, +7], stored as (q+8) in [0..15])
__device__ __forceinline__ void quantize_head_k4_g32(
    const float* smem_256,  // 256 floats
    uint8_t* dst_144,
    int tid                 // 0..255
) {
    const int grp = tid >> 5;   // 0..7
    const int lane = tid & 31;  // 0..31
    // Rotate each 32-element group by orthonormal H32 + exact 16-level midpoint grid
    // (centroids at (q - 7.5) * (amax / 8), exact match to ExLlamaV3 q_cache_kernels.cuh!)
    const float v = wht32_warp_norm(smem_256[tid]);
    const float amax = warp_max(fabsf(v));
    const float scale = (amax > 1e-8f) ? (amax * 0.125f) : 0.0f;
    const float inv_scale = (amax > 1e-8f) ? (8.0f / amax) : 0.0f;
    if (lane == 0) {
        reinterpret_cast<half*>(dst_144)[grp] = __float2half_rn(scale);
    }
    int q = __float2int_rd(fmaf(v, inv_scale, 8.0f));
    q = max(0, min(15, q));
    int peer_q = __shfl_xor_sync(0xffffffffu, q, 1);
    if ((lane & 1) == 0) {
        dst_144[16 + (tid >> 1)] = static_cast<uint8_t>((q & 0x0f) | ((peer_q & 0x0f) << 4));
    }
}

__device__ __forceinline__ float dequant_k4_elem(const uint8_t* src_144, int d) {
    const float scale = __half2float(reinterpret_cast<const half*>(src_144)[d >> 5]);
    const uint8_t byte = src_144[16 + (d >> 1)];
    const int nib = (d & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
    return (static_cast<float>(nib) - 7.5f) * scale;
}

__device__ __forceinline__ void apply_partial_rope_inplace(
    float* vec, int d, int rotary_dim, int pos, float theta
) {
    // Interleaved half-rotation on dims [0 .. rotary_dim-1] (rotary_dim = 64 -> pairs (d, d+32))
    const int half_rot = rotary_dim >> 1;
    if (d < half_rot) {
        float inv_freq = powf(theta, -static_cast<float>(2 * d) / static_cast<float>(rotary_dim));
        float ang = static_cast<float>(pos) * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float x0 = vec[d];
        float x1 = vec[d + half_rot];
        vec[d] = x0 * c - x1 * s;
        vec[d + half_rot] = x1 * c + x0 * s;
    }
}

// Q/gate + K/V k4v4 write + indexer Q prep.
// Grid: dim3(T, 16 + 2 + 4) -> blocks 0..15 = Q heads, 16..17 = K/V heads, 18..21 = indexer Q heads.
__global__ void qsa_qkv_prep_k4v4_kernel(
    const half* __restrict__ q_proj_in,
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ iq_norm_bf16,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    half* __restrict__ idx_q_out,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ block_table,
    int T,
    int pos_offset,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int kind = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    if (t >= T) return;
    const int pos = pos_offset + t;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        // Q head `h = kind`: q_proj_in has [T, 16, 2, 256] (Q then gate)
        const int h = kind;
        const half* q_src = q_proj_in + (static_cast<size_t>(t) * 16 + h) * 512;
        const half* g_src = q_src + 256;
        float qv = __half2float(q_src[d]);
        float sq = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * (1.0f + bf16_bits_to_f32(q_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        // KV head `kvh = kind - 16` -> quantize K and V to k4v4 paged pool
        const int kvh = kind - 16;
        const int page_id = block_table[pos >> 4];
        const int slot = pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;

        // K: norm + partial RoPE + quantize k4
        float kv = __half2float(k_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        float sq = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * (1.0f + bf16_bits_to_f32(k_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();

        // V: direct quantize k4 (no RoPE/norm)
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22 && d < 128) {
        // Indexer Q head `ih = kind - 18` (4 heads x 128, partial RoPE=64)
        const int ih = kind - 18;
        float iqv = __half2float(idx_qk_in[static_cast<size_t>(t) * 640 + ih * 128 + d]);
        float sq = warp_sum(iqv * iqv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        }
        __syncthreads();
        s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        idx_q_out[(static_cast<size_t>(t) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

// Update 4-token raw_k tail and emit BF16 pooled indexer key whenever (pos & 3) == 3!
// 1 block of 128 threads handles all T tokens sequentially (T <= 2048, runs in < 5 us!).
__global__ void qsa_pool_index_keys_tail_kernel(
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    uint16_t* __restrict__ pk_pool_layer,
    half* __restrict__ raw_k_tail_io,
    const int32_t* __restrict__ block_table,
    int T,
    int pos_offset,
    float rope_theta,
    float eps
) {
    const int d = threadIdx.x;  // 0..127
    __shared__ float s_mean[128];
    __shared__ float s_red[4];

    for (int t = 0; t < T; ++t) {
        const int pos = pos_offset + t;
        const int lane4 = pos & 3;
        raw_k_tail_io[lane4 * 128 + d] = idx_qk_in[static_cast<size_t>(t) * 640 + 512 + d];
        __syncthreads();

        if (lane4 == 3) {
            float m = 0.25f * (
                __half2float(raw_k_tail_io[0 * 128 + d]) +
                __half2float(raw_k_tail_io[1 * 128 + d]) +
                __half2float(raw_k_tail_io[2 * 128 + d]) +
                __half2float(raw_k_tail_io[3 * 128 + d])
            );
            float sq = warp_sum(m * m);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) {
                s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
            }
            __syncthreads();
            s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm_bf16[d]));
            __syncthreads();
            // RoPE at block start position (pos - 3), partial RoPE=64
            apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
            __syncthreads();
            const int page_id = block_table[pos >> 4];
            const int blk_in_page = (pos & 15) >> 2;
            pk_pool_layer[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + d] = f32_to_bf16_bits(s_mean[d]);
            __syncthreads();
        }
    }
}

// Compute QSA indexer scores for each block b < num_blocks (max over 4 indexer heads).
__global__ void qsa_indexer_score_kernel(
    const half* __restrict__ idx_q,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int T,
    int pos_offset,
    int max_blocks
) {
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    if (t >= T || b >= max_blocks) return;

    const int pos = pos_offset + t;
    const int valid_blocks = (pos + 1) >> 2;  // completed blocks strictly <= pos
    if (b >= valid_blocks) {
        if (lane == 0) scores[static_cast<size_t>(t) * max_blocks + b] = -1e30f;
        return;
    }

    const int page_id = block_table[b >> 2];
    const int blk_in_page = b & 3;
    const uint16_t* pk = pk_pool_layer + (static_cast<size_t>(page_id) * 4 + blk_in_page) * 128;

    float score_sum = 0.0f;
    #pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        const half* iq = idx_q + (static_cast<size_t>(t) * 4 + ih) * 128;
        float dot = 0.0f;
        #pragma unroll
        for (int k = lane; k < 128; k += 32) {
            dot = fmaf(__half2float(iq[k]), bf16_bits_to_f32(pk[k]), dot);
        }
        dot = warp_sum(dot);
        score_sum += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        scores[static_cast<size_t>(t) * max_blocks + b] = score_sum * rsqrtf(128.0f);
    }
}

// Simple exact block top-K selector (single block per query token t; optimized to radix/bitonic in Step 5).
__global__ void qsa_indexer_select_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    int T,
    int pos_offset,
    int max_blocks,
    int block_topk
) {
    const int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;
    const int pos = pos_offset + t;
    const int valid_blocks = (pos + 1) >> 2;
    const float* sc = scores + static_cast<size_t>(t) * max_blocks;
    int32_t* out = sel_blocks + static_cast<size_t>(t) * block_topk;

    if (valid_blocks <= block_topk) {
        for (int b = 0; b < block_topk; ++b) out[b] = (b < valid_blocks) ? b : -1;
        return;
    }
    // Keep top-K via min-heap of size block_topk (<= 512)
    float heap_v[512];
    int32_t heap_i[512];
    int K = (block_topk <= 512) ? block_topk : 512;
    for (int i = 0; i < K; ++i) {
        heap_v[i] = -1e30f;
        heap_i[i] = -1;
    }
    for (int b = 0; b < valid_blocks; ++b) {
        float v = sc[b];
        if (v > heap_v[0]) {
            heap_v[0] = v;
            heap_i[0] = b;
            int p = 0;
            while (true) {
                int l = 2 * p + 1, r = l + 1, sm = p;
                if (l < K && heap_v[l] < heap_v[sm]) sm = l;
                if (r < K && heap_v[r] < heap_v[sm]) sm = r;
                if (sm == p) break;
                float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                p = sm;
            }
        }
    }
    for (int i = 0; i < K; ++i) out[i] = heap_i[i];
}

// QSA sparse FlashAttention over paged k4v4 KV pool (1 block = 256 threads per (t, head h=0..15)).
__global__ void qsa_attn_k4v4_paged_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_blocks,
    half* __restrict__ out_f16,
    int T,
    int pos_offset,
    int block_topk
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;   // 0..15
    const int d = threadIdx.x;  // 0..255
    if (t >= T) return;

    const int kvh = h >> 3;  // 16 Q heads -> 2 KV heads (8:1 GQA)
    const int pos = pos_offset + t;
    const int kv_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    const float qv_raw = __half2float(q_in[(static_cast<size_t>(t) * 16 + h) * 256 + d]) * scale;
    // Rotate Q by orthonormal H32 ONCE so dot(H32(Q), dequant(H32(K))) == dot(Q, K)!
    const float qv = wht32_warp_norm(qv_raw);
    const float gv = __half2float(gate_in[(static_cast<size_t>(t) * 16 + h) * 256 + d]);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    __shared__ float s_red[8];

    auto attend_token = [&](int kv_pos) {
        const int page_id = block_table[kv_pos >> 4];
        const int slot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        float kv = dequant_k4_elem(k_pool + off, d);
        float prod = warp_sum(qv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = prod;
        __syncthreads();
        if (d == 0) {
            float dot = 0.0f;
            for (int i = 0; i < 8; ++i) dot += s_red[i];
            s_red[0] = dot;
        }
        __syncthreads();
        const float score = s_red[0];
        __syncthreads();  // ensure all warps finish reading s_red[0] before next token overwrites s_red!
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        float vv = dequant_k4_elem(v_pool + off, d);
        acc = acc * alpha + p * vv;
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int kv_pos = 0; kv_pos < kv_len; ++kv_pos) {
            attend_token(kv_pos);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
        for (int i = 0; i < block_topk; ++i) {
            int blk = sb[i];
            if (blk < 0) continue;
            int base_pos = blk * 4;
            for (int j = 0; j < 4; ++j) {
                if (base_pos + j < kv_len) attend_token(base_pos + j);
            }
        }
        // Always include the incomplete current trailing 4-token block!
        const int tail_start = (kv_len >> 2) << 2;
        for (int kv_pos = tail_start; kv_pos < kv_len; ++kv_pos) {
            attend_token(kv_pos);
        }
    }

    // Inverse-rotate H32(V) accumulator ONCE at the end (H32 is self-inverse)!
    const float o_rot = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    const float o = wht32_warp_norm(o_rot);
    out_f16[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2half_rn(o * sigmoid_f32(gv));
}

// =============================================================================
// MoE Router Top-8 + Shared Expert Combine
// =============================================================================
__global__ void moe_router_top8_kernel(
    const half* __restrict__ logits,
    int32_t* __restrict__ top8_ids,
    float* __restrict__ top8_w,
    int M,
    bool norm_topk_prob
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    if (m >= M) return;

    __shared__ float s_prob[256];
    __shared__ float s_red[8];

    const float v = __half2float(logits[static_cast<size_t>(m) * 256 + tid]);
    float wm = warp_max(v);
    if ((tid & 31) == 0) s_red[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        s_red[0] = mx;
    }
    __syncthreads();
    float ex = expf(v - s_red[0]);
    float ws = warp_sum(ex);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = 1.0f / tot;
    }
    __syncthreads();
    s_prob[tid] = ex * s_red[0];
    __syncthreads();

    if (tid == 0) {
        int32_t ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int e = 0; e < 256; ++e) {
                if (s_prob[e] > best_v) {
                    best_v = s_prob[e];
                    best_i = e;
                }
            }
            ids[k] = best_i;
            vals[k] = best_v;
            wsum += best_v;
            s_prob[best_i] = -2.0f;
        }
        const float inv = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 8; ++k) {
            top8_ids[m * 8 + k] = ids[k];
            top8_w[m * 8 + k] = vals[k] * inv;
        }
    }
}

__global__ void silu_mul_f16_kernel(
    const half* __restrict__ gate,
    const half* __restrict__ up,
    half* __restrict__ out,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float u = __half2float(up[i]);
    out[i] = __float2half_rn(silu_f32(g) * u);
}

__global__ void moe_weighted_sum8_kernel(
    const half* __restrict__ expert_outs,  // [M, 8, 2048]
    const float* __restrict__ top8_w,      // [M, 8]
    half* __restrict__ out,                // [M, 2048]
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 2048) return;
    const int m = idx / 2048;
    const int d = idx % 2048;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc = fmaf(top8_w[m * 8 + k], __half2float(expert_outs[(static_cast<size_t>(m) * 8 + k) * 2048 + d]), acc);
    }
    out[idx] = __float2half_rn(acc);
}

__global__ void moe_add_shared_kernel(
    half* __restrict__ moe_out,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logit,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 2048) return;
    const int m = idx / 2048;
    float sg = sigmoid_f32(__half2float(shared_gate_logit[m]));
    float v = __half2float(moe_out[idx]) + sg * __half2float(shared_out[idx]);
    moe_out[idx] = __float2half_rn(v);
}

}  // namespace

// =============================================================================
// Public Launch Wrappers
// =============================================================================
void launch_dense_linear_f16(
    cublasHandle_t cublas,
    const half* x,
    const half* w_nk,
    half* y,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    // Row-major y[M, N] = x[M, K] @ w_nk[N, K]^T
    // Col-major y^T[N, M] = w_nk^T[K, N]^T @ x^T[K, M]
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_nk, CUDA_R_16F, K,
        x, CUDA_R_16F, K,
        &beta,
        y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void launch_hc_expand_f32(const half* emb_f16, float* streams_f32, int M, int hidden_size, cudaStream_t stream) {
    const int n = M * hidden_size;
    hc_expand_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(emb_f16, streams_f32, M, hidden_size);
}

void launch_hc_norm_f32_to_f16(
    const float* streams_f32,
    const uint16_t* norm_w_f16,
    half* normed_f16,
    int M,
    int hc_count,
    int hidden_size,
    float eps,
    cudaStream_t stream
) {
    hc_norm_f32_to_f16_kernel<<<M * hc_count, 256, 0, stream>>>(
        streams_f32, norm_w_f16, normed_f16, M, hc_count, hidden_size, eps
    );
}

// =============================================================================
// Attack A & B: Custom Fused M=1 HC Mix GEMV + Fused MoE Router GEMV+Top8
// =============================================================================
// Fused M=1..5 GDN in_proj_a [32, 2048] + in_proj_b [32, 2048] streaming float4 GEMV (reads weights ONCE for all M rows!).
__global__ void gdn_proj_ab_m_kernel(
    const half* __restrict__ x_in,
    const half* __restrict__ w_a,
    const half* __restrict__ w_b,
    half* __restrict__ out_a,
    half* __restrict__ out_b,
    int M
) {
    const int row = blockIdx.x;  // 0..31 = a, 32..63 = b
    const int tid = threadIdx.x; // 0..127 (128 threads x 2 float4 = 2048 halfs!)
    const bool is_b = (row >= 32);
    const int r = is_b ? (row - 32) : row;
    const float4* w4 = reinterpret_cast<const float4*>((is_b ? w_b : w_a) + static_cast<size_t>(r) * 2048);

    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = tid; k < 256; k += 128) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(m) * 2048) + k);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                         fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                         fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                         fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]))))))));
            }
        }
    }
    __shared__ float smem[5][4];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float ws = warp_sum(acc[m]);
            if ((tid & 31) == 0) smem[m][tid >> 5] = ws;
        }
    }
    __syncthreads();
    if (tid < M) {
        float tot = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3];
        if (is_b) out_b[tid * 32 + r] = __float2half_rn(tot);
        else      out_a[tid * 32 + r] = __float2half_rn(tot);
    }
}

// Fused M=1 GDN in_proj_a [32, 2048] + in_proj_b [32, 2048] streaming float4 GEMV (replaces 60 cuBLAS calls/tok!).
__global__ void gdn_proj_ab_m1_kernel(
    const half* __restrict__ x_in,
    const half* __restrict__ w_a,
    const half* __restrict__ w_b,
    half* __restrict__ out_a,
    half* __restrict__ out_b
) {
    const int row = blockIdx.x;  // 0..31 = a, 32..63 = b
    const int tid = threadIdx.x; // 0..127 (128 threads x 2 float4 = 2048 halfs!)
    const bool is_b = (row >= 32);
    const int r = is_b ? (row - 32) : row;
    const float4* x4 = reinterpret_cast<const float4*>(x_in);
    const float4* w4 = reinterpret_cast<const float4*>((is_b ? w_b : w_a) + static_cast<size_t>(r) * 2048);

    float acc = 0.0f;
    #pragma unroll
    for (int k = tid; k < 256; k += 128) {
        float4 xv = x4[k];
        float4 wv = __ldcs(w4 + k);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    __shared__ float smem[4];
    float ws = warp_sum(acc);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0] + smem[1] + smem[2] + smem[3];
        if (is_b) out_b[r] = __float2half_rn(tot);
        else      out_a[r] = __float2half_rn(tot);
    }
}

// Fused HC Down [256, 8192] + Inject [4, 8192] streaming float4 (__ldcs) GEMV for M=1 (4 rows/block -> 4x less L2 normed reads!):
//   grid = 65 (with inject) or 64 (final mixer), block = 256
__global__ void hc_down_inject_gemv_m1_kernel(
    const half* __restrict__ normed,       // [8192]
    const half* __restrict__ down_w,       // [256, 8192]
    const half* __restrict__ inject_w,     // [4, 8192] or nullptr
    half* __restrict__ lowrank_out,        // [256]
    float* __restrict__ post_out           // [4] or nullptr
) {
    const int row0 = blockIdx.x * 4;
    const int tid = threadIdx.x;  // 0..255 (256 threads x 4 float4 = 8192 halfs!)
    const bool is_inj = (row0 >= 256);
    if (is_inj && (inject_w == nullptr || post_out == nullptr)) return;

    const float4* x4 = reinterpret_cast<const float4*>(normed);
    const half* base_w = is_inj ? inject_w : (down_w + static_cast<size_t>(row0) * 8192);
    const float4* w0 = reinterpret_cast<const float4*>(base_w + 0ULL * 8192);
    const float4* w1 = reinterpret_cast<const float4*>(base_w + 1ULL * 8192);
    const float4* w2 = reinterpret_cast<const float4*>(base_w + 2ULL * 8192);
    const float4* w3 = reinterpret_cast<const float4*>(base_w + 3ULL * 8192);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        float4 xv = x4[k];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float2 xf0 = __half22float2(xh[0]);
        float2 xf1 = __half22float2(xh[1]);
        float2 xf2 = __half22float2(xh[2]);
        float2 xf3 = __half22float2(xh[3]);

        auto dot4 = [&](const float4* wp, float& acc) {
            float4 wv = __ldcs(wp + k);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            float2 wf0 = __half22float2(wh[0]);
            float2 wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]);
            float2 wf3 = __half22float2(wh[3]);
            acc = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                  fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                  fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                  fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc))))))));
        };
        dot4(w0, acc0);
        dot4(w1, acc1);
        dot4(w2, acc2);
        dot4(w3, acc3);
    }

    __shared__ float smem[4][8];
    float ws0 = warp_sum(acc0);
    float ws1 = warp_sum(acc1);
    float ws2 = warp_sum(acc2);
    float ws3 = warp_sum(acc3);
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        smem[0][w] = ws0;
        smem[1][w] = ws1;
        smem[2][w] = ws2;
        smem[3][w] = ws3;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3]
                  + smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
        if (!is_inj) {
            lowrank_out[row0 + tid] = __float2half_rn(silu_f32(tot * 0.25f));
        } else {
            post_out[tid] = 2.0f * sigmoid_f32(tot * 0.25f);
        }
    }
}

// Fused HC Up [8192, 256] + Sigmoid + Stream-Collapse GEMV for M=1:
//   Caches lowrank[256] in shared memory (512 B!).
//   Each warp handles 1 output column d (across all 4 streams h=0..3 -> 4 rows of up_w[h*2048+d, 256]).
//   Grid: 256 blocks x 8 warps = 2048 warps -> 1 warp per output d in [0..2047]!
__global__ void hc_up_collapse_gemv_m1_kernel(
    const half* __restrict__ normed,       // [4, 2048]
    const half* __restrict__ lowrank,      // [256]
    const half* __restrict__ up_w,         // [4, 2048, 256]
    half* __restrict__ mixed_out           // [2048]
) {
    __shared__ half s_low[256];
    if (threadIdx.x < 256) s_low[threadIdx.x] = lowrank[threadIdx.x];
    __syncthreads();

    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= 2048) return;
    const int d = warp_global;
    const int lane = threadIdx.x & 31;  // 32 lanes x 8 halfs (1 float4) = 256!

    float4 lv = reinterpret_cast<const float4*>(s_low)[lane];
    const half2* lh = reinterpret_cast<const half2*>(&lv);
    float2 lf0 = __half22float2(lh[0]);
    float2 lf1 = __half22float2(lh[1]);
    float2 lf2 = __half22float2(lh[2]);
    float2 lf3 = __half22float2(lh[3]);

    float mixed = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = static_cast<size_t>(h) * 2048 + d;
        const float4* w4 = reinterpret_cast<const float4*>(up_w + row_idx * 256);
        float4 wv = __ldcs(w4 + lane);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]);
        float2 wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]);
        float2 wf3 = __half22float2(wh[3]);
        float dot = fmaf(lf0.x, wf0.x, fmaf(lf0.y, wf0.y,
                    fmaf(lf1.x, wf1.x, fmaf(lf1.y, wf1.y,
                    fmaf(lf2.x, wf2.x, fmaf(lf2.y, wf2.y,
                    fmaf(lf3.x, wf3.x, lf3.y * wf3.y)))))));
        dot = warp_sum(dot);
        if (lane == 0) {
            mixed += sigmoid_f32(dot) * __half2float(normed[row_idx]);
        }
    }
    if (lane == 0) {
        mixed_out[d] = __float2half_rn(mixed * 0.25f);
    }
}

// Multi-row (M=2..5) Fused HC Down [256, 8192] + Inject [4, 8192] GEMV (reads 654 MiB HC weights ONCE for all M rows!).
__global__ void hc_down_inject_gemv_m_kernel(
    const half* __restrict__ normed,       // [M, 8192]
    const half* __restrict__ down_w,       // [256, 8192]
    const half* __restrict__ inject_w,     // [4, 8192] or nullptr
    half* __restrict__ lowrank_out,        // [M, 256]
    float* __restrict__ post_out,          // [M, 4] or nullptr
    int M
) {
    const int row = blockIdx.x;  // 0..255 = down, 256..259 = inject
    const int tid = threadIdx.x; // 0..255
    const bool is_inj = (row >= 256);
    if (is_inj && (inject_w == nullptr || post_out == nullptr)) return;

    const half* w_row = is_inj ? (inject_w + static_cast<size_t>(row - 256) * 8192)
                               : (down_w + static_cast<size_t>(row) * 8192);
    const float4* w4 = reinterpret_cast<const float4*>(w_row);

    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                float4 xv = reinterpret_cast<const float4*>(normed + static_cast<size_t>(m) * 8192)[k];
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                         fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                         fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                         fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]))))))));
            }
        }
    }
    __shared__ float smem[5][8];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float ws = warp_sum(acc[m]);
            if ((tid & 31) == 0) smem[m][tid >> 5] = ws;
        }
    }
    __syncthreads();
    if (tid < M) {
        float tot = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3]
                  + smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
        if (!is_inj) lowrank_out[static_cast<size_t>(tid) * 256 + row] = __float2half_rn(silu_f32(tot * 0.25f));
        else         post_out[static_cast<size_t>(tid) * 4 + (row - 256)] = 2.0f * sigmoid_f32(tot * 0.25f);
    }
}

// Multi-row (M=2..5) Fused HC Up [8192, 256] + Sigmoid + Stream-Collapse GEMV (reads up_w ONCE for all M rows!).
__global__ void hc_up_collapse_gemv_m_kernel(
    const half* __restrict__ normed,       // [M, 4, 2048]
    const half* __restrict__ lowrank,      // [M, 256]
    const half* __restrict__ up_w,         // [4, 2048, 256]
    half* __restrict__ mixed_out,          // [M, 2048]
    int M
) {
    __shared__ half s_low[5][256];
    for (int i = threadIdx.x; i < M * 256; i += blockDim.x) {
        s_low[i >> 8][i & 255] = lowrank[i];
    }
    __syncthreads();

    const int d = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (d >= 2048) return;
    const int lane = threadIdx.x & 31;

    float mixed[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = static_cast<size_t>(h) * 2048 + d;
        const float4* w4 = reinterpret_cast<const float4*>(up_w + row_idx * 256);
        float4 wv = __ldcs(w4 + lane);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                float4 lv = reinterpret_cast<const float4*>(s_low[m])[lane];
                const half2* lh = reinterpret_cast<const half2*>(&lv);
                float2 lf0 = __half22float2(lh[0]), lf1 = __half22float2(lh[1]);
                float2 lf2 = __half22float2(lh[2]), lf3 = __half22float2(lh[3]);
                float dot = fmaf(lf0.x, wf0.x, fmaf(lf0.y, wf0.y,
                            fmaf(lf1.x, wf1.x, fmaf(lf1.y, wf1.y,
                            fmaf(lf2.x, wf2.x, fmaf(lf2.y, wf2.y,
                            fmaf(lf3.x, wf3.x, lf3.y * wf3.y)))))));
                dot = warp_sum(dot);
                if (lane == 0) {
                    mixed[m] += sigmoid_f32(dot) * __half2float(normed[static_cast<size_t>(m) * 8192 + row_idx]);
                }
            }
        }
    }
    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            mixed_out[static_cast<size_t>(m) * 2048 + d] = __float2half_rn(mixed[m] * 0.25f);
        }
    }
}

// Multi-SM M=1..5 MoE Router GEMV [256, 2048] -> exact FP32 logits (reads router_w ONCE for all M rows, zero cuBLAS!).
__global__ void moe_router_gemv_m_multis_f32_kernel(
    const half* __restrict__ x_in,         // [M, 2048]
    const half* __restrict__ router_w,     // [256, 2048]
    float* __restrict__ logits_out,        // [M, 256] FP32
    int M
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp_id;  // 64 blocks x 4 warps = 256 experts
    if (e >= 256) return;

    const float4* w4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(e) * 2048);
    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = lane; k < 256; k += 32) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(m) * 2048) + k);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                         fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                         fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                         fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float ws = warp_sum(acc[m]);
            if (lane == 0) logits_out[static_cast<size_t>(m) * 256 + e] = ws;
        }
    }
}

// Multi-SM M=1 MoE Router GEMV [256, 2048] -> exact FP32 logits (matches ExLlamaV3 router_dtype=fp32!).
__global__ void moe_router_gemv_m1_multis_f32_kernel(
    const half* __restrict__ x_in,         // [2048]
    const half* __restrict__ router_w,     // [256, 2048]
    float* __restrict__ logits_out         // [256] FP32
) {
    __shared__ half s_x[2048];
    const float4* x4 = reinterpret_cast<const float4*>(x_in);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sx4[i] = x4[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp_id;  // 64 blocks x 4 warps = 256 experts (2x SM occupancy!)
    if (e >= 256) return;

    const float4* w4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(e) * 2048);
    float acc = 0.0f;
    #pragma unroll
    for (int k = lane; k < 256; k += 32) {
        float4 xv = sx4[k];
        float4 wv = __ldcs(w4 + k);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) logits_out[e] = acc;
}

__global__ void moe_router_top8_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ top8_ids,
    float* __restrict__ top8_w,
    int M,
    bool norm_topk_prob
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    if (m >= M) return;

    __shared__ float s_prob[256];
    __shared__ float s_red[8];

    const float v = logits[static_cast<size_t>(m) * 256 + tid];
    float wm = warp_max(v);
    if ((tid & 31) == 0) s_red[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        s_red[0] = mx;
    }
    __syncthreads();
    float ex = expf(v - s_red[0]);
    float ws = warp_sum(ex);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = 1.0f / tot;
    }
    __syncthreads();
    s_prob[tid] = ex * s_red[0];
    __syncthreads();

    // Warp-parallel Top-8 extraction (32 threads in warp 0 instead of 1 serial thread!)
    if (tid < 32) {
        int32_t ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int e = tid + r * 32;
                float p = s_prob[e];
                if (p > best_v) { best_v = p; best_i = e; }
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, s);
                int oi = __shfl_xor_sync(0xffffffffu, best_i, s);
                if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
            }
            if (tid == 0) {
                ids[k] = best_i;
                vals[k] = best_v;
                wsum += best_v;
                s_prob[best_i] = -2.0f;
            }
            __syncwarp();
        }
        if (tid == 0) {
            const float inv = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (int k = 0; k < 8; ++k) {
                top8_ids[m * 8 + k] = ids[k];
                top8_w[m * 8 + k] = vals[k] * inv;
            }
        }
    }
}

// Legacy 1-block fused fallback (kept for reference only; multi-SM path above runs 6x faster!).
__global__ void moe_router_gemv_top8_m1_kernel(
    const half* __restrict__ x_in,         // [2048]
    const half* __restrict__ router_w,     // [256, 2048]
    int32_t* __restrict__ top8_ids,        // [8]
    float* __restrict__ top8_w,            // [8]
    bool norm_topk_prob
) {
    __shared__ half s_x[2048];
    const int tid = threadIdx.x;  // 0..1023
    for (int i = tid; i < 2048; i += 1024) s_x[i] = x_in[i];
    __syncthreads();

    const int warp_id = tid >> 5;  // 0..31
    const int lane = tid & 31;     // 0..31
    __shared__ float s_logits[256];

    const float4* x4 = reinterpret_cast<const float4*>(s_x);  // 256 float4s -> 8 per lane!
    for (int e = warp_id; e < 256; e += 32) {
        const float4* w4 = reinterpret_cast<const float4*>(router_w + static_cast<size_t>(e) * 2048);
        float acc = 0.0f;
        #pragma unroll
        for (int k = lane; k < 256; k += 32) {
            float4 xv = x4[k];
            float4 wv = __ldcs(w4 + k);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xh[j]);
                float2 wf = __half22float2(wh[j]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) s_logits[e] = acc;
    }
    __syncthreads();

    // Softmax + Top-8 on first 256 threads
    __shared__ float s_red[8];
    if (tid < 256) {
        float v = s_logits[tid];
        float wm = warp_max(v);
        if ((tid & 31) == 0) s_red[tid >> 5] = wm;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = s_red[0];
        for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s_red[i]);
        s_red[0] = mx;
    }
    __syncthreads();
    if (tid < 256) {
        float ex = expf(s_logits[tid] - s_red[0]);
        s_logits[tid] = ex;
        float ws = warp_sum(ex);
        if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        float inv_tot = 1.0f / tot;
        int32_t ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int bi = 0;
            float bv = -1.0f;
            for (int e = 0; e < 256; ++e) {
                if (s_logits[e] > bv) { bv = s_logits[e]; bi = e; }
            }
            ids[k] = bi;
            vals[k] = bv * inv_tot;
            wsum += vals[k];
            s_logits[bi] = -2.0f;
        }
        float inv = (norm_topk_prob && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 8; ++k) {
            top8_ids[k] = ids[k];
            top8_w[k] = vals[k] * inv;
        }
    }
}

// Device-pointer position wrappers for static WDDM CUDA Graph decode (M=1).
__global__ void qsa_qkv_prep_k4v4_devpos_kernel(
    const half* __restrict__ q_proj_in,
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ iq_norm_bf16,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    half* __restrict__ idx_q_out,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos,
    float rope_theta,
    float eps
) {
    const int pos = *d_pos;
    const int kind = blockIdx.y;
    const int d = threadIdx.x;
    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        const int h = kind;
        const half* q_src = q_proj_in + h * 512;
        const half* g_src = q_src + 256;
        float qv = __half2float(q_src[d]);
        float sq = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * (1.0f + bf16_bits_to_f32(q_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        q_out[h * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[h * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = block_table[pos >> 4];
        const int slot = pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        float kv = __half2float(k_proj_in[kvh * 256 + d]);
        float sq = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * (1.0f + bf16_bits_to_f32(k_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[kvh * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22 && d < 128) {
        const int ih = kind - 18;
        float iqv = __half2float(idx_qk_in[ih * 128 + d]);
        float sq = warp_sum(iqv * iqv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        idx_q_out[ih * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

__global__ void qsa_pool_index_keys_tail_devpos_kernel(
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    uint16_t* __restrict__ pk_pool_layer,
    half* __restrict__ raw_k_tail_io,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ d_pos,
    float rope_theta,
    float eps
) {
    const int pos = *d_pos;
    const int d = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ float s_red[4];
    const int lane4 = pos & 3;
    raw_k_tail_io[lane4 * 128 + d] = idx_qk_in[512 + d];
    __syncthreads();
    if (lane4 == 3) {
        float m = 0.25f * (
            __half2float(raw_k_tail_io[0 * 128 + d]) +
            __half2float(raw_k_tail_io[1 * 128 + d]) +
            __half2float(raw_k_tail_io[2 * 128 + d]) +
            __half2float(raw_k_tail_io[3 * 128 + d])
        );
        float sq = warp_sum(m * m);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
        __syncthreads();
        const int page_id = block_table[pos >> 4];
        const int blk_in_page = (pos & 15) >> 2;
        pk_pool_layer[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + d] = f32_to_bf16_bits(s_mean[d]);
    }
}

// High-speed 8-Warp Split-KV QSA FlashAttention (M=1, H32-rotated k4v4, ZERO __syncthreads() in KV loop!):
//   Each block (256 threads = 8 warps) handles 1 Q head h=0..15.
//   Each warp owns 1/8th of the KV tokens independently; each lane owns 8 dims (1 per 32-group: lane + g*32)!
//   Because lane covers exact group-32 indices, H32 rotation is just wht32_warp_norm() per group!
__global__ void qsa_attn_k4v4_paged_devpos_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_blocks,
    half* __restrict__ out_f16,
    const int32_t* __restrict__ d_pos,
    int block_topk
) {
    const int pos = *d_pos;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;     // 0..255
    const int warp_id = tid >> 5;    // 0..7
    const int lane = tid & 31;       // 0..31
    const int kvh = h >> 3;
    const int kv_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    // Preload and H32-rotate Q[h, 0..255] into shared memory once!
    __shared__ float s_q[256];
    {
        float qv = __half2float(q_in[h * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    __syncthreads();

    // Load 8 H32-rotated Q elements into registers for this lane (g=0..7 -> dim g*32 + lane)
    float q_reg[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) q_reg[g] = s_q[g * 32 + lane];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_token_warp = [&](int kv_pos) {
        const int page_id = block_table[kv_pos >> 4];
        const int slot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float k_sc = __half2float(reinterpret_cast<const half*>(kp)[g]);
            const int d = g * 32 + lane;
            const uint8_t byte = kp[16 + (d >> 1)];
            const int nib = (d & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
            dot = fmaf(q_reg[g], (static_cast<float>(nib) - 7.5f) * k_sc, dot);
        }
        const float score = warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float v_sc = __half2float(reinterpret_cast<const half*>(vp)[g]);
            const int d = g * 32 + lane;
            const uint8_t byte = vp[16 + (d >> 1)];
            const int nib = (d & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
            acc[g] = acc[g] * alpha + p * ((static_cast<float>(nib) - 7.5f) * v_sc);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int kv_pos = warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_token_warp(kv_pos);
        }
    } else {
        for (int i = warp_id; i < block_topk; i += 8) {
            int blk = sel_blocks[i];
            if (blk < 0) continue;
            int bp = blk * 4;
            for (int j = 0; j < 4; ++j) if (bp + j < kv_len) attend_token_warp(bp + j);
        }
        const int tail_start = (kv_len >> 2) << 2;
        if (warp_id == 0) {
            for (int kv_pos = tail_start; kv_pos < kv_len; ++kv_pos) attend_token_warp(kv_pos);
        }
    }

    // Merge online softmax across the 8 warps via shared memory
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[warp_id] = m_max;
        s_l[warp_id] = l_sum;
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_acc[warp_id][g * 32 + lane] = acc[g];
    __syncthreads();

    // Each thread tid=0..255 merges dimension `tid` across all 8 warps + applies inverse H32 + sigmoid gate!
    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - g_max);
            g_l += s_l[w] * sc;
            g_o += s_acc[w][tid] * sc;
        }
    }
    const float o_rot = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float o = wht32_warp_norm(o_rot);
    const float gv = __half2float(gate_in[h * 256 + tid]);
    out_f16[h * 256 + tid] = __float2half_rn(o * sigmoid_f32(gv));
}

void launch_hc_mix_f16(
    cublasHandle_t cublas,
    const HyperConnectionWeights& hc,
    const float* streams_f32,
    half* mixed_out_f16,
    float* post_out_f32,
    half* scratch_normed,
    half* scratch_lowrank,
    half* scratch_up,
    half* scratch_inj,
    int M,
    float eps,
    cudaStream_t stream
) {
    launch_hc_norm_f32_to_f16(streams_f32, hc.hc_norm.ptr, scratch_normed, M, 4, 2048, eps, stream);
    if (M == 1 && !exl3_force_reference()) {
        const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
        hc_down_inject_gemv_m1_kernel<<<has_inj ? 65 : 64, 256, 0, stream>>>(
            scratch_normed,
            reinterpret_cast<const half*>(hc.input_mix_down.ptr),
            has_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
            scratch_lowrank,
            post_out_f32
        );
        hc_up_collapse_gemv_m1_kernel<<<256, 256, 0, stream>>>(
            scratch_normed,
            scratch_lowrank,
            reinterpret_cast<const half*>(hc.input_mix_up.ptr),
            mixed_out_f16
        );
        return;
    }
    if (M <= 5 && !exl3_force_reference()) {
        const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
        hc_down_inject_gemv_m_kernel<<<has_inj ? 260 : 256, 256, 0, stream>>>(
            scratch_normed,
            reinterpret_cast<const half*>(hc.input_mix_down.ptr),
            has_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
            scratch_lowrank,
            post_out_f32,
            M
        );
        hc_up_collapse_gemv_m_kernel<<<256, 256, 0, stream>>>(
            scratch_normed,
            scratch_lowrank,
            reinterpret_cast<const half*>(hc.input_mix_up.ptr),
            mixed_out_f16,
            M
        );
        return;
    }

    launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr),
                            scratch_lowrank, M, 8192, 256, stream);
    hc_silu_div4_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_lowrank, M * 256);
    launch_dense_linear_f16(cublas, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr),
                            scratch_up, M, 256, 8192, stream);
    hc_collapse_mean_kernel<<<(M * 2048 + 255) / 256, 256, 0, stream>>>(scratch_normed, scratch_up, mixed_out_f16, M, 2048);

    if (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr) {
        launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.block_inject.ptr),
                                scratch_inj, M, 8192, 4, stream);
        hc_post_sigmoid2_kernel<<<(M * 4 + 31) / 32, 32, 0, stream>>>(scratch_inj, post_out_f32, M * 4);
    }
}

void launch_hc_apply_f32(
    float* streams_f32,
    const half* branch_f16,
    const float* post_f32,
    int M,
    int hc_count,
    int hidden_size,
    cudaStream_t stream
) {
    const int n = M * hidden_size;
    hc_apply_f32_kernel<<<(n + 255) / 256, 256, 0, stream>>>(streams_f32, branch_f16, post_f32, M, hc_count, hidden_size);
}

void launch_gdn_proj_ab_m_fast(
    const half* x_in,
    const half* w_a,
    const half* w_b,
    half* out_a,
    half* out_b,
    int M,
    cudaStream_t stream
) {
    if (M == 1) {
        gdn_proj_ab_m1_kernel<<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b);
    } else {
        gdn_proj_ab_m_kernel<<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
    }
}

void launch_gdn_proj_ab_m1_fast(
    const half* x_in,
    const half* w_a,
    const half* w_b,
    half* out_a,
    half* out_b,
    cudaStream_t stream
) {
    gdn_proj_ab_m1_kernel<<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b);
}

void launch_gdn_conv1d_silu_f16(
    const half* in_qkv,
    const uint16_t* conv_w_bf16,
    half* conv_state_io,
    half* out_qkv,
    int T,
    int channels,
    cudaStream_t stream
) {
    gdn_conv1d_silu_kernel<<<(channels + 255) / 256, 256, 0, stream>>>(
        in_qkv, conv_w_bf16, conv_state_io, out_qkv, T, channels
    );
}

void launch_gdn_recurrence_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    int T,
    cudaStream_t stream
) {
    gdn_recurrence_f32_kernel<<<32, 128, 0, stream>>>(
        conv_qkv, in_a, in_b, A_log_bf16, dt_bias_bf16, ssm_state_io, y_out, T
    );
}

void launch_gdn_gated_rmsnorm_f16(
    half* y_io,
    const half* z_in,
    const uint16_t* norm_w_bf16,
    int M,
    float eps,
    cudaStream_t stream
) {
    gdn_gated_rmsnorm_kernel<<<M * 32, 128, 0, stream>>>(y_io, z_in, norm_w_bf16, M, eps);
}

void launch_qsa_prep_and_write_k4v4(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    const uint16_t* ik_norm_bf16,
    half* q_out,
    half* gate_out,
    half* idx_q_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    int T,
    int pos_offset,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(T, 22);
    qsa_qkv_prep_k4v4_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in,
        q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out,
        k_pool_layer, v_pool_layer, block_table,
        T, pos_offset, rope_theta, eps
    );
    qsa_pool_index_keys_tail_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io,
        block_table, T, pos_offset, rope_theta, eps
    );
}

void launch_qsa_indexer_topk(
    const half* idx_q,
    const uint16_t* pk_pool_layer,
    const int32_t* block_table,
    float* scores_scratch,
    int32_t* sel_blocks_out,
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream
) {
    const int max_blocks = (pos_offset + T + 3) >> 2;
    if (max_blocks <= 0) return;
    dim3 block(32, 8);
    dim3 grid((max_blocks + 7) / 8, T);
    qsa_indexer_score_kernel<<<grid, block, 0, stream>>>(
        idx_q, pk_pool_layer, block_table, scores_scratch, T, pos_offset, max_blocks
    );
    qsa_indexer_select_topk_kernel<<<T, 1, 0, stream>>>(
        scores_scratch, sel_blocks_out, T, pos_offset, max_blocks, block_topk
    );
}

void launch_qsa_attn_k4v4_paged(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    const int32_t* sel_blocks,
    half* out_f16,
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream
) {
    dim3 grid(T, 16);
    qsa_attn_k4v4_paged_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, sel_blocks,
        out_f16, T, pos_offset, block_topk
    );
}

void launch_moe_router_gemv_top8_m1(
    const half* x_in,
    const half* router_w,
    int32_t* top8_ids,
    float* top8_weights,
    bool norm_topk_prob,
    cudaStream_t stream
) {
    // Use tiny static/device scratch? Better: pass router_logits in overload, or use 32-block + top8 cleanly!
    // We'll call moe_router_gemv_m1_multis_kernel via launch_moe_router_m1_fast below.
    moe_router_gemv_top8_m1_kernel<<<1, 1024, 0, stream>>>(x_in, router_w, top8_ids, top8_weights, norm_topk_prob);
}

void launch_dense_linear_f16_to_f32(
    cublasHandle_t cublas,
    const half* x,
    const half* w_nk,
    float* y_f32,
    int M,
    int K,
    int N,
    cudaStream_t stream
) {
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmEx(
        cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_nk, CUDA_R_16F, K,
        x, CUDA_R_16F, K,
        &beta,
        y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

void launch_hc_apply_and_mix_f16(
    cublasHandle_t cublas,
    const HyperConnectionWeights& hc,
    float* streams_f32_io,
    const half* prev_branch_f16,
    const float* prev_post_f32,
    half* mixed_out_f16,
    float* post_out_f32,
    half* scratch_normed,
    half* scratch_lowrank,
    half* scratch_up,
    half* scratch_inj,
    int M,
    float eps,
    cudaStream_t stream
) {
    hc_apply_and_norm_f32_to_f16_kernel<<<M * 4, 256, 0, stream>>>(
        streams_f32_io, prev_branch_f16, prev_post_f32, hc.hc_norm.ptr, scratch_normed, M, 4, 2048, eps
    );
    if (M == 1 && !exl3_force_reference()) {
        const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
        hc_down_inject_gemv_m1_kernel<<<has_inj ? 65 : 64, 256, 0, stream>>>(
            scratch_normed,
            reinterpret_cast<const half*>(hc.input_mix_down.ptr),
            has_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
            scratch_lowrank,
            post_out_f32
        );
        hc_up_collapse_gemv_m1_kernel<<<256, 256, 0, stream>>>(
            scratch_normed,
            scratch_lowrank,
            reinterpret_cast<const half*>(hc.input_mix_up.ptr),
            mixed_out_f16
        );
        return;
    }
    if (M <= 5 && !exl3_force_reference()) {
        const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
        hc_down_inject_gemv_m_kernel<<<has_inj ? 260 : 256, 256, 0, stream>>>(
            scratch_normed,
            reinterpret_cast<const half*>(hc.input_mix_down.ptr),
            has_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
            scratch_lowrank,
            post_out_f32,
            M
        );
        hc_up_collapse_gemv_m_kernel<<<256, 256, 0, stream>>>(
            scratch_normed,
            scratch_lowrank,
            reinterpret_cast<const half*>(hc.input_mix_up.ptr),
            mixed_out_f16,
            M
        );
        return;
    }
    launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr),
                            scratch_lowrank, M, 8192, 256, stream);
    hc_silu_div4_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_lowrank, M * 256);
    launch_dense_linear_f16(cublas, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr),
                            scratch_up, M, 256, 8192, stream);
    hc_collapse_mean_kernel<<<(M * 2048 + 255) / 256, 256, 0, stream>>>(scratch_normed, scratch_up, mixed_out_f16, M, 2048);
    if (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr) {
        launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.block_inject.ptr),
                                scratch_inj, M, 8192, 4, stream);
        hc_post_sigmoid2_kernel<<<(M * 4 + 31) / 32, 32, 0, stream>>>(scratch_inj, post_out_f32, M * 4);
    }
}

void launch_moe_router_m_fast(
    const half* x_in,
    const half* router_w,
    float* scratch_logits_m256_f32,
    int32_t* top8_ids,
    float* top8_weights,
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
) {
    if (M == 1) {
        moe_router_gemv_m1_multis_f32_kernel<<<64, 128, 0, stream>>>(x_in, router_w, scratch_logits_m256_f32);
    } else {
        moe_router_gemv_m_multis_f32_kernel<<<64, 128, 0, stream>>>(x_in, router_w, scratch_logits_m256_f32, M);
    }
    moe_router_top8_f32_kernel<<<M, 256, 0, stream>>>(scratch_logits_m256_f32, top8_ids, top8_weights, M, norm_topk_prob);
}

void launch_moe_router_m1_fast(
    const half* x_in,
    const half* router_w,
    float* scratch_logits_256_f32,
    int32_t* top8_ids,
    float* top8_weights,
    bool norm_topk_prob,
    cudaStream_t stream
) {
    moe_router_gemv_m1_multis_f32_kernel<<<64, 128, 0, stream>>>(x_in, router_w, scratch_logits_256_f32);
    moe_router_top8_f32_kernel<<<1, 256, 0, stream>>>(scratch_logits_256_f32, top8_ids, top8_weights, 1, norm_topk_prob);
}

void launch_moe_router_top8_f32(
    const float* router_logits_f32,
    int32_t* top8_ids,
    float* top8_weights,
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
) {
    moe_router_top8_f32_kernel<<<M, 256, 0, stream>>>(router_logits_f32, top8_ids, top8_weights, M, norm_topk_prob);
}

void launch_qsa_prep_and_write_k4v4_devpos(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    const uint16_t* ik_norm_bf16,
    half* q_out,
    half* gate_out,
    half* idx_q_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    const int32_t* d_pos,
    float rope_theta,
    float eps,
    cudaStream_t stream
) {
    dim3 grid(1, 22);
    qsa_qkv_prep_k4v4_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in,
        q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out,
        k_pool_layer, v_pool_layer, block_table, d_pos, rope_theta, eps
    );
    qsa_pool_index_keys_tail_devpos_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, block_table, d_pos, rope_theta, eps
    );
}

void launch_qsa_attn_k4v4_paged_devpos(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    const int32_t* sel_blocks,
    half* out_f16,
    const int32_t* d_pos,
    int block_topk,
    cudaStream_t stream
) {
    dim3 grid(1, 16);
    qsa_attn_k4v4_paged_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, sel_blocks, out_f16, d_pos, block_topk
    );
}

void launch_moe_router_top8_f16(
    const half* router_logits,
    int32_t* top8_ids,
    float* top8_weights,
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
) {
    moe_router_top8_kernel<<<M, 256, 0, stream>>>(router_logits, top8_ids, top8_weights, M, norm_topk_prob);
}

// =============================================================================
// PLE Kernels (Scatter, Signed-Sqrt Gate-Norm, Dilated Conv1D K=4 dilation=3)
// =============================================================================
__global__ void ple_scatter_f16_kernel(
    const half* __restrict__ unique_rows,
    const int32_t* __restrict__ inverse,
    half* __restrict__ out,
    int T
) {
    const int th = blockIdx.x;  // 0 .. T*16 - 1
    const int d = threadIdx.x;  // 0..127
    if (th >= T * 16) return;
    const int u = inverse[th];
    out[static_cast<size_t>(th) * 128 + d] = unique_rows[static_cast<size_t>(u) * 128 + d];
}

// 1 block (256 threads) per (m, stream s=0..3) over D=2048 (8 elems/thread)
__global__ void ple_gate_norm_f16_kernel(
    const half* __restrict__ raw_keys,
    const half* __restrict__ values,
    const float* __restrict__ streams_f32,
    const uint16_t* __restrict__ nk_bf16,
    const uint16_t* __restrict__ nq_bf16,
    const uint16_t* __restrict__ nc_bf16,
    half* __restrict__ gated_val_out,
    half* __restrict__ normed_conv_out,
    int M,
    float eps
) {
    const int ms = blockIdx.x;  // 0 .. M*4 - 1
    const int m = ms >> 2;
    const int s = ms & 3;
    const int tid = threadIdx.x;  // 0..255
    if (m >= M) return;

    const size_t base = static_cast<size_t>(ms) * 2048;
    const half* rk_ptr = raw_keys + base;
    const float* q_ptr = streams_f32 + base;
    const half* v_ptr = values + static_cast<size_t>(m) * 2048;
    const uint16_t* nk = nk_bf16 + s * 2048;
    const uint16_t* nq = nq_bf16 + s * 2048;
    const uint16_t* nc = nc_bf16 + s * 2048;

    float rk[8], hq[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        rk[i] = __half2float(rk_ptr[d]);
        hq[i] = q_ptr[d];
        sq_k += rk[i] * rk[i];
        sq_q += hq[i] * hq[i];
    }

    __shared__ float s_k[8], s_q[8], s_bcast[4];
    float wk = warp_sum(sq_k);
    float wq = warp_sum(sq_q);
    if ((tid & 31) == 0) {
        s_k[tid >> 5] = wk;
        s_q[tid >> 5] = wq;
    }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { tk += s_k[i]; tq += s_q[i]; }
        s_bcast[0] = rsqrtf(tk / 2048.0f + eps);
        s_bcast[1] = rsqrtf(tq / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_k = s_bcast[0];
    const float inv_q = s_bcast[1];

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        float kv = rk[i] * inv_k * (1.0f + bf16_bits_to_f32(nk[d]));
        float qv = hq[i] * inv_q * (1.0f + bf16_bits_to_f32(nq[d]));
        dot = fmaf(kv, qv, dot);
    }
    float wd = warp_sum(dot);
    if ((tid & 31) == 0) s_k[tid >> 5] = wd;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int i = 0; i < 8; ++i) td += s_k[i];
        float g = td * rsqrtf(2048.0f);
        float ag = fmaxf(fabsf(g), 1e-6f);
        float sg = ((g >= 0.0f) ? 1.0f : -1.0f) * sqrtf(ag);
        s_bcast[2] = sigmoid_f32(sg);
    }
    __syncthreads();
    const float gate_val = s_bcast[2];

    float gv[8];
    float sq_g = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        float v = gate_val * __half2float(v_ptr[d]);
        gated_val_out[base + d] = __float2half_rn(v);
        gv[i] = v;
        sq_g += v * v;
    }
    float wg = warp_sum(sq_g);
    if ((tid & 31) == 0) s_q[tid >> 5] = wg;
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f;
        for (int i = 0; i < 8; ++i) tg += s_q[i];
        s_bcast[3] = rsqrtf(tg / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_g = s_bcast[3];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = tid + i * 256;
        float nv = gv[i] * inv_g * (1.0f + bf16_bits_to_f32(nc[d]));
        normed_conv_out[base + d] = __float2half_rn(nv);
    }
}

__global__ void ple_dilated_conv_add_f32_kernel(
    float* __restrict__ streams_io,
    half* __restrict__ conv_state_io,
    const half* __restrict__ gated_val,
    const half* __restrict__ normed_conv,
    const uint16_t* __restrict__ conv_w_f16,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    const half* cw = reinterpret_cast<const half*>(conv_w_f16) + c * 4;
    const float w0 = __half2float(cw[0]);
    const float w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]);
    const float w3 = __half2float(cw[3]);

    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __half2float(conv_state_io[i * 8192 + c]);

    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * 8192 + c;
        const float cur = __half2float(normed_conv[idx]);
        // Dilation = 3: taps at ring[0], ring[3], ring[6], cur
        const float acc = ring[0] * w0 + ring[3] * w1 + ring[6] * w2 + cur * w3;
        const float ple_out = __half2float(gated_val[idx]) + silu_f32(acc);
        streams_io[idx] += ple_out;

        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = cur;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state_io[i * 8192 + c] = __float2half_rn(ring[i]);
}

// =============================================================================
// Fused GPU-Resident Top-8 MoE EXL3 GEMV (0 host syncs! K=2.5 trunk / K=2.0 MTP)
// =============================================================================
// Stage 1: Per-(m, k=0..7) pre-WHT128(x[m] * gate_suh) + pre-WHT128(x[m] * up_suh)
// Stage 2: Per-(m, k=0..7, nt=0..31) EXL3 gate & up GEMV -> WHT128 * svh -> SiLU(g)*u
// Stage 3: Per-(m, k=0..7) pre-WHT128(mid * down_suh) -> EXL3 down GEMV -> WHT128 * svh -> weighted sum
__global__ void moe_pre_wht128_kernel(
    const half* __restrict__ x_in,
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ xh_out,   // [M * 8, dim]
    int M,
    int dim,
    int proj_kind                // 0 = gate_suh, 1 = up_suh, 2 = down_suh (x_in is [M*8, 512])
) {
    const int blocks_per_row = dim >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = M * 8 * blocks_per_row;
    if (warp_global >= total_warps) return;

    const int mk = warp_global / blocks_per_row;
    const int b = warp_global % blocks_per_row;
    const int m = mk >> 3;
    const int eid = top8_ids[mk];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const half* suh = reinterpret_cast<const half*>(
        (proj_kind == 0) ? ent.gate_suh : ((proj_kind == 1) ? ent.up_suh : ent.down_suh)
    );
    const half* src = (proj_kind == 2)
                          ? (x_in + static_cast<size_t>(mk) * dim)
                          : (x_in + static_cast<size_t>(m) * dim);

    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const half2* s_h2 = reinterpret_cast<const half2*>(src + col);
    const half2* u_h2 = reinterpret_cast<const half2*>(suh + col);

    float v0 = __half2float(__low2half(s_h2[0])) * __half2float(__low2half(u_h2[0]));
    float v1 = __half2float(__high2half(s_h2[0])) * __half2float(__high2half(u_h2[0]));
    float v2 = __half2float(__low2half(s_h2[1])) * __half2float(__low2half(u_h2[1]));
    float v3 = __half2float(__high2half(s_h2[1])) * __half2float(__high2half(u_h2[1]));

    // 128-wide orthonormal WHT
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        if (lane & s) { v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3; }
        else          { v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3; }
    }
    constexpr float kInv = 0.08838834764831844f;
    half2* dst = reinterpret_cast<half2*>(xh_out + static_cast<size_t>(mk) * dim + col);
    dst[0] = __halves2half2(__float2half_rn(v0 * kInv), __float2half_rn(v1 * kInv));
    dst[1] = __halves2half2(__float2half_rn(v2 * kInv), __float2half_rn(v3 * kInv));
}

template <int K_X2>
__global__ void moe_exl3_gemv_proj_fast_kernel(
    const half* __restrict__ xh,       // [M * 8, K]
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh,             // [M * 8, N]
    int M,
    int K,
    int N,
    int proj_kind                      // 0 = gate, 1 = up, 2 = down
) {
    const int nt = blockIdx.x;
    const int mk = blockIdx.y;  // 0 .. M*8 - 1
    const int n_tiles = N >> 4;
    if (nt >= n_tiles || mk >= M * 8) return;

    const int eid = top8_ids[mk];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (proj_kind == 0) ? ent.gate_trellis
                            : ((proj_kind == 1) ? ent.up_trellis : ent.down_trellis);

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;  // K_X2*4 u32 / 4 = K_X2 uint4s! (5 for K=2.5, 4 for K=2.0)

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const half* xm = xh + static_cast<size_t>(mk) * K;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];
    __shared__ half s_x[2048];
    const float4* x4 = reinterpret_cast<const float4*>(xm);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    const int n4 = K >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) sx4[i] = x4[i];
    __syncthreads();

    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kt = warp_id; kt < k_tiles; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

        const int kb = kt << 4;
        const float x0 = __half2float(s_x[kb + r0]);
        const float x1 = __half2float(s_x[kb + r0 + 1]);
        const float x2 = __half2float(s_x[kb + r0 + 8]);
        const float x3 = __half2float(s_x[kb + r0 + 9]);
        acc0 = fmaf(x0, __half2float(__low2half(w[0])),
               fmaf(x1, __half2float(__high2half(w[0])),
               fmaf(x2, __half2float(__low2half(w[1])),
               fmaf(x3, __half2float(__high2half(w[1])), acc0))));
        acc1 = fmaf(x0, __half2float(__low2half(w[2])),
               fmaf(x1, __half2float(__high2half(w[2])),
               fmaf(x2, __half2float(__low2half(w[3])),
               fmaf(x3, __half2float(__high2half(w[3])), acc1))));
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float smem[4][16];
    if ((lane & 3) == 0) {
        smem[warp_id][c0] = acc0;
        smem[warp_id][c0 + 8] = acc1;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 16) {
        yh[static_cast<size_t>(mk) * N + nt * 16 + lane] =
            __float2half_rn(smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]);
    }
}

__global__ void moe_exl3_gemv_proj_kernel(
    const half* __restrict__ xh,       // [M * 8, K]
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh,             // [M * 8, N]
    int M,
    int K,
    int N,
    int k_x2,
    int proj_kind                      // 0 = gate, 1 = up, 2 = down
) {
    const int nt = blockIdx.x;
    const int mk = blockIdx.y;  // 0 .. M*8 - 1
    const int n_tiles = N >> 4;
    if (nt >= n_tiles || mk >= M * 8) return;

    const int eid = top8_ids[mk];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (proj_kind == 0) ? ent.gate_trellis
                            : ((proj_kind == 1) ? ent.up_trellis : ent.down_trellis);

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_u16 = k_x2 * 8;
    const int tile_u32_words = k_x2 * 4;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const half* xm = xh + static_cast<size_t>(mk) * K;

    __shared__ uint32_t s_tiles[8][48];
    __shared__ half s_x[2048];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        s_x[i] = xm[i];
    }
    __syncthreads();

    uint32_t* my_tile = s_tiles[warp_id];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kt = warp_id; kt < k_tiles; kt += 8) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint32_t* g_tile = reinterpret_cast<const uint32_t*>(trellis + tile_idx * tile_u16);
        if (lane < tile_u32_words) my_tile[lane] = __ldcs(g_tile + lane);
        if (tile_u32_words > 32 && (lane + 32) < tile_u32_words) {
            my_tile[lane + 32] = __ldcs(g_tile + lane + 32);
        }
        __syncwarp();

        half2 w[4];
        exl3::dq8_mul1_dispatch(k_x2, my_tile, lane, w);

        const int kb = kt << 4;
        const float x0 = __half2float(s_x[kb + r0]);
        const float x1 = __half2float(s_x[kb + r0 + 1]);
        const float x2 = __half2float(s_x[kb + r0 + 8]);
        const float x3 = __half2float(s_x[kb + r0 + 9]);
        acc0 = fmaf(x0, __half2float(__low2half(w[0])),
               fmaf(x1, __half2float(__high2half(w[0])),
               fmaf(x2, __half2float(__low2half(w[1])),
               fmaf(x3, __half2float(__high2half(w[1])), acc0))));
        acc1 = fmaf(x0, __half2float(__low2half(w[2])),
               fmaf(x1, __half2float(__high2half(w[2])),
               fmaf(x2, __half2float(__low2half(w[3])),
               fmaf(x3, __half2float(__high2half(w[3])), acc1))));
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float smem[8][16];
    if ((lane & 3) == 0) {
        smem[warp_id][c0] = acc0;
        smem[warp_id][c0 + 8] = acc1;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[w][lane];
        yh[static_cast<size_t>(mk) * N + nt * 16 + lane] = __float2half_rn(sum);
    }
}

__global__ void moe_post_wht128_kernel(
    const half* __restrict__ yh,
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ out,
    int M,
    int dim,
    int proj_kind                // 0 = gate_svh, 1 = up_svh, 2 = down_svh
) {
    const int blocks_per_row = dim >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * 8 * blocks_per_row) return;

    const int mk = warp_global / blocks_per_row;
    const int b = warp_global % blocks_per_row;
    const int eid = top8_ids[mk];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const half* svh = reinterpret_cast<const half*>(
        (proj_kind == 0) ? ent.gate_svh : ((proj_kind == 1) ? ent.up_svh : ent.down_svh)
    );

    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const half2* y_h2 = reinterpret_cast<const half2*>(yh + static_cast<size_t>(mk) * dim + col);
    float v0 = __half2float(__low2half(y_h2[0]));
    float v1 = __half2float(__high2half(y_h2[0]));
    float v2 = __half2float(__low2half(y_h2[1]));
    float v3 = __half2float(__high2half(y_h2[1]));

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        if (lane & s) { v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3; }
        else          { v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3; }
    }
    constexpr float kInv = 0.08838834764831844f;
    const half2* s_h2 = reinterpret_cast<const half2*>(svh + col);
    v0 *= kInv * __half2float(__low2half(s_h2[0]));
    v1 *= kInv * __half2float(__high2half(s_h2[0]));
    v2 *= kInv * __half2float(__low2half(s_h2[1]));
    v3 *= kInv * __half2float(__high2half(s_h2[1]));

    half2* dst = reinterpret_cast<half2*>(out + static_cast<size_t>(mk) * dim + col);
    dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

// =============================================================================
// 1207 MTP Input Combine + GemmaRMSNorm + Argmax
// =============================================================================
__global__ void rmsnorm_gemma_f16_kernel(
    const half* __restrict__ in_f16,
    const uint16_t* __restrict__ norm_w,
    bool is_bf16,
    half* __restrict__ out_f16,
    int M,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const half* x = in_f16 + static_cast<size_t>(m) * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __half2float(x[d]);
        sq += v * v;
    }
    __shared__ float smem[8];
    float ws = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    half* out = out_f16 + static_cast<size_t>(m) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float w = is_bf16 ? bf16_bits_to_f32(norm_w[d]) : __half2float(__ushort_as_half(norm_w[d]));
        out[d] = __float2half_rn(__half2float(x[d]) * inv * (1.0f + w));
    }
}

__global__ void mtp_combine_streams_kernel(
    const half* __restrict__ proj_h,
    const half* __restrict__ proj_e,
    float* __restrict__ streams_out,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 8192) return;
    const int m = idx / 8192;
    const int d = idx & 2047;
    streams_out[idx] = __half2float(proj_h[idx]) + __half2float(proj_e[static_cast<size_t>(m) * 2048 + d]);
}

__global__ void argmax_f16_kernel(const half* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int V) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;

    const half* row = logits + static_cast<size_t>(m) * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = __half2float(row[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s >= 1; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = si[0];
}

// =============================================================================
// Wave 4 Fused M=1 Top-8 MoE (5 launches/layer!) + Fused M=1 Shared Expert (5 launches, 0 cuBLAS/memset!)
// =============================================================================
__device__ __forceinline__ void wht128_warp_f4_ops(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2; v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        if (lane & s) { v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3; }
        else          { v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3; }
    }
    constexpr float kInv = 0.08838834764831844f;
    v0 *= kInv; v1 *= kInv; v2 *= kInv; v3 *= kInv;
}

__global__ void moe_pre_wht128_gate_up_m_kernel(
    const half* __restrict__ x_in,       // [M, 2048]
    const int32_t* __restrict__ top8_ids,// [M * 8]
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ xh_gu_out,        // [2 * M * 8, 2048]: 0..mk-1 = gate, mk..2*mk-1 = up
    int M
) {
    const int mk = M * 8;
    const int total_warps = 2 * mk * 16;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= total_warps) return;
    const int idx = warp_global >> 4;    // 0 .. 2*mk - 1
    const int b = warp_global & 15;      // 0..15 (128-col block)
    const int kind = (idx >= mk) ? 1 : 0;
    const int mk_i = (kind == 0) ? idx : (idx - mk);
    const int m = mk_i >> 3;
    const int eid = top8_ids[mk_i];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const half* suh = reinterpret_cast<const half*>(kind == 0 ? ent.gate_suh : ent.up_suh);
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const half2* s_h2 = reinterpret_cast<const half2*>(x_in + static_cast<size_t>(m) * 2048 + col);
    const half2* u_h2 = reinterpret_cast<const half2*>(suh + col);
    float v0 = __half2float(__low2half(s_h2[0])) * __half2float(__low2half(u_h2[0]));
    float v1 = __half2float(__high2half(s_h2[0])) * __half2float(__high2half(u_h2[0]));
    float v2 = __half2float(__low2half(s_h2[1])) * __half2float(__low2half(u_h2[1]));
    float v3 = __half2float(__high2half(s_h2[1])) * __half2float(__high2half(u_h2[1]));
    wht128_warp_f4_ops(v0, v1, v2, v3);
    half2* dst = reinterpret_cast<half2*>(xh_gu_out + static_cast<size_t>(idx) * 2048 + col);
    dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

template <int K_X2>
__global__ void moe_gemv_gate_up_fused_m_kernel(
    const half* __restrict__ xh_gu,    // [2 * mk, 2048]
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh_gu,          // [2 * mk, 512]
    int mk
) {
    const int nt = blockIdx.x;    // 0..31 (N=512 -> 32 tiles)
    const int idx = blockIdx.y;   // 0 .. 2*mk - 1
    const int kind = (idx >= mk) ? 1 : 0;
    const int mk_i = (kind == 0) ? idx : (idx - mk);
    const int eid = top8_ids[mk_i];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis : ent.up_trellis;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];
    __shared__ half s_x[2048];
    const float4* x4 = reinterpret_cast<const float4*>(xh_gu + static_cast<size_t>(idx) * 2048);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < 256; i += 128) sx4[i] = x4[i];
    __syncthreads();

    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int kt = warp_id; kt < 128; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * 32 + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();
        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
        const int kb = kt << 4;
        const float x0 = __half2float(s_x[kb + r0]);
        const float x1 = __half2float(s_x[kb + r0 + 1]);
        const float x2 = __half2float(s_x[kb + r0 + 8]);
        const float x3 = __half2float(s_x[kb + r0 + 9]);
        acc0 = fmaf(x0, __half2float(__low2half(w[0])),
               fmaf(x1, __half2float(__high2half(w[0])),
               fmaf(x2, __half2float(__low2half(w[1])),
               fmaf(x3, __half2float(__high2half(w[1])), acc0))));
        acc1 = fmaf(x0, __half2float(__low2half(w[2])),
               fmaf(x1, __half2float(__high2half(w[2])),
               fmaf(x2, __half2float(__low2half(w[3])),
               fmaf(x3, __half2float(__high2half(w[3])), acc1))));
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    __shared__ float smem[4][16];
    if ((lane & 3) == 0) {
        smem[warp_id][c0] = acc0;
        smem[warp_id][c0 + 8] = acc1;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 16) {
        yh_gu[static_cast<size_t>(idx) * 512 + nt * 16 + lane] =
            __float2half_rn(smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane]);
    }
}

__global__ void moe_post_silu_pre_down_m_kernel(
    const half* __restrict__ yh_gu,    // [2 * mk, 512]: 0..mk-1 gate, mk..2*mk-1 up
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ xh_down_out,    // [mk, 512]
    int mk
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= mk * 4) return;
    const int mk_i = warp_global >> 2;
    const int b = warp_global & 3;
    const int eid = top8_ids[mk_i];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);

    const half2* yg = reinterpret_cast<const half2*>(yh_gu + static_cast<size_t>(mk_i) * 512 + col);
    float g0 = __half2float(__low2half(yg[0])), g1 = __half2float(__high2half(yg[0]));
    float g2 = __half2float(__low2half(yg[1])), g3 = __half2float(__high2half(yg[1]));
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.gate_svh) + col);
    g0 *= __half2float(__low2half(sg[0])); g1 *= __half2float(__high2half(sg[0]));
    g2 *= __half2float(__low2half(sg[1])); g3 *= __half2float(__high2half(sg[1]));

    const half2* yu = reinterpret_cast<const half2*>(yh_gu + static_cast<size_t>(mk + mk_i) * 512 + col);
    float u0 = __half2float(__low2half(yu[0])), u1 = __half2float(__high2half(yu[0]));
    float u2 = __half2float(__low2half(yu[1])), u3 = __half2float(__high2half(yu[1]));
    wht128_warp_f4_ops(u0, u1, u2, u3);
    const half2* su = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.up_svh) + col);
    u0 *= __half2float(__low2half(su[0])); u1 *= __half2float(__high2half(su[0]));
    u2 *= __half2float(__low2half(su[1])); u3 *= __half2float(__high2half(su[1]));

    const half2* ds = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.down_suh) + col);
    float m0 = silu_f32(g0) * u0 * __half2float(__low2half(ds[0]));
    float m1 = silu_f32(g1) * u1 * __half2float(__high2half(ds[0]));
    float m2 = silu_f32(g2) * u2 * __half2float(__low2half(ds[1]));
    float m3 = silu_f32(g3) * u3 * __half2float(__high2half(ds[1]));
    wht128_warp_f4_ops(m0, m1, m2, m3);

    half2* dst = reinterpret_cast<half2*>(xh_down_out + static_cast<size_t>(mk_i) * 512 + col);
    dst[0] = __halves2half2(__float2half_rn(m0), __float2half_rn(m1));
    dst[1] = __halves2half2(__float2half_rn(m2), __float2half_rn(m3));
}

__global__ void moe_post_wht128_weighted_sum8_m_kernel(
    const half* __restrict__ yh_down,  // [M * 8, 2048]
    const int32_t* __restrict__ top8_ids,
    const float* __restrict__ top8_w,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ out_f16         // [M, 2048]
) {
    const int b = blockIdx.x;          // 0..15 (128-col chunk)
    const int m = blockIdx.y;          // 0..M-1
    const int k = threadIdx.x >> 5;    // 0..7 (1 warp per expert)
    const int lane = threadIdx.x & 31;
    const int mk_i = m * 8 + k;
    const int eid = top8_ids[mk_i];
    const MoeExpertDeviceEntry& ent = experts[eid];
    const int col_local = lane << 2;
    const int col_global = (b << 7) + col_local;

    const half2* yd = reinterpret_cast<const half2*>(yh_down + static_cast<size_t>(mk_i) * 2048 + col_global);
    float v0 = __half2float(__low2half(yd[0])), v1 = __half2float(__high2half(yd[0]));
    float v2 = __half2float(__low2half(yd[1])), v3 = __half2float(__high2half(yd[1]));
    wht128_warp_f4_ops(v0, v1, v2, v3);
    const half2* sv = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.down_svh) + col_global);
    const float w = top8_w[mk_i];
    __shared__ float s_out[8][128];
    s_out[k][col_local + 0] = w * v0 * __half2float(__low2half(sv[0]));
    s_out[k][col_local + 1] = w * v1 * __half2float(__high2half(sv[0]));
    s_out[k][col_local + 2] = w * v2 * __half2float(__low2half(sv[1]));
    s_out[k][col_local + 3] = w * v3 * __half2float(__high2half(sv[1]));
    __syncthreads();

    if (threadIdx.x < 128) {
        const int d = threadIdx.x;
        float sum = s_out[0][d] + s_out[1][d] + s_out[2][d] + s_out[3][d]
                  + s_out[4][d] + s_out[5][d] + s_out[6][d] + s_out[7][d];
        out_f16[static_cast<size_t>(m) * 2048 + (b << 7) + d] = __float2half_rn(sum);
    }
}

// 100% Static CUDA-Graph-Compatible Unique-Expert Deduplication for Top-8 MoE (M=2..5, mk <= 40):
// Deduplicates shared experts across the M speculative verify tokens so each unique expert trellis
// is read from GDDR6 VRAM EXACTLY ONCE instead of up to 5 times!
__global__ void moe_build_unique_experts_kernel(
    const int32_t* __restrict__ top8_ids,  // [mk]
    int32_t* __restrict__ u_eids,          // [mk] (-1 for unused trailing slots)
    int32_t* __restrict__ u_cnt,           // [mk] (1..5)
    int32_t* __restrict__ u_mks,           // [mk * 5]
    int mk
) {
    if (threadIdx.x != 0) return;
    int nu = 0;
    for (int i = 0; i < mk; ++i) {
        const int eid = top8_ids[i];
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (u_eids[u] == eid) { found = u; break; }
        }
        if (found >= 0) {
            int c = u_cnt[found];
            if (c < 5) {
                u_mks[found * 5 + c] = i;
                u_cnt[found] = c + 1;
            }
        } else {
            u_eids[nu] = eid;
            u_cnt[nu] = 1;
            u_mks[nu * 5 + 0] = i;
            ++nu;
        }
    }
    for (int u = nu; u < mk; ++u) {
        u_eids[u] = -1;
        u_cnt[u] = 0;
    }
}

template <int K_X2>
__global__ void moe_gemv_gate_up_grouped_kernel(
    const half* __restrict__ xh_gu,        // [2 * mk, 2048]
    const int32_t* __restrict__ u_eids,    // [mk]
    const int32_t* __restrict__ u_cnt,     // [mk]
    const int32_t* __restrict__ u_mks,     // [mk * 5]
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh_gu,              // [2 * mk, 512]
    int mk
) {
    const int nt = blockIdx.x;    // 0..31
    const int idx = blockIdx.y;   // 0 .. 2*mk - 1
    const int kind = (idx >= mk) ? 1 : 0;
    const int u = (kind == 0) ? idx : (idx - mk);
    const int eid = u_eids[u];
    if (eid < 0) return;

    const int cnt = u_cnt[u];
    const int mk0 = u_mks[u * 5 + 0];
    const int mk1 = (cnt > 1) ? u_mks[u * 5 + 1] : 0;
    const int mk2 = (cnt > 2) ? u_mks[u * 5 + 2] : 0;
    const int mk3 = (cnt > 3) ? u_mks[u * 5 + 3] : 0;
    const int mk4 = (cnt > 4) ? u_mks[u * 5 + 4] : 0;

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis : ent.up_trellis;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];
    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f;

    const size_t kind_off = static_cast<size_t>(kind * mk);
    const half* x0 = xh_gu + (kind_off + static_cast<size_t>(mk0)) * 2048;
    const half* x1 = xh_gu + (kind_off + static_cast<size_t>(mk1)) * 2048;
    const half* x2 = xh_gu + (kind_off + static_cast<size_t>(mk2)) * 2048;
    const half* x3 = xh_gu + (kind_off + static_cast<size_t>(mk3)) * 2048;
    const half* x4 = xh_gu + (kind_off + static_cast<size_t>(mk4)) * 2048;

    for (int kt = warp_id; kt < 128; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * 32 + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

        const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
        const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
        const int kb = kt << 4;

        auto accum = [&](const half* xp, float& r_a0, float& r_a1) {
            const float2 u01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + kb + r0)));
            const float2 u23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + kb + r0 + 8)));
            r_a0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, r_a0))));
            r_a1 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, r_a1))));
        };
        accum(x0, a0_0, a1_0);
        if (cnt > 1) accum(x1, a0_1, a1_1);
        if (cnt > 2) accum(x2, a0_2, a1_2);
        if (cnt > 3) accum(x3, a0_3, a1_3);
        if (cnt > 4) accum(x4, a0_4, a1_4);
    }

    __shared__ float smem[4][5][16];
    auto reduce_store = [&](int c, float s0, float s1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3) == 0) { smem[warp_id][c][c0] = s0; smem[warp_id][c][c0 + 8] = s1; }
    };
    reduce_store(0, a0_0, a1_0);
    if (cnt > 1) reduce_store(1, a0_1, a1_1);
    if (cnt > 2) reduce_store(2, a0_2, a1_2);
    if (cnt > 3) reduce_store(3, a0_3, a1_3);
    if (cnt > 4) reduce_store(4, a0_4, a1_4);
    __syncthreads();

    if (warp_id == 0 && lane < 16) {
        const int col = nt * 16 + lane;
        auto write_out = [&](int c, int mk_i) {
            yh_gu[(kind_off + static_cast<size_t>(mk_i)) * 512 + col] =
                __float2half_rn(smem[0][c][lane] + smem[1][c][lane] + smem[2][c][lane] + smem[3][c][lane]);
        };
        write_out(0, mk0);
        if (cnt > 1) write_out(1, mk1);
        if (cnt > 2) write_out(2, mk2);
        if (cnt > 3) write_out(3, mk3);
        if (cnt > 4) write_out(4, mk4);
    }
}

template <int K_X2>
__global__ void moe_gemv_down_grouped_kernel(
    const half* __restrict__ xh_down,      // [mk, 512]
    const int32_t* __restrict__ u_eids,    // [mk]
    const int32_t* __restrict__ u_cnt,     // [mk]
    const int32_t* __restrict__ u_mks,     // [mk * 5]
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh_down             // [mk, 2048]
) {
    const int nt = blockIdx.x;    // 0..127 (N=2048)
    const int u = blockIdx.y;     // 0..mk-1
    const int eid = u_eids[u];
    if (eid < 0) return;

    const int cnt = u_cnt[u];
    const int mk0 = u_mks[u * 5 + 0];
    const int mk1 = (cnt > 1) ? u_mks[u * 5 + 1] : 0;
    const int mk2 = (cnt > 2) ? u_mks[u * 5 + 2] : 0;
    const int mk3 = (cnt > 3) ? u_mks[u * 5 + 3] : 0;
    const int mk4 = (cnt > 4) ? u_mks[u * 5 + 4] : 0;

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = ent.down_trellis;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];
    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f;

    const half* x0 = xh_down + static_cast<size_t>(mk0) * 512;
    const half* x1 = xh_down + static_cast<size_t>(mk1) * 512;
    const half* x2 = xh_down + static_cast<size_t>(mk2) * 512;
    const half* x3 = xh_down + static_cast<size_t>(mk3) * 512;
    const half* x4 = xh_down + static_cast<size_t>(mk4) * 512;

    for (int kt = warp_id; kt < 32; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * 128 + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

        const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
        const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
        const int kb = kt << 4;

        auto accum = [&](const half* xp, float& r_a0, float& r_a1) {
            const float2 u01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + kb + r0)));
            const float2 u23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + kb + r0 + 8)));
            r_a0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, r_a0))));
            r_a1 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, r_a1))));
        };
        accum(x0, a0_0, a1_0);
        if (cnt > 1) accum(x1, a0_1, a1_1);
        if (cnt > 2) accum(x2, a0_2, a1_2);
        if (cnt > 3) accum(x3, a0_3, a1_3);
        if (cnt > 4) accum(x4, a0_4, a1_4);
    }

    __shared__ float smem[4][5][16];
    auto reduce_store = [&](int c, float s0, float s1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3) == 0) { smem[warp_id][c][c0] = s0; smem[warp_id][c][c0 + 8] = s1; }
    };
    reduce_store(0, a0_0, a1_0);
    if (cnt > 1) reduce_store(1, a0_1, a1_1);
    if (cnt > 2) reduce_store(2, a0_2, a1_2);
    if (cnt > 3) reduce_store(3, a0_3, a1_3);
    if (cnt > 4) reduce_store(4, a0_4, a1_4);
    __syncthreads();

    if (warp_id == 0 && lane < 16) {
        const int col = nt * 16 + lane;
        auto write_out = [&](int c, int mk_i) {
            yh_down[static_cast<size_t>(mk_i) * 2048 + col] =
                __float2half_rn(smem[0][c][lane] + smem[1][c][lane] + smem[2][c][lane] + smem[3][c][lane]);
        };
        write_out(0, mk0);
        if (cnt > 1) write_out(1, mk1);
        if (cnt > 2) write_out(2, mk2);
        if (cnt > 3) write_out(3, mk3);
        if (cnt > 4) write_out(4, mk4);
    }
}

// Wave 4g 4x4 Coalesced 320-Byte Burst Grouped MoE GEMV (M=2..5, 100% static CUDA Graph, 0 atomicAdd!):
//   - 4 warps (128 threads) per block handle 4 CONTIGUOUS N-tiles (4 * 80 B = 320 B coalesced burst!).
//   - Each outer step loads 4 K-tiles x 4 N-tiles (1,280 B) into s_tiles_u4[4][4*TILE_U4] (20 lanes/warp!),
//     then each warp owns 1 full N-tile across all K with ZERO cross-warp reduction & 4x fewer barriers!
template <int K_X2, int K_DIM, int N_DIM, bool IS_GATE_UP>
__global__ void __launch_bounds__(128, 4) moe_gemv_4x4_grouped_kernel(
    const half* __restrict__ xh,           // [2*mk, 2048] if IS_GATE_UP else [mk, 512]
    const int32_t* __restrict__ u_eids,    // [mk]
    const int32_t* __restrict__ u_cnt,     // [mk]
    const int32_t* __restrict__ u_mks,     // [mk * 5]
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh,                 // [2*mk, 512] if IS_GATE_UP else [mk, 2048]
    int mk
) {
    const int nt0 = blockIdx.x * 4;
    const int idx = blockIdx.y;
    const int kind = IS_GATE_UP ? ((idx >= mk) ? 1 : 0) : 2;
    const int u = IS_GATE_UP ? ((kind == 0) ? idx : (idx - mk)) : idx;
    const int eid = u_eids[u];
    if (eid < 0) return;

    const int cnt = u_cnt[u];
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ int s_mks[5];
    if (threadIdx.x < 5) s_mks[threadIdx.x] = (threadIdx.x < cnt) ? u_mks[u * 5 + threadIdx.x] : 0;

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis
                            : ((kind == 1) ? ent.up_trellis : ent.down_trellis);

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;  // 20 (K=2.5, 320 B) or 16 (K=2.0, 256 B)
    constexpr int K_TILES = K_DIM >> 4;
    constexpr int N_TILES = N_DIM >> 4;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    __syncthreads();

    const size_t row_base = IS_GATE_UP ? static_cast<size_t>(kind * mk) : 0ULL;
    const int mk0 = s_mks[0];
    float a0_0 = 0.f, a0_1 = 0.f, a0_2 = 0.f, a0_3 = 0.f, a0_4 = 0.f;
    float a1_0 = 0.f, a1_1 = 0.f, a1_2 = 0.f, a1_3 = 0.f, a1_4 = 0.f;

    if (cnt == 1) {
        const half* x0 = xh + (row_base + static_cast<size_t>(mk0)) * K_DIM;
        for (int kt0 = 0; kt0 < K_TILES; kt0 += 4) {
            const size_t t_base = static_cast<size_t>(kt0 + warp_id) * N_TILES + nt0;
            const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
            if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
            __syncthreads();

            #pragma unroll
            for (int dk = 0; dk < 4; ++dk) {
                uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
                half2 w[4];
                if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
                else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
                else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
                else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
                const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
                const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
                const int kb = (kt0 + dk) << 4;
                const float2 u01 = __half22float2(__ldg(reinterpret_cast<const half2*>(x0 + kb + r0)));
                const float2 u23 = __half22float2(__ldg(reinterpret_cast<const half2*>(x0 + kb + r0 + 8)));
                a0_0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, a0_0))));
                a1_0 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, a1_0))));
            }
            __syncthreads();
        }
    } else {
        for (int kt0 = 0; kt0 < K_TILES; kt0 += 4) {
            const size_t t_base = static_cast<size_t>(kt0 + warp_id) * N_TILES + nt0;
            const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
            if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
            __syncthreads();

            #pragma unroll
            for (int dk = 0; dk < 4; ++dk) {
                uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
                half2 w[4];
                if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
                else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
                else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
                else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
                const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
                const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
                const int kb = (kt0 + dk) << 4;
                auto acc_c = [&](int mk_i, float& ra0, float& ra1) {
                    const half* xp = xh + (row_base + static_cast<size_t>(mk_i)) * K_DIM + kb;
                    const float2 u01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + r0)));
                    const float2 u23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xp + r0 + 8)));
                    ra0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, ra0))));
                    ra1 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, ra1))));
                };
                acc_c(mk0, a0_0, a1_0);
                if (cnt > 1) acc_c(s_mks[1], a0_1, a1_1);
                if (cnt > 2) acc_c(s_mks[2], a0_2, a1_2);
                if (cnt > 3) acc_c(s_mks[3], a0_3, a1_3);
                if (cnt > 4) acc_c(s_mks[4], a0_4, a1_4);
            }
            __syncthreads();
        }
    }

    auto write_c = [&](int mk_i, float s0, float s1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3) == 0) {
            half* dst = yh + (row_base + static_cast<size_t>(mk_i)) * N_DIM + nt * 16;
            dst[c0]     = __float2half_rn(s0);
            dst[c0 + 8] = __float2half_rn(s1);
        }
    };
    write_c(mk0, a0_0, a1_0);
    if (cnt > 1) write_c(s_mks[1], a0_1, a1_1);
    if (cnt > 2) write_c(s_mks[2], a0_2, a1_2);
    if (cnt > 3) write_c(s_mks[3], a0_3, a1_3);
    if (cnt > 4) write_c(s_mks[4], a0_4, a1_4);
}

// Wave 4g 4x4 Coalesced 320-Byte Burst M=1 MoE GEMV (0 atomicAdd, 100% coalesced 320 B GDDR6 bursts!).
template <int K_X2, int K_DIM, int N_DIM, bool IS_GATE_UP>
__global__ void moe_gemv_4x4_m1_kernel(
    const half* __restrict__ xh,
    const int32_t* __restrict__ top8_ids,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh
) {
    const int nt0 = blockIdx.x * 4;
    const int idx = blockIdx.y;
    const int kind = IS_GATE_UP ? ((idx >= 8) ? 1 : 0) : 2;
    const int k_i = IS_GATE_UP ? ((kind == 0) ? idx : (idx - 8)) : idx;
    const int eid = top8_ids[k_i];

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis
                            : ((kind == 1) ? ent.up_trellis : ent.down_trellis);

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;
    constexpr int K_TILES = K_DIM >> 4;
    constexpr int N_TILES = N_DIM >> 4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    __shared__ half s_x[K_DIM];
    const float4* x4 = reinterpret_cast<const float4*>(xh + static_cast<size_t>(idx) * K_DIM);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    constexpr int N4 = K_DIM >> 3;
    for (int i = threadIdx.x; i < N4; i += 128) sx4[i] = x4[i];
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f;
    for (int kt0 = 0; kt0 < K_TILES; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * N_TILES + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            const float2 u01 = __half22float2(*reinterpret_cast<const half2*>(s_x + kb + r0));
            const float2 u23 = __half22float2(*reinterpret_cast<const half2*>(s_x + kb + r0 + 8));
            acc0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, acc0))));
            acc1 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, acc1))));
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if ((lane & 3) == 0) {
        half* dst = yh + static_cast<size_t>(idx) * N_DIM + nt * 16;
        dst[c0]     = __float2half_rn(acc0);
        dst[c0 + 8] = __float2half_rn(acc1);
    }
}

// --- Fused M=1..5 Shared Expert (K=6.0, reads 90.74 MiB weights ONCE for all M rows!) ---
__global__ void moe_shared_pre_and_gate_m_kernel(
    const half* __restrict__ x_in,           // [M, 2048]
    const half* __restrict__ gate_suh,
    const half* __restrict__ up_suh,
    const half* __restrict__ shared_gate_w,  // [2048]
    half* __restrict__ xh_gu_out,            // [2, M, 2048]
    half* __restrict__ gate_scalar_out,      // [M]
    int M
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const half* xm = x_in + static_cast<size_t>(m) * 2048;
    if (blockIdx.x == 4) {
        const int tid = threadIdx.x;
        float4 xv = reinterpret_cast<const float4*>(xm)[tid];
        float4 wv = __ldcs(reinterpret_cast<const float4*>(shared_gate_w) + tid);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __half22float2(xh[j]);
            float2 wf = __half22float2(wh[j]);
            acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
        __shared__ float smem[8];
        float ws = warp_sum(acc);
        if ((tid & 31) == 0) smem[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
            gate_scalar_out[m] = __float2half_rn(tot);
        }
        return;
    }
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  // 0..31
    const int kind = warp_global >> 4;  // 0 = gate, 1 = up
    const int b = warp_global & 15;     // 0..15
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const half* suh = (kind == 0) ? gate_suh : up_suh;
    const half2* s_h2 = reinterpret_cast<const half2*>(xm + col);
    const half2* u_h2 = reinterpret_cast<const half2*>(suh + col);
    float v0 = __half2float(__low2half(s_h2[0])) * __half2float(__low2half(u_h2[0]));
    float v1 = __half2float(__high2half(s_h2[0])) * __half2float(__high2half(u_h2[0]));
    float v2 = __half2float(__low2half(s_h2[1])) * __half2float(__low2half(u_h2[1]));
    float v3 = __half2float(__high2half(s_h2[1])) * __half2float(__high2half(u_h2[1]));
    wht128_warp_f4_ops(v0, v1, v2, v3);
    half2* dst = reinterpret_cast<half2*>(xh_gu_out + static_cast<size_t>(kind * M + m) * 2048 + col);
    dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

__global__ void moe_shared_gate_up_gemv_k6_m_kernel(
    const half* __restrict__ xh_gu,       // [2, M, 2048]
    const uint16_t* __restrict__ gate_tr,
    const uint16_t* __restrict__ up_tr,
    half* __restrict__ yh_gu,             // [2, M, 512]
    int M
) {
    const int nt = blockIdx.x;    // 0..31
    const int kind = blockIdx.y;  // 0 = gate, 1 = up
    const uint16_t* trellis = (kind == 0) ? gate_tr : up_tr;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][12];
    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xh_kind = xh_gu + static_cast<size_t>(kind * M) * 2048;
    for (int kt = warp_id; kt < 128; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * 32 + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * 96);
        if (lane < 12) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();
        half2 w[4];
        exl3::dq8_int_mul1<6>(my_tile, lane, w);
        const float w00 = __half2float(__low2half(w[0])), w01 = __half2float(__high2half(w[0]));
        const float w02 = __half2float(__low2half(w[1])), w03 = __half2float(__high2half(w[1]));
        const float w10 = __half2float(__low2half(w[2])), w11 = __half2float(__high2half(w[2]));
        const float w12 = __half2float(__low2half(w[3])), w13 = __half2float(__high2half(w[3]));
        const int kb = kt << 4;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                const half* xm = xh_kind + static_cast<size_t>(m) * 2048 + kb;
                const half2 x01 = __ldg(reinterpret_cast<const half2*>(xm + r0));
                const half2 x23 = __ldg(reinterpret_cast<const half2*>(xm + r0 + 8));
                const float x0 = __half2float(__low2half(x01)), x1 = __half2float(__high2half(x01));
                const float x2 = __half2float(__low2half(x23)), x3 = __half2float(__high2half(x23));
                acc0[m] = fmaf(x0, w00, fmaf(x1, w01, fmaf(x2, w02, fmaf(x3, w03, acc0[m]))));
                acc1[m] = fmaf(x0, w10, fmaf(x1, w11, fmaf(x2, w12, fmaf(x3, w13, acc1[m]))));
            }
        }
    }
    __shared__ float smem[4][5][16];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) { smem[warp_id][m][c0] = s0; smem[warp_id][m][c0 + 8] = s1; }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < 16) {
        for (int m = 0; m < M; ++m) {
            yh_gu[static_cast<size_t>(kind * M + m) * 512 + nt * 16 + lane] =
                __float2half_rn(smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane]);
        }
    }
}

__global__ void moe_shared_mid_silu_pre_down_m_kernel(
    const half* __restrict__ yh_gu,   // [2, M, 512]
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ xh_down_out,   // [M, 512]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int b = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);

    const half2* yg = reinterpret_cast<const half2*>(yh_gu + static_cast<size_t>(m) * 512 + col);
    float g0 = __half2float(__low2half(yg[0])), g1 = __half2float(__high2half(yg[0]));
    float g2 = __half2float(__low2half(yg[1])), g3 = __half2float(__high2half(yg[1]));
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(gate_svh + col);
    g0 *= __half2float(__low2half(sg[0])); g1 *= __half2float(__high2half(sg[0]));
    g2 *= __half2float(__low2half(sg[1])); g3 *= __half2float(__high2half(sg[1]));

    const half2* yu = reinterpret_cast<const half2*>(yh_gu + static_cast<size_t>(M + m) * 512 + col);
    float u0 = __half2float(__low2half(yu[0])), u1 = __half2float(__high2half(yu[0]));
    float u2 = __half2float(__low2half(yu[1])), u3 = __half2float(__high2half(yu[1]));
    wht128_warp_f4_ops(u0, u1, u2, u3);
    const half2* su = reinterpret_cast<const half2*>(up_svh + col);
    u0 *= __half2float(__low2half(su[0])); u1 *= __half2float(__high2half(su[0]));
    u2 *= __half2float(__low2half(su[1])); u3 *= __half2float(__high2half(su[1]));

    const half2* ds = reinterpret_cast<const half2*>(down_suh + col);
    float m0 = silu_f32(g0) * u0 * __half2float(__low2half(ds[0]));
    float m1 = silu_f32(g1) * u1 * __half2float(__high2half(ds[0]));
    float m2 = silu_f32(g2) * u2 * __half2float(__low2half(ds[1]));
    float m3 = silu_f32(g3) * u3 * __half2float(__high2half(ds[1]));
    wht128_warp_f4_ops(m0, m1, m2, m3);

    half2* dst = reinterpret_cast<half2*>(xh_down_out + static_cast<size_t>(m) * 512 + col);
    dst[0] = __halves2half2(__float2half_rn(m0), __float2half_rn(m1));
    dst[1] = __halves2half2(__float2half_rn(m2), __float2half_rn(m3));
}

__global__ void moe_shared_down_gemv_k6_m_kernel(
    const half* __restrict__ xh_down,     // [M, 512]
    const uint16_t* __restrict__ down_tr,
    half* __restrict__ yh_down,           // [M, 2048]
    int M
) {
    const int nt = blockIdx.x;  // 0..127 (N=2048)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][12];
    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kt = warp_id; kt < 32; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * 128 + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(down_tr + tile_idx * 96);
        if (lane < 12) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();
        half2 w[4];
        exl3::dq8_int_mul1<6>(my_tile, lane, w);
        const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
        const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
        const int kb = kt << 4;
        #pragma unroll
        for (int m = 0; m < 5; ++m) {
            if (m < M) {
                const half* xm = xh_down + static_cast<size_t>(m) * 512 + kb;
                const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0)));
                const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0 + 8)));
                acc0[m] = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0[m]))));
                acc1[m] = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1[m]))));
            }
        }
    }
    __shared__ float smem[4][5][16];
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) { smem[warp_id][m][c0] = s0; smem[warp_id][m][c0 + 8] = s1; }
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane < 16) {
        for (int m = 0; m < M; ++m) {
            yh_down[static_cast<size_t>(m) * 2048 + nt * 16 + lane] =
                __float2half_rn(smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane]);
        }
    }
}

__global__ void moe_shared_post_add_m_kernel(
    const half* __restrict__ yh_down,    // [M, 2048]
    const half* __restrict__ down_svh,
    const half* __restrict__ gate_scalar,// [M]
    half* __restrict__ moe_out_io,       // [M, 2048]
    int M
) {
    const int m = blockIdx.y;
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (m >= M || b >= 16) return;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const half2* yd = reinterpret_cast<const half2*>(yh_down + static_cast<size_t>(m) * 2048 + col);
    float v0 = __half2float(__low2half(yd[0])), v1 = __half2float(__high2half(yd[0]));
    float v2 = __half2float(__low2half(yd[1])), v3 = __half2float(__high2half(yd[1]));
    wht128_warp_f4_ops(v0, v1, v2, v3);
    const half2* sv = reinterpret_cast<const half2*>(down_svh + col);
    const float sg = sigmoid_f32(__half2float(gate_scalar[m]));
    half2* dst = reinterpret_cast<half2*>(moe_out_io + static_cast<size_t>(m) * 2048 + col);
    half2 cur0 = dst[0], cur1 = dst[1];
    float o0 = __half2float(__low2half(cur0)) + sg * v0 * __half2float(__low2half(sv[0]));
    float o1 = __half2float(__high2half(cur0)) + sg * v1 * __half2float(__high2half(sv[0]));
    float o2 = __half2float(__low2half(cur1)) + sg * v2 * __half2float(__low2half(sv[1]));
    float o3 = __half2float(__high2half(cur1)) + sg * v3 * __half2float(__high2half(sv[1]));
    dst[0] = __halves2half2(__float2half_rn(o0), __float2half_rn(o1));
    dst[1] = __halves2half2(__float2half_rn(o2), __float2half_rn(o3));
}

// Wave 4i 4x4 Coalesced 768-Byte Burst Shared Expert Gate+Up (K=6.0, split-K=4 -> 64 blocks across 34 SMs!):
__global__ void moe_shared_gate_up_4x4_k6_m_kernel(
    const half* __restrict__ xh_gu,       // [2, M, 2048]
    const uint16_t* __restrict__ gate_tr,
    const uint16_t* __restrict__ up_tr,
    float* __restrict__ yh_gu_f32,        // [2, M, 512] FP32
    int M
) {
    const int nt0 = blockIdx.x * 4;       // 0..28 (8 groups -> N=512)
    const int kind = blockIdx.y;          // 0 = gate, 1 = up
    const int split_id = blockIdx.z;      // 0..3 (32 K-tiles/split)
    const uint16_t* trellis = (kind == 0) ? gate_tr : up_tr;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][48];   // 4 K-tiles x 4 N-tiles x 12 uint4s = 3 KiB
    float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    const half* xh_kind = xh_gu + static_cast<size_t>(kind * M) * 2048;
    const int kt_start = split_id * 32;
    const int kt_end = kt_start + 32;

    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * 32 + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * 96);
        s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        if (lane < 16) s_tiles_u4[warp_id][lane + 32] = __ldcs(g_u4 + lane + 32);
        __syncthreads();

        #pragma unroll 1
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * 12]);
            half2 w[4];
            exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                if (m < M) {
                    const half* xm = xh_kind + static_cast<size_t>(m) * 2048 + kb;
                    const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0)));
                    const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0 + 8)));
                    acc0[m] = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0[m]))));
                    acc1[m] = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1[m]))));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                const size_t col0 = static_cast<size_t>(kind * M + m) * 512 + nt * 16 + c0;
                atomicAdd(yh_gu_f32 + col0, s0);
                atomicAdd(yh_gu_f32 + col0 + 8, s1);
            }
        }
    }
}

__global__ void moe_shared_mid_silu_pre_down_f32_m_kernel(
    const float* __restrict__ yh_gu_f32,  // [2, M, 512] FP32
    const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh,
    const half* __restrict__ down_suh,
    half* __restrict__ xh_down_out,       // [M, 512]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int b = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);

    float4 gf = reinterpret_cast<const float4*>(yh_gu_f32 + static_cast<size_t>(m) * 512 + col)[0];
    float g0 = gf.x, g1 = gf.y, g2 = gf.z, g3 = gf.w;
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(gate_svh + col);
    float2 sg01 = __half22float2(sg[0]), sg23 = __half22float2(sg[1]);
    g0 *= sg01.x; g1 *= sg01.y; g2 *= sg23.x; g3 *= sg23.y;

    float4 uf = reinterpret_cast<const float4*>(yh_gu_f32 + static_cast<size_t>(M + m) * 512 + col)[0];
    float u0 = uf.x, u1 = uf.y, u2 = uf.z, u3 = uf.w;
    wht128_warp_f4_ops(u0, u1, u2, u3);
    const half2* su = reinterpret_cast<const half2*>(up_svh + col);
    float2 su01 = __half22float2(su[0]), su23 = __half22float2(su[1]);
    u0 *= su01.x; u1 *= su01.y; u2 *= su23.x; u3 *= su23.y;

    const half2* ds = reinterpret_cast<const half2*>(down_suh + col);
    float2 ds01 = __half22float2(ds[0]), ds23 = __half22float2(ds[1]);
    float m0 = silu_f32(g0) * u0 * ds01.x;
    float m1 = silu_f32(g1) * u1 * ds01.y;
    float m2 = silu_f32(g2) * u2 * ds23.x;
    float m3 = silu_f32(g3) * u3 * ds23.y;
    wht128_warp_f4_ops(m0, m1, m2, m3);

    half2* dst = reinterpret_cast<half2*>(xh_down_out + static_cast<size_t>(m) * 512 + col);
    dst[0] = __halves2half2(__float2half_rn(m0), __float2half_rn(m1));
    dst[1] = __halves2half2(__float2half_rn(m2), __float2half_rn(m3));
}

// Wave 4i 4x4 Coalesced 768-Byte Burst Shared Expert Down (K=6.0, split-K=2 -> 64 blocks across 34 SMs!):
__global__ void moe_shared_down_4x4_k6_m_kernel(
    const half* __restrict__ xh_down,     // [M, 512]
    const uint16_t* __restrict__ down_tr,
    float* __restrict__ yh_down_f32,      // [M, 2048] FP32
    int M
) {
    const int nt0 = blockIdx.x * 4;       // 0..124 (32 groups -> N=2048)
    const int split_id = blockIdx.y;      // 0..1 (16 K-tiles/split)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][48];
    float acc0[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    float acc1[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    const int kt_start = split_id * 16;
    const int kt_end = kt_start + 16;

    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * 128 + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(down_tr + t_base * 96);
        s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        if (lane < 16) s_tiles_u4[warp_id][lane + 32] = __ldcs(g_u4 + lane + 32);
        __syncthreads();

        #pragma unroll 1
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * 12]);
            half2 w[4];
            exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            #pragma unroll
            for (int m = 0; m < 5; ++m) {
                if (m < M) {
                    const half* xm = xh_down + static_cast<size_t>(m) * 512 + kb;
                    const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0)));
                    const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0 + 8)));
                    acc0[m] = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0[m]))));
                    acc1[m] = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1[m]))));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                const size_t col0 = static_cast<size_t>(m) * 2048 + nt * 16 + c0;
                atomicAdd(yh_down_f32 + col0, s0);
                atomicAdd(yh_down_f32 + col0 + 8, s1);
            }
        }
    }
}

__global__ void moe_shared_post_add_f32_m_kernel(
    const float* __restrict__ yh_down_f32,
    const half* __restrict__ down_svh,
    const half* __restrict__ gate_scalar,
    half* __restrict__ moe_out_io,
    int M
) {
    const int m = blockIdx.y;
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (m >= M || b >= 16) return;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    float4 df = reinterpret_cast<const float4*>(yh_down_f32 + static_cast<size_t>(m) * 2048 + col)[0];
    float v0 = df.x, v1 = df.y, v2 = df.z, v3 = df.w;
    wht128_warp_f4_ops(v0, v1, v2, v3);
    const half2* sv = reinterpret_cast<const half2*>(down_svh + col);
    float2 sv01 = __half22float2(sv[0]), sv23 = __half22float2(sv[1]);
    const float sg = sigmoid_f32(__half2float(gate_scalar[m]));
    half2* dst = reinterpret_cast<half2*>(moe_out_io + static_cast<size_t>(m) * 2048 + col);
    float2 c01 = __half22float2(dst[0]), c23 = __half22float2(dst[1]);
    dst[0] = __halves2half2(__float2half_rn(c01.x + sg * v0 * sv01.x), __float2half_rn(c01.y + sg * v1 * sv01.y));
    dst[1] = __halves2half2(__float2half_rn(c23.x + sg * v2 * sv23.x), __float2half_rn(c23.y + sg * v3 * sv23.y));
}

void launch_moe_shared_m_fast(
    const MoeWeights& moe,
    const half* x_in,
    half* moe_out_io,
    half* scratch_xh,
    half* scratch_yh,
    half* scratch_gate_scalar,
    int M,
    cudaStream_t stream
) {
    moe_shared_pre_and_gate_m_kernel<<<dim3(5, M), 256, 0, stream>>>(
        x_in,
        reinterpret_cast<const half*>(moe.shared_gate.suh),
        reinterpret_cast<const half*>(moe.shared_up.suh),
        reinterpret_cast<const half*>(moe.shared_expert_gate.ptr),
        scratch_xh,
        scratch_gate_scalar,
        M
    );
    float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
    cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(2 * M) * 512ULL * sizeof(float), stream);
    moe_shared_gate_up_4x4_k6_m_kernel<<<dim3(8, 2, 4), 128, 0, stream>>>(
        scratch_xh, moe.shared_gate.trellis, moe.shared_up.trellis, yh_f32, M
    );
    moe_shared_mid_silu_pre_down_f32_m_kernel<<<M, 128, 0, stream>>>(
        yh_f32,
        reinterpret_cast<const half*>(moe.shared_gate.svh),
        reinterpret_cast<const half*>(moe.shared_up.svh),
        reinterpret_cast<const half*>(moe.shared_down.suh),
        scratch_xh,
        M
    );
    cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(M) * 2048ULL * sizeof(float), stream);
    moe_shared_down_4x4_k6_m_kernel<<<dim3(32, 2), 128, 0, stream>>>(
        scratch_xh, moe.shared_down.trellis, yh_f32, M
    );
    moe_shared_post_add_f32_m_kernel<<<dim3(2, M), 256, 0, stream>>>(
        yh_f32,
        reinterpret_cast<const half*>(moe.shared_down.svh),
        scratch_gate_scalar,
        moe_out_io,
        M
    );
}

void launch_moe_top8_exl3_gemv(
    const MoeWeights& moe,
    const half* x_in,
    const int32_t* top8_ids,
    const float* top8_weights,
    half* out_f16,
    half* scratch_mid,
    half* scratch_xh,
    half* scratch_yh,
    int M,
    cudaStream_t stream,
    int32_t* scratch_u_buf
) {
    if (M >= 2 && M <= 5 && scratch_u_buf != nullptr && !exl3_force_reference() && (moe.expert_k_x2 == 5 || moe.expert_k_x2 == 4)) {
        // Wave 4g 4x4 Coalesced 320-Byte Burst Deduplicated M=2..5 Top-8 MoE (100% static CUDA Graph, 0 atomicAdd!)
        const int mk = M * 8;
        int32_t* u_eids = scratch_u_buf;
        int32_t* u_cnt = scratch_u_buf + 40;
        int32_t* u_mks = scratch_u_buf + 80;
        const int pre_grid = (2 * mk * 16 + 7) / 8;
        const int mid_grid = (mk * 4 + 7) / 8;
        moe_build_unique_experts_kernel<<<1, 32, 0, stream>>>(top8_ids, u_eids, u_cnt, u_mks, mk);
        moe_pre_wht128_gate_up_m_kernel<<<pre_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, M);
        if (moe.expert_k_x2 == 5) {
            moe_gemv_4x4_grouped_kernel<5, 2048, 512, true><<<dim3(8, 2 * mk), 128, 0, stream>>>(
                scratch_xh, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk);
        } else {
            moe_gemv_4x4_grouped_kernel<4, 2048, 512, true><<<dim3(8, 2 * mk), 128, 0, stream>>>(
                scratch_xh, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk);
        }
        moe_post_silu_pre_down_m_kernel<<<mid_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, scratch_mid, mk);
        if (moe.expert_k_x2 == 5) {
            moe_gemv_4x4_grouped_kernel<5, 512, 2048, false><<<dim3(32, mk), 128, 0, stream>>>(
                scratch_mid, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk);
        } else {
            moe_gemv_4x4_grouped_kernel<4, 512, 2048, false><<<dim3(32, mk), 128, 0, stream>>>(
                scratch_mid, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk);
        }
        moe_post_wht128_weighted_sum8_m_kernel<<<dim3(16, M), 256, 0, stream>>>(scratch_yh, top8_ids, top8_weights, moe.experts_dev, out_f16);
        exl3_counters().moe_fused += 1;
        return;
    }
    if (M == 1 && !exl3_force_reference() && (moe.expert_k_x2 == 5 || moe.expert_k_x2 == 4)) {
        // Wave 4g 4x4 Coalesced 320-Byte Burst M=1 Top-8 MoE (100% coalesced GDDR6 bursts, 0 atomicAdd!)
        const int mk = 8;
        const int pre_grid = (2 * mk * 16 + 7) / 8;
        const int mid_grid = (mk * 4 + 7) / 8;
        moe_pre_wht128_gate_up_m_kernel<<<pre_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, 1);
        if (moe.expert_k_x2 == 5) {
            moe_gemv_4x4_m1_kernel<5, 2048, 512, true><<<dim3(8, 16), 128, 0, stream>>>(scratch_xh, top8_ids, moe.experts_dev, scratch_yh);
        } else {
            moe_gemv_4x4_m1_kernel<4, 2048, 512, true><<<dim3(8, 16), 128, 0, stream>>>(scratch_xh, top8_ids, moe.experts_dev, scratch_yh);
        }
        moe_post_silu_pre_down_m_kernel<<<mid_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, scratch_mid, mk);
        if (moe.expert_k_x2 == 5) {
            moe_gemv_4x4_m1_kernel<5, 512, 2048, false><<<dim3(32, 8), 128, 0, stream>>>(scratch_mid, top8_ids, moe.experts_dev, scratch_yh);
        } else {
            moe_gemv_4x4_m1_kernel<4, 512, 2048, false><<<dim3(32, 8), 128, 0, stream>>>(scratch_mid, top8_ids, moe.experts_dev, scratch_yh);
        }
        moe_post_wht128_weighted_sum8_m_kernel<<<dim3(16, 1), 256, 0, stream>>>(scratch_yh, top8_ids, top8_weights, moe.experts_dev, out_f16);
        exl3_counters().moe_fused += 1;
        return;
    }
    if (M <= 5 && !exl3_force_reference() && (moe.expert_k_x2 == 5 || moe.expert_k_x2 == 4)) {
        // 5-launch fused M=1..5 Top-8 MoE (replaces 11 launches & ensures 100% identical FP32 sum between M=1 and MTP verify!)
        const int mk = M * 8;
        const int pre_grid = (2 * mk * 16 + 7) / 8;
        const int mid_grid = (mk * 4 + 7) / 8;
        moe_pre_wht128_gate_up_m_kernel<<<pre_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, M);
        if (moe.expert_k_x2 == 5) {
            moe_gemv_gate_up_fused_m_kernel<5><<<dim3(32, 2 * mk), 128, 0, stream>>>(scratch_xh, top8_ids, moe.experts_dev, scratch_yh, mk);
        } else {
            moe_gemv_gate_up_fused_m_kernel<4><<<dim3(32, 2 * mk), 128, 0, stream>>>(scratch_xh, top8_ids, moe.experts_dev, scratch_yh, mk);
        }
        moe_post_silu_pre_down_m_kernel<<<mid_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, scratch_mid, mk);
        if (moe.expert_k_x2 == 5) {
            moe_exl3_gemv_proj_fast_kernel<5><<<dim3(128, mk), 128, 0, stream>>>(scratch_mid, top8_ids, moe.experts_dev, scratch_yh, M, 512, 2048, 2);
        } else {
            moe_exl3_gemv_proj_fast_kernel<4><<<dim3(128, mk), 128, 0, stream>>>(scratch_mid, top8_ids, moe.experts_dev, scratch_yh, M, 512, 2048, 2);
        }
        moe_post_wht128_weighted_sum8_m_kernel<<<dim3(16, M), 256, 0, stream>>>(scratch_yh, top8_ids, top8_weights, moe.experts_dev, out_f16);
        exl3_counters().moe_fused += 1;
        return;
    }

    // scratch_mid layout: [M*8, 512] gate_out, followed by [M*8, 512] up_out if needed.
    // To keep scratch compact, reuse scratch_yh for gate_yh/up_yh (max 2048 wide) and scratch_mid for gate_out.
    const int mk = M * 8;
    const int w2048_grid = (mk * 16 + 7) / 8;
    const int w512_grid = (mk * 4 + 7) / 8;
    half* gate_out = scratch_mid;
    half* up_out = scratch_xh + static_cast<size_t>(mk) * 1024;  // safe non-overlapping half when dim=512

    auto launch_moe_proj = [&](dim3 grid, int K, int N, int kind) {
        if (moe.expert_k_x2 == 5) {
            moe_exl3_gemv_proj_fast_kernel<5><<<grid, 128, 0, stream>>>(
                scratch_xh, top8_ids, moe.experts_dev, scratch_yh, M, K, N, kind);
        } else if (moe.expert_k_x2 == 4) {
            moe_exl3_gemv_proj_fast_kernel<4><<<grid, 128, 0, stream>>>(
                scratch_xh, top8_ids, moe.experts_dev, scratch_yh, M, K, N, kind);
        } else {
            moe_exl3_gemv_proj_kernel<<<grid, 256, 0, stream>>>(
                scratch_xh, top8_ids, moe.experts_dev, scratch_yh, M, K, N, moe.expert_k_x2, kind);
        }
    };

    // 1. Gate projection: [M*8, 2048] -> [M*8, 512]
    moe_pre_wht128_kernel<<<w2048_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, M, 2048, 0);
    launch_moe_proj(dim3(32, mk), 2048, 512, 0);
    moe_post_wht128_kernel<<<w512_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, gate_out, M, 512, 0);

    // 2. Up projection: [M*8, 2048] -> [M*8, 512]
    moe_pre_wht128_kernel<<<w2048_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, M, 2048, 1);
    launch_moe_proj(dim3(32, mk), 2048, 512, 1);
    moe_post_wht128_kernel<<<w512_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, up_out, M, 512, 1);

    // 3. SiLU(gate) * up -> in-place into gate_out [M*8, 512]
    const int n_mid = mk * 512;
    silu_mul_f16_kernel<<<(n_mid + 255) / 256, 256, 0, stream>>>(gate_out, up_out, gate_out, n_mid);

    // 4. Down projection: [M*8, 512] -> [M*8, 2048] -> weighted sum into out_f16 [M, 2048]
    moe_pre_wht128_kernel<<<w512_grid, 256, 0, stream>>>(gate_out, top8_ids, moe.experts_dev, scratch_xh, M, 512, 2);
    launch_moe_proj(dim3(128, mk), 512, 2048, 2);
    moe_post_wht128_kernel<<<w2048_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, scratch_xh, M, 2048, 2);

    const int n_out = M * 2048;
    moe_weighted_sum8_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(scratch_xh, top8_weights, out_f16, M);
    exl3_counters().moe_fused += 1;
}

void launch_ple_scatter_f16(
    const half* unique_rows,
    const int32_t* inverse,
    half* ple_emb_out,
    int T,
    cudaStream_t stream
) {
    ple_scatter_f16_kernel<<<T * 16, 128, 0, stream>>>(unique_rows, inverse, ple_emb_out, T);
}

void launch_ple_gate_norm_f16(
    const half* raw_keys,
    const half* values,
    const float* streams_f32,
    const uint16_t* norm_key_bf16,
    const uint16_t* norm_query_bf16,
    const uint16_t* norm_conv_bf16,
    half* gated_val_out,
    half* normed_conv_out,
    int M,
    float eps,
    cudaStream_t stream
) {
    ple_gate_norm_f16_kernel<<<M * 4, 256, 0, stream>>>(
        raw_keys, values, streams_f32, norm_key_bf16, norm_query_bf16, norm_conv_bf16,
        gated_val_out, normed_conv_out, M, eps
    );
}

void launch_ple_dilated_conv_add_f32(
    float* streams_f32_io,
    half* conv_state_io,
    const half* gated_val,
    const half* normed_conv,
    const uint16_t* conv_w_f16,
    int T,
    cudaStream_t stream
) {
    ple_dilated_conv_add_f32_kernel<<<8192 / 256, 256, 0, stream>>>(
        streams_f32_io, conv_state_io, gated_val, normed_conv, conv_w_f16, T
    );
}

// Zero-backup Verify-K GDN Conv1D + SiLU: updates conv_state_io in-place ONLY for row t=0!
__global__ void gdn_conv1d_silu_verify_k_kernel(
    const half* __restrict__ in_qkv,
    const uint16_t* __restrict__ conv_w_bf16,
    half* __restrict__ state_io,
    half* __restrict__ out_qkv,
    int T,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 0]);
    const float w1 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 1]);
    const float w2 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 2]);
    const float w3 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 3]);
    float s0 = __half2float(state_io[c * 3 + 0]);
    float s1 = __half2float(state_io[c * 3 + 1]);
    float s2 = __half2float(state_io[c * 3 + 2]);
    for (int t = 0; t < T; ++t) {
        float x = __half2float(in_qkv[static_cast<size_t>(t) * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out_qkv[static_cast<size_t>(t) * C + c] = __float2half_rn(silu_f32(y));
        s0 = s1; s1 = s2; s2 = x;
        if (t == 0) {
            state_io[c * 3 + 0] = __float2half_rn(s0);
            state_io[c * 3 + 1] = __float2half_rn(s1);
            state_io[c * 3 + 2] = __float2half_rn(s2);
        }
    }
}

// Zero-backup Verify-K GDN Recurrence: 1 block (1024 threads = 8 lanes per dv, 16 dk/thread = 4x float4!).
// ZERO register spill, 100% coalesced 128-bit float4 loads/stores!
// Commits row t=0 into ssm_state_io in-place; rows 1..T-1 execute purely in registers with ZERO state mutation!
template <bool COMMIT_ALL>
__global__ void gdn_recurrence_verify_k_f32_kernel(
    const half* __restrict__ conv_qkv,
    const half* __restrict__ in_a,
    const half* __restrict__ in_b,
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ ssm_state,
    half* __restrict__ y_out,
    int T
) {
    const int hv = blockIdx.x;       // 0..31
    const int tid = threadIdx.x;     // 0..1023
    const int dv = tid >> 3;         // 0..127
    const int sub = tid & 7;         // 0..7 -> owns dk in [sub*16 .. sub*16+15]
    const int hk = hv >> 1;

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    float* S = ssm_state + static_cast<size_t>(hv) * (128 * 128);
    float* S_row = S + dv * 128 + sub * 16;  // 16 contiguous floats = 4 x float4!
    float st[16];
    const int dk_base = sub * 16;
    {
        const float4* s4 = reinterpret_cast<const float4*>(S_row);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float4 v4 = s4[g];
            st[g * 4 + 0] = v4.x;
            st[g * 4 + 1] = v4.y;
            st[g * 4 + 2] = v4.z;
            st[g * 4 + 3] = v4.w;
        }
    }

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    for (int t = 0; t < T; ++t) {
        const half* row = conv_qkv + static_cast<size_t>(t) * 8192;
        float qv_t = 0.0f, kv_t = 0.0f;
        if (tid < 128) {
            qv_t = __half2float(row[hk * 128 + tid]);
            kv_t = __half2float(row[2048 + hk * 128 + tid]);
            float q_sq = warp_sum(qv_t * qv_t);
            float k_sq = warp_sum(kv_t * kv_t);
            if ((tid & 31) == 0) {
                s_red_q[tid >> 5] = q_sq;
                s_red_k[tid >> 5] = k_sq;
            }
        }
        __syncthreads();
        if (tid < 128) {
            float q_inv = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f);
            float k_inv = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);
            sq[tid] = qv_t * q_inv * q_scale;
            sk[tid] = kv_t * k_inv;
        }
        __syncthreads();

        const float a_val = __half2float(in_a[t * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(in_b[t * 32 + hv]));
        const float vv = __half2float(row[4096 + hv * 128 + dv]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            st[i] *= decay;
            kv_part = fmaf(st[i], sk[dk_base + i], kv_part);
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            st[i] = fmaf(sk[dk_base + i], delta, st[i]);
            out_part = fmaf(st[i], sq[dk_base + i], out_part);
        }
        if ((!COMMIT_ALL && t == 0) || (COMMIT_ALL && t == T - 1)) {
            float4* s4 = reinterpret_cast<float4*>(S_row);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s4[g] = make_float4(st[g * 4 + 0], st[g * 4 + 1], st[g * 4 + 2], st[g * 4 + 3]);
            }
        }
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 2);
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 4);
        if (sub == 0) {
            y_out[static_cast<size_t>(t) * 4096 + hv * 128 + dv] = __float2half_rn(out_part);
        }
        __syncthreads();
    }
}

__global__ void ple_dilated_conv_verify_k_f32_kernel(
    float* __restrict__ streams_io,
    half* __restrict__ conv_state_io,
    const half* __restrict__ gated_val,
    const half* __restrict__ normed_conv,
    const uint16_t* __restrict__ conv_w_f16,
    int T
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    const half* cw = reinterpret_cast<const half*>(conv_w_f16) + c * 4;
    const float w0 = __half2float(cw[0]), w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]), w3 = __half2float(cw[3]);
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __half2float(conv_state_io[i * 8192 + c]);
    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * 8192 + c;
        const float cur = __half2float(normed_conv[idx]);
        const float acc = ring[0] * w0 + ring[3] * w1 + ring[6] * w2 + cur * w3;
        streams_io[idx] += __half2float(gated_val[idx]) + silu_f32(acc);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = cur;
        if (t == 0) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) conv_state_io[i * 8192 + c] = __float2half_rn(ring[i]);
        }
    }
}

__global__ void rmsnorm_gemma_f32_to_f16_kernel(
    const float* __restrict__ in_f32,
    const uint16_t* __restrict__ norm_w_f16,
    half* __restrict__ out_f16,
    int M,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    const float* x = in_f32 + static_cast<size_t>(m) * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sq += x[d] * x[d];
    __shared__ float smem[8];
    float ws = warp_sum(sq);
    if ((tid & 31) == 0) smem[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    const half* nw = reinterpret_cast<const half*>(norm_w_f16);
    half* out = out_f16 + static_cast<size_t>(m) * D;
    for (int d = tid; d < D; d += blockDim.x) {
        out[d] = __float2half_rn(x[d] * inv * (1.0f + __half2float(nw[d])));
    }
}

void launch_gdn_conv1d_silu_verify_k_f16(
    const half* in_qkv,
    const uint16_t* conv_w_bf16,
    half* conv_state_io,
    half* out_qkv,
    int T,
    int channels,
    cudaStream_t stream
) {
    gdn_conv1d_silu_verify_k_kernel<<<(channels + 255) / 256, 256, 0, stream>>>(
        in_qkv, conv_w_bf16, conv_state_io, out_qkv, T, channels
    );
}

void launch_gdn_recurrence_verify_k_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    int T,
    cudaStream_t stream
) {
    gdn_recurrence_verify_k_f32_kernel<false><<<32, 1024, 0, stream>>>(
        conv_qkv, in_a, in_b, A_log_bf16, dt_bias_bf16, ssm_state_io, y_out, T
    );
}

// Single-launch multi-layer GDN commit kernels (commits ALL 30 GDN layers in 2 launches instead of 60!).
__global__ void gdn_conv_commit_all30_kernel(
    const GdnCommitLayerEntry* __restrict__ entries,
    int n_acc
) {
    const int g = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    const GdnCommitLayerEntry& e = entries[g];
    half* state_io = e.conv_state_io;
    const half* in_qkv = e.spec_qkv_row1;
    half s0 = state_io[c * 3 + 0];
    half s1 = state_io[c * 3 + 1];
    half s2 = state_io[c * 3 + 2];
    for (int t = 0; t < n_acc; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = in_qkv[static_cast<size_t>(t) * 8192 + c];
    }
    state_io[c * 3 + 0] = s0;
    state_io[c * 3 + 1] = s1;
    state_io[c * 3 + 2] = s2;
}

__global__ void gdn_ssm_commit_all30_kernel(
    const GdnCommitLayerEntry* __restrict__ entries,
    int n_acc
) {
    const int hv = blockIdx.x;       // 0..31
    const int g = blockIdx.y;        // 0..29
    const int tid = threadIdx.x;     // 0..1023
    const int dv = tid >> 3;         // 0..127
    const int sub = tid & 7;         // 0..7
    const int hk = hv >> 1;

    const GdnCommitLayerEntry& e = entries[g];
    const float a_exp = expf(bf16_bits_to_f32(e.A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(e.dt_bias_bf16[hv]);

    float* S_row = e.ssm_state_io + static_cast<size_t>(hv) * (128 * 128) + dv * 128 + sub * 16;
    float st[16];
    const int dk_base = sub * 16;
    {
        const float4* s4 = reinterpret_cast<const float4*>(S_row);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v4 = s4[i];
            st[i * 4 + 0] = v4.x; st[i * 4 + 1] = v4.y;
            st[i * 4 + 2] = v4.z; st[i * 4 + 3] = v4.w;
        }
    }

    __shared__ float sk[128];
    __shared__ float s_red_k[4];
    for (int t = 0; t < n_acc; ++t) {
        const half* row = e.spec_conv_row1 + static_cast<size_t>(t) * 8192;
        float kv_t = 0.0f;
        if (tid < 128) {
            kv_t = __half2float(row[2048 + hk * 128 + tid]);
            float k_sq = warp_sum(kv_t * kv_t);
            if ((tid & 31) == 0) s_red_k[tid >> 5] = k_sq;
        }
        __syncthreads();
        if (tid < 128) {
            float k_inv = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);
            sk[tid] = kv_t * k_inv;
        }
        __syncthreads();

        const float a_val = __half2float(e.spec_a_row1[t * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(e.spec_b_row1[t * 32 + hv]));
        const float vv = __half2float(row[4096 + hv * 128 + dv]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            st[i] *= decay;
            kv_part = fmaf(st[i], sk[dk_base + i], kv_part);
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            st[i] = fmaf(sk[dk_base + i], delta, st[i]);
        }
        __syncthreads();
    }

    float4* s4 = reinterpret_cast<float4*>(S_row);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s4[i] = make_float4(st[i * 4 + 0], st[i * 4 + 1], st[i * 4 + 2], st[i * 4 + 3]);
    }
}

void launch_gdn_commit_all30_f32(
    const GdnCommitLayerEntry* entries_dev,
    int num_gdn_layers,
    int n_acc,
    cudaStream_t stream
) {
    if (n_acc <= 0 || num_gdn_layers <= 0) return;
    gdn_conv_commit_all30_kernel<<<dim3(32, num_gdn_layers), 256, 0, stream>>>(entries_dev, n_acc);
    gdn_ssm_commit_all30_kernel<<<dim3(32, num_gdn_layers), 1024, 0, stream>>>(entries_dev, n_acc);
}

void launch_gdn_recurrence_commit_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return;
    gdn_recurrence_verify_k_f32_kernel<true><<<32, 1024, 0, stream>>>(
        conv_qkv, in_a, in_b, A_log_bf16, dt_bias_bf16, ssm_state_io, y_out, T
    );
}

void launch_ple_dilated_conv_verify_k_f32(
    float* streams_f32_io,
    half* conv_state_io,
    const half* gated_val,
    const half* normed_conv,
    const uint16_t* conv_w_f16,
    int T,
    cudaStream_t stream
) {
    ple_dilated_conv_verify_k_f32_kernel<<<8192 / 256, 256, 0, stream>>>(
        streams_f32_io, conv_state_io, gated_val, normed_conv, conv_w_f16, T
    );
}

void launch_rmsnorm_gemma_f32_to_f16(
    const float* in_f32,
    const uint16_t* norm_w_f16,
    half* out_f16,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_gemma_f32_to_f16_kernel<<<M, 256, 0, stream>>>(in_f32, norm_w_f16, out_f16, M, D, eps);
}

void launch_rmsnorm_gemma_f16(
    const half* in_f16,
    const uint16_t* norm_w,
    bool weight_is_bf16,
    half* out_f16,
    int M,
    int D,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_gemma_f16_kernel<<<M, 256, 0, stream>>>(in_f16, norm_w, weight_is_bf16, out_f16, M, D, eps);
}

void launch_mtp_combine_streams_f32(
    const half* proj_hidden_4x,
    const half* proj_emb,
    float* streams_out_f32,
    int M,
    cudaStream_t stream
) {
    const int n = M * 8192;
    mtp_combine_streams_kernel<<<(n + 255) / 256, 256, 0, stream>>>(proj_hidden_4x, proj_emb, streams_out_f32, M);
}

void launch_argmax_f16(
    const half* logits,
    int32_t* out_ids,
    int M,
    int vocab_size,
    cudaStream_t stream
) {
    argmax_f16_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, vocab_size);
}

void launch_silu_mul_f16(const half* gate, const half* up, half* out, int n, cudaStream_t stream) {
    silu_mul_f16_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate, up, out, n);
}

void launch_moe_add_shared_f16(
    half* moe_out_io,
    const half* shared_out,
    const half* shared_gate_logit,
    int M,
    cudaStream_t stream
) {
    const int n = M * 2048;
    moe_add_shared_kernel<<<(n + 255) / 256, 256, 0, stream>>>(moe_out_io, shared_out, shared_gate_logit, M);
}

// =============================================================================
// Ring-Offset & Batched Devpos QSA Kernels (for CUDA-Graphed MTP Draft & Verify-K!)
// =============================================================================
__global__ void qsa_qkv_prep_k4v4_batch_devpos_kernel(
    const half* __restrict__ q_proj_in,
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ iq_norm_bf16,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    half* __restrict__ idx_q_out,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ block_table,
    int T,
    const int32_t* __restrict__ d_pos,
    int pos_add,
    int mod_cap,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int kind = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    if (t >= T) return;
    int pos = *d_pos + pos_add + t;
    if (mod_cap > 0) pos %= mod_cap;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        const int h = kind;
        const half* q_src = q_proj_in + (static_cast<size_t>(t) * 16 + h) * 512;
        const half* g_src = q_src + 256;
        float qv = __half2float(q_src[d]);
        float sq = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * (1.0f + bf16_bits_to_f32(q_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = block_table[pos >> 4];
        const int slot = pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        float kv = __half2float(k_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        float sq = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_red[i];
            s_red[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * (1.0f + bf16_bits_to_f32(k_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22 && d < 128) {
        const int ih = kind - 18;
        float iqv = __half2float(idx_qk_in[static_cast<size_t>(t) * 640 + ih * 128 + d]);
        float sq = warp_sum(iqv * iqv);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        idx_q_out[(static_cast<size_t>(t) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

__global__ void qsa_pool_index_keys_tail_batch_devpos_kernel(
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    uint16_t* __restrict__ pk_pool_layer,
    half* __restrict__ raw_k_tail_io,
    const int32_t* __restrict__ block_table,
    int T,
    const int32_t* __restrict__ d_pos,
    int pos_add,
    int mod_cap,
    float rope_theta,
    float eps
) {
    const int d = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ float s_red[4];
    const int base_pos = *d_pos + pos_add;
    for (int t = 0; t < T; ++t) {
        int pos = base_pos + t;
        if (mod_cap > 0) pos %= mod_cap;
        const int lane4 = pos & 3;
        raw_k_tail_io[lane4 * 128 + d] = idx_qk_in[static_cast<size_t>(t) * 640 + 512 + d];
        __syncthreads();
        if (lane4 == 3) {
            float m = 0.25f * (
                __half2float(raw_k_tail_io[0 * 128 + d]) +
                __half2float(raw_k_tail_io[1 * 128 + d]) +
                __half2float(raw_k_tail_io[2 * 128 + d]) +
                __half2float(raw_k_tail_io[3 * 128 + d])
            );
            float sq = warp_sum(m * m);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
            __syncthreads();
            s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm_bf16[d]));
            __syncthreads();
            apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
            __syncthreads();
            const int page_id = block_table[pos >> 4];
            const int blk_in_page = (pos & 15) >> 2;
            pk_pool_layer[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + d] = f32_to_bf16_bits(s_mean[d]);
            __syncthreads();
        }
    }
}

// High-speed 8-Warp Split-KV QSA FlashAttention for batched T-row devpos (MTP Draft & Verify-K CUDA Graphs!).
__global__ void qsa_attn_k4v4_paged_batch_devpos_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    half* __restrict__ out_f16,
    int T,
    const int32_t* __restrict__ d_pos,
    int pos_add,
    int mod_cap
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T) return;
    int pos = *d_pos + pos_add + t;
    if (mod_cap > 0) pos %= mod_cap;
    const int kv_len = pos + 1;

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = h >> 3;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[256];
    {
        float qv = __half2float(q_in[(static_cast<size_t>(t) * 16 + h) * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    __syncthreads();

    float q_reg[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) q_reg[g] = s_q[g * 32 + lane];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = warp_id; kv_pos < kv_len; kv_pos += 8) {
        const int page_id = block_table[kv_pos >> 4];
        const int slot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        float dot = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float k_sc = __half2float(reinterpret_cast<const half*>(kp)[g]);
            const int d = g * 32 + lane;
            const uint8_t byte = kp[16 + (d >> 1)];
            const int nib = (d & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
            dot = fmaf(q_reg[g], (static_cast<float>(nib) - 7.5f) * k_sc, dot);
        }
        const float score = warp_sum(dot);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float v_sc = __half2float(reinterpret_cast<const half*>(vp)[g]);
            const int d = g * 32 + lane;
            const uint8_t byte = vp[16 + (d >> 1)];
            const int nib = (d & 1) ? ((byte >> 4) & 0x0f) : (byte & 0x0f);
            acc[g] = acc[g] * alpha + p * ((static_cast<float>(nib) - 7.5f) * v_sc);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_acc[warp_id][g * 32 + lane] = acc[g];
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
    float g_l = 0.0f, g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - g_max);
            g_l += s_l[w] * sc;
            g_o += s_acc[w][tid] * sc;
        }
    }
    const float o_rot = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float o = wht32_warp_norm(o_rot);
    const float gv = __half2float(gate_in[(static_cast<size_t>(t) * 16 + h) * 256 + tid]);
    out_f16[(static_cast<size_t>(t) * 16 + h) * 256 + tid] = __float2half_rn(o * sigmoid_f32(gv));
}

void launch_qsa_prep_and_write_k4v4_devpos_ring(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer, half* raw_k_tail_io,
    const int32_t* block_table, const int32_t* d_pos, int pos_add, int mod_cap,
    float rope_theta, float eps, cudaStream_t stream
) {
    dim3 grid(1, 22);
    qsa_qkv_prep_k4v4_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        1, d_pos, pos_add, mod_cap, rope_theta, eps);
    qsa_pool_index_keys_tail_batch_devpos_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, block_table,
        1, d_pos, pos_add, mod_cap, rope_theta, eps);
}

void launch_qsa_attn_k4v4_paged_devpos_ring(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, half* out_f16, const int32_t* d_pos, int pos_add, int mod_cap,
    int /*block_topk*/, cudaStream_t stream
) {
    dim3 grid(1, 16);
    qsa_attn_k4v4_paged_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, out_f16, 1, d_pos, pos_add, mod_cap);
}

void launch_qsa_prep_and_write_k4v4_batch_devpos(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer, half* raw_k_tail_io,
    const int32_t* block_table, int T, const int32_t* d_pos_offset,
    float rope_theta, float eps, cudaStream_t stream
) {
    dim3 grid(T, 22);
    qsa_qkv_prep_k4v4_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        T, d_pos_offset, 0, 0, rope_theta, eps);
    qsa_pool_index_keys_tail_batch_devpos_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, block_table,
        T, d_pos_offset, 0, 0, rope_theta, eps);
}

void launch_qsa_attn_k4v4_paged_batch_devpos(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, half* out_f16, int T, const int32_t* d_pos_offset,
    int /*block_topk*/, cudaStream_t stream
) {
    dim3 grid(T, 16);
    qsa_attn_k4v4_paged_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, out_f16, T, d_pos_offset, 0, 0);
}

}  // namespace qwen4
