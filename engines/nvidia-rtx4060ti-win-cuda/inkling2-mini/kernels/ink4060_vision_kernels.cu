#include "kernels/ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ink4060 {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__global__ void vision_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= T) return;

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* orow = out + static_cast<size_t>(row) * D;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        sum += bf16_to_f32(xr[c]);
    }
    sum = warp_sum(sum);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();

    float mean = 0.0f;
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sum[0] = v / static_cast<float>(D);
    }
    __syncthreads();
    mean = s_sum[0];

    float sq = 0.0f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float d = bf16_to_f32(xr[c]) - mean;
        sq += d * d;
    }
    sq = warp_sum(sq);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sq[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = s_sq[0];

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float norm = (bf16_to_f32(xr[c]) - mean) * inv_std;
        const float w = weight ? bf16_to_f32(weight[c]) : 1.0f;
        const float b = bias ? bf16_to_f32(bias[c]) : 0.0f;
        orow[c] = f32_to_bf16(norm * w + b);
    }
}

__global__ void vision_add_posemb_and_cls_kernel(
    const __nv_bfloat16* __restrict__ patch_emb,
    const __nv_bfloat16* __restrict__ class_emb,
    const __nv_bfloat16* __restrict__ cls_pos_emb,
    const __nv_bfloat16* __restrict__ pos_grid,
    const int32_t* __restrict__ meta_rc,
    __nv_bfloat16* __restrict__ out_x,
    int T, int D, int G, int Gh, int Gw) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;

    const int row = meta_rc[2 * t];
    const int col = meta_rc[2 * t + 1];
    __nv_bfloat16* dst = out_x + static_cast<size_t>(t) * D;

    if (row < 0) {
        for (int c = threadIdx.x; c < D; c += blockDim.x) {
            dst[c] = f32_to_bf16(bf16_to_f32(class_emb[c]) + bf16_to_f32(cls_pos_emb[c]));
        }
        return;
    }

    // Exact patch-center bilinear interpolation on [G, G, D] position grid
    float fy = (static_cast<float>(row) + 0.5f) * static_cast<float>(G) / static_cast<float>(Gh) - 0.5f;
    float fx = (static_cast<float>(col) + 0.5f) * static_cast<float>(G) / static_cast<float>(Gw) - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), static_cast<float>(G - 1));
    fx = fminf(fmaxf(fx, 0.0f), static_cast<float>(G - 1));

    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = min(y0 + 1, G - 1);
    const int x1 = min(x0 + 1, G - 1);
    const float wy = fy - static_cast<float>(y0);
    const float wx = fx - static_cast<float>(x0);
    const float w00 = (1.0f - wy) * (1.0f - wx);
    const float w01 = (1.0f - wy) * wx;
    const float w10 = wy * (1.0f - wx);
    const float w11 = wy * wx;

    const __nv_bfloat16* p00 = pos_grid + static_cast<size_t>(y0 * G + x0) * D;
    const __nv_bfloat16* p01 = pos_grid + static_cast<size_t>(y0 * G + x1) * D;
    const __nv_bfloat16* p10 = pos_grid + static_cast<size_t>(y1 * G + x0) * D;
    const __nv_bfloat16* p11 = pos_grid + static_cast<size_t>(y1 * G + x1) * D;
    const __nv_bfloat16* pe_in = patch_emb + static_cast<size_t>(t - 1) * D;

    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        const float pe = w00 * bf16_to_f32(p00[c]) + w01 * bf16_to_f32(p01[c]) +
                         w10 * bf16_to_f32(p10[c]) + w11 * bf16_to_f32(p11[c]);
        dst[c] = f32_to_bf16(bf16_to_f32(pe_in[c]) + pe);
    }
}

__global__ void vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int T, int N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * N;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % N);
    x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[col]));
}

__global__ void vision_rope2d_inplace_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const int32_t* __restrict__ meta_rc,
    int T, int H, int head_dim, float theta) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int p = static_cast<int>(threadIdx.x);
    const int pairs = head_dim >> 1;
    if (t >= T || h >= H || p >= pairs) return;

    const int row = meta_rc[2 * t];
    const int col = meta_rc[2 * t + 1];
    if (row < 0) return;  // CLS token is unrotated

    const int half_pairs = pairs >> 1;  // 16 for head_dim=64
    float angle = 0.0f;
    if (p < half_pairs) {
        // First half: column (x) coordinate
        const float inv_freq = powf(theta, -static_cast<float>(p) / static_cast<float>(half_pairs));
        angle = static_cast<float>(col) * inv_freq;
    } else {
        // Second half: row (y) coordinate
        const int rp = p - half_pairs;
        const float inv_freq = powf(theta, -static_cast<float>(rp) / static_cast<float>(half_pairs));
        angle = static_cast<float>(row) * inv_freq;
    }
    float sv, cv;
    sincosf(angle, &sv, &cv);

    const size_t base = (static_cast<size_t>(t) * H + h) * head_dim + static_cast<size_t>(2 * p);
    {
        const float q0 = bf16_to_f32(q[base]);
        const float q1 = bf16_to_f32(q[base + 1]);
        q[base] = f32_to_bf16(q0 * cv - q1 * sv);
        q[base + 1] = f32_to_bf16(q0 * sv + q1 * cv);
    }
    {
        const float k0 = bf16_to_f32(k[base]);
        const float k1 = bf16_to_f32(k[base + 1]);
        k[base] = f32_to_bf16(k0 * cv - k1 * sv);
        k[base + 1] = f32_to_bf16(k0 * sv + k1 * cv);
    }
}

// FlashAttention-style tiled bidirectional multi-head self-attention for head_dim == 64 (H=16, D=1024).
// 4 warps per block = 4 query rows per block, 32-key shared-memory tile (8 KiB SMEM, zero O(T^2) VRAM).
__global__ void __launch_bounds__(128) vision_bidir_attn_d64_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ Out,
    int T, int H) {
    constexpr int D = 64;
    constexpr int BK = 32;
    const float scale = 0.125f;  // 1 / sqrt(64)

    __shared__ __nv_bfloat16 sK[BK][D];
    __shared__ __nv_bfloat16 sV[BK][D];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= H) return;

    const int stride = H * D;
    const int h_off = h * D;

    float q0 = 0.0f, q1 = 0.0f;
    const bool valid_q = (q_row < T);
    if (valid_q) {
        const __nv_bfloat16* qr = Q + static_cast<size_t>(q_row) * stride + h_off;
        q0 = bf16_to_f32(qr[lane]);
        q1 = bf16_to_f32(qr[lane + 32]);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int k0 = 0; k0 < T; k0 += BK) {
        const int tile_len = min(BK, T - k0);
        // Cooperative load of K[k0..k0+tile_len-1, h, 0..63] and V[...] into SMEM (128 threads -> 2048 elements = 16/thread)
        for (int idx = threadIdx.x; idx < tile_len * D; idx += 128) {
            const int tk = idx / D;
            const int d = idx % D;
            const size_t g_off = static_cast<size_t>(k0 + tk) * stride + h_off + d;
            sK[tk][d] = K[g_off];
            sV[tk][d] = V[g_off];
        }
        __syncthreads();

        if (valid_q) {
            for (int tk = 0; tk < tile_len; ++tk) {
                float dot = q0 * bf16_to_f32(sK[tk][lane]) + q1 * bf16_to_f32(sK[tk][lane + 32]);
                dot = warp_sum(dot);
                const float score = dot * scale;
                const float m_new = fmaxf(m_max, score);
                const float alpha = expf(m_max - m_new);
                const float p = expf(score - m_new);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * bf16_to_f32(sV[tk][lane]);
                acc1 = acc1 * alpha + p * bf16_to_f32(sV[tk][lane + 32]);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        __nv_bfloat16* orow = Out + static_cast<size_t>(q_row) * stride + h_off;
        orow[lane] = f32_to_bf16(acc0 * inv_l);
        orow[lane + 32] = f32_to_bf16(acc1 * inv_l);
    }
}

__global__ void vision_layerscale_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gamma,
    int T, int D) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * D;
    if (idx >= total) return;
    const int col = static_cast<int>(idx % D);
    const float v = bf16_to_f32(x[idx]) + bf16_to_f32(gamma[col]) * bf16_to_f32(y[idx]);
    x[idx] = f32_to_bf16(v);
}

__global__ void vision_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float v = bf16_to_f32(x[idx]);
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    x[idx] = f32_to_bf16(g);
}

}  // namespace

void launch_vision_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    vision_layernorm_bf16_kernel<<<T, 256, 0, stream>>>(x, weight, bias, out, T, D, eps);
}

void launch_vision_add_posemb_and_cls(
    const __nv_bfloat16* patch_emb,
    const __nv_bfloat16* class_emb,
    const __nv_bfloat16* cls_pos_emb,
    const __nv_bfloat16* pos_grid,
    const int32_t* meta_rc,
    __nv_bfloat16* out_x,
    int T, int D, int G, int Gh, int Gw,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    vision_add_posemb_and_cls_kernel<<<T, 256, 0, stream>>>(
        patch_emb, class_emb, cls_pos_emb, pos_grid, meta_rc, out_x, T, D, G, Gh, Gw);
}

void launch_vision_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    int T, int N,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * N;
    if (total <= 0) return;
    const int blocks = static_cast<int>((total + 255) / 256);
    vision_add_bias_bf16_kernel<<<blocks, 256, 0, stream>>>(x, bias, T, N);
}

void launch_vision_rope2d_inplace(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const int32_t* meta_rc,
    int T, int H, int head_dim, float theta,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0 || head_dim <= 0) return;
    dim3 grid(T, H);
    vision_rope2d_inplace_kernel<<<grid, head_dim / 2, 0, stream>>>(q, k, meta_rc, T, H, head_dim, theta);
}

void launch_vision_bidir_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int T, int H, int head_dim,
    cudaStream_t stream) {
    if (T <= 0 || H <= 0 || head_dim != 64) return;
    dim3 grid((T + 3) / 4, H);
    vision_bidir_attn_d64_kernel<<<grid, 128, 0, stream>>>(q, k, v, out, T, H);
}

void launch_vision_layerscale_residual_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* gamma,
    int T, int D,
    cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * D;
    if (total <= 0) return;
    const int blocks = static_cast<int>((total + 255) / 256);
    vision_layerscale_residual_bf16_kernel<<<blocks, 256, 0, stream>>>(x, y, gamma, T, D);
}

void launch_vision_gelu_bf16(
    __nv_bfloat16* x,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int blocks = static_cast<int>((count + 255) / 256);
    vision_gelu_bf16_kernel<<<blocks, 256, 0, stream>>>(x, count);
}

}  // namespace ink4060
