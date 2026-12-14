#include "kernels/qwen4_ops.cuh"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_gemv_gemm.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdlib>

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

// 1 block (256 threads) per (m, stream h): Fused Apply Residual + GemmaRMSNorm + Optional Partial Inject Dot!
// Computing partial_inj[m, h, 0..3] right in registers eliminates reading 32 MiB `normed` again (-2.56 GB in pp2048!)
__global__ void hc_apply_and_norm_f32_to_f16_kernel(
    float* __restrict__ streams_io,
    const half* __restrict__ prev_branch,
    const float* __restrict__ prev_post,
    const uint16_t* __restrict__ norm_w_f16,
    half* __restrict__ normed,
    const half* __restrict__ inject_w,      // [4, 8192] or nullptr
    float* __restrict__ partial_inj_out,    // [M, 4, 4] or nullptr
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

    const float pw = prev_post[mh];
    float4* x4 = reinterpret_cast<float4*>(streams_io + static_cast<size_t>(mh) * D);
    const half2* b2 = reinterpret_cast<const half2*>(prev_branch + static_cast<size_t>(m) * D);

    const int i0 = tid;
    const int i1 = tid + 256;
    float4 xv0 = __ldcs(x4 + i0);
    float4 xv1 = __ldcs(x4 + i1);
    float2 bf0a = __half22float2(b2[i0 * 2 + 0]), bf0b = __half22float2(b2[i0 * 2 + 1]);
    float2 bf1a = __half22float2(b2[i1 * 2 + 0]), bf1b = __half22float2(b2[i1 * 2 + 1]);
    xv0.x = fmaf(pw, bf0a.x, xv0.x); xv0.y = fmaf(pw, bf0a.y, xv0.y);
    xv0.z = fmaf(pw, bf0b.x, xv0.z); xv0.w = fmaf(pw, bf0b.y, xv0.w);
    xv1.x = fmaf(pw, bf1a.x, xv1.x); xv1.y = fmaf(pw, bf1a.y, xv1.y);
    xv1.z = fmaf(pw, bf1b.x, xv1.z); xv1.w = fmaf(pw, bf1b.y, xv1.w);
    __stcs(x4 + i0, xv0);
    __stcs(x4 + i1, xv1);

    float sum_sq = xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w
                 + xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
    __shared__ float smem[4][8];
    __shared__ float s_inv_rms;
    float ws = warp_sum(sum_sq);
    if ((tid & 31) == 0) smem[0][tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3]
                  + smem[0][4] + smem[0][5] + smem[0][6] + smem[0][7];
        s_inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    const half2* nw2 = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(norm_w_f16) + h * D);
    half2* out2 = reinterpret_cast<half2*>(normed + static_cast<size_t>(mh) * D);
    float2 nw0a = __half22float2(nw2[i0 * 2 + 0]), nw0b = __half22float2(nw2[i0 * 2 + 1]);
    float2 nw1a = __half22float2(nw2[i1 * 2 + 0]), nw1b = __half22float2(nw2[i1 * 2 + 1]);
    half2 h0a = __halves2half2(__float2half_rn(xv0.x * inv_rms * (1.0f + nw0a.x)),
                               __float2half_rn(xv0.y * inv_rms * (1.0f + nw0a.y)));
    half2 h0b = __halves2half2(__float2half_rn(xv0.z * inv_rms * (1.0f + nw0b.x)),
                               __float2half_rn(xv0.w * inv_rms * (1.0f + nw0b.y)));
    half2 h1a = __halves2half2(__float2half_rn(xv1.x * inv_rms * (1.0f + nw1a.x)),
                               __float2half_rn(xv1.y * inv_rms * (1.0f + nw1a.y)));
    half2 h1b = __halves2half2(__float2half_rn(xv1.z * inv_rms * (1.0f + nw1b.x)),
                               __float2half_rn(xv1.w * inv_rms * (1.0f + nw1b.y)));
    out2[i0 * 2 + 0] = h0a;
    out2[i0 * 2 + 1] = h0b;
    out2[i1 * 2 + 0] = h1a;
    out2[i1 * 2 + 1] = h1b;

    if (inject_w != nullptr && partial_inj_out != nullptr) {
        const float2 n0a = __half22float2(h0a), n0b = __half22float2(h0b);
        const float2 n1a = __half22float2(h1a), n1b = __half22float2(h1b);
        float d_acc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2* iw2 = reinterpret_cast<const half2*>(inject_w + static_cast<size_t>(j) * 8192 + h * 2048);
            const float2 w0a = __half22float2(__ldg(iw2 + i0 * 2 + 0));
            const float2 w0b = __half22float2(__ldg(iw2 + i0 * 2 + 1));
            const float2 w1a = __half22float2(__ldg(iw2 + i1 * 2 + 0));
            const float2 w1b = __half22float2(__ldg(iw2 + i1 * 2 + 1));
            float a = fmaf(n0a.x, w0a.x, n0a.y * w0a.y);
            a = fmaf(n0b.x, w0b.x, fmaf(n0b.y, w0b.y, a));
            a = fmaf(n1a.x, w1a.x, fmaf(n1a.y, w1a.y, a));
            a = fmaf(n1b.x, w1b.x, fmaf(n1b.y, w1b.y, a));
            d_acc[j] = warp_sum(a);
        }
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            #pragma unroll
            for (int j = 0; j < 4; ++j) smem[j][w] = d_acc[j];
        }
        __syncthreads();
        if (tid < 4) {
            partial_inj_out[static_cast<size_t>(mh) * 4 + tid] =
                smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3] +
                smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
        }
    }
}

// 1 block (256 threads) per (m, stream h) -> vectorized float4 GemmaRMSNorm + Optional Partial Inject Dot!
__global__ void hc_norm_f32_to_f16_kernel(
    const float* __restrict__ streams,
    const uint16_t* __restrict__ norm_w_f16,
    half* __restrict__ normed,
    const half* __restrict__ inject_w,      // [4, 8192] or nullptr
    float* __restrict__ partial_inj_out,    // [M, 4, 4] or nullptr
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

    const float4* x4 = reinterpret_cast<const float4*>(streams + static_cast<size_t>(mh) * D);
    const int i0 = tid;
    const int i1 = tid + 256;
    float4 xv0 = __ldcs(x4 + i0);
    float4 xv1 = __ldcs(x4 + i1);
    float sum_sq = xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w
                 + xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
    __shared__ float smem[4][8];
    __shared__ float s_inv_rms;
    float ws = warp_sum(sum_sq);
    if ((tid & 31) == 0) smem[0][tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3]
                  + smem[0][4] + smem[0][5] + smem[0][6] + smem[0][7];
        s_inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    const half2* nw2 = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(norm_w_f16) + h * D);
    half2* out2 = reinterpret_cast<half2*>(normed + (static_cast<size_t>(m) * hc_count + h) * D);
    float2 nw0a = __half22float2(nw2[i0 * 2 + 0]), nw0b = __half22float2(nw2[i0 * 2 + 1]);
    float2 nw1a = __half22float2(nw2[i1 * 2 + 0]), nw1b = __half22float2(nw2[i1 * 2 + 1]);
    half2 h0a = __halves2half2(__float2half_rn(xv0.x * inv_rms * (1.0f + nw0a.x)),
                               __float2half_rn(xv0.y * inv_rms * (1.0f + nw0a.y)));
    half2 h0b = __halves2half2(__float2half_rn(xv0.z * inv_rms * (1.0f + nw0b.x)),
                               __float2half_rn(xv0.w * inv_rms * (1.0f + nw0b.y)));
    half2 h1a = __halves2half2(__float2half_rn(xv1.x * inv_rms * (1.0f + nw1a.x)),
                               __float2half_rn(xv1.y * inv_rms * (1.0f + nw1a.y)));
    half2 h1b = __halves2half2(__float2half_rn(xv1.z * inv_rms * (1.0f + nw1b.x)),
                               __float2half_rn(xv1.w * inv_rms * (1.0f + nw1b.y)));
    out2[i0 * 2 + 0] = h0a;
    out2[i0 * 2 + 1] = h0b;
    out2[i1 * 2 + 0] = h1a;
    out2[i1 * 2 + 1] = h1b;

    if (inject_w != nullptr && partial_inj_out != nullptr) {
        const float2 n0a = __half22float2(h0a), n0b = __half22float2(h0b);
        const float2 n1a = __half22float2(h1a), n1b = __half22float2(h1b);
        float d_acc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const half2* iw2 = reinterpret_cast<const half2*>(inject_w + static_cast<size_t>(j) * 8192 + h * 2048);
            const float2 w0a = __half22float2(__ldg(iw2 + i0 * 2 + 0));
            const float2 w0b = __half22float2(__ldg(iw2 + i0 * 2 + 1));
            const float2 w1a = __half22float2(__ldg(iw2 + i1 * 2 + 0));
            const float2 w1b = __half22float2(__ldg(iw2 + i1 * 2 + 1));
            float a = fmaf(n0a.x, w0a.x, n0a.y * w0a.y);
            a = fmaf(n0b.x, w0b.x, fmaf(n0b.y, w0b.y, a));
            a = fmaf(n1a.x, w1a.x, fmaf(n1a.y, w1a.y, a));
            a = fmaf(n1b.x, w1b.x, fmaf(n1b.y, w1b.y, a));
            d_acc[j] = warp_sum(a);
        }
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            #pragma unroll
            for (int j = 0; j < 4; ++j) smem[j][w] = d_acc[j];
        }
        __syncthreads();
        if (tid < 4) {
            partial_inj_out[static_cast<size_t>(mh) * 4 + tid] =
                smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3] +
                smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
        }
    }
}

__global__ void hc_inject_reduce4_kernel(
    const float* __restrict__ partial_inj,  // [M, 4, 4]
    float* __restrict__ post_out,           // [M, 4]
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 4) return;
    const int m = idx >> 2;
    const int j = idx & 3;
    const float* p = partial_inj + static_cast<size_t>(m) * 16;
    const float tot = p[0 * 4 + j] + p[1 * 4 + j] + p[2 * 4 + j] + p[3 * 4 + j];
    post_out[idx] = 2.0f * sigmoid_f32(tot * 0.25f);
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

// Wave P3: Vectorized float4 prefill HC inject [M, 8192] @ [4, 8192]^T -> 2*sigmoid(x*0.25) (kills 80 skinny N=4 cuBLAS calls!)
__global__ void hc_inject_prefill_kernel(
    const half* __restrict__ normed,      // [M, 8192]
    const half* __restrict__ inject_w,    // [4, 8192]
    float* __restrict__ post_out,         // [M, 4]
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;          // 0..255 (4 float4s/thread = 8192 halfs!)
    if (m >= M) return;

    const float4* x4 = reinterpret_cast<const float4*>(normed + static_cast<size_t>(m) * 8192);
    const float4* w0 = reinterpret_cast<const float4*>(inject_w + 0ULL * 8192);
    const float4* w1 = reinterpret_cast<const float4*>(inject_w + 1ULL * 8192);
    const float4* w2 = reinterpret_cast<const float4*>(inject_w + 2ULL * 8192);
    const float4* w3 = reinterpret_cast<const float4*>(inject_w + 3ULL * 8192);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        const float4 xv = x4[k];
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        const float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
        const float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
        auto dot4 = [&](const float4* wp, float& acc) {
            const float4 wv = __ldg(wp + k);
            const half2* wh = reinterpret_cast<const half2*>(&wv);
            const float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
            const float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
            acc = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                  fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                  fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                  fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc))))))));
        };
        dot4(w0, a0); dot4(w1, a1); dot4(w2, a2); dot4(w3, a3);
    }

    __shared__ float smem[4][8];
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        smem[0][w] = a0; smem[1][w] = a1; smem[2][w] = a2; smem[3][w] = a3;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[tid][i];
        post_out[m * 4 + tid] = 2.0f * sigmoid_f32(tot * 0.25f);
    }
}

// Vectorized float4 (8 halfs/thread) HC stream collapse!
__global__ void hc_collapse_mean_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ up_logits,
    half* __restrict__ mixed_out,
    int M,
    int D
) {
    const int d8_per_row = D >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d8_per_row) return;
    const int m = idx / d8_per_row;
    const int d8 = idx % d8_per_row;
    const int d = d8 << 3;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * D + d;
        float4 nv = *reinterpret_cast<const float4*>(normed + off);
        float4 uv = *reinterpret_cast<const float4*>(up_logits + off);
        const half2* nh = reinterpret_cast<const half2*>(&nv);
        const half2* uh = reinterpret_cast<const half2*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 nf = __half22float2(nh[j]);
            float2 uf = __half22float2(uh[j]);
            acc[j * 2 + 0] = fmaf(sigmoid_f32(uf.x), nf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(sigmoid_f32(uf.y), nf.y, acc[j * 2 + 1]);
        }
    }
    half2 out_h2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_h2[j] = __halves2half2(__float2half_rn(acc[j * 2 + 0] * 0.25f),
                                   __float2half_rn(acc[j * 2 + 1] * 0.25f));
    }
    *reinterpret_cast<float4*>(mixed_out + static_cast<size_t>(m) * D + d) = *reinterpret_cast<const float4*>(out_h2);
}

// Vectorized float4 (4 floats/thread) HC residual apply across all 4 streams!
__global__ void hc_apply_f32_kernel(
    float* __restrict__ streams,
    const half* __restrict__ branch,
    const float* __restrict__ post,
    int M,
    int hc_count,
    int D
) {
    const int d4_per_row = D >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * d4_per_row) return;
    const int m = idx / d4_per_row;
    const int d4 = idx % d4_per_row;
    const int d = d4 << 2;
    const half2* b2 = reinterpret_cast<const half2*>(branch + static_cast<size_t>(m) * D + d);
    float2 bf0 = __half22float2(b2[0]);
    float2 bf1 = __half22float2(b2[1]);
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < hc_count) {
            const float pw = post[m * hc_count + h];
            float4* sp = reinterpret_cast<float4*>(streams + (static_cast<size_t>(m) * hc_count + h) * D + d);
            float4 sv = *sp;
            sv.x = fmaf(pw, bf0.x, sv.x);
            sv.y = fmaf(pw, bf0.y, sv.y);
            sv.z = fmaf(pw, bf1.x, sv.z);
            sv.w = fmaf(pw, bf1.y, sv.w);
            *sp = sv;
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
    } else if (kind < 22) {
        // Indexer Q head `ih = kind - 18` (4 heads x 128, partial RoPE=64)
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[static_cast<size_t>(t) * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[(static_cast<size_t>(t) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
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

// Exact order-preserving IEEE-754 float -> uint32 mapping (for non-NaN floats: a < b <=> u(a) < u(b)).
__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    if (isnan(v)) v = -1e30f;
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ int qsa_block_excl_scan256(int v, int* s_wtot) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    int inc = v;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, inc, s);
        if (lane >= s) inc += o;
    }
    if (lane == 31) s_wtot[warp_id] = inc;
    __syncthreads();
    int lower = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp_id) lower += s_wtot[w];
    }
    __syncthreads();
    return lower + inc - v;
}

// Order-preserving emission with contiguous per-thread index ranges: selects every value above the threshold
// and the first `need_eq` values equal to it (lowest indices first).
__device__ __forceinline__ void qsa_select_emit_ordered(
    const float* __restrict__ sc,
    int32_t* __restrict__ out,
    int valid_blocks,
    int block_topk,
    uint32_t thresh_u,
    int need_eq,
    int* s_wtot
) {
    const int tid = threadIdx.x;
    const int span = (valid_blocks + 255) >> 8;
    const int b_begin = min(tid * span, valid_blocks);
    const int b_end = min(b_begin + span, valid_blocks);
    int gt_l = 0;
    int eq_l = 0;
    for (int b = b_begin; b < b_end; ++b) {
        const uint32_t u = f32_to_ordered_u32(sc[b]);
        gt_l += (u > thresh_u) ? 1 : 0;
        eq_l += (u == thresh_u) ? 1 : 0;
    }
    const int eq_before = qsa_block_excl_scan256(eq_l, s_wtot);
    const int take_eq = max(0, min(eq_l, need_eq - eq_before));
    int o = qsa_block_excl_scan256(gt_l + take_eq, s_wtot);
    int e = 0;
    for (int b = b_begin; b < b_end; ++b) {
        const uint32_t u = f32_to_ordered_u32(sc[b]);
        bool take = (u > thresh_u);
        if (u == thresh_u) {
            take = (e < take_eq);
            ++e;
        }
        if (take) {
            if (o < block_topk) out[o] = b;
            ++o;
        }
    }
}


// Deterministic 256-thread Top-K selector (production). Output: the block_topk blocks with the highest scores, in strictly
// ascending block-index order (b_0 < b_1 < ... < b_{K-1}); equal scores at the threshold go to the lowest indices.
//   1. Threshold = K-th largest ordered-uint32 score, found by a 4-pass MSB-first radix histogram (8 bits per pass).
//      The histogram counts are integers, so the shared-memory atomicAdd does not change the result.
//   2. Emission in 2 passes: each thread owns one contiguous index range, counts its picks, gets its output
//      offset from a prefix sum over the threads, then writes its picks in index order.
// The selected set and its order are the same as those of the 32-step binary search that this replaces.
__device__ void qsa_select_topk_det_block(
    const float* __restrict__ sc,
    int32_t* __restrict__ out,
    int valid_blocks,
    int block_topk
) {
    const int tid = threadIdx.x;   // 0..255
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    if (valid_blocks <= block_topk) {
        for (int b = tid; b < block_topk; b += 256) {
            out[b] = (b < valid_blocks) ? b : -1;
        }
        return;
    }

    __shared__ int s_hist[256];
    __shared__ int s_wtot[8];
    __shared__ int s_sel_bin;
    __shared__ int s_sel_gt;

    // 1. Radix select: after pass p the top 8*(p+1) bits of the K-th largest value are known.
    uint32_t prefix = 0u;
    uint32_t pmask = 0u;
    int need = block_topk;   // rank of the threshold among the values that match the prefix
    #pragma unroll 1
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - (pass << 3);
        s_hist[tid] = 0;
        __syncthreads();
        for (int b = tid; b < valid_blocks; b += 256) {
            const uint32_t u = f32_to_ordered_u32(sc[b]);
            if ((u & pmask) == prefix) atomicAdd(&s_hist[(u >> shift) & 255u], 1);
        }
        __syncthreads();
        const int own = s_hist[tid];
        int suf = own;       // sum of the bins [tid .. end of warp]
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int o = __shfl_down_sync(0xffffffffu, suf, s);
            if (lane + s < 32) suf += o;
        }
        if (lane == 0) s_wtot[warp_id] = suf;
        __syncthreads();
        int higher = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w > warp_id) higher += s_wtot[w];
        }
        const int cnt_ge = suf + higher;     // values in bins >= tid
        const int cnt_gt = cnt_ge - own;     // values in bins >  tid
        if (cnt_gt < need && need <= cnt_ge) {
            s_sel_bin = tid;
            s_sel_gt = cnt_gt;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_sel_bin) << shift;
        pmask |= 0xffu << shift;
        need -= s_sel_gt;
        __syncthreads();
    }

    qsa_select_emit_ordered(sc, out, valid_blocks, block_topk, prefix, need, s_wtot);
}

// Reference selector (the selector before the radix one; used only by the selector test and benchmark):
// 100% deterministic, zero-atomicAdd 256-thread Top-K selector!
// Exact 32-bit ordered-uint32 binary search + single-pass warp-ballot prefix-sum emission in strictly
// ascending block-index order (b_0 < b_1 < ... < b_{K-1}) with deterministic lowest-index tie breaking.
__device__ void qsa_select_topk_bsearch_block(
    const float* __restrict__ sc,
    int32_t* __restrict__ out,
    int valid_blocks,
    int block_topk
) {
    const int tid = threadIdx.x;   // 0..255
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    if (valid_blocks <= block_topk) {
        for (int b = tid; b < block_topk; b += 256) {
            out[b] = (b < valid_blocks) ? b : -1;
        }
        return;
    }

    __shared__ uint32_t s_min_u[8];
    __shared__ uint32_t s_max_u[8];
    __shared__ int s_cnt[8];
    __shared__ int s_eq_cnt[8];
    __shared__ uint32_t s_lo_u, s_hi_u;
    __shared__ int s_hi_gt_cnt;

    uint32_t lo_v = 0xffffffffu;
    uint32_t hi_v = 0u;
    for (int b = tid; b < valid_blocks; b += 256) {
        uint32_t u = f32_to_ordered_u32(sc[b]);
        if (u < lo_v) lo_v = u;
        if (u > hi_v) hi_v = u;
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        uint32_t olo = __shfl_xor_sync(0xffffffffu, lo_v, s);
        uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi_v, s);
        if (olo < lo_v) lo_v = olo;
        if (ohi > hi_v) hi_v = ohi;
    }
    if (lane == 0) {
        s_min_u[warp_id] = lo_v;
        s_max_u[warp_id] = hi_v;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t mn = s_min_u[0], mx = s_max_u[0];
        for (int i = 1; i < 8; ++i) {
            if (s_min_u[i] < mn) mn = s_min_u[i];
            if (s_max_u[i] > mx) mx = s_max_u[i];
        }
        s_lo_u = mn;
        s_hi_u = mx;
        s_hi_gt_cnt = 0;  // count(u > max_u) == 0
    }
    __syncthreads();

    // Exact binary search on uint32_t (<= 32 steps, terminates early when s_lo_u == s_hi_u):
    // Invariants: count(u > s_hi_u) == s_hi_gt_cnt <= block_topk, and count(u >= s_lo_u) >= block_topk.
    for (int it = 0; it < 32; ++it) {
        const uint32_t cur_lo = s_lo_u;
        const uint32_t cur_hi = s_hi_u;
        if (cur_lo >= cur_hi) break;
        const uint32_t mid = cur_lo + ((cur_hi - cur_lo) >> 1);
        int c = 0;
        for (int b = tid; b < valid_blocks; b += 256) {
            if (f32_to_ordered_u32(sc[b]) > mid) ++c;
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) c += __shfl_xor_sync(0xffffffffu, c, s);
        if (lane == 0) s_cnt[warp_id] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] + s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
            if (tot > block_topk) {
                s_lo_u = mid + 1u;
            } else {
                s_hi_u = mid;
                s_hi_gt_cnt = tot;
            }
        }
        __syncthreads();
    }

    const uint32_t thresh_u = s_hi_u;
    const int need_eq = block_topk - s_hi_gt_cnt;
    const uint32_t lane_mask = (1u << lane) - 1u;

    // Single-pass deterministic emission in strictly ascending block-index order (0 atomicAdd!):
    int out_seen = 0;
    int eq_seen = 0;
    for (int base = 0; base < valid_blocks; base += 256) {
        if (out_seen >= block_topk) break;
        const int b = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < valid_blocks) {
            const uint32_t u = f32_to_ordered_u32(sc[b]);
            is_gt = (u > thresh_u);
            is_eq = (u == thresh_u);
        }
        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const int eq_lane_off = __popc(eq_ballot & lane_mask);
        if (lane == 0) s_eq_cnt[warp_id] = __popc(eq_ballot);
        __syncthreads();
        int eq_warp_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) eq_warp_off += s_eq_cnt[w];
        }
        const int eq_chunk_tot = s_eq_cnt[0] + s_eq_cnt[1] + s_eq_cnt[2] + s_eq_cnt[3] +
                                 s_eq_cnt[4] + s_eq_cnt[5] + s_eq_cnt[6] + s_eq_cnt[7];
        const bool take = is_gt || (is_eq && (eq_seen + eq_warp_off + eq_lane_off < need_eq));
        const uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);
        const int tk_lane_off = __popc(tk_ballot & lane_mask);
        if (lane == 0) s_cnt[warp_id] = __popc(tk_ballot);
        __syncthreads();
        int tk_warp_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) tk_warp_off += s_cnt[w];
        }
        const int tk_chunk_tot = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] +
                                 s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
        if (take) {
            const int dst = out_seen + tk_warp_off + tk_lane_off;
            if (dst < block_topk) out[dst] = b;
        }
        out_seen += tk_chunk_tot;
        eq_seen += eq_chunk_tot;
        __syncthreads();
    }
    for (int i = out_seen + tid; i < block_topk; i += 256) {
        out[i] = -1;
    }
}

// 256-thread deterministic top-K selector: one block for each query.
__global__ void qsa_indexer_select_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    int T,
    int pos_offset,
    int max_blocks,
    int block_topk
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = pos_offset + t;
    const int valid_blocks = (pos + 1) >> 2;
    const float* sc = scores + static_cast<size_t>(t) * max_blocks;
    int32_t* out = sel_blocks + static_cast<size_t>(t) * block_topk;
    qsa_select_topk_det_block(sc, out, valid_blocks, block_topk);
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
        streams_f32, norm_w_f16, normed_f16, nullptr, nullptr, M, hc_count, hidden_size, eps
    );
}

// =============================================================================
// Attack A & B: Custom Fused M=1 HC Mix GEMV + Fused MoE Router GEMV+Top8
// =============================================================================
// Wave D3: Templated M=1..9 GDN in_proj_a [32, 2048] + in_proj_b [32, 2048] streaming float4 GEMV (bit-identical to M=1!).
template <int MAX_M>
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

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int k = tid; k < 256; k += 128) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(m) * 2048) + k);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                float a = acc[m];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[m] = a;
            }
        }
    }
    __shared__ float smem[MAX_M][4];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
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

// Wave D1: 4x MLP Fused HC Up [8192, 256] + Sigmoid + Stream-Collapse GEMV for M=1:
// Issues ALL 4 float4 weight loads (h=0..3) before any warp_sum/sigmoid to hide GDDR6 latency!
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
    const int lane = threadIdx.x & 31;

    float4 lv = reinterpret_cast<const float4*>(s_low)[lane];
    const half2* lh = reinterpret_cast<const half2*>(&lv);
    float2 lf0 = __half22float2(lh[0]), lf1 = __half22float2(lh[1]);
    float2 lf2 = __half22float2(lh[2]), lf3 = __half22float2(lh[3]);

    // 4x memory-level parallelism: issue all 4 stream weight loads together!
    float4 wv[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = static_cast<size_t>(h) * 2048 + d;
        wv[h] = __ldcs(reinterpret_cast<const float4*>(up_w + row_idx * 256) + lane);
    }

    float dots[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const half2* wh = reinterpret_cast<const half2*>(&wv[h]);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        float dot = fmaf(lf0.x, wf0.x, fmaf(lf0.y, wf0.y,
                    fmaf(lf1.x, wf1.x, fmaf(lf1.y, wf1.y,
                    fmaf(lf2.x, wf2.x, fmaf(lf2.y, wf2.y,
                    fmaf(lf3.x, wf3.x, lf3.y * wf3.y)))))));
        dots[h] = warp_sum(dot);
    }
    if (lane == 0) {
        float mixed = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            mixed += sigmoid_f32(dots[h]) * __half2float(normed[h * 2048 + d]);
        }
        mixed_out[d] = __float2half_rn(mixed * 0.25f);
    }
}

// Wave D3: Templated 2-Row/Block Multi-Row (M=2..9) Fused HC Down [256, 8192] + Inject [4, 8192] GEMV
template <int MAX_M>
__global__ void hc_down_inject_gemv_m_kernel(
    const half* __restrict__ normed,       // [M, 8192]
    const half* __restrict__ down_w,       // [256, 8192]
    const half* __restrict__ inject_w,     // [4, 8192] or nullptr
    half* __restrict__ lowrank_out,        // [M, 256]
    float* __restrict__ post_out,          // [M, 4] or nullptr
    int M
) {
    const int row0 = blockIdx.x * 2;       // 0..254 = down, 256,258 = inject
    const int tid = threadIdx.x;           // 0..255
    const bool is_inj = (row0 >= 256);
    if (is_inj && (inject_w == nullptr || post_out == nullptr)) return;

    const half* base_w = is_inj ? (inject_w + static_cast<size_t>(row0 - 256) * 8192)
                                : (down_w + static_cast<size_t>(row0) * 8192);
    const float4* w0 = reinterpret_cast<const float4*>(base_w);
    const float4* w1 = reinterpret_cast<const float4*>(base_w + 8192);

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }
    #pragma unroll
    for (int k = tid; k < 1024; k += 256) {
        float4 wv0 = __ldcs(w0 + k);
        float4 wv1 = __ldcs(w1 + k);
        const half2* wh0 = reinterpret_cast<const half2*>(&wv0);
        const half2* wh1 = reinterpret_cast<const half2*>(&wv1);
        float2 w0f0 = __half22float2(wh0[0]), w0f1 = __half22float2(wh0[1]);
        float2 w0f2 = __half22float2(wh0[2]), w0f3 = __half22float2(wh0[3]);
        float2 w1f0 = __half22float2(wh1[0]), w1f1 = __half22float2(wh1[1]);
        float2 w1f2 = __half22float2(wh1[2]), w1f3 = __half22float2(wh1[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = reinterpret_cast<const float4*>(normed + static_cast<size_t>(m) * 8192)[k];
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                acc0[m] = fmaf(xf0.x, w0f0.x, fmaf(xf0.y, w0f0.y,
                          fmaf(xf1.x, w0f1.x, fmaf(xf1.y, w0f1.y,
                          fmaf(xf2.x, w0f2.x, fmaf(xf2.y, w0f2.y,
                          fmaf(xf3.x, w0f3.x, fmaf(xf3.y, w0f3.y, acc0[m]))))))));
                acc1[m] = fmaf(xf0.x, w1f0.x, fmaf(xf0.y, w1f0.y,
                          fmaf(xf1.x, w1f1.x, fmaf(xf1.y, w1f1.y,
                          fmaf(xf2.x, w1f2.x, fmaf(xf2.y, w1f2.y,
                          fmaf(xf3.x, w1f3.x, fmaf(xf3.y, w1f3.y, acc1[m]))))))));
            }
        }
    }
    __shared__ float smem[2][MAX_M][8];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float ws0 = warp_sum(acc0[m]);
            float ws1 = warp_sum(acc1[m]);
            if ((tid & 31) == 0) {
                smem[0][m][tid >> 5] = ws0;
                smem[1][m][tid >> 5] = ws1;
            }
        }
    }
    __syncthreads();
    if (tid < M * 2) {
        const int r_i = tid & 1;
        const int m = tid >> 1;
        float tot = smem[r_i][m][0] + smem[r_i][m][1] + smem[r_i][m][2] + smem[r_i][m][3]
                  + smem[r_i][m][4] + smem[r_i][m][5] + smem[r_i][m][6] + smem[r_i][m][7];
        if (!is_inj) lowrank_out[static_cast<size_t>(m) * 256 + row0 + r_i] = __float2half_rn(silu_f32(tot * 0.25f));
        else         post_out[static_cast<size_t>(m) * 4 + (row0 - 256) + r_i] = 2.0f * sigmoid_f32(tot * 0.25f);
    }
}

// Wave D3: Templated 4x MLP Multi-row (M=2..9) Fused HC Up [8192, 256] + Sigmoid + Stream-Collapse GEMV!
template <int MAX_M>
__global__ void hc_up_collapse_gemv_m_kernel(
    const half* __restrict__ normed,       // [M, 4, 2048]
    const half* __restrict__ lowrank,      // [M, 256]
    const half* __restrict__ up_w,         // [4, 2048, 256]
    half* __restrict__ mixed_out,          // [M, 2048]
    int M
) {
    __shared__ half s_low[MAX_M][256];
    for (int i = threadIdx.x; i < M * 256; i += blockDim.x) {
        s_low[i >> 8][i & 255] = lowrank[i];
    }
    __syncthreads();

    const int d = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (d >= 2048) return;
    const int lane = threadIdx.x & 31;

    float4 wv[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = static_cast<size_t>(h) * 2048 + d;
        wv[h] = __ldcs(reinterpret_cast<const float4*>(up_w + row_idx * 256) + lane);
    }

    float mixed[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) mixed[m] = 0.f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t row_idx = static_cast<size_t>(h) * 2048 + d;
        const half2* wh = reinterpret_cast<const half2*>(&wv[h]);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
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

// Wave D3: Templated Multi-SM M=2..9 MoE Router GEMV [256, 2048] -> exact FP32 logits (bit-identical to M=1!).
template <int MAX_M>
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
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int k = lane; k < 256; k += 32) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x_in + static_cast<size_t>(m) * 2048) + k);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                float a = acc[m];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[m] = a;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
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

template <int SPLITS = 1>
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

    float v = 0.0f;
    const size_t stride = static_cast<size_t>(M) * 256ULL;
    const size_t off = static_cast<size_t>(m) * 256ULL + tid;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        v += logits[static_cast<size_t>(s) * stride + off];
    }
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
    } else if (kind < 22) {
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[ih * 128 + d] = __float2half_rn(s_vec[d]);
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

    // Load 8 H32-rotated Q elements into registers for this lane (j=0..7 -> dim lane*8 + j, all in group g = lane>>2!)
    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_token_warp = [&](int kv_pos) {
        const int page_id = block_table[kv_pos >> 4];
        const int slot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        // 100% coalesced 128-byte warp load (1 uint32_t = 8 nibbles per lane, all sharing 1 group scale!)
        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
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
        const int n_sparse_toks = block_topk * 4;
        for (int idx = warp_id; idx < n_sparse_toks; idx += 8) {
            const int blk = sel_blocks[idx >> 2];
            if (blk < 0) continue;
            const int kv_pos = blk * 4 + (idx & 3);
            if (kv_pos < kv_len) attend_token_warp(kv_pos);
        }
        const int tail_start = (kv_len >> 2) << 2;
        for (int kv_pos = tail_start + warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_token_warp(kv_pos);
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
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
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

__global__ void __launch_bounds__(128, 6) hc_down_mma_m16_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ down_w,
    float* __restrict__ splits_f32,
    int M
);

__global__ void hc_down_splits8_silu_kernel(
    const float* __restrict__ splits_f32,
    half* __restrict__ lowrank_out,
    int M
);

__global__ void __launch_bounds__(32, 14) hc_up_collapse_mma_m16_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ lowrank,
    const half* __restrict__ up_w,
    half* __restrict__ mixed_out,
    int M
);

__global__ void __launch_bounds__(256, 3) hc_down_silu_mma_prefill_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ down_w,
    half* __restrict__ lowrank_out,
    int M
);

__global__ void __launch_bounds__(256, 3) hc_up_collapse_mma_prefill_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ lowrank,
    const half* __restrict__ up_w,
    half* __restrict__ mixed_out,
    int M
);

static inline void launch_dense_linear_f16_16f(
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
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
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
        CUBLAS_COMPUTE_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
}

__global__ void l2_prefetch_kernel(
    const uint4* __restrict__ p0, uint32_t n0,
    const uint4* __restrict__ p1, uint32_t n1,
    const uint4* __restrict__ p2, uint32_t n2,
    const uint4* __restrict__ p3, uint32_t n3,
    uint32_t* __restrict__ sink
) {
    const uint32_t total = n0 + n1 + n2 + n3;
    const uint32_t per_block = (total + gridDim.x - 1) / gridDim.x;
    const uint32_t b0 = blockIdx.x * per_block;
    const uint32_t b1 = (b0 + per_block < total) ? (b0 + per_block) : total;
    uint32_t acc = 0;
    for (uint32_t i = b0 + threadIdx.x; i < b1; i += blockDim.x) {
        const uint4* q;
        if (i < n0) q = p0 + i;
        else if (i < n0 + n1) q = p1 + (i - n0);
        else if (i < n0 + n1 + n2) q = p2 + (i - n0 - n1);
        else q = p3 + (i - n0 - n1 - n2);
        acc += __ldg(q).x;
    }
    // Keeps the loads alive; the condition is false for almost all data, and the value has no reader.
    if (acc == 0x9e3779b9u && threadIdx.x == 0) sink[0] = acc;
}

void launch_l2_prefetch(const L2Region* regions, int n_regions, uint32_t* sink, cudaStream_t stream) {
    const uint4* p[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t n[4] = {0, 0, 0, 0};
    size_t total = 0;
    int k = 0;
    for (int i = 0; i < n_regions && k < 4; ++i) {
        if (regions[i].ptr == nullptr || regions[i].bytes < 32) continue;
        // Whole 16-byte words inside the region.
        const uintptr_t a = (reinterpret_cast<uintptr_t>(regions[i].ptr) + 15u) & ~static_cast<uintptr_t>(15u);
        const uintptr_t e = (reinterpret_cast<uintptr_t>(regions[i].ptr) + regions[i].bytes) & ~static_cast<uintptr_t>(15u);
        if (e <= a) continue;
        p[k] = reinterpret_cast<const uint4*>(a);
        n[k] = static_cast<uint32_t>((e - a) >> 4);
        total += n[k];
        ++k;
    }
    if (total == 0) return;
    const int blocks = static_cast<int>(std::min<size_t>(128, std::max<size_t>(1, total / 2048)));   // 32 KiB or more for each block
    l2_prefetch_kernel<<<blocks, 128, 0, stream>>>(p[0], n[0], p[1], n[1], p[2], n[2], p[3], n[3], sink);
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
    cudaStream_t stream,
    const HcInjectFork* inj_fork
) {
    const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
    const bool fuse_inj = has_inj && !exl3_force_reference();
    bool par_inj = fuse_inj && inj_fork != nullptr && inj_fork->aux != nullptr && M <= 16;
    KPROF_BEGIN(kp_n, "hc.norm(+inj)", stream);
    hc_norm_f32_to_f16_kernel<<<M * 4, 256, 0, stream>>>(
        streams_f32, hc.hc_norm.ptr, scratch_normed,
        fuse_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
        fuse_inj ? reinterpret_cast<float*>(scratch_inj) : nullptr,
        M, 4, 2048, eps
    );
    if (fuse_inj) {
        if (par_inj) {
            // On an error the reduce kernel stays on the main stream.
            par_inj = (cudaEventRecord(inj_fork->fork_ev, stream) == cudaSuccess) &&
                      (cudaStreamWaitEvent(inj_fork->aux, inj_fork->fork_ev, 0) == cudaSuccess);
        }
        hc_inject_reduce4_kernel<<<(M * 4 + 255) / 256, 256, 0, par_inj ? inj_fork->aux : stream>>>(
            reinterpret_cast<const float*>(scratch_inj), post_out_f32, M
        );
        if (par_inj) cudaEventRecord(inj_fork->join_ev, inj_fork->aux);
    }
    KPROF_END(kp_n);
    if (M <= 16 && !exl3_force_reference()) {
        // Wave D4: Unified BM=16 Tensor-Core HC Down + Up-Collapse for M=1..16 (saturates 288 GB/s, bit-identical!)
        float* splits_f32 = reinterpret_cast<float*>(scratch_up);
        hc_down_mma_m16_kernel<<<dim3(16, 8), 128, 0, stream>>>(
            scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr), splits_f32, M
        );
        hc_down_splits8_silu_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(splits_f32, scratch_lowrank, M);
        hc_up_collapse_mma_m16_kernel<<<128, 32, 0, stream>>>(
            scratch_normed, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr), mixed_out_f16, M
        );
        if (par_inj) cudaStreamWaitEvent(stream, inj_fork->join_ev, 0);
        return;
    }

    if (!exl3_force_reference()) {
        // Wave P20: Hierarchical K=128 FP16-MMA -> FP32-Acc Fused HC Down + SiLU(x/4) (97.2 TFLOPS + FP32 accuracy!)
        static bool hc_prefill_carveout = false;
        if (!hc_prefill_carveout) {
            cudaFuncSetAttribute(hc_down_silu_mma_prefill_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(hc_up_collapse_mma_prefill_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            hc_prefill_carveout = true;
        }
        KPROF_BEGIN(kp_d, "hc.down_silu_mma", stream);
        hc_down_silu_mma_prefill_kernel<<<dim3(4, (M + 63) / 64), 256, 0, stream>>>(
            scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr), scratch_lowrank, M
        );
        KPROF_END(kp_d);
        KPROF_BEGIN(kp_u, "hc.up_collapse_mma", stream);
        hc_up_collapse_mma_prefill_kernel<<<dim3(32, (M + 63) / 64), 256, 0, stream>>>(
            scratch_normed, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr), mixed_out_f16, M
        );
        KPROF_END(kp_u);
    } else {
        launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr),
                                scratch_lowrank, M, 8192, 256, stream);
        hc_silu_div4_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_lowrank, M * 256);
        launch_dense_linear_f16(cublas, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr),
                                scratch_up, M, 256, 8192, stream);
        hc_collapse_mean_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_normed, scratch_up, mixed_out_f16, M, 2048);
        if (has_inj) {
            launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.block_inject.ptr),
                                    scratch_inj, M, 8192, 4, stream);
            hc_post_sigmoid2_kernel<<<(M * 4 + 255) / 256, 256, 0, stream>>>(scratch_inj, post_out_f32, M * 4);
        }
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
    const int n4 = M * (hidden_size >> 2);
    hc_apply_f32_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(streams_f32, branch_f16, post_f32, M, hc_count, hidden_size);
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
    } else if (M <= 5) {
        gdn_proj_ab_m_kernel<5><<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
    } else if (M <= 7) {
        gdn_proj_ab_m_kernel<7><<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
    } else if (M <= 9) {
        gdn_proj_ab_m_kernel<9><<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
    } else if (M <= 13) {
        gdn_proj_ab_m_kernel<13><<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
    } else {
        gdn_proj_ab_m_kernel<16><<<64, 128, 0, stream>>>(x_in, w_a, w_b, out_a, out_b, M);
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
    if (T <= 0) return;
    if (T <= 16) {
        launch_gdn_recurrence_commit_f32(
            conv_qkv, in_a, in_b, A_log_bf16, dt_bias_bf16, ssm_state_io, y_out, T, stream
        );
        return;
    }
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
    KProfScope kp_prep("qsa.prep_write_kv", stream);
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

// Lean KV-only write kernel for MTP KV cache refresh (skips dead 12.58 MB q_proj, q_norm, iq_norm!)
__global__ void qsa_kv_only_write_k4v4_kernel(
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const uint16_t* __restrict__ k_norm_bf16,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ block_table,
    int T,
    int pos_offset,
    int mod_cap,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;  // 0..1
    const int d = threadIdx.x;   // 0..255
    if (t >= T) return;
    const int rope_pos = pos_offset + t;
    const int store_pos = (mod_cap > 0) ? (rope_pos % mod_cap) : rope_pos;
    const int page_id = block_table[store_pos >> 4];
    const int slot = store_pos & 15;
    const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];
    float kv = __half2float(k_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
    float sq = warp_sum(kv * kv);
    if ((d & 31) == 0) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        s_red[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    s_vec[d] = kv * s_red[0] * (1.0f + bf16_bits_to_f32(k_norm_bf16[d]));
    __syncthreads();
    apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
    __syncthreads();
    quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
    __syncthreads();

    s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
    __syncthreads();
    quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
}

void launch_qsa_kv_only_write_k4v4(
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* k_norm_bf16,
    const uint16_t* ik_norm_bf16,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    int T,
    int pos_offset,
    float rope_theta,
    float eps,
    cudaStream_t stream,
    int mod_cap
) {
    qsa_kv_only_write_k4v4_kernel<<<dim3(T, 2), 256, 0, stream>>>(
        k_proj_in, v_proj_in, k_norm_bf16, k_pool_layer, v_pool_layer,
        block_table, T, pos_offset, mod_cap, rope_theta, eps
    );
    if (idx_qk_in != nullptr) {
        qsa_pool_index_keys_tail_kernel<<<1, 128, 0, stream>>>(
            idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io,
            block_table, T, pos_offset, rope_theta, eps
        );
    }
}

__global__ void __launch_bounds__(256, 2) qsa_indexer_score_tc_kernel(
    const half* __restrict__ idx_q,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int T,
    int pos_offset,
    int max_blocks
);

void launch_qsa_indexer_topk(
    const half* idx_q,
    const uint16_t* pk_pool_layer,
    const int32_t* block_table,
    float* scores_scratch,
    int32_t* sel_blocks_out,
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream,
    int score_kernel
) {
    const int max_blocks = (pos_offset + T + 3) >> 2;
    if (max_blocks <= 0) return;
    const bool use_tc = !exl3_force_reference() &&
                        (score_kernel == kIndexerScoreTc || (score_kernel == kIndexerScoreAuto && T >= 16));
    KPROF_BEGIN(kp_sc, use_tc ? "qsa.idx_score_tc" : "qsa.idx_score_scalar", stream);
    if (use_tc) {
        static bool idx_tc_carveout = false;
        if (!idx_tc_carveout) {
            cudaFuncSetAttribute(
                qsa_indexer_score_tc_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            );
            idx_tc_carveout = true;
        }
        dim3 grid((max_blocks + 63) / 64, (T + 63) / 64);
        qsa_indexer_score_tc_kernel<<<grid, 256, 0, stream>>>(
            idx_q, pk_pool_layer, block_table, scores_scratch, T, pos_offset, max_blocks
        );
    } else {
        dim3 block(32, 8);
        dim3 grid((max_blocks + 7) / 8, T);
        qsa_indexer_score_kernel<<<grid, block, 0, stream>>>(
            idx_q, pk_pool_layer, block_table, scores_scratch, T, pos_offset, max_blocks
        );
    }
    KPROF_END(kp_sc);
    KProfScope kp_sel("qsa.idx_select_topk", stream);
    qsa_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
        scores_scratch, sel_blocks_out, T, pos_offset, max_blocks, block_topk
    );
}

__global__ void qsa_indexer_select_topk_reference_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    int T,
    int pos_offset,
    int max_blocks,
    int block_topk
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int valid_blocks = (pos_offset + t + 1) >> 2;
    const float* sc = scores + static_cast<size_t>(t) * max_blocks;
    int32_t* out = sel_blocks + static_cast<size_t>(t) * block_topk;
    qsa_select_topk_bsearch_block(sc, out, valid_blocks, block_topk);
}

void launch_qsa_select_topk_only(
    const float* scores,
    int32_t* sel_blocks_out,
    int T,
    int pos_offset,
    int max_blocks,
    int block_topk,
    cudaStream_t stream,
    int variant
) {
    if (T <= 0 || max_blocks <= 0) return;
    if (variant == 0) {
        qsa_indexer_select_topk_kernel<<<T, 256, 0, stream>>>(
            scores, sel_blocks_out, T, pos_offset, max_blocks, block_topk
        );
    } else {
        qsa_indexer_select_topk_reference_kernel<<<T, 256, 0, stream>>>(
            scores, sel_blocks_out, T, pos_offset, max_blocks, block_topk
        );
    }
}

// High-speed GQA 8:1 Shared-KV Tiled QSA Prefill FlashAttention (1 block = 8 warps = all 8 Q heads per KV head!).
// Cooperatively dequantizes 8 KV tokens into 8 KiB shared half2 tiles -> 8x fewer KV global loads & dequants,
// 12x fewer block barriers, supports both dense (sel_blocks == nullptr) and sparse (pp16384+ indexer) modes!
__global__ void qsa_attn_k4v4_prefill_gqa8_kernel(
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
    const int kvh = blockIdx.y;        // 0..1
    const int warp_id = threadIdx.x >> 5;  // 0..7 -> Q head h = kvh*8 + warp_id
    const int lane = threadIdx.x & 31;     // 0..31
    if (t >= T) return;

    const int h = (kvh << 3) + warp_id;
    const int pos = pos_offset + t;
    const int kv_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    const half* q_ptr = q_in + (static_cast<size_t>(t) * 16 + h) * 256;
    float q_reg[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float qv = __half2float(q_ptr[(g << 5) + lane]) * scale;
        q_reg[g] = wht32_warp_norm(qv);
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ half s_k[8][256];
    __shared__ half s_v[8][256];
    __shared__ int s_valid[8];

    auto process_tile = [&](int my_kv_pos) {
        const int valid = (my_kv_pos >= 0 && my_kv_pos < kv_len) ? 1 : 0;
        if (lane == 0) s_valid[warp_id] = valid;
        if (valid) {
            const int page_id = block_table[my_kv_pos >> 4];
            const int slot = my_kv_pos & 15;
            const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
            const uint8_t* kp = k_pool + off;
            const uint8_t* vp = v_pool + off;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int d = (g << 5) + lane;
                const float k_sc = __half2float(reinterpret_cast<const half*>(kp)[g]);
                const uint8_t kb = kp[16 + (d >> 1)];
                const int kn = (d & 1) ? ((kb >> 4) & 0x0f) : (kb & 0x0f);
                s_k[warp_id][d] = __float2half_rn((static_cast<float>(kn) - 7.5f) * k_sc);

                const float v_sc = __half2float(reinterpret_cast<const half*>(vp)[g]);
                const uint8_t vb = vp[16 + (d >> 1)];
                const int vn = (d & 1) ? ((vb >> 4) & 0x0f) : (vb & 0x0f);
                s_v[warp_id][d] = __float2half_rn((static_cast<float>(vn) - 7.5f) * v_sc);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!s_valid[j]) continue;
            float dot = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                dot = fmaf(q_reg[g], __half2float(s_k[j][(g << 5) + lane]), dot);
            }
            const float score = warp_sum(dot);
            const float new_max = fmaxf(m_max, score);
            const float alpha = expf(m_max - new_max);
            const float p = expf(score - new_max);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                acc[g] = fmaf(acc[g], alpha, p * __half2float(s_v[j][(g << 5) + lane]));
            }
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int base = 0; base < kv_len; base += 8) {
            process_tile(base + warp_id);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
        for (int bi0 = 0; bi0 < block_topk; bi0 += 2) {
            const int bi = bi0 + (warp_id >> 2);
            const int sub4 = warp_id & 3;
            int kv_pos = -1;
            if (bi < block_topk) {
                const int blk = sb[bi];
                if (blk >= 0) kv_pos = blk * 4 + sub4;
            }
            process_tile(kv_pos);
        }
        const int tail_start = (kv_len >> 2) << 2;
        if (tail_start < kv_len) {
            process_tile(tail_start + warp_id);
        }
    }

    const half* g_ptr = gate_in + (static_cast<size_t>(t) * 16 + h) * 256;
    half* o_ptr = out_f16 + (static_cast<size_t>(t) * 16 + h) * 256;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int d = (g << 5) + lane;
        const float o = wht32_warp_norm(acc[g] * inv_l);
        const float gv = __half2float(g_ptr[d]);
        o_ptr[d] = __float2half_rn(o * sigmoid_f32(gv));
    }
}

// Ada sm_89 native FP16->FP32 Tensor Core MMA + FP16->FP16 (2x peak!) + ldmatrix + cp.async helpers
__device__ __forceinline__ void mma_m16n8k16_ops(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16_ops(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_shared_ops(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_shared_ops(
    uint32_t& r0, uint32_t& r1,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x2_trans_shared_ops(
    uint32_t& r0, uint32_t& r1,
    const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

// Wave S5: Batched sm_89 Tensor Core QSA Indexer Scoring (BM=64 queries x BN=64 PK blocks, K=128).
// Loads paged BF16 PK tile ONCE and reuses it across all 4 indexer heads x 64 queries (256x PK reuse!),
// exact FP32 MMA accumulation, ReLU sum over 4 heads * rsqrt(128), early-exits upper-triangular masked tiles.
__global__ void __launch_bounds__(256, 2) qsa_indexer_score_tc_kernel(
    const half* __restrict__ idx_q,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int T,
    int pos_offset,
    int max_blocks
) {
    const int b0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    if (b0 >= max_blocks || t0 >= T) return;

    const int t_last = min(t0 + 63, T - 1);
    const int max_valid_blocks = (pos_offset + t_last + 1) >> 2;

    if (b0 >= max_valid_blocks) {
        const int r_base = threadIdx.x >> 2;
        const int c_base = (threadIdx.x & 3) << 4;
        const int gt = t0 + r_base;
        if (gt < T) {
            float* out_row = scores + static_cast<size_t>(gt) * max_blocks + b0 + c_base;
            const int rem = max_blocks - (b0 + c_base);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < rem) out_row[j] = -1e30f;
            }
        }
        return;
    }

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int mw = warp_id >> 2;           // 0..1 -> 32 query rows
    const int nw = warp_id & 3;            // 0..3 -> 16 PK blocks
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7
    const int tid = lane & 3;              // 0..3
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 136;
    __shared__ half s_pk[64][K_STRIDE];    // 17.4 KiB
    __shared__ half s_q[64][K_STRIDE];     // 17.4 KiB (34.8 KiB total -> 2 blocks/SM on Ada!)

    const int load_r = threadIdx.x >> 2;       // 0..63
    const int load_c32 = (threadIdx.x & 3) << 5;  // 0, 32, 64, 96

    // 1. Cooperatively load PK[64, 128] ONCE from paged BF16 pool into FP16 shared tile
    const int gb_load = b0 + load_r;
    if (gb_load < max_blocks && gb_load < max_valid_blocks) {
        const int page_id = block_table[gb_load >> 2];
        const int blk_in_page = gb_load & 3;
        const uint4* pk_src = reinterpret_cast<const uint4*>(
            pk_pool_layer + (static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + load_c32
        );
        half2* pk_dst = reinterpret_cast<half2*>(&s_pk[load_r][load_c32]);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 raw = __ldg(pk_src + v);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float f0 = bf16_bits_to_f32(static_cast<uint16_t>(words[w] & 0xffffu));
                float f1 = bf16_bits_to_f32(static_cast<uint16_t>(words[w] >> 16));
                f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
                f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
                pk_dst[v * 4 + w] = __halves2half2(__float2half_rn(f0), __float2half_rn(f1));
            }
        }
    } else {
        float4* pk_dst = reinterpret_cast<float4*>(&s_pk[load_r][load_c32]);
        const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
        pk_dst[0] = z4; pk_dst[1] = z4; pk_dst[2] = z4; pk_dst[3] = z4;
    }

    float sum0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float sum1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int gt_load = t0 + load_r;

    // 2. Reuse loaded PK across all 4 indexer heads
    #pragma unroll
    for (int ih = 0; ih < 4; ++ih) {
        float4* q_dst = reinterpret_cast<float4*>(&s_q[load_r][load_c32]);
        if (gt_load < T) {
            const float4* q_src = reinterpret_cast<const float4*>(
                idx_q + (static_cast<size_t>(gt_load) * 4 + ih) * 128 + load_c32
            );
            q_dst[0] = __ldg(q_src + 0);
            q_dst[1] = __ldg(q_src + 1);
            q_dst[2] = __ldg(q_src + 2);
            q_dst[3] = __ldg(q_src + 3);
        } else {
            const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
            q_dst[0] = z4; q_dst[1] = z4; q_dst[2] = z4; q_dst[3] = z4;
        }
        __syncthreads();

        float dot0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        float dot1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        // A warp whose 32 query rows are all padding (row >= T) has no result to store: it skips the MMA loop.
        if (t0 + mw * 32 < T) {
            #pragma unroll
            for (int k_off = 0; k_off < 128; k_off += 16) {
                uint32_t b0r, b1r, b2r, b3r;
                ldmatrix_m8n8_x4_shared_ops(b0r, b1r, b2r, b3r, &s_pk[nw * 16 + ld_b_r][k_off + ld_b_c]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t a0r, a1r, a2r, a3r;
                    ldmatrix_m8n8_x4_shared_ops(a0r, a1r, a2r, a3r, &s_q[mw * 32 + mi * 16 + ld_a_r][k_off + ld_a_c]);
                    mma_m16n8k16_ops(dot0[mi][0], dot0[mi][1], dot0[mi][2], dot0[mi][3], a0r, a1r, a2r, a3r, b0r, b1r);
                    mma_m16n8k16_ops(dot1[mi][0], dot1[mi][1], dot1[mi][2], dot1[mi][3], a0r, a1r, a2r, a3r, b2r, b3r);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            sum0[mi][0] += fmaxf(dot0[mi][0], 0.0f);
            sum0[mi][1] += fmaxf(dot0[mi][1], 0.0f);
            sum0[mi][2] += fmaxf(dot0[mi][2], 0.0f);
            sum0[mi][3] += fmaxf(dot0[mi][3], 0.0f);
            sum1[mi][0] += fmaxf(dot1[mi][0], 0.0f);
            sum1[mi][1] += fmaxf(dot1[mi][1], 0.0f);
            sum1[mi][2] += fmaxf(dot1[mi][2], 0.0f);
            sum1[mi][3] += fmaxf(dot1[mi][3], 0.0f);
        }
        if (ih < 3) __syncthreads();
    }

    // 3. Scale by rsqrt(128) + causal mask + store
    const float inv_sqrt128 = rsqrtf(128.0f);
    const int c0 = b0 + nw * 16 + tid * 2;
    const int c1 = c0 + 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gt0 = t0 + mw * 32 + mi * 16 + gid;
        const int gt1 = gt0 + 8;
        if (gt0 < T) {
            const int vb0 = (pos_offset + gt0 + 1) >> 2;
            float* row0 = scores + static_cast<size_t>(gt0) * max_blocks;
            if (c0 < max_blocks)     row0[c0]     = (c0 < vb0)     ? (sum0[mi][0] * inv_sqrt128) : -1e30f;
            if (c0 + 1 < max_blocks) row0[c0 + 1] = (c0 + 1 < vb0) ? (sum0[mi][1] * inv_sqrt128) : -1e30f;
            if (c1 < max_blocks)     row0[c1]     = (c1 < vb0)     ? (sum1[mi][0] * inv_sqrt128) : -1e30f;
            if (c1 + 1 < max_blocks) row0[c1 + 1] = (c1 + 1 < vb0) ? (sum1[mi][1] * inv_sqrt128) : -1e30f;
        }
        if (gt1 < T) {
            const int vb1 = (pos_offset + gt1 + 1) >> 2;
            float* row1 = scores + static_cast<size_t>(gt1) * max_blocks;
            if (c0 < max_blocks)     row1[c0]     = (c0 < vb1)     ? (sum0[mi][2] * inv_sqrt128) : -1e30f;
            if (c0 + 1 < max_blocks) row1[c0 + 1] = (c0 + 1 < vb1) ? (sum0[mi][3] * inv_sqrt128) : -1e30f;
            if (c1 < max_blocks)     row1[c1]     = (c1 < vb1)     ? (sum1[mi][2] * inv_sqrt128) : -1e30f;
            if (c1 + 1 < max_blocks) row1[c1 + 1] = (c1 + 1 < vb1) ? (sum1[mi][3] * inv_sqrt128) : -1e30f;
        }
    }
}

__device__ __forceinline__ void cp_async_cg_16_ops(void* smem_dst, const void* gmem_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(addr), "l"(gmem_src)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit_ops() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait_ops() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// Wave D4: Unified BM=16 Split-K=8 Tensor-Core HC Down [M, 8192] @ [256, 8192]^T for M=1..16!
//   grid = dim3(16, 8) = 128 blocks, block = 128 (4 warps cooperate along K=64 per outer step!)
//   ~36 regs, 4.5 KiB smem -> saturates 288 GB/s GDDR6, 100% bit-identical M=1..16!
__global__ void __launch_bounds__(128, 6) hc_down_mma_m16_kernel(
    const half* __restrict__ normed,      // [M, 8192]
    const half* __restrict__ down_w,      // [256, 8192]
    float* __restrict__ splits_f32,       // [8, M, 256]
    int M
) {
    const int n0 = blockIdx.x * 16;       // 0..240
    const int split_id = blockIdx.y;      // 0..7
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 72;
    __shared__ half s_a[16][K_STRIDE];
    __shared__ half s_b[2][16][K_STRIDE];
    __shared__ float s_red[4][16][16];

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    const int k_start = split_id * 1024;
    const int k_end = k_start + 1024;
    const int r_ld = threadIdx.x >> 3;    // 0..15
    const int c8_ld = (threadIdx.x & 7) << 3;

    auto issue_b = [&](int stage, int k0) {
        cp_async_cg_16_ops(&s_b[stage][r_ld][c8_ld],
                           down_w + static_cast<size_t>(n0 + r_ld) * 8192 + k0 + c8_ld);
        cp_async_commit_ops();
    };

    issue_b(0, k_start);

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int cur = ((k0 - k_start) >> 6) & 1;
        float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < M) {
            av = *reinterpret_cast<const float4*>(normed + static_cast<size_t>(r_ld) * 8192 + k0 + c8_ld);
        }
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = av;

        if (k0 + 64 < k_end) {
            issue_b(cur ^ 1, k0 + 64);
            cp_async_wait_ops<1>();
        } else {
            cp_async_wait_ops<0>();
        }
        __syncthreads();

        const int koff = warp_id << 4;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_a_r][koff + ld_a_c]);
        ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_b[cur][ld_b_r][koff + ld_b_c]);
        mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        __syncthreads();
    }

    s_red[warp_id][gid][tid * 2 + 0]     = c0[0]; s_red[warp_id][gid][tid * 2 + 1]     = c0[1];
    s_red[warp_id][gid][tid * 2 + 8]     = c1[0]; s_red[warp_id][gid][tid * 2 + 9]     = c1[1];
    s_red[warp_id][gid + 8][tid * 2 + 0] = c0[2]; s_red[warp_id][gid + 8][tid * 2 + 1] = c0[3];
    s_red[warp_id][gid + 8][tid * 2 + 8] = c1[2]; s_red[warp_id][gid + 8][tid * 2 + 9] = c1[3];
    __syncthreads();

    const int m = threadIdx.x >> 3;       // 0..15
    const int cl = (threadIdx.x & 7) << 1; // 0,2,..,14
    if (m < M) {
        const size_t base = static_cast<size_t>(split_id) * static_cast<size_t>(M) * 256ULL + static_cast<size_t>(m) * 256ULL + n0;
        splits_f32[base + cl + 0] = s_red[0][m][cl + 0] + s_red[1][m][cl + 0] + s_red[2][m][cl + 0] + s_red[3][m][cl + 0];
        splits_f32[base + cl + 1] = s_red[0][m][cl + 1] + s_red[1][m][cl + 1] + s_red[2][m][cl + 1] + s_red[3][m][cl + 1];
    }
}

// Wave D8: Unified BM=16 Tensor-Core MoE Router GEMM [M, 2048] @ [256, 2048]^T -> [4, M, 256] FP32 splits!
// 2-stage cp.async.cg double-buffering, bit-identical FP32 logits between M=1 (Plain 1W) and M=2..16 (Verify)!
__global__ void __launch_bounds__(128, 6) moe_router_mma_m16_kernel(
    const half* __restrict__ x_in,        // [M, 2048]
    const half* __restrict__ router_w,    // [256, 2048]
    float* __restrict__ splits_f32,       // [4, M, 256]
    int M
) {
    const int n0 = blockIdx.x * 16;       // 0..240
    const int split_id = blockIdx.y;      // 0..3
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 72;
    __shared__ half s_a[16][K_STRIDE];
    __shared__ half s_b[2][16][K_STRIDE];
    __shared__ float s_red[4][16][16];

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    const int k_start = split_id * 512;
    const int k_end = k_start + 512;
    const int r_ld = threadIdx.x >> 3;
    const int c8_ld = (threadIdx.x & 7) << 3;

    auto issue_b = [&](int stage, int k0) {
        cp_async_cg_16_ops(&s_b[stage][r_ld][c8_ld],
                           router_w + static_cast<size_t>(n0 + r_ld) * 2048 + k0 + c8_ld);
        cp_async_commit_ops();
    };

    issue_b(0, k_start);

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int cur = ((k0 - k_start) >> 6) & 1;
        float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < M) {
            av = *reinterpret_cast<const float4*>(x_in + static_cast<size_t>(r_ld) * 2048 + k0 + c8_ld);
        }
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = av;

        if (k0 + 64 < k_end) {
            issue_b(cur ^ 1, k0 + 64);
            cp_async_wait_ops<1>();
        } else {
            cp_async_wait_ops<0>();
        }
        __syncthreads();

        const int koff = warp_id << 4;
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_a_r][koff + ld_a_c]);
        ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_b[cur][ld_b_r][koff + ld_b_c]);
        mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
        mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        __syncthreads();
    }

    s_red[warp_id][gid][tid * 2 + 0]     = c0[0]; s_red[warp_id][gid][tid * 2 + 1]     = c0[1];
    s_red[warp_id][gid][tid * 2 + 8]     = c1[0]; s_red[warp_id][gid][tid * 2 + 9]     = c1[1];
    s_red[warp_id][gid + 8][tid * 2 + 0] = c0[2]; s_red[warp_id][gid + 8][tid * 2 + 1] = c0[3];
    s_red[warp_id][gid + 8][tid * 2 + 8] = c1[2]; s_red[warp_id][gid + 8][tid * 2 + 9] = c1[3];
    __syncthreads();

    const int m = threadIdx.x >> 3;
    const int cl = (threadIdx.x & 7) << 1;
    if (m < M) {
        const size_t base = static_cast<size_t>(split_id) * static_cast<size_t>(M) * 256ULL + static_cast<size_t>(m) * 256ULL + n0;
        splits_f32[base + cl + 0] = s_red[0][m][cl + 0] + s_red[1][m][cl + 0] + s_red[2][m][cl + 0] + s_red[3][m][cl + 0];
        splits_f32[base + cl + 1] = s_red[0][m][cl + 1] + s_red[1][m][cl + 1] + s_red[2][m][cl + 1] + s_red[3][m][cl + 1];
    }
}

__global__ void hc_down_splits8_silu_kernel(
    const float* __restrict__ splits_f32,
    half* __restrict__ lowrank_out,
    int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = M * 256;
    if (idx >= n) return;
    const size_t stride = static_cast<size_t>(n);
    float sum = 0.f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) sum += splits_f32[static_cast<size_t>(s) * stride + idx];
    lowrank_out[idx] = __float2half_rn(silu_f32(sum * 0.25f));
}

// Wave D8: 1-Warp (128 blocks x 32 threads) Flattened 16-Step 2-Stage cp.async.cg BM=16 Fused TC HC Up + Collapse!
// Zero pipeline bubbles across all 4 HC streams, 6.75 KiB smem -> 14 blocks/SM, 0 spills!
__global__ void __launch_bounds__(32, 14) hc_up_collapse_mma_m16_kernel(
    const half* __restrict__ normed,      // [M, 4, 2048]
    const half* __restrict__ lowrank,     // [M, 256]
    const half* __restrict__ up_w,        // [4, 2048, 256]
    half* __restrict__ mixed_out,         // [M, 2048]
    int M
) {
    const int d0 = blockIdx.x * 16;       // 0..2032 (128 blocks)
    const int lane = threadIdx.x;         // 0..31 (single warp!)
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 72;
    __shared__ half s_a[16][K_STRIDE];
    __shared__ half s_b[2][16][K_STRIDE];

    float mix0[4] = {0.f, 0.f, 0.f, 0.f};
    float mix1[4] = {0.f, 0.f, 0.f, 0.f};
    float u0[4] = {0.f, 0.f, 0.f, 0.f};
    float u1[4] = {0.f, 0.f, 0.f, 0.f};
    const int col0 = d0 + tid * 2;
    const int col1 = col0 + 8;

    auto issue_b = [&](int stage, int step) {
        const int h = step >> 2;
        const int k0 = (step & 3) << 6;
        const half* up_h = up_w + static_cast<size_t>(h) * (2048ULL * 256ULL);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = lane + s * 32;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            cp_async_cg_16_ops(&s_b[stage][r][c8], up_h + static_cast<size_t>(d0 + r) * 256 + k0 + c8);
        }
        cp_async_commit_ops();
    };

    issue_b(0, 0);

    #pragma unroll 1
    for (int step = 0; step < 16; ++step) {
        const int cur = step & 1;
        const int h = step >> 2;
        const int k_idx = step & 3;
        const int k0 = k_idx << 6;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = lane + s * 32;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < M) av = *reinterpret_cast<const float4*>(lowrank + static_cast<size_t>(r) * 256 + k0 + c8);
            *reinterpret_cast<float4*>(&s_a[r][c8]) = av;
        }

        if (step + 1 < 16) {
            issue_b(cur ^ 1, step + 1);
            cp_async_wait_ops<1>();
        } else {
            cp_async_wait_ops<0>();
        }
        __syncwarp();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            const int koff = dk << 4;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_a_r][koff + ld_a_c]);
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_b[cur][ld_b_r][koff + ld_b_c]);
            mma_m16n8k16_ops(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b2, b3);
        }

        if (k_idx == 3) {
            if (gid < M) {
                const size_t base0 = (static_cast<size_t>(gid) * 4 + h) * 2048;
                const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(normed + base0 + col0));
                const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(normed + base0 + col1));
                mix0[0] = fmaf(sigmoid_f32(u0[0]), n0.x, mix0[0]);
                mix0[1] = fmaf(sigmoid_f32(u0[1]), n0.y, mix0[1]);
                mix1[0] = fmaf(sigmoid_f32(u1[0]), n1.x, mix1[0]);
                mix1[1] = fmaf(sigmoid_f32(u1[1]), n1.y, mix1[1]);
            }
            if (gid + 8 < M) {
                const size_t base1 = (static_cast<size_t>(gid + 8) * 4 + h) * 2048;
                const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(normed + base1 + col0));
                const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(normed + base1 + col1));
                mix0[2] = fmaf(sigmoid_f32(u0[2]), n0.x, mix0[2]);
                mix0[3] = fmaf(sigmoid_f32(u0[3]), n0.y, mix0[3]);
                mix1[2] = fmaf(sigmoid_f32(u1[2]), n1.x, mix1[2]);
                mix1[3] = fmaf(sigmoid_f32(u1[3]), n1.y, mix1[3]);
            }
            u0[0] = u0[1] = u0[2] = u0[3] = 0.f;
            u1[0] = u1[1] = u1[2] = u1[3] = 0.f;
        }
        __syncwarp();
    }

    if (gid < M) {
        *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gid) * 2048 + col0) =
            __halves2half2(__float2half_rn(mix0[0] * 0.25f), __float2half_rn(mix0[1] * 0.25f));
        *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gid) * 2048 + col1) =
            __halves2half2(__float2half_rn(mix1[0] * 0.25f), __float2half_rn(mix1[1] * 0.25f));
    }
    if (gid + 8 < M) {
        *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gid + 8) * 2048 + col0) =
            __halves2half2(__float2half_rn(mix0[2] * 0.25f), __float2half_rn(mix0[3] * 0.25f));
        *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gid + 8) * 2048 + col1) =
            __halves2half2(__float2half_rn(mix1[2] * 0.25f), __float2half_rn(mix1[3] * 0.25f));
    }
}

// Wave P20: BM=64 x BN=64 (256 threads) Hierarchical K=128 FP16-TC -> FP32-Acc Fused HC Down + SiLU(x * 0.25)!
// Full 97.2 TFLOPS Ada mma.f16 throughput, promotes to FP32 every K=128 (64x tighter than K=8192 FP16), 27 KiB smem -> 3 blocks/SM!
__global__ void __launch_bounds__(256, 3) hc_down_silu_mma_prefill_kernel(
    const half* __restrict__ normed,      // [M, 8192]
    const half* __restrict__ down_w,      // [256, 8192]
    half* __restrict__ lowrank_out,       // [M, 256]
    int M
) {
    const int n0 = blockIdx.x * 64;       // 0, 64, 128, 192
    const int m0 = blockIdx.y * 64;
    if (m0 >= M || n0 >= 256) return;

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int mw = warp_id >> 2;          // 0..1 -> 32 rows
    const int nw = warp_id & 3;           // 0..3 -> 16 cols
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 72;
    __shared__ half s_a[64][K_STRIDE];      // 9.0 KiB
    __shared__ half s_b[2][64][K_STRIDE];   // 18.0 KiB (27 KiB total -> 3 blocks/SM!)

    float acc0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float acc1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    uint32_t h0[2][2] = {{0u, 0u}, {0u, 0u}};
    uint32_t h1[2][2] = {{0u, 0u}, {0u, 0u}};

    const int r_lo = threadIdx.x >> 3;      // 0..31
    const int r_hi = r_lo + 32;             // 32..63
    const int c8 = (threadIdx.x & 7) << 3;  // 0..56

    auto issue_b = [&](int stage, int step) {
        const int k0 = step << 6;
        cp_async_cg_16_ops(&s_b[stage][r_lo][c8], down_w + static_cast<size_t>(n0 + r_lo) * 8192 + k0 + c8);
        cp_async_cg_16_ops(&s_b[stage][r_hi][c8], down_w + static_cast<size_t>(n0 + r_hi) * 8192 + k0 + c8);
        cp_async_commit_ops();
    };

    issue_b(0, 0);

    #pragma unroll 1
    for (int step = 0; step < 128; ++step) {
        const int cur = step & 1;
        const int k0 = step << 6;
        if (step + 1 < 128) issue_b(cur ^ 1, step + 1);

        float4 av0 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + r_lo < M) av0 = *reinterpret_cast<const float4*>(normed + static_cast<size_t>(m0 + r_lo) * 8192 + k0 + c8);
        *reinterpret_cast<float4*>(&s_a[r_lo][c8]) = av0;
        float4 av1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + r_hi < M) av1 = *reinterpret_cast<const float4*>(normed + static_cast<size_t>(m0 + r_hi) * 8192 + k0 + c8);
        *reinterpret_cast<float4*>(&s_a[r_hi][c8]) = av1;

        if (step + 1 < 128) cp_async_wait_ops<1>();
        else                cp_async_wait_ops<0>();
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            const int koff = dk << 4;
            uint32_t b0, b1, b2, b3;
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_b[cur][nw * 16 + ld_b_r][koff + ld_b_c]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[(mw * 32) + mi * 16 + ld_a_r][koff + ld_a_c]);
                mma_m16n8k16_f16_ops(h0[mi][0], h0[mi][1], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f16_ops(h1[mi][0], h1[mi][1], a0, a1, a2, a3, b2, b3);
            }
        }

        if (cur == 1) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const float2 f0a = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][0]));
                const float2 f0b = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][1]));
                const float2 f1a = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][0]));
                const float2 f1b = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][1]));
                acc0[mi][0] += f0a.x; acc0[mi][1] += f0a.y; acc0[mi][2] += f0b.x; acc0[mi][3] += f0b.y;
                acc1[mi][0] += f1a.x; acc1[mi][1] += f1a.y; acc1[mi][2] += f1b.x; acc1[mi][3] += f1b.y;
                h0[mi][0] = 0u; h0[mi][1] = 0u;
                h1[mi][0] = 0u; h1[mi][1] = 0u;
            }
        }
        __syncthreads();
    }

    const int col0 = n0 + nw * 16 + tid * 2;
    const int col1 = col0 + 8;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + mw * 32 + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        if (gm0 < M) {
            *reinterpret_cast<half2*>(lowrank_out + static_cast<size_t>(gm0) * 256 + col0) =
                __halves2half2(__float2half_rn(silu_f32(acc0[mi][0] * 0.25f)),
                               __float2half_rn(silu_f32(acc0[mi][1] * 0.25f)));
            *reinterpret_cast<half2*>(lowrank_out + static_cast<size_t>(gm0) * 256 + col1) =
                __halves2half2(__float2half_rn(silu_f32(acc1[mi][0] * 0.25f)),
                               __float2half_rn(silu_f32(acc1[mi][1] * 0.25f)));
        }
        if (gm1 < M) {
            *reinterpret_cast<half2*>(lowrank_out + static_cast<size_t>(gm1) * 256 + col0) =
                __halves2half2(__float2half_rn(silu_f32(acc0[mi][2] * 0.25f)),
                               __float2half_rn(silu_f32(acc0[mi][3] * 0.25f)));
            *reinterpret_cast<half2*>(lowrank_out + static_cast<size_t>(gm1) * 256 + col1) =
                __halves2half2(__float2half_rn(silu_f32(acc1[mi][2] * 0.25f)),
                               __float2half_rn(silu_f32(acc1[mi][3] * 0.25f)));
        }
    }
}

// Wave P10: High-Reuse BM=64 x BN=64 (256 threads) 2-Stage cp.async Fused FP32-TC HC Up + Sigmoid + Stream-Collapse!
// Halves up_w L2/DRAM traffic (16 M-blocks vs 32), hides DRAM stalls via cp.async double-buffering, 100% FP32 MMA exact!
__global__ void __launch_bounds__(256, 3) hc_down_silu_mma_prefill_kernel(
    const half* __restrict__ normed,
    const half* __restrict__ down_w,
    half* __restrict__ lowrank_out,
    int M
);

__global__ void __launch_bounds__(256, 3) hc_up_collapse_mma_prefill_kernel(
    const half* __restrict__ normed,      // [M, 4, 2048]
    const half* __restrict__ lowrank,     // [M, 256]
    const half* __restrict__ up_w,        // [4, 2048, 256]
    half* __restrict__ mixed_out,         // [M, 2048]
    int M
) {
    const int d0 = blockIdx.x * 64;       // 0..1984 (32 blocks -> 2048 cols)
    const int m0 = blockIdx.y * 64;       // 64 rows per block (2x weight reuse!)
    if (m0 >= M || d0 >= 2048) return;

    const int warp_id = threadIdx.x >> 5; // 0..7
    const int mw = warp_id >> 2;          // 0..1 -> owns 32 rows (0..31 or 32..63)
    const int nw = warp_id & 3;           // 0..3 -> owns 16 output cols
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    constexpr int K_STRIDE = 72;
    __shared__ half s_a[64][K_STRIDE];      // 9.0 KiB
    __shared__ half s_b[2][64][K_STRIDE];   // 18.0 KiB (27 KiB total -> 3 blocks/SM on 100 KiB Ada smem!)

    float mix0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float mix1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const int col0 = d0 + nw * 16 + tid * 2;
    const int col1 = col0 + 8;

    const int r_lo = threadIdx.x >> 3;      // 0..31
    const int r_hi = r_lo + 32;             // 32..63
    const int c8 = (threadIdx.x & 7) << 3;  // 0..56

    auto issue_b = [&](int stage, int step) {
        const int h = step >> 2;
        const int k0 = (step & 3) << 6;
        const half* up_h = up_w + static_cast<size_t>(h) * (2048ULL * 256ULL);
        cp_async_cg_16_ops(&s_b[stage][r_lo][c8], up_h + static_cast<size_t>(d0 + r_lo) * 256 + k0 + c8);
        cp_async_cg_16_ops(&s_b[stage][r_hi][c8], up_h + static_cast<size_t>(d0 + r_hi) * 256 + k0 + c8);
        cp_async_commit_ops();
    };

    float u0[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u1[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    issue_b(0, 0);

    #pragma unroll 1
    for (int step = 0; step < 16; ++step) {
        const int cur = step & 1;
        const int h = step >> 2;
        const int st = step & 3;
        const int k0 = st << 6;
        if (step + 1 < 16) issue_b(cur ^ 1, step + 1);

        float4 av0 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + r_lo < M) av0 = *reinterpret_cast<const float4*>(lowrank + static_cast<size_t>(m0 + r_lo) * 256 + k0 + c8);
        *reinterpret_cast<float4*>(&s_a[r_lo][c8]) = av0;
        float4 av1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + r_hi < M) av1 = *reinterpret_cast<const float4*>(lowrank + static_cast<size_t>(m0 + r_hi) * 256 + k0 + c8);
        *reinterpret_cast<float4*>(&s_a[r_hi][c8]) = av1;

        if (step + 1 < 16) cp_async_wait_ops<1>();
        else               cp_async_wait_ops<0>();
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            const int koff = dk << 4;
            uint32_t b0, b1, b2, b3;
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_b[cur][nw * 16 + ld_b_r][koff + ld_b_c]);
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[(mw * 32) + mi * 16 + ld_a_r][koff + ld_a_c]);
                mma_m16n8k16_ops(u0[mi][0], u0[mi][1], u0[mi][2], u0[mi][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_ops(u1[mi][0], u1[mi][1], u1[mi][2], u1[mi][3], a0, a1, a2, a3, b2, b3);
            }
        }

        if (st == 3) {
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int gm0 = m0 + mw * 32 + mi * 16 + gid;
                const int gm1 = gm0 + 8;
                if (gm0 < M) {
                    const size_t base0 = (static_cast<size_t>(gm0) * 4 + h) * 2048;
                    const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(normed + base0 + col0));
                    const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(normed + base0 + col1));
                    mix0[mi][0] = fmaf(sigmoid_f32(u0[mi][0]), n0.x, mix0[mi][0]);
                    mix0[mi][1] = fmaf(sigmoid_f32(u0[mi][1]), n0.y, mix0[mi][1]);
                    mix1[mi][0] = fmaf(sigmoid_f32(u1[mi][0]), n1.x, mix1[mi][0]);
                    mix1[mi][1] = fmaf(sigmoid_f32(u1[mi][1]), n1.y, mix1[mi][1]);
                }
                if (gm1 < M) {
                    const size_t base1 = (static_cast<size_t>(gm1) * 4 + h) * 2048;
                    const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(normed + base1 + col0));
                    const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(normed + base1 + col1));
                    mix0[mi][2] = fmaf(sigmoid_f32(u0[mi][2]), n0.x, mix0[mi][2]);
                    mix0[mi][3] = fmaf(sigmoid_f32(u0[mi][3]), n0.y, mix0[mi][3]);
                    mix1[mi][2] = fmaf(sigmoid_f32(u1[mi][2]), n1.x, mix1[mi][2]);
                    mix1[mi][3] = fmaf(sigmoid_f32(u1[mi][3]), n1.y, mix1[mi][3]);
                }
                u0[mi][0] = u0[mi][1] = u0[mi][2] = u0[mi][3] = 0.f;
                u1[mi][0] = u1[mi][1] = u1[mi][2] = u1[mi][3] = 0.f;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int gm0 = m0 + mw * 32 + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        if (gm0 < M) {
            *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gm0) * 2048 + col0) =
                __halves2half2(__float2half_rn(mix0[mi][0] * 0.25f), __float2half_rn(mix0[mi][1] * 0.25f));
            *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gm0) * 2048 + col1) =
                __halves2half2(__float2half_rn(mix1[mi][0] * 0.25f), __float2half_rn(mix1[mi][1] * 0.25f));
        }
        if (gm1 < M) {
            *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gm1) * 2048 + col0) =
                __halves2half2(__float2half_rn(mix0[mi][2] * 0.25f), __float2half_rn(mix0[mi][3] * 0.25f));
            *reinterpret_cast<half2*>(mixed_out + static_cast<size_t>(gm1) * 2048 + col1) =
                __halves2half2(__float2half_rn(mix1[mi][2] * 0.25f), __float2half_rn(mix1[mi][3] * 0.25f));
        }
    }
}

// Helper: unpack 16 bytes (uint4) = 32 signed 4-bit nibbles of k4v4 group g into row s_k[tk][g*32..+31] and col s_v[g*32..+31][tk]
__device__ __forceinline__ void dequant_k4v4_group32_to_smem(
    const uint8_t* __restrict__ kp,
    const uint8_t* __restrict__ vp,
    int g,
    int tk,
    half (&s_k)[16][264],
    half (&s_v)[256][24]
) {
    const float k_sc = __half2float(reinterpret_cast<const half*>(kp)[g]);
    const float v_sc = __half2float(reinterpret_cast<const half*>(vp)[g]);
    const uint4 k4 = *reinterpret_cast<const uint4*>(kp + 16 + (g << 4));
    const uint4 v4 = *reinterpret_cast<const uint4*>(vp + 16 + (g << 4));
    const uint32_t kw[4] = {k4.x, k4.y, k4.z, k4.w};
    const uint32_t vw[4] = {v4.x, v4.y, v4.z, v4.w};
    const int d_base = g << 5;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t wk = kw[wi];
        const uint32_t wv = vw[wi];
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int sh = bi << 3;
            const int d0 = d_base + (wi << 3) + (bi << 1);
            const float k0 = (static_cast<float>((wk >> sh) & 0x0fu) - 7.5f) * k_sc;
            const float k1 = (static_cast<float>((wk >> (sh + 4)) & 0x0fu) - 7.5f) * k_sc;
            *reinterpret_cast<half2*>(&s_k[tk][d0]) = __halves2half2(__float2half_rn(k0), __float2half_rn(k1));
            const float vv0 = (static_cast<float>((wv >> sh) & 0x0fu) - 7.5f) * v_sc;
            const float vv1 = (static_cast<float>((wv >> (sh + 4)) & 0x0fu) - 7.5f) * v_sc;
            s_v[d0][tk] = __float2half_rn(vv0);
            s_v[d0 + 1][tk] = __float2half_rn(vv1);
        }
    }
}

// Wave P10: 256-Thread (8-Warp) BQ=8 GQA 8:1 Dense QSA FlashAttention-2!
// 64 Q-rows/block (4 query pairs x 2 D-halves), 45 KiB union smem (2 blocks/SM on Ada!),
// 256-thread cooperative K/V dequant (16 nibbles/thread -> 2x fewer KV reads & 2x faster dequant!), 100% FP32 MMA exact!
__device__ __forceinline__ void dequant_k4_half16_to_smem(
    const uint8_t* __restrict__ kp,
    int g,
    int h16,
    int tk,
    half (&s_k)[16][264]
) {
    const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + g));
    const uint2 k2 = __ldg(reinterpret_cast<const uint2*>(kp + 16 + (g << 4) + (h16 << 3)));
    const uint32_t kw[2] = {k2.x, k2.y};
    const int d_base = (g << 5) + (h16 << 4);
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const uint32_t wk = kw[wi];
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int sh = bi << 3;
            const int d0 = d_base + (wi << 3) + (bi << 1);
            const float k0 = fmaf(static_cast<float>((wk >> sh) & 0x0fu), k_sc, -7.5f * k_sc);
            const float k1 = fmaf(static_cast<float>((wk >> (sh + 4)) & 0x0fu), k_sc, -7.5f * k_sc);
            *reinterpret_cast<half2*>(&s_k[tk][d0]) = __halves2half2(__float2half_rn(k0), __float2half_rn(k1));
        }
    }
}

__device__ __forceinline__ void dequant_v4_half16_to_smem(
    const uint8_t* __restrict__ vp,
    int g,
    int h16,
    int tk,
    half (&s_v)[256][24]
) {
    const float v_sc = __half2float(__ldg(reinterpret_cast<const half*>(vp) + g));
    const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(vp + 16 + (g << 4) + (h16 << 3)));
    const uint32_t vw[2] = {v2.x, v2.y};
    const int d_base = (g << 5) + (h16 << 4);
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const uint32_t wv = vw[wi];
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int sh = bi << 3;
            const int d0 = d_base + (wi << 3) + (bi << 1);
            s_v[d0][tk] = __float2half_rn(fmaf(static_cast<float>((wv >> sh) & 0x0fu), v_sc, -7.5f * v_sc));
            s_v[d0 + 1][tk] = __float2half_rn(fmaf(static_cast<float>((wv >> (sh + 4)) & 0x0fu), v_sc, -7.5f * v_sc));
        }
    }
}

__global__ void __launch_bounds__(256, 2) qsa_attn_k4v4_prefill_tc_dense_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    half* __restrict__ out_f16,
    int T,
    int pos_offset
) {
    const int t0 = blockIdx.x * 8;
    const int kvh = blockIdx.y;        // 0..1
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;         // 0..7 -> exact GQA head offset!
    const int tid = lane & 3;          // 0..3
    if (t0 >= T) return;

    const int mw = warp_id >> 1;       // 0..3 -> 4 query pairs
    const int dh = warp_id & 1;        // 0..1 -> D half (0..127 or 128..255)
    const int t_a = t0 + (mw << 1);
    const int t_b = t_a + 1;
    const int pos_a = (t_a < T) ? (pos_offset + t_a) : -1;
    const int pos_b = (t_b < T) ? (pos_offset + t_b) : -1;
    const int kv_len_max = pos_offset + min(t0 + 8, T);
    const float scale = rsqrtf(256.0f);

    __shared__ half s_q[64][264];      // 33.0 KiB
    __shared__ union {
        half  k[16][264];              //  8.25 KiB
        half  v[256][24];              // 12.00 KiB
        float s[4][2][32][8];          //  8.00 KiB (Wave P18 Split-K across dh=0/1, 0 extra smem!)
    } s_kv;                            // Total 45.0 KiB -> 2 blocks/SM on Ada!

    // 1. Load & H32-rotate all 64 Q-rows ONCE (8 warps x 8 rows each)
    for (int r = warp_id; r < 64; r += 8) {
        const int tok_r = t0 + (r >> 3);
        const int h_r = (kvh << 3) + (r & 7);
        const half* qp = (tok_r < T) ? (q_in + (static_cast<size_t>(tok_r) * 16 + h_r) * 256) : nullptr;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            const float qv = qp ? (__half2float(qp[d]) * scale) : 0.0f;
            s_q[r][d] = __float2half_rn(wht32_warp_norm(qv));
        }
    }
    __syncthreads();

    float m_a = -1e30f, l_a = 0.0f;
    float m_b = -1e30f, l_b = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        o[ni][0] = o[ni][1] = o[ni][2] = o[ni][3] = 0.0f;
    }

    const int load_tk = threadIdx.x >> 4;        // 0..15
    const int load_g  = (threadIdx.x >> 1) & 7;  // 0..7
    const int load_h  = threadIdx.x & 1;         // 0..1 (16 nibbles/thread!)
    const int r_a = (mw << 4) + gid;
    const int r_b = r_a + 8;
    const int d_half_base = dh << 7;

    // 2. Causal FlashAttention-2 loop over 16-token KV tiles
    for (int kv0 = 0; kv0 < kv_len_max; kv0 += 16) {
        const int kv_pos = kv0 + load_tk;
        size_t off = 0;
        const bool valid_kv = (kv_pos < kv_len_max);
        if (valid_kv) {
            const int page_id = block_table[kv_pos >> 4];
            const int slot = kv_pos & 15;
            off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
            dequant_k4_half16_to_smem(k_pool + off, load_g, load_h, load_tk, s_kv.k);
        } else {
            const int d0 = (load_g << 5) + (load_h << 4);
            #pragma unroll
            for (int j = 0; j < 16; j += 2) {
                *reinterpret_cast<half2*>(&s_kv.k[load_tk][d0 + j]) = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
            }
        }
        __syncthreads();

        // 2a. Q[16, 256] @ K[16, 256]^T -> Split-K across dh=0 (0..127) and dh=1 (128..255): 2x fewer MMAs!
        const int ld_a_r = lane & 15;
        const int ld_a_c = (lane >> 4) << 3;
        const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
        const int ld_b_c = (lane & 8) ? 8 : 0;
        const int q_base_r = (mw << 4) + ld_a_r;
        const int k_start = dh << 7;
        const int k_end = k_start + 128;
        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k_off = k_start; k_off < k_end; k_off += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_q[q_base_r][k_off + ld_a_c]);
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_kv.k[ld_b_r][k_off + ld_b_c]);
            mma_m16n8k16_ops(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
        *reinterpret_cast<float4*>(&s_kv.s[mw][dh][lane][0]) = make_float4(s0[0], s0[1], s0[2], s0[3]);
        *reinterpret_cast<float4*>(&s_kv.s[mw][dh][lane][4]) = make_float4(s1[0], s1[1], s1[2], s1[3]);
        __syncthreads();
        const float4 o0 = *reinterpret_cast<const float4*>(&s_kv.s[mw][dh ^ 1][lane][0]);
        const float4 o1 = *reinterpret_cast<const float4*>(&s_kv.s[mw][dh ^ 1][lane][4]);
        s0[0] += o0.x; s0[1] += o0.y; s0[2] += o0.z; s0[3] += o0.w;
        s1[0] += o1.x; s1[1] += o1.y; s1[2] += o1.z; s1[3] += o1.w;

        // 2b. Causal mask + exact expf online softmax (interior tiles skip causal branches completely!)
        float alpha_a, pa0, pa1, pa2, pa3;
        float alpha_b, pb0, pb1, pb2, pb3;
        if (kv0 + 15 <= pos_a && pos_b >= 0) {
            float mt_a = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 1));
            mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 2));
            const float nm_a = fmaxf(m_a, mt_a);
            alpha_a = expf(m_a - nm_a);
            pa0 = expf(s0[0] - nm_a);
            pa1 = expf(s0[1] - nm_a);
            pa2 = expf(s1[0] - nm_a);
            pa3 = expf(s1[1] - nm_a);
            float lt_a = (pa0 + pa1) + (pa2 + pa3);
            lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 1);
            lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 2);
            l_a = fmaf(l_a, alpha_a, lt_a);
            m_a = nm_a;

            float mt_b = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt_b = fmaxf(mt_b, __shfl_xor_sync(0xffffffffu, mt_b, 1));
            mt_b = fmaxf(mt_b, __shfl_xor_sync(0xffffffffu, mt_b, 2));
            const float nm_b = fmaxf(m_b, mt_b);
            alpha_b = expf(m_b - nm_b);
            pb0 = expf(s0[2] - nm_b);
            pb1 = expf(s0[3] - nm_b);
            pb2 = expf(s1[2] - nm_b);
            pb3 = expf(s1[3] - nm_b);
            float lt_b = (pb0 + pb1) + (pb2 + pb3);
            lt_b += __shfl_xor_sync(0xffffffffu, lt_b, 1);
            lt_b += __shfl_xor_sync(0xffffffffu, lt_b, 2);
            l_b = fmaf(l_b, alpha_b, lt_b);
            m_b = nm_b;
        } else {
            const int c0 = kv0 + (tid << 1);
            const int c1 = c0 + 1;
            const int c2 = c0 + 8;
            const int c3 = c0 + 9;

            const float sa0 = (c0 <= pos_a) ? s0[0] : -1e30f;
            const float sa1 = (c1 <= pos_a) ? s0[1] : -1e30f;
            const float sa2 = (c2 <= pos_a) ? s1[0] : -1e30f;
            const float sa3 = (c3 <= pos_a) ? s1[1] : -1e30f;
            float mt_a = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
            mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 1));
            mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 2));
            const float nm_a = fmaxf(m_a, mt_a);
            alpha_a = (nm_a > -1e20f) ? expf(m_a - nm_a) : 0.0f;
            pa0 = (c0 <= pos_a) ? expf(sa0 - nm_a) : 0.0f;
            pa1 = (c1 <= pos_a) ? expf(sa1 - nm_a) : 0.0f;
            pa2 = (c2 <= pos_a) ? expf(sa2 - nm_a) : 0.0f;
            pa3 = (c3 <= pos_a) ? expf(sa3 - nm_a) : 0.0f;
            float lt_a = (pa0 + pa1) + (pa2 + pa3);
            lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 1);
            lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 2);
            l_a = fmaf(l_a, alpha_a, lt_a);
            m_a = nm_a;

            const float sb0 = (c0 <= pos_b) ? s0[2] : -1e30f;
            const float sb1 = (c1 <= pos_b) ? s0[3] : -1e30f;
            const float sb2 = (c2 <= pos_b) ? s1[2] : -1e30f;
            const float sb3 = (c3 <= pos_b) ? s1[3] : -1e30f;
            float mt_b = fmaxf(fmaxf(sb0, sb1), fmaxf(sb2, sb3));
            mt_b = fmaxf(mt_b, __shfl_xor_sync(0xffffffffu, mt_b, 1));
            mt_b = fmaxf(mt_b, __shfl_xor_sync(0xffffffffu, mt_b, 2));
            const float nm_b = fmaxf(m_b, mt_b);
            alpha_b = (nm_b > -1e20f) ? expf(m_b - nm_b) : 0.0f;
            pb0 = (c0 <= pos_b) ? expf(sb0 - nm_b) : 0.0f;
            pb1 = (c1 <= pos_b) ? expf(sb1 - nm_b) : 0.0f;
            pb2 = (c2 <= pos_b) ? expf(sb2 - nm_b) : 0.0f;
            pb3 = (c3 <= pos_b) ? expf(sb3 - nm_b) : 0.0f;
            float lt_b = (pb0 + pb1) + (pb2 + pb3);
            lt_b += __shfl_xor_sync(0xffffffffu, lt_b, 1);
            lt_b += __shfl_xor_sync(0xffffffffu, lt_b, 2);
            l_b = fmaf(l_b, alpha_b, lt_b);
            m_b = nm_b;
        }

        __syncthreads();
        if (valid_kv) {
            dequant_v4_half16_to_smem(v_pool + off, load_g, load_h, load_tk, s_kv.v);
        } else {
            const int d0 = (load_g << 5) + (load_h << 4);
            #pragma unroll
            for (int j = 0; j < 16; ++j) s_kv.v[d0 + j][load_tk] = __float2half_rn(0.f);
        }
        __syncthreads();

        // 2c. P[16, 16] @ V[16, 128] via 16 mma.sync.m16n8k16 (bit-exact P->A register match!)
        const half2 hp0 = __halves2half2(__float2half_rn(pa0), __float2half_rn(pa1));
        const half2 hp1 = __halves2half2(__float2half_rn(pb0), __float2half_rn(pb1));
        const half2 hp2 = __halves2half2(__float2half_rn(pa2), __float2half_rn(pa3));
        const half2 hp3 = __halves2half2(__float2half_rn(pb2), __float2half_rn(pb3));
        const uint32_t rp0 = *reinterpret_cast<const uint32_t*>(&hp0);
        const uint32_t rp1 = *reinterpret_cast<const uint32_t*>(&hp1);
        const uint32_t rp2 = *reinterpret_cast<const uint32_t*>(&hp2);
        const uint32_t rp3 = *reinterpret_cast<const uint32_t*>(&hp3);

        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o[ni][0] *= alpha_a; o[ni][1] *= alpha_a;
            o[ni][2] *= alpha_b; o[ni][3] *= alpha_b;
            const int d_col = d_half_base + (ni << 3) + gid;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_kv.v[d_col][tid * 2]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_kv.v[d_col][tid * 2 + 8]);
            mma_m16n8k16_ops(o[ni][0], o[ni][1], o[ni][2], o[ni][3], rp0, rp1, rp2, rp3, vb0, vb1);
        }
        __syncthreads();
    }

    // 3. Epilogue: normalize O into dead s_q -> inverse H32 + sigmoid gate -> write out_f16
    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    const float inv_lb = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const int col = d_half_base + (ni << 3) + (tid << 1);
        *reinterpret_cast<half2*>(&s_q[r_a][col]) =
            __halves2half2(__float2half_rn(o[ni][0] * inv_la), __float2half_rn(o[ni][1] * inv_la));
        *reinterpret_cast<half2*>(&s_q[r_b][col]) =
            __halves2half2(__float2half_rn(o[ni][2] * inv_lb), __float2half_rn(o[ni][3] * inv_lb));
    }
    __syncthreads();

    for (int r = warp_id; r < 64; r += 8) {
        const int tok_r = t0 + (r >> 3);
        if (tok_r >= T) continue;
        const int h_r = (kvh << 3) + (r & 7);
        const half* gp = gate_in + (static_cast<size_t>(tok_r) * 16 + h_r) * 256;
        half* op = out_f16 + (static_cast<size_t>(tok_r) * 16 + h_r) * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            const float ov = wht32_warp_norm(__half2float(s_q[r][d]));
            op[d] = __float2half_rn(ov * sigmoid_f32(__half2float(gp[d])));
        }
    }
}

// Wave S5: 128-Thread (4-Warp Split-D) BN=32 Sparse QSA FlashAttention-2 with Reused s_kv + ldmatrix.x2.trans!
// - 4 warps split D=256 (64 dims/warp): 4x fewer Q@K^T MMAs/warp, 2x fewer P@V MMAs/warp, only 16 live accum floats/thread!
// - Coalesced 4-threads/KV-token dequant into reused s_u.kv[32][264] (zero scalar s_v transpose, hardware ldmatrix.x2.trans)!
// - 21.25 KiB smem -> 4 blocks/SM (16 warps/SM) on Ada sm_89! Exact per-query Top-512 sparse attention.
__device__ __forceinline__ void dequant_k4v4_pair64_rowmajor(
    const uint8_t* __restrict__ ptr,
    int g_pair,
    int tk,
    half (&s_kv)[32][264]
) {
    const half2 sc2 = __ldg(reinterpret_cast<const half2*>(ptr) + g_pair);
    const float2 scf = __half22float2(sc2);
    const float sc[2] = {scf.x, scf.y};
    const uint4* qptr = reinterpret_cast<const uint4*>(ptr + 16) + (g_pair << 1);
    #pragma unroll
    for (int dg = 0; dg < 2; ++dg) {
        const uint4 q4 = __ldg(qptr + dg);
        const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
        const float s = sc[dg];
        const float bias = -7.5f * s;
        const int d_base = ((g_pair << 1) + dg) << 5;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t w = qw[wi];
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const int sh = bi << 3;
                const int d0 = d_base + (wi << 3) + (bi << 1);
                const float v0 = fmaf(static_cast<float>((w >> sh) & 0x0fu), s, bias);
                const float v1 = fmaf(static_cast<float>((w >> (sh + 4)) & 0x0fu), s, bias);
                *reinterpret_cast<half2*>(&s_kv[tk][d0]) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4) qsa_attn_k4v4_prefill_tc_sparse_v2_kernel(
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
    const int kvh = blockIdx.y;            // 0..1
    const int warp_id = threadIdx.x >> 5;  // 0..3 -> 64 dims each
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7 -> exact GQA head offset
    const int tid = lane & 3;              // 0..3
    if (t >= T) return;

    const int pos = pos_offset + t;
    const int kv_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    __shared__ half s_q[8][264];           // 4.224 KiB
    __shared__ union {
        half  kv[32][264];                 // 16.896 KiB (holds K, then overwritten with V)
        float score[4][32][8];             //  4.096 KiB (4-warp Split-D reduction)
    } s_u;                                 // 21.25 KiB total -> 4 blocks/SM on Ada!
    __shared__ int s_valid[32];

    for (int r = warp_id; r < 8; r += 4) {
        const int h_r = (kvh << 3) + r;
        const half* qp = q_in + (static_cast<size_t>(t) * 16 + h_r) * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            s_q[r][d] = __float2half_rn(wht32_warp_norm(__half2float(qp[d]) * scale));
        }
    }
    __syncthreads();

    float m_a = -1e30f, l_a = 0.0f;
    float o[8][2];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) { o[ni][0] = 0.0f; o[ni][1] = 0.0f; }

    const int tk = threadIdx.x >> 2;       // 0..31
    const int g_pair = threadIdx.x & 3;    // 0..3 (each thread owns 64 dims)
    const int d_warp_base = warp_id << 6;  // 0, 64, 128, 192
    const int ld_q_r = lane & 7;
    const int ld_q_c = (lane & 8) ? 8 : 0;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;
    const int ld_v_r = lane & 15;

    auto attend_tile32 = [&](int kv_pos) {
        const int valid = (kv_pos >= 0 && kv_pos < kv_len) ? 1 : 0;
        if (g_pair == 0) s_valid[tk] = valid;
        size_t off = 0;
        if (valid) {
            const int page_id = block_table[kv_pos >> 4];
            const int slot = kv_pos & 15;
            off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
            dequant_k4v4_pair64_rowmajor(k_pool + off, g_pair, tk, s_u.kv);
        } else {
            float4* dst = reinterpret_cast<float4*>(&s_u.kv[tk][g_pair << 6]);
            const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = z4;
        }
        __syncthreads();

        // 1. Split-D Q[8, 64] @ K[32, 64]^T per warp (16 MMAs total per warp!)
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
        #pragma unroll
        for (int dk = 0; dk < 64; dk += 16) {
            const int k_off = d_warp_base + dk;
            uint32_t a0, a2;
            ldmatrix_m8n8_x2_shared_ops(a0, a2, &s_q[ld_q_r][k_off + ld_q_c]);
            uint32_t b0, b1, b2, b3;
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_u.kv[ld_b_r][k_off + ld_b_c]);
            float d2 = 0.f, d3 = 0.f;
            mma_m16n8k16_ops(s0, s1, d2, d3, a0, 0u, a2, 0u, b0, b1);
            mma_m16n8k16_ops(s2, s3, d2, d3, a0, 0u, a2, 0u, b2, b3);
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_u.kv[16 + ld_b_r][k_off + ld_b_c]);
            mma_m16n8k16_ops(s4, s5, d2, d3, a0, 0u, a2, 0u, b0, b1);
            mma_m16n8k16_ops(s6, s7, d2, d3, a0, 0u, a2, 0u, b2, b3);
        }
        __syncthreads();

        // 2. Reduce 4 Split-D warps via union s_u.score (0 extra smem!)
        *reinterpret_cast<float4*>(&s_u.score[warp_id][lane][0]) = make_float4(s0, s1, s2, s3);
        *reinterpret_cast<float4*>(&s_u.score[warp_id][lane][4]) = make_float4(s4, s5, s6, s7);
        __syncthreads();

        float4 sum_lo = *reinterpret_cast<const float4*>(&s_u.score[0][lane][0]);
        float4 sum_hi = *reinterpret_cast<const float4*>(&s_u.score[0][lane][4]);
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            const float4 lo = *reinterpret_cast<const float4*>(&s_u.score[w][lane][0]);
            const float4 hi = *reinterpret_cast<const float4*>(&s_u.score[w][lane][4]);
            sum_lo.x += lo.x; sum_lo.y += lo.y; sum_lo.z += lo.z; sum_lo.w += lo.w;
            sum_hi.x += hi.x; sum_hi.y += hi.y; sum_hi.z += hi.z; sum_hi.w += hi.w;
        }
        __syncthreads();

        // 3. Dequant V into reused s_u.kv while scores live in registers
        if (valid) {
            dequant_k4v4_pair64_rowmajor(v_pool + off, g_pair, tk, s_u.kv);
        } else {
            float4* dst = reinterpret_cast<float4*>(&s_u.kv[tk][g_pair << 6]);
            const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int j = 0; j < 8; ++j) dst[j] = z4;
        }

        // 4. Online softmax over all 32 KV tokens (exact FP32 expf!)
        const int c = tid << 1;
        const int v0 = s_valid[c];
        const int v1 = s_valid[c + 1];
        const int v2 = s_valid[c + 8];
        const int v3 = s_valid[c + 9];
        const int v4 = s_valid[c + 16];
        const int v5 = s_valid[c + 17];
        const int v6 = s_valid[c + 24];
        const int v7 = s_valid[c + 25];

        const float sa0 = v0 ? sum_lo.x : -1e30f;
        const float sa1 = v1 ? sum_lo.y : -1e30f;
        const float sa2 = v2 ? sum_lo.z : -1e30f;
        const float sa3 = v3 ? sum_lo.w : -1e30f;
        const float sa4 = v4 ? sum_hi.x : -1e30f;
        const float sa5 = v5 ? sum_hi.y : -1e30f;
        const float sa6 = v6 ? sum_hi.z : -1e30f;
        const float sa7 = v7 ? sum_hi.w : -1e30f;

        float mt_a = fmaxf(fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3)),
                           fmaxf(fmaxf(sa4, sa5), fmaxf(sa6, sa7)));
        mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 1));
        mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 2));
        const float nm_a = fmaxf(m_a, mt_a);
        const float alpha_a = (nm_a > -1e20f) ? expf(m_a - nm_a) : 0.0f;

        const float pa0 = v0 ? expf(sa0 - nm_a) : 0.0f;
        const float pa1 = v1 ? expf(sa1 - nm_a) : 0.0f;
        const float pa2 = v2 ? expf(sa2 - nm_a) : 0.0f;
        const float pa3 = v3 ? expf(sa3 - nm_a) : 0.0f;
        const float pa4 = v4 ? expf(sa4 - nm_a) : 0.0f;
        const float pa5 = v5 ? expf(sa5 - nm_a) : 0.0f;
        const float pa6 = v6 ? expf(sa6 - nm_a) : 0.0f;
        const float pa7 = v7 ? expf(sa7 - nm_a) : 0.0f;

        float lt_a = ((pa0 + pa1) + (pa2 + pa3)) + ((pa4 + pa5) + (pa6 + pa7));
        lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 1);
        lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 2);
        l_a = fmaf(l_a, alpha_a, lt_a);
        m_a = nm_a;

        const half2 hp0 = __halves2half2(__float2half_rn(pa0), __float2half_rn(pa1));
        const half2 hp2 = __halves2half2(__float2half_rn(pa2), __float2half_rn(pa3));
        const half2 hp4 = __halves2half2(__float2half_rn(pa4), __float2half_rn(pa5));
        const half2 hp6 = __halves2half2(__float2half_rn(pa6), __float2half_rn(pa7));
        const uint32_t rp0 = *reinterpret_cast<const uint32_t*>(&hp0);
        const uint32_t rp2 = *reinterpret_cast<const uint32_t*>(&hp2);
        const uint32_t rp4 = *reinterpret_cast<const uint32_t*>(&hp4);
        const uint32_t rp6 = *reinterpret_cast<const uint32_t*>(&hp6);
        __syncthreads();  // V tile ready in s_u.kv!

        // 5. P[8, 32] @ V[32, 64] via hardware ldmatrix.x2.trans (zero scalar transpose!)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            o[ni][0] *= alpha_a;
            o[ni][1] *= alpha_a;
            const int d_col = d_warp_base + (ni << 3);
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_m8n8_x2_trans_shared_ops(vb0, vb1, &s_u.kv[ld_v_r][d_col]);
            ldmatrix_m8n8_x2_trans_shared_ops(vb2, vb3, &s_u.kv[16 + ld_v_r][d_col]);
            float d2 = 0.f, d3 = 0.f;
            mma_m16n8k16_ops(o[ni][0], o[ni][1], d2, d3, rp0, 0u, rp2, 0u, vb0, vb1);
            mma_m16n8k16_ops(o[ni][0], o[ni][1], d2, d3, rp4, 0u, rp6, 0u, vb2, vb3);
        }
        __syncthreads();
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int kv0 = 0; kv0 < kv_len; kv0 += 32) {
            attend_tile32(kv0 + tk);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
        for (int bi0 = 0; bi0 < block_topk; bi0 += 8) {
            const int bi = bi0 + (tk >> 2);
            const int sub4 = tk & 3;
            int kp = -1;
            if (bi < block_topk) {
                const int blk = sb[bi];
                if (blk >= 0) kp = blk * 4 + sub4;
            }
            attend_tile32(kp);
        }
        const int tail_start = (kv_len >> 2) << 2;
        if (tail_start < kv_len) {
            attend_tile32(tail_start + tk);
        }
    }

    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int col = d_warp_base + (ni << 3) + (tid << 1);
        *reinterpret_cast<half2*>(&s_q[gid][col]) =
            __halves2half2(__float2half_rn(o[ni][0] * inv_la), __float2half_rn(o[ni][1] * inv_la));
    }
    __syncthreads();

    for (int r = warp_id; r < 8; r += 4) {
        const int h_r = (kvh << 3) + r;
        const half* gp = gate_in + (static_cast<size_t>(t) * 16 + h_r) * 256;
        half* op = out_f16 + (static_cast<size_t>(t) * 16 + h_r) * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            const float ov = wht32_warp_norm(__half2float(s_q[r][d]));
            op[d] = __float2half_rn(ov * sigmoid_f32(__half2float(gp[d])));
        }
    }
}

// Wave P2 Tensor-Core (mma.sync.m16n8k16) GQA 8:1 Sparse QSA FlashAttention-2 (for pp16384+ sparse budget)!
// 1 block = 64 threads (2 warps: D=0..127 and D=128..255) per (query token t, KV head kvh), 8 GQA heads in M=0..7!
__global__ void qsa_attn_k4v4_prefill_tc_sparse_kernel(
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
    const int kvh = blockIdx.y;        // 0..1
    const int warp_id = threadIdx.x >> 5;  // 0..1 -> D half (0..127 or 128..255)
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;         // 0..7 -> exact GQA head offset!
    const int tid = lane & 3;
    if (t >= T) return;

    const int pos = pos_offset + t;
    const int kv_len = pos + 1;
    const float scale = rsqrtf(256.0f);

    __shared__ half s_q[8][264];
    __shared__ half s_k[16][264];
    __shared__ half s_v[256][24];
    __shared__ int s_valid[16];

    for (int r = warp_id; r < 8; r += 2) {
        const int h_r = (kvh << 3) + r;
        const half* qp = q_in + (static_cast<size_t>(t) * 16 + h_r) * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            s_q[r][d] = __float2half_rn(wht32_warp_norm(__half2float(qp[d]) * scale));
        }
    }
    __syncthreads();

    float m_a = -1e30f, l_a = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) o[ni][0] = o[ni][1] = o[ni][2] = o[ni][3] = 0.0f;

    const int d_half_base = warp_id << 7;
    auto attend_tile16 = [&](const int* kv_pos_arr_2) {
        // 64 threads = 16 KV tokens x 4 pairs of groups (each thread handles 2 groups of 32!)
        const int tk = threadIdx.x >> 2;  // 0..15
        const int g_pair = threadIdx.x & 3;
        const int kv_pos = kv_pos_arr_2[0];
        const int valid = (kv_pos >= 0 && kv_pos < kv_len) ? 1 : 0;
        if (g_pair == 0) s_valid[tk] = valid;
        if (valid) {
            const int page_id = block_table[kv_pos >> 4];
            const int slot = kv_pos & 15;
            const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
            dequant_k4v4_group32_to_smem(k_pool + off, v_pool + off, g_pair * 2 + 0, tk, s_k, s_v);
            dequant_k4v4_group32_to_smem(k_pool + off, v_pool + off, g_pair * 2 + 1, tk, s_k, s_v);
        } else {
            #pragma unroll
            for (int dg = 0; dg < 2; ++dg) {
                const int d0 = (g_pair * 2 + dg) << 5;
                #pragma unroll
                for (int j = 0; j < 32; j += 2) {
                    *reinterpret_cast<half2*>(&s_k[tk][d0 + j]) = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
                    s_v[d0 + j][tk] = __float2half_rn(0.f);
                    s_v[d0 + j + 1][tk] = __float2half_rn(0.f);
                }
            }
        }
        __syncthreads();

        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k_off = 0; k_off < 256; k_off += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid * 2 + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[gid][k_off + tid * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[gid][k_off + tid * 2 + 8]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][k_off + tid * 2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&s_k[gid + 8][k_off + tid * 2 + 8]);
            mma_m16n8k16_ops(s0[0], s0[1], s0[2], s0[3], a0, 0u, a2, 0u, b0, b1);
            mma_m16n8k16_ops(s1[0], s1[1], s1[2], s1[3], a0, 0u, a2, 0u, b2, b3);
        }

        const int v0 = s_valid[tid * 2];
        const int v1 = s_valid[tid * 2 + 1];
        const int v2 = s_valid[tid * 2 + 8];
        const int v3 = s_valid[tid * 2 + 9];
        const float sa0 = v0 ? s0[0] : -1e30f;
        const float sa1 = v1 ? s0[1] : -1e30f;
        const float sa2 = v2 ? s1[0] : -1e30f;
        const float sa3 = v3 ? s1[1] : -1e30f;
        float mt_a = fmaxf(fmaxf(sa0, sa1), fmaxf(sa2, sa3));
        mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 1));
        mt_a = fmaxf(mt_a, __shfl_xor_sync(0xffffffffu, mt_a, 2));
        const float nm_a = fmaxf(m_a, mt_a);
        const float alpha_a = (nm_a > -1e20f) ? expf(m_a - nm_a) : 0.0f;
        const float pa0 = v0 ? expf(sa0 - nm_a) : 0.0f;
        const float pa1 = v1 ? expf(sa1 - nm_a) : 0.0f;
        const float pa2 = v2 ? expf(sa2 - nm_a) : 0.0f;
        const float pa3 = v3 ? expf(sa3 - nm_a) : 0.0f;
        float lt_a = pa0 + pa1 + pa2 + pa3;
        lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 1);
        lt_a += __shfl_xor_sync(0xffffffffu, lt_a, 2);
        l_a = fmaf(l_a, alpha_a, lt_a);
        m_a = nm_a;

        const half2 hp0 = __halves2half2(__float2half_rn(pa0), __float2half_rn(pa1));
        const half2 hp2 = __halves2half2(__float2half_rn(pa2), __float2half_rn(pa3));
        const uint32_t rp0 = *reinterpret_cast<const uint32_t*>(&hp0);
        const uint32_t rp2 = *reinterpret_cast<const uint32_t*>(&hp2);

        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            o[ni][0] *= alpha_a; o[ni][1] *= alpha_a;
            const int d_col = d_half_base + (ni << 3) + gid;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&s_v[d_col][tid * 2]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&s_v[d_col][tid * 2 + 8]);
            mma_m16n8k16_ops(o[ni][0], o[ni][1], o[ni][2], o[ni][3], rp0, 0u, rp2, 0u, vb0, vb1);
        }
        __syncthreads();
    };

    const int tk = threadIdx.x >> 2;
    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int kv0 = 0; kv0 < kv_len; kv0 += 16) {
            int kp = kv0 + tk;
            attend_tile16(&kp);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
        for (int bi0 = 0; bi0 < block_topk; bi0 += 4) {
            const int bi = bi0 + (tk >> 2);
            const int sub4 = tk & 3;
            int kp = -1;
            if (bi < block_topk) {
                const int blk = sb[bi];
                if (blk >= 0) kp = blk * 4 + sub4;
            }
            attend_tile16(&kp);
        }
        const int tail_start = (kv_len >> 2) << 2;
        if (tail_start < kv_len) {
            int kp = tail_start + tk;
            attend_tile16(&kp);
        }
    }

    const float inv_la = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        const int col = d_half_base + (ni << 3) + (tid << 1);
        *reinterpret_cast<half2*>(&s_q[gid][col]) =
            __halves2half2(__float2half_rn(o[ni][0] * inv_la), __float2half_rn(o[ni][1] * inv_la));
    }
    __syncthreads();

    for (int r = warp_id; r < 8; r += 2) {
        const int h_r = (kvh << 3) + r;
        const half* gp = gate_in + (static_cast<size_t>(t) * 16 + h_r) * 256;
        half* op = out_f16 + (static_cast<size_t>(t) * 16 + h_r) * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int d = (g << 5) + lane;
            const float ov = wht32_warp_norm(__half2float(s_q[r][d]));
            op[d] = __float2half_rn(ov * sigmoid_f32(__half2float(gp[d])));
        }
    }
}

__global__ void qsa_attn_k4v4_paged_valpos_dense_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    half* __restrict__ out_f16,
    int T,
    int pos_offset
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T) return;
    const int kv_len = pos_offset + t + 1;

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

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = warp_id; kv_pos < kv_len; kv_pos += 8) {
        const int page_id = block_table[kv_pos >> 4];
        const int slot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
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
    if (T >= 16 && !exl3_force_reference()) {
        const bool any_sparse = (sel_blocks != nullptr) && ((pos_offset + T) > block_topk * 4);
        KProfScope kp_at(any_sparse ? "qsa.attn_sparse_v2" : "qsa.attn_dense_tc", stream);
        if (!any_sparse) {
            static bool qsa_dense_carveout = false;
            if (!qsa_dense_carveout) {
                cudaFuncSetAttribute(qsa_attn_k4v4_prefill_tc_dense_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                qsa_dense_carveout = true;
            }
            dim3 grid((T + 7) / 8, 2);
            qsa_attn_k4v4_prefill_tc_dense_kernel<<<grid, 256, 0, stream>>>(
                q_in, gate_in, k_pool_layer, v_pool_layer, block_table, out_f16, T, pos_offset
            );
        } else {
            static bool qsa_sparse_v2_carveout = false;
            if (!qsa_sparse_v2_carveout) {
                cudaFuncSetAttribute(qsa_attn_k4v4_prefill_tc_sparse_v2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                qsa_sparse_v2_carveout = true;
            }
            dim3 grid(T, 2);
            qsa_attn_k4v4_prefill_tc_sparse_v2_kernel<<<grid, 128, 0, stream>>>(
                q_in, gate_in, k_pool_layer, v_pool_layer, block_table, sel_blocks, out_f16, T, pos_offset, block_topk
            );
        }
        return;
    }
    if (sel_blocks == nullptr && !exl3_force_reference()) {
        dim3 grid(T, 16);
        qsa_attn_k4v4_paged_valpos_dense_kernel<<<grid, 256, 0, stream>>>(
            q_in, gate_in, k_pool_layer, v_pool_layer, block_table, out_f16, T, pos_offset
        );
        return;
    }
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
    cudaStream_t stream,
    const HcInjectFork* inj_fork
) {
    const bool has_inj = (post_out_f32 != nullptr && hc.block_inject.ptr != nullptr);
    const bool fuse_inj = has_inj && !exl3_force_reference();
    bool par_inj = fuse_inj && inj_fork != nullptr && inj_fork->aux != nullptr && M <= 16;
    KPROF_BEGIN(kp_n, "hc.apply_norm(+inj)", stream);
    hc_apply_and_norm_f32_to_f16_kernel<<<M * 4, 256, 0, stream>>>(
        streams_f32_io, prev_branch_f16, prev_post_f32, hc.hc_norm.ptr, scratch_normed,
        fuse_inj ? reinterpret_cast<const half*>(hc.block_inject.ptr) : nullptr,
        fuse_inj ? reinterpret_cast<float*>(scratch_inj) : nullptr,
        M, 4, 2048, eps
    );
    if (fuse_inj) {
        if (par_inj) {
            // On an error the reduce kernel stays on the main stream.
            par_inj = (cudaEventRecord(inj_fork->fork_ev, stream) == cudaSuccess) &&
                      (cudaStreamWaitEvent(inj_fork->aux, inj_fork->fork_ev, 0) == cudaSuccess);
        }
        hc_inject_reduce4_kernel<<<(M * 4 + 255) / 256, 256, 0, par_inj ? inj_fork->aux : stream>>>(
            reinterpret_cast<const float*>(scratch_inj), post_out_f32, M
        );
        if (par_inj) cudaEventRecord(inj_fork->join_ev, inj_fork->aux);
    }
    KPROF_END(kp_n);
    if (M <= 16 && !exl3_force_reference()) {
        float* splits_f32 = reinterpret_cast<float*>(scratch_up);
        hc_down_mma_m16_kernel<<<dim3(16, 8), 128, 0, stream>>>(
            scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr), splits_f32, M
        );
        hc_down_splits8_silu_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(splits_f32, scratch_lowrank, M);
        hc_up_collapse_mma_m16_kernel<<<128, 32, 0, stream>>>(
            scratch_normed, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr), mixed_out_f16, M
        );
        if (par_inj) cudaStreamWaitEvent(stream, inj_fork->join_ev, 0);
        return;
    }
    if (!exl3_force_reference()) {
        // Wave P20: Hierarchical K=128 FP16-MMA -> FP32-Acc Fused HC Down + SiLU(x/4) (97.2 TFLOPS + FP32 accuracy!)
        static bool hc_prefill_carveout = false;
        if (!hc_prefill_carveout) {
            cudaFuncSetAttribute(hc_down_silu_mma_prefill_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(hc_up_collapse_mma_prefill_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            hc_prefill_carveout = true;
        }
        KPROF_BEGIN(kp_d, "hc.down_silu_mma", stream);
        hc_down_silu_mma_prefill_kernel<<<dim3(4, (M + 63) / 64), 256, 0, stream>>>(
            scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr), scratch_lowrank, M
        );
        KPROF_END(kp_d);
        KPROF_BEGIN(kp_u, "hc.up_collapse_mma", stream);
        hc_up_collapse_mma_prefill_kernel<<<dim3(32, (M + 63) / 64), 256, 0, stream>>>(
            scratch_normed, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr), mixed_out_f16, M
        );
        KPROF_END(kp_u);
    } else {
        launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.input_mix_down.ptr),
                                scratch_lowrank, M, 8192, 256, stream);
        hc_silu_div4_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_lowrank, M * 256);
        launch_dense_linear_f16(cublas, scratch_lowrank, reinterpret_cast<const half*>(hc.input_mix_up.ptr),
                                scratch_up, M, 256, 8192, stream);
        hc_collapse_mean_kernel<<<(M * 256 + 255) / 256, 256, 0, stream>>>(scratch_normed, scratch_up, mixed_out_f16, M, 2048);
        if (has_inj) {
            launch_dense_linear_f16(cublas, scratch_normed, reinterpret_cast<const half*>(hc.block_inject.ptr),
                                    scratch_inj, M, 8192, 4, stream);
            hc_post_sigmoid2_kernel<<<(M * 4 + 255) / 256, 256, 0, stream>>>(scratch_inj, post_out_f32, M * 4);
        }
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
    if (M >= 1 && M <= 16) {
        moe_router_mma_m16_kernel<<<dim3(16, 4), 128, 0, stream>>>(x_in, router_w, scratch_logits_m256_f32, M);
        moe_router_top8_f32_kernel<4><<<M, 256, 0, stream>>>(scratch_logits_m256_f32, top8_ids, top8_weights, M, norm_topk_prob);
        return;
    }
    moe_router_gemv_m_multis_f32_kernel<9><<<64, 128, 0, stream>>>(x_in, router_w, scratch_logits_m256_f32, M);
    moe_router_top8_f32_kernel<1><<<M, 256, 0, stream>>>(scratch_logits_m256_f32, top8_ids, top8_weights, M, norm_topk_prob);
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
    moe_router_mma_m16_kernel<<<dim3(16, 4), 128, 0, stream>>>(x_in, router_w, scratch_logits_256_f32, 1);
    moe_router_top8_f32_kernel<4><<<1, 256, 0, stream>>>(scratch_logits_256_f32, top8_ids, top8_weights, 1, norm_topk_prob);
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
// Wave D3: Templated Deterministic M=1..9 PLE key_proj [8192, 2048] + value_proj [2048, 2048] GEMV
// Replaces cuBLAS in decode/verify so M=1 and M=2..9 have 100% bit-identical FP32 FMA order!
template <int MAX_M>
__global__ void ple_kv_proj_m_kernel(
    const half* __restrict__ ple_emb,  // [M, 2048]
    const half* __restrict__ key_w,    // [8192, 2048]
    const half* __restrict__ val_w,    // [2048, 2048]
    half* __restrict__ keys_out,       // [M, 8192]
    half* __restrict__ vals_out,       // [M, 2048]
    int M
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;  // 0..8191 = key_proj, 8192..10239 = value_proj
    if (row >= 10240) return;

    const bool is_val = (row >= 8192);
    const int r = is_val ? (row - 8192) : row;
    const float4* w4 = reinterpret_cast<const float4*>((is_val ? val_w : key_w) + static_cast<size_t>(r) * 2048);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int k = lane; k < 256; k += 32) {
        float4 wv = __ldcs(w4 + k);
        const half2* wh = reinterpret_cast<const half2*>(&wv);
        float2 wf0 = __half22float2(wh[0]), wf1 = __half22float2(wh[1]);
        float2 wf2 = __half22float2(wh[2]), wf3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(ple_emb + static_cast<size_t>(m) * 2048) + k);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                float2 xf0 = __half22float2(xh[0]), xf1 = __half22float2(xh[1]);
                float2 xf2 = __half22float2(xh[2]), xf3 = __half22float2(xh[3]);
                float a = acc[m];
                a = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, a));
                a = fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y, a));
                a = fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, a));
                a = fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, a));
                acc[m] = a;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float ws = warp_sum(acc[m]);
            if (lane == 0) {
                if (is_val) vals_out[static_cast<size_t>(m) * 2048 + r] = __float2half_rn(ws);
                else        keys_out[static_cast<size_t>(m) * 8192 + r] = __float2half_rn(ws);
            }
        }
    }
}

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

// Wave D1: Vectorized float4 (8 halfs/load) 1024-thread argmax with warp-shuffle reduction!
__global__ void argmax_f16_kernel(const half* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int V) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..1023
    if (m >= M) return;

    const half* row = logits + static_cast<size_t>(m) * V;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int n8 = V >> 3;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i8 = tid; i8 < n8; i8 += blockDim.x) {
        float4 fv = __ldcs(row4 + i8);
        const half2* h2 = reinterpret_cast<const half2*>(&fv);
        const int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            if (f.x > best_v) { best_v = f.x; best_i = base + j * 2; }
            if (f.y > best_v) { best_v = f.y; best_i = base + j * 2 + 1; }
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + tid; i < V; i += blockDim.x) {
        float v = __half2float(row[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp-level argmax
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, s);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, s);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = best_v;
        si[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sv[tid] : -1e30f;
        int idx = (tid < (blockDim.x >> 5)) ? si[tid] : 0;
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, s);
            int oi = __shfl_xor_sync(0xffffffffu, idx, s);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) out_ids[m] = idx;
    }
}

// Wave D6/D8: 128-row active-block masked argmax (blockIdx.x = row index m, works for M=1 and M=3 parallel beams!).
__global__ void argmax_f16_masked_kernel(
    const half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int V,
    const uint64_t* __restrict__ d_active_blocks_mask
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..1023
    __shared__ uint64_t smask[32];
    if (tid < 32) smask[tid] = d_active_blocks_mask[tid];
    __syncthreads();

    const half* row_logits = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const float4* row4 = reinterpret_cast<const float4*>(row_logits);
    const int n8 = V >> 3;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i8 = tid; i8 < n8; i8 += blockDim.x) {
        const int blk128 = i8 >> 4;  // 16 float4s = 128 halfs per WHT block
        if (blk128 < 2048 && ((smask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) continue;
        float4 fv = __ldcs(row4 + i8);
        const half2* h2 = reinterpret_cast<const half2*>(&fv);
        const int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            if (f.x > best_v) { best_v = f.x; best_i = base + j * 2; }
            if (f.y > best_v) { best_v = f.y; best_i = base + j * 2 + 1; }
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + tid; i < V; i += blockDim.x) {
        const int blk128 = i >> 7;
        if (blk128 < 2048 && ((smask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) continue;
        float v = __half2float(row_logits[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, s);
        int oi = __shfl_xor_sync(0xffffffffu, best_i, s);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = best_v;
        si[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sv[tid] : -1e30f;
        int idx = (tid < (blockDim.x >> 5)) ? si[tid] : 0;
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, s);
            int oi = __shfl_xor_sync(0xffffffffu, idx, s);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (tid == 0) out_ids[m] = idx;
    }
}

// Wave D7b: 128-row active-block masked M=1 Top-2 argmax + logit margin (0.000 ms extra cost over Top-1!).
__device__ __forceinline__ void top2_insert(float& v1, int& i1, float& v2, int& i2, float nv, int ni) {
    if (nv > v1 || (nv == v1 && ni < i1)) {
        if (ni != i1) { v2 = v1; i2 = i1; }
        v1 = nv; i1 = ni;
    } else if (ni != i1 && (nv > v2 || (nv == v2 && ni < i2))) {
        v2 = nv; i2 = ni;
    }
}

__global__ void argmax_f16_masked_top2_kernel(
    const half* __restrict__ logits,
    int32_t* __restrict__ out_top1_id,
    int32_t* __restrict__ out_top2_id,
    float* __restrict__ out_margin,
    int V,
    const uint64_t* __restrict__ d_active_blocks_mask
) {
    const int tid = threadIdx.x;  // 0..1023
    __shared__ uint64_t smask[32];
    if (tid < 32) smask[tid] = d_active_blocks_mask[tid];
    __syncthreads();

    const float4* row4 = reinterpret_cast<const float4*>(logits);
    const int n8 = V >> 3;
    float v1 = -1e30f, v2 = -1e30f;
    int i1 = 0, i2 = 1;
    for (int i8 = tid; i8 < n8; i8 += blockDim.x) {
        const int blk128 = i8 >> 4;
        if (blk128 < 2048 && ((smask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) continue;
        float4 fv = __ldcs(row4 + i8);
        const half2* h2 = reinterpret_cast<const half2*>(&fv);
        const int base = i8 << 3;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            top2_insert(v1, i1, v2, i2, f.x, base + j * 2);
            top2_insert(v1, i1, v2, i2, f.y, base + j * 2 + 1);
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + tid; i < V; i += blockDim.x) {
        const int blk128 = i >> 7;
        if (blk128 < 2048 && ((smask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) continue;
        top2_insert(v1, i1, v2, i2, __half2float(logits[i]), i);
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov1 = __shfl_xor_sync(0xffffffffu, v1, s);
        int   oi1 = __shfl_xor_sync(0xffffffffu, i1, s);
        float ov2 = __shfl_xor_sync(0xffffffffu, v2, s);
        int   oi2 = __shfl_xor_sync(0xffffffffu, i2, s);
        top2_insert(v1, i1, v2, i2, ov1, oi1);
        top2_insert(v1, i1, v2, i2, ov2, oi2);
    }
    __shared__ float sv1[32], sv2[32];
    __shared__ int   si1[32], si2[32];
    if ((tid & 31) == 0) {
        sv1[tid >> 5] = v1; si1[tid >> 5] = i1;
        sv2[tid >> 5] = v2; si2[tid >> 5] = i2;
    }
    __syncthreads();
    if (tid < 32) {
        float bv1 = sv1[tid], bv2 = sv2[tid];
        int   bi1 = si1[tid], bi2 = si2[tid];
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov1 = __shfl_xor_sync(0xffffffffu, bv1, s);
            int   oi1 = __shfl_xor_sync(0xffffffffu, bi1, s);
            float ov2 = __shfl_xor_sync(0xffffffffu, bv2, s);
            int   oi2 = __shfl_xor_sync(0xffffffffu, bi2, s);
            top2_insert(bv1, bi1, bv2, bi2, ov1, oi1);
            top2_insert(bv1, bi1, bv2, bi2, ov2, oi2);
        }
        if (tid == 0) {
            out_top1_id[0] = bi1;
            out_top2_id[0] = bi2;
            out_margin[0] = bv1 - bv2;
        }
    }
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
// Wave D1: Partition unique experts into cnt==1 (high-occupancy 32-reg kernel!) and cnt>=2 (grouped kernel!).
// 100% Static CUDA-Graph-Compatible, fits in 248 ints inside d_moe_u_buf_!
__global__ void moe_build_unique_experts_split_kernel(
    const int32_t* __restrict__ top8_ids,  // [mk]
    int32_t* __restrict__ s_eids,          // [mk] (-1 padded)
    int32_t* __restrict__ s_mk,            // [mk]
    int32_t* __restrict__ m_eids,          // [mk/2] (-1 padded)
    int32_t* __restrict__ m_cnt,           // [mk/2] (2..5)
    int32_t* __restrict__ m_mks,           // [(mk/2) * 5]
    int mk
) {
    if (threadIdx.x != 0) return;
    int32_t tmp_eid[40];
    int32_t tmp_cnt[40];
    int32_t tmp_mks[40 * 5];
    int nu = 0;
    for (int i = 0; i < mk; ++i) {
        const int eid = top8_ids[i];
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (tmp_eid[u] == eid) { found = u; break; }
        }
        if (found >= 0) {
            int c = tmp_cnt[found];
            if (c < 5) {
                tmp_mks[found * 5 + c] = i;
                tmp_cnt[found] = c + 1;
            }
        } else {
            tmp_eid[nu] = eid;
            tmp_cnt[nu] = 1;
            tmp_mks[nu * 5 + 0] = i;
            ++nu;
        }
    }
    int ns = 0, nm = 0;
    const int max_m = mk >> 1;
    for (int u = 0; u < nu; ++u) {
        if (tmp_cnt[u] == 1) {
            s_eids[ns] = tmp_eid[u];
            s_mk[ns] = tmp_mks[u * 5 + 0];
            ++ns;
        } else {
            m_eids[nm] = tmp_eid[u];
            m_cnt[nm] = tmp_cnt[u];
            for (int c = 0; c < tmp_cnt[u]; ++c) m_mks[nm * 5 + c] = tmp_mks[u * 5 + c];
            ++nm;
        }
    }
    for (int i = ns; i < mk; ++i) s_eids[i] = -1;
    for (int i = nm; i < max_m; ++i) { m_eids[i] = -1; m_cnt[i] = 0; }
}

// High-occupancy (8 blocks/SM, <= 32 regs!) 4x4 Coalesced Burst kernel specifically for cnt==1 experts (~65% of Verify!)
template <int K_X2, int K_DIM, int N_DIM, bool IS_GATE_UP>
__global__ void __launch_bounds__(128, 8) moe_gemv_4x4_single_kernel(
    const half* __restrict__ xh,
    const int32_t* __restrict__ s_eids,
    const int32_t* __restrict__ s_mk,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh,
    int mk
) {
    const int nt0 = blockIdx.x * 4;
    const int idx = blockIdx.y;
    const int kind = IS_GATE_UP ? ((idx >= mk) ? 1 : 0) : 2;
    const int u = IS_GATE_UP ? ((kind == 0) ? idx : (idx - mk)) : idx;
    const int eid = s_eids[u];
    if (eid < 0) return;

    const int mk0 = s_mk[u];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis
                            : ((kind == 1) ? ent.up_trellis : ent.down_trellis);

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;
    constexpr int K_TILES = K_DIM >> 4;
    constexpr int N_TILES = N_DIM >> 4;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    const size_t row_idx = (IS_GATE_UP ? static_cast<size_t>(kind * mk) : 0ULL) + static_cast<size_t>(mk0);
    const half* x0 = xh + row_idx * K_DIM;

    float a0 = 0.f, a1 = 0.f;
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
            a0 = fmaf(u01.x, w0a.x, fmaf(u01.y, w0a.y, fmaf(u23.x, w0b.x, fmaf(u23.y, w0b.y, a0))));
            a1 = fmaf(u01.x, w1a.x, fmaf(u01.y, w1a.y, fmaf(u23.x, w1b.x, fmaf(u23.y, w1b.y, a1))));
        }
        __syncthreads();
    }

    a0 += __shfl_xor_sync(0xffffffffu, a0, 1); a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1); a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    if ((lane & 3) == 0) {
        half* dst = yh + row_idx * N_DIM + nt * 16;
        dst[c0]     = __float2half_rn(a0);
        dst[c0 + 8] = __float2half_rn(a1);
    }
}

__global__ void moe_build_unique_experts_kernel(
    const int32_t* __restrict__ top8_ids,  // [mk]
    int32_t* __restrict__ u_eids,          // [mk] (-1 for unused trailing slots)
    int32_t* __restrict__ u_cnt,           // [mk] (1..16)
    int32_t* __restrict__ u_mks,           // [mk * 16]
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
            if (c < 16) {
                u_mks[found * 16 + c] = i;
                u_cnt[found] = c + 1;
            }
        } else {
            u_eids[nu] = eid;
            u_cnt[nu] = 1;
            u_mks[nu * 16 + 0] = i;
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

// Wave D7a: 2-Stage cp.async.cg Double-Buffered BM=16 TC Grouped MoE (128 threads, 6 blocks/SM, 100% bit-identical to M=1!)
template <int K_X2, int K_DIM, int N_DIM, bool IS_GATE_UP>
__global__ void __launch_bounds__(128, 6) moe_gemv_4x4_grouped_kernel(
    const half* __restrict__ xh,           // [2*row_stride_mk, 2048] if IS_GATE_UP else [row_stride_mk, 512]
    const int32_t* __restrict__ u_eids,    // [max_u]
    const int32_t* __restrict__ u_cnt,     // [max_u]
    const int32_t* __restrict__ u_mks,     // [max_u * 9]
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh,                 // [2*row_stride_mk, 512] if IS_GATE_UP else [row_stride_mk, 2048]
    int max_u,
    int row_stride_mk
) {
    const int nt0 = blockIdx.x * 4;
    const int idx = blockIdx.y;
    const int kind = IS_GATE_UP ? ((idx >= max_u) ? 1 : 0) : 2;
    const int u = IS_GATE_UP ? ((kind == 0) ? idx : (idx - max_u)) : idx;
    const int eid = u_eids[u];
    if (eid < 0) return;

    const int cnt = u_cnt[u];
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;

    const MoeExpertDeviceEntry& ent = experts[eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis
                            : ((kind == 1) ? ent.up_trellis : ent.down_trellis);

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;  // 20 (K=2.5, 320 B) or 16 (K=2.0, 256 B)
    constexpr int K_TILES = K_DIM >> 4;
    constexpr int N_TILES = N_DIM >> 4;
    constexpr int A_STRIDE = 72;

    __shared__ uint4 s_tiles_u4[2][4][BURST_U4];
    __shared__ half s_a[16][A_STRIDE];
    __shared__ int s_mks[16];
    const size_t row_base = IS_GATE_UP ? static_cast<size_t>(kind * row_stride_mk) : 0ULL;

    if (threadIdx.x < 16) s_mks[threadIdx.x] = (threadIdx.x < cnt) ? u_mks[u * 16 + threadIdx.x] : 0;

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * N_TILES + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if (lane < BURST_U4) cp_async_cg_16_ops(&s_tiles_u4[stage][warp_id][lane], g_u4 + lane);
        cp_async_commit_ops();
    };
    issue_tiles(0, 0);
    __syncthreads();

    const int gid = lane >> 2;
    const int tid_c = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;
    const int r_ld = threadIdx.x >> 3;       // 0..15
    const int c8_ld = (threadIdx.x & 7) << 3;

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kt0 = 0; kt0 < K_TILES; kt0 += 4) {
        const int cur = (kt0 >> 2) & 1;
        const int nxt = cur ^ 1;
        if (kt0 + 4 < K_TILES) issue_tiles(nxt, kt0 + 4);

        float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < cnt) {
            av = __ldg(reinterpret_cast<const float4*>(
                xh + (row_base + static_cast<size_t>(s_mks[r_ld])) * K_DIM + (kt0 << 4) + c8_ld));
        }
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = av;

        if (kt0 + 4 < K_TILES) cp_async_wait_ops<1>();
        else                   cp_async_wait_ops<0>();
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_r][(dk << 4) + ld_c]);
            mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const int col0 = nt * 16 + tid_c * 2;
    const int col1 = col0 + 8;
    if (gid < cnt) {
        half* dst = yh + (row_base + static_cast<size_t>(s_mks[gid])) * N_DIM;
        *reinterpret_cast<half2*>(dst + col0) = __halves2half2(__float2half_rn(c0[0]), __float2half_rn(c0[1]));
        *reinterpret_cast<half2*>(dst + col1) = __halves2half2(__float2half_rn(c1[0]), __float2half_rn(c1[1]));
    }
    if (gid + 8 < cnt) {
        half* dst = yh + (row_base + static_cast<size_t>(s_mks[gid + 8])) * N_DIM;
        *reinterpret_cast<half2*>(dst + col0) = __halves2half2(__float2half_rn(c0[2]), __float2half_rn(c0[3]));
        *reinterpret_cast<half2*>(dst + col1) = __halves2half2(__float2half_rn(c1[2]), __float2half_rn(c1[3]));
    }
}

// Wave D6: Unified BM=16 Tensor-Core M=1 MoE GEMV (100% bit-identical to moe_gemv_4x4_grouped_kernel!)
template <int K_X2, int K_DIM, int N_DIM, bool IS_GATE_UP>
__global__ void __launch_bounds__(128, 4) moe_gemv_4x4_m1_kernel(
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
    constexpr int A_STRIDE = 72;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int gid = lane >> 2;
    const int tid_c = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;
    const int r_ld = threadIdx.x >> 3;
    const int c8_ld = (threadIdx.x & 7) << 3;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    __shared__ half s_a[16][A_STRIDE];
    if (r_ld > 0) {
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const half* xp = xh + static_cast<size_t>(idx) * K_DIM;

    for (int kt0 = 0; kt0 < K_TILES; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * N_TILES + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        if (r_ld == 0) {
            *reinterpret_cast<float4*>(&s_a[0][c8_ld]) =
                __ldg(reinterpret_cast<const float4*>(xp + (kt0 << 4) + c8_ld));
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_r][(dk << 4) + ld_c]);
            mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    if (gid == 0) {
        const int col0 = nt * 16 + tid_c * 2;
        const int col1 = col0 + 8;
        half* dst = yh + static_cast<size_t>(idx) * N_DIM;
        *reinterpret_cast<half2*>(dst + col0) = __halves2half2(__float2half_rn(c0[0]), __float2half_rn(c0[1]));
        *reinterpret_cast<half2*>(dst + col1) = __halves2half2(__float2half_rn(c1[0]), __float2half_rn(c1[1]));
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

// Wave D4: Unified BM=16 Tensor-Core MMA Shared Expert Gate+Up (K=6.0, M=1..16, split-K=8 -> 128 blocks!)
//   2-stage cp.async.cg + ldmatrix.x4 + mma.sync.m16n8k16 -> 8 accumulators, ~44 regs, 100% bit-identical M=1..16!
__global__ void __launch_bounds__(128, 6) moe_shared_gate_up_mma_m16_k6_kernel(
    const half* __restrict__ xh_gu,       // [2, M, 2048]
    const uint16_t* __restrict__ gate_tr,
    const uint16_t* __restrict__ up_tr,
    float* __restrict__ yh_gu_f32,        // [8, 2, M, 512] FP32 disjoint splits!
    int M
) {
    const int nt0 = blockIdx.x * 4;       // 0..28 (8 groups -> N=512)
    const int kind = blockIdx.y;          // 0 = gate, 1 = up
    const int split_id = blockIdx.z;      // 0..7 (16 K-tiles/split)
    const uint16_t* trellis = (kind == 0) ? gate_tr : up_tr;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int nt = nt0 + warp_id;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    __shared__ uint4 s_tiles_u4[2][4][48];
    __shared__ half s_a[16][72];

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const half* xh_kind = xh_gu + static_cast<size_t>(kind * M) * 2048;
    const int kt_start = split_id * 16;
    const int kt_end = kt_start + 16;

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * 32 + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * 96);
        cp_async_cg_16_ops(&s_tiles_u4[stage][warp_id][lane], g_u4 + lane);
        if (lane < 16) cp_async_cg_16_ops(&s_tiles_u4[stage][warp_id][lane + 32], g_u4 + lane + 32);
        cp_async_commit_ops();
    };

    issue_tiles(0, kt_start);
    const int r_ld = threadIdx.x >> 3;
    const int c8_ld = (threadIdx.x & 7) << 3;
    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const int cur = ((kt0 - kt_start) >> 2) & 1;
        float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < M) av = *reinterpret_cast<const float4*>(xh_kind + static_cast<size_t>(r_ld) * 2048 + (kt0 << 4) + c8_ld);
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = av;

        if (kt0 + 4 < kt_end) {
            issue_tiles(cur ^ 1, kt0 + 4);
            cp_async_wait_ops<1>();
        } else {
            cp_async_wait_ops<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur][dk][warp_id * 12]);
            half2 w[4];
            exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_r][(dk << 4) + ld_c]);
            mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const size_t split_base = static_cast<size_t>(split_id) * static_cast<size_t>(2 * M) * 512ULL;
    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    if (gid < M) {
        float* row = yh_gu_f32 + split_base + static_cast<size_t>(kind * M + gid) * 512;
        row[col0 + 0] = c0[0]; row[col0 + 1] = c0[1];
        row[col1 + 0] = c1[0]; row[col1 + 1] = c1[1];
    }
    if (gid + 8 < M) {
        float* row = yh_gu_f32 + split_base + static_cast<size_t>(kind * M + gid + 8) * 512;
        row[col0 + 0] = c0[2]; row[col0 + 1] = c0[3];
        row[col1 + 0] = c1[2]; row[col1 + 1] = c1[3];
    }
}

__global__ void moe_shared_mid_silu_pre_down_f32_m_kernel(
    const float* __restrict__ yh_gu_f32,  // [8, 2, M, 512] FP32 disjoint splits!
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
    const size_t split_stride = static_cast<size_t>(2 * M) * 512ULL;

    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const size_t sb = static_cast<size_t>(s) * split_stride;
        float4 gf = reinterpret_cast<const float4*>(yh_gu_f32 + sb + static_cast<size_t>(m) * 512 + col)[0];
        float4 uf = reinterpret_cast<const float4*>(yh_gu_f32 + sb + static_cast<size_t>(M + m) * 512 + col)[0];
        g0 += gf.x; g1 += gf.y; g2 += gf.z; g3 += gf.w;
        u0 += uf.x; u1 += uf.y; u2 += uf.z; u3 += uf.w;
    }
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(gate_svh + col);
    float2 sg01 = __half22float2(sg[0]), sg23 = __half22float2(sg[1]);
    g0 *= sg01.x; g1 *= sg01.y; g2 *= sg23.x; g3 *= sg23.y;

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

// Wave D4: Unified BM=16 Tensor-Core MMA Shared Expert Down (K=6.0, M=1..16, split-K=4 -> 128 blocks!)
__global__ void __launch_bounds__(128, 6) moe_shared_down_mma_m16_k6_kernel(
    const half* __restrict__ xh_down,     // [M, 512]
    const uint16_t* __restrict__ down_tr,
    float* __restrict__ yh_down_f32,      // [4, M, 2048] FP32 disjoint splits!
    int M
) {
    const int nt0 = blockIdx.x * 4;       // 0..124 (32 groups -> N=2048)
    const int split_id = blockIdx.y;      // 0..3 (8 K-tiles/split)
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int nt = nt0 + warp_id;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    __shared__ uint4 s_tiles_u4[2][4][48];
    __shared__ half s_a[16][72];

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int kt_start = split_id * 8;
    const int kt_end = kt_start + 8;

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * 128 + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(down_tr + t_base * 96);
        cp_async_cg_16_ops(&s_tiles_u4[stage][warp_id][lane], g_u4 + lane);
        if (lane < 16) cp_async_cg_16_ops(&s_tiles_u4[stage][warp_id][lane + 32], g_u4 + lane + 32);
        cp_async_commit_ops();
    };

    issue_tiles(0, kt_start);
    const int r_ld = threadIdx.x >> 3;
    const int c8_ld = (threadIdx.x & 7) << 3;
    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const int cur = ((kt0 - kt_start) >> 2) & 1;
        float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < M) av = *reinterpret_cast<const float4*>(xh_down + static_cast<size_t>(r_ld) * 512 + (kt0 << 4) + c8_ld);
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = av;

        if (kt0 + 4 < kt_end) {
            issue_tiles(cur ^ 1, kt0 + 4);
            cp_async_wait_ops<1>();
        } else {
            cp_async_wait_ops<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur][dk][warp_id * 12]);
            half2 w[4];
            exl3::dq8_int_mul1<6>(my_tile, lane, w);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[ld_r][(dk << 4) + ld_c]);
            mma_m16n8k16_ops(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const size_t split_base = static_cast<size_t>(split_id) * static_cast<size_t>(M) * 2048ULL;
    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    if (gid < M) {
        float* row = yh_down_f32 + split_base + static_cast<size_t>(gid) * 2048;
        row[col0 + 0] = c0[0]; row[col0 + 1] = c0[1];
        row[col1 + 0] = c1[0]; row[col1 + 1] = c1[1];
    }
    if (gid + 8 < M) {
        float* row = yh_down_f32 + split_base + static_cast<size_t>(gid + 8) * 2048;
        row[col0 + 0] = c0[2]; row[col0 + 1] = c0[3];
        row[col1 + 0] = c1[2]; row[col1 + 1] = c1[3];
    }
}

__global__ void moe_shared_post_add_f32_m_kernel(
    const float* __restrict__ yh_down_f32,  // [4, M, 2048] disjoint splits!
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
    const size_t split_stride = static_cast<size_t>(M) * 2048ULL;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float4 df = reinterpret_cast<const float4*>(yh_down_f32 + static_cast<size_t>(s) * split_stride + static_cast<size_t>(m) * 2048 + col)[0];
        v0 += df.x; v1 += df.y; v2 += df.z; v3 += df.w;
    }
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
    cudaStream_t stream,
    int phase
) {
    float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
    if (phase == 2) {
        moe_shared_post_add_f32_m_kernel<<<dim3(2, M), 256, 0, stream>>>(
            yh_f32, reinterpret_cast<const half*>(moe.shared_down.svh), scratch_gate_scalar, moe_out_io, M
        );
        return;
    }
    moe_shared_pre_and_gate_m_kernel<<<dim3(5, M), 256, 0, stream>>>(
        x_in,
        reinterpret_cast<const half*>(moe.shared_gate.suh),
        reinterpret_cast<const half*>(moe.shared_up.suh),
        reinterpret_cast<const half*>(moe.shared_expert_gate.ptr),
        scratch_xh,
        scratch_gate_scalar,
        M
    );
    // Wave D4: Unified BM=16 Tensor-Core MMA Shared Expert (128 blocks, zero memset, zero atomic, bit-identical M=1..16!)
    moe_shared_gate_up_mma_m16_k6_kernel<<<dim3(8, 2, 8), 128, 0, stream>>>(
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
    moe_shared_down_mma_m16_k6_kernel<<<dim3(32, 4), 128, 0, stream>>>(
        scratch_xh, moe.shared_down.trellis, yh_f32, M
    );
    if (phase == 1) return;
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
    if (M >= 2 && M <= 16 && scratch_u_buf != nullptr && !exl3_force_reference() && (moe.expert_k_x2 == 5 || moe.expert_k_x2 == 4)) {
        // Wave D8: Unified Single-Launch 4x4 Coalesced Burst Grouped MoE for M=2..16 (cnt==1 scalar + cnt>=2 BM=16 TC MMA!)
        const int mk = M * 8;
        int32_t* u_eids = scratch_u_buf + 0;
        int32_t* u_cnt  = scratch_u_buf + mk;
        int32_t* u_mks  = scratch_u_buf + 2 * mk;
        const int pre_grid = (2 * mk * 16 + 7) / 8;
        const int mid_grid = (mk * 4 + 7) / 8;
        moe_build_unique_experts_kernel<<<1, 32, 0, stream>>>(top8_ids, u_eids, u_cnt, u_mks, mk);
        moe_pre_wht128_gate_up_m_kernel<<<pre_grid, 256, 0, stream>>>(x_in, top8_ids, moe.experts_dev, scratch_xh, M);
        if (moe.expert_k_x2 == 5)
            moe_gemv_4x4_grouped_kernel<5, 2048, 512, true><<<dim3(8, 2 * mk), 128, 0, stream>>>(scratch_xh, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk, mk);
        else
            moe_gemv_4x4_grouped_kernel<4, 2048, 512, true><<<dim3(8, 2 * mk), 128, 0, stream>>>(scratch_xh, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk, mk);
        moe_post_silu_pre_down_m_kernel<<<mid_grid, 256, 0, stream>>>(scratch_yh, top8_ids, moe.experts_dev, scratch_mid, mk);
        if (moe.expert_k_x2 == 5)
            moe_gemv_4x4_grouped_kernel<5, 512, 2048, false><<<dim3(32, mk), 128, 0, stream>>>(scratch_mid, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk, mk);
        else
            moe_gemv_4x4_grouped_kernel<4, 512, 2048, false><<<dim3(32, mk), 128, 0, stream>>>(scratch_mid, u_eids, u_cnt, u_mks, moe.experts_dev, scratch_yh, mk, mk);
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

void launch_ple_kv_proj_m_fast(
    const half* ple_emb,
    const half* key_w,
    const half* val_w,
    half* keys_out,
    half* vals_out,
    int M,
    cudaStream_t stream
) {
    if (M == 1) {
        ple_kv_proj_m_kernel<1><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, 1);
    } else if (M <= 5) {
        ple_kv_proj_m_kernel<5><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, M);
    } else if (M <= 7) {
        ple_kv_proj_m_kernel<7><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, M);
    } else if (M <= 9) {
        ple_kv_proj_m_kernel<9><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, M);
    } else if (M <= 13) {
        ple_kv_proj_m_kernel<13><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, M);
    } else {
        ple_kv_proj_m_kernel<16><<<10240 / 4, 128, 0, stream>>>(ple_emb, key_w, val_w, keys_out, vals_out, M);
    }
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
// Wave D1: 128-Block Coalesced 128-Byte Cache-Line GDN Recurrence (dim3(4, 32), 256 threads!):
//   - 4 blocks per head (32 dv rows/block -> 128 blocks saturating all 34 SMs!).
//   - s4[g * 8 + sub] -> threads sub=0..7 load 128 contiguous bytes per cache line (4x fewer sector fetches!).
//   - Identical FP32 reduction order for Plain M=1 (COMMIT_ALL=true), Verify-K (false), and Commit (all30)!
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
    const int dv_blk = blockIdx.x;   // 0..3 (32 dv rows per block)
    const int hv = blockIdx.y;       // 0..31
    const int tid = threadIdx.x;     // 0..255
    const int dv = dv_blk * 32 + (tid >> 3);  // 0..127
    const int sub = tid & 7;         // 0..7 -> owns dk = g*32 + sub*4 + {0..3}
    const int hk = hv >> 1;

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    float4* s4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float4 v4 = s4[g * 8 + sub];
        st[g * 4 + 0] = v4.x;
        st[g * 4 + 1] = v4.y;
        st[g * 4 + 2] = v4.z;
        st[g * 4 + 3] = v4.w;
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
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] *= decay;
                kv_part = fmaf(st[g * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] = fmaf(sk[dk0 + j], delta, st[g * 4 + j]);
                out_part = fmaf(st[g * 4 + j], sq[dk0 + j], out_part);
            }
        }
        if ((!COMMIT_ALL && t == 0) || (COMMIT_ALL && t == T - 1)) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s4[g * 8 + sub] = make_float4(st[g * 4 + 0], st[g * 4 + 1], st[g * 4 + 2], st[g * 4 + 3]);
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
    gdn_recurrence_verify_k_f32_kernel<false><<<dim3(4, 32), 256, 0, stream>>>(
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
    const int hv = blockIdx.x >> 2;          // 0..31
    const int dv_blk = blockIdx.x & 3;       // 0..3
    const int g = blockIdx.y;                // 0..29
    const int tid = threadIdx.x;             // 0..255
    const int dv = dv_blk * 32 + (tid >> 3); // 0..127
    const int sub = tid & 7;                 // 0..7
    const int hk = hv >> 1;

    const GdnCommitLayerEntry& e = entries[g];
    const float a_exp = expf(bf16_bits_to_f32(e.A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(e.dt_bias_bf16[hv]);

    float4* s4 = reinterpret_cast<float4*>(e.ssm_state_io + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v4 = s4[i * 8 + sub];
        st[i * 4 + 0] = v4.x; st[i * 4 + 1] = v4.y;
        st[i * 4 + 2] = v4.z; st[i * 4 + 3] = v4.w;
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
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] *= decay;
                kv_part = fmaf(st[i * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] = fmaf(sk[dk0 + j], delta, st[i * 4 + j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s4[i * 8 + sub] = make_float4(st[i * 4 + 0], st[i * 4 + 1], st[i * 4 + 2], st[i * 4 + 3]);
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
    gdn_ssm_commit_all30_kernel<<<dim3(128, num_gdn_layers), 256, 0, stream>>>(entries_dev, n_acc);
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
    gdn_recurrence_verify_k_f32_kernel<true><<<dim3(4, 32), 256, 0, stream>>>(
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
    argmax_f16_kernel<<<M, 1024, 0, stream>>>(logits, out_ids, M, vocab_size);
}

void launch_argmax_f16_masked(
    const half* logits,
    int32_t* out_ids,
    int vocab_size,
    const uint64_t* d_active_chunks_mask,
    cudaStream_t stream
) {
    argmax_f16_masked_kernel<<<1, 1024, 0, stream>>>(logits, out_ids, vocab_size, d_active_chunks_mask);
}

void launch_argmax_f16_masked_batch(
    const half* logits,
    int32_t* out_ids,
    int M,
    int vocab_size,
    const uint64_t* d_active_blocks_mask,
    cudaStream_t stream
) {
    argmax_f16_masked_kernel<<<M, 1024, 0, stream>>>(logits, out_ids, vocab_size, d_active_blocks_mask);
}

void launch_argmax_f16_masked_top2(
    const half* logits,
    int32_t* out_top1_id,
    int32_t* out_top2_id,
    float* out_margin,
    int vocab_size,
    const uint64_t* d_active_blocks_mask,
    cudaStream_t stream
) {
    argmax_f16_masked_top2_kernel<<<1, 1024, 0, stream>>>(
        logits, out_top1_id, out_top2_id, out_margin, vocab_size, d_active_blocks_mask
    );
}

// =============================================================================
// Wave D7b: Zero-Extra-VRAM Lossless Speculative Tree Verify & Commit Kernels (T <= 9!)
// =============================================================================
__global__ void gdn_conv1d_silu_verify_tree_kernel(
    const half* __restrict__ in_qkv,
    const uint16_t* __restrict__ conv_w_bf16,
    half* __restrict__ state_io,
    half* __restrict__ out_qkv,
    const SpecTreeMeta* __restrict__ meta,
    int T,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float w0 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 0]);
    const float w1 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 1]);
    const float w2 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 2]);
    const float w3 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 3]);
    const float st0 = __half2float(state_io[c * 3 + 0]);
    const float st1 = __half2float(state_io[c * 3 + 1]);
    const float st2 = __half2float(state_io[c * 3 + 2]);
    const float st[3] = {st0, st1, st2};
    for (int t = 0; t < T; ++t) {
        const int a0 = meta->gdn_anc[t][0];
        const int a1 = meta->gdn_anc[t][1];
        const int a2 = meta->gdn_anc[t][2];
        const float v0 = (a0 >= 0) ? __half2float(in_qkv[static_cast<size_t>(a0) * C + c]) : st[3 + a0];
        const float v1 = (a1 >= 0) ? __half2float(in_qkv[static_cast<size_t>(a1) * C + c]) : st[3 + a1];
        const float v2 = (a2 >= 0) ? __half2float(in_qkv[static_cast<size_t>(a2) * C + c]) : st[3 + a2];
        const float x  = __half2float(in_qkv[static_cast<size_t>(t) * C + c]);
        const float y  = w0 * v0 + w1 * v1 + w2 * v2 + w3 * x;
        out_qkv[static_cast<size_t>(t) * C + c] = __float2half_rn(silu_f32(y));
    }
    state_io[c * 3 + 0] = __float2half_rn(st1);
    state_io[c * 3 + 1] = __float2half_rn(st2);
    state_io[c * 3 + 2] = in_qkv[c];
}

__global__ void __launch_bounds__(256, 3) gdn_recurrence_verify_tree_f32_kernel(
    const half* __restrict__ conv_qkv,
    const half* __restrict__ in_a,
    const half* __restrict__ in_b,
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ ssm_state,
    half* __restrict__ y_out,
    const SpecTreeMeta* __restrict__ meta,
    int T
) {
    const int dv_blk = blockIdx.x;   // 0..3 (32 dv rows per block)
    const int hv = blockIdx.y;       // 0..31
    const int tid = threadIdx.x;     // 0..255
    const int dv = dv_blk * 32 + (tid >> 3);  // 0..127
    const int sub = tid & 7;         // 0..7
    const int hk = hv >> 1;

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    float4* s4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float4 v4 = s4[g * 8 + sub];
        st[g * 4 + 0] = v4.x; st[g * 4 + 1] = v4.y;
        st[g * 4 + 2] = v4.z; st[g * 4 + 3] = v4.w;
    }

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_fork[2][16][256];  // 32 KiB bank-conflict-free fork snapshots -> 3 blocks/SM on 100 KiB Ada smem!

    const int save0 = meta->fork_save_at[0];
    const int save1 = meta->fork_save_at[1];
    const int load0 = meta->fork_load_at[0];
    const int load1 = meta->fork_load_at[1];
    const int slot0 = meta->fork_load_slot[0];
    const int slot1 = meta->fork_load_slot[1];

    for (int t = 0; t < T; ++t) {
        if (t == load0) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) st[i] = s_fork[slot0][i][tid];
        } else if (t == load1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) st[i] = s_fork[slot1][i][tid];
        }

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
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] *= decay;
                kv_part = fmaf(st[g * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] = fmaf(sk[dk0 + j], delta, st[g * 4 + j]);
                out_part = fmaf(st[g * 4 + j], sq[dk0 + j], out_part);
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s4[g * 8 + sub] = make_float4(st[g * 4 + 0], st[g * 4 + 1], st[g * 4 + 2], st[g * 4 + 3]);
            }
        }
        if (t == save0) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_fork[0][i][tid] = st[i];
        }
        if (t == save1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_fork[1][i][tid] = st[i];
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

__global__ void ple_dilated_conv_verify_tree_f32_kernel(
    float* __restrict__ streams_io,
    half* __restrict__ conv_state_io,
    const half* __restrict__ gated_val,
    const half* __restrict__ normed_conv,
    const uint16_t* __restrict__ conv_w_f16,
    const SpecTreeMeta* __restrict__ meta,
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
        const int a0 = meta->ple_anc[t][0];
        const int a1 = meta->ple_anc[t][1];
        const int a2 = meta->ple_anc[t][2];
        const float r0 = (a0 >= 0) ? __half2float(normed_conv[static_cast<size_t>(a0) * 8192 + c]) : ring[9 + a0];
        const float r1 = (a1 >= 0) ? __half2float(normed_conv[static_cast<size_t>(a1) * 8192 + c]) : ring[9 + a1];
        const float r2 = (a2 >= 0) ? __half2float(normed_conv[static_cast<size_t>(a2) * 8192 + c]) : ring[9 + a2];
        const float cur = __half2float(normed_conv[idx]);
        const float acc = r0 * w0 + r1 * w1 + r2 * w2 + cur * w3;
        streams_io[idx] += __half2float(gated_val[idx]) + silu_f32(acc);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) conv_state_io[i * 8192 + c] = __float2half_rn(ring[i + 1]);
    conv_state_io[8 * 8192 + c] = normed_conv[c];
}

__global__ void gdn_conv_commit_all30_tree_kernel(
    const GdnCommitLayerEntry* __restrict__ entries,
    const int8_t* __restrict__ win_nodes,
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
    for (int i = 0; i < n_acc; ++i) {
        const int row = static_cast<int>(win_nodes[i]) - 1;
        s0 = s1;
        s1 = s2;
        s2 = in_qkv[static_cast<size_t>(row) * 8192 + c];
    }
    state_io[c * 3 + 0] = s0;
    state_io[c * 3 + 1] = s1;
    state_io[c * 3 + 2] = s2;
}

__global__ void gdn_ssm_commit_all30_tree_kernel(
    const GdnCommitLayerEntry* __restrict__ entries,
    const int8_t* __restrict__ win_nodes,
    int n_acc
) {
    const int hv = blockIdx.x >> 2;
    const int dv_blk = blockIdx.x & 3;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int dv = dv_blk * 32 + (tid >> 3);
    const int sub = tid & 7;
    const int hk = hv >> 1;

    const GdnCommitLayerEntry& e = entries[g];
    const float a_exp = expf(bf16_bits_to_f32(e.A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(e.dt_bias_bf16[hv]);

    float4* s4 = reinterpret_cast<float4*>(e.ssm_state_io + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v4 = s4[i * 8 + sub];
        st[i * 4 + 0] = v4.x; st[i * 4 + 1] = v4.y;
        st[i * 4 + 2] = v4.z; st[i * 4 + 3] = v4.w;
    }

    __shared__ float sk[128];
    __shared__ float s_red_k[4];
    for (int step = 0; step < n_acc; ++step) {
        const int row_idx = static_cast<int>(win_nodes[step]) - 1;
        const half* row = e.spec_conv_row1 + static_cast<size_t>(row_idx) * 8192;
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

        const float a_val = __half2float(e.spec_a_row1[row_idx * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(e.spec_b_row1[row_idx * 32 + hv]));
        const float vv = __half2float(row[4096 + hv * 128 + dv]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] *= decay;
                kv_part = fmaf(st[i * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] = fmaf(sk[dk0 + j], delta, st[i * 4 + j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s4[i * 8 + sub] = make_float4(st[i * 4 + 0], st[i * 4 + 1], st[i * 4 + 2], st[i * 4 + 3]);
    }
}

__global__ void ple_dilated_conv_commit_tree_kernel(
    half* __restrict__ conv_state_io,
    const half* __restrict__ spec_normed_conv,
    const int8_t* __restrict__ win_nodes,
    int n_acc
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    half ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = conv_state_io[i * 8192 + c];
    for (int step = 0; step < n_acc; ++step) {
        const int r = static_cast<int>(win_nodes[step]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = spec_normed_conv[static_cast<size_t>(r) * 8192 + c];
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state_io[i * 8192 + c] = ring[i];
}

__global__ void qsa_kv_compact_tree_kernel(
    const QsaCompactLayerEntry* __restrict__ entries,
    const int32_t* __restrict__ block_table,
    const int8_t* __restrict__ win_nodes,
    int base_pos,
    int n_acc
) {
    const int l = blockIdx.x;        // 0..num_qsa_layers-1
    const int tid = threadIdx.x;     // 0..71 (72 x uint32_t = 288 B = 2 KV heads x 144 B!)
    if (tid >= 72) return;
    const QsaCompactLayerEntry& e = entries[l];
    for (int i = 0; i < n_acc; ++i) {
        const int src_node = static_cast<int>(win_nodes[i]);
        const int dst_node = i + 1;
        if (src_node == dst_node) continue;
        const int src_pos = base_pos + src_node;
        const int dst_pos = base_pos + dst_node;
        const size_t src_off = (static_cast<size_t>(block_table[src_pos >> 4]) * 16 + (src_pos & 15)) * 288ULL;
        const size_t dst_off = (static_cast<size_t>(block_table[dst_pos >> 4]) * 16 + (dst_pos & 15)) * 288ULL;
        reinterpret_cast<uint32_t*>(e.k_pool_layer + dst_off)[tid] =
            reinterpret_cast<const uint32_t*>(e.k_pool_layer + src_off)[tid];
        reinterpret_cast<uint32_t*>(e.v_pool_layer + dst_off)[tid] =
            reinterpret_cast<const uint32_t*>(e.v_pool_layer + src_off)[tid];
    }
}

void launch_gdn_conv1d_silu_verify_tree_f16(
    const half* in_qkv,
    const uint16_t* conv_w_bf16,
    half* conv_state_io,
    half* out_qkv,
    const SpecTreeMeta* d_meta,
    int T,
    int channels,
    cudaStream_t stream
) {
    gdn_conv1d_silu_verify_tree_kernel<<<(channels + 255) / 256, 256, 0, stream>>>(
        in_qkv, conv_w_bf16, conv_state_io, out_qkv, d_meta, T, channels
    );
}

void launch_gdn_recurrence_verify_tree_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    const SpecTreeMeta* d_meta,
    int T,
    cudaStream_t stream
) {
    static bool tree_gdn_carveout = false;
    if (!tree_gdn_carveout) {
        cudaFuncSetAttribute(gdn_recurrence_verify_tree_f32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        tree_gdn_carveout = true;
    }
    gdn_recurrence_verify_tree_f32_kernel<<<dim3(4, 32), 256, 0, stream>>>(
        conv_qkv, in_a, in_b, A_log_bf16, dt_bias_bf16, ssm_state_io, y_out, d_meta, T
    );
}

void launch_ple_dilated_conv_verify_tree_f32(
    float* streams_f32_io,
    half* conv_state_io,
    const half* gated_val,
    const half* normed_conv,
    const uint16_t* conv_w_f16,
    const SpecTreeMeta* d_meta,
    int T,
    cudaStream_t stream
) {
    ple_dilated_conv_verify_tree_f32_kernel<<<8192 / 256, 256, 0, stream>>>(
        streams_f32_io, conv_state_io, gated_val, normed_conv, conv_w_f16, d_meta, T
    );
}

void launch_gdn_commit_all30_tree_f32(
    const GdnCommitLayerEntry* entries_dev,
    const int8_t* d_win_nodes,
    int num_gdn_layers,
    int n_acc,
    cudaStream_t stream
) {
    if (n_acc <= 0 || num_gdn_layers <= 0) return;
    gdn_conv_commit_all30_tree_kernel<<<dim3(32, num_gdn_layers), 256, 0, stream>>>(entries_dev, d_win_nodes, n_acc);
    gdn_ssm_commit_all30_tree_kernel<<<dim3(128, num_gdn_layers), 256, 0, stream>>>(entries_dev, d_win_nodes, n_acc);
}

void launch_ple_dilated_conv_commit_tree_f32(
    half* conv_state_io,
    const half* spec_normed_conv,
    const int8_t* d_win_nodes,
    int n_acc,
    cudaStream_t stream
) {
    if (n_acc <= 0) return;
    ple_dilated_conv_commit_tree_kernel<<<8192 / 256, 256, 0, stream>>>(conv_state_io, spec_normed_conv, d_win_nodes, n_acc);
}

void launch_qsa_kv_compact_tree(
    const QsaCompactLayerEntry* entries_dev,
    const int32_t* block_table,
    const int8_t* d_win_nodes,
    int num_qsa_layers,
    int base_pos,
    int n_acc,
    cudaStream_t stream
) {
    if (n_acc <= 0 || num_qsa_layers <= 0) return;
    qsa_kv_compact_tree_kernel<<<num_qsa_layers, 96, 0, stream>>>(entries_dev, block_table, d_win_nodes, base_pos, n_acc);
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
    const int rope_pos = *d_pos + pos_add + t;
    const int store_pos = (mod_cap > 0) ? (rope_pos % mod_cap) : rope_pos;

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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22) {
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[static_cast<size_t>(t) * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[(static_cast<size_t>(t) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

__global__ void qsa_pool_index_keys_tail_batch_devpos_kernel(
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    uint16_t* __restrict__ pk_pool_layer,
    half* __restrict__ raw_k_tail_io,
    half* __restrict__ spec_idx_k_out,
    const int32_t* __restrict__ block_table,
    int T,
    const int32_t* __restrict__ d_pos,
    int pos_add,
    int mod_cap,
    float rope_theta,
    float eps,
    bool pool_only_root
) {
    const int d = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ float s_red[4];
    const int base_pos = *d_pos + pos_add;
    half t0 = raw_k_tail_io[0 * 128 + d];
    half t1 = raw_k_tail_io[1 * 128 + d];
    half t2 = raw_k_tail_io[2 * 128 + d];
    half t3 = raw_k_tail_io[3 * 128 + d];

    for (int t = 0; t < T; ++t) {
        const half rk = idx_qk_in[static_cast<size_t>(t) * 640 + 512 + d];
        if (spec_idx_k_out != nullptr) {
            spec_idx_k_out[static_cast<size_t>(t) * 128 + d] = rk;
        }
        if (pool_only_root && t > 0) continue;
        int pos = base_pos + t;
        if (mod_cap > 0) pos %= mod_cap;
        const int lane4 = pos & 3;
        if (lane4 == 0) t0 = rk;
        else if (lane4 == 1) t1 = rk;
        else if (lane4 == 2) t2 = rk;
        else t3 = rk;
        if (t == 0 || spec_idx_k_out == nullptr) {
            raw_k_tail_io[lane4 * 128 + d] = rk;
        }
        if (lane4 == 3) {
            float m = 0.25f * (__half2float(t0) + __half2float(t1) + __half2float(t2) + __half2float(t3));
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
    const int32_t* __restrict__ sel_blocks,
    half* __restrict__ out_f16,
    int T,
    const int32_t* __restrict__ d_pos,
    int pos_add,
    int mod_cap,
    int block_topk
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T) return;
    const int raw_pos = *d_pos + pos_add + t;
    const int kv_len = raw_pos + 1;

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

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_kv = [&](int kv_pos) {
        const int store_pos = (mod_cap > 0) ? (kv_pos % mod_cap) : kv_pos;
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        // 100% coalesced 128-byte warp load (1 uint32_t = 8 nibbles per lane, all sharing 1 group scale!)
        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    const bool use_sparse = (mod_cap == 0) && (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        const int start_pos = (mod_cap > 0 && kv_len > mod_cap) ? (kv_len - mod_cap) : 0;
        for (int kv_pos = start_pos + warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_kv(kv_pos);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * static_cast<size_t>(block_topk);
        const int n_sparse_toks = block_topk * 4;
        for (int idx = warp_id; idx < n_sparse_toks; idx += 8) {
            const int blk = sb[idx >> 2];
            if (blk < 0) continue;
            const int kv_pos = blk * 4 + (idx & 3);
            if (kv_pos < kv_len) attend_kv(kv_pos);
        }
        const int tail_start = (kv_len >> 2) << 2;
        for (int kv_pos = tail_start + warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_kv(kv_pos);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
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
    dim3 grid(1, idx_qk_in != nullptr ? 22 : 18);
    qsa_qkv_prep_k4v4_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        1, d_pos, pos_add, mod_cap, rope_theta, eps);
    if (idx_qk_in != nullptr) {
        qsa_pool_index_keys_tail_batch_devpos_kernel<<<1, 128, 0, stream>>>(
            idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, nullptr, block_table,
            1, d_pos, pos_add, mod_cap, rope_theta, eps, false);
    }
}

void launch_qsa_attn_k4v4_paged_devpos_ring(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, half* out_f16, const int32_t* d_pos, int pos_add, int mod_cap,
    int block_topk, cudaStream_t stream
) {
    dim3 grid(1, 16);
    qsa_attn_k4v4_paged_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, nullptr, out_f16, 1, d_pos, pos_add, mod_cap, block_topk);
}

void launch_qsa_prep_and_write_k4v4_batch_devpos(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer, half* raw_k_tail_io,
    const int32_t* block_table, int T, const int32_t* d_pos_offset,
    float rope_theta, float eps, cudaStream_t stream, half* spec_idx_k_out
) {
    dim3 grid(T, 22);
    qsa_qkv_prep_k4v4_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        T, d_pos_offset, 0, 0, rope_theta, eps);
    qsa_pool_index_keys_tail_batch_devpos_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, spec_idx_k_out, block_table,
        T, d_pos_offset, 0, 0, rope_theta, eps, false);
}

void launch_qsa_attn_k4v4_paged_batch_devpos(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, const int32_t* sel_blocks, half* out_f16, int T, const int32_t* d_pos_offset,
    int block_topk, cudaStream_t stream
) {
    dim3 grid(T, 16);
    qsa_attn_k4v4_paged_batch_devpos_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, sel_blocks, out_f16, T, d_pos_offset, 0, 0, block_topk);
}

// Wave D7b: Tree-aware QSA QKV prep (RoPE at base_pos + depth[t], KV stored at base_pos + t) & exact-warp-order Tree Attention!
__global__ void qsa_qkv_prep_k4v4_batch_tree_kernel(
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
    const SpecTreeMeta* __restrict__ meta,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.x;
    const int kind = blockIdx.y;
    const int d = threadIdx.x;  // 0..255
    if (t >= T) return;
    const int base_pos = *d_pos;
    const int store_pos = base_pos + t;
    const int rope_pos = base_pos + static_cast<int>(meta->depth[t]);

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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(t) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(t) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22) {
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[static_cast<size_t>(t) * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[(static_cast<size_t>(t) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

__global__ void qsa_attn_k4v4_paged_batch_tree_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ sel_blocks,
    half* __restrict__ out_f16,
    int T,
    const int32_t* __restrict__ d_pos,
    const SpecTreeMeta* __restrict__ meta,
    int block_topk
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= T) return;
    const int base_pos = *d_pos;
    const int pos_t = base_pos + static_cast<int>(meta->depth[t]);
    const int kv_len = pos_t + 1;
    const uint32_t mask = static_cast<uint32_t>(meta->anc_mask[t]);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = h >> 3;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[256];
    __shared__ int8_t s_d2n[16];
    {
        float qv = __half2float(q_in[(static_cast<size_t>(t) * 16 + h) * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    if (tid == 0) {
        for (int i = 0; i < 16; ++i) s_d2n[i] = 0;
        int cur = t;
        while (cur >= 0) {
            const int dp = static_cast<int>(meta->depth[cur]);
            if (dp >= 0 && dp < 16) s_d2n[dp] = static_cast<int8_t>(cur);
            cur = static_cast<int>(meta->parent[cur]);
        }
    }
    __syncthreads();

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_slot = [&](int store_pos) {
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        // 1. Attend prefix [0 .. base_pos - 1] in exact warp-striped order
        for (int kv_pos = warp_id; kv_pos < base_pos; kv_pos += 8) {
            attend_slot(kv_pos);
        }
        // 2. Attend tree ancestors in exact Plain-1W logical warp order ((base_pos + depth[j]) & 7 == warp_id -> bit-identical!)
        for (int j = 0; j < T; ++j) {
            if (((mask >> j) & 1u) != 0u) {
                const int logical_pos = base_pos + static_cast<int>(meta->depth[j]);
                if ((logical_pos & 7) == warp_id) {
                    attend_slot(base_pos + j);
                }
            }
        }
    } else {
        auto attend_logical = [&](int lp) {
            const int sp = (lp < base_pos) ? lp : (base_pos + static_cast<int>(s_d2n[lp - base_pos]));
            attend_slot(sp);
        };
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * static_cast<size_t>(block_topk);
        const int n_sparse_toks = block_topk * 4;
        for (int idx = warp_id; idx < n_sparse_toks; idx += 8) {
            const int blk = sb[idx >> 2];
            if (blk < 0) continue;
            const int lp = blk * 4 + (idx & 3);
            if (lp < kv_len) attend_logical(lp);
        }
        const int tail_start = (kv_len >> 2) << 2;
        for (int lp = tail_start + warp_id; lp < kv_len; lp += 8) {
            attend_logical(lp);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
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

void launch_qsa_prep_and_write_k4v4_batch_tree(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer, half* raw_k_tail_io,
    const int32_t* block_table, int T, const int32_t* d_pos_offset, const SpecTreeMeta* d_meta,
    float rope_theta, float eps, cudaStream_t stream, half* spec_idx_k_out
) {
    dim3 grid(T, 22);
    qsa_qkv_prep_k4v4_batch_tree_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        T, d_pos_offset, d_meta, rope_theta, eps);
    // Save raw index keys for all T tree nodes (for post-verify commit) and commit pooled tail ONLY for root t=0!
    qsa_pool_index_keys_tail_batch_devpos_kernel<<<1, 128, 0, stream>>>(
        idx_qk_in, ik_norm_bf16, pk_pool_layer, raw_k_tail_io, spec_idx_k_out, block_table,
        T, d_pos_offset, 0, 0, rope_theta, eps, true);
}

void launch_qsa_attn_k4v4_paged_batch_tree(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, const int32_t* sel_blocks,
    half* out_f16, int T, const int32_t* d_pos_offset, const SpecTreeMeta* d_meta,
    int block_topk, cudaStream_t stream
) {
    dim3 grid(T, 16);
    qsa_attn_k4v4_paged_batch_tree_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, sel_blocks, out_f16, T, d_pos_offset, d_meta, block_topk);
}

// Wave D8: Batched M=3 Parallel-Beam MTP QSA Prep/Write & Causal Ring Attention (3 beams in 1 pass!)
__global__ void qsa_qkv_prep_k4v4_mtp_beam_kernel(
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
    const MtpBeamMeta* __restrict__ beam,
    int step_idx,
    int mod_cap,
    float rope_theta,
    float eps
) {
    const int b = blockIdx.x;  // 0..2
    const int kind = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    if (b >= 3) return;
    const int rope_pos = beam->prefix_len[b] + step_idx;
    const int raw_slot = beam->base_write_pos + step_idx * 3 + b;
    const int store_pos = (mod_cap > 0) ? (raw_slot % mod_cap) : raw_slot;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        const int h = kind;
        const half* q_src = q_proj_in + (static_cast<size_t>(b) * 16 + h) * 512;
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(b) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(b) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        float kv = __half2float(k_proj_in[(static_cast<size_t>(b) * 2 + kvh) * 256 + d]);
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(b) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22) {
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[static_cast<size_t>(b) * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[(static_cast<size_t>(b) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

__global__ void qsa_attn_k4v4_paged_mtp_beam_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_table,
    half* __restrict__ out_f16,
    const MtpBeamMeta* __restrict__ beam,
    int step_idx,
    int mod_cap
) {
    const int b = blockIdx.x;  // 0..2
    const int h = blockIdx.y;  // 0..15
    const int tid = threadIdx.x;
    if (b >= 3) return;
    const int pref_len = beam->prefix_len[b];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = h >> 3;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[256];
    {
        float qv = __half2float(q_in[(static_cast<size_t>(b) * 16 + h) * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    __syncthreads();

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_ring = [&](int raw_pos) {
        const int store_pos = (mod_cap > 0) ? (raw_pos % mod_cap) : raw_pos;
        const int page_id = block_table[store_pos >> 4];
        const int slot = store_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + slot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    // 1. Attend MTP ring prefix [max(0, pref_len - mod_cap) .. pref_len - 1]
    const int start_pos = (mod_cap > 0 && pref_len > mod_cap) ? (pref_len - mod_cap) : 0;
    for (int kv_pos = start_pos + warp_id; kv_pos < pref_len; kv_pos += 8) {
        attend_ring(kv_pos);
    }
    // 2. Attend this beam's own step-0..step_idx KV slots (isolated from sibling beams!)
    for (int s = 0; s <= step_idx; ++s) {
        if ((s & 7) == warp_id) {
            attend_ring(beam->base_write_pos + s * 3 + b);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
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
    const float gv = __half2float(gate_in[(static_cast<size_t>(b) * 16 + h) * 256 + tid]);
    out_f16[(static_cast<size_t>(b) * 16 + h) * 256 + tid] = __float2half_rn(o * sigmoid_f32(gv));
}

void launch_qsa_prep_and_write_k4v4_mtp_beam(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer,
    const int32_t* block_table, const MtpBeamMeta* d_beam, int step_idx, int mod_cap,
    float rope_theta, float eps, cudaStream_t stream, int num_beams
) {
    dim3 grid(num_beams, idx_qk_in != nullptr ? 22 : 18);
    qsa_qkv_prep_k4v4_mtp_beam_kernel<<<grid, 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_table,
        d_beam, step_idx, mod_cap, rope_theta, eps);
}

void launch_qsa_attn_k4v4_paged_mtp_beam(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, half* out_f16, const MtpBeamMeta* d_beam, int step_idx, int mod_cap,
    cudaStream_t stream, int num_beams
) {
    dim3 grid(num_beams, 16);
    qsa_attn_k4v4_paged_mtp_beam_kernel<<<grid, 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_table, out_f16, d_beam, step_idx, mod_cap);
}

// =============================================================================
// Wave P3: FP16->FP32 Tensor-Core Chunkwise Parallel WY-Form GDN (48.6 TFLOPS!)
// =============================================================================
// Fuses prep + scale_qk into 1 kernel, runs all 7 batched GEMMs in FP16->FP32 Tensor Cores,
// and preserves exact FP32 triangular inversion + exact FP32 ssm_state_io accumulation!
__global__ void gdn_wy_prep_f16_64_kernel(
    const half* __restrict__ conv_qkv,  // [64, 8192]
    const half* __restrict__ in_a,      // [64, 32]
    const half* __restrict__ in_b,      // [64, 32]
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    half* __restrict__ Q_norm,          // [32, 64, 128]
    half* __restrict__ Q_decay,         // [32, 64, 128]
    half* __restrict__ K_norm,          // [32, 64, 128]
    half* __restrict__ K_end,           // [32, 64, 128]
    half* __restrict__ K_scaled,        // [32, 64, 128]
    half* __restrict__ V_scaled,        // [32, 64, 128]
    float* __restrict__ G_arr,          // [32, 64]
    float* __restrict__ beta_arr,       // [32, 64]
    float* __restrict__ G_end_exp       // [32]
) {
    const int hv = blockIdx.x;          // 0..31
    const int hk = hv >> 1;
    const int tid = threadIdx.x;        // 0..255 (2 rows per step x 128 dims!)
    const int d = tid & 127;
    const int row_off = tid >> 7;       // 0..1

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_g[64];
    __shared__ float s_eg[64];
    __shared__ float s_eend[64];
    __shared__ float s_beta[64];
    __shared__ float s_red[2][4];

    if (tid < 64) {
        const float a_val = __half2float(in_a[tid * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        s_g[tid] = -a_exp * sp;
        const float b = sigmoid_f32(__half2float(in_b[tid * 32 + hv]));
        s_beta[tid] = b;
        beta_arr[hv * 64 + tid] = b;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            G_arr[hv * 64 + i] = acc;
        }
        G_end_exp[hv] = expf(acc);
    }
    __syncthreads();
    if (tid < 64) {
        const float gi = s_g[tid];
        const float gend = s_g[63];
        s_eg[tid] = expf(gi);
        s_eend[tid] = expf(gend - gi);
    }
    __syncthreads();

    const size_t h_base = static_cast<size_t>(hv) * (64 * 128);
    for (int t0 = 0; t0 < 64; t0 += 2) {
        const int t = t0 + row_off;
        const half* row = conv_qkv + static_cast<size_t>(t) * 8192;
        const float qv = __half2float(row[hk * 128 + d]);
        const float kv = __half2float(row[2048 + hk * 128 + d]);
        const float vv = __half2float(row[4096 + hv * 128 + d]);

        float q_sq = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[row_off][d >> 5] = q_sq;
        __syncthreads();
        const float q_inv = rsqrtf(s_red[row_off][0] + s_red[row_off][1] + s_red[row_off][2] + s_red[row_off][3] + 1e-6f);
        __syncthreads();

        float k_sq = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[row_off][d >> 5] = k_sq;
        __syncthreads();
        const float k_inv = rsqrtf(s_red[row_off][0] + s_red[row_off][1] + s_red[row_off][2] + s_red[row_off][3] + 1e-6f);
        __syncthreads();

        const float qn = qv * q_inv * q_scale;
        const float kn = kv * k_inv;
        const float eg = s_eg[t];
        const float bt = s_beta[t];
        const size_t dst = h_base + static_cast<size_t>(t) * 128 + d;
        Q_norm[dst]   = __float2half_rn(qn);
        Q_decay[dst]  = __float2half_rn(qn * eg);
        K_norm[dst]   = __float2half_rn(kn);
        K_end[dst]    = __float2half_rn(kn * s_eend[t]);
        K_scaled[dst] = __float2half_rn(kn * (bt * eg));
        V_scaled[dst] = __float2half_rn(vv * bt);
    }
}

// Column-parallel exact FP32 triangular inversion M = (I + A_strict)^{-1} + causal QK decay masking -> FP16 outputs!
__global__ void gdn_wy_invert_64_to_f16_kernel(
    const float* __restrict__ M_f32,    // [32, 64, 64] in: K@K^T (FP32)
    const float* __restrict__ QK_f32,   // [32, 64, 64] in: Q@K^T (FP32)
    half* __restrict__ M_f16,           // [32, 64, 64] out: (I + A_strict)^{-1} (FP16)
    half* __restrict__ QK_f16,          // [32, 64, 64] out: causal exp(G_i-G_j)*QK (FP16)
    const float* __restrict__ G_arr,    // [32, 64]
    const float* __restrict__ beta_arr  // [32, 64]
) {
    const int hv = blockIdx.x;          // 0..31
    const int c = threadIdx.x;          // 0..63 (thread c owns column c!)
    const size_t base = static_cast<size_t>(hv) * (64 * 64);
    const float* M_in = M_f32 + base;
    const float* QK_in = QK_f32 + base;
    half* M_out = M_f16 + base;
    half* QK_out = QK_f16 + base;

    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_A[64][65];
    __shared__ float s_inv[64][65];
    s_G[c] = G_arr[hv * 64 + c];
    s_beta[c] = beta_arr[hv * 64 + c];
    __syncthreads();

    for (int i = 0; i < 64; ++i) {
        if (i > c) {
            const float dec = expf(s_G[i] - s_G[c]);
            s_A[i][c] = s_beta[i] * dec * M_in[i * 64 + c];
            QK_out[i * 64 + c] = __float2half_rn(QK_in[i * 64 + c] * dec);
        } else if (i == c) {
            s_A[i][c] = 0.0f;
            QK_out[i * 64 + c] = __float2half_rn(QK_in[i * 64 + c]);
        } else {
            s_A[i][c] = 0.0f;
            QK_out[i * 64 + c] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    for (int i = 0; i < c; ++i) s_inv[i][c] = 0.0f;
    s_inv[c][c] = 1.0f;
    for (int i = c + 1; i < 64; ++i) {
        float acc = 0.0f;
        for (int k = c; k < i; ++k) {
            acc = fmaf(s_A[i][k], s_inv[k][c], acc);
        }
        s_inv[i][c] = -acc;
    }
    for (int i = 0; i < 64; ++i) {
        M_out[i * 64 + c] = __float2half_rn(s_inv[i][c]);
    }
}

// Fused 1-pass state snapshot to FP16 + in-place FP32 decay (ssm_state *= G_end_exp)!
__global__ void gdn_wy_cast_and_scale_state_kernel(
    float* __restrict__ ssm_state,      // [32, 128, 128] FP32 in-place scaled
    half* __restrict__ s_f16_out,       // [32, 128, 128] FP16 snapshot of pre-decay S_0
    const float* __restrict__ G_end_exp // [32]
) {
    const int hv = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // 0..4095 float4s per head
    if (i >= 4096) return;
    const float s = G_end_exp[hv];
    const size_t base = static_cast<size_t>(hv) * (128 * 128);
    float4* sp = reinterpret_cast<float4*>(ssm_state + base) + i;
    const float4 v = *sp;
    half2* d2 = reinterpret_cast<half2*>(s_f16_out + base) + (i * 2);
    d2[0] = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
    d2[1] = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
    *sp = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

__global__ void gdn_wy_store_y_f16_64_kernel(
    const half* __restrict__ Y_f16,     // [32, 64, 128]
    half* __restrict__ y_out            // [64, 4096]
) {
    const int i = blockIdx.x;           // 0..63
    const int hv = blockIdx.y;          // 0..31
    const int d8 = threadIdx.x;         // 0..15 (16 x float4 = 128 halfs!)
    const float4 v = reinterpret_cast<const float4*>(Y_f16 + (static_cast<size_t>(hv) * 64 + i) * 128)[d8];
    reinterpret_cast<float4*>(y_out + static_cast<size_t>(i) * 4096 + hv * 128)[d8] = v;
}

// Wave P3.5: Batched-Across-Chunks (NC=4 -> batchCount=128!) WY-GDN kernels!
// Cuts WDDM launch overhead ~2x and saturates all 34 Ada SMs on Gram/WY/Intra GEMMs.
__global__ void gdn_wy_prep_f16_64_batched_kernel(
    const half* __restrict__ conv_qkv,  // [NC*64, 8192]
    const half* __restrict__ in_a,      // [NC*64, 32]
    const half* __restrict__ in_b,      // [NC*64, 32]
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    half* __restrict__ Q_norm,          // [NC, 32, 64, 128]
    half* __restrict__ Q_decay,         // [NC, 32, 64, 128]
    half* __restrict__ K_norm,          // [NC, 32, 64, 128]
    half* __restrict__ K_end,           // [NC, 32, 64, 128]
    half* __restrict__ K_scaled,        // [NC, 32, 64, 128]
    half* __restrict__ V_scaled,        // [NC, 32, 64, 128]
    float* __restrict__ G_arr,          // [NC, 32, 64]
    float* __restrict__ beta_arr,       // [NC, 32, 64]
    float* __restrict__ G_end_exp       // [NC, 32]
) {
    const int hv = blockIdx.x;          // 0..31
    const int c_blk = blockIdx.y;       // 0..NC-1
    const int bh = c_blk * 32 + hv;     // contiguous batch index 0..NC*32-1
    const int hk = hv >> 1;
    const int tid = threadIdx.x;        // 0..255
    const int d = tid & 127;
    const int row_off = tid >> 7;

    const half* qkv_c = conv_qkv + static_cast<size_t>(c_blk * 64) * 8192ULL;
    const half* a_c = in_a + static_cast<size_t>(c_blk * 64) * 32ULL;
    const half* b_c = in_b + static_cast<size_t>(c_blk * 64) * 32ULL;

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    __shared__ float s_g[64];
    __shared__ float s_eg[64];
    __shared__ float s_eend[64];
    __shared__ float s_beta[64];
    __shared__ float s_red[2][4];

    if (tid < 64) {
        const float a_val = __half2float(a_c[tid * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        s_g[tid] = -a_exp * sp;
        const float b = sigmoid_f32(__half2float(b_c[tid * 32 + hv]));
        s_beta[tid] = b;
        beta_arr[bh * 64 + tid] = b;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 64; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
            G_arr[bh * 64 + i] = acc;
        }
        G_end_exp[bh] = expf(acc);
    }
    __syncthreads();
    if (tid < 64) {
        const float gi = s_g[tid];
        const float gend = s_g[63];
        s_eg[tid] = expf(gi);
        s_eend[tid] = expf(gend - gi);
    }
    __syncthreads();

    const size_t h_base = static_cast<size_t>(bh) * (64 * 128);
    for (int t0 = 0; t0 < 64; t0 += 2) {
        const int t = t0 + row_off;
        const half* row = qkv_c + static_cast<size_t>(t) * 8192;
        const float qv = __half2float(row[hk * 128 + d]);
        const float kv = __half2float(row[2048 + hk * 128 + d]);
        const float vv = __half2float(row[4096 + hv * 128 + d]);

        float q_sq = warp_sum(qv * qv);
        if ((d & 31) == 0) s_red[row_off][d >> 5] = q_sq;
        __syncthreads();
        const float q_inv = rsqrtf(s_red[row_off][0] + s_red[row_off][1] + s_red[row_off][2] + s_red[row_off][3] + 1e-6f);
        __syncthreads();

        float k_sq = warp_sum(kv * kv);
        if ((d & 31) == 0) s_red[row_off][d >> 5] = k_sq;
        __syncthreads();
        const float k_inv = rsqrtf(s_red[row_off][0] + s_red[row_off][1] + s_red[row_off][2] + s_red[row_off][3] + 1e-6f);
        __syncthreads();

        const float qn = qv * q_inv * q_scale;
        const float kn = kv * k_inv;
        const float eg = s_eg[t];
        const float bt = s_beta[t];
        const size_t dst = h_base + static_cast<size_t>(t) * 128 + d;
        if ((hv & 1) == 0) {
            const size_t dst_k = (static_cast<size_t>(bh >> 1) * 64ULL + static_cast<size_t>(t)) * 128ULL + d;
            Q_norm[dst_k] = __float2half_rn(qn);
            K_norm[dst_k] = __float2half_rn(kn);
        }
        Q_decay[dst]  = __float2half_rn(qn * eg);
        K_end[dst]    = __float2half_rn(kn * s_eend[t]);
        K_scaled[dst] = __float2half_rn(kn * (bt * eg));
        V_scaled[dst] = __float2half_rn(vv * bt);
    }
}

__global__ void gdn_wy_invert_64_to_f16_batched_kernel(
    const float* __restrict__ M_f32,    // [NC*32, 64, 64]
    const float* __restrict__ QK_f32,   // [NC*32, 64, 64]
    half* __restrict__ M_f16,           // [NC*32, 64, 64]
    half* __restrict__ QK_f16,          // [NC*32, 64, 64]
    const float* __restrict__ G_arr,    // [NC*32, 64]
    const float* __restrict__ beta_arr  // [NC*32, 64]
) {
    const int bh = blockIdx.y * 32 + blockIdx.x;
    const int c = threadIdx.x;          // 0..63
    const size_t base = static_cast<size_t>(bh) * (64 * 64);
    const size_t base_k = static_cast<size_t>(bh >> 1) * (64 * 64);
    const float* M_in = M_f32 + base_k;
    const float* QK_in = QK_f32 + base_k;
    half* M_out = M_f16 + base;
    half* QK_out = QK_f16 + base;

    __shared__ float s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_A[64][65];
    __shared__ float s_inv[64][65];
    s_G[c] = G_arr[bh * 64 + c];
    s_beta[c] = beta_arr[bh * 64 + c];
    __syncthreads();

    for (int i = 0; i < 64; ++i) {
        if (i > c) {
            const float dec = expf(s_G[i] - s_G[c]);
            s_A[i][c] = s_beta[i] * dec * M_in[i * 64 + c];
            QK_out[i * 64 + c] = __float2half_rn(QK_in[i * 64 + c] * dec);
        } else if (i == c) {
            s_A[i][c] = 0.0f;
            QK_out[i * 64 + c] = __float2half_rn(QK_in[i * 64 + c]);
        } else {
            s_A[i][c] = 0.0f;
            QK_out[i * 64 + c] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    for (int i = 0; i < c; ++i) s_inv[i][c] = 0.0f;
    s_inv[c][c] = 1.0f;
    for (int i = c + 1; i < 64; ++i) {
        float acc = 0.0f;
        for (int k = c; k < i; ++k) {
            acc = fmaf(s_A[i][k], s_inv[k][c], acc);
        }
        s_inv[i][c] = -acc;
    }
    for (int i = 0; i < 64; ++i) {
        M_out[i * 64 + c] = __float2half_rn(s_inv[i][c]);
    }
}

__global__ void gdn_wy_store_y_f16_64_batched_kernel(
    const half* __restrict__ Y_f16,     // [NC*32, 64, 128]
    half* __restrict__ y_out            // [NC*64, 4096]
) {
    const int i = blockIdx.x;           // 0..63
    const int hv = blockIdx.y;          // 0..31
    const int c_blk = blockIdx.z;       // 0..NC-1
    const int d8 = threadIdx.x;         // 0..15
    const int bh = c_blk * 32 + hv;
    const float4 v = reinterpret_cast<const float4*>(Y_f16 + (static_cast<size_t>(bh) * 64 + i) * 128)[d8];
    reinterpret_cast<float4*>(y_out + static_cast<size_t>(c_blk * 64 + i) * 4096 + hv * 128)[d8] = v;
}

// Wave P12: Fully-Fused Register-Resident Tensor-Core GDN WY State + Intra-Chunk Y + Output Store!
// Keeps ssm_state[32, 128] FP32 in registers across NC chunks, keeps U_new in s_U_t (0 DRAM write!),
// fuses Y = Qd @ S^T + QK @ U_new in registers and writes directly to y_out[T, 4096] (0 B_Y buffer, 0 5th cuBLAS, 0 store_y)!
__global__ void __launch_bounds__(128, 3) gdn_wy_state_loop_chunks_kernel(
    float* __restrict__ ssm_state,      // [32, 128, 128] FP32 (row=dv, col=dk)
    const half* __restrict__ B_W,       // [NC, 32, 64, 128]
    const half* __restrict__ B_U_in,    // [NC, 32, 64, 128] (V_tilde read-only!)
    const half* __restrict__ B_Qd,      // [NC, 32, 64, 128]
    const half* __restrict__ B_Ke,      // [NC, 32, 64, 128]
    const half* __restrict__ B_QKf16,   // [NC, 32, 64, 64]
    half* __restrict__ y_out,           // [NC*64, 4096]
    const float* __restrict__ d_G_end,  // [NC, 32]
    int num_chunks
) {
    const int dv_blk = blockIdx.x;      // 0..3 -> 32 dv rows
    const int hv = blockIdx.y;          // 0..31
    const int dv0 = dv_blk * 32;
    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;          // 0..7
    const int tid = lane & 3;           // 0..3
    const int ld_a_r = lane & 15;
    const int ld_a_c = (lane >> 4) << 3;
    const int ld_b_r = (lane & 7) + ((lane & 16) ? 8 : 0);
    const int ld_b_c = (lane & 8) ? 8 : 0;

    __shared__ half s_S[32][136];       // 8,704 B
    __shared__ union {
        half x[64][136];                // 17,408 B (W or Qd)
        half qk[64][72];                //  9,216 B (QKf16)
        half ke_t[128][72];             // 18,432 B (Ke^T: row=dk, col=t)
    } s_buf;
    __shared__ half s_U_t[32][72];      // 4,608 B (U_new^T: row=dv_local, col=t) -> total 31.7 KiB (3 blocks/SM!)

    float* s_base = ssm_state + static_cast<size_t>(hv) * (128 * 128);
    float S[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = dv0 + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = warp_id * 32 + ni * 8 + tid * 2;
            const float2 v0 = *reinterpret_cast<const float2*>(s_base + static_cast<size_t>(r0) * 128 + c0);
            const float2 v1 = *reinterpret_cast<const float2*>(s_base + static_cast<size_t>(r1) * 128 + c0);
            S[mi][ni][0] = v0.x; S[mi][ni][1] = v0.y;
            S[mi][ni][2] = v1.x; S[mi][ni][3] = v1.y;
        }
    }

    const int ld_t_lo = threadIdx.x >> 4;          // 0..7
    const int ld_d8   = (threadIdx.x & 15) << 3;   // 0..120 (step 8 halfs = 1 float4!)
    const int qk_t_lo = threadIdx.x >> 3;          // 0..15
    const int qk_c8   = (threadIdx.x & 7) << 3;    // 0..56 (step 8 halfs = 1 float4!)

    for (int c = 0; c < num_chunks; ++c) {
        const size_t bh = static_cast<size_t>(c) * 32ULL + static_cast<size_t>(hv);
        const size_t h_off = bh * (64ULL * 128ULL);
        const half* W_c  = B_W + h_off;
        const half* U_c  = B_U_in + h_off;
        const half* Qd_c = B_Qd + h_off;
        const half* Ke_c = B_Ke + h_off;
        const half* QK_c = B_QKf16 + bh * (64ULL * 64ULL);

        // 1. Snapshot FP32 S registers into s_S[32][128] FP16 (zero DRAM traffic!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int lr0 = mi * 16 + gid;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = warp_id * 32 + ni * 8 + tid * 2;
                *reinterpret_cast<half2*>(&s_S[lr0][c0]) = __halves2half2(__float2half_rn(S[mi][ni][0]), __float2half_rn(S[mi][ni][1]));
                *reinterpret_cast<half2*>(&s_S[lr1][c0]) = __halves2half2(__float2half_rn(S[mi][ni][2]), __float2half_rn(S[mi][ni][3]));
            }
        }

        // 2. Load W_c[64, 128] -> s_buf.x[64][128] (8 coalesced float4 loads/thread)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tr = s * 8 + ld_t_lo;
            *reinterpret_cast<float4*>(&s_buf.x[tr][ld_d8]) =
                __ldg(reinterpret_cast<const float4*>(W_c + static_cast<size_t>(tr) * 128 + ld_d8));
        }
        __syncthreads();

        // 3. U_new[64, 32] = U_c[64, dv0..+31] - W_c[64, 128] @ s_S[32, 128]^T -> ONLY stored in s_U_t (0 DRAM write!)
        {
            float acc[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
            const int tr0 = warp_id * 16 + gid;
            const int tr1 = tr0 + 8;
            const int w_r = warp_id * 16 + ld_a_r;
            #pragma unroll
            for (int k_off = 0; k_off < 128; k_off += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_buf.x[w_r][k_off + ld_a_c]);
                ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_S[ld_b_r][k_off + ld_b_c]);
                ldmatrix_m8n8_x4_shared_ops(b4, b5, b6, b7, &s_S[16 + ld_b_r][k_off + ld_b_c]);
                mma_m16n8k16_ops(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_ops(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
                mma_m16n8k16_ops(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b4, b5);
                mma_m16n8k16_ops(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b6, b7);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int dvl = ni * 8 + tid * 2;
                const float2 old0 = __half22float2(__ldg(reinterpret_cast<const half2*>(U_c + static_cast<size_t>(tr0) * 128 + dv0 + dvl)));
                const float2 old1 = __half22float2(__ldg(reinterpret_cast<const half2*>(U_c + static_cast<size_t>(tr1) * 128 + dv0 + dvl)));
                s_U_t[dvl + 0][tr0] = __float2half_rn(old0.x - acc[ni][0]);
                s_U_t[dvl + 1][tr0] = __float2half_rn(old0.y - acc[ni][1]);
                s_U_t[dvl + 0][tr1] = __float2half_rn(old1.x - acc[ni][2]);
                s_U_t[dvl + 1][tr1] = __float2half_rn(old1.y - acc[ni][3]);
            }
        }
        __syncthreads();

        // 4. Load Qd_c[64, 128] -> s_buf.x[64][128]
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tr = s * 8 + ld_t_lo;
            *reinterpret_cast<float4*>(&s_buf.x[tr][ld_d8]) =
                __ldg(reinterpret_cast<const float4*>(Qd_c + static_cast<size_t>(tr) * 128 + ld_d8));
        }
        __syncthreads();

        // 5. Fused Inter + Intra Chunk Output: Y = Qd_c @ s_S^T + QK_c @ s_U_t^T -> direct write to y_out!
        {
            float acc[4][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
            const int tr0 = warp_id * 16 + gid;
            const int tr1 = tr0 + 8;
            const int w_r = warp_id * 16 + ld_a_r;
            #pragma unroll
            for (int k_off = 0; k_off < 128; k_off += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_buf.x[w_r][k_off + ld_a_c]);
                ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_S[ld_b_r][k_off + ld_b_c]);
                ldmatrix_m8n8_x4_shared_ops(b4, b5, b6, b7, &s_S[16 + ld_b_r][k_off + ld_b_c]);
                mma_m16n8k16_ops(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_ops(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
                mma_m16n8k16_ops(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b4, b5);
                mma_m16n8k16_ops(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b6, b7);
            }
            __syncthreads();

            // Load QK_c[64, 64] -> s_buf.qk[64][64] (4 coalesced float4 loads/thread)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int tr = s * 16 + qk_t_lo;
                *reinterpret_cast<float4*>(&s_buf.qk[tr][qk_c8]) =
                    __ldg(reinterpret_cast<const float4*>(QK_c + static_cast<size_t>(tr) * 64 + qk_c8));
            }
            __syncthreads();

            // Accumulate intra-chunk QK_c[64, 64] @ s_U_t[32, 64]^T directly onto acc!
            #pragma unroll
            for (int k_off = 0; k_off < 64; k_off += 16) {
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_buf.qk[w_r][k_off + ld_a_c]);
                ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_U_t[ld_b_r][k_off + ld_b_c]);
                ldmatrix_m8n8_x4_shared_ops(b4, b5, b6, b7, &s_U_t[16 + ld_b_r][k_off + ld_b_c]);
                mma_m16n8k16_ops(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_ops(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
                mma_m16n8k16_ops(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b4, b5);
                mma_m16n8k16_ops(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b6, b7);
            }
            const size_t y_row0 = static_cast<size_t>(c * 64 + tr0) * 4096ULL + static_cast<size_t>(hv * 128 + dv0);
            const size_t y_row1 = static_cast<size_t>(c * 64 + tr1) * 4096ULL + static_cast<size_t>(hv * 128 + dv0);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int dvl = ni * 8 + tid * 2;
                *reinterpret_cast<half2*>(y_out + y_row0 + dvl) =
                    __halves2half2(__float2half_rn(acc[ni][0]), __float2half_rn(acc[ni][1]));
                *reinterpret_cast<half2*>(y_out + y_row1 + dvl) =
                    __halves2half2(__float2half_rn(acc[ni][2]), __float2half_rn(acc[ni][3]));
            }
        }
        __syncthreads();

        // 6. Load Ke_c[64, 128] transposed -> s_buf.ke_t[128][64] (coalesced float4 global reads!)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int tr = s * 8 + ld_t_lo;
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(Ke_c + static_cast<size_t>(tr) * 128 + ld_d8));
            const half* hp = reinterpret_cast<const half*>(&v4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_buf.ke_t[ld_d8 + j][tr] = hp[j];
            }
        }
        __syncthreads();

        // 7. Decay S registers in-place and accumulate S[32, 128] += U_new^T[32, 64] @ Ke[64, 128]
        const float g_end = d_G_end[c * 32 + hv];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                S[mi][ni][0] *= g_end; S[mi][ni][1] *= g_end;
                S[mi][ni][2] *= g_end; S[mi][ni][3] *= g_end;
            }
        }
        const int dk_base = warp_id * 32;
        #pragma unroll
        for (int k_off = 0; k_off < 64; k_off += 16) {
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_U_t[ld_a_r][k_off + ld_a_c]);
            ldmatrix_m8n8_x4_shared_ops(a4, a5, a6, a7, &s_U_t[16 + ld_a_r][k_off + ld_a_c]);
            ldmatrix_m8n8_x4_shared_ops(b0, b1, b2, b3, &s_buf.ke_t[dk_base + ld_b_r][k_off + ld_b_c]);
            ldmatrix_m8n8_x4_shared_ops(b4, b5, b6, b7, &s_buf.ke_t[dk_base + 16 + ld_b_r][k_off + ld_b_c]);
            mma_m16n8k16_ops(S[0][0][0], S[0][0][1], S[0][0][2], S[0][0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_ops(S[0][1][0], S[0][1][1], S[0][1][2], S[0][1][3], a0, a1, a2, a3, b2, b3);
            mma_m16n8k16_ops(S[0][2][0], S[0][2][1], S[0][2][2], S[0][2][3], a0, a1, a2, a3, b4, b5);
            mma_m16n8k16_ops(S[0][3][0], S[0][3][1], S[0][3][2], S[0][3][3], a0, a1, a2, a3, b6, b7);
            mma_m16n8k16_ops(S[1][0][0], S[1][0][1], S[1][0][2], S[1][0][3], a4, a5, a6, a7, b0, b1);
            mma_m16n8k16_ops(S[1][1][0], S[1][1][1], S[1][1][2], S[1][1][3], a4, a5, a6, a7, b2, b3);
            mma_m16n8k16_ops(S[1][2][0], S[1][2][1], S[1][2][2], S[1][2][3], a4, a5, a6, a7, b4, b5);
            mma_m16n8k16_ops(S[1][3][0], S[1][3][1], S[1][3][2], S[1][3][3], a4, a5, a6, a7, b6, b7);
        }
        __syncthreads();
    }

    // Store updated FP32 S registers ONCE back to ssm_state
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = dv0 + mi * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = warp_id * 32 + ni * 8 + tid * 2;
            *reinterpret_cast<float2*>(s_base + static_cast<size_t>(r0) * 128 + c0) = make_float2(S[mi][ni][0], S[mi][ni][1]);
            *reinterpret_cast<float2*>(s_base + static_cast<size_t>(r1) * 128 + c0) = make_float2(S[mi][ni][2], S[mi][ni][3]);
        }
    }
}

void launch_gdn_recurrence_chunk64_wy(
    cublasHandle_t cublas,
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    void* scratch_workspace,
    int T,
    cudaStream_t stream,
    void* scratch_small_64kb
) {
    if (T <= 0) return;
    cublasSetStream(cublas, stream);

    const float one = 1.0f, zero = 0.0f;
    const long long st_64_128 = 64LL * 128LL;
    const long long st_64_64  = 64LL * 64LL;
    constexpr cublasComputeType_t kComp32 = CUBLAS_COMPUTE_32F;

    static bool gdn_state_carveout = false;
    if (!gdn_state_carveout) {
        cudaFuncSetAttribute(gdn_wy_state_loop_chunks_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        gdn_state_carveout = true;
    }

    int c0 = 0;
    KProfScope kp_wy("gdn.wy_recurrence(all)", stream);

    // Wave P3.5: NC=4 Batched-Across-Chunks WY-GDN (100% exact FP32 accum across all 30 GDN layers!)
    if (scratch_small_64kb != nullptr && T >= 256) {
        uint8_t* sb = static_cast<uint8_t*>(scratch_workspace);
        uint8_t* sm = static_cast<uint8_t*>(scratch_small_64kb);
        // Exact 16.0 MiB zero-aliasing liveness map:
        half*  B_Qn    = reinterpret_cast<half*>(sb + (0ULL << 20));   // [0..2M)  -> dead after Step 2 -> M_f16 [0..1M), QK_f16 [1..2M)
        half*  B_Kn    = reinterpret_cast<half*>(sb + (2ULL << 20));   // [2..4M)  -> dead after Step 2 -> W [2..4M)
        half*  B_Qd    = reinterpret_cast<half*>(sb + (4ULL << 20));   // [4..6M)  live until Step 5
        half*  B_Ke    = reinterpret_cast<half*>(sb + (6ULL << 20));   // [6..8M)  live until Step 5
        half*  B_Ks    = reinterpret_cast<half*>(sb + (8ULL << 20));   // [8..10M) -> dead after Step 4 -> Y [8..10M)
        half*  B_Vs    = reinterpret_cast<half*>(sb + (10ULL << 20));  // [10..12M) dead after Step 4
        float* B_Mf32  = reinterpret_cast<float*>(sb + (12ULL << 20)); // [12..14M) -> dead after Step 3 -> U / V_new [12..14M)
        float* B_QKf32 = reinterpret_cast<float*>(sb + (14ULL << 20)); // [14..16M) -> dead after Step 3 -> S_f16 [14..15M)
        half*  B_Mf16  = reinterpret_cast<half*>(sb + (0ULL << 20));
        half*  B_QKf16 = reinterpret_cast<half*>(sb + (1ULL << 20));
        half*  B_W     = reinterpret_cast<half*>(sb + (2ULL << 20));
        half*  B_Y     = reinterpret_cast<half*>(sb + (8ULL << 20));
        half*  B_U     = reinterpret_cast<half*>(sb + (12ULL << 20));
        half*  B_Sf16  = reinterpret_cast<half*>(sb + (14ULL << 20));

        float* d_G     = reinterpret_cast<float*>(sm + 0ULL);          // 32 KiB [4, 32, 64]
        float* d_beta  = reinterpret_cast<float*>(sm + 32768ULL);      // 32 KiB [4, 32, 64]
        float* d_G_end = reinterpret_cast<float*>(sm + 65536ULL);      // 512 B  [4, 32]

        for (; c0 + 256 <= T; c0 += 256) {
            const half* qkv_b = conv_qkv + static_cast<size_t>(c0) * 8192ULL;
            const half* a_b   = in_a + static_cast<size_t>(c0) * 32ULL;
            const half* b_b   = in_b + static_cast<size_t>(c0) * 32ULL;
            half* y_b         = y_out + static_cast<size_t>(c0) * 4096ULL;

            {
                KProfScope kp_pr("gdn.wy_prep(sub)", stream);
                gdn_wy_prep_f16_64_batched_kernel<<<dim3(32, 4), 256, 0, stream>>>(
                    qkv_b, a_b, b_b, A_log_bf16, dt_bias_bf16,
                    B_Qn, B_Qd, B_Kn, B_Ke, B_Ks, B_Vs, d_G, d_beta, d_G_end
                );
            }
            {
                KProfScope kp_g("gdn.wy_cublas_gram x2(sub)", stream);
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
                    B_Kn, CUDA_R_16F, 128, st_64_128,
                    B_Kn, CUDA_R_16F, 128, st_64_128,
                    &zero, B_Mf32, CUDA_R_32F, 64, st_64_64, 64, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
                    B_Kn, CUDA_R_16F, 128, st_64_128,
                    B_Qn, CUDA_R_16F, 128, st_64_128,
                    &zero, B_QKf32, CUDA_R_32F, 64, st_64_64, 64, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            {
                KProfScope kp_i("gdn.wy_invert(sub)", stream);
                gdn_wy_invert_64_to_f16_batched_kernel<<<dim3(32, 4), 64, 0, stream>>>(
                    B_Mf32, B_QKf32, B_Mf16, B_QKf16, d_G, d_beta
                );
            }
            {
                KProfScope kp_w("gdn.wy_cublas_wu x2(sub)", stream);
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
                    B_Ks, CUDA_R_16F, 128, st_64_128,
                    B_Mf16, CUDA_R_16F, 64, st_64_64,
                    &zero, B_W, CUDA_R_16F, 128, st_64_128, 128, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
                    B_Vs, CUDA_R_16F, 128, st_64_128,
                    B_Mf16, CUDA_R_16F, 64, st_64_64,
                    &zero, B_U, CUDA_R_16F, 128, st_64_128, 128, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }
            {
                KProfScope kp_sl("gdn.wy_state_loop(sub)", stream);
                gdn_wy_state_loop_chunks_kernel<<<dim3(4, 32), 128, 0, stream>>>(
                    ssm_state_io, B_W, B_U, B_Qd, B_Ke, B_QKf16, y_b, d_G_end, 4
                );
            }
        }
    }

    // Remaining full 64-token chunks (< 256) in 6.55 MiB layout:
    uint8_t* sb = static_cast<uint8_t*>(scratch_workspace);
    half*  B0_Qn     = reinterpret_cast<half*>(sb + (0ULL << 19));   // 512K [32, 64, 128]
    half*  B1_Qd     = reinterpret_cast<half*>(sb + (1ULL << 19));   // 512K [32, 64, 128]
    half*  B2_Kn     = reinterpret_cast<half*>(sb + (2ULL << 19));   // 512K [32, 64, 128]
    half*  B3_Ke     = reinterpret_cast<half*>(sb + (3ULL << 19));   // 512K [32, 64, 128]
    half*  B4_Ks_Y   = reinterpret_cast<half*>(sb + (4ULL << 19));   // 512K [32, 64, 128]
    half*  B5_Vs     = reinterpret_cast<half*>(sb + (5ULL << 19));   // 512K [32, 64, 128]
    half*  B6_W      = reinterpret_cast<half*>(sb + (6ULL << 19));   // 512K [32, 64, 128]
    half*  B7_U      = reinterpret_cast<half*>(sb + (7ULL << 19));   // 512K [32, 64, 128]
    half*  B8_Sf16   = reinterpret_cast<half*>(sb + (8ULL << 19));   // 1.0M [32, 128, 128]
    float* B9_Mf32   = reinterpret_cast<float*>(sb + (10ULL << 19)); // 512K [32, 64, 64]
    float* B10_QKf32 = reinterpret_cast<float*>(sb + (11ULL << 19)); // 512K [32, 64, 64]
    half*  B11_Mf16  = reinterpret_cast<half*>(sb + (12ULL << 19));  // 256K [32, 64, 64]
    half*  B12_QKf16 = reinterpret_cast<half*>(sb + (12ULL << 19) + (256ULL << 10)); // 256K
    float* d_G       = reinterpret_cast<float*>(sb + (13ULL << 19)); // 8K [32, 64]
    float* d_beta    = reinterpret_cast<float*>(sb + (13ULL << 19) + 16384ULL); // 8K [32, 64]
    float* d_G_end   = reinterpret_cast<float*>(sb + (13ULL << 19) + 32768ULL); // 128 B [32]

    for (; c0 + 64 <= T; c0 += 64) {
        const half* qkv_c = conv_qkv + static_cast<size_t>(c0) * 8192ULL;
        const half* a_c = in_a + static_cast<size_t>(c0) * 32ULL;
        const half* b_c = in_b + static_cast<size_t>(c0) * 32ULL;
        half* y_c = y_out + static_cast<size_t>(c0) * 4096ULL;

        gdn_wy_prep_f16_64_kernel<<<32, 256, 0, stream>>>(
            qkv_c, a_c, b_c, A_log_bf16, dt_bias_bf16,
            B0_Qn, B1_Qd, B2_Kn, B3_Ke, B4_Ks_Y, B5_Vs, d_G, d_beta, d_G_end
        );
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
            B2_Kn, CUDA_R_16F, 128, st_64_128,
            B2_Kn, CUDA_R_16F, 128, st_64_128,
            &zero, B9_Mf32, CUDA_R_32F, 64, st_64_64, 32, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 128, &one,
            B2_Kn, CUDA_R_16F, 128, st_64_128,
            B0_Qn, CUDA_R_16F, 128, st_64_128,
            &zero, B10_QKf32, CUDA_R_32F, 64, st_64_64, 32, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        gdn_wy_invert_64_to_f16_kernel<<<32, 64, 0, stream>>>(B9_Mf32, B10_QKf32, B11_Mf16, B12_QKf16, d_G, d_beta);
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
            B4_Ks_Y, CUDA_R_16F, 128, st_64_128,
            B11_Mf16, CUDA_R_16F, 64, st_64_64,
            &zero, B6_W, CUDA_R_16F, 128, st_64_128, 32, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64, &one,
            B5_Vs, CUDA_R_16F, 128, st_64_128,
            B11_Mf16, CUDA_R_16F, 64, st_64_64,
            &zero, B7_U, CUDA_R_16F, 128, st_64_128, 32, kComp32, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        gdn_wy_state_loop_chunks_kernel<<<dim3(4, 32), 128, 0, stream>>>(
            ssm_state_io, B6_W, B7_U, B1_Qd, B3_Ke, B12_QKf16, y_c, d_G_end, 1
        );
    }

    // Handle any remaining tail tokens (< 64) with exact coalesced recurrence
    if (c0 < T) {
        launch_gdn_recurrence_commit_f32(
            conv_qkv + static_cast<size_t>(c0) * 8192ULL,
            in_a + static_cast<size_t>(c0) * 32ULL,
            in_b + static_cast<size_t>(c0) * 32ULL,
            A_log_bf16, dt_bias_bf16, ssm_state_io,
            y_out + static_cast<size_t>(c0) * 4096ULL,
            T - c0, stream
        );
    }
}

// =============================================================================
// Wave P4: BM=64 x BN=128 GPU-Driven Bucketed Tensor-Core Top-8 MoE (T <= 1024!)
// =============================================================================
//   - BM=64 cuts tile count ~31% (1 tile/expert vs Poisson(32) splitting 45% of experts into 2 tiles!)
//   - ldmatrix.m8n8.x4 + 2-stage cp.async.cg double-buffering + active-row mi skip!
//   - <= 22.25 KiB smem -> 2 full blocks/SM (16 warps/SM), 0 spills!
__global__ void moe_bucket_sort_tiles_kernel(
    const int32_t* __restrict__ top8_ids,
    const float* __restrict__ top8_weights,
    int32_t* __restrict__ d_num_tiles,
    MoeWorkTile* __restrict__ d_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    int32_t* __restrict__ d_sorted_eid,
    int32_t* __restrict__ d_sorted_k,
    int mk
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_tile_off[256];
    __shared__ int32_t s_cur[256];

    const int tid = threadIdx.x;  // 0..255
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < mk; i += 256) {
        atomicAdd(&s_cnt[top8_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc_r = 0;
        int acc_t = 0;
        for (int e = 0; e < 256; ++e) {
            s_off[e] = acc_r;
            s_cur[e] = acc_r;
            s_tile_off[e] = acc_t;
            const int c = s_cnt[e];
            acc_r += c;
            acc_t += (c + 63) >> 6;
        }
        *d_num_tiles = acc_t;
    }
    __syncthreads();

    const int c = s_cnt[tid];
    const int base_r = s_off[tid];
    const int base_t = s_tile_off[tid];
    const int nt_e = (c + 63) >> 6;
    for (int j = 0; j < nt_e; ++j) {
        const int r_start = base_r + (j << 6);
        const int r_cnt = min(64, c - (j << 6));
        d_tiles[base_t + j] = MoeWorkTile{tid, r_start, r_cnt};
    }

    for (int i = tid; i < mk; i += 256) {
        const int eid = top8_ids[i];
        const int dst = atomicAdd(&s_cur[eid], 1);
        d_sorted_tok[dst] = i >> 3;
        d_sorted_w[dst] = top8_weights[i];
        d_sorted_eid[dst] = eid;
        d_sorted_k[dst] = i & 7;
    }
}

// Wave P4: BM=64 x BN=128 Fused On-the-Fly Pre-WHT128 + Gate/Up TC MMA (ldmatrix.x4 + 2-stage cp.async!)
template <int K_X2>
__global__ void __launch_bounds__(256, 3) moe_grouped_gate_up_fused_pre_mma_kernel(
    const half* __restrict__ x_in,         // [T, 2048]
    const int32_t* __restrict__ d_num_tiles,
    const MoeWorkTile* __restrict__ d_tiles,
    const int32_t* __restrict__ sorted_tok,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh_g,               // [mk, 512]
    half* __restrict__ yh_u,               // [mk, 512]
    int max_tiles
) {
    const int num_tiles = *d_num_tiles;
    const int idx = blockIdx.y;
    const int kind = (idx >= max_tiles) ? 1 : 0;
    const int tile_idx = (kind == 0) ? idx : (idx - max_tiles);
    if (tile_idx >= num_tiles) return;

    const MoeWorkTile tile = d_tiles[tile_idx];
    const int nt0 = blockIdx.x * 8;        // 8 contiguous N-tiles = 128 cols!
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int nt = nt0 + warp_id;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    const MoeExpertDeviceEntry& ent = experts[tile.eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis : ent.up_trellis;
    const half* suh = reinterpret_cast<const half*>((kind == 0) ? ent.gate_suh : ent.up_suh);
    half* y_base = ((kind == 0) ? yh_g : yh_u) + static_cast<size_t>(tile.row_start) * 512;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int N_TILES = 32;
    constexpr int A_STRIDE = 136;

    __shared__ uint4 s_tiles_u4[2][4][FULL_BURST_U4];
    __shared__ half s_a[64][A_STRIDE];
    __shared__ int32_t s_tok[64];
    if (threadIdx.x < 64) {
        s_tok[threadIdx.x] = (threadIdx.x < tile.row_cnt) ? sorted_tok[tile.row_start + threadIdx.x] : 0;
    }
    __syncthreads();

    uint32_t c0[4][2], c1[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        c0[mi][0] = c0[mi][1] = 0u;
        c1[mi][0] = c1[mi][1] = 0u;
    }

    const int dk_ld = warp_id >> 1;   // 0..3
    const int side  = warp_id & 1;    // 0..1
    const int pad_rows = (tile.row_cnt + 15) & ~15;

    auto issue_tiles = [&](int buf_idx, int stage_idx) {
        const int kt0 = stage_idx << 2;
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * N_TILES + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) {
                cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            }
        } else {
            cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) {
                cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane + 32], g_u4 + lane + 32);
            }
        }
        cp_async_commit_ops();
    };

    // Prefetch stage 0 (kt0=0..3) while computing Pre-WHT128 for kb128=0!
    issue_tiles(0, 0);

    for (int kb_i = 0; kb_i < 16; ++kb_i) {
        const int kb128 = kb_i << 7;
        const int col = kb128 + (lane << 2);
        const half2* u_h2 = reinterpret_cast<const half2*>(suh + col);
        const float su0 = __half2float(__low2half(u_h2[0])), su1 = __half2float(__high2half(u_h2[0]));
        const float su2 = __half2float(__low2half(u_h2[1])), su3 = __half2float(__high2half(u_h2[1]));

        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = warp_id + (ri << 3);
            if (r >= pad_rows) break;
            half2* dst = reinterpret_cast<half2*>(&s_a[r][lane << 2]);
            if (r < tile.row_cnt) {
                const half2* s_h2 = reinterpret_cast<const half2*>(x_in + static_cast<size_t>(s_tok[r]) * 2048 + col);
                float v0 = __half2float(__low2half(s_h2[0])) * su0;
                float v1 = __half2float(__high2half(s_h2[0])) * su1;
                float v2 = __half2float(__low2half(s_h2[1])) * su2;
                float v3 = __half2float(__high2half(s_h2[1])) * su3;
                wht128_warp_f4_ops(v0, v1, v2, v3);
                dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
            } else {
                dst[0] = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
                dst[1] = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
            }
        }

        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const int cur_stage = (kb_i << 1) + half_k;
            const int cur_buf = cur_stage & 1;
            const int nxt_stage = cur_stage + 1;
            if (nxt_stage < 32) {
                issue_tiles(cur_buf ^ 1, nxt_stage);
                cp_async_wait_ops<1>();
            } else {
                cp_async_wait_ops<0>();
            }
            __syncthreads();

            const int a_half = half_k << 6;
            #pragma unroll
            for (int dk = 0; dk < 4; ++dk) {
                uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur_buf][dk][warp_id * TILE_U4]);
                half2 w[4];
                if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
                else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
                else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
                else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
                const int k_off = a_half + (dk << 4);

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    if ((mi << 4) >= tile.row_cnt) break;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[(mi << 4) + ld_r][k_off + ld_c]);
                    mma_m16n8k16_f16_ops(c0[mi][0], c0[mi][1], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16_ops(c1[mi][0], c1[mi][1], a0, a1, a2, a3, b2, b3);
                }
            }
            __syncthreads();
        }
    }

    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if ((mi << 4) >= tile.row_cnt) break;
        const int r0 = (mi << 4) + gid;
        const int r1 = r0 + 8;
        if (r0 < tile.row_cnt) {
            *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r0) * 512 + col0) = c0[mi][0];
            *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r0) * 512 + col1) = c1[mi][0];
        }
        if (r1 < tile.row_cnt) {
            *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r1) * 512 + col0) = c0[mi][1];
            *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r1) * 512 + col1) = c1[mi][1];
        }
    }
}

// Y6: gate/up kernel with NG groups of 128 output columns for each block (NG = 2 or 4; the kernel above has 1).
// The Pre-WHT128 of the rows of a tile is the same for all output columns of one projection. The kernel above computes
// it in each of its 4 blocks (128 columns each); here one block computes it one time for NG * 128 columns.
// The MMA sequence of each output value is the same (same K order, same operands): the output is bit-identical.
template <int K_X2, int NG>
__global__ void __launch_bounds__(256, (NG == 4) ? 2 : 3) moe_grouped_gate_up_fused_pre_mma_ng_kernel(
    const half* __restrict__ x_in,         // [T, 2048]
    const int32_t* __restrict__ d_num_tiles,
    const MoeWorkTile* __restrict__ d_tiles,
    const int32_t* __restrict__ sorted_tok,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ yh_g,               // [mk, 512]
    half* __restrict__ yh_u,               // [mk, 512]
    int max_tiles
) {
    const int num_tiles = *d_num_tiles;
    const int idx = blockIdx.y;
    const int kind = (idx >= max_tiles) ? 1 : 0;
    const int tile_idx = (kind == 0) ? idx : (idx - max_tiles);
    if (tile_idx >= num_tiles) return;

    const MoeWorkTile tile = d_tiles[tile_idx];
    const int ntb = blockIdx.x * 8 * NG;   // first N-tile of the block: NG groups of 8 N-tiles (128 cols)
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    const MoeExpertDeviceEntry& ent = experts[tile.eid];
    const uint16_t* trellis = (kind == 0) ? ent.gate_trellis : ent.up_trellis;
    const half* suh = reinterpret_cast<const half*>((kind == 0) ? ent.gate_suh : ent.up_suh);
    half* y_base = ((kind == 0) ? yh_g : yh_u) + static_cast<size_t>(tile.row_start) * 512;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int N_TILES = 32;
    constexpr int A_STRIDE = 136;
    constexpr int N_FLAT = 32 * NG;        // (K stage, column group) steps

    __shared__ uint4 s_tiles_u4[2][4][FULL_BURST_U4];
    __shared__ half s_a[64][A_STRIDE];
    __shared__ int32_t s_tok[64];
    if (threadIdx.x < 64) {
        s_tok[threadIdx.x] = (threadIdx.x < tile.row_cnt) ? sorted_tok[tile.row_start + threadIdx.x] : 0;
    }
    __syncthreads();

    uint32_t c0[NG][4][2], c1[NG][4][2];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            c0[g][mi][0] = c0[g][mi][1] = 0u;
            c1[g][mi][0] = c1[g][mi][1] = 0u;
        }
    }

    const int dk_ld = warp_id >> 1;   // 0..3
    const int side  = warp_id & 1;    // 0..1
    const int pad_rows = (tile.row_cnt + 15) & ~15;

    auto issue_tiles = [&](int buf_idx, int flat_idx) {
        const int stage_idx = flat_idx / NG;
        const int g = flat_idx % NG;
        const int kt0 = stage_idx << 2;
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * N_TILES + ntb + (g << 3) + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) {
                cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            }
        } else {
            cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) {
                cp_async_cg_16_ops(&s_tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane + 32], g_u4 + lane + 32);
            }
        }
        cp_async_commit_ops();
    };

    issue_tiles(0, 0);

    for (int kb_i = 0; kb_i < 16; ++kb_i) {
        const int kb128 = kb_i << 7;
        const int col = kb128 + (lane << 2);
        const half2* u_h2 = reinterpret_cast<const half2*>(suh + col);
        const float su0 = __half2float(__low2half(u_h2[0])), su1 = __half2float(__high2half(u_h2[0]));
        const float su2 = __half2float(__low2half(u_h2[1])), su3 = __half2float(__high2half(u_h2[1]));

        #pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int r = warp_id + (ri << 3);
            if (r >= pad_rows) break;
            half2* dst = reinterpret_cast<half2*>(&s_a[r][lane << 2]);
            if (r < tile.row_cnt) {
                const half2* s_h2 = reinterpret_cast<const half2*>(x_in + static_cast<size_t>(s_tok[r]) * 2048 + col);
                float v0 = __half2float(__low2half(s_h2[0])) * su0;
                float v1 = __half2float(__high2half(s_h2[0])) * su1;
                float v2 = __half2float(__low2half(s_h2[1])) * su2;
                float v3 = __half2float(__high2half(s_h2[1])) * su3;
                wht128_warp_f4_ops(v0, v1, v2, v3);
                dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
            } else {
                dst[0] = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
                dst[1] = __halves2half2(__float2half_rn(0.f), __float2half_rn(0.f));
            }
        }

        #pragma unroll
        for (int half_k = 0; half_k < 2; ++half_k) {
            const int cur_stage = (kb_i << 1) + half_k;
            const int a_half = half_k << 6;
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                const int flat = cur_stage * NG + g;
                const int cur_buf = flat & 1;
                if (flat + 1 < N_FLAT) {
                    issue_tiles(cur_buf ^ 1, flat + 1);
                    cp_async_wait_ops<1>();
                } else {
                    cp_async_wait_ops<0>();
                }
                __syncthreads();

                #pragma unroll
                for (int dk = 0; dk < 4; ++dk) {
                    uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur_buf][dk][warp_id * TILE_U4]);
                    half2 w[4];
                    if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
                    else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
                    else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
                    else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
                    const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
                    const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
                    const int k_off = a_half + (dk << 4);

                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        if ((mi << 4) >= tile.row_cnt) break;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &s_a[(mi << 4) + ld_r][k_off + ld_c]);
                        mma_m16n8k16_f16_ops(c0[g][mi][0], c0[g][mi][1], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f16_ops(c1[g][mi][0], c1[g][mi][1], a0, a1, a2, a3, b2, b3);
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int col0 = (ntb + (g << 3) + warp_id) * 16 + tid * 2;
        const int col1 = col0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if ((mi << 4) >= tile.row_cnt) break;
            const int r0 = (mi << 4) + gid;
            const int r1 = r0 + 8;
            if (r0 < tile.row_cnt) {
                *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r0) * 512 + col0) = c0[g][mi][0];
                *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r0) * 512 + col1) = c1[g][mi][0];
            }
            if (r1 < tile.row_cnt) {
                *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r1) * 512 + col0) = c0[g][mi][1];
                *reinterpret_cast<uint32_t*>(y_base + static_cast<size_t>(r1) * 512 + col1) = c1[g][mi][1];
            }
        }
    }
}

// Column groups for each gate/up block: 4 (default), 2, or 1 (kernel of Wave P4, the reference: QWEN4_MOE_GU_NG=1).
static int g_moe_gu_ng_override = -1;
void set_moe_gate_up_groups(int ng) { g_moe_gu_ng_override = ng; }
static int moe_gate_up_groups() {
    static const int env_ng = []() {
        const char* e = std::getenv("QWEN4_MOE_GU_NG");
        const int v = e ? std::atoi(e) : 4;
        return (v == 1 || v == 2) ? v : 4;
    }();
    const int v = g_moe_gu_ng_override;
    return (v == 1 || v == 2 || v == 4) ? v : env_ng;
}

// Wave P4/P5: BM=64 x BN=128 Fused Down TC MMA + Optional Zero-Atomic Deterministic Path (T <= 256!)
template <int K_X2, bool DET_NO_ATOMIC>
__global__ void __launch_bounds__(256, 3) moe_grouped_down_fused_post_mma_kernel(
    const half* __restrict__ xh_d,         // [mk, 512]
    const int32_t* __restrict__ d_num_tiles,
    const MoeWorkTile* __restrict__ d_tiles,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    const int32_t* __restrict__ sorted_k,  // used only when DET_NO_ATOMIC
    const MoeExpertDeviceEntry* __restrict__ experts,
    float* __restrict__ out_f32,           // [T, 2048] when !DET_NO_ATOMIC
    half* __restrict__ det_out_f16         // [T*8, 2048] when DET_NO_ATOMIC
) {
    const int num_tiles = *d_num_tiles;
    const int tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles) return;

    const MoeWorkTile tile = d_tiles[tile_idx];
    const int nt0 = blockIdx.x * 8;        // 8 contiguous N-tiles = 128 cols = 1 WHT128 block!
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    const MoeExpertDeviceEntry& ent = experts[tile.eid];
    const uint16_t* trellis = ent.down_trellis;
    const half* x_base = xh_d + static_cast<size_t>(tile.row_start) * 512;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int N_TILES = 128;
    constexpr int A_STRIDE = 72;

    union SharedBuf {
        struct {
            uint4 tiles_u4[2][4][FULL_BURST_U4];
            half  a[64][A_STRIDE];
        } kloop;
        half out[32][128];
    };
    __shared__ SharedBuf smem;

    uint32_t c0[4][2], c1[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        c0[mi][0] = c0[mi][1] = 0u;
        c1[mi][0] = c1[mi][1] = 0u;
    }

    const int dk_ld = warp_id >> 1;   // 0..3
    const int side  = warp_id & 1;    // 0..1
    const int r_lo  = threadIdx.x >> 3;      // 0..31
    const int r_hi  = r_lo + 32;             // 32..63
    const int c8    = (threadIdx.x & 7) << 3;

    auto issue_tiles = [&](int buf_idx, int stage_idx) {
        const int kt0 = stage_idx << 2;
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * N_TILES + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) {
                cp_async_cg_16_ops(&smem.kloop.tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            }
        } else {
            cp_async_cg_16_ops(&smem.kloop.tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane], g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) {
                cp_async_cg_16_ops(&smem.kloop.tiles_u4[buf_idx][dk_ld][side * HALF_BURST_U4 + lane + 32], g_u4 + lane + 32);
            }
        }
        cp_async_commit_ops();
    };

    issue_tiles(0, 0);

    for (int st = 0; st < 8; ++st) {
        const int cur_buf = st & 1;
        const int kt0 = st << 2;
        if (st + 1 < 8) issue_tiles(cur_buf ^ 1, st + 1);

        // Load [64, 64] half tile of A (skip rows 32..63 entirely when row_cnt <= 32!)
        float4 av0 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_lo < tile.row_cnt) {
            av0 = *reinterpret_cast<const float4*>(x_base + static_cast<size_t>(r_lo) * 512 + (kt0 << 4) + c8);
        }
        *reinterpret_cast<float4*>(&smem.kloop.a[r_lo][c8]) = av0;
        if (tile.row_cnt > 32) {
            float4 av1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r_hi < tile.row_cnt) {
                av1 = *reinterpret_cast<const float4*>(x_base + static_cast<size_t>(r_hi) * 512 + (kt0 << 4) + c8);
            }
            *reinterpret_cast<float4*>(&smem.kloop.a[r_hi][c8]) = av1;
        }

        if (st + 1 < 8) cp_async_wait_ops<1>();
        else            cp_async_wait_ops<0>();
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&smem.kloop.tiles_u4[cur_buf][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 4)  exl3::dq8_int_mul1<2>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<6>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = dk << 4;

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if ((mi << 4) >= tile.row_cnt) break;
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_shared_ops(a0, a1, a2, a3, &smem.kloop.a[(mi << 4) + ld_r][k_off + ld_c]);
                mma_m16n8k16_f16_ops(c0[mi][0], c0[mi][1], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f16_ops(c1[mi][0], c1[mi][1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    // 2-Pass Fused Epilogue: 16 KiB smem.out[32][128] FP32 -> WHT128 * down_svh * sorted_w -> atomicAdd!
    const int sc0 = (warp_id << 4) + (tid << 1);
    const int sc1 = sc0 + 8;
    const int col_base = (blockIdx.x << 7) + (lane << 2);
    const half2* sv = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.down_svh) + col_base);
    const float sv0 = __half2float(__low2half(sv[0])), sv1 = __half2float(__high2half(sv[0]));
    const float sv2 = __half2float(__low2half(sv[1])), sv3 = __half2float(__high2half(sv[1]));

    // Pass 0: rows 0..31 (mi = 0, 1)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = (mi << 4) + gid;
        const int r1 = r0 + 8;
        *reinterpret_cast<uint32_t*>(&smem.out[r0][sc0]) = c0[mi][0];
        *reinterpret_cast<uint32_t*>(&smem.out[r0][sc1]) = c1[mi][0];
        *reinterpret_cast<uint32_t*>(&smem.out[r1][sc0]) = c0[mi][1];
        *reinterpret_cast<uint32_t*>(&smem.out[r1][sc1]) = c1[mi][1];
    }
    __syncthreads();

    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = warp_id + (ri << 3);
        if (r < tile.row_cnt) {
            const half2* y2 = reinterpret_cast<const half2*>(&smem.out[r][lane << 2]);
            float v0 = __half2float(__low2half(y2[0])), v1 = __half2float(__high2half(y2[0]));
            float v2 = __half2float(__low2half(y2[1])), v3 = __half2float(__high2half(y2[1]));
            wht128_warp_f4_ops(v0, v1, v2, v3);
            if constexpr (DET_NO_ATOMIC) {
                const int tok = sorted_tok[tile.row_start + r];
                const int ks = sorted_k[tile.row_start + r];
                half2* dst = reinterpret_cast<half2*>(det_out_f16 + static_cast<size_t>(tok * 8 + ks) * 2048 + col_base);
                dst[0] = __halves2half2(__float2half_rn(v0 * sv0), __float2half_rn(v1 * sv1));
                dst[1] = __halves2half2(__float2half_rn(v2 * sv2), __float2half_rn(v3 * sv3));
            } else {
                const float w = sorted_w[tile.row_start + r];
                float* dst = out_f32 + static_cast<size_t>(sorted_tok[tile.row_start + r]) * 2048 + col_base;
                atomicAdd(dst + 0, v0 * sv0 * w);
                atomicAdd(dst + 1, v1 * sv1 * w);
                atomicAdd(dst + 2, v2 * sv2 * w);
                atomicAdd(dst + 3, v3 * sv3 * w);
            }
        }
    }

    // Pass 1: rows 32..63 (mi = 2, 3), skipped completely if tile.row_cnt <= 32!
    if (tile.row_cnt > 32) {
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = (mi << 4) + gid;
            const int r1 = r0 + 8;
            *reinterpret_cast<uint32_t*>(&smem.out[r0][sc0]) = c0[mi + 2][0];
            *reinterpret_cast<uint32_t*>(&smem.out[r0][sc1]) = c1[mi + 2][0];
            *reinterpret_cast<uint32_t*>(&smem.out[r1][sc0]) = c0[mi + 2][1];
            *reinterpret_cast<uint32_t*>(&smem.out[r1][sc1]) = c1[mi + 2][1];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int rl = warp_id + (ri << 3);
            const int r = 32 + rl;
            if (r < tile.row_cnt) {
                const half2* y2 = reinterpret_cast<const half2*>(&smem.out[rl][lane << 2]);
                float v0 = __half2float(__low2half(y2[0])), v1 = __half2float(__high2half(y2[0]));
                float v2 = __half2float(__low2half(y2[1])), v3 = __half2float(__high2half(y2[1]));
                wht128_warp_f4_ops(v0, v1, v2, v3);
                if constexpr (DET_NO_ATOMIC) {
                    const int tok = sorted_tok[tile.row_start + r];
                    const int ks = sorted_k[tile.row_start + r];
                    half2* dst = reinterpret_cast<half2*>(det_out_f16 + static_cast<size_t>(tok * 8 + ks) * 2048 + col_base);
                    dst[0] = __halves2half2(__float2half_rn(v0 * sv0), __float2half_rn(v1 * sv1));
                    dst[1] = __halves2half2(__float2half_rn(v2 * sv2), __float2half_rn(v3 * sv3));
                } else {
                    const float w = sorted_w[tile.row_start + r];
                    float* dst = out_f32 + static_cast<size_t>(sorted_tok[tile.row_start + r]) * 2048 + col_base;
                    atomicAdd(dst + 0, v0 * sv0 * w);
                    atomicAdd(dst + 1, v1 * sv1 * w);
                    atomicAdd(dst + 2, v2 * sv2 * w);
                    atomicAdd(dst + 3, v3 * sv3 * w);
                }
            }
        }
    }
}

__global__ void moe_bucketed_post_silu_pre_down_kernel(
    const half* __restrict__ yh_g,
    const half* __restrict__ yh_u,
    const int32_t* __restrict__ sorted_eid,
    const MoeExpertDeviceEntry* __restrict__ experts,
    half* __restrict__ xh_down_out,
    int mk
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= mk * 4) return;
    const int r = warp_global >> 2;
    const int b = warp_global & 3;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);

    const MoeExpertDeviceEntry& ent = experts[sorted_eid[r]];
    const half2* yg = reinterpret_cast<const half2*>(yh_g + static_cast<size_t>(r) * 512 + col);
    float g0 = __half2float(__low2half(yg[0])), g1 = __half2float(__high2half(yg[0]));
    float g2 = __half2float(__low2half(yg[1])), g3 = __half2float(__high2half(yg[1]));
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.gate_svh) + col);
    g0 *= __half2float(__low2half(sg[0])); g1 *= __half2float(__high2half(sg[0]));
    g2 *= __half2float(__low2half(sg[1])); g3 *= __half2float(__high2half(sg[1]));

    const half2* yu = reinterpret_cast<const half2*>(yh_u + static_cast<size_t>(r) * 512 + col);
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

    half2* dst = reinterpret_cast<half2*>(xh_down_out + static_cast<size_t>(r) * 512 + col);
    dst[0] = __halves2half2(__float2half_rn(m0), __float2half_rn(m1));
    dst[1] = __halves2half2(__float2half_rn(m2), __float2half_rn(m3));
}

// Wide (T > 1024) layout: the result goes into yh_u in place (each warp reads its own 128-column block of one row
// before it writes that block), so the 3 x 16 MiB activation layout shrinks to 2 x 16 MiB.
__global__ void moe_bucketed_post_silu_pre_down_inplace_kernel(
    const half* __restrict__ yh_g,
    half* yh_u_io,
    const int32_t* __restrict__ sorted_eid,
    const MoeExpertDeviceEntry* __restrict__ experts,
    int mk
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= mk * 4) return;
    const int r = warp_global >> 2;
    const int b = warp_global & 3;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);

    const MoeExpertDeviceEntry& ent = experts[sorted_eid[r]];
    const half2* yg = reinterpret_cast<const half2*>(yh_g + static_cast<size_t>(r) * 512 + col);
    float g0 = __half2float(__low2half(yg[0])), g1 = __half2float(__high2half(yg[0]));
    float g2 = __half2float(__low2half(yg[1])), g3 = __half2float(__high2half(yg[1]));
    wht128_warp_f4_ops(g0, g1, g2, g3);
    const half2* sg = reinterpret_cast<const half2*>(reinterpret_cast<const half*>(ent.gate_svh) + col);
    g0 *= __half2float(__low2half(sg[0])); g1 *= __half2float(__high2half(sg[0]));
    g2 *= __half2float(__low2half(sg[1])); g3 *= __half2float(__high2half(sg[1]));

    half2* yu = reinterpret_cast<half2*>(yh_u_io + static_cast<size_t>(r) * 512 + col);
    const half2 yu0 = yu[0];
    const half2 yu1 = yu[1];
    float u0 = __half2float(__low2half(yu0)), u1 = __half2float(__high2half(yu0));
    float u2 = __half2float(__low2half(yu1)), u3 = __half2float(__high2half(yu1));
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

    yu[0] = __halves2half2(__float2half_rn(m0), __float2half_rn(m1));
    yu[1] = __halves2half2(__float2half_rn(m2), __float2half_rn(m3));
}

__global__ void f32_to_f16_vec4_kernel(
    const float* __restrict__ src_f32,
    half* __restrict__ dst_f16,
    int n_vec4
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src_f32)[i];
    half2* d2 = reinterpret_cast<half2*>(dst_f16 + static_cast<size_t>(i) * 4);
    d2[0] = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
    d2[1] = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
}

void launch_moe_top8_prefill_mma(
    const MoeWeights& moe,
    const half* x_in,
    const int32_t* top8_ids,
    const float* top8_weights,
    half* out_f16,
    void* scratch_meta,
    void* scratch_act,
    int T,
    cudaStream_t stream
) {
    const int mk = T * 8;
    const int max_tiles = (mk <= 256) ? mk : (255 + (mk - 255 + 63) / 64);

    // Metadata layout inside scratch_meta (192 KiB, supports T up to 1024 -> mk <= 8192):
    // Wide layout (1024 < T <= 2048, mk <= 16384): 264 KiB of metadata, the sorted arrays have 64 KiB each.
    const bool wide = (T > 1024);
    const size_t sorted_bytes = wide ? 65536ULL : 32768ULL;
    uint8_t* mb = static_cast<uint8_t*>(scratch_meta);
    int32_t* d_num_tiles  = reinterpret_cast<int32_t*>(mb + 0);
    MoeWorkTile* d_tiles  = reinterpret_cast<MoeWorkTile*>(mb + 256);
    int32_t* d_sorted_tok = reinterpret_cast<int32_t*>(mb + 8192);
    float* d_sorted_w     = reinterpret_cast<float*>(mb + 8192 + sorted_bytes);
    int32_t* d_sorted_eid = reinterpret_cast<int32_t*>(mb + 8192 + 2 * sorted_bytes);
    int32_t* d_sorted_k   = reinterpret_cast<int32_t*>(mb + 8192 + 3 * sorted_bytes);

    // Compact 24 MiB layout inside scratch_act (supports T up to 1024!):
    //   [0  .. 8M)  yh_g [mk, 512] half (then aliased by out_f32 [T, 2048] float OR det_out_f16 [T*8, 2048] for T<=256!)
    //   [8M .. 16M) yh_u [mk, 512] half
    //   [16M.. 24M) xh_d [mk, 512] half
    // Wide 32 MiB layout: [0 .. 16M) yh_g (then out_f32), [16M .. 32M) yh_u, and xh_d is yh_u (in-place mid kernel).
    uint8_t* ab = static_cast<uint8_t*>(scratch_act);
    half* yh_g     = reinterpret_cast<half*>(ab + (0ULL << 20));
    half* yh_u     = reinterpret_cast<half*>(ab + ((wide ? 16ULL : 8ULL) << 20));
    half* xh_d     = wide ? yh_u : reinterpret_cast<half*>(ab + (16ULL << 20));
    float* out_f32 = reinterpret_cast<float*>(ab + (0ULL << 20));

    // 1. GPU-side bucket sort into <= 64-row tiles per expert (0 host syncs!)
    KPROF_BEGIN(kp_sort, "moe.bucket_sort", stream);
    moe_bucket_sort_tiles_kernel<<<1, 256, 0, stream>>>(
        top8_ids, top8_weights, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_eid, d_sorted_k, mk
    );
    KPROF_END(kp_sort);

    // 2. BM=64 x BN=128 Fused Pre-WHT128 + Gate/Up Tensor-Core MMA (100 KiB smem carveout -> 3-4 blocks/SM!)
    static bool moe_carveout_set = false;
    if (!moe_carveout_set) {
        cudaFuncSetAttribute(moe_grouped_gate_up_fused_pre_mma_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_gate_up_fused_pre_mma_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_gate_up_fused_pre_mma_ng_kernel<5, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_gate_up_fused_pre_mma_ng_kernel<5, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_down_fused_post_mma_kernel<5, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_down_fused_post_mma_kernel<4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_down_fused_post_mma_kernel<5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(moe_grouped_down_fused_post_mma_kernel<4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        moe_carveout_set = true;
    }
    dim3 gu_grid(4, 2 * max_tiles);
    KPROF_BEGIN(kp_gu, "moe.gate_up_mma", stream);
    const int gu_ng = (moe.expert_k_x2 == 5) ? moe_gate_up_groups() : 1;
    if (gu_ng == 4) {
        moe_grouped_gate_up_fused_pre_mma_ng_kernel<5, 4><<<dim3(1, 2 * max_tiles), 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    } else if (gu_ng == 2) {
        moe_grouped_gate_up_fused_pre_mma_ng_kernel<5, 2><<<dim3(2, 2 * max_tiles), 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    } else if (moe.expert_k_x2 == 5) {
        moe_grouped_gate_up_fused_pre_mma_kernel<5><<<gu_grid, 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    } else if (moe.expert_k_x2 == 4) {
        moe_grouped_gate_up_fused_pre_mma_kernel<4><<<gu_grid, 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    } else if (moe.expert_k_x2 == 8) {
        moe_grouped_gate_up_fused_pre_mma_kernel<8><<<gu_grid, 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    } else {
        moe_grouped_gate_up_fused_pre_mma_kernel<12><<<gu_grid, 256, 0, stream>>>(
            x_in, d_num_tiles, d_tiles, d_sorted_tok, moe.experts_dev, yh_g, yh_u, max_tiles);
    }

    KPROF_END(kp_gu);
    // 3. Post-WHT128 Gate/Up + SiLU*Up + Pre-WHT128 Down -> xh_d
    const int mid_grid = (mk * 4 + 7) / 8;
    KPROF_BEGIN(kp_mid, "moe.mid_silu_wht", stream);
    if (wide) {
        moe_bucketed_post_silu_pre_down_inplace_kernel<<<mid_grid, 256, 0, stream>>>(
            yh_g, yh_u, d_sorted_eid, moe.experts_dev, mk
        );
    } else {
        moe_bucketed_post_silu_pre_down_kernel<<<mid_grid, 256, 0, stream>>>(
            yh_g, yh_u, d_sorted_eid, moe.experts_dev, xh_d, mk
        );
    }
    KPROF_END(kp_mid);

    // 4. BM=64 x BN=128 Fused Down TC MMA + Epilogue Post-WHT128
    dim3 dn_grid(16, max_tiles);
    KPROF_BEGIN(kp_dn, "moe.down_mma+sum", stream);
    if (T <= 256) {
        // 100% deterministic zero-atomicAdd path (det_out_f16 [T*8, 2048] <= 8 MiB aliases dead yh_g!)
        if (moe.expert_k_x2 == 5) {
            moe_grouped_down_fused_post_mma_kernel<5, true><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, nullptr, yh_g);
        } else if (moe.expert_k_x2 == 4) {
            moe_grouped_down_fused_post_mma_kernel<4, true><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, nullptr, yh_g);
        } else if (moe.expert_k_x2 == 8) {
            moe_grouped_down_fused_post_mma_kernel<8, true><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, nullptr, yh_g);
        } else {
            moe_grouped_down_fused_post_mma_kernel<12, true><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, nullptr, yh_g);
        }
        const int n_out = T * 2048;
        moe_weighted_sum8_kernel<<<(n_out + 255) / 256, 256, 0, stream>>>(yh_g, top8_weights, out_f16, T);
    } else {
        cudaMemsetAsync(out_f32, 0, static_cast<size_t>(T) * 2048ULL * sizeof(float), stream);
        if (moe.expert_k_x2 == 5) {
            moe_grouped_down_fused_post_mma_kernel<5, false><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, out_f32, nullptr);
        } else if (moe.expert_k_x2 == 4) {
            moe_grouped_down_fused_post_mma_kernel<4, false><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, out_f32, nullptr);
        } else if (moe.expert_k_x2 == 8) {
            moe_grouped_down_fused_post_mma_kernel<8, false><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, out_f32, nullptr);
        } else {
            moe_grouped_down_fused_post_mma_kernel<12, false><<<dn_grid, 256, 0, stream>>>(
                xh_d, d_num_tiles, d_tiles, d_sorted_tok, d_sorted_w, d_sorted_k, moe.experts_dev, out_f32, nullptr);
        }
        const int n_vec4 = T * 512;
        f32_to_f16_vec4_kernel<<<(n_vec4 + 255) / 256, 256, 0, stream>>>(out_f32, out_f16, n_vec4);
    }
    KPROF_END(kp_dn);
    exl3_counters().moe_fused += 1;
}

// =============================================================================
// Wave S1: 4-Way Multi-Slot Concurrent Fused Decode & Lossless MTP Verify Kernels
// =============================================================================
static constexpr size_t kGdnSsmLayerElems = 32ULL * 128ULL * 128ULL;
static constexpr size_t kGdnConvLayerElems = 8192ULL * 3ULL;
// The state of slot s starts at s * (GDN layers of the model) layers (30 for the production model): the kernels
// get this layer count as an argument, as the runner lays out the pools with it.
static constexpr size_t kPleConvSlotElems  = 9ULL * 8192ULL;

__global__ void ple_dilated_conv_multi_w_f32_kernel(
    float* __restrict__ streams_io,
    half* __restrict__ ple_conv_pool_io,
    const half* __restrict__ gated_val,
    const half* __restrict__ normed_conv,
    const uint16_t* __restrict__ conv_w_f16,
    const MultiSlotBatchMeta* __restrict__ meta
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y;
    if (c >= 8192 || w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    half* conv_state_io = ple_conv_pool_io + static_cast<size_t>(slot) * kPleConvSlotElems;
    const half* cw = reinterpret_cast<const half*>(conv_w_f16) + c * 4;
    const float w0 = __half2float(cw[0]), w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]), w3 = __half2float(cw[3]);
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __half2float(conv_state_io[i * 8192 + c]);
    const int row_base = w * T_w;
    for (int t = 0; t < T_w; ++t) {
        const size_t idx = static_cast<size_t>(row_base + t) * 8192 + c;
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

__global__ void ple_dilated_conv_commit_multi_w_f32_kernel(
    half* __restrict__ ple_conv_pool_io,
    const half* __restrict__ spec_normed_conv,
    const MultiSlotBatchMeta* __restrict__ meta
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y;
    if (c >= 8192 || w >= meta->num_streams) return;
    const int n_acc = meta->n_acc[w];
    if (n_acc <= 0) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    half* conv_state_io = ple_conv_pool_io + static_cast<size_t>(slot) * kPleConvSlotElems;
    half ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = conv_state_io[i * 8192 + c];
    const int row_base = w * T_w;
    for (int t = 1; t <= n_acc; ++t) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) ring[i] = ring[i + 1];
        ring[8] = spec_normed_conv[static_cast<size_t>(row_base + t) * 8192 + c];
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state_io[i * 8192 + c] = ring[i];
}

__global__ void gdn_conv1d_silu_multi_w_kernel(
    const half* __restrict__ in_qkv,
    const uint16_t* __restrict__ conv_w_bf16,
    half* __restrict__ gdn_conv_pool_io,
    half* __restrict__ out_qkv,
    int gdn_layer_idx,
    const MultiSlotBatchMeta* __restrict__ meta,
    int num_gdn_layers
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y;
    if (c >= 8192 || w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    half* state_io = gdn_conv_pool_io
        + static_cast<size_t>(slot) * static_cast<size_t>(num_gdn_layers) * kGdnConvLayerElems
        + static_cast<size_t>(gdn_layer_idx) * kGdnConvLayerElems;
    const float w0 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 0]);
    const float w1 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 1]);
    const float w2 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 2]);
    const float w3 = bf16_bits_to_f32(conv_w_bf16[c * 4 + 3]);
    float s0 = __half2float(state_io[c * 3 + 0]);
    float s1 = __half2float(state_io[c * 3 + 1]);
    float s2 = __half2float(state_io[c * 3 + 2]);
    const int row_base = w * T_w;
    for (int t = 0; t < T_w; ++t) {
        const size_t idx = static_cast<size_t>(row_base + t) * 8192 + c;
        const float x = __half2float(in_qkv[idx]);
        const float v = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        out_qkv[idx] = __float2half_rn(silu_f32(v));
        s0 = s1; s1 = s2; s2 = x;
        if (t == 0) {
            state_io[c * 3 + 0] = __float2half_rn(s0);
            state_io[c * 3 + 1] = __float2half_rn(s1);
            state_io[c * 3 + 2] = __float2half_rn(s2);
        }
    }
}

__global__ void gdn_recurrence_multi_w_f32_kernel(
    const half* __restrict__ conv_qkv,
    const half* __restrict__ in_a,
    const half* __restrict__ in_b,
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ gdn_ssm_pool_io,
    half* __restrict__ y_out,
    int gdn_layer_idx,
    const MultiSlotBatchMeta* __restrict__ meta,
    int num_gdn_layers
) {
    const int dv_blk = blockIdx.x;   // 0..3
    const int w = blockIdx.y >> 5;   // 0..W-1
    const int hv = blockIdx.y & 31;  // 0..31
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    const int tid = threadIdx.x;     // 0..255
    const int dv = dv_blk * 32 + (tid >> 3);
    const int sub = tid & 7;
    const int hk = hv >> 1;

    const float a_exp = expf(bf16_bits_to_f32(A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(dt_bias_bf16[hv]);
    const float q_scale = rsqrtf(128.0f);

    float* ssm_state = gdn_ssm_pool_io
        + static_cast<size_t>(slot) * static_cast<size_t>(num_gdn_layers) * kGdnSsmLayerElems
        + static_cast<size_t>(gdn_layer_idx) * kGdnSsmLayerElems;
    float4* s4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float4 v4 = s4[g * 8 + sub];
        st[g * 4 + 0] = v4.x; st[g * 4 + 1] = v4.y;
        st[g * 4 + 2] = v4.z; st[g * 4 + 3] = v4.w;
    }

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    const int row_base = w * T_w;
    for (int t = 0; t < T_w; ++t) {
        const int r = row_base + t;
        const half* row = conv_qkv + static_cast<size_t>(r) * 8192;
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

        const float a_val = __half2float(in_a[r * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(in_b[r * 32 + hv]));
        const float vv = __half2float(row[4096 + hv * 128 + dv]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] *= decay;
                kv_part = fmaf(st[g * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        float out_part = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int dk0 = g * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[g * 4 + j] = fmaf(sk[dk0 + j], delta, st[g * 4 + j]);
                out_part = fmaf(st[g * 4 + j], sq[dk0 + j], out_part);
            }
        }
        if (t == 0) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s4[g * 8 + sub] = make_float4(st[g * 4 + 0], st[g * 4 + 1], st[g * 4 + 2], st[g * 4 + 3]);
            }
        }
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 2);
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 4);
        if (sub == 0) {
            y_out[static_cast<size_t>(r) * 4096 + hv * 128 + dv] = __float2half_rn(out_part);
        }
        __syncthreads();
    }
}

__global__ void gdn_conv_commit_all30_multi_w_kernel(
    half* __restrict__ gdn_conv_pool_io,
    const half* __restrict__ spec_qkv_all,
    int spec_row_stride,
    const MultiSlotBatchMeta* __restrict__ meta,
    int num_gdn_layers
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int gw = blockIdx.y;
    const int w = gw / num_gdn_layers;
    const int g = gw % num_gdn_layers;
    if (c >= 8192 || w >= meta->num_streams) return;
    const int n_acc = meta->n_acc[w];
    if (n_acc <= 0) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    half* state_io = gdn_conv_pool_io
        + static_cast<size_t>(slot) * static_cast<size_t>(num_gdn_layers) * kGdnConvLayerElems
        + static_cast<size_t>(g) * kGdnConvLayerElems;
    const half* layer_qkv = spec_qkv_all + static_cast<size_t>(g) * static_cast<size_t>(spec_row_stride) * 8192ULL;
    half s0 = state_io[c * 3 + 0];
    half s1 = state_io[c * 3 + 1];
    half s2 = state_io[c * 3 + 2];
    const int row_base = w * T_w;
    for (int t = 1; t <= n_acc; ++t) {
        s0 = s1; s1 = s2;
        s2 = layer_qkv[static_cast<size_t>(row_base + t) * 8192 + c];
    }
    state_io[c * 3 + 0] = s0;
    state_io[c * 3 + 1] = s1;
    state_io[c * 3 + 2] = s2;
}

__global__ void gdn_ssm_commit_all30_multi_w_kernel(
    const GdnLayerWeightEntry* __restrict__ lw,
    float* __restrict__ gdn_ssm_pool_io,
    const half* __restrict__ spec_conv_all,
    const half* __restrict__ spec_a_all,
    const half* __restrict__ spec_b_all,
    int spec_row_stride,
    const MultiSlotBatchMeta* __restrict__ meta,
    int num_gdn_layers
) {
    const int hv = blockIdx.x >> 2;
    const int dv_blk = blockIdx.x & 3;
    const int gw = blockIdx.y;
    const int w = gw / num_gdn_layers;
    const int g = gw % num_gdn_layers;
    if (w >= meta->num_streams) return;
    const int n_acc = meta->n_acc[w];
    if (n_acc <= 0) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    const int tid = threadIdx.x;
    const int dv = dv_blk * 32 + (tid >> 3);
    const int sub = tid & 7;
    const int hk = hv >> 1;

    const float a_exp = expf(bf16_bits_to_f32(lw[g].A_log_bf16[hv]));
    const float dt_b = bf16_bits_to_f32(lw[g].dt_bias_bf16[hv]);
    float* ssm_state = gdn_ssm_pool_io
        + static_cast<size_t>(slot) * static_cast<size_t>(num_gdn_layers) * kGdnSsmLayerElems
        + static_cast<size_t>(g) * kGdnSsmLayerElems;
    float4* s4 = reinterpret_cast<float4*>(ssm_state + static_cast<size_t>(hv) * (128 * 128) + dv * 128);
    float st[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v4 = s4[i * 8 + sub];
        st[i * 4 + 0] = v4.x; st[i * 4 + 1] = v4.y;
        st[i * 4 + 2] = v4.z; st[i * 4 + 3] = v4.w;
    }

    const half* layer_conv = spec_conv_all + static_cast<size_t>(g) * static_cast<size_t>(spec_row_stride) * 8192ULL;
    const half* layer_a = spec_a_all + static_cast<size_t>(g) * static_cast<size_t>(spec_row_stride) * 32ULL;
    const half* layer_b = spec_b_all + static_cast<size_t>(g) * static_cast<size_t>(spec_row_stride) * 32ULL;

    __shared__ float sk[128];
    __shared__ float s_red_k[4];
    const int row_base = w * T_w;
    for (int t = 1; t <= n_acc; ++t) {
        const int r = row_base + t;
        const half* row = layer_conv + static_cast<size_t>(r) * 8192;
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

        const float a_val = __half2float(layer_a[r * 32 + hv]) + dt_b;
        const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        const float decay = expf(-a_exp * sp);
        const float beta = sigmoid_f32(__half2float(layer_b[r * 32 + hv]));
        const float vv = __half2float(row[4096 + hv * 128 + dv]);

        float kv_part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] *= decay;
                kv_part = fmaf(st[i * 4 + j], sk[dk0 + j], kv_part);
            }
        }
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 1);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 2);
        kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 4);
        const float delta = (vv - kv_part) * beta;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int dk0 = i * 32 + sub * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                st[i * 4 + j] = fmaf(sk[dk0 + j], delta, st[i * 4 + j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s4[i * 8 + sub] = make_float4(st[i * 4 + 0], st[i * 4 + 1], st[i * 4 + 2], st[i * 4 + 3]);
    }
}

__global__ void qsa_qkv_prep_k4v4_multi_w_kernel(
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
    const int32_t* __restrict__ block_tables_all,
    const MultiSlotBatchMeta* __restrict__ meta,
    float rope_theta,
    float eps
) {
    const int r = blockIdx.x;     // 0 .. W*T_w - 1
    const int kind = blockIdx.y;  // 0..21
    const int d = threadIdx.x;    // 0..255
    const int T_w = meta->t_per_stream;
    const int w = r / T_w;
    const int lt = r % T_w;
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int pos = meta->seq_pos[w] + lt;
    const int32_t* bt = block_tables_all + static_cast<size_t>(slot) * static_cast<size_t>(meta->block_table_stride);

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        const int h = kind;
        const half* q_src = q_proj_in + (static_cast<size_t>(r) * 16 + h) * 512;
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
        q_out[(static_cast<size_t>(r) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(r) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = bt[pos >> 4];
        const int pslot = pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + pslot) * 2 + kvh) * 144;
        float kv = __half2float(k_proj_in[(static_cast<size_t>(r) * 2 + kvh) * 256 + d]);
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
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(r) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    } else if (kind < 22 && idx_qk_in != nullptr && idx_q_out != nullptr) {
        const int ih = kind - 18;
        float iqv = (d < 128) ? __half2float(idx_qk_in[static_cast<size_t>(r) * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_sum(iqv * iqv);
        if (d < 128 && (d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0) {
            s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
        }
        __syncthreads();
        if (d < 128) s_vec[d] = iqv * s_red[0] * (1.0f + bf16_bits_to_f32(iq_norm_bf16[d]));
        __syncthreads();
        if (d < 128) apply_partial_rope_inplace(s_vec, d, 64, pos, rope_theta);
        __syncthreads();
        if (d < 128) idx_q_out[(static_cast<size_t>(r) * 4 + ih) * 128 + d] = __float2half_rn(s_vec[d]);
    }
}

// Maintain per-slot 4-token raw_k_tail & pooled BF16 pk_pool_layer across W streams!
// Persists tail ONLY after lt==0 so rejected speculative rows 1..T_w-1 never corrupt tail state;
// accepted rows 1..n_acc[w] are committed via qsa_pool_index_keys_commit_all10_multi_w_kernel.
__global__ void qsa_pool_index_keys_tail_multi_w_kernel(
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    uint16_t* __restrict__ pk_pool_layer,
    half* __restrict__ qsa_tail_pool_io,
    half* __restrict__ spec_idx_k_out,
    int qsa_layer_idx,
    int num_qsa_layers,
    const int32_t* __restrict__ block_tables_all,
    const MultiSlotBatchMeta* __restrict__ meta,
    float rope_theta,
    float eps
) {
    const int w = blockIdx.x;
    const int d = threadIdx.x;  // 0..127
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    const int32_t* bt = block_tables_all + static_cast<size_t>(slot) * static_cast<size_t>(meta->block_table_stride);
    half* tail_io = qsa_tail_pool_io
        + (static_cast<size_t>(slot) * static_cast<size_t>(num_qsa_layers) + static_cast<size_t>(qsa_layer_idx)) * (4ULL * 128ULL);

    half t0 = tail_io[0 * 128 + d];
    half t1 = tail_io[1 * 128 + d];
    half t2 = tail_io[2 * 128 + d];
    half t3 = tail_io[3 * 128 + d];

    __shared__ float s_mean[128];
    __shared__ float s_red[4];

    const int row_base = w * T_w;
    for (int lt = 0; lt < T_w; ++lt) {
        const int r = row_base + lt;
        const int pos = meta->seq_pos[w] + lt;
        const int lane4 = pos & 3;
        const half rk = idx_qk_in[static_cast<size_t>(r) * 640 + 512 + d];
        if (spec_idx_k_out != nullptr) {
            spec_idx_k_out[static_cast<size_t>(r) * 128 + d] = rk;
        }
        if (lane4 == 0) t0 = rk;
        else if (lane4 == 1) t1 = rk;
        else if (lane4 == 2) t2 = rk;
        else t3 = rk;

        if (lt == 0) {
            tail_io[lane4 * 128 + d] = rk;
        }
        if (lane4 == 3) {
            float m = 0.25f * (__half2float(t0) + __half2float(t1) + __half2float(t2) + __half2float(t3));
            float sq = warp_sum(m * m);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) {
                s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
            }
            __syncthreads();
            s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm_bf16[d]));
            __syncthreads();
            apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
            __syncthreads();
            const int page_id = bt[pos >> 4];
            const int blk_in_page = (pos & 15) >> 2;
            pk_pool_layer[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + d] = f32_to_bf16_bits(s_mean[d]);
            __syncthreads();
        }
    }
}

__global__ void qsa_pool_index_keys_commit_all10_multi_w_kernel(
    const QsaIdxCommitLayerEntry* __restrict__ entries,
    half* __restrict__ qsa_tail_pool_io,
    const half* __restrict__ spec_idx_k_all,
    int spec_row_stride,
    const int32_t* __restrict__ block_tables_all,
    const MultiSlotBatchMeta* __restrict__ meta,
    int num_trunk_qsa_layers,
    int num_qsa_layers,
    float rope_theta,
    float eps
) {
    const int q = blockIdx.x;  // 0..num_trunk_qsa_layers-1
    const int w = blockIdx.y;  // 0..W-1
    const int d = threadIdx.x; // 0..127
    if (q >= num_trunk_qsa_layers || w >= meta->num_streams) return;
    const int n_acc = meta->n_acc[w];
    if (n_acc <= 0) return;

    const int slot = meta->slot_id[w];
    const int T_w = meta->t_per_stream;
    const int32_t* bt = block_tables_all + static_cast<size_t>(slot) * static_cast<size_t>(meta->block_table_stride);
    half* tail_io = qsa_tail_pool_io
        + (static_cast<size_t>(slot) * static_cast<size_t>(num_qsa_layers) + static_cast<size_t>(q)) * (4ULL * 128ULL);
    const half* layer_idx_k = spec_idx_k_all + static_cast<size_t>(q) * static_cast<size_t>(spec_row_stride) * 128ULL;
    const uint16_t* ik_norm = entries[q].ik_norm_bf16;
    uint16_t* pk_pool = entries[q].pk_pool_layer;

    half t0 = tail_io[0 * 128 + d];
    half t1 = tail_io[1 * 128 + d];
    half t2 = tail_io[2 * 128 + d];
    half t3 = tail_io[3 * 128 + d];

    __shared__ float s_mean[128];
    __shared__ float s_red[4];

    const int row_base = w * T_w;
    for (int lt = 1; lt <= n_acc; ++lt) {
        const int pos = meta->seq_pos[w] + lt;
        const int lane4 = pos & 3;
        const half rk = layer_idx_k[static_cast<size_t>(row_base + lt) * 128 + d];
        if (lane4 == 0) t0 = rk;
        else if (lane4 == 1) t1 = rk;
        else if (lane4 == 2) t2 = rk;
        else t3 = rk;
        tail_io[lane4 * 128 + d] = rk;

        if (lane4 == 3) {
            float m = 0.25f * (__half2float(t0) + __half2float(t1) + __half2float(t2) + __half2float(t3));
            float sq = warp_sum(m * m);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) {
                s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
            }
            __syncthreads();
            s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm[d]));
            __syncthreads();
            apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
            __syncthreads();
            const int page_id = bt[pos >> 4];
            const int blk_in_page = (pos & 15) >> 2;
            pk_pool[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128 + d] = f32_to_bf16_bits(s_mean[d]);
            __syncthreads();
        }
    }
}

__global__ void qsa_attn_k4v4_paged_multi_w_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ block_tables_all,
    const int32_t* __restrict__ sel_blocks,
    half* __restrict__ out_f16,
    const MultiSlotBatchMeta* __restrict__ meta,
    int block_topk
) {
    const int r = blockIdx.x;   // 0 .. W*T_w - 1
    const int h = blockIdx.y;   // 0..15
    const int tid = threadIdx.x;
    const int T_w = meta->t_per_stream;
    const int w = r / T_w;
    const int lt = r % T_w;
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int kv_len = meta->seq_pos[w] + lt + 1;
    const int32_t* bt = block_tables_all + static_cast<size_t>(slot) * static_cast<size_t>(meta->block_table_stride);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = h >> 3;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[256];
    {
        float qv = __half2float(q_in[(static_cast<size_t>(r) * 16 + h) * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    __syncthreads();

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto attend_kv = [&](int kv_pos) {
        const int page_id = bt[kv_pos >> 4];
        const int pslot = kv_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + pslot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    };

    const bool use_sparse = (sel_blocks != nullptr) && (kv_len > block_topk * 4);
    if (!use_sparse) {
        for (int kv_pos = warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_kv(kv_pos);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(r) * static_cast<size_t>(block_topk);
        const int n_sparse_toks = block_topk * 4;
        for (int idx = warp_id; idx < n_sparse_toks; idx += 8) {
            const int blk = sb[idx >> 2];
            if (blk < 0) continue;
            const int kv_pos = blk * 4 + (idx & 3);
            if (kv_pos < kv_len) attend_kv(kv_pos);
        }
        const int tail_start = (kv_len >> 2) << 2;
        for (int kv_pos = tail_start + warp_id; kv_pos < kv_len; kv_pos += 8) {
            attend_kv(kv_pos);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) g_max = fmaxf(g_max, s_m[ww]);
    float g_l = 0.0f, g_o = 0.0f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
        if (s_l[ww] > 0.0f) {
            float sc = expf(s_m[ww] - g_max);
            g_l += s_l[ww] * sc;
            g_o += s_acc[ww][tid] * sc;
        }
    }
    const float o_rot = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float o = wht32_warp_norm(o_rot);
    const float gv = __half2float(gate_in[(static_cast<size_t>(r) * 16 + h) * 256 + tid]);
    out_f16[(static_cast<size_t>(r) * 16 + h) * 256 + tid] = __float2half_rn(o * sigmoid_f32(gv));
}

__global__ void qsa_qkv_prep_k4v4_mtp_multi_w_kernel(
    const half* __restrict__ q_proj_in,
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    half* __restrict__ q_out,
    half* __restrict__ gate_out,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ mtp_bt,
    const MultiSlotBatchMeta* __restrict__ meta,
    int step_idx,
    float rope_theta,
    float eps
) {
    const int w = blockIdx.x;
    const int kind = blockIdx.y;
    const int d = threadIdx.x;
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int ring = meta->mtp_ring_stride;
    const int rope_pos = meta->mtp_pos[w] + step_idx;
    const int store_pos = slot * ring + (rope_pos % ring);

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    if (kind < 16) {
        const int h = kind;
        const half* q_src = q_proj_in + (static_cast<size_t>(w) * 16 + h) * 512;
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        q_out[(static_cast<size_t>(w) * 16 + h) * 256 + d] = __float2half_rn(s_vec[d]);
        gate_out[(static_cast<size_t>(w) * 16 + h) * 256 + d] = g_src[d];
    } else if (kind < 18) {
        const int kvh = kind - 16;
        const int page_id = mtp_bt[store_pos >> 4];
        const int pslot = store_pos & 15;
        const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + pslot) * 2 + kvh) * 144;
        float kv = __half2float(k_proj_in[(static_cast<size_t>(w) * 2 + kvh) * 256 + d]);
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
        apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
        __syncthreads();
        quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
        __syncthreads();
        s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(w) * 2 + kvh) * 256 + d]);
        __syncthreads();
        quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
    }
}

__global__ void qsa_attn_k4v4_paged_mtp_multi_w_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ mtp_bt,
    half* __restrict__ out_f16,
    const MultiSlotBatchMeta* __restrict__ meta,
    int step_idx
) {
    const int w = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (w >= meta->num_streams) return;
    const int slot = meta->slot_id[w];
    const int ring = meta->mtp_ring_stride;
    const int kv_len = meta->mtp_pos[w] + step_idx + 1;
    const int start_pos = (kv_len > ring) ? (kv_len - ring) : 0;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = h >> 3;
    const float scale = rsqrtf(256.0f);

    __shared__ float s_q[256];
    {
        float qv = __half2float(q_in[(static_cast<size_t>(w) * 16 + h) * 256 + tid]) * scale;
        s_q[tid] = wht32_warp_norm(qv);
    }
    __syncthreads();

    const int grp = lane >> 2;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = s_q[(lane << 3) + j];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = start_pos + warp_id; kv_pos < kv_len; kv_pos += 8) {
        const int store_pos = slot * ring + (kv_pos % ring);
        const int page_id = mtp_bt[store_pos >> 4];
        const int pslot = store_pos & 15;
        const size_t off = ((static_cast<size_t>(page_id) * 16 + pslot) * 2 + kvh) * 144;
        const uint8_t* kp = k_pool + off;
        const uint8_t* vp = v_pool + off;

        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(kp + 16) + lane);
        const float k_sc = __half2float(__ldg(reinterpret_cast<const half*>(kp) + grp));
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((k_pack >> (j * 4)) & 0x0fu);
            dot = fmaf(q_reg[j], static_cast<float>(nib) - 7.5f, dot);
        }
        const float score = warp_sum(dot * k_sc);
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float p = expf(score - new_max);

        const uint32_t v_pack = __ldg(reinterpret_cast<const uint32_t*>(vp + 16) + lane);
        const float p_vsc = p * __half2float(__ldg(reinterpret_cast<const half*>(vp) + grp));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int nib = static_cast<int>((v_pack >> (j * 4)) & 0x0fu);
            acc[j] = fmaf(p_vsc, static_cast<float>(nib) - 7.5f, acc[j] * alpha);
        }
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) { s_m[warp_id] = m_max; s_l[warp_id] = l_sum; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_acc[warp_id][(lane << 3) + j] = acc[j];
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) g_max = fmaxf(g_max, s_m[ww]);
    float g_l = 0.0f, g_o = 0.0f;
    #pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
        if (s_l[ww] > 0.0f) {
            float sc = expf(s_m[ww] - g_max);
            g_l += s_l[ww] * sc;
            g_o += s_acc[ww][tid] * sc;
        }
    }
    const float o_rot = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    const float o = wht32_warp_norm(o_rot);
    const float gv = __half2float(gate_in[(static_cast<size_t>(w) * 16 + h) * 256 + tid]);
    out_f16[(static_cast<size_t>(w) * 16 + h) * 256 + tid] = __float2half_rn(o * sigmoid_f32(gv));
}

__global__ void qsa_kv_only_write_k4v4_mtp_multi_w_kernel(
    const half* __restrict__ k_proj_in,
    const half* __restrict__ v_proj_in,
    const uint16_t* __restrict__ k_norm_bf16,
    uint8_t* __restrict__ k_pool_layer,
    uint8_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ mtp_bt,
    const MultiSlotBatchMeta* __restrict__ meta,
    float rope_theta,
    float eps
) {
    const int r = blockIdx.x;
    const int kvh = blockIdx.y;
    const int d = threadIdx.x;
    const int T_w = meta->t_per_stream;
    const int w = r / T_w;
    const int lt = r % T_w;
    if (w >= meta->num_streams) return;
    if (lt > meta->n_acc[w]) return;  // only commit accepted positions 0..n_acc[w]!
    const int slot = meta->slot_id[w];
    const int ring = meta->mtp_ring_stride;
    const int rope_pos = meta->mtp_pos[w] + lt;
    const int store_pos = slot * ring + (rope_pos % ring);
    const int page_id = mtp_bt[store_pos >> 4];
    const int pslot = store_pos & 15;
    const size_t head_byte_off = ((static_cast<size_t>(page_id) * 16 + pslot) * 2 + kvh) * 144;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    float kv = __half2float(k_proj_in[(static_cast<size_t>(r) * 2 + kvh) * 256 + d]);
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
    apply_partial_rope_inplace(s_vec, d, 64, rope_pos, rope_theta);
    __syncthreads();
    quantize_head_k4_g32(s_vec, k_pool_layer + head_byte_off, d);
    __syncthreads();
    s_vec[d] = __half2float(v_proj_in[(static_cast<size_t>(r) * 2 + kvh) * 256 + d]);
    __syncthreads();
    quantize_head_k4_g32(s_vec, v_pool_layer + head_byte_off, d);
}

void launch_ple_dilated_conv_multi_w_f32(
    float* streams_f32_io, half* ple_conv_pool_io, const half* gated_val, const half* normed_conv,
    const uint16_t* conv_w_f16, const MultiSlotBatchMeta* d_meta, int W, cudaStream_t stream
) {
    ple_dilated_conv_multi_w_f32_kernel<<<dim3(8192 / 256, W), 256, 0, stream>>>(
        streams_f32_io, ple_conv_pool_io, gated_val, normed_conv, conv_w_f16, d_meta);
}

void launch_ple_dilated_conv_commit_multi_w_f32(
    half* ple_conv_pool_io, const half* spec_normed_conv, const MultiSlotBatchMeta* d_meta, int W, cudaStream_t stream
) {
    ple_dilated_conv_commit_multi_w_f32_kernel<<<dim3(8192 / 256, W), 256, 0, stream>>>(
        ple_conv_pool_io, spec_normed_conv, d_meta);
}

void launch_gdn_conv_and_ssm_multi_w_f32(
    const half* in_qkv, const uint16_t* conv_w_bf16, const half* in_a, const half* in_b,
    const uint16_t* A_log_bf16, const uint16_t* dt_bias_bf16,
    half* gdn_conv_pool_io, float* gdn_ssm_pool_io, half* conv_qkv_out, half* y_out,
    int gdn_layer_idx, const MultiSlotBatchMeta* d_meta, int W, cudaStream_t stream, int num_gdn_layers
) {
    gdn_conv1d_silu_multi_w_kernel<<<dim3(8192 / 256, W), 256, 0, stream>>>(
        in_qkv, conv_w_bf16, gdn_conv_pool_io, conv_qkv_out, gdn_layer_idx, d_meta, num_gdn_layers);
    gdn_recurrence_multi_w_f32_kernel<<<dim3(4, 32 * W), 256, 0, stream>>>(
        conv_qkv_out, in_a, in_b, A_log_bf16, dt_bias_bf16, gdn_ssm_pool_io, y_out, gdn_layer_idx, d_meta,
        num_gdn_layers);
}

void launch_gdn_commit_all30_multi_w_f32(
    const GdnLayerWeightEntry* layer_weights_dev, half* gdn_conv_pool_io, float* gdn_ssm_pool_io,
    const half* spec_qkv_all, const half* spec_conv_all, const half* spec_a_all, const half* spec_b_all,
    int spec_row_stride, const MultiSlotBatchMeta* d_meta, int num_gdn_layers, int W, cudaStream_t stream
) {
    gdn_conv_commit_all30_multi_w_kernel<<<dim3(32, num_gdn_layers * W), 256, 0, stream>>>(
        gdn_conv_pool_io, spec_qkv_all, spec_row_stride, d_meta, num_gdn_layers);
    gdn_ssm_commit_all30_multi_w_kernel<<<dim3(128, num_gdn_layers * W), 256, 0, stream>>>(
        layer_weights_dev, gdn_ssm_pool_io, spec_conv_all, spec_a_all, spec_b_all, spec_row_stride, d_meta, num_gdn_layers);
}

void launch_qsa_prep_and_write_k4v4_multi_w(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer,
    half* qsa_tail_pool_io, half* spec_idx_k_out, int qsa_layer_idx, int num_qsa_layers,
    const int32_t* block_tables_all, const MultiSlotBatchMeta* d_meta, int W, int T_w,
    float rope_theta, float eps, cudaStream_t stream
) {
    qsa_qkv_prep_k4v4_multi_w_kernel<<<dim3(W * T_w, 22), 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, idx_qk_in, q_norm_bf16, k_norm_bf16, iq_norm_bf16,
        q_out, gate_out, idx_q_out, k_pool_layer, v_pool_layer, block_tables_all, d_meta, rope_theta, eps);
    if (idx_qk_in != nullptr && pk_pool_layer != nullptr && qsa_tail_pool_io != nullptr) {
        qsa_pool_index_keys_tail_multi_w_kernel<<<W, 128, 0, stream>>>(
            idx_qk_in, ik_norm_bf16, pk_pool_layer, qsa_tail_pool_io, spec_idx_k_out,
            qsa_layer_idx, num_qsa_layers, block_tables_all, d_meta, rope_theta, eps);
    }
}

void launch_qsa_pool_index_keys_commit_all10_multi_w(
    const QsaIdxCommitLayerEntry* qsa_entries_dev, half* qsa_tail_pool_io,
    const half* spec_idx_k_all, int spec_row_stride, const int32_t* block_tables_all,
    const MultiSlotBatchMeta* d_meta, int num_trunk_qsa_layers, int num_qsa_layers, int W,
    float rope_theta, float eps, cudaStream_t stream
) {
    qsa_pool_index_keys_commit_all10_multi_w_kernel<<<dim3(num_trunk_qsa_layers, W), 128, 0, stream>>>(
        qsa_entries_dev, qsa_tail_pool_io, spec_idx_k_all, spec_row_stride, block_tables_all,
        d_meta, num_trunk_qsa_layers, num_qsa_layers, rope_theta, eps);
}

void launch_qsa_attn_k4v4_paged_multi_w(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_tables_all, const int32_t* sel_blocks, half* out_f16,
    const MultiSlotBatchMeta* d_meta, int W, int T_w, int block_topk, cudaStream_t stream
) {
    qsa_attn_k4v4_paged_multi_w_kernel<<<dim3(W * T_w, 16), 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, block_tables_all, sel_blocks, out_f16, d_meta, block_topk);
}

void launch_qsa_prep_and_write_k4v4_mtp_multi_w(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    half* q_out, half* gate_out, uint8_t* k_pool_layer, uint8_t* v_pool_layer,
    const int32_t* mtp_block_table, const MultiSlotBatchMeta* d_meta, int W, int step_idx,
    float rope_theta, float eps, cudaStream_t stream
) {
    qsa_qkv_prep_k4v4_mtp_multi_w_kernel<<<dim3(W, 18), 256, 0, stream>>>(
        q_proj_in, k_proj_in, v_proj_in, q_norm_bf16, k_norm_bf16,
        q_out, gate_out, k_pool_layer, v_pool_layer, mtp_block_table, d_meta, step_idx, rope_theta, eps);
}

void launch_qsa_attn_k4v4_paged_mtp_multi_w(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* mtp_block_table, half* out_f16, const MultiSlotBatchMeta* d_meta, int W, int step_idx,
    cudaStream_t stream
) {
    qsa_attn_k4v4_paged_mtp_multi_w_kernel<<<dim3(W, 16), 256, 0, stream>>>(
        q_in, gate_in, k_pool_layer, v_pool_layer, mtp_block_table, out_f16, d_meta, step_idx);
}

void launch_qsa_kv_only_write_k4v4_mtp_multi_w(
    const half* k_proj_in, const half* v_proj_in, const uint16_t* k_norm_bf16,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, const int32_t* mtp_block_table,
    const MultiSlotBatchMeta* d_meta, int W, int T_w, float rope_theta, float eps, cudaStream_t stream
) {
    qsa_kv_only_write_k4v4_mtp_multi_w_kernel<<<dim3(W * T_w, 2), 256, 0, stream>>>(
        k_proj_in, v_proj_in, k_norm_bf16, k_pool_layer, v_pool_layer, mtp_block_table, d_meta, rope_theta, eps);
}

// =============================================================================
// Wave S4 Part 1: Graph-Safe Static-Grid Deterministic >2K Sparse QSA Indexer
// =============================================================================
__global__ void qsa_indexer_score_devpos_kernel(
    const half* __restrict__ idx_q,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int T,
    const int32_t* __restrict__ d_pos,
    int score_stride,
    int block_topk
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.y;  // 0..7
    const int lane = threadIdx.x;     // 0..31
    if (t >= T) return;

    const int pos = *d_pos + t;
    const int kv_len = pos + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;

    // Preload all 4 indexer Q heads [4, 128] into registers ONCE per warp (5x less GMEM traffic)!
    const half* iq_base = idx_q + static_cast<size_t>(t) * 512ULL;
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = lane + (i << 5);
        q0[i] = __half2float(iq_base[0 * 128 + k]);
        q1[i] = __half2float(iq_base[1 * 128 + k]);
        q2[i] = __half2float(iq_base[2 * 128 + k]);
        q3[i] = __half2float(iq_base[3 * 128 + k]);
    }

    const int stride = gridDim.x * blockDim.y;
    float* out_row = scores + static_cast<size_t>(t) * static_cast<size_t>(score_stride);
    const float inv_s = rsqrtf(128.0f);

    for (int b = blockIdx.x * blockDim.y + warp_id; b < valid_blocks; b += stride) {
        const int page_id = block_table[b >> 2];
        const int blk_in_page = b & 3;
        const uint16_t* pk = pk_pool_layer + (static_cast<size_t>(page_id) * 4 + blk_in_page) * 128ULL;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pkv = bf16_bits_to_f32(__ldg(pk + lane + (i << 5)));
            d0 = fmaf(q0[i], pkv, d0);
            d1 = fmaf(q1[i], pkv, d1);
            d2 = fmaf(q2[i], pkv, d2);
            d3 = fmaf(q3[i], pkv, d3);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            out_row[b] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_s;
        }
    }
}

__global__ void qsa_indexer_select_topk_devpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    int T,
    const int32_t* __restrict__ d_pos,
    int score_stride,
    int block_topk
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = *d_pos + t;
    const int kv_len = pos + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;
    const float* sc = scores + static_cast<size_t>(t) * static_cast<size_t>(score_stride);
    int32_t* out = sel_blocks + static_cast<size_t>(t) * static_cast<size_t>(block_topk);
    qsa_select_topk_det_block(sc, out, valid_blocks, block_topk);
}

__global__ void qsa_indexer_score_tree_devpos_kernel(
    const half* __restrict__ idx_q,
    const half* __restrict__ idx_qk_in,
    const uint16_t* __restrict__ ik_norm_bf16,
    const half* __restrict__ raw_k_tail_io,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_table,
    float* __restrict__ scores,
    int T,
    const int32_t* __restrict__ d_pos,
    const SpecTreeMeta* __restrict__ meta,
    int score_stride,
    int block_topk,
    float rope_theta,
    float eps
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;

    const int base_pos = *d_pos;
    const int pos_t = base_pos + static_cast<int>(meta->depth[t]);
    const int kv_len = pos_t + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;
    const int shared_blocks = (base_pos + 1) >> 2;

    // Build depth->node mapping for this tree node's ancestor path (<= 16 steps).
    __shared__ int8_t s_d2n[16];
    if (warp_id == 0 && lane == 0) {
        for (int i = 0; i < 16; ++i) s_d2n[i] = 0;
        int cur = t;
        while (cur >= 0) {
            const int dp = static_cast<int>(meta->depth[cur]);
            if (dp >= 0 && dp < 16) s_d2n[dp] = static_cast<int8_t>(cur);
            cur = static_cast<int>(meta->parent[cur]);
        }
    }
    __syncthreads();

    const half* iq_base = idx_q + static_cast<size_t>(t) * 512ULL;
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = lane + (i << 5);
        q0[i] = __half2float(iq_base[0 * 128 + k]);
        q1[i] = __half2float(iq_base[1 * 128 + k]);
        q2[i] = __half2float(iq_base[2 * 128 + k]);
        q3[i] = __half2float(iq_base[3 * 128 + k]);
    }

    const int stride = gridDim.x * blockDim.y;
    float* out_row = scores + static_cast<size_t>(t) * static_cast<size_t>(score_stride);
    const float inv_s = rsqrtf(128.0f);

    for (int b = blockIdx.x * blockDim.y + warp_id; b < valid_blocks; b += stride) {
        float pk_f[4];
        if (b < shared_blocks) {
            const int page_id = block_table[b >> 2];
            const int blk_in_page = b & 3;
            const uint16_t* pk = pk_pool_layer + (static_cast<size_t>(page_id) * 4 + blk_in_page) * 128ULL;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pk_f[i] = bf16_bits_to_f32(__ldg(pk + lane + (i << 5)));
            }
        } else {
            // Compute exact pooled block key on-the-fly along node t's ancestor chain (bit-identical to Plain 1W)!
            float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lp = b * 4 + j;
                const half* src = (lp < base_pos)
                    ? (raw_k_tail_io + static_cast<size_t>(lp & 3) * 128ULL)
                    : (idx_qk_in + static_cast<size_t>(s_d2n[lp - base_pos]) * 640ULL + 512ULL);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    m[i] += __half2float(src[lane + (i << 5)]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) m[i] *= 0.25f;
            const float sq = (warp_sum(m[0] * m[0]) + warp_sum(m[1] * m[1]))
                           + (warp_sum(m[2] * m[2]) + warp_sum(m[3] * m[3]));
            const float inv = rsqrtf(sq / 128.0f + eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = lane + (i << 5);
                m[i] = m[i] * inv * (1.0f + bf16_bits_to_f32(ik_norm_bf16[k]));
            }
            // Partial RoPE on dims [0..63]: pairs (lane, lane+32) are owned by the exact same lane!
            const float inv_freq = powf(rope_theta, -static_cast<float>(2 * lane) / 64.0f);
            const float ang = static_cast<float>(b * 4) * inv_freq;
            const float cs = cosf(ang);
            const float sn = sinf(ang);
            const float r0 = m[0] * cs - m[1] * sn;
            const float r1 = m[1] * cs + m[0] * sn;
            m[0] = r0;
            m[1] = r1;
            // Exact BF16 rounding matches pk_pool_layer storage!
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pk_f[i] = bf16_bits_to_f32(f32_to_bf16_bits(m[i]));
            }
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d0 = fmaf(q0[i], pk_f[i], d0);
            d1 = fmaf(q1[i], pk_f[i], d1);
            d2 = fmaf(q2[i], pk_f[i], d2);
            d3 = fmaf(q3[i], pk_f[i], d3);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            out_row[b] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_s;
        }
    }
}

__global__ void qsa_indexer_select_topk_tree_devpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    int T,
    const int32_t* __restrict__ d_pos,
    const SpecTreeMeta* __restrict__ meta,
    int score_stride,
    int block_topk
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_t = *d_pos + static_cast<int>(meta->depth[t]);
    const int kv_len = pos_t + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;
    const float* sc = scores + static_cast<size_t>(t) * static_cast<size_t>(score_stride);
    int32_t* out = sel_blocks + static_cast<size_t>(t) * static_cast<size_t>(block_topk);
    qsa_select_topk_det_block(sc, out, valid_blocks, block_topk);
}

__global__ void qsa_indexer_score_multi_w_kernel(
    const half* __restrict__ idx_q,
    const uint16_t* __restrict__ pk_pool_layer,
    const int32_t* __restrict__ block_tables_all,
    float* __restrict__ scores,
    const MultiSlotBatchMeta* __restrict__ meta,
    int score_stride,
    int block_topk
) {
    const int r = blockIdx.y;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int T_w = meta->t_per_stream;
    const int w = r / T_w;
    const int lt = r % T_w;
    if (w >= meta->num_streams) return;

    const int pos = meta->seq_pos[w] + lt;
    const int kv_len = pos + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;
    const int slot = meta->slot_id[w];
    const int32_t* bt = block_tables_all + static_cast<size_t>(slot) * static_cast<size_t>(meta->block_table_stride);

    const half* iq_base = idx_q + static_cast<size_t>(r) * 512ULL;
    float q0[4], q1[4], q2[4], q3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = lane + (i << 5);
        q0[i] = __half2float(iq_base[0 * 128 + k]);
        q1[i] = __half2float(iq_base[1 * 128 + k]);
        q2[i] = __half2float(iq_base[2 * 128 + k]);
        q3[i] = __half2float(iq_base[3 * 128 + k]);
    }

    const int stride = gridDim.x * blockDim.y;
    float* out_row = scores + static_cast<size_t>(r) * static_cast<size_t>(score_stride);
    const float inv_s = rsqrtf(128.0f);

    for (int b = blockIdx.x * blockDim.y + warp_id; b < valid_blocks; b += stride) {
        const int page_id = bt[b >> 2];
        const int blk_in_page = b & 3;
        const uint16_t* pk = pk_pool_layer + (static_cast<size_t>(page_id) * 4 + blk_in_page) * 128ULL;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float pkv = bf16_bits_to_f32(__ldg(pk + lane + (i << 5)));
            d0 = fmaf(q0[i], pkv, d0);
            d1 = fmaf(q1[i], pkv, d1);
            d2 = fmaf(q2[i], pkv, d2);
            d3 = fmaf(q3[i], pkv, d3);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        d3 = warp_sum(d3);
        if (lane == 0) {
            out_row[b] = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * inv_s;
        }
    }
}

__global__ void qsa_indexer_select_topk_multi_w_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ sel_blocks,
    const MultiSlotBatchMeta* __restrict__ meta,
    int score_stride,
    int block_topk
) {
    const int r = blockIdx.x;
    const int T_w = meta->t_per_stream;
    const int w = r / T_w;
    const int lt = r % T_w;
    if (w >= meta->num_streams) return;
    const int pos = meta->seq_pos[w] + lt;
    const int kv_len = pos + 1;
    if (kv_len <= block_topk * 4) return;
    const int valid_blocks = kv_len >> 2;
    const float* sc = scores + static_cast<size_t>(r) * static_cast<size_t>(score_stride);
    int32_t* out = sel_blocks + static_cast<size_t>(r) * static_cast<size_t>(block_topk);
    qsa_select_topk_det_block(sc, out, valid_blocks, block_topk);
}

__global__ void qsa_pool_index_keys_commit_all10_tree_kernel(
    const QsaIdxCommitLayerEntry* __restrict__ entries,
    half* __restrict__ active_slot_qsa_tail_io,
    const half* __restrict__ spec_idx_k_all,
    int spec_row_stride,
    const int32_t* __restrict__ block_table,
    const int8_t* __restrict__ win_nodes,
    int num_trunk_qsa_layers,
    int base_pos,
    int n_acc,
    float rope_theta,
    float eps
) {
    const int q = blockIdx.x;
    const int d = threadIdx.x;  // 0..127
    if (q >= num_trunk_qsa_layers || n_acc <= 0) return;

    half* tail_io = active_slot_qsa_tail_io + static_cast<size_t>(q) * (4ULL * 128ULL);
    const half* layer_idx_k = spec_idx_k_all + static_cast<size_t>(q) * static_cast<size_t>(spec_row_stride) * 128ULL;
    const uint16_t* ik_norm = entries[q].ik_norm_bf16;
    uint16_t* pk_pool = entries[q].pk_pool_layer;

    half t0 = tail_io[0 * 128 + d];
    half t1 = tail_io[1 * 128 + d];
    half t2 = tail_io[2 * 128 + d];
    half t3 = tail_io[3 * 128 + d];

    __shared__ float s_mean[128];
    __shared__ float s_red[4];

    for (int i = 0; i < n_acc; ++i) {
        const int node = (win_nodes != nullptr) ? static_cast<int>(win_nodes[i]) : (i + 1);
        const int pos = base_pos + 1 + i;
        const int lane4 = pos & 3;
        const half rk = layer_idx_k[static_cast<size_t>(node) * 128ULL + d];
        if (lane4 == 0) t0 = rk;
        else if (lane4 == 1) t1 = rk;
        else if (lane4 == 2) t2 = rk;
        else t3 = rk;
        tail_io[lane4 * 128 + d] = rk;

        if (lane4 == 3) {
            float m = 0.25f * (__half2float(t0) + __half2float(t1) + __half2float(t2) + __half2float(t3));
            float sq = warp_sum(m * m);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / 128.0f + eps);
            __syncthreads();
            s_mean[d] = m * s_red[0] * (1.0f + bf16_bits_to_f32(ik_norm[d]));
            __syncthreads();
            apply_partial_rope_inplace(s_mean, d, 64, pos - 3, rope_theta);
            __syncthreads();
            const int page_id = block_table[pos >> 4];
            const int blk_in_page = (pos & 15) >> 2;
            pk_pool[(static_cast<size_t>(page_id) * 4 + blk_in_page) * 128ULL + d] = f32_to_bf16_bits(s_mean[d]);
            __syncthreads();
        }
    }
}

void launch_qsa_indexer_topk_devpos(
    const half* idx_q, const uint16_t* pk_pool_layer, const int32_t* block_table,
    float* scores_scratch, int32_t* sel_blocks_out,
    int T, const int32_t* d_pos, int score_stride, int block_topk, cudaStream_t stream
) {
    const int kBlocks = (T == 1) ? 64 : ((T <= 4) ? 32 : 16);
    qsa_indexer_score_devpos_kernel<<<dim3(kBlocks, T), dim3(32, 8), 0, stream>>>(
        idx_q, pk_pool_layer, block_table, scores_scratch, T, d_pos, score_stride, block_topk);
    qsa_indexer_select_topk_devpos_kernel<<<T, 256, 0, stream>>>(
        scores_scratch, sel_blocks_out, T, d_pos, score_stride, block_topk);
}

void launch_qsa_indexer_topk_tree_devpos(
    const half* idx_q, const half* idx_qk_in, const uint16_t* ik_norm_bf16,
    const half* raw_k_tail_io, const uint16_t* pk_pool_layer, const int32_t* block_table,
    float* scores_scratch, int32_t* sel_blocks_out,
    int T, const int32_t* d_pos, const SpecTreeMeta* d_meta,
    int score_stride, int block_topk, float rope_theta, float eps, cudaStream_t stream
) {
    const int kBlocks = (T <= 4) ? 32 : 16;
    qsa_indexer_score_tree_devpos_kernel<<<dim3(kBlocks, T), dim3(32, 8), 0, stream>>>(
        idx_q, idx_qk_in, ik_norm_bf16, raw_k_tail_io, pk_pool_layer, block_table,
        scores_scratch, T, d_pos, d_meta, score_stride, block_topk, rope_theta, eps);
    qsa_indexer_select_topk_tree_devpos_kernel<<<T, 256, 0, stream>>>(
        scores_scratch, sel_blocks_out, T, d_pos, d_meta, score_stride, block_topk);
}

void launch_qsa_indexer_topk_multi_w(
    const half* idx_q, const uint16_t* pk_pool_layer, const int32_t* block_tables_all,
    float* scores_scratch, int32_t* sel_blocks_out,
    const MultiSlotBatchMeta* d_meta, int W, int T_w, int score_stride, int block_topk, cudaStream_t stream
) {
    const int M = W * T_w;
    const int kBlocks = (M == 1) ? 64 : ((M <= 4) ? 32 : 16);
    qsa_indexer_score_multi_w_kernel<<<dim3(kBlocks, M), dim3(32, 8), 0, stream>>>(
        idx_q, pk_pool_layer, block_tables_all, scores_scratch, d_meta, score_stride, block_topk);
    qsa_indexer_select_topk_multi_w_kernel<<<M, 256, 0, stream>>>(
        scores_scratch, sel_blocks_out, d_meta, score_stride, block_topk);
}

void launch_qsa_pool_index_keys_commit_all10_tree(
    const QsaIdxCommitLayerEntry* qsa_entries_dev, half* active_slot_qsa_tail_io,
    const half* spec_idx_k_all, int spec_row_stride, const int32_t* block_table,
    const int8_t* d_win_nodes, int num_trunk_qsa_layers, int base_pos, int n_acc,
    float rope_theta, float eps, cudaStream_t stream
) {
    if (n_acc <= 0 || num_trunk_qsa_layers <= 0) return;
    qsa_pool_index_keys_commit_all10_tree_kernel<<<num_trunk_qsa_layers, 128, 0, stream>>>(
        qsa_entries_dev, active_slot_qsa_tail_io, spec_idx_k_all, spec_row_stride,
        block_table, d_win_nodes, num_trunk_qsa_layers, base_pos, n_acc, rope_theta, eps);
}

// =============================================================================
// Wave S4 Part 2: Exact Lossless GPU Speculative Rejection Sampling (temp > 0)
// =============================================================================
__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double u64_to_unit_f64_dev(uint64_t h) {
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, s);
    }
    return v;
}

__device__ __forceinline__ bool sp_has_penalties_dev(const GpuSamplingParams& sp) {
    return (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f) ||
           (sp.presence_penalty != 0.0f) || (sp.frequency_penalty != 0.0f);
}

// 256-thread (8-warp) block exact probability distribution computation from FP16 logits.
// Matches maxout::compute_sampling_probs mathematically (temp, top_k, min_p, top_p, penalties).
// Returns argmax token id in *out_argmax (valid for all threads after return).
__device__ void compute_sampling_probs_block(
    const half* __restrict__ logits_row,
    const uint64_t* __restrict__ active_blocks_mask,
    float* __restrict__ probs_buf,
    int V,
    const GpuSamplingParams& sp,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen,
    int32_t* out_argmax
) {
    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31

    __shared__ uint64_t smask[32];
    __shared__ float s_wmax[8];
    __shared__ int32_t s_wid[8];
    __shared__ double s_wsum[8];
    __shared__ int s_wcnt[8];
    __shared__ uint32_t s_wlo[8];
    __shared__ uint32_t s_whi[8];
    __shared__ float s_mx;
    __shared__ int32_t s_best;
    __shared__ int s_nnz;
    __shared__ double s_tot;
    __shared__ uint32_t s_lo_u, s_hi_u;
    __shared__ int s_hi_cnt;
    __shared__ double s_hi_sum;
    __shared__ float s_cval[2048];
    __shared__ int32_t s_cidx[2048];

    if (active_blocks_mask != nullptr && tid < 32) {
        smask[tid] = active_blocks_mask[tid];
    }
    __syncthreads();

    // 1. Unpack FP16 logits into probs_buf (applying optional active-block mask)
    if (active_blocks_mask == nullptr) {
        for (int i = tid; i < V; i += 256) {
            probs_buf[i] = __half2float(logits_row[i]);
        }
    } else {
        for (int i = tid; i < V; i += 256) {
            const int blk128 = i >> 7;
            const bool active = (blk128 >= 2048) || (((smask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) != 0ULL);
            probs_buf[i] = active ? __half2float(logits_row[i]) : -1e30f;
        }
    }
    __syncthreads();

    // 2. Apply optional repetition / presence / frequency penalties
    if (n_pen > 0 && pen_ids != nullptr && pen_counts != nullptr && sp_has_penalties_dev(sp)) {
        const bool do_rep = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
        for (int p = tid; p < n_pen; p += 256) {
            const int32_t id = pen_ids[p];
            const int32_t cnt = pen_counts[p];
            if (id < 0 || id >= V || cnt <= 0) continue;
            float v = probs_buf[id];
            if (v <= -1e29f) continue;
            if (do_rep) {
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
            if (sp.presence_penalty != 0.0f) v -= sp.presence_penalty;
            if (sp.frequency_penalty != 0.0f) v -= sp.frequency_penalty * static_cast<float>(cnt);
            probs_buf[id] = v;
        }
        __syncthreads();
    }

    // 3. Find exact max logit & argmax (lowest index tie-break)
    float bv = -1e30f;
    int32_t bi = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = probs_buf[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, s);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, s);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wmax[warp_id] = bv; s_wid[warp_id] = bi; }
    __syncthreads();
    if (tid == 0) {
        float v = s_wmax[0];
        int32_t id = s_wid[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_wmax[w] > v || (s_wmax[w] == v && s_wid[w] < id)) { v = s_wmax[w]; id = s_wid[w]; }
        }
        s_mx = v; s_best = id;
    }
    __syncthreads();

    const float mx = s_mx;
    const int32_t best = s_best;
    if (out_argmax != nullptr) *out_argmax = best;

    // Greedy / temperature <= 0 => exact one-hot distribution at argmax!
    if (sp.temperature <= 0.0f || !isfinite(sp.temperature)) {
        for (int i = tid; i < V; i += 256) {
            probs_buf[i] = (i == best) ? 1.0f : 0.0f;
        }
        __syncthreads();
        return;
    }

    // 4. Compute exp((logit - mx) / T) for z > -18.0f + apply min_p (since exp(0) == 1.0f!)
    const float inv_t = 1.0f / sp.temperature;
    const float minp_cut = (sp.min_p > 0.0f && isfinite(sp.min_p)) ? fminf(fmaxf(sp.min_p, 0.0f), 1.0f) : 0.0f;
    int my_nz = 0;
    double my_sum = 0.0;
    for (int i = tid; i < V; i += 256) {
        const float z = (probs_buf[i] - mx) * inv_t;
        float e = (z > -18.0f) ? expf(z) : 0.0f;
        if (e < minp_cut && i != best) e = 0.0f;
        probs_buf[i] = e;
        if (e > 0.0f) {
            ++my_nz;
            my_sum += static_cast<double>(e);
        }
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) my_nz += __shfl_xor_sync(0xffffffffu, my_nz, s);
    my_sum = warp_sum_f64(my_sum);
    if (lane == 0) { s_wcnt[warp_id] = my_nz; s_wsum[warp_id] = my_sum; }
    __syncthreads();
    if (tid == 0) {
        int c = 0;
        double sm = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { c += s_wcnt[w]; sm += s_wsum[w]; }
        s_nnz = c; s_tot = sm;
    }
    __syncthreads();

    const int n_nz = s_nnz;
    double surv_sum = s_tot;
    if (n_nz <= 1 || surv_sum <= 0.0) {
        if (tid == 0) probs_buf[best] = 1.0f;
        __syncthreads();
        return;
    }

    const double clamped_tp = isfinite(sp.top_p) ? fmin(fmax(static_cast<double>(sp.top_p), 1e-6), 1.0) : 1.0;
    const bool do_topk = (sp.top_k > 0 && sp.top_k < n_nz);
    const bool do_topp = (clamped_tp < 1.0);

    // Fast path: if no top_k and no top_p, normalize directly in 1 sweep!
    if (!do_topk && !do_topp) {
        const double inv_s = 1.0 / surv_sum;
        for (int i = tid; i < V; i += 256) {
            const float e = probs_buf[i];
            if (e > 0.0f) probs_buf[i] = static_cast<float>(static_cast<double>(e) * inv_s);
        }
        __syncthreads();
        return;
    }

    const uint32_t lane_mask = (1u << lane) - 1u;

    if (n_nz <= 2048) {
        // Shared-memory fast path (<= 2048 active candidates -> ~10 us total!)
        int packed = 0;
        for (int base = 0; base < V; base += 256) {
            const int idx = base + tid;
            const float e = (idx < V) ? probs_buf[idx] : 0.0f;
            const bool pos = (e > 0.0f);
            const uint32_t bm = __ballot_sync(0xffffffffu, pos);
            const int loff = __popc(bm & lane_mask);
            if (lane == 0) s_wcnt[warp_id] = __popc(bm);
            __syncthreads();
            int woff = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { if (w < warp_id) woff += s_wcnt[w]; }
            const int chunk_tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                                  s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (pos) {
                const int dst = packed + woff + loff;
                if (dst < 2048) { s_cval[dst] = e; s_cidx[dst] = idx; }
            }
            packed += chunk_tot;
            __syncthreads();
        }
        const int N = (packed < 2048) ? packed : 2048;

        // Optional exact top_k on s_cval[0..N-1]
        if (do_topk && sp.top_k < N) {
            uint32_t lo_v = 0xffffffffu, hi_v = 0u;
            for (int j = tid; j < N; j += 256) {
                if (s_cval[j] > 0.0f) {
                    const uint32_t u = f32_to_ordered_u32(s_cval[j]);
                    if (u < lo_v) lo_v = u;
                    if (u > hi_v) hi_v = u;
                }
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                uint32_t olo = __shfl_xor_sync(0xffffffffu, lo_v, s);
                uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi_v, s);
                if (olo < lo_v) lo_v = olo;
                if (ohi > hi_v) hi_v = ohi;
            }
            if (lane == 0) { s_wlo[warp_id] = lo_v; s_whi[warp_id] = hi_v; }
            __syncthreads();
            if (tid == 0) {
                uint32_t mn = 0xffffffffu, mxu = 0u;
                for (int w = 0; w < 8; ++w) {
                    if (s_wlo[w] < mn) mn = s_wlo[w];
                    if (s_whi[w] > mxu) mxu = s_whi[w];
                }
                s_lo_u = mn; s_hi_u = mxu; s_hi_cnt = 0;
            }
            __syncthreads();
            for (int it = 0; it < 32; ++it) {
                const uint32_t clo = s_lo_u, chi = s_hi_u;
                if (clo >= chi) break;
                const uint32_t mid = clo + ((chi - clo) >> 1);
                int c = 0;
                for (int j = tid; j < N; j += 256) {
                    if (s_cval[j] > 0.0f && f32_to_ordered_u32(s_cval[j]) > mid) ++c;
                }
                #pragma unroll
                for (int s = 16; s >= 1; s >>= 1) c += __shfl_xor_sync(0xffffffffu, c, s);
                if (lane == 0) s_wcnt[warp_id] = c;
                __syncthreads();
                if (tid == 0) {
                    int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                              s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                    if (tot > sp.top_k) s_lo_u = mid + 1u;
                    else { s_hi_u = mid; s_hi_cnt = tot; }
                }
                __syncthreads();
            }
            const uint32_t th = s_hi_u;
            const int need_eq = sp.top_k - s_hi_cnt;
            int eq_seen = 0;
            double kept_sum = 0.0;
            for (int base = 0; base < N; base += 256) {
                const int j = base + tid;
                const float v = (j < N) ? s_cval[j] : 0.0f;
                const uint32_t u = (v > 0.0f) ? f32_to_ordered_u32(v) : 0u;
                const bool is_eq = (v > 0.0f) && (u == th);
                const uint32_t bm = __ballot_sync(0xffffffffu, is_eq);
                const int loff = __popc(bm & lane_mask);
                if (lane == 0) s_wcnt[warp_id] = __popc(bm);
                __syncthreads();
                int woff = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { if (w < warp_id) woff += s_wcnt[w]; }
                const int chunk_eq = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                                     s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                if (j < N && v > 0.0f) {
                    const bool keep = (u > th) || (is_eq && (eq_seen + woff + loff < need_eq));
                    if (!keep) {
                        s_cval[j] = 0.0f;
                        probs_buf[s_cidx[j]] = 0.0f;
                    } else {
                        kept_sum += static_cast<double>(v);
                    }
                }
                eq_seen += chunk_eq;
                __syncthreads();
            }
            kept_sum = warp_sum_f64(kept_sum);
            if (lane == 0) s_wsum[warp_id] = kept_sum;
            __syncthreads();
            if (tid == 0) {
                double sm = 0.0;
                for (int w = 0; w < 8; ++w) sm += s_wsum[w];
                s_tot = sm;
            }
            __syncthreads();
            surv_sum = s_tot;
        }

        // Optional exact top_p nucleus cutoff on surviving s_cval[0..N-1]
        if (do_topp && surv_sum > 0.0) {
            const double cutoff = clamped_tp * surv_sum;
            uint32_t lo_v = 0xffffffffu, hi_v = 0u;
            for (int j = tid; j < N; j += 256) {
                if (s_cval[j] > 0.0f) {
                    const uint32_t u = f32_to_ordered_u32(s_cval[j]);
                    if (u < lo_v) lo_v = u;
                    if (u > hi_v) hi_v = u;
                }
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                uint32_t olo = __shfl_xor_sync(0xffffffffu, lo_v, s);
                uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi_v, s);
                if (olo < lo_v) lo_v = olo;
                if (ohi > hi_v) hi_v = ohi;
            }
            if (lane == 0) { s_wlo[warp_id] = lo_v; s_whi[warp_id] = hi_v; }
            __syncthreads();
            if (tid == 0) {
                uint32_t mn = 0xffffffffu, mxu = 0u;
                for (int w = 0; w < 8; ++w) {
                    if (s_wlo[w] < mn) mn = s_wlo[w];
                    if (s_whi[w] > mxu) mxu = s_whi[w];
                }
                s_lo_u = mn; s_hi_u = mxu; s_hi_sum = 0.0;
            }
            __syncthreads();
            for (int it = 0; it < 32; ++it) {
                const uint32_t clo = s_lo_u, chi = s_hi_u;
                if (clo >= chi) break;
                const uint32_t mid = clo + ((chi - clo) >> 1);
                double sm = 0.0;
                for (int j = tid; j < N; j += 256) {
                    const float v = s_cval[j];
                    if (v > 0.0f && f32_to_ordered_u32(v) > mid) sm += static_cast<double>(v);
                }
                sm = warp_sum_f64(sm);
                if (lane == 0) s_wsum[warp_id] = sm;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    for (int w = 0; w < 8; ++w) tot += s_wsum[w];
                    if (tot >= cutoff) s_lo_u = mid + 1u;
                    else { s_hi_u = mid; s_hi_sum = tot; }
                }
                __syncthreads();
            }
            const uint32_t th = s_hi_u;
            const double sum_gt = s_hi_sum;
            const float v_eq_f = __uint_as_float(th ^ 0x80000000u);
            const double v_eq = static_cast<double>(v_eq_f);
            int need_eq = (v_eq > 0.0) ? static_cast<int>(ceil((cutoff - sum_gt) / v_eq)) : N;
            if (need_eq < 1) need_eq = 1;
            if (need_eq > N) need_eq = N;
            if (v_eq > 0.0) {
                while (need_eq > 1 && sum_gt + static_cast<double>(need_eq - 1) * v_eq >= cutoff) --need_eq;
                while (need_eq < N && sum_gt + static_cast<double>(need_eq) * v_eq < cutoff) ++need_eq;
            }

            int eq_seen = 0;
            double kept_sum = 0.0;
            for (int base = 0; base < N; base += 256) {
                const int j = base + tid;
                const float v = (j < N) ? s_cval[j] : 0.0f;
                const uint32_t u = (v > 0.0f) ? f32_to_ordered_u32(v) : 0u;
                const bool is_eq = (v > 0.0f) && (u == th);
                const uint32_t bm = __ballot_sync(0xffffffffu, is_eq);
                const int loff = __popc(bm & lane_mask);
                if (lane == 0) s_wcnt[warp_id] = __popc(bm);
                __syncthreads();
                int woff = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) { if (w < warp_id) woff += s_wcnt[w]; }
                const int chunk_eq = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                                     s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                if (j < N && v > 0.0f) {
                    const bool keep = (u > th) || (is_eq && (eq_seen + woff + loff < need_eq));
                    if (!keep) {
                        s_cval[j] = 0.0f;
                        probs_buf[s_cidx[j]] = 0.0f;
                    } else {
                        kept_sum += static_cast<double>(v);
                    }
                }
                eq_seen += chunk_eq;
                __syncthreads();
            }
            kept_sum = warp_sum_f64(kept_sum);
            if (lane == 0) s_wsum[warp_id] = kept_sum;
            __syncthreads();
            if (tid == 0) {
                double sm = 0.0;
                for (int w = 0; w < 8; ++w) sm += s_wsum[w];
                s_tot = sm;
            }
            __syncthreads();
            surv_sum = s_tot;
        }

        // Write final normalized probabilities for surviving candidates!
        const double inv_s = (surv_sum > 0.0) ? (1.0 / surv_sum) : 1.0;
        for (int j = tid; j < N; j += 256) {
            if (s_cval[j] > 0.0f) {
                probs_buf[s_cidx[j]] = static_cast<float>(static_cast<double>(s_cval[j]) * inv_s);
            }
        }
        __syncthreads();
        return;
    }

    // Full-vocab exact fallback (for very high temperature with > 2048 nonzero candidates)
    if (do_topk) {
        uint32_t lo_v = 0xffffffffu, hi_v = 0u;
        for (int i = tid; i < V; i += 256) {
            const float v = probs_buf[i];
            if (v > 0.0f) {
                const uint32_t u = f32_to_ordered_u32(v);
                if (u < lo_v) lo_v = u;
                if (u > hi_v) hi_v = u;
            }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            uint32_t olo = __shfl_xor_sync(0xffffffffu, lo_v, s);
            uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi_v, s);
            if (olo < lo_v) lo_v = olo;
            if (ohi > hi_v) hi_v = ohi;
        }
        if (lane == 0) { s_wlo[warp_id] = lo_v; s_whi[warp_id] = hi_v; }
        __syncthreads();
        if (tid == 0) {
            uint32_t mn = 0xffffffffu, mxu = 0u;
            for (int w = 0; w < 8; ++w) {
                if (s_wlo[w] < mn) mn = s_wlo[w];
                if (s_whi[w] > mxu) mxu = s_whi[w];
            }
            s_lo_u = mn; s_hi_u = mxu; s_hi_cnt = 0;
        }
        __syncthreads();
        for (int it = 0; it < 32; ++it) {
            const uint32_t clo = s_lo_u, chi = s_hi_u;
            if (clo >= chi) break;
            const uint32_t mid = clo + ((chi - clo) >> 1);
            int c = 0;
            for (int i = tid; i < V; i += 256) {
                const float v = probs_buf[i];
                if (v > 0.0f && f32_to_ordered_u32(v) > mid) ++c;
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) c += __shfl_xor_sync(0xffffffffu, c, s);
            if (lane == 0) s_wcnt[warp_id] = c;
            __syncthreads();
            if (tid == 0) {
                int tot = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                          s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
                if (tot > sp.top_k) s_lo_u = mid + 1u;
                else { s_hi_u = mid; s_hi_cnt = tot; }
            }
            __syncthreads();
        }
        const uint32_t th = s_hi_u;
        const int need_eq = sp.top_k - s_hi_cnt;
        int eq_seen = 0;
        double kept_sum = 0.0;
        for (int base = 0; base < V; base += 256) {
            const int i = base + tid;
            const float v = (i < V) ? probs_buf[i] : 0.0f;
            const uint32_t u = (v > 0.0f) ? f32_to_ordered_u32(v) : 0u;
            const bool is_eq = (v > 0.0f) && (u == th);
            const uint32_t bm = __ballot_sync(0xffffffffu, is_eq);
            const int loff = __popc(bm & lane_mask);
            if (lane == 0) s_wcnt[warp_id] = __popc(bm);
            __syncthreads();
            int woff = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { if (w < warp_id) woff += s_wcnt[w]; }
            const int chunk_eq = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                                 s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (i < V && v > 0.0f) {
                const bool keep = (u > th) || (is_eq && (eq_seen + woff + loff < need_eq));
                if (!keep) probs_buf[i] = 0.0f;
                else kept_sum += static_cast<double>(v);
            }
            eq_seen += chunk_eq;
            __syncthreads();
        }
        kept_sum = warp_sum_f64(kept_sum);
        if (lane == 0) s_wsum[warp_id] = kept_sum;
        __syncthreads();
        if (tid == 0) {
            double sm = 0.0;
            for (int w = 0; w < 8; ++w) sm += s_wsum[w];
            s_tot = sm;
        }
        __syncthreads();
        surv_sum = s_tot;
    }

    if (do_topp && surv_sum > 0.0) {
        const double cutoff = clamped_tp * surv_sum;
        uint32_t lo_v = 0xffffffffu, hi_v = 0u;
        for (int i = tid; i < V; i += 256) {
            const float v = probs_buf[i];
            if (v > 0.0f) {
                const uint32_t u = f32_to_ordered_u32(v);
                if (u < lo_v) lo_v = u;
                if (u > hi_v) hi_v = u;
            }
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            uint32_t olo = __shfl_xor_sync(0xffffffffu, lo_v, s);
            uint32_t ohi = __shfl_xor_sync(0xffffffffu, hi_v, s);
            if (olo < lo_v) lo_v = olo;
            if (ohi > hi_v) hi_v = ohi;
        }
        if (lane == 0) { s_wlo[warp_id] = lo_v; s_whi[warp_id] = hi_v; }
        __syncthreads();
        if (tid == 0) {
            uint32_t mn = 0xffffffffu, mxu = 0u;
            for (int w = 0; w < 8; ++w) {
                if (s_wlo[w] < mn) mn = s_wlo[w];
                if (s_whi[w] > mxu) mxu = s_whi[w];
            }
            s_lo_u = mn; s_hi_u = mxu; s_hi_sum = 0.0;
        }
        __syncthreads();
        for (int it = 0; it < 32; ++it) {
            const uint32_t clo = s_lo_u, chi = s_hi_u;
            if (clo >= chi) break;
            const uint32_t mid = clo + ((chi - clo) >> 1);
            double sm = 0.0;
            for (int i = tid; i < V; i += 256) {
                const float v = probs_buf[i];
                if (v > 0.0f && f32_to_ordered_u32(v) > mid) sm += static_cast<double>(v);
            }
            sm = warp_sum_f64(sm);
            if (lane == 0) s_wsum[warp_id] = sm;
            __syncthreads();
            if (tid == 0) {
                double tot = 0.0;
                for (int w = 0; w < 8; ++w) tot += s_wsum[w];
                if (tot >= cutoff) s_lo_u = mid + 1u;
                else { s_hi_u = mid; s_hi_sum = tot; }
            }
            __syncthreads();
        }
        const uint32_t th = s_hi_u;
        const double sum_gt = s_hi_sum;
        const double v_eq = static_cast<double>(__uint_as_float(th ^ 0x80000000u));
        int need_eq = (v_eq > 0.0) ? static_cast<int>(ceil((cutoff - sum_gt) / v_eq)) : V;
        if (need_eq < 1) need_eq = 1;
        if (need_eq > V) need_eq = V;
        if (v_eq > 0.0) {
            while (need_eq > 1 && sum_gt + static_cast<double>(need_eq - 1) * v_eq >= cutoff) --need_eq;
            while (need_eq < V && sum_gt + static_cast<double>(need_eq) * v_eq < cutoff) ++need_eq;
        }

        int eq_seen = 0;
        double kept_sum = 0.0;
        for (int base = 0; base < V; base += 256) {
            const int i = base + tid;
            const float v = (i < V) ? probs_buf[i] : 0.0f;
            const uint32_t u = (v > 0.0f) ? f32_to_ordered_u32(v) : 0u;
            const bool is_eq = (v > 0.0f) && (u == th);
            const uint32_t bm = __ballot_sync(0xffffffffu, is_eq);
            const int loff = __popc(bm & lane_mask);
            if (lane == 0) s_wcnt[warp_id] = __popc(bm);
            __syncthreads();
            int woff = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { if (w < warp_id) woff += s_wcnt[w]; }
            const int chunk_eq = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3] +
                                 s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
            if (i < V && v > 0.0f) {
                const bool keep = (u > th) || (is_eq && (eq_seen + woff + loff < need_eq));
                if (!keep) probs_buf[i] = 0.0f;
                else kept_sum += static_cast<double>(v);
            }
            eq_seen += chunk_eq;
            __syncthreads();
        }
        kept_sum = warp_sum_f64(kept_sum);
        if (lane == 0) s_wsum[warp_id] = kept_sum;
        __syncthreads();
        if (tid == 0) {
            double sm = 0.0;
            for (int w = 0; w < 8; ++w) sm += s_wsum[w];
            s_tot = sm;
        }
        __syncthreads();
        surv_sum = s_tot;
    }

    const double inv_s = (surv_sum > 0.0) ? (1.0 / surv_sum) : 1.0;
    for (int i = tid; i < V; i += 256) {
        const float e = probs_buf[i];
        if (e > 0.0f) probs_buf[i] = static_cast<float>(static_cast<double>(e) * inv_s);
    }
    __syncthreads();
}

// 256-thread (8-warp) block exact coalesced contiguous-chunk CDF sampler from non-negative weights `probs[0..V-1]`.
__device__ int32_t sample_from_probs_block(
    const float* __restrict__ probs,
    double total_sum,
    int V,
    double u01
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;  // 0..7
    const int lane = tid & 31;     // 0..31

    __shared__ double s_wsum[8];
    __shared__ int32_t s_wlast[8];
    __shared__ int s_win_warp;
    __shared__ double s_rem_target;
    __shared__ int32_t s_result;

    const int chunk = (V + 7) >> 3;
    const int start = warp_id * chunk;
    const int end = (start + chunk < V) ? (start + chunk) : V;

    double wsum = 0.0;
    int32_t wlast = -1;
    for (int i = start + lane; i < end; i += 32) {
        const float p = probs[i];
        if (p > 0.0f) {
            wsum += static_cast<double>(p);
            if (i > wlast) wlast = i;
        }
    }
    wsum = warp_sum_f64(wsum);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        int32_t ol = __shfl_xor_sync(0xffffffffu, wlast, s);
        if (ol > wlast) wlast = ol;
    }
    if (lane == 0) {
        s_wsum[warp_id] = wsum;
        s_wlast[warp_id] = wlast;
    }
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        int32_t last_nz = 0;
        for (int w = 0; w < 8; ++w) {
            tot += s_wsum[w];
            if (s_wlast[w] >= 0) last_nz = s_wlast[w];
        }
        const double eff_tot = (tot > 0.0) ? tot : total_sum;
        const double target = u01 * eff_tot;
        double acc = 0.0;
        int ww = -1;
        for (int w = 0; w < 8; ++w) {
            if (s_wsum[w] > 0.0 && acc + s_wsum[w] >= target) {
                ww = w;
                s_rem_target = target - acc;
                break;
            }
            acc += s_wsum[w];
        }
        s_win_warp = ww;
        s_result = last_nz;
    }
    __syncthreads();

    if (warp_id == s_win_warp) {
        const double rem = s_rem_target;
        double acc = 0.0;
        for (int base = start; base < end; base += 32) {
            const int idx = base + lane;
            const double v = (idx < end) ? static_cast<double>(probs[idx]) : 0.0;
            double inc = v;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const double up = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += up;
            }
            const double tile_tot = __shfl_sync(0xffffffffu, inc, 31);
            if (acc + tile_tot >= rem) {
                const bool hit = (idx < end) && (v > 0.0) && (acc + inc >= rem);
                const uint32_t hm = __ballot_sync(0xffffffffu, hit);
                if (hm != 0u) {
                    const int win_lane = __ffs(hm) - 1;
                    if (lane == win_lane) s_result = idx;
                    break;
                }
            }
            acc += tile_tot;
        }
    }
    __syncthreads();
    return s_result;
}

__global__ void __launch_bounds__(256, 1) mtp_sample_draft_step_multi_w_kernel(
    const half* __restrict__ logits_f16,
    const uint64_t* __restrict__ active_blocks_mask,
    float* __restrict__ draft_probs_out,
    int32_t* __restrict__ out_draft_tokens,
    const MultiSlotSampleMeta* __restrict__ smeta,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int step_k
) {
    const int w = blockIdx.x;
    if (w >= smeta->num_streams) return;
    const int V = smeta->vocab_size;
    const GpuSamplingParams sp = smeta->sp[w];
    const half* lrow = logits_f16 + static_cast<size_t>(w) * static_cast<size_t>(V);
    float* qrow = draft_probs_out + static_cast<size_t>(w) * static_cast<size_t>(V);
    const int32_t* pids = (pen_ids != nullptr) ? (pen_ids + static_cast<size_t>(w) * static_cast<size_t>(smeta->pen_stride)) : nullptr;
    const int32_t* pcnts = (pen_counts != nullptr) ? (pen_counts + static_cast<size_t>(w) * static_cast<size_t>(smeta->pen_stride)) : nullptr;

    int32_t argmax_tok = 0;
    compute_sampling_probs_block(lrow, active_blocks_mask, qrow, V, sp, pids, pcnts, smeta->pen_count[w], &argmax_tok);

    int32_t chosen = argmax_tok;
    if (sp.temperature > 0.0f && isfinite(sp.temperature)) {
        const uint64_t salt = smeta->step_salt[w] + static_cast<uint64_t>(step_k) + 1ULL;
        const double u = u64_to_unit_f64_dev(splitmix64_dev(sp.seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL)));
        chosen = sample_from_probs_block(qrow, 1.0, V, u);
    }
    if (threadIdx.x == 0) {
        out_draft_tokens[w] = chosen;
    }
}

__global__ void __launch_bounds__(256, 1) spec_verify_reject_multi_w_kernel(
    const half* __restrict__ verify_logits_f16,
    const float* __restrict__ draft_probs_all,
    const int32_t* __restrict__ batch_tokens,
    float* __restrict__ target_probs_scratch,
    int32_t* __restrict__ pen_ids_io,
    int32_t* __restrict__ pen_counts_io,
    int32_t* __restrict__ out_emitted,
    int32_t* __restrict__ out_n_acc,
    const MultiSlotSampleMeta* __restrict__ smeta
) {
    const int w = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (w >= smeta->num_streams) return;

    const int K = smeta->k_draft;
    const int T_w = K + 1;
    const int V = smeta->vocab_size;
    const int W = smeta->num_streams;
    const GpuSamplingParams sp = smeta->sp[w];
    const bool is_greedy = (sp.temperature <= 0.0f || !isfinite(sp.temperature)) && !sp_has_penalties_dev(sp);
    const bool has_pen = sp_has_penalties_dev(sp);
    const bool is_delta = (smeta->draft_is_delta[w] != 0);

    float* p_buf = target_probs_scratch + static_cast<size_t>(w) * static_cast<size_t>(V);
    int32_t* pids = (pen_ids_io != nullptr) ? (pen_ids_io + static_cast<size_t>(w) * static_cast<size_t>(smeta->pen_stride)) : nullptr;
    int32_t* pcnts = (pen_counts_io != nullptr) ? (pen_counts_io + static_cast<size_t>(w) * static_cast<size_t>(smeta->pen_stride)) : nullptr;

    __shared__ int s_pen_n;
    __shared__ int s_stop;
    __shared__ double s_wsum[8];
    __shared__ double s_res_sum;
    __shared__ int s_n_acc;

    if (tid == 0) {
        s_pen_n = smeta->pen_count[w];
        s_stop = 0;
        s_n_acc = 0;
    }
    __syncthreads();

    for (int k = 0; k <= K; ++k) {
        if (s_stop) break;
        const int row = w * T_w + k;
        const half* lrow = verify_logits_f16 + static_cast<size_t>(row) * static_cast<size_t>(V);

        int32_t argmax_tok = 0;
        compute_sampling_probs_block(lrow, nullptr, p_buf, V, sp, pids, pcnts, s_pen_n, &argmax_tok);

        const uint64_t salt = smeta->step_salt[w] + static_cast<uint64_t>(k) + 1ULL;
        if (k < K) {
            const int32_t draft_tok = batch_tokens[w * T_w + k + 1];
            if (is_greedy) {
                if (tid == 0) {
                    out_emitted[w * T_w + k] = argmax_tok;
                    if (argmax_tok == draft_tok) {
                        s_n_acc += 1;
                    } else {
                        s_stop = 1;
                    }
                }
                __syncthreads();
                continue;
            }

            const float* qrow = (!is_delta && draft_probs_all != nullptr)
                ? (draft_probs_all + static_cast<size_t>(k * W + w) * static_cast<size_t>(V))
                : nullptr;

            __shared__ int s_accepted;
            if (tid == 0) {
                const double px = (draft_tok >= 0 && draft_tok < V) ? static_cast<double>(p_buf[draft_tok]) : 0.0;
                const double qx = (qrow != nullptr && draft_tok >= 0 && draft_tok < V)
                    ? static_cast<double>(qrow[draft_tok]) : 1.0;
                const double acc_prob = (qx > 0.0) ? fmin(1.0, px / qx) : 0.0;
                const double u_acc = u64_to_unit_f64_dev(
                    splitmix64_dev(sp.seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0x94D049BB133111EBULL)));
                if (u_acc < acc_prob) {
                    s_accepted = 1;
                    out_emitted[w * T_w + k] = draft_tok;
                    s_n_acc += 1;
                    if (has_pen && pids != nullptr && pcnts != nullptr) {
                        bool found = false;
                        for (int pi = 0; pi < s_pen_n; ++pi) {
                            if (pids[pi] == draft_tok) {
                                pcnts[pi] += 1;
                                found = true;
                                break;
                            }
                        }
                        if (!found && s_pen_n < smeta->pen_stride) {
                            pids[s_pen_n] = draft_tok;
                            pcnts[s_pen_n] = 1;
                            s_pen_n += 1;
                        }
                    }
                } else {
                    s_accepted = 0;
                }
            }
            __syncthreads();

            if (!s_accepted) {
                // Exact residual distribution norm(max(0, p - q)) computed in-place in p_buf!
                double rsum = 0.0;
                if (qrow != nullptr) {
                    for (int i = tid; i < V; i += 256) {
                        const double diff = static_cast<double>(p_buf[i]) - static_cast<double>(qrow[i]);
                        const float rv = (diff > 0.0) ? static_cast<float>(diff) : 0.0f;
                        p_buf[i] = rv;
                        if (rv > 0.0f) rsum += static_cast<double>(rv);
                    }
                } else {
                    for (int i = tid; i < V; i += 256) {
                        if (i == draft_tok) {
                            p_buf[i] = 0.0f;
                        } else {
                            const float pv = p_buf[i];
                            if (pv > 0.0f) rsum += static_cast<double>(pv);
                        }
                    }
                }
                rsum = warp_sum_f64(rsum);
                if (lane == 0) s_wsum[warp_id] = rsum;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    for (int ww = 0; ww < 8; ++ww) tot += s_wsum[ww];
                    s_res_sum = tot;
                }
                __syncthreads();

                int32_t repl = argmax_tok;
                if (s_res_sum > 1e-12) {
                    const double u_res = u64_to_unit_f64_dev(
                        splitmix64_dev(sp.seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)));
                    repl = sample_from_probs_block(p_buf, s_res_sum, V, u_res);
                } else if (qrow != nullptr) {
                    // TVD(p, q) == s_res_sum <= 1e-12 => q == p everywhere; sample directly from qrow!
                    const double u_fb = u64_to_unit_f64_dev(
                        splitmix64_dev(sp.seed ^ ((salt ^ 0x5555555555555555ULL) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)));
                    repl = sample_from_probs_block(qrow, 1.0, V, u_fb);
                } else {
                    // Delta q(draft_tok) == 1 and sum_{i!=draft_tok} p[i] <= 1e-12 => p(draft_tok) == 1.
                    repl = draft_tok;
                }
                if (tid == 0) {
                    out_emitted[w * T_w + k] = repl;
                    s_stop = 1;
                }
                __syncthreads();
            }
        } else {
            // All K drafts accepted => sample bonus token from exact target distribution p_K!
            int32_t bonus = argmax_tok;
            if (!is_greedy && sp.temperature > 0.0f && isfinite(sp.temperature)) {
                const double u_bon = u64_to_unit_f64_dev(
                    splitmix64_dev(sp.seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)));
                bonus = sample_from_probs_block(p_buf, 1.0, V, u_bon);
            }
            if (tid == 0) {
                out_emitted[w * T_w + K] = bonus;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        out_n_acc[w] = s_n_acc;
    }
}

__global__ void __launch_bounds__(256, 1) compute_sampling_probs_f16_kernel(
    const half* __restrict__ logits_f16,
    float* __restrict__ probs_out,
    int V,
    GpuSamplingParams sp,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_counts,
    int n_pen
) {
    int32_t dummy = 0;
    compute_sampling_probs_block(logits_f16, nullptr, probs_out, V, sp, pen_ids, pen_counts, n_pen, &dummy);
}

__global__ void test_spec_rejection_mc_kernel(
    const float* __restrict__ target_p,
    const float* __restrict__ draft_q,
    int32_t fixed_draft_tok,
    int V,
    int num_trials,
    uint64_t seed,
    int32_t* __restrict__ out_hist,
    int32_t* __restrict__ out_accepts
) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int t = gid; t < num_trials; t += stride) {
        const uint64_t salt = static_cast<uint64_t>(t + 1);
        int32_t dtok = fixed_draft_tok;
        if (draft_q != nullptr) {
            const double ud = u64_to_unit_f64_dev(
                splitmix64_dev(seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL)));
            double acc = 0.0;
            dtok = V - 1;
            for (int i = 0; i < V; ++i) {
                acc += static_cast<double>(draft_q[i]);
                if (acc >= ud) { dtok = i; break; }
            }
        }
        const double px = static_cast<double>(target_p[dtok]);
        const double qx = (draft_q != nullptr) ? static_cast<double>(draft_q[dtok]) : 1.0;
        const double acc_prob = (qx > 0.0) ? fmin(1.0, px / qx) : 0.0;
        const double u_acc = u64_to_unit_f64_dev(
            splitmix64_dev(seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0x94D049BB133111EBULL)));
        int32_t emitted = dtok;
        if (u_acc < acc_prob) {
            atomicAdd(out_accepts, 1);
        } else {
            double rsum = 0.0;
            for (int i = 0; i < V; ++i) {
                const double qv = (draft_q != nullptr) ? static_cast<double>(draft_q[i]) : ((i == dtok) ? 1.0 : 0.0);
                const double diff = static_cast<double>(target_p[i]) - qv;
                if (diff > 0.0) rsum += diff;
            }
            const double u_res = u64_to_unit_f64_dev(
                splitmix64_dev(seed ^ (salt * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)));
            if (rsum > 1e-12) {
                const double tgt = u_res * rsum;
                double acc = 0.0;
                emitted = V - 1;
                for (int i = 0; i < V; ++i) {
                    const double qv = (draft_q != nullptr) ? static_cast<double>(draft_q[i]) : ((i == dtok) ? 1.0 : 0.0);
                    const double diff = static_cast<double>(target_p[i]) - qv;
                    if (diff > 0.0) {
                        acc += diff;
                        if (acc >= tgt) { emitted = i; break; }
                    }
                }
            }
        }
        if (emitted >= 0 && emitted < V) atomicAdd(out_hist + emitted, 1);
    }
}

void launch_mtp_sample_draft_step_multi_w(
    const half* logits_f16, const uint64_t* active_blocks_mask,
    float* draft_probs_out, int32_t* out_draft_tokens,
    const MultiSlotSampleMeta* d_smeta, const int32_t* pen_ids, const int32_t* pen_counts,
    int W, int step_k, cudaStream_t stream
) {
    mtp_sample_draft_step_multi_w_kernel<<<W, 256, 0, stream>>>(
        logits_f16, active_blocks_mask, draft_probs_out, out_draft_tokens, d_smeta, pen_ids, pen_counts, step_k);
}

void launch_spec_verify_reject_multi_w(
    const half* verify_logits_f16, const float* draft_probs_all, const int32_t* batch_tokens,
    float* target_probs_scratch, int32_t* pen_ids_io, int32_t* pen_counts_io,
    int32_t* out_emitted, int32_t* out_n_acc, const MultiSlotSampleMeta* d_smeta,
    int W, cudaStream_t stream
) {
    spec_verify_reject_multi_w_kernel<<<W, 256, 0, stream>>>(
        verify_logits_f16, draft_probs_all, batch_tokens, target_probs_scratch,
        pen_ids_io, pen_counts_io, out_emitted, out_n_acc, d_smeta);
}

void launch_compute_sampling_probs_f16(
    const half* logits_f16, float* probs_out, int vocab_size,
    const GpuSamplingParams& sp, const int32_t* pen_ids, const int32_t* pen_counts, int n_pen,
    cudaStream_t stream
) {
    compute_sampling_probs_f16_kernel<<<1, 256, 0, stream>>>(
        logits_f16, probs_out, vocab_size, sp, pen_ids, pen_counts, n_pen);
}

void launch_test_spec_rejection_mc(
    const float* d_target_probs, const float* d_draft_probs, int32_t fixed_draft_tok,
    int V, int num_trials, uint64_t seed, int32_t* d_out_hist, int32_t* d_out_accepts,
    cudaStream_t stream
) {
    test_spec_rejection_mc_kernel<<<256, 256, 0, stream>>>(
        d_target_probs, d_draft_probs, fixed_draft_tok, V, num_trials, seed, d_out_hist, d_out_accepts);
}

}  // namespace qwen4
