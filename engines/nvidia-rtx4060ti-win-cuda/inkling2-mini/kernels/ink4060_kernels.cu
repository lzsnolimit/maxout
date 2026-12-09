#include "ink4060_kernels.cuh"
#include "format/ik4060_format.hpp"

#include <cmath>

namespace ink4060 {

namespace {

__device__ __forceinline__ float bf_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Branchless register-only NF3 decode (ZERO constant-memory replay stall!).
// Symmetric Lloyd-Max centroids matching kNf3Levels[0..7] bit-for-bit.
__device__ __forceinline__ float nf3_decode_reg(uint32_t q) {
    const uint32_t neg = (q & 4u) ? 0u : 1u;
    const uint32_t m = (q & 3u) ^ (neg ? 3u : 0u);
    const float lo = (m & 1u) ? 0.3489056f : 0.1128678f;
    const float hi = (m & 1u) ? 1.0000000f : 0.6197732f;
    const float mag = (m & 2u) ? hi : lo;
    return neg ? -mag : mag;
}

__device__ __forceinline__ float e2m1_dev(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u;
    const uint32_t m = n & 1u;
    if (!e) return __uint_as_float(s | (m ? 0x3f000000u : 0u));
    return __uint_as_float(s | ((e + 126u) << 23) | (m << 22));
}

__device__ __forceinline__ float e4m3_dev(uint32_t n) {
    const uint32_t s = (n & 128u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u;
    const uint32_t m = n & 7u;
    if (e == 15u && m == 7u) return __uint_as_float(s | 0x7fc00000u);
    if (!e) return (s ? -1.0f : 1.0f) * static_cast<float>(m) * 0.001953125f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int WIDTH>
__device__ __forceinline__ float subwarp_sum(float v, unsigned sub_mask) {
#pragma unroll
    for (int o = WIDTH >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(sub_mask, v, o, WIDTH);
    return v;
}

template <int WIDTH>
__device__ __forceinline__ float dot_nvfp4_row_subwarp(
    const float* __restrict__ sx,
    const uint8_t* __restrict__ row_codes,
    const uint8_t* __restrict__ row_scales,
    float outer,
    int K,
    int sub_lane,
    unsigned sub_mask) {
    const int num_groups = K >> 4;
    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += WIDTH) {
        const float sc = __fmul_rn(e4m3_dev(__ldg(row_scales + g)), outer);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row_codes + static_cast<size_t>(g) * 8));
        const float4* x4 = reinterpret_cast<const float4*>(sx + (g << 4));
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        float local = 0.0f;
        local = __fmaf_rn(e2m1_dev((raw.x >> 0) & 15u), a0.x, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 4) & 15u), a0.y, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 8) & 15u), a0.z, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 12) & 15u), a0.w, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 16) & 15u), a1.x, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 20) & 15u), a1.y, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 24) & 15u), a1.z, local);
        local = __fmaf_rn(e2m1_dev((raw.x >> 28) & 15u), a1.w, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 0) & 15u), a2.x, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 4) & 15u), a2.y, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 8) & 15u), a2.z, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 12) & 15u), a2.w, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 16) & 15u), a3.x, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 20) & 15u), a3.y, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 24) & 15u), a3.z, local);
        local = __fmaf_rn(e2m1_dev((raw.y >> 28) & 15u), a3.w, local);
        acc = __fmaf_rn(local, sc, acc);
    }
    return subwarp_sum<WIDTH>(acc, sub_mask);
}

template <int WIDTH>
__device__ __forceinline__ float dot_nf3_row_subwarp(
    const float* __restrict__ sx,
    const uint32_t* __restrict__ row_lo2,
    const uint32_t* __restrict__ row_hi1,
    const uint8_t* __restrict__ row_scales,
    float outer,
    int K,
    int sub_lane,
    unsigned sub_mask) {
    const int num_groups = K >> 5;
    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += WIDTH) {
        const float sc = __fmul_rn(e4m3_dev(__ldg(row_scales + g)), outer);
        const uint2 lo = __ldg(reinterpret_cast<const uint2*>(row_lo2 + static_cast<size_t>(g) * 2));
        const uint32_t hi = __ldg(row_hi1 + g);
        const float4* x4 = reinterpret_cast<const float4*>(sx + (g << 5));
        float local = 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float4 xv = x4[b];
            const int i0 = 4 * b;
            local = __fmaf_rn(nf3_decode_reg(((lo.x >> (2 * (i0 + 0))) & 3u) | (((hi >> (i0 + 0)) & 1u) << 2)), xv.x, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.x >> (2 * (i0 + 1))) & 3u) | (((hi >> (i0 + 1)) & 1u) << 2)), xv.y, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.x >> (2 * (i0 + 2))) & 3u) | (((hi >> (i0 + 2)) & 1u) << 2)), xv.z, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.x >> (2 * (i0 + 3))) & 3u) | (((hi >> (i0 + 3)) & 1u) << 2)), xv.w, local);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float4 xv = x4[4 + b];
            const int i0 = 4 * b;
            local = __fmaf_rn(nf3_decode_reg(((lo.y >> (2 * (i0 + 0))) & 3u) | (((hi >> (16 + i0 + 0)) & 1u) << 2)), xv.x, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.y >> (2 * (i0 + 1))) & 3u) | (((hi >> (16 + i0 + 1)) & 1u) << 2)), xv.y, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.y >> (2 * (i0 + 2))) & 3u) | (((hi >> (16 + i0 + 2)) & 1u) << 2)), xv.z, local);
            local = __fmaf_rn(nf3_decode_reg(((lo.y >> (2 * (i0 + 3))) & 3u) | (((hi >> (16 + i0 + 3)) & 1u) << 2)), xv.w, local);
        }
        acc = __fmaf_rn(local, sc, acc);
    }
    return subwarp_sum<WIDTH>(acc, sub_mask);
}

// =============================================================================
// 1. NVFP4 MoE W13 + Fused Softcapped SwiGLU (8-lane sub-warp: 144/8 = 18 exact)
// =============================================================================
__global__ void __launch_bounds__(128) moe_nvfp4_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ out,
    int M, int K, float gate_cap, float up_cap) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(x + i));
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15 (16 rows/block)
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);

    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    const int slot = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const int e = __ldg(expert_ids + slot);
    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    const size_t row_g = (static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m));
    const size_t row_u = row_g + 1;

    const float raw_g = dot_nvfp4_row_subwarp<W>(sx, codes + row_g * (K >> 1), scales + row_g * (K >> 4), outer, K, sub_lane, sub_mask);
    const float raw_u = dot_nvfp4_row_subwarp<W>(sx, codes + row_u * (K >> 1), scales + row_u * (K >> 4), outer, K, sub_lane, sub_mask);

    if (sub_lane == 0) {
        const float g_bf = bf_round(raw_g);
        const float u_bf = bf_round(raw_u);
        const float g = gate_cap * tanhf(g_bf / gate_cap);
        const float u = up_cap * tanhf(u_bf / up_cap);
        const float sig = 1.0f / (1.0f + expf(-g_bf));
        out[static_cast<size_t>(slot) * M + m] = __float2bfloat16_rn(g * sig * u);
    }
}

// =============================================================================
// 2. High-Occupancy Split-Expert W2 (8-lane sub-warp: 72/8 = 9 exact!) + Sorted Combine
// =============================================================================
__global__ void __launch_bounds__(128) moe_nvfp4_w2_split_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ expert_ids,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ amax,
    const float* __restrict__ outer_den,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    extern __shared__ float sx[];  // ONLY [K] = 4.5 KiB!
    const int slot = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* act_slot = act + static_cast<size_t>(slot) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(act_slot + i));
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);

    const int row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (row >= N) return;

    const int e = __ldg(expert_ids + slot);
    const float outer = __fdiv_rn(bf_round(__ldg(amax + e)), bf_round(__ldg(outer_den)));
    const size_t ridx = static_cast<size_t>(e) * N + row;
    const float val = dot_nvfp4_row_subwarp<W>(sx, codes + ridx * (K >> 1), scales + ridx * (K >> 4), outer, K, sub_lane, sub_mask);
    if (sub_lane == 0) {
        scratch_w2[static_cast<size_t>(slot) * N + row] = __float2bfloat16_rn(val);
    }
}

// Inkling-2-Mini contract: combine in ascending physical expert_id order
// with explicit __fmul_rn / __fadd_rn so output is independent of router selection order.
__global__ void __launch_bounds__(256) moe_combine_topk_kernel(
    const __nv_bfloat16* __restrict__ scratch_w2,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    __nv_bfloat16* __restrict__ out,
    int top_k, int N) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= N) return;
    float total = 0.0f;
    uint32_t seen = 0u;
    const int clamped_k = (top_k > 32) ? 32 : top_k;
    for (int n = 0; n < clamped_k; ++n) {
        int best = -1;
        int32_t best_id = 0;
        for (int s = 0; s < clamped_k; ++s) {
            if (seen & (1u << s)) continue;
            const int32_t eid = __ldg(expert_ids + s);
            if (eid < 0) continue;
            if (best < 0 || eid < best_id) {
                best = s;
                best_id = eid;
            }
        }
        if (best < 0) break;
        seen |= (1u << best);
        const float term = __fmul_rn(__ldg(expert_weights + best),
                                     __bfloat162float(__ldg(scratch_w2 + static_cast<size_t>(best) * N + c)));
        total = __fadd_rn(total, term);
    }
    out[c] = __float2bfloat16_rn(total);
}

// =============================================================================
// 3. Outer NF3_G32_E4M3 MoE W13 (8-lane: 72/8=9 exact) & W2 (4-lane: 36/4=9 exact!)
// =============================================================================
__global__ void __launch_bounds__(128) moe_nf3_w13_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ out,
    int M, int K, float gate_cap, float up_cap) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(x + i));
    }
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);

    const int m = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    const int slot = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const int e = __ldg(expert_ids + slot);
    const float outer = __ldg(outer_arr + e);
    const size_t row_g = (static_cast<size_t>(e) * (2 * M) + static_cast<size_t>(2 * m));
    const size_t row_u = row_g + 1;
    const size_t gpr = static_cast<size_t>(K >> 5);

    const float raw_g = dot_nf3_row_subwarp<W>(sx, lo2 + row_g * gpr * 2, hi1 + row_g * gpr, scales + row_g * gpr, outer, K, sub_lane, sub_mask);
    const float raw_u = dot_nf3_row_subwarp<W>(sx, lo2 + row_u * gpr * 2, hi1 + row_u * gpr, scales + row_u * gpr, outer, K, sub_lane, sub_mask);

    if (sub_lane == 0) {
        const float g_bf = bf_round(raw_g);
        const float u_bf = bf_round(raw_u);
        const float g = gate_cap * tanhf(g_bf / gate_cap);
        const float u = up_cap * tanhf(u_bf / up_cap);
        const float sig = 1.0f / (1.0f + expf(-g_bf));
        out[static_cast<size_t>(slot) * M + m] = __float2bfloat16_rn(g * sig * u);
    }
}

__global__ void __launch_bounds__(128) moe_nf3_w2_split_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int32_t* __restrict__ expert_ids,
    const uint32_t* __restrict__ lo2,
    const uint32_t* __restrict__ hi1,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ outer_arr,
    __nv_bfloat16* __restrict__ scratch_w2,
    int N, int K) {
    extern __shared__ float sx[];
    const int slot = static_cast<int>(blockIdx.y);
    const __nv_bfloat16* act_slot = act + static_cast<size_t>(slot) * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sx[i] = __bfloat162float(__ldg(act_slot + i));
    }
    __syncthreads();

    constexpr int W = 4;                              // 36 groups / 4 = 9 exact iterations, ZERO idle lanes!
    const int sub_in_blk = threadIdx.x >> 2;          // 0..31 (32 rows/block)
    const int sub_in_warp = (threadIdx.x & 31) >> 2;  // 0..7
    const int sub_lane = threadIdx.x & 3;             // 0..3
    const unsigned sub_mask = 0xfu << (sub_in_warp * 4);

    const int row = static_cast<int>(blockIdx.x) * 32 + sub_in_blk;
    if (row >= N) return;

    const int e = __ldg(expert_ids + slot);
    const float outer = __ldg(outer_arr + e);
    const size_t gpr = static_cast<size_t>(K >> 5);
    const size_t ridx = static_cast<size_t>(e) * N + row;
    const float val = dot_nf3_row_subwarp<W>(sx, lo2 + ridx * gpr * 2, hi1 + ridx * gpr, scales + ridx * gpr, outer, K, sub_lane, sub_mask);
    if (sub_lane == 0) {
        scratch_w2[static_cast<size_t>(slot) * N + row] = __float2bfloat16_rn(val);
    }
}

// =============================================================================
// 4. Dense Q6_G32 & Q8_G32 GEMV (8-lane sub-warp: 72/8=9, 96/8=12 exact!)
// =============================================================================
__global__ void __launch_bounds__(128) gemv_q6_g32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ lo4,
    const uint8_t* __restrict__ hi2,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int N, int K) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) sx[i] = __bfloat162float(__ldg(x + i));
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);

    const int row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (row >= N) return;

    const int num_groups = K >> 5;
    const uint8_t* r_lo4 = lo4 + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* r_hi2 = hi2 + static_cast<size_t>(row) * (K >> 2);
    const __half* r_sc = scales + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += W) {
        const float sc = __half2float(__ldg(r_sc + g));
        const uint4 l4 = __ldg(reinterpret_cast<const uint4*>(r_lo4 + static_cast<size_t>(g) * 16));
        const uint2 h2 = __ldg(reinterpret_cast<const uint2*>(r_hi2 + static_cast<size_t>(g) * 8));
        const uint32_t lw[4] = {l4.x, l4.y, l4.z, l4.w};
        const uint32_t hw[2] = {h2.x, h2.y};
        const float4* x4 = reinterpret_cast<const float4*>(sx + (g << 5));
        float local = 0.0f;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float4 xv = x4[b];
            const int i0 = 4 * b;
            const uint32_t lw_b = lw[b >> 1];
            const uint32_t hw_b = hw[b >> 2];
            const int lsh = (b & 1) ? 16 : 0;
            const int hsh = (b & 3) * 8;
            const int q0 = static_cast<int>(((lw_b >> (lsh + 0)) & 0xfu) | (((hw_b >> (hsh + 0)) & 0x3u) << 4)) - 32;
            const int q1 = static_cast<int>(((lw_b >> (lsh + 4)) & 0xfu) | (((hw_b >> (hsh + 2)) & 0x3u) << 4)) - 32;
            const int q2 = static_cast<int>(((lw_b >> (lsh + 8)) & 0xfu) | (((hw_b >> (hsh + 4)) & 0x3u) << 4)) - 32;
            const int q3 = static_cast<int>(((lw_b >> (lsh + 12)) & 0xfu) | (((hw_b >> (hsh + 6)) & 0x3u) << 4)) - 32;
            (void)i0;
            local = __fmaf_rn(static_cast<float>(q0), xv.x, local);
            local = __fmaf_rn(static_cast<float>(q1), xv.y, local);
            local = __fmaf_rn(static_cast<float>(q2), xv.z, local);
            local = __fmaf_rn(static_cast<float>(q3), xv.w, local);
        }
        acc = __fmaf_rn(local, sc, acc);
    }
    acc = subwarp_sum<W>(acc, sub_mask);
    if (sub_lane == 0) {
        if (out_bf16) out_bf16[row] = __float2bfloat16_rn(acc);
        if (out_fp32) out_fp32[row] = acc;
    }
}

__global__ void __launch_bounds__(128) gemv_q8_g32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int N, int K) {
    extern __shared__ float sx[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) sx[i] = __bfloat162float(__ldg(x + i));
    __syncthreads();

    constexpr int W = 8;
    const int sub_in_blk = threadIdx.x >> 3;          // 0..15
    const int sub_in_warp = (threadIdx.x & 31) >> 3;  // 0..3
    const int sub_lane = threadIdx.x & 7;             // 0..7
    const unsigned sub_mask = 0xffu << (sub_in_warp * 8);

    const int row = static_cast<int>(blockIdx.x) * 16 + sub_in_blk;
    if (row >= N) return;

    const int num_groups = K >> 5;
    const int8_t* r_codes = codes + static_cast<size_t>(row) * K;
    const __half* r_sc = scales + static_cast<size_t>(row) * num_groups;

    float acc = 0.0f;
    for (int g = sub_lane; g < num_groups; g += W) {
        const float sc = __half2float(__ldg(r_sc + g));
        const uint4 c0 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32));
        const uint4 c1 = __ldg(reinterpret_cast<const uint4*>(r_codes + static_cast<size_t>(g) * 32 + 16));
        const uint32_t w[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        const float4* x4 = reinterpret_cast<const float4*>(sx + (g << 5));
        float local = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t pack = w[i];
            const float4 xv = x4[i];
            local = __fmaf_rn(static_cast<float>(static_cast<int8_t>(pack & 0xffu)), xv.x, local);
            local = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pack >> 8) & 0xffu)), xv.y, local);
            local = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pack >> 16) & 0xffu)), xv.z, local);
            local = __fmaf_rn(static_cast<float>(static_cast<int8_t>((pack >> 24) & 0xffu)), xv.w, local);
        }
        acc = __fmaf_rn(local, sc, acc);
    }
    acc = subwarp_sum<W>(acc, sub_mask);
    if (sub_lane == 0) {
        if (out_bf16) out_bf16[row] = __float2bfloat16_rn(acc);
        if (out_fp32) out_fp32[row] = acc;
    }
}

// =============================================================================
// 5. Dynamic Paged k8v4 KV Write + FlashDecoding Split-K GQA-3 PagedAttention
// =============================================================================
constexpr int kKvBlkTok = 16;
constexpr size_t kTokVisitBytes = 1664;

__global__ void __launch_bounds__(32) kv_write_paged_k8v4_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    uint8_t* __restrict__ global_kv_slab,
    const int32_t* __restrict__ block_table,
    int pos, int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x;
    if (h >= kv_heads) return;

    const int blk_idx = pos >> 4;
    const int tok_in_blk = pos & 15;
    const int32_t phys_blk = block_table[blk_idx];

    uint8_t* tok_ptr = global_kv_slab +
                       (static_cast<size_t>(phys_blk) * num_global_visits + global_visit_idx) *
                           (kKvBlkTok * kTokVisitBytes) +
                       static_cast<size_t>(tok_in_blk) * kTokVisitBytes;

    float kv[4];
    float k_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv[i] = __bfloat162float(k_raw[h * 128 + lane * 4 + i]);
        k_ss = __fmaf_rn(kv[i], kv[i], k_ss);
    }
    const float k_norm = sqrtf(warp_sum(k_ss));
    const float k_fac = fminf(qk_clip / (k_norm + 1e-6f), 1.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] *= k_fac;

    float k_amax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffu, k_amax, o));
    const __half k_sc_h = __float2half_rn(k_amax / 127.0f);
    const float k_sc = __half2float(k_sc_h);
    const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;

    int8_t* k_dst = reinterpret_cast<int8_t*>(tok_ptr) + h * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = max(-127, min(127, __float2int_rn(kv[i] * k_inv)));
        k_dst[i] = static_cast<int8_t>(q);
    }
    if ((lane & 7) == 0) {
        reinterpret_cast<__half*>(tok_ptr + 1024)[h * 4 + (lane >> 3)] = k_sc_h;
    }

    float vv[4];
    float v_ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vv[i] = __bfloat162float(v_raw[h * 128 + lane * 4 + i]);
        v_ss = __fmaf_rn(vv[i], vv[i], v_ss);
    }
    const float v_r = rsqrtf(warp_sum(v_ss) * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] *= v_r;

    float v_amax = fmaxf(fmaxf(fabsf(vv[0]), fabsf(vv[1])), fmaxf(fabsf(vv[2]), fabsf(vv[3])));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffu, v_amax, o));
    const __half v_sc_h = __float2half_rn(v_amax / 7.0f);
    const float v_sc = __half2float(v_sc_h);
    const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

    uint8_t* v_dst = tok_ptr + 1088 + h * 64 + lane * 2;
    int q0 = max(-7, min(7, __float2int_rn(vv[0] * v_inv))) + 8;
    int q1 = max(-7, min(7, __float2int_rn(vv[1] * v_inv))) + 8;
    int q2 = max(-7, min(7, __float2int_rn(vv[2] * v_inv))) + 8;
    int q3 = max(-7, min(7, __float2int_rn(vv[3] * v_inv))) + 8;
    v_dst[0] = static_cast<uint8_t>((q0 & 0xf) | ((q1 & 0xf) << 4));
    v_dst[1] = static_cast<uint8_t>((q2 & 0xf) | ((q3 & 0xf) << 4));
    if ((lane & 7) == 0) {
        reinterpret_cast<__half*>(tok_ptr + 1600)[h * 4 + (lane >> 3)] = v_sc_h;
    }
}

// FlashDecoding Split-K with GQA-3 KV reuse:
// Grid: (kv_heads=8, num_splits<=16) -> 128 blocks across 34 SMs!
// Each block loads each k8v4 KV token ONCE and scores all 3 Q heads in registers (3x less GDDR6 traffic!).
__global__ void __launch_bounds__(128) paged_attn_k8v4_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_tab,
    const uint8_t* __restrict__ global_kv_slab,
    const int32_t* __restrict__ block_table,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int seq_len, int num_splits, int global_visit_idx, int num_global_visits,
    int rel_extent, float qk_clip, float floor_pos, float alpha) {
    constexpr int G = 3;  // GQA 24Q / 8KV = 3
    const int kvh = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_lo = split * chunk;
    const int t_hi = min(seq_len, t_lo + chunk);

    // Prepare all 3 Q heads for this KV head in registers
    const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(seq_len) / floor_pos, 1.0f));
    const float attn_scale = rsqrtf(128.0f);
    float qv[G][4];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int h = kvh * G + g;
        float q_ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[g][i] = __bfloat162float(__ldg(q_raw + h * 128 + lane * 4 + i)) *
                       __bfloat162float(__ldg(q_scale + h * 128 + lane * 4 + i));
            q_ss = __fmaf_rn(qv[g][i], qv[g][i], q_ss);
        }
        const float q_fac = fminf(qk_clip / (sqrtf(warp_sum(q_ss)) + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[g][i] = bf_round(bf_round(qv[g][i] * q_fac) * tau) * attn_scale;
        }
    }

    float m_w[G] = {-INFINITY, -INFINITY, -INFINITY};
    float l_w[G] = {0.0f, 0.0f, 0.0f};
    float o_w[G][4] = {};

    const int g_idx = lane >> 3;
    const int pos = seq_len - 1;
    const size_t visit_stride = static_cast<size_t>(kKvBlkTok) * kTokVisitBytes;

    for (int kp = t_lo + warp; kp < t_hi; kp += 4) {
        const int blk_idx = kp >> 4;
        const int tok_in_blk = kp & 15;
        const int32_t phys_blk = __ldg(block_table + blk_idx);
        const uint8_t* tok_ptr = global_kv_slab +
                                 (static_cast<size_t>(phys_blk) * num_global_visits + global_visit_idx) * visit_stride +
                                 static_cast<size_t>(tok_in_blk) * kTokVisitBytes;

        // Load K ONCE and reuse across all 3 Q heads!
        const float k_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + 1024) + kvh * 4 + g_idx));
        const uint32_t k_pack = __ldg(reinterpret_cast<const uint32_t*>(tok_ptr + kvh * 128 + lane * 4));
        const float k0 = static_cast<float>(static_cast<int8_t>(k_pack & 0xffu)) * k_sc;
        const float k1 = static_cast<float>(static_cast<int8_t>((k_pack >> 8) & 0xffu)) * k_sc;
        const float k2 = static_cast<float>(static_cast<int8_t>((k_pack >> 16) & 0xffu)) * k_sc;
        const float k3 = static_cast<float>(static_cast<int8_t>((k_pack >> 24) & 0xffu)) * k_sc;

        // Load V ONCE and reuse across all 3 Q heads!
        const float v_sc = __half2float(__ldg(reinterpret_cast<const __half*>(tok_ptr + 1600) + kvh * 4 + g_idx));
        const uint16_t v_pack = __ldg(reinterpret_cast<const uint16_t*>(tok_ptr + 1088 + kvh * 64 + lane * 2));
        const float v0 = static_cast<float>(static_cast<int>(v_pack & 0xfu) - 8) * v_sc;
        const float v1 = static_cast<float>(static_cast<int>((v_pack >> 4) & 0xfu) - 8) * v_sc;
        const float v2 = static_cast<float>(static_cast<int>((v_pack >> 8) & 0xfu) - 8) * v_sc;
        const float v3 = static_cast<float>(static_cast<int>((v_pack >> 12) & 0xfu) - 8) * v_sc;

        const int dist = pos - kp;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = __fmaf_rn(qv[g][0], k0, __fmaf_rn(qv[g][1], k1, __fmaf_rn(qv[g][2], k2, qv[g][3] * k3)));
            float score = warp_sum(dot);
            if (rel_tab && dist < rel_extent) {
                score += __bfloat162float(__ldg(rel_tab + static_cast<size_t>(kvh * G + g) * rel_extent + dist));
            }
            const float m_new = fmaxf(m_w[g], score);
            const float a = (l_w[g] > 0.0f) ? expf(m_w[g] - m_new) : 0.0f;
            const float b = expf(score - m_new);
            l_w[g] = l_w[g] * a + b;
            m_w[g] = m_new;
            o_w[g][0] = __fmaf_rn(b, v0, o_w[g][0] * a);
            o_w[g][1] = __fmaf_rn(b, v1, o_w[g][1] * a);
            o_w[g][2] = __fmaf_rn(b, v2, o_w[g][2] * a);
            o_w[g][3] = __fmaf_rn(b, v3, o_w[g][3] * a);
        }
    }

    // Merge 4 warps in shared memory for each of the 3 Q heads and write split partial
    __shared__ float sm_m[G][4];
    __shared__ float sm_l[G][4];
    __shared__ float sm_o[G][4][128];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            sm_m[g][warp] = m_w[g];
            sm_l[g][warp] = l_w[g];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sm_o[g][warp][lane * 4 + i] = o_w[g][i];
    }
    __syncthreads();

    if (warp < G) {
        const int g = warp;
        const int h = kvh * G + g;
        float mf = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[g][w] > 0.0f) mf = fmaxf(mf, sm_m[g][w]);
        }
        float lf = 0.0f;
        float wf[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            wf[w] = (sm_l[g][w] > 0.0f) ? expf(sm_m[g][w] - mf) : 0.0f;
            lf += sm_l[g][w] * wf[w];
        }
        const size_t idx = static_cast<size_t>(h) * kAttnMaxSplits + split;
        if (lane == 0) part_ml[idx] = make_float2(mf, lf);
        float* dst_o = part_o + idx * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) acc = __fmaf_rn(sm_o[g][w][d], wf[w], acc);
            dst_o[d] = acc;
        }
    }
}

__global__ void __launch_bounds__(128) paged_attn_k8v4_merge_kernel(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_splits) {
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;  // 0..127
    const float sk = __bfloat162float(__ldg(sink + h));

    float mf = sk;
    float2 ml[kAttnMaxSplits];
    for (int s = 0; s < num_splits; ++s) {
        ml[s] = __ldg(part_ml + static_cast<size_t>(h) * kAttnMaxSplits + s);
        if (ml[s].y > 0.0f) mf = fmaxf(mf, ml[s].x);
    }

    float denom = expf(sk - mf);
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (ml[s].y > 0.0f) {
            const float w = expf(ml[s].x - mf);
            denom += ml[s].y * w;
            acc = __fmaf_rn(__ldg(part_o + (static_cast<size_t>(h) * kAttnMaxSplits + s) * 128 + d), w, acc);
        }
    }
    const float y = acc / denom;
    const float gv = __bfloat162float(__ldg(gate + h * 128 + d));
    out[h * 128 + d] = __float2bfloat16_rn(y * (1.0f / (1.0f + expf(-gv))));
}

// =============================================================================
// 6. ShortConv 4-tap Decode Step (Static & Dynamic Global)
// =============================================================================
__global__ void __launch_bounds__(256) sconv_decode_step_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ dyn_taps,
    __nv_bfloat16* __restrict__ out,
    int heads, int C) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float h0 = state[c];
    const float h1 = state[C + c];
    const float h2 = state[2 * C + c];
    const float xv = __bfloat162float(x[c]);

    float y;
    if (dyn_taps) {
        const int hd = c / (C / heads);
        const float* d = dyn_taps + hd * 4;
        y = (__bfloat162float(w[c]) + d[0]) * xv +
            (__bfloat162float(w[C + c]) + d[1]) * h2 +
            (__bfloat162float(w[2 * C + c]) + d[2]) * h1 +
            (__bfloat162float(w[3 * C + c]) + d[3]) * h0;
        y = (y + xv) * (1.0f / 3.0f);
    } else {
        const __nv_bfloat16* wc = w + static_cast<size_t>(c) * 4;
        y = __bfloat162float(wc[0]) * h0 +
            __bfloat162float(wc[1]) * h1 +
            __bfloat162float(wc[2]) * h2 +
            __bfloat162float(wc[3]) * xv;
        y = (y + xv) * (1.0f / 2.2360679774997896f);
    }

    out[c] = __float2bfloat16_rn(y);
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = xv;
}

}  // namespace

void launch_moe_nvfp4_w13_swiglu_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids,
    const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den,
    __nv_bfloat16* out, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    if (launch_kmoe_nvfp4_w13_decode(x, expert_ids, codes, scales, amax, outer_den, out, top_k, M, K, gate_cap, up_cap, stream)) return;
    dim3 grid((M + 15) / 16, top_k);
    moe_nvfp4_w13_swiglu_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
        x, expert_ids, codes, scales, amax, outer_den, out, M, K, gate_cap, up_cap);
}

void launch_moe_nvfp4_w2_combine_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, __nv_bfloat16* out,
    int top_k, int N, int K, cudaStream_t stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16, top_k);
    if (!launch_kmoe_nvfp4_w2_decode(act, expert_ids, codes, scales, amax, outer_den, scratch_w2, top_k, N, K, stream)) {
        moe_nvfp4_w2_split_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
            act, expert_ids, codes, scales, amax, outer_den, scratch_w2, N, K);
    }
    moe_combine_topk_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        scratch_w2, expert_ids, expert_weights, out, top_k, N);
}

void launch_moe_nf3_w13_swiglu_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* out, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    if (launch_kmoe_nf3_w13_decode(x, expert_ids, lo2, hi1, scales, outer, out, top_k, M, K, gate_cap, up_cap, stream)) return;
    dim3 grid((M + 15) / 16, top_k);
    moe_nf3_w13_swiglu_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
        x, expert_ids, lo2, hi1, scales, outer, out, M, K, gate_cap, up_cap);
}

void launch_moe_nf3_w2_combine_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const float* expert_weights,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, __nv_bfloat16* out,
    int top_k, int N, int K, cudaStream_t stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 31) / 32, top_k);
    if (!launch_kmoe_nf3_w2_decode(act, expert_ids, lo2, hi1, scales, outer, scratch_w2, top_k, N, K, stream)) {
        moe_nf3_w2_split_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
            act, expert_ids, lo2, hi1, scales, outer, scratch_w2, N, K);
    }
    moe_combine_topk_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        scratch_w2, expert_ids, expert_weights, out, top_k, N);
}

void launch_gemv_q6_g32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    if (launch_gemv_q6_rt(x, lo4, hi2, scales, out_bf16, out_fp32, 1, N, K, stream)) return;   // INK4060_KDENSE, same bits
    dim3 grid((N + 15) / 16);
    gemv_q6_g32_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
        x, lo4, hi2, scales, out_bf16, out_fp32, N, K);
}

void launch_gemv_q8_g32(
    const __nv_bfloat16* x, const int8_t* codes, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    dim3 grid((N + 15) / 16);
    gemv_q8_g32_kernel<<<grid, 128, static_cast<size_t>(K) * sizeof(float), stream>>>(
        x, codes, scales, out_bf16, out_fp32, N, K);
}

void launch_kv_write_paged_k8v4(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    uint8_t* global_kv_slab, const int32_t* block_table,
    int pos, int global_visit_idx, int num_global_visits,
    int kv_heads, int head_dim, float qk_clip, float eps, cudaStream_t stream) {
    if (pos < 0 || kv_heads <= 0 || head_dim != 128) return;
    kv_write_paged_k8v4_kernel<<<kv_heads, 32, 0, stream>>>(
        k_raw, v_raw, global_kv_slab, block_table, pos, global_visit_idx, num_global_visits,
        kv_heads, qk_clip, eps);
}

void launch_paged_attn_k8v4_decode(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale,
    const __nv_bfloat16* rel_tab, const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, float2* part_ml, __nv_bfloat16* out,
    int seq_len, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int head_dim, int rel_extent,
    float qk_clip, float floor_pos, float alpha, cudaStream_t stream) {
    if (seq_len <= 0 || heads <= 0 || kv_heads <= 0 || heads != kv_heads * 3 || head_dim != 128) return;
    int num_splits = (seq_len + 255) / 256;
    if (num_splits < 1) num_splits = 1;
    if (num_splits > kAttnMaxSplits) num_splits = kAttnMaxSplits;
    dim3 grid(kv_heads, num_splits);
    paged_attn_k8v4_splitk_kernel<<<grid, 128, 0, stream>>>(
        q_raw, q_scale, rel_tab, global_kv_slab, block_table, part_o, part_ml,
        seq_len, num_splits, global_visit_idx, num_global_visits,
        rel_extent, qk_clip, floor_pos, alpha);
    paged_attn_k8v4_merge_kernel<<<heads, 128, 0, stream>>>(part_o, part_ml, sink, gate, out, num_splits);
}

void launch_sconv_decode_step(
    const __nv_bfloat16* x, float* state, const __nv_bfloat16* w, const float* dyn_taps,
    __nv_bfloat16* out, int heads, int C, cudaStream_t stream) {
    if (C <= 0 || (dyn_taps && (heads <= 0 || (C % heads) != 0))) return;
    dim3 grid((C + 255) / 256);
    sconv_decode_step_kernel<<<grid, 256, 0, stream>>>(x, state, w, dyn_taps, out, heads, C);
}

}  // namespace ink4060
