#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/exl3_codebook.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4 {

namespace {

constexpr float kInvSqrt128 = 0.08838834764831844f;   // 1 / sqrt(128)
constexpr float kInvSqrt256 = 0.0625f;                // 1 / sqrt(256)

// 1 warp (32 threads) transforms one 128-element block (4 elements/lane).
// Matches ExLlamaV3 orthonormal Walsh-Hadamard butterfly order:
//   first 2-step & 4-step intra-lane butterfly, then 32-lane warp XOR butterfly!
__device__ __forceinline__ void wht128_warp_f4(float& v0, float& v1, float& v2, float& v3) {
    // Butterfly stride 1: (0,1), (2,3)
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    // Butterfly stride 2: (0,2), (1,3)
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    // Butterfly strides 4, 8, 16, 32, 64 across warp lanes (lane_id owns indices [4*lane .. 4*lane+3])
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        if (lane & s) {
            v0 = p0 - v0;
            v1 = p1 - v1;
            v2 = p2 - v2;
            v3 = p3 - v3;
        } else {
            v0 = v0 + p0;
            v1 = v1 + p1;
            v2 = v2 + p2;
            v3 = v3 + p3;
        }
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

template <bool kPreScale, bool kPostScale>
__global__ void wht128_f16_kernel(
    const half* __restrict__ in_ptr,
    const half* __restrict__ scale_ptr,
    half* __restrict__ out_ptr,
    int rows,
    int dim
) {
    const int blocks_per_row = dim >> 7;  // dim / 128
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_blocks = rows * blocks_per_row;
    if (warp_global >= total_blocks) return;

    const int r = warp_global / blocks_per_row;
    const int b = warp_global % blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int col_base = (b << 7) + (lane << 2);

    const half2* in_h2 = reinterpret_cast<const half2*>(in_ptr + static_cast<size_t>(r) * dim + col_base);
    half2 h01 = in_h2[0];
    half2 h23 = in_h2[1];
    float v0 = __half2float(__low2half(h01));
    float v1 = __half2float(__high2half(h01));
    float v2 = __half2float(__low2half(h23));
    float v3 = __half2float(__high2half(h23));

    if constexpr (kPreScale) {
        const half2* sc_h2 = reinterpret_cast<const half2*>(scale_ptr + col_base);
        half2 s01 = sc_h2[0];
        half2 s23 = sc_h2[1];
        v0 *= __half2float(__low2half(s01));
        v1 *= __half2float(__high2half(s01));
        v2 *= __half2float(__low2half(s23));
        v3 *= __half2float(__high2half(s23));
    }

    wht128_warp_f4(v0, v1, v2, v3);

    if constexpr (kPostScale) {
        const half2* sc_h2 = reinterpret_cast<const half2*>(scale_ptr + col_base);
        half2 s01 = sc_h2[0];
        half2 s23 = sc_h2[1];
        v0 *= __half2float(__low2half(s01));
        v1 *= __half2float(__high2half(s01));
        v2 *= __half2float(__low2half(s23));
        v3 *= __half2float(__high2half(s23));
    }

    half2* out_h2 = reinterpret_cast<half2*>(out_ptr + static_cast<size_t>(r) * dim + col_base);
    out_h2[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    out_h2[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

// Reconstruct [K_tiles, N_slice_tiles] of 16x16 EXL3 tiles into row-major [K, N_slice] FP16.
// 1 warp per 16x16 tile: each lane decodes 8 elements via dq8_mul1_dispatch and writes them
// to their exact tensor_core_perm (row, col) positions.
__global__ void exl3_reconstruct_f16_kernel(
    const uint16_t* __restrict__ trellis,
    half* __restrict__ out_kn,
    int k_tiles,
    int n_tiles_total,
    int n_tile_start,
    int n_tile_count,
    int k_x2
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_tiles = k_tiles * n_tile_count;
    if (warp_id >= total_tiles) return;

    const int kt = warp_id / n_tile_count;
    const int nt_local = warp_id % n_tile_count;
    const int nt_global = n_tile_start + nt_local;

    const int tile_u16 = k_x2 * 8;
    const size_t tile_idx = static_cast<size_t>(kt) * n_tiles_total + nt_global;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis + tile_idx * tile_u16);

    half2 vals[4];
    exl3::dq8_mul1_dispatch(k_x2, tile_u32, lane, vals);

    const int n_stride = n_tile_count * 16;
    const int row_base = kt * 16;
    const int col_base = nt_local * 16;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int r_local, c_local;
        exl3::tile_ring_to_rc(lane * 8 + j, r_local, c_local);
        half h = (j & 1) ? __high2half(vals[j >> 1]) : __low2half(vals[j >> 1]);
        out_kn[static_cast<size_t>(row_base + r_local) * n_stride + (col_base + c_local)] = h;
    }
}

// Compile-time templated streaming Ada sm_89 EXL3 GEMV for M=1:
//   - 4 warps (128 threads) per block, optional SPLIT_K across grid.y (for narrow N <= 1024!)
//   - 128-bit (uint4) coalesced __ldcs streaming loads into warp-private shared memory:
//       K=6.0 (192 B): 12 lanes issue 1 uint4 load each (12 instrs/tile!)
//       K=4.0 (128 B):  8 lanes issue 1 uint4 load each!
//       K=2.5 ( 80 B):  5 lanes issue 1 uint4 load each!
//       K=2.0 ( 64 B):  4 lanes issue 1 uint4 load each!
//   - Caches xh[K] in shared memory (K <= 4096) for zero redundant activation traffic.
template <int K_X2, bool ATOMIC_SPLIT_K>
__global__ void exl3_gemv_m1_fast_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh_f16,
    float* __restrict__ yh_f32,
    int K,
    int N
) {
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kt_per_split = (k_tiles + num_splits - 1) / num_splits;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = (kt_start + kt_per_split < k_tiles) ? (kt_start + kt_per_split) : k_tiles;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U32 = K_X2 * 4;
    constexpr int TILE_U4 = TILE_U32 / 4;  // exact: 4 (K=2), 5 (K=2.5), 8 (K=4), 12 (K=6)!

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];
    __shared__ half s_x[4096];
    const bool use_sx = (K <= 4096);
    if (use_sx) {
        const float4* x4 = reinterpret_cast<const float4*>(xh);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        const int n4 = K >> 3;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) sx4[i] = x4[i];
        __syncthreads();
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);

    for (int kt = kt_start + warp_id; kt < kt_end; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) {
            s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        }
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

        const int kb = kt << 4;
        const half* xm = use_sx ? (s_x + kb) : (xh + kb);
        const float x0 = __half2float(xm[r0]);
        const float x1 = __half2float(xm[r0 + 1]);
        const float x2 = __half2float(xm[r0 + 8]);
        const float x3 = __half2float(xm[r0 + 9]);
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
        const float sum = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
        const int col = nt * 16 + lane;
        if constexpr (ATOMIC_SPLIT_K) {
            atomicAdd(yh_f32 + col, sum);
        } else {
            yh_f16[col] = __float2half_rn(sum);
        }
    }
}

template <int SPLITS>
__global__ void f32_splits_to_wht128_post_f16_kernel(
    const float* __restrict__ yh_f32,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int rows,
    int dim
) {
    const int blocks_per_row = dim >> 7;
    const int w_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (w_global >= rows * blocks_per_row) return;
    const int m = w_global / blocks_per_row;
    const int b = w_global % blocks_per_row;
    const int lane = threadIdx.x & 31;
    const int col = (b << 7) + (lane << 2);
    const size_t row_off = static_cast<size_t>(m) * dim + col;
    const size_t split_stride = static_cast<size_t>(rows) * dim;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        float4 fv = reinterpret_cast<const float4*>(yh_f32 + static_cast<size_t>(s) * split_stride + row_off)[0];
        v0 += fv.x; v1 += fv.y; v2 += fv.z; v3 += fv.w;
    }
    wht128_warp_f4(v0, v1, v2, v3);
    const half2* sc = reinterpret_cast<const half2*>(svh + col);
    float2 s01 = __half22float2(sc[0]);
    float2 s23 = __half22float2(sc[1]);
    v0 *= s01.x;
    v1 *= s01.y;
    v2 *= s23.x;
    v3 *= s23.y;
    half2* dst = reinterpret_cast<half2*>(y_out + row_off);
    dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

// Wave D1: 4x4 Coalesced Burst Fused M=1 EXL3 GEMV + WHT128_post * svh (100% coalesced 512B/768B bursts!)
//   1 block (256 threads = 8 warps) owns 8 contiguous N-tiles = 128 output cols (= 1 exact WHT128 block!).
//   Loads 4 K-tiles x 8 N-tiles per outer step (2 warps per K-tile -> 100% coalesced burst, zero yh DRAM!).
template <int K_X2>
__global__ void exl3_gemv_m1_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;
    const int nt0 = blk128 * 8;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const int k_tiles = K >> 4;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;

    __shared__ uint4 s_tiles_u4[4][FULL_BURST_U4];
    float acc0 = 0.0f, acc1 = 0.0f;

    const int dk_ld = warp_id >> 1;  // 0..3
    const int side  = warp_id & 1;   // 0..1 (4 N-tiles each)

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane + 32] = __ldcs(g_u4 + lane + 32);
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0)));
            const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0 + 8)));
            acc0 = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0))));
            acc1 = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1))));
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float s_y[128];
    if ((lane & 3) == 0) {
        s_y[warp_id * 16 + c0] = acc0;
        s_y[warp_id * 16 + c0 + 8] = acc1;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int col_local = lane << 2;
        float v0 = s_y[col_local + 0], v1 = s_y[col_local + 1];
        float v2 = s_y[col_local + 2], v3 = s_y[col_local + 3];
        wht128_warp_f4(v0, v1, v2, v3);
        const int col_global = (blk128 << 7) + col_local;
        const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
        float2 s01 = __half22float2(sc[0]), s23 = __half22float2(sc[1]);
        half2* dst = reinterpret_cast<half2*>(y_out + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
        dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
    }
}

// Wave D2: Active-vocab-chunk masked M=1 EXL3 GEMV + WHT128_post * svh for MTP draft lm_head!
// Skips inactive 4K-row chunks in 1 cycle -> 3.6x faster MTP draft; Trunk verify stays 100% unmasked!
template <int K_X2>
__global__ void exl3_gemv_m1_fused_post_masked_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    const uint64_t* __restrict__ d_active_chunks_mask,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;
    if (blk128 < 2048 && ((d_active_chunks_mask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) return;
    const int nt0 = blk128 * 8;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const int k_tiles = K >> 4;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;

    __shared__ uint4 s_tiles_u4[4][FULL_BURST_U4];
    float acc0 = 0.0f, acc1 = 0.0f;

    const int dk_ld = warp_id >> 1;
    const int side  = warp_id & 1;

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane + 32] = __ldcs(g_u4 + lane + 32);
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0)));
            const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0 + 8)));
            acc0 = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0))));
            acc1 = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1))));
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float s_y[128];
    if ((lane & 3) == 0) {
        s_y[warp_id * 16 + c0] = acc0;
        s_y[warp_id * 16 + c0 + 8] = acc1;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int col_local = lane << 2;
        float v0 = s_y[col_local + 0], v1 = s_y[col_local + 1];
        float v2 = s_y[col_local + 2], v3 = s_y[col_local + 3];
        wht128_warp_f4(v0, v1, v2, v3);
        const int col_global = (blk128 << 7) + col_local;
        const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
        float2 s01 = __half22float2(sc[0]), s23 = __half22float2(sc[1]);
        half2* dst = reinterpret_cast<half2*>(y_out + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
        dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
    }
}

// Compile-time templated streaming Ada sm_89 EXL3 multi-row GEMV for small M in [2..5] (MTP verify T=4/5!):
//   - 4 warps (128 threads) per block, 1 block per N-tile (16 output cols)
//   - 128-bit (uint4) coalesced __ldcs streaming loads: reads each weight tile ONCE for ALL M rows!
//   - Zero static s_x bloat (< 2 KiB shared memory/block!) -> 6-8 blocks/SM (24-32 warps/SM) occupancy!
//   - Reads xh[M, K] (16-40 KiB, 100% L1-resident!) via aligned half2 __ldg broadcast loads.
template <int K_X2, int M_EXACT, bool EXACT_M, bool ATOMIC_SPLIT_K>
__global__ void exl3_gemv_m_fast_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh_f16,
    float* __restrict__ yh_f32,
    int M,
    int K,
    int N
) {
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kt_per_split = (k_tiles + num_splits - 1) / num_splits;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = (kt_start + kt_per_split < k_tiles) ? (kt_start + kt_per_split) : k_tiles;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;  // 4, 5, 8, 12

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][TILE_U4];

    float acc0[M_EXACT];
    float acc1[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    for (int kt = kt_start + warp_id; kt < kt_end; kt += 4) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
        else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
        else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

        const float2 w0a = __half22float2(w[0]);
        const float2 w0b = __half22float2(w[1]);
        const float2 w1a = __half22float2(w[2]);
        const float2 w1b = __half22float2(w[3]);

        const int kb = kt << 4;
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            if (EXACT_M || m < M) {
                const half* xm = xh + static_cast<size_t>(m) * K + kb;
                const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0)));
                const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0 + 8)));
                acc0[m] = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0[m]))));
                acc1[m] = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1[m]))));
            }
        }
    }

    __shared__ float smem[4][M_EXACT][16];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (EXACT_M || m < M) {
            float s0 = acc0[m];
            float s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                smem[warp_id][m][c0] = s0;
                smem[warp_id][m][c0 + 8] = s1;
            }
        }
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16) {
        const int col = nt * 16 + lane;
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            if (EXACT_M || m < M) {
                const float sum = smem[0][m][lane] + smem[1][m][lane] + smem[2][m][lane] + smem[3][m][lane];
                if constexpr (ATOMIC_SPLIT_K) {
                    atomicAdd(yh_f32 + static_cast<size_t>(m) * N + col, sum);
                } else {
                    yh_f16[static_cast<size_t>(m) * N + col] = __float2half_rn(sum);
                }
            }
        }
    }
}

// Wave D1: 4x4 Coalesced Burst Fused multi-row (M=2..5) EXL3 GEMV + WHT128_post * svh!
// Upgrades in_proj_qkv, q_proj, and lm_head from 1-tile loads to 100% coalesced 512B/768B bursts!
template <int K_X2, int M_EXACT>
__global__ void exl3_gemv_m_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;
    const int nt0 = blk128 * 8;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;
    const int k_tiles = K >> 4;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;

    __shared__ uint4 s_tiles_u4[4][FULL_BURST_U4];

    float acc0[M_EXACT], acc1[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int dk_ld = warp_id >> 1;
    const int side  = warp_id & 1;

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) s_tiles_u4[dk_ld][side * HALF_BURST_U4 + lane + 32] = __ldcs(g_u4 + lane + 32);
        }
        __syncthreads();

        #pragma unroll 1
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 8)       exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 5)  exl3::dq8_k25_mul1(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (m < M) {
                    const half* xm = xh + static_cast<size_t>(m) * K + kb;
                    const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0)));
                    const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xm + r0 + 8)));
                    acc0[m] = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0[m]))));
                    acc1[m] = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1[m]))));
                }
            }
        }
        __syncthreads();
    }

    __shared__ float s_y[M_EXACT][128];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                s_y[m][warp_id * 16 + c0] = s0;
                s_y[m][warp_id * 16 + c0 + 8] = s1;
            }
        }
    }
    __syncthreads();

    for (int m = warp_id; m < M; m += 8) {
        const int col_local = lane << 2;
        float v0 = s_y[m][col_local + 0], v1 = s_y[m][col_local + 1];
        float v2 = s_y[m][col_local + 2], v3 = s_y[m][col_local + 3];
        wht128_warp_f4(v0, v1, v2, v3);
        const int col_global = (blk128 << 7) + col_local;
        const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
        float2 s01 = __half22float2(sc[0]), s23 = __half22float2(sc[1]);
        half2* dst = reinterpret_cast<half2*>(y_out + static_cast<size_t>(m) * N + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
        dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
    }
}

// Wave 4h 4x4 Coalesced 512B/768B Burst EXL3 GEMV (M=1):
//   - 4 warps (128 threads) load 4 K-tiles x 4 contiguous N-tiles in ONE coalesced uint4 burst/warp!
//   - For K=4 (32 uint4s = 512 B): ALL 32 lanes of every warp issue 1 coalesced 128-bit load (100% bus util!).
//   - ZERO cross-warp reduction; 4x fewer barriers; optional split-K for N=2048/4096 to saturate 34 SMs!
template <int K_X2, bool ATOMIC_SPLIT_K>
__global__ void exl3_gemv_4x4_m1_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh_f16,
    float* __restrict__ yh_f32,
    int K,
    int N
) {
    const int nt0 = blockIdx.x * 4;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kt_per_split = k_tiles / num_splits;  // k_tiles=128/256, num_splits=1/2/4 -> exact multiple of 4!
    const int kt_start = split_id * kt_per_split;
    const int kt_end = kt_start + kt_per_split;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    float acc0 = 0.f, acc1 = 0.f;

    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * n_tiles + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (BURST_U4 <= 32) {
            if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < BURST_U4) s_tiles_u4[warp_id][lane + 32] = __ldcs(g_u4 + lane + 32);
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            const float2 x01 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0)));
            const float2 x23 = __half22float2(__ldg(reinterpret_cast<const half2*>(xh + kb + r0 + 8)));
            acc0 = fmaf(x01.x, w0a.x, fmaf(x01.y, w0a.y, fmaf(x23.x, w0b.x, fmaf(x23.y, w0b.y, acc0))));
            acc1 = fmaf(x01.x, w1a.x, fmaf(x01.y, w1a.y, fmaf(x23.x, w1b.x, fmaf(x23.y, w1b.y, acc1))));
        }
        __syncthreads();
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1); acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1); acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if ((lane & 3) == 0) {
        const size_t col0 = static_cast<size_t>(nt) * 16 + c0;
        const size_t col1 = col0 + 8;
        if constexpr (ATOMIC_SPLIT_K) {
            // Deterministic zero-memset, zero-atomic disjoint split write!
            const size_t base = static_cast<size_t>(split_id) * static_cast<size_t>(N);
            yh_f32[base + col0] = acc0;
            yh_f32[base + col1] = acc1;
        } else {
            yh_f16[col0] = __float2half_rn(acc0);
            yh_f16[col1] = __float2half_rn(acc1);
        }
    }
}

// Wave 4h/D2 4x4 Coalesced 512B/768B Burst EXL3 GEMV (M=2..9):
template <int K_X2, int M_EXACT, bool EXACT_M, bool ATOMIC_SPLIT_K>
__global__ void __launch_bounds__(128, 4) exl3_gemv_4x4_m_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh_f16,
    float* __restrict__ yh_f32,
    int M,
    int K,
    int N
) {
    const int nt0 = blockIdx.x * 4;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kt_per_split = k_tiles / num_splits;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = kt_start + kt_per_split;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = nt0 + warp_id;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    float acc0[M_EXACT], acc1[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) { acc0[m] = 0.f; acc1[m] = 0.f; }

    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * n_tiles + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (BURST_U4 <= 32) {
            if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < BURST_U4) s_tiles_u4[warp_id][lane + 32] = __ldcs(g_u4 + lane + 32);
        }
        __syncthreads();

        #pragma unroll 1
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);
            const float2 w0a = __half22float2(w[0]), w0b = __half22float2(w[1]);
            const float2 w1a = __half22float2(w[2]), w1b = __half22float2(w[3]);
            const int kb = (kt0 + dk) << 4;
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (EXACT_M || m < M) {
                    const half* xm = xh + static_cast<size_t>(m) * K + kb;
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
    for (int m = 0; m < M_EXACT; ++m) {
        if (EXACT_M || m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                const size_t col0 = static_cast<size_t>(m) * N + nt * 16 + c0;
                const size_t col1 = col0 + 8;
                if constexpr (ATOMIC_SPLIT_K) {
                    // Deterministic zero-memset, zero-atomic disjoint split write!
                    const size_t base = static_cast<size_t>(split_id) * static_cast<size_t>(M) * static_cast<size_t>(N);
                    yh_f32[base + col0] = s0;
                    yh_f32[base + col1] = s1;
                } else {
                    yh_f16[col0] = __float2half_rn(s0);
                    yh_f16[col1] = __float2half_rn(s1);
                }
            }
        }
    }
}

// =============================================================================
// Ada sm_89 Native Tensor Core EXL3 GEMM (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
// =============================================================================
// Zero reconstruct buffer, zero cuBLAS slicing! EXL3's 16x16 trellis tile permutation matches
// the m16n8k16 B-fragment register layout bit-for-bit:
//   w[0], w[1] -> B fragment for cols 0..7
//   w[2], w[3] -> B fragment for cols 8..15
// Block: 128 threads (4 warps) computes [BM x 64] output tile (4 contiguous N-tiles) using
// 4x4 coalesced uint4 __ldcs bursts (320B / 512B / 768B per warp) and BM/16 Tensor Core reuse!
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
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

// Ada sm_89 2x-throughput FP16-accum Tensor Core MMA (97.2 TFLOPS vs 48.6 TFLOPS + 50% fewer accum regs!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_shared(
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

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(addr), "l"(gmem_src)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

template <int K_X2, int BM>
__global__ void exl3_gemm_mma_sm89_kernel(
    const half* __restrict__ xh,         // [M, K]
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh,               // [M, N]
    int M,
    int K,
    int N
) {
    const int nt0 = blockIdx.x * 4;      // 4 contiguous N-tiles = 64 output cols
    const int m0 = blockIdx.y * BM;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles || m0 >= M) return;

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..3 -> owns N-tile nt0 + warp_id
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7
    const int tid = lane & 3;              // 0..3
    const int nt = nt0 + warp_id;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;
    constexpr int M_TILES = BM / 16;       // 2 (BM=32) or 4 (BM=64)
    constexpr int A_STRIDE = 72;           // 64 + 8 padding avoids shared bank conflicts

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    __shared__ half s_a[BM][A_STRIDE];

    float c0[M_TILES][4];  // cols 0..7
    float c1[M_TILES][4];  // cols 8..15
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        c0[mi][0] = c0[mi][1] = c0[mi][2] = c0[mi][3] = 0.f;
        c1[mi][0] = c1[mi][1] = c1[mi][2] = c1[mi][3] = 0.f;
    }

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        // 1. Coalesced 4x4 uint4 __ldcs load of 4 K-tiles x 4 contiguous N-tiles
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * n_tiles + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        if constexpr (BURST_U4 <= 32) {
            if (lane < BURST_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        } else {
            s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
            if (lane + 32 < BURST_U4) s_tiles_u4[warp_id][lane + 32] = __ldcs(g_u4 + lane + 32);
        }

        // 2. Cooperative load of A[m0..m0+BM-1, (kt0<<4)..+63] into s_a[BM][64] (8 float4s per row!)
        const int k_base = kt0 << 4;
        constexpr int TOTAL_F4 = BM * 8;
        for (int idx = threadIdx.x; idx < TOTAL_F4; idx += 128) {
            const int r = idx >> 3;        // 0..BM-1
            const int c8 = (idx & 7) << 3; // 0, 8, ..., 56
            const int gm = m0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(gm) * K + k_base + c8);
            }
            *reinterpret_cast<float4*>(&s_a[r][c8]) = v;
        }
        __syncthreads();

        // 3. 4 K-tiles Tensor Core mma.sync.m16n8k16 directly on decoded EXL3 B-fragments!
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = dk << 4;

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = mi * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[r0][k_off + tid * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[r1][k_off + tid * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[r0][k_off + tid * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[r1][k_off + tid * 2 + 8]);
                mma_m16n8k16_f32_f16(c0[mi][0], c0[mi][1], c0[mi][2], c0[mi][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f32_f16(c1[mi][0], c1[mi][1], c1[mi][2], c1[mi][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    // 4. Write [BM x 16] output tile directly to yh[m, nt*16 .. +15]
    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const int gm0 = m0 + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        if (gm0 < M) {
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm0) * N + col0) =
                __halves2half2(__float2half_rn(c0[mi][0]), __float2half_rn(c0[mi][1]));
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm0) * N + col1) =
                __halves2half2(__float2half_rn(c1[mi][0]), __float2half_rn(c1[mi][1]));
        }
        if (gm1 < M) {
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm1) * N + col0) =
                __halves2half2(__float2half_rn(c0[mi][2]), __float2half_rn(c0[mi][3]));
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm1) * N + col1) =
                __halves2half2(__float2half_rn(c1[mi][2]), __float2half_rn(c1[mi][3]));
        }
    }
}

// High-Reuse BM=128 x BN=64 Tensor Core EXL3 GEMM (256 threads = 2 M-warps x 4 N-warps):
// Shares every 4x4 coalesced EXL3 trellis burst across 128 rows (2x weight BW reduction!).
template <int K_X2>
__global__ void exl3_gemm_mma_sm89_128_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh,
    int M,
    int K,
    int N
) {
    const int nt0 = blockIdx.x * 4;
    const int m0 = blockIdx.y * 128;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles || m0 >= M) return;

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int mw = warp_id >> 2;           // 0..1 (rows 0..63 or 64..127)
    const int nw = warp_id & 3;            // 0..3 (N-tile nt0 + nw)
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int nt = nt0 + nw;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;
    constexpr int A_STRIDE = 72;

    __shared__ uint4 s_tiles_u4[4][BURST_U4];
    __shared__ half s_a[128][A_STRIDE];

    float c0[4][4];
    float c1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        c0[mi][0] = c0[mi][1] = c0[mi][2] = c0[mi][3] = 0.f;
        c1[mi][0] = c1[mi][1] = c1[mi][2] = c1[mi][3] = 0.f;
    }

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        // 1. Coalesced 4x4 uint4 __ldcs load using all 8 warps (2 warps per K-tile -> single load even for K=6!)
        const int dk_ld = nw;
        const int u_idx = lane + (mw << 5);
        if (u_idx < BURST_U4) {
            const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0;
            const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
            s_tiles_u4[dk_ld][u_idx] = __ldcs(g_u4 + u_idx);
        }

        // 2. Cooperative load of A[m0..m0+127, (kt0<<4)..+63] (1024 float4s / 256 threads = 4 loads/thread)
        const int k_base = kt0 << 4;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = threadIdx.x + s * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(gm) * K + k_base + c8);
            }
            *reinterpret_cast<float4*>(&s_a[r][c8]) = v;
        }
        __syncthreads();

        // 3. 4 K-tiles Tensor Core MMA (each warp decodes its N-tile once and reuses across 4 M-tiles!)
        const int m_base = mw * 64;
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[dk][nw * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = dk << 4;

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = m_base + mi * 16 + gid;
                const int r1 = r0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[r0][k_off + tid * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[r1][k_off + tid * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[r0][k_off + tid * 2 + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[r1][k_off + tid * 2 + 8]);
                mma_m16n8k16_f32_f16(c0[mi][0], c0[mi][1], c0[mi][2], c0[mi][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f32_f16(c1[mi][0], c1[mi][1], c1[mi][2], c1[mi][3], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();
    }

    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    const int m_base = mw * 64;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int gm0 = m0 + m_base + mi * 16 + gid;
        const int gm1 = gm0 + 8;
        if (gm0 < M) {
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm0) * N + col0) =
                __halves2half2(__float2half_rn(c0[mi][0]), __float2half_rn(c0[mi][1]));
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm0) * N + col1) =
                __halves2half2(__float2half_rn(c1[mi][0]), __float2half_rn(c1[mi][1]));
        }
        if (gm1 < M) {
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm1) * N + col0) =
                __halves2half2(__float2half_rn(c0[mi][2]), __float2half_rn(c0[mi][3]));
            *reinterpret_cast<half2*>(yh + static_cast<size_t>(gm1) * N + col1) =
                __halves2half2(__float2half_rn(c1[mi][2]), __float2half_rn(c1[mi][3]));
        }
    }
}

// Wave D4: Unified BM=16 x BN=128 Tensor-Core EXL3 GEMM + Fused WHT128_post for M=1..16 (N >= 8192)!
//   - Only 8 accumulators/thread regardless of M=1..16 (zero register growth, ~40 regs, 0 spills!)
//   - 2-stage cp.async.cg double-buffering + ldmatrix.m8n8.x4 -> saturates 288 GB/s GDDR6 at M=1..16!
//   - 100% bit-identical FP32 math between M=1 (Plain 1W) and M=2..16 (Verify-K)!
template <int K_X2, bool MASKED = false>
__global__ void __launch_bounds__(256, 3) exl3_gemm_mma_sm89_m16_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int M,
    int K,
    int N,
    const uint64_t* __restrict__ active_blocks_mask = nullptr
) {
    const int blk128 = blockIdx.x;
    const int nt0 = blk128 * 8;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;
    if constexpr (MASKED) {
        if (((active_blocks_mask[blk128 >> 6] >> (blk128 & 63)) & 1ULL) == 0ULL) return;
    }

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7
    const int tid = lane & 3;              // 0..3
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int A_STRIDE = 72;

    union SharedBuf {
        struct {
            uint4 tiles_u4[2][4][FULL_BURST_U4];
            half  a[16][A_STRIDE];
        } kloop;
        float y[16][128];
    };
    __shared__ SharedBuf smem;

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    const int dk_ld = warp_id >> 1;  // 0..3
    const int side  = warp_id & 1;   // 0..1

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        uint4* s_dst = &smem.kloop.tiles_u4[stage][dk_ld][side * HALF_BURST_U4];
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) cp_async_cg_16(s_dst + lane, g_u4 + lane);
        } else {
            cp_async_cg_16(s_dst + lane, g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) cp_async_cg_16(s_dst + lane + 32, g_u4 + lane + 32);
        }
    };

    issue_tiles(0, 0);
    cp_async_commit();

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const int cur = (kt0 >> 2) & 1;
        const int nxt = cur ^ 1;

        if (threadIdx.x < 128) {
            const int r = threadIdx.x >> 3;
            const int c8 = (threadIdx.x & 7) << 3;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < M) {
                v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(r) * K + (kt0 << 4) + c8);
            }
            *reinterpret_cast<float4*>(&smem.kloop.a[r][c8]) = v;
        }

        if (kt0 + 4 < k_tiles) {
            issue_tiles(nxt, kt0 + 4);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&smem.kloop.tiles_u4[cur][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = (dk << 4) + ld_c;

            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared(a0, a1, a2, a3, &smem.kloop.a[ld_r][k_off]);
            mma_m16n8k16_f32_f16(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f32_f16(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const int sc0 = (warp_id << 4) + (tid << 1);
    const int sc1 = sc0 + 8;
    smem.y[gid][sc0 + 0]     = c0[0]; smem.y[gid][sc0 + 1]     = c0[1];
    smem.y[gid][sc1 + 0]     = c1[0]; smem.y[gid][sc1 + 1]     = c1[1];
    smem.y[gid + 8][sc0 + 0] = c0[2]; smem.y[gid + 8][sc0 + 1] = c0[3];
    smem.y[gid + 8][sc1 + 0] = c1[2]; smem.y[gid + 8][sc1 + 1] = c1[3];
    __syncthreads();

    const int col_local = lane << 2;
    const int col_global = (blk128 << 7) + col_local;
    const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
    const float2 s01 = __half22float2(sc[0]);
    const float2 s23 = __half22float2(sc[1]);
    for (int m = warp_id; m < M; m += 8) {
        const float4 yv = *reinterpret_cast<const float4*>(&smem.y[m][col_local]);
        float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
        wht128_warp_f4(v0, v1, v2, v3);
        half2* dst = reinterpret_cast<half2*>(y_out + static_cast<size_t>(m) * N + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
        dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
    }
}

// Wave D4: Unified BM=16 x BN=64 Split-K Tensor-Core EXL3 GEMM for M=1..16 (N <= 4096)!
//   - 128 threads (4 warps), 8 accumulators/thread, 2-stage cp.async.cg + ldmatrix.m8n8.x4!
//   - Zero memset, zero atomicAdd (disjoint FP32 split output -> f32_splits_to_wht128_post_f16_kernel)!
//   - 100% bit-identical FP32 math between M=1 (Plain 1W) and M=2..16 (Verify-K)!
template <int K_X2>
__global__ void __launch_bounds__(128, 6) exl3_gemm_mma_sm89_m16_splitk_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ yh_f32,
    int M,
    int K,
    int N
) {
    const int nt0 = blockIdx.x * 4;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kt_per_split = k_tiles / num_splits;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = kt_start + kt_per_split;

    const int warp_id = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int nt = nt0 + warp_id;
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int BURST_U4 = 4 * TILE_U4;
    constexpr int A_STRIDE = 72;

    __shared__ uint4 s_tiles_u4[2][4][BURST_U4];
    __shared__ half s_a[16][A_STRIDE];

    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + warp_id) * n_tiles + nt0;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        uint4* s_dst = s_tiles_u4[stage][warp_id];
        if constexpr (BURST_U4 <= 32) {
            if (lane < BURST_U4) cp_async_cg_16(s_dst + lane, g_u4 + lane);
        } else {
            cp_async_cg_16(s_dst + lane, g_u4 + lane);
            if (lane + 32 < BURST_U4) cp_async_cg_16(s_dst + lane + 32, g_u4 + lane + 32);
        }
    };

    issue_tiles(0, kt_start);
    cp_async_commit();

    const int r_ld = threadIdx.x >> 3;
    const int c8_ld = (threadIdx.x & 7) << 3;
    for (int kt0 = kt_start; kt0 < kt_end; kt0 += 4) {
        const int cur = ((kt0 - kt_start) >> 2) & 1;
        const int nxt = cur ^ 1;

        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r_ld < M) {
            v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(r_ld) * K + (kt0 << 4) + c8_ld);
        }
        *reinterpret_cast<float4*>(&s_a[r_ld][c8_ld]) = v;

        if (kt0 + 4 < kt_end) {
            issue_tiles(nxt, kt0 + 4);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&s_tiles_u4[cur][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = (dk << 4) + ld_c;

            uint32_t a0, a1, a2, a3;
            ldmatrix_m8n8_x4_shared(a0, a1, a2, a3, &s_a[ld_r][k_off]);
            mma_m16n8k16_f32_f16(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f32_f16(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();
    }

    const size_t split_base = static_cast<size_t>(split_id) * static_cast<size_t>(M) * static_cast<size_t>(N);
    const int col0 = nt * 16 + tid * 2;
    const int col1 = col0 + 8;
    if (gid < M) {
        float* row = yh_f32 + split_base + static_cast<size_t>(gid) * N;
        row[col0 + 0] = c0[0]; row[col0 + 1] = c0[1];
        row[col1 + 0] = c1[0]; row[col1 + 1] = c1[1];
    }
    if (gid + 8 < M) {
        float* row = yh_f32 + split_base + static_cast<size_t>(gid + 8) * N;
        row[col0 + 0] = c0[2]; row[col0 + 1] = c0[3];
        row[col1 + 0] = c1[2]; row[col1 + 1] = c1[3];
    }
}

// Wave P17: High-Reuse Ada BM=128 x BN=128 EXL3 TC GEMM + Fused WHT128_post:
//   - FP16_ACCUM=true  (K <= 2048): 97.2 TFLOPS Ada mma.f16 + 3 blocks/SM (~80 regs, 0 spills)
//   - FP16_ACCUM=false (K >  2048): exact FP32 mma.f32 + 2 blocks/SM (~112 regs, 0 spills, 2x fewer EXL3 dequants!)
template <int K_X2, bool FP16_ACCUM = true>
__global__ void __launch_bounds__(256, FP16_ACCUM ? 3 : 2) exl3_gemm_mma_sm89_128x128_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;
    const int nt0 = blk128 * 8;
    const int m0 = blockIdx.y * 128;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles || m0 >= M) return;

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7
    const int tid = lane & 3;              // 0..3
    const int ld_r = lane & 15;
    const int ld_c = (lane >> 4) << 3;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int A_STRIDE = 72;

    union SharedBuf {
        struct {
            uint4 tiles_u4[2][4][FULL_BURST_U4];
            half  a[128][A_STRIDE];
        } kloop;
        float y[16][128];
    };
    __shared__ SharedBuf smem;

    uint32_t h0[8][2], h1[8][2];
    float f0[8][4], f1[8][4];
    if constexpr (FP16_ACCUM) {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            h0[mi][0] = 0u; h0[mi][1] = 0u;
            h1[mi][0] = 0u; h1[mi][1] = 0u;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            f0[mi][0] = f0[mi][1] = f0[mi][2] = f0[mi][3] = 0.f;
            f1[mi][0] = f1[mi][1] = f1[mi][2] = f1[mi][3] = 0.f;
        }
    }

    const int dk_ld = warp_id >> 1;  // 0..3
    const int side  = warp_id & 1;   // 0..1

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        uint4* s_dst = &smem.kloop.tiles_u4[stage][dk_ld][side * HALF_BURST_U4];
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) cp_async_cg_16(s_dst + lane, g_u4 + lane);
        } else {
            cp_async_cg_16(s_dst + lane, g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) cp_async_cg_16(s_dst + lane + 32, g_u4 + lane + 32);
        }
    };

    issue_tiles(0, 0);
    cp_async_commit();

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const int cur = (kt0 >> 2) & 1;
        const int nxt = cur ^ 1;
        const int k_base = kt0 << 4;

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = threadIdx.x + s * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(gm) * K + k_base + c8);
            }
            *reinterpret_cast<float4*>(&smem.kloop.a[r][c8]) = v;
        }

        if (kt0 + 4 < k_tiles) {
            issue_tiles(nxt, kt0 + 4);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&smem.kloop.tiles_u4[cur][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = (dk << 4) + ld_c;

            #pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_shared(a0, a1, a2, a3, &smem.kloop.a[mi * 16 + ld_r][k_off]);
                if constexpr (FP16_ACCUM) {
                    mma_m16n8k16_f16_f16(h0[mi][0], h0[mi][1], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16_f16(h1[mi][0], h1[mi][1], a0, a1, a2, a3, b2, b3);
                } else {
                    mma_m16n8k16_f32_f16(f0[mi][0], f0[mi][1], f0[mi][2], f0[mi][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f32_f16(f1[mi][0], f1[mi][1], f1[mi][2], f1[mi][3], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    const int col_local = lane << 2;
    const int col_global = (blk128 << 7) + col_local;
    const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
    const float2 s01 = __half22float2(sc[0]);
    const float2 s23 = __half22float2(sc[1]);
    const int sc0 = (warp_id << 4) + (tid << 1);
    const int sc1 = sc0 + 8;

    #pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        if constexpr (FP16_ACCUM) {
            const float2 f0a = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][0]));
            const float2 f1a = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][0]));
            const float2 f0b = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][1]));
            const float2 f1b = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][1]));
            smem.y[gid][sc0 + 0]     = f0a.x; smem.y[gid][sc0 + 1]     = f0a.y;
            smem.y[gid][sc1 + 0]     = f1a.x; smem.y[gid][sc1 + 1]     = f1a.y;
            smem.y[gid + 8][sc0 + 0] = f0b.x; smem.y[gid + 8][sc0 + 1] = f0b.y;
            smem.y[gid + 8][sc1 + 0] = f1b.x; smem.y[gid + 8][sc1 + 1] = f1b.y;
        } else {
            smem.y[gid][sc0 + 0]     = f0[mi][0]; smem.y[gid][sc0 + 1]     = f0[mi][1];
            smem.y[gid][sc1 + 0]     = f1[mi][0]; smem.y[gid][sc1 + 1]     = f1[mi][1];
            smem.y[gid + 8][sc0 + 0] = f0[mi][2]; smem.y[gid + 8][sc0 + 1] = f0[mi][3];
            smem.y[gid + 8][sc1 + 0] = f1[mi][2]; smem.y[gid + 8][sc1 + 1] = f1[mi][3];
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lr = warp_id + (p << 3);
            const int gm = m0 + (mi << 4) + lr;
            if (gm < M) {
                const float4 yv = *reinterpret_cast<const float4*>(&smem.y[lr][col_local]);
                float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
                wht128_warp_f4(v0, v1, v2, v3);
                half2* dst = reinterpret_cast<half2*>(y_out + static_cast<size_t>(gm) * N + col_global);
                dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
                dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
            }
        }
        __syncthreads();
    }
}

// Wave P9: Dual-Precision Ada BM=64 x BN=128 EXL3 GEMM + Fused WHT128_post:
//   - FP16_ACCUM=true  (K <= 2048): 97.2 TFLOPS Ada mma.f16 + 3-4 blocks/SM (64-71 regs)!
//   - FP16_ACCUM=false (K >  2048): exact FP32 mma.f32 for 256-step K=4096 projections (zero 40L drift)!
template <int K_X2, bool FP16_ACCUM>
__global__ void __launch_bounds__(256, FP16_ACCUM ? 3 : 2) exl3_gemm_mma_sm89_64x128_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int M,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;
    const int nt0 = blk128 * 8;
    const int m0 = blockIdx.y * 64;
    const int n_tiles = N >> 4;
    if (nt0 >= n_tiles || m0 >= M) return;

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..7 (owns N-tile nt0 + warp_id!)
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;             // 0..7
    const int tid = lane & 3;              // 0..3
    const int ld_r = lane & 15;            // 0..15 for ldmatrix.m8n8.x4
    const int ld_c = (lane >> 4) << 3;     // 0 or 8 for ldmatrix.m8n8.x4

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;
    constexpr int HALF_BURST_U4 = 4 * TILE_U4;
    constexpr int FULL_BURST_U4 = 8 * TILE_U4;
    constexpr int A_STRIDE = 72;           // 64 + 8 padding (16-byte aligned!)

    union SharedBuf {
        struct {
            uint4 tiles_u4[2][4][FULL_BURST_U4];
            half  a[64][A_STRIDE];
        } kloop;
        float y[16][128];
    };
    __shared__ SharedBuf smem;

    uint32_t h0[4][2], h1[4][2];
    float f0[4][4], f1[4][4];
    if constexpr (FP16_ACCUM) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            h0[mi][0] = 0u; h0[mi][1] = 0u;
            h1[mi][0] = 0u; h1[mi][1] = 0u;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            f0[mi][0] = f0[mi][1] = f0[mi][2] = f0[mi][3] = 0.f;
            f1[mi][0] = f1[mi][1] = f1[mi][2] = f1[mi][3] = 0.f;
        }
    }

    const int dk_ld = warp_id >> 1;  // 0..3
    const int side  = warp_id & 1;   // 0..1 (4 N-tiles each)

    auto issue_tiles = [&](int stage, int kt0) {
        const size_t t_base = static_cast<size_t>(kt0 + dk_ld) * n_tiles + nt0 + (side << 2);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + t_base * TILE_U16);
        uint4* s_dst = &smem.kloop.tiles_u4[stage][dk_ld][side * HALF_BURST_U4];
        if constexpr (HALF_BURST_U4 <= 32) {
            if (lane < HALF_BURST_U4) cp_async_cg_16(s_dst + lane, g_u4 + lane);
        } else {
            cp_async_cg_16(s_dst + lane, g_u4 + lane);
            if (lane + 32 < HALF_BURST_U4) cp_async_cg_16(s_dst + lane + 32, g_u4 + lane + 32);
        }
    };

    issue_tiles(0, 0);
    cp_async_commit();

    for (int kt0 = 0; kt0 < k_tiles; kt0 += 4) {
        const int cur = (kt0 >> 2) & 1;
        const int nxt = cur ^ 1;

        const int k_base = kt0 << 4;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = threadIdx.x + s * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gm < M) {
                v = *reinterpret_cast<const float4*>(xh + static_cast<size_t>(gm) * K + k_base + c8);
            }
            *reinterpret_cast<float4*>(&smem.kloop.a[r][c8]) = v;
        }

        if (kt0 + 4 < k_tiles) {
            issue_tiles(nxt, kt0 + 4);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            uint32_t* my_tile = reinterpret_cast<uint32_t*>(&smem.kloop.tiles_u4[cur][dk][warp_id * TILE_U4]);
            half2 w[4];
            if constexpr (K_X2 == 5)       exl3::dq8_k25_mul1(my_tile, lane, w);
            else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
            else if constexpr (K_X2 == 8)  exl3::dq8_int_mul1<4>(my_tile, lane, w);
            else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&w[0]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&w[1]);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&w[2]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&w[3]);
            const int k_off = (dk << 4) + ld_c;

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_shared(a0, a1, a2, a3, &smem.kloop.a[mi * 16 + ld_r][k_off]);
                if constexpr (FP16_ACCUM) {
                    mma_m16n8k16_f16_f16(h0[mi][0], h0[mi][1], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16_f16(h1[mi][0], h1[mi][1], a0, a1, a2, a3, b2, b3);
                } else {
                    mma_m16n8k16_f32_f16(f0[mi][0], f0[mi][1], f0[mi][2], f0[mi][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f32_f16(f1[mi][0], f1[mi][1], f1[mi][2], f1[mi][3], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        __syncthreads();
    }

    // 4. Fused Epilogue: WHT128_post * svh in 4 passes of 16 rows (0 yh global DRAM traffic!)
    const int col_local = lane << 2;
    const int col_global = (blk128 << 7) + col_local;
    const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
    const float2 s01 = __half22float2(sc[0]);
    const float2 s23 = __half22float2(sc[1]);
    const int sc0 = (warp_id << 4) + (tid << 1);
    const int sc1 = sc0 + 8;

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        if constexpr (FP16_ACCUM) {
            const float2 f0a = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][0]));
            const float2 f1a = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][0]));
            const float2 f0b = __half22float2(*reinterpret_cast<const half2*>(&h0[mi][1]));
            const float2 f1b = __half22float2(*reinterpret_cast<const half2*>(&h1[mi][1]));
            smem.y[gid][sc0 + 0]     = f0a.x; smem.y[gid][sc0 + 1]     = f0a.y;
            smem.y[gid][sc1 + 0]     = f1a.x; smem.y[gid][sc1 + 1]     = f1a.y;
            smem.y[gid + 8][sc0 + 0] = f0b.x; smem.y[gid + 8][sc0 + 1] = f0b.y;
            smem.y[gid + 8][sc1 + 0] = f1b.x; smem.y[gid + 8][sc1 + 1] = f1b.y;
        } else {
            smem.y[gid][sc0 + 0]     = f0[mi][0]; smem.y[gid][sc0 + 1]     = f0[mi][1];
            smem.y[gid][sc1 + 0]     = f1[mi][0]; smem.y[gid][sc1 + 1]     = f1[mi][1];
            smem.y[gid + 8][sc0 + 0] = f0[mi][2]; smem.y[gid + 8][sc0 + 1] = f0[mi][3];
            smem.y[gid + 8][sc1 + 0] = f1[mi][2]; smem.y[gid + 8][sc1 + 1] = f1[mi][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int r_local = warp_id + (ri << 3);
            const int gm = m0 + mi * 16 + r_local;
            if (gm < M) {
                const float4 yv = *reinterpret_cast<const float4*>(&smem.y[r_local][col_local]);
                float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
                wht128_warp_f4(v0, v1, v2, v3);
                half2* dst = reinterpret_cast<half2*>(y_out + static_cast<size_t>(gm) * N + col_global);
                dst[0] = __halves2half2(__float2half_rn(v0 * s01.x), __float2half_rn(v1 * s01.y));
                dst[1] = __halves2half2(__float2half_rn(v2 * s23.x), __float2half_rn(v3 * s23.y));
            }
        }
        __syncthreads();
    }
}

template <int MAX_M>
__global__ void exl3_gemv_sm89_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ yh,
    int M,
    int K,
    int N,
    int k_x2
) {
    const int nt = blockIdx.x;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    const int k_tiles = K >> 4;
    const int warp_id = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int tile_u16 = k_x2 * 8;
    const int tile_u32_words = k_x2 * 4;   // 16 (K=2), 20 (K=2.5), 32 (K=4), 48 (K=6)

    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint32_t s_tiles[8][48];
    __shared__ half s_x1[4096];
    const bool use_sx = (MAX_M == 1) && (K <= 4096);
    if (use_sx) {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            s_x1[i] = xh[i];
        }
        __syncthreads();
    }

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    uint32_t* my_tile = s_tiles[warp_id];
    for (int kt = warp_id; kt < k_tiles; kt += 8) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint32_t* g_tile = reinterpret_cast<const uint32_t*>(trellis + tile_idx * tile_u16);

        // Coalesced streaming load (evict-first __ldcs avoids thrashing 32 MB L2!)
        if (lane < tile_u32_words) my_tile[lane] = __ldcs(g_tile + lane);
        if (tile_u32_words > 32 && (lane + 32) < tile_u32_words) {
            my_tile[lane + 32] = __ldcs(g_tile + lane + 32);
        }
        __syncwarp();

        half2 w[4];
        exl3::dq8_mul1_dispatch(k_x2, my_tile, lane, w);

        const float w00 = __half2float(__low2half(w[0]));
        const float w01 = __half2float(__high2half(w[0]));
        const float w02 = __half2float(__low2half(w[1]));
        const float w03 = __half2float(__high2half(w[1]));
        const float w10 = __half2float(__low2half(w[2]));
        const float w11 = __half2float(__high2half(w[2]));
        const float w12 = __half2float(__low2half(w[3]));
        const float w13 = __half2float(__high2half(w[3]));

        const int k_base = kt << 4;
        if constexpr (MAX_M == 1) {
            const half* xm = use_sx ? (s_x1 + k_base) : (xh + k_base);
            const float x0 = __half2float(xm[r0]);
            const float x1 = __half2float(xm[r0 + 1]);
            const float x2 = __half2float(xm[r0 + 8]);
            const float x3 = __half2float(xm[r0 + 9]);
            acc0[0] = fmaf(x0, w00, fmaf(x1, w01, fmaf(x2, w02, fmaf(x3, w03, acc0[0]))));
            acc1[0] = fmaf(x0, w10, fmaf(x1, w11, fmaf(x2, w12, fmaf(x3, w13, acc1[0]))));
        } else {
            for (int m = 0; m < M; ++m) {
                const half* xm = xh + static_cast<size_t>(m) * K + k_base;
                const float x0 = __half2float(xm[r0]);
                const float x1 = __half2float(xm[r0 + 1]);
                const float x2 = __half2float(xm[r0 + 8]);
                const float x3 = __half2float(xm[r0 + 9]);
                acc0[m] = fmaf(x0, w00, fmaf(x1, w01, fmaf(x2, w02, fmaf(x3, w03, acc0[m]))));
                acc1[m] = fmaf(x0, w10, fmaf(x1, w11, fmaf(x2, w12, fmaf(x3, w13, acc1[m]))));
            }
        }
    }

    // Reduce across the 4 lanes that share the same c0 (lanes {4*c0 + 0..3}) via XOR 1, 2.
    __shared__ float smem[8][MAX_M][16];
    for (int m = 0; m < M; ++m) {
        float s0 = acc0[m];
        float s1 = acc1[m];
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if ((lane & 3) == 0) {
            smem[warp_id][m][c0] = s0;
            smem[warp_id][m][c0 + 8] = s1;
        }
    }
    __syncthreads();

    // Final cross-warp reduction (8 warps -> output 16 columns)
    if (warp_id == 0 && lane < 16) {
        const int col = nt * 16 + lane;
        for (int m = 0; m < M; ++m) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += smem[w][m][lane];
            yh[static_cast<size_t>(m) * N + col] = __float2half_rn(sum);
        }
    }
}

// Decode EXL3 token embeddings: 1 block (256 threads) per (token, group_of_256).
// Qwen4 hidden=2048 -> 8 groups of 256 -> 97 uint16/group (word 0 = fp16 scale, words 1..96 = K=6 ring).
__global__ void exl3_embed_lookup_f16_kernel(
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ signs,
    const int32_t* __restrict__ token_ids,
    half* __restrict__ out_hidden,
    int row_words_u16,
    int num_tokens
) {
    const int tok_idx = blockIdx.y;
    const int grp = blockIdx.x;  // 0..7
    const int tid = threadIdx.x; // 0..255
    if (tok_idx >= num_tokens) return;

    const int32_t tid_val = token_ids[tok_idx];
    const uint16_t* row_ptr = trellis + static_cast<size_t>(tid_val) * row_words_u16 + grp * 97;

    __shared__ uint16_t stream[96];
    __shared__ float s_buf[256];
    const float scale = __half2float(__ushort_as_half(row_ptr[0]));
    if (tid < 96) {
        stream[tid] = row_ptr[1 + tid];
    }
    __syncthreads();

    // Unpack K=6 symbol ring (exact mirror of ngram_codec.py unpack_rows):
    //   state[i] = symbol[i] | (symbol[i-1] << 6) | (symbol[i-2] << 12) masked to 16 bits.
    auto get_sym = [&](int pos) -> uint32_t {
        int bit = pos * 6;
        int w0 = bit >> 4;
        int w1 = (w0 + 1 == 96) ? 0 : (w0 + 1);
        uint32_t win = static_cast<uint32_t>(stream[w0]) | (static_cast<uint32_t>(stream[w1]) << 16);
        return (win >> (bit & 15)) & 63u;
    };
    const int p0 = tid;
    const int p1 = (tid + 255) & 255;
    const int p2 = (tid + 254) & 255;
    uint32_t state = (get_sym(p0) | (get_sym(p1) << 6) | (get_sym(p2) << 12)) & 0xffffu;
    s_buf[tid] = __half2float(exl3::decode_mul1_1(state)) * scale;
    __syncthreads();

    // Orthonormal 256-point Walsh-Hadamard transform in shared memory
    for (int stride = 1; stride < 256; stride <<= 1) {
        float a = s_buf[tid];
        float b = s_buf[tid ^ stride];
        __syncthreads();
        s_buf[tid] = (tid & stride) ? (b - a) : (a + b);
        __syncthreads();
    }

    const float val = s_buf[tid] * kInvSqrt256 * __half2float(signs[grp * 256 + tid]);
    out_hidden[static_cast<size_t>(tok_idx) * 2048 + grp * 256 + tid] = __float2half_rn(val);
}

// Decode NG8 PLE rows: 1 block (128 threads) per unique row.
// packed: [U, 65] uint16 (word 0 = fp16 scale, words 1..64 = K=8 ring for 128 elems).
__global__ void ng8_ple_dequant_f16_kernel(
    const uint16_t* __restrict__ packed_rows,
    const uint8_t* __restrict__ unique_heads,
    const half* __restrict__ head_bias,
    half* __restrict__ out_rows,
    int num_unique
) {
    const int u = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    if (u >= num_unique) return;

    const uint16_t* row = packed_rows + static_cast<size_t>(u) * 65;
    const float scale = __half2float(__ushort_as_half(row[0]));

    // For K=8, symbols are simply bytes in the 128-byte stream (row[1..64])!
    // state[i] = sym[i] | (sym[(i - 1) & 127] << 8)
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(row + 1);
    const uint32_t s0 = bytes[tid];
    const uint32_t s1 = bytes[(tid + 127) & 127];
    const uint32_t state = s0 | (s1 << 8);

    const int h = static_cast<int>(unique_heads[u]);
    const float bias = __half2float(head_bias[h * 128 + tid]);
    const float val = __half2float(exl3::decode_mul1_1(state)) * scale + bias;
    out_rows[static_cast<size_t>(u) * 128 + tid] = __float2half_rn(val);
}

}  // namespace

Exl3KernelCounters& exl3_counters() {
    static Exl3KernelCounters c;
    return c;
}

namespace {
int g_exl3_force_ref = -1;
}

bool exl3_force_reference() {
    if (g_exl3_force_ref < 0) {
        const char* v = std::getenv("QWEN4_CUDA_REF");
        g_exl3_force_ref = (v && v[0] == '1') ? 1 : 0;
    }
    return g_exl3_force_ref != 0;
}

void exl3_set_force_reference(bool force) {
    g_exl3_force_ref = force ? 1 : 0;
}

namespace {
struct KProfRow { char name[48]; double ms; long n; };
KProfRow g_kprof_rows[96];
int g_kprof_n = 0;
int g_kprof_on = -1;
}

bool kprof_enabled() {
    if (g_kprof_on < 0) {
        const char* v = std::getenv("QWEN4_KPROF");
        g_kprof_on = (v && v[0] == '1') ? 1 : 0;
    }
    return g_kprof_on != 0;
}

void kprof_add(const char* name, double ms) {
    for (int i = 0; i < g_kprof_n; ++i) {
        if (std::strncmp(g_kprof_rows[i].name, name, sizeof(g_kprof_rows[i].name) - 1) == 0) {
            g_kprof_rows[i].ms += ms;
            g_kprof_rows[i].n += 1;
            return;
        }
    }
    if (g_kprof_n < 96) {
        KProfRow& r = g_kprof_rows[g_kprof_n++];
        std::snprintf(r.name, sizeof(r.name), "%s", name);
        r.ms = ms;
        r.n = 1;
    }
}

void kprof_reset() { g_kprof_n = 0; }

void kprof_dump() {
    if (!kprof_enabled()) return;
    double tot = 0.0;
    for (int i = 0; i < g_kprof_n; ++i) tot += g_kprof_rows[i].ms;
    std::printf("=== KPROF (stream-synchronized sub-nodes, total %.2f ms) ===\n", tot);
    for (int i = 0; i < g_kprof_n; ++i) {
        std::printf("  %-40s %10.2f ms  n=%-7ld %5.1f%%\n", g_kprof_rows[i].name, g_kprof_rows[i].ms,
                    g_kprof_rows[i].n, 100.0 * g_kprof_rows[i].ms / (tot > 0 ? tot : 1.0));
    }
}

void launch_wht128_pre_f16(
    const half* x,
    const half* suh,
    half* xh,
    int rows,
    int dim,
    cudaStream_t stream
) {
    const int total_warps = rows * (dim >> 7);
    const int threads = 256;
    const int warps_per_block = threads >> 5;
    const int grid = (total_warps + warps_per_block - 1) / warps_per_block;
    wht128_f16_kernel<true, false><<<grid, threads, 0, stream>>>(x, suh, xh, rows, dim);
}

void launch_wht128_post_f16(
    const half* yh,
    const half* svh,
    half* y,
    int rows,
    int dim,
    cudaStream_t stream
) {
    const int total_warps = rows * (dim >> 7);
    const int threads = 256;
    const int warps_per_block = threads >> 5;
    const int grid = (total_warps + warps_per_block - 1) / warps_per_block;
    wht128_f16_kernel<false, true><<<grid, threads, 0, stream>>>(yh, svh, y, rows, dim);
}

void launch_exl3_reconstruct_f16(
    const Exl3Matrix& w,
    half* out_kn,
    int n_tile_start,
    int n_tile_count,
    cudaStream_t stream
) {
    const int k_tiles = w.in_features >> 4;
    const int n_tiles_total = w.out_features >> 4;
    const int total_warps = k_tiles * n_tile_count;
    const int threads = 256;
    const int warps_per_block = threads >> 5;
    const int grid = (total_warps + warps_per_block - 1) / warps_per_block;
    exl3_reconstruct_f16_kernel<<<grid, threads, 0, stream>>>(
        w.trellis, out_kn, k_tiles, n_tiles_total, n_tile_start, n_tile_count, w.k_x2
    );
}

void launch_exl3_linear_f16(
    cublasHandle_t cublas,
    const Exl3Matrix& w,
    const half* x,
    half* y,
    half* scratch_xh,
    half* scratch_yh,
    half* scratch_w_recon,
    int rows,
    cudaStream_t stream
) {
    char kp_pre[48] = "", kp_mm[48] = "";
    if (kprof_enabled()) {
        std::snprintf(kp_pre, sizeof(kp_pre), "exl3.wht_pre K%d", w.in_features);
        std::snprintf(kp_mm, sizeof(kp_mm), "exl3.gemm %dx%d k%d r%s", w.in_features, w.out_features, w.k_x2,
                      rows <= 16 ? "<=16" : (rows < 64 ? "<64" : (rows < 128 ? "<128" : ">=128")));
    }
    {
        KProfScope kp(kp_pre, stream);
        launch_wht128_pre_f16(x, reinterpret_cast<const half*>(w.suh), scratch_xh, rows, w.in_features, stream);
    }
    KProfScope kp(kp_mm, stream);

    const bool use_ref = exl3_force_reference();
    if (!use_ref && rows >= 1 && rows <= 16) {
        exl3_counters().gemv_fast += 1;
        const int n_tiles = w.out_features >> 4;
        // Wave D4: Unified BM=16 Tensor-Core MMA for M=1..16 (N >= 8192 uses fused post, zero extra split-K DRAM write!)
        if (w.out_features >= 8192 && (w.out_features % 128 == 0) && ((w.in_features >> 4) % 4 == 0)) {
            const int blocks128 = w.out_features >> 7;
            const half* svh = reinterpret_cast<const half*>(w.svh);
            if (w.k_x2 == 12)      exl3_gemm_mma_sm89_m16_fused_post_kernel<12><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_m16_fused_post_kernel<8><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_m16_fused_post_kernel<5><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            else                   exl3_gemm_mma_sm89_m16_fused_post_kernel<4><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            return;
        }
        auto dispatch_m16_splitk = [&](dim3 grid, float* yh_f32) {
            if (w.k_x2 == 12)      exl3_gemm_mma_sm89_m16_splitk_kernel<12><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, yh_f32, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_m16_splitk_kernel<8><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, yh_f32, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_m16_splitk_kernel<5><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, yh_f32, rows, w.in_features, w.out_features);
            else                   exl3_gemm_mma_sm89_m16_splitk_kernel<4><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, yh_f32, rows, w.in_features, w.out_features);
        };
        if (w.out_features <= 1024 && w.in_features >= 1024 && (n_tiles % 4 == 0) && ((w.in_features >> 4) % 32 == 0)) {
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            dispatch_m16_splitk(dim3(n_tiles >> 2, 8), yh_f32);
            const int warps = rows * (w.out_features >> 7);
            f32_splits_to_wht128_post_f16_kernel<8><<<(warps + 7) / 8, 256, 0, stream>>>(
                yh_f32, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features
            );
            return;
        }
        if ((w.out_features == 4096 || w.out_features == 2048) && ((w.in_features >> 4) % 16 == 0)) {
            const int splits = (w.out_features == 4096) ? 2 : 4;
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            dispatch_m16_splitk(dim3(n_tiles >> 2, splits), yh_f32);
            const int warps = rows * (w.out_features >> 7);
            if (splits == 2) {
                f32_splits_to_wht128_post_f16_kernel<2><<<(warps + 7) / 8, 256, 0, stream>>>(
                    yh_f32, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features);
            } else {
                f32_splits_to_wht128_post_f16_kernel<4><<<(warps + 7) / 8, 256, 0, stream>>>(
                    yh_f32, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features);
            }
            return;
        }
        if (rows == 1) {
            dim3 grid(n_tiles, 1);
            if (w.k_x2 == 12)      exl3_gemv_m1_fast_kernel<12, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m1_fast_kernel<8, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m1_fast_kernel<5, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else                   exl3_gemv_m1_fast_kernel<4, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
        } else {
            exl3_gemv_sm89_kernel<9><<<n_tiles, 256, 0, stream>>>(
                scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features, w.k_x2
            );
        }
    } else if (!use_ref && rows > 16 && ((w.out_features >> 4) % 4 == 0) && ((w.in_features >> 4) % 4 == 0)) {
        // Native Ada sm_89 Tensor Core EXL3 GEMM (zero reconstruct buffer, zero cuBLAS slicing!)
        exl3_counters().gemv_fast += 1;
        if (rows >= 128 && w.in_features <= 4096 && w.out_features >= 2048 && (w.out_features % 128 == 0)) {
            static bool carveout128_set = false;
            if (!carveout128_set) {
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<12, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<8, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<5, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<4, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<12, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_128x128_fused_post_kernel<8, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                carveout128_set = true;
            }
            dim3 grid(w.out_features >> 7, (rows + 127) / 128);
            const half* svh = reinterpret_cast<const half*>(w.svh);
            if (w.in_features <= 2048) {
                if (w.k_x2 == 12)      exl3_gemm_mma_sm89_128x128_fused_post_kernel<12, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_128x128_fused_post_kernel<8, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_128x128_fused_post_kernel<5, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else                   exl3_gemm_mma_sm89_128x128_fused_post_kernel<4, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            } else {
                if (w.k_x2 == 12)      exl3_gemm_mma_sm89_128x128_fused_post_kernel<12, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_128x128_fused_post_kernel<8, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_128x128_fused_post_kernel<5, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else                   exl3_gemm_mma_sm89_128x128_fused_post_kernel<4, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            }
            return;
        }
        if (rows >= 64 && (w.out_features % 128 == 0)) {
            static bool carveout_set = false;
            if (!carveout_set) {
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<12, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<8, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<5, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<4, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<8, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                cudaFuncSetAttribute(exl3_gemm_mma_sm89_64x128_fused_post_kernel<12, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                carveout_set = true;
            }
            dim3 grid(w.out_features >> 7, (rows + 63) / 64);
            const half* svh = reinterpret_cast<const half*>(w.svh);
            const bool use_f16_mma = (w.in_features <= 2048);
            if (use_f16_mma) {
                if (w.k_x2 == 12)      exl3_gemm_mma_sm89_64x128_fused_post_kernel<12, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_64x128_fused_post_kernel<8, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_64x128_fused_post_kernel<5, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else                   exl3_gemm_mma_sm89_64x128_fused_post_kernel<4, true><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            } else {
                if (w.k_x2 == 12)      exl3_gemm_mma_sm89_64x128_fused_post_kernel<12, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_64x128_fused_post_kernel<8, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_64x128_fused_post_kernel<5, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
                else                   exl3_gemm_mma_sm89_64x128_fused_post_kernel<4, false><<<grid, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features);
            }
            return;
        }
        const int n_groups = (w.out_features >> 4) >> 2;
        dim3 grid(n_groups, (rows + 31) / 32);
        if (w.k_x2 == 12)      exl3_gemm_mma_sm89_kernel<12, 32><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features);
        else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_kernel<8, 32><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features);
        else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_kernel<5, 32><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features);
        else                   exl3_gemm_mma_sm89_kernel<4, 32><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features);
    } else {
        if (use_ref) exl3_counters().ref_fallbacks += 1;
        else exl3_counters().gemm_recon_cublas += 1;

        cublasSetStream(cublas, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const int max_slice_n = 128;
        for (int n0 = 0; n0 < w.out_features; n0 += max_slice_n) {
            const int n_slice = std::min(max_slice_n, w.out_features - n0);
            launch_exl3_reconstruct_f16(w, scratch_w_recon, n0 >> 4, n_slice >> 4, stream);
            // Row-major yh[rows, N] = xh[rows, K] @ W[K, n_slice]
            // In column-major cuBLAS: yh^T[n_slice, rows] = W^T[n_slice, K] @ xh^T[K, rows]
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n_slice,
                rows,
                w.in_features,
                &alpha,
                scratch_w_recon, CUDA_R_16F, n_slice,
                scratch_xh, CUDA_R_16F, w.in_features,
                &beta,
                scratch_yh + n0, CUDA_R_16F, w.out_features,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
    }

    launch_wht128_post_f16(scratch_yh, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features, stream);
}

void launch_exl3_lm_head_masked_m1(
    const Exl3Matrix& w,
    const half* x,
    half* y,
    half* scratch_xh,
    const uint64_t* d_active_chunks_mask,
    cudaStream_t stream
) {
    launch_wht128_pre_f16(x, reinterpret_cast<const half*>(w.suh), scratch_xh, 1, w.in_features, stream);
    exl3_counters().gemv_fast += 1;
    const int blocks128 = w.out_features >> 7;
    const half* svh = reinterpret_cast<const half*>(w.svh);
    if (w.k_x2 == 12)      exl3_gemv_m1_fused_post_masked_kernel<12><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, d_active_chunks_mask, w.in_features, w.out_features);
    else if (w.k_x2 == 8)  exl3_gemv_m1_fused_post_masked_kernel<8><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, d_active_chunks_mask, w.in_features, w.out_features);
    else if (w.k_x2 == 5)  exl3_gemv_m1_fused_post_masked_kernel<5><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, d_active_chunks_mask, w.in_features, w.out_features);
    else                   exl3_gemv_m1_fused_post_masked_kernel<4><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, d_active_chunks_mask, w.in_features, w.out_features);
}

void launch_exl3_lm_head_masked_m16(
    const Exl3Matrix& w,
    const half* x,
    half* y,
    half* scratch_xh,
    const uint64_t* d_active_blocks_mask,
    int rows,
    cudaStream_t stream
) {
    launch_wht128_pre_f16(x, reinterpret_cast<const half*>(w.suh), scratch_xh, rows, w.in_features, stream);
    exl3_counters().gemv_fast += 1;
    const int blocks128 = w.out_features >> 7;
    const half* svh = reinterpret_cast<const half*>(w.svh);
    if (w.k_x2 == 12)      exl3_gemm_mma_sm89_m16_fused_post_kernel<12, true><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features, d_active_blocks_mask);
    else if (w.k_x2 == 8)  exl3_gemm_mma_sm89_m16_fused_post_kernel<8, true><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features, d_active_blocks_mask);
    else if (w.k_x2 == 5)  exl3_gemm_mma_sm89_m16_fused_post_kernel<5, true><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features, d_active_blocks_mask);
    else                   exl3_gemm_mma_sm89_m16_fused_post_kernel<4, true><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, svh, y, rows, w.in_features, w.out_features, d_active_blocks_mask);
}

void launch_exl3_embed_lookup_f16(
    const Exl3EmbeddingTable& emb,
    const int32_t* token_ids,
    half* out_hidden,
    int num_tokens,
    cudaStream_t stream
) {
    dim3 grid(8, num_tokens);
    exl3_embed_lookup_f16_kernel<<<grid, 256, 0, stream>>>(
        emb.trellis,
        reinterpret_cast<const half*>(emb.signs),
        token_ids,
        out_hidden,
        emb.row_words_u16,
        num_tokens
    );
}

void launch_ng8_ple_dequant_f16(
    const uint16_t* packed_rows,
    const uint8_t* unique_heads,
    const half* head_bias,
    half* out_rows,
    int num_unique,
    cudaStream_t stream
) {
    if (num_unique <= 0) return;
    ng8_ple_dequant_f16_kernel<<<num_unique, 128, 0, stream>>>(
        packed_rows, unique_heads, head_bias, out_rows, num_unique
    );
}

}  // namespace qwen4
