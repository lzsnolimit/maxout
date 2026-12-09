#include "kernels/exl3_gemv_gemm.cuh"
#include "kernels/exl3_codebook.cuh"

#include <algorithm>
#include <cstdlib>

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

__global__ void f32_to_wht128_post_f16_kernel(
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
    const size_t off = static_cast<size_t>(m) * dim + col;
    float4 fv = reinterpret_cast<const float4*>(yh_f32 + off)[0];
    float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
    wht128_warp_f4(v0, v1, v2, v3);
    const half2* sc = reinterpret_cast<const half2*>(svh + col);
    float2 s01 = __half22float2(sc[0]);
    float2 s23 = __half22float2(sc[1]);
    v0 *= s01.x;
    v1 *= s01.y;
    v2 *= s23.x;
    v3 *= s23.y;
    half2* dst = reinterpret_cast<half2*>(y_out + off);
    dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
    dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
}

// Fused M=1 EXL3 GEMV + WHT128_post * svh epilogue (ZERO yh global round-trip, ZERO wht128_post launch!):
//   1 block (256 threads = 8 warps) computes 8 adjacent N-tiles = 128 output columns (= 1 exact WHT128 block!).
//   Each warp w (0..7) computes 1 N-tile (16 cols) across all K-tiles using uint4 __ldcs loads + shared s_x[K],
//   writes its 16 floats to s_y[128], then warp 0 executes wht128_warp_f4 + * svh and writes y_out directly!
//   Used for N >= 4096 (gdn in_proj_qkv/z, qsa q_proj, lm_head) where grid >= 32 saturates all 34 SMs!
template <int K_X2>
__global__ void exl3_gemv_m1_fused_post_kernel(
    const half* __restrict__ xh,
    const uint16_t* __restrict__ trellis,
    const half* __restrict__ svh,
    half* __restrict__ y_out,
    int K,
    int N
) {
    const int blk128 = blockIdx.x;  // 0 .. (N/128) - 1
    const int warp_id = threadIdx.x >> 5;  // 0..7 -> N-tile within this 128-col block
    const int lane = threadIdx.x & 31;
    const int nt = blk128 * 8 + warp_id;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;  // 4 (K=2), 5 (K=2.5), 8 (K=4), 12 (K=6)

    const int k_tiles = K >> 4;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[8][TILE_U4];
    __shared__ half s_x[4096];
    const bool use_sx = (K <= 4096);
    if (use_sx) {
        const float4* x4 = reinterpret_cast<const float4*>(xh);
        float4* sx4 = reinterpret_cast<float4*>(s_x);
        const int n4 = K >> 3;
        for (int i = threadIdx.x; i < n4; i += 256) sx4[i] = x4[i];
        __syncthreads();
    }

    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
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

    __shared__ float s_y[128];
    if ((lane & 3) == 0) {
        s_y[warp_id * 16 + c0] = acc0;
        s_y[warp_id * 16 + c0 + 8] = acc1;
    }
    __syncthreads();

    // Warp 0 applies orthonormal WHT128 * svh directly in registers and writes y_out!
    if (warp_id == 0) {
        const int col_local = lane << 2;
        float v0 = s_y[col_local + 0];
        float v1 = s_y[col_local + 1];
        float v2 = s_y[col_local + 2];
        float v3 = s_y[col_local + 3];
        wht128_warp_f4(v0, v1, v2, v3);
        const int col_global = (blk128 << 7) + col_local;
        const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
        v0 *= __half2float(__low2half(sc[0]));
        v1 *= __half2float(__high2half(sc[0]));
        v2 *= __half2float(__low2half(sc[1]));
        v3 *= __half2float(__high2half(sc[1]));
        half2* dst = reinterpret_cast<half2*>(y_out + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
        dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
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

// Fused multi-row (M=2..5) EXL3 GEMV + WHT128_post * svh for ultra-wide N >= 16384 (batched lm_head!).
// Reads 243 MiB lm_head ONCE for all M rows with ZERO yh[M, 248320] global round-trip and high L1 occupancy!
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
    const int warp_id = threadIdx.x >> 5;  // 0..7 -> 1 N-tile per warp
    const int lane = threadIdx.x & 31;
    const int nt = blk128 * 8 + warp_id;
    const int n_tiles = N >> 4;
    if (nt >= n_tiles) return;

    constexpr int TILE_U16 = K_X2 * 8;
    constexpr int TILE_U4 = K_X2;

    const int k_tiles = K >> 4;
    const int r0 = (lane & 3) << 1;
    const int c0 = lane >> 2;

    __shared__ uint4 s_tiles_u4[8][TILE_U4];

    float acc0[M_EXACT], acc1[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t* my_tile = reinterpret_cast<uint32_t*>(s_tiles_u4[warp_id]);
    for (int kt = 0; kt < k_tiles; ++kt) {
        const size_t tile_idx = static_cast<size_t>(kt) * n_tiles + nt;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(trellis + tile_idx * TILE_U16);
        if (lane < TILE_U4) s_tiles_u4[warp_id][lane] = __ldcs(g_u4 + lane);
        __syncwarp();

        half2 w[4];
        if constexpr (K_X2 == 8)       exl3::dq8_int_mul1<4>(my_tile, lane, w);
        else if constexpr (K_X2 == 12) exl3::dq8_int_mul1<6>(my_tile, lane, w);
        else if constexpr (K_X2 == 5)  exl3::dq8_k25_mul1(my_tile, lane, w);
        else                           exl3::dq8_int_mul1<2>(my_tile, lane, w);

        const float w00 = __half2float(__low2half(w[0])), w01 = __half2float(__high2half(w[0]));
        const float w02 = __half2float(__low2half(w[1])), w03 = __half2float(__high2half(w[1]));
        const float w10 = __half2float(__low2half(w[2])), w11 = __half2float(__high2half(w[2]));
        const float w12 = __half2float(__low2half(w[3])), w13 = __half2float(__high2half(w[3]));

        const int kb = kt << 4;
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            if (m < M) {
                const half* xm = xh + static_cast<size_t>(m) * K + kb;
                const half2 x01 = __ldg(reinterpret_cast<const half2*>(xm + r0));
                const half2 x23 = __ldg(reinterpret_cast<const half2*>(xm + r0 + 8));
                const float x0 = __half2float(__low2half(x01));
                const float x1 = __half2float(__high2half(x01));
                const float x2 = __half2float(__low2half(x23));
                const float x3 = __half2float(__high2half(x23));
                acc0[m] = fmaf(x0, w00, fmaf(x1, w01, fmaf(x2, w02, fmaf(x3, w03, acc0[m]))));
                acc1[m] = fmaf(x0, w10, fmaf(x1, w11, fmaf(x2, w12, fmaf(x3, w13, acc1[m]))));
            }
        }
    }

    __shared__ float s_y[M_EXACT][128];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (m < M) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if ((lane & 3) == 0) {
                s_y[m][warp_id * 16 + c0] = s0;
                s_y[m][warp_id * 16 + c0 + 8] = s1;
            }
        }
    }
    __syncthreads();

    // Warps 0..M-1 apply WHT128_post * svh in parallel (1 warp per row m!) and write y_out directly!
    if (warp_id < M) {
        const int col_local = lane << 2;
        float v0 = s_y[warp_id][col_local + 0];
        float v1 = s_y[warp_id][col_local + 1];
        float v2 = s_y[warp_id][col_local + 2];
        float v3 = s_y[warp_id][col_local + 3];
        wht128_warp_f4(v0, v1, v2, v3);
        const int col_global = (blk128 << 7) + col_local;
        const half2* sc = reinterpret_cast<const half2*>(svh + col_global);
        v0 *= __half2float(__low2half(sc[0]));
        v1 *= __half2float(__high2half(sc[0]));
        v2 *= __half2float(__low2half(sc[1]));
        v3 *= __half2float(__high2half(sc[1]));
        half2* dst = reinterpret_cast<half2*>(y_out + static_cast<size_t>(warp_id) * N + col_global);
        dst[0] = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
        dst[1] = __halves2half2(__float2half_rn(v2), __float2half_rn(v3));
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
        const int col0 = nt * 16 + c0;
        const int col1 = col0 + 8;
        if constexpr (ATOMIC_SPLIT_K) {
            atomicAdd(yh_f32 + col0, acc0);
            atomicAdd(yh_f32 + col1, acc1);
        } else {
            yh_f16[col0] = __float2half_rn(acc0);
            yh_f16[col1] = __float2half_rn(acc1);
        }
    }
}

// Wave 4h 4x4 Coalesced 512B/768B Burst EXL3 GEMV (M=2..5):
template <int K_X2, int M_EXACT, bool EXACT_M, bool ATOMIC_SPLIT_K>
__global__ void __launch_bounds__(128, 8) exl3_gemv_4x4_m_kernel(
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
                    atomicAdd(yh_f32 + col0, s0);
                    atomicAdd(yh_f32 + col1, s1);
                } else {
                    yh_f16[col0] = __float2half_rn(s0);
                    yh_f16[col1] = __float2half_rn(s1);
                }
            }
        }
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

bool exl3_force_reference() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("QWEN4_CUDA_REF");
        cached = (v && v[0] == '1') ? 1 : 0;
    }
    return cached != 0;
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
    launch_wht128_pre_f16(x, reinterpret_cast<const half*>(w.suh), scratch_xh, rows, w.in_features, stream);

    const bool use_ref = exl3_force_reference();
    if (!use_ref && rows == 1) {
        exl3_counters().gemv_fast += 1;
        const int n_tiles = w.out_features >> 4;
        // Use split-K=4 for narrow N <= 1024 so all 34 SMs are saturated (128+ blocks)!
        if (w.out_features <= 1024 && w.in_features >= 1024) {
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(w.out_features) * sizeof(float), stream);
            dim3 grid(n_tiles, 4);
            if (w.k_x2 == 12)      exl3_gemv_m1_fast_kernel<12, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m1_fast_kernel<8, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m1_fast_kernel<5, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else                   exl3_gemv_m1_fast_kernel<4, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            const int warps = w.out_features >> 7;
            f32_to_wht128_post_f16_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
                yh_f32, reinterpret_cast<const half*>(w.svh), y, 1, w.out_features
            );
            return;
        }
        // Fused GEMV + WHT128_post * svh for ultra-wide N >= 16384 (lm_head -> 1940 blocks, zero yh round-trip!).
        if (w.out_features >= 16384) {
            const int blocks128 = w.out_features >> 7;
            if (w.k_x2 == 12)      exl3_gemv_m1_fused_post_kernel<12><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m1_fused_post_kernel<8><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m1_fused_post_kernel<5><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, w.in_features, w.out_features);
            else                   exl3_gemv_m1_fused_post_kernel<4><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, w.in_features, w.out_features);
            return;
        }
        // Wave 4h 4x4 Coalesced 512B/768B Burst for N in {2048, 4096, 8192} (gdn_proj + qsa_proj!)
        if ((w.out_features == 8192) && ((w.in_features >> 4) % 4 == 0)) {
            dim3 grid(n_tiles >> 2, 1);
            if (w.k_x2 == 12)      exl3_gemv_4x4_m1_kernel<12, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_4x4_m1_kernel<8, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_4x4_m1_kernel<5, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else                   exl3_gemv_4x4_m1_kernel<4, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
        } else if ((w.out_features == 4096 || w.out_features == 2048) && ((w.in_features >> 4) % 16 == 0)) {
            const int splits = (w.out_features == 4096) ? 2 : 4;  // 128 blocks total across 34 SMs!
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(w.out_features) * sizeof(float), stream);
            dim3 grid(n_tiles >> 2, splits);
            if (w.k_x2 == 12)      exl3_gemv_4x4_m1_kernel<12, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_4x4_m1_kernel<8, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_4x4_m1_kernel<5, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            else                   exl3_gemv_4x4_m1_kernel<4, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, w.in_features, w.out_features);
            const int warps = w.out_features >> 7;
            f32_to_wht128_post_f16_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
                yh_f32, reinterpret_cast<const half*>(w.svh), y, 1, w.out_features
            );
            return;
        } else {
            dim3 grid(n_tiles, 1);
            if (w.k_x2 == 12)      exl3_gemv_m1_fast_kernel<12, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m1_fast_kernel<8, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m1_fast_kernel<5, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
            else                   exl3_gemv_m1_fast_kernel<4, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, w.in_features, w.out_features);
        }
    } else if (!use_ref && rows <= 5) {
        exl3_counters().gemv_fast += 1;
        // Fused GEMV + WHT128_post * svh for wide N >= 8192 (in_proj_qkv, q_proj, lm_head: zero yh round-trip!)
        if (w.out_features >= 8192 && (w.k_x2 == 8 || w.k_x2 == 12)) {
            const int blocks128 = w.out_features >> 7;
            if (rows == 4) {
                if (w.k_x2 == 8) exl3_gemv_m_fused_post_kernel<8, 4><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, 4, w.in_features, w.out_features);
                else             exl3_gemv_m_fused_post_kernel<12, 4><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, 4, w.in_features, w.out_features);
            } else {
                if (w.k_x2 == 8) exl3_gemv_m_fused_post_kernel<8, 5><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, rows, w.in_features, w.out_features);
                else             exl3_gemv_m_fused_post_kernel<12, 5><<<blocks128, 256, 0, stream>>>(scratch_xh, w.trellis, reinterpret_cast<const half*>(w.svh), y, rows, w.in_features, w.out_features);
            }
            return;
        }
        const int n_tiles = w.out_features >> 4;
        // Split-K=4 for narrow N <= 1024 (k_proj, v_proj, index_qk_proj): saturates all 34 SMs & matches M=1 FP32 precision!
        if (w.out_features <= 1024 && w.in_features >= 1024) {
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(rows) * w.out_features * sizeof(float), stream);
            dim3 grid(n_tiles, 4);
            if (rows == 4) {
                if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else                   exl3_gemv_m_fast_kernel<4, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
            } else if (rows == 5) {
                if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else                   exl3_gemv_m_fast_kernel<4, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
            } else {
                if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else                   exl3_gemv_m_fast_kernel<4, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
            }
            const int warps = rows * (w.out_features >> 7);
            f32_to_wht128_post_f16_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
                yh_f32, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features
            );
            return;
        }
        // Wave 4h 4x4 Coalesced 512B/768B Burst with split-K for N in {2048, 4096} (in_proj_z, out_proj, o_proj!)
        if ((w.out_features == 4096 || w.out_features == 2048) && ((w.in_features >> 4) % 16 == 0)) {
            const int splits = (w.out_features == 4096) ? 2 : 4;  // 128 blocks total across 34 SMs!
            float* yh_f32 = reinterpret_cast<float*>(scratch_yh);
            cudaMemsetAsync(yh_f32, 0, static_cast<size_t>(rows) * w.out_features * sizeof(float), stream);
            dim3 grid(n_tiles >> 2, splits);
            if (rows == 4) {
                if (w.k_x2 == 12)      exl3_gemv_4x4_m_kernel<12, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_4x4_m_kernel<8, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_4x4_m_kernel<5, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
                else                   exl3_gemv_4x4_m_kernel<4, 4, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 4, w.in_features, w.out_features);
            } else if (rows == 5) {
                if (w.k_x2 == 12)      exl3_gemv_4x4_m_kernel<12, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_4x4_m_kernel<8, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_4x4_m_kernel<5, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
                else                   exl3_gemv_4x4_m_kernel<4, 5, true, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, 5, w.in_features, w.out_features);
            } else {
                if (w.k_x2 == 12)      exl3_gemv_4x4_m_kernel<12, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 8)  exl3_gemv_4x4_m_kernel<8, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else if (w.k_x2 == 5)  exl3_gemv_4x4_m_kernel<5, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
                else                   exl3_gemv_4x4_m_kernel<4, 5, false, true><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, nullptr, yh_f32, rows, w.in_features, w.out_features);
            }
            const int warps = rows * (w.out_features >> 7);
            f32_to_wht128_post_f16_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
                yh_f32, reinterpret_cast<const half*>(w.svh), y, rows, w.out_features
            );
            return;
        }
        dim3 grid(n_tiles, 1);
        if (rows == 4) {
            if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 4, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 4, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 4, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 4, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 4, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 4, w.in_features, w.out_features);
            else                   exl3_gemv_m_fast_kernel<4, 4, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 4, w.in_features, w.out_features);
        } else if (rows == 5) {
            if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 5, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 5, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 5, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 5, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 5, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 5, w.in_features, w.out_features);
            else                   exl3_gemv_m_fast_kernel<4, 5, true, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, 5, w.in_features, w.out_features);
        } else {
            if (w.k_x2 == 12)      exl3_gemv_m_fast_kernel<12, 5, false, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 8)  exl3_gemv_m_fast_kernel<8, 5, false, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, rows, w.in_features, w.out_features);
            else if (w.k_x2 == 5)  exl3_gemv_m_fast_kernel<5, 5, false, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, rows, w.in_features, w.out_features);
            else                   exl3_gemv_m_fast_kernel<4, 5, false, false><<<grid, 128, 0, stream>>>(scratch_xh, w.trellis, scratch_yh, nullptr, rows, w.in_features, w.out_features);
        }
    } else if (!use_ref && rows <= 8) {
        exl3_counters().gemv_fast += 1;
        const int n_tiles = w.out_features >> 4;
        exl3_gemv_sm89_kernel<8><<<n_tiles, 256, 0, stream>>>(
            scratch_xh, w.trellis, scratch_yh, rows, w.in_features, w.out_features, w.k_x2
        );
    } else {
        if (use_ref) exl3_counters().ref_fallbacks += 1;
        else exl3_counters().gemm_recon_cublas += 1;

        cublasSetStream(cublas, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const int max_slice_n = 1024;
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
