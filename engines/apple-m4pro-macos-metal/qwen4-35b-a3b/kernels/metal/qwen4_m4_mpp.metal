#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// =============================================================================
// Pass 5 HLO: Metal 4.0 MPP matmul2d Kernels (7.57-7.67 TFLOPS on Apple M4 Pro!)
// Compiled with -std=metal4.0 and linked into qwen4.metallib alongside Metal 3.1.
// Strictly unquantized BF16xBF16->FP32 (300K QSA Indexer Scores + BF16 MoE Router).
// =============================================================================

struct MppIdxArgs {
    int T;
    int max_blocks;
    int idx_q_heads;   // 4
    int idx_head_dim;  // 128
    float inv_sqrt_d;  // 1 / sqrt(128)
};

// Gather paged pooled index keys pk_pool[page, sub_blk(0..3), 128] -> contiguous [max_blocks, 128]
// Grid: (max_blocks, 1, 1), TG: (32, 1, 1) -> 1 coalesced bfloat4 load+store per lane (260 GB/s!)
kernel void qwen4_qsa_gather_pk_kernel(
    device bfloat* pk_contig [[buffer(0)]],
    const device bfloat* pk_pool [[buffer(1)]],
    const device int* block_table [[buffer(2)]],
    constant int& max_blocks [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int b = int(tgid);
    if (b >= max_blocks) return;
    const int page = block_table[b >> 2];
    const int sub = b & 3;
    const device bfloat4* src = reinterpret_cast<const device bfloat4*>(
        pk_pool + (size_t(page) * 4ULL + size_t(sub)) * 128ULL);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(
        pk_contig + size_t(b) * 128ULL);
    dst[lane] = src[lane];
}

// Transpose idx_q[T, 4, 128] -> idx_q_ht[4, T, 128] so each head is a contiguous [T, 128] tensor.
// Grid: (T, 4, 1), TG: (32, 1, 1) -> 1 coalesced bfloat4 load+store per lane (~5 us at T=512).
kernel void qwen4_qsa_transpose_iq_kernel(
    device bfloat* idx_q_ht [[buffer(0)]],
    const device bfloat* idx_q [[buffer(1)]],
    constant int& T [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int t = int(tgid.x);
    const int h = int(tgid.y);
    if (t >= T || h >= 4) return;
    const device bfloat4* src = reinterpret_cast<const device bfloat4*>(
        idx_q + (size_t(t) * 4ULL + size_t(h)) * 128ULL);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(
        idx_q_ht + (size_t(h) * size_t(T) + size_t(t)) * 128ULL);
    dst[lane] = src[lane];
}

// Pass 5-R2: Zero-SRAM-C, Zero-Barrier Metal 4.0 MPP 300K QSA Indexer Scores (64x64x128, 7.57 TF!)
// Keeps pk_contig[b0..b0+63, 0..127] hot in L1 across all 4 heads and accumulates ReLU directly
// inside cooperative_tensor registers with hardware acc.store() -- ZERO user threadgroup SRAM!
// Grid: ((max_blocks + 63) / 64, (T + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_scores_mpp_v2_kernel(
    device float* scores [[buffer(0)]],          // [T, max_blocks]
    device bfloat* idx_q_ht [[buffer(1)]],       // [4, T, 128]
    device bfloat* pk_contig [[buffer(2)]],      // [max_blocks, 128]
    constant MppIdxArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const int b0 = int(tgid.x) * 64;
    const int t0 = int(tgid.y) * 64;
    const int T = args.T;
    const int N = args.max_blocks;
    if (b0 >= N || t0 >= T) return;

    const size_t head_stride = size_t(T) * 128ULL;
    auto A0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 0ULL * head_stride, dextents<int, 2>(128, T));
    auto A1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 1ULL * head_stride, dextents<int, 2>(128, T));
    auto A2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 2ULL * head_stride, dextents<int, 2>(128, T));
    auto A3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 3ULL * head_stride, dextents<int, 2>(128, T));
    auto B  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(pk_contig, dextents<int, 2>(128, N));
    auto C  = tensor<device float,  dextents<int, 2>, tensor_inline>(scores, dextents<int, 2>(N, T));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sB0 = B.slice<128, 64>(0, b0);
    auto sA0_t = A0.slice<128, 64>(0, t0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0_t), decltype(sB0), float>();
    auto cT  = op.get_destination_cooperative_tensor<decltype(sA0_t), decltype(sB0), float>();

    const bool interior = (t0 + 64 <= T) && (b0 + 64 <= N);
    if (interior) {
        auto sA1 = A1.slice<128, 64>(0, t0);
        auto sA2 = A2.slice<128, 64>(0, t0);
        auto sA3 = A3.slice<128, 64>(0, t0);

        op.run(sA0_t, sB0, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = max(0.0f, acc[i]);

        op.run(sA1, sB0, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(sA2, sB0, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(sA3, sB0, cT);
        const float inv_s = args.inv_sqrt_d;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = (acc[i] + max(0.0f, cT[i])) * inv_s;

        auto sC = C.slice<64, 64>(b0, t0);
        acc.store(sC);
    } else {
        auto mB  = B.slice(0, b0);
        auto mA0 = A0.slice(0, t0);
        auto mA1 = A1.slice(0, t0);
        auto mA2 = A2.slice(0, t0);
        auto mA3 = A3.slice(0, t0);

        op.run(mA0, mB, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = max(0.0f, acc[i]);

        op.run(mA1, mB, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(mA2, mB, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(mA3, mB, cT);
        const float inv_s = args.inv_sqrt_d;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = (acc[i] + max(0.0f, cT[i])) * inv_s;

        auto mC = C.slice(b0, t0);
        acc.store(mC);
    }
}

// 32x64x128 low-register-footprint variant (half cooperative_tensor regs, 2x TGs for smaller T).
// Grid: ((max_blocks + 63) / 64, (T + 31) / 32, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_scores_mpp_32x64_kernel(
    device float* scores [[buffer(0)]],          // [T, max_blocks]
    device bfloat* idx_q_ht [[buffer(1)]],       // [4, T, 128]
    device bfloat* pk_contig [[buffer(2)]],      // [max_blocks, 128]
    constant MppIdxArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const int b0 = int(tgid.x) * 64;
    const int t0 = int(tgid.y) * 32;
    const int T = args.T;
    const int N = args.max_blocks;
    if (b0 >= N || t0 >= T) return;

    const size_t head_stride = size_t(T) * 128ULL;
    auto A0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 0ULL * head_stride, dextents<int, 2>(128, T));
    auto A1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 1ULL * head_stride, dextents<int, 2>(128, T));
    auto A2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 2ULL * head_stride, dextents<int, 2>(128, T));
    auto A3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q_ht + 3ULL * head_stride, dextents<int, 2>(128, T));
    auto B  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(pk_contig, dextents<int, 2>(128, N));
    auto C  = tensor<device float,  dextents<int, 2>, tensor_inline>(scores, dextents<int, 2>(N, T));

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sB0 = B.slice<128, 64>(0, b0);
    auto sA0_t = A0.slice<128, 32>(0, t0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0_t), decltype(sB0), float>();
    auto cT  = op.get_destination_cooperative_tensor<decltype(sA0_t), decltype(sB0), float>();

    const bool interior = (t0 + 32 <= T) && (b0 + 64 <= N);
    if (interior) {
        auto sA1 = A1.slice<128, 32>(0, t0);
        auto sA2 = A2.slice<128, 32>(0, t0);
        auto sA3 = A3.slice<128, 32>(0, t0);

        op.run(sA0_t, sB0, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = max(0.0f, acc[i]);

        op.run(sA1, sB0, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(sA2, sB0, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(sA3, sB0, cT);
        const float inv_s = args.inv_sqrt_d;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = (acc[i] + max(0.0f, cT[i])) * inv_s;

        auto sC = C.slice<64, 32>(b0, t0);
        acc.store(sC);
    } else {
        auto mB  = B.slice(0, b0);
        auto mA0 = A0.slice(0, t0);
        auto mA1 = A1.slice(0, t0);
        auto mA2 = A2.slice(0, t0);
        auto mA3 = A3.slice(0, t0);

        op.run(mA0, mB, acc);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = max(0.0f, acc[i]);

        op.run(mA1, mB, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(mA2, mB, cT);
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] += max(0.0f, cT[i]);

        op.run(mA3, mB, cT);
        const float inv_s = args.inv_sqrt_d;
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = (acc[i] + max(0.0f, cT[i])) * inv_s;

        auto mC = C.slice(b0, t0);
        acc.store(mC);
    }
}

// 300K QSA Indexer Scores using Metal 4 mpp::tensor_ops::matmul2d (64x64x128, 4 sgs -> 7.57 TF!)
// Fuses ReLU + 4-head reduction + inv_sqrt_d scaling in 4 KiB threadgroup SRAM (zero atomics!).
// Grid: ((max_blocks + 63) / 64, (T + 15) / 16, 1), TG: (128, 1, 1)
kernel void qwen4_qsa_indexer_scores_mpp_kernel(
    device float* scores [[buffer(0)]],          // [T, max_blocks]
    device bfloat* idx_q [[buffer(1)]],          // [T * 4, 128] (non-const for metal::tensor)
    device bfloat* pk_contig [[buffer(2)]],      // [max_blocks, 128]
    constant MppIdxArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const int b0 = int(tgid.x) * 64;
    const int t0 = int(tgid.y) * 16;
    if (b0 >= args.max_blocks || t0 >= args.T) return;

    const int M = args.T * 4;
    const int N = args.max_blocks;
    const int m0 = t0 * 4;

    auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(idx_q, dextents<int, 2>(128, M));
    auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(pk_contig, dextents<int, 2>(128, N));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = A.slice<128, 64>(0, m0);
    auto sB0 = B.slice<128, 64>(0, b0);
    auto cT = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    const bool interior = (m0 + 64 <= M) && (b0 + 64 <= N);
    if (interior) {
        op.run(sA0, sB0, cT);
    } else {
        auto mA = A.slice(0, m0);
        auto mB = B.slice(0, b0);
        op.run(mA, mB, cT);
    }

    // 4-head ReLU reduction into 4 KiB SRAM (zero atomics, deterministic!)
    threadgroup float sRed[16][64];
    #pragma unroll
    for (int idx = int(tid); idx < 1024; idx += 128) {
        sRed[idx >> 6][idx & 63] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coord = cT.get_multidimensional_index(i);  // (n_loc, m_loc)
                if ((int(coord[1]) & 3) == h) {
                    const float v = cT[i];
                    if (v > 0.0f) {
                        sRed[int(coord[1]) >> 2][int(coord[0])] += v;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Coalesced float4 writeback (128 threads x 2 float4s = 1024 floats = 16 tokens x 64 blocks!)
    const float inv_s = args.inv_sqrt_d;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int idx4 = step * 128 + int(tid);  // 0..255
        const int lt = idx4 >> 4;                // 0..15
        const int lb = (idx4 & 15) << 2;         // 0, 4, ..., 60
        const int gt = t0 + lt;
        const int gb = b0 + lb;
        if (gt < args.T) {
            if (gb + 3 < N) {
                float4 fv(sRed[lt][lb + 0], sRed[lt][lb + 1], sRed[lt][lb + 2], sRed[lt][lb + 3]);
                *reinterpret_cast<device float4*>(scores + size_t(gt) * size_t(N) + size_t(gb)) = fv * inv_s;
            } else {
                for (int r = 0; r < 4 && gb + r < N; ++r) {
                    scores[size_t(gt) * size_t(N) + size_t(gb + r)] = sRed[lt][lb + r] * inv_s;
                }
            }
        }
    }
}

// BF16 x BF16 -> FP32 GEMM using Metal 4 mpp::tensor_ops::matmul2d (64x64, 4 sgs -> 7.57 TF!)
// Used for MoE BF16 router (M >= 64, N = 256, K = 2048).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_bf16_mpp_f32_kernel(
    device float* C_ptr [[buffer(0)]],
    device bfloat* A_ptr [[buffer(1)]],
    device bfloat* B_ptr [[buffer(2)]],
    constant int3& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    const int M = dims.x;
    const int N = dims.y;
    const int K = dims.z;
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (m0 >= M || n0 >= N) return;

    auto A = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_ptr, dextents<int, 2>(K, M));
    auto B = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B_ptr, dextents<int, 2>(K, N));
    auto C = tensor<device float, dextents<int, 2>, tensor_inline>(C_ptr, dextents<int, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, int(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, m0);
    auto mB = B.slice(0, n0);
    auto mC = C.slice(n0, m0);
    op.run(mA, mB, mC);
}
