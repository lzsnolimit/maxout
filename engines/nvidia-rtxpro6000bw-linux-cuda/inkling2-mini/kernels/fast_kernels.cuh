// Fast kernels of the product path, stage 1: one tensor-core GEMM kernel template for
//   - dense BF16 weights (attention projections, gates, controllers, router, unembedding), and
//   - the grouped expert GEMMs with NVFP4 or MXFP8 weights, decoded exactly to BF16 inside the kernel.
// Design: docs/PRODUCT_PATH.md, section 5.
//
// Quality rule (CONTRACT.md): each output value has the bits of the reference kernel (k_gemm_mma, k_gemm_group
// in ref_kernels.cuh). The argument:
//   1. The reference order of one output value is: FP32 accumulator = 0; one m16n8k16 instruction per group of
//      16 values of k, groups in ascending k, group g = k in [16 g, 16 g + 15]; then `acc * scale` (when used);
//      then one rounding to BF16 (or the FP32 value).
//   2. This kernel gives each output value the same instruction (mxk::mma_bf16, the one definition of both
//      paths), the same groups in the same order, the same place of each k inside the instruction operands, the
//      same scale multiplication and the same rounding function.
//   3. The operands have the same bits: activations are copied; BF16 weights are copied; NVFP4 and MXFP8 weights
//      are decoded with the functions of the reference dequantisation kernels (mx::nvfp4_inner, mx::mxfp8_value,
//      mx::f32_to_bf16).
//   4. What is different: the place of the output value in the 16 x 8 instruction tile, the other rows and
//      columns in the tile, and the source of the operands (shared memory). Hypothesis H1 of
//      docs/ARCHITECTURE.md says that the result does not depend on these (measured for the reference kernel:
//      0 bit changes with the row or column position). tools/mx_bench_kernels checks it for this kernel.
// The translation unit is compiled with -fmad=false.
//
// CTA: 8 warps = WR x WC warps. A warp owns RT x CT instruction tiles (16 rows x 8 columns each). The CTA tile
// has MR = 16 RT WR rows and NC = 8 CT WC columns. Per K step of KC values, all threads stage the activations
// [MR, KC] and the decoded weights [NC, KC] in shared memory (BF16 pairs in 32-bit words), then each warp runs
// KC / 16 instruction groups on its tiles.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/ref_kernels.cuh"

namespace mxf {

enum : int { kFmtBf16 = 0, kFmtNvfp4 = 1, kFmtMxfp8 = 2 };

struct FastGemmArgs {
    const uint16_t* A;       // BF16 activations; row r starts at A + row(r) * a_stride. 16-byte aligned rows.
    int64_t a_stride;        // BF16 values between rows of A (a multiple of 8)
    const int32_t* rowidx;   // nullptr (row(r) = r) or the row of A for each output row
    const void* W;           // BF16: [N, K] values. NVFP4: [E, N, K / 2] bytes. MXFP8: [E, N, K] bytes.
    const uint8_t* S;        // block scales. NVFP4: [E, N, K / 16]. MXFP8: [E, N, K / 32]. BF16: not used.
    int M;                   // number of rows (used when there is no tile list)
    int N, K;                // K is a multiple of 64
    void* C;                 // BF16 or FP32 output, row r at C + r * c_stride
    int64_t c_stride;
    int out_bf16;
    int use_scale;           // multiply the FP32 sum by the scale of the tile before the rounding
};

// One 16-byte load. The address is 16-byte aligned.
__device__ __forceinline__ uint4 ld16(const void* p) { return *reinterpret_cast<const uint4*>(p); }

// Writes 16 BF16 values of activation row `a` from value index k to 8 words.
__device__ __forceinline__ void stage_bf16(uint32_t* dst, const uint16_t* a) {
    const uint4 v0 = ld16(a), v1 = ld16(a + 8);
    dst[0] = v0.x;
    dst[1] = v0.y;
    dst[2] = v0.z;
    dst[3] = v0.w;
    dst[4] = v1.x;
    dst[5] = v1.y;
    dst[6] = v1.z;
    dst[7] = v1.w;
}
__device__ __forceinline__ void stage_zero(uint32_t* dst) {
    for (int i = 0; i < 8; ++i) dst[i] = 0u;
}

// Decodes 16 NVFP4 values (8 bytes, low nibble first) with one block scale to 8 words of BF16 pairs.
// Same functions as k_dequant_nvfp4.
__device__ __forceinline__ void stage_nvfp4(uint32_t* dst, const uint8_t* bytes, uint8_t scale) {
    const uint64_t q = *reinterpret_cast<const uint64_t*>(bytes);
    for (int i = 0; i < 8; ++i) {
        const uint8_t byte = static_cast<uint8_t>(q >> (8 * i));
        const uint32_t lo = mx::f32_to_bf16(mx::nvfp4_inner(byte, 0, scale));
        const uint32_t hi = mx::f32_to_bf16(mx::nvfp4_inner(byte, 1, scale));
        dst[i] = lo | (hi << 16);
    }
}

// Decodes 16 MXFP8 values (16 bytes) with one block scale to 8 words of BF16 pairs. Same functions as
// k_dequant_mxfp8 (this kernel does not count values that are not exact in BF16; the reference kernel does).
__device__ __forceinline__ void stage_mxfp8(uint32_t* dst, const uint8_t* bytes, uint8_t scale) {
    const uint4 v = ld16(bytes);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    for (int i = 0; i < 8; ++i) {
        const uint32_t pair = w[i >> 1] >> (16 * (i & 1));
        const uint32_t lo = mx::f32_to_bf16(mx::mxfp8_value(static_cast<uint8_t>(pair), scale));
        const uint32_t hi = mx::f32_to_bf16(mx::mxfp8_value(static_cast<uint8_t>(pair >> 8), scale));
        dst[i] = lo | (hi << 16);
    }
}

// Grid: (ceil(N / NC), number of row tiles). Block: 32 * WR * WC threads.
// tiles == nullptr: dense form. Row tile y holds the rows y * MR .. of the M rows; weights p.W; no scale.
// tiles != nullptr: grouped form. Tile y holds tiles[y].rows rows (1..MR) from tiles[y].row0 with the weights
//                   of expert tiles[y].slot and the scale tiles[y].scale.
// ABL: 0 in the product. Other values are ablation variants of the benchmark (the output is then not valid):
//   bit 0 (1): no decode (the stored bytes are staged as they are); bit 1 (2): staging only in the first K step
//   (no loads, no decode after it); bit 2 (4): no tensor-core instruction; bit 3 (8): no output.
template <int FMT, int WR, int WC, int RT, int CT, int KC, int ABL = 0>
__global__ void k_fast_gemm(FastGemmArgs p, const mx::GemmTile* tiles) {
    constexpr int MR = 16 * RT * WR;      // rows of the CTA tile
    constexpr int NC = 8 * CT * WC;       // columns of the CTA tile
    constexpr int KB = KC / 16;           // blocks of 16 values per K step
    // Words per staged row: KC / 2 pairs and 4 more. With the 4 more words, the 32 lanes of a warp read 32
    // different banks (lane (g, tid) reads word g * KSW + tid + const; KSW = 20 or 36).
    constexpr int KSW = KC / 2 + 4;
    __shared__ uint32_t sA[MR * KSW];
    __shared__ uint32_t sW[NC * KSW];

    const int n0 = blockIdx.x * NC;
    int row0, rows, expert = 0;
    float scale = 1.0f;
    if (tiles) {
        const mx::GemmTile t = tiles[blockIdx.y];
        row0 = t.row0;
        rows = t.rows;
        expert = t.slot;
        scale = t.scale;
    } else {
        row0 = blockIdx.y * MR;
        rows = p.M - row0 < MR ? p.M - row0 : MR;
    }
    // First weight row and first scale row of this CTA.
    const int64_t wrow0 = static_cast<int64_t>(expert) * p.N + n0;

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int wr = warp / WC, wc = warp % WC;
    // A warp with no valid row or no valid column does the staging only.
    const bool active = (wr * RT) * 16 < rows && n0 + (wc * CT) * 8 < p.N;

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    for (int k0 = 0; k0 < p.K; k0 += KC) {
        const bool stage = !(ABL & 2) || k0 == 0;
        // Stage the activations: task = (row, block of 16 values).
        for (int t = threadIdx.x; stage && t < MR * KB; t += blockDim.x) {
            const int lr = t / KB, kb = t % KB;
            uint32_t* dst = sA + lr * KSW + kb * 8;
            if (lr < rows) {
                const int r = row0 + lr;
                const int64_t arow = p.rowidx ? p.rowidx[r] : r;
                stage_bf16(dst, p.A + arow * p.a_stride + k0 + kb * 16);
            } else {
                stage_zero(dst);
            }
        }
        // Stage the weights: task = (weight row, block of 16 values).
        for (int t = threadIdx.x; stage && t < NC * KB; t += blockDim.x) {
            const int ln = t / KB, kb = t % KB;
            uint32_t* dst = sW + ln * KSW + kb * 8;
            const int k = k0 + kb * 16;
            if (n0 + ln < p.N) {
                const int64_t wrow = wrow0 + ln;
                if constexpr (FMT == kFmtBf16) {
                    stage_bf16(dst, static_cast<const uint16_t*>(p.W) + wrow * p.K + k);
                } else if constexpr ((ABL & 1) != 0) {
                    // Ablation: the same loads, no decode.
                    if constexpr (FMT == kFmtNvfp4) {
                        const uint64_t q = *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(p.W) + wrow * (p.K / 2) + k / 2);
                        const uint32_t sc = p.S[wrow * (p.K / 16) + k / 16];
                        for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint32_t>(q >> (4 * i)) ^ sc;
                    } else {
                        const uint4 v = ld16(static_cast<const uint8_t*>(p.W) + wrow * p.K + k);
                        const uint32_t sc = p.S[wrow * (p.K / 32) + k / 32];
                        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                        dst[4] = v.x ^ sc; dst[5] = v.y ^ sc; dst[6] = v.z ^ sc; dst[7] = v.w ^ sc;
                    }
                } else if constexpr (FMT == kFmtNvfp4) {
                    stage_nvfp4(dst, static_cast<const uint8_t*>(p.W) + wrow * (p.K / 2) + k / 2, p.S[wrow * (p.K / 16) + k / 16]);
                } else {
                    stage_mxfp8(dst, static_cast<const uint8_t*>(p.W) + wrow * p.K + k, p.S[wrow * (p.K / 32) + k / 32]);
                }
            } else {
                stage_zero(dst);
            }
        }
        __syncthreads();
        if (active) {
            for (int kk = 0; kk < KC; kk += 16) {
                // Word of the pair (k0 + kk + 2 tid, + 1) in a staged row; the pair 8 values later is 4 words later.
                const int kw = kk / 2 + tid;
                uint32_t a[RT][4];
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    const uint32_t* r0 = sA + ((wr * RT + rt) * 16 + g) * KSW + kw;
                    const uint32_t* r1 = r0 + 8 * KSW;
                    a[rt][0] = r0[0];
                    a[rt][1] = r1[0];
                    a[rt][2] = r0[4];
                    a[rt][3] = r1[4];
                }
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    const uint32_t* wp = sW + ((wc * CT + ct) * 8 + g) * KSW + kw;
                    const uint32_t b0 = wp[0], b1 = wp[4];
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        if constexpr ((ABL & 4) == 0) {
                            mxk::mma_bf16(acc[rt][ct], a[rt][0], a[rt][1], a[rt][2], a[rt][3], b0, b1);
                        } else {
                            acc[rt][ct][0] += static_cast<float>((a[rt][0] ^ a[rt][1] ^ a[rt][2] ^ a[rt][3] ^ b0 ^ b1) & 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    if constexpr ((ABL & 8) != 0) {
        // Ablation: one value per thread, so that the sums stay live.
        float sum = 0.0f;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) sum += acc[rt][ct][0] + acc[rt][ct][1] + acc[rt][ct][2] + acc[rt][ct][3];
        if (sum == 12345.678f) static_cast<uint16_t*>(p.C)[0] = 0;
        return;
    }
    // Output: the same statements as the reference tile (gemm_tile).
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            for (int i = 0; i < 4; ++i) {
                const int lr = (wr * RT + rt) * 16 + g + ((i < 2) ? 0 : 8);
                const int n = n0 + (wc * CT + ct) * 8 + tid * 2 + (i & 1);
                if (lr >= rows || n >= p.N) continue;
                float v = acc[rt][ct][i];
                if (p.use_scale) v = v * scale;
                const int64_t o = static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                if (p.out_bf16) static_cast<uint16_t*>(p.C)[o] = mx::f32_to_bf16(v);
                else static_cast<float*>(p.C)[o] = v;
            }
        }
    }
}

// The two CTA shapes that the engine uses (src/engine/fast_plan.hpp: kFastWide, kFastSquare), 8 warps each:
//   wide:   k_fast_gemm<FMT, 1, 8, 1, 4, 32>: 1 x 8 warps, 1 x 4 tiles per warp: 16 rows x 256 columns, K step 32.
//   square: k_fast_gemm<FMT, 2, 4, 2, 2, 64>: 2 x 4 warps, 2 x 2 tiles per warp: 64 rows x 64 columns, K step 64.
// The launch code is in src/engine/fast_path.cuh.

}  // namespace mxf
