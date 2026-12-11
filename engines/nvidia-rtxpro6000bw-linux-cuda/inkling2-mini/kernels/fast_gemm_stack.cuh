// Stacked dense GEMM (node Q1): several dense BF16 GEMMs with the same row count M and the same K in ONE launch.
// Use: the attention projections of one layer application of a prefill chunk (q, gate, r, k, v, sink and, in a
// global layer, the two tap projections). Notes and numbers: docs/idea-log-Q1.md.
//
// A "part" is one GEMM of the stack: C_p[r, n] = sum_k A_p[r, k] * W_p[n, k] for r < M, n < N_p. The grid is
// (column tiles of all parts, row tiles): the column tiles of part p are the grid columns tile0_p .. The parts
// keep their own weight matrices, inputs and outputs: no weight is copied ("stacked" is the launch, not the
// storage), so the launch costs no device memory.
//
// One CTA is one tile of MR rows x NC columns of ONE part. Its code is the dense path of mxf::k_gemm2 with the
// addresses computed before the K loop and the output in pairs (kernels/fast_gemm_v2.cuh, OPT = 5): the same
// cp.async ring, the same ldmatrix operand loads, the same tensor-core instruction mxk::mma_bf16, the same output
// statements. Only the source of the pointers is different (the part table in place of one argument set).
//
// Quality rule (CONTRACT.md): each output value has the bits of the reference kernel mxk::k_gemm_mma. Argument:
//   1. For the template arguments of mx::kDense2 "big2h" (2, 4, 4, 4, 32, 2) a CTA of part p gives each warp
//      instruction the operand registers that the same CTA of mxf::k_gemm2<kFmtBf16, 2, 4, 4, 4, 32, 2, 5> gives it
//      in a launch for part p alone (same tile cut from column 0 of the part and row 0 of the chunk, same copies
//      of the last row and the last column into the unused places of a partial tile). So the results are those
//      of that kernel, value for value. The host emulation test compares the two kernels on this point.
//   2. That kernel is bit-equal to mxk::k_gemm_mma (node P1: points a, b and d of kernels/fast_gemm_v2.cuh; card
//      checks of all dense variants).
//   3. The other dense variants that the present path uses for the small parts (tile 64 x 64, tile 32 x 64) cut
//      other tiles. They are bit-equal to the reference kernel too, so they are bit-equal to this kernel. This
//      uses hypothesis H1 of the engine (the result of one output value of the instruction does not depend on
//      the other values of its tile), which the card checks of node P1 and the GEMM self test of the engine hold.
// The translation unit is compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "core/numeric.hpp"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxf {

inline constexpr int kStackMaxParts = 8;

struct StackPart {
    const uint16_t* A;    // BF16 input [M, a_stride]; each row starts at a 16-byte address
    const uint16_t* W;    // BF16 weights [N, K]; 16-byte aligned rows
    uint16_t* C;          // BF16 output [M, c_stride]
    int32_t a_stride;     // BF16 values between rows of A (a multiple of 8)
    int32_t c_stride;     // BF16 values between rows of C
    int32_t N;            // outputs per row
    int32_t tile0;        // first grid column of the part (ascending over the parts; part 0 has 0)
};
struct StackArgs {
    StackPart part[kStackMaxParts];
    int32_t parts;        // 1 .. kStackMaxParts
    int32_t M;            // rows
    int32_t K;            // a multiple of the K step of the kernel
};

// Grid: (sum over the parts of ceil(N_p / NC), ceil(M / MR)). Block: 32 * WR * WC threads. Dynamic shared memory:
// Gemm2Layout<kFmtBf16, WR, WC, RT, CT, KC, ST, ST>::bytes. Template arguments as mxf::k_gemm2 (CT even; KC 32,
// 64 or 128; ST >= 2 stages of the copy ring).
// ABL: 0 in the product. Ablation variants (the output is then not valid): bit 2 (4): no tensor-core instruction
// (the card test can time it). Bit 1 (2): no copy from device memory after the first ST - 1 stages; the launch
// code does not start this one: with the arguments of big2h it needs 130 registers for each thread, so only one
// CTA runs on each SM and its time says nothing about the product kernel (128 registers, 2 CTAs).
template <int WR, int WC, int RT, int CT, int KC, int ST, int ABL = 0>
__global__ void k_gemm_stack(StackArgs q) {
    using L = Gemm2Layout<kFmtBf16, WR, WC, RT, CT, KC, ST, ST>;
    constexpr int MR = L::MR, NC = L::NC, NT = L::NT, RW = L::RW;
    constexpr int CH = KC / 8;   // 16-byte pieces of one staged BF16 row per K step
    static_assert(CT % 2 == 0 && (KC == 32 || KC == 64 || KC == 128) && ST >= 2, "k_gemm_stack: template arguments");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    extern __shared__ __align__(16) uint32_t smem[];
#endif
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);

    // The part of this CTA: the last part whose first grid column is not after the column of the CTA.
    const int bx = static_cast<int>(blockIdx.x);
    StackPart sp = q.part[0];
#pragma unroll
    for (int i = 1; i < kStackMaxParts; ++i)
        if (i < q.parts && bx >= q.part[i].tile0) sp = q.part[i];

    const int n0 = (bx - sp.tile0) * NC;
    const int row0 = static_cast<int>(blockIdx.y) * MR;
    const int rows = q.M - row0 < MR ? q.M - row0 : MR;
    const int ncols = sp.N - n0 < NC ? sp.N - n0 : NC;
    if (rows < 1 || ncols < 1) return;   // not in a grid of the launch code (all threads of the CTA leave)
    const int rows16 = (rows + 15) & ~15, ncols8 = (ncols + 7) & ~7;   // rows and columns of the tiles in use

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int wr = warp / WC, wc = warp % WC;
    int nrt = (rows16 - wr * RT * 16) / 16, nct = (ncols8 - wc * CT * 8) / 8;
    nrt = nrt < 0 ? 0 : (nrt > RT ? RT : nrt);
    nct = nct < 0 ? 0 : (nct > CT ? CT : nct);
    const bool active = nrt > 0 && nct > 0, full = nrt == RT && nct == CT;

    // Start of each activation row of the tile. A row after the last row is the last row (its results are not
    // written).
    for (int r = threadIdx.x; r < MR; r += NT) {
        const int lr = r < rows ? r : rows - 1;
        sRow[r] = sp.A + static_cast<int64_t>(row0 + lr) * sp.a_stride;
    }
    __syncthreads();

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    const int steps = q.K / KC;
    // The copies of this thread (the same for each K step): activation pieces and weight pieces of 16 bytes.
    constexpr int NA = (MR * CH + NT - 1) / NT;
    constexpr int NWP = (NC * CH + NT - 1) / NT;
    const unsigned sb = smem_base(smem);
    const unsigned la = lane_off_a(lane, RW), lw = lane_off_w(lane, RW);
    const uint16_t* srcA[NA];
    const uint16_t* srcW[NWP];
    unsigned offA[NA], offW[NWP];
    bool okA[NA], okW[NWP];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int t = static_cast<int>(threadIdx.x) + i * NT, lr = t / CH, c = t % CH;
        okA[i] = t < MR * CH && lr < rows16;
        srcA[i] = okA[i] ? sRow[lr] + c * 8 : sp.A;
        offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
    }
#pragma unroll
    for (int i = 0; i < NWP; ++i) {
        const int t = static_cast<int>(threadIdx.x) + i * NT, ln = t / CH, c = t % CH;
        okW[i] = t < NC * CH && ln < ncols8;
        // A column after the last column is the last column (its results are not written).
        const int64_t wrow = n0 + (ln < ncols ? ln : ncols - 1);
        srcW[i] = sp.W + wrow * q.K + c * 8;
        offW[i] = static_cast<unsigned>((ln * RW + c * 4) * 4);
    }
    // Issues the copies of K step v + ST - 1 into stage (v + ST - 1) % ST, then closes the copy group of the
    // step (also when there was no copy).
    auto issue = [&](int v) {
        const int sa = v + ST - 1;
        if (sa >= 0 && sa < steps && (!(ABL & 2) || sa < ST - 1)) {
            const int k0 = sa * KC, slot = sa % ST;
            const unsigned baseA = static_cast<unsigned>((L::oA + slot * MR * RW) * 4);
            const unsigned baseW = static_cast<unsigned>((L::oW + slot * NC * RW) * 4);
#pragma unroll
            for (int i = 0; i < NA; ++i)
                if (okA[i]) cp_async16_at(smem, sb, baseA + offA[i], srcA[i] + k0);
#pragma unroll
            for (int i = 0; i < NWP; ++i)
                if (okW[i]) cp_async16_at(smem, sb, baseW + offW[i], srcW[i] + k0);
        }
        cp_async_commit();
    };

#pragma unroll
    for (int v = -(ST - 1); v < 0; ++v) issue(v);
    for (int s = 0; s < steps; ++s) {
        cp_async_wait<ST - 2>();
        __syncthreads();   // the copies of K step s are complete; all warps are after the instructions of step s - 1
        issue(s);
        const int slot = s % ST;
        if (active) {
            const unsigned a_off = static_cast<unsigned>((L::oA + (slot * MR + wr * RT * 16) * RW) * 4);
            const unsigned w_off = static_cast<unsigned>((L::oW + (slot * NC + wc * CT * 8) * RW) * 4);
            if (full) {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16)
                    mma_group2h<RT, CT, true, ABL>(acc, smem, sb, a_off + 2u * kk, w_off + 2u * kk, la, lw, RW, lane, nrt, nct);
            } else {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16)
                    mma_group2h<RT, CT, false, ABL>(acc, smem, sb, a_off + 2u * kk, w_off + 2u * kk, la, lw, RW, lane, nrt, nct);
            }
        }
    }
    if (!active) return;
    // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8. The value statements
    // are those of the reference tile (mxk::gemm_tile, BF16 output, no scale); two BF16 values go out in one
    // 4-byte store when the address permits it (the same bytes as two stores).
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (rt >= nrt || ct >= nct) continue;
            const int n = n0 + (wc * CT + ct) * 8 + tid * 2;
            if (n >= sp.N) continue;
            const bool two = n + 1 < sp.N;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = (wr * RT + rt) * 16 + g + 8 * h;
                if (lr >= rows) continue;
                const float v0 = acc[rt][ct][2 * h], v1 = acc[rt][ct][2 * h + 1];
                uint16_t* c = sp.C + static_cast<int64_t>(row0 + lr) * sp.c_stride + n;
                const uint32_t h0 = mx::f32_to_bf16(v0), h1 = mx::f32_to_bf16(v1);
                if (two && (reinterpret_cast<uintptr_t>(c) & 3u) == 0) {
                    const uint32_t pair = h0 | (h1 << 16);
#ifdef MX_EMU
                    std::memcpy(c, &pair, 4);
#else
                    *reinterpret_cast<uint32_t*>(c) = pair;
#endif
                } else {
                    c[0] = static_cast<uint16_t>(h0);
                    if (two) c[1] = static_cast<uint16_t>(h1);
                }
            }
        }
    }
}

// Compare mode of node Q1 (MX_Q1_CHECK=1): adds to *diffs the number of the n BF16 values of `a` that do not have
// the bits of `b`. Grid: ceil(n / (256 * 64)) CTAs of 256 threads; a thread compares up to 64 values.
__global__ void k_stack_diff(const uint16_t* a, const uint16_t* b, int64_t n, unsigned* diffs) {
    const int64_t i0 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 64;
    unsigned d = 0;
    for (int64_t i = i0; i < i0 + 64 && i < n; ++i) d += a[i] != b[i] ? 1u : 0u;
    if (d) atomicAdd(diffs, d);
}

}  // namespace mxf
