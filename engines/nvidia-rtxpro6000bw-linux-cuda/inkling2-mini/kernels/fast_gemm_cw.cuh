// Dense BF16 GEMM with copy warps apart from the tensor-core warps (node N5, idea B of docs/idea-log-P1.md).
// The data path is that of k_gemm2 with the cp.async ring (kernels/fast_gemm_v2.cuh, variant big2h): a ring of ST
// shared-memory stages for the activations and the weights, ldmatrix operand loads, output in pairs. What is
// different: the WR x WC tensor-core warps issue no copy. CW more warps of the same CTA issue all cp.async copies
// of the CTA and wait for them. Measured cause (idea log, part 2, section 10): in big2h the cost of the copies is
// the copy instructions and their waits in the warps that also run the tensor-core instructions, not the
// transport of the bytes.
//
// Exactness: the operands of each tensor-core instruction, the instruction (mxk::mma_bf16), the order of the
// groups of each output value (ascending k) and the output statements are those of k_gemm2 (mma_group2h and the
// pair output). Only the thread that issues a copy is different. A stage is read after the barrier that follows
// the wait of all copy threads for its copy group, and it is written again only after the barrier that all
// tensor-core warps pass after their last read of it: the rule of k_gemm2.
// The translation unit is compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxf {

template <int WR, int WC, int RT, int CT, int KC, int ST, int CW>
struct GemmCwLayout {
    static constexpr int MR = 16 * RT * WR;          // rows of the CTA tile
    static constexpr int NC = 8 * CT * WC;           // columns of the CTA tile
    static constexpr int TCT = 32 * WR * WC;         // threads of the tensor-core warps (the first threads)
    static constexpr int CPT = 32 * CW;              // threads of the copy warps
    static constexpr int NT = TCT + CPT;             // threads of the CTA
    static constexpr int RW = KC / 2 + 4;            // words between staged BF16 rows (as Gemm2Layout)
    static constexpr int oA = 0;
    static constexpr int oW = oA + ST * MR * RW;
    static constexpr int oRow = (oW + ST * NC * RW + 3) & ~3;
    static constexpr int words = oRow + MR * 2;      // one 8-byte pointer per activation row
    static constexpr int bytes = words * 4;
};

// Grid: (ceil(N / NC), ceil(M / MR)). Block: 32 * (WR * WC + CW) threads. Dense form only (no tile list):
// row tile y holds the rows y * MR .. of the M rows. CT is even. KC is 32 or 64, K is a multiple of KC, ST >= 2.
// The launch gives GemmCwLayout<...>::bytes of dynamic shared memory.
// K step s: the copy threads wait for their copies; barrier; the copy threads issue the copies of K step
// s + ST - 1 into the stage that step s - 1 used, while the tensor-core warps run the KC / 16 instruction groups
// of step s.
// ABL (benchmark only, the output is then not valid): bit 1 (2): no copy after the first ST - 1 stages.
template <int WR, int WC, int RT, int CT, int KC, int ST, int CW, int ABL = 0>
__global__ void k_gemm2cw(Gemm2Args q) {
    using L = GemmCwLayout<WR, WC, RT, CT, KC, ST, CW>;
    constexpr int MR = L::MR, NC = L::NC, TCT = L::TCT, CPT = L::CPT, RW = L::RW;
    constexpr int CH = KC / 8;   // 16-byte pieces of one staged BF16 row per K step
    static_assert(CT % 2 == 0 && (KC == 32 || KC == 64) && ST >= 2 && CW >= 1, "k_gemm2cw: template arguments");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    extern __shared__ __align__(16) uint32_t smem[];
#endif
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);

    const FastGemmArgs& p = q.g;
    const int n0 = blockIdx.x * NC;
    const int row0 = blockIdx.y * MR;
    const int rows = p.M - row0 < MR ? p.M - row0 : MR;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int rows16 = (rows + 15) & ~15, ncols8 = (ncols + 7) & ~7;   // rows and columns of the tiles in use
    const bool copier = static_cast<int>(threadIdx.x) >= TCT;

    // Start of each activation row of the tile. A row after the last row is the last row (its results are not
    // written).
    for (int r = threadIdx.x; r < MR; r += L::NT) {
        const int lr = r < rows ? r : rows - 1;
        const int64_t arow = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
        sRow[r] = p.A + arow * p.a_stride;
    }
    __syncthreads();

    const int steps = p.K / KC;
    const unsigned sb = smem_base(smem);
    if (copier) {
        // The copies of this thread (the same for each K step): pieces t = c + i * CPT of the MR * CH activation
        // pieces and of the NC * CH weight pieces.
        constexpr int NA = (MR * CH + CPT - 1) / CPT, NW = (NC * CH + CPT - 1) / CPT;
        const int c0 = static_cast<int>(threadIdx.x) - TCT;
        const uint16_t* srcA[NA];
        const uint16_t* srcW[NW];
        unsigned offA[NA], offW[NW];
        bool okA[NA], okW[NW];
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int t = c0 + i * CPT, lr = t / CH, c = t % CH;
            okA[i] = t < MR * CH && lr < rows16;
            srcA[i] = okA[i] ? sRow[lr] + c * 8 : p.A;
            offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
        }
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int t = c0 + i * CPT, ln = t / CH, c = t % CH;
            okW[i] = t < NC * CH && ln < ncols8;
            const int64_t wrow = n0 + (ln < ncols ? ln : ncols - 1);
            srcW[i] = static_cast<const uint16_t*>(p.W) + wrow * p.K + c * 8;
            offW[i] = static_cast<unsigned>((ln * RW + c * 4) * 4);
        }
        // Issues the copies of K step v + ST - 1 into stage (v + ST - 1) % ST and closes the copy group.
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
                for (int i = 0; i < NW; ++i)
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
        }
        return;
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int wr = warp / WC, wc = warp % WC;
    int nrt = (rows16 - wr * RT * 16) / 16, nct = (ncols8 - wc * CT * 8) / 8;
    nrt = nrt < 0 ? 0 : (nrt > RT ? RT : nrt);
    nct = nct < 0 ? 0 : (nct > CT ? CT : nct);
    const bool active = nrt > 0 && nct > 0, full = nrt == RT && nct == CT;
    const unsigned la = lane_off_a(lane, RW), lw = lane_off_w(lane, RW);

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    for (int s = 0; s < steps; ++s) {
        __syncthreads();   // the copy threads waited for the copies of K step s before this barrier
        if (active) {
            const int slot = s % ST;
            const unsigned a_off = static_cast<unsigned>((L::oA + (slot * MR + wr * RT * 16) * RW) * 4);
            const unsigned w_off = static_cast<unsigned>((L::oW + (slot * NC + wc * CT * 8) * RW) * 4);
            if (full) {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16)
                    mma_group2h<RT, CT, true, 0>(acc, smem, sb, a_off + 2u * kk, w_off + 2u * kk, la, lw, RW, lane, nrt, nct);
            } else {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16)
                    mma_group2h<RT, CT, false, 0>(acc, smem, sb, a_off + 2u * kk, w_off + 2u * kk, la, lw, RW, lane, nrt, nct);
            }
        }
    }
    if (!active) return;
    // Output in pairs: the statements of k_gemm2 (OPT bit 0) with no scale (the dense calls have none).
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (rt >= nrt || ct >= nct) continue;
            const int n = n0 + (wc * CT + ct) * 8 + tid * 2;
            if (n >= p.N) continue;
            const bool two = n + 1 < p.N;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = (wr * RT + rt) * 16 + g + 8 * h;
                if (lr >= rows) continue;
                const float v0 = acc[rt][ct][2 * h], v1 = acc[rt][ct][2 * h + 1];
                const int64_t o = static_cast<int64_t>(row0 + lr) * p.c_stride + n;
                if (p.out_bf16) {
                    uint16_t* c = static_cast<uint16_t*>(p.C) + o;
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
                } else {
                    float* c = static_cast<float*>(p.C) + o;
                    c[0] = v0;
                    if (two) c[1] = v1;
                }
            }
        }
    }
}

}  // namespace mxf
