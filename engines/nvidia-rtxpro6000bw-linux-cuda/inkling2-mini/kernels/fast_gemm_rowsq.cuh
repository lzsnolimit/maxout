// Grouped NVFP4 expert GEMM of a prefill chunk with row tiles of 128 rows and the byte-permute decode (node H1b).
// Which call gets which form: e2_q_form in src/engine/e2_plan.hpp. Notes and numbers: docs/idea-log-H1b.md.
// This is the kernel form of kernels/fast_gemm_rowsp.cuh (k_nvp, node E2) with fewer live registers, so that a
// CTA of 8 warps with 8 instruction tiles of 16 rows for each warp (128 rows x 128 columns) can stay at 128
// registers for each thread (2 CTAs for each SM). One read and one decode of the stored weights of a column block
// then serve 128 rows of an expert in place of 64.
//
// Why: after node E2 the decode of the operand registers costs about as many instructions as the tensor-core
// instructions of a warp, and an expert with 65 to 128 rows reads and decodes its weights two times (two row tiles
// of 64 rows). The forms of k_nvr with 128 rows had 164 to 255 registers (one CTA for each SM) and were slower
// (docs/idea-log-P1.md, ideas 29 and 43). The rival's GEMM library uses 128 rows for one decode when an expert has
// 96 rows or more.
//
// What is different from k_nvp (which values reach the instructions is NOT different):
//   1. A lane keeps only its 2 stored bytes of each block for each K step (one register for each 16-byte piece),
//      for each K step size (k_nvp does this for the K step of 128 only).
//   2. The operand registers of a block are made directly before the instructions of its group of 16 K (2 CT
//      registers are live in place of 2 CT K-step-groups). The stored bytes and scale codes of K step s + 1 are
//      loaded before the instructions of step s, into a second set of registers.
//   3. The addresses of the activation rows are read from shared memory in each K step, and the weight rows are
//      kept as row numbers (no 64-bit pointer is live over the instructions).
//
// Operand map and exactness: those of k_nvp and k_nvr. Each output value gets one mxk::mma_bf16 for each group of
// 16 values of k, in ascending k, with a0..a3 from ldmatrix of the staged activation rows of its 16-row tile and
// b0, b1 from e2_operands_w2 (the registers of k_nvr for the table of single values with the outer scale inside
// the weight), then f32_to_bf16: the statements of the reference tile for a call with no output scale. The table
// (NvpArgs::mag) and its check are those of node E2 (k_make_mag8). The translation unit is compiled with
// -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/fast_gemm_rowsp.cuh"

// The host emulation has no launch bounds.
#ifndef __CUDACC__
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif

namespace mxf {

// The instruction groups of one K step of one warp. rc[ct][j]: the 2 stored bytes of this lane for each of the 2
// blocks of 16-byte piece j of column tile ct (block 2 j in bits 0..15, block 2 j + 1 in bits 16..31). sc[ct][j]:
// the 4 scale codes of 4-byte piece j. FULL: all row tiles and column tiles of the warp are in use.
template <int RT, int CT, int KC, bool FULL>
__device__ __forceinline__ void nvq_groups(float (*acc)[CT][4], const uint32_t (*rc)[KC / 32], const uint32_t (*sc)[KC / 64], const uint8_t* T8,
                                           const uint32_t* smem, unsigned sb, unsigned la, int RW, int lane, int nrt, int nct) {
#pragma unroll
    for (int kg = 0; kg < KC / 16; ++kg) {
        uint32_t b[CT][2];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (FULL || ct < nct) {
                const uint32_t code = (sc[ct][kg / 4] >> (8 * (kg & 3))) & 0xffu;
                const uint4 row = ld16(T8 + (code << 4));
                e2_operands_w2(rc[ct][kg / 2] >> (16 * (kg & 1)), row, b[ct][0], b[ct][1]);
            }
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (FULL || rt < nrt) {
                uint32_t a[4];
                const unsigned base = static_cast<unsigned>(kg * 32 + rt * 16 * RW * 4);
                ldmatrix4_at(a, smem, sb, base + la, lane, [&](int l) { return base + lane_off_a(l, RW); });
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    if (FULL || ct < nct) mxk::mma_bf16(acc[rt][ct], a[0], a[1], a[2], a[3], b[ct][0], b[ct][1]);
                }
            }
        }
    }
}

// Grid, block, tiles and the conditions on the data: those of k_nvr<RT, WC, CT, KC, 5> and k_nvp<RT, WC, CT, KC>
// (kernels/fast_gemm_rowsn.cuh): grid (ceil(N / (8 * CT * WC)), number of row tiles), block 32 * WC threads, each
// tile has 1..16 RT rows of one expert, KC is 64 and K is a multiple of KC. q.g.use_scale must be 0.
// K step s: barrier; each thread loads its 16-byte pieces of the activations and stores them to shared memory; each
// lane loads the stored bytes and scale codes of step s + 1 and keeps its 2 bytes of each block; barrier; KC / 16
// instruction groups, each with CT decodes (one load of a table row and 5 byte permutes), then for each row tile
// one ldmatrix and CT tensor-core instructions.
// MB: CTAs for each SM that the register count must permit (the assembler keeps the kernel at
// 65,536 / (32 WC MB) registers or less; a form that does not fit gets spill code, which the compile log shows).
template <int RT, int WC, int CT, int KC, int MB>
__global__ void __launch_bounds__(32 * WC, MB) k_nvq(NvpArgs q, const mx::GemmTile* tiles) {
    using L = NvrLayout<RT, WC, CT, KC, 0>;
    constexpr int NT = L::NT, NC = L::NC, MR = L::MR, RW = L::RW;
    constexpr int CH = KC / 8;      // 16-byte pieces of one staged activation row for each K step
    constexpr int RP = KC / 32;     // 16-byte pieces of the stored bytes of one weight row for each K step
    constexpr int SP = KC / 64;     // 4-byte pieces of its scale codes
    // The forms in use have the K step of 64. The code is written for 64 and 128; no form with 128 is tested.
    static_assert(KC == 64, "k_nvq: K step");
    static_assert(RT >= 1 && RT <= 8 && L::words * 4 <= 48 * 1024, "k_nvq: tile");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    __shared__ __align__(16) uint32_t smem[L::words];
#endif
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);

    const FastGemmArgs& p = q.g;
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const uint8_t* const T8 = q.mag + static_cast<int64_t>(expert) * kMag8ExpertBytes;
    const int n0 = blockIdx.x * NC;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    int nct = (((ncols + 7) & ~7) - warp * CT * 8) / 8;
    nct = nct < 0 ? 0 : (nct > CT ? CT : nct);
    const int rows16 = (rows + 15) & ~15, nrt = rows16 / 16;   // 16-row tiles in use (1..RT)

    // Start of each activation row of the tile. A row after the last row is the last row (its results are not
    // written).
    for (int r = threadIdx.x; r < MR; r += NT) {
        const int lr = r < rows ? r : rows - 1;
        const int64_t ar = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
        sRow[r] = p.A + ar * p.a_stride;
    }
    __syncthreads();
    constexpr int NA = (MR * CH + NT - 1) / NT;   // activation pieces of one thread
    // The weight row of this lane in each column tile of its warp (a column after the last one: the last one; its
    // results are not written). The row number (experts x N at most) is far below 2^31.
    int wrow[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int ln = (warp * CT + ct) * 8 + g;
        wrow[ct] = expert * p.N + n0 + (ln < ncols ? ln : (ncols > 0 ? ncols - 1 : 0));
    }

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    const unsigned sb = smem_base(smem), la = lane_off_a(lane, RW);
    const uint32_t ctl = e2_lane_ctl(tid);
    const int steps = p.K / KC;
    const bool full = nrt == RT && nct == CT;
    uint32_t rc[CT][RP] = {}, sc[CT][SP] = {};     // K step s
    uint32_t rcn[CT][RP] = {}, scn[CT][SP] = {};   // K step s + 1 (not loaded after the last step: the values are not used)
    // Loads the stored bytes and the scale codes of K step s of the weight rows of this lane and keeps the 2 bytes
    // of each block that this lane uses (bytes tid and 4 + tid of each 8 bytes).
    auto load_raw = [&](int s, uint32_t (*rcv)[RP], uint32_t (*scv)[SP]) {
        const int k0 = s * KC;
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
                const uint8_t* const wp = static_cast<const uint8_t*>(p.W) + static_cast<int64_t>(wrow[ct]) * (p.K / 2) + k0 / 2;
#pragma unroll
                for (int j = 0; j < RP; ++j) {
                    const uint4 v = ld16(wp + 16 * j);
                    rcv[ct][j] = e2_prmt(e2_prmt(v.x, v.y, ctl), e2_prmt(v.z, v.w, ctl), 0x5410u);
                }
                const uint8_t* const sp = p.S + static_cast<int64_t>(wrow[ct]) * (p.K / 16) + k0 / 16;
#pragma unroll
                for (int j = 0; j < SP; ++j) scv[ct][j] = *reinterpret_cast<const uint32_t*>(sp + 4 * j);
            }
        }
    };
    load_raw(0, rc, sc);
    for (int s = 0; s < steps; ++s) {
        const int k0 = s * KC;
        __syncthreads();   // all warps are after the instructions of step s - 1
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int x = static_cast<int>(threadIdx.x) + i * NT, lr = x / CH, c = x % CH;
            if (x < MR * CH && lr < rows16) {
                const uint4 ra = ld16(sRow[lr] + c * 8 + k0);
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(smem) + (lr * RW + c * 4) * 4) = ra;
            }
        }
        // The bytes of the next step come while this step computes.
        if (s + 1 < steps) load_raw(s + 1, rcn, scn);
        __syncthreads();
        if (nct > 0) {
            if (full) nvq_groups<RT, CT, KC, true>(acc, rc, sc, T8, smem, sb, la, RW, lane, nrt, nct);
            else nvq_groups<RT, CT, KC, false>(acc, rc, sc, T8, smem, sb, la, RW, lane, nrt, nct);
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
            for (int j = 0; j < RP; ++j) rc[ct][j] = rcn[ct][j];
#pragma unroll
            for (int j = 0; j < SP; ++j) sc[ct][j] = scn[ct][j];
        }
    }
    if (nct <= 0) return;
    // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8 of each row tile. The
    // value statements are those of the reference tile (gemm_tile) and of k_nvp.
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (rt >= nrt || ct >= nct) continue;
            const int n = n0 + (warp * CT + ct) * 8 + tid * 2;
            if (n >= p.N) continue;
            const bool two = n + 1 < p.N;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = rt * 16 + g + 8 * h;
                if (lr >= rows) continue;
                const float v0 = acc[rt][ct][2 * h], v1 = acc[rt][ct][2 * h + 1];   // no output scale: it is inside the weight
                uint16_t* c = static_cast<uint16_t*>(p.C) + static_cast<int64_t>(row0 + lr) * p.c_stride + n;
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

}  // namespace mxf
