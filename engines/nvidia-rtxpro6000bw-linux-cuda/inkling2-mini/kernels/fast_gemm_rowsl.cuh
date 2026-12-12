// Grouped NVFP4 expert GEMM for row tiles of 1 to 16 rows with load instructions that read full lines of the
// stored bytes (node N6). This is the kernel form of kernels/fast_gemm_rows16.cuh (k_nv16, variant n16w8c2nb:
// tables of single values, all table reads of a K step before its tensor-core instructions) with one change:
// WHICH lane loads WHICH stored bytes, and when.
//
// Why: in k_nv16 the 4 lanes of a weight row load the same 16-byte pieces, so one load instruction of a warp
// reads 16 bytes of each of its 8 weight rows. Measured on the card with a read-only kernel in the shape of a
// decode round (docs/idea-log-P1.md, part 4): the stored bytes then move at 0.83..0.95 TB/s; they move at
// 1.19..1.27 TB/s when two load instructions back to back read the two halves of a line of 128 bytes of each
// row (64 bytes of a row in one instruction), and at 1.37..1.39 TB/s when one load instruction reads a full
// line of each row. Here the lanes of a warp load DIFFERENT 16-byte pieces of a row, and each lane gets the
// pieces of its weight row that other lanes loaded by warp shuffles.
//
// Operand map and exactness: those of k_nv16 (see that file). Each output value gets one mxk::mma_bf16 for each
// group of 16 values of k, in ascending k, with a0..a3 from ldmatrix of the staged activation rows and b0, b1
// from the tables of single values (Nv16Args::nv4, or nvs for the outer scale inside the weight), then the scale
// statement (when used) and f32_to_bf16: the statements of the reference tile. A shuffle gives a lane the 16
// bytes that the load of k_nv16 gives it (the same address of the same weight row). This kernel changes only
// which lane reads which bytes and when, not which values reach the instructions. The translation unit is
// compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/fast_gemm_rows16.cuh"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxf {

// Grid: (ceil(N / (8 * CT * WC)), number of row tiles). Block: 32 * WC threads. Each tile has 1..16 rows of one
// expert (GemmTile::slot is the EXPERT ID). The K step is 128 and K is a multiple of 128. The conditions on the
// data are those of k_nv16. q.pairs and q.bias are not read (tables of single values only).
// LB: K steps of stored bytes in one burst (1 or 2). A burst of 2 K steps is 128 stored bytes of each weight row,
// cut at multiples of 128 bytes of the address of the first weight row of the column tile (one line when the
// rows of the tile start at multiples of 128 bytes; the first burst is one K step when they start in the middle
// of a line).
// LF: form of the load instructions of a burst.
//   0: each lane loads all 16-byte pieces of its weight row (the loads of k_nv16; no shuffle).
//   1: lane 4 g + tid loads piece tid of each K step of the burst of its weight row g (one instruction: 64 bytes
//      of each of 8 rows; with LB = 2 the two instructions of a line come back to back). The 4 lanes of a row
//      exchange their pieces by shuffles.
//   2 (LB = 2): lane 8 r + l loads piece l of the line of weight row 4 h + r, for h = 0 and 1 (one instruction:
//      128 bytes of each of 4 rows). The lanes of the rows 4 h .. 4 h + 3 get the 8 pieces of their row by
//      shuffles.
//   3 (LB = 2): the loads of form 2, but the pieces go to shared memory of the warp (8 rows of 128 bytes for
//      each column tile, row stride kNvlXStride so that the 8 rows are in different banks), and a lane reads its
//      2 bytes of each block from there with byte loads: no shuffle and no shift and mask for the bytes. A
//      __syncwarp() orders the stores before the byte loads of the other lanes (review R4b-N1).
// Forms 0 to 2: a lane keeps only the stored bytes that its two operand registers use (2 of the 8 bytes of each
// block): one register for each 16-byte piece.
// ABL (benchmark only, the output is then not valid): bit 0 (1): no table read. Bit 2 (4): no tensor-core
// instruction.
inline constexpr int kNvlXStride = 144;   // bytes between the rows of the exchange area (form 3): 36 words
template <int WC, int CT, int LB, int LF = 0, int ABL = 0>
__global__ void k_nvl(Nv16Args q, const mx::GemmTile* tiles) {
    constexpr int KC = 128;
    using L = Nv16Layout<WC, CT, KC>;
    constexpr int XW = LF == 3 ? 8 * kNvlXStride / 4 : 0;   // words of the exchange area of one warp and column tile
    constexpr int NT = L::NT, NC = L::NC, RW = L::RW;
    constexpr int CH = KC / 8;      // 16-byte pieces of one staged activation row for each K step
    constexpr int G = KC / 16;      // instruction groups (= NVFP4 blocks of one weight row) for each K step
    constexpr int RP = KC / 32;     // 16-byte pieces of the stored bytes of one weight row for each K step
    constexpr int SP = KC / 64;     // 4-byte pieces of its scale codes
    static_assert(LB == 1 || LB == 2, "k_nvl: K steps of one burst");
    static_assert(LF == 0 || LF == 1 || ((LF == 2 || LF == 3) && LB == 2), "k_nvl: load form");
    static_assert(L::words % 4 == 0 && kNvlXStride % 16 == 0 && kNvlXStride >= 64 * LB, "k_nvl: exchange area");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words + WC * CT * XW + 4];
#else
    __shared__ __align__(16) uint32_t smem[L::words + WC * CT * XW + 4];
#endif
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);

    const FastGemmArgs& p = q.g;
    const mx::GemmTile t = tiles[blockIdx.y];
    if (t.rows <= 0) return;   // G1 hook: a tile with no rows (the fixed tile list of a round) has no work; each thread of the CTA returns
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const float scale = t.scale;
    const int n0 = blockIdx.x * NC;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    int nct = (((ncols + 7) & ~7) - warp * CT * 8) / 8;
    nct = nct < 0 ? 0 : (nct > CT ? CT : nct);

    // Start of each activation row of the tile. A row after the last row is the last row (its results are not
    // written).
    for (int r = threadIdx.x; r < 16; r += NT) {
        const int lr = r < rows ? r : rows - 1;
        const int64_t arow = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
        sRow[r] = p.A + arow * p.a_stride;
    }
    __syncthreads();

    constexpr int NA = (16 * CH + NT - 1) / NT;   // activation pieces of one thread
    const uint16_t* srcA[NA];
    unsigned offA[NA];
    bool okA[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int x = static_cast<int>(threadIdx.x) + i * NT, lr = x / CH, c = x % CH;
        okA[i] = x < 16 * CH;
        srcA[i] = okA[i] ? sRow[lr] + c * 8 : p.A;
        offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
    }
    // First stored byte of weight row ln of the CTA tile (a column after the last one: the last one; its results
    // are not written).
    const int RB = p.K / 2;
    auto wrow_ptr = [&](int ln) -> const uint8_t* {
        const int64_t wrow = static_cast<int64_t>(expert) * p.N + n0 + (ln < ncols ? ln : (ncols > 0 ? ncols - 1 : 0));
        return static_cast<const uint8_t*>(p.W) + wrow * RB;
    };
    // wraw, wsc: the weight row of this lane in each column tile of its warp. ph: 1 when the first weight row of the column tile starts in the second half of a
    // unit of 128 bytes (LB 2): the same value in each lane of the warp, so the bursts and the shuffles of a
    // warp are in step.
    const uint8_t* wraw[CT];
    const uint8_t* wsc[CT];
    int ph[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int c0 = (warp * CT + ct) * 8;
        wraw[ct] = wrow_ptr(c0 + g);
        wsc[ct] = p.S + (wraw[ct] - static_cast<const uint8_t*>(p.W)) / RB * (p.K / 16);
        ph[ct] = static_cast<int>((reinterpret_cast<uintptr_t>(wrow_ptr(c0)) >> 6) & static_cast<uintptr_t>(LB - 1));
    }
    const uint16_t* const T4 = q.nvs ? q.nvs + static_cast<int64_t>(expert) * kDecNibbleEntries : q.nv4;
    (void)T4;

    float acc[CT][4];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const unsigned sb = smem_base(smem), la = lane_off_a(lane, RW);
    const int steps = p.K / KC;
    // The stored bytes that this lane uses and the scale codes of the K steps of the current burst: slot 0 is
    // the K step of the loop, slot 1 the next K step. A lane uses 2 of the 8 stored bytes of a block (bytes tid
    // and 4 + tid: its two operand registers), so 4 bytes of each 16-byte piece: one register for each piece
    // (byte 0 and 1: the first block of the piece, byte 2 and 3: the second block).
    uint32_t pk[CT][LB][RP];
    uint32_t sc[CT][LB][SP];
    // Form 3: first K step of the current burst of each column tile (the same value in each lane of the warp).
    int bs[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) bs[ct] = 0;
    (void)bs;
    const unsigned tsh = 8u * static_cast<unsigned>(tid);
    auto pack = [&](const uint4& v) -> uint32_t {
        return ((v.x >> tsh) & 0xffu) | (((v.y >> tsh) & 0xffu) << 8) | (((v.z >> tsh) & 0xffu) << 16) | (((v.w >> tsh) & 0xffu) << 24);
    };
#ifndef MX_EMU
    // The 16 bytes that lane `src` of the warp holds in v.
    auto from_lane = [](const uint4& v, int src) -> uint4 {
        uint4 r;
        r.x = __shfl_sync(0xffffffffu, v.x, src);
        r.y = __shfl_sync(0xffffffffu, v.y, src);
        r.z = __shfl_sync(0xffffffffu, v.z, src);
        r.w = __shfl_sync(0xffffffffu, v.w, src);
        return r;
    };
#endif
    for (int s = 0; s < steps; ++s) {
        __syncthreads();   // all warps are after the instructions of step s - 1
        const int k0 = s * KC;
        uint4 ra[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i)
            if (okA[i]) ra[i] = ld16(srcA[i] + k0);
        // A burst starts at K step 0 and at each K step whose stored bytes start a unit of 64 LB bytes (ph); it
        // has the K steps up to the next such step. At the other K steps slot 1 moves to slot 0. Each lane of
        // the warp takes the same branch (nct, ph and s are the same in the warp).
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
                const int u = (s + ph[ct]) & (LB - 1);
                if (s == 0 || u == 0) {
                    const int n = LB - u < steps - s ? LB - u : steps - s;
                    // pk[ct][i][j]: the bytes of this lane of piece j of K step s + i of its weight row. Each
                    // piece is packed at once (4 live registers for a piece, not 4 for each piece of the burst).
                    if constexpr (LF == 3) {
                        // Lane 8 r + l stores piece l of weight row 4 h + r of the column tile to the exchange
                        // area of its warp. The byte loads of the decode come after the __syncwarp() below. The
                        // host emulation runs this code too (its lanes are host threads; __syncwarp() is a warp
                        // barrier there).
                        bs[ct] = s;
                        const int li = lane & 7;
                        char* const xw = reinterpret_cast<char*>(smem + L::words + (warp * CT + ct) * XW);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            if (li < RP * n)
                                *reinterpret_cast<uint4*>(xw + (4 * h + (lane >> 3)) * kNvlXStride + 16 * li) =
                                    ld16(wrow_ptr((warp * CT + ct) * 8 + 4 * h + (lane >> 3)) + k0 / 2 + 16 * li);
                        }
                    } else {
#ifdef MX_EMU
                    // Forms 0 to 2 in the emulation: a lane reads each piece of its weight row from memory. These
                    // are the bytes that the shuffles give on the device (the same addresses).
#pragma unroll
                    for (int i = 0; i < LB; ++i)
#pragma unroll
                        for (int j = 0; j < RP; ++j)
                            if (i < n) pk[ct][i][j] = pack(ld16(wraw[ct] + (k0 + i * KC) / 2 + 16 * j));
#else
                    if constexpr (LF == 0) {
#pragma unroll
                        for (int i = 0; i < LB; ++i) {
                            if (i < n) {
                                uint4 v[RP];
#pragma unroll
                                for (int j = 0; j < RP; ++j) v[j] = ld16(wraw[ct] + (k0 + i * KC) / 2 + 16 * j);
#pragma unroll
                                for (int j = 0; j < RP; ++j) pk[ct][i][j] = pack(v[j]);
                            }
                        }
                    } else if constexpr (LF == 1) {
                        uint4 mine[LB];
#pragma unroll
                        for (int i = 0; i < LB; ++i)
                            if (i < n) mine[i] = ld16(wraw[ct] + (k0 + i * KC) / 2 + 16 * tid);
#pragma unroll
                        for (int i = 0; i < LB; ++i)
#pragma unroll
                            for (int j = 0; j < RP; ++j)
                                if (i < n) pk[ct][i][j] = pack(from_lane(mine[i], (lane & ~3) | j));
                    } else {
                        const int li = lane & 7;
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint4 mine = make_uint4(0u, 0u, 0u, 0u);
                            // This lane loads piece li of weight row 4 h + lane / 8 of the column tile.
                            if (li < RP * n) mine = ld16(wrow_ptr((warp * CT + ct) * 8 + 4 * h + (lane >> 3)) + k0 / 2 + 16 * li);
#pragma unroll
                            for (int i = 0; i < LB; ++i) {
#pragma unroll
                                for (int j = 0; j < RP; ++j) {
                                    if (i < n) {
                                        const uint32_t got = pack(from_lane(mine, ((g & 3) << 3) | (i * RP + j)));
                                        if ((g >> 2) == h) pk[ct][i][j] = got;
                                    }
                                }
                            }
                        }
                    }
#endif
                    }
#pragma unroll
                    for (int i = 0; i < LB; ++i) {
                        if (i < n) {
#pragma unroll
                            for (int j = 0; j < SP; ++j) sc[ct][i][j] = *reinterpret_cast<const uint32_t*>(wsc[ct] + (k0 + i * KC) / 16 + 4 * j);
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i + 1 < LB; ++i) {
                        if constexpr (LF != 3) {
#pragma unroll
                            for (int j = 0; j < RP; ++j) pk[ct][i][j] = pk[ct][i + 1][j];
                        }
#pragma unroll
                        for (int j = 0; j < SP; ++j) sc[ct][i][j] = sc[ct][i + 1][j];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NA; ++i)
            if (okA[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(smem) + offA[i]) = ra[i];
        // The operand registers of the weights of this K step: two table reads for each register (the values
        // of k_nv16 with OPT bit 2), all before the tensor-core instructions of the step.
        // Form 3 (review R4b-N1): the byte loads below read stores of OTHER lanes of the warp. Lanes of a warp
        // are not guaranteed to run in step (independent thread scheduling), so the warp waits here until each
        // lane has made its exchange-area stores of this K step (and they are visible to the warp). All 32 lanes
        // reach this point (no lane leaves the K loop early). No value and no operand map changes.
        if constexpr (LF == 3) __syncwarp();
        uint32_t b[CT][G][2];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
                // Form 3: byte tid of the first block of this K step of the weight row of this lane.
                const uint8_t* const xb = reinterpret_cast<const uint8_t*>(smem + L::words + (warp * CT + ct) * XW) + g * kNvlXStride + (s - bs[ct]) * (KC / 2) + tid;
                (void)xb;
#pragma unroll
                for (int kg = 0; kg < G; ++kg) {
                    uint32_t bl, bh;   // bytes tid and 4 + tid of the block
                    if constexpr (LF == 3) {
                        bl = xb[8 * kg];
                        bh = xb[8 * kg + 4];
                    } else {
                        const uint32_t w = pk[ct][0][kg / 2] >> (16 * (kg & 1));
                        bl = w & 0xffu;
                        bh = (w >> 8) & 0xffu;
                    }
                    const uint32_t code = (sc[ct][0][kg / 4] >> (8 * (kg & 3))) & 0xffu;
                    if constexpr ((ABL & 1) == 0) {
                        const uint16_t* t4 = T4 + (code << 4);
                        b[ct][kg][0] = static_cast<uint32_t>(t4[bl & 15u]) | (static_cast<uint32_t>(t4[bl >> 4]) << 16);
                        b[ct][kg][1] = static_cast<uint32_t>(t4[bh & 15u]) | (static_cast<uint32_t>(t4[bh >> 4]) << 16);
                    } else {
                        b[ct][kg][0] = bl ^ code;
                        b[ct][kg][1] = bh ^ code;
                    }
                }
            }
        }
        __syncthreads();
        if (nct > 0) {
#pragma unroll
            for (int kg = 0; kg < G; ++kg) {
                uint32_t a[4];
                const unsigned base = static_cast<unsigned>(kg * 32);
                ldmatrix4_at(a, smem, sb, base + la, lane, [&](int l) { return base + lane_off_a(l, RW); });
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    if (ct < nct) {
                        if constexpr ((ABL & 4) == 0) {
                            mxk::mma_bf16(acc[ct], a[0], a[1], a[2], a[3], b[ct][kg][0], b[ct][kg][1]);
                        } else {
                            acc[ct][0] += static_cast<float>((a[0] ^ a[1] ^ a[2] ^ a[3] ^ b[ct][kg][0] ^ b[ct][kg][1]) & 1u);
                        }
                    }
                }
            }
        }
    }
    if (nct <= 0) return;
    // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8. The value statements
    // are those of the reference tile (gemm_tile).
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct >= nct) continue;
        const int n = n0 + (warp * CT + ct) * 8 + tid * 2;
        if (n >= p.N) continue;
        const bool two = n + 1 < p.N;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lr = g + 8 * h;
            if (lr >= rows) continue;
            float v0 = acc[ct][2 * h], v1 = acc[ct][2 * h + 1];
            if (p.use_scale) {
                v0 = v0 * scale;
                v1 = v1 * scale;
            }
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

}  // namespace mxf
