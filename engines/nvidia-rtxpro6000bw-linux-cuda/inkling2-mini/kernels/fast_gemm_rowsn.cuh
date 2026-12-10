// Grouped NVFP4 expert GEMM for row tiles of 1 to 16 RT rows (node N5). This is the kernel form of
// kernels/fast_gemm_rows16.cuh (k_nv16, variant n16w8c2nb) with RT instruction tiles of 16 rows for each warp:
// a lane decodes the operand registers of its weight columns ONE time for each K step and uses them for RT
// tensor-core instructions (one for each 16-row tile of the activations). The weights do not pass through shared
// memory; the activations of the CTA tile (16 RT rows) do, as in k_nv16.
//
// Why: an expert with 17 to 127 rows is one or more row tiles. In k_gemm2 each CTA of 64 x 64 or 128 x 128 decodes
// its weights to shared memory (one table read and one half store for each value, then ldmatrix and one more
// barrier for each K step). In k_nv16 each 16-row tile reads and decodes the weights of its expert again. Here the
// read and the decode of a weight column block is done one time for 16 RT rows, with no weight tile in shared
// memory.
//
// Operand map and exactness: those of k_nv16 (see that file). Each output value gets one mxk::mma_bf16 for each
// group of 16 values of k, in ascending k, with a0..a3 from ldmatrix of the staged activation rows of its 16-row
// tile and b0, b1 from the tables of single values (Nv16Args::nv4, or nvs for the outer scale inside the weight),
// then the scale statement (when used) and f32_to_bf16: the statements of the reference tile. The instructions
// of different row tiles and column tiles have different accumulators, so their order has no effect.
// The translation unit is compiled with -fmad=false.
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

// OPT bit 3 of k_nvr: the table rows of the block scale codes kNvrTabLo .. kNvrTabLo + kNvrTabCodes - 1 of the
// expert of the CTA are in its shared memory (16 values of 2 bytes for each code). A code outside this range is
// read from the table in device memory, so each set of codes gives the same values.
inline constexpr int kNvrTabLo = 64, kNvrTabCodes = 64;
inline constexpr int kNvrTabWords = kNvrTabCodes * 16 * 2 / 4;

template <int RT, int WC, int CT, int KC, int TW = 0>
struct NvrLayout {
    static constexpr int NT = 32 * WC;          // threads of the CTA
    static constexpr int NC = 8 * CT * WC;      // columns of the CTA tile
    static constexpr int MR = 16 * RT;          // rows of the CTA tile
    static constexpr int RW = KC / 2 + 4;       // words between staged activation rows (as Gemm2Layout)
    static constexpr int oRow = MR * RW;        // MR row pointers after the MR staged rows
    static constexpr int oTab = oRow + MR * 2;  // TW words of table rows (OPT bit 3)
    static constexpr int words = oTab + TW;
};

// The instruction groups of one K step of one warp. b[ct][kg]: the operand registers of the weights.
// FULL: all row tiles and column tiles of the warp are in use.
// SEQ: the ldmatrix of a row tile comes directly before its CT instructions (4 operand registers of the
// activations are live in place of 4 RT).
template <int RT, int CT, int G, bool FULL, int ABL, bool SEQ = false>
__device__ __forceinline__ void nvr_groups(float (*acc)[CT][4], uint32_t (*b)[G][2], const uint32_t* smem, unsigned sb, unsigned la, int RW,
                                           int lane, int nrt, int nct) {
    if constexpr (SEQ) {
#pragma unroll
        for (int kg = 0; kg < G; ++kg) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (FULL || rt < nrt) {
                    uint32_t a[4];
                    const unsigned base = static_cast<unsigned>(kg * 32 + rt * 16 * RW * 4);
                    ldmatrix4_at(a, smem, sb, base + la, lane, [&](int l) { return base + lane_off_a(l, RW); });
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct) {
                        if (FULL || ct < nct) {
                            if constexpr ((ABL & 4) == 0) {
                                mxk::mma_bf16(acc[rt][ct], a[0], a[1], a[2], a[3], b[ct][kg][0], b[ct][kg][1]);
                            } else {
                                acc[rt][ct][0] += static_cast<float>((a[0] ^ a[1] ^ a[2] ^ a[3] ^ b[ct][kg][0] ^ b[ct][kg][1]) & 1u);
                            }
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int kg = 0; kg < G; ++kg) {
        uint32_t a[RT][4];
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (FULL || rt < nrt) {
                const unsigned base = static_cast<unsigned>(kg * 32 + rt * 16 * RW * 4);
                ldmatrix4_at(a[rt], smem, sb, base + la, lane, [&](int l) { return base + lane_off_a(l, RW); });
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (FULL || (rt < nrt && ct < nct)) {
                    if constexpr ((ABL & 4) == 0) {
                        mxk::mma_bf16(acc[rt][ct], a[rt][0], a[rt][1], a[rt][2], a[rt][3], b[ct][kg][0], b[ct][kg][1]);
                    } else {
                        acc[rt][ct][0] += static_cast<float>((a[rt][0] ^ a[rt][1] ^ a[rt][2] ^ a[rt][3] ^ b[ct][kg][0] ^ b[ct][kg][1]) & 1u);
                    }
                }
            }
        }
    }
    }   // order of the loads
}

// Grid: (ceil(N / (8 * CT * WC)), number of row tiles). Block: 32 * WC threads. Each tile has 1..16 RT rows of
// one expert (GemmTile::slot is the EXPERT ID). KC is 64 or 128 and K is a multiple of KC. The conditions on the
// data are those of k_nv16. q.pairs and q.bias are not read (tables of single values only).
// K step s: barrier; each thread loads its 16-byte pieces of the activations, and each lane loads the stored
// bytes (KC / 2) and the scale codes (KC / 16) of its weight row in each column tile; the activations go to
// shared memory; all table reads of the step; barrier; KC / 16 instruction groups, each with RT ldmatrix and
// RT x CT tensor-core instructions.
// OPT bit 0 (1): the stored bytes and scale codes of K step s + 1 are loaded before the instruction groups of
// step s (they are in registers when step s + 1 starts). OPT bit 1 (2): no shared memory and no barrier in the
// K loop: each lane loads its activation operands (4 words for each group and row tile) from device memory.
// OPT bit 2 (4): the ldmatrix of a row tile comes directly before its instructions (fewer live registers).
// OPT bit 3 (8): the table rows of the scale codes kNvrTabLo .. kNvrTabLo + kNvrTabCodes - 1 of the expert are
// copied to the shared memory of the CTA one time (2,048 bytes) and the table reads of these codes are reads of
// shared memory (the activation rows that pass through the L1 storage in each K step do not push them out). A
// code outside the range is read from device memory. OPT bit 4 (16) or bit 5 (32): in each K step a lane also
// reads 4 bytes of each 32-byte half of the stored bytes that K step s + 2 (bit 4) or s + 4 (bit 5) loads (the
// value is not used).
// OPT bit 6 (64): a lane loads the table row of the scale code of a block (16 values, two loads of 16 bytes; the
// 4 lanes of one weight row load the same row, so a warp reads 8 addresses in place of 32 for each read) and
// takes its 4 values from the registers by select and shift instructions (no read with one address for each
// lane).
// These change only when and from where bytes are read, not which values reach the instructions.
// ABL (benchmark only, the output is then not valid): bit 0 (1): no table read. Bit 5 (32): a lane loads one
// 16-byte piece of the stored bytes of its weight row in each column tile (piece number = lane % 4) in place of
// all pieces: the same bytes come from device memory with a quarter of the load instructions. Bit 1 (2): each load of stored
// bytes and scale codes reads those of K step 0 again (the same instructions; the bytes come from the caches
// near the SM). Bit 2 (4): no tensor-core instruction. Bit 3 (8): the activations are loaded and staged for K
// step 0 only. Bit 4 (16): the stored bytes and scale codes are loaded for K step 0 only (no load instruction
// in the later steps).
template <int RT, int WC, int CT, int KC, int OPT = 0, int ABL = 0>
__global__ void k_nvr(Nv16Args q, const mx::GemmTile* tiles) {
    constexpr bool kTab = (OPT & 8) != 0;
    constexpr bool kRowReg = (OPT & 64) != 0;
    static_assert(!(kTab && kRowReg), "k_nvr: one table form");
    constexpr int TD = (OPT & 16) != 0 ? 2 : ((OPT & 32) != 0 ? 4 : 0);   // touch distance in K steps
    using L = NvrLayout<RT, WC, CT, KC, kTab ? kNvrTabWords : 0>;
    constexpr int NT = L::NT, NC = L::NC, MR = L::MR, RW = L::RW;
    constexpr int CH = KC / 8;      // 16-byte pieces of one staged activation row for each K step
    constexpr int G = KC / 16;      // instruction groups (= NVFP4 blocks of one weight row) for each K step
    constexpr int RP = KC / 32;     // 16-byte pieces of the stored bytes of one weight row for each K step
    constexpr int SP = KC / 64;     // 4-byte pieces of its scale codes
    constexpr bool kDirect = (OPT & 2) != 0;
    static_assert(KC == 64 || KC == 128, "k_nvr: K step");
    static_assert(RT >= 1 && RT <= 8 && L::words * 4 <= 48 * 1024, "k_nvr: tile");
    static_assert(!(kDirect && kTab), "k_nvr: the table in shared memory needs the barrier of the staged form");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    __shared__ __align__(16) uint32_t smem[L::words];
#endif
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);
    const uint16_t* const sTab = reinterpret_cast<const uint16_t*>(smem + L::oTab);
    (void)sTab;

    const FastGemmArgs& p = q.g;
    const mx::GemmTile t = tiles[blockIdx.y];
    const int row0 = t.row0, rows = t.rows, expert = t.slot;
    const uint16_t* const T4 = q.nvs ? q.nvs + static_cast<int64_t>(expert) * kDecNibbleEntries : q.nv4;
    const float scale = t.scale;
    const int n0 = blockIdx.x * NC;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    int nct = (((ncols + 7) & ~7) - warp * CT * 8) / 8;
    nct = nct < 0 ? 0 : (nct > CT ? CT : nct);
    const int rows16 = (rows + 15) & ~15, nrt = rows16 / 16;   // 16-row tiles in use (1..RT)

    constexpr int NA = kDirect ? 1 : (MR * CH + NT - 1) / NT;   // activation pieces of one thread
    const uint16_t* srcA[NA];
    unsigned offA[NA];
    bool okA[NA];
    // OPT bit 1: the two activation rows of this lane in each row tile (rows g and g + 8 of the tile; a row after
    // the last row is the last row: its results are not written).
    const uint16_t* arow[RT][2];
    if constexpr (kDirect) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = rt * 16 + g + 8 * h, lr = r < rows ? r : rows - 1;
                const int64_t ar = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
                arow[rt][h] = p.A + ar * p.a_stride + 2 * tid;
            }
        }
        okA[0] = false;
        srcA[0] = p.A;
        offA[0] = 0u;
    } else {
        // Start of each activation row of the tile.
        for (int r = threadIdx.x; r < MR; r += NT) {
            const int lr = r < rows ? r : rows - 1;
            const int64_t ar = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
            sRow[r] = p.A + ar * p.a_stride;
        }
        if constexpr (kTab) {
            // The table rows of the expert: 16-byte pieces (8 values each).
            const uint16_t* const src = T4 + (kNvrTabLo << 4);
            for (int i = threadIdx.x; i < kNvrTabCodes * 2; i += NT)
                *reinterpret_cast<uint4*>(const_cast<uint16_t*>(sTab) + i * 8) = ld16(src + i * 8);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int x = static_cast<int>(threadIdx.x) + i * NT, lr = x / CH, c = x % CH;
            okA[i] = x < MR * CH && lr < rows16;
            srcA[i] = okA[i] ? sRow[lr] + c * 8 : p.A;
            offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
        }
        (void)arow;
    }
    // The weight row of this lane in each column tile of its warp (a column after the last one: the last one;
    // its results are not written).
    const uint8_t* wraw[CT];
    const uint8_t* wsc[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int ln = (warp * CT + ct) * 8 + g;
        const int64_t wrow = static_cast<int64_t>(expert) * p.N + n0 + (ln < ncols ? ln : (ncols > 0 ? ncols - 1 : 0));
        wraw[ct] = static_cast<const uint8_t*>(p.W) + wrow * (p.K / 2);
        wsc[ct] = p.S + wrow * (p.K / 16);
    }

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    const unsigned sb = smem_base(smem), la = lane_off_a(lane, RW);
    const int steps = p.K / KC;
    const bool full = nrt == RT && nct == CT;
    uint4 rw[CT][RP];
    uint32_t sc[CT][SP];
    // Loads the stored bytes and the scale codes of K step s of the weight rows of this lane.
    auto load_raw = [&](int s) {
        const int k0 = (ABL & 2) ? 0 : s * KC;
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
                if constexpr ((ABL & 32) != 0) {
                    const uint4 one = ld16(wraw[ct] + k0 / 2 + 16 * (tid % RP));
#pragma unroll
                    for (int j = 0; j < RP; ++j) rw[ct][j] = one;
                } else {
#pragma unroll
                    for (int j = 0; j < RP; ++j) rw[ct][j] = ld16(wraw[ct] + k0 / 2 + 16 * j);
                }
#pragma unroll
                for (int j = 0; j < SP; ++j) sc[ct][j] = *reinterpret_cast<const uint32_t*>(wsc[ct] + k0 / 16 + 4 * j);
            }
        }
    };
    // OPT bit 6: value n (0..15) of a table row in the registers lo (values 0..7) and hi (values 8..15).
    auto row_value = [](const uint4& lo, const uint4& hi, uint32_t n) -> uint32_t {
        const uint32_t a = (n & 8u) ? hi.x : lo.x, b2 = (n & 8u) ? hi.y : lo.y, c = (n & 8u) ? hi.z : lo.z, d = (n & 8u) ? hi.w : lo.w;
        const uint32_t e = (n & 4u) ? c : a, f = (n & 4u) ? d : b2;
        const uint32_t w = (n & 2u) ? f : e;
        return (w >> ((n & 1u) << 4)) & 0xffffu;
    };
    (void)row_value;
    if constexpr ((OPT & 1) != 0 || (ABL & 16) != 0) load_raw(0);
    uint32_t touch = 0u;
    for (int s = 0; s < steps; ++s) {
        const int k0 = s * KC;
        if constexpr (TD > 0) {
            if (s + TD < steps) {
#pragma unroll
                for (int ct = 0; ct < CT; ++ct) {
                    if (ct < nct) {
#pragma unroll
                        for (int j = 0; j < KC / 64; ++j) touch ^= *reinterpret_cast<const uint32_t*>(wraw[ct] + (k0 + TD * KC) / 2 + 32 * j);
                    }
                }
            }
        }
        if constexpr (!kDirect) {
            __syncthreads();   // all warps are after the instructions of step s - 1
            if (!(ABL & 8) || s == 0) {
                uint4 ra[NA];
#pragma unroll
                for (int i = 0; i < NA; ++i)
                    if (okA[i]) ra[i] = ld16(srcA[i] + k0);
                if constexpr ((OPT & 1) == 0 && (ABL & 16) == 0) load_raw(s);
#pragma unroll
                for (int i = 0; i < NA; ++i)
                    if (okA[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(smem) + offA[i]) = ra[i];
            } else {
                if constexpr ((OPT & 1) == 0 && (ABL & 16) == 0) load_raw(s);
            }
        } else {
            if constexpr ((OPT & 1) == 0 && (ABL & 16) == 0) load_raw(s);
        }
        // The operand registers of the weights of this step: two table reads for each register.
        uint32_t b[CT][G][2];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
#pragma unroll
                for (int kg = 0; kg < G; ++kg) {
                    const uint4 v = rw[ct][kg / 2];
                    const uint32_t wl = (kg & 1) ? v.z : v.x, wh = (kg & 1) ? v.w : v.y;   // bytes 0..3 and 4..7 of the block
                    const uint32_t code = (sc[ct][kg / 4] >> (8 * (kg & 3))) & 0xffu;
                    const uint32_t bl = (wl >> (8 * tid)) & 0xffu, bh = (wh >> (8 * tid)) & 0xffu;
                    if constexpr ((ABL & 1) == 0 && kTab) {
                        const uint32_t cw = code - static_cast<uint32_t>(kNvrTabLo);
                        if (cw < static_cast<uint32_t>(kNvrTabCodes)) {
                            const uint16_t* t4 = sTab + (cw << 4);
                            b[ct][kg][0] = static_cast<uint32_t>(t4[bl & 15u]) | (static_cast<uint32_t>(t4[bl >> 4]) << 16);
                            b[ct][kg][1] = static_cast<uint32_t>(t4[bh & 15u]) | (static_cast<uint32_t>(t4[bh >> 4]) << 16);
                        } else {
                            const uint16_t* t4 = T4 + (code << 4);
                            b[ct][kg][0] = static_cast<uint32_t>(t4[bl & 15u]) | (static_cast<uint32_t>(t4[bl >> 4]) << 16);
                            b[ct][kg][1] = static_cast<uint32_t>(t4[bh & 15u]) | (static_cast<uint32_t>(t4[bh >> 4]) << 16);
                        }
                    } else if constexpr ((ABL & 1) == 0 && kRowReg) {
                        const uint16_t* t4 = T4 + (code << 4);
                        const uint4 lo = ld16(t4), hi = ld16(t4 + 8);
                        b[ct][kg][0] = row_value(lo, hi, bl & 15u) | (row_value(lo, hi, bl >> 4) << 16);
                        b[ct][kg][1] = row_value(lo, hi, bh & 15u) | (row_value(lo, hi, bh >> 4) << 16);
                    } else if constexpr ((ABL & 1) == 0) {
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
        // OPT bit 0: the bytes of the next step come while this step computes.
        if constexpr ((OPT & 1) != 0 && (ABL & 16) == 0) {
            if (s + 1 < steps) load_raw(s + 1);
        }
        if constexpr (kDirect) {
            if (nct > 0) {
#pragma unroll
                for (int kg = 0; kg < G; ++kg) {
                    uint32_t a[RT][4];
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        if (rt < nrt) {
                            const int kk = (((ABL & 8) && s > 0) ? 0 : k0) + kg * 16;
                            a[rt][0] = *reinterpret_cast<const uint32_t*>(arow[rt][0] + kk);
                            a[rt][1] = *reinterpret_cast<const uint32_t*>(arow[rt][1] + kk);
                            a[rt][2] = *reinterpret_cast<const uint32_t*>(arow[rt][0] + kk + 8);
                            a[rt][3] = *reinterpret_cast<const uint32_t*>(arow[rt][1] + kk + 8);
                        }
                    }
#pragma unroll
                    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
                        for (int rt = 0; rt < RT; ++rt) {
                            if (rt < nrt && ct < nct) {
                                if constexpr ((ABL & 4) == 0) {
                                    mxk::mma_bf16(acc[rt][ct], a[rt][0], a[rt][1], a[rt][2], a[rt][3], b[ct][kg][0], b[ct][kg][1]);
                                } else {
                                    acc[rt][ct][0] += static_cast<float>((a[rt][0] ^ a[rt][1] ^ a[rt][2] ^ a[rt][3] ^ b[ct][kg][0] ^ b[ct][kg][1]) & 1u);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            __syncthreads();
            if (nct > 0) {
                if (full) nvr_groups<RT, CT, G, true, ABL, (OPT & 4) != 0>(acc, b, smem, sb, la, RW, lane, nrt, nct);
                else nvr_groups<RT, CT, G, false, ABL, (OPT & 4) != 0>(acc, b, smem, sb, la, RW, lane, nrt, nct);
            }
        }
    }
    if (nct <= 0) return;
    // Keeps the touch reads (the test is false for each thread: threadIdx.x is below 1,024).
    if constexpr (TD > 0) {
        if (touch == 0x9e3779b9u && threadIdx.x == 0x7fffffffu) static_cast<uint16_t*>(p.C)[0] = 0;
    }
    if constexpr ((ABL & 4) != 0) {
        // Ablation: one test per thread, so that the sums stay live.
        float sum = 0.0f;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) sum += acc[rt][ct][0] + acc[rt][ct][1] + acc[rt][ct][2] + acc[rt][ct][3];
        if (sum == 12345.678f) static_cast<uint16_t*>(p.C)[0] = 0;
    } else {
    // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8 of each row tile. The
    // value statements are those of the reference tile (gemm_tile).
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
                float v0 = acc[rt][ct][2 * h], v1 = acc[rt][ct][2 * h + 1];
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
    }   // output
}

}  // namespace mxf
