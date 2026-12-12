// Grouped NVFP4 expert GEMM for row tiles of 1 to 16 rows (node N3: the expert GEMM of a decode round, where
// most experts have 1 to 3 rows). The weights do not pass through shared memory: each lane decodes the two
// operand registers of its tensor-core instruction from the stored bytes with two table reads.
//
// Why this form: in kernels/fast_gemm_v2.cuh the decode of an NVFP4 value costs one table read (a load with 32
// different addresses for each warp), about 5 other instructions and half a shared-memory store, and the weight
// tile then needs ldmatrix and one more barrier for each K step. With 1 to 16 rows each decoded weight tile is
// used by one warp only, so the way through shared memory gives nothing. Measured on the card (docs/idea-log-P1.md,
// part 2): the table reads and their instructions are the limiting factor of the NVFP4 kernel at these shapes.
//
// Operand map (the same registers as the reference kernel gemm_tile and as k_gemm2). Lane = 4 g + tid, column
// tile ct of the warp, group of 16 values of k from k:
//   a0..a3: ldmatrix of the staged activation rows, as in k_gemm2 (rows g and g + 8, k + 2 tid and k + 8 + 2 tid)
//   b0 = (W[n][k + 2 tid], W[n][k + 2 tid + 1]),  b1 = (W[n][k + 8 + 2 tid], W[n][k + 8 + 2 tid + 1]),  n = column g
//        of the tile.
// The 16 values W[n][k .. k + 15] are one NVFP4 block: 8 stored bytes and one block scale code. Byte j holds the
// values 2 j (low nibble) and 2 j + 1. So b0 is the pair of byte tid and b1 is the pair of byte 4 + tid:
//   b = pairs[(scale code << 8) | byte], pairs[...] = bf16(value of the low nibble) | bf16(value of the high nibble) << 16.
// The pair table holds the result of the reference expression for each (scale code, byte):
//   definition `exact`: f32_to_bf16(nvfp4_inner(byte, 0 | 1, scale)) (the table of k_make_dec_tables);
//   outer scale inside the weight (`hf`, `bf16`): f32_to_bf16(nvfp4_inner(byte, 0 | 1, scale) * outer[e]), one
//   table for each expert, for the range of scale codes that the expert has (k_make_scaled_pairs).
// Each output value gets one mxk::mma_bf16 for each group of 16 k, in ascending k, then the scale statement (when
// used) and f32_to_bf16: the statements of the reference tile. The translation unit is compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxf {

// Fills the pair tables of the experts of one matrix set for a weight definition with the outer scale inside
// the weight. lo_off: [2 * experts]: lowest scale code of expert e, first entry of its table. The table of
// expert e has (highest code - lowest code + 1) * 256 entries. Grid: (largest number of codes, experts); 256
// threads; block x of expert e fills the entries of scale code lo + x (blocks after the last code do nothing:
// codes: [experts] number of codes).
__global__ void k_make_scaled_pairs(const float* outer, const int32_t* lo_off, const int32_t* codes, uint32_t* out) {
    const int e = static_cast<int>(blockIdx.y), x = static_cast<int>(blockIdx.x);
    if (x >= codes[e]) return;
    const uint8_t scale = static_cast<uint8_t>(lo_off[2 * e] + x), byte = static_cast<uint8_t>(threadIdx.x);
    const float os = outer[e];
    const uint32_t lo = mx::f32_to_bf16(mx::nvfp4_inner(byte, 0, scale) * os);
    const uint32_t hi = mx::f32_to_bf16(mx::nvfp4_inner(byte, 1, scale) * os);
    out[static_cast<int64_t>(lo_off[2 * e + 1]) + x * 256 + static_cast<int>(threadIdx.x)] = lo | (hi << 16);
}

struct Nv16Args {
    FastGemmArgs g;            // W: [E, N, K / 2] stored bytes; S: [E, N, K / 16] block scale codes
    const uint32_t* pairs;     // pair table: one table [65536] for all experts, or the tables of the experts
    const int32_t* bias;       // nullptr: one table. Else [experts]: (first entry of the table of expert e) -
                               // (lowest scale code of e << 8), so that entry bias[e] + ((scale << 8) | byte) is the pair
    // Variants with OPT bit 2 read tables of single values in place of the pair tables (two reads for each
    // operand register; 8 KiB for each expert): nv4 = one table [4096] ((scale << 4) | nibble, k_make_dec_tables),
    // or nvs = the tables of the experts [experts][4096] (k_make_scaled_nv4) when it is not nullptr.
    const uint16_t* nv4 = nullptr;
    const uint16_t* nvs = nullptr;
};

template <int WC, int CT, int KC>
struct Nv16Layout {
    static constexpr int NT = 32 * WC;          // threads of the CTA
    static constexpr int NC = 8 * CT * WC;      // columns of the CTA tile (16 rows)
    static constexpr int RW = KC / 2 + 4;       // words between staged activation rows (as Gemm2Layout)
    static constexpr int oRow = 16 * RW;        // 16 row pointers after the 16 staged rows
    static constexpr int words = oRow + 16 * 2;
};

// Grid: (ceil(N / (8 * CT * WC)), number of row tiles). Block: 32 * WC threads. Each tile has 1..16 rows of one
// expert (GemmTile::slot is the EXPERT ID). KC is 64 or 128 and K is a multiple of KC. The conditions on the
// data are those of k_gemm2 for NVFP4 (mx::fast_align_ok, mx::fast2_scale_ok).
// K step s: barrier; each thread loads its 16-byte pieces of the activations, and each lane loads the stored
// bytes (KC / 2) and the scale codes (KC / 16) of its weight row in each column tile; the activations go to
// shared memory; barrier; KC / 16 instruction groups, each with one ldmatrix and, for each column tile, two
// table reads and one tensor-core instruction.
// OPT bit 0 (1): all table reads of a K step are issued before the second barrier and before the first
// tensor-core instruction of the step (the operand registers of the step are then ready; else each instruction
// waits for its two reads). OPT bit 2 (4): tables of single values (Nv16Args::nv4, nvs) in place of the pair
// tables: four reads for each instruction, but 16 times less table storage in use. OPT bit 1 (2): in each K step a lane also reads 4 bytes of the stored bytes of the
// next K step of its weight rows (the value is not used): the bytes of the next step then come from the caches
// while this step computes. Both change only when bytes are read, not which values reach the instructions.
// ABL (benchmark only, the output is then not valid): bit 0: no table read.
template <int WC, int CT, int KC, int OPT = 0, int ABL = 0>
__global__ void k_nv16(Nv16Args q, const mx::GemmTile* tiles) {
    using L = Nv16Layout<WC, CT, KC>;
    constexpr int NT = L::NT, NC = L::NC, RW = L::RW;
    constexpr int CH = KC / 8;      // 16-byte pieces of one staged activation row for each K step
    constexpr int G = KC / 16;      // instruction groups (= NVFP4 blocks of one weight row) for each K step
    constexpr int RP = KC / 32;     // 16-byte pieces of the stored bytes of one weight row for each K step
    constexpr int SP = KC / 64;     // 4-byte pieces of its scale codes
    static_assert(KC == 64 || KC == 128, "k_nv16: K step");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    __shared__ __align__(16) uint32_t smem[L::words];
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
    const uint32_t* const T = (OPT & 4) != 0 ? nullptr : q.pairs + (q.bias ? q.bias[expert] : 0);
    const uint16_t* const T4 = (OPT & 4) == 0 ? nullptr : (q.nvs ? q.nvs + static_cast<int64_t>(expert) * kDecNibbleEntries : q.nv4);
    (void)T;
    (void)T4;

    float acc[CT][4];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const unsigned sb = smem_base(smem), la = lane_off_a(lane, RW);
    const int steps = p.K / KC;
    uint32_t touch = 0u;
    // The two operand registers of instruction group kg and column tile ct from the loaded bytes of the step.
    auto operands = [&](const uint4 (*rw)[RP], const uint32_t (*sc)[SP], int ct, int kg, uint32_t& b0, uint32_t& b1) {
        const uint4 v = rw[ct][kg / 2];
        const uint32_t wl = (kg & 1) ? v.z : v.x, wh = (kg & 1) ? v.w : v.y;   // bytes 0..3 and 4..7 of the block
        const uint32_t code = (sc[ct][kg / 4] >> (8 * (kg & 3))) & 0xffu;
        const uint32_t bl = (wl >> (8 * tid)) & 0xffu, bh = (wh >> (8 * tid)) & 0xffu;
        if constexpr ((ABL & 1) == 0 && (OPT & 4) != 0) {
            const uint16_t* t4 = T4 + (code << 4);
            b0 = static_cast<uint32_t>(t4[bl & 15u]) | (static_cast<uint32_t>(t4[bl >> 4]) << 16);
            b1 = static_cast<uint32_t>(t4[bh & 15u]) | (static_cast<uint32_t>(t4[bh >> 4]) << 16);
        } else if constexpr ((ABL & 1) == 0) {
            const uint32_t* tt = T + (code << 8);
            b0 = tt[bl];
            b1 = tt[bh];
        } else {
            b0 = bl ^ code;
            b1 = bh ^ code;
        }
    };
    for (int s = 0; s < steps; ++s) {
        __syncthreads();   // all warps are after the instructions of step s - 1
        const int k0 = s * KC;
        uint4 ra[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i)
            if (okA[i]) ra[i] = ld16(srcA[i] + k0);
        uint4 rw[CT][RP];
        uint32_t sc[CT][SP];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
#pragma unroll
                for (int j = 0; j < RP; ++j) rw[ct][j] = ld16(wraw[ct] + k0 / 2 + 16 * j);
#pragma unroll
                for (int j = 0; j < SP; ++j) sc[ct][j] = *reinterpret_cast<const uint32_t*>(wsc[ct] + k0 / 16 + 4 * j);
                if constexpr ((OPT & 2) != 0) {
                    if (s + 1 < steps) touch ^= *reinterpret_cast<const uint32_t*>(wraw[ct] + (k0 + KC) / 2);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NA; ++i)
            if (okA[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(smem) + offA[i]) = ra[i];
        if constexpr ((OPT & 1) != 0) {
            uint32_t b[CT][G][2];
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct < nct) {
#pragma unroll
                    for (int kg = 0; kg < G; ++kg) operands(rw, sc, ct, kg, b[ct][kg][0], b[ct][kg][1]);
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
                    for (int ct = 0; ct < CT; ++ct)
                        if (ct < nct) mxk::mma_bf16(acc[ct], a[0], a[1], a[2], a[3], b[ct][kg][0], b[ct][kg][1]);
                }
            }
        } else {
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
                            uint32_t b0, b1;
                            operands(rw, sc, ct, kg, b0, b1);
                            mxk::mma_bf16(acc[ct], a[0], a[1], a[2], a[3], b0, b1);
                        }
                    }
                }
            }
        }
    }
    if (nct <= 0) return;
    // Keeps the touch reads (the test is false for each thread: threadIdx.x is below 1,024).
    if (touch == 0x9e3779b9u && threadIdx.x == 0x7fffffffu) static_cast<uint16_t*>(p.C)[0] = 0;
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
