// Grouped NVFP4 expert GEMM of a prefill chunk with the decode in registers by byte permutes (node E2).
// This is the kernel form of kernels/fast_gemm_rowsn.cuh (k_nvr with OPT bits 0 and 2: the variants r4w8c2k64ps
// and r2w8c2ps of the engine rule): the same tiles, the same loads of the stored bytes and scale codes, the same
// staging of the activations, the same tensor-core instructions in the same order, the same output statements.
// Only the way from the stored bytes to the two operand registers of the weights is new.
//
// Why: in k_nvr a lane makes the 2 operand registers of one block of 16 K values (4 weight values) with 4 reads of
// 2 bytes from the table of single values (each lane another address: 32 addresses for each warp read) and about
// 21 other instructions. Measured on the card (docs/idea-log-P1.md, section 17): the table reads are 21 to 25 % of
// the kernel at chunks of 2,048 to 8,192 rows. Here a lane loads the table row of the block ONE time (16 bytes; the
// 4 lanes of a weight row load the same row: 8 addresses for each warp load) and takes the 4 values from the
// registers with the PTX instruction prmt.b32 (byte permute: 4 lookups in a table of 8 bytes that is in two
// registers). The instruction count of a block and lane is about 15.
//
// Table (k_make_mag8): for expert e and block scale code c one row of 16 bytes:
//   bytes 0..7:  the low bytes of the BF16 values of the magnitudes 0..7 (stored nibble with sign bit 0)
//   bytes 8..15: the high bytes of the same values
// The values are those of the table of single values of the expert (k_make_scaled_nv4: bf16(inner value x outer
// scale)), entries (c << 4) | 0..7. A stored nibble with the sign bit (8..15) has, in the table of single values,
// the value of its magnitude with the BF16 sign bit changed. The kernel uses this: it changes bit 15 of the value
// when bit 3 of the nibble is set. k_make_mag8 CHECKS this for each entry of each block scale code that the weights
// of the expert use (k_e2_codes makes the list of the codes in use). A table with one entry that does not pass is
// not used by the launch code (the present kernel runs). So each operand register gets the 2 BF16 values that
// k_nvr gives it, and each output value has the bits of k_nvr and of the reference kernel.
//
// Byte permute (generic form of prmt.b32 d, a, b, c): the 8 source bytes are a (bytes 0..3) and b (bytes 4..7);
// byte i of d is the source byte with the number (c >> 4 i) & 7. This kernel gives only selectors with bit 3 = 0.
// The translation unit is compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/fast_gemm_rowsn.cuh"

namespace mxf {

inline constexpr int kMag8RowBytes = 16;                         // one row: 8 low bytes, 8 high bytes
inline constexpr int kMag8Codes = 256;                           // block scale codes
inline constexpr int kMag8ExpertBytes = kMag8Codes * kMag8RowBytes;   // 4 KiB for each expert
inline constexpr int kE2CodeWords = kMag8Codes / 32;             // words of the list of codes in use of one expert
inline constexpr int kE2CodeStrip = 64;                          // scale codes that one thread of k_e2_codes reads

#ifndef MX_EMU
__device__ __forceinline__ uint32_t e2_prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ void e2_or(uint32_t* p, uint32_t v) { atomicOr(p, v); }
#else
// Host meaning of the generic form. A selector with bit 3 gives the sign of the byte in all 8 bits (the kernel
// does not use this).
inline uint32_t e2_prmt(uint32_t a, uint32_t b, uint32_t c) {
    const uint64_t src = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t d = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (c >> (4 * i)) & 15u;
        uint32_t byte = static_cast<uint32_t>(src >> (8 * (s & 7u))) & 0xffu;
        if (s & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
        d |= byte << (8 * i);
    }
    return d;
}
inline void e2_or(uint32_t* p, uint32_t v) { *p |= v; }   // the emulation runs this kernel in one thread
#endif

// The 2 operand registers of one block of 16 K values for one lane. wl, wh: the stored bytes 0..3 and 4..7 of the
// block. ctl: e2_lane_ctl(tid) (the lane has the bytes tid and 4 + tid). row: the table row of the block scale code.
// b0 = (value 2 tid, value 2 tid + 1), b1 = (value 8 + 2 tid, value 9 + 2 tid): the registers of k_nvr.
__host__ __device__ __forceinline__ uint32_t e2_lane_ctl(int tid) {
    const uint32_t t = static_cast<uint32_t>(tid);
    return t | ((t + 4u) << 4) | (t << 8) | ((t + 4u) << 12);
}
// w2: the two stored bytes of the lane in its bits 0..15 (byte tid, then byte 4 + tid: 4 nibbles); the other bits
// are not read.
__device__ __forceinline__ void e2_operands_w2(uint32_t w2, const uint4& row, uint32_t& b0, uint32_t& b1) {
    const uint32_t sel = w2 & 0x7777u;                                    // the magnitude of each nibble
    const uint32_t sg = e2_prmt(0u, 0x80808080u, (w2 >> 1) & 0x7777u);     // byte i: 0x80 when nibble i has the sign bit
    const uint32_t lo = e2_prmt(row.x, row.y, sel);                       // the low bytes of the 4 values
    const uint32_t hi = e2_prmt(row.z, row.w, sel) ^ sg;                  // the high bytes, with the sign
    b0 = e2_prmt(lo, hi, 0x5140u);
    b1 = e2_prmt(lo, hi, 0x7362u);
}
__device__ __forceinline__ void e2_operands(uint32_t wl, uint32_t wh, uint32_t ctl, const uint4& row, uint32_t& b0, uint32_t& b1) {
    e2_operands_w2(e2_prmt(wl, wh, ctl), row, b0, b1);
}

// The block scale codes that the weights of each expert use. sc: [experts, per_expert] codes. used: [experts]
// [kE2CodeWords] words, zero before the launch: bit c of the list of expert e is set when a block of e has the
// code c. Grid: (ceil(per_expert / (256 * kE2CodeStrip)), experts); 256 threads.
__global__ void k_e2_codes(const uint8_t* sc, int64_t per_expert, uint32_t* used) {
    const int64_t first = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * kE2CodeStrip;
    if (first >= per_expert) return;
    const int64_t n = per_expert - first < kE2CodeStrip ? per_expert - first : kE2CodeStrip;
    const uint8_t* p = sc + static_cast<int64_t>(blockIdx.y) * per_expert + first;
    uint32_t m[kE2CodeWords];
    for (int i = 0; i < kE2CodeWords; ++i) m[i] = 0u;
    for (int64_t i = 0; i < n; ++i) m[p[i] >> 5] |= 1u << (p[i] & 31u);
    uint32_t* u = used + static_cast<int64_t>(blockIdx.y) * kE2CodeWords;
    for (int i = 0; i < kE2CodeWords; ++i)
        if (m[i]) e2_or(u + i, m[i]);
}

// Fills the table of one set of expert matrices from its tables of single values nvs ([experts][4096]:
// (scale code << 4) | nibble; k_make_scaled_nv4) and counts in *bad the entries of codes in use (k_e2_codes) whose
// value with the sign bit is not the value of the magnitude with bit 15 changed. Grid: (1, experts); 256 threads:
// thread = block scale code.
__global__ void k_make_mag8(const uint16_t* nvs, const uint32_t* used, uint8_t* out, unsigned* bad) {
    const int e = static_cast<int>(blockIdx.y), code = static_cast<int>(threadIdx.x);
    const uint16_t* row = nvs + static_cast<int64_t>(e) * kDecNibbleEntries + (code << 4);
    uint8_t* o = out + (static_cast<int64_t>(e) * kMag8Codes + code) * kMag8RowBytes;
    unsigned nb = 0;
    for (int m = 0; m < 8; ++m) {
        const uint32_t v = row[m];
        o[m] = static_cast<uint8_t>(v & 0xffu);
        o[8 + m] = static_cast<uint8_t>(v >> 8);
        if (row[8 + m] != (v ^ 0x8000u)) ++nb;
    }
    const bool in_use = ((used[static_cast<int64_t>(e) * kE2CodeWords + (code >> 5)] >> (code & 31)) & 1u) != 0u;
    if (nb && in_use) atomicAdd(bad, nb);
}

struct NvpArgs {
    FastGemmArgs g;       // as Nv16Args::g. g.use_scale must be 0: the outer scale is inside the weight (the table),
                          // the kernel has no output scale statement and does not read GemmTile::scale
    const uint8_t* mag;   // [experts][kMag8Codes][kMag8RowBytes] (k_make_mag8), 16-byte aligned
};

// Grid, block, tiles and the conditions on the data: those of k_nvr<RT, WC, CT, KC, 5> (kernels/fast_gemm_rowsn.cuh).
// K step s: barrier; each thread loads its 16-byte pieces of the activations and stores them to shared memory; each
// lane makes the operand registers of the weights of step s from the stored bytes and scale codes that are in its
// registers (one load of a table row and 7 byte permutes for each block; with the K step of 128 a lane keeps only
// its 2 bytes of each block: 3 byte permutes for each 16-byte piece, then 6 for each block); the stored bytes and scale codes of
// step s + 1 are loaded; barrier; KC / 16 instruction groups, each with, for each row tile, one ldmatrix and CT
// tensor-core instructions.
template <int RT, int WC, int CT, int KC>
__global__ void k_nvp(NvpArgs q, const mx::GemmTile* tiles) {
    using L = NvrLayout<RT, WC, CT, KC, 0>;
    constexpr int NT = L::NT, NC = L::NC, MR = L::MR, RW = L::RW;
    constexpr int CH = KC / 8;      // 16-byte pieces of one staged activation row for each K step
    constexpr int G = KC / 16;      // instruction groups (= NVFP4 blocks of one weight row) for each K step
    constexpr int RP = KC / 32;     // 16-byte pieces of the stored bytes of one weight row for each K step
    constexpr int SP = KC / 64;     // 4-byte pieces of its scale codes
    static_assert(KC == 64 || KC == 128, "k_nvp: K step");
    static_assert(RT >= 1 && RT <= 8 && L::words * 4 <= 48 * 1024, "k_nvp: tile");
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
    const uint16_t* srcA[NA];
    unsigned offA[NA];
    bool okA[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) {
        const int x = static_cast<int>(threadIdx.x) + i * NT, lr = x / CH, c = x % CH;
        okA[i] = x < MR * CH && lr < rows16;
        srcA[i] = okA[i] ? sRow[lr] + c * 8 : p.A;
        offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
    }
    // The weight row of this lane in each column tile of its warp (a column after the last one: the last one; its
    // results are not written).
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
    const uint32_t ctl = e2_lane_ctl(tid);
    const int steps = p.K / KC;
    const bool full = nrt == RT && nct == CT;
    // PACK (the K step of 128): a lane keeps only its 2 bytes of each block (one register for each 16-byte piece in
    // place of 4), so that the kernel has 128 registers or less (2 CTAs for each SM). The same bytes reach
    // e2_operands.
    constexpr bool kPack = KC == 128;
    uint4 rw[kPack ? 1 : CT][kPack ? 1 : RP];
    uint32_t rc[kPack ? CT : 1][kPack ? RP : 1];
    uint32_t sc[CT][SP];
    (void)rw;
    (void)rc;
    // Loads the stored bytes and the scale codes of K step s of the weight rows of this lane.
    auto load_raw = [&](int s) {
        const int k0 = s * KC;
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
#pragma unroll
                for (int j = 0; j < RP; ++j) {
                    const uint4 v = ld16(wraw[ct] + k0 / 2 + 16 * j);
                    if constexpr (kPack) rc[ct][j] = e2_prmt(e2_prmt(v.x, v.y, ctl), e2_prmt(v.z, v.w, ctl), 0x5410u);
                    else rw[ct][j] = v;
                }
#pragma unroll
                for (int j = 0; j < SP; ++j) sc[ct][j] = *reinterpret_cast<const uint32_t*>(wsc[ct] + k0 / 16 + 4 * j);
            }
        }
    };
    load_raw(0);
    for (int s = 0; s < steps; ++s) {
        const int k0 = s * KC;
        __syncthreads();   // all warps are after the instructions of step s - 1
        {
            uint4 ra[NA];
#pragma unroll
            for (int i = 0; i < NA; ++i)
                if (okA[i]) ra[i] = ld16(srcA[i] + k0);
#pragma unroll
            for (int i = 0; i < NA; ++i)
                if (okA[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(smem) + offA[i]) = ra[i];
        }
        // The operand registers of the weights of this step.
        uint32_t b[CT][G][2];
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct < nct) {
#pragma unroll
                for (int kg = 0; kg < G; ++kg) {
                    const uint32_t code = (sc[ct][kg / 4] >> (8 * (kg & 3))) & 0xffu;
                    const uint4 row = ld16(T8 + (code << 4));
                    if constexpr (kPack) {
                        e2_operands_w2(rc[ct][kg / 2] >> (16 * (kg & 1)), row, b[ct][kg][0], b[ct][kg][1]);
                    } else {
                        const uint4 v = rw[ct][kg / 2];
                        const uint32_t wl = (kg & 1) ? v.z : v.x, wh = (kg & 1) ? v.w : v.y;   // bytes 0..3 and 4..7 of the block
                        e2_operands(wl, wh, ctl, row, b[ct][kg][0], b[ct][kg][1]);
                    }
                }
            }
        }
        // The bytes of the next step come while this step computes.
        if (s + 1 < steps) load_raw(s + 1);
        __syncthreads();
        if (nct > 0) {
            if (full) nvr_groups<RT, CT, G, true, 0, true>(acc, b, smem, sb, la, RW, lane, nrt, nct);
            else nvr_groups<RT, CT, G, false, 0, true>(acc, b, smem, sb, la, RW, lane, nrt, nct);
        }
    }
    if (nct <= 0) return;
    // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8 of each row tile. The
    // value statements are those of the reference tile (gemm_tile) and of k_nvr for a call with no output scale.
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
