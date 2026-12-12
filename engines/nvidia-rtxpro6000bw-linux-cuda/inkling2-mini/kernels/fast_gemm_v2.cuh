// Fast GEMM kernel, version 2 (node P1): the same three formats as kernels/fast_kernels.cuh (dense BF16, grouped
// NVFP4, grouped MXFP8), with another data path to the same tensor-core instructions:
//   - asynchronous copies (cp.async) from device memory to a ring of ST shared-memory stages, issued ST - 1
//     K steps before their use, so that a warp does not wait for a load inside a K step;
//   - one ldmatrix instruction gives the 4 operand registers of an activation tile, or the operand registers of
//     two weight tiles (in place of 6 shared loads per instruction group and tile pair);
//   - larger warp tiles (RT x CT instruction tiles per warp), so that there are fewer operand loads for each
//     tensor-core instruction;
//   - NVFP4 and MXFP8 weights: the stored bytes go to shared memory with cp.async and are decoded there with
//     one table read per byte. The tables hold the result of the reference expressions for each (scale, byte)
//     pair and are made on the device by k_make_dec_tables.
//
// Quality rule (CONTRACT.md): each output value has the bits of the reference kernel. The argument is that of
// kernels/fast_kernels.cuh (points 1 to 4 there). What is new, and why it changes no bit:
//   a. cp.async copies bytes. ldmatrix copies BF16 pairs to registers. The pair that reaches each operand
//      register of each lane is the pair of the reference kernel:
//        a0 = A[row g][k0 + 2 tid ..], a1 = A[row g + 8][same], a2 = A[row g][k0 + 8 + 2 tid ..], a3 = A[row g + 8][same]
//        b0 = W[n0 + g][k0 + 2 tid ..], b1 = W[n0 + g][k0 + 8 + 2 tid ..]
//      (lane = 4 g + tid). The host emulation test checks this map against the reference kernel.
//   b. The instruction is mxk::mma_bf16 (the one definition), one per group of 16 k, groups in ascending k, for
//      each output value. The tile of an output value and its neighbours are different: hypothesis H1.
//   c. Decode: table[(scale << 8) | byte] holds f32_to_bf16(nvfp4_inner(byte, 0 | 1, scale)) or
//      f32_to_bf16(mxfp8_value(byte, scale)), computed on the device with the functions of the reference
//      dequantisation kernels, for all 65,536 pairs. A table read gives the value that the function gives.
//   d. Scale statement and rounding of the output: the statements of the reference tile.
//   e. NVFP4 with the outer scale inside the weight (weight definitions hf and bf16 of the reference path): the
//      table of expert e holds f32_to_bf16(nvfp4_inner(nibble, 0, scale) * outer[e]) for each (scale, nibble),
//      computed on the device with the expression of k_dequant_nvfp4_scaled. The value of a nibble does not
//      depend on its place in the byte. The output scale statement does not run (use_scale = 0), as in the
//      reference call for these definitions.
// The translation unit is compiled with -fmad=false.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "kernels/fast_kernels.cuh"
#include "kernels/ref_kernels.cuh"

namespace mxf {

inline constexpr int kDecTableEntries = 65536;   // (scale << 8) | byte
inline constexpr int kDecNibbleEntries = 4096;   // (scale << 4) | nibble

// Fills the decode tables. One thread per entry. nv: BF16 pair of the two values of one NVFP4 byte (low nibble
// in the low half). m8: BF16 value of one MXFP8 byte. The expressions are those of stage_nvfp4 and stage_mxfp8
// (kernels/fast_kernels.cuh) and of k_dequant_nvfp4 and k_dequant_mxfp8.
// nv4: BF16 value of one NVFP4 value, [(scale << 4) | nibble], 4,096 entries (8 KiB): the first 4,096 threads.
__global__ void k_make_dec_tables(uint32_t* nv, uint16_t* m8, uint16_t* nv4) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<uint32_t>(kDecTableEntries)) return;
    const uint8_t scale = static_cast<uint8_t>(i >> 8), byte = static_cast<uint8_t>(i & 0xffu);
    const uint32_t lo = mx::f32_to_bf16(mx::nvfp4_inner(byte, 0, scale));
    const uint32_t hi = mx::f32_to_bf16(mx::nvfp4_inner(byte, 1, scale));
    nv[i] = lo | (hi << 16);
    m8[i] = mx::f32_to_bf16(mx::mxfp8_value(byte, scale));
    if (i < static_cast<uint32_t>(kDecNibbleEntries))
        nv4[i] = mx::f32_to_bf16(mx::nvfp4_inner(static_cast<uint8_t>(i & 15u), 0, static_cast<uint8_t>(i >> 4)));
}

// Fills the NVFP4 value tables of one set of expert matrices for a weight definition that has the outer scale
// inside the weight: out[e * 4096 + ((scale << 4) | nibble)] = bf16(inner value * outer[e]). The expression is
// that of k_dequant_nvfp4_scaled (one FP32 product of the exact inner value and the scale, one rounding).
// Grid: (4096 / 256, experts); 256 threads.
__global__ void k_make_scaled_nv4(const float* outer, uint16_t* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<uint32_t>(kDecNibbleEntries)) return;
    const float os = outer[blockIdx.y];
    out[static_cast<int64_t>(blockIdx.y) * kDecNibbleEntries + i] =
        mx::f32_to_bf16(mx::nvfp4_inner(static_cast<uint8_t>(i & 15u), 0, static_cast<uint8_t>(i >> 4)) * os);
}

struct Gemm2Args {
    FastGemmArgs g;
    const uint32_t* dec_nv;    // [65536] or nullptr (dense)
    const uint16_t* dec_m8;    // [65536] or nullptr (dense)
    const uint16_t* dec_nv4;   // [4096] or nullptr (dense)
    // NVFP4 with the outer scale inside the weight: [experts][4096] (k_make_scaled_nv4), the table of expert e
    // is used for the tiles of expert e and g.use_scale is 0. nullptr: dec_nv4 for all experts. The variants
    // without OPT bit 1 do not read it (the launch code does not start them with this table).
    const uint16_t* dec_nvs = nullptr;
    // NVFP4 variants with the table of byte pairs (no OPT bit 1) and the outer scale inside the weight: dec_nv is
    // then the pair tables of the experts (k_make_scaled_pairs in kernels/fast_gemm_rows16.cuh) and nv_bias is
    // [experts]: entry nv_bias[e] + ((scale << 8) | byte) is the pair. nullptr: dec_nv is one table [65536].
    const int32_t* nv_bias = nullptr;
};

// Stages of the ring of the stored (NVFP4, MXFP8) weight bytes: bits 4..7 of OPT, or ST when they are 0.
inline constexpr int gemm2_raw_stages(int ST, int OPT) { return ((OPT >> 4) & 15) != 0 ? ((OPT >> 4) & 15) : ST; }

// The copy ring of k_gemm2 keeps ONE 4-byte word of block scales for each weight row and K step (the word at
// scale index (k0 / SB) & ~3; the decode takes byte si & 3 of it). This is correct only when one K step has at
// most 4 block scales: KC / SB <= 4 (SB = 16 values for NVFP4, 32 for MXFP8). NVFP4 with a K step of 128 has 8:
// the ring would decode the second half of each step with the scales of the first half (review R1, finding N1).
// The variants with plain loads (OPT bit 3) read each scale byte directly and have no such limit.
__host__ __device__ inline constexpr bool gemm2_ring_scales_ok(int FMT, int KC, int OPT) {
    return FMT == kFmtBf16 || (OPT & 8) != 0 || KC / (FMT == kFmtNvfp4 ? 16 : 32) <= 4;
}

// Shared-memory layout of k_gemm2 (one dynamic buffer; offsets and sizes in 32-bit words).
// ST: stages of the activations (and of dense weights). STR: stages of the stored weight bytes and scales.
template <int FMT, int WR, int WC, int RT, int CT, int KC, int ST, int STR>
struct Gemm2Layout {
    static constexpr int MR = 16 * RT * WR;          // rows of the CTA tile
    static constexpr int NC = 8 * CT * WC;           // columns of the CTA tile
    static constexpr int NT = 32 * WR * WC;          // threads of the CTA
    static constexpr int RW = KC / 2 + 4;            // words between staged BF16 rows: 16 bytes more than the
                                                     // data, so that the 8 rows of one ldmatrix matrix are in
                                                     // different banks
    static constexpr bool kDense = FMT == kFmtBf16;
    static constexpr int STW = kDense ? ST : 1;      // BF16 stages of the weights (decoded weights: one stage)
    static constexpr int RB = FMT == kFmtNvfp4 ? KC / 2 : KC;   // stored weight bytes of one row per K step
    static constexpr int RCH = RB / 16;              // 16-byte pieces of them
    static constexpr int oA = 0;
    static constexpr int oW = oA + ST * MR * RW;
    static constexpr int oRaw = oW + STW * NC * RW;
    static constexpr int oSc = oRaw + (kDense ? 0 : STR * NC * RCH * 4);
    static constexpr int oRow = (oSc + (kDense ? 0 : STR * NC) + 3) & ~3;   // 16-byte aligned
    static constexpr int words = oRow + MR * 2;      // one 8-byte pointer per activation row
    static constexpr int bytes = words * 4;
};

// ---------------------------------------------------------------------------------------------------------------
// The four instructions that this kernel adds. With MX_EMU (host emulation test) they are host functions with
// the meaning of the instruction.
#ifndef MX_EMU
// Asynchronous copy of 16 bytes from device memory to shared memory. Both addresses are 16-byte aligned.
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
// The same for 4 bytes (4-byte aligned).
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
// Waits until at most N of the newest groups are not complete.
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
// ldmatrix, 4 matrices of 8 x 8 BF16 values. Lane 8 i + j gives the address of row j (16 bytes) of matrix i.
// A lane gets in r[i] the pair (elements 2 (lane % 4) and 2 (lane % 4) + 1) of row lane / 4 of matrix i.
// addr(l): the address that lane l gives.
template <class AddrOfLane>
__device__ __forceinline__ void ldmatrix4(uint32_t* r, int lane, AddrOfLane&& addr) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(addr(lane)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
// The same instructions with the shared-memory address as (sb + byte offset); sb = smem_base(buffer). The
// kernel then keeps offsets in registers and adds a constant in each K step.
__device__ __forceinline__ unsigned smem_base(const void* smem) { return static_cast<unsigned>(__cvta_generic_to_shared(smem)); }
__device__ __forceinline__ void cp_async16_at(uint32_t*, unsigned sb, unsigned off, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sb + off), "l"(src));
}
__device__ __forceinline__ void cp_async4_at(uint32_t*, unsigned sb, unsigned off, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sb + off), "l"(src));
}
// own: the offset that this lane gives (= off(lane)). off(l): the offset that lane l gives (used by the
// emulation only).
template <class OffOfLane>
__device__ __forceinline__ void ldmatrix4_at(uint32_t* r, const uint32_t*, unsigned sb, unsigned own, int, OffOfLane&&) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sb + own));
}
#else
inline unsigned smem_base(const void*) { return 0; }
inline void cp_async16_at(uint32_t* smem, unsigned, unsigned off, const void* src) { std::memcpy(reinterpret_cast<char*>(smem) + off, src, 16); }
inline void cp_async4_at(uint32_t* smem, unsigned, unsigned off, const void* src) { std::memcpy(reinterpret_cast<char*>(smem) + off, src, 4); }
template <class OffOfLane>
inline void ldmatrix4_at(uint32_t* r, const uint32_t* smem, unsigned, unsigned own, int lane, OffOfLane&& off) {
    if (off(lane) != own) throw std::logic_error("ldmatrix4_at: the offset of the own lane is not off(lane)");
    for (int i = 0; i < 4; ++i) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(smem) + off(8 * i + lane / 4));
        r[i] = row[lane % 4];
    }
}
inline void cp_async16(void* smem_dst, const void* src) { std::memcpy(smem_dst, src, 16); }
inline void cp_async4(void* smem_dst, const void* src) { std::memcpy(smem_dst, src, 4); }
inline void cp_async_commit() {}
template <int N>
inline void cp_async_wait() {}
template <class AddrOfLane>
inline void ldmatrix4(uint32_t* r, int lane, AddrOfLane&& addr) {
    for (int i = 0; i < 4; ++i) {
        const uint32_t* row = addr(8 * i + lane / 4);
        r[i] = row[lane % 4];
    }
}
#endif

// One instruction group (16 values of k) of one warp: RT + CT / 2 ldmatrix instructions, RT x CT tensor-core
// instructions. Ab: word of this k in the first staged activation row of the warp. Wb: the same for the weights.
// RW: words between staged rows. FULL: all tiles of the warp are used. Else tiles rt >= nrt and ct >= nct are
// left out.
template <int RT, int CT, bool FULL, int ABL>
__device__ __forceinline__ void mma_group2(float (*acc)[CT][4], const uint32_t* Ab, const uint32_t* Wb, int RW, int lane, int nrt, int nct) {
    uint32_t a[RT][4], b[CT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        if (FULL || rt < nrt) {
            // Matrices: rows 0..7 at k, rows 8..15 at k, rows 0..7 at k + 8, rows 8..15 at k + 8.
            ldmatrix4(a[rt], lane, [&](int l) { return Ab + (rt * 16 + (l & 15)) * RW + (l >> 4) * 4; });
        }
    }
#pragma unroll
    for (int c2 = 0; c2 < CT / 2; ++c2) {
        if (FULL || 2 * c2 < nct) {
            // Matrices: weight rows 0..7 at k, the same rows at k + 8, weight rows 8..15 at k, the same at k + 8.
            uint32_t t[4];
            ldmatrix4(t, lane, [&](int l) { return Wb + (c2 * 16 + (l & 7) + 8 * (l >> 4)) * RW + ((l >> 3) & 1) * 4; });
            b[2 * c2][0] = t[0];
            b[2 * c2][1] = t[1];
            b[2 * c2 + 1][0] = t[2];
            b[2 * c2 + 1][1] = t[3];
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (FULL || (rt < nrt && ct < nct)) {
                if constexpr ((ABL & 4) == 0) {
                    mxk::mma_bf16(acc[rt][ct], a[rt][0], a[rt][1], a[rt][2], a[rt][3], b[ct][0], b[ct][1]);
                } else {
                    acc[rt][ct][0] += static_cast<float>((a[rt][0] ^ a[rt][1] ^ a[rt][2] ^ a[rt][3] ^ b[ct][0] ^ b[ct][1]) & 1u);
                }
            }
        }
    }
}

// Byte offset, from the first staged row of a tile pair at one k, of the 16 bytes that lane l gives to ldmatrix.
// Activations: rows 0..7 at k, rows 8..15 at k, rows 0..7 at k + 8, rows 8..15 at k + 8 (lanes 0..7, 8..15, ...).
__device__ __forceinline__ unsigned lane_off_a(int l, int RW) { return static_cast<unsigned>(((l & 15) * RW + (l >> 4) * 4) * 4); }
// Weights: rows 0..7 at k, the same rows at k + 8, rows 8..15 at k, the same rows at k + 8.
__device__ __forceinline__ unsigned lane_off_w(int l, int RW) { return static_cast<unsigned>((((l & 7) + 8 * (l >> 4)) * RW + ((l >> 3) & 1) * 4) * 4); }

// mma_group2 with shared-memory offsets (OPT bit 2): a_off, w_off: byte offset in the buffer `smem` of this k in
// the first staged activation row and weight row of the warp; la = lane_off_a(lane, RW), lw = lane_off_w(lane, RW)
// (computed one time by the kernel). The operand registers are those of mma_group2.
template <int RT, int CT, bool FULL, int ABL>
__device__ __forceinline__ void mma_group2h(float (*acc)[CT][4], const uint32_t* smem, unsigned sb, unsigned a_off, unsigned w_off, unsigned la,
                                            unsigned lw, int RW, int lane, int nrt, int nct) {
    uint32_t a[RT][4], b[CT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        if (FULL || rt < nrt) {
            const unsigned base = a_off + static_cast<unsigned>(rt * 16 * RW * 4);
            ldmatrix4_at(a[rt], smem, sb, base + la, lane, [&](int l) { return base + lane_off_a(l, RW); });
        }
    }
#pragma unroll
    for (int c2 = 0; c2 < CT / 2; ++c2) {
        if (FULL || 2 * c2 < nct) {
            const unsigned base = w_off + static_cast<unsigned>(c2 * 16 * RW * 4);
            uint32_t t[4];
            ldmatrix4_at(t, smem, sb, base + lw, lane, [&](int l) { return base + lane_off_w(l, RW); });
            b[2 * c2][0] = t[0];
            b[2 * c2][1] = t[1];
            b[2 * c2 + 1][0] = t[2];
            b[2 * c2 + 1][1] = t[3];
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            if (FULL || (rt < nrt && ct < nct)) {
                if constexpr ((ABL & 4) == 0) {
                    mxk::mma_bf16(acc[rt][ct], a[rt][0], a[rt][1], a[rt][2], a[rt][3], b[ct][0], b[ct][1]);
                } else {
                    acc[rt][ct][0] += static_cast<float>((a[rt][0] ^ a[rt][1] ^ a[rt][2] ^ a[rt][3] ^ b[ct][0] ^ b[ct][1]) & 1u);
                }
            }
        }
    }
}

// Grid: (ceil(N / NC), number of row tiles). Block: 32 * WR * WC threads.
// tiles == nullptr: dense form; row tile y holds the rows y * MR .. of the M rows; weights q.g.W.
// tiles != nullptr: grouped form; tile y holds tiles[y].rows rows (1..MR) from tiles[y].row0 with the weights of
//                   expert tiles[y].slot and the scale tiles[y].scale.
// CT is even. KC is 32, 64 or 128 and K is a multiple of KC (the launch code makes sure of this). ST >= 2 is
// the number of stages of the ring. NVFP4 with the ring: KC is 32 or 64 (gemm2_ring_scales_ok; a static_assert
// refuses the other sets of template arguments).
// Conditions on the data (host: mx::fast2_ok): those of the version 1 kernel; for NVFP4 and MXFP8 also: the
// scale array is 4-byte aligned and one scale row has a multiple of 4 bytes.
// OPT: ideas that can be compared in one build. Bit 0 (1): the output is written as pairs of values (one
// store for two BF16 values, same bytes). Bit 1 (2): NVFP4 decode with the table of 4,096 values (one read per
// value) in place of the table of 65,536 pairs (one read per byte). Bit 2 (4): each thread computes the
// addresses of its copies, decode blocks and ldmatrix rows one time before the K loop (same copies, same
// operands; fewer instructions in each K step). Bit 3 (8), with bit 2 and ST = 1: no cp.async ring; in each
// K step a thread loads its pieces to registers with plain loads and stores them to the one stage (NVFP4, MXFP8:
// it loads the stored bytes of its decode blocks and decodes from the registers); two barriers for each K step.
// Bits 4..7: stages of the stored weight bytes when not ST (gemm2_raw_stages). Bit 8 (256): each decoded block
// of 16 values goes to shared memory in two 16-byte stores in place of 8 stores of 4 bytes.
// ABL: 0 in the product. Ablation variants of the benchmark (the output is then not valid): bit 0 (1): no
// table read in the decode; bit 1 (2): no copy from device memory after the first ST - 1 stages; bit 2 (4): no
// tensor-core instruction; bit 3 (8): no output; bit 4 (16): no decode at all; bit 5 (32, with OPT bit 2 and the
// copy ring): each copy reads the bytes of K step 0 again (the same copy instructions, but the bytes come from
// the caches near the SM: the difference to the full kernel is the transport of new bytes from L2 or device memory).
// The launch gives Gemm2Layout<...>::bytes of dynamic shared memory.
// Pipeline of K step s: wait for its copies; barrier; issue the copies of later steps into the stages that
// step s - 1 used; (NVFP4, MXFP8: decode the stored bytes of step s into the one BF16 weight tile; barrier;)
// KC / 16 instruction groups.
template <int FMT, int WR, int WC, int RT, int CT, int KC, int ST, int OPT = 0, int ABL = 0>
__global__ void k_gemm2(Gemm2Args q, const mx::GemmTile* tiles) {
    constexpr int STR = ((OPT >> 4) & 15) != 0 ? ((OPT >> 4) & 15) : ST;   // = gemm2_raw_stages(ST, OPT) (a host function)
    using L = Gemm2Layout<FMT, WR, WC, RT, CT, KC, ST, STR>;
    constexpr int STM = (L::kDense || ST < STR) ? ST : STR;   // the smaller number of stages
    constexpr int STX = (L::kDense || ST > STR) ? ST : STR;   // the larger number of stages
    constexpr int MR = L::MR, NC = L::NC, NT = L::NT, RW = L::RW, RB = L::RB, RCH = L::RCH;
    constexpr int CH = KC / 8;                // 16-byte pieces of one staged BF16 row per K step
    constexpr bool kDense = L::kDense;
    constexpr int SB = FMT == kFmtNvfp4 ? 16 : 32;       // values per block scale
    static_assert(CT % 2 == 0 && (KC == 32 || KC == 64 || KC == 128), "k_gemm2: template arguments");
    static_assert((OPT & 8) != 0 ? (ST == 1 && STR == 1 && (OPT & 4) != 0) : (ST >= 2 && STR >= 2), "k_gemm2: stages");
    static_assert(gemm2_ring_scales_ok(FMT, KC, OPT), "k_gemm2: the copy ring holds 4 block scales for each K step (NVFP4: K step 64 or less)");
#ifdef MX_EMU
    static __align__(16) uint32_t smem[L::words];
#else
    extern __shared__ __align__(16) uint32_t smem[];
#endif
    uint32_t* const sA = smem + L::oA;
    uint32_t* const sW = smem + L::oW;
    uint32_t* const sRaw = smem + L::oRaw;
    uint32_t* const sSc = smem + L::oSc;
    const uint16_t** const sRow = reinterpret_cast<const uint16_t**>(smem + L::oRow);

    const FastGemmArgs& p = q.g;
    const int n0 = blockIdx.x * NC;
    int row0, rows, expert = 0;
    float scale = 1.0f;
    if (tiles) {
        const mx::GemmTile t = tiles[blockIdx.y];
        if (t.rows <= 0) return;   // G1 hook: a tile with no rows (the fixed tile list of a round) has no work; each thread of the CTA returns
        row0 = t.row0;
        rows = t.rows;
        expert = t.slot;
        scale = t.scale;
    } else {
        row0 = blockIdx.y * MR;
        rows = p.M - row0 < MR ? p.M - row0 : MR;
    }
    // The table of single NVFP4 values of this CTA: one table for all experts, or the table of its expert.
    const uint16_t* const nv4 = q.dec_nvs ? q.dec_nvs + static_cast<int64_t>(expert) * kDecNibbleEntries : q.dec_nv4;
    (void)nv4;
    const uint32_t* const nvp = (FMT == kFmtNvfp4 && q.nv_bias) ? q.dec_nv + q.nv_bias[expert] : q.dec_nv;
    (void)nvp;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int rows16 = (rows + 15) & ~15, ncols8 = (ncols + 7) & ~7;   // rows and columns of the tiles in use
    const int64_t wrow0 = static_cast<int64_t>(expert) * p.N + n0;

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
        const int64_t arow = p.rowidx ? p.rowidx[row0 + lr] : row0 + lr;
        sRow[r] = p.A + arow * p.a_stride;
    }
    __syncthreads();

    float acc[RT][CT][4];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) acc[rt][ct][0] = acc[rt][ct][1] = acc[rt][ct][2] = acc[rt][ct][3] = 0.0f;

    const int steps = p.K / KC;
    // OPT bit 2: the copies, decode blocks and ldmatrix rows of this thread (the same for each K step).
    constexpr bool kHoist = (OPT & 4) != 0;
    constexpr int NA = (MR * CH + NT - 1) / NT;                                          // activation pieces per thread
    constexpr int NWP = ((kDense ? NC * CH : NC * RCH) + NT - 1) / NT;                    // weight pieces per thread
    constexpr int NB = (NC * (KC / 16) + NT - 1) / NT;                                   // decode blocks per thread
    const unsigned sb = smem_base(smem);
    const unsigned la = lane_off_a(lane, RW), lw = lane_off_w(lane, RW);
    const uint16_t* srcA[NA];
    const uint8_t* srcW[NWP];
    const uint8_t* srcS = p.S;
    unsigned offA[NA], offW[NWP], rawB[NB], dstB[NB], scB[NB], kbB[NB];
    bool okA[NA], okW[NWP], okB[NB], okS = false;
    if constexpr (kHoist) {
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int t = static_cast<int>(threadIdx.x) + i * NT, lr = t / CH, c = t % CH;
            okA[i] = t < MR * CH && lr < rows16;
            srcA[i] = okA[i] ? sRow[lr] + c * 8 : p.A;
            offA[i] = static_cast<unsigned>((lr * RW + c * 4) * 4);
        }
#pragma unroll
        for (int i = 0; i < NWP; ++i) {
            const int t = static_cast<int>(threadIdx.x) + i * NT;
            if constexpr (kDense) {
                const int ln = t / CH, c = t % CH;
                okW[i] = t < NC * CH && ln < ncols8;
                const int64_t wrow = wrow0 + (ln < ncols ? ln : ncols - 1);
                srcW[i] = reinterpret_cast<const uint8_t*>(static_cast<const uint16_t*>(p.W) + wrow * p.K + c * 8);
                offW[i] = static_cast<unsigned>((ln * RW + c * 4) * 4);
            } else {
                const int ln = t / RCH, c = t % RCH;
                okW[i] = t < NC * RCH && ln < ncols8;
                const int64_t wrow = wrow0 + (ln < ncols ? ln : ncols - 1);
                srcW[i] = static_cast<const uint8_t*>(p.W) + wrow * (static_cast<int64_t>(p.K) * RB / KC) + c * 16;
                offW[i] = static_cast<unsigned>((ln * RCH + c) * 16);
            }
        }
        if constexpr (!kDense) {
            const int ln = static_cast<int>(threadIdx.x);
            okS = ln < NC && ln < ncols8;
            srcS = p.S + (wrow0 + (ln < ncols ? ln : ncols - 1)) * (p.K / SB);
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int t = static_cast<int>(threadIdx.x) + i * NT, lnb = t / (KC / 16), kb = t % (KC / 16);
                okB[i] = t < NC * (KC / 16) && lnb < ncols8;
                rawB[i] = static_cast<unsigned>(lnb * RCH * 4 + kb * (FMT == kFmtNvfp4 ? 2 : 4));   // words in one stage
                dstB[i] = static_cast<unsigned>(lnb * RW + kb * 8);                                 // words in sW
                scB[i] = static_cast<unsigned>(lnb);
                kbB[i] = static_cast<unsigned>(kb);
            }
        }
    }
    // Decodes one block of 16 stored values (raw: 8 bytes NVFP4, 16 bytes MXFP8) with the block scale code sc.
    auto decode_block = [&](const uint32_t* raw, uint32_t sc, uint32_t* dst_mem) {
        // OPT bit 8: the 8 words of the block go to shared memory in two 16-byte stores (the same bytes).
        uint32_t o[8];
        uint32_t* const dst = (OPT & 256) != 0 ? o : dst_mem;
        if constexpr (FMT == kFmtNvfp4) {
            const uint32_t* tab = nvp + (sc << 8);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t w = raw[i];
                if constexpr ((ABL & 1) == 0 && (OPT & 2) != 0) {
                    const uint16_t* t4 = nv4 + (sc << 4);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst[4 * i + j] = static_cast<uint32_t>(t4[(w >> (8 * j)) & 15u]) | (static_cast<uint32_t>(t4[(w >> (8 * j + 4)) & 15u]) << 16);
                } else if constexpr ((ABL & 1) == 0) {
                    dst[4 * i + 0] = tab[w & 0xffu];
                    dst[4 * i + 1] = tab[(w >> 8) & 0xffu];
                    dst[4 * i + 2] = tab[(w >> 16) & 0xffu];
                    dst[4 * i + 3] = tab[w >> 24];
                } else {
                    dst[4 * i + 0] = (w & 0xffu) ^ sc;
                    dst[4 * i + 1] = ((w >> 8) & 0xffu) ^ sc;
                    dst[4 * i + 2] = ((w >> 16) & 0xffu) ^ sc;
                    dst[4 * i + 3] = (w >> 24) ^ sc;
                }
            }
        } else if constexpr (FMT == kFmtMxfp8) {
            const uint16_t* tab = q.dec_m8 + (sc << 8);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t w = raw[i];
                if constexpr ((ABL & 1) == 0) {
                    dst[2 * i + 0] = static_cast<uint32_t>(tab[w & 0xffu]) | (static_cast<uint32_t>(tab[(w >> 8) & 0xffu]) << 16);
                    dst[2 * i + 1] = static_cast<uint32_t>(tab[(w >> 16) & 0xffu]) | (static_cast<uint32_t>(tab[w >> 24]) << 16);
                } else {
                    dst[2 * i + 0] = (w & 0xffffu) ^ sc;
                    dst[2 * i + 1] = (w >> 16) ^ sc;
                }
            }
        }
        if constexpr ((OPT & 256) != 0 && FMT != kFmtBf16) {
            reinterpret_cast<uint4*>(dst_mem)[0] = uint4{o[0], o[1], o[2], o[3]};
            reinterpret_cast<uint4*>(dst_mem)[1] = uint4{o[4], o[5], o[6], o[7]};
        }
    };
    // Issues the copies of one step of the pipeline: the activations (and dense weights) of K step v + ST - 1
    // into stage (v + ST - 1) % ST, and the stored weight bytes and scales of K step v + STR - 1 into stage
    // (v + STR - 1) % STR. Then it closes the copy group of the step (also when there was no copy).
    auto issue = [&](int v) {
        const int sa = v + ST - 1;
        if constexpr (kHoist) {
            if (sa >= 0 && sa < steps && (!(ABL & 2) || sa < ST - 1)) {
                const int k0 = (ABL & 32) ? 0 : sa * KC, slot = sa % ST;
                const unsigned baseA = static_cast<unsigned>((L::oA + slot * MR * RW) * 4);
#pragma unroll
                for (int i = 0; i < NA; ++i)
                    if (okA[i]) cp_async16_at(smem, sb, baseA + offA[i], srcA[i] + k0);
                if constexpr (kDense) {
                    const unsigned baseW = static_cast<unsigned>((L::oW + slot * NC * RW) * 4);
#pragma unroll
                    for (int i = 0; i < NWP; ++i)
                        if (okW[i]) cp_async16_at(smem, sb, baseW + offW[i], srcW[i] + 2 * k0);
                }
            }
            if constexpr (!kDense) {
                const int sr = v + STR - 1;
                if (sr >= 0 && sr < steps && (!(ABL & 2) || sr < STR - 1)) {
                    const int k0 = (ABL & 32) ? 0 : sr * KC, slot = sr % STR;
                    const unsigned baseR = static_cast<unsigned>((L::oRaw + slot * NC * RCH * 4) * 4);
#pragma unroll
                    for (int i = 0; i < NWP; ++i)
                        if (okW[i]) cp_async16_at(smem, sb, baseR + offW[i], srcW[i] + k0 * RB / KC);
                    if (okS) cp_async4_at(smem, sb, static_cast<unsigned>((L::oSc + slot * NC) * 4) + 4u * threadIdx.x, srcS + ((k0 / SB) & ~3));
                }
            }
            cp_async_commit();
            return;
        }
        if (sa >= 0 && sa < steps && (!(ABL & 2) || sa < ST - 1)) {
            const int k0 = sa * KC, slot = sa % ST;
            for (int t = threadIdx.x; t < MR * CH; t += NT) {
                const int lr = t / CH, c = t % CH;
                if (lr < rows16) cp_async16(sA + (slot * MR + lr) * RW + c * 4, sRow[lr] + k0 + c * 8);
            }
            if constexpr (kDense) {
                for (int t = threadIdx.x; t < NC * CH; t += NT) {
                    const int ln = t / CH, c = t % CH;
                    if (ln < ncols8) {
                        const int64_t wrow = wrow0 + (ln < ncols ? ln : ncols - 1);
                        cp_async16(sW + (slot * NC + ln) * RW + c * 4, static_cast<const uint16_t*>(p.W) + wrow * p.K + k0 + c * 8);
                    }
                }
            }
        }
        if constexpr (!kDense) {
            const int sr = v + STR - 1;
            if (sr >= 0 && sr < steps && (!(ABL & 2) || sr < STR - 1)) {
                const int k0 = sr * KC, slot = sr % STR;
                for (int t = threadIdx.x; t < NC * RCH; t += NT) {
                    const int ln = t / RCH, c = t % RCH;
                    if (ln < ncols8) {
                        const int64_t wrow = wrow0 + (ln < ncols ? ln : ncols - 1);
                        cp_async16(sRaw + ((slot * NC + ln) * RCH + c) * 4,
                                   static_cast<const uint8_t*>(p.W) + wrow * (static_cast<int64_t>(p.K) * RB / KC) + static_cast<int64_t>(k0) * RB / KC + c * 16);
                    }
                }
                for (int ln = threadIdx.x; ln < NC; ln += NT) {
                    if (ln < ncols8) {
                        const int64_t wrow = wrow0 + (ln < ncols ? ln : ncols - 1);
                        cp_async4(sSc + slot * NC + ln, p.S + wrow * (p.K / SB) + ((k0 / SB) & ~3));
                    }
                }
            }
        }
        cp_async_commit();
    };

    if constexpr ((OPT & 8) != 0) {
        // Plain loads, one stage. K step s: barrier (all warps are after the instructions of step s - 1); each
        // thread loads its pieces of step s, then stores them (and decodes its blocks); barrier; instructions.
        const uint8_t* srcB[NB];    // stored bytes of the decode blocks of this thread at k = 0
        const uint8_t* srcSB[NB];   // their block scales at k = 0
        if constexpr (!kDense) {
#pragma unroll
            for (int i = 0; i < NB; ++i) {
                const int t = static_cast<int>(threadIdx.x) + i * NT, lnb = t / (KC / 16), kb = t % (KC / 16);
                const int64_t wrow = wrow0 + (lnb < ncols ? lnb : ncols - 1);
                srcB[i] = static_cast<const uint8_t*>(p.W) + wrow * (static_cast<int64_t>(p.K) * RB / KC) + kb * (RB * 16 / KC);
                srcSB[i] = p.S + wrow * (p.K / SB) + kb * 16 / SB;
            }
        }
        for (int s = 0; s < steps; ++s) {
            __syncthreads();
            if (!(ABL & 2) || s == 0) {
                const int k0 = s * KC;
                uint4 ra[NA];
#pragma unroll
                for (int i = 0; i < NA; ++i)
                    if (okA[i]) ra[i] = ld16(srcA[i] + k0);
                if constexpr (kDense) {
                    uint4 rw[NWP];
#pragma unroll
                    for (int i = 0; i < NWP; ++i)
                        if (okW[i]) rw[i] = ld16(srcW[i] + 2 * k0);
#pragma unroll
                    for (int i = 0; i < NWP; ++i)
                        if (okW[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(sW) + offW[i]) = rw[i];
                } else {
                    uint32_t raw[NB][4], sc[NB];
#pragma unroll
                    for (int i = 0; i < NB; ++i) {
                        if (!okB[i]) continue;
                        const uint8_t* src = srcB[i] + k0 * RB / KC;
                        if constexpr (FMT == kFmtNvfp4) {
                            const uint64_t v = *reinterpret_cast<const uint64_t*>(src);
                            raw[i][0] = static_cast<uint32_t>(v);
                            raw[i][1] = static_cast<uint32_t>(v >> 32);
                            raw[i][2] = raw[i][3] = 0u;
                        } else {
                            const uint4 v = ld16(src);
                            raw[i][0] = v.x;
                            raw[i][1] = v.y;
                            raw[i][2] = v.z;
                            raw[i][3] = v.w;
                        }
                        sc[i] = srcSB[i][k0 / SB];
                    }
                    if constexpr ((ABL & 16) == 0) {
#pragma unroll
                        for (int i = 0; i < NB; ++i)
                            if (okB[i]) decode_block(raw[i], sc[i], sW + dstB[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < NA; ++i)
                    if (okA[i]) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(sA) + offA[i]) = ra[i];
            }
            __syncthreads();
            if (active) {
                const unsigned a_off = static_cast<unsigned>((L::oA + wr * RT * 16 * RW) * 4);
                const unsigned w_off = static_cast<unsigned>((L::oW + wc * CT * 8 * RW) * 4);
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
    } else {
#pragma unroll
    for (int v = -(STX - 1); v < 0; ++v) issue(v);
    for (int s = 0; s < steps; ++s) {
        cp_async_wait<STM - 2>();
        __syncthreads();   // the copies of K step s are complete; all warps are after the instructions of step s - 1
        issue(s);
        const int slot = s % ST;
        if constexpr (!kDense) {
            // Decode the stored bytes of step s to the BF16 weight tile: task = (weight row, block of 16 values).
            if constexpr ((ABL & 16) == 0) {
                const int k0 = s * KC, rslot = s % STR;
                if constexpr (kHoist) {
                    const uint32_t* rawS = sRaw + rslot * NC * RCH * 4;
                    const uint32_t* scS = sSc + rslot * NC;
#pragma unroll
                    for (int i = 0; i < NB; ++i) {
                        if (!okB[i]) continue;
                        const unsigned si = static_cast<unsigned>(k0 / SB) + kbB[i] * 16u / SB;   // index of the block scale in its row
                        decode_block(rawS + rawB[i], (scS[scB[i]] >> (8u * (si & 3u))) & 0xffu, sW + dstB[i]);
                    }
                } else {
                    for (int t = threadIdx.x; t < NC * (KC / 16); t += NT) {
                        const int ln = t / (KC / 16), kb = t % (KC / 16);
                        if (ln >= ncols8) continue;
                        const int si = (k0 + kb * 16) / SB;   // index of the block scale in its row
                        const uint32_t sc = (sSc[rslot * NC + ln] >> (8 * (si & 3))) & 0xffu;
                        decode_block(sRaw + (rslot * NC + ln) * RCH * 4 + kb * (FMT == kFmtNvfp4 ? 2 : 4), sc, sW + ln * RW + kb * 8);
                    }
                }
            }
            __syncthreads();
        }
        if constexpr (kHoist) {
            if (active) {
                const unsigned a_off = static_cast<unsigned>((L::oA + (slot * MR + wr * RT * 16) * RW) * 4);
                const unsigned w_off = static_cast<unsigned>((L::oW + ((kDense ? slot : 0) * NC + wc * CT * 8) * RW) * 4);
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
        } else if (active) {
            const uint32_t* A0 = sA + (slot * MR + wr * RT * 16) * RW;
            const uint32_t* W0 = sW + ((kDense ? slot : 0) * NC + wc * CT * 8) * RW;
            if (full) {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16) mma_group2<RT, CT, true, ABL>(acc, A0 + kk / 2, W0 + kk / 2, RW, lane, nrt, nct);
            } else {
#pragma unroll
                for (int kk = 0; kk < KC; kk += 16) mma_group2<RT, CT, false, ABL>(acc, A0 + kk / 2, W0 + kk / 2, RW, lane, nrt, nct);
            }
        }
    }
    }   // cp.async ring or plain loads
    if (!active) return;
    if constexpr ((ABL & 8) != 0) {
        // Ablation: one test per thread, so that the sums stay live.
        float sum = 0.0f;
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) sum += acc[rt][ct][0] + acc[rt][ct][1] + acc[rt][ct][2] + acc[rt][ct][3];
        if (sum == 12345.678f) static_cast<uint16_t*>(p.C)[0] = 0;
        return;
    }
    if constexpr ((OPT & 1) != 0) {
        // Output in pairs: a lane holds the values of columns n and n + 1 of rows g and g + 8. The value
        // statements are those of the reference tile (gemm_tile); two BF16 values go out in one 4-byte store
        // when the address permits it (the same bytes as two stores).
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
                    float v0 = acc[rt][ct][2 * h], v1 = acc[rt][ct][2 * h + 1];
                    if (p.use_scale) {
                        v0 = v0 * scale;
                        v1 = v1 * scale;
                    }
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
        return;
    }
    // Output: the same statements as the reference tile (gemm_tile).
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (rt >= nrt || ct >= nct) continue;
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

// The CTA shapes of the engine and of the benchmark are in src/engine/fast_plan.hpp (kDense2, kExpert2); the
// launch code is in src/engine/fast_path.cuh.

}  // namespace mxf
