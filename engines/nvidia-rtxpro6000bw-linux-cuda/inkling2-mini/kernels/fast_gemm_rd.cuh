// Read-only ablation kernel for the stored bytes of the NVFP4 expert GEMM (node N6; kernel benchmark only, no
// product path includes this file). It has the grid, the tile list and the CTA form of k_nv16 (CTA of WC warps,
// 16 rows x 8 CT WC columns: each warp owns 8 CT weight rows of the expert of its tile) and reads the stored
// bytes of these weight rows with one of several access patterns. No decode, no activation, no tensor-core
// instruction, no output. It answers one question: at which rate do the stored bytes of a decode round reach
// the SMs for a given access pattern (docs/idea-log-P1.md, part 4).
//
// A row of stored bytes has K / 2 bytes. A "burst" is the group of loads that one thread issues for one row
// before it uses the data: BURST bytes of the row (the last burst of a row can be shorter).
// PAT 0 (dup):  the pattern of k_nv16. Lane 4 g + tid reads row g of its column tile: BURST / 16 loads of 16
//               bytes. The 4 lanes of a row read the same addresses. One load instruction of a warp: 8 rows,
//               16 bytes of each.
// PAT 1 (dist): the 4 lanes of a row read different 16-byte pieces (piece number % 4 = tid). One load
//               instruction of a warp: 8 rows, 64 bytes of each (the pattern of ablation 32 of k_nvr).
// PAT 2 (row4): one load instruction of a warp reads 4 rows, 8 lanes for each row, 8 different pieces:
//               128 bytes of each row for each instruction when BURST >= 128.
// PAT 3 (row1): one load instruction of a warp reads one row: 32 pieces = 512 bytes.
// PAT 4 (row4h): 4 rows for each instruction, 8 lanes for each row, but only 4 different pieces (two lanes read
//               the same address): 64 bytes of each row for each instruction.
// flags (run time): bit 0: also the block scale codes of the rows (4-byte loads, K / 16 bytes for each row, the
// pattern of k_nv16). Bit 1: after each burst the thread stores its sum to shared memory and the CTA has two
// barriers (the bytes of a burst are then needed before the next burst starts, as in a K step of k_nv16). Bit 2:
// tile i reads expert i % experts (adjacent experts) in place of the expert of the tile.
// Each thread adds all loaded words to a sum; the sums of the CTA go through shared memory to one word of `sink`
// ([grid x * grid y]), so no load is dead code.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "engine/expert_plan.hpp"
#include "kernels/fast_gemm_rows16.cuh"
#include "kernels/fast_kernels.cuh"

namespace mxf {

template <int WC, int CT, int PAT, int BURST>
__global__ void k_nv_rd(Nv16Args q, const mx::GemmTile* tiles, int flags, int experts, uint32_t* sink) {
    constexpr int NT = 32 * WC, NC = 8 * CT * WC;
    constexpr int P = BURST / 16;   // 16-byte pieces of one burst
    static_assert(BURST % 16 == 0 && BURST >= 16, "k_nv_rd: burst");
    __shared__ uint32_t sm[NT];
    const FastGemmArgs& p = q.g;
    const mx::GemmTile t = tiles[blockIdx.y];
    const int expert = (flags & 4) ? static_cast<int>(blockIdx.y % static_cast<unsigned>(experts)) : t.slot;
    const int n0 = blockIdx.x * NC;
    const int ncols = p.N - n0 < NC ? p.N - n0 : NC;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tid = lane & 3;
    const int RB = p.K / 2, SB = p.K / 16;
    const uint8_t* const W = static_cast<const uint8_t*>(p.W);
    // First stored byte of weight row ln of the CTA tile (a row after the last one: the last one).
    auto wrow = [&](int ln) -> int64_t { return static_cast<int64_t>(expert) * p.N + n0 + (ln < ncols ? ln : (ncols > 0 ? ncols - 1 : 0)); };
    auto word = [](const uint4& v) -> uint32_t { return v.x ^ v.y ^ v.z ^ v.w; };
    uint32_t acc = 0u;
    for (int off = 0; off < RB; off += BURST) {
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            const int c0 = (warp * CT + ct) * 8;
            if (c0 >= ncols) continue;
            if constexpr (PAT == 0) {
                const uint8_t* const wr = W + wrow(c0 + g) * RB;
#pragma unroll
                for (int j = 0; j < P; ++j)
                    if (off + 16 * j < RB) acc += word(ld16(wr + off + 16 * j));
            } else if constexpr (PAT == 1) {
                const uint8_t* const wr = W + wrow(c0 + g) * RB;
#pragma unroll
                for (int j = 0; j < P; j += 4)
                    if (off + 16 * (j + tid) < RB) acc += word(ld16(wr + off + 16 * (j + tid)));
            } else if constexpr (PAT == 2 || PAT == 4) {
                const int gi = lane >> 3, li = PAT == 2 ? (lane & 7) : (lane & 3);
                constexpr int ST = PAT == 2 ? 8 : 4;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* const wr = W + wrow(c0 + 4 * h + gi) * RB;
#pragma unroll
                    for (int j = 0; j < P; j += ST)
                        if (j + li < P && off + 16 * (j + li) < RB) acc += word(ld16(wr + off + 16 * (j + li)));
                }
            } else {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const uint8_t* const wr = W + wrow(c0 + r) * RB;
#pragma unroll
                    for (int j = 0; j < P; j += 32)
                        if (j + lane < P && off + 16 * (j + lane) < RB) acc += word(ld16(wr + off + 16 * (j + lane)));
                }
            }
            if (flags & 1) {
                const uint8_t* const ws = p.S + wrow(c0 + g) * SB;
#pragma unroll
                for (int j = 0; j < (BURST + 63) / 64; ++j)
                    if (off / 8 + 4 * j < SB) acc += *reinterpret_cast<const uint32_t*>(ws + off / 8 + 4 * j);
            }
        }
        if (flags & 2) {
            sm[threadIdx.x] = acc;
            __syncthreads();
            acc += sm[threadIdx.x ^ 32u] & 1u;
            __syncthreads();
        }
    }
    sm[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t s = 0u;
        for (int i = 0; i < NT; ++i) s += sm[i];
        sink[blockIdx.y * gridDim.x + blockIdx.x] = s;
    }
}

// The patterns of the benchmark (mx_bench_kernels --rd).
struct RdPattern {
    const char* name;
    int pat, burst;
};
inline constexpr RdPattern kRd[] = {
    {"dup64", 0, 64},       // 0: k_nv16 with a K step of 128
    {"dist64", 1, 64},      // 1: ablation 32 of k_nvr
    {"dup128", 0, 128},     // 2: one line of 128 bytes for each row and burst
    {"dist128", 1, 128},    // 3
    {"row4x128", 2, 128},   // 4: 4 rows for each instruction, 128 bytes of each
    {"row4x64", 4, 64},     // 5: 4 rows for each instruction, 64 bytes of each
    {"row1x512", 3, 512},   // 6: one row for each instruction
    {"dup256", 0, 256},     // 7
    {"dup32", 0, 32},       // 8: a quarter of a line for each burst
};
inline constexpr int kRdCount = static_cast<int>(sizeof(kRd) / sizeof(kRd[0]));

// Launches pattern v with CTAs of 8 warps and 2 column tiles for each warp (the form of n16w8c2nb).
inline bool launch_nv_rd(int v, dim3 grid, const Nv16Args& a, const mx::GemmTile* tiles, int flags, int experts, uint32_t* sink) {
    switch (v) {
        case 0: k_nv_rd<8, 2, 0, 64><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 1: k_nv_rd<8, 2, 1, 64><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 2: k_nv_rd<8, 2, 0, 128><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 3: k_nv_rd<8, 2, 1, 128><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 4: k_nv_rd<8, 2, 2, 128><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 5: k_nv_rd<8, 2, 4, 64><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 6: k_nv_rd<8, 2, 3, 512><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 7: k_nv_rd<8, 2, 0, 256><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        case 8: k_nv_rd<8, 2, 0, 32><<<grid, 256>>>(a, tiles, flags, experts, sink); return true;
        default: return false;
    }
}
static_assert(kRdCount == 9, "launch_nv_rd lists each pattern");

}  // namespace mxf
