// Node G1: the row plan of the experts of one layer application on the device (docs/idea-log-G1.md).
// One kernel in place of the host steps of the present path of a round: the copy of the expert ids to the host,
// mx::sort_rows_by_expert, the copy of the three row maps to the device, and mx::make_row_tiles with the copy of
// the tile list for each of the two expert GEMMs. The kernel writes the bytes that these functions give
// (mx::g1_plan_host); the tile list has a fixed size and the tiles after the last real one have no rows.
// Integer code only: no value of the model is computed here.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "engine/expert_plan.hpp"
#include "engine/g1_plan.hpp"

namespace mxg {

struct G1PlanArgs {
    const int32_t* ids = nullptr;       // [rows] expert id of each flat row (token * topk + slot)
    int32_t* rowtok = nullptr;          // [rows] token of the sorted row
    int32_t* rowflat = nullptr;         // [rows] flat row of the sorted row
    int32_t* src2dst = nullptr;         // [rows] sorted row of the flat row
    int32_t* offs = nullptr;            // [experts + 1] first sorted row of each expert
    mx::GemmTile* tiles_a = nullptr;    // [cap] tile list of the first GEMM (gate/up)
    const float* scale_a = nullptr;     // [experts] tile scale of the first GEMM, or nullptr for 1
    mx::GemmTile* tiles_b = nullptr;    // [cap] tile list of the second GEMM (down), or nullptr (the two GEMMs read tiles_a)
    const float* scale_b = nullptr;
    unsigned long long* stat = nullptr; // [mx::kG1StatCount] counters (one CTA: plain adds)
    int rows = 0, topk = 8, experts = 0, tile_rows = 16, cap = 0;
};

#ifdef MX_EMU
inline int g1_popc(uint32_t x) { return __builtin_popcount(x); }
inline int g1_ctz(uint32_t x) { return __builtin_ctz(x); }
#else
__device__ __forceinline__ int g1_popc(uint32_t x) { return __popc(x); }
__device__ __forceinline__ int g1_ctz(uint32_t x) { return __ffs(static_cast<int>(x)) - 1; }
#endif
// 0x80 in each byte of w that is equal to the byte e (exact: no carry goes from one byte to the next).
__device__ __forceinline__ uint32_t g1_match(uint32_t w, uint32_t e) {
    const uint32_t x = w ^ (e * 0x01010101u);
    const uint32_t y = (x & 0x7f7f7f7fu) + 0x7f7f7f7fu;
    return ~(y | x | 0x7f7f7f7fu);
}

// Grid: 1 CTA. Block: mx::kG1PlanThreads threads (thread e has expert e). Conditions (the launch code checks
// them): 1 <= rows <= mx::kG1MaxFlatRows, 1 <= experts <= mx::kG1MaxExperts, experts <= threads of the block,
// tile_rows >= 1, cap >= mx::g1_tile_cap(rows, experts, tile_rows).
// Order inside one expert: ascending flat row (the order of mx::sort_rows_by_expert).
// An expert id outside 0 .. experts - 1 (the router kernel gives none): the row gets no place and the counter
// kG1StatBadIds counts the layer application.
__global__ void k_g1_plan(G1PlanArgs a) {
    constexpr int W = mx::kG1MaxFlatRows / 4;
    __shared__ uint32_t s_id[W];                           // one byte for each flat row; 255 after the last row
    __shared__ int32_t s_cnt[mx::kG1MaxExperts];           // rows of each expert
    __shared__ int32_t s_off[mx::kG1MaxExperts + 1];       // first sorted row of each expert
    __shared__ int32_t s_tile[mx::kG1MaxExperts + 1];      // first tile of each expert
    __shared__ int32_t s_bad[mx::kG1PlanThreads];          // per thread: it saw a bad id
    const int t = static_cast<int>(threadIdx.x), NT = static_cast<int>(blockDim.x);
    const int words = (a.rows + 3) / 4;
    uint8_t* const sb = reinterpret_cast<uint8_t*>(s_id);

    int bad = 0;
    for (int r = t; r < words * 4; r += NT) {
        int id = 255;
        if (r < a.rows) {
            id = a.ids[r];
            if (id < 0 || id >= a.experts) {
                id = 255;
                bad = 1;
            }
        }
        sb[r] = static_cast<uint8_t>(id);
    }
    if (t < mx::kG1PlanThreads) s_bad[t] = bad;
    __syncthreads();

    if (t < a.experts) {
        int n = 0;
        for (int w = 0; w < words; ++w) n += g1_popc(g1_match(s_id[w], static_cast<uint32_t>(t)));
        s_cnt[t] = n;
    }
    __syncthreads();

    if (t < a.experts) {
        int off = 0, tb = 0;
        for (int e = 0; e < t; ++e) {
            off += s_cnt[e];
            tb += (s_cnt[e] + a.tile_rows - 1) / a.tile_rows;
        }
        s_off[t] = off;
        s_tile[t] = tb;
        if (t == a.experts - 1) {
            s_off[a.experts] = off + s_cnt[t];
            s_tile[a.experts] = tb + (s_cnt[t] + a.tile_rows - 1) / a.tile_rows;
        }
    }
    __syncthreads();

    const int total = s_tile[a.experts];
    if (t < a.experts) {
        const int n = s_cnt[t], off = s_off[t], tb = s_tile[t];
        a.offs[t] = off;
        if (t == a.experts - 1) a.offs[a.experts] = s_off[a.experts];
        int c = 0;
        for (int w = 0; w < words && c < n; ++w) {
            uint32_t m = g1_match(s_id[w], static_cast<uint32_t>(t));
            while (m != 0u) {
                const int r = 4 * w + (g1_ctz(m) >> 3);   // the lowest byte first: ascending flat row
                m &= m - 1u;
                const int dst = off + c;
                a.rowtok[dst] = r / a.topk;
                a.rowflat[dst] = r;
                a.src2dst[r] = dst;
                ++c;
            }
        }
        int j = 0;
        for (int r0 = 0; r0 < n; r0 += a.tile_rows, ++j) {
            if (tb + j >= a.cap) break;
            const int rows = n - r0 < a.tile_rows ? n - r0 : a.tile_rows;
            a.tiles_a[tb + j] = mx::GemmTile{t, off + r0, rows, a.scale_a ? a.scale_a[t] : 1.0f};
            if (a.tiles_b) a.tiles_b[tb + j] = mx::GemmTile{t, off + r0, rows, a.scale_b ? a.scale_b[t] : 1.0f};
        }
    }
    for (int i = total + t; i < a.cap; i += NT) {
        a.tiles_a[i] = mx::kG1PadTile;
        if (a.tiles_b) a.tiles_b[i] = mx::kG1PadTile;
    }
    if (t == 0 && a.stat) {
        int used = 0, any_bad = 0;
        for (int e = 0; e < a.experts; ++e) used += s_cnt[e] > 0 ? 1 : 0;
        for (int i = 0; i < NT && i < mx::kG1PlanThreads; ++i) any_bad |= s_bad[i];
        a.stat[mx::kG1StatPlans] += 1ull;
        a.stat[mx::kG1StatUsed] += static_cast<unsigned long long>(used);
        a.stat[mx::kG1StatTiles] += static_cast<unsigned long long>(total < a.cap ? total : a.cap);
        a.stat[mx::kG1StatBadIds] += static_cast<unsigned long long>(any_bad);
        a.stat[mx::kG1StatOverflow] += total > a.cap ? 1ull : 0ull;
    }
}

}  // namespace mxg
