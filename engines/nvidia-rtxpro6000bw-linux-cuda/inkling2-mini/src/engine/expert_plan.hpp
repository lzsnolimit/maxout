// Host-side plan of the expert GEMMs of one layer application: the (token, slot) rows sorted by expert, and
// the row tiles of the grouped GEMM. No device code.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/hd.hpp"

namespace mx {

// One row tile of the grouped GEMM: `rows` output rows (1..16) from row0, with the weight matrix of `slot`.
struct GemmTile {
    int32_t slot;
    int32_t row0;
    int32_t rows;
    float scale;
};

struct ExpertRows {
    std::vector<int32_t> offs;      // [experts + 1]: rows offs[e] .. offs[e + 1] - 1 belong to expert e
    std::vector<int32_t> rowtok;    // [rows]: token of the sorted row
    std::vector<int32_t> rowflat;   // [rows]: flat index token * topk + slot of the sorted row
    std::vector<int32_t> src2dst;   // [rows]: sorted row of the flat index
};

// Sorts the flat rows (token * topk + slot) by expert id. Rows of one expert keep the order of the flat index.
// ids: [tokens * topk] expert id of each flat row.
inline void sort_rows_by_expert(const int32_t* ids, int tokens, int topk, int experts, ExpertRows& out) {
    const int rows = tokens * topk;
    out.offs.assign(static_cast<size_t>(experts) + 1, 0);
    out.rowtok.resize(static_cast<size_t>(rows));
    out.rowflat.resize(static_cast<size_t>(rows));
    out.src2dst.resize(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        if (ids[r] < 0 || ids[r] >= experts) throw std::runtime_error("sort_rows_by_expert: expert id out of range");
        out.offs[static_cast<size_t>(ids[r]) + 1]++;
    }
    for (int e = 0; e < experts; ++e) out.offs[static_cast<size_t>(e) + 1] += out.offs[static_cast<size_t>(e)];
    std::vector<int32_t> fill(out.offs.begin(), out.offs.end() - 1);
    for (int r = 0; r < rows; ++r) {
        const int32_t dst = fill[static_cast<size_t>(ids[r])]++;
        out.rowtok[static_cast<size_t>(dst)] = r / topk;
        out.rowflat[static_cast<size_t>(dst)] = r;
        out.src2dst[static_cast<size_t>(r)] = dst;
    }
}

// Makes the tiles (16 rows at most) of each expert that has rows, and the expert of each weight slot (slots are
// in ascending expert id). scale: per-expert factor, or nullptr for 1. Returns the number of slots.
inline int make_tiles(const std::vector<int32_t>& offs, const float* scale, std::vector<GemmTile>& tiles, std::vector<int32_t>& slot_expert) {
    tiles.clear();
    slot_expert.clear();
    const int experts = static_cast<int>(offs.size()) - 1;
    for (int e = 0; e < experts; ++e) {
        const int32_t n = offs[static_cast<size_t>(e) + 1] - offs[static_cast<size_t>(e)];
        if (n == 0) continue;
        const int32_t slot = static_cast<int32_t>(slot_expert.size());
        for (int32_t r = 0; r < n; r += 16)
            tiles.push_back({slot, offs[static_cast<size_t>(e)] + r, std::min<int32_t>(16, n - r), scale ? scale[e] : 1.0f});
        slot_expert.push_back(e);
    }
    return static_cast<int>(slot_expert.size());
}

}  // namespace mx
