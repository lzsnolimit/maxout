// Host rules of the far-key attention kernels of version 2 of the attention numerics (node N7,
// kernels/fast_nodes_attn4.cuh). No device code. Design and numbers: docs/idea-log-N7.md.
//
// A FAR key of a chunk of a global layer is a key that each row of the chunk reads with no relative term: the
// keys 0 .. nfar - 1 with nfar <= pos0 - extent + 1. For these keys the problem is a plain rectangle (each row
// uses each key, no mask). The far kernels make the three sweeps of the definition over this rectangle; the
// near kernel (a copy of k_fast_attn3r that starts at key nfar) goes on from their per-row state.
#pragma once
#include <cstdint>

#include "core/hd.hpp"

namespace mx {

inline constexpr int kA4FarGrid = 64;       // nfar is a multiple of this count (the largest key stage of a far kernel), shapes 0 to 3
inline constexpr int kA4FarGridWide = 192;  // the same for the shape with stages of 96 and 48 keys (shape 4)
// The grid of nfar for a shape of the far kernels (mx::attn4_part).
MX_HD constexpr int attn4_grid(int variant) { return variant == 4 ? kA4FarGridWide : kA4FarGrid; }
// The shape of the far kernels for a chunk of `rows` rows. A CTA walks the far keys of its rows in order, so a
// chunk with few rows is faster with small CTAs on many SMs (measured, docs/idea-log-N7.md): CTAs of 32 rows
// (shape 2) while one SM gets at most one of them (8 KV groups x ceil(rows / 32) <= 188 SMs), then 48 rows
// (shape 3), then 96 rows (shape 4).
MX_HD constexpr int attn4_shape(int64_t rows) { return rows > 1104 ? 4 : (rows > 736 ? 3 : 2); }
inline constexpr int kA4MinFar = 2048;      // fewer far keys: the chunk stays on k_fast_attn3r
inline constexpr int kA4RowTiles = 6;       // tiles of 16 rows of one CTA of a far kernel (default)
inline constexpr int kA4Rows = 16 * kA4RowTiles;

// Far keys of a chunk at pos0: 0 for a local layer or when the far part is too small.
MX_HD constexpr int64_t attn4_far_keys(int64_t pos0, int window, int extent, int64_t min_far = kA4MinFar, int grid = kA4FarGrid) {
    if (window != 0 || extent < 1 || grid < 1) return 0;
    const int64_t n = (pos0 - extent + 1) / grid * grid;
    return n >= min_far && n >= grid ? n : 0;
}
// CTAs per KV group of a far kernel with rt row tiles per CTA.
MX_HD constexpr int64_t attn4_blocks(int64_t rows, int rt) { return (rows + 16 * rt - 1) / (16 * rt); }
// Shared memory of one CTA of a far kernel, in bytes: the queries of 3 * rt warps, one key stage of nbk blocks
// of 16 keys and (sweep 3) one value stage.
MX_HD constexpr int attn4_smem(int sweep, int rt, int nbk) { return 3 * rt * 4096 + nbk * 4096 * (sweep == 3 ? 2 : 1); }
// True when the far kernels can run on the keys 0 .. nfar - 1 of the cache: the slot of key j is j.
MX_HD constexpr bool attn4_ok(int64_t pos0, int64_t rows, int64_t cap, int64_t nfar, int grid = kA4FarGrid) {
    return grid >= 32 && grid % 32 == 0 && nfar >= grid && nfar % grid == 0 && nfar <= pos0 && pos0 <= cap && rows >= 1 && cap <= (int64_t{1} << 30) &&
           pos0 + rows < (int64_t{1} << 30);
}

}  // namespace mx
