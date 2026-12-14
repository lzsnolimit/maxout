#pragma once
// Launch split rules of the prefill path (pure host arithmetic, no CUDA: unit test tests/test_prefill_split.cpp).
//
// The rules here keep one property: a change of the batch size must not change which kernel computes a row. The
// kernels give the same bits for a row in each batch split; two different kernels do not.

#include <algorithm>
#include <cstddef>

namespace qwen4::prefill {

// Rows of one indexer score launch below this count use the scalar score kernel, the others the Tensor Core kernel.
inline constexpr int kIndexerTcMinRows = 16;
// Score scratch of the first engine version: 4 MiB of FP32 (1 << 20 values).
inline constexpr std::size_t kIndexerScoreElemsV1 = std::size_t{1} << 20;

// Query rows for each indexer launch with the 4 MiB scratch (first engine version).
inline int indexer_batch_v1(int rows, int max_blocks) {
    return std::max(1, std::min(rows, static_cast<int>(kIndexerScoreElemsV1 / static_cast<std::size_t>(std::max(max_blocks, 1)))));
}

// Rows [0, n) of a slice of `rows` query rows that the split of indexer_batch_v1 gives to the Tensor Core kernel;
// rows [n, rows) get the scalar kernel. That split has batches of indexer_batch_v1 rows and one shorter last batch.
inline int indexer_tc_rows_v1(int rows, int max_blocks) {
    if (rows <= 0) return 0;
    const int t = indexer_batch_v1(rows, max_blocks);
    if (t < kIndexerTcMinRows) return 0;
    const int last = rows % t;
    return (last != 0 && last < kIndexerTcMinRows) ? rows - last : rows;
}

// Query rows for each Tensor Core indexer launch with a scratch of `score_elems` FP32 values: whole 64-row tiles,
// or one half tile of 32 rows (the kernel skips the idle half), or what fits.
inline int indexer_batch_wide(int rows, int max_blocks, std::size_t score_elems) {
    int t = std::max(1, std::min(rows, static_cast<int>(score_elems / static_cast<std::size_t>(std::max(max_blocks, 1)))));
    if (t >= 64) t &= ~63;
    else if (t >= 32) t = 32;
    return t;
}

// MTP tail fill: first pair index of the batched KV fill of a chunk when the pairs [0, skip - 1) are older than the
// window that the caller needs. The full fill launches batches of `batch` pairs from pair 0; the tail fill starts on
// that grid, so each of its launches has the pair count of the same launch of the full fill.
inline int mtp_tail_fill_first_pair(int skip, int batch) {
    if (skip <= 1 || batch <= 0) return 0;
    return ((skip - 1) / batch) * batch;
}

}  // namespace qwen4::prefill
