// CPU-only unit test of src/engine/prefill_split.hpp (launch split rules of the prefill path).
#include "../src/engine/prefill_split.hpp"

#include <cstdio>
#include <vector>

using namespace qwen4::prefill;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

// The split of the first engine version, written as that code ran it: 1 = Tensor Core kernel for the row.
static std::vector<int> v1_kernel_of_rows(int rows, int max_blocks) {
    std::vector<int> k(static_cast<std::size_t>(rows > 0 ? rows : 0), 0);
    const int t_batch = std::max(1, std::min(rows, static_cast<int>((1ULL << 20) / std::max(max_blocks, 1))));
    for (int t0 = 0; t0 < rows; t0 += t_batch) {
        const int tb = std::min(t_batch, rows - t0);
        for (int r = t0; r < t0 + tb; ++r) k[static_cast<std::size_t>(r)] = (tb >= 16) ? 1 : 0;
    }
    return k;
}

int main() {
    // indexer_batch_v1: bounded by the rows and by the 4 MiB scratch; never 0.
    CHECK(indexer_batch_v1(512, 2050) == 511);
    CHECK(indexer_batch_v1(512, 1024) == 512);
    CHECK(indexer_batch_v1(512, 70000) == 14);
    CHECK(indexer_batch_v1(512, 2000000) == 1);
    CHECK(indexer_batch_v1(512, 0) == 512);
    CHECK(indexer_batch_v1(0, 1024) == 1);

    // indexer_tc_rows_v1: named cases.
    CHECK(indexer_tc_rows_v1(0, 1024) == 0);
    CHECK(indexer_tc_rows_v1(-3, 1024) == 0);
    CHECK(indexer_tc_rows_v1(512, 1024) == 512);    // one batch
    CHECK(indexer_tc_rows_v1(512, 2050) == 511);    // 511 + 1: the last row had the scalar kernel
    CHECK(indexer_tc_rows_v1(70, 20971) == 70);     // 50 + 20: both batches Tensor Core
    CHECK(indexer_tc_rows_v1(60, 20971) == 50);     // 50 + 10: the last 10 rows scalar
    CHECK(indexer_tc_rows_v1(12, 1024) == 0);       // a slice below 16 rows
    CHECK(indexer_tc_rows_v1(512, 65537) == 0);     // above 262,144 context tokens: batch of 15 rows, all scalar
    CHECK(indexer_tc_rows_v1(512, 65536) == 512);   // batch of 16 rows
    // For each slice and context size, the rows below the result had the Tensor Core kernel in the old split, the
    // other rows the scalar kernel.
    int mismatch = 0;
    for (int max_blocks : {1, 513, 1024, 2050, 4099, 16385, 20971, 40000, 65535, 65536, 65537, 75008, 200000, 1100000}) {
        for (int rows = 1; rows <= 512; ++rows) {
            const std::vector<int> k = v1_kernel_of_rows(rows, max_blocks);
            const int n = indexer_tc_rows_v1(rows, max_blocks);
            if (n < 0 || n > rows) { ++mismatch; continue; }
            for (int r = 0; r < rows; ++r) {
                if (k[static_cast<std::size_t>(r)] != ((r < n) ? 1 : 0)) { ++mismatch; break; }
            }
        }
    }
    CHECK(mismatch == 0);

    // indexer_batch_wide: whole tiles, a half tile, or what fits; never above the scratch or the rows; never 0.
    const std::size_t wide = (19ULL << 19) / 4;     // 9.5 MiB of FP32
    CHECK(indexer_batch_wide(512, 1024, wide) == 512);
    CHECK(indexer_batch_wide(511, 1024, wide) == 448);
    CHECK(indexer_batch_wide(512, 16385, wide) == 128);  // 151 rows fit: 2 tiles
    CHECK(indexer_batch_wide(512, 50000, wide) == 32);   // 49 rows fit: a half tile
    CHECK(indexer_batch_wide(512, 100000, wide) == 24);  // below a half tile: what fits
    CHECK(indexer_batch_wide(20, 1024, wide) == 20);
    CHECK(indexer_batch_wide(512, 0, wide) == 512);
    CHECK(indexer_batch_wide(512, 5000000, wide) == 1);
    CHECK(indexer_batch_wide(0, 1024, wide) == 1);
    for (int max_blocks : {1, 1024, 16385, 50000, 100000, 300000}) {
        for (int rows = 1; rows <= 512; ++rows) {
            const int t = indexer_batch_wide(rows, max_blocks, wide);
            CHECK(t >= 1 && t <= rows);
            CHECK(t == 1 || static_cast<std::size_t>(t) * static_cast<std::size_t>(max_blocks) <= wide);
        }
    }

    // mtp_tail_fill_first_pair: on the 16-pair grid, not after the first needed pair, at most 15 pairs before it.
    CHECK(mtp_tail_fill_first_pair(0, 16) == 0);
    CHECK(mtp_tail_fill_first_pair(1, 16) == 0);
    CHECK(mtp_tail_fill_first_pair(2, 16) == 0);
    CHECK(mtp_tail_fill_first_pair(16, 16) == 0);
    CHECK(mtp_tail_fill_first_pair(17, 16) == 16);
    CHECK(mtp_tail_fill_first_pair(460, 16) == 448);
    CHECK(mtp_tail_fill_first_pair(1024, 16) == 1008);
    CHECK(mtp_tail_fill_first_pair(-5, 16) == 0);
    CHECK(mtp_tail_fill_first_pair(100, 0) == 0);
    for (int skip = 2; skip <= 1024; ++skip) {
        const int i = mtp_tail_fill_first_pair(skip, 16);
        CHECK(i % 16 == 0 && i <= skip - 1 && skip - 1 - i < 16);
    }
    // The batches of a tail fill are batches of the full fill (same start and same pair count).
    for (int T : {2, 17, 33, 500, 1024}) {
        for (int skip = 2; skip <= T; ++skip) {
            for (int i = mtp_tail_fill_first_pair(skip, 16); i + 1 < T; i += std::min(16, (T - 1) - i)) {
                CHECK(i % 16 == 0);
            }
        }
    }

    if (g_fail != 0) {
        std::printf("[FAIL] test_prefill_split: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_prefill_split\n");
    return 0;
}
