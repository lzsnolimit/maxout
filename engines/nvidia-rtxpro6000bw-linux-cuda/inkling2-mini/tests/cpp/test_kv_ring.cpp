// Host tests of the KV cache index rules (src/cache/kv_ring.hpp). The attention and cache-write kernels use the
// same functions. The simulation stores the position number in place of the key and checks each read.
#include <vector>

#include "cache/kv_ring.hpp"
#include "mini_test.hpp"

using namespace mx;

// Runs `total` positions in chunks of `chunk` rows with the read and write rules of the engine.
static void simulate(int64_t total, int64_t chunk, int window, int64_t capacity) {
    std::vector<int64_t> cache(static_cast<size_t>(capacity), -1);
    for (int64_t pos0 = 0; pos0 < total; pos0 += chunk) {
        const int64_t rows = (pos0 + chunk <= total) ? chunk : total - pos0;
        std::vector<int64_t> chunk_buf(static_cast<size_t>(rows));
        for (int64_t r = 0; r < rows; ++r) chunk_buf[static_cast<size_t>(r)] = pos0 + r;
        for (int64_t r = 0; r < rows; ++r) {
            const KeyRange kr = key_range(pos0 + r, window);
            for (int64_t j = kr.lo; j <= kr.hi; ++j) {
                const int64_t got = key_in_chunk(j, pos0) ? chunk_buf[static_cast<size_t>(j - pos0)]
                                                          : cache[static_cast<size_t>(cache_slot(j, capacity))];
                CHECK(got == j);
            }
        }
        for (int64_t r = first_row_to_write(rows, capacity); r < rows; ++r)
            cache[static_cast<size_t>(cache_slot(pos0 + r, capacity))] = chunk_buf[static_cast<size_t>(r)];
    }
}

int main(int, char**) {
    // Key range.
    CHECK(key_range(0, 0).lo == 0 && key_range(0, 0).hi == 0);
    CHECK(key_range(5000, 0).lo == 0 && key_range(5000, 0).hi == 5000);
    CHECK(key_range(10, 1024).lo == 0);
    CHECK(key_range(1023, 1024).lo == 0);
    CHECK(key_range(1024, 1024).lo == 1 && key_range(1024, 1024).hi == 1024);
    CHECK(key_range(5000, 1024).lo == 5000 - 1023);
    CHECK(key_range(5000, 1024).hi - key_range(5000, 1024).lo + 1 == 1024);
    // Slots and chunk membership.
    CHECK(cache_slot(0, 1024) == 0 && cache_slot(1023, 1024) == 1023 && cache_slot(1024, 1024) == 0 && cache_slot(2049, 1024) == 1);
    CHECK(cache_slot(777, 8192) == 777);
    CHECK(key_in_chunk(10, 10) && key_in_chunk(11, 10) && !key_in_chunk(9, 10));
    CHECK(first_row_to_write(1, 1024) == 0 && first_row_to_write(1024, 1024) == 0 && first_row_to_write(1500, 1024) == 476);
    CHECK(ring_holds_window(1024, 1024) && ring_holds_window(1023, 1024) && !ring_holds_window(1022, 1024));
    // Ring (window = capacity = 16): decode, small chunks, chunks near and above the ring size.
    for (int64_t chunk : {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 100}) simulate(300, chunk, 16, 16);
    // The real sizes with a few chunk sizes.
    for (int64_t chunk : {1, 256, 1000, 1024, 1500}) simulate(3100, chunk, 1024, 1024);
    // Global cache (no window): capacity = context.
    for (int64_t chunk : {1, 5, 64, 300}) simulate(300, chunk, 0, 300);
    return test_result("test_kv_ring");
}
