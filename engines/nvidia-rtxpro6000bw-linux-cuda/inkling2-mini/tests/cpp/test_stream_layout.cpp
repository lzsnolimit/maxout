// Host test of src/engine/stream_layout.hpp: the layout of the stream state (slab and global region), the
// block mapping of the pool pages and the memory plan of the batch engine.
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "engine/stream_layout.hpp"
#include "mini_test.hpp"

using namespace mx;

namespace {

void test_sizes() {
    const StreamLayout l = StreamLayout::make(16, 20000, 1024);
    CHECK(l.stream_ctx == 20480);
    CHECK(l.slab_stride == 169869312);
    CHECK(l.block_bytes() == 2 * 1024 * 1024);
    CHECK(l.side_bytes() == 20480LL * 2048);
    CHECK(l.glob_stride == 16 * l.side_bytes());
    CHECK(l.pages_per_stream() == 20);
    CHECK(l.slab_bytes() == 16LL * 169869312);
    CHECK(l.slab_off(0) == 0 && l.slab_off(3) == 3 * l.slab_stride);
    CHECK(l.glob_off(15) == 15 * l.glob_stride);
    CHECK_THROWS(l.slab_off(16));
    CHECK_THROWS(l.glob_off(-1));
    CHECK_THROWS(StreamLayout::make(0, 10, 1024));
    CHECK_THROWS(StreamLayout::make(1, 0, 1024));
    CHECK_THROWS(StreamLayout::make(1, 10, 256));    // a block of 512 KiB can not be mapped
    CHECK(StreamLayout::make(2, 4096, 2048).stream_ctx == 4096);
    CHECK(StreamLayout::make(2, 4097, 2048).stream_ctx == 6144);
}

// The caches and the convolution states of one slot do not overlap and stay inside their region.
void test_disjoint() {
    const StreamLayout l = StreamLayout::make(4, 3000, 1024);
    std::vector<std::pair<int64_t, int64_t>> slab, glob;   // [begin, end)
    int globals = 0, locals = 0;
    for (int v = 0; v < Model::kVisits; ++v) {
        for (int side = 0; side < 2; ++side) {
            const int64_t o = l.cache_off(v, side);
            const int64_t n = l.cache_cap(v) * KvGeometry::kSideBytes;
            (visit_is_global(v) ? glob : slab).push_back({o, o + n});
        }
        if (visit_is_global(v)) {
            ++globals;
            CHECK(l.cache_cap(v) == l.stream_ctx);
        } else {
            ++locals;
            CHECK(l.cache_cap(v) == Model::kWindow);
            CHECK(l.cache_off(v, 0) == ring_offset(local_app_index(v), 0));
            CHECK(l.cache_off(v, 1) == ring_offset(local_app_index(v), 1));
        }
        for (int w = 0; w < 4; ++w) slab.push_back({l.conv_off(v, w), l.conv_off(v, w) + StreamLayout::conv_bytes(w)});
        CHECK(l.conv_off(v, 0) == conv_offset(v));
        CHECK(l.conv_off(v, 3) + StreamLayout::conv_bytes(3) == conv_offset(v) + KvGeometry::kConvAppBytes);
    }
    CHECK(globals == 8 && locals == 40);
    auto check = [](std::vector<std::pair<int64_t, int64_t>> r, int64_t limit) {
        std::sort(r.begin(), r.end());
        bool ok = !r.empty() && r.front().first >= 0 && r.back().second <= limit;
        int64_t sum = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            sum += r[i].second - r[i].first;
            if (i > 0 && r[i].first < r[i - 1].second) ok = false;
        }
        return ok ? sum : -1;
    };
    CHECK(check(slab, l.slab_stride) == KvGeometry::kRingBytes + KvGeometry::kConvBytes);
    CHECK(check(glob, l.glob_stride) == l.glob_stride);
    CHECK(StreamLayout::conv_bytes(0) == 6144 && StreamLayout::conv_bytes(1) == 6144 && StreamLayout::conv_bytes(2) == 13824 && StreamLayout::conv_bytes(3) == 13824);
    CHECK_THROWS(l.cache_off(48, 0));
    CHECK_THROWS(l.cache_off(0, 2));
    CHECK_THROWS(l.conv_off(0, 4));
    CHECK_THROWS(l.conv_off(-1, 0));
}

// The blocks of the pages tile the 16 arrays; position p of an application is in the block of page p / page_tokens.
void test_blocks() {
    const StreamLayout l = StreamLayout::make(2, 4096, 1024);
    std::set<int64_t> starts;
    for (int app = 0; app < 8; ++app)
        for (int side = 0; side < 2; ++side)
            for (int64_t i = 0; i < l.pages_per_stream(); ++i) {
                const int64_t o = l.block_off(app, side, i);
                CHECK(o % l.block_bytes() == 0 && o + l.block_bytes() <= l.glob_stride);
                starts.insert(o);
            }
    CHECK(static_cast<int64_t>(starts.size()) == l.glob_stride / l.block_bytes());
    for (int v = 0; v < Model::kVisits; ++v) {
        if (!visit_is_global(v)) continue;
        for (int side = 0; side < 2; ++side)
            for (int64_t p : {int64_t{0}, int64_t{1023}, int64_t{1024}, int64_t{4095}}) {
                const int64_t byte = l.cache_off(v, side) + p * KvGeometry::kSideBytes;
                const int64_t b = l.block_off(global_app_index(v), side, p / l.page_tokens);
                CHECK(byte >= b && byte + KvGeometry::kSideBytes <= b + l.block_bytes());
                // The same position in a pool page of the layout of src/cache/kv_pool.hpp.
                CHECK(byte - b == page_side_offset(global_app_index(v), side, p % l.page_tokens, l.page_tokens) -
                                      page_side_offset(global_app_index(v), side, 0, l.page_tokens));
            }
    }
    std::set<int64_t> handles;
    for (int32_t page = 0; page < 5; ++page)
        for (int app = 0; app < 8; ++app)
            for (int side = 0; side < 2; ++side) handles.insert(StreamLayout::handle_index(page, app, side));
    CHECK(handles.size() == 80 && *handles.begin() == 0 && *handles.rbegin() == 79);
    CHECK_THROWS(l.block_off(8, 0, 0));
    CHECK_THROWS(l.block_off(0, 2, 0));
    CHECK_THROWS(l.block_off(0, 0, 4));
}

void test_plan() {
    const int64_t G = 1073741824;
    const StreamLayout l = StreamLayout::make(16, 131072, 1024);
    // 30 GiB limit, 20 GiB used, 0.25 GiB reserve: 30 - 20 - 16 x 0.158 - 0.25 GiB for pages of 32 MiB.
    const BatchMemPlan p = plan_batch_memory(l, 30 * G, 20 * G, G / 4, 0);
    const int64_t left = 30 * G - 20 * G - l.slab_bytes() - G / 4;
    CHECK(p.ok && p.pages == left / (32 * 1024 * 1024) && p.pool_tokens == p.pages * 1024 && p.pool_bytes == p.pages * 32 * 1024 * 1024);
    CHECK(p.slab_bytes == l.slab_bytes());
    // A requested size.
    const BatchMemPlan q = plan_batch_memory(l, 30 * G, 20 * G, G / 4, 100000);
    CHECK(q.ok && q.pages == 98 && q.pool_tokens == 100352);
    CHECK(!plan_batch_memory(l, 30 * G, 20 * G, G / 4, 100000000).ok);
    // Nothing fits.
    CHECK(!plan_batch_memory(l, 20 * G, 20 * G, 0, 0).ok);
    // The pool is not larger than the address space of the slots.
    const StreamLayout s = StreamLayout::make(2, 2048, 1024);
    const BatchMemPlan r = plan_batch_memory(s, 90 * G, 20 * G, 0, 0);
    CHECK(r.ok && r.pages == 4 && r.pool_tokens == 4096);
}

}  // namespace

int main() {
    test_sizes();
    test_disjoint();
    test_blocks();
    test_plan();
    return test_result("test_stream_layout");
}
