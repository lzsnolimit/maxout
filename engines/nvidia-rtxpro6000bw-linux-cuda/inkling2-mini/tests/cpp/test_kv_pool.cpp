// Host tests of the KV pool (src/cache/kv_pool.hpp): sizes and offsets, the pool size from the free memory,
// page allocation with reference counts, admission, pool-full and release cases, fork and copy on write.
#include <cstdint>
#include <vector>

#include "cache/kv_pool.hpp"
#include "mini_test.hpp"

using namespace mx;

static void test_geometry() {
    CHECK(KvGeometry::kSideBytes == 2048);
    CHECK(KvGeometry::kAppTokenBytes == 4096);
    CHECK(KvGeometry::kGlobalTokenBytes == 32768);
    CHECK(KvGeometry::kRingBytes == 167772160);   // 160 MiB
    CHECK(KvGeometry::kConvAppBytes == 39936);
    CHECK(KvGeometry::kConvBytes == 1916928);
    // Application index maps: 8 global and 40 local applications, each index used one time.
    int globals = 0, locals = 0;
    for (int v = 0; v < Model::kVisits; ++v) {
        if (visit_is_global(v)) {
            CHECK(global_app_index(v) == globals);
            ++globals;
        } else {
            CHECK(local_app_index(v) == locals);
            ++locals;
        }
    }
    CHECK(globals == KvGeometry::kGlobalApps && locals == KvGeometry::kLocalApps);
    CHECK(visit_is_global(5) && global_app_index(5) == 0);     // layer 5
    CHECK(visit_is_global(11) && global_app_index(11) == 1);   // layer 11, pass 0
    CHECK(visit_is_global(47) && global_app_index(47) == 7);   // layer 23
    CHECK(!visit_is_global(0) && local_app_index(0) == 0 && local_app_index(6) == 5 && local_app_index(46) == 39);
    // Page layout: the sides of the 8 applications fill the page with no gap and no overlap.
    const int64_t P = 256;
    CHECK(page_bytes(P) == 8388608);   // 8 MiB
    CHECK(page_side_offset(0, 0, 0, P) == 0);
    CHECK(page_side_offset(0, 0, 1, P) == 2048);
    CHECK(page_side_offset(0, 1, 0, P) == P * 2048);
    CHECK(page_side_offset(7, 1, P - 1, P) + 2048 == page_bytes(P));
    for (int app = 0; app < 8; ++app)
        for (int side = 0; side < 2; ++side) CHECK(page_side_offset(app, side, 0, P) == (app * 2 + side) * P * 2048);
    // Stream slab: 40 rings, then the convolution state.
    CHECK(ring_offset(0, 0) == 0 && ring_offset(0, 1) == 1024 * 2048 && ring_offset(1, 0) == 2 * 1024 * 2048);
    CHECK(ring_offset(39, 1) + 1024 * 2048 == KvGeometry::kRingBytes);
    CHECK(conv_offset(0) == KvGeometry::kRingBytes && conv_offset(47) + KvGeometry::kConvAppBytes == KvGeometry::kRingBytes + KvGeometry::kConvBytes);
    CHECK(stream_slab_bytes(2 * 1024 * 1024) == 169869312);   // 162 MiB
    CHECK(stream_slab_bytes(1) == KvGeometry::kRingBytes + KvGeometry::kConvBytes);
    CHECK(round_up(0, 8) == 0 && round_up(1, 8) == 8 && round_up(8, 8) == 8 && round_up(9, 8) == 16);
}

// The budget of docs/PRODUCT_PATH.md section 2.2 (values of the hardware README and of MODEL_FACTS.md).
static PoolBudget product_budget(int streams, int64_t chunk_rows, int64_t token_bytes) {
    PoolBudget b;
    b.free_bytes = 96640ll * 1024 * 1024;                              // largest block that one process can allocate
    b.weight_bytes = 19525870752ll - 636512256ll - 926318592ll;        // main file - vision tower - embedding table
    b.draft_bytes = 635795744ll;
    b.streams = streams;
    b.chunk_rows = chunk_rows;
    b.round_rows = 256;
    b.row_scratch_bytes = 355928;                                      // buffer list of the reference path, per row
    b.logit_row_bytes = 201024ll * 4;
    b.reserve_bytes = 256ll * 1024 * 1024;
    b.page_tokens = 256;
    b.token_bytes = token_bytes;
    return b;
}

static void test_plan() {
    // Small synthetic budget: 1,000 bytes free; fixed parts 100 + 50 + 2 * slab + scratch + 10.
    PoolBudget b;
    b.free_bytes = 2 * stream_slab_bytes(1) + 1000;
    b.weight_bytes = 100;
    b.draft_bytes = 50;
    b.streams = 2;
    b.chunk_rows = 4;
    b.round_rows = 8;
    b.row_scratch_bytes = 10;    // 8 rows * 10 = 80
    b.logit_row_bytes = 5;       // 8 rows * 5 = 40
    b.fixed_scratch_bytes = 20;
    b.reserve_bytes = 10;
    b.page_tokens = 4;
    b.token_bytes = 25;          // page = 100 bytes
    b.slab_align = 1;
    PoolPlan p = plan_pool(b);
    CHECK(p.ok);
    CHECK(p.stream_bytes == 2 * stream_slab_bytes(1));
    CHECK(p.scratch_bytes == 140);
    CHECK(p.fixed_bytes == 100 + 50 + p.stream_bytes + 140 + 10);
    CHECK(p.page_bytes == 100);
    CHECK(p.pages == 7 && p.pool_bytes == 700 && p.tokens == 28);   // 700 of the 700 bytes that are left
    b.chunk_rows = 16;   // the chunk is now larger than the round: 160 + 40 + 20 = 220; 620 left: 6 pages
    p = plan_pool(b);
    CHECK(p.ok && p.scratch_bytes == 220 && p.pages == 6 && p.tokens == 24);
    b.free_bytes = p.fixed_bytes + 99;   // less than one page left
    p = plan_pool(b);
    CHECK(!p.ok && p.pages == 0 && p.tokens == 0);
    b.free_bytes = 10;                   // the fixed parts do not fit
    p = plan_pool(b);
    CHECK(!p.ok && p.tokens == 0);
    PoolBudget bad = b;
    bad.streams = 0;
    CHECK_THROWS(plan_pool(bad));
    bad = b;
    bad.page_tokens = 0;
    CHECK_THROWS(plan_pool(bad));
    bad = b;
    bad.round_rows = -1;
    CHECK_THROWS(plan_pool(bad));

    // The product numbers (docs/PRODUCT_PATH.md, table of section 2.2).
    p = plan_pool(product_budget(16, 4096, 32768));
    CHECK(p.ok && p.pages == 9308 && p.tokens == 2382848);
    CHECK(p.stream_bytes == 16 * 169869312ll);
    CHECK(p.tokens >= 2100000);   // target of the stage
    p = plan_pool(product_budget(16, 8192, 32768));
    CHECK(p.ok && p.pages == 9134 && p.tokens == 2338304);
    p = plan_pool(product_budget(16, 2048, 32768));
    CHECK(p.ok && p.tokens == 2405120);
    p = plan_pool(product_budget(8, 4096, 32768));
    CHECK(p.ok && p.tokens == 2424320);
    // With one more global cache for the draft model (hypothesis): 36,864 bytes per position.
    p = plan_pool(product_budget(16, 4096, 36864));
    CHECK(p.ok && p.pages == 8274 && p.tokens == 2118144);
    p = plan_pool(product_budget(16, 8192, 36864));
    CHECK(p.ok && p.tokens == 2078464);
}

static void test_alloc_release() {
    KvPool pool(10, 4, 3);   // 10 pages of 4 positions, 3 stream slots
    CHECK(pool.check());
    CHECK(pool.page_tokens() == 4 && pool.max_streams() == 3);
    CHECK(pool.pages_for(0) == 0 && pool.pages_for(1) == 1 && pool.pages_for(4) == 1 && pool.pages_for(5) == 2);
    CHECK(pool.pages_admissible() == 10 && pool.tokens_admissible() == 40);
    const int a = pool.open_stream(8);   // 2 pages promised
    CHECK(a == 0 && pool.is_open(a) && pool.tokens(a) == 0 && pool.reserved_tokens(a) == 8);
    CHECK(pool.counters().pages_promised == 2 && pool.counters().pages_free == 10 && pool.pages_admissible() == 8);
    CHECK(pool.append(a, 1));
    CHECK(pool.tokens(a) == 1 && pool.page_table(a).size() == 1 && pool.page_table(a)[0] == 0);
    CHECK(pool.counters().pages_promised == 1 && pool.counters().pages_free == 9 && pool.pages_admissible() == 8);
    CHECK(pool.append(a, 3));   // fills page 0: no new page
    CHECK(pool.page_table(a).size() == 1 && pool.counters().page_allocs == 1);
    CHECK(pool.append(a, 1));   // position 4: page 1
    CHECK(pool.page_table(a).size() == 2 && pool.page_table(a)[1] == 1 && pool.counters().pages_promised == 0);
    CHECK(pool.page_of(a, 0) == 0 && pool.page_of(a, 3) == 0 && pool.page_of(a, 4) == 1);
    CHECK(pool.token_in_page(0) == 0 && pool.token_in_page(3) == 3 && pool.token_in_page(4) == 0 && pool.token_in_page(9) == 1);
    CHECK_THROWS(pool.page_of(a, 5));
    CHECK_THROWS(pool.page_of(a, -1));
    CHECK(pool.append(a, 0));   // nothing changes
    CHECK(pool.tokens(a) == 5);
    // Growth above the reservation uses free pages that are not promised.
    CHECK(pool.append(a, 8));   // 13 positions: 4 pages
    CHECK(pool.page_table(a).size() == 4 && pool.counters().pages_free == 6 && pool.counters().pages_promised == 0);
    CHECK(pool.check());
    // Truncate releases pages; the reservation is promised again.
    pool.truncate(a, 5);
    CHECK(pool.tokens(a) == 5 && pool.page_table(a).size() == 2 && pool.counters().pages_free == 8);
    pool.truncate(a, 4);
    CHECK(pool.page_table(a).size() == 1 && pool.counters().pages_free == 9 && pool.counters().pages_promised == 1);
    pool.truncate(a, 0);
    CHECK(pool.page_table(a).empty() && pool.counters().pages_free == 10 && pool.counters().pages_promised == 2);
    CHECK_THROWS(pool.truncate(a, 1));
    CHECK_THROWS(pool.truncate(a, -1));
    CHECK(pool.check());
    CHECK(pool.append(a, 6));
    pool.close_stream(a);
    CHECK(!pool.is_open(a) && pool.counters().pages_free == 10 && pool.counters().pages_promised == 0 && pool.counters().tokens == 0);
    CHECK(pool.counters().streams_open == 0 && pool.counters().page_allocs == pool.counters().page_frees);
    CHECK(pool.counters().pages_used_peak == 4);
    CHECK_THROWS(pool.close_stream(a));
    CHECK_THROWS(pool.tokens(7));
    CHECK_THROWS(pool.append(a, 1));
    CHECK(pool.check());
    // Bad arguments.
    const int b = pool.open_stream(0);
    CHECK(b == 0);
    CHECK_THROWS(pool.append(b, -1));
    CHECK_THROWS(pool.open_stream(-1));
    CHECK_THROWS(KvPool(0, 4, 1));
    CHECK_THROWS(KvPool(4, 0, 1));
    CHECK_THROWS(KvPool(4, 4, 0));
    CHECK(pool.refcount(0) == 0);
    CHECK_THROWS(pool.refcount(10));
}

static void test_admission_and_pool_full() {
    KvPool pool(10, 4, 3);
    const int a = pool.open_stream(24);   // 6 pages
    const int b = pool.open_stream(16);   // 4 pages
    CHECK(a == 0 && b == 1 && pool.pages_admissible() == 0 && pool.tokens_admissible() == 0);
    CHECK(pool.open_stream(1) == -1);     // no page left to promise
    CHECK(pool.counters().rejected == 1 && pool.counters().admitted == 2);
    const int z = pool.open_stream(0);    // a reservation of 0 needs no page
    CHECK(z == 2);
    CHECK(pool.open_stream(0) == -1);     // no stream slot left
    CHECK(pool.counters().rejected == 2 && pool.tokens_admissible() == 0);
    // Each admitted stream reaches its reservation, in any order.
    CHECK(pool.append(b, 16));
    CHECK(pool.append(a, 24));
    CHECK(pool.counters().pages_free == 0 && pool.counters().pages_promised == 0);
    // Pool full: growth above the reservation fails and changes nothing.
    CHECK(!pool.append(a, 1));
    CHECK(!pool.append(z, 1));
    CHECK(pool.counters().pool_full == 2 && pool.tokens(a) == 24 && pool.tokens(z) == 0 && pool.check());
    // Release: after stream b closes, 4 pages are free again.
    pool.close_stream(b);
    CHECK(pool.counters().pages_free == 4 && pool.pages_admissible() == 4);
    CHECK(pool.append(z, 5));             // 2 pages above the reservation of z
    CHECK(pool.pages_admissible() == 2);
    const int c = pool.open_stream(9);    // 3 pages: refused
    CHECK(c == -1);
    const int d = pool.open_stream(8);    // 2 pages: admitted in the slot of b
    CHECK(d == 1 && pool.pages_admissible() == 0);
    CHECK(!pool.append(z, 4));            // would need a promised page
    CHECK(pool.append(z, 3));             // fills the last page of z: no new page
    CHECK(pool.append(d, 8));
    CHECK(pool.counters().pages_free == 0 && pool.check());
    // A partial growth above the reservation: 1 page promised, 2 needed, 0 admissible.
    pool.truncate(d, 4);
    CHECK(pool.counters().pages_promised == 1 && pool.counters().pages_free == 1);
    CHECK(!pool.append(d, 8));            // needs 2 pages, 1 is covered
    CHECK(pool.append(d, 4));
    CHECK(pool.check());
    pool.close_stream(a);
    pool.close_stream(d);
    pool.close_stream(z);
    CHECK(pool.counters().pages_free == 10 && pool.counters().tokens == 0 && pool.check());
}

static void test_fork_and_copy_on_write() {
    KvPool pool(12, 4, 4);
    const int a = pool.open_stream(10);
    CHECK(pool.append(a, 10));   // pages 0, 1, 2 (the last one holds 2 positions)
    PageCopy cp;
    // Fork at 10 positions: 2 full pages are shared, the partial page is copied.
    const int b = pool.fork(a, 10, 16, &cp);
    CHECK(b == 1 && pool.tokens(b) == 10 && pool.reserved_tokens(b) == 16);
    CHECK(pool.page_table(b).size() == 3 && pool.page_table(b)[0] == 0 && pool.page_table(b)[1] == 1 && pool.page_table(b)[2] == 3);
    CHECK(cp.src == 2 && cp.dst == 3 && cp.tokens == 2);
    CHECK(pool.refcount(0) == 2 && pool.refcount(1) == 2 && pool.refcount(2) == 1 && pool.refcount(3) == 1);
    CHECK(pool.counters().pages_shared == 2 && pool.counters().shared_page_refs == 2 && pool.counters().copy_pages == 1);
    CHECK(pool.counters().forks == 1 && pool.counters().tokens == 20 && pool.counters().pages_free == 8);
    CHECK(pool.counters().pages_promised == 1);   // b: 4 pages reserved, 3 held
    CHECK(pool.check());
    // Both streams grow without a copy: the shared pages are full.
    CHECK(pool.append(a, 3, &cp) && cp.src == -1);
    CHECK(pool.append(b, 6, &cp) && cp.src == -1);
    CHECK(pool.page_table(a).size() == 4 && pool.page_table(b).size() == 4);
    // Fork at a page boundary: no copy.
    const int c = pool.fork(a, 8, 8, &cp);
    CHECK(c == 2 && cp.src == -1 && pool.page_table(c).size() == 2 && pool.refcount(0) == 3 && pool.refcount(1) == 3);
    CHECK(pool.counters().pages_shared == 2 && pool.counters().copy_pages == 1);
    // Fork of 0 positions is a plain open.
    const int d = pool.fork(a, 0, 4, &cp);
    CHECK(d == 3 && cp.src == -1 && pool.tokens(d) == 0 && pool.page_table(d).empty());
    CHECK(pool.fork(a, 4, 4) == -1);   // no slot
    pool.close_stream(d);
    // The reservation of a fork is at least its start length.
    const int e = pool.fork(a, 13, 0);
    CHECK(e == 3 && pool.reserved_tokens(e) == 16 && pool.page_table(e).size() == 4);
    pool.close_stream(e);
    CHECK_THROWS(pool.fork(a, 14, 0));   // above the committed positions of a
    CHECK_THROWS(pool.fork(a, -1, 0));
    CHECK_THROWS(pool.fork(a, 1, -1));
    CHECK(pool.check());
    // Copy on write: c is cut into a shared page and grows again.
    pool.truncate(c, 6);
    CHECK(pool.page_table(c).size() == 2 && pool.refcount(1) == 3);
    CHECK(pool.append(c, 1, &cp));
    CHECK(cp.src == 1 && cp.tokens == 2 && cp.dst == pool.page_table(c)[1] && cp.dst != 1);
    CHECK(pool.refcount(1) == 2 && pool.refcount(cp.dst) == 1 && pool.counters().copy_pages == 3);
    CHECK(pool.append(c, 1, &cp) && cp.src == -1);   // the new page is not shared: no second copy
    CHECK(pool.check());
    // A cut at a page boundary needs no copy.
    pool.truncate(c, 4);
    CHECK(pool.append(c, 2, &cp) && cp.src == -1 && pool.refcount(0) == 3);
    // Closing the first owner keeps the shared pages for the others.
    pool.close_stream(a);
    CHECK(pool.refcount(0) == 2 && pool.refcount(1) == 1 && pool.refcount(2) == 0);
    CHECK(pool.counters().pages_shared == 1 && pool.check());
    pool.close_stream(b);
    pool.close_stream(c);
    CHECK(pool.counters().pages_free == 12 && pool.counters().pages_shared == 0 && pool.counters().tokens == 0 && pool.check());
    // Fork refused by the admission rule: the shared pages are free of cost, the others are not.
    KvPool small(4, 4, 3);
    const int s0 = small.open_stream(12);
    CHECK(small.append(s0, 12));                       // 3 pages, 1 free
    CHECK(small.fork(s0, 12, 20) == -1);               // 5 reserved - 3 shared = 2 > 1
    const int s1 = small.fork(s0, 12, 16);             // 4 reserved - 3 shared = 1
    CHECK(s1 == 1 && small.pages_admissible() == 0 && small.counters().rejected == 1);
    CHECK(small.fork(s0, 10, 0) == -1);                // the copy page of the partial tail is not admissible
    CHECK(small.append(s1, 4) && small.counters().pages_free == 0);
    // Copy on write with a full pool fails and changes nothing.
    small.truncate(s1, 2);
    // The 2 released shared pages did not come back, so the reservation of s1 is now 2 pages (1 held, 1 free).
    CHECK(small.counters().pages_free == 1 && small.counters().pages_promised == 1 && small.reserved_tokens(s1) == 8);
    CHECK(!small.append(s1, 1) && small.tokens(s1) == 2 && small.refcount(0) == 2 && small.check());
    small.close_stream(s0);
    CHECK(small.append(s1, 1));                        // page 0 is not shared now: no copy
    CHECK(small.counters().copy_pages == 0 && small.check());
}

// Random operations with the consistency check after each one.
static void test_random() {
    KvPool pool(64, 8, 6);
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&seed](int n) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<int>((seed >> 33) % static_cast<uint64_t>(n));
    };
    int fails = 0;
    for (int step = 0; step < 20000; ++step) {
        const int s = rnd(pool.max_streams());
        const int op = rnd(10);
        if (!pool.is_open(s)) {
            if (op < 5) {
                pool.open_stream(rnd(200));
            } else {
                const int src = rnd(pool.max_streams());
                if (pool.is_open(src)) pool.fork(src, rnd(static_cast<int>(pool.tokens(src)) + 1), rnd(200));
            }
        } else if (op < 6) {
            const int64_t before = pool.tokens(s), reserved = pool.reserved_tokens(s);
            const int n = rnd(40);
            PageCopy cp;
            const bool ok = pool.append(s, n, &cp);
            if (!ok && pool.tokens(s) != before) ++fails;
            // Growth inside the reservation always works when no shared page must be copied.
            if (!ok && before + n <= reserved && cp.src < 0 && before % pool.page_tokens() == 0) ++fails;
        } else if (op < 8) {
            pool.truncate(s, rnd(static_cast<int>(pool.tokens(s)) + 1));
        } else {
            pool.close_stream(s);
        }
        if (!pool.check()) {
            ++fails;
            break;
        }
    }
    CHECK(fails == 0);
    for (int s = 0; s < pool.max_streams(); ++s)
        if (pool.is_open(s)) pool.close_stream(s);
    CHECK(pool.check() && pool.counters().pages_free == 64 && pool.counters().tokens == 0 && pool.counters().pages_shared == 0);
    CHECK(pool.counters().page_allocs == pool.counters().page_frees && pool.counters().page_allocs > 0);
}

int main(int, char**) {
    test_geometry();
    test_plan();
    test_alloc_release();
    test_admission_and_pool_full();
    test_fork_and_copy_on_write();
    test_random();
    return test_result("test_kv_pool");
}
