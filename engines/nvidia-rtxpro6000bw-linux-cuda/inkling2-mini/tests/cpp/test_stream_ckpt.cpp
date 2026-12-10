// Host test of checkpoint and rewind of a stream slot (node C1, src/engine/batch_ckpt.cuh).
// Part 1: the pool arithmetic (ckpt_pool_rewind) with the page pool of the engine.
// Part 2: the engine statements (BatchCkpt) with a core that has host memory and a model of the page mapping.
// The device copy and the device wait are host statements here.
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

static int g_sync = 0;
static int64_t g_copied = 0;
#define MX_CKPT_COPY(dst, src, bytes) (g_copied += static_cast<int64_t>(bytes), (void)std::memcpy((dst), (src), static_cast<size_t>(bytes)))
#define MX_CKPT_SYNC() (++g_sync)
#include "engine/batch_ckpt.cuh"

#include "mini_test.hpp"

using namespace mx;

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Part 1.
struct PoolView {
    int64_t tokens = 0, reserved = 0, free = 0, promised = 0;
    std::vector<int32_t> table;
};
PoolView view(const KvPool& p, int s) {
    return PoolView{p.tokens(s), p.reserved_tokens(s), p.counters().pages_free, p.counters().pages_promised, p.page_table(s)};
}
bool same(const PoolView& a, const PoolView& b) {
    return a.tokens == b.tokens && a.reserved == b.reserved && a.free == b.free && a.promised == b.promised && a.table == b.table;
}

void test_pool_basic() {
    KvPool pool(64, 1024, 4);
    const int s = pool.open_stream(5000);
    CHECK(pool.append(s, 3000));
    const std::vector<int32_t> t3 = pool.page_table(s);
    int ns = -1;
    // Position inside a page: the 3 pages stay; a larger reservation.
    CHECK(ckpt_pool_rewind(pool, s, 2500, 9000, &ns));
    CHECK(ns == s && pool.tokens(ns) == 2500 && pool.page_table(ns) == t3 && pool.reserved_tokens(ns) == 9 * 1024 && pool.check());
    CHECK(pool.counters().pages_free == 61 && pool.counters().pages_promised == 6);
    // Position at a page limit: the third page goes back and comes again with the next positions.
    CHECK(ckpt_pool_rewind(pool, ns, 2048, 9000, &ns));
    CHECK(pool.page_table(ns).size() == 2 && pool.page_table(ns)[0] == t3[0] && pool.page_table(ns)[1] == t3[1] && pool.counters().pages_free == 62 && pool.check());
    CHECK(pool.append(ns, 1));
    CHECK(pool.page_table(ns) == t3);
    // A reservation below the kept positions becomes the kept positions.
    CHECK(ckpt_pool_rewind(pool, ns, 2049, 10, &ns));
    CHECK(pool.reserved_tokens(ns) == 3 * 1024 && pool.tokens(ns) == 2049 && pool.page_table(ns) == t3 && pool.counters().pages_promised == 0 && pool.check());
    // Position 0: no page stays.
    CHECK(ckpt_pool_rewind(pool, ns, 0, 0, &ns));
    CHECK(pool.page_table(ns).empty() && pool.tokens(ns) == 0 && pool.counters().pages_free == 64 && pool.check());
    CHECK_THROWS(ckpt_pool_rewind(pool, ns, 1, 0, &ns));     // more than the stream has
    CHECK_THROWS(ckpt_pool_rewind(pool, ns, -1, 0, &ns));
    CHECK_THROWS(ckpt_pool_rewind(pool, ns, 0, -1, &ns));
    CHECK_THROWS(ckpt_pool_rewind(pool, 3, 0, 0, &ns));      // not open
}

void test_pool_refuse_and_fit() {
    KvPool pool(16, 1024, 4);
    const int a = pool.open_stream(4096);
    CHECK(pool.append(a, 4096 + 1024));       // 5 pages, one above the reservation
    const int b = pool.open_stream(6 * 1024);  // promised 6; free 11
    CHECK(pool.append(b, 100));                // b holds 1, promised 5, free 10
    CHECK(pool.pages_admissible() == 5);
    int ns = -1;
    const PoolView va = view(pool, a), vb = view(pool, b);
    // a gives back 5 pages (promise 0): at most 10 pages are admissible for it.
    CHECK(!ckpt_pool_rewind(pool, a, 3000, 11 * 1024, &ns));
    CHECK(ns == -1 && same(va, view(pool, a)) && same(vb, view(pool, b)) && pool.check());
    CHECK(ckpt_pool_rewind(pool, a, 3000, 10 * 1024, &ns));
    CHECK(ns == a && pool.pages_admissible() == 0 && pool.tokens(a) == 3000 && pool.reserved_tokens(a) == 10 * 1024 && pool.check());
    CHECK(std::equal(pool.page_table(a).begin(), pool.page_table(a).end(), va.table.begin()));
    CHECK(pool.page_table(b) == vb.table && pool.tokens(b) == 100 && pool.reserved_tokens(b) == 6 * 1024);
    // Both streams can grow to their reservations.
    CHECK(pool.append(a, 10 * 1024 - 3000));
    CHECK(pool.append(b, 6 * 1024 - 100));
    CHECK(pool.counters().pages_free == 0 && pool.check());
    // A stream with a promise: the promise counts for the new reservation.
    KvPool p2(8, 1024, 2);
    const int c = p2.open_stream(8 * 1024);
    CHECK(p2.append(c, 1500));
    CHECK(!ckpt_pool_rewind(p2, c, 1500, 8 * 1024 + 1, &ns));
    CHECK(ckpt_pool_rewind(p2, c, 1500, 8 * 1024, &ns));
    CHECK(p2.reserved_tokens(ns) == 8 * 1024 && p2.check());
}

void test_pool_stream_number_and_shared() {
    KvPool pool(32, 1024, 4);
    const int s0 = pool.open_stream(1024), s1 = pool.open_stream(2048), s2 = pool.open_stream(2048);
    CHECK(pool.append(s0, 10));
    CHECK(pool.append(s1, 1500));
    CHECK(pool.append(s2, 2000));
    const PoolView v1 = view(pool, s1);
    const std::vector<int32_t> t2 = pool.page_table(s2);
    pool.close_stream(s0);
    int ns = -1;
    CHECK(ckpt_pool_rewind(pool, s2, 1100, 4096, &ns));
    CHECK(ns == 0 && !pool.is_open(s2) && pool.page_table(ns) == t2 && pool.tokens(ns) == 1100 && pool.check());   // the lowest free stream number
    CHECK(pool.page_table(s1) == v1.table && pool.tokens(s1) == v1.tokens && pool.reserved_tokens(s1) == v1.reserved);
    // A shared page: not supported (the engine makes no fork).
    const int f = pool.fork(s1, 1024, 2048);
    CHECK(f >= 0);
    CHECK_THROWS(ckpt_pool_rewind(pool, s1, 1024, 2048, &ns));
    CHECK_THROWS(ckpt_pool_rewind(pool, f, 1024, 2048, &ns));
    CHECK(pool.check());
}

// Random operations on 6 streams against a model of the page tables.
void test_pool_random() {
    std::mt19937 rng(20261210);
    KvPool pool(40, 1024, 6);
    std::vector<int> open;
    int rewinds = 0, refused = 0, moved = 0;
    bool ok = true;
    for (int step = 0; step < 4000 && ok; ++step) {
        const int op = static_cast<int>(rng() % 10);
        if (op < 2 && open.size() < 6) {
            const int s = pool.open_stream(static_cast<int64_t>(rng() % 9000));
            if (s >= 0) open.push_back(s);
        } else if (op < 6 && !open.empty()) {
            pool.append(open[rng() % open.size()], static_cast<int64_t>(rng() % 1500));
        } else if (op < 7 && !open.empty()) {
            const size_t i = rng() % open.size();
            pool.close_stream(open[i]);
            open.erase(open.begin() + static_cast<long>(i));
        } else if (!open.empty()) {
            const size_t i = rng() % open.size();
            const int s = open[i];
            std::map<int, PoolView> before;
            for (int o : open) before[o] = view(pool, o);
            const int64_t keep = pool.tokens(s) == 0 ? 0 : static_cast<int64_t>(rng() % static_cast<uint64_t>(pool.tokens(s) + 1));
            const int64_t reserve = static_cast<int64_t>(rng() % 20000);
            int ns = -1;
            if (ckpt_pool_rewind(pool, s, keep, reserve, &ns)) {
                ++rewinds;
                moved += ns != s;
                open[i] = ns;
                const std::vector<int32_t>& t = pool.page_table(ns);
                ok = ok && pool.tokens(ns) == keep && static_cast<int64_t>(t.size()) == pool.pages_for(keep) && std::equal(t.begin(), t.end(), before[s].table.begin());
                ok = ok && pool.reserved_tokens(ns) == pool.pages_for(std::max(keep, reserve)) * 1024;
                for (int o : open)
                    if (o != ns) ok = ok && pool.page_table(o) == before[o].table && pool.tokens(o) == before[o].tokens && pool.reserved_tokens(o) == before[o].reserved;
                // The promise holds: the stream can grow to its reservation, and it goes back to the kept positions.
                const int64_t r = pool.reserved_tokens(ns);
                ok = ok && pool.append(ns, r - keep) && pool.check();
                pool.truncate(ns, keep);
            } else {
                ++refused;
                for (int o : open) ok = ok && same(before[o], view(pool, o));
            }
        }
        ok = ok && pool.check();
        // No page is in two tables.
        std::vector<char> used(40, 0);
        for (int o : open)
            for (int32_t p : pool.page_table(o)) {
                ok = ok && !used[static_cast<size_t>(p)];
                used[static_cast<size_t>(p)] = 1;
            }
    }
    CHECK(ok);
    CHECK(rewinds > 200 && refused > 20 && moved > 5);
}

// A pool that does not behave as KvPool: the function must see it.
struct BadPool {
    KvPool real{8, 1024, 2};
    bool refuse_open = false, refuse_append = false, wrong_order = false;
    std::vector<int32_t> fake;
    int64_t page_tokens() const { return real.page_tokens(); }
    int64_t pages_for(int64_t t) const { return real.pages_for(t); }
    int64_t pages_admissible() const { return real.pages_admissible(); }
    int64_t tokens(int s) const { return real.tokens(s); }
    int64_t reserved_tokens(int s) const { return real.reserved_tokens(s); }
    int refcount(int32_t p) const { return real.refcount(p); }
    const std::vector<int32_t>& page_table(int s) const { return wrong_order && !fake.empty() ? fake : real.page_table(s); }
    void truncate(int s, int64_t t) { real.truncate(s, t); }
    void close_stream(int s) { real.close_stream(s); }
    int open_stream(int64_t r) { return refuse_open ? -1 : real.open_stream(r); }
    bool append(int s, int64_t n) {
        if (refuse_append) return false;
        const bool ok = real.append(s, n);
        if (wrong_order) {
            fake = real.page_table(s);
            std::reverse(fake.begin(), fake.end());
        }
        return ok;
    }
};
void test_pool_checks_the_order() {
    for (int kind = 0; kind < 3; ++kind) {
        BadPool p;
        const int s = p.real.open_stream(4096);
        CHECK(p.real.append(s, 3000));
        p.refuse_open = kind == 0;
        p.refuse_append = kind == 1;
        p.wrong_order = kind == 2;
        int ns = -1;
        CHECK_THROWS(ckpt_pool_rewind(p, s, 2500, 4096, &ns));
    }
    BadPool good;
    const int s = good.real.open_stream(4096);
    CHECK(good.real.append(s, 3000));
    int ns = -1;
    CHECK(ckpt_pool_rewind(good, s, 2500, 4096, &ns));
}

// ---------------------------------------------------------------------------------------------------------------
// Part 2: a core with the members of BatchCore that BatchCkpt uses, with the statements of BatchCore::open, grow
// and release for the pool and the page mapping.
struct FakeDraft {
    static constexpr int64_t kLocalSlot = 96;   // elements per slot
    static constexpr int DD = 12;
    uint16_t *loc = nullptr, *frnn = nullptr;
};
struct FakeAlloc {
    std::vector<std::unique_ptr<char[]>> mem;
    uint64_t alloc_bytes = 0;
    template <class T>
    T* alloc(size_t n) {
        mem.emplace_back(new char[n * sizeof(T)]());
        alloc_bytes += n * sizeof(T);
        return reinterpret_cast<T*>(mem.back().get());
    }
};
struct FakeCore;
struct FakeVmm {
    FakeCore* owner = nullptr;
    bool fail = false;
    std::string w = "cuMemUnmap failed";
    bool unmap(char* va, int64_t bytes);
    const std::string& why() const { return w; }
};
struct FakeCore {
    using DraftBatch = FakeDraft;
    struct Slot {
        bool open = false;
        int stream = -1;
        int64_t pos = 0;
        int64_t mapped = 0;
    };
    struct Run {
        int slot = 0, t0 = 0, len = 0;
    };
    StreamLayout lay;
    FakeAlloc core;
    FakeVmm vmm;
    bool mapped = true;
    char* slab = nullptr;
    char* glob = nullptr;
    std::unique_ptr<KvPool> pool;
    std::vector<Slot> slots;
    std::unique_ptr<FakeDraft> draft;
    std::vector<Run> runs;
    bool runs_open = false;
    BatchCkpt ckpt;
    std::map<int64_t, int32_t> blocks;   // block address (offset in the global region) -> pool page
    int unmaps = 0;

    FakeCore(int streams, int64_t ctx, int64_t pages, bool with_ckpt, bool mapped_) : mapped(mapped_) {
        lay = StreamLayout::make(streams, ctx, 1024);
        if (with_ckpt) ckpt.init(core, lay);
        slab = core.alloc<char>(static_cast<size_t>(lay.slab_bytes()));
        static char base[16];
        glob = base;   // only offsets from this address are used
        vmm.owner = this;
        pool = std::make_unique<KvPool>(pages, 1024, streams);
        slots.resize(static_cast<size_t>(streams));
    }
    Slot& open_slot(int s) {
        if (s < 0 || s >= lay.streams || !slots[static_cast<size_t>(s)].open) throw std::runtime_error("the slot is not open");
        return slots[static_cast<size_t>(s)];
    }
    bool open(int s, int64_t reserve) {
        const int st = pool->open_stream(reserve);
        if (st < 0) return false;
        slots[static_cast<size_t>(s)] = Slot{true, st, 0, 0};
        return true;
    }
    void grow(int s, int64_t count) {
        Slot& sl = open_slot(s);
        if (!pool->append(sl.stream, count)) throw std::runtime_error("pool full");
        sl.pos += count;
        const std::vector<int32_t>& table = pool->page_table(sl.stream);
        if (mapped)
            for (int64_t i = sl.mapped; i < static_cast<int64_t>(table.size()); ++i)
                for (int k = 0; k < StreamLayout::kBlocksPerPage; ++k) {
                    const int64_t off = lay.glob_off(s) + lay.block_off(k / 2, k % 2, i);
                    if (blocks.count(off)) throw std::logic_error("a block is mapped at a used address");
                    blocks[off] = table[static_cast<size_t>(i)];
                }
        sl.mapped = static_cast<int64_t>(table.size());
    }
    void release(int s) {
        Slot& sl = open_slot(s);
        if (mapped)
            for (int64_t i = 0; i < sl.mapped; ++i)
                for (int k = 0; k < StreamLayout::kBlocksPerPage; ++k) blocks.erase(lay.glob_off(s) + lay.block_off(k / 2, k % 2, i));
        pool->close_stream(sl.stream);
        sl = Slot{};
        ckpt.drop(s);
    }
    // The mapping is that of the page tables: each page of each open slot at its 16 addresses, and no other block.
    bool mapping_ok() const {
        size_t want = 0;
        std::map<int32_t, int> owner;
        for (int s = 0; s < lay.streams; ++s) {
            const Slot& sl = slots[static_cast<size_t>(s)];
            if (!sl.open) continue;
            const std::vector<int32_t>& table = pool->page_table(sl.stream);
            if (sl.mapped != static_cast<int64_t>(table.size()) || sl.pos != pool->tokens(sl.stream)) return false;
            for (size_t i = 0; i < table.size(); ++i) {
                if (owner.count(table[i])) return false;
                owner[table[i]] = s;
                for (int k = 0; k < StreamLayout::kBlocksPerPage; ++k) {
                    const auto it = blocks.find(lay.glob_off(s) + lay.block_off(k / 2, k % 2, static_cast<int64_t>(i)));
                    if (it == blocks.end() || it->second != table[i]) return false;
                    ++want;
                }
            }
        }
        return want == blocks.size() && pool->check();
    }
    char* slab_of(int s) { return slab + lay.slab_off(s); }
};
bool FakeVmm::unmap(char* va, int64_t bytes) {
    if (fail) return false;
    const int64_t off = va - owner->glob;
    if (bytes != owner->lay.block_bytes() || !owner->blocks.count(off)) return false;
    owner->blocks.erase(off);
    ++owner->unmaps;
    return true;
}

uint64_t sum(const char* p, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 1099511628211ull;
    }
    return h;
}
void fill(char* p, int64_t n, uint64_t seed) {
    for (int64_t i = 0; i + 8 <= n; i += 8) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        std::memcpy(p + i, &seed, 8);
    }
}
// Writes that a row makes in a slab: a ring slot of each local application and side, and the convolution state.
void scribble(FakeCore& c, int s, int64_t pos, char v) {
    char* sb = c.slab_of(s);
    for (int a = 0; a < KvGeometry::kLocalApps; ++a)
        for (int side = 0; side < 2; ++side) std::memset(sb + ring_offset(a, side) + (pos % Model::kWindow) * KvGeometry::kSideBytes, v, static_cast<size_t>(KvGeometry::kSideBytes));
    std::memset(sb + conv_offset(0), v, static_cast<size_t>(KvGeometry::kConvBytes));
}

void test_engine() {
    const int64_t state = KvGeometry::kRingBytes + KvGeometry::kConvBytes;
    {
        FakeCore off(2, 4096, 6, false, true);
        CHECK(off.open(0, 100));
        CHECK_THROWS(off.ckpt.checkpoint(off, 0));
        CHECK_THROWS(off.ckpt.rewind(off, 0, 100));
        CHECK(off.ckpt.position(0) == -1);
        off.release(0);   // drop() with no checkpoints
    }
    FakeCore c(2, 4096, 6, true, true);
    CHECK(c.ckpt.on && c.ckpt.shadow_bytes == 2 * c.lay.slab_stride && c.ckpt.slab_copy == state && state <= c.lay.slab_stride);
    CHECK(c.core.alloc_bytes == static_cast<uint64_t>(4 * c.lay.slab_stride));   // the shadow slabs are in the count of the memory plan
    CHECK(c.ckpt.position(0) == -1 && c.ckpt.position(-1) == -1 && c.ckpt.position(2) == -1);
    CHECK_THROWS(c.ckpt.checkpoint(c, 0));   // not open
    CHECK_THROWS(c.ckpt.checkpoint(c, 5));
    fill(c.slab, c.lay.slab_bytes(), 7);
    CHECK(c.open(0, 3000));
    CHECK(c.open(1, 1024));
    c.grow(1, 500);
    CHECK_THROWS(c.ckpt.rewind(c, 0, 3000));   // no checkpoint
    c.grow(0, 1500);
    const uint64_t s0 = sum(c.slab_of(0), state), s1 = sum(c.slab_of(1), c.lay.slab_stride);
    const int sync0 = g_sync;
    c.ckpt.checkpoint(c, 0);
    CHECK(c.ckpt.position(0) == 1500 && c.ckpt.position(1) == -1 && g_sync > sync0 && c.ckpt.checkpoints == 1 && c.ckpt.draft_shadow_bytes == 0);
    // 700 rows after the checkpoint: a third page; the rings and the convolution state change.
    for (int64_t p = 1500; p < 2200; p += 50) scribble(c, 0, p, static_cast<char>(p));
    c.slab_of(0)[state - 1] ^= 0x55;
    c.slab_of(0)[0] ^= 0x55;
    c.grow(0, 700);
    CHECK(c.slots[0].mapped == 3 && c.mapping_ok());
    const uint64_t dirty = sum(c.slab_of(0), state);
    CHECK(dirty != s0);
    // Refused: above stream_ctx.
    CHECK(!c.ckpt.rewind(c, 0, 4097));
    CHECK(c.slots[0].pos == 2200 && sum(c.slab_of(0), state) == dirty && c.mapping_ok() && c.unmaps == 0 && c.ckpt.refused == 1 && c.ckpt.rewinds == 0);
    CHECK_THROWS(c.ckpt.rewind(c, 0, -1));
    // Rewind: the slab is that of the checkpoint, the third page is unmapped and free, slot 1 has no change.
    const std::vector<int32_t> t0 = c.pool->page_table(c.slots[0].stream);
    CHECK(c.ckpt.rewind(c, 0, 3500));
    CHECK(c.slots[0].pos == 1500 && sum(c.slab_of(0), state) == s0 && sum(c.slab_of(1), c.lay.slab_stride) == s1);
    CHECK(c.unmaps == 16 && c.ckpt.unmapped_blocks == 16 && c.slots[0].mapped == 2 && c.mapping_ok());
    CHECK(c.pool->tokens(c.slots[0].stream) == 1500 && c.pool->reserved_tokens(c.slots[0].stream) == 4 * 1024 && c.pool->counters().pages_free == 3);
    CHECK(c.pool->page_table(c.slots[0].stream)[0] == t0[0] && c.pool->page_table(c.slots[0].stream)[1] == t0[1]);
    CHECK(c.ckpt.position(0) == 1500 && c.ckpt.rewinds == 1 && c.ckpt.last_rewind_ms >= 0);
    // The next rows map the page again; a second rewind to the same checkpoint; then with no row after it.
    scribble(c, 0, 1500, 3);
    c.grow(0, 2000);
    CHECK(c.mapping_ok() && c.slots[0].mapped == 4);
    CHECK(c.ckpt.rewind(c, 0, 1500));
    CHECK(c.slots[0].pos == 1500 && sum(c.slab_of(0), state) == s0 && c.unmaps == 16 + 32 && c.mapping_ok());
    CHECK(c.ckpt.rewind(c, 0, 1500));
    CHECK(c.slots[0].pos == 1500 && sum(c.slab_of(0), state) == s0 && c.unmaps == 48 && c.mapping_ok());
    // A new checkpoint replaces the old one.
    scribble(c, 0, 1500, 9);
    c.grow(0, 1000);
    const uint64_t s2 = sum(c.slab_of(0), state);
    c.ckpt.checkpoint(c, 0);
    CHECK(c.ckpt.position(0) == 2500);
    scribble(c, 0, 2500, 11);
    c.grow(0, 600);
    CHECK(c.ckpt.rewind(c, 0, 0));
    CHECK(c.slots[0].pos == 2500 && sum(c.slab_of(0), state) == s2 && c.pool->reserved_tokens(c.slots[0].stream) == 3 * 1024 && c.mapping_ok());
    // The pool refuses: slot 1 takes the free pages as its reservation.
    c.release(1);
    CHECK(c.open(1, 3 * 1024));
    c.grow(1, 10);
    const std::vector<int32_t> t1 = c.pool->page_table(c.slots[1].stream);
    CHECK(!c.ckpt.rewind(c, 0, 3 * 1024 + 1));
    CHECK(c.slots[0].pos == 2500 && c.mapping_ok());
    CHECK(c.ckpt.rewind(c, 0, 3 * 1024));
    CHECK(c.pool->page_table(c.slots[1].stream) == t1 && c.mapping_ok());
    // A verify round of the slot that is not committed: no checkpoint and no rewind. A run of another slot: no limit.
    c.runs = {FakeCore::Run{0, 0, 3}};
    c.runs_open = true;
    CHECK_THROWS(c.ckpt.checkpoint(c, 0));
    CHECK_THROWS(c.ckpt.rewind(c, 0, 3000));
    c.runs = {FakeCore::Run{1, 0, 3}};
    CHECK(c.ckpt.rewind(c, 0, 3000));
    c.ckpt.checkpoint(c, 0);
    c.runs_open = false;
    // A slot below its checkpoint is a logic error.
    c.slots[0].pos = 100;
    CHECK_THROWS(c.ckpt.rewind(c, 0, 3000));
    c.slots[0].pos = 2500;
    // The draft model: a checkpoint from before it can not be used; a new one holds its rings and f_rnn.
    c.draft = std::make_unique<FakeDraft>();
    c.draft->loc = c.core.alloc<uint16_t>(2 * FakeDraft::kLocalSlot);
    c.draft->frnn = c.core.alloc<uint16_t>(2 * FakeDraft::DD);
    CHECK_THROWS(c.ckpt.rewind(c, 0, 3000));
    for (int i = 0; i < 2 * FakeDraft::kLocalSlot; ++i) c.draft->loc[i] = static_cast<uint16_t>(i + 1);
    for (int i = 0; i < 2 * FakeDraft::DD; ++i) c.draft->frnn[i] = static_cast<uint16_t>(1000 + i);
    c.ckpt.checkpoint(c, 0);
    CHECK(c.ckpt.draft_shadow_bytes == 2 * (FakeDraft::kLocalSlot + FakeDraft::DD) * 2);
    c.ckpt.checkpoint(c, 0);   // the shadows are allocated one time
    CHECK(c.ckpt.draft_shadow_bytes == 2 * (FakeDraft::kLocalSlot + FakeDraft::DD) * 2);
    for (int i = 0; i < 2 * FakeDraft::kLocalSlot; ++i) c.draft->loc[i] = 7;
    for (int i = 0; i < 2 * FakeDraft::DD; ++i) c.draft->frnn[i] = 8;
    c.grow(0, 5);
    CHECK(c.ckpt.rewind(c, 0, 3000));
    bool d_ok = true;
    for (int i = 0; i < 2 * FakeDraft::kLocalSlot; ++i) d_ok = d_ok && c.draft->loc[i] == (i < FakeDraft::kLocalSlot ? static_cast<uint16_t>(i + 1) : 7);
    for (int i = 0; i < 2 * FakeDraft::DD; ++i) d_ok = d_ok && c.draft->frnn[i] == (i < FakeDraft::DD ? static_cast<uint16_t>(1000 + i) : 8);
    CHECK(d_ok && c.slots[0].pos == 2500 && c.mapping_ok());
    // Slot 1 with the draft model (the second half of the shadows).
    c.ckpt.checkpoint(c, 1);
    c.draft->loc[FakeDraft::kLocalSlot] = 99;
    c.draft->frnn[FakeDraft::DD] = 99;
    CHECK(c.ckpt.rewind(c, 1, 10));
    CHECK(c.draft->loc[FakeDraft::kLocalSlot] == 7 && c.draft->frnn[FakeDraft::DD] == 8 && c.draft->loc[0] == 1);
    // An unmap error of the driver is an error of the call.
    c.grow(0, 600);
    c.vmm.fail = true;
    CHECK_THROWS(c.ckpt.rewind(c, 0, 3000));
    c.vmm.fail = false;
    // release drops the checkpoint.
    c.release(1);
    CHECK(c.ckpt.position(1) == -1);
    CHECK_THROWS(c.ckpt.rewind(c, 1, 10));   // not open
    CHECK(c.open(1, 0));
    CHECK_THROWS(c.ckpt.rewind(c, 1, 10));   // open, no checkpoint
    CHECK(g_copied > 0);
}

// Fixed regions (no page mapping): rewind makes no unmap call.
void test_engine_fixed() {
    FakeCore c(1, 4096, 4, true, false);
    CHECK(c.open(0, 4096));
    c.grow(0, 1000);
    c.ckpt.checkpoint(c, 0);
    c.grow(0, 2000);
    CHECK(c.ckpt.rewind(c, 0, 4096));
    CHECK(c.unmaps == 0 && c.ckpt.unmapped_blocks == 0 && c.slots[0].pos == 1000 && c.pool->tokens(c.slots[0].stream) == 1000 && c.pool->check());
    c.grow(0, 3096);
    CHECK(c.slots[0].pos == 4096);
}

}  // namespace

int main() {
    test_pool_basic();
    test_pool_refuse_and_fit();
    test_pool_stream_number_and_shared();
    test_pool_random();
    test_pool_checks_the_order();
    test_engine();
    test_engine_fixed();
    return test_result("test_stream_ckpt");
}
