// Unit tests of the two scheduler-stall fixes (CPU only, host memory backend, temporary SSD directories):
//   1. Cache-hit admission with SSD data: SsdCacheStore::read_blocks_staged, PrefixCache::acquire_prefix_async /
//      restore_read / restore_pump / restore_cancel / restore_finish, PrefixRestoreRunner.
//   2. Response streams: StreamOutbox and pump_stream over loopback sockets (the scheduler thread never waits
//      for a client; a client that does not read is cancelled at the limit).
// `--bench <blocks> <reps>` measures the admission path in isolation: synchronous acquire_prefix against the
// asynchronous restore with an idle owner thread and with an owner thread that runs 100 ms rounds.
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "server/prefix_restore_runner.hpp"
#include "server/stream_outbox.hpp"
#include "server/stream_socket.hpp"
#include "test_config_fixture.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using TestSock = SOCKET;
static void test_close_sock(TestSock s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using TestSock = int;
static void test_close_sock(TestSock s) { ::close(s); }
#endif

using namespace ink4060;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

void fill_pattern(void* ptr, size_t bytes, uint64_t seed) {
    auto* p = static_cast<uint8_t*>(ptr);
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        p[i] = static_cast<uint8_t>(x & 0xffu);
    }
}

bool verify_pattern(const void* ptr, size_t bytes, uint64_t seed) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if (p[i] != static_cast<uint8_t>(x & 0xffu)) return false;
    }
    return true;
}

fs::path make_temp_dir(const std::string& suffix) {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / fs::path("ink4060_stall_" + std::to_string(now_ns) + "_" + suffix);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

std::string path_str(const fs::path& p) {
#if defined(_WIN32)
    auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
    return p.string();
#endif
}

constexpr uint64_t kBlockSeed = 0xB10C0000ULL;
constexpr uint64_t kConvSeed = 0xC0A70000ULL;
constexpr uint64_t kSwaSeed = 0x5AA00000ULL;

// One prefix on SSD: `n_blocks` blocks with a checkpoint at the end and, if mid_blocks > 0, one more checkpoint
// after mid_blocks blocks. Block b holds pattern kBlockSeed + salt + b.
struct Fixture {
    KvLayout layout;
    fs::path root;
    std::string root_str;
    SsdNamespaceKey ns;
    size_t n_blocks = 0;
    size_t mid_blocks = 0;
    uint64_t salt = 0;
    std::vector<int32_t> prompt;

    std::vector<int32_t> prefix(size_t blocks) const {
        return std::vector<int32_t>(prompt.begin(), prompt.begin() + static_cast<ptrdiff_t>(blocks * kKvBlockTokens));
    }
};

void fill_slot(const KvLayout& layout, ActiveLocalSlot* slot, int pos, uint64_t salt) {
    slot->current_pos = pos;
    fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, kConvSeed + salt);
    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
    const int tail = std::min(pos, layout.sliding_window);
    for (int lv = 0; lv < layout.num_local_visits; ++lv) {
        fill_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + static_cast<size_t>(lv) * stride,
                     static_cast<size_t>(tail) * tok_bytes, kSwaSeed + salt + static_cast<uint64_t>(lv));
    }
}

bool verify_slot(const KvLayout& layout, const ActiveLocalSlot* slot, int pos, uint64_t salt) {
    if (slot->current_pos != pos) return false;
    if (!verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, kConvSeed + salt)) return false;
    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
    const int tail = std::min(pos, layout.sliding_window);
    for (int lv = 0; lv < layout.num_local_visits; ++lv) {
        if (!verify_pattern(static_cast<const uint8_t*>(slot->swa_rings_vram) + static_cast<size_t>(lv) * stride,
                            static_cast<size_t>(tail) * tok_bytes, kSwaSeed + salt + static_cast<uint64_t>(lv))) {
            return false;
        }
    }
    return true;
}

bool build_fixture(Fixture& fx, const KvLayout& layout, const std::string& name, size_t n_blocks, size_t mid_blocks,
                   uint64_t salt, uint64_t ns_lo) {
    fx.layout = layout;
    fx.root = make_temp_dir(name);
    fx.root_str = path_str(fx.root);
    fx.ns = compute_ssd_namespace_key(ns_lo, 0x57A11F1CULL, layout);
    fx.n_blocks = n_blocks;
    fx.mid_blocks = mid_blocks;
    fx.salt = salt;
    fx.prompt.resize(n_blocks * kKvBlockTokens);
    for (size_t i = 0; i < fx.prompt.size(); ++i) fx.prompt[i] = static_cast<int32_t>(1000 + salt * 7 + i);

    auto backend = std::make_shared<HostMemoryBackend>();
    DynamicKvPool pool(layout, (n_blocks + 2) * layout.global_block_bytes(), 1, backend);
    auto ssd = std::make_shared<SsdCacheStore>();
    if (!ssd->open(fx.root_str, 4ULL * 1024 * 1024 * 1024, fx.ns, layout)) return false;
    PrefixCache cache(pool, 512ULL * 1024 * 1024);
    cache.attach_ssd_store(ssd, true);

    SequenceKvState seq;
    seq.seq_id = 1;
    seq.local_slot_id = pool.acquire_local_slot();
    const int total = static_cast<int>(n_blocks * kKvBlockTokens);
    if (!seq.ensure_capacity(pool, total)) return false;
    for (size_t b = 0; b < n_blocks; ++b) {
        fill_pattern(pool.vram_block_ptr(seq.global_blocks[b]), layout.global_block_bytes(), kBlockSeed + salt + b);
    }
    ActiveLocalSlot* slot = pool.local_slot(seq.local_slot_id);
    if (mid_blocks > 0) {
        const int mid = static_cast<int>(mid_blocks * kKvBlockTokens);
        seq.num_tokens = mid;
        fill_slot(layout, slot, mid, salt + 0x100);
        if (cache.insert_checkpoint(fx.prefix(mid_blocks), seq) != mid) return false;
    }
    seq.num_tokens = total;
    fill_slot(layout, slot, total, salt);
    if (cache.insert_checkpoint(fx.prompt, seq) != total) return false;
    seq.release_all(pool);
    cache.flush_ssd();
    return true;
}

// A copy of a fixture in a new directory, for a test that writes to the SSD store.
Fixture clone_fixture(const Fixture& fx, const std::string& name) {
    Fixture c = fx;
    c.root = make_temp_dir(name);
    c.root_str = path_str(c.root);
    std::error_code ec;
    fs::copy(fx.root, c.root, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    return c;
}

// A server session on a fixture directory: at the start all nodes of the fixture are SSD_OFFLOADED.
// Host backend whose pinned-RAM allocations of one size range can fail (after `allow` good ones).
class FaultBackend final : public MemoryBackend {
public:
    size_t fail_min = SIZE_MAX, fail_max = 0;
    int allow = 0;
    void* alloc_vram(size_t bytes) override { return inner_.alloc_vram(bytes); }
    void free_vram(void* ptr) override { inner_.free_vram(ptr); }
    void* alloc_pinned_ram(size_t bytes) override {
        if (bytes >= fail_min && bytes <= fail_max) {
            if (allow <= 0) return nullptr;
            --allow;
        }
        return inner_.alloc_pinned_ram(bytes);
    }
    void free_pinned_ram(void* ptr) override { inner_.free_pinned_ram(ptr); }
    void copy_d2h(void* dst, const void* src, size_t bytes) override { inner_.copy_d2h(dst, src, bytes); }
    void copy_h2d(void* dst, const void* src, size_t bytes) override { inner_.copy_h2d(dst, src, bytes); }
    void copy_d2d(void* dst, const void* src, size_t bytes) override { inner_.copy_d2d(dst, src, bytes); }
    void zero_vram(void* ptr, size_t bytes) override { inner_.zero_vram(ptr, bytes); }

private:
    HostMemoryBackend inner_;
};

struct Session {
    std::shared_ptr<MemoryBackend> backend;
    std::unique_ptr<DynamicKvPool> pool;
    std::shared_ptr<SsdCacheStore> ssd = std::make_shared<SsdCacheStore>();
    std::unique_ptr<PrefixCache> cache;
    bool ok = false;

    Session(const Fixture& fx, size_t pool_blocks, size_t slots, size_t ram_budget = 512ULL * 1024 * 1024,
            uint64_t ssd_budget = 4ULL * 1024 * 1024 * 1024, std::shared_ptr<MemoryBackend> be = nullptr)
        : backend(be ? std::move(be) : std::make_shared<HostMemoryBackend>()) {
        pool = std::make_unique<DynamicKvPool>(fx.layout, pool_blocks * fx.layout.global_block_bytes(), slots, backend);
        if (!ssd->open(fx.root_str, ssd_budget, fx.ns, fx.layout)) return;
        cache = std::make_unique<PrefixCache>(*pool, ram_budget);
        ok = (cache->attach_ssd_store(ssd, true) == fx.n_blocks);
    }
    SequenceKvState new_seq(uint64_t id) {
        SequenceKvState s;
        s.seq_id = id;
        s.local_slot_id = pool->acquire_local_slot();
        return s;
    }
};

bool blocks_match(const Fixture& fx, DynamicKvPool& pool, const SequenceKvState& seq, size_t n) {
    if (seq.global_blocks.size() != n) return false;
    for (size_t b = 0; b < n; ++b) {
        if (!verify_pattern(pool.vram_block_ptr(seq.global_blocks[b]), fx.layout.global_block_bytes(),
                            kBlockSeed + fx.salt + b)) {
            return false;
        }
    }
    return true;
}

// Runs the read on a thread and the pump on this thread until the restore has ended.
void run_restore(PrefixCache& cache, PrefixRestore& r) {
    std::thread io([&r]() { PrefixCache::restore_read(r); });
    while (!cache.restore_pump(r)) std::this_thread::yield();
    io.join();
}

// Waits until the I/O thread has filled all stage buffers and so can not continue without restore_pump.
bool wait_io_blocked(PrefixRestore& r) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    for (;;) {
        {
            std::lock_guard<std::mutex> lk(r.mu);
            if (r.io_done) return false;
            if (r.ready.size() == r.stage_bufs.size()) return true;
        }
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// ---------------------------------------------------------------------------------------------------------
// SsdCacheStore::read_blocks_staged
// ---------------------------------------------------------------------------------------------------------
int test_staged_read(const Fixture& big, const KvLayout& layout) {
    const size_t blk = layout.global_block_bytes();
    {
        Session s(big, big.n_blocks + 8, 1);
        CHECK(s.ok);
        const size_t stage_bytes = s.ssd->stage_buffer_bytes();
        const size_t stage_blocks = stage_bytes / blk;
        CHECK(stage_bytes == std::max<size_t>(1, SsdCacheStore::kStageBufferBytes / blk) * blk);
        CHECK(big.n_blocks > 4 * stage_blocks);  // more runs than PrefixCache::kRestoreStageBuffers

        std::vector<SsdReadBlockReq> reqs;
        for (const SsdBlockMeta& m : s.ssd->list_blocks()) {
            reqs.push_back(SsdReadBlockReq{m.hash, m.pack_id, m.slot_index, static_cast<BlockId>(m.block_index)});
        }
        CHECK(reqs.size() == big.n_blocks);

        // 1. Same bytes as the pool read; each run has at most one stage buffer of blocks.
        std::vector<uint8_t> stage(stage_bytes);
        size_t runs = 0, blocks = 0, begins = 0;
        bool data_ok = true, size_ok = true;
        uint64_t bytes_read = 0;
        CHECK(s.ssd->read_blocks_staged(
            reqs,
            [&]() {
                ++begins;
                return stage.data();
            },
            [&](uint8_t* buf, const SsdReadBlockReq* rr, size_t n) {
                ++runs;
                blocks += n;
                if (n == 0 || n > stage_blocks || buf != stage.data()) size_ok = false;
                for (size_t j = 0; j < n; ++j) {
                    if (!verify_pattern(buf + j * blk, blk, kBlockSeed + big.salt + static_cast<uint64_t>(rr[j].dst_block_id))) {
                        data_ok = false;
                    }
                }
            },
            &bytes_read));
        CHECK(data_ok && size_ok);
        CHECK(blocks == big.n_blocks && runs == begins && runs >= 5);
        CHECK(bytes_read == static_cast<uint64_t>(big.n_blocks) * blk);

        // 2. Empty request list and null byte counter.
        CHECK(s.ssd->read_blocks_staged({}, []() -> uint8_t* { return nullptr; },
                                        [](uint8_t*, const SsdReadBlockReq*, size_t) {}));

        // 3. begin_run returns nullptr at the third run: the read stops with false, the pack stays.
        size_t n_begin = 0, n_end = 0;
        CHECK(!s.ssd->read_blocks_staged(
            reqs, [&]() -> uint8_t* { return (++n_begin == 3) ? nullptr : stage.data(); },
            [&](uint8_t*, const SsdReadBlockReq*, size_t) { ++n_end; }));
        CHECK(n_begin == 3 && n_end == 2);
        CHECK(s.ssd->stats().stored_blocks == big.n_blocks);

        // 4. Request for a pack / a slot that does not exist.
        std::vector<SsdReadBlockReq> bad = {reqs[0]};
        bad[0].pack_id ^= 0x5555ULL;
        CHECK(!s.ssd->read_blocks_staged(bad, [&]() { return stage.data(); },
                                         [](uint8_t*, const SsdReadBlockReq*, size_t) {}));
        bad = {reqs[0]};
        bad[0].slot_index = 1u << 30;
        CHECK(!s.ssd->read_blocks_staged(bad, [&]() { return stage.data(); },
                                         [](uint8_t*, const SsdReadBlockReq*, size_t) {}));

        // 5. read_blocks_to_pool (now a wrapper of the staged read) still fills the pool blocks.
        std::vector<SsdReadBlockReq> pool_reqs(reqs.begin(), reqs.begin() + 8);
        std::vector<BlockId> ids;
        for (auto& r : pool_reqs) {
            ids.push_back(s.pool->alloc_vram_block());
            r.dst_block_id = ids.back();
        }
        uint64_t br = 0;
        CHECK(s.ssd->read_blocks_to_pool(*s.pool, pool_reqs, &br));
        CHECK(br == 8 * blk);
        for (size_t i = 0; i < 8; ++i) {
            const SsdBlockMeta* meta = nullptr;
            const auto all = s.ssd->list_blocks();
            for (const auto& m : all) {
                if (m.hash == pool_reqs[i].hash) meta = &m;
            }
            CHECK(meta != nullptr);
            CHECK(verify_pattern(s.pool->vram_block_ptr(ids[i]), blk, kBlockSeed + big.salt + static_cast<uint64_t>(meta->block_index)));
            s.pool->release_vram_block(ids[i]);
        }
    }
    std::printf("[PASS] test_staged_read\n");
    return 0;
}

// A write on another thread must not evict a pack while it is read (the read runs outside the store mutex).
int test_staged_read_pins_pack(const KvLayout& layout) {
    Fixture fx;
    CHECK(build_fixture(fx, layout, "pin", 8, 0, 0x300, 0x9101ULL));
    const size_t blk = layout.global_block_bytes();
    uint64_t used = 0;
    {
        Session probe(fx, 16, 1);
        CHECK(probe.ok);
        used = probe.ssd->stats().used_bytes;
    }
    // Budget: the fixture plus 4 blocks. The new pack is larger than these 4 blocks plus the checkpoint file, so
    // that it needs the space of the pack (the checkpoint file alone is not enough).
    const size_t ckpt_bytes = layout.local_ring_bytes_for_len(8 * kKvBlockTokens) + layout.conv_state_bytes;
    const size_t new_blocks = 4 + ckpt_bytes / blk + 2;
    Session s(fx, new_blocks + 16, 1, 512ULL * 1024 * 1024, used + 4 * blk);
    CHECK(s.ok);
    std::vector<SsdReadBlockReq> reqs;
    for (const SsdBlockMeta& m : s.ssd->list_blocks()) {
        reqs.push_back(SsdReadBlockReq{m.hash, m.pack_id, m.slot_index, static_cast<BlockId>(m.block_index)});
    }
    std::vector<SsdWriteBlockInput> inputs(new_blocks);
    std::vector<BlockId> ids;
    for (size_t i = 0; i < inputs.size(); ++i) {
        ids.push_back(s.pool->alloc_vram_block());
        fill_pattern(s.pool->vram_block_ptr(ids.back()), blk, 0x77000 + i);
        inputs[i].hash = 0xABC000ULL + i;
        inputs[i].parent_hash = i ? 0xABC000ULL + i - 1 : 0;
        inputs[i].block_index = static_cast<int32_t>(i);
        inputs[i].vram_block_id = ids.back();
    }
    std::vector<uint8_t> stage(s.ssd->stage_buffer_bytes());
    bool write_in_read = true;
    size_t blocks_in_read = 0;
    CHECK(s.ssd->read_blocks_staged(
        reqs, [&]() { return stage.data(); },
        [&](uint8_t*, const SsdReadBlockReq*, size_t) {
            uint64_t pid = 0;
            write_in_read = s.ssd->write_block_pack(*s.pool, inputs, nullptr, pid);  // needs the space of the pack in read
            blocks_in_read = s.ssd->stats().stored_blocks;
        }));
    CHECK(!write_in_read);          // the pack in read was not evicted, so the write had no space
    CHECK(blocks_in_read == 8);
    CHECK(s.ssd->stats().stored_blocks == 8);
    uint64_t pid = 0;
    CHECK(s.ssd->write_block_pack(*s.pool, inputs, nullptr, pid));  // after the read the same write evicts it
    std::vector<uint64_t> ev_packs, ev_ckpts;
    s.ssd->drain_evictions(ev_packs, ev_ckpts);
    CHECK(ev_packs.size() == 1 && ev_packs[0] == reqs[0].pack_id);
    for (BlockId b : ids) s.pool->release_vram_block(b);
    std::error_code ec;
    fs::remove_all(fx.root, ec);
    std::printf("[PASS] test_staged_read_pins_pack\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// PrefixCache async restore
// ---------------------------------------------------------------------------------------------------------
// The asynchronous restore gives the same result and the same bytes as the synchronous acquire.
int test_async_restore_equals_sync(const Fixture& big) {
    const KvLayout& layout = big.layout;
    const int total = static_cast<int>(big.n_blocks * kKvBlockTokens);
    PrefixAcquireResult sync_res{};
    {
        Session s(big, big.n_blocks + 8, 1);
        CHECK(s.ok);
        SequenceKvState seq = s.new_seq(1);
        sync_res = s.cache->acquire_prefix(big.prompt, seq);
        CHECK(sync_res.reused_tokens == total);
        CHECK(blocks_match(big, *s.pool, seq, big.n_blocks));
        CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, big.salt));
        seq.release_all(*s.pool);
    }
    {
        Session s(big, big.n_blocks + 8, 1);
        CHECK(s.ok);
        SequenceKvState seq = s.new_seq(1);
        const size_t free0 = s.pool->stats().free_blocks();
        PrefixAcquireResult out{};
        out.reused_tokens = 77;
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr);
        CHECK(out.reused_tokens == 0 && !out.restored_checkpoint);
        CHECK(seq.global_blocks.empty() && seq.num_tokens == 0);
        CHECK(r->hashes.size() == big.n_blocks && r->need_ckpt_read);
        CHECK(r->stage_bufs.size() == PrefixCache::kRestoreStageBuffers);
        CHECK(s.pool->stats().free_blocks() == free0 - big.n_blocks);  // one reserved block per SSD block
        // Nothing is visible before the data is verified and in its block.
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks && s.cache->stats().vram_blocks_cached == 0);
        CHECK(!s.cache->restore_pump(*r));  // no data yet, read not started: not ended

        std::atomic<int> wakes{0};
        r->notify = [&wakes]() { wakes.fetch_add(1); };
        run_restore(*s.cache, *r);
        CHECK(wakes.load() >= 6);  // one per run and one at the end
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks);  // still not visible: restore_finish commits
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == sync_res.reused_tokens);
        CHECK(res.ssd_promoted_blocks == sync_res.ssd_promoted_blocks && res.ssd_promoted_blocks == big.n_blocks);
        CHECK(res.vram_hit_blocks == sync_res.vram_hit_blocks && res.ram_promoted_blocks == sync_res.ram_promoted_blocks);
        CHECK(res.restored_checkpoint && res.checkpoint_from_ssd == sync_res.checkpoint_from_ssd);
        CHECK(seq.num_tokens == total);
        CHECK(blocks_match(big, *s.pool, seq, big.n_blocks));
        CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, big.salt));
        const PrefixCacheStats st = s.cache->stats();
        CHECK(st.vram_blocks_cached == big.n_blocks && st.ssd_blocks_offloaded == 0);
        CHECK(st.total_ssd_hits == 1 && st.total_ssd_to_vram_promotions == big.n_blocks);
        CHECK(st.total_reused_tokens == static_cast<uint64_t>(total));
        for (BlockId b : seq.global_blocks) CHECK(s.pool->block_refcount(b) == 2);  // cache + sequence
        seq.release_all(*s.pool);
        CHECK(s.pool->stats().free_blocks() == free0 - big.n_blocks);  // the cache keeps the blocks

        // The prefix is in VRAM now and its checkpoint in RAM: the async call is the synchronous acquire.
        SequenceKvState seq2 = s.new_seq(2);
        PrefixAcquireResult out2{};
        CHECK(s.cache->acquire_prefix_async(big.prompt, seq2, out2) == nullptr);
        CHECK(out2.reused_tokens == total && out2.vram_hit_blocks == big.n_blocks && !out2.checkpoint_from_ssd);
        seq2.release_all(*s.pool);
        // A miss is also complete at once.
        SequenceKvState seq3 = s.new_seq(3);
        std::vector<int32_t> other(64, 5);
        PrefixAcquireResult out3{};
        out3.reused_tokens = 5;
        CHECK(s.cache->acquire_prefix_async(other, seq3, out3) == nullptr);
        CHECK(out3.reused_tokens == 0);
        seq3.release_all(*s.pool);
    }
    std::printf("[PASS] test_async_restore_equals_sync\n");
    return 0;
}

// (a) While a restore is in progress the cache is not locked: the work of a decoding stream (new blocks,
// eviction, checkpoint insert) and the status read (stats) run to their end. The restore can not end in this
// time, because nothing pumps it.
int test_restore_does_not_block_rounds_or_status(const Fixture& big_ro) {
    const Fixture big = clone_fixture(big_ro, "rounds");  // the rounds write checkpoints to the SSD store
    const KvLayout& layout = big.layout;
    Session s(big, big.n_blocks + 96, 2);
    CHECK(s.ok);
    SequenceKvState seq = s.new_seq(1);
    PrefixAcquireResult out{};
    auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
    CHECK(r != nullptr);
    std::thread io([&r]() { PrefixCache::restore_read(*r); });
    CHECK(wait_io_blocked(*r));

    SequenceKvState other = s.new_seq(2);
    std::vector<int32_t> other_tokens;
    const int rounds = 64;
    for (int i = 0; i < rounds; ++i) {
        const int end = (i + 1) * kKvBlockTokens;
        CHECK(s.cache->ensure_seq_capacity(other, end));  // a decode round takes a new block
        fill_pattern(s.pool->vram_block_ptr(other.global_blocks.back()), layout.global_block_bytes(), 0xD0000 + static_cast<uint64_t>(i));
        for (int t = 0; t < kKvBlockTokens; ++t) other_tokens.push_back(900000 + i * kKvBlockTokens + t);
        other.num_tokens = end;
        if ((i % 8) == 7) {
            fill_slot(layout, s.pool->local_slot(other.local_slot_id), end, 0x900);
            CHECK(s.cache->insert_checkpoint(other_tokens, other) == end);  // SSD write beside the read
        }
        (void)s.cache->evict_vram_to_ram(1);
        const PrefixCacheStats st = s.cache->stats();            // what /api/status reads
        CHECK(st.ssd_blocks_offloaded == big.n_blocks);          // the restored blocks are not visible yet
        CHECK(s.pool->stats().total_blocks() == big.n_blocks + 96);
    }
    {
        std::lock_guard<std::mutex> lk(r->mu);
        CHECK(!r->io_done);  // the restore was in progress during all rounds
    }
    while (!s.cache->restore_pump(*r)) std::this_thread::yield();
    io.join();
    const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
    CHECK(res.reused_tokens == static_cast<int>(big.n_blocks * kKvBlockTokens));
    CHECK(blocks_match(big, *s.pool, seq, big.n_blocks));
    CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), res.reused_tokens, big.salt));
    for (int i = 0; i < rounds; ++i) {
        CHECK(verify_pattern(s.pool->vram_block_ptr(other.global_blocks[static_cast<size_t>(i)]), layout.global_block_bytes(),
                             0xD0000 + static_cast<uint64_t>(i)));
    }
    seq.release_all(*s.pool);
    other.release_all(*s.pool);
    std::error_code ec;
    fs::remove_all(big.root, ec);
    std::printf("[PASS] test_restore_does_not_block_rounds_or_status (%d rounds beside one restore)\n", rounds);
    return 0;
}

// (c) Cancel during a restore: the blocks go back to the pool at once, the read stops, the cache is unchanged
// and a later acquire gives the correct data.
int test_cancel_during_restore(const Fixture& big) {
    const int total = static_cast<int>(big.n_blocks * kKvBlockTokens);
    Session s(big, big.n_blocks + 8, 1);
    CHECK(s.ok);
    const size_t free0 = s.pool->stats().free_blocks();
    {   // 1. cancel before the read starts; finish is refused until the read has ended
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr);
        s.cache->restore_cancel(*r);
        s.cache->restore_cancel(*r);  // a second cancel has no effect
        CHECK(s.pool->stats().free_blocks() == free0);
        bool threw = false;
        try {
            (void)s.cache->restore_finish(std::move(r), seq);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw && r != nullptr);
        PrefixCache::restore_read(*r);  // stops at its first run
        CHECK(s.cache->restore_pump(*r));
        CHECK(s.cache->restore_finish(std::move(r), seq).reused_tokens == 0);
        CHECK(r == nullptr);
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks);
        seq.release_all(*s.pool);
    }
    {   // 2. cancel while the I/O thread waits for a stage buffer
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr);
        CHECK(s.pool->stats().free_blocks() == free0 - big.n_blocks);
        std::thread io([&r]() { PrefixCache::restore_read(*r); });
        CHECK(wait_io_blocked(*r));
        s.cache->restore_cancel(*r);
        CHECK(s.pool->stats().free_blocks() == free0);  // at once, before the I/O thread has ended
        io.join();                                       // the cancel woke it
        CHECK(s.cache->restore_pump(*r));                // drops the runs that were ready
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == 0 && !res.restored_checkpoint);
        CHECK(seq.global_blocks.empty() && seq.num_tokens == 0);
        CHECK(s.pool->stats().free_blocks() == free0);
        const PrefixCacheStats st = s.cache->stats();
        CHECK(st.ssd_blocks_offloaded == big.n_blocks && st.vram_blocks_cached == 0 && st.total_ssd_hits == 0);
        seq.release_all(*s.pool);
    }
    {   // 3. cancel after the read has ended and all data is in the blocks
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr);
        run_restore(*s.cache, *r);
        s.cache->restore_cancel(*r);
        CHECK(s.cache->restore_pump(*r));
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == 0);
        CHECK(s.pool->stats().free_blocks() == free0);
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks);
        seq.release_all(*s.pool);
    }
    {   // 4. the cache is intact: a complete restore after the cancels
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr);
        run_restore(*s.cache, *r);
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == total);
        CHECK(blocks_match(big, *s.pool, seq, big.n_blocks));
        CHECK(verify_slot(big.layout, s.pool->local_slot(seq.local_slot_id), total, big.salt));
        // restore_finish needs an empty sequence with a slot
        seq.release_all(*s.pool);
    }
    std::printf("[PASS] test_cancel_during_restore\n");
    return 0;
}

// Preconditions of restore_finish, and a prefix of one run.
int test_finish_preconditions(const Fixture& mid) {
    Session s(mid, mid.n_blocks + 16, 2);
    CHECK(s.ok);
    SequenceKvState seq = s.new_seq(1);
    PrefixAcquireResult out{};
    auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
    CHECK(r != nullptr);
    CHECK(r->stage_bufs.size() == 1);  // all blocks are one run
    run_restore(*s.cache, *r);
    int threw = 0;
    SequenceKvState no_slot;
    try {
        (void)s.cache->restore_finish(std::move(r), no_slot);
    } catch (const std::logic_error&) {
        ++threw;
    }
    SequenceKvState used = s.new_seq(2);
    used.num_tokens = 16;
    try {
        (void)s.cache->restore_finish(std::move(r), used);
    } catch (const std::logic_error&) {
        ++threw;
    }
    used.num_tokens = 0;
    CHECK(threw == 2 && r != nullptr);  // the object is still usable
    const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
    CHECK(res.reused_tokens == static_cast<int>(mid.n_blocks * kKvBlockTokens));
    CHECK(blocks_match(mid, *s.pool, seq, mid.n_blocks));
    seq.release_all(*s.pool);
    used.release_all(*s.pool);

    // No SSD store: the async call is the synchronous acquire (a miss here).
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(mid.layout, 16 * mid.layout.global_block_bytes(), 1, backend);
        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        SequenceKvState q;
        q.local_slot_id = pool.acquire_local_slot();
        PrefixAcquireResult o{};
        CHECK(cache.acquire_prefix_async(mid.prompt, q, o) == nullptr && o.reused_tokens == 0);
        q.release_all(pool);
    }
    std::printf("[PASS] test_finish_preconditions\n");
    return 0;
}

std::vector<uint64_t> chain_hashes(const std::vector<int32_t>& tokens) {
    std::vector<uint64_t> out;
    uint64_t parent = 0;
    for (size_t b = 0; b + 1 <= tokens.size() / kKvBlockTokens; ++b) {
        parent = hash_token_block(parent, tokens.data() + b * kKvBlockTokens);
        out.push_back(parent);
    }
    return out;
}

// (d) Eviction and other cache changes that race a restore.
int test_eviction_racing_restore(const Fixture& mid) {
    const KvLayout& layout = mid.layout;
    const size_t blk = layout.global_block_bytes();
    const size_t n = mid.n_blocks;
    const int total = static_cast<int>(n * kKvBlockTokens);
    const int mid_tokens = static_cast<int>(mid.mid_blocks * kKvBlockTokens);

    {   // d1. Blocks in VRAM, in RAM and on SSD; a full VRAM and RAM eviction during the read takes none of them.
        Session s(mid, n + 16, 2);
        CHECK(s.ok);
        SequenceKvState pre = s.new_seq(1);
        CHECK(s.cache->acquire_prefix(mid.prefix(mid.mid_blocks), pre).reused_tokens == mid_tokens);
        pre.release_all(*s.pool);
        CHECK(s.cache->evict_vram_to_ram(4) == 4);
        PrefixCacheStats st = s.cache->stats();
        CHECK(st.vram_blocks_cached == mid.mid_blocks - 4 && st.ram_blocks_parked == 4);
        CHECK(st.ssd_blocks_offloaded == n - mid.mid_blocks);

        SequenceKvState seq = s.new_seq(2);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
        CHECK(r != nullptr);
        CHECK(r->ram_promoted_blocks == 4);
        st = s.cache->stats();
        CHECK(st.vram_blocks_cached == mid.mid_blocks && st.ram_blocks_parked == 0);  // RAM blocks are held in VRAM
        CHECK(st.total_ram_to_vram_promotions == 4);
        CHECK(s.cache->evict_vram_to_ram(1000) == 0);      // all VRAM blocks of the prefix are held
        (void)s.cache->evict_ram_lru(SIZE_MAX / 2);        // drops the RAM copy of the middle checkpoint only
        CHECK(s.cache->stats().vram_blocks_cached == mid.mid_blocks);
        run_restore(*s.cache, *r);
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == total && res.checkpoint_from_ssd);
        CHECK(res.vram_hit_blocks == mid.mid_blocks - 4 && res.ram_promoted_blocks == 4);
        CHECK(res.ssd_promoted_blocks == n - mid.mid_blocks);
        CHECK(blocks_match(mid, *s.pool, seq, n));
        CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, mid.salt));
        seq.release_all(*s.pool);
    }
    {   // d2. The checkpoint is in RAM and one block is on SSD: no checkpoint read.
        //     variant 1: all RAM copies are evicted during the read -> the checkpoint is gone, the restore is refused.
        //     variant 2: a small RAM eviction during the read takes an older entry of another prefix, not the
        //                checkpoint of the restore (its nodes got a new access tick at the start).
        for (int variant = 0; variant < 3; ++variant) {
            const Fixture fx2 = (variant == 2) ? clone_fixture(mid, "tick") : mid;
            struct Cleanup {
                fs::path p;
                ~Cleanup() {
                    if (p.empty()) return;
                    std::error_code ec;
                    fs::remove_all(p, ec);
                }
            } cleanup{variant == 2 ? fx2.root : fs::path()};
            Session s(fx2, n + 16, 2);
            CHECK(s.ok);
            SequenceKvState pre = s.new_seq(1);
            CHECK(s.cache->acquire_prefix(mid.prompt, pre).reused_tokens == total);
            pre.release_all(*s.pool);
            CHECK(s.cache->evict_vram_to_ram(4) == 4);
            const std::vector<uint64_t> hs = chain_hashes(mid.prompt);
            const std::unordered_set<uint64_t> keep = {hs.back()};  // keep the checkpoint node in RAM
            CHECK(s.cache->evict_ram_lru(blk, &keep) >= blk);
            PrefixCacheStats st = s.cache->stats();
            CHECK(st.ssd_blocks_offloaded >= 1 && st.ram_blocks_parked + st.ssd_blocks_offloaded == 4);
            const size_t on_ssd = st.ssd_blocks_offloaded, in_ram = st.ram_blocks_parked;
            if (variant == 2) {  // a newer entry of another prefix with its checkpoint in RAM
                SequenceKvState other = s.new_seq(3);
                std::vector<int32_t> other_tokens(8 * kKvBlockTokens);
                for (size_t i = 0; i < other_tokens.size(); ++i) other_tokens[i] = static_cast<int32_t>(600000 + i);
                CHECK(other.ensure_capacity(*s.pool, static_cast<int>(other_tokens.size())));
                other.num_tokens = static_cast<int>(other_tokens.size());
                fill_slot(layout, s.pool->local_slot(other.local_slot_id), other.num_tokens, 0x650);
                CHECK(s.cache->insert_checkpoint(other_tokens, other) == other.num_tokens);
                other.release_all(*s.pool);
            }
            const size_t free0 = s.pool->stats().free_blocks();

            SequenceKvState seq = s.new_seq(2);
            PrefixAcquireResult out{};
            auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
            CHECK(r != nullptr);
            CHECK(!r->need_ckpt_read && r->ckpt_swa == nullptr && r->ram_promoted_blocks == in_ram);
            if (variant == 1) (void)s.cache->evict_ram_lru(SIZE_MAX / 2);  // the checkpoint leaves RAM
            if (variant == 2) CHECK(s.cache->evict_ram_lru(1) > 0);        // takes the older entry
            run_restore(*s.cache, *r);
            const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
            if (variant != 1) {
                CHECK(res.reused_tokens == total && !res.checkpoint_from_ssd);
                CHECK(res.ssd_promoted_blocks == on_ssd && res.ram_promoted_blocks == in_ram);
                CHECK(res.vram_hit_blocks == n - 4);
                CHECK(blocks_match(mid, *s.pool, seq, n));
                CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, mid.salt));
            } else {
                CHECK(res.reused_tokens == 0 && seq.global_blocks.empty());
                // the blocks moved from RAM stay in VRAM as idle cache blocks; the reserved SSD blocks are free again
                CHECK(s.pool->stats().free_blocks() == free0 - in_ram);
                CHECK(s.cache->stats().ssd_blocks_offloaded == on_ssd);
                // the synchronous acquire still gives the complete prefix
                CHECK(s.cache->acquire_prefix(mid.prompt, seq).reused_tokens == total);
                CHECK(blocks_match(mid, *s.pool, seq, n));
            }
            seq.release_all(*s.pool);
        }
    }
    // d3. A pack of the prefix is evicted from SSD by the write of another stream: before it is read (variant 0:
    //     the read fails), or after the read and before the commit (variant 1: the nodes are gone at the commit).
    for (int variant = 0; variant < 2; ++variant) {
        const Fixture mid_rw = clone_fixture(mid, "evict");
        struct Cleanup {
            fs::path p;
            ~Cleanup() {
                std::error_code ec;
                fs::remove_all(p, ec);
            }
        } cleanup{mid_rw.root};
        uint64_t used = 0;
        {
            Session probe(mid_rw, n + 16, 1);
            CHECK(probe.ok);
            used = probe.ssd->stats().used_bytes;
        }
        Session s(mid_rw, n + 16, 2, 512ULL * 1024 * 1024, used + 8192);
        CHECK(s.ok);
        const size_t free0 = s.pool->stats().free_blocks();
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
        CHECK(r != nullptr);
        if (variant == 1) run_restore(*s.cache, *r);

        SequenceKvState other = s.new_seq(2);
        std::vector<int32_t> other_tokens(mid.mid_blocks * kKvBlockTokens);
        for (size_t i = 0; i < other_tokens.size(); ++i) other_tokens[i] = static_cast<int32_t>(700000 + i);
        CHECK(other.ensure_capacity(*s.pool, static_cast<int>(other_tokens.size())));
        other.num_tokens = static_cast<int>(other_tokens.size());
        fill_slot(layout, s.pool->local_slot(other.local_slot_id), other.num_tokens, 0x700);
        (void)s.cache->insert_checkpoint(other_tokens, other);  // needs SSD space: evicts the oldest pack
        CHECK(s.ssd->stats().total_evictions >= 1);
        CHECK(s.cache->stats().ssd_blocks_offloaded < n);        // nodes of the evicted pack are gone
        other.release_all(*s.pool);

        if (variant == 0) run_restore(*s.cache, *r);
        {
            std::lock_guard<std::mutex> lk(r->mu);
            CHECK(r->io_done && r->io_ok == (variant == 1));
        }
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == 0 && seq.global_blocks.empty());
        CHECK(s.cache->acquire_prefix(mid.prompt, seq).reused_tokens < total);
        seq.release_all(*s.pool);
        (void)s.cache->evict_vram_to_ram(1000);
        CHECK(s.pool->stats().free_blocks() == free0);           // no block is lost
    }
    {   // d4. Another stream makes the same blocks and inserts them during the read: the restore uses the
        //     blocks of the cache and gives its reserved blocks back.
        Session s(mid, 2 * n + 16, 2);
        CHECK(s.ok);
        const size_t free0 = s.pool->stats().free_blocks();
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
        CHECK(r != nullptr);
        CHECK(s.pool->stats().free_blocks() == free0 - n);

        SequenceKvState other = s.new_seq(2);
        CHECK(other.ensure_capacity(*s.pool, total));
        for (size_t b = 0; b < n; ++b) fill_pattern(s.pool->vram_block_ptr(other.global_blocks[b]), blk, kBlockSeed + mid.salt + b);
        other.num_tokens = total;
        fill_slot(layout, s.pool->local_slot(other.local_slot_id), total, mid.salt);
        CHECK(s.cache->insert_checkpoint(mid.prompt, other) == total);
        CHECK(s.cache->stats().vram_blocks_cached == n);

        run_restore(*s.cache, *r);
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == total && res.ssd_promoted_blocks == 0 && res.vram_hit_blocks == n);
        CHECK(!res.checkpoint_from_ssd);  // the insert put the checkpoint in RAM
        CHECK(seq.global_blocks == other.global_blocks);
        CHECK(s.pool->stats().free_blocks() == free0 - n);  // only the blocks of `other`; the reserved ones are free
        for (BlockId b : seq.global_blocks) CHECK(s.pool->block_refcount(b) == 3);
        CHECK(blocks_match(mid, *s.pool, seq, n));
        CHECK(verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, mid.salt));
        seq.release_all(*s.pool);
        other.release_all(*s.pool);
    }
    {   // d5. A synchronous acquire of the same prefix during the read, then its blocks are parked in RAM: the
        //     restore can not use this state and is refused; the cache stays correct.
        Session s(mid, 2 * n + 16, 2);
        CHECK(s.ok);
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(mid.prompt, seq, out);
        CHECK(r != nullptr);
        SequenceKvState other = s.new_seq(2);
        CHECK(s.cache->acquire_prefix(mid.prompt, other).reused_tokens == total);
        other.release_all(*s.pool);
        CHECK(s.cache->park_prefix_to_ram(mid.prompt) == n);
        run_restore(*s.cache, *r);
        const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
        CHECK(res.reused_tokens == 0);
        CHECK(s.pool->stats().free_blocks() == s.pool->stats().total_blocks());
        CHECK(s.cache->acquire_prefix(mid.prompt, seq).reused_tokens == total);
        CHECK(blocks_match(mid, *s.pool, seq, n));
        seq.release_all(*s.pool);
    }
    std::printf("[PASS] test_eviction_racing_restore\n");
    return 0;
}

// A block whose bytes on SSD are wrong never gets into the cache.
int test_bad_checksum_not_visible(const KvLayout& layout) {
    Fixture fx;
    CHECK(build_fixture(fx, layout, "flip", 8, 0, 0x500, 0x9301ULL));
    fs::path pack;
    for (const auto& de : fs::recursive_directory_iterator(fx.root)) {
        if (de.is_regular_file() && de.path().filename().string().rfind("blk_", 0) == 0) pack = de.path();
    }
    CHECK(!pack.empty());
    {
        std::fstream f(pack, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(static_cast<bool>(f));
        f.seekg(0, std::ios::end);
        const auto pos = f.tellg() - static_cast<std::streamoff>(layout.global_block_bytes() / 2);
        f.seekg(pos);
        char c = 0;
        f.read(&c, 1);
        c ^= 0x55;
        f.seekp(pos);
        f.write(&c, 1);
    }
    Session s(fx, 32, 1);
    CHECK(s.ok);
    const size_t free0 = s.pool->stats().free_blocks();
    SequenceKvState seq = s.new_seq(1);
    PrefixAcquireResult out{};
    auto r = s.cache->acquire_prefix_async(fx.prompt, seq, out);
    CHECK(r != nullptr);
    run_restore(*s.cache, *r);
    const PrefixAcquireResult res = s.cache->restore_finish(std::move(r), seq);
    CHECK(res.reused_tokens == 0 && seq.global_blocks.empty());
    CHECK(s.pool->stats().free_blocks() == free0);
    const PrefixCacheStats st = s.cache->stats();
    CHECK(st.vram_blocks_cached == 0 && st.cached_nodes == 0);  // the bad pack and its nodes are removed
    CHECK(s.cache->acquire_prefix(fx.prompt, seq).reused_tokens == 0);
    seq.release_all(*s.pool);
    std::error_code ec;
    fs::remove_all(fx.root, ec);
    std::printf("[PASS] test_bad_checksum_not_visible\n");
    return 0;
}

// Error paths of the checkpoint read (it now holds its file against eviction while it reads).
int test_ckpt_read_errors(const KvLayout& layout) {
    Fixture fx;
    CHECK(build_fixture(fx, layout, "ckpt", 8, 0, 0x550, 0x9351ULL));
    Session s(fx, 32, 1);
    CHECK(s.ok);
    const std::vector<SsdCkptMeta> metas = s.ssd->list_checkpoints();
    CHECK(metas.size() == 1);
    const SsdCkptMeta m = metas[0];
    std::vector<uint8_t> swa(m.swa_tail_bytes), conv(m.conv_state_bytes);
    // wrong expected position / size: refused, the checkpoint stays
    CHECK(!s.ssd->read_hybrid_checkpoint(m.node_hash, m.pos + 16, swa.data(), swa.size(), conv.data(), conv.size()));
    CHECK(!s.ssd->read_hybrid_checkpoint(m.node_hash ^ 1ULL, m.pos, swa.data(), swa.size(), conv.data(), conv.size()));
    CHECK(s.ssd->has_hybrid_checkpoint(m.node_hash));
    uint64_t br = 0;
    CHECK(s.ssd->read_hybrid_checkpoint(m.node_hash, m.pos, swa.data(), swa.size(), conv.data(), conv.size(), &br));
    CHECK(br == swa.size() + conv.size());
    CHECK(verify_pattern(conv.data(), conv.size(), kConvSeed + fx.salt));
    // the file is gone: the read fails and the entry is removed
    for (const auto& de : fs::recursive_directory_iterator(fx.root)) {
        if (de.is_regular_file() && de.path().filename().string().rfind("ckpt_", 0) == 0) {
            std::error_code ec;
            fs::remove(de.path(), ec);
        }
    }
    CHECK(!s.ssd->read_hybrid_checkpoint(m.node_hash, m.pos, swa.data(), swa.size(), conv.data(), conv.size()));
    CHECK(!s.ssd->has_hybrid_checkpoint(m.node_hash));
    // the restore of the prefix is then refused and nothing is taken
    const size_t free0 = s.pool->stats().free_blocks();
    SequenceKvState seq = s.new_seq(1);
    PrefixAcquireResult out{};
    auto r = s.cache->acquire_prefix_async(fx.prompt, seq, out);
    CHECK(r == nullptr && out.reused_tokens == 0);  // the checkpoint is not in the cache any more
    CHECK(s.pool->stats().free_blocks() == free0);
    seq.release_all(*s.pool);
    std::error_code ec;
    fs::remove_all(fx.root, ec);
    std::printf("[PASS] test_ckpt_read_errors\n");
    return 0;
}

// Buffer allocation failures at the start of a restore leave the cache and the pool unchanged.
int test_restore_alloc_failure(const Fixture& big, const Fixture& mid) {
    const int total = static_cast<int>(big.n_blocks * kKvBlockTokens);
    {   // the checkpoint buffer can not be allocated
        auto fb = std::make_shared<FaultBackend>();
        Session s(mid, mid.n_blocks + 16, 1, 512ULL * 1024 * 1024, 4ULL * 1024 * 1024 * 1024, fb);
        CHECK(s.ok);
        const size_t free0 = s.pool->stats().free_blocks();
        fb->fail_min = fb->fail_max = mid.layout.conv_state_bytes;
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        CHECK(s.cache->acquire_prefix_async(mid.prompt, seq, out) == nullptr);
        CHECK(out.reused_tokens == 0 && s.pool->stats().free_blocks() == free0);
        CHECK(s.cache->stats().ssd_blocks_offloaded == mid.n_blocks);
        seq.release_all(*s.pool);
    }
    {   // no stage buffer can be allocated
        auto fb = std::make_shared<FaultBackend>();
        Session s(mid, mid.n_blocks + 16, 1, 512ULL * 1024 * 1024, 4ULL * 1024 * 1024 * 1024, fb);
        CHECK(s.ok);
        const size_t free0 = s.pool->stats().free_blocks();
        fb->fail_min = fb->fail_max = s.ssd->stage_buffer_bytes();
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        CHECK(s.cache->acquire_prefix_async(mid.prompt, seq, out) == nullptr);
        CHECK(out.reused_tokens == 0 && s.pool->stats().free_blocks() == free0);
        seq.release_all(*s.pool);
    }
    {   // only one of the stage buffers can be allocated: the restore runs with one
        auto fb = std::make_shared<FaultBackend>();
        Session s(big, big.n_blocks + 8, 1, 512ULL * 1024 * 1024, 4ULL * 1024 * 1024 * 1024, fb);
        CHECK(s.ok);
        fb->fail_min = fb->fail_max = s.ssd->stage_buffer_bytes();
        fb->allow = 1;
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        auto r = s.cache->acquire_prefix_async(big.prompt, seq, out);
        CHECK(r != nullptr && r->stage_bufs.size() == 1);
        run_restore(*s.cache, *r);
        CHECK(s.cache->restore_finish(std::move(r), seq).reused_tokens == total);
        CHECK(blocks_match(big, *s.pool, seq, big.n_blocks));
        seq.release_all(*s.pool);
    }
    std::printf("[PASS] test_restore_alloc_failure\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// PrefixRestoreRunner
// ---------------------------------------------------------------------------------------------------------
bool poll_until_done(PrefixRestoreRunner& runner, PrefixAcquireResult& out) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (!runner.poll(out)) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return true;
}

int test_restore_runner(const Fixture& big, const Fixture& mid) {
    const size_t n = mid.n_blocks;
    const int total = static_cast<int>(n * kKvBlockTokens);
    {   // complete restore, wake calls, then a start that needs no restore
        Session s(mid, 2 * n + 16, 2);
        CHECK(s.ok);
        std::atomic<int> wakes{0};
        PrefixRestoreRunner runner(*s.cache, [&wakes]() { wakes.fetch_add(1); });
        CHECK(!runner.busy() && !runner.cancelled());
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        CHECK(runner.start(mid.prompt, seq, out));
        CHECK(runner.busy() && !runner.cancelled() && out.reused_tokens == 0);
        bool threw = false;
        try {
            SequenceKvState x = s.new_seq(9);
            PrefixAcquireResult o{};
            (void)runner.start(mid.prompt, x, o);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(poll_until_done(runner, out));
        CHECK(!runner.busy() && wakes.load() >= 2);
        CHECK(out.reused_tokens == total && out.ssd_promoted_blocks == n && runner.sync_fallbacks() == 0);
        CHECK(blocks_match(mid, *s.pool, seq, n));
        CHECK(verify_slot(mid.layout, s.pool->local_slot(seq.local_slot_id), total, mid.salt));
        seq.release_all(*s.pool);

        SequenceKvState seq2 = s.new_seq(2);
        PrefixAcquireResult out2{};
        CHECK(!runner.start(mid.prompt, seq2, out2));  // in VRAM now: complete at once
        CHECK(!runner.busy() && out2.reused_tokens == total && out2.vram_hit_blocks == n);
        seq2.release_all(*s.pool);
        threw = false;
        try {
            (void)runner.poll(out2);
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
        runner.cancel();          // no restore: no effect
        runner.abort_and_wait();  // no restore: no effect
    }
    {   // the cache changes so that the restore can not complete: the result is that of the synchronous acquire
        Session s(mid, 2 * n + 16, 2);
        CHECK(s.ok);
        PrefixRestoreRunner runner(*s.cache);
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        CHECK(runner.start(mid.prompt, seq, out));
        SequenceKvState other = s.new_seq(2);
        CHECK(s.cache->acquire_prefix(mid.prompt, other).reused_tokens == total);
        other.release_all(*s.pool);
        CHECK(s.cache->park_prefix_to_ram(mid.prompt) == n);
        CHECK(poll_until_done(runner, out));
        CHECK(runner.sync_fallbacks() == 1);
        CHECK(out.reused_tokens == total && out.ram_promoted_blocks == n);
        CHECK(blocks_match(mid, *s.pool, seq, n));
        seq.release_all(*s.pool);
    }
    {   // cancel: empty result, no synchronous acquire, all blocks free; the I/O thread was waiting for a buffer
        Session s(big, big.n_blocks + 8, 1);
        CHECK(s.ok);
        const size_t free0 = s.pool->stats().free_blocks();
        std::mutex m;
        std::condition_variable cv;
        int wakes = 0;
        PrefixRestoreRunner runner(*s.cache, [&]() {
            {
                std::lock_guard<std::mutex> lk(m);
                ++wakes;
            }
            cv.notify_all();
        });
        SequenceKvState seq = s.new_seq(1);
        PrefixAcquireResult out{};
        CHECK(runner.start(big.prompt, seq, out));
        {
            std::unique_lock<std::mutex> lk(m);  // 4 runs are ready and nothing pumps: the I/O thread waits
            CHECK(cv.wait_for(lk, std::chrono::seconds(120), [&]() { return wakes >= 4; }));
        }
        runner.cancel();
        CHECK(runner.cancelled());
        CHECK(s.pool->stats().free_blocks() == free0);
        out.reused_tokens = 1;
        CHECK(poll_until_done(runner, out));
        CHECK(out.reused_tokens == 0 && runner.sync_fallbacks() == 0 && !runner.busy());
        CHECK(seq.global_blocks.empty());
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks);

        // shutdown with a restore in progress: abort_and_wait, and the destructor
        CHECK(runner.start(big.prompt, seq, out));
        runner.abort_and_wait();
        CHECK(!runner.busy() && s.pool->stats().free_blocks() == free0);
        {
            PrefixRestoreRunner r2(*s.cache);
            CHECK(r2.start(big.prompt, seq, out));
        }
        CHECK(s.pool->stats().free_blocks() == free0);
        CHECK(s.cache->stats().ssd_blocks_offloaded == big.n_blocks);
        seq.release_all(*s.pool);
    }
    std::printf("[PASS] test_restore_runner\n");
    return 0;
}

// Three threads, as in the server: the I/O thread reads, the owner thread pumps and does the cache work of other
// streams, a status thread reads stats(). Run under ThreadSanitizer to find data races.
int test_restore_threads_stress(const Fixture& big_ro) {
    const Fixture big = clone_fixture(big_ro, "stress");
    const KvLayout& layout = big.layout;
    const int total = static_cast<int>(big.n_blocks * kKvBlockTokens);
    Session s(big, big.n_blocks + 64, 2);
    CHECK(s.ok);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> status_reads{0};
    std::atomic<bool> status_bad{false};
    std::thread status([&]() {
        while (!stop.load()) {
            const PrefixCacheStats st = s.cache->stats();
            const KvPoolStats ps = s.pool->stats();
            if (st.ram_used_bytes > st.ram_budget_bytes || ps.free_blocks() > ps.total_blocks()) status_bad.store(true);
            status_reads.fetch_add(1);
        }
    });
    bool ok = true;
    for (int iter = 0; iter < 3 && ok; ++iter) {
        std::mutex m;
        std::condition_variable cv;
        bool wake = false;
        PrefixRestoreRunner runner(*s.cache, [&]() {
            {
                std::lock_guard<std::mutex> lk(m);
                wake = true;
            }
            cv.notify_all();
        });
        SequenceKvState seq = s.new_seq(1);
        SequenceKvState other = s.new_seq(2);
        std::vector<int32_t> other_tokens;
        PrefixAcquireResult out{};
        ok = ok && runner.start(big.prompt, seq, out);
        int round = 0;
        while (ok && !runner.poll(out)) {
            if (round < 32) {  // the work of another stream between two pumps
                const int end = (round + 1) * kKvBlockTokens;
                ok = ok && s.cache->ensure_seq_capacity(other, end);
                for (int t = 0; t < kKvBlockTokens; ++t) other_tokens.push_back(800000 + iter * 100000 + round * 16 + t);
                other.num_tokens = end;
                if ((round % 8) == 7) {
                    fill_slot(layout, s.pool->local_slot(other.local_slot_id), end, 0x800);
                    ok = ok && (s.cache->insert_checkpoint(other_tokens, other) == end);
                }
                (void)s.cache->evict_vram_to_ram(1);
                ++round;
            } else {
                std::unique_lock<std::mutex> lk(m);
                cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return wake; });
                wake = false;
            }
        }
        ok = ok && out.reused_tokens == total && blocks_match(big, *s.pool, seq, big.n_blocks) &&
             verify_slot(layout, s.pool->local_slot(seq.local_slot_id), total, big.salt);
        seq.release_all(*s.pool);
        other.release_all(*s.pool);
        // back to SSD for the next pass
        (void)s.cache->evict_vram_to_ram(100000);
        (void)s.cache->evict_ram_lru(SIZE_MAX / 2);
        ok = ok && s.cache->stats().ssd_blocks_offloaded >= big.n_blocks;
    }
    stop.store(true);
    status.join();
    std::error_code ec;
    fs::remove_all(big.root, ec);
    CHECK(ok);
    CHECK(!status_bad.load() && status_reads.load() > 0);
    std::printf("[PASS] test_restore_threads_stress (%llu status reads beside 3 restores)\n",
                static_cast<unsigned long long>(status_reads.load()));
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// StreamOutbox
// ---------------------------------------------------------------------------------------------------------
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool entered = false;
    bool open = false;
    void enter_and_wait() {
        std::unique_lock<std::mutex> lk(m);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&]() { return open; });
    }
    void wait_entered() {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&]() { return entered; });
    }
    void release() {
        {
            std::lock_guard<std::mutex> lk(m);
            open = true;
        }
        cv.notify_all();
    }
};

int test_stream_outbox() {
    using ms = std::chrono::milliseconds;
    {   // bytes arrive complete and in order; drain ends at close
        StreamOutbox ob(1 << 20);
        std::string got, want;
        bool drained = false;
        std::thread consumer([&]() {
            drained = ob.drain([&](const char* d, size_t len) { got.append(d, len); return true; },
                               []() { return true; }, ms(1));
        });
        for (int i = 0; i < 2000; ++i) {
            const std::string f = "frame " + std::to_string(i) + "\n";
            want += f;
            if (!ob.push(f)) return 1;
            if ((i % 500) == 0) std::this_thread::sleep_for(ms(2));  // lets the consumer run its idle branch
        }
        CHECK(ob.push(""));
        ob.close();
        consumer.join();
        CHECK(drained && got == want && !ob.failed() && !ob.overflowed());
    }
    {   // the client check runs each `poll` also while bytes flow without a pause
        StreamOutbox ob(1 << 20);
        std::atomic<int> checks{0};
        std::atomic<size_t> sent{0};
        bool drained = false;
        std::thread consumer([&]() {
            drained = ob.drain([&](const char*, size_t len) { sent.fetch_add(len); return true; },
                               [&]() { checks.fetch_add(1); return true; }, ms(2));
        });
        size_t pushed = 0;
        while (checks.load() < 3) {  // a push at least each 200 us: the queue has data at each poll time
            CHECK(ob.push("tok "));
            pushed += 4;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        ob.close();
        consumer.join();
        CHECK(drained && sent.load() == pushed);
    }
    {   // (b) a client that never reads: the consumer is blocked in send; the producer never waits, the stream
        //     is cancelled at the limit, and another stream is served in the same time.
        StreamOutbox dead(64 * 1024), live(64 * 1024);
        Gate gate;
        std::atomic<size_t> dead_sent{0};
        bool dead_ok = true, live_ok = false;
        std::thread dead_consumer([&]() {
            dead_ok = dead.drain(
                [&](const char*, size_t len) {
                    dead_sent.fetch_add(len);
                    gate.enter_and_wait();  // send() of a dead client: does not return
                    return false;           // then it fails (send timeout)
                },
                []() { return true; }, ms(1));
        });
        std::string live_got, live_want;
        std::thread live_consumer([&]() {
            live_ok = live.drain([&](const char* d, size_t len) { live_got.append(d, len); return true; },
                                 []() { return true; }, ms(1));
        });
        const std::string frame(1024, 'x');
        CHECK(dead.push(frame));
        gate.wait_entered();  // the dead consumer is now blocked
        int accepted = 1;
        bool refused = false;
        for (int i = 0; i < 200 && !refused; ++i) {  // 200 KiB into a 64 KiB queue: each push returns at once
            if (dead.push(frame)) ++accepted;
            else refused = true;
            const std::string lf = "live " + std::to_string(i) + "\n";
            live_want += lf;
            CHECK(live.push(lf));
        }
        CHECK(refused);                                   // the limit was hit: the scheduler cancels this stream
        CHECK(accepted == 1 + 64);                        // one frame in the blocked send, 64 KiB in the queue
        CHECK(dead.overflowed() && dead.failed());
        CHECK(!dead.push(frame));
        live.close();
        live_consumer.join();                             // the other stream ends while the dead one is blocked
        CHECK(live_ok && live_got == live_want && !live.failed());
        dead.close();
        gate.release();
        dead_consumer.join();
        CHECK(!dead_ok && dead_sent.load() == 1024);      // nothing more was sent after the failure
    }
    {   // a send failure: later bytes are dropped, drain waits for close and reports the failure
        StreamOutbox ob(1 << 20);
        std::atomic<int> sends{0}, idles{0};
        bool drained = true;
        std::thread consumer([&]() {
            drained = ob.drain([&](const char*, size_t) { sends.fetch_add(1); return false; },
                               [&]() { idles.fetch_add(1); return true; }, ms(1));
        });
        CHECK(ob.push("a"));
        while (!ob.failed()) std::this_thread::yield();
        CHECK(!ob.push("b") && !ob.overflowed());
        std::this_thread::sleep_for(ms(5));
        ob.close();
        consumer.join();
        CHECK(!drained && sends.load() == 1);
        CHECK(idles.load() == 0);  // no client poll after the failure
    }
    {   // the client goes away while nothing is to send (idle returns false)
        StreamOutbox ob(1 << 20);
        std::atomic<int> idles{0};
        bool drained = true;
        std::thread consumer([&]() {
            drained = ob.drain([](const char*, size_t) { return true; },
                               [&]() { return idles.fetch_add(1) < 2; }, ms(1));
        });
        while (!ob.failed()) std::this_thread::yield();
        CHECK(idles.load() == 3);
        CHECK(!ob.push("late"));
        ob.close();
        consumer.join();
        CHECK(!drained && idles.load() == 3);
    }
    {   // the limit is exact; close with an empty queue
        StreamOutbox ob2(16);
        CHECK(ob2.push("0123456789abcdef"));   // exactly the limit
        CHECK(!ob2.push("g") && ob2.overflowed());
        StreamOutbox ob3(16);
        ob3.close();
        CHECK(ob3.drain([](const char*, size_t) { return true; }, []() { return true; }, ms(1)));
    }
    std::printf("[PASS] test_stream_outbox\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Response streams over loopback sockets: a slow or dead client must not hold the producer (scheduler) thread.
// ---------------------------------------------------------------------------------------------------------
struct LoopPair {
    TestSock server = static_cast<TestSock>(-1);  // the accepted connection (server side)
    TestSock client = static_cast<TestSock>(-1);
};

// Connected TCP pair on 127.0.0.1. small_buffers: small socket buffers, so that a client that does not read
// blocks the sender after a few 100 KiB.
bool make_loop_pair(LoopPair& p, bool small_buffers) {
    TestSock ls = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) return false;
    if (listen(ls, 1) != 0) return false;
    socklen_t alen = sizeof(addr);
    if (getsockname(ls, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) return false;
    p.client = socket(AF_INET, SOCK_STREAM, 0);
    int buf_bytes = 8 * 1024;
    if (small_buffers) setsockopt(p.client, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_bytes), sizeof(buf_bytes));
    if (connect(p.client, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) return false;
    p.server = accept(ls, nullptr, nullptr);
    test_close_sock(ls);
    if (p.server == static_cast<TestSock>(-1)) return false;
    if (small_buffers) setsockopt(p.server, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_bytes), sizeof(buf_bytes));
    return true;
}

// Reads from `s` until `want` bytes have come or the peer closes.
std::string read_n(TestSock s, size_t want) {
    std::string got;
    char buf[65536];
    while (got.size() < want) {
        const auto n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        got.append(buf, static_cast<size_t>(n));
    }
    return got;
}

bool wait_flag(const std::atomic<bool>& f, int seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (!f.load()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

int test_stream_pump_loopback() {
#if defined(_WIN32)
    WSADATA wsa{};
    CHECK(WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#else
    std::signal(SIGPIPE, SIG_IGN);  // a send to a closed peer returns an error
#endif
    using Clk = std::chrono::steady_clock;
    const std::string frame(64 * 1024, 'k');
    CHECK(kClientSendTimeoutMs == 30000 && kClientRecvTimeoutMs == 30000);  // the limits of the live server
    CHECK(kStreamOutboxMaxBytes == 4ULL * 1024 * 1024 && kSendChunkBytes == 64 * 1024);

    {   // 1. A client that reads: all bytes arrive in order, the request is not cancelled.
        LoopPair p;
        CHECK(make_loop_pair(p, false));
        configure_client_socket(static_cast<intptr_t>(p.server), 30000, 30000);
        StreamOutbox out(4 * 1024 * 1024);
        std::atomic<bool> disconnected{false}, cancel{false};
        bool slow = true;
        StreamEnd how = StreamEnd::SendFailed;
        std::thread conn([&]() { slow = pump_stream(static_cast<intptr_t>(p.server), out, disconnected, cancel, &how); });
        std::string want;
        for (int i = 0; i < 300; ++i) {
            const std::string f = "data: {\"i\":" + std::to_string(i) + "}\n\n";
            want += f;
            CHECK(out.push(f));
        }
        std::string got;
        std::thread client([&]() { got = read_n(p.client, want.size()); });
        client.join();
        out.close();
        conn.join();
        CHECK(got == want && !slow && !disconnected.load() && !cancel.load());
        CHECK(how == StreamEnd::Completed);
        // TCP keepalive is on for a client socket (a dead network path is then seen without a send).
        int ka = 0;
        socklen_t ka_len = sizeof(ka);
        CHECK(getsockopt(p.server, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<char*>(&ka), &ka_len) == 0 && ka != 0);
        CHECK(kClientKeepaliveIdleMs == 60000 && kClientKeepaliveIntervalMs == 15000 && kClientKeepaliveProbes == 10);
        CHECK(set_client_keepalive(static_cast<intptr_t>(p.server), 5000, 1000, 3));
#if !defined(_WIN32)
        int v = 0;
        socklen_t v_len = sizeof(v);
        CHECK(getsockopt(p.server, IPPROTO_TCP, TCP_KEEPINTVL, &v, &v_len) == 0 && v == 1);
        CHECK(getsockopt(p.server, IPPROTO_TCP, TCP_KEEPCNT, &v, &v_len) == 0 && v == 3);
#endif
        CHECK(!set_client_keepalive(static_cast<intptr_t>(-1), 5000, 1000, 3));  // not a socket
        CHECK(std::string(stream_end_name(StreamEnd::Completed)) == "completed" &&
              std::string(stream_end_name(StreamEnd::ClientClosed)) == "client_closed" &&
              std::string(stream_end_name(StreamEnd::SendFailed)) == "send_failed" &&
              std::string(stream_end_name(StreamEnd::SendTimedOut)) == "send_timeout" &&
              std::string(stream_end_name(StreamEnd::OutboxFull)) == "outbox_full" &&
              std::string(stream_end_name(static_cast<StreamEnd>(99))) == "unknown");
        CHECK(send_all_status(static_cast<intptr_t>(p.server), "x", 1) == SendStatus::Ok);
        test_close_sock(p.server);
        test_close_sock(p.client);
    }
    {   // 2. A client that never reads (send timeout 300 ms), beside a client that reads. The producer pushes to
        //    both and never waits; the dead stream is cancelled by the send timeout; the live stream gets all bytes.
        LoopPair dead, live;
        CHECK(make_loop_pair(dead, true));
        CHECK(make_loop_pair(live, false));
        configure_client_socket(static_cast<intptr_t>(dead.server), 30000, 300);
        configure_client_socket(static_cast<intptr_t>(live.server), 30000, 30000);
        StreamOutbox dead_out(256ULL * 1024 * 1024), live_out(256ULL * 1024 * 1024);  // large: the limit is the timeout
        std::atomic<bool> dead_disc{false}, dead_cancel{false}, live_disc{false}, live_cancel{false};
        bool dead_slow = false, live_slow = true;
        StreamEnd dead_how = StreamEnd::Completed;
        std::thread dead_conn([&]() { dead_slow = pump_stream(static_cast<intptr_t>(dead.server), dead_out, dead_disc, dead_cancel, &dead_how); });
        std::thread live_conn([&]() { live_slow = pump_stream(static_cast<intptr_t>(live.server), live_out, live_disc, live_cancel); });
        const int frames = 64;  // 4 MiB for each stream
        std::string live_got;
        std::thread live_client([&]() { live_got = read_n(live.client, frames * frame.size()); });
        double max_push_ms = 0.0;
        const Clk::time_point t0 = Clk::now();
        for (int i = 0; i < frames; ++i) {
            const Clk::time_point p0 = Clk::now();
            (void)dead_out.push(frame);  // refused after the timeout has failed the stream
            CHECK(live_out.push(frame));
            max_push_ms = std::max(max_push_ms, std::chrono::duration<double, std::milli>(Clk::now() - p0).count());
        }
        const double push_all_ms = std::chrono::duration<double, std::milli>(Clk::now() - t0).count();
        live_client.join();  // the live stream is complete while the dead client still blocks its own thread
        CHECK(live_got.size() == frames * frame.size());
        CHECK(wait_flag(dead_cancel, 60));  // the send timeout cancels the request of the dead client
        const double cancel_ms = std::chrono::duration<double, std::milli>(Clk::now() - t0).count();
        CHECK(dead_disc.load());
        CHECK(!dead_out.push(frame));  // the stream has failed: the scheduler stops it
        dead_out.close();              // the scheduler ends the cancelled request
        live_out.close();
        dead_conn.join();
        live_conn.join();
        CHECK(dead_slow && !dead_out.overflowed() && dead_how == StreamEnd::SendTimedOut);
        CHECK(!live_slow && !live_disc.load() && !live_cancel.load());
        CHECK(send_all_status(static_cast<intptr_t>(dead.server), frame.data(), frame.size()) != SendStatus::Ok);
        std::printf("       dead client: %d pushes of 64 KiB to each stream in %.2f ms (longest push %.3f ms), "
                    "cancel by the 300 ms send timeout after %.0f ms\n", frames, push_all_ms, max_push_ms, cancel_ms);
        test_close_sock(dead.server);
        test_close_sock(dead.client);
        test_close_sock(live.server);
        test_close_sock(live.client);
    }
    {   // 3. A client that never reads and a small outbox: the stream is cancelled when the outbox is full.
        LoopPair p;
        CHECK(make_loop_pair(p, true));
        configure_client_socket(static_cast<intptr_t>(p.server), 30000, 1500);
        StreamOutbox out(256 * 1024);
        std::atomic<bool> disconnected{false}, cancel{false};
        bool slow = false;
        StreamEnd how = StreamEnd::Completed;
        std::thread conn([&]() { slow = pump_stream(static_cast<intptr_t>(p.server), out, disconnected, cancel, &how); });
        int accepted = 0;
        for (int i = 0; i < 200; ++i) {
            if (!out.push(frame)) break;
            ++accepted;
        }
        CHECK(accepted < 200 && out.overflowed());  // on_event returns false here: the scheduler cancels the request
        out.close();
        conn.join();
        CHECK(slow && disconnected.load() && how == StreamEnd::OutboxFull);
        test_close_sock(p.server);
        test_close_sock(p.client);
    }
    {   // 4. The client closes the connection: found by the 50 ms poll, the request is cancelled, not "slow".
        LoopPair p;
        CHECK(make_loop_pair(p, false));
        configure_client_socket(static_cast<intptr_t>(p.server), 30000, 30000);
        StreamOutbox out(4 * 1024 * 1024);
        std::atomic<bool> disconnected{false}, cancel{false};
        bool slow = true;
        StreamEnd how = StreamEnd::Completed;
        std::thread conn([&]() { slow = pump_stream(static_cast<intptr_t>(p.server), out, disconnected, cancel, &how); });
        test_close_sock(p.client);
        CHECK(wait_flag(cancel, 60));
        CHECK(disconnected.load());
        out.close();
        conn.join();
        CHECK(!slow && how == StreamEnd::ClientClosed);
        // sends to the closed peer fail (the first one can still be accepted by the local stack)
        SendStatus rc = SendStatus::Ok;
        for (int i = 0; i < 50 && rc == SendStatus::Ok; ++i) {
            rc = send_all_status(static_cast<intptr_t>(p.server), frame.data(), frame.size());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(rc == SendStatus::Failed);
        test_close_sock(p.server);
    }
    {   // 6. Disconnect test of a client socket: no data, data to read (not a disconnect), reset connection.
        LoopPair p;
        CHECK(make_loop_pair(p, false));
        CHECK(!is_client_socket_disconnected(static_cast<intptr_t>(p.server)));
        CHECK(send(p.client, "GET", 3, 0) == 3);  // a pipelined request, not a disconnect
        bool readable = false;
        for (int i = 0; i < 2500 && !readable; ++i) {
            char c = 0;
            readable = (recv(p.server, &c, 1, MSG_PEEK) == 1);
            if (!readable) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(readable);
        CHECK(!is_client_socket_disconnected(static_cast<intptr_t>(p.server)));
        test_close_sock(p.client);
        test_close_sock(p.server);

        // A reset connection (close with linger 0, nothing to read): the check reads the socket error.
        LoopPair q;
        CHECK(make_loop_pair(q, false));
        linger lg{};
        lg.l_onoff = 1;
        lg.l_linger = 0;
        setsockopt(q.client, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
        test_close_sock(q.client);
        bool gone = false;
        for (int i = 0; i < 2500 && !gone; ++i) {
            gone = is_client_socket_disconnected(static_cast<intptr_t>(q.server));
            if (!gone) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK(gone);
        test_close_sock(q.server);
    }
    {   // 7. The connection is reset while the connection thread waits in send(): the stream ends as a failed
        //    send (not a timeout, not "slow").
        LoopPair p;
        CHECK(make_loop_pair(p, true));
        configure_client_socket(static_cast<intptr_t>(p.server), 30000, 30000);
        StreamOutbox out(256ULL * 1024 * 1024);
        std::atomic<bool> disconnected{false}, cancel{false};
        bool slow = true;
        StreamEnd how = StreamEnd::Completed;
        std::thread conn([&]() { slow = pump_stream(static_cast<intptr_t>(p.server), out, disconnected, cancel, &how); });
        for (int i = 0; i < 64; ++i) CHECK(out.push(frame));  // 4 MiB: the client does not read, send() waits
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        CHECK(!cancel.load());
        linger lg{};
        lg.l_onoff = 1;
        lg.l_linger = 0;
        setsockopt(p.client, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
        test_close_sock(p.client);
        CHECK(wait_flag(cancel, 60));
        out.close();
        conn.join();
        CHECK(!slow && disconnected.load() && how == StreamEnd::SendFailed);
        test_close_sock(p.server);
    }
    {   // 5. send_bytes status of a send timeout
        LoopPair p;
        CHECK(make_loop_pair(p, true));
        configure_client_socket(static_cast<intptr_t>(p.server), 30000, 200);
        const std::string big(8 * 1024 * 1024, 'z');
        CHECK(send_all_status(static_cast<intptr_t>(p.server), big.data(), big.size()) == SendStatus::TimedOut);
        test_close_sock(p.server);
        test_close_sock(p.client);
    }
#if defined(_WIN32)
    WSACleanup();
#endif
    std::printf("[PASS] test_stream_pump_loopback\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Benchmark of the admission path (CPU, host backend; the files are in the OS file cache after the write)
// ---------------------------------------------------------------------------------------------------------
int run_bench(const InklingConfig& cfg, size_t n_blocks, int reps) {
    using Clk = std::chrono::steady_clock;
    auto ms_since = [](Clk::time_point t0) { return std::chrono::duration<double, std::milli>(Clk::now() - t0).count(); };
    const KvLayout layout = KvLayout::from_config(cfg, true, true);  // k4v4-g3, as the live server
    Fixture fx;
    if (!build_fixture(fx, layout, "bench", n_blocks, 0, 0x600, 0x9401ULL)) return 1;
    const int total = static_cast<int>(n_blocks * kKvBlockTokens);
    const double mb = static_cast<double>(n_blocks * layout.global_block_bytes()) / (1024.0 * 1024.0);
    std::printf("bench: %zu blocks (%d tokens, %.1f MiB of KV blocks), %d reps, layout %s\n", n_blocks, total, mb, reps,
                layout.label());
    std::vector<double> t_sync, t_idle, t_busy, t_busy_pump_max, t_begin;
    std::vector<int> busy_rounds;
    for (int rep = 0; rep < reps; ++rep) {
        {   // A. synchronous acquire (the path before the change)
            Session s(fx, n_blocks + 8, 1);
            SequenceKvState seq = s.new_seq(1);
            const auto t0 = Clk::now();
            const PrefixAcquireResult res = s.cache->acquire_prefix(fx.prompt, seq);
            t_sync.push_back(ms_since(t0));
            if (res.reused_tokens != total) return 1;
            seq.release_all(*s.pool);
        }
        for (int busy = 0; busy < 2; ++busy) {
            // B. asynchronous restore, owner idle (waits for the wake of the I/O thread)
            // C. asynchronous restore, owner busy: one poll between "rounds" of 100 ms
            Session s(fx, n_blocks + 8, 1);
            std::mutex m;
            std::condition_variable cv;
            bool wake = false;
            PrefixRestoreRunner runner(*s.cache, [&]() {
                {
                    std::lock_guard<std::mutex> lk(m);
                    wake = true;
                }
                cv.notify_all();
            });
            SequenceKvState seq = s.new_seq(1);
            PrefixAcquireResult out{};
            const auto t0 = Clk::now();
            if (!runner.start(fx.prompt, seq, out)) return 1;
            const double begin_ms = ms_since(t0);
            double pump_max = 0.0;
            int rounds = 0;
            for (;;) {
                const auto p0 = Clk::now();
                const bool done = runner.poll(out);
                pump_max = std::max(pump_max, ms_since(p0));
                if (done) break;
                if (busy) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    ++rounds;
                } else {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait_for(lk, std::chrono::milliseconds(50), [&]() { return wake; });
                    wake = false;
                }
            }
            const double total_ms = ms_since(t0);
            if (out.reused_tokens != total || runner.sync_fallbacks() != 0) return 1;
            if (busy) {
                t_busy.push_back(total_ms);
                t_busy_pump_max.push_back(pump_max);
                busy_rounds.push_back(rounds);
            } else {
                t_idle.push_back(total_ms);
                t_begin.push_back(begin_ms);
            }
            seq.release_all(*s.pool);
        }
    }
    auto line = [](const char* name, std::vector<double> v) {
        std::sort(v.begin(), v.end());
        std::printf("  %-44s min %9.2f  median %9.2f  max %9.2f ms\n", name, v.front(), v[v.size() / 2], v.back());
    };
    line("A sync acquire_prefix (scheduler blocked)", t_sync);
    line("B async restore, idle owner (wall)", t_idle);
    line("B   of it: start call on the owner thread", t_begin);
    line("C async restore, owner in 100 ms rounds (wall)", t_busy);
    line("C   longest single poll on the owner thread", t_busy_pump_max);
    std::printf("  C rounds done by the owner during the restore: %d .. %d\n",
                *std::min_element(busy_rounds.begin(), busy_rounds.end()),
                *std::max_element(busy_rounds.begin(), busy_rounds.end()));
    std::error_code ec;
    fs::remove_all(fx.root, ec);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    InklingConfig cfg;
    std::string err;
    if (!test_fixture::load_test_config("", cfg, nullptr, &err)) {
        std::fprintf(stderr, "Config load error: %s\n", err.c_str());
        return 1;
    }
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const size_t blocks = (argc >= 3) ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 4500;
        const int reps = (argc >= 4) ? std::atoi(argv[3]) : 5;
        return run_bench(cfg, blocks, reps);
    }

    if (test_stream_outbox() != 0) return 1;
    if (test_stream_pump_loopback() != 0) return 1;

    const KvLayout layout = KvLayout::from_config(cfg, true);  // k4v4: compact blocks for fast unit tests
    const size_t stage_blocks = std::max<size_t>(1, SsdCacheStore::kStageBufferBytes / layout.global_block_bytes());
    Fixture big, mid;
    // big: 6 runs of the staged read (more than the 4 stage buffers), checkpoint beyond the sliding window.
    if (!build_fixture(big, layout, "big", 5 * stage_blocks + 30, 0, 0x100, 0x9001ULL)) {
        std::fprintf(stderr, "FAIL build big fixture\n");
        return 1;
    }
    // mid: 24 blocks with a second checkpoint after 8 blocks.
    if (!build_fixture(mid, layout, "mid", 24, 8, 0x200, 0x9002ULL)) {
        std::fprintf(stderr, "FAIL build mid fixture\n");
        return 1;
    }
    int rc = 0;
    if (rc == 0) rc = test_staged_read(big, layout);
    if (rc == 0) rc = test_staged_read_pins_pack(layout);
    if (rc == 0) rc = test_async_restore_equals_sync(big);
    if (rc == 0) rc = test_restore_does_not_block_rounds_or_status(big);
    if (rc == 0) rc = test_cancel_during_restore(big);
    if (rc == 0) rc = test_finish_preconditions(mid);
    if (rc == 0) rc = test_eviction_racing_restore(mid);
    if (rc == 0) rc = test_bad_checksum_not_visible(layout);
    if (rc == 0) rc = test_ckpt_read_errors(layout);
    if (rc == 0) rc = test_restore_alloc_failure(big, mid);
    if (rc == 0) rc = test_restore_runner(big, mid);
    if (rc == 0) rc = test_restore_threads_stress(big);
    std::error_code ec;
    fs::remove_all(big.root, ec);
    fs::remove_all(mid.root, ec);
    if (rc != 0) return rc;
    std::printf("\nALL SCHEDULER-STALL UNIT TESTS PASSED!\n");
    return 0;
}
