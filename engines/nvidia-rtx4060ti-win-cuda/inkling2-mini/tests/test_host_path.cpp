// Host-side path of a cold prefill: CPU tests (no CUDA) of
//   - the reserved form of the SSD pack and checkpoint writes (SsdCacheStore::reserve_* / write_reserved_*),
//   - the deferred SSD write-through of PrefixCache::insert_checkpoint (persist_pump and the rules that complete
//     a pending write),
//   - the kept RAM buffers and the queued VRAM -> RAM copies of the eviction calls,
//   - the host-side switches from the environment,
//   - the host-time counters and the idle-wait rule of the scheduler loop (src/core/host_times.hpp).
// The random driver of tests/test_prefix_evict.cpp proves that no switch changes a cache decision.
//
//   ink4060_test_host_path                 all tests
//   ink4060_test_host_path --bench [MIB]   wall time of a checkpoint insert of MIB (default 457) of blocks of the
//                                          model size: direct write against deferred write (host memory backend)

#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#include "core/host_times.hpp"
#include "test_backends.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

namespace fs = std::filesystem;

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
    std::vector<uint8_t> want(bytes);
    fill_pattern(want.data(), bytes, seed);
    return std::memcmp(want.data(), ptr, bytes) == 0;
}

fs::path make_temp_dir(const std::string& tag) {
    static std::atomic<uint64_t> n{0};
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() /
                 fs::path("ink4060_host_" + std::to_string(now_ns) + "_" + std::to_string(n.fetch_add(1)) + "_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

std::string path_utf8(const fs::path& p) {
#if defined(_WIN32)
    auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
    return p.string();
#endif
}

size_t count_files(const fs::path& root, const std::string& prefix) {
    size_t n = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); ++it) {
        // complete files only (a file in work has another extension)
        if (it->is_regular_file() && it->path().filename().string().rfind(prefix, 0) == 0 &&
            it->path().extension() == ".bin") {
            ++n;
        }
    }
    return n;
}

KvLayout small_layout() {
    KvLayout l;
    l.num_global_visits = 1;
    l.num_local_visits = 1;
    l.kv_heads = 1;
    l.head_dim = 32;
    l.sliding_window = 32;
    l.conv_state_bytes = 48;
    l.k4v4 = true;
    l.global_k3v3 = true;
    return l;
}

std::vector<int32_t> make_tokens(int blocks, int32_t base) {
    std::vector<int32_t> t(static_cast<size_t>(blocks) * kKvBlockTokens);
    for (size_t i = 0; i < t.size(); ++i) t[i] = base + static_cast<int32_t>(i);
    return t;
}

std::vector<uint64_t> chain_hashes(const std::vector<int32_t>& tokens) {
    std::vector<uint64_t> out;
    uint64_t parent = 0;
    for (size_t b = 0; b < tokens.size() / kKvBlockTokens; ++b) {
        parent = hash_token_block(parent, tokens.data() + b * kKvBlockTokens);
        out.push_back(parent);
    }
    return out;
}

// A pool, a cache and an SSD store on a temporary directory; block and checkpoint bytes are patterns of the
// chain hash, so each restored byte can be checked.
struct Env {
    KvLayout layout = small_layout();
    size_t gblk = layout.global_block_bytes();
    std::shared_ptr<DeferredCopyBackend> backend = std::make_shared<DeferredCopyBackend>();
    std::unique_ptr<DynamicKvPool> pool;
    std::unique_ptr<PrefixCache> cache;
    std::shared_ptr<SsdCacheStore> ssd;
    fs::path root;
    std::mutex mu;
    std::condition_variable cv;
    uint64_t notifies = 0;

    bool open(size_t pool_blocks, size_t ram_budget, uint64_t ssd_budget, const PrefixCacheTuning& t,
              bool write_through = true, const fs::path& reuse_root = fs::path()) {
        pool = std::make_unique<DynamicKvPool>(layout, pool_blocks * gblk, 3, backend);
        cache = std::make_unique<PrefixCache>(*pool, ram_budget);
        cache->set_tuning(t);
        cache->set_persist_notify([this]() {
            {
                std::lock_guard<std::mutex> lk(mu);
                ++notifies;
            }
            cv.notify_all();
        });
        root = reuse_root.empty() ? make_temp_dir("env") : reuse_root;
        ssd = std::make_shared<SsdCacheStore>();
        const SsdNamespaceKey ns = compute_ssd_namespace_key(0xA11CEULL, 0xB0BULL, layout);
        if (!ssd->open(path_utf8(root), ssd_budget, ns, layout)) return false;
        cache->attach_ssd_store(ssd, write_through);
        return true;
    }

    ~Env() {
        cache.reset();
        ssd.reset();
        std::error_code ec;
        if (!root.empty()) fs::remove_all(root, ec);
    }

    // A sequence with its own blocks for `toks` (no prefix acquire), filled with the patterns.
    bool make_seq(SequenceKvState& seq, const std::vector<int32_t>& toks) {
        seq.local_slot_id = pool->acquire_local_slot();
        if (seq.local_slot_id < 0) return false;
        const std::vector<uint64_t> ch = chain_hashes(toks);
        if (!seq.ensure_capacity(*pool, static_cast<int>(toks.size()))) return false;
        for (size_t b = 0; b < ch.size(); ++b) fill_pattern(pool->vram_block_ptr(seq.global_blocks[b]), gblk, ch[b]);
        seq.num_tokens = static_cast<int>(toks.size());
        ActiveLocalSlot* slot = pool->local_slot(seq.local_slot_id);
        slot->current_pos = seq.num_tokens;
        fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, ch.back() ^ 0xC0DEULL);
        fill_pattern(slot->swa_rings_vram, layout.local_ring_full_bytes(), (ch.back() ^ 0xC0DEULL) + 1);
        return true;
    }

    // Full prefix hit of `toks` with a check of each restored byte. 0 = good.
    int check_hit(const std::vector<int32_t>& toks, PrefixAcquireResult* out = nullptr) {
        const std::vector<uint64_t> ch = chain_hashes(toks);
        SequenceKvState seq;
        seq.local_slot_id = pool->acquire_local_slot();
        CHECK(seq.local_slot_id >= 0);
        const PrefixAcquireResult acq = cache->acquire_prefix(toks, seq);
        if (out) *out = acq;
        CHECK(acq.reused_tokens == static_cast<int>(toks.size()));
        CHECK(acq.restored_checkpoint);
        CHECK(seq.global_blocks.size() == ch.size());
        for (size_t b = 0; b < ch.size(); ++b) {
            CHECK(verify_pattern(pool->vram_block_ptr(seq.global_blocks[b]), gblk, ch[b]));
        }
        const ActiveLocalSlot* slot = pool->local_slot(seq.local_slot_id);
        CHECK(verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, ch.back() ^ 0xC0DEULL));
        if (acq.reused_tokens >= layout.sliding_window) {
            CHECK(verify_pattern(slot->swa_rings_vram, layout.local_ring_full_bytes(), (ch.back() ^ 0xC0DEULL) + 1));
        }
        seq.release_all(*pool);
        return 0;
    }

    // persist_pump until no write is pending; between the calls it waits for the writer thread.
    void pump_all() {
        while (cache->persist_pump()) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::milliseconds(20));
        }
    }
};

PrefixCacheTuning tuning(size_t persist_bufs, bool index = true, size_t recycle = 256, bool batch = true) {
    PrefixCacheTuning t;
    t.persist_pump_bufs = 0;
    t.lru_index = index;
    t.lru_index_check = index;
    t.block_recycle_max = recycle;
    t.batch_copy = batch;
    t.persist_stage_bufs = persist_bufs;
    return t;
}

// ------------------------------------------------------------------------------------------------------------
// SsdCacheStore: reserve + write_reserved gives the index and the file of the direct write
// ------------------------------------------------------------------------------------------------------------

struct StoreEnv {
    KvLayout layout = small_layout();
    size_t gblk = layout.global_block_bytes();
    std::shared_ptr<DeferredCopyBackend> backend = std::make_shared<DeferredCopyBackend>();
    std::unique_ptr<DynamicKvPool> pool;
    std::shared_ptr<SsdCacheStore> ssd = std::make_shared<SsdCacheStore>();
    fs::path root = make_temp_dir("store");
    std::vector<std::vector<uint8_t>> data;

    bool open(uint64_t budget) {
        pool = std::make_unique<DynamicKvPool>(layout, 64 * gblk, 2, backend);
        const SsdNamespaceKey ns = compute_ssd_namespace_key(0x5701ULL, 0x5702ULL, layout);
        return ssd->open(path_utf8(root), budget, ns, layout);
    }
    ~StoreEnv() {
        ssd.reset();
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::vector<SsdWriteBlockInput> inputs(int n, uint64_t seed) {
        std::vector<SsdWriteBlockInput> v;
        uint64_t parent = 0;
        for (int i = 0; i < n; ++i) {
            SsdWriteBlockInput in{};
            in.hash = seed * 1000 + static_cast<uint64_t>(i) + 1;
            in.parent_hash = parent;
            in.block_index = i;
            for (int k = 0; k < kKvBlockTokens; ++k) in.tokens[k] = static_cast<int32_t>(seed) + i * 16 + k;
            data.emplace_back(gblk);
            fill_pattern(data.back().data(), gblk, in.hash);
            in.ram_ptr = data.back().data();
            parent = in.hash;
            v.push_back(in);
        }
        return v;
    }
    // The batch source of a reserved write: the RAM copies, one after the other.
    SsdCacheStore::PackBatchFn source(const std::vector<SsdWriteBlockInput>& in, std::vector<uint8_t>& buf) {
        return [&in, &buf, this](size_t base, size_t count) -> const uint8_t* {
            buf.resize(count * gblk);
            for (size_t j = 0; j < count; ++j) std::memcpy(buf.data() + j * gblk, in[base + j].ram_ptr, gblk);
            return buf.data();
        };
    }
    int read_back(const std::vector<SsdWriteBlockInput>& in, uint64_t pack_id, bool want_ok) {
        std::vector<SsdReadBlockReq> reqs;
        std::vector<BlockId> blocks;
        for (uint32_t i = 0; i < in.size(); ++i) {
            const BlockId b = pool->alloc_vram_block();
            CHECK(b != kInvalidBlock);
            blocks.push_back(b);
            reqs.push_back(SsdReadBlockReq{in[i].hash, pack_id, i, b});
        }
        const bool ok = ssd->read_blocks_to_pool(*pool, reqs);
        CHECK(ok == want_ok);
        for (uint32_t i = 0; ok && i < in.size(); ++i) {
            CHECK(verify_pattern(pool->vram_block_ptr(blocks[i]), gblk, in[i].hash));
        }
        for (BlockId b : blocks) pool->release_vram_block(b);
        return 0;
    }
};

int test_reserved_pack_equals_direct() {
    StoreEnv a, b;
    CHECK(a.open(64ULL << 20) && b.open(64ULL << 20));
    const auto in_a = a.inputs(5, 7);
    const auto in_b = b.inputs(5, 7);

    uint64_t id_a = 0, bytes_a = 0;
    CHECK(a.ssd->write_block_pack(*a.pool, in_a, nullptr, id_a, &bytes_a));

    SsdCacheStore::SsdPackReservation r;
    CHECK(b.ssd->reserve_block_pack(in_b, nullptr, r));
    CHECK(count_files(b.root, "blk_") == 0);  // no file yet
    // The index of the reserved pack is the index of the written pack.
    const SsdStoreStats sa = a.ssd->stats(), sb = b.ssd->stats();
    CHECK(sa.used_bytes == sb.used_bytes && sa.used_bytes == bytes_a);
    CHECK(sa.stored_blocks == 5 && sb.stored_blocks == 5 && sb.stored_packs == 1);
    CHECK(sa.total_bytes_written == sb.total_bytes_written);
    const auto la = a.ssd->list_blocks();
    auto lb = b.ssd->list_blocks();
    CHECK(la.size() == 5 && lb.size() == 5);
    for (size_t i = 0; i < 5; ++i) {
        CHECK(la[i].hash == lb[i].hash && la[i].slot_index == lb[i].slot_index);
        CHECK(la[i].last_access_tick == lb[i].last_access_tick);
        CHECK(lb[i].payload_checksum == 0 && la[i].payload_checksum != 0);
    }

    std::vector<uint8_t> buf;
    CHECK(b.ssd->write_reserved_block_pack(r, in_b, b.source(in_b, buf)));
    CHECK(count_files(b.root, "blk_") == 1);
    lb = b.ssd->list_blocks();
    for (size_t i = 0; i < 5; ++i) CHECK(la[i].payload_checksum == lb[i].payload_checksum);
    CHECK(b.ssd->stats().used_bytes == sa.used_bytes);
    CHECK(a.read_back(in_a, id_a, true) == 0);
    CHECK(b.read_back(in_b, r.pack_id, true) == 0);

    // A failed write: no file, and cancel takes the entry and its bytes back.
    const auto in2 = b.inputs(3, 9);
    SsdCacheStore::SsdPackReservation r2;
    CHECK(b.ssd->reserve_block_pack(in2, nullptr, r2));
    CHECK(b.ssd->stats().stored_blocks == 8);
    CHECK(!b.ssd->write_reserved_block_pack(r2, in2, [](size_t, size_t) -> const uint8_t* { return nullptr; }));
    b.ssd->cancel_reserved_block_pack(r2);
    b.ssd->cancel_reserved_block_pack(r2);  // no entry: no effect
    const SsdStoreStats sc = b.ssd->stats();
    CHECK(sc.stored_blocks == 5 && sc.used_bytes == sa.used_bytes && sc.total_bytes_written == sa.total_bytes_written);
    CHECK(sc.total_evictions == 0 && count_files(b.root, "blk_") == 1);
    std::vector<uint64_t> ev_p, ev_c;
    b.ssd->drain_evictions(ev_p, ev_c);
    CHECK(ev_p.empty() && ev_c.empty());

    // Nothing to reserve / no place in the budget.
    SsdCacheStore::SsdPackReservation r3;
    CHECK(!b.ssd->reserve_block_pack({}, nullptr, r3));
    StoreEnv tiny;
    CHECK(tiny.open(4096));
    CHECK(!tiny.ssd->reserve_block_pack(tiny.inputs(40, 3), nullptr, r3));
    SsdCacheStore closed;
    CHECK(!closed.reserve_block_pack(in2, nullptr, r3));
    SsdCacheStore::SsdCkptReservation cr0;
    CHECK(closed.reserve_hybrid_checkpoint(1, 16, 16, 8, 8, nullptr, cr0) == SsdCacheStore::ReserveResult::kFailed);

    // The direct write when another write takes the place of the pack during its file write (second budget
    // check, as before): no pack, no file.
    {
        StoreEnv s;
        CHECK(s.open(a.ssd->stats().used_bytes + 64));  // place for one pack of 5 blocks
        const auto first = s.inputs(5, 31), second = s.inputs(5, 32);
        std::unordered_set<uint64_t> prot;
        std::vector<uint8_t> tmp;
        const auto inner = s.source(first, tmp);
        uint64_t id1 = 0, id2 = 0;
        CHECK(!s.ssd->write_block_pack_staged(first, &prot, id1, [&](size_t base, size_t count) -> const uint8_t* {
            if (id2 == 0 && s.ssd->write_block_pack(*s.pool, second, nullptr, id2)) prot.insert(id2);
            return inner(base, count);
        }));
        CHECK(id1 == 0 && id2 != 0 && s.ssd->stats().stored_blocks == 5 && count_files(s.root, "blk_") == 1);
        CHECK(s.read_back(second, id2, true) == 0);
    }

    // The direct write with no stage buffer fails as before.
    a.backend->fail_pinned_bytes = a.ssd->stage_buffer_bytes();
    uint64_t id_fail = 0;
    CHECK(!a.ssd->write_block_pack(*a.pool, a.inputs(2, 11), nullptr, id_fail));
    a.backend->fail_pinned_bytes = 0;
    CHECK(a.ssd->stats().stored_blocks == 5);
    std::printf("[PASS] test_reserved_pack_equals_direct\n");
    return 0;
}

// The budget eviction can take a reserved pack before its file is written: the late file does not stay.
int test_reserved_pack_evicted_during_write() {
    StoreEnv probe;
    CHECK(probe.open(64ULL << 20));
    const auto pin = probe.inputs(6, 21);
    uint64_t pid = 0, pack_bytes = 0;
    CHECK(probe.ssd->write_block_pack(*probe.pool, pin, nullptr, pid, &pack_bytes));

    StoreEnv s;
    CHECK(s.open(pack_bytes + 64));  // place for one pack
    const auto in1 = s.inputs(6, 21);
    SsdCacheStore::SsdPackReservation r1;
    CHECK(s.ssd->reserve_block_pack(in1, nullptr, r1));
    const auto in2 = s.inputs(6, 22);
    uint64_t id2 = 0;
    CHECK(s.ssd->write_block_pack(*s.pool, in2, nullptr, id2));  // evicts the reserved pack
    std::vector<uint64_t> ev_p, ev_c;
    s.ssd->drain_evictions(ev_p, ev_c);
    CHECK(ev_p.size() == 1 && ev_p[0] == r1.pack_id);
    std::vector<uint8_t> buf;
    CHECK(s.ssd->write_reserved_block_pack(r1, in1, s.source(in1, buf)));  // complete, and removed
    CHECK(count_files(s.root, "blk_") == 1);
    CHECK(s.ssd->stats().stored_blocks == 6 && s.ssd->stats().total_evictions == 1);
    CHECK(s.read_back(in2, id2, true) == 0);
    CHECK(s.read_back(in1, r1.pack_id, false) == 0);
    std::printf("[PASS] test_reserved_pack_evicted_during_write\n");
    return 0;
}

int test_reserved_checkpoint() {
    StoreEnv a, b;
    CHECK(a.open(64ULL << 20) && b.open(64ULL << 20));
    const size_t swa_bytes = a.layout.local_ring_full_bytes();
    const size_t conv_bytes = a.layout.conv_state_bytes;
    std::vector<uint8_t> swa(swa_bytes), conv(conv_bytes), swa_r(swa_bytes), conv_r(conv_bytes);
    fill_pattern(swa.data(), swa_bytes, 1);
    fill_pattern(conv.data(), conv_bytes, 2);
    const int pos = a.layout.sliding_window;
    uint64_t bytes_a = 0;
    CHECK(a.ssd->write_hybrid_checkpoint(0x77, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr, &bytes_a));

    SsdCacheStore::SsdCkptReservation r;
    CHECK(b.ssd->reserve_hybrid_checkpoint(0x77, pos, pos, swa_bytes, conv_bytes, nullptr, r) ==
          SsdCacheStore::ReserveResult::kReserved);
    CHECK(b.ssd->has_hybrid_checkpoint(0x77) && count_files(b.root, "ckpt_") == 0);
    CHECK(a.ssd->stats().used_bytes == b.ssd->stats().used_bytes && b.ssd->stats().used_bytes == bytes_a);
    CHECK(a.ssd->stats().total_bytes_written == b.ssd->stats().total_bytes_written);
    const auto ca = a.ssd->list_checkpoints(), cb = b.ssd->list_checkpoints();
    CHECK(ca.size() == 1 && cb.size() == 1 && ca[0].last_access_tick == cb[0].last_access_tick && cb[0].pos == pos);
    // The same checkpoint again: no new reservation, as the direct write that returns true with no write.
    SsdCacheStore::SsdCkptReservation r_again;
    CHECK(b.ssd->reserve_hybrid_checkpoint(0x77, pos, pos, swa_bytes, conv_bytes, nullptr, r_again) ==
          SsdCacheStore::ReserveResult::kAlreadyStored);
    CHECK(a.ssd->write_hybrid_checkpoint(0x77, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr));
    CHECK(a.ssd->list_checkpoints()[0].last_access_tick == b.ssd->list_checkpoints()[0].last_access_tick);

    CHECK(!b.ssd->write_reserved_hybrid_checkpoint(r, nullptr, conv.data()));
    CHECK(!b.ssd->write_reserved_hybrid_checkpoint(r, swa.data(), nullptr));
    CHECK(b.ssd->write_reserved_hybrid_checkpoint(r, swa.data(), conv.data()));
    CHECK(count_files(b.root, "ckpt_") == 1);
    CHECK(b.ssd->read_hybrid_checkpoint(0x77, pos, swa_r.data(), swa_bytes, conv_r.data(), conv_bytes));
    CHECK(swa_r == swa && conv_r == conv);

    // Cancel of a reservation (failed write).
    SsdCacheStore::SsdCkptReservation r2;
    CHECK(b.ssd->reserve_hybrid_checkpoint(0x78, pos, pos, swa_bytes, conv_bytes, nullptr, r2) ==
          SsdCacheStore::ReserveResult::kReserved);
    b.ssd->cancel_reserved_hybrid_checkpoint(r2);
    b.ssd->cancel_reserved_hybrid_checkpoint(r2);
    CHECK(!b.ssd->has_hybrid_checkpoint(0x78) && b.ssd->stats().used_bytes == bytes_a);
    CHECK(b.ssd->stats().total_bytes_written == a.ssd->stats().total_bytes_written);

    // A checkpoint of another size for the same node takes the place of the old entry (reserved form).
    SsdCacheStore::SsdCkptReservation r3;
    CHECK(b.ssd->reserve_hybrid_checkpoint(0x77, pos / 2, pos / 2, swa_bytes / 2, conv_bytes, nullptr, r3) ==
          SsdCacheStore::ReserveResult::kReserved);
    CHECK(b.ssd->list_checkpoints().size() == 1 && b.ssd->list_checkpoints()[0].pos == pos / 2);
    CHECK(b.ssd->write_reserved_hybrid_checkpoint(r3, swa.data(), conv.data()));
    CHECK(b.ssd->read_hybrid_checkpoint(0x77, pos / 2, swa_r.data(), swa_bytes / 2, conv_r.data(), conv_bytes));

    // No place in the budget, at the first and at the second budget check.
    StoreEnv tiny;
    CHECK(tiny.open(4096));
    SsdCacheStore::SsdCkptReservation rt;
    CHECK(tiny.ssd->reserve_hybrid_checkpoint(0x79, pos, pos, 1 << 20, conv_bytes, nullptr, rt) ==
          SsdCacheStore::ReserveResult::kFailed);
    CHECK(!tiny.ssd->write_hybrid_checkpoint(0x79, pos, pos, swa.data(), 1 << 20, conv.data(), conv_bytes, nullptr));

    // Evicted before its file is written: the late file does not stay.
    StoreEnv s;
    CHECK(s.open(bytes_a + 64));
    SsdCacheStore::SsdCkptReservation r4;
    CHECK(s.ssd->reserve_hybrid_checkpoint(0x80, pos, pos, swa_bytes, conv_bytes, nullptr, r4) ==
          SsdCacheStore::ReserveResult::kReserved);
    CHECK(s.ssd->write_hybrid_checkpoint(0x81, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr));
    CHECK(!s.ssd->has_hybrid_checkpoint(0x80));
    CHECK(s.ssd->write_reserved_hybrid_checkpoint(r4, swa.data(), conv.data()));
    CHECK(count_files(s.root, "ckpt_") == 1);
    // A write that can not make its file.
    SsdCacheStore::SsdCkptReservation r5;
    StoreEnv gone;
    CHECK(gone.open(64ULL << 20));
    CHECK(gone.ssd->reserve_hybrid_checkpoint(0x82, pos, pos, swa_bytes, conv_bytes, nullptr, r5) ==
          SsdCacheStore::ReserveResult::kReserved);
    std::error_code ec;
    fs::remove_all(gone.root, ec);
    CHECK(!gone.ssd->write_reserved_hybrid_checkpoint(r5, swa.data(), conv.data()));
    CHECK(!gone.ssd->write_hybrid_checkpoint(0x83, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr));

    // The file name comes from the node hash. A reservation that the budget took, then a direct write of the same
    // node: the late file of the reservation does not touch the file of the direct write.
    StoreEnv n;
    CHECK(n.open(bytes_a + 64));
    std::vector<uint8_t> swa2(swa_bytes), conv2(conv_bytes);
    fill_pattern(swa2.data(), swa_bytes, 11);
    fill_pattern(conv2.data(), conv_bytes, 12);
    SsdCacheStore::SsdCkptReservation r6;
    CHECK(n.ssd->reserve_hybrid_checkpoint(0x90, pos, pos, swa_bytes, conv_bytes, nullptr, r6) ==
          SsdCacheStore::ReserveResult::kReserved);
    CHECK(n.ssd->write_hybrid_checkpoint(0x91, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr));
    CHECK(!n.ssd->has_hybrid_checkpoint(0x90));
    CHECK(n.ssd->write_hybrid_checkpoint(0x90, pos, pos, swa2.data(), swa_bytes, conv2.data(), conv_bytes, nullptr));
    CHECK(n.ssd->write_reserved_hybrid_checkpoint(r6, swa.data(), conv.data()));
    CHECK(n.ssd->read_hybrid_checkpoint(0x90, pos, swa_r.data(), swa_bytes, conv_r.data(), conv_bytes));
    CHECK(swa_r == swa2 && conv_r == conv2);
    CHECK(count_files(n.root, "ckpt_") == 1);
    size_t all_files = 0;
    for (auto it = fs::recursive_directory_iterator(n.root); it != fs::recursive_directory_iterator(); ++it) {
        if (it->is_regular_file() && it->path().filename().string().find("ckpt_") != std::string::npos) ++all_files;
    }
    CHECK(all_files == 1);  // no temporary file stays

    // The file of a reserved write has the time of its reservation (the order of the files at the next open is
    // the order of the direct write), also when a direct write comes between the reservation and the file.
    StoreEnv m;
    CHECK(m.open(64ULL << 20));
    SsdCacheStore::SsdCkptReservation r7;
    CHECK(m.ssd->reserve_hybrid_checkpoint(0xA0, pos, pos, swa_bytes, conv_bytes, nullptr, r7) ==
          SsdCacheStore::ReserveResult::kReserved);
    const auto in_first = m.inputs(2, 71);
    SsdCacheStore::SsdPackReservation rp;
    CHECK(m.ssd->reserve_block_pack(in_first, nullptr, rp));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(m.ssd->write_hybrid_checkpoint(0xA1, pos, pos, swa.data(), swa_bytes, conv.data(), conv_bytes, nullptr));
    const auto in_second = m.inputs(2, 72);
    uint64_t pack_second = 0;
    CHECK(m.ssd->write_block_pack(*m.pool, in_second, nullptr, pack_second));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(m.ssd->write_reserved_hybrid_checkpoint(r7, swa.data(), conv.data()));
    std::vector<uint8_t> stage;
    CHECK(m.ssd->write_reserved_block_pack(rp, in_first, m.source(in_first, stage)));
    fs::file_time_type t_resv_ckpt{}, t_direct_ckpt{}, t_resv_pack{}, t_direct_pack{};
    for (auto it = fs::recursive_directory_iterator(m.root); it != fs::recursive_directory_iterator(); ++it) {
        if (!it->is_regular_file()) continue;
        const std::string name = it->path().filename().string();
        const bool reserved = (fs::path(r7.path).filename() == it->path().filename()) ||
                              (fs::path(rp.path).filename() == it->path().filename());
        if (name.rfind("ckpt_", 0) == 0) (reserved ? t_resv_ckpt : t_direct_ckpt) = it->last_write_time();
        if (name.rfind("blk_", 0) == 0) (reserved ? t_resv_pack : t_direct_pack) = it->last_write_time();
    }
    CHECK(t_resv_ckpt != fs::file_time_type{} && t_resv_ckpt < t_direct_ckpt);
    CHECK(t_resv_pack != fs::file_time_type{} && t_resv_pack < t_direct_pack);

    // The rename of the complete file fails (a directory has its name): a failed write, no file stays.
    StoreEnv d;
    CHECK(d.open(64ULL << 20));
    SsdCacheStore::SsdCkptReservation r8;
    CHECK(d.ssd->reserve_hybrid_checkpoint(0xB0, pos, pos, swa_bytes, conv_bytes, nullptr, r8) ==
          SsdCacheStore::ReserveResult::kReserved);
    fs::create_directories(fs::path(r8.path) / "blocker", ec);
    CHECK(!d.ssd->write_reserved_hybrid_checkpoint(r8, swa.data(), conv.data()));
    d.ssd->cancel_reserved_hybrid_checkpoint(r8);
    CHECK(!d.ssd->has_hybrid_checkpoint(0xB0));
    std::printf("[PASS] test_reserved_checkpoint\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------------------
// PrefixCache: deferred SSD write-through
// ------------------------------------------------------------------------------------------------------------

// insert_checkpoint with the deferred write gives at once the cache and SSD counters of the direct write; the
// files come later; the data is the data of the direct write.
int test_deferred_write_basic() {
    Env d, s;
    CHECK(d.open(64, 1 << 20, 64ULL << 20, tuning(4)));
    CHECK(s.open(64, 1 << 20, 64ULL << 20, tuning(0)));
    const auto toks = make_tokens(6, 100);
    SequenceKvState seq_d, seq_s;
    CHECK(d.make_seq(seq_d, toks) && s.make_seq(seq_s, toks));
    CHECK(d.cache->insert_checkpoint(toks, seq_d) == static_cast<int>(toks.size()));
    CHECK(s.cache->insert_checkpoint(toks, seq_s) == static_cast<int>(toks.size()));

    PrefixCacheHostStats hd = d.cache->host_stats();
    const PrefixCacheHostStats hs = s.cache->host_stats();
    CHECK(hd.persist_jobs == 1 && hd.persist_pending == 1 && hd.persist_sync == 0 && hd.persist_stage_allocs == 4);
    CHECK(hs.persist_jobs == 0 && hs.persist_sync == 1 && hs.insert_calls == 1 && hd.insert_calls == 1);
    const PrefixCacheStats cd = d.cache->stats(), cs = s.cache->stats();
    CHECK(cd.ssd_blocks_stored == 6 && cs.ssd_blocks_stored == 6);
    CHECK(cd.ssd_checkpoints_stored == 1 && cs.ssd_checkpoints_stored == 1);
    CHECK(cd.ssd_used_bytes == cs.ssd_used_bytes && cd.total_ssd_bytes_written == cs.total_ssd_bytes_written);
    CHECK(cd.ram_used_bytes == cs.ram_used_bytes && cd.vram_blocks_cached == 6);
    std::unordered_set<uint64_t> packs_d, packs_s;
    uint64_t ck_d = 0, ck_s = 0;
    d.cache->collect_prefix_ssd_protection(toks, packs_d, ck_d);
    s.cache->collect_prefix_ssd_protection(toks, packs_s, ck_s);
    CHECK(packs_d.size() == 1 && packs_s.size() == 1 && ck_d == ck_s && ck_d != 0);
    CHECK(count_files(d.root, "blk_") == 0 && count_files(s.root, "blk_") == 1);

    d.pump_all();
    hd = d.cache->host_stats();
    CHECK(hd.persist_done == 1 && hd.persist_failed == 0 && hd.persist_pending == 0 && hd.persist_blocks == 6);
    CHECK(hd.persist_drains == 0 && d.notifies > 0);
    CHECK(count_files(d.root, "blk_") == 1 && count_files(d.root, "ckpt_") == 1);
    CHECK(!d.cache->persist_pump());

    // Blocks and checkpoint from SSD: release, VRAM -> RAM -> SSD, then a hit with a byte check.
    for (Env* e : {&d, &s}) {
        SequenceKvState& seq = (e == &d) ? seq_d : seq_s;
        seq.release_all(*e->pool);
        CHECK(e->cache->evict_vram_to_ram(6) == 6);
        e->cache->evict_ram_lru(1 << 20);
        CHECK(e->cache->stats().ssd_blocks_offloaded == 6);
        PrefixAcquireResult acq;
        CHECK(e->check_hit(toks, &acq) == 0);
        CHECK(acq.ssd_promoted_blocks == 6 && acq.checkpoint_from_ssd);
        CHECK(e->backend->errors == 0);
    }
    CHECK(d.pool->stats().free_blocks() == s.pool->stats().free_blocks());
    std::printf("[PASS] test_deferred_write_basic\n");
    return 0;
}

// The rules that complete a pending write inside a cache call.
int test_deferred_write_drain_rules() {
    const auto toks = make_tokens(5, 300);
    // 1. An eviction when a held block has no other owner.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(2)));
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks));
        CHECK(e.cache->insert_checkpoint(toks, seq) > 0);
        // The sequence owns the blocks: an eviction does not need the write and finds no idle block.
        CHECK(e.cache->evict_vram_to_ram(5) == 0);
        CHECK(e.cache->host_stats().persist_pending == 1 && e.cache->host_stats().persist_drains == 0);
        seq.release_all(*e.pool);
        CHECK(e.cache->evict_vram_to_ram(5) == 5);
        const PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.persist_pending == 0 && h.persist_drains == 1 && h.persist_done == 1 && h.persist_stage_allocs == 2);
        CHECK(e.pool->stats().free_blocks() == 64);
        CHECK(e.check_hit(toks) == 0);
    }
    // 2. park_prefix_to_ram, the same rule.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4)));
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks));
        CHECK(e.cache->insert_checkpoint(toks, seq) > 0);
        seq.release_all(*e.pool);
        CHECK(e.cache->park_prefix_to_ram(toks) == 5);
        CHECK(e.cache->host_stats().persist_drains == 1 && e.cache->host_stats().persist_pending == 0);
        CHECK(e.check_hit(toks) == 0);
    }
    // 3. The RAM copy of the checkpoint is freed while its write is pending (the write keeps the buffers), then
    //    an acquire needs the checkpoint from SSD: the write is completed in the acquire.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4)));
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks));
        CHECK(e.cache->insert_checkpoint(toks, seq) > 0);
        CHECK(e.cache->evict_ram_lru(1 << 20) > 0);
        PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.persist_orphan_ckpts == 1 && h.persist_pending == 1 && h.persist_drains == 0);
        CHECK(e.cache->stats().ram_used_bytes == 0 && e.cache->stats().checkpoints_stored == 1);
        PrefixAcquireResult acq;
        CHECK(e.check_hit(toks, &acq) == 0);
        CHECK(acq.vram_hit_blocks == 5 && acq.checkpoint_from_ssd);
        h = e.cache->host_stats();
        CHECK(h.persist_drains == 1 && h.persist_pending == 0 && h.persist_failed == 0);
        seq.release_all(*e.pool);
        CHECK(e.backend->errors == 0);
    }
    // 4. flush_ssd, set_tuning, persist_drain, attach_ssd_store and the destructor.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4)));
        const auto t2 = make_tokens(4, 900), t3 = make_tokens(4, 1900), t4 = make_tokens(3, 2900), t5 = make_tokens(3, 3900);
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks) && e.cache->insert_checkpoint(toks, seq) > 0);
        e.cache->flush_ssd();
        CHECK(e.cache->host_stats().persist_pending == 0 && e.cache->host_stats().persist_drains == 1);
        seq.release_all(*e.pool);
        CHECK(e.make_seq(seq, t2) && e.cache->insert_checkpoint(t2, seq) > 0);
        CHECK(e.cache->tuning().persist_stage_bufs == 4);
        e.cache->set_tuning(tuning(4, false, 0, false));
        CHECK(e.cache->host_stats().persist_pending == 0 && !e.cache->tuning().lru_index_check);
        seq.release_all(*e.pool);
        CHECK(e.make_seq(seq, t3) && e.cache->insert_checkpoint(t3, seq) > 0);
        e.cache->persist_drain();
        e.cache->persist_drain();  // nothing pending: no effect
        CHECK(e.cache->host_stats().persist_pending == 0 && e.cache->host_stats().persist_drains == 3);
        seq.release_all(*e.pool);
        CHECK(e.make_seq(seq, t4) && e.cache->insert_checkpoint(t4, seq) > 0);
        e.cache->attach_ssd_store(e.ssd, true);
        CHECK(e.cache->host_stats().persist_pending == 0);
        seq.release_all(*e.pool);
        CHECK(e.make_seq(seq, t5) && e.cache->insert_checkpoint(t5, seq) > 0);
        CHECK(e.cache->host_stats().persist_pending == 1);
        seq.release_all(*e.pool);
        const fs::path keep = e.root;
        e.cache.reset();  // the destructor completes the write
        e.ssd.reset();
        e.root.clear();
        Env again;
        CHECK(again.open(64, 1 << 20, 64ULL << 20, tuning(0), true, keep));
        CHECK(again.cache->stats().ssd_blocks_stored == 5 + 4 + 4 + 3 + 3);
        for (const auto* t : {&toks, &t2, &t3, &t4, &t5}) CHECK(again.check_hit(*t) == 0);
    }
    std::printf("[PASS] test_deferred_write_drain_rules\n");
    return 0;
}

// Two writes in the queue: the writer thread takes them in order; the owner thread stages the second one when
// the first is staged.
int test_deferred_write_queue() {
    Env e;
    CHECK(e.open(96, 1 << 20, 64ULL << 20, tuning(3)));
    const auto t1 = make_tokens(7, 100), t2 = make_tokens(9, 5000), t3 = make_tokens(7 + 4, 100);
    SequenceKvState s1, s2, s3;
    CHECK(e.make_seq(s1, t1) && e.make_seq(s2, t2));
    CHECK(e.cache->insert_checkpoint(t1, s1) > 0 && e.cache->insert_checkpoint(t2, s2) > 0);
    // The same checkpoint again while its write is pending: nothing to write, no new job.
    CHECK(e.cache->insert_checkpoint(t1, s1) > 0);
    CHECK(e.cache->host_stats().persist_jobs == 2 && e.cache->host_stats().persist_pending == 2);
    // A longer prompt on the pending prefix (its own blocks for the first 7): only the 4 new blocks are a job.
    s1.release_all(*e.pool);
    CHECK(e.make_seq(s3, t3));
    CHECK(e.cache->insert_checkpoint(t3, s3) > 0);
    PrefixCacheHostStats h = e.cache->host_stats();
    CHECK(h.persist_jobs == 3 && h.persist_pending == 3);
    e.pump_all();
    h = e.cache->host_stats();
    CHECK(h.persist_done == 3 && h.persist_failed == 0 && h.persist_blocks == 7 + 9 + 4 && h.persist_drains == 0);
    CHECK(e.cache->stats().ssd_blocks_stored == 20 && e.cache->stats().ssd_checkpoints_stored == 3);
    s2.release_all(*e.pool);
    s3.release_all(*e.pool);
    CHECK(e.cache->evict_vram_to_ram(96) == 20);
    e.cache->evict_ram_lru(1 << 20);
    CHECK(e.check_hit(t3) == 0 && e.check_hit(t2) == 0 && e.check_hit(t1) == 0);
    CHECK(e.backend->errors == 0);
    std::printf("[PASS] test_deferred_write_queue\n");
    return 0;
}

// The cases that use the direct write, and a failed deferred write.
int test_deferred_write_fallbacks_and_failure() {
    const auto toks = make_tokens(5, 700);
    // No stage buffer.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4)));
        e.backend->fail_pinned_bytes = e.ssd->stage_buffer_bytes();
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks) && e.cache->insert_checkpoint(toks, seq) > 0);
        CHECK(e.cache->host_stats().persist_jobs == 0 && e.cache->host_stats().persist_sync == 1);
        // (the direct write has no stage buffer either: its packs fail, as before)
        CHECK(e.cache->stats().ssd_blocks_stored == 0);
        seq.release_all(*e.pool);
    }
    // A block whose data is a RAM copy, and a node whose VRAM block is not the block of the sequence.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4), /*write_through=*/false));
        SequenceKvState s1, s2, s3;
        CHECK(e.make_seq(s1, toks) && e.cache->insert_checkpoint(toks, s1) > 0);
        CHECK(e.cache->stats().ssd_blocks_stored == 0);
        e.cache->attach_ssd_store(e.ssd, true);
        CHECK(e.make_seq(s2, toks) && e.cache->insert_checkpoint(toks, s2) > 0);  // nodes hold the blocks of s1
        CHECK(e.cache->host_stats().persist_jobs == 0 && e.cache->host_stats().persist_sync == 1);
        CHECK(e.cache->stats().ssd_blocks_stored == 5);
        s1.release_all(*e.pool);
        s2.release_all(*e.pool);

        const auto t2 = make_tokens(4, 4000);
        e.cache->attach_ssd_store(e.ssd, false);
        CHECK(e.make_seq(s1, t2) && e.cache->insert_checkpoint(t2, s1) > 0);
        s1.release_all(*e.pool);
        CHECK(e.cache->park_prefix_to_ram(t2) == 4);
        e.cache->attach_ssd_store(e.ssd, true);
        CHECK(e.make_seq(s3, t2) && e.cache->insert_checkpoint(t2, s3) > 0);  // nodes are RAM copies
        CHECK(e.cache->host_stats().persist_jobs == 0 && e.cache->host_stats().persist_sync == 2);
        CHECK(e.cache->stats().ssd_blocks_stored == 9);
        s3.release_all(*e.pool);
    }
    // A checkpoint with no place in RAM: direct write (the checkpoint is on SSD only).
    {
        Env e;
        CHECK(e.open(64, 0, 64ULL << 20, tuning(4)));
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks) && e.cache->insert_checkpoint(toks, seq) > 0);
        CHECK(e.cache->host_stats().persist_jobs == 0 && e.cache->host_stats().persist_sync == 1);
        seq.release_all(*e.pool);
    }
    // The file write fails (the directory is gone before the writer thread makes its file): the reservation goes
    // back, the nodes have no pack, the checkpoint is not on SSD.
    for (int variant = 0; variant < 2; ++variant) {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(1)));
        std::error_code ec;
        fs::remove_all(e.root, ec);
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks) && e.cache->insert_checkpoint(toks, seq) > 0);
        CHECK(e.cache->stats().ssd_blocks_stored == 5 && e.cache->stats().ssd_checkpoints_stored == 1);  // reserved
        if (variant == 0) {
            e.cache->persist_drain();
        } else {
            // The writer thread ends the job with no block staged; the next pump completes it.
            for (int i = 0; i < 5000; ++i) {
                {
                    std::lock_guard<std::mutex> lk(e.mu);
                    if (e.notifies > 0) break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(!e.cache->persist_pump());
            CHECK(e.cache->host_stats().persist_blocks == 0 && e.cache->host_stats().persist_drains == 0);
        }
        const PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.persist_done == 1 && h.persist_failed == 1 && h.persist_pending == 0);
        const PrefixCacheStats st = e.cache->stats();
        CHECK(st.ssd_blocks_stored == 0 && st.ssd_checkpoints_stored == 0 && st.ssd_used_bytes == 0);
        CHECK(st.total_ssd_bytes_written == 0 && st.total_ssd_evictions == 0);
        CHECK(st.checkpoints_stored == 1 && st.vram_blocks_cached == 5);  // the RAM checkpoint and the blocks stay
        std::unordered_set<uint64_t> packs;
        uint64_t ck = 1;
        e.cache->collect_prefix_ssd_protection(toks, packs, ck);
        CHECK(packs.empty() && ck == 0);
        seq.release_all(*e.pool);
        CHECK(e.check_hit(toks) == 0);  // from VRAM and the RAM checkpoint
        CHECK(e.pool->stats().free_blocks() == 64 - 5);
    }
    // The same failure when the RAM copy of the checkpoint is gone: the checkpoint is lost, the cache is valid.
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(1)));
        std::error_code ec;
        fs::remove_all(e.root, ec);
        SequenceKvState seq;
        CHECK(e.make_seq(seq, toks) && e.cache->insert_checkpoint(toks, seq) > 0);
        CHECK(e.cache->evict_ram_lru(1 << 20) > 0);
        e.cache->persist_drain();
        CHECK(e.cache->host_stats().persist_failed == 1 && e.cache->stats().checkpoints_stored == 0);
        CHECK(e.cache->host_stats().persist_orphan_ckpts == 1 && e.cache->stats().ram_used_bytes == 0);
        SequenceKvState probe;
        probe.local_slot_id = e.pool->acquire_local_slot();
        CHECK(e.cache->acquire_prefix(toks, probe).reused_tokens == 0);
        probe.release_all(*e.pool);
        seq.release_all(*e.pool);
    }
    std::printf("[PASS] test_deferred_write_fallbacks_and_failure\n");
    return 0;
}

// The SSD budget takes the pack of an ancestor that is on SSD only, while the write of its descendants is
// pending: the prune releases blocks that the write holds, so the write is completed in that call.
int test_deferred_write_prune_of_held_blocks() {
    const auto t1 = make_tokens(3, 100), t2 = make_tokens(6, 100), t3 = make_tokens(3, 9000);
    uint64_t budget = 0;
    {
        Env probe;
        CHECK(probe.open(64, 1 << 20, 64ULL << 20, tuning(0)));
        SequenceKvState a, b;
        CHECK(probe.make_seq(a, t1) && probe.cache->insert_checkpoint(t1, a) > 0);
        CHECK(probe.make_seq(b, t2) && probe.cache->insert_checkpoint(t2, b) > 0);
        budget = probe.cache->stats().ssd_used_bytes + 64;
        a.release_all(*probe.pool);
        b.release_all(*probe.pool);
    }
    for (size_t bufs : {size_t{0}, size_t{4}}) {
        Env e;
        CHECK(e.open(64, 1 << 20, budget, tuning(0)));
        SequenceKvState s1, s2, s3;
        CHECK(e.make_seq(s1, t1) && e.cache->insert_checkpoint(t1, s1) > 0);
        s1.release_all(*e.pool);
        e.cache->set_tuning(tuning(bufs));
        CHECK(e.make_seq(s2, t2) && e.cache->insert_checkpoint(t2, s2) > 0);  // blocks 3..5 new; 0..2 of s1's nodes
        CHECK(e.cache->host_stats().persist_pending == (bufs ? 1u : 0u));
        CHECK(e.cache->evict_vram_to_ram(3) == 3);  // the idle blocks 0..2: VRAM -> RAM
        e.cache->evict_ram_lru(1 << 20);            // ... -> SSD only
        CHECK(e.cache->stats().ssd_blocks_offloaded == 3);
        CHECK(e.cache->host_stats().persist_pending == (bufs ? 1u : 0u));
        CHECK(e.make_seq(s3, t3) && e.cache->insert_checkpoint(t3, s3) > 0);  // needs the place of the first pack
        const PrefixCacheStats st = e.cache->stats();
        const PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(st.total_ssd_evictions > 0);
        CHECK(st.cached_nodes == 3);  // the 6 nodes of t2 are gone with the pack of their root
        CHECK(h.persist_pending == (bufs ? 1u : 0u) && h.persist_failed == 0);
        if (bufs) CHECK(h.persist_drains == 1 && h.persist_jobs == 2);
        s2.release_all(*e.pool);
        s3.release_all(*e.pool);
        e.cache->persist_drain();
        CHECK(e.pool->stats().free_blocks() == 64 - 3);
        CHECK(e.check_hit(t3) == 0);
        CHECK(e.backend->errors == 0);
    }
    std::printf("[PASS] test_deferred_write_prune_of_held_blocks\n");
    return 0;
}

// stats() and host_stats() from another thread while writes are made and pumped (thread sanitizer).
int test_deferred_write_threads() {
    Env e;
    CHECK(e.open(256, 4 << 20, 64ULL << 20, tuning(2)));
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> reads{0};
    std::thread reader([&]() {
        while (!stop.load()) {
            const PrefixCacheStats st = e.cache->stats();
            const PrefixCacheHostStats h = e.cache->host_stats();
            if (st.cached_nodes + h.persist_pending < static_cast<size_t>(-1)) reads.fetch_add(1);
            std::this_thread::yield();
        }
    });
    int bad = 0;
    for (int round = 0; round < 30 && !bad; ++round) {
        const auto toks = make_tokens(4 + round % 5, 10000 * (round + 1));
        SequenceKvState seq;
        if (!e.make_seq(seq, toks) || e.cache->insert_checkpoint(toks, seq) <= 0) bad = 1;
        (void)e.cache->persist_pump();
        seq.release_all(*e.pool);
        if (round % 3 == 0) (void)e.cache->evict_vram_to_ram(8);
        if (round % 4 == 1) e.pump_all();
        if (!bad && round % 5 == 2) bad = e.check_hit(toks);
    }
    e.pump_all();
    stop.store(true);
    reader.join();
    CHECK(bad == 0);
    const PrefixCacheHostStats h = e.cache->host_stats();
    CHECK(h.persist_jobs == 30 && h.persist_done == 30 && h.persist_failed == 0 && reads.load() > 0);
    CHECK(e.backend->errors == 0);
    std::printf("[PASS] test_deferred_write_threads (%" PRIu64 " status reads beside 30 writes)\n", reads.load());
    return 0;
}

// ------------------------------------------------------------------------------------------------------------
// Eviction: kept RAM buffers, queued copies, index check
// ------------------------------------------------------------------------------------------------------------

// INK4060_CKPT_PUMP_BUFS: one persist_pump call fills at most that count of stage buffers; a drain has no limit.
int test_deferred_write_pump_limit() {
    for (size_t limit : {size_t{0}, size_t{1}}) {
        Env e;
        PrefixCacheTuning t = tuning(4);
        t.persist_pump_bufs = limit;
        CHECK(e.open(96, 1 << 20, 64ULL << 20, t));
        const auto t1 = make_tokens(7, 100), t2 = make_tokens(9, 5000), t3 = make_tokens(5, 9000);
        SequenceKvState s1, s2, s3;
        CHECK(e.make_seq(s1, t1) && e.make_seq(s2, t2) && e.make_seq(s3, t3));
        CHECK(e.cache->insert_checkpoint(t1, s1) > 0 && e.cache->insert_checkpoint(t2, s2) > 0 &&
              e.cache->insert_checkpoint(t3, s3) > 0);
        CHECK(e.cache->host_stats().persist_pending == 3 && e.cache->host_stats().persist_blocks == 0);
        CHECK(e.cache->persist_pump(true));
        CHECK(e.cache->host_stats().persist_blocks == (limit ? 7u : 21u));  // one buffer holds one of these jobs
        if (limit) {
            CHECK(e.cache->persist_pump(false));  // a call with no limit stages the other jobs (or completes one)
            CHECK(e.cache->host_stats().persist_blocks == 21u);
        }
        e.cache->persist_drain();
        const PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.persist_blocks == 21 && h.persist_done == 3 && h.persist_failed == 0 && h.persist_pending == 0);
        s1.release_all(*e.pool);
        s2.release_all(*e.pool);
        s3.release_all(*e.pool);
        CHECK(e.check_hit(t1) == 0 && e.check_hit(t2) == 0 && e.check_hit(t3) == 0);
        CHECK(e.backend->errors == 0);
    }
    std::printf("[PASS] test_deferred_write_pump_limit\n");
    return 0;
}

// A hard stop of the process while deferred writes are pending. The state of the SSD directory at that moment is
// copied (complete files of the first prefix, a part-written temporary pack file of the second prefix) and a new
// store and cache are opened on the copy, as a new process does.
//   - the complete prefix gives a hit with the right bytes;
//   - the prefix in work is not in the cache (no hit, no error); its temporary file is removed at the open;
//   - the same prefix can be stored again and then gives a hit;
//   - packs without their checkpoint file, and a file with the final name that is cut, give no hit and no error.
int test_deferred_write_hard_stop() {
    const auto A = make_tokens(6, 100), B = make_tokens(8, 700000);
    const fs::path snap = make_temp_dir("snap"), snap2 = make_temp_dir("snap2"), snap3 = make_temp_dir("snap3");
    auto count_tmp = [](const fs::path& root) {
        size_t n = 0;
        for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_regular_file() && it->path().extension() == ".tmp") ++n;
        }
        return n;
    };
    {
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(1)));
        SequenceKvState a, b;
        CHECK(e.make_seq(a, A) && e.make_seq(b, B));
        CHECK(e.cache->insert_checkpoint(A, a) > 0);
        e.pump_all();  // A is complete on SSD
        CHECK(e.cache->insert_checkpoint(B, b) > 0);
        // No pump: the writer thread has made the temporary pack file of B (header) and waits for the blocks.
        for (int i = 0; i < 500 && count_tmp(e.root) == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(count_tmp(e.root) == 1);
        CHECK(e.cache->stats().ssd_checkpoints_stored == 2);  // the index of the stopped process had B
        std::error_code ec;
        for (const fs::path& dst : {snap, snap2, snap3}) {
            fs::copy(e.root, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
            CHECK(!ec);
        }
        a.release_all(*e.pool);
        b.release_all(*e.pool);
    }
    CHECK(count_tmp(snap) == 1 && count_files(snap, "blk_") == 1 && count_files(snap, "ckpt_") == 1);
    {
        Env e;  // the new process
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4), true, snap));
        CHECK(count_tmp(e.root) == 0);
        CHECK(e.cache->stats().ssd_blocks_stored == 6 && e.cache->stats().ssd_checkpoints_stored == 1);
        CHECK(e.check_hit(A) == 0);
        SequenceKvState q;
        q.local_slot_id = e.pool->acquire_local_slot();
        const PrefixAcquireResult miss = e.cache->acquire_prefix(B, q);
        CHECK(miss.reused_tokens == 0 && q.global_blocks.empty());
        e.pool->release_local_slot(q.local_slot_id);
        SequenceKvState b;
        CHECK(e.make_seq(b, B));
        CHECK(e.cache->insert_checkpoint(B, b) == static_cast<int>(B.size()));
        e.pump_all();
        b.release_all(*e.pool);
        CHECK(e.cache->evict_vram_to_ram(64) > 0);
        e.cache->evict_ram_lru(1 << 20);
        CHECK(e.check_hit(B) == 0 && e.backend->errors == 0);
    }
    // Stop between the last pack and the checkpoint file: the packs of A are there, its checkpoint file is not.
    {
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(snap2); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_regular_file() && it->path().filename().string().rfind("ckpt_", 0) == 0) {
                fs::remove(it->path(), ec);
                break;
            }
        }
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4), true, snap2));
        CHECK(e.cache->stats().ssd_checkpoints_stored == 0);
        SequenceKvState q;
        q.local_slot_id = e.pool->acquire_local_slot();
        CHECK(e.cache->acquire_prefix(A, q).reused_tokens == 0 && q.global_blocks.empty());
        e.pool->release_local_slot(q.local_slot_id);
        SequenceKvState a;
        CHECK(e.make_seq(a, A));
        CHECK(e.cache->insert_checkpoint(A, a) == static_cast<int>(A.size()));
        e.pump_all();
        a.release_all(*e.pool);
        CHECK(e.check_hit(A) == 0 && e.backend->errors == 0);
    }
    // A pack file with its final name that is cut (the writer can not make this: it renames a complete file).
    {
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(snap3); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_regular_file() && it->path().filename().string().rfind("blk_", 0) == 0 &&
                it->path().extension() == ".bin") {
                fs::resize_file(it->path(), it->file_size() / 2, ec);
                break;
            }
        }
        CHECK(!ec);
        Env e;
        CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(4), true, snap3));
        SequenceKvState q;
        q.local_slot_id = e.pool->acquire_local_slot();
        CHECK(e.cache->acquire_prefix(A, q).reused_tokens == 0 && q.global_blocks.empty());
        e.pool->release_local_slot(q.local_slot_id);
        CHECK(e.backend->errors == 0);
    }
    std::printf("[PASS] test_deferred_write_hard_stop\n");
    return 0;
}

// An insert while a restore of acquire_prefix_async is in work uses the direct write: the restore reads the store
// on another thread with no cache lock, so each index entry must have its file. Scenario: the store budget takes
// the checkpoint that the restore will read, and another stream stores it again before the read.
int test_deferred_write_with_restore() {
    uint64_t pack = 0, ckpt = 0;
    {
        Env m;
        CHECK(m.open(64, 1 << 20, 64ULL << 20, tuning(0)));
        const auto P = make_tokens(4, 1000);
        SequenceKvState s;
        CHECK(m.make_seq(s, P));
        m.cache->insert_checkpoint(P, s);
        for (auto it = fs::recursive_directory_iterator(m.root); it != fs::recursive_directory_iterator(); ++it) {
            if (!it->is_regular_file()) continue;
            const std::string name = it->path().filename().string();
            if (name.rfind("blk_", 0) == 0) pack = it->file_size();
            if (name.rfind("ckpt_", 0) == 0) ckpt = it->file_size();
        }
        s.release_all(*m.pool);
    }
    CHECK(pack > 0 && ckpt > 0);
    for (size_t bufs : {size_t{0}, size_t{4}}) {
        Env e;
        CHECK(e.open(64, 1 << 20, 2 * pack + ckpt - 1, tuning(bufs)));
        const auto P = make_tokens(4, 1000);
        const auto Q = make_tokens(4, 900000);
        SequenceKvState a, b, q, c, d;
        CHECK(e.make_seq(a, P));
        CHECK(e.cache->insert_checkpoint(P, a) == static_cast<int>(P.size()));
        e.pump_all();
        a.release_all(*e.pool);
        e.cache->evict_ram_lru(1 << 20);  // the checkpoint of P is on SSD only; its blocks stay in VRAM
        CHECK(e.cache->stats().ram_used_bytes == 0 && e.cache->stats().vram_blocks_cached == 4);

        b.local_slot_id = e.pool->acquire_local_slot();
        PrefixAcquireResult out;
        std::unique_ptr<PrefixRestore> r = e.cache->acquire_prefix_async(P, b, out);
        CHECK(r != nullptr);
        const uint64_t jobs0 = e.cache->host_stats().persist_jobs;
        const uint64_t sync0 = e.cache->host_stats().persist_sync;

        CHECK(e.make_seq(q, Q));  // the pack of Q takes the SSD place of the checkpoint of P
        CHECK(e.cache->insert_checkpoint(Q, q) == static_cast<int>(Q.size()));
        q.release_all(*e.pool);
        CHECK(e.cache->stats().ssd_checkpoints_stored == 0);
        CHECK(e.make_seq(c, P));  // another stream made P again
        CHECK(e.cache->insert_checkpoint(P, c) == static_cast<int>(P.size()));
        CHECK(e.cache->stats().ssd_checkpoints_stored == 1);
        CHECK(count_files(e.root, "ckpt_") == 1);  // the file is there before the read, in the two modes
        PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.persist_jobs == jobs0 && h.persist_sync == sync0 + 2 && h.persist_pending == 0);

        PrefixCache::restore_read(*r);
        while (!e.cache->restore_pump(*r)) {}
        const PrefixAcquireResult res = e.cache->restore_finish(std::move(r), b);
        CHECK(res.reused_tokens == static_cast<int>(P.size()) && res.restored_checkpoint);
        CHECK(e.cache->stats().ssd_checkpoints_stored == 1 && count_files(e.root, "ckpt_") == 1);
        b.release_all(*e.pool);
        c.release_all(*e.pool);

        // No restore in work: the next insert is deferred again.
        const auto R = make_tokens(4, 500000);
        CHECK(e.make_seq(d, R));
        CHECK(e.cache->insert_checkpoint(R, d) == static_cast<int>(R.size()));
        h = e.cache->host_stats();
        CHECK(h.persist_jobs == jobs0 + (bufs ? 1 : 0));
        e.pump_all();
        d.release_all(*e.pool);
        CHECK(e.backend->errors == 0);
    }
    std::printf("[PASS] test_deferred_write_with_restore\n");
    return 0;
}

// The callback of the writer thread can be removed while a write is pending: no call comes after that.
int test_persist_notify_removed() {
    Env e;
    CHECK(e.open(64, 1 << 20, 64ULL << 20, tuning(1)));
    const auto A = make_tokens(8, 100);
    const auto B = make_tokens(8, 300000);
    SequenceKvState a, b;
    CHECK(e.make_seq(a, A) && e.make_seq(b, B));
    CHECK(e.cache->insert_checkpoint(A, a) == static_cast<int>(A.size()));
    e.pump_all();
    uint64_t seen = 0;
    {
        std::lock_guard<std::mutex> lk(e.mu);
        seen = e.notifies;
    }
    CHECK(seen > 0);
    CHECK(e.cache->insert_checkpoint(B, b) == static_cast<int>(B.size()));
    e.cache->set_persist_notify(nullptr);
    {
        std::lock_guard<std::mutex> lk(e.mu);
        seen = e.notifies;
    }
    e.cache->persist_drain();
    CHECK(e.cache->host_stats().persist_done == 2 && e.cache->host_stats().persist_pending == 0);
    {
        std::lock_guard<std::mutex> lk(e.mu);
        CHECK(e.notifies == seen);
    }
    a.release_all(*e.pool);
    b.release_all(*e.pool);
    std::printf("[PASS] test_persist_notify_removed\n");
    return 0;
}

int test_evict_recycle_and_batch_copy() {
    const auto t1 = make_tokens(8, 100), t2 = make_tokens(8, 7000);
    for (int variant = 0; variant < 2; ++variant) {
        const bool on = (variant == 1);
        Env e;
        // RAM budget: 8 blocks + one checkpoint, so the second prefix pushes the first one to SSD.
        const size_t ckpt = e.layout.local_ring_full_bytes() + e.layout.conv_state_bytes;
        CHECK(e.open(64, 8 * e.gblk + 2 * ckpt, 64ULL << 20, tuning(0, on, on ? 4 : 0, on)));
        SequenceKvState s1, s2;
        CHECK(e.make_seq(s1, t1) && e.cache->insert_checkpoint(t1, s1) > 0);
        s1.release_all(*e.pool);
        const uint64_t syncs0 = e.backend->syncs;
        CHECK(e.cache->evict_vram_to_ram(8) == 8);  // RAM has space: 8 parks
        PrefixCacheHostStats h = e.cache->host_stats();
        CHECK(h.block_allocs == 8 && h.block_recycles == 0 && h.evict_calls == 1 && h.evict_ns > 0);
        CHECK(h.copy_syncs == (on ? 1u : 0u));
        // Queued copies: one synchronisation for the call; without the switch one for each block.
        CHECK(e.backend->syncs - syncs0 == (on ? 1u : 8u));
        CHECK(e.backend->queued() == 0);
        CHECK(e.make_seq(s2, t2) && e.cache->insert_checkpoint(t2, s2) > 0);
        s2.release_all(*e.pool);
        CHECK(e.cache->evict_vram_to_ram(8) == 8);  // RAM full: 8 old copies go to SSD, 8 new parks
        h = e.cache->host_stats();
        CHECK(h.ram_evict_calls > 0 && h.ram_evict_ns > 0);
        if (on) {
            // The RAM tier frees 4 old copies at a time (half of its budget): they are kept and used for the next
            // 4 parks, two times. No buffer goes back to the backend and none is new.
            CHECK(h.block_recycles == 8 && h.block_allocs == 8 && h.block_frees == 0 && h.lru_scans > 0);
        } else {
            CHECK(h.block_recycles == 0 && h.block_allocs == 16 && h.block_frees == 8);
        }
        CHECK(e.cache->stats().ssd_blocks_offloaded == 8 && e.cache->stats().ram_blocks_parked == 8);
        CHECK(e.check_hit(t1) == 0 && e.check_hit(t2) == 0);
        CHECK(e.backend->errors == 0);
        if (on) {
            // The hits moved the RAM copies of t2 back to VRAM: 4 of their buffers are kept. A smaller limit
            // frees the kept buffers that are over it.
            const uint64_t frees0 = e.cache->host_stats().block_frees;
            e.cache->set_tuning(tuning(0, true, 1, true));
            CHECK(e.cache->host_stats().block_frees == frees0 + 3);
            CHECK(e.cache->tuning().block_recycle_max == 1);
        }
    }
    // The comparison of check mode.
    using detail::LruKey;
    const std::vector<LruKey> a = {{1, 3, 10}, {1, 2, 11}, {2, 9, 12}};
    std::vector<LruKey> b = a;
    CHECK(detail::lru_keys_equal(a, b));
    b[1].hash = 99;
    CHECK(!detail::lru_keys_equal(a, b));
    b = a;
    b[2].depth = 8;
    CHECK(!detail::lru_keys_equal(a, b));
    b = a;
    b[0].tick = 0;
    CHECK(!detail::lru_keys_equal(a, b));
    b.pop_back();
    CHECK(!detail::lru_keys_equal(a, b));
    const detail::LruLess less;
    CHECK(less(a[0], a[1]) && !less(a[1], a[0]) && less(a[1], a[2]) && less(LruKey{1, 2, 5}, LruKey{1, 2, 6}));
    std::printf("[PASS] test_evict_recycle_and_batch_copy\n");
    return 0;
}

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// INK4060_TURN_FAST bit 1: the stage buffers stay between the deferred writes. Same counters, files and data as
// the path that frees them after each write; only the allocation count differs.
int test_stage_keep() {
    PrefixCacheTuning tk = tuning(4);
    tk.persist_stage_keep = true;
    Env k, f;
    CHECK(k.open(64, 1 << 20, 64ULL << 20, tk));
    CHECK(f.open(64, 1 << 20, 64ULL << 20, tuning(4)));
    CHECK(k.cache->tuning().persist_stage_keep && !f.cache->tuning().persist_stage_keep);
    for (int round = 0; round < 3; ++round) {
        const auto toks = make_tokens(4 + round, 1000 * (round + 1));
        for (Env* e : {&k, &f}) {
            SequenceKvState seq;
            CHECK(e->make_seq(seq, toks) && e->cache->insert_checkpoint(toks, seq) == static_cast<int>(toks.size()));
            e->pump_all();
            seq.release_all(*e->pool);
        }
        const PrefixCacheHostStats hk = k.cache->host_stats(), hf = f.cache->host_stats();
        CHECK(hk.persist_stage_allocs == 4 && hk.persist_stage_keeps == static_cast<uint64_t>(round + 1));
        CHECK(hf.persist_stage_allocs == static_cast<uint64_t>(4 * (round + 1)) && hf.persist_stage_keeps == 0);
        CHECK(hk.persist_done == hf.persist_done && hk.persist_blocks == hf.persist_blocks && hk.persist_failed == 0);
        const PrefixCacheStats ck = k.cache->stats(), cf = f.cache->stats();
        CHECK(ck.ssd_blocks_stored == cf.ssd_blocks_stored && ck.ssd_used_bytes == cf.ssd_used_bytes);
        CHECK(ck.total_ssd_bytes_written == cf.total_ssd_bytes_written && ck.ram_used_bytes == cf.ram_used_bytes);
        CHECK(count_files(k.root, "blk_") == count_files(f.root, "blk_"));
        CHECK(count_files(k.root, "ckpt_") == count_files(f.root, "ckpt_"));
    }
    // The data that went through the kept buffers: from SSD after a restart of the cache state.
    for (Env* e : {&k, &f}) {
        const auto toks = make_tokens(6, 3000);
        e->cache->evict_vram_to_ram(64);
        e->cache->evict_ram_lru(1 << 20);
        CHECK(e->check_hit(toks) == 0);
    }
    // A new tuning and a new store free the kept buffers (the next write takes new ones).
    k.cache->set_tuning(tk);
    {
        const auto toks = make_tokens(5, 9000);
        SequenceKvState seq;
        CHECK(k.make_seq(seq, toks) && k.cache->insert_checkpoint(toks, seq) > 0);
        k.pump_all();
        seq.release_all(*k.pool);
        CHECK(k.cache->host_stats().persist_stage_allocs == 8);
    }
    k.cache->attach_ssd_store(k.ssd, true);
    {
        const auto toks = make_tokens(5, 12000);
        SequenceKvState seq;
        CHECK(k.make_seq(seq, toks) && k.cache->insert_checkpoint(toks, seq) > 0);
        k.pump_all();
        seq.release_all(*k.pool);
        CHECK(k.cache->host_stats().persist_stage_allocs == 12);
    }
    // Fail safe of the keep point: the buffers stay only when the free list holds each of them one time.
    {
        uint8_t b0 = 0, b1 = 0, b2 = 0;
        using detail::stage_free_list_whole;
        CHECK(stage_free_list_whole({}, {}));
        CHECK(stage_free_list_whole({&b0, &b1, &b2}, {&b2, &b0, &b1}));   // each order
        CHECK(!stage_free_list_whole({&b0, &b1, &b2}, {&b0, &b1}));       // a lost buffer
        CHECK(!stage_free_list_whole({&b0, &b1}, {&b0, &b1, &b1}));       // a buffer two times
        CHECK(!stage_free_list_whole({&b0, &b1, &b2}, {&b0, &b1, &b1}));  // one lost and one two times: same size
        CHECK(!stage_free_list_whole({&b0}, {&b1}));
    }
    {
        // A lost buffer: the write of this cycle uses the 3 buffers that are left. At its end the list is not whole,
        // so the buffers are freed (no keep is counted), and the next cycle takes 4 new ones and keeps them.
        const PrefixCacheHostStats h0 = k.cache->host_stats();
        CHECK(h0.persist_stage_allocs == 12);
        CHECK(k.cache->test_drop_free_stage_buffer());
        CHECK(!f.cache->test_drop_free_stage_buffer());   // no kept buffer: the list is empty
        for (int round = 0; round < 2; ++round) {
            const auto toks = make_tokens(5, 15000 + 3000 * round);
            SequenceKvState seq;
            CHECK(k.make_seq(seq, toks) && k.cache->insert_checkpoint(toks, seq) > 0);
            k.pump_all();
            seq.release_all(*k.pool);
            const PrefixCacheHostStats h = k.cache->host_stats();
            CHECK(h.persist_stage_allocs == static_cast<uint64_t>(12 + 4 * round));
            CHECK(h.persist_stage_keeps == h0.persist_stage_keeps + static_cast<uint64_t>(round));
            CHECK(h.persist_done == h0.persist_done + static_cast<uint64_t>(round + 1) && h.persist_failed == 0);
            CHECK(h.persist_pending == 0);
        }
        // The data of both cycles (3 buffers; new buffers): from SSD.
        k.cache->evict_vram_to_ram(64);
        k.cache->evict_ram_lru(1 << 20);
        CHECK(k.check_hit(make_tokens(5, 15000)) == 0 && k.check_hit(make_tokens(5, 18000)) == 0);
    }
    // The environment value of the process is the value of from_env.
    CHECK(PrefixCacheTuning::from_env().persist_stage_keep == ((turn_fast_env() & kTurnFastStageKeep) != 0));
    CHECK(!PrefixCacheTuning{}.persist_stage_keep);
    std::printf("[PASS] test_stage_keep\n");
    return 0;
}

int test_tuning_from_env() {
    const char* names[] = {"INK4060_EVICT_INDEX", "INK4060_EVICT_RECYCLE", "INK4060_EVICT_BATCH_COPY", "INK4060_CKPT_ASYNC",
                           "INK4060_CKPT_PUMP_BUFS"};
    for (const char* n : names) set_env(n, nullptr);
    PrefixCacheTuning t = PrefixCacheTuning::from_env();
    CHECK(t.lru_index && !t.lru_index_check && t.block_recycle_max == 256 && t.batch_copy && t.persist_stage_bufs == 4);
    CHECK(t.persist_pump_bufs == 1);
    set_env("INK4060_CKPT_PUMP_BUFS", "99");
    CHECK(PrefixCacheTuning::from_env().persist_pump_bufs == 16);
    set_env("INK4060_CKPT_PUMP_BUFS", "-1");
    CHECK(PrefixCacheTuning::from_env().persist_pump_bufs == 0);
    set_env("INK4060_CKPT_PUMP_BUFS", "2");
    CHECK(PrefixCacheTuning::from_env().persist_pump_bufs == 2);
    set_env("INK4060_EVICT_INDEX", "0");
    set_env("INK4060_EVICT_RECYCLE", "0");
    set_env("INK4060_EVICT_BATCH_COPY", "0");
    set_env("INK4060_CKPT_ASYNC", "0");
    t = PrefixCacheTuning::from_env();
    CHECK(!t.lru_index && !t.lru_index_check && t.block_recycle_max == 0 && !t.batch_copy && t.persist_stage_bufs == 0);
    set_env("INK4060_EVICT_INDEX", "2");
    set_env("INK4060_EVICT_RECYCLE", "1000000");
    set_env("INK4060_EVICT_BATCH_COPY", "1");
    set_env("INK4060_CKPT_ASYNC", "99");
    t = PrefixCacheTuning::from_env();
    CHECK(t.lru_index && t.lru_index_check && t.block_recycle_max == 65536 && t.batch_copy && t.persist_stage_bufs == 16);
    set_env("INK4060_EVICT_RECYCLE", "-5");
    set_env("INK4060_CKPT_ASYNC", "2");
    t = PrefixCacheTuning::from_env();
    CHECK(t.block_recycle_max == 0 && t.persist_stage_bufs == 2);
    // The cache takes the environment at construction.
    {
        const KvLayout layout = small_layout();
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 8 * layout.global_block_bytes(), 1, backend);
        PrefixCache cache(pool, 0);
        CHECK(cache.tuning().persist_stage_bufs == 2 && cache.tuning().lru_index_check);
    }
    for (const char* n : names) set_env(n, nullptr);
    std::printf("[PASS] test_tuning_from_env\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------------------
// src/core/host_times.hpp
// ------------------------------------------------------------------------------------------------------------

int test_host_times() {
    SchedHostTimes s;
    {
        ScopedMs t(s.prepare_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    CHECK(s.prepare_ms >= 1.0 && s.prepare_ms < 5000.0);
    s.run_ms = 12.5;
    s.tap_ms = 0.5;
    s.commit_ms = 3.25;
    s.ckpt_ms = 2.0;
    s.dspark_ckpt_ms = 1.0;
    s.pump_ms = 0.75;
    s.prefill_calls = 7;
    s.ckpt_inserts = 4;
    s.dspark_ckpt_saves = 3;
    s.taps = 9;
    RunnerHostTimes r;
    r.embed_calls = 5;
    r.embed_rows = 5120;
    r.embed_ns = 2500000;
    r.pair_calls = 2;
    r.pair_enqueue_ns = 40000000;
    r.pair_sync_ns = 900000000;
    r.single_calls = 3;
    r.single_enqueue_ns = 1000000;
    r.single_sync_ns = 3000000;
    PrefixCacheHostStats c;
    c.evict_calls = 11;
    c.evict_ns = 5000000;
    c.ram_evict_calls = 6;
    c.ram_evict_ns = 1500000;
    c.insert_calls = 4;
    c.insert_ns = 8000000;
    c.insert_ssd_ns = 6000000;
    c.insert_d2h_ns = 500000;
    c.block_allocs = 21;
    c.block_frees = 22;
    c.block_recycles = 23;
    c.copy_syncs = 24;
    c.lru_scans = 25;
    c.persist_jobs = 26;
    c.persist_done = 27;
    c.persist_failed = 28;
    c.persist_blocks = 29;
    c.persist_sync = 30;
    c.persist_drains = 31;
    c.persist_orphan_ckpts = 32;
    c.persist_pump_ns = 33000000;
    c.persist_wait_ns = 34000000;
    c.persist_stage_allocs = 35;
    c.persist_pending = 36;
    const std::string j = host_times_json(s, r, c);
    CHECK(j.front() == '{' && j.back() == '}');
    const char* parts[] = {
        "\"run_ms_sum\":12.5", "\"tap_ms_sum\":0.5", "\"commit_ms_sum\":3.25", "\"ckpt_ms_sum\":2", "\"dspark_ckpt_ms_sum\":1",
        "\"pump_ms_sum\":0.75", "\"prefill_calls\":7", "\"ckpt_inserts\":4", "\"dspark_ckpt_saves\":3", "\"taps\":9",
        "\"embed_calls\":5", "\"embed_rows\":5120", "\"embed_ms_sum\":2.5", "\"pair_calls\":2", "\"pair_enqueue_ms_sum\":40",
        "\"pair_sync_ms_sum\":900", "\"single_calls\":3", "\"single_enqueue_ms_sum\":1", "\"single_sync_ms_sum\":3",
        "\"evict_calls\":11", "\"evict_ms_sum\":5", "\"ram_evict_calls\":6", "\"ram_evict_ms_sum\":1.5", "\"insert_calls\":4",
        "\"insert_ms_sum\":8", "\"insert_ssd_ms_sum\":6", "\"insert_d2h_ms_sum\":0.5", "\"block_allocs\":21",
        "\"block_frees\":22", "\"block_recycles\":23", "\"copy_syncs\":24", "\"lru_scans\":25", "\"persist_jobs\":26",
        "\"persist_done\":27", "\"persist_failed\":28", "\"persist_blocks\":29", "\"persist_sync\":30",
        "\"persist_drains\":31", "\"persist_orphan_ckpts\":32", "\"persist_pump_ms_sum\":33", "\"persist_wait_ms_sum\":34",
        "\"persist_stage_allocs\":35", "\"persist_pending\":36}", "{\"prepare_ms_sum\":"};
    for (const char* p : parts) {
        if (j.find(p) == std::string::npos) {
            std::fprintf(stderr, "FAIL host_times_json: no %s in %s\n", p, j.c_str());
            return 1;
        }
    }

    // Idle wait of the scheduler loop: (active_empty, restoring, paused_empty, pending_empty, persist_busy).
    using W = SchedIdleWait;
    CHECK(sched_idle_wait(false, false, true, true, false) == W::kNone);
    CHECK(sched_idle_wait(false, true, true, true, true) == W::kNone);
    CHECK(sched_idle_wait(true, true, true, true, false) == W::kRestore);
    CHECK(sched_idle_wait(true, true, false, false, true) == W::kRestore);  // as before: a restore comes first
    CHECK(sched_idle_wait(true, false, false, true, false) == W::kNone);    // a paused job: no wait
    CHECK(sched_idle_wait(true, false, true, false, true) == W::kNone);     // a queued request: no wait
    CHECK(sched_idle_wait(true, false, true, true, false) == W::kQueue);
    CHECK(sched_idle_wait(true, false, true, true, true) == W::kPersist);
    // (wait, running, wake, pending_empty)
    CHECK(sched_idle_wake(W::kRestore, false, false, true) && sched_idle_wake(W::kQueue, false, false, true));
    CHECK(!sched_idle_wake(W::kRestore, true, false, false) && sched_idle_wake(W::kRestore, true, true, true));
    CHECK(!sched_idle_wake(W::kQueue, true, true, true) && sched_idle_wake(W::kQueue, true, false, false));
    CHECK(!sched_idle_wake(W::kPersist, true, false, true));
    CHECK(sched_idle_wake(W::kPersist, true, true, true) && sched_idle_wake(W::kPersist, true, false, false));
    CHECK(sched_idle_wake(W::kNone, true, false, true));
    CHECK(!sched_pump_limited(0, 0) && !sched_pump_limited(4, 1) && !sched_pump_limited(4, 4) && sched_pump_limited(4, 0));
    std::printf("[PASS] test_host_times\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------------------
// Benchmark: one checkpoint insert of blocks of the model size
// ------------------------------------------------------------------------------------------------------------

int bench(size_t mib) {
    KvLayout layout;
    layout.num_global_visits = 8;
    layout.num_local_visits = 40;
    layout.kv_heads = 8;
    layout.head_dim = 128;
    layout.sliding_window = 1024;
    layout.conv_state_bytes = 22000;
    layout.k4v4 = true;
    layout.global_k3v3 = true;
    const size_t gblk = layout.global_block_bytes();
    const int blocks = static_cast<int>(mib * 1024 * 1024 / gblk);
    std::printf("checkpoint insert: %d blocks of %zu B (%.0f MiB) + checkpoint %.1f MiB, host memory backend\n", blocks,
                gblk, static_cast<double>(blocks) * static_cast<double>(gblk) / 1048576.0,
                static_cast<double>(layout.local_ring_full_bytes() + layout.conv_state_bytes) / 1048576.0);
    std::printf("%-10s %12s %12s %12s %12s\n", "mode", "insert_ms", "pump_ms", "pumps", "all_done_ms");
    for (int rep = 0; rep < 3; ++rep) {
        for (size_t bufs : {size_t{0}, size_t{4}}) {
            auto backend = std::make_shared<HostMemoryBackend>();
            DynamicKvPool pool(layout, static_cast<size_t>(blocks + 8) * gblk, 1, backend);
            PrefixCache cache(pool, 1ULL << 30);
            PrefixCacheTuning t;
            t.persist_stage_bufs = bufs;
            cache.set_tuning(t);
            std::mutex mu;
            std::condition_variable cv;
            cache.set_persist_notify([&]() { cv.notify_all(); });
            const fs::path root = make_temp_dir("bench");
            auto ssd = std::make_shared<SsdCacheStore>();
            const SsdNamespaceKey ns = compute_ssd_namespace_key(1, 2, layout);
            if (!ssd->open(path_utf8(root), 8ULL << 30, ns, layout)) return 2;
            cache.attach_ssd_store(ssd, true);
            const std::vector<int32_t> toks = make_tokens(blocks, 1000 * (rep + 1));
            SequenceKvState seq;
            seq.local_slot_id = pool.acquire_local_slot();
            if (!seq.ensure_capacity(pool, static_cast<int>(toks.size()))) return 2;
            for (int b = 0; b < blocks; ++b) std::memset(pool.vram_block_ptr(seq.global_blocks[static_cast<size_t>(b)]), b & 0xff, gblk);
            seq.num_tokens = static_cast<int>(toks.size());
            pool.local_slot(seq.local_slot_id)->current_pos = seq.num_tokens;
            const auto t0 = std::chrono::steady_clock::now();
            const int stored = cache.insert_checkpoint(toks, seq);
            const double insert_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            double pump_ms = 0.0;
            int pumps = 0;
            for (;;) {
                const auto p0 = std::chrono::steady_clock::now();
                const bool pending = cache.persist_pump();
                pump_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
                ++pumps;
                if (!pending) break;
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(5));
            }
            const double all_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("%-10s %12.1f %12.1f %12d %12.1f%s\n", bufs ? "deferred" : "direct", insert_ms, pump_ms, pumps, all_ms,
                        stored == static_cast<int>(toks.size()) ? "" : "  INSERT FAILED");
            std::fflush(stdout);
            seq.release_all(pool);
            cache.flush_ssd();
            std::error_code ec;
            fs::remove_all(root, ec);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        return bench(argc >= 3 ? static_cast<size_t>(std::atoi(argv[2])) : 457);
    }
    if (test_reserved_pack_equals_direct() != 0) return 1;
    if (test_reserved_pack_evicted_during_write() != 0) return 1;
    if (test_reserved_checkpoint() != 0) return 1;
    if (test_deferred_write_basic() != 0) return 1;
    if (test_deferred_write_drain_rules() != 0) return 1;
    if (test_deferred_write_queue() != 0) return 1;
    if (test_deferred_write_fallbacks_and_failure() != 0) return 1;
    if (test_deferred_write_prune_of_held_blocks() != 0) return 1;
    if (test_deferred_write_threads() != 0) return 1;
    if (test_deferred_write_pump_limit() != 0) return 1;
    if (test_deferred_write_hard_stop() != 0) return 1;
    if (test_deferred_write_with_restore() != 0) return 1;
    if (test_persist_notify_removed() != 0) return 1;
    if (test_evict_recycle_and_batch_copy() != 0) return 1;
    if (test_stage_keep() != 0) return 1;
    if (test_tuning_from_env() != 0) return 1;
    if (test_host_times() != 0) return 1;
    std::printf("\nALL HOST-PATH TESTS PASSED\n");
    return 0;
}
