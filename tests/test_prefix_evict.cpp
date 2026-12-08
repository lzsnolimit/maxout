// Prefix-cache eviction: unit tests, a random state-machine driver and a CPU benchmark (host memory backend,
// no GPU).
//
//   ink4060_test_prefix_evict                          unit tests + driver self-checks (CTest)
//   ink4060_test_prefix_evict --trace OUT S0 S1        driver for seeds S0..S1-1, one text line per operation.
//                                                      Two builds have the same cache behaviour when their trace
//                                                      files are equal.
//   ink4060_test_prefix_evict --bench [RUNS [CALLS]]   cold 4 x 72K prefill pattern at the block counts of the
//                                                      live server; prints the time of the eviction calls per run
//                                                      and, with CALLS, one line per eviction call into that file.
//
// The driver and the benchmark use the public PrefixCache API only, so this file also builds against a source
// tree that does not have detail::collect_chain_pack_ids (define PREFIX_EVICT_PUBLIC_API_ONLY).
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#ifndef INK4060_TEST_BASE_TREE
#include "test_backends.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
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

// Small deterministic generator (the same sequence with each compiler and standard library).
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9e3779b97f4a7c15ULL + 0x632be59bd9b4e019ULL) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
    bool chance(int percent) { return below(100) < static_cast<uint64_t>(percent); }
};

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

std::filesystem::path make_temp_dir(const std::string& tag) {
    namespace fs = std::filesystem;
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / fs::path("ink4060_evict_" + std::to_string(now_ns) + "_" + tag);
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

std::string path_utf8(const std::filesystem::path& p) {
#if defined(_WIN32)
    auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
    return p.string();
#endif
}

// Chain hash of each full 16-token block of `tokens` (the node keys of the prefix tree).
std::vector<uint64_t> chain_hashes(const std::vector<int32_t>& tokens) {
    std::vector<uint64_t> out;
    uint64_t parent = 0;
    for (size_t b = 0; b + 1 <= tokens.size() / kKvBlockTokens; ++b) {
        parent = hash_token_block(parent, tokens.data() + b * kKvBlockTokens);
        out.push_back(parent);
    }
    return out;
}

// A layout with the block and checkpoint counts of the model but few bytes per block.
KvLayout small_layout(int local_visits, int sliding_window, size_t conv_bytes) {
    KvLayout l;
    l.num_global_visits = 1;
    l.num_local_visits = local_visits;
    l.kv_heads = 1;
    l.head_dim = 32;
    l.sliding_window = sliding_window;
    l.conv_state_bytes = conv_bytes;
    l.k4v4 = true;
    l.global_k3v3 = true;
    return l;
}

#ifndef PREFIX_EVICT_PUBLIC_API_ONLY

// ------------------------------------------------------------------------------------------------------------
// detail::collect_chain_pack_ids against the logic that it replaced (one full walk to the root per start hash).
// ------------------------------------------------------------------------------------------------------------

struct OracleNode {
    uint64_t parent = 0;
    uint64_t pack = 0;
};
using OracleForest = std::unordered_map<uint64_t, OracleNode>;

// The replaced logic of PrefixCache::collect_protected_pack_ids_locked, kept as the oracle. `inserts` records
// each pack id at its first insert, `lookups` counts the node reads.
void oracle_full_walks(const std::unordered_set<uint64_t>& starts,
                       const OracleForest& forest,
                       std::unordered_set<uint64_t>& out_packs,
                       std::vector<uint64_t>& inserts,
                       size_t& lookups) {
    for (uint64_t h : starts) {
        uint64_t cur = h;
        while (cur != 0) {
            ++lookups;
            auto it = forest.find(cur);
            if (it == forest.end()) break;
            if (it->second.pack != 0 && out_packs.insert(it->second.pack).second) inserts.push_back(it->second.pack);
            cur = it->second.parent;
        }
    }
}

struct WalkResult {
    std::unordered_set<uint64_t> packs;
    std::vector<uint64_t> order;  // iteration order of `packs`
    std::vector<uint64_t> inserts;
    size_t lookups = 0;
};

WalkResult run_new(const std::unordered_set<uint64_t>& starts, const OracleForest& forest,
                   const std::unordered_set<uint64_t>& preset) {
    WalkResult r;
    r.packs = preset;
    std::unordered_set<uint64_t> seen = preset;
    detail::collect_chain_pack_ids(
        starts,
        [&](uint64_t h, uint64_t& parent, uint64_t& pack) {
            ++r.lookups;
            auto it = forest.find(h);
            if (it == forest.end()) return false;
            parent = it->second.parent;
            pack = it->second.pack;
            if (pack != 0 && seen.insert(pack).second) r.inserts.push_back(pack);
            return true;
        },
        r.packs);
    r.order.assign(r.packs.begin(), r.packs.end());
    return r;
}

WalkResult run_oracle(const std::unordered_set<uint64_t>& starts, const OracleForest& forest,
                      const std::unordered_set<uint64_t>& preset) {
    WalkResult r;
    r.packs = preset;
    oracle_full_walks(starts, forest, r.packs, r.inserts, r.lookups);
    r.order.assign(r.packs.begin(), r.packs.end());
    return r;
}

int test_chain_pack_ids_fixed_cases() {
    // Chain 1 <- 2 <- 3 <- 4 (1 is the root), packs 10, 0, 30, 10. Branch 5 -> 2. Node 7 has a parent (99)
    // that has no node. Hash 8 has no node.
    OracleForest f;
    f[1] = {0, 10};
    f[2] = {1, 0};
    f[3] = {2, 30};
    f[4] = {3, 10};
    f[5] = {2, 50};
    f[7] = {99, 70};

    std::unordered_set<uint64_t> out;
    auto look = [&](uint64_t h, uint64_t& parent, uint64_t& pack) {
        auto it = f.find(h);
        if (it == f.end()) return false;
        parent = it->second.parent;
        pack = it->second.pack;
        return true;
    };

    detail::collect_chain_pack_ids({}, look, out);
    CHECK(out.empty());

    detail::collect_chain_pack_ids({4}, look, out);
    CHECK(out == (std::unordered_set<uint64_t>{10, 30}));

    out.clear();
    detail::collect_chain_pack_ids({2}, look, out);  // pack id 0 = not on SSD: not added
    CHECK(out == (std::unordered_set<uint64_t>{10}));

    out.clear();
    detail::collect_chain_pack_ids({5, 4, 3, 1}, look, out);  // shared ancestors
    CHECK(out == (std::unordered_set<uint64_t>{10, 30, 50}));

    out.clear();
    detail::collect_chain_pack_ids({7, 8, 0}, look, out);  // parent without node, hash without node, hash 0
    CHECK(out == (std::unordered_set<uint64_t>{70}));

    out = {123};  // the function adds to the set, it does not clear it
    detail::collect_chain_pack_ids({5}, look, out);
    CHECK(out == (std::unordered_set<uint64_t>{123, 50, 10}));

    // The full parent chain of depth d as the start set: one read per node, not d * (d + 1) / 2.
    const uint64_t depth = 4500;
    OracleForest chain;
    std::unordered_set<uint64_t> starts;
    for (uint64_t i = 1; i <= depth; ++i) {
        chain[i * 7919] = {(i - 1) * 7919, 1 + i / 2400};
        starts.insert(i * 7919);
    }
    const WalkResult nw = run_new(starts, chain, {});
    const WalkResult old = run_oracle(starts, chain, {});
    CHECK(nw.packs == old.packs && nw.packs.size() == 2);
    CHECK(nw.lookups == depth);
    CHECK(old.lookups >= depth * (depth + 1) / 2);
    std::printf("[PASS] test_chain_pack_ids_fixed_cases (depth %" PRIu64 ": %zu node reads, replaced logic %zu)\n",
                depth, nw.lookups, old.lookups);
    return 0;
}

int test_chain_pack_ids_matches_replaced_logic() {
    size_t cases = 0, total_new = 0, total_old = 0;
    for (uint64_t seed = 1; seed <= 4000; ++seed) {
        Rng rng(seed);
        // A random forest: each node gets a parent among the earlier nodes, no parent, or a parent with no node.
        const size_t n = 1 + rng.below(seed % 7 == 0 ? 600 : 60);
        const int chain_bias = static_cast<int>(rng.below(101));  // 100 = one long chain, 0 = wide trees
        const uint64_t pack_kinds = 1 + rng.below(12);
        const int no_pack_percent = static_cast<int>(rng.below(60));
        std::vector<uint64_t> ids;
        OracleForest f;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t id = 1000 + rng.next() % 1000000007ULL;
            if (f.count(id)) continue;
            OracleNode node;
            if (!ids.empty() && !rng.chance(4)) {
                node.parent = rng.chance(chain_bias) ? ids.back() : ids[rng.below(ids.size())];
            } else if (rng.chance(30)) {
                node.parent = 500 + rng.below(8);  // a parent hash that has no node
            }
            node.pack = rng.chance(no_pack_percent) ? 0 : 1 + rng.below(pack_kinds);
            f[id] = node;
            ids.push_back(id);
        }
        // Start set: a full chain to the root, a random subset, all nodes, or hashes with no node.
        std::unordered_set<uint64_t> starts;
        const uint64_t mode = rng.below(5);
        if (mode == 0) {
            for (uint64_t cur = ids[rng.below(ids.size())]; cur != 0;) {
                starts.insert(cur);
                auto it = f.find(cur);
                cur = (it != f.end()) ? it->second.parent : 0;
            }
        } else if (mode == 1) {
            for (uint64_t id : ids) starts.insert(id);
        } else {
            const size_t k = rng.below(ids.size() + 1);
            for (size_t i = 0; i < k; ++i) starts.insert(ids[rng.below(ids.size())]);
        }
        if (rng.chance(25)) starts.insert(500 + rng.below(8));
        if (rng.chance(10)) starts.insert(0);
        std::unordered_set<uint64_t> preset;
        if (rng.chance(30)) preset.insert(1 + rng.below(pack_kinds + 3));

        const WalkResult nw = run_new(starts, f, preset);
        const WalkResult old = run_oracle(starts, f, preset);
        CHECK(nw.packs == old.packs);
        CHECK(nw.inserts == old.inserts);  // the same new pack ids in the same order
        CHECK(nw.order == old.order);      // thus the same container state
        CHECK(nw.lookups <= old.lookups);
        CHECK(nw.lookups <= f.size() + starts.size());  // each node one time + starts and parents with no node
        total_new += nw.lookups;
        total_old += old.lookups;
        ++cases;
    }
    std::printf("[PASS] test_chain_pack_ids_matches_replaced_logic (%zu forests, node reads %zu, replaced logic %zu)\n",
                cases, total_new, total_old);
    return 0;
}

#endif  // PREFIX_EVICT_PUBLIC_API_ONLY

// ------------------------------------------------------------------------------------------------------------
// Random state-machine driver (public API). Each operation writes one trace line with its result and the cache,
// pool and SSD counters. The driver also checks the block and checkpoint bytes of each cache hit.
// ------------------------------------------------------------------------------------------------------------

struct Trace {
    std::FILE* fp = nullptr;
    uint64_t digest = 0xcbf29ce484222325ULL;
    size_t lines = 0;
    void line(const std::string& s) {
        for (unsigned char c : s) digest = (digest ^ c) * 0x100000001b3ULL;
        digest = (digest ^ '\n') * 0x100000001b3ULL;
        ++lines;
        if (fp) std::fprintf(fp, "%s\n", s.c_str());
    }
};

struct DriverTotals {
    uint64_t hits = 0, ram_promoted = 0, ssd_promoted = 0, parks = 0, ram_to_ssd = 0, ram_evictions = 0,
             ssd_evictions = 0, protected_evicts = 0;
};

std::string stats_text(const PrefixCache& cache, const DynamicKvPool& pool) {
    const PrefixCacheStats s = cache.stats();
    const KvPoolStats p = pool.stats();
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "nodes=%zu vram=%zu ram=%zu ssdoff=%zu ssdblk=%zu ck=%zu ssdck=%zu ramused=%zu acq=%" PRIu64
                  " reused=%" PRIu64 " parks=%" PRIu64 " promo=%" PRIu64 " ramev=%" PRIu64 " r2s=%" PRIu64
                  " ssdhit=%" PRIu64 " s2v=%" PRIu64 " ssdev=%" PRIu64 " ssdused=%" PRIu64 " wr=%" PRIu64
                  " rd=%" PRIu64 " pool=%zu/%zu host=%zu/%zu",
                  s.cached_nodes, s.vram_blocks_cached, s.ram_blocks_parked, s.ssd_blocks_offloaded,
                  s.ssd_blocks_stored, s.checkpoints_stored, s.ssd_checkpoints_stored, s.ram_used_bytes,
                  s.total_acquires, s.total_reused_tokens, s.total_vram_to_ram_parks, s.total_ram_to_vram_promotions,
                  s.total_ram_evictions, s.total_ram_to_ssd_offloads, s.total_ssd_hits,
                  s.total_ssd_to_vram_promotions, s.total_ssd_evictions, s.ssd_used_bytes,
                  s.total_ssd_bytes_written, s.total_ssd_bytes_read, p.used_vram_blocks, p.total_vram_blocks,
                  p.used_host_blocks, p.total_host_blocks);
    return buf;
}

// How a driver run sets the host-side switches of the cache (they must not change a line of the trace).
struct DriverOpts {
#ifndef INK4060_TEST_BASE_TREE
    bool set_tuning = false;       // false: the cache keeps PrefixCacheTuning::from_env()
    PrefixCacheTuning tuning{};
    bool deferred_copies = false;  // DeferredCopyBackend: asynchronous copies are done at the next sync
    uint64_t pump_seed = 0;        // not 0: persist_pump after some operations (its own random sequence)
    PrefixCacheHostStats host{};   // out: sum of the host counters of the runs
    uint64_t backend_errors = 0;   // out
#endif
};

// Returns 0 when all data checks pass.
int run_driver_seed(uint64_t seed, Trace& tr, DriverTotals& tot, DriverOpts* opts = nullptr) {
    namespace fs = std::filesystem;
    Rng rng(seed);
    const KvLayout layout = small_layout(1, 32, 48);
    const size_t gblk = layout.global_block_bytes();
    const size_t ckpt_max = layout.local_ring_full_bytes() + layout.conv_state_bytes;

    const size_t pool_blocks = 24 + rng.below(140);
    const size_t host_blocks = rng.chance(25) ? 4 + rng.below(24) : 0;
    const size_t slots = 3;
    size_t ram_budget = 0;
    switch (rng.below(5)) {
        case 0: ram_budget = 0; break;
        case 1: ram_budget = gblk * (1 + rng.below(3)); break;
        case 2: ram_budget = gblk * (4 + rng.below(40)) + ckpt_max * rng.below(4); break;
        case 3: ram_budget = gblk * (40 + rng.below(200)) + ckpt_max * 8; break;
        default: ram_budget = 64ULL * 1024 * 1024; break;
    }
    const uint64_t ssd_mode = rng.below(8);  // 0 = no SSD store, 1..3 = small SSD budget, 4..7 = large
    const bool write_through = !rng.chance(30);
    const int ops = 120 + static_cast<int>(rng.below(160));

#ifndef INK4060_TEST_BASE_TREE
    std::shared_ptr<DeferredCopyBackend> deferred_backend;
    std::shared_ptr<MemoryBackend> backend;
    if (opts && opts->deferred_copies) {
        deferred_backend = std::make_shared<DeferredCopyBackend>();
        backend = deferred_backend;
    } else {
        backend = std::make_shared<HostMemoryBackend>();
    }
    Rng pump_rng(opts ? opts->pump_seed + seed : 0);
#else
    (void)opts;
    auto backend = std::make_shared<HostMemoryBackend>();
#endif
    DynamicKvPool pool(layout, pool_blocks * gblk, slots, backend, host_blocks * gblk);
    PrefixCache cache(pool, ram_budget);
#ifndef INK4060_TEST_BASE_TREE
    if (opts && opts->set_tuning) cache.set_tuning(opts->tuning);
#endif
    std::shared_ptr<SsdCacheStore> ssd;
    fs::path root;
    uint64_t ssd_budget = 0;
    if (ssd_mode != 0) {
        root = make_temp_dir("drv" + std::to_string(seed));
        ssd = std::make_shared<SsdCacheStore>();
        ssd_budget = (ssd_mode <= 3) ? (gblk + 4096) * (6 + rng.below(60)) : 256ULL * 1024 * 1024;
        const SsdNamespaceKey ns = compute_ssd_namespace_key(0xE51C7ULL, seed, layout);
        if (!ssd->open(path_utf8(root), ssd_budget, ns, layout)) {
            std::fprintf(stderr, "FAIL seed %" PRIu64 ": SSD store open\n", seed);
            return 1;
        }
        cache.attach_ssd_store(ssd, write_through);
    }

    char head[256];
    std::snprintf(head, sizeof(head),
                  "seed=%" PRIu64 " pool=%zu host=%zu ram=%zu ssd=%" PRIu64 " wt=%d ops=%d", seed, pool_blocks,
                  host_blocks, ram_budget, ssd_budget, write_through ? 1 : 0, ops);
    tr.line(head);

    std::vector<std::vector<int32_t>> prompts;
    struct Active {
        SequenceKvState seq;
        size_t prompt = 0;
    };
    std::vector<Active> actives;
    int32_t next_token = 1;
    int failures = 0;
    auto fail = [&](const char* what, int op) {
        std::fprintf(stderr, "FAIL seed %" PRIu64 " op %d: %s\n", seed, op, what);
        ++failures;
    };

    // A set of node hashes for the `protected_hashes` argument: none, a full chain, or a part of a chain.
    auto pick_protected = [&](std::unordered_set<uint64_t>& out) -> bool {
        out.clear();
        if (prompts.empty() || rng.chance(45)) return false;
        const std::vector<uint64_t> ch = chain_hashes(prompts[rng.below(prompts.size())]);
        const uint64_t mode = rng.below(3);
        for (size_t i = 0; i < ch.size(); ++i) {
            if (mode == 0 || (mode == 1 && i + 1 == ch.size()) || (mode == 2 && rng.chance(40))) out.insert(ch[i]);
        }
        if (rng.chance(10)) out.insert(0xDEAD0000ULL + rng.below(16));  // a hash that has no node
        return true;
    };

    // Starts a request for prompts[pi]: prefix acquire, data check of the reused part, new blocks, checkpoints.
    auto start_request = [&](size_t pi, int op, bool keep_active) {
        const std::vector<int32_t>& toks = prompts[pi];
        const std::vector<uint64_t> ch = chain_hashes(toks);
        SequenceKvState seq;
        seq.seq_id = seed * 100000 + static_cast<uint64_t>(op);
        seq.local_slot_id = pool.acquire_local_slot();
        if (seq.local_slot_id < 0) {
            tr.line("  start: no slot");
            return;
        }
        const PrefixAcquireResult acq = cache.acquire_prefix(toks, seq);
        const size_t reused_blocks = static_cast<size_t>(acq.reused_tokens / kKvBlockTokens);
        if (acq.reused_tokens > 0) {
            ++tot.hits;
            tot.ram_promoted += acq.ram_promoted_blocks;
            tot.ssd_promoted += acq.ssd_promoted_blocks;
            if (seq.global_blocks.size() != reused_blocks) fail("block count after acquire", op);
            for (size_t b = 0; b < reused_blocks && b < seq.global_blocks.size(); ++b) {
                if (!verify_pattern(pool.vram_block_ptr(seq.global_blocks[b]), gblk, ch[b])) {
                    fail("reused KV block bytes", op);
                    break;
                }
            }
            const ActiveLocalSlot* slot = pool.local_slot(seq.local_slot_id);
            const uint64_t ck_seed = ch[reused_blocks - 1] ^ 0xC0DEULL;
            if (!acq.restored_checkpoint) fail("no checkpoint restore on a hit", op);
            if (!verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, ck_seed)) fail("conv state bytes", op);
            if (acq.reused_tokens >= layout.sliding_window &&
                !verify_pattern(slot->swa_rings_vram, layout.local_ring_full_bytes(), ck_seed + 1)) {
                fail("SWA ring bytes", op);
            }
        }
        const int target = static_cast<int>(ch.size()) * kKvBlockTokens;
        const bool cap_ok = cache.ensure_seq_capacity(seq, target);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "  start p=%zu len=%d reused=%d vhit=%zu rprom=%zu sprom=%zu ck=%d ssdck=%d cap=%d",
                      pi, target, acq.reused_tokens, acq.vram_hit_blocks, acq.ram_promoted_blocks,
                      acq.ssd_promoted_blocks, acq.restored_checkpoint ? 1 : 0, acq.checkpoint_from_ssd ? 1 : 0,
                      cap_ok ? 1 : 0);
        tr.line(buf);
        if (!cap_ok) {
            seq.release_all(pool);
            return;
        }
        for (size_t b = reused_blocks; b < ch.size(); ++b) {
            fill_pattern(pool.vram_block_ptr(seq.global_blocks[b]), gblk, ch[b]);
        }
        // Checkpoints: sometimes one in the middle of the new part, always one at the end.
        std::vector<size_t> ck_blocks;
        if (ch.size() > reused_blocks + 1 && rng.chance(40)) {
            ck_blocks.push_back(reused_blocks + 1 + rng.below(ch.size() - reused_blocks - 1));
        }
        ck_blocks.push_back(ch.size());
        ActiveLocalSlot* slot = pool.local_slot(seq.local_slot_id);
        for (size_t cb : ck_blocks) {
            const int pos = static_cast<int>(cb) * kKvBlockTokens;
            if (pos <= acq.reused_tokens) continue;
            seq.num_tokens = pos;
            slot->current_pos = pos;
            const uint64_t ck_seed = ch[cb - 1] ^ 0xC0DEULL;
            fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, ck_seed);
            fill_pattern(slot->swa_rings_vram, layout.local_ring_full_bytes(), ck_seed + 1);
            const std::vector<int32_t> slice(toks.begin(), toks.begin() + pos);
            const int stored = cache.insert_checkpoint(slice, seq);
            std::snprintf(buf, sizeof(buf), "  ckpt pos=%d stored=%d", pos, stored);
            tr.line(buf);
        }
        seq.num_tokens = target;
        if (keep_active) {
            actives.push_back(Active{std::move(seq), pi});
        } else {
            seq.release_all(pool);
        }
    };

    for (int op = 0; op < ops; ++op) {
        const uint64_t kind = rng.below(100);
        char buf[256];
        if (kind < 38 || prompts.empty()) {
            // New prompt: a prefix of an old prompt (cut at a block) + new blocks, or all new.
            std::vector<int32_t> toks;
            if (!prompts.empty() && rng.chance(65)) {
                const std::vector<int32_t>& base = prompts[rng.below(prompts.size())];
                const size_t cut = rng.below(base.size() / kKvBlockTokens + 1) * kKvBlockTokens;
                toks.assign(base.begin(), base.begin() + static_cast<ptrdiff_t>(cut));
            }
            const size_t add_blocks = 1 + rng.below(14);
            const size_t max_blocks = std::max<size_t>(2, pool_blocks / 2);
            for (size_t b = 0; b < add_blocks && toks.size() / kKvBlockTokens < max_blocks; ++b) {
                for (int t = 0; t < kKvBlockTokens; ++t) toks.push_back(next_token++);
            }
            if (toks.size() < static_cast<size_t>(kKvBlockTokens)) {
                for (int t = 0; t < kKvBlockTokens; ++t) toks.push_back(next_token++);
            }
            prompts.push_back(std::move(toks));
            std::snprintf(buf, sizeof(buf), "op %d new", op);
            tr.line(buf);
            start_request(prompts.size() - 1, op, rng.chance(45));
        } else if (kind < 56) {
            std::snprintf(buf, sizeof(buf), "op %d again", op);
            tr.line(buf);
            start_request(rng.below(prompts.size()), op, rng.chance(35));
        } else if (kind < 70) {
            if (!actives.empty()) {
                const size_t i = rng.below(actives.size());
                actives[i].seq.release_all(pool);
                actives.erase(actives.begin() + static_cast<ptrdiff_t>(i));
            }
            std::snprintf(buf, sizeof(buf), "op %d release actives=%zu", op, actives.size());
            tr.line(buf);
        } else if (kind < 82) {
            std::unordered_set<uint64_t> prot;
            const bool has_prot = pick_protected(prot);
            const size_t want = 1 + rng.below(24);
            const bool tier_only = rng.chance(30);
            const size_t got = cache.evict_vram_to_ram(want, has_prot ? &prot : nullptr, tier_only);
            if (has_prot) ++tot.protected_evicts;
            std::snprintf(buf, sizeof(buf), "op %d evict_vram want=%zu prot=%zu tier=%d got=%zu", op, want,
                          has_prot ? prot.size() : 0, tier_only ? 1 : 0, got);
            tr.line(buf);
        } else if (kind < 90) {
            std::unordered_set<uint64_t> prot;
            const bool has_prot = pick_protected(prot);
            const size_t bytes = 1 + rng.below(gblk * 8);
            const size_t got = cache.evict_ram_lru(bytes, has_prot ? &prot : nullptr);
            if (has_prot) ++tot.protected_evicts;
            std::snprintf(buf, sizeof(buf), "op %d evict_ram bytes=%zu prot=%zu got=%zu", op, bytes,
                          has_prot ? prot.size() : 0, got);
            tr.line(buf);
        } else if (kind < 95) {
            const size_t pi = rng.below(prompts.size());
            const size_t got = cache.park_prefix_to_ram(prompts[pi]);
            std::snprintf(buf, sizeof(buf), "op %d park p=%zu got=%zu", op, pi, got);
            tr.line(buf);
        } else {
            const size_t pi = rng.below(prompts.size());
            std::unordered_set<uint64_t> packs;
            uint64_t ck = 0;
            cache.collect_prefix_ssd_protection(prompts[pi], packs, ck);
            cache.reconcile_ssd_evictions();
            std::snprintf(buf, sizeof(buf), "op %d protection p=%zu packs=%zu ck=%d", op, pi, packs.size(), ck ? 1 : 0);
            tr.line(buf);
        }
#ifndef INK4060_TEST_BASE_TREE
        if (opts && opts->pump_seed != 0 && pump_rng.chance(40)) (void)cache.persist_pump();
#endif
        tr.line("  " + stats_text(cache, pool));
    }

    // End: release the active sequences, then ask for each prompt again (which prefixes are still a hit).
    for (auto& a : actives) a.seq.release_all(pool);
    actives.clear();
    tr.line("final " + stats_text(cache, pool));
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        start_request(pi, ops + static_cast<int>(pi), false);
    }
#ifndef INK4060_TEST_BASE_TREE
    cache.persist_drain();  // deferred SSD writes complete: the end line has the SSD state of the direct write
#endif
    const PrefixCacheStats st = cache.stats();
    tr.line("end " + stats_text(cache, pool));
    tot.parks += st.total_vram_to_ram_parks;
    tot.ram_to_ssd += st.total_ram_to_ssd_offloads;
    tot.ram_evictions += st.total_ram_evictions;
    tot.ssd_evictions += st.total_ssd_evictions;
    if (pool.stats().active_local_slots != 0) fail("local slot leak", ops);
#ifndef INK4060_TEST_BASE_TREE
    if (opts) {
        const PrefixCacheHostStats h = cache.host_stats();
        if (h.persist_pending != 0) fail("deferred write pending after the drain", ops);
        opts->host.evict_calls += h.evict_calls;
        opts->host.block_recycles += h.block_recycles;
        opts->host.block_allocs += h.block_allocs;
        opts->host.copy_syncs += h.copy_syncs;
        opts->host.lru_scans += h.lru_scans;
        opts->host.persist_jobs += h.persist_jobs;
        opts->host.persist_done += h.persist_done;
        opts->host.persist_failed += h.persist_failed;
        opts->host.persist_sync += h.persist_sync;
        opts->host.persist_drains += h.persist_drains;
        opts->host.persist_orphan_ckpts += h.persist_orphan_ckpts;
        opts->host.persist_blocks += h.persist_blocks;
        if (deferred_backend) {
            if (deferred_backend->queued() != 0) fail("queued copy at the end", ops);
            opts->backend_errors += deferred_backend->errors;
        }
    }
#endif

    if (ssd) {
        cache.flush_ssd();
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    return failures;
}

int test_driver_self_checks() {
    Trace tr;
    DriverTotals tot;
    const uint64_t seeds = 150;
    for (uint64_t seed = 1; seed <= seeds; ++seed) {
        CHECK(run_driver_seed(seed, tr, tot) == 0);
    }
    // The seeds must reach each tier change, or the driver proves nothing about them.
    CHECK(tot.hits > 0 && tot.ram_promoted > 0 && tot.ssd_promoted > 0);
    CHECK(tot.parks > 0 && tot.ram_to_ssd > 0 && tot.ram_evictions > 0 && tot.ssd_evictions > 0);
    CHECK(tot.protected_evicts > 0);
    std::printf("[PASS] test_driver_self_checks (%" PRIu64 " seeds, %zu trace lines, digest %016" PRIx64
                "; hits %" PRIu64 ", RAM->VRAM %" PRIu64 ", SSD->VRAM %" PRIu64 ", parks %" PRIu64
                ", RAM->SSD %" PRIu64 ", RAM drops %" PRIu64 ", SSD evictions %" PRIu64 ")\n",
                seeds, tr.lines, tr.digest, tot.hits, tot.ram_promoted, tot.ssd_promoted, tot.parks, tot.ram_to_ssd,
                tot.ram_evictions, tot.ssd_evictions);
    return 0;
}

#ifndef INK4060_TEST_BASE_TREE
// The host-side switches of the cache (ordered eviction index, kept RAM buffers, queued VRAM -> RAM copies,
// deferred SSD write-through) must not change a decision: each variant gives the trace of the variant with all
// switches off, line for line (the trace has the cache and SSD store counters after each operation).
int test_driver_host_switch_variants() {
    const uint64_t seeds = 60;
    struct Variant {
        const char* name;
        DriverOpts opts;
    };
    std::vector<Variant> vs;
    auto add = [&](const char* name, bool index, bool check, size_t recycle, bool batch, size_t persist_bufs,
                   bool deferred_backend, uint64_t pump_seed) {
        Variant v;
        v.name = name;
        v.opts.set_tuning = true;
        v.opts.tuning.lru_index = index;
        v.opts.tuning.lru_index_check = check;
        v.opts.tuning.block_recycle_max = recycle;
        v.opts.tuning.batch_copy = batch;
        v.opts.tuning.persist_stage_bufs = persist_bufs;
        v.opts.deferred_copies = deferred_backend;
        v.opts.pump_seed = pump_seed;
        vs.push_back(v);
    };
    add("all off", false, false, 0, false, 0, false, 0);
    add("index", true, false, 0, false, 0, false, 0);
    add("index + check", true, true, 0, false, 0, false, 0);
    add("recycle", false, false, 256, false, 0, false, 0);
    add("recycle 3", false, false, 3, false, 0, true, 0);
    add("batch copy, queued backend", false, false, 0, true, 0, true, 0);
    add("deferred write, no pump", false, false, 0, false, 4, false, 0);
    add("deferred write, pumps", false, false, 0, false, 4, false, 77);
    add("deferred write, 1 buffer, pumps, queued backend", false, false, 0, false, 1, true, 5);
    add("all on", true, true, 256, true, 4, true, 0);
    add("all on, pumps", true, true, 256, true, 4, true, 1234);
    uint64_t want_digest = 0;
    size_t want_lines = 0;
    for (size_t i = 0; i < vs.size(); ++i) {
        Trace tr;
        DriverTotals tot;
        for (uint64_t seed = 1; seed <= seeds; ++seed) {
            CHECK(run_driver_seed(seed, tr, tot, &vs[i].opts) == 0);
        }
        if (i == 0) {
            want_digest = tr.digest;
            want_lines = tr.lines;
        }
        if (tr.digest != want_digest || tr.lines != want_lines) {
            std::fprintf(stderr, "FAIL variant '%s': digest %016" PRIx64 " lines %zu, want %016" PRIx64 " lines %zu\n",
                         vs[i].name, tr.digest, tr.lines, want_digest, want_lines);
            return 1;
        }
        const PrefixCacheHostStats& h = vs[i].opts.host;
        const PrefixCacheTuning& t = vs[i].opts.tuning;
        CHECK(vs[i].opts.backend_errors == 0);
        CHECK(h.evict_calls > 0);
        // Each switch did its work in its variant (or the variant proves nothing).
        CHECK((h.lru_scans == 0) == (t.lru_index && !t.lru_index_check));
        CHECK((h.block_recycles > 0) == (t.block_recycle_max > 0));
        CHECK((h.copy_syncs > 0) == t.batch_copy);
        CHECK((h.persist_jobs > 0) == (t.persist_stage_bufs > 0));
        CHECK(h.persist_done == h.persist_jobs && h.persist_failed == 0);
        if (t.persist_stage_bufs > 0) {
            CHECK(h.persist_drains > 0 && h.persist_blocks > 0 && h.persist_sync > 0);
        }
        std::printf("  variant %-48s digest %016" PRIx64 " recycles %" PRIu64 " syncs %" PRIu64 " deferred %" PRIu64
                    " (drained %" PRIu64 ", orphan ckpt %" PRIu64 ", direct %" PRIu64 ")\n",
                    vs[i].name, tr.digest, h.block_recycles, h.copy_syncs, h.persist_jobs, h.persist_drains,
                    h.persist_orphan_ckpts, h.persist_sync);
    }
    std::printf("[PASS] test_driver_host_switch_variants (%zu variants x %" PRIu64 " seeds, %zu trace lines each)\n",
                vs.size(), seeds, want_lines);
    return 0;
}
#endif

// ------------------------------------------------------------------------------------------------------------
// Cold multi-stream prefill pattern of the server loop (ContinuousScheduler::worker_loop): before each prefill
// chunk the loop asks the cache to free VRAM blocks (ensure_vram_headroom -> evict_vram_to_ram), at the end of
// the prompt and of the request it stores a checkpoint, then the blocks stay in the cache as idle VRAM blocks.
// ------------------------------------------------------------------------------------------------------------

struct PrefillShape {
    int streams = 4;
    int prompt_blocks = 4497;     // 71,952 tokens for each stream
    int chunk_blocks = 64;        // --chunk 1024
    int decode_blocks = 64;       // 1024 new tokens for each stream
    size_t pool_blocks = 18955;   // KV pool of the live server
    size_t ram_budget_blocks = 39995;  // 4,259,315,712 B / 106,496 B
    // Checkpoint size: 21 visits x 1024 tokens x 36 B + 22,000 B = about 480 blocks of RAM budget, as in the
    // server (51 MB for each checkpoint, 106,496 B for each block).
    int ckpt_local_visits = 21;
    int sliding_window = 1024;
    size_t conv_bytes = 22000;
};

struct RunTimes {
    size_t evict_calls = 0, evict_blocks = 0;
    double evict_ms = 0, evict_max_ms = 0, ckpt_ms = 0, total_ms = 0;
    uint64_t ram_to_ssd = 0, parks = 0;
    size_t ram_used = 0, ram_budget = 0, nodes = 0;
};

struct PrefillSim {
    PrefillShape shape;
    KvLayout layout;
    std::shared_ptr<HostMemoryBackend> backend;
    std::unique_ptr<DynamicKvPool> pool;
    std::unique_ptr<PrefixCache> cache;
    std::shared_ptr<SsdCacheStore> ssd;
    std::filesystem::path root;
    std::FILE* calls_fp = nullptr;
    int run_no = 0;
    bool ok = true;

    bool open(const PrefillShape& s) {
        shape = s;
        layout = small_layout(s.ckpt_local_visits, s.sliding_window, s.conv_bytes);
        const size_t gblk = layout.global_block_bytes();
        backend = std::make_shared<HostMemoryBackend>();
        pool = std::make_unique<DynamicKvPool>(layout, s.pool_blocks * gblk, static_cast<size_t>(s.streams), backend);
        cache = std::make_unique<PrefixCache>(*pool, s.ram_budget_blocks * gblk);
        root = make_temp_dir("sim");
        ssd = std::make_shared<SsdCacheStore>();
        const SsdNamespaceKey ns = compute_ssd_namespace_key(0x51AAULL, 0x51BBULL, layout);
        if (!ssd->open(path_utf8(root), 64ULL * 1024 * 1024 * 1024, ns, layout)) return false;
        cache->attach_ssd_store(ssd, true);
        return true;
    }

    ~PrefillSim() {
        cache.reset();
        ssd.reset();
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }

    std::vector<int32_t> make_tokens(int stream, int blocks) const {
        std::vector<int32_t> t(static_cast<size_t>(blocks) * kKvBlockTokens);
        Rng rng(static_cast<uint64_t>(run_no) * 1000 + static_cast<uint64_t>(stream) + 77);
        for (auto& v : t) v = static_cast<int32_t>(rng.next() & 0x7fffffff);
        return t;
    }

    // One eviction call of the server loop, timed.
    void headroom(size_t need, RunTimes& rt, int stream, int depth_blocks) {
        const size_t free_blocks = pool->stats().free_blocks();
        if (free_blocks >= need) return;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t got = cache->evict_vram_to_ram(need - free_blocks, nullptr);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++rt.evict_calls;
        rt.evict_blocks += got;
        rt.evict_ms += ms;
        rt.evict_max_ms = std::max(rt.evict_max_ms, ms);
        if (calls_fp) {
            std::fprintf(calls_fp, "%d %zu %d %d %zu %zu %.4f\n", run_no, rt.evict_calls, stream, depth_blocks,
                         need - free_blocks, got, ms);
        }
    }

    void checkpoint(SequenceKvState& seq, const std::vector<int32_t>& toks, int blocks, RunTimes& rt) {
        const int pos = blocks * kKvBlockTokens;
        seq.num_tokens = pos;
        pool->local_slot(seq.local_slot_id)->current_pos = pos;
        const std::vector<int32_t> slice(toks.begin(), toks.begin() + pos);
        const auto t0 = std::chrono::steady_clock::now();
        if (cache->insert_checkpoint(slice, seq) != pos) ok = false;
        rt.ckpt_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // One cold request group: `streams` new prompts, prefill in turn chunk by chunk, then decode, then finish.
    RunTimes run() {
        ++run_no;
        RunTimes rt;
        const auto t_run = std::chrono::steady_clock::now();
        const int n = shape.streams;
        const int total_blocks = shape.prompt_blocks + shape.decode_blocks;
        std::vector<std::vector<int32_t>> toks(static_cast<size_t>(n));
        std::vector<SequenceKvState> seqs(static_cast<size_t>(n));
        for (int s = 0; s < n; ++s) {
            toks[static_cast<size_t>(s)] = make_tokens(s, total_blocks);
            SequenceKvState& seq = seqs[static_cast<size_t>(s)];
            seq.seq_id = static_cast<uint64_t>(run_no) * 10 + static_cast<uint64_t>(s);
            seq.local_slot_id = pool->acquire_local_slot();
            const std::vector<int32_t> probe(toks[static_cast<size_t>(s)].begin(),
                                             toks[static_cast<size_t>(s)].begin() + shape.prompt_blocks * kKvBlockTokens);
            if (seq.local_slot_id < 0 || cache->acquire_prefix(probe, seq).reused_tokens != 0) ok = false;
        }
        // Prefill: one chunk for each stream in turn.
        for (int done = 0; done < n;) {
            done = 0;
            for (int s = 0; s < n; ++s) {
                SequenceKvState& seq = seqs[static_cast<size_t>(s)];
                const int have = static_cast<int>(seq.global_blocks.size());
                if (have >= shape.prompt_blocks) {
                    ++done;
                    continue;
                }
                const int next = std::min(shape.prompt_blocks, have + shape.chunk_blocks);
                headroom(static_cast<size_t>(next - have), rt, s, have);
                if (!seq.ensure_capacity(*pool, next * kKvBlockTokens)) ok = false;
                if (next == shape.prompt_blocks) checkpoint(seq, toks[static_cast<size_t>(s)], next, rt);
            }
        }
        // Decode: all streams get one block for each 16 tokens.
        for (int b = 0; b < shape.decode_blocks; ++b) {
            headroom(static_cast<size_t>(n), rt, -1, shape.prompt_blocks + b);
            for (int s = 0; s < n; ++s) {
                SequenceKvState& seq = seqs[static_cast<size_t>(s)];
                if (!seq.ensure_capacity(*pool, (static_cast<int>(seq.global_blocks.size()) + 1) * kKvBlockTokens)) ok = false;
            }
        }
        for (int s = 0; s < n; ++s) {
            SequenceKvState& seq = seqs[static_cast<size_t>(s)];
            checkpoint(seq, toks[static_cast<size_t>(s)], total_blocks, rt);
            seq.release_all(*pool);
        }
        const PrefixCacheStats st = cache->stats();
        rt.ram_to_ssd = st.total_ram_to_ssd_offloads;
        rt.parks = st.total_vram_to_ram_parks;
        rt.ram_used = st.ram_used_bytes;
        rt.ram_budget = st.ram_budget_bytes;
        rt.nodes = st.cached_nodes;
        rt.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_run).count();
        return rt;
    }
};

// The RAM tier becomes full and each later eviction call demotes RAM blocks to SSD; all prompts stay cache hits.
int test_ram_full_prefill_pattern() {
    PrefillShape s;
    s.streams = 4;
    s.prompt_blocks = 40;
    s.chunk_blocks = 8;
    s.decode_blocks = 4;
    s.pool_blocks = 200;
    s.ram_budget_blocks = 260;
    s.ckpt_local_visits = 1;
    s.sliding_window = 32;
    s.conv_bytes = 48;
    PrefillSim sim;
    CHECK(sim.open(s));
    const RunTimes r1 = sim.run();
    CHECK(sim.ok && r1.evict_calls == 0 && r1.parks == 0);  // empty cache: the pool has space
    const RunTimes r2 = sim.run();
    CHECK(sim.ok && r2.evict_calls > 0 && r2.parks > 0 && r2.ram_to_ssd == 0);  // VRAM -> RAM, RAM has space
    RunTimes r = r2;
    for (int i = 0; i < 4; ++i) r = sim.run();
    CHECK(sim.ok && r.ram_to_ssd > 0);  // RAM tier full: RAM -> SSD
    CHECK(r.ram_used <= r.ram_budget);
    const uint64_t parks_before = r.parks;
    const RunTimes rf = sim.run();
    CHECK(sim.ok);
    CHECK(rf.evict_blocks == rf.parks - parks_before);  // each freed VRAM block went to RAM, none was dropped
    CHECK(rf.nodes == static_cast<size_t>(7 * 4 * 44));
    // Each prompt of each run is still a full cache hit with the checkpoint of its last block.
    const int total_tokens = 44 * kKvBlockTokens;
    for (int run_no = 1; run_no <= 7; ++run_no) {
        sim.run_no = run_no;
        for (int st = 0; st < 4; ++st) {
            const std::vector<int32_t> toks = sim.make_tokens(st, 44);
            SequenceKvState seq;
            seq.local_slot_id = sim.pool->acquire_local_slot();
            const PrefixAcquireResult acq = sim.cache->acquire_prefix(toks, seq);
            CHECK(acq.reused_tokens == total_tokens && acq.restored_checkpoint);
            seq.release_all(*sim.pool);
        }
    }
    std::printf("[PASS] test_ram_full_prefill_pattern (RAM->SSD offloads %" PRIu64 ", 28 prompts still full hits)\n",
                rf.ram_to_ssd);
    return 0;
}

int bench(int runs, const char* calls_path) {
    PrefillSim sim;
    if (!sim.open(PrefillShape{})) {
        std::fprintf(stderr, "bench: SSD store open failed\n");
        return 2;
    }
    if (calls_path) {
        sim.calls_fp = std::fopen(calls_path, "w");
        if (sim.calls_fp) std::fprintf(sim.calls_fp, "# run call stream depth_blocks want got ms\n");
    }
    std::printf("cold 4 x 71,952-token prefill pattern, chunk 1024, pool %zu blocks, RAM budget %zu blocks, CPU only\n",
                sim.shape.pool_blocks, sim.shape.ram_budget_blocks);
    std::printf("%4s %7s %8s %10s %9s %8s %9s %9s %9s %8s\n", "run", "calls", "blocks", "evict_ms", "ms/call",
                "max_ms", "ckpt_ms", "run_ms", "ram_used%", "ram->ssd");
    uint64_t prev_r2s = 0;
    for (int i = 0; i < runs; ++i) {
        const RunTimes rt = sim.run();
        std::printf("%4d %7zu %8zu %10.1f %9.3f %8.2f %9.1f %9.1f %9.1f %8" PRIu64 "\n", i + 1, rt.evict_calls,
                    rt.evict_blocks, rt.evict_ms, rt.evict_calls ? rt.evict_ms / static_cast<double>(rt.evict_calls) : 0.0,
                    rt.evict_max_ms, rt.ckpt_ms, rt.total_ms,
                    100.0 * static_cast<double>(rt.ram_used) / static_cast<double>(rt.ram_budget),
                    rt.ram_to_ssd - prev_r2s);
        std::fflush(stdout);
        prev_r2s = rt.ram_to_ssd;
    }
    if (sim.calls_fp) std::fclose(sim.calls_fp);
    return sim.ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        return bench(argc >= 3 ? std::atoi(argv[2]) : 8, argc >= 4 ? argv[3] : nullptr);
    }
    if (argc >= 5 && std::strcmp(argv[1], "--trace") == 0) {
        Trace tr;
        tr.fp = std::fopen(argv[2], "w");
        if (!tr.fp) return 2;
        DriverTotals tot;
        int bad = 0;
        const uint64_t s0 = std::strtoull(argv[3], nullptr, 10), s1 = std::strtoull(argv[4], nullptr, 10);
        for (uint64_t seed = s0; seed < s1; ++seed) bad += run_driver_seed(seed, tr, tot);
        std::fclose(tr.fp);
        std::printf("trace seeds %" PRIu64 "..%" PRIu64 ": %zu lines, digest %016" PRIx64 ", data check failures %d\n",
                    s0, s1, tr.lines, tr.digest, bad);
        return bad ? 1 : 0;
    }
#ifndef PREFIX_EVICT_PUBLIC_API_ONLY
    if (test_chain_pack_ids_fixed_cases() != 0) return 1;
    if (test_chain_pack_ids_matches_replaced_logic() != 0) return 1;
#endif
    if (test_ram_full_prefill_pattern() != 0) return 1;
    if (test_driver_self_checks() != 0) return 1;
#ifndef INK4060_TEST_BASE_TREE
    if (test_driver_host_switch_variants() != 0) return 1;
#endif
    std::printf("\nALL PREFIX-CACHE EVICTION TESTS PASSED\n");
    return 0;
}
