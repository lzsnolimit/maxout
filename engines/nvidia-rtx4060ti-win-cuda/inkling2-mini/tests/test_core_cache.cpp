#include "engine/draft_policy.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "format/ik4060_loader.hpp"
#include "server/protocol_utils.hpp"
#include "test_config_fixture.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static void fill_pattern(void* ptr, size_t bytes, uint64_t seed) {
    auto* p = static_cast<uint8_t*>(ptr);
    uint64_t x = seed ^ 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        p[i] = static_cast<uint8_t>(x & 0xffu);
    }
}

static bool verify_pattern(const void* ptr, size_t bytes, uint64_t seed) {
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

static int test_config_and_visit_plan(const std::string& config_path) {
    InklingConfig cfg;
    std::string err;
    CHECK(test_fixture::load_test_config(config_path, cfg, nullptr, &err));
    CHECK(cfg.hidden_size == 2304);
    CHECK(cfg.num_hidden_layers == 24);
    CHECK(cfg.num_visits() == 48);
    CHECK(cfg.num_global_visits == 8);
    CHECK(cfg.num_local_visits == 40);
    CHECK(cfg.num_attn_res_blocks == 8);
    CHECK(cfg.unpadded_vocab_size == 200058);
    CHECK(cfg.eos_token_id == 200006);
    CHECK(cfg.mtp.enabled);
    CHECK(cfg.mtp.block_size == 8);

    // Verify exact global visit indices and physical layer mapping
    const int expected_global_visits[8] = {5, 11, 17, 23, 29, 35, 41, 47};
    const int expected_global_phys[8] = {5, 11, 17, 11, 17, 11, 17, 23};
    int gi = 0;
    for (const auto& v : cfg.visits) {
        if (v.is_global) {
            CHECK(gi < 8);
            CHECK(v.visit_id == expected_global_visits[gi]);
            CHECK(v.physical_layer == expected_global_phys[gi]);
            CHECK(v.global_visit_idx == gi);
            ++gi;
        }
        // Core controller check
        const bool want_ctrl = (v.visit_id >= 18 && v.visit_id <= 41);
        CHECK(v.uses_controller == want_ctrl);
        if (v.visit_id >= 18 && v.visit_id <= 29) {
            CHECK(v.pass_idx == 1);
            CHECK(v.msg_bank0_block == 1 && v.msg_bank1_block == 2);
        }
        if (v.visit_id >= 30 && v.visit_id <= 41) {
            CHECK(v.pass_idx == 2);
            CHECK(v.msg_bank0_block == 3 && v.msg_bank1_block == 4);
        }
    }
    CHECK(gi == 8);

    // DSpark taps at visits 5, 23, 41
    CHECK(cfg.visits[5].drafter_tap_idx == 0);
    CHECK(cfg.visits[23].drafter_tap_idx == 1);
    CHECK(cfg.visits[41].drafter_tap_idx == 2);
    CHECK(cfg.visits[0].drafter_tap_idx == -1);
    CHECK(cfg.visits[47].drafter_tap_idx == -1);

    // Refusal tests: is_varloop=true, wrong model_type, type mismatches, and mtp_config:null acceptance
    InklingConfig bad;
    std::string bad_err;
    CHECK(!InklingConfig::parse_from_json_str(
        R"({"model_type":"inkling2_loop","text_config":{"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":true}}})",
        bad, &bad_err));
    CHECK(!InklingConfig::parse_from_json_str(
        R"({"model_type":"inkling2_loop","text_config":{"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":1}}})",
        bad, &bad_err));
    CHECK(!InklingConfig::parse_from_json_str(
        R"({"model_type":"inkling2_loop","text_config":{"loop_config":{"core_start":"bad","core_end":18}}})",
        bad, &bad_err));
    CHECK(!InklingConfig::parse_from_json_str(
        R"({"model_type":"inkling2_loop","text_config":{"loop_config":{"core_start":5,"core_end":17}}})",
        bad, &bad_err));
    CHECK(!InklingConfig::parse_from_json_str(R"({"model_type":"inkling2"})", bad, &bad_err));

    InklingConfig no_mtp;
    CHECK(InklingConfig::parse_from_json_str(R"({"model_type":"inkling2_loop","mtp_config":null})", no_mtp, &bad_err));
    CHECK(!no_mtp.mtp.enabled);

    std::printf("[PASS] test_config_and_visit_plan (48 visits, 8 global, 40 local, refusals OK)\n");
    return 0;
}

static int test_dynamic_kv_pool_and_rewind(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);
    CHECK(layout.bytes_per_token_per_visit() == 1664);
    CHECK(layout.global_block_bytes() == 212992);
    CHECK(layout.conv_state_bytes == 3833856);
    // 128K global KV = 8192 blocks * 212992 B = 1,744,830,464 B (1.625 GiB)
    CHECK(8192ULL * layout.global_block_bytes() == 1744830464ULL);

    auto backend = std::make_shared<HostMemoryBackend>();
    const size_t pool_blocks = 128;  // 2048 tokens total
    DynamicKvPool pool(layout, pool_blocks * layout.global_block_bytes(), 8, backend);
    CHECK(pool.stats().total_vram_blocks == 128);
    CHECK(pool.stats().free_vram_blocks == 128);

    // Scenario A: 1 sequence uses 100% of pool (2048 tokens) with zero fixed --parallel waste
    SequenceKvState s1;
    s1.seq_id = 1;
    s1.local_slot_id = pool.acquire_local_slot();
    CHECK(s1.local_slot_id >= 0);
    CHECK(s1.ensure_capacity(pool, 2048));
    s1.num_tokens = 2048;
    CHECK(pool.stats().free_vram_blocks == 0);
    s1.release_all(pool);
    CHECK(pool.stats().free_vram_blocks == 128);
    CHECK(pool.stats().active_local_slots == 0);

    // Scenario B: 8 concurrent sequences share the exact same pool (256 tokens each)
    std::vector<SequenceKvState> seqs(8);
    for (int i = 0; i < 8; ++i) {
        seqs[i].seq_id = static_cast<uint64_t>(100 + i);
        seqs[i].local_slot_id = pool.acquire_local_slot();
        CHECK(seqs[i].local_slot_id >= 0);
        CHECK(seqs[i].ensure_capacity(pool, 256));
        seqs[i].num_tokens = 256;
    }
    CHECK(pool.stats().free_vram_blocks == 0);
    CHECK(pool.stats().active_local_slots == 8);
    // 9th sequence cannot allocate a block (clean OOM, no corruption)
    SequenceKvState s9;
    CHECK(!s9.ensure_capacity(pool, 16));
    CHECK(pool.acquire_local_slot() == -1);

    for (auto& s : seqs) s.release_all(pool);
    CHECK(pool.stats().free_vram_blocks == 128);
    CHECK(pool.stats().active_local_slots == 0);

    // Scenario C: Speculative Block-8 rewind (KV block truncation + ShortConv state restore)
    SequenceKvState spec;
    spec.seq_id = 200;
    spec.local_slot_id = pool.acquire_local_slot();
    CHECK(spec.ensure_capacity(pool, 60));
    spec.num_tokens = 60;
    CHECK(spec.global_blocks.size() == 4);
    auto* slot = pool.local_slot(spec.local_slot_id);
    fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xCAFEBABEULL);
    pool.backup_conv_state(spec.local_slot_id);

    // Draft 8 tokens -> 68 tokens (allocates 5th block) and mutates conv_state
    CHECK(spec.ensure_capacity(pool, 68));
    spec.num_tokens = 68;
    CHECK(spec.global_blocks.size() == 5);
    fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xDEADBEEFULL);

    // Reject 6 tokens -> rewind to 62 tokens (4 blocks) and restore conv backup
    spec.rewind_to(pool, 62);
    pool.restore_conv_state(spec.local_slot_id);
    CHECK(spec.global_blocks.size() == 4);
    CHECK(spec.num_tokens == 62);
    CHECK(verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xCAFEBABEULL));
    spec.release_all(pool);
    CHECK(pool.stats().free_vram_blocks == 128);

    std::printf("[PASS] test_dynamic_kv_pool_and_rewind (1x2048, 8x256 dynamic, DSpark rewind OK)\n");
    return 0;
}

static int test_cross_request_system_prompt_reuse(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);
    auto backend = std::make_shared<HostMemoryBackend>();
    DynamicKvPool pool(layout, 128 * layout.global_block_bytes(), 4, backend);
    PrefixCache cache(pool, 512ULL * 1024 * 1024);

    // Build shared 512-token system prompt + two distinct independent user queries
    std::vector<int32_t> sys_prompt(512);
    for (int i = 0; i < 512; ++i) sys_prompt[i] = 1000 + i;

    // Request A computes system prompt and checkpoints at token 512
    SequenceKvState reqA;
    reqA.seq_id = 1;
    reqA.local_slot_id = pool.acquire_local_slot();
    CHECK(reqA.ensure_capacity(pool, 512));
    reqA.num_tokens = 512;

    for (size_t b = 0; b < reqA.global_blocks.size(); ++b) {
        fill_pattern(pool.vram_block_ptr(reqA.global_blocks[b]), layout.global_block_bytes(), 0x1000ULL + b);
    }
    auto* slotA = pool.local_slot(reqA.local_slot_id);
    fill_pattern(slotA->conv_state_vram, layout.conv_state_bytes, 0xAAA111ULL);
    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t visit_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
    for (int lv = 0; lv < layout.num_local_visits; ++lv) {
        fill_pattern(static_cast<uint8_t*>(slotA->swa_rings_vram) + lv * visit_stride,
                     512 * tok_bytes, 0x2000ULL + static_cast<uint64_t>(lv));
    }

    const int saved = cache.insert_checkpoint(sys_prompt, reqA);
    CHECK(saved == 512);
    CHECK(pool.stats().used_vram_blocks == 32);

    // Request B (independent request while A is still active!) sends [sys_prompt + userB]
    std::vector<int32_t> reqB_tokens = sys_prompt;
    for (int i = 0; i < 48; ++i) reqB_tokens.push_back(9000 + i);

    SequenceKvState reqB;
    reqB.seq_id = 2;
    reqB.local_slot_id = pool.acquire_local_slot();
    const PrefixAcquireResult resB = cache.acquire_prefix(reqB_tokens, reqB);
    CHECK(resB.reused_tokens == 512);
    CHECK(resB.vram_hit_blocks == 32);
    CHECK(resB.ram_promoted_blocks == 0);
    CHECK(resB.restored_checkpoint);
    CHECK(reqB.global_blocks == reqA.global_blocks);  // CoW zero-duplication sharing!
    CHECK(pool.stats().used_vram_blocks == 32);       // Still only 32 VRAM blocks used!
    CHECK(pool.block_refcount(reqB.global_blocks[0]) == 3);  // cache + reqA + reqB

    // Verify bit-exact SWA + ShortConv restoration in reqB's active slot
    auto* slotB = pool.local_slot(reqB.local_slot_id);
    CHECK(verify_pattern(slotB->conv_state_vram, layout.conv_state_bytes, 0xAAA111ULL));
    for (int lv = 0; lv < layout.num_local_visits; ++lv) {
        CHECK(verify_pattern(static_cast<uint8_t*>(slotB->swa_rings_vram) + lv * visit_stride,
                             512 * tok_bytes, 0x2000ULL + static_cast<uint64_t>(lv)));
    }

    const BlockId shared_blk0 = reqB.global_blocks[0];
    reqA.release_all(pool);
    reqB.release_all(pool);
    CHECK(pool.block_refcount(shared_blk0) == 1);  // still held by PrefixCache

    std::printf("[PASS] test_cross_request_system_prompt_reuse (reused=512, CoW refcount=3->1, bit-exact SWA+Conv)\n");
    return 0;
}

static int test_ram_parking_and_promotion(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);
    auto backend = std::make_shared<HostMemoryBackend>();
    // Tight VRAM pool: 64 blocks (1024 tokens) -> holds at most 2 sessions of 512 tokens in VRAM
    DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
    // Host RAM budget: 256 MiB -> easily parks multiple sessions + checkpoints
    PrefixCache cache(pool, 256ULL * 1024 * 1024);

    auto make_session = [&](int session_tag, std::vector<int32_t>& out_toks) -> bool {
        out_toks.resize(512);
        for (int i = 0; i < 512; ++i) out_toks[i] = session_tag * 10000 + i;

        SequenceKvState seq;
        seq.seq_id = static_cast<uint64_t>(session_tag);
        seq.local_slot_id = pool.acquire_local_slot();
        if (seq.local_slot_id < 0) return false;
        if (!seq.ensure_capacity(pool, 512)) {
            // Pressure-driven eviction from VRAM to pinned RAM!
            cache.evict_vram_to_ram(32);
            if (!seq.ensure_capacity(pool, 512)) {
                seq.release_all(pool);
                return false;
            }
        }
        seq.num_tokens = 512;
        for (size_t b = 0; b < 32; ++b) {
            fill_pattern(pool.vram_block_ptr(seq.global_blocks[b]), layout.global_block_bytes(),
                         static_cast<uint64_t>(session_tag) * 1000ULL + b);
        }
        auto* slot = pool.local_slot(seq.local_slot_id);
        fill_pattern(slot->conv_state_vram, layout.conv_state_bytes,
                     static_cast<uint64_t>(session_tag) * 7777ULL);
        const size_t tok_bytes = layout.bytes_per_token_per_visit();
        const size_t visit_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            fill_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + lv * visit_stride,
                         512 * tok_bytes, static_cast<uint64_t>(session_tag) * 3333ULL + lv);
        }
        if (cache.insert_checkpoint(out_toks, seq) != 512) {
            seq.release_all(pool);
            return false;
        }
        seq.release_all(pool);
        return true;
    };

    std::vector<int32_t> s1_toks, s2_toks, s3_toks;
    CHECK(make_session(1, s1_toks));
    CHECK(make_session(2, s2_toks));
    CHECK(pool.stats().free_vram_blocks == 0);
    CHECK(cache.stats().vram_blocks_cached == 64);
    CHECK(cache.stats().ram_blocks_parked == 0);

    // Session 3 forces Session 1 (oldest LRU) to park to RAM
    CHECK(make_session(3, s3_toks));
    CHECK(cache.stats().ram_blocks_parked == 32);
    CHECK(cache.stats().vram_blocks_cached == 64);
    CHECK(cache.stats().total_vram_to_ram_parks == 32);

    // Session 1 returns for Turn 2 -> automatically promotes 32 blocks from RAM back to VRAM!
    std::vector<int32_t> s1_turn2 = s1_toks;
    for (int i = 0; i < 32; ++i) s1_turn2.push_back(55555 + i);

    SequenceKvState s1_resume;
    s1_resume.seq_id = 101;
    s1_resume.local_slot_id = pool.acquire_local_slot();
    const PrefixAcquireResult res = cache.acquire_prefix(s1_turn2, s1_resume);
    CHECK(res.reused_tokens == 512);
    CHECK(res.ram_promoted_blocks == 32);
    CHECK(res.restored_checkpoint);
    CHECK(cache.stats().total_ram_to_vram_promotions == 32);

    // Verify 100% bit-exact integrity of promoted global KV blocks + SWA + ShortConv!
    for (size_t b = 0; b < 32; ++b) {
        CHECK(verify_pattern(pool.vram_block_ptr(s1_resume.global_blocks[b]),
                             layout.global_block_bytes(), 1000ULL + b));
    }
    auto* slot = pool.local_slot(s1_resume.local_slot_id);
    CHECK(verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, 7777ULL));
    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t visit_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;
    for (int lv = 0; lv < layout.num_local_visits; ++lv) {
        CHECK(verify_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + lv * visit_stride,
                             512 * tok_bytes, 3333ULL + lv));
    }

    s1_resume.release_all(pool);
    CHECK(cache.stats().ram_used_bytes <= cache.stats().ram_budget_bytes);

    std::printf("[PASS] test_ram_parking_and_promotion (32 blocks parked & promoted bit-exact!)\n");
    return 0;
}

static int bench_step1_baseline(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);
    auto backend = std::make_shared<HostMemoryBackend>();
    // 2048-token VRAM pool + 512 MiB RAM parking
    DynamicKvPool pool(layout, 128 * layout.global_block_bytes(), 2, backend);
    PrefixCache cache(pool, 512ULL * 1024 * 1024);

    // Benchmark 1024-token full-SWA checkpoint insert, RAM park, and Turn-2 RAM->VRAM promote
    std::vector<int32_t> prompt(1024);
    for (int i = 0; i < 1024; ++i) prompt[i] = 42 + i;

    SequenceKvState seq;
    seq.seq_id = 1;
    seq.local_slot_id = pool.acquire_local_slot();
    CHECK(seq.ensure_capacity(pool, 1024));
    seq.num_tokens = 1024;

    auto t0 = std::chrono::steady_clock::now();
    const int saved = cache.insert_checkpoint(prompt, seq);
    auto t1 = std::chrono::steady_clock::now();
    CHECK(saved == 1024);
    seq.release_all(pool);

    auto t2 = std::chrono::steady_clock::now();
    const size_t parked = cache.park_prefix_to_ram(prompt);
    auto t3 = std::chrono::steady_clock::now();
    CHECK(parked == 64);

    SequenceKvState seq2;
    seq2.seq_id = 2;
    seq2.local_slot_id = pool.acquire_local_slot();
    auto t4 = std::chrono::steady_clock::now();
    const auto res = cache.acquire_prefix(prompt, seq2);
    auto t5 = std::chrono::steady_clock::now();
    CHECK(res.reused_tokens == 1024 && res.ram_promoted_blocks == 64);
    seq2.release_all(pool);

    // Benchmark prefix lookup hashing throughput (16K tokens = 1024 blocks)
    std::vector<int32_t> tok16k(16384, 7);
    auto h0 = std::chrono::steady_clock::now();
    volatile uint64_t sink = 0;
    for (int it = 0; it < 100; ++it) {
        uint64_t h = 0;
        for (size_t b = 0; b < 1024; ++b) h = hash_token_block(h, tok16k.data() + b * 16);
        sink = h;
    }
    auto h1 = std::chrono::steady_clock::now();
    (void)sink;

    const double ckpt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double park_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double prom_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    const double hash16k_us = std::chrono::duration<double, std::micro>(h1 - h0).count() / 100.0;

    const double ckpt_mib = (layout.local_ring_full_bytes() + layout.conv_state_bytes) / (1024.0 * 1024.0);
    const double gkv_mib = (64.0 * layout.global_block_bytes()) / (1024.0 * 1024.0);

    std::printf("\n=== STEP 1 PRIORITY-B CACHE ENGINE BASELINE (HostMemoryBackend) ===\n");
    std::printf("Global KV geometry  : %zu B/block (%.1f KiB/tok, 128K = %.3f GiB)\n",
                layout.global_block_bytes(),
                layout.global_block_bytes() / 16.0 / 1024.0,
                (8192.0 * layout.global_block_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Hybrid Checkpoint   : %.2f MiB (SWA-1024 %.2f MiB + ShortConv %.2f MiB)\n",
                ckpt_mib,
                layout.local_ring_full_bytes() / (1024.0 * 1024.0),
                layout.conv_state_bytes / (1024.0 * 1024.0));
    std::printf("16K Prefix Hash     : %.2f us (1024 blocks)\n", hash16k_us);
    std::printf("1K Checkpoint Save  : %.2f ms (%.2f GB/s host)\n", ckpt_ms, (ckpt_mib / 1024.0) / (ckpt_ms * 1e-3));
    std::printf("1K Global Park->RAM : %.2f ms (%.2f MiB, %.2f GB/s host)\n", park_ms, gkv_mib, (gkv_mib / 1024.0) / (park_ms * 1e-3));
    std::printf("1K Promote+Restore  : %.2f ms (%.2f MiB total, %.2f GB/s host)\n",
                prom_ms, (gkv_mib + ckpt_mib), ((gkv_mib + ckpt_mib) / 1024.0) / (prom_ms * 1e-3));
    return 0;
}

// Counting MemoryBackend that simulates OOM on the Nth alloc_vram call to test exception safety.
class FailingBackend final : public MemoryBackend {
public:
    explicit FailingBackend(int fail_after) : fail_after_(fail_after) {}
    void* alloc_vram(size_t bytes) override {
        if (++alloc_calls_ > fail_after_) return nullptr;
        void* p = inner_.alloc_vram(bytes);
        if (p) ++live_vram_;
        return p;
    }
    void free_vram(void* ptr) override {
        if (ptr) {
            --live_vram_;
            inner_.free_vram(ptr);
        }
    }
    void* alloc_pinned_ram(size_t bytes) override { return inner_.alloc_pinned_ram(bytes); }
    void free_pinned_ram(void* ptr) override { inner_.free_pinned_ram(ptr); }
    void copy_d2h(void* d, const void* s, size_t b) override { inner_.copy_d2h(d, s, b); }
    void copy_h2d(void* d, const void* s, size_t b) override { inner_.copy_h2d(d, s, b); }
    void copy_d2d(void* d, const void* s, size_t b) override { inner_.copy_d2d(d, s, b); }
    void zero_vram(void* p, size_t b) override { inner_.zero_vram(p, b); }

    int live_vram() const { return live_vram_; }

private:
    HostMemoryBackend inner_;
    int fail_after_ = 0;
    int alloc_calls_ = 0;
    int live_vram_ = 0;
};

static int test_cache_edge_cases_and_oom_safety(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);

    // 1. DynamicKvPool constructor OOM exception safety (zero leaked VRAM allocations)
    {
        auto fb = std::make_shared<FailingBackend>(4);  // succeeds on slab + 1st slot, fails mid-2nd slot
        bool threw = false;
        try {
            DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 3, fb);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(fb->live_vram() == 0);
    }

    // 2. Unaligned insert_checkpoint (num_tokens=520) MUST be refused so mismatched SWA/ShortConv is never stored
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
        PrefixCache cache(pool, 256ULL * 1024 * 1024);
        std::vector<int32_t> toks(520);
        for (int i = 0; i < 520; ++i) toks[i] = i + 1;
        SequenceKvState seq;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 520));
        seq.num_tokens = 520;
        CHECK(cache.insert_checkpoint(toks, seq) == 0);
        seq.release_all(pool);
        CHECK(pool.stats().used_vram_blocks == 0);
        CHECK(cache.stats().cached_nodes == 0);
    }

    // 3. RAM budget smaller than single HybridCheckpoint MUST NOT leak VRAM blocks or corrupt existing cache
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
        PrefixCache cache(pool, 16ULL * 1024 * 1024);  // < 68.66 MiB 1K checkpoint
        std::vector<int32_t> toks(1024);
        for (int i = 0; i < 1024; ++i) toks[i] = i + 100;
        SequenceKvState seq;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 1024));
        seq.num_tokens = 1024;
        CHECK(cache.insert_checkpoint(toks, seq) == 0);
        seq.release_all(pool);
        CHECK(pool.stats().used_vram_blocks == 0);
        CHECK(cache.stats().cached_nodes == 0);
        CHECK(cache.stats().ram_used_bytes == 0);
    }

    // 4. Deepest-first eviction preserves shared System Prompt root in VRAM (parks leaf block 31 first!)
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
        PrefixCache cache(pool, 256ULL * 1024 * 1024);
        std::vector<int32_t> toks(512);
        for (int i = 0; i < 512; ++i) toks[i] = i + 200;
        SequenceKvState seq;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 512));
        seq.num_tokens = 512;
        const BlockId root_blk = seq.global_blocks[0];
        const BlockId leaf_blk = seq.global_blocks[31];
        CHECK(cache.insert_checkpoint(toks, seq) == 512);
        seq.release_all(pool);
        CHECK(cache.evict_vram_to_ram(1) == 1);
        CHECK(pool.block_refcount(root_blk) == 1);  // root stays hot in VRAM!
        CHECK(pool.block_refcount(leaf_blk) == 0);  // deepest leaf parked to RAM!
    }

    // 5. Zero spare RAM budget: evict_vram_to_ram(32) drops all 32 blocks cleanly (no wedge, exact count)
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
        const size_t ckpt_512 = layout.local_ring_bytes_for_len(512) + layout.conv_state_bytes;
        PrefixCache cache(pool, ckpt_512);
        std::vector<int32_t> toks(512);
        for (int i = 0; i < 512; ++i) toks[i] = i + 300;
        SequenceKvState seq;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 512));
        seq.num_tokens = 512;
        CHECK(cache.insert_checkpoint(toks, seq) == 512);
        seq.release_all(pool);
        CHECK(cache.evict_vram_to_ram(32) == 32);
        CHECK(pool.stats().used_vram_blocks == 0);
        CHECK(cache.stats().ram_used_bytes <= cache.stats().ram_budget_bytes);
    }

    // 6. evict_ram_lru never wedges even when RAM-parked ancestors have VRAM-only leaf children
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 64 * layout.global_block_bytes(), 2, backend);
        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        std::vector<int32_t> toksA(32);
        for (int i = 0; i < 32; ++i) toksA[i] = 1000 + i;
        SequenceKvState seqA;
        seqA.local_slot_id = pool.acquire_local_slot();
        CHECK(seqA.ensure_capacity(pool, 32));
        seqA.num_tokens = 32;
        CHECK(cache.insert_checkpoint(toksA, seqA) == 32);
        seqA.release_all(pool);
        CHECK(cache.park_prefix_to_ram(toksA) == 2);

        // Extend with child prefix toksB (48 tokens) in VRAM, then evict ALL RAM
        std::vector<int32_t> toksB = toksA;
        for (int i = 0; i < 16; ++i) toksB.push_back(2000 + i);
        SequenceKvState seqB;
        seqB.local_slot_id = pool.acquire_local_slot();
        CHECK(seqB.ensure_capacity(pool, 48));
        seqB.num_tokens = 48;
        CHECK(cache.insert_checkpoint(toksB, seqB) == 48);
        seqB.release_all(pool);

        const size_t before_ram = cache.stats().ram_used_bytes;
        CHECK(before_ram > 0);
        const size_t freed = cache.evict_ram_lru(before_ram);
        CHECK(freed == before_ram);
        CHECK(cache.stats().ram_used_bytes == 0);
    }

    std::printf("[PASS] test_cache_edge_cases_and_oom_safety (all 6 edge cases & OOM zero-leak OK)\n");
    return 0;
}

static int test_prefix_cache_multithreaded_stress(const InklingConfig& cfg) {
    const KvLayout layout = KvLayout::from_config(cfg);
    auto backend = std::make_shared<HostMemoryBackend>();
    // Tight 48-block VRAM pool & 128 MiB RAM budget shared across 4 concurrent threads
    DynamicKvPool pool(layout, 48 * layout.global_block_bytes(), 4, backend);
    PrefixCache cache(pool, 128ULL * 1024 * 1024);

    // 4 distinct 128-token prompts (8 blocks each; 4 * 8 = 32 blocks + shared sys prompt 64 tokens)
    std::vector<int32_t> sys(64);
    for (int i = 0; i < 64; ++i) sys[i] = 7000 + i;

    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<int32_t> prompt = sys;
            for (int i = 0; i < 64; ++i) prompt.push_back(10000 * (tid + 1) + i);

            for (int iter = 0; iter < 40; ++iter) {
                SequenceKvState seq;
                seq.seq_id = static_cast<uint64_t>(tid * 1000 + iter);
                seq.local_slot_id = pool.acquire_local_slot();
                if (seq.local_slot_id < 0) continue;

                auto res = cache.acquire_prefix(prompt, seq);
                if (res.reused_tokens == 0) {
                    if (!seq.ensure_capacity(pool, 128)) {
                        cache.evict_vram_to_ram(16);
                        if (!seq.ensure_capacity(pool, 128)) {
                            seq.release_all(pool);
                            continue;
                        }
                    }
                    seq.num_tokens = 128;
                    for (size_t b = 0; b < seq.global_blocks.size(); ++b) {
                        fill_pattern(pool.vram_block_ptr(seq.global_blocks[b]), layout.global_block_bytes(),
                                     static_cast<uint64_t>(tid) * 100ULL + b);
                    }
                    cache.insert_checkpoint(prompt, seq);
                } else {
                    if (res.reused_tokens != 64 && res.reused_tokens != 128) {
                        failed.store(true);
                    }
                }

                if ((iter % 7) == 0) {
                    cache.evict_vram_to_ram(4);
                }
                seq.release_all(pool);
                if ((iter % 5) == 0) {
                    cache.park_prefix_to_ram(prompt);
                }
                if (cache.stats().ram_used_bytes > cache.stats().ram_budget_bytes) {
                    failed.store(true);
                }
            }
        });
    }
    for (auto& th : workers) th.join();
    CHECK(!failed.load());
    CHECK(pool.stats().active_local_slots == 0);
    CHECK(cache.stats().ram_used_bytes <= cache.stats().ram_budget_bytes);

    std::printf("[PASS] test_prefix_cache_multithreaded_stress (4 threads x 40 iters, zero leaks/races)\n");
    return 0;
}

static int test_ik4060_loader_roundtrip(const std::string& cfg_path) {
    // Build a miniature valid .ik4060 file exercising ALL 4 slabs (GPU_NORMAL, GPU_L2, GPU_DRAFTER, HOST_PINNED)
    std::string cfg_str;
    if (!cfg_path.empty()) {
        std::ifstream cfg_in(cfg_path, std::ios::binary);
        CHECK(static_cast<bool>(cfg_in));
        cfg_str.assign((std::istreambuf_iterator<char>(cfg_in)), std::istreambuf_iterator<char>());
    } else {
        cfg_str = test_fixture::minimal_inkling2_config_json();
    }

    const std::string tmp_path = "test_mini_roundtrip.ik4060";
    auto align_up = [](uint64_t v) { return (v + kIk4060Align - 1) & ~(kIk4060Align - 1); };
    auto write_pad = [&](FILE* fp) {
        uint64_t cur = static_cast<uint64_t>(std::ftell(fp));
        uint64_t nxt = align_up(cur);
        std::vector<uint8_t> z(static_cast<size_t>(nxt - cur), 0);
        if (!z.empty()) std::fwrite(z.data(), 1, z.size(), fp);
    };

    std::vector<uint8_t> pay_norm(512), pay_l2(320), pay_draft(256), pay_host(1024);
    fill_pattern(pay_norm.data(), pay_norm.size(), 0x1111ULL);
    fill_pattern(pay_l2.data(), pay_l2.size(), 0x2222ULL);
    fill_pattern(pay_draft.data(), pay_draft.size(), 0x3333ULL);
    fill_pattern(pay_host.data(), pay_host.size(), 0x4444ULL);

    FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    CHECK(fp != nullptr);
    Ik4060Header hdr{};
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    write_pad(fp);
    hdr.config_json_offset = static_cast<uint64_t>(std::ftell(fp));
    hdr.config_json_bytes = cfg_str.size();
    std::fwrite(cfg_str.data(), 1, cfg_str.size(), fp);
    write_pad(fp);
    hdr.data_offset = static_cast<uint64_t>(std::ftell(fp));

    std::vector<Ik4060TensorEntry> entries;
    auto add_tensor = [&](const char* name, QuantType qt, uint32_t flags, const std::vector<uint8_t>& data, uint64_t sub1) {
        write_pad(fp);
        Ik4060TensorEntry e{};
        std::strncpy(e.name, name, sizeof(e.name) - 1);
        e.qtype = qt;
        e.flags = flags;
        e.ndim = 1;
        e.shape[0] = data.size();
        e.data_offset = static_cast<uint64_t>(std::ftell(fp));
        e.data_bytes = data.size();
        e.sub_offset[0] = 0;
        e.sub_offset[1] = sub1;
        std::fwrite(data.data(), 1, data.size(), fp);
        entries.push_back(e);
    };
    add_tensor("test.gpu.normal", QuantType::Q6_G32, TENSOR_FLAG_GPU_RESIDENT, pay_norm, 256);
    add_tensor("test.gpu.l2", QuantType::BF16, TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_L2_PERSIST, pay_l2, 0);
    add_tensor("mtp.test.drafter", QuantType::Q8_G32, TENSOR_FLAG_GPU_RESIDENT | TENSOR_FLAG_DRAFTER, pay_draft, 128);
    add_tensor("model.llm.embed.weight", QuantType::BF16, TENSOR_FLAG_HOST_PINNED, pay_host, 0);

    write_pad(fp);
    hdr.num_tensors = static_cast<uint32_t>(entries.size());
    hdr.tensor_table_offset = static_cast<uint64_t>(std::ftell(fp));
    std::fwrite(entries.data(), sizeof(Ik4060TensorEntry), entries.size(), fp);
    std::fseek(fp, 0, SEEK_SET);
    std::fwrite(&hdr, sizeof(hdr), 1, fp);
    std::fclose(fp);

    // Load WITH drafter
    auto backend = std::make_shared<HostMemoryBackend>();
    Ik4060ModelWeights w;
    std::string err;
    CHECK(w.load(tmp_path, backend, true, &err));
    CHECK(w.num_tensors() == 4);
    CHECK(w.l2_persist_base() != nullptr && w.l2_persist_bytes() == align_up(pay_l2.size()));
    const LoadedTensor* tn = w.find("test.gpu.normal");
    const LoadedTensor* tl = w.find("test.gpu.l2");
    const LoadedTensor* td = w.find("mtp.test.drafter");
    const LoadedTensor* th = w.find("model.llm.embed.weight");
    CHECK(tn && tl && td && th);
    CHECK(std::memcmp(tn->ptr, pay_norm.data(), pay_norm.size()) == 0);
    CHECK(tn->sub_ptr(1) == tn->ptr + 256);
    CHECK(std::memcmp(tl->ptr, pay_l2.data(), pay_l2.size()) == 0);
    CHECK(std::memcmp(td->ptr, pay_draft.data(), pay_draft.size()) == 0);
    CHECK(std::memcmp(th->ptr, pay_host.data(), pay_host.size()) == 0);

    // Load WITHOUT drafter
    CHECK(w.load(tmp_path, backend, false, &err));
    CHECK(w.num_tensors() == 3);
    CHECK(w.find("mtp.test.drafter") == nullptr);
    CHECK(w.memory_report().gpu_drafter_bytes == 0);
    w.unload();
    std::filesystem::remove(tmp_path);

    std::printf("[PASS] test_ik4060_loader_roundtrip (all 4 slabs, sub_ptr, load_drafter=true/false OK)\n");
    return 0;
}

static int test_virtual_slots_total_context_pool(const InklingConfig& cfg) {
    // Prove ZERO fixed --parallel cap: ONLY 2 resident VRAM execution slots,
    // yet 16 concurrent mixed-length sequences share a 2048-token total context pool bit-exactly!
    const KvLayout layout = KvLayout::from_config(cfg);
    auto backend = std::make_shared<HostMemoryBackend>();
    DynamicKvPool pool(layout, 128 * layout.global_block_bytes(), 2, backend);  // 2048 total tokens, only 2 VRAM slots

    constexpr int N = 16;
    std::vector<SequenceKvState> seqs(N);
    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t visit_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;

    for (int i = 0; i < N; ++i) {
        seqs[i].seq_id = static_cast<uint64_t>(500 + i);
        seqs[i].virtual_slot_id = pool.acquire_virtual_slot();
        CHECK(seqs[i].virtual_slot_id >= 0);
        const int len = 64 + (i % 4) * 32;  // mixed lengths: 64, 96, 128, 160 (sum = 1792 <= 2048!)
        CHECK(seqs[i].ensure_capacity(pool, len));
        ActiveLocalSlot* slot = seqs[i].pin_active_slot(pool);
        CHECK(slot != nullptr);
        seqs[i].num_tokens = len;
        slot->current_pos = len;
        fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xFACE0000ULL + static_cast<uint64_t>(i));
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            fill_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + lv * visit_stride,
                         static_cast<size_t>(len) * tok_bytes,
                         0xBEEF0000ULL + static_cast<uint64_t>(i * 100 + lv));
        }
    }

    CHECK(pool.stats().active_virtual_slots == N);
    CHECK(pool.stats().virtual_slot_swaps >= static_cast<uint64_t>(N - 2));

    // bound_phys_slot: only the 2 most recently pinned sequences own a physical slot; the others are parked.
    for (int i = 0; i < N; ++i) {
        const int ps = pool.bound_phys_slot(seqs[i].virtual_slot_id);
        if (i >= N - 2) {
            CHECK(ps >= 0 && ps == seqs[i].local_slot_id);
        } else {
            CHECK(ps == -1);
        }
    }
    CHECK(pool.bound_phys_slot(-1) == -1);
    CHECK(pool.bound_phys_slot(1 << 20) == -1);
    const int released_vslot = seqs[N - 1].virtual_slot_id;

    // Interleaved verification across all 16 concurrent sequences: every single one restores bit-exactly!
    for (int round = 0; round < 2; ++round) {
        for (int i = 0; i < N; ++i) {
            ActiveLocalSlot* slot = seqs[i].pin_active_slot(pool);
            CHECK(slot != nullptr);
            CHECK(slot->current_pos == seqs[i].num_tokens);
            CHECK(verify_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xFACE0000ULL + static_cast<uint64_t>(i)));
            for (int lv = 0; lv < layout.num_local_visits; ++lv) {
                CHECK(verify_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + lv * visit_stride,
                                     static_cast<size_t>(seqs[i].num_tokens) * tok_bytes,
                                     0xBEEF0000ULL + static_cast<uint64_t>(i * 100 + lv)));
            }
        }
    }

    for (auto& s : seqs) s.release_all(pool);
    CHECK(pool.stats().free_vram_blocks == 128);
    CHECK(pool.stats().active_local_slots == 0);
    CHECK(pool.stats().active_virtual_slots == 0);
    CHECK(pool.stats().virtual_slot_ram_bytes == 0);
    CHECK(pool.bound_phys_slot(released_vslot) == -1);
    std::printf("[PASS] test_virtual_slots_total_context_pool (16 concurrent seqs on 2 VRAM slots, zero --parallel cap, bit-exact swaps=%llu)\n",
                static_cast<unsigned long long>(pool.stats().virtual_slot_swaps));
    return 0;
}

static int test_k4v4_and_tiered_host_kv_pool(const InklingConfig& cfg) {
    // 1. Verify k4v4 exact memory math: 9.0 KiB/tok -> 204,800 tok = 1,800 MiB!
    const KvLayout l4 = KvLayout::from_config(cfg, true);
    CHECK(l4.k4v4);
    CHECK(l4.bytes_per_head_per_token() == 144);
    CHECK(l4.bytes_per_token_per_visit() * static_cast<size_t>(l4.num_global_visits) == 9216);  // 9.0 KiB/tok
    CHECK(l4.global_block_bytes() == 147456);    // 144 KiB / 16-tok block
    CHECK((l4.global_block_bytes() / kKvBlockTokens) * 204800ULL == 1800ULL * 1024ULL * 1024ULL);

    // 2. Verify Two-Tier VRAM + GPU-Mapped Host RAM pool + PrefixCache roundtrip!
    const KvLayout layout = KvLayout::from_config(cfg, false);
    auto backend = std::make_shared<HostMemoryBackend>();
    // 16 VRAM blocks + 16 Host-mapped blocks = 32 blocks total (512 tokens)
    DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 2, backend,
                       16 * layout.global_block_bytes());
    CHECK(pool.vram_block_count() == 16);
    CHECK(pool.stats().total_vram_blocks == 16);
    CHECK(pool.stats().total_host_blocks == 16);
    CHECK(pool.stats().total_blocks() == 32);
    CHECK(pool.stats().max_tokens_capacity() == 512);

    SequenceKvState seq;
    seq.seq_id = 42;
    seq.local_slot_id = pool.acquire_local_slot();
    CHECK(seq.local_slot_id >= 0);
    CHECK(seq.ensure_capacity(pool, 400));  // 25 blocks: 16 VRAM + 9 Host-mapped!
    seq.num_tokens = 400;
    size_t vram_cnt = 0, host_cnt = 0;
    for (size_t i = 0; i < seq.global_blocks.size(); ++i) {
        BlockId b = seq.global_blocks[i];
        if (pool.is_host_block(b)) ++host_cnt;
        else ++vram_cnt;
        fill_pattern(pool.vram_block_ptr(b), layout.global_block_bytes(), 0x770000ULL + i);
    }
    CHECK(vram_cnt == 16);
    CHECK(host_cnt == 9);

    // Park & promote through PrefixCache across both tiers
    PrefixCache cache(pool, 64ULL * 1024 * 1024);
    std::vector<int32_t> toks(400);
    for (int i = 0; i < 400; ++i) toks[i] = 9000 + i;
    CHECK(cache.insert_checkpoint(toks, seq) == 400);
    seq.release_all(pool);

    // Force eviction of all 25 cached blocks to cold RAM
    CHECK(cache.evict_vram_to_ram(25) == 25);
    CHECK(pool.stats().free_blocks() == 32);

    // Re-acquire and verify every single block across Tier-0 and Tier-1 is bit-exact!
    SequenceKvState seq2;
    seq2.seq_id = 43;
    seq2.local_slot_id = pool.acquire_local_slot();
    std::vector<int32_t> toks2 = toks;
    toks2.push_back(12345);
    auto acq = cache.acquire_prefix(toks2, seq2);
    CHECK(acq.reused_tokens == 400);
    CHECK(acq.ram_promoted_blocks == 25);
    for (size_t i = 0; i < 25; ++i) {
        CHECK(verify_pattern(pool.vram_block_ptr(seq2.global_blocks[i]),
                             layout.global_block_bytes(), 0x770000ULL + i));
    }
    seq2.release_all(pool);

    std::printf("[PASS] test_k4v4_and_tiered_host_kv_pool (k4v4=9.0 KiB/tok, 204800 tok=1800 MiB, Tier0+Tier1 PrefixCache bit-exact)\n");
    return 0;
}

static int test_tiered_vram_priority_over_host_spill(const InklingConfig& cfg) {
    // Regression test: when Tier-0 VRAM is full of IDLE cached prefixes from Req1,
    // Req2 MUST evict Req1's idle Tier-0 blocks to cold PrefixCache RAM and receive
    // 100% Tier-0 VRAM blocks (0 slow PCIe Host blocks), only touching Tier-1 Host
    // when an active in-flight sequence genuinely exceeds Tier-0 VRAM!
    const KvLayout layout = KvLayout::from_config(cfg, false);
    auto backend = std::make_shared<HostMemoryBackend>();
    // 16 Tier-0 VRAM blocks (256 tok) + 32 Tier-1 Host blocks (512 tok)
    DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 2, backend,
                       32 * layout.global_block_bytes());
    PrefixCache cache(pool, 128ULL * 1024 * 1024);

    // Req1: 224 tokens (14 blocks) -> fits 100% in Tier-0 VRAM, then caches & finishes
    std::vector<int32_t> req1_toks(224);
    for (int i = 0; i < 224; ++i) req1_toks[i] = 1000 + i;
    SequenceKvState s1;
    s1.seq_id = 1;
    s1.local_slot_id = pool.acquire_local_slot();
    CHECK(cache.ensure_seq_capacity(s1, 224));
    s1.num_tokens = 224;
    for (BlockId b : s1.global_blocks) CHECK(!pool.is_host_block(b));
    CHECK(cache.insert_checkpoint(req1_toks, s1) == 224);
    s1.release_all(pool);
    CHECK(pool.stats().used_vram_blocks == 14);
    CHECK(pool.stats().used_host_blocks == 0);

    // Req2: 224 tokens (disjoint prompt!) -> MUST evict Req1's idle VRAM blocks to RAM and get 0 Host blocks!
    SequenceKvState s2;
    s2.seq_id = 2;
    s2.local_slot_id = pool.acquire_local_slot();
    CHECK(cache.ensure_seq_capacity(s2, 224));
    s2.num_tokens = 224;
    size_t s2_host_blks = 0;
    for (BlockId b : s2.global_blocks) {
        if (pool.is_host_block(b)) ++s2_host_blks;
    }
    CHECK(s2_host_blks == 0);
    CHECK(cache.stats().ram_blocks_parked >= 12);

    // Now grow Req2 to 320 tokens (20 blocks > 16 Tier-0 VRAM blocks): ONLY the 4 excess blocks spill to Tier-1 Host!
    CHECK(cache.ensure_seq_capacity(s2, 320));
    size_t s2_vram = 0, s2_host = 0;
    for (BlockId b : s2.global_blocks) {
        if (pool.is_host_block(b)) ++s2_host;
        else ++s2_vram;
    }
    CHECK(s2_vram == 16);
    CHECK(s2_host == 4);
    s2.release_all(pool);

    std::printf("[PASS] test_tiered_vram_priority_over_host_spill (Req2 got 14/14 Tier-0 VRAM, 0 Host; overflow 16 VRAM + 4 Host)\n");
    return 0;
}

static std::filesystem::path make_temp_ssd_dir(const std::string& suffix_utf8) {
    namespace fs = std::filesystem;
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path base = fs::temp_directory_path();
    std::string name = "ink4060_ut_" + std::to_string(now_ns) + "_" + suffix_utf8;
#if defined(_WIN32)
    fs::path p = base / fs::u8path(name);
#else
    fs::path p = base / fs::path(name);
#endif
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

static std::string path_to_utf8_str(const std::filesystem::path& p) {
#if defined(_WIN32)
    auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
#else
    return p.string();
#endif
}

static uint64_t dir_bin_bytes(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    uint64_t total = 0;
    std::error_code ec;
    for (const auto& de : fs::recursive_directory_iterator(root, ec)) {
        if (de.is_regular_file(ec) && de.path().extension() == ".bin") {
            total += de.file_size(ec);
        }
    }
    return total;
}

static bool flip_one_byte_near_end(const std::filesystem::path& file_path, size_t back_offset) {
    std::fstream f(file_path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    if (sz <= static_cast<std::streamoff>(back_offset)) return false;
    const auto pos = sz - static_cast<std::streamoff>(back_offset);
    f.seekg(pos, std::ios::beg);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x55;
    f.seekp(pos, std::ios::beg);
    f.write(&b, 1);
    f.flush();
    return static_cast<bool>(f);
}

static int test_ssd_pack_read_write_and_bitflip_detection(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout = KvLayout::from_config(cfg, true);  // k4v4 compact for fast unit tests
    const fs::path root = make_temp_ssd_dir("bitflip");
    const std::string root_str = path_to_utf8_str(root);
    const SsdNamespaceKey ns = compute_ssd_namespace_key(0x123456789ABCDEF0ULL, 0x0FEDCBA987654321ULL, layout);

    std::vector<int32_t> prompt(64);
    for (int i = 0; i < 64; ++i) prompt[i] = 9000 + i;

    const size_t tok_bytes = layout.bytes_per_token_per_visit();
    const size_t visit_stride = static_cast<size_t>(layout.sliding_window) * tok_bytes;

    // 1. Writer session: populate 4 blocks + HybridCheckpoint + DSpark checkpoint on SSD
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        std::string err;
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout, &err));

        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        CHECK(cache.attach_ssd_store(ssd, true) == 0);

        SequenceKvState seq;
        seq.seq_id = 1;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 64));
        seq.num_tokens = 64;
        for (size_t b = 0; b < 4; ++b) {
            fill_pattern(pool.vram_block_ptr(seq.global_blocks[b]), layout.global_block_bytes(), 0x55D000ULL + b);
        }
        ActiveLocalSlot* slot = pool.local_slot(seq.local_slot_id);
        slot->current_pos = 64;
        fill_pattern(slot->conv_state_vram, layout.conv_state_bytes, 0xC0A70001ULL);
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            fill_pattern(static_cast<uint8_t*>(slot->swa_rings_vram) + lv * visit_stride,
                         64ULL * tok_bytes, 0x5AA00000ULL + static_cast<uint64_t>(lv));
        }

        CHECK(cache.insert_checkpoint(prompt, seq) == 64);
        seq.release_all(pool);

        // Also persist a DSpark checkpoint for the same prefix hash
        std::vector<uint16_t> f_rnn(64);
        for (size_t i = 0; i < f_rnn.size(); ++i) f_rnn[i] = static_cast<uint16_t>(0x3C00u + i);
        std::vector<uint8_t> local_rings(4096), global_blks(8192);
        fill_pattern(local_rings.data(), local_rings.size(), 0xD5A1ULL);
        fill_pattern(global_blks.data(), global_blks.size(), 0xD5A2ULL);
        CHECK(ssd->write_dspark_checkpoint(0xDEAD1234ULL, 0, 64, 64, 2048,
                                           f_rnn.data(), f_rnn.size(),
                                           local_rings.data(), local_rings.size(),
                                           global_blks.data(), global_blks.size()));
        ssd->flush();
        CHECK(ssd->stats().stored_blocks == 4);
        CHECK(ssd->stats().stored_checkpoints == 1);
        CHECK(ssd->stats().stored_dspark_checkpoints == 1);
    }

    // 2. Cold restart reader: verify 100% bit-exact SSD promotion of blocks, HybridCheckpoint, and DSpark!
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        std::string err;
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout, &err));

        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        CHECK(cache.attach_ssd_store(ssd, true) == 4);

        SequenceKvState seq2;
        seq2.seq_id = 2;
        seq2.local_slot_id = pool.acquire_local_slot();
        auto acq = cache.acquire_prefix(prompt, seq2);
        CHECK(acq.reused_tokens == 64);
        CHECK(acq.ssd_promoted_blocks == 4);
        CHECK(acq.restored_checkpoint && acq.checkpoint_from_ssd);
        for (size_t b = 0; b < 4; ++b) {
            CHECK(verify_pattern(pool.vram_block_ptr(seq2.global_blocks[b]), layout.global_block_bytes(), 0x55D000ULL + b));
        }
        ActiveLocalSlot* slot2 = pool.local_slot(seq2.local_slot_id);
        CHECK(verify_pattern(slot2->conv_state_vram, layout.conv_state_bytes, 0xC0A70001ULL));
        for (int lv = 0; lv < layout.num_local_visits; ++lv) {
            CHECK(verify_pattern(static_cast<uint8_t*>(slot2->swa_rings_vram) + lv * visit_stride,
                                 64ULL * tok_bytes, 0x5AA00000ULL + static_cast<uint64_t>(lv)));
        }
        seq2.release_all(pool);

        int32_t cs = -1, cl = -1;
        std::vector<uint16_t> out_frnn;
        std::vector<uint8_t> out_lr, out_gb;
        CHECK(ssd->read_dspark_checkpoint(0xDEAD1234ULL, 64, 64, 2048, 4096,
                                          cs, cl, out_frnn, out_lr, out_gb));
        CHECK(cs == 0 && cl == 64 && out_frnn.size() == 64 && out_frnn[5] == static_cast<uint16_t>(0x3C05u));
        CHECK(verify_pattern(out_lr.data(), out_lr.size(), 0xD5A1ULL));
        CHECK(verify_pattern(out_gb.data(), out_gb.size(), 0xD5A2ULL));
    }

    // 3. Bit-flip fault injection: corrupt 1 byte inside dspk_*.bin, ckpt_*.bin, and blk_*.bin!
    fs::path dspk_file, ckpt_file, blk_file;
    for (const auto& de : fs::recursive_directory_iterator(root)) {
        if (!de.is_regular_file()) continue;
        const std::string fn = de.path().filename().string();
        if (fn.rfind("dspk_", 0) == 0) dspk_file = de.path();
        else if (fn.rfind("ckpt_", 0) == 0) ckpt_file = de.path();
        else if (fn.rfind("blk_", 0) == 0) blk_file = de.path();
    }
    CHECK(!dspk_file.empty() && !ckpt_file.empty() && !blk_file.empty());

    // 3a. Bit-flip dspk payload (back_offset=128 is inside payload before 32-byte footer)
    CHECK(flip_one_byte_near_end(dspk_file, 128));
    {
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout));
        int32_t cs = 0, cl = 0;
        std::vector<uint16_t> out_frnn;
        std::vector<uint8_t> out_lr, out_gb;
        CHECK(!ssd->read_dspark_checkpoint(0xDEAD1234ULL, 64, 64, 2048, 4096,
                                           cs, cl, out_frnn, out_lr, out_gb));
        CHECK(!ssd->has_dspark_checkpoint(0xDEAD1234ULL));
    }

    // 3b. Bit-flip ckpt payload -> Target HybridCheckpoint read must reject & prune, returning reused_tokens=0!
    CHECK(flip_one_byte_near_end(ckpt_file, 128));
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout));
        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        CHECK(cache.attach_ssd_store(ssd, true) == 4);
        SequenceKvState seq3;
        seq3.seq_id = 3;
        seq3.local_slot_id = pool.acquire_local_slot();
        auto acq = cache.acquire_prefix(prompt, seq3);
        CHECK(acq.reused_tokens == 0);
        seq3.release_all(pool);
    }

    // 3c. Bit-flip blk pack payload -> read_blocks_to_pool must detect checksum mismatch and return false!
    CHECK(flip_one_byte_near_end(blk_file, 128));
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout));
        auto blks = ssd->list_blocks();
        CHECK(!blks.empty());
        BlockId dst = pool.alloc_vram_block();
        CHECK(dst != kInvalidBlock);
        SsdReadBlockReq req{};
        req.hash = blks.back().hash;
        req.pack_id = blks.back().pack_id;
        req.slot_index = blks.back().slot_index;
        req.dst_block_id = dst;
        CHECK(!ssd->read_blocks_to_pool(pool, {req}));
        pool.release_vram_block(dst);
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_pack_read_write_and_bitflip_detection\n");
    return 0;
}

static int test_ssd_startup_budget_reduction(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout = KvLayout::from_config(cfg, true);
    const fs::path root = make_temp_ssd_dir("budget_reduce");
    const std::string root_str = path_to_utf8_str(root);
    const SsdNamespaceKey ns = compute_ssd_namespace_key(0xAA01ULL, 0xBB02ULL, layout);

    // Seed 3 disjoint 64-token prefixes (~18-20 MiB total on disk)
    uint64_t seeded_bytes = 0;
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout, 32 * layout.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, 256ULL * 1024 * 1024, ns, layout));
        PrefixCache cache(pool, 64ULL * 1024 * 1024);
        cache.attach_ssd_store(ssd, true);

        for (int p = 0; p < 3; ++p) {
            std::vector<int32_t> toks(64);
            for (int i = 0; i < 64; ++i) toks[i] = 10000 * (p + 1) + i;
            SequenceKvState seq;
            seq.seq_id = static_cast<uint64_t>(p + 1);
            seq.local_slot_id = pool.acquire_local_slot();
            CHECK(seq.ensure_capacity(pool, 64));
            seq.num_tokens = 64;
            pool.local_slot(seq.local_slot_id)->current_pos = 64;
            CHECK(cache.insert_checkpoint(toks, seq) == 64);
            seq.release_all(pool);
        }
        cache.flush_ssd();  // completes a deferred write-through (INK4060_CKPT_ASYNC), then SsdCacheStore::flush
        seeded_bytes = dir_bin_bytes(root);
        CHECK(seeded_bytes > 12ULL * 1024 * 1024);
    }

    // Reopen with a budget < 0.45x of seeded bytes (>2x over cap!)
    const uint64_t reduced_cap = seeded_bytes / 3 + 512ULL * 1024;
    {
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, reduced_cap, ns, layout));
        const auto st = ssd->stats();
        const uint64_t actual = dir_bin_bytes(root);
        CHECK(st.used_bytes <= reduced_cap);
        CHECK(actual <= reduced_cap);
        CHECK(st.used_bytes == actual);
        CHECK(st.total_evictions >= 2);
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_startup_budget_reduction (seeded=%.1f MiB -> cap=%.1f MiB)\n",
                seeded_bytes / (1024.0 * 1024.0), reduced_cap / (1024.0 * 1024.0));
    return 0;
}

static int test_ssd_target_kv_protection_from_own_dspark(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout = KvLayout::from_config(cfg, true);
    const fs::path root = make_temp_ssd_dir("protect_target");
    const std::string root_str = path_to_utf8_str(root);
    const SsdNamespaceKey ns = compute_ssd_namespace_key(0xCC01ULL, 0xDD02ULL, layout);

    std::vector<int32_t> prompt(64);
    for (int i = 0; i < 64; ++i) prompt[i] = 44000 + i;

    auto backend = std::make_shared<HostMemoryBackend>();
    DynamicKvPool pool(layout, 16 * layout.global_block_bytes(), 1, backend);
    auto ssd = std::make_shared<SsdCacheStore>();
    // Budget fits 1x Target pack + HybridCheckpoint (~6.8 MiB) with ~1 MiB margin, NOT a 4 MiB DSpark blob!
    const uint64_t tight_budget = 8ULL * 1024 * 1024;
    CHECK(ssd->open(root_str, tight_budget, ns, layout));
    PrefixCache cache(pool, 32ULL * 1024 * 1024);
    cache.attach_ssd_store(ssd, true);

    SequenceKvState seq;
    seq.seq_id = 1;
    seq.local_slot_id = pool.acquire_local_slot();
    CHECK(seq.ensure_capacity(pool, 64));
    seq.num_tokens = 64;
    pool.local_slot(seq.local_slot_id)->current_pos = 64;
    CHECK(cache.insert_checkpoint(prompt, seq) == 64);
    seq.release_all(pool);

    std::unordered_set<uint64_t> prot_packs;
    uint64_t prot_ckpt = 0;
    cache.collect_prefix_ssd_protection(prompt, prot_packs, prot_ckpt);
    CHECK(!prot_packs.empty() && prot_ckpt != 0);

    // Try writing a 4 MiB DSpark checkpoint with Target protection -> must NOT evict own Target KV or ckpt!
    std::vector<uint16_t> f_rnn(64, 0x3C00u);
    std::vector<uint8_t> big_local(2ULL * 1024 * 1024, 0xAB);
    std::vector<uint8_t> big_global(2ULL * 1024 * 1024, 0xCD);
    const bool wrote_dspk = ssd->write_dspark_checkpoint(
        0xCAFE0001ULL, 0, 64, 64, 2048,
        f_rnn.data(), f_rnn.size(),
        big_local.data(), big_local.size(),
        big_global.data(), big_global.size(),
        nullptr, &prot_packs, prot_ckpt);
    CHECK(!wrote_dspk);
    CHECK(ssd->stats().stored_blocks == 4);
    CHECK(ssd->stats().stored_checkpoints == 1);
    CHECK(ssd->stats().total_evictions == 0);
    CHECK(ssd->has_hybrid_checkpoint(prot_ckpt));

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_target_kv_protection_from_own_dspark\n");
    return 0;
}

static int test_ssd_zero_ram_direct_offload(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout = KvLayout::from_config(cfg, true);
    const fs::path root = make_temp_ssd_dir("zero_ram");
    const std::string root_str = path_to_utf8_str(root);
    const SsdNamespaceKey ns = compute_ssd_namespace_key(0xEE01ULL, 0xFF02ULL, layout);

    auto backend = std::make_shared<HostMemoryBackend>();
    // Tight 6-block VRAM pool: holds 1x 64-tok prompt (4 blks), second 64-tok prompt forces direct VRAM->SSD offload!
    DynamicKvPool pool(layout, 6 * layout.global_block_bytes(), 1, backend);
    auto ssd = std::make_shared<SsdCacheStore>();
    CHECK(ssd->open(root_str, 128ULL * 1024 * 1024, ns, layout));

    // ram_budget_bytes = 0 => zero RAM parking!
    PrefixCache cache(pool, 0);
    cache.attach_ssd_store(ssd, true);

    std::vector<int32_t> pA(64), pB(64);
    for (int i = 0; i < 64; ++i) { pA[i] = 100 + i; pB[i] = 500 + i; }

    SequenceKvState sA;
    sA.seq_id = 1;
    sA.local_slot_id = pool.acquire_local_slot();
    CHECK(cache.ensure_seq_capacity(sA, 64));
    sA.num_tokens = 64;
    for (size_t b = 0; b < 4; ++b) fill_pattern(pool.vram_block_ptr(sA.global_blocks[b]), layout.global_block_bytes(), 0xA000ULL + b);
    pool.local_slot(sA.local_slot_id)->current_pos = 64;
    fill_pattern(pool.local_slot(sA.local_slot_id)->conv_state_vram, layout.conv_state_bytes, 0xA999ULL);
    CHECK(cache.insert_checkpoint(pA, sA) == 64);
    sA.release_all(pool);

    // Insert disjoint pB -> must evict pA directly from VRAM to SSD with ram_used_bytes == 0!
    SequenceKvState sB;
    sB.seq_id = 2;
    sB.local_slot_id = pool.acquire_local_slot();
    CHECK(cache.ensure_seq_capacity(sB, 64));
    sB.num_tokens = 64;
    pool.local_slot(sB.local_slot_id)->current_pos = 64;
    CHECK(cache.insert_checkpoint(pB, sB) == 64);
    sB.release_all(pool);

    const auto st1 = cache.stats();
    CHECK(st1.ram_used_bytes == 0);
    CHECK(st1.ssd_blocks_offloaded >= 2);

    // Re-acquire pA -> promotes directly from SSD to VRAM, bit-exact!
    SequenceKvState sA2;
    sA2.seq_id = 3;
    sA2.local_slot_id = pool.acquire_local_slot();
    auto acq = cache.acquire_prefix(pA, sA2);
    CHECK(acq.reused_tokens == 64);
    CHECK(acq.ssd_promoted_blocks >= 2);
    CHECK(acq.restored_checkpoint && acq.checkpoint_from_ssd);
    for (size_t b = 0; b < 4; ++b) {
        CHECK(verify_pattern(pool.vram_block_ptr(sA2.global_blocks[b]), layout.global_block_bytes(), 0xA000ULL + b));
    }
    CHECK(verify_pattern(pool.local_slot(sA2.local_slot_id)->conv_state_vram, layout.conv_state_bytes, 0xA999ULL));
    sA2.release_all(pool);
    CHECK(cache.stats().ram_used_bytes == 0);

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_zero_ram_direct_offload\n");
    return 0;
}

static int test_ssd_namespace_isolation_and_unicode_path(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout_k8 = KvLayout::from_config(cfg, false);
    const KvLayout layout_k4 = KvLayout::from_config(cfg, true);
    const fs::path root = make_temp_ssd_dir("kv_cache_\xE4\xB8\xAD\xE6\x96\x87\xE6\xB5\x8B\xE8\xAF\x95");
    const std::string root_str = path_to_utf8_str(root);

    const SsdNamespaceKey ns_k8_m1 = compute_ssd_namespace_key(0x1111ULL, 0x2222ULL, layout_k8);
    const SsdNamespaceKey ns_k4_m1 = compute_ssd_namespace_key(0x1111ULL, 0x2222ULL, layout_k4);
    const SsdNamespaceKey ns_k8_m2 = compute_ssd_namespace_key(0x3333ULL, 0x4444ULL, layout_k8);
    CHECK(ns_k8_m1 != ns_k4_m1);
    CHECK(ns_k8_m1 != ns_k8_m2);

    std::vector<int32_t> prompt(32);
    for (int i = 0; i < 32; ++i) prompt[i] = 777 + i;

    uint64_t ns1_bytes = 0;
    {
        auto backend = std::make_shared<HostMemoryBackend>();
        DynamicKvPool pool(layout_k8, 8 * layout_k8.global_block_bytes(), 1, backend);
        auto ssd = std::make_shared<SsdCacheStore>();
        CHECK(ssd->open(root_str, 128ULL * 1024 * 1024, ns_k8_m1, layout_k8));
        PrefixCache cache(pool, 32ULL * 1024 * 1024);
        cache.attach_ssd_store(ssd, true);
        SequenceKvState seq;
        seq.seq_id = 1;
        seq.local_slot_id = pool.acquire_local_slot();
        CHECK(seq.ensure_capacity(pool, 32));
        seq.num_tokens = 32;
        pool.local_slot(seq.local_slot_id)->current_pos = 32;
        CHECK(cache.insert_checkpoint(prompt, seq) == 32);
        seq.release_all(pool);
        ssd->flush();
        ns1_bytes = ssd->stats().used_bytes;
        CHECK(ns1_bytes > 0);
    }

    // Open k4v4 namespace on SAME Unicode directory -> 0 blocks restored, global used_bytes includes k8v4!
    {
        auto ssd_k4 = std::make_shared<SsdCacheStore>();
        CHECK(ssd_k4->open(root_str, 128ULL * 1024 * 1024, ns_k4_m1, layout_k4));
        CHECK(ssd_k4->stats().stored_blocks == 0);
        CHECK(ssd_k4->stats().namespace_used_bytes == 0);
        CHECK(ssd_k4->stats().used_bytes == ns1_bytes);
    }

    // Open model-2 namespace on SAME Unicode directory -> 0 blocks restored!
    {
        auto ssd_m2 = std::make_shared<SsdCacheStore>();
        CHECK(ssd_m2->open(root_str, 128ULL * 1024 * 1024, ns_k8_m2, layout_k8));
        CHECK(ssd_m2->stats().stored_blocks == 0);
        CHECK(ssd_m2->stats().used_bytes == ns1_bytes);
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_namespace_isolation_and_unicode_path\n");
    return 0;
}

static int test_ssd_dspark_expected_ctx_len_and_lru(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout layout = KvLayout::from_config(cfg, true);
    const fs::path root = make_temp_ssd_dir("dspark_lru");
    const std::string root_str = path_to_utf8_str(root);
    const SsdNamespaceKey ns = compute_ssd_namespace_key(0x7777ULL, 0x8888ULL, layout);

    auto ssd = std::make_shared<SsdCacheStore>();
    // Budget holds ~2 checkpoints (~256 KiB each), 3rd must evict oldest (LRU)!
    CHECK(ssd->open(root_str, 650ULL * 1024, ns, layout));

    std::vector<uint16_t> f_rnn(32, 0x3C00u);
    std::vector<uint8_t> lr(128ULL * 1024, 0x11), gb(128ULL * 1024, 0x22);

    CHECK(ssd->write_dspark_checkpoint(0x101ULL, 0, 64, 32, 2048,
                                       f_rnn.data(), f_rnn.size(), lr.data(), lr.size(), gb.data(), gb.size()));
    CHECK(ssd->write_dspark_checkpoint(0x102ULL, 0, 64, 32, 2048,
                                       f_rnn.data(), f_rnn.size(), lr.data(), lr.size(), gb.data(), gb.size()));

    // Verify expected_ctx_len guard rejects misaligned ctx_len (e.g. 63 or 65 instead of 64)
    int32_t cs = 0, cl = 0;
    std::vector<uint16_t> out_f;
    std::vector<uint8_t> out_lr, out_gb;
    CHECK(!ssd->read_dspark_checkpoint(0x101ULL, 63, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    CHECK(!ssd->read_dspark_checkpoint(0x101ULL, 65, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    // Touch 0x101 with valid expected_ctx_len=64 so 0x101 becomes MRU and 0x102 becomes LRU!
    CHECK(ssd->read_dspark_checkpoint(0x101ULL, 64, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    CHECK(cl == 64 && out_f.size() == 32);

    // Writing 0x103 exceeds 650 KiB -> must evict LRU (0x102) while keeping MRU (0x101) + new (0x103)!
    CHECK(ssd->write_dspark_checkpoint(0x103ULL, 0, 64, 32, 2048,
                                       f_rnn.data(), f_rnn.size(), lr.data(), lr.size(), gb.data(), gb.size()));
    CHECK(ssd->has_dspark_checkpoint(0x101ULL));
    CHECK(!ssd->has_dspark_checkpoint(0x102ULL));
    CHECK(ssd->has_dspark_checkpoint(0x103ULL));
    CHECK(ssd->stats().total_evictions >= 1);

    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_ssd_dspark_expected_ctx_len_and_lru\n");
    return 0;
}

// Global k3v3 layout (--kv-quant k4v4-g3) and DSpark layer-1 window checkpoints (ctx_start > 0).
static int test_k4v4_g3_layout_and_windowed_dspark_ckpt(const InklingConfig& cfg) {
    namespace fs = std::filesystem;
    const KvLayout k4 = KvLayout::from_config(cfg, true);
    const KvLayout g3 = KvLayout::from_config(cfg, true, true);    // local k4v4 + global k3v3
    const KvLayout g3l8 = KvLayout::from_config(cfg, false, true); // local k8v4 + global k3v3
    CHECK(g3.k4v4 && g3.global_k3v3 && !g3l8.k4v4 && g3l8.global_k3v3);
    CHECK(g3.kernel_code() == 3 && g3l8.kernel_code() == 2 && k4.kernel_code() == 1 &&
          KvLayout::from_config(cfg).kernel_code() == 0);
    CHECK(std::string(g3.label()) == "k4v4-g3" && std::string(g3l8.label()) == "k8v4-g3" &&
          std::string(k4.label()) == "k4v4" && std::string(KvLayout::from_config(cfg).label()) == "k8v4");
    CHECK(g3l8.bytes_per_token_per_visit() == 1664 && g3l8.global_block_bytes() == 106496);
    // Local SWA rings keep k4v4 (1152 B/tok/visit); global paged KV is 104 B/head -> 8 x 16 x 832 B.
    CHECK(g3.bytes_per_token_per_visit() == 1152);
    CHECK(g3.local_ring_full_bytes() == k4.local_ring_full_bytes());
    CHECK(g3.global_bytes_per_token_per_visit() == 832);
    CHECK(g3.global_block_bytes() == 106496);
    CHECK(k4.global_bytes_per_token_per_visit() == k4.bytes_per_token_per_visit());
    CHECK(k4.global_block_bytes() == 147456);

    // The SSD namespace separates k4v4 and k4v4-g3 (different global block bytes).
    const SsdNamespaceKey ns4 = compute_ssd_namespace_key(0x7777ULL, 0x8888ULL, k4);
    const SsdNamespaceKey nsg = compute_ssd_namespace_key(0x7777ULL, 0x8888ULL, g3);
    CHECK(ns4.fp_lo != nsg.fp_lo || ns4.fp_hi != nsg.fp_hi);

    // A windowed DSpark checkpoint stores ctx_start > 0; the prefix length is ctx_start + ctx_len.
    const fs::path root = make_temp_ssd_dir("dspark_window");
    auto ssd = std::make_shared<SsdCacheStore>();
    CHECK(ssd->open(path_to_utf8_str(root), 4ULL * 1024 * 1024, nsg, g3));
    std::vector<uint16_t> f_rnn(32, 0x3C00u);
    std::vector<uint8_t> lr(64ULL * 1024, 0x11), gb(64ULL * 1024, 0x22);
    CHECK(ssd->write_dspark_checkpoint(0x201ULL, 4096, 512, 32, 2048,
                                       f_rnn.data(), f_rnn.size(), lr.data(), lr.size(), gb.data(), gb.size()));
    int32_t cs = 0, cl = 0;
    std::vector<uint16_t> out_f;
    std::vector<uint8_t> out_lr, out_gb;
    CHECK(!ssd->read_dspark_checkpoint(0x201ULL, 512, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    CHECK(ssd->read_dspark_checkpoint(0x201ULL, 4608, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    CHECK(cs == 4096 && cl == 512 && out_gb.size() == gb.size());
    // Same hash and length but a different window start is a different checkpoint (rewritten, not deduplicated).
    CHECK(ssd->write_dspark_checkpoint(0x201ULL, 4352, 256, 32, 2048,
                                       f_rnn.data(), f_rnn.size(), lr.data(), lr.size(), gb.data(), gb.size()));
    CHECK(ssd->read_dspark_checkpoint(0x201ULL, 4608, 32, 2048, lr.size(), cs, cl, out_f, out_lr, out_gb));
    CHECK(cs == 4352 && cl == 256);
    ssd.reset();
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("[PASS] test_k4v4_g3_layout_and_windowed_dspark_ckpt (global k3v3 104 KiB/block)\n");
    return 0;
}

static int test_compute_auto_ram_cache_budget() {
    const AutoRamCacheBudget a = compute_auto_ram_cache_budget(false, 0, 0.25);
    CHECK(a.auto_sized);
    CHECK(a.total_phys_bytes > 0);
    CHECK(a.budget_bytes > 0);
    // Must not exceed 25% of total physical RAM (plus 1 MiB rounding tolerance)
    CHECK(a.budget_bytes <= static_cast<size_t>(static_cast<double>(a.total_phys_bytes) * 0.25) + (1024ULL * 1024ULL));
    if (a.avail_phys_bytes > 0) {
        CHECK(a.budget_bytes <= a.avail_phys_bytes);
    }

    const AutoRamCacheBudget e256 = compute_auto_ram_cache_budget(true, 256, 0.25);
    CHECK(!e256.auto_sized);
    CHECK(e256.budget_bytes == 256ULL * 1024ULL * 1024ULL);

    const AutoRamCacheBudget e0 = compute_auto_ram_cache_budget(true, 0, 0.25);
    CHECK(!e0.auto_sized);
    CHECK(e0.budget_bytes == 0);

    std::printf("[PASS] test_compute_auto_ram_cache_budget (auto=%.1f MiB / total=%.1f GiB)\n",
                a.budget_bytes / (1024.0 * 1024.0), a.total_phys_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

static int test_ik4060_loader_security_hardening() {
    const std::string cfg_str = test_fixture::minimal_inkling2_config_json();
    auto align_up = [](uint64_t v) { return (v + kIk4060Align - 1) & ~(kIk4060Align - 1); };
    auto write_clean_file = [&](const std::string& p, size_t extra_gap_bytes, size_t append_bytes, uint8_t append_val,
                                uint64_t override_data_bytes, uint64_t override_sub1, bool break_nul, uint32_t bad_qtype) {
        std::vector<uint8_t> pay(128, 0x3A);
        FILE* fp = std::fopen(p.c_str(), "wb");
        CHECK(fp != nullptr);
        auto pad64 = [&]() {
            uint64_t cur = static_cast<uint64_t>(std::ftell(fp));
            uint64_t nxt = align_up(cur);
            if (nxt > cur) {
                std::vector<uint8_t> z(static_cast<size_t>(nxt - cur), 0);
                std::fwrite(z.data(), 1, z.size(), fp);
            }
        };
        Ik4060Header hdr{};
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        pad64();
        hdr.config_json_offset = static_cast<uint64_t>(std::ftell(fp));
        hdr.config_json_bytes = cfg_str.size();
        std::fwrite(cfg_str.data(), 1, cfg_str.size(), fp);
        pad64();
        if (extra_gap_bytes > 0) {
            std::vector<uint8_t> gap(extra_gap_bytes, 0x5A);
            std::fwrite(gap.data(), 1, gap.size(), fp);
            pad64();
        }
        hdr.data_offset = static_cast<uint64_t>(std::ftell(fp));

        Ik4060TensorEntry e{};
        if (break_nul) {
            std::memset(e.name, 'A', sizeof(e.name));
        } else {
            std::strncpy(e.name, "test.security.tensor", sizeof(e.name) - 1);
        }
        e.qtype = static_cast<QuantType>(bad_qtype);
        e.flags = TENSOR_FLAG_GPU_RESIDENT;
        e.ndim = 1;
        e.shape[0] = pay.size();
        e.data_offset = static_cast<uint64_t>(std::ftell(fp));
        e.data_bytes = (override_data_bytes > 0) ? override_data_bytes : pay.size();
        e.sub_offset[1] = override_sub1;
        std::fwrite(pay.data(), 1, pay.size(), fp);

        pad64();
        hdr.num_tensors = 1;
        hdr.tensor_table_offset = static_cast<uint64_t>(std::ftell(fp));
        std::fwrite(&e, sizeof(e), 1, fp);
        if (append_bytes > 0) {
            std::vector<uint8_t> tail(append_bytes, append_val);
            std::fwrite(tail.data(), 1, tail.size(), fp);
        }
        std::fseek(fp, 0, SEEK_SET);
        std::fwrite(&hdr, sizeof(hdr), 1, fp);
        std::fclose(fp);
        return 0;
    };

    const std::string p = "test_security_audit.ik4060";
    Ik4060Header hdr{};
    InklingConfig cfg{};
    std::vector<Ik4060TensorEntry> entries;
    std::string err;

    // 1. Clean file passes inspect()
    CHECK(write_clean_file(p, 0, 0, 0, 0, 0, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));

    // 2. Trailing 1 non-zero byte at EOF (smuggled payload byte) must be rejected
    CHECK(write_clean_file(p, 0, 1, 0x4D, 0, 0, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));
    CHECK(err.find("trailing") != std::string::npos || err.find("Trailing") != std::string::npos);

    // 3. Trailing >= 64 bytes (even zeros, e.g. padded appended Trojan/archive) must be rejected
    CHECK(write_clean_file(p, 0, 128, 0x00, 0, 0, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));
    CHECK(err.find("Trailing") != std::string::npos);

    // 4. Hidden unmapped >= 64B gap between config.json and data_offset must be rejected
    CHECK(write_clean_file(p, 128, 0, 0, 0, 0, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));
    CHECK(err.find("gap") != std::string::npos);

    // 5. Out-of-bounds tensor data_bytes past EOF must be rejected
    CHECK(write_clean_file(p, 0, 0, 0, 999999ULL, 0, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));

    // 6. Out-of-bounds sub_offset must be rejected
    CHECK(write_clean_file(p, 0, 0, 0, 0, 256, false, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));

    // 7. Non-NUL-terminated tensor name must be rejected
    CHECK(write_clean_file(p, 0, 0, 0, 0, 0, true, static_cast<uint32_t>(QuantType::BF16)) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));

    // 8. Unknown QuantType must be rejected
    CHECK(write_clean_file(p, 0, 0, 0, 0, 0, false, 99u) == 0);
    CHECK(!Ik4060ModelWeights::inspect(p, hdr, cfg, entries, &err));

    std::filesystem::remove(p);
    std::printf("[PASS] test_ik4060_loader_security_hardening (EOF trailing bytes, gaps, bounds, NUL, qtype OK)\n");
    return 0;
}

static int test_app_settings_max_active_requests_roundtrip() {
    const std::string p1 = "test_settings_cap.json";
    AppSettings s1{};
    s1.port = 18080;
    s1.allow_lan = true;
    s1.api_key = "";
    s1.max_active_requests = 1;
    std::string err;
    CHECK(save_app_settings_file(p1, s1, &err));

    AppSettings loaded{};
    CHECK(load_app_settings_file(p1, loaded, &err));
    CHECK(loaded.port == 18080);
    CHECK(loaded.allow_lan == true);
    CHECK(loaded.max_active_requests == 1);
    std::remove(p1.c_str());

    // Omitting max_active_requests keeps the AppSettings default (4 streams; a stored 0 still means "no cap")
    const std::string p2 = "test_settings_legacy.json";
    {
        FILE* fp = std::fopen(p2.c_str(), "wb");
        CHECK(fp != nullptr);
        const char* body = "{\"port\": 18088, \"allow_lan\": false}\n";
        std::fwrite(body, 1, std::strlen(body), fp);
        std::fclose(fp);
    }
    AppSettings legacy{};
    CHECK(load_app_settings_file(p2, legacy, &err));
    CHECK(legacy.port == 18088);
    CHECK(legacy.max_active_requests == AppSettings{}.max_active_requests);
    CHECK(legacy.max_active_requests == 4);
    std::remove(p2.c_str());

    // A stored 0 is loaded as 0, also into settings that hold another value
    const std::string p3 = "test_settings_nocap.json";
    {
        FILE* fp = std::fopen(p3.c_str(), "wb");
        CHECK(fp != nullptr);
        const char* body = "{\"port\": 18088, \"max_active_requests\": 0}\n";
        std::fwrite(body, 1, std::strlen(body), fp);
        std::fclose(fp);
    }
    AppSettings nocap{};
    CHECK(load_app_settings_file(p3, nocap, &err));
    CHECK(nocap.max_active_requests == 0);
    std::remove(p3.c_str());

    std::printf("[PASS] test_app_settings_max_active_requests_roundtrip (cap=1, default 4 when the key is absent, stored 0 OK)\n");
    return 0;
}

static int test_draft_policy_ngram_and_rows() {
    // n = 4 match: most recent earlier occurrence wins, continuation copied.
    std::vector<int32_t> h = {1, 2, 3, 4, 9, 8, 7, 5, 1, 2, 3, 4, 6, 6, 0, 1, 2, 3, 4};
    int32_t out[3] = {};
    CHECK(ngram_propose(h, 3, out) == 3);
    CHECK(out[0] == 6 && out[1] == 6 && out[2] == 0);
    // Continuation shorter than max_out at the end of the history (overlapping match).
    std::vector<int32_t> h2 = {5, 7, 7, 7, 7, 7};
    CHECK(ngram_propose(h2, 3, out) == 1);  // last 4 = 7777 found at i=1, only one token follows
    CHECK(out[0] == 7);
    // Only a 3-gram match exists.
    std::vector<int32_t> h3 = {10, 11, 12, 13, 99, 11, 12, 13};
    CHECK(ngram_propose(h3, 2, out) == 2);
    CHECK(out[0] == 99 && out[1] == 11);
    // No match, too short, and a match outside the window.
    std::vector<int32_t> h4 = {1, 2, 3, 4, 5, 6, 7};
    CHECK(ngram_propose(h4, 3, out) == 0);
    std::vector<int32_t> h5 = {1, 2, 3};
    CHECK(ngram_propose(h5, 3, out) == 0);
    CHECK(ngram_propose(h3, 2, out, 4) == 0);
    // Row policy thresholds.
    CHECK(multi_ns_for_p(0.9f) == 3);
    CHECK(multi_ns_for_p(0.62f) == 3);
    CHECK(multi_ns_for_p(0.5f) == 2);
    CHECK(multi_ns_for_p(0.45f) == 2);
    CHECK(multi_ns_for_p(0.3f) == 1);
    std::printf("[PASS] test_draft_policy_ngram_and_rows\n");
    return 0;
}

int main(int argc, char** argv) {
    const std::string cfg_path = (argc > 1) ? argv[1] : "";
    if (test_config_and_visit_plan(cfg_path) != 0) return 1;
    if (test_draft_policy_ngram_and_rows() != 0) return 1;

    InklingConfig cfg;
    std::string err;
    if (!test_fixture::load_test_config(cfg_path, cfg, nullptr, &err)) {
        std::fprintf(stderr, "Config load error: %s\n", err.c_str());
        return 1;
    }
    if (test_dynamic_kv_pool_and_rewind(cfg) != 0) return 1;
    if (test_virtual_slots_total_context_pool(cfg) != 0) return 1;
    if (test_k4v4_and_tiered_host_kv_pool(cfg) != 0) return 1;
    if (test_tiered_vram_priority_over_host_spill(cfg) != 0) return 1;
    if (test_cross_request_system_prompt_reuse(cfg) != 0) return 1;
    if (test_ram_parking_and_promotion(cfg) != 0) return 1;
    if (test_cache_edge_cases_and_oom_safety(cfg) != 0) return 1;
    if (test_prefix_cache_multithreaded_stress(cfg) != 0) return 1;
    if (test_ik4060_loader_roundtrip(cfg_path) != 0) return 1;
    if (test_ik4060_loader_security_hardening() != 0) return 1;
    if (test_app_settings_max_active_requests_roundtrip() != 0) return 1;
    if (test_ssd_pack_read_write_and_bitflip_detection(cfg) != 0) return 1;
    if (test_ssd_startup_budget_reduction(cfg) != 0) return 1;
    if (test_ssd_target_kv_protection_from_own_dspark(cfg) != 0) return 1;
    if (test_ssd_zero_ram_direct_offload(cfg) != 0) return 1;
    if (test_ssd_namespace_isolation_and_unicode_path(cfg) != 0) return 1;
    if (test_ssd_dspark_expected_ctx_len_and_lru(cfg) != 0) return 1;
    if (test_k4v4_g3_layout_and_windowed_dspark_ckpt(cfg) != 0) return 1;
    if (test_compute_auto_ram_cache_budget() != 0) return 1;
    if (bench_step1_baseline(cfg) != 0) return 1;

    std::printf("\nALL CORE & 3-TIER SSD CACHE TESTS PASSED!\n");
    return 0;
}
