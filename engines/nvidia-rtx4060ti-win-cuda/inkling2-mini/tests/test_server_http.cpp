#include "engine/graph_budget.hpp"
#include "engine/draft_policy.hpp"
#include "core/config.hpp"
#include "engine/spec_scratch.hpp"
#include "engine/model_runner.hpp"
#include "engine/vision.hpp"
#include "server/http_server.hpp"
#include "test_config_fixture.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int test_utf8_streaming_splitter() {
    // 4-byte emoji U+1F680 (rocket): F0 9F 9A 80; 3-byte CJK '中': E4 B8 AD; 2-byte 'é': C3 A9
    std::string pending;
    pending.push_back(static_cast<char>(0xF0));
    pending.push_back(static_cast<char>(0x9F));
    CHECK(HttpServer::extract_valid_utf8_prefix(pending).empty());
    CHECK(pending.size() == 2);

    pending.push_back(static_cast<char>(0x9A));
    CHECK(HttpServer::extract_valid_utf8_prefix(pending).empty());
    CHECK(pending.size() == 3);

    pending.push_back(static_cast<char>(0x80));
    pending += "Hi";
    pending.push_back(static_cast<char>(0xE4));
    pending.push_back(static_cast<char>(0xB8));
    std::string out1 = HttpServer::extract_valid_utf8_prefix(pending);
    CHECK(out1 == "\xF0\x9F\x9A\x80Hi");
    CHECK(pending.size() == 2);

    pending.push_back(static_cast<char>(0xAD));
    pending.push_back(static_cast<char>(0xC3));
    std::string out2 = HttpServer::extract_valid_utf8_prefix(pending);
    CHECK(out2 == "\xE4\xB8\xAD");
    CHECK(pending.size() == 1);

    pending.push_back(static_cast<char>(0xA9));
    std::string out3 = HttpServer::extract_valid_utf8_prefix(pending);
    CHECK(out3 == "\xC3\xA9");
    CHECK(pending.empty());

    // Stray invalid continuation byte replaced cleanly with U+FFFD without dropping following ASCII
    pending.push_back(static_cast<char>(0x80));
    pending += "ok";
    std::string out4 = HttpServer::extract_valid_utf8_prefix(pending);
    CHECK(out4 == "\xEF\xBF\xBDok");
    CHECK(pending.empty());

    std::printf("[PASS] test_utf8_streaming_splitter\n");
    return 0;
}

// Rule of the fused decode round: how many idle prefix-cache blocks it moves from VRAM to RAM before it runs.
static int test_fused_evict_target() {
    using S = ContinuousScheduler;
    CHECK(S::fused_evict_target(0, 0, 64) == 0);       // no new block needed
    CHECK(S::fused_evict_target(4, 4, 64) == 0);       // exactly enough free blocks
    CHECK(S::fused_evict_target(100, 4, 64) == 0);     // more than enough
    CHECK(S::fused_evict_target(0, 4, 64) == 68);      // pool full: need + reserve
    CHECK(S::fused_evict_target(3, 4, 64) == 65);      // 1 block missing + reserve
    CHECK(S::fused_evict_target(0, 1, 0) == 1);        // no reserve: exactly the missing blocks
    CHECK(S::fused_evict_target(2, 16, 8) == 22);
    CHECK(S::kFusedBlockReserve >= 4);                 // at least one block per stream of a 4-way round
    std::printf("[PASS] test_fused_evict_target\n");
    return 0;
}

// Block rule of the fused round with a mock pool: free blocks, idle prefix-cache blocks in VRAM (can be moved to
// RAM) and blocks of active sequences (cannot be moved).
struct MockPool {
    size_t free = 0, idle_cache = 0;
    size_t evict_calls = 0, last_want = 0;
    size_t free_blocks() const { return free; }
    size_t evict(size_t want) {
        ++evict_calls;
        last_want = want;
        const size_t got = (want < idle_cache) ? want : idle_cache;
        idle_cache -= got;
        free += got;
        return got;
    }
};
static bool mock_ready(MockPool& p, size_t need, bool enabled, bool* called, size_t* freed) {
    return ContinuousScheduler::fused_blocks_ready(
        need, ContinuousScheduler::kFusedBlockReserve, enabled, [&]() { return p.free_blocks(); },
        [&](size_t w) { return p.evict(w); }, called, freed);
}

static int test_fused_blocks_ready_mock_pool() {
    bool called = false;
    size_t freed = 0;
    {   // enough free blocks: no move
        MockPool p{8, 1000};
        CHECK(mock_ready(p, 4, true, &called, &freed));
        CHECK(!called && freed == 0 && p.evict_calls == 0 && p.free == 8);
    }
    {   // cache-full case (the production failure): 0 free blocks, idle cache blocks hold the pool
        MockPool p{0, 1000};
        CHECK(mock_ready(p, 4, true, &called, &freed));
        CHECK(called && freed == 68 && p.last_want == 68 && p.free == 68 && p.idle_cache == 932);
        // the reserve serves the next rounds without a new move
        p.free -= 4;
        CHECK(mock_ready(p, 4, true, &called, &freed));
        CHECK(!called && p.evict_calls == 1);
    }
    {   // the old behaviour (switch off): the round is refused, nothing is moved
        MockPool p{0, 1000};
        CHECK(!mock_ready(p, 4, false, &called, &freed));
        CHECK(!called && p.evict_calls == 0 && p.idle_cache == 1000);
    }
    {   // fewer idle cache blocks than the target but enough for the round: the round runs
        MockPool p{1, 5};
        CHECK(mock_ready(p, 4, true, &called, &freed));
        CHECK(called && freed == 5 && p.free == 6);
    }
    {   // active sequences hold the pool, nothing can be moved: the round is refused (round-robin path)
        MockPool p{2, 0};
        CHECK(!mock_ready(p, 4, true, &called, &freed));
        CHECK(called && freed == 0 && p.free == 2);
    }
    {   // not enough idle cache blocks for the round
        MockPool p{0, 3};
        CHECK(!mock_ready(p, 4, true, &called, &freed));
        CHECK(called && freed == 3);
    }
    {   // no new block needed; null out-pointers are allowed
        MockPool p{0, 0};
        CHECK(ContinuousScheduler::fused_blocks_ready(0, 64, true, [&]() { return p.free_blocks(); },
                                                      [&](size_t w) { return p.evict(w); }));
        CHECK(p.evict_calls == 0);
    }
    std::printf("[PASS] test_fused_blocks_ready_mock_pool\n");
    return 0;
}

static int test_chunked_http_decoder() {
    std::string body;
    // Valid multi-chunk with extension & uppercase hex
    const std::string valid = "5;ext=1\r\nHello\r\n7\r\n, world\r\n0\r\n\r\n";
    CHECK(HttpServer::decode_chunked_body(valid, body));
    CHECK(body == "Hello, world");

    // Valid with trailers
    const std::string with_trailer = "2\r\nOK\r\n0\r\nX-Check: 1\r\n\r\n";
    CHECK(HttpServer::decode_chunked_body(with_trailer, body));
    CHECK(body == "OK");

    // Incomplete chunk stream returns false
    const std::string partial = "5\r\nHel";
    CHECK(!HttpServer::decode_chunked_body(partial, body));

    // Malformed hex returns false
    const std::string bad_hex = "ZZ\r\nfoo\r\n0\r\n\r\n";
    CHECK(!HttpServer::decode_chunked_body(bad_hex, body));

    // Exceeding max_bytes rejected
    const std::string too_big = "10\r\n0123456789abcdef\r\n0\r\n\r\n";
    CHECK(!HttpServer::decode_chunked_body(too_big, body, 8));

    std::printf("[PASS] test_chunked_http_decoder\n");
    return 0;
}

static int test_json_escape() {
    std::string in = "a\"b\\c\n\r\t\b\f";
    in.push_back(static_cast<char>(0x01));
    const std::string esc = HttpServer::json_escape(in);
    CHECK(esc == "a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001");
    std::printf("[PASS] test_json_escape\n");
    return 0;
}

static int test_sampling_probs_top_p() {
    // 5 logits where top-2 dominate ~90% of probability mass
    const float logits[5] = {4.0f, 3.5f, 1.0f, 0.0f, -5.0f};
    std::vector<float> p_full, p_tp;
    ModelRunner::compute_sampling_probs(logits, 5, 1.0f, 1.0f, p_full);
    ModelRunner::compute_sampling_probs(logits, 5, 1.0f, 0.85f, p_tp);

    double sum_full = 0.0, sum_tp = 0.0;
    for (float v : p_full) sum_full += v;
    for (float v : p_tp) sum_tp += v;
    CHECK(std::fabs(sum_full - 1.0) < 1e-5);
    CHECK(std::fabs(sum_tp - 1.0) < 1e-5);
    // Under top_p=0.85, tail tokens 2,3,4 must be truncated to exactly 0!
    CHECK(p_tp[0] > 0.0f && p_tp[1] > 0.0f);
    CHECK(p_tp[2] == 0.0f && p_tp[3] == 0.0f && p_tp[4] == 0.0f);

    // Greedy (temperature == 0) puts 1.0 on argmax
    std::vector<float> p_g;
    ModelRunner::compute_sampling_probs(logits, 5, 0.0f, 0.9f, p_g);
    CHECK(p_g[0] == 1.0f && p_g[1] == 0.0f);

    std::printf("[PASS] test_sampling_probs_top_p\n");
    return 0;
}

static int test_auto_context_budget(const std::string& cfg_path) {
    InklingConfig cfg{};
    std::string err;
    CHECK(test_fixture::load_test_config(cfg_path, cfg, nullptr, &err));

    const AutoContextBudget auto_b = compute_auto_context_budget(cfg, true, 2, 256, 0, 0, 512);
    CHECK(auto_b.max_total_context_tokens >= 1024);
    CHECK((auto_b.max_total_context_tokens % kKvBlockTokens) == 0);
    CHECK(auto_b.target_kv_vram_bytes > 0);
    CHECK(auto_b.dspark_kv_vram_bytes > 0);

    // Explicit smaller cap is honored exactly (block-aligned)
    const AutoContextBudget exp_b = compute_auto_context_budget(cfg, true, 2, 256, 4096, 0, 512);
    CHECK(exp_b.max_total_context_tokens == 4096);

    // Explicit huge cap is clamped safely to auto VRAM ceiling
    const AutoContextBudget huge_b = compute_auto_context_budget(cfg, true, 2, 256, 10000000, 0, 512);
    CHECK(huge_b.max_total_context_tokens == auto_b.max_total_context_tokens);

    std::printf("[PASS] test_auto_context_budget (auto=%d tok, explicit=4096, clamped=%d tok)\n",
                auto_b.max_total_context_tokens, huge_b.max_total_context_tokens);
    return 0;
}

// Sizing rule with a fixed free-VRAM value (no CUDA call): the reserve parts that the server reports, and the
// production candidate of docs/PROD_CANDIDATE_CONFIG.md (MoE pair prefill on, headroom lowered by its scratch).
static int test_context_budget_rule(const std::string& cfg_path) {
    InklingConfig cfg{};
    std::string err;
    CHECK(test_fixture::load_test_config(cfg_path, cfg, nullptr, &err));
    constexpr size_t MiB = 1024ULL * 1024ULL;
    const size_t total_b = 16379ULL * MiB;
    const size_t extra = ModelRunner::moe_prefill_batch_extra_bytes(cfg, 1024, true);
    CHECK(extra > 0);
    // Server flags: k4v4-g3, chunk 1024, DSpark window 8192, 4 resident slots, 5 window sequences.
    auto size_for = [&](size_t free_b, bool batch, size_t headroom) {
        return compute_auto_context_budget_for(free_b, total_b, batch, cfg, true, 4, 1024, 0, 0, headroom, true, 0, true, 8192, 5);
    };
    int max_gap_tokens = 0;
    for (size_t free_b = 2600ULL * MiB; free_b <= 2760ULL * MiB; free_b += 7ULL * MiB + 12345ULL) {
        const AutoContextBudget off = size_for(free_b, false, 512);        // today: default headroom, switch off
        const AutoContextBudget off215 = size_for(free_b, false, 215);
        const AutoContextBudget on = size_for(free_b, true, 512);          // switch on, headroom not changed
        const AutoContextBudget cand = size_for(free_b, true, 152);        // the candidate
        const AutoContextBudget cand151 = size_for(free_b, true, 151);
        CHECK(off.headroom_mib_in_force == 215 && off.moe_pf_batch_extra_bytes == 0);
        CHECK(off215.max_total_context_tokens == off.max_total_context_tokens);   // 512 means 215
        CHECK(on.moe_pf_batch_extra_bytes == extra && on.headroom_mib_in_force == 215);
        CHECK(on.reserved_headroom_bytes == off.reserved_headroom_bytes + extra);
        CHECK(cand.headroom_mib_in_force == 152 && cand.moe_pf_batch_extra_bytes == extra);
        CHECK(cand.reserved_headroom_bytes + 63ULL * MiB == off.reserved_headroom_bytes + extra);
        CHECK(off.free_vram_before_pool_bytes == free_b && off.total_vram_bytes == total_b);
        // The pair scratch costs pool tokens when the headroom stays; with the candidate headroom the pool is that
        // of today or one block (16 tokens) below it, and with 151 it is not below it.
        CHECK(on.max_total_context_tokens < off.max_total_context_tokens - 9000);
        const int gap = off.max_total_context_tokens - cand.max_total_context_tokens;
        CHECK(gap == 0 || gap == kKvBlockTokens);
        max_gap_tokens = std::max(max_gap_tokens, gap);
        CHECK(cand151.max_total_context_tokens >= off.max_total_context_tokens);
        CHECK(cand151.max_total_context_tokens - off.max_total_context_tokens <= 11 * kKvBlockTokens);
    }
    // INK4060_SPEC_DEPTH: the scratch of more than 3 drafts for each stream comes out of the pool (exact bytes of
    // engine/spec_scratch.hpp; nothing at the default depth).
    {
        const size_t free_b = 2700ULL * MiB;
        auto depth_for = [&](int drafts) {
            return compute_auto_context_budget_for(free_b, total_b, true, cfg, true, 4, 1024, 0, 0, 152, true, 0, true, 8192, 5, drafts);
        };
        const AutoContextBudget d3 = size_for(free_b, true, 152);
        CHECK(d3.spec_depth_extra_bytes == 0 && depth_for(3).max_total_context_tokens == d3.max_total_context_tokens);
        CHECK(depth_for(3).reserved_headroom_bytes == d3.reserved_headroom_bytes);
        const size_t blk = KvLayout::from_config(cfg, true, true).global_block_bytes();
        size_t last = 0;
        for (int drafts = 4; drafts <= 7; ++drafts) {
            const AutoContextBudget d = depth_for(drafts);
            const size_t spec = spec_depth_extra_bytes(cfg, 1024, true, drafts);
            const size_t pair = ModelRunner::moe_prefill_batch_extra_bytes(cfg, 1024, true, drafts);
            CHECK(spec > last && d.spec_depth_extra_bytes == spec && d.moe_pf_batch_extra_bytes == pair);
            CHECK(d.reserved_headroom_bytes + extra == d3.reserved_headroom_bytes + spec + pair);
            const size_t more = d.reserved_headroom_bytes - d3.reserved_headroom_bytes;
            const int lost = d3.max_total_context_tokens - d.max_total_context_tokens;
            CHECK(lost >= static_cast<int>(more / blk) * kKvBlockTokens && lost <= static_cast<int>(more / blk + 1) * kKvBlockTokens);
            last = spec;
        }
        // INK4060_SPEC_SMALL: runner rows of depth 4 ("1") or 7 ("16") and Markov head rows of depth 3 or 4 come out
        // of the pool; with a depth in force the larger count of each part is used; a chunk below 64 keeps the default.
        auto small_for = [&](int drafts, int small, int chunk) {
            return compute_auto_context_budget_for(free_b, total_b, true, cfg, true, 4, chunk, 0, 0, 152, true, 0, true, 8192, 5, drafts, 0, small);
        };
        CHECK(small_for(3, 0, 1024).max_total_context_tokens == d3.max_total_context_tokens && small_for(3, 0, 1024).spec_depth_extra_bytes == 0);
        const AutoContextBudget s1 = small_for(3, 1, 1024), s16 = small_for(3, 16, 1024);
        CHECK(s1.spec_depth_extra_bytes == spec_depth_extra_bytes2(cfg, 1024, true, 4, 3) && s1.spec_depth_extra_bytes > 0);
        CHECK(s16.spec_depth_extra_bytes == spec_depth_extra_bytes2(cfg, 1024, true, 7, 4) && s16.spec_depth_extra_bytes > s1.spec_depth_extra_bytes);
        CHECK(s1.moe_pf_batch_extra_bytes == ModelRunner::moe_prefill_batch_extra_bytes(cfg, 1024, true, 4));
        CHECK(s16.moe_pf_batch_extra_bytes == ModelRunner::moe_prefill_batch_extra_bytes(cfg, 1024, true, 7));
        CHECK(d3.max_total_context_tokens - s1.max_total_context_tokens <= 3 * kKvBlockTokens);
        CHECK(d3.max_total_context_tokens - s16.max_total_context_tokens <= 41 * kKvBlockTokens);
        CHECK(s16.max_total_context_tokens > depth_for(7).max_total_context_tokens);
        CHECK(small_for(7, 16, 1024).spec_depth_extra_bytes == depth_for(7).spec_depth_extra_bytes);
        CHECK(small_for(5, 16, 1024).spec_depth_extra_bytes == spec_depth_extra_bytes2(cfg, 1024, true, 7, 5));
        CHECK(small_for(3, 16, 32).spec_depth_extra_bytes == 0);
        // Byte budget of the decode CUDA graphs (engine/graph_budget.hpp): bytes that the server charges
        // (INK4060_GRAPH_CACHE_CHARGE=1 only) are a part of the reserve and come out of the pool; nothing charged
        // (the default) = the sizing of today.
        const size_t g64 = 64ULL * MiB;
        auto graphs_for = [&](int drafts, size_t graph_bytes) {
            return compute_auto_context_budget_for(free_b, total_b, true, cfg, true, 4, 1024, 0, 0, 152, true, 0, true, 8192, 5, drafts, graph_bytes);
        };
        const AutoContextBudget g0 = graphs_for(3, 0);
        CHECK(g0.graph_cache_bytes == 0 && g0.reserved_headroom_bytes == d3.reserved_headroom_bytes &&
              g0.max_total_context_tokens == d3.max_total_context_tokens);
        for (int drafts : {3, 7}) {
            const AutoContextBudget without = graphs_for(drafts, 0), with = graphs_for(drafts, g64);
            CHECK(with.graph_cache_bytes == g64 && with.reserved_headroom_bytes == without.reserved_headroom_bytes + g64);
            const int lost = without.max_total_context_tokens - with.max_total_context_tokens;
            CHECK(lost >= static_cast<int>(g64 / blk) * kKvBlockTokens && lost <= static_cast<int>(g64 / blk + 1) * kKvBlockTokens);
        }
        // the limit in force: none at the default depth, 120 MiB with a depth above 3, the variable wins
        CHECK(graph_cache_mib_in_force(nullptr, 3) == 0 && graph_cache_mib_in_force(nullptr, 7) == 120 && graph_cache_mib_in_force("32", 7) == 32);
        // a draft rule in force and no variable: 120 MiB (the value that production sets by name); the variable wins
        CHECK(graph_cache_mib_in_force(nullptr, 3, true, 3, kGraphCacheDeepMibDefault, nullptr, true) == 120 &&
              graph_cache_mib_in_force("0", 3, true, 3, kGraphCacheDeepMibDefault, nullptr, true) == 0);
        // The environment of this test has no depth switch and no budget variable: the limit follows the two draft
        // rules by the process switches (the code default: both on with the row class, so 120 MiB), for each chunk.
        if (!std::getenv("INK4060_SPEC_DEPTH") && !std::getenv("INK4060_GRAPH_CACHE_MIB")) {
            const size_t want = ModelRunner::draft_rules_env() ? 120 * MiB : 0;
            CHECK(ModelRunner::graph_cache_limit_bytes(1024, true) == want && ModelRunner::graph_cache_limit_bytes(8, true) == want);
            if (!std::getenv("INK4060_SPEC_SMALL") && !std::getenv("INK4060_DRAFT_CONF_RULE")) {
                CHECK(ModelRunner::draft_rules_env() == ModelRunner::one_row_class_env());
                CHECK(ModelRunner::draft_rules_env() == (ModelRunner::spec_small_env() == 16));
            }
        }
        CHECK(ModelRunner::graph_cache_limit_bytes(1024, false) == 0);
        // the server has 2 shapes for a round of 4 streams with the bounded depth rule, 1 for fewer streams
        CHECK(spec_bounded_shape_count(4, 7) == 2 && spec_bounded_shape_count(3, 7) == 1 && spec_bounded_shape_count(2, 7) == 1);
    }
    // The under-load clock reading: idle states (P8 210 MHz, P5 up to about 1065 MHz) do not count.
    CHECK(!ContinuousScheduler::gpu_load_reading_ok(210) && !ContinuousScheduler::gpu_load_reading_ok(1065));
    CHECK(ContinuousScheduler::gpu_load_reading_ok(2000) && ContinuousScheduler::gpu_load_reading_ok(2805));
    // Memory view: values are consistent when the system gives them (NVML and DXGI on Windows; nothing elsewhere).
    const GpuMemoryView mv = query_gpu_memory_view();
    if (mv.has_physical) {
        CHECK(mv.physical_total_mib > 1024.0 && mv.physical_free_mib >= 0.0 && mv.physical_free_mib <= mv.physical_total_mib);
        CHECK(mv.physical_used_mib >= 0.0 && mv.physical_used_mib <= mv.physical_total_mib);
    } else {
        CHECK(mv.physical_free_mib == -1.0 && mv.physical_total_mib == -1.0);
    }
    if (mv.has_process) {
        CHECK(mv.process_dedicated_mib >= 0.0 && mv.process_shared_mib >= 0.0 && mv.process_dedicated_budget_mib > 0.0);
    } else {
        CHECK(mv.process_dedicated_mib == -1.0 && mv.process_shared_mib == -1.0);
    }
    std::printf("       memory view: physical %d (free %.1f of %.1f MiB), process %d (dedicated %.1f, budget %.1f, shared %.1f MiB)\n",
                mv.has_physical ? 1 : 0, mv.physical_free_mib, mv.physical_total_mib, mv.has_process ? 1 : 0,
                mv.process_dedicated_mib, mv.process_dedicated_budget_mib, mv.process_shared_mib);
    const AutoContextBudget ref = size_for(2662ULL * MiB, false, 512);
    const AutoContextBudget ref_on = size_for(2662ULL * MiB, true, 512);
    std::printf("[PASS] test_context_budget_rule (pair scratch %zu B = %.4f MiB; at 2662 MiB free: pool %d tokens, %d with the "
                "switch and the default headroom; candidate headroom 152: largest difference to today %d tokens)\n",
                extra, extra / (1024.0 * 1024.0), ref.max_total_context_tokens, ref_on.max_total_context_tokens, max_gap_tokens);
    return 0;
}

static int test_vision_preprocess_and_multimodal_template(const std::string& cfg_path) {
    InklingConfig cfg{};
    std::string err;
    CHECK(test_fixture::load_test_config(cfg_path, cfg, nullptr, &err));
    CHECK(cfg.vision.enabled);
    CHECK(cfg.vision.native_patch_size == 20);
    CHECK(cfg.vision.adapter_merge_size == 2);
    CHECK(cfg.vision.hidden_size == 1024);
    CHECK(cfg.vision.num_hidden_layers == 23);
    CHECK(cfg.vision.num_attention_heads == 16);
    CHECK(cfg.vision.posemb_grid_size == 32);
    CHECK(cfg.vision.projection_hidden_dim == 4096);
    CHECK(cfg.vision.text_hidden_size == 2304);

    // 1. Base64 + PPM decode roundtrip
    const std::string ppm_raw("P6\n2 2\n255\n\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff", 23);
    // Encode base64 manually for test
    static const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    for (size_t i = 0; i < ppm_raw.size(); i += 3) {
        uint32_t v = static_cast<uint8_t>(ppm_raw[i]) << 16;
        if (i + 1 < ppm_raw.size()) v |= static_cast<uint8_t>(ppm_raw[i + 1]) << 8;
        if (i + 2 < ppm_raw.size()) v |= static_cast<uint8_t>(ppm_raw[i + 2]);
        b64.push_back(kB64[(v >> 18) & 63]);
        b64.push_back(kB64[(v >> 12) & 63]);
        b64.push_back((i + 1 < ppm_raw.size()) ? kB64[(v >> 6) & 63] : '=');
        b64.push_back((i + 2 < ppm_raw.size()) ? kB64[v & 63] : '=');
    }
    RgbImage img{};
    CHECK(VisionEncoder::decode_image_url_or_path("data:image/x-portable-pixmap;base64," + b64, img, &err));
    CHECK(img.width == 2 && img.height == 2);
    CHECK(img.rgb.size() == 12);
    CHECK(img.rgb[0] == 255 && img.rgb[1] == 0 && img.rgb[2] == 0);
    CHECK(img.rgb[9] == 255 && img.rgb[10] == 255 && img.rgb[11] == 255);
    CHECK(img.content_hash != 0);

    // 2. Preprocess grid & padding check (50x90 -> 2x3 merged tokens = 6 merged, 24 native patches, T=25)
    RgbImage img2{};
    img2.width = 90;
    img2.height = 50;
    img2.rgb.assign(90 * 50 * 3, 255);
    std::vector<uint16_t> patches;
    std::vector<int32_t> meta;
    int gh_m = 0, gw_m = 0;
    VisionEncoder::preprocess_image(img2, cfg.vision, 1024, patches, meta, gh_m, gw_m);
    CHECK(gh_m == 2 && gw_m == 3);
    CHECK(patches.size() == static_cast<size_t>(2 * 3 * 4) * 1200ULL);
    CHECK(meta.size() == static_cast<size_t>(1 + 24) * 2ULL);
    CHECK(meta[0] == -1 && meta[1] == -1);  // CLS
    CHECK(meta[2] == 0 && meta[3] == 0);    // first native patch

    // 3. Multimodal chat template rendering & refusals
    ChatMessage um{};
    um.role = "user";
    um.parts.push_back(ChatContentPart{"image", "", 1});
    um.parts.push_back(ChatContentPart{"text", "What is in this image?", 1});
    std::string rendered;
    CHECK(BpeTokenizer::render_chat_template({um}, "none", rendered, &err));
    CHECK(rendered.find("<|message_user|><|content_image|><|unused_200054|><|end_message|>") != std::string::npos);
    CHECK(rendered.find("<|message_user|><|content_text|>What is in this image?<|end_message|>") != std::string::npos);

    // Audio input must be cleanly refused
    ChatMessage am{};
    am.role = "user";
    am.parts.push_back(ChatContentPart{"audio", "", 1});
    CHECK(!BpeTokenizer::render_chat_template({am}, "none", rendered, &err));

    // Image in system role must be refused
    ChatMessage sm{};
    sm.role = "system";
    sm.parts.push_back(ChatContentPart{"image", "", 1});
    CHECK(!BpeTokenizer::render_chat_template({sm}, "none", rendered, &err));

    std::printf("[PASS] test_vision_preprocess_and_multimodal_template\n");
    return 0;
}

// The built-in prefill chunk limit is 1024 rows (server and runner); the live command line also passes --chunk 1024.
static int test_prefill_chunk_default() {
    CHECK(ServerConfig{}.prefill_chunk_tokens == 1024);
    CHECK(RunnerConfig{}.max_prefill_chunk == 1024);
    std::printf("[PASS] test_prefill_chunk_default (server and runner default: 1024 rows)\n");
    return 0;
}

int main(int argc, char** argv) {
    const std::string cfg_path = (argc > 1) ? argv[1] : "";
    if (test_prefill_chunk_default() != 0) return 1;
    if (test_utf8_streaming_splitter() != 0) return 1;
    if (test_chunked_http_decoder() != 0) return 1;
    if (test_fused_evict_target() != 0) return 1;
    if (test_fused_blocks_ready_mock_pool() != 0) return 1;
    if (test_json_escape() != 0) return 1;
    if (test_sampling_probs_top_p() != 0) return 1;
    if (test_auto_context_budget(cfg_path) != 0) return 1;
    if (test_context_budget_rule(cfg_path) != 0) return 1;
    if (test_vision_preprocess_and_multimodal_template(cfg_path) != 0) return 1;
    std::printf("\nALL HTTP/SAMPLING/AUTO-CTX/VISION UNIT TESTS PASSED!\n");
    return 0;
}
