#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "engine/dspark.hpp"
#include "engine/launch_counters.hpp"
#include "engine/model_runner.hpp"
#include "engine/round_profile.hpp"
#include "engine/vision.hpp"
#include "format/ik4060_loader.hpp"
#include "server/http_server.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace ink4060;

namespace {

// "[LAUNCH-COUNT]" line: every fast-path launch counter (engine/launch_counters.hpp), "name=value" fields.
void print_launch_counts() {
    std::printf("    [LAUNCH-COUNT]");
    for (const LaunchCounter& c : launch_counters()) std::printf(" %s=%llu", c.name, static_cast<unsigned long long>(c.value));
    std::printf(" spec_deep_rounds=%llu spec_split=%llu ntile_mask=%d ntile_selfcheck=%d",
                static_cast<unsigned long long>(ModelRunner::spec_deep_rounds()),
                static_cast<unsigned long long>(ModelRunner::spec_split_launches()), attn_tc_ntile_mask(),
                attn_tc_ntile_selfcheck_state());
    std::printf(" (a graph capture counts once, a replay does not count)\n");
}

void query_vram_mib(double& used_mib, double& total_mib, double& free_mib) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        constexpr double MiB = 1024.0 * 1024.0;
        total_mib = total_b / MiB;
        free_mib = free_b / MiB;
        used_mib = (total_b - free_b) / MiB;
    } else {
        used_mib = total_mib = free_mib = 0.0;
    }
}

bool check_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

std::vector<int32_t> make_synthetic_context(const BpeTokenizer& tok, int target_tokens) {
    const std::string block =
        "def quicksort(arr):\n"
        "    if len(arr) <= 1:\n"
        "        return arr\n"
        "    pivot = arr[len(arr) // 2]\n"
        "    left = [x for x in arr if x < pivot]\n"
        "    mid = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + mid + quicksort(right)\n\n"
        "# Analyze the time complexity and memory layout of the sorting routine above.\n";
    auto unit = tok.encode(block, false);
    std::vector<int32_t> out;
    out.reserve(target_tokens);
    while (static_cast<int>(out.size()) < target_tokens) {
        const int need = target_tokens - static_cast<int>(out.size());
        const int take = std::min<int>(need, static_cast<int>(unit.size()));
        out.insert(out.end(), unit.begin(), unit.begin() + take);
    }
    return out;
}

int run_phase4_benchmarks(ModelRunner& runner, DynamicKvPool& pool, PrefixCache& pcache,
                          const BpeTokenizer& tok, const InklingConfig& cfg,
                          const std::vector<int>& ctx_lengths) {
    std::string err;
    SamplingParams greedy{};
    greedy.temperature = 0.0f;

    double used_mib = 0, total_mib = 0, free_mib = 0;
    query_vram_mib(used_mib, total_mib, free_mib);
    std::printf("\n=== PHASE 4 FULL-MODEL BASELINES (RTX 4060 Ti 16 GB) ===\n");
    std::printf("VRAM Loaded (weights + KV pool + scratch): %.1f / %.1f MiB (free=%.1f MiB, pool_max=%zu tok)\n",
                used_mib, total_mib, free_mib, pool.stats().max_tokens_capacity());

    // -------------------------------------------------------------------------
    // 1. Coherent Real Generation Sanity Check (Code + Text, effort=none)
    // -------------------------------------------------------------------------
    auto run_chat_sample = [&](const char* label, const std::string& sys, const std::string& user,
                               const std::string& effort, int max_gen) -> bool {
        std::vector<ChatMessage> msgs;
        if (!sys.empty()) msgs.push_back({"system", sys, "", ""});
        msgs.push_back({"user", user, "", ""});
        std::string prompt_str;
        if (!BpeTokenizer::render_chat_template(msgs, effort, prompt_str, &err)) {
            std::fprintf(stderr, "render_chat_template failed: %s\n", err.c_str());
            return false;
        }
        auto ids = tok.encode(prompt_str, true);
        SequenceKvState seq{};
        seq.local_slot_id = pool.acquire_local_slot();
        if (seq.local_slot_id < 0) return false;

        int32_t next_tok = -1;
        std::vector<float> first_logits;
        auto t0 = std::chrono::steady_clock::now();
        if (!runner.prefill(seq, ids.data(), static_cast<int>(ids.size()), true, &next_tok, &first_logits, &err)) {
            std::fprintf(stderr, "prefill failed: %s\n", err.c_str());
            seq.release_all(pool);
            return false;
        }
        const double ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!check_finite(first_logits)) {
            std::fprintf(stderr, "FAIL: NaN/Inf detected in logits!\n");
            seq.release_all(pool);
            return false;
        }
        std::vector<int32_t> gen;
        gen.push_back(next_tok);
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 1; i < max_gen; ++i) {
            if (next_tok == cfg.eos_token_id) break;
            if (!runner.decode_step(seq, next_tok, greedy, &next_tok, nullptr, &err)) {
                std::fprintf(stderr, "decode failed: %s\n", err.c_str());
                seq.release_all(pool);
                return false;
            }
            gen.push_back(next_tok);
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const double dec_tps = (gen.size() > 1 && dec_ms > 0.0) ? ((gen.size() - 1) * 1000.0 / dec_ms) : 0.0;
        std::string text = tok.decode(gen, false);
        std::printf("\n--- Sample [%s] (prompt=%zu tok, TTFT=%.1f ms, gen=%zu tok, %.2f tok/s, finite=YES) ---\n%s\n",
                    label, ids.size(), ttft_ms, gen.size(), dec_tps, text.c_str());
        std::fflush(stdout);
        seq.release_all(pool);
        return true;
    };

    if (!run_chat_sample("qa_none", "You are a concise, accurate assistant.", "Explain Mixture-of-Experts routing in two sentences.", "none", 96)) return 1;
    if (!run_chat_sample("code_none", "", "Write a Python function `is_prime(n)` and briefly explain its time complexity.", "none", 128)) return 1;

    // -------------------------------------------------------------------------
    // 2. Teacher-Forced Perplexity / Avg NLL Sanity Check
    // -------------------------------------------------------------------------
    {
        const std::string ppl_text =
            "In computer science, a hash table is a data structure that implements an associative array, "
            "mapping keys to values using a hash function to compute an index into an array of buckets or slots. "
            "When two distinct keys hash to the same bucket, a collision occurs and is resolved using chaining or open addressing. "
            "Well-designed hash tables achieve amortized O(1) lookup, insertion, and deletion time complexity.\n"
            "def binary_search(nums, target):\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] == target:\n"
            "            return mid\n"
            "        elif nums[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n";
        auto ppl_ids = tok.encode(ppl_text, false);
        SequenceKvState seq{};
        seq.local_slot_id = pool.acquire_local_slot();
        double ppl = 0.0, nll = 0.0;
        if (!runner.eval_perplexity(seq, ppl_ids, ppl, nll, &err)) {
            std::fprintf(stderr, "eval_perplexity failed: %s\n", err.c_str());
            seq.release_all(pool);
            return 1;
        }
        seq.release_all(pool);
        std::printf("\n[QUALITY] Teacher-forced sanity check (%zu tokens): avg_NLL = %.4f, PPL = %.3f\n",
                    ppl_ids.size(), nll, ppl);
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // 3. Plain Decode Speed A/B: Eager vs CUDA Graph vs CUDA Graph + L2 Pinning
    // -------------------------------------------------------------------------
    {
        auto bench_mode = [&](bool graph, bool l2, int gen_steps, std::vector<float>& out_logits, double& out_tps, double& out_ms) -> bool {
            runner.set_cuda_graph(graph);
            if (!runner.set_l2_pinning(l2, &err)) return false;
            auto ids = make_synthetic_context(tok, 128);
            SequenceKvState seq{};
            seq.local_slot_id = pool.acquire_local_slot();
            if (seq.local_slot_id < 0) return false;
            int32_t nt = -1;
            if (!runner.prefill(seq, ids.data(), static_cast<int>(ids.size()), true, &nt, nullptr, &err)) {
                seq.release_all(pool);
                return false;
            }
            // Warmup 3 steps (graph capture happens on step 0)
            for (int i = 0; i < 3; ++i) {
                if (!runner.decode_step(seq, nt, greedy, &nt, nullptr, &err)) {
                    seq.release_all(pool);
                    return false;
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen_steps; ++i) {
                std::vector<float>* lp = (i == gen_steps - 1) ? &out_logits : nullptr;
                if (!runner.decode_step(seq, nt, greedy, &nt, lp, &err)) {
                    seq.release_all(pool);
                    return false;
                }
            }
            const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out_ms = total_ms / gen_steps;
            out_tps = 1000.0 / out_ms;
            seq.release_all(pool);
            return true;
        };

        std::vector<float> l_eager, l_graph_nol2, l_graph_l2;
        double tps_eager = 0, ms_eager = 0;
        double tps_gnol2 = 0, ms_gnol2 = 0;
        double tps_gl2 = 0, ms_gl2 = 0;
        if (!bench_mode(false, true, 60, l_eager, tps_eager, ms_eager)) return 1;
        if (!bench_mode(true, false, 60, l_graph_nol2, tps_gnol2, ms_gnol2)) return 1;
        if (!bench_mode(true, true, 60, l_graph_l2, tps_gl2, ms_gl2)) return 1;

        const float d_eg = max_abs_diff(l_eager, l_graph_l2);
        const float d_l2 = max_abs_diff(l_graph_l2, l_graph_nol2);
        std::printf("\n=== PLAIN DECODE A/B (NO DSpark, 48 visits, 128-tok ctx) ===\n");
        std::printf("  Eager Stream (L2=ON)     : %6.2f tok/s (%.2f ms/tok)\n", tps_eager, ms_eager);
        std::printf("  WDDM CUDA Graph (L2=OFF) : %6.2f tok/s (%.2f ms/tok) [%.2fx vs eager, nodes=%zu]\n",
                    tps_gnol2, ms_gnol2, ms_eager / ms_gnol2, runner.graph_num_nodes());
        std::printf("  WDDM CUDA Graph (L2=ON)  : %6.2f tok/s (%.2f ms/tok) [%.2fx vs eager, L2=%.2f MiB]\n",
                    tps_gl2, ms_gl2, ms_eager / ms_gl2, runner.l2_pinned_bytes() / (1024.0 * 1024.0));
        std::printf("  Logit Parity             : eager_vs_graph_max_diff=%.7f, l2_on_vs_off_max_diff=%.7f\n", d_eg, d_l2);
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // 4. Context Scaling: Prefill tok/s & Decode tok/s & VRAM across 2K..100K+
    // -------------------------------------------------------------------------
    runner.set_cuda_graph(true);
    (void)runner.set_l2_pinning(true, &err);
    std::printf("\n=== CONTEXT SCALING (Prefill & Plain Decode, %s Paged KV, CUDA Graph + L2) ===\n",
                pool.layout().label());
    for (int ctx : ctx_lengths) {
        if (static_cast<size_t>(ctx + 32) > pool.stats().max_tokens_capacity()) {
            std::printf("  [%6d tok] skipped (exceeds pool capacity %zu)\n", ctx, pool.stats().max_tokens_capacity());
            continue;
        }
        auto ids = make_synthetic_context(tok, ctx);
        SequenceKvState seq{};
        seq.local_slot_id = pool.acquire_local_slot();
        if (seq.local_slot_id < 0) return 1;

        int32_t nt = -1;
        auto tp0 = std::chrono::steady_clock::now();
        if (!runner.prefill(seq, ids.data(), ctx, true, &nt, nullptr, &err)) {
            std::fprintf(stderr, "prefill(%d) failed: %s\n", ctx, err.c_str());
            seq.release_all(pool);
            return 1;
        }
        const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const double pre_tps = ctx * 1000.0 / pre_ms;

        // Warmup 2 decode steps then time 32 decode steps
        for (int i = 0; i < 2; ++i) {
            if (!runner.decode_step(seq, nt, greedy, &nt, nullptr, &err)) {
                seq.release_all(pool);
                return 1;
            }
        }
        const int dec_steps = 32;
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < dec_steps; ++i) {
            if (!runner.decode_step(seq, nt, greedy, &nt, nullptr, &err)) {
                seq.release_all(pool);
                return 1;
            }
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const double dec_tps = dec_steps * 1000.0 / dec_ms;
        query_vram_mib(used_mib, total_mib, free_mib);

        std::printf("  [%6d tok] Prefill: %7.1f tok/s (%.2fs) | Decode: %5.2f tok/s (%.2f ms/tok) | VRAM: %.0f / %.0f MiB | KV blks: %zu\n",
                    ctx, pre_tps, pre_ms / 1000.0, dec_tps, dec_ms / dec_steps, used_mib, total_mib, seq.global_blocks.size());
        std::fflush(stdout);
        seq.release_all(pool);
    }

    // -------------------------------------------------------------------------
    // 5. Real-Model Priority-B End-to-End Proofs
    // -------------------------------------------------------------------------
    std::printf("\n=== PRIORITY-B END-TO-END PROOFS (FULL REAL 26.4B MODEL) ===\n");
    {
        // 5a. Cross-Request System Prompt Reuse (1024-token System Prompt)
        auto sys_ids = make_synthetic_context(tok, 1024);
        auto userA_ids = tok.encode("Summarize the quicksort function in one sentence.", false);
        auto userB_ids = tok.encode("What is the worst-case time complexity of the code above?", false);
        std::vector<int32_t> fullB = sys_ids;
        fullB.insert(fullB.end(), userB_ids.begin(), userB_ids.end());

        // Cold full prefill of sys + userB
        SequenceKvState s_cold{};
        s_cold.local_slot_id = pool.acquire_local_slot();
        int32_t cold_nt = -1;
        std::vector<float> cold_logits;
        auto tc0 = std::chrono::steady_clock::now();
        if (!runner.prefill(s_cold, fullB.data(), static_cast<int>(fullB.size()), true, &cold_nt, &cold_logits, &err)) return 1;
        const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        std::vector<int32_t> cold_gen = {cold_nt};
        for (int i = 0; i < 8; ++i) {
            int32_t nt = -1;
            if (!runner.decode_step(s_cold, cold_gen.back(), greedy, &nt, nullptr, &err)) return 1;
            cold_gen.push_back(nt);
        }
        s_cold.release_all(pool);

        // Request A caches sys_ids and stays active (if >= 2 slots)
        SequenceKvState s_reqA{};
        s_reqA.local_slot_id = pool.acquire_local_slot();
        if (!runner.prefill(s_reqA, sys_ids.data(), static_cast<int>(sys_ids.size()), false, nullptr, nullptr, &err)) return 1;
        const int ckpt_toks = pcache.insert_checkpoint(sys_ids, s_reqA);
        int32_t tmpA = -1;
        if (!runner.prefill(s_reqA, userA_ids.data(), static_cast<int>(userA_ids.size()), true, &tmpA, nullptr, &err)) return 1;

        const bool has_slot2 = (pool.stats().max_local_slots >= 2);
        if (!has_slot2) s_reqA.release_all(pool);

        // Independent Request B reuses System Prompt!
        SequenceKvState s_reqB{};
        s_reqB.local_slot_id = pool.acquire_local_slot();
        auto tw0 = std::chrono::steady_clock::now();
        auto acqB = pcache.acquire_prefix(fullB, s_reqB);
        int32_t warm_nt = -1;
        std::vector<float> warm_logits;
        if (!runner.prefill(s_reqB, userB_ids.data(), static_cast<int>(userB_ids.size()), true, &warm_nt, &warm_logits, &err)) return 1;
        const double warm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::vector<int32_t> warm_gen = {warm_nt};
        for (int i = 0; i < 8; ++i) {
            int32_t nt = -1;
            if (!runner.decode_step(s_reqB, warm_gen.back(), greedy, &nt, nullptr, &err)) return 1;
            warm_gen.push_back(nt);
        }
        const float diff_reuse = max_abs_diff(cold_logits, warm_logits);
        std::printf("  [B.3 System Prompt Reuse] ckpt=%d, reused=%d/1024 | cold_TTFT=%.1f ms -> warm_TTFT=%.1f ms (%.2fx) | logit_diff=%.7f | gen_exact=%s\n",
                    ckpt_toks, acqB.reused_tokens, cold_ms, warm_ms, cold_ms / warm_ms,
                    diff_reuse, (warm_gen == cold_gen) ? "YES" : "NO");
        if (has_slot2) s_reqA.release_all(pool);
        s_reqB.release_all(pool);

        // 5b. RAM Parking Demote -> Promote (1K system prompt + 16K turn)
        auto t_park0 = std::chrono::steady_clock::now();
        const size_t parked = pcache.park_prefix_to_ram(sys_ids);
        const double park_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_park0).count();

        SequenceKvState s_reqC{};
        s_reqC.local_slot_id = pool.acquire_local_slot();
        auto t_prom0 = std::chrono::steady_clock::now();
        auto acqC = pcache.acquire_prefix(fullB, s_reqC);
        const double prom_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prom0).count();
        int32_t prom_nt = -1;
        std::vector<float> prom_logits;
        if (!runner.prefill(s_reqC, userB_ids.data(), static_cast<int>(userB_ids.size()), true, &prom_nt, &prom_logits, &err)) return 1;
        std::vector<int32_t> prom_gen = {prom_nt};
        for (int i = 0; i < 8; ++i) {
            int32_t nt = -1;
            if (!runner.decode_step(s_reqC, prom_gen.back(), greedy, &nt, nullptr, &err)) return 1;
            prom_gen.push_back(nt);
        }
        const float diff_prom = max_abs_diff(cold_logits, prom_logits);
        std::printf("  [B.2 RAM Parking 1K] parked=%zu blks (%.1f ms D2H) -> promoted=%zu blks + ckpt (%.1f ms H2D) | logit_diff=%.7f | gen_exact=%s\n",
                    parked, park_ms, acqC.ram_promoted_blocks, prom_ms,
                    diff_prom, (prom_gen == cold_gen) ? "YES" : "NO");
        s_reqC.release_all(pool);

        // 5c. 16K & 64K RAM Parking roundtrip timing (multi-session cold-turn restore)
        for (int park_len : {16384, 65536}) {
            if (pool.stats().max_tokens_capacity() < static_cast<size_t>(park_len + 64)) continue;
            PrefixCache park_cache(pool, 1536ULL * 1024ULL * 1024ULL);
            auto ctx_p = make_synthetic_context(tok, park_len);
            SequenceKvState sp_s{};
            sp_s.local_slot_id = pool.acquire_local_slot();
            int32_t cold_p_nt = -1;
            if (!runner.prefill(sp_s, ctx_p.data(), park_len, true, &cold_p_nt, nullptr, &err)) return 1;
            auto ts0 = std::chrono::steady_clock::now();
            const int cp = park_cache.insert_checkpoint(ctx_p, sp_s);
            const double ckpt_p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            int32_t cold_p_next = -1;
            if (!runner.decode_step(sp_s, cold_p_nt, greedy, &cold_p_next, nullptr, &err)) return 1;
            sp_s.release_all(pool);

            auto tp_0 = std::chrono::steady_clock::now();
            const size_t pk = park_cache.park_prefix_to_ram(ctx_p);
            const double park_p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp_0).count();

            SequenceKvState sp_r{};
            sp_r.local_slot_id = pool.acquire_local_slot();
            auto tr_0 = std::chrono::steady_clock::now();
            auto acq_p = park_cache.acquire_prefix(ctx_p, sp_r);
            const double prom_p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr_0).count();
            int32_t prom_p_next = -1;
            if (!runner.decode_step(sp_r, cold_p_nt, greedy, &prom_p_next, nullptr, &err)) return 1;
            std::printf("  [B.2 RAM Parking %dK] ckpt=%d (%.1f ms) | park=%zu blks (%.1f ms D2H) | promote+restore=%zu blks (%.1f ms H2D) | next_tok_exact=%s\n",
                        park_len / 1024, cp, ckpt_p_ms, pk, park_p_ms, acq_p.ram_promoted_blocks, prom_p_ms,
                        (prom_p_next == cold_p_next) ? "YES" : "NO");
            sp_r.release_all(pool);
        }

        // 5d. Dynamic Total KV Pool Concurrency (2 variable-length streams sharing one pool, no fixed --parallel)
        if (pool.stats().max_local_slots >= 2 && pool.stats().max_tokens_capacity() >= 10500) {
            auto c_short = make_synthetic_context(tok, 1024);
            auto c_long = make_synthetic_context(tok, 8192);
            SequenceKvState s_solo{};
            s_solo.local_slot_id = pool.acquire_local_slot();
            int32_t solo_t = -1;
            if (!runner.prefill(s_solo, c_long.data(), static_cast<int>(c_long.size()), true, &solo_t, nullptr, &err)) return 1;
            std::vector<int32_t> solo_gen = {solo_t};
            for (int i = 0; i < 4; ++i) {
                int32_t nt = -1;
                if (!runner.decode_step(s_solo, solo_gen.back(), greedy, &nt, nullptr, &err)) return 1;
                solo_gen.push_back(nt);
            }
            s_solo.release_all(pool);

            SequenceKvState sa{}, sb{};
            sa.local_slot_id = pool.acquire_local_slot();
            sb.local_slot_id = pool.acquire_local_slot();
            int32_t ta = -1, tb = -1;
            if (!runner.prefill(sa, c_short.data(), static_cast<int>(c_short.size()), true, &ta, nullptr, &err)) return 1;
            if (!runner.prefill(sb, c_long.data(), static_cast<int>(c_long.size()), true, &tb, nullptr, &err)) return 1;
            const size_t used_blks = pool.stats().used_vram_blocks;
            std::vector<int32_t> conc_gen = {tb};
            for (int i = 0; i < 4; ++i) {
                int32_t nta = -1, ntb = -1;
                if (!runner.decode_step(sa, ta, greedy, &nta, nullptr, &err)) return 1;
                if (!runner.decode_step(sb, tb, greedy, &ntb, nullptr, &err)) return 1;
                ta = nta;
                tb = ntb;
                conc_gen.push_back(tb);
            }
            sa.release_all(pool);
            sb.release_all(pool);
            std::printf("  [B.1 Dynamic KV Pool Concurrency] 1K+8K concurrent active blks=%zu/%zu (free_after=%zu) | 8K_gen_exact=%s\n",
                        used_blks, pool.stats().total_vram_blocks, pool.stats().free_vram_blocks,
                        (conc_gen == solo_gen) ? "YES" : "NO");
        }
        std::fflush(stdout);
    }

    return 0;
}

std::string kld_benchmark_corpus() {
    return
        "In computer science, a hash table is a data structure that implements an associative array, "
        "mapping keys to values using a hash function to compute an index into an array of buckets or slots. "
        "When two distinct keys hash to the same bucket, a collision occurs and is resolved using chaining or open addressing. "
        "Well-designed hash tables achieve amortized O(1) lookup, insertion, and deletion time complexity.\n\n"
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = lo + (hi - lo) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        elif nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
        "Theorem (Bayes' Rule): For events A and B with P(B) > 0, P(A|B) = P(B|A) * P(A) / P(B). "
        "Consider a binary symmetric channel with crossover probability p = 0.05. "
        "The Shannon capacity is C = 1 - H_2(p) = 1 + p log_2(p) + (1-p) log_2(1-p) bits per channel use.\n\n"
        "template <typename T>\n"
        "void ring_push(std::vector<T>& buf, size_t& head, const T& val) {\n"
        "    buf[head] = val;\n"
        "    head = (head + 1) % buf.size();\n"
        "}\n\n"
        "During modern GPU inference on memory-bandwidth-bound hardware, weight quantization reduces HBM traffic "
        "while preserving distribution fidelity. Measuring Kullback-Leibler divergence against the native checkpoint "
        "reveals subtle calibration drift long before perplexity visibly degrades.\n";
}

bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

struct KldOptions {
    std::string dump_path;
    std::string ref_path;
    std::string corpus_path;   // --kld-corpus: text file instead of the built-in passage
    std::string prefix_file;   // --kld-prefix-file: long-context source (defaults to --kld-corpus)
    int prefix_tokens = 0;     // --kld-prefix N: prefill N tokens of context before scoring
    int score_tokens = 0;      // --kld-tokens M: tokens to score (0 = all corpus tokens, or 512 with a prefix)
    int chunk_rows = 1;        // --kld-chunk-rows R: score every R-th token from an R-row forward (multi-row path)
    int ref_rows = 1;          // --kld-ref-rows Q: the reference was dumped with --kld-chunk-rows Q
    bool per_token = false;    // --kld-per-token: one "[KLD-TOK]" line for each compared token
};

// Teacher-forced KLD / Top-1 / Top-5 against a dumped reference distribution.
// Without a prefix: scores tokens 1..M of the corpus (each predicted from all earlier tokens).
// With --kld-prefix N: tokens [0, N-1) are prefilled in chunks, then tokens N..N+M-1 are scored by
// teacher-forced decode steps, so each scored token sees at least N tokens of context.
// Dump format (unchanged): uint32 T, uint32 V, then T x V float32 log-probs. The reference must come from a
// run with the same tokens (same corpus, prefix and M); only T is checked.
// A dump with --kld-chunk-rows R > 1 holds only the scored tokens (every R-th token, T = M / R rows). A later run
// reads it with --kld-ref-rows R; its own --kld-chunk-rows can be another value, and the tokens that the two
// runs both score are compared (A/B of an output-changing kernel against a different row grouping).
int run_kld_eval(ModelRunner& runner, DynamicKvPool& pool, const BpeTokenizer& tok, const KldOptions& opt) {
    std::string err;
    std::vector<int32_t> ids;
    std::string source = "built-in";
    size_t start = 0;
    size_t T = 0;
    if (opt.prefix_tokens > 0) {
        const std::string& path = !opt.prefix_file.empty() ? opt.prefix_file : opt.corpus_path;
        std::string text;
        if (path.empty() || !read_text_file(path, text)) {
            std::fprintf(stderr, "--kld-prefix needs a readable --kld-prefix-file or --kld-corpus (got '%s')\n", path.c_str());
            return 1;
        }
        source = path;
        ids = tok.encode(text, false);
        T = static_cast<size_t>(opt.score_tokens > 0 ? opt.score_tokens : 512);
        const size_t need = static_cast<size_t>(opt.prefix_tokens) + T;
        if (ids.size() < need) {
            std::fprintf(stderr, "KLD source has %zu tokens; prefix %d + scored %zu needs %zu\n",
                         ids.size(), opt.prefix_tokens, T, need);
            return 1;
        }
        ids.resize(need);
        start = static_cast<size_t>(opt.prefix_tokens) - 1;
    } else {
        if (!opt.corpus_path.empty()) {
            std::string text;
            if (!read_text_file(opt.corpus_path, text)) {
                std::fprintf(stderr, "Failed to read --kld-corpus file: %s\n", opt.corpus_path.c_str());
                return 1;
            }
            source = opt.corpus_path;
            ids = tok.encode(text, false);
        } else {
            ids = tok.encode(kld_benchmark_corpus(), false);
        }
        if (ids.size() < 2) {
            std::fprintf(stderr, "KLD corpus too short (%zu tokens)\n", ids.size());
            return 1;
        }
        T = ids.size() - 1;
        if (opt.score_tokens > 0) T = std::min(T, static_cast<size_t>(opt.score_tokens));
    }
    const std::string& dump_path = opt.dump_path;
    const std::string& ref_path = opt.ref_path;
    // The reference is streamed one token row at a time (a 10K-token dump is about 8 GB).
    std::vector<float> ref_lps;
    FILE* ref_fp = nullptr;
    uint32_t ref_T = 0, ref_V = 0;
    if (!ref_path.empty()) {
        ref_fp = std::fopen(ref_path.c_str(), "rb");
        if (!ref_fp) {
            std::fprintf(stderr, "Failed to open KLD reference file: %s\n", ref_path.c_str());
            return 1;
        }
        if (std::fread(&ref_T, 4, 1, ref_fp) != 1 || std::fread(&ref_V, 4, 1, ref_fp) != 1) {
            std::fclose(ref_fp);
            return 1;
        }
        const size_t want_T = T / static_cast<size_t>(std::max(1, opt.ref_rows));
        if (ref_T != want_T) {
            std::fprintf(stderr, "KLD ref token count mismatch: ref=%u vs cur=%zu\n", ref_T, want_T);
            std::fclose(ref_fp);
            return 1;
        }
        ref_lps.resize(ref_V);
    }
    auto close_ref = [&]() { if (ref_fp) { std::fclose(ref_fp); ref_fp = nullptr; } };

    SequenceKvState seq{};
    seq.local_slot_id = pool.acquire_local_slot();
    if (seq.local_slot_id < 0) return 1;
    SamplingParams greedy{};
    greedy.temperature = 0.0f;

    double prefill_s = 0.0;
    if (start > 0) {
        const auto tp0 = std::chrono::steady_clock::now();
        if (!runner.prefill(seq, ids.data(), static_cast<int>(start), false, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "KLD prefix prefill failed (%zu tokens): %s\n", start, err.c_str());
            seq.release_all(pool);
            return 1;
        }
        prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("[KLD-EVAL] Prefilled %zu context tokens in %.1f s (%.0f tok/s)\n",
                    start, prefill_s, prefill_s > 0.0 ? start / prefill_s : 0.0);
        std::fflush(stdout);
    }

    FILE* dump_fp = nullptr;
    double sum_nll = 0.0;
    double sum_kld = 0.0;
    std::vector<double> per_tok_kld;
    per_tok_kld.reserve(T);
    size_t top1_match = 0;
    size_t top5_match = 0;
    double sum_maxdp = 0.0, max_maxdp = 0.0, sum_rms = 0.0, max_kld = 0.0;
    std::vector<float> logits;
    std::vector<float> lps;

    const int R = std::max(1, opt.chunk_rows);
    const size_t ref_R = static_cast<size_t>(std::max(1, opt.ref_rows));
    size_t n_scored = 0;
    for (size_t j = 0; j < T; ++j) {
        const size_t i = start + j;
        int32_t pred = -1;
        const bool ref_has = ref_fp && (j + 1) % ref_R == 0;   // the reference holds a row for this token
        // R > 1: tokens [i+1-R, i] run as one R-row forward (multi-row kernels); only its last row is scored.
        if (R > 1 && (j + 1) % static_cast<size_t>(R) != 0) {
            // The reference is streamed: read past the row of a token that is not scored, so that
            // scored token j stays aligned with its reference row.
            if (ref_has && std::fread(ref_lps.data(), sizeof(float), ref_V, ref_fp) != ref_V) {
                std::fprintf(stderr, "Truncated KLD reference file at token %zu\n", j);
                close_ref();
                seq.release_all(pool);
                return 1;
            }
            continue;
        }
        const bool ok = (R > 1)
                            ? runner.prefill(seq, ids.data() + (i + 1 - R), R, true, &pred, &logits, &err)
                            : runner.decode_step(seq, ids[i], greedy, &pred, &logits, &err);
        ++n_scored;
        if (!ok) {
            std::fprintf(stderr, "KLD decode_step failed at %zu: %s\n", i, err.c_str());
            if (dump_fp) std::fclose(dump_fp);
            close_ref();
            seq.release_all(pool);
            return 1;
        }
        const uint32_t V = static_cast<uint32_t>(logits.size());
        if (n_scored == 1 && !dump_path.empty()) {
            dump_fp = std::fopen(dump_path.c_str(), "wb");
            if (!dump_fp) {
                std::fprintf(stderr, "Failed to open dump path: %s\n", dump_path.c_str());
                seq.release_all(pool);
                return 1;
            }
            const uint32_t t_u32 = static_cast<uint32_t>(T / static_cast<size_t>(R));
            std::fwrite(&t_u32, 4, 1, dump_fp);
            std::fwrite(&V, 4, 1, dump_fp);
        }
        if (ref_fp && V != ref_V) {
            std::fprintf(stderr, "KLD ref vocab mismatch: ref=%u vs cur=%u\n", ref_V, V);
            if (dump_fp) std::fclose(dump_fp);
            close_ref();
            seq.release_all(pool);
            return 1;
        }
        float mx = logits[0];
        for (float v : logits) mx = std::max(mx, v);
        double sum_exp = 0.0;
        for (float v : logits) sum_exp += std::exp(static_cast<double>(v - mx));
        const double lse = static_cast<double>(mx) + std::log(sum_exp);
        lps.resize(V);
        for (uint32_t v = 0; v < V; ++v) lps[v] = static_cast<float>(static_cast<double>(logits[v]) - lse);
        sum_nll -= static_cast<double>(lps[static_cast<size_t>(ids[i + 1])]);

        if (dump_fp) std::fwrite(lps.data(), sizeof(float), V, dump_fp);
        if (ref_has) {
            if (std::fread(ref_lps.data(), sizeof(float), ref_V, ref_fp) != ref_V) {
                std::fprintf(stderr, "Truncated KLD reference file at token %zu\n", j);
                if (dump_fp) std::fclose(dump_fp);
                close_ref();
                seq.release_all(pool);
                return 1;
            }
            const float* r = ref_lps.data();
            double kl = 0.0, maxdp = 0.0, sq = 0.0;
            uint32_t ref_best = 0, q_best = 0;
            float ref_max = r[0], q_max = lps[0];
            for (uint32_t v = 0; v < ref_V; ++v) {
                if (r[v] > ref_max) { ref_max = r[v]; ref_best = v; }
                if (lps[v] > q_max) { q_max = lps[v]; q_best = v; }
                const double p = std::exp(static_cast<double>(r[v]));
                const double d = static_cast<double>(r[v]) - static_cast<double>(lps[v]);
                kl += p * d;
                maxdp = std::max(maxdp, std::fabs(p - std::exp(static_cast<double>(lps[v]))));
                sq += d * d;
            }
            if (kl < 0.0) kl = 0.0;
            const double rms = std::sqrt(sq / static_cast<double>(ref_V));   // of the log-prob differences
            sum_kld += kl;
            max_kld = std::max(max_kld, kl);
            sum_maxdp += maxdp;
            max_maxdp = std::max(max_maxdp, maxdp);
            sum_rms += rms;
            per_tok_kld.push_back(kl);
            if (q_best == ref_best) ++top1_match;
            int better = 0;
            const float ref_score_in_q = lps[ref_best];
            for (uint32_t v = 0; v < ref_V; ++v) {
                if (lps[v] > ref_score_in_q) ++better;
            }
            if (better < 5) ++top5_match;
            if (opt.per_token) {
                std::printf("[KLD-TOK] j=%zu pos=%zu kl=%.4e maxdp=%.5f rms_lp=%.4f top1=%d top5=%d ref_p1=%.5f ref_top=%u cur_top=%u\n",
                            j, i + 1, kl, maxdp, rms, q_best == ref_best ? 1 : 0, better < 5 ? 1 : 0,
                            std::exp(static_cast<double>(ref_max)), ref_best, q_best);
            }
        }
    }
    if (dump_fp) std::fclose(dump_fp);
    const bool have_ref = (ref_fp != nullptr);
    close_ref();
    seq.release_all(pool);

    if (R > 1) T = n_scored;
    const size_t n_cmp = per_tok_kld.size();
    const double avg_nll = sum_nll / static_cast<double>(T);
    const double ppl = std::exp(avg_nll);
    std::printf("\n[KLD-EVAL] Source=%s | Prefix=%zu | Tokens=%zu | KV=%s | avg_NLL=%.5f | PPL=%.4f",
                source.c_str(), (start > 0 ? start + 1 : 0), T, pool.layout().label(), avg_nll, ppl);
    if (!dump_path.empty()) std::printf(" | dumped=%s", dump_path.c_str());
    if (have_ref && n_cmp > 0) {
        std::sort(per_tok_kld.begin(), per_tok_kld.end());
        const double p99 = per_tok_kld[std::min(per_tok_kld.size() - 1, (per_tok_kld.size() * 99) / 100)];
        const double n = static_cast<double>(n_cmp);
        std::printf(" | KLD=%.6f (p99=%.6f) | Top1=%.2f%% | Top5=%.2f%%",
                    sum_kld / n, p99, 100.0 * top1_match / n, 100.0 * top5_match / n);
        std::printf("\n[KLD-EVAL2] compared=%zu chunk_rows=%d ref_rows=%zu | KLD mean=%.6e median=%.6e p99=%.6e max=%.6e | "
                    "max_prob_diff mean=%.6f max=%.6f | rms_logprob_diff mean=%.5f | top1_same=%zu top5_same=%zu",
                    n_cmp, R, ref_R, sum_kld / n, per_tok_kld[n_cmp / 2], p99, max_kld, sum_maxdp / n, max_maxdp,
                    sum_rms / n, top1_match, top5_match);
    }
    std::printf("\n");
    print_launch_counts();
    std::fflush(stdout);
    return 0;
}

// Distinct-expert counter U: number of distinct experts selected by all rows of one MoE visit.
struct DistinctExpertStats {
    std::vector<double> sum;
    std::vector<int> mn, mx;
    std::vector<uint64_t> n;
    std::map<int, uint64_t> hist;  // U value -> count over all visits
    int rows = 0;

    void add(const std::vector<int32_t>& ids, int num_visits, int r, int top_k) {
        if (sum.empty()) {
            sum.assign(num_visits, 0.0);
            mn.assign(num_visits, 1 << 30);
            mx.assign(num_visits, 0);
            n.assign(num_visits, 0);
        }
        rows = r;
        std::vector<char> seen;
        for (int v = 0; v < num_visits; ++v) {
            seen.assign(1024, 0);
            int u = 0;
            const int32_t* p = ids.data() + static_cast<size_t>(v) * r * top_k;
            for (int k = 0; k < r * top_k; ++k) {
                const int e = p[k];
                if (e >= 0 && e < 1024 && !seen[e]) {
                    seen[e] = 1;
                    ++u;
                }
            }
            sum[v] += u;
            mn[v] = std::min(mn[v], u);
            mx[v] = std::max(mx[v], u);
            ++n[v];
            ++hist[u];
        }
    }

    void print(const char* label) const {
        if (sum.empty()) {
            std::printf("  [MOE-U %s] no samples\n", label);
            return;
        }
        double tot = 0.0;
        uint64_t cnt = 0;
        int gmin = 1 << 30, gmax = 0;
        for (size_t v = 0; v < sum.size(); ++v) {
            tot += sum[v];
            cnt += n[v];
            gmin = std::min(gmin, mn[v]);
            gmax = std::max(gmax, mx[v]);
        }
        std::printf("  [MOE-U %s] rows=%d samples/visit=%llu | U mean=%.2f min=%d max=%d (over %llu visit samples)\n",
                    label, rows, static_cast<unsigned long long>(n[0]), cnt ? tot / cnt : 0.0, gmin, gmax,
                    static_cast<unsigned long long>(cnt));
        std::printf("    per visit (idx:mean/min/max):");
        for (size_t v = 0; v < sum.size(); ++v) {
            if (v % 8 == 0) std::printf("\n     ");
            std::printf(" %2zu:%.1f/%d/%d", v, n[v] ? sum[v] / n[v] : 0.0, mn[v], mx[v]);
        }
        std::printf("\n    histogram (U:count):");
        for (const auto& kv : hist) std::printf(" %d:%llu", kv.first, static_cast<unsigned long long>(kv.second));
        std::printf("\n");
        std::fflush(stdout);
    }
};

int run_ctx_only_bench(ModelRunner& runner, DynamicKvPool& pool,
                       const BpeTokenizer& tok, const std::vector<int>& ctx_lengths,
                       DSparkDrafter* drafter = nullptr,
                       const std::vector<int32_t>* src_ids = nullptr,  // --ctx-file: real text instead of synthetic
                       int gen_tokens = 64) {
    std::string err;
    SamplingParams greedy{};
    greedy.temperature = 0.0f;
    double used_mib = 0, total_mib = 0, free_mib = 0;
    const auto st = pool.stats();
    const bool use_dspark = (drafter != nullptr && drafter->is_ready());
    std::printf("\n=== CONTEXT SCALING ONLY (KV=%s, DSpark=%s, L1 window=%d, VRAM_blks=%zu, HostMapped_blks=%zu, Cap=%zu tok, src=%s, gen=%d) ===\n",
                pool.layout().label(),
                use_dspark ? "ON" : "OFF", use_dspark ? drafter->global_window() : 0,
                st.total_vram_blocks, st.total_host_blocks, st.max_tokens_capacity(),
                src_ids ? "file" : "synthetic", gen_tokens);
    for (int ctx : ctx_lengths) {
        if (static_cast<size_t>(ctx + 64) > pool.stats().max_tokens_capacity()) {
            std::printf("  [%6d tok] skipped (exceeds pool capacity %zu)\n", ctx, pool.stats().max_tokens_capacity());
            continue;
        }
        std::vector<int32_t> ids;
        if (src_ids) {
            if (src_ids->size() < static_cast<size_t>(ctx)) {
                std::printf("  [%6d tok] skipped (--ctx-file has only %zu tokens)\n", ctx, src_ids->size());
                continue;
            }
            ids.assign(src_ids->begin(), src_ids->begin() + ctx);
        } else {
            ids = make_synthetic_context(tok, ctx);
        }
        SequenceKvState seq{};
        seq.local_slot_id = pool.acquire_local_slot();
        if (seq.local_slot_id < 0) return 1;
        DSparkSeqState dseq{};
        if (use_dspark) drafter->reset_seq(dseq, 0);

        int32_t nt = -1;
        auto tp0 = std::chrono::steady_clock::now();
        bool pre_ok = false;
        if (use_dspark) {
            auto tap_cb = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                const bool is_last = (pos0 + cnt == ctx);
                return drafter->ingest_context_taps(dseq, d_taps, pos0, cnt, is_last, cerr);
            };
            pre_ok = runner.prefill_with_taps(seq, ids.data(), ctx, true, tap_cb, &nt, nullptr, &err);
        } else {
            pre_ok = runner.prefill(seq, ids.data(), ctx, true, &nt, nullptr, &err);
        }
        if (!pre_ok) {
            std::fprintf(stderr, "prefill(%d) failed: %s\n", ctx, err.c_str());
            if (use_dspark) drafter->release_seq(dseq);
            seq.release_all(pool);
            return 1;
        }
        const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const double pre_tps = ctx * 1000.0 / pre_ms;

        double dec_tps = 0.0;
        double dec_ms_tok = 0.0;
        DSparkStats dst{};
        // FNV-1a over the greedy tokens (prefill next token and every emitted token): A/B check of the decode path
        uint64_t ctx_hash = 1469598103934665603ULL;
        int ctx_hash_n = 0;
        auto ctx_hash_add = [&](int32_t t) { ctx_hash ^= static_cast<uint32_t>(t); ctx_hash *= 1099511628211ULL; ++ctx_hash_n; };
        ctx_hash_add(nt);
        if (use_dspark) {
            for (int w = 0; w < 2; ++w) {
                std::vector<int32_t> tmp;
                if (!drafter->speculative_step(runner, seq, dseq, nt, greedy, tmp, nullptr, &err)) {
                    drafter->release_seq(dseq);
                    seq.release_all(pool);
                    return 1;
                }
                for (int32_t t : tmp) ctx_hash_add(t);
                if (!tmp.empty()) nt = tmp.back();
            }
            int gen_cnt = 0;
            auto td0 = std::chrono::steady_clock::now();
            while (gen_cnt < gen_tokens && seq.num_tokens + 8 < static_cast<int>(pool.stats().max_tokens_capacity())) {
                std::vector<int32_t> newly;
                if (!drafter->speculative_step(runner, seq, dseq, nt, greedy, newly, &dst, &err)) {
                    drafter->release_seq(dseq);
                    seq.release_all(pool);
                    return 1;
                }
                for (int32_t t : newly) ctx_hash_add(t);
                if (!newly.empty()) {
                    nt = newly.back();
                    gen_cnt += static_cast<int>(newly.size());
                }
            }
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            dec_tps = (gen_cnt > 0 && dec_ms > 0.0) ? (gen_cnt * 1000.0 / dec_ms) : 0.0;
            dec_ms_tok = (gen_cnt > 0) ? (dec_ms / gen_cnt) : 0.0;
        } else {
            for (int i = 0; i < 2; ++i) {
                if (!runner.decode_step(seq, nt, greedy, &nt, nullptr, &err)) {
                    seq.release_all(pool);
                    return 1;
                }
                ctx_hash_add(nt);
            }
            const int dec_steps = std::max(8, gen_tokens / 2);
            auto td0 = std::chrono::steady_clock::now();
            for (int i = 0; i < dec_steps; ++i) {
                if (!runner.decode_step(seq, nt, greedy, &nt, nullptr, &err)) {
                    seq.release_all(pool);
                    return 1;
                }
                ctx_hash_add(nt);
            }
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            dec_tps = dec_steps * 1000.0 / dec_ms;
            dec_ms_tok = dec_ms / dec_steps;
        }
        std::printf("    [CTX-HASH] ctx=%d dspark=%d tokens=%d hash=%016llx\n", ctx, use_dspark ? 1 : 0, ctx_hash_n,
                    static_cast<unsigned long long>(ctx_hash));
        print_launch_counts();

        size_t host_used = 0;
        for (int32_t b : seq.global_blocks) {
            if (pool.is_host_block(b)) ++host_used;
        }
        query_vram_mib(used_mib, total_mib, free_mib);

        if (use_dspark) {
            std::printf("  [%6d tok] Prefill: %7.1f tok/s (%.2fs) | DSpark Decode: %6.2f tok/s (%.2f ms/tok, acc=%.1f%%, %.2f tok/rnd) | VRAM: %.0f / %.0f MiB | Blks: %zu (Host: %zu)\n",
                        ctx, pre_tps, pre_ms / 1000.0, dec_tps, dec_ms_tok,
                        dst.accept_rate() * 100.0, dst.avg_tokens_per_round(),
                        used_mib, total_mib, seq.global_blocks.size(), host_used);
        } else {
            std::printf("  [%6d tok] Prefill: %7.1f tok/s (%.2fs) | Decode: %5.2f tok/s (%.2f ms/tok) | VRAM: %.0f / %.0f MiB | Blks: %zu (Host: %zu)\n",
                        ctx, pre_tps, pre_ms / 1000.0, dec_tps, dec_ms_tok,
                        used_mib, total_mib, seq.global_blocks.size(), host_used);
        }
        std::fflush(stdout);
        if (use_dspark) drafter->release_seq(dseq);
        seq.release_all(pool);
    }
    return 0;
}

int run_needle_and_cache_exactness(ModelRunner& runner, DynamicKvPool& pool, PrefixCache& pcache,
                                   const BpeTokenizer& tok, const InklingConfig& cfg,
                                   int target_ctx, DSparkDrafter* drafter = nullptr,
                                   std::shared_ptr<SsdCacheStore> ssd_store = nullptr) {
    std::string err;
    SamplingParams greedy{};
    greedy.temperature = 0.0f;

    const std::string needle_code = "ALPHA-7392-QUARTZ";
    const std::string needle_line =
        "IMPORTANT ARCHIVE RECORD: The secret vault passcode is " + needle_code + ". Remember this exact passcode.\n";
    const std::string question_tail =
        "\nQuestion: What is the exact secret vault passcode stated in the IMPORTANT ARCHIVE RECORD above? "
        "Reply with ONLY the passcode.";

    // Build deterministic non-repeating haystack to reach target_ctx tokens, embedding the needle at ~10% depth
    // (for 200K, that puts the needle ~184,000 tokens away from the query — strictly via Global Paged Attention!).
    const int needle_target_tok = std::max(512, target_ctx / 10);
    std::string body;
    body.reserve(static_cast<size_t>(target_ctx) * 5);
    body += "Below is a long archive of telemetry logs containing one IMPORTANT ARCHIVE RECORD.\n";

    auto make_line = [](int idx) -> std::string {
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "Log #%06d: Station-%02d recorded temp=%d.%dC pressure=%dhPa status=NOMINAL.\n",
                      idx, (idx * 7) % 97, 15 + (idx % 20), (idx * 3) % 10, 995 + (idx % 35));
        return std::string(buf);
    };

    // Estimate tokens per line once
    const int sample_toks = std::max(1, static_cast<int>(tok.encode(make_line(12345), false).size()));
    const int est_total_lines = std::max(10, (target_ctx - 80) / sample_toks);
    const int needle_line_idx = std::max(2, (needle_target_tok) / sample_toks);
    for (int i = 0; i < est_total_lines; ++i) {
        if (i == needle_line_idx) body += needle_line;
        body += make_line(i);
    }

    // Build chat-templated prompt and tune exact token length to <= target_ctx
    std::vector<ChatMessage> msgs = {{"user", body + question_tail, "", ""}};
    std::string prompt_str;
    if (!BpeTokenizer::render_chat_template(msgs, "none", prompt_str, &err)) {
        std::fprintf(stderr, "render_chat_template failed: %s\n", err.c_str());
        return 1;
    }
    auto full_ids = tok.encode(prompt_str, true);
    // Trim extra trailing haystack lines if slightly over target_ctx, preserving question_tail at end
    if (static_cast<int>(full_ids.size()) > target_ctx) {
        std::vector<ChatMessage> q_only = {{"user", question_tail, "", ""}};
        std::string q_str;
        BpeTokenizer::render_chat_template(q_only, "none", q_str, nullptr);
        auto q_ids = tok.encode(q_str, true);
        // Keep the last ~40 tokens of full_ids (the question + assistant header)
        const int keep_tail = std::min<int>(64, static_cast<int>(q_ids.size()));
        const int keep_head = std::max(128, target_ctx - keep_tail);
        std::vector<int32_t> trimmed;
        trimmed.reserve(target_ctx);
        trimmed.insert(trimmed.end(), full_ids.begin(), full_ids.begin() + keep_head);
        trimmed.insert(trimmed.end(), full_ids.end() - keep_tail, full_ids.end());
        full_ids = std::move(trimmed);
    }

    const int N = static_cast<int>(full_ids.size());
    if (static_cast<size_t>(N + 32) > pool.stats().max_tokens_capacity()) {
        std::fprintf(stderr, "Needle prompt (%d tok) exceeds pool capacity (%zu tok)\n",
                     N, pool.stats().max_tokens_capacity());
        return 1;
    }

    // Split point for PrefixCache exactness verification: aligned 16-token boundary ~48 tokens before end
    const int ckpt_pos = ((std::max(16, N - 48)) / kKvBlockTokens) * kKvBlockTokens;
    const int tail_len = N - ckpt_pos;

    const bool use_dspark = (drafter != nullptr && drafter->is_ready());
    std::printf("\n=== NEEDLE-IN-A-HAYSTACK & CACHE EXACTNESS TEST (ctx=%d tok, KV=%s, DSpark=%s, ckpt=%d + tail=%d) ===\n",
                N, pool.layout().label(), use_dspark ? "ON" : "OFF", ckpt_pos, tail_len);
    std::fflush(stdout);

    // 1. Cold full prefill up to ckpt_pos -> insert HybridCheckpoint -> prefill remaining tail -> decode
    SequenceKvState s_cold{};
    s_cold.local_slot_id = pool.acquire_local_slot();
    if (s_cold.local_slot_id < 0) return 1;
    DSparkSeqState d_cold{};
    if (use_dspark) drafter->reset_seq(d_cold, 0);

    auto t0 = std::chrono::steady_clock::now();
    bool pre1_ok = false;
    if (use_dspark) {
        auto tap_cb1 = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
            const bool is_last = (pos0 + cnt == ckpt_pos);
            return drafter->ingest_context_taps(d_cold, d_taps, pos0, cnt, is_last, cerr, is_last);
        };
        pre1_ok = runner.prefill_with_taps(s_cold, full_ids.data(), ckpt_pos, false, tap_cb1, nullptr, nullptr, &err);
    } else {
        pre1_ok = runner.prefill(s_cold, full_ids.data(), ckpt_pos, false, nullptr, nullptr, &err);
    }
    if (!pre1_ok) {
        std::fprintf(stderr, "cold prefill(ckpt) failed: %s\n", err.c_str());
        if (use_dspark) drafter->release_seq(d_cold);
        s_cold.release_all(pool);
        return 1;
    }
    std::vector<int32_t> ckpt_slice(full_ids.begin(), full_ids.begin() + ckpt_pos);
    const uint64_t ssd_w_before = ssd_store ? ssd_store->stats().total_bytes_written : 0ULL;
    auto tc0 = std::chrono::steady_clock::now();
    const int saved = pcache.insert_checkpoint(ckpt_slice, s_cold);
    bool dspark_saved = false;
    if (use_dspark && d_cold.has_f_rnn && d_cold.ctx_origin == 0 && d_cold.abs_len() == ckpt_pos) {
        std::unordered_set<uint64_t> prot_packs;
        uint64_t prot_ckpt = 0;
        pcache.collect_prefix_ssd_protection(ckpt_slice, prot_packs, prot_ckpt);
        const uint64_t ph = DSparkDrafter::hash_prefix_tokens(ckpt_slice.data(), ckpt_slice.size());
        dspark_saved = drafter->save_prefix_checkpoint(ph, d_cold, 512ULL * 1024 * 1024, ckpt_pos,
                                                       &prot_packs, prot_ckpt);
        pcache.reconcile_ssd_evictions();
    }
    const double ckpt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    const uint64_t ssd_w_delta = ssd_store ? (ssd_store->stats().total_bytes_written - ssd_w_before) : 0ULL;

    int32_t cold_nt = -1;
    std::vector<float> cold_logits;
    bool pre2_ok = false;
    if (use_dspark) {
        auto tap_cb2 = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
            const bool is_last = (pos0 + cnt == N);
            return drafter->ingest_context_taps(d_cold, d_taps, pos0, cnt, is_last, cerr, is_last);
        };
        pre2_ok = runner.prefill_with_taps(s_cold, full_ids.data() + ckpt_pos, tail_len, true, tap_cb2,
                                           &cold_nt, &cold_logits, &err);
    } else {
        pre2_ok = runner.prefill(s_cold, full_ids.data() + ckpt_pos, tail_len, true, &cold_nt, &cold_logits, &err);
    }
    if (!pre2_ok) {
        std::fprintf(stderr, "cold prefill(tail) failed: %s\n", err.c_str());
        if (use_dspark) drafter->release_seq(d_cold);
        s_cold.release_all(pool);
        return 1;
    }
    const double cold_pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    size_t host_blks_cold = 0;
    for (int32_t b : s_cold.global_blocks) if (pool.is_host_block(b)) ++host_blks_cold;

    std::vector<int32_t> cold_gen = {cold_nt};
    DSparkStats dst{};
    auto td0 = std::chrono::steady_clock::now();
    if (use_dspark) {
        int32_t anchor = cold_nt;
        while (static_cast<int>(cold_gen.size()) < 128 && anchor != cfg.eos_token_id) {
            std::vector<int32_t> emitted;
            if (!drafter->speculative_step(runner, s_cold, d_cold, anchor, greedy, emitted, &dst, &err)) {
                std::fprintf(stderr, "cold dspark decode failed: %s\n", err.c_str());
                drafter->release_seq(d_cold);
                s_cold.release_all(pool);
                return 1;
            }
            for (int32_t t : emitted) {
                anchor = t;
                cold_gen.push_back(t);
                if (t == cfg.eos_token_id || static_cast<int>(cold_gen.size()) >= 128) break;
            }
            if (cold_gen.size() >= 16 && tok.decode(cold_gen, false).find(needle_code) != std::string::npos) break;
        }
        drafter->release_seq(d_cold);
    } else {
        for (int i = 1; i < 128 && cold_nt != cfg.eos_token_id; ++i) {
            if (!runner.decode_step(s_cold, cold_nt, greedy, &cold_nt, nullptr, &err)) {
                std::fprintf(stderr, "cold decode failed: %s\n", err.c_str());
                s_cold.release_all(pool);
                return 1;
            }
            cold_gen.push_back(cold_nt);
            // Early stop once full passcode is emitted outside thinking or eos reached
            if (i >= 16 && (i % 8 == 0)) {
                if (tok.decode(cold_gen, false).find(needle_code) != std::string::npos) break;
            }
        }
    }
    const double cold_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const std::string cold_text = tok.decode(cold_gen, false);
    const bool needle_found = (cold_text.find(needle_code) != std::string::npos);
    s_cold.release_all(pool);

    // 2. Warm PrefixCache reuse on a fresh sequence (tests 200K Global KV + SWA-1024 + ShortConv cache exactness!)
    SequenceKvState s_warm{};
    s_warm.local_slot_id = pool.acquire_local_slot();
    if (s_warm.local_slot_id < 0) return 1;
    auto tw0 = std::chrono::steady_clock::now();
    auto acq = pcache.acquire_prefix(full_ids, s_warm);
    int32_t warm_nt = -1;
    std::vector<float> warm_logits;
    if (!runner.prefill(s_warm, full_ids.data() + acq.reused_tokens, N - acq.reused_tokens,
                        true, &warm_nt, &warm_logits, &err)) {
        std::fprintf(stderr, "warm prefill failed: %s\n", err.c_str());
        s_warm.release_all(pool);
        return 1;
    }
    const double warm_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    const int check_toks = std::min<int>(16, static_cast<int>(cold_gen.size()));
    std::vector<int32_t> warm_gen = {warm_nt};
    for (int i = 1; i < check_toks && warm_nt != cfg.eos_token_id; ++i) {
        if (!runner.decode_step(s_warm, warm_nt, greedy, &warm_nt, nullptr, &err)) {
            s_warm.release_all(pool);
            return 1;
        }
        warm_gen.push_back(warm_nt);
    }
    s_warm.release_all(pool);

    const float logit_diff = max_abs_diff(cold_logits, warm_logits);
    bool toks_match = (static_cast<int>(warm_gen.size()) == check_toks);
    for (int i = 0; toks_match && i < check_toks; ++i) {
        if (warm_gen[i] != cold_gen[i]) toks_match = false;
    }
    const bool cache_exact = use_dspark ? (logit_diff == 0.0f && warm_gen[0] == cold_gen[0]) : (toks_match && (logit_diff == 0.0f));
    double used_mib = 0, total_mib = 0, free_mib = 0;
    query_vram_mib(used_mib, total_mib, free_mib);

    std::printf("  [NEEDLE %d tok] Cold Prefill: %.1f tok/s (%.2fs) | Decode: %.2f tok/s%s | HostBlks: %zu | VRAM: %.0f / %.0f MiB\n",
                N, N * 1000.0 / cold_pre_ms, cold_pre_ms / 1000.0,
                (cold_gen.size() > 1) ? ((cold_gen.size() - 1) * 1000.0 / cold_dec_ms) : 0.0,
                use_dspark ? " (DSpark)" : "",
                host_blks_cold, used_mib, total_mib);
    if (use_dspark && dst.total_rounds > 0) {
        std::printf("  [DSPARK @ %d] Accept=%.1f%% (%.2f tok/rnd over %llu rounds)\n",
                    N, dst.accept_rate() * 100.0, dst.avg_tokens_per_round(),
                    static_cast<unsigned long long>(dst.total_rounds));
    }
    std::printf("  [RECALL] Expected=\"%s\" | Output=\"%s\" | Recall=%s\n",
                needle_code.c_str(), cold_text.c_str(), needle_found ? "EXACT PASS" : "MISS");
    std::printf("  [CACHE EXACTNESS @ %d] saved=%d (%.1f ms) | reused=%d | warm_TTFT=%.1f ms (%.1fx) | logit_diff=%.7f | gen_exact=%s\n",
                N, saved, ckpt_ms, acq.reused_tokens, warm_ttft_ms, cold_pre_ms / std::max(1.0, warm_ttft_ms),
                logit_diff, cache_exact ? "YES (BIT-EXACT)" : "NO");

    bool ssd_exact = true;
    if (ssd_store && ssd_store->is_open()) {
        // 3. Simulated Full Restart SSD Reload: free all VRAM blocks from `pcache`, open a brand-new
        //    SsdCacheStore + empty PrefixCache on the same directory/namespace, and restore 100% from NVMe SSD!
        const SsdStoreStats orig_st = ssd_store->stats();
        const SsdNamespaceKey orig_ns = ssd_store->namespace_key();
        pcache.evict_vram_to_ram(pool.stats().total_blocks());
        pcache.flush_ssd();

        auto fresh_store = std::make_shared<SsdCacheStore>();
        std::string serr;
        auto to0 = std::chrono::steady_clock::now();
        if (!fresh_store->open(orig_st.cache_dir, orig_st.requested_budget_bytes, orig_ns, pool.layout(), &serr)) {
            std::fprintf(stderr, "  [SSD RELOAD] open failed: %s\n", serr.c_str());
            return 1;
        }
        PrefixCache fresh_pcache(pool, 256ULL * 1024 * 1024);
        const size_t hydrated = fresh_pcache.attach_ssd_store(fresh_store, /*write_through=*/true);
        const double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - to0).count();

        SequenceKvState s_ssd{};
        s_ssd.local_slot_id = pool.acquire_local_slot();
        if (s_ssd.local_slot_id < 0) return 1;

        auto ts0 = std::chrono::steady_clock::now();
        auto sacq = fresh_pcache.acquire_prefix(full_ids, s_ssd);
        const double promote_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        // Also test DSpark restore from fresh SSD store if DSpark was saved!
        bool dspark_ssd_ok = false;
        double dspark_ssd_ms = 0.0;
        if (use_dspark && dspark_saved && sacq.reused_tokens == ckpt_pos) {
            // Clear DSpark RAM LRU by re-attaching fresh_store and checking direct SSD read
            const uint64_t ph = DSparkDrafter::hash_prefix_tokens(ckpt_slice.data(), ckpt_slice.size());
            auto td_r0 = std::chrono::steady_clock::now();
            int32_t cs = 0, cl = 0;
            std::vector<uint16_t> fr;
            std::vector<uint8_t> lr, gb;
            const size_t dblk_b = static_cast<size_t>(kDsparkBlockTokens) * static_cast<size_t>(cfg.mtp.num_key_value_heads) * 272ULL;
            const size_t lring_b = static_cast<size_t>(cfg.mtp.local_layer_ids.size()) *
                                   static_cast<size_t>(cfg.mtp.sliding_window_size) * 2ULL *
                                   static_cast<size_t>(cfg.mtp.num_key_value_heads * cfg.mtp.head_dim) * sizeof(uint16_t);
            dspark_ssd_ok = fresh_store->read_dspark_checkpoint(ph, ckpt_pos, cfg.mtp.hidden_size, dblk_b, lring_b,
                                                                cs, cl, fr, lr, gb);
            dspark_ssd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_r0).count();
        }

        int32_t ssd_nt = -1;
        std::vector<float> ssd_logits;
        if (!runner.prefill(s_ssd, full_ids.data() + sacq.reused_tokens, N - sacq.reused_tokens,
                            true, &ssd_nt, &ssd_logits, &err)) {
            std::fprintf(stderr, "  [SSD RELOAD] tail prefill failed: %s\n", err.c_str());
            s_ssd.release_all(pool);
            return 1;
        }
        const double ssd_ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        s_ssd.release_all(pool);

        const float ssd_diff = max_abs_diff(cold_logits, ssd_logits);
        const uint64_t ssd_r_bytes = fresh_store->stats().total_bytes_read;
        const double write_gbs = (ssd_w_delta > 0 && ckpt_ms > 0.0)
                                     ? (static_cast<double>(ssd_w_delta) / (1024.0 * 1024.0 * 1024.0)) / (ckpt_ms / 1000.0)
                                     : 0.0;
        const double read_gbs = (ssd_r_bytes > 0 && (promote_ms + dspark_ssd_ms) > 0.0)
                                    ? (static_cast<double>(ssd_r_bytes) / (1024.0 * 1024.0 * 1024.0)) / ((promote_ms + dspark_ssd_ms) / 1000.0)
                                    : 0.0;
        ssd_exact = (sacq.reused_tokens == ckpt_pos) && (sacq.ssd_promoted_blocks > 0) &&
                    sacq.checkpoint_from_ssd && (ssd_diff == 0.0f) && (ssd_nt == cold_nt) &&
                    (!use_dspark || !dspark_saved || dspark_ssd_ok);
        std::printf("  [SSD COLD-RESTART @ %d] hydrated=%zu blks (%.1f ms) | ssd_promoted=%zu blks + ckpt in %.1f ms | "
                    "SSD_TTFT=%.1f ms (%.1fx vs cold) | write=%.2f GB/s (%.1f MiB) | read=%.2f GB/s (%.1f MiB) | "
                    "dspark_ssd=%s (%.1f ms) | ssd_logit_diff=%.7f | exact=%s\n",
                    N, hydrated, open_ms, sacq.ssd_promoted_blocks, promote_ms,
                    ssd_ttft_ms, cold_pre_ms / std::max(1.0, ssd_ttft_ms),
                    write_gbs, ssd_w_delta / (1024.0 * 1024.0),
                    read_gbs, ssd_r_bytes / (1024.0 * 1024.0),
                    (use_dspark && dspark_saved) ? (dspark_ssd_ok ? "HIT" : "MISS") : "N/A", dspark_ssd_ms,
                    ssd_diff, ssd_exact ? "YES (BIT-EXACT)" : "NO");
    }
    std::fflush(stdout);
    return (needle_found && cache_exact && ssd_exact) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string tok_path;
    std::string system_prompt;
    std::string user_prompt = "Hello! Explain in two sentences what a Mixture-of-Experts model is.";
    std::vector<std::string> image_paths;
    std::string effort = "none";
    int max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.95f;
    uint64_t seed = 42;
    size_t kv_mib = 0;         // 0 => auto-size from usable CUDA VRAM!
    int max_total_ctx = 0;     // 0 => auto-size from usable CUDA VRAM!
    size_t host_kv_mib = 0;    // Tier-1 GPU-mapped pinned Host RAM Global KV
    size_t max_gpu_weights_mib = 0;  // 0 => auto-cap at free_vram - (headroom + 512) MiB
    size_t ram_cache_mib = 0;        // default: auto 25% of total physical system RAM
    bool has_explicit_ram_cache = false;
    std::string ssd_cache_dir = default_ssd_cache_dir();
    double ssd_cache_gb = 200.0;
    size_t ssd_cache_mib_override = 0;
    bool has_ssd_cache_mib_override = false;
    size_t headroom_mib = 512;
    int slots = 4;
    int chunk = 1024;
    bool use_k4v4 = false;
    bool kv_global_k3v3 = false;
    int dspark_kv_window = 0;
    std::string ctx_file;
    int ctx_gen = 64;
    bool use_graph = true;
    bool use_l2 = true;
    bool use_dspark = false;
    bool test_dspark = false;
    bool bench_phase4 = false;
    bool profile_diag = false;
    bool ctx_only = false;
    bool multi_mixed = false;  // --multi-mixed (with --multi-ctx): mixed deterministic schedule, see the multi-ctx block
    bool multi_plain = false;       // --multi-plain (with --multi-ctx): plain greedy decode steps, no drafter (token reference)
    int multi_pairs = 2;  // --multi-pairs N (with --multi-ctx and INK4060_MOE_PF_BATCH=1): streams (0,1) [and (2,3)] prefill as pairs
    int multi_ctx = 0;    // --multi-ctx N (with --test-dspark): only the fused 4-way bench, each stream with N context tokens
    bool scan_split = false;      // --scan-split: --chunk-scan also runs every length as two prefill calls
    std::string scan_dir;         // --scan-dir DIR: --chunk-scan writes the logits of each length to DIR, or compares with the file that is there
    std::vector<int> chunk_scan;  // --chunk-scan L1,L2,...: per length, prefill from position 0 and print logits / token hashes
    int profile_at = -1;  // --profile-at N: prefill N tokens, then component-profile prefill(chunk) and decode(1) there
    int test_needle_ctx = 0;
    std::string kld_dump_path;
    std::string kld_ref_path;
    KldOptions kld_opt;
    bool round_profile = false;
    std::string dump_attn_prefix;  // --dump-attn PREFIX (with --multi-ctx and --round-profile): see engine/attn_dump.hpp
    std::string spec_phases2;      // --spec-phases2 L: a second list after --spec-phases
    std::string spec_phases;       // --spec-phases L (with --multi-ctx): more fused decode phases on the same prefill, see the block
    int spec_cycles = 1;           // --spec-cycles N
    int spec_phase_gen = 0;        // --spec-phase-gen L (0 = min(ctx-gen, 256))
    std::string multi_ctx_list;    // --multi-ctx-list A,B,C,D (with --multi-ctx): stream count and context tokens of each stream
    std::string dump_gen_path;     // --dump-gen FILE (with --multi-ctx): the generated token ids of each stream, as text
    std::vector<std::string> count_token_files;
    std::vector<int> ctx_lengths = {2048, 16384, 32768, 65536, 102400, 128000};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--model") model_path = next_val();
        else if (a == "--tokenizer") tok_path = next_val();
        else if (a == "--system") system_prompt = next_val();
        else if (a == "--prompt") user_prompt = next_val();
        else if (a == "--image") image_paths.push_back(next_val());
        else if (a == "--effort") effort = next_val();
        else if (a == "--max-tokens") max_tokens = std::atoi(next_val().c_str());
        else if (a == "--temp") temperature = static_cast<float>(std::atof(next_val().c_str()));
        else if (a == "--top-p") top_p = static_cast<float>(std::atof(next_val().c_str()));
        else if (a == "--seed") seed = static_cast<uint64_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--kv-mib") kv_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--max-total-ctx" || a == "--kv-pool-tokens") max_total_ctx = std::atoi(next_val().c_str());
        else if (a == "--kv-quant") {
            std::string q = next_val();
            kv_global_k3v3 = (q == "k4v4-g3" || q == "k8v4-g3");
            use_k4v4 = (q == "k4v4" || q == "4" || q == "q4" || q == "k4v4-g3");
        } else if (a == "--host-kv-mib") host_kv_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--max-gpu-weights-mib") max_gpu_weights_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--ram-cache-mib") {
            std::string rv = next_val();
            if (rv == "auto") {
                has_explicit_ram_cache = false;
            } else {
                ram_cache_mib = static_cast<size_t>(std::strtoull(rv.c_str(), nullptr, 10));
                has_explicit_ram_cache = true;
            }
        }
        else if (a == "--ssd-cache-dir") ssd_cache_dir = next_val();
        else if (a == "--ssd-cache-gb") ssd_cache_gb = std::clamp(std::strtod(next_val().c_str(), nullptr), 0.0, 1048576.0);
        else if (a == "--ssd-cache-mib") {
            ssd_cache_mib_override = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
            has_ssd_cache_mib_override = true;
        }
        else if (a == "--vram-headroom-mib") headroom_mib = static_cast<size_t>(std::strtoull(next_val().c_str(), nullptr, 10));
        else if (a == "--slots") slots = std::atoi(next_val().c_str());
        else if (a == "--chunk") chunk = std::atoi(next_val().c_str());
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--no-l2-pin") use_l2 = false;
        else if (a == "--dspark") use_dspark = true;
        else if (a == "--test-dspark") { test_dspark = true; use_dspark = true; }
        else if (a == "--bench-phase4") bench_phase4 = true;
        else if (a == "--profile-diag") profile_diag = true;
        else if (a == "--eval-kld-dump") kld_dump_path = next_val();
        else if (a == "--eval-kld-ref") kld_ref_path = next_val();
        else if (a == "--kld-corpus") kld_opt.corpus_path = next_val();
        else if (a == "--kld-prefix") kld_opt.prefix_tokens = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--kld-prefix-file") kld_opt.prefix_file = next_val();
        else if (a == "--kld-tokens") kld_opt.score_tokens = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--kld-chunk-rows") kld_opt.chunk_rows = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--kld-ref-rows") kld_opt.ref_rows = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--kld-per-token") kld_opt.per_token = true;
        else if (a == "--dump-gen") dump_gen_path = next_val();
        else if (a == "--round-profile") round_profile = true;
        else if (a == "--spec-phases") spec_phases = next_val();
        else if (a == "--spec-phases2") spec_phases2 = next_val();
        else if (a == "--spec-cycles") spec_cycles = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--spec-phase-gen") spec_phase_gen = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--multi-ctx-list") multi_ctx_list = next_val();
        else if (a == "--dump-attn") dump_attn_prefix = next_val();
        else if (a == "--dspark-kv-window") {
            dspark_kv_window = std::max(0, std::atoi(next_val().c_str()));
            if (dspark_kv_window > 0) dspark_kv_window = std::max(dspark_kv_window, 2048);
        }
        else if (a == "--ctx-file") ctx_file = next_val();
        else if (a == "--multi-mixed") multi_mixed = true;
        else if (a == "--multi-plain") multi_plain = true;
        else if (a == "--multi-pairs") multi_pairs = std::max(0, std::min(2, std::atoi(next_val().c_str())));
        else if (a == "--multi-ctx") multi_ctx = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--scan-split") scan_split = true;
        else if (a == "--scan-dir") scan_dir = next_val();
        else if (a == "--chunk-scan") {
            std::stringstream ss(next_val());
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) chunk_scan.push_back(std::max(1, std::atoi(item.c_str())));
            }
        }
        else if (a == "--profile-at") profile_at = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--ctx-gen") ctx_gen = std::max(8, std::atoi(next_val().c_str()));
        else if (a == "--count-tokens") count_token_files.push_back(next_val());
        else if (a == "--test-needle") test_needle_ctx = std::atoi(next_val().c_str());
        else if (a == "--ctx-only") {
            ctx_only = true;
            std::string list = next_val();
            ctx_lengths.clear();
            size_t p = 0;
            while (p < list.size()) {
                size_t c = list.find(',', p);
                std::string tok_s = list.substr(p, (c == std::string::npos) ? std::string::npos : (c - p));
                if (!tok_s.empty()) ctx_lengths.push_back(std::atoi(tok_s.c_str()));
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else if (a == "--ctx-max") {
            int mx = std::atoi(next_val().c_str());
            ctx_lengths.erase(std::remove_if(ctx_lengths.begin(), ctx_lengths.end(),
                                             [mx](int x) { return x > mx; }),
                              ctx_lengths.end());
        }
    }

    if (model_path.empty() && (tok_path.empty() || count_token_files.empty())) {
        std::fprintf(stderr,
                     "Usage: %s --model <model.ik4060> [--tokenizer <tokenizer.json> (default: embedded)] "
                     "[--prompt <text>] [--system <text>] [--effort none|low|high] "
                     "[--max-tokens N] [--temp T] [--max-total-ctx N (0=auto-VRAM)] "
                     "[--kv-mib M (0=auto-VRAM)] [--kv-quant k8v4|k4v4] [--host-kv-mib 0] "
                     "[--max-gpu-weights-mib 0] [--ram-cache-mib auto|M] [--ssd-cache-dir <dir>] "
                     "[--ssd-cache-gb 200] [--chunk B] [--dspark] [--test-dspark] "
                     "[--no-graph] [--no-l2-pin] [--bench-phase4] [--ctx-only N1,N2] "
                     "[--eval-kld-dump <file>] [--eval-kld-ref <file>] [--kld-corpus <file>] "
                     "[--kld-prefix N --kld-prefix-file <file>] [--kld-tokens M] [--kld-chunk-rows R] [--kld-ref-rows Q] "
                     "[--kld-per-token] [--dump-gen <file> (with --multi-ctx)] "
                     "[--round-profile (with --test-dspark)] [--dump-attn <prefix> (with --multi-ctx --round-profile)] [--count-tokens <file> ...]\n",
                     argv[0]);
        return 1;
    }

    std::string err;
    BpeTokenizer tok;
    auto t0 = std::chrono::steady_clock::now();
    if (!tok_path.empty()) {
        if (!tok.load_from_file(tok_path, &err)) {
            std::fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
            return 1;
        }
    } else {
        std::string embedded_tok_json;
        if (!Ik4060ModelWeights::extract_embedded_tokenizer_json(model_path, embedded_tok_json, &err) ||
            !tok.load_from_json_str(embedded_tok_json, &err)) {
            std::fprintf(stderr, "Embedded tokenizer load failed (pass --tokenizer <tokenizer.json>): %s\n", err.c_str());
            return 1;
        }
    }
    const double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[LOAD] Tokenizer loaded (%s): vocab=%zu, eos=%d (%.1f ms)\n",
                tok_path.empty() ? "embedded" : tok_path.c_str(), tok.vocab_size(), tok.eos_token_id(), tok_ms);

    if (!count_token_files.empty()) {
        // CPU only: token counts of text files with the model tokenizer (no special tokens added).
        for (const auto& f : count_token_files) {
            std::string text;
            if (!read_text_file(f, text)) {
                std::fprintf(stderr, "Failed to read %s\n", f.c_str());
                return 1;
            }
            const auto ids = tok.encode(text, false);
            std::printf("[COUNT-TOKENS] %s | bytes=%zu | tokens=%zu\n", f.c_str(), text.size(), ids.size());
        }
        return 0;
    }

    auto cuda_be = std::make_shared<CudaMemoryBackend>();
    size_t max_gpu_weight_bytes = max_gpu_weights_mib * 1024ULL * 1024ULL;
    if (max_gpu_weight_bytes == 0) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t min_reserve = (headroom_mib + 512ULL) * 1024ULL * 1024ULL;
            if (free_b > min_reserve) max_gpu_weight_bytes = free_b - min_reserve;
        }
    }
    Ik4060ModelWeights weights;
    auto tw0 = std::chrono::steady_clock::now();
    if (!weights.load(model_path, cuda_be, use_dspark, &err, max_gpu_weight_bytes)) {
        std::fprintf(stderr, "Model load failed: %s\n", err.c_str());
        return 1;
    }
    cuda_be->sync();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    const auto& mr = weights.memory_report();
    std::printf("[LOAD] Model loaded in %.2fs: GPU=%.2f MiB (Normal=%.2f, L2-Persist=%.2f, Drafter=%.2f), "
                "HostEmbed=%.2f MiB, HostMappedWeights=%.2f MiB (%zu tensors), Vision=%s (%.1f MiB, %zu tensors, 0 VRAM), tensors=%zu\n",
                load_s, mr.total_gpu_bytes() / (1024.0 * 1024.0),
                mr.gpu_normal_bytes / (1024.0 * 1024.0), mr.gpu_l2_persist_bytes / (1024.0 * 1024.0),
                mr.gpu_drafter_bytes / (1024.0 * 1024.0),
                mr.host_pinned_bytes / (1024.0 * 1024.0),
                mr.host_mapped_weights_bytes / (1024.0 * 1024.0),
                mr.host_mapped_weight_tensors,
                weights.has_vision() ? "READY" : "NONE",
                mr.vision_file_bytes / (1024.0 * 1024.0),
                mr.vision_tensor_count,
                weights.num_tensors());

    const InklingConfig& cfg = weights.config();
    const bool dspark_active = use_dspark && cfg.mtp.enabled && (mr.gpu_drafter_bytes > 0);
    const AutoContextBudget budget = compute_auto_context_budget(
        cfg, dspark_active, slots, chunk, max_total_ctx, kv_mib, headroom_mib, use_k4v4, host_kv_mib,
        kv_global_k3v3, dspark_kv_window, std::max(4, slots) + 1);
    std::printf("[AUTO-CTX] Mode=%s | KV=%s | Free VRAM after weights=%.1f / %.1f MiB | Pool=%d tok (VRAM KV=%.1f MiB, HostMapped KV=%.1f MiB, DSpark KV=%.1f MiB)\n",
                (max_total_ctx == 0 && kv_mib == 0) ? "AUTO-VRAM" : "EXPLICIT",
                kv_global_k3v3 ? (use_k4v4 ? "k4v4-g3" : "k8v4-g3") : (use_k4v4 ? "k4v4" : "k8v4"),
                budget.free_vram_before_pool_bytes / (1024.0 * 1024.0),
                budget.total_vram_bytes / (1024.0 * 1024.0),
                budget.max_total_context_tokens,
                budget.target_kv_vram_bytes / (1024.0 * 1024.0),
                budget.host_kv_bytes / (1024.0 * 1024.0),
                budget.dspark_kv_vram_bytes / (1024.0 * 1024.0));

    const AutoRamCacheBudget ram_budget = compute_auto_ram_cache_budget(has_explicit_ram_cache, ram_cache_mib, 0.25);
    std::printf("[AUTO-RAM] Mode=%s | System RAM=%.2f GiB (Avail=%.2f GiB) | Prompt Cache RAM Budget=%.1f MiB (%.2f GiB)%s\n",
                ram_budget.auto_sized ? "AUTO-25%" : "EXPLICIT",
                ram_budget.total_phys_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.avail_phys_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.budget_bytes / (1024.0 * 1024.0),
                ram_budget.budget_bytes / (1024.0 * 1024.0 * 1024.0),
                ram_budget.clamped_by_avail ? " [clamped]" : "");

    KvLayout layout = KvLayout::from_config(cfg, use_k4v4, kv_global_k3v3);
    DynamicKvPool pool(layout, budget.target_kv_vram_bytes, static_cast<size_t>(slots), cuda_be, budget.host_kv_bytes);
    PrefixCache pcache(pool, ram_budget.budget_bytes);

    // Tier-2 NVMe SSD Prompt Cache Offload (default 200 GiB in .\kv_cache on Windows)
    std::shared_ptr<SsdCacheStore> ssd_store;
    const uint64_t ssd_budget_bytes = has_ssd_cache_mib_override
                                          ? (static_cast<uint64_t>(ssd_cache_mib_override) * 1024ULL * 1024ULL)
                                          : static_cast<uint64_t>(std::llround(ssd_cache_gb * 1024.0 * 1024.0 * 1024.0));
    const bool ssd_requested = !ssd_cache_dir.empty() && ssd_cache_dir != "off" && ssd_cache_dir != "none" && ssd_budget_bytes > 0;
    if (ssd_requested) {
        const SsdNamespaceKey ns_key = compute_ssd_namespace_key(weights.fingerprint().lo, weights.fingerprint().hi, layout);
        auto store = std::make_shared<SsdCacheStore>();
        std::string ssd_err;
        auto ts0 = std::chrono::steady_clock::now();
        if (store->open(ssd_cache_dir, ssd_budget_bytes, ns_key, layout, &ssd_err)) {
            const size_t restored_blks = pcache.attach_ssd_store(store, /*write_through=*/true);
            const double ssd_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            const SsdStoreStats sst = store->stats();
            ssd_store = std::move(store);
            std::printf("[SSD-CACHE] Ready in %.1f ms | Dir=%s | NS=%s | DriveFree=%.1f GiB | Budget=%.2f GiB (Used=%.1f MiB) | Restored=%zu blks, %zu ckpts, %zu dspark\n",
                        ssd_init_ms, sst.cache_dir.c_str(), sst.namespace_hex.c_str(),
                        sst.drive_free_bytes / (1024.0 * 1024.0 * 1024.0),
                        sst.budget_bytes / (1024.0 * 1024.0 * 1024.0),
                        sst.used_bytes / (1024.0 * 1024.0),
                        restored_blks, sst.stored_checkpoints, sst.stored_dspark_checkpoints);
        } else {
            std::fprintf(stderr, "[WARN] SSD Prompt Cache disabled: %s\n", ssd_err.c_str());
        }
    }

    RunnerConfig rcfg{};
    rcfg.max_prefill_chunk = chunk;
    rcfg.max_seq_len = static_cast<int>(pool.stats().max_tokens_capacity());
    rcfg.use_cuda_graph = use_graph;
    rcfg.use_l2_pinning = use_l2;
    rcfg.enable_dspark = dspark_active;
    rcfg.moe_prefill_batch = ModelRunner::moe_prefill_batch_env();

    ModelRunner runner;
    if (!runner.init(weights, pool, cuda_be, rcfg, &err)) {
        std::fprintf(stderr, "ModelRunner init failed: %s\n", err.c_str());
        return 1;
    }
    runner.set_prefix_cache(&pcache);

    std::unique_ptr<DSparkDrafter> drafter;
    if (dspark_active) {
        drafter = std::make_unique<DSparkDrafter>();
        drafter->set_global_window(dspark_kv_window, std::max(4, slots) + 1);
        auto td_init0 = std::chrono::steady_clock::now();
        if (!drafter->init(weights, cuda_be, budget.max_total_context_tokens, chunk, slots, &err)) {
            std::fprintf(stderr, "DSparkDrafter init failed: %s\n", err.c_str());
            return 1;
        }
        drafter->set_cuda_graph(use_graph);
        if (ssd_store) drafter->attach_ssd_store(ssd_store);
        const double dinit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td_init0).count();
        std::printf("[INIT] DSpark Block-%d ready in %.1f ms (workspace+KV=%.1f MiB, graph=%s)\n",
                    drafter->block_size(), dinit_ms, drafter->workspace_vram_bytes() / (1024.0 * 1024.0),
                    use_graph ? "ON" : "OFF");
    }

    std::printf("[INIT] ModelRunner ready: scratch=%.2f MiB, KV_pool=%zu tok (%.1f MiB), res_slots=%d, graph=%s, L2_pin=%s (%.2f MiB), dspark=%s\n",
                runner.scratch_vram_bytes() / (1024.0 * 1024.0),
                pool.stats().max_tokens_capacity(),
                pool.stats().total_vram_bytes / (1024.0 * 1024.0),
                slots, use_graph ? "ON" : "OFF",
                runner.l2_pinning_enabled() ? "ON" : "OFF",
                runner.l2_pinned_bytes() / (1024.0 * 1024.0),
                dspark_active ? "ON" : "OFF");
    std::fflush(stdout);

    if (test_dspark && drafter && multi_ctx > 0) {
        // Fixed-schedule fused 4-way run at a long context: every round is one speculative_step_multi of all 4
        // streams (4 verify rows per stream), so the output does not depend on timing. A/B check of the kernel
        // switches (INK4060_ATTN_FAST, INK4060_PREFILL_REFERENCE) at the production shape.
        std::printf("\n=== FUSED 4-WAY LONG-CONTEXT RUN (%d tokens per stream, fixed schedule) ===\n", multi_ctx);
        std::vector<int32_t> src;
        if (!ctx_file.empty()) {
            std::string text;
            if (!read_text_file(ctx_file, text)) {
                std::fprintf(stderr, "Failed to read --ctx-file %s\n", ctx_file.c_str());
                return 1;
            }
            src = tok.encode(text, false);
        }
        SamplingParams greedy{};
        greedy.temperature = 0.0f;
        std::string err;
        // --multi-ctx-list A[,B[,C[,D]]]: the stream count (1..4) and the context tokens of each stream (mixed lengths)
        int n_use = 4;
        int ctx_n[4] = {multi_ctx, multi_ctx, multi_ctx, multi_ctx};
        if (!multi_ctx_list.empty()) {
            n_use = 0;
            size_t q0 = 0;
            while (q0 < multi_ctx_list.size() && n_use < 4) {
                size_t q1 = multi_ctx_list.find(',', q0);
                if (q1 == std::string::npos) q1 = multi_ctx_list.size();
                ctx_n[n_use++] = std::max(16, std::atoi(multi_ctx_list.substr(q0, q1 - q0).c_str()));
                q0 = q1 + 1;
            }
            if (n_use < 1) n_use = 1;
            std::printf("  streams=%d context tokens=%d,%d,%d,%d\n", n_use, ctx_n[0], n_use > 1 ? ctx_n[1] : 0, n_use > 2 ? ctx_n[2] : 0,
                        n_use > 3 ? ctx_n[3] : 0);
        }
        std::vector<int32_t> pids[4];
        SequenceKvState seqs[4]{};
        DSparkSeqState dseqs[4]{};
        int32_t anchors[4] = {-1, -1, -1, -1};
        std::vector<int32_t> gens[4];
        DSparkStats sts[4]{};
        const auto tp0 = std::chrono::steady_clock::now();
        for (int s = 0; s < n_use; ++s) {
            if (static_cast<int>(src.size()) >= ctx_n[s]) {
                // 4 different windows of the file
                const size_t off = (src.size() - static_cast<size_t>(ctx_n[s])) / 3 * static_cast<size_t>(s);
                pids[s].assign(src.begin() + off, src.begin() + off + ctx_n[s]);
            } else {
                // synthetic: the same periodic text at 4 different phases
                auto ids = make_synthetic_context(tok, ctx_n[s] + 13 * s);
                pids[s].assign(ids.begin() + 13 * s, ids.end());
            }
            seqs[s].virtual_slot_id = pool.acquire_virtual_slot();
            drafter->reset_seq(dseqs[s], 0);
        }
        // INK4060_MOE_PF_BATCH=1: streams (0,1) and (2,3) (--multi-pairs 1: only (0,1)) run their full chunks as
        // pairs with batched MoE launches. Chunk boundaries are those of the single call: full chunks, then the
        // last chunk (with the logits) alone. Each stream must give the same bits as without the switch.
        const int n_pairs = runner.moe_prefill_batch_ready() ? std::min(multi_pairs, n_use / 2) : 0;
        int pair_done[4] = {0, 0, 0, 0};
        const uint64_t pairs0 = ModelRunner::moe_prefill_batch_pairs();
        auto make_tap = [&](int s) {
            return [&, s](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                return drafter->ingest_context_taps(dseqs[s], d_taps, pos0, cnt, pos0 + cnt == static_cast<int>(pids[s].size()), cerr);
            };
        };
        for (int p = 0; p < n_pairs; ++p) {
            const int sa = 2 * p, sb = 2 * p + 1;
            const int na = static_cast<int>(pids[sa].size()), nb = static_cast<int>(pids[sb].size());
            while (na - pair_done[sa] > chunk && nb - pair_done[sb] > chunk) {
                ModelRunner::PrefillPairSlice xa, xb;
                xa.seq = &seqs[sa]; xa.tokens = pids[sa].data() + pair_done[sa]; xa.num_tokens = chunk; xa.tap_cb = make_tap(sa);
                xb.seq = &seqs[sb]; xb.tokens = pids[sb].data() + pair_done[sb]; xb.num_tokens = chunk; xb.tap_cb = make_tap(sb);
                runner.prefill_pair_with_taps(xa, xb, nullptr);
                if (!xa.ok || !xb.ok) {
                    std::fprintf(stderr, "multi-ctx pair prefill failed (s=%d,%d): %s %s\n", sa, sb, xa.err.c_str(), xb.err.c_str());
                    return 1;
                }
                pair_done[sa] += chunk;
                pair_done[sb] += chunk;
            }
        }
        for (int s = 0; s < n_use; ++s) {
            if (!runner.prefill_with_taps(seqs[s], pids[s].data() + pair_done[s], static_cast<int>(pids[s].size()) - pair_done[s], true,
                                          make_tap(s), &anchors[s], nullptr, &err)) {
                std::fprintf(stderr, "multi-ctx prefill failed (s=%d): %s\n", s, err.c_str());
                return 1;
            }
            gens[s].push_back(anchors[s]);
        }
        const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        std::printf("  prefill 4 x %d tokens (%s): %.2f s (%.1f tok/s), src=%s, moe_pf_batch pairs=%llu\n", multi_ctx,
                    n_pairs > 0 ? (n_pairs == 2 ? "streams (0,1) and (2,3) in pairs" : "streams (0,1) in pairs, 2 and 3 alone")
                                : "one stream after the other",
                    pre_s, 4.0 * multi_ctx / pre_s, static_cast<int>(src.size()) >= multi_ctx ? "file" : "synthetic",
                    static_cast<unsigned long long>(ModelRunner::moe_prefill_batch_pairs() - pairs0));
        const int gen_target = std::max(16, ctx_gen);
        int rounds = 0, emitted = 0;
        // --multi-mixed: a deterministic schedule with the other round shapes of the server. Stream s stops after
        // gen_target * (s + 1) / 4 tokens, so the rounds go from 4 to 3 to 2 active streams and end with single-stream
        // steps. Each stream passes its token history, so INK4060_ADAPT_ROWS=1 gives 2..4 verify rows per stream
        // from its own acceptance. The schedule depends on the emitted tokens only, not on timing.
        // INK4060_SPEC_LOOKUP=1: each stream passes its token history in every fused round of this run (the tokens
        // of its prompt window, then the generated tokens: the content that the server passes), so the prompt-lookup
        // drafts run in the fixed schedule. With INK4060_ADAPT_ROWS=1 or INK4060_NGRAM=1 the history also starts those
        // rules, as with --multi-mixed. Without the switch and without --multi-mixed no history is passed.
        const bool lookup_on = switch_text_on(std::getenv("INK4060_SPEC_LOOKUP"));
        const bool keep_hist = multi_mixed || lookup_on;
        std::vector<int32_t> hist[4];
        int tgt[4];
        int width_rounds[5] = {0, 0, 0, 0, 0};
        int rows_hist[5] = {0, 0, 0, 0, 0};       // fused rounds: streams with 1..4 verify rows
        int mixed_row_rounds = 0;                 // fused rounds in which the streams had different row counts
        for (int s = 0; s < n_use; ++s) {
            tgt[s] = multi_mixed ? std::max(8, gen_target * (s + 1) / 4) : gen_target;
            if (keep_hist) {
                hist[s] = pids[s];
                hist[s].push_back(anchors[s]);
            }
        }
        RoundProfiler mc_rprof;
        if (round_profile) {
            runner.set_round_profiler(&mc_rprof);
            drafter->set_round_profiler(&mc_rprof);
        }
        const auto td0 = std::chrono::steady_clock::now();
        while (true) {
            int act[4], n_act = 0;
            for (int s = 0; s < n_use; ++s) {
                if (static_cast<int>(gens[s].size()) < tgt[s] && anchors[s] != cfg.eos_token_id) act[n_act++] = s;
            }
            // default schedule: stop when the first stream is done, so every round stays 4-way
            if (n_act == 0 || (!multi_mixed && n_act < n_use)) break;
            std::vector<int32_t> ems[4];
            DSparkDrafter::SpeculativeStreamItem items[4]{};
            for (int k = 0; k < n_act; ++k) {
                const int s = act[k];
                items[k].seq = &seqs[s];
                items[k].dseq = &dseqs[s];
                items[k].anchor = anchors[s];
                items[k].sp = greedy;
                items[k].out_emitted = &ems[k];
                items[k].stats = &sts[s];
                if (keep_hist) items[k].history = &hist[s];
            }
            if (multi_plain) {
                // --multi-plain: one plain decode step for each active stream (the token reference of the schedule)
                for (int k = 0; k < n_act; ++k) {
                    int32_t nt = -1;
                    if (!runner.decode_step(seqs[act[k]], anchors[act[k]], greedy, &nt, nullptr, &err)) {
                        std::fprintf(stderr, "decode_step failed in --multi-plain: %s\n", err.c_str());
                        return 1;
                    }
                    ems[k].push_back(nt);
                }
            } else if (!drafter->speculative_step_multi(runner, items, n_act, &err)) {
                std::fprintf(stderr, "speculative_step_multi(%d) failed: %s\n", n_act, err.c_str());
                return 1;
            }
            ++rounds;
            ++width_rounds[n_act];
            if (n_act >= 2) {
                bool differ = false;
                for (int k = 0; k < n_act; ++k) {
                    const int r = std::clamp(dseqs[act[k]].multi_ns, 1, 3) + 1;
                    ++rows_hist[r];
                    differ = differ || dseqs[act[k]].multi_ns != dseqs[act[0]].multi_ns;
                }
                if (differ) ++mixed_row_rounds;
            }
            for (int k = 0; k < n_act; ++k) {
                const int s = act[k];
                for (int32_t t : ems[k]) {
                    anchors[s] = t;
                    gens[s].push_back(t);
                    if (keep_hist) hist[s].push_back(t);
                    ++emitted;
                    if (t == cfg.eos_token_id) break;
                }
            }
        }
        if (multi_mixed) {
            std::printf("  [MULTI-MIXED] rounds by active streams: 4-way=%d 3-way=%d 2-way=%d 1-way=%d | fused stream-rounds by verify rows: "
                        "2 rows=%d 3 rows=%d 4 rows=%d | fused rounds with different row counts=%d | targets=%d,%d,%d,%d\n",
                        width_rounds[4], width_rounds[3], width_rounds[2], width_rounds[1], rows_hist[2], rows_hist[3], rows_hist[4],
                        mixed_row_rounds, tgt[0], tgt[1], tgt[2], tgt[3]);
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("  fused decode: %d tokens in %d rounds, %.2f ms/round, %.2f tok/round, %.2f tok/s aggregate\n", emitted,
                    rounds, rounds ? dec_ms / rounds : 0.0, rounds ? static_cast<double>(emitted) / rounds : 0.0,
                    dec_ms > 0.0 ? emitted * 1000.0 / dec_ms : 0.0);
        // Draft depth read-out (INK4060_SPEC_DEPTH): verify rows for each round and the acceptance of each draft position.
        auto print_spec = [&](const char* tag, int n_rounds, uint64_t drafted0) {
            uint64_t drafted = 0;
            DraftDepthHist hh;
            for (int s = 0; s < n_use; ++s) {
                drafted += sts[s].total_drafted;
                hh.merge(sts[s].hist);
            }
            std::printf("  [SPEC] %s depth=%d rows/round=%.2f deep_rounds=%llu split_launches=%llu | pos:tested/accepted", tag,
                        runner.multi_drafts_per_stream(), n_rounds ? static_cast<double>(drafted - drafted0) / n_rounds + 4.0 : 0.0,
                        static_cast<unsigned long long>(ModelRunner::spec_deep_rounds()),
                        static_cast<unsigned long long>(ModelRunner::spec_split_launches()));
            for (int k = 1; k <= kSpecMaxDrafts; ++k) {
                std::printf(" %d:%llu/%llu", k, static_cast<unsigned long long>(hh.tested(k)),
                            static_cast<unsigned long long>(hh.accepted(k)));
            }
            std::printf(" (cumulative)\n");
            return drafted;
        };
        print_spec("main", rounds, 0);
        if (round_profile) {
            mc_rprof.print("multi-ctx");
            runner.set_round_profiler(nullptr);
            drafter->set_round_profiler(nullptr);
        }
        auto print_mc_hashes = [&](const char* tag) {
            for (int s = 0; s < n_use; ++s) {
                uint64_t hsh = 1469598103934665603ULL;
                for (int32_t t : gens[s]) { hsh ^= static_cast<uint32_t>(t); hsh *= 1099511628211ULL; }
                std::printf("    [%s] stream=%d ctx=%zu len=%zu hash=%016llx drafted=%llu accepted=%llu\n", tag, s,
                            pids[s].size(), gens[s].size(), static_cast<unsigned long long>(hsh),
                            static_cast<unsigned long long>(sts[s].total_drafted),
                            static_cast<unsigned long long>(sts[s].total_accepted_drafts));
            }
        };
        print_mc_hashes("MULTI-CTX-HASH");
        print_launch_counts();
        std::fflush(stdout);
        // --dump-gen: one line for each stream, "<tag> <stream> <count> <token ids>". "G" = after the graph rounds,
        // "P" = after the profile rounds (all tokens). For the token-level A/B of an output-changing kernel.
        auto dump_gens = [&](const char* tag, const char* mode) {
            if (dump_gen_path.empty()) return;
            FILE* gf = std::fopen(dump_gen_path.c_str(), mode);
            if (!gf) {
                std::fprintf(stderr, "Failed to open --dump-gen file %s\n", dump_gen_path.c_str());
                return;
            }
            for (int s = 0; s < n_use; ++s) {
                std::fprintf(gf, "%s %d %zu", tag, s, gens[s].size());
                for (int32_t t : gens[s]) std::fprintf(gf, " %d", t);
                std::fprintf(gf, "\n");
            }
            std::fclose(gf);
        };
        dump_gens("G", "w");
        if (multi_plain) {
            // --multi-plain is a token reference only: the plain steps do not feed the drafter, so no drafter round
            // (profile rounds, --spec-phases) can follow them.
            for (int s = 0; s < n_use; ++s) {
                drafter->release_seq(dseqs[s]);
                seqs[s].release_all(pool);
            }
            return 0;
        }
        if (round_profile && !multi_mixed && n_use == 4) {
            // Per-class eager profile (MultiProf) of 32 more fused rounds at the same context. The same kernels run
            // as in the graph rounds, so the token stream continues without change (hash line below).
            runner.set_multi_prof(true);
            MultiProf* mp = runner.multi_prof();
            drafter->set_multi_prof(mp);
            mp->reset_stats();
            mp->print_every_ = 0;
            // One eager fused round of the 4 streams. 1 = done, 0 = a stream has ended (no round ran), -1 = error.
            auto eager_round = [&]() -> int {
                bool all_active = true;
                for (int s = 0; s < n_use; ++s) all_active = all_active && anchors[s] != cfg.eos_token_id;
                if (!all_active) return 0;
                std::vector<int32_t> ems[4];
                DSparkDrafter::SpeculativeStreamItem items[4]{};
                for (int s = 0; s < n_use; ++s) {
                    items[s].seq = &seqs[s];
                    items[s].dseq = &dseqs[s];
                    items[s].anchor = anchors[s];
                    items[s].sp = greedy;
                    items[s].out_emitted = &ems[s];
                    items[s].stats = &sts[s];
                    if (keep_hist) items[s].history = &hist[s];
                }
                if (!drafter->speculative_step_multi(runner, items, n_use, &err)) {
                    std::fprintf(stderr, "speculative_step_multi(4) failed in the profile rounds: %s\n", err.c_str());
                    return -1;
                }
                for (int s = 0; s < n_use; ++s) {
                    for (int32_t t : ems[s]) {
                        anchors[s] = t;
                        gens[s].push_back(t);
                        if (keep_hist) hist[s].push_back(t);
                        if (t == cfg.eos_token_id) break;
                    }
                }
                return 1;
            };
            int prof_rounds = 0;
            for (; prof_rounds < 32; ++prof_rounds) {
                const int rr = eager_round();
                if (rr < 0) return 1;
                if (rr == 0) break;
            }
            mp->print();
            print_mc_hashes("MULTI-CTX-HASH-AFTER-PROF");
            dump_gens("P", "a");
            std::fflush(stdout);
            // --dump-attn: one more eager round, after the profile and the hashes, writes its global verify attention
            // inputs (first and last global visit, each stream). The profile numbers above do not contain it.
            if (!dump_attn_prefix.empty()) {
                runner.set_attn_dump(dump_attn_prefix);
                if (eager_round() < 0) return 1;
                runner.set_attn_dump("");
                std::printf("    [DUMP-ATTN] %d files written\n", runner.attn_dump_files());
                std::fflush(stdout);
            }
            drafter->set_multi_prof(nullptr);
            runner.set_multi_prof(false);
        }
        // --spec-phases "a,7,6,h7,3p" [--spec-cycles N] [--spec-phase-gen L]: more fused graph rounds on the same prefill.
        // Each cycle runs every setting for L more tokens of each stream (the first stream that has them ends the block),
        // so with several cycles each setting samples text positions over the whole stretch. A number = that fixed draft
        // count for all streams, "a" = the row allocator, "h" before it = the halves route above 16 rows, "p" after it =
        // 16 eager rounds with the class profile after the last cycle. The tokens stay the greedy sequence.
        auto run_phases = [&](const std::string& phase_list, const char* ptag) -> int {
            if (phase_list.empty() || multi_mixed) return 0;
            {
                std::printf("  [SPEC-PHASES %s START] phases=%s len=", ptag, phase_list.c_str());
                for (int s = 0; s < n_use; ++s) std::printf("%s%zu", s ? "," : "", gens[s].size());
                std::printf("\n");
            }
            struct PhaseSet {
                std::string name;
                bool halves = false, prof = false, alloc = false;
                int ns = 0;
                // INK4060_SPEC_SMALL items: "o" = the rules of today, "r" = the rule of the switch, "f" + one digit
                // for each stream = fixed draft counts (for example f444, f77, f5): small = 0 / 1 / 2, else -1.
                int small = -1, small_n = 0, small_ns[4] = {};
                RoundProfiler rp;
                int rounds = 0, emitted = 0;
                uint64_t drafted = 0;
                double ms = 0.0;
            };
            std::vector<std::unique_ptr<PhaseSet>> sets;
            size_t p0 = 0;
            while (p0 < phase_list.size()) {
                size_t p1 = phase_list.find(',', p0);
                if (p1 == std::string::npos) p1 = phase_list.size();
                std::string item = phase_list.substr(p0, p1 - p0);
                p0 = p1 + 1;
                if (item.empty()) continue;
                auto ps = std::make_unique<PhaseSet>();
                ps->name = item;
                ps->halves = item.front() == 'h';
                if (ps->halves) item.erase(item.begin());
                ps->prof = !item.empty() && item.back() == 'p';
                if (ps->prof) item.pop_back();
                ps->alloc = item == "a";
                ps->ns = ps->alloc ? 0 : std::atoi(item.c_str());
                if (item == "o" || item == "r" || item == "c") {
                    // "c" = "r" with the rows of rounds of 2 and 3 streams from the confidence of the drafter
                    ps->small = item == "o" ? 0 : (item == "r" ? 1 : 3);
                    ps->ns = -1;
                } else if (item.size() >= 2 && item.size() <= 5 && item.front() == 'f') {
                    ps->small = 2;
                    ps->ns = -1;
                    for (size_t k = 1; k < item.size(); ++k) ps->small_ns[ps->small_n++] = std::clamp(item[k] - '0', 1, kSpecMaxDrafts);
                }
                sets.push_back(std::move(ps));
            }
            const int phase_gen = spec_phase_gen > 0 ? spec_phase_gen : std::min(gen_target, 256);
            auto one_round = [&](PhaseSet* acc) -> int {   // 1 = done, 0 = a stream has ended, -1 = error
                for (int s = 0; s < n_use; ++s) {
                    if (anchors[s] == cfg.eos_token_id) return 0;
                }
                std::vector<int32_t> ems[4];
                DSparkDrafter::SpeculativeStreamItem items[4]{};
                uint64_t d0 = 0;
                for (int s = 0; s < n_use; ++s) {
                    items[s].seq = &seqs[s];
                    items[s].dseq = &dseqs[s];
                    items[s].anchor = anchors[s];
                    items[s].sp = greedy;
                    items[s].out_emitted = &ems[s];
                    items[s].stats = &sts[s];
                    if (keep_hist) items[s].history = &hist[s];
                    d0 += sts[s].total_drafted;
                }
                if (!drafter->speculative_step_multi(runner, items, n_use, &err)) {
                    std::fprintf(stderr, "speculative_step_multi(%d) failed in a phase: %s\n", n_use, err.c_str());
                    return -1;
                }
                for (int s = 0; s < n_use; ++s) {
                    for (int32_t t : ems[s]) {
                        anchors[s] = t;
                        gens[s].push_back(t);
                        if (keep_hist) hist[s].push_back(t);
                        if (acc) ++acc->emitted;
                        if (t == cfg.eos_token_id) break;
                    }
                    if (acc) acc->drafted += sts[s].total_drafted;
                }
                if (acc) {
                    acc->drafted -= d0;
                    ++acc->rounds;
                }
                return 1;
            };
            bool stop = false;
            for (int cyc = 0; cyc < std::max(1, spec_cycles) && !stop; ++cyc) {
                for (auto& ps : sets) {
                    ModelRunner::set_spec_split_override(ps->halves ? 1 : -1);
                    if (ps->small >= 0) {
                        drafter->set_spec_round_override(-1, -1);
                        drafter->set_small_override(ps->small, ps->small_ns, ps->small_n);
                    } else {
                        drafter->set_spec_round_override(ps->ns, ps->alloc ? 1 : 0);
                        drafter->set_small_override(-1);
                    }
                    runner.set_round_profiler(&ps->rp);
                    drafter->set_round_profiler(&ps->rp);
                    size_t goal[4] = {};
                    for (int s = 0; s < n_use; ++s) goal[s] = gens[s].size() + static_cast<size_t>(phase_gen);
                    const auto t0 = std::chrono::steady_clock::now();
                    while (true) {
                        bool ended = false;
                        for (int s = 0; s < n_use; ++s) ended = ended || gens[s].size() >= goal[s];
                        if (ended) break;
                        const int rr = one_round(ps.get());
                        if (rr < 0) return 1;
                        if (rr == 0) { stop = true; break; }
                    }
                    ps->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    runner.set_round_profiler(nullptr);
                    drafter->set_round_profiler(nullptr);
                    if (stop) break;
                }
            }
            for (auto& ps : sets) {
                std::printf("  [SPEC-PHASE %s] %d tokens in %d rounds, %.2f ms/round, %.2f tok/round, %.2f tok/s aggregate (with capture rounds), "
                            "rows/round=%.2f\n", ps->name.c_str(), ps->emitted, ps->rounds, ps->rounds ? ps->ms / ps->rounds : 0.0,
                            ps->rounds ? static_cast<double>(ps->emitted) / ps->rounds : 0.0, ps->ms > 0.0 ? ps->emitted * 1000.0 / ps->ms : 0.0,
                            ps->rounds ? static_cast<double>(ps->drafted) / ps->rounds + n_use : 0.0);
                ps->rp.print(("spec-phase " + ps->name).c_str());
            }
            for (auto& ps : sets) {
                if (!ps->prof || n_use != 4) continue;
                ModelRunner::set_spec_split_override(ps->halves ? 1 : -1);
                drafter->set_spec_round_override(ps->ns, ps->alloc ? 1 : 0);
                runner.set_multi_prof(true);
                MultiProf* mp = runner.multi_prof();
                drafter->set_multi_prof(mp);
                mp->reset_stats();
                mp->print_every_ = 0;
                for (int pr = 0; pr < 16; ++pr) {
                    const int rr = one_round(nullptr);
                    if (rr < 0) return 1;
                    if (rr == 0) break;
                }
                std::printf("  [SPEC-PHASE %s] eager class profile:\n", ps->name.c_str());
                mp->print();
                drafter->set_multi_prof(nullptr);
                runner.set_multi_prof(false);
            }
            print_spec("phases", 0, 0);
            ModelRunner::set_spec_split_override(-1);
            drafter->set_spec_round_override(-1, -1);
            drafter->set_small_override(-1);
            print_mc_hashes("MULTI-CTX-HASH-AFTER-PHASES");
            dump_gens(ptag, "a");
            return 0;
        };
        // --spec-phases2: a second list, run after the first one (for settings that change the row class of the
        // rounds: the tokens before its start line are those of the first list).
        if (run_phases(spec_phases, "S") != 0) return 1;
        if (run_phases(spec_phases2, "T") != 0) return 1;
        if (lookup_on) {
            uint64_t lk_r = 0, lk_d = 0, lk_a = 0;
            for (int s = 0; s < n_use; ++s) {
                lk_r += sts[s].lookup_rounds;
                lk_d += sts[s].lookup_drafted;
                lk_a += sts[s].lookup_accepted;
            }
            std::printf("%s\n", lookup_summary_line(lk_r, lk_d, lk_a).c_str());
            std::fflush(stdout);
        }
        for (int s = 0; s < n_use; ++s) {
            drafter->release_seq(dseqs[s]);
            seqs[s].release_all(pool);
        }
        return 0;
    }

    if (test_dspark && drafter) {
        std::printf("\n=== PHASE 5 DSPARK BLOCK-8 EXACT PARITY & SPEED GATE (REAL 26.4B MODEL) ===\n");
        // 0. Profile verify(4, 8, 12, 16) per-component breakdown + verify(8) vs 8x decode(1) logit parity
        {
            auto p_ids = make_synthetic_context(tok, 88);
            for (int prof_rows : {4, 8, 12, 16}) {
                SequenceKvState s_prof{};
                s_prof.virtual_slot_id = pool.acquire_virtual_slot();
                runner.prefill(s_prof, p_ids.data(), 64, false, nullptr, nullptr, &err);
                runner.profile_forward(s_prof, p_ids.data() + 64, prof_rows, &err);
                s_prof.release_all(pool);
            }

            SequenceKvState s_v8{}, s_d1{};
            s_v8.virtual_slot_id = pool.acquire_virtual_slot();
            s_d1.virtual_slot_id = pool.acquire_virtual_slot();
            runner.prefill(s_v8, p_ids.data(), 16, false, nullptr, nullptr, &err);
            runner.prefill(s_d1, p_ids.data(), 16, false, nullptr, nullptr, &err);
            int32_t nt_v8 = -1, nt_d1 = -1;
            std::vector<float> lv8, ld1;
            runner.prefill(s_v8, p_ids.data() + 16, 8, true, &nt_v8, &lv8, &err);
            SamplingParams sp0{};
            for (int k = 0; k < 8; ++k) {
                runner.decode_step(s_d1, p_ids[16 + k], sp0, &nt_d1, (k == 7) ? &ld1 : nullptr, &err);
            }
            const float diff8 = max_abs_diff(lv8, ld1);
            std::printf("[DIAG] Verify-path(8) vs 8x Decode(1) logit parity: max_abs_diff=%.6f | top1 v8=%d d1=%d (%s)\n",
                        diff8, nt_v8, nt_d1, (nt_v8 == nt_d1) ? "EXACT" : "DIFF");
            s_v8.release_all(pool);
            s_d1.release_all(pool);
            std::fflush(stdout);
        }

        // 1. SWA-1024 wrap-boundary rewind test (pos 1020..1044 crosses window=1024!)
        {
            auto w_ids = make_synthetic_context(tok, 1020);
            SamplingParams greedy{};
            SequenceKvState s_p{}, s_s{};
            s_p.virtual_slot_id = pool.acquire_virtual_slot();
            s_s.virtual_slot_id = pool.acquire_virtual_slot();
            DSparkSeqState dseq{};
            drafter->reset_seq(dseq, 0);
            int32_t nt_p = -1, nt_s = -1;
            runner.prefill(s_p, w_ids.data(), 1020, true, &nt_p, nullptr, &err);
            auto tap_cb = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                return drafter->ingest_context_taps(dseq, d_taps, pos0, cnt, pos0 + cnt == 1020, cerr);
            };
            runner.prefill_with_taps(s_s, w_ids.data(), 1020, true, tap_cb, &nt_s, nullptr, &err);
            std::vector<int32_t> pg = {nt_p}, sg = {nt_s};
            for (int i = 1; i < 32; ++i) {
                runner.decode_step(s_p, nt_p, greedy, &nt_p, nullptr, &err);
                pg.push_back(nt_p);
            }
            DSparkStats wst{};
            while (sg.size() < 32) {
                std::vector<int32_t> em;
                drafter->speculative_step(runner, s_s, dseq, nt_s, greedy, em, &wst, &err);
                for (int32_t t : em) {
                    nt_s = t;
                    sg.push_back(t);
                    if (sg.size() >= 32) break;
                }
            }
            int fd = -1;
            for (size_t i = 0; i < std::min(pg.size(), sg.size()); ++i) {
                if (pg[i] != sg[i]) { fd = static_cast<int>(i); break; }
            }
            std::printf("  [SWA-1024 Wrap Rewind pos=1020..1052] Exact=%s (first_diff=%d) | Accept=%.1f%% (%.2f tok/rnd)\n",
                        (pg == sg) ? "YES (100%)" : "NO", fd, wst.accept_rate() * 100.0, wst.avg_tokens_per_round());
            drafter->release_seq(dseq);
            s_p.release_all(pool);
            s_s.release_all(pool);
            std::fflush(stdout);
        }

        RoundProfiler rprof;
        if (round_profile) {
            runner.set_round_profiler(&rprof);
            drafter->set_round_profiler(&rprof);
            std::printf("[ROUND-PROFILE] ON: host parts = steady_clock wall time; *_gpu = cudaEvent pair around one "
                        "CUDA Graph replay (or eager enqueue), recorded outside capture; rounds that captured a graph "
                        "are skipped; one cudaEventSynchronize per round is added.\n");
        }

        struct Case { const char* name; const char* prompt; int gen_n; };
        const Case cases[] = {
            {"code", "Write a concise Python function implementing binary search with edge-case handling and type hints. Output code and brief explanation.", 256},
            {"math", "Solve step by step: A train leaves at 60 km/h and another 90 km away approaches at 90 km/h. When do they meet and how far did the first train travel?", 256},
        };
        SamplingParams greedy{};
        greedy.temperature = 0.0f;

        for (const auto& c : cases) {
            std::vector<ChatMessage> ms = {{"user", c.prompt, "", ""}};
            std::string pstr;
            if (!BpeTokenizer::render_chat_template(ms, effort, pstr, &err)) return 1;
            auto pids = tok.encode(pstr, true);

            // 1. Plain CUDA Graph decode reference
            SequenceKvState s_plain{};
            s_plain.virtual_slot_id = pool.acquire_virtual_slot();
            int32_t nt = -1;
            if (!runner.prefill(s_plain, pids.data(), static_cast<int>(pids.size()), true, &nt, nullptr, &err)) {
                std::fprintf(stderr, "plain prefill failed: %s\n", err.c_str());
                return 1;
            }
            std::vector<int32_t> plain_gen = {nt};
            auto tp0 = std::chrono::steady_clock::now();
            for (int i = 1; i < c.gen_n && nt != cfg.eos_token_id; ++i) {
                if (!runner.decode_step(s_plain, nt, greedy, &nt, nullptr, &err)) {
                    std::fprintf(stderr, "plain decode failed: %s\n", err.c_str());
                    return 1;
                }
                plain_gen.push_back(nt);
            }
            const double plain_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            const double plain_tps = (plain_gen.size() > 1) ? ((plain_gen.size() - 1) * 1000.0 / plain_ms) : 0.0;
            s_plain.release_all(pool);

            // 2. DSpark Block-8 speculative decode (both Adaptive K=4..8 and Fixed K=8)
            for (int mode = 0; mode < 2; ++mode) {
                const bool is_adaptive = (mode == 0);
                SequenceKvState s_spec{};
                s_spec.virtual_slot_id = pool.acquire_virtual_slot();
                DSparkSeqState dseq{};
                drafter->reset_seq(dseq, 0);
                int32_t anchor = -1;
                auto tap_cb = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                    const bool is_last = (pos0 + cnt == static_cast<int>(pids.size()));
                    return drafter->ingest_context_taps(dseq, d_taps, pos0, cnt, is_last, cerr);
                };
                if (!runner.prefill_with_taps(s_spec, pids.data(), static_cast<int>(pids.size()), true, tap_cb, &anchor, nullptr, &err)) {
                    std::fprintf(stderr, "dspark prefill failed: %s\n", err.c_str());
                    return 1;
                }
                std::vector<int32_t> spec_gen = {anchor};
                DSparkStats st{};
                double sum_draft_ms = 0.0, sum_verify_ms = 0.0, sum_ingest_ms = 0.0;
                uint64_t pos_acc[7] = {};
                if (round_profile) rprof.reset();
                auto ts0 = std::chrono::steady_clock::now();
                while (static_cast<int>(spec_gen.size()) < c.gen_n && anchor != cfg.eos_token_id) {
                    const auto tr0 = std::chrono::steady_clock::now();
                    if (round_profile) rprof.begin_round(1);
                    const int pos0 = s_spec.num_tokens;
                    const int ns = is_adaptive ? std::clamp(dseq.adaptive_draft_steps, 3, 7) : 7;
                    std::vector<int32_t> draft_toks;
                    auto td0 = std::chrono::steady_clock::now();
                    if (!drafter->draft_block(dseq, anchor, pos0, greedy, draft_toks, nullptr, &err, ns)) {
                        std::fprintf(stderr, "draft_block failed: %s\n", err.c_str());
                        return 1;
                    }
                    const double draft_ms_r = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    sum_draft_ms += draft_ms_r;
                    if (round_profile) rprof.add_host(RoundProfiler::DraftWall, draft_ms_r);

                    int32_t vtoks[8];
                    vtoks[0] = anchor;
                    for (int k = 0; k < ns; ++k) vtoks[k + 1] = draft_toks[k];
                    int acc_kv = 0;
                    std::vector<int32_t> emitted;
                    auto tv0 = std::chrono::steady_clock::now();
                    if (!runner.verify_block(s_spec, vtoks, ns + 1, greedy, nullptr, &acc_kv, &emitted, &err)) {
                        std::fprintf(stderr, "verify_block failed: %s\n", err.c_str());
                        return 1;
                    }
                    const double verify_ms_r = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    sum_verify_ms += verify_ms_r;
                    if (round_profile) {
                        rprof.add_host(RoundProfiler::VerifyWall, verify_ms_r);
                        rprof.gpu_begin(RoundProfiler::IngestGpu, runner.stream());
                    }

                    auto ti0 = std::chrono::steady_clock::now();
                    if (!drafter->ingest_context_taps(dseq, runner.d_tap_buf(), pos0, acc_kv, true, &err, /*sync_after=*/false)) {
                        std::fprintf(stderr, "ingest_context_taps failed: %s\n", err.c_str());
                        return 1;
                    }
                    const double ingest_ms_r = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    sum_ingest_ms += ingest_ms_r;
                    if (round_profile) {
                        rprof.gpu_end(RoundProfiler::IngestGpu, runner.stream());
                        rprof.add_host(RoundProfiler::IngestWall, ingest_ms_r);
                    }

                    const int acc_d = std::max(0, acc_kv - 1);
                    dseq.ema_accepted = 0.70f * dseq.ema_accepted + 0.30f * static_cast<float>(acc_d);
                    if (acc_d == ns && ns < 7) dseq.adaptive_draft_steps = std::min(7, ns + 2);
                    else if (dseq.ema_accepted < 1.30f) dseq.adaptive_draft_steps = 3;
                    else if (dseq.ema_accepted < 2.60f) dseq.adaptive_draft_steps = 4;
                    else if (dseq.ema_accepted < 4.20f) dseq.adaptive_draft_steps = 5;
                    else dseq.adaptive_draft_steps = 7;

                    st.total_rounds += 1;
                    st.total_drafted += static_cast<uint64_t>(ns);
                    st.total_accepted_drafts += static_cast<uint64_t>(acc_d);
                    st.total_emitted += static_cast<uint64_t>(emitted.size());
                    for (int k = 0; k < std::min(7, acc_d); ++k) pos_acc[k]++;
                    if (round_profile) {
                        rprof.add_host(RoundProfiler::RoundWall,
                                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count());
                        const int em_n = static_cast<int>(emitted.size());
                        rprof.end_round(&acc_d, &em_n);
                    }

                    for (int32_t t : emitted) {
                        anchor = t;
                        spec_gen.push_back(t);
                        if (t == cfg.eos_token_id || static_cast<int>(spec_gen.size()) >= c.gen_n) break;
                    }
                }
                const double spec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                const double spec_tps = (spec_gen.size() > 1) ? ((spec_gen.size() - 1) * 1000.0 / spec_ms) : 0.0;
                drafter->release_seq(dseq);
                s_spec.release_all(pool);

                int first_diff = -1;
                const size_t cmp_n = std::min(plain_gen.size(), spec_gen.size());
                for (size_t i = 0; i < cmp_n; ++i) {
                    if (plain_gen[i] != spec_gen[i]) { first_diff = static_cast<int>(i); break; }
                }
                const bool exact = (plain_gen == spec_gen);
                const double rnds = std::max<double>(1.0, static_cast<double>(st.total_rounds));
                std::printf("  [%s | %s] Plain: %5.2f tok/s | DSpark: %6.2f tok/s (%.2fx) | Accept: %.1f%% (%.2f tok/rnd) | ExactParity: %s\n",
                            c.name, is_adaptive ? "Adapt-K" : "Fixed-8",
                            plain_tps, spec_tps, (plain_tps > 0 ? spec_tps / plain_tps : 0.0),
                            st.accept_rate() * 100.0, st.avg_tokens_per_round(),
                            exact ? "100% EXACT" : "DIFF");
                std::printf("         Round (%llu rnds, avg_draft=%.2f): draft=%.2f ms | verify=%.2f ms | ingest=%.2f ms | total=%.2f ms/rnd | graphs(v5=%zu,d4=%zu)\n",
                            static_cast<unsigned long long>(st.total_rounds),
                            static_cast<double>(st.total_drafted) / rnds,
                            sum_draft_ms / rnds, sum_verify_ms / rnds, sum_ingest_ms / rnds,
                            (sum_draft_ms + sum_verify_ms + sum_ingest_ms) / rnds,
                            runner.verify_graph_num_nodes(5), drafter->draft_graph_num_nodes(4));
                if (!is_adaptive) {
                    std::printf("         Per-pos accept: [0]=%.0f%% [1]=%.0f%% [2]=%.0f%% [3]=%.0f%% [4]=%.0f%% [5]=%.0f%% [6]=%.0f%%\n",
                                100.0 * pos_acc[0] / rnds, 100.0 * pos_acc[1] / rnds, 100.0 * pos_acc[2] / rnds,
                                100.0 * pos_acc[3] / rnds, 100.0 * pos_acc[4] / rnds, 100.0 * pos_acc[5] / rnds,
                                100.0 * pos_acc[6] / rnds);
                }
                if (round_profile) {
                    const std::string lbl = std::string(c.name) + (is_adaptive ? " Adapt-K" : " Fixed-8");
                    rprof.print(lbl.c_str());
                }
                if (!exact) {
                    std::printf("         first_diff=%d plain=%d spec=%d\n", first_diff,
                                first_diff >= 0 ? plain_gen[first_diff] : -1,
                                first_diff >= 0 ? spec_gen[first_diff] : -1);
                }
                if (mode == 0) {
                    std::string preview = tok.decode(plain_gen, false);
                    if (preview.size() > 140) preview.resize(140);
                    for (char& ch : preview) if (ch == '\n' || ch == '\r') ch = ' ';
                    std::printf("         Sample text: \"%s...\"\n", preview.c_str());
                }
                std::fflush(stdout);
            }
        }

        // 3. Adaptive 2-Way / 3-Way / 4-Way Fused Joint Speculative Batching (N x 4 <= 16 rows!)
        {
            std::printf("\n=== ADAPTIVE 2-WAY / 3-WAY / 4-WAY JOINT SPECULATIVE BATCHING (N x 4 <= 16 ROWS) ===\n");
            const char* multi_prompts[4] = {
                cases[0].prompt,
                "Write a concise Python function implementing iterative binary search and recursive binary search with type hints. Output code and brief explanation.",
                "Write a concise Python class implementing an LRU cache using collections.OrderedDict with get and put methods and type hints. Output code and brief explanation.",
                "Write a concise Python function implementing merge sort and quick sort on a list of integers with type hints. Output code and brief explanation."
            };
            const char* mixed_prompts[4] = {
                cases[0].prompt,
                cases[1].prompt,
                multi_prompts[2],
                multi_prompts[3]
            };

            // Determinism check: per-stream output hash for every N-way bench; INK4060_MULTI_REPEAT=N reruns the
            // 4-way code bench N times and reports the first differing output token per stream vs the first run.
            std::vector<int32_t> ref_gens[4];
            std::vector<uint64_t> ref_drafted(4, 0), ref_acc(4, 0);
            bool have_ref = false;
            int repeat_run = 0;
            auto run_multi_bench = [&](int n_ways, const char* label, const char* const* p_list, const std::string& eff) -> bool {
                std::vector<int32_t> pids[4];
                SequenceKvState seqs[4]{};
                DSparkSeqState dseqs[4]{};
                int32_t anchors[4] = {-1, -1, -1, -1};
                std::vector<int32_t> gens[4];
                DSparkStats sts[4]{};

                for (int s = 0; s < n_ways; ++s) {
                    std::vector<ChatMessage> ms = {{"user", p_list[s], "", ""}};
                    std::string pstr;
                    if (!BpeTokenizer::render_chat_template(ms, eff, pstr, &err)) return false;
                    pids[s] = tok.encode(pstr, true);
                    seqs[s].virtual_slot_id = pool.acquire_virtual_slot();
                    drafter->reset_seq(dseqs[s], 0);
                    auto tap_s = [&, s](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                        return drafter->ingest_context_taps(dseqs[s], d_taps, pos0, cnt,
                                                            pos0 + cnt == static_cast<int>(pids[s].size()), cerr);
                    };
                    if (!runner.prefill_with_taps(seqs[s], pids[s].data(), static_cast<int>(pids[s].size()),
                                                  true, tap_s, &anchors[s], nullptr, &err)) {
                        std::fprintf(stderr, "multi-stream prefill failed (s=%d): %s\n", s, err.c_str());
                        return false;
                    }
                    gens[s].push_back(anchors[s]);
                }

                int full_rounds = 0;
                int full_emitted_toks = 0;
                double full_ms = 0.0;
                if (round_profile) rprof.reset();
                auto t_all0 = std::chrono::steady_clock::now();

                while (true) {
                    std::vector<int> act_idx;
                    for (int s = 0; s < n_ways; ++s) {
                        if (static_cast<int>(gens[s].size()) < 256 && anchors[s] != cfg.eos_token_id) {
                            act_idx.push_back(s);
                        }
                    }
                    if (act_idx.empty()) break;

                    if (act_idx.size() >= 2) {
                        const int cur_w = static_cast<int>(act_idx.size());
                        std::vector<int32_t> ems[4];
                        DSparkDrafter::SpeculativeStreamItem items[4]{};
                        for (int k = 0; k < cur_w; ++k) {
                            const int s = act_idx[static_cast<size_t>(k)];
                            items[k].seq = &seqs[s];
                            items[k].dseq = &dseqs[s];
                            items[k].anchor = anchors[s];
                            items[k].sp = greedy;
                            items[k].out_emitted = &ems[k];
                            items[k].stats = &sts[s];
                        }
                        auto tp0 = std::chrono::steady_clock::now();
                        if (!drafter->speculative_step_multi(runner, items, cur_w, &err)) {
                            std::fprintf(stderr, "speculative_step_multi(%d) failed: %s\n", cur_w, err.c_str());
                            return false;
                        }
                        const double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
                        if (cur_w == n_ways) {
                            full_ms += step_ms;
                            ++full_rounds;
                        }
                        for (int k = 0; k < cur_w; ++k) {
                            const int s = act_idx[static_cast<size_t>(k)];
                            for (int32_t t : ems[k]) {
                                anchors[s] = t;
                                gens[s].push_back(t);
                                if (cur_w == n_ways) ++full_emitted_toks;
                                if (t == cfg.eos_token_id || static_cast<int>(gens[s].size()) >= 256) break;
                            }
                        }
                    } else {
                        const int s = act_idx[0];
                        std::vector<int32_t> em;
                        if (!drafter->speculative_step(runner, seqs[s], dseqs[s], anchors[s], greedy, em, &sts[s], &err)) {
                            return false;
                        }
                        for (int32_t t : em) {
                            anchors[s] = t;
                            gens[s].push_back(t);
                            if (t == cfg.eos_token_id || static_cast<int>(gens[s].size()) >= 256) break;
                        }
                    }
                }

                const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
                int tot_dec_toks = 0;
                for (int s = 0; s < n_ways; ++s) tot_dec_toks += static_cast<int>(gens[s].size() - 1);
                const double tot_tps = (tot_ms > 0.0) ? (tot_dec_toks * 1000.0 / tot_ms) : 0.0;
                const double fused_tps = (full_ms > 0.0) ? (full_emitted_toks * 1000.0 / full_ms) : 0.0;
                std::printf("  [%s (%d-Way, %d rows) | eff=%s] Fused %d-Way: %6.2f tok/s (%5.2f/stream, %d tok, %d rnds, %.2f ms/rnd, %.2f tok/rnd) | E2E Total: %6.2f tok/s\n",
                            label, n_ways, n_ways * 4, eff.c_str(), n_ways,
                            fused_tps, fused_tps / n_ways, full_emitted_toks, full_rounds,
                            full_rounds > 0 ? full_ms / full_rounds : 0.0,
                            full_rounds > 0 ? static_cast<double>(full_emitted_toks) / full_rounds : 0.0,
                            tot_tps);
                std::fflush(stdout);
                if (round_profile) rprof.print(label);
                for (int s = 0; s < n_ways; ++s) {
                    uint64_t hsh = 1469598103934665603ULL;
                    for (int32_t t : gens[s]) { hsh ^= static_cast<uint32_t>(t); hsh *= 1099511628211ULL; }
                    std::printf("    [MULTI-HASH] %s run=%d stream=%d len=%zu hash=%016llx drafted=%llu accepted=%llu\n", label,
                                repeat_run, s, gens[s].size(), static_cast<unsigned long long>(hsh),
                                static_cast<unsigned long long>(sts[s].total_drafted),
                                static_cast<unsigned long long>(sts[s].total_accepted_drafts));
                }
                if (n_ways == 4 && std::strncmp(label, "4-Way code", 10) == 0) {
                    if (!have_ref) {
                        for (int s = 0; s < 4; ++s) { ref_gens[s] = gens[s]; ref_drafted[s] = sts[s].total_drafted; ref_acc[s] = sts[s].total_accepted_drafts; }
                        have_ref = true;
                    } else {
                        for (int s = 0; s < 4; ++s) {
                            size_t d = 0;
                            while (d < gens[s].size() && d < ref_gens[s].size() && gens[s][d] == ref_gens[s][d]) ++d;
                            const bool same = (d == gens[s].size() && d == ref_gens[s].size());
                            std::printf("    [MULTI-REPEAT] run=%d stream=%d output=%s first_diff=%lld drafts %s (acc %llu vs %llu)\n",
                                        repeat_run, s, same ? "SAME" : "DIFF", same ? -1LL : static_cast<long long>(d),
                                        (sts[s].total_drafted == ref_drafted[s] && sts[s].total_accepted_drafts == ref_acc[s]) ? "same" : "DIFF",
                                        static_cast<unsigned long long>(sts[s].total_accepted_drafts),
                                        static_cast<unsigned long long>(ref_acc[s]));
                        }
                    }
                }
                std::fflush(stdout);
                for (int s = 0; s < n_ways; ++s) {
                    drafter->release_seq(dseqs[s]);
                    seqs[s].release_all(pool);
                }
                return true;
            };

            if (!run_multi_bench(2, "2-Way code+math", mixed_prompts, effort)) return 1;
            if (!run_multi_bench(2, "2-Way code x2  ", multi_prompts, effort)) return 1;
            if (!run_multi_bench(3, "3-Way mixed x3 ", mixed_prompts, effort)) return 1;
            if (!run_multi_bench(3, "3-Way code x3  ", multi_prompts, effort)) return 1;
            if (!run_multi_bench(4, "4-Way mixed x4 ", mixed_prompts, effort)) return 1;
            hash_trace_mark(0);
            if (!run_multi_bench(4, "4-Way code x4  ", multi_prompts, effort)) return 1;
            {
                const char* e = std::getenv("INK4060_MULTI_REPEAT");
                const int nrep = e ? std::atoi(e) : 0;
                for (int r = 1; r <= nrep; ++r) {
                    repeat_run = r;
                    hash_trace_mark(r);
                    if (!run_multi_bench(4, "4-Way code x4  ", multi_prompts, effort)) return 1;
                }
                repeat_run = 0;
            }

            if (round_profile) {
                // Distinct-expert counter U. Tracing copies the router top-k ids after every MoE visit (D2D,
                // then one D2H per call); while tracing, decode/verify run eagerly (no graph replay), so these
                // rounds are not timed.
                runner.set_round_profiler(nullptr);
                drafter->set_round_profiler(nullptr);
                std::printf("\n=== MOE DISTINCT-EXPERT COUNTER U (eager trace, mixed prompts) ===\n");
                if (!runner.set_moe_trace(true, &err)) {
                    std::fprintf(stderr, "set_moe_trace failed: %s\n", err.c_str());
                    return 1;
                }
                const int nv = cfg.num_visits();
                std::vector<int32_t> tids;
                int trows = 0, tk = 0;

                // (a) 1-row decode
                {
                    std::vector<ChatMessage> ms = {{"user", mixed_prompts[1], "", ""}};
                    std::string pstr;
                    if (!BpeTokenizer::render_chat_template(ms, effort, pstr, &err)) return 1;
                    auto pids = tok.encode(pstr, true);
                    SequenceKvState sd{};
                    sd.virtual_slot_id = pool.acquire_virtual_slot();
                    int32_t nt = -1;
                    if (!runner.prefill(sd, pids.data(), static_cast<int>(pids.size()), true, &nt, nullptr, &err)) return 1;
                    DistinctExpertStats u1;
                    for (int i = 0; i < 64 && nt != cfg.eos_token_id; ++i) {
                        if (!runner.decode_step(sd, nt, greedy, &nt, nullptr, &err)) return 1;
                        if (!runner.fetch_moe_trace(tids, trows, tk, &err)) return 1;
                        u1.add(tids, nv, trows, tk);
                    }
                    sd.release_all(pool);
                    u1.print("1-row decode");
                }

                // (b) 4-way joint verify, 4 rows per stream = 16 rows
                {
                    std::vector<int32_t> pids[4];
                    SequenceKvState seqs[4]{};
                    DSparkSeqState dseqs[4]{};
                    int32_t anchors[4] = {-1, -1, -1, -1};
                    DSparkStats sts[4]{};
                    for (int s = 0; s < 4; ++s) {
                        std::vector<ChatMessage> ms = {{"user", mixed_prompts[s], "", ""}};
                        std::string pstr;
                        if (!BpeTokenizer::render_chat_template(ms, effort, pstr, &err)) return 1;
                        pids[s] = tok.encode(pstr, true);
                        seqs[s].virtual_slot_id = pool.acquire_virtual_slot();
                        drafter->reset_seq(dseqs[s], 0);
                        auto tap_s = [&, s](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                            return drafter->ingest_context_taps(dseqs[s], d_taps, pos0, cnt,
                                                                pos0 + cnt == static_cast<int>(pids[s].size()), cerr);
                        };
                        if (!runner.prefill_with_taps(seqs[s], pids[s].data(), static_cast<int>(pids[s].size()),
                                                      true, tap_s, &anchors[s], nullptr, &err)) return 1;
                    }
                    DistinctExpertStats u16;
                    for (int r = 0; r < 48; ++r) {
                        bool all_live = true;
                        for (int s = 0; s < 4; ++s) if (anchors[s] == cfg.eos_token_id) all_live = false;
                        if (!all_live) break;
                        std::vector<int32_t> ems[4];
                        DSparkDrafter::SpeculativeStreamItem items[4]{};
                        for (int s = 0; s < 4; ++s) {
                            items[s].seq = &seqs[s];
                            items[s].dseq = &dseqs[s];
                            items[s].anchor = anchors[s];
                            items[s].sp = greedy;
                            items[s].out_emitted = &ems[s];
                            items[s].stats = &sts[s];
                        }
                        if (!drafter->speculative_step_multi(runner, items, 4, &err)) {
                            std::fprintf(stderr, "U pass speculative_step_multi failed: %s\n", err.c_str());
                            return 1;
                        }
                        if (!runner.fetch_moe_trace(tids, trows, tk, &err)) return 1;
                        if (trows == 16) u16.add(tids, nv, trows, tk);
                        for (int s = 0; s < 4; ++s) {
                            if (!ems[s].empty()) anchors[s] = ems[s].back();
                        }
                    }
                    for (int s = 0; s < 4; ++s) {
                        drafter->release_seq(dseqs[s]);
                        seqs[s].release_all(pool);
                    }
                    u16.print("4-way verify (16 rows)");
                }
                runner.set_moe_trace(false, &err);
            }
        }
        return 0;
    }

    if (!kld_dump_path.empty() || !kld_ref_path.empty() || !kld_opt.corpus_path.empty() || kld_opt.prefix_tokens > 0) {
        kld_opt.dump_path = kld_dump_path;
        kld_opt.ref_path = kld_ref_path;
        return run_kld_eval(runner, pool, tok, kld_opt);
    }

    if (test_needle_ctx > 0) {
        return run_needle_and_cache_exactness(runner, pool, pcache, tok, cfg, test_needle_ctx, drafter.get(), ssd_store);
    }

    if (!chunk_scan.empty()) {
        // Chunk-size A/B: for every prompt length L, prefill tokens [0, L) into a new sequence and print the FNV-1a of
        // the last-row logits bits and of 16 greedy tokens. Run it with two --chunk values and compare the lines.
        // Variant "split" (--scan-split): the same prompt in two prefill calls (a request that extends an earlier one).
        int max_len = 0;
        for (int L : chunk_scan) max_len = std::max(max_len, L);
        std::vector<int32_t> ctx;
        if (!ctx_file.empty()) {
            std::string text;
            if (!read_text_file(ctx_file, text)) {
                std::fprintf(stderr, "Failed to read --ctx-file %s\n", ctx_file.c_str());
                return 1;
            }
            ctx = tok.encode(text, false);
        }
        const bool from_file = static_cast<int>(ctx.size()) >= max_len;
        if (!from_file) ctx = make_synthetic_context(tok, max_len);
        auto fnv = [](uint64_t h, const void* p, size_t n) {
            const unsigned char* b = static_cast<const unsigned char*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
            return h;
        };
        SamplingParams greedy{};
        greedy.temperature = 0.0f;
        std::string err;
        std::printf("[SCAN-CFG] chunk=%d src=%s lengths=%zu\n", chunk, from_file ? "file" : "synthetic", chunk_scan.size());
        for (int L : chunk_scan) {
            for (int variant = 0; variant < (scan_split ? 2 : 1); ++variant) {
                SequenceKvState seq{};
                seq.local_slot_id = pool.acquire_local_slot();
                if (seq.local_slot_id < 0) {
                    std::fprintf(stderr, "no local slot\n");
                    return 1;
                }
                int32_t nt = -1;
                std::vector<float> logits;
                const int split = (variant == 1) ? (L * 2 / 3) : 0;   // not aligned to a chunk or a KV block in general
                bool ok = true;
                if (split > 0) ok = runner.prefill(seq, ctx.data(), split, false, &nt, nullptr, &err);
                ok = ok && runner.prefill(seq, ctx.data() + split, L - split, true, &nt, &logits, &err);
                if (!ok) {
                    std::fprintf(stderr, "chunk-scan prefill(%d) failed: %s\n", L, err.c_str());
                    return 1;
                }
                const uint64_t lh = fnv(1469598103934665603ULL, logits.data(), logits.size() * sizeof(float));
                const int32_t first = nt;
                uint64_t th = fnv(1469598103934665603ULL, &nt, sizeof(nt));
                int32_t t = nt;
                for (int i = 0; i < 16; ++i) {
                    if (!runner.decode_step(seq, t, greedy, &t, nullptr, &err)) {
                        std::fprintf(stderr, "chunk-scan decode_step failed: %s\n", err.c_str());
                        return 1;
                    }
                    th = fnv(th, &t, sizeof(t));
                }
                std::printf("[SCAN] L=%d variant=%s logits_fnv=%016llx tokens_fnv=%016llx next=%d\n", L, variant ? "split" : "one",
                            static_cast<unsigned long long>(lh), static_cast<unsigned long long>(th), first);
                if (!scan_dir.empty()) {
                    // First run (no file): write the logits. Later run: compare with the stored logits of the first run.
                    const std::string path = scan_dir + "/L" + std::to_string(L) + (variant ? "-split" : "-one") + ".bin";
                    std::vector<float> ref(logits.size());
                    std::FILE* f = std::fopen(path.c_str(), "rb");
                    if (!f) {
                        f = std::fopen(path.c_str(), "wb");
                        if (!f || std::fwrite(logits.data(), sizeof(float), logits.size(), f) != logits.size()) {
                            std::fprintf(stderr, "chunk-scan: cannot write %s\n", path.c_str());
                            return 1;
                        }
                        std::fclose(f);
                    } else {
                        const size_t got = std::fread(ref.data(), sizeof(float), ref.size(), f);
                        std::fclose(f);
                        if (got != ref.size()) {
                            std::fprintf(stderr, "chunk-scan: %s has another size\n", path.c_str());
                            return 1;
                        }
                        auto top5 = [](const std::vector<float>& v) {
                            std::vector<int> idx(v.size());
                            for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
                            const size_t k = std::min<size_t>(5, idx.size());
                            std::partial_sort(idx.begin(), idx.begin() + static_cast<ptrdiff_t>(k), idx.end(),
                                              [&](int x, int y) { return v[x] > v[y] || (v[x] == v[y] && x < y); });
                            idx.resize(k);
                            return idx;
                        };
                        auto probs = [](const std::vector<float>& v) {
                            double mx = -1e300;
                            for (float x : v) mx = std::max(mx, static_cast<double>(x));
                            double sum = 0.0;
                            std::vector<double> pr(v.size());
                            for (size_t i = 0; i < v.size(); ++i) { pr[i] = std::exp(static_cast<double>(v[i]) - mx); sum += pr[i]; }
                            for (double& x : pr) x /= sum;
                            return pr;
                        };
                        double max_abs = 0.0, max_rel = 0.0, max_dp = 0.0;
                        size_t ndiff = 0;
                        const std::vector<double> pa = probs(ref), pb = probs(logits);
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double d = std::fabs(static_cast<double>(logits[i]) - static_cast<double>(ref[i]));
                            if (std::memcmp(&logits[i], &ref[i], sizeof(float)) != 0) ++ndiff;
                            max_abs = std::max(max_abs, d);
                            if (std::fabs(ref[i]) >= 1.0f) max_rel = std::max(max_rel, d / std::fabs(static_cast<double>(ref[i])));
                            max_dp = std::max(max_dp, std::fabs(pa[i] - pb[i]));
                        }
                        const std::vector<int> ta = top5(ref), tb = top5(logits);
                        std::printf("[SCAN-DIFF] L=%d variant=%s n=%zu differ=%zu max_abs=%.6g max_rel=%.6g max_prob_diff=%.6g "
                                    "argmax_same=%d top5_same=%d ref_top1=%d ref_p1=%.6f ref_margin12=%.6g\n",
                                    L, variant ? "split" : "one", ref.size(), ndiff, max_abs, max_rel, max_dp,
                                    (ta[0] == tb[0]) ? 1 : 0, (ta == tb) ? 1 : 0, ta[0], pa[ta[0]],
                                    ta.size() > 1 ? static_cast<double>(ref[ta[0]]) - static_cast<double>(ref[ta[1]]) : 0.0);
                    }
                }
                std::fflush(stdout);
                seq.release_all(pool);
            }
        }
        return 0;
    }

    if (profile_at >= 0) {
        auto ctx = make_synthetic_context(tok, profile_at + 4 * chunk + 64);
        SequenceKvState seq{};
        seq.local_slot_id = pool.acquire_local_slot();
        int32_t nt = -1;
        std::vector<float> pre_logits;
        const auto tp0 = std::chrono::steady_clock::now();
        if (profile_at > 0 && !runner.prefill(seq, ctx.data(), profile_at, true, &nt, &pre_logits, &err)) {
            std::fprintf(stderr, "prefill(%d) failed: %s\n", profile_at, err.c_str());
            return 1;
        }
        const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
        auto fnv = [](uint64_t h, const void* p, size_t n) {
            const unsigned char* b = static_cast<const unsigned char*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
            return h;
        };
        // Bit-identity evidence: FNV-1a of the raw logit bits of the last prefill row
        std::printf("[HASH] prefill(%d) %.2f s (%.1f tok/s) next=%d logits_fnv=%016llx (%zu floats)\n", profile_at, pre_s,
                    pre_s > 0 ? profile_at / pre_s : 0.0, nt,
                    static_cast<unsigned long long>(fnv(1469598103934665603ULL, pre_logits.data(), pre_logits.size() * sizeof(float))),
                    pre_logits.size());
        if (!runner.profile_forward(seq, ctx.data() + seq.num_tokens, chunk, &err) ||
            !runner.profile_forward(seq, ctx.data() + seq.num_tokens, 1, &err)) {
            std::fprintf(stderr, "profile_forward failed: %s\n", err.c_str());
            return 1;
        }
        {
            // Greedy continuation after the profiled chunk: FNV-1a of the token ids
            SamplingParams greedy{};
            greedy.temperature = 0.0f;
            int32_t t = (nt >= 0) ? nt : ctx[0];
            uint64_t h = 1469598103934665603ULL;
            for (int i = 0; i < 32; ++i) {
                if (!runner.decode_step(seq, t, greedy, &t, nullptr, &err)) {
                    std::fprintf(stderr, "decode_step failed: %s\n", err.c_str());
                    return 1;
                }
                h = fnv(h, &t, sizeof(t));
            }
            std::printf("[HASH] greedy 32 tokens at pos %d: tokens_fnv=%016llx last=%d\n", seq.num_tokens,
                        static_cast<unsigned long long>(h), t);
            print_launch_counts();
        }
        {
            // Wall time of plain (not profiled) chunks at this position: the difference to the profile total is the
            // time between kernels that the per-component events do not see, minus the profile sync cost.
            for (int rep_i = 0; rep_i < 2; ++rep_i) {
                int32_t t2 = -1;
                const auto tc0 = std::chrono::steady_clock::now();
                if (!runner.prefill(seq, ctx.data() + profile_at + chunk + 1 + rep_i * chunk, chunk, true, &t2, nullptr, &err)) {
                    std::fprintf(stderr, "plain chunk failed: %s\n", err.c_str());
                    break;
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                std::printf("[CHUNK] plain %d-row chunk ending at pos %d: %.2f ms (%.1f tok/s)\n", chunk, seq.num_tokens, ms, chunk * 1000.0 / ms);
            }
        }
        seq.release_all(pool);
        return 0;
    }

    if (ctx_only) {
        std::vector<int32_t> ctx_src;
        if (!ctx_file.empty()) {
            std::string text;
            if (!read_text_file(ctx_file, text)) {
                std::fprintf(stderr, "Failed to read --ctx-file %s\n", ctx_file.c_str());
                return 1;
            }
            ctx_src = tok.encode(text, false);
        }
        return run_ctx_only_bench(runner, pool, tok, ctx_lengths, drafter.get(),
                                  ctx_file.empty() ? nullptr : &ctx_src, ctx_gen);
    }

    if (bench_phase4) {
        return run_phase4_benchmarks(runner, pool, pcache, tok, cfg, ctx_lengths);
    }

    if (profile_diag) {
        // 0. Quick Teacher-Forced PPL check (same 188-tok passage)
        {
            const std::string ppl_text =
                "In computer science, a hash table is a data structure that implements an associative array, "
                "mapping keys to values using a hash function to compute an index into an array of buckets or slots. "
                "When two distinct keys hash to the same bucket, a collision occurs and is resolved using chaining or open addressing. "
                "Well-designed hash tables achieve amortized O(1) lookup, insertion, and deletion time complexity.\n"
                "def binary_search(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo <= hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] == target:\n"
                "            return mid\n"
                "        elif nums[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid - 1\n"
                "    return -1\n";
            auto ppl_ids = tok.encode(ppl_text, false);
            SequenceKvState seq{};
            seq.local_slot_id = pool.acquire_local_slot();
            double ppl = 0.0, nll = 0.0;
            runner.eval_perplexity(seq, ppl_ids, ppl, nll, &err);
            seq.release_all(pool);
            std::printf("\n[QUALITY] Teacher-forced (%zu tokens): avg_NLL = %.4f, PPL = %.3f\n", ppl_ids.size(), nll, ppl);
            std::fflush(stdout);
        }
        // 1. Per-component profile: prefill(chunk) and decode(1) at pos=chunk
        auto ctx = make_synthetic_context(tok, chunk + 4);
        {
            SequenceKvState seq{};
            seq.local_slot_id = pool.acquire_local_slot();
            runner.profile_forward(seq, ctx.data(), chunk, &err);
            runner.profile_forward(seq, ctx.data() + chunk, 1, &err);
            seq.release_all(pool);
        }
        // 2. Real-weight Prefill(24) vs 24x Decode(1) logit parity check
        {
            auto p_ids = make_synthetic_context(tok, 24);
            SequenceKvState s_pre{}, s_dec{};
            s_pre.local_slot_id = pool.acquire_local_slot();
            s_dec.local_slot_id = pool.acquire_local_slot();
            int32_t nt_p = -1, nt_d = -1;
            std::vector<float> lp, ld;
            runner.prefill(s_pre, p_ids.data(), 24, true, &nt_p, &lp, &err);
            SamplingParams sp0{};
            for (int i = 0; i < 24; ++i) {
                runner.decode_step(s_dec, p_ids[i], sp0, &nt_d, (i == 23) ? &ld : nullptr, &err);
            }
            const float diff = max_abs_diff(lp, ld);
            std::printf("\n[DIAG] Real-26.4B Prefill(24) vs 24x Decode(1): max_abs_diff=%.6f | top1 pre=%d dec=%d (%s)\n",
                        diff, nt_p, nt_d, (nt_p == nt_d) ? "EXACT" : "DIFF");
            s_pre.release_all(pool);
            s_dec.release_all(pool);
        }
        // 3. Sampling & Effort quality check (temp=0.0 vs temp=0.7, effort=low vs none)
        auto try_gen = [&](const char* tag, const std::string& sys, const std::string& u,
                           const std::string& eff, float temp, float tp, int ngen) {
            std::vector<ChatMessage> ms;
            if (!sys.empty()) ms.push_back({"system", sys, "", ""});
            ms.push_back({"user", u, "", ""});
            std::string ps;
            BpeTokenizer::render_chat_template(ms, eff, ps, &err);
            auto ids = tok.encode(ps, true);
            SequenceKvState seq{};
            seq.local_slot_id = pool.acquire_local_slot();
            SamplingParams sp{}; sp.temperature = temp; sp.top_p = tp; sp.seed = 42;
            int32_t nt = -1; std::vector<float> lg;
            runner.prefill(seq, ids.data(), static_cast<int>(ids.size()), true, &nt, (temp > 0.0f) ? &lg : nullptr, &err);
            if (temp > 0.0f) nt = ModelRunner::sample_logits_host(lg.data(), cfg.unpadded_vocab_size, sp, 0);
            std::vector<int32_t> out = {nt};
            for (int i = 1; i < ngen && nt != cfg.eos_token_id; ++i) {
                runner.decode_step(seq, nt, sp, &nt, nullptr, &err);
                out.push_back(nt);
            }
            std::printf("\n--- [%s] (temp=%.1f eff=%s, %zu tok) ---\n%s\n",
                        tag, temp, eff.c_str(), out.size(), tok.decode(out, false).c_str());
            std::fflush(stdout);
            seq.release_all(pool);
        };
        try_gen("qa_low_greedy", "", "Explain Mixture-of-Experts routing in two sentences.", "low", 0.0f, 0.9f, 128);
        try_gen("qa_none_temp07", "You are a concise, accurate assistant.", "Explain Mixture-of-Experts routing in two sentences.", "none", 0.7f, 0.9f, 128);
        try_gen("code_none_temp07", "", "Write a Python function `is_prime(n)` and briefly explain its time complexity.", "none", 0.7f, 0.9f, 160);
        try_gen("code_low_temp07", "", "Write a Python function `is_prime(n)` and briefly explain its time complexity.", "low", 0.7f, 0.9f, 192);
        return 0;
    }

    // Standard single-turn generation (supports Vision --image + Plain CUDA Graph OR --dspark Block-8 speculative decode!)
    std::vector<ImageEmbedSpan> image_embeds;
    std::vector<ChatMessage> msgs;
    if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", "", {}});
    if (image_paths.empty()) {
        msgs.push_back({"user", user_prompt, "", "", {}});
    } else {
        if (!weights.has_vision() || !cfg.vision.enabled) {
            std::fprintf(stderr, "Error: --image specified but model .ik4060 has no vision weights (model.visual.*)\n");
            return 1;
        }
        VisionEncoder vision;
        if (!vision.init(weights, cuda_be, &err)) {
            std::fprintf(stderr, "VisionEncoder init failed: %s\n", err.c_str());
            return 1;
        }
        ChatMessage um{};
        um.role = "user";
        double v_before = 0, v_tot = 0, v_free = 0;
        query_vram_mib(v_before, v_tot, v_free);
        const int max_img_toks = VisionEncoder::max_tokens_for_scratch(runner.scratch_vram_bytes(), 1024);
        for (const auto& ipath : image_paths) {
            RgbImage rgb{};
            if (!VisionEncoder::decode_image_url_or_path(ipath, rgb, &err)) {
                std::fprintf(stderr, "Image decode failed (%s): %s\n", ipath.c_str(), err.c_str());
                return 1;
            }
            EncodedImage enc{};
            if (!vision.encode_image(rgb, enc, runner.scratch_slab(), runner.scratch_vram_bytes(), max_img_toks, &err)) {
                std::fprintf(stderr, "Vision encode failed (%s): %s\n", ipath.c_str(), err.c_str());
                return 1;
            }
            double v_after = 0;
            query_vram_mib(v_after, v_tot, v_free);
            std::printf("[VISION] Encoded %s (%dx%d -> %dx%d = %d visual tokens) in %.1f ms | VRAM before=%.0f MiB, after=%.0f MiB (delta=%+.0f MiB)\n",
                        ipath.c_str(), rgb.width, rgb.height, enc.grid_h_merged, enc.grid_w_merged, enc.num_tokens,
                        enc.encode_ms, v_before, v_after, v_after - v_before);
            ImageEmbedSpan span{};
            span.num_tokens = enc.num_tokens;
            span.bf16_embeds = std::move(enc.bf16_embeds);
            span.content_hash = enc.content_hash;
            image_embeds.push_back(std::move(span));
            um.parts.push_back(ChatContentPart{"image", "", enc.num_tokens});
        }
        um.parts.push_back(ChatContentPart{"text", user_prompt, 1});
        msgs.push_back(std::move(um));
    }
    std::vector<int32_t> prompt_ids;
    std::vector<ChatImageSpan> img_spans;
    if (!tok.tokenize_chat_messages(msgs, effort, prompt_ids, &img_spans, &err)) {
        std::fprintf(stderr, "Chat template error: %s\n", err.c_str());
        return 1;
    }
    if (img_spans.size() != image_embeds.size()) {
        std::fprintf(stderr, "Internal image span count mismatch (%zu vs %zu)\n", img_spans.size(), image_embeds.size());
        return 1;
    }
    std::vector<int32_t> cache_key_ids = prompt_ids;
    for (size_t i = 0; i < img_spans.size(); ++i) {
        image_embeds[i].start_pos = img_spans[i].start_pos;
        const uint64_t chash = image_embeds[i].content_hash;
        for (int k = 0; k < img_spans[i].num_tokens; ++k) {
            const uint64_t mix = chash ^ (static_cast<uint64_t>(k + 1) * 0x9E3779B97F4A7C15ULL);
            const int32_t syn_key = -static_cast<int32_t>((mix & 0x3FFFFFFFULL) + 1ULL);
            cache_key_ids[static_cast<size_t>(img_spans[i].start_pos + k)] = syn_key;
        }
    }
    if (prompt_ids.size() + 16 > pool.stats().max_tokens_capacity()) {
        std::fprintf(stderr, "Prompt length (%zu tok) exceeds dynamic context pool capacity (%zu tok)\n",
                     prompt_ids.size(), pool.stats().max_tokens_capacity());
        return 1;
    }

    SequenceKvState seq{};
    seq.virtual_slot_id = pool.acquire_virtual_slot();
    if (seq.virtual_slot_id < 0) {
        std::fprintf(stderr, "Failed acquiring virtual slot\n");
        return 1;
    }

    SamplingParams sp{};
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.seed = seed;

    DSparkSeqState dseq{};
    bool run_dspark = dspark_active && (drafter != nullptr) && drafter->is_ready();

    int32_t next_tok = -1;
    std::vector<float> logits;
    auto tp0 = std::chrono::steady_clock::now();

    // Acquire any cached prefix (VRAM / RAM / Tier-2 NVMe SSD across CLI invocations!)
    PrefixAcquireResult acq{};
    if (cache_key_ids.size() > 1) {
        std::vector<int32_t> probe(cache_key_ids.begin(), cache_key_ids.end() - 1);
        acq = pcache.acquire_prefix(probe, seq);
    }
    int prefill_cursor = acq.reused_tokens;
    bool dspark_restored = false;
    if (run_dspark) {
        if (acq.reused_tokens > 0 && cache_key_ids.size() >= static_cast<size_t>(acq.reused_tokens)) {
            const uint64_t ph = DSparkDrafter::hash_prefix_tokens(cache_key_ids.data(), static_cast<size_t>(acq.reused_tokens));
            dspark_restored = drafter->restore_prefix_checkpoint(ph, dseq, acq.reused_tokens);
        }
        if (!dspark_restored) {
            drafter->reset_seq(dseq, prefill_cursor);
            if (prefill_cursor > 256) run_dspark = false;
        }
    }

    const int total_p = static_cast<int>(prompt_ids.size());
    const int prompt_aligned = ((total_p - 1) / kKvBlockTokens) * kKvBlockTokens;
    bool pre_ok = true;
    const std::vector<ImageEmbedSpan>* img_ptr = image_embeds.empty() ? nullptr : &image_embeds;

    // If an aligned boundary exists ahead of prefill_cursor, stop there once to persist SSD + DSpark checkpoint!
    if (prompt_aligned >= kKvBlockTokens && prompt_aligned < total_p && prefill_cursor < prompt_aligned) {
        const int part1 = prompt_aligned - prefill_cursor;
        if (run_dspark) {
            auto tap_cb1 = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                const bool is_last = (pos0 + cnt == prompt_aligned);
                return drafter->ingest_context_taps(dseq, d_taps, pos0, cnt, is_last, cerr);
            };
            pre_ok = runner.prefill_with_taps(seq, prompt_ids.data() + prefill_cursor, part1, false,
                                              tap_cb1, nullptr, nullptr, &err, img_ptr);
        } else {
            pre_ok = runner.prefill(seq, prompt_ids.data() + prefill_cursor, part1, false,
                                    nullptr, nullptr, &err, img_ptr);
        }
        if (pre_ok) {
            prefill_cursor = prompt_aligned;
            std::vector<int32_t> ckpt_slice(cache_key_ids.begin(), cache_key_ids.begin() + prompt_aligned);
            pcache.insert_checkpoint(ckpt_slice, seq);
            if (run_dspark && dseq.has_f_rnn && dseq.ctx_origin == 0 && dseq.abs_len() == prompt_aligned) {
                std::unordered_set<uint64_t> prot_packs;
                uint64_t prot_ckpt = 0;
                pcache.collect_prefix_ssd_protection(ckpt_slice, prot_packs, prot_ckpt);
                const uint64_t ph = DSparkDrafter::hash_prefix_tokens(ckpt_slice.data(), ckpt_slice.size());
                (void)drafter->save_prefix_checkpoint(ph, dseq, 512ULL * 1024 * 1024, prompt_aligned,
                                                      &prot_packs, prot_ckpt);
                pcache.reconcile_ssd_evictions();
            }
        }
    }

    if (pre_ok) {
        const int rem_p = total_p - prefill_cursor;
        if (run_dspark) {
            auto tap_cb = [&](const __nv_bfloat16* d_taps, int pos0, int cnt, std::string* cerr) -> bool {
                const bool is_last = (pos0 + cnt == total_p);
                return drafter->ingest_context_taps(dseq, d_taps, pos0, cnt, is_last, cerr);
            };
            pre_ok = runner.prefill_with_taps(seq, prompt_ids.data() + prefill_cursor, rem_p, true,
                                              tap_cb, &next_tok, (temperature > 0.0f) ? &logits : nullptr, &err, img_ptr);
        } else {
            pre_ok = runner.prefill(seq, prompt_ids.data() + prefill_cursor, rem_p, true,
                                    &next_tok, (temperature > 0.0f) ? &logits : nullptr, &err, img_ptr);
        }
    }
    if (!pre_ok) {
        std::fprintf(stderr, "Prefill failed: %s\n", err.c_str());
        if (run_dspark) drafter->release_seq(dseq);
        seq.release_all(pool);
        return 1;
    }
    if (temperature > 0.0f) {
        next_tok = ModelRunner::sample_logits_host(logits.data(), cfg.unpadded_vocab_size, sp, 0);
    }
    const double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

    std::printf("\n--- Generation (prompt=%zu tok, reused=%d [ssd_blks=%zu], prefill=%.1f ms / %.1f tok/s, mode=%s) ---\n",
                prompt_ids.size(), acq.reused_tokens, acq.ssd_promoted_blocks,
                pre_ms, prompt_ids.size() * 1000.0 / std::max(0.01, pre_ms),
                run_dspark ? "DSpark-Block8" : "Plain-Graph");
    int generated = 0;
    DSparkStats dstats{};
    std::string pending_utf8;
    auto emit_tok = [&](int32_t tid) {
        pending_utf8 += tok.decode_token(tid, false);
        std::string valid = HttpServer::extract_valid_utf8_prefix(pending_utf8);
        if (!valid.empty()) {
            std::fwrite(valid.data(), 1, valid.size(), stdout);
            std::fflush(stdout);
        }
    };

    auto td0 = std::chrono::steady_clock::now();
    if (next_tok != cfg.eos_token_id && max_tokens > 0) {
        emit_tok(next_tok);
        ++generated;
    }
    while (generated < max_tokens && next_tok != cfg.eos_token_id &&
           seq.num_tokens + 8 < static_cast<int>(pool.stats().max_tokens_capacity())) {
        if (run_dspark && (max_tokens - generated) >= 2) {
            std::vector<int32_t> newly;
            if (!drafter->speculative_step(runner, seq, dseq, next_tok, sp, newly, &dstats, &err)) {
                std::fprintf(stderr, "\nDSpark decode failed: %s\n", err.c_str());
                drafter->release_seq(dseq);
                seq.release_all(pool);
                return 1;
            }
            for (int32_t t : newly) {
                next_tok = t;
                if (t == cfg.eos_token_id) break;
                emit_tok(t);
                ++generated;
                if (generated >= max_tokens) break;
            }
        } else {
            if (!runner.decode_step(seq, next_tok, sp, &next_tok, nullptr, &err)) {
                std::fprintf(stderr, "\nDecode failed: %s\n", err.c_str());
                if (run_dspark) drafter->release_seq(dseq);
                seq.release_all(pool);
                return 1;
            }
            if (next_tok == cfg.eos_token_id) break;
            emit_tok(next_tok);
            ++generated;
        }
    }
    if (!pending_utf8.empty()) {
        std::fwrite(pending_utf8.data(), 1, pending_utf8.size(), stdout);
        std::fflush(stdout);
    }
    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    double used_mib = 0, total_mib = 0, free_mib = 0;
    query_vram_mib(used_mib, total_mib, free_mib);
    if (run_dspark && dstats.total_rounds > 0) {
        std::printf("\n--- Done: %d tokens in %.1f ms (%.2f tok/s) | DSpark accept=%.1f%% (%.2f tok/rnd) | VRAM %.0f / %.0f MiB ---\n",
                    generated, dec_ms, (generated > 1 && dec_ms > 0.0) ? ((generated - 1) * 1000.0 / dec_ms) : 0.0,
                    dstats.accept_rate() * 100.0, dstats.avg_tokens_per_round(), used_mib, total_mib);
    } else {
        std::printf("\n--- Done: %d tokens in %.1f ms (%.2f tok/s) | VRAM %.0f / %.0f MiB ---\n",
                    generated, dec_ms, (generated > 1 && dec_ms > 0.0) ? ((generated - 1) * 1000.0 / dec_ms) : 0.0,
                    used_mib, total_mib);
    }
    if (run_dspark) drafter->release_seq(dseq);
    seq.release_all(pool);
    pcache.flush_ssd();
    return 0;
}
