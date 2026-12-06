#include "cache/metal_backend.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "core/sampling.hpp"
#include "engine/qwen4_runner.hpp"
#include "format/mlx_safetensors_loader.hpp"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <dir> [options]\n"
        "  --prompt <text>       Input prompt (default: 'Explain Apple Silicon unified memory in two sentences.')\n"
        "  --chat                Wrap prompt with Qwen4 chat template\n"
        "  --tokens <csv>        Explicit comma-separated token IDs (bypass tokenizer)\n"
        "  --max-tokens <N>      Max decode tokens (default: 64)\n"
        "  --max-seq-len <N>     Max sequence length per stream (default: 8192)\n"
        "  --kv-tokens <N>       Paged BF16 KV pool capacity in tokens (0=auto, default: auto)\n"
        "  --contiguous          Use legacy contiguous KV buffers instead of paged pool\n"
        "  --chunk <N>           Prefill chunk size (default: 512)\n"
        "  --ple-mode <mode>     mmap (default) or resident\n"
        "  --ways <W>            Multi-way plain decode benchmark (1..8, default: 1)\n"
        "  --shared-prefix       Multi-way: prefill once and fork CoW prefix pages across all ways\n"
        "  --bench-suite         Load once and run warm 1/4/8-way decode + 512/2048 prefill suite\n"
        "  --bench-fullpool      Allocate real 500K BF16 KV pool and bench 4x125K & 8x62.5K full-pool decode\n"
        "  --eval-ppl            Compute exact teacher-forced NLL & PPL on prompt tokens\n"
        "  --mtp <K>             Enable Lightning MTP drafting with depth K (0=off, 1..4)\n"
        "  --prefill-len <N>     Synthetic prefill length benchmark (0=off)\n"
        "  --dump-dir <dir>      Dump layer taps and FP32 logits to binary files for parity check\n"
        "  --temp <T>            Sampling temperature (default: 0.0 = greedy)\n",
        prog);
}

void write_bin_f32(const std::string& path, const float* data, size_t count) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

void write_bin_bf16_as_f32(const std::string& path, const bf16_t* data, size_t count) {
    std::vector<float> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = bf16_to_f32(data[i]);
    write_bin_f32(path, tmp.data(), count);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir;
    std::string prompt = "Explain Apple Silicon unified memory in two sentences.";
    std::string tokens_csv;
    std::string dump_dir;
    bool use_chat = false;
    int max_tokens = 64;
    int max_seq_len = 8192;
    int kv_tokens = 0;
    bool use_contiguous = false;
    bool shared_prefix = false;
    bool bench_suite = false;
    bool bench_fullpool = false;
    bool eval_ppl = false;
    int chunk = 512;
    PleMode ple_mode = PleMode::kMmap;
    int ways = 1;
    int mtp_k = 0;
    int prefill_len = 0;
    float temperature = 0.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", opt);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--tokens") tokens_csv = need("--tokens");
        else if (a == "--dump-dir") dump_dir = need("--dump-dir");
        else if (a == "--chat") use_chat = true;
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--max-seq-len") max_seq_len = std::atoi(need("--max-seq-len"));
        else if (a == "--kv-tokens") kv_tokens = std::atoi(need("--kv-tokens"));
        else if (a == "--contiguous") use_contiguous = true;
        else if (a == "--shared-prefix") shared_prefix = true;
        else if (a == "--bench-suite") bench_suite = true;
        else if (a == "--bench-fullpool") bench_fullpool = true;
        else if (a == "--eval-ppl") eval_ppl = true;
        else if (a == "--chunk") chunk = std::atoi(need("--chunk"));
        else if (a == "--ple-mode") {
            std::string m = need("--ple-mode");
            ple_mode = (m == "resident") ? PleMode::kResident : PleMode::kMmap;
        }
        else if (a == "--ways") ways = std::clamp(std::atoi(need("--ways")), 1, Qwen4Runner::kMaxMultiWays);
        else if (a == "--mtp") mtp_k = std::atoi(need("--mtp"));
        else if (a == "--prefill-len") prefill_len = std::atoi(need("--prefill-len"));
        else if (a == "--temp") temperature = std::strtof(need("--temp"), nullptr);
        else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::printf("[qwen4-metal] Device: %s\n", metal_device_name().c_str());
    size_t free_b = 0, tot_b = 0;
    if (metal_query_memory(free_b, tot_b)) {
        std::printf("[qwen4-metal] Unified GPU budget: %.2f GiB recommended max\n",
                    static_cast<double>(tot_b) / (1024.0 * 1024.0 * 1024.0));
    }

    std::string err;
    Qwen4Tokenizer tok;
    if (tokens_csv.empty() && prefill_len == 0) {
        double t0 = now_ms();
        if (!tok.load(model_dir, &err)) {
            std::fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[qwen4-metal] Tokenizer loaded (%d vocab) in %.1f ms\n", tok.vocab_size(), now_ms() - t0);
    }

    double t_load0 = now_ms();
    Qwen4Weights weights;
    if (!load_qwen4_weights(model_dir, ple_mode, mtp_k > 0, weights, &err)) {
        std::fprintf(stderr, "Weights load failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[qwen4-metal] Weights loaded in %.2f s | metal_resident=%.2f GiB | ple_mmap=%.2f GiB | mtp=%s\n",
                (now_ms() - t_load0) / 1000.0,
                static_cast<double>(weights.resident_metal_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(weights.mmap_ple_bytes) / (1024.0 * 1024.0 * 1024.0),
                weights.mtp.present ? "yes" : "no");

    Qwen4RunnerConfig rcfg;
    rcfg.max_prefill_chunk = chunk;
    rcfg.max_seq_len = std::max(max_seq_len, bench_fullpool ? 131072 : (prefill_len + max_tokens + 64));
    rcfg.enable_mtp = (mtp_k > 0);

    Qwen4Runner runner;
    if (!runner.init(weights, rcfg, &err)) {
        std::fprintf(stderr, "Runner init failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("[qwen4-metal] Runner scratch: %.1f MiB | chunk=%d | max_seq=%d\n",
                static_cast<double>(runner.scratch_bytes()) / (1024.0 * 1024.0),
                rcfg.max_prefill_chunk, rcfg.max_seq_len);

    // Prepare prompt tokens
    std::vector<int32_t> prompt_ids;
    if (!tokens_csv.empty()) {
        size_t pos = 0;
        while (pos < tokens_csv.size()) {
            size_t comma = tokens_csv.find(',', pos);
            std::string sub = (comma == std::string::npos) ? tokens_csv.substr(pos) : tokens_csv.substr(pos, comma - pos);
            if (!sub.empty()) prompt_ids.push_back(std::atoi(sub.c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else if (prefill_len > 0) {
        prompt_ids.resize(prefill_len);
        for (int i = 0; i < prefill_len; ++i) {
            prompt_ids[i] = 1000 + (i * 131) % 40000;
        }
    } else {
        prompt_ids = use_chat ? tok.encode_chat_prompt("You are a helpful assistant.", prompt, false)
                              : tok.encode(prompt, false);
    }
    std::printf("[qwen4-metal] Prompt tokens: %zu\n", prompt_ids.size());

    if (!dump_dir.empty()) {
        std::string cmd = "mkdir -p \"" + dump_dir + "\"";
        (void)std::system(cmd.c_str());
        runner.set_layer_tap([&](const std::string& tag, const bf16_t* ptr, size_t elems) {
            write_bin_bf16_as_f32(dump_dir + "/" + tag + ".f32", ptr, elems);
        });
    }

    SamplingParams sp;
    sp.temperature = temperature;

    Qwen4KvPool kv_pool;
    if (!use_contiguous) {
        const int auto_toks = bench_fullpool
            ? 500000
            : (bench_suite
                   ? 8192
                   : std::max(
                         4096,
                         ways * std::min(rcfg.max_seq_len, static_cast<int>(prompt_ids.size()) + max_tokens + 256)));
        const int pool_toks = (kv_tokens > 0) ? kv_tokens : auto_toks;
        if (!kv_pool.init(weights.cfg, pool_toks, &err)) {
            std::fprintf(stderr, "KV pool init failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[qwen4-metal] Paged BF16 KV pool: %d tokens (%d pages, %.3f GiB)\n",
                    kv_pool.capacity_tokens(), kv_pool.num_pages,
                    static_cast<double>(kv_pool.total_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    if (bench_fullpool) {
        std::printf("\n=== QWEN4-METAL 500K FULL-POOL LONG-CONTEXT MULTI-WAY BENCHMARK ===\n");
        const int n_steps = std::max(32, max_tokens);
        // Real 8K long-context prefill measurement first
        {
            Qwen4StreamState st;
            if (!st.init_paged(weights.cfg, &kv_pool, 131072, false, &err)) return 1;
            std::vector<int32_t> p512(512), p8192(8192);
            for (int i = 0; i < 512; ++i) p512[i] = 1000 + (i * 131) % 40000;
            for (int i = 0; i < 8192; ++i) p8192[i] = 1000 + (i * 131) % 40000;
            int32_t tok = 0;
            // Warmup slabs
            if (!runner.prefill(st, p512.data(), 512, true, &tok, nullptr, &err)) return 1;
            st.reset(weights.cfg);
            double t0 = now_ms();
            if (!runner.prefill(st, p8192.data(), 8192, true, &tok, nullptr, &err)) return 1;
            double dt8k = now_ms() - t0;
            std::printf("[FULLPOOL PREFILL-8192] %.2f ms => %.2f tok/s | used_pages=%d\n",
                        dt8k, 8192000.0 / dt8k, kv_pool.used_page_count());
            st.reset(weights.cfg);
        }

        // Full-pool 4-way x 124,800 (= 499,200 tokens) AND 8-way x 62,400 (= 499,200 tokens)!
        for (int W : {4, 8}) {
            const int target_ctx = (W == 4) ? 124800 : 62400;  // 499,200 total live tokens in 500K pool!
            std::vector<Qwen4StreamState> states(W);
            std::vector<int32_t> next_toks(W, 0);
            for (int w = 0; w < W; ++w) {
                if (!states[w].init_paged(weights.cfg, &kv_pool, 131072, false, &err)) {
                    std::fprintf(stderr, "fullpool stream %d init failed: %s\n", w, err.c_str());
                    return 1;
                }
                std::vector<int32_t> p = prompt_ids;
                p.push_back(1000 + w * 997);
                p.push_back(2000 + w * 571);
                if (!runner.prefill(states[w], p.data(), static_cast<int>(p.size()),
                                    true, &next_toks[w], nullptr, &err)) {
                    std::fprintf(stderr, "fullpool stream %d prefill failed: %s\n", w, err.c_str());
                    return 1;
                }
                // Allocate ALL remaining physical pages up to target_ctx so every stream occupies
                // its own distinct physical pages across the 500K BF16 pool (zero fake sharing)!
                if (!states[w].ensure_pages_for(target_ctx + n_steps + 16, &err)) {
                    std::fprintf(stderr, "fullpool stream %d ensure_pages(%d) failed: %s\n", w, target_ctx, err.c_str());
                    return 1;
                }
                states[w].seq_len = target_ctx;
                const int cb = target_ctx / weights.cfg.indexer_compress_ratio;
                std::fill(states[w].qsa_pooled_blocks.begin(), states[w].qsa_pooled_blocks.end(), cb);
            }
            const int live_toks = W * target_ctx;
            std::vector<PlainDecodeItem> items(W);
            for (int warm = 0; warm < 2; ++warm) {
                for (int w = 0; w < W; ++w) items[w] = PlainDecodeItem{&states[w], next_toks[w], sp, &next_toks[w]};
                if (!runner.decode_step_multi(items.data(), W, &err)) {
                    std::fprintf(stderr, "fullpool %d-way warmup failed: %s\n", W, err.c_str());
                    return 1;
                }
            }
            double t0 = now_ms();
            for (int s = 0; s < n_steps; ++s) {
                for (int w = 0; w < W; ++w) items[w] = PlainDecodeItem{&states[w], next_toks[w], sp, &next_toks[w]};
                if (!runner.decode_step_multi(items.data(), W, &err)) {
                    std::fprintf(stderr, "fullpool %d-way decode failed: %s\n", W, err.c_str());
                    return 1;
                }
            }
            double dt = now_ms() - t0;
            const int tot = W * n_steps;
            std::printf("[FULLPOOL %d-WAY x %d tok (total %d tok, %d/%d pages)] %d steps (%d tok) in %.1f ms => %.2f tok/s (%.2f tok/s/stream, %.2f ms/step)\n",
                        W, target_ctx, live_toks, kv_pool.used_page_count(), kv_pool.num_pages,
                        n_steps, tot, dt, (1000.0 * tot) / dt, (1000.0 * n_steps) / dt, dt / n_steps);
            for (int w = 0; w < W; ++w) states[w].reset(weights.cfg);
            if (kv_pool.used_page_count() != 0) {
                std::fprintf(stderr, "[ERROR] fullpool page leak: used_pages=%d\n", kv_pool.used_page_count());
                return 1;
            }
        }
        return 0;
    }

    if (bench_suite) {
        std::printf("\n=== QWEN4-METAL SINGLE-LOAD WARM BENCHMARK SUITE ===\n");
        const int n_steps = std::max(32, max_tokens);
        // 1. Warmup + Prefill 512 & 2048
        {
            Qwen4StreamState st;
            if (!st.init_paged(weights.cfg, &kv_pool, std::max(4096, rcfg.max_seq_len), false, &err)) {
                std::fprintf(stderr, "Suite state init failed: %s\n", err.c_str());
                return 1;
            }
            std::vector<int32_t> syn512(512), syn2048(2048);
            for (int i = 0; i < 512; ++i) syn512[i] = 1000 + (i * 131) % 40000;
            for (int i = 0; i < 2048; ++i) syn2048[i] = 1000 + (i * 131) % 40000;
            int32_t tok = 0;
            // Cold warmup (wires 19.58 GiB Metal slabs once)
            if (!runner.prefill(st, syn512.data(), 512, true, &tok, nullptr, &err)) return 1;
            st.reset(weights.cfg);

            double t0 = now_ms();
            if (!runner.prefill(st, syn512.data(), 512, true, &tok, nullptr, &err)) return 1;
            double dt512 = now_ms() - t0;
            std::printf("[SUITE PREFILL-512 ] %.2f ms => %.2f tok/s | first_tok=%d\n",
                        dt512, 512000.0 / dt512, tok);

            // 1-way warm decode (64 steps)
            int32_t cur = tok;
            for (int w = 0; w < 2; ++w) {
                if (!runner.decode_step(st, cur, sp, &cur, nullptr, &err)) return 1;
            }
            double td0 = now_ms();
            for (int s = 0; s < n_steps; ++s) {
                if (!runner.decode_step(st, cur, sp, &cur, nullptr, &err)) return 1;
            }
            double td1 = now_ms() - td0;
            std::printf("[SUITE 1-WAY DECODE] %d tok in %.2f ms => %.2f tok/s (%.2f ms/tok)\n",
                        n_steps, td1, (1000.0 * n_steps) / td1, td1 / n_steps);

            // Prefill 2048
            st.reset(weights.cfg);
            if (!runner.prefill(st, syn2048.data(), 2048, true, &tok, nullptr, &err)) return 1;
            st.reset(weights.cfg);
            double t20 = now_ms();
            if (!runner.prefill(st, syn2048.data(), 2048, true, &tok, nullptr, &err)) return 1;
            double dt2048 = now_ms() - t20;
            std::printf("[SUITE PREFILL-2048] %.2f ms => %.2f tok/s | first_tok=%d\n",
                        dt2048, 2048000.0 / dt2048, tok);
            st.reset(weights.cfg);
        }

        // 2. 4-way & 8-way shared-prefix AND diverse-prompt decode
        for (int W : {4, 8}) {
            for (int diverse = 0; diverse <= 1; ++diverse) {
                std::vector<Qwen4StreamState> states(W);
                std::vector<int32_t> next_toks(W, 0);
                for (int w = 0; w < W; ++w) {
                    if (!states[w].init_paged(weights.cfg, &kv_pool, 2048, false, &err)) return 1;
                    std::vector<int32_t> p = prompt_ids;
                    if (diverse) {
                        // Distinct prompt per stream so each stream routes to independent MoE experts!
                        p.push_back(1000 + w * 997);
                        p.push_back(2000 + w * 571);
                    }
                    if (!runner.prefill(states[w], p.data(), static_cast<int>(p.size()),
                                        true, &next_toks[w], nullptr, &err)) return 1;
                }
                std::vector<PlainDecodeItem> items(W);
                for (int warm = 0; warm < 2; ++warm) {
                    for (int w = 0; w < W; ++w) {
                        items[w] = PlainDecodeItem{&states[w], next_toks[w], sp, &next_toks[w]};
                    }
                    if (!runner.decode_step_multi(items.data(), W, &err)) return 1;
                }
                double t0 = now_ms();
                for (int s = 0; s < n_steps; ++s) {
                    for (int w = 0; w < W; ++w) {
                        items[w] = PlainDecodeItem{&states[w], next_toks[w], sp, &next_toks[w]};
                    }
                    if (!runner.decode_step_multi(items.data(), W, &err)) return 1;
                }
                double dt = now_ms() - t0;
                const int tot = W * n_steps;
                std::printf("[SUITE %d-WAY %-7s] %d steps (%d tok) in %.1f ms => %.2f tok/s (%.2f tok/s/stream)\n",
                            W, diverse ? "DIVERSE" : "IDENT", n_steps, tot, dt,
                            (1000.0 * tot) / dt, (1000.0 * n_steps) / dt);
            }
        }
        return 0;
    }

    // Multi-way benchmark mode
    if (ways > 1) {
        std::vector<Qwen4StreamState> states(ways);
        std::vector<int32_t> next_toks(ways, 0);
        if (!use_contiguous && shared_prefix && static_cast<int>(prompt_ids.size()) > Qwen4KvPool::kPageTokens) {
            Qwen4HybridPrefixCache pcache;
            pcache.init(&kv_pool, 8);
            const int aligned_len = ((static_cast<int>(prompt_ids.size()) - 1) / Qwen4KvPool::kPageTokens) * Qwen4KvPool::kPageTokens;
            const int tail_len = static_cast<int>(prompt_ids.size()) - aligned_len;

            if (!states[0].init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, false, &err)) {
                std::fprintf(stderr, "Stream 0 init_paged failed: %s\n", err.c_str());
                return 1;
            }
            double tp0 = now_ms();
            if (!runner.prefill(states[0], prompt_ids.data(), aligned_len,
                                tail_len == 0, tail_len == 0 ? &next_toks[0] : nullptr, nullptr, &err)) {
                std::fprintf(stderr, "Stream 0 prefix prefill failed: %s\n", err.c_str());
                return 1;
            }
            HybridPrefixEntry snap;
            if (!states[0].snapshot_prefix(weights.cfg, prompt_ids.data(), aligned_len, snap, &err)) {
                std::fprintf(stderr, "Snapshot prefix failed: %s\n", err.c_str());
                return 1;
            }
            pcache.insert(std::move(snap));
            if (tail_len > 0) {
                if (!runner.prefill(states[0], prompt_ids.data() + aligned_len, tail_len,
                                    true, &next_toks[0], nullptr, &err)) {
                    std::fprintf(stderr, "Stream 0 tail prefill failed: %s\n", err.c_str());
                    return 1;
                }
            }
            double t_fork0 = now_ms();
            for (int w = 1; w < ways; ++w) {
                if (!states[w].init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, false, &err)) {
                    std::fprintf(stderr, "Stream %d init_paged failed: %s\n", w, err.c_str());
                    return 1;
                }
                HybridPrefixEntry hit;
                int matched = pcache.lookup_longest(prompt_ids.data(), static_cast<int>(prompt_ids.size()), hit);
                if (matched != aligned_len) {
                    std::fprintf(stderr, "Stream %d prefix cache miss (matched=%d, want=%d)\n", w, matched, aligned_len);
                    return 1;
                }
                if (!states[w].restore_prefix(weights.cfg, hit, &err)) {
                    std::fprintf(stderr, "Stream %d restore_prefix failed: %s\n", w, err.c_str());
                    return 1;
                }
                if (tail_len > 0) {
                    if (!runner.prefill(states[w], prompt_ids.data() + aligned_len, tail_len,
                                        true, &next_toks[w], nullptr, &err)) {
                        std::fprintf(stderr, "Stream %d tail prefill failed: %s\n", w, err.c_str());
                        return 1;
                    }
                } else {
                    next_toks[w] = next_toks[0];
                }
            }
            double t_fork = now_ms() - t_fork0;
            std::printf("[SHARED-PREFIX] aligned=%d tail=%d | 1x prefill %.1f ms + %dx CoW fork %.2f ms (used_pages=%d)\n",
                        aligned_len, tail_len, t_fork0 - tp0, ways - 1, t_fork, kv_pool.used_page_count());
        } else {
            for (int w = 0; w < ways; ++w) {
                bool ok = use_contiguous
                    ? states[w].init(weights.cfg, rcfg.max_seq_len, false, &err)
                    : states[w].init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, false, &err);
                if (!ok) {
                    std::fprintf(stderr, "Stream %d init failed: %s\n", w, err.c_str());
                    return 1;
                }
                if (!runner.prefill(states[w], prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                    true, &next_toks[w], nullptr, &err)) {
                    std::fprintf(stderr, "Stream %d prefill failed: %s\n", w, err.c_str());
                    return 1;
                }
            }
        }
        // Warmup 2 steps
        std::vector<PlainDecodeItem> items(ways);
        for (int warm = 0; warm < 2; ++warm) {
            for (int w = 0; w < ways; ++w) {
                items[w].state = &states[w];
                items[w].token_id = next_toks[w];
                items[w].sp = sp;
                items[w].out_next_token = &next_toks[w];
            }
            if (!runner.decode_step_multi(items.data(), ways, &err)) {
                std::fprintf(stderr, "Multi decode warmup failed: %s\n", err.c_str());
                return 1;
            }
        }
        double t0 = now_ms();
        for (int step = 0; step < max_tokens; ++step) {
            for (int w = 0; w < ways; ++w) {
                items[w].state = &states[w];
                items[w].token_id = next_toks[w];
                items[w].sp = sp;
                items[w].out_next_token = &next_toks[w];
            }
            if (!runner.decode_step_multi(items.data(), ways, &err)) {
                std::fprintf(stderr, "Multi decode failed at step %d: %s\n", step, err.c_str());
                return 1;
            }
        }
        double dt = now_ms() - t0;
        const int tot_toks = ways * max_tokens;
        std::printf("[BENCH %d-way] %d steps (%d tok) in %.1f ms => %.2f tok/s aggregate (%.2f tok/s/stream) | last_tok0=%d\n",
                    ways, max_tokens, tot_toks, dt,
                    (1000.0 * tot_toks) / dt, (1000.0 * max_tokens) / dt, next_toks[0]);
        bool all_same = true;
        for (int w = 1; w < ways; ++w) {
            if (next_toks[w] != next_toks[0]) all_same = false;
        }
        std::printf("[BENCH %d-way] cross-stream greedy consistency: %s\n", ways, all_same ? "EXACT MATCH" : "DIVERGED");
        return 0;
    }

    // 1-way prefill + decode / MTP
    Qwen4StreamState state;
    {
        bool ok = use_contiguous
            ? state.init(weights.cfg, rcfg.max_seq_len, mtp_k > 0, &err)
            : state.init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, mtp_k > 0, &err);
        if (!ok) {
            std::fprintf(stderr, "Stream state init failed: %s\n", err.c_str());
            return 1;
        }
    }

    if (eval_ppl) {
        if (prompt_ids.size() < 2) {
            std::fprintf(stderr, "--eval-ppl requires >= 2 prompt tokens\n");
            return 1;
        }
        std::ofstream lofs;
        if (!dump_dir.empty()) {
            lofs.open(dump_dir + "/seq_logits.f32", std::ios::binary);
        }
        double nll_sum = 0.0;
        int n_eval = static_cast<int>(prompt_ids.size()) - 1;
        int top1_hits = 0;
        std::vector<float> logits;
        int32_t pred = 0;
        for (int i = 0; i < n_eval; ++i) {
            if (!runner.decode_step(state, prompt_ids[i], sp, &pred, &logits, &err)) {
                std::fprintf(stderr, "eval-ppl failed at pos %d: %s\n", i, err.c_str());
                return 1;
            }
            if (lofs.is_open()) {
                lofs.write(reinterpret_cast<const char*>(logits.data()),
                           static_cast<std::streamsize>(logits.size() * sizeof(float)));
            }
            const int32_t target = prompt_ids[i + 1];
            if (pred == target) ++top1_hits;
            float max_l = logits[0];
            for (float v : logits) if (v > max_l) max_l = v;
            double sum_exp = 0.0;
            for (float v : logits) sum_exp += std::exp(static_cast<double>(v - max_l));
            const double logp = static_cast<double>(logits[target] - max_l) - std::log(sum_exp);
            nll_sum -= logp;
        }
        const double mean_nll = nll_sum / n_eval;
        const double ppl = std::exp(mean_nll);
        std::printf("[PPL] tokens=%d mean_nll=%.6f ppl=%.4f top1_acc=%.2f%%\n",
                    n_eval, mean_nll, ppl, 100.0 * static_cast<double>(top1_hits) / n_eval);
        return 0;
    }

    int32_t next_tok = 0;
    std::vector<float> first_logits;
    if (prefill_len > 0) {
        // Warmup run to wire Metal weight buffers & measure warm prefill speed cleanly
        double tw0 = now_ms();
        if (!runner.prefill(state, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                            true, &next_tok, nullptr, &err)) {
            std::fprintf(stderr, "Prefill warmup failed: %s\n", err.c_str());
            return 1;
        }
        double tw_ms = now_ms() - tw0;
        std::printf("[PREFILL-COLD] %zu tokens in %.2f ms (%.2f tok/s) | first_tok=%d\n",
                    prompt_ids.size(), tw_ms, (1000.0 * prompt_ids.size()) / tw_ms, next_tok);
        state.reset(weights.cfg);
    }
    double tp0 = now_ms();
    if (!runner.prefill(state, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                        true, &next_tok, !dump_dir.empty() ? &first_logits : nullptr, &err, &sp)) {
        std::fprintf(stderr, "Prefill failed: %s\n", err.c_str());
        return 1;
    }
    double tp_ms = now_ms() - tp0;
    std::printf("[PREFILL] %zu tokens in %.2f ms (%.2f tok/s) | first_tok=%d\n",
                prompt_ids.size(), tp_ms, (1000.0 * prompt_ids.size()) / tp_ms, next_tok);

    if (!dump_dir.empty()) {
        write_bin_f32(dump_dir + "/prefill_logits.f32", first_logits.data(), first_logits.size());
        // Disable tap for subsequent decode tokens unless needed
        runner.set_layer_tap(nullptr);
    }

    if (max_tokens <= 0) return 0;

    std::vector<int32_t> generated;
    generated.push_back(next_tok);
    double td0 = now_ms();
    int mtp_rounds = 0;
    int mtp_accepted_total = 0;

    while (static_cast<int>(generated.size()) < max_tokens) {
        if (next_tok == weights.cfg.eos_token_id || next_tok == weights.cfg.im_end_token_id) {
            break;
        }
        if (mtp_k > 0) {
            std::vector<int32_t> emitted;
            if (!runner.mtp_decode_step(state, next_tok, mtp_k, sp, emitted, &err)) {
                std::fprintf(stderr, "MTP decode failed: %s\n", err.c_str());
                return 1;
            }
            ++mtp_rounds;
            mtp_accepted_total += static_cast<int>(emitted.size()) - 1;
            for (int32_t t : emitted) {
                generated.push_back(t);
                next_tok = t;
                if (t == weights.cfg.eos_token_id || t == weights.cfg.im_end_token_id ||
                    static_cast<int>(generated.size()) >= max_tokens) {
                    break;
                }
            }
        } else {
            int32_t out_t = 0;
            if (!runner.decode_step(state, next_tok, sp, &out_t, nullptr, &err)) {
                std::fprintf(stderr, "Decode failed: %s\n", err.c_str());
                return 1;
            }
            generated.push_back(out_t);
            next_tok = out_t;
        }
    }
    double td_ms = now_ms() - td0;
    const int n_dec = static_cast<int>(generated.size()) - 1;
    std::printf("[DECODE] %d tokens in %.2f ms (%.2f tok/s)",
                n_dec, td_ms, n_dec > 0 ? (1000.0 * n_dec) / td_ms : 0.0);
    if (mtp_rounds > 0) {
        std::printf(" | mtp_k=%d rounds=%d avg_emit=%.2f tok/round accept=%.1f%%",
                    mtp_k, mtp_rounds, static_cast<double>(n_dec) / mtp_rounds,
                    100.0 * static_cast<double>(mtp_accepted_total) / (mtp_rounds * mtp_k));
    }
    std::printf("\n");

    std::printf("[TOKEN_IDS]");
    for (size_t i = 0; i < std::min<size_t>(generated.size(), 32); ++i) {
        std::printf(" %d", generated[i]);
    }
    std::printf("\n");

    if (tok.vocab_size() > 0) {
        std::printf("[OUTPUT]\n%s\n", tok.decode(generated, false).c_str());
    }
    return 0;
}
