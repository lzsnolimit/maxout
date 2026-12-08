#include "cache/metal_backend.hpp"
#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "core/qwen4_hlo_config.hpp"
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
        "  --prompt-file <path>  Load input prompt text from file\n"
        "  --bench-spec          Single-load 1-way speculative parity + speed suite (coding, agent, prose, long-ctx)\n"
        "  --chat                Wrap prompt with Qwen4 chat template\n"
        "  --tokens <csv>        Explicit comma-separated token IDs (bypass tokenizer)\n"
        "  --max-tokens <N>      Max decode tokens (default: 64)\n"
        "  --max-seq-len <N>     Max sequence length per stream (default: 8192)\n"
        "  --kv-tokens <N>       Paged KV pool capacity in tokens (0=auto, default: auto)\n"
        "  --kv-quant <bf16|q8>  Paged KV cache format (default: bf16)\n"
        "  --contiguous          Use legacy contiguous KV buffers instead of paged pool\n"
        "  --chunk <N>           Prefill chunk size (default: 512)\n"
        "  --ple-mode <mode>     mmap (default) or resident\n"
        "  --ways <W>            Multi-way plain decode benchmark (1..8, default: 1)\n"
        "  --shared-prefix       Multi-way: prefill once and fork CoW prefix pages across all ways\n"
        "  --bench-suite         Load once and run warm 1/4/8-way decode + 512/2048 prefill suite\n"
        "  --bench-fullpool      Allocate real 500K KV pool and bench 4x125K & 8x62.5K full-pool decode\n"
        "  --bench-hlo           Run HLO 500K Q8 large-context (64K) prefill + 4-way/6-way decode + profiler\n"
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
    std::string prompt_file;
    std::string tokens_csv;
    std::string dump_dir;
    bool use_chat = false;
    bool bench_spec = false;
    bool bench_spec_multi = false;
    int max_tokens = 64;
    int max_seq_len = 8192;
    int kv_tokens = 0;
    KvQuantMode kv_quant = KvQuantMode::kBf16;
    bool use_contiguous = false;
    bool shared_prefix = false;
    bool bench_suite = false;
    bool bench_fullpool = false;
    bool bench_hlo = false;
    bool bench_hlo_300k = false;
    bool eval_ppl = false;
    int chunk = 512;
    bool chunk_explicit = false;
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
        else if (a == "--prompt-file") prompt_file = need("--prompt-file");
        else if (a == "--bench-spec") bench_spec = true;
        else if (a == "--bench-spec-multi") bench_spec_multi = true;
        else if (a == "--tokens") tokens_csv = need("--tokens");
        else if (a == "--dump-dir") dump_dir = need("--dump-dir");
        else if (a == "--chat") use_chat = true;
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens"));
        else if (a == "--max-seq-len") max_seq_len = std::atoi(need("--max-seq-len"));
        else if (a == "--kv-tokens") kv_tokens = std::atoi(need("--kv-tokens"));
        else if (a == "--kv-quant") {
            std::string qm = need("--kv-quant");
            kv_quant = (qm == "q8" || qm == "Q8") ? KvQuantMode::kQ8 : KvQuantMode::kBf16;
        }
        else if (a == "--contiguous") use_contiguous = true;
        else if (a == "--shared-prefix") shared_prefix = true;
        else if (a == "--bench-suite") bench_suite = true;
        else if (a == "--bench-fullpool") bench_fullpool = true;
        else if (a == "--bench-hlo") bench_hlo = true;
        else if (a == "--bench-hlo-300k") bench_hlo_300k = true;
        else if (a == "--eval-ppl") eval_ppl = true;
        else if (a == "--chunk") { chunk = std::atoi(need("--chunk")); chunk_explicit = true; }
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

    if (!prompt_file.empty()) {
        std::ifstream ifs(prompt_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open --prompt-file: %s\n", prompt_file.c_str());
            return 1;
        }
        prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }
    if ((bench_spec || bench_spec_multi) && mtp_k <= 0) mtp_k = 2;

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

    if (!chunk_explicit && HloConfig::get().use_p5_chunk_1024 && tot_b >= (32ULL << 30)) {
        chunk = 1024;
    }
    Qwen4RunnerConfig rcfg;
    rcfg.max_prefill_chunk = chunk;
    rcfg.max_seq_len = std::max(max_seq_len,
                                bench_hlo_300k ? 327680
                                               : ((bench_fullpool || bench_hlo) ? 131072 : (prefill_len + max_tokens + 64)));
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
        const int auto_toks = (bench_fullpool || bench_hlo || bench_hlo_300k)
            ? 500000
            : (bench_suite
                   ? 8192
                   : std::max(
                         4096,
                         ways * std::min(rcfg.max_seq_len, static_cast<int>(prompt_ids.size()) + max_tokens + 256)));
        const int pool_toks = (kv_tokens > 0) ? kv_tokens : auto_toks;
        if ((bench_hlo || bench_hlo_300k) && kv_quant == KvQuantMode::kBf16) kv_quant = KvQuantMode::kQ8;
        if (!kv_pool.init(weights.cfg, pool_toks, kv_quant, &err)) {
            std::fprintf(stderr, "KV pool init failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[qwen4-metal] Paged %s KV pool: %d tokens (%d pages, %.3f GiB)\n",
                    kv_pool.quant_name(), kv_pool.capacity_tokens(), kv_pool.num_pages,
                    static_cast<double>(kv_pool.total_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    if (bench_spec) {
        std::printf("\n=== QWEN4-METAL SPECULATIVE DECODE PARITY & SPEED SUITE (mtp_k=%d) ===\n", mtp_k);
        const int gen_n = std::max(64, max_tokens);
        struct SpecCase {
            const char* name;
            std::string prompt_text;
        };
        std::vector<SpecCase> cases;
        // 1. Coding / refactoring prompt (high real-world suffix + MTP synergy)
        cases.push_back({"coding_refactor",
            "Refactor the following C++ function to add bounds checks and keep the exact same struct layout and helper names:\n"
            "```cpp\n"
            "struct PacketHeader {\n"
            "    uint32_t magic;\n"
            "    uint32_t payload_len;\n"
            "    uint32_t sequence_id;\n"
            "    uint32_t checksum;\n"
            "};\n"
            "bool parse_packet_header(const uint8_t* data, size_t size, PacketHeader& out) {\n"
            "    out.magic = read_u32_le(data + 0);\n"
            "    out.payload_len = read_u32_le(data + 4);\n"
            "    out.sequence_id = read_u32_le(data + 8);\n"
            "    out.checksum = read_u32_le(data + 12);\n"
            "    return out.magic == 0x51573430u;\n"
            "}\n"
            "```\n"
            "Return the updated C++ implementation with comments and a brief unit test."});
        // 2. Agent JSON / structured extraction from tool output
        cases.push_back({"agent_json_edit",
            "Given this build configuration JSON, update timeout_ms to 30000 and add \"retry_count\": 3 while preserving all other fields verbatim:\n"
            "{\"service\":\"qwen4-metal-server\",\"host\":\"127.0.0.1\",\"port\":18090,\"kv_quant\":\"q8\","
            "\"kv_tokens\":500000,\"max_active\":8,\"chunk\":512,\"prefill_interleave_chunk\":256,"
            "\"decode_steps_per_chunk\":4,\"mtp_draft\":2,\"timeout_ms\":10000,\"prefix_cache_entries\":64}\n"
            "Output the updated JSON object first, then summarize the two changed fields."});
        // 3. Realistic multi-function C++ class edit (code editing agent workload)
        cases.push_back({"code_class_edit",
            "Update `RateLimiter::allow()` in the following C++ header to support a configurable `burst_multiplier` "
            "(default 2.0) while preserving all existing struct fields, comments, method signatures, and formatting verbatim:\n"
            "```cpp\n"
            "#pragma once\n"
            "#include <algorithm>\n"
            "#include <cstdint>\n"
            "\n"
            "namespace net {\n"
            "\n"
            "struct RateLimitConfig {\n"
            "    double tokens_per_second = 100.0;\n"
            "    double max_tokens = 200.0;\n"
            "    uint64_t min_interval_us = 1000;\n"
            "    bool strict_monotonic = true;\n"
            "};\n"
            "\n"
            "class RateLimiter {\n"
            "public:\n"
            "    explicit RateLimiter(const RateLimitConfig& cfg)\n"
            "        : cfg_(cfg), available_(cfg.max_tokens), last_refill_us_(0) {}\n"
            "\n"
            "    void reset(uint64_t now_us) {\n"
            "        available_ = cfg_.max_tokens;\n"
            "        last_refill_us_ = now_us;\n"
            "    }\n"
            "\n"
            "    bool allow(uint64_t now_us, double cost = 1.0) {\n"
            "        if (last_refill_us_ == 0) {\n"
            "            last_refill_us_ = now_us;\n"
            "        } else if (now_us > last_refill_us_) {\n"
            "            const double dt_sec = static_cast<double>(now_us - last_refill_us_) * 1e-6;\n"
            "            available_ = std::min(cfg_.max_tokens, available_ + dt_sec * cfg_.tokens_per_second);\n"
            "            last_refill_us_ = now_us;\n"
            "        }\n"
            "        if (available_ < cost) return false;\n"
            "        available_ -= cost;\n"
            "        return true;\n"
            "    }\n"
            "\n"
            "    double available() const { return available_; }\n"
            "\n"
            "private:\n"
            "    RateLimitConfig cfg_;\n"
            "    double available_;\n"
            "    uint64_t last_refill_us_;\n"
            "};\n"
            "\n"
            "}  // namespace net\n"
            "```\n"
            "Output the complete updated header in a single ```cpp block."});
        // 4. Pure novel prose (zero/low prompt repetition -> stresses pure MTP speed!)
        cases.push_back({"novel_prose",
            "Explain how unified memory architecture on Apple Silicon differs from discrete PCIe GPUs for mixture-of-experts LLM inference, covering bandwidth, KV cache capacity, and speculative decoding."});

        // Warmup once
        {
            Qwen4StreamState wst;
            if (!wst.init_paged(weights.cfg, &kv_pool, 8192, true, &err)) return 1;
            auto wids = tok.encode_chat_prompt("You are a helpful assistant.", "Hello", false);
            int32_t wtok = 0;
            if (!runner.prefill(wst, wids.data(), static_cast<int>(wids.size()), true, &wtok, nullptr, &err)) return 1;
            std::vector<int32_t> em;
            if (!runner.mtp_decode_step(wst, wtok, mtp_k, sp, em, &err)) return 1;
            wst.reset(weights.cfg);
        }

        int parity_failures = 0;
        for (const auto& sc : cases) {
            auto pids = tok.encode_chat_prompt("You are a helpful assistant.", sc.prompt_text, false);
            // A. Plain reference decode (--mtp 0)
            std::vector<int32_t> ref_toks;
            double ref_ms = 0.0;
            {
                Qwen4StreamState st;
                if (!st.init_paged(weights.cfg, &kv_pool, 8192, false, &err)) return 1;
                int32_t cur = 0;
                if (!runner.prefill(st, pids.data(), static_cast<int>(pids.size()), true, &cur, nullptr, &err)) return 1;
                ref_toks.push_back(cur);
                double t0 = now_ms();
                while (static_cast<int>(ref_toks.size()) < gen_n) {
                    if (cur == weights.cfg.eos_token_id || cur == weights.cfg.im_end_token_id) break;
                    if (!runner.decode_step(st, cur, sp, &cur, nullptr, &err)) return 1;
                    ref_toks.push_back(cur);
                }
                ref_ms = now_ms() - t0;
                st.reset(weights.cfg);
            }
            // B. Speculative decode (Hybrid Suffix + Active-Chunk MTP)
            std::vector<int32_t> spec_toks;
            double spec_ms = 0.0;
            int rounds = 0;
            HloCounters::get().reset();
            {
                Qwen4StreamState st;
                if (!st.init_paged(weights.cfg, &kv_pool, 8192, true, &err)) return 1;
                int32_t cur = 0;
                if (!runner.prefill(st, pids.data(), static_cast<int>(pids.size()), true, &cur, nullptr, &err)) return 1;
                spec_toks.push_back(cur);
                double t0 = now_ms();
                while (static_cast<int>(spec_toks.size()) < gen_n) {
                    if (cur == weights.cfg.eos_token_id || cur == weights.cfg.im_end_token_id) break;
                    std::vector<int32_t> em;
                    const int rem = gen_n - static_cast<int>(spec_toks.size());
                    if (!runner.mtp_decode_step(st, cur, mtp_k, sp, em, &err, nullptr, rem)) return 1;
                    ++rounds;
                    for (int32_t t : em) {
                        spec_toks.push_back(t);
                        cur = t;
                        if (t == weights.cfg.eos_token_id || t == weights.cfg.im_end_token_id ||
                            static_cast<int>(spec_toks.size()) >= gen_n) {
                            break;
                        }
                    }
                }
                spec_ms = now_ms() - t0;
                st.reset(weights.cfg);
            }
            int first_diff = -1;
            const size_t min_n = std::min(ref_toks.size(), spec_toks.size());
            for (size_t i = 0; i < min_n; ++i) {
                if (ref_toks[i] != spec_toks[i]) { first_diff = static_cast<int>(i); break; }
            }
            if (first_diff < 0 && ref_toks.size() != spec_toks.size()) first_diff = static_cast<int>(min_n);
            const bool exact = (first_diff < 0);
            if (!exact) ++parity_failures;
            const int n_ref = std::max(1, static_cast<int>(ref_toks.size()) - 1);
            const int n_spec = std::max(1, static_cast<int>(spec_toks.size()) - 1);
            const double ref_tps = 1000.0 * n_ref / std::max(0.001, ref_ms);
            const double spec_tps = 1000.0 * n_spec / std::max(0.001, spec_ms);
            std::printf("[SPEC %-16s] prompt=%4zu gen=%3d | plain=%6.2f tok/s | spec=%6.2f tok/s (%.2fx) | "
                        "rounds=%2d avg_emit=%.2f | parity=%s (first_diff=%d)\n",
                        sc.name, pids.size(), n_spec, ref_tps, spec_tps, spec_tps / ref_tps,
                        rounds, rounds > 0 ? static_cast<double>(n_spec) / rounds : 0.0,
                        exact ? "EXACT" : "DIFF", first_diff);
            if (!exact && first_diff >= 0 &&
                static_cast<size_t>(first_diff) < ref_toks.size() &&
                static_cast<size_t>(first_diff) < spec_toks.size()) {
                std::printf("  [DIFF-DETAIL] idx=%d ref=%d(%s) spec=%d(%s)\n",
                            first_diff,
                            ref_toks[static_cast<size_t>(first_diff)],
                            tok.decode_token(ref_toks[static_cast<size_t>(first_diff)]).c_str(),
                            spec_toks[static_cast<size_t>(first_diff)],
                            tok.decode_token(spec_toks[static_cast<size_t>(first_diff)]).c_str());
            }
            HloCounters::get().dump(stdout);
        }
        return parity_failures == 0 ? 0 : 2;
    }

    if (bench_spec_multi) {
        const int W = 4;
        const int gen_n = std::max(64, max_tokens);
        std::printf("\n=== QWEN4-METAL MULTI-WAY SPECULATIVE BENCHMARK (W=%d | max_tokens=%d/stream) ===\n", W, gen_n);
        const char* multi_prompts[4] = {
            "Update the following C++ header to add a `const std::string& name() const` getter to `RateLimiter` and add a `double burst_ratio` field to `RateLimitConfig`, keeping all existing methods unchanged:\n```cpp\n#pragma once\n#include <algorithm>\n#include <cstdint>\n#include <string>\nnamespace net {\nstruct RateLimitConfig {\n    double tokens_per_second = 100.0;\n    double max_tokens = 200.0;\n    bool allow_burst = true;\n};\nclass RateLimiter {\npublic:\n    explicit RateLimiter(const RateLimitConfig& cfg) : cfg_(cfg), available_(cfg.max_tokens), last_refill_us_(0) {}\n    void reset(uint64_t now_us) { available_ = cfg_.max_tokens; last_refill_us_ = now_us; }\n    bool allow(uint64_t now_us, double cost = 1.0) {\n        if (last_refill_us_ == 0) last_refill_us_ = now_us;\n        else if (now_us > last_refill_us_) {\n            const double dt_sec = static_cast<double>(now_us - last_refill_us_) * 1e-6;\n            available_ = std::min(cfg_.max_tokens, available_ + dt_sec * cfg_.tokens_per_second);\n            last_refill_us_ = now_us;\n        }\n        if (available_ < cost) return false;\n        available_ -= cost;\n        return true;\n    }\n    double available() const { return available_; }\nprivate:\n    RateLimitConfig cfg_;\n    double available_;\n    uint64_t last_refill_us_;\n};\n} // namespace net\n```\nOutput the complete updated header in a single ```cpp block.",
            "Update the JSON config below by setting `\"retries\"` to 5 and adding `\"timeout_ms\": 15000` inside `\"http\"`, keeping all other fields identical:\n```json\n{\n  \"service\": \"qwen4-metal-server\",\n  \"version\": \"2.4.1\",\n  \"http\": {\n    \"host\": \"127.0.0.1\",\n    \"port\": 8080,\n    \"retries\": 2,\n    \"keep_alive\": true,\n    \"max_body_bytes\": 10485760\n  },\n  \"scheduler\": {\n    \"max_ways\": 6,\n    \"kv_quant\": \"q8\",\n    \"enable_mtp\": true,\n    \"prefix_cache_slots\": 16\n  }\n}\n```\nOutput ONLY the updated JSON block.",
            "Refactor the following C++ function to rename `buf` to `buffer` and add a bounds check for `offset + len > cap`, keeping all other logic identical:\n```cpp\n#include <cstddef>\n#include <cstdint>\n#include <cstring>\nstruct RingBuffer {\n    uint8_t* buf;\n    size_t cap;\n    size_t head;\n    size_t tail;\n    bool write_block(size_t offset, const uint8_t* src, size_t len) {\n        if (!buf || !src || len == 0) return false;\n        std::memcpy(buf + offset, src, len);\n        tail = (offset + len) % cap;\n        return true;\n    }\n};\n```\nOutput the complete refactored struct in a ```cpp block.",
            "Update the following C++ struct to add a `uint64_t max_entries = 1024;` field and a `void clear()` method, keeping all existing methods unchanged:\n```cpp\n#pragma once\n#include <cstdint>\n#include <vector>\nnamespace cache {\nstruct LruConfig {\n    uint64_t ttl_ms = 60000;\n    bool enable_stats = true;\n};\nclass LruCache {\npublic:\n    explicit LruCache(const LruConfig& cfg) : cfg_(cfg), hits_(0), misses_(0) {}\n    uint64_t hits() const { return hits_; }\n    uint64_t misses() const { return misses_; }\nprivate:\n    LruConfig cfg_;\n    uint64_t hits_;\n    uint64_t misses_;\n};\n} // namespace cache\n```\nOutput the complete updated header in a single ```cpp block."
        };
        std::vector<std::vector<int32_t>> pids(W);
        for (int s = 0; s < W; ++s) {
            pids[s] = tok.encode_chat_prompt("You are a helpful assistant.", multi_prompts[s], false);
        }

        // A. Plain W=4 baseline
        std::vector<std::vector<int32_t>> ref_toks(W);
        double plain_ms = 0.0;
        {
            std::vector<Qwen4StreamState> states(W);
            std::vector<int32_t> cur(W, 0);
            for (int s = 0; s < W; ++s) {
                if (!states[s].init_paged(weights.cfg, &kv_pool, 8192, false, &err)) return 1;
                if (!runner.prefill(states[s], pids[s].data(), static_cast<int>(pids[s].size()), true, &cur[s], nullptr, &err)) return 1;
                ref_toks[s].push_back(cur[s]);
            }
            std::vector<PlainDecodeItem> pitems(W);
            double t0 = now_ms();
            for (int step = 1; step < gen_n; ++step) {
                for (int s = 0; s < W; ++s) pitems[s] = PlainDecodeItem{&states[s], cur[s], sp, &cur[s]};
                if (!runner.decode_step_multi(pitems.data(), W, &err)) return 1;
                for (int s = 0; s < W; ++s) ref_toks[s].push_back(cur[s]);
            }
            plain_ms = now_ms() - t0;
            for (int s = 0; s < W; ++s) states[s].reset(weights.cfg);
        }

        // B. Multi-Way Hybrid Suffix-K + MTP W=4
        std::vector<std::vector<int32_t>> spec_toks(W);
        double spec_ms = 0.0;
        int rounds = 0;
        int tot_spec_gen = 0;
        HloCounters::get().reset();
        {
            std::vector<Qwen4StreamState> states(W);
            std::vector<int32_t> cur(W, 0);
            for (int s = 0; s < W; ++s) {
                if (!states[s].init_paged(weights.cfg, &kv_pool, 8192, true, &err)) return 1;
                if (!runner.prefill(states[s], pids[s].data(), static_cast<int>(pids[s].size()), true, &cur[s], nullptr, &err)) return 1;
                spec_toks[s].push_back(cur[s]);
            }
            std::vector<std::vector<int32_t>> emitted(W);
            std::vector<MultiMtpDecodeItem> mitems(W);
            double t0 = now_ms();
            while (true) {
                bool all_done = true;
                for (int s = 0; s < W; ++s) {
                    if (static_cast<int>(spec_toks[s].size()) < gen_n) all_done = false;
                }
                if (all_done) break;
                for (int s = 0; s < W; ++s) {
                    emitted[s].clear();
                    mitems[s] = MultiMtpDecodeItem{&states[s], cur[s], sp, &emitted[s], nullptr};
                }
                if (!runner.mtp_decode_step_multi(mitems.data(), W, &err)) return 1;
                ++rounds;
                for (int s = 0; s < W; ++s) {
                    for (int32_t t : emitted[s]) {
                        cur[s] = t;
                        if (static_cast<int>(spec_toks[s].size()) < gen_n) {
                            spec_toks[s].push_back(t);
                            ++tot_spec_gen;
                        }
                    }
                }
            }
            spec_ms = now_ms() - t0;
            for (int s = 0; s < W; ++s) states[s].reset(weights.cfg);
        }

        const int tot_plain_gen = W * (gen_n - 1);
        const double plain_tps = 1000.0 * tot_plain_gen / std::max(0.001, plain_ms);
        const double spec_tps = 1000.0 * tot_spec_gen / std::max(0.001, spec_ms);
        int exact_streams = 0;
        for (int s = 0; s < W; ++s) {
            if (ref_toks[s] == spec_toks[s]) ++exact_streams;
        }
        std::printf("[SPEC-MULTI W=%d] plain=%.2f tok/s (%.2f/stream) | spec=%.2f tok/s (%.2f/stream, %.2fx) | "
                    "rounds=%d avg_emit=%.2f/stream | exact=%d/%d\n",
                    W, plain_tps, plain_tps / W, spec_tps, spec_tps / W, spec_tps / plain_tps,
                    rounds, rounds > 0 ? static_cast<double>(tot_spec_gen) / (rounds * W) : 0.0,
                    exact_streams, W);
        HloCounters::get().dump(stdout);
        return 0;
    }

    if (bench_hlo) {
        std::printf("\n=== QWEN4-METAL HLO BENCHMARK (500K %s POOL | 64K PREFILL + 4-WAY & 6-WAY DECODE) ===\n",
                    kv_pool.quant_name());
        // Print exact weight geometry & byte footprints for Step 4 floor math
        auto ql_bytes = [](const QuantLinear& q) -> size_t {
            if (!q.valid()) return 0;
            const size_t rows = static_cast<size_t>(q.N);
            if (q.bits == 0) return rows * static_cast<size_t>(q.K) * sizeof(bf16_t);
            return rows * (static_cast<size_t>(q.packed_k_u32) * 4ULL + static_cast<size_t>(q.groups_per_row) * 4ULL);
        };
        auto pr_ql = [&](const char* name, const QuantLinear& q, int mult) {
            if (!q.valid()) return;
            std::printf("[WEIGHT] %-20s : bits=%d gs=%d N=%6d K=%5d x%2d | single=%.2f MB | total=%.2f MB\n",
                        name, q.bits, q.group_size, q.N, q.K, mult,
                        static_cast<double>(ql_bytes(q)) / 1e6,
                        static_cast<double>(ql_bytes(q)) * mult / 1e6);
        };
        pr_ql("hc_down_inj", weights.layers[0].attn_hc.down_and_inject, 80);
        pr_ql("hc_mix_up", weights.layers[0].attn_hc.mix_up, 81);
        pr_ql("gdn_in_proj_all", weights.layers[0].gdn.in_proj_all, 30);
        pr_ql("gdn_out_proj", weights.layers[0].gdn.out_proj, 30);
        const int first_qsa = [&]() { for (int i = 0; i < weights.cfg.num_hidden_layers; ++i) if (!weights.layers[i].is_linear) return i; return 3; }();
        pr_ql("qsa_qkv_idx_proj", weights.layers[first_qsa].qsa.qkv_idx_proj, 10);
        pr_ql("qsa_o_proj", weights.layers[first_qsa].qsa.o_proj, 10);
        pr_ql("moe_gate", weights.layers[0].moe.gate, 40);
        pr_ql("moe_shared_gu", weights.layers[0].moe.shared_gate_up, 40);
        pr_ql("moe_shared_down", weights.layers[0].moe.shared_down_proj, 40);
        pr_ql("moe_switch_gate", weights.layers[0].moe.switch_gate, 40);
        pr_ql("moe_switch_up", weights.layers[0].moe.switch_up, 40);
        pr_ql("moe_switch_down", weights.layers[0].moe.switch_down, 40);
        pr_ql("lm_head", weights.lm_head, 1);

        const bool do_prof = (std::getenv("QWEN4_HLO_NOPROF") == nullptr || std::atoi(std::getenv("QWEN4_HLO_NOPROF")) == 0);
        const bool quick_prof = (std::getenv("QWEN4_HLO_QUICK_PROF") != nullptr && std::atoi(std::getenv("QWEN4_HLO_QUICK_PROF")) != 0);
        const int n_ctx = quick_prof ? 4096 : 65536;
        const int pf_chunk = (rcfg.max_prefill_chunk >= 2048 && (n_ctx % 2048 == 0))
                                 ? 2048
                                 : ((rcfg.max_prefill_chunk >= 1024 && (n_ctx % 1024 == 0)) ? 1024 : 512);
        const int n_chunks = n_ctx / pf_chunk;
        std::vector<int32_t> long_prompt(static_cast<size_t>(std::max(n_ctx, 65536)) + 4096);
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = 1000 + static_cast<int32_t>((i * 131 + 17) % 40000);
        }

        // 0. Warmup 1 chunk to compile pipelines & wire slabs
        {
            Qwen4StreamState warm_st;
            if (!warm_st.init_paged(weights.cfg, &kv_pool, 131072, mtp_k > 0, &err)) return 1;
            int32_t tok = 0;
            if (!runner.prefill(warm_st, long_prompt.data(), pf_chunk, true, &tok, nullptr, &err)) return 1;
            for (int w = 0; w < 2; ++w) {
                if (!runner.decode_step(warm_st, tok, sp, &tok, nullptr, &err)) return 1;
            }
            warm_st.reset(weights.cfg);
        }

        // 1. Real cold prefill 0K -> 64K on Stream 0
        std::vector<Qwen4StreamState> states(6);
        for (int w = 0; w < 6; ++w) {
            if (!states[w].init_paged(weights.cfg, &kv_pool, 131072, runner.mtp_enabled(), &err)) {
                std::fprintf(stderr, "HLO stream %d init failed: %s\n", w, err.c_str());
                return 1;
            }
        }

        metal_set_collect_step_stats(true);
        double total_pf_ms = 0.0;
        int32_t s0_tok = 0;
        std::printf("\n--- [PHASE B: REAL PREFILL 0K -> 64K (T=%d chunks)] ---\n", pf_chunk);
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int pos = ci * pf_chunk;
            const bool is_last = (ci + 1 == n_chunks);
            const int32_t* la_toks = (!is_last) ? (long_prompt.data() + pos + pf_chunk) : nullptr;
            const int la_T = (!is_last) ? pf_chunk : 0;
            double t0 = now_ms();
            if (!runner.prefill(states[0], long_prompt.data() + pos, pf_chunk, is_last,
                                is_last ? &s0_tok : nullptr, nullptr, &err, nullptr, la_toks, la_T)) {
                std::fprintf(stderr, "HLO prefill chunk %d failed: %s\n", ci, err.c_str());
                return 1;
            }
            double dt = now_ms() - t0;
            total_pf_ms += dt;
            double gpu_ms = 0, enc_ms = 0, wait_ms = 0;
            uint64_t disps = 0, bars = 0, coms = 0;
            metal_get_last_step_stats(gpu_ms, enc_ms, wait_ms, disps, bars, coms);
            if (ci == 0 || ci == 1 || ci == 2 || ci == 4 || ci == 8 ||
                ci == 16 || ci == 31 || ci == 32 || ci == 63 || ci == 64 || ci == 65 ||
                ci == 96 || ci == n_chunks - 2 || ci == n_chunks - 1) {
                std::printf("[PF T=%d pos=%5d] wall=%7.2f ms (%.1f tok/s) | gpu=%7.2f ms | enc=%5.2f ms | disps=%llu bars=%llu commits=%llu\n",
                            pf_chunk, pos, dt, (1000.0 * pf_chunk) / dt, gpu_ms, enc_ms,
                            static_cast<unsigned long long>(disps),
                            static_cast<unsigned long long>(bars),
                            static_cast<unsigned long long>(coms));
            }
        }
        std::printf("[PF 64K TOTAL] %d tok in %.2f s => %.2f tok/s | first_tok=%d | used_pages=%d\n",
                    n_ctx, total_pf_ms / 1000.0, (1000.0 * n_ctx) / total_pf_ms, s0_tok, kv_pool.used_page_count());

        if (quick_prof) {
            // Replicate real 4K KV/PK pages across 64K distinct pages for fast sub-kernel profiling!
            const int src_p = static_cast<int>(states[0].pages.size());  // 256 pages
            if (!states[0].ensure_pages_for(65536 + 1024, &err)) return 1;
            const size_t kv_pg_bytes = kv_pool.kv_page_bytes();
            const size_t pk_pg_bytes = kv_pool.pk_page_elems() * sizeof(bf16_t);
            const int dst_p = 65536 / Qwen4KvPool::kPageTokens;
            for (int q = 0; q < kv_pool.num_qsa_layers; ++q) {
                uint8_t* kp = reinterpret_cast<uint8_t*>(kv_pool.k_layers[q]);
                uint8_t* vp = reinterpret_cast<uint8_t*>(kv_pool.v_layers[q]);
                uint8_t* pkp = reinterpret_cast<uint8_t*>(kv_pool.pk_layers[q]);
                for (int pi = src_p; pi < dst_p; ++pi) {
                    const size_t spid = static_cast<size_t>(states[0].pages[pi % src_p]);
                    const size_t dpid = static_cast<size_t>(states[0].pages[pi]);
                    std::memcpy(kp + dpid * kv_pg_bytes, kp + spid * kv_pg_bytes, kv_pg_bytes);
                    std::memcpy(vp + dpid * kv_pg_bytes, vp + spid * kv_pg_bytes, kv_pg_bytes);
                    std::memcpy(pkp + dpid * pk_pg_bytes, pkp + spid * pk_pg_bytes, pk_pg_bytes);
                }
            }
            states[0].seq_len = 65536;
            std::fill(states[0].qsa_pooled_blocks.begin(), states[0].qsa_pooled_blocks.end(), 65536 / 4);
        }

        // Measure 3x T=256 interleaved prefill chunks at 64K on Stream 0
        for (int k = 0; k < 3; ++k) {
            const int pos = n_ctx + k * 256;
            const int32_t* la_toks = (k + 1 < 3) ? (long_prompt.data() + pos + 256) : nullptr;
            const int la_T = (k + 1 < 3) ? 256 : 0;
            double t0 = now_ms();
            if (!runner.prefill(states[0], long_prompt.data() + pos, 256, false, nullptr, nullptr, &err, nullptr, la_toks, la_T)) return 1;
            double dt = now_ms() - t0;
            double gpu_ms = 0, enc_ms = 0, wait_ms = 0;
            uint64_t disps = 0, bars = 0, coms = 0;
            metal_get_last_step_stats(gpu_ms, enc_ms, wait_ms, disps, bars, coms);
            std::printf("[PF T=256 pos=%5d] wall=%7.2f ms (%.1f tok/s) | gpu=%7.2f ms | enc=%5.2f ms | disps=%llu bars=%llu\n",
                        pos, dt, 256000.0 / dt, gpu_ms, enc_ms,
                        static_cast<unsigned long long>(disps),
                        static_cast<unsigned long long>(bars));
        }

        // Profiled prefill chunks at 64K (T=1024 if enabled, T=512, T=256) and at 0K (T=512)
        if (do_prof) {
            if (rcfg.max_prefill_chunk >= 1024) {
                std::fprintf(stderr, "\n>>> PROFILING PREFILL T=1024 @ pos=%d (64K sparse) <<<\n", states[0].seq_len);
                metal_prof_arm_next_step();
                double t0 = now_ms();
                if (!runner.prefill(states[0], long_prompt.data() + states[0].seq_len, 1024, false, nullptr, nullptr, &err)) return 1;
                double dt = now_ms() - t0;
                std::printf("[PF64K T=1024] wall=%7.2f ms (%.1f tok/s)\n", dt, 1024000.0 / dt);
            }
            std::fprintf(stderr, "\n>>> PROFILING PREFILL T=512 @ pos=%d (64K sparse) <<<\n", states[0].seq_len);
            metal_prof_arm_next_step();
            if (!runner.prefill(states[0], long_prompt.data() + states[0].seq_len, 512, false, nullptr, nullptr, &err)) return 1;

            std::fprintf(stderr, "\n>>> PROFILING PREFILL T=256 @ pos=%d (64K sparse) <<<\n", states[0].seq_len);
            metal_prof_arm_next_step();
            if (!runner.prefill(states[0], long_prompt.data() + states[0].seq_len, 256, false, nullptr, nullptr, &err)) return 1;

            // Also profile T=512 at 0K (dense QSA) on a temporary state
            Qwen4StreamState pf0_st;
            if (!pf0_st.init_paged(weights.cfg, &kv_pool, 4096, false, &err)) return 1;
            std::fprintf(stderr, "\n>>> PROFILING PREFILL T=512 @ pos=0 (0K dense) <<<\n");
            metal_prof_arm_next_step();
            if (!runner.prefill(pf0_st, long_prompt.data(), 512, false, nullptr, nullptr, &err)) return 1;
            pf0_st.reset(weights.cfg);
        }

        // 2. Clone Stream 0's REAL 64K pages into Streams 1..5 on 100% DISTINCT physical pages!
        double t_clone0 = now_ms();
        const int src_seq = states[0].seq_len;
        const int src_pages = static_cast<int>(states[0].pages.size());
        const size_t kv_pg_bytes = kv_pool.kv_page_bytes();
        const size_t pk_pg_bytes = kv_pool.pk_page_elems() * sizeof(bf16_t);
        const int n_lin = weights.cfg.num_linear_layers();
        const size_t gdn_conv_bytes = static_cast<size_t>(weights.cfg.linear_conv_kernel_dim - 1) * weights.cfg.gdn_conv_dim() * sizeof(bf16_t);
        const size_t gdn_ssm_bytes = static_cast<size_t>(weights.cfg.linear_num_value_heads) *
                                     weights.cfg.linear_value_head_dim * weights.cfg.linear_key_head_dim * sizeof(float);
        const size_t ple_conv_bytes = static_cast<size_t>(weights.cfg.ple_conv_state_len()) * weights.cfg.hc_hidden_size() * sizeof(bf16_t);
        const size_t tail_bytes = 4ULL * static_cast<size_t>(weights.cfg.indexer_head_dim) * sizeof(bf16_t);

        for (int w = 1; w < 6; ++w) {
            if (!states[w].ensure_pages_for(src_seq + 256, &err)) {
                std::fprintf(stderr, "HLO stream %d ensure_pages failed: %s\n", w, err.c_str());
                return 1;
            }
            for (int q = 0; q < kv_pool.num_qsa_layers; ++q) {
                uint8_t* kp = reinterpret_cast<uint8_t*>(kv_pool.k_layers[q]);
                uint8_t* vp = reinterpret_cast<uint8_t*>(kv_pool.v_layers[q]);
                uint8_t* pkp = reinterpret_cast<uint8_t*>(kv_pool.pk_layers[q]);
                for (int pi = 0; pi < src_pages; ++pi) {
                    const size_t spid = static_cast<size_t>(states[0].pages[pi]);
                    const size_t dpid = static_cast<size_t>(states[w].pages[pi]);
                    std::memcpy(kp + dpid * kv_pg_bytes, kp + spid * kv_pg_bytes, kv_pg_bytes);
                    std::memcpy(vp + dpid * kv_pg_bytes, vp + spid * kv_pg_bytes, kv_pg_bytes);
                    std::memcpy(pkp + dpid * pk_pg_bytes, pkp + spid * pk_pg_bytes, pk_pg_bytes);
                }
                std::memcpy(states[w].qsa_idx_tail[q], states[0].qsa_idx_tail[q], tail_bytes);
            }
            for (int g = 0; g < n_lin; ++g) {
                std::memcpy(states[w].gdn_conv_state[g], states[0].gdn_conv_state[g], gdn_conv_bytes);
                std::memcpy(states[w].gdn_ssm_state[g], states[0].gdn_ssm_state[g], gdn_ssm_bytes);
            }
            std::memcpy(states[w].ple_conv_state, states[0].ple_conv_state, ple_conv_bytes);
            states[w].ple_token_history[0] = states[0].ple_token_history[0];
            states[w].ple_token_history[1] = states[0].ple_token_history[1];
            states[w].seq_len = src_seq;
            states[w].qsa_pooled_blocks = states[0].qsa_pooled_blocks;
        }
        std::printf("\n[CLONE 6x%d REAL PAGES] done in %.1f ms | pool used=%d/%d pages (%d/%d tokens)\n",
                    src_seq, now_ms() - t_clone0, kv_pool.used_page_count(), kv_pool.num_pages,
                    kv_pool.used_page_count() * Qwen4KvPool::kPageTokens, kv_pool.capacity_tokens());

        // Diverge the 6 streams with distinct tokens for 4 warmup steps
        std::vector<int32_t> cur_toks(6);
        for (int w = 0; w < 6; ++w) cur_toks[w] = 1000 + w * 997 + (s0_tok % 100);
        {
            std::vector<PlainDecodeItem> items(6);
            for (int warm = 0; warm < 4; ++warm) {
                for (int w = 0; w < 6; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                if (!runner.decode_step_multi(items.data(), 6, &err)) return 1;
            }
        }

        // 3. Measure W=4 and W=6 at 64K (3 runs x 24 steps each, unprofiled, then 1 profiled step!)
        std::printf("\n--- [PHASE A: MULTI-WAY DECODE @ ~64K CONTEXT (3 runs x 24 steps)] ---\n");
        for (int W : {4, 6}) {
            std::vector<PlainDecodeItem> items(W);
            const int n_runs = 3;
            const int n_steps = 24;
            std::vector<double> run_ms_step;
            std::vector<double> run_gpu_step;
            for (int r = 0; r < n_runs; ++r) {
                double sum_gpu = 0.0, sum_enc = 0.0, sum_wait = 0.0;
                uint64_t last_disps = 0, last_bars = 0, last_coms = 0;
                double t0 = now_ms();
                for (int s = 0; s < n_steps; ++s) {
                    for (int w = 0; w < W; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                    if (!runner.decode_step_multi(items.data(), W, &err)) {
                        std::fprintf(stderr, "HLO %d-way decode failed: %s\n", W, err.c_str());
                        return 1;
                    }
                    double g = 0, e = 0, wt = 0;
                    metal_get_last_step_stats(g, e, wt, last_disps, last_bars, last_coms);
                    sum_gpu += g;
                    sum_enc += e;
                    sum_wait += wt;
                }
                double dt = now_ms() - t0;
                double ms_step = dt / n_steps;
                double gpu_step = sum_gpu / n_steps;
                run_ms_step.push_back(ms_step);
                run_gpu_step.push_back(gpu_step);
                std::printf("[DEC W=%d @ %d run=%d] wall=%.2f ms/step (agg=%.2f tok/s, %.2f/stream) | gpu=%.2f ms | enc=%.2f ms | wait=%.2f ms | disps=%llu bars=%llu commits=%llu\n",
                            W, states[0].seq_len, r + 1, ms_step, (1000.0 * W) / ms_step, 1000.0 / ms_step,
                            gpu_step, sum_enc / n_steps, sum_wait / n_steps,
                            static_cast<unsigned long long>(last_disps),
                            static_cast<unsigned long long>(last_bars),
                            static_cast<unsigned long long>(last_coms));
            }
            std::sort(run_ms_step.begin(), run_ms_step.end());
            std::sort(run_gpu_step.begin(), run_gpu_step.end());
            const double spread_pct = 100.0 * (run_ms_step.back() - run_ms_step.front()) / run_ms_step[1];
            std::printf("[DEC W=%d SUMMARY] wall med=%.2f ms/step (min=%.2f, max=%.2f, spread=%.2f%%) => agg=%.2f tok/s | gpu med=%.2f ms/step\n",
                        W, run_ms_step[1], run_ms_step.front(), run_ms_step.back(), spread_pct,
                        (1000.0 * W) / run_ms_step[1], run_gpu_step[1]);

            if (do_prof) {
                std::fprintf(stderr, "\n>>> PROFILING DECODE W=%d @ pos=%d <<<\n", W, states[0].seq_len);
                metal_prof_arm_next_step();
                for (int w = 0; w < W; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                if (!runner.decode_step_multi(items.data(), W, &err)) return 1;
            }
        }

        // 3B. Multi-Way Batched MTP @ 64K (W=4 and W=6, draft_k=1, zero-backup!) when enabled
        if (mtp_k > 0 && runner.mtp_enabled() && HloConfig::get().use_multi_mtp) {
            std::printf("\n--- [PHASE A-MTP: MULTI-WAY BATCHED MTP @ ~64K CONTEXT (3 runs x 24 steps)] ---\n");
            for (int W : {4, 6}) {
                for (int w = 0; w < W; ++w) {
                    states[w].mtp_seq_len = 0;
                    states[w].mtp_pooled_blocks = 0;
                }
                // Warmup 1 plain decode step to guarantee fresh last_backbone_hidden across all W streams
                {
                    std::vector<PlainDecodeItem> pitems(W);
                    for (int w = 0; w < W; ++w) pitems[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                    if (!runner.decode_step_multi(pitems.data(), W, &err)) return 1;
                }
                // Warmup 2 MTP steps to compile verify2 pipelines
                for (int warm = 0; warm < 2; ++warm) {
                    std::vector<MultiMtpDecodeItem> mitems(W);
                    std::vector<std::vector<int32_t>> em(W);
                    for (int w = 0; w < W; ++w) mitems[w] = MultiMtpDecodeItem{&states[w], cur_toks[w], sp, &em[w]};
                    if (!runner.mtp_decode_step_multi(mitems.data(), W, &err)) return 1;
                    for (int w = 0; w < W; ++w) cur_toks[w] = em[w].back();
                }

                const int n_runs = 3;
                const int n_steps = 24;
                std::vector<double> run_toks_s;
                std::vector<double> run_ms_step;
                for (int r = 0; r < n_runs; ++r) {
                    int tot_emitted = 0, tot_drafts = 0, tot_acc = 0;
                    double t0 = now_ms();
                    for (int s = 0; s < n_steps; ++s) {
                        std::vector<MultiMtpDecodeItem> mitems(W);
                        std::vector<std::vector<int32_t>> em(W);
                        for (int w = 0; w < W; ++w) mitems[w] = MultiMtpDecodeItem{&states[w], cur_toks[w], sp, &em[w]};
                        if (!runner.mtp_decode_step_multi(mitems.data(), W, &err)) {
                            std::fprintf(stderr, "HLO %d-way MTP decode failed: %s\n", W, err.c_str());
                            return 1;
                        }
                        for (int w = 0; w < W; ++w) {
                            tot_emitted += static_cast<int>(em[w].size());
                            tot_drafts += 1;
                            tot_acc += std::max(0, static_cast<int>(em[w].size()) - 1);
                            cur_toks[w] = em[w].back();
                        }
                    }
                    double dt = now_ms() - t0;
                    double tps = (1000.0 * tot_emitted) / dt;
                    double ms_s = dt / n_steps;
                    run_toks_s.push_back(tps);
                    run_ms_step.push_back(ms_s);
                    std::printf("[DEC-MTP W=%d @ %d run=%d] %d tok in %.1f ms => agg=%.2f tok/s (%.2f/stream) | %.2f ms/step | accept=%.1f%%\n",
                                W, states[0].seq_len, r + 1, tot_emitted, dt, tps, tps / W, ms_s,
                                100.0 * static_cast<double>(tot_acc) / std::max(1, tot_drafts));
                }
                std::sort(run_toks_s.begin(), run_toks_s.end());
                std::sort(run_ms_step.begin(), run_ms_step.end());
                const double spread_pct = 100.0 * (run_toks_s.back() - run_toks_s.front()) / run_toks_s[1];
                std::printf("[DEC-MTP W=%d SUMMARY] agg med=%.2f tok/s (min=%.2f, max=%.2f, spread=%.2f%%) | wall med=%.2f ms/step\n",
                            W, run_toks_s[1], run_toks_s.front(), run_toks_s.back(), spread_pct, run_ms_step[1]);
                if (do_prof) {
                    std::fprintf(stderr, "\n>>> PROFILING DEC-MTP W=%d (Phase 1 Draft + Phase 2 Verify + Phase 3 Commit) <<<\n", W);
                    std::vector<MultiMtpDecodeItem> mitems(W);
                    std::vector<std::vector<int32_t>> em(W);
                    for (int w = 0; w < W; ++w) mitems[w] = MultiMtpDecodeItem{&states[w], cur_toks[w], sp, &em[w]};
                    metal_prof_arm_next_step();
                    if (!runner.mtp_decode_step_multi(mitems.data(), W, &err)) return 1;
                    for (int w = 0; w < W; ++w) cur_toks[w] = em[w].back();
                }
            }
        }

        // Cleanup 6 streams before MTP guard
        for (int w = 0; w < 6; ++w) states[w].reset(weights.cfg);

        // 4. Neighbouring guard: W=1 @ 1K MTP=2 (if enabled)
        if (mtp_k > 0 && runner.mtp_enabled()) {
            Qwen4StreamState m_st;
            if (!m_st.init_paged(weights.cfg, &kv_pool, 8192, true, &err)) return 1;
            int32_t tok = 0;
            if (!runner.prefill(m_st, long_prompt.data(), 1024, true, &tok, nullptr, &err)) return 1;
            for (int r = 0; r < 3; ++r) {
                int emitted_tot = 0, drafts_tot = 0, acc_tot = 0;
                double t0 = now_ms();
                for (int s = 0; s < 20; ++s) {
                    std::vector<int32_t> em;
                    if (!runner.mtp_decode_step(m_st, tok, mtp_k, sp, em, &err)) return 1;
                    emitted_tot += static_cast<int>(em.size());
                    drafts_tot += mtp_k;
                    acc_tot += std::max(0, static_cast<int>(em.size()) - 1);
                    tok = em.back();
                }
                double dt = now_ms() - t0;
                std::printf("[GUARD W=1 MTP=%d run=%d] %d tok in %.1f ms => %.2f tok/s | accept=%.1f%%\n",
                            mtp_k, r + 1, emitted_tot, dt, 1000.0 * emitted_tot / dt,
                            drafts_tot > 0 ? 100.0 * acc_tot / drafts_tot : 0.0);
            }
            m_st.reset(weights.cfg);
        }
        HloCounters::get().dump(stdout);
        return 0;
    }

    if (bench_hlo_300k) {
        // Heterogeneous extreme-context benchmark in 500K Q8 KV pool:
        //   Stream 0 = 300,000 tokens (18,750 pages), other streams split remaining usable pool!
        //   - Prefill T=512 & T=256 at pos=300,000
        //   - 4-way: 300,000 + 3 x 65,536 = 496,608 / 500,000 tokens (99.3% pool, 100% distinct pages)
        //   - 6-way: 300,000 + 5 x 39,168 = 495,840 / 500,000 tokens (99.2% pool, 100% distinct pages)
        std::printf("\n=== QWEN4-METAL HLO 300K + REMAINDER SPLIT BENCHMARK (500K %s POOL) ===\n",
                    kv_pool.quant_name());
        const bool do_prof = (std::getenv("QWEN4_HLO_NOPROF") == nullptr || std::atoi(std::getenv("QWEN4_HLO_NOPROF")) == 0);
        const int kBaseCtx = 300000;
        const int kBasePages = kBaseCtx / Qwen4KvPool::kPageTokens;  // 18,750
        const int kSeedCtx = 8192;
        const int kSeedChunks = kSeedCtx / 512;  // 16 real chunks = 512 real distinct pages

        std::vector<int32_t> long_prompt(16384);
        for (size_t i = 0; i < long_prompt.size(); ++i) {
            long_prompt[i] = 1000 + static_cast<int32_t>((i * 131 + 17) % 40000);
        }

        // 0. Warmup pipelines & slabs
        {
            Qwen4StreamState warm_st;
            if (!warm_st.init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, false, &err)) return 1;
            int32_t tok = 0;
            if (!runner.prefill(warm_st, long_prompt.data(), 512, true, &tok, nullptr, &err)) return 1;
            for (int w = 0; w < 2; ++w) {
                if (!runner.decode_step(warm_st, tok, sp, &tok, nullptr, &err)) return 1;
            }
            warm_st.reset(weights.cfg);
        }

        std::vector<Qwen4StreamState> states(6);
        for (int w = 0; w < 6; ++w) {
            if (!states[w].init_paged(weights.cfg, &kv_pool, rcfg.max_seq_len, false, &err)) {
                std::fprintf(stderr, "300K stream %d init failed: %s\n", w, err.c_str());
                return 1;
            }
        }

        // 1. Seed Stream 0 with 8K real prefill, then expand to 300,000 tokens (18,750 distinct physical pages)
        int32_t s0_tok = 0;
        for (int ci = 0; ci < kSeedChunks; ++ci) {
            const bool is_last = (ci + 1 == kSeedChunks);
            const int32_t* la_toks = (!is_last) ? (long_prompt.data() + (ci + 1) * 512) : nullptr;
            if (!runner.prefill(states[0], long_prompt.data() + ci * 512, 512, is_last,
                                is_last ? &s0_tok : nullptr, nullptr, &err, nullptr, la_toks, is_last ? 0 : 512)) {
                std::fprintf(stderr, "300K seed prefill chunk %d failed: %s\n", ci, err.c_str());
                return 1;
            }
        }

        const int seed_pages = static_cast<int>(states[0].pages.size());  // 512
        const size_t kv_pg_bytes = kv_pool.kv_page_bytes();
        const size_t pk_pg_bytes = kv_pool.pk_page_elems() * sizeof(bf16_t);
        const int n_lin = weights.cfg.num_linear_layers();
        const int n_qsa = kv_pool.num_qsa_layers;
        const size_t gdn_conv_bytes = static_cast<size_t>(weights.cfg.linear_conv_kernel_dim - 1) * weights.cfg.gdn_conv_dim() * sizeof(bf16_t);
        const size_t gdn_ssm_bytes = static_cast<size_t>(weights.cfg.linear_num_value_heads) *
                                     weights.cfg.linear_value_head_dim * weights.cfg.linear_key_head_dim * sizeof(float);
        const size_t ple_conv_bytes = static_cast<size_t>(weights.cfg.ple_conv_state_len()) * weights.cfg.hc_hidden_size() * sizeof(bf16_t);
        const size_t tail_bytes = 4ULL * static_cast<size_t>(weights.cfg.indexer_head_dim) * sizeof(bf16_t);

        double t_exp0 = now_ms();
        if (!states[0].ensure_pages_for(kBaseCtx, &err)) {
            std::fprintf(stderr, "300K ensure_pages failed: %s\n", err.c_str());
            return 1;
        }
        for (int q = 0; q < n_qsa; ++q) {
            uint8_t* kp = reinterpret_cast<uint8_t*>(kv_pool.k_layers[q]);
            uint8_t* vp = reinterpret_cast<uint8_t*>(kv_pool.v_layers[q]);
            uint8_t* pkp = reinterpret_cast<uint8_t*>(kv_pool.pk_layers[q]);
            for (int pi = seed_pages; pi < kBasePages; ++pi) {
                const size_t spid = static_cast<size_t>(states[0].pages[(pi * 17 + 3) % seed_pages]);
                const size_t dpid = static_cast<size_t>(states[0].pages[pi]);
                std::memcpy(kp + dpid * kv_pg_bytes, kp + spid * kv_pg_bytes, kv_pg_bytes);
                std::memcpy(vp + dpid * kv_pg_bytes, vp + spid * kv_pg_bytes, kv_pg_bytes);
                std::memcpy(pkp + dpid * pk_pg_bytes, pkp + spid * pk_pg_bytes, pk_pg_bytes);
            }
        }
        states[0].seq_len = kBaseCtx;
        std::fill(states[0].qsa_pooled_blocks.begin(), states[0].qsa_pooled_blocks.end(), kBaseCtx / 4);
        std::printf("[EXPAND S0 -> 300K] %d tokens (%d distinct pages) in %.1f ms | pool=%d/%d pages\n",
                    kBaseCtx, kBasePages, now_ms() - t_exp0, kv_pool.used_page_count(), kv_pool.num_pages);

        // Save Stream 0 recurrent snapshot at exact 300K so we can restore cleanly between phases
        std::vector<std::vector<uint8_t>> snap_gconv(n_lin, std::vector<uint8_t>(gdn_conv_bytes));
        std::vector<std::vector<uint8_t>> snap_gssm(n_lin, std::vector<uint8_t>(gdn_ssm_bytes));
        std::vector<uint8_t> snap_pconv(ple_conv_bytes);
        std::vector<std::vector<uint8_t>> snap_tail(n_qsa, std::vector<uint8_t>(tail_bytes));
        const int64_t snap_hist[2] = {states[0].ple_token_history[0], states[0].ple_token_history[1]};
        for (int g = 0; g < n_lin; ++g) {
            std::memcpy(snap_gconv[g].data(), states[0].gdn_conv_state[g], gdn_conv_bytes);
            std::memcpy(snap_gssm[g].data(), states[0].gdn_ssm_state[g], gdn_ssm_bytes);
        }
        std::memcpy(snap_pconv.data(), states[0].ple_conv_state, ple_conv_bytes);
        for (int q = 0; q < n_qsa; ++q) std::memcpy(snap_tail[q].data(), states[0].qsa_idx_tail[q], tail_bytes);

        auto restore_s0_300k = [&]() {
            if (static_cast<int>(states[0].pages.size()) > kBasePages) {
                std::vector<int32_t> extra(states[0].pages.begin() + kBasePages, states[0].pages.end());
                kv_pool.release_pages(extra);
                states[0].pages.resize(kBasePages);
            }
            for (int g = 0; g < n_lin; ++g) {
                std::memcpy(states[0].gdn_conv_state[g], snap_gconv[g].data(), gdn_conv_bytes);
                std::memcpy(states[0].gdn_ssm_state[g], snap_gssm[g].data(), gdn_ssm_bytes);
            }
            std::memcpy(states[0].ple_conv_state, snap_pconv.data(), ple_conv_bytes);
            states[0].ple_token_history[0] = snap_hist[0];
            states[0].ple_token_history[1] = snap_hist[1];
            for (int q = 0; q < n_qsa; ++q) std::memcpy(states[0].qsa_idx_tail[q], snap_tail[q].data(), tail_bytes);
            states[0].seq_len = kBaseCtx;
            std::fill(states[0].qsa_pooled_blocks.begin(), states[0].qsa_pooled_blocks.end(), kBaseCtx / 4);
        };

        metal_set_collect_step_stats(true);

        // 2. Prefill at 300K: T=1024 (if enabled), T=512, & T=256 (3 runs each) with PLE lookahead prefetch!
        std::printf("\n--- [300K PREFILL CHUNKS @ pos=300,000] ---\n");
        std::vector<int> pf300k_sizes;
        if (rcfg.max_prefill_chunk >= 2048) pf300k_sizes.push_back(2048);
        if (rcfg.max_prefill_chunk >= 1024) pf300k_sizes.push_back(1024);
        pf300k_sizes.push_back(512);
        pf300k_sizes.push_back(256);
        for (int T_pf : pf300k_sizes) {
            std::vector<double> wall_v, gpu_v;
            // 1 warmup chunk (to populate caches & pipelines for T_pf at 300K)
            if (!runner.prefill(states[0], long_prompt.data(), T_pf, false, nullptr, nullptr, &err,
                                nullptr, long_prompt.data() + T_pf, T_pf)) return 1;
            for (int r = 0; r < 3; ++r) {
                const int off = (r + 1) * T_pf;
                const int32_t* la = (r + 1 < 3) ? (long_prompt.data() + off + T_pf) : nullptr;
                double t0 = now_ms();
                if (!runner.prefill(states[0], long_prompt.data() + off, T_pf, false, nullptr, nullptr, &err,
                                    nullptr, la, la ? T_pf : 0)) {
                    std::fprintf(stderr, "300K prefill T=%d run=%d failed: %s\n", T_pf, r, err.c_str());
                    return 1;
                }
                double dt = now_ms() - t0;
                double gpu_ms = 0, enc_ms = 0, wait_ms = 0;
                uint64_t disps = 0, bars = 0, coms = 0;
                metal_get_last_step_stats(gpu_ms, enc_ms, wait_ms, disps, bars, coms);
                wall_v.push_back(dt);
                gpu_v.push_back(gpu_ms);
                std::printf("[PF300K T=%3d run=%d pos=%d] wall=%7.2f ms (%.1f tok/s) | gpu=%7.2f ms | enc=%5.2f ms | disps=%llu bars=%llu\n",
                            T_pf, r + 1, states[0].seq_len - T_pf, dt, (1000.0 * T_pf) / dt, gpu_ms, enc_ms,
                            static_cast<unsigned long long>(disps), static_cast<unsigned long long>(bars));
            }
            std::sort(wall_v.begin(), wall_v.end());
            std::sort(gpu_v.begin(), gpu_v.end());
            std::printf("[PF300K T=%3d SUMMARY] wall med=%7.2f ms (%.1f tok/s, spread=%.2f%%) | gpu med=%7.2f ms\n",
                        T_pf, wall_v[1], (1000.0 * T_pf) / wall_v[1],
                        100.0 * (wall_v.back() - wall_v.front()) / wall_v[1], gpu_v[1]);
            if (do_prof) {
                std::fprintf(stderr, "\n>>> PROFILING 300K PREFILL T=%d @ pos=%d <<<\n", T_pf, states[0].seq_len);
                metal_prof_arm_next_step();
                if (!runner.prefill(states[0], long_prompt.data() + 4096, T_pf, false, nullptr, nullptr, &err)) return 1;
            }
            restore_s0_300k();
        }

        // 3. Heterogeneous Multi-Way Decode splitting remaining 500K Q8 pool:
        //    W=4: Stream 0 = 300,000 + Streams 1..3 = 65,536 each -> 496,608 / 500,000 tok (99.3% pool)
        //    W=6: Stream 0 = 300,000 + Streams 1..5 = 39,168 each -> 495,840 / 500,000 tok (99.2% pool)
        struct HeteroCfg { int W; int other_ctx; };
        const HeteroCfg cfgs[2] = {{4, 65536}, {6, 39168}};
        for (const auto& hc : cfgs) {
            restore_s0_300k();
            for (int w = 1; w < 6; ++w) states[w].reset(weights.cfg);

            const int other_pages = hc.other_ctx / Qwen4KvPool::kPageTokens;
            double t_cl0 = now_ms();
            for (int w = 1; w < hc.W; ++w) {
                if (!states[w].ensure_pages_for(hc.other_ctx + 128, &err)) {
                    std::fprintf(stderr, "300K hetero W=%d stream %d ensure_pages failed: %s\n", hc.W, w, err.c_str());
                    return 1;
                }
                for (int q = 0; q < n_qsa; ++q) {
                    uint8_t* kp = reinterpret_cast<uint8_t*>(kv_pool.k_layers[q]);
                    uint8_t* vp = reinterpret_cast<uint8_t*>(kv_pool.v_layers[q]);
                    uint8_t* pkp = reinterpret_cast<uint8_t*>(kv_pool.pk_layers[q]);
                    for (int pi = 0; pi < other_pages; ++pi) {
                        const size_t spid = static_cast<size_t>(states[0].pages[(pi + w * 257) % kBasePages]);
                        const size_t dpid = static_cast<size_t>(states[w].pages[pi]);
                        std::memcpy(kp + dpid * kv_pg_bytes, kp + spid * kv_pg_bytes, kv_pg_bytes);
                        std::memcpy(vp + dpid * kv_pg_bytes, vp + spid * kv_pg_bytes, kv_pg_bytes);
                        std::memcpy(pkp + dpid * pk_pg_bytes, pkp + spid * pk_pg_bytes, pk_pg_bytes);
                    }
                    std::memcpy(states[w].qsa_idx_tail[q], states[0].qsa_idx_tail[q], tail_bytes);
                }
                for (int g = 0; g < n_lin; ++g) {
                    std::memcpy(states[w].gdn_conv_state[g], states[0].gdn_conv_state[g], gdn_conv_bytes);
                    std::memcpy(states[w].gdn_ssm_state[g], states[0].gdn_ssm_state[g], gdn_ssm_bytes);
                }
                std::memcpy(states[w].ple_conv_state, states[0].ple_conv_state, ple_conv_bytes);
                states[w].ple_token_history[0] = states[0].ple_token_history[0];
                states[w].ple_token_history[1] = states[0].ple_token_history[1];
                states[w].seq_len = hc.other_ctx;
                std::fill(states[w].qsa_pooled_blocks.begin(), states[w].qsa_pooled_blocks.end(), hc.other_ctx / 4);
            }
            const int tot_ctx = kBaseCtx + (hc.W - 1) * hc.other_ctx;
            std::printf("\n--- [HETERO W=%d: 1x%d + %dx%d = %d tok | pool=%d/%d pages (%.1f%%) cloned in %.1f ms] ---\n",
                        hc.W, kBaseCtx, hc.W - 1, hc.other_ctx, tot_ctx,
                        kv_pool.used_page_count(), kv_pool.num_pages,
                        100.0 * kv_pool.used_page_count() / kv_pool.num_pages, now_ms() - t_cl0);

            std::vector<int32_t> cur_toks(hc.W);
            for (int w = 0; w < hc.W; ++w) cur_toks[w] = 1000 + w * 997 + (s0_tok % 100);
            std::vector<PlainDecodeItem> items(hc.W);
            for (int warm = 0; warm < 4; ++warm) {
                for (int w = 0; w < hc.W; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                if (!runner.decode_step_multi(items.data(), hc.W, &err)) {
                    std::fprintf(stderr, "300K hetero W=%d warm failed: %s\n", hc.W, err.c_str());
                    return 1;
                }
            }

            const int n_runs = 3;
            const int n_steps = 24;
            std::vector<double> run_ms_step, run_gpu_step;
            for (int r = 0; r < n_runs; ++r) {
                double sum_gpu = 0.0, sum_enc = 0.0, sum_wait = 0.0;
                uint64_t last_disps = 0, last_bars = 0, last_coms = 0;
                double t0 = now_ms();
                for (int s = 0; s < n_steps; ++s) {
                    for (int w = 0; w < hc.W; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                    if (!runner.decode_step_multi(items.data(), hc.W, &err)) {
                        std::fprintf(stderr, "300K hetero W=%d run=%d step=%d failed: %s\n", hc.W, r, s, err.c_str());
                        return 1;
                    }
                    double g = 0, e = 0, wt = 0;
                    metal_get_last_step_stats(g, e, wt, last_disps, last_bars, last_coms);
                    sum_gpu += g;
                    sum_enc += e;
                    sum_wait += wt;
                }
                double ms_step = (now_ms() - t0) / n_steps;
                double gpu_step = sum_gpu / n_steps;
                run_ms_step.push_back(ms_step);
                run_gpu_step.push_back(gpu_step);
                std::printf("[DEC300K W=%d run=%d] wall=%.2f ms/step (agg=%.2f tok/s, %.2f/stream) | gpu=%.2f ms | enc=%.2f ms | wait=%.2f ms | used=%d/%d\n",
                            hc.W, r + 1, ms_step, (1000.0 * hc.W) / ms_step, 1000.0 / ms_step,
                            gpu_step, sum_enc / n_steps, sum_wait / n_steps,
                            kv_pool.used_page_count(), kv_pool.num_pages);
            }
            std::sort(run_ms_step.begin(), run_ms_step.end());
            std::sort(run_gpu_step.begin(), run_gpu_step.end());
            const double spread_pct = 100.0 * (run_ms_step.back() - run_ms_step.front()) / run_ms_step[1];
            std::printf("[DEC300K W=%d SUMMARY] wall med=%.2f ms/step (min=%.2f, max=%.2f, spread=%.2f%%) => agg=%.2f tok/s | gpu med=%.2f ms/step\n",
                        hc.W, run_ms_step[1], run_ms_step.front(), run_ms_step.back(), spread_pct,
                        (1000.0 * hc.W) / run_ms_step[1], run_gpu_step[1]);

            if (do_prof) {
                std::fprintf(stderr, "\n>>> PROFILING 300K HETERO DECODE W=%d (300K + %dx%d) <<<\n",
                             hc.W, hc.W - 1, hc.other_ctx);
                metal_prof_arm_next_step();
                for (int w = 0; w < hc.W; ++w) items[w] = PlainDecodeItem{&states[w], cur_toks[w], sp, &cur_toks[w]};
                if (!runner.decode_step_multi(items.data(), hc.W, &err)) return 1;
            }
        }

        for (int w = 0; w < 6; ++w) states[w].reset(weights.cfg);
        std::printf("\n[300K CLEANUP] used_pages=%d/%d (expected 0)\n", kv_pool.used_page_count(), kv_pool.num_pages);
        HloCounters::get().dump(stdout);
        return 0;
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
    if (HloConfig::get().log_counters) {
        HloCounters::get().dump(stdout);
    }
    return 0;
}
