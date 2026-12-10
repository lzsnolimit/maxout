#include "engine/qwen4_cuda_runner.hpp"
#include "exl3_gemv_gemm.cuh"
#include "tokenizer/qwen4_tokenizer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {

double get_process_rss_mib() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, pmc.cb)) {
        return static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (frac == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) { frac <<= 1; --exp; }
            frac &= 0x03ffu;
            f = sign | ((exp + 112) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (frac << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

bool run_parity_check(qwen4::Qwen4CudaRunner& runner, const std::string& bin_path) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "[PARITY] failed to open " << bin_path << "\n";
        return false;
    }
    int32_t n_prompt = 0, n_greedy = 0, vocab = 0;
    ifs.read(reinterpret_cast<char*>(&n_prompt), 4);
    ifs.read(reinterpret_cast<char*>(&n_greedy), 4);
    ifs.read(reinterpret_cast<char*>(&vocab), 4);
    std::vector<int32_t> prompt_ids(static_cast<size_t>(n_prompt));
    std::vector<int32_t> ref_greedy(static_cast<size_t>(n_greedy));
    std::vector<uint16_t> ref_logits(static_cast<size_t>(vocab));
    ifs.read(reinterpret_cast<char*>(prompt_ids.data()), n_prompt * 4);
    ifs.read(reinterpret_cast<char*>(ref_greedy.data()), n_greedy * 4);
    ifs.read(reinterpret_cast<char*>(ref_logits.data()), vocab * 2);

    runner.reset_sequence();
    int32_t tok0 = 0;
    std::vector<uint16_t> our_logits;
    std::string err;
    if (!runner.forward_tokens(prompt_ids.data(), n_prompt, tok0, &our_logits, false, &err)) {
        std::cerr << "[PARITY] prefill failed: " << err << "\n";
        return false;
    }

    // Compute exact cosine similarity, max_abs, KL(ref || ours), and top-1 (ignoring -inf masked vocab pads)
    double dot = 0.0, n_ref = 0.0, n_our = 0.0, max_abs = 0.0;
    float max_r = -1e30f, max_o = -1e30f;
    int top1_r = 0, top1_o = 0;
    std::vector<float> rf(static_cast<size_t>(vocab)), of(static_cast<size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        float r = fp16_bits_to_f32(ref_logits[static_cast<size_t>(i)]);
        float o = fp16_bits_to_f32(our_logits[static_cast<size_t>(i)]);
        rf[static_cast<size_t>(i)] = r;
        of[static_cast<size_t>(i)] = o;
        if (!std::isfinite(r)) continue;
        if (r > max_r) { max_r = r; top1_r = i; }
        if (o > max_o) { max_o = o; top1_o = i; }
        dot += static_cast<double>(r) * o;
        n_ref += static_cast<double>(r) * r;
        n_our += static_cast<double>(o) * o;
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(r - o)));
    }
    double sum_er = 0.0, sum_eo = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(rf[static_cast<size_t>(i)])) continue;
        sum_er += std::exp(static_cast<double>(rf[static_cast<size_t>(i)] - max_r));
        sum_eo += std::exp(static_cast<double>(of[static_cast<size_t>(i)] - max_o));
    }
    double lse_r = max_r + std::log(sum_er);
    double lse_o = max_o + std::log(sum_eo);
    double kl_div = 0.0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(rf[static_cast<size_t>(i)])) continue;
        double log_p = static_cast<double>(rf[static_cast<size_t>(i)]) - lse_r;
        double log_q = static_cast<double>(of[static_cast<size_t>(i)]) - lse_o;
        double p = std::exp(log_p);
        if (p > 1e-12) kl_div += p * (log_p - log_q);
    }
    double cos_sim = dot / std::sqrt(std::max(n_ref * n_our, 1e-18));

    // Compare first 32 greedy tokens
    int match = (tok0 == ref_greedy[0]) ? 1 : 0;
    int32_t cur = tok0;
    std::vector<int32_t> our_g = {tok0};
    const int n_cmp = std::min(32, n_greedy);
    for (int i = 1; i < n_cmp; ++i) {
        int32_t nxt = 0;
        if (!runner.forward_tokens(&cur, 1, nxt, nullptr, false, &err)) break;
        our_g.push_back(nxt);
        if (nxt == ref_greedy[static_cast<size_t>(i)]) ++match;
        cur = nxt;
    }

    std::printf("[PARITY vs ExLlamaV3] step0 top1 ref=%d (%.3f) ours=%d (%.3f) %s | cos_sim=%.6f | KL_div=%.6f | max_abs=%.4f | greedy32=%d/%d\n",
                top1_r, max_r, top1_o, max_o, (top1_r == top1_o ? "MATCH" : "DIFF"),
                cos_sim, kl_div, max_abs, match, n_cmp);
    std::printf("  ref[:10] :");
    for (int i = 0; i < std::min(10, n_greedy); ++i) std::printf(" %d", ref_greedy[static_cast<size_t>(i)]);
    std::printf("\n  ours[:10]:");
    for (int i = 0; i < std::min(10, static_cast<int>(our_g.size())); ++i) std::printf(" %d", our_g[static_cast<size_t>(i)]);
    std::printf("\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = "C:\\qwen4\\weights\\Qwen4-35B-A3B-exl3-2.65bpw";
    std::string parity_bin = "";
    int kv_tokens = 300032;
    int gen_tokens = 128;
    int mtp_k = 0;
    bool profile = true;
    bool debug_layers = false;
    bool run_suite = false;
    int prefill_tokens = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--parity" && i + 1 < argc) parity_bin = argv[++i];
        else if (a == "--kv-tokens" && i + 1 < argc) kv_tokens = std::atoi(argv[++i]);
        else if (a == "--gen" && i + 1 < argc) gen_tokens = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtp_k = std::atoi(argv[++i]);
        else if (a == "--prefill" && i + 1 < argc) prefill_tokens = std::atoi(argv[++i]);
        else if (a == "--no-profile") profile = false;
        else if (a == "--debug-layers") debug_layers = true;
        else if (a == "--suite") run_suite = true;
    }

    size_t vram_free0 = 0, vram_total = 0;
    cudaMemGetInfo(&vram_free0, &vram_total);
    std::printf("[INIT] VRAM free=%.1f / %.1f MiB, Host RSS=%.1f MiB\n",
                vram_free0 / (1024.0 * 1024.0), vram_total / (1024.0 * 1024.0), get_process_rss_mib());

    qwen4::Qwen4CudaRunner runner;
    std::string err;
    if (!runner.init(model_dir, kv_tokens, true, 16, &err)) {
        std::cerr << "[FAIL] runner.init: " << err << "\n";
        return 1;
    }

    size_t vram_free1 = 0;
    cudaMemGetInfo(&vram_free1, &vram_total);
    const double vram_used_mib = (vram_total - vram_free1) / (1024.0 * 1024.0);
    std::printf("[LOADED] weights=%.1f MiB (%.2fs, skipped vision=%.1f MiB), kv_pool=%d trunk + %d mtp (%.1f MiB), "
                "total_vram_used=%.1f / %.1f MiB, Host RSS=%.1f MiB\n",
                runner.weights().slab_bytes() / (1024.0 * 1024.0),
                runner.weights().load_seconds(),
                runner.weights().skipped_vision_bytes() / (1024.0 * 1024.0),
                runner.kv_pool().capacity_tokens(),
                runner.kv_pool().mtp_capacity_tokens(),
                runner.kv_pool().total_vram_bytes() / (1024.0 * 1024.0),
                vram_used_mib,
                vram_total / (1024.0 * 1024.0),
                get_process_rss_mib());

    if (debug_layers) {
        int32_t dbg_ids[4] = {248045, 8948, 198, 2610};
        runner.debug_dump_layers(dbg_ids, 4, &err);
        const auto& cnt = qwen4::exl3_counters();
        std::printf("\n[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        return 0;
    }

    if (!parity_bin.empty()) {
        run_parity_check(runner, parity_bin);
    }

    if (prefill_tokens > 0) {
        std::vector<int32_t> pp_ids(static_cast<size_t>(prefill_tokens));
        for (int i = 0; i < prefill_tokens; ++i) pp_ids[static_cast<size_t>(i)] = 2610 + (i % 500);
        // Warmup once on 256 tokens so CUDA context & cuBLAS handles are warm
        {
            runner.reset_sequence();
            int32_t wtok = 0;
            int wlen = std::min(prefill_tokens, 256);
            if (!runner.forward_tokens(pp_ids.data(), wlen, wtok, nullptr, false, &err)) {
                std::cerr << "[FAIL] prefill warmup: " << err << "\n";
                return 1;
            }
        }
        runner.reset_sequence();
        int32_t ptok = 0;
        auto tp0 = std::chrono::steady_clock::now();
        if (!runner.forward_tokens(pp_ids.data(), prefill_tokens, ptok, nullptr, false, &err)) {
            std::cerr << "[FAIL] prefill: " << err << "\n";
            return 1;
        }
        auto tp1 = std::chrono::steady_clock::now();
        double ps = std::chrono::duration<double>(tp1 - tp0).count();
        std::printf("[PREFILL pp%d] %d tok in %.3f s -> %.2f tok/s (next_tok=%d, Host RSS=%.1f MiB)\n",
                    prefill_tokens, prefill_tokens, ps, prefill_tokens / std::max(ps, 1e-6), ptok, get_process_rss_mib());

        if (profile) {
            runner.reset_sequence();
            runner.reset_node_timing();
            int32_t ptok2 = 0;
            if (runner.forward_tokens(pp_ids.data(), prefill_tokens, ptok2, nullptr, true, &err)) {
                const auto& nt = runner.node_timing();
                std::printf("\n=== Per-Node Prefill Profile (pp%d) ===\n", prefill_tokens);
                std::printf("  embed      : %7.2f ms\n", nt.embed);
                std::printf("  ple_nvme   : %7.2f ms (wait)\n", nt.ple_nvme);
                std::printf("  ple_gpu    : %7.2f ms\n", nt.ple_gpu);
                std::printf("  hc         : %7.2f ms\n", nt.hc);
                std::printf("  gdn_proj   : %7.2f ms\n", nt.gdn_proj);
                std::printf("  gdn_rec    : %7.2f ms\n", nt.gdn_rec);
                std::printf("  qsa_proj   : %7.2f ms\n", nt.qsa_proj);
                std::printf("  qsa_attn   : %7.2f ms\n", nt.qsa_attn);
                std::printf("  moe_router : %7.2f ms\n", nt.moe_router);
                std::printf("  moe_routed : %7.2f ms\n", nt.moe_routed);
                std::printf("  moe_shared : %7.2f ms\n", nt.moe_shared);
                std::printf("  lm_head    : %7.2f ms\n", nt.lm_head);
                std::printf("  TOTAL      : %7.2f ms (%.2f tok/s)\n", nt.total(),
                            1000.0 * prefill_tokens / std::max(nt.total(), 1e-6));
            }
        }
        const auto& cnt = qwen4::exl3_counters();
        std::printf("[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        if (!run_suite && gen_tokens <= 0) return 0;
    }

    qwen4::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, &err)) {
        std::cerr << "[FAIL] tokenizer.load: " << err << "\n";
        return 1;
    }

    if (run_suite) {
        const std::vector<std::pair<std::string, std::string>> suite = {
            {"code_edit",
             "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n"
             "<|im_start|>user\nRefactor this C++ ring buffer class to add thread-safe SPSC lock-free push/pop "
             "with acquire/release atomics and power-of-two masking, then write a complete unit test:\n"
             "```cpp\n"
             "template <typename T, size_t N>\n"
             "class RingBuffer {\n"
             "  T buf_[N];\n"
             "  size_t head_ = 0, tail_ = 0;\n"
             "public:\n"
             "  bool push(const T& v) { if ((head_ + 1) % N == tail_) return false; buf_[head_] = v; head_ = (head_ + 1) % N; return true; }\n"
             "  bool pop(T& out) { if (tail_ == head_) return false; out = buf_[tail_]; tail_ = (tail_ + 1) % N; return true; }\n"
             "};\n"
             "```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"json_tool",
             "<|im_start|>system\nRespond strictly with valid JSON tool calls matching the schema.<|im_end|>\n"
             "<|im_start|>user\nConvert the following deployment checklist into a JSON array of tool invocations "
             "with fields `step_id`, `tool`, `host`, `args`, `rollback_cmd`, and `timeout_sec`:\n"
             "1. Lock GPU on west.\n2. Pause Ink4060Server on 100.98.114.39.\n"
             "3. Run benchmark bench_exl3_baseline.py.\n4. Restore Ink4060Server and verify /api/status.\n"
             "5. Release GPU lock.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
            {"prose_tech",
             "<|im_start|>system\nYou are a concise technical writer.<|im_end|>\n"
             "<|im_start|>user\nExplain how QSA block-sparse attention and Gated DeltaNet hybrid layers "
             "work together to reduce KV cache memory bandwidth at 300K context length on a 16 GB GPU."
             "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"},
        };

        std::vector<std::vector<int32_t>> plain_outs(suite.size());
        double plain_sum = 0.0;
        std::printf("\n=== SUITE PLAIN 1W CUDA-GRAPH (tg%d) ===\n", gen_tokens);
        for (size_t si = 0; si < suite.size(); ++si) {
            auto pids = tok.encode(suite[si].second, true);
            // Warmup once on first prompt
            if (si == 0) {
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), wt, nullptr, false, &err);
                for (int w = 0; w < 3; ++w) runner.forward_tokens(&wt, 1, wt, nullptr, false, &err);
            }
            runner.reset_sequence();
            int32_t nt = 0;
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err);
            plain_outs[si].push_back(nt);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < gen_tokens; ++i) {
                int32_t cur = plain_outs[si].back();
                runner.forward_tokens(&cur, 1, nt, nullptr, false, &err);
                plain_outs[si].push_back(nt);
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double tps = gen_tokens / std::max(sec, 1e-6);
            plain_sum += tps;
            std::printf("  [PLAIN %-10s] %d tok in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                        suite[si].first.c_str(), gen_tokens, sec, tps, 1000.0 / tps);
        }
        std::printf("  [PLAIN AVG       ] %.2f tok/s\n", plain_sum / suite.size());

        for (int k_cfg : {4, 5, 6, 8}) {
            double mtp_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 MTP+SUFFIX K=%d CUDA-GRAPH (tg%d) ===\n", k_cfg, gen_tokens);
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                if (si == 0) {
                    runner.reset_sequence();
                    int32_t wt = 0;
                    runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), wt, nullptr, false, &err, true);
                    std::vector<int32_t> we; int wa = 0;
                    runner.decode_mtp_round(wt, k_cfg, we, wa, &err);
                }
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, tot_prop = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_round(mgen.back(), k_cfg, em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; tot_prop += k_cfg; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                mtp_sum += tps;
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [MTP K=%d %-10s] %d tok in %.3f s -> %.2f tok/s | acc=%.1f%% | %.2f tok/rd | exact=%d/%d (plain=%d vs mtp=%d)\n",
                                k_cfg, suite[si].first.c_str(), n_new, sec, tps,
                                100.0 * tot_acc / std::max(tot_prop, 1),
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [MTP K=%d %-10s] %d tok in %.3f s -> %.2f tok/s | acc=%.1f%% | %.2f tok/rd | exact=%d/%d\n",
                                k_cfg, suite[si].first.c_str(), n_new, sec, tps,
                                100.0 * tot_acc / std::max(tot_prop, 1),
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [MTP K=%d AVG       ] %.2f tok/s\n", k_cfg, mtp_sum / suite.size());
        }

        // Wave D7b: 100% Lossless Adaptive 1-Fork / 2-Fork Speculative Tree Verify (T=9, 0 extra VRAM!)
        {
            double adapt_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 ADAPT-TREE (T in {5,7,9}, 100%% LOSSLESS) CUDA-GRAPH (tg%d) ===\n", gen_tokens);
            // Warmup all 3 tiers (T=5, 7, 9) across suite[0] and suite[1] outside timed runs!
            for (size_t wi = 0; wi < std::min<size_t>(2, suite.size()); ++wi) {
                auto wpids = tok.encode(suite[wi].second, true);
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(wpids.data(), static_cast<int>(wpids.size()), wt, nullptr, false, &err, true);
                std::vector<int32_t> wgen = {wt};
                for (int r = 0; r < 12; ++r) {
                    std::vector<int32_t> we; int wa = 0;
                    if (!runner.decode_mtp_adapt_tree_round(wgen.back(), we, wa, &err)) break;
                    for (int32_t x : we) wgen.push_back(x);
                }
            }
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(mgen.back(), em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                adapt_sum += tps;
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [ADAPT     %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d (plain=%d vs adapt=%d)\n",
                                suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [ADAPT     %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d\n",
                                suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [ADAPT     AVG       ] %.2f tok/s\n", adapt_sum / suite.size());
        }
        for (int tree_t : {9}) {
            double tree_sum = 0.0;
            std::printf("\n=== SUITE HYBRID 1207 MTP+SUFFIX+TREE (T=%d, 100%% LOSSLESS) CUDA-GRAPH (tg%d) ===\n", tree_t, gen_tokens);
            // Warmup all graph variants (branching + high-confidence) outside timed runs!
            for (size_t wi = 0; wi < std::min<size_t>(2, suite.size()); ++wi) {
                auto wpids = tok.encode(suite[wi].second, true);
                runner.reset_sequence();
                int32_t wt = 0;
                runner.forward_tokens(wpids.data(), static_cast<int>(wpids.size()), wt, nullptr, false, &err, true);
                std::vector<int32_t> wgen = {wt};
                for (int r = 0; r < 4; ++r) {
                    std::vector<int32_t> we; int wa = 0;
                    if (!runner.decode_mtp_tree_round(wgen.back(), we, wa, &err, tree_t)) break;
                    for (int32_t x : we) wgen.push_back(x);
                }
            }
            for (size_t si = 0; si < suite.size(); ++si) {
                auto pids = tok.encode(suite[si].second, true);
                runner.reset_sequence();
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                int tot_acc = 0, rounds = 0;
                auto t0 = std::chrono::steady_clock::now();
                while (static_cast<int>(mgen.size()) < gen_tokens + 1) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_tree_round(mgen.back(), em, acc, &err, tree_t)) break;
                    for (int32_t x : em) mgen.push_back(x);
                    tot_acc += acc; ++rounds;
                }
                auto t1 = std::chrono::steady_clock::now();
                double sec = std::chrono::duration<double>(t1 - t0).count();
                int n_new = static_cast<int>(mgen.size()) - 1;
                double tps = n_new / std::max(sec, 1e-6);
                tree_sum += tps;
                int cmp = std::min(static_cast<int>(plain_outs[si].size()), static_cast<int>(mgen.size()));
                int eq = 0;
                for (int i = 0; i < cmp; ++i) { if (plain_outs[si][i] == mgen[i]) ++eq; else break; }
                if (eq < cmp) {
                    std::printf("  [TREE T=%-2d %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d (plain=%d vs tree=%d)\n",
                                tree_t, suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp,
                                plain_outs[si][eq], mgen[eq]);
                } else {
                    std::printf("  [TREE T=%-2d %-10s] %d tok in %.3f s -> %.2f tok/s | %.2f tok/rd | exact=%d/%d\n",
                                tree_t, suite[si].first.c_str(), n_new, sec, tps,
                                static_cast<double>(n_new) / std::max(rounds, 1), eq, cmp);
                }
            }
            std::printf("  [TREE T=%-2d AVG       ] %.2f tok/s\n", tree_t, tree_sum / suite.size());
        }
        if (profile) {
            auto pids = tok.encode(suite[0].second, true);
            {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_adapt_tree_round(mgen.back(), em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID ADAPT-TREE T={5,7,9} Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (adapt MTP): %6.3f ms\n", mp.draft * inv);
                    std::printf("  verify (T=5/7/9)  : %6.3f ms\n", mp.verify * inv);
                    std::printf("  mtp_kv refresh    : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE)  : %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round     : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            for (int tree_t : {9}) {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_tree_round(mgen.back(), em, acc, &err, tree_t)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID TREE T=%d Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                tree_t, mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (tree MTP): %6.3f ms\n", mp.draft * inv);
                    std::printf("  verify (T=%-2d)    : %6.3f ms\n", tree_t, mp.verify * inv);
                    std::printf("  mtp_kv refresh   : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE) : %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round    : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            std::vector<int32_t> mgen_last;
            for (int k_prof : {4, 6}) {
                runner.reset_sequence();
                runner.reset_mtp_timing();
                runner.set_profile_mtp(true);
                int32_t nt = 0;
                runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), nt, nullptr, false, &err, true);
                std::vector<int32_t> mgen = {nt};
                for (int r = 0; r < 16; ++r) {
                    std::vector<int32_t> em; int acc = 0;
                    if (!runner.decode_mtp_round(mgen.back(), k_prof, em, acc, &err)) break;
                    for (int32_t x : em) mgen.push_back(x);
                }
                runner.set_profile_mtp(false);
                if (k_prof == 4) mgen_last = mgen;
                const auto& mp = runner.mtp_timing();
                if (mp.rounds > 0) {
                    const double inv = 1.0 / mp.rounds;
                    const double tot = (mp.draft + mp.verify + mp.mtp_kv + mp.commit) * inv;
                    std::printf("\n=== HYBRID MTP K=%d Phase Breakdown (avg over %d rounds, %d suffix-skips, %.2f tok/rd) ===\n",
                                k_prof, mp.rounds, mp.suffix_rounds, static_cast<double>(mp.emitted) * inv);
                    std::printf("  draft  (%dx MTP) : %6.3f ms\n", k_prof, mp.draft * inv);
                    std::printf("  verify (T=%d)    : %6.3f ms\n", k_prof + 1, mp.verify * inv);
                    std::printf("  mtp_kv refresh  : %6.3f ms\n", mp.mtp_kv * inv);
                    std::printf("  commit (GDN+PLE): %6.3f ms\n", mp.commit * inv);
                    std::printf("  TOTAL / round   : %6.3f ms (%.2f tok/s)\n",
                                tot, 1000.0 * (static_cast<double>(mp.emitted) * inv) / std::max(tot, 1e-6));
                }
            }
            const auto& mgen = mgen_last;
            // Per-node T=5 forward breakdown (eager events)
            runner.reset_sequence();
            runner.reset_node_timing();
            int32_t dt = 0;
            runner.forward_tokens(pids.data(), static_cast<int>(pids.size()), dt, nullptr, false, &err);
            std::vector<int32_t> t5(5, dt);
            for (int r = 0; r < 8; ++r) {
                for (int j = 0; j < 5; ++j) {
                    size_t idx = static_cast<size_t>((r * 5 + j) % std::max<size_t>(mgen.size(), 1));
                    t5[j] = mgen.empty() ? dt : mgen[idx];
                }
                runner.forward_tokens(t5.data(), 5, dt, nullptr, true, &err);
            }
            const auto& nt5 = runner.node_timing();
            if (nt5.steps > 0) {
                const double inv = 1.0 / nt5.steps;
                std::printf("\n=== Per-Node T=5 Verify Profile (avg over %d steps) ===\n", nt5.steps);
                std::printf("  embed      : %6.3f ms\n", nt5.embed * inv);
                std::printf("  ple_nvme   : %6.3f ms\n", nt5.ple_nvme * inv);
                std::printf("  ple_gpu    : %6.3f ms\n", nt5.ple_gpu * inv);
                std::printf("  hc         : %6.3f ms\n", nt5.hc * inv);
                std::printf("  gdn_proj   : %6.3f ms\n", nt5.gdn_proj * inv);
                std::printf("  gdn_rec    : %6.3f ms\n", nt5.gdn_rec * inv);
                std::printf("  qsa_proj   : %6.3f ms\n", nt5.qsa_proj * inv);
                std::printf("  qsa_attn   : %6.3f ms\n", nt5.qsa_attn * inv);
                std::printf("  moe_router : %6.3f ms\n", nt5.moe_router * inv);
                std::printf("  moe_routed : %6.3f ms\n", nt5.moe_routed * inv);
                std::printf("  moe_shared : %6.3f ms\n", nt5.moe_shared * inv);
                std::printf("  lm_head    : %6.3f ms\n", nt5.lm_head * inv);
                std::printf("  TOTAL (T=5): %6.3f ms\n", nt5.total() * inv);
            }
        }
        const auto& cnt = qwen4::exl3_counters();
        std::printf("\n[COUNTERS] gemv_fast=%llu gemm_recon_cublas=%llu moe_fused=%llu ref_fallbacks=%llu\n",
                    static_cast<unsigned long long>(cnt.gemv_fast),
                    static_cast<unsigned long long>(cnt.gemm_recon_cublas),
                    static_cast<unsigned long long>(cnt.moe_fused),
                    static_cast<unsigned long long>(cnt.ref_fallbacks));
        return 0;
    }

    const std::string prompt =
        "<|im_start|>system\nYou are an expert C++20 and CUDA systems engineer.<|im_end|>\n"
        "<|im_start|>user\nExplain how QSA block-sparse attention and Gated DeltaNet reduce KV bandwidth.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n";
    auto prompt_ids = tok.encode(prompt, true);

    // 1. Real WDDM CUDA Graph 1-way decode speed (warmup 4 steps, then time gen_tokens steps!)
    runner.reset_sequence();
    int32_t next_tok = 0;
    if (!runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), next_tok, nullptr, false, &err)) {
        std::cerr << "[FAIL] prefill: " << err << "\n";
        return 1;
    }
    std::vector<int32_t> generated = {next_tok};
    for (int w = 0; w < 4; ++w) {
        int32_t cur = generated.back();
        if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, false, &err)) {
            std::cerr << "[FAIL] warmup step " << w << ": " << err << "\n";
            return 1;
        }
        generated.push_back(next_tok);
    }

    auto t_tg0 = std::chrono::steady_clock::now();
    for (int i = 0; i < gen_tokens; ++i) {
        int32_t cur = generated.back();
        if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, false, &err)) {
            std::cerr << "[FAIL] decode step " << i << ": " << err << "\n";
            return 1;
        }
        generated.push_back(next_tok);
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
    double tps = gen_tokens / std::max(tg_s, 1e-6);
    std::printf("[DECODE 1W CUDA-GRAPH] %d tok in %.3f s (%.2f tok/s, %.2f ms/tok), Host RSS=%.1f MiB\n",
                gen_tokens, tg_s, tps, 1000.0 / std::max(tps, 1e-6), get_process_rss_mib());

    // 1b. Optional Native 1207 MTP K-draft speculative decoding bench (with full MTP prompt KV prefill + 1-round graph warmup!)
    if (mtp_k > 0) {
        // Warmup 1 round so CUDA Graph capture is excluded from steady-state tok/s (same as Plain 1W warmup!)
        {
            runner.reset_sequence();
            int32_t wtok = 0;
            if (runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), wtok, nullptr, false, &err, true)) {
                std::vector<int32_t> w_emit;
                int w_acc = 0;
                runner.decode_mtp_round(wtok, mtp_k, w_emit, w_acc, &err);
            }
        }
        runner.reset_sequence();
        int32_t mtok = 0;
        if (runner.forward_tokens(prompt_ids.data(), static_cast<int>(prompt_ids.size()), mtok, nullptr, false, &err, true)) {
            std::vector<int32_t> mtp_gen = {mtok};
            int total_acc = 0, total_prop = 0, rounds = 0;
            auto tm0 = std::chrono::steady_clock::now();
            while (static_cast<int>(mtp_gen.size()) < gen_tokens + 1) {
                std::vector<int32_t> emitted;
                int acc = 0;
                if (!runner.decode_mtp_round(mtp_gen.back(), mtp_k, emitted, acc, &err)) {
                    std::cerr << "[FAIL] MTP round: " << err << "\n";
                    break;
                }
                for (int32_t t : emitted) mtp_gen.push_back(t);
                total_acc += acc;
                total_prop += mtp_k;
                ++rounds;
            }
            auto tm1 = std::chrono::steady_clock::now();
            double mtp_s = std::chrono::duration<double>(tm1 - tm0).count();
            int n_new = static_cast<int>(mtp_gen.size()) - 1;
            double mtp_tps = n_new / std::max(mtp_s, 1e-6);
            int cmp_len = std::min(static_cast<int>(generated.size()), static_cast<int>(mtp_gen.size()));
            int mtp_match = 0;
            for (int i = 0; i < cmp_len; ++i) {
                if (generated[static_cast<size_t>(i)] == mtp_gen[static_cast<size_t>(i)]) ++mtp_match;
                else break;
            }
            std::printf("[DECODE 1W MTP K=%d] %d tok in %.3f s (%.2f tok/s, %.2f ms/tok) | accept=%d/%d (%.1f%%) | %.2f tok/round | exact_prefix=%d/%d\n",
                        mtp_k, n_new, mtp_s, mtp_tps, 1000.0 / std::max(mtp_tps, 1e-6),
                        total_acc, total_prop, 100.0 * total_acc / std::max(total_prop, 1),
                        static_cast<double>(n_new) / std::max(rounds, 1),
                        mtp_match, cmp_len);
        }
    }

    // 2. Per-node CUDA event profile (16 steps, eager path to expose exact per-node GPU ms!)
    if (profile) {
        runner.reset_node_timing();
        for (int i = 0; i < 16; ++i) {
            int32_t cur = generated.back();
            if (!runner.forward_tokens(&cur, 1, next_tok, nullptr, true, &err)) break;
            generated.push_back(next_tok);
        }
        const auto& nt = runner.node_timing();
        if (nt.steps > 0) {
            const double inv = 1.0 / nt.steps;
            std::printf("\n=== Per-Node Decode Profile (avg over %d steps) ===\n", nt.steps);
            std::printf("  embed      : %6.3f ms\n", nt.embed * inv);
            std::printf("  ple_nvme   : %6.3f ms\n", nt.ple_nvme * inv);
            std::printf("  ple_gpu    : %6.3f ms\n", nt.ple_gpu * inv);
            std::printf("  hc         : %6.3f ms\n", nt.hc * inv);
            std::printf("  gdn_proj   : %6.3f ms\n", nt.gdn_proj * inv);
            std::printf("  gdn_rec    : %6.3f ms\n", nt.gdn_rec * inv);
            std::printf("  qsa_proj   : %6.3f ms\n", nt.qsa_proj * inv);
            std::printf("  qsa_attn   : %6.3f ms\n", nt.qsa_attn * inv);
            std::printf("  moe_router : %6.3f ms\n", nt.moe_router * inv);
            std::printf("  moe_routed : %6.3f ms\n", nt.moe_routed * inv);
            std::printf("  moe_shared : %6.3f ms\n", nt.moe_shared * inv);
            std::printf("  lm_head    : %6.3f ms\n", nt.lm_head * inv);
            std::printf("  TOTAL      : %6.3f ms (%.2f tok/s)\n", nt.total() * inv, 1000.0 / (nt.total() * inv));
        }
    }

    return 0;
}
