// In-situ measurement of node Q1 (the attention projections of a prefill chunk in one launch, docs/idea-log-Q1.md):
// the prefill of one long prompt with the node off, on, off in ONE process (one load of the checkpoint), on the
// single-stream engine. The switch of the runs is mx::q1_force() (src/engine/attn_proj_stack.hpp); MX_Q1 of the
// environment is not used here, and MX_REF=1 keeps the node off in all runs.
// Usage: mx_q1_prefill --model DIR --ids IDS.json [--chunk 2048] [--tokens 67584] [--cmp-tokens 6144]
//                      [--order 010] [--attn-def 2] [--expert-weights hf|bf16|exact] [--mem-limit-gib 40]
//   time     one prefill of --tokens tokens for each character of --order (0 = node off, 1 = node on), in chunks of
//            --chunk rows; the token ids of the file are used again from the start when the file is shorter. Lines
//            "time run R q1 S pos P ms X" for the chunks at positions 0 and the last one and each chunk that starts
//            at a multiple of 16,384, and "time run R q1 S total_ms X tokens_per_s Y".
//   logits   the logits of the last row of each run must be byte-equal ("equal last_logits yes|no").
//   compare  two prefills of --cmp-tokens tokens (off, on) with the hidden state of the last row of each chunk
//            after each layer application, the sublayer dump and the logits of each chunk: all must be byte-equal
//            ("equal hidden yes|no", "equal sub yes|no", "equal chunk_logits yes|no").
//   profile  one chunk at position 0 with the profiler, off, on, off: "profile q1 S attn_proj_ms X
//            attn_proj_launches L chunk_launches N".
// Last line: "q1_prefill: PASS" (all compares equal) or "q1_prefill: FAIL". Exit code 0 or 1.
// Device memory at the defaults: about 35 GiB (the key scratch of the reference path for 67,648 positions is 13.3 GiB).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/attn_proj_stack.hpp"
#include "engine/ref_engine.hpp"
#include "io/token_file.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Args {
    std::string model, ids, order = "010", expert_weights = "hf";
    int chunk = 2048, attn_def = 2;
    int64_t tokens = 67584, cmp_tokens = 6144;
    double mem_limit = 40.0;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_q1_prefill: %s\n", msg);
    std::fprintf(stderr, "usage: mx_q1_prefill --model DIR --ids IDS.json [--chunk 2048] [--tokens 67584] [--cmp-tokens 6144] [--order 010]\n"
                         "                     [--attn-def 2] [--expert-weights hf|bf16|exact] [--mem-limit-gib 40]\n");
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage(("missing value of " + k).c_str());
            return argv[++i];
        };
        if (k == "--model") a.model = val();
        else if (k == "--ids") a.ids = val();
        else if (k == "--chunk") a.chunk = std::atoi(val().c_str());
        else if (k == "--tokens") a.tokens = std::atoll(val().c_str());
        else if (k == "--cmp-tokens") a.cmp_tokens = std::atoll(val().c_str());
        else if (k == "--order") a.order = val();
        else if (k == "--attn-def") a.attn_def = std::atoi(val().c_str());
        else if (k == "--expert-weights") a.expert_weights = val();
        else if (k == "--mem-limit-gib") a.mem_limit = std::atof(val().c_str());
        else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty() || a.ids.empty()) usage("--model and --ids are necessary");
    if (a.chunk < 1 || a.tokens < 1 || a.cmp_tokens < 0 || a.order.empty()) usage("bad number");
    for (char c : a.order)
        if (c != '0' && c != '1') usage("--order must hold the characters 0 and 1 only");
    if (a.attn_def < 1 || a.attn_def > 3) usage("--attn-def must be 1, 2 or 3");   // A3v3 hook: 3
    return a;
}

bool same(const std::vector<float>& x, const std::vector<float>& y) {
    return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const std::vector<int32_t> file = mx::read_token_file(a.ids);
        if (file.empty()) usage("no token ids");
        const int64_t T = std::max(a.tokens, a.cmp_tokens);
        std::vector<int32_t> ids(static_cast<size_t>(T));
        for (int64_t i = 0; i < T; ++i) ids[static_cast<size_t>(i)] = file[static_cast<size_t>(i) % file.size()];

        mx::EngineOptions opt;
        opt.model_dir = a.model;
        opt.max_ctx = T + 64;
        opt.max_chunk = a.chunk;
        opt.attn_def = a.attn_def;
        opt.mem_limit_gib = a.mem_limit;
        if (a.expert_weights == "hf") opt.expert_weights = mx::ExpertWeightDef::kHfLoader;
        else if (a.expert_weights == "bf16") opt.expert_weights = mx::ExpertWeightDef::kBf16;
        else if (a.expert_weights == "exact") opt.expert_weights = mx::ExpertWeightDef::kExact;
        else usage("--expert-weights must be hf, bf16 or exact");
        const auto tl = Clock::now();
        mx::RefEngine eng(opt);
        std::printf("engine: load_ms %.0f alloc_gib %.2f chunk %d tokens %lld attn_def %d expert_weights %s file_ids %zu\n", ms_since(tl), eng.engine_alloc_gib(),
                    a.chunk, static_cast<long long>(a.tokens), a.attn_def, a.expert_weights.c_str(), file.size());
        const int V = mx::Model::kVocab;
        bool ok = true;

        // Warm-up (first touch of the buffers, both paths).
        for (int s = 0; s < 2; ++s) {
            mx::q1_force() = s;
            eng.reset();
            eng.forward(ids.data(), static_cast<int>(std::min<int64_t>(a.chunk, T)), mx::RefEngine::kNoLogits);
        }

        // 1. Timed prefills.
        std::vector<std::vector<float>> last;
        std::vector<std::vector<double>> chunk_ms;
        for (size_t r = 0; r < a.order.size(); ++r) {
            const int s = a.order[r] - '0';
            mx::q1_force() = s;
            eng.reset();
            std::vector<double> ms;
            std::vector<float> lg(static_cast<size_t>(V));
            const auto t0 = Clock::now();
            for (int64_t p = 0; p < a.tokens; p += a.chunk) {
                const int rows = static_cast<int>(std::min<int64_t>(a.chunk, a.tokens - p));
                const bool end = p + rows == a.tokens;
                const auto tc = Clock::now();
                const float* l = eng.forward(ids.data() + p, rows, end ? mx::RefEngine::kLastRow : mx::RefEngine::kNoLogits);
                ms.push_back(ms_since(tc));
                if (end) std::memcpy(lg.data(), l, static_cast<size_t>(V) * sizeof(float));
            }
            const double total = ms_since(t0);
            for (size_t c = 0; c < ms.size(); ++c) {
                const int64_t p = static_cast<int64_t>(c) * a.chunk;
                if (c == 0 || c + 1 == ms.size() || p % 16384 == 0)
                    std::printf("time run %zu q1 %d pos %lld ms %.2f\n", r, s, static_cast<long long>(p), ms[c]);
            }
            std::printf("time run %zu q1 %d total_ms %.1f tokens_per_s %.1f\n", r, s, total, 1000.0 * static_cast<double>(a.tokens) / total);
            last.push_back(lg);
            chunk_ms.push_back(ms);
        }
        // Summary of the timed runs: the least time of each state for the first chunk, the last chunk and the sum.
        for (int which = 0; which < 3; ++which) {
            double best[2] = {-1.0, -1.0};
            for (size_t r = 0; r < a.order.size(); ++r) {
                const std::vector<double>& ms = chunk_ms[r];
                double v = 0.0;
                if (which == 0) v = ms.front();
                else if (which == 1) v = ms.back();
                else for (double x : ms) v += x;
                double& b = best[a.order[r] - '0'];
                b = (b < 0.0 || v < b) ? v : b;
            }
            static const char* names[3] = {"first_chunk", "last_chunk", "all_chunks"};
            if (best[0] >= 0.0 && best[1] >= 0.0)
                std::printf("summary %s off_ms %.2f on_ms %.2f saved_ms %.2f ratio %.4f\n", names[which], best[0], best[1], best[0] - best[1], best[0] / best[1]);
        }
        bool eq = true;
        for (size_t r = 1; r < last.size(); ++r) eq = eq && same(last[0], last[r]);
        std::printf("equal last_logits %s (%zu runs, %lld tokens)\n", eq ? "yes" : "no", last.size(), static_cast<long long>(a.tokens));
        ok = ok && eq;

        // 2. Compare prefills with dumps.
        if (a.cmp_tokens > 0) {
            std::vector<float> hidden[2], sub[2], logits[2];
            for (int s = 0; s < 2; ++s) {
                mx::q1_force() = s;
                eng.reset();
                eng.set_hidden_dump(&hidden[s]);
                eng.set_sub_dump(&sub[s]);
                for (int64_t p = 0; p < a.cmp_tokens; p += a.chunk) {
                    const int rows = static_cast<int>(std::min<int64_t>(a.chunk, a.cmp_tokens - p));
                    const float* l = eng.forward(ids.data() + p, rows, mx::RefEngine::kLastRow);
                    logits[s].insert(logits[s].end(), l, l + V);
                }
                eng.set_hidden_dump(nullptr);
                eng.set_sub_dump(nullptr);
            }
            const bool eh = same(hidden[0], hidden[1]) && !hidden[0].empty();
            const bool es = same(sub[0], sub[1]) && !sub[0].empty();
            const bool el = same(logits[0], logits[1]) && !logits[0].empty();
            std::printf("equal hidden %s (%zu values)\n", eh ? "yes" : "no", hidden[0].size());
            std::printf("equal sub %s (%zu values)\n", es ? "yes" : "no", sub[0].size());
            std::printf("equal chunk_logits %s (%zu values)\n", el ? "yes" : "no", logits[0].size());
            ok = ok && eh && es && el;
        }

        // 3. Profile of one chunk at position 0.
        mx::Profile& prof = eng.profile();
        for (int s : {0, 1, 0}) {
            mx::q1_force() = s;
            eng.reset();
            prof.clear();
            prof.enabled = true;
            eng.forward(ids.data(), static_cast<int>(std::min<int64_t>(a.chunk, T)), mx::RefEngine::kNoLogits);
            prof.enabled = false;
            double ms = 0.0;
            uint64_t launches = 0;
            for (int v = 0; v <= mx::Model::kVisits; ++v) {
                ms += prof.ms[v][mx::kNodeAttnProj];
                launches += prof.launches[v][mx::kNodeAttnProj];
            }
            std::printf("profile q1 %d attn_proj_ms %.3f attn_proj_launches %llu chunk_launches %llu chunk_nodes_ms %.2f\n", s, ms,
                        static_cast<unsigned long long>(launches), static_cast<unsigned long long>(prof.total_launches()), prof.total_ms());
        }
        mx::q1_force() = -1;
        std::printf("q1_prefill: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 3;
    }
}
