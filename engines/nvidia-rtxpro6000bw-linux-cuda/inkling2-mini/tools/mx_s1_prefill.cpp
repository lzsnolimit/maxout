// In-situ measurement of prefill node S1 (docs/idea-log-S1.md): the prefill of one long prompt on the multi-stream
// engine with each chunk size of a list, in ONE process (one load of the checkpoint), and the bits of the last
// logit row of each run.
// Usage: mx_s1_prefill --model DIR --ids IDS.json [--tokens 67584] [--chunks 2048,4096,2048] [--attn-def 2]
//                      [--expert-weights hf|bf16|exact] [--mem-limit-gib 60] [--no-warm]
//   The engine has one slot with BatchOptions::max_chunk = the smallest chunk of the list and
//   BatchOptions::idle_chunk = true, so the larger chunks need MX_S1_SCRATCH=1 and MX_S1_CHUNK >= the largest chunk
//   (the defaults give 4096). The token ids of the file are used again from the start when the file is shorter.
//   Lines:
//     "memory: ..."            the memory report of the engine
//     "{"mx_s1_stats": ...}"   the plan of the node (before the runs) and its counters (after the runs)
//     "time run R chunk C pos P rows N ms X"      the first chunk, the last chunk and each chunk of the two windows
//     "run R chunk C total_ms X tokens_per_s Y ms_per_2048 Z w0_ms_per_2048 A w1_ms_per_2048 B fnv1a H"
//        window = W rows, W = the largest chunk of the list: w0 = positions 0 .. W - 1, w1 = the last W rows before
//        the tail that start at a multiple of W (61,440 .. 65,535 for 67,584 tokens and W = 4096); -1 when the
//        chunks of the run do not start and end at the window bounds
//     "summary NAME small_chunk C1 ms X big_chunk C2 ms Y saved_ms Z"   the least value of each chunk size, ms for
//        each 2,048 rows, for all rows, w0 and w1 (only when the list has two different sizes)
//     "equal last_logits yes|no"   the last logit row of each run has the same bytes
//   Last line: "s1_prefill: PASS" (the logit rows are equal) or "s1_prefill: FAIL". Exit code 0 or 1.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/batch_engine.hpp"
#include "io/token_file.hpp"
#include "sched/engine.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Args {
    std::string model, ids, expert_weights = "hf";
    std::vector<int> chunks = {2048, 4096, 2048};
    int attn_def = 2;
    int64_t tokens = 67584;
    double mem_limit = 60.0;
    bool warm = true;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_s1_prefill: %s\n", msg);
    std::fprintf(stderr, "usage: mx_s1_prefill --model DIR --ids IDS.json [--tokens 67584] [--chunks 2048,4096,2048] [--attn-def 2]\n"
                         "                     [--expert-weights hf|bf16|exact] [--mem-limit-gib 60] [--no-warm]\n");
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
        else if (k == "--tokens") a.tokens = std::atoll(val().c_str());
        else if (k == "--attn-def") a.attn_def = std::atoi(val().c_str());
        else if (k == "--expert-weights") a.expert_weights = val();
        else if (k == "--mem-limit-gib") a.mem_limit = std::atof(val().c_str());
        else if (k == "--no-warm") a.warm = false;
        else if (k == "--chunks") {
            a.chunks.clear();
            const std::string v = val();
            for (size_t at = 0; at <= v.size();) {
                const size_t e = std::min(v.find(',', at), v.size());
                const int c = std::atoi(v.substr(at, e - at).c_str());
                if (c < 1) usage("--chunks must be a list of positive row counts");
                a.chunks.push_back(c);
                at = e + 1;
            }
        } else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty() || a.ids.empty()) usage("--model and --ids are required");
    if (a.tokens < 1 || a.chunks.empty() || (a.attn_def != 1 && a.attn_def != 2)) usage("bad --tokens, --chunks or --attn-def");
    return a;
}

// Sum of the times of the chunks that cover the positions w0 .. w0 + W - 1, or -1 when no chunk starts at w0 or no
// chunk ends at w0 + W.
double window_ms(const std::vector<double>& ms, int chunk, int64_t tokens, int64_t w0, int64_t W) {
    if (w0 < 0 || w0 + W > tokens || w0 % chunk != 0 || (w0 + W) % chunk != 0) return -1.0;
    double s = 0.0;
    for (int64_t p = w0; p < w0 + W; p += chunk) s += ms[static_cast<size_t>(p / chunk)];
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const std::vector<int32_t> file = mx::read_token_file(a.ids);
        if (file.empty()) usage("no token ids");
        std::vector<int32_t> ids(static_cast<size_t>(a.tokens));
        for (int64_t i = 0; i < a.tokens; ++i) ids[static_cast<size_t>(i)] = file[static_cast<size_t>(i) % file.size()];
        const int cmin = *std::min_element(a.chunks.begin(), a.chunks.end()), cmax = *std::max_element(a.chunks.begin(), a.chunks.end());

        mx::BatchOptions bo;
        bo.model_dir = a.model;
        bo.streams = 1;
        bo.stream_ctx = a.tokens;
        bo.max_chunk = cmin;
        bo.idle_chunk = true;
        bo.attn_def = a.attn_def;
        bo.mem_limit_gib = a.mem_limit;
        if (a.expert_weights == "hf") bo.expert_weights = mx::ExpertWeightDef::kHfLoader;
        else if (a.expert_weights == "bf16") bo.expert_weights = mx::ExpertWeightDef::kBf16;
        else if (a.expert_weights == "exact") bo.expert_weights = mx::ExpertWeightDef::kExact;
        else usage("--expert-weights must be hf, bf16 or exact");
        const auto tl = Clock::now();
        mx::BatchEngine eng(bo);
        const mx::BatchMemReport m = eng.memory();
        std::printf("engine: load_ms %.0f tokens %lld attn_def %d expert_weights %s file_ids %zu max_chunk %d idle_chunk %d\n", ms_since(tl),
                    static_cast<long long>(a.tokens), a.attn_def, a.expert_weights.c_str(), file.size(), cmin, eng.idle_chunk());
        std::printf("memory: weights_gib=%.3f work_gib=%.3f slabs_gib=%.3f pool_gib=%.3f total_gib=%.3f card_used_gib=%.3f pool_tokens=%lld stream_ctx=%lld backend=%s\n",
                    m.weights_gib, m.work_gib, m.slabs_gib, m.pool_gib, m.total_gib, m.card_used_gib, static_cast<long long>(m.pool_tokens),
                    static_cast<long long>(m.stream_ctx), m.mapped_pages ? "mapped" : "fixed");
        std::printf("%s\n", eng.s1_stats().c_str());
        if (cmax > std::max(cmin, eng.idle_chunk())) {
            std::printf("the engine does not take chunks of %d rows (MX_S1_SCRATCH, MX_S1_CHUNK; see the line above)\ns1_prefill: FAIL\n", cmax);
            return 1;
        }
        const int V = mx::Model::kVocab;

        // One prefill of n tokens in chunks of `chunk` rows on slot 0; the slot is released at the end.
        auto prefill = [&](int64_t n, int chunk, std::vector<double>* ms, std::vector<float>* lg) {
            if (!eng.open(0, n)) throw std::runtime_error("the KV pool refuses the stream");
            for (int64_t p = 0; p < n; p += chunk) {
                const int rows = static_cast<int>(std::min<int64_t>(chunk, n - p));
                const bool end = p + rows == n;
                const auto tc = Clock::now();
                const float* l = eng.prefill_chunk(0, ids.data() + p, rows, end && lg != nullptr);
                if (ms) ms->push_back(ms_since(tc));
                if (end && lg) lg->assign(l, l + V);
            }
            eng.release(0);
        };
        // Warm-up: the first use of each kernel shape and of the pool pages.
        if (a.warm)
            for (int c : {cmin, cmax}) prefill(std::min<int64_t>(a.tokens, 2 * static_cast<int64_t>(cmax)), c, nullptr, nullptr);

        const int64_t W = cmax;
        const int64_t w1 = a.tokens >= 2 * W ? ((a.tokens - 1) / W - 1) * W : -1;
        std::vector<std::vector<float>> last;
        std::vector<double> all_v, w0_v, w1_v;
        for (size_t r = 0; r < a.chunks.size(); ++r) {
            const int c = a.chunks[r];
            std::vector<double> ms;
            std::vector<float> lg;
            const auto t0 = Clock::now();
            prefill(a.tokens, c, &ms, &lg);
            const double total = ms_since(t0);
            for (size_t i = 0; i < ms.size(); ++i) {
                const int64_t p = static_cast<int64_t>(i) * c;
                if (i == 0 || i + 1 == ms.size() || p < W || (w1 >= 0 && p >= w1 && p < w1 + W))
                    std::printf("time run %zu chunk %d pos %lld rows %lld ms %.2f\n", r, c, static_cast<long long>(p),
                                static_cast<long long>(std::min<int64_t>(c, a.tokens - p)), ms[i]);
            }
            double sum = 0.0;
            for (double x : ms) sum += x;
            const double per = 2048.0 / static_cast<double>(W);
            const double v0 = window_ms(ms, c, a.tokens, 0, W), v1 = window_ms(ms, c, a.tokens, w1, W);
            all_v.push_back(sum * 2048.0 / static_cast<double>(a.tokens));
            w0_v.push_back(v0 < 0 ? -1.0 : v0 * per);
            w1_v.push_back(v1 < 0 ? -1.0 : v1 * per);
            std::printf("run %zu chunk %d total_ms %.1f tokens_per_s %.1f ms_per_2048 %.2f w0_ms_per_2048 %.2f w1_ms_per_2048 %.2f fnv1a %016llx\n", r, c, total,
                        1000.0 * static_cast<double>(a.tokens) / total, all_v.back(), w0_v.back(), w1_v.back(),
                        static_cast<unsigned long long>(mx::fnv1a_bytes(lg.data(), lg.size() * sizeof(float))));
            last.push_back(lg);
        }
        if (cmin != cmax) {
            const std::vector<double>* sets[3] = {&all_v, &w0_v, &w1_v};
            static const char* names[3] = {"all_rows", "window_at_0", "window_before_tail"};
            for (int which = 0; which < 3; ++which) {
                double best[2] = {-1.0, -1.0};   // [0] the smallest chunk, [1] the largest chunk
                for (size_t r = 0; r < a.chunks.size(); ++r) {
                    const double v = (*sets[which])[r];
                    if (v < 0 || (a.chunks[r] != cmin && a.chunks[r] != cmax)) continue;
                    double& b = best[a.chunks[r] == cmax ? 1 : 0];
                    b = (b < 0 || v < b) ? v : b;
                }
                if (best[0] >= 0 && best[1] >= 0)
                    std::printf("summary %s small_chunk %d ms %.2f big_chunk %d ms %.2f saved_ms %.2f\n", names[which], cmin, best[0], cmax, best[1], best[0] - best[1]);
                else std::printf("summary %s not_available\n", names[which]);
            }
        }
        bool eq = true;
        for (size_t r = 1; r < last.size(); ++r)
            eq = eq && last[r].size() == last[0].size() && std::memcmp(last[r].data(), last[0].data(), last[0].size() * sizeof(float)) == 0;
        std::printf("equal last_logits %s (%zu runs, %lld tokens)\n", eq ? "yes" : "no", last.size(), static_cast<long long>(a.tokens));
        std::printf("%s\n", eng.s1_stats().c_str());
        std::printf("s1_prefill: %s\n", eq ? "PASS" : "FAIL");
        return eq ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_s1_prefill: %s\n", e.what());
        std::printf("s1_prefill: FAIL\n");
        return 1;
    }
}
