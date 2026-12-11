// In-situ timing of node N8 (the attention kernel of the local layers, version 2 of the attention numerics):
// the prefill of one long prompt in chunks, with the switch MX_N8 off / on / off, one engine per pass.
// Usage: mx_n8_insitu --model DIR --ids FILE [--chunk 2048] [--tokens 67584] [--reps 2] [--mem-limit-gib 40]
//                     [--passes 0,1,0]
// The token ids are used again from the start when the file is too short. Each pass: one warm-up chunk, then
// `reps` prefills of `tokens` tokens (each chunk timed; the forward call ends with a device synchronisation),
// then one decode row with logits. One JSON line per pass: the minimum time of each chunk over the repeats, the
// chunk times at the positions 0, 16,384, 32,768 and 65,536 (when the prompt has them), the sum, a hash of the
// logits of the decode row, and the other compute processes on the card before and after the pass.
// The last line "n8_insitu logits_equal=1|0" says if the logits of all passes have the same bytes. Exit code 1
// when they differ. Run it under the exclusive card lock. MX_FAST_STATS=1 adds the counter lines of each engine.
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "engine/ref_engine.hpp"
#include "io/token_file.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// Other compute processes on the card: "pid,MiB;..." without this process.
std::string other_apps() {
    std::string out;
    FILE* f = popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!f) return "?";
    char line[256];
    const long me = static_cast<long>(getpid());
    while (fgets(line, sizeof(line), f)) {
        if (std::strtol(line, nullptr, 10) == me) continue;
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
        for (char& c : s)
            if (c == ' ') c = '_';
        out += s + ";";
    }
    pclose(f);
    return out;
}
uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, ids_path, passes = "0,1,0";
    int chunk = 2048, reps = 2;
    long tokens = 67584;
    double mem = 40.0;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value of %s\n", k.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--model") model = val();
        else if (k == "--ids") ids_path = val();
        else if (k == "--chunk") chunk = std::atoi(val().c_str());
        else if (k == "--tokens") tokens = std::atol(val().c_str());
        else if (k == "--reps") reps = std::atoi(val().c_str());
        else if (k == "--mem-limit-gib") mem = std::atof(val().c_str());
        else if (k == "--passes") passes = val();
        else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    if (model.empty() || ids_path.empty() || chunk < 1 || tokens < chunk || reps < 1) {
        std::fprintf(stderr, "usage: mx_n8_insitu --model DIR --ids FILE [--chunk C] [--tokens N] [--reps K] [--mem-limit-gib X] [--passes 0,1,0]\n");
        return 2;
    }
    int rc = 0;
    try {
        const std::vector<int32_t> ids0 = mx::read_token_file(ids_path);
        if (ids0.empty()) throw std::runtime_error("empty token file");
        std::vector<int32_t> ids = ids0;
        while (static_cast<long>(ids.size()) < tokens + 1) ids.insert(ids.end(), ids0.begin(), ids0.end());
        setenv("MX_LOGIT_ROWS", "1", 1);   // a prefill needs the logits of one row
        const long nchunks = tokens / chunk;
        std::vector<uint64_t> hashes;
        for (char pc : passes) {
            if (pc != '0' && pc != '1') continue;
            const char sw[2] = {pc, 0};
            setenv("MX_N8", sw, 1);
            mx::EngineOptions opt;
            opt.model_dir = model;
            opt.max_chunk = chunk;
            opt.max_ctx = nchunks * chunk + 64;
            opt.mem_limit_gib = mem;
            opt.attn_def = 2;
            mx::RefEngine eng(opt);
            eng.forward(ids.data(), chunk, mx::RefEngine::kNoLogits);   // warm-up
            const std::string before = other_apps();
            std::vector<double> best(static_cast<size_t>(nchunks), 1e30);
            for (int r = 0; r < reps; ++r) {
                eng.reset();
                for (long c = 0; c < nchunks; ++c) {
                    const auto t0 = Clock::now();
                    eng.forward(ids.data() + c * chunk, chunk, mx::RefEngine::kNoLogits);
                    best[static_cast<size_t>(c)] = std::min(best[static_cast<size_t>(c)], ms_since(t0));
                }
            }
            const float* lg = eng.forward(&ids[static_cast<size_t>(nchunks * chunk)], 1, mx::RefEngine::kLastRow);
            const uint64_t h = lg ? fnv(lg, static_cast<size_t>(mx::Model::kVocab) * sizeof(float)) : 0;
            hashes.push_back(h);
            const std::string after = other_apps();
            double sum = 0.0;
            for (double t : best) sum += t;
            std::printf("{\"n8_insitu\": 1, \"MX_N8\": %c, \"chunk\": %d, \"chunks\": %ld, \"reps\": %d, \"sum_ms\": %.3f", pc, chunk, nchunks, reps, sum);
            for (long p : {0L, 16384L, 32768L, 65536L}) {
                const long c = p / chunk;
                if (p % chunk == 0 && c < nchunks) std::printf(", \"ms_at_%ld\": %.3f", p, best[static_cast<size_t>(c)]);
            }
            std::printf(", \"logits_hash\": \"%016llx\", \"clean\": %s, \"before\": \"%s\", \"after\": \"%s\", \"chunk_ms\": [",
                        static_cast<unsigned long long>(h), before.empty() && after.empty() ? "true" : "false", before.c_str(), after.c_str());
            for (size_t i = 0; i < best.size(); ++i) std::printf("%s%.3f", i ? ", " : "", best[i]);
            std::printf("]}\n");
            std::fflush(stdout);
        }
        bool same = !hashes.empty();
        for (uint64_t h : hashes) same = same && h == hashes[0] && h != 0;
        std::printf("n8_insitu logits_equal=%d passes=%zu\n", same ? 1 : 0, hashes.size());
        rc = same ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("n8_insitu error: %s\n", e.what());
        rc = 3;
    }
    return rc;
}
