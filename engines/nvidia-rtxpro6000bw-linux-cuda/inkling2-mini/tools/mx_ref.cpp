// CLI of the reference path: loader checksum, logit dump, greedy generation, node profile, GEMM self test.
// Usage: mx_ref --model DIR [--max-ctx N] [--chunk N] [--scalar-gemm] [--expert-weights hf|bf16|exact] [--mem-limit-gib X] MODE
//   --expert-weights: definition of the NVFP4 expert weight (docs/ARCHITECTURE.md section 5). hf (default): the value
//   that the transformers loader stores; bf16: bf16(inner x amax / denominator); exact: the outer scale in FP32.
//   --checksum [--checksum-out FILE]
//   --gemm-selftest
//   --dump-logits IDS --out FILE.npz [--topk 64] [--limit N] [--dump-hidden]
//   --generate IDS --n N [--out-ids FILE]
//   --profile IDS [--rounds N] [--profile-json FILE]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "engine/ref_engine.hpp"
#include "io/npz_writer.hpp"
#include "io/token_file.hpp"
#include "io/topk.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Args {
    std::string model, ids, out, out_ids, checksum_out, profile_json;
    int64_t max_ctx = 8192;
    int chunk = 256, topk = 64, n = 32, rounds = 8;
    int64_t limit = -1;
    double mem_limit = 30.0;
    std::string expert_weights = "hf";
    int attn_def = 1;
    bool scalar = false, checksum = false, selftest = false, dump = false, generate = false, profile = false, hidden = false;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_ref: %s\n", msg);
    std::fprintf(stderr,
                 "usage: mx_ref --model DIR [--max-ctx N] [--chunk N] [--scalar-gemm] [--expert-weights hf|bf16|exact]\n"
                 "              [--mem-limit-gib X] [--attn-def 1|2|3]\n"
                 "  --checksum [--checksum-out FILE] | --gemm-selftest |\n"
                 "  --dump-logits IDS --out FILE.npz [--topk 64] [--limit N] [--dump-hidden] |\n"
                 "  --generate IDS --n N [--out-ids FILE] | --profile IDS [--rounds N] [--profile-json FILE]\n");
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
        else if (k == "--max-ctx") a.max_ctx = std::atoll(val().c_str());
        else if (k == "--chunk") a.chunk = std::atoi(val().c_str());
        else if (k == "--mem-limit-gib") a.mem_limit = std::atof(val().c_str());
        else if (k == "--scalar-gemm") a.scalar = true;
        else if (k == "--expert-weights") a.expert_weights = val();
        else if (k == "--attn-def") a.attn_def = std::atoi(val().c_str());
        else if (k == "--round-expert-weights") a.expert_weights = "bf16";   // earlier name of --expert-weights bf16
        else if (k == "--checksum") a.checksum = true;
        else if (k == "--checksum-out") a.checksum_out = val();
        else if (k == "--gemm-selftest") a.selftest = true;
        else if (k == "--dump-logits") { a.dump = true; a.ids = val(); }
        else if (k == "--out") a.out = val();
        else if (k == "--topk") a.topk = std::atoi(val().c_str());
        else if (k == "--limit") a.limit = std::atoll(val().c_str());
        else if (k == "--dump-hidden") a.hidden = true;
        else if (k == "--generate") { a.generate = true; a.ids = val(); }
        else if (k == "--n") a.n = std::atoi(val().c_str());
        else if (k == "--out-ids") a.out_ids = val();
        else if (k == "--profile") { a.profile = true; a.ids = val(); }
        else if (k == "--rounds") a.rounds = std::atoi(val().c_str());
        else if (k == "--profile-json") a.profile_json = val();
        else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty()) usage("--model is necessary");
    if (a.checksum + a.selftest + a.dump + a.generate + a.profile != 1) usage("give exactly one mode");
    if (a.dump && a.out.empty()) usage("--dump-logits needs --out");
    if (a.chunk < 1 || a.topk < 1 || a.n < 0 || a.rounds < 1) usage("bad number");
    return a;
}

int run_checksum(mx::RefEngine& eng, const Args& a) {
    const auto t0 = Clock::now();
    mx::ChecksumReport r = eng.checksum_all(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    if (!a.checksum_out.empty()) {
        std::ofstream f(a.checksum_out);
        for (const auto& l : r.lines) f << l << "\n";
    }
    int shown = 0;
    std::string last_dtype;
    for (const auto& l : r.lines) {
        // Show the first tensor of each run of one dtype, and each difference.
        const size_t s1 = l.find(' '), s2 = l.find(' ', s1 + 1);
        const std::string dt = l.substr(s1 + 1, s2 - s1 - 1);
        const bool diff = l.size() >= 4 && l.compare(l.size() - 4, 4, "DIFF") == 0;
        if (diff || (dt != last_dtype && shown < 40)) {
            std::printf("%s\n", l.c_str());
            ++shown;
        }
        last_dtype = dt;
    }
    std::printf("checksum: tensors=%d bytes=%llu mismatches=%d time_ms=%.0f result=%s\n", r.tensors, static_cast<unsigned long long>(r.bytes),
                r.mismatches, ms_since(t0), r.mismatches == 0 ? "PASS" : "FAIL");
    return r.mismatches == 0 ? 0 : 1;
}

int run_selftest(mx::RefEngine& eng) {
    mx::GemmSelfTest r = eng.gemm_self_test();
    const bool ok = r.max_rel_diff_vs_scalar < 1e-5 && r.row_position_diffs == 0 && r.col_position_diffs == 0;
    std::printf("gemm_selftest: values=%lld max_rel_diff_vs_scalar=%.3e row_position_diffs=%lld col_position_diffs=%lld result=%s\n",
                static_cast<long long>(r.values), r.max_rel_diff_vs_scalar, static_cast<long long>(r.row_position_diffs),
                static_cast<long long>(r.col_position_diffs), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int run_dump(mx::RefEngine& eng, const Args& a) {
    std::vector<int32_t> ids = mx::read_token_file(a.ids);
    if (a.limit >= 0 && static_cast<int64_t>(ids.size()) > a.limit) ids.resize(static_cast<size_t>(a.limit));
    if (ids.empty()) usage("no token ids");
    const int V = mx::Model::kVocab, K = std::min(a.topk, V);
    const size_t T = ids.size();
    std::vector<int32_t> top_idx(T * static_cast<size_t>(K));
    std::vector<float> top_logit(T * static_cast<size_t>(K)), lse(T), last(static_cast<size_t>(V));
    std::vector<float> hidden;
    std::vector<int32_t> hidden_pos;
    std::vector<float> sub;
    if (a.hidden) eng.set_hidden_dump(&hidden);
    if (a.hidden) eng.set_sub_dump(&sub);
    eng.reset();
    const auto t0 = Clock::now();
    for (size_t p = 0; p < T; p += static_cast<size_t>(a.chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(a.chunk), T - p));
        const float* lg = eng.forward(ids.data() + p, rows, mx::RefEngine::kAllRows);
        for (int r = 0; r < rows; ++r) {
            const float* row = lg + static_cast<size_t>(r) * V;
            const std::vector<int32_t> idx = mx::topk_indices(row, V, K);
            for (int k = 0; k < K; ++k) {
                top_idx[(p + r) * K + k] = idx[k];
                top_logit[(p + r) * K + k] = row[idx[k]];
            }
            lse[p + r] = static_cast<float>(mx::log_sum_exp(row, V));
        }
        if (p + rows == T) memcpy(last.data(), lg + static_cast<size_t>(rows - 1) * V, static_cast<size_t>(V) * 4);
        hidden_pos.push_back(static_cast<int32_t>(p + rows - 1));
    }
    const double ms = ms_since(t0);
    mx::NpzWriter w(a.out);
    w.add_i32("tokens", {static_cast<int64_t>(T)}, ids.data(), T);
    w.add_i32("topk_idx", {static_cast<int64_t>(T), K}, top_idx.data(), top_idx.size());
    w.add_f32("topk_logit", {static_cast<int64_t>(T), K}, top_logit.data(), top_logit.size());
    w.add_f32("lse", {static_cast<int64_t>(T)}, lse.data(), lse.size());
    w.add_f32("last_logits", {V}, last.data(), last.size());
    if (a.hidden) {
        const int64_t per = mx::Model::kVisits + 2;
        w.add_f32("hidden_last", {static_cast<int64_t>(hidden_pos.size()), per, mx::Model::kHidden}, hidden.data(), hidden.size());
        w.add_i32("hidden_pos", {static_cast<int64_t>(hidden_pos.size())}, hidden_pos.data(), hidden_pos.size());
        w.add_f32("sub_last", {static_cast<int64_t>(hidden_pos.size()), mx::Model::kVisits, 5, mx::Model::kHidden}, sub.data(), sub.size());
    }
    char meta[512];
    std::snprintf(meta, sizeof(meta),
                  "{\"format\": \"mx-logit-dump-1\", \"producer\": \"mx_ref\", \"path\": \"reference path, BF16 activations, expert weights %s, attention definition %d\", "
                  "\"vocab\": %d, \"topk\": %d, \"chunk\": %d, \"gemm\": \"%s\", \"logits\": \"soft-capped FP32\"}",
                  a.expert_weights.c_str(), a.attn_def, V, K, a.chunk, a.scalar ? "scalar" : "tensor-core");
    w.add_text("meta", meta);
    w.close();
    std::printf("dump_logits: tokens=%zu chunk=%d topk=%d wall_ms=%.0f tokens_per_s=%.1f out=%s mxfp8_inexact=%llu\n", T, a.chunk, K, ms,
                1000.0 * static_cast<double>(T) / ms, a.out.c_str(), static_cast<unsigned long long>(eng.mxfp8_inexact()));
    return 0;
}

int run_generate(mx::RefEngine& eng, const Args& a) {
    std::vector<int32_t> ids = mx::read_token_file(a.ids);
    if (a.limit >= 0 && static_cast<int64_t>(ids.size()) > a.limit) ids.resize(static_cast<size_t>(a.limit));
    if (ids.empty()) usage("no token ids");
    const int V = mx::Model::kVocab;
    eng.reset();
    const auto t0 = Clock::now();
    const float* lg = nullptr;
    for (size_t p = 0; p < ids.size(); p += static_cast<size_t>(a.chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(a.chunk), ids.size() - p));
        const bool last = p + rows == ids.size();
        lg = eng.forward(ids.data() + p, rows, last ? mx::RefEngine::kLastRow : mx::RefEngine::kNoLogits);
    }
    const double prefill_ms = ms_since(t0);
    std::vector<int32_t> out;
    const auto t1 = Clock::now();
    for (int i = 0; i < a.n; ++i) {
        const int32_t tok = mx::argmax_lowest(lg, V);
        out.push_back(tok);
        if (i + 1 < a.n) lg = eng.forward(&tok, 1, mx::RefEngine::kLastRow);
    }
    const double decode_ms = ms_since(t1);
    std::printf("generated_ids:");
    for (int32_t t : out) std::printf(" %d", t);
    std::printf("\n");
    if (!a.out_ids.empty()) {
        std::ofstream f(a.out_ids);
        for (size_t i = 0; i < out.size(); ++i) f << (i ? " " : "") << out[i];
        f << "\n";
    }
    const int rounds = a.n > 1 ? a.n - 1 : 0;
    std::printf("generate: prompt_tokens=%zu prefill_ms=%.1f prefill_tokens_per_s=%.1f new_tokens=%d decode_rounds=%d decode_ms=%.1f "
                "decode_tokens_per_s=%.2f\n",
                ids.size(), prefill_ms, 1000.0 * static_cast<double>(ids.size()) / prefill_ms, a.n, rounds, decode_ms,
                rounds ? 1000.0 * rounds / decode_ms : 0.0);
    return 0;
}

void print_profile(const char* title, const mx::Profile& p, double profiled_wall_ms, double unprofiled_wall_ms, int rounds, std::string* json) {
    double node_ms[mx::kNodeCount] = {};
    uint64_t node_launch[mx::kNodeCount] = {};
    for (int v = 0; v <= mx::Model::kVisits; ++v)
        for (int n = 0; n < mx::kNodeCount; ++n) {
            node_ms[n] += p.ms[v][n];
            node_launch[n] += p.launches[v][n];
        }
    const double sum = p.total_ms();
    const double host = profiled_wall_ms - sum;
    std::printf("== %s (mean of %d round%s; times with a device synchronisation before and after each node group)\n", title, rounds,
                rounds == 1 ? "" : "s");
    std::printf("%-18s %12s %8s %10s\n", "node", "ms", "share", "launches");
    for (int n = 0; n < mx::kNodeCount; ++n)
        std::printf("%-18s %12.3f %7.1f%% %10.1f\n", mx::node_name(n), node_ms[n] / rounds, 100.0 * node_ms[n] / profiled_wall_ms,
                    static_cast<double>(node_launch[n]) / rounds);
    std::printf("%-18s %12.3f %7.1f%% %10s\n", "host_between_nodes", host / rounds, 100.0 * host / profiled_wall_ms, "-");
    std::printf("%-18s %12.3f %8s %10.1f\n", "profiled_wall", profiled_wall_ms / rounds, "", static_cast<double>(p.total_launches()) / rounds);
    std::printf("%-18s %12.3f\n", "unprofiled_wall", unprofiled_wall_ms / rounds);
    std::printf("sum_check: nodes_plus_host / unprofiled_wall = %.3f ; device_to_host_copies_per_round = %.1f\n",
                profiled_wall_ms / unprofiled_wall_ms, static_cast<double>(p.host_syncs) / rounds);
    if (json) {
        char buf[256];
        *json += std::string("{\"phase\": \"") + title + "\", \"rounds\": " + std::to_string(rounds);
        std::snprintf(buf, sizeof(buf), ", \"profiled_wall_ms\": %.4f, \"unprofiled_wall_ms\": %.4f, \"nodes\": {", profiled_wall_ms / rounds,
                      unprofiled_wall_ms / rounds);
        *json += buf;
        for (int n = 0; n < mx::kNodeCount; ++n) {
            std::snprintf(buf, sizeof(buf), "%s\"%s\": {\"ms\": %.4f, \"launches\": %.1f}", n ? ", " : "", mx::node_name(n), node_ms[n] / rounds,
                          static_cast<double>(node_launch[n]) / rounds);
            *json += buf;
        }
        *json += "}, \"per_application_ms\": [";
        for (int v = 0; v < mx::Model::kVisits; ++v) {
            double s = 0;
            for (int n = 0; n < mx::kNodeCount; ++n) s += p.ms[v][n];
            std::snprintf(buf, sizeof(buf), "%s%.4f", v ? ", " : "", s / rounds);
            *json += buf;
        }
        *json += "]}";
    }
}

int run_profile(mx::RefEngine& eng, const Args& a) {
    std::vector<int32_t> ids = mx::read_token_file(a.ids);
    const int V = mx::Model::kVocab;
    if (static_cast<int>(ids.size()) < a.rounds + 1) usage("the token file is too short for the profile");
    const int C = std::min<int>(a.chunk, static_cast<int>(ids.size()) - a.rounds);
    mx::Profile& prof = eng.profile();
    int sink = 0;
    // Warm-up (first touch of the buffers).
    eng.reset();
    eng.forward(ids.data(), C, mx::RefEngine::kNoLogits);
    sink += mx::argmax_lowest(eng.forward(&ids[C], 1, mx::RefEngine::kLastRow), V);
    // Unprofiled walls.
    prof.enabled = false;
    eng.reset();
    auto t0 = Clock::now();
    eng.forward(ids.data(), C, mx::RefEngine::kNoLogits);
    const double prefill_wall = ms_since(t0);
    t0 = Clock::now();
    for (int r = 0; r < a.rounds; ++r) sink += mx::argmax_lowest(eng.forward(&ids[C + r], 1, mx::RefEngine::kLastRow), V);
    const double decode_wall = ms_since(t0);
    // Profiled runs of the same work.
    eng.reset();
    prof.clear();
    prof.enabled = true;
    t0 = Clock::now();
    eng.forward(ids.data(), C, mx::RefEngine::kNoLogits);
    const double prefill_prof_wall = ms_since(t0);
    const mx::Profile prefill_prof = prof;
    prof.clear();
    t0 = Clock::now();
    for (int r = 0; r < a.rounds; ++r) {
        const float* lg = eng.forward(&ids[C + r], 1, mx::RefEngine::kLastRow);
        const auto ts = Clock::now();
        sink += mx::argmax_lowest(lg, V);
        prof.ms[mx::Model::kVisits][mx::kNodeSampling] += ms_since(ts);
    }
    const double decode_prof_wall = ms_since(t0);
    const mx::Profile decode_prof = prof;
    prof.enabled = false;

    std::string json = "[";
    char title[128];
    std::snprintf(title, sizeof(title), "prefill chunk: rows=%d at position 0", C);
    print_profile(title, prefill_prof, prefill_prof_wall, prefill_wall, 1, &json);
    std::printf("prefill_tokens_per_s (unprofiled) = %.1f\n\n", 1000.0 * C / prefill_wall);
    json += ", ";
    std::snprintf(title, sizeof(title), "decode round: 1 row at context %d..%d", C, C + a.rounds - 1);
    print_profile(title, decode_prof, decode_prof_wall, decode_wall, a.rounds, &json);
    std::printf("decode_tokens_per_s (unprofiled) = %.2f\n", 1000.0 * a.rounds / decode_wall);
    json += "]\n";
    if (!a.profile_json.empty()) {
        std::ofstream f(a.profile_json);
        f << json;
    }
    return sink < 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        mx::EngineOptions opt;
        opt.model_dir = a.model;
        opt.max_ctx = a.max_ctx;
        opt.max_chunk = a.chunk;
        opt.scalar_gemm = a.scalar;
        if (a.expert_weights == "hf") opt.expert_weights = mx::ExpertWeightDef::kHfLoader;
        else if (a.expert_weights == "bf16") opt.expert_weights = mx::ExpertWeightDef::kBf16;
        else if (a.expert_weights == "exact") opt.expert_weights = mx::ExpertWeightDef::kExact;
        else usage("--expert-weights must be hf, bf16 or exact");
        if (a.attn_def < 1 || a.attn_def > 3) usage("--attn-def must be 1, 2 or 3");   // A3v3 hook: 3
        opt.attn_def = a.attn_def;
        opt.mem_limit_gib = a.mem_limit;
        const auto t0 = Clock::now();
        mx::RefEngine eng(opt);
        std::printf("load: weight_bytes=%llu load_ms=%.0f engine_alloc_gib=%.2f card_mem_used_gib=%.2f max_ctx=%lld chunk=%d "
                    "padded_vocab_nonzero_rows=%d\n",
                    static_cast<unsigned long long>(eng.weight_bytes()), ms_since(t0), eng.engine_alloc_gib(), eng.card_mem_used_gib(),
                    static_cast<long long>(a.max_ctx), a.chunk, eng.padded_vocab_nonzero_rows());
        if (a.checksum) return run_checksum(eng, a);
        if (a.selftest) return run_selftest(eng);
        if (a.dump) return run_dump(eng, a);
        if (a.generate) return run_generate(eng, a);
        return run_profile(eng, a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_ref: error: %s\n", e.what());
        return 1;
    }
}
