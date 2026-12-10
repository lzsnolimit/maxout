// mx_decode: the protocol decode cell without HTTP (node N1), and its correctness gate.
//
// Usage: mx_decode --model DIR --ids FILE [common options] MODE
// Common options:
//   --expert-weights hf|bf16|exact   definition of the NVFP4 expert weight (default hf, as mx_ref)
//   --chunk N                        prefill chunk rows (default 256)
//   --stream-ctx N                   most positions of one stream (default: the longest sequence, rounded up)
//   --mem-limit-gib X                most device memory (default 30)
//   --pool-tokens N                  size of the KV pool (default 0: the largest pool below the limit)
//   --kv-backend auto|mapped|fixed   global KV region (default auto)
// Sequences: each one is a part of the token id file (the file is read as a ring when the part is longer).
//   --seq OFF:LEN:NEW:START          prompt = LEN tokens from offset OFF; NEW greedy tokens; the sequence can
//                                    start at round START or later (batch mode). Can be given many times.
//   --auto N --ctx LEN --new NEW     N sequences: OFF = i x 977, the given LEN and NEW, START 0
// Modes:
//   --ref-single --trace-dir DIR     each sequence alone on the single-stream engine (RefEngine, the code of
//                                    mx_ref; run it with MX_REF=1 for the reference path). Writes
//                                    DIR/seq_<i>.trace: one line per generated token:
//                                    step token hash-of-the-logit-row bits-of-the-largest-logit
//   --batch --streams N --trace-dir DIR
//                                    the multi-stream engine with N slots: a sequence starts when a slot is free
//                                    (prefill in chunks, then it joins the decode rounds), leaves after its
//                                    NEW tokens, and the slot is used again. Writes the same trace files.
//                                    Also checks the device greedy token against the host argmax of the logits.
//                                    --logits-every M (default 1): only each M-th round copies the logits to
//                                    the host (trace line with hash); the other rounds take the greedy token
//                                    of the device (trace line: step token). 0: no round copies logits.
//                                    Rounds without a logit copy can run from recorded launch graphs.
//   --bench --streams N --ctx LEN [--bench-n 1,4,8,16] [--rounds K] [--warm W] [--prof-rounds P] [--json FILE]
//                                    N streams, each with its own prompt of LEN tokens; then for each row
//                                    count of --bench-n: W warm rounds, K plain greedy rounds with the
//                                    profiler off (round time p50, p90, mean; aggregate tokens/s), P rounds
//                                    with the profiler on (time and launches per node).
//                                    --sweep-n R[,R...]: after that, for rounds of R rows, the round time with
//                                    each variant of the version 2 GEMM kernels per class (tuning; the output
//                                    does not change): 12 rounds per variant, p50 and minimum.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine/batch_engine.hpp"
#include "engine/ref_engine.hpp"
#include "io/token_file.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Seq {
    int64_t off = 0, len = 0;
    int n_new = 0;
    int start = 0;
};

struct Args {
    std::string model, ids, trace_dir, json, expert_weights = "hf", backend = "auto", bench_n, sweep_n;
    int chunk = 256, streams = 0, rounds = 64, warm = 8, prof_rounds = 4, auto_n = 0, auto_new = 16, logits_every = 1;
    int64_t stream_ctx = 0, pool_tokens = 0, auto_ctx = 0;
    double mem_limit = 30.0;
    bool ref_single = false, batch = false, bench = false;
    std::vector<Seq> seqs;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_decode: %s\n(see the head of tools/mx_decode.cpp for the options)\n", msg);
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage(("missing value for " + k).c_str());
            return argv[++i];
        };
        if (k == "--model") a.model = val();
        else if (k == "--ids") a.ids = val();
        else if (k == "--expert-weights") a.expert_weights = val();
        else if (k == "--chunk") a.chunk = std::atoi(val().c_str());
        else if (k == "--stream-ctx") a.stream_ctx = std::atoll(val().c_str());
        else if (k == "--mem-limit-gib") a.mem_limit = std::atof(val().c_str());
        else if (k == "--pool-tokens") a.pool_tokens = std::atoll(val().c_str());
        else if (k == "--kv-backend") a.backend = val();
        else if (k == "--seq") {
            const std::string v = val();
            Seq s;
            long long off = 0, len = 0;
            if (std::sscanf(v.c_str(), "%lld:%lld:%d:%d", &off, &len, &s.n_new, &s.start) != 4) usage("--seq needs OFF:LEN:NEW:START");
            s.off = off;
            s.len = len;
            a.seqs.push_back(s);
        } else if (k == "--auto") a.auto_n = std::atoi(val().c_str());
        else if (k == "--ctx") a.auto_ctx = std::atoll(val().c_str());
        else if (k == "--new") a.auto_new = std::atoi(val().c_str());
        else if (k == "--ref-single") a.ref_single = true;
        else if (k == "--batch") a.batch = true;
        else if (k == "--bench") a.bench = true;
        else if (k == "--streams") a.streams = std::atoi(val().c_str());
        else if (k == "--trace-dir") a.trace_dir = val();
        else if (k == "--bench-n") a.bench_n = val();
        else if (k == "--sweep-n") a.sweep_n = val();
        else if (k == "--logits-every") a.logits_every = std::atoi(val().c_str());
        else if (k == "--rounds") a.rounds = std::atoi(val().c_str());
        else if (k == "--warm") a.warm = std::atoi(val().c_str());
        else if (k == "--prof-rounds") a.prof_rounds = std::atoi(val().c_str());
        else if (k == "--json") a.json = val();
        else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty() || a.ids.empty()) usage("--model and --ids are necessary");
    if (a.ref_single + a.batch + a.bench != 1) usage("give exactly one mode");
    if (a.bench) {
        if (a.streams < 1 || a.auto_ctx < 1) usage("--bench needs --streams and --ctx");
        a.auto_n = a.streams;
        a.auto_new = 1;
    }
    for (int i = 0; i < a.auto_n; ++i) a.seqs.push_back(Seq{static_cast<int64_t>(i) * 977, a.auto_ctx, a.auto_new, 0});
    if (a.seqs.empty()) usage("no sequences");
    for (const Seq& s : a.seqs)
        if (s.off < 0 || s.len < 1 || s.n_new < 1 || s.start < 0) usage("bad sequence");
    if (a.batch && a.streams < 1) usage("--batch needs --streams");
    if ((a.ref_single || a.batch) && a.trace_dir.empty()) usage("--trace-dir is necessary");
    if (a.chunk < 1 || a.rounds < 1 || a.warm < 0 || a.prof_rounds < 0) usage("bad number");
    return a;
}

mx::ExpertWeightDef weight_def(const std::string& s) {
    if (s == "hf") return mx::ExpertWeightDef::kHfLoader;
    if (s == "bf16") return mx::ExpertWeightDef::kBf16;
    if (s == "exact") return mx::ExpertWeightDef::kExact;
    usage("--expert-weights must be hf, bf16 or exact");
}

std::vector<int32_t> prompt_of(const std::vector<int32_t>& file, const Seq& s) {
    std::vector<int32_t> p(static_cast<size_t>(s.len));
    for (int64_t i = 0; i < s.len; ++i) p[static_cast<size_t>(i)] = file[static_cast<size_t>((s.off + i) % static_cast<int64_t>(file.size()))];
    return p;
}

uint64_t hash_row(const float* row, int n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = reinterpret_cast<const unsigned char*>(row);
    for (size_t i = 0; i < static_cast<size_t>(n) * 4; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Trace {
    std::vector<std::string> lines;
    void add(int step, int32_t tok, const float* row) {
        uint32_t bits;
        std::memcpy(&bits, &row[tok], 4);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%d %d %016llx %08x", step, tok, static_cast<unsigned long long>(hash_row(row, mx::Model::kVocab)), bits);
        lines.emplace_back(buf);
    }
    void add_token(int step, int32_t tok) { lines.push_back(std::to_string(step) + " " + std::to_string(tok)); }
    void write(const std::string& dir, size_t index) const {
        std::ofstream f(dir + "/seq_" + std::to_string(index) + ".trace");
        if (!f) throw std::runtime_error("cannot write a trace file in " + dir);
        for (const std::string& l : lines) f << l << "\n";
    }
};

// Decode rounds of one stream in the bench mode (stream 0 is in the rounds of each row count).
int64_t bench_budget(const Args& a) {
    const int64_t counts = a.bench_n.empty() ? 1 : static_cast<int64_t>(mx::parse_token_ids(a.bench_n).size());
    const int64_t sweeps = static_cast<int64_t>(mx::parse_token_ids(a.sweep_n).size());
    int64_t variants = 1;
    for (int c = 0; c < 6; ++c) variants += mx::BatchEngine::round_variant_count(c);
    return counts * (a.warm + a.rounds + a.prof_rounds) + sweeps * variants * 14 + 8;
}

int64_t longest(const Args& a) {
    int64_t m = 0;
    for (const Seq& s : a.seqs) m = std::max(m, s.len + s.n_new);
    return m;
}

int run_ref_single(const Args& a, const std::vector<int32_t>& file) {
    mx::EngineOptions eo;
    eo.model_dir = a.model;
    eo.max_ctx = a.stream_ctx > 0 ? a.stream_ctx : longest(a);
    eo.max_chunk = a.chunk;
    eo.expert_weights = weight_def(a.expert_weights);
    eo.mem_limit_gib = a.mem_limit;
    mx::RefEngine eng(eo);
    const int V = mx::Model::kVocab;
    const auto t0 = Clock::now();
    for (size_t i = 0; i < a.seqs.size(); ++i) {
        const Seq& s = a.seqs[i];
        const std::vector<int32_t> p = prompt_of(file, s);
        eng.reset();
        const float* lg = nullptr;
        for (size_t at = 0; at < p.size(); at += static_cast<size_t>(a.chunk)) {
            const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(a.chunk), p.size() - at));
            lg = eng.forward(p.data() + at, rows, at + rows == p.size() ? mx::RefEngine::kLastRow : mx::RefEngine::kNoLogits);
        }
        Trace tr;
        for (int g = 0; g < s.n_new; ++g) {
            const int32_t tok = mx::argmax_lowest(lg, V);
            tr.add(g, tok, lg);
            if (g + 1 < s.n_new) lg = eng.forward(&tok, 1, mx::RefEngine::kLastRow);
        }
        tr.write(a.trace_dir, i);
    }
    std::printf("ref_single: sequences=%zu wall_ms=%.0f trace_dir=%s\n", a.seqs.size(), ms_since(t0), a.trace_dir.c_str());
    return 0;
}

mx::BatchOptions batch_options(const Args& a, int streams) {
    mx::BatchOptions bo;
    bo.model_dir = a.model;
    bo.streams = streams;
    bo.stream_ctx = a.stream_ctx > 0 ? a.stream_ctx : longest(a) + (a.bench ? bench_budget(a) : 0);
    bo.max_chunk = a.chunk;
    bo.pool_tokens = a.pool_tokens;
    bo.expert_weights = weight_def(a.expert_weights);
    bo.mem_limit_gib = a.mem_limit;
    if (a.backend == "auto") bo.kv_backend = 0;
    else if (a.backend == "mapped") bo.kv_backend = 1;
    else if (a.backend == "fixed") bo.kv_backend = 2;
    else usage("--kv-backend must be auto, mapped or fixed");
    return bo;
}

void print_memory(const mx::BatchEngine& eng) {
    const mx::BatchMemReport m = eng.memory();
    std::printf("memory: weights_gib=%.3f work_gib=%.3f slabs_gib=%.3f pool_gib=%.3f total_gib=%.3f card_used_gib=%.3f pool_tokens=%lld pool_pages=%lld "
                "page_tokens=%lld stream_ctx=%lld pages_peak=%lld backend=%s note=\"%s\" map_calls=%llu map_ms=%.2f\n",
                m.weights_gib, m.work_gib, m.slabs_gib, m.pool_gib, m.total_gib, m.card_used_gib, static_cast<long long>(m.pool_tokens),
                static_cast<long long>(m.pool_pages), static_cast<long long>(m.page_tokens), static_cast<long long>(m.stream_ctx),
                static_cast<long long>(m.pages_peak), m.mapped_pages ? "mapped" : "fixed", m.backend_note.c_str(),
                static_cast<unsigned long long>(m.map_calls), m.map_ms);
}

// Prefill of one sequence in chunks. Returns the logits of the last row when want_logits.
const float* prefill(mx::BatchEngine& eng, int slot, const std::vector<int32_t>& p, int chunk, bool want_logits) {
    const float* lg = nullptr;
    for (size_t at = 0; at < p.size(); at += static_cast<size_t>(chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), p.size() - at));
        lg = eng.prefill_chunk(slot, p.data() + at, rows, want_logits && at + rows == p.size());
    }
    return lg;
}

int run_batch(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    print_memory(eng);
    const int V = mx::Model::kVocab;
    struct Active {
        int seq = -1;
        int done = 0;        // generated tokens
        int32_t last = 0;
    };
    std::vector<Active> slot(static_cast<size_t>(a.streams));
    std::vector<Trace> traces(a.seqs.size());
    std::vector<char> started(a.seqs.size(), 0);
    size_t finished = 0;
    int round = 0, greedy_diffs = 0, rounds_run = 0, reuses = 0, joins_mid = 0, max_rows = 0;
    int64_t rows_total = 0;
    std::vector<char> slot_used(static_cast<size_t>(a.streams), 0);
    std::vector<mx::RoundRow> rows;
    std::vector<int32_t> greedy(static_cast<size_t>(a.streams));
    const auto t0 = Clock::now();
    while (finished < a.seqs.size()) {
        // Start the sequences that can start now, in the order of the list, in the free slots.
        for (int s = 0; s < a.streams; ++s) {
            if (slot[static_cast<size_t>(s)].seq >= 0) continue;
            size_t pick = a.seqs.size();
            for (size_t i = 0; i < a.seqs.size(); ++i)
                if (!started[i] && a.seqs[i].start <= round) {
                    pick = i;
                    break;
                }
            if (pick == a.seqs.size()) break;
            const Seq& q = a.seqs[pick];
            if (!eng.open(s, q.len + q.n_new)) continue;   // the pool is full now; try again after a release
            started[pick] = 1;
            if (slot_used[static_cast<size_t>(s)]) ++reuses;
            slot_used[static_cast<size_t>(s)] = 1;
            if (rounds_run > 0) ++joins_mid;
            const float* lg = prefill(eng, s, prompt_of(file, q), a.chunk, true);
            Active& ac = slot[static_cast<size_t>(s)];
            ac.seq = static_cast<int>(pick);
            ac.done = 1;
            ac.last = mx::argmax_lowest(lg, V);
            traces[pick].add(0, ac.last, lg);
        }
        // Sequences that are complete leave.
        for (int s = 0; s < a.streams; ++s) {
            Active& ac = slot[static_cast<size_t>(s)];
            if (ac.seq >= 0 && ac.done >= a.seqs[static_cast<size_t>(ac.seq)].n_new) {
                traces[static_cast<size_t>(ac.seq)].write(a.trace_dir, static_cast<size_t>(ac.seq));
                eng.release(s);
                ac = Active{};
                ++finished;
            }
        }
        rows.clear();
        for (int s = 0; s < a.streams; ++s)
            if (slot[static_cast<size_t>(s)].seq >= 0) rows.push_back(mx::RoundRow{s, slot[static_cast<size_t>(s)].last});
        if (!rows.empty()) {
            const int R = static_cast<int>(rows.size());
            const bool with_logits = a.logits_every > 0 && rounds_run % a.logits_every == 0;
            const float* lg = eng.decode_round(rows.data(), R, greedy.data(), with_logits);
            for (int r = 0; r < R; ++r) {
                Active& ac = slot[static_cast<size_t>(rows[static_cast<size_t>(r)].slot)];
                int32_t tok = greedy[static_cast<size_t>(r)];
                if (with_logits) {
                    const float* row = lg + static_cast<size_t>(r) * V;
                    tok = mx::argmax_lowest(row, V);
                    greedy_diffs += tok != greedy[static_cast<size_t>(r)];
                    traces[static_cast<size_t>(ac.seq)].add(ac.done, tok, row);
                } else {
                    traces[static_cast<size_t>(ac.seq)].add_token(ac.done, tok);
                }
                ac.last = tok;
                ac.done += 1;
            }
            ++rounds_run;
            rows_total += R;
            max_rows = std::max(max_rows, R);
        }
        ++round;
        if (round > 1000000) throw std::runtime_error("batch: no progress");
    }
    print_memory(eng);
    std::printf("batch: sequences=%zu streams=%d rounds=%d rows=%lld max_rows=%d joins_after_first_round=%d slot_reuses=%d "
                "device_greedy_diffs=%d graph_rounds=%llu wall_ms=%.0f trace_dir=%s\n",
                a.seqs.size(), a.streams, rounds_run, static_cast<long long>(rows_total), max_rows, joins_mid, reuses, greedy_diffs,
                static_cast<unsigned long long>(eng.replayed_rounds()), ms_since(t0), a.trace_dir.c_str());
    return greedy_diffs == 0 ? 0 : 1;
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))];
}

int run_bench(const Args& a, const std::vector<int32_t>& file) {
    mx::BatchEngine eng(batch_options(a, a.streams));
    print_memory(eng);
    const int N = a.streams;
    std::vector<int32_t> last(static_cast<size_t>(N));
    auto t0 = Clock::now();
    for (int s = 0; s < N; ++s) {
        if (!eng.open(s, a.seqs[static_cast<size_t>(s)].len + bench_budget(a))) throw std::runtime_error("bench: the pool is too small");
        last[static_cast<size_t>(s)] = mx::argmax_lowest(prefill(eng, s, prompt_of(file, a.seqs[static_cast<size_t>(s)]), a.chunk, true), mx::Model::kVocab);
    }
    const double prefill_ms = ms_since(t0);
    std::printf("bench_prefill: streams=%d ctx=%lld chunk=%d wall_ms=%.0f tokens_per_s=%.1f\n", N, static_cast<long long>(a.auto_ctx), a.chunk, prefill_ms,
                1000.0 * static_cast<double>(N) * static_cast<double>(a.auto_ctx) / prefill_ms);
    print_memory(eng);
    std::vector<int> ns;
    if (a.bench_n.empty()) ns.push_back(N);
    else
        for (int32_t v : mx::parse_token_ids(a.bench_n)) ns.push_back(v);
    std::string json = "[";
    std::vector<mx::RoundRow> rows;
    std::vector<int32_t> greedy(static_cast<size_t>(N));
    mx::Profile& prof = eng.profile();
    bool first = true;
    for (int n : ns) {
        if (n < 1 || n > N) usage("--bench-n value out of range");
        auto one_round = [&]() {
            rows.clear();
            for (int s = 0; s < n; ++s) rows.push_back(mx::RoundRow{s, last[static_cast<size_t>(s)]});
            eng.decode_round(rows.data(), n, greedy.data(), false);
            for (int s = 0; s < n; ++s) last[static_cast<size_t>(s)] = greedy[static_cast<size_t>(s)];
        };
        prof.enabled = false;
        for (int i = 0; i < a.warm; ++i) one_round();
        std::vector<double> ms;
        const int64_t ctx0 = eng.position(0);
        t0 = Clock::now();
        for (int i = 0; i < a.rounds; ++i) {
            const auto t1 = Clock::now();
            one_round();
            ms.push_back(ms_since(t1));
        }
        const double wall = ms_since(t0);
        double mean = 0;
        for (double v : ms) mean += v;
        mean /= static_cast<double>(ms.size());
        const double p50 = pct(ms, 0.5), p90 = pct(ms, 0.9), mn = pct(ms, 0.0);
        const double tps = 1000.0 * static_cast<double>(n) * static_cast<double>(a.rounds) / wall;
        std::printf("bench_round: rows=%d ctx=%lld rounds=%d p50_ms=%.3f p90_ms=%.3f min_ms=%.3f mean_ms=%.3f aggregate_tokens_per_s=%.1f expert_weights=%s "
                    "mean_distinct_experts=%.1f graph_rounds=%llu\n",
                    n, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, mean, tps, a.expert_weights.c_str(), eng.take_mean_experts(),
                    static_cast<unsigned long long>(eng.replayed_rounds()));
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s{\"rows\": %d, \"ctx\": %lld, \"rounds\": %d, \"p50_ms\": %.4f, \"p90_ms\": %.4f, \"min_ms\": %.4f, \"mean_ms\": %.4f, "
                      "\"tokens_per_s\": %.2f, \"expert_weights\": \"%s\"",
                      first ? "" : ", ", n, static_cast<long long>(ctx0), a.rounds, p50, p90, mn, mean, tps, a.expert_weights.c_str());
        json += buf;
        first = false;
        if (a.prof_rounds > 0) {
            prof.clear();
            prof.enabled = true;
            t0 = Clock::now();
            for (int i = 0; i < a.prof_rounds; ++i) one_round();
            const double pw = ms_since(t0) / a.prof_rounds;
            prof.enabled = false;
            double node_ms[mx::kNodeCount] = {};
            uint64_t node_launch[mx::kNodeCount] = {};
            for (int v = 0; v <= mx::Model::kVisits; ++v)
                for (int k = 0; k < mx::kNodeCount; ++k) {
                    node_ms[k] += prof.ms[v][k];
                    node_launch[k] += prof.launches[v][k];
                }
            const double sum = prof.total_ms() / a.prof_rounds;
            std::printf("== profile: rows=%d, mean of %d rounds (a device synchronisation before and after each node group)\n", n, a.prof_rounds);
            std::printf("%-18s %10s %8s %10s\n", "node", "ms", "share", "launches");
            json += ", \"profiled_wall_ms\": " + std::to_string(pw) + ", \"nodes\": {";
            for (int k = 0; k < mx::kNodeCount; ++k) {
                const double m = node_ms[k] / a.prof_rounds;
                std::printf("%-18s %10.3f %7.1f%% %10.1f\n", mx::node_name(k), m, 100.0 * m / pw, static_cast<double>(node_launch[k]) / a.prof_rounds);
                std::snprintf(buf, sizeof(buf), "%s\"%s\": {\"ms\": %.4f, \"launches\": %.1f}", k ? ", " : "", mx::node_name(k), m,
                              static_cast<double>(node_launch[k]) / a.prof_rounds);
                json += buf;
            }
            std::printf("%-18s %10.3f %7.1f%%\n", "host_between_nodes", pw - sum, 100.0 * (pw - sum) / pw);
            std::printf("%-18s %10.3f %8s %10.1f   device_to_host_copies_per_round=%.1f\n", "profiled_wall", pw, "",
                        static_cast<double>(prof.total_launches()) / a.prof_rounds, static_cast<double>(prof.host_syncs) / a.prof_rounds);
            std::snprintf(buf, sizeof(buf), "}, \"host_between_nodes_ms\": %.4f, \"launches\": %.1f, \"host_copies\": %.1f", pw - sum,
                          static_cast<double>(prof.total_launches()) / a.prof_rounds, static_cast<double>(prof.host_syncs) / a.prof_rounds);
            json += buf;
        }
        json += "}";
    }
    for (int n : mx::parse_token_ids(a.sweep_n)) {
        if (n < 1 || n > N) usage("--sweep-n value out of range");
        auto timed = [&](double* p50, double* mn) {
            std::vector<double> ms;
            for (int i = 0; i < 14; ++i) {
                rows.clear();
                for (int s = 0; s < n; ++s) rows.push_back(mx::RoundRow{s, last[static_cast<size_t>(s)]});
                const auto t1 = Clock::now();
                eng.decode_round(rows.data(), n, greedy.data(), false);
                if (i >= 2) ms.push_back(ms_since(t1));
                for (int s = 0; s < n; ++s) last[static_cast<size_t>(s)] = greedy[static_cast<size_t>(s)];
            }
            *p50 = pct(ms, 0.5);
            *mn = pct(ms, 0.0);
        };
        double p50 = 0, mn = 0;
        timed(&p50, &mn);
        std::printf("sweep rows=%d cls=-1 v=-1 p50_ms=%.3f min_ms=%.3f (the rule of the engine)\n", n, p50, mn);
        for (int c = 0; c < 6; ++c) {
            for (int v = 0; v < mx::BatchEngine::round_variant_count(c); ++v) {
                eng.set_round_variant(c, v);
                timed(&p50, &mn);
                std::printf("sweep rows=%d cls=%d v=%d p50_ms=%.3f min_ms=%.3f\n", n, c, v, p50, mn);
            }
            eng.set_round_variant(c, -1);
        }
        timed(&p50, &mn);
        std::printf("sweep rows=%d cls=-1 v=-1 p50_ms=%.3f min_ms=%.3f (the rule of the engine, again)\n", n, p50, mn);
    }
    json += "]\n";
    if (!a.json.empty()) {
        std::ofstream f(a.json);
        f << json;
    }
    print_memory(eng);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const std::vector<int32_t> file = mx::read_token_file(a.ids);
        if (file.empty()) usage("the token id file is empty");
        if (a.ref_single) return run_ref_single(a, file);
        if (a.batch) return run_batch(a, file);
        return run_bench(a, file);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_decode: error: %s\n", e.what());
        return 1;
    }
}
