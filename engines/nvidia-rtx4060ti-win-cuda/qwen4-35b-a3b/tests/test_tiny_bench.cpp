// The self-tests of qwen4_cuda_bench as tests, on the synthetic tiny model (tests/tiny_model.hpp).
//
//   test_tiny_bench <path of qwen4_cuda_bench> <mode>
//
// The test writes the tiny model to the temp directory, runs the bench as a child process, and checks the exit
// code and the result lines of the bench: each `exact=a/b` must have a == b, each `free_pages=a/b` must have
// a == b, no line can have `[FAIL]`, and each mode has its own lines (see the functions below). The bench compares
// decode paths with each other, so these checks do not use fixed token values.
//
// Modes: default, fill_mtp, prefill_paths, prefill_paths_wide, suite, four_way, fork_sweep, long_ctx, node_floor,
// errors. Each mode is one ctest entry. VRAM of a bench process: about 0.6 GiB.
//
// Prefill chunks: the routed MoE kernel of the prefill path is bit-stable only for chunks of 256 tokens or less
// (above that it adds the expert terms with atomicAdd in an order that is not fixed). The bench compares decode
// runs that each start with their own prefill, so the bench runs here use QWEN4_PREFILL_CHUNK=256. The two modes
// that test the prefill paths themselves (prefill_paths, prefill_paths_wide) keep the chunk sizes of the engine
// (1,024 and 2,048 tokens); see mode_prefill_paths for the checks and the repeat rule.

#include "tiny_model.hpp"
#include "tiny_proc.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <regex>
#include <string>
#include <vector>

using qwen4::tiny::EnvList;
using qwen4::tiny::ProcResult;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("[FAIL] %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

namespace {

std::string g_bench;
std::string g_model;

bool has(const ProcResult& r, const std::string& text) { return r.out.find(text) != std::string::npos; }

int count_of(const ProcResult& r, const std::string& text) {
    int n = 0;
    for (size_t p = r.out.find(text); p != std::string::npos; p = r.out.find(text, p + text.size())) ++n;
    return n;
}

std::vector<std::smatch> matches(const std::string& text, const std::string& pattern) {
    std::vector<std::smatch> out;
    const std::regex re(pattern);
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) out.push_back(*it);
    return out;
}

ProcResult bench(const char* tag, std::vector<std::string> args, EnvList env = {}, bool chunk_256 = true) {
    std::vector<std::string> full = {"--model", g_model};
    full.insert(full.end(), args.begin(), args.end());
    env.emplace_back("QWEN4_PLE_RAM_MIB", "16");
    if (chunk_256) env.emplace_back("QWEN4_PREFILL_CHUNK", "256");
    const auto t0 = std::chrono::steady_clock::now();
    ProcResult r = qwen4::tiny::run_process(g_bench, full, env);
    std::printf("---- bench %s: exit code %d, %.1f s, %zu bytes of output ----\n%s\n", tag, r.exit_code,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r.out.size(), r.out.c_str());
    return r;
}

// A run that must pass.
void check_run_ok(const ProcResult& r) {
    CHECK(r.started);
    CHECK(r.exit_code == 0);
    CHECK(!has(r, "[FAIL]"));
    CHECK(!has(r, "FAIL"));
    CHECK(has(r, "[LOADED] weights="));
    CHECK(has(r, "[FORK] graph_fork=23"));
}

// All `exact=a/b`, `exact_s0=a/b` and `exact_prefix=a/b` results: a == b, b > 0, and `expected` results in total.
void check_exact(const ProcResult& r, int expected) {
    const auto m = matches(r.out, R"(exact(?:_s0|_prefix)?=(\d+)/(\d+))");
    CHECK(static_cast<int>(m.size()) == expected);
    for (const auto& x : m) {
        const int a = std::atoi(x[1].str().c_str()), b = std::atoi(x[2].str().c_str());
        if (a != b || b <= 0) std::printf("  not exact: %s\n", x[0].str().c_str());
        CHECK(a == b);
        CHECK(b > 0);
    }
}

// All `free_pages=a/b` results: a == b (no KV page is lost), and `expected` results in total.
void check_free_pages(const ProcResult& r, int expected) {
    const auto m = matches(r.out, R"(free_pages=(\d+)/(\d+))");
    CHECK(static_cast<int>(m.size()) == expected);
    for (const auto& x : m) {
        CHECK(x[1].str() == x[2].str());
        CHECK(std::atoi(x[2].str().c_str()) > 0);
    }
}

// Default run: prefill speed line and node profile, plain decode, MTP decode with K=3 against plain decode.
void mode_default() {
    const ProcResult r = bench("default", {"--kv-tokens", "8192", "--gen", "24", "--prefill", "256", "--mtp", "3"});
    check_run_ok(r);
    CHECK(has(r, "[PREFILL pp256] 256 tok in "));
    CHECK(has(r, "=== Per-Node Prefill Profile (pp256) ==="));
    CHECK(has(r, "[DECODE 1W CUDA-GRAPH] 24 tok in "));
    CHECK(has(r, "=== Per-Node Decode Profile (avg over 16 steps) ==="));
    CHECK(!has(r, "[PREFILL-MTP]"));
    const auto m = matches(r.out, R"(\[DECODE 1W MTP K=3\] (\d+) tok .* accept=(\d+)/(\d+) .* exact_prefix=(\d+)/(\d+))");
    CHECK(m.size() == 1);
    if (m.size() == 1) {
        CHECK(std::atoi(m[0][1].str().c_str()) >= 24);
        CHECK(std::atoi(m[0][3].str().c_str()) > 0);                                        // proposed drafts
        CHECK(std::atoi(m[0][2].str().c_str()) <= std::atoi(m[0][3].str().c_str()));
        CHECK(std::atoi(m[0][5].str().c_str()) >= 25);                                      // compared tokens
    }
    check_exact(r, 1);
}

// --prefill with QWEN4_BENCH_FILL_MTP: 0 = no MTP KV fill, 1 = full fill, 2 = fill of the last ring of tokens only.
// The next token of the prompt is the same in the 3 runs, the MTP position is the same for 1 and 2, and only
// mode 2 skips tokens.
void mode_fill_mtp() {
    const int n = 4480;   // the MTP ring of one slot has 4,096 tokens
    const std::vector<std::string> args = {"--kv-tokens", "8192", "--prefill", std::to_string(n), "--gen", "0", "--no-profile"};
    const std::string next_re = R"(\[PREFILL pp4480\] 4480 tok in .*\(next_tok=(\d+),)";
    const std::string mtp_re = R"(\[PREFILL-MTP\] fill_mode=(\d+) skipped_tokens=(\d+) mtp_pos=(\d+))";
    std::string next[3];
    long long skipped[3] = {-1, -1, -1};
    int mtp_pos[3] = {-1, -1, -1};
    for (int mode = 0; mode < 3; ++mode) {
        EnvList env;
        if (mode > 0) env.emplace_back("QWEN4_BENCH_FILL_MTP", std::to_string(mode));
        const ProcResult r = bench(mode == 0 ? "fill_mtp 0" : (mode == 1 ? "fill_mtp 1" : "fill_mtp 2"), args, env);
        check_run_ok(r);
        const auto mn = matches(r.out, next_re);
        CHECK(mn.size() == 1);
        if (mn.size() == 1) next[mode] = mn[0][1].str();
        const auto mm = matches(r.out, mtp_re);
        CHECK(mm.size() == (mode == 0 ? 0u : 1u));
        if (mm.size() == 1) {
            CHECK(std::atoi(mm[0][1].str().c_str()) == mode);
            skipped[mode] = std::atoll(mm[0][2].str().c_str());
            mtp_pos[mode] = std::atoi(mm[0][3].str().c_str());
        }
        CHECK(!has(r, "[DECODE"));   // --gen 0: the run stops behind the prefill part
    }
    CHECK(!next[0].empty());
    CHECK(next[1] == next[0]);
    CHECK(next[2] == next[0]);
    CHECK(skipped[1] == 0);
    // Mode 2 starts the fill at token n - ring - 16 = 368, on the 16-pair grid of the full fill of each chunk:
    // 240 pairs of the first chunk of 256 tokens, the pair between the chunks, 96 pairs of the second chunk.
    CHECK(skipped[2] == 337);
    CHECK(mtp_pos[1] == n - 1);
    CHECK(mtp_pos[2] == mtp_pos[1]);
}

// --test-prefill-paths: MTP tail fill, PLE lookahead (hit and miss) against the one-call reference.
//
// This self-test uses the chunk sizes of the engine (1,024 tokens, 2,048 with wide prefill). Such chunks are not
// bit-stable from run to run (see the top of this file), and the bench says so in its run_to_run line. Thus:
//   - logit differences are checked against the limit of the bench (2.0), not against 0;
//   - the verdict of the bench needs the same tokens and the same accepted-draft counts on two noisy runs. One
//     bench run that passes all checks is the pass criterion; the test starts the bench at most 3 times.
//
// With QWEN4_PREFILL_WIDE=1 the reference call has chunks of 2,048 tokens and the two lookahead cases keep calls of
// 1,024 tokens. The MTP KV fill of a 2,048-token chunk has another batch grid, so the accepted-draft counts of
// the next rounds can differ. The bench then prints `same=0` and its verdict is FAIL for these two cases on the
// random tiny model. This test does not use that verdict in the wide mode: it checks the lookahead counters, the
// tail fill, the logit differences and the wide case of the bench (calls of 2,048 tokens against the reference).
void check_prefill_paths(const ProcResult& r, bool wide) {
    CHECK(r.started);
    CHECK(has(r, "[LOADED] weights="));
    CHECK(has(r, "[FORK] graph_fork=23"));
    if (wide) {
        CHECK(r.exit_code == 0 || r.exit_code == 1);
        CHECK(has(r, "[PASS] prefill paths") || has(r, "[FAIL] prefill paths"));
    } else {
        check_run_ok(r);
        CHECK(has(r, "[PASS] prefill paths"));
        CHECK(count_of(r, "-> OK") == 3);
    }
    const auto ref = matches(r.out, R"(\[PREFILL-PATHS\] N=(\d+) ring=(\d+) ref_ok=1 next=(\d+) decoded=(\d+))");
    CHECK(ref.size() == 1);
    if (ref.size() == 1) {
        CHECK(std::atoi(ref[0][1].str().c_str()) == std::atoi(ref[0][2].str().c_str()) + 1500);
        CHECK(std::atoi(ref[0][4].str().c_str()) >= 25);   // 24 rounds give at least 24 tokens more
    }
    const auto tail = matches(r.out, R"(mtp_tail_fill: same=1 skipped_tokens=(\d+) -> OK)");
    CHECK(tail.size() == 1);
    if (tail.size() == 1) CHECK(std::atoi(tail[0][1].str().c_str()) > 0);
    const std::string same = wide ? "same=[01]" : "same=1";
    const std::string verdict = wide ? "(OK|FAIL)" : "OK";
    const auto la = matches(r.out, "ple_lookahead: " + same + R"( hits=(\d+) \(expect (\d+)\) misses=0 -> )" + verdict);
    CHECK(la.size() == 1);
    if (la.size() == 1) {
        CHECK(la[0][1].str() == la[0][2].str());
        CHECK(std::atoi(la[0][1].str().c_str()) >= 1);
    }
    const auto mis = matches(r.out, "ple_lookahead_mismatch: " + same + R"( hits=(\d+) misses=(\d+) -> )" + verdict);
    CHECK(mis.size() == 1);
    if (mis.size() == 1) CHECK(std::atoi(mis[0][2].str().c_str()) >= 1);
    const auto rr = matches(r.out, R"(run_to_run \(reference path twice\): same=[01] logits_max_abs=([\d.]+))");
    CHECK(rr.size() == 1);
    if (rr.size() == 1) CHECK(std::atof(rr[0][1].str().c_str()) < 2.0);
    const auto diff = matches(r.out, R"(logits_max_abs vs reference: mtp_tail_fill=([\d.]+) ple_lookahead=([\d.]+) mismatch=([\d.]+))");
    CHECK(diff.size() == 1);
    if (diff.size() == 1) {
        for (int i = 1; i <= 3; ++i) CHECK(std::atof(diff[0][i].str().c_str()) < 2.0);
    }
    if (wide) {
        const auto w = matches(r.out, R"(wide_chunks\(2048\): next_same=1 decoded_same=[01] hits=(\d+) \(expect (\d+)\) misses=0 )"
                                      R"(logits_max_abs: wide_calls_vs_ref=([\d.]+) chunks_1024_vs_ref=([\d.]+) \(< 2.0\) -> OK)");
        CHECK(w.size() == 1);
        if (w.size() == 1) {
            CHECK(w[0][1].str() == w[0][2].str());
            CHECK(std::atoi(w[0][1].str().c_str()) >= 1);
            CHECK(std::atof(w[0][3].str().c_str()) < 2.0);
            CHECK(std::atof(w[0][4].str().c_str()) < 2.0);
        }
    } else {
        CHECK(has(r, "wide_chunks: not tested"));
    }
}

void mode_prefill_paths(bool wide) {
    EnvList env;
    if (wide) env.emplace_back("QWEN4_PREFILL_WIDE", "1");
    const int max_attempts = 3;
    for (int attempt = 1; attempt <= max_attempts; ++attempt) {
        const int fail0 = g_fail;
        const ProcResult r = bench(wide ? "prefill_paths_wide" : "prefill_paths", {"--kv-tokens", "8192", "--test-prefill-paths"}, env, false);
        check_prefill_paths(r, wide);
        std::printf("[prefill_paths] attempt %d of %d: %d checks failed\n", attempt, max_attempts, g_fail - fail0);
        if (g_fail == fail0) break;
        // Only the noisy verdict gets a second run: the bench ended in the normal way, with its own FAIL verdict from
        // a `same=0` comparison of two runs. A crash, a missing line or a failed check of the wide mode (which does not
        // use the verdict) is final.
        const bool noisy_verdict = !wide && r.started && r.exit_code == 1 && has(r, "[FAIL] prefill paths") &&
                                   has(r, "same=0") && has(r, "[PREFILL-PATHS] N=");
        if (!noisy_verdict) break;
        if (attempt < max_attempts) g_fail = fail0;   // noisy reference: the next bench run decides
    }
}

struct SuiteRun {
    std::vector<std::string> plain_hash;   // 3 lines: token hash and logit hash of the plain decode
    long long ssd_reads = 0;               // SSD row reads of the timed MTP, adapt and tree runs
};

SuiteRun suite_run(bool ple_cold) {
    std::vector<std::string> args = {"--kv-tokens", "8192", "--gen", "24", "--prefill", "256", "--suite"};
    if (ple_cold) args.push_back("--ple-cold");
    const ProcResult r = bench(ple_cold ? "suite --ple-cold" : "suite", args);
    check_run_ok(r);
    // 4 MTP depths, the adapt tree and the tree, each on 3 prompts, against plain decode.
    check_exact(r, 18);
    CHECK(count_of(r, "[MTP K=4 ") == 4 && count_of(r, "[MTP K=5 ") == 4 && count_of(r, "[MTP K=6 ") == 4 && count_of(r, "[MTP K=8 ") == 4);
    CHECK(count_of(r, "[ADAPT     ") == 4);
    CHECK(count_of(r, "[TREE T=9  ") == 4);
    CHECK(count_of(r, "Phase Breakdown") == 4);
    CHECK(has(r, "=== Per-Node T=5 Verify Profile (avg over 8 steps) ==="));
    CHECK(has(r, "[COUNTERS] gemv_fast="));
    SuiteRun s;
    for (const auto& x : matches(r.out, R"(\[PLAIN-HASH (\S+) *\] tokens=([0-9a-f]{16}) logits8=([0-9a-f]{16}))")) s.plain_hash.push_back(x[0].str());
    CHECK(s.plain_hash.size() == 3);
    int n_reports = 0;
    for (const auto& x : matches(r.out, R"(\[PLE (\S+)\] hits=(\d+) ssd_reads=(\d+) )")) {
        if (x[1].str() == "skip") continue;
        s.ssd_reads += std::atoll(x[3].str().c_str());
        ++n_reports;
    }
    CHECK(n_reports == 18);
    return s;
}

// --suite, and --suite --ple-cold: the cold start of the PLE RAM cache changes the SSD reads and no result bit.
void mode_suite() {
    const SuiteRun warm = suite_run(false);
    const SuiteRun cold = suite_run(true);
    CHECK(warm.plain_hash == cold.plain_hash);
    std::printf("[suite] ssd_reads of the timed runs: warm=%lld cold=%lld\n", warm.ssd_reads, cold.ssd_reads);
    CHECK(cold.ssd_reads > warm.ssd_reads);
}

// --bench-4way: multi-slot plain and MTP rounds against single-stream decode, prefix checkpoint in RAM and on the
// SSD (with the CRC check), sparse QSA above 2,048 tokens, sampled rounds, penalty fallback.
void mode_four_way() {
    const ProcResult r = bench("four_way", {"--kv-tokens", "8192", "--gen", "24", "--bench-4way"});
    check_run_ok(r);
    CHECK(has(r, "=== 4-WAY PARITY & THROUGHPUT BENCHMARK (max_slots=4, gen=24) ==="));
    // PLAIN W=2,4 (2), MTP-DYN W=1..4 (4), SSD checkpoint, prefix checkpoint, long context (3), penalty fallback.
    check_exact(r, 12);
    CHECK(count_of(r, "[PLAIN W=") == 2);
    CHECK(count_of(r, "[MTP-DYN W=") == 4);
    CHECK(has(r, "crc_reject=PASS"));
    CHECK(has(r, "[PREFIX-CKPT WARM-MTP]"));
    const auto lc = matches(r.out, R"(\[LONG-CTX >2K SPARSE QSA\] pos=(\d+) )");
    CHECK(lc.size() == 1);
    if (lc.size() == 1) CHECK(std::atoi(lc[0][1].str().c_str()) > 2048);
    CHECK(has(r, "[4WAY SAMPLED-MTP W=1 temp=0.7]"));
    CHECK(has(r, "[4WAY SAMPLED-MTP W=4 temp=0.7]"));
    const auto pen = matches(r.out, R"(\[4WAY PENALTY >4096 EXACT FALLBACK\] distinct_ids=(\d+) \| exact=8/8 \| fallback_acc=0 )");
    CHECK(pen.size() == 1);
    if (pen.size() == 1) CHECK(std::atoi(pen[0][1].str().c_str()) > 4096);
    check_free_pages(r, 6);
}

// --fork-sweep: the plain decode tokens are the same for each mask of the graph branches.
void mode_fork_sweep() {
    const ProcResult r = bench("fork_sweep", {"--kv-tokens", "8192", "--gen", "24", "--fork-sweep"});
    check_run_ok(r);
    const auto m = matches(r.out, R"(\[SWEEP [^\]]* mask= *(\d+)\] .* tokens=([0-9a-f]{16}) \| (\d+) captures)");
    const int masks[14] = {0, 23, 1, 2, 4, 16, 0, 23, 1, 2, 4, 16, 0, 23};
    CHECK(m.size() == 14);
    for (size_t i = 0; i < m.size() && i < 14; ++i) {
        CHECK(std::atoi(m[i][1].str().c_str()) == masks[i]);
        CHECK(m[i][2].str() == m[0][2].str());
        CHECK(std::atoi(m[i][3].str().c_str()) >= 1);   // a change of the mask drops the graphs: new captures
    }
}

// --bench-long-ctx: decode paths at a context above the indexer budget, 4 slots.
void mode_long_ctx() {
    const ProcResult r = bench("long_ctx", {"--kv-tokens", "16384", "--max-slots", "4", "--gen", "24", "--bench-long-ctx", "2600"});
    check_run_ok(r);
    CHECK(has(r, "(ctx=2600 tok, gen=24, graph=ON(graph), max_slots=4)"));
    CHECK(has(r, "[PLAIN 1W   ctx=2600] 24 tok in "));
    CHECK(matches(r.out, R"(\[PLAIN-HASH ctx=2600\] tokens=[0-9a-f]{16})").size() == 1);
    // MTP K=4, adapt tree run 1 and 2, MTP W=4 (slot 0), each against plain decode.
    check_exact(r, 4);
    CHECK(has(r, "[MTP K=4    ctx=2600]"));
    CHECK(count_of(r, "[ADAPT-TREE ctx=2600 run") == 2);
    const auto det = matches(r.out, R"(\[ADAPT-TREE DET CHECK\] run1 == run2 \((\d+)/(\d+) tokens)");
    CHECK(det.size() == 1);
    if (det.size() == 1) CHECK(det[0][1].str() == det[0][2].str());
    CHECK(has(r, "[SAMPLED C1 ctx=2600 temp=0.7]"));
    CHECK(has(r, "[MTP W=4    ctx=2600]"));
    CHECK(has(r, "[SAMPLED W4 ctx=2600 temp=0.7]"));
    CHECK(count_of(r, "[PLE ") == 4);   // adapt run 1 and 2, mtp-w4, sampled-w4
    check_free_pages(r, 1);
}

// --node-floor: one table row for each node and each M in {1, 5}. A graph that cannot be captured or started
// gives a time below 0, so each time must be above 0. "hot" is a difference of two times: it must be a number.
void mode_node_floor() {
    const ProcResult r = bench("node_floor", {"--kv-tokens", "8192", "--node-floor"});
    check_run_ok(r);
    CHECK(has(r, "=== NODE FLOOR TABLE"));
    struct Row { std::string name; int m, layers; long long bytes; double cold, hot, prefetch; };
    std::vector<Row> rows;
    for (const std::string& ln : qwen4::tiny::split_lines(r.out)) {
        std::smatch x;
        static const std::regex re(R"(^(.{34}) +(\d+) +(\d+) +(\d+) +(-?[\d.]+) +(-?[\d.]+) +(-?[\d.]+) +(-?[\d.]+) +(-?[\d.]+)$)");
        if (!std::regex_match(ln, x, re)) continue;
        rows.push_back(Row{x[1].str(), std::atoi(x[2].str().c_str()), std::atoi(x[3].str().c_str()),
                           std::atoll(x[4].str().c_str()), std::atof(x[5].str().c_str()), std::atof(x[6].str().c_str()),
                           std::atof(x[7].str().c_str())});
    }
    // 8 nodes, M = 1 and M = 5. The tiny model has 2 GDN layers, 1 QSA layer, 3 layers.
    CHECK(rows.size() == 16);
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& w = rows[i];
        CHECK(w.m == (i < 8 ? 1 : 5));
        const int want_layers = (w.name.rfind("gdn ", 0) == 0) ? 2 : ((w.name.rfind("qsa ", 0) == 0) ? 1 : 3);
        CHECK(w.layers == want_layers);
        CHECK(w.bytes > 0);
        CHECK(w.cold > 0.0);
        CHECK(w.prefetch > 0.0);
        CHECK(w.hot > -1000.0 && w.hot < 1e6);
        if (i >= 8 && rows.size() == 16) {
            CHECK(w.name == rows[i - 8].name);
            CHECK(w.bytes >= rows[i - 8].bytes);   // M = 5 routes to more experts, the other nodes have the same weights
        }
    }
    if (rows.size() == 16) {
        CHECK(rows[0].name.rfind("gdn in_proj_qkv", 0) == 0);
        CHECK(rows[0].bytes == 12582912);          // (2048/16) x (8192/16) tiles x 96 words x 2 bytes (K=6)
        CHECK(rows[7].name.rfind("moe routed experts", 0) == 0);
        CHECK(rows[15].bytes > rows[7].bytes);
    }
}

// Error paths of the bench that a test can reach: no model, a KV pool that is too small, no tokenizer file.
void mode_errors() {
    {
        const std::string missing = (std::filesystem::path(g_model) / "no_such_model").string();
        const ProcResult r = qwen4::tiny::run_process(g_bench, {"--model", missing, "--kv-tokens", "4096"});
        std::printf("---- bench no model: exit code %d ----\n%s\n", r.exit_code, r.out.c_str());
        CHECK(r.started);
        CHECK(r.exit_code == 1);
        CHECK(has(r, "[FAIL] runner.init: "));
        CHECK(!has(r, "[LOADED]"));
    }
    {
        // 80 KV tokens: the prompt of the sweep (68 tokens) fits, 24 more tokens do not.
        const ProcResult r = bench("kv pool too small", {"--kv-tokens", "80", "--gen", "24", "--fork-sweep"});
        CHECK(r.started);
        CHECK(r.exit_code == 1);
        CHECK(has(r, "[LOADED] weights="));
        CHECK(has(r, "=== FORK SWEEP (plain 1W, 24 tokens, prompt 68 tokens) ==="));
        CHECK(has(r, "[FAIL] KV pool exhausted at 81 tokens"));
        CHECK(!has(r, "[SWEEP "));
    }
    {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(g_model) / "tiktoken.model", ec);
        const ProcResult r = bench("no tokenizer file", {"--kv-tokens", "8192", "--gen", "24", "--fork-sweep"});
        CHECK(r.started);
        CHECK(r.exit_code == 1);
        CHECK(has(r, "[LOADED] weights="));   // the runner does not use the tokenizer file
        CHECK(has(r, "[FAIL] tokenizer: "));
        CHECK(!has(r, "=== FORK SWEEP"));
    }
}

}  // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 3) {
        std::printf("usage: test_tiny_bench <path of qwen4_cuda_bench> <mode>\n");
        return 2;
    }
    g_bench = argv[1];
    const std::string mode = argv[2];
    if (!fs::exists(g_bench)) {
        std::printf("[FAIL] bench executable not found: %s\n", g_bench.c_str());
        return 1;
    }
    const fs::path dir = fs::temp_directory_path() /
        ("qwen4_tiny_bench_" + mode + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    g_model = dir.string();
    std::string err;
    if (!qwen4::tiny::write_tiny_model(dir, qwen4::tiny::TinyModelOptions{}, &err)) {
        std::printf("[FAIL] generator: %s\n", err.c_str());
        std::error_code ec;
        fs::remove_all(dir, ec);
        return 1;
    }
    bool known = true;
    if (mode == "default") mode_default();
    else if (mode == "fill_mtp") mode_fill_mtp();
    else if (mode == "prefill_paths") mode_prefill_paths(false);
    else if (mode == "prefill_paths_wide") mode_prefill_paths(true);
    else if (mode == "suite") mode_suite();
    else if (mode == "four_way") mode_four_way();
    else if (mode == "fork_sweep") mode_fork_sweep();
    else if (mode == "long_ctx") mode_long_ctx();
    else if (mode == "node_floor") mode_node_floor();
    else if (mode == "errors") mode_errors();
    else known = false;

    std::error_code ec;
    fs::remove_all(dir, ec);
    CHECK(!fs::exists(dir));
    if (!known) {
        std::printf("[FAIL] unknown mode: %s\n", mode.c_str());
        return 2;
    }
    if (g_fail) {
        std::printf("test_tiny_bench %s: FAILED (%d checks)\n", mode.c_str(), g_fail);
        return 1;
    }
    std::printf("test_tiny_bench %s: all checks passed\n", mode.c_str());
    return 0;
}
