// GPU test of DSparkDrafter on the miniature model (tests/mini_model.hpp builds the file with a small drafter).
// Two drafters: one with random weights (its drafts depend on its context, and the target rejects them: for the
// checkpoint tests), and one whose Markov head knows the first greedy tokens of each test prompt (the target accepts
// its drafts there and rejects them after that part: rounds with 1..8 tokens, rewinds, all verify rows in use).
//   shape counter    a round with the confidence rule counts its shape one time, after the trim (review point S3)
//   rules            INK4060_DRAFT_CONF_RULE 0, 1, 2, 3 and the deep rounds of INK4060_SPEC_SMALL, 1..4 streams: the
//                    output tokens equal plain greedy decode steps; counters; fixed shapes of the measurement tools
//   rule effect      calibrations that make the confidence rule cut each draft but one, or none: the counters and
//                    the draft counts must follow (a rule that does nothing fails), 1 and 3 streams, deep shapes
//   default guard    a drafter with the rule values of the environment: on by default with the row class (deep rounds
//                    occur), off for a runner without it (KV layout, CUDA graphs); INK4060_SPEC_SMALL=1 and =16 from
//                    the environment; the byte budget of the graphs by default; the guard value after a failed init()
//   restore + rules  rounds of 2 and 3 streams with both rules on after a prefix checkpoint restore of each stream
//   trace            the "B" lines of INK4060_SPEC_TRACE
//   checkpoints      save / restore of a prefix checkpoint with INK4060_TURN_FAST masks 0, 7 and 15: equal checkpoint
//                    bytes, equal drafts after a restore, RAM list, SSD file and warm path, layer-1 window, counters
#include "cache/cuda_backend.hpp"
#include "cache/kv_pool.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "core/path_utils.hpp"
#include "core/turn_fast.hpp"
#include "engine/dspark.hpp"
#include "engine/model_runner.hpp"
#include "format/ik4060_loader.hpp"
#include "ink4060_kernels.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#include "mini_model.hpp"

namespace {

constexpr int kChunk = 64;
constexpr int kRounds = 12;        // rounds of one schedule
constexpr int kRefTokens = 110;    // plain greedy tokens of each stream (a round emits 1..8 tokens)
constexpr int kLongPrompt = 100;   // prompt of the checkpoint tests (7 blocks of 16 tokens)
constexpr int kKnownTokens = 44;   // greedy tokens of each prompt that the second drafter knows (5 x 44 pairs <= 256)

void set_env(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1);
    else unsetenv(key);
#endif
}

// The model file, the CUDA backend and the prompts.
struct Rig {
    std::string path;          // model file with the random drafter (the runners load this file)
    std::string path_known;    // the same target with the drafter that knows the greedy text
    std::shared_ptr<CudaMemoryBackend> be;
    InklingConfig cfg;
    std::vector<int32_t> prompts[4];
    std::vector<int32_t> long_prompt;
};

// One KV pool and one runner (its own copy of the target weights).
struct Run {
    Ik4060ModelWeights weights;
    std::unique_ptr<DynamicKvPool> pool;
    ModelRunner runner;
    std::vector<int32_t> ref[4];   // plain greedy tokens of each prompt on this runner
};

// One drafter with its own copy of the weights (init() releases the init-only drafter tensors of the copy).
struct Box {
    Ik4060ModelWeights weights;
    DSparkDrafter d;
};

int make_run(const Rig& rig, Run& run, bool g3) {
    std::string err;
    CHECK(run.weights.load(rig.path, rig.be, false, &err));
    const KvLayout layout = KvLayout::from_config(rig.cfg, g3, g3);
    run.pool = std::make_unique<DynamicKvPool>(layout, 256ULL * layout.global_block_bytes(), 4, rig.be);
    RunnerConfig rc{};
    rc.max_prefill_chunk = kChunk;
    rc.max_seq_len = 512;
    rc.use_cuda_graph = true;
    rc.use_l2_pinning = true;
    rc.enable_dspark = true;
    rc.spec_small = 16;   // row buffers for up to 7 drafts of a stream
    CHECK(run.runner.init(run.weights, *run.pool, rig.be, rc, &err));
    return 0;
}

// known = the drafter that knows the greedy text (accepted drafts); else the random drafter.
int make_box(const Rig& rig, Box& box, const std::function<void(DSparkDrafter&)>& setup, bool known = true) {
    std::string err;
    CHECK(box.weights.load(known ? rig.path_known : rig.path, rig.be, true, &err));
    if (setup) setup(box.d);
    if (!box.d.init(box.weights, rig.be, 1024, kChunk, 4, &err)) {
        std::fprintf(stderr, "DSparkDrafter::init failed: %s\n", err.c_str());
        return 1;
    }
    box.d.set_cuda_graph(true);
    CHECK(box.d.is_ready() && box.d.block_size() == 8 && box.d.num_spec_tokens() == 7);
    return 0;
}

// Plain greedy decode: the reference of each output token.
int plain_ref(Run& run, const std::vector<int32_t>& prompt, int n_tok, std::vector<int32_t>& out) {
    std::string err;
    const SamplingParams greedy{};
    SequenceKvState seq{};
    seq.local_slot_id = run.pool->acquire_local_slot();
    CHECK(seq.local_slot_id >= 0);
    int32_t next = -1;
    CHECK(run.runner.prefill(seq, prompt.data(), static_cast<int>(prompt.size()), true, &next, nullptr, &err));
    out.assign(1, next);
    for (int i = 0; i < n_tok; ++i) {
        CHECK(run.runner.decode_step(seq, out.back(), greedy, &next, nullptr, &err));
        out.push_back(next);
    }
    seq.release_all(*run.pool);
    return 0;
}

// Prefill of one stream with the drafter ingest of each chunk.
int prefill_stream(Run& run, DSparkDrafter& d, const std::vector<int32_t>& prompt, SequenceKvState& seq, DSparkSeqState& ds,
                   int32_t* anchor) {
    std::string err;
    seq.local_slot_id = run.pool->acquire_local_slot();
    CHECK(seq.local_slot_id >= 0);
    d.reset_seq(ds, 0);
    const int n = static_cast<int>(prompt.size());
    auto tap_cb = [&](const __nv_bfloat16* taps, int pos0, int cnt, std::string* cerr) -> bool {
        return d.ingest_context_taps(ds, taps, pos0, cnt, pos0 + cnt == n, cerr);
    };
    if (!run.runner.prefill_with_taps(seq, prompt.data(), n, true, tap_cb, anchor, nullptr, &err)) {
        std::fprintf(stderr, "prefill_with_taps failed: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

struct SpecRun {
    std::vector<int32_t> gen[4];
    DSparkStats st[4];
};

// `rounds` speculative rounds of `n` streams (stream s has prompt s): 1 stream = speculative_step, more =
// speculative_step_multi with all streams in each round. `after_prefill(s, state)`: called for each stream after its
// prefill (it can replace the drafter state of the stream); it returns 0 when it has no failure.
int run_spec(const Rig& rig, Run& run, DSparkDrafter& d, int n, int rounds, SpecRun& out,
             const std::function<int(int, DSparkSeqState&)>& after_prefill = nullptr) {
    std::string err;
    SequenceKvState seqs[4]{};
    DSparkSeqState dseqs[4]{};
    int32_t anchors[4] = {-1, -1, -1, -1};
    for (int s = 0; s < n; ++s) {
        if (prefill_stream(run, d, rig.prompts[s], seqs[s], dseqs[s], &anchors[s]) != 0) return 1;
        if (after_prefill && after_prefill(s, dseqs[s]) != 0) return 1;
        out.gen[s].assign(1, anchors[s]);
        out.st[s] = DSparkStats{};
    }
    for (int r = 0; r < rounds; ++r) {
        std::vector<int32_t> em[4];
        if (n == 1) {
            if (!d.speculative_step(run.runner, seqs[0], dseqs[0], anchors[0], SamplingParams{}, em[0], &out.st[0], &err)) {
                std::fprintf(stderr, "speculative_step failed in round %d: %s\n", r, err.c_str());
                return 1;
            }
        } else {
            DSparkDrafter::SpeculativeStreamItem items[4]{};
            for (int s = 0; s < n; ++s) {
                items[s].seq = &seqs[s];
                items[s].dseq = &dseqs[s];
                items[s].anchor = anchors[s];
                items[s].out_emitted = &em[s];
                items[s].stats = &out.st[s];
            }
            if (!d.speculative_step_multi(run.runner, items, n, &err)) {
                std::fprintf(stderr, "speculative_step_multi(%d) failed in round %d: %s\n", n, r, err.c_str());
                return 1;
            }
        }
        for (int s = 0; s < n; ++s) {
            CHECK(!em[s].empty() && em[s].size() <= 8);
            out.gen[s].insert(out.gen[s].end(), em[s].begin(), em[s].end());
            anchors[s] = em[s].back();
        }
    }
    for (int s = 0; s < n; ++s) {
        d.release_seq(dseqs[s]);
        seqs[s].release_all(*run.pool);
    }
    return 0;
}

// The tokens of each stream against plain greedy decode. A difference prints the exact case.
int same_as_plain(const SpecRun& r, const Run& run, int n, const char* what) {
    for (int s = 0; s < n; ++s) {
        const std::vector<int32_t>& ref = run.ref[s];
        CHECK(r.gen[s].size() > 1 && r.gen[s].size() <= ref.size());
        for (size_t i = 0; i < r.gen[s].size(); ++i) {
            if (r.gen[s][i] != ref[i]) {
                std::fprintf(stderr, "TOKEN DIFFERENCE against plain greedy decode: case '%s', %d streams, stream %d, output token %zu: "
                                     "got %d, plain greedy %d\n", what, n, s, i, r.gen[s][i], ref[i]);
                return 1;
            }
        }
    }
    return 0;
}

size_t tokens_of(const SpecRun& r, int n) {
    size_t t = 0;
    for (int s = 0; s < n; ++s) t += r.gen[s].size();
    return t;
}

// Review point S3: the distinct-shape counter gets a round with the confidence rule one time, with the rows after
// the trim. This must be the first fused round of the process (the set of seen shapes is process-wide).
int test_shape_counter(const Rig& rig, Run& run) {
    // Acceptance 0 at each confidence value: the rule keeps 1 draft for each stream.
    set_env("INK4060_DRAFT_CONF_CAL", "0,0,0,0,0,0,0,0,0");
    Box trim, plain;
    const int rc = make_box(rig, trim, [](DSparkDrafter& d) {
        d.set_conf_rule(2);
        d.set_spec_small(0);
    });
    set_env("INK4060_DRAFT_CONF_CAL", nullptr);
    if (rc != 0) return 1;
    if (make_box(rig, plain, [](DSparkDrafter& d) {
            d.set_conf_rule(0);
            d.set_spec_small(0);
        }) != 0)
        return 1;
    const DSparkSpecCounters c0 = dspark_spec_counters();
    SpecRun a, b, c;
    if (run_spec(rig, run, trim.d, 2, 1, a) != 0) return 1;
    const DSparkSpecCounters c1 = dspark_spec_counters();
    // 3 + 3 drafts were made, 1 + 1 went to the verify: one new shape (1 + 1), not two (3 + 3 is not counted).
    CHECK(a.st[0].total_drafted == 1 && a.st[1].total_drafted == 1);
    CHECK(c1.round_shapes == c0.round_shapes + 1);
    CHECK(c1.conf_fused_streams == c0.conf_fused_streams + 2 && c1.conf_fused_cut == c0.conf_fused_cut + 4);
    if (run_spec(rig, run, trim.d, 2, 2, b) != 0) return 1;
    CHECK(dspark_spec_counters().round_shapes == c1.round_shapes);   // the same shape again
    // The shape 3 + 3 is new for the counter: the round above did not count it before its trim.
    if (run_spec(rig, run, plain.d, 2, 1, c) != 0) return 1;
    CHECK(c.st[0].total_drafted == 3 && c.st[1].total_drafted == 3);
    CHECK(dspark_spec_counters().round_shapes == c1.round_shapes + 1);
    if (same_as_plain(a, run, 2, "shape counter, rule 2") != 0 || same_as_plain(b, run, 2, "shape counter, rule 2") != 0 ||
        same_as_plain(c, run, 2, "shape counter, rule 0") != 0)
        return 1;
    std::printf("[PASS] shape counter: a round with the confidence rule counts one shape, after the trim\n");
    return 0;
}

// INK4060_DRAFT_CONF_RULE 0, 1, 2, 3, 4, 7 with 1..4 streams: the tokens of plain greedy decode, and the counters of the rule.
int test_rules(const Rig& rig, Run& run) {
    size_t tokens = 0;
    uint64_t accepted = 0, drafted = 0, full_rounds = 0;
    // cases 0..5: the drafter that knows the greedy text with rule 0, 1, 2, 3, 4, 7; case 6: the random drafter with rule 7
    static constexpr int kRules[7] = {0, 1, 2, 3, 4, 7, 7};
    for (int kase = 0; kase <= 6; ++kase) {
        const int rule = kRules[kase];
        const bool known = kase < 6;
        Box box;
        if (make_box(rig, box, [rule](DSparkDrafter& d) {
                d.set_conf_rule(rule);
                d.set_spec_small(0);
            }, known) != 0)
            return 1;
        CHECK(box.d.conf_rule() == rule && box.d.spec_small() == 0);
        // Values given by set_conf_rule / set_spec_small have no row class guard.
        CHECK(box.d.conf_rule_for(run.runner) == rule && box.d.spec_small_for(run.runner) == 0);
        for (int n = 1; n <= 4; ++n) {
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, box.d, n, kRounds, r) != 0) return 1;
            char what[96];
            std::snprintf(what, sizeof(what), "INK4060_DRAFT_CONF_RULE=%d, %s drafter", rule, known ? "known-text" : "random");
            if (same_as_plain(r, run, n, what) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.conf_flags == rule && c1.small_mode == 0);
            // bit 0: each 1-stream step uses the rule; bit 1: each stream of a round of 2 or 3 streams; bit 2: each
            // stream of a round of 4 streams.
            const uint64_t steps = (n == 1 && (rule & 1)) ? kRounds : 0;
            const uint64_t fused = (((n == 2 || n == 3) && (rule & 2)) || (n == 4 && (rule & 4))) ? static_cast<uint64_t>(kRounds) * n : 0;
            CHECK(c1.conf_steps == c0.conf_steps + steps && c1.conf_fused_streams == c0.conf_fused_streams + fused);
            if (steps == 0) CHECK(c1.conf_cut == c0.conf_cut);
            if (fused == 0) CHECK(c1.conf_fused_cut == c0.conf_fused_cut);
            CHECK(c1.small_deep2 == c0.small_deep2 && c1.small_deep3 == c0.small_deep3);
            for (int s = 0; s < n; ++s) {
                CHECK(r.st[s].total_rounds == static_cast<uint64_t>(kRounds));
                CHECK(r.st[s].total_emitted + 1 == r.gen[s].size());
                CHECK(r.st[s].total_drafted >= static_cast<uint64_t>(kRounds) && r.st[s].total_drafted <= 7ULL * kRounds);
                // Without the rule for this stream count: 3 drafts for each stream of a fused round.
                if (n >= 2 && fused == 0) CHECK(r.st[s].total_drafted == 3ULL * kRounds);
                if (known) {
                    accepted += r.st[s].total_accepted_drafts;
                    drafted += r.st[s].total_drafted;
                    for (int dn = 1; dn <= kSpecMaxDrafts; ++dn) full_rounds += r.st[s].hist.n[dn][dn];
                    // The known part of the text gives accepted drafts, the part after it rejected ones.
                    CHECK(r.st[s].total_accepted_drafts >= 8 && r.st[s].total_accepted_drafts < r.st[s].total_drafted);
                }
            }
            tokens += tokens_of(r, n);
        }
        box.d.shutdown();
        CHECK(!box.d.is_ready());
    }
    std::printf("[PASS] confidence rule 0, 1, 2, 3, 4, 7 with 1..4 streams: %zu tokens equal to plain greedy decode; known-text drafter: "
                "%llu of %llu drafts accepted, %llu stream-rounds with all drafts accepted\n", tokens,
                static_cast<unsigned long long>(accepted), static_cast<unsigned long long>(drafted),
                static_cast<unsigned long long>(full_rounds));
    return 0;
}

// Deep rounds of INK4060_SPEC_SMALL (budget of 16 rows: 7 + 7 and 5 + 4 + 4 drafts), with and without the
// confidence rule, and the fixed shapes of the measurement tools.
int test_deep_rounds(const Rig& rig, Run& run) {
    size_t tokens = 0;
    // Time model with rows that cost nothing: the deep shape is then used at once (spec_small_plan).
    const char* kFreeRows = ",,,,,,0,0,,,0";
    for (int rule = 0; rule <= 3; rule += 3) {
        set_env("INK4060_SPEC_SMALL_COST", kFreeRows);
        Box box;
        const int rc = make_box(rig, box, [rule](DSparkDrafter& d) {
            d.set_conf_rule(rule);
            d.set_spec_small(16);
        });
        set_env("INK4060_SPEC_SMALL_COST", nullptr);
        if (rc != 0) return 1;
        CHECK(box.d.spec_small() == 16 && box.d.spec_small_for(run.runner) == 16 && box.d.conf_rule() == rule);
        for (int n = 1; n <= 4; ++n) {
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, box.d, n, kRounds, r) != 0) return 1;
            char what[64];
            std::snprintf(what, sizeof(what), "INK4060_SPEC_SMALL=16 deep rounds, INK4060_DRAFT_CONF_RULE=%d", rule);
            if (same_as_plain(r, run, n, what) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.small_mode == 16 && c1.conf_flags == rule);
            CHECK(c1.small_deep2 == c0.small_deep2 + (n == 2 ? kRounds : 0));
            CHECK(c1.small_deep3 == c0.small_deep3 + (n == 3 ? kRounds : 0));
            if (n == 2 || n == 3) CHECK(c1.small_switches == c0.small_switches + 1);   // the first deep round
            if (rule == 0) {
                // all drafts of the deep shape go to the verify
                if (n == 2) CHECK(r.st[0].total_drafted == 7ULL * kRounds && r.st[1].total_drafted == 7ULL * kRounds);
                if (n == 3) CHECK(r.st[0].total_drafted == 5ULL * kRounds && r.st[1].total_drafted == 4ULL * kRounds &&
                                  r.st[2].total_drafted == 4ULL * kRounds);
                if (n == 4) CHECK(r.st[3].total_drafted == 3ULL * kRounds);
            } else if (n == 2 || n == 3) {
                // the rule trims the drafts of the deep shape
                CHECK(c1.conf_fused_streams == c0.conf_fused_streams + static_cast<uint64_t>(kRounds) * n);
                CHECK(r.st[0].total_drafted <= (n == 2 ? 7ULL : 5ULL) * kRounds);
            }
            tokens += tokens_of(r, n);
        }
        if (rule == 3) {
            // Measurement phases (set_small_override): "o" = the rules of before (3 drafts, no confidence rule),
            // "c" = the configured rules with the confidence trim, fixed shapes for 1, 2 and 3 streams.
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun o1, o2, c2, f1, f2, f3, bad;
            box.d.set_small_override(0);
            if (run_spec(rig, run, box.d, 1, kRounds, o1) != 0 || run_spec(rig, run, box.d, 2, kRounds, o2) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.conf_steps == c0.conf_steps && c1.conf_fused_streams == c0.conf_fused_streams && c1.small_deep2 == c0.small_deep2);
            CHECK(o2.st[0].total_drafted == 3ULL * kRounds && o2.st[1].total_drafted == 3ULL * kRounds);
            box.d.set_small_override(3);
            if (run_spec(rig, run, box.d, 2, kRounds, c2) != 0) return 1;
            const DSparkSpecCounters c2c = dspark_spec_counters();
            CHECK(c2c.conf_fused_streams == c1.conf_fused_streams + 2ULL * kRounds && c2c.small_deep2 == c1.small_deep2 + kRounds);
            const int n7[1] = {7}, n44[2] = {4, 4}, n544[3] = {5, 4, 4}, n99[2] = {9, 9};
            box.d.set_small_override(2, n7, 1);
            if (run_spec(rig, run, box.d, 1, kRounds, f1) != 0) return 1;
            CHECK(f1.st[0].total_drafted == 7ULL * kRounds);
            CHECK(dspark_spec_counters().conf_steps == c2c.conf_steps);   // a fixed count: no confidence rule
            box.d.set_small_override(2, n44, 2);
            if (run_spec(rig, run, box.d, 2, kRounds, f2) != 0) return 1;
            CHECK(f2.st[0].total_drafted == 4ULL * kRounds && f2.st[1].total_drafted == 4ULL * kRounds);
            box.d.set_small_override(2, n544, 3);
            if (run_spec(rig, run, box.d, 3, kRounds, f3) != 0) return 1;
            CHECK(f3.st[0].total_drafted == 5ULL * kRounds && f3.st[1].total_drafted == 4ULL * kRounds && f3.st[2].total_drafted == 4ULL * kRounds);
            // counts above the buffers are cut to the largest count of a stream; a shape for another stream count is not used
            box.d.set_small_override(2, n99, 2);
            if (run_spec(rig, run, box.d, 2, 2, bad) != 0) return 1;
            CHECK(bad.st[0].total_drafted == 14 && bad.st[1].total_drafted == 14);
            SpecRun other;
            if (run_spec(rig, run, box.d, 3, 2, other) != 0) return 1;
            CHECK(other.st[0].total_drafted == 6 && other.st[2].total_drafted == 6);
            box.d.set_small_override(-1);
            const SpecRun* all[] = {&o1, &o2, &c2, &f1, &f2, &f3, &bad, &other};
            const int all_n[] = {1, 2, 2, 1, 2, 3, 2, 3};
            for (size_t i = 0; i < 8; ++i) {
                if (same_as_plain(*all[i], run, all_n[i], "measurement phase or fixed shape") != 0) return 1;
                tokens += tokens_of(*all[i], all_n[i]);
            }
        }
    }
    std::printf("[PASS] deep rounds (7 + 7, 5 + 4 + 4) with and without the confidence rule, fixed shapes: %zu tokens equal "
                "to plain greedy decode\n", tokens);
    return 0;
}

// Review 2, point S4: a confidence rule that does nothing must fail. Calibration "0" = the acceptance of a draft is 0
// at each confidence value, so the rule keeps 1 draft; calibration "1" = each draft is accepted, so the rule keeps
// all drafts. The counters of the cut drafts and the draft counts of the verify must follow, for a 1-stream step,
// for a round of 3 streams and for the deep shapes 7 + 7 and 5 + 4 + 4.
int test_rule_effect(const Rig& rig, Run& run) {
    size_t tokens = 0;
    const char* kFreeRows = ",,,,,,0,0,,,0";
    for (int cal = 0; cal <= 1; ++cal) {
        const uint64_t R = kRounds;
        set_env("INK4060_DRAFT_CONF_CAL", cal == 0 ? "0,0,0,0,0,0,0,0,0" : "1,1,1,1,1,1,1,1,1");
        Box box, deep;
        int rc = make_box(rig, box, [](DSparkDrafter& d) {
            d.set_conf_rule(3);
            d.set_spec_small(0);
        });
        set_env("INK4060_SPEC_SMALL_COST", kFreeRows);
        if (rc == 0) {
            rc = make_box(rig, deep, [](DSparkDrafter& d) {
                d.set_conf_rule(3);
                d.set_spec_small(16);
            });
        }
        set_env("INK4060_SPEC_SMALL_COST", nullptr);
        set_env("INK4060_DRAFT_CONF_CAL", nullptr);
        if (rc != 0) return 1;
        const char* what = cal == 0 ? "confidence rule that cuts to 1 draft" : "confidence rule that keeps all drafts";
        {
            // 1-stream steps: 7 drafts are made; the verify gets 1 (6 cut) or all 7 (none cut).
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, box.d, 1, kRounds, r) != 0 || same_as_plain(r, run, 1, what) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.conf_steps == c0.conf_steps + R);
            CHECK(c1.conf_cut == c0.conf_cut + (cal == 0 ? 6 * R : 0));
            CHECK(r.st[0].total_drafted == (cal == 0 ? R : 7 * R));
            if (cal == 0) CHECK(c1.conf_cut > c0.conf_cut && r.st[0].total_drafted < 7 * R);
            tokens += tokens_of(r, 1);
        }
        {
            // rounds of 3 streams, 3 + 3 + 3 drafts made: 1 + 1 + 1 (6 cut for each round) or all
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, box.d, 3, kRounds, r) != 0 || same_as_plain(r, run, 3, what) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.conf_fused_streams == c0.conf_fused_streams + 3 * R);
            CHECK(c1.conf_fused_cut == c0.conf_fused_cut + (cal == 0 ? 6 * R : 0));
            if (cal == 0) CHECK(c1.conf_fused_cut > c0.conf_fused_cut);
            for (int s = 0; s < 3; ++s) CHECK(r.st[s].total_drafted == (cal == 0 ? R : 3 * R));
            tokens += tokens_of(r, 3);
        }
        for (int n = 2; n <= 3; ++n) {
            // deep shapes with rule 3: 7 + 7 (12 cut for each round) and 5 + 4 + 4 (10 cut for each round), or all
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, deep.d, n, kRounds, r) != 0 || same_as_plain(r, run, n, what) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.small_deep2 == c0.small_deep2 + (n == 2 ? R : 0) && c1.small_deep3 == c0.small_deep3 + (n == 3 ? R : 0));
            CHECK(c1.conf_fused_streams == c0.conf_fused_streams + static_cast<uint64_t>(n) * R);
            const uint64_t made = n == 2 ? 14 : 13;
            CHECK(c1.conf_fused_cut == c0.conf_fused_cut + (cal == 0 ? (made - static_cast<uint64_t>(n)) * R : 0));
            if (cal == 0) CHECK(c1.conf_fused_cut > c0.conf_fused_cut);
            uint64_t drafted = 0;
            for (int s = 0; s < n; ++s) drafted += r.st[s].total_drafted;
            CHECK(drafted == (cal == 0 ? static_cast<uint64_t>(n) : made) * R);
            tokens += tokens_of(r, n);
        }
    }
    std::printf("[PASS] rule effect: the confidence rule cuts to 1 draft (1 stream: 6 of 7; 3 streams: 6 of 9; deep shapes: 12 of "
                "14 and 10 of 13) or keeps all drafts by its calibration: %zu tokens equal to plain greedy decode\n", tokens);
    return 0;
}

// Review 2, point S4: rounds of 2 and 3 streams with both rules on (deep shapes and the confidence trim) after a
// prefix checkpoint restore of each stream: the drafter state of each stream is saved after the prefill, released
// and restored from the RAM list, then the rounds run. The tokens must be those of plain greedy decode.
int test_restore_rounds(const Rig& rig, Run& run) {
    const char* kFreeRows = ",,,,,,0,0,,,0";
    set_env("INK4060_SPEC_SMALL_COST", kFreeRows);
    Box box;
    const int rc = make_box(rig, box, [](DSparkDrafter& d) {
        d.set_conf_rule(3);
        d.set_spec_small(16);
    });
    set_env("INK4060_SPEC_SMALL_COST", nullptr);
    if (rc != 0) return 1;
    DSparkDrafter& d = box.d;
    size_t tokens = 0;
    uint64_t restores = 0;
    for (int n = 2; n <= 3; ++n) {
        const size_t entries0 = d.prefix_cache_entries();
        auto restore = [&](int s, DSparkSeqState& ds) -> int {
            const int P = static_cast<int>(rig.prompts[s].size());
            const uint64_t hash = 0xE000ULL + static_cast<uint64_t>(n) * 16 + static_cast<uint64_t>(s);
            CHECK(ds.ctx_len == P && ds.has_f_rnn);
            CHECK(d.save_prefix_checkpoint(hash, ds, 512ULL * 1024 * 1024, P));
            d.release_seq(ds);
            ds = DSparkSeqState{};
            CHECK(d.restore_prefix_checkpoint(hash, ds, P));
            CHECK(ds.ctx_start == 0 && ds.ctx_len == P && ds.has_f_rnn && !ds.global_blocks.empty());
            ++restores;
            return 0;
        };
        const DSparkSpecCounters c0 = dspark_spec_counters();
        SpecRun live, rest;
        if (run_spec(rig, run, d, n, kRounds, live) != 0) return 1;
        const DSparkSpecCounters c1 = dspark_spec_counters();
        if (run_spec(rig, run, d, n, kRounds, rest, restore) != 0) return 1;
        const DSparkSpecCounters c2 = dspark_spec_counters();
        CHECK(d.prefix_cache_entries() == entries0 + static_cast<size_t>(n));
        if (same_as_plain(live, run, n, "both rules on, live drafter state") != 0 ||
            same_as_plain(rest, run, n, "both rules on, after a prefix checkpoint restore") != 0)
            return 1;
        // both rules were in use in the rounds after the restore: deep shape in each round, trim of each stream
        CHECK((n == 2 ? c2.small_deep2 - c1.small_deep2 : c2.small_deep3 - c1.small_deep3) == static_cast<uint64_t>(kRounds));
        CHECK(c2.conf_fused_streams == c1.conf_fused_streams + static_cast<uint64_t>(kRounds) * n);
        CHECK((n == 2 ? c1.small_deep2 - c0.small_deep2 : c1.small_deep3 - c0.small_deep3) == static_cast<uint64_t>(kRounds));
        for (int s = 0; s < n; ++s) {
            // the restored state drafts as the live state does: accepted drafts in the known part of the text
            CHECK(rest.st[s].total_accepted_drafts >= 8);
            CHECK(rest.st[s].total_rounds == static_cast<uint64_t>(kRounds));
        }
        tokens += tokens_of(rest, n);
    }
    d.shutdown();
    std::printf("[PASS] rounds of 2 and 3 streams with both rules on after %llu prefix checkpoint restores: %zu tokens equal to "
                "plain greedy decode\n", static_cast<unsigned long long>(restores), tokens);
    return 0;
}

// The rule values of the environment (no variable is set in the test): on by default with the row class, and the
// guard of the runner turns them off for a runner without one row class.
int test_default_guard(const Rig& rig, Run& run, Run& run_fp32) {
    CHECK(ModelRunner::one_row_class_env() && ModelRunner::spec_small_env() == 16);
    CHECK(run.runner.one_row_class() && !run_fp32.runner.one_row_class());
    CHECK(std::strcmp(row_class_split(run_fp32.runner.row_class_inputs()), "global KV layout (not k3v3)") == 0);
    // The byte budget of the decode graphs by default (review 2, blocker B1): the two rules are in force by the
    // process switches and INK4060_GRAPH_CACHE_MIB is not set, so the runners of this test have the 120 MiB that
    // production sets by name, and the graphs of all rounds of this test stayed inside it.
    CHECK(ModelRunner::draft_rules_env());
    if (!std::getenv("INK4060_GRAPH_CACHE_MIB")) {
        CHECK(ModelRunner::graph_cache_limit_bytes(kChunk, true) == 120ULL * 1024 * 1024);
        CHECK(ModelRunner::graph_cache_limit_bytes(kChunk, false) == 0);
        const DecodeCudaGraph::BudgetInfo bi = DecodeCudaGraph::budget_info();
        CHECK(bi.limit_bytes == 120ULL * 1024 * 1024 && bi.used_bytes <= bi.limit_bytes);
        CHECK(bi.graphs >= 1 && bi.graphs <= 16);
        std::printf("[INFO] byte budget of the decode graphs by default: limit %.0f MiB, %zu graphs in the budget, peak %.1f MiB, "
                    "%llu evictions, %zu graphs alive in the process\n", bi.limit_bytes / 1048576.0, bi.graphs,
                    bi.peak_bytes / 1048576.0, static_cast<unsigned long long>(bi.evictions), bi.alive_graphs);
    }
    // Time model with rows that cost nothing: the deep shape is used at once when the mode is in force.
    const char* kFreeRows = ",,,,,,0,0,,,0";
    Box def, off;
    set_env("INK4060_SPEC_SMALL_COST", kFreeRows);
    const int rc_def = make_box(rig, def, nullptr);
    set_env("INK4060_SPEC_SMALL_COST", nullptr);
    if (rc_def != 0) return 1;
    if (make_box(rig, off, [](DSparkDrafter& d) {
            d.set_conf_rule(0);
            d.set_spec_small(0);
        }) != 0)
        return 1;
    CHECK(def.d.spec_small() == 16 && def.d.conf_rule() == 3);
    CHECK(dspark_spec_counters().small_mode == 0 && dspark_spec_counters().conf_flags == 0);   // the drafter of the last init()
    // With the row class: the defaults are in force, and the tokens are those of plain greedy decode.
    CHECK(def.d.spec_small_for(run.runner) == 16 && def.d.conf_rule_for(run.runner) == 3);
    CHECK(dspark_spec_counters().small_mode == 16 && dspark_spec_counters().conf_flags == 3);
    size_t tokens = 0;
    for (int n = 1; n <= 4; ++n) {
        const DSparkSpecCounters c0 = dspark_spec_counters();
        SpecRun r;
        if (run_spec(rig, run, def.d, n, kRounds, r) != 0) return 1;
        if (same_as_plain(r, run, n, "default rule values (no variable set)") != 0) return 1;
        const DSparkSpecCounters c1 = dspark_spec_counters();
        CHECK(c1.conf_steps == c0.conf_steps + (n == 1 ? kRounds : 0));
        CHECK(c1.conf_fused_streams == c0.conf_fused_streams + ((n == 2 || n == 3) ? static_cast<uint64_t>(kRounds) * n : 0));
        // the default mode 16 is in use: each round of 2 and of 3 streams has the deep shape
        CHECK(c1.small_deep2 == c0.small_deep2 + (n == 2 ? kRounds : 0));
        CHECK(c1.small_deep3 == c0.small_deep3 + (n == 3 ? kRounds : 0));
        tokens += tokens_of(r, n);
    }
    // CUDA graphs off: verify launches with host positions, no row class, the rules are off for the rounds.
    run.runner.set_cuda_graph(false);
    CHECK(!run.runner.one_row_class() && def.d.spec_small_for(run.runner) == 0 && def.d.conf_rule_for(run.runner) == 0);
    CHECK(std::strcmp(row_class_split(run.runner.row_class_inputs()), "CUDA graphs off") == 0);
    run.runner.set_cuda_graph(true);
    CHECK(run.runner.one_row_class() && def.d.conf_rule_for(run.runner) == 3);
    // A runner without the row class (FP32 global attention of the k8v4 layout): the rules are off, the rounds are
    // those of a drafter with both rules off (same draft counts, same tokens), and no rule counter moves.
    CHECK(def.d.spec_small_for(run_fp32.runner) == 0 && def.d.conf_rule_for(run_fp32.runner) == 0);
    CHECK(dspark_spec_counters().small_mode == 0 && dspark_spec_counters().conf_flags == 0);
    for (int n = 1; n <= 3; ++n) {
        const DSparkSpecCounters c0 = dspark_spec_counters();
        SpecRun a, b;
        if (run_spec(rig, run_fp32, def.d, n, kRounds, a) != 0 || run_spec(rig, run_fp32, off.d, n, kRounds, b) != 0) return 1;
        const DSparkSpecCounters c1 = dspark_spec_counters();
        CHECK(c1.conf_steps == c0.conf_steps && c1.conf_fused_streams == c0.conf_fused_streams && c1.small_deep2 == c0.small_deep2 &&
              c1.small_deep3 == c0.small_deep3);
        for (int s = 0; s < n; ++s) {
            CHECK(a.gen[s] == b.gen[s]);
            CHECK(a.st[s].total_drafted == b.st[s].total_drafted && a.st[s].total_accepted_drafts == b.st[s].total_accepted_drafts);
            if (n >= 2) CHECK(a.st[s].total_drafted == 3ULL * kRounds);
        }
    }
    // INK4060_SPEC_SMALL=1 from the environment (review 2, point S1). The process has one row class, so the mode in
    // force is the budget of 16 rows (the promotion). On a runner without the row class the round has the class rule
    // of "1" again (3 streams: 4 + 4 + 4 drafts, 15 rows, the row class of the 12-row round; 2 streams: no change),
    // not the round of before, and the tokens are those of the drafter with both rules off on that runner.
    size_t kept_tokens = 0;
    {
        set_env("INK4060_SPEC_SMALL", "1");
        set_env("INK4060_SPEC_SMALL_COST", kFreeRows);
        Box one;
        const int rc_one = make_box(rig, one, nullptr);
        set_env("INK4060_SPEC_SMALL", "16");
        Box by_name;
        const int rc_name = make_box(rig, by_name, nullptr);
        set_env("INK4060_SPEC_SMALL", nullptr);
        set_env("INK4060_SPEC_SMALL_COST", nullptr);
        if (rc_one != 0 || rc_name != 0) return 1;
        // "16" by name: no guard for the mode (the confidence rule keeps its guard). Value only: no round is run.
        CHECK(by_name.d.spec_small() == 16 && by_name.d.spec_small_for(run_fp32.runner) == 16 &&
              by_name.d.spec_small_for(run.runner) == 16 && by_name.d.conf_rule_for(run_fp32.runner) == 0);
        CHECK(one.d.spec_small() == 16 && one.d.conf_rule() == 3);
        CHECK(one.d.spec_small_for(run.runner) == 16 && dspark_spec_counters().small_mode == 16);
        CHECK(one.d.spec_small_for(run_fp32.runner) == 1 && dspark_spec_counters().small_mode == 1);
        CHECK(one.d.conf_rule_for(run_fp32.runner) == 0);
        for (int n = 2; n <= 3; ++n) {
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun a, b;
            if (run_spec(rig, run_fp32, one.d, n, kRounds, a) != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            if (run_spec(rig, run_fp32, off.d, n, kRounds, b) != 0) return 1;
            CHECK(c1.small_mode == 1 && c1.conf_flags == 0);
            CHECK(c1.conf_fused_streams == c0.conf_fused_streams && c1.small_deep2 == c0.small_deep2);
            CHECK(c1.small_deep3 == c0.small_deep3 + (n == 3 ? kRounds : 0));
            for (int s = 0; s < n; ++s) {
                CHECK(a.st[s].total_drafted == (n == 3 ? 4ULL : 3ULL) * kRounds && b.st[s].total_drafted == 3ULL * kRounds);
                const size_t common = std::min(a.gen[s].size(), b.gen[s].size());
                CHECK(common > static_cast<size_t>(kRounds));
                for (size_t i = 0; i < common; ++i) {
                    if (a.gen[s][i] != b.gen[s][i]) {
                        std::fprintf(stderr, "TOKEN DIFFERENCE: INK4060_SPEC_SMALL=1 class kept against the rules off, runner without "
                                             "the row class, %d streams, stream %d, output token %zu: %d against %d\n", n, s, i,
                                     a.gen[s][i], b.gen[s][i]);
                        return 1;
                    }
                }
                kept_tokens += common;
            }
        }
        // With the row class on the runner the promoted mode has the shapes of "16": deep rounds, plain greedy tokens.
        for (int n = 2; n <= 3; ++n) {
            const DSparkSpecCounters c0 = dspark_spec_counters();
            SpecRun r;
            if (run_spec(rig, run, one.d, n, kRounds, r) != 0) return 1;
            if (same_as_plain(r, run, n, "INK4060_SPEC_SMALL=1 from the environment, promoted to 16") != 0) return 1;
            const DSparkSpecCounters c1 = dspark_spec_counters();
            CHECK(c1.small_mode == 16 && c1.conf_flags == 3);
            CHECK(c1.small_deep2 == c0.small_deep2 + (n == 2 ? kRounds : 0) && c1.small_deep3 == c0.small_deep3 + (n == 3 ? kRounds : 0));
            tokens += tokens_of(r, n);
        }
    }
    // Review 2, point S5: an init() that fails must not keep the guard value of the init() before it.
    {
        std::string err;
        RunnerConfig rc{};
        rc.max_prefill_chunk = kChunk;
        rc.max_seq_len = 512;
        rc.use_cuda_graph = true;
        rc.use_l2_pinning = true;
        rc.enable_dspark = true;
        rc.spec_small = 16;
        ModelRunner r2;
        CHECK(r2.init(run.weights, *run.pool, rig.be, rc, &err));
        CHECK(r2.one_row_class());
        Ik4060ModelWeights no_tensors;   // not loaded: bind_weights() fails at the first tensor
        CHECK(!r2.init(no_tensors, *run.pool, rig.be, rc, &err));
        CHECK(err.find("Missing required tensor") != std::string::npos);
        CHECK(!r2.one_row_class());
        r2.shutdown();
    }
    std::printf("[PASS] default rule values: 16 and 3 with the row class (%zu tokens equal to plain greedy decode, deep rounds "
                "in use), off for a runner without it; INK4060_SPEC_SMALL=1 without the row class keeps its class rule (%zu "
                "tokens equal to the rules off); guard value reset by a failed init()\n", tokens, kept_tokens);
    return 0;
}

// INK4060_SPEC_TRACE: the "B" line of each stream-round that reads the confidence values (with the rule, and in a
// measurement phase "o" that keeps all drafts), and the "R" lines.
int test_trace(const Rig& rig, Run& run) {
    namespace fs = std::filesystem;
    const fs::path file = fs::temp_directory_path() /
                          ("ink4060_drafter_trace_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");
    const std::string file_str = path_to_utf8_str(file);
    set_env("INK4060_SPEC_TRACE", file_str.c_str());
    Box box;
    const int rc = make_box(rig, box, [](DSparkDrafter& d) {
        d.set_conf_rule(3);
        d.set_spec_small(0);
    });
    set_env("INK4060_SPEC_TRACE", nullptr);
    if (rc != 0) return 1;
    SpecRun a, b, c, e;
    if (run_spec(rig, run, box.d, 1, 3, a) != 0 || run_spec(rig, run, box.d, 2, 3, b) != 0) return 1;
    box.d.set_small_override(0);   // phase "o": the confidence is read for the trace, the rule is not used
    const DSparkSpecCounters c0 = dspark_spec_counters();
    if (run_spec(rig, run, box.d, 1, 3, c) != 0 || run_spec(rig, run, box.d, 2, 3, e) != 0) return 1;
    CHECK(dspark_spec_counters().conf_steps == c0.conf_steps && dspark_spec_counters().conf_fused_streams == c0.conf_fused_streams);
    CHECK(e.st[0].total_drafted == 9 && e.st[1].total_drafted == 9);
    if (same_as_plain(a, run, 1, "trace") != 0 || same_as_plain(b, run, 2, "trace") != 0 || same_as_plain(c, run, 1, "trace") != 0 ||
        same_as_plain(e, run, 2, "trace") != 0)
        return 1;
    box.d.shutdown();   // closes the trace file
    std::ifstream in(file);
    CHECK(in.good());
    int b1 = 0, b2 = 0, rl = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("B 1 0 ", 0) == 0) ++b1;
        if (line.rfind("B 2 ", 0) == 0) ++b2;
        if (line.rfind("R ", 0) == 0) ++rl;
    }
    in.close();
    std::error_code ec;
    fs::remove(file, ec);
    CHECK(b1 == 6 && b2 == 12 && rl == 6 + 12);
    std::printf("[PASS] trace: %d + %d confidence lines, %d round lines\n", b1, b2, rl);
    return 0;
}

struct CkptBytes {
    int32_t ctx_start = -1, ctx_len = -1;
    std::vector<uint16_t> f_rnn;
    std::vector<uint8_t> rings, blocks;
};

// Prefix checkpoints through the drafter with INK4060_TURN_FAST masks 0, 7 and 15.
int test_checkpoints(const Rig& rig, Run& run) {
    namespace fs = std::filesystem;
    std::string err;
    const SamplingParams greedy{};
    const size_t kRam = 512ULL * 1024 * 1024;
    const int P = kLongPrompt;
    const fs::path dir = fs::temp_directory_path() /
                         ("ink4060_drafter_ckpt_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const KvLayout layout = run.pool->layout();
    auto ssd = std::make_shared<SsdCacheStore>();
    CHECK(ssd->open(path_to_utf8_str(dir), 256ULL * 1024 * 1024,
                    compute_ssd_namespace_key(run.weights.fingerprint().lo, run.weights.fingerprint().hi, layout), layout, &err));

    // The random drafter: its drafts depend on its context (rings, layer-1 blocks, recurrent context), so equal
    // drafts show an equal restored state.
    Box box;
    if (make_box(rig, box, [](DSparkDrafter& d) {
            d.set_conf_rule(0);
            d.set_spec_small(0);
        }, false) != 0)
        return 1;
    DSparkDrafter& d = box.d;
    CHECK(d.max_global_blocks() == 64 && d.free_global_blocks() == 64);
    SequenceKvState seq{};
    DSparkSeqState ds{};
    int32_t anchor = -1;
    if (prefill_stream(run, d, rig.long_prompt, seq, ds, &anchor) != 0) return 1;
    CHECK(ds.ctx_start == 0 && ds.ctx_len == P && ds.has_f_rnn && ds.global_blocks.size() == 7);
    // The drafts of the live state: the reference of each restored state.
    std::vector<int32_t> ref_drafts;
    CHECK(d.draft_block(ds, anchor, P, greedy, ref_drafts, nullptr, &err, 7));
    CHECK(ref_drafts.size() == 7);
    auto drafts_equal = [&](DSparkDrafter& dr, DSparkSeqState& s, const std::vector<int32_t>& want) {
        std::vector<int32_t> got;
        std::string e;
        return dr.draft_block(s, anchor, P, greedy, got, nullptr, &e, 7) && got == want;
    };
    {
        // The drafts follow the context: the context of another prompt gives other drafts.
        SequenceKvState seq_o{};
        DSparkSeqState other{};
        int32_t anchor_o = -1;
        std::vector<int32_t> other_prompt(rig.long_prompt.rbegin(), rig.long_prompt.rend());
        if (prefill_stream(run, d, other_prompt, seq_o, other, &anchor_o) != 0) return 1;
        CHECK(!drafts_equal(d, other, ref_drafts));
        d.release_seq(other);
        seq_o.release_all(*run.pool);
        CHECK(drafts_equal(d, ds, ref_drafts));   // the live state again (its ring went through the slot list)
    }
    const size_t ring_bytes = 2ULL * 64 * 2 * 256 * sizeof(uint16_t);   // 2 local layers x window x (K, V) x KV width
    const size_t block_bytes = 16ULL * 2 * 144;                         // 16 tokens x KV heads x 144 B
    const size_t entry_bytes = ring_bytes + 7 * block_bytes + 256 * sizeof(uint16_t);

    // Guards: no recurrent context, wrong context length, an entry above the RAM budget with no SSD store.
    {
        DSparkSeqState fresh{};
        d.reset_seq(fresh, 0);
        CHECK(!d.save_prefix_checkpoint(0x10, fresh, kRam, -1));
        CHECK(!d.save_prefix_checkpoint(0x10, ds, kRam, P - 1));
        CHECK(!d.save_prefix_checkpoint(0x10, ds, entry_bytes - 1, P));
        CHECK(d.prefix_cache_entries() == 0);
    }

    // RAM only, mask 0 and mask 7: plain and staged copies; the RAM list with a budget of one entry.
    set_turn_fast_override(0);
    CHECK(turn_fast_env() == 0);
    DSparkTurnStats t0 = d.turn_stats();
    CHECK(d.save_prefix_checkpoint(0xA0, ds, entry_bytes, P));
    DSparkTurnStats t1 = d.turn_stats();
    CHECK(t1.save_plain == t0.save_plain + 1 && t1.save_stage == t0.save_stage && t1.ssd_sync == 0 && t1.ssd_async == 0);
    CHECK(d.prefix_cache_entries() == 1);
    set_turn_fast_override(7);
    CHECK(turn_fast_env() == 7);
    CHECK(d.save_prefix_checkpoint(0xA7, ds, entry_bytes, P));   // evicts the entry 0xA0 (budget of one entry)
    DSparkTurnStats t2 = d.turn_stats();
    CHECK(t2.save_stage == t1.save_stage + 1 && t2.save_plain == t1.save_plain && t2.stage_allocs == 1 && t2.stage_bytes > 0);
    CHECK(d.prefix_cache_entries() == 1);
    {
        DSparkSeqState r{};
        CHECK(!d.restore_prefix_checkpoint(0xA0, r, P));   // evicted, no SSD store
        CHECK(!d.restore_prefix_checkpoint(0xA7, r, P - 1));   // wrong context length
        CHECK(d.restore_prefix_checkpoint(0xA7, r, P));
        CHECK(r.ctx_start == 0 && r.ctx_len == P && r.has_f_rnn && r.global_blocks.size() == 7);
        CHECK(drafts_equal(d, r, ref_drafts));
        d.release_seq(r);
    }

    // With the SSD store. A hit in the RAM list writes the missing file. Masks 0, 7 and 15 give the same file bytes.
    d.attach_ssd_store(ssd);
    DSparkTurnStats t3 = d.turn_stats();
    CHECK(!ssd->has_dspark_checkpoint(0xA7));
    CHECK(d.save_prefix_checkpoint(0xA7, ds, kRam, P));
    CHECK(ssd->has_dspark_checkpoint(0xA7) && d.turn_stats().ssd_sync == t3.ssd_sync + 1);
    CHECK(d.save_prefix_checkpoint(0xA7, ds, kRam, P));   // in RAM and on the SSD: nothing to do
    CHECK(d.turn_stats().ssd_sync == t3.ssd_sync + 1 && d.turn_stats().save_stage == t3.save_stage);
    const int masks[3] = {0, 7, 15};
    CkptBytes bytes[3];
    for (int i = 0; i < 3; ++i) {
        const uint64_t hash = 0xB00 + static_cast<uint64_t>(masks[i]);
        set_turn_fast_override(masks[i]);
        const DSparkTurnStats a = d.turn_stats();
        CHECK(d.save_prefix_checkpoint(hash, ds, kRam, P));
        d.drain_ssd_writes();   // mask 15: the writer thread has the file
        const DSparkTurnStats b = d.turn_stats();
        CHECK(b.save_plain == a.save_plain + (masks[i] == 0 ? 1 : 0) && b.save_stage == a.save_stage + (masks[i] == 0 ? 0 : 1));
        CHECK(b.ssd_async == a.ssd_async + (masks[i] == 15 ? 1 : 0) && b.ssd_sync == a.ssd_sync + (masks[i] == 15 ? 0 : 1));
        CHECK(b.ssd_async_failed == 0);
        CHECK(ssd->has_dspark_checkpoint(hash));
        CHECK(ssd->read_dspark_checkpoint(hash, P, 256, block_bytes, ring_bytes, bytes[i].ctx_start, bytes[i].ctx_len, bytes[i].f_rnn,
                                          bytes[i].rings, bytes[i].blocks));
        CHECK(bytes[i].ctx_start == 0 && bytes[i].ctx_len == P && bytes[i].f_rnn.size() == 256);
        CHECK(bytes[i].rings.size() == ring_bytes && bytes[i].blocks.size() == 7 * block_bytes);
        if (i > 0) CHECK(bytes[i].f_rnn == bytes[0].f_rnn && bytes[i].rings == bytes[0].rings && bytes[i].blocks == bytes[0].blocks);
    }
    {
        // not all zero: the checkpoint has the data of the device
        size_t nz = 0;
        for (uint8_t v : bytes[0].blocks) nz += v != 0;
        for (uint8_t v : bytes[0].rings) nz += v != 0;
        CHECK(nz > 1000);
    }
    // Restore from the RAM list with mask 0 (plain copies) and mask 7 (stage buffer): equal drafts.
    for (int i = 0; i < 2; ++i) {
        set_turn_fast_override(masks[i]);
        const DSparkTurnStats a = d.turn_stats();
        DSparkSeqState r{};
        CHECK(d.restore_prefix_checkpoint(0xB00 + static_cast<uint64_t>(masks[1 - i]), r, P));
        const DSparkTurnStats b = d.turn_stats();
        CHECK(b.upload_plain == a.upload_plain + (i == 0 ? 1 : 0) && b.upload_stage == a.upload_stage + (i == 0 ? 0 : 1));
        CHECK(drafts_equal(d, r, ref_drafts));
        d.release_seq(r);
    }
    set_turn_fast_override(7);
    // An entry above the RAM budget goes to the SSD only; a second save of it has nothing to do.
    {
        const size_t n0 = d.prefix_cache_entries();
        const DSparkTurnStats a = d.turn_stats();
        CHECK(d.save_prefix_checkpoint(0xC0, ds, entry_bytes - 1, P));
        CHECK(ssd->has_dspark_checkpoint(0xC0) && d.prefix_cache_entries() == n0);
        CHECK(d.save_prefix_checkpoint(0xC0, ds, entry_bytes - 1, P));
        const DSparkTurnStats b = d.turn_stats();
        CHECK(b.ssd_sync == a.ssd_sync + 1 && b.save_stage == a.save_stage + 1);
        // it comes back through the SSD path and then is in the RAM list
        DSparkSeqState r{};
        CHECK(d.restore_prefix_checkpoint(0xC0, r, P));
        CHECK(d.prefix_cache_entries() == n0 + 1 && drafts_equal(d, r, ref_drafts));
        d.release_seq(r);
        CHECK(!d.restore_prefix_checkpoint(0xDEAD, r, P));   // not in RAM, not on the SSD
    }
    // The pool of layer-1 blocks: 64 blocks, 7 in the live sequence, so 8 restored sequences fit and the next does not.
    {
        std::vector<DSparkSeqState> many(9);
        for (int i = 0; i < 8; ++i) CHECK(d.restore_prefix_checkpoint(0xB07, many[static_cast<size_t>(i)], P));
        CHECK(d.free_global_blocks() == 1);
        CHECK(!d.restore_prefix_checkpoint(0xB07, many[8], P));
        CHECK(drafts_equal(d, many[7], ref_drafts) && drafts_equal(d, many[0], ref_drafts));   // also from a ring in host RAM
        for (DSparkSeqState& s : many) d.release_seq(s);
        CHECK(d.free_global_blocks() == 64 - 7);
    }

    // A new drafter (empty RAM list) restores from the SSD file and warms its RAM list.
    {
        Box box2;
        if (make_box(rig, box2, [](DSparkDrafter& x) {
                x.set_conf_rule(0);
                x.set_spec_small(0);
            }, false) != 0)
            return 1;
        box2.d.attach_ssd_store(ssd);
        CHECK(box2.d.prefix_cache_entries() == 0);
        DSparkSeqState r{};
        CHECK(!box2.d.restore_prefix_checkpoint(0xB07, r, P + 1));
        CHECK(box2.d.restore_prefix_checkpoint(0xB07, r, P));
        CHECK(box2.d.prefix_cache_entries() == 1 && r.ctx_len == P && r.global_blocks.size() == 7);
        CHECK(drafts_equal(box2.d, r, ref_drafts));
        DSparkSeqState r2{};
        const DSparkTurnStats a = box2.d.turn_stats();
        CHECK(box2.d.restore_prefix_checkpoint(0xB07, r2, P));   // now from the RAM list
        CHECK(box2.d.turn_stats().upload_stage == a.upload_stage + 1 && drafts_equal(box2.d, r2, ref_drafts));
        box2.d.release_seq(r);
        box2.d.release_seq(r2);
        box2.d.shutdown();
        CHECK(!box2.d.is_ready() && box2.d.prefix_cache_entries() == 0);
    }

    // Layer-1 window of 32 tokens: a restore uploads only the last 3 blocks of the 7 (skip = 4). The restored state
    // must give the drafts of a windowed drafter that ingested the same prompt (a wrong block offset gives others).
    for (int i = 0; i < 2; ++i) {
        set_turn_fast_override(masks[i]);
        Box boxw;
        if (make_box(rig, boxw, [](DSparkDrafter& x) {
                x.set_conf_rule(0);
                x.set_spec_small(0);
                x.set_global_window(32, 5);
            }, false) != 0)
            return 1;
        CHECK(boxw.d.global_window() == 32);
        SequenceKvState seqw{};
        DSparkSeqState live{};
        int32_t anchor_w = -1;
        if (prefill_stream(run, boxw.d, rig.long_prompt, seqw, live, &anchor_w) != 0) return 1;
        CHECK(anchor_w == anchor && live.ctx_start == 64 && live.ctx_len == P - 64 && live.global_blocks.size() == 3);
        std::vector<int32_t> window_drafts;
        CHECK(boxw.d.draft_block(live, anchor, P, greedy, window_drafts, nullptr, &err, 7));
        {
            // The drafts follow the blocks of the window: the last 36 tokens of another text give other drafts.
            SequenceKvState seq_o{};
            DSparkSeqState other{};
            int32_t anchor_o = -1;
            std::vector<int32_t> other_prompt(rig.long_prompt.rbegin(), rig.long_prompt.rend());
            if (prefill_stream(run, boxw.d, other_prompt, seq_o, other, &anchor_o) != 0) return 1;
            CHECK(other.ctx_start == 64 && !drafts_equal(boxw.d, other, window_drafts));
            boxw.d.release_seq(other);
            seq_o.release_all(*run.pool);
        }
        boxw.d.attach_ssd_store(ssd);
        DSparkSeqState r{};
        CHECK(boxw.d.restore_prefix_checkpoint(0xB07, r, P));
        CHECK(r.ctx_start == 64 && r.ctx_len == P - 64 && r.global_blocks.size() == 3);
        CHECK(drafts_equal(boxw.d, r, window_drafts));
        const DSparkTurnStats tw = boxw.d.turn_stats();
        CHECK(tw.upload_plain == (i == 0 ? 1u : 0u) && tw.upload_stage == (i == 0 ? 0u : 1u));
        boxw.d.release_seq(r);
        boxw.d.release_seq(live);
        seqw.release_all(*run.pool);
    }
    set_turn_fast_override(-1);
    CHECK(turn_fast_env() == kTurnFastDefault);

    // The tokens after a restore: speculative steps from a restored drafter state against plain greedy decode
    // and against the steps of the live state (same tokens, same draft counts and accepted drafts).
    {
        std::vector<int32_t> plain;
        if (plain_ref(run, rig.long_prompt, kRefTokens, plain) != 0) return 1;
        CHECK(plain[0] == anchor);
        std::vector<int32_t> gen_live(1, anchor), gen_rest(1, anchor);
        DSparkStats st_live{}, st_rest{};
        int32_t a = anchor;
        for (int r = 0; r < kRounds; ++r) {
            std::vector<int32_t> em;
            CHECK(d.speculative_step(run.runner, seq, ds, a, greedy, em, &st_live, &err));
            gen_live.insert(gen_live.end(), em.begin(), em.end());
            a = em.back();
        }
        seq.release_all(*run.pool);
        d.release_seq(ds);
        SequenceKvState seq2{};
        seq2.local_slot_id = run.pool->acquire_local_slot();
        CHECK(seq2.local_slot_id >= 0);
        int32_t a2 = -1;
        CHECK(run.runner.prefill(seq2, rig.long_prompt.data(), P, true, &a2, nullptr, &err));
        CHECK(a2 == anchor);
        DSparkSeqState rs{};
        CHECK(d.restore_prefix_checkpoint(0xB07, rs, P));
        for (int r = 0; r < kRounds; ++r) {
            std::vector<int32_t> em;
            CHECK(d.speculative_step(run.runner, seq2, rs, a2, greedy, em, &st_rest, &err));
            gen_rest.insert(gen_rest.end(), em.begin(), em.end());
            a2 = em.back();
        }
        seq2.release_all(*run.pool);
        d.release_seq(rs);
        CHECK(gen_live == gen_rest);
        CHECK(st_live.total_drafted == st_rest.total_drafted && st_live.total_accepted_drafts == st_rest.total_accepted_drafts);
        CHECK(gen_live.size() <= plain.size());
        for (size_t i = 0; i < gen_live.size(); ++i) {
            if (gen_live[i] != plain[i]) {
                std::fprintf(stderr, "TOKEN DIFFERENCE against plain greedy decode: case 'after a checkpoint restore', output token %zu: "
                                     "got %d, plain greedy %d\n", i, gen_live[i], plain[i]);
                return 1;
            }
        }
    }
    const DSparkTurnStats tend = d.turn_stats();
    d.shutdown();
    CHECK(!d.is_ready() && d.prefix_cache_entries() == 0);
    ssd.reset();
    fs::remove_all(dir, ec);
    std::printf("[PASS] checkpoints: masks 0, 7 and 15 give equal bytes (%zu B rings, %zu B blocks), equal drafts after each "
                "restore (RAM list, SSD file, layer-1 window with 4 blocks skipped); saves %llu staged / %llu plain, restores "
                "%llu staged / %llu plain, files %llu by the caller / %llu by the writer thread\n",
                bytes[0].rings.size(), bytes[0].blocks.size(), static_cast<unsigned long long>(tend.save_stage),
                static_cast<unsigned long long>(tend.save_plain), static_cast<unsigned long long>(tend.upload_stage),
                static_cast<unsigned long long>(tend.upload_plain), static_cast<unsigned long long>(tend.ssd_sync),
                static_cast<unsigned long long>(tend.ssd_async));
    return 0;
}

}  // namespace

int main() {
    Rig rig;
    rig.path = "mini_48visit_drafter_test.ik4060";
    rig.path_known = "mini_48visit_drafter_known_test.ik4060";
    CpuWeights cw;
    CHECK(build_mini_48visit_model(rig.path, rig.cfg, cw, true));
    CHECK(rig.cfg.mtp.enabled && rig.cfg.mtp.markov_rank == 256 && rig.cfg.mtp.target_layer_ids.size() == 4);
    rig.be = std::make_shared<CudaMemoryBackend>();
    Rng rng;
    rng.s = 0x5eedULL;
    const int lens[4] = {40, 33, 52, 27};
    for (int s = 0; s < 4; ++s) {
        for (int i = 0; i < lens[s]; ++i) rig.prompts[s].push_back(static_cast<int32_t>(rng.next() % 500));
    }
    for (int i = 0; i < kLongPrompt; ++i) rig.long_prompt.push_back(static_cast<int32_t>(rng.next() % 500));

    // Run with the production KV layout (k4v4-g3: tensor-core global attention, one row class for 1..16 rows), and
    // one with the k8v4 layout (FP32 global attention: no row class).
    Run run, run_fp32;
    if (make_run(rig, run, true) != 0 || make_run(rig, run_fp32, false) != 0) return 1;
    CHECK(run.runner.one_row_class());
    for (int s = 0; s < 4; ++s) {
        if (plain_ref(run, rig.prompts[s], kRefTokens, run.ref[s]) != 0) return 1;
    }
    // The second model file: the same target, and a drafter that knows the first greedy tokens of each prompt.
    {
        std::vector<int32_t> long_ref;
        if (plain_ref(run, rig.long_prompt, kKnownTokens + 1, long_ref) != 0) return 1;
        MiniBigrams pairs;
        std::unordered_set<int32_t> seen;
        size_t clash = 0;
        auto add = [&](const std::vector<int32_t>& ref) {
            for (int i = 0; i < kKnownTokens; ++i) {
                if (!seen.insert(ref[static_cast<size_t>(i)]).second) ++clash;
                pairs.emplace_back(ref[static_cast<size_t>(i)], ref[static_cast<size_t>(i) + 1]);
            }
        };
        for (int s = 0; s < 4; ++s) add(run.ref[s]);
        add(long_ref);
        InklingConfig cfg2{};
        CpuWeights cw2;
        CHECK(build_mini_48visit_model(rig.path_known, cfg2, cw2, true, &pairs));
        CHECK(cw2.f32.at("model.llm.unembed.weight") == cw.f32.at("model.llm.unembed.weight"));   // the same target
        std::printf("[INFO] mini model with a drafter: %d plain greedy tokens for each of 4 prompts; the known-text drafter has %zu "
                    "token pairs (%zu tokens came a second time: their first pair holds)\n", kRefTokens + 1, pairs.size(), clash);
    }

    if (test_shape_counter(rig, run) != 0) return 1;
    if (test_rules(rig, run) != 0) return 1;
    if (test_deep_rounds(rig, run) != 0) return 1;
    if (test_rule_effect(rig, run) != 0) return 1;
    if (test_restore_rounds(rig, run) != 0) return 1;
    if (test_default_guard(rig, run, run_fp32) != 0) return 1;
    if (test_trace(rig, run) != 0) return 1;
    if (test_checkpoints(rig, run) != 0) return 1;
    std::remove(rig.path.c_str());         // (a file that is in use stays: the next run writes it again)
    std::remove(rig.path_known.c_str());
    std::printf("[PASS] DSparkDrafter on the mini model\n");
    return 0;
}
