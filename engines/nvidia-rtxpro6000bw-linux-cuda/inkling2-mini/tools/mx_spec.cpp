// mx_spec: speculative decoding with the draft model on the reference path (one stream).
// Modes (docs/DRAFT_MODEL.md, section 8):
//   --draft-checksum                         loader check of mtp.safetensors (device bytes against file bytes)
//   --spec-test IDS --n N                    generate N tokens with speculation (greedy) and compare them, token by
//                                            token, with plain greedy generation of the reference engine
//   --spec-sample IDS --n N --temperature T --seed S
//                                            generate with exact rejection sampling (no comparison is possible;
//                                            prints the tokens and the acceptance statistics)
// Options: --model DIR, --max-ctx N (default 4096), --chunk N (default 256), --drafts K (default 7, 0..7),
//          --limit N (use the first N prompt tokens), --out-json FILE.
//
// The target is the reference engine through its public interface only. That interface has no rollback and
// gives the hidden states of the last row of a call only, so this tool does the rollback by replay: after the
// verify call it resets the engine, reads the committed tokens again, and reads each kept row as a call of one
// row (which also gives the features of the row). This is exact and slow. The native rollback of the engine
// replaces the class ReplayTarget (same interface) when the engine has it.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/numeric.hpp"
#include "engine/draft_ref.hpp"
#include "engine/ref_engine.hpp"
#include "io/token_file.hpp"
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"
#include "spec/round.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using mx::spec::Draft;
constexpr int V = mx::Model::kVocab;
constexpr int D = mx::Model::kHidden;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct Args {
    std::string model, ids, out_json;
    int64_t max_ctx = 4096;
    int chunk = 256, n = 32, drafts = mx::spec::kMaxDrafts;
    int64_t limit = -1;
    double temperature = 1.0;
    uint64_t seed = 1;
    bool checksum = false, test = false, sample = false;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "mx_spec: %s\n", msg);
    std::fprintf(stderr,
                 "usage: mx_spec --model DIR [--max-ctx N] [--chunk N] [--drafts K] [--limit N] [--out-json FILE]\n"
                 "  --draft-checksum | --spec-test IDS --n N | --spec-sample IDS --n N --temperature T --seed S\n");
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value");
            return argv[++i];
        };
        if (k == "--model") a.model = val();
        else if (k == "--max-ctx") a.max_ctx = std::atoll(val().c_str());
        else if (k == "--chunk") a.chunk = std::atoi(val().c_str());
        else if (k == "--drafts") a.drafts = std::atoi(val().c_str());
        else if (k == "--limit") a.limit = std::atoll(val().c_str());
        else if (k == "--n") a.n = std::atoi(val().c_str());
        else if (k == "--out-json") a.out_json = val();
        else if (k == "--temperature") a.temperature = std::atof(val().c_str());
        else if (k == "--seed") a.seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (k == "--draft-checksum") a.checksum = true;
        else if (k == "--spec-test") { a.test = true; a.ids = val(); }
        else if (k == "--spec-sample") { a.sample = true; a.ids = val(); }
        else usage(("unknown option " + k).c_str());
    }
    if (a.model.empty()) usage("--model is necessary");
    if (a.checksum + a.test + a.sample != 1) usage("give exactly one mode");
    if (a.drafts < 0 || a.drafts > mx::spec::kMaxDrafts) usage("--drafts must be 0..7");
    if (a.chunk < mx::spec::kBlock) usage("--chunk must be 8 or more");
    if (a.n < 1) usage("--n must be 1 or more");
    if (a.sample && !(a.temperature > 0.0)) usage("--temperature must be above 0");
    return a;
}

// Target with rollback by replay (see the head of this file).
class ReplayTarget {
public:
    ReplayTarget(mx::RefEngine& eng, int chunk) : eng_(eng), chunk_(chunk) {}

    const std::vector<int32_t>& committed() const { return committed_; }
    double replay_seconds() const { return replay_s_; }
    uint64_t replayed_tokens() const { return replayed_; }

    // Reads `rows` tokens, one row per call, and commits them. features gets BF16 [rows, 4, D] (appended).
    // Returns the logits of the last row (valid until the next engine call).
    const float* commit(const int32_t* tokens, int rows, std::vector<uint16_t>& features) {
        const float* lg = nullptr;
        std::vector<float> dump;
        eng_.set_hidden_dump(&dump);
        for (int r = 0; r < rows; ++r) {
            dump.clear();
            lg = eng_.forward(tokens + r, 1, mx::RefEngine::kLastRow);
            if (dump.size() != static_cast<size_t>(mx::Model::kVisits + 2) * D) throw std::runtime_error("unexpected size of the hidden dump");
            for (int t = 0; t < Draft::kTaps; ++t) {
                const float* src = dump.data() + static_cast<size_t>(Draft::kTapDumpEntry[t]) * D;
                for (int d = 0; d < D; ++d) {
                    if (!mx::f32_is_bf16_exact(src[d])) throw std::runtime_error("a hidden state is not a BF16 value");
                    features.push_back(mx::f32_to_bf16(src[d]));
                }
            }
            committed_.push_back(tokens[r]);
        }
        eng_.set_hidden_dump(nullptr);
        return lg;
    }

    // Verify call: all rows in one call at the committed position. Returns the logits of all rows [rows, V].
    // The engine state is not valid after this call until rollback().
    const float* verify(const int32_t* tokens, int rows) { return eng_.forward(tokens, rows, mx::RefEngine::kAllRows); }

    // Exact rollback to the committed tokens: reset and replay.
    void rollback() {
        const auto t0 = Clock::now();
        eng_.reset();
        for (size_t p = 0; p < committed_.size(); p += static_cast<size_t>(chunk_)) {
            const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk_), committed_.size() - p));
            eng_.forward(committed_.data() + p, rows, mx::RefEngine::kNoLogits);
        }
        replayed_ += committed_.size();
        replay_s_ += seconds_since(t0);
    }

    void clear() {
        eng_.reset();
        committed_.clear();
    }

private:
    mx::RefEngine& eng_;
    int chunk_;
    std::vector<int32_t> committed_;
    double replay_s_ = 0.0;
    uint64_t replayed_ = 0;
};

std::vector<int32_t> load_prompt(const Args& a) {
    std::vector<int32_t> ids = mx::read_token_file(a.ids);
    if (a.limit >= 0 && static_cast<int64_t>(ids.size()) > a.limit) ids.resize(static_cast<size_t>(a.limit));
    if (ids.empty()) usage("no token ids");
    if (static_cast<int64_t>(ids.size()) + a.n + mx::spec::kBlock > a.max_ctx) usage("--max-ctx is too small for the prompt, --n and one block");
    return ids;
}

// Plain greedy generation of the reference engine (the same steps as mx_ref --generate).
std::vector<int32_t> plain_greedy(mx::RefEngine& eng, const std::vector<int32_t>& ids, int n, int chunk) {
    eng.reset();
    const float* lg = nullptr;
    for (size_t p = 0; p < ids.size(); p += static_cast<size_t>(chunk)) {
        const int rows = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), ids.size() - p));
        lg = eng.forward(ids.data() + p, rows, p + rows == ids.size() ? mx::RefEngine::kLastRow : mx::RefEngine::kNoLogits);
    }
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = mx::argmax_lowest(lg, V);
        out.push_back(tok);
        if (i + 1 < n) lg = eng.forward(&tok, 1, mx::RefEngine::kLastRow);
    }
    return out;
}

struct SpecRun {
    std::vector<int32_t> tokens;
    mx::spec::AcceptStats stats;
    uint64_t verify_row_checks = 0, verify_row_diffs = 0;   // logits of a kept row: verify call against the call of one row
    double draft_s = 0.0, verify_s = 0.0, commit_s = 0.0, replay_s = 0.0;
    uint64_t replayed_tokens = 0;
};

// Generation with speculation. rng == nullptr: greedy. Else: sampling at `temperature` with exact rejection
// sampling. No end token is used (the comparison needs exactly n tokens).
SpecRun speculative(mx::RefEngine& eng, mx::DraftRef& draft, const std::vector<int32_t>& ids, const Args& a, mx::spec::RandomSource* rng) {
    using namespace mx::spec;
    SpecRun run;
    ReplayTarget target(eng, a.chunk);
    target.clear();
    draft.reset(0);
    // Prompt: one row per call, so that the draft model gets the features of each position.
    std::vector<uint16_t> features;
    const float* lg = target.commit(ids.data(), static_cast<int>(ids.size()), features);
    draft.commit_context(0, features.data(), static_cast<int>(ids.size()));
    auto first_token = [&](const float* logits) -> int32_t {
        if (!rng) return mx::argmax_lowest(logits, V);
        const std::vector<double> p = softmax_row(logits, V, a.temperature);
        return sample_index(p.data(), V, rng->uniform());
    };
    StreamState st;
    st.len = static_cast<int64_t>(ids.size());
    st.anchor = first_token(lg);
    st.max_len = a.max_ctx;
    st.remaining = a.n - 1;
    run.tokens.push_back(st.anchor);
    st.done = st.remaining < 1;

    std::vector<float> verify_logits;
    while (!st.done) {
        const int budget = draft_budget(st, a.drafts);
        // 1. Draft.
        auto t0 = Clock::now();
        std::vector<std::vector<double>> q_rows;
        mx::DraftRef::Chooser choose;
        if (rng) {
            choose = [&](int, const float* logits) -> int32_t {
                q_rows.push_back(softmax_row(logits, V, a.temperature));
                return sample_index(q_rows.back().data(), V, rng->uniform());
            };
        }
        const std::vector<std::vector<int32_t>> drafts = {draft.draft(0, st.anchor, budget, choose)};
        run.draft_s += seconds_since(t0);
        // 2. Verify: the anchor and the drafts as one call of the target.
        const RoundPlan plan = compose_round({st}, drafts, a.drafts);
        const RoundEntry& e = plan.entries.at(0);
        t0 = Clock::now();
        const float* all = target.verify(plan.tokens.data(), plan.rows());
        verify_logits.assign(all, all + static_cast<size_t>(plan.rows()) * V);
        run.verify_s += seconds_since(t0);
        // 3. Accept rule.
        const int32_t* d = plan.tokens.data() + e.row0 + 1;
        AcceptResult res;
        if (!rng) {
            std::vector<int32_t> target_argmax;
            for (int r = 0; r < plan.rows(); ++r) target_argmax.push_back(mx::argmax_lowest(verify_logits.data() + static_cast<size_t>(r) * V, V));
            res = accept_greedy(target_argmax.data(), d, e.n_drafts);
        } else {
            std::vector<std::vector<double>> p_store;
            std::vector<const double*> p_rows, q_ptr;
            for (int r = 0; r < plan.rows(); ++r) p_store.push_back(softmax_row(verify_logits.data() + static_cast<size_t>(r) * V, V, a.temperature));
            for (const auto& p : p_store) p_rows.push_back(p.data());
            for (int r = 0; r < e.n_drafts; ++r) q_ptr.push_back(q_rows[static_cast<size_t>(r)].data());
            res = accept_sampling(p_rows, q_ptr, d, V, *rng);
        }
        const StreamOutcome o = apply_accept(st, e, res, d, -1);
        run.stats.add(e.n_drafts, res.accepted, static_cast<int>(o.emitted.size()));
        run.tokens.insert(run.tokens.end(), o.emitted.begin(), o.emitted.end());
        // 4. Rollback and commit of the kept rows (target state and draft context).
        target.rollback();
        t0 = Clock::now();
        features.clear();
        for (int r = 0; r < o.commit.kept; ++r) {
            const float* one = target.commit(plan.tokens.data() + e.row0 + r, 1, features);
            // The logits of a kept row from the call of one row must be equal to its logits in the verify call.
            ++run.verify_row_checks;
            if (std::memcmp(one, verify_logits.data() + static_cast<size_t>(e.row0 + r) * V, static_cast<size_t>(V) * 4) != 0) ++run.verify_row_diffs;
        }
        draft.commit_context(0, features.data(), o.commit.kept);
        run.commit_s += seconds_since(t0);
        if (draft.context_len(0) != st.len || static_cast<int64_t>(target.committed().size()) != st.len) throw std::runtime_error("state lengths do not agree");
    }
    run.replay_s = target.replay_seconds();
    run.replayed_tokens = target.replayed_tokens();
    return run;
}

void print_tokens(const char* label, const std::vector<int32_t>& t) {
    std::printf("%s:", label);
    for (int32_t x : t) std::printf(" %d", x);
    std::printf("\n");
}

void print_stats(const SpecRun& r) {
    std::printf("accept_hist:");
    for (uint64_t h : r.stats.hist) std::printf(" %llu", static_cast<unsigned long long>(h));
    std::printf("\n");
    std::printf("spec: rounds=%llu drafted=%llu accepted=%llu emitted=%llu tokens_per_round=%.3f accept_rate=%.3f verify_row_checks=%llu "
                "verify_row_diffs=%llu draft_s=%.2f verify_s=%.2f commit_s=%.2f replay_s=%.2f replayed_tokens=%llu\n",
                static_cast<unsigned long long>(r.stats.rounds), static_cast<unsigned long long>(r.stats.drafted),
                static_cast<unsigned long long>(r.stats.accepted), static_cast<unsigned long long>(r.stats.emitted), r.stats.tokens_per_round(),
                r.stats.accept_rate(), static_cast<unsigned long long>(r.verify_row_checks), static_cast<unsigned long long>(r.verify_row_diffs),
                r.draft_s, r.verify_s, r.commit_s, r.replay_s, static_cast<unsigned long long>(r.replayed_tokens));
}

void write_json(const Args& a, const SpecRun& r, const char* mode, int first_diff, size_t prompt_tokens) {
    if (a.out_json.empty()) return;
    std::ofstream f(a.out_json);
    f << "{\"mode\": \"" << mode << "\", \"prompt_tokens\": " << prompt_tokens << ", \"new_tokens\": " << r.tokens.size() << ", \"drafts\": " << a.drafts
      << ", \"first_diff\": " << first_diff << ", \"rounds\": " << r.stats.rounds << ", \"drafted\": " << r.stats.drafted << ", \"accepted\": "
      << r.stats.accepted << ", \"emitted\": " << r.stats.emitted << ", \"tokens_per_round\": " << r.stats.tokens_per_round()
      << ", \"verify_row_checks\": " << r.verify_row_checks << ", \"verify_row_diffs\": " << r.verify_row_diffs << ", \"accept_hist\": [";
    for (size_t i = 0; i < r.stats.hist.size(); ++i) f << (i ? ", " : "") << r.stats.hist[i];
    f << "], \"tokens\": [";
    for (size_t i = 0; i < r.tokens.size(); ++i) f << (i ? ", " : "") << r.tokens[i];
    f << "]}\n";
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        mx::DraftOptions dopt;
        dopt.model_dir = a.model;
        dopt.max_ctx = a.max_ctx;
        if (a.checksum) {
            dopt.max_ctx = 1024;
            mx::DraftRef draft(dopt);
            const mx::DraftChecksum rep = draft.checksum_all();
            for (const std::string& l : rep.lines) std::printf("%s\n", l.c_str());
            std::printf("draft_checksum: tensors=%d bytes=%llu mismatches=%d fold_s=%.1f alloc_gib=%.2f\n", rep.tensors,
                        static_cast<unsigned long long>(rep.bytes), rep.mismatches, draft.fold_seconds(), draft.engine_alloc_gib());
            return rep.mismatches == 0 && rep.tensors > 0 ? 0 : 1;
        }
        const std::vector<int32_t> ids = load_prompt(a);
        mx::EngineOptions eopt;
        eopt.model_dir = a.model;
        eopt.max_ctx = a.max_ctx;
        eopt.max_chunk = a.chunk;
        mx::RefEngine eng(eopt);
        mx::DraftRef draft(dopt);
        std::printf("loaded: engine_alloc_gib=%.2f draft_alloc_gib=%.2f fold_s=%.1f prompt_tokens=%zu\n", eng.engine_alloc_gib(), draft.engine_alloc_gib(),
                    draft.fold_seconds(), ids.size());
        if (a.test) {
            const std::vector<int32_t> plain = plain_greedy(eng, ids, a.n, a.chunk);
            const SpecRun run = speculative(eng, draft, ids, a, nullptr);
            print_tokens("plain_ids", plain);
            print_tokens("spec_ids", run.tokens);
            print_stats(run);
            int first_diff = -1;
            for (size_t i = 0; i < plain.size() && first_diff < 0; ++i)
                if (i >= run.tokens.size() || run.tokens[i] != plain[i]) first_diff = static_cast<int>(i);
            if (first_diff < 0 && run.tokens.size() != plain.size()) first_diff = static_cast<int>(plain.size());
            write_json(a, run, "spec-test", first_diff, ids.size());
            const bool pass = first_diff < 0 && run.verify_row_diffs == 0;
            std::printf("spec_test: %s first_diff=%d tokens=%zu\n", pass ? "PASS" : "FAIL", first_diff, plain.size());
            return pass ? 0 : 1;
        }
        mx::spec::SplitMix64Source rng(a.seed);
        const SpecRun run = speculative(eng, draft, ids, a, &rng);
        print_tokens("spec_ids", run.tokens);
        print_stats(run);
        write_json(a, run, "spec-sample", -1, ids.size());
        return run.verify_row_diffs == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_spec: error: %s\n", e.what());
        return 1;
    }
}
