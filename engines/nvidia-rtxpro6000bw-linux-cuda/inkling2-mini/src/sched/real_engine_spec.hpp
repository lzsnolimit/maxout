// Speculative decode rounds behind the scheduler interfaces of src/sched/engine.hpp (worker A3).
// mx_server --real-engine --draft uses RealEngineSpec in the place of RealEngine: the multi-stream engine core
// with BatchOptions::spec and the batched draft model attached (docs/DRAFT_MODEL.md, docs/DECODE_PATH.md).
//
// One scheduler round (Engine::decode_round) becomes:
//   rows of greedy requests (temperature 0, no penalties): one draft step for the slots that can still give
//     more than one token, one verify round with a run of 1 + n rows per slot (n = min(8, max_new) - 1), the
//     greedy accept rule of src/spec/accept.hpp, one commit. A row gets 1..max_new tokens.
//     Rows of a run: 8 below 16,384 positions; from there 128 / (streams at long context), 4 to 8, so 8 rows for
//     up to 16 streams (SpecRounds::run_for; worker A5, 2026-12-10). MX_SPEC_RUN=1..8
//     (environment) sets one length for all positions; 0 is the rule. MX_SPEC_RUN_FILE=PATH (measurement aid,
//     default off): a file with one number 0..8 that the adapter reads again when the file changes.
//   rows of sampled requests without penalties (worker A4, node S1 interface of batch_engine.hpp): in the SAME
//     verify round as the greedy rows. When the round has a sampled row, the draft step is draft_step_sampled for
//     all draft slots (a greedy row gets the drafts of draft_step), and accept_sampled gives the kept drafts and
//     the next token of each sampled run (exact rejection sampling on the device; a greedy run uses
//     accept_greedy as before). Random values depend only on (seed, generated-token index, use): the index of
//     the first new token of a row is DecodeRow::sample_salt. So that the tokens of a sampled stream do not
//     depend on its neighbours, its run length depends only on its own position (run_for_sampled: 8 rows at
//     every position since worker A5; was 4 from 16,384). The tokens for a seed are not those of the plain server (host sampler);
//     the distribution is the same.
//   rows of requests with penalties: one plain decode round with the logits on the host and the host sampler, as
//     in RealEngine. So a round with both kinds of rows runs two forwards, the verify round first.
// A sampling filter (top-k, top-p, min-p) at temperature 0 does not change the greedy token, so such a row is
// greedy here (the same rule as row_is_greedy of real_engine.hpp).
// The adapter keeps no state of a stream between two rounds: the verify round and its commit are in one call,
// and the anchor of a stream is the last token that the scheduler holds. So a cancel or a release between two
// rounds needs nothing here, and the engine state of a slot is always a committed state.
// End token and stop strings: the scheduler ends the stream at the token for which on_token returns false
// (Scheduler::deliver) and drops the later tokens of the row; the usage counts the delivered tokens only. The
// engine has committed the dropped tokens, and the slot is released (or rewound to its checkpoint) after it,
// so they have no effect. The adapter must not cut at the end token itself: a request with ignore_eos goes on.
// max_tokens: the scheduler gives max_new = min(max_new_per_row, tokens left), and a run has max_new rows.
// Context limit: a stream within kBlock positions of stream_ctx gets no drafts (the draft step needs 8 free
// positions); its run is the anchor row only.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/sampling.hpp"
#include "sched/engine.hpp"
#include "spec/accept.hpp"

namespace mx {

// True: the row can run in a verify round (greedy, and the penalties are off).
inline bool spec_row_is_greedy(const SamplingParams* sp) { return sp == nullptr || (sp->greedy() && !sp->has_penalties()); }
// True: the row can run in a verify round, greedy or sampled (no penalties; BatchEngine::spec_sampling_supported).
inline bool spec_row_in_verify(const SamplingParams* sp) { return sp == nullptr || !sp->has_penalties(); }

struct SpecRoundStats {
    uint64_t rounds = 0;            // calls of decode_round
    uint64_t verify_rounds = 0;     // verify forwards
    uint64_t plain_rounds = 0;      // plain forwards (rows that are not greedy)
    uint64_t draft_steps = 0;
    uint64_t stream_rounds = 0;     // runs in verify rounds
    uint64_t verify_rows = 0;
    uint64_t emitted = 0;           // tokens from verify rounds
    uint64_t drafted = 0, accepted = 0;
    uint64_t plain_rows = 0;
    uint64_t sampled_rounds = 0;    // verify rounds with sampled runs (draft_step_sampled, accept_sampled)
    uint64_t sampled_runs = 0, sampled_emitted = 0;
    uint64_t ctx_limited = 0;       // runs without drafts because the stream is within kBlock positions of stream_ctx
    uint64_t kept_hist[spec::kBlock] = {};   // runs by number of kept drafts
    double draft_ms = 0, verify_ms = 0, commit_ms = 0, plain_ms = 0, sample_ms = 0;
};

// The round logic on a core with these members (BatchEngine through a thin class in real_engine_spec.cpp, a
// fake in tests/cpp/test_sched_spec.cpp):
//   struct Row { int slot; int32_t token; };                      (aggregate, in this order)
//   int64_t position(int slot);
//   int64_t stream_ctx();                                         positions of one stream (BatchEngine::memory())
//   int vocab();
//   void draft_step(const int32_t* slots, const int32_t* anchors, int S, int32_t* out);   out [S, 7]
//   void verify_round(const Row* rows, int R, int32_t* greedy_out);
//   void commit_round(const int* keep, int runs);
//   const float* plain_round(const Row* rows, int R);             host logits [R, vocab()]
//   double now_ms();                                              a clock for the statistics
//   void draft_step_sampled(const int32_t* slots, const int32_t* anchors, const SamplingParams* sp,
//                           const int64_t* gen0, int S, int32_t* out);                       out [S, 7]
//   void accept_sampled(const SamplingParams* sp, const int64_t* gen0, int runs, int32_t* accepted, int32_t* next);
//   double take_sample_ms();
template <class Core>
class SpecRounds {
public:
    using Row = typename Core::Row;
    explicit SpecRounds(Core& core) : core_(core) {}

    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) {
        if (rows.empty()) throw std::logic_error("decode_round: no rows");
        out.assign(rows.size(), {});
        spec_idx_.clear();
        plain_idx_.clear();
        int prev = -1;
        for (size_t i = 0; i < rows.size(); ++i) {
            const DecodeRow& r = rows[i];
            if (r.slot <= prev) throw std::logic_error("decode_round: slots not distinct and ascending");
            prev = r.slot;
            if (r.pos != core_.position(r.slot)) throw std::logic_error("decode_round: position gap");
            if (r.max_new < 1) throw std::logic_error("decode_round: max_new below 1");
            (spec_row_in_verify(r.sp) ? spec_idx_ : plain_idx_).push_back(i);
        }
        ++st_.rounds;
        if (!spec_idx_.empty()) verify_part(rows, out);
        if (!plain_idx_.empty()) plain_part(rows, out);
    }

    const SpecRoundStats& stats() const { return st_; }

    // Most rows of one run (1 anchor + drafts). A shorter run gives fewer tokens per round and a shorter verify
    // round (idea A3-1: at long context each row costs attention time). The output does not change: the greedy
    // accept rule is exact for every run length. 1: verify rounds without drafts.
    // 0 (default): the rule run_for(): kBlock rows below kLongPos positions; from kLongPos the rows of a round
    // have a budget of kLongRows for the streams at long context: kLongRows / streams, at least kLongRun and at
    // most kBlock rows per stream (16 or fewer streams: 8 rows; 32 streams: 4 rows).
    // Tree of 2026-12-10 with the one-read verify attention of D4 (its fast form needs runs of 8 rows), measured
    // behind the server (res-a5.md item 4, interleaved in one server, warm d_warm in tokens/s): 19K x 16: 8 rows
    // 717.8 / 718.6 against 4 rows 606.9 / 607.4 (greedy), 700.5 / 701.7 against 590.3 / 589.6 (sampled at 1.0);
    // 83K x 16 greedy: 8 rows 341.8 / 342.6 against 4 rows 269.7. So kLongRows went from 64 to 128 (A5).
    // Older tree (res-a3.md, before the D4 attention), d_all in tokens/s:
    //   0.65K x 16: 8 rows 1,151, 6 rows 1,052, 4 rows 970, 3 rows 878 (8 rows best);
    //   19K x 16: 4 rows 629..641, 8 rows 595..611, 3 rows 607..614, 2 rows 500; 19K x 8: 8 rows 407..417, 4 rows 361..368;
    //   83K x 16: 4 rows 271..273, 3 rows 260..265, 2 rows 226, 8 rows 219; 83K x 8: 8 rows 183..187, 4 rows 160..161.
    // (then about 64 rows per round were best at long context). Between 1.2K and 19K nothing is measured: the rule
    // keeps 8 rows there. Above 16 streams nothing is measured. 1..8: this number of rows at every position.
    static constexpr int64_t kLongPos = 16384;
    static constexpr int kLongRows = 128;
    static constexpr int kLongRun = 4;
    void set_max_run(int rows) {
        if (rows < 0 || rows > spec::kBlock) throw std::invalid_argument("SpecRounds: max_run must be in 0..8");
        max_run_ = rows;
    }
    int max_run() const { return max_run_; }
    // Rows of the run of a stream at position `pos` in a round with `long_streams` greedy streams at long context.
    int run_for(int64_t pos, int long_streams) const {
        if (max_run_ > 0) return max_run_;
        if (pos < kLongPos) return spec::kBlock;
        return std::max(kLongRun, std::min(spec::kBlock, kLongRows / std::max(1, long_streams)));
    }
    // Rows of the run of a SAMPLED stream: from its own position only (a fixed seed gives the same tokens alone
    // and beside other streams: the tokens of a sampled run depend on its length). 8 rows below kLongPos, from
    // there the row budget of kLongRows / 16 streams (8 rows since A5). A fixed length (max_run) wins.
    int run_for_sampled(int64_t pos) const {
        if (max_run_ > 0) return max_run_;
        return pos < kLongPos ? spec::kBlock : std::max(kLongRun, std::min(spec::kBlock, kLongRows / 16));
    }

private:
    static const SamplingParams& sp_of(const DecodeRow& r) {
        static const SamplingParams greedy_sp{};
        return r.sp ? *r.sp : greedy_sp;
    }
    void verify_part(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) {
        const size_t S = spec_idx_.size();
        n_drafts_.resize(S);
        d_slots_.clear();
        d_anchor_.clear();
        d_at_.assign(S, -1);
        int long_streams = 0;
        bool sampled = false;
        // The ONE place for the sampling parameters and the generated-token index of each run (review R5-N2):
        // draft_step_sampled gets the entries of the runs with drafts, accept_sampled all of them, so the two
        // calls cannot get other values for a stream. Index of the first new token = DecodeRow::sample_salt.
        r_sp_.clear();
        r_gen_.clear();
        for (size_t k = 0; k < S; ++k) {
            const DecodeRow& r = rows[spec_idx_[k]];
            long_streams += r.pos >= kLongPos;
            sampled = sampled || !sp_of(r).greedy();
            r_sp_.push_back(sp_of(r));
            r_gen_.push_back(static_cast<int64_t>(r.sample_salt));
        }
        // A draft step needs kBlock free positions below the context limit of the stream (src/spec/draft_batch.cuh
        // refuses len + 8 > max_ctx; review R6-B1): a stream nearer to the limit gets a run without drafts (one
        // token, as a plain round). The output does not change: the accept rule is exact for every run length.
        const int64_t ctx = core_.stream_ctx();
        d_sp_.clear();
        d_gen_.clear();
        for (size_t k = 0; k < S; ++k) {
            const DecodeRow& r = rows[spec_idx_[k]];
            const int run = sp_of(r).greedy() ? run_for(r.pos, long_streams) : run_for_sampled(r.pos);
            n_drafts_[k] = r.pos + spec::kBlock > ctx ? 0 : std::min(run, r.max_new) - 1;
            st_.ctx_limited += r.pos + spec::kBlock > ctx;
            if (n_drafts_[k] > 0) {
                d_at_[k] = static_cast<int>(d_slots_.size());
                d_slots_.push_back(r.slot);
                d_anchor_.push_back(r.token);
                d_sp_.push_back(r_sp_[k]);
                d_gen_.push_back(r_gen_[k]);
            }
        }
        double t = core_.now_ms();
        if (!d_slots_.empty()) {
            d_out_.resize(d_slots_.size() * static_cast<size_t>(spec::kMaxDrafts));
            if (sampled)
                core_.draft_step_sampled(d_slots_.data(), d_anchor_.data(), d_sp_.data(), d_gen_.data(), static_cast<int>(d_slots_.size()), d_out_.data());
            else
                core_.draft_step(d_slots_.data(), d_anchor_.data(), static_cast<int>(d_slots_.size()), d_out_.data());
            ++st_.draft_steps;
        }
        v_rows_.clear();
        run_t0_.resize(S);
        for (size_t k = 0; k < S; ++k) {
            const DecodeRow& r = rows[spec_idx_[k]];
            run_t0_[k] = static_cast<int>(v_rows_.size());
            v_rows_.push_back(Row{r.slot, r.token});
            for (int j = 0; j < n_drafts_[k]; ++j)
                v_rows_.push_back(Row{r.slot, d_out_[static_cast<size_t>(d_at_[k]) * spec::kMaxDrafts + static_cast<size_t>(j)]});
        }
        double t2 = core_.now_ms();
        st_.draft_ms += t2 - t;
        const int R = static_cast<int>(v_rows_.size());
        greedy_.resize(static_cast<size_t>(R));
        core_.verify_round(v_rows_.data(), R, greedy_.data());
        t = core_.now_ms();
        st_.verify_ms += t - t2;
        if (sampled) {
            // r_sp_ and r_gen_ (above), in the order of the round (greedy runs give -1, -1).
            s_acc_.assign(S, -1);
            s_tok_.assign(S, -1);
            core_.accept_sampled(r_sp_.data(), r_gen_.data(), static_cast<int>(S), s_acc_.data(), s_tok_.data());
            st_.sample_ms += core_.take_sample_ms();
            ++st_.sampled_rounds;
        }
        keep_.resize(S);
        for (size_t k = 0; k < S; ++k) {
            const int n = n_drafts_[k], t0 = run_t0_[k];
            const int32_t* drafts = n > 0 ? d_out_.data() + static_cast<size_t>(d_at_[k]) * spec::kMaxDrafts : nullptr;
            std::vector<int32_t>& o = out[spec_idx_[k]];
            spec::AcceptResult ar;
            if (sampled && s_acc_[k] >= 0) {
                // Sampled run: drafts 0..k-1 and the next token of the device rule.
                ar.accepted = s_acc_[k];
                ar.next_token = s_tok_[k];
                if (ar.accepted > n || ar.next_token < 0) throw std::logic_error("decode_round: accept_sampled out of range");
                o.assign(drafts, drafts + ar.accepted);
                o.push_back(ar.next_token);
                ++st_.sampled_runs;
                st_.sampled_emitted += static_cast<uint64_t>(ar.accepted) + 1;
            } else {
                if (!sp_of(rows[spec_idx_[k]]).greedy()) throw std::logic_error("decode_round: no sampled result for a sampled run");
                ar = spec::accept_greedy(greedy_.data() + t0, drafts, n);
                o.assign(greedy_.begin() + t0, greedy_.begin() + t0 + ar.accepted + 1);
            }
            keep_[k] = ar.accepted + 1;
            ++st_.kept_hist[ar.accepted];
            st_.emitted += static_cast<uint64_t>(ar.accepted) + 1;
            st_.drafted += static_cast<uint64_t>(n);
            st_.accepted += static_cast<uint64_t>(ar.accepted);
        }
        core_.commit_round(keep_.data(), static_cast<int>(S));
        st_.commit_ms += core_.now_ms() - t;
        ++st_.verify_rounds;
        st_.stream_rounds += S;
        st_.verify_rows += static_cast<uint64_t>(R);
    }

    void plain_part(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) {
        const double t = core_.now_ms();
        p_rows_.clear();
        for (size_t i : plain_idx_) p_rows_.push_back(Row{rows[i].slot, rows[i].token});
        const int R = static_cast<int>(p_rows_.size());
        const float* lg = core_.plain_round(p_rows_.data(), R);
        const int V = core_.vocab();
        for (int k = 0; k < R; ++k) {
            const DecodeRow& r = rows[plain_idx_[static_cast<size_t>(k)]];
            out[plain_idx_[static_cast<size_t>(k)]].push_back(
                sample_logits_host(lg + static_cast<size_t>(k) * static_cast<size_t>(V), V, *r.sp, r.sample_salt));
        }
        ++st_.plain_rounds;
        st_.plain_rows += static_cast<uint64_t>(R);
        st_.plain_ms += core_.now_ms() - t;
    }

    Core& core_;
    int max_run_ = 0;
    SpecRoundStats st_;
    std::vector<size_t> spec_idx_, plain_idx_;
    std::vector<int> n_drafts_, d_at_, run_t0_, keep_;
    std::vector<int32_t> d_slots_, d_anchor_, d_out_, greedy_, s_acc_, s_tok_;
    std::vector<SamplingParams> d_sp_, r_sp_;
    std::vector<int64_t> d_gen_, r_gen_;
    std::vector<Row> v_rows_, p_rows_;
};

// One line with the counters (the server log gets it when the engine ends).
inline std::string spec_stats_line(const SpecRoundStats& s) {
    char b[1024];
    const double vr = s.verify_rounds ? static_cast<double>(s.verify_rounds) : 1.0;
    int n = std::snprintf(b, sizeof b,
                          "spec_stats: rounds=%llu verify_rounds=%llu plain_rounds=%llu plain_rows=%llu stream_rounds=%llu verify_rows=%llu "
                          "emitted=%llu tokens_per_stream_round=%.3f accept_rate=%.3f mean_ms_per_verify_round: draft=%.3f verify=%.3f "
                          "commit=%.3f plain_ms_total=%.1f sampled_rounds=%llu sampled_runs=%llu sampled_tokens_per_run=%.3f sample_ms_total=%.1f "
                          "ctx_limited=%llu kept_hist=[",
                          static_cast<unsigned long long>(s.rounds), static_cast<unsigned long long>(s.verify_rounds),
                          static_cast<unsigned long long>(s.plain_rounds), static_cast<unsigned long long>(s.plain_rows),
                          static_cast<unsigned long long>(s.stream_rounds), static_cast<unsigned long long>(s.verify_rows),
                          static_cast<unsigned long long>(s.emitted),
                          s.stream_rounds ? static_cast<double>(s.emitted) / static_cast<double>(s.stream_rounds) : 0.0,
                          s.drafted ? static_cast<double>(s.accepted) / static_cast<double>(s.drafted) : 0.0, s.draft_ms / vr, s.verify_ms / vr,
                          s.commit_ms / vr, s.plain_ms, static_cast<unsigned long long>(s.sampled_rounds),
                          static_cast<unsigned long long>(s.sampled_runs),
                          s.sampled_runs ? static_cast<double>(s.sampled_emitted) / static_cast<double>(s.sampled_runs) : 0.0, s.sample_ms,
                          static_cast<unsigned long long>(s.ctx_limited));
    std::string r(b, static_cast<size_t>(std::max(0, std::min(n, static_cast<int>(sizeof b) - 1))));
    for (int k = 0; k < spec::kBlock; ++k) r += (k ? "," : "") + std::to_string(s.kept_hist[k]);
    return r + "]";
}

struct BatchOptions;
class BatchEngine;

// The device engine with speculative rounds. `opt` as for RealEngine; the constructor sets opt.spec. The draft
// model (mtp.safetensors) is read from opt.model_dir. Device memory of the draft model and of the round buffers
// is NOT in the plan of opt.mem_limit_gib (docs/DECODE_PATH.md): give a limit that leaves
// spec_extra_gib(streams, stream_ctx) free.
class RealEngineSpec : public Engine {
public:
    explicit RealEngineSpec(const BatchOptions& opt);
    ~RealEngineSpec() override;
    int32_t prefill_chunk(const PrefillChunk& c) override;
    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) override;
    void release(int slot) override;
    bool checkpoint(int slot) override;
    bool rewind(int slot, int64_t reserve_tokens) override;
    int32_t first_token(int slot, const SamplingParams& sp) override;   // A6: RealEngine::first_token

    KvPool& pool();
    BatchEngine& batch();
    SpecRoundStats stats() const;
    double draft_alloc_gib() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Device memory outside the memory plan of the engine, GiB [C from the sizes in src/spec/draft_batch.cuh and
// the notes of node D2]: draft weights 0.74, round save buffers 0.11, per slot 8.4 MB + 4,096 B x stream_ctx
// (context of the draft model), attention scratch of the draft step 8 x streams x 24 x (stream_ctx + 8) x 4 B,
// and the buffers of the device sampler (node S1, allocated at the first sampled round): draft weights
// 7 x streams x 200,058 x 4 B and target weights 8 x streams x 200,058 x 4 B (192 MB at 16 streams).
inline double spec_extra_gib(int streams, int64_t stream_ctx) {
    const double b = 0.85 * 1073741824.0 + static_cast<double>(streams) * (8.4e6 + 4096.0 * static_cast<double>(stream_ctx)) +
                     8.0 * static_cast<double>(streams) * 24.0 * static_cast<double>(stream_ctx + 8) * 4.0 +
                     15.0 * static_cast<double>(streams) * 200058.0 * 4.0;
    return b / 1073741824.0;
}

}  // namespace mx
