#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ink4060 {

// Host-side draft policy helpers for the fused (2-4 way) speculative path. Pure functions, no CUDA.

// Prompt lookup: find the most recent earlier occurrence of the last n tokens of `hist` (n = 4, then 3)
// within the last `window` tokens and copy up to `max_out` tokens that followed it. Returns the count.
inline int ngram_propose(const std::vector<int32_t>& hist, int max_out, int32_t* out, int window = 32768) {
    const int L = static_cast<int>(hist.size());
    const int lo = std::max(0, L - window);
    for (int n = 4; n >= 3; --n) {
        if (L < n + 1) continue;
        const int32_t* key = hist.data() + (L - n);
        for (int i = L - n - 1; i >= lo; --i) {
            if (hist[static_cast<size_t>(i)] != key[0]) continue;
            if (!std::equal(key, key + n, hist.data() + i)) continue;
            int k = 0;
            while (k < max_out && i + n + k < L) {
                out[k] = hist[static_cast<size_t>(i + n + k)];
                ++k;
            }
            if (k > 0) return k;
        }
    }
    return 0;
}

// Prompt lookup with the longest match (INK4060_SPEC_LOOKUP, off by default): the place of `hist` whose preceding
// tokens equal the longest suffix of `hist` (compared up to kLookupMaxMatch tokens; the most recent place on a
// tie), inside the last `window` tokens. With a match of at least `min_match` tokens, up to `max_out` tokens that
// followed the place are copied to `out` (a copy that runs past the end of `hist` goes on in `out`: periodic
// text). Returns the count; *match_len = longest match found (also below min_match).
constexpr int kLookupMaxMatch = 32;
constexpr int kLookupMinMatch = 16;
constexpr int kLookupWindow = 262144;
inline int lookup_propose(const std::vector<int32_t>& hist, int max_out, int32_t* out, int min_match = kLookupMinMatch,
                          int window = kLookupWindow, int* match_len = nullptr) {
    const int L = static_cast<int>(hist.size());
    if (match_len) *match_len = 0;
    if (max_out <= 0 || min_match < 1 || L < min_match + 1) return 0;
    const int32_t* h = hist.data();
    const int32_t last = h[L - 1];
    const int lo = std::max(0, L - 1 - std::max(1, window));
    int best_m = 0, best_i = -1;
    for (int i = L - 2; i >= lo; --i) {
        if (h[i] != last) continue;
        const int cap = std::min(kLookupMaxMatch, i + 1);
        int m = 1;
        while (m < cap && h[i - m] == h[L - 1 - m]) ++m;
        if (m > best_m) {
            best_m = m;
            best_i = i;
            if (m >= kLookupMaxMatch) break;
        }
    }
    if (match_len) *match_len = best_m;
    if (best_m < min_match) return 0;
    for (int k = 0; k < max_out; ++k) {
        const int j = best_i + 1 + k;
        out[k] = j < L ? h[j] : out[j - L];
    }
    return max_out;
}

// A lookup estimate is used (for the choice of the draft source and in the bounded depth rule) only after this
// many scored rounds of the stream: a new estimate has the start value of PosAcceptEst, which says nothing about
// the lookup drafts of this text.
constexpr int kLookupMinEvidence = 4;

// Leading tokens of a draft list that equal the tokens of the round (`emitted` = accepted drafts and the token
// of the verifier after them): the result of a draft source that the round did not use, for its estimate.
// *tested = positions with a known result (the first wrong position is known, positions after it are not).
inline int shadow_accepted(const int32_t* drafts, int n_drafts, const int32_t* emitted, int n_emitted, int* tested) {
    const int lim = std::max(0, std::min(n_drafts, n_emitted));
    int a = 0;
    while (a < lim && drafts[a] == emitted[a]) ++a;
    *tested = a < lim ? a + 1 : lim;
    return a;
}

// Fused-path draft length from the chain acceptance estimate p: keep draft position k while p^k is worth
// a verify row.
inline int multi_ns_for_p(float p) {
    if (p >= 0.62f) return 3;
    if (p >= 0.45f) return 2;
    return 1;
}

// =============================================================================
// Deeper speculation in fused rounds (INK4060_SPEC_DEPTH, off by default): up to 7 drafts = 8 verify rows for
// each stream, 32 rows for each fused verify. Every drafted token is still checked by the target verify.
// =============================================================================
constexpr int kSpecDefaultDrafts = 3;   // drafts for each stream without the switch
constexpr int kSpecMaxDrafts = 7;       // Block-8 drafter: 7 drafts after the anchor
constexpr int kSpecMaxStreams = 4;
constexpr int kSpecMaxRows = kSpecMaxStreams * (kSpecMaxDrafts + 1);

// INK4060_SPEC_DEPTH value: "4".."7" = largest draft count of a stream in a fused round. All other text = 3.
inline int parse_spec_depth(const char* s) {
    if (!s || s[0] <= '0' + kSpecDefaultDrafts || s[0] > '0' + kSpecMaxDrafts || s[1] != '\0') return kSpecDefaultDrafts;
    return s[0] - '0';
}

// Depth in force: `depth_text` (INK4060_SPEC_DEPTH) unless the master switch text (INK4060_REFERENCE_KERNELS)
// is a number other than 0 (the rule of reference_kernels_forced()).
inline int spec_depth_in_force(const char* depth_text, const char* reference_text) {
    if (reference_text && std::atoi(reference_text) != 0) return kSpecDefaultDrafts;
    return parse_spec_depth(depth_text);
}

// The row buffers of the runner and of the drafter hold one prefill chunk of rows, and the MoE item buffer of a
// 32-row round needs a chunk of 64 rows. A smaller chunk keeps the default depth.
constexpr int kSpecMinChunk = 64;
inline int spec_depth_for_chunk(int drafts, int max_prefill_chunk) {
    const int d = std::clamp(drafts, kSpecDefaultDrafts, kSpecMaxDrafts);
    return max_prefill_chunk >= kSpecMinChunk ? d : kSpecDefaultDrafts;
}

// Row classes of a fused verify round. The total row count of a round selects kernel families with other
// arithmetic: 2..8 rows use the batched GEMV for the dense linears, 9 rows or more the tensor-core GEMM; the MoE
// uses the tensor-core kernels from `moe_tc_min_rows` rows on (INK4060_MOE_M16_MIN_ROWS, default 16) and the
// FP32 kernels below. Rows inside one class give the same bits for each row; rows of two classes do not.
// Returns in [*lo, *hi] the class that holds `ref_rows`, cut to 2..max_rows.
inline void spec_row_class(int ref_rows, int dense_tc_min_rows, int moe_tc_min_rows, int max_rows, int* lo, int* hi) {
    int l = 2, h = max_rows;
    const int cuts[2] = {dense_tc_min_rows, moe_tc_min_rows};
    for (int c : cuts) {
        if (c <= 2 || c > max_rows) continue;
        if (ref_rows >= c) l = std::max(l, c);
        else h = std::min(h, c - 1);
    }
    *lo = l;
    *hi = h;
}

// Split of the rows of a round for kernels that keep the bits of the 16-row round only up to `max_chunk` rows
// (they select another kernel above it). rows <= max_chunk: one chunk. Up to 2 x max_chunk: two halves (the
// first half takes the odd row), so a round of 4 rows or more has no chunk of 1 row.
struct RowChunks {
    int n = 0;
    int r0[2] = {};
    int len[2] = {};
};
inline RowChunks spec_row_chunks(int rows, int max_chunk) {
    RowChunks c;
    if (rows <= 0) return c;
    if (rows <= max_chunk || rows > 2 * max_chunk) {
        c.n = 1;
        c.len[0] = rows;
        return c;
    }
    c.n = 2;
    c.len[0] = (rows + 1) / 2;
    c.r0[1] = c.len[0];
    c.len[1] = rows - c.len[0];
    return c;
}

// Histogram of stream-rounds by (drafts in the round, accepted drafts). Drafts are accepted as a chain:
// "accepted = a" means that drafts 1..a were equal to the target tokens and draft a + 1 (if the round had one)
// was not. Position counters (1-based position k): proposed = rounds with a draft at k, tested = rounds whose
// chain came to k (drafts 1..k-1 accepted), accepted = rounds that accepted draft k.
struct DraftDepthHist {
    uint64_t n[kSpecMaxDrafts + 1][kSpecMaxDrafts + 1] = {};  // [drafted][accepted]

    void add(int drafted, int accepted) {
        if (drafted < 0 || drafted > kSpecMaxDrafts) return;
        ++n[drafted][std::clamp(accepted, 0, drafted)];
    }
    void merge(const DraftDepthHist& o) {
        for (int d = 0; d <= kSpecMaxDrafts; ++d) {
            for (int a = 0; a <= kSpecMaxDrafts; ++a) n[d][a] += o.n[d][a];
        }
    }
    uint64_t rounds(int drafted) const {
        uint64_t r = 0;
        if (drafted >= 0 && drafted <= kSpecMaxDrafts) {
            for (int a = 0; a <= drafted; ++a) r += n[drafted][a];
        }
        return r;
    }
    // Rounds with a draft at position k whose accepted count is at least `min_acc`.
    uint64_t reach(int k, int min_acc) const {
        uint64_t r = 0;
        for (int d = std::max(k, 1); d <= kSpecMaxDrafts; ++d) {
            for (int a = std::max(min_acc, 0); a <= d; ++a) r += n[d][a];
        }
        return r;
    }
    uint64_t proposed(int k) const { return (k >= 1 && k <= kSpecMaxDrafts) ? reach(k, 0) : 0; }
    uint64_t tested(int k) const { return (k >= 1 && k <= kSpecMaxDrafts) ? reach(k, k - 1) : 0; }
    uint64_t accepted(int k) const { return (k >= 1 && k <= kSpecMaxDrafts) ? reach(k, k) : 0; }
};

// /metrics lines of a DraftDepthHist: for each draft position k = 1..7 the proposed, tested and accepted
// stream-rounds (acceptance of position k = accepted / tested), and the stream-rounds for each draft count.
inline std::string draft_depth_metrics(const DraftDepthHist& h) {
    std::string out;
    for (int k = 1; k <= kSpecMaxDrafts; ++k) {
        const std::string pre = "ink4060_dspark_pos" + std::to_string(k);
        out += pre + "_proposed_total " + std::to_string(h.proposed(k)) + "\n";
        out += pre + "_tested_total " + std::to_string(h.tested(k)) + "\n";
        out += pre + "_accepted_total " + std::to_string(h.accepted(k)) + "\n";
    }
    for (int d = 1; d <= kSpecMaxDrafts; ++d) {
        out += "ink4060_dspark_rounds_drafts" + std::to_string(d) + "_total " + std::to_string(h.rounds(d)) + "\n";
    }
    return out;
}

// Chain acceptance of each draft position of one stream: decayed counts of the rounds that tested position k
// (den) and of those that accepted it (num). All positions decay in every round, so a position that the stream
// does not draft any more goes back to the pooled estimate and is tried again.
struct PosAcceptEst {
    float num[kSpecMaxDrafts] = {};
    float den[kSpecMaxDrafts] = {};
    // Start estimate of the pooled acceptance: 0.85 with the weight of 4 tested positions. The replay on the
    // recorded texts is best near 0.85..0.9 (the first rounds of a stream decide with this value); the mean
    // acceptance of real traffic was 0.896 for each position (road-to-250 3.3).
    float prior_num = 3.4f, prior_den = 4.0f;
    int rounds = 0;   // update() calls of this stream (evidence for the bounded depth rule)

    void update(int drafted, int accepted, float decay = 0.92f) {
        const int d = std::clamp(drafted, 0, kSpecMaxDrafts);
        const int a = std::clamp(accepted, 0, d);
        if (rounds < (1 << 30)) ++rounds;
        for (int k = 0; k < kSpecMaxDrafts; ++k) {
            num[k] *= decay;
            den[k] *= decay;
            if (k < d && k <= a) {
                den[k] += 1.0f;
                if (k < a) num[k] += 1.0f;
            }
        }
    }
    // Acceptance over all positions, with the start estimate prior_num / prior_den.
    float pooled() const {
        float sn = prior_num, sd = prior_den;
        for (int k = 0; k < kSpecMaxDrafts; ++k) {
            sn += num[k];
            sd += den[k];
        }
        return sn / sd;
    }
    // Acceptance of position k (1-based), drawn to the pooled estimate with the weight of `prior_weight` rounds.
    float q(int k, float prior_weight = 4.0f) const {
        if (k < 1 || k > kSpecMaxDrafts) return 0.0f;
        return (num[k - 1] + prior_weight * pooled()) / (den[k - 1] + prior_weight);
    }
};

// Time model of a fused round (ms), from the window-1 measurements of 2026-12-08 (d250-plan.md section 8):
// 16-row round 60.87 ms at 4 x 1.2K and 70.90 ms at 4 x 72K; MoE 41.2 ms of it; 12 -> 16 rows cost 0.9 ms
// without the MoE; one Markov step 0.21 ms; a stream with 6..8 rows uses the 2-tile global attention (7.9 ms for
// 4 streams at 72K); a round of 8 rows or fewer has the slower dense path (52.06 ms measured at 8 rows against
// 46.2 ms of this model); the FP32 MoE kernels take 1.53 times the tensor-core time (54.97 against 35.93 ms).
// deep_ms is an estimate, not a measurement: a round above 16 rows runs the row-dot and loop-gate launches in two
// halves, has no fused small-kernel launches (node-d10) and no batched drafter ingest (16 rows, 4 for each stream).
struct SpecCostModel {
    // Values of the integration build (INK4060_ATTN_TC_DECODE=7 with the n-tile kernel, moe2 MoE kernels, fused
    // rounds of 17..32 rows inside VerifyRows32Scope), source text, CUDA graph rounds, 2026-12-08: 4 x 1.2K 61.37 /
    // 71.74 / 78.07 / 82.00 / 85.0 ms at 16 / 20 / 24 / 28 / 32 rows; 4 x 72K 69.0 ms at 16 rows and 95.5 ms at 32
    // rows (computed from two runs with one of the two kernel switches off each).
    float base_ms = 61.2f;           // 16 rows, 4 streams, no context
    float ctx_ms_per_k = 0.0271f;    // for each stream and 1000 context tokens
    float moe_ms = 38.8f;            // MoE of the 16-row round
    float row_ms = 0.225f;           // for each row, without the MoE
    float markov_ms = 0.21f;         // for each draft position of the deepest stream
    float tile2_ms_per_k = 0.0105f;  // for each stream with 6..8 rows and 1000 context tokens (n-tile kernel)
    float gemv_ms = 4.6f;            // rounds of 8 rows or fewer
    float moe_slow = 1.53f;          // rounds below moe_tc_min_rows
    float deep_ms = 6.5f;            // rounds above 16 rows: second local attention block, drafter unembed route
    int moe_tc_min_rows = 16;
};

// INK4060_SPEC_COST="base,ctx,moe,row,markov,tile2,gemv,slow,deep": values of SpecCostModel in this order. An empty
// or invalid item keeps its default; items after the ninth are ignored.
inline SpecCostModel parse_spec_cost(const char* s) {
    SpecCostModel m;
    float* f[9] = {&m.base_ms, &m.ctx_ms_per_k, &m.moe_ms, &m.row_ms, &m.markov_ms, &m.tile2_ms_per_k, &m.gemv_ms,
                   &m.moe_slow, &m.deep_ms};
    for (int i = 0; s && i < 9; ++i) {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s && v >= 0.0f && v < 1e6f && (*end == ',' || *end == '\0')) *f[i] = v;
        while (*s && *s != ',') ++s;
        if (*s == '\0') break;
        ++s;
    }
    return m;
}

// Bytes of the expert weights that a round of `rows` rows reads, relative to the 16-row round (measured from the
// expert ids of 160 traced rounds, union over 4 streams; 1..3 rows: one stream alone). Between the points: a line.
inline float spec_moe_union(int rows) {
    static constexpr int kR[12] = {0, 1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32};
    static constexpr float kU[12] = {0.0f, 0.147f, 0.251f, 0.338f, 0.456f, 0.698f, 0.874f, 1.0f, 1.104f, 1.188f, 1.261f, 1.323f};
    const int r = std::clamp(rows, 0, kSpecMaxRows);
    int i = 1;
    while (kR[i] < r) ++i;
    const float t = static_cast<float>(r - kR[i - 1]) / static_cast<float>(kR[i] - kR[i - 1]);
    return kU[i - 1] + t * (kU[i] - kU[i - 1]);
}

// Model time of a fused round: `drafts[s]` drafts (drafts + 1 verify rows) and `ctx_k[s]` thousand context tokens
// for each of `n` streams.
inline float spec_round_ms(const SpecCostModel& m, int n, const int* drafts, const float* ctx_k) {
    int rows = 0, deepest = 0;
    float ms = m.base_ms;
    for (int s = 0; s < n; ++s) {
        rows += drafts[s] + 1;
        deepest = std::max(deepest, drafts[s]);
        ms += m.ctx_ms_per_k * ctx_k[s];
        if (drafts[s] + 1 >= 6) ms += m.tile2_ms_per_k * ctx_k[s];
    }
    const float moe = spec_moe_union(rows) * (rows < m.moe_tc_min_rows ? m.moe_slow : 1.0f);
    ms += m.moe_ms * (moe - 1.0f) + m.row_ms * static_cast<float>(rows - 16) +
          m.markov_ms * static_cast<float>(deepest - kSpecDefaultDrafts);
    if (rows <= 8) ms += m.gemv_ms;
    if (rows > 16) ms += m.deep_ms;
    return ms;
}

// Expected tokens of one stream-round with d drafts: the target token plus the accepted drafts of the chain.
// q[k] = acceptance of draft position k + 1.
inline float spec_expected_tokens(const float* q, int d) {
    float tok = 1.0f, chain = 1.0f;
    for (int k = 0; k < d; ++k) {
        chain *= std::clamp(q[k], 0.0f, 1.0f);
        tok += chain;
    }
    return tok;
}

// Expected tokens of one stream-round with d drafts from an acceptance estimate.
inline float spec_est_tokens(const PosAcceptEst& e, int d) {
    float q[kSpecMaxDrafts];
    for (int k = 0; k < kSpecMaxDrafts; ++k) q[k] = e.q(k + 1);
    return spec_expected_tokens(q, std::clamp(d, 0, kSpecMaxDrafts));
}

struct SpecAllocIn {
    int num_streams = 0;
    int max_drafts = kSpecDefaultDrafts;              // largest draft count of a stream (the depth in force)
    int min_rows = 2, max_rows = kSpecMaxRows;        // allowed total verify rows (row class of the round)
    float q[kSpecMaxStreams][kSpecMaxDrafts] = {};    // acceptance of draft position k + 1 of stream s
    float ctx_k[kSpecMaxStreams] = {};                // context of stream s in 1000 tokens
    int prev[kSpecMaxStreams] = {};                   // drafts of the last round of stream s (0: none)
    float keep_gain = 0.02f;                          // the last shape stays unless another is this much better
};

// Row allocation by expected value: the draft count of each stream that gives the most expected tokens for each
// ms of the model round time, over all shapes with 1..max_drafts drafts for each stream and a total row count in
// min_rows..max_rows. The shape of the last round is kept while no other shape is better by keep_gain (fewer
// CUDA graph captures). Returns the expected tokens per ms of `out_drafts` (negative: no shape is in the row
// range; out_drafts is then the default shape).
inline float spec_allocate(const SpecCostModel& m, const SpecAllocIn& in, int* out_drafts) {
    const int n = std::clamp(in.num_streams, 1, kSpecMaxStreams);
    const int cap = std::clamp(in.max_drafts, 1, kSpecMaxDrafts);
    float tok[kSpecMaxStreams][kSpecMaxDrafts + 1];
    for (int s = 0; s < n; ++s) {
        for (int d = 0; d <= cap; ++d) tok[s][d] = spec_expected_tokens(in.q[s], d);
    }
    auto rate = [&](const int* d) {
        int rows = 0;
        float t = 0.0f;
        for (int s = 0; s < n; ++s) {
            rows += d[s] + 1;
            t += tok[s][d[s]];
        }
        if (rows < in.min_rows || rows > in.max_rows) return -1.0f;
        return t / std::max(1.0f, spec_round_ms(m, n, d, in.ctx_k));
    };
    int best[kSpecMaxStreams], d[kSpecMaxStreams];
    for (int s = 0; s < n; ++s) {
        best[s] = std::min(kSpecDefaultDrafts, cap);
        d[s] = 1;
    }
    float best_rate = rate(best);
    for (;;) {
        const float r = rate(d);
        if (r > best_rate) {
            best_rate = r;
            std::copy(d, d + n, best);
        }
        int s = 0;
        while (s < n && d[s] == cap) d[s++] = 1;
        if (s == n) break;
        ++d[s];
    }
    bool prev_ok = true;
    for (int s = 0; s < n; ++s) prev_ok = prev_ok && in.prev[s] >= 1 && in.prev[s] <= cap;
    if (prev_ok) {
        const float rp = rate(in.prev);
        if (rp > 0.0f && best_rate < rp * (1.0f + in.keep_gain)) {
            best_rate = rp;
            std::copy(in.prev, in.prev + n, best);
        }
    }
    std::copy(best, best + n, out_drafts);
    return best_rate;
}

// Settings of the deeper speculation rounds. INK4060_SPEC_ALLOC=0: every stream has the same draft count, `depth`
// or the largest count that the row class of the round allows (no allocator).
// INK4060_SPEC_CLASS=free: the total row count of a round can leave the row class of the n x 4 row round of today
// (faster rounds for 2 and 3 streams; the output bits of those rounds change to those of another class).
// INK4060_SPEC_COST: time model (parse_spec_cost).
// Bounded depth rule (the default of the allocator; INK4060_SPEC_SHAPES=free gives the free allocator back).
// A round of kSpecMaxStreams streams has one of two shapes: 3 drafts for each stream (the round of today) or
// `depth` drafts for each stream. Fairness rule: the deep shape is used only when the expected rate (tokens for
// each ms) of every stream is at least (1 - fair) times its rate in the round of today, and the rate of all
// streams together is higher by gain_in. A stream that accepts few drafts thus stops the deep shape for the
// round: it does not pay for the rows of the others. (HTTP A/B of perf/integ5: the free allocator took rows from
// such streams and made their rounds longer: one stream 38.2 -> 35.0 tok/s, all streams 152.0 -> 139.4 tok/s.)
// INK4060_SPEC_FAIR="fair,gain_in,gain_out,min_rounds,dwell".
struct SpecFair {
    float fair = 0.05f;        // largest loss of rate of one stream against the round of today
    float gain_in = 0.10f;     // gain of the rate of all streams that starts deep rounds
    float gain_out = 0.03f;    // deep rounds go on while the gain is at least this
    float stay_slack = 0.03f;  // added to `fair` while the rounds are deep (no change of shape at the limit)
    int min_rounds = 12;       // rounds of evidence of each stream before its first deep round
    int dwell = 4;             // consecutive rounds that meet the rule before the first deep round
};
// The start values (gain_in, min_rounds, dwell) were chosen on the offline replay of 7 HTTP runs
// (tests/data/spec_http_seq.txt; a model for drafts 4..7 and for the round time, not a measurement): with
// 0.04 / 8 / 3 the estimate of 8 rounds started deep rounds that did not pay in the replay (-1.8 % and -1.1 % in
// two runs of 512 tokens); with 0.10 / 12 / 4 no run of the replay loses more than 0.4 %. The values are tuned on
// the same 7 runs; no HTTP run of the rule exists yet.
inline SpecFair parse_spec_fair(const char* s) {
    SpecFair f;
    float v[5] = {f.fair, f.gain_in, f.gain_out, static_cast<float>(f.min_rounds), static_cast<float>(f.dwell)};
    for (int i = 0; s && i < 5; ++i) {
        char* end = nullptr;
        const float x = std::strtof(s, &end);
        if (end != s && x >= 0.0f && x < 1e6f && (*end == ',' || *end == '\0')) v[i] = x;
        while (*s && *s != ',') ++s;
        if (*s == '\0') break;
        ++s;
    }
    f.fair = std::min(v[0], 1.0f);
    f.gain_in = v[1];
    f.gain_out = std::min(v[2], v[1]);
    f.min_rounds = static_cast<int>(v[3]);
    f.dwell = std::max(1, static_cast<int>(v[4]));
    return f;
}

struct SpecRoundCfg {
    int depth = kSpecDefaultDrafts;   // largest draft count of a stream
    bool alloc = true;
    bool class_free = false;
    bool bounded = true;              // allocator: bounded depth rule (two shapes); false: free allocator
    int dense_tc_min_rows = 9;        // ModelRunner::launch_linear: 2..8 rows batched GEMV, above tensor-core GEMM
    int moe_tc_min_rows = 16;         // ModelRunner::moe_tc_min_rows_in_force()
    SpecCostModel cost;
    SpecFair fair;
};
inline SpecRoundCfg spec_round_cfg(const char* alloc_text, const char* class_text, const char* cost_text, int moe_tc_min_rows,
                                   const char* shapes_text = nullptr, const char* fair_text = nullptr) {
    SpecRoundCfg c;
    c.alloc = !(alloc_text && alloc_text[0] == '0');
    c.class_free = class_text && std::string(class_text) == "free";
    c.bounded = !(shapes_text && std::string(shapes_text) == "free");
    c.moe_tc_min_rows = moe_tc_min_rows;
    c.cost = parse_spec_cost(cost_text);
    c.cost.moe_tc_min_rows = moe_tc_min_rows;
    c.fair = parse_spec_fair(fair_text);
    return c;
}

// State of the bounded depth rule for the fused group of a drafter.
struct SpecModeState {
    bool deep = false;
    int streak = 0;          // consecutive rounds that met the start rule
    uint64_t switches = 0;   // changes of shape
    uint64_t deep_rounds = 0;
};

// /metrics lines of the bounded depth rule and of the prompt-lookup drafts.
inline std::string spec_rule_metrics(uint64_t mode_switches, uint64_t round_shapes, uint64_t lookup_rounds,
                                     uint64_t lookup_drafted, uint64_t lookup_accepted) {
    std::string o;
    o += "ink4060_spec_mode_switches_total " + std::to_string(mode_switches) + "\n";
    o += "ink4060_spec_round_shapes " + std::to_string(round_shapes) + "\n";
    o += "ink4060_dspark_lookup_rounds_total " + std::to_string(lookup_rounds) + "\n";
    o += "ink4060_dspark_lookup_drafted_total " + std::to_string(lookup_drafted) + "\n";
    o += "ink4060_dspark_lookup_accepted_total " + std::to_string(lookup_accepted) + "\n";
    return o;
}

// Shapes that the bounded depth rule can give to a round of n streams.
inline int spec_bounded_shape_count(int n, int depth) {
    return (n == kSpecMaxStreams && depth > kSpecDefaultDrafts) ? 2 : 1;
}

// Bounded depth rule for one fused round. tok3[s] / tokD[s] = expected tokens of stream s with 3 / c.depth drafts
// (spec_expected_tokens of the estimate of its draft source), rounds[s] = rounds of evidence of stream s, pos0[s]
// = its context length in tokens. Sets ns[s] for all n streams and returns true for the deep shape.
// Fewer than kSpecMaxStreams streams: the round of today (their row classes have no gain from more rows).
inline bool spec_plan_bounded(const SpecRoundCfg& c, int n, const float* tok3, const float* tokD, const int* rounds,
                              const int* pos0, SpecModeState* st, int* ns) {
    const int base = std::min(c.depth, kSpecDefaultDrafts);
    bool want = false;
    if (n == kSpecMaxStreams && c.depth > kSpecDefaultDrafts) {
        int d3[kSpecMaxStreams], dD[kSpecMaxStreams];
        float ctx_k[kSpecMaxStreams];
        for (int s = 0; s < n; ++s) {
            d3[s] = base;
            dD[s] = c.depth;
            ctx_k[s] = 1e-3f * static_cast<float>(pos0[s]);
        }
        const float t3 = std::max(1.0f, spec_round_ms(c.cost, n, d3, ctx_k));
        const float tD = std::max(1.0f, spec_round_ms(c.cost, n, dD, ctx_k));
        float sum3 = 0.0f, sumD = 0.0f, worst = 1e30f;
        bool evidence = true;
        for (int s = 0; s < n; ++s) {
            sum3 += tok3[s];
            sumD += tokD[s];
            worst = std::min(worst, (tokD[s] / tD) / (std::max(1e-6f, tok3[s]) / t3));
            evidence = evidence && rounds[s] >= c.fair.min_rounds;
        }
        const float gain = (sumD / tD) / (std::max(1e-6f, sum3) / t3);
        if (st->deep) {
            // a stream without evidence (a new stream in the place of one that ended) stops the deep rounds
            want = evidence && worst >= 1.0f - c.fair.fair - c.fair.stay_slack && gain >= 1.0f + c.fair.gain_out;
        } else {
            const bool ok = evidence && worst >= 1.0f - c.fair.fair && gain >= 1.0f + c.fair.gain_in;
            st->streak = ok ? st->streak + 1 : 0;
            want = st->streak >= c.fair.dwell;
        }
    } else {
        st->streak = 0;
    }
    if (want != st->deep) {
        ++st->switches;
        st->streak = 0;
    }
    st->deep = want;
    if (want) ++st->deep_rounds;
    for (int s = 0; s < n; ++s) ns[s] = want ? c.depth : base;
    return want;
}

// Draft count of each of the n streams of one fused round. est[s] = acceptance estimate of stream s, pos0[s] = its
// context length in tokens, ns[s] = draft count of its last allocated round on entry (0: none) and of this round
// on return.
// Row class kept and allocator on (the defaults): the depth applies to rounds of kSpecMaxStreams streams only. A
// round of 2 or 3 streams keeps the draft count of today: inside its row class (2..8 rows, 9..15 rows) more rows
// gave no gain in the full-model measurements (2 x 72K -5.0 %, 3 x 20K -1.7 %, one run each), so the shape of
// today stays. A fixed draft count (allocator off: INK4060_SPEC_ALLOC=0, INK4060_MULTI_NS=4..7, measurement
// phases) is an explicit request and is honoured for every stream count, cut to the row class.
inline void spec_plan_round(const SpecRoundCfg& c, int n, const PosAcceptEst* const* est, const int* pos0, int* ns) {
    if (c.alloc && !c.class_free && n < kSpecMaxStreams) {
        for (int s = 0; s < n; ++s) ns[s] = std::min(c.depth, kSpecDefaultDrafts);
        return;
    }
    SpecAllocIn in;
    in.num_streams = n;
    in.max_drafts = c.depth;
    if (!c.class_free) {
        spec_row_class(n * (kSpecDefaultDrafts + 1), c.dense_tc_min_rows, c.moe_tc_min_rows, kSpecMaxRows, &in.min_rows, &in.max_rows);
    }
    for (int s = 0; s < n; ++s) {
        for (int k = 0; k < kSpecMaxDrafts; ++k) in.q[s][k] = est[s]->q(k + 1);
        in.ctx_k[s] = 1e-3f * static_cast<float>(pos0[s]);
        in.prev[s] = ns[s];
        // no allocator: the same count for each stream, inside the row range (the n x 4 row round is always inside)
        ns[s] = std::clamp(std::min(c.depth, in.max_rows / std::max(1, n) - 1), 1, kSpecMaxDrafts);
    }
    if (c.alloc) spec_allocate(c.cost, in, ns);
}

// =============================================================================
// Decisions of the fused round glue (DSparkDrafter::speculative_step_multi). Pure functions, so that the unit
// tests cover them without a drafter.
// =============================================================================

// Text of an opt-in switch: only "1" is on.
inline bool switch_text_on(const char* s) { return s && s[0] == '1' && s[1] == '\0'; }

// Fixed draft count for all streams of a round: `ns_req` (INK4060_MULTI_NS or the override of a measurement
// tool) when it is in 1..depth, else 0 = none.
inline int spec_fixed_ns(int ns_req, int depth) { return (ns_req >= 1 && ns_req <= depth) ? ns_req : 0; }

// A round takes its draft counts from the depth rules (bounded rule, allocator or a fixed count above 3) when
// the depth in force is above 3, no stream samples and no fixed count of 1..3 is set.
inline bool spec_round_on(int depth, bool all_greedy, int fixed_ns) {
    return depth > kSpecDefaultDrafts && all_greedy && (fixed_ns == 0 || fixed_ns > kSpecDefaultDrafts);
}

// Settings of a depth round: the environment settings `env` with the depth in force or the fixed count, and the
// allocator off for a fixed count. alloc_override: -1 = the environment value, 0 / 1 = allocator off / on.
inline SpecRoundCfg spec_round_cfg_in_force(const SpecRoundCfg& env, int depth, int fixed_ns, int alloc_override) {
    SpecRoundCfg c = env;
    c.depth = fixed_ns ? fixed_ns : depth;
    if (alloc_override >= 0) c.alloc = alloc_override != 0;
    c.alloc = c.alloc && fixed_ns == 0;
    return c;
}

// INK4060_SPEC_LOOKUP_MIN: shortest match of lookup_propose, 1..kLookupMaxMatch. All other text = the default.
inline int parse_lookup_min(const char* s) {
    const int v = s ? std::atoi(s) : 0;
    return (v >= 1 && v <= kLookupMaxMatch) ? v : kLookupMinMatch;
}

// Prompt-lookup drafts are prepared in a round only with the switch on and when no stream of the round samples.
inline bool lookup_round_on(bool switch_on, bool all_greedy) { return switch_on && all_greedy; }

// Lookup drafts of one stream for a round with the depth `depth`: none without a token history, with an empty
// history or when the history does not end with the anchor token of the round. Returns the count (0 or
// min(depth, kSpecMaxDrafts)); `out` holds kSpecMaxDrafts tokens.
inline int lookup_round_propose(const std::vector<int32_t>* hist, int32_t anchor, int depth, int32_t* out, int min_match) {
    if (!hist || hist->empty() || hist->back() != anchor) return 0;
    return lookup_propose(*hist, std::min(depth, kSpecMaxDrafts), out, min_match);
}

// Expected tokens of one stream for the bounded depth rule (tok3 / tokD of spec_plan_bounded): those of its
// DSpark estimate `ds`, or those of its lookup estimate `lk` when they are more, the stream has `lk_k` > 0
// lookup drafts in the round and the lookup estimate has kLookupMinEvidence scored rounds.
inline void spec_bounded_tokens(const PosAcceptEst& ds, const PosAcceptEst& lk, int lk_k, int depth, float* tok3, float* tokD) {
    *tok3 = spec_est_tokens(ds, kSpecDefaultDrafts);
    *tokD = spec_est_tokens(ds, depth);
    if (lk_k > 0 && lk.rounds >= kLookupMinEvidence) {
        *tok3 = std::max(*tok3, spec_est_tokens(lk, std::min(kSpecDefaultDrafts, lk_k)));
        *tokD = std::max(*tokD, spec_est_tokens(lk, std::min(depth, lk_k)));
    }
}

// A stream with `lk_k` lookup drafts and `ns` drafts in the round uses the lookup drafts when its lookup
// estimate has kLookupMinEvidence scored rounds and gives more expected tokens than its DSpark estimate.
inline bool lookup_use(const PosAcceptEst& lk, const PosAcceptEst& ds, int lk_k, int ns) {
    return lk_k > 0 && lk.rounds >= kLookupMinEvidence && spec_est_tokens(lk, std::min(ns, lk_k)) > spec_est_tokens(ds, ns);
}

// Tokens of a prompt-lookup source replace the first drafts of a stream: copies min(src_k, ns) tokens of `src`
// to `drafts` (the `ns` drafts of the stream; the rest stay). Returns the count.
inline int draft_overlay(const int32_t* src, int src_k, int ns, int32_t* drafts) {
    const int n = std::max(0, std::min(src_k, ns));
    std::copy(src, src + n, drafts);
    return n;
}

// Estimate updates of one greedy stream after a round with `ns` drafts of which `acc_drafts` were accepted
// (`emitted` = the tokens of the round: accepted drafts and the token of the verifier after them).
// used_lookup: the lookup drafts were the first drafts of the round. Their result is direct (min(lk_k, ns)
// drafts used, returned with the accepted count for the lookup counters) and the DSpark drafts `ds_drafts` are
// scored as a shadow. Else: the DSpark result is direct (only with score_ds: a depth round or a lookup round)
// and the lookup drafts, if the stream had some, are scored as a shadow; the result is {0, 0}.
struct LookupRoundScore {
    int used = 0;
    int accepted = 0;
};
inline LookupRoundScore lookup_score_round(bool used_lookup, const int32_t* lk_toks, int lk_k, const int32_t* ds_drafts, int ns,
                                           int acc_drafts, const int32_t* emitted, int n_emitted, bool score_ds,
                                           PosAcceptEst* lk_est, PosAcceptEst* ds_est, float decay = 0.92f) {
    LookupRoundScore r;
    int tested = 0;
    if (used_lookup) {
        r.used = std::min(lk_k, ns);
        r.accepted = std::min(acc_drafts, r.used);
        lk_est->update(r.used, r.accepted, decay);
        const int ds_acc = shadow_accepted(ds_drafts, ns, emitted, n_emitted, &tested);
        ds_est->update(tested, ds_acc, decay);
        return r;
    }
    if (score_ds) ds_est->update(ns, acc_drafts, decay);
    if (lk_k > 0) {
        const int lk_acc = shadow_accepted(lk_toks, lk_k, emitted, n_emitted, &tested);
        lk_est->update(tested, lk_acc, decay);
    }
    return r;
}

// Summary line of the prompt-lookup drafts of a CLI run (ink4060_cli --test-dspark --multi-ctx, printed only
// with INK4060_SPEC_LOOKUP=1).
inline std::string lookup_summary_line(uint64_t lookup_rounds, uint64_t drafted, uint64_t accepted) {
    return "  [SPEC-LOOKUP] stream-rounds with lookup drafts=" + std::to_string(lookup_rounds) + " lookup drafts proposed=" +
           std::to_string(drafted) + " accepted=" + std::to_string(accepted);
}

// =============================================================================
// Rounds of 2 and 3 streams inside the 16-row budget (INK4060_SPEC_SMALL; not set = "16" when one row class for
// decode launches of 1..16 rows is in force, else off).
//   "1"  = the row class of each round is kept (same output tokens as without the switch): a 3-stream round uses
//          4 drafts for each stream (15 rows, the 9..15 row class of the 12-row round) when the estimate pays for
//          the longer round. 2-stream rounds do not change (8 rows is the limit of their class).
//   "16" = budget of 16 rows without the class rule (the output tokens of 2- and 3-stream rounds change to those
//          of the 16-row class, the class of the 4-stream round): 2 streams use 7 drafts each, 3 streams
//          5 + 4 + 4 drafts (16 rows).
// With one row class for decode launches of 1..16 rows in force, "1" has the shapes of "16" (the promotion) and
// changes the speed only. A promoted "1" on a runner without the row class has its own shape again for the round
// (class kept); the default is then off for the round (spec_small_needs_class, spec_small_without_class). Greedy streams only; a round with a sampling stream keeps the rules of today.
// 1-stream steps keep the rule of today: a rule from the acceptance estimate and the step time gave the same
// rate in the replay of full-model traces (pi-wave depth result, 2026-12-09).
// =============================================================================
constexpr int kSmallRowBudget = 16;

// INK4060_SPEC_SMALL text: "1" -> 1, "16" -> 16, all other text -> 0.
inline int parse_spec_small(const char* s) {
    if (!s) return 0;
    if (s[0] == '1' && s[1] == '\0') return 1;
    if (s[0] == '1' && s[1] == '6' && s[2] == '\0') return 16;
    return 0;
}

// Mode in force: 0 = off (also with the master switch INK4060_REFERENCE_KERNELS, a number other than 0),
// 1 = class kept, 16 = budget of 16 rows (asked for, or "1" together with the row class).
// `row_class` = one row class for decode launches of 1..16 rows is in force (engine/row_class.hpp,
// ModelRunner::one_row_class_env()): the round shape then does not change the output tokens.
// Variable not set (nullptr): the default = 16 with the row class, else 0. "0" (and all other text) = off.
inline int spec_small_in_force(const char* small_text, const char* reference_text, bool row_class) {
    if (reference_text && std::atoi(reference_text) != 0) return 0;
    if (!small_text) return row_class ? 16 : 0;
    const int m = parse_spec_small(small_text);
    if (m == 0) return 0;
    return (m == 16 || row_class) ? 16 : 1;
}
// True when the mode in force `mode` of this text keeps the output tokens only with the row class: the budget of 16
// rows that came from the default or from the promotion of "1". "16" is asked for by name: it keeps its meaning
// without the class (other tokens for rounds of 2 and 3 streams). Mode 1 keeps the row class of each round by its
// own rule (spec_small_deep_shape), so it needs no guard.
inline bool spec_small_needs_class(const char* small_text, int mode) { return mode == 16 && parse_spec_small(small_text) != 16; }
// Mode of a round on a runner without the row class when spec_small_needs_class() is true: "1" keeps the meaning
// that it has without the promotion (class kept, 3 streams with 4 + 4 + 4 drafts); the default is off.
inline int spec_small_without_class(const char* small_text) { return parse_spec_small(small_text) == 1 ? 1 : 0; }
// True when one of the two draft rules is in force (spec_small_in_force, conf_rule_in_force): the rounds of 2 and 3
// streams then have more row count tuples, and the decode graphs get a byte budget by default
// (engine/graph_budget.hpp).
inline bool draft_rules_in_force(int spec_small, int conf_rule) { return spec_small != 0 || conf_rule != 0; }

// Buffers that the mode needs. Runner: SWA backups of 5 or 8 rows for each stream (the depth of the runner).
// Drafter: Markov head rows for all streams of a round together (12 at the default depth 3; 16 at depth 4 hold
// the 14 drafts of 2 x 7 and the 13 drafts of 5 + 4 + 4).
// Mode value of a configuration field: 1 and 16 are modes, all other values are 0 (off).
inline int spec_small_norm(int mode) { return (mode == 1 || mode == 16) ? mode : 0; }
// Fixed or planned draft counts of a round fit the buffers when each count is in 1..stream_cap (a 1-stream step:
// 1..7) and, for 2 streams or more, the counts together are inside the Markov head rows.
inline bool spec_small_fits(const int* ns, int n, int stream_cap, int markov_rows) {
    int sum = 0;
    for (int s = 0; s < n; ++s) {
        if (ns[s] < 1 || ns[s] > (n == 1 ? kSpecMaxDrafts : stream_cap)) return false;
        sum += ns[s];
    }
    return n >= 1 && (n == 1 || sum <= markov_rows);
}
inline int spec_small_runner_drafts(int mode) { return mode == 16 ? kSpecMaxDrafts : (mode == 1 ? 4 : kSpecDefaultDrafts); }
inline int spec_small_markov_drafts(int mode) { return mode == 16 ? 4 : kSpecDefaultDrafts; }

// Time of a round of 1..3 streams by its total verify rows (ms; a line inside each kernel class). `keep*` = the
// kernels of today (2..8 rows: FP32 GEMV dense and FP32 MoE; 9..15 rows: tensor-core dense and FP32 MoE; 16 rows:
// tensor-core dense and MoE). `c16*` = INK4060_ROWCLASS16=1 (one class, two lines: up to 8 rows and above).
// Values: full-model CLI rounds of the pi-wave window c1 (2026-12-09, source text, 8K context for each stream,
// production flags). Class kept: 1 stream 30.04 / 40.70 / 51.40 / 61.94 ms at 2 / 4 / 6 / 8 rows, 2 streams x 4
// rows 64.61 ms, 3 streams 74.66 / 77.71 / 84.32 / 87.49 ms at 12 / 13 / 14 / 15 rows, 16 rows 58.23 ms
// (2 x 8) and 64.23 ms (6 + 5 + 5). INK4060_ROWCLASS16=1: 1 stream 31.88 / 38.12 / 42.71 ms at 4 / 6 / 8 rows,
// 2 streams 44.92 / 49.01 / 52.26 / 58.63 ms at 8 / 10 / 12 / 16 rows, 3 streams 55.20 / 62.68 / 64.67 ms at
// 12 / 15 / 16 rows. The model is within 2 ms of these points.
struct SmallCostModel {
    float keep8_base = 19.41f, keep8_row = 5.317f;     // 2..8 rows
    float keep15_base = 18.14f, keep15_row = 4.277f;   // 9..15 rows
    float keep16_ms = 55.0f;                           // 16 rows
    // The values with INK4060_ROWCLASS16 (the code default since 2026-12-09) and the stream and deep terms are a
    // least-squares fit to the rounds of the deployed build (w4-drule window w1, 2026-12-09, production
    // environment, code text, 20K context for each stream; median ms): 1 stream 25.46 / 29.09 / 32.72 / 34.31 /
    // 37.04 / 39.37 / 40.93 at 2..8 rows; 2 streams 40.04 / 44.19 / 47.24 / 52.47 / 54.96 / 58.45 at 6 / 8 / 10 /
    // 12 / 14 / 16 rows; 3 streams 49.53 / 53.62 / 60.00 / 61.71 / 63.64 at 9 / 12 / 14 / 15 / 16 rows; 4 streams
    // 64.08 at 16 rows. Largest error of the model 1.8 ms (2 streams, 10 rows), root mean square 0.75 ms. The
    // `keep*` values (INK4060_ROWCLASS16=0) are those of the kernels of 2026-12-08: not measured again.
    float c16_base = 21.48f, c16_row = 2.385f;         // 1..8 rows, INK4060_ROWCLASS16=1
    float c16_row_hi = 1.65f;                          // each row above 8, INK4060_ROWCLASS16=1
    float stream_ms = 2.78f;                           // each stream after the first
    float ctx_ms_per_k = 0.0271f;                      // for each stream and 1000 context tokens
    float deep_stream_ms = 0.65f;                      // each stream with more than 4 rows (16-row class only)
};

// INK4060_SPEC_SMALL_COST="k8b,k8r,k15b,k15r,k16,c16b,c16r,c16hi,stream,ctx,deep": values of SmallCostModel in this
// order. An empty or invalid item keeps its default.
inline SmallCostModel parse_small_cost(const char* s) {
    SmallCostModel m;
    float* f[11] = {&m.keep8_base, &m.keep8_row, &m.keep15_base, &m.keep15_row, &m.keep16_ms,     &m.c16_base,
                    &m.c16_row,    &m.c16_row_hi, &m.stream_ms,  &m.ctx_ms_per_k, &m.deep_stream_ms};
    for (int i = 0; s && i < 11; ++i) {
        char* end = nullptr;
        const float v = std::strtof(s, &end);
        if (end != s && v >= 0.0f && v < 1e6f && (*end == ',' || *end == '\0')) *f[i] = v;
        while (*s && *s != ',') ++s;
        if (*s == '\0') break;
        ++s;
    }
    return m;
}

// Model time of a round of `n` streams with `rows` verify rows in total, `n_deep` streams with more than 4 rows
// and `ctx_k_sum` thousand context tokens (sum over the streams). c16: INK4060_ROWCLASS16=1 is in force.
inline float small_round_ms(const SmallCostModel& m, bool c16, int n, int rows, float ctx_k_sum, int n_deep = 0) {
    const float r = static_cast<float>(std::clamp(rows, 1, kSmallRowBudget));
    const float deep = m.deep_stream_ms * static_cast<float>(std::max(0, n_deep));
    float ms;
    if (c16) ms = m.c16_base + m.c16_row * std::min(r, 8.0f) + m.c16_row_hi * std::max(0.0f, r - 8.0f) + deep;
    else if (rows <= 8) ms = m.keep8_base + m.keep8_row * r;
    else if (rows <= 15) ms = m.keep15_base + m.keep15_row * r;
    else ms = m.keep16_ms + deep;
    return ms + m.stream_ms * static_cast<float>(std::max(1, n) - 1) + m.ctx_ms_per_k * ctx_k_sum;
}

// Settings of the rule. INK4060_SPEC_SMALL_FAIR="fair,gain_in,gain_out,min_rounds,dwell" (as SpecFair).
struct SmallRoundCfg {
    int mode = 0;            // spec_small_in_force
    bool c16 = false;        // INK4060_ROWCLASS16=1 in force
    int markov_rows = 12;    // Markov head rows of the drafter for one round
    int moe_tc_min_rows = 16;   // ModelRunner::moe_tc_min_rows_in_force(): 12 and 15 rows must be on one side of it
    SmallCostModel cost;
    float fair = 0.05f;      // largest loss of rate of one stream against the round of today
    float gain_in = 0.04f;   // gain of the rate of all streams that starts deep rounds
    float gain_out = 0.01f;  // deep rounds go on while the gain is at least this
    float stay_slack = 0.03f;
    int min_rounds = 4;      // rounds of evidence of each stream before its first deep round
    int dwell = 2;           // consecutive rounds that meet the rule before the first deep round
};
inline SmallRoundCfg small_round_cfg(int mode, bool c16, int markov_rows, const char* cost_text, const char* fair_text,
                                     int moe_tc_min_rows = 16) {
    SmallRoundCfg c;
    c.mode = spec_small_norm(mode);
    c.c16 = c16;
    c.markov_rows = markov_rows;
    c.moe_tc_min_rows = moe_tc_min_rows;
    c.cost = parse_small_cost(cost_text);
    float v[5] = {c.fair, c.gain_in, c.gain_out, static_cast<float>(c.min_rounds), static_cast<float>(c.dwell)};
    const char* s = fair_text;
    for (int i = 0; s && i < 5; ++i) {
        char* end = nullptr;
        const float x = std::strtof(s, &end);
        if (end != s && x >= 0.0f && x < 1e6f && (*end == ',' || *end == '\0')) v[i] = x;
        while (*s && *s != ',') ++s;
        if (*s == '\0') break;
        ++s;
    }
    c.fair = std::min(v[0], 1.0f);
    c.gain_in = v[1];
    c.gain_out = std::min(v[2], v[1]);
    c.min_rounds = static_cast<int>(v[3]);
    c.dwell = std::max(1, static_cast<int>(v[4]));
    return c;
}

// Deep shape of a round of n = 2 or 3 streams (draft count of each stream in round order); false: the mode has
// none for this stream count (the round of today stays). Class kept: 3 streams 4 + 4 + 4 drafts (15 rows), only
// when the 12-row and the 15-row round have the same expert kernels. Budget
// of 16 rows: 2 streams 7 + 7, 3 streams 5 + 4 + 4 (the first stream of the round has the sixth row). The shape
// must fit the Markov head rows of the drafter.
inline bool spec_small_deep_shape(const SmallRoundCfg& c, int n, int* d) {
    if (c.mode == 0 || n < 2 || n > 3) return false;
    int sum = 0;
    if (c.mode == 16) {
        if (n == 2) d[0] = d[1] = kSpecMaxDrafts;
        else { d[0] = 5; d[1] = d[2] = 4; }
    } else {
        if (n == 2) return false;
        // class kept: 12 and 15 rows must be one row class (not with INK4060_MOE_M16_MIN_ROWS = 13..15)
        int lo = 0, hi = 0;
        spec_row_class(3 * (kSpecDefaultDrafts + 1), 9, c.moe_tc_min_rows, kSpecMaxRows, &lo, &hi);
        if (hi < 15) return false;
        d[0] = d[1] = d[2] = 4;
    }
    for (int s = 0; s < n; ++s) sum += d[s];
    return sum <= c.markov_rows;
}

// Rule for one fused round of 2 or 3 streams: the round of today (3 drafts for each stream) or the deep shape.
// est[s] = acceptance estimate of stream s, pos0[s] = its context length in tokens. The deep shape is used when
// its model time is not above the time of the round of today (budget 16 with the kernels of today: the 16-row
// round is faster than the 8-row and the 12-row round), or when the fairness rule of SpecFair holds with the
// values of `c`: every stream keeps (1 - fair) of its expected rate and all streams together gain gain_in, for
// `dwell` consecutive rounds, each stream with min_rounds rounds of evidence. Sets ns[s]; returns true for the
// deep shape.
inline bool spec_small_plan(const SmallRoundCfg& c, int n, const PosAcceptEst* const* est, const int* pos0, SpecModeState* st,
                            int* ns) {
    int deep[kSpecMaxStreams] = {};
    bool want = false;
    if (spec_small_deep_shape(c, n, deep)) {
        float ctx_sum = 0.0f;
        int rows3 = 0, rows_d = 0, n_deep = 0;
        for (int s = 0; s < n; ++s) {
            ctx_sum += 1e-3f * static_cast<float>(pos0[s]);
            rows3 += kSpecDefaultDrafts + 1;
            rows_d += deep[s] + 1;
            if (deep[s] + 1 > 4) ++n_deep;
        }
        const float t3 = std::max(1.0f, small_round_ms(c.cost, c.c16, n, rows3, ctx_sum));
        const float t_d = std::max(1.0f, small_round_ms(c.cost, c.c16, n, rows_d, ctx_sum, n_deep));
        if (t_d <= t3) {
            want = true;
        } else {
            float sum3 = 0.0f, sum_d = 0.0f, worst = 1e30f;
            bool evidence = true;
            for (int s = 0; s < n; ++s) {
                const float a = spec_est_tokens(*est[s], kSpecDefaultDrafts), b = spec_est_tokens(*est[s], deep[s]);
                sum3 += a;
                sum_d += b;
                worst = std::min(worst, (b / t_d) / (std::max(1e-6f, a) / t3));
                evidence = evidence && est[s]->rounds >= c.min_rounds;
            }
            const float gain = (sum_d / t_d) / (std::max(1e-6f, sum3) / t3);
            if (st->deep) {
                want = evidence && worst >= 1.0f - c.fair - c.stay_slack && gain >= 1.0f + c.gain_out;
            } else {
                const bool ok = evidence && worst >= 1.0f - c.fair && gain >= 1.0f + c.gain_in;
                st->streak = ok ? st->streak + 1 : 0;
                want = st->streak >= c.dwell;
            }
        }
    } else {
        st->streak = 0;
    }
    if (want != st->deep) {
        ++st->switches;
        st->streak = 0;
    }
    st->deep = want;
    if (want) ++st->deep_rounds;
    for (int s = 0; s < n; ++s) ns[s] = want ? deep[s] : kSpecDefaultDrafts;
    return want;
}

// Start estimate of a new stream from the acceptance of the streams before it (`pooled` = decayed acceptance over
// all positions of the drafter, `weight` = its decayed count of tested positions): the start value of
// PosAcceptEst (0.85 with the weight of 4 positions) moves to `pooled` as the evidence grows, inside 0.5..0.97.
inline void spec_small_seed(PosAcceptEst* e, float pooled, float weight) {
    const float w = std::clamp(weight / 64.0f, 0.0f, 1.0f);
    const float p = std::clamp(0.85f + w * (pooled - 0.85f), 0.5f, 0.97f);
    e->prior_num = p * e->prior_den;
}

// INK4060_SPEC_SMALL_FIX (measurement only): one digit 1..7 for each stream = fixed draft counts for rounds of
// exactly that many streams ("7": 1-stream steps with 7 drafts; "44": 2-stream rounds with 4 + 4). Returns the
// stream count (0: no valid text) and sets ns[0..n-1].
inline int parse_small_fix(const char* s, int* ns) {
    if (!s) return 0;
    int n = 0;
    for (; s[n] != '\0'; ++n) {
        if (n >= kSpecMaxStreams || s[n] < '1' || s[n] > '0' + kSpecMaxDrafts) return 0;
        ns[n] = s[n] - '0';
    }
    return n;
}

// /metrics lines of the rule.
inline std::string spec_small_metrics(int mode, uint64_t deep2, uint64_t deep3, uint64_t switches) {
    std::string o;
    o += "ink4060_spec_small_mode " + std::to_string(mode) + "\n";
    o += "ink4060_spec_small_deep2_rounds_total " + std::to_string(deep2) + "\n";
    o += "ink4060_spec_small_deep3_rounds_total " + std::to_string(deep3) + "\n";
    o += "ink4060_spec_small_switches_total " + std::to_string(switches) + "\n";
    return o;
}

// =============================================================================
// Verify rows from the confidence of the drafter (INK4060_DRAFT_CONF_RULE; not set = "3" when one row class for
// decode launches of 1..16 rows is in force, else off).
// The Markov head top-1 kernel leaves, for each draft position, the largest final logit of each block of 32
// vocabulary rows. From these the host makes a confidence value for the position (no kernel change, no VRAM).
//   bit 0 ("1", "3"): a 1-stream step drafts the 7 tokens of the block, and the verify launch gets only the first k
//          drafts: the k with the most expected tokens for each ms of the step time.
//   bit 1 ("2", "3"): a greedy round of 2 or 3 streams gets, for each stream, the first drafts that pay for their
//          rows in the round (conf_trim_round), from the drafts of the shape that the rule of the round chose.
//   bit 2 ("4".."7", not in the default): a greedy round of 4 streams gets, for each stream, 1 or 3 of its 3 drafts
//          (conf_trim_round4). The round keeps its 16-row limit; a round can have 8, 10, 12, 14 or 16 rows.
// The verify checks every draft that it gets, and with INK4060_ROWCLASS16 all decode launches of 1..16 rows are
// one row class, so the output tokens do not change; only the number of rows of a step or round does.
// =============================================================================

// Confidence of one draft position: the softmax probability of the top-1 token over the block maxima `v[0..n-1]`
// (1 / sum of exp(v - max)). The sum has one term for each block, not for each token, so the value is an upper
// bound of the top-1 probability of the drafter. 0 for an empty list.
// Blocks more than kConfLogitSpan below the largest value are not in the sum (each is below 1.2e-7 of the top-1
// term, so all blocks of the vocabulary together change the value by less than 0.1 %): the host cost is one
// compare for each block and one exp for the few blocks near the top.
constexpr float kConfLogitSpan = 16.0f;
inline float draft_conf_from_blocks(const float* v, int n) {
    if (!v || n <= 0) return 0.0f;
    float mx = v[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, v[i]);
    const float lo = mx - kConfLogitSpan;
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (v[i] > lo) sum += std::exp(v[i] - mx);
    }
    return sum >= 1.0f ? 1.0f / sum : 0.0f;   // a list with a NaN or without a finite largest value: 0
}

// Scratch layout of the confidence parts: draft position p writes one value for each block of 32 vocabulary rows to
// part p of a buffer that holds `vocab` values. Returns the values of one part, or 0 when the rule is off or
// `parts` parts do not fit in the buffer (then each position uses part 0 and there is no confidence value).
inline size_t conf_part_step(bool on, int parts, int vocab) {
    if (!on || parts <= 0 || vocab <= 0) return 0;
    const size_t blocks = static_cast<size_t>((vocab + 31) / 32);
    return static_cast<size_t>(parts) * blocks <= static_cast<size_t>(vocab) ? blocks : 0;
}

// Draft positions of one stream that have a confidence value: `n`, at most kSpecMaxDrafts (the size of the
// confidence arrays of a step and of a round), 0 for a negative count. The confidence rule of a 1-stream step drafts
// conf_draft_limit(block size - 1) tokens, so a drafter block above 8 does not write after the arrays.
inline int conf_draft_limit(int n) { return std::clamp(n, 0, kSpecMaxDrafts); }

constexpr int kConfKnots = 9;
constexpr int kConfMaxParts = 4 * kSpecMaxDrafts;   // draft positions of one round that can have a confidence value
struct ConfRuleCfg {
    int flags = 0;   // conf_rule_in_force: bit 0 = 1-stream steps, bit 1 = rounds of 2 and 3 streams, bit 2 = rounds of 4 streams
    // Acceptance of a draft position (given that the chain came to it) by its confidence value: a line between the
    // knots.
    float knot[kConfKnots] = {0.0f, 0.30f, 0.50f, 0.70f, 0.85f, 0.95f, 0.99f, 0.999f, 1.0f};
    // Values: w4-drule window w2 (2026-12-10, full model, 2 streams with 7 + 7 drafts, code text and pi text,
    // 3,065 tested positions; 22 / 152 / 225 / 256 / 242 / 279 / 353 / 466 / 1,070 positions at the knots).
    float acc[kConfKnots] = {0.080f, 0.254f, 0.351f, 0.591f, 0.640f, 0.779f, 0.876f, 0.938f, 0.993f};
    // 1-stream step time in ms: base + row x verify rows + ctx x 1000 context tokens, with the 7 drafts in the
    // base. Values: w4-drule window w1 (2026-12-09, deployed build, code text, 20K): 7 drafts made and k verified:
    // 26.8 / 30.2 / 33.6 / 34.9 / 37.5 / 39.6 / 40.9 ms for k = 1..7.
    float base_ms = 22.0f, row_ms = 2.36f, ctx_ms_per_k = 0.0271f;
    // 4-stream round time in ms: base + row x verify rows + ctx_ms_per_k x 1000 context tokens of all streams, with
    // the 12 drafts in the base. Values: deployed build of 2026-12-10, full model, fixed schedule at 4 x 20K, rounds of
    // 8 / 10 / 12 / 16 rows: 49.0 / 54.3 / 58.2 / 64.1 ms (verify launch 42.6 -> 57.1 ms from 8 to 16 rows).
    float r4_base_ms = 28.0f, r4_row_ms = 1.81f;
    int min_drafts = 1;
    bool odd_counts = true;   // rounds of 2 and 3 streams: 1, 3, 5 or 7 drafts for a stream (fewer round shapes)
};

// INK4060_DRAFT_CONF_RULE text: "1".."7" (bits as above); all other text = 0. Off with the master switch
// INK4060_REFERENCE_KERNELS (a number other than 0) and without the row class (`row_class` = one row class for
// decode launches of 1..16 rows is in force, engine/row_class.hpp: the launches of the row counts that the rule can
// make must be one row class).
// Variable not set (nullptr): the default = 3 (both bits) with the row class. "0" = off.
inline int conf_rule_in_force(const char* rule_text, const char* reference_text, bool row_class) {
    if (reference_text && std::atoi(reference_text) != 0) return 0;
    if (!row_class) return 0;
    if (!rule_text) return 3;
    if (rule_text[0] < '1' || rule_text[0] > '7' || rule_text[1] != '\0') return 0;
    return rule_text[0] - '0';
}

// Start line of the server: the values in force of the two draft rules and the row class guard.
// `split` = row_class_split() of the runner (nullptr = one row class is in force).
inline std::string draft_rules_start_line(int spec_small, int conf_rule, const char* split) {
    std::string o = "[SCHED] draft rules in force: INK4060_SPEC_SMALL=" + std::to_string(spec_small) +
                    " INK4060_DRAFT_CONF_RULE=" + std::to_string(conf_rule) + " | one row class for decode launches of 1..16 rows: ";
    o += split ? std::string("no (") + split + ")" : std::string("yes");
    return o;
}

// INK4060_DRAFT_CONF_CAL="a0,...,a8" (acceptance at the 9 knots), INK4060_DRAFT_CONF_COST="base,row,ctx" and
// INK4060_DRAFT_CONF4_COST="base,row" (4-stream rounds). An empty or invalid item keeps its default.
inline ConfRuleCfg conf_rule_cfg(int flags, const char* cal_text, const char* cost_text, const char* cost4_text = nullptr) {
    ConfRuleCfg c;
    c.flags = flags & 7;
    auto parse = [](const char* s, float* out, int n, float hi) {
        for (int i = 0; s && i < n; ++i) {
            char* end = nullptr;
            const float v = std::strtof(s, &end);
            if (end != s && v >= 0.0f && v <= hi && (*end == ',' || *end == '\0')) out[i] = v;
            while (*s && *s != ',') ++s;
            if (*s == '\0') break;
            ++s;
        }
    };
    parse(cal_text, c.acc, kConfKnots, 1.0f);
    float cost[3] = {c.base_ms, c.row_ms, c.ctx_ms_per_k};
    parse(cost_text, cost, 3, 1e6f);
    c.base_ms = cost[0];
    c.row_ms = cost[1];
    c.ctx_ms_per_k = cost[2];
    float cost4[2] = {c.r4_base_ms, c.r4_row_ms};
    parse(cost4_text, cost4, 2, 1e6f);
    c.r4_base_ms = cost4[0];
    c.r4_row_ms = cost4[1];
    return c;
}

// Acceptance estimate of a draft position with the confidence value `conf`.
inline float conf_accept(const ConfRuleCfg& c, float conf) {
    const float x = std::clamp(conf, c.knot[0], c.knot[kConfKnots - 1]);
    int i = 1;
    while (i < kConfKnots - 1 && c.knot[i] < x) ++i;
    const float w = c.knot[i] - c.knot[i - 1];
    const float t = w > 0.0f ? (x - c.knot[i - 1]) / w : 1.0f;
    return c.acc[i - 1] + t * (c.acc[i] - c.acc[i - 1]);
}

// Draft count of a 1-stream step: k in min_drafts..n with the most expected tokens for each ms. conf[i] =
// confidence of draft position i + 1 (n positions were drafted), ctx_k = context of the stream in 1000 tokens.
// Ties keep the smaller count.
inline int conf_draft_count(const ConfRuleCfg& c, const float* conf, int n, float ctx_k) {
    const int cap = std::clamp(n, 1, kSpecMaxDrafts);
    const int lo = std::clamp(c.min_drafts, 1, cap);
    const float fixed = c.base_ms + c.ctx_ms_per_k * std::max(0.0f, ctx_k);
    float chain = 1.0f, tok = 1.0f, best_rate = -1.0f;
    int best = lo;
    for (int k = 1; k <= cap; ++k) {
        chain *= conf_accept(c, conf[k - 1]);
        tok += chain;
        if (k < lo) continue;
        const float rate = tok / std::max(1e-3f, fixed + c.row_ms * static_cast<float>(k + 1));
        if (rate > best_rate) {
            best_rate = rate;
            best = k;
        }
    }
    return best;
}

// Rows of a round of n = 2..4 greedy streams. ns[s] = drafts that stream s has, conf[s][i] = confidence of its
// draft position i + 1, ctx_k_sum = context of all streams in 1000 tokens. Each stream starts with min_drafts
// drafts; then the draft with the largest chain acceptance of all streams is added while it raises the expected
// tokens for each ms of the model round time (small_round_ms with INK4060_ROWCLASS16). With odd_counts a stream
// then gets the next odd count (not above its drafts). Sets keep[s] in 1..ns[s]; returns the kept drafts of all
// streams.
inline int conf_trim_round(const ConfRuleCfg& c, const SmallCostModel& m, int n, const int* ns,
                           float (*conf)[kSpecMaxDrafts], float ctx_k_sum, int* keep) {
    const int nn = std::clamp(n, 1, kSpecMaxStreams);
    float chain[kSpecMaxStreams][kSpecMaxDrafts + 1];
    int cap[kSpecMaxStreams];
    float tok = 0.0f;
    int rows = 0;
    auto deep_streams = [&]() {
        int d = 0;
        for (int s = 0; s < nn; ++s) d += keep[s] + 1 > 4 ? 1 : 0;
        return d;
    };
    for (int s = 0; s < nn; ++s) {
        cap[s] = std::clamp(ns[s], 1, kSpecMaxDrafts);
        chain[s][0] = 1.0f;
        for (int k = 1; k <= cap[s]; ++k) chain[s][k] = chain[s][k - 1] * conf_accept(c, conf[s][k - 1]);
        keep[s] = std::clamp(c.min_drafts, 1, cap[s]);
        for (int k = 0; k <= keep[s]; ++k) tok += chain[s][k];
        rows += keep[s] + 1;
    }
    float t = std::max(1e-3f, small_round_ms(m, true, nn, rows, ctx_k_sum, deep_streams()));
    for (;;) {
        int bs = -1;
        for (int s = 0; s < nn; ++s) {
            if (keep[s] < cap[s] && (bs < 0 || chain[s][keep[s] + 1] > chain[bs][keep[bs] + 1])) bs = s;
        }
        if (bs < 0) break;
        ++keep[bs];
        const float t2 = std::max(1e-3f, small_round_ms(m, true, nn, rows + 1, ctx_k_sum, deep_streams()));
        const float tok2 = tok + chain[bs][keep[bs]];
        if (tok2 / t2 <= tok / t) {
            --keep[bs];
            break;
        }
        tok = tok2;
        t = t2;
        ++rows;
    }
    int sum = 0;
    for (int s = 0; s < nn; ++s) {
        if (c.odd_counts) keep[s] = std::min(cap[s], keep[s] | 1);
        sum += keep[s];
    }
    return sum;
}

// Rows of a round of 4 greedy streams (bit 2). ns[s] = drafts that stream s has (3 in the round of today),
// conf[s][i] = confidence of its draft position i + 1, ctx_k_sum = context of all streams in 1000 tokens. Each stream
// starts with min_drafts drafts. Then the stream whose next drafts have the most expected tokens for each row gets
// them, while that raises the expected tokens for each ms of the round (r4_base_ms, r4_row_ms) and the round stays
// inside 16 rows. With odd_counts a stream goes to its next odd count in one step (1 -> 3), so a round of 4 streams
// with 3 drafts has 16 row count tuples at most. Sets keep[s] in 1..ns[s]; returns the kept drafts of all streams.
inline int conf_trim_round4(const ConfRuleCfg& c, int n, const int* ns, float (*conf)[kSpecMaxDrafts], float ctx_k_sum, int* keep) {
    constexpr int kRowLimit = 16;
    const int nn = std::clamp(n, 1, kSpecMaxStreams);
    float chain[kSpecMaxStreams][kSpecMaxDrafts + 1];
    int cap[kSpecMaxStreams];
    float tok = 0.0f;
    int rows = 0;
    for (int s = 0; s < nn; ++s) {
        cap[s] = std::clamp(ns[s], 1, kSpecMaxDrafts);
        chain[s][0] = 1.0f;
        for (int k = 1; k <= cap[s]; ++k) chain[s][k] = chain[s][k - 1] * conf_accept(c, conf[s][k - 1]);
        keep[s] = std::clamp(c.min_drafts, 1, cap[s]);
        for (int k = 0; k <= keep[s]; ++k) tok += chain[s][k];
        rows += keep[s] + 1;
    }
    const float fixed = c.r4_base_ms + c.ctx_ms_per_k * std::max(0.0f, ctx_k_sum);
    for (;;) {
        int bs = -1, bstep = 0;
        float bgain = 0.0f;
        for (int s = 0; s < nn; ++s) {
            if (keep[s] >= cap[s]) continue;
            const int step = c.odd_counts ? std::min(cap[s], (keep[s] + 1) | 1) - keep[s] : 1;
            if (rows + step > kRowLimit) continue;
            float gain = 0.0f;
            for (int k = keep[s] + 1; k <= keep[s] + step; ++k) gain += chain[s][k];
            if (bs < 0 || gain * static_cast<float>(bstep) > bgain * static_cast<float>(step)) {
                bs = s;
                bstep = step;
                bgain = gain;
            }
        }
        if (bs < 0) break;
        const float t = std::max(1e-3f, fixed + c.r4_row_ms * static_cast<float>(rows));
        const float t2 = std::max(1e-3f, fixed + c.r4_row_ms * static_cast<float>(rows + bstep));
        if ((tok + bgain) / t2 <= tok / t) break;
        keep[bs] += bstep;
        tok += bgain;
        rows += bstep;
    }
    int sum = 0;
    for (int s = 0; s < nn; ++s) sum += keep[s];
    return sum;
}

// /metrics lines of the rule: 1-stream steps that used it and their drafts that the verify did not get; the same
// for the streams of rounds of 2, 3 and 4 streams.
inline std::string conf_rule_metrics(int flags, uint64_t steps, uint64_t cut, uint64_t fused_streams, uint64_t fused_cut) {
    std::string o;
    o += "ink4060_draft_conf_rule " + std::to_string(flags) + "\n";
    o += "ink4060_draft_conf_steps_total " + std::to_string(steps) + "\n";
    o += "ink4060_draft_conf_drafts_cut_total " + std::to_string(cut) + "\n";
    o += "ink4060_draft_conf_fused_stream_rounds_total " + std::to_string(fused_streams) + "\n";
    o += "ink4060_draft_conf_fused_drafts_cut_total " + std::to_string(fused_cut) + "\n";
    return o;
}

}  // namespace ink4060
