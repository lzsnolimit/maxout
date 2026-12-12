// CPU tests of the deeper-speculation policy (src/engine/draft_policy.hpp, src/engine/spec_scratch.hpp).
//   ink4060_test_draft_policy                 unit tests
//   ink4060_test_draft_policy --replay FILE   offline replay of the row allocator on recorded acceptance sequences
//                                             (tests/data/spec_solo_seq.txt) against fixed draft counts
//   ink4060_test_draft_policy --replay-http FILE   offline replay of the bounded depth rule on the acceptance
//                                             sequences of HTTP runs (tests/data/spec_http_seq.txt)
#include "engine/draft_policy.hpp"
#include "engine/graph_budget.hpp"
#include "engine/row_class.hpp"
#include "engine/spec_scratch.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace ink4060;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            return 1;                                                              \
        }                                                                          \
    } while (0)

namespace {

bool near(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol; }

int test_ngram_and_ns() {
    const std::vector<int32_t> h = {1, 2, 3, 4, 9, 8, 1, 2, 3, 4};
    int32_t out[3] = {};
    CHECK(ngram_propose(h, 3, out) == 3 && out[0] == 9 && out[1] == 8 && out[2] == 1);
    CHECK(ngram_propose({1, 2, 3}, 3, out) == 0);                      // too short
    CHECK(ngram_propose({5, 6, 7, 5, 1, 6, 7, 5}, 2, out) == 2 && out[0] == 1 && out[1] == 6);   // 3-gram match
    CHECK(ngram_propose({1, 2, 3, 4, 5, 6, 7, 8}, 3, out) == 0);       // no repeat
    CHECK(multi_ns_for_p(0.7f) == 3 && multi_ns_for_p(0.5f) == 2 && multi_ns_for_p(0.1f) == 1);
    return 0;
}

int test_depth_switch() {
    CHECK(parse_spec_depth(nullptr) == 3);
    CHECK(parse_spec_depth("") == 3 && parse_spec_depth("3") == 3 && parse_spec_depth("0") == 3);
    CHECK(parse_spec_depth("4") == 4 && parse_spec_depth("7") == 7);
    CHECK(parse_spec_depth("8") == 3 && parse_spec_depth("70") == 3 && parse_spec_depth("x") == 3);
    CHECK(spec_depth_in_force("7", nullptr) == 7 && spec_depth_in_force("7", "0") == 7);
    CHECK(spec_depth_in_force("7", "1") == 3 && spec_depth_in_force("7", "2") == 3 && spec_depth_in_force("7", "x") == 7);
    CHECK(spec_depth_in_force(nullptr, nullptr) == 3);
    // a prefill chunk below 64 rows keeps the default depth
    CHECK(spec_depth_for_chunk(7, 1024) == 7 && spec_depth_for_chunk(7, 64) == 7 && spec_depth_for_chunk(7, 63) == 3);
    CHECK(spec_depth_for_chunk(9, 64) == 7 && spec_depth_for_chunk(0, 64) == 3 && spec_depth_for_chunk(3, 8) == 3);
    return 0;
}

int test_row_class_and_chunks() {
    int lo = 0, hi = 0;
    spec_row_class(16, 9, 16, 32, &lo, &hi);   // production: 4 streams x 4 rows
    CHECK(lo == 16 && hi == 32);
    spec_row_class(12, 9, 16, 32, &lo, &hi);   // 3 streams: tensor-core dense, FP32 MoE
    CHECK(lo == 9 && hi == 15);
    spec_row_class(8, 9, 16, 32, &lo, &hi);    // 2 streams: GEMV dense
    CHECK(lo == 2 && hi == 8);
    spec_row_class(12, 9, 2, 32, &lo, &hi);    // INK4060_MOE_M16_MIN_ROWS=2: the MoE has one class
    CHECK(lo == 9 && hi == 32);
    spec_row_class(16, 9, 33, 32, &lo, &hi);   // INK4060_MOE16=verify: no MoE cut inside 32 rows
    CHECK(lo == 9 && hi == 32);

    RowChunks c = spec_row_chunks(0, 16);
    CHECK(c.n == 0);
    c = spec_row_chunks(16, 16);
    CHECK(c.n == 1 && c.r0[0] == 0 && c.len[0] == 16);
    c = spec_row_chunks(17, 16);
    CHECK(c.n == 2 && c.len[0] == 9 && c.r0[1] == 9 && c.len[1] == 8);
    c = spec_row_chunks(32, 16);
    CHECK(c.n == 2 && c.len[0] == 16 && c.r0[1] == 16 && c.len[1] == 16);
    c = spec_row_chunks(33, 16);               // more than two chunks: not split
    CHECK(c.n == 1 && c.len[0] == 33);
    c = spec_row_chunks(20, 20);               // split off (diagnostic override)
    CHECK(c.n == 1 && c.len[0] == 20);
    return 0;
}

int test_hist() {
    DraftDepthHist h;
    h.add(3, 3);
    h.add(3, 1);
    h.add(7, 5);
    h.add(7, 9);     // accepted is cut to the draft count
    h.add(7, -1);    // and to 0
    h.add(8, 1);     // ignored
    h.add(-1, 0);    // ignored
    CHECK(h.rounds(3) == 2 && h.rounds(7) == 3 && h.rounds(8) == 0 && h.rounds(-1) == 0);
    CHECK(h.proposed(1) == 5 && h.tested(1) == 5 && h.accepted(1) == 4);
    CHECK(h.proposed(3) == 5 && h.tested(3) == 3 && h.accepted(3) == 3);
    CHECK(h.proposed(4) == 3 && h.tested(4) == 2 && h.accepted(4) == 2);
    CHECK(h.proposed(7) == 3 && h.tested(7) == 1 && h.accepted(7) == 1);
    CHECK(h.proposed(0) == 0 && h.tested(8) == 0 && h.accepted(0) == 0);
    DraftDepthHist g;
    g.add(3, 0);
    g.merge(h);
    CHECK(g.rounds(3) == 3 && g.accepted(1) == 4 && g.proposed(1) == 6);
    const std::string m = draft_depth_metrics(g);
    CHECK(m.find("ink4060_dspark_pos1_proposed_total 6\n") != std::string::npos);
    CHECK(m.find("ink4060_dspark_pos1_tested_total 6\n") != std::string::npos);
    CHECK(m.find("ink4060_dspark_pos1_accepted_total 4\n") != std::string::npos);
    CHECK(m.find("ink4060_dspark_pos7_accepted_total 1\n") != std::string::npos);
    CHECK(m.find("ink4060_dspark_rounds_drafts3_total 3\n") != std::string::npos);
    CHECK(m.find("ink4060_dspark_rounds_drafts7_total 3\n") != std::string::npos);
    int lines = 0;
    for (char ch : m) lines += (ch == '\n');
    CHECK(lines == 3 * kSpecMaxDrafts + kSpecMaxDrafts);
    return 0;
}

int test_estimator() {
    PosAcceptEst e;
    CHECK(near(e.pooled(), 0.85f) && near(e.q(1), 0.85f) && near(e.q(7), 0.85f));
    CHECK(e.q(0) == 0.0f && e.q(8) == 0.0f);
    e.update(7, 2, 1.0f);   // positions 1, 2 accepted, position 3 tested and rejected, 4..7 not tested
    CHECK(e.num[0] == 1.0f && e.den[0] == 1.0f && e.num[1] == 1.0f && e.den[1] == 1.0f);
    CHECK(e.num[2] == 0.0f && e.den[2] == 1.0f && e.den[3] == 0.0f && e.den[6] == 0.0f);
    const float pool = 5.4f / 7.0f;         // (3.4 + 2 accepted) / (4 + 3 tested)
    CHECK(near(e.pooled(), pool));
    CHECK(near(e.q(1), (1.0f + 4.0f * pool) / 5.0f));
    CHECK(near(e.q(3), (4.0f * pool) / 5.0f));
    CHECK(near(e.q(3, 2.0f), (2.0f * pool) / 3.0f));
    CHECK(near(e.q(4), pool));              // no data: the pooled estimate
    PosAcceptEst low;
    low.prior_num = 1.0f;
    CHECK(near(low.pooled(), 0.25f) && near(low.q(2), 0.25f));
    e.update(3, 3, 0.5f);   // all 3 accepted; all positions decay
    CHECK(near(e.num[0], 1.5f) && near(e.den[0], 1.5f) && near(e.num[2], 1.0f) && near(e.den[2], 1.5f));
    CHECK(e.den[3] == 0.0f);
    e.update(9, 12, 1.0f);  // cut to 7 drafts, 7 accepted
    CHECK(near(e.num[6], 1.0f) && near(e.den[6], 1.0f));
    e.update(-2, 5, 1.0f);  // no draft: nothing is tested
    CHECK(near(e.den[0], 2.5f));
    // a position that is not drafted any more goes back to the pooled estimate
    PosAcceptEst f;
    for (int i = 0; i < 20; ++i) f.update(7, 3);   // position 4 always rejected
    const float q4_low = f.q(4);
    CHECK(q4_low < 0.25f);
    for (int i = 0; i < 60; ++i) f.update(3, 3);   // only 3 drafts from now on
    CHECK(f.q(4) > 0.9f && f.q(4) > q4_low);
    return 0;
}

int test_cost_model() {
    const SpecCostModel d;
    SpecCostModel m = parse_spec_cost(nullptr);
    CHECK(m.base_ms == d.base_ms && m.moe_slow == d.moe_slow);
    m = parse_spec_cost("50,0.1,30,0.5,0.3,0.02,4,1.2,1.5,99");
    CHECK(m.base_ms == 50.0f && m.ctx_ms_per_k == 0.1f && m.moe_ms == 30.0f && m.row_ms == 0.5f);
    CHECK(m.markov_ms == 0.3f && m.tile2_ms_per_k == 0.02f && m.gemv_ms == 4.0f && m.moe_slow == 1.2f && m.deep_ms == 1.5f);
    m = parse_spec_cost("55,,x,-1,0.4z,0.03,inf,nan");   // empty, text, negative, trailing text, inf and nan keep the default
    CHECK(m.base_ms == 55.0f && m.ctx_ms_per_k == d.ctx_ms_per_k && m.moe_ms == d.moe_ms && m.row_ms == d.row_ms);
    CHECK(m.markov_ms == d.markov_ms && m.tile2_ms_per_k == 0.03f && m.gemv_ms == d.gemv_ms && m.moe_slow == d.moe_slow);
    CHECK(m.deep_ms == d.deep_ms);
    m = parse_spec_cost("");
    CHECK(m.base_ms == d.base_ms);

    CHECK(spec_moe_union(0) == 0.0f && near(spec_moe_union(16), 1.0f) && near(spec_moe_union(32), 1.323f));
    CHECK(near(spec_moe_union(-3), 0.0f) && near(spec_moe_union(40), 1.323f));
    CHECK(near(spec_moe_union(1), 0.147f) && near(spec_moe_union(6), 0.577f) && near(spec_moe_union(18), 1.052f));
    for (int r = 1; r <= 32; ++r) CHECK(spec_moe_union(r) > spec_moe_union(r - 1));

    // anchors of the integration build (source text, graph rounds): 4 x 1.2K 61.37 / 71.74 / 78.07 / 82.00 / 85.0 ms
    // at 16 / 20 / 24 / 28 / 32 rows; 4 x 72K 69.0 ms at 16 rows and 95.5 ms at 32 rows
    const int d3[4] = {3, 3, 3, 3}, d7[4] = {7, 7, 7, 7}, d4[4] = {4, 4, 4, 4}, d2[4] = {2, 2, 2, 2}, d1[4] = {1, 1, 1, 1};
    const int d5[4] = {5, 5, 5, 5}, d6[4] = {6, 6, 6, 6};
    const float c1[4] = {1.2f, 1.2f, 1.2f, 1.2f}, c72[4] = {72.0f, 72.0f, 72.0f, 72.0f};
    CHECK(near(spec_round_ms(d, 4, d3, c1), 61.37f, 0.15f));
    CHECK(near(spec_round_ms(d, 4, d3, c72), 69.0f, 0.15f));
    CHECK(near(spec_round_ms(d, 4, d7, c72), 95.5f, 0.5f));
    CHECK(near(spec_round_ms(d, 4, d7, c1), 85.0f, 0.5f));
    CHECK(near(spec_round_ms(d, 4, d4, c1), 71.74f, 1.5f));      // 5 rows for each stream: the step above 16 rows
    CHECK(near(spec_round_ms(d, 4, d5, c1), 78.07f, 1.0f));
    CHECK(near(spec_round_ms(d, 4, d6, c1), 82.0f, 1.0f));
    // 5 rows have no 2-tile attention term, 6 rows have it: 0.0105 ms for each stream and 1000 context tokens
    CHECK(near(spec_round_ms(d, 4, d5, c72) - spec_round_ms(d, 4, d5, c1) - (spec_round_ms(d, 4, d4, c72) - spec_round_ms(d, 4, d4, c1)),
               4.0f * 70.8f * d.tile2_ms_per_k, 0.01f));
    // 12 rows: FP32 MoE below 16 rows by default (measured 74.63), tensor-core MoE with the threshold at 2 (55.71)
    CHECK(near(spec_round_ms(d, 4, d2, c1), 74.63f, 1.5f));
    SpecCostModel x7 = d;
    x7.moe_tc_min_rows = 2;
    CHECK(near(spec_round_ms(x7, 4, d2, c1), 55.71f, 1.5f));
    CHECK(near(spec_round_ms(x7, 4, d1, c1), 52.06f, 0.2f));    // 8 rows: slower dense path (measured 52.06, m16 MoE)
    CHECK(spec_round_ms(d, 4, d1, c1) > spec_round_ms(x7, 4, d1, c1) + 10.0f);   // FP32 MoE below 16 rows

    const float q[7] = {0.5f, 0.5f, 2.0f, -1.0f, 1.0f, 1.0f, 1.0f};   // values outside 0..1 are cut
    CHECK(near(spec_expected_tokens(q, 0), 1.0f) && near(spec_expected_tokens(q, 1), 1.5f));
    CHECK(near(spec_expected_tokens(q, 3), 2.0f) && near(spec_expected_tokens(q, 7), 2.0f));
    return 0;
}

SpecAllocIn alloc_in(int n, int cap, float q, float ctx) {
    SpecAllocIn in;
    in.num_streams = n;
    in.max_drafts = cap;
    for (int s = 0; s < kSpecMaxStreams; ++s) {
        for (int k = 0; k < kSpecMaxDrafts; ++k) in.q[s][k] = q;
        in.ctx_k[s] = ctx;
    }
    return in;
}

int test_allocator() {
    const SpecCostModel cost;
    int d[4] = {};
    // high acceptance: every stream takes the full depth
    SpecAllocIn in = alloc_in(4, 7, 0.96f, 72.0f);
    float r = spec_allocate(cost, in, d);
    CHECK(d[0] == 7 && d[1] == 7 && d[2] == 7 && d[3] == 7 && r > 0.0f);
    const int d7[4] = {7, 7, 7, 7};
    CHECK(near(r, 4.0f * spec_expected_tokens(in.q[0], 7) / spec_round_ms(cost, 4, d7, in.ctx_k), 1e-5f));
    // one stream with low acceptance gives its rows away
    for (int k = 0; k < 7; ++k) in.q[3][k] = 0.3f;
    spec_allocate(cost, in, d);
    CHECK(d[0] == 7 && d[1] == 7 && d[2] == 7 && d[3] < 4 && d[3] >= 1);
    // the result is the best shape of the full search
    {
        float best = -1.0f;
        int t[4];
        for (t[0] = 1; t[0] <= 7; ++t[0])
            for (t[1] = 1; t[1] <= 7; ++t[1])
                for (t[2] = 1; t[2] <= 7; ++t[2])
                    for (t[3] = 1; t[3] <= 7; ++t[3]) {
                        float tok = 0.0f;
                        for (int s = 0; s < 4; ++s) tok += spec_expected_tokens(in.q[s], t[s]);
                        best = std::max(best, tok / spec_round_ms(cost, 4, t, in.ctx_k));
                    }
        CHECK(near(spec_allocate(cost, in, d), best, 1e-6f));
    }
    // 6 rows at a long context pay the 2-tile attention: with an acceptance that falls after position 4 the
    // stream stops at 4 drafts (5 rows)
    in = alloc_in(4, 7, 0.95f, 72.0f);
    for (int s = 0; s < 4; ++s) {
        for (int k = 4; k < 7; ++k) in.q[s][k] = 0.5f;
    }
    spec_allocate(cost, in, d);
    CHECK(d[0] == 4 && d[1] == 4 && d[2] == 4 && d[3] == 4);
    // the depth in force is the limit
    in = alloc_in(4, 5, 0.96f, 1.2f);
    spec_allocate(cost, in, d);
    CHECK(d[0] == 5 && d[3] == 5);
    in.max_drafts = 99;   // cut to 7
    spec_allocate(cost, in, d);
    CHECK(d[0] == 7);
    // row class limits: low acceptance wants few rows, the class of the 16-row round keeps 16 or more
    // (with the tensor-core MoE for all rows; with the default threshold the FP32 MoE below 16 rows costs more)
    in = alloc_in(4, 7, 0.2f, 1.2f);
    SpecCostModel x7 = cost;
    x7.moe_tc_min_rows = 2;
    spec_allocate(x7, in, d);
    const int free_rows = d[0] + d[1] + d[2] + d[3] + 4;
    in.min_rows = 16;
    r = spec_allocate(x7, in, d);
    CHECK(d[0] + d[1] + d[2] + d[3] + 4 == 16 && r > 0.0f && free_rows < 16 && free_rows >= 9);
    in.min_rows = 2;
    spec_allocate(cost, in, d);
    CHECK(d[0] + d[1] + d[2] + d[3] + 4 == 16);
    // 3 streams in the class of the 12-row round (9..15 rows)
    in = alloc_in(3, 7, 0.96f, 1.2f);
    in.min_rows = 9;
    in.max_rows = 15;
    spec_allocate(cost, in, d);
    CHECK(d[0] + d[1] + d[2] + 3 == 15);
    // no shape in the row range: the default shape, negative rate
    in = alloc_in(2, 7, 0.9f, 1.2f);
    in.min_rows = 30;
    r = spec_allocate(cost, in, d);
    CHECK(r < 0.0f && d[0] == 3 && d[1] == 3);
    // default shape out of range, others in range
    in = alloc_in(2, 7, 0.9f, 1.2f);
    in.min_rows = 2;
    in.max_rows = 6;
    r = spec_allocate(cost, in, d);
    CHECK(r > 0.0f && d[0] + d[1] + 2 <= 6);
    // one stream; a stream count outside 1..4 is cut
    in = alloc_in(1, 7, 0.96f, 1.2f);
    r = spec_allocate(cost, in, d);
    CHECK(r > 0.0f && d[0] >= 1 && d[0] <= 7);
    in.num_streams = 0;
    d[0] = 0;
    spec_allocate(cost, in, d);
    CHECK(d[0] >= 1);
    in = alloc_in(9, 2, 0.9f, 1.2f);   // 4 streams, cap 2 < default 3
    d[3] = 0;
    spec_allocate(cost, in, d);
    CHECK(d[3] >= 1 && d[3] <= 2);

    // the last shape stays while the best shape is not better by keep_gain
    in = alloc_in(4, 7, 0.96f, 72.0f);
    spec_allocate(cost, in, d);
    CHECK(d[0] == 7);
    const int near_best[4] = {7, 7, 7, 6};
    std::memcpy(in.prev, near_best, sizeof(near_best));
    in.keep_gain = 0.05f;
    r = spec_allocate(cost, in, d);
    CHECK(d[3] == 6 && near(r, (3.0f * spec_expected_tokens(in.q[0], 7) + spec_expected_tokens(in.q[0], 6)) /
                                   spec_round_ms(cost, 4, near_best, in.ctx_k), 1e-5f));
    in.keep_gain = 0.0f;
    spec_allocate(cost, in, d);
    CHECK(d[3] == 7);
    const int far[4] = {1, 1, 1, 1};   // much worse: replaced
    std::memcpy(in.prev, far, sizeof(far));
    in.keep_gain = 0.02f;
    spec_allocate(cost, in, d);
    CHECK(d[0] == 7 && d[3] == 7);
    const int bad[4] = {7, 7, 7, 9};   // not a shape of this depth: ignored
    std::memcpy(in.prev, bad, sizeof(bad));
    spec_allocate(cost, in, d);
    CHECK(d[3] == 7);
    const int out_of_class[4] = {7, 7, 7, 6};   // last shape outside the row range: ignored
    std::memcpy(in.prev, out_of_class, sizeof(out_of_class));
    in.max_rows = 20;
    in.keep_gain = 10.0f;
    spec_allocate(cost, in, d);
    CHECK(d[0] + d[1] + d[2] + d[3] + 4 <= 20);
    return 0;
}

int test_plan_round() {
    SpecRoundCfg c = spec_round_cfg(nullptr, nullptr, nullptr, 16);
    CHECK(c.alloc && !c.class_free && c.moe_tc_min_rows == 16 && c.cost.moe_tc_min_rows == 16 && c.depth == 3);
    CHECK(c.cost.base_ms == SpecCostModel().base_ms);
    c = spec_round_cfg("0", "free", "50", 2);
    CHECK(!c.alloc && c.class_free && c.cost.base_ms == 50.0f && c.cost.moe_tc_min_rows == 2);
    c = spec_round_cfg("1", "keep", "", 16);
    CHECK(c.alloc && !c.class_free);

    PosAcceptEst hi, lo;
    for (int i = 0; i < 30; ++i) {
        hi.update(7, 7);
        lo.update(7, 0);
    }
    const PosAcceptEst* est[4] = {&hi, &hi, &hi, &lo};
    const int pos0[4] = {72000, 72000, 72000, 72000};
    c = spec_round_cfg(nullptr, nullptr, nullptr, 16);
    c.depth = 7;
    int ns[4] = {0, 0, 0, 0};
    spec_plan_round(c, 4, est, pos0, ns);
    CHECK(ns[0] == 7 && ns[1] == 7 && ns[2] == 7 && ns[3] == 1);   // 28 rows: in the class of the 16-row round
    // the last shape is passed on: a stream with a slightly lower estimate keeps its draft count
    int ns2[4] = {7, 7, 7, 2};
    spec_plan_round(c, 4, est, pos0, ns2);
    CHECK(ns2[3] == 2);
    // allocator off: the full depth for every stream (cut to 7), inside the row class of the round
    c.alloc = false;
    c.depth = 9;
    spec_plan_round(c, 4, est, pos0, ns);
    CHECK(ns[0] == 7 && ns[3] == 7);
    // fixed count (allocator off), class kept: cut to the row class of the round
    int n3[3] = {0, 0, 0};
    spec_plan_round(c, 3, est, pos0, n3);       // 3 streams: 9..15 rows -> 4 drafts
    CHECK(n3[0] == 4 && n3[1] == 4 && n3[2] == 4);
    int nf[2] = {0, 0};
    spec_plan_round(c, 2, est, pos0, nf);       // 2 streams: 2..8 rows -> 3 drafts
    CHECK(nf[0] == 3 && nf[1] == 3);
    // allocator on, class kept: the depth is for 4-stream rounds only; 2 and 3 streams keep the 3 drafts of
    // today, and a last shape is not kept
    c.alloc = true;
    int n3a[3] = {7, 1, 5};
    spec_plan_round(c, 3, est, pos0, n3a);
    CHECK(n3a[0] == 3 && n3a[1] == 3 && n3a[2] == 3);
    c.depth = 2;                                // a depth below the default is the limit
    spec_plan_round(c, 3, est, pos0, n3a);
    CHECK(n3a[0] == 2 && n3a[2] == 2);
    c.alloc = false;
    c.depth = 9;
    c.class_free = true;
    spec_plan_round(c, 3, est, pos0, n3);
    CHECK(n3[0] == 7 && n3[2] == 7);
    c.depth = 5;
    spec_plan_round(c, 2, est, pos0, nf);
    CHECK(nf[0] == 5 && nf[1] == 5);
    // 2 streams: the class of the 8-row round keeps 8 rows or fewer; free: up to 16 rows
    c = spec_round_cfg(nullptr, nullptr, nullptr, 16);
    c.depth = 7;
    int n2[2] = {0, 0};
    spec_plan_round(c, 2, est, pos0, n2);
    CHECK(n2[0] == 3 && n2[1] == 3);
    c.class_free = true;
    n2[0] = n2[1] = 0;
    spec_plan_round(c, 2, est, pos0, n2);
    CHECK(n2[0] == 7 && n2[1] == 7);
    return 0;
}

InklingConfig full_cfg() {
    InklingConfig c;   // defaults of core/config.hpp are the full model
    c.num_local_visits = 40;
    return c;
}

int test_scratch() {
    CHECK(spec_align_256(0) == 0 && spec_align_256(1) == 256 && spec_align_256(256) == 256 && spec_align_256(257) == 512);
    CHECK(runner_verify_total_rows(3) == 16 && runner_verify_total_rows(2) == 16 && runner_verify_total_rows(7) == 32);
    CHECK(dspark_markov_rows(3) == 12 && dspark_markov_rows(1) == 7 && dspark_markov_rows(7) == 28);
    const InklingConfig cfg = full_cfg();
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    const size_t V = static_cast<size_t>(cfg.unpadded_vocab_size);
    const size_t C = static_cast<size_t>(cfg.mtp.hidden_size);
    const size_t R = static_cast<size_t>(cfg.mtp.markov_rank);
    // default depth and no DSpark: nothing
    CHECK(runner_spec_extra_bytes(cfg, 1024, true, 3) == 0 && runner_spec_extra_bytes(cfg, 1024, false, 7) == 0);
    CHECK(dspark_spec_extra_bytes(cfg, 1024, 3) == 0 && spec_depth_extra_bytes(cfg, 1024, false, 7) == 0);
    CHECK(spec_depth_extra_bytes(cfg, 1024, true, 3) == 0);
    CHECK(spec_depth_extra_bytes(cfg, 63, true, 7) == 0 && spec_depth_extra_bytes(cfg, 64, true, 7) > 0);
    // chunk 1024: the logits phase is inside the phase union, so the runner adds the SWA backups and the top-1 only
    CHECK(runner_phase_union_abc(cfg, 1024) > spec_align_256(V * 4) + spec_align_256(32 * V * 4));
    const size_t swa = [&](int rows) { return spec_align_256(40ULL * rows * KVH * 208ULL); }(8) -
                       [&](int rows) { return spec_align_256(40ULL * rows * KVH * 208ULL); }(4);
    CHECK(runner_spec_extra_bytes(cfg, 1024, true, 7) == 3 * swa + 2 * (spec_align_256(32 * 4) - spec_align_256(16 * 4)));
    // a small chunk: the logits of 32 rows are the largest phase, the union grows
    const size_t abc8 = runner_phase_union_abc(cfg, 8);
    const size_t lg16 = spec_align_256(V * 4) + spec_align_256(16 * V * 4), lg32 = spec_align_256(V * 4) + spec_align_256(32 * V * 4);
    CHECK(abc8 < lg16);
    CHECK(runner_spec_extra_bytes(cfg, 8, true, 7) == 3 * swa + 2 * (spec_align_256(32 * 4) - spec_align_256(16 * 4)) + (lg32 - lg16));
    // drafter: Markov head buffers from 12 to 4 x drafts rows
    for (int drafts = 4; drafts <= 7; ++drafts) {
        const size_t n1 = static_cast<size_t>(4 * drafts), n0 = 12;
        const size_t want = (spec_align_256(n1 * V * 4) - spec_align_256(n0 * V * 4)) +
                            (spec_align_256(n1 * 2 * C * 2) - spec_align_256(n0 * 2 * C * 2)) +
                            (spec_align_256(n1 * 3 * R * 4) - spec_align_256(n0 * 3 * R * 4));
        CHECK(dspark_spec_extra_bytes(cfg, 1024, drafts) == want);
        CHECK(spec_depth_extra_bytes(cfg, 1024, true, drafts) == want + runner_spec_extra_bytes(cfg, 1024, true, drafts));
    }
    CHECK(dspark_ingest_phase_bytes(cfg, 1024) == 2 * spec_align_256(1024ULL * 8 * 128 * 2));
    CHECK(dspark_ingest_phase_bytes(cfg, 1) == dspark_ingest_phase_bytes(cfg, 8));   // the drafter keeps 8 rows or more
    // an ingest phase larger than the draft phase hides the growth (huge chunk)
    CHECK(dspark_ingest_phase_bytes(cfg, 1 << 20) > dspark_draft_phase_bytes(cfg, 7));
    CHECK(dspark_spec_extra_bytes(cfg, 1 << 20, 7) == 0);
    // INK4060_SPEC_SMALL: runner rows and Markov head rows are sized apart. "1" = runner depth 4, Markov depth 3
    // (0.19 MiB); "16" = runner depth 7, Markov depth 4 (3.86 MiB); equal counts give spec_depth_extra_bytes.
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 3, 3) == 0 && spec_depth_extra_bytes2(cfg, 1024, false, 7, 4) == 0);
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 4, 3) == runner_spec_extra_bytes(cfg, 1024, true, 4));
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 4, 3) == 3 * (spec_align_256(40ULL * 5 * KVH * 208ULL) - spec_align_256(40ULL * 4 * KVH * 208ULL)) +
                                                               2 * (spec_align_256(20 * 4) - spec_align_256(16 * 4)));
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 7, 4) == runner_spec_extra_bytes(cfg, 1024, true, 7) + dspark_spec_extra_bytes(cfg, 1024, 4));
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 7, 4) < spec_depth_extra_bytes(cfg, 1024, true, 7) / 3);
    CHECK(spec_depth_extra_bytes2(cfg, 1024, true, 5, 5) == spec_depth_extra_bytes(cfg, 1024, true, 5));
    CHECK(spec_depth_extra_bytes2(cfg, 63, true, 7, 4) == 0);
    std::printf("  INK4060_SPEC_SMALL scratch at chunk 1024: mode 1 = %zu B, mode 16 = %zu B\n",
                spec_depth_extra_bytes2(cfg, 1024, true, 4, 3), spec_depth_extra_bytes2(cfg, 1024, true, 7, 4));
    return 0;
}

// ---- Offline replay ----
struct Run {
    float ctx_k = 0.0f;
    std::vector<std::vector<int>> acc;   // [stream][round]: accepted drafts of a recorded round with 7 drafts
};

bool load_runs(const char* path, std::map<std::string, Run>* runs, std::vector<std::string>* order) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        std::string name, seq;
        float ctx = 0.0f;
        int stream = 0;
        if (!(is >> name >> ctx >> stream >> seq)) return false;
        if (!runs->count(name)) order->push_back(name);
        Run& r = (*runs)[name];
        r.ctx_k = ctx;
        std::vector<int> a;
        std::istringstream ss(seq);
        std::string item;
        while (std::getline(ss, item, ',')) a.push_back(std::atoi(item.c_str()));
        r.acc.push_back(a);
    }
    return !runs->empty();
}

struct ReplayOut {
    double tok = 0.0, ms = 0.0, rows = 0.0;
    int rounds = 0, shapes = 0;
    DraftDepthHist hist;
};

// One fused round takes round i of each stream. A recorded round with `a` accepted drafts gives min(a, d)
// accepted drafts when the stream has d drafts (a draft does not depend on the draft count of its round).
// fixed > 0: all streams have `fixed` drafts; fixed == 0: spec_allocate with the estimator of the engine.
ReplayOut replay(const Run& run, int n, int fixed, bool class_free, const SpecCostModel& cost) {
    ReplayOut o;
    size_t rounds = run.acc[0].size();
    for (int s = 1; s < n; ++s) rounds = std::min(rounds, run.acc[static_cast<size_t>(s)].size());
    SpecRoundCfg cfg;
    cfg.depth = kSpecMaxDrafts;
    cfg.class_free = class_free;
    cfg.moe_tc_min_rows = cost.moe_tc_min_rows;
    cfg.cost = cost;
    cfg.fair = parse_spec_fair(std::getenv("INK4060_SPEC_FAIR"));   // unset: the defaults of the engine
    PosAcceptEst est[kSpecMaxStreams];
    const PosAcceptEst* estp[kSpecMaxStreams] = {&est[0], &est[1], &est[2], &est[3]};
    int d[kSpecMaxStreams] = {}, last[kSpecMaxStreams] = {-1, -1, -1, -1}, pos0[kSpecMaxStreams];
    float ctx[kSpecMaxStreams];
    for (int s = 0; s < kSpecMaxStreams; ++s) {
        pos0[s] = static_cast<int>(run.ctx_k * 1000.0f);
        ctx[s] = 1e-3f * static_cast<float>(pos0[s]);
    }
    SpecModeState mode;
    for (size_t i = 0; i < rounds; ++i) {
        if (fixed == 0) {
            spec_plan_round(cfg, n, estp, pos0, d);   // the code of DSparkDrafter::speculative_step_multi
        } else if (fixed < 0) {                       // bounded depth rule (the default of the engine)
            float t3[kSpecMaxStreams], td[kSpecMaxStreams];
            int rr[kSpecMaxStreams];
            for (int s = 0; s < n; ++s) {
                t3[s] = spec_est_tokens(est[s], kSpecDefaultDrafts);
                td[s] = spec_est_tokens(est[s], cfg.depth);
                rr[s] = est[s].rounds;
            }
            spec_plan_bounded(cfg, n, t3, td, rr, pos0, &mode, d);
        } else {
            std::fill(d, d + n, fixed);
        }
        if (std::memcmp(d, last, sizeof(d)) != 0) ++o.shapes;
        std::memcpy(last, d, sizeof(d));
        for (int s = 0; s < n; ++s) {
            const int a = std::min(run.acc[static_cast<size_t>(s)][i], d[s]);
            o.tok += a + 1;
            o.rows += d[s] + 1;
            o.hist.add(d[s], a);
            est[s].update(d[s], a);
        }
        o.ms += spec_round_ms(cost, n, d, ctx);
        ++o.rounds;
    }
    return o;
}

int run_replay(const char* path) {
    std::map<std::string, Run> runs;
    std::vector<std::string> order;
    if (!load_runs(path, &runs, &order)) {
        std::fprintf(stderr, "cannot read %s\n", path);
        return 1;
    }
    // Synthetic runs: each draft position is accepted with the same probability (fixed pseudo-random sequence),
    // 4 streams at 72K. They show the low-acceptance side that the recorded texts do not have.
    for (const float q : {0.5f, 0.7f, 0.9f}) {
        char name[32];
        std::snprintf(name, sizeof(name), "synthetic-q%.2f", q);
        Run r;
        r.ctx_k = 72.0f;
        uint32_t x = 12345u;
        for (int s = 0; s < 4; ++s) {
            std::vector<int> a;
            for (int i = 0; i < 400; ++i) {
                int acc = 0;
                while (acc < kSpecMaxDrafts) {
                    x = x * 1664525u + 1013904223u;
                    if (static_cast<float>(x >> 8) * (1.0f / 16777216.0f) >= q) break;
                    ++acc;
                }
                a.push_back(acc);
            }
            r.acc.push_back(a);
        }
        runs[name] = r;
        order.push_back(name);
    }
    const SpecCostModel def;
    for (const std::string& name : order) {
        const Run& run = runs[name];
        for (int n = 4; n >= 2; --n) {
            if (static_cast<int>(run.acc.size()) < n) continue;
            for (int x7 = 0; x7 < 2; ++x7) {
                SpecCostModel cost = def;
                if (x7) cost.moe_tc_min_rows = 2;
                int lo = 0, hi = 0;
                spec_row_class(4 * n, 9, cost.moe_tc_min_rows, kSpecMaxRows, &lo, &hi);
                std::printf("== %s, %d streams, context %.1fK, MoE tensor-core from %d rows; row class of the %d-row round: %d..%d rows\n",
                            name.c_str(), n, run.ctx_k, cost.moe_tc_min_rows, 4 * n, lo, hi);
                std::printf("   %-22s %7s %9s %9s %8s %8s %7s\n", "policy", "rounds", "tok/round", "rows/rnd", "ms/round", "tok/s", "shapes");
                double fixed3 = 0.0, best_fixed_in_class = 0.0, alloc_keep = 0.0;
                auto line = [&](const char* label, const ReplayOut& o) {
                    const double tps = 1000.0 * o.tok / o.ms;
                    std::printf("   %-22s %7d %9.3f %9.2f %8.2f %8.1f %7d  (%+.1f %% against 3 drafts)\n", label, o.rounds,
                                o.tok / o.rounds, o.rows / o.rounds, o.ms / o.rounds, tps, o.shapes,
                                fixed3 > 0.0 ? 100.0 * (tps / fixed3 - 1.0) : 0.0);
                    return tps;
                };
                for (int d = 3; d <= kSpecMaxDrafts; ++d) {
                    char label[32];
                    std::snprintf(label, sizeof(label), "fixed %d drafts", d);
                    const double tps = line(label, replay(run, n, d, true, cost));
                    if (d == 3) fixed3 = tps;
                    if (n * (d + 1) >= lo && n * (d + 1) <= hi) best_fixed_in_class = std::max(best_fixed_in_class, tps);
                }
                const ReplayOut keep = replay(run, n, 0, false, cost);
                alloc_keep = line("allocator, class kept", keep);
                const ReplayOut bounded = replay(run, n, -1, false, cost);
                const double bounded_tps = line("bounded depth rule", bounded);
                // The bounded rule has 2 shapes for 4 streams and 1 for fewer. It must not lose against 3 drafts
                // (2 % for the noise of its estimate), and its shape must not flap.
                CHECK(bounded_tps >= 0.98 * fixed3 && bounded.shapes <= 1 + (n == kSpecMaxStreams ? 12 : 0));
                if (n < kSpecMaxStreams) CHECK(bounded.shapes == 1 && std::fabs(bounded_tps - fixed3) < 1e-6 * fixed3);
                line("allocator, class free", replay(run, n, 0, true, cost));
                std::printf("   allocator (class kept), position k: proposed / tested / accepted:");
                for (int k = 1; k <= kSpecMaxDrafts; ++k) {
                    std::printf(" %d: %llu/%llu/%llu", k, static_cast<unsigned long long>(keep.hist.proposed(k)),
                                static_cast<unsigned long long>(keep.hist.tested(k)),
                                static_cast<unsigned long long>(keep.hist.accepted(k)));
                }
                std::printf("\n");
                // The allocator learns the acceptance from the rounds (36 to 400 rounds here): it must stay near the
                // best fixed draft count of its row class, which is known only after the run.
                // Fewer than 4 streams with the class kept: the planner keeps the 3 drafts of today (the model is not
                // used there: its gain for 3 streams was not found in the full-model runs).
                if (n == kSpecMaxStreams) CHECK(alloc_keep >= 0.95 * best_fixed_in_class);
                else CHECK(keep.shapes == 1 && std::fabs(alloc_keep - fixed3) < 1e-6 * fixed3);
            }
        }
    }
    return 0;
}

// ---- node-spech: replay of the bounded depth rule on HTTP acceptance sequences (tests/data/spec_http_seq.txt) ----
// Facts: the accepted drafts 0..3 of each stream-round of a run with 3 drafts and the measured round times of the
// run. Model: a deep round keeps the recorded result when one of the first 3 drafts was rejected; when all 3 were
// accepted the chain goes on with the acceptance of the stream in the 13 rounds around the round (expected value).
// The rounds of a stream are used in recorded order. A stream ends when it has the tokens of its recorded run, so
// the total is tokens / time to the end of the last stream (the "decode tok/s" of the HTTP A/B).
struct HttpRun {
    std::string name;
    float ctx_k = 0.0f, ms4 = 0.0f, ms3 = 0.0f, ms2 = 0.0f, ms1 = 0.0f;
    std::vector<std::vector<int>> acc;
};
struct HttpOut {
    double tps = 0.0, stream_tps[4] = {};
    int rounds4 = 0, deep = 0;
    uint64_t switches = 0;
};
HttpOut replay_http(const HttpRun& run, int mode /* 0 off, 1 fixed depth, 2 bounded rule */, const SpecRoundCfg& cfg) {
    const int n = static_cast<int>(run.acc.size());
    HttpOut o;
    std::vector<double> need(n, 0.0), got(n, 0.0), done(n, -1.0);
    std::vector<size_t> idx(n, 0);
    for (int s = 0; s < n; ++s) {
        for (int a : run.acc[s]) need[s] += a + 1;
    }
    PosAcceptEst est[4];
    SpecModeState st;
    int d3[4] = {3, 3, 3, 3}, dd[4] = {cfg.depth, cfg.depth, cfg.depth, cfg.depth};
    const float ck[4] = {run.ctx_k, run.ctx_k, run.ctx_k, run.ctx_k};
    const int pos0[4] = {static_cast<int>(run.ctx_k * 1000.0f), static_cast<int>(run.ctx_k * 1000.0f),
                         static_cast<int>(run.ctx_k * 1000.0f), static_cast<int>(run.ctx_k * 1000.0f)};
    const double deep_ms = run.ms4 * spec_round_ms(cfg.cost, 4, dd, ck) / spec_round_ms(cfg.cost, 4, d3, ck);
    auto local_q = [&](int s, size_t i) {
        const size_t lo = i >= 6 ? i - 6 : 0, hi = std::min(run.acc[s].size(), i + 7);
        double a = 0.0, t = 0.0;
        for (size_t k = lo; k < hi; ++k) {
            a += std::min(run.acc[s][k], 3);
            t += std::min(run.acc[s][k] + 1, 3);
        }
        return t > 0.0 ? a / t : 0.0;
    };
    double t = 0.0;
    for (;;) {
        int act[4], w = 0;
        for (int s = 0; s < n; ++s) {
            if (got[s] < need[s] - 1e-9 && idx[s] < run.acc[s].size()) act[w++] = s;
        }
        if (w == 0) break;
        bool deep = false;
        if (w == 4) {
            ++o.rounds4;
            if (mode == 1) deep = true;
            if (mode == 2) {
                float t3[4], td[4];
                int rr[4], ns[4];
                for (int s = 0; s < 4; ++s) {
                    t3[s] = spec_est_tokens(est[s], 3);
                    td[s] = spec_est_tokens(est[s], cfg.depth);
                    rr[s] = est[s].rounds;
                }
                deep = spec_plan_bounded(cfg, 4, t3, td, rr, pos0, &st, ns);
            }
            t += deep ? deep_ms : run.ms4;
            o.deep += deep;
        } else {
            t += w == 3 ? run.ms3 : (w == 2 ? run.ms2 : run.ms1);
        }
        for (int k = 0; k < w; ++k) {
            const int s = act[k];
            const int a = run.acc[s][idx[s]];
            double acc = a;
            if (deep && a == 3) {
                double chain = 1.0;
                const double q = std::min(0.999, local_q(s, idx[s]));
                for (int d = 4; d <= cfg.depth; ++d) {
                    chain *= q;
                    acc += chain;
                }
            }
            est[s].update(deep ? cfg.depth : 3, static_cast<int>(acc + 0.5));
            got[s] += acc + 1.0;
            ++idx[s];
            if (done[s] < 0.0 && (got[s] >= need[s] - 1e-9 || idx[s] >= run.acc[s].size())) done[s] = t;
        }
    }
    double tot = 0.0;
    for (int s = 0; s < n; ++s) {
        tot += need[s];
        o.stream_tps[s] = need[s] / done[s] * 1000.0;
    }
    o.tps = tot / t * 1000.0;
    o.switches = st.switches;
    return o;
}

int run_replay_http(const char* path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 2;
    }
    std::vector<HttpRun> runs;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "run") {
            HttpRun r;
            ls >> r.name >> r.ctx_k >> r.ms4 >> r.ms3 >> r.ms2 >> r.ms1;
            runs.push_back(r);
        } else if (tag == "s" && !runs.empty()) {
            int idx = 0;
            std::string digits;
            ls >> idx >> digits;
            std::vector<int> a;
            for (char ch : digits) a.push_back(ch - '0');
            runs.back().acc.push_back(a);
        }
    }
    CHECK(runs.size() >= 7);
    SpecRoundCfg cfg = spec_round_cfg(nullptr, nullptr, nullptr, 16, nullptr, std::getenv("INK4060_SPEC_FAIR"));
    cfg.depth = 7;
    std::printf("HTTP replay, depth 7, tok/s of all streams (change against 3 drafts), worst stream, deep rounds\n");
    double sum_off = 0.0, sum_rule = 0.0;
    for (const HttpRun& r : runs) {
        CHECK(r.acc.size() == 4);
        const HttpOut off = replay_http(r, 0, cfg), fixed = replay_http(r, 1, cfg), rule = replay_http(r, 2, cfg);
        auto worst = [&](const HttpOut& x) {
            double w = 1e9;
            for (int s = 0; s < 4; ++s) w = std::min(w, x.stream_tps[s] / off.stream_tps[s] - 1.0);
            return 100.0 * w;
        };
        std::printf("  %-10s 3 drafts %6.1f | fixed 7: %6.1f (%+5.1f %%), worst stream %+5.1f %% | bounded rule: %6.1f (%+5.1f %%), "
                    "worst stream %+5.1f %%, deep %d of %d rounds, %llu changes of shape\n",
                    r.name.c_str(), off.tps, fixed.tps, 100.0 * (fixed.tps / off.tps - 1.0), worst(fixed), rule.tps,
                    100.0 * (rule.tps / off.tps - 1.0), worst(rule), rule.deep, rule.rounds4,
                    static_cast<unsigned long long>(rule.switches));
        // On this text (acceptance about 0.76 for each position) a fixed depth of 7 is a loss in every run; the
        // bounded rule must not lose: all streams within 1 %, each stream within 2 %, few changes of shape.
        if (!std::getenv("INK4060_REPLAY_NOCHECK")) {
            CHECK(fixed.tps < off.tps);
            CHECK(rule.tps >= 0.99 * off.tps && worst(rule) >= -2.0);
            CHECK(rule.switches <= 12);
        }
        sum_off += off.tps;
        sum_rule += rule.tps;
    }
    CHECK(sum_rule >= 0.995 * sum_off);
    return 0;
}

// ---- node-spech: prompt lookup with the longest match, shadow score ----
int test_lookup() {
    int32_t out[7] = {};
    int m = -1;
    // too short, no match, bad arguments
    CHECK(lookup_propose({1, 2, 3}, 3, out, 4, 100, &m) == 0 && m == 0);
    CHECK(lookup_propose({1, 2, 3, 4, 5, 6, 7, 8}, 3, out, 2, 100, &m) == 0 && m == 0);
    CHECK(lookup_propose({1, 2, 1, 2}, 0, out, 1) == 0 && lookup_propose({1, 2, 1, 2}, 3, out, 0) == 0);
    // the longest match wins over the most recent one: ...A B C D x ... B C D y ... [A B C D] -> x
    const std::vector<int32_t> h = {9, 1, 2, 3, 4, 50, 51, 52, 8, 2, 3, 4, 60, 61, 7, 1, 2, 3, 4};
    CHECK(lookup_propose(h, 3, out, 4, 100, &m) == 3 && m == 4 && out[0] == 50 && out[1] == 51 && out[2] == 52);
    // a match shorter than min_match gives no draft, the length is reported
    CHECK(lookup_propose(h, 3, out, 5, 100, &m) == 0 && m == 4);
    // on a tie the most recent place is used
    const std::vector<int32_t> tie = {1, 2, 70, 5, 1, 2, 80, 6, 1, 2};
    CHECK(lookup_propose(tie, 1, out, 2, 100, &m) == 1 && m == 2 && out[0] == 80);
    // the window cuts older places
    CHECK(lookup_propose(tie, 1, out, 2, 4, &m) == 1 && out[0] == 80);
    CHECK(lookup_propose(tie, 1, out, 2, 2, &m) == 0 && m == 0);
    // periodic text: the copy runs past the end of the history
    const std::vector<int32_t> per = {5, 6, 7, 5, 6, 7, 5, 6};
    CHECK(lookup_propose(per, 7, out, 3, 100, &m) == 7 && m == 5);
    const int32_t want[7] = {7, 5, 6, 7, 5, 6, 7};
    for (int k = 0; k < 7; ++k) CHECK(out[k] == want[k]);
    // the compared length stops at kLookupMaxMatch and the scan stops there
    std::vector<int32_t> lng;
    for (int r = 0; r < 3; ++r) {
        for (int i = 0; i < 40; ++i) lng.push_back(100 + i);
    }
    CHECK(lookup_propose(lng, 2, out, kLookupMinMatch, kLookupWindow, &m) == 2 && m == kLookupMaxMatch && out[0] == 100 && out[1] == 101);
    CHECK(lookup_propose(lng, 2, out) == 2);   // defaults
    // the scan stops at the first match of kLookupMaxMatch tokens. `rep` (one token only) has such a match at the
    // most recent place, so its scan is one place long. `full` is `rep` with another token 32 places before the
    // end: no place has a match above 31 tokens, so the scan reads every place. Same length, so the time of `rep`
    // must be a small part of the time of `full` (best of 5 for each; the results are the same with a full scan).
    {
        const int len = 200000;
        const std::vector<int32_t> rep(static_cast<size_t>(len), 5);
        std::vector<int32_t> full = rep;
        full[static_cast<size_t>(len - kLookupMaxMatch)] = 6;
        long long ns_rep = -1, ns_full = -1;
        for (int r = 0; r < 5; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            const int k_rep = lookup_propose(rep, 2, out, kLookupMinMatch, kLookupWindow, &m);
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(k_rep == 2 && m == kLookupMaxMatch && out[0] == 5 && out[1] == 5);
            const auto t2 = std::chrono::steady_clock::now();
            const int k_full = lookup_propose(full, 2, out, kLookupMinMatch, kLookupWindow, &m);
            const auto t3 = std::chrono::steady_clock::now();
            CHECK(k_full == 2 && m == kLookupMaxMatch - 1 && out[0] == 6 && out[1] == 5);
            const long long a = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            const long long b = std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count();
            if (ns_rep < 0 || a < ns_rep) ns_rep = a;
            if (ns_full < 0 || b < ns_full) ns_full = b;
        }
        CHECK(ns_full > 0 && ns_rep * 20 < ns_full);
    }

    // shadow score against the tokens of the round
    const int32_t em[3] = {4, 5, 6};
    int tested = -1;
    const int32_t d_all[3] = {4, 5, 6};
    CHECK(shadow_accepted(d_all, 3, em, 3, &tested) == 3 && tested == 3);
    const int32_t d_one[4] = {4, 9, 6, 7};
    CHECK(shadow_accepted(d_one, 4, em, 3, &tested) == 1 && tested == 2);
    CHECK(shadow_accepted(d_one, 4, em, 1, &tested) == 1 && tested == 1);   // only one token is known
    CHECK(shadow_accepted(d_one, 0, em, 3, &tested) == 0 && tested == 0);
    CHECK(shadow_accepted(d_one, 4, em, -1, &tested) == 0 && tested == 0);
    return 0;
}

// ---- node-spech: fairness rule and bounded shapes ----
int test_bounded_rule() {
    // parse
    SpecFair f = parse_spec_fair(nullptr);
    CHECK(near(f.fair, 0.05f) && near(f.gain_in, 0.10f) && near(f.gain_out, 0.03f) && f.min_rounds == 12 && f.dwell == 4);
    f = parse_spec_fair("0.1,0.08,0.02,4,2");
    CHECK(near(f.fair, 0.1f) && near(f.gain_in, 0.08f) && near(f.gain_out, 0.02f) && f.min_rounds == 4 && f.dwell == 2);
    f = parse_spec_fair("2,,0.5,x,0");            // fair cut to 1, empty and bad items keep the default, gain_out <= gain_in, dwell >= 1
    CHECK(near(f.fair, 1.0f) && near(f.gain_in, 0.10f) && near(f.gain_out, 0.10f) && f.min_rounds == 12 && f.dwell == 1);
    f = parse_spec_fair("0.2");
    CHECK(near(f.fair, 0.2f) && f.dwell == 4);
    // switches
    SpecRoundCfg c = spec_round_cfg(nullptr, nullptr, nullptr, 16);
    CHECK(c.bounded && c.alloc && near(c.fair.fair, 0.05f));
    CHECK(!spec_round_cfg(nullptr, nullptr, nullptr, 16, "free", nullptr).bounded);
    CHECK(spec_round_cfg(nullptr, nullptr, nullptr, 16, "x", "0.5").bounded);
    CHECK(near(spec_round_cfg(nullptr, nullptr, nullptr, 16, nullptr, "0.5").fair.fair, 0.5f));
    CHECK(spec_bounded_shape_count(4, 7) == 2 && spec_bounded_shape_count(3, 7) == 1 && spec_bounded_shape_count(4, 3) == 1);

    c.depth = 7;
    c.fair = parse_spec_fair("0.05,0.04,0,8,3");   // fixed values for the tests of the logic below
    const int pos72[4] = {72000, 72000, 72000, 72000};
    auto tok = [](float q, int d) {
        float qq[kSpecMaxDrafts];
        for (float& x : qq) x = q;
        return spec_expected_tokens(qq, d);
    };
    auto fill = [&](const float* q, float* t3, float* t7) {
        for (int s = 0; s < 4; ++s) {
            t3[s] = tok(q[s], 3);
            t7[s] = tok(q[s], 7);
        }
    };
    int ns[4] = {};
    float t3[4], t7[4];
    const int many[4] = {50, 50, 50, 50};

    // all streams accept well: deep after `dwell` rounds that meet the rule, and only with the evidence
    const float q_high[4] = {0.93f, 0.95f, 0.92f, 0.94f};
    fill(q_high, t3, t7);
    SpecModeState st;
    const int few[4] = {50, 50, 7, 50};
    for (int r = 0; r < 5; ++r) CHECK(!spec_plan_bounded(c, 4, t3, t7, few, pos72, &st, ns) && ns[0] == 3 && st.streak == 0);
    CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st, ns) && st.streak == 1);
    CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st, ns) && st.streak == 2 && ns[3] == 3);
    CHECK(spec_plan_bounded(c, 4, t3, t7, many, pos72, &st, ns) && st.deep && st.switches == 1 && st.deep_rounds == 1);
    for (int s = 0; s < 4; ++s) CHECK(ns[s] == 7);

    // fairness: one stream with a low acceptance stops the deep shape for the round (its rate would drop)
    const float q_low1[4] = {0.93f, 0.95f, 0.60f, 0.94f};
    fill(q_low1, t3, t7);
    CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st, ns) && !st.deep && st.switches == 2);
    for (int s = 0; s < 4; ++s) CHECK(ns[s] == 3);
    for (int r = 0; r < 10; ++r) CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st, ns) && st.streak == 0);
    CHECK(st.switches == 2 && st.deep_rounds == 1);
    // the rule itself: with q = 0.6 the stream has 1 + q^4 = 1.13 times the tokens in a round that is 1.3+ times longer
    {
        int d3[4] = {3, 3, 3, 3}, d7[4] = {7, 7, 7, 7};
        const float k72[4] = {72.0f, 72.0f, 72.0f, 72.0f};
        const float ratio = (tok(0.6f, 7) / spec_round_ms(c.cost, 4, d7, k72)) / (tok(0.6f, 3) / spec_round_ms(c.cost, 4, d3, k72));
        CHECK(ratio < 1.0f - c.fair.fair);
        const float r90 = (tok(0.9f, 7) / spec_round_ms(c.cost, 4, d7, k72)) / (tok(0.9f, 3) / spec_round_ms(c.cost, 4, d3, k72));
        CHECK(r90 > 1.04f);
    }
    // a looser fairness bound lets the same round go deep (the total gain is positive)
    SpecRoundCfg loose = c;
    loose.fair.fair = 0.5f;
    SpecModeState st2;
    for (int r = 0; r < 2; ++r) CHECK(!spec_plan_bounded(loose, 4, t3, t7, many, pos72, &st2, ns));
    CHECK(spec_plan_bounded(loose, 4, t3, t7, many, pos72, &st2, ns));

    // hysteresis: a stream just below the start limit does not start deep rounds, but deep rounds go on with it
    SpecModeState st3;
    fill(q_high, t3, t7);
    for (int r = 0; r < 3; ++r) spec_plan_bounded(c, 4, t3, t7, many, pos72, &st3, ns);
    CHECK(st3.deep);
    float q_edge[4] = {0.93f, 0.95f, 0.92f, 0.94f};
    float lo_q = 0.90f;   // largest q of stream 2 that does not meet the start rule
    for (; lo_q > 0.5f; lo_q -= 0.005f) {
        q_edge[2] = lo_q;
        fill(q_edge, t3, t7);
        SpecModeState probe;
        bool deep = false;
        for (int r = 0; r < 3; ++r) deep = spec_plan_bounded(c, 4, t3, t7, many, pos72, &probe, ns);
        if (!deep) break;
    }
    CHECK(lo_q > 0.6f && lo_q < 0.85f);
    q_edge[2] = lo_q;
    fill(q_edge, t3, t7);
    CHECK(spec_plan_bounded(c, 4, t3, t7, many, pos72, &st3, ns) && st3.switches == 1);   // stays deep (slack)
    q_edge[2] = lo_q - 0.08f;
    fill(q_edge, t3, t7);
    CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st3, ns) && st3.switches == 2);  // well below: stops
    // deep rounds stop when a stream has no evidence (a new stream took the place of one that ended)
    {
        SpecModeState sn;
        fill(q_high, t3, t7);
        for (int r = 0; r < 3; ++r) spec_plan_bounded(c, 4, t3, t7, many, pos72, &sn, ns);
        CHECK(sn.deep);
        const int fresh[4] = {50, 0, 50, 50};
        CHECK(!spec_plan_bounded(c, 4, t3, t7, fresh, pos72, &sn, ns) && !sn.deep && ns[1] == 3);
    }
    CHECK(kLookupMinEvidence == 4);
    // a change of shape resets the streak: after deep rounds stop, the start rule must hold for `dwell` rounds again
    {
        SpecModeState sr;
        fill(q_high, t3, t7);
        for (int r = 0; r < 3; ++r) spec_plan_bounded(c, 4, t3, t7, many, pos72, &sr, ns);
        CHECK(sr.deep && sr.streak == 0 && sr.switches == 1);
        const int fresh[4] = {50, 0, 50, 50};
        CHECK(!spec_plan_bounded(c, 4, t3, t7, fresh, pos72, &sr, ns) && sr.streak == 0 && sr.switches == 2);
        CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &sr, ns) && sr.streak == 1);
        CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &sr, ns) && sr.streak == 2 && sr.switches == 2);
        CHECK(spec_plan_bounded(c, 4, t3, t7, many, pos72, &sr, ns) && sr.streak == 0 && sr.switches == 3 && sr.deep_rounds == 2);
    }
    // deep rounds go on only with a total gain of `gain_out`: with every stream fair (the same ratio for all
    // streams, above 1) a gain below gain_out stops them, a gain above it keeps them
    {
        SpecRoundCfg cg = c;
        cg.fair = parse_spec_fair("0.05,0.04,0.03,8,3");
        CHECK(near(cg.fair.gain_out, 0.03f));
        int d3[4] = {3, 3, 3, 3}, d7[4] = {7, 7, 7, 7};
        const float k72[4] = {72.0f, 72.0f, 72.0f, 72.0f};
        const float ms_ratio = spec_round_ms(cg.cost, 4, d7, k72) / spec_round_ms(cg.cost, 4, d3, k72);
        float g3[4], g7[4];
        auto with_gain = [&](float gain) {
            for (int s = 0; s < 4; ++s) {
                g3[s] = 3.0f;
                g7[s] = 3.0f * ms_ratio * gain;
            }
        };
        SpecModeState sg;
        with_gain(1.10f);
        for (int r = 0; r < 3; ++r) spec_plan_bounded(cg, 4, g3, g7, many, pos72, &sg, ns);
        CHECK(sg.deep && sg.switches == 1);
        with_gain(1.05f);    // below gain_in, above gain_out: stays deep
        CHECK(spec_plan_bounded(cg, 4, g3, g7, many, pos72, &sg, ns) && sg.switches == 1);
        with_gain(1.015f);   // every stream gains (no fairness loss), but the gain is below gain_out: stops
        CHECK(!spec_plan_bounded(cg, 4, g3, g7, many, pos72, &sg, ns) && !sg.deep && sg.switches == 2 && ns[0] == 3);
        cg.fair.gain_out = 0.0f;   // the same round with gain_out 0 keeps the deep shape
        SpecModeState s0;
        with_gain(1.10f);
        for (int r = 0; r < 3; ++r) spec_plan_bounded(cg, 4, g3, g7, many, pos72, &s0, ns);
        with_gain(1.015f);
        CHECK(spec_plan_bounded(cg, 4, g3, g7, many, pos72, &s0, ns) && s0.switches == 1);
    }

    // the total gain must hold: all streams at the limit of no gain do not start deep rounds
    const float q_mid[4] = {0.78f, 0.78f, 0.78f, 0.78f};
    fill(q_mid, t3, t7);
    SpecModeState st4;
    for (int r = 0; r < 6; ++r) CHECK(!spec_plan_bounded(c, 4, t3, t7, many, pos72, &st4, ns));

    // fewer than 4 streams, or the default depth: the round of today, the state goes back
    fill(q_high, t3, t7);
    SpecModeState st5;
    for (int r = 0; r < 3; ++r) spec_plan_bounded(c, 4, t3, t7, many, pos72, &st5, ns);
    CHECK(st5.deep);
    CHECK(!spec_plan_bounded(c, 3, t3, t7, many, pos72, &st5, ns) && ns[0] == 3 && ns[2] == 3 && !st5.deep && st5.switches == 2);
    spec_plan_bounded(c, 4, t3, t7, many, pos72, &st5, ns);
    CHECK(st5.streak == 1);
    CHECK(!spec_plan_bounded(c, 2, t3, t7, many, pos72, &st5, ns) && st5.streak == 0);
    SpecRoundCfg c3 = c;
    c3.depth = 3;
    SpecModeState st6;
    for (int r = 0; r < 5; ++r) CHECK(!spec_plan_bounded(c3, 4, t3, t7, many, pos72, &st6, ns) && ns[1] == 3);

    // estimator: rounds of evidence and expected tokens
    PosAcceptEst e;
    CHECK(e.rounds == 0 && near(spec_est_tokens(e, 0), 1.0f));
    for (int r = 0; r < 9; ++r) e.update(3, 3);
    CHECK(e.rounds == 9 && spec_est_tokens(e, 7) > spec_est_tokens(e, 3) && spec_est_tokens(e, 3) > 3.5f);
    CHECK(near(spec_est_tokens(e, 9), spec_est_tokens(e, 7)));   // the draft count is cut to the largest one

    // a session on the live estimate: a stream that accepts 1.8 of 3 never sees a deep round, 4 good streams do
    {
        SpecModeState ms;
        PosAcceptEst est[4];
        const int pattern[4][4] = {{3, 3, 3, 3}, {3, 3, 3, 2}, {3, 3, 2, 3}, {3, 1, 2, 1}};   // stream 3: 1.75 of 3
        int deep_rounds = 0;
        for (int r = 0; r < 200; ++r) {
            int rr[4];
            for (int s = 0; s < 4; ++s) {
                t3[s] = spec_est_tokens(est[s], 3);
                t7[s] = spec_est_tokens(est[s], 7);
                rr[s] = est[s].rounds;
            }
            const bool deep = spec_plan_bounded(c, 4, t3, t7, rr, pos72, &ms, ns);
            deep_rounds += deep;
            for (int s = 0; s < 4; ++s) {
                const int a = pattern[s][r % 4];
                est[s].update(ns[s], deep && a == 3 ? 7 : a);
            }
        }
        CHECK(deep_rounds == 0 && ms.switches == 0);
        SpecModeState mg;
        PosAcceptEst eg[4];
        deep_rounds = 0;
        for (int r = 0; r < 200; ++r) {
            int rr[4];
            for (int s = 0; s < 4; ++s) {
                t3[s] = spec_est_tokens(eg[s], 3);
                t7[s] = spec_est_tokens(eg[s], 7);
                rr[s] = eg[s].rounds;
            }
            const bool deep = spec_plan_bounded(c, 4, t3, t7, rr, pos72, &mg, ns);
            deep_rounds += deep;
            for (int s = 0; s < 4; ++s) eg[s].update(ns[s], (r % 16 == 5 + s) ? ns[s] - 1 : ns[s]);
        }
        CHECK(deep_rounds > 150 && mg.switches <= 3);
    }
    const std::string mt = spec_rule_metrics(1, 2, 3, 4, 5);
    CHECK(mt.find("ink4060_spec_mode_switches_total 1\n") != std::string::npos &&
          mt.find("ink4060_spec_round_shapes 2\n") != std::string::npos &&
          mt.find("ink4060_dspark_lookup_rounds_total 3\n") != std::string::npos &&
          mt.find("ink4060_dspark_lookup_drafted_total 4\n") != std::string::npos &&
          mt.find("ink4060_dspark_lookup_accepted_total 5\n") != std::string::npos);
    return 0;
}

// ---- decisions of the fused round glue (DSparkDrafter::speculative_step_multi, ink4060_cli --multi-ctx) ----
int test_round_glue() {
    // switch text: only "1"
    CHECK(switch_text_on("1") && !switch_text_on(nullptr) && !switch_text_on("") && !switch_text_on("0"));
    CHECK(!switch_text_on("11") && !switch_text_on("true") && !switch_text_on(" 1"));

    // fixed draft count: 1..depth, else none
    CHECK(spec_fixed_ns(0, 3) == 0 && spec_fixed_ns(1, 3) == 1 && spec_fixed_ns(3, 3) == 3 && spec_fixed_ns(4, 3) == 0);
    CHECK(spec_fixed_ns(4, 7) == 4 && spec_fixed_ns(7, 7) == 7 && spec_fixed_ns(8, 7) == 0 && spec_fixed_ns(-1, 7) == 0);

    // depth round: depth above 3, greedy, no fixed count of 1..3
    CHECK(!spec_round_on(3, true, 0) && spec_round_on(4, true, 0) && spec_round_on(7, true, 0));
    CHECK(!spec_round_on(7, false, 0) && !spec_round_on(7, false, 5));
    CHECK(!spec_round_on(7, true, 1) && !spec_round_on(7, true, 3) && spec_round_on(7, true, 4) && spec_round_on(7, true, 7));

    // settings in force: depth or fixed count, the allocator is off for a fixed count, the override replaces the text
    SpecRoundCfg env = spec_round_cfg(nullptr, nullptr, nullptr, 16, nullptr, "0.2");
    SpecRoundCfg rc = spec_round_cfg_in_force(env, 7, 0, -1);
    CHECK(rc.depth == 7 && rc.alloc && rc.bounded && near(rc.fair.fair, 0.2f) && rc.moe_tc_min_rows == 16);
    rc = spec_round_cfg_in_force(env, 7, 5, -1);
    CHECK(rc.depth == 5 && !rc.alloc && rc.bounded);
    rc = spec_round_cfg_in_force(env, 6, 0, 0);
    CHECK(rc.depth == 6 && !rc.alloc);
    rc = spec_round_cfg_in_force(env, 7, 4, 1);
    CHECK(rc.depth == 4 && !rc.alloc);
    SpecRoundCfg env_off = spec_round_cfg("0", nullptr, nullptr, 16, "free");
    rc = spec_round_cfg_in_force(env_off, 7, 0, -1);
    CHECK(rc.depth == 7 && !rc.alloc && !rc.bounded);
    rc = spec_round_cfg_in_force(env_off, 7, 0, 1);
    CHECK(rc.alloc && !rc.bounded);
    CHECK(env.depth == kSpecDefaultDrafts && env.alloc);   // the environment settings stay

    // shortest match of the lookup
    CHECK(parse_lookup_min(nullptr) == kLookupMinMatch && parse_lookup_min("") == kLookupMinMatch);
    CHECK(parse_lookup_min("1") == 1 && parse_lookup_min("8") == 8 && parse_lookup_min("32") == kLookupMaxMatch);
    CHECK(parse_lookup_min("0") == kLookupMinMatch && parse_lookup_min("33") == kLookupMinMatch);
    CHECK(parse_lookup_min("-3") == kLookupMinMatch && parse_lookup_min("x") == kLookupMinMatch);

    // a lookup round needs the switch and no sampling stream
    CHECK(lookup_round_on(true, true) && !lookup_round_on(true, false) && !lookup_round_on(false, true) &&
          !lookup_round_on(false, false));

    // lookup drafts of a stream: no history, empty history, history that does not end with the anchor, short history
    const std::vector<int32_t> per = {5, 6, 7, 5, 6, 7, 5, 6};
    const std::vector<int32_t> none;
    int32_t out[kSpecMaxDrafts + 1];
    auto reset_out = [&] {
        for (int32_t& x : out) x = -9;
    };
    auto out_untouched = [&] {
        for (int32_t x : out) {
            if (x != -9) return false;
        }
        return true;
    };
    reset_out();
    CHECK(lookup_round_propose(nullptr, 6, 7, out, 3) == 0 && out_untouched());
    CHECK(lookup_round_propose(&none, 6, 7, out, 3) == 0 && out_untouched());
    CHECK(lookup_round_propose(&per, 7, 7, out, 3) == 0 && out_untouched());   // the last token is 6, not the anchor
    const std::vector<int32_t> shrt = {5, 6, 5};
    CHECK(lookup_round_propose(&shrt, 5, 7, out, 3) == 0 && out_untouched());  // fewer than min_match + 1 tokens
    CHECK(lookup_round_propose(&per, 6, 7, out, 6) == 0 && out_untouched());   // longest match 5 < 6
    // a match: the depth is the draft count, cut to kSpecMaxDrafts (the size of the token buffer of the glue)
    CHECK(lookup_round_propose(&per, 6, 3, out, 3) == 3 && out[0] == 7 && out[1] == 5 && out[2] == 6 && out[3] == -9);
    reset_out();
    CHECK(lookup_round_propose(&per, 6, 7, out, 3) == 7 && out[6] == 7 && out[7] == -9);
    reset_out();
    CHECK(lookup_round_propose(&per, 6, 9, out, 3) == kSpecMaxDrafts && out[0] == 7 && out[6] == 7 && out[7] == -9);
    reset_out();
    CHECK(lookup_round_propose(&per, 6, 0, out, 3) == 0 && out_untouched());

    // expected tokens for the bounded rule: the better of the two sources, the lookup only with drafts and evidence
    PosAcceptEst ds, lk_new, lk_good, lk_bad;
    for (int r = 0; r < 20; ++r) ds.update(3, r % 2 ? 2 : 1);
    for (int r = 0; r < kLookupMinEvidence - 1; ++r) lk_new.update(7, 7);
    for (int r = 0; r < kLookupMinEvidence; ++r) lk_good.update(7, 7);
    for (int r = 0; r < 20; ++r) lk_bad.update(7, 0);
    const float ds3 = spec_est_tokens(ds, 3), ds7 = spec_est_tokens(ds, 7);
    CHECK(spec_est_tokens(lk_good, 3) > ds3 + 0.2f && spec_est_tokens(lk_good, 7) > ds7 + 0.5f && spec_est_tokens(lk_bad, 7) < ds3);
    float t3 = 0.0f, t7 = 0.0f;
    spec_bounded_tokens(ds, lk_good, 0, 7, &t3, &t7);          // no lookup drafts in the round
    CHECK(t3 == ds3 && t7 == ds7);
    spec_bounded_tokens(ds, lk_new, 7, 7, &t3, &t7);           // 3 scored rounds: not used, also with a perfect score
    CHECK(t3 == ds3 && t7 == ds7);
    spec_bounded_tokens(ds, lk_good, 7, 7, &t3, &t7);
    CHECK(t3 == spec_est_tokens(lk_good, 3) && t7 == spec_est_tokens(lk_good, 7));
    spec_bounded_tokens(ds, lk_good, 7, 5, &t3, &t7);          // the deep count follows the depth
    CHECK(t3 == spec_est_tokens(lk_good, 3) && t7 == spec_est_tokens(lk_good, 5));
    spec_bounded_tokens(ds, lk_good, 2, 7, &t3, &t7);          // 2 lookup drafts: both counts are cut to 2
    CHECK(t3 == std::max(ds3, spec_est_tokens(lk_good, 2)) && t7 == std::max(ds7, spec_est_tokens(lk_good, 2)));
    spec_bounded_tokens(ds, lk_bad, 7, 7, &t3, &t7);           // a worse lookup estimate does not lower the value
    CHECK(t3 == ds3 && t7 == ds7);
    spec_bounded_tokens(ds, lk_good, 7, 3, &t3, &t7);          // depth 3: both values are those of 3 drafts
    CHECK(t3 == t7 && t3 == spec_est_tokens(lk_good, 3));

    // choice of the draft source of a stream
    CHECK(lookup_use(lk_good, ds, 7, 3) && lookup_use(lk_good, ds, 7, 7) && lookup_use(lk_good, ds, 3, 3));
    CHECK(!lookup_use(lk_good, ds, 0, 3));                     // no lookup drafts
    CHECK(!lookup_use(lk_new, ds, 7, 3));                      // not enough scored rounds
    CHECK(!lookup_use(lk_bad, ds, 7, 3));                      // fewer expected tokens
    CHECK(!lookup_use(lk_good, lk_good, 7, 3));                // equal estimates: the DSpark drafts stay
    PosAcceptEst ds_good;
    for (int r = 0; r < 20; ++r) ds_good.update(7, 6);
    CHECK(spec_est_tokens(ds_good, 7) > 2.0f);
    CHECK(!lookup_use(lk_good, ds_good, 1, 7));                // 1 lookup draft gives 2 tokens at most
    CHECK(lookup_use(lk_good, ds_good, 7, 7));

    // lookup tokens replace the first drafts, not more than the round has
    int32_t row[5] = {10, 11, 12, 13, 14};
    const int32_t src[4] = {20, 21, 22, 23};
    CHECK(draft_overlay(src, 2, 4, row) == 2 && row[0] == 20 && row[1] == 21 && row[2] == 12 && row[3] == 13 && row[4] == 14);
    CHECK(draft_overlay(src, 4, 3, row) == 3 && row[2] == 22 && row[3] == 13 && row[4] == 14);
    CHECK(draft_overlay(src + 3, 0, 3, row) == 0 && draft_overlay(src + 3, 1, 0, row) == 0 && draft_overlay(src + 3, -1, 3, row) == 0);
    CHECK(row[0] == 20 && row[1] == 21 && row[2] == 22);

    // estimate updates after a round
    auto same = [](const PosAcceptEst& a, const PosAcceptEst& b) {
        return a.rounds == b.rounds && std::memcmp(a.num, b.num, sizeof(a.num)) == 0 && std::memcmp(a.den, b.den, sizeof(a.den)) == 0;
    };
    const PosAcceptEst fresh;
    const int32_t em4[4] = {4, 5, 6, 7};          // 3 accepted drafts and the token of the verifier
    const int32_t lk7[7] = {4, 5, 6, 7, 8, 9, 10};
    const int32_t dsd[3] = {4, 9, 6};             // DSpark drafts of the round: the second one is wrong
    {
        // lookup drafts used, all 3 accepted: direct result for the lookup, shadow result for DSpark
        PosAcceptEst lk, de;
        const LookupRoundScore r = lookup_score_round(true, lk7, 7, dsd, 3, 3, em4, 4, true, &lk, &de, 1.0f);
        CHECK(r.used == 3 && r.accepted == 3 && lk.rounds == 1 && de.rounds == 1);
        CHECK(lk.den[0] == 1.0f && lk.num[0] == 1.0f && lk.den[2] == 1.0f && lk.num[2] == 1.0f && lk.den[3] == 0.0f);
        CHECK(de.den[0] == 1.0f && de.num[0] == 1.0f && de.den[1] == 1.0f && de.num[1] == 0.0f && de.den[2] == 0.0f);
    }
    {
        // fewer lookup drafts than the round has; the accepted count is cut to them. score_ds has no effect here
        PosAcceptEst lk, de;
        LookupRoundScore r = lookup_score_round(true, lk7, 2, dsd, 3, 3, em4, 4, false, &lk, &de, 1.0f);
        CHECK(r.used == 2 && r.accepted == 2 && lk.den[1] == 1.0f && lk.num[1] == 1.0f && lk.den[2] == 0.0f && de.rounds == 1);
        // the second lookup draft was rejected: emitted = one draft and the token of the verifier
        const int32_t em2[2] = {4, 99};
        r = lookup_score_round(true, lk7, 7, dsd, 3, 1, em2, 2, false, &lk, &de, 1.0f);
        CHECK(r.used == 3 && r.accepted == 1 && lk.rounds == 2 && lk.den[1] == 2.0f && lk.num[1] == 1.0f && lk.den[2] == 0.0f);
        CHECK(de.rounds == 2 && de.den[1] == 2.0f && de.num[1] == 0.0f && de.num[0] == 2.0f);
    }
    {
        // DSpark drafts used, no depth round and no lookup round (all switches unset): nothing changes
        PosAcceptEst lk, de;
        const LookupRoundScore r = lookup_score_round(false, lk7, 0, dsd, 3, 1, em4, 2, false, &lk, &de);
        CHECK(r.used == 0 && r.accepted == 0 && same(lk, fresh) && same(de, fresh));
    }
    {
        // DSpark drafts used in a depth round without lookup drafts: only the direct DSpark result
        PosAcceptEst lk, de;
        const LookupRoundScore r = lookup_score_round(false, lk7, 0, dsd, 3, 1, em4, 2, true, &lk, &de, 1.0f);
        CHECK(r.used == 0 && r.accepted == 0 && same(lk, fresh) && de.rounds == 1);
        CHECK(de.den[0] == 1.0f && de.num[0] == 1.0f && de.den[1] == 1.0f && de.num[1] == 0.0f && de.den[2] == 0.0f);
    }
    {
        // DSpark drafts used, the stream had lookup drafts: they are scored against the tokens of the round, up
        // to the token of the verifier (position 4 of a round with 3 drafts)
        PosAcceptEst lk, de;
        LookupRoundScore r = lookup_score_round(false, lk7, 7, em4, 3, 3, em4, 4, true, &lk, &de, 1.0f);
        CHECK(r.used == 0 && r.accepted == 0 && de.rounds == 1 && de.num[2] == 1.0f && lk.rounds == 1);
        CHECK(lk.den[3] == 1.0f && lk.num[3] == 1.0f && lk.den[4] == 0.0f);
        // shadow only (score_ds off): the DSpark estimate stays
        const int32_t lk_wrong[3] = {4, 77, 6};
        r = lookup_score_round(false, lk_wrong, 3, em4, 3, 3, em4, 4, false, &lk, &de, 1.0f);
        CHECK(de.rounds == 1 && lk.rounds == 2 && lk.den[1] == 2.0f && lk.num[1] == 1.0f && lk.den[2] == 1.0f);
    }
    {
        // the decay reaches both estimates; the default is 0.92
        PosAcceptEst lk, de, lk2, de2;
        for (int r = 0; r < 2; ++r) lookup_score_round(true, lk7, 7, em4, 3, 3, em4, 4, true, &lk, &de, 0.5f);
        CHECK(near(lk.num[0], 1.5f) && near(de.num[0], 1.5f));
        for (int r = 0; r < 2; ++r) lookup_score_round(false, lk7, 7, em4, 3, 3, em4, 4, true, &lk2, &de2);
        CHECK(near(lk2.num[0], 1.92f) && near(de2.num[0], 1.92f));
    }
    {
        // a stream of periodic text on the glue functions, depth 3: the lookup drafts are right, the DSpark drafts
        // have one accepted token for each round. The first kLookupMinEvidence rounds use the DSpark drafts (the
        // lookup is scored as a shadow), the next rounds use the lookup drafts.
        std::vector<int32_t> hist;
        for (int i = 0; i < 40; ++i) hist.push_back(100 + i % 10);
        PosAcceptEst lk, de;
        uint64_t lk_rounds = 0, lk_drafted = 0, lk_accepted = 0;
        for (int round = 0; round < 12; ++round) {
            const int L = static_cast<int>(hist.size());
            int32_t truth[4], lkt[kSpecMaxDrafts], verify[3];
            for (int i = 0; i < 4; ++i) truth[i] = 100 + (L + i) % 10;
            const int k = lookup_round_propose(&hist, hist.back(), 3, lkt, 8);
            CHECK(k == 3 && lkt[0] == truth[0] && lkt[2] == truth[2]);
            const int32_t dsr[3] = {truth[0], -1, -1};
            const bool use = lookup_use(lk, de, k, 3);
            CHECK(use == (round >= kLookupMinEvidence));
            std::copy(dsr, dsr + 3, verify);
            if (use) draft_overlay(lkt, k, 3, verify);
            int acc = 0;
            while (acc < 3 && verify[acc] == truth[acc]) ++acc;
            CHECK(acc == (use ? 3 : 1));
            const LookupRoundScore r = lookup_score_round(use, lkt, k, dsr, 3, acc, truth, acc + 1, true, &lk, &de);
            if (use) {
                ++lk_rounds;
                lk_drafted += static_cast<uint64_t>(r.used);
                lk_accepted += static_cast<uint64_t>(r.accepted);
            }
            for (int i = 0; i <= acc; ++i) hist.push_back(truth[i]);
        }
        CHECK(lk_rounds == 8 && lk_drafted == 24 && lk_accepted == 24 && lk.rounds == 12 && de.rounds == 12);
        CHECK(de.q(2) < 0.2f && lk.q(3) > 0.9f);
        CHECK(lookup_summary_line(lk_rounds, lk_drafted, lk_accepted) ==
              "  [SPEC-LOOKUP] stream-rounds with lookup drafts=8 lookup drafts proposed=24 accepted=24");
    }
    CHECK(lookup_summary_line(0, 0, 0) == "  [SPEC-LOOKUP] stream-rounds with lookup drafts=0 lookup drafts proposed=0 accepted=0");
    return 0;
}

// ---- node-spech: byte budget of the decode graphs (fused rounds and single-stream steps) ----
int test_graph_budget() {
    CHECK(graph_bytes_estimate(0) == kGraphBytesFlatDefault && graph_bytes_estimate(5000) == kGraphBytesFlatDefault);
    CHECK(graph_bytes_estimate(1000, 100) == kGraphBytesFixed + 100000);
    CHECK(parse_graph_node_bytes(nullptr) == 0 && parse_graph_node_bytes("") == 0);
    CHECK(parse_graph_node_bytes("4096") == 4096 && parse_graph_node_bytes("0") == 0);
    CHECK(parse_graph_node_bytes("12x") == 0 && parse_graph_node_bytes("-5") == 0);
    CHECK(!graph_cache_charged(nullptr) && graph_cache_charged("1") && !graph_cache_charged("11") && !graph_cache_charged("0"));
    CHECK(16 * kGraphBytesFlatDefault <= kGraphCacheDeepMibDefault * 1024 * 1024);   // 16 graphs
    // limit in force: the variable, else 120 MiB with a depth above 3, else none
    CHECK(graph_cache_mib_in_force(nullptr, 3) == 0 && graph_cache_mib_in_force("", 3) == 0);
    CHECK(graph_cache_mib_in_force(nullptr, 7) == kGraphCacheDeepMibDefault && graph_cache_mib_in_force(nullptr, 4) == 120);
    CHECK(graph_cache_mib_in_force("96", 3) == 96 && graph_cache_mib_in_force("0", 7) == 0);
    CHECK(graph_cache_mib_in_force("x", 7) == 120 && graph_cache_mib_in_force("99999", 3) == 0 && graph_cache_mib_in_force("-1", 7) == 120);
    // no fused-round graphs (DSpark off or graphs off): no budget, also with the variable
    CHECK(graph_cache_mib_in_force(nullptr, 7, false) == 0 && graph_cache_mib_in_force("96", 7, false) == 0);
    // floor: a value of the variable below 4 graphs is raised to 4 graphs (30 MiB); 0, unset and the defaults are not
    CHECK(kGraphCacheFloorMib == 30 && kGraphCacheFloorMib * 1024 * 1024 >= kGraphCacheFloorGraphs * kGraphBytesFlatDefault &&
          (kGraphCacheFloorMib - 1) * 1024 * 1024 < kGraphCacheFloorGraphs * kGraphBytesFlatDefault);
    CHECK(graph_cache_mib_in_force("1", 3) == 30 && graph_cache_mib_in_force("14", 7) == 30 && graph_cache_mib_in_force("29", 7) == 30);
    CHECK(graph_cache_mib_in_force("30", 3) == 30 && graph_cache_mib_in_force("31", 3) == 31 && graph_cache_mib_in_force("4096", 3) == 4096);
    CHECK(graph_cache_mib_in_force("0", 3) == 0 && graph_cache_mib_in_force("5", 7, false) == 0);
    {
        bool raised = true;
        CHECK(graph_cache_mib_in_force("29", 7, true, 3, kGraphCacheDeepMibDefault, &raised) == 30 && raised);
        CHECK(graph_cache_mib_in_force("30", 7, true, 3, kGraphCacheDeepMibDefault, &raised) == 30 && !raised);
        raised = true;
        CHECK(graph_cache_mib_in_force("0", 7, true, 3, kGraphCacheDeepMibDefault, &raised) == 0 && !raised);
        raised = true;
        CHECK(graph_cache_mib_in_force(nullptr, 7, true, 3, kGraphCacheDeepMibDefault, &raised) == 120 && !raised);
        raised = true;
        CHECK(graph_cache_mib_in_force(nullptr, 3, true, 3, kGraphCacheDeepMibDefault, &raised) == 0 && !raised);
        raised = true;
        CHECK(graph_cache_mib_in_force("x", 7, true, 3, kGraphCacheDeepMibDefault, &raised) == 120 && !raised);
        raised = true;
        CHECK(graph_cache_mib_in_force("5", 7, false, 3, kGraphCacheDeepMibDefault, &raised) == 0 && !raised);
        // a default below the floor is the choice of the caller: not raised
        CHECK(graph_cache_mib_in_force(nullptr, 7, true, 3, 8, &raised) == 8 && !raised);
    }
    {
        // A draft rule in force (INK4060_SPEC_SMALL or INK4060_DRAFT_CONF_RULE; the code default with the row class):
        // the variable not set gives the 120 MiB that production sets by name. Each case of the variable:
        auto mib = [](const char* text, int drafts, bool rules, bool fused = true) {
            return graph_cache_mib_in_force(text, drafts, fused, 3, kGraphCacheDeepMibDefault, nullptr, rules);
        };
        // not set: rules on = 120 at each depth; rules off = the depth rule of before
        CHECK(mib(nullptr, 3, true) == 120 && mib("", 3, true) == 120 && mib(nullptr, 7, true) == 120);
        CHECK(mib(nullptr, 3, false) == 0 && mib("", 3, false) == 0 && mib(nullptr, 4, false) == 120 && mib(nullptr, 7, false) == 120);
        // set to a number: the number, with the rules on and off (the floor of 30 as before)
        CHECK(mib("96", 3, true) == 96 && mib("96", 3, false) == 96 && mib("200", 7, true) == 200 && mib("120", 3, true) == 120);
        CHECK(mib("5", 3, true) == 30 && mib("29", 3, true) == 30 && mib("30", 3, true) == 30);
        // set to 0: no budget, also with the rules on and with the depth
        CHECK(mib("0", 3, true) == 0 && mib("0", 7, true) == 0 && mib("0", 3, false) == 0);
        // text that is not a value of the variable: as not set
        CHECK(mib("x", 3, true) == 120 && mib("-1", 3, true) == 120 && mib("99999", 3, true) == 120 && mib("x", 3, false) == 0);
        // no fused-round graphs (DSpark off or CUDA graphs off): nothing to budget
        CHECK(mib(nullptr, 3, true, false) == 0 && mib("96", 3, true, false) == 0);
        // the default argument is "no rule" (callers of before), and the caller can give another default size
        CHECK(graph_cache_mib_in_force(nullptr, 3, true, 3, 64, nullptr, true) == 64);
        bool raised = true;
        CHECK(graph_cache_mib_in_force(nullptr, 3, true, 3, kGraphCacheDeepMibDefault, &raised, true) == 120 && !raised);
        CHECK(graph_cache_mib_in_force("7", 3, true, 3, kGraphCacheDeepMibDefault, &raised, true) == 30 && raised);
        // which rule values count: each mode of INK4060_SPEC_SMALL and each bit of INK4060_DRAFT_CONF_RULE
        CHECK(!draft_rules_in_force(0, 0) && draft_rules_in_force(16, 0) && draft_rules_in_force(1, 0));
        CHECK(draft_rules_in_force(0, 1) && draft_rules_in_force(0, 2) && draft_rules_in_force(16, 3));
        // the code defaults: both rules on with the row class (120 MiB), off without it or with the master switch (none)
        auto default_mib = [&](bool row_class, const char* reference) {
            return mib(nullptr, 3, draft_rules_in_force(spec_small_in_force(nullptr, reference, row_class),
                                                        conf_rule_in_force(nullptr, reference, row_class)));
        };
        CHECK(default_mib(true, nullptr) == 120 && default_mib(false, nullptr) == 0 && default_mib(true, "1") == 0);
        // both rules off by name: none; one rule alone: 120
        CHECK(mib(nullptr, 3, draft_rules_in_force(spec_small_in_force("0", nullptr, true), conf_rule_in_force("0", nullptr, true))) == 0);
        CHECK(mib(nullptr, 3, draft_rules_in_force(spec_small_in_force("0", nullptr, true), conf_rule_in_force(nullptr, nullptr, true))) == 120);
        CHECK(mib(nullptr, 3, draft_rules_in_force(spec_small_in_force("1", nullptr, false), conf_rule_in_force("0", nullptr, false))) == 120);
    }
    CHECK(graph_cache_floor_line("5", 7) ==
          "[GRAPH-CACHE] INK4060_GRAPH_CACHE_MIB=5 is below the floor of 30 MiB (4 graphs); the byte budget in force is 30 MiB");
    CHECK(graph_cache_floor_line("29", 3).find("INK4060_GRAPH_CACHE_MIB=29 ") != std::string::npos);
    CHECK(graph_cache_floor_line(nullptr, 7).empty() && graph_cache_floor_line("", 3).empty() && graph_cache_floor_line("0", 7).empty());
    CHECK(graph_cache_floor_line("30", 7).empty() && graph_cache_floor_line("96", 3).empty() && graph_cache_floor_line("x", 7).empty());
    CHECK(graph_cache_floor_line("5", 7, false).empty());

    GraphBudget b;
    CHECK(!b.enabled() && b.victims(0).empty());
    b.add(1, 100);
    CHECK(b.victims(0).empty() && b.used() == 100 && b.count() == 1);   // no limit: nothing to drop
    b.set_limit(250);
    CHECK(b.enabled() && b.limit() == 250);
    b.add(2, 100);
    CHECK(b.victims(2).empty() && b.used() == 200 && b.has(2) && !b.has(7));
    b.add(3, 100);                                  // 300 > 250: the least recently used entry goes
    std::vector<uint64_t> v = b.victims(3);
    CHECK(v.size() == 1 && v[0] == 1);
    b.touch(1);                                     // 1 is now the most recent of the old entries
    b.touch(99);                                    // unknown id: no effect
    v = b.victims(3);
    CHECK(v.size() == 1 && v[0] == 2);
    b.evict(2);
    b.evict(2);                                     // counted once
    CHECK(b.used() == 200 && b.count() == 2 && b.evictions() == 1 && b.peak() == 300 && b.victims(3).empty());
    // never the kept entry, also when it is the least recently used one
    b.touch(3);
    b.add(4, 100);
    v = b.victims(1);
    CHECK(v.size() == 1 && v[0] == 3);
    // a new size for a known entry
    b.add(4, 30);
    CHECK(b.used() == 230 && b.count() == 3 && b.victims(4).empty());
    // more than one victim, least recently used first
    b.add(5, 200);                                  // 430: order of use 1, 3, 4, 5
    v = b.victims(5);
    CHECK(v.size() == 2 && v[0] == 1 && v[1] == 3);
    for (uint64_t id : v) b.evict(id);
    CHECK(b.used() == 230 && b.evictions() == 3);
    // one graph above the limit stays when it is the kept one
    b.add(6, 400);
    v = b.victims(6);
    CHECK(v.size() == 2);
    for (uint64_t id : v) b.evict(id);
    CHECK(b.count() == 1 && b.has(6) && b.used() == 400 && b.used() > b.limit() && b.victims(6).empty());
    CHECK(b.remove(6) && !b.remove(6) && b.used() == 0 && b.count() == 0);
    // a session with 2 shapes for each of 3 slot tuples and a limit of 4 graphs: the used bytes stay inside
    GraphBudget s;
    const size_t g = graph_bytes_estimate(4000, 2600);
    s.set_limit(4 * g);
    for (int r = 0; r < 300; ++r) {
        const uint64_t id = 10 + static_cast<uint64_t>((r / 50) % 3) * 2 + static_cast<uint64_t>((r / 7) % 2);
        if (s.has(id)) {
            s.touch(id);
        } else {
            s.add(id, g);
            for (uint64_t x : s.victims(id)) s.evict(x);
        }
        CHECK(s.used() <= s.limit() && s.count() <= 4);
    }
    CHECK(s.evictions() > 0 && s.evictions() <= 12 && s.peak() <= 5 * g);

    // Single-stream graphs and draft graphs are counted with the fused-round graphs. Graph ids of this model:
    // fused round: 1000 + shape * 2 + kind (0 = draft, 1 = verify); slot: 2000 + slot * 100 + kind * 10 + rows
    // (kind 0 = decode, 1 = draft, 2 = verify).
    auto use = [](GraphBudget& gb, uint64_t id, size_t bytes) {   // launch of a graph: capture it when it is not live
        if (gb.has(id)) {
            gb.touch(id);
            return false;
        }
        gb.add(id, bytes);
        for (uint64_t x : gb.victims(id)) gb.evict(x);
        return true;
    };
    const size_t flat = graph_bytes_estimate(0);
    const auto slot_graph = [](int slot, int kind, int rows) { return 2000u + static_cast<uint64_t>(slot * 100 + kind * 10 + rows); };
    // the default budget (120 MiB = 16 graphs): the 2 shapes of a 4-stream round and the 11 graphs of one slot fit
    {
        GraphBudget d;
        d.set_limit(kGraphCacheDeepMibDefault * 1024 * 1024);
        int captures = 0;
        for (int r = 0; r < 200; ++r) {
            const uint64_t shape = static_cast<uint64_t>((r / 9) % 2);
            captures += use(d, 1000 + shape * 2, flat);       // draft graph of the fused round
            captures += use(d, 1000 + shape * 2 + 1, flat);   // verify graph of the fused round
            const int drafts = 3 + r % 5;                     // single-stream step of slot 0 with 3..7 drafts
            captures += use(d, slot_graph(0, 0, 1), flat);
            captures += use(d, slot_graph(0, 1, drafts), flat);
            captures += use(d, slot_graph(0, 2, drafts + 1), flat);
            CHECK(d.used() <= d.limit());
        }
        CHECK(captures == 15 && d.count() == 15 && d.used() == 15 * flat && d.evictions() == 0 && d.peak() == 15 * flat);
        // the draft graphs and the single-stream graphs have the same weight as the fused verify graphs: 2 more
        // graphs of an other slot go above 16, and the least recently used graph (of any kind) goes
        CHECK(use(d, slot_graph(1, 0, 1), flat) && d.count() == 16 && d.evictions() == 0);
        CHECK(use(d, slot_graph(1, 1, 3), flat) && d.count() == 16 && d.evictions() == 1 && d.used() <= d.limit());
        CHECK(!d.has(slot_graph(0, 1, 3)) && d.has(1000) && d.has(1002) && d.has(slot_graph(0, 2, 4)));   // last use: round 195
    }
    // single steps of 4 slots (44 graphs) in 16 places: inside the limit at all times, the graphs of the step in
    // progress stay, and each change of slot captures again
    {
        GraphBudget q;
        q.set_limit(kGraphCacheDeepMibDefault * 1024 * 1024);
        int captures = 0;
        for (int r = 0; r < 400; ++r) {
            const int slot = (r / 5) % 4, drafts = 3 + r % 5;
            const uint64_t dec = slot_graph(slot, 0, 1), dr = slot_graph(slot, 1, drafts), ve = slot_graph(slot, 2, drafts + 1);
            captures += use(q, dec, flat);
            captures += use(q, dr, flat);
            captures += use(q, ve, flat);
            CHECK(q.has(dec) && q.has(dr) && q.has(ve) && q.used() <= q.limit() && q.count() <= 16);
        }
        CHECK(q.peak() == 17 * flat && q.evictions() > 0 && static_cast<uint64_t>(captures) == q.evictions() + q.count());
    }
    // the floor (4 graphs) holds the draft and verify graphs of a fused round and of a single-stream step: no
    // capture after the first 4. A budget of 1 graph (below the floor) captures 2 graphs in every round.
    {
        GraphBudget fl, one;
        fl.set_limit(kGraphCacheFloorMib * 1024 * 1024);
        one.set_limit(flat);
        int cap_floor = 0, cap_one = 0;
        for (int r = 0; r < 50; ++r) {
            for (uint64_t id : {uint64_t{1000}, uint64_t{1001}, slot_graph(0, 1, 3), slot_graph(0, 2, 4)}) cap_floor += use(fl, id, flat);
            for (uint64_t id : {uint64_t{1000}, uint64_t{1001}}) cap_one += use(one, id, flat);
        }
        CHECK(cap_floor == 4 && fl.evictions() == 0 && fl.count() == 4 && fl.used() <= fl.limit());
        CHECK(cap_one == 100 && one.evictions() == 99 && one.count() == 1);
    }
    // INK4060_GRAPH_NODE_BYTES: graphs of different kinds have different sizes, and the budget counts bytes
    {
        const size_t per_node = parse_graph_node_bytes("2600");
        const size_t fused = graph_bytes_estimate(4000, per_node), step = graph_bytes_estimate(1130, per_node), dr = graph_bytes_estimate(300, per_node);
        CHECK(fused == kGraphBytesFixed + 4000 * 2600 && fused > step && step > dr);
        GraphBudget n;
        n.set_limit(2 * fused + 2 * step + dr);
        CHECK(use(n, 1000, dr) && use(n, 1001, fused) && use(n, slot_graph(0, 1, 3), dr) && use(n, slot_graph(0, 2, 4), step));
        CHECK(n.evictions() == 0 && n.used() == fused + step + 2 * dr);
        CHECK(use(n, 1003, fused) && n.evictions() == 0 && n.used() == 2 * fused + step + 2 * dr);   // still inside
        CHECK(use(n, slot_graph(1, 2, 8), step));   // above: only the oldest small draft graph must go
        CHECK(n.evictions() == 1 && !n.has(1000) && n.has(1001) && n.used() == 2 * fused + 2 * step + dr && n.used() <= n.limit());
        CHECK(use(n, 1005, fused));                 // the next victim is the oldest graph, a large one
        CHECK(n.evictions() == 2 && !n.has(1001) && n.has(slot_graph(0, 1, 3)) && n.used() <= n.limit());
    }
    const std::string mt = graph_cache_metrics(64u << 20, 32u << 20, 48u << 20, 5, 7, 9, 1234);
    CHECK(mt.find("ink4060_graph_cache_limit_mib 64.0") != std::string::npos &&
          mt.find("ink4060_graph_cache_used_mib 32.0") != std::string::npos &&
          mt.find("ink4060_graph_cache_peak_mib 48.0") != std::string::npos &&
          mt.find("ink4060_graph_cache_graphs 5\n") != std::string::npos &&
          mt.find("ink4060_graph_cache_evictions_total 7\n") != std::string::npos &&
          mt.find("ink4060_graphs_alive 9\n") != std::string::npos && mt.find("ink4060_graph_nodes_alive 1234\n") != std::string::npos);
    return 0;
}

// INK4060_SPEC_SMALL: switch text, buffers, time model, deep shapes, rule of 2 and 3 streams, seed, fixed shapes.
int test_small_rule() {
    CHECK(parse_spec_small(nullptr) == 0 && parse_spec_small("") == 0 && parse_spec_small("0") == 0);
    CHECK(parse_spec_small("1") == 1 && parse_spec_small("16") == 16 && parse_spec_small("2") == 0);
    CHECK(parse_spec_small("11") == 0 && parse_spec_small("160") == 0 && parse_spec_small("x") == 0);
    CHECK(spec_small_in_force("1", nullptr, false) == 1 && spec_small_in_force("1", "0", false) == 1);
    CHECK(spec_small_in_force("1", nullptr, true) == 16 && spec_small_in_force("16", nullptr, false) == 16);
    CHECK(spec_small_in_force("1", "1", false) == 0 && spec_small_in_force("16", "2", true) == 0);
    CHECK(spec_small_in_force("0", nullptr, true) == 0 && spec_small_in_force("", nullptr, true) == 0);
    // Not set: the default is the budget of 16 rows with the row class, off without it and with the master switch.
    CHECK(spec_small_in_force(nullptr, nullptr, true) == 16 && spec_small_in_force(nullptr, "0", true) == 16);
    CHECK(spec_small_in_force(nullptr, nullptr, false) == 0 && spec_small_in_force(nullptr, "1", true) == 0);
    // Row class guard of the mode in force (review 2, point S1): only the budget of 16 rows that came from the default
    // or from the promotion of "1" needs the row class. "16" is asked for by name; mode 1 keeps its class by its own
    // rule; mode 0 has nothing to guard.
    CHECK(spec_small_needs_class(nullptr, 16) && spec_small_needs_class("1", 16) && !spec_small_needs_class("16", 16));
    CHECK(!spec_small_needs_class("1", 1) && !spec_small_needs_class(nullptr, 0) && !spec_small_needs_class("0", 0) &&
          !spec_small_needs_class("1", 0));
    // Mode of a round without the row class: "1" has its class rule again, the default is off.
    CHECK(spec_small_without_class("1") == 1 && spec_small_without_class(nullptr) == 0 && spec_small_without_class("0") == 0 &&
          spec_small_without_class("16") == 0 && spec_small_without_class("x") == 0);
    {
        // The mode of a round for each text, process guard and runner guard (the logic of DSparkDrafter::spec_small_for).
        auto round_mode = [](const char* text, bool process_class, bool runner_class) {
            const int mode = spec_small_in_force(text, nullptr, process_class);
            return row_class_rule(mode, spec_small_needs_class(text, mode), runner_class, spec_small_without_class(text));
        };
        // "1": 16 with the class; without the class on the runner or in the process: class kept (as on main without the class)
        CHECK(round_mode("1", true, true) == 16 && round_mode("1", true, false) == 1 && round_mode("1", false, false) == 1 &&
              round_mode("1", false, true) == 1);
        // not set: 16 with the class, off without it
        CHECK(round_mode(nullptr, true, true) == 16 && round_mode(nullptr, true, false) == 0 && round_mode(nullptr, false, false) == 0);
        // "16" by name: no guard; "0": off
        CHECK(round_mode("16", true, false) == 16 && round_mode("16", false, false) == 16 && round_mode("0", true, true) == 0);
    }
    CHECK(spec_small_runner_drafts(0) == 3 && spec_small_runner_drafts(1) == 4 && spec_small_runner_drafts(16) == 7);
    CHECK(spec_small_markov_drafts(0) == 3 && spec_small_markov_drafts(1) == 3 && spec_small_markov_drafts(16) == 4);

    // time model: a line inside each class, the 16-row point, the stream and the context terms
    SmallCostModel m;
    CHECK(near(small_round_ms(m, false, 1, 4, 0.0f), m.keep8_base + 4 * m.keep8_row, 1e-3f));
    CHECK(near(small_round_ms(m, false, 1, 8, 0.0f), m.keep8_base + 8 * m.keep8_row, 1e-3f));
    CHECK(near(small_round_ms(m, false, 3, 12, 0.0f), m.keep15_base + 12 * m.keep15_row + 2 * m.stream_ms, 1e-3f));
    CHECK(near(small_round_ms(m, false, 3, 15, 30.0f), m.keep15_base + 15 * m.keep15_row + 2 * m.stream_ms + 30 * m.ctx_ms_per_k, 1e-3f));
    CHECK(near(small_round_ms(m, false, 2, 16, 0.0f), m.keep16_ms + m.stream_ms, 1e-3f));
    CHECK(near(small_round_ms(m, false, 2, 16, 0.0f, 2), m.keep16_ms + m.stream_ms + 2 * m.deep_stream_ms, 1e-3f));
    CHECK(near(small_round_ms(m, false, 3, 15, 0.0f, 3), small_round_ms(m, false, 3, 15, 0.0f)));   // no deep term below 16 rows
    CHECK(near(small_round_ms(m, false, 1, 8, 0.0f, -1), small_round_ms(m, false, 1, 8, 0.0f)));
    CHECK(near(small_round_ms(m, true, 1, 4, 0.0f), m.c16_base + 4 * m.c16_row, 1e-3f));
    CHECK(near(small_round_ms(m, true, 2, 16, 0.0f), m.c16_base + 8 * m.c16_row + 8 * m.c16_row_hi + m.stream_ms, 1e-3f));
    CHECK(near(small_round_ms(m, true, 3, 15, 0.0f, 3), m.c16_base + 8 * m.c16_row + 7 * m.c16_row_hi + 2 * m.stream_ms + 3 * m.deep_stream_ms, 1e-3f));
    // the measured points of the window c1 (2026-12-09), within 2 ms
    CHECK(std::fabs(small_round_ms(m, false, 1, 2, 0.0f) - 30.04f) < 2.0f && std::fabs(small_round_ms(m, false, 1, 8, 0.0f) - 61.94f) < 2.0f);
    CHECK(std::fabs(small_round_ms(m, false, 2, 8, 0.0f) - 64.61f) < 2.0f && std::fabs(small_round_ms(m, false, 3, 12, 0.0f) - 74.66f) < 2.0f);
    CHECK(std::fabs(small_round_ms(m, false, 3, 15, 0.0f) - 87.49f) < 2.0f && std::fabs(small_round_ms(m, false, 2, 16, 0.0f, 2) - 58.23f) < 2.0f);
    CHECK(std::fabs(small_round_ms(m, false, 3, 16, 0.0f, 3) - 64.23f) < 2.0f);
    // INK4060_ROWCLASS16: the rounds of the deployed build (w4-drule window w1, 20K context for each stream)
    {
        struct Pt { int n, rows, deep; float ms; };
        const Pt pts[] = {{1, 2, 0, 25.46f}, {1, 3, 0, 29.09f}, {1, 4, 0, 32.72f}, {1, 5, 0, 34.31f}, {1, 6, 0, 37.04f}, {1, 7, 0, 39.37f},
                          {1, 8, 0, 40.93f}, {2, 6, 0, 40.04f}, {2, 8, 0, 44.19f}, {2, 10, 2, 47.24f}, {2, 12, 2, 52.47f}, {2, 14, 2, 54.96f},
                          {2, 16, 2, 58.45f}, {3, 9, 0, 49.53f}, {3, 12, 0, 53.62f}, {3, 14, 2, 60.00f}, {3, 15, 3, 61.71f}, {3, 16, 3, 63.64f},
                          {4, 16, 0, 64.08f}};
        for (const Pt& q : pts) CHECK(std::fabs(small_round_ms(m, true, q.n, q.rows, 20.0f * q.n, q.deep) - q.ms) < 2.0f);
    }
    CHECK(near(small_round_ms(m, true, 1, 40, 0.0f), small_round_ms(m, true, 1, 16, 0.0f)));   // rows cut to the budget
    CHECK(near(small_round_ms(m, false, 0, 0, 0.0f), small_round_ms(m, false, 1, 1, 0.0f)));
    const SmallCostModel pm = parse_small_cost("1,2,3,4,5,6,7,8,9,0.5,11,12");
    CHECK(pm.keep8_base == 1.0f && pm.keep8_row == 2.0f && pm.keep15_base == 3.0f && pm.keep15_row == 4.0f && pm.keep16_ms == 5.0f);
    CHECK(pm.c16_base == 6.0f && pm.c16_row == 7.0f && pm.c16_row_hi == 8.0f && pm.stream_ms == 9.0f && pm.ctx_ms_per_k == 0.5f);
    CHECK(pm.deep_stream_ms == 11.0f);
    const SmallCostModel pd = parse_small_cost(",x,-1,44");
    CHECK(pd.keep8_base == m.keep8_base && pd.keep8_row == m.keep8_row && pd.keep15_base == m.keep15_base && pd.keep15_row == 44.0f);
    CHECK(parse_small_cost(nullptr).keep16_ms == m.keep16_ms && parse_small_cost("7").keep8_base == 7.0f);

    // settings
    const SmallRoundCfg c0 = small_round_cfg(1, false, 12, nullptr, nullptr);
    CHECK(c0.mode == 1 && !c0.c16 && c0.markov_rows == 12 && c0.min_rounds == 4 && c0.dwell == 2 && near(c0.fair, 0.05f));
    const SmallRoundCfg c1 = small_round_cfg(16, true, 16, "9", "0.2,0.3,0.5,6,0,0.07");
    CHECK(c1.mode == 16 && c1.c16 && c1.cost.keep8_base == 9.0f && near(c1.fair, 0.2f) && near(c1.gain_in, 0.3f));
    CHECK(near(c1.gain_out, 0.3f) && c1.min_rounds == 6 && c1.dwell == 1);   // gain_out <= gain_in, dwell >= 1
    CHECK(near(small_round_cfg(1, false, 12, nullptr, "3").fair, 1.0f));
    CHECK(near(small_round_cfg(1, false, 12, nullptr, "x,,0.02").gain_out, 0.02f));

    // deep shapes and the Markov head rows
    {
        int d[4] = {};
        CHECK(!spec_small_deep_shape(small_round_cfg(0, false, 16, nullptr, nullptr), 3, d));
        CHECK(!spec_small_deep_shape(c0, 2, d) && !spec_small_deep_shape(c0, 1, d) && !spec_small_deep_shape(c0, 4, d));
        CHECK(spec_small_deep_shape(c0, 3, d) && d[0] == 4 && d[1] == 4 && d[2] == 4);
        CHECK(!spec_small_deep_shape(small_round_cfg(1, false, 11, nullptr, nullptr), 3, d));
        const SmallRoundCfg b = small_round_cfg(16, false, 16, nullptr, nullptr);
        CHECK(spec_small_deep_shape(b, 2, d) && d[0] == 7 && d[1] == 7);
        CHECK(spec_small_deep_shape(b, 3, d) && d[0] == 5 && d[1] == 4 && d[2] == 4);
        CHECK(!spec_small_deep_shape(small_round_cfg(16, false, 12, nullptr, nullptr), 2, d));
        CHECK(!spec_small_deep_shape(small_round_cfg(16, false, 12, nullptr, nullptr), 3, d));
    }

    // rule of 3 streams, class kept: deep after min_rounds of evidence and `dwell` rounds; a weak stream stops it
    {
        SmallRoundCfg c = c0;
        c.cost = parse_small_cost("18.84,5.525,20.5,2.0");   // 15 rows cost 6 ms more than 12 rows
        PosAcceptEst good[3], weak;
        const PosAcceptEst* est[3] = {&good[0], &good[1], &good[2]};
        const int pos0[3] = {20000, 20000, 20000};
        SpecModeState st;
        int ns[3] = {};
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns) && ns[0] == 3 && ns[2] == 3 && st.streak == 0);   // no evidence
        for (int r = 0; r < 4; ++r) {
            for (PosAcceptEst& e : good) e.update(3, 3);
        }
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns) && st.streak == 1);
        CHECK(spec_small_plan(c, 3, est, pos0, &st, ns) && ns[0] == 4 && ns[1] == 4 && ns[2] == 4);
        CHECK(st.deep && st.switches == 1 && st.deep_rounds == 1 && st.streak == 0);
        CHECK(spec_small_plan(c, 3, est, pos0, &st, ns) && st.deep_rounds == 2 && st.switches == 1);
        for (int r = 0; r < 30; ++r) weak.update(4, 0);
        est[1] = &weak;
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns) && ns[1] == 3 && !st.deep && st.switches == 2);
        // a stream without evidence stops deep rounds that are on
        est[1] = &good[1];
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns));
        CHECK(spec_small_plan(c, 3, est, pos0, &st, ns));
        PosAcceptEst fresh;
        est[2] = &fresh;
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns) && st.switches == 4);
        // rows that cost too much: no deep round with the same estimates
        est[2] = &good[2];
        SmallRoundCfg dear = c0;
        dear.cost = parse_small_cost("18.84,5.525,20.5,9.0");
        SpecModeState st2;
        for (int r = 0; r < 6; ++r) CHECK(!spec_small_plan(dear, 3, est, pos0, &st2, ns));
        CHECK(st2.switches == 0 && st2.deep_rounds == 0);
        // 2 streams with the class kept: the round of today; the streak of the state is cleared
        st2.streak = 3;
        CHECK(!spec_small_plan(c, 2, est, pos0, &st2, ns) && ns[0] == 3 && ns[1] == 3 && st2.streak == 0);
    }

    // budget of 16 rows with the kernels of today: the 16-row round is not slower than the round of today, so the
    // deep shape is used at once and for every estimate
    {
        const SmallRoundCfg b = small_round_cfg(16, false, 16, nullptr, nullptr);
        PosAcceptEst weak[3];
        for (PosAcceptEst& e : weak) {
            for (int r = 0; r < 30; ++r) e.update(3, 0);
        }
        const PosAcceptEst* est[3] = {&weak[0], &weak[1], &weak[2]};
        const int pos0[3] = {1000, 1000, 1000};
        SpecModeState st;
        int ns[3] = {};
        CHECK(spec_small_plan(b, 2, est, pos0, &st, ns) && ns[0] == 7 && ns[1] == 7 && st.switches == 1);
        SpecModeState st3;
        CHECK(spec_small_plan(b, 3, est, pos0, &st3, ns) && ns[0] == 5 && ns[1] == 4 && ns[2] == 4);
        // INK4060_ROWCLASS16=1: 16 rows cost more than 8, so weak streams keep the round of today and good streams go deep
        const SmallRoundCfg k = small_round_cfg(16, true, 16, nullptr, nullptr);
        SpecModeState sk;
        for (int r = 0; r < 6; ++r) CHECK(!spec_small_plan(k, 2, est, pos0, &sk, ns) && ns[0] == 3);
        PosAcceptEst good[2];
        for (PosAcceptEst& e : good) {
            for (int r = 0; r < 30; ++r) e.update(7, 7);
        }
        const PosAcceptEst* eg[2] = {&good[0], &good[1]};
        CHECK(!spec_small_plan(k, 2, eg, pos0, &sk, ns));
        CHECK(spec_small_plan(k, 2, eg, pos0, &sk, ns) && ns[0] == 7 && ns[1] == 7);
        // the weak stream of a pair would lose more than `fair`: no deep round
        const PosAcceptEst* mix[2] = {&good[0], &weak[0]};
        SpecModeState sm;
        for (int r = 0; r < 6; ++r) CHECK(!spec_small_plan(k, 2, mix, pos0, &sm, ns));
    }

    // start estimate of a new stream
    {
        PosAcceptEst e;
        spec_small_seed(&e, 0.95f, 0.0f);
        CHECK(near(e.pooled(), 0.85f));
        spec_small_seed(&e, 0.95f, 32.0f);
        CHECK(near(e.pooled(), 0.90f));
        spec_small_seed(&e, 0.95f, 640.0f);
        CHECK(near(e.pooled(), 0.95f));
        spec_small_seed(&e, 0.10f, 640.0f);
        CHECK(near(e.pooled(), 0.5f));
        spec_small_seed(&e, 1.0f, 640.0f);
        CHECK(near(e.pooled(), 0.97f));
    }
    // values of a configuration field, and the fit of planned or fixed counts to the buffers
    CHECK(spec_small_norm(0) == 0 && spec_small_norm(1) == 1 && spec_small_norm(16) == 16 && spec_small_norm(5) == 0 && spec_small_norm(-1) == 0);
    CHECK(small_round_cfg(5, false, 12, nullptr, nullptr).mode == 0);
    {
        const int a[3] = {4, 4, 4}, b[2] = {7, 7}, c[3] = {5, 4, 4}, one[1] = {7}, zero[2] = {0, 3}, big[1] = {8};
        CHECK(spec_small_fits(a, 3, 4, 12) && !spec_small_fits(a, 3, 3, 12) && !spec_small_fits(a, 3, 4, 11));
        CHECK(spec_small_fits(b, 2, 7, 16) && !spec_small_fits(b, 2, 7, 12) && !spec_small_fits(b, 2, 6, 16));
        CHECK(spec_small_fits(c, 3, 7, 16) && !spec_small_fits(c, 3, 4, 16));
        CHECK(spec_small_fits(one, 1, 3, 0) && !spec_small_fits(big, 1, 7, 99) && !spec_small_fits(zero, 2, 7, 16) && !spec_small_fits(a, 0, 4, 12));
    }
    // class kept needs 12 and 15 rows in one row class: not with INK4060_MOE_M16_MIN_ROWS = 13..15
    {
        int d[4] = {};
        for (int cut : {13, 14, 15}) CHECK(!spec_small_deep_shape(small_round_cfg(1, false, 12, nullptr, nullptr, cut), 3, d));
        for (int cut : {2, 9, 12, 16, 33}) CHECK(spec_small_deep_shape(small_round_cfg(1, false, 12, nullptr, nullptr, cut), 3, d));
        CHECK(spec_small_deep_shape(small_round_cfg(16, false, 16, nullptr, nullptr, 14), 3, d) && d[0] == 5);   // budget 16: no class rule
    }
    // stay rule: deep rounds go on with a gain between gain_out and gain_in, and end below gain_out
    {
        SmallRoundCfg c = small_round_cfg(1, false, 12, "18.84,5.525,20.5,1.0", "0.5,0.10,0.02,0,1");
        PosAcceptEst e[3];
        for (PosAcceptEst& x : e) {
            for (int r = 0; r < 40; ++r) x.update(4, 4);
        }
        const PosAcceptEst* est[3] = {&e[0], &e[1], &e[2]};
        const int pos0[3] = {1000, 1000, 1000};
        SpecModeState st;
        int ns[3] = {};
        CHECK(spec_small_plan(c, 3, est, pos0, &st, ns) && st.deep);          // high acceptance: gain above gain_in
        c.cost = parse_small_cost("18.84,5.525,20.5,3.6");                      // rows cost more: gain about +7 %
        SpecModeState fresh;
        CHECK(!spec_small_plan(c, 3, est, pos0, &fresh, ns));                    // below gain_in: no start
        CHECK(spec_small_plan(c, 3, est, pos0, &st, ns) && st.switches == 1);    // above gain_out: deep rounds go on
        c.cost = parse_small_cost("18.84,5.525,0,10");                          // gain below gain_out
        CHECK(!spec_small_plan(c, 3, est, pos0, &st, ns) && st.switches == 2);
    }
    // fixed shapes of a measurement run
    {
        int ns[4] = {9, 9, 9, 9};
        CHECK(parse_small_fix(nullptr, ns) == 0 && parse_small_fix("", ns) == 0);
        CHECK(parse_small_fix("7", ns) == 1 && ns[0] == 7);
        CHECK(parse_small_fix("544", ns) == 3 && ns[0] == 5 && ns[1] == 4 && ns[2] == 4);
        CHECK(parse_small_fix("1234", ns) == 4 && ns[3] == 4);
        CHECK(parse_small_fix("12345", ns) == 0 && parse_small_fix("8", ns) == 0 && parse_small_fix("0", ns) == 0 && parse_small_fix("4x", ns) == 0);
    }
    const std::string mt = spec_small_metrics(16, 6, 7, 8);
    CHECK(mt.find("ink4060_spec_small_mode 16\n") != std::string::npos &&
          mt.find("ink4060_spec_small_deep2_rounds_total 6\n") != std::string::npos &&
          mt.find("ink4060_spec_small_deep3_rounds_total 7\n") != std::string::npos &&
          mt.find("ink4060_spec_small_switches_total 8\n") != std::string::npos);
    return 0;
}

// INK4060_DRAFT_CONF_RULE: confidence value, switch, calibration line, draft count of a step, rows of a round.
int test_conf_rule() {
    // scratch layout of the confidence parts: one value for each 32 vocabulary rows; 0 when the rule is off or the
    // parts of the draft do not fit in a buffer of one value for each vocabulary row
    CHECK(conf_part_step(true, 7, 200000) == 6250 && conf_part_step(true, 7, 200001) == 6251);
    CHECK(conf_part_step(false, 7, 200000) == 0);
    CHECK(conf_part_step(true, 1, 1) == 1 && conf_part_step(true, 2, 1) == 0);
    CHECK(conf_part_step(true, 7, 6) == 0 && conf_part_step(true, 7, 1) == 0);   // 7 parts of 1 value need 7 values
    CHECK(conf_part_step(true, 7, 7) == 1 && conf_part_step(true, 7, 8) == 1 && conf_part_step(true, 7, 32) == 1);
    CHECK(conf_part_step(true, 7, 33) == 2 && conf_part_step(true, 3, 9) == 1);
    CHECK(conf_part_step(true, 0, 100) == 0 && conf_part_step(true, -1, 100) == 0 && conf_part_step(true, 7, 0) == 0);
    // draft positions with a confidence value: at most kSpecMaxDrafts (a drafter block above 8 must not write after
    // the confidence arrays); the block of today (8) keeps its 7 drafts
    CHECK(conf_draft_limit(7) == 7 && conf_draft_limit(8) == kSpecMaxDrafts && conf_draft_limit(15) == kSpecMaxDrafts);
    CHECK(conf_draft_limit(1) == 1 && conf_draft_limit(0) == 0 && conf_draft_limit(-3) == 0 && kSpecMaxDrafts == 7);
    // confidence from block maxima: 1 / sum of exp(v - max)
    CHECK(draft_conf_from_blocks(nullptr, 4) == 0.0f);
    {
        const float one[1] = {3.0f};
        CHECK(draft_conf_from_blocks(one, 0) == 0.0f && near(draft_conf_from_blocks(one, 1), 1.0f));
        const float two[2] = {5.0f, 5.0f};
        CHECK(near(draft_conf_from_blocks(two, 2), 0.5f));
        const float v[4] = {-1.0f, 2.0f, 2.0f - std::log(3.0f), -40.0f};   // 1 + 1/3 + exp(-3), the last block is outside the span
        CHECK(near(draft_conf_from_blocks(v, 4), 1.0f / (1.0f + 1.0f / 3.0f + std::exp(-3.0f)), 1e-5f));
        const float far[3] = {30.0f, -30.0f, -30.0f};
        CHECK(draft_conf_from_blocks(far, 3) == 1.0f);
        const float edge[2] = {0.0f, -kConfLogitSpan};   // a block at the span is not in the sum
        CHECK(draft_conf_from_blocks(edge, 2) == 1.0f);
        const float bad[2] = {std::nanf(""), 1.0f};      // no finite sum: 0
        CHECK(draft_conf_from_blocks(bad, 2) == 0.0f);
        const float ninf[2] = {-INFINITY, -INFINITY};
        CHECK(draft_conf_from_blocks(ninf, 2) == 0.0f);
    }
    // switch text, master switch, row class
    CHECK(conf_rule_in_force("1", nullptr, true) == 1 && conf_rule_in_force("2", nullptr, true) == 2 && conf_rule_in_force("3", "0", true) == 3);
    CHECK(conf_rule_in_force("0", nullptr, true) == 0 && conf_rule_in_force("8", nullptr, true) == 0);
    // bit 2 (rounds of 4 streams) is not in the default; "4".."7" set it by name
    CHECK(conf_rule_in_force("4", nullptr, true) == 4 && conf_rule_in_force("7", nullptr, true) == 7 && conf_rule_in_force("7", nullptr, false) == 0);
    // Not set: the default is both bits with the row class, off without it and with the master switch.
    CHECK(conf_rule_in_force(nullptr, nullptr, true) == 3 && conf_rule_in_force(nullptr, "0", true) == 3);
    CHECK(conf_rule_in_force(nullptr, nullptr, false) == 0 && conf_rule_in_force(nullptr, "1", true) == 0);
    CHECK(conf_rule_in_force("11", nullptr, true) == 0 && conf_rule_in_force("", nullptr, true) == 0);
    CHECK(conf_rule_in_force("3", "1", true) == 0 && conf_rule_in_force("3", nullptr, false) == 0);
    // configuration text
    {
        const ConfRuleCfg d = conf_rule_cfg(15, nullptr, nullptr);
        CHECK(d.flags == 7 && near(d.base_ms, 22.0f) && near(d.row_ms, 2.36f) && d.min_drafts == 1 && d.odd_counts);
        const ConfRuleCfg c = conf_rule_cfg(1, "0.1,,0.3,x,2,0.6", "20,3,0.5,9");
        CHECK(c.flags == 1 && near(c.acc[0], 0.1f) && near(c.acc[1], d.acc[1]) && near(c.acc[2], 0.3f) && near(c.acc[3], d.acc[3]));
        CHECK(near(c.acc[4], d.acc[4]) && near(c.acc[5], 0.6f) && near(c.acc[8], d.acc[8]));   // "2" is above 1: not taken
        CHECK(near(c.base_ms, 20.0f) && near(c.row_ms, 3.0f) && near(c.ctx_ms_per_k, 0.5f));
        const ConfRuleCfg e = conf_rule_cfg(0, "", "-1,2");
        CHECK(e.flags == 0 && near(e.base_ms, d.base_ms) && near(e.row_ms, 2.0f));
        const ConfRuleCfg t = conf_rule_cfg(2, "0.5x,0.25", "30ms");   // text after a number: the item is not taken
        CHECK(t.flags == 2 && near(t.acc[0], d.acc[0]) && near(t.acc[1], 0.25f) && near(t.base_ms, d.base_ms));
    }
    // calibration line: the knot values, a line between them, cut at the ends
    {
        ConfRuleCfg c;
        for (int i = 0; i < kConfKnots; ++i) CHECK(near(conf_accept(c, c.knot[i]), c.acc[i], 1e-5f));
        for (int i = 1; i < kConfKnots; ++i) {
            CHECK(c.knot[i] > c.knot[i - 1] && c.acc[i] >= c.acc[i - 1]);
            CHECK(near(conf_accept(c, 0.5f * (c.knot[i - 1] + c.knot[i])), 0.5f * (c.acc[i - 1] + c.acc[i]), 1e-3f));
        }
        CHECK(near(conf_accept(c, -1.0f), c.acc[0]) && near(conf_accept(c, 2.0f), c.acc[kConfKnots - 1]));
        c.knot[3] = c.knot[2];   // a step: the value at the knot is that of the upper side of the step
        CHECK(near(conf_accept(c, c.knot[2]), c.acc[2], 1e-5f) && near(conf_accept(c, c.knot[3] + 1e-4f), c.acc[3], 1e-2f));
        ConfRuleCfg z;
        for (int i = 0; i < kConfKnots; ++i) z.knot[i] = 0.5f;   // all knots equal
        CHECK(near(conf_accept(z, 0.5f), z.acc[1]));
    }
    // draft count of a 1-stream step
    {
        ConfRuleCfg c;
        const float sure[7] = {1, 1, 1, 1, 1, 1, 1};
        CHECK(conf_draft_count(c, sure, 7, 20.0f) == 7 && conf_draft_count(c, sure, 5, 20.0f) == 5 && conf_draft_count(c, sure, 9, 0.0f) == 7);
        const float none[7] = {0, 0, 0, 0, 0, 0, 0};
        CHECK(conf_draft_count(c, none, 7, 20.0f) == 1 && conf_draft_count(c, none, 0, 20.0f) == 1);
        const float brk[7] = {1, 1, 1, 0.05f, 1, 1, 1};   // the chain breaks at position 4: 3 drafts
        CHECK(conf_draft_count(c, brk, 7, 20.0f) == 3);
        ConfRuleCfg m3 = c;
        m3.min_drafts = 3;
        CHECK(conf_draft_count(m3, none, 7, 20.0f) == 3 && conf_draft_count(m3, none, 2, 20.0f) == 2);
        ConfRuleCfg flat = c;   // rows without cost: all drafts with a chance stay
        flat.row_ms = 0.0f;
        const float half[7] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        CHECK(conf_draft_count(flat, half, 7, 0.0f) == 7);
        ConfRuleCfg dear = c;   // a row that costs as much as the step: one draft
        dear.row_ms = 1000.0f;
        CHECK(conf_draft_count(dear, half, 7, -5.0f) == 1);
    }
    // rows of a round of 2 and 3 streams
    {
        ConfRuleCfg c;
        SmallCostModel m;
        const int ns2[2] = {7, 7};
        float cf[4][kSpecMaxDrafts] = {};
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 1.0f;
        int keep[4] = {};
        CHECK(conf_trim_round(c, m, 2, ns2, cf, 40.0f, keep) == 14 && keep[0] == 7 && keep[1] == 7);
        for (int i = 0; i < kSpecMaxDrafts; ++i) cf[1][i] = 0.0f;   // stream 1 has no chance: its first draft only
        CHECK(conf_trim_round(c, m, 2, ns2, cf, 40.0f, keep) == 8 && keep[0] == 7 && keep[1] == 1);
        cf[0][2] = 0.0f;   // stream 0 breaks at position 3: 2 drafts, the next odd count is 3
        CHECK(conf_trim_round(c, m, 2, ns2, cf, 40.0f, keep) == 4 && keep[0] == 3 && keep[1] == 1);
        ConfRuleCfg ex = c;
        ex.odd_counts = false;
        CHECK(conf_trim_round(ex, m, 2, ns2, cf, 40.0f, keep) == 3 && keep[0] == 2 && keep[1] == 1);
        const int ns3[3] = {5, 4, 4};
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 1.0f;
        CHECK(conf_trim_round(c, m, 3, ns3, cf, 60.0f, keep) == 13 && keep[0] == 5 && keep[1] == 4 && keep[2] == 4);
        cf[2][1] = 0.0f;   // stream 2 breaks at position 2: 1 draft; an even count of 4 drafts stays 4 (the limit of the stream)
        CHECK(conf_trim_round(c, m, 3, ns3, cf, 60.0f, keep) == 10 && keep[0] == 5 && keep[1] == 4 && keep[2] == 1);
        ConfRuleCfg m2 = c;
        m2.min_drafts = 2;
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 0.0f;
        const int ns1[2] = {1, 7};
        CHECK(conf_trim_round(m2, m, 2, ns1, cf, 0.0f, keep) == 4 && keep[0] == 1 && keep[1] == 3);   // 2 drafts, next odd count 3
        const int nsb[1] = {9};   // draft counts and stream counts outside the range are cut
        CHECK(conf_trim_round(c, m, 0, nsb, cf, 0.0f, keep) == 1 && keep[0] == 1);
    }
    // rows of a round of 4 streams (bit 2)
    {
        ConfRuleCfg c;
        const int ns4[4] = {3, 3, 3, 3};
        float cf[4][kSpecMaxDrafts] = {};
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 1.0f;
        int keep[4] = {};
        // all drafts sure: the round of today
        CHECK(conf_trim_round4(c, 4, ns4, cf, 80.0f, keep) == 12 && keep[0] == 3 && keep[1] == 3 && keep[2] == 3 && keep[3] == 3);
        // stream 1 has no chance after its first draft, stream 3 no chance at all: 1 draft each (a stream keeps 1 draft)
        cf[1][1] = 0.0f;
        for (int i = 0; i < kSpecMaxDrafts; ++i) cf[3][i] = 0.0f;
        CHECK(conf_trim_round4(c, 4, ns4, cf, 80.0f, keep) == 8 && keep[0] == 3 && keep[1] == 1 && keep[2] == 3 && keep[3] == 1);
        // no stream has a chance: 8 rows
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 0.0f;
        CHECK(conf_trim_round4(c, 4, ns4, cf, 0.0f, keep) == 4 && keep[0] == 1 && keep[3] == 1);
        // each count is possible without odd_counts: stream 0 breaks at position 3
        ConfRuleCfg ex = c;
        ex.odd_counts = false;
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 1.0f;
        cf[0][2] = 0.0f;
        CHECK(conf_trim_round4(ex, 4, ns4, cf, 80.0f, keep) == 11 && keep[0] == 2 && keep[1] == 3);
        // the 16-row limit: 4 streams with 7 sure drafts each get 12 drafts (3 for each stream by odd steps)
        const int ns7[4] = {7, 7, 7, 7};
        for (int s = 0; s < 4; ++s) for (int i = 0; i < kSpecMaxDrafts; ++i) cf[s][i] = 1.0f;
        CHECK(conf_trim_round4(c, 4, ns7, cf, 80.0f, keep) == 12 && keep[0] + keep[1] + keep[2] + keep[3] + 4 == 16);
        // a row that costs more than the round gains: 1 draft for each stream
        ConfRuleCfg hi = c;
        hi.r4_row_ms = 1e5f;
        CHECK(conf_trim_round4(hi, 4, ns4, cf, 80.0f, keep) == 4);
        // counts outside the range are cut; INK4060_DRAFT_CONF4_COST
        const int nsb[1] = {9};
        CHECK(conf_trim_round4(c, 0, nsb, cf, 0.0f, keep) == 7 && keep[0] == 7);
        const ConfRuleCfg k = conf_rule_cfg(7, nullptr, nullptr, "30.5,2.5,9");
        CHECK(k.flags == 7 && k.r4_base_ms == 30.5f && k.r4_row_ms == 2.5f && k.base_ms == 22.0f);
        const ConfRuleCfg k0 = conf_rule_cfg(4, nullptr, nullptr, "x,-1");
        CHECK(k0.flags == 4 && k0.r4_base_ms == 28.0f && k0.r4_row_ms == 1.81f);
    }
    const std::string mt = conf_rule_metrics(3, 5, 6, 7, 8);
    CHECK(mt.find("ink4060_draft_conf_rule 3\n") != std::string::npos && mt.find("ink4060_draft_conf_steps_total 5\n") != std::string::npos &&
          mt.find("ink4060_draft_conf_drafts_cut_total 6\n") != std::string::npos &&
          mt.find("ink4060_draft_conf_fused_stream_rounds_total 7\n") != std::string::npos &&
          mt.find("ink4060_draft_conf_fused_drafts_cut_total 8\n") != std::string::npos);
    return 0;
}

}  // namespace

// engine/row_class.hpp: "one row class for decode launches of 1..16 rows is in force", each input alone, the text
// rules of the switches, the value in force of a rule, the start line of the server.
int test_row_class_guard() {
    const RowClassInputs prod;   // the defaults = the production configuration
    CHECK(one_row_class(prod) && row_class_split(prod) == nullptr);
    struct Case {
        void (*set)(RowClassInputs&);
        const char* name;
    };
    const Case cases[] = {
        {[](RowClassInputs& i) { i.reference_kernels = true; }, "INK4060_REFERENCE_KERNELS"},
        {[](RowClassInputs& i) { i.rowclass16 = false; }, "INK4060_ROWCLASS16"},
        {[](RowClassInputs& i) { i.moe16_m16 = false; }, "INK4060_MOE16"},
        {[](RowClassInputs& i) { i.attn_tc_mode = 0; }, "INK4060_ATTN_TC_DECODE"},
        {[](RowClassInputs& i) { i.attn_tc_mode = 6; }, "INK4060_ATTN_TC_DECODE"},
        {[](RowClassInputs& i) { i.attn_tc_mode = -1; }, "INK4060_ATTN_TC_DECODE"},
        {[](RowClassInputs& i) { i.attn_fast = false; }, "INK4060_ATTN_FAST"},
        {[](RowClassInputs& i) { i.single_graph = false; }, "INK4060_SINGLE_GRAPH"},
        {[](RowClassInputs& i) { i.multi_verify_graph = 2; }, "INK4060_MULTI_VERIFY_GRAPH"},
        {[](RowClassInputs& i) { i.multi_verify_graph = 3; }, "INK4060_MULTI_VERIFY_GRAPH"},
        {[](RowClassInputs& i) { i.cuda_graph = false; }, "CUDA graphs off"},
        {[](RowClassInputs& i) { i.kv_global_k3v3 = false; }, "global KV layout (not k3v3)"},
        {[](RowClassInputs& i) { i.kv_vram_only = false; }, "host KV slab"},
        {[](RowClassInputs& i) { i.heads_3_per_kv = false; }, "attention heads (not 3 for each KV head)"},
        {[](RowClassInputs& i) { i.sm89 = false; }, "device (not compute capability 8.9)"},
        {[](RowClassInputs& i) { i.dense_q6 = false; }, "dense tensors (not Q6_G32)"},
        {[](RowClassInputs& i) { i.experts_tc = false; }, "experts (MXFP8)"},
        {[](RowClassInputs& i) { i.loop_gate_batch = false; }, "loop gate shape"},
    };
    for (const Case& c : cases) {
        RowClassInputs in;
        c.set(in);
        CHECK(!one_row_class(in));
        CHECK(row_class_split(in) != nullptr && std::strcmp(row_class_split(in), c.name) == 0);
    }
    // Values that keep the class: each odd tensor-core mode, eager fused rounds with device step meta.
    for (int mode : {1, 3, 5, 7}) {
        RowClassInputs in;
        in.attn_tc_mode = mode;
        CHECK(one_row_class(in));
    }
    {
        RowClassInputs in;
        in.multi_verify_graph = 0;
        CHECK(one_row_class(in));
        in.rowclass16 = false;   // the first input that splits gives the name
        in.sm89 = false;
        CHECK(std::strcmp(row_class_split(in), "INK4060_ROWCLASS16") == 0);
    }
    // text rules of the switches
    CHECK(row_class_switch_on(nullptr) && row_class_switch_on("1") && row_class_switch_on("") && !row_class_switch_on("0") && !row_class_switch_on("0x"));
    CHECK(row_class_moe16_m16(nullptr) && row_class_moe16_m16("m16") && row_class_moe16_m16("x"));
    CHECK(!row_class_moe16_m16("verify") && !row_class_moe16_m16("prefill"));
    CHECK(row_class_multi_verify_graph(nullptr) == 1 && row_class_multi_verify_graph("0") == 0 && row_class_multi_verify_graph("2") == 2);
    // value in force of a rule for one round
    CHECK(row_class_rule(16, true, true) == 16 && row_class_rule(16, true, false) == 0);
    CHECK(row_class_rule(16, false, false) == 16 && row_class_rule(3, false, true) == 3 && row_class_rule(0, true, true) == 0);
    // with a value for rounds without the class (the class-kept mode of INK4060_SPEC_SMALL=1)
    CHECK(row_class_rule(16, true, false, 1) == 1 && row_class_rule(16, true, true, 1) == 16 && row_class_rule(16, false, false, 1) == 16);
    // start line of the server
    CHECK(draft_rules_start_line(16, 3, nullptr) ==
          "[SCHED] draft rules in force: INK4060_SPEC_SMALL=16 INK4060_DRAFT_CONF_RULE=3 | one row class for decode launches of 1..16 rows: yes");
    CHECK(draft_rules_start_line(0, 0, "INK4060_MOE16") ==
          "[SCHED] draft rules in force: INK4060_SPEC_SMALL=0 INK4060_DRAFT_CONF_RULE=0 | one row class for decode launches of 1..16 rows: no (INK4060_MOE16)");
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--replay") == 0) return run_replay(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--replay-http") == 0) return run_replay_http(argv[2]);
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--replay FILE | --replay-http FILE]\n", argv[0]);
        return 2;
    }
    if (test_ngram_and_ns() != 0) return 1;
    if (test_depth_switch() != 0) return 1;
    if (test_row_class_and_chunks() != 0) return 1;
    if (test_hist() != 0) return 1;
    if (test_estimator() != 0) return 1;
    if (test_cost_model() != 0) return 1;
    if (test_allocator() != 0) return 1;
    if (test_plan_round() != 0) return 1;
    if (test_scratch() != 0) return 1;
    if (test_lookup() != 0) return 1;
    if (test_bounded_rule() != 0) return 1;
    if (test_round_glue() != 0) return 1;
    if (test_graph_budget() != 0) return 1;
    if (test_small_rule() != 0) return 1;
    if (test_conf_rule() != 0) return 1;
    if (test_row_class_guard() != 0) return 1;
    std::printf("[PASS] draft policy: depth switch, row classes, histogram, estimator, cost model, allocator, scratch sizes, "
                "prompt lookup, bounded depth rule, fused round glue, graph byte budget, rule of 2 and 3 streams, confidence rule\n");
    return 0;
}
