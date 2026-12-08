// CPU tests of the deeper-speculation policy (src/engine/draft_policy.hpp, src/engine/spec_scratch.hpp).
//   ink4060_test_draft_policy                 unit tests
//   ink4060_test_draft_policy --replay FILE   offline replay of the row allocator on recorded acceptance sequences
//                                             (tests/data/spec_solo_seq.txt) against fixed draft counts
#include "engine/draft_policy.hpp"
#include "engine/spec_scratch.hpp"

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
    PosAcceptEst est[kSpecMaxStreams];
    const PosAcceptEst* estp[kSpecMaxStreams] = {&est[0], &est[1], &est[2], &est[3]};
    int d[kSpecMaxStreams] = {}, last[kSpecMaxStreams] = {-1, -1, -1, -1}, pos0[kSpecMaxStreams];
    float ctx[kSpecMaxStreams];
    for (int s = 0; s < kSpecMaxStreams; ++s) {
        pos0[s] = static_cast<int>(run.ctx_k * 1000.0f);
        ctx[s] = 1e-3f * static_cast<float>(pos0[s]);
    }
    for (size_t i = 0; i < rounds; ++i) {
        if (fixed == 0) spec_plan_round(cfg, n, estp, pos0, d);   // the code of DSparkDrafter::speculative_step_multi
        else std::fill(d, d + n, fixed);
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

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--replay") == 0) return run_replay(argv[2]);
    if (argc != 1) {
        std::fprintf(stderr, "usage: %s [--replay FILE]\n", argv[0]);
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
    std::printf("[PASS] draft policy: depth switch, row classes, histogram, estimator, cost model, allocator, scratch sizes\n");
    return 0;
}
