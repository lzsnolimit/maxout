// CPU tests of the scheduler interleave policy (src/server/sched_policy.hpp).
#include "server/sched_policy.hpp"

#include <cstdio>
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
// Model of the loop: `iters` iterations with one decoder (round of round_ms) and one job in prefill (chunk of
// chunk_ms). Returns the number of prefill passes; *max_gap = most decode rounds between two passes.
int run_loop(const SchedPolicy& p, int iters, double round_ms, double chunk_ms, int* max_gap) {
    SchedGateState g{};
    int passes = 0, gap = 0;
    *max_gap = 0;
    for (int i = 0; i < iters; ++i) {
        const bool open = sched_prefill_gate_open(p, g, 1, round_ms);
        ++gap;   // the decode round of this iteration
        if (open) {
            ++passes;
            if (gap > *max_gap) *max_gap = gap;
            gap = 0;
        }
        sched_gate_after_iteration(g, open, open ? chunk_ms : 0.0, true, round_ms);
    }
    return passes;
}
}  // namespace

int main() {
    // switch texts
    CHECK(sched_policy_int(nullptr, 7, 1, 64) == 7);
    CHECK(sched_policy_int("", 7, 1, 64) == 7);
    CHECK(sched_policy_int("abc", 7, 1, 64) == 7);
    CHECK(sched_policy_int("4x", 7, 1, 64) == 7);
    CHECK(sched_policy_int("4", 7, 1, 64) == 4);
    CHECK(sched_policy_int("0", 7, 1, 64) == 1);
    CHECK(sched_policy_int("999", 7, 1, 64) == 64);
    CHECK(sched_policy_int("-3", 0, 0, 95) == 0);
    {
        const SchedPolicy d = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(d.decode_rounds == 1 && d.decode_pct == 0 && d.short_first == 0 && d.pf_burst == 1);
        CHECK(!d.gated() && !d.any());
        CHECK(sched_policy_text(d) == "rounds=1 pct=0 short=0 burst=1");
        const SchedPolicy p = sched_policy_parse("4", "50", "2048", "3", "0");
        CHECK(p.decode_rounds == 4 && p.decode_pct == 50 && p.short_first == 2048 && p.pf_burst == 3);
        CHECK(p.gated() && p.any());
        CHECK(sched_policy_text(p) == "rounds=4 pct=50 short=2048 burst=3");
        // the master switch gives the defaults
        const SchedPolicy r = sched_policy_parse("4", "50", "2048", "3", "1");
        CHECK(!r.any() && r.decode_rounds == 1 && r.pf_burst == 1);
        // the master switch text has the rule of the kernels: atoi(text) != 0
        CHECK(sched_reference_forced("1") && sched_reference_forced("2") && sched_reference_forced("-1"));
        CHECK(sched_reference_forced("1x") && sched_reference_forced(" 3") && sched_reference_forced("01"));
        CHECK(!sched_reference_forced(nullptr) && !sched_reference_forced("") && !sched_reference_forced("0"));
        CHECK(!sched_reference_forced("00") && !sched_reference_forced("on") && !sched_reference_forced("x1"));
        for (const char* on : {"2", "-1", "1x", "7"}) {
            const SchedPolicy r2 = sched_policy_parse("4", "50", "2048", "3", on, "2", "8");
            CHECK(!r2.any() && r2.decode_rounds == 1 && r2.decode_pct == 0 && r2.short_first == 0 && r2.pf_burst == 1);
            CHECK(r2.pf_width == 0 && r2.queue_rounds == 1);
            CHECK(!sched_policy_from_text("rounds=3 pct=20 short=100 burst=2 width=2 qrounds=16", on).any());
        }
        for (const char* off : {"0", "", "off", "00"}) {
            const SchedPolicy k2 = sched_policy_parse("4", "50", "2048", "3", off, "2", "8");
            CHECK(k2.decode_rounds == 4 && k2.decode_pct == 50 && k2.short_first == 2048 && k2.pf_burst == 3);
            CHECK(k2.pf_width == 2 && k2.queue_rounds == 8);
            CHECK(sched_policy_from_text("width=2 qrounds=16", off).pf_width == 2);
        }
        // each switch alone
        CHECK(sched_policy_parse("2", nullptr, nullptr, nullptr, nullptr).gated());
        CHECK(sched_policy_parse(nullptr, "10", nullptr, nullptr, nullptr).gated());
        const SchedPolicy s = sched_policy_parse(nullptr, nullptr, "100", nullptr, nullptr);
        CHECK(!s.gated() && s.any());
        const SchedPolicy b = sched_policy_parse(nullptr, nullptr, nullptr, "2", nullptr);
        CHECK(!b.gated() && b.any());
    }
    {
        const SchedPolicy t = sched_policy_from_text("rounds=3 short=1500 junk burst=2 other=9", nullptr);
        CHECK(t.decode_rounds == 3 && t.decode_pct == 0 && t.short_first == 1500 && t.pf_burst == 2);
        const SchedPolicy e = sched_policy_from_text("", nullptr);
        CHECK(!e.any());
        const SchedPolicy u = sched_policy_from_text("pct=25", nullptr);
        CHECK(u.decode_pct == 25 && u.decode_rounds == 1);
        CHECK(!sched_policy_from_text("rounds=3", "1").any());
        CHECK(sched_policy_from_text("quantum=256 rounds=2", nullptr).decode_rounds == 2);   // unknown key: no effect
        CHECK(!sched_policy_from_text("quantum=256 tail=17", nullptr).any());
        CHECK(sched_policy_from_text("rounds=2 rounds=5", nullptr).decode_rounds == 5);      // the last one wins
        // INK4060_PF_SELF: 0..2; not a part of any(); off under the master switch; in the text only when set
        const SchedPolicy sf = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1");
        CHECK(sf.pf_self == 1 && !sf.any() && sched_policy_text(sf) == "rounds=1 pct=0 short=0 burst=1 self=1");
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "7").pf_self == 2);
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, nullptr, "1", nullptr, nullptr, "2").pf_self == 0);
        CHECK(sched_policy_from_text("self=2 burst=2", nullptr).pf_self == 2 && sched_policy_from_text("self=2", "1").pf_self == 0);
        CHECK(sched_policy_from_text("rounds=2", nullptr).pf_self == 0);
        CHECK(!sched_pf_self_now(SchedPolicy{}, 0) && sched_pf_self_now(sf, 0) && !sched_pf_self_now(sf, 1));
        CHECK(sched_pf_self_now(sched_policy_from_text("self=2", nullptr), 3));
        CHECK(sched_policy_from_text("rounds= burst=3", nullptr).decode_rounds == 1);        // empty value: default
        CHECK(sched_policy_from_text("rounds= burst=3", nullptr).pf_burst == 3);
        const SchedPolicy all = sched_policy_parse("7", "30", "999", "5", nullptr);
        const SchedPolicy back = sched_policy_from_text(sched_policy_text(all), nullptr);
        CHECK(back.decode_rounds == 7 && back.decode_pct == 30 && back.short_first == 999 && back.pf_burst == 5);
    }
    // gate: the default policy is always open; no decoder is always open
    {
        SchedPolicy d{};
        SchedGateState g{};
        CHECK(sched_prefill_gate_open(d, g, 3, 60.0));
        SchedPolicy k4{};
        k4.decode_rounds = 4;
        CHECK(sched_prefill_gate_open(k4, g, 0, 60.0));
        CHECK(!sched_prefill_gate_open(k4, g, 1, 60.0));
        g.rounds_since_pf = 2;
        CHECK(!sched_prefill_gate_open(k4, g, 1, 60.0));
        g.rounds_since_pf = 3;
        CHECK(sched_prefill_gate_open(k4, g, 1, 60.0));
    }
    // pct rule, direct
    {
        SchedPolicy p95{};
        p95.decode_pct = 95;
        SchedGateState g{};
        CHECK(sched_prefill_gate_open(p95, g, 1, 60.0));   // no earlier pass: nothing to pay for
        g.last_pf_pass_ms = 100.0;                          // need 1900 ms of decode
        g.decode_ms_since_pf = 1800.0;
        CHECK(!sched_prefill_gate_open(p95, g, 1, 60.0));
        CHECK(sched_prefill_gate_open(p95, g, 1, 100.0));
        CHECK(sched_prefill_gate_open(p95, g, 0, 0.0));
        SchedPolicy both{};
        both.decode_rounds = 3;
        both.decode_pct = 50;
        SchedGateState h{};
        CHECK(!sched_prefill_gate_open(both, h, 1, 60.0));  // rounds rule first, with no earlier pass
        h.rounds_since_pf = 2;
        CHECK(sched_prefill_gate_open(both, h, 1, 60.0));
    }
    // gate state
    {
        SchedGateState g{};
        sched_gate_after_iteration(g, false, 0.0, true, 60.0);
        sched_gate_after_iteration(g, false, 0.0, true, 70.0);
        CHECK(g.rounds_since_pf == 2 && g.decode_ms_since_pf == 130.0 && g.last_pf_pass_ms == 0.0);
        sched_gate_after_iteration(g, false, 0.0, false, 0.0);   // an iteration with no model work
        CHECK(g.rounds_since_pf == 2 && g.decode_ms_since_pf == 130.0);
        sched_gate_after_iteration(g, true, 400.0, true, 60.0);
        CHECK(g.rounds_since_pf == 0 && g.decode_ms_since_pf == 0.0 && g.last_pf_pass_ms == 400.0);
    }
    // loop model: k rounds for each pass
    {
        int gap = 0;
        SchedPolicy d{};
        CHECK(run_loop(d, 40, 60.0, 400.0, &gap) == 40 && gap == 1);
        SchedPolicy k4{};
        k4.decode_rounds = 4;
        CHECK(run_loop(k4, 40, 60.0, 400.0, &gap) == 10 && gap == 4);
        // pct 50: decode time between two passes >= the time of the pass (400 ms / 60 ms -> 7 rounds); the first
        // pass has no earlier pass to pay for
        SchedPolicy p50{};
        p50.decode_pct = 50;
        const int passes = run_loop(p50, 71, 60.0, 400.0, &gap);
        CHECK(gap == 7 && passes == 11);
        // pct 20: 400 * 20 / 80 = 100 ms -> 2 rounds
        SchedPolicy p20{};
        p20.decode_pct = 20;
        (void)run_loop(p20, 41, 60.0, 400.0, &gap);
        CHECK(gap == 2);
        // rounds and pct together: the larger demand wins
        SchedPolicy both{};
        both.decode_rounds = 10;
        both.decode_pct = 20;
        (void)run_loop(both, 50, 60.0, 400.0, &gap);
        CHECK(gap == 10);
    }
    // short-turn-first pick
    {
        SchedPolicy s{};
        CHECK(sched_short_pick(s, {100, 200}) == kNoShortJob);   // off
        s.short_first = 2048;
        CHECK(sched_short_pick(s, {}) == kNoShortJob);
        CHECK(sched_short_pick(s, {0, -5, 4000}) == kNoShortJob);
        CHECK(sched_short_pick(s, {4000, 530, 0, 1200}) == 1);
        CHECK(sched_short_pick(s, {2048, 2049}) == 0);
        CHECK(sched_short_pick(s, {700, 700, 600, 600}) == 2);   // tie: the lower index
    }
    // passes of an iteration
    {
        SchedPolicy b{};
        CHECK(sched_prefill_passes(b, true, 2) == 1);
        b.pf_burst = 4;
        CHECK(sched_prefill_passes(b, true, 2) == 4);
        CHECK(sched_prefill_passes(b, true, 0) == 1);    // no decoder: each iteration is a prefill pass already
        CHECK(sched_prefill_passes(b, false, 2) == 1);   // gate closed
        b.pf_burst = 0;
        CHECK(sched_prefill_passes(b, true, 2) == 1);
    }
    // INK4060_SCHED_PF_WIDTH and INK4060_SCHED_QUEUE_ROUNDS: switch texts
    {
        const SchedPolicy d = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(d.pf_width == 0 && d.queue_rounds == 1 && !d.any());
        const SchedPolicy w = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, "0", "2", nullptr);
        CHECK(w.pf_width == 2 && w.queue_rounds == 1 && w.any() && !w.gated());
        CHECK(sched_policy_text(w) == "rounds=1 pct=0 short=0 burst=1 width=2");
        const SchedPolicy q = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, "", "8");
        CHECK(q.pf_width == 0 && q.queue_rounds == 8 && q.any() && !q.gated());
        CHECK(sched_policy_text(q) == "rounds=1 pct=0 short=0 burst=1 qrounds=8");
        const SchedPolicy lim = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, "9", "999");
        CHECK(lim.pf_width == 4 && lim.queue_rounds == 64);
        CHECK(sched_policy_text(lim) == "rounds=1 pct=0 short=0 burst=1 width=4 qrounds=64");
        const SchedPolicy low = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, "-1", "0");
        CHECK(low.pf_width == 0 && low.queue_rounds == 1 && !low.any());
        // the master switch gives the defaults
        const SchedPolicy r = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, "1", "2", "8");
        CHECK(r.pf_width == 0 && r.queue_rounds == 1 && !r.any());
        // policy line
        const SchedPolicy t = sched_policy_from_text("width=2 qrounds=16 rounds=3", nullptr);
        CHECK(t.pf_width == 2 && t.queue_rounds == 16 && t.decode_rounds == 3 && t.pf_burst == 1);
        CHECK(sched_policy_text(t) == "rounds=3 pct=0 short=0 burst=1 width=2 qrounds=16");
        const SchedPolicy t0 = sched_policy_from_text("rounds=2", nullptr);
        CHECK(t0.pf_width == 0 && t0.queue_rounds == 1);
        const SchedPolicy tr = sched_policy_from_text("width=2 qrounds=16", "1");
        CHECK(!tr.any());
    }
    // INK4060_SCHED_QUEUE_ROUNDS: the gate
    {
        SchedPolicy q{};
        q.queue_rounds = 4;
        CHECK(sched_gate_rounds(q, false) == 1);
        CHECK(sched_gate_rounds(q, true) == 4);
        SchedGateState g{};
        // no request waits: the loop of today
        CHECK(sched_prefill_gate_open(q, g, 1, 40.0));
        CHECK(sched_prefill_gate_open(q, g, 1, 40.0, false));
        // a request waits and a stream decodes: 4 rounds for each pass
        CHECK(!sched_prefill_gate_open(q, g, 1, 40.0, true));
        CHECK(sched_prefill_gate_open(q, g, 0, 40.0, true));   // no decoder: nothing to wait for
        int passes = 0, gap = 0, max_gap = 0;
        for (int i = 0; i < 40; ++i) {
            const bool open = sched_prefill_gate_open(q, g, 1, 40.0, true);
            ++gap;
            if (open) {
                ++passes;
                if (gap > max_gap) max_gap = gap;
                gap = 0;
            }
            sched_gate_after_iteration(g, open, open ? 400.0 : 0.0, true, 40.0);
        }
        CHECK(passes == 10 && max_gap == 4);
        // the wait ends: the next iteration is a prefill pass again
        CHECK(sched_prefill_gate_open(q, g, 1, 40.0, false));
        // the larger of the two round counts applies while a request waits
        SchedPolicy both{};
        both.decode_rounds = 6;
        both.queue_rounds = 4;
        CHECK(sched_gate_rounds(both, true) == 6 && sched_gate_rounds(both, false) == 6);
        both.queue_rounds = 9;
        CHECK(sched_gate_rounds(both, true) == 9 && sched_gate_rounds(both, false) == 6);
        // with the share rule: the rounds first, then the share
        SchedPolicy mix{};
        mix.queue_rounds = 2;
        mix.decode_pct = 50;
        SchedGateState h{};
        h.last_pf_pass_ms = 400.0;
        h.rounds_since_pf = 1;
        h.decode_ms_since_pf = 40.0;
        CHECK(!sched_prefill_gate_open(mix, h, 1, 40.0, true));   // 80 ms of 400 ms
        h.decode_ms_since_pf = 380.0;
        CHECK(sched_prefill_gate_open(mix, h, 1, 40.0, true));
    }
    // INK4060_SCHED_PF_WIDTH: the jobs of a pass
    {
        typedef std::vector<char> V;
        SchedPolicy w{};
        // off: each job in prefill runs
        CHECK(sched_pf_width_pick(w, {}, {}) == V{});
        CHECK(sched_pf_width_pick(w, {30000, 0, 800, -4}, {}) == (V{1, 0, 1, 0}));
        w.pf_width = 2;
        // not more jobs than the width: all run
        CHECK(sched_pf_width_pick(w, {30000, 0, 800}, {0, 0, 0}) == (V{1, 0, 1}));
        CHECK(sched_pf_width_pick(w, {0, 0}, {}) == (V{0, 0}));
        // 4 long prompts: the two with the least tokens left
        CHECK(sched_pf_width_pick(w, {30000, 29000, 31000, 28000}, {0, 0, 0, 0}) == (V{0, 1, 0, 1}));
        // a tie: the lower index
        CHECK(sched_pf_width_pick(w, {30000, 30000, 30000}, {}) == (V{1, 1, 0}));
        // a short turn goes before the long prompts; a decoder (0) takes no part
        CHECK(sched_pf_width_pick(w, {30000, 0, 29000, 836}, {0, 0, 0, 0}) == (V{0, 0, 1, 1}));
        // a job held for kPfWidthMaxHeld passes runs in addition; one pass less does not
        CHECK(sched_pf_width_pick(w, {30000, 900, 800}, {kPfWidthMaxHeld - 1, 0, 0}) == (V{0, 1, 1}));
        CHECK(sched_pf_width_pick(w, {30000, 900, 800}, {kPfWidthMaxHeld, 0, 0}) == (V{1, 1, 1}));
        CHECK(sched_pf_width_pick(w, {30000, 900, 800, 0}, {kPfWidthMaxHeld + 3}) == (V{1, 1, 1, 0}));
        w.pf_width = 1;
        CHECK(sched_pf_width_pick(w, {500, 400, 0, 300}, {}) == (V{0, 0, 0, 1}));
        w.pf_width = 4;
        CHECK(sched_pf_width_pick(w, {5, 4, 3, 2, 1}, {}) == (V{0, 1, 1, 1, 1}));
        // model of the loop: 3 long jobs and width 2; the held job gets a chunk each kPfWidthMaxHeld + 1 passes
        // while the two others stay shorter, so it cannot wait without limit
        w.pf_width = 2;
        std::vector<int> rem = {400000, 300000, 300000}, held = {0, 0, 0};
        int chunks0 = 0;
        for (int pass = 0; pass < 90; ++pass) {
            const V take = sched_pf_width_pick(w, rem, held);
            for (size_t i = 0; i < rem.size(); ++i) {
                if (take[i]) {
                    held[i] = 0;
                    rem[i] -= 1024;
                    chunks0 += (i == 0) ? 1 : 0;
                } else {
                    ++held[i];
                }
            }
        }
        CHECK(chunks0 == 10);
    }
    std::printf("[PASS] scheduler interleave policy\n");
    return 0;
}
