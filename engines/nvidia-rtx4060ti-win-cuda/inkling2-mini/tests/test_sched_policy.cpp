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
    CHECK(sched_policy_quantum(256, 1024) == 256);
    CHECK(sched_policy_quantum(300, 1024) == 256);
    CHECK(sched_policy_quantum(127, 1024) == 0);
    CHECK(sched_policy_quantum(1024, 1024) == 0);
    CHECK(sched_policy_quantum(2048, 1024) == 0);
    CHECK(sched_policy_quantum(896, 1024) == 896);
    CHECK(sched_policy_quantum(0, 1024) == 0);
    {
        const SchedPolicy d = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1024);
        CHECK(d.decode_rounds == 1 && d.decode_pct == 0 && d.short_first == 0 && d.pf_quantum == 0 && d.pf_burst == 1);
        CHECK(!d.gated() && !d.any());
        CHECK(sched_policy_text(d) == "rounds=1 pct=0 short=0 quantum=0 burst=1 tail=0");
        const SchedPolicy p = sched_policy_parse("4", "50", "2048", "256", "3", "0", 1024);
        CHECK(p.decode_rounds == 4 && p.decode_pct == 50 && p.short_first == 2048 && p.pf_quantum == 256 && p.pf_burst == 3);
        CHECK(p.gated() && p.any());
        CHECK(sched_policy_text(p) == "rounds=4 pct=50 short=2048 quantum=256 burst=3 tail=0");
        // the master switch gives the defaults
        const SchedPolicy r = sched_policy_parse("4", "50", "2048", "256", "3", "1", 1024);
        CHECK(!r.any() && r.decode_rounds == 1 && r.pf_burst == 1);
        // each switch alone
        CHECK(sched_policy_parse("2", nullptr, nullptr, nullptr, nullptr, nullptr, 1024).gated());
        CHECK(sched_policy_parse(nullptr, "10", nullptr, nullptr, nullptr, nullptr, 1024).gated());
        const SchedPolicy s = sched_policy_parse(nullptr, nullptr, "100", nullptr, nullptr, nullptr, 1024);
        CHECK(!s.gated() && s.any());
        const SchedPolicy q = sched_policy_parse(nullptr, nullptr, nullptr, "512", nullptr, nullptr, 1024);
        CHECK(!q.gated() && q.any() && q.pf_quantum == 512);
        const SchedPolicy b = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, "2", nullptr, 1024);
        CHECK(!b.gated() && b.any());
        const SchedPolicy tm = sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, "17");
        CHECK(!tm.gated() && tm.any() && tm.tail_min == 17);
        CHECK(!sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, "1", 1024, "17").any());
        // tail and quantum together: the final chunk must fit in one chunk of the quantum
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, "128", nullptr, nullptr, 1024, "113").tail_min == 113);
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, "128", nullptr, nullptr, 1024, "114").tail_min == 0);
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, "256", nullptr, nullptr, 1024, "17").tail_min == 17);
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1024, "600").tail_min == 0);
        // the quantum is off for a server chunk that is not larger
        CHECK(sched_policy_parse(nullptr, nullptr, nullptr, "512", nullptr, nullptr, 512).pf_quantum == 0);
    }
    {
        const SchedPolicy t = sched_policy_from_text("rounds=3 short=1500 junk burst=2 other=9", nullptr, 1024);
        CHECK(t.decode_rounds == 3 && t.decode_pct == 0 && t.short_first == 1500 && t.pf_quantum == 0 && t.pf_burst == 2);
        const SchedPolicy e = sched_policy_from_text("", nullptr, 1024);
        CHECK(!e.any());
        const SchedPolicy u = sched_policy_from_text("pct=25 quantum=384", nullptr, 1024);
        CHECK(u.decode_pct == 25 && u.pf_quantum == 384 && u.decode_rounds == 1);
        CHECK(!sched_policy_from_text("rounds=3", "1", 1024).any());
        CHECK(sched_policy_from_text(sched_policy_text(t), nullptr, 1024).short_first == 1500);
        CHECK(sched_policy_from_text("tail=17", nullptr, 1024).tail_min == 17);
        CHECK(sched_policy_from_text("rounds=2 rounds=5", nullptr, 1024).decode_rounds == 5);   // the last one wins
        CHECK(sched_policy_from_text("rounds= burst=3", nullptr, 1024).decode_rounds == 1);     // empty value: default
        CHECK(sched_policy_from_text("rounds= burst=3", nullptr, 1024).pf_burst == 3);
        {
            const SchedPolicy all = sched_policy_parse("7", "30", "999", "384", "5", nullptr, 1024, "40");
            const SchedPolicy back = sched_policy_from_text(sched_policy_text(all), nullptr, 1024);
            CHECK(back.decode_rounds == 7 && back.decode_pct == 30 && back.short_first == 999 && back.pf_quantum == 384 &&
                  back.pf_burst == 5 && back.tail_min == 40);
        }
        CHECK(sched_policy_from_text("tail=17 rounds=2", nullptr, 1024).decode_rounds == 2);
    }
    // least rows of the final chunk and the position of the last checkpoint
    CHECK(sched_policy_tail_min(0, 1024) == 0);
    CHECK(sched_policy_tail_min(16, 1024) == 0);
    CHECK(sched_policy_tail_min(17, 1024) == 17);
    CHECK(sched_policy_tail_min(512, 1024) == 512);
    CHECK(sched_policy_tail_min(513, 1024) == 0);
    CHECK(sched_policy_tail_min(300, 512) == 0);
    for (int total = 1; total <= 200; ++total) {
        // as before: the last block boundary before the last token
        CHECK(sched_last_checkpoint_pos(total, 0, 16) == ((total - 1) / 16) * 16);
        const int pos = sched_last_checkpoint_pos(total, 17, 16);
        CHECK(pos % 16 == 0 && pos >= 0);
        if (total >= 17) {
            CHECK(total - pos >= 17 && total - pos <= 32);
        } else {
            CHECK(pos == 0);
        }
    }
    CHECK(sched_last_checkpoint_pos(12770, 0, 16) == 12768);
    CHECK(sched_last_checkpoint_pos(12770, 17, 16) == 12752);
    CHECK(sched_last_checkpoint_pos(12768, 0, 16) == 12752);
    CHECK(sched_last_checkpoint_pos(12768, 17, 16) == 12736);
    CHECK(sched_last_checkpoint_pos(0, 0, 16) == 0);
    CHECK(sched_last_checkpoint_pos(0, 17, 16) == 0);
    for (int tm = 17; tm <= 512; tm += 33) {
        for (int total = tm; total <= tm + 2100; total += 7) {
            const int pos = sched_last_checkpoint_pos(total, tm, 16);
            CHECK(pos % 16 == 0 && total - pos >= tm && total - pos <= tm + 15);
        }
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
    // The chunks of the short-turn-first rule are not given to the gate state (the caller passes the gated pass
    // only): with one short request in each third iteration the long prefill still gets its pass.
    {
        SchedPolicy k4{};
        k4.decode_rounds = 4;
        SchedGateState g{};
        int passes = 0;
        for (int i = 0; i < 40; ++i) {
            const bool open = sched_prefill_gate_open(k4, g, 1, 60.0);
            passes += open ? 1 : 0;
            sched_gate_after_iteration(g, open, open ? 400.0 : 0.0, true, 60.0);   // short steps of i % 3 == 0: not passed
        }
        CHECK(passes == 10);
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
    // chunk size of an iteration
    {
        SchedPolicy q{};
        q.pf_quantum = 256;
        CHECK(sched_prefill_chunk(q, 1024, 0) == 1024);
        CHECK(sched_prefill_chunk(q, 1024, 2) == 256);
        CHECK(sched_prefill_chunk(SchedPolicy{}, 1024, 2) == 1024);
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
    std::printf("[PASS] scheduler interleave policy\n");
    return 0;
}
