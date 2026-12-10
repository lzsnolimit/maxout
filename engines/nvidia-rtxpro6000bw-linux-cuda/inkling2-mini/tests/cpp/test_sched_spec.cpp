// Speculative rounds behind the scheduler (src/sched/real_engine_spec.hpp): the round logic SpecRounds with a
// fake core that gives several tokens per round, alone and behind the scheduler. No device code.
//
// The fake core is a model with a fixed greedy chain: the token after a context is a hash of all tokens of the
// context. Its draft step gives the true next 7 tokens with faults at fixed places, and a verify row after a
// wrong draft gives the token of the wrong context (as a real verify round does). The core throws
// std::logic_error when a call breaks a rule of BatchEngine (run not at the position of the slot, rows of a slot
// not adjacent, commit without verify, a call between verify and commit, closed slot).
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_test.hpp"
#include "sched/real_engine_spec.hpp"
#include "sched/scheduler.hpp"

using namespace mx;

namespace {

constexpr int kV = 64;   // vocabulary of the fake

uint64_t mixh(uint64_t h, int32_t t) { return splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(t)) + 0x51ULL)); }
int32_t next_of(uint64_t h) { return static_cast<int32_t>(splitmix64(h) % kV); }

struct FakeCore {
    struct Row {
        int slot;
        int32_t token;
    };
    struct Slot {
        bool open = false;
        int64_t pos = 0;      // committed positions
        uint64_t h = 7;       // hash of the committed tokens
    };
    std::vector<Slot> slots;
    int fault_mod = 3;        // draft j of a step is wrong when (position + j) % fault_mod == fault_at; 0: no fault
    int fault_at = 1;
    bool pending = false;     // a verify round without its commit
    std::vector<Row> v_rows;
    std::vector<std::pair<int, int>> v_runs;   // first row, rows
    std::vector<float> logits;
    double clock = 0;
    // Call records.
    int draft_calls = 0, verify_calls = 0, commit_calls = 0, plain_calls = 0;
    std::vector<int> last_draft_slots, last_plain_slots, last_run_rows, last_keep;

    explicit FakeCore(int n) : slots(static_cast<size_t>(n)) {}
    Slot& at(int s) {
        if (s < 0 || s >= static_cast<int>(slots.size()) || !slots[static_cast<size_t>(s)].open) throw std::logic_error("fake core: slot not open");
        return slots[static_cast<size_t>(s)];
    }
    void no_pending() const {
        if (pending) throw std::logic_error("fake core: call between verify and commit");
    }
    void open(int s) {
        no_pending();
        slots.at(static_cast<size_t>(s)) = Slot{true, 0, 7};
    }
    void close(int s) {
        no_pending();
        slots.at(static_cast<size_t>(s)) = Slot{};
    }
    // Prefill: commits the tokens; returns the first generated token.
    int32_t prefill(int s, const int32_t* ids, int n) {
        no_pending();
        Slot& sl = at(s);
        for (int i = 0; i < n; ++i) sl.h = mixh(sl.h, ids[i]);
        sl.pos += n;
        return next_of(sl.h);
    }

    int64_t position(int s) { return at(s).pos; }
    int vocab() { return kV; }
    double now_ms() { return clock += 1.0; }
    void draft_step(const int32_t* sl, const int32_t* anchors, int S, int32_t* out) {
        no_pending();
        ++draft_calls;
        last_draft_slots.assign(sl, sl + S);
        for (int i = 0; i < S; ++i) {
            const Slot& s = at(sl[i]);
            uint64_t h = mixh(s.h, anchors[i]);
            for (int j = 0; j < 7; ++j) {
                int32_t t = next_of(h);
                if (fault_mod > 0 && (s.pos + j) % fault_mod == fault_at) t = (t + 1) % kV;   // a wrong draft
                out[i * 7 + j] = t;
                h = mixh(h, t);   // the draft model goes on from its own token
            }
        }
    }
    void verify_round(const Row* rows, int R, int32_t* greedy_out) {
        no_pending();
        ++verify_calls;
        v_rows.assign(rows, rows + R);
        v_runs.clear();
        last_run_rows.clear();
        std::map<int, int> seen;
        for (int i = 0; i < R;) {
            int j = i;
            while (j < R && rows[j].slot == rows[i].slot) ++j;
            if (seen.count(rows[i].slot)) throw std::logic_error("fake core: rows of a slot are not adjacent");
            seen[rows[i].slot] = 1;
            if (j - i > 8) throw std::logic_error("fake core: run above 8 rows");
            uint64_t h = at(rows[i].slot).h;
            for (int k = i; k < j; ++k) {
                h = mixh(h, rows[k].token);
                greedy_out[k] = next_of(h);
            }
            v_runs.push_back({i, j - i});
            last_run_rows.push_back(j - i);
            i = j;
        }
        pending = true;
    }
    void commit_round(const int* keep, int runs) {
        if (!pending) throw std::logic_error("fake core: commit without verify");
        if (runs != static_cast<int>(v_runs.size())) throw std::logic_error("fake core: wrong run count");
        ++commit_calls;
        last_keep.assign(keep, keep + runs);
        for (int r = 0; r < runs; ++r) {
            if (keep[r] < 0 || keep[r] > v_runs[static_cast<size_t>(r)].second) throw std::logic_error("fake core: keep out of range");
            Slot& s = at(v_rows[static_cast<size_t>(v_runs[static_cast<size_t>(r)].first)].slot);
            for (int k = 0; k < keep[r]; ++k) s.h = mixh(s.h, v_rows[static_cast<size_t>(v_runs[static_cast<size_t>(r)].first + k)].token);
            s.pos += keep[r];
        }
        pending = false;
    }
    const float* plain_round(const Row* rows, int R) {
        no_pending();
        ++plain_calls;
        last_plain_slots.clear();
        logits.assign(static_cast<size_t>(R) * kV, 0.0f);
        for (int i = 0; i < R; ++i) {
            Slot& s = at(rows[i].slot);
            s.h = mixh(s.h, rows[i].token);
            s.pos += 1;
            last_plain_slots.push_back(rows[i].slot);
            // The greedy token has the largest logit; the others have a spread so that a sampler has a choice.
            for (int v = 0; v < kV; ++v) logits[static_cast<size_t>(i) * kV + static_cast<size_t>(v)] = static_cast<float>(splitmix64(s.h + static_cast<uint64_t>(v)) % 100) * 0.01f;
            logits[static_cast<size_t>(i) * kV + static_cast<size_t>(next_of(s.h))] = 2.0f;
        }
        return logits.data();
    }
};

// The true greedy chain of a prompt: n generated tokens.
std::vector<int32_t> chain(const std::vector<int32_t>& prompt, int n) {
    uint64_t h = 7;
    for (int32_t t : prompt) h = mixh(h, t);
    std::vector<int32_t> o;
    for (int i = 0; i < n; ++i) {
        o.push_back(next_of(h));
        h = mixh(h, o.back());
    }
    return o;
}

// Engine of the scheduler on the fake core, with the round logic under test.
class FakeSpecEngine : public Engine {
public:
    explicit FakeSpecEngine(int n) : core(n), rounds(core) {}
    int32_t prefill_chunk(const PrefillChunk& c) override {
        if (c.pos0 == 0) core.open(c.slot);
        if (c.pos0 != core.position(c.slot)) throw std::logic_error("prefill_chunk: position gap");
        const int32_t t = core.prefill(c.slot, c.ids, c.n);
        return c.last ? t : -1;
    }
    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) override { rounds.decode_round(rows, out); }
    void release(int slot) override {
        core.close(slot);
        ++releases;
    }
    FakeCore core;
    SpecRounds<FakeCore> rounds;
    int releases = 0;
};

struct Probe {
    std::vector<int32_t> toks;
    bool finished = false;
    FinishInfo fi;
    int stop_after = 0;
    int32_t stop_token = -1;
};

std::vector<int32_t> prompt_of(int len, int32_t base) {
    std::vector<int32_t> v;
    for (int i = 0; i < len; ++i) v.push_back((base + i * 5) % kV);
    return v;
}

std::shared_ptr<StreamRequest> req(Probe& p, const std::vector<int32_t>& prompt, int max_tokens) {
    auto r = std::make_shared<StreamRequest>();
    r->prompt = prompt;
    r->max_tokens = max_tokens;
    r->on_token = [&p](int32_t t) {
        p.toks.push_back(t);
        return !((p.stop_after > 0 && static_cast<int>(p.toks.size()) >= p.stop_after) || t == p.stop_token);
    };
    r->on_finish = [&p](const FinishInfo& fi) {
        p.finished = true;
        p.fi = fi;
    };
    return r;
}

SchedConfig spec_cfg(int streams, int max_new) {
    SchedConfig sc;
    sc.max_streams = streams;
    sc.max_new_per_row = max_new;
    sc.chunk_tokens = 4;
    return sc;
}

// Runs one slot of the bare round logic to n tokens with a fixed max_new; returns the tokens and the rounds.
std::vector<int32_t> run_bare(FakeCore& core, SpecRounds<FakeCore>& sr, int slot, const std::vector<int32_t>& prompt, int n, int max_new, int* rounds_out,
                              int max_run = 8) {
    core.open(slot);
    std::vector<int32_t> got{core.prefill(slot, prompt.data(), static_cast<int>(prompt.size()))};
    int rounds = 0;
    while (static_cast<int>(got.size()) < n) {
        DecodeRow r;
        r.slot = slot;
        r.token = got.back();
        r.pos = static_cast<int64_t>(prompt.size() + got.size()) - 1;
        r.max_new = std::min(max_new, n - static_cast<int>(got.size()));
        std::vector<std::vector<int32_t>> out;
        sr.decode_round({r}, out);
        CHECK(out.size() == 1 && !out[0].empty() && static_cast<int>(out[0].size()) <= r.max_new);
        CHECK(core.last_keep.size() == 1 && core.last_keep[0] == static_cast<int>(out[0].size()));
        CHECK(core.last_run_rows.size() == 1 && core.last_run_rows[0] == std::min(max_run, r.max_new));
        CHECK(!core.pending);
        got.insert(got.end(), out[0].begin(), out[0].end());
        CHECK(core.position(slot) == static_cast<int64_t>(prompt.size() + got.size()) - 1);
        ++rounds;
    }
    core.close(slot);
    if (rounds_out) *rounds_out = rounds;
    return got;
}

}  // namespace

int main() {
    // The greedy rule of a row.
    {
        SamplingParams g, t, p, f;
        t.temperature = 0.7f;
        p.presence_penalty = 0.5f;
        f.top_p = 0.9f;
        f.top_k = 40;
        CHECK(spec_row_is_greedy(nullptr) && spec_row_is_greedy(&g));
        CHECK(!spec_row_is_greedy(&t) && !spec_row_is_greedy(&p));
        CHECK(spec_row_is_greedy(&f));   // a filter at temperature 0 does not change the greedy token
    }

    // One stream, bare logic: the tokens are the greedy chain for every fault pattern of the draft model, and
    // the number of rounds follows the faults (no fault: 8 tokens per round; all drafts wrong: 1 per round).
    {
        const std::vector<int32_t> prompt = prompt_of(9, 3);
        const std::vector<int32_t> want = chain(prompt, 41);
        struct Case {
            int mod, at, max_new;
        };
        for (const Case c : {Case{3, 1, 8}, Case{0, 0, 8}, Case{1, 0, 8}, Case{5, 4, 8}, Case{3, 1, 4}, Case{0, 0, 2}, Case{3, 1, 1}}) {
            FakeCore core(2);
            core.fault_mod = c.mod;
            core.fault_at = c.at;
            SpecRounds<FakeCore> sr(core);
            int rounds = 0;
            const std::vector<int32_t> got = run_bare(core, sr, 1, prompt, 41, c.max_new, &rounds);
            CHECK(got == want);
            if (c.mod == 0) CHECK(rounds == (40 + c.max_new - 1) / c.max_new);   // every draft kept
            if (c.mod == 1) CHECK(rounds == 40);                                 // every first draft wrong
            if (c.max_new == 1) CHECK(rounds == 40 && core.draft_calls == 0);    // a run of 1 row needs no draft step
            const SpecRoundStats& st = sr.stats();
            CHECK(st.emitted == 40 && st.stream_rounds == static_cast<uint64_t>(rounds) && st.verify_rounds == st.rounds && st.plain_rounds == 0);
            CHECK(st.accepted + st.stream_rounds == st.emitted);
            uint64_t hs = 0, hk = 0;
            for (int k = 0; k < 8; ++k) {
                hs += st.kept_hist[k];
                hk += st.kept_hist[k] * static_cast<uint64_t>(k);
            }
            CHECK(hs == st.stream_rounds && hk == st.accepted);
            CHECK(st.verify_ms > 0 && st.commit_ms > 0);
            const std::string line = spec_stats_line(st);
            CHECK(line.find("spec_stats: rounds=" + std::to_string(rounds)) == 0 && line.find("emitted=40") != std::string::npos && line.back() == ']');
        }
        CHECK(spec_stats_line(SpecRoundStats{}).find("tokens_per_stream_round=0.000") != std::string::npos);
    }

    // The run length setting (idea A3-1): the same tokens for every length; a run has at most that many rows.
    {
        const std::vector<int32_t> prompt = prompt_of(7, 11);
        const std::vector<int32_t> want = chain(prompt, 33);
        for (int run = 1; run <= 8; ++run) {
            FakeCore core(1);
            core.fault_mod = 0;   // every draft is right: a round gives `run` tokens
            SpecRounds<FakeCore> sr(core);
            CHECK(sr.max_run() == 0);
            sr.set_max_run(run);
            CHECK(sr.max_run() == run);
            int rounds = 0;
            CHECK(run_bare(core, sr, 0, prompt, 33, 8, &rounds, run) == want);
            CHECK(rounds == (32 + run - 1) / run);
            CHECK(sr.stats().verify_rows == 32 && (run > 1 || core.draft_calls == 0));
        }
        FakeCore core(1);
        SpecRounds<FakeCore> sr(core);
        CHECK_THROWS(sr.set_max_run(-1));
        CHECK_THROWS(sr.set_max_run(9));
        CHECK(sr.max_run() == 0);
        // The rule (max_run 0): 8 rows below 16,384 positions; from there 64 rows per round for the streams at
        // long context, 4 to 8 rows per stream. A fixed length wins over the rule.
        CHECK(sr.run_for(0, 16) == 8 && sr.run_for(16383, 16) == 8 && sr.run_for(16384, 16) == 4 && sr.run_for(90000, 16) == 4);
        CHECK(sr.run_for(90000, 8) == 8 && sr.run_for(90000, 1) == 8 && sr.run_for(90000, 0) == 8 && sr.run_for(90000, 9) == 7);
        CHECK(sr.run_for(90000, 12) == 5 && sr.run_for(90000, 13) == 4 && sr.run_for(90000, 64) == 4);
        sr.set_max_run(6);
        CHECK(sr.run_for(0, 16) == 6 && sr.run_for(90000, 16) == 6);
        sr.set_max_run(0);
        // 16 streams at long context in one round: 4 rows each; the same round with 8 streams: 8 rows each;
        // a stream at short context in the same round keeps 8 rows and does not count.
        for (int n : {16, 8}) {
            FakeCore c2(17);
            c2.fault_mod = 0;
            SpecRounds<FakeCore> s2(c2);
            std::vector<DecodeRow> rr;
            const std::vector<int32_t> sp = prompt_of(5, 2);
            for (int sl = 0; sl <= n; ++sl) {
                c2.open(sl);
                DecodeRow r;
                r.slot = sl;
                r.token = c2.prefill(sl, sp.data(), 5);
                if (sl < n) c2.slots[static_cast<size_t>(sl)].pos = 20000 + sl;   // long context (the fake needs only the position)
                r.pos = c2.position(sl);
                r.max_new = 8;
                rr.push_back(r);
            }
            std::vector<std::vector<int32_t>> o2;
            s2.decode_round(rr, o2);
            std::vector<int> want_rows(static_cast<size_t>(n), n == 16 ? 4 : 8);
            want_rows.push_back(8);
            CHECK(c2.last_run_rows == want_rows);
            CHECK(o2[0].size() == static_cast<size_t>(n == 16 ? 4 : 8) && o2[static_cast<size_t>(n)].size() == 8);
        }
        // A stream that passes position 16,384 inside its output: with a fixed budget of 4 rows at long context
        // (the rule gives 8 rows to a single stream) the run goes from 8 rows to 4 rows, same tokens.
        std::vector<int32_t> lp(16384 - 20);
        for (size_t i = 0; i < lp.size(); ++i) lp[i] = static_cast<int32_t>((i * 7 + 3) % kV);
        const std::vector<int32_t> lw = chain(lp, 60);
        core.fault_mod = 0;
        core.open(0);
        std::vector<int32_t> got{core.prefill(0, lp.data(), static_cast<int>(lp.size()))};
        std::vector<int> run_rows;
        while (got.size() < 60) {
            DecodeRow r;
            r.slot = 0;
            r.token = got.back();
            r.pos = static_cast<int64_t>(lp.size() + got.size()) - 1;
            r.max_new = static_cast<int>(std::min<size_t>(r.pos >= SpecRounds<FakeCore>::kLongPos ? 4 : 8, 60 - got.size()));
            std::vector<std::vector<int32_t>> out;
            sr.decode_round({r}, out);
            run_rows.push_back(core.last_run_rows[0]);
            got.insert(got.end(), out[0].begin(), out[0].end());
        }
        CHECK(got == lw);
        // positions of the anchors: 16364, 16372, 16380 (8 rows each), then 16388 and later (4 rows; the last run 3).
        CHECK(run_rows == std::vector<int>({8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 3}));
    }

    // A round with greedy rows and rows that are not greedy: one verify round for the greedy rows (a draft step
    // only for the rows that can give more than one token), then one plain round for the others with the host sampler.
    {
        FakeCore core(4);
        SpecRounds<FakeCore> sr(core);
        SamplingParams hot;
        hot.temperature = 0.9f;
        hot.seed = 5;
        SamplingParams pen;
        pen.repetition_penalty = 1.3f;
        std::vector<DecodeRow> rows;
        std::vector<std::vector<int32_t>> prompts;
        for (int s = 0; s < 4; ++s) {
            prompts.push_back(prompt_of(5 + s, 10 * s + 1));
            core.open(s);
            DecodeRow r;
            r.slot = s;
            r.token = core.prefill(s, prompts.back().data(), static_cast<int>(prompts.back().size()));
            r.pos = static_cast<int64_t>(prompts.back().size());
            r.max_new = s == 3 ? 1 : 8;
            r.sample_salt = 1;
            rows.push_back(r);
        }
        rows[1].sp = &hot;
        rows[2].sp = &pen;
        std::vector<std::vector<int32_t>> out;
        sr.decode_round(rows, out);
        CHECK(core.verify_calls == 1 && core.commit_calls == 1 && core.plain_calls == 1 && core.draft_calls == 1);
        CHECK(core.last_draft_slots == std::vector<int>({0}));           // slot 3 has max_new 1
        CHECK(core.last_run_rows == std::vector<int>({8, 1}));
        CHECK(core.last_plain_slots == std::vector<int>({1, 2}));
        CHECK(out.size() == 4 && out[1].size() == 1 && out[2].size() == 1 && out[3].size() == 1 && !out[0].empty());
        const std::vector<int32_t> w0 = chain(prompts[0], 9), w2 = chain(prompts[2], 2), w3 = chain(prompts[3], 2);
        CHECK(std::vector<int32_t>(w0.begin() + 1, w0.begin() + 1 + static_cast<long>(out[0].size())) == out[0]);
        CHECK(out[2][0] == w2[1] && out[3][0] == w3[1]);   // a greedy row with a penalty: the plain round gives the greedy token
        CHECK(out[1][0] >= 0 && out[1][0] < kV);
        CHECK(core.position(0) == 5 + static_cast<int64_t>(out[0].size()) && core.position(1) == 7 && core.position(3) == 9);
        const SpecRoundStats& st = sr.stats();
        CHECK(st.rounds == 1 && st.plain_rows == 2 && st.stream_rounds == 2 && st.verify_rows == 9 && st.plain_ms > 0);
        // The sampled row gives the same token in a round of its own (same seed and salt) on a new core.
        FakeCore c2(4);
        SpecRounds<FakeCore> s2(c2);
        c2.open(1);
        DecodeRow r = rows[1];
        (void)c2.prefill(1, prompts[1].data(), static_cast<int>(prompts[1].size()));
        std::vector<std::vector<int32_t>> o2;
        s2.decode_round({r}, o2);
        CHECK(o2[0] == out[1] && c2.verify_calls == 0 && c2.plain_calls == 1);
    }

    // Broken calls.
    {
        FakeCore core(3);
        SpecRounds<FakeCore> sr(core);
        std::vector<std::vector<int32_t>> out;
        CHECK_THROWS(sr.decode_round({}, out));
        const std::vector<int32_t> p = prompt_of(4, 2);
        DecodeRow a, b;
        for (int s = 0; s < 2; ++s) {
            core.open(s);
            (s == 0 ? a : b).token = core.prefill(s, p.data(), 4);
        }
        a.slot = 0;
        b.slot = 1;
        a.pos = b.pos = 4;
        a.max_new = b.max_new = 8;
        CHECK_THROWS(sr.decode_round({b, a}, out));   // not ascending
        CHECK_THROWS(sr.decode_round({a, a}, out));   // not distinct
        DecodeRow g = a;
        g.pos = 5;
        CHECK_THROWS(sr.decode_round({g}, out));      // position gap
        g = a;
        g.max_new = 0;
        CHECK_THROWS(sr.decode_round({g}, out));
        g = a;
        g.slot = 2;
        CHECK_THROWS(sr.decode_round({g}, out));      // closed slot
        CHECK(core.verify_calls == 0 && !core.pending);
        sr.decode_round({a, b}, out);                 // the state is still good
        CHECK(out.size() == 2 && out[0] == out[1]);   // same prompt, same tokens
    }

    // Behind the scheduler: a request alone, with 15 other streams, and with one token per row gives the same
    // tokens; max_tokens is exact; the usage counts the delivered tokens.
    {
        const std::vector<int32_t> prompt = prompt_of(11, 4);
        const std::vector<int32_t> want = chain(prompt, 37);
        for (int mode = 0; mode < 3; ++mode) {
            FakeSpecEngine eng(16);
            CountingKvPool pool(100000);
            Scheduler s(spec_cfg(16, mode == 2 ? 1 : 8), eng, pool);
            Probe a;
            std::vector<Probe> others(15);
            s.submit(req(a, prompt, 37));
            if (mode == 1)
                for (int i = 0; i < 15; ++i) s.submit(req(others[static_cast<size_t>(i)], prompt_of(3 + i, 20 + i), 5 + 3 * i));
            bool all = false;
            while (!all) {
                s.step();
                all = a.finished;
                if (mode == 1)
                    for (const Probe& o : others) all = all && o.finished;
            }
            CHECK(a.toks == want);
            CHECK(a.fi.reason == FinishReason::Length && a.fi.completion_tokens == 37 && a.fi.prompt_tokens == 11);
            if (mode == 1)
                for (int i = 0; i < 15; ++i) {
                    const Probe& o = others[static_cast<size_t>(i)];
                    CHECK(o.toks == chain(prompt_of(3 + i, 20 + i), 5 + 3 * i) && o.fi.completion_tokens == 5 + 3 * i);
                }
            const SchedCounters c = s.counters();
            const SpecRoundStats& st = eng.rounds.stats();
            CHECK(static_cast<uint64_t>(c.decode_tokens) == st.emitted && static_cast<uint64_t>(c.rows) == st.stream_rounds);
            if (mode != 1) CHECK(mode == 2 ? c.rounds == 36 : c.rounds < 36);
            CHECK(eng.releases == (mode == 1 ? 16 : 1) && pool.tokens_free() == 100000 && !eng.core.pending);
        }
    }

    // End inside a round: a stop at token k (stop string or end token) ends the stream with k tokens, though the
    // engine made more in that round; the slot is released and the next request on the slot runs right.
    {
        const std::vector<int32_t> prompt = prompt_of(6, 9);
        const std::vector<int32_t> want = chain(prompt, 30);
        for (int k = 2; k <= 12; ++k) {
            FakeSpecEngine eng(1);
            eng.core.fault_mod = 0;   // 8 tokens per round: a stop at k = 2..8 is inside the first round
            CountingKvPool pool(1000);
            Scheduler s(spec_cfg(1, 8), eng, pool);
            Probe a, b;
            a.stop_after = k;
            s.submit(req(a, prompt, 30));
            s.submit(req(b, prompt, 30));
            while (!a.finished || !b.finished) s.step();
            CHECK(a.fi.reason == FinishReason::Stop && a.fi.completion_tokens == k && static_cast<int>(a.toks.size()) == k);
            CHECK(std::vector<int32_t>(want.begin(), want.begin() + k) == a.toks);
            CHECK(b.toks == want && b.fi.reason == FinishReason::Length);
            CHECK(eng.releases == 2 && pool.tokens_free() == 1000);
        }
        // The same with a token as the end mark (the 5th token of the chain).
        FakeSpecEngine eng(1);
        eng.core.fault_mod = 0;
        CountingKvPool pool(1000);
        Scheduler s(spec_cfg(1, 8), eng, pool);
        Probe a;
        a.stop_token = want[4];
        s.submit(req(a, prompt, 30));
        while (!a.finished) s.step();
        size_t first = 0;
        while (want[first] != want[4]) ++first;
        CHECK(a.fi.reason == FinishReason::Stop && a.toks.size() == first + 1 && a.fi.completion_tokens == static_cast<int64_t>(first) + 1);
    }

    // Cancel between rounds: the stream leaves with the tokens it has, the slot is released with no open verify
    // round, and a new request on the slot gives its full chain.
    {
        FakeSpecEngine eng(2);
        CountingKvPool pool(1000);
        Scheduler s(spec_cfg(2, 8), eng, pool);
        Probe a, b, c;
        const std::vector<int32_t> pa = prompt_of(5, 1), pb = prompt_of(7, 30);
        auto ra = req(a, pa, 200);
        s.submit(ra);
        s.submit(req(b, pb, 60));
        for (int i = 0; i < 4; ++i) s.step();
        CHECK(!a.finished && !a.toks.empty());
        ra->cancel.store(true);
        s.submit(req(c, pa, 20));
        while (!a.finished || !b.finished || !c.finished) s.step();
        CHECK(a.fi.reason == FinishReason::Cancelled && a.fi.completion_tokens == static_cast<int64_t>(a.toks.size()));
        const std::vector<int32_t> wa = chain(pa, 200);
        CHECK(std::vector<int32_t>(wa.begin(), wa.begin() + static_cast<long>(a.toks.size())) == a.toks);
        CHECK(b.toks == chain(pb, 60) && c.toks == chain(pa, 20));
        CHECK(eng.releases == 3 && pool.tokens_free() == 1000 && !eng.core.pending);
    }

    // Memory outside the plan of the engine: 16 slots x 92,160 positions.
    {
        const double g = spec_extra_gib(16, 92160);
        CHECK(g > 7.5 && g < 8.5);
        CHECK(spec_extra_gib(16, 2048) < 1.3 && spec_extra_gib(16, 2048) > 0.85);
    }
    return test_result("test_sched_spec");
}
