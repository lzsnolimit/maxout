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
    int64_t ctx = int64_t(1) << 40;   // stream_ctx of the fake; a draft step needs 8 free positions (draft_batch.cuh)
    int64_t stream_ctx() { return ctx; }
    void ctx_rule(int64_t pos) const {
        if (pos + 8 > ctx) throw std::runtime_error("draft step: slot or context length out of range");
    }
    int vocab() { return kV; }
    double now_ms() { return clock += 1.0; }
    void draft_step(const int32_t* sl, const int32_t* anchors, int S, int32_t* out) {
        no_pending();
        ++draft_calls;
        last_draft_slots.assign(sl, sl + S);
        for (int i = 0; i < S; ++i) {
            const Slot& s = at(sl[i]);
            ctx_rule(s.pos);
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
            if (at(rows[i].slot).pos + (j - i) > ctx) throw std::runtime_error("fake core: run above stream_ctx");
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
    // Sampled rounds (worker A4; the rules of BatchEngine::draft_step_sampled and accept_sampled). The fake
    // "sample" of generated index g after the context hash h is a fixed function of (h, seed, g), so a run gives
    // the same tokens for every run length; the drafts of a sampled stream are those samples with faults at fixed
    // token indices. A greedy sp gives the drafts of draft_step.
    static int32_t sampled_of(uint64_t h, uint64_t seed, int64_t g) {
        return static_cast<int32_t>(splitmix64(h ^ splitmix64(seed + 0x9E37ULL * static_cast<uint64_t>(g + 1))) % kV);
    }
    int sampled_draft_calls = 0, accept_calls = 0;
    std::map<int, std::vector<int32_t>> s_drafts;   // slot -> drafts of the last sampled draft step
    std::map<int, std::pair<SamplingParams, int64_t>> s_keys;   // slot -> sp and gen0 of the last sampled draft step
    std::vector<int64_t> last_draft_gen0, last_accept_gen0;
    void draft_step_sampled(const int32_t* sl, const int32_t* anchors, const SamplingParams* sp, const int64_t* gen0, int S, int32_t* out) {
        no_pending();
        ++sampled_draft_calls;
        s_drafts.clear();
        s_keys.clear();
        last_draft_slots.assign(sl, sl + S);
        last_draft_gen0.assign(gen0, gen0 + S);
        for (int i = 0; i < S; ++i) {
            if (sp[i].has_penalties()) throw std::logic_error("fake core: penalties in a sampled draft step");
            ctx_rule(at(sl[i]).pos);
            s_keys[sl[i]] = {sp[i], gen0[i]};
            if (sp[i].greedy()) {
                int32_t one[7];
                const int saved = draft_calls;
                draft_step(sl + i, anchors + i, 1, one);
                draft_calls = saved;
                std::copy(one, one + 7, out + i * 7);
            } else {
                uint64_t h = mixh(at(sl[i]).h, anchors[i]);
                for (int j = 0; j < 7; ++j) {
                    int32_t t = sampled_of(h, sp[i].seed, gen0[i] + j);
                    if (fault_mod > 0 && (gen0[i] + j) % fault_mod == fault_at) t = (t + 1) % kV;
                    out[i * 7 + j] = t;
                    h = mixh(h, t);
                }
            }
            last_draft_slots.assign(sl, sl + S);
            s_drafts[sl[i]].assign(out + i * 7, out + i * 7 + 7);
        }
    }
    void accept_sampled(const SamplingParams* sp, const int64_t* gen0, int runs, int32_t* accepted, int32_t* next_token) {
        if (!pending || runs != static_cast<int>(v_runs.size())) throw std::logic_error("fake core: accept_sampled does not match the verify round");
        ++accept_calls;
        last_accept_gen0.assign(gen0, gen0 + runs);
        for (int i = 0; i < runs; ++i) {
            accepted[i] = next_token[i] = -1;
            if (sp[i].greedy()) continue;
            if (sp[i].has_penalties()) throw std::logic_error("fake core: penalties in accept_sampled");
            const int r0 = v_runs[static_cast<size_t>(i)].first, n = v_runs[static_cast<size_t>(i)].second - 1;
            const int slot = v_rows[static_cast<size_t>(r0)].slot;
            if (n > 0) {
                auto it = s_drafts.find(slot);
                if (it == s_drafts.end()) throw std::logic_error("fake core: the slot has no sampled drafts");
                // Review R5-N2: the accept test is exact only with the sp and gen0 of the draft step (the q of the
                // drafts). The fake refuses any other value, so an adapter that gives other values fails loudly.
                const auto& key = s_keys.at(slot);
                const SamplingParams& d = key.first;
                if (key.second != gen0[i] || d.greedy() || d.temperature != sp[i].temperature || d.top_p != sp[i].top_p || d.top_k != sp[i].top_k ||
                    d.min_p != sp[i].min_p || d.seed != sp[i].seed)
                    throw std::logic_error("fake core: accept_sampled with other sp or gen0 than the draft step");
                for (int j = 0; j < n; ++j)
                    if (it->second[static_cast<size_t>(j)] != v_rows[static_cast<size_t>(r0 + 1 + j)].token)
                        throw std::logic_error("fake core: the rows of a run are not the sampled drafts");
            }
            uint64_t h = mixh(at(slot).h, v_rows[static_cast<size_t>(r0)].token);
            int k = 0;
            while (k < n) {
                const int32_t t = sampled_of(h, sp[i].seed, gen0[i] + k);
                if (t != v_rows[static_cast<size_t>(r0 + 1 + k)].token) break;
                h = mixh(h, t);
                ++k;
            }
            accepted[i] = k;
            next_token[i] = sampled_of(h, sp[i].seed, gen0[i] + k);
        }
    }
    double take_sample_ms() { return 0.5; }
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

// The sampled chain of the fake behind the scheduler: the first token from the prefill (the greedy token of the
// fake prefill), then the sample of index g = 1, 2, ... after the context.
std::vector<int32_t> sampled_chain(const std::vector<int32_t>& prompt, uint64_t seed, int n) {
    uint64_t h = 7;
    for (int32_t t : prompt) h = mixh(h, t);
    std::vector<int32_t> o{next_of(h)};
    for (int g = 1; g < n; ++g) {
        h = mixh(h, o.back());
        o.push_back(FakeCore::sampled_of(h, seed, g));
    }
    return o;
}

// The same with the first token sampled too (index 0 with the seed; FakeSpecEngine::seeded_first).
std::vector<int32_t> seeded_chain(const std::vector<int32_t>& prompt, uint64_t seed, int n) {
    uint64_t h = 7;
    for (int32_t t : prompt) h = mixh(h, t);
    std::vector<int32_t> o{FakeCore::sampled_of(h, seed, 0)};
    for (int g = 1; g < n; ++g) {
        h = mixh(h, o.back());
        o.push_back(FakeCore::sampled_of(h, seed, g));
    }
    return o;
}

// Engine of the scheduler on the fake core, with the round logic under test.
class FakeSpecEngine : public Engine {
public:
    explicit FakeSpecEngine(int n) : core(n), rounds(core) {}
    int32_t prefill_chunk(const PrefillChunk& c) override {
        if (c.pos0 == 0) {
            core.open(c.slot);
            ++opens[c.slot];
        }
        if (c.pos0 != core.position(c.slot)) throw std::logic_error("prefill_chunk: position gap");
        const int32_t t = core.prefill(c.slot, c.ids, c.n);
        if (!c.last) return -1;
        if (c.sample_salt != 0) throw std::logic_error("prefill_chunk: the first token has index 0");
        return seeded_first && c.sp ? first_of(core.at(c.slot).h, *c.sp) : t;
    }
    // Worker A6: with seeded_first the first token of a sampled request (no penalties) is the sample of index 0
    // after the prompt (as on the device: the host sampler draws it from the last logit row with the seed), else
    // the greedy token. With redraw, first_token() gives it for the checkpoint of a slot (the kept row).
    static int32_t first_of(uint64_t h, const SamplingParams& sp) {
        return !sp.greedy() && !sp.has_penalties() ? FakeCore::sampled_of(h, sp.seed, 0) : next_of(h);
    }
    int32_t first_token(int slot, const SamplingParams& sp) override {
        if (!redraw) return -1;
        auto it = ck.find(slot);
        if (it == ck.end()) return -1;
        ++redraws;
        return first_of(it->second.h, sp);
    }
    bool seeded_first = false, redraw = false;
    int redraws = 0;
    void decode_round(const std::vector<DecodeRow>& rows, std::vector<std::vector<int32_t>>& out) override { rounds.decode_round(rows, out); }
    void release(int slot) override {
        core.close(slot);
        ck.erase(slot);
        ++releases;
    }
    // Prefix cache of the fake (the scheduler hook of worker A4 uses it): the state at the end of the prompt.
    bool checkpoint(int slot) override {
        if (!checkpoints) return false;
        ck[slot] = core.at(slot);
        ++ck_calls;
        return true;
    }
    bool rewind(int slot, int64_t) override {
        if (rewind_throws) {
            if (slot >= 0 && slot < static_cast<int>(core.slots.size())) core.slots[static_cast<size_t>(slot)].pos = -77;   // half rewound
            throw std::runtime_error("fake rewind: unmap failed");
        }
        auto it = ck.find(slot);
        if (it == ck.end()) return false;
        core.at(slot) = it->second;
        ++rewinds;
        return true;
    }
    FakeCore core;
    SpecRounds<FakeCore> rounds;
    int releases = 0, ck_calls = 0, rewinds = 0;
    bool checkpoints = false, rewind_throws = false;
    std::map<int, int> opens;   // slot -> prefills from position 0
    std::map<int, FakeCore::Slot> ck;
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
        // The rule (max_run 0): 8 rows below 16,384 positions; from there 128 rows per round for the streams at
        // long context, 4 to 8 rows per stream (A5: 8 rows up to 16 streams). A fixed length wins over the rule.
        CHECK(sr.run_for(0, 16) == 8 && sr.run_for(16383, 16) == 8 && sr.run_for(16384, 16) == 8 && sr.run_for(90000, 16) == 8);
        CHECK(sr.run_for(90000, 8) == 8 && sr.run_for(90000, 1) == 8 && sr.run_for(90000, 0) == 8 && sr.run_for(90000, 17) == 7);
        CHECK(sr.run_for(90000, 25) == 5 && sr.run_for(90000, 26) == 4 && sr.run_for(90000, 64) == 4);
        sr.set_max_run(6);
        CHECK(sr.run_for(0, 16) == 6 && sr.run_for(90000, 16) == 6);
        sr.set_max_run(0);
        // 32 streams at long context in one round: 4 rows each; the same round with 16 streams: 8 rows each;
        // a stream at short context in the same round keeps 8 rows and does not count.
        for (int n : {32, 16}) {
            FakeCore c2(33);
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
            std::vector<int> want_rows(static_cast<size_t>(n), n == 32 ? 4 : 8);
            want_rows.push_back(8);
            CHECK(c2.last_run_rows == want_rows);
            CHECK(o2[0].size() == static_cast<size_t>(n == 32 ? 4 : 8) && o2[static_cast<size_t>(n)].size() == 8);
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

    // A round with greedy rows, a sampled row and a row with a penalty (worker A4): one sampled draft step for the
    // rows that can give more than one token (greedy and sampled), one verify round with the greedy and the sampled
    // runs, accept_sampled for the sampled run, then one plain round for the row with the penalty (host sampler).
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
        CHECK(core.verify_calls == 1 && core.commit_calls == 1 && core.plain_calls == 1 && core.draft_calls == 0);
        CHECK(core.sampled_draft_calls == 1 && core.accept_calls == 1);
        CHECK(core.last_draft_slots == std::vector<int>({0, 1}));        // slot 3 has max_new 1
        CHECK(core.last_draft_gen0 == std::vector<int64_t>({1, 1}) && core.last_accept_gen0 == std::vector<int64_t>({1, 1, 1}));
        CHECK(core.last_run_rows == std::vector<int>({8, 8, 1}));
        CHECK(core.last_plain_slots == std::vector<int>({2}));
        CHECK(out.size() == 4 && out[2].size() == 1 && out[3].size() == 1 && !out[0].empty() && !out[1].empty());
        const std::vector<int32_t> w0 = chain(prompts[0], 9), w2 = chain(prompts[2], 2), w3 = chain(prompts[3], 2);
        CHECK(std::vector<int32_t>(w0.begin() + 1, w0.begin() + 1 + static_cast<long>(out[0].size())) == out[0]);
        const std::vector<int32_t> w1 = sampled_chain(prompts[1], 5, 10);
        CHECK(std::vector<int32_t>(w1.begin() + 1, w1.begin() + 1 + static_cast<long>(out[1].size())) == out[1]);
        CHECK(out[2][0] == w2[1] && out[3][0] == w3[1]);   // a greedy row with a penalty: the plain round gives the greedy token
        CHECK(core.position(0) == 5 + static_cast<int64_t>(out[0].size()) && core.position(1) == 6 + static_cast<int64_t>(out[1].size()));
        CHECK(core.position(2) == 8 && core.position(3) == 9);
        const SpecRoundStats& st = sr.stats();
        CHECK(st.rounds == 1 && st.plain_rows == 1 && st.stream_rounds == 3 && st.verify_rows == 17 && st.plain_ms > 0);
        CHECK(st.sampled_rounds == 1 && st.sampled_runs == 1 && st.sampled_emitted == out[1].size() && st.sample_ms == 0.5);
        CHECK(spec_stats_line(st).find("sampled_rounds=1 sampled_runs=1") != std::string::npos);
        // The sampled row gives the same tokens in a round of its own (same seed and salt) on a new core.
        FakeCore c2(4);
        SpecRounds<FakeCore> s2(c2);
        c2.open(1);
        DecodeRow r = rows[1];
        (void)c2.prefill(1, prompts[1].data(), static_cast<int>(prompts[1].size()));
        std::vector<std::vector<int32_t>> o2;
        s2.decode_round({r}, o2);
        CHECK(o2[0] == out[1] && c2.verify_calls == 1 && c2.plain_calls == 0 && c2.draft_calls == 0 && c2.sampled_draft_calls == 1);
        // A round with only greedy rows keeps the greedy draft step and no accept_sampled.
        FakeCore c3(2);
        SpecRounds<FakeCore> s3(c3);
        c3.open(0);
        DecodeRow g = rows[0];
        (void)c3.prefill(0, prompts[0].data(), static_cast<int>(prompts[0].size()));
        s3.decode_round({g}, o2);
        CHECK(o2[0] == out[0] && c3.draft_calls == 1 && c3.sampled_draft_calls == 0 && c3.accept_calls == 0);
    }

    // Sampled runs (worker A4): for every fault pattern and max_new the tokens are the sampled chain; a sampled
    // run with max_new 1 needs no draft step; the run length of a sampled stream depends only on its position.
    {
        const std::vector<int32_t> prompt = prompt_of(9, 3);
        const std::vector<int32_t> want = sampled_chain(prompt, 77, 41);
        SamplingParams hot;
        hot.temperature = 1.0f;
        hot.seed = 77;
        struct Case {
            int mod, at, max_new;
        };
        for (const Case c : {Case{3, 1, 8}, Case{0, 0, 8}, Case{1, 0, 8}, Case{3, 1, 4}, Case{3, 1, 1}}) {
            FakeCore core(1);
            core.fault_mod = c.mod;
            core.fault_at = c.at;
            SpecRounds<FakeCore> sr(core);
            core.open(0);
            std::vector<int32_t> got{core.prefill(0, prompt.data(), static_cast<int>(prompt.size()))};
            int rounds = 0;
            while (got.size() < 41) {
                DecodeRow r;
                r.slot = 0;
                r.token = got.back();
                r.pos = static_cast<int64_t>(prompt.size() + got.size()) - 1;
                r.sp = &hot;
                r.sample_salt = got.size();
                r.max_new = std::min(c.max_new, 41 - static_cast<int>(got.size()));
                std::vector<std::vector<int32_t>> out;
                sr.decode_round({r}, out);
                CHECK(!out[0].empty() && static_cast<int>(out[0].size()) <= r.max_new && core.last_keep[0] == static_cast<int>(out[0].size()));
                got.insert(got.end(), out[0].begin(), out[0].end());
                ++rounds;
            }
            CHECK(got == want);
            if (c.mod == 0) CHECK(rounds == (40 + c.max_new - 1) / c.max_new);
            if (c.mod == 1) CHECK(rounds == 40);
            if (c.max_new == 1) CHECK(rounds == 40 && core.sampled_draft_calls == 0 && core.accept_calls == 40);
            CHECK(sr.stats().sampled_emitted == 40 && sr.stats().sampled_runs == static_cast<uint64_t>(rounds));
        }
        FakeCore core(1);
        SpecRounds<FakeCore> sr(core);
        CHECK(sr.run_for_sampled(0) == 8 && sr.run_for_sampled(16383) == 8 && sr.run_for_sampled(16384) == 8 && sr.run_for_sampled(90000) == 8);
        sr.set_max_run(6);
        CHECK(sr.run_for_sampled(0) == 6 && sr.run_for_sampled(90000) == 6);
        // 32 streams at long context: the greedy runs follow the row budget (4 rows), the sampled runs their
        // position (8 rows); 16 streams: 8 rows for both.
        for (int n : {32, 16}) {
            FakeCore c2(33);
            c2.fault_mod = 0;
            SpecRounds<FakeCore> s2(c2);
            std::vector<DecodeRow> rr;
            const std::vector<int32_t> pp = prompt_of(5, 2);
            for (int sl = 0; sl <= n; ++sl) {
                c2.open(sl);
                DecodeRow r;
                r.slot = sl;
                r.token = c2.prefill(sl, pp.data(), 5);
                if (sl < n) c2.slots[static_cast<size_t>(sl)].pos = 20000 + sl;
                r.pos = c2.position(sl);
                r.max_new = 8;
                r.sample_salt = 1;
                if (sl % 2 == 1) r.sp = &hot;
                rr.push_back(r);
            }
            std::vector<std::vector<int32_t>> o2;
            s2.decode_round(rr, o2);
            std::vector<int> want_rows;
            for (int sl = 0; sl < n; ++sl) want_rows.push_back(sl % 2 == 1 ? 8 : (n == 32 ? 4 : 8));
            want_rows.push_back(8);
            CHECK(c2.last_run_rows == want_rows);
        }
    }

    // Broken sampled results of a core are refused.
    {
        struct BadCore : FakeCore {
            int mode = 0;
            explicit BadCore(int n) : FakeCore(n) {}
            void accept_sampled(const SamplingParams* sp, const int64_t* gen0, int runs, int32_t* accepted, int32_t* next_token) {
                FakeCore::accept_sampled(sp, gen0, runs, accepted, next_token);
                if (mode == 1) accepted[0] = 7;          // more kept drafts than the run has
                if (mode == 2) accepted[0] = next_token[0] = -1;   // no result for a sampled run
            }
        };
        for (int mode : {1, 2}) {
            BadCore core(1);
            core.mode = mode;
            SpecRounds<BadCore> sr(core);
            SamplingParams hot;
            hot.temperature = 1.0f;
            const std::vector<int32_t> p = prompt_of(4, 2);
            core.open(0);
            DecodeRow r;
            r.slot = 0;
            r.token = core.prefill(0, p.data(), 4);
            r.pos = 4;
            r.max_new = 2;
            r.sp = &hot;
            std::vector<std::vector<int32_t>> out;
            CHECK_THROWS(sr.decode_round({r}, out));
        }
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

    // Behind the scheduler, sampled (worker A4): a sampled request with a fixed seed gives the same tokens alone
    // and with 15 other streams (greedy, sampled with other seeds, one with a penalty); every stream has its chain.
    {
        const std::vector<int32_t> prompt = prompt_of(11, 4);
        const std::vector<int32_t> want = sampled_chain(prompt, 31, 37);
        std::vector<SamplingParams> sps(15);
        for (int i = 0; i < 15; ++i) {
            if (i % 2 == 1) {
                sps[static_cast<size_t>(i)].temperature = 1.0f;
                sps[static_cast<size_t>(i)].seed = 100 + static_cast<uint64_t>(i);
            }
            if (i == 4) sps[static_cast<size_t>(i)].presence_penalty = 0.5f;   // greedy with a penalty: plain rounds
        }
        for (int mode = 0; mode < 2; ++mode) {
            FakeSpecEngine eng(16);
            CountingKvPool pool(100000);
            Scheduler s(spec_cfg(16, 8), eng, pool);
            Probe a;
            std::vector<Probe> others(15);
            auto ra = req(a, prompt, 37);
            ra->sp.temperature = 1.0f;
            ra->sp.seed = 31;
            s.submit(ra);
            if (mode == 1)
                for (int i = 0; i < 15; ++i) {
                    auto r = req(others[static_cast<size_t>(i)], prompt_of(3 + i, 20 + i), 5 + 3 * i);
                    r->sp = sps[static_cast<size_t>(i)];
                    s.submit(r);
                }
            bool all = false;
            while (!all) {
                s.step();
                all = a.finished;
                if (mode == 1)
                    for (const Probe& o : others) all = all && o.finished;
            }
            CHECK(a.toks == want);
            CHECK(a.fi.reason == FinishReason::Length && a.fi.completion_tokens == 37);
            if (mode == 1)
                for (int i = 0; i < 15; ++i) {
                    const Probe& o = others[static_cast<size_t>(i)];
                    const std::vector<int32_t> pi = prompt_of(3 + i, 20 + i);
                    CHECK(o.toks == (i % 2 == 1 ? sampled_chain(pi, 100 + static_cast<uint64_t>(i), 5 + 3 * i) : chain(pi, 5 + 3 * i)));
                }
            const SchedCounters c = s.counters();
            const SpecRoundStats& st = eng.rounds.stats();
            CHECK(static_cast<uint64_t>(c.decode_tokens) == st.emitted + st.plain_rows);
            CHECK(st.sampled_runs > 0 && (mode == 0 || st.plain_rows > 0));
            CHECK(eng.releases == (mode == 1 ? 16 : 1) && pool.tokens_free() == 100000 && !eng.core.pending);
        }
    }

#ifdef MX_SCHED_HAS_PREFIX_EXTEND
    // Scheduler hook of worker A4 (src/sched/scheduler.cpp, applied by the task owner): the cache key is the prompt
    // and the sampling rule of the first token; prefix_extend gives a request whose prompt starts with a parked
    // prompt that slot, and only the new tokens are prefilled.
    {
        SchedConfig bad = spec_cfg(4, 8);
        bad.prefix_extend = true;
        CHECK_THROWS(bad.validate());
        SamplingParams hot, hot2, pen;
        hot.temperature = 1.0f;
        hot.seed = 9;
        hot2 = hot;
        hot2.seed = 10;
        pen.frequency_penalty = 0.3f;
        const std::vector<int32_t> A = prompt_of(11, 4);
        std::vector<int32_t> AB = A, ABC;
        for (int i = 0; i < 9; ++i) AB.push_back((i * 3 + 1) % kV);
        ABC = AB;
        for (int i = 0; i < 6; ++i) ABC.push_back((i * 11 + 2) % kV);
        for (int ext = 0; ext < 2; ++ext) {
            FakeSpecEngine eng(4);
            eng.checkpoints = true;
            CountingKvPool pool(100000);
            SchedConfig sc = spec_cfg(4, 8);
            sc.prefix_cache = true;
            sc.prefix_extend = ext == 1;
            Scheduler s(sc, eng, pool);
            auto run = [&](const std::vector<int32_t>& pr, const SamplingParams& sp, int n, Probe& pb) {
                auto r = req(pb, pr, n);
                r->sp = sp;
                s.submit(r);
                while (!pb.finished) s.step();
            };
            // Same prompt, sampled with the same seed: a hit with no prefill; same tokens.
            Probe p1, p2, p3, p4, p5;
            run(A, hot, 12, p1);
            CHECK(p1.toks == sampled_chain(A, 9, 12) && p1.fi.cached_tokens == 0);
            const int64_t pf = s.counters().prefill_tokens;
            run(A, hot, 12, p2);
            CHECK(p2.toks == p1.toks && p2.fi.cached_tokens == 11 && s.counters().prefill_tokens == pf);
            // Same prompt, other seed: the stored first token is not valid: no hit (with prefix_extend too: the
            // prompt is not longer).
            run(A, hot2, 12, p3);
            CHECK(p3.toks == sampled_chain(A, 10, 12) && p3.fi.cached_tokens == 0 && s.counters().prefill_tokens == pf + 11);
            // A penalty: no hit.
            run(A, pen, 5, p4);
            CHECK(p4.fi.cached_tokens == 0 && p4.toks == chain(A, 5));
            // A longer prompt that starts with A: with prefix_extend only the 9 new tokens are prefilled.
            const int64_t pf2 = s.counters().prefill_tokens;
            run(AB, hot, 10, p5);
            CHECK(p5.toks == sampled_chain(AB, 9, 10));
            if (ext == 1) CHECK(p5.fi.cached_tokens == 11 && s.counters().prefill_tokens == pf2 + 9);
            else CHECK(p5.fi.cached_tokens == 0 && s.counters().prefill_tokens == pf2 + 20);
            // The next turn: the longest parked prefix (AB) wins over A.
            Probe p6, p7;
            const int64_t pf3 = s.counters().prefill_tokens;
            run(ABC, SamplingParams{}, 7, p6);
            CHECK(p6.toks == chain(ABC, 7));
            if (ext == 1) CHECK(p6.fi.cached_tokens == 20 && s.counters().prefill_tokens == pf3 + 6);
            // A greedy request with the same prompt as the last one: a full hit.
            run(ABC, SamplingParams{}, 7, p7);
            CHECK(p7.toks == p6.toks && p7.fi.cached_tokens == static_cast<int64_t>(ABC.size()));
            CHECK(!eng.core.pending && s.counters().errors == 0);
        }
    }
#endif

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

    // Review R6-B1 (worker A5): a stream within 8 positions of stream_ctx gets no drafts. Probe of the review:
    // stream A ends exactly at stream_ctx (prompt + max_tokens = ctx), stream B runs in the same rounds. Before the
    // fix the draft step threw for A, and A AND B ended with an error. Now both give their full chains (greedy and
    // sampled A), and the runs near the limit have one row.
    {
        for (int kind = 0; kind < 2; ++kind)
            for (int mt = 14; mt <= 24; ++mt) {
                FakeSpecEngine eng(2);
                eng.core.ctx = 40 + mt;
                CountingKvPool pool(100000);
                Scheduler s(spec_cfg(2, 8), eng, pool);
                Probe a, b;
                const std::vector<int32_t> pa = prompt_of(40, 3), pb = prompt_of(5, 17);
                auto ra = req(a, pa, mt);
                if (kind == 1) {
                    ra->sp.temperature = 1.0f;
                    ra->sp.seed = 5;
                }
                s.submit(ra);
                s.submit(req(b, pb, 30));
                while (!a.finished || !b.finished) s.step();
                CHECK(a.fi.reason == FinishReason::Length && a.toks == (kind == 1 ? sampled_chain(pa, 5, mt) : chain(pa, mt)));
                CHECK(b.fi.reason == FinishReason::Length && b.toks == chain(pb, 30));
                CHECK(s.counters().errors == 0 && eng.rounds.stats().ctx_limited > 0 && !eng.core.pending);
            }
        // Bare logic: the run of a stream at stream_ctx - 8 has drafts, at stream_ctx - 7 none (one row).
        FakeCore core(1);
        SpecRounds<FakeCore> sr(core);
        core.ctx = 30;
        core.open(0);
        const std::vector<int32_t> p = prompt_of(22, 1);
        DecodeRow r;
        r.slot = 0;
        r.token = core.prefill(0, p.data(), 22);
        r.pos = 22;
        r.max_new = 8;
        std::vector<std::vector<int32_t>> out;
        sr.decode_round({r}, out);
        CHECK(core.last_run_rows == std::vector<int>({8}) && sr.stats().ctx_limited == 0);
        core.close(0);
        core.open(0);
        r.token = core.prefill(0, p.data(), 22);
        (void)core.prefill(0, p.data(), 1);
        r.pos = 23;
        r.max_new = 7;
        sr.decode_round({r}, out);
        CHECK(core.last_run_rows == std::vector<int>({1}) && sr.stats().ctx_limited == 1 && out[0].size() == 1);
        CHECK_THROWS(core.ctx_rule(23));   // the rule of the fake is the device rule
    }

    // Review R5-N2 (worker A5): accept_sampled must get the sp and gen0 of the draft step of the same stream. The
    // adapter computes both from one array; the fake core refuses any other value, so an off-by-one or another
    // seed in one of the two calls fails loudly. And the chain checks above see an off-by-one in BOTH calls: the
    // chain with the index moved by one is another chain.
    {
        FakeCore core(1);
        core.open(0);
        const std::vector<int32_t> p = prompt_of(9, 2);
        const int32_t anchor = core.prefill(0, p.data(), 9);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.seed = 21;
        for (int bad = 0; bad < 4; ++bad) {
            FakeCore c2 = core;
            int32_t dr[7];
            const int64_t g = 1;
            c2.draft_step_sampled(std::vector<int32_t>{0}.data(), &anchor, &sp, &g, 1, dr);
            std::vector<FakeCore::Row> rows{{0, anchor}};
            for (int j = 0; j < 7; ++j) rows.push_back({0, dr[j]});
            int32_t gout[8];
            c2.verify_round(rows.data(), 8, gout);
            SamplingParams sp2 = sp;
            int64_t g2 = g;
            if (bad == 1) g2 = g + 1;                 // off by one
            if (bad == 2) sp2.seed = 22;              // other seed
            if (bad == 3) sp2.temperature = 0.9f;     // other temperature
            int32_t acc = -1, nxt = -1;
            if (bad == 0) {
                c2.accept_sampled(&sp2, &g2, 1, &acc, &nxt);
                CHECK(acc >= 0 && nxt >= 0);
            } else {
                CHECK_THROWS(c2.accept_sampled(&sp2, &g2, 1, &acc, &nxt));
            }
        }
        // A greedy draft step (greedy sp) and a sampled accept for the same stream: refused.
        {
            FakeCore c2 = core;
            int32_t dr[7];
            const int64_t g = 1;
            const SamplingParams gsp{};
            c2.draft_step_sampled(std::vector<int32_t>{0}.data(), &anchor, &gsp, &g, 1, dr);
            std::vector<FakeCore::Row> rows{{0, anchor}};
            for (int j = 0; j < 7; ++j) rows.push_back({0, dr[j]});
            int32_t gout[8], acc = -1, nxt = -1;
            c2.verify_round(rows.data(), 8, gout);
            CHECK_THROWS(c2.accept_sampled(&sp, &g, 1, &acc, &nxt));
        }
        // Power of the chain check against a shift of the index in both calls.
        uint64_t h = 7;
        for (int32_t t : p) h = mixh(h, t);
        std::vector<int32_t> shifted{next_of(h)};
        for (int g = 1; g < 24; ++g) {
            h = mixh(h, shifted.back());
            shifted.push_back(FakeCore::sampled_of(h, 21, g + 1));
        }
        CHECK(shifted != sampled_chain(p, 21, 24));
        // The adapter passes the same values to both calls in a mixed round (greedy, sampled, short and long runs).
        SpecRounds<FakeCore> sr(core);
        FakeCore& c = core;
        c.open(0);
        std::vector<std::vector<int32_t>> out;
        DecodeRow r;
        r.slot = 0;
        r.token = c.prefill(0, p.data(), 9);
        r.pos = 9;
        r.sp = &sp;
        r.sample_salt = 1;
        r.max_new = 8;
        sr.decode_round({r}, out);
        CHECK(c.last_draft_gen0 == std::vector<int64_t>({1}) && c.last_accept_gen0 == std::vector<int64_t>({1}));
    }

    // Review R6-N1 (worker A5): a throw of Engine::rewind in admission. Before: the throw left step() and every
    // active stream ended with an error, in every step again. Now: the slot is taken out of use, the request runs
    // as a miss on another slot, and the active stream goes on.
    {
        FakeSpecEngine eng(3);
        eng.checkpoints = true;
        CountingKvPool pool(100000);
        SchedConfig sc = spec_cfg(3, 8);
        sc.prefix_cache = true;
        Scheduler s(sc, eng, pool);
        const std::vector<int32_t> pa = prompt_of(10, 2), pb = prompt_of(12, 40), pd = prompt_of(7, 9), pe = prompt_of(8, 11);
        Probe a1, a2, b, d, e;
        s.submit(req(a1, pa, 10));
        while (!a1.finished) s.step();   // parked on slot 0
        s.submit(req(b, pb, 80));
        for (int i = 0; i < 3; ++i) s.step();
        CHECK(!b.finished && !b.toks.empty());
        eng.rewind_throws = true;
        s.submit(req(a2, pa, 10));      // hit on slot 0; the rewind throws
        while (!a2.finished) s.step();
        CHECK(a2.toks == chain(pa, 10) && a2.fi.reason == FinishReason::Length && a2.fi.cached_tokens == 0);
        CHECK(s.counters().slots_lost == 1 && s.counters().errors == 0);
        s.submit(req(d, pd, 6));
        s.submit(req(e, pe, 6));
        while (!b.finished || !d.finished || !e.finished) s.step();
        CHECK(b.toks == chain(pb, 80) && b.fi.reason == FinishReason::Length);
        CHECK(d.toks == chain(pd, 6) && e.toks == chain(pe, 6));
        CHECK(eng.opens[0] == 1 && s.counters().errors == 0 && !eng.core.pending);   // slot 0 was never used again
    }

    // Worker A6 (review R7-N2): an engine that keeps the first-token row (Engine::first_token) serves an equal
    // prompt with ANY sampling rule and seed: the hit gives the tokens of a cold run of that request (no prefix
    // cache, fresh engine), with no prefill. The fake draws the first token with the seed (seeded_first).
    {
        SamplingParams s9, s10, pen, grd;
        s9.temperature = 1.0f;
        s9.seed = 9;
        s10 = s9;
        s10.seed = 10;
        pen.temperature = 1.0f;
        pen.frequency_penalty = 0.3f;
        const std::vector<int32_t> A = prompt_of(11, 4);
        std::vector<int32_t> AB = A;
        for (int i = 0; i < 9; ++i) AB.push_back((i * 3 + 1) % kV);
        auto cold = [](const std::vector<int32_t>& pr, const SamplingParams& sp, int n) {
            FakeSpecEngine e(1);
            e.seeded_first = true;
            CountingKvPool pool(100000);
            Scheduler s(spec_cfg(1, 8), e, pool);
            Probe p;
            auto r = req(p, pr, n);
            r->sp = sp;
            s.submit(r);
            while (!p.finished) s.step();
            CHECK(p.fi.cached_tokens == 0 && p.fi.reason == FinishReason::Length);
            return p.toks;
        };
        CHECK(cold(A, s9, 12) == seeded_chain(A, 9, 12) && cold(A, s10, 12) == seeded_chain(A, 10, 12) && cold(A, grd, 12) == chain(A, 12));
        CHECK(seeded_chain(A, 9, 12) != seeded_chain(A, 10, 12));
        for (int ext = 0; ext < 2; ++ext) {
            FakeSpecEngine eng(4);
            eng.checkpoints = eng.seeded_first = eng.redraw = true;
            CountingKvPool pool(100000);
            SchedConfig sc = spec_cfg(4, 8);
            sc.prefix_cache = true;
            sc.prefix_extend = ext == 1;
            Scheduler s(sc, eng, pool);
            auto run = [&](const std::vector<int32_t>& pr, const SamplingParams& sp, int n, Probe& pb) {
                auto r = req(pb, pr, n);
                r->sp = sp;
                s.submit(r);
                while (!pb.finished) s.step();
            };
            Probe p1, p2, p3, p4, p5, p6;
            run(A, s9, 12, p1);   // miss
            CHECK(p1.toks == cold(A, s9, 12) && p1.fi.cached_tokens == 0);
            const int64_t pf = s.counters().prefill_tokens;
            run(A, s10, 12, p2);   // other seed: hit, first token drawn from the kept row
            CHECK(p2.fi.cached_tokens == 11 && p2.toks == cold(A, s10, 12) && p2.toks != p1.toks);
            run(A, grd, 12, p3);   // greedy after sampled: hit, the greedy chain
            CHECK(p3.fi.cached_tokens == 11 && p3.toks == chain(A, 12));
            run(A, pen, 6, p4);    // penalty: hit with the token of a cold run
            CHECK(p4.fi.cached_tokens == 11 && p4.toks == cold(A, pen, 6));
            run(A, s9, 12, p5);    // back to seed 9: the tokens of the first miss
            CHECK(p5.fi.cached_tokens == 11 && p5.toks == p1.toks);
            CHECK(s.counters().prefill_tokens == pf && eng.redraws == 4 && s.counters().cache_hits == 4);
            run(AB, s10, 10, p6);  // a longer prompt: extend (first token from the new prefill) or miss
            CHECK(p6.toks == cold(AB, s10, 10) && p6.fi.cached_tokens == (ext == 1 ? 11 : 0));
            CHECK(!eng.core.pending && s.counters().errors == 0);
        }
        // Equal sampling rule: the stored first token, no call of first_token.
        FakeSpecEngine eng(2);
        eng.checkpoints = eng.seeded_first = eng.redraw = true;
        CountingKvPool pool(100000);
        SchedConfig sc = spec_cfg(2, 8);
        sc.prefix_cache = true;
        Scheduler s(sc, eng, pool);
        Probe q1, q2;
        auto r1 = req(q1, A, 12);
        r1->sp = s9;
        s.submit(r1);
        while (!q1.finished) s.step();
        auto r2 = req(q2, A, 12);
        r2->sp = s9;
        s.submit(r2);
        while (!q2.finished) s.step();
        CHECK(q2.toks == q1.toks && q2.fi.cached_tokens == 11 && eng.redraws == 0);
    }

    // Review R7-N5 (worker A6): when every slot is lost, a queued request ends with an error (before: it waited
    // forever), and so does a later one.
    {
        FakeSpecEngine eng(1);
        eng.checkpoints = true;
        CountingKvPool pool(100000);
        SchedConfig sc = spec_cfg(1, 8);
        sc.prefix_cache = true;
        Scheduler s(sc, eng, pool);
        const std::vector<int32_t> pa = prompt_of(10, 2);
        Probe a1, a2, a3;
        s.submit(req(a1, pa, 10));
        while (!a1.finished) s.step();   // parked on slot 0
        eng.rewind_throws = true;
        s.submit(req(a2, pa, 10));       // hit on slot 0; the rewind throws; no other slot
        for (int i = 0; i < 3 && !a2.finished; ++i) s.step();
        CHECK(a2.finished && a2.fi.reason == FinishReason::Error && a2.toks.empty() && !a2.fi.error.empty());
        s.submit(req(a3, prompt_of(4, 1), 5));
        for (int i = 0; i < 3 && !a3.finished; ++i) s.step();
        CHECK(a3.finished && a3.fi.reason == FinishReason::Error && a3.fi.prompt_tokens == 4);
        CHECK(s.counters().slots_lost == 1 && s.counters().errors == 2 && s.counters().queued == 0);
        // Two slots, one lost: the request waits for the other slot (no error).
        FakeSpecEngine e2(2);
        e2.checkpoints = true;
        CountingKvPool pool2(100000);
        SchedConfig sc2 = spec_cfg(2, 8);
        sc2.prefix_cache = true;
        Scheduler s2(sc2, e2, pool2);
        Probe b1, b2;
        s2.submit(req(b1, pa, 10));
        while (!b1.finished) s2.step();
        e2.rewind_throws = true;
        s2.submit(req(b2, pa, 10));
        while (!b2.finished) s2.step();
        CHECK(b2.fi.reason == FinishReason::Length && b2.toks == chain(pa, 10) && s2.counters().slots_lost == 1 && s2.counters().errors == 0);
    }

    // The hash of the prefill-hash line (MX_PREFILL_HASH): FNV-1a 64 of the bytes.
    {
        CHECK(fnv1a_bytes("", 0) == 14695981039346656037ULL);
        CHECK(fnv1a_bytes("a", 1) == 0xaf63dc4c8601ec8cULL);
        const float f[2] = {1.0f, -0.0f}, g[2] = {1.0f, 0.0f};
        CHECK(fnv1a_bytes(f, sizeof f) != fnv1a_bytes(g, sizeof g));   // bits, not values
    }

    // Memory outside the plan of the engine: 16 slots x 92,160 positions.
    {
        const double g = spec_extra_gib(16, 92160);
        CHECK(g > 7.5 && g < 8.5);
        CHECK(spec_extra_gib(16, 2048) < 1.5 && spec_extra_gib(16, 2048) > 0.85);
        // The device sampler of sampled rounds: 15 x 16 x 200,058 x 4 B = 192 MB (0.179 GiB) at 16 streams.
        CHECK(std::fabs((spec_extra_gib(16, 0) - 0.85) / 16.0 - (8.4e6 + 8.0 * 24.0 * 8.0 * 4.0 + 15.0 * 200058.0 * 4.0) / 1073741824.0) < 1e-9);
    }
    return test_result("test_sched_spec");
}
