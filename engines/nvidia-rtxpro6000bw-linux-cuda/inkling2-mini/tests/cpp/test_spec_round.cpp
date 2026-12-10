// Host tests of the round composition for N streams (src/spec/round.hpp), with a full generation loop on a toy
// target: speculative generation of several streams must give the tokens of plain greedy generation.
#include <cstdint>
#include <vector>

#include "mini_test.hpp"
#include "spec/round.hpp"

using namespace mx::spec;

namespace {

StreamState make_stream(int64_t len, int32_t anchor, int64_t max_len, int64_t remaining) {
    StreamState s;
    s.len = len;
    s.anchor = anchor;
    s.max_len = max_len;
    s.remaining = remaining;
    return s;
}

void test_budget() {
    CHECK(draft_budget(make_stream(10, 5, 100, 50)) == 7);
    CHECK(draft_budget(make_stream(10, 5, 100, 50), 3) == 3);
    CHECK(draft_budget(make_stream(10, 5, 100, 50), 0) == 0);
    CHECK(draft_budget(make_stream(10, 5, 100, 4)) == 3);     // token limit: a round emits at most n + 1 tokens
    CHECK(draft_budget(make_stream(10, 5, 100, 1)) == 0);
    CHECK(draft_budget(make_stream(10, 5, 100, 0)) == -1);
    CHECK(draft_budget(make_stream(95, 5, 100, 50)) == 4);    // context limit: the rows are at 95..99
    CHECK(draft_budget(make_stream(99, 5, 100, 50)) == 0);
    CHECK(draft_budget(make_stream(100, 5, 100, 50)) == -1);
    StreamState done = make_stream(10, 5, 100, 50);
    done.done = true;
    CHECK(draft_budget(done) == -1);
    CHECK_THROWS(draft_budget(make_stream(10, 5, 100, 50), 8));
    CHECK_THROWS(draft_budget(make_stream(10, 5, 100, 50), -1));
}

void test_compose() {
    std::vector<StreamState> st = {make_stream(100, 7, 4096, 64), make_stream(20, 8, 4096, 0), make_stream(4090, 9, 4096, 64),
                                   make_stream(50, 3, 4096, 64)};
    const std::vector<std::vector<int32_t>> drafts = {{11, 12, 13, 14, 15, 16, 17}, {21, 22}, {31, 32, 33, 34, 35, 36, 37}, {41, 42}};
    const RoundPlan p = compose_round(st, drafts);
    // Stream 1 cannot run (no tokens left). Stream 2 has 5 drafts (rows at 4090..4095). Stream 3 has a short list.
    CHECK(p.entries.size() == 3);
    CHECK(p.rows() == 8 + 6 + 3);
    CHECK(p.entries[0].stream == 0 && p.entries[0].row0 == 0 && p.entries[0].n_drafts == 7 && p.entries[0].pos0 == 100);
    CHECK(p.entries[1].stream == 2 && p.entries[1].row0 == 8 && p.entries[1].n_drafts == 5 && p.entries[1].pos0 == 4090);
    CHECK(p.entries[2].stream == 3 && p.entries[2].row0 == 14 && p.entries[2].n_drafts == 2 && p.entries[2].pos0 == 50);
    CHECK(p.tokens[0] == 7 && p.tokens[1] == 11 && p.tokens[7] == 17);
    CHECK(p.tokens[8] == 9 && p.tokens[13] == 35);
    CHECK(p.tokens[14] == 3 && p.tokens[16] == 42);
    CHECK(p.positions[0] == 100 && p.positions[7] == 107 && p.positions[8] == 4090 && p.positions[13] == 4095 && p.positions[16] == 52);
    CHECK(p.row_entry[0] == 0 && p.row_entry[7] == 0 && p.row_entry[8] == 1 && p.row_entry[14] == 2 && p.row_entry[16] == 2);
    // 16 streams with 7 drafts each: 128 rows, 8 per stream.
    std::vector<StreamState> many(16, make_stream(1000, 1, 100000, 1000));
    std::vector<std::vector<int32_t>> d16(16, std::vector<int32_t>(7, 2));
    const RoundPlan big = compose_round(many, d16);
    CHECK(big.rows() == 128 && big.entries.size() == 16 && big.entries[15].row0 == 120);
    // A plain round (no drafts) has one row per stream.
    CHECK(compose_round(many, d16, 0).rows() == 16);
    CHECK(compose_round({}, {}).rows() == 0);
    CHECK_THROWS(compose_round(st, {{1}}));
    st[0].anchor = -1;
    CHECK_THROWS(compose_round(st, drafts));
}

void test_apply() {
    const int32_t d[7] = {11, 12, 13, 14, 15, 16, 17};
    const int32_t eos = 99;
    {
        StreamState s = make_stream(100, 7, 4096, 64);
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 3;
        a.next_token = 50;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted == (std::vector<int32_t>{11, 12, 13, 50}));
        CHECK(o.commit.kept == 4 && o.commit.new_len == 104 && !o.finished);
        CHECK(s.len == 104 && s.anchor == 50 && s.remaining == 60 && !s.done);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 64);   // nothing kept: one token, one committed row
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.next_token = 50;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted == (std::vector<int32_t>{50}) && o.commit.kept == 1 && s.len == 101 && s.anchor == 50 && s.remaining == 63);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 64);   // all kept and the bonus: 8 tokens, 8 rows
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 7;
        a.next_token = 50;
        a.bonus = true;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted.size() == 8 && o.emitted[7] == 50 && o.commit.kept == 8 && s.len == 108 && s.remaining == 56);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 64);   // an end token in the kept drafts cuts the list
        const int32_t de[7] = {11, eos, 13, 14, 15, 16, 17};
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 5;
        a.next_token = 50;
        const StreamOutcome o = apply_accept(s, e, a, de, eos);
        CHECK(o.emitted == (std::vector<int32_t>{11, eos}) && o.finished && s.done && s.len == 102 && o.commit.kept == 2);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 64);   // the end token as the replacement
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 1;
        a.next_token = eos;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted == (std::vector<int32_t>{11, eos}) && o.finished && s.done);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 64);   // no end token is defined
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 1;
        a.next_token = eos;
        CHECK(!apply_accept(s, e, a, d, -1).finished);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 3);    // token limit: 2 drafts fit in the round
        const RoundEntry e{0, 0, 2, 100};
        AcceptResult a;
        a.accepted = 2;
        a.next_token = 50;
        a.bonus = true;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted.size() == 3 && o.finished && s.remaining == 0 && s.done);
    }
    {
        StreamState s = make_stream(100, 7, 4096, 2);    // a round with more drafts than the limit: the list is cut
        const RoundEntry e{0, 0, 7, 100};
        AcceptResult a;
        a.accepted = 6;
        a.next_token = 50;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted == (std::vector<int32_t>{11, 12}) && o.commit.kept == 2 && s.anchor == 12 && s.done);
    }
    {
        StreamState s = make_stream(4094, 7, 4096, 64);  // context limit: the stream ends when the capacity is full
        const RoundEntry e{0, 0, 1, 4094};
        AcceptResult a;
        a.accepted = 1;
        a.next_token = 50;
        a.bonus = true;
        const StreamOutcome o = apply_accept(s, e, a, d, eos);
        CHECK(o.emitted.size() == 2 && s.len == 4096 && s.done && o.finished);
    }
    StreamState s = make_stream(100, 7, 4096, 64);
    AcceptResult bad;
    bad.accepted = 8;
    CHECK_THROWS(apply_accept(s, RoundEntry{0, 0, 7, 100}, bad, d, eos));
    bad.accepted = -1;
    CHECK_THROWS(apply_accept(s, RoundEntry{0, 0, 7, 100}, bad, d, eos));
    AcceptResult ok;
    ok.next_token = 1;
    CHECK_THROWS(apply_accept(s, RoundEntry{0, 0, 7, 99}, ok, d, eos));   // the round is not at the stream position
    s.done = true;
    CHECK_THROWS(apply_accept(s, RoundEntry{0, 0, 7, 100}, ok, d, eos));
    s.done = false;
    s.remaining = 0;
    CHECK_THROWS(apply_accept(s, RoundEntry{0, 0, 7, 100}, ok, d, eos));
}

void test_stats() {
    AcceptStats st;
    CHECK(st.tokens_per_round() == 0.0 && st.accept_rate() == 0.0);
    st.add(7, 3, 4);
    st.add(7, 0, 1);
    st.add(7, 7, 8);
    st.add(2, 2, 3);
    CHECK(st.rounds == 4 && st.drafted == 23 && st.accepted == 12 && st.emitted == 16);
    CHECK(st.hist[0] == 1 && st.hist[2] == 1 && st.hist[3] == 1 && st.hist[7] == 1 && st.hist[1] == 0);
    CHECK(st.tokens_per_round() == 4.0);
    CHECK(st.accept_rate() == 12.0 / 23.0);
    CHECK_THROWS(st.add(8, 0, 1));
    CHECK_THROWS(st.add(-1, 0, 1));
    CHECK_THROWS(st.add(3, 4, 1));
    CHECK_THROWS(st.add(3, -1, 1));
}

// Toy target: the next token is a fixed function of the last 3 tokens (a model with state).
int32_t toy_next(const std::vector<int32_t>& seq) {
    const size_t n = seq.size();
    uint64_t h = 1469598103934665603ull;
    for (size_t i = n >= 3 ? n - 3 : 0; i < n; ++i) h = (h ^ static_cast<uint64_t>(seq[i])) * 1099511628211ull;
    return static_cast<int32_t>((h >> 20) % 50);   // token 49 is the end token
}

// Toy drafter: right with a rate that depends on the position; else a wrong token.
std::vector<int32_t> toy_drafts(std::vector<int32_t> seq, SplitMix64Source& rng, int n) {
    std::vector<int32_t> d;
    for (int i = 0; i < n; ++i) {
        int32_t t = toy_next(seq);
        if (rng.uniform() < 0.3) t = (t + 1) % 50;
        d.push_back(t);
        seq.push_back(t);
    }
    return d;
}

// Full loop for N streams: rounds from compose_round, greedy accept, apply_accept. The output of each stream
// must be equal to plain greedy generation with the same limits.
void test_generation_loop() {
    SplitMix64Source rng(7);
    const int32_t eos = 49;
    AcceptStats stats;
    for (int trial = 0; trial < 50; ++trial) {
        const int N = 1 + static_cast<int>(rng.next_u64() % 16);
        std::vector<std::vector<int32_t>> seq(static_cast<size_t>(N)), plain(static_cast<size_t>(N));
        std::vector<StreamState> st(static_cast<size_t>(N));
        for (int s = 0; s < N; ++s) {
            const size_t si = static_cast<size_t>(s);
            const int prompt = 1 + static_cast<int>(rng.next_u64() % 20);
            for (int i = 0; i < prompt; ++i) seq[si].push_back(static_cast<int32_t>(rng.next_u64() % 49));
            const int64_t max_new = 1 + static_cast<int64_t>(rng.next_u64() % 40);
            const int64_t max_len = prompt + 1 + static_cast<int64_t>(rng.next_u64() % 60);
            // Plain greedy generation: stop at the end token, at max_new tokens, or when the context is full
            // (a token at position p can be emitted when the positions 0..p - 1 fit: p <= max_len).
            plain[si] = seq[si];
            for (int64_t k = 0; k < max_new && static_cast<int64_t>(plain[si].size()) <= max_len; ++k) {
                const int32_t t = toy_next(plain[si]);
                plain[si].push_back(t);
                if (t == eos) break;
            }
            // The first new token comes from the prefill of the prompt.
            const int32_t first = toy_next(seq[si]);
            st[si] = make_stream(prompt, first, max_len, max_new - 1);
            seq[si].push_back(first);
            st[si].done = first == eos || st[si].remaining < 1 || st[si].len >= st[si].max_len;
        }
        for (int guard = 0; guard < 1000; ++guard) {
            std::vector<std::vector<int32_t>> drafts(static_cast<size_t>(N));
            for (int s = 0; s < N; ++s) {
                const int b = draft_budget(st[static_cast<size_t>(s)]);
                if (b > 0) drafts[static_cast<size_t>(s)] = toy_drafts(seq[static_cast<size_t>(s)], rng, b);
            }
            const RoundPlan plan = compose_round(st, drafts);
            if (plan.rows() == 0) break;
            for (const RoundEntry& e : plan.entries) {
                const size_t si = static_cast<size_t>(e.stream);
                // Target: argmax of each row = toy_next of the sequence up to that row.
                std::vector<int32_t> ctx(seq[si].begin(), seq[si].end() - 1), target;
                for (int r = 0; r <= e.n_drafts; ++r) {
                    ctx.push_back(plan.tokens[static_cast<size_t>(e.row0 + r)]);
                    CHECK(plan.positions[static_cast<size_t>(e.row0 + r)] == static_cast<int64_t>(ctx.size()) - 1);
                    target.push_back(toy_next(ctx));
                }
                const int32_t* d = plan.tokens.data() + e.row0 + 1;
                const AcceptResult a = accept_greedy(target.data(), d, e.n_drafts);
                const StreamOutcome o = apply_accept(st[si], e, a, d, eos);
                stats.add(e.n_drafts, a.accepted, static_cast<int>(o.emitted.size()));
                seq[si].insert(seq[si].end(), o.emitted.begin(), o.emitted.end());
                CHECK(st[si].len == static_cast<int64_t>(seq[si].size()) - 1);
            }
        }
        for (int s = 0; s < N; ++s) CHECK(seq[static_cast<size_t>(s)] == plain[static_cast<size_t>(s)]);
    }
    std::printf("toy generation: %llu stream rounds, %.2f tokens per round, accept rate %.3f\n",
                static_cast<unsigned long long>(stats.rounds), stats.tokens_per_round(), stats.accept_rate());
    CHECK(stats.rounds > 100 && stats.tokens_per_round() > 1.5);
}

}  // namespace

int main(int, char**) {
    test_budget();
    test_compose();
    test_apply();
    test_stats();
    test_generation_loop();
    return test_result("spec_round");
}
