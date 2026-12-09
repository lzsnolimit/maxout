// Composition of one verify round for N streams, and the state change of each stream after the accept rule.
// Host logic only. Layout and rules: docs/DRAFT_MODEL.md, section 4.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "spec/accept.hpp"
#include "spec/rollback.hpp"

namespace mx::spec {

// Decode state of one stream between rounds.
struct StreamState {
    int64_t len = 0;           // committed positions: the target and the draft model hold the state of 0..len - 1
    int32_t anchor = -1;       // the last accepted token; its position is len; the target has not read it yet
    int64_t max_len = 0;       // capacity of the stream in positions (context limit)
    int64_t remaining = 0;     // new tokens that the stream may still emit after the anchor
    bool done = false;         // true: no more rounds (end token, token limit or context limit)
};

// Number of draft tokens that the stream can use in the next round; -1 when the stream cannot run a round.
// A round with n drafts reads the positions len..len + n and emits at most n + 1 tokens.
inline int draft_budget(const StreamState& s, int max_drafts = kMaxDrafts) {
    if (max_drafts < 0 || max_drafts > kMaxDrafts) throw std::invalid_argument("draft_budget: max_drafts out of range");
    if (s.done || s.remaining < 1 || s.len >= s.max_len) return -1;
    const int64_t by_tokens = s.remaining - 1;
    const int64_t by_context = s.max_len - s.len - 1;
    return static_cast<int>(std::min<int64_t>(max_drafts, std::min(by_tokens, by_context)));
}

// One stream of a round.
struct RoundEntry {
    int stream = 0;    // index of the stream in the caller's list
    int row0 = 0;      // first row of the stream in the round
    int n_drafts = 0;  // rows of the stream = n_drafts + 1
    int64_t pos0 = 0;  // position of row0
};

// All rows of one verify round, in stream order. Row row0 of a stream is its anchor; the next rows are its drafts.
struct RoundPlan {
    std::vector<RoundEntry> entries;
    std::vector<int32_t> tokens;      // one per row
    std::vector<int64_t> positions;   // one per row
    std::vector<int32_t> row_entry;   // index into entries, one per row
    int rows() const { return static_cast<int>(tokens.size()); }
};

// Builds the round. drafts[s] holds the draft tokens of stream s (it can be longer than the budget; only the
// first draft_budget() tokens are used; a shorter list gives a shorter stream block). Streams that cannot run are
// not in the plan.
inline RoundPlan compose_round(const std::vector<StreamState>& streams, const std::vector<std::vector<int32_t>>& drafts,
                               int max_drafts = kMaxDrafts) {
    if (streams.size() != drafts.size()) throw std::invalid_argument("compose_round: one draft list per stream is necessary");
    RoundPlan p;
    for (size_t s = 0; s < streams.size(); ++s) {
        const int budget = draft_budget(streams[s], max_drafts);
        if (budget < 0) continue;
        if (streams[s].anchor < 0) throw std::invalid_argument("compose_round: a stream has no anchor token");
        RoundEntry e;
        e.stream = static_cast<int>(s);
        e.row0 = p.rows();
        e.n_drafts = std::min<int>(budget, static_cast<int>(drafts[s].size()));
        e.pos0 = streams[s].len;
        const int32_t idx = static_cast<int32_t>(p.entries.size());
        for (int r = 0; r <= e.n_drafts; ++r) {
            p.tokens.push_back(r == 0 ? streams[s].anchor : drafts[s][static_cast<size_t>(r - 1)]);
            p.positions.push_back(e.pos0 + r);
            p.row_entry.push_back(idx);
        }
        p.entries.push_back(e);
    }
    return p;
}

// Result of one stream in one round.
struct StreamOutcome {
    std::vector<int32_t> emitted;   // new tokens of the stream, in order (1..n_drafts + 1 tokens)
    CommitPlan commit;              // state change; commit.kept = emitted.size()
    bool finished = false;
};

// Applies the result of the accept rule to the stream. The round gives the tokens drafts[0..accepted - 1] and
// next_token. The list is cut after the first end token and at the token limit of the stream; each emitted token
// j (0-based) needs the committed rows 0..j, so `kept` = number of emitted tokens. The last emitted token is the
// new anchor. eos < 0: no end token.
inline StreamOutcome apply_accept(StreamState& s, const RoundEntry& e, const AcceptResult& a, const int32_t* drafts, int32_t eos) {
    if (a.accepted < 0 || a.accepted > e.n_drafts) throw std::invalid_argument("apply_accept: accepted count out of range");
    if (s.done || s.remaining < 1 || e.pos0 != s.len) throw std::invalid_argument("apply_accept: the stream state does not match the round");
    StreamOutcome o;
    bool end = false;
    for (int i = 0; i <= a.accepted && !end && static_cast<int64_t>(o.emitted.size()) < s.remaining; ++i) {
        const int32_t t = i < a.accepted ? drafts[i] : a.next_token;
        o.emitted.push_back(t);
        end = eos >= 0 && t == eos;
    }
    const int kept = static_cast<int>(o.emitted.size());
    o.commit = commit_plan(e.pos0, e.n_drafts + 1, kept);
    s.len = o.commit.new_len;
    s.anchor = o.emitted.back();
    s.remaining -= kept;
    s.done = end || s.remaining < 1 || s.len >= s.max_len;
    o.finished = s.done;
    return o;
}

// Acceptance statistics: stream rounds by the number of kept draft tokens.
struct AcceptStats {
    std::array<uint64_t, kMaxDrafts + 1> hist{};   // hist[k]: stream rounds with k kept drafts
    uint64_t rounds = 0, drafted = 0, accepted = 0, emitted = 0;
    void add(int n_drafts, int accepted_drafts, int emitted_tokens) {
        if (n_drafts < 0 || n_drafts > kMaxDrafts || accepted_drafts < 0 || accepted_drafts > n_drafts)
            throw std::invalid_argument("AcceptStats: counts out of range");
        ++hist[static_cast<size_t>(accepted_drafts)];
        ++rounds;
        drafted += static_cast<uint64_t>(n_drafts);
        accepted += static_cast<uint64_t>(accepted_drafts);
        emitted += static_cast<uint64_t>(emitted_tokens);
    }
    double tokens_per_round() const { return rounds ? static_cast<double>(emitted) / static_cast<double>(rounds) : 0.0; }
    double accept_rate() const { return drafted ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0; }
};

}  // namespace mx::spec
