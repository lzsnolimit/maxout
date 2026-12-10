// Host tests of the rollback bookkeeping (src/spec/rollback.hpp).
// The simulation holds a small copy of the state of one stream (one global cache, one window ring, one
// convolution state). Each stored value is a function of (position, token), so a value of a rejected row is
// different from every value of the plain path. After each round the state of the speculative path must be equal
// to the state of the plain path that read only the kept tokens.
#include <array>
#include <cstdint>
#include <vector>

#include "mini_test.hpp"
#include "spec/accept.hpp"
#include "spec/rollback.hpp"

using namespace mx::spec;

namespace {

uint64_t value_of(int64_t pos, int32_t token) { return static_cast<uint64_t>(pos) * 1000003ull + static_cast<uint64_t>(token) + 1; }

struct ToyState {
    int64_t cap;
    int64_t len = 0;
    std::vector<uint64_t> global;          // one entry per position
    std::vector<uint64_t> ring;            // cap slots; 0 = never written
    std::array<uint64_t, 3> conv{};        // inputs of the last 3 positions, oldest first; 0 = before the start
    explicit ToyState(int64_t c) : cap(c), ring(static_cast<size_t>(c), 0) {}

    // Plain forward of one token (the definition of the correct state).
    void plain(int32_t token) {
        const uint64_t v = value_of(len, token);
        global.resize(static_cast<size_t>(len) + 1);
        global[static_cast<size_t>(len)] = v;
        ring[static_cast<size_t>(len % cap)] = v;
        conv = {conv[1], conv[2], v};
        ++len;
    }
};

// Entries that later queries can read must be equal: the committed global entries, the ring slots of the last
// `cap` committed positions, the convolution state, the length.
void check_equal(const ToyState& a, const ToyState& b) {
    CHECK(a.len == b.len);
    CHECK(a.conv == b.conv);
    for (int64_t p = 0; p < b.len; ++p) CHECK(a.global[static_cast<size_t>(p)] == b.global[static_cast<size_t>(p)]);
    for (int64_t p = b.len > b.cap ? b.len - b.cap : 0; p < b.len; ++p)
        CHECK(a.ring[static_cast<size_t>(p % b.cap)] == b.ring[static_cast<size_t>(p % b.cap)]);
}

// Eager write: the forward writes all rows; then the rollback restores.
void eager_round(ToyState& s, const std::vector<int32_t>& tokens, int kept, bool skip_restore = false) {
    const int rows = static_cast<int>(tokens.size());
    const int64_t pos0 = s.len;
    const std::array<uint64_t, 3> conv_before = s.conv;
    std::vector<uint64_t> saved;
    const std::vector<RingSlot> saves = ring_saves(pos0, rows, s.cap);
    for (const RingSlot& r : saves) {
        CHECK(r.slot == r.old_pos % s.cap);
        saved.push_back(s.ring[static_cast<size_t>(r.slot)]);
    }
    std::vector<uint64_t> inputs;
    s.global.resize(static_cast<size_t>(pos0 + rows));
    for (int r = 0; r < rows; ++r) {
        const uint64_t v = value_of(pos0 + r, tokens[static_cast<size_t>(r)]);
        inputs.push_back(v);
        s.global[static_cast<size_t>(pos0 + r)] = v;
        s.ring[static_cast<size_t>((pos0 + r) % s.cap)] = v;
        s.conv = {s.conv[1], s.conv[2], v};
    }
    // Rollback.
    const CommitPlan plan = commit_plan(pos0, rows, kept);
    s.len = plan.new_len;
    if (!skip_restore) {
        for (const RingSlot& r : ring_restores(pos0, rows, kept, s.cap)) {
            size_t i = 0;
            while (saves[i].row != r.row) ++i;
            s.ring[static_cast<size_t>(r.slot)] = saved[i];
        }
    }
    for (int i = 0; i < 3; ++i) {
        const ConvSource c = plan.conv[static_cast<size_t>(i)];
        s.conv[static_cast<size_t>(i)] = c.from_round ? inputs[static_cast<size_t>(c.index)] : conv_before[static_cast<size_t>(c.index)];
    }
}

// Deferred commit: the round writes nothing; the kept rows are committed after the accept rule.
void deferred_round(ToyState& s, const std::vector<int32_t>& tokens, int kept) {
    const int64_t pos0 = s.len;
    const CommitPlan plan = commit_plan(pos0, static_cast<int>(tokens.size()), kept);
    const std::array<uint64_t, 3> conv_before = s.conv;
    s.global.resize(static_cast<size_t>(plan.global_first + plan.global_rows));
    for (int r = 0; r < plan.kept; ++r) {
        const uint64_t v = value_of(pos0 + r, tokens[static_cast<size_t>(r)]);
        s.global[static_cast<size_t>(plan.global_first + r)] = v;
        s.ring[static_cast<size_t>((pos0 + r) % s.cap)] = v;
    }
    for (int i = 0; i < 3; ++i) {
        const ConvSource c = plan.conv[static_cast<size_t>(i)];
        s.conv[static_cast<size_t>(i)] = c.from_round ? value_of(pos0 + c.index, tokens[static_cast<size_t>(c.index)]) : conv_before[static_cast<size_t>(c.index)];
    }
    s.len = plan.new_len;
}

void test_ring_plans() {
    // Ring of 1,024 slots, round of 8 rows at position 2,000: each row overwrites the position 1,024 before it.
    const std::vector<RingSlot> s = ring_saves(2000, 8, 1024);
    CHECK(s.size() == 8);
    CHECK(s[0].row == 0 && s[0].slot == 2000 % 1024 && s[0].old_pos == 976);
    CHECK(s[7].row == 7 && s[7].slot == 2007 % 1024 && s[7].old_pos == 983);
    // Before the ring is full, only the rows at positions >= cap overwrite a committed position.
    const std::vector<RingSlot> early = ring_saves(1020, 8, 1024);
    CHECK(early.size() == 4 && early[0].row == 4 && early[0].slot == 0 && early[0].old_pos == 0);
    CHECK(ring_saves(100, 8, 1024).empty());
    // Wrap of the slot index inside one round.
    const std::vector<RingSlot> wrap = ring_saves(2044, 8, 1024);
    CHECK(wrap[3].slot == 1023 && wrap[4].slot == 0);
    // Restore: the slots of the rows that are not kept.
    const std::vector<RingSlot> r3 = ring_restores(2000, 8, 3, 1024);
    CHECK(r3.size() == 5 && r3[0].row == 3 && r3[4].row == 7);
    CHECK(ring_restores(2000, 8, 8, 1024).empty());
    CHECK(ring_restores(100, 8, 1, 1024).empty());
    // The restore is necessary: with 1 kept row the next query is at position 2,001 and reads 978..2,001.
    // The old positions of the rows 2..7 (978..983) are in this range; the old position of row 1 (977) is not.
    CHECK(!ring_entry_is_live(977, 2001, 1024));
    for (int row = 2; row < 8; ++row) CHECK(ring_entry_is_live(2000 + row - 1024, 2001, 1024));
    CHECK(!ring_entry_is_live(-1, 5, 1024));
    CHECK_THROWS(ring_saves(0, 9, 8));        // more rows than slots
    CHECK_THROWS(ring_saves(0, 8, 0));
    CHECK_THROWS(ring_saves(-1, 8, 1024));
    CHECK_THROWS(ring_saves(0, 0, 1024));
    CHECK_THROWS(ring_restores(0, 8, 0, 1024));
    CHECK_THROWS(ring_restores(0, 8, 9, 1024));
}

void test_conv_sources() {
    // Same rule as kernel k_state_update: new entry i = round row T - 3 + i, or old entry i + T when that is below 0.
    for (int kept = 1; kept <= 8; ++kept) {
        const std::array<ConvSource, 3> s = conv_state_sources(kept);
        for (int i = 0; i < 3; ++i) {
            const int t = kept - 3 + i;
            if (t >= 0) CHECK(s[static_cast<size_t>(i)] == (ConvSource{true, t}));
            else CHECK(s[static_cast<size_t>(i)] == (ConvSource{false, i + kept}));
        }
    }
    const std::array<ConvSource, 3> one = conv_state_sources(1);
    CHECK(one[0] == (ConvSource{false, 1}) && one[1] == (ConvSource{false, 2}) && one[2] == (ConvSource{true, 0}));
    const std::array<ConvSource, 3> two = conv_state_sources(2);
    CHECK(two[0] == (ConvSource{false, 2}) && two[1] == (ConvSource{true, 0}) && two[2] == (ConvSource{true, 1}));
    static_assert(conv_state_sources(5)[0].index == 2);
}

void test_commit_plan() {
    const CommitPlan p = commit_plan(500, 8, 3);
    CHECK(p.kept == 3 && p.new_len == 503);
    CHECK(p.global_first == 500 && p.global_rows == 3 && p.global_dead_first == 503 && p.global_dead_rows == 5);
    CHECK(p.draft_ctx_first == 500 && p.draft_ctx_rows == 3 && p.f_rnn_row == 2);
    CHECK(p.conv == conv_state_sources(3));
    const CommitPlan all = commit_plan(0, 8, 8);
    CHECK(all.new_len == 8 && all.global_dead_rows == 0 && all.f_rnn_row == 7);
    CHECK_THROWS(commit_plan(0, 8, 0));
    CHECK_THROWS(commit_plan(0, 8, 9));
    CHECK_THROWS(commit_plan(-1, 8, 1));
    CHECK_THROWS(commit_plan(0, 0, 1));
    // Undo memory of an eager-write engine for a round of 8 rows.
    const UndoBytes u = undo_bytes(8);
    CHECK(u.ring == 40 * 8 * 4096);
    CHECK(u.conv_state == 1916928);          // = KvGeometry::kConvBytes of src/cache/kv_pool.hpp
    CHECK(u.conv_inputs == 48 * 8 * 13312);
    CHECK(u.total() == 8339456);
}

// Random rounds on a small ring (16 slots), both engine designs, against the plain path.
void test_simulation() {
    SplitMix64Source rng(4242);
    for (int trial = 0; trial < 200; ++trial) {
        const int64_t cap = 16;
        ToyState plain(cap), eager(cap), deferred(cap);
        // A prompt of 0..39 tokens (the ring is empty, partly full or full at the first round).
        const int prompt = static_cast<int>(rng.next_u64() % 40);
        for (int i = 0; i < prompt; ++i) {
            const int32_t t = static_cast<int32_t>(rng.next_u64() % 1000);
            plain.plain(t);
            eager.plain(t);
            deferred.plain(t);
        }
        for (int round = 0; round < 30; ++round) {
            const int rows = 1 + static_cast<int>(rng.next_u64() % 8);
            const int kept = 1 + static_cast<int>(rng.next_u64() % static_cast<uint64_t>(rows));
            std::vector<int32_t> tokens;
            for (int r = 0; r < rows; ++r) tokens.push_back(static_cast<int32_t>(rng.next_u64() % 1000));
            for (int r = 0; r < kept; ++r) plain.plain(tokens[static_cast<size_t>(r)]);
            eager_round(eager, tokens, kept);
            deferred_round(deferred, tokens, kept);
            check_equal(eager, plain);
            check_equal(deferred, plain);
        }
    }
}

// Control: without the ring restore the eager path is wrong (the test above can fail).
void test_simulation_control() {
    const int64_t cap = 16;
    ToyState plain(cap), eager(cap);
    for (int i = 0; i < 40; ++i) {
        plain.plain(i);
        eager.plain(i);
    }
    const std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    plain.plain(tokens[0]);
    eager_round(eager, tokens, 1, true);
    int wrong = 0;
    for (int64_t p = plain.len - cap; p < plain.len; ++p)
        wrong += eager.ring[static_cast<size_t>(p % cap)] != plain.ring[static_cast<size_t>(p % cap)] ? 1 : 0;
    CHECK(wrong == 7);   // the 7 slots of the rejected rows hold rejected values
}

}  // namespace

int main(int, char**) {
    test_ring_plans();
    test_conv_sources();
    test_commit_plan();
    test_simulation();
    test_simulation_control();
    return test_result("spec_rollback");
}
