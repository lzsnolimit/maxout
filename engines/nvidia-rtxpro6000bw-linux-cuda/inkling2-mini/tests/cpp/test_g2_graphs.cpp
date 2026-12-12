// Host test of the rules of node G2 (src/spec/g2_graphs.hpp): the switches, the padding plan of a verify round
// with short runs, the graph cache of the draft step and the counter line. No device code.
// What this test can show: the row maps of a padded round and the order of direct, recorded and replayed draft
// steps. The model of a round below gives a row a value from the state of its stream and the earlier rows of its
// run (the property of the round kernels that the padding uses); it does not show the bits of the device.
// The card check is EVIDENCE/G2_card.sh of the node (bit step).
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_test.hpp"
#include "spec/g2_graphs.hpp"

using namespace mx;

namespace {

struct Row {
    int slot;
    int32_t token;
};
struct Run {
    int slot = 0, t0 = 0, len = 0;
};

G2Switches switches_of(const std::map<std::string, std::string>& env) {
    return read_g2_switches([&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

// A model of a verify round: the greedy token of row j of a run is a hash of the slot, the position of the stream
// and the tokens of the rows 0..j of the run. Returns the runs as the engine builds them (adjacent rows of a slot).
std::vector<Run> model_round(const std::vector<Row>& rows, const std::vector<int64_t>& pos, std::vector<int32_t>& greedy) {
    std::vector<Run> runs;
    greedy.assign(rows.size(), 0);
    uint64_t h = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        if (runs.empty() || runs.back().slot != rows[r].slot) {
            runs.push_back(Run{rows[r].slot, static_cast<int>(r), 0});
            h = 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(rows[r].slot + 1) + static_cast<uint64_t>(pos[static_cast<size_t>(rows[r].slot)]);
        }
        ++runs.back().len;
        h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(rows[r].token))) * 0x100000001B3ull;
        greedy[r] = static_cast<int32_t>((h >> 20) & 0xFFFFF);
    }
    return runs;
}

std::vector<Row> rows_of(const std::vector<int>& slots, const std::vector<int>& lens) {
    std::vector<Row> rows;
    int32_t t = 100;
    for (size_t i = 0; i < slots.size(); ++i)
        for (int j = 0; j < lens[i]; ++j) rows.push_back(Row{slots[i], t += 7});
    return rows;
}

void test_switches() {
    G2Switches s = switches_of({});
    CHECK(s.min_rows == 64 && switches_of({{"MX_G2_SHORT_MINROWS", "0"}}).min_rows == 0 && switches_of({{"MX_G2_SHORT_MINROWS", "512"}}).min_rows == 512);
    CHECK(s.short_on && !s.draft_on && s.max_pad == 16 && s.draft_after == 15 && !s.stats);   // the defaults of docs/idea-log-G2.md sections 2 and 3
    s = switches_of({{"MX_G2_SHORT", "0"}, {"MX_G2_DRAFT", "1"}, {"MX_G2_SHORT_PAD", "120"}, {"MX_FAST_STATS", "1"}, {"MX_G2_DRAFT_AFTER", "1000000"}});
    CHECK(!s.short_on && s.draft_on && s.max_pad == 120 && s.stats && s.draft_after == 1000000);
    CHECK(switches_of({{"MX_G2_DRAFT_AFTER", "1"}}).draft_after == 1);
    s = switches_of({{"MX_G2_SHORT", "1"}, {"MX_G2_DRAFT", "0"}, {"MX_G2_SHORT_PAD", "0"}, {"MX_REF", "0"}, {"MX_FAST_STATS", ""}});
    CHECK(s.short_on && !s.draft_on && s.max_pad == 0 && !s.stats);
    s = switches_of({{"MX_REF", "1"}, {"MX_G2_SHORT", "1"}, {"MX_G2_DRAFT", "1"}});
    CHECK(!s.short_on && !s.draft_on);
    for (const char* bad : {"MX_G2_SHORT=2", "MX_G2_SHORT=x", "MX_G2_DRAFT=-1", "MX_G2_DRAFT=1x", "MX_G2_SHORT_PAD=121", "MX_G2_SHORT_PAD=-1", "MX_G2_DRAFT_AFTER=0", "MX_G2_DRAFT_AFTER=1000001", "MX_FAST_STATS=2", "MX_REF=2"}) {
        const std::string b = bad;
        const size_t eq = b.find('=');
        CHECK_THROWS(switches_of({{b.substr(0, eq), b.substr(eq + 1)}}));
    }
    for (int r = 0; r < kG2ShortResults; ++r) CHECK(std::string(g2_short_name(r)) != "?");
    CHECK(std::string(g2_short_name(-1)) == "?" && std::string(g2_short_name(kG2ShortResults)) == "?");
    for (int w = 0; w < kG2DwCount; ++w) CHECK(std::string(g2_draft_why_name(w)) != "?");
    CHECK(std::string(g2_draft_why_name(-1)) == "?" && std::string(g2_draft_why_name(kG2DwCount)) == "?");
}

// The padded round gives the rows of the caller the tokens of the round without padding, and the runs get the
// true lengths.
void pad_case(const std::vector<int>& slots, const std::vector<int>& lens, int max_pad) {
    const int S = 6;
    const std::vector<int64_t> pos = {40, 1000, 7, 300, 2047, 90};
    const std::vector<Row> rows = rows_of(slots, lens);
    const int R = static_cast<int>(rows.size());
    G2Switches sw;
    sw.max_pad = max_pad;
    sw.min_rows = 0;   // the rule of the row count has its own checks below
    G2ShortPlan<Row> p;
    int room_calls = 0;
    const G2ShortResult res = g2_short_plan(sw, true, rows.data(), R, 8 * S, S, [&](int) { ++room_calls; return int64_t{1000}; }, p);
    bool full = true;
    int pad = 0;
    for (int n : lens) {
        full = full && n == 8;
        pad += 8 - n;
    }
    if (full) {
        CHECK(res == kG2Full && room_calls == 0);
        return;
    }
    if (pad > max_pad) {
        CHECK(res == kG2PadLimit && room_calls == 0);
        return;
    }
    CHECK(res == kG2Padded);
    const bool shape = static_cast<int>(p.rows.size()) == 8 * static_cast<int>(slots.size()) && static_cast<int>(p.row_of.size()) == R && p.len == lens;
    CHECK(shape);
    if (res != kG2Padded || !shape) return;
    // Layout: run i at the rows 8 i .. 8 i + 7; the rows of the caller first, then copies of the first row.
    int at = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        for (int j = 0; j < 8; ++j) {
            const Row& q = p.rows[i * 8 + static_cast<size_t>(j)];
            const Row& want = rows[static_cast<size_t>(at + (j < lens[i] ? j : 0))];
            CHECK(q.slot == slots[i] && q.token == want.token);
            if (j < lens[i]) CHECK(p.row_of[static_cast<size_t>(at + j)] == static_cast<int>(i) * 8 + j);
        }
        at += lens[i];
    }
    std::vector<int32_t> g_plain, g_pad, out(static_cast<size_t>(R), -1);
    const std::vector<Run> runs_plain = model_round(rows, pos, g_plain);
    std::vector<Run> runs_pad = model_round(p.rows, pos, g_pad);
    CHECK(runs_pad.size() == runs_plain.size());
    for (const Run& r : runs_pad) CHECK(r.len == 8);
    g2_short_finish(p, runs_pad, g_pad.data(), out.data());
    CHECK(out == g_plain);
    for (size_t i = 0; i < runs_pad.size(); ++i) CHECK(runs_pad[i].slot == runs_plain[i].slot && runs_pad[i].len == runs_plain[i].len && runs_pad[i].t0 == static_cast<int>(i) * 8);
}

void test_short_plan() {
    pad_case({0, 1, 2}, {8, 8, 8}, 16);
    pad_case({0, 1, 2}, {8, 7, 8}, 16);
    pad_case({2, 0, 5, 3}, {1, 8, 4, 7}, 16);
    pad_case({4}, {1}, 16);
    pad_case({4}, {1}, 7);
    pad_case({4}, {1}, 6);        // above the limit
    pad_case({0, 1, 2, 3, 4, 5}, {7, 6, 5, 4, 3, 2}, 120);
    pad_case({0, 1, 2, 3, 4, 5}, {7, 6, 5, 4, 3, 2}, 21);
    pad_case({0, 1, 2, 3, 4, 5}, {7, 6, 5, 4, 3, 2}, 20);   // above the limit
    pad_case({1, 0}, {8, 3}, 0);                             // no padding row allowed
    for (int a = 1; a <= 8; ++a)
        for (int b = 1; b <= 8; ++b) pad_case({3, 1}, {a, b}, 16);

    G2Switches sw;
    sw.min_rows = 0;   // the rule of the row count is checked apart
    G2ShortPlan<Row> p;
    auto room = [](int) { return int64_t{1000}; };
    const std::vector<Row> rows = rows_of({0, 1}, {8, 5});
    const int R = static_cast<int>(rows.size());
    // Switch off; a round that cannot use a graph.
    G2Switches off = sw;
    off.short_on = false;
    CHECK(g2_short_plan(off, true, rows.data(), R, 64, 4, room, p) == kG2ShortOff);
    CHECK(g2_short_plan(sw, false, rows.data(), R, 64, 4, room, p) == kG2NoGraph);
    {
        G2Switches few = sw;
        few.min_rows = R + 1;   // a round with fewer real rows than the limit is not padded
        const G2ShortResult rf = g2_short_plan(few, true, rows.data(), R, 64, 4, room, p);
        few.min_rows = R;
        CHECK((rf == kG2PadLimit || rf == kG2Full) && g2_short_plan(few, true, rows.data(), R, 64, 4, room, p) == g2_short_plan(sw, true, rows.data(), R, 64, 4, room, p));
    }
    // Rows that the engine refuses: no rows, a slot out of range, two runs of one slot, a run of 9 rows.
    CHECK(g2_short_plan(sw, true, rows.data(), 0, 64, 4, room, p) == kG2BadRows);
    CHECK(g2_short_plan(sw, true, rows.data(), R, 64, 0, room, p) == kG2BadRows);
    CHECK(g2_short_plan(sw, true, rows.data(), R, 64, 1, room, p) == kG2BadRows);
    std::vector<Row> bad = rows_of({0, -1}, {8, 2});
    CHECK(g2_short_plan(sw, true, bad.data(), static_cast<int>(bad.size()), 64, 4, room, p) == kG2BadRows);
    bad = rows_of({0, 1, 0}, {3, 2, 2});
    CHECK(g2_short_plan(sw, true, bad.data(), static_cast<int>(bad.size()), 64, 4, room, p) == kG2BadRows);
    bad = rows_of({0, 1}, {9, 2});
    CHECK(g2_short_plan(sw, true, bad.data(), static_cast<int>(bad.size()), 64, 4, room, p) == kG2BadRows);
    // The row limit of a round: 2 runs need 16 rows.
    CHECK(g2_short_plan(sw, true, rows.data(), R, 15, 4, room, p) == kG2MaxRows);
    CHECK(g2_short_plan(sw, true, rows.data(), R, 16, 4, room, p) == kG2Padded);
    // Context limit: only the short run needs 8 free positions (the full run has its rows from the caller).
    std::vector<int> asked;
    auto room2 = [&](int s) {
        asked.push_back(s);
        return s == 1 ? int64_t{7} : int64_t{8};
    };
    CHECK(g2_short_plan(sw, true, rows.data(), R, 64, 4, room2, p) == kG2Room);
    CHECK(asked == std::vector<int>({1}));
    auto room3 = [](int s) { return s == 1 ? int64_t{8} : int64_t{0}; };
    CHECK(g2_short_plan(sw, true, rows.data(), R, 64, 4, room3, p) == kG2Padded);
    // g2_short_finish refuses runs that are not the runs of the plan.
    std::vector<Run> one(1);
    std::vector<int32_t> g(16, 0), out(static_cast<size_t>(R), 0);
    CHECK_THROWS(g2_short_finish(p, one, g.data(), out.data()));
}

void test_draft_cache() {
    // Keys: each term changes the key.
    const uint32_t k0 = g2_draft_key(16, false, true, true, false);
    CHECK(k0 != g2_draft_key(15, false, true, true, false) && k0 != g2_draft_key(16, true, true, true, false) && k0 != g2_draft_key(16, false, false, true, false) &&
          k0 != g2_draft_key(16, false, true, false, false) && k0 != g2_draft_key(16, false, true, true, true));
    CHECK(g2_draft_key(16, false, true, true, false) == k0);
    std::vector<uint32_t> keys;   // run-time calls: 16 stream counts x 16 flag sets give 256 different keys
    std::vector<int> counts;
    for (int S = 1; S <= 16; ++S) counts.push_back(S);
    for (int S : counts)
        for (int f = 0; f < 16; ++f) {
            const uint32_t k = g2_draft_key(S, f & 1, f & 2, f & 4, f & 8);
            bool is_new = true;
            for (uint32_t o : keys) is_new = is_new && o != k;
            CHECK(is_new);
            keys.push_back(k);
        }

    G2Switches sw;
    sw.min_rows = 0;   // the rule of the row count is checked apart
    sw.draft_after = 1;   // the second step of a key records
    G2DraftCache c;
    c.max_entries = 2;
    int g1 = 0, g2 = 0;
    CHECK_THROWS(c.exec());
    CHECK_THROWS(c.store(&g1, 1.0));
    // Key A: direct, record, replay, replay.
    CHECK(c.next(sw, true, false, 10) == kG2Direct && c.at == -1);
    CHECK_THROWS(c.store(&g1, 1.0));   // no recording step
    CHECK(c.next(sw, true, false, 10) == kG2Record);
    CHECK_THROWS(c.exec());            // not stored yet
    CHECK_THROWS(c.store(nullptr, 1.0));
    c.store(&g1, 1.5);
    CHECK(c.exec() == &g1 && c.recorded == 1 && c.capture_ms == 1.5);
    CHECK_THROWS(c.store(&g2, 1.0));   // the entry has a graph
    CHECK(c.next(sw, true, false, 10) == kG2Replay && c.exec() == &g1);
    // A recording that failed (no store): the next step of the key records again.
    CHECK(c.next(sw, true, false, 11) == kG2Direct);
    CHECK(c.next(sw, true, false, 11) == kG2Record);
    CHECK(c.next(sw, true, false, 11) == kG2Record);
    c.store(&g2, 0.5);
    CHECK(c.next(sw, true, false, 10) == kG2Replay && c.exec() == &g1);
    CHECK(c.next(sw, true, false, 11) == kG2Replay && c.exec() == &g2);
    CHECK(c.graphs() == 2);
    // The cache is full: a new key launches direct each time.
    CHECK(c.next(sw, true, false, 12) == kG2Direct && c.next(sw, true, false, 12) == kG2Direct && c.entries.size() == 2);
    CHECK_THROWS(c.exec());
    // Switch off, a build without recording, the profiler of the draft step: direct, also for a key with a graph.
    G2Switches off = sw;
    off.draft_on = false;
    CHECK(c.next(off, true, false, 10) == kG2Direct);
    CHECK(c.next(sw, false, false, 10) == kG2Direct);
    CHECK(c.next(sw, true, true, 10) == kG2Direct);
    CHECK(c.steps == 13 && c.replayed == 3 && c.recorded == 2 && c.direct == 7);
    CHECK(c.why[kG2DwGraph] == 6 && c.why[kG2DwFirst] == 2 && c.why[kG2DwFull] == 2 && c.why[kG2DwOff] == 1 && c.why[kG2DwBuild] == 1 && c.why[kG2DwProf] == 1);
    CHECK(c.capture_ms == 2.0);

    // MX_G2_DRAFT_AFTER = 3: three direct steps of a key, then the recording; steps of another key between them do
    // not count; a step with the switch off does not count.
    {
        G2Switches s3;
        s3.draft_after = 3;
        G2DraftCache d;
        d.max_entries = 4;
        int g = 0;
        CHECK(d.next(s3, true, false, 7) == kG2Direct && d.next(s3, true, false, 8) == kG2Direct && d.next(s3, true, false, 7) == kG2Direct);
        CHECK(d.next(off, true, false, 7) == kG2Direct);
        CHECK(d.next(s3, true, false, 7) == kG2Direct && d.at == -1);
        CHECK(d.next(s3, true, false, 7) == kG2Record);
        d.store(&g, 1.0);
        CHECK(d.next(s3, true, false, 7) == kG2Replay && d.next(s3, true, false, 8) == kG2Direct);
        CHECK(d.why[kG2DwFirst] == 5 && d.why[kG2DwOff] == 1 && d.why[kG2DwGraph] == 2 && d.entries[0].seen == 3 && d.entries[1].seen == 2);
    }
    // The capture object of a build without recording does nothing.
    G2Capture cap;
    cap.begin();
    CHECK(cap.end() == nullptr);
    G2Capture::launch(nullptr);
    G2Capture::destroy(c);
    CHECK(c.graphs() == 2);
}

void test_counters() {
    G2Switches sw = switches_of({{"MX_G2_SHORT_PAD", "24"}, {"MX_G2_DRAFT", "1"}});
    G2ShortCounters sc;
    sc.add(kG2Padded, 5);
    sc.add(kG2Padded, 9);
    sc.add(kG2Full, 0);
    sc.add(kG2Room, 0);
    sc.add(kG2PadLimit, 0);
    sc.padded_replayed = 1;
    CHECK(sc.rounds == 5 && sc.pad_rows == 14 && sc.result[kG2Padded] == 2 && sc.result[kG2Full] == 1);
    const std::string none = g2_stats_json(sw, sc, nullptr);
    CHECK(none ==
          "{\"mx_g2_stats\": 1, \"MX_G2_SHORT\": 1, \"MX_G2_DRAFT\": 1, \"MX_G2_SHORT_PAD\": 24, \"MX_G2_DRAFT_AFTER\": 15, \"verify_rounds\": 5, \"short_padded\": 2, \"short_full\": 1, "
          "\"short_off\": 0, \"short_no_graph\": 0, \"short_bad_rows\": 0, \"short_room\": 1, \"short_max_rows\": 0, \"short_pad_limit\": 1, \"pad_rows\": 14, "
          "\"padded_replayed\": 1, \"draft_steps\": 0, \"draft_direct\": 0, \"draft_recorded\": 0, \"draft_replayed\": 0, \"draft_direct_first\": 0, "
          "\"draft_direct_off\": 0, \"draft_direct_build\": 0, \"draft_direct_prof\": 0, \"draft_direct_cache_full\": 0, \"draft_graphs\": 0, "
          "\"draft_capture_ms\": 0.000}");
    G2DraftCache c;
    c.max_entries = 4;
    int g = 0;
    sw.draft_after = 1;
    c.next(sw, true, false, 1);
    c.next(sw, true, false, 1);
    c.store(&g, 2.25);
    c.next(sw, true, false, 1);
    sw.short_on = sw.draft_on = false;
    c.next(sw, true, false, 1);
    const std::string with = g2_stats_json(sw, sc, &c);
    CHECK(with.find("\"MX_G2_SHORT\": 0, \"MX_G2_DRAFT\": 0") != std::string::npos);
    CHECK(with.find("\"draft_steps\": 4, \"draft_direct\": 2, \"draft_recorded\": 1, \"draft_replayed\": 1, \"draft_direct_first\": 1, \"draft_direct_off\": 1") !=
          std::string::npos);
    CHECK(with.find("\"draft_graphs\": 1, \"draft_capture_ms\": 2.250}") != std::string::npos);
}

}  // namespace

int main() {
    test_switches();
    test_short_plan();
    test_draft_cache();
    test_counters();
    return test_result("test_g2_graphs");
}
