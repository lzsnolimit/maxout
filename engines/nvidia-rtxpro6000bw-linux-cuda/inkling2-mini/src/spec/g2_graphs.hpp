// Node G2: launch graphs for verify rounds with short runs and for the batched draft step.
// Host rules (switches, the padding plan of a verify round, the graph cache of the draft step, counters) and, in a
// CUDA build with the per-thread default stream (MX_N1_PT_STREAM, library mx_n1_engine), the capture helpers.
// Included by src/spec/draft_batch.cuh; the hooks are in src/spec/draft_batch.cuh (draft step) and in
// src/engine/batch_engine.cuh (verify round). Notes and numbers: docs/idea-log-G2.md.
//
// (a) MX_G2_SHORT (default 1; 0 = the present path). A verify round in which one run has fewer than 8 rows has no
//     launch graph: a recorded graph holds the grids of the run kernels, and the grids change with the runs. With
//     the switch on, such a round gets padding rows: each short run gets copies of its first row up to 8 rows, so
//     the round is a round of full runs and uses the launch graph of its run count. No new graph is recorded
//     for it and no kernel changes. A row of a run reads the stream state and the earlier rows of its run only,
//     so the rows of the caller keep their bits; the commit and the accept rules get the true run lengths, and
//     the caller gets the greedy tokens of its own rows. A round with more than MX_G2_SHORT_PAD padding rows
//     (default 16) launches direct as before (the padding rows cost device time).
// (b) MX_G2_DRAFT (default 1; 0 = the present path). The launches of one draft step are fixed for a fixed key
//     (stream count, attention forms, greedy or sampled); the host terms (anchors, slots, rotary table, key
//     ranges, sample jobs) are data in device buffers that the host writes before the launches. The first
//     MX_G2_DRAFT_AFTER draft steps of a key (default 15) launch direct, the next one is recorded as one graph,
//     later steps replay it. The wait keeps the cost of a recording (about 2 ms [E]) below the gain of the steps
//     that a key had before it (about 0.13 ms for each step [C]): a key that comes a few times records nothing.
// MX_REF=1 turns both off. MX_FAST_STATS=1: one JSON line (mx_g2_stats) when the engine is destroyed.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx {

inline constexpr int kG2RunRows = 8;          // rows of a full run (spec::kBlock)
inline constexpr int kG2PadDefault = 16;      // most padding rows of a round (docs/idea-log-G2.md section 2)
inline constexpr int kG2DraftAfterDefault = 15;   // direct draft steps of a key before its recording (section 3)

struct G2Switches {
    bool short_on = true;   // MX_G2_SHORT
    bool draft_on = true;   // MX_G2_DRAFT
    int max_pad = kG2PadDefault;   // MX_G2_SHORT_PAD: 0..120
    int min_rows = 64;      // MX_G2_SHORT_MINROWS: a round with fewer real rows is not padded, 0..512
    int draft_after = kG2DraftAfterDefault;   // MX_G2_DRAFT_AFTER: direct draft steps of a key before its recording, 1..1000000
    bool stats = false;     // MX_FAST_STATS=1
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr. A bad value is an error.
template <class Get>
G2Switches read_g2_switches(Get get) {
    auto num = [&](const char* name, int dflt, int lo, int hi) {
        const char* v = get(name);
        if (!v || !*v) return dflt;
        char* end = nullptr;
        const long long x = std::strtoll(v, &end, 10);
        if (!end || *end != 0 || x < lo || x > hi) throw std::runtime_error(std::string(name) + ": bad value");
        return static_cast<int>(x);
    };
    G2Switches s;
    s.short_on = num("MX_G2_SHORT", 1, 0, 1) == 1;
    // Default OFF (task owner, 2026-12-12): the recording of the draft step has no fallback when a call inside it
    // cannot be recorded (review R16 B1), and its predicted gain is 0.13 to 0.15 ms.
    s.draft_on = num("MX_G2_DRAFT", 0, 0, 1) == 1;
    s.max_pad = num("MX_G2_SHORT_PAD", kG2PadDefault, 0, 120);
    s.draft_after = num("MX_G2_DRAFT_AFTER", kG2DraftAfterDefault, 1, 1000000);
    s.min_rows = num("MX_G2_SHORT_MINROWS", 64, 0, 512);
    s.stats = num("MX_FAST_STATS", 0, 0, 1) == 1;
    if (num("MX_REF", 0, 0, 1) == 1) s.short_on = s.draft_on = false;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// (a) The padding plan of a verify round.
enum G2ShortResult {
    kG2Padded = 0,     // the round runs with the padding rows of the plan
    kG2Full,           // each run has 8 rows: nothing to do
    kG2ShortOff,       // the switch is off
    kG2NoGraph,        // the round cannot use a launch graph (host logits, profiler, graphs off): direct as before
    kG2BadRows,        // the rows are not runs of 1..8 adjacent rows of distinct slots: the engine reports the error
    kG2Room,           // a short run is within 8 positions of the context limit of its stream
    kG2MaxRows,        // the full runs do not fit the row limit of a round
    kG2PadLimit,       // more padding rows than MX_G2_SHORT_PAD
    kG2ShortResults
};
inline const char* g2_short_name(int r) {
    static const char* const n[kG2ShortResults] = {"padded", "full", "off", "no_graph", "bad_rows", "room", "max_rows", "pad_limit"};
    return r >= 0 && r < kG2ShortResults ? n[r] : "?";
}

template <class Row>
struct G2ShortPlan {
    std::vector<Row> rows;       // the rows of the round with padding: run i has the rows 8 i .. 8 i + 7
    std::vector<int> row_of;     // [rows of the caller]: the row of the round
    std::vector<int> len;        // [runs]: rows of the caller in run i
};

// Row: an aggregate with the members slot and token. room(slot): free positions of the stream of the slot (its
// context limit minus its position), or 0 for a slot that is not open. graph_ok: the round can use a launch graph.
template <class Row, class Room>
G2ShortResult g2_short_plan(const G2Switches& sw, bool graph_ok, const Row* rows, int R, int max_rows, int slots, Room room, G2ShortPlan<Row>& p) {
    if (!sw.short_on) return kG2ShortOff;
    if (!graph_ok) return kG2NoGraph;
    if (R < 1 || slots < 1) return kG2BadRows;
    p.rows.clear();
    p.row_of.assign(static_cast<size_t>(R), 0);
    p.len.clear();
    std::vector<char> seen(static_cast<size_t>(slots), 0);
    bool full = true;
    for (int r = 0; r < R;) {
        const int s = rows[r].slot;
        if (s < 0 || s >= slots || seen[static_cast<size_t>(s)]) return kG2BadRows;
        seen[static_cast<size_t>(s)] = 1;
        int n = 1;
        while (r + n < R && rows[r + n].slot == s) ++n;
        if (n > kG2RunRows) return kG2BadRows;
        full = full && n == kG2RunRows;
        p.len.push_back(n);
        r += n;
    }
    if (full) return kG2Full;
    const int runs = static_cast<int>(p.len.size());
    if (runs * kG2RunRows > max_rows) return kG2MaxRows;
    if (runs * kG2RunRows - R > sw.max_pad) return kG2PadLimit;
    // Rounds with few rows are not padded (task owner, review R16 A2): with few streams a padding row can read
    // experts that no real row reads, and the cost model was made for rounds near 128 rows.
    if (R < sw.min_rows) return kG2PadLimit;
    int at = 0;
    for (int i = 0; i < runs; ++i) {
        const int n = p.len[static_cast<size_t>(i)];
        if (n < kG2RunRows && room(rows[at].slot) < kG2RunRows) return kG2Room;
        at += n;
    }
    p.rows.reserve(static_cast<size_t>(runs) * kG2RunRows);
    at = 0;
    for (int i = 0; i < runs; ++i) {
        const int n = p.len[static_cast<size_t>(i)];
        for (int j = 0; j < kG2RunRows; ++j) {
            if (j < n) p.row_of[static_cast<size_t>(at + j)] = static_cast<int>(p.rows.size());
            p.rows.push_back(rows[at + (j < n ? j : 0)]);   // a padding row: the slot and the token of the first row of the run
        }
        at += n;
    }
    return kG2Padded;
}

// After a padded round: the true run lengths (the commit and the accept rules use them) and the greedy tokens of
// the rows of the caller. runs: one element with the member len for each run; greedy: [rows of the round].
template <class Row, class Runs>
void g2_short_finish(const G2ShortPlan<Row>& p, Runs& runs, const int32_t* greedy, int32_t* out) {
    if (runs.size() != p.len.size()) throw std::logic_error("g2_short_finish: the runs of the round are not the runs of the plan");
    for (size_t i = 0; i < p.len.size(); ++i) runs[i].len = p.len[i];
    for (size_t r = 0; r < p.row_of.size(); ++r) out[r] = greedy[static_cast<size_t>(p.row_of[r])];
}

// ---------------------------------------------------------------------------------------------------------------
// (b) The graph cache of the draft step.
enum G2DraftMode { kG2Direct = 0, kG2Record, kG2Replay };
enum G2DraftWhy {
    kG2DwGraph = 0,    // the step records or replays
    kG2DwFirst,        // one of the first MX_G2_DRAFT_AFTER steps of a key: direct (the first one is the first use of each kernel)
    kG2DwOff,          // the switch is off
    kG2DwBuild,        // the build has no per-thread default stream (a launch cannot be recorded)
    kG2DwProf,         // MX_DRAFT_PROF=1: a device synchronisation after each part
    kG2DwFull,         // the cache is full
    kG2DwCount
};
inline const char* g2_draft_why_name(int w) {
    static const char* const n[kG2DwCount] = {"graph", "first", "off", "build", "prof", "cache_full"};
    return w >= 0 && w < kG2DwCount ? n[w] : "?";
}

// The key of the launches of a draft step: all that changes a grid, a kernel or a kernel argument.
constexpr uint32_t g2_draft_key(int S, bool short_ctx, bool use_long, bool use_long_local, bool sampled) {
    return static_cast<uint32_t>(S) | (short_ctx ? 1u << 16 : 0u) | (use_long ? 1u << 17 : 0u) | (use_long_local ? 1u << 18 : 0u) | (sampled ? 1u << 19 : 0u);
}

struct G2DraftCache {
    struct Entry {
        uint32_t key = 0;
        int seen = 0;           // direct steps of the key before its recording
        void* exec = nullptr;   // cudaGraphExec_t of the recorded step
    };
    std::vector<Entry> entries;
    size_t max_entries = 0;
    int at = -1;                // entry of the last next() call that gave kG2Record or kG2Replay
    uint64_t steps = 0, direct = 0, recorded = 0, replayed = 0, why[kG2DwCount] = {};
    double capture_ms = 0;

    // The mode of the next draft step with this key. can_record: the build can record launches; prof: MX_DRAFT_PROF.
    G2DraftMode next(const G2Switches& sw, bool can_record, bool prof, uint32_t key) {
        ++steps;
        at = -1;
        auto direct_for = [&](G2DraftWhy w) {
            ++direct;
            ++why[w];
            return kG2Direct;
        };
        if (!sw.draft_on) return direct_for(kG2DwOff);
        if (!can_record) return direct_for(kG2DwBuild);
        if (prof) return direct_for(kG2DwProf);
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].key == key) {
                if (!entries[i].exec && entries[i].seen < sw.draft_after) {
                    ++entries[i].seen;
                    return direct_for(kG2DwFirst);
                }
                at = static_cast<int>(i);
                ++why[kG2DwGraph];
                if (entries[i].exec) {
                    ++replayed;
                    return kG2Replay;
                }
                return kG2Record;   // recorded counts when store() gets the graph
            }
        if (entries.size() >= max_entries) return direct_for(kG2DwFull);
        Entry e;
        e.key = key;
        e.seen = 1;
        entries.push_back(e);
        return direct_for(kG2DwFirst);
    }
    // The graph of the step that next() gave kG2Record for.
    void store(void* exec, double ms) {
        if (at < 0 || entries[static_cast<size_t>(at)].exec || !exec) throw std::logic_error("G2DraftCache: store without a recording step");
        entries[static_cast<size_t>(at)].exec = exec;
        ++recorded;
        capture_ms += ms;
    }
    void* exec() const {
        if (at < 0 || !entries[static_cast<size_t>(at)].exec) throw std::logic_error("G2DraftCache: no graph for the step");
        return entries[static_cast<size_t>(at)].exec;
    }
    size_t graphs() const {
        size_t n = 0;
        for (const Entry& e : entries) n += e.exec ? 1 : 0;
        return n;
    }
};

struct G2ShortCounters {
    uint64_t rounds = 0;                    // verify rounds
    uint64_t result[kG2ShortResults] = {};  // by result of the padding plan
    uint64_t pad_rows = 0;                  // padding rows of the padded rounds
    uint64_t padded_replayed = 0;           // padded rounds that ran from a recorded graph
    void add(G2ShortResult r, int pad) {
        ++rounds;
        ++result[r];
        if (r == kG2Padded) pad_rows += static_cast<uint64_t>(pad);
    }
};

// One JSON line with the counters of this node. dc: the cache of the draft step, or nullptr (no draft model).
inline std::string g2_stats_json(const G2Switches& sw, const G2ShortCounters& sc, const G2DraftCache* dc) {
    auto u = [](uint64_t v) { return std::to_string(static_cast<unsigned long long>(v)); };
    std::string s = "{\"mx_g2_stats\": 1, \"MX_G2_SHORT\": " + std::to_string(sw.short_on ? 1 : 0) + ", \"MX_G2_DRAFT\": " + std::to_string(sw.draft_on ? 1 : 0) +
                    ", \"MX_G2_SHORT_PAD\": " + std::to_string(sw.max_pad) + ", \"MX_G2_DRAFT_AFTER\": " + std::to_string(sw.draft_after) + ", \"verify_rounds\": " + u(sc.rounds);
    for (int r = 0; r < kG2ShortResults; ++r) s += std::string(", \"short_") + g2_short_name(r) + "\": " + u(sc.result[r]);
    s += ", \"pad_rows\": " + u(sc.pad_rows) + ", \"padded_replayed\": " + u(sc.padded_replayed);
    static const G2DraftCache none;
    const G2DraftCache& d = dc ? *dc : none;
    s += ", \"draft_steps\": " + u(d.steps) + ", \"draft_direct\": " + u(d.direct) + ", \"draft_recorded\": " + u(d.recorded) + ", \"draft_replayed\": " + u(d.replayed);
    for (int w = 1; w < kG2DwCount; ++w) s += std::string(", \"draft_direct_") + g2_draft_why_name(w) + "\": " + u(d.why[w]);
    char buf[96];
    std::snprintf(buf, sizeof(buf), ", \"draft_graphs\": %llu, \"draft_capture_ms\": %.3f}", static_cast<unsigned long long>(d.graphs()), d.capture_ms);
    return s + buf;
}

#if defined(__CUDACC__) && defined(MX_N1_PT_STREAM)
#define MX_G2_CAN_RECORD 1
// The recording of the launches of one draft step on the per-thread default stream. An error between begin() and
// end() (an exception of a launch) ends the recording in the destructor, so the stream is usable again.
struct G2Capture {
    bool open = false;
    static void ok(cudaError_t e, const char* what) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("draft step graph: ") + what + ": " + cudaGetErrorString(e));
    }
    void begin() {
        ok(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
        open = true;
    }
    // Ends the recording; returns the executable graph (not started).
    void* end() {
        cudaGraph_t g = nullptr;
        open = false;
        ok(cudaStreamEndCapture(cudaStreamPerThread, &g), "cudaStreamEndCapture");
        size_t nodes_n = 0;
        cudaError_t e = cudaGraphGetNodes(g, nullptr, &nodes_n);
        cudaGraphExec_t ex = nullptr;
        if (e == cudaSuccess && nodes_n == 0) {
            cudaGraphDestroy(g);
            throw std::runtime_error("draft step graph: the recording has no launch (the launches did not go to the per-thread stream)");
        }
        if (e == cudaSuccess) e = cudaGraphInstantiate(&ex, g, 0);
        cudaGraphDestroy(g);
        ok(e, "cudaGraphInstantiate");
        return ex;
    }
    static void launch(void* exec) { ok(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), cudaStreamPerThread), "cudaGraphLaunch"); }
    static void destroy(G2DraftCache& c) {
        for (G2DraftCache::Entry& e : c.entries) {
            if (e.exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
            e.exec = nullptr;
        }
    }
    ~G2Capture() {
        if (!open) return;
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(cudaStreamPerThread, &g);
        if (g) cudaGraphDestroy(g);
    }
};
#else
// No recording in this build (legacy default stream, or a host test): G2DraftCache::next gives kG2Direct.
struct G2Capture {
    void begin() {}
    void* end() { return nullptr; }
    static void launch(void*) {}
    static void destroy(G2DraftCache&) {}
};
#endif

}  // namespace mx
