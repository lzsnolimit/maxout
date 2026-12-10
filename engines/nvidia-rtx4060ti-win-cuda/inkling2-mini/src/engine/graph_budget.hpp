#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ink4060 {

// Byte budget of the decode CUDA graphs (fused rounds and single-stream steps, verify and draft). Pure host code.
//
// Each captured graph holds device memory outside the KV pool (about 7.3 MiB for each live graph, see below). The
// budget keeps the estimated bytes of all budgeted graphs below a limit. The limit is NOT taken out of the KV pool:
// the graphs use the VRAM headroom. Only with INK4060_GRAPH_CACHE_CHARGE=1 the server takes the limit out of the
// pool, and the graphs are then inside the VRAM reserve.

// Estimated device bytes of one captured graph. Measured over HTTP (perf/node-spech, 2026-12-08, depth off, no
// budget): the dedicated memory of the server grew 314 MiB for 43 live graphs of all kinds = 7.3 MiB for each graph.
// So the default is a flat 7.5 MiB for each graph. INK4060_GRAPH_NODE_BYTES=<n> changes the estimate to
// 256 KiB + nodes x n (for a calibration by graph kind; mini model: about 1,130 nodes for a verify graph).
constexpr size_t kGraphBytesFlatDefault = 7864320;     // 7.5 MiB
constexpr size_t kGraphBytesFixed = 256 * 1024;        // for each graph, with a node estimate
inline size_t graph_bytes_estimate(size_t nodes, size_t bytes_per_node = 0) {
    return bytes_per_node == 0 ? kGraphBytesFlatDefault : kGraphBytesFixed + nodes * bytes_per_node;
}

// INK4060_GRAPH_NODE_BYTES: positive integer, else 0 = the flat estimate.
inline size_t parse_graph_node_bytes(const char* s) {
    if (!s || !*s) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return (end != s && *end == '\0' && v > 0 && v < (1L << 30)) ? static_cast<size_t>(v) : 0;
}

// INK4060_GRAPH_CACHE_CHARGE=1: the byte budget is also taken out of the KV pool (the graphs are then inside the
// VRAM reserve). Default: not charged. The graphs use the VRAM headroom, as all graphs do without a budget; the
// budget then limits how much of the headroom they can take. (Charged, the default budget is 18,900 pool tokens,
// and 4 x 72K + 4 x 1,024 does not fit the pool of the drafter window 16384.)
inline bool graph_cache_charged(const char* s) { return s && s[0] == '1' && s[1] == '\0'; }

// Smallest byte budget that the variable can set: 4 graphs of the flat estimate, in whole MiB (30). A fused round
// uses a draft graph and a verify graph, and so does a single-stream step; a budget that holds fewer graphs than
// these makes every round capture its graphs again.
constexpr size_t kGraphCacheFloorGraphs = 4;
constexpr size_t kGraphCacheFloorMib = (kGraphCacheFloorGraphs * kGraphBytesFlatDefault + 1048575) / 1048576;

// Limit in force, MiB. INK4060_GRAPH_CACHE_MIB = 0..4096 sets it (0 = none; 1..kGraphCacheFloorMib - 1 is raised to
// kGraphCacheFloorMib and *raised is set). Without the variable: `default_deep_mib` when
// deeper speculation is on (`spec_drafts` above `default_drafts`) or when a draft rule is in force (`draft_rules`:
// INK4060_SPEC_SMALL or INK4060_DRAFT_CONF_RULE, which are on by default with the row class), else 0 = no byte
// budget (the count limit of each cache stays, the pool is not changed).
// The draft rules give a fused round of 2 or 3 streams many row count tuples (the confidence trim keeps 1, 3, 5 or 7
// drafts for each stream), and each tuple is one verify graph for each slot tuple. Without a byte budget up to 40
// fused verify graphs (about 290 MiB) can be alive, and no sizing counts them. So the code default is the value
// that production sets by name (120 MiB).
// Default with the depth or a draft rule on: 16 graphs. The budget counts all decode graphs of the runner and of the drafter: the
// two shapes of a 4-stream round (2 verify + 2 draft graphs), the shapes of 3 and 2 streams, and the single-stream
// graphs (1 decode graph for each slot, verify graphs for 2..8 rows and draft graphs for 1..7 drafts for each slot;
// one stream uses about 11 of them when its draft count moves between 3 and 7).
constexpr size_t kGraphCacheDeepMibDefault = 120;
// `fused_graphs` = the fused rounds exist and use CUDA graphs (DSpark on, graphs on); without them there is nothing
// to budget and the pool keeps its size. `spec_drafts` = the depth in force (after the chunk rule).
inline size_t graph_cache_mib_in_force(const char* text, int spec_drafts, bool fused_graphs = true, int default_drafts = 3,
                                       size_t default_deep_mib = kGraphCacheDeepMibDefault, bool* raised = nullptr,
                                       bool draft_rules = false) {
    if (raised) *raised = false;
    if (!fused_graphs) return 0;
    if (text && *text) {
        char* end = nullptr;
        const long v = std::strtol(text, &end, 10);
        if (end != text && *end == '\0' && v >= 0 && v <= 4096) {
            if (v == 0 || static_cast<size_t>(v) >= kGraphCacheFloorMib) return static_cast<size_t>(v);
            if (raised) *raised = true;
            return kGraphCacheFloorMib;
        }
    }
    return (spec_drafts > default_drafts || draft_rules) ? default_deep_mib : 0;
}

// Start line for a value of INK4060_GRAPH_CACHE_MIB that was raised to the floor; empty when it was not raised.
inline std::string graph_cache_floor_line(const char* text, int spec_drafts, bool fused_graphs = true) {
    bool raised = false;
    const size_t mib = graph_cache_mib_in_force(text, spec_drafts, fused_graphs, 3, kGraphCacheDeepMibDefault, &raised);
    if (!raised) return std::string();
    return "[GRAPH-CACHE] INK4060_GRAPH_CACHE_MIB=" + std::string(text) + " is below the floor of " + std::to_string(mib) +
           " MiB (" + std::to_string(kGraphCacheFloorGraphs) + " graphs); the byte budget in force is " + std::to_string(mib) + " MiB";
}

// /metrics lines of the byte budget and of all captured graphs of the process.
inline std::string graph_cache_metrics(size_t limit_bytes, size_t used_bytes, size_t peak_bytes, size_t graphs,
                                       uint64_t evictions, size_t alive_graphs, size_t alive_nodes) {
    const double MiB = 1024.0 * 1024.0;
    std::string o;
    o += "ink4060_graph_cache_limit_mib " + std::to_string(static_cast<double>(limit_bytes) / MiB) + "\n";
    o += "ink4060_graph_cache_used_mib " + std::to_string(static_cast<double>(used_bytes) / MiB) + "\n";
    o += "ink4060_graph_cache_peak_mib " + std::to_string(static_cast<double>(peak_bytes) / MiB) + "\n";
    o += "ink4060_graph_cache_graphs " + std::to_string(graphs) + "\n";
    o += "ink4060_graph_cache_evictions_total " + std::to_string(evictions) + "\n";
    o += "ink4060_graphs_alive " + std::to_string(alive_graphs) + "\n";
    o += "ink4060_graph_nodes_alive " + std::to_string(alive_nodes) + "\n";
    return o;
}

class GraphBudget {
public:
    struct Entry {
        uint64_t id = 0;
        size_t bytes = 0;
        uint64_t tick = 0;
    };

    void set_limit(size_t bytes) { limit_ = bytes; }
    size_t limit() const { return limit_; }
    bool enabled() const { return limit_ > 0; }
    size_t used() const { return used_; }
    size_t count() const { return entries_.size(); }
    uint64_t evictions() const { return evictions_; }
    size_t peak() const { return peak_; }

    // A captured graph: new entry, or new size of a known entry. It is the most recently used entry.
    void add(uint64_t id, size_t bytes) {
        remove(id);
        entries_.push_back(Entry{id, bytes, ++tick_});
        used_ += bytes;
        peak_ = std::max(peak_, used_);
    }
    void touch(uint64_t id) {
        for (Entry& e : entries_) {
            if (e.id == id) {
                e.tick = ++tick_;
                return;
            }
        }
    }
    bool remove(uint64_t id) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id != id) continue;
            used_ -= entries_[i].bytes;
            entries_[i] = entries_.back();
            entries_.pop_back();
            return true;
        }
        return false;
    }
    bool has(uint64_t id) const {
        for (const Entry& e : entries_) {
            if (e.id == id) return true;
        }
        return false;
    }

    // Entries to drop so that the used bytes are at most the limit: least recently used first, never `keep`.
    // One graph larger than the limit stays (the round needs it); the caller sees used() above limit().
    std::vector<uint64_t> victims(uint64_t keep) const {
        std::vector<uint64_t> out;
        if (!enabled() || used_ <= limit_) return out;
        std::vector<Entry> order;
        for (const Entry& e : entries_) {
            if (e.id != keep) order.push_back(e);
        }
        std::sort(order.begin(), order.end(), [](const Entry& a, const Entry& b) { return a.tick < b.tick; });
        size_t used = used_;
        for (const Entry& e : order) {
            if (used <= limit_) break;
            out.push_back(e.id);
            used -= e.bytes;
        }
        return out;
    }
    // remove() of an entry that victims() named.
    void evict(uint64_t id) {
        if (remove(id)) ++evictions_;
    }

private:
    std::vector<Entry> entries_;
    size_t limit_ = 0;
    size_t used_ = 0;
    size_t peak_ = 0;
    uint64_t tick_ = 0;
    uint64_t evictions_ = 0;
};

}  // namespace ink4060
