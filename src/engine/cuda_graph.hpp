#pragma once

#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ink4060 {

// RTX 4060 Ti 32 MB L2 Persistent Pinning manager (<= 22 MiB hardware persistingL2CacheMaxSize).
class L2PersistController {
public:
    L2PersistController() = default;
    ~L2PersistController() = default;

    // Query device persisting L2 limit and configure accessPolicyWindow on `stream`.
    bool apply(cudaStream_t stream, void* base_ptr, size_t bytes, bool enable, std::string* err = nullptr);

    bool is_enabled() const { return enabled_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    size_t device_max_persist_bytes() const { return max_persist_bytes_; }

private:
    bool enabled_ = false;
    size_t pinned_bytes_ = 0;
    size_t max_persist_bytes_ = 0;
};

// WDDM CUDA Graph capture & replay wrapper for single-token 48-visit decode steps.
class DecodeCudaGraph {
public:
    DecodeCudaGraph() = default;
    ~DecodeCudaGraph();

    DecodeCudaGraph(const DecodeCudaGraph&) = delete;
    DecodeCudaGraph& operator=(const DecodeCudaGraph&) = delete;

    bool begin_capture(cudaStream_t stream, std::string* err = nullptr);
    bool end_capture(cudaStream_t stream, int slot_id, std::string* err = nullptr);
    bool launch(cudaStream_t stream, std::string* err = nullptr) const;
    void reset();

    bool is_captured() const { return exec_ != nullptr; }
    int captured_slot_id() const { return captured_slot_id_; }
    size_t num_nodes() const { return num_nodes_; }

    // Process-wide diagnostics: number of successful captures and their total host time
    // (begin_capture .. instantiate), summed over all DecodeCudaGraph objects.
    // LRU tick for graph caches keyed by shape (see evict_lru_graphs).
    uint64_t lru_tick = 0;

    static uint64_t total_captures();
    static double total_capture_ms();

    // Byte budget of the decode graphs: fused rounds and single-stream steps (engine/graph_budget.hpp). A graph with
    // set_budgeted(true) is counted from its capture to its reset. After a capture (end_capture) the least
    // recently used budgeted graphs of the process are reset until the estimated bytes are inside the limit; the
    // graph just captured stays. A reset graph is captured again at its next use (callers test is_captured()).
    // Limit 0 (default) = no budget. All budgeted graphs must be captured, launched and reset from one thread, and
    // none may be in flight when another is captured (the fused round synchronises its stream before a capture and
    // after each launch). budget_info() can be called from any thread (the counts are under a mutex).
    void set_budgeted(bool on) { budgeted_ = on; }
    void touch() const;                      // most recently used (call at each launch of a budgeted graph)
    static void set_budget_limit(size_t bytes, size_t bytes_per_node);   // bytes_per_node 0 = the flat estimate
    struct BudgetInfo {
        size_t limit_bytes = 0, used_bytes = 0, peak_bytes = 0, graphs = 0;
        uint64_t evictions = 0;
        size_t alive_graphs = 0, alive_nodes = 0;   // all captured DecodeCudaGraph objects of the process
    };
    static BudgetInfo budget_info();

private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    int captured_slot_id_ = -1;
    size_t num_nodes_ = 0;
    bool budgeted_ = false;
    std::chrono::steady_clock::time_point capture_t0_{};
};

// Cap of shape-keyed multi-stream graphs kept per cache (verify, draft).
constexpr size_t kMaxMultiGraphs = 40;

// Keep at most `cap` graphs in a map<int, unique_ptr<DecodeCudaGraph>>; drop the least recently used ones
// (never `keep_key`). Call only when no graph of the map is in flight (e.g. right after a stream sync).
template <class Map>
inline void evict_lru_graphs(Map& graphs, size_t cap, int keep_key) {
    while (graphs.size() > cap) {
        auto victim = graphs.end();
        for (auto it = graphs.begin(); it != graphs.end(); ++it) {
            if (it->first == keep_key || !it->second) continue;
            if (victim == graphs.end() || it->second->lru_tick < victim->second->lru_tick) victim = it;
        }
        if (victim == graphs.end()) break;
        graphs.erase(victim);
    }
}

}  // namespace ink4060
