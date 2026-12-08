#include "engine/cuda_graph.hpp"
#include "engine/graph_budget.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace ink4060 {

namespace {
std::atomic<uint64_t> g_graph_captures{0};
std::atomic<uint64_t> g_graph_capture_us{0};
}  // namespace

namespace {
// Budgeted graphs of the process (single thread, see cuda_graph.hpp). The id of an entry is the object address.
struct BudgetState {
    std::mutex mu;   // budget_info() is read by the HTTP threads while the scheduler thread captures and resets
    GraphBudget budget;
    size_t bytes_per_node = kGraphBytesPerNodeDefault;
};
BudgetState& budget_state() {
    static BudgetState* s = new BudgetState;   // never destroyed: graphs with static storage reset after exit begins
    return *s;
}
std::atomic<uint64_t> g_alive_graphs{0};
std::atomic<uint64_t> g_alive_nodes{0};
uint64_t budget_id(const DecodeCudaGraph* g) { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(g)); }
}  // namespace

// Entries above the limit leave the budget under the lock; their graphs are reset after it (reset() takes the lock).
static std::vector<DecodeCudaGraph*> take_victims(GraphBudget& b, uint64_t keep) {
    std::vector<DecodeCudaGraph*> out;
    for (uint64_t id : b.victims(keep)) {
        b.evict(id);
        out.push_back(reinterpret_cast<DecodeCudaGraph*>(static_cast<uintptr_t>(id)));
    }
    return out;
}

void DecodeCudaGraph::set_budget_limit(size_t bytes, size_t bytes_per_node) {
    BudgetState& st = budget_state();
    std::vector<DecodeCudaGraph*> drop;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        st.budget.set_limit(bytes);
        st.bytes_per_node = bytes_per_node > 0 ? bytes_per_node : kGraphBytesPerNodeDefault;
        // A lower limit applies at once (call only when no graph is in flight: runner start, tests).
        drop = take_victims(st.budget, 0);
    }
    for (DecodeCudaGraph* v : drop) v->reset();
}

DecodeCudaGraph::BudgetInfo DecodeCudaGraph::budget_info() {
    BudgetState& st = budget_state();
    BudgetInfo o;
    {
        std::lock_guard<std::mutex> lock(st.mu);
        o.limit_bytes = st.budget.limit();
        o.used_bytes = st.budget.used();
        o.peak_bytes = st.budget.peak();
        o.graphs = st.budget.count();
        o.evictions = st.budget.evictions();
    }
    o.alive_graphs = static_cast<size_t>(g_alive_graphs.load(std::memory_order_relaxed));
    o.alive_nodes = static_cast<size_t>(g_alive_nodes.load(std::memory_order_relaxed));
    return o;
}

void DecodeCudaGraph::touch() const {
    if (!budgeted_) return;
    BudgetState& st = budget_state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.budget.touch(budget_id(this));
}

uint64_t DecodeCudaGraph::total_captures() { return g_graph_captures.load(std::memory_order_relaxed); }
double DecodeCudaGraph::total_capture_ms() {
    return static_cast<double>(g_graph_capture_us.load(std::memory_order_relaxed)) / 1000.0;
}

bool L2PersistController::apply(cudaStream_t stream, void* base_ptr, size_t bytes, bool enable, std::string* err) {
    int dev = 0;
    cudaError_t ce = cudaGetDevice(&dev);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaGetDevice failed: ") + cudaGetErrorString(ce);
        return false;
    }

    int max_persist = 0;
    ce = cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    if (ce != cudaSuccess || max_persist <= 0) {
        max_persist_bytes_ = 0;
        enabled_ = false;
        pinned_bytes_ = 0;
        return true;  // Graceful no-op on GPUs without persisting L2
    }
    max_persist_bytes_ = static_cast<size_t>(max_persist);

    if (!enable || !base_ptr || bytes == 0) {
        cudaStreamAttrValue attr{};
        std::memset(&attr, 0, sizeof(attr));
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio = 0.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        (void)cudaCtxResetPersistingL2Cache();
        enabled_ = false;
        pinned_bytes_ = 0;
        return true;
    }

    const size_t pin_bytes = std::min(bytes, max_persist_bytes_);
    ce = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaDeviceSetLimit(PersistingL2) failed: ") + cudaGetErrorString(ce);
        return false;
    }

    cudaStreamAttrValue attr{};
    std::memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    ce = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaStreamSetAttribute(AccessPolicyWindow) failed: ") + cudaGetErrorString(ce);
        return false;
    }

    enabled_ = true;
    pinned_bytes_ = pin_bytes;
    return true;
}

// INK4060_GRAPH_AUDIT=1 diagnostic: print node types, roots, leaves and fan-in/fan-out of each captured graph, and
// every memcpy/memset node whose source or destination is not device memory. INK4060_GRAPH_DOT=<prefix> also
// writes a verbose DOT file per capture.
static void audit_graph(cudaGraph_t g, int slot_id) {
    static const bool on = [] {
        const char* e = std::getenv("INK4060_GRAPH_AUDIT");
        return e && e[0] == '1';
    }();
    if (!on) return;
    static int capture_no = 0;
    ++capture_no;
    size_t n = 0;
    cudaGraphGetNodes(g, nullptr, &n);
    std::vector<cudaGraphNode_t> nodes(n);
    cudaGraphGetNodes(g, nodes.data(), &n);
    size_t n_edges = 0;
    cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n_edges);
    int odd_edges = 0;
    if (n_edges > 0) {
        std::vector<cudaGraphNode_t> ef(n_edges), et(n_edges);
        std::vector<cudaGraphEdgeData> ed(n_edges);
        if (cudaGraphGetEdges(g, ef.data(), et.data(), ed.data(), &n_edges) == cudaSuccess) {
            for (size_t i = 0; i < n_edges; ++i) {
                if (ed[i].type != cudaGraphDependencyTypeDefault || ed[i].from_port != 0 || ed[i].to_port != 0) ++odd_edges;
            }
        }
    }
    size_t roots = 0;
    cudaGraphGetRootNodes(g, nullptr, &roots);
    int by_type[16] = {};
    int multi_in = 0, multi_out = 0, no_in = 0, no_out = 0, host_mem_nodes = 0;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType t{};
        cudaGraphNodeGetType(nodes[i], &t);
        by_type[static_cast<int>(t) & 15]++;
        size_t din = 0, dout = 0;
        cudaGraphNodeGetDependencies(nodes[i], nullptr, nullptr, &din);
        cudaGraphNodeGetDependentNodes(nodes[i], nullptr, nullptr, &dout);
        if (din > 1) ++multi_in;
        if (dout > 1) ++multi_out;
        if (din == 0) ++no_in;
        if (dout == 0) ++no_out;
        if (t == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms p{};
            cudaGraphMemcpyNodeGetParams(nodes[i], &p);
            const void* ptrs[2] = {p.srcPtr.ptr, p.dstPtr.ptr};
            for (int k = 0; k < 2; ++k) {
                cudaPointerAttributes a{};
                if (ptrs[k] && cudaPointerGetAttributes(&a, ptrs[k]) == cudaSuccess && a.type != cudaMemoryTypeDevice) {
                    ++host_mem_nodes;
                    std::printf("[GRAPH-AUDIT] capture %d node %zu memcpy %s ptr %p type %d kind %d bytes %zu\n", capture_no, i,
                                k == 0 ? "src" : "dst", ptrs[k], static_cast<int>(a.type), static_cast<int>(p.kind),
                                p.extent.width * p.extent.height * p.extent.depth);
                }
            }
        }
    }
    (void)cudaGetLastError();
    std::printf("[GRAPH-AUDIT] capture %d key %#x nodes %zu edges %zu roots %zu leaves %d multi_in %d multi_out %d "
                "kernel %d memcpy %d memset %d host %d event %d other %d host_mem_memcpy %d non_default_edges %d\n",
                capture_no, slot_id, n, n_edges, roots, no_out, multi_in, multi_out,
                by_type[cudaGraphNodeTypeKernel], by_type[cudaGraphNodeTypeMemcpy], by_type[cudaGraphNodeTypeMemset],
                by_type[cudaGraphNodeTypeHost], by_type[cudaGraphNodeTypeEventRecord] + by_type[cudaGraphNodeTypeWaitEvent],
                static_cast<int>(n) - by_type[cudaGraphNodeTypeKernel] - by_type[cudaGraphNodeTypeMemcpy] -
                    by_type[cudaGraphNodeTypeMemset],
                host_mem_nodes, odd_edges);
    if (const char* dot = std::getenv("INK4060_GRAPH_DOT")) {
        const std::string path = std::string(dot) + "_" + std::to_string(capture_no) + ".dot";
        cudaGraphDebugDotPrint(g, path.c_str(), cudaGraphDebugDotFlagsVerbose);
    }
    std::fflush(stdout);
}

DecodeCudaGraph::~DecodeCudaGraph() { reset(); }

void DecodeCudaGraph::reset() {
    if (exec_) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
        g_alive_graphs.fetch_sub(1, std::memory_order_relaxed);
        g_alive_nodes.fetch_sub(num_nodes_, std::memory_order_relaxed);
    }
    if (budgeted_) {
        BudgetState& st = budget_state();
        std::lock_guard<std::mutex> lock(st.mu);
        st.budget.remove(budget_id(this));
    }
    if (graph_) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
    captured_slot_id_ = -1;
    num_nodes_ = 0;
}

bool DecodeCudaGraph::begin_capture(cudaStream_t stream, std::string* err) {
    reset();
    capture_t0_ = std::chrono::steady_clock::now();
    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool DecodeCudaGraph::end_capture(cudaStream_t stream, int slot_id, std::string* err) {
    cudaError_t ce = cudaStreamEndCapture(stream, &graph_);
    if (ce != cudaSuccess || !graph_) {
        if (err) *err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
        reset();
        return false;
    }
    size_t n = 0;
    if (cudaGraphGetNodes(graph_, nullptr, &n) == cudaSuccess) {
        num_nodes_ = n;
    }
    audit_graph(graph_, slot_id);
    ce = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    if (ce != cudaSuccess || !exec_) {
        if (err) *err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        reset();
        return false;
    }
    captured_slot_id_ = slot_id;
    g_alive_graphs.fetch_add(1, std::memory_order_relaxed);
    g_alive_nodes.fetch_add(num_nodes_, std::memory_order_relaxed);
    if (budgeted_) {
        // Count this graph, then reset the least recently used budgeted graphs above the limit (not this one).
        BudgetState& st = budget_state();
        std::vector<DecodeCudaGraph*> drop;
        {
            std::lock_guard<std::mutex> lock(st.mu);
            if (st.budget.enabled()) {
                st.budget.add(budget_id(this), graph_bytes_estimate(num_nodes_, st.bytes_per_node));
                drop = take_victims(st.budget, budget_id(this));
            }
        }
        for (DecodeCudaGraph* v : drop) v->reset();
    }
    g_graph_captures.fetch_add(1, std::memory_order_relaxed);
    g_graph_capture_us.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - capture_t0_).count()),
                                 std::memory_order_relaxed);
    return true;
}

bool DecodeCudaGraph::launch(cudaStream_t stream, std::string* err) const {
    if (!exec_) {
        if (err) *err = "DecodeCudaGraph::launch called before capture";
        return false;
    }
    cudaError_t ce = cudaGraphLaunch(exec_, stream);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace ink4060
