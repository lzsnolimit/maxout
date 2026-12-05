#include "engine/cuda_graph.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ink4060 {

namespace {
std::atomic<uint64_t> g_graph_captures{0};
std::atomic<uint64_t> g_graph_capture_us{0};
}  // namespace

uint64_t DecodeCudaGraph::total_captures() { return g_graph_captures.load(std::memory_order_relaxed); }
double DecodeCudaGraph::total_capture_ms() {
    return static_cast<double>(g_graph_capture_us.load(std::memory_order_relaxed)) / 1000.0;
}

bool L2PersistController::apply(DeviceStreamHandle stream_h, void* base_ptr, size_t bytes, bool enable, std::string* err) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_h);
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
        cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec_));
        exec_ = nullptr;
    }
    if (graph_) {
        cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(graph_));
        graph_ = nullptr;
    }
    captured_slot_id_ = -1;
    num_nodes_ = 0;
}

bool DecodeCudaGraph::begin_capture(DeviceStreamHandle stream_h, std::string* err) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_h);
    reset();
    capture_t0_ = std::chrono::steady_clock::now();
    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool DecodeCudaGraph::end_capture(DeviceStreamHandle stream_h, int slot_id, std::string* err) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_h);
    cudaGraph_t g = nullptr;
    cudaError_t ce = cudaStreamEndCapture(stream, &g);
    if (ce != cudaSuccess || !g) {
        if (err) *err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
        reset();
        return false;
    }
    graph_ = g;
    size_t n = 0;
    if (cudaGraphGetNodes(g, nullptr, &n) == cudaSuccess) {
        num_nodes_ = n;
    }
    audit_graph(g, slot_id);
    cudaGraphExec_t ex = nullptr;
    ce = cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
    if (ce != cudaSuccess || !ex) {
        if (err) *err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        reset();
        return false;
    }
    exec_ = ex;
    captured_slot_id_ = slot_id;
    g_graph_captures.fetch_add(1, std::memory_order_relaxed);
    g_graph_capture_us.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - capture_t0_).count()),
                                 std::memory_order_relaxed);
    return true;
}

bool DecodeCudaGraph::launch(DeviceStreamHandle stream_h, std::string* err) const {
    if (!exec_) {
        if (err) *err = "DecodeCudaGraph::launch called before capture";
        return false;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_h);
    cudaError_t ce = cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec_), stream);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace ink4060
