#include "engine/cuda_graph.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace ink4060 {

namespace {
std::atomic<uint64_t> g_graph_captures{0};
std::atomic<uint64_t> g_graph_capture_us{0};
}  // namespace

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

DecodeCudaGraph::~DecodeCudaGraph() { reset(); }

void DecodeCudaGraph::reset() {
    if (exec_) {
        cudaGraphExecDestroy(exec_);
        exec_ = nullptr;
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
    ce = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
    if (ce != cudaSuccess || !exec_) {
        if (err) *err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        reset();
        return false;
    }
    captured_slot_id_ = slot_id;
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
