#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err__ = (call);                                    \
    if (err__ != cudaSuccess) {                                    \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",             \
                     __FILE__, __LINE__, cudaGetErrorString(err__));\
        return 1;                                                  \
    }                                                              \
} while (0)

__global__ void stream_read_kernel(const float4* __restrict__ src, float* __restrict__ sink, size_t n4) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = idx; i < n4; i += stride) {
        float4 v;
        asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(src + i));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = acc.x + acc.y + acc.z + acc.w;
    }
}

__global__ void l2_reuse_kernel(const float4* __restrict__ buf, float* __restrict__ sink, size_t n4, int passes) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < passes; ++p) {
        for (size_t i = idx; i < n4; i += stride) {
            float4 v = __ldg(buf + i);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = acc.x + acc.y + acc.z + acc.w;
    }
}

__global__ void tiny_step_kernel(float* __restrict__ data, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        data[i] = data[i] * scale + 0.001f;
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== DEVICE PROPERTIES ===\n");
    std::printf("Name: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    std::printf("SMs: %d | GlobalMem: %.2f MiB\n", prop.multiProcessorCount, prop.totalGlobalMem / (1024.0 * 1024.0));
    std::printf("L2 Cache: %.2f MiB | Max Persisting L2: %.2f MiB\n",
                prop.l2CacheSize / (1024.0 * 1024.0),
                prop.persistingL2CacheMaxSize / (1024.0 * 1024.0));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, 1024));

    // 1. GDDR6 peak streaming read bandwidth (256 MiB)
    const size_t bytes_256m = 256ULL * 1024 * 1024;
    const size_t n4_256m = bytes_256m / sizeof(float4);
    float4* d_256m = nullptr;
    CUDA_CHECK(cudaMalloc(&d_256m, bytes_256m));
    CUDA_CHECK(cudaMemsetAsync(d_256m, 0x3c, bytes_256m, stream));
    const int threads = 256;
    const int blocks = prop.multiProcessorCount * 8;

    for (int w = 0; w < 3; ++w) {
        stream_read_kernel<<<blocks, threads, 0, stream>>>(d_256m, d_sink, n4_256m);
    }
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 20; ++it) {
        stream_read_kernel<<<blocks, threads, 0, stream>>>(d_256m, d_sink, n4_256m);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_256 = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_256, ev0, ev1));
    double gbps_256 = (20.0 * bytes_256m) / (ms_256 * 1e-3) / 1e9;
    std::printf("\n=== 1. GDDR6 STREAMING READ (256 MiB, L2::256B) ===\n");
    std::printf("20 passes avg: %.3f ms/pass => %.2f GB/s\n", ms_256 / 20.0, gbps_256);
    CUDA_CHECK(cudaFree(d_256m));

    // 2. 32 MiB L2 Cache Persistent Pinning (16 MiB and 24 MiB, 3x passes like Inkling loop core)
    std::printf("\n=== 2. 32 MB L2 PERSISTING CACHE (3x REUSE PASSES) ===\n");
    size_t max_persist = prop.persistingL2CacheMaxSize;
    if (max_persist > 0) {
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, max_persist));
    }
    for (size_t mb : {16ULL, 24ULL}) {
        size_t bytes = mb * 1024 * 1024;
        size_t n4 = bytes / sizeof(float4);
        float4* d_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&d_buf, bytes));
        CUDA_CHECK(cudaMemsetAsync(d_buf, 0x3c, bytes, stream));

        // Reset policy -> unpinned
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        CUDA_CHECK(cudaCtxResetPersistingL2Cache());
        for (int w = 0; w < 2; ++w) l2_reuse_kernel<<<blocks, threads, 0, stream>>>(d_buf, d_sink, n4, 3);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < 20; ++it) l2_reuse_kernel<<<blocks, threads, 0, stream>>>(d_buf, d_sink, n4, 3);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_unpinned = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_unpinned, ev0, ev1));

        // Pin in L2
        attr.accessPolicyWindow.base_ptr = d_buf;
        attr.accessPolicyWindow.num_bytes = std::min(bytes, max_persist > 0 ? max_persist : bytes);
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        for (int w = 0; w < 2; ++w) l2_reuse_kernel<<<blocks, threads, 0, stream>>>(d_buf, d_sink, n4, 3);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < 20; ++it) l2_reuse_kernel<<<blocks, threads, 0, stream>>>(d_buf, d_sink, n4, 3);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_pinned = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_pinned, ev0, ev1));

        double eff_unpinned = (20.0 * 3.0 * bytes) / (ms_unpinned * 1e-3) / 1e9;
        double eff_pinned = (20.0 * 3.0 * bytes) / (ms_pinned * 1e-3) / 1e9;
        std::printf("%zu MiB x3 passes | unpinned: %.2f GB/s (%.3f ms) | L2-pinned: %.2f GB/s (%.3f ms) | speedup: %.2fx\n",
                    mb, eff_unpinned, ms_unpinned / 20.0, eff_pinned, ms_pinned / 20.0, ms_unpinned / ms_pinned);

        attr.accessPolicyWindow.num_bytes = 0;
        CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
        CUDA_CHECK(cudaCtxResetPersistingL2Cache());
        CUDA_CHECK(cudaFree(d_buf));
    }

    // 3. WDDM Kernel Launch Overhead: 500 tiny kernels normal vs CUDA Graph
    const int tiny_n = 2304;
    float* d_tiny = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tiny, tiny_n * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_tiny, 0, tiny_n * sizeof(float), stream));

    cudaGraph_t graph{};
    cudaGraphExec_t graph_exec{};
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < 500; ++k) {
        tiny_step_kernel<<<9, 256, 0, stream>>>(d_tiny, tiny_n, 0.999f);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup both
    for (int k = 0; k < 500; ++k) tiny_step_kernel<<<9, 256, 0, stream>>>(d_tiny, tiny_n, 0.999f);
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int rounds = 10;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int r = 0; r < rounds; ++r) {
        for (int k = 0; k < 500; ++k) {
            tiny_step_kernel<<<9, 256, 0, stream>>>(d_tiny, tiny_n, 0.999f);
        }
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_normal = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_normal, ev0, ev1));

    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int r = 0; r < rounds; ++r) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_graph = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_graph, ev0, ev1));

    std::printf("\n=== 3. WDDM LAUNCH OVERHEAD (500 TINY KERNELS / STEP) ===\n");
    std::printf("Normal stream: %.3f ms/step | CUDA Graph: %.3f ms/step | Saved: %.3f ms/step (%.2fx faster)\n",
                ms_normal / rounds, ms_graph / rounds, (ms_normal - ms_graph) / rounds, ms_normal / ms_graph);

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaFree(d_tiny));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
