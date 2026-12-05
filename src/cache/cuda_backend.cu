#include "cache/cuda_backend.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace ink4060 {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

CudaMemoryBackend::CudaMemoryBackend(cudaStream_t stream) : stream_(stream) {
    if (!stream_) {
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        owns_stream_ = true;
    }
}

CudaMemoryBackend::~CudaMemoryBackend() {
    if (owns_stream_ && stream_) {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
}

void* CudaMemoryBackend::alloc_vram(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) return nullptr;
    return p;
}

void CudaMemoryBackend::free_vram(void* ptr) {
    if (ptr) cudaFree(ptr);
}

void* CudaMemoryBackend::alloc_pinned_ram(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    // Standard page-locked host RAM for DMA staging, PrefixCache cold parking & VirtualSlot backups
    // (avoids consuming WDDM GPU page-table entries unnecessarily).
    cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) return nullptr;
    return p;
}

void CudaMemoryBackend::free_pinned_ram(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

void* CudaMemoryBackend::alloc_mapped_ram(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    // GPU-mapped zero-copy pinned host RAM for Tier-1 KV slabs & overflow outer-layer experts.
    cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) return nullptr;
    return p;
}

void CudaMemoryBackend::free_mapped_ram(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

void* CudaMemoryBackend::mapped_device_ptr(void* host_ptr) {
    if (!host_ptr) return nullptr;
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess) {
        return host_ptr;
    }
    return dev_ptr;
}

void CudaMemoryBackend::copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(dst_ram, src_vram, bytes, cudaMemcpyDeviceToHost, stream_), "copy_d2h");
    check_cuda(cudaStreamSynchronize(stream_), "copy_d2h sync");
}

void CudaMemoryBackend::copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(dst_vram, src_ram, bytes, cudaMemcpyHostToDevice, stream_), "copy_h2d");
    check_cuda(cudaStreamSynchronize(stream_), "copy_h2d sync");
}

void CudaMemoryBackend::copy_d2h_async(void* dst_ram, const void* src_vram, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(dst_ram, src_vram, bytes, cudaMemcpyDeviceToHost, stream_), "copy_d2h_async");
}

void CudaMemoryBackend::copy_h2d_async(void* dst_vram, const void* src_ram, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(dst_vram, src_ram, bytes, cudaMemcpyHostToDevice, stream_), "copy_h2d_async");
}

void CudaMemoryBackend::copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemcpyAsync(dst_vram, src_vram, bytes, cudaMemcpyDeviceToDevice, stream_), "copy_d2d");
    check_cuda(cudaStreamSynchronize(stream_), "copy_d2d sync");
}

void CudaMemoryBackend::zero_vram(void* ptr, size_t bytes) {
    if (bytes == 0) return;
    check_cuda(cudaMemsetAsync(ptr, 0, bytes, stream_), "zero_vram");
    check_cuda(cudaStreamSynchronize(stream_), "zero_vram sync");
}

void CudaMemoryBackend::sync() {
    if (stream_) check_cuda(cudaStreamSynchronize(stream_), "sync");
}

bool CudaMemoryBackend::query_device_memory(size_t& free_bytes, size_t& total_bytes) const {
    return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
}

std::string CudaMemoryBackend::device_name() const {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
        return std::string(buf);
    }
    return "CUDA GPU";
}

}  // namespace ink4060
