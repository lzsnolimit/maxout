#pragma once

#include "cache/kv_pool.hpp"

#include <cuda_runtime.h>

namespace ink4060 {

// Real CUDA VRAM + Pinned Host RAM backend using cudaMalloc / cudaMallocHost / cudaMemcpyAsync.
class CudaMemoryBackend final : public MemoryBackend {
public:
    explicit CudaMemoryBackend(cudaStream_t stream = nullptr);
    ~CudaMemoryBackend() override;

    void* alloc_vram(size_t bytes) override;
    void free_vram(void* ptr) override;
    void* alloc_pinned_ram(size_t bytes) override;
    void free_pinned_ram(void* ptr) override;
    void* alloc_mapped_ram(size_t bytes) override;
    void free_mapped_ram(void* ptr) override;
    void* mapped_device_ptr(void* host_ptr) override;
    void copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) override;
    void copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) override;
    void copy_d2h_async(void* dst_ram, const void* src_vram, size_t bytes) override;
    void copy_h2d_async(void* dst_vram, const void* src_ram, size_t bytes) override;
    void copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) override;
    void zero_vram(void* ptr, size_t bytes) override;

    void sync() override;
    bool query_device_memory(size_t& free_bytes, size_t& total_bytes) const override;
    std::string device_name() const override;
    bool is_unified_memory() const override { return false; }
    DeviceStreamHandle compute_stream() const override { return reinterpret_cast<DeviceStreamHandle>(stream_); }
    cudaStream_t stream() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
    bool owns_stream_ = false;
};

}  // namespace ink4060
