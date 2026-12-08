#pragma once

#include "cache/kv_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mutex>
#endif

namespace ink4060 {

#ifdef __OBJC__
struct MetalSlabRef {
    __unsafe_unretained id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;
};

struct MetalMemRange {
    uintptr_t lo = 0;
    uintptr_t hi = 0;
    static MetalMemRange make(const void* ptr, size_t bytes) {
        if (!ptr || bytes == 0) return {0, 0};
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        return {p, p + bytes};
    }
};

class MetalStreamContext {
public:
    MetalStreamContext(id<MTLDevice> device, id<MTLLibrary> library);
    ~MetalStreamContext();

    MetalStreamContext(const MetalStreamContext&) = delete;
    MetalStreamContext& operator=(const MetalStreamContext&) = delete;

    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return queue_; }
    id<MTLLibrary> library() const { return library_; }
    id<MTLBuffer> dummy_buffer() const { return dummy_buf_; }

    id<MTLComputePipelineState> pipeline(const char* name);

    // Single-encoder dispatch batching (nesting-safe).
    void begin_step_batch();
    void end_step_batch();

    // RAII guard holding stream_mu_ while encoding on an active MTLComputeCommandEncoder
    // (prevents cross-thread free_shared() -> sync() from terminating the encoder mid-dispatch).
    struct ScopedEncoder {
        std::unique_lock<std::recursive_mutex> lock;
        id<MTLComputeCommandEncoder> enc = nil;
        MetalStreamContext* owner = nullptr;
        const char* prof_name = nullptr;
        explicit operator bool() const { return enc != nil; }
        ScopedEncoder() = default;
        ScopedEncoder(ScopedEncoder&& o) noexcept
            : lock(std::move(o.lock)), enc(o.enc), owner(o.owner), prof_name(o.prof_name) {
            o.enc = nil; o.owner = nullptr; o.prof_name = nullptr;
        }
        ScopedEncoder& operator=(ScopedEncoder&&) = delete;
        ~ScopedEncoder();
    };

    // Returns the active compute encoder (lazily opening a command buffer & encoder if needed).
    // Automatically drains any pending D2H copies that could be invalidated by new GPU writes.
    id<MTLComputeCommandEncoder> ensure_encoder();
    ScopedEncoder acquire_encoder();
    // Concurrent dispatch with exact [lo, hi) RAW/WAR/WAW memory barrier tracking.
    ScopedEncoder acquire_encoder_concurrent(
        const MetalMemRange* reads, int n_reads,
        const MetalMemRange* writes, int n_writes);
    void emit_barrier_if_concurrent(id<MTLComputeCommandEncoder> enc) const {
        if (!serial_mode_ && enc) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    struct SwaSplitSlot {
        id<MTLBuffer> o_buf = nil;
        size_t o_off = 0;
        const void* o_ptr = nullptr;
        size_t o_bytes = 0;
        id<MTLBuffer> ml_buf = nil;
        size_t ml_off = 0;
        const void* ml_ptr = nullptr;
        size_t ml_bytes = 0;
        explicit operator bool() const { return o_buf != nil && ml_buf != nil; }
    };
    // Private 8-slot split-K scratch for concurrent multi-stream SWA / Global / DSpark (rows<=8, heads<=16, splits<=16).
    SwaSplitSlot swa_split_slot(int slot);
    int next_split_slot() {
        std::lock_guard<std::recursive_mutex> lk(stream_mu_);
        const int s = split_slot_rr_ & 7;
        split_slot_rr_ = (split_slot_rr_ + 1) & 7;
        return s;
    }

    // Ends the active encoder (if any) and commits the active command buffer without blocking.
    void commit_active();

    // Commits any active work, waits for all GPU work on this stream to complete, and drains pending D2H copies.
    bool sync(std::string* err = nullptr);

    // GPU-ordered copies and fills (stay inside the active compute encoder whenever possible).
    bool copy_d2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool copy_h2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool copy_d2h_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool memset_async(void* dst, int value, size_t bytes, std::string* err = nullptr);

    // Thread-safe access to stream state (guards encoder/cmdbuf lifecycle against cross-thread sync/free).
    std::unique_lock<std::recursive_mutex> lock_stream() const {
        return std::unique_lock<std::recursive_mutex>(stream_mu_);
    }

    // Timing event support (GPUStartTime / GPUEndTime of committed command buffers).
    id<MTLCommandBuffer> commit_and_get_marker();

    std::string last_error() const;
    void clear_error();
    void set_error(const std::string& e);

private:
    struct PendingD2H {
        void* dst = nullptr;
        const void* src = nullptr;
        size_t bytes = 0;
    };

    id<MTLComputeCommandEncoder> ensure_encoder_locked();
    void barrier_for_serial_locked(id<MTLComputeCommandEncoder> enc);
    void prepare_concurrent_locked(id<MTLComputeCommandEncoder> enc,
                                   const MetalMemRange* reads, int n_reads,
                                   const MetalMemRange* writes, int n_writes);
    void reset_hazard_state_locked();
    void drain_pending_d2h_after_sync_locked();
    void dispatch_copy_kernel_locked(id<MTLComputePipelineState> pso, MetalSlabRef dst, MetalSlabRef src,
                                     const void* dst_ptr, const void* src_ptr, size_t bytes);
    void dispatch_copy_inline_kernel_locked(id<MTLComputePipelineState> pso, MetalSlabRef dst,
                                            const void* dst_ptr, const void* src, size_t bytes);
    void dispatch_memset_kernel_locked(id<MTLComputePipelineState> pso, MetalSlabRef dst,
                                       const void* dst_ptr, uint8_t value, size_t bytes);

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLBuffer> dummy_buf_ = nil;
    id<MTLBuffer> swa_split_o_buf_ = nil;
    id<MTLBuffer> swa_split_ml_buf_ = nil;

    mutable std::recursive_mutex stream_mu_;
    id<MTLCommandBuffer> active_cmd_ = nil;
    id<MTLComputeCommandEncoder> active_enc_ = nil;
    id<MTLCommandBuffer> last_committed_cmd_ = nil;
    int batch_depth_ = 0;

    struct PipelineCache;
    std::unique_ptr<PipelineCache> pipelines_;
    struct PendingList;
    std::unique_ptr<PendingList> pending_d2h_;
    std::string last_error_;

    // Optional env-gated diagnostics & concurrent dispatch hazard tracking
    bool serial_mode_ = false;
    bool pending_serial_barrier_ = false;
    bool has_dispatches_in_enc_ = false;
    int split_slot_rr_ = 0;
    struct HazardState;
    std::unique_ptr<HazardState> hazards_;

    bool trace_sync_ = false;
    int prof_step_target_ = -1;
    int mid_flush_threshold_ = 384;
    int dispatches_in_cmd_ = 0;
    int sync_count_ = 0;
    uint64_t enc_count_in_step_ = 0;
    double step_cpu_start_s_ = 0.0;
    const char* last_pipe_name_ = nullptr;
    struct ProfStats;
    std::unique_ptr<ProfStats> prof_;
    void finish_prof_dispatch_locked(const char* name);
};

// Global process-wide Metal device & slab registry (enables zero-copy raw void* -> (MTLBuffer, offset)).
class MetalRegistry {
public:
    static MetalRegistry& instance();

    id<MTLDevice> device() const { return device_; }
    id<MTLLibrary> library() const { return library_; }
    MetalStreamContext* default_stream() const { return default_stream_.get(); }

    void* alloc_shared(size_t bytes);
    void free_shared(void* ptr);
    bool resolve(const void* ptr, MetalSlabRef& out) const;
    MetalSlabRef resolve_or_dummy(const void* ptr, id<MTLBuffer> dummy) const;

    bool query_memory(size_t& free_bytes, size_t& total_bytes) const;
    std::string device_name() const;
    const std::string& init_error() const { return init_error_; }

    // Pass 12: Apple9-native lossless Q6 -> contiguous Q8 repack cache (invalidated on free_shared).
    struct Q6RepackKey {
        uintptr_t ptrs[5] = {};
        int Ns[5] = {};
        int num_projs = 0;
        int K = 0;
        bool operator==(const Q6RepackKey& o) const {
            if (num_projs != o.num_projs || K != o.K) return false;
            for (int i = 0; i < num_projs; ++i) {
                if (ptrs[i] != o.ptrs[i] || Ns[i] != o.Ns[i]) return false;
            }
            return true;
        }
    };
    struct Q6RepackSlab {
        id<MTLBuffer> codes_buf = nil;
        id<MTLBuffer> scales_buf = nil;
        const void* codes_ptr = nullptr;
        const void* scales_ptr = nullptr;
        size_t codes_bytes = 0;
        size_t scales_bytes = 0;
        bool newly_created = false;
        explicit operator bool() const { return codes_buf != nil && scales_buf != nil; }
    };
    Q6RepackSlab get_or_alloc_q6_repack(const Q6RepackKey& key, int total_N, int K);
    void clear_q6_repack_cache();

private:
    MetalRegistry();
    ~MetalRegistry();

    id<MTLDevice> device_ = nil;
    id<MTLLibrary> library_ = nil;
    std::unique_ptr<MetalStreamContext> default_stream_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string init_error_;
};
#endif

// Apple Silicon Unified Memory Metal backend (MTLResourceStorageModeShared, zero H2D/D2H copy).
class MetalMemoryBackend final : public MemoryBackend {
public:
    MetalMemoryBackend();
    ~MetalMemoryBackend() override;

    void* alloc_vram(size_t bytes) override;
    void free_vram(void* ptr) override;
    void* alloc_pinned_ram(size_t bytes) override;
    void free_pinned_ram(void* ptr) override;
    void* alloc_mapped_ram(size_t bytes) override;
    void free_mapped_ram(void* ptr) override;
    void* alloc_cold_host_ram(size_t bytes) override;
    void free_cold_host_ram(void* ptr) override;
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
    bool is_unified_memory() const override { return true; }
    DeviceStreamHandle compute_stream() const override;

private:
    void* stream_ctx_ = nullptr;  // Non-owning pointer to MetalRegistry default stream
};

}  // namespace ink4060
