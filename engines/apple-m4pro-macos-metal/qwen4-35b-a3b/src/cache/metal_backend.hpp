#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mutex>
#endif

namespace qwen4 {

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

    id<MTLComputeCommandEncoder> ensure_encoder();
    ScopedEncoder acquire_encoder();
    ScopedEncoder acquire_encoder_concurrent(
        const MetalMemRange* reads, int n_reads,
        const MetalMemRange* writes, int n_writes);

    void emit_barrier_if_concurrent(id<MTLComputeCommandEncoder> enc) const {
        if (!serial_mode_ && enc) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    struct SplitKSlot {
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
    // 8-slot split-K scratch for QSA FlashDecode (rows<=8, heads=16, head_dim=256, splits<=16).
    SplitKSlot qsa_split_slot(int slot);
    int next_split_slot() {
        std::lock_guard<std::recursive_mutex> lk(stream_mu_);
        const int s = split_slot_rr_ & 7;
        split_slot_rr_ = (split_slot_rr_ + 1) & 7;
        return s;
    }

    struct PrivateScratch {
        id<MTLBuffer> buf = nil;
        const void* hazard_key = nullptr;
        size_t bytes = 0;
        explicit operator bool() const { return buf != nil; }
    };
    // GPU-private scratch buffers (slot 0: GDN WY, slot 1: QSA multi-query union).
    PrivateScratch ensure_private_scratch(int slot, size_t min_bytes);

    void commit_active();
    bool sync(std::string* err = nullptr);

    bool copy_d2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool copy_h2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool copy_d2h_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
    bool memset_async(void* dst, int value, size_t bytes, std::string* err = nullptr);

    std::unique_lock<std::recursive_mutex> lock_stream() const {
        return std::unique_lock<std::recursive_mutex>(stream_mu_);
    }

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
    id<MTLBuffer> qsa_split_o_buf_ = nil;
    id<MTLBuffer> qsa_split_ml_buf_ = nil;
    id<MTLBuffer> priv_scratch_buf_[4] = {nil, nil, nil, nil};
    size_t priv_scratch_bytes_[4] = {0, 0, 0, 0};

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

    bool serial_mode_ = false;
    bool pending_serial_barrier_ = false;
    bool has_dispatches_in_enc_ = false;
    int split_slot_rr_ = 0;
    struct HazardState;
    std::unique_ptr<HazardState> hazards_;

    bool trace_sync_ = false;
    bool prof_armed_ = false;
    bool collect_step_stats_ = false;
    int prof_step_target_ = -1;
    int mid_flush_threshold_ = 384;
    int dispatches_in_cmd_ = 0;
    int sync_count_ = 0;
    uint64_t enc_count_in_step_ = 0;
    uint64_t barriers_in_step_ = 0;
    uint64_t commits_in_step_ = 0;
    double step_cpu_start_s_ = 0.0;
    double last_gpu_ms_ = 0.0;
    double last_cpu_enc_ms_ = 0.0;
    double last_wait_ms_ = 0.0;
    uint64_t last_dispatches_ = 0;
    uint64_t last_barriers_ = 0;
    uint64_t last_commits_ = 0;
    const char* last_pipe_name_ = nullptr;
    const char* prof_tag_ = nullptr;
    struct ProfStats;
    std::unique_ptr<ProfStats> prof_;
    void finish_prof_dispatch_locked(const char* name);
    bool is_prof_active_locked() const {
        return prof_armed_ || (prof_step_target_ >= 0 && sync_count_ == prof_step_target_);
    }

public:
    void set_prof_tag(const char* tag) { prof_tag_ = tag; }
    void arm_prof_next_step();
    void set_collect_step_stats(bool en) { collect_step_stats_ = en; }
    bool is_prof_active() const { return prof_armed_ || prof_step_target_ >= 0; }
    void get_last_step_stats(double& gpu_ms, double& cpu_enc_ms, double& wait_ms,
                             uint64_t& dispatches, uint64_t& barriers, uint64_t& commits) const;
private:
};

class MetalRegistry {
public:
    static MetalRegistry& instance();

    id<MTLDevice> device() const { return device_; }
    id<MTLLibrary> library() const { return library_; }
    MetalStreamContext* default_stream() const { return default_stream_.get(); }

    void* alloc_shared(size_t bytes);
    void free_shared(void* ptr);
    bool register_no_copy(void* page_aligned_ptr, size_t bytes);
    void unregister_no_copy(void* page_aligned_ptr);

    bool resolve(const void* ptr, MetalSlabRef& out) const;
    MetalSlabRef resolve_or_dummy(const void* ptr, id<MTLBuffer> dummy) const;

    bool query_memory(size_t& free_bytes, size_t& total_bytes) const;
    std::string device_name() const;
    const std::string& init_error() const { return init_error_; }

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

// C++-callable Metal runtime helpers (usable from pure .cpp files).
void* metal_alloc_shared(size_t bytes);
void metal_free_shared(void* ptr);
bool metal_register_no_copy(void* page_aligned_ptr, size_t bytes);
void metal_unregister_no_copy(void* page_aligned_ptr);
bool metal_sync(std::string* err = nullptr);
void metal_begin_step_batch();
void metal_end_step_batch();
bool metal_copy_d2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
bool metal_copy_h2d_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
bool metal_copy_d2h_async(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
bool metal_memset_async(void* dst, int value, size_t bytes, std::string* err = nullptr);
bool metal_query_memory(size_t& free_bytes, size_t& total_bytes);
std::string metal_device_name();
std::string metal_init_error();

// Zero-overhead profiling and step-stats hooks (inactive unless explicitly armed).
void metal_prof_set_tag(const char* tag);
void metal_prof_arm_next_step();
bool metal_prof_is_armed();
void metal_set_collect_step_stats(bool enable);
void metal_get_last_step_stats(double& gpu_ms, double& cpu_enc_ms, double& wait_ms,
                               uint64_t& dispatches, uint64_t& barriers, uint64_t& commits);

struct ScopedMetalProfTag {
    const char* prev = nullptr;
    bool active = false;
    explicit ScopedMetalProfTag(const char* tag) {
        if (__builtin_expect(metal_prof_is_armed(), 0)) {
            active = true;
            metal_prof_set_tag(tag);
        }
    }
    ~ScopedMetalProfTag() {
        if (__builtin_expect(active, 0)) {
            metal_prof_set_tag(nullptr);
        }
    }
};

}  // namespace qwen4
