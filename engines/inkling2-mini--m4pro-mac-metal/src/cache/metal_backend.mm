#import "cache/metal_backend.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace ink4060 {

namespace {

constexpr size_t kMinMetalAllocBytes = 256;

size_t align_metal_len(size_t bytes) {
    if (bytes < kMinMetalAllocBytes) return kMinMetalAllocBytes;
    constexpr size_t kAlign = 256;
    return (bytes + kAlign - 1) & ~(kAlign - 1);
}

std::string find_metallib_path() {
    if (const char* env_path = std::getenv("INK4060_METALLIB_PATH")) {
        if (env_path[0] != '\0' && std::filesystem::exists(env_path)) {
            return std::string(env_path);
        }
    }
    // Check alongside executable first (portable release bundle).
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string exe(sz, '\0');
        if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
            std::error_code ec;
            auto dir = std::filesystem::path(exe.c_str()).parent_path();
            auto beside = dir / "ink4060.metallib";
            if (std::filesystem::exists(beside, ec)) return beside.string();
            auto parent_beside = dir.parent_path() / "ink4060.metallib";
            if (std::filesystem::exists(parent_beside, ec)) return parent_beside.string();
        }
    }
#ifdef INK4060_METALLIB_PATH
    {
        std::error_code ec;
        if (std::filesystem::exists(INK4060_METALLIB_PATH, ec)) {
            return std::string(INK4060_METALLIB_PATH);
        }
    }
#endif
    if (std::filesystem::exists("ink4060.metallib")) return "ink4060.metallib";
    return {};
}

}  // namespace

struct MetalStreamContext::PipelineCache {
    std::mutex mu;
    std::unordered_map<const char*, id<MTLComputePipelineState>> ptr_map;
    std::unordered_map<std::string, id<MTLComputePipelineState>> map;
};

struct MetalStreamContext::PendingList {
    std::vector<PendingD2H> items;
};

struct MetalStreamContext::HazardState {
    std::vector<MetalMemRange> dirty_reads;
    std::vector<MetalMemRange> dirty_writes;
    HazardState() {
        dirty_reads.reserve(64);
        dirty_writes.reserve(32);
    }
};

struct MetalStreamContext::ProfStats {
    struct Entry {
        double gpu_ms = 0.0;
        uint64_t calls = 0;
    };
    std::unordered_map<std::string, Entry> by_kernel;
};

namespace {
double mono_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

MetalStreamContext::ScopedEncoder::~ScopedEncoder() {
    if (owner && prof_name) {
        owner->finish_prof_dispatch_locked(prof_name);
    }
}

MetalStreamContext::MetalStreamContext(id<MTLDevice> device, id<MTLLibrary> library)
    : device_(device),
      library_(library),
      pipelines_(std::make_unique<PipelineCache>()),
      pending_d2h_(std::make_unique<PendingList>()),
      hazards_(std::make_unique<HazardState>()) {
    if (const char* s = std::getenv("INK4060_METAL_SERIAL"); s && s[0] == '1') {
        serial_mode_ = true;
    }
    if (const char* t = std::getenv("INK4060_METAL_TRACE"); t && t[0] == '1') {
        trace_sync_ = true;
    }
    if (const char* ps = std::getenv("INK4060_METAL_PROF_STEP"); ps && ps[0] != '\0') {
        prof_step_target_ = std::atoi(ps);
        prof_ = std::make_unique<ProfStats>();
    }
    if (const char* mf = std::getenv("INK4060_METAL_MIDFLUSH"); mf && mf[0] != '\0') {
        mid_flush_threshold_ = std::atoi(mf);
    }
    @autoreleasepool {
        if (device_) {
            queue_ = [device_ newCommandQueue];
            dummy_buf_ = [device_ newBufferWithLength:256 options:MTLResourceStorageModeShared];
            if (dummy_buf_) {
                std::memset([dummy_buf_ contents], 0, 256);
            }
        }
    }
}

MetalStreamContext::~MetalStreamContext() {
    @autoreleasepool {
        {
            std::lock_guard<std::recursive_mutex> lk(stream_mu_);
            if (pending_d2h_) pending_d2h_->items.clear();
        }
        (void)sync(nullptr);
    }
}

std::string MetalStreamContext::last_error() const {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    return last_error_;
}

void MetalStreamContext::clear_error() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    last_error_.clear();
}

void MetalStreamContext::set_error(const std::string& e) {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    last_error_ = e;
}

MetalStreamContext::SwaSplitSlot MetalStreamContext::swa_split_slot(int slot) {
    SwaSplitSlot res{};
    constexpr int kMaxSwaSplitSlots = 8;
    if (!device_ || slot < 0 || slot >= kMaxSwaSplitSlots) return res;
    constexpr size_t kSlotOBytes = 8ULL * 32ULL * 16ULL * 128ULL * sizeof(float);  // 2 MiB/slot (up to 32 heads)
    constexpr size_t kSlotMlBytes = 8ULL * 32ULL * 16ULL * 2ULL * sizeof(float);   // 32 KiB/slot
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (!swa_split_o_buf_ || !swa_split_ml_buf_) {
        @autoreleasepool {
            if (!swa_split_o_buf_) {
                swa_split_o_buf_ = [device_ newBufferWithLength:static_cast<size_t>(kMaxSwaSplitSlots) * kSlotOBytes
                                                        options:MTLResourceStorageModeShared];
            }
            if (!swa_split_ml_buf_) {
                swa_split_ml_buf_ = [device_ newBufferWithLength:static_cast<size_t>(kMaxSwaSplitSlots) * kSlotMlBytes
                                                         options:MTLResourceStorageModeShared];
            }
        }
    }
    if (!swa_split_o_buf_ || !swa_split_ml_buf_) return res;
    res.o_buf = swa_split_o_buf_;
    res.o_off = static_cast<size_t>(slot) * kSlotOBytes;
    res.o_ptr = static_cast<const uint8_t*>([swa_split_o_buf_ contents]) + res.o_off;
    res.o_bytes = kSlotOBytes;
    res.ml_buf = swa_split_ml_buf_;
    res.ml_off = static_cast<size_t>(slot) * kSlotMlBytes;
    res.ml_ptr = static_cast<const uint8_t*>([swa_split_ml_buf_ contents]) + res.ml_off;
    res.ml_bytes = kSlotMlBytes;
    return res;
}

id<MTLComputePipelineState> MetalStreamContext::pipeline(const char* name) {
    if (!device_ || !library_ || !name) return nil;
    if (__builtin_expect(prof_step_target_ >= 0, 0)) {
        last_pipe_name_ = name;
    }
    std::string err_msg;
    id<MTLComputePipelineState> result = nil;
    {
        std::lock_guard<std::mutex> lk(pipelines_->mu);
        auto pit = pipelines_->ptr_map.find(name);
        if (pit != pipelines_->ptr_map.end()) return pit->second;
        auto it = pipelines_->map.find(name);
        if (it != pipelines_->map.end()) {
            pipelines_->ptr_map.emplace(name, it->second);
            return it->second;
        }

        @autoreleasepool {
            NSString* fn_name = [NSString stringWithUTF8String:name];
            id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
            if (!fn) {
                err_msg = std::string("Metal function not found in metallib: ") + name;
            } else {
                NSError* ns_err = nil;
                id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&ns_err];
                if (!pso) {
                    std::string desc = ns_err ? std::string([[ns_err localizedDescription] UTF8String]) : "unknown error";
                    err_msg = std::string("Metal pipeline creation failed for ") + name + ": " + desc;
                } else {
                    pipelines_->map.emplace(name, pso);
                    pipelines_->ptr_map.emplace(name, pso);
                    result = pso;
                }
            }
        }
    }
    // Call set_error() strictly AFTER releasing pipelines_->mu (eliminates AB-BA lock inversion).
    if (!err_msg.empty()) {
        set_error(err_msg);
        std::fprintf(stderr, "[MetalBackend] %s\n", err_msg.c_str());
    }
    return result;
}

void MetalStreamContext::begin_step_batch() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    ++batch_depth_;
}

void MetalStreamContext::end_step_batch() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (batch_depth_ > 0) {
        --batch_depth_;
        if (batch_depth_ == 0) {
            commit_active();
        }
    }
}

void MetalStreamContext::drain_pending_d2h_after_sync_locked() {
    if (!pending_d2h_ || pending_d2h_->items.empty()) return;
    for (const auto& item : pending_d2h_->items) {
        if (item.dst && item.src && item.bytes > 0 && item.dst != item.src) {
            std::memcpy(item.dst, item.src, item.bytes);
        }
    }
    pending_d2h_->items.clear();
}

void MetalStreamContext::reset_hazard_state_locked() {
    if (hazards_) {
        hazards_->dirty_reads.clear();
        hazards_->dirty_writes.clear();
    }
    pending_serial_barrier_ = false;
    has_dispatches_in_enc_ = false;
    dispatches_in_cmd_ = 0;
}

void MetalStreamContext::barrier_for_serial_locked(id<MTLComputeCommandEncoder> enc) {
    if (!serial_mode_ && enc) {
        if (has_dispatches_in_enc_) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (hazards_) {
                hazards_->dirty_reads.clear();
                hazards_->dirty_writes.clear();
            }
        }
        pending_serial_barrier_ = true;
        has_dispatches_in_enc_ = true;
    }
}

id<MTLComputeCommandEncoder> MetalStreamContext::ensure_encoder_locked() {
    if (pending_d2h_ && !pending_d2h_->items.empty()) {
        // Ensure any queued D2H copy sees pre-overwrite data before encoding new GPU work.
        (void)sync(nullptr);
    }
    if (active_enc_) return active_enc_;
    if (!queue_) return nil;
    @autoreleasepool {
        if (!active_cmd_) {
            active_cmd_ = [queue_ commandBuffer];
        }
        const MTLDispatchType dt = serial_mode_ ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
        active_enc_ = [active_cmd_ computeCommandEncoderWithDispatchType:dt];
        reset_hazard_state_locked();
    }
    return active_enc_;
}

id<MTLComputeCommandEncoder> MetalStreamContext::ensure_encoder() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    id<MTLComputeCommandEncoder> enc = ensure_encoder_locked();
    barrier_for_serial_locked(enc);
    return enc;
}

MetalStreamContext::ScopedEncoder MetalStreamContext::acquire_encoder() {
    ScopedEncoder se;
    se.lock = std::unique_lock<std::recursive_mutex>(stream_mu_);
    if (__builtin_expect(mid_flush_threshold_ > 0 && batch_depth_ > 0 &&
                         dispatches_in_cmd_ >= mid_flush_threshold_ &&
                         !(prof_step_target_ >= 0 && sync_count_ == prof_step_target_), 0)) {
        commit_active();
    }
    ++dispatches_in_cmd_;
    if (__builtin_expect(trace_sync_, 0)) {
        if (enc_count_in_step_ == 0) step_cpu_start_s_ = mono_sec();
        ++enc_count_in_step_;
    }
    se.enc = ensure_encoder_locked();
    barrier_for_serial_locked(se.enc);
    if (__builtin_expect(prof_step_target_ >= 0 && sync_count_ == prof_step_target_ && se.enc != nil, 0)) {
        se.owner = this;
        se.prof_name = last_pipe_name_ ? last_pipe_name_ : "unknown";
    }
    return se;
}

void MetalStreamContext::prepare_concurrent_locked(
    id<MTLComputeCommandEncoder> enc,
    const MetalMemRange* reads, int n_reads,
    const MetalMemRange* writes, int n_writes) {
    if (!enc) return;
    if (serial_mode_ || !hazards_) {
        barrier_for_serial_locked(enc);
        return;
    }
    auto overlaps = [](const MetalMemRange& a, const MetalMemRange& b) {
        return a.lo < b.hi && b.lo < a.hi;
    };
    bool need_barrier = pending_serial_barrier_ ||
                        hazards_->dirty_reads.size() >= 64 ||
                        hazards_->dirty_writes.size() >= 32;
    if (!need_barrier && has_dispatches_in_enc_) {
        for (int i = 0; i < n_reads && !need_barrier; ++i) {
            if (reads[i].lo >= reads[i].hi) continue;
            for (const auto& w : hazards_->dirty_writes) {
                if (overlaps(reads[i], w)) { need_barrier = true; break; }
            }
        }
        for (int i = 0; i < n_writes && !need_barrier; ++i) {
            if (writes[i].lo >= writes[i].hi) continue;
            for (const auto& w : hazards_->dirty_writes) {
                if (overlaps(writes[i], w)) { need_barrier = true; break; }
            }
            for (const auto& r : hazards_->dirty_reads) {
                if (overlaps(writes[i], r)) { need_barrier = true; break; }
            }
        }
    }
    if (need_barrier && has_dispatches_in_enc_) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        hazards_->dirty_reads.clear();
        hazards_->dirty_writes.clear();
        pending_serial_barrier_ = false;
    }
    for (int i = 0; i < n_reads; ++i) {
        if (reads[i].lo < reads[i].hi) hazards_->dirty_reads.push_back(reads[i]);
    }
    for (int i = 0; i < n_writes; ++i) {
        if (writes[i].lo < writes[i].hi) hazards_->dirty_writes.push_back(writes[i]);
    }
    has_dispatches_in_enc_ = true;
}

MetalStreamContext::ScopedEncoder MetalStreamContext::acquire_encoder_concurrent(
    const MetalMemRange* reads, int n_reads,
    const MetalMemRange* writes, int n_writes) {
    if (serial_mode_) return acquire_encoder();
    ScopedEncoder se;
    se.lock = std::unique_lock<std::recursive_mutex>(stream_mu_);
    if (__builtin_expect(mid_flush_threshold_ > 0 && batch_depth_ > 0 &&
                         dispatches_in_cmd_ >= mid_flush_threshold_ &&
                         !(prof_step_target_ >= 0 && sync_count_ == prof_step_target_), 0)) {
        commit_active();
    }
    ++dispatches_in_cmd_;
    if (__builtin_expect(trace_sync_, 0)) {
        if (enc_count_in_step_ == 0) step_cpu_start_s_ = mono_sec();
        ++enc_count_in_step_;
    }
    se.enc = ensure_encoder_locked();
    prepare_concurrent_locked(se.enc, reads, n_reads, writes, n_writes);
    if (__builtin_expect(prof_step_target_ >= 0 && sync_count_ == prof_step_target_ && se.enc != nil, 0)) {
        se.owner = this;
        se.prof_name = last_pipe_name_ ? last_pipe_name_ : "unknown";
    }
    return se;
}

void MetalStreamContext::finish_prof_dispatch_locked(const char* name) {
    if (!prof_ || !active_cmd_) return;
    @autoreleasepool {
        if (active_enc_) {
            [active_enc_ endEncoding];
            active_enc_ = nil;
        }
        reset_hazard_state_locked();
        id<MTLCommandBuffer> cb = active_cmd_;
        active_cmd_ = nil;
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError) {
            NSError* e = [cb error];
            last_error_ = e ? std::string([[e localizedDescription] UTF8String])
                            : "MTLCommandBuffer execution error";
            if (pending_d2h_) pending_d2h_->items.clear();
            return;
        }
        const double t0 = [cb GPUStartTime];
        const double t1 = [cb GPUEndTime];
        auto& e = prof_->by_kernel[name];
        if (t0 > 0.0 && t1 >= t0) e.gpu_ms += (t1 - t0) * 1000.0;
        e.calls += 1;
    }
}

void MetalStreamContext::commit_active() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    @autoreleasepool {
        if (active_enc_) {
            [active_enc_ endEncoding];
            active_enc_ = nil;
        }
        reset_hazard_state_locked();
        if (active_cmd_) {
            [active_cmd_ commit];
            last_committed_cmd_ = active_cmd_;
            active_cmd_ = nil;
        }
    }
}

bool MetalStreamContext::sync(std::string* err) {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    @autoreleasepool {
        const double t_pre_commit = trace_sync_ ? mono_sec() : 0.0;
        commit_active();
        double gpu_ms = 0.0;
        if (last_committed_cmd_) {
            [last_committed_cmd_ waitUntilCompleted];
            if (trace_sync_) {
                const double g0 = [last_committed_cmd_ GPUStartTime];
                const double g1 = [last_committed_cmd_ GPUEndTime];
                if (g0 > 0.0 && g1 >= g0) gpu_ms = (g1 - g0) * 1000.0;
            }
            if ([last_committed_cmd_ status] == MTLCommandBufferStatusError) {
                NSError* e = [last_committed_cmd_ error];
                last_error_ = e ? std::string([[e localizedDescription] UTF8String])
                                : "MTLCommandBuffer execution error";
                if (err) *err = last_error_;
                last_committed_cmd_ = nil;
                if (pending_d2h_) pending_d2h_->items.clear();
                return false;
            }
            last_committed_cmd_ = nil;
        }
        if (__builtin_expect(trace_sync_, 0) && enc_count_in_step_ > 0) {
            const double t_done = mono_sec();
            const double cpu_enc_ms = (t_pre_commit - step_cpu_start_s_) * 1000.0;
            const double wait_ms = (t_done - t_pre_commit) * 1000.0;
            std::fprintf(stderr, "[METAL-TRACE step=%d] encs=%llu cpu_enc=%.2fms wait=%.2fms gpu=%.2fms total=%.2fms\n",
                         sync_count_, static_cast<unsigned long long>(enc_count_in_step_),
                         cpu_enc_ms, wait_ms, gpu_ms, cpu_enc_ms + wait_ms);
            enc_count_in_step_ = 0;
        }
        if (__builtin_expect(prof_step_target_ >= 0 && sync_count_ == prof_step_target_ && prof_, 0)) {
            std::vector<std::pair<std::string, ProfStats::Entry>> rows(prof_->by_kernel.begin(), prof_->by_kernel.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.gpu_ms > b.second.gpu_ms; });
            double tot = 0.0;
            for (const auto& r : rows) tot += r.second.gpu_ms;
            std::fprintf(stderr, "\n=== [METAL-KERNEL-PROF step=%d] total_gpu=%.2f ms ===\n", sync_count_, tot);
            for (const auto& r : rows) {
                std::fprintf(stderr, "  %-38s : %7.2f ms (%5.1f%%)  calls=%4llu  avg=%6.1f us\n",
                             r.first.c_str(), r.second.gpu_ms, tot > 0 ? 100.0 * r.second.gpu_ms / tot : 0.0,
                             static_cast<unsigned long long>(r.second.calls),
                             r.second.calls ? r.second.gpu_ms * 1000.0 / r.second.calls : 0.0);
            }
            prof_->by_kernel.clear();
        }
        ++sync_count_;
        if (!last_error_.empty()) {
            if (pending_d2h_) pending_d2h_->items.clear();
            if (err) *err = last_error_;
            return false;
        }
        drain_pending_d2h_after_sync_locked();
        return true;
    }
}

id<MTLCommandBuffer> MetalStreamContext::commit_and_get_marker() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    @autoreleasepool {
        if (!active_cmd_ && !active_enc_) {
            if (last_committed_cmd_) return last_committed_cmd_;
            active_cmd_ = [queue_ commandBuffer];
        }
        commit_active();
        return last_committed_cmd_;
    }
}

void MetalStreamContext::dispatch_copy_kernel_locked(
    id<MTLComputePipelineState> pso, MetalSlabRef dst, MetalSlabRef src,
    const void* dst_ptr, const void* src_ptr, size_t bytes) {
    if (bytes == 0 || !pso) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked();
        if (!enc) return;
        const MetalMemRange reads[1] = {MetalMemRange::make(src_ptr, bytes)};
        const MetalMemRange writes[1] = {MetalMemRange::make(dst_ptr, bytes)};
        prepare_concurrent_locked(enc, reads, 1, writes, 1);

        const uint64_t n_bytes = static_cast<uint64_t>(bytes);
        [enc setComputePipelineState:pso];
        [enc setBuffer:dst.buffer offset:dst.offset atIndex:0];
        [enc setBuffer:src.buffer offset:src.offset atIndex:1];
        [enc setBytes:&n_bytes length:sizeof(n_bytes) atIndex:2];

        const NSUInteger tg = 256;
        const NSUInteger n_vec = (bytes + 15) / 16;
        const NSUInteger groups = std::max<NSUInteger>(1, (n_vec + tg - 1) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void MetalStreamContext::dispatch_copy_inline_kernel_locked(
    id<MTLComputePipelineState> pso, MetalSlabRef dst,
    const void* dst_ptr, const void* src, size_t bytes) {
    if (bytes == 0 || bytes > 4096 || !pso) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked();
        if (!enc) return;
        const MetalMemRange writes[1] = {MetalMemRange::make(dst_ptr, bytes)};
        prepare_concurrent_locked(enc, nullptr, 0, writes, 1);

        const uint64_t n_bytes = static_cast<uint64_t>(bytes);
        [enc setComputePipelineState:pso];
        [enc setBuffer:dst.buffer offset:dst.offset atIndex:0];
        [enc setBytes:src length:bytes atIndex:1];
        [enc setBytes:&n_bytes length:sizeof(n_bytes) atIndex:2];

        const NSUInteger tg = 256;
        const NSUInteger n_vec = (bytes + 15) / 16;
        const NSUInteger groups = std::max<NSUInteger>(1, (n_vec + tg - 1) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

void MetalStreamContext::dispatch_memset_kernel_locked(
    id<MTLComputePipelineState> pso, MetalSlabRef dst,
    const void* dst_ptr, uint8_t value, size_t bytes) {
    if (bytes == 0 || !pso) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder_locked();
        if (!enc) return;
        const MetalMemRange writes[1] = {MetalMemRange::make(dst_ptr, bytes)};
        prepare_concurrent_locked(enc, nullptr, 0, writes, 1);

        struct MemsetArgs {
            uint64_t n_bytes;
            uint32_t fill_byte;
            uint32_t pad;
        } args{static_cast<uint64_t>(bytes), static_cast<uint32_t>(value), 0u};

        [enc setComputePipelineState:pso];
        [enc setBuffer:dst.buffer offset:dst.offset atIndex:0];
        [enc setBytes:&args length:sizeof(args) atIndex:1];

        const NSUInteger tg = 256;
        const NSUInteger n_vec = (bytes + 15) / 16;
        const NSUInteger groups = std::max<NSUInteger>(1, (n_vec + tg - 1) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
}

bool MetalStreamContext::copy_d2d_async(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0 || dst == src) return true;
    auto& reg = MetalRegistry::instance();
    MetalSlabRef dref{}, sref{};
    const bool both_metal = reg.resolve(dst, dref) && reg.resolve(src, sref);
    id<MTLComputePipelineState> pso = both_metal ? pipeline("metal_copy_bytes_kernel") : nil;
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (both_metal && pso) {
        dispatch_copy_kernel_locked(pso, dref, sref, dst, src, bytes);
        return true;
    }
    if (!sync(err)) return false;
    std::memcpy(dst, src, bytes);
    return true;
}

bool MetalStreamContext::copy_h2d_async(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0 || dst == src) return true;
    auto& reg = MetalRegistry::instance();
    MetalSlabRef dref{}, sref{};
    const bool dst_metal = reg.resolve(dst, dref);
    const bool src_metal = dst_metal && reg.resolve(src, sref);
    const bool can_gpu = dst_metal && (src_metal || bytes <= 4096);
    id<MTLComputePipelineState> pso = can_gpu ? pipeline("metal_copy_bytes_kernel") : nil;
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (dst_metal && pso) {
        if (src_metal) {
            dispatch_copy_kernel_locked(pso, dref, sref, dst, src, bytes);
            return true;
        }
        if (bytes <= 4096) {
            dispatch_copy_inline_kernel_locked(pso, dref, dst, src, bytes);
            return true;
        }
    }
    // Large non-Metal host staging copy (e.g. prefix checkpoint upload): sync then direct unified memcpy.
    if (!sync(err)) return false;
    std::memcpy(dst, src, bytes);
    return true;
}

bool MetalStreamContext::copy_d2h_async(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0 || dst == src) return true;
    auto& reg = MetalRegistry::instance();
    MetalSlabRef dref{}, sref{};
    const bool both_metal = reg.resolve(dst, dref) && reg.resolve(src, sref);
    id<MTLComputePipelineState> pso = both_metal ? pipeline("metal_copy_bytes_kernel") : nil;
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (active_enc_ && both_metal && pso) {
        dispatch_copy_kernel_locked(pso, dref, sref, dst, src, bytes);
        return true;
    }
    // Defer unified-memory memcpy until sync() (zero extra command buffer or encoder break).
    pending_d2h_->items.push_back(PendingD2H{dst, src, bytes});
    (void)err;
    return true;
}

bool MetalStreamContext::memset_async(void* dst, int value, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    auto& reg = MetalRegistry::instance();
    MetalSlabRef dref{};
    const bool dst_metal = reg.resolve(dst, dref);
    id<MTLComputePipelineState> pso = dst_metal ? pipeline("metal_memset_bytes_kernel") : nil;
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (dst_metal && pso) {
        dispatch_memset_kernel_locked(pso, dref, dst, static_cast<uint8_t>(value & 0xff), bytes);
        return true;
    }
    if (!sync(err)) return false;
    std::memset(dst, value, bytes);
    return true;
}

// =============================================================================
// MetalRegistry (Process-wide Device + Sorted Shared-Buffer Slab Table)
// =============================================================================
struct MetalRegistry::Impl {
    struct Entry {
        uintptr_t base = 0;
        uintptr_t end = 0;
        __unsafe_unretained id<MTLBuffer> buf = nil;
    };
    struct Q6KeyHash {
        size_t operator()(const Q6RepackKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.num_projs) * 0x9e3779b97f4a7c15ULL ^ static_cast<size_t>(k.K);
            for (int i = 0; i < k.num_projs; ++i) {
                h ^= (static_cast<size_t>(k.ptrs[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
                h ^= static_cast<size_t>(k.Ns[i]) * 2654435761ULL;
            }
            return h;
        }
    };
    mutable std::shared_mutex mu;
    std::vector<Entry> sorted;
    std::unordered_map<uintptr_t, id<MTLBuffer>> owned;
    mutable std::shared_mutex repack_mu;
    std::unordered_map<Q6RepackKey, Q6RepackSlab, Q6KeyHash> repack_cache;
};

MetalRegistry& MetalRegistry::instance() {
    static MetalRegistry g_reg;
    return g_reg;
}

MetalRegistry::MetalRegistry() : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            init_error_ = "MTLCreateSystemDefaultDevice() returned nil";
            std::fprintf(stderr, "[MetalBackend] %s\n", init_error_.c_str());
            return;
        }
        std::string lib_path = find_metallib_path();
        if (lib_path.empty()) {
            init_error_ = "ink4060.metallib not found";
            std::fprintf(stderr, "[MetalBackend] %s\n", init_error_.c_str());
        } else {
            NSError* ns_err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
            library_ = [device_ newLibraryWithURL:url error:&ns_err];
            if (!library_) {
                init_error_ = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : ("Failed to load metallib: " + lib_path);
                std::fprintf(stderr, "[MetalBackend] %s\n", init_error_.c_str());
            }
        }
        default_stream_ = std::make_unique<MetalStreamContext>(device_, library_);
    }
}

MetalRegistry::~MetalRegistry() {
    default_stream_.reset();
    {
        std::unique_lock<std::shared_mutex> rlk(impl_->repack_mu);
        impl_->repack_cache.clear();
    }
    std::unique_lock<std::shared_mutex> lk(impl_->mu);
    impl_->sorted.clear();
    impl_->owned.clear();
}

void* MetalRegistry::alloc_shared(size_t bytes) {
    if (!device_) return nullptr;
    @autoreleasepool {
        const size_t alloc_len = align_metal_len(bytes);
        if (alloc_len > static_cast<size_t>([device_ maxBufferLength])) {
            std::fprintf(stderr, "[MetalBackend] Allocation %zu B exceeds maxBufferLength %llu B\n",
                         alloc_len, static_cast<unsigned long long>([device_ maxBufferLength]));
            return nullptr;
        }
        id<MTLBuffer> buf = [device_ newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!buf) {
            std::fprintf(stderr, "[MetalBackend] newBufferWithLength(%zu) failed\n", alloc_len);
            return nullptr;
        }
        void* ptr = [buf contents];
        const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t end = base + alloc_len;

        std::unique_lock<std::shared_mutex> lk(impl_->mu);
        impl_->owned.emplace(base, buf);
        Impl::Entry e{base, end, buf};
        auto it = std::lower_bound(impl_->sorted.begin(), impl_->sorted.end(), base,
                                   [](const Impl::Entry& a, uintptr_t b) { return a.base < b; });
        impl_->sorted.insert(it, e);
        return ptr;
    }
}

void MetalRegistry::free_shared(void* ptr) {
    if (!ptr) return;
    @autoreleasepool {
        if (default_stream_) {
            // Ensure no in-flight GPU command buffer references the buffer being released.
            (void)default_stream_->sync(nullptr);
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
        uintptr_t freed_end = base;
        {
            std::unique_lock<std::shared_mutex> lk(impl_->mu);
            auto it = std::lower_bound(impl_->sorted.begin(), impl_->sorted.end(), base,
                                       [](const Impl::Entry& a, uintptr_t b) { return a.base < b; });
            if (it != impl_->sorted.end() && it->base == base) {
                freed_end = it->end;
                impl_->sorted.erase(it);
            }
            impl_->owned.erase(base);
        }
        if (freed_end > base) {
            std::unique_lock<std::shared_mutex> rlk(impl_->repack_mu);
            for (auto rit = impl_->repack_cache.begin(); rit != impl_->repack_cache.end(); ) {
                bool hit = false;
                for (int i = 0; i < rit->first.num_projs; ++i) {
                    if (rit->first.ptrs[i] >= base && rit->first.ptrs[i] < freed_end) {
                        hit = true;
                        break;
                    }
                }
                if (hit) rit = impl_->repack_cache.erase(rit);
                else ++rit;
            }
        }
    }
}

MetalRegistry::Q6RepackSlab MetalRegistry::get_or_alloc_q6_repack(const Q6RepackKey& key, int total_N, int K) {
    Q6RepackSlab out{};
    if (!device_ || total_N <= 0 || K <= 0) return out;
    {
        std::shared_lock<std::shared_mutex> rlk(impl_->repack_mu);
        auto it = impl_->repack_cache.find(key);
        if (it != impl_->repack_cache.end()) {
            out = it->second;
            out.newly_created = false;
            return out;
        }
    }
    @autoreleasepool {
        std::unique_lock<std::shared_mutex> rlk(impl_->repack_mu);
        auto it = impl_->repack_cache.find(key);
        if (it != impl_->repack_cache.end()) {
            out = it->second;
            out.newly_created = false;
            return out;
        }
        const size_t c_bytes = align_metal_len(static_cast<size_t>(total_N) * static_cast<size_t>(K));
        const size_t s_bytes = align_metal_len(static_cast<size_t>(total_N) * static_cast<size_t>(K >> 5) * 2);
        id<MTLBuffer> cb = [device_ newBufferWithLength:c_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> sb = [device_ newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
        if (!cb || !sb) return out;
        out.codes_buf = cb;
        out.scales_buf = sb;
        out.codes_ptr = [cb contents];
        out.scales_ptr = [sb contents];
        out.codes_bytes = c_bytes;
        out.scales_bytes = s_bytes;
        out.newly_created = false;
        impl_->repack_cache.emplace(key, out);
        out.newly_created = true;
        return out;
    }
}

void MetalRegistry::clear_q6_repack_cache() {
    if (default_stream_) (void)default_stream_->sync(nullptr);
    std::unique_lock<std::shared_mutex> rlk(impl_->repack_mu);
    impl_->repack_cache.clear();
}

bool MetalRegistry::resolve(const void* ptr, MetalSlabRef& out) const {
    if (!ptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::shared_lock<std::shared_mutex> lk(impl_->mu);
    auto it = std::upper_bound(impl_->sorted.begin(), impl_->sorted.end(), addr,
                               [](uintptr_t a, const Impl::Entry& e) { return a < e.base; });
    if (it == impl_->sorted.begin()) return false;
    --it;
    if (addr >= it->base && addr < it->end) {
        out.buffer = it->buf;
        out.offset = static_cast<NSUInteger>(addr - it->base);
        return true;
    }
    return false;
}

MetalSlabRef MetalRegistry::resolve_or_dummy(const void* ptr, id<MTLBuffer> dummy) const {
    MetalSlabRef ref{};
    if (ptr && resolve(ptr, ref)) return ref;
    ref.buffer = dummy;
    ref.offset = 0;
    return ref;
}

bool MetalRegistry::query_memory(size_t& free_bytes, size_t& total_bytes) const {
    if (!device_) {
        free_bytes = 0;
        total_bytes = 0;
        return false;
    }
    total_bytes = static_cast<size_t>([device_ recommendedMaxWorkingSetSize]);
    const size_t used = static_cast<size_t>([device_ currentAllocatedSize]);
    free_bytes = (total_bytes > used) ? (total_bytes - used) : 0;
    return true;
}

std::string MetalRegistry::device_name() const {
    if (!device_) return "Metal (unavailable)";
    @autoreleasepool {
        NSString* n = [device_ name];
        return n ? std::string([n UTF8String]) : "Apple Silicon Metal";
    }
}

// =============================================================================
// MetalMemoryBackend
// =============================================================================
MetalMemoryBackend::MetalMemoryBackend() {
    auto& reg = MetalRegistry::instance();
    stream_ctx_ = reg.default_stream();
}

MetalMemoryBackend::~MetalMemoryBackend() = default;

void* MetalMemoryBackend::alloc_vram(size_t bytes) {
    return MetalRegistry::instance().alloc_shared(bytes);
}

void MetalMemoryBackend::free_vram(void* ptr) {
    MetalRegistry::instance().free_shared(ptr);
}

void* MetalMemoryBackend::alloc_pinned_ram(size_t bytes) {
    return MetalRegistry::instance().alloc_shared(bytes);
}

void MetalMemoryBackend::free_pinned_ram(void* ptr) {
    MetalRegistry::instance().free_shared(ptr);
}

void* MetalMemoryBackend::alloc_mapped_ram(size_t bytes) {
    return MetalRegistry::instance().alloc_shared(bytes);
}

void MetalMemoryBackend::free_mapped_ram(void* ptr) {
    MetalRegistry::instance().free_shared(ptr);
}

void* MetalMemoryBackend::alloc_cold_host_ram(size_t bytes) {
    void* ptr = nullptr;
    const size_t sz = (bytes == 0) ? 64 : bytes;
    if (posix_memalign(&ptr, 64, sz) != 0) return nullptr;
    return ptr;
}

void MetalMemoryBackend::free_cold_host_ram(void* ptr) {
    std::free(ptr);
}

void* MetalMemoryBackend::mapped_device_ptr(void* host_ptr) {
    return host_ptr;
}

void MetalMemoryBackend::copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) {
    if (bytes == 0 || dst_ram == src_vram) return;
    sync();
    std::memcpy(dst_ram, src_vram, bytes);
}

void MetalMemoryBackend::copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) {
    if (bytes == 0 || dst_vram == src_ram) return;
    sync();
    std::memcpy(dst_vram, src_ram, bytes);
}

void MetalMemoryBackend::copy_d2h_async(void* dst_ram, const void* src_vram, size_t bytes) {
    if (auto* ctx = static_cast<MetalStreamContext*>(stream_ctx_)) {
        (void)ctx->copy_d2h_async(dst_ram, src_vram, bytes, nullptr);
    } else if (bytes > 0 && dst_ram != src_vram) {
        std::memcpy(dst_ram, src_vram, bytes);
    }
}

void MetalMemoryBackend::copy_h2d_async(void* dst_vram, const void* src_ram, size_t bytes) {
    if (auto* ctx = static_cast<MetalStreamContext*>(stream_ctx_)) {
        (void)ctx->copy_h2d_async(dst_vram, src_ram, bytes, nullptr);
    } else if (bytes > 0 && dst_vram != src_ram) {
        std::memcpy(dst_vram, src_ram, bytes);
    }
}

void MetalMemoryBackend::copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) {
    if (auto* ctx = static_cast<MetalStreamContext*>(stream_ctx_)) {
        (void)ctx->copy_d2d_async(dst_vram, src_vram, bytes, nullptr);
    } else if (bytes > 0 && dst_vram != src_vram) {
        std::memcpy(dst_vram, src_vram, bytes);
    }
}

void MetalMemoryBackend::zero_vram(void* ptr, size_t bytes) {
    if (bytes == 0 || !ptr) return;
    sync();
    std::memset(ptr, 0, bytes);
}

void MetalMemoryBackend::sync() {
    if (auto* ctx = static_cast<MetalStreamContext*>(stream_ctx_)) {
        (void)ctx->sync(nullptr);
    }
}

bool MetalMemoryBackend::query_device_memory(size_t& free_bytes, size_t& total_bytes) const {
    return MetalRegistry::instance().query_memory(free_bytes, total_bytes);
}

std::string MetalMemoryBackend::device_name() const {
    return MetalRegistry::instance().device_name();
}

DeviceStreamHandle MetalMemoryBackend::compute_stream() const {
    return reinterpret_cast<DeviceStreamHandle>(stream_ctx_);
}

}  // namespace ink4060
