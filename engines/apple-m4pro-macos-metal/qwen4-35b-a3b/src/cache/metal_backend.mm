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

namespace qwen4 {

namespace {

constexpr size_t kMinMetalAllocBytes = 256;

size_t align_metal_len(size_t bytes) {
    if (bytes < kMinMetalAllocBytes) return kMinMetalAllocBytes;
    constexpr size_t kAlign = 256;
    return (bytes + kAlign - 1) & ~(kAlign - 1);
}

std::string find_metallib_path() {
    if (const char* env_path = std::getenv("QWEN4_METALLIB_PATH")) {
        if (env_path[0] != '\0' && std::filesystem::exists(env_path)) {
            return std::string(env_path);
        }
    }
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string exe(sz, '\0');
        if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
            std::error_code ec;
            auto dir = std::filesystem::path(exe.c_str()).parent_path();
            auto beside = dir / "qwen4.metallib";
            if (std::filesystem::exists(beside, ec)) return beside.string();
            auto parent_beside = dir.parent_path() / "qwen4.metallib";
            if (std::filesystem::exists(parent_beside, ec)) return parent_beside.string();
        }
    }
#ifdef QWEN4_METALLIB_PATH
    {
        std::error_code ec;
        if (std::filesystem::exists(QWEN4_METALLIB_PATH, ec)) {
            return std::string(QWEN4_METALLIB_PATH);
        }
    }
#endif
    if (std::filesystem::exists("qwen4.metallib")) return "qwen4.metallib";
    return {};
}

double mono_sec() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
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
    std::unordered_map<std::string, Entry> by_tag;
    std::vector<id<MTLCommandBuffer>> step_cmds;
};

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
    if (const char* s = std::getenv("QWEN4_METAL_SERIAL"); s && s[0] == '1') {
        serial_mode_ = true;
    }
    if (const char* t = std::getenv("QWEN4_METAL_TRACE"); t && t[0] == '1') {
        trace_sync_ = true;
    }
    if (const char* ps = std::getenv("QWEN4_METAL_PROF_STEP"); ps && ps[0] != '\0') {
        prof_step_target_ = std::atoi(ps);
        prof_ = std::make_unique<ProfStats>();
    }
    if (const char* mf = std::getenv("QWEN4_METAL_MIDFLUSH"); mf && mf[0] != '\0') {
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

MetalStreamContext::SplitKSlot MetalStreamContext::qsa_split_slot(int slot) {
    SplitKSlot res{};
    constexpr int kMaxSlots = 8;
    if (!device_ || slot < 0 || slot >= kMaxSlots) return res;
    // rows<=8, heads=16, splits<=16, head_dim=256 => 8*16*16*256*4 = 2 MiB/slot
    constexpr size_t kSlotOBytes = 8ULL * 16ULL * 16ULL * 256ULL * sizeof(float);
    constexpr size_t kSlotMlBytes = 8ULL * 16ULL * 16ULL * 2ULL * sizeof(float);
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (!qsa_split_o_buf_ || !qsa_split_ml_buf_) {
        @autoreleasepool {
            if (!qsa_split_o_buf_) {
                qsa_split_o_buf_ = [device_ newBufferWithLength:static_cast<size_t>(kMaxSlots) * kSlotOBytes
                                                        options:MTLResourceStorageModeShared];
            }
            if (!qsa_split_ml_buf_) {
                qsa_split_ml_buf_ = [device_ newBufferWithLength:static_cast<size_t>(kMaxSlots) * kSlotMlBytes
                                                         options:MTLResourceStorageModeShared];
            }
        }
    }
    if (!qsa_split_o_buf_ || !qsa_split_ml_buf_) return res;
    res.o_buf = qsa_split_o_buf_;
    res.o_off = static_cast<size_t>(slot) * kSlotOBytes;
    res.o_ptr = static_cast<const uint8_t*>([qsa_split_o_buf_ contents]) + res.o_off;
    res.o_bytes = kSlotOBytes;
    res.ml_buf = qsa_split_ml_buf_;
    res.ml_off = static_cast<size_t>(slot) * kSlotMlBytes;
    res.ml_ptr = static_cast<const uint8_t*>([qsa_split_ml_buf_ contents]) + res.ml_off;
    res.ml_bytes = kSlotMlBytes;
    return res;
}

MetalStreamContext::PrivateScratch MetalStreamContext::ensure_private_scratch(int slot, size_t min_bytes) {
    PrivateScratch out{};
    if (!device_ || slot < 0 || slot >= 4 || min_bytes == 0) return out;
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (!priv_scratch_buf_[slot] || priv_scratch_bytes_[slot] < min_bytes) {
        const size_t alloc_bytes = (min_bytes + 4095ULL) & ~4095ULL;
        @autoreleasepool {
            id<MTLBuffer> nb = [device_ newBufferWithLength:alloc_bytes
                                                    options:MTLResourceStorageModePrivate];
            if (!nb) return out;
            priv_scratch_buf_[slot] = nb;
            priv_scratch_bytes_[slot] = alloc_bytes;
        }
    }
    out.buf = priv_scratch_buf_[slot];
    // Synthetic non-overlapping hazard key far outside user VA space.
    out.hazard_key = reinterpret_cast<const void*>(
        0xE000000000000000ULL + (static_cast<uintptr_t>(slot) << 36));
    out.bytes = priv_scratch_bytes_[slot];
    return out;
}

id<MTLComputePipelineState> MetalStreamContext::pipeline(const char* name) {
    if (!device_ || !library_ || !name) return nil;
    if (__builtin_expect(prof_armed_ || prof_step_target_ >= 0, 0)) {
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
    if (!err_msg.empty()) {
        set_error(err_msg);
        std::fprintf(stderr, "[Qwen4Metal] %s\n", err_msg.c_str());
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
            if (__builtin_expect(trace_sync_ || collect_step_stats_, 0)) ++barriers_in_step_;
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
    const bool prof_now = is_prof_active_locked();
    if (__builtin_expect(mid_flush_threshold_ > 0 && batch_depth_ > 0 &&
                         dispatches_in_cmd_ >= mid_flush_threshold_ && !prof_now, 0)) {
        commit_active();
    }
    ++dispatches_in_cmd_;
    if (__builtin_expect(trace_sync_ || collect_step_stats_, 0)) {
        if (enc_count_in_step_ == 0) step_cpu_start_s_ = mono_sec();
        ++enc_count_in_step_;
    }
    se.enc = ensure_encoder_locked();
    barrier_for_serial_locked(se.enc);
    if (__builtin_expect(prof_now && se.enc != nil, 0)) {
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
        if (__builtin_expect(trace_sync_ || collect_step_stats_, 0)) ++barriers_in_step_;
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
    const bool prof_now = is_prof_active_locked();
    if (__builtin_expect(mid_flush_threshold_ > 0 && batch_depth_ > 0 &&
                         dispatches_in_cmd_ >= mid_flush_threshold_ && !prof_now, 0)) {
        commit_active();
    }
    ++dispatches_in_cmd_;
    if (__builtin_expect(trace_sync_ || collect_step_stats_, 0)) {
        if (enc_count_in_step_ == 0) step_cpu_start_s_ = mono_sec();
        ++enc_count_in_step_;
    }
    se.enc = ensure_encoder_locked();
    prepare_concurrent_locked(se.enc, reads, n_reads, writes, n_writes);
    if (__builtin_expect(prof_now && se.enc != nil, 0)) {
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
        const double dt_ms = (t0 > 0.0 && t1 >= t0) ? (t1 - t0) * 1000.0 : 0.0;
        const std::string tag = prof_tag_ ? std::string(prof_tag_) : std::string("untagged");
        const std::string key = tag + " | " + name;
        auto& e = prof_->by_kernel[key];
        e.gpu_ms += dt_ms;
        e.calls += 1;
        auto& te = prof_->by_tag[tag];
        te.gpu_ms += dt_ms;
        te.calls += 1;
    }
}

void MetalStreamContext::arm_prof_next_step() {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    if (!prof_) prof_ = std::make_unique<ProfStats>();
    prof_->by_kernel.clear();
    prof_->by_tag.clear();
    prof_armed_ = true;
}

void MetalStreamContext::get_last_step_stats(double& gpu_ms, double& cpu_enc_ms, double& wait_ms,
                                             uint64_t& dispatches, uint64_t& barriers, uint64_t& commits) const {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    gpu_ms = last_gpu_ms_;
    cpu_enc_ms = last_cpu_enc_ms_;
    wait_ms = last_wait_ms_;
    dispatches = last_dispatches_;
    barriers = last_barriers_;
    commits = last_commits_;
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
            if (__builtin_expect(trace_sync_ || collect_step_stats_, 0)) {
                ++commits_in_step_;
                if (!prof_) prof_ = std::make_unique<ProfStats>();
                prof_->step_cmds.push_back(active_cmd_);
            }
            last_committed_cmd_ = active_cmd_;
            active_cmd_ = nil;
        }
    }
}

bool MetalStreamContext::sync(std::string* err) {
    std::lock_guard<std::recursive_mutex> lk(stream_mu_);
    @autoreleasepool {
        const bool track = trace_sync_ || collect_step_stats_;
        const double t_pre_commit = track ? mono_sec() : 0.0;
        commit_active();
        double gpu_ms = 0.0;
        if (last_committed_cmd_) {
            [last_committed_cmd_ waitUntilCompleted];
            if (track) {
                if (prof_ && !prof_->step_cmds.empty()) {
                    double min_g0 = 1e30, max_g1 = 0.0;
                    for (id<MTLCommandBuffer> cb : prof_->step_cmds) {
                        const double g0 = [cb GPUStartTime];
                        const double g1 = [cb GPUEndTime];
                        if (g0 > 0.0 && g1 >= g0) {
                            if (g0 < min_g0) min_g0 = g0;
                            if (g1 > max_g1) max_g1 = g1;
                        }
                    }
                    if (max_g1 >= min_g0 && min_g0 < 1e29) gpu_ms = (max_g1 - min_g0) * 1000.0;
                    prof_->step_cmds.clear();
                } else {
                    const double g0 = [last_committed_cmd_ GPUStartTime];
                    const double g1 = [last_committed_cmd_ GPUEndTime];
                    if (g0 > 0.0 && g1 >= g0) gpu_ms = (g1 - g0) * 1000.0;
                }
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
        if (__builtin_expect(track, 0) && enc_count_in_step_ > 0) {
            const double t_done = mono_sec();
            const double cpu_enc_ms = (t_pre_commit - step_cpu_start_s_) * 1000.0;
            const double wait_ms = (t_done - t_pre_commit) * 1000.0;
            last_gpu_ms_ = gpu_ms;
            last_cpu_enc_ms_ = cpu_enc_ms;
            last_wait_ms_ = wait_ms;
            last_dispatches_ = enc_count_in_step_;
            last_barriers_ = barriers_in_step_;
            last_commits_ = commits_in_step_;
            if (trace_sync_) {
                std::fprintf(stderr,
                             "[METAL-TRACE step=%d] encs=%llu barriers=%llu commits=%llu cpu_enc=%.2fms wait=%.2fms gpu=%.2fms total=%.2fms\n",
                             sync_count_, static_cast<unsigned long long>(enc_count_in_step_),
                             static_cast<unsigned long long>(barriers_in_step_),
                             static_cast<unsigned long long>(commits_in_step_),
                             cpu_enc_ms, wait_ms, gpu_ms, cpu_enc_ms + wait_ms);
            }
            enc_count_in_step_ = 0;
            barriers_in_step_ = 0;
            commits_in_step_ = 0;
        }
        if (__builtin_expect(is_prof_active_locked() && prof_ && !prof_->by_kernel.empty(), 0)) {
            std::vector<std::pair<std::string, ProfStats::Entry>> tags(prof_->by_tag.begin(), prof_->by_tag.end());
            std::sort(tags.begin(), tags.end(), [](const auto& a, const auto& b) { return a.second.gpu_ms > b.second.gpu_ms; });
            double tot = 0.0;
            for (const auto& r : tags) tot += r.second.gpu_ms;
            std::fprintf(stderr, "\n=== [METAL-NODE-PROF step=%d] sum_gpu=%.2f ms ===\n", sync_count_, tot);
            for (const auto& r : tags) {
                std::fprintf(stderr, "  [NODE] %-26s : %7.2f ms (%5.1f%%)  calls=%4llu  avg=%6.1f us\n",
                             r.first.c_str(), r.second.gpu_ms, tot > 0 ? 100.0 * r.second.gpu_ms / tot : 0.0,
                             static_cast<unsigned long long>(r.second.calls),
                             r.second.calls ? r.second.gpu_ms * 1000.0 / r.second.calls : 0.0);
            }
            std::vector<std::pair<std::string, ProfStats::Entry>> rows(prof_->by_kernel.begin(), prof_->by_kernel.end());
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.gpu_ms > b.second.gpu_ms; });
            std::fprintf(stderr, "--- [METAL-KERNEL-DETAIL step=%d] ---\n", sync_count_);
            for (const auto& r : rows) {
                std::fprintf(stderr, "  %-58s : %7.2f ms (%5.1f%%)  calls=%4llu  avg=%6.1f us\n",
                             r.first.c_str(), r.second.gpu_ms, tot > 0 ? 100.0 * r.second.gpu_ms / tot : 0.0,
                             static_cast<unsigned long long>(r.second.calls),
                             r.second.calls ? r.second.gpu_ms * 1000.0 / r.second.calls : 0.0);
            }
            prof_->by_kernel.clear();
            prof_->by_tag.clear();
            prof_armed_ = false;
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
// MetalRegistry
// =============================================================================
struct MetalRegistry::Impl {
    struct Entry {
        uintptr_t base = 0;
        uintptr_t end = 0;
        __unsafe_unretained id<MTLBuffer> buf = nil;
    };
    mutable std::shared_mutex mu;
    std::vector<Entry> sorted;
    std::unordered_map<uintptr_t, id<MTLBuffer>> owned;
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
            std::fprintf(stderr, "[Qwen4Metal] %s\n", init_error_.c_str());
            return;
        }
        std::string lib_path = find_metallib_path();
        if (lib_path.empty()) {
            init_error_ = "qwen4.metallib not found";
            std::fprintf(stderr, "[Qwen4Metal] %s\n", init_error_.c_str());
        } else {
            NSError* ns_err = nil;
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]];
            library_ = [device_ newLibraryWithURL:url error:&ns_err];
            if (!library_) {
                init_error_ = ns_err ? std::string([[ns_err localizedDescription] UTF8String])
                                     : ("Failed to load metallib: " + lib_path);
                std::fprintf(stderr, "[Qwen4Metal] %s\n", init_error_.c_str());
            }
        }
        default_stream_ = std::make_unique<MetalStreamContext>(device_, library_);
    }
}

MetalRegistry::~MetalRegistry() {
    default_stream_.reset();
    std::unique_lock<std::shared_mutex> lk(impl_->mu);
    impl_->sorted.clear();
    impl_->owned.clear();
}

void* MetalRegistry::alloc_shared(size_t bytes) {
    if (!device_) return nullptr;
    @autoreleasepool {
        const size_t alloc_len = align_metal_len(bytes);
        if (alloc_len > static_cast<size_t>([device_ maxBufferLength])) {
            std::fprintf(stderr, "[Qwen4Metal] Allocation %zu B exceeds maxBufferLength %llu B\n",
                         alloc_len, static_cast<unsigned long long>([device_ maxBufferLength]));
            return nullptr;
        }
        id<MTLBuffer> buf = [device_ newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!buf) {
            std::fprintf(stderr, "[Qwen4Metal] newBufferWithLength(%zu) failed\n", alloc_len);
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
            (void)default_stream_->sync(nullptr);
        }
        const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
        std::unique_lock<std::shared_mutex> lk(impl_->mu);
        auto it = std::lower_bound(impl_->sorted.begin(), impl_->sorted.end(), base,
                                   [](const Impl::Entry& a, uintptr_t b) { return a.base < b; });
        if (it != impl_->sorted.end() && it->base == base) {
            impl_->sorted.erase(it);
        }
        impl_->owned.erase(base);
    }
}

bool MetalRegistry::register_no_copy(void* page_aligned_ptr, size_t bytes) {
    if (!device_ || !page_aligned_ptr || bytes == 0) return false;
    @autoreleasepool {
        id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:page_aligned_ptr
                                                       length:bytes
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
        if (!buf) return false;
        const uintptr_t base = reinterpret_cast<uintptr_t>(page_aligned_ptr);
        const uintptr_t end = base + bytes;
        std::unique_lock<std::shared_mutex> lk(impl_->mu);
        impl_->owned.emplace(base, buf);
        Impl::Entry e{base, end, buf};
        auto it = std::lower_bound(impl_->sorted.begin(), impl_->sorted.end(), base,
                                   [](const Impl::Entry& a, uintptr_t b) { return a.base < b; });
        impl_->sorted.insert(it, e);
        return true;
    }
}

void MetalRegistry::unregister_no_copy(void* page_aligned_ptr) {
    free_shared(page_aligned_ptr);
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
// C++ wrapper functions
// =============================================================================
void* metal_alloc_shared(size_t bytes) { return MetalRegistry::instance().alloc_shared(bytes); }
void metal_free_shared(void* ptr) { MetalRegistry::instance().free_shared(ptr); }
bool metal_register_no_copy(void* p, size_t bytes) { return MetalRegistry::instance().register_no_copy(p, bytes); }
void metal_unregister_no_copy(void* p) { MetalRegistry::instance().unregister_no_copy(p); }
bool metal_sync(std::string* err) {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->sync(err) : false;
}
void metal_begin_step_batch() {
    if (auto* s = MetalRegistry::instance().default_stream()) s->begin_step_batch();
}
void metal_end_step_batch() {
    if (auto* s = MetalRegistry::instance().default_stream()) s->end_step_batch();
}
bool metal_copy_d2d_async(void* dst, const void* src, size_t bytes, std::string* err) {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->copy_d2d_async(dst, src, bytes, err) : false;
}
bool metal_copy_h2d_async(void* dst, const void* src, size_t bytes, std::string* err) {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->copy_h2d_async(dst, src, bytes, err) : false;
}
bool metal_copy_d2h_async(void* dst, const void* src, size_t bytes, std::string* err) {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->copy_d2h_async(dst, src, bytes, err) : false;
}
bool metal_memset_async(void* dst, int value, size_t bytes, std::string* err) {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->memset_async(dst, value, bytes, err) : false;
}
bool metal_query_memory(size_t& free_bytes, size_t& total_bytes) {
    return MetalRegistry::instance().query_memory(free_bytes, total_bytes);
}
std::string metal_device_name() { return MetalRegistry::instance().device_name(); }
std::string metal_init_error() { return MetalRegistry::instance().init_error(); }

void metal_prof_set_tag(const char* tag) {
    if (auto* s = MetalRegistry::instance().default_stream()) s->set_prof_tag(tag);
}
void metal_prof_arm_next_step() {
    if (auto* s = MetalRegistry::instance().default_stream()) s->arm_prof_next_step();
}
bool metal_prof_is_armed() {
    auto* s = MetalRegistry::instance().default_stream();
    return s ? s->is_prof_active() : false;
}
void metal_set_collect_step_stats(bool enable) {
    if (auto* s = MetalRegistry::instance().default_stream()) s->set_collect_step_stats(enable);
}
void metal_get_last_step_stats(double& gpu_ms, double& cpu_enc_ms, double& wait_ms,
                               uint64_t& dispatches, uint64_t& barriers, uint64_t& commits) {
    if (auto* s = MetalRegistry::instance().default_stream()) {
        s->get_last_step_stats(gpu_ms, cpu_enc_ms, wait_ms, dispatches, barriers, commits);
    } else {
        gpu_ms = cpu_enc_ms = wait_ms = 0.0;
        dispatches = barriers = commits = 0;
    }
}

}  // namespace qwen4
