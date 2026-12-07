#include "engine/gpu_warmup.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>

namespace ink4060 {

namespace {

__device__ __forceinline__ unsigned long long warmup_globaltimer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Spins for dur_ns of GPU wall time. max_cycles limits the run on a device whose global timer does not move
// (about 3 times dur_ns at 2.8 GHz). No memory access.
__global__ void admit_warmup_spin_kernel(unsigned long long dur_ns, long long max_cycles) {
    const unsigned long long t0 = warmup_globaltimer_ns();
    const long long c0 = clock64();
    while (warmup_globaltimer_ns() - t0 < dur_ns && clock64() - c0 < max_cycles) {
    }
}

}  // namespace

int64_t GpuWarmup::now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool GpuWarmup::env_enabled() {
    const char* e = std::getenv("INK4060_ADMIT_WARMUP");
    return !(e && std::string(e) == "0");
}

GpuWarmup::~GpuWarmup() { stop(); }

bool GpuWarmup::start(const Options& opt, std::string* err) {
    if (started_) return true;
    opt_ = opt;
    if (!opt_.enabled) return true;
    cudaStream_t st = nullptr;
    cudaError_t ce = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    if (ce == cudaSuccess) {
        admit_warmup_spin_kernel<<<opt_.blocks, opt_.threads, 0, st>>>(1000ULL, 3000LL);
        ce = cudaGetLastError();
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(st);
    }
    if (ce != cudaSuccess) {
        if (err) *err = std::string("GpuWarmup: ") + cudaGetErrorString(ce);
        if (st) cudaStreamDestroy(st);
        return false;
    }
    stream_ = st;
    idle_since_ns_.store(now_ns());
    started_ = true;
    thread_ = std::thread([this]() { thread_main(); });
    return true;
}

void GpuWarmup::stop() {
    if (!started_) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    stream_ = nullptr;
    started_ = false;
}

bool GpuWarmup::kick() {
    if (!started_) return false;
    if (busy_.load()) {
        skipped_busy_.fetch_add(1);
        return false;
    }
    const int64_t now = now_ns();
    const int64_t hold = static_cast<int64_t>(opt_.hold_ms) * 1000000LL;
    if (running_.load()) {
        deadline_ns_.store(now + hold);
        return true;
    }
    if (now - idle_since_ns_.load() < static_cast<int64_t>(opt_.min_idle_ms) * 1000000LL) {
        skipped_warm_.fetch_add(1);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (quit_) return false;
        deadline_ns_.store(now + hold);
        if (!wanted_ && !running_.load()) starts_.fetch_add(1);
        wanted_ = true;
    }
    cv_.notify_one();
    return true;
}

void GpuWarmup::work_begin() {
    busy_.store(true);
}

void GpuWarmup::work_end() {
    if (busy_.load()) {
        idle_since_ns_.store(now_ns());
        busy_.store(false);
    }
}

void GpuWarmup::thread_main() {
    const cudaStream_t st = static_cast<cudaStream_t>(stream_);
    const unsigned long long dur_ns = static_cast<unsigned long long>(opt_.spin_us) * 1000ULL;
    const long long max_cycles = static_cast<long long>(opt_.spin_us) * 2800LL * 3LL;   // 3 x dur_ns at 2.8 GHz
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return quit_ || wanted_; });
            if (quit_) return;
            wanted_ = false;
            running_.store(true);
        }
        while (!busy_.load() && now_ns() < deadline_ns_.load()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (quit_) break;
            }
            admit_warmup_spin_kernel<<<opt_.blocks, opt_.threads, 0, st>>>(dur_ns, max_cycles);
            kernels_.fetch_add(1);
            // cudaStreamQuery also makes the driver send the launch at once (WDDM collects launches).
            while (cudaStreamQuery(st) == cudaErrorNotReady) std::this_thread::yield();
            const int64_t next = now_ns() + static_cast<int64_t>(opt_.gap_us) * 1000LL;
            while (!busy_.load() && now_ns() < next) std::this_thread::yield();
        }
        (void)cudaGetLastError();
        if (!busy_.load()) idle_since_ns_.store(now_ns());
        running_.store(false);
    }
}

}  // namespace ink4060
