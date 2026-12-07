#pragma once
// GPU clock warm-up at request admission (INK4060_ADMIT_WARMUP, scheduler level, no model data touched).
//
// After about 0.5..2 s without work the GPU lowers its SM clock (2.80 GHz -> 0.21 GHz). The first work after that
// runs slowly until the clock is back: about 365 ms of ramp, about 180 ms of lost GPU time. A request that comes
// in on an idle server has host work first (read the body, tokenise, read a prefix from the SSD cache). GpuWarmup
// uses that time: a small thread launches a short spin kernel again and again on its own stream, so that the clock
// ramps before the first model kernel.
//
// Rules:
//   - kick() never waits. It starts the loop only when no model work runs (between work_end() and work_begin())
//     and the GPU has been idle for at least min_idle_ms. A kick while the loop runs moves its end to now + hold_ms.
//   - work_begin() never waits. The loop launches nothing more after it; at most one spin kernel (spin_us at full
//     clock, one block by default) can still run beside the first model kernels.
//   - The spin kernel reads the clock registers only. It reads and writes no memory, so model output cannot change.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace ink4060 {

class GpuWarmup {
public:
    struct Options {
        bool enabled = true;
        int min_idle_ms = 250;   // no warm-up when the GPU worked less than this time ago (the clock is still up)
        int hold_ms = 1000;      // the loop ends this time after the last kick (the ramp needs about 365 ms)
        int spin_us = 400;       // run time of one spin kernel (GPU wall clock)
        int gap_us = 100;        // host wait between the end of one spin kernel and the next launch
        int blocks = 1;          // grid of the spin kernel
        int threads = 32;
    };

    // enabled from the environment: INK4060_ADMIT_WARMUP=0 turns it off (default on).
    static bool env_enabled();

    GpuWarmup() = default;
    ~GpuWarmup();
    GpuWarmup(const GpuWarmup&) = delete;
    GpuWarmup& operator=(const GpuWarmup&) = delete;

    // Creates the stream, runs the spin kernel one time (so that a later first launch has no load cost) and
    // starts the thread. With enabled == false it does nothing and returns true. Call one time.
    bool start(const Options& opt, std::string* err = nullptr);
    void stop();   // ends the thread (waits for it)

    bool kick();        // true when a warm-up started or its end moved
    void work_begin();  // model work starts now
    void work_end();    // no model work is left (call it each time the scheduler is idle)

    bool enabled() const { return started_; }
    bool running() const { return running_.load(); }
    uint64_t starts() const { return starts_.load(); }            // warm-ups started
    uint64_t kernels() const { return kernels_.load(); }          // spin kernels launched
    uint64_t skipped_busy() const { return skipped_busy_.load(); }  // kicks refused: model work ran
    uint64_t skipped_warm() const { return skipped_warm_.load(); }  // kicks refused: idle time below min_idle_ms

private:
    void thread_main();
    static int64_t now_ns();

    Options opt_{};
    bool started_ = false;
    void* stream_ = nullptr;   // cudaStream_t
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;                       // under mu_
    bool wanted_ = false;                     // under mu_: the thread has a warm-up to run
    std::atomic<bool> busy_{false};           // model work runs
    std::atomic<bool> running_{false};        // the loop runs
    std::atomic<int64_t> idle_since_ns_{0};   // end of the last model work or of the last warm-up
    std::atomic<int64_t> deadline_ns_{0};     // end of the running warm-up
    std::atomic<uint64_t> starts_{0}, kernels_{0}, skipped_busy_{0}, skipped_warm_{0};
};

}  // namespace ink4060
