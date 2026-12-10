#pragma once

// Host work at the start of a turn (cache hit admission, checkpoint saves before the tail chunk): the switch
// INK4060_TURN_FAST, the counters of its paths and the one-job writer thread of the drafter checkpoint file.
// Header only, no CUDA: tests/test_turn_fast.cu covers it.
//
// The paths change host time only. Each one stores and restores the same bytes as its off value, so the output
// tokens do not change.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace ink4060 {

// Bits of INK4060_TURN_FAST (default 7: bits 1, 2, 4; 0 = the paths of before).
constexpr int kTurnFastStageKeep = 1;    // prefix cache: the stage buffers of the deferred SSD write stay allocated
constexpr int kTurnFastSaveStage = 2;    // drafter checkpoint save: device -> one pinned stage buffer, one sync
constexpr int kTurnFastUploadStage = 4;  // drafter checkpoint restore: host -> pinned stage buffer -> device
// Drafter checkpoint file written by a writer thread. Off by default: the budget eviction of the SSD store that
// the file write can cause then runs at a time that the scheduler thread does not control (docs/PERF_SWITCHES.md).
constexpr int kTurnFastSsdAsync = 8;
constexpr int kTurnFastAll = 15;
constexpr int kTurnFastDefault = kTurnFastStageKeep | kTurnFastSaveStage | kTurnFastUploadStage;

// Switch text -> mask. No text, or a text that is not a number of 0..15: the default.
inline int parse_turn_fast(const char* s) {
    if (!s || !*s) return kTurnFastDefault;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > kTurnFastAll) return kTurnFastDefault;   // not a mask: default
    return static_cast<int>(v);
}

// Mask in force: 0 when the master switch text (INK4060_REFERENCE_KERNELS) is a number other than 0.
inline int turn_fast_in_force(const char* text, const char* reference_text) {
    if (reference_text && std::atoi(reference_text) != 0) return 0;
    return parse_turn_fast(text);
}

// Test hook (tests/test_turn_fast.cu, tests/test_drafter_mini.cu): a mask for turn_fast_env() in place of the
// environment. A negative value = the environment; else the low 4 bits are the mask (the master switch does not
// change a mask given here).
inline std::atomic<int>& turn_fast_override_value() {
    static std::atomic<int> v{-1};
    return v;
}
inline void set_turn_fast_override(int mask) { turn_fast_override_value().store(mask, std::memory_order_relaxed); }

// The mask of the process (the environment is read one time).
inline int turn_fast_env() {
    static const int v = turn_fast_in_force(std::getenv("INK4060_TURN_FAST"), std::getenv("INK4060_REFERENCE_KERNELS"));
    const int ov = turn_fast_override_value().load(std::memory_order_relaxed);
    return ov < 0 ? v : (ov & kTurnFastAll);
}

// Counters of the drafter checkpoint paths (DSparkDrafter::turn_stats).
struct DSparkTurnStats {
    uint64_t save_stage = 0;        // checkpoint saves through the pinned stage buffer
    uint64_t save_plain = 0;        //   ... with the copies of before (pageable memory)
    uint64_t upload_stage = 0;      // checkpoint restores through the pinned stage buffer
    uint64_t upload_plain = 0;      //   ... with the copies of before
    uint64_t ssd_async = 0;         // checkpoint files given to the writer thread
    uint64_t ssd_sync = 0;          //   ... written by the caller
    uint64_t ssd_async_failed = 0;  // writer thread: file writes that failed
    uint64_t ssd_waits = 0;         // calls that had to wait for the writer thread
    uint64_t stage_allocs = 0;      // allocations of the pinned stage buffer
    uint64_t stage_bytes = 0;       // its size now
};

inline std::string turn_stats_json(const DSparkTurnStats& t) {
    std::ostringstream o;
    o << "{\"mask\":" << turn_fast_env()
      << ",\"dspark_save_stage\":" << t.save_stage
      << ",\"dspark_save_plain\":" << t.save_plain
      << ",\"dspark_upload_stage\":" << t.upload_stage
      << ",\"dspark_upload_plain\":" << t.upload_plain
      << ",\"dspark_ssd_async\":" << t.ssd_async
      << ",\"dspark_ssd_sync\":" << t.ssd_sync
      << ",\"dspark_ssd_async_failed\":" << t.ssd_async_failed
      << ",\"dspark_ssd_waits\":" << t.ssd_waits
      << ",\"dspark_stage_allocs\":" << t.stage_allocs
      << ",\"dspark_stage_bytes\":" << t.stage_bytes << "}";
    return o.str();
}

// One writer thread that has at most one job in work. submit() first waits for the job before it, so the jobs
// run in the order of the calls and a caller can keep the data of its job alive until the next submit(), drain()
// or stop(). The thread starts at the first job.
class SingleSlotWriter {
public:
    SingleSlotWriter() = default;
    SingleSlotWriter(const SingleSlotWriter&) = delete;
    SingleSlotWriter& operator=(const SingleSlotWriter&) = delete;
    ~SingleSlotWriter() { stop(); }

    // Gives `job` to the writer thread. false: the thread could not start (the caller then runs the job itself).
    bool submit(std::function<void()> job) {
        std::unique_lock<std::mutex> lk(mu_);
        wait_idle_locked(lk);
        if (!thread_.joinable()) {
            try {
                thread_ = std::thread(&SingleSlotWriter::main, this);
            } catch (...) {
                return false;
            }
        }
        job_ = std::move(job);
        busy_ = true;
        ++submitted_;
        cv_writer_.notify_all();
        return true;
    }

    // Returns when no job is in work.
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        wait_idle_locked(lk);
    }

    // drain(), then the end of the thread. A later submit() starts a new thread.
    void stop() {
        {
            std::unique_lock<std::mutex> lk(mu_);
            wait_idle_locked(lk);
            stop_ = true;
        }
        cv_writer_.notify_all();
        if (thread_.joinable()) thread_.join();
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = false;
    }

    bool busy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return busy_;
    }
    uint64_t submitted() const {
        std::lock_guard<std::mutex> lk(mu_);
        return submitted_;
    }
    // Calls of submit(), drain() or stop() that found a job in work.
    uint64_t waits() const {
        std::lock_guard<std::mutex> lk(mu_);
        return waits_;
    }
    // Jobs that ended with an exception (the thread continues with the next job).
    uint64_t failed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return failed_;
    }

private:
    void wait_idle_locked(std::unique_lock<std::mutex>& lk) {
        if (!busy_) return;
        ++waits_;
        cv_owner_.wait(lk, [this]() { return !busy_; });
    }

    void main() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_writer_.wait(lk, [this]() { return stop_ || busy_; });
                if (!busy_) return;
                job = std::move(job_);
                job_ = nullptr;
            }
            bool threw = false;
            try {
                job();
            } catch (...) {
                threw = true;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
                if (threw) ++failed_;
            }
            cv_owner_.notify_all();
        }
    }

    mutable std::mutex mu_;
    std::condition_variable cv_writer_;
    std::condition_variable cv_owner_;
    std::function<void()> job_;
    std::thread thread_;
    bool busy_ = false;
    bool stop_ = false;
    uint64_t submitted_ = 0;
    uint64_t waits_ = 0;
    uint64_t failed_ = 0;
};

}  // namespace ink4060
