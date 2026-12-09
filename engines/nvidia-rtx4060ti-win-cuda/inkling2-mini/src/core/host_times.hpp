#pragma once

// Host-side time of a prefill (time that is not GPU kernel time): counters of the scheduler thread and of the
// runner calls, their JSON form for /api/status (`sched.host`), and the idle-wait rule of the scheduler loop.
// Header only, no CUDA: tests/test_host_path.cpp covers it.

#include "cache/prefix_cache.hpp"
#include "core/turn_fast.hpp"

#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>

namespace ink4060 {

// Adds the wall time of its scope, in ms, to a counter.
struct ScopedMs {
    explicit ScopedMs(double& acc) : acc_(acc), t0_(std::chrono::steady_clock::now()) {}
    ~ScopedMs() { acc_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count(); }
    ScopedMs(const ScopedMs&) = delete;
    ScopedMs& operator=(const ScopedMs&) = delete;
    double& acc_;
    std::chrono::steady_clock::time_point t0_;
};

// Scheduler thread, sums in ms. `run_ms` is the runner call of the prefill steps (GPU work + its host part);
// the other fields are host work around it. All of them except pump_ms are inside sched.prefill_ms_sum.
struct SchedHostTimes {
    double prepare_ms = 0.0;          // prefill_prepare (image encode, chunk choice, drafter block check)
    double run_ms = 0.0;              // ModelRunner prefill call (single or pair), with the tap ingest
    double tap_ms = 0.0;              //   part: the drafter tap callbacks (enqueue of the ingest kernels)
    double commit_ms = 0.0;           // prefill_commit, all of it
    double ckpt_ms = 0.0;             //   part: PrefixCache::insert_checkpoint
    double dspark_ckpt_ms = 0.0;      //   part: drafter checkpoint save (protection set + SSD write)
    double pump_ms = 0.0;             // PrefixCache::persist_pump calls of the loop (outside the steps)
    uint64_t prefill_calls = 0;       // runner calls (a pair is one call)
    uint64_t ckpt_inserts = 0;
    uint64_t dspark_ckpt_saves = 0;
    uint64_t taps = 0;
    double admit_dspark_ms = 0.0;     // admission: drafter checkpoint restore (part of sched.admit_ms_sum)
    uint64_t admit_dspark_restores = 0;
};

// Runner calls, sums in ns. enqueue = from the start of the call to the last launch (host time; the GPU runs
// beside it), sync = the wait for the GPU after it.
struct RunnerHostTimes {
    uint64_t embed_calls = 0;         // lookup_embed_to_device of 2 rows or more (prefill chunks, verify blocks)
    uint64_t embed_rows = 0;
    uint64_t embed_ns = 0;            //   host copy of the embedding rows + the upload call
    uint64_t pair_calls = 0;          // batched pair prefill calls
    uint64_t pair_enqueue_ns = 0;
    uint64_t pair_sync_ns = 0;
    uint64_t single_calls = 0;        // prefill_with_taps calls
    uint64_t single_enqueue_ns = 0;
    uint64_t single_sync_ns = 0;
};

// `turn`: counters of the INK4060_TURN_FAST drafter paths (nullptr: not in the output).
inline std::string host_times_json(const SchedHostTimes& s, const RunnerHostTimes& r, const PrefixCacheHostStats& c,
                                   const DSparkTurnStats* turn = nullptr) {
    const auto ms = [](uint64_t ns) { return static_cast<double>(ns) / 1.0e6; };
    std::ostringstream o;
    o << "{\"prepare_ms_sum\":" << s.prepare_ms
      << ",\"run_ms_sum\":" << s.run_ms
      << ",\"tap_ms_sum\":" << s.tap_ms
      << ",\"commit_ms_sum\":" << s.commit_ms
      << ",\"ckpt_ms_sum\":" << s.ckpt_ms
      << ",\"dspark_ckpt_ms_sum\":" << s.dspark_ckpt_ms
      << ",\"pump_ms_sum\":" << s.pump_ms
      << ",\"prefill_calls\":" << s.prefill_calls
      << ",\"ckpt_inserts\":" << s.ckpt_inserts
      << ",\"dspark_ckpt_saves\":" << s.dspark_ckpt_saves
      << ",\"taps\":" << s.taps
      << ",\"admit_dspark_ms_sum\":" << s.admit_dspark_ms
      << ",\"admit_dspark_restores\":" << s.admit_dspark_restores
      << ",\"embed_calls\":" << r.embed_calls
      << ",\"embed_rows\":" << r.embed_rows
      << ",\"embed_ms_sum\":" << ms(r.embed_ns)
      << ",\"pair_calls\":" << r.pair_calls
      << ",\"pair_enqueue_ms_sum\":" << ms(r.pair_enqueue_ns)
      << ",\"pair_sync_ms_sum\":" << ms(r.pair_sync_ns)
      << ",\"single_calls\":" << r.single_calls
      << ",\"single_enqueue_ms_sum\":" << ms(r.single_enqueue_ns)
      << ",\"single_sync_ms_sum\":" << ms(r.single_sync_ns)
      << ",\"evict_calls\":" << c.evict_calls
      << ",\"evict_ms_sum\":" << ms(c.evict_ns)
      << ",\"ram_evict_calls\":" << c.ram_evict_calls
      << ",\"ram_evict_ms_sum\":" << ms(c.ram_evict_ns)
      << ",\"insert_calls\":" << c.insert_calls
      << ",\"insert_ms_sum\":" << ms(c.insert_ns)
      << ",\"insert_ssd_ms_sum\":" << ms(c.insert_ssd_ns)
      << ",\"insert_d2h_ms_sum\":" << ms(c.insert_d2h_ns)
      << ",\"block_allocs\":" << c.block_allocs
      << ",\"block_frees\":" << c.block_frees
      << ",\"block_recycles\":" << c.block_recycles
      << ",\"copy_syncs\":" << c.copy_syncs
      << ",\"lru_scans\":" << c.lru_scans
      << ",\"persist_jobs\":" << c.persist_jobs
      << ",\"persist_done\":" << c.persist_done
      << ",\"persist_failed\":" << c.persist_failed
      << ",\"persist_blocks\":" << c.persist_blocks
      << ",\"persist_sync\":" << c.persist_sync
      << ",\"persist_drains\":" << c.persist_drains
      << ",\"persist_orphan_ckpts\":" << c.persist_orphan_ckpts
      << ",\"persist_pump_ms_sum\":" << ms(c.persist_pump_ns)
      << ",\"persist_wait_ms_sum\":" << ms(c.persist_wait_ns)
      << ",\"persist_stage_allocs\":" << c.persist_stage_allocs
      << ",\"persist_stage_keeps\":" << c.persist_stage_keeps
      << ",\"persist_pending\":" << c.persist_pending;
    if (turn) o << ",\"turn_fast\":" << turn_stats_json(*turn);
    o << "}";
    return o.str();
}

// What the scheduler loop waits for at the top of an iteration (at most 50 ms each time).
enum class SchedIdleWait {
    kNone,     // work to do: no wait
    kRestore,  // only a cache restore runs: wait for its I/O thread (or the end of the server)
    kPersist,  // nothing to run and a deferred SSD write is pending: wait for its writer thread or a new request
    kQueue,    // nothing to run: wait for a new request
};

inline SchedIdleWait sched_idle_wait(bool active_empty, bool restoring, bool paused_empty, bool pending_empty,
                                     bool persist_busy) {
    if (!active_empty) return SchedIdleWait::kNone;
    if (restoring) return SchedIdleWait::kRestore;
    if (!paused_empty || !pending_empty) return SchedIdleWait::kNone;
    return persist_busy ? SchedIdleWait::kPersist : SchedIdleWait::kQueue;
}

// The end condition of that wait. `wake` is the flag that the restore I/O thread and the SSD writer thread set.
inline bool sched_idle_wake(SchedIdleWait w, bool running, bool wake, bool pending_empty) {
    if (!running) return true;
    switch (w) {
        case SchedIdleWait::kRestore: return wake;
        case SchedIdleWait::kPersist: return wake || !pending_empty;
        case SchedIdleWait::kQueue: return !pending_empty;
        case SchedIdleWait::kNone: break;
    }
    return true;
}

// The pump call of the cache writes is limited (INK4060_CKPT_PUMP_BUFS) when the next model work is a decode
// round: streams are active and none of them is in its prefill.
inline bool sched_pump_limited(size_t active, size_t prefilling) {
    return active > 0 && prefilling == 0;
}

}  // namespace ink4060
