// Scheduler for N resident streams (N from the configuration, 1..kMaxStreams). One thread runs step() in a loop;
// HTTP threads only call submit() and set the cancel flag of their request. The rules (docs/SERVER.md, section 2):
//
//   1. Intake: new requests join the tail of the queue (FIFO). A request whose reservation is larger than the
//      whole pool, or that finds the queue full, is refused at submit().
//   2. Cancel: a request with its cancel flag set leaves at the start of the next step (queued or active); its
//      slot and its KV reservation are freed in the same step.
//   3. Admission: while a slot is free, the head of the queue asks the pool for prompt + max_tokens tokens. If
//      the pool cannot promise them, the head waits (and the queue behind it waits too: no overtaking). The
//      lowest free slot is used.
//   4. Prefill: at most `chunks_per_step` chunks of at most `chunk_tokens` tokens. Each chunk goes to the
//      prefilling stream that was admitted first. When no stream decodes, the loop runs steps back to back, so
//      chunks run without pause. With `first_burst` B > 0, a step runs one chunk only while a decoding stream
//      has fewer than B tokens, and the chunk loop of a step ends at the last chunk of a prompt.
//      Prefill node S1: with `chunk_tokens_idle` I > `chunk_tokens`, a chunk has at most I tokens while no stream
//      decodes (prefill_chunk_limit); such a chunk counts as ceil(n / chunk_tokens) chunks of `chunks_per_step`
//      and has at most the tokens of the chunks that the step has left (so I needs `chunks_per_step` >= 2).
//   5. Decode round: every stream that has its first token (and has not ended) gives one row; rows in slot
//      order. A stream whose prefill ended in this step joins this round. A stream that ends leaves at once.
//   5a. Prefix cache (`prefix_cache`, off by default): after the last prefill chunk of every request the engine
//      is asked for a checkpoint. When such a stream ends, its slot is parked: the engine state and the pool
//      promise stay. A later request with the same prompt takes the slot (Engine::rewind), gets its first token
//      at once and joins the next round. The first token is the stored one when the sampling rules are equal,
//      else Engine::first_token (drawn from the kept last logit row as a cold prefill draws it; worker A6), so
//      the key is the prompt alone for an engine that keeps the row. A parked slot is released (oldest first)
//      when a request needs a slot or pool tokens. When every slot is lost (lose()), queued requests end with an
//      error (review R7-N5).
//   6. Timers: each step adds its time to one of intake, cancel, admit, prefill, decode, emit; the rest of the
//      step is `other`; time waiting for work is `idle`. So the counters sum to the wall time of the loop.
#pragma once
#define MX_SCHED_HAS_PREFIX_EXTEND 1   // A4 hook: SchedConfig::prefix_extend, cache key = prompt + sampling rule

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/sampling.hpp"
#include "sched/engine.hpp"

namespace mx {

constexpr int kMaxStreams = 64;  // upper bound of the configuration value; the target uses 1..16

struct SchedConfig {
    int max_streams = 16;       // N: resident streams (slots)
    int chunk_tokens = 2048;    // C: largest prefill chunk
    int chunk_tokens_idle = 0;  // S1 hook (prefill node S1). I > C: largest prefill chunk while no stream decodes
                                // (the engine must take chunks of I tokens); 0: off, C in each state
    bool chunk_idle_busy = false;   // S1 hook. true: chunks of I tokens while streams decode too, when the step has
                                    // the chunks left (not in a step of the first burst, which has one chunk)
    int chunks_per_step = 1;    // P: prefill chunks between two decode rounds while streams decode
    int max_queue = 1024;       // queued requests (not admitted yet)
    int max_new_per_row = 1;    // tokens one row may give in a round (> 1 with speculative decode)
    int first_burst = 0;        // B > 0: while a decoding stream has fewer than B tokens, a round follows each
                                // chunk (its first text is not held back by P chunks); 0: off
    bool prefix_cache = false;  // true: a stream that ends keeps its slot (parked) when the engine made a
                                // checkpoint at the end of its prompt; a request with the same prompt takes the
                                // slot and needs no prefill when it gets a first token: the stored one (both
                                // greedy, or both sampled with the same parameters and seed; no penalties) or
                                // Engine::first_token (any rule; A6)
    bool prefix_extend = false; // A4 hook. true (needs prefix_cache): a request whose prompt STARTS with the prompt
                                // of a parked slot (and is longer) takes that slot, the engine rewinds it to its
                                // checkpoint, and only the new tokens are prefilled (a growing conversation).
                                // Default off: the chunk bounds of the prefill move, so the output is not proven
                                // bit-equal to a cold prefill.
    void validate() const;
};

// S1 hook (prefill node S1): most tokens of the next prefill chunk. `chunk` while a stream decodes (a round waits
// for the chunk); `idle_chunk` (when it is above `chunk`) while no stream decodes.
constexpr int prefill_chunk_limit(int chunk, int idle_chunk, bool any_decoding) { return !any_decoding && idle_chunk > chunk ? idle_chunk : chunk; }
// Chunks of `chunks_per_step` that a chunk of n tokens counts for: ceil(n / chunk), so the tokens of one step do
// not grow with the larger chunk.
constexpr int prefill_chunk_cost(int n, int chunk) { return n > chunk ? (n + chunk - 1) / chunk : 1; }

enum class FinishReason { Length, Stop, Cancelled, Error };
const char* finish_reason_name(FinishReason r);

struct StreamTimes {        // steady clock, nanoseconds since the scheduler start; 0 = not reached
    int64_t submit = 0, admit = 0, first_token = 0, finish = 0;
};

struct FinishInfo {
    FinishReason reason = FinishReason::Length;
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t cached_tokens = 0;     // prompt tokens taken from the prefix cache (0 or all of them)
    StreamTimes times;
    std::string error;
};

// One request. The callbacks run in the scheduler thread and must not block (they push bytes into an outbox).
struct StreamRequest {
    std::vector<int32_t> prompt;
    int max_tokens = 16;
    SamplingParams sp;
    std::function<bool(int32_t)> on_token;           // false: end the stream now (stop string, eos)
    std::function<void(const FinishInfo&)> on_finish;
    std::atomic<bool> cancel{false};
};

struct SchedCounters {
    int64_t steps = 0, rounds = 0, rows = 0, decode_tokens = 0, prefill_chunks = 0, prefill_tokens = 0;
    // S1 hook (prefill node S1): chunks above chunk_tokens and their tokens (part of the two counters above); chunks
    // that had more than chunk_tokens tokens left and got chunk_tokens because a stream decoded.
    int64_t prefill_idle_chunks = 0, prefill_idle_tokens = 0, prefill_busy_chunks = 0;
    int64_t submitted = 0, admitted = 0, refused = 0, finished_length = 0, finished_stop = 0, cancelled = 0,
            errors = 0;
    int64_t admit_waits = 0;      // steps in which the queue head waited for KV
    int64_t queue_peak = 0, active_peak = 0;
    // Prefix cache: streams parked at their end, requests that took a parked slot, their prompt tokens, parked
    // slots released for other requests.
    int64_t cache_parks = 0, cache_hits = 0, cache_hit_tokens = 0, cache_evictions = 0;
    int64_t slots_lost = 0;       // slots taken out of use after a throw of Engine::rewind (review R6-N1)
    int64_t rows_hist[kMaxStreams + 1] = {};  // decode rounds by row count
    // Phase timers, nanoseconds.
    int64_t ns_intake = 0, ns_cancel = 0, ns_admit = 0, ns_prefill = 0, ns_decode = 0, ns_emit = 0, ns_other = 0,
            ns_idle = 0;
    // Gauges at the end of the last step.
    int64_t queued = 0, prefilling = 0, decoding = 0, kv_free = 0, kv_total = 0, parked = 0;
};

class Scheduler {
public:
    Scheduler(SchedConfig cfg, Engine& engine, KvPool& pool);
    ~Scheduler();

    enum class Submit { Ok, QueueFull, TooLarge, BadRequest, Stopped };
    // Thread-safe. On refusal nothing is called back.
    Submit submit(std::shared_ptr<StreamRequest> r);

    // One step of the rules above. Returns false when there was nothing to do. Only one thread calls it.
    bool step();

    void start();  // runs step() in a thread; waits on a condition variable when idle
    void stop();   // ends the thread; active and queued requests finish as Cancelled

    SchedCounters counters() const;
    const SchedConfig& config() const { return cfg_; }
    int64_t now_ns() const;

private:
    struct Active {
        std::shared_ptr<StreamRequest> req;
        int slot = -1;
        int64_t prefilled = 0;   // prompt tokens written
        int64_t generated = 0;
        int32_t last = -1;
        bool decoding = false;
        bool checkpointed = false;   // the engine holds a checkpoint at the end of the prompt
        int32_t first = -1;          // first generated token (the token of the last prefill chunk)
        int64_t cached = 0;          // prompt tokens from the prefix cache
        uint64_t admit_seq = 0;
        StreamTimes times;
    };

    void finish(Active& a, FinishReason why, const std::string& err = {});
    bool deliver(Active& a, int32_t tok);  // false: the stream ended
    void publish();                        // copies the gauges into the shared counters
    void fail_active(const std::string& err);  // ends every active stream with an error (after a fault in a step)
    // Prefix cache: a free slot whose engine state and pool promise are kept for a request with the same prompt.
    struct Parked {
        bool valid = false;
        std::vector<int32_t> prompt;
        SamplingParams sp;             // A4 hook: the stored first token is valid for a request with the same rule
        int32_t first = -1;
        uint64_t seq = 0;
    };
    void evict(int slot);                  // releases a parked slot in the engine and in the pool
    void lose(int slot);                   // after a throw of Engine::rewind: the slot is never used again
    int oldest_parked() const;             // -1: none

    SchedConfig cfg_;
    Engine& engine_;
    KvPool& pool_;
    std::chrono::steady_clock::time_point t0_;

    // Shared with submit()/counters().
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<std::shared_ptr<StreamRequest>, int64_t>> inbox_;
    bool stopping_ = false;
    SchedCounters shared_;

    // Owned by the scheduler thread.
    std::deque<std::pair<std::shared_ptr<StreamRequest>, int64_t>> queue_;
    std::vector<Active> slots_;      // index = slot; req == nullptr when free
    std::vector<Parked> parked_;     // index = slot; valid only while the slot is free
    std::vector<char> lost_;         // index = slot; 1: the engine state of the slot is unknown (lose())
    uint64_t park_seq_ = 0;
    uint64_t seq_ = 0;
    SchedCounters c_;
    std::thread th_;
};

}  // namespace mx
