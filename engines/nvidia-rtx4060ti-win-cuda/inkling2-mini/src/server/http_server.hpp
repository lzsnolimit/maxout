#pragma once

#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "core/host_times.hpp"
#include "engine/dspark.hpp"
#include "engine/gpu_warmup.hpp"
#include "engine/model_runner.hpp"
#include "engine/vision.hpp"
#include "server/prefill_pairing.hpp"
#include "server/prefix_restore_runner.hpp"
#include "server/sched_policy.hpp"
#include "server/protocol_utils.hpp"
#include "server/request_log.hpp"
#include "server/stream_outbox.hpp"
#include "server/stream_socket.hpp"
#include "tokenizer/bpe_tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ink4060 {

// What the pool sizing saw and chose at start (printed as "[VRAM-CFG]" and shown in /api/status "vram_config").
// A value of -1 means "not readable on this system".
struct VramConfigReport {
    double physical_free_at_sizing_mib = -1.0;   // adapter-wide (NVML), after the weight load, before the pool
    double physical_total_mib = -1.0;
    double budget_free_at_sizing_mib = 0.0;      // cudaMemGetInfo of this process (WDDM: OS budget - own usage)
    double reserved_mib = 0.0;                   // local slots + scratch estimate + DSpark estimate + headroom
    size_t headroom_flag_mib = 0;                // --vram-headroom-mib as given (512 = default)
    size_t headroom_mib = 0;                     // headroom in force (the default 512 means 215)
    bool moe_pf_batch = false;                   // INK4060_MOE_PF_BATCH in force for the sizing
    double moe_pf_batch_scratch_mib = 0.0;       // scratch that the pair prefill adds (0 when off)
    int pool_tokens = 0;
    double pool_kv_mib = 0.0;
    double scratch_mib = 0.0;                    // ModelRunner scratch as allocated
};

// Memory of the GPU as the system sees it now. has_physical: NVML (all processes of the adapter). has_process:
// DXGI QueryVideoMemoryInfo of this process on the NVIDIA adapter (dedicated = VRAM, shared = system memory that
// the GPU can address: pinned host buffers by design, and VRAM that WDDM demoted).
struct GpuMemoryView {
    bool has_physical = false;
    double physical_total_mib = -1.0, physical_used_mib = -1.0, physical_free_mib = -1.0;
    bool has_process = false;
    double process_dedicated_mib = -1.0, process_dedicated_budget_mib = -1.0;
    double process_shared_mib = -1.0, process_shared_budget_mib = -1.0;
};
GpuMemoryView query_gpu_memory_view();

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 18088;
    std::string model_id = "ink4060-inkling-2-mini";
    std::string default_reasoning_effort = "none";
    bool default_use_dspark = true;
    int prefill_chunk_tokens = 1024;
    int max_total_context_tokens = 0;  // 0 => auto-derived from DynamicKvPool capacity (ZERO fixed --parallel cap!)
    int max_active_requests = 4;       // default 4 for 4-way joint speculative batching (~115 tok/s)

    // Personal self-hosted settings & UI metadata
    bool allow_lan = false;
    std::string api_key;
    std::string config_path;           // <app_dir>/ink4060.config.json
    std::string kv_quant_label = "k4v4";
    std::string gpu_name;
    VramConfigReport vram{};           // filled by the server tool at start; read-only after that
};

struct RequestTimings {
    int prompt_tokens = 0;
    int reused_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    uint64_t draft_proposed = 0;
    uint64_t draft_accepted = 0;
    bool used_dspark = false;
    std::string matched_stop_sequence;
};

struct InferenceRequest {
    uint64_t id = 0;
    bool is_chat = true;
    bool stream = false;
    bool use_dspark = true;
    int max_tokens = 256;
    SamplingParams sampling{};
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> cache_key_ids;  // same as prompt_ids except image spans carry unique image-hash keys for PrefixCache!
    struct PendingImage {
        int start_pos = 0;
        int expected_tokens = 0;
        RgbImage rgb;
    };
    std::vector<PendingImage> images;
    int system_prefix_aligned = 0;  // 16-tok aligned end of system prompt (for cross-request reuse)
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};  // Immediate GPU cancel on client disconnect!
    std::chrono::steady_clock::time_point t_enqueue{};  // set by ContinuousScheduler::enqueue (INK4060_SCHED_TRACE)

    // Callback invoked on each emitted piece (or on completion/error).
    // Returns false if the client closed the connection.
    std::function<bool(const std::string& text_delta, bool finished,
                       const std::string& finish_reason,
                       const RequestTimings& timings,
                       const std::string& error)> on_event;
};

// Scheduler-loop timing and path counters (always on; a few clock reads per loop iteration).
// Exposed in /api/status as "sched". All times are host wall times of the scheduler thread.
struct SchedProfileStats {
    static constexpr int kHistBins = 8;  // fused iteration wall ms: <90,<110,<130,<150,<200,<300,<500,>=500
    uint64_t iterations = 0;
    uint64_t fused_rounds[5] = {};     // fused speculative rounds by width (index 2..4)
    double fused_gpu_ms[5] = {};       // speculative_step_multi wall (draft+verify+ingest, incl. syncs)
    double fused_post_ms[5] = {};      // commit + detokenize + parser/JSON/send of all streams of the round
    double fused_iter_ms[5] = {};      // full loop iteration wall (start of this iteration .. start of next)
    uint64_t fused_iter_hist[kHistBins] = {};  // 4-way only
    double fused_iter_max_ms = 0.0;    // 4-way only
    uint64_t single_decode_steps = 0;  // round-robin step_decode calls (1-way path)
    double single_decode_ms = 0.0;
    uint64_t prefill_steps = 0;        // step_prefill calls (one chunk each)
    double prefill_ms = 0.0;
    uint64_t prefill_steps_interleaved = 0;  // prefill chunks run next to a fused round
    uint64_t rr_iters_multi = 0;       // iterations with >= 2 active jobs that used the round-robin path
    uint64_t rr_reason_prefill = 0;    //   ... because a job was in prefill
    uint64_t rr_reason_ineligible = 0; //   ... because fewer than 2 jobs could use the fused DSpark path
    uint64_t rr_reason_blocks = 0;     //   ... because the KV pool had too few free blocks
    uint64_t rr_reason_width = 0;      //   ... because more jobs were active than the fused width
    uint64_t rr_prefill_no_decoder = 0;  // part of rr_reason_prefill: no stream was in decode (prefill only)
    // Finished jobs that could not use fused rounds at their end: DSpark off ("draft": false, no drafter, too few
    // drafter blocks), penalties in the request, or a prefix-cache hit without a restored DSpark checkpoint.
    uint64_t jobs_no_fused = 0;
    uint64_t fused_evict_calls = 0;    // fused rounds that first moved idle prefix-cache blocks from VRAM to RAM
    uint64_t fused_evict_blocks = 0;   //   ... blocks freed by these moves
    // Fused coverage = multi_decode_tokens_fused / (multi_decode_tokens_fused + multi_decode_tokens_single).
    uint64_t multi_decode_tokens_fused = 0;   // tokens given to the requests by fused rounds
    uint64_t multi_decode_tokens_single = 0;  // tokens emitted by single-stream steps while >= 2 streams were in decode
    uint64_t single_decode_steps_multi = 0;   // single-stream steps while >= 2 streams were in decode
    uint64_t victim_pauses = 0;               // streams paused (KV released, prefill again later) to free KV blocks
    uint64_t headroom_evict_calls = 0;        // prefix-cache moves VRAM -> RAM for a prefill chunk or a single step
    uint64_t headroom_evict_blocks = 0;       //   ... blocks freed by these moves
    uint64_t prefill_pair_steps = 0;          // INK4060_MOE_PF_BATCH: chunk pairs with batched MoE launches
    uint64_t prefill_pair_fallbacks = 0;      // pairs chosen by the scheduler that the runner ran as two single calls
    uint64_t prefill_self_pair_steps = 0;     // INK4060_PF_SELF: two chunks of one job with batched MoE launches
    uint64_t async_restores = 0;              // cache-hit admissions that started an SSD read on the I/O thread (all ends)
    uint64_t restore_sync_fallbacks = 0;      //   ... that then needed the synchronous acquire on the scheduler thread
    uint64_t restore_preempts = 0;            //   ... cancelled to free KV blocks for an active stream (client still there)
    // Interleave switches (src/server/sched_policy.hpp); all 0 with the default policy.
    uint64_t gate_holds = 0;                  // iterations in which the decode gate held the prefill chunks back
    uint64_t short_first_steps = 0;           // prefill chunks run by the short-turn-first rule
    uint64_t pf_burst_steps = 0;              // prefill chunks run in the extra passes of INK4060_SCHED_PF_BURST
    uint64_t pf_width_holds = 0;              // INK4060_SCHED_PF_WIDTH: chunks held back for one pass (job x pass)
    uint64_t queue_gate_holds = 0;            // INK4060_SCHED_QUEUE_ROUNDS: iterations in which only this rule held the prefill chunks back
    SchedPolicy policy{};                     // policy in force
    double admit_ms = 0.0;             // try_admit + bookkeeping at the top of each iteration
    double finish_ms = 0.0;            // finish_job + re-admission after finished jobs
    uint64_t finishes = 0;
    uint64_t graph_captures = 0;       // process-wide CUDA Graph captures (DecodeCudaGraph)
    double graph_capture_ms = 0.0;
    // Host-side time of the prefill path (`sched.host` in /api/status; src/core/host_times.hpp).
    SchedHostTimes host{};
    RunnerHostTimes runner_host{};
    PrefixCacheHostStats cache_host{};
    DSparkTurnStats dspark_turn{};
    bool has_dspark_turn = false;
};

struct ServerMetricsSnapshot {
    uint64_t total_requests = 0;
    uint64_t completed_requests = 0;
    uint64_t failed_requests = 0;
    size_t active_requests = 0;
    size_t queued_requests = 0;
    size_t active_context_tokens = 0;
    size_t max_context_tokens = 0;
    uint64_t total_prompt_tokens = 0;
    uint64_t total_reused_tokens = 0;
    uint64_t total_generated_tokens = 0;
    uint64_t total_images_encoded = 0;
    bool vision_available = false;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;          // Total aggregate decode tok/s across concurrent active streams
    double last_stream_decode_tps = 0.0;   // Per-stream decode tok/s
    int last_decode_ways = 1;              // Active fused decode way-count (1..4)
    DSparkStats dspark_stats{};
    SchedProfileStats sched{};
    KvPoolStats kv_stats{};
    PrefixCacheStats prefix_stats{};
    double vram_used_mib = 0.0;
    double vram_total_mib = 0.0;
    GpuMemoryView gpu_mem{};
    uint64_t admit_warmup_starts = 0;
    uint64_t admit_warmup_kernels = 0;
    bool admit_warmup_enabled = false;
    int gpu_util_pct = 0;
    int mem_util_pct = 0;
    int gpu_temp_c = 0;
    double gpu_power_w = 0.0;
    double gpu_power_limit_w = 0.0;
    int gpu_clock_sm_mhz = 0;
    int gpu_clock_mem_mhz = 0;
    // Last reading taken right after a request with generated tokens, while the GPU was still in its work state
    // (SM clock >= kGpuLoadMinSmMhz). An idle GPU shows its idle clocks, so the plain values above cannot tell
    // whether the memory clock offset is active.
    uint64_t gpu_load_samples = 0;
    int gpu_load_clock_sm_mhz = 0;
    int gpu_load_clock_mem_mhz = 0;
    double gpu_load_power_w = 0.0;
};

// Continuous dynamic total-context-pool scheduler (ZERO fixed --parallel cap!).
// Admits arbitrary concurrent requests as long as sum(active_tokens) <= max_total_context_tokens,
// sharing resident VRAM execution slots via VirtualLocalSlot multiplexing + PrefixCache RAM parking.
class ContinuousScheduler {
public:
    // Free blocks that a fused decode round keeps ready beyond its own need, so that the next rounds do not
    // have to free blocks again (a fused round needs at most one new block per stream).
    static constexpr size_t kFusedBlockReserve = 64;
    // Number of idle prefix-cache blocks to move from VRAM to RAM before a fused round that needs need_blocks
    // new KV blocks while free_blocks are free: 0 when the round already has its blocks, else the missing blocks
    // plus the reserve.
    static size_t fused_evict_target(size_t free_blocks, size_t need_blocks, size_t reserve_blocks) {
        return (free_blocks >= need_blocks) ? 0 : (need_blocks - free_blocks) + reserve_blocks;
    }
    // Block rule of a fused round: true when the pool has need_blocks free blocks, if necessary after one move
    // of idle prefix-cache blocks (evict(want) returns the number of freed blocks). free_blocks and evict are
    // callables, so that the rule can be tested with a mock pool. *evict_called / *freed report the move.
    template <class FreeFn, class EvictFn>
    static bool fused_blocks_ready(size_t need_blocks, size_t reserve_blocks, bool evict_enabled, FreeFn&& free_blocks,
                                   EvictFn&& evict, bool* evict_called = nullptr, size_t* freed = nullptr) {
        if (evict_called) *evict_called = false;
        if (freed) *freed = 0;
        const size_t free_now = free_blocks();
        if (free_now >= need_blocks) return true;
        if (!evict_enabled) return false;
        const size_t got = evict(fused_evict_target(free_now, need_blocks, reserve_blocks));
        if (evict_called) *evict_called = true;
        if (freed) *freed = got;
        return free_blocks() >= need_blocks;
    }

    ContinuousScheduler(ModelRunner& runner,
                        DSparkDrafter* drafter,
                        DynamicKvPool& pool,
                        PrefixCache& pcache,
                        const BpeTokenizer& tok,
                        const InklingConfig& cfg,
                        const ServerConfig& scfg,
                        VisionEncoder* vision = nullptr);
    ~ContinuousScheduler();

    ContinuousScheduler(const ContinuousScheduler&) = delete;
    ContinuousScheduler& operator=(const ContinuousScheduler&) = delete;

    void start();
    void stop();

    uint64_t allocate_request_id() { return next_req_id_.fetch_add(1); }
    size_t max_context_tokens() const { return max_context_tokens_; }
    const InklingConfig& config() const { return cfg_; }
    bool has_vision() const { return vision_ != nullptr && vision_->is_available(); }
    int max_image_tokens() const {
        return VisionEncoder::max_tokens_for_scratch(runner_.scratch_vram_bytes(), 1024);
    }

    uint64_t enqueue(std::shared_ptr<InferenceRequest> req);
    ServerMetricsSnapshot metrics() const;
    void set_max_active_requests(int n);
    int max_active_requests() const { return max_active_requests_.load(); }
    // GPU clock warm-up for a generation request that has just come in (INK4060_ADMIT_WARMUP). Never waits; does
    // nothing while model work runs or when the GPU worked a moment ago.
    void admit_warmup_kick() { admit_warmup_.kick(); }
    // Reads the GPU clocks and power on the calling thread and keeps them as the "under load" reading when the
    // SM clock shows the work state. Call it right after a request that generated tokens (not on the scheduler thread).
    static constexpr int kGpuLoadMinSmMhz = 2000;
    static bool gpu_load_reading_ok(int clock_sm_mhz) { return clock_sm_mhz >= kGpuLoadMinSmMhz; }
    void sample_gpu_under_load();
    // INK4060_SCHED_TRACE: one line "J <t_ms> <request id> <event> <a> <b> <ms>" (any thread). No effect without the trace.
    void trace_event(uint64_t id, const char* ev, long long a, long long b, double ms) const;

private:
    struct ActiveJob {
        std::shared_ptr<InferenceRequest> req;
        SequenceKvState seq{};
        DSparkSeqState dseq{};
        bool use_dspark = false;
        bool fresh = true;              // not admitted yet (false from the first complete_admit on)
        bool prefill_done = false;
        bool resuming_prefill = false;
        bool sys_ckpt_saved = false;
        int pf_width_held = 0;          // INK4060_SCHED_PF_WIDTH: passes in a row in which the rule held this job back
        int prefill_cursor = 0;
        int32_t next_token = -1;
        std::vector<int32_t> all_tokens;
        std::vector<int32_t> all_cache_keys;
        std::unordered_map<int32_t, int> token_counts;  // populated only when repetition/presence/frequency penalties active
        std::vector<ImageEmbedSpan> image_embeds;
        std::vector<uint8_t> encoded_image_flags;
        std::string generated_text;
        std::string pending_utf8;
        size_t emitted_text_len = 0;
        size_t max_stop_len = 0;
        RequestTimings timings{};
        std::chrono::steady_clock::time_point prefill_t0{};
        std::chrono::steady_clock::time_point decode_t0{};
        bool decode_started = false;
        int max_concurrent_ways = 1;
        std::chrono::steady_clock::time_point t_pop{};  // taken from the queue (trace only)
        bool traced_first_round = false;                // trace only
    };

    void worker_loop();
    size_t reserved_blocks_for_job(const ActiveJob& j) const;
    size_t reserved_blocks_for_request(const InferenceRequest& req) const;
    // Admission. The caller must not hold mu_ (the I/O thread of a cache restore takes it to wake this thread).
    void try_admit(std::vector<std::unique_ptr<ActiveJob>>& active,
                   std::deque<std::unique_ptr<ActiveJob>>& paused);
    // One step of the admission pass. false: a cache restore is in progress and the pass continues in the next
    // call; true: the pass has ended (its jobs are in admit_batch_).
    bool admit_pass(std::vector<std::unique_ptr<ActiveJob>>& active,
                    std::deque<std::unique_ptr<ActiveJob>>& paused);
    // Starts the prefix-cache acquire of a job that has its virtual slot. true: the SSD data of the prefix is
    // read by the I/O thread and the job waits in restoring_job_; false: the job is in admit_batch_.
    bool start_admit(std::unique_ptr<ActiveJob> job);
    void complete_admit(std::unique_ptr<ActiveJob> job, const PrefixAcquireResult& acq);
    bool ensure_vram_headroom(std::vector<std::unique_ptr<ActiveJob>>& active,
                              std::deque<std::unique_ptr<ActiveJob>>& paused,
                              size_t& active_idx,
                              size_t need_blocks);
    bool emit_delta_with_stop_and_utf8(ActiveJob& job, bool& finished, std::string& finish_reason, std::string& err);
    bool step_prefill(ActiveJob& job, std::string& err);
    // step_prefill = prefill_prepare + prefill_run + prefill_commit.
    struct PrefillTarget {
        int target_end = 0;
        bool do_ckpt = false;
        bool sys_ckpt = false;   // the chunk ends at the system prefix
    };
    struct PrefillStep {
        bool run = false;        // false: nothing to run (a resume that is complete)
        bool resume = false;
        const int32_t* tokens = nullptr;
        int chunk = 0;
        int target_end = 0;
        bool is_final = false;   // logits + first token (never in a resume)
        bool need_logits = false;
        bool do_ckpt = false;
        const std::vector<ImageEmbedSpan>* img = nullptr;
        std::vector<float> logits;
        std::chrono::steady_clock::time_point t0{};  // start of prefill_prepare (trace only)
        int pos0 = 0;                                 // first position of the chunk (trace only)
    };
    PrefillTarget prefill_target(const ActiveJob& job) const;
    PrefillTarget prefill_target_at(const ActiveJob& job, int cursor) const;
    bool prefill_prepare(ActiveJob& job, PrefillStep& st, std::string& err);
    ModelRunner::TapChunkCallback prefill_tap_cb(ActiveJob& job, const PrefillStep& st);
    bool prefill_run(ActiveJob& job, PrefillStep& st, std::string& err);
    bool prefill_commit(ActiveJob& job, PrefillStep& st, std::string& err);
    // INK4060_MOE_PF_BATCH: read-only look at the next chunk of a job, and one chunk for each of two jobs.
    PrefillPeek peek_prefill(const ActiveJob& job, bool fused) const;
    void step_prefill_pair(ActiveJob& a, ActiveJob& b, bool& ok_a, std::string& err_a, bool& ok_b, std::string& err_b);
    // INK4060_PF_SELF: the chunk after the next chunk of a job (`first` = peek_prefill of the job), when the two
    // can run as a self pair; and the step that runs them.
    bool peek_prefill_self(const ActiveJob& job, const PrefillPeek& first, PrefillPeek& second) const;
    bool step_prefill_self_pair(ActiveJob& job, const PrefillPeek& second, std::string& err);
    bool step_decode(ActiveJob& job, bool& finished, std::string& finish_reason, std::string& err);
    bool can_dspark_decode_job(ActiveJob& job) const;
    bool step_decode_pair(ActiveJob& jobA, bool& finA, std::string& rsnA, std::string& errA,
                          ActiveJob& jobB, bool& finB, std::string& rsnB, std::string& errB);
    bool step_decode_multi(std::vector<ActiveJob*>& batch_jobs,
                           std::vector<bool>& fins,
                           std::vector<std::string>& rsns,
                           std::vector<std::string>& errs);
    void finish_job(ActiveJob& job, const std::string& finish_reason, const std::string& err_msg);

    ModelRunner& runner_;
    DSparkDrafter* drafter_ = nullptr;
    VisionEncoder* vision_ = nullptr;
    DynamicKvPool& pool_;
    PrefixCache& pcache_;
    const BpeTokenizer& tok_;
    const InklingConfig& cfg_;
    ServerConfig scfg_;
    size_t max_context_tokens_ = 0;
    size_t max_pool_blocks_ = 0;

    std::atomic<bool> running_{false};
    std::atomic<int> max_active_requests_{0};
    std::atomic<uint64_t> next_req_id_{1};
    std::thread worker_;
    GpuWarmup admit_warmup_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<InferenceRequest>> pending_;

    // Live metrics (protected by metrics_mu_)
    mutable std::mutex metrics_mu_;
    uint64_t total_requests_ = 0;
    uint64_t completed_requests_ = 0;
    uint64_t failed_requests_ = 0;
    size_t active_requests_ = 0;
    size_t active_context_tokens_ = 0;
    uint64_t total_prompt_tokens_ = 0;
    uint64_t total_reused_tokens_ = 0;
    uint64_t total_generated_tokens_ = 0;
    uint64_t total_images_encoded_ = 0;
    double last_prefill_tps_ = 0.0;
    double last_decode_tps_ = 0.0;
    double last_stream_decode_tps_ = 0.0;
    int last_decode_ways_ = 1;
    uint64_t gpu_load_samples_ = 0;      // under metrics_mu_, as the values above
    int gpu_load_clock_sm_mhz_ = 0;
    int gpu_load_clock_mem_mhz_ = 0;
    double gpu_load_power_w_ = 0.0;
    DSparkStats dspark_stats_{};
    SchedProfileStats sched_{};        // guarded by metrics_mu_

    // Scheduler-thread-only values written by step_decode_multi for the loop profiler.
    double last_multi_gpu_ms_ = 0.0;
    double last_multi_post_ms_ = 0.0;
    uint64_t last_multi_emitted_ = 0;
    // Debug switches read once from the environment at construction.
    bool sched_legacy_ = false;        // INK4060_SCHED_LEGACY=1: old fused-path rules (A/B only)
    bool fuse_evict_ = true;           // INK4060_FUSE_EVICT=0: a fused round does not free prefix-cache blocks (A/B only)
    bool moe_pf_batch_ = false;   // INK4060_MOE_PF_BATCH=1 and the runner has the pair scratch
    bool restore_async_ = true;   // INK4060_RESTORE_ASYNC=0: SSD-hit admissions use the synchronous cache acquire
    std::FILE* sched_trace_ = nullptr; // INK4060_SCHED_TRACE=<file>: one line per loop iteration, "J" lines per request event
    std::chrono::steady_clock::time_point trace_t0_{};  // time 0 of the trace
    // Interleave policy (src/server/sched_policy.hpp). Scheduler thread only after the constructor.
    SchedPolicy policy_{};
    SchedGateState gate_{};
    double last_single_ms_ = 0.0;      // time of the last single-stream decode step
    std::string sched_ctl_path_;       // INK4060_SCHED_CTL=<file>: policy line read again while the loop is idle
    std::string sched_ctl_seen_;       // last content of that file
    void reload_sched_ctl();
    std::unique_ptr<RoundProfiler> rprof_;  // INK4060_ROUND_PROFILE=1: draft/verify/ingest split, printed every 300 rounds
    uint64_t rprof_rounds_ = 0;

    // Cache-hit admission with SSD data: the I/O thread of restore_runner_ reads and verifies the data, the
    // scheduler thread keeps its rounds and moves the data into VRAM between them. One restore at a time; the
    // next admission waits for it (admission order does not change).
    bool restore_wake_ = false;                  // guarded by mu_: the I/O thread has work for the scheduler thread
    // Deferred SSD write-through of the prefix cache (PrefixCache::persist_pump): the scheduler thread copies the
    // blocks between its steps; the writer thread of the cache sets restore_wake_ when a copy can go on.
    bool persist_busy_ = false;                  // scheduler thread only: the last persist_pump had pending work
    SchedHostTimes host_times_{};                // scheduler thread only; published with the loop profile
    void pump_cache_writes(bool limited);
    std::unique_ptr<ActiveJob> restoring_job_;   // scheduler thread only
    std::vector<std::unique_ptr<ActiveJob>> admit_batch_;  // scheduler thread only: admitted in the pass in progress
    PrefixRestoreRunner restore_runner_;
};

// Native C++20 OpenAI + Anthropic HTTP/1.1 Keep-Alive + SSE server with embedded Management Web UI.
class HttpServer {
public:
    HttpServer(const ServerConfig& scfg,
               ContinuousScheduler& scheduler,
               const BpeTokenizer& tok,
               RequestLogStore* log_store = nullptr);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Bind socket and start accepting requests.
    bool start(std::string* err = nullptr);
    void stop_accepting();
    void stop();
    bool is_running() const { return running_.load(); }
    int port() const;

    // Exposed static helpers for unit testing JSON escaping, UTF-8 streaming, and chunked HTTP without sockets.
    static std::string json_escape(const std::string& s);
    static std::string extract_valid_utf8_prefix(std::string& pending_buf);
    static bool decode_chunked_body(const std::string& raw_chunks, std::string& out_body, size_t max_bytes = 64 * 1024 * 1024);


private:
    struct HttpRequest {
        std::string method;
        std::string path;
        std::string query;
        std::string version;
        std::unordered_map<std::string, std::string> headers;  // lowercased header names
        std::string body;
        bool keep_alive = true;
    };

    void accept_loop();
    void handle_client(intptr_t client_sock, uint32_t peer_ipv4);
    bool check_api_auth(const HttpRequest& req) const;
    bool rebind_listener(const std::string& new_host, int new_port, intptr_t prebound_sock, std::string* err);

    bool handle_chat_or_completion(intptr_t sock, const HttpRequest& req, bool is_chat);
    bool handle_anthropic_messages(intptr_t sock, const HttpRequest& req, bool count_tokens_only);
    void handle_health(intptr_t sock, bool keep_alive);
    void handle_models(intptr_t sock, bool keep_alive);
    void handle_metrics(intptr_t sock, bool keep_alive);
    void handle_ui(intptr_t sock, bool keep_alive);
    void handle_api_status(intptr_t sock, bool keep_alive);
    void handle_api_get_config(intptr_t sock, bool keep_alive);
    void handle_api_post_config(intptr_t sock, const HttpRequest& req);
    void handle_api_logs(intptr_t sock, const HttpRequest& req);

    mutable std::mutex cfg_mu_;
    ServerConfig scfg_;
    ContinuousScheduler& scheduler_;
    const BpeTokenizer& tok_;
    RequestLogStore* log_store_ = nullptr;

    std::atomic<bool> running_{false};
    std::atomic<bool> rebinding_{false};
    std::mutex listen_mu_;
    std::condition_variable listen_cv_;
    bool accept_paused_ = false;
    intptr_t listen_sock_ = -1;
    std::thread accept_thread_;

    mutable std::mutex clients_mu_;
    std::condition_variable clients_cv_;
    int active_clients_ = 0;
    std::atomic<uint64_t> slow_client_cancels_{0};  // streams cancelled: send timeout or full outbox
    std::atomic<uint64_t> client_disconnects_{0};   // requests whose connection died before the request ended
    // Counts and logs ("[CONN] ...", also with --log-dir off) a request whose connection died while it ran.
    void note_stream_end(uint64_t req_id, StreamEnd how, bool is_stream, double seconds);
};

// Auto-size total dynamic context pool from usable CUDA VRAM (+ optional Tier-1 mapped Host RAM) when explicit_tokens == 0.
struct AutoContextBudget {
    size_t free_vram_before_pool_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t reserved_headroom_bytes = 0;
    size_t headroom_mib_in_force = 0;        // WDDM headroom part of the reserve (512 means 215)
    size_t moe_pf_batch_extra_bytes = 0;     // pair prefill scratch part of the reserve (0 when the switch is off)
    size_t spec_depth_extra_bytes = 0;       // INK4060_SPEC_DEPTH scratch part of the reserve (0 at the default depth)
    size_t graph_cache_bytes = 0;            // byte budget of the fused-round CUDA graphs, part of the reserve (0: none)
    size_t target_kv_vram_bytes = 0;
    size_t host_kv_bytes = 0;
    size_t dspark_kv_vram_bytes = 0;
    int max_total_context_tokens = 0;
};

// The sizing rule for a given free / total VRAM reading and a given state of the MoE pair prefill switch (no CUDA
// call, no environment read).
AutoContextBudget compute_auto_context_budget_for(
    size_t free_b,
    size_t total_b,
    bool moe_pf_batch,
    const InklingConfig& cfg,
    bool enable_dspark,
    int resident_local_slots,
    int max_prefill_chunk,
    int explicit_max_total_tokens = 0,
    size_t explicit_kv_mib = 0,
    size_t wddm_headroom_mib = 512,
    bool use_k4v4 = false,
    size_t host_kv_mib = 0,
    bool global_k3v3 = false,
    int dspark_kv_window = 0,
    int dspark_window_seqs = 1,
    int spec_drafts = kSpecDefaultDrafts,    // drafts for each stream in fused rounds (INK4060_SPEC_DEPTH in force)
    size_t graph_cache_bytes = 0,            // ModelRunner::graph_cache_limit_bytes()
    int spec_small = 0);                     // INK4060_SPEC_SMALL in force (ModelRunner::spec_small_env())

AutoContextBudget compute_auto_context_budget(
    const InklingConfig& cfg,
    bool enable_dspark,
    int resident_local_slots,
    int max_prefill_chunk,
    int explicit_max_total_tokens,     // 0 => auto from usable VRAM (+ host_kv_mib)
    size_t explicit_kv_mib,            // 0 => auto from usable VRAM
    size_t wddm_headroom_mib = 512,
    bool use_k4v4 = false,
    size_t host_kv_mib = 0,
    bool global_k3v3 = false,          // global paged KV in k3v3 (local SWA stays k4v4)
    int dspark_kv_window = 0,          // >0: DSpark layer-1 KV is a per-sequence sliding window of this many tokens
    int dspark_window_seqs = 0);       // sequences that can hold a window at once (pool size)

}  // namespace ink4060
