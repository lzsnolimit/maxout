#pragma once

#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "engine/dspark.hpp"
#include "engine/model_runner.hpp"
#include "engine/vision.hpp"
#include "server/protocol_utils.hpp"
#include "server/request_log.hpp"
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

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 18088;
    std::string model_id = "ink4060-inkling-2-mini";
    std::string default_reasoning_effort = "none";
    bool default_use_dspark = true;
#if defined(INK4060_BACKEND_METAL)
    int prefill_chunk_tokens = 2048;
    int max_total_context_tokens = 0;  // 0 => auto-derived from DynamicKvPool capacity (ZERO fixed --parallel cap!)
    int max_active_requests = 8;       // Metal unified memory default: 8 concurrent streams (4-way DSpark / 8-way Plain)
#else
    int prefill_chunk_tokens = 1024;
    int max_total_context_tokens = 0;  // 0 => auto-derived from DynamicKvPool capacity (ZERO fixed --parallel cap!)
    int max_active_requests = 4;       // default 4 for 4-way joint speculative batching (~115 tok/s)
#endif

    // Personal self-hosted settings & UI metadata
    bool allow_lan = false;
    std::string api_key;
    std::string config_path;           // <app_dir>/ink4060.config.json
    std::string kv_quant_label = "k4v4";
    std::string gpu_name;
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
    double admit_ms = 0.0;             // try_admit + bookkeeping at the top of each iteration
    double finish_ms = 0.0;            // finish_job + re-admission after finished jobs
    uint64_t finishes = 0;
    uint64_t graph_captures = 0;       // process-wide CUDA Graph captures (DecodeCudaGraph)
    double graph_capture_ms = 0.0;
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
    int gpu_util_pct = 0;
    int mem_util_pct = 0;
    int gpu_temp_c = 0;
    double gpu_power_w = 0.0;
    double gpu_power_limit_w = 0.0;
    int gpu_clock_sm_mhz = 0;
    int gpu_clock_mem_mhz = 0;
};

// Continuous dynamic total-context-pool scheduler (ZERO fixed --parallel cap!).
// Admits arbitrary concurrent requests as long as sum(active_tokens) <= max_total_context_tokens,
// sharing resident VRAM execution slots via VirtualLocalSlot multiplexing + PrefixCache RAM parking.
class ContinuousScheduler {
public:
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

private:
    struct ActiveJob {
        std::shared_ptr<InferenceRequest> req;
        SequenceKvState seq{};
        DSparkSeqState dseq{};
        bool use_dspark = false;
        bool prefill_done = false;
        bool resuming_prefill = false;
        bool sys_ckpt_saved = false;
        bool shared_ckpt_saved = false;
        int prefill_cursor = 0;
        int shared_ckpt_target = 0;
        int last_decode_ckpt_tokens = 0;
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
    };

    void worker_loop();
    size_t reserved_blocks_for_job(const ActiveJob& j) const;
    size_t reserved_blocks_for_request(const InferenceRequest& req) const;
    void try_admit_locked(std::vector<std::unique_ptr<ActiveJob>>& active,
                          std::deque<std::unique_ptr<ActiveJob>>& paused);
    bool ensure_vram_headroom(std::vector<std::unique_ptr<ActiveJob>>& active,
                              std::deque<std::unique_ptr<ActiveJob>>& paused,
                              size_t& active_idx,
                              size_t need_blocks);
    bool emit_delta_with_stop_and_utf8(ActiveJob& job, bool& finished, std::string& finish_reason, std::string& err);
    void reprobe_prefix_cache_if_zero(ActiveJob& job);
    bool step_prefill(ActiveJob& job, std::string& err);
    bool step_prefill_multi(std::vector<ActiveJob*>& batch_jobs,
                            std::vector<bool>& fins,
                            std::vector<std::string>& rsns,
                            std::vector<std::string>& errs);
    void maybe_save_decode_checkpoint(ActiveJob& job);
    bool step_decode(ActiveJob& job, bool& finished, std::string& finish_reason, std::string& err);
    bool can_dspark_decode_job(ActiveJob& job) const;
    bool can_plain_decode_job(const ActiveJob& job) const;
    bool step_decode_pair(ActiveJob& jobA, bool& finA, std::string& rsnA, std::string& errA,
                          ActiveJob& jobB, bool& finB, std::string& rsnB, std::string& errB);
    bool step_decode_multi(std::vector<ActiveJob*>& batch_jobs,
                           std::vector<bool>& fins,
                           std::vector<std::string>& rsns,
                           std::vector<std::string>& errs,
                           int max_ns_override = 0);
    bool step_decode_plain_multi(std::vector<ActiveJob*>& batch_jobs,
                                 std::vector<bool>& fins,
                                 std::vector<std::string>& rsns,
                                 std::vector<std::string>& errs,
                                 bool keep_dspark_synced = false,
                                 bool sync_ingest = true);
    void drain_pending_async_ingest();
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
    DSparkStats dspark_stats_{};
    SchedProfileStats sched_{};        // guarded by metrics_mu_

    // Scheduler-thread-only values written by step_decode_multi for the loop profiler.
    double last_multi_gpu_ms_ = 0.0;
    double last_multi_post_ms_ = 0.0;
    uint64_t last_multi_emitted_ = 0;
    bool pending_async_ingest_ = false;  // true while an unsynced async DSpark ingest is in-flight on runner_.stream()
    const ActiveJob* pending_async_ingest_owner_ = nullptr;  // non-null only for 1-way speculative_step (zero PendingD2H)
#if defined(INK4060_BACKEND_METAL)
    struct MetalCohortPolicy {
        static constexpr int kMaxD = 3;
        static constexpr int kWin = 5;
        uint64_t cohort_sig = 0;
        int max_d = 1;
        int cur_d = 0;
        int park_rem = 0;
        int park_cooldown = 128;
        int losing_streak = 0;
        int winning_decisions = 0;
        int rounds_since_probe = 0;
        int cnt[kMaxD + 1] = {};
        double tpm_ring[kMaxD + 1][kWin] = {};
        int ring_pos[kMaxD + 1] = {};

        void ensure_cohort(uint64_t sig, uint64_t clock_now, uint64_t park_until, int saved_cd) {
            if (cohort_sig == sig && max_d > 0) return;
            cohort_sig = sig;
            max_d = 1;  // Start tight at d=1 (4..8 verify rows); only surge to d=2..3 if d=1 clearly beats Plain!
            cur_d = 0;
            losing_streak = 0;
            winning_decisions = 0;
            rounds_since_probe = 0;
            for (int d = 0; d <= kMaxD; ++d) {
                cnt[d] = 0;
                ring_pos[d] = 0;
            }
            // Inherit active ParkMemory verdict across staggered cohort transitions (2->3->4->3->2).
            if (park_until > clock_now) {
                park_rem = static_cast<int>(std::min<uint64_t>(park_until - clock_now, 2048ULL));
                park_cooldown = std::max(128, saved_cd);
            } else {
                park_rem = 0;
                park_cooldown = std::max(128, saved_cd);
            }
        }
        double median_tpm(int d) const {
            const int n = std::min(cnt[d], kWin);
            if (n <= 0) return 0.0;
            double v[kWin];
            for (int i = 0; i < n; ++i) v[i] = tpm_ring[d][i];
            std::sort(v, v + n);
            return v[n / 2];
        }
        int choose_depth() const {
            if (park_rem > 0) return 0;
            if (cnt[0] < 2) return 0;
            for (int d = 1; d <= max_d; ++d) {
                if (cnt[d] < 2) return d;
            }
            return cur_d;
        }
        // Returns true if this observation triggered a new park verdict (for ParkMemory recording).
        bool observe(int d, uint64_t emitted, double round_ms, double avg_acc) {
            if (round_ms <= 0.1 || emitted == 0) return false;
            const double tpm = static_cast<double>(emitted) / round_ms;
            if (park_rem > 0) {
                tpm_ring[0][ring_pos[0] % kWin] = tpm;
                ++ring_pos[0];
                ++cnt[0];
                if (--park_rem == 0) {
                    for (int k = 1; k <= kMaxD; ++k) { cnt[k] = 0; ring_pos[k] = 0; }
                    losing_streak = 0;
                    rounds_since_probe = 0;
                }
                return false;
            }
            tpm_ring[d][ring_pos[d] % kWin] = tpm;
            ++ring_pos[d];
            ++cnt[d];

            if (cnt[0] < 2) return false;
            for (int k = 1; k <= max_d; ++k) {
                if (cnt[k] < 2) return false;
            }
            const double s0 = median_tpm(0);
            int best_d = 1;
            double best_s = median_tpm(1);
            for (int k = 2; k <= max_d; ++k) {
                const double sk = median_tpm(k);
                if (sk > best_s) { best_s = sk; best_d = k; }
            }
            // Only unlock max_d + 1 if current max_d ALREADY clearly beats Plain (> 8% win) AND saturates acceptance!
            if (d == max_d && d >= 1 && max_d < kMaxD && best_s > s0 * 1.08 &&
                avg_acc >= static_cast<double>(max_d) - 0.15) {
                ++max_d;
                return false;
            }
            if (best_s <= s0 * 1.03) {
                if (best_s < s0 * 0.98 || ++losing_streak >= 2) {
                    park_rem = park_cooldown;
                    park_cooldown = std::min(2048, park_cooldown * 2);
                    cur_d = 0;
                    losing_streak = 0;
                    winning_decisions = 0;
                    return true;
                }
                cur_d = best_d;
            } else {
                cur_d = best_d;
                losing_streak = 0;
                ++winning_decisions;
                park_cooldown = 128;
                if (++rounds_since_probe >= 64) {
                    rounds_since_probe = 0;
                    cnt[0] = 0;
                    ring_pos[0] = 0;
                }
            }
            return false;
        }
    };
    MetalCohortPolicy metal_policy_[5][3]{};  // [ways 2..4][ctx_bucket 0..2]
    uint64_t metal_park_clock_ = 0;
    uint64_t metal_park_until_[5][3]{};
    int metal_park_cd_[5][3]{};
#endif
    // Debug switches read once from the environment at construction.
    bool sched_legacy_ = false;        // INK4060_SCHED_LEGACY=1: old fused-path rules (A/B only)
    std::FILE* sched_trace_ = nullptr; // INK4060_SCHED_TRACE=<file>: one line per loop iteration
    std::unique_ptr<RoundProfiler> rprof_;  // INK4060_ROUND_PROFILE=1: draft/verify/ingest split, printed every 300 rounds
    uint64_t rprof_rounds_ = 0;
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
};

// Auto-size total dynamic context pool from usable CUDA VRAM (+ optional Tier-1 mapped Host RAM) when explicit_tokens == 0.
struct AutoContextBudget {
    size_t free_vram_before_pool_bytes = 0;
    size_t total_vram_bytes = 0;
    size_t reserved_headroom_bytes = 0;
    size_t target_kv_vram_bytes = 0;
    size_t host_kv_bytes = 0;
    size_t dspark_kv_vram_bytes = 0;
    int max_total_context_tokens = 0;
};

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
    int dspark_window_seqs = 0,        // sequences that can hold a window at once (pool size)
    bool use_local_bf16 = false);      // Metal M4 Pro: uncompressed BF16 local SWA rings (512 B/head/tok)

}  // namespace ink4060
