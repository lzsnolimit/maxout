#pragma once

#include "engine/ink4060_ops.hpp"
#include "cache/kv_pool.hpp"
#include "cache/prefix_cache.hpp"
#include "core/config.hpp"
#include "core/sampling.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/round_profile.hpp"
#include "engine/vision.hpp"
#include "format/ik4060_loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ink4060 {

// Fused 2-4 way speculative path limits: up to kMaxMultiDraftsPerStream drafts per stream, i.e. up to
// kMaxMultiRowsPerStream verify rows per stream (<= 8: the ShortConv save stride, HANDOFF 6.2-2) and
// kMaxMultiVerifyRows rows per fused verify. All row-dependent buffers (verify logits/top-1, SWA backups,
// drafter Markov logits/context) follow these constants. 3 drafts (16 rows at 4-way) is the measured best
// (S4 round 3 CLI sweep: 4-way mixed 3/4/5/6 drafts = 139.2/117.3/108.2/113.9 tok/s, round 75.9/99.0/104.4/110.4 ms);
// raising it to 6 costs +9.3 MiB drafter scratch (not in the AUTO-CTX reserve) and is only for such sweeps.
constexpr int kMaxMultiDraftsPerStream = 3;
constexpr int kMaxMultiRowsPerStream = kMaxMultiDraftsPerStream + 1;
constexpr int kMaxMultiVerifyRows = 4 * kMaxMultiRowsPerStream;
static_assert(kMaxMultiRowsPerStream <= 8, "multi verify ShortConv save stride is 8 rows per stream");

struct RunnerConfig {
    int max_prefill_chunk = 1024;  // Compact aliased scratch keeps chunk=1024 at ~153-192 MiB!
    int max_seq_len = 131072;      // max block_table entries = max_seq_len / 16
    bool use_cuda_graph = true;
    bool use_l2_pinning = true;
    bool enable_dspark = false;    // allocates ~39 MiB extra scratch for DSpark taps + Block-8 verify rewind
};

struct RunnerTimings {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int prefill_tokens = 0;
    int reused_tokens = 0;
    int decode_tokens = 0;
};

struct ControllerWeights {
    const LoadedTensor* down = nullptr;
    const LoadedTensor* forget = nullptr;
    const LoadedTensor* gain = nullptr;
};

struct LayerWeights {
    const LoadedTensor* wq_du = nullptr;
    const LoadedTensor* wk_dv = nullptr;
    const LoadedTensor* wv_dv = nullptr;
    const LoadedTensor* wo_ud = nullptr;
    const LoadedTensor* gate_attn = nullptr;
    const LoadedTensor* wr_du = nullptr;

    const LoadedTensor* attn_sink_proj = nullptr;
    const LoadedTensor* q_l2_clip_scale = nullptr;
    const LoadedTensor* rel_l2_clip_scale = nullptr;
    const LoadedTensor* rel_logits_proj = nullptr;

    const LoadedTensor* attn_sconv_w = nullptr;
    const LoadedTensor* mlp_sconv_w = nullptr;
    const LoadedTensor* k_sconv_w = nullptr;      // .weight (local) or .static_w (global)
    const LoadedTensor* k_sconv_proj = nullptr;   // .weight_proj (global only)
    const LoadedTensor* v_sconv_w = nullptr;      // .weight (local) or .static_w (global)
    const LoadedTensor* v_sconv_proj = nullptr;   // .weight_proj (global only)

    const LoadedTensor* attn_norm = nullptr;      // local only
    const LoadedTensor* q_input_norm = nullptr;   // global only
    const LoadedTensor* k_input_norm = nullptr;   // global only
    const LoadedTensor* v_input_norm = nullptr;   // global only
    const LoadedTensor* mlp_norm = nullptr;

    const LoadedTensor* moe_gate_w = nullptr;
    const LoadedTensor* moe_gate_b = nullptr;
    const LoadedTensor* moe_w13 = nullptr;
    const LoadedTensor* moe_w2 = nullptr;

    bool has_controllers = false;
    ControllerWeights ctrl_attn;
    ControllerWeights ctrl_k;
    ControllerWeights ctrl_v;
    ControllerWeights ctrl_mlp;
};

// INK4060_MULTI_PROF=1: eager 4-way verify rounds with cudaEvent marks between kernel classes (diagnostic only).
struct MultiProf {
    enum Class { kPreAttn, kDense, kStreamKvSconv, kKvWriteLocal, kStreamRel, kStreamAttn, kStreamAttnSconv,
                 kPreMlp, kRouter, kMoe, kCombine, kStreamMlpSconv, kFinal, kMoeNf3, kNumClasses };
    static constexpr int kMaxMarks = 4096;
    static MultiProf* from_env();
    void begin(DeviceStreamHandle stream);
    void mark(int cls, DeviceStreamHandle stream);
    void end_round(DeviceStreamHandle stream);
    void print() const;
    std::vector<DeviceEventHandle> events_;
    int cls_[kMaxMarks] = {};
    int n_ = 0;
    int rounds_ = 0;
    double total_ms_ = 0.0;
    double sum_ms_[kNumClasses] = {};
    long long count_[kNumClasses] = {};
    // MoE bytes: distinct items (~= distinct experts) per visit, copied D2H during profiled rounds.
    int32_t* h_items_ = nullptr;        // pinned [64]
    int item_fmt_[64] = {};             // 0 = NVFP4, 1 = NF3
    int n_items_ = 0;
    double moe_bytes_[2] = {};
    void note_items(int fmt, const int32_t* d_item_count, DeviceStreamHandle stream);
};

// INK4060_HASH_TRACE diagnostic: write a run marker record into the hash trace file (no-op when off).
void hash_trace_mark(int run);

class ModelRunner {
public:
    ModelRunner() = default;
    ~ModelRunner();

    ModelRunner(const ModelRunner&) = delete;
    ModelRunner& operator=(const ModelRunner&) = delete;

    // Bind loaded .ik4060 weights + DynamicKvPool + CUDA stream and allocate scratch workspaces.
    bool init(const Ik4060ModelWeights& weights,
              DynamicKvPool& kv_pool,
              std::shared_ptr<MemoryBackend> cuda_backend,
              const RunnerConfig& rcfg,
              std::string* err = nullptr);

    void shutdown();

    // Runtime toggles for A/B benchmarking (CUDA Graph & 32 MB L2 Persistent Pinning).
    void set_cuda_graph(bool enabled);
    bool cuda_graph_enabled() const { return rcfg_.use_cuda_graph; }
    bool set_l2_pinning(bool enabled, std::string* err = nullptr);
    bool l2_pinning_enabled() const { return l2_ctrl_.is_enabled(); }
    size_t l2_pinned_bytes() const { return l2_ctrl_.pinned_bytes(); }
    void* scratch_slab() const { return scratch_slab_; }
    size_t scratch_vram_bytes() const { return scratch_bytes_; }
    size_t graph_num_nodes() const;
    size_t verify_graph_num_nodes(int count = 5) const;
    void set_prefix_cache(PrefixCache* pc) { prefix_cache_ = pc; }
    DeviceStreamHandle stream() const { return stream_; }

    // Prefill `tokens[0..tokens.size()-1]` starting at `seq.num_tokens`.
    // Advances `seq.num_tokens` and `slot->current_pos`.
    // Optional `image_embeds` injects visual embeddings at matching absolute token positions.
    // If `out_last_logits` != nullptr, copies the final token's FP32 logits [unpadded_vocab_size] to host.
    // Returns greedy Top-1 next token ID (if `compute_logits` is true), or -1 if `compute_logits` is false.
    bool prefill(SequenceKvState& seq,
                 const int32_t* tokens,
                 int num_tokens,
                 bool compute_logits,
                 int32_t* out_next_token,
                 std::vector<float>* out_last_logits = nullptr,
                 std::string* err = nullptr,
                 const std::vector<ImageEmbedSpan>* image_embeds = nullptr);

    // Prefill with per-chunk DSpark tap callback: cb(d_taps_bf16 [chunk, 4, C], pos0, chunk).
    using TapChunkCallback = std::function<bool(const bf16_t*, int, int, std::string*)>;
    bool prefill_with_taps(SequenceKvState& seq,
                           const int32_t* tokens,
                           int num_tokens,
                           bool compute_logits,
                           const TapChunkCallback& tap_cb,
                           int32_t* out_next_token,
                           std::vector<float>* out_last_logits = nullptr,
                           std::string* err = nullptr,
                           const std::vector<ImageEmbedSpan>* image_embeds = nullptr);

    // Single-token decode step at position `seq.num_tokens` for `token_id`.
    // Uses WDDM CUDA Graph when enabled (unless `collect_taps` is requested); advances `seq.num_tokens` by 1.
    bool decode_step(SequenceKvState& seq,
                     int32_t token_id,
                     const SamplingParams& sp,
                     int32_t* out_next_token,
                     std::vector<float>* out_logits = nullptr,
                     std::string* err = nullptr,
                     const std::unordered_map<int32_t, int>* token_counts = nullptr,
                     bool collect_taps = false);

    struct PlainDecodeStreamItem {
        SequenceKvState* seq = nullptr;
        int32_t token_id = 0;
        SamplingParams sp{};
        int32_t* out_next_token = nullptr;
        std::vector<float>* out_logits = nullptr;
        const std::unordered_map<int32_t, int>* token_counts = nullptr;
    };

#if defined(INK4060_BACKEND_METAL)
    static constexpr int kMaxPlainMultiStreams = 8;
#else
    static constexpr int kMaxPlainMultiStreams = 4;
#endif

    // N-Way (2 <= num_streams <= kMaxPlainMultiStreams) batched plain decode (1 token per stream, no DSpark/rewind overhead).
    // Shares all 48-visit weight loads across active streams; advances each `seq->num_tokens` by 1.
    // When `collect_taps` is true and `d_tap_buf()` is allocated, scatters the 4 target taps [num_streams, 4, C]
    // so callers can ingest 1 token/stream into DSparkDrafter without losing speculative state.
    bool decode_step_multi(PlainDecodeStreamItem* items,
                           int num_streams,
                           std::string* err = nullptr,
                           bool collect_taps = false,
                           bool* out_taps_collected = nullptr);

    struct PrefillStreamSlice {
        SequenceKvState* seq = nullptr;
        const int32_t* tokens = nullptr;
        int count = 0;
        SamplingParams sp{};
        int32_t* out_next_token = nullptr;
        std::vector<float>* out_logits = nullptr;
        const std::unordered_map<int32_t, int>* token_counts = nullptr;
    };

    // N-Way (2 <= num_streams <= kMaxPlainMultiStreams) batched multi-stream prefill (sum(count) <= max_prefill_chunk).
    // Packs short/warm prefill tails across active streams into ONE shared 48-visit weight sweep,
    // computing next-token logits only on each stream's final token row (0 extra VRAM).
    bool prefill_multi(PrefillStreamSlice* slices,
                       int num_streams,
                       bool collect_taps = false,
                       std::string* err = nullptr,
                       bool* out_taps_collected = nullptr);

    // DSpark Block-K verification (count <= 8, tokens[0]=anchor, tokens[1..count-1]=drafts).
    // Performs exact ShortConv + SWA-1024 + Global KV rewind on partial rejection!
    // Emits `out_emitted_tokens` (length = accepted_drafts + 1 bonus token = out_accepted_kv_count).
    // On return, `d_tap_buf()` holds the committed tokens' 4 target taps [out_accepted_kv_count, 4, C] on GPU.
    bool verify_block(SequenceKvState& seq,
                      const int32_t* tokens,
                      int count,
                      const SamplingParams& sp,
                      const std::vector<std::vector<float>>* draft_probs,
                      int* out_accepted_kv_count,
                      std::vector<int32_t>* out_emitted_tokens,
                      std::string* err = nullptr,
                      const int32_t* d_device_tokens = nullptr);

    // Dual-Stream Fused Joint Verification (countA + countB <= 8, typically 4 + 4 = 8 rows).
    // Shares all 48-visit QKV/Rel/Gate/Wo/MoE/Unembed weight loads across both sequences!
    // On return, `d_tap_buf()` holds seqA's taps at [0 .. countA-1] and seqB's taps at [countA .. countA+countB-1].
    bool verify_block_pair(SequenceKvState& seqA,
                           const int32_t* tokensA,
                           int countA,
                           const SamplingParams& spA,
                           const std::vector<std::vector<float>>* draft_probsA,
                           int* out_accepted_kv_countA,
                           std::vector<int32_t>* out_emitted_tokensA,
                           SequenceKvState& seqB,
                           const int32_t* tokensB,
                           int countB,
                           const SamplingParams& spB,
                           const std::vector<std::vector<float>>* draft_probsB,
                           int* out_accepted_kv_countB,
                           std::vector<int32_t>* out_emitted_tokensB,
                           std::string* err = nullptr);

    struct VerifyStreamSlice {
        SequenceKvState* seq = nullptr;
        const int32_t* tokens = nullptr;
        int count = 0;
        SamplingParams sp{};
        const std::vector<std::vector<float>>* draft_probs = nullptr;
        int* out_accepted_kv_count = nullptr;
        std::vector<int32_t>* out_emitted_tokens = nullptr;
    };

    // N-Way (2 <= num_streams <= 4) Fused Joint Verification (sum(count) <= kMaxMultiVerifyRows).
    // Shares all 48-visit QKV/Rel/Gate/Wo/MoE/Unembed weight loads across all active sequences!
    bool verify_block_multi(VerifyStreamSlice* slices,
                            int num_streams,
                            std::string* err = nullptr);

    const bf16_t* d_tap_buf() const { return d_tap_buf_; }

    // Diagnostics (CLI --round-profile). Null/off by default: no effect on graphs or the hot path.
    void set_round_profiler(RoundProfiler* p) { rprof_ = p; }
    // MoE router trace: when enabled, every MoE visit with rows <= kMoeTraceMaxRows copies its top-k ids
    // (D2D) into a trace buffer, and decode_step / verify_block / verify_block_multi bypass CUDA Graph replay
    // so that no captured graph ever contains the trace copies.
    static constexpr int kMoeTraceMaxRows = 16;
    bool set_moe_trace(bool enabled, std::string* err = nullptr);
    bool moe_trace_enabled() const { return d_moe_trace_ != nullptr; }
    // After a traced call: host copy of the ids [num_visits][rows][top_k] of the last traced forward pass.
    bool fetch_moe_trace(std::vector<int32_t>& out_ids, int& out_rows, int& out_top_k, std::string* err = nullptr);

    // Convenience: evaluate negative log-likelihood / teacher-forced logits over a sequence.
    bool eval_perplexity(SequenceKvState& seq,
                         const std::vector<int32_t>& tokens,
                         double& out_ppl,
                         double& out_avg_nll,
                         std::string* err = nullptr);

    // Diagnostic: CUDA-event per-component timing breakdown over all 48 visits for `rows` tokens.
    bool profile_forward(SequenceKvState& seq,
                         const int32_t* tokens,
                         int rows,
                         std::string* err = nullptr);

    // Deterministic host temperature + top-k + min-p + top-p + repetition/presence/frequency penalty sampler.
    static void compute_sampling_probs(const float* logits, int vocab_size, float temperature, float top_p,
                                       std::vector<float>& out_probs);
    static void compute_sampling_probs(const float* logits, int vocab_size, const SamplingParams& sp,
                                       std::vector<float>& out_probs,
                                       const std::unordered_map<int32_t, int>* token_counts = nullptr);
    static int32_t sample_logits_host(const float* logits, int vocab_size, const SamplingParams& sp,
                                      uint64_t step_salt,
                                      const std::unordered_map<int32_t, int>* token_counts = nullptr);

private:
    bool bind_weights(std::string* err);
    bool alloc_scratch(std::string* err);
    void free_scratch();

    void launch_linear(const bf16_t* x,
                       const LoadedTensor* w,
                       bf16_t* out_bf16,
                       float* out_fp32,
                       int rows, int N, int K,
                       DeviceStreamHandle stream) const;

    void enqueue_48_visits(int rows,
                           int pos0,
                           bool use_decode_meta,
                           bool compute_logits,
                           bool collect_taps,
                           bool verify_all_rows,
                           ActiveLocalSlot* slot,
                           DeviceStreamHandle stream,
                           bool use_verify_meta = false,
                           bool skip_embed_norm = false);

    void enqueue_48_visits_multi(int num_streams,
                                 const int* counts,
                                 const int* pos0s,
                                 ActiveLocalSlot* const* slots,
                                 DeviceStreamHandle stream,
                                 bool use_verify_meta = false,
                                 bool save_rewind = true,
                                 bool collect_taps = true,
                                 bool logits_last_row_only = false);

    bool ensure_seq_blocks(SequenceKvState& seq, int target_tokens);
    void upload_block_table(const SequenceKvState& seq, DeviceStreamHandle stream);
    void lookup_embed_to_device(const int32_t* tokens, int rows, DeviceStreamHandle stream);

    const Ik4060ModelWeights* weights_ = nullptr;
    DynamicKvPool* kv_pool_ = nullptr;
    PrefixCache* prefix_cache_ = nullptr;
    std::shared_ptr<MemoryBackend> cuda_backend_;
    InklingConfig cfg_;
    RunnerConfig rcfg_;
    DeviceStreamHandle stream_ = nullptr;

    // Bound global weights
    const LoadedTensor* t_embed_ = nullptr;
    const LoadedTensor* t_embed_norm_ = nullptr;
    const LoadedTensor* t_output_query_ = nullptr;
    const LoadedTensor* t_cross_pass_q_ = nullptr;
    const LoadedTensor* t_cross_pass_kv_q_ = nullptr;
    const LoadedTensor* t_final_norm_ = nullptr;
    const LoadedTensor* t_unembed_ = nullptr;
    std::vector<const LoadedTensor*> t_attn_queries_;
    std::vector<const LoadedTensor*> t_mlp_queries_;
    std::vector<LayerWeights> layers_;

    // L2 persistence & per-resident-slot CUDA Graphs (zero recapture across virtual slots!)
    L2PersistController l2_ctrl_;
    std::vector<std::unique_ptr<DecodeCudaGraph>> decode_graphs_;
    std::vector<std::array<std::unique_ptr<DecodeCudaGraph>, 9>> verify_graphs_;
    std::unordered_map<int, std::unique_ptr<DecodeCudaGraph>> verify_multi_graphs_;

    // Diagnostics (see set_round_profiler / set_moe_trace)
    RoundProfiler* rprof_ = nullptr;
    MultiProf* mprof_ = MultiProf::from_env();
    // INK4060_HASH_TRACE=<file> diagnostic: per (visit, site, stream) buffer hashes of every multi verify round.
    static constexpr int kHashSites = 12;
    static constexpr int kHashSlots = (48 + 1) * kHashSites * 4;
    unsigned long long* d_hash_ = nullptr;
    unsigned long long* h_hash_ = nullptr;
    int32_t* d_moe_trace_ = nullptr;   // [num_visits, kMoeTraceMaxRows, top_k], cudaMalloc'd only when tracing
    int moe_trace_rows_ = 0;
    void trace_moe_pick(int visit, int rows, DeviceStreamHandle stream);

    // Device scratch slab & typed pointers
    uint8_t* scratch_slab_ = nullptr;
    size_t scratch_bytes_ = 0;

    // Host-pinned tiny staging buffers for zero-stall decode H2D/D2H
    bf16_t* h_embed_stage_ = nullptr;
    ops::DecodeStepMeta* h_meta_stage_ = nullptr;
    int32_t* h_top1_id_stage_ = nullptr;
    int32_t* h_verify_top1_ids_ = nullptr;
    int32_t h_verify_dev_tok_buf_[8] = {};
    int32_t* h_block_table_stage_ = nullptr;
    int max_blocks_ = 0;

    // Scratch views inside scratch_slab_
    bf16_t* d_embed_in_ = nullptr;        // [B, C] (aliased with d_uq_)
    bf16_t* d_blocks_[8] = {};            // max_phys_blocks * [B, C]
    bf16_t* d_partial_bf16_ = nullptr;    // [B, C]
    float* d_resid_fp32_ = nullptr;              // [B, C]
    bf16_t* d_msg_bank0_ = nullptr;       // [B, C] snapshot of core bank 0
    bf16_t* d_msg_bank1_ = nullptr;       // [B, C] snapshot of core bank 1
    float* d_ar_out_ = nullptr;                  // [3, B, C]
    float* d_msg_single_ = nullptr;              // [B, C] on-the-fly single-role message (L2-hot!)
    float* d_gated_tmp_ = nullptr;               // [B, C] single controller gate output
    bf16_t* d_zeta_ = nullptr;            // [B, rank]
    bf16_t* d_ctrl_in_ = nullptr;         // [B, 2 * C] normalized concat for TC gate_down
    bf16_t* d_uq_ = nullptr;              // [B, C]
    bf16_t* d_uk_ = nullptr;              // [B, C]
    bf16_t* d_uv_ = nullptr;              // [B, C]
    bf16_t* d_q_raw_ = nullptr;           // [B, q_width]
    bf16_t* d_k_raw_ = nullptr;           // [B, kv_width]
    bf16_t* d_v_raw_ = nullptr;           // [B, kv_width]
    bf16_t* d_k_conv_ = nullptr;          // [B, kv_width]
    bf16_t* d_v_conv_ = nullptr;          // [B, kv_width]
    float* d_k_dyn_ = nullptr;                   // [B, kv_heads * 4]
    float* d_v_dyn_ = nullptr;                   // [B, kv_heads * 4]
    bf16_t* d_rel_raw_ = nullptr;         // [B, heads * d_rel]
    bf16_t* d_rel_tab_ = nullptr;         // [B, heads * rel_extent]
    bf16_t* d_gate_buf_ = nullptr;        // [B, q_width]
    bf16_t* d_sink_buf_ = nullptr;        // [B, heads]
    bf16_t* d_attn_out_ = nullptr;        // [B, q_width]
    bf16_t* d_proj_out_ = nullptr;        // [B, C]
    float* d_attn_part_o_ = nullptr;             // [heads, kAttnMaxSplits, 128]
    DeviceFloat2* d_attn_part_ml_ = nullptr;           // [heads, kAttnMaxSplits]
    float* d_router_scores_ = nullptr;           // [B, E]
    int32_t* d_moe_pick_ = nullptr;              // [B, top_k]
    float* d_moe_wts_ = nullptr;                 // [B, top_k]
    int32_t* d_moe_items_ = nullptr;             // [3 * max_items]
    int32_t* d_moe_members_ = nullptr;           // [B * top_k]
    int32_t* d_moe_item_count_ = nullptr;        // [1]
    bf16_t* d_moe_act_ = nullptr;         // [B * top_k, M]
    bf16_t* d_moe_w2_ = nullptr;          // [B * top_k, C]
    bf16_t* d_moe_out_ = nullptr;         // [B, C]
    float* d_logits_ = nullptr;                  // [unpadded_vocab_size]
    float* d_top1_val_ = nullptr;                // [1]
    int32_t* d_top1_id_ = nullptr;               // [1]
    ops::DecodeStepMeta* d_step_meta_ = nullptr;      // [1]
    int32_t* d_block_table_ = nullptr;           // [max_blocks]
    uint8_t* d_swa_chunk_kv_ = nullptr;          // [B, kv_heads * 208] linear staging for SWA prefill

    // Optional DSpark tap & Block-8/16 verify rewind scratch (allocated only when rcfg_.enable_dspark)
    bf16_t* d_tap_buf_ = nullptr;                 // [B, 4, C] target taps at visits 5, 23, 41, 48
    uint8_t* d_swa_backup_ = nullptr;                    // alias for d_swa_backup_multi_[0]
    uint8_t* d_swa_backup_multi_[4] = {};                // [4][40, 8, kv_heads * 208] SWA backup per stream 0..3
    bf16_t* d_verify_sconv_x_ = nullptr;          // alias for d_verify_sconv_x_multi_[0]
    bf16_t* d_verify_sconv_x_multi_[4] = {};      // [4][48, 8 * (2*C + 2*KV)] pre-conv inputs per stream 0..3
    int32_t* d_block_table_multi_[kMaxPlainMultiStreams] = {};          // [N][max_blocks] per stream ([0] aliases d_block_table_)
    ops::DecodeStepMeta* d_step_meta_multi_[kMaxPlainMultiStreams] = {}; // [N][1] per stream ([0] aliases d_step_meta_)
    float* d_verify_logits_ = nullptr;                   // [16, VOCAB] FP32 verify logits
    float* d_verify_top1_val_ = nullptr;                 // [16]
    int32_t* d_verify_top1_id_ = nullptr;                // [16]
};

}  // namespace ink4060
