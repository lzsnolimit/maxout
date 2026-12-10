#pragma once

#include "cache/cuda_backend.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "core/turn_fast.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/dspark_ckpt_glue.hpp"
#include "engine/model_runner.hpp"
#include "format/ik4060_loader.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <list>
#include <memory>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ink4060 {

// Fused rounds whose drafter ingest used the batched multi-stream form (tests, A/B evidence).
uint64_t dspark_ingest_batch_rounds();

// Process-wide counters of the bounded depth rule (INK4060_SPEC_DEPTH above 3, allocator on): changes of shape,
// distinct round shapes (stream count and draft count of each stream) that fused rounds of any kind used.
struct DSparkSpecCounters {
    uint64_t mode_switches = 0;
    uint64_t round_shapes = 0;
    // INK4060_SPEC_SMALL: rounds of 2 and of 3 streams with the deep shape, changes of shape of these rounds.
    uint64_t small_deep2 = 0;
    uint64_t small_deep3 = 0;
    uint64_t small_switches = 0;
    // INK4060_DRAFT_CONF_RULE: 1-stream steps that took their draft count from the confidence of the drafter, and
    // the drafts of these steps that the verify launch did not get.
    int conf_flags = 0;   // bits of the switch in force: last init(), then the last round or conf_rule_for() call
    int small_mode = 0;   // INK4060_SPEC_SMALL in force, in the same way (0 when no drafter was initialised)
    uint64_t conf_steps = 0;
    uint64_t conf_cut = 0;
    // The same for the streams of rounds of 2 and 3 streams (bit 1 of the switch).
    uint64_t conf_fused_streams = 0;
    uint64_t conf_fused_cut = 0;
};
DSparkSpecCounters dspark_spec_counters();

// Per-sequence DSpark drafter KV & recurrent-context state (ZERO fixed --parallel cap!).
struct DSparkSeqState {
    int ctx_start = 0;                 // absolute position of the first context tap still held (moves with the L1 window)
    int ctx_len = 0;                   // number of held context tokens, relative to ctx_start
    int ctx_origin = 0;                // absolute position where ingestion began (0 = full history ingested)
    std::vector<int32_t> global_blocks;// paged 16-token Q8_0 blocks for draft layer 1
    int resident_local_slot = -1;      // >= 0 when layers 0,2 BF16 SWA rings are resident in VRAM
    void* ram_local_rings = nullptr;   // pinned host RAM backup (8.0 MiB) when swapped out
    std::vector<uint16_t> f_rnn_bf16;  // [hidden_size] BF16 recurrent context from last committed tap
    bool has_f_rnn = false;
    uint64_t last_use_tick = 0;
    int adaptive_draft_steps = 4;      // dynamic verify horizon in [3..7] (default starts at 4 -> verify 5)
    float ema_accepted = 2.0f;         // exponential moving average of accepted drafts/round
    // Fused-path (2-4 way) per-stream draft length. Chain acceptance estimates p = num/den (decayed counts of
    // accepted drafts and of rejections) for DSpark drafts and for prompt-lookup (n-gram) drafts.
    float ds_acc_num = 3.0f, ds_acc_den = 4.0f;
    float ng_acc_num = 1.4f, ng_acc_den = 2.0f;
    int multi_ns = 3;                  // current fused draft length (1..3)
    // INK4060_SPEC_DEPTH: chain acceptance of each draft position and the draft count of the last allocated round
    // (0: none) for the row allocator (engine/draft_policy.hpp).
    PosAcceptEst pos_acc;
    int spec_ns = 0;
    PosAcceptEst lk_acc;               // INK4060_SPEC_LOOKUP: the same estimate for prompt-lookup drafts
    int abs_len() const { return ctx_start + ctx_len; }  // absolute end of ingested context
};

// Layer-1 global KV blocks one sequence can hold with a sliding window of `window` tokens
// (window + one partial block + one prefill chunk in flight + slack).
inline int dspark_window_seq_blocks(int window, int max_prefill_chunk) {
    return (window + 16 + max_prefill_chunk + 15) / 16 + 2;
}

struct DSparkStats {
    uint64_t total_rounds = 0;
    uint64_t total_drafted = 0;
    uint64_t total_accepted_drafts = 0;
    uint64_t total_emitted = 0;
    uint64_t ngram_drafted = 0;        // fused path: drafts that came from prompt lookup
    uint64_t ngram_accepted = 0;
    uint64_t lookup_rounds = 0;        // INK4060_SPEC_LOOKUP: stream-rounds whose first drafts came from the lookup
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    DraftDepthHist hist;               // stream-rounds by (drafts, accepted drafts): /metrics position counters
    double accept_rate() const {
        return total_drafted > 0 ? (static_cast<double>(total_accepted_drafts) / static_cast<double>(total_drafted)) : 0.0;
    }
    double avg_tokens_per_round() const {
        return total_rounds > 0 ? (static_cast<double>(total_emitted) / static_cast<double>(total_rounds)) : 0.0;
    }
};

struct DSparkLayerWeights {
    bool is_local = false;
    int local_idx = -1;
    const LoadedTensor* dflare_norm = nullptr;
    const LoadedTensor* input_layernorm = nullptr;
    const LoadedTensor* post_attention_layernorm = nullptr;
    const LoadedTensor* q_proj = nullptr;
    const LoadedTensor* k_proj = nullptr;
    const LoadedTensor* v_proj = nullptr;
    const LoadedTensor* o_proj = nullptr;
    const LoadedTensor* k_proj_ctx = nullptr;
    const LoadedTensor* v_proj_ctx = nullptr;
    const LoadedTensor* q_norm = nullptr;
    const LoadedTensor* k_norm = nullptr;
    const LoadedTensor* k_norm_ctx = nullptr;
    const LoadedTensor* gate_proj = nullptr;
    const LoadedTensor* up_proj = nullptr;
    const LoadedTensor* down_proj = nullptr;
};

class DSparkDrafter {
public:
    DSparkDrafter() = default;
    ~DSparkDrafter();

    DSparkDrafter(const DSparkDrafter&) = delete;
    DSparkDrafter& operator=(const DSparkDrafter&) = delete;

    // Bind mtp.* weights, fold hidden_out into target unembed (Q8_G32), split rnn_proj,
    // and allocate dynamic Layer-1 global KV pool + resident local SWA-1024 ring slots.
    bool init(const Ik4060ModelWeights& weights,
              std::shared_ptr<CudaMemoryBackend> cuda_backend,
              int max_total_context_tokens,
              int max_prefill_chunk,
              int resident_local_slots = 2,
              std::string* err = nullptr);

    void shutdown();

    bool is_ready() const { return ready_; }
    size_t workspace_vram_bytes() const { return total_vram_bytes_; }
    int block_size() const { return mtp_.block_size; }
    int num_spec_tokens() const { return mtp_.block_size - 1; }
    size_t free_global_blocks() const { return free_global_blocks_.size(); }
    int max_global_blocks() const { return max_blocks_; }
    // Layer-1 global KV sliding window (0 = full context). Call before init(). With a window,
    // the pool holds window_seqs sequences of dspark_window_seq_blocks() blocks each.
    void set_global_window(int window_tokens, int window_seqs) {
        global_window_ = window_tokens > 0 ? window_tokens : 0;
        window_seqs_ = window_seqs > 0 ? window_seqs : 1;
    }
    int global_window() const { return global_window_; }
    // Blocks a sequence needs to hold rel_tokens of context (capped by the window).
    size_t seq_blocks_needed(size_t rel_tokens) const {
        size_t n = (rel_tokens + 15) / 16;
        if (global_window_ > 0) {
            n = std::min(n, static_cast<size_t>(dspark_window_seq_blocks(global_window_, max_prefill_chunk_)));
        }
        return n;
    }
    // Largest draft count of a stream in a fused round (3..7). Call before init(). 0 (default) = the depth in
    // force of ModelRunner::spec_depth_env(). Above 3 the Markov head buffers hold dspark_spec_extra_bytes() more.
    void set_multi_drafts(int drafts) { multi_drafts_cfg_ = drafts; }
    // Measurement tools only (ink4060_cli --spec-phases): replaces INK4060_MULTI_NS (fixed_ns: 0 = none, 1..depth)
    // and INK4060_SPEC_ALLOC (alloc: 0 / 1) for the next fused rounds. -1 = the environment value.
    void set_spec_round_override(int fixed_ns, int alloc) {
        spec_fixed_override_ = fixed_ns;
        spec_alloc_override_ = alloc;
    }
    int multi_drafts() const { return multi_drafts_; }
    // INK4060_SPEC_SMALL mode (0, 1, 16). Call before init(). -1 (default) = ModelRunner::spec_small_env() (not set
    // = 16 with the row class). A mode given here (tests and tools) is used as given, with no row class guard.
    void set_spec_small(int mode) { spec_small_cfg_ = mode < 0 ? -1 : spec_small_norm(mode); }
    int spec_small() const { return small_cfg_.mode; }
    // INK4060_DRAFT_CONF_RULE (engine/draft_policy.hpp). Call before init(). -1 (default) = the environment (not set
    // = 3 with the row class), 0..3 = the bits of the switch (tests and tools: used as given, with no row class
    // guard; the caller must have one row class for decode launches of 1..16 rows in force).
    void set_conf_rule(int flags) { conf_rule_cfg_ = flags < 0 ? -1 : (flags & 3); }
    int conf_rule() const { return conf_cfg_.flags; }
    // Values in force of the two rules for rounds on `runner`. When the runner does not have one row class for
    // decode launches of 1..16 rows (ModelRunner::one_row_class(): process switches, model, KV layout, device,
    // CUDA graphs): each value of INK4060_DRAFT_CONF_RULE from the environment is 0; the budget of 16 rows of
    // INK4060_SPEC_SMALL that came from the default is 0, and the one that came from the promotion of "1" is 1
    // (class kept, the meaning of "1" without the promotion). INK4060_SPEC_SMALL=16, mode 1 and the values of
    // set_spec_small / set_conf_rule have no guard.
    // Each call also sets the values that dspark_spec_counters() reports.
    int spec_small_for(const ModelRunner& runner) const;
    int conf_rule_for(const ModelRunner& runner) const;
    // Measurement tools only (ink4060_cli --spec-phases): rule of the rounds of 1..3 streams. mode -1 = the
    // configuration, 0 = the rules of today, 1 = the rule of INK4060_SPEC_SMALL (needs the mode at init), 2 = the
    // fixed draft counts ns[0..n-1] for rounds of exactly n streams (inside the buffers of the mode), 3 = as 1 with
    // the rows of rounds of 2 and 3 streams from the confidence of the drafter (needs bit 1 of
    // INK4060_DRAFT_CONF_RULE at init). With bit 0 of that switch, a 1-stream step uses the confidence rule in all
    // modes but 0 and but a fixed count for 1 stream.
    void set_small_override(int mode, const int* ns = nullptr, int n = 0) {
        small_override_ = mode;
        small_fixed_n_ = 0;
        if (mode == 2 && ns && n >= 1 && n <= 4) {
            small_fixed_n_ = n;
            for (int s = 0; s < n; ++s) small_fixed_ns_[s] = ns[s];
        }
    }
    void set_cuda_graph(bool enabled);
    bool cuda_graph_enabled() const { return use_cuda_graph_; }
    size_t draft_graph_num_nodes(int ns = 4) const;
    // Diagnostics (CLI --round-profile); null by default.
    void set_round_profiler(RoundProfiler* p) { rprof_ = p; }
    // Per-class eager profile of the fused 4-way draft (ModelRunner::multi_prof()); null = off.
    void set_multi_prof(MultiProf* p) { mprof_ = p; }

    // Manage per-sequence DSpark state (unbounded concurrent sequences via virtual local rings)
    void reset_seq(DSparkSeqState& dseq, int ctx_start = 0);
    void release_seq(DSparkSeqState& dseq);

    // Lightweight RAM-backed + Tier-2 SSD-backed DSpark Prefix Checkpoint Cache
    // (keeps DSpark ON for warm cached-prefix coding turns, RAM evictions, and full server restarts!)
    void attach_ssd_store(std::shared_ptr<SsdCacheStore> store) {
        ssd_writer_.drain();  // a checkpoint file in work belongs to the store of before
        ssd_store_ = std::move(store);
    }
    static uint64_t hash_prefix_tokens(const int32_t* tokens, size_t count);
    bool save_prefix_checkpoint(uint64_t prefix_hash, const DSparkSeqState& dseq,
                                size_t max_cache_bytes = 512ULL * 1024 * 1024,
                                int expected_ctx_len = -1,
                                const std::unordered_set<uint64_t>* protected_pack_ids = nullptr,
                                uint64_t protected_ckpt_hash = 0);
    bool restore_prefix_checkpoint(uint64_t prefix_hash, DSparkSeqState& dseq,
                                   int expected_ctx_len = -1);
    size_t prefix_cache_entries() const { return prefix_cache_.entries(); }
    // Counters of the INK4060_TURN_FAST paths of the checkpoint save and restore (any thread).
    DSparkTurnStats turn_stats() const;
    // Returns when the writer thread has no checkpoint file in work (INK4060_TURN_FAST bit 8).
    void drain_ssd_writes() { ssd_writer_.drain(); }

    // Ingest `count` target tap vectors [count, 4, C] (already on GPU in runner.d_tap_buf())
    // at absolute positions [pos0 .. pos0 + count - 1], storing context K/V into draft layers 0..2
    // and updating `dseq.f_rnn_bf16` from the final tap.
    bool ingest_context_taps(DSparkSeqState& dseq,
                             const __nv_bfloat16* d_taps_bf16,
                             int pos0,
                             int count,
                             bool update_f_rnn,
                             std::string* err = nullptr,
                             bool sync_after = true);

    // Run 3-layer bidirectional block-8 draft + `num_draft_steps` (1..7) sequential Markov head steps.
    // Outputs `num_draft_steps` draft token IDs (pass <= 0 or 7 for full 7).
    // When sp.temperature > 0 and out_draft_probs != nullptr, stores each step's probability vector.
    bool draft_block(DSparkSeqState& dseq,
                     int32_t anchor_token,
                     int pos_start,
                     const SamplingParams& sp,
                     std::vector<int32_t>& out_draft_tokens,
                     std::vector<std::vector<float>>* out_draft_probs = nullptr,
                     std::string* err = nullptr,
                     int num_draft_steps = 7,
                     float* out_conf = nullptr);

    // Convenience: one full speculative round (draft N tokens -> target verify N+1 -> exact rewind -> ingest accepted taps).
    // `fixed_draft_steps == 0` uses adaptive horizon in [3..7] based on rolling acceptance rate.
    bool speculative_step(ModelRunner& runner,
                          SequenceKvState& seq,
                          DSparkSeqState& dseq,
                          int32_t anchor_token,
                          const SamplingParams& sp,
                          std::vector<int32_t>& out_emitted_tokens,
                          DSparkStats* stats = nullptr,
                          std::string* err = nullptr,
                          int fixed_draft_steps = 0);

    // INK4060_SPEC_SMALL: the draft counts of a round of n = 2..3 greedy streams from the rule, or a fixed shape of
    // a measurement tool for n = 1..4 (false: ns is not changed, the rules of today). Updates the counters.
    // runner_cap = largest draft count of a stream that the runner of the round holds.
    // rule_ok = false: the rule of the mode is off for this round (no row class on the runner); a fixed shape of a
    // measurement tool still holds.
    // mode: -1 = the configuration (small_cfg_.mode), else the mode in force for the round (spec_small_for()).
    bool small_round_plan(DSparkSeqState* const* dseqs, const int* pos0s, int n, int* ns, int runner_cap, int mode = -1);
    bool trace_draft_confidence(int32_t anchor_token, int pos0, const std::vector<int32_t>& drafts, std::string* err);
    // Estimate and trace of one greedy stream after a round (all stream counts).
    void small_round_note(DSparkSeqState& d, int n, int s, int pos0, int ns, int acc_drafts, bool score, double round_ms);

    // Dual-Stream Fused Joint Drafting (2 x NS = 2 x 3 = 6 draft tokens).
    // Shares 340 MiB t_unembed_ and 3 x 51 MiB d_fold_q8_codes_ reads across both sequences!
    bool draft_block_pair(DSparkSeqState& dseqA,
                          int32_t anchorA,
                          int pos_startA,
                          std::vector<int32_t>& out_draft_tokensA,
                          int nsA,
                          DSparkSeqState& dseqB,
                          int32_t anchorB,
                          int pos_startB,
                          std::vector<int32_t>& out_draft_tokensB,
                          int nsB,
                          std::string* err = nullptr);

    // Dual-Stream Fused JointSpeculative Round (draft 3+3 -> verify 4+4=8 rows -> exact rewind -> ingest taps).
    bool speculative_step_pair(ModelRunner& runner,
                               SequenceKvState& seqA,
                               DSparkSeqState& dseqA,
                               int32_t anchorA,
                               const SamplingParams& spA,
                               std::vector<int32_t>& out_emittedA,
                               DSparkStats* statsA,
                               SequenceKvState& seqB,
                               DSparkSeqState& dseqB,
                               int32_t anchorB,
                               const SamplingParams& spB,
                               std::vector<int32_t>& out_emittedB,
                               DSparkStats* statsB,
                               std::string* err = nullptr);

    struct SpeculativeStreamItem {
        SequenceKvState* seq = nullptr;
        DSparkSeqState* dseq = nullptr;
        int32_t anchor = -1;
        SamplingParams sp{};
        std::vector<int32_t>* out_emitted = nullptr;
        DSparkStats* stats = nullptr;
        // Optional prompt + generated tokens, ending with `anchor`, for prompt-lookup (n-gram) drafting.
        const std::vector<int32_t>* history = nullptr;
    };

    // N-Way (2 <= num_streams <= 4) Fused Joint Drafting (N x multi_drafts() draft tokens: 12 by default, up to 28).
    // Shares 340 MiB t_unembed_ and 3 x 51 MiB d_fold_q8_codes_ reads across all active streams!
    bool draft_block_multi(DSparkSeqState* const* dseqs,
                           const int32_t* anchors,
                           const int* pos_starts,
                           std::vector<int32_t>* out_draft_tokens,
                           const int* ns_arr,
                           int num_streams,
                           std::string* err = nullptr,
                           float (*out_conf)[kSpecMaxDrafts] = nullptr);

    // N-Way (2 <= num_streams <= 4) Fused Joint Speculative Round (draft N*3 -> verify N*4<=16 rows -> rewind -> ingest taps).
    // With INK4060_SPEC_DEPTH=4..7 a stream has up to that many drafts (up to 32 verify rows): a fixed count with
    // INK4060_MULTI_NS, else the row allocator (spec_allocate) sets the count of each stream for each round.
    bool speculative_step_multi(ModelRunner& runner,
                                SpeculativeStreamItem* items,
                                int num_streams,
                                std::string* err = nullptr);

private:
    bool bind_weights(std::string* err);
    bool init_derived_weights(std::string* err);
    bool alloc_kv_and_scratch(int max_total_context_tokens, int max_prefill_chunk, int resident_local_slots, std::string* err);
    static constexpr int kDraftBatchStreams = 4;
    static bool draft_batch_layers();
    void enqueue_multi_layers_batched(int num_streams, bool use_meta,
                                      __nv_bfloat16* const* local_rings, const int* pos_starts,
                                      const int* eff_ns, const int* row_offs,
                                      DSparkSeqState* const* dseqs);
    void launch_linear(const __nv_bfloat16* x, const LoadedTensor* w,
                       __nv_bfloat16* out_bf16, float* out_fp32,
                       int rows, int N, int K) const;

    bool ensure_global_blocks(DSparkSeqState& dseq, int rel_tokens);
    __nv_bfloat16* pin_local_ring(DSparkSeqState& dseq);
    void upload_block_table(const DSparkSeqState& dseq);

    bool ready_ = false;
    const Ik4060ModelWeights* weights_ = nullptr;
    std::shared_ptr<CudaMemoryBackend> cuda_backend_;
    InklingConfig cfg_;
    MtpConfig mtp_;
    cudaStream_t stream_ = nullptr;
    size_t total_vram_bytes_ = 0;
    int max_prefill_chunk_ = 256;
    int max_blocks_ = 0;
    int global_window_ = 0;
    int window_seqs_ = 1;
    SpecModeState spec_mode_;                                 // bounded depth rule of the fused group
    int spec_fixed_override_ = -1;                            // set_spec_round_override()
    int spec_alloc_override_ = -1;
    int multi_drafts_cfg_ = 0;                                // set_multi_drafts()
    int multi_drafts_ = kDefaultMultiDraftsPerStream;         // in force after init()
    // INK4060_SPEC_SMALL (engine/draft_policy.hpp). markov_drafts_ sizes the Markov head (dspark_markov_rows),
    // stream_cap_ is the largest draft count of one stream in a fused round.
    int spec_small_cfg_ = -1;                                 // set_spec_small()
    bool small_needs_class_ = false;                          // mode 16 from the default or from the promotion of "1"
    int small_without_class_ = 0;                             // mode of a round without the row class then (1 for "1", else 0)
    SmallRoundCfg small_cfg_;                                 // mode 0 = off
    SmallRoundCfg small_cfg_kept_;                            // small_cfg_ with the mode small_without_class_
    int markov_drafts_ = kDefaultMultiDraftsPerStream;
    int stream_cap_ = kDefaultMultiDraftsPerStream;
    SpecModeState small_state_[4];                            // rule state of the rounds of 2 and of 3 streams
    int small_override_ = -1;                                 // set_small_override()
    int small_fixed_n_ = 0;
    int small_fixed_ns_[4] = {};
    float accept_prior_num_ = 0.0f, accept_prior_den_ = 0.0f; // decayed acceptance of all greedy streams (start estimate)
    FILE* spec_trace_ = nullptr;                              // INK4060_SPEC_TRACE
    // INK4060_DRAFT_CONF_RULE: with the rule on, each Markov step of a greedy draft has its own part of the top-1
    // scratch (block maxima), and the draft copies these parts to h_conf_vals_ when the caller asks.
    int conf_rule_cfg_ = -1;                                  // set_conf_rule()
    bool conf_needs_class_ = false;                           // the bits in force came from the environment
    ConfRuleCfg conf_cfg_;
    float* h_conf_vals_ = nullptr;                            // pinned, [draft positions of a round][blocks of 32 vocabulary rows]
    size_t h_conf_cap_ = 0;                                   // values that h_conf_vals_ holds
    void apply_global_window(DSparkSeqState& dseq);
    // Fused-round ingest of up to 4 streams with the rows of all streams gathered per layer (same per-row kernels,
    // same bits as ingest_context_taps per stream). *handled = false: not applicable, nothing done, use the loop.
    bool ingest_taps_multi(DSparkSeqState* const* dseqs, const __nv_bfloat16* const* taps, const int* pos0s,
                           const int* counts, int n, bool* handled, std::string* err);

    // Target shared weights
    const LoadedTensor* t_embed_ = nullptr;
    const LoadedTensor* t_embed_norm_ = nullptr;
    const LoadedTensor* t_unembed_ = nullptr;

    // DSpark mtp.* weights
    const LoadedTensor* t_fuse_weight_ = nullptr;
    const LoadedTensor* t_mask_embed_ = nullptr;
    const LoadedTensor* t_norm_ = nullptr;
    const LoadedTensor* t_mh_dflare_norm_ = nullptr;
    const LoadedTensor* t_mh_rnn_proj_w_ = nullptr;
    const LoadedTensor* t_mh_rnn_proj_b_ = nullptr;
    const LoadedTensor* t_mh_hidden_out_w_ = nullptr;
    const LoadedTensor* t_mh_hidden_out_b_ = nullptr;
    const LoadedTensor* t_mh_markov_w1_ = nullptr;
    std::vector<DSparkLayerWeights> layers_;

    // Derived weights on GPU
    float* d_fuse_alpha_ = nullptr;         // [4, 4] FP32
    int8_t* d_fold_q8_codes_ = nullptr;     // [VOCAB, rank]
    __half* d_fold_q8_sc_ = nullptr;        // [VOCAB, rank/32]
    float* d_fold_bias_ = nullptr;          // [VOCAB] FP32
    __nv_bfloat16* d_rnn_w_state_ = nullptr;// [3*rank, 2*rank] BF16
    __nv_bfloat16* d_rnn_w_ctx_ = nullptr;  // [3*rank, 2*C] BF16

    // Dynamic Global KV Pool for Layer 1 (paged 16-token Q8_0 blocks)
    uint8_t* d_global_kv_slab_ = nullptr;
    size_t global_block_bytes_ = 0;
    std::vector<int32_t> free_global_blocks_;

    // Resident Local SWA-1024 Ring slots for Layers 0 & 2 (multiplexed across arbitrary sequences)
    size_t local_ring_bytes_ = 0;
    std::vector<__nv_bfloat16*> resident_local_rings_;
    std::vector<DSparkSeqState*> resident_owners_;
    uint64_t lru_clock_ = 0;

    // Scratch slab & views
    uint8_t* scratch_slab_ = nullptr;
    size_t scratch_bytes_ = 0;
    __nv_bfloat16* d_ctx_norm_ = nullptr;           // [max_chunk, C]
    __nv_bfloat16* d_k_ctx_ = nullptr;              // [max_chunk, KV]
    __nv_bfloat16* d_v_ctx_ = nullptr;              // [max_chunk, KV]
    __nv_bfloat16* d_f_rnn_ = nullptr;              // alias for d_f_rnn_multi_[0]
    __nv_bfloat16* d_f_rnn_multi_[4] = {};          // [4][C]
    __nv_bfloat16* d_anchor_raw_ = nullptr;         // alias for d_anchor_raw_multi_[0]
    __nv_bfloat16* d_anchor_raw_multi_[4] = {};     // [4][C]
    __nv_bfloat16* d_blk_resid_ = nullptr;          // [8, C]
    __nv_bfloat16* d_blk_h_ = nullptr;              // [8, C]
    __nv_bfloat16* d_blk_q_ = nullptr;              // [8, Q]
    __nv_bfloat16* d_blk_k_ = nullptr;              // [8, KV]
    __nv_bfloat16* d_blk_v_ = nullptr;              // [8, KV]
    __nv_bfloat16* d_blk_attn_ = nullptr;           // [8, Q]
    __nv_bfloat16* d_blk_o_ = nullptr;              // [8, C]
    __nv_bfloat16* d_blk_gate_ = nullptr;           // [8, IM]
    __nv_bfloat16* d_blk_up_ = nullptr;             // [8, IM]
    __nv_bfloat16* d_blk_mlp_mid_ = nullptr;        // [8, IM]
    __nv_bfloat16* d_blk_mlp_out_ = nullptr;        // [8, C]
    float* d_part_o_ = nullptr;                     // [8 * H * kAttnMaxSplits * 128]
    float2* d_part_ml_ = nullptr;                   // [8 * H * kAttnMaxSplits]
    float* d_base_logits_ = nullptr;                // [dspark_markov_rows(markov_drafts_), VOCAB] (12 by default)
    __nv_bfloat16* d_markov_ctx_in_ = nullptr;      // [dspark_markov_rows(markov_drafts_), 2*C]
    float* d_markov_ctx_ = nullptr;                 // [dspark_markov_rows(markov_drafts_), 3*r]
    __nv_bfloat16* d_markov_in_ = nullptr;          // alias for d_markov_in_multi_[0]
    __nv_bfloat16* d_markov_in_multi_[4] = {};      // [4][2*r] ([state, w1])
    float* d_markov_raw_ = nullptr;                 // alias for d_markov_raw_multi_[0]
    float* d_markov_raw_multi_[4] = {};             // [4][3*r]
    __nv_bfloat16* d_markov_latent_ = nullptr;      // alias for d_markov_latent_multi_[0]
    __nv_bfloat16* d_markov_latent_multi_[4] = {};  // [4][r]
    float* d_step_bias_ = nullptr;                  // [VOCAB]
    float* d_step_logits_ = nullptr;                // [VOCAB]
    float* d_top1_val_ = nullptr;                   // [1]
    int32_t* d_top1_id_ = nullptr;                  // [1]
    int32_t* d_draft_ids_ = nullptr;                // alias for d_draft_ids_multi_[0]
    int32_t* d_draft_ids_multi_[4] = {};            // [4][8] ([0]=anchor, [1..7]=Markov greedy outputs)
    DecodeStepMeta* d_step_meta_ = nullptr;         // alias for d_step_meta_multi_[0]
    DecodeStepMeta* d_step_meta_multi_[4] = {};     // [4][1] (pos=pos_start, seq_len=ctx_start)
    int32_t* d_block_table_ = nullptr;              // alias for d_block_table_multi_[0]
    int32_t* d_block_table_multi_[4] = {};          // [4][max_blocks]

    // Host-pinned staging
    __nv_bfloat16* h_anchor_stage_ = nullptr;       // [4 * C]
    int32_t* h_top1_id_stage_ = nullptr;
    int32_t* h_draft_ids_stage_ = nullptr;          // [32]
    DecodeStepMeta* h_meta_stage_ = nullptr;        // [4]
    int32_t* h_block_table_stage_ = nullptr;        // [4 * max_blocks]

    // WDDM CUDA Graph per (resident_local_slot, NS in 1..7) for zero-sync greedy draft_block!
    bool use_cuda_graph_ = true;
    std::vector<std::array<std::unique_ptr<DecodeCudaGraph>, 8>> draft_graphs_;
    std::unordered_map<int, std::unique_ptr<DecodeCudaGraph>> draft_multi_graphs_;
    DSparkSeqState* last_f_rnn_owner_ = nullptr;
    RoundProfiler* rprof_ = nullptr;
    MultiProf* mprof_ = nullptr;

    // Lightweight host RAM LRU cache for warm cached-prefix DSpark restoration (engine/dspark_ckpt_glue.hpp)
    using PrefixCheckpoint = DSparkPrefixCheckpoint;
    DSparkCkptRamList prefix_cache_;
    std::shared_ptr<SsdCacheStore> ssd_store_;
    bool upload_prefix_checkpoint(const PrefixCheckpoint& ckpt, DSparkSeqState& dseq);
    // INK4060_TURN_FAST: the checkpoint copies with their pinned stage buffer and counters (ckpt_copier_), writer
    // thread of the checkpoint file (its job reads one entry of prefix_cache_: no entry is erased while a job is
    // in work) and its counters.
    bool write_checkpoint_file(SsdCacheStore& store, const PrefixCheckpoint& ckpt,
                               const std::unordered_set<uint64_t>* protected_pack_ids, uint64_t protected_ckpt_hash) const;
    DSparkCkptCopier ckpt_copier_;
    SingleSlotWriter ssd_writer_;
    std::atomic<uint64_t> ts_ssd_async_{0}, ts_ssd_sync_{0}, ts_ssd_async_failed_{0};
};

}  // namespace ink4060
