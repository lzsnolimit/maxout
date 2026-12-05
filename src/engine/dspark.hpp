#pragma once

#include "engine/ink4060_ops.hpp"
#include "cache/ssd_cache.hpp"
#include "core/config.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/model_runner.hpp"
#include "format/ik4060_loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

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
#if defined(INK4060_BACKEND_METAL)
    int adaptive_draft_steps = 2;      // dynamic verify horizon in [1..7] (Metal starts tight at 2)
    float ema_accepted = 1.2f;         // exponential moving average of accepted drafts/round
#else
    int adaptive_draft_steps = 4;      // dynamic verify horizon in [3..7] (default starts at 4 -> verify 5)
    float ema_accepted = 2.0f;         // exponential moving average of accepted drafts/round
#endif
    // Fused-path (2-4 way) per-stream draft length. Chain acceptance estimates p = num/den (decayed counts of
    // accepted drafts and of rejections) for DSpark drafts and for prompt-lookup (n-gram) drafts.
    float ds_acc_num = 3.0f, ds_acc_den = 4.0f;
    float ng_acc_num = 1.4f, ng_acc_den = 2.0f;
    int multi_ns = 3;                  // current fused draft length (1..3)
    int plain_skip_rounds = 0;         // adaptive ns=0 plain rounds remaining before next DSpark probe
    int cc_misses = 0;                 // ContextCopy consecutive zero-accept rounds
    int cc_quiet = 0;                  // ContextCopy quiet cycles remaining after repeated misses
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
              std::shared_ptr<MemoryBackend> cuda_backend,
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
    void set_cuda_graph(bool enabled);
    bool cuda_graph_enabled() const { return use_cuda_graph_; }
    size_t draft_graph_num_nodes(int ns = 4) const;
    // Diagnostics (CLI --round-profile); null by default.
    void set_round_profiler(RoundProfiler* p) { rprof_ = p; }

    // Manage per-sequence DSpark state (unbounded concurrent sequences via virtual local rings)
    void reset_seq(DSparkSeqState& dseq, int ctx_start = 0);
    void release_seq(DSparkSeqState& dseq);

    // Lightweight RAM-backed + Tier-2 SSD-backed DSpark Prefix Checkpoint Cache
    // (keeps DSpark ON for warm cached-prefix coding turns, RAM evictions, and full server restarts!)
    void attach_ssd_store(std::shared_ptr<SsdCacheStore> store) { ssd_store_ = std::move(store); }
    static uint64_t hash_prefix_tokens(const int32_t* tokens, size_t count);
    bool save_prefix_checkpoint(uint64_t prefix_hash, const DSparkSeqState& dseq,
                                size_t max_cache_bytes = 512ULL * 1024 * 1024,
                                int expected_ctx_len = -1,
                                const std::unordered_set<uint64_t>* protected_pack_ids = nullptr,
                                uint64_t protected_ckpt_hash = 0);
    bool restore_prefix_checkpoint(uint64_t prefix_hash, DSparkSeqState& dseq,
                                   int expected_ctx_len = -1);
    size_t prefix_cache_entries() const { return prefix_cache_map_.size(); }

    // Ingest `count` target tap vectors [count, 4, C] (already on GPU in runner.d_tap_buf())
    // at absolute positions [pos0 .. pos0 + count - 1], storing context K/V into draft layers 0..2
    // and updating `dseq.f_rnn_bf16` from the final tap.
    bool ingest_context_taps(DSparkSeqState& dseq,
                             const bf16_t* d_taps_bf16,
                             int pos0,
                             int count,
                             bool update_f_rnn,
                             std::string* err = nullptr,
                             bool sync_after = true,
                             int stream_slot = -1);

    // Batched 1-token tap ingest for N (1..4) concurrent streams after ModelRunner::decode_step_multi(..., collect_taps=true).
    // Keeps every stream's DSpark KV + f_rnn bit-exact at ~0.2 ms cost so ns=0 plain rounds can switch back seamlessly.
    bool ingest_multi_taps_1tok(ModelRunner& runner,
                                DSparkSeqState* const* dseqs,
                                const int* pos0s,
                                int num_streams,
                                std::string* err = nullptr,
                                bool sync_after = true);

    // Batched variable-length tap ingest for N (1..4) concurrent streams after ModelRunner::prefill_multi(..., collect_taps=true).
    bool ingest_multi_taps_variable(ModelRunner& runner,
                                    DSparkSeqState* const* dseqs,
                                    const int* pos0s,
                                    const int* counts,
                                    int num_streams,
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
                     bool sync_d2h = true);

    // Convenience: one full speculative round (draft N tokens -> target verify N+1 -> exact rewind -> ingest accepted taps).
    // `fixed_draft_steps == 0` uses adaptive horizon in [3..7] (Metal [1..7]) based on rolling acceptance rate.
    // When `history != nullptr` and greedy, ContextCopy may propose zero-GPU-cost drafts (verified by target).
    bool speculative_step(ModelRunner& runner,
                          SequenceKvState& seq,
                          DSparkSeqState& dseq,
                          int32_t anchor_token,
                          const SamplingParams& sp,
                          std::vector<int32_t>& out_emitted_tokens,
                          DSparkStats* stats = nullptr,
                          std::string* err = nullptr,
                          int fixed_draft_steps = 0,
                          const std::vector<int32_t>* history = nullptr);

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

    // N-Way (2 <= num_streams <= 4) Fused Joint Drafting (N x 3 <= 12 draft tokens).
    // Shares 340 MiB t_unembed_ and 3 x 51 MiB d_fold_q8_codes_ reads across all active streams!
    bool draft_block_multi(DSparkSeqState* const* dseqs,
                           const int32_t* anchors,
                           const int* pos_starts,
                           std::vector<int32_t>* out_draft_tokens,
                           const int* ns_arr,
                           int num_streams,
                           std::string* err = nullptr);

    // N-Way (2 <= num_streams <= 4) Fused Joint Speculative Round (draft N*3 -> verify N*4<=16 rows -> rewind -> ingest taps).
    // Optional `max_ns_override > 0` caps per-stream draft length (e.g. from empirical BatchPolicy).
    bool speculative_step_multi(ModelRunner& runner,
                                SpeculativeStreamItem* items,
                                int num_streams,
                                std::string* err = nullptr,
                                int max_ns_override = 0);

private:
    bool bind_weights(std::string* err);
    bool init_derived_weights(std::string* err);
    bool alloc_kv_and_scratch(int max_total_context_tokens, int max_prefill_chunk, int resident_local_slots, std::string* err);
    static constexpr int kDraftBatchStreams = 4;
    static bool draft_batch_layers();
    void enqueue_multi_layers_batched(int num_streams, bool use_meta,
                                      bf16_t* const* local_rings, const int* pos_starts,
                                      const int* eff_ns, const int* row_offs,
                                      DSparkSeqState* const* dseqs);
    void launch_linear(const bf16_t* x, const LoadedTensor* w,
                       bf16_t* out_bf16, float* out_fp32,
                       int rows, int N, int K) const;

    bool ensure_global_blocks(DSparkSeqState& dseq, int rel_tokens);
    bf16_t* pin_local_ring(DSparkSeqState& dseq);
    void upload_block_table(const DSparkSeqState& dseq, int stream_slot = 0);
    bool flush_pending_f_rnn_and_stage(const DSparkSeqState* keep_owner,
                                       bool need_stage_sync,
                                       std::string* err = nullptr);

    bool ready_ = false;
    const Ik4060ModelWeights* weights_ = nullptr;
    std::shared_ptr<MemoryBackend> cuda_backend_;
    InklingConfig cfg_;
    MtpConfig mtp_;
    DeviceStreamHandle stream_ = nullptr;
    size_t total_vram_bytes_ = 0;
    int max_prefill_chunk_ = 256;
    int max_blocks_ = 0;
    int global_window_ = 0;
    int window_seqs_ = 1;
    void apply_global_window(DSparkSeqState& dseq);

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
    fp16_t* d_fold_q8_sc_ = nullptr;        // [VOCAB, rank/32]
    float* d_fold_bias_ = nullptr;          // [VOCAB] FP32
    bf16_t* d_rnn_w_state_ = nullptr;// [3*rank, 2*rank] BF16
    bf16_t* d_rnn_w_ctx_ = nullptr;  // [3*rank, 2*C] BF16

    // Dynamic Global KV Pool for Layer 1 (paged 16-token Q8_0 blocks)
    uint8_t* d_global_kv_slab_ = nullptr;
    size_t global_block_bytes_ = 0;
    std::vector<int32_t> free_global_blocks_;

    // Resident Local SWA-1024 Ring slots for Layers 0 & 2 (multiplexed across arbitrary sequences)
    size_t local_ring_bytes_ = 0;
    std::vector<bf16_t*> resident_local_rings_;
    std::vector<DSparkSeqState*> resident_owners_;
    uint64_t lru_clock_ = 0;

    // Scratch slab & views
    uint8_t* scratch_slab_ = nullptr;
    size_t scratch_bytes_ = 0;
    bf16_t* d_ctx_norm_ = nullptr;           // [max_chunk, C]
    bf16_t* d_k_ctx_ = nullptr;              // [max_chunk, KV]
    bf16_t* d_v_ctx_ = nullptr;              // [max_chunk, KV]
    bf16_t* d_f_rnn_ = nullptr;              // alias for d_f_rnn_multi_[0]
    bf16_t* d_f_rnn_multi_[4] = {};          // [4][C]
    bf16_t* d_anchor_raw_ = nullptr;         // alias for d_anchor_raw_multi_[0]
    bf16_t* d_anchor_raw_multi_[4] = {};     // [4][C]
    bf16_t* d_blk_resid_ = nullptr;          // [8, C]
    bf16_t* d_blk_h_ = nullptr;              // [8, C]
    bf16_t* d_blk_q_ = nullptr;              // [8, Q]
    bf16_t* d_blk_k_ = nullptr;              // [8, KV]
    bf16_t* d_blk_v_ = nullptr;              // [8, KV]
    bf16_t* d_blk_attn_ = nullptr;           // [8, Q]
    bf16_t* d_blk_o_ = nullptr;              // [8, C]
    bf16_t* d_blk_gate_ = nullptr;           // [8, IM]
    bf16_t* d_blk_up_ = nullptr;             // [8, IM]
    bf16_t* d_blk_mlp_mid_ = nullptr;        // [8, IM]
    bf16_t* d_blk_mlp_out_ = nullptr;        // [8, C]
    float* d_part_o_ = nullptr;                     // [8 * H * kAttnMaxSplits * 128]
    DeviceFloat2* d_part_ml_ = nullptr;                   // [8 * H * kAttnMaxSplits]
    float* d_base_logits_ = nullptr;                // [12, VOCAB]
    bf16_t* d_markov_ctx_in_ = nullptr;      // [12, 2*C]
    float* d_markov_ctx_ = nullptr;                 // [12, 3*r]
    bf16_t* d_markov_in_ = nullptr;          // alias for d_markov_in_multi_[0]
    bf16_t* d_markov_in_multi_[4] = {};      // [4][2*r] ([state, w1])
    float* d_markov_raw_ = nullptr;                 // alias for d_markov_raw_multi_[0]
    float* d_markov_raw_multi_[4] = {};             // [4][3*r]
    bf16_t* d_markov_latent_ = nullptr;      // alias for d_markov_latent_multi_[0]
    bf16_t* d_markov_latent_multi_[4] = {};  // [4][r]
    float* d_step_bias_ = nullptr;                  // [VOCAB]
    float* d_step_logits_ = nullptr;                // [VOCAB]
    float* d_top1_val_ = nullptr;                   // [1]
    int32_t* d_top1_id_ = nullptr;                  // [1]
    int32_t* d_draft_ids_ = nullptr;                // alias for d_draft_ids_multi_[0]
    int32_t* d_draft_ids_multi_[4] = {};            // [4][8] ([0]=anchor, [1..7]=Markov greedy outputs)
    ops::DecodeStepMeta* d_step_meta_ = nullptr;         // alias for d_step_meta_multi_[0]
    ops::DecodeStepMeta* d_step_meta_multi_[4] = {};     // [4][1] (pos=pos_start, seq_len=ctx_start)
    int32_t* d_block_table_ = nullptr;              // alias for d_block_table_multi_[0]
    int32_t* d_block_table_multi_[4] = {};          // [4][max_blocks]

    // Host-pinned staging
    bf16_t* h_anchor_stage_ = nullptr;       // [4 * C]
    int32_t* h_top1_id_stage_ = nullptr;
    int32_t* h_draft_ids_stage_ = nullptr;          // [32]
    ops::DecodeStepMeta* h_meta_stage_ = nullptr;        // [4]
    int32_t* h_block_table_stage_ = nullptr;        // [4 * max_blocks]

    // WDDM CUDA Graph per (resident_local_slot, NS in 1..7) for zero-sync greedy draft_block!
    bool use_cuda_graph_ = true;
    std::vector<std::array<std::unique_ptr<DecodeCudaGraph>, 8>> draft_graphs_;
    std::unordered_map<int, std::unique_ptr<DecodeCudaGraph>> draft_multi_graphs_;
    DSparkSeqState* last_f_rnn_owner_ = nullptr;
    const DSparkSeqState* last_bt0_owner_ = nullptr;
    int last_bt0_ctx_start_ = -1;
    size_t last_bt0_nblocks_ = 0;
    bool last_ingest_async_ = false;
    RoundProfiler* rprof_ = nullptr;

    // Lightweight host RAM LRU cache for warm cached-prefix DSpark restoration
    struct PrefixCheckpoint {
        uint64_t hash = 0;
        int ctx_start = 0;
        int ctx_len = 0;
        size_t total_bytes = 0;
        std::vector<uint16_t> f_rnn_bf16;
        std::vector<uint8_t> local_rings;
        std::vector<uint8_t> global_blocks_data;
    };
    std::list<PrefixCheckpoint> prefix_cache_lru_;
    std::unordered_map<uint64_t, std::list<PrefixCheckpoint>::iterator> prefix_cache_map_;
    size_t prefix_cache_bytes_ = 0;
    std::shared_ptr<SsdCacheStore> ssd_store_;
    bool upload_prefix_checkpoint(const PrefixCheckpoint& ckpt, DSparkSeqState& dseq);
};

}  // namespace ink4060
