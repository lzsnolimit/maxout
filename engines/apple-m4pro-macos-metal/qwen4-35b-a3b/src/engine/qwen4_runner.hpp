#pragma once

#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "core/sampling.hpp"
#include "core/spec_draft.hpp"
#include "format/mlx_safetensors_loader.hpp"

#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct Qwen4RunnerConfig {
    int max_prefill_chunk = 512;
    int max_seq_len = 32768;  // per-stream QSA BF16 KV capacity (22.5 KiB/tok -> 32K = ~720 MiB/stream)
    bool enable_mtp = true;
};

// Per-sequence Hybrid State:
//  - 30 Gated DeltaNet layers: conv_state [3, 8192] BF16 + ssm_state [32, 128, 128] FP32 (61.4 MiB constant!)
//  - 10 QSA layers (+ optional MTP layer 0): BF16 K/V [max_seq_len, 2, 256] + raw/pooled indexer K
//  - Layer-1 PLE: token_history [2] + dilated conv_state [9, 8192] BF16
struct Qwen4StreamState {
    int seq_len = 0;
    int max_seq_len = 0;
    int mtp_seq_len = 0;

    // 30 GDN layers (indexed by linear_idx = 0..29)
    std::vector<bf16_t*> gdn_conv_state;  // each [3, 8192] BF16
    std::vector<float*> gdn_ssm_state;    // each [32, 128, 128] FP32

    // 10 QSA layers (indexed by qsa_idx = 0..9):
    //   Contiguous mode: qsa_k_cache / qsa_v_cache / qsa_idx_k_cache / qsa_pooled_k
    //   Paged mode (kv_pool != nullptr): pages + d_block_table + tiny 4-token qsa_idx_tail!
    Qwen4KvPool* kv_pool = nullptr;
    std::vector<int32_t> pages;             // physical page IDs owned/retained in kv_pool
    int32_t* d_block_table = nullptr;       // GPU-visible mirror [max_pages]
    int max_pages = 0;
    std::vector<bf16_t*> qsa_idx_tail;      // [10], each [4, 128] BF16 (10 KiB total/stream!)

    std::vector<bf16_t*> qsa_k_cache;       // each [max_seq_len, 2, 256] BF16 (contiguous mode only)
    std::vector<bf16_t*> qsa_v_cache;       // each [max_seq_len, 2, 256] BF16
    std::vector<bf16_t*> qsa_idx_k_cache;   // each [max_seq_len, 128] BF16
    std::vector<bf16_t*> qsa_pooled_k;      // each [max_seq_len / 4, 128] BF16
    std::vector<int> qsa_pooled_blocks;     // completed blocks pooled so far

    // Layer-1 PLE state
    int64_t ple_token_history[2] = {0, 0};  // last 2 tokens (initialized to eos_token_id)
    bf16_t* ple_conv_state = nullptr;       // [9, 8192] BF16

    // Optional Lightning MTP head cache (1 QSA layer) + last backbone pre-mixer hidden [8192] BF16
    bf16_t* mtp_k_cache = nullptr;
    bf16_t* mtp_v_cache = nullptr;
    bf16_t* mtp_idx_k_cache = nullptr;
    bf16_t* mtp_pooled_k = nullptr;
    int mtp_pooled_blocks = 0;
    int mtp_max_seq_len = 0;
    int mtp_warm_seq_pos = -1;  // exact seq_len at which mtp_k_cache + last_backbone_hidden are synced (-1 = cold)
    float mtp_acc_ema = 0.72f;  // unbiased step-0 MTP acceptance EMA (drives non-oscillating W=2..4 K scaling)
    bf16_t* last_backbone_hidden = nullptr; // [8192] BF16 (all 4 HC streams before final mixer!)
    // Lazy MTP KV catchup when accepted == K (eliminates extra post-verify metal_sync!)
    bool mtp_pending_fill = false;
    int32_t mtp_pending_fill_tok = 0;
    int mtp_pending_fill_pos = 0;
    bf16_t* mtp_pending_fill_hidden = nullptr; // [8192] BF16
    // Incremental zero-GPU-cost Suffix-Lookup drafter + active vocab chunk tracker
    SuffixDraftIndex suffix_index;

    // Backing single Metal shared slab per stream
    void* slab = nullptr;
    size_t slab_bytes = 0;

    Qwen4StreamState() = default;
    ~Qwen4StreamState();
    Qwen4StreamState(const Qwen4StreamState&) = delete;
    Qwen4StreamState& operator=(const Qwen4StreamState&) = delete;
    Qwen4StreamState(Qwen4StreamState&& o) noexcept;
    Qwen4StreamState& operator=(Qwen4StreamState&& o) noexcept;

    bool init(const Qwen4Config& cfg, int max_seq_len, bool with_mtp, std::string* err = nullptr);
    bool init_paged(const Qwen4Config& cfg, Qwen4KvPool* pool, int max_seq_len,
                    bool with_mtp, std::string* err = nullptr);
    bool is_paged() const { return kv_pool != nullptr; }
    bool ensure_pages_for(int target_seq_len, std::string* err = nullptr);
    bool snapshot_prefix(const Qwen4Config& cfg, const int32_t* tokens, int aligned_len,
                         HybridPrefixEntry& out_entry, std::string* err = nullptr) const;
    bool restore_prefix(const Qwen4Config& cfg, const HybridPrefixEntry& entry, std::string* err = nullptr);
    void reset(const Qwen4Config& cfg);
    void free_all();
};

struct PlainDecodeItem {
    Qwen4StreamState* state = nullptr;
    int32_t token_id = 0;
    SamplingParams sp{};
    int32_t* out_next_token = nullptr;
    std::vector<float>* out_logits = nullptr;
    const std::unordered_map<int32_t, int>* token_counts = nullptr;
};

struct MultiMtpDecodeItem {
    Qwen4StreamState* state = nullptr;
    int32_t anchor_token = 0;
    SamplingParams sp{};
    std::vector<int32_t>* out_emitted_tokens = nullptr;  // receives 1..1+K tokens
    const std::unordered_map<int32_t, int>* token_counts = nullptr;
    int max_draft_k = 0;  // 0 = uncapped (runner default), >=1 caps speculative drafts per stream
};

// Optional diagnostic hook: called synchronously with (tag, data_bf16, num_elems) when set.
using LayerTapFn = std::function<void(const std::string&, const bf16_t*, size_t)>;

class Qwen4Runner {
public:
    Qwen4Runner() = default;
    ~Qwen4Runner();

    Qwen4Runner(const Qwen4Runner&) = delete;
    Qwen4Runner& operator=(const Qwen4Runner&) = delete;

    bool init(const Qwen4Weights& weights, const Qwen4RunnerConfig& rcfg, std::string* err = nullptr);
    void shutdown();

    void set_layer_tap(LayerTapFn fn) { layer_tap_ = std::move(fn); }
    const Qwen4Config& config() const { return w_->cfg; }
    size_t scratch_bytes() const { return scratch_bytes_; }
    bool mtp_enabled() const { return rcfg_.enable_mtp && w_ && w_->mtp.present; }

    // Prefill tokens[0..num_tokens-1] into state.
    // If `sp != nullptr && sp->needs_host_sampling()`, samples `*out_next_token` via `sample_logits_host`.
    // Optional `lookahead_tokens[0..lookahead_T-1]` prefetches the next chunk's PLE embeddings on CPU+NVMe
    // in parallel while the GPU executes the current chunk!
    bool prefill(Qwen4StreamState& state,
                 const int32_t* tokens,
                 int num_tokens,
                 bool compute_logits,
                 int32_t* out_next_token,
                 std::vector<float>* out_last_logits = nullptr,
                 std::string* err = nullptr,
                 const SamplingParams* sp = nullptr,
                 const int32_t* lookahead_tokens = nullptr,
                 int lookahead_T = 0,
                 bool warm_mtp_kv = false);

    // Explicitly launch async PLE prefetch into the inactive double-buffer slot.
    void prefetch_ple_async(const int64_t prev_hist[2], const int32_t* tokens, int T);
    void wait_ple_prefetch();

    // Single-token plain decode (1-way).
    bool decode_step(Qwen4StreamState& state,
                     int32_t token_id,
                     const SamplingParams& sp,
                     int32_t* out_next_token,
                     std::vector<float>* out_logits = nullptr,
                     std::string* err = nullptr,
                     const std::unordered_map<int32_t, int>* token_counts = nullptr);

    // Multi-way (2..8) batched plain decode sharing all weight sweeps.
    static constexpr int kMaxMultiWays = 8;
    static constexpr int kMaxMultiVerifyRows = kMaxMultiWays * 2;
    static constexpr int kMaxMtpDraft = 8;
    bool decode_step_multi(PlainDecodeItem* items, int num_streams, std::string* err = nullptr);

    // Multi-way (2..8) batched Lightning MTP speculative decode (draft_k = 1, zero-backup read-only draft).
    // Shares all MTP layer-0, backbone verify (M = 2*W), and lm_head weight sweeps across all W streams.
    // Emits 1 token (reject, zero rollback) or 2 tokens (accept, tiny recurrent commit) per stream.
    bool mtp_decode_step_multi(MultiMtpDecodeItem* items, int num_streams, std::string* err = nullptr);

    // Native Lightning MTP / Hybrid Suffix-Lookup speculative step (1-way, draft_k in 1..4, suffix K<=8).
    // Uses zero-GPU-cost Suffix-Lookup when context matches, falling back seamlessly to fast active-chunk
    // mtp.layers.0, verifies K+1 tokens in one batched backbone sweep with zero-backup Verify-K kernels,
    // and guarantees mathematically exact greedy & stochastic rejection sampling!
    bool mtp_decode_step(Qwen4StreamState& state,
                         int32_t anchor_token,
                         int draft_k,
                         const SamplingParams& sp,
                         std::vector<int32_t>& out_emitted_tokens,
                         std::string* err = nullptr,
                         const std::unordered_map<int32_t, int>* token_counts = nullptr,
                         int max_spec_budget = 0);

private:
    bool forward_chunk_single(Qwen4StreamState& state,
                              const int32_t* tokens,
                              int T,
                              bool compute_logits,
                              int logits_rows,  // 1 = last row only, T = all rows (for MTP/spec verify)
                              bool capture_last_hidden,
                              std::string* err,
                              bool mtp_stash = false,
                              bool zero_backup_verify = false);

    bool forward_tree_single(Qwen4StreamState& state,
                             const int32_t* tree_toks,
                             int T,
                             const int* parent,
                             const int* depth,
                             const int (*tree_anc_slots)[4],
                             std::string* err);

    bool verify_and_commit_tree_single(Qwen4StreamState& state,
                                       int mtp_pos_saved,
                                       int primary_max_depth,
                                       int T,
                                       const int32_t* tree_toks,
                                       const int* parent,
                                       const int* depth,
                                       const int (*anc_slots)[4],
                                       std::vector<int32_t>& out_emitted_tokens,
                                       std::string* err);

    bool mtp_decode_step_tree(Qwen4StreamState& state,
                              int32_t anchor_token,
                              int tree_mode,
                              std::vector<int32_t>& out_emitted_tokens,
                              std::string* err);

    bool mtp_decode_step_multi_k(MultiMtpDecodeItem* items,
                                 int num_streams,
                                 int K,
                                 const bool* suf_hit,
                                 const int32_t suf_drafts[][8],
                                 bool all_suf_hit,
                                 std::string* err);

    void run_hc_block(const HyperConnectionWeights& hc,
                      bf16_t* hyper_io,
                      const bf16_t* pending_branch,
                      const float* pending_inj_w,
                      bool has_pending_write,
                      bf16_t* mixed_out,
                      float* next_inj_w_out,
                      bool has_inject,
                      int M);

    void run_moe_block(const MoeWeights& moe, const bf16_t* x_in, bf16_t* y_out, int M);

    void encode_mtp_kv_fill_batch(Qwen4StreamState& state,
                                  const bf16_t* first_hidden,
                                  const bf16_t* rest_hiddens,
                                  int count);

    void compute_ple_ngram_ids(const int64_t* prev_hist, const int32_t* tokens, int T,
                               int64_t* out_ids, int64_t* out_new_hist) const;

    const Qwen4Weights* w_ = nullptr;
    Qwen4RunnerConfig rcfg_{};
    LayerTapFn layer_tap_;

    // Layer index maps: layer_idx -> linear_idx (0..29) or qsa_idx (0..9)
    std::vector<int> layer_to_linear_;
    std::vector<int> layer_to_qsa_;

    // Pre-allocated Metal shared scratch slab
    void* scratch_slab_ = nullptr;
    size_t scratch_bytes_ = 0;

    // Scratch views (sized for M_max = max_prefill_chunk)
    int32_t* d_tokens_ = nullptr;         // [M_max]
    int32_t* d_argmax_ = nullptr;         // [16]
    int32_t* d_mtp_top2_ = nullptr;       // [16]
    float* d_mtp_margins_ = nullptr;      // [16]
    float* d_argmax_pv_ = nullptr;        // [16 * 64]
    int32_t* d_argmax_pi_ = nullptr;      // [8 * 64]
    bf16_t* d_hyper_ = nullptr;           // [M_max, 8192]
    bf16_t* d_normed_ = nullptr;          // [M_max, 8192]
    bf16_t* d_hc_fused_ = nullptr;        // [M_max, 260]
    bf16_t* d_mix_low_ = nullptr;         // [M_max, 256]
    bf16_t* d_mix_up_ = nullptr;          // [M_max, 8192]
    bf16_t* d_raw_inj_ = nullptr;         // [M_max, 4]
    float* d_inj_w_ = nullptr;            // [M_max, 4]
    bf16_t* d_mixed_ = nullptr;           // [M_max, 2048]
    bf16_t* d_branch_ = nullptr;          // [M_max, 2048]

    // PLE scratch (double-buffered d_ple_emb_ for async CPU+NVMe prefetch overlap!)
    bf16_t* d_ple_emb_[2] = {nullptr, nullptr}; // each [M_max, 2048]
    int active_ple_slot_ = 0;
    std::future<void> ple_prefetch_fut_;
    int ple_prefetch_slot_ = -1;
    int64_t ple_prefetch_hist_in_[2] = {0, 0};
    int64_t ple_prefetch_hist_out_[2] = {0, 0};
    std::vector<int32_t> ple_prefetch_tokens_;
    bf16_t* d_ple_keys_ = nullptr;        // [M_max, 8192]
    bf16_t* d_ple_vals_ = nullptr;        // [M_max, 2048]
    bf16_t* d_ple_gated_ = nullptr;       // [M_max, 8192]
    bf16_t* d_ple_nconv_ = nullptr;       // [M_max, 8192]

    // GDN / QSA shared attention scratch (aliased across mutually exclusive layer types!)
    bf16_t* d_proj_fused_ = nullptr;      // [M_max, 12352] (GDN in_proj_all or QSA qkv_idx_proj)
    bf16_t* d_qkv_ = nullptr;             // [M_max, 8192] (GDN mixed_qkv OR QSA q_proj_out)
    bf16_t* d_conv_out_ = nullptr;        // [M_max, 8192] (GDN conv_out)
    bf16_t* d_z_or_q_ = nullptr;          // [M_max, 4096] (GDN z OR QSA Q)
    bf16_t* d_y_or_gate_ = nullptr;       // [M_max, 4096] (GDN y OR QSA gate)
    bf16_t* d_a_or_k_ = nullptr;          // [M_max, 512]  (GDN a [32] OR QSA k [512])
    bf16_t* d_b_or_v_ = nullptr;          // [M_max, 512]  (GDN b [32] OR QSA v [512])
    bf16_t* d_attn_out_ = nullptr;        // [M_max, 4096] (QSA attn out before o_proj)
    float* d_g_ = nullptr;                // [M_max, 32]
    float* d_beta_ = nullptr;             // [M_max, 32]
    bf16_t* d_idx_qk_ = nullptr;          // [M_max, 640]
    bf16_t* d_idx_q_ = nullptr;           // [M_max, 512]
    bf16_t* d_idx_k_chunk_ = nullptr;     // [M_max + 4, 128] (paged raw indexer chunk scratch)
    float* d_idx_scores_ = nullptr;       // [M_max, max_seq_len / 4]
    int32_t* d_sel_blocks_ = nullptr;     // [M_max, 512]
    int32_t* d_bt_multi_ = nullptr;       // [8, max_bt_pages] (multi-stream block tables)
    int bt_stride_ = 0;
    float* d_qsa_part_o_ = nullptr;       // [8, 16, 16, 256] FP32 multi-stream Split-K scratch
    float* d_qsa_part_ml_ = nullptr;      // [8, 16, 16, 2]   FP32 multi-stream Split-K scratch

    // MoE scratch
    float* d_router_logits_ = nullptr;    // [M_max, 256]
    int32_t* d_topk_ids_ = nullptr;       // [M_max, 8]
    float* d_topk_w_ = nullptr;           // [M_max, 8]
    bf16_t* d_moe_inter_ = nullptr;       // [M_max * 8, 512]
    bf16_t* d_moe_down_ = nullptr;        // [M_max * 8, 2048] (for grouped MMA prefill)
    int32_t* d_moe_sorted_ = nullptr;     // [M_max * 8]
    int32_t* d_moe_offsets_ = nullptr;    // [257]
    int32_t* d_moe_tiles_ = nullptr;      // [max_tiles * 3]
    int32_t* d_moe_tile_cnt_ = nullptr;   // [1]
    bf16_t* d_sh_gate_up_ = nullptr;      // [M_max, 1024] (fused shared gate+up)
    bf16_t* d_sh_gate_ = nullptr;         // [M_max, 512]
    bf16_t* d_sh_up_ = nullptr;           // [M_max, 512]
    bf16_t* d_sh_out_ = nullptr;          // [M_max, 2048]
    bf16_t* d_sh_scalar_ = nullptr;       // [M_max, 1]

    // Logits scratch (up to kMaxMultiWays = 8 rows simultaneously)
    float* d_logits_ = nullptr;           // [8, vocab_size] FP32

    // MTP transactional rollback scratch (allocated only if MTP enabled)
    bf16_t* d_mtp_emb_ = nullptr;         // [8, 2048]
    bf16_t* d_mtp_hid_norm_ = nullptr;    // [8, 8192]
    bf16_t* d_mtp_proj_e_ = nullptr;      // [8, 2048]
    bf16_t* d_mtp_proj_h_ = nullptr;      // [8, 8192]
    bf16_t* d_mtp_hyper_ = nullptr;       // [8, 8192]
    bf16_t* d_mtp_backup_gdn_conv_ = nullptr; // [30, 3, 8192]
    float* d_mtp_backup_gdn_ssm_ = nullptr;   // [30, 32, 128, 128]
    bf16_t* d_mtp_backup_ple_conv_ = nullptr; // [9, 8192]
    // Zero-backbone-replay speculative rollback/commit stashes (K <= 8 rows of verify pass, ~7.8 MiB total)
    bf16_t* d_mtp_stash_gdn_qkv_ = nullptr;   // [30, 8, 8192]
    bf16_t* d_mtp_stash_gdn_conv_ = nullptr;  // [30, 8, 8192]
    float* d_mtp_stash_gdn_g_ = nullptr;      // [30, 8, 32]
    float* d_mtp_stash_gdn_beta_ = nullptr;   // [30, 8, 32]
    bf16_t* d_mtp_stash_ple_gated_ = nullptr; // [8, 8192]
    bf16_t* d_mtp_stash_ple_nconv_ = nullptr; // [8, 8192]
    bf16_t* d_mtp_stash_qsa_ik_ = nullptr;    // [10, 16, 128]
    bf16_t* d_tree_pk_new_ = nullptr;         // [8, 128] (per-node new indexer block for Tree QSA)
    // Multi-way batched MTP / Multi-Suffix-K (M <= 16) commit stashes (~16 MiB total, ZERO GDN backup!)
    bf16_t* d_multi_mtp_gdn_qkv_ = nullptr;   // [30, 16, 8192]
    bf16_t* d_multi_mtp_gdn_conv_ = nullptr;  // [30, 16, 8192]
    float* d_multi_mtp_gdn_g_ = nullptr;      // [30, 16, 32]
    float* d_multi_mtp_gdn_beta_ = nullptr;   // [30, 16, 32]
    bf16_t* d_multi_mtp_ple_gated_ = nullptr; // [16, 8192]
    bf16_t* d_multi_mtp_ple_nconv_ = nullptr; // [16, 8192]
    bf16_t* d_multi_mtp_qsa_tail_ = nullptr;  // [10, 8, 12, 128]
    bf16_t* d_multi_mtp_hyper_ = nullptr;     // [8, 8192]
};

}  // namespace qwen4
