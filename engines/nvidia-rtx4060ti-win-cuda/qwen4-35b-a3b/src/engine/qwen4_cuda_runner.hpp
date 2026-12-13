#pragma once

#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "engine/cuda_graph.hpp"
#include "format/exl3_loader.hpp"
#include "format/ple_nvme_reader.hpp"
#include "kernels/qwen4_ops.cuh"
#include "maxout/sampling.hpp"
#include "maxout/spec_draft.hpp"

#include <algorithm>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct MtpPhaseTimingMs {
    double draft = 0.0;
    double verify = 0.0;
    double mtp_kv = 0.0;
    double commit = 0.0;
    int rounds = 0;
    int emitted = 0;
    int suffix_rounds = 0;
};

struct NodeTimingMs {
    double embed = 0.0;
    double ple_nvme = 0.0;
    double ple_gpu = 0.0;
    double hc = 0.0;
    double gdn_proj = 0.0;
    double gdn_rec = 0.0;
    double qsa_proj = 0.0;
    double qsa_attn = 0.0;
    double qsa_idx = 0.0;  // part of qsa_attn (indexer score + top-k select)
    double moe_router = 0.0;
    double moe_routed = 0.0;
    double moe_shared = 0.0;
    double lm_head = 0.0;
    int steps = 0;

    double total() const {
        return embed + ple_nvme + ple_gpu + hc + gdn_proj + gdn_rec +
               qsa_proj + qsa_attn + moe_router + moe_routed + moe_shared + lm_head;
    }
};

// =============================================================================
// Qwen4CudaRunner: Native Ada sm_89 Qwen4-35B-A3B Inference Runner
// =============================================================================
// Targets:
//   - 0 MiB Host RAM weight offload (all text + MTP weights in flat GPU slab)
//   - 0 MiB permanent Vision VRAM (Lazy Vision)
//   - 0 MiB PLE VRAM & 0 MiB OS RAM cache (Direct-NVMe IOCP streaming)
//   - >= 300,032-token full-VRAM k4v4 Paged KV pool (0 historical raw_k!)
class Qwen4CudaRunner {
public:
    static constexpr int kMaxSlots = 4;

    struct SlotCheckpoint {
        int seq_pos = 0;
        int mtp_seq_pos = 0;
        bool has_mtp_prev_streams = false;
        int32_t ple_token_hist[2] = {248044, 248044};
        std::vector<int32_t> pages;
        std::vector<float> gdn_ssm;          // [30 * 32 * 128 * 128] FP32
        std::vector<uint16_t> gdn_conv;      // [30 * 8192 * 3] FP16
        std::vector<uint16_t> ple_conv;      // [9 * 8192] FP16
        std::vector<uint16_t> qsa_tail;      // [11 * 4 * 128] FP16
        std::vector<float> mtp_prev_streams; // [8192] FP32
        std::vector<uint8_t> mtp_kv_k;       // Warm MTP K ring slice (<= 288 KiB)
        std::vector<uint8_t> mtp_kv_v;       // Warm MTP V ring slice (<= 288 KiB)
        size_t host_bytes() const {
            return gdn_ssm.size() * sizeof(float) +
                   gdn_conv.size() * sizeof(uint16_t) +
                   ple_conv.size() * sizeof(uint16_t) +
                   qsa_tail.size() * sizeof(uint16_t) +
                   mtp_prev_streams.size() * sizeof(float) +
                   mtp_kv_k.size() +
                   mtp_kv_v.size();
        }
    };

    Qwen4CudaRunner() = default;
    ~Qwen4CudaRunner();

    Qwen4CudaRunner(const Qwen4CudaRunner&) = delete;
    Qwen4CudaRunner& operator=(const Qwen4CudaRunner&) = delete;

    // kv_capacity_tokens <= 0 auto-sizes KV pool to stay <= 15.50 GiB VRAM (300K for 1-slot, ~268K for 4-slot).
    // Call before init(). QWEN4_PREFILL_WIDE=1 in the environment has the same effect.
    void set_prefill_wide(bool v) { prefill_wide_ = v; }
    bool prefill_wide() const { return prefill_wide_; }
    int prefill_chunk_cap() const { return pf_cap_; }
    bool init(
        const std::string& model_dir,
        int kv_capacity_tokens = 300032,
        bool load_mtp = true,
        int max_chunk = 128,
        std::string* err = nullptr,
        int max_slots = 1
    );
    void shutdown();

    void reset_sequence();
    void reset_slot(int slot_id);
    bool bind_slot(int slot_id);
    int active_slot() const { return active_slot_; }
    // Host-side counters of the slot table (read by the server status).
    struct ServingCounters {
        uint64_t suffix_sync_copies = 0;          // deep copies of a suffix index (legacy slot sync only)
        uint64_t single_graph_invalidations = 0;  // single-stream graph sets dropped because the slot changed
    };
    const ServingCounters& serving_counters() const { return serving_counters_; }
    int max_slots() const { return max_slots_; }
    int slot_seq_pos(int slot_id) const;
    int slot_mtp_seq_pos(int slot_id) const;
    void seed_slot_suffix(int slot_id, const int32_t* tokens, int count);

    // Exact bit-identical CoW prefix checkpoint export & restore (QSA pages retained CoW, GDN/PLE states exact FP32/FP16).
    bool export_slot_checkpoint(int slot_id, SlotCheckpoint& out, std::string* err = nullptr);
    bool restore_slot_checkpoint(int slot_id, const SlotCheckpoint& ckpt, std::string* err = nullptr);
    void release_checkpoint(SlotCheckpoint& ckpt);

    // Wave S3: Persistent Tier-3 SSD Hybrid Prefix Checkpoints (atomic file write + IEEE CRC32 + model fingerprint).
    struct SsdCheckpointPayload {
        std::vector<int32_t> tokens;
        SlotCheckpoint ckpt;  // pages cleared (no VRAM pin while queued for async disk write)
        std::vector<uint8_t> qsa_k;
        std::vector<uint8_t> qsa_v;
        std::vector<uint8_t> qsa_pk;
        uint64_t model_fingerprint = 0;
        uint32_t num_pages = 0;
        uint32_t num_trunk_qsa = 0;
        uint32_t kv_page_bytes = 0;
        uint32_t pk_page_bytes = 0;
        uint32_t mtp_ring_stride = 0;
    };

    uint64_t model_fingerprint() const { return model_fingerprint_; }
    static uint64_t hash_tokens_fnv1a(const int32_t* tokens, size_t count);
    bool snapshot_checkpoint_for_ssd(
        const SlotCheckpoint& ckpt,
        const std::vector<int32_t>& tokens,
        SsdCheckpointPayload& out,
        std::string* err = nullptr
    );
    static uint64_t estimate_ssd_checkpoint_bytes(const SsdCheckpointPayload& snap);
    static bool write_ssd_checkpoint_file(
        const SsdCheckpointPayload& snap,
        const std::string& path,
        size_t* out_file_bytes = nullptr,
        std::string* err = nullptr
    );
    static bool peek_ssd_checkpoint_file(
        const std::string& path,
        uint64_t expected_fingerprint,
        std::vector<int32_t>& out_tokens,
        uint64_t& out_file_bytes,
        std::string* err = nullptr
    );
    bool load_ssd_checkpoint_to_slot(
        int slot_id,
        const std::string& path,
        SlotCheckpoint* out_promote_ckpt = nullptr,
        std::string* err = nullptr,
        bool* out_file_invalid = nullptr
    );

    // Wave S1: Fused W-way Plain 1-token-per-stream decode (W in 1..4, M=W, CUDA-Graphed, exact parity vs 1W!)
    bool forward_batch_plain_w(
        const int* slot_ids,
        const int32_t* tokens,
        int W,
        int32_t* out_next_tokens,
        std::vector<uint16_t>* out_logits_per_stream = nullptr,
        std::string* err = nullptr
    );

    // Wave S1/S2: Fused W-way 100% Lossless 1207 MTP Speculative Decode (dynamic W*(K+1)<=16 + Suffix!)
    bool decode_mtp_batch_w_round(
        const int* slot_ids,
        const int32_t* current_tokens,
        int W,
        std::vector<int32_t>* out_emitted_per_stream,
        int* out_accepted_per_stream,
        std::string* err = nullptr,
        int k_draft_override = 0
    );

    // Wave S4: Fused W-way Exact Lossless Stochastic 1207 MTP Speculative Decode (temperature > 0 & penalties!)
    bool decode_mtp_batch_w_sampled_round(
        const int* slot_ids,
        const int32_t* current_tokens,
        const maxout::SamplingParams* sp_per_stream,
        const uint64_t* step_salt_per_stream,
        const std::unordered_map<int32_t, int>* const* token_counts_per_stream,
        int W,
        std::vector<int32_t>* out_emitted_per_stream,
        int* out_accepted_per_stream,
        std::string* err = nullptr,
        int k_draft_override = 0
    );

    // Forward `tokens[0..T-1]` at sequence position `pos_offset`, updating KV/GDN/PLE states.
    // Returns greedy argmax next token ID for the last token, and optionally copies full FP16
    // logits [vocab_size] to `out_last_logits_f16`.
    bool forward_tokens(
        const int32_t* tokens,
        int T,
        int32_t& out_next_token,
        std::vector<uint16_t>* out_last_logits_f16 = nullptr,
        bool profile_nodes = false,
        std::string* err = nullptr,
        bool fill_mtp_kv = false,
        int lookahead_tokens = 0
    );
    // `lookahead_tokens` > 0: `tokens[T .. T + lookahead_tokens)` are the tokens of the next prefill call of this
    // slot. The PLE rows of these tokens are read from the SSD in the background while this call computes, so the
    // next call does not wait for the SSD. The next call uses the result only if its tokens, position and PLE
    // history are the same; if not, it reads its rows as before.
    uint64_t ple_lookahead_hits() const { return ple_lookahead_hits_; }
    uint64_t ple_lookahead_misses() const { return ple_lookahead_misses_; }

    // MTP tail fill for prefill. The MTP KV ring of a slot keeps only the last `mtp_ring_tokens()` prompt pairs.
    // A prefill call with fill_mtp_kv = true skips the MTP KV write of each prompt token whose absolute sequence
    // position is below `abs_seq_pos`; the MTP position still advances, so the ring content at the end is the same
    // when the caller keeps the last ring of tokens before each point where decode or a checkpoint can start.
    // 0 (default) fills every token.
    void set_mtp_fill_from(int abs_seq_pos) { mtp_fill_from_abs_ = std::max(0, abs_seq_pos); }
    int mtp_ring_tokens() const { return mtp_ring_stride_; }
    uint64_t mtp_fill_skipped_tokens() const { return mtp_fill_skipped_tokens_; }

    // Native 1207 MTP K-draft linear speculative decoding round (produces 1..K+1 exact greedy tokens).
    // Returns number of emitted tokens in `out_emitted` and updates `accepted_drafts` / `proposed_drafts`.
    bool decode_mtp_round(
        int32_t current_token,
        int k_draft,
        std::vector<int32_t>& out_emitted,
        int& accepted_drafts,
        std::string* err = nullptr
    );

    // Wave D9: 100% Lossless Adaptive Confidence-Gated T in {5, 7, 9} Batched-Beam Tree (0 extra VRAM!)
    bool decode_mtp_adapt_tree_round(
        int32_t current_token,
        std::vector<int32_t>& out_emitted,
        int& accepted_drafts,
        std::string* err = nullptr
    );

    // Wave D8: 100% Lossless Adaptive Parallel-Beam Speculative Tree Verify (T=13 or T=9, 0 extra VRAM!)
    bool decode_mtp_tree_round(
        int32_t current_token,
        std::vector<int32_t>& out_emitted,
        int& accepted_drafts,
        std::string* err = nullptr,
        int tree_t = 13
    );

    // Diagnostic: run a short prompt and print per-checkpoint RMS/first-4 values for layer-by-layer parity.
    bool debug_dump_layers(const int32_t* tokens, int T, std::string* err = nullptr);

    int seq_pos() const { return seq_pos_; }
    const Qwen4Config& config() const { return cfg_; }
    const Qwen4Exl3Weights& weights() const { return weights_; }
    const Qwen4CudaKvPool& kv_pool() const { return kv_pool_; }
    const PleNvmeReader& ple_reader() const { return ple_reader_; }
    PleNvmeReader& ple_reader_mut() { return ple_reader_; }
    const NodeTimingMs& node_timing() const { return timing_; }
    void reset_node_timing() { timing_ = NodeTimingMs{}; }
    void set_profile_mtp(bool enable) { profile_mtp_ = enable; }
    // Counters of the early PLE read: draft tokens whose rows were read while the draft ran (early) and behind
    // layer 0 of the verify pass (late).
    struct PleEarlyStats {
        uint64_t rounds = 0;
        uint64_t early_tokens = 0;
        uint64_t late_tokens = 0;
    };
    const PleEarlyStats& ple_early_stats() const { return ple_early_stats_; }
    bool ple_early_read() const { return ple_early_read_; }
    int graph_fork() const { return graph_fork_.load(std::memory_order_relaxed); }
    // Test and diagnosis: change the mask at run time (all captured graphs are dropped). False: the mask is not in force.
    bool set_graph_fork(int mask);
    uint64_t fork_regions() const { return fork_regions_.load(std::memory_order_relaxed); }
    uint64_t fork_faults() const { return fork_faults_.load(std::memory_order_relaxed); }
    const MtpPhaseTimingMs& mtp_timing() const { return mtp_timing_; }
    void reset_mtp_timing() { mtp_timing_ = MtpPhaseTimingMs{}; }

private:
    bool alloc_state_and_scratch(std::string* err);
    bool ensure_pages_for(int target_len, std::string* err);
    bool ensure_pages_for_slot(int slot_id, int target_len, std::string* err);
    void sync_active_slot_to_table();
    void sync_table_to_active_slot();
    void invalidate_single_stream_graphs();
    void emit_multi_w_embed_and_layer0(int W, int T_w);
    void emit_multi_w_layers1_to_end(int W, int T_w, bool save_spec_gdn);
    void emit_multi_w_mtp_draft_chain(int W, int K);
    void emit_multi_w_mtp_draft_chain_sampled(int W, int K);
    void emit_draft_mirror_copy(const int32_t* d_tokens, int first, int count, int mirror_base);
    void reset_draft_mirror(int first, int count);
    bool draft_mirror_ready(int first, int count) const;
    bool wait_draft_mirror(int first, int count);
    bool multi_w_draft_tokens_and_ple(
        const int* slot_ids, const int32_t* current_tokens, int W, int K, bool all_suffix_hit,
        const bool* suf_hit, const std::vector<int32_t>* suf_drafts, bool use_graph_a,
        int32_t* batch_tokens, std::vector<uint16_t>& comb_packed, std::vector<uint8_t>& comb_uheads,
        std::vector<int32_t>& comb_inv, std::string* err);
    struct PleBatch {
        std::vector<uint16_t> packed;
        std::vector<uint8_t> uheads;
        std::vector<int32_t> inv;
        double io_ms = 0.0;
        std::string err;
        bool ok = false;
        // Wide prefill chunk (> 1024 tokens): the rows of tokens [1024 * (i + 1), ...) are in more[i].
        std::vector<PleBatch> more;
    };

    std::future<PleBatch> launch_ple_gather_async(const int32_t* chunk_toks, int chunk_len, int32_t h0, int32_t h1);
    struct PleLookahead {
        bool valid = false;
        int slot = -1;
        int seq_pos = 0;
        int32_t h0 = 0, h1 = 0;
        std::vector<int32_t> toks;
        std::future<PleBatch> fut;
    };
    PleLookahead ple_lookahead_;
    uint64_t ple_lookahead_hits_ = 0;
    uint64_t ple_lookahead_misses_ = 0;

    bool forward_prefill_chunk(
        const int32_t* tokens,
        int T,
        std::future<PleBatch>* cur_ple_fut,
        const std::function<void()>& on_ple_done,
        PleBatch* ple_hold,
        cudaEvent_t ple_h2d_ev,
        bool compute_logits,
        int32_t& out_next_token,
        std::vector<uint16_t>* out_last_logits_f16,
        bool profile_nodes,
        std::string* err,
        bool fill_mtp_kv = false
    );
    bool forward_chunk(
        const int32_t* tokens,
        int T,
        bool compute_logits,
        int32_t& out_next_token,
        std::vector<uint16_t>* out_last_logits_f16,
        bool profile_nodes,
        std::string* err,
        bool fill_mtp_kv = false
    );
    void fill_mtp_kv_token(const int32_t* d_tok_ptr, int mtp_pos, const float* prev_streams_f32);
    void fill_mtp_kv_batch(const int32_t* d_tok_ptr, int mtp_pos_start, const float* prev_streams_f32, int n_tok);
    // Parallel graph branches (QWEN4_GRAPH_FORK, reference = 0: one chain). Launches that read the same input and
    // write different outputs go to auxiliary streams between fork_begin and fork_join; inside a stream capture
    // they become branches of the graph. Kernels and their arithmetic are those of the chain.
    // Bits of QWEN4_GRAPH_FORK: 1 = GDN/QSA input projections, 2 = shared expert beside the routed experts,
    // 4 = HC inject reduce beside down/up, 16 = (no branch) the residual apply of a layer goes into the first norm
    // kernel of the next layer, as the multi-stream path does. Bit 8 is not used.
    // A branch is opened only inside a stream capture; an eager pass of an emitter stays one chain.
    bool fork_on(int M, int bit) const { return (graph_fork_ & bit) != 0 && M >= 1 && M <= kMaxSpecT && fork_capturing(); }
    const HcInjectFork* hc_fork(int M) const { return fork_on(M, 4) ? &hc_inj_fork_ : nullptr; }
    bool fork_begin(int n_aux);          // false: no branch is open, launch on the main stream
    bool fork_check(cudaError_t ce);
    bool fork_capturing() const;
    void fork_join(int n_aux);
    void emit_gdn_in_proj(const Qwen4LayerWeights& lw, half* qkv_dst, half* a_dst, half* b_dst, int M);
    void emit_qsa_in_proj(const Qwen4LayerWeights& lw, int M, bool with_index);
    void emit_moe(const Qwen4LayerWeights& lw, int M);
    void emit_embed_and_layer0_m1();
    void emit_layers1_to_end_m1(bool use_devpos);
    bool forward_decode_m1_graph(
        int32_t token_id,
        int32_t& out_next_token,
        std::vector<uint16_t>* out_last_logits_f16,
        std::string* err
    );
    void emit_mtp_draft_chain(int K);
    void emit_mtp_tree_phase1(int L1);
    void emit_mtp_tree_phase2(int n_steps);
    void emit_mtp_tree_phase2_beam(int num_beams, int n_steps);
    void emit_verify_embed_and_layer0(int T);
    void emit_verify_layers1_to_end(int T);
    void emit_verify_tree_embed_and_layer0(int T);
    void emit_verify_tree_layers1_to_end(int T);
    bool forward_mtp_draft_step(
        int32_t token_id,
        int mtp_pos,
        const float* in_streams_f32,
        float* out_streams_f32,
        int32_t& out_draft_token,
        std::string* err
    );
    bool forward_verify_batch(
        const int32_t* tokens,
        int T,
        std::vector<int32_t>& out_verified_tokens,
        std::string* err
    );

    Qwen4Config cfg_;
    Qwen4Exl3Weights weights_;
    PleNvmeReader ple_reader_;
    Qwen4CudaKvPool kv_pool_;

    cublasHandle_t cublas_ = nullptr;
    cudaStream_t stream_ = nullptr;
    ink4060::L2PersistController l2_ctrl_;
    ink4060::DecodeCudaGraph decode_graph_a_;
    ink4060::DecodeCudaGraph decode_graph_b_;
    ink4060::DecodeCudaGraph mtp_draft_graph_;
    ink4060::DecodeCudaGraph mtp_tree_p1_graph_;
    ink4060::DecodeCudaGraph mtp_tree_p2_graphs_[3];   // 1, 2, or 3 linear Phase-2 steps (for T=9)
    ink4060::DecodeCudaGraph mtp_tree_p2_lin6_graph_;  // 6 linear Phase-2 steps (high-confidence T=13)
    ink4060::DecodeCudaGraph mtp_tree_beam3_graph_;    // 2 batched M=3 parallel-beam Phase-2 steps (T=13)
    ink4060::DecodeCudaGraph mtp_adapt_p1_graph_;      // L1=3 Phase-1 graph (Wave D9)
    ink4060::DecodeCudaGraph mtp_adapt_beam2_graph_;   // 1 batched M=2 step (T=7)
    ink4060::DecodeCudaGraph mtp_adapt_lin4_graph_;    // 4 linear steps (T=9 + 1 leaf)
    ink4060::DecodeCudaGraph mtp_adapt_lin5_graph_;    // 5 linear steps (T=9 depth 8)
    ink4060::DecodeCudaGraph verify_graph_a_;
    ink4060::DecodeCudaGraph verify_graph_b_;
    ink4060::DecodeCudaGraph verify_tree_graph_a_;
    ink4060::DecodeCudaGraph verify_tree_graph_b_;
    ink4060::DecodeCudaGraph verify_adapt_a_[3];       // T=5, 7, 9 static verify graphs (Wave D9)
    ink4060::DecodeCudaGraph verify_adapt_b_[3];
    // Wave S1: Multi-stream W in {1,2,3,4} CUDA Graphs (slot-agnostic via d_multi_meta_!)
    ink4060::DecodeCudaGraph multi_plain_a_[4];        // index W-1, T_w=1
    ink4060::DecodeCudaGraph multi_plain_b_[4];
    ink4060::DecodeCudaGraph multi_mtp_draft_[4];      // index W-1, K=3 batched M=W MTP draft
    ink4060::DecodeCudaGraph multi_mtp_draft_sampled_[4]; // Wave S4: stochastic MTP draft graph
    ink4060::DecodeCudaGraph multi_verify_a_[4];       // index W-1, T_w=4 (M = W*4 <= 16)
    ink4060::DecodeCudaGraph multi_verify_b_[4];
    int captured_multi_k_[4] = {0, 0, 0, 0};
    int captured_multi_sampled_k_[4] = {0, 0, 0, 0};
    int idx_score_stride_ = 0;
    int captured_mtp_k_ = 0;
    int captured_tree_t_ = 0;
    int captured_single_slot_ = -1;
    bool use_cuda_graph_ = true;
    static constexpr int kForkAux = 3;
    static constexpr int kGraphForkDefault = 23;   // all parts on (1 + 2 + 4 + 16)
    bool ensure_fork_resources();
    void invalidate_all_graphs();

    std::atomic<int> graph_fork_{0};      // bit mask, 0 = reference (one chain); /api/status reads it
    bool fork_ready_ = false;
    std::atomic<uint64_t> fork_faults_{0};
    HcInjectFork hc_inj_fork_;
    cudaStream_t fork_stream_[kForkAux] = {};
    cudaEvent_t fork_ev_ = nullptr;
    cudaEvent_t join_ev_[kForkAux] = {};
    half* d_fork_xh_[kForkAux] = {};      // [kMaxSpecT, 4096] FP16 each, in the decode-dead tail of d_pf_union_
    half* d_fork_yh_[kForkAux] = {};      // 1 MiB each
    std::atomic<uint64_t> fork_regions_{0};   // fork regions captured (counts emits, not graph launches); /api/status

    int max_slots_ = 1;
    int active_slot_ = 0;
    int mtp_ring_stride_ = 4096;
    uint64_t model_fingerprint_ = 0;
    struct SlotRuntime {
        int seq_pos = 0;
        int mtp_seq_pos = 0;
        bool has_mtp_prev_streams = false;
        int32_t ple_token_hist[2] = {248044, 248044};
        std::vector<int32_t> host_pages;
        maxout::SuffixDraftIndex suffix_idx;
    };
    SlotRuntime slots_[kMaxSlots];

    int max_chunk_ = 128;
    int seq_pos_ = 0;

    // Sequence page tables (per-slot device mirror: [max_slots_, max_pages_bt_])
    std::vector<int32_t> host_pages_;
    int32_t* d_block_tables_all_ = nullptr;
    int32_t* d_block_table_ = nullptr;
    int32_t* d_seq_pos_ = nullptr;
    int32_t* d_mtp_pos_ = nullptr;
    int32_t* d_mtp_draft_tokens_ = nullptr;
    uint64_t* d_active_vocab_mask_ = nullptr;
    int max_pages_bt_ = 0;

    // Multi-slot contiguous recurrent state pools (slot s at +s * slot_stride)
    void* state_slab_ = nullptr;
    size_t state_slab_bytes_ = 0;
    float* gdn_ssm_pool_ = nullptr;       // [max_slots_, 30, 32, 128, 128] FP32
    half* gdn_conv_pool_ = nullptr;       // [max_slots_, 30, 8192, 3] FP16
    half* qsa_tail_pool_ = nullptr;       // [max_slots_, 11, 4, 128] FP16
    half* ple_conv_pool_ = nullptr;       // [max_slots_, 9, 8192] FP16
    float* d_mtp_prev_streams_pool_ = nullptr; // [max_slots_, 8192] FP32
    void* d_multi_meta_ = nullptr;        // MultiSlotBatchMeta
    void* d_gdn_layer_weights_ = nullptr; // [30] GdnLayerWeightEntry
    void* d_qsa_idx_commit_entries_ = nullptr; // [10] QsaIdxCommitLayerEntry
    std::vector<float*> gdn_ssm_;         // [30] pointers into active_slot_
    std::vector<half*> gdn_conv_;         // [30] pointers into active_slot_
    std::vector<half*> qsa_raw_k_tail_;   // [11] pointers into active_slot_
    half* ple_conv_state_ = nullptr;      // pointer into active_slot_
    half* ple_head_bias_ = nullptr;       // [16, 128] FP16
    int32_t ple_token_hist_[2] = {248044, 248044};

    // Reusable activation scratch slab (single flat cudaMalloc)
    void* scratch_slab_ = nullptr;
    size_t scratch_slab_bytes_ = 0;

    int32_t* d_token_ids_ = nullptr;      // [max_chunk]
    int32_t* d_argmax_out_ = nullptr;     // [1]
    float* d_streams_ = nullptr;          // [max_chunk, 4, 2048] FP32
    half* d_emb_ = nullptr;               // [max_chunk, 2048]
    half* d_mixed_ = nullptr;             // [max_chunk, 2048]
    half* d_branch_ = nullptr;            // [max_chunk, 2048]
    float* d_post_ = nullptr;             // [max_chunk, 4]
    half* d_hc_normed_ = nullptr;         // [max_chunk, 8192]
    half* d_hc_low_ = nullptr;            // [max_chunk, 256]
    half* d_hc_up_ = nullptr;             // [max_chunk, 8192]
    half* d_hc_inj_ = nullptr;            // [max_chunk, 4]

    // EXL3 linear scratch
    half* d_exl3_xh_ = nullptr;           // [max_chunk, 8192] (also holds [M*8, 2048] for MoE)
    half* d_exl3_yh_ = nullptr;           // [max_chunk, max(8192, vocab_size)]
    half* d_exl3_w_recon_ = nullptr;      // [4096, 4096] FP16 (32 MiB) for prefill/ref slices

    // GDN / QSA / PLE / MoE scratch
    half* d_qkv_ = nullptr;               // [max_chunk, 8192]
    half* d_qkv_conv_ = nullptr;          // [max_chunk, 8192]
    half* d_z_ = nullptr;                 // [max_chunk, 4096]
    half* d_gdn_a_ = nullptr;             // [max_chunk, 32]
    half* d_gdn_b_ = nullptr;             // [max_chunk, 32]
    half* d_q_ = nullptr;                 // [max_chunk, 4096]
    half* d_q_gate_ = nullptr;            // [max_chunk, 4096]
    half* d_k_ = nullptr;                 // [max_chunk, 512]
    half* d_v_ = nullptr;                 // [max_chunk, 512]
    half* d_idx_qk_ = nullptr;            // [max_chunk, 640]
    half* d_idx_q_ = nullptr;             // [max_chunk, 512]
    float* d_idx_scores_ = nullptr;       // [max_chunk, max_blocks]
    int32_t* d_sel_blocks_ = nullptr;     // [max_chunk, 512]

    uint16_t* d_ple_packed_ = nullptr;    // [max_chunk * 16, 65]
    uint8_t* d_ple_uheads_ = nullptr;     // [max_chunk * 16]
    int32_t* d_ple_inv_ = nullptr;        // [max_chunk * 16]
    half* d_ple_urows_ = nullptr;         // [max_chunk * 16, 128]
    half* d_ple_emb_ = nullptr;           // [max_chunk, 2048]
    half* d_ple_keys_ = nullptr;          // [max_chunk, 8192]
    half* d_ple_vals_ = nullptr;          // [max_chunk, 2048]
    half* d_ple_gval_ = nullptr;          // [max_chunk, 8192]
    half* d_ple_nconv_ = nullptr;         // [max_chunk, 8192]

    float* d_router_logits_ = nullptr;    // [max_chunk, 256] FP32 (matches ExLlamaV3 router_dtype=fp32!)
    int32_t* d_top8_ids_ = nullptr;       // [max_chunk, 8]
    float* d_top8_w_ = nullptr;           // [max_chunk, 8]
    half* d_moe_mid_ = nullptr;           // [max_chunk, 8, 512]
    half* d_shared_g_ = nullptr;          // [max_chunk, 512]
    half* d_shared_u_ = nullptr;          // [max_chunk, 512]
    half* d_shared_out_ = nullptr;        // [max_chunk, 2048]
    half* d_shared_gate_ = nullptr;       // [max_chunk, 1]
    half* d_logits_ = nullptr;            // [vocab_size] FP16

    // MTP + Speculative Verify-K compact buffers (supports up to 4-way K=3 -> T=16!)
    static constexpr int kMaxSpecT = 16;  // 4-way x (1 + K=3) = 16 rows!
    float* d_mtp_prev_streams_ = nullptr; // [8192] FP32 (pre-mixer trunk/MTP stream stack)
    float* d_mtp_streams_ = nullptr;      // [kMaxSpecT, 8192] FP32
    half* d_mtp_hid_norm_ = nullptr;      // [kMaxSpecT, 8192] FP16
    half* d_mtp_proj_h_ = nullptr;        // [kMaxSpecT, 8192] FP16
    half* d_mtp_proj_e_ = nullptr;        // [kMaxSpecT, 2048] FP16
    int32_t* d_mtp_bt_base_ = nullptr;    // [1024] base modular MTP page table (all slots)
    int32_t* d_mtp_bt_ = nullptr;         // active slot's view into d_mtp_bt_base_
    half* d_spec_gdn_qkv_ = nullptr;      // [30, kMaxSpecT, 8192] aliased in d_pf_streams_ [1..7.1 MiB)
    half* d_spec_gdn_conv_ = nullptr;     // [30, kMaxSpecT, 8192] aliased in d_pf_streams_ [8..14.1 MiB)
    half* d_spec_gdn_a_ = nullptr;        // [30, kMaxSpecT, 32]
    half* d_spec_gdn_b_ = nullptr;        // [30, kMaxSpecT, 32]
    half* d_spec_ple_gval_ = nullptr;     // [kMaxSpecT, 8192]
    half* d_spec_ple_nconv_ = nullptr;    // [kMaxSpecT, 8192]
    half* d_spec_qsa_tail_bak_ = nullptr; // [11, 4, 128] (11 KiB)
    half* d_spec_qsa_idx_k_ = nullptr;    // [10, kMaxSpecT, 128] (40 KiB)
    int32_t* d_spec_argmax_ = nullptr;    // [kMaxSpecT]
    int32_t* d_moe_u_buf_ = nullptr;      // [2304] unique-expert dedup scratch for M<=16 (9 KiB)
    void* d_gdn_commit_entries_ = nullptr;// [30] GdnCommitLayerEntry (2.1 KiB)
    void* d_spec_tree_meta_ = nullptr;    // SpecTreeMeta (160 B)
    void* d_mtp_beam_meta_ = nullptr;     // MtpBeamMeta (32 B)
    void* d_qsa_compact_entries_ = nullptr; // [10] QsaCompactLayerEntry (160 B)
    int8_t* d_win_nodes_ = nullptr;       // [16] winning tree node indices for commit
    int32_t* d_mtp_top2_tokens_ = nullptr;// [kMaxSpecT] runner-up tokens per primary step
    float* d_mtp_margins_ = nullptr;      // [kMaxSpecT] top1 - top2 logit margin per step
    int32_t* d_mtp_p2_tokens_ = nullptr;  // [16] Phase-2 draft tokens (linear or 3x3 batched beam)
    // Wave S4: Zero-extra-VRAM aliased buffers for GPU stochastic speculative rejection sampling
    static constexpr int kMaxSamplePenTokens = 4096;
    float* d_draft_probs_ = nullptr;      // [12, vocab_size] aliased in d_pf_streams_ [17..32 MiB)
    float* d_target_probs_ = nullptr;     // [4, vocab_size] aliased in d_pf_union_ [0..12 MiB)
    void* d_sample_meta_ = nullptr;       // MultiSlotSampleMeta aliased in d_pf_streams_ [512 KiB..)
    int32_t* d_sample_pen_ids_ = nullptr; // [4, 4096] aliased in d_pf_streams_ [528 KiB..)
    int32_t* d_sample_pen_counts_ = nullptr; // [4, 4096] aliased in d_pf_streams_ [592 KiB..)
    int32_t* d_sample_out_emitted_ = nullptr; // [16] aliased in d_pf_streams_ [656 KiB..)
    int32_t* d_sample_out_nacc_ = nullptr;    // [4] aliased in d_pf_streams_ [660 KiB..)
    bool has_mtp_prev_streams_ = false;
    int mtp_seq_pos_ = 0;
    int mtp_fill_from_abs_ = 0;
    uint64_t mtp_fill_skipped_tokens_ = 0;
    bool profile_mtp_ = false;
    bool use_suffix_draft_ = true;
    static constexpr int kDraftMirrorInts = 64;
    static constexpr int kDraftMirrorP2Base = 32;  // mirror index of d_mtp_p2_tokens_[0]
    int32_t* h_draft_mirror_ = nullptr;   // pinned host copy of the draft tokens, written by the draft graphs
    bool ple_early_read_ = true;
    PleEarlyStats ple_early_stats_;
    // Suffix index of the active slot. Default: the entry of the slot table, so a slot switch or a multi-slot
    // round copies nothing. QWEN4_SLOT_SYNC_LEGACY=1 keeps the separate copy (reference path).
    maxout::SuffixDraftIndex suffix_idx_legacy_;
    bool legacy_slot_sync_ = false;
    maxout::SuffixDraftIndex& active_suffix() {
        return legacy_slot_sync_ ? suffix_idx_legacy_ : slots_[active_slot_].suffix_idx;
    }
    // Single-stream graphs hold the buffers of one slot. Default: a graph is dropped only when a single-stream
    // round runs on another slot (a prefill chunk of another slot keeps it). QWEN4_GRAPH_SLOT_LAZY=0 drops the
    // graphs at each slot switch (reference path).
    bool lazy_graph_slot_ = true;
    void claim_single_stream_graphs();
    ServingCounters serving_counters_;

    // Compact phase-aliased prefill slab (C=1024 MoE with 512-sliced non-MoE phases; 24 MiB union!)
    static constexpr int kPrefillChunk = 1024;
    static constexpr int kPrefillChunkWide = 2048;
    // Wide prefill (default off): one prefill chunk can have 2,048 tokens. All nodes keep their slice sizes, only the
    // routed MoE node runs on all rows of the chunk (2x rows for each expert weight decode). Costs 44.3 MiB of VRAM.
    bool prefill_wide_ = false;
    int pf_cap_ = kPrefillChunk;
    void* prefill_slab_ = nullptr;
    size_t prefill_slab_bytes_ = 0;
    int32_t* d_pf_token_ids_ = nullptr;    // [1024]
    float* d_pf_streams_ = nullptr;        // [1024, 8192] FP32 (32 MiB)
    half* d_pf_mixed_ = nullptr;           // [1024, 2048] FP16 (4 MiB)
    half* d_pf_branch_ = nullptr;          // [1024, 2048] FP16 (4 MiB)
    float* d_pf_post_ = nullptr;           // [1024, 4] FP32
    float* d_pf_router_logits_ = nullptr;  // [1024, 256] FP32
    int32_t* d_pf_top8_ids_ = nullptr;     // [1024, 8]
    float* d_pf_top8_w_ = nullptr;         // [1024, 8]
    void* d_pf_moe_meta_ = nullptr;        // 128 KiB
    uint8_t* d_pf_union_ = nullptr;        // 24 MiB disjoint phase-aliased workspace

    NodeTimingMs timing_;
    MtpPhaseTimingMs mtp_timing_;
};

}  // namespace qwen4
