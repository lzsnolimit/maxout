#pragma once

#include "cache/qwen4_kv_pool.hpp"
#include "core/qwen4_config.hpp"
#include "engine/cuda_graph.hpp"
#include "format/exl3_loader.hpp"
#include "format/ple_nvme_reader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct MtpPhaseTimingMs {
    double draft = 0.0;
    double verify = 0.0;
    double mtp_kv = 0.0;
    double commit = 0.0;
    int rounds = 0;
    int emitted = 0;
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
    Qwen4CudaRunner() = default;
    ~Qwen4CudaRunner();

    Qwen4CudaRunner(const Qwen4CudaRunner&) = delete;
    Qwen4CudaRunner& operator=(const Qwen4CudaRunner&) = delete;

    bool init(
        const std::string& model_dir,
        int kv_capacity_tokens = 300032,
        bool load_mtp = true,
        int max_chunk = 128,
        std::string* err = nullptr
    );
    void shutdown();

    void reset_sequence();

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
        bool fill_mtp_kv = false
    );

    // Native 1207 MTP K-draft linear speculative decoding round (produces 1..K+1 exact greedy tokens).
    // Returns number of emitted tokens in `out_emitted` and updates `accepted_drafts` / `proposed_drafts`.
    bool decode_mtp_round(
        int32_t current_token,
        int k_draft,
        std::vector<int32_t>& out_emitted,
        int& accepted_drafts,
        std::string* err = nullptr
    );

    // Diagnostic: run a short prompt and print per-checkpoint RMS/first-4 values for layer-by-layer parity.
    bool debug_dump_layers(const int32_t* tokens, int T, std::string* err = nullptr);

    int seq_pos() const { return seq_pos_; }
    const Qwen4Config& config() const { return cfg_; }
    const Qwen4Exl3Weights& weights() const { return weights_; }
    const Qwen4CudaKvPool& kv_pool() const { return kv_pool_; }
    const NodeTimingMs& node_timing() const { return timing_; }
    void reset_node_timing() { timing_ = NodeTimingMs{}; }
    void set_profile_mtp(bool enable) { profile_mtp_ = enable; }
    const MtpPhaseTimingMs& mtp_timing() const { return mtp_timing_; }
    void reset_mtp_timing() { mtp_timing_ = MtpPhaseTimingMs{}; }

private:
    bool alloc_state_and_scratch(std::string* err);
    bool ensure_pages_for(int target_len, std::string* err);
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
    void emit_embed_and_layer0_m1();
    void emit_layers1_to_end_m1(bool use_devpos);
    bool forward_decode_m1_graph(
        int32_t token_id,
        int32_t& out_next_token,
        std::vector<uint16_t>* out_last_logits_f16,
        std::string* err
    );
    void emit_mtp_draft_chain(int K);
    void emit_verify_embed_and_layer0(int T);
    void emit_verify_layers1_to_end(int T);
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
    ink4060::DecodeCudaGraph verify_graph_a_;
    ink4060::DecodeCudaGraph verify_graph_b_;
    int captured_mtp_k_ = 0;
    bool use_cuda_graph_ = true;

    int max_chunk_ = 128;
    int seq_pos_ = 0;

    // Sequence page table (host + device mirror)
    std::vector<int32_t> host_pages_;
    int32_t* d_block_table_ = nullptr;
    int32_t* d_seq_pos_ = nullptr;
    int32_t* d_mtp_pos_ = nullptr;
    int32_t* d_mtp_draft_tokens_ = nullptr;
    int max_pages_bt_ = 0;

    // Sequence recurrent states (GDN: 30 layers, PLE: 1 layer, QSA raw_k tail: 10+1 layers)
    void* state_slab_ = nullptr;
    size_t state_slab_bytes_ = 0;
    std::vector<float*> gdn_ssm_;         // [30] each [32, 128, 128] FP32
    std::vector<half*> gdn_conv_;         // [30] each [8192, 3] FP16
    std::vector<half*> qsa_raw_k_tail_;   // [11] each [4, 128] FP16 (only 11 KiB total!)
    half* ple_conv_state_ = nullptr;      // [9, 8192] FP16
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

    // MTP + Speculative Verify-K compact buffers (~2.5 MiB total, zero 60 MiB SSM backup!)
    static constexpr int kMaxSpecT = 5;   // anchor + up to K=4 drafts
    float* d_mtp_prev_streams_ = nullptr; // [8192] FP32 (pre-mixer trunk/MTP stream stack)
    float* d_mtp_streams_ = nullptr;      // [8192] FP32
    half* d_mtp_hid_norm_ = nullptr;      // [8192] FP16
    half* d_mtp_proj_h_ = nullptr;        // [8192] FP16
    half* d_mtp_proj_e_ = nullptr;        // [2048] FP16
    int32_t* d_mtp_bt_ = nullptr;         // [1024] modular 16K page table for MTP layer
    half* d_spec_gdn_qkv_ = nullptr;      // [30, kMaxSpecT, 8192] saved conv_in for accepted commit
    half* d_spec_gdn_conv_ = nullptr;     // [30, kMaxSpecT, 8192] saved conv_out for accepted commit
    half* d_spec_gdn_a_ = nullptr;        // [30, kMaxSpecT, 32]
    half* d_spec_gdn_b_ = nullptr;        // [30, kMaxSpecT, 32]
    half* d_spec_ple_gval_ = nullptr;     // [kMaxSpecT, 8192]
    half* d_spec_ple_nconv_ = nullptr;    // [kMaxSpecT, 8192]
    half* d_spec_qsa_tail_bak_ = nullptr; // [11, 4, 128] (11 KiB)
    int32_t* d_spec_argmax_ = nullptr;    // [kMaxSpecT]
    int32_t* d_moe_u_buf_ = nullptr;      // [280] unique-expert dedup scratch (1.1 KiB)
    void* d_gdn_commit_entries_ = nullptr;// [30] GdnCommitLayerEntry (2.1 KiB)
    bool has_mtp_prev_streams_ = false;
    int mtp_seq_pos_ = 0;
    bool profile_mtp_ = false;

    NodeTimingMs timing_;
    MtpPhaseTimingMs mtp_timing_;
};

}  // namespace qwen4
