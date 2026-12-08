#pragma once

#include "core/qwen4_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

enum class PleMode {
    kMmap,      // Keep 12.8 GB PLE N-gram shards mmap-backed (~21.5 GiB GPU resident)
    kResident,  // Pack PLE N-gram shards into contiguous Metal shared slabs (~33.4 GiB resident)
};

// Unified linear / 3D SwitchGLU weight descriptor (MLX affine q4/q6/q8 or BF16).
struct QuantLinear {
    const uint32_t* weight = nullptr;      // Packed uint32 codes for bits in {4,6,8}
    const bf16_t* scales = nullptr;        // [E, N, K/group_size] BF16
    const bf16_t* biases = nullptr;        // [E, N, K/group_size] BF16
    const bf16_t* bf16_weight = nullptr;   // Unquantized [E, N, K] BF16 when bits == 0

    int E = 1;               // 1 for 2D linear, num_experts (256) for 3D SwitchGLU
    int N = 0;               // out_features
    int K = 0;               // in_features
    int bits = 0;            // 0 = BF16, 4/6/8 = MLX affine
    int group_size = 64;
    int packed_k_u32 = 0;    // (K * bits) / 32
    int groups_per_row = 0;  // K / group_size

    // Optional Pass 5 load-time direct-register repacked layout (Apple9 8x8 lane map).
    const void* repack_w = nullptr;
    const void* repack_sb = nullptr;

    bool valid() const {
        if (N <= 0 || K <= 0 || E <= 0) return false;
        if (repack_w != nullptr && repack_sb != nullptr) return true;
        return (bits == 0) ? (bf16_weight != nullptr) : (weight != nullptr && scales != nullptr && biases != nullptr);
    }
};

struct HyperConnectionWeights {
    const float* hc_norm_scale = nullptr;  // Precomputed FP32 (1 + w), [hc_count * hidden_size]
    QuantLinear mix_down;                  // [hc_lowrank, hc_hidden_size]
    QuantLinear mix_up;                    // [hc_hidden_size, hc_lowrank]
    QuantLinear block_inject;              // [hc_count, hc_hidden_size] (empty on final mixer)
    QuantLinear down_and_inject;           // Fused [hc_lowrank + hc_count, hc_hidden_size] when quant matches
};

struct GatedDeltaNetWeights {
    QuantLinear in_proj_qkv;               // [8192, 2048]
    QuantLinear in_proj_z;                 // [4096, 2048]
    QuantLinear in_proj_a;                 // [32, 2048]
    QuantLinear in_proj_b;                 // [32, 2048]
    QuantLinear in_proj_all;               // Fused [12352, 2048] = [qkv(8192), z(4096), a(32), b(32)]
    QuantLinear out_proj;                  // [2048, 4096]
    const bf16_t* conv1d_w = nullptr;      // [8192, 4] contiguous [C, K]
    const float* A_log = nullptr;          // [32] FP32
    const float* dt_bias = nullptr;        // [32] FP32
    const float* norm_w = nullptr;         // [128] FP32 direct gamma (ones-centered!)
};

struct QsaWeights {
    QuantLinear q_proj;                    // [8192, 2048] (Q + sigmoid gate interleaved per head!)
    QuantLinear k_proj;                    // [512, 2048]
    QuantLinear v_proj;                    // [512, 2048]
    QuantLinear o_proj;                    // [2048, 4096]
    const float* q_norm_scale = nullptr;   // [256] FP32 (1 + w)
    const float* k_norm_scale = nullptr;   // [256] FP32 (1 + w)
    // QSA Indexer
    QuantLinear index_qk_proj;             // [640, 2048] = (4 + 1) * 128
    QuantLinear qkv_idx_proj;              // Fused [9856, 2048] = [q(8192), k(512), v(512), idx(640)]
    const float* index_q_norm = nullptr;   // [128] FP32 (1 + w)
    const float* index_k_norm = nullptr;   // [128] FP32 (1 + w)
};

struct MoeWeights {
    QuantLinear gate;                      // [256, 2048] BF16 router
    QuantLinear switch_gate;               // [256, 512, 2048] affine
    QuantLinear switch_up;                 // [256, 512, 2048] affine
    QuantLinear switch_down;               // [256, 2048, 512] affine
    const void* switch_gu_repack_w = nullptr;   // Pass 5 zero-extra-RAM fused gate+up Q4 repack
    const void* switch_gu_repack_sb = nullptr;  // Pass 5 fused gate+up half4 scales/biases
    QuantLinear shared_gate_proj;          // [512, 2048]
    QuantLinear shared_up_proj;            // [512, 2048]
    QuantLinear shared_gate_up;            // Fused [1024, 2048] = [gate(512), up(512)]
    QuantLinear shared_down_proj;          // [2048, 512]
    QuantLinear shared_expert_gate;        // [1, 2048]
};

struct PleShardRef {
    const uint32_t* weight = nullptr;      // [rows, packed_k_u32] (in mmap or GPU slab)
    const bf16_t* scales = nullptr;        // [rows, groups_per_row]
    const bf16_t* biases = nullptr;        // [rows, groups_per_row]
    int64_t row_start = 0;
    int64_t num_rows = 0;
};

struct PleWeights {
    bool present = false;
    int layer_idx = -1;
    int bits = 4;
    int group_size = 32;
    int head_dim = 128;                    // ple_embed_dim / 16
    int packed_k_u32 = 16;                 // 128 * 4 / 32
    int groups_per_row = 4;                // 128 / 32
    float weight_scale = 1.0f;

    std::vector<int64_t> layer_multipliers;       // [ngram_size = 3]
    std::vector<int64_t> ngram_heads_offsets;     // [16]
    std::vector<int64_t> ngram_heads_vocab_sizes; // [16]
    std::vector<PleShardRef> shards;              // [128]
    int64_t total_rows = 0;

    // Optional contiguous GPU buffers when PleMode::kResident
    const uint32_t* resident_weight = nullptr;
    const bf16_t* resident_scales = nullptr;
    const bf16_t* resident_biases = nullptr;

    QuantLinear key_proj;                  // [8192, 2048]
    QuantLinear value_proj;                // [2048, 2048]
    const float* norm_key_scale = nullptr; // [8192] FP32 (1 + w)
    const float* norm_query_scale = nullptr; // [8192] FP32 (1 + w)
    const float* norm_conv_scale = nullptr;  // [8192] FP32 (1 + w)
    const bf16_t* conv1d_w = nullptr;      // [8192, 4] contiguous [C, K]
};

struct DecoderLayerWeights {
    bool is_linear = true;
    HyperConnectionWeights attn_hc;
    HyperConnectionWeights mlp_hc;
    GatedDeltaNetWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
    bool has_ple = false;
};

struct MtpWeights {
    bool present = false;
    const float* pre_fc_norm_embedding = nullptr;  // [2048] FP32 (1 + w)
    const float* pre_fc_norm_hidden = nullptr;     // [8192] FP32 (1 + w)
    QuantLinear fc_embedding;                      // [2048, 2048]
    QuantLinear fc_hidden;                         // [2048, 2048]
    DecoderLayerWeights layer0;                    // QSA + MoE
    HyperConnectionWeights final_mixer;
};

struct Qwen4Weights {
    Qwen4Config cfg;
    PleMode ple_mode = PleMode::kMmap;

    QuantLinear embed_tokens;              // [248320, 2048]
    QuantLinear lm_head;                   // [248320, 2048]
    HyperConnectionWeights final_mixer;    // [8192 -> 2048]
    std::vector<DecoderLayerWeights> layers;
    PleWeights ple;
    MtpWeights mtp;

    size_t resident_metal_bytes = 0;
    size_t mmap_ple_bytes = 0;

    // CPU-side PLE lookup (reads 16 rows/token from mmap or resident buffer -> BF16 [num_tokens, 2048]).
    void gather_ple_embeddings_cpu(const int64_t* ngram_ids, int num_tokens, bf16_t* out_bf16) const;

    // Backing storage (RAII owns all Metal shared slabs and read-only mmaps).
    struct Storage;
    std::shared_ptr<Storage> storage;
};

bool load_qwen4_weights(const std::string& model_dir,
                        PleMode ple_mode,
                        bool load_mtp,
                        Qwen4Weights& out,
                        std::string* err = nullptr);

// Pass 5 load-time direct-register repacking helpers (Apple9 8x8 lane map, group_size=64).
// Also exported for deterministic unit tests in test_qwen4_kernels.cpp.
void repack_q8_g64_cpu(void* dst_w_u4, void* dst_sb_h4,
                       const uint32_t* src_w, const bf16_t* src_s, const bf16_t* src_b,
                       int N, int K);
void repack_q4_g64_gu_cpu(void* dst_gu_u4, void* dst_sb_h4,
                          const uint32_t* gw_src, const bf16_t* gs_src, const bf16_t* gb_src,
                          const uint32_t* uw_src, const bf16_t* us_src, const bf16_t* ub_src,
                          int E, int N, int K);
void repack_q4_g64_single_cpu(void* dst_w_u2, void* dst_sb_h4,
                              const uint32_t* w_src, const bf16_t* s_src, const bf16_t* b_src,
                              int E, int N, int K);

}  // namespace qwen4
