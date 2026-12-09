#pragma once

#include "core/qwen4_config.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

// =============================================================================
// EXL3 Device Weight Descriptors (mul1 codebook, K in {2, 2.5, 4, 6})
// =============================================================================
struct Exl3Matrix {
    const uint16_t* trellis = nullptr;  // [in_features/16, out_features/16, k_x2 * 8] int16
    const uint16_t* suh = nullptr;      // [in_features] fp16
    const uint16_t* svh = nullptr;      // [out_features] fp16
    int in_features = 0;
    int out_features = 0;
    int k_x2 = 0;                       // 4 -> K=2.0, 5 -> K=2.5, 8 -> K=4.0, 12 -> K=6.0

    bool valid() const { return trellis != nullptr && suh != nullptr && svh != nullptr; }
    int tile_words_u16() const { return k_x2 * 8; }
    int tile_words_u32() const { return k_x2 * 4; }
};

struct Exl3EmbeddingTable {
    const uint16_t* trellis = nullptr;  // [vocab_size, 776] int16 (8 groups of 256 -> 97 u16/group)
    const uint16_t* signs = nullptr;    // [8, 256] fp16
    int vocab_size = 0;
    int row_words_u16 = 0;              // 776
    int hidden_size = 0;                // 2048
};

struct DenseF16Weight {
    const uint16_t* ptr = nullptr;      // F16 or BF16 raw 16-bit elements
    int rows = 0;
    int cols = 0;
    bool is_bf16 = false;
};

struct HyperConnectionWeights {
    DenseF16Weight hc_norm;             // [8192] F16
    DenseF16Weight input_mix_down;      // [256, 8192] F16
    DenseF16Weight input_mix_up;        // [8192, 256] F16
    DenseF16Weight block_inject;        // [4, 8192] F16 (absent on final mixer)
};

struct GdnWeights {
    Exl3Matrix in_proj_qkv;             // [2048 -> 8192] K=6
    Exl3Matrix in_proj_z;               // [2048 -> 4096] K=6
    Exl3Matrix out_proj;                // [4096 -> 2048] K=6
    DenseF16Weight in_proj_a;           // [32, 2048] F16
    DenseF16Weight in_proj_b;           // [32, 2048] F16
    DenseF16Weight conv1d;              // [8192, 4] BF16
    DenseF16Weight norm;                // [128] BF16
    DenseF16Weight A_log;               // [32] BF16
    DenseF16Weight dt_bias;             // [32] BF16
};

struct QsaWeights {
    Exl3Matrix q_proj;                  // [2048 -> 8192] K=6 (16*256 Q + 16*256 gate)
    Exl3Matrix k_proj;                  // [2048 -> 512]  K=6
    Exl3Matrix v_proj;                  // [2048 -> 512]  K=6
    Exl3Matrix o_proj;                  // [4096 -> 2048] K=6
    DenseF16Weight q_norm;              // [256] BF16
    DenseF16Weight k_norm;              // [256] BF16
    Exl3Matrix index_qk_proj;           // [2048 -> 640]  K=6 (4*128 Q + 1*128 K)
    DenseF16Weight index_q_norm;        // [128] BF16
    DenseF16Weight index_k_norm;        // [128] BF16
};

struct PleProjWeights {
    bool present = false;
    DenseF16Weight key_proj;            // [8192, 2048] F16
    DenseF16Weight value_proj;          // [2048, 2048] F16
    DenseF16Weight conv1d;              // [8192, 4] F16
    DenseF16Weight norm_conv;           // [8192] BF16
    DenseF16Weight norm_key;            // [8192] BF16
    DenseF16Weight norm_query;          // [8192] BF16
};

struct MoeExpertDeviceEntry {
    const uint16_t* gate_trellis = nullptr;
    const uint16_t* gate_suh = nullptr;
    const uint16_t* gate_svh = nullptr;
    const uint16_t* up_trellis = nullptr;
    const uint16_t* up_suh = nullptr;
    const uint16_t* up_svh = nullptr;
    const uint16_t* down_trellis = nullptr;
    const uint16_t* down_suh = nullptr;
    const uint16_t* down_svh = nullptr;
};

struct MoeWeights {
    DenseF16Weight router_gate;         // [256, 2048] F16
    DenseF16Weight shared_expert_gate;  // [1, 2048] F16
    Exl3Matrix shared_gate;             // [2048 -> 512] K=6
    Exl3Matrix shared_up;               // [2048 -> 512] K=6
    Exl3Matrix shared_down;             // [512 -> 2048] K=6
    int expert_k_x2 = 5;                // 5 (K=2.5) for trunk, 4 (K=2.0) or 6 (K=3.0) for MTP
    std::vector<MoeExpertDeviceEntry> experts_host;  // [256]
    const MoeExpertDeviceEntry* experts_dev = nullptr;  // device table [256]
};

struct Qwen4LayerWeights {
    bool is_linear = true;
    int qsa_idx = -1;
    int gdn_idx = -1;
    PleProjWeights ple;
    HyperConnectionWeights attn_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    HyperConnectionWeights mlp_hc;
    MoeWeights moe;
};

struct Qwen4MtpWeights {
    bool loaded = false;
    DenseF16Weight pre_fc_norm_embedding;  // [2048] BF16
    DenseF16Weight pre_fc_norm_hidden;     // [8192] F16
    Exl3Matrix fc_embedding;               // [2048 -> 2048] K=4
    Exl3Matrix fc_hidden;                  // [2048 -> 2048] K=4
    Qwen4LayerWeights layer0;              // 1 QSA + MoE layer
    HyperConnectionWeights final_mixer;
};

// =============================================================================
// Qwen4Exl3Weights: Flat Single-Slab GPU Owner for All Text + MTP Weights
// =============================================================================
// Skips `model.visual.*` (533.59 MiB) at load time (Lazy Vision = 0 MiB VRAM).
// Streams safetensors directly into one flat `cudaMalloc` slab through a 32 MiB
// pinned host bounce buffer, keeping Host RAM Working Set < 200 MiB (0 offload!).
class Qwen4Exl3Weights {
public:
    Qwen4Exl3Weights() = default;
    ~Qwen4Exl3Weights();

    Qwen4Exl3Weights(const Qwen4Exl3Weights&) = delete;
    Qwen4Exl3Weights& operator=(const Qwen4Exl3Weights&) = delete;

    // Load trunk (`model-00001..2.safetensors`) + optional MTP (`mtp2.safetensors` or custom path).
    bool load(
        const std::string& model_dir,
        const Qwen4Config& cfg,
        bool load_mtp = true,
        const std::string& mtp_file_override = "",
        std::string* err = nullptr
    );
    void unload();

    size_t slab_bytes() const { return slab_bytes_; }
    size_t skipped_vision_bytes() const { return skipped_vision_bytes_; }
    double load_seconds() const { return load_seconds_; }

    const Exl3EmbeddingTable& embed_tokens() const { return embed_tokens_; }
    const std::vector<Qwen4LayerWeights>& layers() const { return layers_; }
    const HyperConnectionWeights& final_mixer() const { return final_mixer_; }
    const Exl3Matrix& lm_head() const { return lm_head_; }
    const Qwen4MtpWeights& mtp() const { return mtp_; }

private:
    void* slab_ = nullptr;
    size_t slab_bytes_ = 0;
    size_t skipped_vision_bytes_ = 0;
    double load_seconds_ = 0.0;

    Exl3EmbeddingTable embed_tokens_;
    std::vector<Qwen4LayerWeights> layers_;
    HyperConnectionWeights final_mixer_;
    Exl3Matrix lm_head_;
    Qwen4MtpWeights mtp_;
};

}  // namespace qwen4
