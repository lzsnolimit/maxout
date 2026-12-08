#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

using bf16_t = uint16_t;

inline float bf16_to_f32(bf16_t x) {
    uint32_t u = static_cast<uint32_t>(x) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bf16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<bf16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    return static_cast<bf16_t>((u + rounding_bias) >> 16);
}

struct QuantSpec {
    int bits = 4;
    int group_size = 64;
    bool affine = true;
};

struct Qwen4Config {
    // Core dimensions
    int hidden_size = 2048;
    int num_hidden_layers = 40;
    int vocab_size = 248320;
    int eos_token_id = 248044;
    int bos_token_id = 248044;
    int im_end_token_id = 248046;  // updated from tokenizer_config.json if present
    float rms_norm_eps = 1e-6f;
    bool tie_word_embeddings = false;
    int max_position_embeddings = 1048576;

    // Hyper-Connections (4-stream gated residual)
    int hc_count = 4;
    int hc_lowrank = 256;

    // Layer schedule: true = linear_attention (GDN), false = full_attention (QSA)
    std::vector<bool> is_linear_layer;
    int full_attention_interval = 4;

    // Gated DeltaNet (linear_attention)
    int linear_num_key_heads = 16;
    int linear_key_head_dim = 128;
    int linear_num_value_heads = 32;
    int linear_value_head_dim = 128;
    int linear_conv_kernel_dim = 4;
    bool output_gate_sigmoid = true;  // output_gate_type == "sigmoid"

    // Qwen Sparse Attention (full_attention)
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 256;
    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    int mrope_section[3] = {11, 11, 10};

    // QSA Indexer
    int indexer_n_heads = 4;
    int indexer_kv_heads = 1;
    int indexer_head_dim = 128;
    int indexer_compress_ratio = 4;
    int indexer_budget = 2048;

    // MoE + Shared Expert
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 512;
    int shared_expert_intermediate_size = 512;
    bool norm_topk_prob = true;

    // PLE / Engram N-gram table
    std::vector<int> ple_layer_ids = {2};  // 1-indexed in HF config -> layer_idx = id - 1
    int ple_embed_dim = 2048;
    int ple_conv_kernel_size = 4;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int64_t ngram_vocab_size_base = 10000000;
    int make_ngram_vocab_size_divisible_by = 512;
    int split_ngram_parts = 128;
    int64_t ple_seed = 42;

    // Lightning MTP head
    bool has_mtp = true;
    int mtp_num_hidden_layers = 1;
    float mtp_rope_theta = 10000000.0f;

    // MLX quantization metadata
    QuantSpec default_quant;
    std::unordered_map<std::string, QuantSpec> module_quant;

    // Derived helpers
    int hc_hidden_size() const { return hc_count * hidden_size; }
    int rotary_dim() const { return static_cast<int>(head_dim * partial_rotary_factor); }
    int indexer_block_topk() const { return indexer_budget / indexer_compress_ratio; }
    int gdn_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
    int gdn_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
    int gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_value_dim(); }
    int ple_ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int ple_head_dim() const { return ple_embed_dim / ple_ngram_heads(); }
    int ple_conv_state_len() const { return (ple_conv_kernel_size - 1) * ngram_size; }

    int num_linear_layers() const {
        if (is_linear_layer.empty() && full_attention_interval > 0) {
            return num_hidden_layers - (num_hidden_layers / full_attention_interval);
        }
        int n = 0;
        for (bool b : is_linear_layer) if (b) ++n;
        return n;
    }
    int num_full_layers() const {
        return num_hidden_layers - num_linear_layers();
    }
    int ple_index_for_layer(int layer_idx) const {
        for (size_t i = 0; i < ple_layer_ids.size(); ++i) {
            if (ple_layer_ids[i] == layer_idx + 1) return static_cast<int>(i);
        }
        return -1;
    }

    QuantSpec quant_for_module(const std::string& module_name) const {
        auto it = module_quant.find(module_name);
        if (it != module_quant.end()) return it->second;
        return default_quant;
    }
};

bool load_qwen4_config(const std::string& model_dir, Qwen4Config& out, std::string* err = nullptr);

}  // namespace qwen4
