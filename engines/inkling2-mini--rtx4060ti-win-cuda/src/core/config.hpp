#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ink4060 {

struct LoopConfig {
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;
    bool is_varloop = false;
};

struct MtpConfig {
    bool enabled = false;
    int hidden_size = 2304;
    int num_hidden_layers = 3;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int intermediate_size = 9216;
    int sliding_window_size = 1024;
    int block_size = 8;
    int markov_rank = 256;
    float rope_theta = 1000000.0f;
    float rms_norm_eps = 1e-6f;
    std::vector<int> local_layer_ids = {0, 2};
    std::vector<int> target_layer_ids = {5, 23, 41, 48};
};

struct VisionConfig {
    bool enabled = false;
    std::string model_type = "inkling2_vision";
    int text_hidden_size = 2304;
    int temporal_patch_size = 2;
    int native_patch_size = 20;
    int adapter_merge_size = 2;
    int projection_hidden_dim = 4096;
    bool projector_bias = false;
    int hidden_size = 1024;
    int num_hidden_layers = 23;
    int num_attention_heads = 16;
    float mlp_ratio = 4.0f;
    int posemb_grid_size = 32;
    float layer_norm_eps = 1e-5f;

    int head_dim() const { return hidden_size / num_attention_heads; }
    int mlp_dim() const { return static_cast<int>(hidden_size * mlp_ratio); }
    int merged_patch_pixels() const { return native_patch_size * adapter_merge_size; }
};

struct VisitSpec {
    int visit_id = 0;            // 0..47
    int physical_layer = 0;      // 0..23
    int pass_idx = 0;            // 0 for outer & pass 0 of core; 1, 2 for repeated core passes
    bool is_core = false;        // physical_layer in [core_start, core_end)
    bool uses_controller = false;// is_core && pass_idx > 0
    bool is_global = false;      // physical_layer in {5, 11, 17, 23}
    int global_visit_idx = -1;   // 0..7 if is_global, else -1
    int local_visit_idx = -1;    // 0..39 if !is_global, else -1
    int attn_res_block = 0;      // visit_id / n_layers_per_attn_res_block (0..7)
    bool closes_attn_res_block = false; // (visit_id + 1) % n_layers_per_attn_res_block == 0
    int msg_bank0_block = -1;    // previous pass completed block 0 (for uses_controller)
    int msg_bank1_block = -1;    // previous pass completed block 1 (for uses_controller)
    int drafter_tap_idx = -1;    // 0, 1, 2 if visit_id in {5, 23, 41}, else -1 (tap 3 is post-norm 48)
};

struct InklingConfig {
    std::string model_type = "inkling2_loop";
    int eos_token_id = 200006;

    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int model_max_length = 1048576;

    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;
    int n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values = true;

    float log_scaling_n_floor = 8192.0f;
    float log_scaling_alpha = 0.1f;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;
    float final_logit_softcapping = 30.0f;
    bool use_value_norm_no_gamma = true;

    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int n_shared_experts = 0;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    bool use_gate_bias = true;

    std::vector<int> local_layer_ids = {
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22
    };

    LoopConfig loop;
    MtpConfig mtp;
    VisionConfig vision;

    // Derived visit plan
    std::vector<VisitSpec> visits;
    int num_global_visits = 0;
    int num_local_visits = 0;
    int num_attn_res_blocks = 0;

    int kv_width() const { return num_key_value_heads * head_dim; }
    int q_width() const { return num_attention_heads * head_dim; }
    int num_visits() const { return static_cast<int>(visits.size()); }

    // Total ShortConv FP32 elements per visit: 3 history taps * (attn_sconv + mlp_sconv + k_sconv + v_sconv)
    size_t conv_state_floats_per_visit() const {
        const size_t taps = static_cast<size_t>(sconv_kernel_size - 1);
        return taps * (2 * static_cast<size_t>(hidden_size) + 2 * static_cast<size_t>(kv_width()));
    }
    size_t conv_state_bytes_total() const {
        return static_cast<size_t>(num_visits()) * conv_state_floats_per_visit() * sizeof(float);
    }

    bool build_plan(std::string* err = nullptr);
    static bool load_from_json_file(const std::string& path, InklingConfig& out, std::string* err = nullptr);
    static bool parse_from_json_str(const std::string& json_text, InklingConfig& out, std::string* err = nullptr);
};

}  // namespace ink4060
