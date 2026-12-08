#include "core/config.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace ink4060 {

namespace {

// Minimal strict JSON subset extractor for config.json (handles nested objects, numbers, bools, strings, int arrays).
struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char* start = s.c_str() + pos;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) return false;
        pos = static_cast<size_t>(end - s.c_str());
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s.compare(pos, 4, "true") == 0) {
            pos += 4;
            out = true;
            return true;
        }
        if (s.compare(pos, 5, "false") == 0) {
            pos += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool parse_null() {
        skip_ws();
        if (s.compare(pos, 4, "null") == 0) {
            pos += 4;
            return true;
        }
        return false;
    }

    bool parse_int_array(std::vector<int>& out) {
        if (!consume('[')) return false;
        out.clear();
        if (consume(']')) return true;
        while (true) {
            double v = 0;
            if (!parse_number(v)) return false;
            out.push_back(static_cast<int>(v));
            if (consume(']')) return true;
            if (!consume(',')) return false;
        }
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        double num = 0;
        return parse_number(num);
    }
};

bool parse_loop_obj(JsonCursor& cur, LoopConfig& lc) {
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        double d = 0;
        bool b = false;
        if (key == "core_start") { if (!cur.parse_number(d)) return false; lc.core_start = static_cast<int>(d); }
        else if (key == "core_end") { if (!cur.parse_number(d)) return false; lc.core_end = static_cast<int>(d); }
        else if (key == "num_passes") { if (!cur.parse_number(d)) return false; lc.num_passes = static_cast<int>(d); }
        else if (key == "gate_rank") { if (!cur.parse_number(d)) return false; lc.gate_rank = static_cast<int>(d); }
        else if (key == "is_varloop") { if (!cur.parse_bool(b)) return false; lc.is_varloop = b; }
        else if (!cur.skip_value()) return false;

        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

bool parse_text_obj(JsonCursor& cur, InklingConfig& cfg) {
    if (!cur.consume('{')) return false;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        double d = 0;
        bool b = false;
        if (key == "hidden_size") { if (!cur.parse_number(d)) return false; cfg.hidden_size = static_cast<int>(d); }
        else if (key == "num_hidden_layers") { if (!cur.parse_number(d)) return false; cfg.num_hidden_layers = static_cast<int>(d); }
        else if (key == "vocab_size") { if (!cur.parse_number(d)) return false; cfg.vocab_size = static_cast<int>(d); }
        else if (key == "unpadded_vocab_size") { if (!cur.parse_number(d)) return false; cfg.unpadded_vocab_size = static_cast<int>(d); }
        else if (key == "model_max_length") { if (!cur.parse_number(d)) return false; cfg.model_max_length = static_cast<int>(d); }
        else if (key == "num_attention_heads") { if (!cur.parse_number(d)) return false; cfg.num_attention_heads = static_cast<int>(d); }
        else if (key == "num_key_value_heads") { if (!cur.parse_number(d)) return false; cfg.num_key_value_heads = static_cast<int>(d); }
        else if (key == "head_dim") { if (!cur.parse_number(d)) return false; cfg.head_dim = static_cast<int>(d); }
        else if (key == "d_rel") { if (!cur.parse_number(d)) return false; cfg.d_rel = static_cast<int>(d); }
        else if (key == "rel_extent") { if (!cur.parse_number(d)) return false; cfg.rel_extent = static_cast<int>(d); }
        else if (key == "sliding_window_size") { if (!cur.parse_number(d)) return false; cfg.sliding_window_size = static_cast<int>(d); }
        else if (key == "sconv_kernel_size") { if (!cur.parse_number(d)) return false; cfg.sconv_kernel_size = static_cast<int>(d); }
        else if (key == "n_layers_per_attn_res_block") { if (!cur.parse_number(d)) return false; cfg.n_layers_per_attn_res_block = static_cast<int>(d); }
        else if (key == "attn_res_normalize_values") { if (!cur.parse_bool(b)) return false; cfg.attn_res_normalize_values = b; }
        else if (key == "log_scaling_n_floor") { if (!cur.parse_number(d)) return false; cfg.log_scaling_n_floor = static_cast<float>(d); }
        else if (key == "log_scaling_alpha") { if (!cur.parse_number(d)) return false; cfg.log_scaling_alpha = static_cast<float>(d); }
        else if (key == "rms_norm_eps") { if (!cur.parse_number(d)) return false; cfg.rms_norm_eps = static_cast<float>(d); }
        else if (key == "qk_l2_clip_threshold") { if (!cur.parse_number(d)) return false; cfg.qk_l2_clip_threshold = static_cast<float>(d); }
        else if (key == "rel_l2_clip_threshold") { if (!cur.parse_number(d)) return false; cfg.rel_l2_clip_threshold = static_cast<float>(d); }
        else if (key == "final_logit_softcapping") { if (!cur.parse_number(d)) return false; cfg.final_logit_softcapping = static_cast<float>(d); }
        else if (key == "use_value_norm_no_gamma") { if (!cur.parse_bool(b)) return false; cfg.use_value_norm_no_gamma = b; }
        else if (key == "n_routed_experts") { if (!cur.parse_number(d)) return false; cfg.n_routed_experts = static_cast<int>(d); }
        else if (key == "num_experts_per_tok") { if (!cur.parse_number(d)) return false; cfg.num_experts_per_tok = static_cast<int>(d); }
        else if (key == "n_shared_experts") { if (!cur.parse_number(d)) return false; cfg.n_shared_experts = static_cast<int>(d); }
        else if (key == "intermediate_size") { if (!cur.parse_number(d)) return false; cfg.intermediate_size = static_cast<int>(d); }
        else if (key == "mlp_gate_softcap") { if (!cur.parse_number(d)) return false; cfg.mlp_gate_softcap = static_cast<float>(d); }
        else if (key == "mlp_up_softcap") { if (!cur.parse_number(d)) return false; cfg.mlp_up_softcap = static_cast<float>(d); }
        else if (key == "route_scale") { if (!cur.parse_number(d)) return false; cfg.route_scale = static_cast<float>(d); }
        else if (key == "use_gate_bias") { if (!cur.parse_bool(b)) return false; cfg.use_gate_bias = b; }
        else if (key == "local_layer_ids") {
            if (!cur.parse_int_array(cfg.local_layer_ids)) return false;
        } else if (key == "loop_config") {
            if (!parse_loop_obj(cur, cfg.loop)) return false;
        } else if (!cur.skip_value()) {
            return false;
        }

        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

bool parse_mtp_obj(JsonCursor& cur, MtpConfig& mtp) {
    if (cur.parse_null()) {
        mtp.enabled = false;
        return true;
    }
    if (!cur.consume('{')) return false;
    mtp.enabled = true;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        double d = 0;
        if (key == "hidden_size") { if (!cur.parse_number(d)) return false; mtp.hidden_size = static_cast<int>(d); }
        else if (key == "num_hidden_layers") { if (!cur.parse_number(d)) return false; mtp.num_hidden_layers = static_cast<int>(d); }
        else if (key == "num_attention_heads") { if (!cur.parse_number(d)) return false; mtp.num_attention_heads = static_cast<int>(d); }
        else if (key == "num_key_value_heads") { if (!cur.parse_number(d)) return false; mtp.num_key_value_heads = static_cast<int>(d); }
        else if (key == "head_dim") { if (!cur.parse_number(d)) return false; mtp.head_dim = static_cast<int>(d); }
        else if (key == "intermediate_size") { if (!cur.parse_number(d)) return false; mtp.intermediate_size = static_cast<int>(d); }
        else if (key == "sliding_window_size") { if (!cur.parse_number(d)) return false; mtp.sliding_window_size = static_cast<int>(d); }
        else if (key == "block_size") { if (!cur.parse_number(d)) return false; mtp.block_size = static_cast<int>(d); }
        else if (key == "markov_rank") { if (!cur.parse_number(d)) return false; mtp.markov_rank = static_cast<int>(d); }
        else if (key == "rope_theta") { if (!cur.parse_number(d)) return false; mtp.rope_theta = static_cast<float>(d); }
        else if (key == "rms_norm_eps") { if (!cur.parse_number(d)) return false; mtp.rms_norm_eps = static_cast<float>(d); }
        else if (key == "local_layer_ids") {
            if (!cur.parse_int_array(mtp.local_layer_ids)) return false;
        } else if (key == "target_layer_ids") {
            if (!cur.parse_int_array(mtp.target_layer_ids)) return false;
        } else if (!cur.skip_value()) {
            return false;
        }

        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

bool parse_vision_obj(JsonCursor& cur, VisionConfig& vc) {
    if (cur.parse_null()) {
        vc.enabled = false;
        return true;
    }
    if (!cur.consume('{')) return false;
    vc.enabled = true;
    if (cur.consume('}')) return true;
    while (true) {
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;
        double d = 0;
        bool b = false;
        if (key == "model_type") { if (!cur.parse_string(vc.model_type)) return false; }
        else if (key == "text_hidden_size") { if (!cur.parse_number(d)) return false; vc.text_hidden_size = static_cast<int>(d); }
        else if (key == "temporal_patch_size") { if (!cur.parse_number(d)) return false; vc.temporal_patch_size = static_cast<int>(d); }
        else if (key == "native_patch_size") { if (!cur.parse_number(d)) return false; vc.native_patch_size = static_cast<int>(d); }
        else if (key == "adapter_merge_size") { if (!cur.parse_number(d)) return false; vc.adapter_merge_size = static_cast<int>(d); }
        else if (key == "projection_hidden_dim") { if (!cur.parse_number(d)) return false; vc.projection_hidden_dim = static_cast<int>(d); }
        else if (key == "projector_bias") { if (!cur.parse_bool(b)) return false; vc.projector_bias = b; }
        else if (key == "hidden_size") { if (!cur.parse_number(d)) return false; vc.hidden_size = static_cast<int>(d); }
        else if (key == "num_hidden_layers") { if (!cur.parse_number(d)) return false; vc.num_hidden_layers = static_cast<int>(d); }
        else if (key == "num_attention_heads") { if (!cur.parse_number(d)) return false; vc.num_attention_heads = static_cast<int>(d); }
        else if (key == "mlp_ratio") { if (!cur.parse_number(d)) return false; vc.mlp_ratio = static_cast<float>(d); }
        else if (key == "posemb_grid_size") { if (!cur.parse_number(d)) return false; vc.posemb_grid_size = static_cast<int>(d); }
        else if (key == "layer_norm_eps") { if (!cur.parse_number(d)) return false; vc.layer_norm_eps = static_cast<float>(d); }
        else if (!cur.skip_value()) return false;

        if (cur.consume('}')) return true;
        if (!cur.consume(',')) return false;
    }
}

}  // namespace

bool InklingConfig::build_plan(std::string* err) {
    if (model_type != "inkling2_loop") {
        if (err) *err = "Unsupported model_type: " + model_type + " (expected inkling2_loop)";
        return false;
    }
    if (loop.is_varloop) {
        if (err) *err = "Refused: loop_config.is_varloop=true is not supported";
        return false;
    }
    if (loop.core_start < 0 || loop.core_end > num_hidden_layers || loop.core_start >= loop.core_end || loop.num_passes < 1) {
        if (err) *err = "Invalid loop_config bounds";
        return false;
    }
    if (n_layers_per_attn_res_block <= 0) {
        if (err) *err = "Invalid n_layers_per_attn_res_block";
        return false;
    }
    if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
        (num_attention_heads % num_key_value_heads) != 0 || head_dim <= 0 || sconv_kernel_size < 1) {
        if (err) *err = "Invalid attention or ShortConv dimensions";
        return false;
    }
    const int core_len = loop.core_end - loop.core_start;
    if (loop.core_start % n_layers_per_attn_res_block != 0 ||
        core_len % n_layers_per_attn_res_block != 0) {
        if (err) *err = "Loop core_start and core length must be multiples of n_layers_per_attn_res_block";
        return false;
    }

    std::unordered_set<int> local_set(local_layer_ids.begin(), local_layer_ids.end());

    visits.clear();
    num_global_visits = 0;
    num_local_visits = 0;

    auto add_visit = [&](int phys_layer, int pass_idx, bool is_core) {
        VisitSpec v{};
        v.visit_id = static_cast<int>(visits.size());
        v.physical_layer = phys_layer;
        v.pass_idx = pass_idx;
        v.is_core = is_core;
        v.uses_controller = is_core && pass_idx > 0;
        v.is_global = (local_set.find(phys_layer) == local_set.end());
        if (v.is_global) {
            v.global_visit_idx = num_global_visits++;
        } else {
            v.local_visit_idx = num_local_visits++;
        }
        v.attn_res_block = v.visit_id / n_layers_per_attn_res_block;
        v.closes_attn_res_block = ((v.visit_id + 1) % n_layers_per_attn_res_block == 0);
        if (v.uses_controller) {
            const int blocks_per_core = core_len / n_layers_per_attn_res_block;
            const int prev_pass_start_visit = loop.core_start + (pass_idx - 1) * core_len;
            const int first_prev_block = prev_pass_start_visit / n_layers_per_attn_res_block;
            // Mini's core has 2 AttnRes blocks per pass (layers 6..11 and 12..17).
            v.msg_bank0_block = first_prev_block;
            v.msg_bank1_block = (blocks_per_core >= 2) ? (first_prev_block + 1) : first_prev_block;
        }
        if (mtp.enabled) {
            for (size_t i = 0; i < mtp.target_layer_ids.size(); ++i) {
                if (mtp.target_layer_ids[i] == v.visit_id) {
                    v.drafter_tap_idx = static_cast<int>(i);
                    break;
                }
            }
        }
        visits.push_back(v);
    };

    // Prelude layers [0, core_start)
    for (int l = 0; l < loop.core_start; ++l) add_visit(l, 0, false);
    // Looped core layers [core_start, core_end) x num_passes
    for (int p = 0; p < loop.num_passes; ++p) {
        for (int l = loop.core_start; l < loop.core_end; ++l) add_visit(l, p, true);
    }
    // Epilogue layers [core_end, num_hidden_layers)
    for (int l = loop.core_end; l < num_hidden_layers; ++l) add_visit(l, 0, false);

    num_attn_res_blocks = (static_cast<int>(visits.size()) + n_layers_per_attn_res_block - 1) / n_layers_per_attn_res_block;
    return true;
}

bool InklingConfig::parse_from_json_str(const std::string& json_text, InklingConfig& out, std::string* err) {
    out = InklingConfig{};
    JsonCursor cur{json_text, 0};
    if (!cur.consume('{')) {
        if (err) *err = "Invalid JSON: expected '{'";
        return false;
    }
    if (!cur.consume('}')) {
        while (true) {
            std::string key;
            if (!cur.parse_string(key) || !cur.consume(':')) {
                if (err) *err = "Invalid JSON key/colon near offset " + std::to_string(cur.pos);
                return false;
            }
            if (key == "model_type") {
                if (!cur.parse_string(out.model_type)) return false;
            } else if (key == "eos_token_id") {
                double d = 0;
                if (!cur.parse_number(d)) return false;
                out.eos_token_id = static_cast<int>(d);
            } else if (key == "text_config") {
                if (!parse_text_obj(cur, out)) {
                    if (err) *err = "Failed parsing text_config";
                    return false;
                }
            } else if (key == "mtp_config") {
                if (!parse_mtp_obj(cur, out.mtp)) {
                    if (err) *err = "Failed parsing mtp_config";
                    return false;
                }
            } else if (key == "vision_config") {
                if (!parse_vision_obj(cur, out.vision)) {
                    if (err) *err = "Failed parsing vision_config";
                    return false;
                }
            } else {
                if (!cur.skip_value()) {
                    if (err) *err = "Failed skipping key: " + key;
                    return false;
                }
            }

            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err) *err = "Invalid JSON: expected ',' or '}'";
                return false;
            }
        }
    }
    return out.build_plan(err);
}

bool InklingConfig::load_from_json_file(const std::string& path, InklingConfig& out, std::string* err) {
    std::ifstream f(utf8_or_acp_to_path(path));
    if (!f) {
        if (err) *err = "Cannot open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return parse_from_json_str(ss.str(), out, err);
}

}  // namespace ink4060
