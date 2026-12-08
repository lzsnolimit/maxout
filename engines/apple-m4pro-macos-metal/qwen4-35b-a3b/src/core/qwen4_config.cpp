#include "core/qwen4_config.hpp"
#include "core/json_lite.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace qwen4 {

namespace {

bool read_file_to_string(const std::string& path, std::string& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

QuantSpec parse_quant_spec(const JsonValue& v, const QuantSpec& fallback) {
    QuantSpec q = fallback;
    if (!v.is_object()) return q;
    if (const auto* b = v.get("bits")) q.bits = static_cast<int>(b->as_int(q.bits));
    if (const auto* g = v.get("group_size")) q.group_size = static_cast<int>(g->as_int(q.group_size));
    if (const auto* m = v.get("mode"); m && m->is_string()) {
        q.affine = (m->as_string() == "affine");
    }
    return q;
}

}  // namespace

bool load_qwen4_config(const std::string& model_dir, Qwen4Config& out, std::string* err) {
    const std::filesystem::path dir(model_dir);
    std::string raw;
    if (!read_file_to_string((dir / "config.json").string(), raw, err)) {
        return false;
    }

    JsonValue root;
    if (!parse_json(raw, root, err)) {
        if (err) *err = "config.json parse error: " + *err;
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "config.json root is not an object";
        return false;
    }

    const JsonValue* tc = root.get("text_config");
    if (!tc || !tc->is_object()) tc = &root;

    auto get_int = [&](const char* k, int def) -> int {
        if (const auto* v = tc->get(k); v && v->is_number()) return static_cast<int>(v->as_int(def));
        if (const auto* v = root.get(k); v && v->is_number()) return static_cast<int>(v->as_int(def));
        return def;
    };
    auto get_i64 = [&](const char* k, int64_t def) -> int64_t {
        if (const auto* v = tc->get(k); v && v->is_number()) return v->as_int(def);
        if (const auto* v = root.get(k); v && v->is_number()) return v->as_int(def);
        return def;
    };
    auto get_flt = [&](const char* k, float def) -> float {
        if (const auto* v = tc->get(k); v && v->is_number()) return static_cast<float>(v->as_double(def));
        if (const auto* v = root.get(k); v && v->is_number()) return static_cast<float>(v->as_double(def));
        return def;
    };
    auto get_bool = [&](const char* k, bool def) -> bool {
        if (const auto* v = tc->get(k); v && v->is_bool()) return v->as_bool(def);
        if (const auto* v = root.get(k); v && v->is_bool()) return v->as_bool(def);
        return def;
    };

    out = Qwen4Config{};
    out.hidden_size = get_int("hidden_size", out.hidden_size);
    out.num_hidden_layers = get_int("num_hidden_layers", out.num_hidden_layers);
    out.vocab_size = get_int("vocab_size", out.vocab_size);
    if (const auto* eos = tc->get("eos_token_id")) {
        if (eos->is_number()) out.eos_token_id = static_cast<int>(eos->as_int(out.eos_token_id));
        else if (eos->is_array() && !eos->arr.empty()) out.eos_token_id = static_cast<int>(eos->arr[0].as_int(out.eos_token_id));
    }
    out.bos_token_id = get_int("bos_token_id", out.eos_token_id);
    out.rms_norm_eps = get_flt("rms_norm_eps", out.rms_norm_eps);
    out.tie_word_embeddings = get_bool("tie_word_embeddings", out.tie_word_embeddings);
    out.max_position_embeddings = get_int("max_position_embeddings", out.max_position_embeddings);

    out.hc_count = get_int("hc_count", out.hc_count);
    out.hc_lowrank = get_int("hc_lowrank", out.hc_lowrank);
    out.full_attention_interval = get_int("full_attention_interval", out.full_attention_interval);

    out.is_linear_layer.clear();
    if (const auto* lt = tc->get("layer_types"); lt && lt->is_array() && !lt->arr.empty()) {
        out.is_linear_layer.reserve(lt->arr.size());
        for (const auto& item : lt->arr) {
            out.is_linear_layer.push_back(item.is_string() && item.as_string() == "linear_attention");
        }
    } else {
        out.is_linear_layer.resize(out.num_hidden_layers, true);
        for (int i = 0; i < out.num_hidden_layers; ++i) {
            out.is_linear_layer[i] = ((i + 1) % out.full_attention_interval != 0);
        }
    }

    out.linear_num_key_heads = get_int("linear_num_key_heads", out.linear_num_key_heads);
    out.linear_key_head_dim = get_int("linear_key_head_dim", out.linear_key_head_dim);
    out.linear_num_value_heads = get_int("linear_num_value_heads", out.linear_num_value_heads);
    out.linear_value_head_dim = get_int("linear_value_head_dim", out.linear_value_head_dim);
    out.linear_conv_kernel_dim = get_int("linear_conv_kernel_dim", out.linear_conv_kernel_dim);
    if (const auto* og = tc->get("output_gate_type"); og && og->is_string()) {
        out.output_gate_sigmoid = (og->as_string() == "sigmoid");
    }

    out.num_attention_heads = get_int("num_attention_heads", out.num_attention_heads);
    out.num_key_value_heads = get_int("num_key_value_heads", out.num_key_value_heads);
    out.head_dim = get_int("head_dim", out.head_dim);
    out.partial_rotary_factor = get_flt("partial_rotary_factor", out.partial_rotary_factor);
    out.rope_theta = get_flt("rope_theta", out.rope_theta);
    if (const auto* rp = tc->get("rope_parameters"); rp && rp->is_object()) {
        if (const auto* th = rp->get("rope_theta"); th && th->is_number()) {
            out.rope_theta = static_cast<float>(th->as_double(out.rope_theta));
        }
        if (const auto* pr = rp->get("partial_rotary_factor"); pr && pr->is_number()) {
            out.partial_rotary_factor = static_cast<float>(pr->as_double(out.partial_rotary_factor));
        }
        if (const auto* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->arr.size() >= 3) {
            for (int i = 0; i < 3; ++i) out.mrope_section[i] = static_cast<int>(ms->arr[i].as_int(out.mrope_section[i]));
        }
    }

    out.indexer_n_heads = get_int("indexer_n_heads", out.indexer_n_heads);
    out.indexer_kv_heads = get_int("indexer_kv_heads", out.indexer_kv_heads);
    out.indexer_head_dim = get_int("indexer_head_dim", out.indexer_head_dim);
    out.indexer_compress_ratio = get_int("indexer_compress_ratio", out.indexer_compress_ratio);
    out.indexer_budget = get_int("indexer_budget", out.indexer_budget);

    out.num_experts = get_int("num_experts", out.num_experts);
    out.num_experts_per_tok = get_int("num_experts_per_tok", out.num_experts_per_tok);
    out.moe_intermediate_size = get_int("moe_intermediate_size", out.moe_intermediate_size);
    out.shared_expert_intermediate_size = get_int("shared_expert_intermediate_size", out.shared_expert_intermediate_size);
    out.norm_topk_prob = get_bool("norm_topk_prob", true);

    out.ple_layer_ids.clear();
    if (const auto* pl = tc->get("ple_layer_ids"); pl && pl->is_array()) {
        for (const auto& item : pl->arr) {
            if (item.is_number()) out.ple_layer_ids.push_back(static_cast<int>(item.as_int()));
        }
    }
    out.ple_embed_dim = get_int("ple_embed_dim", out.ple_embed_dim);
    out.ple_conv_kernel_size = get_int("ple_conv_kernel_size", out.ple_conv_kernel_size);
    out.ngram_size = get_int("ngram_size", out.ngram_size);
    out.heads_per_ngram = get_int("heads_per_ngram", out.heads_per_ngram);
    out.ngram_vocab_size_base = get_i64("ngram_vocab_size_base", out.ngram_vocab_size_base);
    out.make_ngram_vocab_size_divisible_by = get_int("make_ngram_vocab_size_divisible_by", out.make_ngram_vocab_size_divisible_by);
    out.split_ngram_parts = get_int("split_ngram_parts", out.split_ngram_parts);
    out.ple_seed = get_i64("seed", 42);

    out.mtp_num_hidden_layers = get_int("mtp_num_hidden_layers", out.mtp_num_hidden_layers);
    out.has_mtp = (out.mtp_num_hidden_layers > 0);
    if (const auto* mtp = tc->get("mtp"); mtp && mtp->is_object()) {
        if (const auto* nl = mtp->get("num_hidden_layers"); nl && nl->is_number()) {
            out.mtp_num_hidden_layers = static_cast<int>(nl->as_int(out.mtp_num_hidden_layers));
            out.has_mtp = (out.mtp_num_hidden_layers > 0);
        }
        if (const auto* th = mtp->get("rope_theta"); th && th->is_number()) {
            out.mtp_rope_theta = static_cast<float>(th->as_double(out.mtp_rope_theta));
        }
    }

    // MLX quantization config (root.quantization or root.quantization_config)
    const JsonValue* qcfg = root.get("quantization");
    if (!qcfg || !qcfg->is_object()) qcfg = root.get("quantization_config");
    if (qcfg && qcfg->is_object()) {
        out.default_quant = parse_quant_spec(*qcfg, out.default_quant);
        for (const auto& [k, v] : qcfg->obj) {
            if (v.is_object()) {
                out.module_quant.emplace(k, parse_quant_spec(v, out.default_quant));
            }
        }
    }

    // Optional tokenizer_config.json lookup for <|im_end|>
    std::string tok_raw;
    if (read_file_to_string((dir / "tokenizer_config.json").string(), tok_raw, nullptr)) {
        JsonValue tok_json;
        if (parse_json(tok_raw, tok_json, nullptr)) {
            if (const auto* atd = tok_json.get("added_tokens_decoder"); atd && atd->is_object()) {
                for (const auto& [id_str, info] : atd->obj) {
                    if (const auto* c = info.get("content"); c && c->is_string() && c->as_string() == "<|im_end|>") {
                        out.im_end_token_id = std::atoi(id_str.c_str());
                    }
                }
            }
        }
    }

    return true;
}

}  // namespace qwen4
