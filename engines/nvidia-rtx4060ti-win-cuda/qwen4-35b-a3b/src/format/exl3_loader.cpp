#include "format/exl3_loader.hpp"
#include "core/json_lite.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace qwen4 {

namespace {

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct TensorLoc {
    int file_idx = -1;
    uint64_t file_offset = 0;
    uint64_t n_bytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t slab_offset = 0;
};

bool parse_st_file(
    const std::string& path,
    int file_idx,
    std::unordered_map<std::string, TensorLoc>& out_map,
    size_t& skipped_vision_bytes,
    std::string* err
) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open safetensors file: " + path;
        return false;
    }
    uint64_t hdr_len = 0;
    ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!ifs || hdr_len == 0 || hdr_len > (256ULL << 20)) {
        if (err) *err = "invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
    ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    if (!ifs) {
        if (err) *err = "failed to read safetensors header in " + path;
        return false;
    }
    const uint64_t data_base = 8ULL + hdr_len;

    JsonValue hdr;
    if (!parse_json(hdr_str, hdr, err) || !hdr.is_object()) {
        if (err) *err = "invalid JSON header in " + path;
        return false;
    }

    for (const auto& [name, val] : hdr.obj) {
        if (name == "__metadata__" || !val.is_object()) continue;
        const auto* offs = val.get("data_offsets");
        const auto* dt = val.get("dtype");
        const auto* sh = val.get("shape");
        if (!offs || !offs->is_array() || offs->arr.size() != 2 || !dt || !dt->is_string() || !sh || !sh->is_array()) {
            continue;
        }
        uint64_t b0 = static_cast<uint64_t>(offs->arr[0].as_int(0));
        uint64_t b1 = static_cast<uint64_t>(offs->arr[1].as_int(0));
        if (b1 < b0) continue;
        const uint64_t nbytes = b1 - b0;

        // Skip vision weights at load time (Lazy Vision = 0 MiB permanent VRAM).
        if (name.rfind("model.visual.", 0) == 0) {
            skipped_vision_bytes += static_cast<size_t>(nbytes);
            continue;
        }
        // Skip tiny scalar marker tensors (`*.mul1`) - verified implicitly, no VRAM needed.
        if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".mul1") == 0) {
            continue;
        }

        TensorLoc loc;
        loc.file_idx = file_idx;
        loc.file_offset = data_base + b0;
        loc.n_bytes = nbytes;
        loc.dtype = dt->as_string();
        for (const auto& d : sh->arr) loc.shape.push_back(d.as_int(0));
        out_map[name] = std::move(loc);
    }
    return true;
}

}  // namespace

Qwen4Exl3Weights::~Qwen4Exl3Weights() {
    unload();
}

void Qwen4Exl3Weights::unload() {
    if (slab_) {
        cudaFree(slab_);
        slab_ = nullptr;
    }
    slab_bytes_ = 0;
    skipped_vision_bytes_ = 0;
    load_seconds_ = 0.0;
    embed_tokens_ = Exl3EmbeddingTable{};
    layers_.clear();
    final_mixer_ = HyperConnectionWeights{};
    lm_head_ = Exl3Matrix{};
    mtp_ = Qwen4MtpWeights{};
}

bool Qwen4Exl3Weights::load(
    const std::string& model_dir,
    const Qwen4Config& cfg,
    bool load_mtp,
    const std::string& mtp_file_override,
    std::string* err
) {
    unload();
    const auto t0 = std::chrono::steady_clock::now();
    const std::filesystem::path dir(model_dir);

    std::vector<std::string> files;
    // Collect model-*.safetensors sorted lexicographically
    for (const auto& ent : std::filesystem::directory_iterator(dir)) {
        if (!ent.is_regular_file()) continue;
        std::string fn = ent.path().filename().string();
        if (fn.rfind("model-", 0) == 0 && fn.size() > 12 &&
            fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
            files.push_back(ent.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::filesystem::path single = dir / "model.safetensors";
        if (std::filesystem::exists(single)) files.push_back(single.string());
    }
    if (files.empty()) {
        if (err) *err = "no model*.safetensors found in " + model_dir;
        return false;
    }

    if (load_mtp) {
        std::string mtp_path = mtp_file_override;
        if (mtp_path.empty()) {
            std::filesystem::path p2 = dir / "mtp2.safetensors";
            std::filesystem::path p3 = dir / "mtp3.safetensors";
            if (std::filesystem::exists(p2)) mtp_path = p2.string();
            else if (std::filesystem::exists(p3)) mtp_path = p3.string();
        }
        if (!mtp_path.empty() && std::filesystem::exists(mtp_path)) {
            files.push_back(mtp_path);
        }
    }

    std::unordered_map<std::string, TensorLoc> locs;
    locs.reserve(131072);
    for (size_t fi = 0; fi < files.size(); ++fi) {
        if (!parse_st_file(files[fi], static_cast<int>(fi), locs, skipped_vision_bytes_, err)) {
            return false;
        }
    }

    // Assign 256-byte aligned offsets in one flat GPU slab + space for expert pointer tables.
    std::vector<TensorLoc*> ordered;
    ordered.reserve(locs.size());
    for (auto& [k, v] : locs) ordered.push_back(&v);
    std::sort(ordered.begin(), ordered.end(), [](const TensorLoc* a, const TensorLoc* b) {
        if (a->file_idx != b->file_idx) return a->file_idx < b->file_idx;
        return a->file_offset < b->file_offset;
    });

    size_t cursor = 0;
    for (TensorLoc* loc : ordered) {
        cursor = align_up(cursor, 256);
        loc->slab_offset = cursor;
        cursor += static_cast<size_t>(loc->n_bytes);
    }

    // Reserve device memory at tail of slab for per-layer MoeExpertDeviceEntry[256] tables.
    const int num_moe_tables = cfg.num_hidden_layers + (load_mtp ? 1 : 0);
    const size_t moe_table_bytes = align_up(static_cast<size_t>(cfg.num_experts) * sizeof(MoeExpertDeviceEntry), 256);
    cursor = align_up(cursor, 256);
    const size_t moe_tables_base = cursor;
    cursor += static_cast<size_t>(num_moe_tables) * moe_table_bytes;
    slab_bytes_ = align_up(cursor, 4096);

    cudaError_t ce = cudaMalloc(&slab_, slab_bytes_);
    if (ce != cudaSuccess) {
        if (err) {
            std::ostringstream oss;
            oss << "cudaMalloc(" << (slab_bytes_ / (1024.0 * 1024.0)) << " MiB) failed for EXL3 weight slab: "
                << cudaGetErrorString(ce);
            *err = oss.str();
        }
        unload();
        return false;
    }

    // Stream each file sequentially into GPU slab through a 32 MiB pinned host bounce buffer.
    constexpr size_t kBounceBytes = 32ULL << 20;
    void* bounce = nullptr;
    ce = cudaMallocHost(&bounce, kBounceBytes);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaMallocHost(32 MiB) failed: ") + cudaGetErrorString(ce);
        unload();
        return false;
    }

    uint8_t* slab_u8 = static_cast<uint8_t*>(slab_);
    for (size_t fi = 0; fi < files.size(); ++fi) {
        std::ifstream ifs(files[fi], std::ios::binary);
        if (!ifs) {
            cudaFreeHost(bounce);
            if (err) *err = "failed to re-open safetensors file: " + files[fi];
            unload();
            return false;
        }
        for (const TensorLoc* loc : ordered) {
            if (loc->file_idx != static_cast<int>(fi)) continue;
            ifs.seekg(static_cast<std::streamoff>(loc->file_offset), std::ios::beg);
            uint64_t rem = loc->n_bytes;
            size_t dst_off = loc->slab_offset;
            while (rem > 0) {
                size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kBounceBytes));
                ifs.read(static_cast<char*>(bounce), static_cast<std::streamsize>(chunk));
                if (!ifs) {
                    cudaFreeHost(bounce);
                    if (err) *err = "short read in " + files[fi];
                    unload();
                    return false;
                }
                ce = cudaMemcpy(slab_u8 + dst_off, bounce, chunk, cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    cudaFreeHost(bounce);
                    if (err) *err = std::string("cudaMemcpy weight upload failed: ") + cudaGetErrorString(ce);
                    unload();
                    return false;
                }
                dst_off += chunk;
                rem -= chunk;
            }
        }
    }
    cudaFreeHost(bounce);

    // Helper lambdas to bind typed device pointers cleanly.
    auto find_loc = [&](const std::string& name) -> const TensorLoc* {
        auto it = locs.find(name);
        return (it == locs.end()) ? nullptr : &it->second;
    };

    auto bind_dense = [&](const std::string& name, DenseF16Weight& out, bool required = true) -> bool {
        const TensorLoc* loc = find_loc(name);
        if (!loc) {
            if (required && err) *err = "missing required tensor: " + name;
            return !required;
        }
        out.ptr = reinterpret_cast<const uint16_t*>(slab_u8 + loc->slab_offset);
        out.is_bf16 = (loc->dtype == "BF16");
        if (loc->shape.size() == 1) {
            out.rows = 1;
            out.cols = static_cast<int>(loc->shape[0]);
        } else if (loc->shape.size() == 2) {
            out.rows = static_cast<int>(loc->shape[0]);
            out.cols = static_cast<int>(loc->shape[1]);
        } else if (loc->shape.size() == 3) {
            out.rows = static_cast<int>(loc->shape[0]);
            out.cols = static_cast<int>(loc->shape[1] * loc->shape[2]);
        }
        return true;
    };

    auto bind_exl3 = [&](const std::string& prefix, Exl3Matrix& out, bool required = true) -> bool {
        const TensorLoc* tr = find_loc(prefix + ".trellis");
        const TensorLoc* su = find_loc(prefix + ".suh");
        const TensorLoc* sv = find_loc(prefix + ".svh");
        if (!tr || !su || !sv) {
            if (required && err) *err = "missing EXL3 tensor group: " + prefix;
            return !required;
        }
        if (tr->shape.size() != 3 || (tr->shape[2] % 8) != 0) {
            if (err) *err = "unexpected EXL3 trellis shape for " + prefix;
            return false;
        }
        out.trellis = reinterpret_cast<const uint16_t*>(slab_u8 + tr->slab_offset);
        out.suh = reinterpret_cast<const uint16_t*>(slab_u8 + su->slab_offset);
        out.svh = reinterpret_cast<const uint16_t*>(slab_u8 + sv->slab_offset);
        out.in_features = static_cast<int>(tr->shape[0] * 16);
        out.out_features = static_cast<int>(tr->shape[1] * 16);
        out.k_x2 = static_cast<int>(tr->shape[2] / 8);
        return true;
    };

    auto bind_hc = [&](const std::string& prefix, HyperConnectionWeights& out, bool has_inject) -> bool {
        if (!bind_dense(prefix + ".hc_norm.weight", out.hc_norm)) return false;
        if (!bind_dense(prefix + ".input_mix_weight_down.weight", out.input_mix_down)) return false;
        if (!bind_dense(prefix + ".input_mix_weight_up.weight", out.input_mix_up)) return false;
        if (has_inject) {
            if (!bind_dense(prefix + ".block_inject_weight.weight", out.block_inject)) return false;
        }
        return true;
    };

    auto bind_qsa = [&](const std::string& prefix, QsaWeights& out) -> bool {
        if (!bind_exl3(prefix + ".q_proj", out.q_proj)) return false;
        if (!bind_exl3(prefix + ".k_proj", out.k_proj)) return false;
        if (!bind_exl3(prefix + ".v_proj", out.v_proj)) return false;
        if (!bind_exl3(prefix + ".o_proj", out.o_proj)) return false;
        if (!bind_dense(prefix + ".q_norm.weight", out.q_norm)) return false;
        if (!bind_dense(prefix + ".k_norm.weight", out.k_norm)) return false;
        if (!bind_exl3(prefix + ".indexer.index_qk_proj", out.index_qk_proj)) return false;
        if (!bind_dense(prefix + ".indexer.q_layernorm.weight", out.index_q_norm)) return false;
        if (!bind_dense(prefix + ".indexer.k_layernorm.weight", out.index_k_norm)) return false;
        return true;
    };

    auto bind_moe = [&](const std::string& prefix, int table_slot, MoeWeights& out) -> bool {
        if (!bind_dense(prefix + ".gate.weight", out.router_gate)) return false;
        if (!bind_dense(prefix + ".shared_expert_gate.weight", out.shared_expert_gate)) return false;
        if (!bind_exl3(prefix + ".shared_expert.gate_proj", out.shared_gate)) return false;
        if (!bind_exl3(prefix + ".shared_expert.up_proj", out.shared_up)) return false;
        if (!bind_exl3(prefix + ".shared_expert.down_proj", out.shared_down)) return false;

        out.experts_host.resize(static_cast<size_t>(cfg.num_experts));
        for (int e = 0; e < cfg.num_experts; ++e) {
            const std::string ep = prefix + ".experts." + std::to_string(e);
            Exl3Matrix g, u, d;
            if (!bind_exl3(ep + ".gate_proj", g) ||
                !bind_exl3(ep + ".up_proj", u) ||
                !bind_exl3(ep + ".down_proj", d)) {
                return false;
            }
            if (e == 0) out.expert_k_x2 = g.k_x2;
            auto& ent = out.experts_host[static_cast<size_t>(e)];
            ent.gate_trellis = g.trellis;
            ent.gate_suh = g.suh;
            ent.gate_svh = g.svh;
            ent.up_trellis = u.trellis;
            ent.up_suh = u.suh;
            ent.up_svh = u.svh;
            ent.down_trellis = d.trellis;
            ent.down_suh = d.suh;
            ent.down_svh = d.svh;
        }
        MoeExpertDeviceEntry* dev_tbl = reinterpret_cast<MoeExpertDeviceEntry*>(
            slab_u8 + moe_tables_base + static_cast<size_t>(table_slot) * moe_table_bytes
        );
        ce = cudaMemcpy(
            dev_tbl,
            out.experts_host.data(),
            out.experts_host.size() * sizeof(MoeExpertDeviceEntry),
            cudaMemcpyHostToDevice
        );
        if (ce != cudaSuccess) {
            if (err) *err = std::string("cudaMemcpy expert table failed: ") + cudaGetErrorString(ce);
            return false;
        }
        out.experts_dev = dev_tbl;
        return true;
    };

    // 1. Token embeddings
    {
        const TensorLoc* tr = find_loc("model.language_model.embed_tokens.trellis");
        const TensorLoc* sg = find_loc("model.language_model.embed_tokens.signs");
        if (!tr || !sg || tr->shape.size() != 2) {
            if (err) *err = "missing embed_tokens.trellis or embed_tokens.signs";
            unload();
            return false;
        }
        embed_tokens_.trellis = reinterpret_cast<const uint16_t*>(slab_u8 + tr->slab_offset);
        embed_tokens_.signs = reinterpret_cast<const uint16_t*>(slab_u8 + sg->slab_offset);
        embed_tokens_.vocab_size = static_cast<int>(tr->shape[0]);
        embed_tokens_.row_words_u16 = static_cast<int>(tr->shape[1]);
        embed_tokens_.hidden_size = cfg.hidden_size;
    }

    // 2. 40 Transformer layers
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    int qsa_counter = 0;
    int gdn_counter = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers_[static_cast<size_t>(l)];
        lw.is_linear = cfg.is_linear_layer[static_cast<size_t>(l)];
        const std::string lp = "model.language_model.layers." + std::to_string(l);

        if (!bind_hc(lp + ".attn_hyper_connection", lw.attn_hc, true) ||
            !bind_hc(lp + ".mlp_hyper_connection", lw.mlp_hc, true)) {
            unload();
            return false;
        }

        if (cfg.ple_index_for_layer(l) >= 0) {
            lw.ple.present = true;
            if (!bind_dense(lp + ".ple.key_proj.weight", lw.ple.key_proj) ||
                !bind_dense(lp + ".ple.value_proj.weight", lw.ple.value_proj) ||
                !bind_dense(lp + ".ple.conv1d.weight", lw.ple.conv1d) ||
                !bind_dense(lp + ".ple.norm_conv.weight", lw.ple.norm_conv) ||
                !bind_dense(lp + ".ple.norm_key.weight", lw.ple.norm_key) ||
                !bind_dense(lp + ".ple.norm_query.weight", lw.ple.norm_query)) {
                unload();
                return false;
            }
        }

        if (lw.is_linear) {
            lw.gdn_idx = gdn_counter++;
            const std::string gp = lp + ".linear_attn";
            if (!bind_exl3(gp + ".in_proj_qkv", lw.gdn.in_proj_qkv) ||
                !bind_exl3(gp + ".in_proj_z", lw.gdn.in_proj_z) ||
                !bind_exl3(gp + ".out_proj", lw.gdn.out_proj) ||
                !bind_dense(gp + ".in_proj_a.weight", lw.gdn.in_proj_a) ||
                !bind_dense(gp + ".in_proj_b.weight", lw.gdn.in_proj_b) ||
                !bind_dense(gp + ".conv1d.weight", lw.gdn.conv1d) ||
                !bind_dense(gp + ".norm.weight", lw.gdn.norm) ||
                !bind_dense(gp + ".A_log", lw.gdn.A_log) ||
                !bind_dense(gp + ".dt_bias", lw.gdn.dt_bias)) {
                unload();
                return false;
            }
        } else {
            lw.qsa_idx = qsa_counter++;
            if (!bind_qsa(lp + ".self_attn", lw.qsa)) {
                unload();
                return false;
            }
        }

        if (!bind_moe(lp + ".mlp", l, lw.moe)) {
            unload();
            return false;
        }
    }

    // 3. Final mixer + LM head
    if (!bind_hc("model.language_model.hyper_connection_mixer", final_mixer_, false) ||
        !bind_exl3("lm_head", lm_head_)) {
        unload();
        return false;
    }

    // 4. Optional 1207 MTP head
    if (load_mtp && find_loc("mtp.fc_embedding.trellis") != nullptr) {
        mtp_.loaded = true;
        mtp_.layer0.is_linear = false;
        mtp_.layer0.qsa_idx = qsa_counter;
        if (!bind_dense("mtp.pre_fc_norm_embedding.weight", mtp_.pre_fc_norm_embedding) ||
            !bind_dense("mtp.pre_fc_norm_hidden.weight", mtp_.pre_fc_norm_hidden) ||
            !bind_exl3("mtp.fc_embedding", mtp_.fc_embedding) ||
            !bind_exl3("mtp.fc_hidden", mtp_.fc_hidden) ||
            !bind_hc("mtp.layers.0.attn_hyper_connection", mtp_.layer0.attn_hc, true) ||
            !bind_hc("mtp.layers.0.mlp_hyper_connection", mtp_.layer0.mlp_hc, true) ||
            !bind_qsa("mtp.layers.0.self_attn", mtp_.layer0.qsa) ||
            !bind_moe("mtp.layers.0.mlp", cfg.num_hidden_layers, mtp_.layer0.moe) ||
            !bind_hc("mtp.hyper_connection_mixer", mtp_.final_mixer, false)) {
            unload();
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    load_seconds_ = std::chrono::duration<double>(t1 - t0).count();
    return true;
}

}  // namespace qwen4
