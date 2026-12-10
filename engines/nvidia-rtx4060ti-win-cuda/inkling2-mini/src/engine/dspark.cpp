#include "engine/dspark.hpp"
#include "engine/spec_scratch.hpp"
#include "engine/draft_policy.hpp"
#include "kernels/ink4060_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <unordered_set>

namespace ink4060 {

namespace {

inline size_t align_up_256(size_t n) { return (n + 255ULL) & ~255ULL; }

inline bool check_cuda(cudaError_t ce, const char* what, std::string* err) {
    if (ce == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

inline float bf16_to_f32_host(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Opt-in switches (read once), both OFF by default because they did not pay off on the 4-way live mix
// (S4 round 2: adaptive rows -7% tok/s, n-gram -2%, verify round time is flat in the row count):
// INK4060_ADAPT_ROWS=1 enables per-stream draft lengths 1..3, INK4060_NGRAM=1 enables prompt-lookup drafts.
bool env_switch_on(const char* name) {
    return switch_text_on(std::getenv(name));
}

// INK4060_DRAFT_CONF_RULE bits in force in the drafter that was initialised last (/metrics).
std::atomic<int> g_conf_flags{0};

// --round-profile helper (no-op when the profiler pointer is null)
inline void prof_draft_begin(RoundProfiler* p, RoundProfiler::Clock::time_point t0, cudaStream_t stream) {
    if (!p) return;
    p->add_host(RoundProfiler::DraftPrep, RoundProfiler::ms_since(t0));
    p->gpu_begin(RoundProfiler::DraftGpu, stream);
}

std::atomic<uint64_t> g_dspark_ingest_batch_rounds{0};

}  // namespace

uint64_t dspark_ingest_batch_rounds() { return g_dspark_ingest_batch_rounds.load(); }

DSparkDrafter::~DSparkDrafter() { shutdown(); }

void DSparkDrafter::shutdown() {
    ready_ = false;
    if (spec_trace_) {
        std::fclose(spec_trace_);
        spec_trace_ = nullptr;
    }
    draft_graphs_.clear();
    draft_multi_graphs_.clear();
    ssd_writer_.stop();  // a checkpoint file in work reads an entry of prefix_cache_lru_
    prefix_cache_map_.clear();
    prefix_cache_lru_.clear();
    prefix_cache_bytes_ = 0;
    ssd_store_.reset();
    last_f_rnn_owner_ = nullptr;
    if (cuda_backend_) {
        cuda_backend_->free_vram(d_fuse_alpha_);
        cuda_backend_->free_vram(d_fold_q8_codes_);
        cuda_backend_->free_vram(d_fold_q8_sc_);
        cuda_backend_->free_vram(d_fold_bias_);
        cuda_backend_->free_vram(d_rnn_w_state_);
        cuda_backend_->free_vram(d_rnn_w_ctx_);
        cuda_backend_->free_vram(d_global_kv_slab_);
        for (auto* r : resident_local_rings_) cuda_backend_->free_vram(r);
        cuda_backend_->free_vram(scratch_slab_);
        cuda_backend_->free_pinned_ram(h_anchor_stage_);
        cuda_backend_->free_pinned_ram(h_top1_id_stage_);
        cuda_backend_->free_pinned_ram(h_draft_ids_stage_);
        cuda_backend_->free_pinned_ram(h_meta_stage_);
        cuda_backend_->free_pinned_ram(h_block_table_stage_);
        ckpt_stage_.release(*cuda_backend_);
        if (h_conf_vals_) cuda_backend_->free_pinned_ram(h_conf_vals_);
    }
    d_fuse_alpha_ = nullptr;
    d_fold_q8_codes_ = nullptr;
    d_fold_q8_sc_ = nullptr;
    d_fold_bias_ = nullptr;
    d_rnn_w_state_ = nullptr;
    d_rnn_w_ctx_ = nullptr;
    d_global_kv_slab_ = nullptr;
    resident_local_rings_.clear();
    resident_owners_.clear();
    free_global_blocks_.clear();
    scratch_slab_ = nullptr;
    scratch_bytes_ = 0;
    d_draft_ids_ = nullptr;
    d_f_rnn_ = nullptr;
    d_anchor_raw_ = nullptr;
    d_step_meta_ = nullptr;
    d_block_table_ = nullptr;
    d_markov_in_ = nullptr;
    d_markov_raw_ = nullptr;
    d_markov_latent_ = nullptr;
    for (int i = 0; i < 4; ++i) {
        d_f_rnn_multi_[i] = nullptr;
        d_anchor_raw_multi_[i] = nullptr;
        d_markov_in_multi_[i] = nullptr;
        d_markov_raw_multi_[i] = nullptr;
        d_markov_latent_multi_[i] = nullptr;
        d_draft_ids_multi_[i] = nullptr;
        d_step_meta_multi_[i] = nullptr;
        d_block_table_multi_[i] = nullptr;
    }
    h_anchor_stage_ = nullptr;
    h_top1_id_stage_ = nullptr;
    h_draft_ids_stage_ = nullptr;
    h_meta_stage_ = nullptr;
    h_block_table_stage_ = nullptr;
    h_conf_vals_ = nullptr;
    h_conf_cap_ = 0;
    layers_.clear();
    total_vram_bytes_ = 0;
    weights_ = nullptr;
    cuda_backend_.reset();
    stream_ = nullptr;
}

bool DSparkDrafter::bind_weights(std::string* err) {
    auto req = [&](const std::string& name) -> const LoadedTensor* {
        const LoadedTensor* t = weights_->find(name);
        if (!t && err) *err = "DSparkDrafter missing tensor: " + name;
        return t;
    };

    t_embed_ = req("model.llm.embed.weight");
    t_embed_norm_ = req("model.llm.embed_norm.weight");
    t_unembed_ = req("model.llm.unembed.weight");
    t_fuse_weight_ = req("mtp.fuse_weight");
    t_mask_embed_ = req("mtp.mask_embed");
    t_norm_ = req("mtp.norm.weight");
    t_mh_dflare_norm_ = req("mtp.markov_head.dflare_norm.weight");
    t_mh_rnn_proj_w_ = req("mtp.markov_head.rnn_proj.weight");
    t_mh_rnn_proj_b_ = req("mtp.markov_head.rnn_proj.bias");
    t_mh_hidden_out_w_ = req("mtp.markov_head.hidden_out.weight");
    t_mh_hidden_out_b_ = req("mtp.markov_head.hidden_out.bias");
    t_mh_markov_w1_ = req("mtp.markov_head.markov_w1.weight");
    if (!t_embed_ || !t_embed_norm_ || !t_unembed_ || !t_fuse_weight_ || !t_mask_embed_ || !t_norm_ ||
        !t_mh_dflare_norm_ || !t_mh_rnn_proj_w_ || !t_mh_rnn_proj_b_ ||
        !t_mh_hidden_out_w_ || !t_mh_hidden_out_b_ || !t_mh_markov_w1_) {
        return false;
    }

    std::unordered_set<int> local_set(mtp_.local_layer_ids.begin(), mtp_.local_layer_ids.end());
    layers_.assign(mtp_.num_hidden_layers, DSparkLayerWeights{});
    int loc_idx = 0;
    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        DSparkLayerWeights& lw = layers_[i];
        lw.is_local = (local_set.find(i) != local_set.end());
        lw.local_idx = lw.is_local ? (loc_idx++) : -1;
        const std::string p = "mtp.layers." + std::to_string(i);
        lw.dflare_norm = req(p + ".dflare_norm.weight");
        lw.input_layernorm = req(p + ".input_layernorm.weight");
        lw.post_attention_layernorm = req(p + ".post_attention_layernorm.weight");
        lw.q_proj = req(p + ".self_attn.q_proj.weight");
        lw.k_proj = req(p + ".self_attn.k_proj.weight");
        lw.v_proj = req(p + ".self_attn.v_proj.weight");
        lw.o_proj = req(p + ".self_attn.o_proj.weight");
        lw.k_proj_ctx = req(p + ".self_attn.k_proj_ctx.weight");
        lw.v_proj_ctx = req(p + ".self_attn.v_proj_ctx.weight");
        lw.q_norm = req(p + ".self_attn.q_norm.weight");
        lw.k_norm = req(p + ".self_attn.k_norm.weight");
        lw.k_norm_ctx = req(p + ".self_attn.k_norm_ctx.weight");
        lw.gate_proj = req(p + ".mlp.gate_proj.weight");
        lw.up_proj = req(p + ".mlp.up_proj.weight");
        lw.down_proj = req(p + ".mlp.down_proj.weight");
        if (!lw.dflare_norm || !lw.input_layernorm || !lw.post_attention_layernorm ||
            !lw.q_proj || !lw.k_proj || !lw.v_proj || !lw.o_proj || !lw.k_proj_ctx || !lw.v_proj_ctx ||
            !lw.q_norm || !lw.k_norm || !lw.k_norm_ctx ||
            !lw.gate_proj || !lw.up_proj || !lw.down_proj) {
            return false;
        }
    }
    return true;
}

bool DSparkDrafter::init_derived_weights(std::string* err) {
    const int C = mtp_.hidden_size;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;
    const int num_rows_fw = mtp_.num_hidden_layers + 1;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());

    // 1. Compute fuse_alpha = softmax(fuse_weight.float(), dim=-1)
    std::vector<uint16_t> fw_bf16(static_cast<size_t>(num_rows_fw) * num_taps);
    cuda_backend_->copy_d2h(fw_bf16.data(), t_fuse_weight_->ptr, fw_bf16.size() * sizeof(uint16_t));
    std::vector<float> alpha(fw_bf16.size());
    for (int r = 0; r < num_rows_fw; ++r) {
        float mx = -1e30f;
        for (int t = 0; t < num_taps; ++t) {
            const float v = bf16_to_f32_host(fw_bf16[r * num_taps + t]);
            alpha[r * num_taps + t] = v;
            mx = std::max(mx, v);
        }
        double sum = 0.0;
        for (int t = 0; t < num_taps; ++t) {
            alpha[r * num_taps + t] = std::exp(alpha[r * num_taps + t] - mx);
            sum += alpha[r * num_taps + t];
        }
        for (int t = 0; t < num_taps; ++t) {
            alpha[r * num_taps + t] = static_cast<float>(alpha[r * num_taps + t] / sum);
        }
    }
    d_fuse_alpha_ = static_cast<float*>(cuda_backend_->alloc_vram(alpha.size() * sizeof(float)));
    if (!d_fuse_alpha_) {
        if (err) *err = "Failed allocating d_fuse_alpha_";
        return false;
    }
    cuda_backend_->copy_h2d(d_fuse_alpha_, alpha.data(), alpha.size() * sizeof(float));
    total_vram_bytes_ += alpha.size() * sizeof(float);

    // 2. Split rnn_proj.weight [3*R, 2*R + 2*C] into BF16 w_state [3*R, 2*R] and w_ctx [3*R, 2*C]
    const size_t w_state_bytes = static_cast<size_t>(3 * R) * (2 * R) * sizeof(__nv_bfloat16);
    const size_t w_ctx_bytes = static_cast<size_t>(3 * R) * (2 * C) * sizeof(__nv_bfloat16);
    d_rnn_w_state_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(w_state_bytes));
    d_rnn_w_ctx_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(w_ctx_bytes));
    if (!d_rnn_w_state_ || !d_rnn_w_ctx_) {
        if (err) *err = "Failed allocating split rnn_proj weights";
        return false;
    }
    total_vram_bytes_ += w_state_bytes + w_ctx_bytes;
    if (t_mh_rnn_proj_w_->meta.qtype == QuantType::Q8_G32) {
        launch_dspark_split_rnn_proj_q8(
            reinterpret_cast<const int8_t*>(t_mh_rnn_proj_w_->sub_ptr(0)),
            reinterpret_cast<const __half*>(t_mh_rnn_proj_w_->sub_ptr(1)),
            d_rnn_w_state_, d_rnn_w_ctx_, 3 * R, 2 * R, 2 * C, stream_);
    } else {
        // BF16 fallback: split row-by-row
        const auto* src = reinterpret_cast<const __nv_bfloat16*>(t_mh_rnn_proj_w_->ptr);
        const int tot_k = 2 * R + 2 * C;
        for (int row = 0; row < 3 * R; ++row) {
            cudaMemcpyAsync(d_rnn_w_state_ + static_cast<size_t>(row) * (2 * R),
                            src + static_cast<size_t>(row) * tot_k,
                            static_cast<size_t>(2 * R) * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpyAsync(d_rnn_w_ctx_ + static_cast<size_t>(row) * (2 * C),
                            src + static_cast<size_t>(row) * tot_k + 2 * R,
                            static_cast<size_t>(2 * C) * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        }
    }

    // 3. Fold hidden_out into target unembed:
    //    fold_weight = unembed [V, C] @ hidden_out.weight [C, R] -> Q8_G32 [V, R] (~51 MiB!)
    //    fold_bias   = unembed [V, C] @ hidden_out.bias [C]      -> FP32 [V]     (~0.8 MiB)
    const size_t fold_codes_bytes = static_cast<size_t>(V) * R;
    const size_t fold_sc_bytes = static_cast<size_t>(V) * (R / 32) * sizeof(__half);
    const size_t fold_bias_bytes = static_cast<size_t>(V) * sizeof(float);
    d_fold_q8_codes_ = static_cast<int8_t*>(cuda_backend_->alloc_vram(fold_codes_bytes));
    d_fold_q8_sc_ = static_cast<__half*>(cuda_backend_->alloc_vram(fold_sc_bytes));
    d_fold_bias_ = static_cast<float*>(cuda_backend_->alloc_vram(fold_bias_bytes));
    if (!d_fold_q8_codes_ || !d_fold_q8_sc_ || !d_fold_bias_) {
        if (err) *err = "Failed allocating folded Markov LM head";
        return false;
    }
    total_vram_bytes_ += fold_codes_bytes + fold_sc_bytes + fold_bias_bytes;

    // Temporary chunk buffers (~12 MiB, freed right after folding!)
    constexpr int kFoldChunk = 1024;
    auto* tmp_ho_t = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(static_cast<size_t>(R) * C * sizeof(__nv_bfloat16)));
    auto* tmp_u_bf = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(static_cast<size_t>(kFoldChunk) * C * sizeof(__nv_bfloat16)));
    auto* tmp_fold_fp32 = static_cast<float*>(cuda_backend_->alloc_vram(static_cast<size_t>(kFoldChunk) * R * sizeof(float)));
    if (!tmp_ho_t || !tmp_u_bf || !tmp_fold_fp32) {
        cuda_backend_->free_vram(tmp_ho_t);
        cuda_backend_->free_vram(tmp_u_bf);
        cuda_backend_->free_vram(tmp_fold_fp32);
        if (err) *err = "Failed allocating temp buffers for LM head folding";
        return false;
    }

    // Transpose hidden_out.weight [C, R] -> [R, C] BF16
    launch_dspark_transpose_bf16(reinterpret_cast<const __nv_bfloat16*>(t_mh_hidden_out_w_->ptr),
                                 tmp_ho_t, C, R, stream_);

    // fold_bias = unembed @ hidden_out.bias (single GEMV!)
    launch_linear(reinterpret_cast<const __nv_bfloat16*>(t_mh_hidden_out_b_->ptr),
                  t_unembed_, nullptr, d_fold_bias_, 1, V, C);

    // Chunked fold_weight = unembed[r0..r1] @ tmp_ho_t^T -> Q8_G32
    for (int r0 = 0; r0 < V; r0 += kFoldChunk) {
        const int nr = std::min(kFoldChunk, V - r0);
        if (t_unembed_->meta.qtype == QuantType::Q6_G32) {
            launch_dspark_dequant_q6_rows(
                t_unembed_->sub_ptr(0), t_unembed_->sub_ptr(1),
                reinterpret_cast<const __half*>(t_unembed_->sub_ptr(2)),
                tmp_u_bf, r0, nr, C, stream_);
        } else if (t_unembed_->meta.qtype == QuantType::Q8_G32) {
            launch_dspark_dequant_q8_rows(
                reinterpret_cast<const int8_t*>(t_unembed_->sub_ptr(0)),
                reinterpret_cast<const __half*>(t_unembed_->sub_ptr(1)),
                tmp_u_bf, r0, nr, C, stream_);
        } else if (t_unembed_->meta.qtype == QuantType::BF16) {
            cudaMemcpyAsync(tmp_u_bf,
                            reinterpret_cast<const __nv_bfloat16*>(t_unembed_->ptr) + static_cast<size_t>(r0) * C,
                            static_cast<size_t>(nr) * C * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream_);
        } else {
            cuda_backend_->free_vram(tmp_ho_t);
            cuda_backend_->free_vram(tmp_u_bf);
            cuda_backend_->free_vram(tmp_fold_fp32);
            if (err) *err = "Unsupported unembed QuantType in DSparkDrafter::init_derived_weights";
            return false;
        }
        launch_gemm_bf16_prefill(tmp_u_bf, tmp_ho_t, nullptr, tmp_fold_fp32, nr, R, C, stream_);
        launch_dspark_quant_fp32_to_q8_rows(tmp_fold_fp32, d_fold_q8_codes_, d_fold_q8_sc_, r0, nr, R, stream_);
    }

    if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark fold sync", err)) {
        cuda_backend_->free_vram(tmp_ho_t);
        cuda_backend_->free_vram(tmp_u_bf);
        cuda_backend_->free_vram(tmp_fold_fp32);
        return false;
    }
    cuda_backend_->free_vram(tmp_ho_t);
    cuda_backend_->free_vram(tmp_u_bf);
    cuda_backend_->free_vram(tmp_fold_fp32);
    return true;
}

bool DSparkDrafter::alloc_kv_and_scratch(int max_total_context_tokens, int max_prefill_chunk,
                                         int resident_local_slots, std::string* err) {
    max_prefill_chunk_ = std::max(8, max_prefill_chunk);
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int NS = B - 1;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;

    // 1. Dynamic Global KV Pool for Layer 1 (paged 16-token Q4_0 blocks, 18.0 KiB/block)
    global_block_bytes_ = static_cast<size_t>(kDsparkBlockTokens) * static_cast<size_t>(KVH) * 144ULL;
    max_blocks_ = std::max(64, (max_total_context_tokens + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    if (global_window_ > 0) {
        // Sliding window: each sequence keeps only the last global_window_ tokens of layer-1 KV.
        const int per_seq = dspark_window_seq_blocks(global_window_, max_prefill_chunk_);
        max_blocks_ = std::min(max_blocks_, std::max(per_seq, per_seq * window_seqs_));
    }
    const size_t global_slab_bytes = static_cast<size_t>(max_blocks_) * global_block_bytes_;
    d_global_kv_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(global_slab_bytes));
    if (!d_global_kv_slab_) {
        if (err) *err = "Failed allocating DSpark Layer-1 Global KV slab";
        return false;
    }
    total_vram_bytes_ += global_slab_bytes;
    free_global_blocks_.clear();
    free_global_blocks_.reserve(static_cast<size_t>(max_blocks_));
    for (int i = max_blocks_ - 1; i >= 0; --i) free_global_blocks_.push_back(i);

    // 2. Resident Local SWA-1024 Ring slots for Layers 0 & 2 (BF16, 8.0 MiB per resident slot)
    const int n_local_layers = static_cast<int>(mtp_.local_layer_ids.size());
    local_ring_bytes_ = static_cast<size_t>(n_local_layers) * static_cast<size_t>(mtp_.sliding_window_size) *
                        2ULL * static_cast<size_t>(KV) * sizeof(__nv_bfloat16);
    const int n_res = std::max(1, resident_local_slots);
    resident_local_rings_.assign(static_cast<size_t>(n_res), nullptr);
    resident_owners_.assign(static_cast<size_t>(n_res), nullptr);
    for (int i = 0; i < n_res; ++i) {
        resident_local_rings_[i] = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_vram(local_ring_bytes_));
        if (!resident_local_rings_[i]) {
            if (err) *err = "Failed allocating DSpark local SWA ring slot";
            return false;
        }
        cuda_backend_->zero_vram(resident_local_rings_[i], local_ring_bytes_);
        total_vram_bytes_ += local_ring_bytes_;
    }

    // 3. Scratch workspace (~15 MiB with disjoint phase union between ingest_context_taps and draft_block!)
    multi_drafts_ = spec_depth_for_chunk(multi_drafts_cfg_ > 0 ? multi_drafts_cfg_ : ModelRunner::spec_depth_env(),
                                         max_prefill_chunk);
    static_assert(kAttnMaxSplits == 16, "engine/spec_scratch.hpp mirrors the drafter scratch plan with 16 attention splits");
    // INK4060_SPEC_SMALL: more drafts for one stream of a round of 2 or 3 streams (stream_cap_), and with the budget
    // of 16 rows the Markov head rows of depth 4 (markov_drafts_). The depth of the depth rules stays multi_drafts_.
    int small_mode = spec_small_norm(spec_small_cfg_ >= 0 ? spec_small_cfg_ : ModelRunner::spec_small_env());
    if (max_prefill_chunk < kSpecMinChunk) small_mode = 0;
    markov_drafts_ = std::max(multi_drafts_, spec_small_markov_drafts(small_mode));
    stream_cap_ = std::max(multi_drafts_, spec_small_runner_drafts(small_mode));
    const size_t kMaxMultiNS = dspark_markov_rows(markov_drafts_);  // single-stream 7, multi 4 x drafts
    small_cfg_ = small_round_cfg(small_mode, ModelRunner::rowclass16_env(), static_cast<int>(kMaxMultiNS),
                                 std::getenv("INK4060_SPEC_SMALL_COST"), std::getenv("INK4060_SPEC_SMALL_FAIR"),
                                 ModelRunner::moe_tc_min_rows_in_force());
    for (SpecModeState& st : small_state_) st = SpecModeState{};
    accept_prior_num_ = accept_prior_den_ = 0.0f;
    // INK4060_DRAFT_CONF_RULE: draft count of a 1-stream step from the confidence of the drafter.
    {
        const int flags = conf_rule_cfg_ >= 0
                              ? conf_rule_cfg_
                              : conf_rule_in_force(std::getenv("INK4060_DRAFT_CONF_RULE"), std::getenv("INK4060_REFERENCE_KERNELS"),
                                                   ModelRunner::rowclass16_env());
        conf_cfg_ = conf_rule_cfg(flags, std::getenv("INK4060_DRAFT_CONF_CAL"), std::getenv("INK4060_DRAFT_CONF_COST"));
        g_conf_flags.store(conf_cfg_.flags, std::memory_order_relaxed);
        h_conf_cap_ = 0;
        if (flags != 0 && !h_conf_vals_) {
            const size_t cap = static_cast<size_t>(kConfMaxParts) * static_cast<size_t>((cfg_.unpadded_vocab_size + 31) / 32);
            h_conf_vals_ = static_cast<float*>(cuda_backend_->alloc_pinned_ram(cap * sizeof(float)));
            if (!h_conf_vals_) {
                if (err) *err = "Failed allocating the pinned buffer of INK4060_DRAFT_CONF_RULE";
                return false;
            }
        }
        if (h_conf_vals_) h_conf_cap_ = static_cast<size_t>(kConfMaxParts) * static_cast<size_t>((cfg_.unpadded_vocab_size + 31) / 32);
    }
    if (!spec_trace_) {
        const char* tr = std::getenv("INK4060_SPEC_TRACE");
        if (tr && tr[0]) spec_trace_ = std::fopen(tr, "ab");
    }
    {
        int fix_ns[4] = {};
        const int fix_n = parse_small_fix(std::getenv("INK4060_SPEC_SMALL_FIX"), fix_ns);
        if (fix_n > 0 && small_override_ < 0) set_small_override(2, fix_ns, fix_n);
    }
    size_t off = 0;
    auto plan_at = [](size_t& cursor, size_t bytes) -> size_t {
        const size_t cur = cursor;
        cursor += align_up_256(bytes);
        return cur;
    };
    auto plan = [&](size_t bytes) -> size_t { return plan_at(off, bytes); };

    // Persistent across ingest & draft
    size_t o_f_rnn[4] = {}, o_anchor[4] = {}, o_min[4] = {}, o_mraw[4] = {}, o_mlat[4] = {};
    size_t o_dids[4] = {}, o_meta[4] = {}, o_btab[4] = {};
    for (int s = 0; s < 4; ++s) {
        o_f_rnn[s] = plan(static_cast<size_t>(C) * sizeof(__nv_bfloat16));
        o_anchor[s] = plan(static_cast<size_t>(C) * sizeof(__nv_bfloat16));
        o_min[s] = plan(static_cast<size_t>(2 * R) * sizeof(__nv_bfloat16));
        o_mraw[s] = plan(static_cast<size_t>(3 * R) * sizeof(float));
        o_mlat[s] = plan(static_cast<size_t>(R) * sizeof(__nv_bfloat16));
        o_dids[s] = plan(8ULL * sizeof(int32_t));
        o_meta[s] = plan(sizeof(DecodeStepMeta));
        o_btab[s] = plan(static_cast<size_t>(max_blocks_) * sizeof(int32_t));
    }
    const size_t o_tval = plan(sizeof(float));
    const size_t o_tid = plan(sizeof(int32_t));
    // d_ctx_norm_ is used in ingest_context_taps (max_prefill_chunk_ * C) and first 12*C rows in draft_block_multi
    const size_t o_ctx_norm = plan(static_cast<size_t>(max_prefill_chunk_) * C * sizeof(__nv_bfloat16));

    // Disjoint Phase Union:
    //   Branch A (ingest_context_taps): d_k_ctx_ + d_v_ctx_ (4.0 MiB at chunk=1024)
    //   Branch B (draft_block / draft_block_multi): transformer block buffers + Markov head logits
    const size_t union_base = off;
    size_t cur_ingest = union_base;
    const size_t o_k_ctx = plan_at(cur_ingest, static_cast<size_t>(max_prefill_chunk_) * KV * sizeof(__nv_bfloat16));
    const size_t o_v_ctx = plan_at(cur_ingest, static_cast<size_t>(max_prefill_chunk_) * KV * sizeof(__nv_bfloat16));

    size_t cur_draft = union_base;
    // Block buffers hold up to 4 streams x B rows so draft_block_multi runs each drafter linear once for all
    // streams (weights read once per round instead of once per stream). Single-stream paths use the first B rows.
    const size_t BR = static_cast<size_t>(kDraftBatchStreams) * static_cast<size_t>(B);
    const size_t o_resid = plan_at(cur_draft, BR * C * sizeof(__nv_bfloat16));
    const size_t o_h = plan_at(cur_draft, BR * C * sizeof(__nv_bfloat16));
    const size_t o_q = plan_at(cur_draft, BR * Q * sizeof(__nv_bfloat16));
    const size_t o_k = plan_at(cur_draft, BR * KV * sizeof(__nv_bfloat16));
    const size_t o_v = plan_at(cur_draft, BR * KV * sizeof(__nv_bfloat16));
    const size_t o_attn = plan_at(cur_draft, BR * Q * sizeof(__nv_bfloat16));
    const size_t o_o = plan_at(cur_draft, BR * C * sizeof(__nv_bfloat16));
    const size_t o_gate = plan_at(cur_draft, BR * IM * sizeof(__nv_bfloat16));
    const size_t o_up = plan_at(cur_draft, BR * IM * sizeof(__nv_bfloat16));
    const size_t o_mmid = plan_at(cur_draft, BR * IM * sizeof(__nv_bfloat16));
    const size_t o_mout = plan_at(cur_draft, BR * C * sizeof(__nv_bfloat16));
    const size_t o_po = plan_at(cur_draft, static_cast<size_t>(B) * H * kAttnMaxSplits * 128 * sizeof(float));
    const size_t o_pml = plan_at(cur_draft, static_cast<size_t>(B) * H * kAttnMaxSplits * sizeof(float2));
    const size_t o_base_lg = plan_at(cur_draft, static_cast<size_t>(kMaxMultiNS) * V * sizeof(float));
    const size_t o_mctx_in = plan_at(cur_draft, static_cast<size_t>(kMaxMultiNS) * 2 * C * sizeof(__nv_bfloat16));
    const size_t o_mctx = plan_at(cur_draft, static_cast<size_t>(kMaxMultiNS) * 3 * R * sizeof(float));
    const size_t o_sbias = plan_at(cur_draft, static_cast<size_t>(V) * sizeof(float));
    const size_t o_slg = plan_at(cur_draft, static_cast<size_t>(V) * sizeof(float));

    off = std::max(cur_ingest, cur_draft);
    // The KV pool was sized with engine/spec_scratch.hpp: the two must agree.
    if (markov_drafts_ > kDefaultMultiDraftsPerStream &&
        (cur_draft - union_base != dspark_draft_phase_bytes(cfg_, markov_drafts_) ||
         cur_ingest - union_base != dspark_ingest_phase_bytes(cfg_, max_prefill_chunk_))) {
        if (err) *err = "DSpark scratch plan differs from engine/spec_scratch.hpp";
        return false;
    }

    scratch_bytes_ = off;
    scratch_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(scratch_bytes_));
    if (!scratch_slab_) {
        if (err) *err = "Failed allocating DSpark scratch VRAM";
        return false;
    }
    total_vram_bytes_ += scratch_bytes_;

    auto at = [&](size_t o) -> void* { return scratch_slab_ + o; };
    d_ctx_norm_ = static_cast<__nv_bfloat16*>(at(o_ctx_norm));
    d_k_ctx_ = static_cast<__nv_bfloat16*>(at(o_k_ctx));
    d_v_ctx_ = static_cast<__nv_bfloat16*>(at(o_v_ctx));
    for (int s = 0; s < 4; ++s) {
        d_f_rnn_multi_[s] = static_cast<__nv_bfloat16*>(at(o_f_rnn[s]));
        d_anchor_raw_multi_[s] = static_cast<__nv_bfloat16*>(at(o_anchor[s]));
        d_markov_in_multi_[s] = static_cast<__nv_bfloat16*>(at(o_min[s]));
        d_markov_raw_multi_[s] = static_cast<float*>(at(o_mraw[s]));
        d_markov_latent_multi_[s] = static_cast<__nv_bfloat16*>(at(o_mlat[s]));
        d_draft_ids_multi_[s] = static_cast<int32_t*>(at(o_dids[s]));
        d_step_meta_multi_[s] = static_cast<DecodeStepMeta*>(at(o_meta[s]));
        d_block_table_multi_[s] = static_cast<int32_t*>(at(o_btab[s]));
    }
    d_f_rnn_ = d_f_rnn_multi_[0];
    d_anchor_raw_ = d_anchor_raw_multi_[0];
    d_markov_in_ = d_markov_in_multi_[0];
    d_markov_raw_ = d_markov_raw_multi_[0];
    d_markov_latent_ = d_markov_latent_multi_[0];
    d_draft_ids_ = d_draft_ids_multi_[0];
    d_step_meta_ = d_step_meta_multi_[0];
    d_block_table_ = d_block_table_multi_[0];

    d_blk_resid_ = static_cast<__nv_bfloat16*>(at(o_resid));
    d_blk_h_ = static_cast<__nv_bfloat16*>(at(o_h));
    d_blk_q_ = static_cast<__nv_bfloat16*>(at(o_q));
    d_blk_k_ = static_cast<__nv_bfloat16*>(at(o_k));
    d_blk_v_ = static_cast<__nv_bfloat16*>(at(o_v));
    d_blk_attn_ = static_cast<__nv_bfloat16*>(at(o_attn));
    d_blk_o_ = static_cast<__nv_bfloat16*>(at(o_o));
    d_blk_gate_ = static_cast<__nv_bfloat16*>(at(o_gate));
    d_blk_up_ = static_cast<__nv_bfloat16*>(at(o_up));
    d_blk_mlp_mid_ = static_cast<__nv_bfloat16*>(at(o_mmid));
    d_blk_mlp_out_ = static_cast<__nv_bfloat16*>(at(o_mout));
    d_part_o_ = static_cast<float*>(at(o_po));
    d_part_ml_ = static_cast<float2*>(at(o_pml));
    d_base_logits_ = static_cast<float*>(at(o_base_lg));
    d_markov_ctx_in_ = static_cast<__nv_bfloat16*>(at(o_mctx_in));
    d_markov_ctx_ = static_cast<float*>(at(o_mctx));
    d_step_bias_ = static_cast<float*>(at(o_sbias));
    d_step_logits_ = static_cast<float*>(at(o_slg));
    d_top1_val_ = static_cast<float*>(at(o_tval));
    d_top1_id_ = static_cast<int32_t*>(at(o_tid));

    h_anchor_stage_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_pinned_ram(4ULL * static_cast<size_t>(C) * sizeof(__nv_bfloat16)));
    h_top1_id_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(sizeof(int32_t)));
    h_draft_ids_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(32ULL * sizeof(int32_t)));
    h_meta_stage_ = static_cast<DecodeStepMeta*>(cuda_backend_->alloc_pinned_ram(4ULL * sizeof(DecodeStepMeta)));
    h_block_table_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(4ULL * static_cast<size_t>(max_blocks_) * sizeof(int32_t)));
    if (!h_anchor_stage_ || !h_top1_id_stage_ || !h_draft_ids_stage_ || !h_meta_stage_ || !h_block_table_stage_) {
        if (err) *err = "Failed allocating DSpark pinned staging";
        return false;
    }

    draft_graphs_.clear();
    draft_graphs_.resize(static_cast<size_t>(n_res));
    for (int i = 0; i < n_res; ++i) {
        for (int ns = 1; ns <= 7; ++ns) {
            draft_graphs_[static_cast<size_t>(i)][static_cast<size_t>(ns)] = std::make_unique<DecodeCudaGraph>();
            draft_graphs_[static_cast<size_t>(i)][static_cast<size_t>(ns)]->set_budgeted(true);
        }
    }
    draft_multi_graphs_.clear();
    return true;
}

bool DSparkDrafter::init(const Ik4060ModelWeights& weights,
                         std::shared_ptr<CudaMemoryBackend> cuda_backend,
                         int max_total_context_tokens,
                         int max_prefill_chunk,
                         int resident_local_slots,
                         std::string* err) {
    shutdown();
    weights_ = &weights;
    cuda_backend_ = std::move(cuda_backend);
    cfg_ = weights.config();
    mtp_ = cfg_.mtp;
    stream_ = cuda_backend_->stream();

    if (!mtp_.enabled) {
        if (err) *err = "Model config has mtp.enabled = false (no DSpark drafter)";
        return false;
    }
    if (!bind_weights(err)) return false;
    if (!init_derived_weights(err)) { shutdown(); return false; }
    // Immediately reclaim ~18.6 MiB of init-only drafter weights (hidden_out.weight, rnn_proj.weight) from VRAM!
    const_cast<Ik4060ModelWeights&>(weights).release_drafter_init_only();
    t_fuse_weight_ = nullptr;
    t_mh_rnn_proj_w_ = nullptr;
    t_mh_hidden_out_w_ = nullptr;
    t_mh_hidden_out_b_ = nullptr;

    if (!alloc_kv_and_scratch(max_total_context_tokens, max_prefill_chunk, resident_local_slots, err)) {
        shutdown();
        return false;
    }
    ready_ = true;
    return true;
}

void DSparkDrafter::launch_linear(const __nv_bfloat16* x, const LoadedTensor* w,
                                  __nv_bfloat16* out_bf16, float* out_fp32,
                                  int rows, int N, int K) const {
    const int gemv_max = draft_batch_layers() ? 8 : 16;
    if (w->meta.qtype == QuantType::Q8_G32) {
        const auto* codes = reinterpret_cast<const int8_t*>(w->sub_ptr(0));
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(1));
        if (rows >= 2 && rows <= gemv_max) {
            launch_gemv_batch_q8_g32(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream_);
        } else {
            launch_gemm_q8_g32_prefill(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream_);
        }
    } else if (w->meta.qtype == QuantType::Q6_G32) {
        const auto* lo4 = w->sub_ptr(0);
        const auto* hi2 = w->sub_ptr(1);
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(2));
        if (rows >= 2 && rows <= gemv_max) {
            launch_gemv_batch_q6_g32(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream_);
        } else if (launch_dspark_q6_m32(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream_)) {
            // 17..32 rows (batched drafter layers): same bits as launch_gemm_q6_g32_prefill
        } else {
            launch_gemm_q6_g32_prefill(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream_);
        }
    } else {
        launch_gemm_bf16_prefill(x, reinterpret_cast<const __nv_bfloat16*>(w->ptr),
                                 out_bf16, out_fp32, rows, N, K, stream_);
    }
}

void DSparkDrafter::set_cuda_graph(bool enabled) {
    use_cuda_graph_ = enabled;
    if (!enabled) {
        for (auto& arr : draft_graphs_) {
            for (auto& g : arr) {
                if (g) g->reset();
            }
        }
        for (auto& kv : draft_multi_graphs_) {
            if (kv.second) kv.second->reset();
        }
    }
}

size_t DSparkDrafter::draft_graph_num_nodes(int ns) const {
    if (ns < 1 || ns > 7) return 0;
    for (const auto& arr : draft_graphs_) {
        const auto& g = arr[static_cast<size_t>(ns)];
        if (g && g->is_captured()) return g->num_nodes();
    }
    return 0;
}

uint64_t DSparkDrafter::hash_prefix_tokens(const int32_t* tokens, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    const auto* p = reinterpret_cast<const uint8_t*>(tokens);
    const size_t nbytes = count * sizeof(int32_t);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(count);
    h *= 1099511628211ULL;
    return h;
}

DSparkTurnStats DSparkDrafter::turn_stats() const {
    DSparkTurnStats t;
    t.save_stage = ts_save_stage_.load();
    t.save_plain = ts_save_plain_.load();
    t.upload_stage = ts_upload_stage_.load();
    t.upload_plain = ts_upload_plain_.load();
    t.ssd_async = ts_ssd_async_.load();
    t.ssd_sync = ts_ssd_sync_.load();
    t.ssd_async_failed = ts_ssd_async_failed_.load();
    t.ssd_waits = ssd_writer_.waits();
    t.stage_allocs = ckpt_stage_.allocs();
    t.stage_bytes = ts_stage_bytes_.load();
    return t;
}

// The checkpoint file of one RAM entry (the caller's thread or the writer thread).
bool DSparkDrafter::write_checkpoint_file(SsdCacheStore& store, const PrefixCheckpoint& ckpt,
                                          const std::unordered_set<uint64_t>* protected_pack_ids,
                                          uint64_t protected_ckpt_hash) const {
    return store.write_dspark_checkpoint(
        ckpt.hash, ckpt.ctx_start, ckpt.ctx_len, mtp_.hidden_size, global_block_bytes_,
        ckpt.f_rnn_bf16.data(), ckpt.f_rnn_bf16.size(),
        ckpt.local_rings.data(), ckpt.local_rings.size(),
        ckpt.global_blocks_data.data(), ckpt.global_blocks_data.size(),
        nullptr, protected_pack_ids, protected_ckpt_hash);
}

bool DSparkDrafter::save_prefix_checkpoint(uint64_t prefix_hash, const DSparkSeqState& dseq,
                                           size_t max_cache_bytes, int expected_ctx_len,
                                           const std::unordered_set<uint64_t>* protected_pack_ids,
                                           uint64_t protected_ckpt_hash) {
    if (!ready_ || !dseq.has_f_rnn || dseq.ctx_origin != 0 || dseq.ctx_len <= 0) return false;
    if (expected_ctx_len > 0 && dseq.abs_len() != expected_ctx_len) return false;
    const size_t need_blocks = static_cast<size_t>((dseq.ctx_len + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    if (dseq.global_blocks.size() < need_blocks) return false;
    const size_t gbytes = need_blocks * global_block_bytes_;
    const size_t f_rnn_bytes = static_cast<size_t>(mtp_.hidden_size) * sizeof(uint16_t);
    const size_t entry_bytes = local_ring_bytes_ + gbytes + f_rnn_bytes;
    const bool ssd_ready = (ssd_store_ != nullptr && ssd_store_->is_open());
    const bool fits_ram = (entry_bytes <= max_cache_bytes);
    if (!fits_ram && !ssd_ready) return false;
    const int turn_fast = turn_fast_env();
    // A checkpoint file in work: complete it before a test of the SSD index, a second file write or a change
    // of the RAM entries (its job reads one of them).
    ssd_writer_.drain();

    // If already present in RAM, move to front (LRU) and ensure persisted on SSD if attached
    auto it = prefix_cache_map_.find(prefix_hash);
    if (it != prefix_cache_map_.end()) {
        prefix_cache_lru_.splice(prefix_cache_lru_.begin(), prefix_cache_lru_, it->second);
        if (ssd_ready && !ssd_store_->has_dspark_checkpoint(prefix_hash)) {
            ts_ssd_sync_.fetch_add(1);
            (void)write_checkpoint_file(*ssd_store_, *it->second, protected_pack_ids, protected_ckpt_hash);
        }
        return true;
    }

    // If too large for RAM and already persisted on SSD, avoid redundant ~200 MiB GPU->Host D2H copy!
    if (!fits_ram && ssd_ready && ssd_store_->has_dspark_checkpoint(prefix_hash)) {
        return true;
    }

    PrefixCheckpoint ckpt{};
    ckpt.hash = prefix_hash;
    ckpt.ctx_start = dseq.ctx_start;
    ckpt.ctx_len = dseq.ctx_len;
    ckpt.total_bytes = entry_bytes;

    // Ensure GPU stream finished any async ingest before D2H snapshot
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    if (last_f_rnn_owner_ == &dseq && d_f_rnn_) {
        ckpt.f_rnn_bf16.resize(static_cast<size_t>(mtp_.hidden_size));
        cuda_backend_->copy_d2h(ckpt.f_rnn_bf16.data(), d_f_rnn_, f_rnn_bytes);
    } else if (dseq.f_rnn_bf16.size() == static_cast<size_t>(mtp_.hidden_size)) {
        ckpt.f_rnn_bf16 = dseq.f_rnn_bf16;
    } else {
        return false;
    }

    const bool ring_resident = dseq.resident_local_slot >= 0 &&
                               static_cast<size_t>(dseq.resident_local_slot) < resident_local_rings_.size() &&
                               resident_owners_[static_cast<size_t>(dseq.resident_local_slot)] == &dseq;
    if (!ring_resident && !dseq.ram_local_rings) return false;

    // INK4060_TURN_FAST bit 2: the ring and the blocks go to one pinned stage buffer with one synchronisation;
    // the vectors of the entry are made from it. Else (or with no pinned memory) the copies of before.
    bool staged = false;
    if ((turn_fast & kTurnFastSaveStage) != 0 && ckpt_stage_.ensure(*cuda_backend_, local_ring_bytes_ + gbytes) != nullptr) {
        ts_stage_bytes_.store(ckpt_stage_.capacity());
        const void* d_ring = ring_resident ? resident_local_rings_[static_cast<size_t>(dseq.resident_local_slot)] : nullptr;
        if (!ckpt_stage_.snapshot(*cuda_backend_, stream_, d_ring, local_ring_bytes_, d_global_kv_slab_,
                                  global_block_bytes_, dseq.global_blocks.data(), need_blocks)) {
            return false;
        }
        const uint8_t* ring_src = ring_resident ? ckpt_stage_.ring() : static_cast<const uint8_t*>(dseq.ram_local_rings);
        ckpt.local_rings.assign(ring_src, ring_src + local_ring_bytes_);
        const uint8_t* blk_src = ckpt_stage_.blocks(local_ring_bytes_);
        ckpt.global_blocks_data.assign(blk_src, blk_src + gbytes);
        staged = true;
        ts_save_stage_.fetch_add(1);
    }
    if (!staged) {
        ts_save_plain_.fetch_add(1);
        ckpt.local_rings.resize(local_ring_bytes_);
        if (ring_resident) {
            cuda_backend_->copy_d2h(ckpt.local_rings.data(),
                                    resident_local_rings_[static_cast<size_t>(dseq.resident_local_slot)],
                                    local_ring_bytes_);
        } else {
            std::memcpy(ckpt.local_rings.data(), dseq.ram_local_rings, local_ring_bytes_);
        }

        ckpt.global_blocks_data.resize(gbytes);
        for (size_t i = 0; i < need_blocks; ++i) {
            const int32_t b = dseq.global_blocks[i];
            cudaMemcpyAsync(ckpt.global_blocks_data.data() + i * global_block_bytes_,
                            d_global_kv_slab_ + static_cast<size_t>(b) * global_block_bytes_,
                            global_block_bytes_, cudaMemcpyDeviceToHost, stream_);
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }

    // Persist to Tier-2 NVMe SSD so DSpark stays ON across RAM eviction and full server restarts!
    // INK4060_TURN_FAST bit 8: an entry that stays in RAM gets its file from the writer thread (below).
    const bool ssd_async = ssd_ready && fits_ram && (turn_fast & kTurnFastSsdAsync) != 0;
    bool ssd_ok = false;
    if (ssd_ready && !ssd_async) {
        ts_ssd_sync_.fetch_add(1);
        ssd_ok = write_checkpoint_file(*ssd_store_, ckpt, protected_pack_ids, protected_ckpt_hash);
    }

    if (fits_ram) {
        // Evict LRU RAM entries until within RAM budget (evicted entries remain safely on SSD!)
        while (!prefix_cache_lru_.empty() && (prefix_cache_bytes_ + entry_bytes > max_cache_bytes)) {
            const auto& tail = prefix_cache_lru_.back();
            prefix_cache_bytes_ -= tail.total_bytes;
            prefix_cache_map_.erase(tail.hash);
            prefix_cache_lru_.pop_back();
        }
        prefix_cache_lru_.push_front(std::move(ckpt));
        prefix_cache_map_[prefix_hash] = prefix_cache_lru_.begin();
        prefix_cache_bytes_ += entry_bytes;
        if (ssd_async) {
            // The job reads the new entry (a list node does not move); each call that erases an entry or reads
            // the SSD index waits for the job first.
            const PrefixCheckpoint* entry = &prefix_cache_lru_.front();
            const bool has_prot = (protected_pack_ids != nullptr);
            std::unordered_set<uint64_t> prot = has_prot ? *protected_pack_ids : std::unordered_set<uint64_t>{};
            auto job = [this, store = ssd_store_, entry, has_prot, prot = std::move(prot), protected_ckpt_hash]() {
                if (!write_checkpoint_file(*store, *entry, has_prot ? &prot : nullptr, protected_ckpt_hash)) {
                    ts_ssd_async_failed_.fetch_add(1);
                }
            };
            if (ssd_writer_.submit(job)) {
                ts_ssd_async_.fetch_add(1);
            } else {
                ts_ssd_sync_.fetch_add(1);
                job();
            }
        }
        return true;
    }
    return ssd_ok;
}

bool DSparkDrafter::upload_prefix_checkpoint(const PrefixCheckpoint& ckpt, DSparkSeqState& dseq) {
    const size_t all_blocks = ckpt.global_blocks_data.size() / global_block_bytes_;
    // With a layer-1 window, upload only the newest blocks that the window can still read.
    size_t skip = 0;
    if (global_window_ > 0) {
        const size_t keep = static_cast<size_t>((global_window_ + kDsparkBlockTokens - 1) / kDsparkBlockTokens + 1);
        if (all_blocks > keep) skip = all_blocks - keep;
    }
    const size_t n_blocks = all_blocks - skip;
    release_seq(dseq);
    if (free_global_blocks_.size() < n_blocks) return false;

    dseq.ctx_origin = 0;
    dseq.ctx_start = ckpt.ctx_start + static_cast<int>(skip) * kDsparkBlockTokens;
    dseq.ctx_len = ckpt.ctx_len - static_cast<int>(skip) * kDsparkBlockTokens;
    dseq.f_rnn_bf16 = ckpt.f_rnn_bf16;
    dseq.has_f_rnn = !ckpt.f_rnn_bf16.empty();
    dseq.adaptive_draft_steps = 4;
    dseq.ema_accepted = 2.0f;

    // INK4060_TURN_FAST bit 4: the ring and the blocks go through the pinned stage buffer (queued copies; the
    // synchronisation below completes them). Else (or with no pinned memory) the copies of before.
    const bool staged = (turn_fast_env() & kTurnFastUploadStage) != 0 &&
                        ckpt.local_rings.size() == local_ring_bytes_ &&
                        ckpt_stage_.ensure(*cuda_backend_, local_ring_bytes_ + n_blocks * global_block_bytes_) != nullptr;
    dseq.global_blocks.reserve(n_blocks);
    for (size_t i = 0; i < n_blocks; ++i) {
        const int32_t b = free_global_blocks_.back();
        free_global_blocks_.pop_back();
        dseq.global_blocks.push_back(b);
        if (!staged) {
            cudaMemcpyAsync(d_global_kv_slab_ + static_cast<size_t>(b) * global_block_bytes_,
                            ckpt.global_blocks_data.data() + (skip + i) * global_block_bytes_,
                            global_block_bytes_, cudaMemcpyHostToDevice, stream_);
        }
    }
    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    bool copies_ok = true;
    if (staged) {
        ts_stage_bytes_.store(ckpt_stage_.capacity());
        ts_upload_stage_.fetch_add(1);
        copies_ok = ckpt_stage_.upload(*cuda_backend_, stream_, local_ring, ckpt.local_rings.data(), local_ring_bytes_,
                                       d_global_kv_slab_, global_block_bytes_, dseq.global_blocks.data(), n_blocks,
                                       ckpt.global_blocks_data.data() + skip * global_block_bytes_);
    } else {
        ts_upload_plain_.fetch_add(1);
        cudaMemcpyAsync(local_ring, ckpt.local_rings.data(), local_ring_bytes_,
                        cudaMemcpyHostToDevice, stream_);
    }
    if (dseq.has_f_rnn) {
        cudaMemcpyAsync(d_f_rnn_, dseq.f_rnn_bf16.data(),
                        dseq.f_rnn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        last_f_rnn_owner_ = &dseq;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !copies_ok) {
        release_seq(dseq);
        return false;
    }
    return true;
}

bool DSparkDrafter::restore_prefix_checkpoint(uint64_t prefix_hash, DSparkSeqState& dseq, int expected_ctx_len) {
    if (!ready_) return false;
    auto it = prefix_cache_map_.find(prefix_hash);
    if (it != prefix_cache_map_.end()) {
        const PrefixCheckpoint& ckpt = *it->second;
        if (expected_ctx_len > 0 && ckpt.ctx_start + ckpt.ctx_len != expected_ctx_len) return false;
        prefix_cache_lru_.splice(prefix_cache_lru_.begin(), prefix_cache_lru_, it->second);
        return upload_prefix_checkpoint(ckpt, dseq);
    }

    // Tier-2 SSD fallback: restore DSpark checkpoint from NVMe SSD after RAM eviction or server restart!
    if (ssd_store_ && ssd_store_->is_open()) {
        ssd_writer_.drain();  // a checkpoint file in work: complete (it reads a RAM entry; this path erases entries)
        PrefixCheckpoint ckpt{};
        ckpt.hash = prefix_hash;
        if (!ssd_store_->read_dspark_checkpoint(prefix_hash, expected_ctx_len,
                                                mtp_.hidden_size, global_block_bytes_, local_ring_bytes_,
                                                ckpt.ctx_start, ckpt.ctx_len,
                                                ckpt.f_rnn_bf16, ckpt.local_rings, ckpt.global_blocks_data)) {
            return false;
        }
        ckpt.total_bytes = ckpt.f_rnn_bf16.size() * sizeof(uint16_t) +
                           ckpt.local_rings.size() + ckpt.global_blocks_data.size();
        if (!upload_prefix_checkpoint(ckpt, dseq)) return false;

        // Warm RAM LRU with the restored checkpoint if it fits within default 512 MiB RAM budget
        constexpr size_t kDefaultDsparkRamBudget = 512ULL * 1024 * 1024;
        if (ckpt.total_bytes <= kDefaultDsparkRamBudget) {
            while (!prefix_cache_lru_.empty() && (prefix_cache_bytes_ + ckpt.total_bytes > kDefaultDsparkRamBudget)) {
                const auto& tail = prefix_cache_lru_.back();
                prefix_cache_bytes_ -= tail.total_bytes;
                prefix_cache_map_.erase(tail.hash);
                prefix_cache_lru_.pop_back();
            }
            prefix_cache_bytes_ += ckpt.total_bytes;
            prefix_cache_lru_.push_front(std::move(ckpt));
            prefix_cache_map_[prefix_hash] = prefix_cache_lru_.begin();
        }
        return true;
    }

    return false;
}

void DSparkDrafter::reset_seq(DSparkSeqState& dseq, int ctx_start) {
    release_seq(dseq);
    dseq.ctx_start = ctx_start;
    dseq.ctx_origin = ctx_start;
    dseq.ctx_len = 0;
    dseq.has_f_rnn = false;
    dseq.f_rnn_bf16.assign(static_cast<size_t>(mtp_.hidden_size), 0);
    dseq.adaptive_draft_steps = 4;
    dseq.ema_accepted = 2.0f;
    dseq.pos_acc = PosAcceptEst{};
    dseq.lk_acc = PosAcceptEst{};
    dseq.spec_ns = 0;
    // INK4060_SPEC_SMALL: the start estimate of a new stream follows the acceptance of the streams before it.
    if (small_cfg_.mode != 0 && accept_prior_den_ > 0.0f) {
        spec_small_seed(&dseq.pos_acc, accept_prior_num_ / accept_prior_den_, accept_prior_den_);
    }
}

void DSparkDrafter::release_seq(DSparkSeqState& dseq) {
    if (last_f_rnn_owner_ == &dseq) last_f_rnn_owner_ = nullptr;
    for (int32_t b : dseq.global_blocks) free_global_blocks_.push_back(b);
    dseq.global_blocks.clear();
    if (dseq.resident_local_slot >= 0 &&
        static_cast<size_t>(dseq.resident_local_slot) < resident_owners_.size()) {
        if (resident_owners_[dseq.resident_local_slot] == &dseq) {
            resident_owners_[dseq.resident_local_slot] = nullptr;
        }
        dseq.resident_local_slot = -1;
    }
    if (dseq.ram_local_rings && cuda_backend_) {
        cuda_backend_->free_pinned_ram(dseq.ram_local_rings);
        dseq.ram_local_rings = nullptr;
    }
    dseq.ctx_len = 0;
    dseq.has_f_rnn = false;
}

bool DSparkDrafter::ensure_global_blocks(DSparkSeqState& dseq, int rel_tokens) {
    if (rel_tokens <= 0) return true;
    const size_t need = static_cast<size_t>((rel_tokens + kDsparkBlockTokens - 1) / kDsparkBlockTokens);
    while (dseq.global_blocks.size() < need) {
        if (free_global_blocks_.empty()) return false;
        dseq.global_blocks.push_back(free_global_blocks_.back());
        free_global_blocks_.pop_back();
    }
    return true;
}

__nv_bfloat16* DSparkDrafter::pin_local_ring(DSparkSeqState& dseq) {
    dseq.last_use_tick = ++lru_clock_;
    if (dseq.resident_local_slot >= 0 &&
        resident_owners_[dseq.resident_local_slot] == &dseq) {
        return resident_local_rings_[dseq.resident_local_slot];
    }

    int chosen = -1;
    for (size_t i = 0; i < resident_owners_.size(); ++i) {
        if (resident_owners_[i] == nullptr) { chosen = static_cast<int>(i); break; }
    }
    if (chosen < 0) {
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < resident_owners_.size(); ++i) {
            if (resident_owners_[i]->last_use_tick < oldest) {
                oldest = resident_owners_[i]->last_use_tick;
                chosen = static_cast<int>(i);
            }
        }
        // Evict victim's local SWA rings (8 MiB) to pinned host RAM
        DSparkSeqState* victim = resident_owners_[chosen];
        if (!victim->ram_local_rings) {
            victim->ram_local_rings = cuda_backend_->alloc_pinned_ram(local_ring_bytes_);
        }
        if (victim->ram_local_rings) {
            cuda_backend_->copy_d2h(victim->ram_local_rings, resident_local_rings_[chosen], local_ring_bytes_);
        }
        victim->resident_local_slot = -1;
        resident_owners_[chosen] = nullptr;
    }

    resident_owners_[chosen] = &dseq;
    dseq.resident_local_slot = chosen;
    if (dseq.ram_local_rings) {
        cuda_backend_->copy_h2d(resident_local_rings_[chosen], dseq.ram_local_rings, local_ring_bytes_);
        cuda_backend_->free_pinned_ram(dseq.ram_local_rings);
        dseq.ram_local_rings = nullptr;
    } else {
        cuda_backend_->zero_vram(resident_local_rings_[chosen], local_ring_bytes_);
    }
    return resident_local_rings_[chosen];
}

void DSparkDrafter::upload_block_table(const DSparkSeqState& dseq) {
    const int n = static_cast<int>(dseq.global_blocks.size());
    if (n <= 0) return;
    std::memcpy(h_block_table_stage_, dseq.global_blocks.data(), static_cast<size_t>(n) * sizeof(int32_t));
    cudaMemcpyAsync(d_block_table_, h_block_table_stage_, static_cast<size_t>(n) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream_);
}

bool DSparkDrafter::ingest_context_taps(DSparkSeqState& dseq,
                                        const __nv_bfloat16* d_taps_bf16,
                                        int pos0,
                                        int count,
                                        bool update_f_rnn,
                                        std::string* err,
                                        bool sync_after) {
    if (!ready_ || count <= 0) return true;
    if (count > max_prefill_chunk_) {
        if (err) *err = "DSparkDrafter::ingest_context_taps count exceeds max_prefill_chunk";
        return false;
    }
    if (pos0 < dseq.ctx_start) {
        if (err) *err = "DSparkDrafter::ingest_context_taps pos0 < ctx_start";
        return false;
    }

    const int rel_pos0 = pos0 - dseq.ctx_start;
    if (!ensure_global_blocks(dseq, rel_pos0 + count)) {
        if (err) *err = "DSparkDrafter Layer-1 Global KV pool exhausted";
        return false;
    }
    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    upload_block_table(dseq);

    const int C = mtp_.hidden_size;
    const int KVH = mtp_.num_key_value_heads;
    const int KV = KVH * mtp_.head_dim;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());

    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        const DSparkLayerWeights& lw = layers_[i];
        launch_dspark_mix_rmsnorm(d_taps_bf16, d_fuse_alpha_ + i * num_taps,
                                  reinterpret_cast<const __nv_bfloat16*>(lw.dflare_norm->ptr),
                                  d_ctx_norm_, count, num_taps, C, mtp_.rms_norm_eps, stream_);
        launch_linear(d_ctx_norm_, lw.k_proj_ctx, d_k_ctx_, nullptr, count, KV, C);
        launch_linear(d_ctx_norm_, lw.v_proj_ctx, d_v_ctx_, nullptr, count, KV, C);
        launch_dspark_qk_norm_rope(nullptr, d_k_ctx_, nullptr,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.k_norm_ctx->ptr),
                                   pos0, count, 0, KVH, mtp_.head_dim,
                                   mtp_.rope_theta, mtp_.rms_norm_eps, stream_);
        if (lw.is_local) {
            launch_dspark_kv_write_local_bf16(d_k_ctx_, d_v_ctx_, local_ring,
                                              pos0, count, lw.local_idx, mtp_.sliding_window_size,
                                              KVH, mtp_.head_dim, stream_);
        } else {
            launch_dspark_kv_write_global_q8(d_k_ctx_, d_v_ctx_, d_global_kv_slab_, d_block_table_,
                                             rel_pos0, count, KVH, mtp_.head_dim, stream_);
        }
    }

    if (update_f_rnn) {
        if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_ != &dseq && last_f_rnn_owner_->has_f_rnn) {
            last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
        const __nv_bfloat16* last_tap = d_taps_bf16 + static_cast<size_t>(count - 1) * num_taps * C;
        launch_dspark_mix_rmsnorm(last_tap, d_fuse_alpha_ + mtp_.num_hidden_layers * num_taps,
                                  reinterpret_cast<const __nv_bfloat16*>(t_mh_dflare_norm_->ptr),
                                  d_f_rnn_, 1, num_taps, C, mtp_.rms_norm_eps, stream_);
        if (sync_after) {
            dseq.f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(dseq.f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
        }
        dseq.has_f_rnn = true;
        last_f_rnn_owner_ = &dseq;
    }

    if (sync_after) {
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark ingest_context_taps sync", err)) return false;
    }
    dseq.ctx_len = std::max(dseq.ctx_len, rel_pos0 + count);
    apply_global_window(dseq);
    return true;
}

// INK4060_DSPARK_INGEST_BATCH=0 keeps the per-stream ingest loop of the fused rounds (and 3 stream syncs).
static bool dspark_ingest_batch_on() {
    static const bool v = [] { const char* e = std::getenv("INK4060_DSPARK_INGEST_BATCH"); return !(e && e[0] == '0'); }();
    return v && !reference_kernels_forced();
}

bool DSparkDrafter::ingest_taps_multi(DSparkSeqState* const* dseqs, const __nv_bfloat16* const* taps,
                                      const int* pos0s, const int* counts, int n, bool* handled, std::string* err) {
    *handled = false;
    if (!ready_ || n < 2 || n > 4 || !dspark_ingest_batch_on()) return true;
    const int C = mtp_.hidden_size;
    const int KVH = mtp_.num_key_value_heads;
    const int KV = KVH * mtp_.head_dim;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());
    int total = 0;
    for (int s = 0; s < n; ++s) {
        if (counts[s] < 1 || counts[s] > 4 || pos0s[s] < dseqs[s]->ctx_start) return true;
        total += counts[s];
        for (int j = 0; j < s; ++j) {
            if (dseqs[j] == dseqs[s]) return true;
        }
    }
    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        for (const LoadedTensor* w : {layers_[i].k_proj_ctx, layers_[i].v_proj_ctx}) {
            if (w->meta.qtype != QuantType::Q6_G32 && w->meta.qtype != QuantType::Q8_G32) return true;
        }
    }
    // gathered rows live in d_ctx_norm_ / d_k_ctx_ / d_v_ctx_ (max_prefill_chunk_ rows each)
    if (total > kDsparkIngestMaxRows || total > max_prefill_chunk_) return true;
    // Every stream must get its blocks without the blocks the window slides of earlier streams free: then
    // ensure_global_blocks below cannot fail after state changed (else the per-stream loop handles it).
    size_t need_blocks = 0;
    for (int s = 0; s < n; ++s) {
        const size_t need = static_cast<size_t>((pos0s[s] - dseqs[s]->ctx_start + counts[s] + kDsparkBlockTokens - 1) /
                                                kDsparkBlockTokens);
        if (need > dseqs[s]->global_blocks.size()) need_blocks += need - dseqs[s]->global_blocks.size();
    }
    if (need_blocks > free_global_blocks_.size()) return true;
    // Pin all rings first; the batch needs every stream resident in its own slot at launch time.
    __nv_bfloat16* rings[4] = {};
    for (int s = 0; s < n; ++s) rings[s] = pin_local_ring(*dseqs[s]);
    for (int s = 0; s < n; ++s) {
        const int slot = dseqs[s]->resident_local_slot;
        if (slot < 0 || resident_owners_[static_cast<size_t>(slot)] != dseqs[s] ||
            resident_local_rings_[static_cast<size_t>(slot)] != rings[s]) {
            return true;
        }
    }
    *handled = true;

    // A dirty d_f_rnn_ (= d_f_rnn_multi_[0]) of a sequence outside this batch goes to its host copy first.
    if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_->has_f_rnn) {
        bool in_batch = false;
        for (int s = 0; s < n; ++s) in_batch = in_batch || (last_f_rnn_owner_ == dseqs[s]);
        if (!in_batch) {
            last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
        }
    }
    last_f_rnn_owner_ = nullptr;  // d_f_rnn_ (= d_f_rnn_multi_[0]) is overwritten below; all host copies are fresh after

    // Host bookkeeping in the order of the per-stream loop: blocks, block table upload (before the window slide),
    // context length and window slide. Gathered rows: streams with 2..4 rows first, then 1-row streams.
    DsparkIngestRows rows{};
    DsparkMixRows mix{};
    int order[4] = {};
    int no = 0;
    for (int pass = 0; pass < 2; ++pass)
        for (int s = 0; s < n; ++s)
            if ((counts[s] >= 2) == (pass == 0)) order[no++] = s;
    int rows_multi = 0;  // rows of streams with >= 2 rows (the head of the gathered rows)
    int stream_rel0[4] = {};
    for (int s = 0; s < n; ++s) {
        DSparkSeqState& d = *dseqs[s];
        const int rel_pos0 = pos0s[s] - d.ctx_start;
        if (!ensure_global_blocks(d, rel_pos0 + counts[s])) {
            if (err) *err = "DSparkDrafter Layer-1 Global KV pool exhausted";
            return false;
        }
        const int nblk = static_cast<int>(d.global_blocks.size());
        int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
        std::memcpy(h_bt, d.global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
        cudaMemcpyAsync(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        rows.ring[s] = rings[s];
        rows.btab[s] = d_block_table_multi_[s];
        stream_rel0[s] = rel_pos0;  // rows use the position relative to ctx_start before the slide (as the loop)
        d.ctx_len = std::max(d.ctx_len, rel_pos0 + counts[s]);
        apply_global_window(d);
    }
    int r = 0;
    for (int k = 0; k < n; ++k) {
        const int s = order[k];
        for (int j = 0; j < counts[s]; ++j, ++r) {
            rows.pos[r] = pos0s[s] + j;
            rows.rel_pos[r] = stream_rel0[s] + j;
            rows.stream[r] = s;
            mix.src[r] = taps[s] + static_cast<size_t>(j) * num_taps * C;
            mix.dst[r] = d_ctx_norm_ + static_cast<size_t>(r) * C;
        }
        if (counts[s] >= 2) rows_multi += counts[s];
    }
    rows.n = mix.n = total;

    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        const DSparkLayerWeights& lw = layers_[i];
        launch_dspark_mix_rmsnorm_rows(mix, d_fuse_alpha_ + i * num_taps,
                                       reinterpret_cast<const __nv_bfloat16*>(lw.dflare_norm->ptr), num_taps, C,
                                       mtp_.rms_norm_eps, stream_);
        // Rows of streams with 2..4 rows: batched GEMV in chunks of 2..8 rows (per-row result independent of the
        // chunk, the same kernel family as the per-stream launch); 1-row streams: their own 1-row launch.
        const int n_chunks = (rows_multi + 7) / 8;
        int off = 0;
        for (int c = 0; c < n_chunks; ++c) {
            const int len = rows_multi / n_chunks + (c < rows_multi % n_chunks ? 1 : 0);
            launch_linear(d_ctx_norm_ + static_cast<size_t>(off) * C, lw.k_proj_ctx, d_k_ctx_ + static_cast<size_t>(off) * KV,
                          nullptr, len, KV, C);
            launch_linear(d_ctx_norm_ + static_cast<size_t>(off) * C, lw.v_proj_ctx, d_v_ctx_ + static_cast<size_t>(off) * KV,
                          nullptr, len, KV, C);
            off += len;
        }
        for (; off < total; ++off) {
            launch_linear(d_ctx_norm_ + static_cast<size_t>(off) * C, lw.k_proj_ctx, d_k_ctx_ + static_cast<size_t>(off) * KV,
                          nullptr, 1, KV, C);
            launch_linear(d_ctx_norm_ + static_cast<size_t>(off) * C, lw.v_proj_ctx, d_v_ctx_ + static_cast<size_t>(off) * KV,
                          nullptr, 1, KV, C);
        }
        launch_dspark_k_norm_rope_rows(d_k_ctx_, reinterpret_cast<const __nv_bfloat16*>(lw.k_norm_ctx->ptr), rows, KVH,
                                       mtp_.head_dim, mtp_.rope_theta, mtp_.rms_norm_eps, stream_);
        if (lw.is_local) {
            launch_dspark_kv_write_local_bf16_rows(d_k_ctx_, d_v_ctx_, rows, lw.local_idx, mtp_.sliding_window_size, KVH,
                                                   mtp_.head_dim, stream_);
        } else {
            launch_dspark_kv_write_global_q8_rows(d_k_ctx_, d_v_ctx_, d_global_kv_slab_, rows, KVH, stream_);
        }
    }
    // f_rnn of every stream from its last tap row into its own buffer, then to the host copies.
    DsparkMixRows fr{};
    fr.n = n;
    for (int s = 0; s < n; ++s) {
        fr.src[s] = taps[s] + static_cast<size_t>(counts[s] - 1) * num_taps * C;
        fr.dst[s] = d_f_rnn_multi_[s];
    }
    launch_dspark_mix_rmsnorm_rows(fr, d_fuse_alpha_ + mtp_.num_hidden_layers * num_taps,
                                   reinterpret_cast<const __nv_bfloat16*>(t_mh_dflare_norm_->ptr), num_taps, C,
                                   mtp_.rms_norm_eps, stream_);
    for (int s = 0; s < n; ++s) {
        dseqs[s]->f_rnn_bf16.resize(static_cast<size_t>(C));
        cudaMemcpyAsync(dseqs[s]->f_rnn_bf16.data(), d_f_rnn_multi_[s], static_cast<size_t>(C) * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, stream_);
        dseqs[s]->has_f_rnn = true;
    }
    g_dspark_ingest_batch_rounds.fetch_add(1, std::memory_order_relaxed);
    return check_cuda(cudaStreamSynchronize(stream_), "DSpark ingest_taps_multi sync", err);
}

// Slide the layer-1 window: drop whole blocks older than global_window_ tokens and move ctx_start
// forward by the same multiple of 16. Block indices stay (pos - ctx_start) >> 4, so the kernels
// read exactly the keys in [ctx_start, pos0): between global_window_ and global_window_ + 15 tokens.
void DSparkDrafter::apply_global_window(DSparkSeqState& dseq) {
    if (global_window_ <= 0) return;
    const int drop = (dseq.ctx_len - global_window_) / kDsparkBlockTokens;
    if (drop <= 0) return;
    const size_t n = std::min(static_cast<size_t>(drop), dseq.global_blocks.size());
    for (size_t i = 0; i < n; ++i) free_global_blocks_.push_back(dseq.global_blocks[i]);
    dseq.global_blocks.erase(dseq.global_blocks.begin(), dseq.global_blocks.begin() + static_cast<std::ptrdiff_t>(n));
    dseq.ctx_start += static_cast<int>(n) * kDsparkBlockTokens;
    dseq.ctx_len -= static_cast<int>(n) * kDsparkBlockTokens;
}

bool DSparkDrafter::draft_block(DSparkSeqState& dseq,
                                int32_t anchor_token,
                                int pos_start,
                                const SamplingParams& sp,
                                std::vector<int32_t>& out_draft_tokens,
                                std::vector<std::vector<float>>* out_draft_probs,
                                std::string* err,
                                int num_draft_steps,
                                float* out_conf) {
    if (!ready_) {
        if (err) *err = "DSparkDrafter not initialized";
        return false;
    }
    RoundProfiler::Clock::time_point prof_t0{};
    if (rprof_) prof_t0 = RoundProfiler::Clock::now();
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int max_ns = B - 1;
    const int NS = (num_draft_steps > 0 && num_draft_steps < max_ns) ? num_draft_steps : max_ns;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;

    __nv_bfloat16* local_ring = pin_local_ring(dseq);
    const int res_slot = dseq.resident_local_slot;
    upload_block_table(dseq);
    if (last_f_rnn_owner_ != &dseq) {
        if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_->has_f_rnn) {
            last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
            cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
            cudaStreamSynchronize(stream_);
        }
        if (dseq.has_f_rnn && dseq.f_rnn_bf16.size() == static_cast<size_t>(C)) {
            cudaMemcpyAsync(d_f_rnn_, dseq.f_rnn_bf16.data(),
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        } else {
            cudaMemsetAsync(d_f_rnn_, 0, static_cast<size_t>(C) * sizeof(uint16_t), stream_);
        }
        last_f_rnn_owner_ = &dseq;
    }

    // Upload per-round dynamic inputs outside CUDA Graph
    const size_t vocab_rows = static_cast<size_t>(t_embed_->meta.shape[0]);
    const int32_t tid = (anchor_token >= 0 && static_cast<size_t>(anchor_token) < vocab_rows) ? anchor_token : 0;
    const auto* emb_table = reinterpret_cast<const __nv_bfloat16*>(t_embed_->ptr);
    std::memcpy(h_anchor_stage_, emb_table + static_cast<size_t>(tid) * C, static_cast<size_t>(C) * sizeof(__nv_bfloat16));
    cudaMemcpyAsync(d_anchor_raw_, h_anchor_stage_, static_cast<size_t>(C) * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, stream_);

    h_meta_stage_->pos = pos_start;
    h_meta_stage_->seq_len = dseq.ctx_start;
    cudaMemcpyAsync(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), cudaMemcpyHostToDevice, stream_);
    h_draft_ids_stage_[0] = anchor_token;
    cudaMemcpyAsync(d_draft_ids_, h_draft_ids_stage_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    const bool w1_is_q8 = (t_mh_markov_w1_->meta.qtype == QuantType::Q8_G32);
    const int w1_vocab = static_cast<int>(t_mh_markov_w1_->meta.shape[0]);

    auto enqueue_transformer_and_ctx = [&](const DecodeStepMeta* meta_ptr) {
        launch_rms_norm_bf16(d_anchor_raw_, nullptr,
                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                             d_blk_resid_, 1, C, cfg_.rms_norm_eps, stream_);
        for (int b = 1; b < B; ++b) {
            cudaMemcpyAsync(d_blk_resid_ + static_cast<size_t>(b) * C, t_mask_embed_->ptr,
                            static_cast<size_t>(C) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        }
        for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
            const DSparkLayerWeights& lw = layers_[i];
            if (i == 0) {
                launch_rms_norm_bf16(d_blk_resid_, nullptr,
                                     reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                     d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
            } else {
                launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                          reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                          d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
            }
            launch_linear(d_blk_h_, lw.q_proj, d_blk_q_, nullptr, B, Q, C);
            launch_linear(d_blk_h_, lw.k_proj, d_blk_k_, nullptr, B, KV, C);
            launch_linear(d_blk_h_, lw.v_proj, d_blk_v_, nullptr, B, KV, C);
            launch_dspark_qk_norm_rope(d_blk_q_, d_blk_k_,
                                       reinterpret_cast<const __nv_bfloat16*>(lw.q_norm->ptr),
                                       reinterpret_cast<const __nv_bfloat16*>(lw.k_norm->ptr),
                                       pos_start, B, H, KVH, mtp_.head_dim,
                                       mtp_.rope_theta, mtp_.rms_norm_eps, stream_, meta_ptr);

            const void* ctx_kv = lw.is_local ? static_cast<const void*>(local_ring)
                                             : static_cast<const void*>(d_global_kv_slab_);
            launch_dspark_block_attn(d_blk_q_, d_blk_k_, d_blk_v_, ctx_kv,
                                     lw.is_local ? nullptr : d_block_table_,
                                     d_part_o_, d_part_ml_, d_blk_attn_,
                                     dseq.ctx_start, pos_start, B,
                                     lw.is_local ? 1 : 0, lw.local_idx, mtp_.sliding_window_size,
                                     H, KVH, stream_, meta_ptr);

            launch_linear(d_blk_attn_, lw.o_proj, d_blk_o_, nullptr, B, C, Q);
            launch_dspark_add_rmsnorm(d_blk_o_, d_blk_resid_,
                                      reinterpret_cast<const __nv_bfloat16*>(lw.post_attention_layernorm->ptr),
                                      d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

            launch_linear(d_blk_h_, lw.gate_proj, d_blk_gate_, nullptr, B, IM, C);
            launch_linear(d_blk_h_, lw.up_proj, d_blk_up_, nullptr, B, IM, C);
            launch_dspark_silu_mul(d_blk_gate_, d_blk_up_, d_blk_mlp_mid_, static_cast<int64_t>(B) * IM, stream_);
            launch_linear(d_blk_mlp_mid_, lw.down_proj, d_blk_mlp_out_, nullptr, B, C, IM);
        }

        launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                  reinterpret_cast<const __nv_bfloat16*>(t_norm_->ptr),
                                  d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

        const __nv_bfloat16* spec_hidden = d_blk_h_ + C;  // skip anchor row 0
        launch_linear(spec_hidden, t_unembed_, nullptr, d_base_logits_, NS, V, C);
        launch_dspark_build_markov_ctx_inputs(spec_hidden, d_f_rnn_, d_markov_ctx_in_, NS, C, stream_);
        launch_gemm_bf16_prefill(d_markov_ctx_in_, d_rnn_w_ctx_, nullptr, d_markov_ctx_, NS, 3 * R, 2 * C, stream_);
        launch_dspark_add_bias_bf16_to_fp32(d_markov_ctx_,
                                            reinterpret_cast<const __nv_bfloat16*>(t_mh_rnn_proj_b_->ptr),
                                            NS, 3 * R, stream_);
        cudaMemsetAsync(d_markov_in_, 0, static_cast<size_t>(R) * sizeof(__nv_bfloat16), stream_);
    };

    out_draft_tokens.resize(static_cast<size_t>(NS));
    if (out_draft_probs) {
        out_draft_probs->clear();
        if (sp.temperature > 0.0f) out_draft_probs->resize(static_cast<size_t>(NS));
    }

    // Fast path: Greedy DSpark Block-8 runs ENTIRE 3-layer transformer + ALL NS Markov steps
    // inside ONE WDDM CUDA Graph with ZERO intermediate CPU syncs!
    if (sp.temperature <= 0.0f) {
        // INK4060_DRAFT_CONF_RULE: step s writes its block maxima (and block ids) to part s of the two scratch
        // buffers, so all steps of the draft are still there after the graph. Each buffer holds one value for each
        // vocabulary row, the parts need 7 values for each 32 rows. Without the rule every step uses part 0.
        const size_t conf_blocks = static_cast<size_t>((V + 31) / 32);
        const size_t conf_step = (conf_cfg_.flags & 1) ? conf_blocks : 0;
        auto enqueue_greedy_all = [&](const DecodeStepMeta* meta_ptr) {
            enqueue_transformer_and_ctx(meta_ptr);
            for (int s = 0; s < NS; ++s) {
                launch_dspark_markov_w1_lookup(
                    w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
                    w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
                    w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
                    0, w1_vocab, R, d_markov_in_ + R, stream_, d_draft_ids_ + s);
                launch_gemm_bf16_prefill(d_markov_in_, d_rnn_w_state_, nullptr, d_markov_raw_, 1, 3 * R, 2 * R, stream_);
                launch_dspark_markov_gate(d_markov_raw_, d_markov_ctx_ + static_cast<size_t>(s) * (3 * R),
                                          d_markov_in_, d_markov_latent_, R, stream_);
                launch_dspark_markov_q8_top1(d_markov_latent_, d_fold_q8_codes_, d_fold_q8_sc_,
                                             d_base_logits_ + static_cast<size_t>(s) * V, d_fold_bias_,
                                             d_step_bias_ + static_cast<size_t>(s) * conf_step,
                                             reinterpret_cast<int32_t*>(d_step_logits_) + static_cast<size_t>(s) * conf_step,
                                             d_draft_ids_ + s + 1, V, R, cfg_.final_logit_softcapping, stream_);
            }
        };

        static const bool single_graph_env = [] {
            const char* e = std::getenv("INK4060_SINGLE_GRAPH");
            return !(e && e[0] == '0');
        }();
        if (use_cuda_graph_ && single_graph_env && res_slot >= 0 && static_cast<size_t>(res_slot) < draft_graphs_.size() &&
            NS >= 1 && NS <= 7) {
            DecodeCudaGraph& dgraph = *draft_graphs_[static_cast<size_t>(res_slot)][static_cast<size_t>(NS)];
            if (!dgraph.is_captured() || dgraph.captured_slot_id() != res_slot) {
                if (!check_cuda(cudaStreamSynchronize(stream_), "draft pre-capture sync", err)) return false;
                if (!dgraph.begin_capture(stream_, err)) return false;
                enqueue_greedy_all(d_step_meta_);
                if (!dgraph.end_capture(stream_, res_slot, err)) return false;
                if (rprof_) rprof_->note_capture();
            }
            prof_draft_begin(rprof_, prof_t0, stream_);
            dgraph.touch();
            if (!dgraph.launch(stream_, err)) return false;
        } else {
            prof_draft_begin(rprof_, prof_t0, stream_);
            enqueue_greedy_all(d_step_meta_);
        }
        if (rprof_) rprof_->gpu_end(RoundProfiler::DraftGpu, stream_);

        cudaMemcpyAsync(h_draft_ids_stage_ + 1, d_draft_ids_ + 1,
                        static_cast<size_t>(NS) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        const bool want_conf = out_conf && conf_step != 0 && h_conf_cap_ >= static_cast<size_t>(NS) * conf_blocks;
        if (want_conf) {
            cudaMemcpyAsync(h_conf_vals_, d_step_bias_, static_cast<size_t>(NS) * conf_blocks * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_);
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark greedy draft sync", err)) return false;
        for (int s = 0; s < NS; ++s) out_draft_tokens[s] = h_draft_ids_stage_[s + 1];
        if (out_conf) {
            for (int s = 0; s < NS; ++s) {
                out_conf[s] = want_conf ? draft_conf_from_blocks(h_conf_vals_ + static_cast<size_t>(s) * conf_blocks,
                                                                 static_cast<int>(conf_blocks))
                                        : 1.0f;
            }
        }
        return true;
    }

    // Sampled path (temperature > 0): runs transformer + host top-p Markov loop
    enqueue_transformer_and_ctx(nullptr);
    std::vector<float> step_logits_host(static_cast<size_t>(V));
    int32_t prev = anchor_token;
    for (int s = 0; s < NS; ++s) {
        launch_dspark_markov_w1_lookup(
            w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
            w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
            w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
            prev, w1_vocab, R, d_markov_in_ + R, stream_);

        launch_gemm_bf16_prefill(d_markov_in_, d_rnn_w_state_, nullptr, d_markov_raw_, 1, 3 * R, 2 * R, stream_);
        launch_dspark_markov_gate(d_markov_raw_, d_markov_ctx_ + static_cast<size_t>(s) * (3 * R),
                                  d_markov_in_, d_markov_latent_, R, stream_);

        launch_gemv_q8_g32(d_markov_latent_, d_fold_q8_codes_, d_fold_q8_sc_,
                           nullptr, d_step_bias_, V, R, stream_);
        launch_dspark_add_softcap_fp32(d_base_logits_ + static_cast<size_t>(s) * V,
                                       d_step_bias_, d_fold_bias_, d_step_logits_,
                                       V, cfg_.final_logit_softcapping, stream_);

        cudaMemcpyAsync(step_logits_host.data(), d_step_logits_,
                        static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark markov sample sync", err)) return false;

        std::vector<float> probs;
        ModelRunner::compute_sampling_probs(step_logits_host.data(), V, sp, probs);

        std::mt19937_64 rng(sp.seed ^ 0xD5A2C001ULL ^ (static_cast<uint64_t>(pos_start + s) * 0x517cc1b727220a95ULL));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double u = u01(rng);
        double acc = 0.0;
        int32_t chosen = 0;
        int32_t last_nonzero = 0;
        bool picked = false;
        for (int i = 0; i < V; ++i) {
            if (probs[i] <= 0.0f) continue;
            last_nonzero = i;
            acc += probs[i];
            if (acc >= u) { chosen = i; picked = true; break; }
        }
        if (!picked) chosen = last_nonzero;
        prev = chosen;
        if (out_draft_probs) (*out_draft_probs)[s] = std::move(probs);
        out_draft_tokens[s] = prev;
    }
    return true;
}

namespace {
std::atomic<uint64_t> g_small_deep2{0};
std::atomic<uint64_t> g_small_deep3{0};
std::atomic<uint64_t> g_small_switches{0};
std::atomic<uint64_t> g_conf_steps{0};
std::atomic<uint64_t> g_conf_cut{0};
std::atomic<uint64_t> g_conf_fused_streams{0};
std::atomic<uint64_t> g_conf_fused_cut{0};
}  // namespace

bool DSparkDrafter::small_round_plan(DSparkSeqState* const* dseqs, const int* pos0s, int n, int* ns, int runner_cap) {
    // a stream cannot have more drafts than the row buffers of the runner hold (a runner with another mode)
    const int cap = std::min(stream_cap_, runner_cap);
    const int markov_rows = static_cast<int>(dspark_markov_rows(markov_drafts_));
    // a round with another stream count ends the deep rounds of the other counts
    for (int m = 2; m <= 3; ++m) {
        if (m != n) {
            small_state_[m].deep = false;
            small_state_[m].streak = 0;
        }
    }
    if (small_override_ == 0 || n < 1 || n > 4) return false;
    if (small_override_ == 2) {
        if (small_fixed_n_ != n) return false;
        int fixed[4] = {};
        for (int s = 0; s < n; ++s) fixed[s] = std::clamp(small_fixed_ns_[s], 1, n == 1 ? kSpecMaxDrafts : cap);
        if (!spec_small_fits(fixed, n, cap, markov_rows)) return false;
        std::copy(fixed, fixed + n, ns);
        return true;
    }
    if (small_cfg_.mode == 0 || n < 2 || n > 3) return false;
    const PosAcceptEst* est[4] = {};
    for (int s = 0; s < n; ++s) est[s] = &dseqs[s]->pos_acc;
    SpecModeState& st = small_state_[n];
    const uint64_t sw0 = st.switches;
    int planned[4] = {};
    const bool deep = spec_small_plan(small_cfg_, n, est, pos0s, &st, planned);
    g_small_switches.fetch_add(st.switches - sw0, std::memory_order_relaxed);
    if (!spec_small_fits(planned, n, cap, markov_rows)) return false;   // the round of today
    std::copy(planned, planned + n, ns);
    if (deep) (n == 2 ? g_small_deep2 : g_small_deep3).fetch_add(1, std::memory_order_relaxed);
    return true;
}

void DSparkDrafter::small_round_note(DSparkSeqState& d, int n, int s, int pos0, int ns, int acc_drafts, bool score, double round_ms) {
    if (score && small_cfg_.mode != 0) d.pos_acc.update(ns, acc_drafts);
    // decayed acceptance of all greedy streams: accepted positions over tested positions
    constexpr float kPriorDecay = 0.998f;
    accept_prior_num_ = kPriorDecay * accept_prior_num_ + static_cast<float>(acc_drafts);
    accept_prior_den_ = kPriorDecay * accept_prior_den_ + static_cast<float>(acc_drafts + (acc_drafts < ns ? 1 : 0));
    if (spec_trace_) {
        static const auto t_start = std::chrono::steady_clock::now();
        const double t_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(spec_trace_, "R %d %d %p %d %d %d %.3f %.3f\n", n, s, static_cast<void*>(&d), pos0, ns, acc_drafts, round_ms, t_ms);
        if (s + 1 == n) std::fflush(spec_trace_);
    }
}

// Diagnostic of INK4060_DRAFT_CONF: runs the Markov head steps of the greedy drafts again on the buffers of the
// draft that has just run (base logits and Markov context are still valid before the ingest), copies the logits of
// each step to the host and writes the softmax probability of the top-1 token to the trace:
// "C <pos0> <ns> <p1 ... pns> <tokens equal to the drafts>".
bool DSparkDrafter::trace_draft_confidence(int32_t anchor_token, int pos0, const std::vector<int32_t>& drafts, std::string* err) {
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;
    const bool w1_is_q8 = (t_mh_markov_w1_->meta.qtype == QuantType::Q8_G32);
    const int w1_vocab = static_cast<int>(t_mh_markov_w1_->meta.shape[0]);
    const int NS = static_cast<int>(drafts.size());
    if (!spec_trace_) return true;
    std::vector<float> lg(static_cast<size_t>(V));
    cudaMemsetAsync(d_markov_in_, 0, static_cast<size_t>(R) * sizeof(__nv_bfloat16), stream_);
    int32_t prev = anchor_token;
    int same = 0;
    std::string line = "C " + std::to_string(pos0) + " " + std::to_string(NS);
    for (int s = 0; s < NS; ++s) {
        launch_dspark_markov_w1_lookup(
            w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
            w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
            w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
            prev, w1_vocab, R, d_markov_in_ + R, stream_);
        launch_gemm_bf16_prefill(d_markov_in_, d_rnn_w_state_, nullptr, d_markov_raw_, 1, 3 * R, 2 * R, stream_);
        launch_dspark_markov_gate(d_markov_raw_, d_markov_ctx_ + static_cast<size_t>(s) * (3 * R), d_markov_in_, d_markov_latent_, R, stream_);
        launch_gemv_q8_g32(d_markov_latent_, d_fold_q8_codes_, d_fold_q8_sc_, nullptr, d_step_bias_, V, R, stream_);
        launch_dspark_add_softcap_fp32(d_base_logits_ + static_cast<size_t>(s) * V, d_step_bias_, d_fold_bias_, d_step_logits_, V,
                                       cfg_.final_logit_softcapping, stream_);
        cudaMemcpyAsync(lg.data(), d_step_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        if (!check_cuda(cudaStreamSynchronize(stream_), "draft confidence sync", err)) return false;
        int arg = 0;
        for (int i = 1; i < V; ++i) {
            if (lg[static_cast<size_t>(i)] > lg[static_cast<size_t>(arg)]) arg = i;
        }
        const double mx = lg[static_cast<size_t>(arg)];
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += std::exp(static_cast<double>(lg[static_cast<size_t>(i)]) - mx);
        char buf[32];
        std::snprintf(buf, sizeof(buf), " %.4f", 1.0 / sum);
        line += buf;
        if (arg == drafts[static_cast<size_t>(s)]) ++same;
        prev = drafts[static_cast<size_t>(s)];
    }
    std::fprintf(spec_trace_, "%s %d\n", line.c_str(), same);
    return true;
}

bool DSparkDrafter::speculative_step(ModelRunner& runner,
                                     SequenceKvState& seq,
                                     DSparkSeqState& dseq,
                                     int32_t anchor_token,
                                     const SamplingParams& sp,
                                     std::vector<int32_t>& out_emitted_tokens,
                                     DSparkStats* stats,
                                     std::string* err,
                                     int fixed_draft_steps) {
    const int pos0 = seq.num_tokens;
    const int max_ns = mtp_.block_size - 1;
    int ns = (fixed_draft_steps > 0)
                 ? std::min(fixed_draft_steps, max_ns)
                 : std::clamp(dseq.adaptive_draft_steps, 3, max_ns);
    // Measurement only (set_small_override, INK4060_SPEC_SMALL_FIX), greedy stream: a fixed draft count of 1..7
    // (2..8 verify rows: the row class of today's steps, so the tokens do not change).
    const bool greedy = sp.temperature <= 0.0f;
    bool planned_fixed = false;
    if (fixed_draft_steps <= 0 && greedy) {
        DSparkSeqState* dp = &dseq;
        int planned = ns;
        planned_fixed = small_round_plan(&dp, &pos0, 1, &planned, kSpecMaxDrafts);
        if (planned_fixed) ns = std::clamp(planned, 1, max_ns);
    }
    // INK4060_DRAFT_CONF_RULE, greedy stream, no fixed count: the step drafts the whole block, and the verify gets
    // the first drafts that the confidence of the drafter pays for (conf_draft_count). The rule of today stays for
    // a measurement phase "o" (set_small_override(0)); a phase "r" uses the rule.
    const bool conf_ready = (conf_cfg_.flags & 1) != 0 && greedy && fixed_draft_steps <= 0;
    const bool conf_rule = conf_ready && !planned_fixed && small_override_ != 0;
    if (conf_rule) ns = max_ns;
    float conf[kSpecMaxDrafts] = {};
    const bool conf_read = conf_rule || (conf_ready && spec_trace_ != nullptr);
    const auto small_t0 = std::chrono::steady_clock::now();

    RoundProfiler::Clock::time_point prof_round0{}, prof_t{};
    if (rprof_) {
        rprof_->begin_round(1);
        prof_round0 = prof_t = RoundProfiler::Clock::now();
    }
    std::vector<int32_t> draft_toks;
    std::vector<std::vector<float>> draft_probs;
    if (!draft_block(dseq, anchor_token, pos0, sp, draft_toks,
                     (sp.temperature > 0.0f) ? &draft_probs : nullptr, err, ns, conf_read ? conf : nullptr)) {
        return false;
    }
    // INK4060_DRAFT_CONF=1 with INK4060_SPEC_TRACE (diagnostic, measurement runs only): the top-1 probability of the
    // drafter at each draft position, for an offline test of a confidence rule for the draft count.
    static const bool s_conf = env_switch_on("INK4060_DRAFT_CONF");
    if (s_conf && greedy && spec_trace_ && !trace_draft_confidence(anchor_token, pos0, draft_toks, err)) return false;
    if (conf_read) {
        const int drafted = static_cast<int>(draft_toks.size());
        const int keep = conf_rule ? std::clamp(conf_draft_count(conf_cfg_, conf, drafted, 1e-3f * static_cast<float>(pos0)), 1, drafted)
                                   : drafted;
        if (spec_trace_) {
            // "B <streams> <stream> <pos0> <drafts made> <confidence of each position> <drafts that the verify gets>"
            std::string line = "B 1 0 " + std::to_string(pos0) + " " + std::to_string(drafted);
            char buf[32];
            for (int i = 0; i < drafted; ++i) {
                std::snprintf(buf, sizeof(buf), " %.4f", conf[i]);
                line += buf;
            }
            std::fprintf(spec_trace_, "%s %d\n", line.c_str(), keep);
        }
        if (conf_rule) {
            g_conf_steps.fetch_add(1, std::memory_order_relaxed);
            g_conf_cut.fetch_add(static_cast<uint64_t>(drafted - keep), std::memory_order_relaxed);
            draft_toks.resize(static_cast<size_t>(keep));
            ns = keep;
        }
    }
    if (rprof_) {
        rprof_->add_host(RoundProfiler::DraftWall, RoundProfiler::ms_since(prof_t));
        prof_t = RoundProfiler::Clock::now();
    }

    int32_t verify_tokens[8];
    verify_tokens[0] = anchor_token;
    for (int i = 0; i < ns; ++i) verify_tokens[i + 1] = draft_toks[i];

    int accepted_kv = 0;
    if (!runner.verify_block(seq, verify_tokens, ns + 1, sp,
                             (sp.temperature > 0.0f) ? &draft_probs : nullptr,
                             &accepted_kv, &out_emitted_tokens, err)) {
        return false;
    }
    if (rprof_) {
        rprof_->add_host(RoundProfiler::VerifyWall, RoundProfiler::ms_since(prof_t));
        prof_t = RoundProfiler::Clock::now();
        rprof_->gpu_begin(RoundProfiler::IngestGpu, stream_);
    }

    // Ingest the `accepted_kv` committed target taps into DSpark context KV & update f_rnn (async on stream_!)
    if (!ingest_context_taps(dseq, runner.d_tap_buf(), pos0, accepted_kv, true, err, /*sync_after=*/false)) {
        return false;
    }
    if (rprof_) {
        rprof_->gpu_end(RoundProfiler::IngestGpu, stream_);
        rprof_->add_host(RoundProfiler::IngestWall, RoundProfiler::ms_since(prof_t));
    }

    const int acc_drafts = std::max(0, accepted_kv - 1);
    if (greedy) {
        small_round_note(dseq, 1, 0, pos0, ns, acc_drafts, true,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - small_t0).count());
    }
    dseq.ema_accepted = 0.70f * dseq.ema_accepted + 0.30f * static_cast<float>(acc_drafts);
    // MoE-bandwidth-optimal horizon on RTX 4060 Ti (each extra verify row activates ~5-6 unique experts):
    // stay tight (ns=2..3) during lower-acceptance reasoning/prose, and surge (+2 up to 7) on code streaks!
    if (acc_drafts == ns && ns < max_ns) {
        dseq.adaptive_draft_steps = std::min(max_ns, ns + 2);
    } else if (dseq.ema_accepted < 1.30f) {
        dseq.adaptive_draft_steps = 3;
    } else if (dseq.ema_accepted < 2.60f) {
        dseq.adaptive_draft_steps = 4;
    } else if (dseq.ema_accepted < 4.20f) {
        dseq.adaptive_draft_steps = 5;
    } else {
        dseq.adaptive_draft_steps = max_ns;
    }

    if (stats) {
        stats->total_rounds += 1;
        stats->total_drafted += static_cast<uint64_t>(ns);
        stats->total_accepted_drafts += static_cast<uint64_t>(acc_drafts);
        stats->total_emitted += static_cast<uint64_t>(out_emitted_tokens.size());
        stats->hist.add(ns, acc_drafts);
    }
    if (rprof_) {
        rprof_->add_host(RoundProfiler::RoundWall, RoundProfiler::ms_since(prof_round0));
        const int em = static_cast<int>(out_emitted_tokens.size());
        rprof_->end_round(&acc_drafts, &em);
    }
    return true;
}

bool DSparkDrafter::draft_batch_layers() {
    // INK4060_DRAFT_BATCH=0 restores the per-stream drafter layers (gemv_batch per stream).
    static const bool v = [] {
        const char* e = std::getenv("INK4060_DRAFT_BATCH");
        return !(e && e[0] == '0');
    }();
    return v;
}

// draft_block_multi body with every drafter linear run once over num_streams x B rows. Row-wise kernels
// (norms, SiLU) run over all rows; RoPE and block attention stay per stream (own position, KV and meta).
void DSparkDrafter::enqueue_multi_layers_batched(int num_streams, bool use_meta,
                                                 __nv_bfloat16* const* local_rings, const int* pos_starts,
                                                 const int* eff_ns, const int* row_offs,
                                                 DSparkSeqState* const* dseqs) {
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int NR = num_streams * B;
    auto rows_of = [&](__nv_bfloat16* base, int s, int width) {
        return base + static_cast<size_t>(s) * B * width;
    };
    auto mark = [&](int cls, int launches = 1, double bytes = 0.0) { if (mprof_) mprof_->mark(cls, stream_, launches, bytes); };
    auto wbytes = [](const LoadedTensor* t) { return t ? static_cast<double>(t->meta.data_bytes) : 0.0; };

    for (int s = 0; s < num_streams; ++s) {
        __nv_bfloat16* resid_s = rows_of(d_blk_resid_, s, C);
        launch_rms_norm_bf16(d_anchor_raw_multi_[s], nullptr,
                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                             resid_s, 1, C, cfg_.rms_norm_eps, stream_);
        for (int b = 1; b < B; ++b) {
            cudaMemcpyAsync(resid_s + static_cast<size_t>(b) * C, t_mask_embed_->ptr,
                            static_cast<size_t>(C) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        }
    }
    mark(MultiProf::kDrInit, num_streams * B);
    for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
        const DSparkLayerWeights& lw = layers_[i];
        if (i == 0) {
            launch_rms_norm_bf16(d_blk_resid_, nullptr,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                 d_blk_h_, NR, C, mtp_.rms_norm_eps, stream_);
        } else {
            launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                      reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                      d_blk_h_, NR, C, mtp_.rms_norm_eps, stream_);
        }
        mark(MultiProf::kDrNorm);
        launch_linear(d_blk_h_, lw.q_proj, d_blk_q_, nullptr, NR, Q, C);
        launch_linear(d_blk_h_, lw.k_proj, d_blk_k_, nullptr, NR, KV, C);
        launch_linear(d_blk_h_, lw.v_proj, d_blk_v_, nullptr, NR, KV, C);
        mark(MultiProf::kDrQkv, 3, wbytes(lw.q_proj) + wbytes(lw.k_proj) + wbytes(lw.v_proj));
        for (int s = 0; s < num_streams; ++s) {
            const DecodeStepMeta* meta_ptr = use_meta ? d_step_meta_multi_[s] : nullptr;
            __nv_bfloat16* q_s = rows_of(d_blk_q_, s, Q);
            __nv_bfloat16* k_s = rows_of(d_blk_k_, s, KV);
            __nv_bfloat16* v_s = rows_of(d_blk_v_, s, KV);
            launch_dspark_qk_norm_rope(q_s, k_s,
                                       reinterpret_cast<const __nv_bfloat16*>(lw.q_norm->ptr),
                                       reinterpret_cast<const __nv_bfloat16*>(lw.k_norm->ptr),
                                       pos_starts[s], B, H, KVH, mtp_.head_dim,
                                       mtp_.rope_theta, mtp_.rms_norm_eps, stream_, meta_ptr);
            const void* ctx_kv = lw.is_local ? static_cast<const void*>(local_rings[s])
                                             : static_cast<const void*>(d_global_kv_slab_);
            launch_dspark_block_attn(q_s, k_s, v_s, ctx_kv,
                                     lw.is_local ? nullptr : d_block_table_multi_[s],
                                     d_part_o_, d_part_ml_, rows_of(d_blk_attn_, s, Q),
                                     dseqs[s]->ctx_start, pos_starts[s], B,
                                     lw.is_local ? 1 : 0, lw.local_idx, mtp_.sliding_window_size,
                                     H, KVH, stream_, meta_ptr);
        }
        mark(MultiProf::kDrAttn, 3 * num_streams);
        launch_linear(d_blk_attn_, lw.o_proj, d_blk_o_, nullptr, NR, C, Q);
        mark(MultiProf::kDrO, 1, wbytes(lw.o_proj));
        launch_dspark_add_rmsnorm(d_blk_o_, d_blk_resid_,
                                  reinterpret_cast<const __nv_bfloat16*>(lw.post_attention_layernorm->ptr),
                                  d_blk_h_, NR, C, mtp_.rms_norm_eps, stream_);
        mark(MultiProf::kDrNorm);
        launch_linear(d_blk_h_, lw.gate_proj, d_blk_gate_, nullptr, NR, IM, C);
        launch_linear(d_blk_h_, lw.up_proj, d_blk_up_, nullptr, NR, IM, C);
        mark(MultiProf::kDrMlp, 2, wbytes(lw.gate_proj) + wbytes(lw.up_proj));
        launch_dspark_silu_mul(d_blk_gate_, d_blk_up_, d_blk_mlp_mid_, static_cast<int64_t>(NR) * IM, stream_);
        mark(MultiProf::kDrNorm);
        launch_linear(d_blk_mlp_mid_, lw.down_proj, d_blk_mlp_out_, nullptr, NR, C, IM);
        mark(MultiProf::kDrMlp, 1, wbytes(lw.down_proj));
    }
    launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                              reinterpret_cast<const __nv_bfloat16*>(t_norm_->ptr),
                              d_blk_h_, NR, C, mtp_.rms_norm_eps, stream_);
    for (int s = 0; s < num_streams; ++s) {
        const __nv_bfloat16* spec_hidden = rows_of(d_blk_h_, s, C) + C;
        const int ns = eff_ns[s];
        cudaMemcpyAsync(d_ctx_norm_ + static_cast<size_t>(row_offs[s]) * C, spec_hidden,
                        static_cast<size_t>(ns) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        launch_dspark_build_markov_ctx_inputs(spec_hidden, d_f_rnn_multi_[s],
                                              d_markov_ctx_in_ + static_cast<size_t>(row_offs[s]) * (2 * C),
                                              ns, C, stream_);
    }
    mark(MultiProf::kDrNorm, 1 + 2 * num_streams);
}

bool DSparkDrafter::draft_block_multi(DSparkSeqState* const* dseqs,
                                      const int32_t* anchors,
                                      const int* pos_starts,
                                      std::vector<int32_t>* out_draft_tokens,
                                      const int* ns_arr,
                                      int num_streams,
                                      std::string* err,
                                      float (*out_conf)[kSpecMaxDrafts]) {
    if (!ready_) {
        if (err) *err = "DSparkDrafter not initialized";
        return false;
    }
    if (num_streams <= 0 || num_streams > 4) {
        if (err) *err = "DSparkDrafter::draft_block_multi requires 1 <= num_streams <= 4";
        return false;
    }
    RoundProfiler::Clock::time_point prof_t0{};
    if (rprof_) prof_t0 = RoundProfiler::Clock::now();
    const int C = mtp_.hidden_size;
    const int H = mtp_.num_attention_heads;
    const int KVH = mtp_.num_key_value_heads;
    const int Q = H * mtp_.head_dim;
    const int KV = KVH * mtp_.head_dim;
    const int IM = mtp_.intermediate_size;
    const int B = mtp_.block_size;
    const int R = mtp_.markov_rank;
    const int V = cfg_.unpadded_vocab_size;

    {
        // INK4060_POISON=<byte>: diagnostic. Fill the draft-phase scratch (block buffers, logits, Markov) before
        // every multi-stream draft so that reads of memory not written in this round change the drafts.
        static const int poison = [] {
            const char* e = std::getenv("INK4060_POISON");
            return e ? std::atoi(e) : -1;
        }();
        if (poison >= 0) {
            auto* b = reinterpret_cast<uint8_t*>(d_blk_resid_);
            cudaMemsetAsync(b, poison & 0xff, static_cast<size_t>(scratch_slab_ + scratch_bytes_ - b), stream_);
        }
    }

    int eff_ns[4] = {};
    int row_offs[4] = {};
    int total_ns = 0;
    __nv_bfloat16* local_rings[4] = {};
    int res_slots[4] = {};
    bool all_ns3 = true;

    for (int s = 0; s < num_streams; ++s) {
        eff_ns[s] = std::clamp(ns_arr[s], 1, stream_cap_);
        if (eff_ns[s] != 3) all_ns3 = false;
        row_offs[s] = total_ns;
        total_ns += eff_ns[s];
        local_rings[s] = pin_local_ring(*dseqs[s]);
        res_slots[s] = dseqs[s]->resident_local_slot;
    }
    if (static_cast<size_t>(total_ns) > dspark_markov_rows(markov_drafts_)) {
        if (err) *err = "DSparkDrafter::draft_block_multi: more drafts than Markov head rows";
        return false;
    }

    // Sync any dirty GPU d_f_rnn_ back to its owner's host vector first so all streams have fresh f_rnn_bf16
    if (last_f_rnn_owner_ != nullptr && last_f_rnn_owner_->has_f_rnn) {
        last_f_rnn_owner_->f_rnn_bf16.resize(static_cast<size_t>(C));
        cudaMemcpyAsync(last_f_rnn_owner_->f_rnn_bf16.data(), d_f_rnn_,
                        static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        last_f_rnn_owner_ = nullptr;
    }

    const size_t vocab_rows = static_cast<size_t>(t_embed_->meta.shape[0]);
    const auto* emb_table = reinterpret_cast<const __nv_bfloat16*>(t_embed_->ptr);

    // Upload per-round dynamic inputs outside CUDA Graph (block tables, f_rnn, anchors, step meta, initial draft_ids)
    for (int s = 0; s < num_streams; ++s) {
        const int nblk = static_cast<int>(dseqs[s]->global_blocks.size());
        if (nblk > 0) {
            int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
            std::memcpy(h_bt, dseqs[s]->global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
            cudaMemcpyAsync(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
        }
        if (dseqs[s]->has_f_rnn && dseqs[s]->f_rnn_bf16.size() == static_cast<size_t>(C)) {
            cudaMemcpyAsync(d_f_rnn_multi_[s], dseqs[s]->f_rnn_bf16.data(),
                            static_cast<size_t>(C) * sizeof(uint16_t), cudaMemcpyHostToDevice, stream_);
        } else {
            cudaMemsetAsync(d_f_rnn_multi_[s], 0, static_cast<size_t>(C) * sizeof(uint16_t), stream_);
        }
        const int32_t tid = (anchors[s] >= 0 && static_cast<size_t>(anchors[s]) < vocab_rows) ? anchors[s] : 0;
        std::memcpy(h_anchor_stage_ + static_cast<size_t>(s) * C,
                    emb_table + static_cast<size_t>(tid) * C,
                    static_cast<size_t>(C) * sizeof(__nv_bfloat16));
        cudaMemcpyAsync(d_anchor_raw_multi_[s], h_anchor_stage_ + static_cast<size_t>(s) * C,
                        static_cast<size_t>(C) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream_);

        h_meta_stage_[s].pos = pos_starts[s];
        h_meta_stage_[s].seq_len = dseqs[s]->ctx_start;
        cudaMemcpyAsync(d_step_meta_multi_[s], &h_meta_stage_[s], sizeof(DecodeStepMeta),
                        cudaMemcpyHostToDevice, stream_);

        h_draft_ids_stage_[s * 8] = anchors[s];
        cudaMemcpyAsync(d_draft_ids_multi_[s], &h_draft_ids_stage_[s * 8], sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
    }
    last_f_rnn_owner_ = dseqs[0];

    const bool w1_is_q8 = (t_mh_markov_w1_->meta.qtype == QuantType::Q8_G32);
    const int w1_vocab = static_cast<int>(t_mh_markov_w1_->meta.shape[0]);
    const int n_blocks = (V + 31) / 32;
    float* part_vals[4] = {
        d_step_bias_,
        d_step_bias_ + n_blocks,
        d_step_bias_ + 2 * n_blocks,
        d_step_bias_ + 3 * n_blocks,
    };
    int32_t* part_ids[4] = {
        reinterpret_cast<int32_t*>(d_step_logits_),
        reinterpret_cast<int32_t*>(d_step_logits_) + n_blocks,
        reinterpret_cast<int32_t*>(d_step_logits_) + 2 * n_blocks,
        reinterpret_cast<int32_t*>(d_step_logits_) + 3 * n_blocks,
    };
    // INK4060_DRAFT_CONF_RULE bit 1: draft position (stream s, step) writes its block maxima and block ids to part
    // row_offs[s] + step of the two scratch buffers (each holds one value for each vocabulary row), so all
    // positions of the round are still there after the graph. Without the bit: the 4 parts above, one for each stream.
    const bool conf_parts = (conf_cfg_.flags & 2) != 0 && static_cast<size_t>(total_ns) * static_cast<size_t>(n_blocks) <= static_cast<size_t>(V) &&
                            total_ns <= kConfMaxParts;

    auto enqueue_multi_all = [&](bool use_meta) {
        if (draft_batch_layers()) {
            enqueue_multi_layers_batched(num_streams, use_meta, local_rings, pos_starts, eff_ns, row_offs, dseqs);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const DSparkSeqState& dseq = *dseqs[s];
            __nv_bfloat16* local_ring = local_rings[s];
            const int32_t* d_btab = d_block_table_multi_[s];
            const __nv_bfloat16* d_anc = d_anchor_raw_multi_[s];
            const __nv_bfloat16* d_frnn = d_f_rnn_multi_[s];
            const int pos_start = pos_starts[s];
            const DecodeStepMeta* meta_ptr = use_meta ? d_step_meta_multi_[s] : nullptr;
            const int ns = eff_ns[s];
            const int dst_row_off = row_offs[s];

            launch_rms_norm_bf16(d_anc, nullptr,
                                 reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                                 d_blk_resid_, 1, C, cfg_.rms_norm_eps, stream_);
            for (int b = 1; b < B; ++b) {
                cudaMemcpyAsync(d_blk_resid_ + static_cast<size_t>(b) * C, t_mask_embed_->ptr,
                                static_cast<size_t>(C) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            }
            for (int i = 0; i < mtp_.num_hidden_layers; ++i) {
                const DSparkLayerWeights& lw = layers_[i];
                if (i == 0) {
                    launch_rms_norm_bf16(d_blk_resid_, nullptr,
                                         reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                         d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
                } else {
                    launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                              reinterpret_cast<const __nv_bfloat16*>(lw.input_layernorm->ptr),
                                              d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);
                }
                launch_linear(d_blk_h_, lw.q_proj, d_blk_q_, nullptr, B, Q, C);
                launch_linear(d_blk_h_, lw.k_proj, d_blk_k_, nullptr, B, KV, C);
                launch_linear(d_blk_h_, lw.v_proj, d_blk_v_, nullptr, B, KV, C);
                launch_dspark_qk_norm_rope(d_blk_q_, d_blk_k_,
                                           reinterpret_cast<const __nv_bfloat16*>(lw.q_norm->ptr),
                                           reinterpret_cast<const __nv_bfloat16*>(lw.k_norm->ptr),
                                           pos_start, B, H, KVH, mtp_.head_dim,
                                           mtp_.rope_theta, mtp_.rms_norm_eps, stream_, meta_ptr);

                const void* ctx_kv = lw.is_local ? static_cast<const void*>(local_ring)
                                                 : static_cast<const void*>(d_global_kv_slab_);
                launch_dspark_block_attn(d_blk_q_, d_blk_k_, d_blk_v_, ctx_kv,
                                         lw.is_local ? nullptr : d_btab,
                                         d_part_o_, d_part_ml_, d_blk_attn_,
                                         dseq.ctx_start, pos_start, B,
                                         lw.is_local ? 1 : 0, lw.local_idx, mtp_.sliding_window_size,
                                         H, KVH, stream_, meta_ptr);

                launch_linear(d_blk_attn_, lw.o_proj, d_blk_o_, nullptr, B, C, Q);
                launch_dspark_add_rmsnorm(d_blk_o_, d_blk_resid_,
                                          reinterpret_cast<const __nv_bfloat16*>(lw.post_attention_layernorm->ptr),
                                          d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

                launch_linear(d_blk_h_, lw.gate_proj, d_blk_gate_, nullptr, B, IM, C);
                launch_linear(d_blk_h_, lw.up_proj, d_blk_up_, nullptr, B, IM, C);
                launch_dspark_silu_mul(d_blk_gate_, d_blk_up_, d_blk_mlp_mid_, static_cast<int64_t>(B) * IM, stream_);
                launch_linear(d_blk_mlp_mid_, lw.down_proj, d_blk_mlp_out_, nullptr, B, C, IM);
            }

            launch_dspark_add_rmsnorm(d_blk_mlp_out_, d_blk_resid_,
                                      reinterpret_cast<const __nv_bfloat16*>(t_norm_->ptr),
                                      d_blk_h_, B, C, mtp_.rms_norm_eps, stream_);

            const __nv_bfloat16* spec_hidden = d_blk_h_ + C;
            cudaMemcpyAsync(d_ctx_norm_ + static_cast<size_t>(dst_row_off) * C, spec_hidden,
                            static_cast<size_t>(ns) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
            launch_dspark_build_markov_ctx_inputs(spec_hidden, d_frnn,
                                                  d_markov_ctx_in_ + static_cast<size_t>(dst_row_off) * (2 * C),
                                                  ns, C, stream_);
        }

        // Fused 340 MiB t_unembed_ projection across ALL active sequences (`total_ns` rows <= 4 x multi_drafts_) in ONE kernel launch!
        auto mark = [&](int cls, int launches = 1, double bytes = 0.0) {
            if (mprof_) mprof_->mark(cls, stream_, launches, bytes);
        };
        launch_linear(d_ctx_norm_, t_unembed_, nullptr, d_base_logits_, total_ns, V, C);
        mark(MultiProf::kDrUnembed, 1, static_cast<double>(t_unembed_->meta.data_bytes));
        launch_gemm_bf16_prefill(d_markov_ctx_in_, d_rnn_w_ctx_, nullptr, d_markov_ctx_, total_ns, 3 * R, 2 * C, stream_);
        launch_dspark_add_bias_bf16_to_fp32(d_markov_ctx_,
                                            reinterpret_cast<const __nv_bfloat16*>(t_mh_rnn_proj_b_->ptr),
                                            total_ns, 3 * R, stream_);

        int max_step = 0;
        for (int s = 0; s < num_streams; ++s) {
            cudaMemsetAsync(d_markov_in_multi_[s], 0, static_cast<size_t>(R) * sizeof(__nv_bfloat16), stream_);
            max_step = std::max(max_step, eff_ns[s]);
        }
        mark(MultiProf::kDrMarkovCtx, 2 + num_streams, 3.0 * R * 2.0 * C * 2.0);

        for (int step = 0; step < max_step; ++step) {
            const __nv_bfloat16* lat_act[4] = {};
            const float* base_act[4] = {};
            float* pval_act[4] = {};
            int32_t* pid_act[4] = {};
            int32_t* out_act[4] = {};
            int n_act = 0;

            for (int s = 0; s < num_streams; ++s) {
                if (step >= eff_ns[s]) continue;
                launch_dspark_markov_w1_lookup(
                    w1_is_q8 ? reinterpret_cast<const int8_t*>(t_mh_markov_w1_->sub_ptr(0)) : nullptr,
                    w1_is_q8 ? reinterpret_cast<const __half*>(t_mh_markov_w1_->sub_ptr(1)) : nullptr,
                    w1_is_q8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(t_mh_markov_w1_->ptr),
                    0, w1_vocab, R, d_markov_in_multi_[s] + R, stream_, d_draft_ids_multi_[s] + step);
                launch_gemm_bf16_prefill(d_markov_in_multi_[s], d_rnn_w_state_, nullptr,
                                         d_markov_raw_multi_[s], 1, 3 * R, 2 * R, stream_);
                launch_dspark_markov_gate(d_markov_raw_multi_[s],
                                          d_markov_ctx_ + static_cast<size_t>(row_offs[s] + step) * (3 * R),
                                          d_markov_in_multi_[s], d_markov_latent_multi_[s], R, stream_);
                lat_act[n_act] = d_markov_latent_multi_[s];
                base_act[n_act] = d_base_logits_ + static_cast<size_t>(row_offs[s] + step) * V;
                const size_t part = static_cast<size_t>(row_offs[s] + step) * static_cast<size_t>(n_blocks);
                pval_act[n_act] = conf_parts ? d_step_bias_ + part : part_vals[s];
                pid_act[n_act] = conf_parts ? reinterpret_cast<int32_t*>(d_step_logits_) + part : part_ids[s];
                out_act[n_act] = d_draft_ids_multi_[s] + step + 1;
                ++n_act;
            }
            mark(MultiProf::kDrMarkovStep, 3 * n_act);
            // Fused N-Stream Markov Q8 Top-1: reads 51 MiB d_fold_q8_codes_ ONCE for all active streams!
            launch_dspark_markov_q8_multi_top1(
                n_act,
                lat_act[0], lat_act[1], lat_act[2], lat_act[3],
                d_fold_q8_codes_, d_fold_q8_sc_,
                base_act[0], base_act[1], base_act[2], base_act[3],
                d_fold_bias_,
                pval_act[0], pid_act[0], pval_act[1], pid_act[1],
                pval_act[2], pid_act[2], pval_act[3], pid_act[3],
                out_act[0], out_act[1], out_act[2], out_act[3],
                V, R, cfg_.final_logit_softcapping, stream_);
            mark(MultiProf::kDrMarkovTop1, 1, static_cast<double>(V) * R + static_cast<double>(V) * R / 32.0 * 2.0);
        }
    };

    bool distinct_slots = true;
    int slot_key = num_streams << 8;
    for (int s = 0; s < num_streams; ++s) {
        if (res_slots[s] < 0 || res_slots[s] >= 4) { distinct_slots = false; break; }
        slot_key |= ((res_slots[s] & 3) << (2 * s));
        for (int j = 0; j < s; ++j) {
            if (res_slots[s] == res_slots[j]) { distinct_slots = false; break; }
        }
    }

    (void)all_ns3;
    // INK4060_DRAFT_MULTI_GRAPH=0 runs the multi-stream draft eagerly (diagnostic / fallback switch).
    static const bool multi_graph_env = [] {
        const char* e = std::getenv("INK4060_DRAFT_MULTI_GRAPH");
        return !(e && e[0] == '0');
    }();
    if (mprof_ && num_streams == 4 && draft_batch_layers()) {
        // Eager diagnostic draft (see MultiProf): the same launches as the graph, with device step meta.
        mprof_->begin(stream_);
        enqueue_multi_all(true);
        mprof_->end_phase(stream_, false);
    } else if (use_cuda_graph_ && multi_graph_env && distinct_slots) {
        // Graph key = slot tuple + per-stream draft length (1..7).
        int graph_key = slot_key;
        for (int s = 0; s < num_streams; ++s) graph_key |= ((eff_ns[s] - 1) & 7) << (12 + 3 * s);
        static uint64_t s_draft_graph_tick = 0;
        if (!draft_multi_graphs_[graph_key] || !draft_multi_graphs_[graph_key]->is_captured() ||
            draft_multi_graphs_[graph_key]->captured_slot_id() != graph_key) {
            if (!check_cuda(cudaStreamSynchronize(stream_), "draft_multi pre-capture sync", err)) return false;
            evict_lru_graphs(draft_multi_graphs_, kMaxMultiGraphs, graph_key);
            auto& g = draft_multi_graphs_[graph_key];
            if (!g) g = std::make_unique<DecodeCudaGraph>();
            g->set_budgeted(true);
            if (!g->begin_capture(stream_, err)) return false;
            enqueue_multi_all(true);
            if (!g->end_capture(stream_, graph_key, err)) return false;
            if (rprof_) rprof_->note_capture();
        }
        auto& gptr = draft_multi_graphs_[graph_key];
        gptr->lru_tick = ++s_draft_graph_tick;
        gptr->touch();
        prof_draft_begin(rprof_, prof_t0, stream_);
        if (!gptr->launch(stream_, err)) return false;
    } else {
        prof_draft_begin(rprof_, prof_t0, stream_);
        enqueue_multi_all(false);
    }
    if (rprof_) rprof_->gpu_end(RoundProfiler::DraftGpu, stream_);

    for (int s = 0; s < num_streams; ++s) {
        cudaMemcpyAsync(h_draft_ids_stage_ + s * 8 + 1, d_draft_ids_multi_[s] + 1,
                        static_cast<size_t>(eff_ns[s]) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }
    const bool want_conf = out_conf && conf_parts && h_conf_cap_ >= static_cast<size_t>(total_ns) * static_cast<size_t>(n_blocks);
    if (want_conf) {
        cudaMemcpyAsync(h_conf_vals_, d_step_bias_, static_cast<size_t>(total_ns) * static_cast<size_t>(n_blocks) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "DSpark greedy draft_block_multi sync", err)) return false;
    if (out_conf) {
        for (int s = 0; s < num_streams; ++s) {
            for (int i = 0; i < eff_ns[s]; ++i) {
                out_conf[s][i] = want_conf ? draft_conf_from_blocks(h_conf_vals_ + static_cast<size_t>(row_offs[s] + i) * static_cast<size_t>(n_blocks),
                                                                    n_blocks)
                                           : 1.0f;
            }
        }
    }

    for (int s = 0; s < num_streams; ++s) {
        out_draft_tokens[s].resize(static_cast<size_t>(eff_ns[s]));
        for (int i = 0; i < eff_ns[s]; ++i) {
            out_draft_tokens[s][i] = h_draft_ids_stage_[s * 8 + i + 1];
        }
    }
    return true;
}

bool DSparkDrafter::draft_block_pair(DSparkSeqState& dseqA,
                                     int32_t anchorA,
                                     int pos_startA,
                                     std::vector<int32_t>& out_draft_tokensA,
                                     int nsA,
                                     DSparkSeqState& dseqB,
                                     int32_t anchorB,
                                     int pos_startB,
                                     std::vector<int32_t>& out_draft_tokensB,
                                     int nsB,
                                     std::string* err) {
    DSparkSeqState* dseqs[2] = {&dseqA, &dseqB};
    const int32_t anchors[2] = {anchorA, anchorB};
    const int pos_starts[2] = {pos_startA, pos_startB};
    const int ns_arr[2] = {nsA, nsB};
    std::vector<int32_t> outs[2];
    if (!draft_block_multi(dseqs, anchors, pos_starts, outs, ns_arr, 2, err)) return false;
    out_draft_tokensA = std::move(outs[0]);
    out_draft_tokensB = std::move(outs[1]);
    return true;
}

namespace {
std::atomic<uint64_t> g_spec_mode_switches{0};
std::atomic<uint64_t> g_spec_round_shapes{0};
// Distinct round shapes of the process: stream count and draft count of each stream (7^4 x 3 keys at most).
void note_round_shape(int n, const int* ns) {
    static std::mutex mu;
    static std::unordered_set<uint32_t> seen;
    uint32_t key = static_cast<uint32_t>(n);
    for (int s = 0; s < n; ++s) key |= static_cast<uint32_t>(ns[s] & 7) << (4 + 3 * s);
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(key).second) g_spec_round_shapes.fetch_add(1, std::memory_order_relaxed);
}
}  // namespace

DSparkSpecCounters dspark_spec_counters() {
    DSparkSpecCounters c;
    c.mode_switches = g_spec_mode_switches.load(std::memory_order_relaxed);
    c.round_shapes = g_spec_round_shapes.load(std::memory_order_relaxed);
    c.small_deep2 = g_small_deep2.load(std::memory_order_relaxed);
    c.small_deep3 = g_small_deep3.load(std::memory_order_relaxed);
    c.small_switches = g_small_switches.load(std::memory_order_relaxed);
    c.conf_flags = g_conf_flags.load(std::memory_order_relaxed);
    c.conf_steps = g_conf_steps.load(std::memory_order_relaxed);
    c.conf_cut = g_conf_cut.load(std::memory_order_relaxed);
    c.conf_fused_streams = g_conf_fused_streams.load(std::memory_order_relaxed);
    c.conf_fused_cut = g_conf_fused_cut.load(std::memory_order_relaxed);
    return c;
}

bool DSparkDrafter::speculative_step_multi(ModelRunner& runner,
                                           SpeculativeStreamItem* items,
                                           int num_streams,
                                           std::string* err) {
    if (num_streams <= 0 || num_streams > 4) {
        if (err) *err = "DSparkDrafter::speculative_step_multi requires 1 <= num_streams <= 4";
        return false;
    }
    if (num_streams == 1) {
        return speculative_step(runner, *items[0].seq, *items[0].dseq, items[0].anchor,
                                items[0].sp, *items[0].out_emitted, items[0].stats, err);
    }

    DSparkSeqState* dseqs[4] = {};
    int32_t anchors[4] = {};
    int pos0s[4] = {};
    int ns_arr[4] = {};
    bool all_greedy = true;
    // Drafts per stream in the fused path: kDefaultMultiNs[width], or INK4060_MULTI_NS=1..depth in force
    // (3 by default; INK4060_SPEC_DEPTH=4..7 for this drafter and this runner).
    static const int s_ns_env = [] {
        const char* e = std::getenv("INK4060_MULTI_NS");
        return e ? std::atoi(e) : 0;
    }();
    const int depth = std::min(multi_drafts_, runner.multi_drafts_per_stream());
    const int ns_req = spec_fixed_override_ >= 0 ? spec_fixed_override_ : s_ns_env;
    const int fixed_ns = spec_fixed_ns(ns_req, depth);
    static constexpr int kDefaultMultiNs[5] = {3, 3, 3, 3, 3};
    const int base_ns = fixed_ns ? fixed_ns : kDefaultMultiNs[num_streams];

    for (int s = 0; s < num_streams; ++s) {
        dseqs[s] = items[s].dseq;
        anchors[s] = items[s].anchor;
        pos0s[s] = items[s].seq->num_tokens;
        ns_arr[s] = base_ns;  // drafts per stream -> base_ns + 1 verify rows per stream
        if (items[s].sp.temperature > 0.0f) all_greedy = false;
    }

    // Greedy only, for streams with a token history (server): per-stream draft length from recent acceptance,
    // and prompt-lookup (n-gram) drafts. Callers without a history (CLI bench) keep 3 DSpark drafts per stream.
    // Every drafted token is still checked by the target verify, so the output stays greedy.
    static const bool s_adapt_rows = env_switch_on("INK4060_ADAPT_ROWS");
    static const bool s_ngram = env_switch_on("INK4060_NGRAM");
    int32_t ng_toks[4][3] = {};
    int ng_k[4] = {};
    bool use_ng[4] = {};
    if (all_greedy) {
        for (int s = 0; s < num_streams; ++s) {
            DSparkSeqState& d = *dseqs[s];
            const float p_ds = d.ds_acc_num / std::max(1e-3f, d.ds_acc_den);
            const float p_ng = d.ng_acc_num / std::max(1e-3f, d.ng_acc_den);
            const std::vector<int32_t>* h = items[s].history;
            if (s_ngram && h && !h->empty() && h->back() == anchors[s]) {
                ng_k[s] = ngram_propose(*h, 3, ng_toks[s]);
            }
            use_ng[s] = ng_k[s] > 0 && p_ng >= 0.40f && p_ng >= p_ds - 0.10f;
            if (s_adapt_rows && h) {  // only callers that pass a history (the server) opt in
                const int target = multi_ns_for_p(use_ng[s] ? std::max(p_ng, p_ds) : p_ds);
                d.multi_ns = use_ng[s] ? std::max(target, ng_k[s]) : target;
            } else {
                d.multi_ns = base_ns;
            }
            ns_arr[s] = std::clamp(d.multi_ns, 1, base_ns);
        }
    }

    // INK4060_SPEC_DEPTH=4..7, greedy streams, no INK4060_MULTI_NS of 1..3: the draft count of each stream comes
    // from the row allocator (expected tokens for each ms of the model round time; engine/draft_policy.hpp).
    // INK4060_SPEC_ALLOC=0 or INK4060_MULTI_NS=4..7: the same count for every stream (the depth or the fixed
    // count), cut to the row class. INK4060_SPEC_CLASS=free: the total row count can leave the row class of the
    // n x 4 row round of today (other output bits, see ModelRunner::fused_row_class).
    // INK4060_SPEC_COST: time model (spec_round_cfg). The verify still checks every drafted token.
    const bool spec_round = spec_round_on(depth, all_greedy, fixed_ns);
    // INK4060_SPEC_LOOKUP=1 (off by default), greedy streams with a token history (server): prompt-lookup drafts
    // with the longest match (lookup_propose; INK4060_SPEC_LOOKUP_MIN = shortest match, default 16 tokens). A
    // stream uses them in a round when its lookup estimate gives more expected tokens than its DSpark estimate;
    // the source that the round did not use is scored against the tokens of the round (shadow_accepted), so both
    // estimates follow the text without test rounds. The verify still checks every drafted token.
    static const bool s_lookup = env_switch_on("INK4060_SPEC_LOOKUP");
    static const int s_lookup_min = parse_lookup_min(std::getenv("INK4060_SPEC_LOOKUP_MIN"));
    int32_t lk_toks[4][kSpecMaxDrafts] = {};
    int lk_k[4] = {};
    bool use_lk[4] = {};
    const bool lookup_round = lookup_round_on(s_lookup, all_greedy);
    if (lookup_round) {
        for (int s = 0; s < num_streams; ++s) {
            lk_k[s] = lookup_round_propose(items[s].history, anchors[s], small_cfg_.mode != 0 ? std::max(depth, stream_cap_) : depth,
                                           lk_toks[s], s_lookup_min);
            use_ng[s] = false;   // one prompt-lookup source for each round
        }
    }
    if (spec_round) {
        static const SpecRoundCfg s_spec_cfg =
            spec_round_cfg(std::getenv("INK4060_SPEC_ALLOC"), std::getenv("INK4060_SPEC_CLASS"),
                           std::getenv("INK4060_SPEC_COST"), ModelRunner::moe_tc_min_rows_in_force(),
                           std::getenv("INK4060_SPEC_SHAPES"), std::getenv("INK4060_SPEC_FAIR"));
        const SpecRoundCfg rc = spec_round_cfg_in_force(s_spec_cfg, depth, fixed_ns, spec_alloc_override_);
        if (rc.alloc && rc.bounded) {
            // Bounded depth rule: 3 drafts or `depth` drafts for every stream (draft_policy.hpp, SpecFair).
            float tok3[4] = {}, tok_d[4] = {};
            int ev_rounds[4] = {};
            for (int s = 0; s < num_streams; ++s) {
                const DSparkSeqState& d = *dseqs[s];
                spec_bounded_tokens(d.pos_acc, d.lk_acc, lk_k[s], rc.depth, &tok3[s], &tok_d[s]);
                ev_rounds[s] = d.pos_acc.rounds;
            }
            const uint64_t switches0 = spec_mode_.switches;
            spec_plan_bounded(rc, num_streams, tok3, tok_d, ev_rounds, pos0s, &spec_mode_, ns_arr);
            g_spec_mode_switches.fetch_add(spec_mode_.switches - switches0, std::memory_order_relaxed);
        } else {
            const PosAcceptEst* est[4] = {};
            for (int s = 0; s < num_streams; ++s) {
                est[s] = &dseqs[s]->pos_acc;
                ns_arr[s] = dseqs[s]->spec_ns;
            }
            spec_plan_round(rc, num_streams, est, pos0s, ns_arr);
        }
        for (int s = 0; s < num_streams; ++s) dseqs[s]->spec_ns = ns_arr[s];
        if (!(rc.alloc && rc.bounded)) {
            spec_mode_.deep = false;
            spec_mode_.streak = 0;
        }
    } else {
        // a round with a sampling stream or with 1..3 fixed drafts: the next greedy round starts from the start rule
        spec_mode_.deep = false;
        spec_mode_.streak = 0;
    }
    // INK4060_SPEC_SMALL (off by default), greedy rounds of 2 and 3 streams outside the depth rules above: the
    // round of today or the deep shape inside the 16-row budget (spec_small_plan). The verify still checks every
    // drafted token.
    if (all_greedy && !spec_round && fixed_ns == 0 && !s_adapt_rows && !s_ngram) {
        small_round_plan(dseqs, pos0s, num_streams, ns_arr, runner.multi_rows_per_stream() - 1);
    }
    const auto small_t0 = std::chrono::steady_clock::now();
    if (lookup_round) {
        for (int s = 0; s < num_streams; ++s) {
            use_lk[s] = lookup_use(dseqs[s]->lk_acc, dseqs[s]->pos_acc, lk_k[s], ns_arr[s]);
        }
    }
    note_round_shape(num_streams, ns_arr);

    RoundProfiler::Clock::time_point prof_round0{}, prof_t{};
    if (rprof_) {
        rprof_->begin_round(num_streams);
        prof_round0 = prof_t = RoundProfiler::Clock::now();
    }
    std::vector<int32_t> drafts[4];
    std::vector<std::vector<float>> probs[4];
    // INK4060_DRAFT_CONF_RULE bit 1, greedy rounds of 2 and 3 streams with the draft counts of the rules above (no
    // fixed count, no lookup source): the verify gets, for each stream, the first drafts that pay for their rows
    // (conf_trim_round). A measurement phase "o" or "r" keeps all drafts; a phase "c" uses the rule.
    float conf[4][kSpecMaxDrafts] = {};
    const bool conf_ready = (conf_cfg_.flags & 2) != 0 && all_greedy && (num_streams == 2 || num_streams == 3) && !spec_round &&
                            fixed_ns == 0 && !s_adapt_rows && !s_ngram && !lookup_round;
    const bool conf_trim = conf_ready && (small_override_ < 0 || small_override_ == 3);
    const bool conf_read = conf_trim || (conf_ready && spec_trace_ != nullptr);
    if (all_greedy) {
        if (!draft_block_multi(dseqs, anchors, pos0s, drafts, ns_arr, num_streams, err, conf_read ? conf : nullptr)) {
            return false;
        }
        if (conf_read) {
            int keep[4] = {};
            float ctx_sum = 0.0f;
            for (int s = 0; s < num_streams; ++s) {
                keep[s] = ns_arr[s];
                ctx_sum += 1e-3f * static_cast<float>(pos0s[s]);
            }
            if (conf_trim) conf_trim_round(conf_cfg_, small_cfg_.cost, num_streams, ns_arr, conf, ctx_sum, keep);
            for (int s = 0; s < num_streams; ++s) {
                keep[s] = std::clamp(keep[s], 1, ns_arr[s]);
                if (spec_trace_) {
                    std::string line = "B " + std::to_string(num_streams) + " " + std::to_string(s) + " " + std::to_string(pos0s[s]) + " " +
                                       std::to_string(ns_arr[s]);
                    char buf[32];
                    for (int i = 0; i < ns_arr[s]; ++i) {
                        std::snprintf(buf, sizeof(buf), " %.4f", conf[s][i]);
                        line += buf;
                    }
                    std::fprintf(spec_trace_, "%s %d\n", line.c_str(), keep[s]);
                }
                if (conf_trim) {
                    g_conf_fused_streams.fetch_add(1, std::memory_order_relaxed);
                    g_conf_fused_cut.fetch_add(static_cast<uint64_t>(ns_arr[s] - keep[s]), std::memory_order_relaxed);
                    ns_arr[s] = keep[s];
                }
            }
            if (conf_trim) note_round_shape(num_streams, ns_arr);
        }
    } else {
        for (int s = 0; s < num_streams; ++s) {
            if (!draft_block(*dseqs[s], anchors[s], pos0s[s], items[s].sp, drafts[s],
                             (items[s].sp.temperature > 0.0f) ? &probs[s] : nullptr, err, ns_arr[s])) {
                return false;
            }
        }
    }
    if (rprof_) {
        rprof_->add_host(RoundProfiler::DraftWall, RoundProfiler::ms_since(prof_t));
        prof_t = RoundProfiler::Clock::now();
    }

    int32_t verify_toks[4][kMaxMultiRowsPerStream] = {};
    int acc_kvs[4] = {};
    ModelRunner::VerifyStreamSlice vslices[4] = {};
    for (int s = 0; s < num_streams; ++s) {
        verify_toks[s][0] = anchors[s];
        for (int i = 0; i < ns_arr[s]; ++i) verify_toks[s][i + 1] = drafts[s][i];
        // Prompt-lookup tokens replace the first DSpark drafts of this stream (the rest stay DSpark drafts).
        if (use_ng[s]) draft_overlay(ng_toks[s], ng_k[s], ns_arr[s], verify_toks[s] + 1);
        if (use_lk[s]) draft_overlay(lk_toks[s], lk_k[s], ns_arr[s], verify_toks[s] + 1);
        vslices[s].seq = items[s].seq;
        vslices[s].tokens = verify_toks[s];
        vslices[s].count = ns_arr[s] + 1;
        vslices[s].sp = items[s].sp;
        vslices[s].draft_probs = (items[s].sp.temperature > 0.0f) ? &probs[s] : nullptr;
        vslices[s].out_accepted_kv_count = &acc_kvs[s];
        vslices[s].out_emitted_tokens = items[s].out_emitted;
    }

    if (!runner.verify_block_multi(vslices, num_streams, err)) {
        return false;
    }
    if (rprof_) {
        rprof_->add_host(RoundProfiler::VerifyWall, RoundProfiler::ms_since(prof_t));
        prof_t = RoundProfiler::Clock::now();
        rprof_->gpu_begin(RoundProfiler::IngestGpu, stream_);
    }

    const int C = mtp_.hidden_size;
    const int num_taps = static_cast<int>(mtp_.target_layer_ids.size());
    const __nv_bfloat16* taps_arr[4] = {};
    size_t tap_row_off = 0;
    for (int s = 0; s < num_streams; ++s) {
        taps_arr[s] = runner.d_tap_buf() + tap_row_off * num_taps * C;
        tap_row_off += static_cast<size_t>(ns_arr[s] + 1);
    }
    bool batched = false;
    if (!ingest_taps_multi(dseqs, taps_arr, pos0s, acc_kvs, num_streams, &batched, err)) return false;
    const double small_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - small_t0).count();
    for (int s = 0; s < num_streams; ++s) {
        const bool sync_after = (s + 1 < num_streams);
        if (!batched && !ingest_context_taps(*dseqs[s], taps_arr[s], pos0s[s], acc_kvs[s], true, err, sync_after)) {
            return false;
        }
        const int acc_drafts = std::max(0, acc_kvs[s] - 1);
        dseqs[s]->ema_accepted = 0.70f * dseqs[s]->ema_accepted + 0.30f * static_cast<float>(acc_drafts);
        if (all_greedy) {
            // Chain acceptance: accepted drafts plus one rejection when the chain stopped early.
            DSparkSeqState& d = *dseqs[s];
            constexpr float kDecay = 0.92f;
            const float rej = (acc_drafts < ns_arr[s]) ? 1.0f : 0.0f;
            if (use_ng[s]) {
                const int ng_used = std::min(ng_k[s], ns_arr[s]);
                const int ng_acc = std::min(acc_drafts, ng_used);
                d.ng_acc_num = kDecay * d.ng_acc_num + static_cast<float>(ng_acc);
                d.ng_acc_den = kDecay * d.ng_acc_den + static_cast<float>(ng_acc) + ((ng_acc < ng_used) ? 1.0f : 0.0f);
                if (items[s].stats) {
                    items[s].stats->ngram_drafted += static_cast<uint64_t>(ng_used);
                    items[s].stats->ngram_accepted += static_cast<uint64_t>(ng_acc);
                }
            } else {
                // The source that the round used has a direct result, the other one is scored as a shadow
                // (lookup_score_round). No depth round, no lookup round: no update of these estimates.
                const std::vector<int32_t>& em = *items[s].out_emitted;
                const LookupRoundScore lr =
                    lookup_score_round(use_lk[s], lk_toks[s], lk_k[s], drafts[s].data(), ns_arr[s], acc_drafts, em.data(),
                                       static_cast<int>(em.size()), spec_round || lookup_round || small_cfg_.mode != 0, &d.lk_acc,
                                       &d.pos_acc, kDecay);
                if (use_lk[s]) {
                    if (items[s].stats) {
                        items[s].stats->lookup_rounds += 1;
                        items[s].stats->lookup_drafted += static_cast<uint64_t>(lr.used);
                        items[s].stats->lookup_accepted += static_cast<uint64_t>(lr.accepted);
                    }
                } else {
                    d.ds_acc_num = kDecay * d.ds_acc_num + static_cast<float>(acc_drafts);
                    d.ds_acc_den = kDecay * d.ds_acc_den + static_cast<float>(acc_drafts) + rej;
                }
            }
        }
        if (all_greedy) small_round_note(*dseqs[s], num_streams, s, pos0s[s], ns_arr[s], acc_drafts, false, small_ms);
        if (items[s].stats) {
            items[s].stats->total_rounds += 1;
            items[s].stats->total_drafted += static_cast<uint64_t>(ns_arr[s]);
            items[s].stats->total_accepted_drafts += static_cast<uint64_t>(acc_drafts);
            items[s].stats->total_emitted += static_cast<uint64_t>(items[s].out_emitted->size());
            items[s].stats->hist.add(ns_arr[s], acc_drafts);
        }
    }
    if (rprof_) {
        rprof_->gpu_end(RoundProfiler::IngestGpu, stream_);
        rprof_->add_host(RoundProfiler::IngestWall, RoundProfiler::ms_since(prof_t));
        rprof_->add_host(RoundProfiler::RoundWall, RoundProfiler::ms_since(prof_round0));
        int acc_d[4] = {}, em[4] = {};
        for (int s = 0; s < num_streams; ++s) {
            acc_d[s] = std::max(0, acc_kvs[s] - 1);
            em[s] = static_cast<int>(items[s].out_emitted->size());
        }
        rprof_->end_round(acc_d, em);
    }
    return true;
}

bool DSparkDrafter::speculative_step_pair(ModelRunner& runner,
                                          SequenceKvState& seqA,
                                          DSparkSeqState& dseqA,
                                          int32_t anchorA,
                                          const SamplingParams& spA,
                                          std::vector<int32_t>& out_emittedA,
                                          DSparkStats* statsA,
                                          SequenceKvState& seqB,
                                          DSparkSeqState& dseqB,
                                          int32_t anchorB,
                                          const SamplingParams& spB,
                                          std::vector<int32_t>& out_emittedB,
                                          DSparkStats* statsB,
                                          std::string* err) {
    SpeculativeStreamItem items[2] = {
        {&seqA, &dseqA, anchorA, spA, &out_emittedA, statsA},
        {&seqB, &dseqB, anchorB, spB, &out_emittedB, statsB},
    };
    return speculative_step_multi(runner, items, 2, err);
}

}  // namespace ink4060
