#include "engine/model_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <unordered_set>


// 16-row joint verify MoE kernel choice, read once per process from INK4060_MOE16:
//   "m16" (default): grouped warp-per-n8-tile tensor-core kernels (NVFP4 and NF3; bit-identical to "prefill"),
//   "prefill": 64x64-tile tensor-core prefill kernels, "verify": grouped CUDA-core verify kernels.
enum class Moe16Mode { M16, Prefill, Verify };
static Moe16Mode moe16_mode() {
    static const Moe16Mode v = [] {
        const char* e = std::getenv("INK4060_MOE16");
        if (e && std::strcmp(e, "verify") == 0) return Moe16Mode::Verify;
        if (e && std::strcmp(e, "prefill") == 0) return Moe16Mode::Prefill;
        return Moe16Mode::M16;
    }();
    return v;
}
static bool moe16_use_verify() { return moe16_mode() == Moe16Mode::Verify; }
// Smallest row count (2..16) that uses the "m16" MoE kernels in multi-row verify; INK4060_MOE_M16_MIN_ROWS.
static int moe_m16_min_rows() {
    static const int v = [] {
        const char* e = std::getenv("INK4060_MOE_M16_MIN_ROWS");
        const int r = e ? std::atoi(e) : 16;
        return (r >= 2 && r <= 16) ? r : 16;
    }();
    return v;
}
// INK4060_SINGLE_GRAPH=0 (diagnostic): run single-stream decode and verify eagerly; multi-stream graphs unchanged.
static bool single_graph_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("INK4060_SINGLE_GRAPH");
        return !(e && e[0] == '0');
    }();
    return v;
}
static bool moe_use_m16(int rows) { return moe16_mode() == Moe16Mode::M16 && rows >= moe_m16_min_rows(); }

namespace ink4060 {

using namespace ink4060::ops;

namespace {

inline size_t align_up_256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}


// --round-profile helpers (no-ops when the profiler pointer is null)
void prof_launch_begin(RoundProfiler* p, RoundProfiler::Clock::time_point t0, DeviceStreamHandle stream) {
    if (!p) return;
    p->add_host(RoundProfiler::VerifyPrep, RoundProfiler::ms_since(t0));
    p->gpu_begin(RoundProfiler::VerifyGpu, stream);
}

// Adds VerifyWait (launch end -> sync return) when armed, and VerifyPost (sync return -> scope exit).
struct ProfPostTimer {
    RoundProfiler* p = nullptr;
    RoundProfiler::Clock::time_point t_sync{};
    bool armed = false;
    void arm(RoundProfiler::Clock::time_point t_launch_end) {
        if (!p) return;
        t_sync = RoundProfiler::Clock::now();
        p->add_host(RoundProfiler::VerifyWait,
                    std::chrono::duration<double, std::milli>(t_sync - t_launch_end).count());
        armed = true;
    }
    ~ProfPostTimer() {
        if (p && armed) p->add_host(RoundProfiler::VerifyPost, RoundProfiler::ms_since(t_sync));
    }
};

}  // namespace

ModelRunner::~ModelRunner() { shutdown(); }

void ModelRunner::shutdown() {
    if (d_moe_trace_) {
        ops::free_device(d_moe_trace_);
        d_moe_trace_ = nullptr;
    }
    decode_graphs_.clear();
    verify_graphs_.clear();
    verify_multi_graphs_.clear();
    if (stream_) {
        (void)l2_ctrl_.apply(stream_, nullptr, 0, false, nullptr);
    }
    free_scratch();
    weights_ = nullptr;
    kv_pool_ = nullptr;
    prefix_cache_ = nullptr;
    cuda_backend_.reset();
    stream_ = nullptr;
    layers_.clear();
    t_attn_queries_.clear();
    t_mlp_queries_.clear();
}

void ModelRunner::free_scratch() {
    if (cuda_backend_) {
        cuda_backend_->free_vram(scratch_slab_);
        cuda_backend_->free_pinned_ram(h_embed_stage_);
        cuda_backend_->free_pinned_ram(h_meta_stage_);
        cuda_backend_->free_pinned_ram(h_top1_id_stage_);
        cuda_backend_->free_pinned_ram(h_verify_top1_ids_);
        cuda_backend_->free_pinned_ram(h_block_table_stage_);
    }
    scratch_slab_ = nullptr;
    scratch_bytes_ = 0;
    h_embed_stage_ = nullptr;
    h_meta_stage_ = nullptr;
    h_top1_id_stage_ = nullptr;
    h_verify_top1_ids_ = nullptr;
    h_block_table_stage_ = nullptr;
    d_tap_buf_ = nullptr;
    d_swa_backup_ = nullptr;
    d_verify_sconv_x_ = nullptr;
    for (int i = 0; i < 4; ++i) {
        d_swa_backup_multi_[i] = nullptr;
        d_verify_sconv_x_multi_[i] = nullptr;
    }
    for (int i = 0; i < kMaxPlainMultiStreams; ++i) {
        d_block_table_multi_[i] = nullptr;
        d_step_meta_multi_[i] = nullptr;
    }
    d_verify_logits_ = nullptr;
    d_verify_top1_val_ = nullptr;
    d_verify_top1_id_ = nullptr;
}

bool ModelRunner::bind_weights(std::string* err) {
    auto req = [&](const std::string& name) -> const LoadedTensor* {
        const LoadedTensor* t = weights_->find(name);
        if (!t && err) *err = "Missing required tensor in .ik4060: " + name;
        return t;
    };

    t_embed_ = req("model.llm.embed.weight");
    t_embed_norm_ = req("model.llm.embed_norm.weight");
    t_output_query_ = req("model.llm.attn_res.output_query");
    t_cross_pass_q_ = req("model.llm.middle_cycle_cross_pass_queries");
    t_cross_pass_kv_q_ = req("model.llm.middle_cycle_cross_pass_kv_queries");
    t_final_norm_ = req("model.llm.norm.weight");
    t_unembed_ = req("model.llm.unembed.weight");
    if (!t_embed_ || !t_embed_norm_ || !t_output_query_ || !t_cross_pass_q_ ||
        !t_cross_pass_kv_q_ || !t_final_norm_ || !t_unembed_) {
        return false;
    }

    if (t_embed_->meta.qtype != QuantType::BF16 ||
        !(t_embed_->meta.flags & TENSOR_FLAG_HOST_PINNED)) {
        if (err) *err = "model.llm.embed.weight must be HOST_PINNED BF16";
        return false;
    }

    const int n_layers = cfg_.num_hidden_layers;
    t_attn_queries_.assign(n_layers - 1, nullptr);
    for (int i = 0; i < n_layers - 1; ++i) {
        t_attn_queries_[i] = req("model.llm.attn_res.attn_queries." + std::to_string(i));
        if (!t_attn_queries_[i]) return false;
    }
    t_mlp_queries_.assign(n_layers, nullptr);
    for (int i = 0; i < n_layers; ++i) {
        t_mlp_queries_[i] = req("model.llm.attn_res.mlp_queries." + std::to_string(i));
        if (!t_mlp_queries_[i]) return false;
    }

    std::unordered_set<int> local_set(cfg_.local_layer_ids.begin(), cfg_.local_layer_ids.end());
    layers_.assign(n_layers, LayerWeights{});

    for (int L = 0; L < n_layers; ++L) {
        LayerWeights& lw = layers_[L];
        const std::string p = "model.llm.layers." + std::to_string(L);
        const bool is_global = (local_set.find(L) == local_set.end());
        const bool is_core = (L >= cfg_.loop.core_start && L < cfg_.loop.core_end);

        lw.wq_du = req(p + ".attn.wq_du.weight");
        lw.wk_dv = req(p + ".attn.wk_dv.weight");
        lw.wv_dv = req(p + ".attn.wv_dv.weight");
        lw.wo_ud = req(p + ".attn.wo_ud.weight");
        lw.gate_attn = req(p + ".attn.gate_attn.weight");
        lw.wr_du = req(p + ".attn.wr_du.weight");
        lw.attn_sink_proj = req(p + ".attn.attn_sink_proj.weight");
        lw.q_l2_clip_scale = req(p + ".attn.q_l2_clip.scale");
        lw.rel_l2_clip_scale = req(p + ".attn.rel_l2_clip.scale");
        lw.rel_logits_proj = req(p + ".attn.rel_logits_proj.proj");
        lw.attn_sconv_w = req(p + ".attn_sconv.weight");
        lw.mlp_sconv_w = req(p + ".mlp_sconv.weight");
        lw.mlp_norm = req(p + ".mlp_norm.weight");
        lw.moe_gate_w = req(p + ".mlp.gate.weight");
        lw.moe_gate_b = req(p + ".mlp.gate.bias");
        lw.moe_w13 = req(p + ".mlp.experts.w13");
        lw.moe_w2 = req(p + ".mlp.experts.w2");

        if (!lw.wq_du || !lw.wk_dv || !lw.wv_dv || !lw.wo_ud || !lw.gate_attn || !lw.wr_du ||
            !lw.attn_sink_proj || !lw.q_l2_clip_scale || !lw.rel_l2_clip_scale || !lw.rel_logits_proj ||
            !lw.attn_sconv_w || !lw.mlp_sconv_w || !lw.mlp_norm || !lw.moe_gate_w || !lw.moe_gate_b ||
            !lw.moe_w13 || !lw.moe_w2) {
            return false;
        }

        if (is_global) {
            lw.q_input_norm = req(p + ".q_input_norm.weight");
            lw.k_input_norm = req(p + ".k_input_norm.weight");
            lw.v_input_norm = req(p + ".v_input_norm.weight");
            lw.k_sconv_w = req(p + ".attn.k_sconv.static_w");
            lw.k_sconv_proj = req(p + ".attn.k_sconv.weight_proj");
            lw.v_sconv_w = req(p + ".attn.v_sconv.static_w");
            lw.v_sconv_proj = req(p + ".attn.v_sconv.weight_proj");
            if (!lw.q_input_norm || !lw.k_input_norm || !lw.v_input_norm ||
                !lw.k_sconv_w || !lw.k_sconv_proj || !lw.v_sconv_w || !lw.v_sconv_proj) {
                return false;
            }
        } else {
            lw.attn_norm = req(p + ".attn_norm.weight");
            lw.k_sconv_w = req(p + ".attn.k_sconv.weight");
            lw.v_sconv_w = req(p + ".attn.v_sconv.weight");
            if (!lw.attn_norm || !lw.k_sconv_w || !lw.v_sconv_w) {
                return false;
            }
        }

        if (is_core) {
            lw.has_controllers = true;
            auto bind_ctrl = [&](const char* role, ControllerWeights& cw) -> bool {
                const std::string cp = p + ".controllers." + role;
                cw.down = req(cp + ".down_weight");
                cw.forget = req(cp + ".forget_weight");
                cw.gain = req(cp + ".gain_weight");
                return cw.down && cw.forget && cw.gain;
            };
            if (!bind_ctrl("attn", lw.ctrl_attn) || !bind_ctrl("k", lw.ctrl_k) ||
                !bind_ctrl("v", lw.ctrl_v) || !bind_ctrl("mlp", lw.ctrl_mlp)) {
                return false;
            }
        }
    }
    return true;
}

bool ModelRunner::alloc_scratch(std::string* err) {
    const size_t B = static_cast<size_t>(std::max(1, rcfg_.max_prefill_chunk));
    const size_t C = static_cast<size_t>(cfg_.hidden_size);
    const size_t Q = static_cast<size_t>(cfg_.q_width());
    const size_t KV = static_cast<size_t>(cfg_.kv_width());
    const size_t H = static_cast<size_t>(cfg_.num_attention_heads);
    const size_t KVH = static_cast<size_t>(cfg_.num_key_value_heads);
    const size_t DREL = static_cast<size_t>(cfg_.d_rel);
    const size_t REXT = static_cast<size_t>(cfg_.rel_extent);
    const size_t E = static_cast<size_t>(cfg_.n_routed_experts);
    const size_t KTOP = static_cast<size_t>(cfg_.num_experts_per_tok);
    const size_t M = static_cast<size_t>(cfg_.intermediate_size);
    const size_t CORE = static_cast<size_t>(cfg_.loop.core_end - cfg_.loop.core_start);
    (void)CORE;
    const size_t RANK = static_cast<size_t>(cfg_.loop.gate_rank);
    const size_t VOCAB = static_cast<size_t>(cfg_.unpadded_vocab_size);
    const size_t MAX_ITEMS = std::min(B * KTOP, (B * KTOP + 31) / 32 + E);
    const int n_phys_blocks = std::max(4, std::min(8, cfg_.num_hidden_layers / std::max(1, cfg_.n_layers_per_attn_res_block)));
    max_blocks_ = (rcfg_.max_seq_len + kKvBlockTokens - 1) / kKvBlockTokens;

    size_t off = 0;
    auto plan_at = [](size_t& cursor, size_t bytes) -> size_t {
        const size_t cur = cursor;
        cursor += align_up_256(bytes);
        return cur;
    };
    auto plan = [&](size_t bytes) -> size_t { return plan_at(off, bytes); };

    // 1. Persistent across visits within a chunk
    size_t o_blocks[8] = {};
    for (int i = 0; i < n_phys_blocks; ++i) o_blocks[i] = plan(B * C * sizeof(bf16_t));
    const size_t o_partial = plan(B * C * sizeof(bf16_t));
    const size_t o_resid = plan(B * C * sizeof(float));
    const size_t o_msg_b0 = plan(B * C * sizeof(bf16_t));
    const size_t o_msg_b1 = plan(B * C * sizeof(bf16_t));
    const size_t o_part_o = plan(16ULL * H * kAttnMaxSplits * 128 * sizeof(float));
    const size_t o_part_ml = plan(16ULL * H * kAttnMaxSplits * sizeof(DeviceFloat2));
    const size_t o_top1_val = plan(sizeof(float));
    const size_t o_top1_id = plan(sizeof(int32_t));
    const size_t o_meta = plan(static_cast<size_t>(kMaxPlainMultiStreams) * sizeof(DecodeStepMeta));
    const size_t o_blktab = plan(static_cast<size_t>(kMaxPlainMultiStreams) * static_cast<size_t>(max_blocks_) * sizeof(int32_t));

    // 2. Disjoint Phase Union: (d_uq, d_uk, d_uv) live across A1->A2; d_embed_in aliases d_uq.
    //    Sub-phase A1 (AttnRes + Controllers), Sub-phase A2 (Attention), Sub-phase B (MoE),
    //    and Post-Visit Logits (d_logits / d_verify_logits) have completely disjoint lifetimes
    //    and share the exact same VRAM footprint (~95 MiB at B=1024)!
    const size_t o_uq = plan(B * C * sizeof(bf16_t));
    const size_t o_embed_in = o_uq;
    const size_t o_uk = plan(B * C * sizeof(bf16_t));
    const size_t o_uv = plan(B * C * sizeof(bf16_t));
    const size_t after_ukv = off;

    // Sub-phase A1: AttnRes + on-the-fly single-role message + controller gate
    size_t cur_a1 = after_ukv;
    const size_t o_ar_out = plan_at(cur_a1, 3 * B * C * sizeof(float));
    const size_t o_msg_single = plan_at(cur_a1, B * C * sizeof(float));
    const size_t o_gated_tmp = plan_at(cur_a1, B * C * sizeof(float));
    const size_t o_zeta = plan_at(cur_a1, B * RANK * sizeof(bf16_t));
    const size_t o_ctrl_in = plan_at(cur_a1, B * 2 * C * sizeof(bf16_t));

    // Sub-phase A2: QKV + RelTab + SWA staging + Wo
    size_t cur_a2 = after_ukv;
    const size_t o_q_raw = plan_at(cur_a2, B * Q * sizeof(bf16_t));
    const size_t o_k_raw = plan_at(cur_a2, B * KV * sizeof(bf16_t));
    const size_t o_v_raw = plan_at(cur_a2, B * KV * sizeof(bf16_t));
    const size_t o_k_conv = plan_at(cur_a2, B * KV * sizeof(bf16_t));
    const size_t o_v_conv = plan_at(cur_a2, B * KV * sizeof(bf16_t));
    const size_t o_k_dyn = plan_at(cur_a2, B * KVH * 4 * sizeof(float));
    const size_t o_v_dyn = plan_at(cur_a2, B * KVH * 4 * sizeof(float));
    const size_t o_rel_raw = plan_at(cur_a2, B * H * DREL * sizeof(bf16_t));
    const size_t o_rel_tab = plan_at(cur_a2, B * H * REXT * sizeof(bf16_t));
    const size_t o_gate = plan_at(cur_a2, B * Q * sizeof(bf16_t));
    const size_t o_sink = plan_at(cur_a2, B * H * sizeof(bf16_t));
    const size_t o_attn_out = plan_at(cur_a2, B * Q * sizeof(bf16_t));
    const size_t o_proj_out = plan_at(cur_a2, B * C * sizeof(bf16_t));
    const size_t swa_head_bytes = kv_pool_ ? kv_pool_->layout().bytes_per_head_per_token() : 208ULL;
    const size_t o_swa_chunk = plan_at(cur_a2, B * KVH * swa_head_bytes);

    // Sub-phase B: MoE Router + Plan + W13/W2 + Combine
    size_t cur_b = after_ukv;
    const size_t o_scores = plan_at(cur_b, B * E * sizeof(float));
    const size_t o_pick = plan_at(cur_b, B * KTOP * sizeof(int32_t));
    const size_t o_wts = plan_at(cur_b, B * KTOP * sizeof(float));
    const size_t o_items = plan_at(cur_b, 3 * MAX_ITEMS * sizeof(int32_t));
    const size_t o_members = plan_at(cur_b, B * KTOP * sizeof(int32_t));
    const size_t o_item_cnt = plan_at(cur_b, sizeof(int32_t));
    const size_t o_moe_act = plan_at(cur_b, B * KTOP * M * sizeof(bf16_t));
    const size_t o_moe_w2 = plan_at(cur_b, B * KTOP * C * sizeof(bf16_t));
    const size_t o_moe_out = plan_at(cur_b, B * C * sizeof(bf16_t));

    // Sub-phase C (post-visit unembed logits): only used after all 48 visits complete!
    constexpr size_t kMaxVerifySingle = 8;
    constexpr size_t kMaxVerifyMulti = static_cast<size_t>(kMaxMultiRowsPerStream);
    constexpr size_t kMaxVerifyTotal = static_cast<size_t>(std::max(16, kMaxMultiVerifyRows));
    const size_t kVerifyLogitRows = rcfg_.enable_dspark ? kMaxVerifyTotal : static_cast<size_t>(kMaxPlainMultiStreams);
    size_t cur_c = after_ukv;
    const size_t o_logits = plan_at(cur_c, VOCAB * sizeof(float));
    const size_t o_vlogits = plan_at(cur_c, kVerifyLogitRows * VOCAB * sizeof(float));

    off = std::max(std::max(cur_a1, cur_a2), std::max(cur_b, cur_c));

    size_t o_taps = 0, o_swa_bak[4] = {}, o_vsconv[4] = {};
    const size_t o_vval = plan(kVerifyLogitRows * sizeof(float));
    const size_t o_vid = plan(kVerifyLogitRows * sizeof(int32_t));
    if (rcfg_.enable_dspark) {
        o_taps = plan(B * 4ULL * C * sizeof(bf16_t));
        for (int s = 0; s < 4; ++s) {
            const size_t kSwaRows = (s == 0) ? kMaxVerifySingle : kMaxVerifyMulti;
            o_swa_bak[s] = plan(static_cast<size_t>(cfg_.num_local_visits) * kSwaRows * KVH * swa_head_bytes);
            o_vsconv[s] = plan(static_cast<size_t>(cfg_.num_visits()) * kMaxVerifySingle * (2ULL * C + 2ULL * KV) * sizeof(bf16_t));
        }
    }

    scratch_bytes_ = off;
    scratch_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(scratch_bytes_));
    if (!scratch_slab_) {
        if (err) *err = "Failed allocating ModelRunner scratch VRAM (" + std::to_string(scratch_bytes_) + " bytes)";
        return false;
    }
    cuda_backend_->zero_vram(scratch_slab_, scratch_bytes_);

    auto ptr_at = [&](size_t o) -> void* { return scratch_slab_ + o; };
    d_embed_in_ = static_cast<bf16_t*>(ptr_at(o_embed_in));
    for (int i = 0; i < 8; ++i) d_blocks_[i] = (i < n_phys_blocks) ? static_cast<bf16_t*>(ptr_at(o_blocks[i])) : nullptr;
    d_partial_bf16_ = static_cast<bf16_t*>(ptr_at(o_partial));
    d_resid_fp32_ = static_cast<float*>(ptr_at(o_resid));
    d_msg_bank0_ = static_cast<bf16_t*>(ptr_at(o_msg_b0));
    d_msg_bank1_ = static_cast<bf16_t*>(ptr_at(o_msg_b1));
    d_ar_out_ = static_cast<float*>(ptr_at(o_ar_out));
    d_msg_single_ = static_cast<float*>(ptr_at(o_msg_single));
    d_gated_tmp_ = static_cast<float*>(ptr_at(o_gated_tmp));
    d_zeta_ = static_cast<bf16_t*>(ptr_at(o_zeta));
    d_ctrl_in_ = static_cast<bf16_t*>(ptr_at(o_ctrl_in));
    d_uq_ = static_cast<bf16_t*>(ptr_at(o_uq));
    d_uk_ = static_cast<bf16_t*>(ptr_at(o_uk));
    d_uv_ = static_cast<bf16_t*>(ptr_at(o_uv));
    d_q_raw_ = static_cast<bf16_t*>(ptr_at(o_q_raw));
    d_k_raw_ = static_cast<bf16_t*>(ptr_at(o_k_raw));
    d_v_raw_ = static_cast<bf16_t*>(ptr_at(o_v_raw));
    d_k_conv_ = static_cast<bf16_t*>(ptr_at(o_k_conv));
    d_v_conv_ = static_cast<bf16_t*>(ptr_at(o_v_conv));
    d_k_dyn_ = static_cast<float*>(ptr_at(o_k_dyn));
    d_v_dyn_ = static_cast<float*>(ptr_at(o_v_dyn));
    d_rel_raw_ = static_cast<bf16_t*>(ptr_at(o_rel_raw));
    d_rel_tab_ = static_cast<bf16_t*>(ptr_at(o_rel_tab));
    d_gate_buf_ = static_cast<bf16_t*>(ptr_at(o_gate));
    d_sink_buf_ = static_cast<bf16_t*>(ptr_at(o_sink));
    d_attn_out_ = static_cast<bf16_t*>(ptr_at(o_attn_out));
    d_proj_out_ = static_cast<bf16_t*>(ptr_at(o_proj_out));
    d_attn_part_o_ = static_cast<float*>(ptr_at(o_part_o));
    d_attn_part_ml_ = static_cast<DeviceFloat2*>(ptr_at(o_part_ml));
    d_router_scores_ = static_cast<float*>(ptr_at(o_scores));
    d_moe_pick_ = static_cast<int32_t*>(ptr_at(o_pick));
    d_moe_wts_ = static_cast<float*>(ptr_at(o_wts));
    d_moe_items_ = static_cast<int32_t*>(ptr_at(o_items));
    d_moe_members_ = static_cast<int32_t*>(ptr_at(o_members));
    d_moe_item_count_ = static_cast<int32_t*>(ptr_at(o_item_cnt));
    d_moe_act_ = static_cast<bf16_t*>(ptr_at(o_moe_act));
    d_moe_w2_ = static_cast<bf16_t*>(ptr_at(o_moe_w2));
    d_moe_out_ = static_cast<bf16_t*>(ptr_at(o_moe_out));
    d_logits_ = static_cast<float*>(ptr_at(o_logits));
    d_top1_val_ = static_cast<float*>(ptr_at(o_top1_val));
    d_top1_id_ = static_cast<int32_t*>(ptr_at(o_top1_id));
    d_step_meta_ = static_cast<DecodeStepMeta*>(ptr_at(o_meta));
    d_block_table_ = static_cast<int32_t*>(ptr_at(o_blktab));
    for (int s = 0; s < kMaxPlainMultiStreams; ++s) {
        d_step_meta_multi_[s] = d_step_meta_ + s;
        d_block_table_multi_[s] = d_block_table_ + static_cast<size_t>(s) * max_blocks_;
    }
    d_swa_chunk_kv_ = static_cast<uint8_t*>(ptr_at(o_swa_chunk));
    d_verify_logits_ = static_cast<float*>(ptr_at(o_vlogits));
    d_verify_top1_val_ = static_cast<float*>(ptr_at(o_vval));
    d_verify_top1_id_ = static_cast<int32_t*>(ptr_at(o_vid));
    if (rcfg_.enable_dspark) {
        d_tap_buf_ = static_cast<bf16_t*>(ptr_at(o_taps));
        for (int s = 0; s < 4; ++s) {
            d_swa_backup_multi_[s] = static_cast<uint8_t*>(ptr_at(o_swa_bak[s]));
            d_verify_sconv_x_multi_[s] = static_cast<bf16_t*>(ptr_at(o_vsconv[s]));
        }
        d_swa_backup_ = d_swa_backup_multi_[0];
        d_verify_sconv_x_ = d_verify_sconv_x_multi_[0];
    }

    h_embed_stage_ = static_cast<bf16_t*>(cuda_backend_->alloc_pinned_ram(B * C * sizeof(bf16_t)));
    h_meta_stage_ = static_cast<DecodeStepMeta*>(cuda_backend_->alloc_pinned_ram(static_cast<size_t>(kMaxPlainMultiStreams) * sizeof(DecodeStepMeta)));
    h_top1_id_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(sizeof(int32_t)));
    h_verify_top1_ids_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(kMaxVerifyTotal * sizeof(int32_t)));
    h_block_table_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(static_cast<size_t>(kMaxPlainMultiStreams) * static_cast<size_t>(max_blocks_) * sizeof(int32_t)));
    if (!h_embed_stage_ || !h_meta_stage_ || !h_top1_id_stage_ || !h_verify_top1_ids_ || !h_block_table_stage_) {
        free_scratch();
        if (err) *err = "Failed allocating host-pinned staging buffers";
        return false;
    }
    return true;
}

bool ModelRunner::init(const Ik4060ModelWeights& weights,
                       DynamicKvPool& kv_pool,
                       std::shared_ptr<MemoryBackend> cuda_backend,
                       const RunnerConfig& rcfg,
                       std::string* err) {
    shutdown();
    weights_ = &weights;
    kv_pool_ = &kv_pool;
    cuda_backend_ = std::move(cuda_backend);
    cfg_ = weights.config();
    rcfg_ = rcfg;
    rcfg_.use_cuda_graph = rcfg.use_cuda_graph && ops::supports_graph_capture();
    stream_ = cuda_backend_->compute_stream();

    if (!bind_weights(err)) return false;
    if (!alloc_scratch(err)) return false;

    const size_t n_slots = std::max<size_t>(1, kv_pool_->stats().max_local_slots);
    decode_graphs_.clear();
    decode_graphs_.reserve(n_slots);
    verify_graphs_.clear();
    verify_graphs_.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) {
        decode_graphs_.push_back(std::make_unique<DecodeCudaGraph>());
        for (int k = 2; k <= 8; ++k) {
            verify_graphs_[i][static_cast<size_t>(k)] = std::make_unique<DecodeCudaGraph>();
        }
    }
    verify_multi_graphs_.clear();

    if (!set_l2_pinning(rcfg_.use_l2_pinning, err)) return false;
    cuda_backend_->sync();
    return true;
}

void ModelRunner::set_cuda_graph(bool enabled) {
    rcfg_.use_cuda_graph = enabled && ops::supports_graph_capture();
    if (!enabled) {
        for (auto& g : decode_graphs_) {
            if (g) g->reset();
        }
        for (auto& arr : verify_graphs_) {
            for (auto& g : arr) {
                if (g) g->reset();
            }
        }
        for (auto& kv : verify_multi_graphs_) {
            if (kv.second) kv.second->reset();
        }
    }
}

bool ModelRunner::set_moe_trace(bool enabled, std::string* err) {
    if (!enabled) {
        if (d_moe_trace_) {
            ops::stream_sync(stream_);
            ops::free_device(d_moe_trace_);
        }
        d_moe_trace_ = nullptr;
        moe_trace_rows_ = 0;
        return true;
    }
    if (d_moe_trace_) return true;
    const size_t bytes = static_cast<size_t>(cfg_.num_visits()) * kMoeTraceMaxRows *
                         static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(int32_t);
    d_moe_trace_ = static_cast<int32_t*>(ops::alloc_device(bytes));
    if (!d_moe_trace_) {
        if (err) *err = "moe trace alloc failed";
        return false;
    }
    return true;
}

void ModelRunner::trace_moe_pick(int visit, int rows, DeviceStreamHandle stream) {
    if (rows > kMoeTraceMaxRows) return;
    const int ktop = cfg_.num_experts_per_tok;
    ops::memcpy_d2d_async(d_moe_trace_ + static_cast<size_t>(visit) * kMoeTraceMaxRows * ktop, d_moe_pick_,
                    static_cast<size_t>(rows) * ktop * sizeof(int32_t), stream);
    moe_trace_rows_ = rows;
}

bool ModelRunner::fetch_moe_trace(std::vector<int32_t>& out_ids, int& out_rows, int& out_top_k, std::string* err) {
    out_ids.clear();
    out_rows = moe_trace_rows_;
    out_top_k = cfg_.num_experts_per_tok;
    if (!d_moe_trace_ || out_rows <= 0) {
        if (err) *err = "MoE trace is not enabled or empty";
        return false;
    }
    const int nv = cfg_.num_visits();
    std::vector<int32_t> full(static_cast<size_t>(nv) * kMoeTraceMaxRows * out_top_k);
    if (!ops::memcpy_d2h_sync(full.data(), d_moe_trace_, full.size() * sizeof(int32_t), err)) {
        return false;
    }
    out_ids.resize(static_cast<size_t>(nv) * out_rows * out_top_k);
    for (int v = 0; v < nv; ++v) {
        std::copy_n(full.begin() + static_cast<size_t>(v) * kMoeTraceMaxRows * out_top_k,
                    static_cast<size_t>(out_rows) * out_top_k,
                    out_ids.begin() + static_cast<size_t>(v) * out_rows * out_top_k);
    }
    return true;
}

size_t ModelRunner::graph_num_nodes() const {
    for (const auto& g : decode_graphs_) {
        if (g && g->is_captured()) return g->num_nodes();
    }
    return 0;
}

size_t ModelRunner::verify_graph_num_nodes(int count) const {
    if (count < 2 || count > 8) return 0;
    for (const auto& arr : verify_graphs_) {
        const auto& g = arr[static_cast<size_t>(count)];
        if (g && g->is_captured()) return g->num_nodes();
    }
    return 0;
}

bool ModelRunner::ensure_seq_blocks(SequenceKvState& seq, int target_tokens) {
    if (prefix_cache_) return prefix_cache_->ensure_seq_capacity(seq, target_tokens);
    return seq.ensure_capacity(*kv_pool_, target_tokens);
}

bool ModelRunner::set_l2_pinning(bool enabled, std::string* err) {
    rcfg_.use_l2_pinning = enabled;
    if (!weights_ || !stream_) return true;
    return l2_ctrl_.apply(stream_, weights_->l2_persist_base(), weights_->l2_persist_bytes(), enabled, err);
}

void ModelRunner::launch_linear(const bf16_t* x,
                                const LoadedTensor* w,
                                bf16_t* out_bf16,
                                float* out_fp32,
                                int rows, int N, int K,
                                DeviceStreamHandle stream) const {
    if (w->meta.qtype == QuantType::Q6_G32) {
        const auto* lo4 = w->sub_ptr(0);
        const auto* hi2 = w->sub_ptr(1);
        const auto* sc = reinterpret_cast<const fp16_t*>(w->sub_ptr(2));
        if (rows >= 2 && rows <= 8) {
            launch_gemv_batch_q6_g32(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream);
        } else {
            launch_gemm_q6_g32_prefill(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream);
        }
    } else if (w->meta.qtype == QuantType::Q8_G32) {
        const auto* codes = reinterpret_cast<const int8_t*>(w->sub_ptr(0));
        const auto* sc = reinterpret_cast<const fp16_t*>(w->sub_ptr(1));
        if (rows >= 2 && rows <= 8) {
            launch_gemv_batch_q8_g32(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream);
        } else {
            launch_gemm_q8_g32_prefill(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream);
        }
    } else {
        const auto* wf = reinterpret_cast<const bf16_t*>(w->ptr);
        launch_gemm_bf16_prefill(x, wf, out_bf16, out_fp32, rows, N, K, stream);
    }
}

void ModelRunner::upload_block_table(const SequenceKvState& seq, DeviceStreamHandle stream) {
    const int n = static_cast<int>(seq.global_blocks.size());
    if (n <= 0) return;
    std::memcpy(h_block_table_stage_, seq.global_blocks.data(), static_cast<size_t>(n) * sizeof(int32_t));
    ops::memcpy_h2d_async(d_block_table_, h_block_table_stage_, static_cast<size_t>(n) * sizeof(int32_t), stream);
}

void ModelRunner::lookup_embed_to_device(const int32_t* tokens, int rows, DeviceStreamHandle stream) {
    const size_t C = static_cast<size_t>(cfg_.hidden_size);
    const size_t vocab_rows = static_cast<size_t>(t_embed_->meta.shape[0]);
    const auto* emb_table = reinterpret_cast<const bf16_t*>(t_embed_->ptr);
#if defined(INK4060_BACKEND_METAL)
    if (rows == 1) {
        ops::launch_embed_gather_bf16(emb_table, nullptr, tokens[0], d_embed_in_,
                                      1, static_cast<int>(C), static_cast<int>(vocab_rows), stream);
        return;
    }
#endif
    for (int r = 0; r < rows; ++r) {
        int32_t tid = tokens[r];
        if (tid < 0 || static_cast<size_t>(tid) >= vocab_rows) tid = 0;
        std::memcpy(h_embed_stage_ + static_cast<size_t>(r) * C,
                    emb_table + static_cast<size_t>(tid) * C,
                    C * sizeof(bf16_t));
    }
    ops::memcpy_h2d_async(d_embed_in_, h_embed_stage_,
                    static_cast<size_t>(rows) * C * sizeof(bf16_t), stream);
}

void ModelRunner::enqueue_48_visits(int rows,
                                    int pos0,
                                    bool use_decode_meta,
                                    bool compute_logits,
                                    bool collect_taps,
                                    bool verify_all_rows,
                                    ActiveLocalSlot* slot,
                                    DeviceStreamHandle stream,
                                    bool use_verify_meta,
                                    bool skip_embed_norm) {
    const int C = cfg_.hidden_size;
    ops::ScopedStepBatch step_batch(stream);
    const int Q = cfg_.q_width();
    const int KV = cfg_.kv_width();
    const int H = cfg_.num_attention_heads;
    const int KVH = cfg_.num_key_value_heads;
    const int DREL = cfg_.d_rel;
    const int REXT = cfg_.rel_extent;
    const int E = cfg_.n_routed_experts;
    const int KTOP = cfg_.num_experts_per_tok;
    const int M = cfg_.intermediate_size;
    const int CORE = cfg_.loop.core_end - cfg_.loop.core_start;
    (void)CORE;
    const int RANK = cfg_.loop.gate_rank;
    const int WIN = cfg_.sliding_window_size;
    const int VOCAB = cfg_.unpadded_vocab_size;
    const float EPS = cfg_.rms_norm_eps;

    auto* global_kv_slab = static_cast<uint8_t*>(kv_pool_->global_kv_slab());
    auto* host_kv_slab = static_cast<uint8_t*>(kv_pool_->host_global_kv_slab());
    const int32_t vram_blocks = static_cast<int32_t>(kv_pool_->vram_block_count());
    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();
    auto* swa_rings = static_cast<uint8_t*>(slot->swa_rings_vram);
    auto* conv_base = static_cast<float*>(slot->conv_state_vram);
    const size_t conv_stride = cfg_.conv_state_floats_per_visit();

    // 0. Embed RMSNorm -> blocks[0] (skipped when caller already normalized + injected multimodal image embeddings)
    if (!skip_embed_norm) {
        launch_rms_norm_bf16(d_embed_in_, nullptr,
                             reinterpret_cast<const bf16_t*>(t_embed_norm_->ptr),
                             d_blocks_[0], rows, C, EPS, stream);
    }

    // Inkling-2-Mini Loop AttnRes semantics (matches huggingface/transformers#51050 & llama.cpp#32694):
    // Every core pass resets `blocks` and `cur` back to the prelude output (`d_blocks_[core_start_blk]`),
    // while passing the previous pass's completed core blocks into `loop_messages`.
    // Thus physical layer L always belongs to block `L / block_size` (0..3 for 24 layers, 5 sources at output).
    const int block_sz = cfg_.n_layers_per_attn_res_block;
    const int core_start_blk = cfg_.loop.core_start / block_sz;
    const int core_blks = (cfg_.loop.core_end - cfg_.loop.core_start) / block_sz;
    const int max_phys_blocks = cfg_.num_hidden_layers / block_sz;

    // 1. All 48 visits
    const int num_visits = cfg_.num_visits();
    for (int v = 0; v < num_visits; ++v) {
        const VisitSpec& vs = cfg_.visits[v];
        const LayerWeights& lw = layers_[vs.physical_layer];
        const int blk_idx = vs.physical_layer / block_sz;
        const int pos_in_blk = vs.physical_layer % block_sz;

        // Snapshot previous pass's core blocks at start of core pass 1 and pass 2 (9 MiB BF16 vs 432 MiB FP32!)
        if (vs.uses_controller && vs.physical_layer == cfg_.loop.core_start) {
            const int b0 = core_start_blk + 1;
            const int b1 = (core_blks >= 2) ? (core_start_blk + 2) : b0;
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(bf16_t);
            ops::memcpy_d2d_async(d_msg_bank0_, d_blocks_[b0], bank_bytes, stream);
            ops::memcpy_d2d_async(d_msg_bank1_, d_blocks_[b1], bank_bytes, stream);
        }

        // Pre-attention Block AttnRes `ar`
        AttnResBlocks arb{};
        int n_blocks = 0;
        const void* part_ptr = nullptr;
        if (v == 0) {
            n_blocks = 0;
            part_ptr = d_blocks_[0];
        } else if (pos_in_blk == 0) {
            n_blocks = blk_idx;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_blocks_[blk_idx];
        } else {
            n_blocks = blk_idx + 1;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_partial_bf16_;
        }
        // DSpark tap capture: visits 5, 23, 41 tap the input partial block (exact match to vLLM loop.py)
        if (collect_taps && d_tap_buf_ && vs.drafter_tap_idx >= 0) {
            launch_dspark_scatter_tap(static_cast<const bf16_t*>(part_ptr), d_tap_buf_,
                                      rows, vs.drafter_tap_idx, 4, C, stream);
        }
        const float* attn_q = (vs.physical_layer == 0)
                                  ? nullptr
                                  : reinterpret_cast<const float*>(t_attn_queries_[vs.physical_layer - 1]->ptr);
        const int nq = vs.is_global ? 3 : 1;

        // Optional loop controllers (attn, k, v) + pre-attention RMSNorms
        const bf16_t* uq_ptr = d_uq_;
        const bf16_t* uk_ptr = d_uk_;
        const bf16_t* uv_ptr = d_uv_;
        const size_t rc = static_cast<size_t>(rows) * C;

#if defined(INK4060_BACKEND_METAL)
        if (!vs.uses_controller) {
            if (vs.is_global) {
                launch_attn_res_ar_norm(
                    arb, n_blocks, part_ptr, 1, attn_q,
                    reinterpret_cast<const bf16_t*>(lw.q_input_norm->ptr),
                    reinterpret_cast<const bf16_t*>(lw.k_input_norm->ptr),
                    reinterpret_cast<const bf16_t*>(lw.v_input_norm->ptr),
                    d_uq_, d_uk_, d_uv_, 3, rows, C, EPS, stream);
            } else {
                launch_attn_res_ar_norm(
                    arb, n_blocks, part_ptr, 1, attn_q,
                    reinterpret_cast<const bf16_t*>(lw.attn_norm->ptr), nullptr, nullptr,
                    d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
                uk_ptr = d_uq_;
                uv_ptr = d_uq_;
            }
        } else {
            launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            if (3 * rows <= rcfg_.max_prefill_chunk) {
                launch_loop_ctrl_qkv_norm(
                    d_msg_bank0_, d_msg_bank1_,
                    qm + static_cast<size_t>(2 * j) * C,
                    qkv + static_cast<size_t>(2 * j) * C,
                    qkv + static_cast<size_t>(2 * j + 1) * C,
                    hq_in, hk_in, hv_in,
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                    nq_w, nk_w, nv_w,
                    d_msg_single_, d_zeta_, d_gated_tmp_,
                    d_uq_, d_uk_, d_uv_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            } else {
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hq_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                                      nq_w, d_zeta_, d_gated_tmp_, d_uq_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hk_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                                      nk_w, d_zeta_, d_gated_tmp_, d_uk_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hv_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                                      nv_w, d_zeta_, d_gated_tmp_, d_uv_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            }
        }
#else
        launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);

        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            // Role 0 (attn/q) -> d_uq_
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hq_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream);

            // Role 1 (k) -> d_uk_
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hk_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream);

            // Role 2 (v) -> d_uv_
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hv_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream);
        } else if (vs.is_global) {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const bf16_t*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + rc,
                                 reinterpret_cast<const bf16_t*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc,
                                 reinterpret_cast<const bf16_t*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream);
        } else {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const bf16_t*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream);
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }
#endif

        // Attention projections
#if defined(INK4060_BACKEND_METAL)
        if (rows <= 12 &&
            lw.wq_du->meta.qtype == QuantType::Q6_G32 &&
            lw.wr_du->meta.qtype == QuantType::Q6_G32 &&
            lw.gate_attn->meta.qtype == QuantType::Q6_G32) {
            auto make_q6 = [](const LoadedTensor* t, bf16_t* out, int n) -> ops::FusedQ6Proj {
                return ops::FusedQ6Proj{t->sub_ptr(0), t->sub_ptr(1),
                                        reinterpret_cast<const fp16_t*>(t->sub_ptr(2)), out, n};
            };
            if (uk_ptr == uq_ptr && uv_ptr == uq_ptr &&
                lw.wk_dv->meta.qtype == QuantType::Q6_G32 &&
                lw.wv_dv->meta.qtype == QuantType::Q6_G32) {
                ops::FusedQ6Proj projs[5] = {
                    make_q6(lw.wq_du, d_q_raw_, Q),
                    make_q6(lw.wk_dv, d_k_raw_, KV),
                    make_q6(lw.wv_dv, d_v_raw_, KV),
                    make_q6(lw.wr_du, d_rel_raw_, H * DREL),
                    make_q6(lw.gate_attn, d_gate_buf_, Q),
                };
                launch_gemv_q6_fused_inproj(uq_ptr, projs, 5, rows, C, stream);
            } else {
                ops::FusedQ6Proj projs[3] = {
                    make_q6(lw.wq_du, d_q_raw_, Q),
                    make_q6(lw.wr_du, d_rel_raw_, H * DREL),
                    make_q6(lw.gate_attn, d_gate_buf_, Q),
                };
                launch_gemv_q6_fused_inproj(uq_ptr, projs, 3, rows, C, stream);
                launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
                launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
            }
        } else {
            launch_linear(uq_ptr, lw.wq_du, d_q_raw_, nullptr, rows, Q, C, stream);
            launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
            launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
            launch_linear(uq_ptr, lw.wr_du, d_rel_raw_, nullptr, rows, H * DREL, C, stream);
            launch_linear(uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, rows, Q, C, stream);
        }
#else
        launch_linear(uq_ptr, lw.wq_du, d_q_raw_, nullptr, rows, Q, C, stream);
        launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
        launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
        launch_linear(uq_ptr, lw.wr_du, d_rel_raw_, nullptr, rows, H * DREL, C, stream);
        launch_linear(uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, rows, Q, C, stream);
#endif
        launch_rowdot_bf16(uq_ptr, reinterpret_cast<const bf16_t*>(lw.attn_sink_proj->ptr),
                           d_sink_buf_, nullptr, rows, H, C, 0, stream);

        // Visit ShortConv state pointers
        float* v_conv = conv_base + static_cast<size_t>(v) * conv_stride;
        float* attn_conv_st = v_conv;
        float* mlp_conv_st = v_conv + 3 * C;
        float* k_conv_st = v_conv + 6 * C;
        float* v_conv_st = v_conv + 6 * C + 3 * KV;

        // If verifying a speculative block, record pre-conv inputs for bit-exact ShortConv rewind!
        constexpr size_t kMaxVerify = 8;
        bf16_t* v_saved_x =
            (verify_all_rows && d_verify_sconv_x_)
                ? (d_verify_sconv_x_ + static_cast<size_t>(v) * kMaxVerify * (2ULL * C + 2ULL * KV))
                : nullptr;
#if defined(INK4060_BACKEND_METAL)
        const bool fused_kv_sconv_write = use_decode_meta && (rows == 1) && !v_saved_x;
        bf16_t* k_save_ptr = v_saved_x ? (v_saved_x + 2ULL * kMaxVerify * C) : nullptr;
        bf16_t* v_save_ptr = v_saved_x ? (v_saved_x + 2ULL * kMaxVerify * C + kMaxVerify * KV) : nullptr;
        if (vs.is_global) {
            launch_rowdot_bf16(uk_ptr, reinterpret_cast<const bf16_t*>(lw.k_sconv_proj->ptr),
                               nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream);
            launch_rowdot_bf16(uv_ptr, reinterpret_cast<const bf16_t*>(lw.v_sconv_proj->ptr),
                               nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream);
            if (fused_kv_sconv_write) {
                launch_sconv_kv_write_decode1(
                    d_k_raw_, d_v_raw_, k_conv_st, v_conv_st,
                    reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                    reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                    d_k_dyn_, d_v_dyn_, global_kv_slab, d_block_table_, d_step_meta_,
                    pos0, /*is_global=*/1, vs.global_visit_idx, cfg_.num_global_visits, WIN,
                    KVH, cfg_.qk_l2_clip_threshold, EPS, stream, host_kv_slab, vram_blocks, kv_is_k4v4);
            } else {
                launch_sconv_batch_save(d_k_raw_, k_conv_st,
                                        reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                        d_k_dyn_, nullptr, nullptr, d_k_conv_, k_save_ptr, rows, KVH, KV, 0, stream);
                launch_sconv_batch_save(d_v_raw_, v_conv_st,
                                        reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                        d_v_dyn_, nullptr, nullptr, d_v_conv_, v_save_ptr, rows, KVH, KV, 0, stream);
            }
        } else {
            if (fused_kv_sconv_write) {
                launch_sconv_kv_write_decode1(
                    d_k_raw_, d_v_raw_, k_conv_st, v_conv_st,
                    reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                    reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                    nullptr, nullptr, swa_rings, nullptr, d_step_meta_,
                    pos0, /*is_global=*/0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                    KVH, cfg_.qk_l2_clip_threshold, EPS, stream, nullptr, 0, kv_is_k4v4);
            } else {
                launch_sconv_batch_save(d_k_raw_, k_conv_st,
                                        reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                        nullptr, nullptr, nullptr, d_k_conv_, k_save_ptr, rows, KVH, KV, 0, stream);
                launch_sconv_batch_save(d_v_raw_, v_conv_st,
                                        reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                        nullptr, nullptr, nullptr, d_v_conv_, v_save_ptr, rows, KVH, KV, 0, stream);
            }
        }
#else
        constexpr bool fused_kv_sconv_write = false;
        if (v_saved_x) {
            ops::memcpy_d2d_async(v_saved_x + 2ULL * kMaxVerify * C, d_k_raw_,
                            static_cast<size_t>(rows) * KV * sizeof(bf16_t), stream);
            ops::memcpy_d2d_async(v_saved_x + 2ULL * kMaxVerify * C + kMaxVerify * KV, d_v_raw_,
                            static_cast<size_t>(rows) * KV * sizeof(bf16_t), stream);
        }

        // K/V ShortConv (dynamic on global, static on local)
        if (vs.is_global) {
            launch_rowdot_bf16(uk_ptr, reinterpret_cast<const bf16_t*>(lw.k_sconv_proj->ptr),
                               nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream);
            launch_rowdot_bf16(uv_ptr, reinterpret_cast<const bf16_t*>(lw.v_sconv_proj->ptr),
                               nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream);
            launch_sconv_batch(d_k_raw_, k_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                               d_k_dyn_, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream);
            launch_sconv_batch(d_v_raw_, v_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                               d_v_dyn_, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream);
        } else {
            launch_sconv_batch(d_k_raw_, k_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                               nullptr, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream);
            launch_sconv_batch(d_v_raw_, v_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                               nullptr, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream);
        }
#endif

        // Rel table + KV write + Attention
        const auto* q_scale = reinterpret_cast<const bf16_t*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const bf16_t*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const bf16_t*>(lw.rel_logits_proj->ptr);

        if (use_decode_meta) {
            launch_rel_table_decode_meta(d_rel_raw_, rel_scale, rel_proj, d_step_meta_, d_rel_tab_,
                                         H, DREL, REXT, vs.is_global ? 1 : 0,
                                         cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                         stream);
            if (vs.is_global) {
                if (!fused_kv_sconv_write) {
                    launch_kv_write_paged_k8v4_decode_meta(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                           d_step_meta_, vs.global_visit_idx, cfg_.num_global_visits,
                                                           KVH, cfg_.qk_l2_clip_threshold, EPS, stream,
                                                           host_kv_slab, vram_blocks, kv_is_k4v4);
                }
                launch_paged_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                   global_kv_slab, d_block_table_, d_step_meta_,
                                                   d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                   vs.global_visit_idx, cfg_.num_global_visits, H, KVH, REXT,
                                                   cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                                   cfg_.log_scaling_alpha, stream,
                                                   host_kv_slab, vram_blocks, kv_is_k4v4);
            } else {
                if (!fused_kv_sconv_write) {
                    launch_kv_write_swa_k8v4_decode_meta(d_k_conv_, d_v_conv_, swa_rings, d_step_meta_,
                                                         vs.local_visit_idx, WIN, KVH,
                                                         cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
                }
                launch_swa_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                 swa_rings, d_step_meta_, d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                 vs.local_visit_idx, WIN, H, KVH, REXT,
                                                 cfg_.qk_l2_clip_threshold, stream, kv_is_k4v4);
            }
        } else {
            const DecodeStepMeta* v_meta = use_verify_meta ? d_step_meta_ : nullptr;
            launch_rel_table_prefill(d_rel_raw_, rel_scale, rel_proj, pos0, d_rel_tab_,
                                     rows, H, DREL, REXT, vs.is_global ? 1 : 0,
                                     cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                     stream, v_meta);
            if (vs.is_global) {
                launch_kv_write_paged_k8v4_prefill(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                   pos0, rows, vs.global_visit_idx, cfg_.num_global_visits,
                                                   KVH, cfg_.qk_l2_clip_threshold, EPS, stream,
                                                   host_kv_slab, vram_blocks, kv_is_k4v4, v_meta);
                if (use_verify_meta || (rows <= 8 && (pos0 + rows) >= 256)) {
                    launch_attn_k8v4_global_verify_split(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                         global_kv_slab, d_block_table_,
                                                         d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                         pos0, rows, vs.global_visit_idx, cfg_.num_global_visits,
                                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                                         cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                                         host_kv_slab, vram_blocks, kv_is_k4v4, v_meta);
                } else {
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             global_kv_slab, d_block_table_, nullptr, d_attn_out_,
                                             pos0, rows, 1, vs.global_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                             cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                             host_kv_slab, vram_blocks, kv_is_k4v4, nullptr);
                }
            } else {
                // Stage new chunk linearly so live past ring slots aren't overwritten before prefill attention reads them!
                launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                    cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
                launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                         swa_rings, nullptr, d_swa_chunk_kv_, d_attn_out_,
                                         pos0, rows, 0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                         cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                         nullptr, 0, kv_is_k4v4, v_meta);
                launch_swa_commit_chunk_k8v4(d_swa_chunk_kv_, swa_rings, pos0, rows,
                                             vs.local_visit_idx, WIN, KVH, stream, kv_is_k4v4, v_meta);
            }
        }

        // Output projection + attn_sconv (mode 1 -> resid_fp32)
        launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream);
        const bf16_t* sconv_base = (pos_in_blk == 0) ? nullptr : d_partial_bf16_;
#if defined(INK4060_BACKEND_METAL)
        launch_sconv_batch_save(d_proj_out_, attn_conv_st,
                                reinterpret_cast<const bf16_t*>(lw.attn_sconv_w->ptr),
                                nullptr, sconv_base, d_resid_fp32_, nullptr, v_saved_x, rows, 0, C, 1, stream);
#else
        if (v_saved_x) {
            ops::memcpy_d2d_async(v_saved_x, d_proj_out_,
                            static_cast<size_t>(rows) * C * sizeof(bf16_t), stream);
        }
        launch_sconv_batch(d_proj_out_, attn_conv_st,
                           reinterpret_cast<const bf16_t*>(lw.attn_sconv_w->ptr),
                           nullptr, sconv_base, d_resid_fp32_, nullptr, rows, 0, C, 1, stream);
#endif

        // Pre-MLP Block AttnRes `ar` (blocks[0..blk_idx] + FP32 resid)
        AttnResBlocks mlp_arb{};
        const int mlp_n_blocks = blk_idx + 1;
        for (int b = 0; b < mlp_n_blocks; ++b) mlp_arb.ptr[b] = d_blocks_[b];
#if defined(INK4060_BACKEND_METAL)
        if (!vs.uses_controller) {
            launch_attn_res_ar_norm(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                                    reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                                    reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr), nullptr, nullptr,
                                    d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
        } else {
            launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                               reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                               d_ar_out_, 1, rows, C, EPS, stream);
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate_norm(d_ar_out_, d_msg_single_,
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.down->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.forget->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.gain->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr),
                                  d_zeta_, d_gated_tmp_, d_uq_, rows, C, RANK, EPS, stream, d_ctrl_in_);
        }

        // MoE Router + Top-K + Experts
        if (E <= 128) {
            launch_router_topk_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                                    cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                                    d_router_scores_, d_moe_pick_, d_moe_wts_,
                                    rows, E, C, KTOP, cfg_.route_scale, stream);
        } else {
            launch_rowdot_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                               nullptr, d_router_scores_, rows, E, C, 1, stream);
            launch_moe_topk(d_router_scores_,
                            cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                            d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
        }
#else
        launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                           reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                           d_ar_out_, 1, rows, C, EPS, stream);

        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(d_ar_out_, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.gain->ptr),
                             d_zeta_, d_ar_out_, rows, C, RANK, EPS, stream, d_ctrl_in_);
        }
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr),
                             d_uq_, rows, C, EPS, stream);

        // MoE Router + Top-K + Experts
        launch_rowdot_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                           nullptr, d_router_scores_, rows, E, C, 1, stream);
        launch_moe_topk(d_router_scores_,
                        cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                        d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
#endif
        if (d_moe_trace_) trace_moe_pick(v, rows, stream);

        const QuantType moe_qt = lw.moe_w13->meta.qtype;
#if defined(INK4060_BACKEND_METAL)
        const bool fuse_moe_sconv_1 = (rows <= 12);
        bf16_t* const decode_combine_out = fuse_moe_sconv_1 ? nullptr : d_moe_out_;
#else
        constexpr bool fuse_moe_sconv_1 = false;
        bf16_t* const decode_combine_out = d_moe_out_;
#endif
        if (rows == 1) {
            if (moe_qt == QuantType::NVFP4) {
                launch_moe_nvfp4_w13_swiglu_decode(
                    d_uq_, d_moe_pick_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_combine_decode(
                    d_moe_act_, d_moe_pick_, d_moe_wts_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, decode_combine_out, KTOP, C, M, stream);
            } else if (moe_qt == QuantType::MXFP8) {
                launch_moe_mxfp8_w13_swiglu_decode(
                    d_uq_, d_moe_pick_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_mxfp8_w2_combine_decode(
                    d_moe_act_, d_moe_pick_, d_moe_wts_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    d_moe_w2_, decode_combine_out, KTOP, C, M, stream);
            } else {
                launch_moe_nf3_w13_swiglu_decode(
                    d_uq_, d_moe_pick_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_combine_decode(
                    d_moe_act_, d_moe_pick_, d_moe_wts_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, decode_combine_out, KTOP, C, M, stream);
            }
        } else if (rows <= 12) {
            launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                            rows, KTOP, E, 16, stream);
            const int max_items = std::min(rows * KTOP, E);
            if (moe_qt == QuantType::NVFP4 && moe_use_m16(rows)) {
                launch_moe_nvfp4_w13_swiglu_m16(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_m16(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (moe_qt == QuantType::NF3_G32_E4M3 && moe_use_m16(rows)) {
                launch_moe_nf3_w13_swiglu_m16(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_m16(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (moe_qt == QuantType::NVFP4) {
                launch_moe_nvfp4_w13_swiglu_verify(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_verify(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (moe_qt == QuantType::MXFP8) {
                launch_moe_mxfp8_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_mxfp8_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    d_moe_w2_, max_items, C, M, stream);
            } else {
                launch_moe_nf3_w13_swiglu_verify(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_verify(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
            if (!fuse_moe_sconv_1) {
                launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream);
            }
        } else {
            launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                            rows, KTOP, E, 64, stream);
            const int max_items = std::min(rows * KTOP, (rows * KTOP + 63) / 64 + E);
            if (moe_qt == QuantType::NVFP4) {
                launch_moe_nvfp4_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (moe_qt == QuantType::MXFP8) {
                launch_moe_mxfp8_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_mxfp8_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    d_moe_w2_, max_items, C, M, stream);
            } else {
                launch_moe_nf3_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
            launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream);
        }

        // mlp_sconv (mode 2): write directly to blocks[blk_idx+1] when closing a non-final physical block!
        bf16_t* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks))
                                     ? d_blocks_[blk_idx + 1]
                                     : d_partial_bf16_;
#if defined(INK4060_BACKEND_METAL)
        if (fuse_moe_sconv_1) {
            launch_moe_combine_sconv(
                d_moe_w2_, d_moe_pick_, d_moe_wts_, mlp_conv_st,
                reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                d_resid_fp32_, mlp_dst, v_saved_x ? (v_saved_x + kMaxVerify * C) : nullptr,
                rows, KTOP, C, stream);
        } else {
            launch_sconv_batch_save(d_moe_out_, mlp_conv_st,
                                    reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                                    nullptr, nullptr, d_resid_fp32_, mlp_dst,
                                    v_saved_x ? (v_saved_x + kMaxVerify * C) : nullptr,
                                    rows, 0, C, 2, stream);
        }
#else
        if (v_saved_x) {
            ops::memcpy_d2d_async(v_saved_x + kMaxVerify * C, d_moe_out_,
                            static_cast<size_t>(rows) * C * sizeof(bf16_t), stream);
        }
        launch_sconv_batch(d_moe_out_, mlp_conv_st,
                           reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                           nullptr, nullptr, d_resid_fp32_, mlp_dst, rows, 0, C, 2, stream);
#endif
    }

    // 2. Final output AttnRes + Norm (+ Tap 48 capture) + Unembed + Softcap + Top-1
    if (collect_taps || verify_all_rows) {
        AttnResBlocks fin_arb{};
        const int fin_n = std::min(8, max_phys_blocks);
        for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b];
#if defined(INK4060_BACKEND_METAL)
        launch_attn_res_ar_norm(fin_arb, fin_n, d_partial_bf16_, 1,
                                reinterpret_cast<const float*>(t_output_query_->ptr),
                                reinterpret_cast<const bf16_t*>(t_final_norm_->ptr), nullptr, nullptr,
                                d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
#else
        launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_, 1,
                           reinterpret_cast<const float*>(t_output_query_->ptr),
                           d_ar_out_, 1, rows, C, EPS, stream);
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const bf16_t*>(t_final_norm_->ptr),
                             d_uq_, rows, C, EPS, stream);
#endif
        if (collect_taps && d_tap_buf_) {
            launch_dspark_scatter_tap(d_uq_, d_tap_buf_, rows, 3, 4, C, stream);
        }
        if (verify_all_rows && d_verify_logits_) {
            launch_linear(d_uq_, t_unembed_, nullptr, d_verify_logits_, rows, VOCAB, C, stream);
            if (cfg_.final_logit_softcapping > 0.0f) {
                launch_softcap_fp32(d_verify_logits_, static_cast<int64_t>(rows) * VOCAB,
                                    cfg_.final_logit_softcapping, stream);
            }
            launch_top1_fp32(d_verify_logits_, VOCAB, VOCAB, rows, d_verify_top1_val_, d_verify_top1_id_, stream);
        } else if (compute_logits) {
            const size_t last_off = static_cast<size_t>(rows - 1) * C;
            launch_linear(d_uq_ + last_off, t_unembed_, nullptr, d_logits_, 1, VOCAB, C, stream);
            if (cfg_.final_logit_softcapping > 0.0f) {
                launch_softcap_fp32(d_logits_, VOCAB, cfg_.final_logit_softcapping, stream);
            }
            launch_top1_fp32(d_logits_, VOCAB, VOCAB, 1, d_top1_val_, d_top1_id_, stream);
        }
    } else if (compute_logits) {
        const size_t last_off = static_cast<size_t>(rows - 1) * C;
        AttnResBlocks fin_arb{};
        const int fin_n = std::min(8, max_phys_blocks);
        for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b] + last_off;
        const bf16_t* fin_part = d_partial_bf16_ + last_off;
#if defined(INK4060_BACKEND_METAL)
        launch_attn_res_ar_norm(fin_arb, fin_n, fin_part, 1,
                                reinterpret_cast<const float*>(t_output_query_->ptr),
                                reinterpret_cast<const bf16_t*>(t_final_norm_->ptr), nullptr, nullptr,
                                d_uq_, nullptr, nullptr, 1, 1, C, EPS, stream);
#else
        launch_attn_res_ar(fin_arb, fin_n, fin_part, 1,
                           reinterpret_cast<const float*>(t_output_query_->ptr),
                           d_ar_out_, 1, 1, C, EPS, stream);
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const bf16_t*>(t_final_norm_->ptr),
                             d_uq_, 1, C, EPS, stream);
#endif
        launch_linear(d_uq_, t_unembed_, nullptr, d_logits_, 1, VOCAB, C, stream);
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_softcap_fp32(d_logits_, VOCAB, cfg_.final_logit_softcapping, stream);
        }
        launch_top1_fp32(d_logits_, VOCAB, VOCAB, 1, d_top1_val_, d_top1_id_, stream);
    }
}

bool ModelRunner::prefill(SequenceKvState& seq,
                          const int32_t* tokens,
                          int num_tokens,
                          bool compute_logits,
                          int32_t* out_next_token,
                          std::vector<float>* out_last_logits,
                          std::string* err,
                          const std::vector<ImageEmbedSpan>* image_embeds) {
    return prefill_with_taps(seq, tokens, num_tokens, compute_logits, TapChunkCallback{},
                             out_next_token, out_last_logits, err, image_embeds);
}

bool ModelRunner::prefill_with_taps(SequenceKvState& seq,
                                    const int32_t* tokens,
                                    int num_tokens,
                                    bool compute_logits,
                                    const TapChunkCallback& tap_cb,
                                    int32_t* out_next_token,
                                    std::vector<float>* out_last_logits,
                                    std::string* err,
                                    const std::vector<ImageEmbedSpan>* image_embeds) {
    if (num_tokens <= 0) {
        if (out_next_token) *out_next_token = -1;
        return true;
    }
    ActiveLocalSlot* slot = seq.pin_active_slot(*kv_pool_);
    if (!slot) {
        if (err) *err = "ModelRunner::prefill requires an active local_slot_id or virtual_slot_id";
        return false;
    }

    const int target_total = seq.num_tokens + num_tokens;
    if (target_total > rcfg_.max_seq_len) {
        if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
        return false;
    }
    if (!ensure_seq_blocks(seq, target_total)) {
        if (err) *err = "DynamicKvPool exhausted during prefill";
        return false;
    }

    upload_block_table(seq, stream_);

    const bool want_taps = static_cast<bool>(tap_cb) && (d_tap_buf_ != nullptr);
    const int max_chunk = std::max(1, rcfg_.max_prefill_chunk);
    const int C = cfg_.hidden_size;
    int done = 0;
    while (done < num_tokens) {
        const int chunk = std::min(max_chunk, num_tokens - done);
        const bool is_last = (done + chunk == num_tokens);
        const int pos0 = seq.num_tokens + done;

        lookup_embed_to_device(tokens + done, chunk, stream_);

        // Check if any multimodal image embedding span overlaps [pos0, pos0 + chunk).
        // Per Inkling-2 architecture (vLLM & HF), text tokens pass through embed_norm first,
        // and projected visual embeddings overwrite the placeholder slots post-embed_norm!
        bool chunk_has_img = false;
        if (image_embeds && !image_embeds->empty()) {
            for (const auto& sp : *image_embeds) {
                const int ov0 = std::max(pos0, sp.start_pos);
                const int ov1 = std::min(pos0 + chunk, sp.start_pos + sp.num_tokens);
                if (ov0 < ov1) {
                    if (!chunk_has_img) {
                        launch_rms_norm_bf16(d_embed_in_, nullptr,
                                             reinterpret_cast<const bf16_t*>(t_embed_norm_->ptr),
                                             d_blocks_[0], chunk, C, cfg_.rms_norm_eps, stream_);
                        chunk_has_img = true;
                    }
                    const int dst_row = ov0 - pos0;
                    const int src_row = ov0 - sp.start_pos;
                    const int cnt = ov1 - ov0;
                    ops::memcpy_h2d_async(d_blocks_[0] + static_cast<size_t>(dst_row) * C,
                                    sp.bf16_embeds.data() + static_cast<size_t>(src_row) * C,
                                    static_cast<size_t>(cnt) * C * sizeof(uint16_t), stream_);
                }
            }
        }

        enqueue_48_visits(chunk, pos0, false, compute_logits && is_last, want_taps, false, slot, stream_,
                          false, chunk_has_img);
        if (want_taps) {
            if (!tap_cb(d_tap_buf_, pos0, chunk, err)) return false;
        }
        // Sync between chunks because h_embed_stage_ is reused on the next chunk
        if (!is_last) {
            if (!ops::stream_sync(stream_, err)) return false;
        }
        done += chunk;
    }

    seq.num_tokens = target_total;
    slot->current_pos = target_total;

    if (compute_logits) {
        ops::memcpy_d2h_async(h_top1_id_stage_, d_top1_id_, sizeof(int32_t), stream_);
        if (out_last_logits) {
            out_last_logits->resize(static_cast<size_t>(cfg_.unpadded_vocab_size));
            ops::memcpy_d2h_async(out_last_logits->data(), d_logits_,
                            static_cast<size_t>(cfg_.unpadded_vocab_size) * sizeof(float), stream_);
        }
        if (!ops::stream_sync(stream_, err)) return false;
        if (out_next_token) *out_next_token = *h_top1_id_stage_;
    } else {
        if (!ops::stream_sync(stream_, err)) return false;
        if (out_next_token) *out_next_token = -1;
    }
    return true;
}

bool ModelRunner::decode_step(SequenceKvState& seq,
                              int32_t token_id,
                              const SamplingParams& sp,
                              int32_t* out_next_token,
                              std::vector<float>* out_logits,
                              std::string* err,
                              const std::unordered_map<int32_t, int>* token_counts,
                              bool collect_taps) {
    ActiveLocalSlot* slot = seq.pin_active_slot(*kv_pool_);
    if (!slot) {
        if (err) *err = "ModelRunner::decode_step requires an active local_slot_id or virtual_slot_id";
        return false;
    }

    const int pos = seq.num_tokens;
    const int next_total = pos + 1;
    if (next_total > rcfg_.max_seq_len) {
        if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
        return false;
    }
    if (!ensure_seq_blocks(seq, next_total)) {
        if (err) *err = "DynamicKvPool exhausted during decode";
        return false;
    }

    // Update tiny per-step device inputs outside CUDA Graph
    lookup_embed_to_device(&token_id, 1, stream_);
    h_meta_stage_->pos = pos;
    h_meta_stage_->seq_len = next_total;
    ops::memcpy_h2d_async(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), stream_);
    upload_block_table(seq, stream_);

    const bool want_taps = collect_taps && (d_tap_buf_ != nullptr);
    if (rcfg_.use_cuda_graph && single_graph_enabled() && !d_moe_trace_ && !want_taps && slot->slot_id >= 0 &&
        static_cast<size_t>(slot->slot_id) < decode_graphs_.size()) {
        DecodeCudaGraph& graph = *decode_graphs_[static_cast<size_t>(slot->slot_id)];
        if (!graph.is_captured() || graph.captured_slot_id() != slot->slot_id) {
            if (!ops::stream_sync(stream_, err)) return false;
            if (!graph.begin_capture(stream_, err)) return false;
            enqueue_48_visits(1, 0, true, true, false, false, slot, stream_);
            if (!graph.end_capture(stream_, slot->slot_id, err)) return false;
        }
        if (!graph.launch(stream_, err)) return false;
    } else {
        enqueue_48_visits(1, 0, true, true, want_taps, false, slot, stream_);
    }

    seq.num_tokens = next_total;
    slot->current_pos = next_total;

    const bool need_host_logits = (out_logits != nullptr) || sp.needs_host_sampling();
    std::vector<float> tmp_logits;
    float* logits_dst = nullptr;
    if (need_host_logits) {
        if (out_logits) {
            out_logits->resize(static_cast<size_t>(cfg_.unpadded_vocab_size));
            logits_dst = out_logits->data();
        } else {
            tmp_logits.resize(static_cast<size_t>(cfg_.unpadded_vocab_size));
            logits_dst = tmp_logits.data();
        }
        ops::memcpy_d2h_async(logits_dst, d_logits_,
                        static_cast<size_t>(cfg_.unpadded_vocab_size) * sizeof(float), stream_);
    } else {
        ops::memcpy_d2h_async(h_top1_id_stage_, d_top1_id_, sizeof(int32_t), stream_);
    }

    if (!ops::stream_sync(stream_, err)) return false;

    if (out_next_token) {
        if (sp.needs_host_sampling()) {
            *out_next_token = sample_logits_host(logits_dst, cfg_.unpadded_vocab_size, sp,
                                                 static_cast<uint64_t>(pos), token_counts);
        } else if (need_host_logits) {
            int32_t best_id = 0;
            float best_v = logits_dst[0];
            for (int i = 1; i < cfg_.unpadded_vocab_size; ++i) {
                if (logits_dst[i] > best_v) {
                    best_v = logits_dst[i];
                    best_id = i;
                }
            }
            *out_next_token = best_id;
        } else {
            *out_next_token = *h_top1_id_stage_;
        }
    }
    return true;
}

bool ModelRunner::decode_step_multi(PlainDecodeStreamItem* items,
                                    int num_streams,
                                    std::string* err,
                                    bool collect_taps,
                                    bool* out_taps_collected) {
    if (out_taps_collected) *out_taps_collected = false;
    if (num_streams <= 0 || num_streams > kMaxPlainMultiStreams) {
        if (err) *err = "ModelRunner::decode_step_multi invalid num_streams";
        return false;
    }
    if (num_streams == 1) {
        const bool want_taps = collect_taps && (d_tap_buf_ != nullptr);
        const bool ok = decode_step(*items[0].seq, items[0].token_id, items[0].sp,
                                    items[0].out_next_token, items[0].out_logits, err,
                                    items[0].token_counts, want_taps);
        if (ok && out_taps_collected) *out_taps_collected = want_taps;
        return ok;
    }
    if (!d_verify_logits_ || !d_verify_top1_val_ || !d_verify_top1_id_ || !h_verify_top1_ids_) {
        if (err) *err = "ModelRunner::decode_step_multi scratch not initialized";
        return false;
    }

    int counts[kMaxPlainMultiStreams] = {};
    int pos0s[kMaxPlainMultiStreams] = {};
    int target_totals[kMaxPlainMultiStreams] = {};
    int32_t tokens[kMaxPlainMultiStreams] = {};
    ActiveLocalSlot* slots[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        if (!items[s].seq) {
            if (err) *err = "ModelRunner::decode_step_multi: null sequence";
            return false;
        }
        counts[s] = 1;
        pos0s[s] = items[s].seq->num_tokens;
        target_totals[s] = pos0s[s] + 1;
        tokens[s] = items[s].token_id;
        if (target_totals[s] > rcfg_.max_seq_len) {
            if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
            return false;
        }
        if (!ensure_seq_blocks(*items[s].seq, target_totals[s])) {
            if (err) *err = "DynamicKvPool exhausted during decode_step_multi";
            return false;
        }
        slots[s] = items[s].seq->pin_active_slot(*kv_pool_);
    }

    bool distinct_slots = true;
    for (int s = 0; s < num_streams; ++s) {
        if (!slots[s] || slots[s]->slot_id < 0 || slots[s]->slot_id >= kMaxPlainMultiStreams) {
            distinct_slots = false;
            break;
        }
        for (int j = 0; j < s; ++j) {
            if (slots[s] == slots[j]) { distinct_slots = false; break; }
        }
        if (!distinct_slots) break;
    }
    if (!distinct_slots) {
        for (int s = 0; s < num_streams; ++s) {
            if (!decode_step(*items[s].seq, items[s].token_id, items[s].sp,
                             items[s].out_next_token, items[s].out_logits, err, items[s].token_counts)) {
                return false;
            }
        }
        return true;
    }

    for (int s = 0; s < num_streams; ++s) {
        const int nblk = static_cast<int>(items[s].seq->global_blocks.size());
        if (nblk > 0) {
            int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
            std::memcpy(h_bt, items[s].seq->global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
            ops::memcpy_h2d_async(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t), stream_);
        }
    }
    lookup_embed_to_device(tokens, num_streams, stream_);

    const bool want_taps = collect_taps && (d_tap_buf_ != nullptr);
    enqueue_48_visits_multi(num_streams, counts, pos0s, slots, stream_,
                            /*use_verify_meta=*/false, /*save_rewind=*/false, /*collect_taps=*/want_taps);
    if (out_taps_collected) *out_taps_collected = want_taps;

    const int vocab = cfg_.unpadded_vocab_size;
    bool need_host[kMaxPlainMultiStreams] = {};
    bool any_gpu_top1 = false;
    std::vector<float> tmp_logits[kMaxPlainMultiStreams];
    float* logits_dst[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        items[s].seq->num_tokens = target_totals[s];
        slots[s]->current_pos = target_totals[s];
        need_host[s] = (items[s].out_logits != nullptr) || items[s].sp.needs_host_sampling();
        if (need_host[s]) {
            if (items[s].out_logits) {
                items[s].out_logits->resize(static_cast<size_t>(vocab));
                logits_dst[s] = items[s].out_logits->data();
            } else {
                tmp_logits[s].resize(static_cast<size_t>(vocab));
                logits_dst[s] = tmp_logits[s].data();
            }
            ops::memcpy_d2h_async(logits_dst[s],
                                  d_verify_logits_ + static_cast<size_t>(s) * vocab,
                                  static_cast<size_t>(vocab) * sizeof(float), stream_);
        } else {
            any_gpu_top1 = true;
        }
    }
    if (any_gpu_top1) {
        ops::memcpy_d2h_async(h_verify_top1_ids_, d_verify_top1_id_,
                              static_cast<size_t>(num_streams) * sizeof(int32_t), stream_);
    }

    if (!ops::stream_sync(stream_, err)) return false;

    for (int s = 0; s < num_streams; ++s) {
        if (!items[s].out_next_token) continue;
        if (items[s].sp.needs_host_sampling()) {
            *items[s].out_next_token = sample_logits_host(logits_dst[s], vocab, items[s].sp,
                                                          static_cast<uint64_t>(pos0s[s]),
                                                          items[s].token_counts);
        } else if (need_host[s]) {
            int32_t best_id = 0;
            float best_v = logits_dst[s][0];
            for (int i = 1; i < vocab; ++i) {
                if (logits_dst[s][i] > best_v) {
                    best_v = logits_dst[s][i];
                    best_id = i;
                }
            }
            *items[s].out_next_token = best_id;
        } else {
            *items[s].out_next_token = h_verify_top1_ids_[s];
        }
    }
    return true;
}

bool ModelRunner::prefill_multi(PrefillStreamSlice* slices,
                                int num_streams,
                                bool collect_taps,
                                std::string* err,
                                bool* out_taps_collected) {
    if (out_taps_collected) *out_taps_collected = false;
    if (num_streams <= 0 || num_streams > kMaxPlainMultiStreams) {
        if (err) *err = "ModelRunner::prefill_multi invalid num_streams";
        return false;
    }
    if (!d_verify_logits_ || !d_verify_top1_val_ || !d_verify_top1_id_ || !h_verify_top1_ids_) {
        if (err) *err = "ModelRunner::prefill_multi scratch not initialized";
        return false;
    }

    int counts[kMaxPlainMultiStreams] = {};
    int pos0s[kMaxPlainMultiStreams] = {};
    int target_totals[kMaxPlainMultiStreams] = {};
    int row_offs[kMaxPlainMultiStreams] = {};
    int total_rows = 0;
    ActiveLocalSlot* slots[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        if (!slices[s].seq || !slices[s].tokens || slices[s].count <= 0) {
            if (err) *err = "ModelRunner::prefill_multi: invalid slice";
            return false;
        }
        counts[s] = slices[s].count;
        row_offs[s] = total_rows;
        total_rows += counts[s];
        pos0s[s] = slices[s].seq->num_tokens;
        target_totals[s] = pos0s[s] + counts[s];
        if (target_totals[s] > rcfg_.max_seq_len) {
            if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
            return false;
        }
        if (!ensure_seq_blocks(*slices[s].seq, target_totals[s])) {
            if (err) *err = "DynamicKvPool exhausted during prefill_multi";
            return false;
        }
        slots[s] = slices[s].seq->pin_active_slot(*kv_pool_);
    }
    if (total_rows > rcfg_.max_prefill_chunk) {
        if (err) *err = "ModelRunner::prefill_multi total_rows exceeds max_prefill_chunk";
        return false;
    }

    bool distinct_slots = true;
    for (int s = 0; s < num_streams; ++s) {
        if (!slots[s] || slots[s]->slot_id < 0 || slots[s]->slot_id >= kMaxPlainMultiStreams) {
            distinct_slots = false;
            break;
        }
        for (int j = 0; j < s; ++j) {
            if (slots[s] == slots[j]) { distinct_slots = false; break; }
        }
        if (!distinct_slots) break;
    }
    if (!distinct_slots) {
        if (err) *err = "ModelRunner::prefill_multi requires distinct resident physical slots";
        return false;
    }

    std::vector<int32_t> combined_tokens(static_cast<size_t>(total_rows));
    for (int s = 0; s < num_streams; ++s) {
        const int nblk = static_cast<int>(slices[s].seq->global_blocks.size());
        if (nblk > 0) {
            int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
            std::memcpy(h_bt, slices[s].seq->global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
            ops::memcpy_h2d_async(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t), stream_);
        }
        std::memcpy(combined_tokens.data() + static_cast<size_t>(row_offs[s]),
                    slices[s].tokens,
                    static_cast<size_t>(counts[s]) * sizeof(int32_t));
    }
    lookup_embed_to_device(combined_tokens.data(), total_rows, stream_);

    const bool want_taps = collect_taps && (d_tap_buf_ != nullptr);
    enqueue_48_visits_multi(num_streams, counts, pos0s, slots, stream_,
                            /*use_verify_meta=*/false, /*save_rewind=*/false,
                            /*collect_taps=*/want_taps, /*logits_last_row_only=*/true);
    if (out_taps_collected) *out_taps_collected = want_taps;

    const int vocab = cfg_.unpadded_vocab_size;
    bool need_host[kMaxPlainMultiStreams] = {};
    bool any_gpu_top1 = false;
    std::vector<float> tmp_logits[kMaxPlainMultiStreams];
    float* logits_dst[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        slices[s].seq->num_tokens = target_totals[s];
        slots[s]->current_pos = target_totals[s];
        need_host[s] = (slices[s].out_logits != nullptr) || slices[s].sp.needs_host_sampling();
        if (need_host[s]) {
            if (slices[s].out_logits) {
                slices[s].out_logits->resize(static_cast<size_t>(vocab));
                logits_dst[s] = slices[s].out_logits->data();
            } else {
                tmp_logits[s].resize(static_cast<size_t>(vocab));
                logits_dst[s] = tmp_logits[s].data();
            }
            ops::memcpy_d2h_async(logits_dst[s],
                                  d_verify_logits_ + static_cast<size_t>(s) * vocab,
                                  static_cast<size_t>(vocab) * sizeof(float), stream_);
        } else {
            any_gpu_top1 = true;
        }
    }
    if (any_gpu_top1) {
        ops::memcpy_d2h_async(h_verify_top1_ids_, d_verify_top1_id_,
                              static_cast<size_t>(num_streams) * sizeof(int32_t), stream_);
    }

    if (!ops::stream_sync(stream_, err)) return false;

    for (int s = 0; s < num_streams; ++s) {
        if (!slices[s].out_next_token) continue;
        if (slices[s].sp.needs_host_sampling()) {
            *slices[s].out_next_token = sample_logits_host(logits_dst[s], vocab, slices[s].sp,
                                                           0, slices[s].token_counts);
        } else if (need_host[s]) {
            int32_t best_id = 0;
            float best_v = logits_dst[s][0];
            for (int i = 1; i < vocab; ++i) {
                if (logits_dst[s][i] > best_v) {
                    best_v = logits_dst[s][i];
                    best_id = i;
                }
            }
            *slices[s].out_next_token = best_id;
        } else {
            *slices[s].out_next_token = h_verify_top1_ids_[s];
        }
    }
    return true;
}

bool ModelRunner::verify_block(SequenceKvState& seq,
                               const int32_t* tokens,
                               int count,
                               const SamplingParams& sp,
                               const std::vector<std::vector<float>>* draft_probs,
                               int* out_accepted_kv_count,
                               std::vector<int32_t>* out_emitted_tokens,
                               std::string* err,
                               const int32_t* d_device_tokens) {
    if (!rcfg_.enable_dspark || !d_tap_buf_ || !d_swa_backup_ || !d_verify_sconv_x_ || !d_verify_logits_) {
        if (err) *err = "ModelRunner::verify_block requires RunnerConfig::enable_dspark = true";
        return false;
    }
    if (count <= 0 || count > 8) {
        if (err) *err = "ModelRunner::verify_block requires 1 <= count <= 8";
        return false;
    }
#if defined(INK4060_BACKEND_METAL)
    const bool use_dev_ids = (d_device_tokens != nullptr) && (sp.temperature <= 0.0f);
#else
    (void)d_device_tokens;
    constexpr bool use_dev_ids = false;
#endif
    if (!use_dev_ids && !tokens) {
        if (err) *err = "ModelRunner::verify_block requires non-null tokens";
        return false;
    }
    RoundProfiler::Clock::time_point prof_t0{};
    if (rprof_) prof_t0 = RoundProfiler::Clock::now();
    ProfPostTimer prof_post{rprof_};
    ActiveLocalSlot* slot = seq.pin_active_slot(*kv_pool_);
    if (!slot) {
        if (err) *err = "ModelRunner::verify_block requires an active slot";
        return false;
    }

    const int pos0 = seq.num_tokens;
    const int target_total = pos0 + count;
    if (target_total > rcfg_.max_seq_len) {
        if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
        return false;
    }
    if (!ensure_seq_blocks(seq, target_total)) {
        if (err) *err = "DynamicKvPool exhausted during verify_block";
        return false;
    }

    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();

    // 1. Upload per-round dynamic inputs outside CUDA Graph (pos0, block_table, token embeddings)
    h_meta_stage_->pos = pos0;
    h_meta_stage_->seq_len = target_total;
    ops::memcpy_h2d_async(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), stream_);
    upload_block_table(seq, stream_);
#if defined(INK4060_BACKEND_METAL)
    if (!use_dev_ids) {
        lookup_embed_to_device(tokens, count, stream_);
    }
#else
    lookup_embed_to_device(tokens, count, stream_);
#endif

    // 2. Run Snapshot (ShortConv + SWA backup) + 48-visit target verify + taps + logits via WDDM CUDA Graph!
    auto enqueue_verify_body = [&](bool use_meta) {
        ops::ScopedStepBatch verify_batch(stream_);
#if defined(INK4060_BACKEND_METAL)
        if (use_dev_ids) {
            ops::launch_embed_gather_bf16(
                reinterpret_cast<const bf16_t*>(t_embed_->ptr), d_device_tokens, 0,
                d_embed_in_, count, cfg_.hidden_size, static_cast<int>(t_embed_->meta.shape[0]), stream_);
        }
#endif
        ops::memcpy_d2d_async(slot->conv_backup_vram, slot->conv_state_vram,
                        cfg_.conv_state_bytes_total(), stream_);
        launch_swa_backup_slots(static_cast<const uint8_t*>(slot->swa_rings_vram),
                                d_swa_backup_, pos0, count,
                                cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                stream_, kv_is_k4v4, use_meta ? d_step_meta_ : nullptr);
        enqueue_48_visits(count, pos0, false, true, true, true, slot, stream_, use_meta, false);
    };

    if (rcfg_.use_cuda_graph && single_graph_enabled() && !d_moe_trace_ && count >= 2 && count <= 8 && slot->slot_id >= 0 &&
        static_cast<size_t>(slot->slot_id) < verify_graphs_.size()) {
        DecodeCudaGraph& vgraph = *verify_graphs_[static_cast<size_t>(slot->slot_id)][static_cast<size_t>(count)];
        if (!vgraph.is_captured() || vgraph.captured_slot_id() != slot->slot_id) {
            if (!ops::stream_sync(stream_, err)) return false;
            if (!vgraph.begin_capture(stream_, err)) return false;
            enqueue_verify_body(true);
            if (!vgraph.end_capture(stream_, slot->slot_id, err)) return false;
            if (rprof_) rprof_->note_capture();
        }
        prof_launch_begin(rprof_, prof_t0, stream_);
        if (!vgraph.launch(stream_, err)) return false;
    } else {
        prof_launch_begin(rprof_, prof_t0, stream_);
        enqueue_verify_body(false);
    }
    RoundProfiler::Clock::time_point prof_t1{};
    if (rprof_) {
        rprof_->gpu_end(RoundProfiler::VerifyGpu, stream_);
        prof_t1 = RoundProfiler::Clock::now();
    }

    const int vocab = cfg_.unpadded_vocab_size;
    std::vector<float> host_logits;
    if (sp.temperature > 0.0f) {
        host_logits.resize(static_cast<size_t>(count) * vocab);
        ops::memcpy_d2h_async(host_logits.data(), d_verify_logits_,
                        host_logits.size() * sizeof(float), stream_);
    } else {
        ops::memcpy_d2h_async(h_verify_top1_ids_, d_verify_top1_id_,
                        static_cast<size_t>(count) * sizeof(int32_t), stream_);
#if defined(INK4060_BACKEND_METAL)
        if (use_dev_ids) {
            ops::memcpy_d2h_async(h_verify_dev_tok_buf_, d_device_tokens,
                                  static_cast<size_t>(count) * sizeof(int32_t), stream_);
        }
#endif
    }
    if (!ops::stream_sync(stream_, err)) return false;
    prof_post.arm(prof_t1);

    // 3. Verify draft tokens [1..count-1] against target predictions [0..count-2] + bonus token!
    const int32_t* verify_toks = use_dev_ids ? h_verify_dev_tok_buf_ : tokens;
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<size_t>(count));
    int accepted_kv = 1;  // verify_toks[0] (anchor at pos0) is always committed

    if (sp.temperature <= 0.0f) {
        // Exact greedy verification: bit-identical to plain 1-token decode!
        bool matched_all = true;
        for (int k = 0; k < count - 1; ++k) {
            const int32_t target_pred = h_verify_top1_ids_[k];
            if (target_pred == verify_toks[k + 1]) {
                emitted.push_back(verify_toks[k + 1]);
                ++accepted_kv;
            } else {
                emitted.push_back(target_pred);
                matched_all = false;
                break;
            }
        }
        if (matched_all) {
            emitted.push_back(h_verify_top1_ids_[count - 1]);
        }
    } else {
        // Lossless speculative rejection sampling (exact target (temperature, top_p) distribution)
        std::vector<float> pt;
        std::vector<float> resid;
        bool matched_all = true;
        for (int k = 0; k < count - 1; ++k) {
            const int32_t d_tok = tokens[k + 1];
            compute_sampling_probs(host_logits.data() + static_cast<size_t>(k) * vocab,
                                   vocab, sp, pt);
            std::mt19937_64 rng(sp.seed ^ (static_cast<uint64_t>(pos0 + k) * 0x9e3779b97f4a7c15ULL));
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);

            const bool valid_tok = (d_tok >= 0 && d_tok < vocab);
            const bool have_q = valid_tok && (draft_probs != nullptr) &&
                                (static_cast<size_t>(k) < draft_probs->size()) &&
                                (static_cast<int>((*draft_probs)[k].size()) == vocab);
            const float q_d = have_q ? std::max((*draft_probs)[k][d_tok], 1e-12f) : 1.0f;
            const float p_d = valid_tok ? pt[d_tok] : 0.0f;
            const float accept_prob = have_q ? std::min(1.0f, p_d / q_d) : p_d;
            if (valid_tok && u01(rng) < accept_prob) {
                emitted.push_back(d_tok);
                ++accepted_kv;
            } else {
                // Sample corrected token from normalized residual max(0, p_target - p_draft)
                double rsum = 0.0;
                resid.assign(static_cast<size_t>(vocab), 0.0f);
                const bool have_q_vec = (draft_probs != nullptr) &&
                                        (static_cast<size_t>(k) < draft_probs->size()) &&
                                        (static_cast<int>((*draft_probs)[k].size()) == vocab);
                for (int i = 0; i < vocab; ++i) {
                    const float pi = pt[i];
                    if (pi <= 0.0f) continue;
                    const float qi = have_q_vec ? (*draft_probs)[k][i] : 0.0f;
                    const float r = std::max(0.0f, pi - qi);
                    resid[i] = r;
                    rsum += r;
                }
                int32_t chosen = 0;
                if (rsum > 1e-12) {
                    const double u = static_cast<double>(u01(rng)) * rsum;
                    double acc = 0.0;
                    for (int i = 0; i < vocab; ++i) {
                        if (resid[i] <= 0.0f) continue;
                        acc += resid[i];
                        if (acc >= u) { chosen = i; break; }
                    }
                } else {
                    chosen = sample_logits_host(host_logits.data() + static_cast<size_t>(k) * vocab,
                                                vocab, sp, static_cast<uint64_t>(pos0 + k));
                }
                emitted.push_back(chosen);
                matched_all = false;
                break;
            }
        }
        if (matched_all) {
            emitted.push_back(sample_logits_host(host_logits.data() + static_cast<size_t>(count - 1) * vocab,
                                                 vocab, sp, static_cast<uint64_t>(pos0 + count - 1)));
        }
    }

    // 4. Bit-exact rewind of Global KV, SWA-1024 rings, and 48-visit ShortConv 3-tap FP32 states!
    seq.num_tokens = target_total;
    slot->current_pos = target_total;
    if (accepted_kv < count) {
        seq.rewind_to(*kv_pool_, pos0 + accepted_kv);
        launch_swa_restore_slots(d_swa_backup_, static_cast<uint8_t*>(slot->swa_rings_vram),
                                 pos0, accepted_kv, count,
                                 cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                 stream_, kv_is_k4v4);
        launch_sconv_rewind_from_history(static_cast<float*>(slot->conv_state_vram),
                                         static_cast<const float*>(slot->conv_backup_vram),
                                         d_verify_sconv_x_, accepted_kv, 8,
                                         cfg_.num_visits(), cfg_.hidden_size, cfg_.kv_width(),
                                         stream_);
        if (!ops::check_last_error("verify_block rewind launch", err)) return false;
    }

    if (out_accepted_kv_count) *out_accepted_kv_count = accepted_kv;
    if (out_emitted_tokens) *out_emitted_tokens = std::move(emitted);
    return true;
}


MultiProf* MultiProf::from_env() {
    const char* e = std::getenv("INK4060_MULTI_PROF");
    if (!(e && e[0] == '1')) return nullptr;
    auto* p = new MultiProf();
    p->events_.resize(kMaxMarks + 1);
    for (auto& ev : p->events_) ev = ops::event_create();
    p->h_items_ = static_cast<int32_t*>(std::calloc(64, sizeof(int32_t)));
    report_moe_m16_kernel_attrs();
    return p;
}

void MultiProf::note_items(int fmt, const int32_t* d_item_count, DeviceStreamHandle stream) {
    if (n_items_ >= 64) return;
    item_fmt_[n_items_] = fmt;
    ops::memcpy_d2h_async(h_items_ + n_items_, d_item_count, sizeof(int32_t), stream);
    ++n_items_;
}

void MultiProf::begin(DeviceStreamHandle stream) {
    n_items_ = 0;
    n_ = 0;
    ops::event_record(events_[0], stream);
}

void MultiProf::mark(int cls, DeviceStreamHandle stream) {
    if (n_ >= kMaxMarks) return;
    cls_[n_] = cls;
    ++n_;
    ops::event_record(events_[n_], stream);
}

void MultiProf::end_round(DeviceStreamHandle stream) {
    ops::stream_sync(stream);
    double round_ms = 0.0;
    for (int i = 0; i < n_; ++i) {
        float ms = 0.0f;
        ops::event_elapsed_ms(events_[i], events_[i + 1], ms);
        sum_ms_[cls_[i]] += ms;
        ++count_[cls_[i]];
        round_ms += ms;
    }
    total_ms_ += round_ms;
    // bytes per distinct expert: NVFP4 W13+W2 codes + E4M3 scales; NF3_G32 3.25 bpw
    const double per_expert[2] = {4478976.0, 3234816.0};
    for (int i = 0; i < n_items_; ++i) moe_bytes_[item_fmt_[i]] += h_items_[i] * per_expert[item_fmt_[i]];
    ++rounds_;
    if (rounds_ % 32 == 0) print();
}

void MultiProf::print() const {
    static const char* names[kNumClasses] = {
        "pre-attn AttnRes+ctrl+norm (fused rows)", "dense linears q/k/v/rel/gate/sink/wo (fused)",
        "per-stream k/v copy+sconv", "local KV write (fused)", "per-stream rel table",
        "per-stream KV write+attention", "per-stream attn-out copy+sconv", "pre-MLP AttnRes+ctrl+norm (fused)",
        "router+topk+plan (fused)", "MoE experts (fused)", "MoE combine (fused)", "per-stream mlp copy+sconv",
        "final AttnRes+norm+unembed+top1", "MoE experts NF3 (fused)"};
    std::printf("[MULTI-PROF] 4-way eager verify, %d rounds, mean %.2f ms/round (GPU, event deltas)\n",
                rounds_, rounds_ ? total_ms_ / rounds_ : 0.0);
    for (int c = 0; c < kNumClasses; ++c) {
        if (count_[c] == 0) continue;
        std::printf("  %-46s %7.2f ms/round  (%5.1f segments/round)\n", names[c], sum_ms_[c] / rounds_,
                    static_cast<double>(count_[c]) / rounds_);
    }
    const int fmt_cls[2] = {kMoe, kMoeNf3};
    for (int f = 0; f < 2; ++f) {
        if (sum_ms_[fmt_cls[f]] <= 0.0) continue;
        std::printf("  MoE %s: %.1f MB/round over %.2f ms -> %.1f GB/s (items/visit %.1f)\n", f ? "NF3  " : "NVFP4",
                    moe_bytes_[f] / rounds_ / 1e6, sum_ms_[fmt_cls[f]] / rounds_,
                    moe_bytes_[f] / (sum_ms_[fmt_cls[f]] * 1e-3) / 1e9,
                    moe_bytes_[f] / rounds_ / (f ? 3234816.0 : 4478976.0) / (count_[fmt_cls[f]] / static_cast<double>(rounds_)));
    }
    std::fflush(stdout);
}

void ModelRunner::enqueue_48_visits_multi(int num_streams,
                                          const int* counts,
                                          const int* pos0s,
                                          ActiveLocalSlot* const* slots,
                                          DeviceStreamHandle stream,
                                          bool use_verify_meta,
                                          bool save_rewind,
                                          bool collect_taps,
                                          bool logits_last_row_only) {
    int rows = 0;
    int row_offs[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        row_offs[s] = rows;
        rows += counts[s];
    }
    const int C = cfg_.hidden_size;
    ops::ScopedStepBatch step_batch_multi(stream);
    const int Q = cfg_.q_width();
    const int KV = cfg_.kv_width();
    const int H = cfg_.num_attention_heads;
    const int KVH = cfg_.num_key_value_heads;
    const int DREL = cfg_.d_rel;
    const int REXT = cfg_.rel_extent;
    const int E = cfg_.n_routed_experts;
    const int KTOP = cfg_.num_experts_per_tok;
    const int M = cfg_.intermediate_size;
    const int RANK = cfg_.loop.gate_rank;
    const int WIN = cfg_.sliding_window_size;
    const int VOCAB = cfg_.unpadded_vocab_size;
    const float EPS = cfg_.rms_norm_eps;
    // INK4060_MULTI_PROF diagnostic: mark(cls) ends a timed segment of class cls (no-op otherwise).
    auto mark = [&](int cls) { if (mprof_) mprof_->mark(cls, stream); };
    // INK4060_MULTI_FUSE=0 restores one ShortConv launch + one D2D copy per stream per tensor. A bit mask
    // (diagnostic) keeps only some fused launches: 1 K/V sconv, 2 rel table, 4 local attention,
    // 8 attn-out sconv, 16 MLP sconv (default 31 = all). Fused local attention needs the fused rel table.
    static const int fuse_env = [] {
        const char* e = std::getenv("INK4060_MULTI_FUSE");
        return e ? (std::atoi(e) & 31) : 31;
    }();
    bool fuse_ok = fuse_env != 0;
    for (int s = 0; s < num_streams; ++s) fuse_ok = fuse_ok && counts[s] <= 16;
    const bool fuse_kv = fuse_ok && (fuse_env & 1), fuse_rel = fuse_ok && (fuse_env & 2),
               fuse_attn = fuse_rel && (fuse_env & 4), fuse_ao = fuse_ok && (fuse_env & 8),
               fuse_mlp = fuse_ok && (fuse_env & 16);

    auto* global_kv_slab = static_cast<uint8_t*>(kv_pool_->global_kv_slab());
    auto* host_kv_slab = static_cast<uint8_t*>(kv_pool_->host_global_kv_slab());
    const int32_t vram_blocks = static_cast<int32_t>(kv_pool_->vram_block_count());
    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();

    uint8_t* swa_rings_s[kMaxPlainMultiStreams] = {};
    float* conv_base_s[kMaxPlainMultiStreams] = {};
    for (int s = 0; s < num_streams; ++s) {
        swa_rings_s[s] = static_cast<uint8_t*>(slots[s]->swa_rings_vram);
        conv_base_s[s] = static_cast<float*>(slots[s]->conv_state_vram);
    }
    const size_t conv_stride = cfg_.conv_state_floats_per_visit();
    const size_t swa_tok_bytes = kv_pool_->layout().bytes_per_token_per_visit();
    // INK4060_HASH_TRACE diagnostic: per-stream hash of a buffer after a step, slot (visit, site, stream).
    // INK4060_HASH_SITES=<bit mask over sites 0..11, bit 12 = final taps> limits the hashed sites (default all).
    static const int hash_mask = [] {
        const char* e = std::getenv("INK4060_HASH_SITES");
        return e ? std::atoi(e) : 0x1fff;
    }();
    auto hrows = [&](int hv, int site, const void* base, size_t row_bytes) {
        if (!d_hash_ || num_streams > 4 || !((hash_mask >> (hv == cfg_.num_visits() ? 12 : site)) & 1)) return;
        HashJob4 j{};
        for (int s = 0; s < num_streams; ++s) {
            j.p[s] = static_cast<const char*>(base) + static_cast<size_t>(row_offs[s]) * row_bytes;
            j.bytes[s] = static_cast<size_t>(counts[s]) * row_bytes;
        }
        launch_hash4(j, num_streams, d_hash_ + (static_cast<size_t>(hv) * kHashSites + site) * 4, stream);
    };
    auto hslots = [&](int hv, int site, const void* const* ptrs, size_t bytes) {
        if (!d_hash_ || num_streams > 4 || !((hash_mask >> site) & 1)) return;
        HashJob4 j{};
        for (int s = 0; s < num_streams; ++s) {
            j.p[s] = ptrs[s];
            j.bytes[s] = bytes;
        }
        launch_hash4(j, num_streams, d_hash_ + (static_cast<size_t>(hv) * kHashSites + site) * 4, stream);
    };

    // 0. Embed RMSNorm -> blocks[0] across all `rows`
    launch_rms_norm_bf16(d_embed_in_, nullptr,
                         reinterpret_cast<const bf16_t*>(t_embed_norm_->ptr),
                         d_blocks_[0], rows, C, EPS, stream);

    const int block_sz = cfg_.n_layers_per_attn_res_block;
    const int core_start_blk = cfg_.loop.core_start / block_sz;
    const int core_blks = (cfg_.loop.core_end - cfg_.loop.core_start) / block_sz;
    const int max_phys_blocks = cfg_.num_hidden_layers / block_sz;

    // 1. All 48 visits (all weight-reading projections & MoE run fused across `rows`)
    const int num_visits = cfg_.num_visits();
    for (int v = 0; v < num_visits; ++v) {
        const VisitSpec& vs = cfg_.visits[v];
        const LayerWeights& lw = layers_[vs.physical_layer];
        const int blk_idx = vs.physical_layer / block_sz;
        const int pos_in_blk = vs.physical_layer % block_sz;

        if (vs.uses_controller && vs.physical_layer == cfg_.loop.core_start) {
            const int b0 = core_start_blk + 1;
            const int b1 = (core_blks >= 2) ? (core_start_blk + 2) : b0;
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(bf16_t);
            ops::memcpy_d2d_async(d_msg_bank0_, d_blocks_[b0], bank_bytes, stream);
            ops::memcpy_d2d_async(d_msg_bank1_, d_blocks_[b1], bank_bytes, stream);
        }

        // Pre-attention Block AttnRes `ar` (per-row across `rows`)
        AttnResBlocks arb{};
        int n_blocks = 0;
        const void* part_ptr = nullptr;
        if (v == 0) {
            n_blocks = 0;
            part_ptr = d_blocks_[0];
        } else if (pos_in_blk == 0) {
            n_blocks = blk_idx;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_blocks_[blk_idx];
        } else {
            n_blocks = blk_idx + 1;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_partial_bf16_;
        }
        if (collect_taps && d_tap_buf_ && vs.drafter_tap_idx >= 0) {
            launch_dspark_scatter_tap(static_cast<const bf16_t*>(part_ptr), d_tap_buf_,
                                      rows, vs.drafter_tap_idx, 4, C, stream);
        }
        const float* attn_q = (vs.physical_layer == 0)
                                  ? nullptr
                                  : reinterpret_cast<const float*>(t_attn_queries_[vs.physical_layer - 1]->ptr);
        const int nq = vs.is_global ? 3 : 1;

        // Optional loop controllers (attn, k, v) + pre-attention RMSNorms
        const bf16_t* uq_ptr = d_uq_;
        const bf16_t* uk_ptr = d_uk_;
        const bf16_t* uv_ptr = d_uv_;
        const size_t rc = static_cast<size_t>(rows) * C;

#if defined(INK4060_BACKEND_METAL)
        if (!vs.uses_controller) {
            if (vs.is_global) {
                launch_attn_res_ar_norm(
                    arb, n_blocks, part_ptr, 1, attn_q,
                    reinterpret_cast<const bf16_t*>(lw.q_input_norm->ptr),
                    reinterpret_cast<const bf16_t*>(lw.k_input_norm->ptr),
                    reinterpret_cast<const bf16_t*>(lw.v_input_norm->ptr),
                    d_uq_, d_uk_, d_uv_, 3, rows, C, EPS, stream);
            } else {
                launch_attn_res_ar_norm(
                    arb, n_blocks, part_ptr, 1, attn_q,
                    reinterpret_cast<const bf16_t*>(lw.attn_norm->ptr), nullptr, nullptr,
                    d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
                uk_ptr = d_uq_;
                uv_ptr = d_uq_;
            }
        } else {
            launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            if (3 * rows <= rcfg_.max_prefill_chunk) {
                launch_loop_ctrl_qkv_norm(
                    d_msg_bank0_, d_msg_bank1_,
                    qm + static_cast<size_t>(2 * j) * C,
                    qkv + static_cast<size_t>(2 * j) * C,
                    qkv + static_cast<size_t>(2 * j + 1) * C,
                    hq_in, hk_in, hv_in,
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                    reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                    nq_w, nk_w, nv_w,
                    d_msg_single_, d_zeta_, d_gated_tmp_,
                    d_uq_, d_uk_, d_uv_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            } else {
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hq_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                                      nq_w, d_zeta_, d_gated_tmp_, d_uq_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hk_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                                      nk_w, d_zeta_, d_gated_tmp_, d_uk_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate_norm(hv_in, d_msg_single_,
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                                      reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                                      nv_w, d_zeta_, d_gated_tmp_, d_uv_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            }
        }
#else
        launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);

        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hq_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream);

            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hk_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream);

            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(hv_in, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr),
                             d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream);
        } else if (vs.is_global) {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const bf16_t*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + rc,
                                 reinterpret_cast<const bf16_t*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc,
                                 reinterpret_cast<const bf16_t*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream);
        } else {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const bf16_t*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream);
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }
#endif

        mark(MultiProf::kPreAttn);
        // Fused Attention projections across all `rows`
#if defined(INK4060_BACKEND_METAL)
        if (rows <= 12 &&
            lw.wq_du->meta.qtype == QuantType::Q6_G32 &&
            lw.wr_du->meta.qtype == QuantType::Q6_G32 &&
            lw.gate_attn->meta.qtype == QuantType::Q6_G32) {
            auto make_q6 = [](const LoadedTensor* t, bf16_t* out, int n) -> ops::FusedQ6Proj {
                return ops::FusedQ6Proj{t->sub_ptr(0), t->sub_ptr(1),
                                        reinterpret_cast<const fp16_t*>(t->sub_ptr(2)), out, n};
            };
            if (uk_ptr == uq_ptr && uv_ptr == uq_ptr &&
                lw.wk_dv->meta.qtype == QuantType::Q6_G32 &&
                lw.wv_dv->meta.qtype == QuantType::Q6_G32) {
                ops::FusedQ6Proj projs[5] = {
                    make_q6(lw.wq_du, d_q_raw_, Q),
                    make_q6(lw.wk_dv, d_k_raw_, KV),
                    make_q6(lw.wv_dv, d_v_raw_, KV),
                    make_q6(lw.wr_du, d_rel_raw_, H * DREL),
                    make_q6(lw.gate_attn, d_gate_buf_, Q),
                };
                launch_gemv_q6_fused_inproj(uq_ptr, projs, 5, rows, C, stream);
            } else {
                ops::FusedQ6Proj projs[3] = {
                    make_q6(lw.wq_du, d_q_raw_, Q),
                    make_q6(lw.wr_du, d_rel_raw_, H * DREL),
                    make_q6(lw.gate_attn, d_gate_buf_, Q),
                };
                launch_gemv_q6_fused_inproj(uq_ptr, projs, 3, rows, C, stream);
                launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
                launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
            }
        } else {
            launch_linear(uq_ptr, lw.wq_du, d_q_raw_, nullptr, rows, Q, C, stream);
            launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
            launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
            launch_linear(uq_ptr, lw.wr_du, d_rel_raw_, nullptr, rows, H * DREL, C, stream);
            launch_linear(uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, rows, Q, C, stream);
        }
#else
        launch_linear(uq_ptr, lw.wq_du, d_q_raw_, nullptr, rows, Q, C, stream);
        launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream);
        launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream);
        launch_linear(uq_ptr, lw.wr_du, d_rel_raw_, nullptr, rows, H * DREL, C, stream);
        launch_linear(uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, rows, Q, C, stream);
#endif
        launch_rowdot_bf16(uq_ptr, reinterpret_cast<const bf16_t*>(lw.attn_sink_proj->ptr),
                           d_sink_buf_, nullptr, rows, H, C, 0, stream);

        constexpr size_t kMaxVerifyPerSeq = 8;
        if (vs.is_global) {
            launch_rowdot_bf16(uk_ptr, reinterpret_cast<const bf16_t*>(lw.k_sconv_proj->ptr),
                               nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream);
            launch_rowdot_bf16(uv_ptr, reinterpret_cast<const bf16_t*>(lw.v_sconv_proj->ptr),
                               nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream);
        }
        mark(MultiProf::kDense);
        hrows(v, 10, d_q_raw_, static_cast<size_t>(Q) * 2);
        hrows(v, 11, d_k_raw_, static_cast<size_t>(KV) * 2);

#if defined(INK4060_BACKEND_METAL)
        bool fused_multi_sconv_kv = fuse_kv && !save_rewind && !use_verify_meta && !d_hash_ &&
                                    (num_streams >= 2 && num_streams <= kMaxPlainMultiStreams);
        for (int s = 0; s < num_streams && fused_multi_sconv_kv; ++s) {
            if (counts[s] != 1) fused_multi_sconv_kv = false;
        }
        if (fused_multi_sconv_kv) {
            ops::SconvKvWriteMultiArgs skw{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                float* v_conv = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
                skw.k_raw[s] = d_k_raw_ + roff * KV;
                skw.v_raw[s] = d_v_raw_ + roff * KV;
                skw.k_state[s] = v_conv + 6 * C;
                skw.v_state[s] = v_conv + 6 * C + 3 * KV;
                skw.k_dyn[s] = vs.is_global ? (d_k_dyn_ + roff * KVH * 4) : nullptr;
                skw.v_dyn[s] = vs.is_global ? (d_v_dyn_ + roff * KVH * 4) : nullptr;
                skw.swa_ring[s] = vs.is_global ? nullptr : swa_rings_s[s];
                skw.block_table[s] = vs.is_global ? d_block_table_multi_[s] : nullptr;
                skw.meta[s] = nullptr;
                skw.pos0[s] = pos0s[s];
            }
            ops::launch_sconv_kv_write_multi_decode1(
                skw, num_streams,
                reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                vs.is_global ? global_kv_slab : nullptr,
                vs.is_global ? 1 : 0,
                vs.is_global ? vs.global_visit_idx : vs.local_visit_idx,
                cfg_.num_global_visits, WIN, KVH, cfg_.qk_l2_clip_threshold, EPS,
                stream, vs.is_global ? host_kv_slab : nullptr, vs.is_global ? vram_blocks : 0, kv_is_k4v4);
        } else
#else
        constexpr bool fused_multi_sconv_kv = false;
#endif
        if (fuse_kv) {
            // K and V ShortConv (+ optional raw-input save) of all streams in one launch; same math as the loop below.
            SconvMultiArgs ka{}, va{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                float* v_conv = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
                bf16_t* v_saved = (save_rewind && s < 4 && d_verify_sconv_x_multi_[s])
                                      ? (d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV))
                                      : nullptr;
                ka.x[s] = d_k_raw_ + roff * KV;
                ka.state[s] = v_conv + 6 * C;
                ka.dyn[s] = vs.is_global ? d_k_dyn_ + roff * KVH * 4 : nullptr;
                ka.out[s] = d_k_conv_ + roff * KV;
                ka.save[s] = v_saved ? (v_saved + 2ULL * kMaxVerifyPerSeq * C) : nullptr;
                ka.rows[s] = counts[s];
                va.x[s] = d_v_raw_ + roff * KV;
                va.state[s] = v_conv + 6 * C + 3 * KV;
                va.dyn[s] = vs.is_global ? d_v_dyn_ + roff * KVH * 4 : nullptr;
                va.out[s] = d_v_conv_ + roff * KV;
                va.save[s] = v_saved ? (v_saved + 2ULL * kMaxVerifyPerSeq * C + kMaxVerifyPerSeq * KV) : nullptr;
                va.rows[s] = counts[s];
            }
            launch_sconv_multi(ka, &va, reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                               reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                               num_streams, KVH, KV, 0, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* v_conv = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            float* k_conv_st = v_conv + 6 * C;
            float* v_conv_st = v_conv + 6 * C + 3 * KV;
            if (save_rewind && s < 4 && d_verify_sconv_x_multi_[s]) {
                bf16_t* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
                ops::memcpy_d2d_async(v_saved + 2ULL * kMaxVerifyPerSeq * C, d_k_raw_ + roff * KV,
                                static_cast<size_t>(ns) * KV * sizeof(bf16_t), stream);
                ops::memcpy_d2d_async(v_saved + 2ULL * kMaxVerifyPerSeq * C + kMaxVerifyPerSeq * KV, d_v_raw_ + roff * KV,
                                static_cast<size_t>(ns) * KV * sizeof(bf16_t), stream);
            }

            if (vs.is_global) {
                launch_sconv_batch(d_k_raw_ + roff * KV, k_conv_st,
                                   reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                   d_k_dyn_ + roff * KVH * 4, nullptr, nullptr,
                                   d_k_conv_ + roff * KV, ns, KVH, KV, 0, stream);
                launch_sconv_batch(d_v_raw_ + roff * KV, v_conv_st,
                                   reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                   d_v_dyn_ + roff * KVH * 4, nullptr, nullptr,
                                   d_v_conv_ + roff * KV, ns, KVH, KV, 0, stream);
            } else {
                launch_sconv_batch(d_k_raw_ + roff * KV, k_conv_st,
                                   reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_k_conv_ + roff * KV, ns, KVH, KV, 0, stream);
                launch_sconv_batch(d_v_raw_ + roff * KV, v_conv_st,
                                   reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_v_conv_ + roff * KV, ns, KVH, KV, 0, stream);
            }
        }

        mark(MultiProf::kStreamKvSconv);
        hrows(v, 0, d_k_conv_, static_cast<size_t>(KV) * 2);
        hrows(v, 1, d_v_conv_, static_cast<size_t>(KV) * 2);
        // Rel table + KV write + Attention (split per stream 0..num_streams-1)
        const auto* q_scale = reinterpret_cast<const bf16_t*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const bf16_t*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const bf16_t*>(lw.rel_logits_proj->ptr);

        if (!vs.is_global && !fused_multi_sconv_kv) {
            launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
        }
        mark(MultiProf::kKvWriteLocal);
        if (!vs.is_global) hrows(v, 2, d_swa_chunk_kv_, swa_tok_bytes);
        if (fuse_rel) {
            RelMultiArgs ra{};
            ra.num_streams = num_streams;
            for (int s = 0; s < num_streams; ++s) {
                ra.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                ra.pos0[s] = pos0s[s];
                ra.row_off[s] = row_offs[s];
            }
            launch_rel_table_multi(d_rel_raw_, rel_scale, rel_proj, ra, rows, d_rel_tab_, H, DREL, REXT,
                                   vs.is_global ? 1 : 0, cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                   cfg_.log_scaling_alpha, stream);
        }
        // Local (SWA) attention of all streams in one launch (each stream <= 8 rows; same kernel body).
        bool local_attn_fused = fuse_attn && !vs.is_global;
        for (int s = 0; s < num_streams; ++s) local_attn_fused = local_attn_fused && counts[s] <= 8;
        if (local_attn_fused) {
            AttnLocalMultiArgs la{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                la.q_raw[s] = d_q_raw_ + roff * Q;
                la.rel_tab[s] = d_rel_tab_ + roff * H * REXT;
                la.sink[s] = d_sink_buf_ + roff * H;
                la.gate[s] = d_gate_buf_ + roff * Q;
                la.ring[s] = swa_rings_s[s];
                la.chunk[s] = fused_multi_sconv_kv ? nullptr : (d_swa_chunk_kv_ + roff * swa_tok_bytes);
                la.out[s] = d_attn_out_ + roff * Q;
                la.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                la.pos0[s] = pos0s[s];
                la.rows[s] = counts[s];
            }
            launch_attn_k8v4_local_multi(la, num_streams, q_scale, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                         cfg_.log_scaling_alpha, kv_is_k4v4, stream);
        }

        if (!fuse_rel) {
            for (int s = 0; s < num_streams; ++s) {
                const int ns = counts[s];
                const int pos0_s = pos0s[s];
                const size_t roff = static_cast<size_t>(row_offs[s]);
                const DecodeStepMeta* v_meta_s = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                launch_rel_table_prefill(d_rel_raw_ + roff * H * DREL, rel_scale, rel_proj, pos0_s,
                                         d_rel_tab_ + roff * H * REXT,
                                         ns, H, DREL, REXT, vs.is_global ? 1 : 0,
                                         cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                         stream, v_meta_s);
                mark(MultiProf::kStreamRel);
            }
        }
        if (vs.is_global) {
            // Split global KV write and global attention into separate loops so Metal concurrent encoding
            // overlaps all 4..8 streams' global attention + split-K merges across all 20 GPU cores!
            if (!fused_multi_sconv_kv) {
                for (int s = 0; s < num_streams; ++s) {
                    const int ns = counts[s];
                    const int pos0_s = pos0s[s];
                    const size_t roff = static_cast<size_t>(row_offs[s]);
                    const DecodeStepMeta* v_meta_s = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                    launch_kv_write_paged_k8v4_prefill(d_k_conv_ + roff * KV, d_v_conv_ + roff * KV,
                                                       global_kv_slab, d_block_table_multi_[s],
                                                       pos0_s, ns, vs.global_visit_idx, cfg_.num_global_visits,
                                                       KVH, cfg_.qk_l2_clip_threshold, EPS, stream,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4, v_meta_s);
                }
            }
#if defined(INK4060_BACKEND_METAL)
            bool all_global_rows_1 = (num_streams >= 1 && num_streams <= kMaxPlainMultiStreams);
            for (int s = 0; s < num_streams && all_global_rows_1; ++s) {
                if (counts[s] != 1) all_global_rows_1 = false;
            }
            if (all_global_rows_1) {
                ops::AttnGlobalMultiArgs ga{};
                for (int s = 0; s < num_streams; ++s) {
                    const size_t roff = static_cast<size_t>(row_offs[s]);
                    ga.q_raw[s] = d_q_raw_ + roff * Q;
                    ga.rel_tab[s] = d_rel_tab_ + roff * H * REXT;
                    ga.sink[s] = d_sink_buf_ + roff * H;
                    ga.gate[s] = d_gate_buf_ + roff * Q;
                    ga.block_table[s] = d_block_table_multi_[s];
                    ga.out[s] = d_attn_out_ + roff * Q;
                    ga.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                    ga.pos0[s] = pos0s[s];
                    ga.rows[s] = counts[s];
                }
                ops::launch_attn_global_multi_decode1(
                    ga, num_streams, q_scale, global_kv_slab, d_attn_part_o_, d_attn_part_ml_,
                    vs.global_visit_idx, cfg_.num_global_visits, H, KVH, REXT,
                    cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                    stream, host_kv_slab, vram_blocks, kv_is_k4v4);
            } else
#endif
            for (int s = 0; s < num_streams; ++s) {
                const int ns = counts[s];
                const int pos0_s = pos0s[s];
                const size_t roff = static_cast<size_t>(row_offs[s]);
                const DecodeStepMeta* v_meta_s = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
#if defined(INK4060_BACKEND_METAL)
                if (use_verify_meta || (ns <= 8 && (ns == 1 || (pos0_s + ns) >= 256))) {
#else
                if (use_verify_meta || (ns <= 8 && (pos0_s + ns) >= 256)) {
#endif
                    launch_attn_k8v4_global_verify_split(d_q_raw_ + roff * Q, q_scale,
                                                         d_rel_tab_ + roff * H * REXT,
                                                         d_sink_buf_ + roff * H,
                                                         d_gate_buf_ + roff * Q,
                                                         global_kv_slab, d_block_table_multi_[s],
                                                         d_attn_part_o_, d_attn_part_ml_,
                                                         d_attn_out_ + roff * Q,
                                                         pos0_s, ns, vs.global_visit_idx, cfg_.num_global_visits,
                                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                                         cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                                         host_kv_slab, vram_blocks, kv_is_k4v4, v_meta_s);
                } else {
                    launch_attn_k8v4_prefill(d_q_raw_ + roff * Q, q_scale,
                                             d_rel_tab_ + roff * H * REXT,
                                             d_sink_buf_ + roff * H,
                                             d_gate_buf_ + roff * Q,
                                             global_kv_slab, d_block_table_multi_[s], nullptr,
                                             d_attn_out_ + roff * Q,
                                             pos0_s, ns, 1, vs.global_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                             cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                             host_kv_slab, vram_blocks, kv_is_k4v4, nullptr);
                }
            }
        } else {
            for (int s = 0; s < num_streams; ++s) {
                const int ns = counts[s];
                const int pos0_s = pos0s[s];
                const size_t roff = static_cast<size_t>(row_offs[s]);
                const DecodeStepMeta* v_meta_s = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                uint8_t* swa_chunk_s = fused_multi_sconv_kv ? nullptr : (d_swa_chunk_kv_ + roff * swa_tok_bytes);
                if (!local_attn_fused)
                launch_attn_k8v4_prefill(d_q_raw_ + roff * Q, q_scale,
                                         d_rel_tab_ + roff * H * REXT,
                                         d_sink_buf_ + roff * H,
                                         d_gate_buf_ + roff * Q,
                                         swa_rings_s[s], nullptr, swa_chunk_s,
                                         d_attn_out_ + roff * Q,
                                         pos0_s, ns, 0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                         cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                         nullptr, 0, kv_is_k4v4, v_meta_s);
                if (!fused_multi_sconv_kv) {
                    launch_swa_commit_chunk_k8v4(swa_chunk_s, swa_rings_s[s], pos0_s, ns,
                                                 vs.local_visit_idx, WIN, KVH, stream, kv_is_k4v4, v_meta_s);
                }
            }
        }

        mark(MultiProf::kStreamAttn);
        hrows(v, 3, d_rel_tab_, static_cast<size_t>(H) * REXT * 2);
        hrows(v, 4, d_attn_out_, static_cast<size_t>(Q) * 2);
        if (!vs.is_global && d_hash_ && num_streams <= 4) {
            const void* rp[4] = {};
            for (int s = 0; s < num_streams; ++s)
                rp[s] = swa_rings_s[s] + static_cast<size_t>(vs.local_visit_idx) * WIN * swa_tok_bytes;
            hslots(v, 9, rp, static_cast<size_t>(WIN) * swa_tok_bytes);
        }
        // Fused Output projection across all `rows`
        launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream);
        mark(MultiProf::kDense);
        if (fuse_ao) {
            SconvMultiArgs aa{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                aa.x[s] = d_proj_out_ + roff * C;
                aa.state[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
                aa.base[s] = (pos_in_blk == 0) ? nullptr : (d_partial_bf16_ + roff * C);
                aa.resid[s] = d_resid_fp32_ + roff * C;
                aa.save[s] = (save_rewind && s < 4 && d_verify_sconv_x_multi_[s])
                                 ? (d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV))
                                 : nullptr;
                aa.rows[s] = counts[s];
            }
            launch_sconv_multi(aa, nullptr, reinterpret_cast<const bf16_t*>(lw.attn_sconv_w->ptr), nullptr,
                               num_streams, 0, C, 1, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* attn_conv_st = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            if (save_rewind && s < 4 && d_verify_sconv_x_multi_[s]) {
                bf16_t* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
                ops::memcpy_d2d_async(v_saved, d_proj_out_ + roff * C,
                                static_cast<size_t>(ns) * C * sizeof(bf16_t), stream);
            }
            const bf16_t* sconv_base = (pos_in_blk == 0) ? nullptr : (d_partial_bf16_ + roff * C);
            launch_sconv_batch(d_proj_out_ + roff * C, attn_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.attn_sconv_w->ptr),
                               nullptr, sconv_base, d_resid_fp32_ + roff * C, nullptr, ns, 0, C, 1, stream);
        }

        mark(MultiProf::kStreamAttnSconv);
        hrows(v, 5, d_resid_fp32_, static_cast<size_t>(C) * 4);
        // Pre-MLP Block AttnRes `ar` across all `rows`
        AttnResBlocks mlp_arb{};
        const int mlp_n_blocks = blk_idx + 1;
        for (int b = 0; b < mlp_n_blocks; ++b) mlp_arb.ptr[b] = d_blocks_[b];
#if defined(INK4060_BACKEND_METAL)
        if (!vs.uses_controller) {
            launch_attn_res_ar_norm(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                                    reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                                    reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr), nullptr, nullptr,
                                    d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
        } else {
            launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                               reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                               d_ar_out_, 1, rows, C, EPS, stream);
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate_norm(d_ar_out_, d_msg_single_,
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.down->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.forget->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.gain->ptr),
                                  reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr),
                                  d_zeta_, d_gated_tmp_, d_uq_, rows, C, RANK, EPS, stream, d_ctrl_in_);
        }

        mark(MultiProf::kPreMlp);
        // Fused MoE Router + Top-K + Experts across all `rows` (pools expert weights across all active streams!)
        if (E <= 128) {
            launch_router_topk_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                                    cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                                    d_router_scores_, d_moe_pick_, d_moe_wts_,
                                    rows, E, C, KTOP, cfg_.route_scale, stream);
        } else {
            launch_rowdot_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                               nullptr, d_router_scores_, rows, E, C, 1, stream);
            launch_moe_topk(d_router_scores_,
                            cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                            d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
        }
#else
        launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                           reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                           d_ar_out_, 1, rows, C, EPS, stream);

        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            launch_loop_gate(d_ar_out_, d_msg_single_,
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.down->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.forget->ptr),
                             reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.gain->ptr),
                             d_zeta_, d_ar_out_, rows, C, RANK, EPS, stream, d_ctrl_in_);
        }
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr),
                             d_uq_, rows, C, EPS, stream);

        mark(MultiProf::kPreMlp);
        // Fused MoE Router + Top-K + Experts across all `rows` (pools expert weights across all active streams!)
        launch_rowdot_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                           nullptr, d_router_scores_, rows, E, C, 1, stream);
        launch_moe_topk(d_router_scores_,
                        cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                        d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
#endif
        if (d_moe_trace_) trace_moe_pick(v, rows, stream);
        mark(MultiProf::kRouter);

        const QuantType moe_qt = lw.moe_w13->meta.qtype;
        if (rows > 16) {
            // Prefill-sized multi-stream batch: use tile=64 so items <= (rows*KTOP+63)/64 + E <= MAX_ITEMS
            // and dispatch the BM64 prefill MoE kernels (mirrors enqueue_48_visits).
            launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                            rows, KTOP, E, 64, stream);
            const int max_items = std::min(rows * KTOP, (rows * KTOP + 63) / 64 + E);
            if (moe_qt == QuantType::NVFP4) {
                launch_moe_nvfp4_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (moe_qt == QuantType::MXFP8) {
                launch_moe_mxfp8_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_mxfp8_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    d_moe_w2_, max_items, C, M, stream);
            } else {
                launch_moe_nf3_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
        } else {
        launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                        rows, KTOP, E, 16, stream);
        // Items hold <= 16 rows (plan tile 16). Above 16 rows an expert can need several items, so the grid
        // bound is E + ceil(rows * KTOP / 16) (identical to min(rows * KTOP, E) for rows <= 16).
        const int max_items = std::min(rows * KTOP, E + (rows * KTOP + 15) / 16);
        if (moe_qt == QuantType::NVFP4) {
            if (moe_use_m16(rows)) {
                launch_moe_nvfp4_w13_swiglu_m16(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_m16(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (rows >= 16 && !moe16_use_verify()) {
                launch_moe_nvfp4_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else {
                launch_moe_nvfp4_w13_swiglu_verify(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nvfp4_w2_verify(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
        } else if (moe_qt == QuantType::MXFP8) {
            launch_moe_mxfp8_w13_swiglu_prefill(
                d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
            launch_moe_mxfp8_w2_prefill(
                d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                d_moe_w2_, max_items, C, M, stream);
        } else {
            if (moe_use_m16(rows)) {
                launch_moe_nf3_w13_swiglu_m16(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_m16(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else if (rows >= 16 && !moe16_use_verify()) {
                launch_moe_nf3_w13_swiglu_prefill(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_prefill(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            } else {
                launch_moe_nf3_w13_swiglu_verify(
                    d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                    lw.moe_w13->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                    d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_nf3_w2_verify(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
        }
        }
        if (mprof_) {
            const bool nf3 = (moe_qt != QuantType::NVFP4 && moe_qt != QuantType::MXFP8);
            mprof_->note_items(nf3 ? 1 : 0, d_moe_item_count_, stream);
            mark(nf3 ? MultiProf::kMoeNf3 : MultiProf::kMoe);
        }
        // mlp_sconv (mode 2) split per stream 0..num_streams-1
        bf16_t* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks))
                                     ? d_blocks_[blk_idx + 1]
                                     : d_partial_bf16_;
#if defined(INK4060_BACKEND_METAL)
        if (fuse_mlp && rows <= 16 && !d_hash_) {
            ops::MoeCombineSconvMultiArgs ma{};
            for (int s = 0; s < num_streams; ++s) {
                ma.row_offs[s] = row_offs[s];
                ma.counts[s] = counts[s];
                ma.state[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride + 3 * C;
                ma.save[s] = (save_rewind && s < 4 && d_verify_sconv_x_multi_[s])
                                 ? (d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV) +
                                    kMaxVerifyPerSeq * C)
                                 : nullptr;
            }
            launch_moe_combine_sconv_multi(
                d_moe_w2_, d_moe_pick_, d_moe_wts_,
                reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                d_resid_fp32_, mlp_dst, ma, num_streams, KTOP, C, stream);
            mark(MultiProf::kCombine);
        } else {
#endif
        launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream);

        mark(MultiProf::kCombine);
        hrows(v, 6, d_moe_out_, static_cast<size_t>(C) * 2);
        if (fuse_mlp) {
            SconvMultiArgs ma{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                ma.x[s] = d_moe_out_ + roff * C;
                ma.state[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride + 3 * C;
                ma.resid[s] = d_resid_fp32_ + roff * C;
                ma.out[s] = mlp_dst + roff * C;
                ma.save[s] = (save_rewind && s < 4 && d_verify_sconv_x_multi_[s])
                                 ? (d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV) +
                                    kMaxVerifyPerSeq * C)
                                 : nullptr;
                ma.rows[s] = counts[s];
            }
            launch_sconv_multi(ma, nullptr, reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr), nullptr,
                               num_streams, 0, C, 2, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* mlp_conv_st = conv_base_s[s] + static_cast<size_t>(v) * conv_stride + 3 * C;
            if (save_rewind && s < 4 && d_verify_sconv_x_multi_[s]) {
                bf16_t* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
                ops::memcpy_d2d_async(v_saved + kMaxVerifyPerSeq * C, d_moe_out_ + roff * C,
                                static_cast<size_t>(ns) * C * sizeof(bf16_t), stream);
            }
            launch_sconv_batch(d_moe_out_ + roff * C, mlp_conv_st,
                               reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                               nullptr, nullptr, d_resid_fp32_ + roff * C,
                               mlp_dst + roff * C, ns, 0, C, 2, stream);
        }
#if defined(INK4060_BACKEND_METAL)
        }
#endif
        hrows(v, 7, mlp_dst, static_cast<size_t>(C) * 2);
        if (d_hash_ && num_streams <= 4) {
            const void* cp[4] = {};
            for (int s = 0; s < num_streams; ++s) cp[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            hslots(v, 8, cp, (6ULL * C + 6ULL * KV) * sizeof(float));
        }
    }

    mark(MultiProf::kStreamMlpSconv);
    // 2. Final output AttnRes + Norm + optional Tap 48 capture + Fused Unembed + Softcap + Top-1 across `rows`
    AttnResBlocks fin_arb{};
    const int fin_n = std::min(8, max_phys_blocks);
    for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b];
#if defined(INK4060_BACKEND_METAL)
    launch_attn_res_ar_norm(fin_arb, fin_n, d_partial_bf16_, 1,
                            reinterpret_cast<const float*>(t_output_query_->ptr),
                            reinterpret_cast<const bf16_t*>(t_final_norm_->ptr), nullptr, nullptr,
                            d_uq_, nullptr, nullptr, 1, rows, C, EPS, stream);
#else
    launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_, 1,
                       reinterpret_cast<const float*>(t_output_query_->ptr),
                       d_ar_out_, 1, rows, C, EPS, stream);
    launch_rms_norm_bf16(nullptr, d_ar_out_,
                         reinterpret_cast<const bf16_t*>(t_final_norm_->ptr),
                         d_uq_, rows, C, EPS, stream);
#endif
    if (collect_taps && d_tap_buf_) {
        launch_dspark_scatter_tap(d_uq_, d_tap_buf_, rows, 3, 4, C, stream);
        hrows(num_visits, 0, d_tap_buf_, 4ULL * C * 2);
    }
    const bf16_t* unembed_in = d_uq_;
    int unembed_rows = rows;
    if (logits_last_row_only) {
        // Gather each stream's final token hidden state into dead d_blocks_[0] (<= 4 rows, 0 extra VRAM).
        for (int s = 0; s < num_streams; ++s) {
            const size_t last_row = static_cast<size_t>(row_offs[s] + counts[s] - 1);
            ops::memcpy_d2d_async(d_blocks_[0] + static_cast<size_t>(s) * C,
                                  d_uq_ + last_row * C,
                                  static_cast<size_t>(C) * sizeof(bf16_t), stream);
        }
        unembed_in = d_blocks_[0];
        unembed_rows = num_streams;
    }
    launch_linear(unembed_in, t_unembed_, nullptr, d_verify_logits_, unembed_rows, VOCAB, C, stream);
    if (cfg_.final_logit_softcapping > 0.0f) {
        launch_softcap_fp32(d_verify_logits_, static_cast<int64_t>(unembed_rows) * VOCAB,
                            cfg_.final_logit_softcapping, stream);
    }
    launch_top1_fp32(d_verify_logits_, VOCAB, VOCAB, unembed_rows, d_verify_top1_val_, d_verify_top1_id_, stream);
    mark(MultiProf::kFinal);
}

// INK4060_HASH_TRACE: binary records. Marker: int32 -1, int32 run. Round: int32 round, int32 slot_key,
// int32 num_streams, int32 tokens[16], int32 top1[16], uint64 hashes[kHashSlots].
// INK4060_MULTI_VERIFY_GRAPH: 1 (default) replays a CUDA graph for 4x4-row multi verify rounds; 0 runs them eagerly
// with device step meta; 2 runs them eagerly with host positions (as the non-graph path).
static int multi_verify_graph_mode() {
    static const int v = [] {
        const char* e = std::getenv("INK4060_MULTI_VERIFY_GRAPH");
        return e ? std::atoi(e) : 1;
    }();
    return v;
}

static FILE* hash_trace_file() {
    static FILE* f = [] () -> FILE* {
        const char* e = std::getenv("INK4060_HASH_TRACE");
        return (e && e[0]) ? std::fopen(e, "wb") : nullptr;
    }();
    return f;
}

void hash_trace_mark(int run) {
    if (FILE* f = hash_trace_file()) {
        const int32_t rec[2] = {-1, run};
        std::fwrite(rec, sizeof(rec), 1, f);
        std::fflush(f);
    }
}

bool ModelRunner::verify_block_multi(VerifyStreamSlice* slices,
                                     int num_streams,
                                     std::string* err) {
    // INK4060_POISON=<byte>: diagnostic. Fill the runner scratch with this byte before every joint verify, so
    // that any read of memory not written in this round changes the output.
    static const int poison = [] {
        const char* e = std::getenv("INK4060_POISON");
        return e ? std::atoi(e) : -1;
    }();
    if (poison >= 0) ops::memset_async(scratch_slab_, poison & 0xff, scratch_bytes_, stream_);
    if (!rcfg_.enable_dspark || !d_tap_buf_ || !d_swa_backup_multi_[0] ||
        !d_verify_sconv_x_multi_[0] || !d_verify_logits_) {
        if (err) *err = "ModelRunner::verify_block_multi requires RunnerConfig::enable_dspark = true";
        return false;
    }
    if (num_streams <= 0 || num_streams > 4) {
        if (err) *err = "ModelRunner::verify_block_multi requires 1 <= num_streams <= 4";
        return false;
    }
    if (num_streams == 1) {
        return verify_block(*slices[0].seq, slices[0].tokens, slices[0].count, slices[0].sp,
                            slices[0].draft_probs, slices[0].out_accepted_kv_count, slices[0].out_emitted_tokens, err);
    }
    RoundProfiler::Clock::time_point prof_t0{};
    if (rprof_) prof_t0 = RoundProfiler::Clock::now();
    ProfPostTimer prof_post{rprof_};

    int counts[4] = {};
    int pos0s[4] = {};
    int target_totals[4] = {};
    int row_offs[4] = {};
    int total_rows = 0;
    ActiveLocalSlot* slots[4] = {};
    bool all_count_le4 = true;

    for (int s = 0; s < num_streams; ++s) {
        if (!slices[s].seq || slices[s].count <= 0 || slices[s].count > 8) {
            if (err) *err = "ModelRunner::verify_block_multi: invalid slice count";
            return false;
        }
        counts[s] = slices[s].count;
        if (counts[s] > kMaxMultiRowsPerStream) all_count_le4 = false;
        row_offs[s] = total_rows;
        total_rows += counts[s];
        pos0s[s] = slices[s].seq->num_tokens;
        target_totals[s] = pos0s[s] + counts[s];
        if (target_totals[s] > rcfg_.max_seq_len) {
            if (err) *err = "Sequence length exceeds RunnerConfig::max_seq_len";
            return false;
        }
        if (!ensure_seq_blocks(*slices[s].seq, target_totals[s])) {
            if (err) *err = "DynamicKvPool exhausted during verify_block_multi";
            return false;
        }
        slots[s] = slices[s].seq->pin_active_slot(*kv_pool_);
    }
    if (total_rows > kMaxMultiVerifyRows) {
        if (err) *err = "ModelRunner::verify_block_multi requires total_rows <= kMaxMultiVerifyRows";
        return false;
    }

    // Check that all streams pinned distinct physical resident slots.
    // Multi buffers are indexed by stream index s (0..3); only the 2-bit-per-slot CUDA Graph key requires slot_id < 4.
    bool distinct_slots = true;
    bool graph_slot_ok = true;
    int slot_key = num_streams << 8;
    for (int s = 0; s < num_streams; ++s) {
        if (!slots[s] || slots[s]->slot_id < 0 || slots[s]->slot_id >= kMaxPlainMultiStreams) {
            distinct_slots = false;
            break;
        }
        if (slots[s]->slot_id >= 4) {
            graph_slot_ok = false;
        } else {
            slot_key |= ((slots[s]->slot_id & 3) << (2 * s));
        }
        for (int j = 0; j < s; ++j) {
            if (slots[s] == slots[j]) { distinct_slots = false; break; }
        }
    }
    if (!distinct_slots) {
        for (int s = 0; s < num_streams; ++s) {
            if (!verify_block(*slices[s].seq, slices[s].tokens, slices[s].count, slices[s].sp,
                              slices[s].draft_probs, slices[s].out_accepted_kv_count, slices[s].out_emitted_tokens, err)) {
                return false;
            }
        }
        return true;
    }

    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();

    // 1. Upload step meta, block tables, and stacked embeddings [total_rows, C]
    int32_t combined_tokens[kMaxMultiVerifyRows];
    for (int s = 0; s < num_streams; ++s) {
        h_meta_stage_[s].pos = pos0s[s];
        h_meta_stage_[s].seq_len = target_totals[s];
        ops::memcpy_h2d_async(d_step_meta_multi_[s], &h_meta_stage_[s], sizeof(DecodeStepMeta), stream_);
        const int nblk = static_cast<int>(slices[s].seq->global_blocks.size());
        if (nblk > 0) {
            int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
            std::memcpy(h_bt, slices[s].seq->global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
            ops::memcpy_h2d_async(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t), stream_);
        }
        for (int i = 0; i < counts[s]; ++i) {
            combined_tokens[row_offs[s] + i] = slices[s].tokens[i];
        }
    }
    lookup_embed_to_device(combined_tokens, total_rows, stream_);

    // 2. Snapshot ShortConv + SWA rings for all slots + Fused 48-visit target verification via WDDM CUDA Graph!
    if (hash_trace_file() && !d_hash_) {
        d_hash_ = static_cast<unsigned long long*>(ops::alloc_device(kHashSlots * sizeof(unsigned long long)));
        h_hash_ = static_cast<unsigned long long*>(std::calloc(kHashSlots, sizeof(unsigned long long)));
    }
    auto enqueue_multi_body = [&](bool use_meta) {
        if (d_hash_) {
            ops::memset_async(d_hash_, 0, kHashSlots * sizeof(unsigned long long), stream_);
            static const int start_mask = [] {
                const char* e = std::getenv("INK4060_HASH_SITES");
                return e ? std::atoi(e) : 0x1fff;
            }();
            if (start_mask & (1 << 13)) {
                // Persistent per-slot state at round start (written by earlier rounds, rewinds and restores).
                HashJob4 jc{}, jr{};
                const size_t ring_bytes = kv_pool_->layout().local_ring_full_bytes();
                for (int s = 0; s < num_streams; ++s) {
                    jc.p[s] = slots[s]->conv_state_vram;
                    jc.bytes[s] = cfg_.conv_state_bytes_total();
                    jr.p[s] = slots[s]->swa_rings_vram;
                    jr.bytes[s] = ring_bytes;
                }
                launch_hash4(jc, num_streams, d_hash_ + (48ULL * kHashSites + 1) * 4, stream_);
                launch_hash4(jr, num_streams, d_hash_ + (48ULL * kHashSites + 2) * 4, stream_);
            }
        }
        for (int s = 0; s < num_streams; ++s) {
            ops::memcpy_d2d_async(slots[s]->conv_backup_vram, slots[s]->conv_state_vram,
                            cfg_.conv_state_bytes_total(), stream_);
            launch_swa_backup_slots(static_cast<const uint8_t*>(slots[s]->swa_rings_vram),
                                    d_swa_backup_multi_[s], pos0s[s], counts[s],
                                    cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                    stream_, kv_is_k4v4, use_meta ? d_step_meta_multi_[s] : nullptr);
        }
        enqueue_48_visits_multi(num_streams, counts, pos0s, slots, stream_, use_meta);
    };

    if (mprof_ && num_streams == 4) {
        // Eager diagnostic round: a spin kernel holds the GPU until all launches are queued, so the
        // per-segment event deltas measure GPU execution, not host launch rate.
        launch_gpu_spin_us(30000, stream_);
        mprof_->begin(stream_);
        enqueue_multi_body(true);
        mprof_->end_round(stream_);
    } else if (rcfg_.use_cuda_graph && graph_slot_ok && !d_moe_trace_ && all_count_le4 && multi_verify_graph_mode() == 1) {
        // Graph key = slot tuple + per-stream row count (1..4), so adaptive draft lengths reuse their graphs.
        int graph_key = slot_key;
        for (int s = 0; s < num_streams; ++s) graph_key |= ((counts[s] - 1) & 7) << (12 + 3 * s);
        static uint64_t s_verify_graph_tick = 0;
        if (!verify_multi_graphs_[graph_key] || !verify_multi_graphs_[graph_key]->is_captured() ||
            verify_multi_graphs_[graph_key]->captured_slot_id() != graph_key) {
            if (!ops::stream_sync(stream_, err)) return false;
            evict_lru_graphs(verify_multi_graphs_, kMaxMultiGraphs, graph_key);
            auto& g = verify_multi_graphs_[graph_key];
            if (!g) g = std::make_unique<DecodeCudaGraph>();
            if (!g->begin_capture(stream_, err)) return false;
            enqueue_multi_body(true);
            if (!g->end_capture(stream_, graph_key, err)) return false;
            if (rprof_) rprof_->note_capture();
        }
        auto& gptr = verify_multi_graphs_[graph_key];
        gptr->lru_tick = ++s_verify_graph_tick;
        prof_launch_begin(rprof_, prof_t0, stream_);
        if (!gptr->launch(stream_, err)) return false;
    } else {
        prof_launch_begin(rprof_, prof_t0, stream_);
        // INK4060_MULTI_VERIFY_GRAPH=0: eager rounds still read positions from the uploaded step meta (the same
        // kernel paths as the graph); the eager default (and =2) passes host positions.
        enqueue_multi_body(multi_verify_graph_mode() == 0 && all_count_le4);
    }
    RoundProfiler::Clock::time_point prof_t1{};
    if (rprof_) {
        rprof_->gpu_end(RoundProfiler::VerifyGpu, stream_);
        prof_t1 = RoundProfiler::Clock::now();
    }

    const int vocab = cfg_.unpadded_vocab_size;
    bool any_temp = false;
    for (int s = 0; s < num_streams; ++s) {
        if (slices[s].sp.temperature > 0.0f) any_temp = true;
    }
    std::vector<float> host_logits;
    if (any_temp) {
        host_logits.resize(static_cast<size_t>(total_rows) * vocab);
        ops::memcpy_d2h_async(host_logits.data(), d_verify_logits_,
                        host_logits.size() * sizeof(float), stream_);
    }
    ops::memcpy_d2h_async(h_verify_top1_ids_, d_verify_top1_id_,
                    static_cast<size_t>(total_rows) * sizeof(int32_t), stream_);
    if (d_hash_) ops::memcpy_d2h_async(h_hash_, d_hash_, kHashSlots * sizeof(unsigned long long), stream_);
    if (!ops::stream_sync(stream_, err)) return false;
    if (d_hash_) {
        static int32_t hash_round = 0;
        int32_t head[3 + 16 + 16] = {};
        head[0] = hash_round++;
        head[1] = slot_key;
        head[2] = num_streams;
        for (int r = 0; r < total_rows && r < 16; ++r) {
            head[3 + r] = combined_tokens[r];
            head[19 + r] = h_verify_top1_ids_[r];
        }
        FILE* f = hash_trace_file();
        std::fwrite(head, sizeof(head), 1, f);
        std::fwrite(h_hash_, sizeof(unsigned long long), kHashSlots, f);
    }
    prof_post.arm(prof_t1);

    // 4. Verify & rewind each sequence slice independently
    for (int s = 0; s < num_streams; ++s) {
        SequenceKvState& seq = *slices[s].seq;
        ActiveLocalSlot* slot = slots[s];
        const int32_t* tokens = slices[s].tokens;
        const int count = counts[s];
        const int row_off = row_offs[s];
        const int pos0 = pos0s[s];
        const int target_total = target_totals[s];
        const SamplingParams& sp = slices[s].sp;
        const auto* draft_probs = slices[s].draft_probs;

        std::vector<int32_t> emitted;
        emitted.reserve(static_cast<size_t>(count));
        int accepted_kv = 1;

        if (sp.temperature <= 0.0f) {
            bool matched_all = true;
            for (int k = 0; k < count - 1; ++k) {
                const int32_t target_pred = h_verify_top1_ids_[row_off + k];
                if (target_pred == tokens[k + 1]) {
                    emitted.push_back(tokens[k + 1]);
                    ++accepted_kv;
                } else {
                    emitted.push_back(target_pred);
                    matched_all = false;
                    break;
                }
            }
            if (matched_all) {
                emitted.push_back(h_verify_top1_ids_[row_off + count - 1]);
            }
        } else {
            std::vector<float> pt;
            std::vector<float> resid;
            bool matched_all = true;
            for (int k = 0; k < count - 1; ++k) {
                const int32_t d_tok = tokens[k + 1];
                compute_sampling_probs(host_logits.data() + static_cast<size_t>(row_off + k) * vocab,
                                       vocab, sp, pt);
                std::mt19937_64 rng(sp.seed ^ (static_cast<uint64_t>(pos0 + k) * 0x9e3779b97f4a7c15ULL));
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);

                const bool valid_tok = (d_tok >= 0 && d_tok < vocab);
                const bool have_q = valid_tok && (draft_probs != nullptr) &&
                                    (static_cast<size_t>(k) < draft_probs->size()) &&
                                    (static_cast<int>((*draft_probs)[k].size()) == vocab);
                const float q_d = have_q ? std::max((*draft_probs)[k][d_tok], 1e-12f) : 1.0f;
                const float p_d = valid_tok ? pt[d_tok] : 0.0f;
                const float accept_prob = have_q ? std::min(1.0f, p_d / q_d) : p_d;
                if (valid_tok && u01(rng) < accept_prob) {
                    emitted.push_back(d_tok);
                    ++accepted_kv;
                } else {
                    double rsum = 0.0;
                    resid.assign(static_cast<size_t>(vocab), 0.0f);
                    const bool have_q_vec = (draft_probs != nullptr) &&
                                            (static_cast<size_t>(k) < draft_probs->size()) &&
                                            (static_cast<int>((*draft_probs)[k].size()) == vocab);
                    for (int i = 0; i < vocab; ++i) {
                        const float pi = pt[i];
                        if (pi <= 0.0f) continue;
                        const float qi = have_q_vec ? (*draft_probs)[k][i] : 0.0f;
                        const float r = std::max(0.0f, pi - qi);
                        resid[i] = r;
                        rsum += r;
                    }
                    int32_t chosen = 0;
                    if (rsum > 1e-12) {
                        const double u = static_cast<double>(u01(rng)) * rsum;
                        double acc = 0.0;
                        for (int i = 0; i < vocab; ++i) {
                            if (resid[i] <= 0.0f) continue;
                            acc += resid[i];
                            if (acc >= u) { chosen = i; break; }
                        }
                    } else {
                        chosen = sample_logits_host(host_logits.data() + static_cast<size_t>(row_off + k) * vocab,
                                                    vocab, sp, static_cast<uint64_t>(pos0 + k));
                    }
                    emitted.push_back(chosen);
                    matched_all = false;
                    break;
                }
            }
            if (matched_all) {
                emitted.push_back(sample_logits_host(host_logits.data() + static_cast<size_t>(row_off + count - 1) * vocab,
                                                     vocab, sp, static_cast<uint64_t>(pos0 + count - 1)));
            }
        }

        seq.num_tokens = target_total;
        slot->current_pos = target_total;
        if (accepted_kv < count) {
            seq.rewind_to(*kv_pool_, pos0 + accepted_kv);
            launch_swa_restore_slots(d_swa_backup_multi_[s], static_cast<uint8_t*>(slot->swa_rings_vram),
                                     pos0, accepted_kv, count,
                                     cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                     stream_, kv_is_k4v4);
            launch_sconv_rewind_from_history(static_cast<float*>(slot->conv_state_vram),
                                             static_cast<const float*>(slot->conv_backup_vram),
                                             d_verify_sconv_x_multi_[s], accepted_kv, 8,
                                             cfg_.num_visits(), cfg_.hidden_size, cfg_.kv_width(),
                                             stream_);
        }
        if (slices[s].out_accepted_kv_count) *slices[s].out_accepted_kv_count = accepted_kv;
        if (slices[s].out_emitted_tokens) *slices[s].out_emitted_tokens = std::move(emitted);
    }
    if (!ops::check_last_error("verify_block_multi rewind launch", err)) return false;
    return true;
}

bool ModelRunner::verify_block_pair(SequenceKvState& seqA,
                                    const int32_t* tokensA,
                                    int countA,
                                    const SamplingParams& spA,
                                    const std::vector<std::vector<float>>* draft_probsA,
                                    int* out_accepted_kv_countA,
                                    std::vector<int32_t>* out_emitted_tokensA,
                                    SequenceKvState& seqB,
                                    const int32_t* tokensB,
                                    int countB,
                                    const SamplingParams& spB,
                                    const std::vector<std::vector<float>>* draft_probsB,
                                    int* out_accepted_kv_countB,
                                    std::vector<int32_t>* out_emitted_tokensB,
                                    std::string* err) {
    VerifyStreamSlice slices[2] = {
        {&seqA, tokensA, countA, spA, draft_probsA, out_accepted_kv_countA, out_emitted_tokensA},
        {&seqB, tokensB, countB, spB, draft_probsB, out_accepted_kv_countB, out_emitted_tokensB},
    };
    return verify_block_multi(slices, 2, err);
}

bool ModelRunner::eval_perplexity(SequenceKvState& seq,
                                  const std::vector<int32_t>& tokens,
                                  double& out_ppl,
                                  double& out_avg_nll,
                                  std::string* err) {
    if (tokens.size() < 2) {
        if (err) *err = "eval_perplexity requires at least 2 tokens";
        return false;
    }
    double sum_nll = 0.0;
    std::vector<float> logits;
    SamplingParams sp{};
    sp.temperature = 0.0f;

    for (size_t i = 0; i + 1 < tokens.size(); ++i) {
        int32_t pred = -1;
        if (!decode_step(seq, tokens[i], sp, &pred, &logits, err)) return false;
        const int32_t target = tokens[i + 1];
        if (target < 0 || target >= static_cast<int32_t>(logits.size())) {
            if (err) *err = "Target token out of range in eval_perplexity";
            return false;
        }
        float mx = logits[0];
        for (float v : logits) mx = std::max(mx, v);
        double sum_exp = 0.0;
        for (float v : logits) sum_exp += std::exp(static_cast<double>(v - mx));
        const double log_prob = static_cast<double>(logits[target] - mx) - std::log(sum_exp);
        sum_nll -= log_prob;
    }
    out_avg_nll = sum_nll / static_cast<double>(tokens.size() - 1);
    out_ppl = std::exp(out_avg_nll);
    return true;
}

bool ModelRunner::profile_forward(SequenceKvState& seq,
                                  const int32_t* tokens,
                                  int rows,
                                  std::string* err) {
    if (rows <= 0 || rows > rcfg_.max_prefill_chunk) {
        if (err) *err = "profile_forward: invalid rows";
        return false;
    }
    ActiveLocalSlot* slot = seq.pin_active_slot(*kv_pool_);
    if (!slot) return false;
    const int pos0 = seq.num_tokens;
    const int target_total = pos0 + rows;
    if (!ensure_seq_blocks(seq, target_total)) return false;

    upload_block_table(seq, stream_);
    lookup_embed_to_device(tokens, rows, stream_);
    const bool use_decode_meta = (rows == 1);
    if (use_decode_meta) {
        h_meta_stage_->pos = pos0;
        h_meta_stage_->seq_len = target_total;
        ops::memcpy_h2d_async(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), stream_);
    }

    DeviceEventHandle ev0 = ops::event_create();
    DeviceEventHandle ev1 = ops::event_create();
    auto measure = [&](double& accum_ms, auto&& fn) {
        ops::event_record(ev0, stream_);
        fn();
        ops::event_record(ev1, stream_);
        ops::event_sync(ev1);
        float ms = 0.0f;
        ops::event_elapsed_ms(ev0, ev1, ms);
        accum_ms += ms;
    };

    double t_ar = 0, t_msg = 0, t_ctrl = 0, t_norm = 0, t_qkv_proj = 0, t_wo = 0;
    double t_sconv = 0, t_rel = 0, t_kv_attn = 0, t_router = 0;
    double t_moe_nvfp4 = 0, t_moe_nf3 = 0, t_moe_mxfp8 = 0, t_moe_plan_comb = 0, t_unembed = 0;

    const int C = cfg_.hidden_size;
    const int Q = cfg_.q_width();
    const int KV = cfg_.kv_width();
    const int H = cfg_.num_attention_heads;
    const int KVH = cfg_.num_key_value_heads;
    const int DREL = cfg_.d_rel;
    const int REXT = cfg_.rel_extent;
    const int E = cfg_.n_routed_experts;
    const int KTOP = cfg_.num_experts_per_tok;
    const int M = cfg_.intermediate_size;
    const int CORE = cfg_.loop.core_end - cfg_.loop.core_start;
    (void)CORE;
    const int RANK = cfg_.loop.gate_rank;
    const int WIN = cfg_.sliding_window_size;
    const int VOCAB = cfg_.unpadded_vocab_size;
    const float EPS = cfg_.rms_norm_eps;

    auto* global_kv_slab = static_cast<uint8_t*>(kv_pool_->global_kv_slab());
    auto* host_kv_slab = static_cast<uint8_t*>(kv_pool_->host_global_kv_slab());
    const int32_t vram_blocks = static_cast<int32_t>(kv_pool_->vram_block_count());
    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();
    auto* swa_rings = static_cast<uint8_t*>(slot->swa_rings_vram);
    auto* conv_base = static_cast<float*>(slot->conv_state_vram);
    const size_t conv_stride = cfg_.conv_state_floats_per_visit();
    const size_t rc = static_cast<size_t>(rows) * C;

    measure(t_norm, [&] {
        launch_rms_norm_bf16(d_embed_in_, nullptr,
                             reinterpret_cast<const bf16_t*>(t_embed_norm_->ptr),
                             d_blocks_[0], rows, C, EPS, stream_);
    });

    const int block_sz = cfg_.n_layers_per_attn_res_block;
    const int core_start_blk = cfg_.loop.core_start / block_sz;
    const int core_blks = (cfg_.loop.core_end - cfg_.loop.core_start) / block_sz;
    const int max_phys_blocks = cfg_.num_hidden_layers / block_sz;

    for (int v = 0; v < cfg_.num_visits(); ++v) {
        const VisitSpec& vs = cfg_.visits[v];
        const LayerWeights& lw = layers_[vs.physical_layer];
        const int blk_idx = vs.physical_layer / block_sz;
        const int pos_in_blk = vs.physical_layer % block_sz;

        if (vs.uses_controller && vs.physical_layer == cfg_.loop.core_start) {
            const int b0 = core_start_blk + 1;
            const int b1 = (core_blks >= 2) ? (core_start_blk + 2) : b0;
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(bf16_t);
            measure(t_msg, [&] {
                ops::memcpy_d2d_async(d_msg_bank0_, d_blocks_[b0], bank_bytes, stream_);
                ops::memcpy_d2d_async(d_msg_bank1_, d_blocks_[b1], bank_bytes, stream_);
            });
        }

        AttnResBlocks arb{};
        int n_blocks = 0;
        const void* part_ptr = nullptr;
        if (v == 0) { n_blocks = 0; part_ptr = d_blocks_[0]; }
        else if (pos_in_blk == 0) {
            n_blocks = blk_idx;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_blocks_[blk_idx];
        } else {
            n_blocks = blk_idx + 1;
            for (int b = 0; b < n_blocks; ++b) arb.ptr[b] = d_blocks_[b];
            part_ptr = d_partial_bf16_;
        }
        const float* attn_q = (vs.physical_layer == 0) ? nullptr
                              : reinterpret_cast<const float*>(t_attn_queries_[vs.physical_layer - 1]->ptr);
        const int nq = vs.is_global ? 3 : 1;
        measure(t_ar, [&] {
            launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream_);
        });

        const bf16_t* uq_ptr = d_uq_;
        const bf16_t* uk_ptr = d_uk_;
        const bf16_t* uv_ptr = d_uv_;
        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;
            const auto* nq_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const bf16_t*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C, d_msg_single_, rows, C, EPS, stream_); });
            measure(t_ctrl, [&] { launch_loop_gate(hq_in, d_msg_single_, reinterpret_cast<const bf16_t*>(lw.ctrl_attn.down->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_attn.forget->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_attn.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
            measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream_); });

            measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C, d_msg_single_, rows, C, EPS, stream_); });
            measure(t_ctrl, [&] { launch_loop_gate(hk_in, d_msg_single_, reinterpret_cast<const bf16_t*>(lw.ctrl_k.down->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_k.forget->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_k.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
            measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream_); });

            measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C, d_msg_single_, rows, C, EPS, stream_); });
            measure(t_ctrl, [&] { launch_loop_gate(hv_in, d_msg_single_, reinterpret_cast<const bf16_t*>(lw.ctrl_v.down->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_v.forget->ptr), reinterpret_cast<const bf16_t*>(lw.ctrl_v.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
            measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream_); });
        } else if (vs.is_global) {
            measure(t_norm, [&] {
                launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const bf16_t*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream_);
                launch_rms_norm_bf16(nullptr, d_ar_out_ + rc, reinterpret_cast<const bf16_t*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream_);
                launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc, reinterpret_cast<const bf16_t*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream_);
            });
        } else {
            measure(t_norm, [&] {
                launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const bf16_t*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream_);
            });
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }

        measure(t_qkv_proj, [&] {
            launch_linear(uq_ptr, lw.wq_du, d_q_raw_, nullptr, rows, Q, C, stream_);
            launch_linear(uk_ptr, lw.wk_dv, d_k_raw_, nullptr, rows, KV, C, stream_);
            launch_linear(uv_ptr, lw.wv_dv, d_v_raw_, nullptr, rows, KV, C, stream_);
            launch_linear(uq_ptr, lw.wr_du, d_rel_raw_, nullptr, rows, H * DREL, C, stream_);
            launch_linear(uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, rows, Q, C, stream_);
            launch_rowdot_bf16(uq_ptr, reinterpret_cast<const bf16_t*>(lw.attn_sink_proj->ptr),
                               d_sink_buf_, nullptr, rows, H, C, 0, stream_);
        });

        float* v_conv = conv_base + static_cast<size_t>(v) * conv_stride;
        float* attn_conv_st = v_conv;
        float* mlp_conv_st = v_conv + 3 * C;
        float* k_conv_st = v_conv + 6 * C;
        float* v_conv_st = v_conv + 6 * C + 3 * KV;

        measure(t_sconv, [&] {
            if (vs.is_global) {
                launch_rowdot_bf16(uk_ptr, reinterpret_cast<const bf16_t*>(lw.k_sconv_proj->ptr),
                                   nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream_);
                launch_rowdot_bf16(uv_ptr, reinterpret_cast<const bf16_t*>(lw.v_sconv_proj->ptr),
                                   nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream_);
                launch_sconv_batch(d_k_raw_, k_conv_st, reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                   d_k_dyn_, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream_);
                launch_sconv_batch(d_v_raw_, v_conv_st, reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                   d_v_dyn_, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream_);
            } else {
                launch_sconv_batch(d_k_raw_, k_conv_st, reinterpret_cast<const bf16_t*>(lw.k_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream_);
                launch_sconv_batch(d_v_raw_, v_conv_st, reinterpret_cast<const bf16_t*>(lw.v_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream_);
            }
        });

        const auto* q_scale = reinterpret_cast<const bf16_t*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const bf16_t*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const bf16_t*>(lw.rel_logits_proj->ptr);

        if (use_decode_meta) {
            measure(t_rel, [&] {
                launch_rel_table_decode_meta(d_rel_raw_, rel_scale, rel_proj, d_step_meta_, d_rel_tab_,
                                             H, DREL, REXT, vs.is_global ? 1 : 0,
                                             cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_);
            });
            measure(t_kv_attn, [&] {
                if (vs.is_global) {
                    launch_kv_write_paged_k8v4_decode_meta(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                           d_step_meta_, vs.global_visit_idx, cfg_.num_global_visits,
                                                           KVH, cfg_.qk_l2_clip_threshold, EPS, stream_,
                                                           host_kv_slab, vram_blocks, kv_is_k4v4);
                    launch_paged_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                       global_kv_slab, d_block_table_, d_step_meta_,
                                                       d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                       vs.global_visit_idx, cfg_.num_global_visits, H, KVH, REXT,
                                                       cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4);
                } else {
                    launch_kv_write_swa_k8v4_decode_meta(d_k_conv_, d_v_conv_, swa_rings, d_step_meta_,
                                                         vs.local_visit_idx, WIN, KVH, cfg_.qk_l2_clip_threshold, EPS, stream_, kv_is_k4v4);
                    launch_swa_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                     swa_rings, d_step_meta_, d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                     vs.local_visit_idx, WIN, H, KVH, REXT, cfg_.qk_l2_clip_threshold, stream_, kv_is_k4v4);
                }
            });
        } else {
            measure(t_rel, [&] {
                launch_rel_table_prefill(d_rel_raw_, rel_scale, rel_proj, pos0, d_rel_tab_,
                                         rows, H, DREL, REXT, vs.is_global ? 1 : 0,
                                         cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_);
            });
            measure(t_kv_attn, [&] {
                if (vs.is_global) {
                    launch_kv_write_paged_k8v4_prefill(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                       pos0, rows, vs.global_visit_idx, cfg_.num_global_visits,
                                                       KVH, cfg_.qk_l2_clip_threshold, EPS, stream_,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4);
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             global_kv_slab, d_block_table_, nullptr, d_attn_out_,
                                             pos0, rows, 1, vs.global_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_,
                                             host_kv_slab, vram_blocks, kv_is_k4v4);
                } else {
                    launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                        cfg_.qk_l2_clip_threshold, EPS, stream_, kv_is_k4v4);
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             swa_rings, nullptr, d_swa_chunk_kv_, d_attn_out_,
                                             pos0, rows, 0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_,
                                             nullptr, 0, kv_is_k4v4);
                    launch_swa_commit_chunk_k8v4(d_swa_chunk_kv_, swa_rings, pos0, rows, vs.local_visit_idx, WIN, KVH, stream_, kv_is_k4v4);
                }
            });
        }

        measure(t_wo, [&] {
            launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream_);
        });
        const bf16_t* sconv_base = (pos_in_blk == 0) ? nullptr : d_partial_bf16_;
        measure(t_sconv, [&] {
            launch_sconv_batch(d_proj_out_, attn_conv_st, reinterpret_cast<const bf16_t*>(lw.attn_sconv_w->ptr),
                               nullptr, sconv_base, d_resid_fp32_, nullptr, rows, 0, C, 1, stream_);
        });

        AttnResBlocks mlp_arb{};
        const int mlp_n_blocks = blk_idx + 1;
        for (int b = 0; b < mlp_n_blocks; ++b) mlp_arb.ptr[b] = d_blocks_[b];
        measure(t_ar, [&] {
            launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                               reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                               d_ar_out_, 1, rows, C, EPS, stream_);
        });
        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            measure(t_msg, [&] {
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                          d_msg_single_, rows, C, EPS, stream_);
            });
            measure(t_ctrl, [&] {
                launch_loop_gate(d_ar_out_, d_msg_single_,
                                 reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.down->ptr),
                                 reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.forget->ptr),
                                 reinterpret_cast<const bf16_t*>(lw.ctrl_mlp.gain->ptr),
                                 d_zeta_, d_ar_out_, rows, C, RANK, EPS, stream_, d_ctrl_in_);
            });
        }
        measure(t_norm, [&] {
            launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const bf16_t*>(lw.mlp_norm->ptr),
                                 d_uq_, rows, C, EPS, stream_);
        });
        measure(t_router, [&] {
            launch_rowdot_bf16(d_uq_, reinterpret_cast<const bf16_t*>(lw.moe_gate_w->ptr),
                               nullptr, d_router_scores_, rows, E, C, 1, stream_);
            launch_moe_topk(d_router_scores_, cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                            d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream_);
        });

        const QuantType moe_qt = lw.moe_w13->meta.qtype;
        double& t_moe = (moe_qt == QuantType::NVFP4) ? t_moe_nvfp4
                        : ((moe_qt == QuantType::MXFP8) ? t_moe_mxfp8 : t_moe_nf3);
        if (rows == 1) {
            measure(t_moe, [&] {
                if (moe_qt == QuantType::NVFP4) {
                    launch_moe_nvfp4_w13_swiglu_decode(d_uq_, d_moe_pick_, lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nvfp4_w2_combine_decode(d_moe_act_, d_moe_pick_, d_moe_wts_, lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, d_moe_out_, KTOP, C, M, stream_);
                } else if (moe_qt == QuantType::MXFP8) {
                    launch_moe_mxfp8_w13_swiglu_decode(d_uq_, d_moe_pick_, lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_mxfp8_w2_combine_decode(d_moe_act_, d_moe_pick_, d_moe_wts_, lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        d_moe_w2_, d_moe_out_, KTOP, C, M, stream_);
                } else {
                    launch_moe_nf3_w13_swiglu_decode(d_uq_, d_moe_pick_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                        lw.moe_w13->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nf3_w2_combine_decode(d_moe_act_, d_moe_pick_, d_moe_wts_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                        lw.moe_w2->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, d_moe_out_, KTOP, C, M, stream_);
                }
            });
        } else if (rows <= (moe16_use_verify() ? 16 : 12)) {
            const int max_items = std::min(rows * KTOP, E);
            measure(t_moe_plan_comb, [&] {
                launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_, rows, KTOP, E, 16, stream_);
            });
            measure(t_moe, [&] {
                if (moe_qt == QuantType::NVFP4) {
                    launch_moe_nvfp4_w13_swiglu_verify(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nvfp4_w2_verify(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, max_items, C, M, stream_);
                } else if (moe_qt == QuantType::MXFP8) {
                    launch_moe_mxfp8_w13_swiglu_prefill(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_mxfp8_w2_prefill(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        d_moe_w2_, max_items, C, M, stream_);
                } else {
                    launch_moe_nf3_w13_swiglu_verify(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                        lw.moe_w13->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nf3_w2_verify(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                        lw.moe_w2->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, max_items, C, M, stream_);
                }
            });
            measure(t_moe_plan_comb, [&] {
                launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream_);
            });
        } else {
            const int max_items = std::min(rows * KTOP, (rows * KTOP + 63) / 64 + E);
            measure(t_moe_plan_comb, [&] {
                launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_, rows, KTOP, E, 64, stream_);
            });
            measure(t_moe, [&] {
                if (moe_qt == QuantType::NVFP4) {
                    launch_moe_nvfp4_w13_swiglu_prefill(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nvfp4_w2_prefill(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, max_items, C, M, stream_);
                } else if (moe_qt == QuantType::MXFP8) {
                    launch_moe_mxfp8_w13_swiglu_prefill(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_mxfp8_w2_prefill(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                        d_moe_w2_, max_items, C, M, stream_);
                } else {
                    launch_moe_nf3_w13_swiglu_prefill(d_uq_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
                        lw.moe_w13->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
                        d_moe_act_, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream_);
                    launch_moe_nf3_w2_prefill(d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                        reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)), reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                        lw.moe_w2->sub_ptr(2), reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                        d_moe_w2_, max_items, C, M, stream_);
                }
            });
            measure(t_moe_plan_comb, [&] {
                launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream_);
            });
        }

        bf16_t* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks)) ? d_blocks_[blk_idx + 1] : d_partial_bf16_;
        measure(t_sconv, [&] {
            launch_sconv_batch(d_moe_out_, mlp_conv_st, reinterpret_cast<const bf16_t*>(lw.mlp_sconv_w->ptr),
                               nullptr, nullptr, d_resid_fp32_, mlp_dst, rows, 0, C, 2, stream_);
        });
    }

    measure(t_unembed, [&] {
        if (rows >= 2 && rows <= 16 && d_verify_logits_) {
            AttnResBlocks fin_arb{};
            const int fin_n = std::min(8, max_phys_blocks);
            for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b];
            launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_, 1,
                               reinterpret_cast<const float*>(t_output_query_->ptr), d_ar_out_, 1, rows, C, EPS, stream_);
            launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const bf16_t*>(t_final_norm_->ptr), d_uq_, rows, C, EPS, stream_);
            launch_linear(d_uq_, t_unembed_, nullptr, d_verify_logits_, rows, VOCAB, C, stream_);
            if (cfg_.final_logit_softcapping > 0.0f) launch_softcap_fp32(d_verify_logits_, static_cast<int64_t>(rows) * VOCAB, cfg_.final_logit_softcapping, stream_);
            launch_top1_fp32(d_verify_logits_, VOCAB, VOCAB, rows, d_verify_top1_val_, d_verify_top1_id_, stream_);
        } else {
            const size_t last_off = static_cast<size_t>(rows - 1) * C;
            AttnResBlocks fin_arb{};
            const int fin_n = std::min(8, max_phys_blocks);
            for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b] + last_off;
            launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_ + last_off, 1,
                               reinterpret_cast<const float*>(t_output_query_->ptr), d_ar_out_, 1, 1, C, EPS, stream_);
            launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const bf16_t*>(t_final_norm_->ptr), d_uq_, 1, C, EPS, stream_);
            launch_linear(d_uq_, t_unembed_, nullptr, d_logits_, 1, VOCAB, C, stream_);
            if (cfg_.final_logit_softcapping > 0.0f) launch_softcap_fp32(d_logits_, VOCAB, cfg_.final_logit_softcapping, stream_);
            launch_top1_fp32(d_logits_, VOCAB, VOCAB, 1, d_top1_val_, d_top1_id_, stream_);
        }
    });

    ops::event_destroy(ev0);
    ops::event_destroy(ev1);
    seq.num_tokens = target_total;
    slot->current_pos = target_total;

    const double tot = t_ar + t_msg + t_ctrl + t_norm + t_qkv_proj + t_wo + t_sconv + t_rel + t_kv_attn + t_router + t_moe_nvfp4 + t_moe_nf3 + t_moe_mxfp8 + t_moe_plan_comb + t_unembed;
    std::printf("\n=== COMPONENT PROFILE (rows=%d, pos0=%d, kv=%s, total=%.2f ms, %.1f tok/s) ===\n",
                rows, pos0, kv_is_k4v4 ? "k4v4" : "k8v4", tot, rows * 1000.0 / tot);
    auto pr = [&](const char* name, double ms) {
        std::printf("  %-18s: %7.2f ms (%5.1f%%)\n", name, ms, 100.0 * ms / tot);
    };
    pr("MoE NVFP4", t_moe_nvfp4);
    if (t_moe_nf3 > 0.0) pr("MoE NF3", t_moe_nf3);
    if (t_moe_mxfp8 > 0.0) pr("MoE MXFP8", t_moe_mxfp8);
    pr("MoE plan+comb", t_moe_plan_comb);
    pr("QKV+Rel+Gate", t_qkv_proj);
    pr("Wo", t_wo);
    pr("KV+Attn", t_kv_attn);
    pr("RelTable", t_rel);
    pr("Controllers", t_ctrl);
    pr("AttnRes ar", t_ar);
    pr("Messages", t_msg);
    pr("Router+TopK", t_router);
    pr("ShortConv", t_sconv);
    pr("RMSNorm", t_norm);
    pr("Unembed+Top1", t_unembed);
    std::fflush(stdout);
    return true;
}

void ModelRunner::compute_sampling_probs(const float* logits, int vocab_size, float temperature, float top_p,
                                         std::vector<float>& out_probs) {
    ink4060::compute_sampling_probs(logits, vocab_size, temperature, top_p, out_probs);
}

void ModelRunner::compute_sampling_probs(const float* logits, int vocab_size, const SamplingParams& sp,
                                         std::vector<float>& out_probs,
                                         const std::unordered_map<int32_t, int>* token_counts) {
    ink4060::compute_sampling_probs(logits, vocab_size, sp, out_probs, token_counts);
}

int32_t ModelRunner::sample_logits_host(const float* logits, int vocab_size, const SamplingParams& sp,
                                        uint64_t step_salt,
                                        const std::unordered_map<int32_t, int>* token_counts) {
    return ink4060::sample_logits_host(logits, vocab_size, sp, step_salt, token_counts);
}

}  // namespace ink4060
