#include "engine/model_runner.hpp"
#include "engine/attn_dump.hpp"
#include "engine/graph_budget.hpp"
#include "engine/spec_scratch.hpp"

#include <optional>
#include <algorithm>
#include <atomic>
#include <chrono>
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
// Decode scope of the row-class switch (INK4060_ROWCLASS16): the switch acts only on launches queued inside it.
namespace {
struct RowclassDecodeScope {
    bool prev;
    explicit RowclassDecodeScope(bool decode) : prev(ink4060::set_rowclass16_decode_scope(decode)) {}
    ~RowclassDecodeScope() { ink4060::set_rowclass16_decode_scope(prev); }
    RowclassDecodeScope(const RowclassDecodeScope&) = delete;
    RowclassDecodeScope& operator=(const RowclassDecodeScope&) = delete;
};
}  // namespace
// Row-class switch (INK4060_ROWCLASS16=1): the m16 kernels for every row count (1..16), as in a 16-row round.
static bool moe_use_m16(int rows) {
    return moe16_mode() == Moe16Mode::M16 && (rows >= moe_m16_min_rows() || ink4060::rowclass16_route());
}
// Smallest row count of a fused verify round whose MoE runs on the tensor-core kernels (m16 or prefill family:
// the same bits); above the largest round when INK4060_MOE16=verify keeps the FP32 kernels for all rows.
static int moe_tc_min_rows() {
    if (moe16_mode() == Moe16Mode::Verify) return ink4060::kSpecMaxRows + 1;
    if (moe16_mode() == Moe16Mode::M16 && ink4060::rowclass16_on()) return 1;   // INK4060_ROWCLASS16: m16 for every row count
    return moe16_mode() == Moe16Mode::M16 ? moe_m16_min_rows() : 16;
}
// Fused verify rounds above this row count run the kernels that select another arithmetic above 16 rows
// (launch_rowdot_bf16, launch_loop_gate) in two halves, so each row keeps the bits of the 16-row round.
// The node-d10 fused small-kernel launches (launch_ar_norm, launch_loop_ctrl_multi) serve rounds up to
// kD10FuseMaxRows rows; above it the reference launches run. Kernels for 17..32 rows with the per-row bits of
// the 16-row launch (node SPEC-K, VerifyRows32Scope) replace both for rounds of 17..32 rows: one launch, fused small
// kernels. INK4060_SPEC_ROWS32=0 keeps the halves (the route without the SPEC-K kernels).
constexpr int kRowClassChunk = 16;
constexpr int kD10FuseMaxRows = 16;
static bool spec_rows32_env() {
    static const bool v = [] {
        const char* e = std::getenv("INK4060_SPEC_ROWS32");
        return !(e && e[0] == '0');
    }();
    return v;
}
static std::atomic<int> g_spec_split_override{-1};
static std::atomic<uint64_t> g_spec_deep_rounds{0};
static std::atomic<uint64_t> g_spec_split_launches{0};
// INK4060_SOLO_FUSED: single-stream verify blocks of 2..8 rows on the body of the fused round (one stream).
static std::atomic<int> g_solo_fused_override{-1};
static std::atomic<uint64_t> g_solo_fused_launches{0};

namespace ink4060 {

namespace {

inline size_t align_up_256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

inline bool check_cuda(cudaError_t ce, const char* what, std::string* err) {
    if (ce == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

// --round-profile helpers (no-ops when the profiler pointer is null)
void prof_launch_begin(RoundProfiler* p, RoundProfiler::Clock::time_point t0, cudaStream_t stream) {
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
        cudaFree(d_moe_trace_);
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
        if (h_pair_embed_stage_) cuda_backend_->free_pinned_ram(h_pair_embed_stage_);
        for (auto& sp : embed_spare_)
            if (sp.buf) cuda_backend_->free_pinned_ram(sp.buf);
        cuda_backend_->free_pinned_ram(h_meta_stage_);
        cuda_backend_->free_pinned_ram(h_top1_id_stage_);
        cuda_backend_->free_pinned_ram(h_verify_top1_ids_);
        cuda_backend_->free_pinned_ram(h_block_table_stage_);
    }
    scratch_slab_ = nullptr;
    scratch_bytes_ = 0;
    h_embed_stage_ = nullptr;
    h_pair_embed_stage_ = nullptr;
    h_pair_block_table_stage_ = nullptr;
    d_pair_x_ = nullptr;
    for (auto& sp : embed_spare_) {
        sp.buf = nullptr;
        sp.tokens.clear();
    }
    embed_hint_[0].clear();
    embed_hint_[1].clear();
    for (auto& evs : pair2_ev_)
        for (auto& ev : evs) {
            if (ev) cudaEventDestroy(ev);
            ev = nullptr;
        }
    if (pair2_stream_) cudaStreamDestroy(pair2_stream_);
    pair2_stream_ = nullptr;
    pair2_mask_ = 0;
    prefill_self_pair_calls_ = false;
    pair2_union_ = Pair2Union{};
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

namespace {
std::atomic<uint64_t> g_moe_pf_batch_pairs{0};
std::atomic<uint64_t> g_pf_pair2_pairs{0};
std::atomic<uint64_t> g_pf_self_pairs{0};
std::atomic<uint64_t> g_embed_pre_hits{0};

// Sizes of the pair prefill scratch (INK4060_MOE_PF_BATCH). One definition for alloc_scratch and for the VRAM
// reserve of the KV pool sizing.
struct PairScratchPlan {
    size_t items2 = 0;     // item capacity of the 2B-row plan
    size_t work = 0;       // 2B-row MoE work area (items, members, count, act, w2); it starts at d_uq_
    size_t stream2 = 0;    // second set of the buffers that live across the visits of a chunk
    size_t keep = 0;       // x (also the MoE output), pick, wts of both streams: live across the other stream's attention part
    size_t taps2 = 0;      // second tap buffer (DSpark); 0 when it fits in the verify rewind buffers
    size_t rewind = 0;     // bytes of the verify rewind buffers (SWA backups + ShortConv inputs of the 4 streams)
    bool usable = false;
};
// The verify rewind buffers are written and read by the launches of one verify_block / verify_block_multi call.
// All launches of the engine are on one CUDA stream and come from one thread, so a pair prefill never runs between
// them: the second tap buffer of the pair prefill uses the same memory when it fits.
size_t verify_rewind_bytes(const InklingConfig& cfg, int multi_drafts) {
    const size_t C = static_cast<size_t>(cfg.hidden_size);
    const size_t KV = static_cast<size_t>(cfg.kv_width());
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    size_t n = 0;
    for (int s = 0; s < 4; ++s) {
        const size_t swa_rows = (s == 0) ? 8 : static_cast<size_t>(multi_drafts + 1);
        n += align_up_256(static_cast<size_t>(cfg.num_local_visits) * swa_rows * KVH * 208ULL);
        n += align_up_256(static_cast<size_t>(cfg.num_visits()) * 8 * (2ULL * C + 2ULL * KV) * sizeof(__nv_bfloat16));
    }
    return n;
}
PairScratchPlan pair_scratch_plan(const InklingConfig& cfg, size_t B, bool enable_dspark, int n_phys_blocks,
                                  int multi_drafts) {
    PairScratchPlan p{};
    const size_t C = static_cast<size_t>(cfg.hidden_size);
    const size_t E = static_cast<size_t>(cfg.n_routed_experts);
    const size_t KTOP = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t M = static_cast<size_t>(cfg.intermediate_size);
    const size_t B2 = 2 * B;
    p.usable = B > 12;
    p.items2 = std::min(B2 * KTOP, (B2 * KTOP + 31) / 32 + E);
    p.work = align_up_256(3 * p.items2 * sizeof(int32_t)) + align_up_256(B2 * KTOP * sizeof(int32_t)) +
             align_up_256(sizeof(int32_t)) + align_up_256(B2 * KTOP * M * sizeof(__nv_bfloat16)) +
             align_up_256(B2 * KTOP * C * sizeof(__nv_bfloat16));
    p.stream2 = static_cast<size_t>(n_phys_blocks + 3) * align_up_256(B * C * sizeof(__nv_bfloat16)) +
                align_up_256(B * C * sizeof(float));
    p.keep = align_up_256(B2 * C * sizeof(__nv_bfloat16)) + align_up_256(B2 * KTOP * sizeof(int32_t)) +
             align_up_256(B2 * KTOP * sizeof(float));
    p.rewind = enable_dspark ? verify_rewind_bytes(cfg, multi_drafts) : 0;
    p.taps2 = enable_dspark ? align_up_256(B * 4ULL * C * sizeof(__nv_bfloat16)) : 0;
    if (p.taps2 <= p.rewind) p.taps2 = 0;
    return p;
}
int scratch_phys_blocks(const InklingConfig& cfg) {
    return std::max(4, std::min(8, cfg.num_hidden_layers / std::max(1, cfg.n_layers_per_attn_res_block)));
}
// Bytes of the phase union of alloc_scratch: (uq, uk, uv) + max(A1, A2, B, C). multi_drafts sizes the verify
// logits of sub-phase C.
size_t phase_union_bytes(const InklingConfig& cfg, size_t B, bool enable_dspark, int multi_drafts) {
    const size_t C = static_cast<size_t>(cfg.hidden_size);
    const size_t Q = static_cast<size_t>(cfg.q_width());
    const size_t KV = static_cast<size_t>(cfg.kv_width());
    const size_t H = static_cast<size_t>(cfg.num_attention_heads);
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    const size_t E = static_cast<size_t>(cfg.n_routed_experts);
    const size_t KTOP = static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t M = static_cast<size_t>(cfg.intermediate_size);
    const size_t VOCAB = static_cast<size_t>(cfg.unpadded_vocab_size);
    const size_t MAX_ITEMS = std::min(B * KTOP, (B * KTOP + 31) / 32 + E);
    auto a = [](size_t b) { return align_up_256(b); };
    const size_t ukv = 3 * a(B * C * sizeof(__nv_bfloat16));
    const size_t a1 = a(3 * B * C * sizeof(float)) + 2 * a(B * C * sizeof(float)) +
                      a(B * static_cast<size_t>(cfg.loop.gate_rank) * sizeof(__nv_bfloat16)) + a(B * 2 * C * sizeof(__nv_bfloat16));
    const size_t a2 = 3 * a(B * Q * sizeof(__nv_bfloat16)) + 4 * a(B * KV * sizeof(__nv_bfloat16)) +
                      2 * a(B * KVH * 4 * sizeof(float)) + a(B * H * static_cast<size_t>(cfg.d_rel) * sizeof(__nv_bfloat16)) +
                      a(B * H * static_cast<size_t>(cfg.rel_extent) * sizeof(__nv_bfloat16)) + a(B * H * sizeof(__nv_bfloat16)) +
                      a(B * C * sizeof(__nv_bfloat16)) + a(B * KVH * 208ULL);
    const size_t b = a(B * E * sizeof(float)) + a(B * KTOP * sizeof(int32_t)) + a(B * KTOP * sizeof(float)) +
                     a(3 * MAX_ITEMS * sizeof(int32_t)) + a(B * KTOP * sizeof(int32_t)) + a(sizeof(int32_t)) +
                     a(B * KTOP * M * sizeof(__nv_bfloat16)) + a(B * KTOP * C * sizeof(__nv_bfloat16)) + a(B * C * sizeof(__nv_bfloat16));
    const size_t c = a(VOCAB * sizeof(float)) +
                     (enable_dspark ? a(runner_verify_total_rows(multi_drafts) * VOCAB * sizeof(float)) : 0);
    return ukv + std::max(std::max(a1, a2), std::max(b, c));
}
// Bytes of the phase union of stream B on two CUDA streams (INK4060_PF_PAIR2): (uq, uk, uv) + max(A1, A2 without the
// rel table, router scores). The rel table, the MoE work area and the logits are not in it.
size_t pair2_union_bytes(const InklingConfig& cfg, size_t B) {
    const size_t C = static_cast<size_t>(cfg.hidden_size);
    const size_t Q = static_cast<size_t>(cfg.q_width());
    const size_t KV = static_cast<size_t>(cfg.kv_width());
    const size_t H = static_cast<size_t>(cfg.num_attention_heads);
    const size_t KVH = static_cast<size_t>(cfg.num_key_value_heads);
    const size_t E = static_cast<size_t>(cfg.n_routed_experts);
    auto a = [](size_t b) { return align_up_256(b); };
    const size_t ukv = 3 * a(B * C * sizeof(__nv_bfloat16));
    const size_t a1 = a(3 * B * C * sizeof(float)) + 2 * a(B * C * sizeof(float)) +
                      a(B * static_cast<size_t>(cfg.loop.gate_rank) * sizeof(__nv_bfloat16)) + a(B * 2 * C * sizeof(__nv_bfloat16));
    const size_t a2 = 3 * a(B * Q * sizeof(__nv_bfloat16)) + 4 * a(B * KV * sizeof(__nv_bfloat16)) +
                      2 * a(B * KVH * 4 * sizeof(float)) + a(B * H * static_cast<size_t>(cfg.d_rel) * sizeof(__nv_bfloat16)) +
                      a(B * H * sizeof(__nv_bfloat16)) + a(B * C * sizeof(__nv_bfloat16)) + a(B * KVH * 208ULL);
    const size_t b = a(B * E * sizeof(float));
    return ukv + std::max(std::max(a1, a2), b);
}
bool env_is(const char* name, const char* value) {
    const char* e = std::getenv(name);
    return e && std::string(e) == value;
}
}  // namespace

bool ModelRunner::moe_prefill_batch_env() {
    const char* e = std::getenv("INK4060_MOE_PF_BATCH");
    // Not with the transposed remainder tile (INK4060_MOE_PF_TR, off by default): a pair moves rows between the
    // 16-row tiles of an item, and that kernel treats the last tile of an item in another way.
    const char* tr = std::getenv("INK4060_MOE_PF_TR");
    if (tr && std::atoi(tr) != 0) return false;
    return e && std::string(e) == "1" && !reference_kernels_forced();
}

uint64_t ModelRunner::moe_prefill_batch_pairs() { return g_moe_pf_batch_pairs.load(); }

int ModelRunner::spec_depth_env() {
    static const int v = spec_depth_in_force(std::getenv("INK4060_SPEC_DEPTH"), std::getenv("INK4060_REFERENCE_KERNELS"));
    return v;
}

bool ModelRunner::rowclass16_env() {
    // rowclass16_on() is false outside a decode scope: ask inside one (no launch, no counter). True only when the
    // switch gives one class for 1..16 rows: the experts must be on the m16 family (INK4060_MOE16 default), which the
    // switch then selects for each row count. The value of the first call stays (the environment does not change;
    // a test override of the switch after it is not seen).
    static const bool v = [] {
        const bool prev = set_rowclass16_decode_scope(true);
        const bool on = rowclass16_on() && moe16_mode() == Moe16Mode::M16;
        set_rowclass16_decode_scope(prev);
        return on;
    }();
    return v;
}

RowClassInputs ModelRunner::row_class_env_inputs() {
    RowClassInputs in;
    in.reference_kernels = reference_kernels_forced();
    // rowclass16_on() is false outside a decode scope: ask inside one (no launch, no counter).
    const bool prev = set_rowclass16_decode_scope(true);
    in.rowclass16 = rowclass16_on();
    set_rowclass16_decode_scope(prev);
    in.moe16_m16 = moe16_mode() == Moe16Mode::M16;
    in.attn_tc_mode = attn_tc_decode_mode();
    in.attn_fast = row_class_switch_on(std::getenv("INK4060_ATTN_FAST"));
    in.single_graph = single_graph_enabled();
    in.multi_verify_graph = row_class_multi_verify_graph(std::getenv("INK4060_MULTI_VERIFY_GRAPH"));
    return in;
}

bool ModelRunner::one_row_class_env() {
    static const bool v = ink4060::one_row_class(row_class_env_inputs());   // the free function of engine/row_class.hpp
    return v;
}

RowClassInputs ModelRunner::row_class_inputs() const {
    RowClassInputs in = row_class_in_;
    in.cuda_graph = rcfg_.use_cuda_graph && d_moe_trace_ == nullptr;
    return in;
}

int ModelRunner::spec_small_env() {
    static const int v = spec_small_in_force(std::getenv("INK4060_SPEC_SMALL"), std::getenv("INK4060_REFERENCE_KERNELS"), one_row_class_env());
    return v;
}

bool ModelRunner::draft_rules_env() {
    static const bool v = draft_rules_in_force(
        spec_small_env(), conf_rule_in_force(std::getenv("INK4060_DRAFT_CONF_RULE"), std::getenv("INK4060_REFERENCE_KERNELS"),
                                             one_row_class_env()));
    return v;
}

size_t ModelRunner::graph_cache_limit_bytes(int max_prefill_chunk, bool fused_graphs) {
    return graph_cache_mib_in_force(std::getenv("INK4060_GRAPH_CACHE_MIB"), spec_depth_for_chunk(spec_depth_env(), max_prefill_chunk),
                                    fused_graphs, kSpecDefaultDrafts, kGraphCacheDeepMibDefault, nullptr, draft_rules_env()) *
           1024ULL * 1024ULL;
}

void ModelRunner::fused_row_class(int ref_rows, int* lo, int* hi) {
    // 9: ModelRunner::launch_linear sends 2..8 rows to the batched GEMV and more rows to the tensor-core GEMM
    spec_row_class(ref_rows, 9, moe_tc_min_rows(), kMaxMultiVerifyRows, lo, hi);
}

int ModelRunner::moe_tc_min_rows_in_force() { return moe_tc_min_rows(); }

uint64_t ModelRunner::spec_deep_rounds() { return g_spec_deep_rounds.load(); }
uint64_t ModelRunner::spec_split_launches() { return g_spec_split_launches.load(); }
void ModelRunner::set_spec_split_override(int mode) { g_spec_split_override.store(mode); }

void ModelRunner::set_solo_fused_override(int mode) { g_solo_fused_override.store(mode); }
uint64_t ModelRunner::solo_fused_launches() { return g_solo_fused_launches.load(); }
bool ModelRunner::solo_fused_route(int count) {
    static const bool env_on = [] {
        const char* e = std::getenv("INK4060_SOLO_FUSED");
        return !(e && e[0] == '0');
    }();
    if (count < 2 || count > kMaxMultiRowsPerStream || reference_kernels_forced()) return false;
    const int ov = g_solo_fused_override.load(std::memory_order_relaxed);
    if (!(ov < 0 ? env_on : ov != 0)) return false;
    g_solo_fused_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

int ModelRunner::prefill_pair2_env() {
    if (!moe_prefill_batch_env()) return 0;
    return env_is("INK4060_PF_PAIR2", "1") ? 1 : 0;
}

uint64_t ModelRunner::prefill_pair2_pairs() { return g_pf_pair2_pairs.load(); }

bool ModelRunner::prefill_self_pair_env() {
    return moe_prefill_batch_env() && (env_is("INK4060_PF_SELF", "1") || env_is("INK4060_PF_SELF", "2"));
}

uint64_t ModelRunner::prefill_self_pairs() { return g_pf_self_pairs.load(); }

int ModelRunner::set_prefill_pair2(int mask) {
    pair2_mask_ = (pair2_stream_ && (mask == 1 || mask == 5)) ? mask : 0;
    return pair2_mask_;
}

bool ModelRunner::embed_prestage_env() {
    return !env_is("INK4060_PF_EMBED_PRE", "0") && !reference_kernels_forced();
}

uint64_t ModelRunner::embed_prestage_hits() { return g_embed_pre_hits.load(); }

// The phase union of stream B lies right after the phase union of stream A. The 2B-row MoE work area starts at
// d_uq_ and lies over both (it is used only between the join of the two CUDA streams and the next visit).
size_t ModelRunner::prefill_pair2_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark,
                                              int multi_drafts) {
    const size_t B = static_cast<size_t>(std::max(1, max_prefill_chunk));
    const PairScratchPlan p = pair_scratch_plan(cfg, B, enable_dspark, scratch_phys_blocks(cfg), multi_drafts);
    if (!p.usable) return 0;
    const size_t uni = phase_union_bytes(cfg, B, enable_dspark, multi_drafts);
    return std::max(p.work, uni + pair2_union_bytes(cfg, B)) - std::max(p.work, uni);
}

// Mirrors the phase union of alloc_scratch: the 2B-row MoE work area starts at d_uq_ and grows the union only by
// what does not fit in (uq, uk, uv) + max(A1, A2, B, C).
size_t ModelRunner::moe_prefill_batch_extra_bytes(const InklingConfig& cfg, int max_prefill_chunk, bool enable_dspark,
                                                  int multi_drafts, int pair2) {
    const size_t B = static_cast<size_t>(std::max(1, max_prefill_chunk));
    const PairScratchPlan p = pair_scratch_plan(cfg, B, enable_dspark, scratch_phys_blocks(cfg), multi_drafts);
    if (!p.usable) return 0;
    const size_t uni = phase_union_bytes(cfg, B, enable_dspark, multi_drafts);
    if (pair2 < 0) pair2 = prefill_pair2_env();
    return p.stream2 + p.keep + p.taps2 + (p.work > uni ? p.work - uni : 0) +
           (pair2 != 0 ? prefill_pair2_extra_bytes(cfg, max_prefill_chunk, enable_dspark, multi_drafts) : 0);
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
    for (int i = 0; i < n_phys_blocks; ++i) o_blocks[i] = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_partial = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_resid = plan(B * C * sizeof(float));
    const size_t o_msg_b0 = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_msg_b1 = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_part_o = plan(16ULL * H * kAttnMaxSplits * 128 * sizeof(float));
    const size_t o_part_ml = plan(16ULL * H * kAttnMaxSplits * sizeof(float2));
    const size_t o_top1_val = plan(sizeof(float));
    const size_t o_top1_id = plan(sizeof(int32_t));
    const size_t o_meta = plan(4ULL * sizeof(DecodeStepMeta));
    const size_t o_blktab = plan(4ULL * static_cast<size_t>(max_blocks_) * sizeof(int32_t));

    // 2. Disjoint Phase Union: (d_uq, d_uk, d_uv) live across A1->A2; d_embed_in aliases d_uq.
    //    Sub-phase A1 (AttnRes + Controllers), Sub-phase A2 (Attention), Sub-phase B (MoE),
    //    and Post-Visit Logits (d_logits / d_verify_logits) have completely disjoint lifetimes
    //    and share the exact same VRAM footprint (~95 MiB at B=1024)!
    const size_t o_uq = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_embed_in = o_uq;
    const size_t o_uk = plan(B * C * sizeof(__nv_bfloat16));
    const size_t o_uv = plan(B * C * sizeof(__nv_bfloat16));
    const size_t after_ukv = off;

    // Sub-phase A1: AttnRes + on-the-fly single-role message + controller gate
    size_t cur_a1 = after_ukv;
    const size_t o_ar_out = plan_at(cur_a1, 3 * B * C * sizeof(float));
    const size_t o_msg_single = plan_at(cur_a1, B * C * sizeof(float));
    const size_t o_gated_tmp = plan_at(cur_a1, B * C * sizeof(float));
    const size_t o_zeta = plan_at(cur_a1, B * RANK * sizeof(__nv_bfloat16));
    const size_t o_ctrl_in = plan_at(cur_a1, B * 2 * C * sizeof(__nv_bfloat16));

    // Sub-phase A2: QKV + RelTab + SWA staging + Wo
    size_t cur_a2 = after_ukv;
    const size_t o_q_raw = plan_at(cur_a2, B * Q * sizeof(__nv_bfloat16));
    const size_t o_k_raw = plan_at(cur_a2, B * KV * sizeof(__nv_bfloat16));
    const size_t o_v_raw = plan_at(cur_a2, B * KV * sizeof(__nv_bfloat16));
    const size_t o_k_conv = plan_at(cur_a2, B * KV * sizeof(__nv_bfloat16));
    const size_t o_v_conv = plan_at(cur_a2, B * KV * sizeof(__nv_bfloat16));
    const size_t o_k_dyn = plan_at(cur_a2, B * KVH * 4 * sizeof(float));
    const size_t o_v_dyn = plan_at(cur_a2, B * KVH * 4 * sizeof(float));
    const size_t o_rel_raw = plan_at(cur_a2, B * H * DREL * sizeof(__nv_bfloat16));
    const size_t o_rel_tab = plan_at(cur_a2, B * H * REXT * sizeof(__nv_bfloat16));
    const size_t o_gate = plan_at(cur_a2, B * Q * sizeof(__nv_bfloat16));
    const size_t o_sink = plan_at(cur_a2, B * H * sizeof(__nv_bfloat16));
    const size_t o_attn_out = plan_at(cur_a2, B * Q * sizeof(__nv_bfloat16));
    const size_t o_proj_out = plan_at(cur_a2, B * C * sizeof(__nv_bfloat16));
    const size_t o_swa_chunk = plan_at(cur_a2, B * KVH * 208ULL);

    // Sub-phase B: MoE Router + Plan + W13/W2 + Combine
    size_t cur_b = after_ukv;
    const size_t o_scores = plan_at(cur_b, B * E * sizeof(float));
    const size_t o_pick = plan_at(cur_b, B * KTOP * sizeof(int32_t));
    const size_t o_wts = plan_at(cur_b, B * KTOP * sizeof(float));
    const size_t o_items = plan_at(cur_b, 3 * MAX_ITEMS * sizeof(int32_t));
    const size_t o_members = plan_at(cur_b, B * KTOP * sizeof(int32_t));
    const size_t o_item_cnt = plan_at(cur_b, sizeof(int32_t));
    const size_t o_moe_act = plan_at(cur_b, B * KTOP * M * sizeof(__nv_bfloat16));
    const size_t o_moe_w2 = plan_at(cur_b, B * KTOP * C * sizeof(__nv_bfloat16));
    const size_t o_moe_out = plan_at(cur_b, B * C * sizeof(__nv_bfloat16));

    // Sub-phase C (post-visit unembed logits): only used after all 48 visits complete!
    constexpr size_t kMaxVerifySingle = 8;
    const size_t kMaxVerifyMulti = static_cast<size_t>(multi_drafts_ + 1);
    const size_t kMaxVerifyTotal = runner_verify_total_rows(multi_drafts_);
    size_t cur_c = after_ukv;
    const size_t o_logits = plan_at(cur_c, VOCAB * sizeof(float));
    const size_t o_vlogits = rcfg_.enable_dspark ? plan_at(cur_c, kMaxVerifyTotal * VOCAB * sizeof(float)) : 0;

    off = std::max(std::max(cur_a1, cur_a2), std::max(cur_b, cur_c));
    // Bytes that depend on multi_drafts_ (the KV pool was sized with engine/spec_scratch.hpp: the two must agree).
    size_t spec_bytes = off - after_ukv;

    // Pair prefill (INK4060_MOE_PF_BATCH): the 2B-row MoE work area starts at d_uq_ (uq / uk / uv and the phase
    // union are free during the MoE launches); the per-stream and keep buffers are outside the union.
    const PairScratchPlan pp = pair_scratch_plan(cfg_, B, rcfg_.enable_dspark, n_phys_blocks, multi_drafts_);
    const bool pair_on = rcfg_.moe_prefill_batch && pp.usable;
    const int pair2_cfg = rcfg_.prefill_pair2 < 0 ? prefill_pair2_env() : rcfg_.prefill_pair2;
    const int pair2_mask = (pair_on && (pair2_cfg == 1 || pair2_cfg == 5)) ? pair2_cfg : 0;
    const size_t off_before_pair = off;
    size_t o_p_items = 0, o_p_members = 0, o_p_cnt = 0, o_p_act = 0, o_p_w2 = 0;
    size_t o_p_blocks[8] = {}, o_p_partial = 0, o_p_resid = 0, o_p_b0 = 0, o_p_b1 = 0, o_p_x = 0, o_p_pick = 0, o_p_wts = 0;
    struct {
        size_t uq = 0, uk = 0, uv = 0, ar_out = 0, msg_single = 0, gated_tmp = 0, zeta = 0, ctrl_in = 0, q_raw = 0, k_raw = 0,
               v_raw = 0, k_conv = 0, v_conv = 0, k_dyn = 0, v_dyn = 0, rel_raw = 0, gate_buf = 0, sink_buf = 0, attn_out = 0,
               proj_out = 0, swa_chunk_kv = 0, router_scores = 0;
    } o2;
    size_t pair_extra = 0;
    if (pair_on) {
        const size_t B2 = 2 * B;
        size_t cur_p = o_uq;
        o_p_items = plan_at(cur_p, 3 * pp.items2 * sizeof(int32_t));
        o_p_members = plan_at(cur_p, B2 * KTOP * sizeof(int32_t));
        o_p_cnt = plan_at(cur_p, sizeof(int32_t));
        o_p_act = plan_at(cur_p, B2 * KTOP * M * sizeof(__nv_bfloat16));
        o_p_w2 = plan_at(cur_p, B2 * KTOP * C * sizeof(__nv_bfloat16));
        // Two CUDA streams: the phase union of stream B, right after the union of stream A (under the work area).
        size_t cur_u2 = off;
        if (pair2_mask) {
            o2.uq = plan_at(cur_u2, B * C * sizeof(__nv_bfloat16));
            o2.uk = plan_at(cur_u2, B * C * sizeof(__nv_bfloat16));
            o2.uv = plan_at(cur_u2, B * C * sizeof(__nv_bfloat16));
            size_t c1 = cur_u2, c2 = cur_u2, c3 = cur_u2;
            o2.ar_out = plan_at(c1, 3 * B * C * sizeof(float));
            o2.msg_single = plan_at(c1, B * C * sizeof(float));
            o2.gated_tmp = plan_at(c1, B * C * sizeof(float));
            o2.zeta = plan_at(c1, B * RANK * sizeof(__nv_bfloat16));
            o2.ctrl_in = plan_at(c1, B * 2 * C * sizeof(__nv_bfloat16));
            o2.q_raw = plan_at(c2, B * Q * sizeof(__nv_bfloat16));
            o2.k_raw = plan_at(c2, B * KV * sizeof(__nv_bfloat16));
            o2.v_raw = plan_at(c2, B * KV * sizeof(__nv_bfloat16));
            o2.k_conv = plan_at(c2, B * KV * sizeof(__nv_bfloat16));
            o2.v_conv = plan_at(c2, B * KV * sizeof(__nv_bfloat16));
            o2.k_dyn = plan_at(c2, B * KVH * 4 * sizeof(float));
            o2.v_dyn = plan_at(c2, B * KVH * 4 * sizeof(float));
            o2.rel_raw = plan_at(c2, B * H * DREL * sizeof(__nv_bfloat16));
            o2.gate_buf = plan_at(c2, B * Q * sizeof(__nv_bfloat16));
            o2.sink_buf = plan_at(c2, B * H * sizeof(__nv_bfloat16));
            o2.attn_out = plan_at(c2, B * Q * sizeof(__nv_bfloat16));
            o2.proj_out = plan_at(c2, B * C * sizeof(__nv_bfloat16));
            o2.swa_chunk_kv = plan_at(c2, B * KVH * 208ULL);
            o2.router_scores = plan_at(c3, B * E * sizeof(float));
            cur_u2 = std::max(std::max(c1, c2), c3);
        }
        off = std::max(cur_u2, cur_p);
        for (int i = 0; i < n_phys_blocks; ++i) o_p_blocks[i] = plan(B * C * sizeof(__nv_bfloat16));
        o_p_partial = plan(B * C * sizeof(__nv_bfloat16));
        o_p_resid = plan(B * C * sizeof(float));
        o_p_b0 = plan(B * C * sizeof(__nv_bfloat16));
        o_p_b1 = plan(B * C * sizeof(__nv_bfloat16));
        o_p_x = plan(B2 * C * sizeof(__nv_bfloat16));
        o_p_pick = plan(B2 * KTOP * sizeof(int32_t));
        o_p_wts = plan(B2 * KTOP * sizeof(float));
        pair_extra = off - off_before_pair;
    }

    size_t o_taps = 0, o_swa_bak[4] = {}, o_vsconv[4] = {}, o_vval = 0, o_vid = 0;
    if (rcfg_.enable_dspark) {
        o_taps = plan(B * 4ULL * C * sizeof(__nv_bfloat16));
        for (int s = 0; s < 4; ++s) {
            const size_t kSwaRows = (s == 0) ? kMaxVerifySingle : kMaxVerifyMulti;
            o_swa_bak[s] = plan(static_cast<size_t>(cfg_.num_local_visits) * kSwaRows * KVH * 208ULL);
            o_vsconv[s] = plan(static_cast<size_t>(cfg_.num_visits()) * kMaxVerifySingle * (2ULL * C + 2ULL * KV) * sizeof(__nv_bfloat16));
        }
        o_vval = plan(kMaxVerifyTotal * sizeof(float));
        o_vid = plan(kMaxVerifyTotal * sizeof(int32_t));
        spec_bytes += 3 * align_up_256(static_cast<size_t>(cfg_.num_local_visits) * kMaxVerifyMulti * KVH * 208ULL) +
                      2 * align_up_256(kMaxVerifyTotal * sizeof(float));
        if (multi_drafts_ > kDefaultMultiDraftsPerStream &&
            spec_bytes != runner_spec_bytes(cfg_, rcfg_.max_prefill_chunk, multi_drafts_)) {
            if (err) *err = "runner scratch plan differs from runner_spec_bytes";
            return false;
        }
    }
    size_t o_p_taps = 0;
    if (pair_on && rcfg_.enable_dspark) {
        // In the verify rewind buffers when it fits there (they are planned one after the other, from o_swa_bak[0]).
        if (pp.taps2 == 0 && o_vval - o_swa_bak[0] == pp.rewind) {
            o_p_taps = o_swa_bak[0];
        } else {
            o_p_taps = plan(B * 4ULL * C * sizeof(__nv_bfloat16));
            pair_extra += align_up_256(B * 4ULL * C * sizeof(__nv_bfloat16));
        }
    }
    if (pair_on && pair_extra != moe_prefill_batch_extra_bytes(cfg_, rcfg_.max_prefill_chunk, rcfg_.enable_dspark, multi_drafts_,
                                                               pair2_mask)) {
        // The KV pool was sized with moe_prefill_batch_extra_bytes: the two must agree.
        if (err) *err = "pair prefill scratch plan differs from moe_prefill_batch_extra_bytes";
        return false;
    }

    scratch_bytes_ = off;
    scratch_slab_ = static_cast<uint8_t*>(cuda_backend_->alloc_vram(scratch_bytes_));
    if (!scratch_slab_) {
        if (err) *err = "Failed allocating ModelRunner scratch VRAM (" + std::to_string(scratch_bytes_) + " bytes)";
        return false;
    }
    cuda_backend_->zero_vram(scratch_slab_, scratch_bytes_);

    auto ptr_at = [&](size_t o) -> void* { return scratch_slab_ + o; };
    d_embed_in_ = static_cast<__nv_bfloat16*>(ptr_at(o_embed_in));
    for (int i = 0; i < 8; ++i) d_blocks_[i] = (i < n_phys_blocks) ? static_cast<__nv_bfloat16*>(ptr_at(o_blocks[i])) : nullptr;
    d_partial_bf16_ = static_cast<__nv_bfloat16*>(ptr_at(o_partial));
    d_resid_fp32_ = static_cast<float*>(ptr_at(o_resid));
    d_msg_bank0_ = static_cast<__nv_bfloat16*>(ptr_at(o_msg_b0));
    d_msg_bank1_ = static_cast<__nv_bfloat16*>(ptr_at(o_msg_b1));
    d_ar_out_ = static_cast<float*>(ptr_at(o_ar_out));
    d_msg_single_ = static_cast<float*>(ptr_at(o_msg_single));
    d_gated_tmp_ = static_cast<float*>(ptr_at(o_gated_tmp));
    d_zeta_ = static_cast<__nv_bfloat16*>(ptr_at(o_zeta));
    d_ctrl_in_ = static_cast<__nv_bfloat16*>(ptr_at(o_ctrl_in));
    d_uq_ = static_cast<__nv_bfloat16*>(ptr_at(o_uq));
    d_uk_ = static_cast<__nv_bfloat16*>(ptr_at(o_uk));
    d_uv_ = static_cast<__nv_bfloat16*>(ptr_at(o_uv));
    d_q_raw_ = static_cast<__nv_bfloat16*>(ptr_at(o_q_raw));
    d_k_raw_ = static_cast<__nv_bfloat16*>(ptr_at(o_k_raw));
    d_v_raw_ = static_cast<__nv_bfloat16*>(ptr_at(o_v_raw));
    d_k_conv_ = static_cast<__nv_bfloat16*>(ptr_at(o_k_conv));
    d_v_conv_ = static_cast<__nv_bfloat16*>(ptr_at(o_v_conv));
    d_k_dyn_ = static_cast<float*>(ptr_at(o_k_dyn));
    d_v_dyn_ = static_cast<float*>(ptr_at(o_v_dyn));
    d_rel_raw_ = static_cast<__nv_bfloat16*>(ptr_at(o_rel_raw));
    d_rel_tab_ = static_cast<__nv_bfloat16*>(ptr_at(o_rel_tab));
    d_gate_buf_ = static_cast<__nv_bfloat16*>(ptr_at(o_gate));
    d_sink_buf_ = static_cast<__nv_bfloat16*>(ptr_at(o_sink));
    d_attn_out_ = static_cast<__nv_bfloat16*>(ptr_at(o_attn_out));
    d_proj_out_ = static_cast<__nv_bfloat16*>(ptr_at(o_proj_out));
    d_attn_part_o_ = static_cast<float*>(ptr_at(o_part_o));
    d_attn_part_ml_ = static_cast<float2*>(ptr_at(o_part_ml));
    d_router_scores_ = static_cast<float*>(ptr_at(o_scores));
    d_moe_pick_ = static_cast<int32_t*>(ptr_at(o_pick));
    d_moe_wts_ = static_cast<float*>(ptr_at(o_wts));
    d_moe_items_ = static_cast<int32_t*>(ptr_at(o_items));
    d_moe_members_ = static_cast<int32_t*>(ptr_at(o_members));
    d_moe_item_count_ = static_cast<int32_t*>(ptr_at(o_item_cnt));
    d_moe_act_ = static_cast<__nv_bfloat16*>(ptr_at(o_moe_act));
    d_moe_w2_ = static_cast<__nv_bfloat16*>(ptr_at(o_moe_w2));
    d_moe_out_ = static_cast<__nv_bfloat16*>(ptr_at(o_moe_out));
    d_logits_ = static_cast<float*>(ptr_at(o_logits));
    d_top1_val_ = static_cast<float*>(ptr_at(o_top1_val));
    d_top1_id_ = static_cast<int32_t*>(ptr_at(o_top1_id));
    d_step_meta_ = static_cast<DecodeStepMeta*>(ptr_at(o_meta));
    d_block_table_ = static_cast<int32_t*>(ptr_at(o_blktab));
    for (int s = 0; s < 4; ++s) {
        d_step_meta_multi_[s] = d_step_meta_ + s;
        d_block_table_multi_[s] = d_block_table_ + static_cast<size_t>(s) * max_blocks_;
    }
    d_swa_chunk_kv_ = static_cast<uint8_t*>(ptr_at(o_swa_chunk));
    if (rcfg_.enable_dspark) {
        d_tap_buf_ = static_cast<__nv_bfloat16*>(ptr_at(o_taps));
        for (int s = 0; s < 4; ++s) {
            d_swa_backup_multi_[s] = static_cast<uint8_t*>(ptr_at(o_swa_bak[s]));
            d_verify_sconv_x_multi_[s] = static_cast<__nv_bfloat16*>(ptr_at(o_vsconv[s]));
        }
        d_swa_backup_ = d_swa_backup_multi_[0];
        d_verify_sconv_x_ = d_verify_sconv_x_multi_[0];
        d_verify_logits_ = static_cast<float*>(ptr_at(o_vlogits));
        d_verify_top1_val_ = static_cast<float*>(ptr_at(o_vval));
        d_verify_top1_id_ = static_cast<int32_t*>(ptr_at(o_vid));
    }

    if (pair_on) {
        for (int i = 0; i < 8; ++i) d_pair_blocks_[i] = (i < n_phys_blocks) ? static_cast<__nv_bfloat16*>(ptr_at(o_p_blocks[i])) : nullptr;
        d_pair_partial_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_partial));
        d_pair_resid_ = static_cast<float*>(ptr_at(o_p_resid));
        d_pair_bank0_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_b0));
        d_pair_bank1_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_b1));
        d_pair_taps_ = rcfg_.enable_dspark ? static_cast<__nv_bfloat16*>(ptr_at(o_p_taps)) : nullptr;
        d_pair_block_table_ = d_block_table_multi_[1];
        d_pair_pick_ = static_cast<int32_t*>(ptr_at(o_p_pick));
        d_pair_wts_ = static_cast<float*>(ptr_at(o_p_wts));
        d_pair_items_ = static_cast<int32_t*>(ptr_at(o_p_items));
        d_pair_members_ = static_cast<int32_t*>(ptr_at(o_p_members));
        d_pair_item_count_ = static_cast<int32_t*>(ptr_at(o_p_cnt));
        d_pair_act_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_act));
        d_pair_w2_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_w2));
        // The combine writes the MoE output over the MoE input: W13 is the only reader of x and runs before it.
        d_pair_out_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_x));
        h_pair_embed_stage_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_pinned_ram(B * C * sizeof(__nv_bfloat16)));
        if (!h_pair_embed_stage_) {
            free_scratch();
            if (err) *err = "Failed allocating the pair prefill embed stage";
            return false;
        }
        d_pair_x_ = static_cast<__nv_bfloat16*>(ptr_at(o_p_x));  // last: moe_prefill_batch_ready()
    }
    if (pair2_mask) {
        Pair2Union& u = pair2_union_;
        u.uq = static_cast<__nv_bfloat16*>(ptr_at(o2.uq));
        u.uk = static_cast<__nv_bfloat16*>(ptr_at(o2.uk));
        u.uv = static_cast<__nv_bfloat16*>(ptr_at(o2.uv));
        u.ar_out = static_cast<float*>(ptr_at(o2.ar_out));
        u.msg_single = static_cast<float*>(ptr_at(o2.msg_single));
        u.gated_tmp = static_cast<float*>(ptr_at(o2.gated_tmp));
        u.zeta = static_cast<__nv_bfloat16*>(ptr_at(o2.zeta));
        u.ctrl_in = static_cast<__nv_bfloat16*>(ptr_at(o2.ctrl_in));
        u.q_raw = static_cast<__nv_bfloat16*>(ptr_at(o2.q_raw));
        u.k_raw = static_cast<__nv_bfloat16*>(ptr_at(o2.k_raw));
        u.v_raw = static_cast<__nv_bfloat16*>(ptr_at(o2.v_raw));
        u.k_conv = static_cast<__nv_bfloat16*>(ptr_at(o2.k_conv));
        u.v_conv = static_cast<__nv_bfloat16*>(ptr_at(o2.v_conv));
        u.k_dyn = static_cast<float*>(ptr_at(o2.k_dyn));
        u.v_dyn = static_cast<float*>(ptr_at(o2.v_dyn));
        u.rel_raw = static_cast<__nv_bfloat16*>(ptr_at(o2.rel_raw));
        u.gate_buf = static_cast<__nv_bfloat16*>(ptr_at(o2.gate_buf));
        u.sink_buf = static_cast<__nv_bfloat16*>(ptr_at(o2.sink_buf));
        u.attn_out = static_cast<__nv_bfloat16*>(ptr_at(o2.attn_out));
        u.proj_out = static_cast<__nv_bfloat16*>(ptr_at(o2.proj_out));
        u.swa_chunk_kv = static_cast<uint8_t*>(ptr_at(o2.swa_chunk_kv));
        u.router_scores = static_cast<float*>(ptr_at(o2.router_scores));
        // Stream A keeps the first phase union, in which sub-phase A1 lies over the rel table. While stream B's
        // attention reads the shared table, stream A is in enqueue_post_attn: which of its writes are in the table?
        const size_t tab0 = o_rel_tab, tab1 = o_rel_tab + B * H * REXT * sizeof(__nv_bfloat16);
        auto hits = [&](size_t o, size_t n) { return o < tab1 && tab0 < o + n; };
        pair2_post_hits_tab_ = hits(o_proj_out, B * C * sizeof(__nv_bfloat16)) || hits(o_ar_out, B * C * sizeof(float)) ||
                               hits(o_scores, B * E * sizeof(float));
        pair2_ctrl_hits_tab_ = hits(o_msg_single, B * C * sizeof(float)) || hits(o_zeta, B * RANK * sizeof(__nv_bfloat16)) ||
                               hits(o_ctrl_in, B * 2 * C * sizeof(__nv_bfloat16));
        const size_t bc2 = align_up_256(B * C * sizeof(__nv_bfloat16));
        pair2_ctrl_alt_ok_ =
            o_uk == o_uq + bc2 && 2 * bc2 >= B * C * sizeof(float) && !hits(o_uq, 2 * bc2) &&
            bc2 >= B * RANK * sizeof(__nv_bfloat16) && !hits(o_uv, bc2) &&
            o_sink == o_gate + align_up_256(B * Q * sizeof(__nv_bfloat16)) &&
            o_attn_out == o_sink + align_up_256(B * H * sizeof(__nv_bfloat16)) &&
            o_attn_out + B * Q * sizeof(__nv_bfloat16) - o_gate >= B * 2 * C * sizeof(__nv_bfloat16) &&
            !hits(o_gate, o_attn_out + B * Q * sizeof(__nv_bfloat16) - o_gate);
        bool ok = check_cuda(cudaStreamCreateWithFlags(&pair2_stream_, cudaStreamNonBlocking), "pair2 stream", err);
        for (auto& evs : pair2_ev_)
            for (auto& ev : evs) ok = ok && check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "pair2 event", err);
        if (!ok) {
            free_scratch();
            return false;
        }
        pair2_mask_ = pair2_mask;
        pair2_err_ = cudaSuccess;
    }

    h_embed_stage_ = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_pinned_ram(B * C * sizeof(__nv_bfloat16)));
    if (rcfg_.embed_prestage && embed_prestage_env()) {
        // Not a failure when these cannot be allocated: the lookup then stays where it is.
        for (int s = 0; s < (pair_on ? 2 : 1); ++s)
            embed_spare_[s].buf = static_cast<__nv_bfloat16*>(cuda_backend_->alloc_pinned_ram(B * C * sizeof(__nv_bfloat16)));
    }
    h_meta_stage_ = static_cast<DecodeStepMeta*>(cuda_backend_->alloc_pinned_ram(4ULL * sizeof(DecodeStepMeta)));
    h_top1_id_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(sizeof(int32_t)));
    h_verify_top1_ids_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(kMaxVerifyTotal * sizeof(int32_t)));
    h_block_table_stage_ = static_cast<int32_t*>(cuda_backend_->alloc_pinned_ram(4ULL * static_cast<size_t>(max_blocks_) * sizeof(int32_t)));
    if (!h_embed_stage_ || !h_meta_stage_ || !h_top1_id_stage_ || !h_verify_top1_ids_ || !h_block_table_stage_) {
        free_scratch();
        if (err) *err = "Failed allocating host-pinned staging buffers";
        return false;
    }
    h_pair_block_table_stage_ = h_block_table_stage_ + static_cast<size_t>(max_blocks_);
    return true;
}

bool ModelRunner::init(const Ik4060ModelWeights& weights,
                       DynamicKvPool& kv_pool,
                       std::shared_ptr<CudaMemoryBackend> cuda_backend,
                       const RunnerConfig& rcfg,
                       std::string* err) {
    shutdown();
    // The guard value of an earlier init() must not stay when this one fails before it reads the configuration.
    row_class_static_ok_ = false;
    weights_ = &weights;
    kv_pool_ = &kv_pool;
    cuda_backend_ = std::move(cuda_backend);
    cfg_ = weights.config();
    rcfg_ = rcfg;
    stream_ = cuda_backend_->stream();
    rule_drafts_ = spec_depth_for_chunk(rcfg.multi_drafts_per_stream > 0 ? rcfg.multi_drafts_per_stream : spec_depth_env(),
                                        rcfg.max_prefill_chunk);
    spec_small_ = spec_small_norm(rcfg.spec_small >= 0 ? rcfg.spec_small : spec_small_env());
    if (rcfg.max_prefill_chunk < kSpecMinChunk) spec_small_ = 0;
    multi_drafts_ = std::max(rule_drafts_, spec_small_runner_drafts(spec_small_));
    DecodeCudaGraph::set_budget_limit(rcfg.graph_cache_bytes >= 0
                                          ? static_cast<size_t>(rcfg.graph_cache_bytes)
                                          : graph_cache_limit_bytes(rcfg.max_prefill_chunk, rcfg.enable_dspark && rcfg.use_cuda_graph),
                                      parse_graph_node_bytes(std::getenv("INK4060_GRAPH_NODE_BYTES")));
    if (rcfg.graph_cache_bytes < 0) {
        const std::string floor_line =
            graph_cache_floor_line(std::getenv("INK4060_GRAPH_CACHE_MIB"), spec_depth_for_chunk(spec_depth_env(), rcfg.max_prefill_chunk),
                                   rcfg.enable_dspark && rcfg.use_cuda_graph);
        if (!floor_line.empty()) std::fprintf(stderr, "%s\n", floor_line.c_str());
    }

    if (!bind_weights(err)) return false;
    if (!alloc_scratch(err)) return false;
    set_prefill_self_pair_calls(rcfg.prefill_self_pair < 0 ? prefill_self_pair_env() : rcfg.prefill_self_pair != 0);

    // Guard of the draft rules (engine/row_class.hpp): the process switches as they are now, and the start
    // configuration of this runner. Each condition is the launch rule of a kernel family of the decode path.
    {
        RowClassInputs in = row_class_env_inputs();
        const int kv_code = kv_pool_->layout().kernel_code();
        in.kv_global_k3v3 = (kv_code & 2) != 0;
        in.kv_vram_only = kv_pool_->host_global_kv_slab() == nullptr &&
                          (reinterpret_cast<uintptr_t>(kv_pool_->global_kv_slab()) & 15u) == 0;
        in.heads_3_per_kv = cfg_.num_attention_heads == cfg_.num_key_value_heads * 3 && (cfg_.num_key_value_heads & 1) == 0;
        int dev = 0, major = 0, minor = 0;
        in.sm89 = cudaGetDevice(&dev) == cudaSuccess &&
                  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && major == 8 && minor == 9;
        in.dense_q6 = t_unembed_->meta.qtype == QuantType::Q6_G32;
        in.experts_tc = true;
        for (const LayerWeights& lw : layers_) {
            for (const LoadedTensor* t : {lw.wq_du, lw.wk_dv, lw.wv_dv, lw.wo_ud, lw.gate_attn, lw.wr_du}) {
                in.dense_q6 = in.dense_q6 && t->meta.qtype == QuantType::Q6_G32;
            }
            in.experts_tc = in.experts_tc && lw.moe_w13->meta.qtype != QuantType::MXFP8 && lw.moe_w2->meta.qtype != QuantType::MXFP8;
        }
        in.loop_gate_batch = (cfg_.hidden_size & 7) == 0 && (cfg_.loop.gate_rank & 7) == 0 && cfg_.loop.gate_rank <= 128;
        row_class_in_ = in;
        row_class_static_ok_ = ink4060::one_row_class(in);
    }

    const size_t n_slots = std::max<size_t>(1, kv_pool_->stats().max_local_slots);
    decode_graphs_.clear();
    decode_graphs_.reserve(n_slots);
    verify_graphs_.clear();
    verify_graphs_.resize(n_slots);
    for (size_t i = 0; i < n_slots; ++i) {
        decode_graphs_.push_back(std::make_unique<DecodeCudaGraph>());
        decode_graphs_.back()->set_budgeted(true);
        for (int k = 2; k <= 8; ++k) {
            verify_graphs_[i][static_cast<size_t>(k)] = std::make_unique<DecodeCudaGraph>();
            verify_graphs_[i][static_cast<size_t>(k)]->set_budgeted(true);
        }
    }
    verify_multi_graphs_.clear();

    if (!set_l2_pinning(rcfg_.use_l2_pinning, err)) return false;
    cuda_backend_->sync();
    // n-tile tensor-core verify kernel (INK4060_ATTN_TC_NTILE): its self-check runs here, at model load, and not in
    // the first request. A failed check is not an error: the row-tile kernels (same output bits) stay in use.
    const int ntile = attn_tc_ntile_startup_check();
    if (ntile != 0) {
        std::fprintf(stderr, "[ATTN-TC] n-tile kernel self-check at model load: %s (mask %d, %.2f ms)\n",
                     ntile > 0 ? "passed" : "FAILED, the row-tile kernels stay in use", attn_tc_ntile_mask(),
                     static_cast<double>(attn_tc_ntile_selfcheck_ms()));
    }
    return true;
}

void ModelRunner::set_cuda_graph(bool enabled) {
    rcfg_.use_cuda_graph = enabled;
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
            cudaStreamSynchronize(stream_);
            cudaFree(d_moe_trace_);
        }
        d_moe_trace_ = nullptr;
        moe_trace_rows_ = 0;
        return true;
    }
    if (d_moe_trace_) return true;
    const size_t bytes = static_cast<size_t>(cfg_.num_visits()) * kMoeTraceMaxRows *
                         static_cast<size_t>(cfg_.num_experts_per_tok) * sizeof(int32_t);
    return check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_moe_trace_), bytes), "moe trace alloc", err);
}

void ModelRunner::trace_moe_pick(int visit, int rows, cudaStream_t stream) {
    if (rows > kMoeTraceMaxRows) return;
    const int ktop = cfg_.num_experts_per_tok;
    cudaMemcpyAsync(d_moe_trace_ + static_cast<size_t>(visit) * kMoeTraceMaxRows * ktop, d_moe_pick_,
                    static_cast<size_t>(rows) * ktop * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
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
    if (!check_cuda(cudaMemcpy(full.data(), d_moe_trace_, full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                    "moe trace fetch", err)) {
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
    const bool ok = l2_ctrl_.apply(stream_, weights_->l2_persist_base(), weights_->l2_persist_bytes(), enabled, err);
    // The second CUDA stream of the pair prefill gets the same L2 policy window.
    if (pair2_stream_) (void)cudaStreamCopyAttributes(pair2_stream_, stream_);
    return ok;
}

void ModelRunner::launch_linear(const __nv_bfloat16* x,
                                const LoadedTensor* w,
                                __nv_bfloat16* out_bf16,
                                float* out_fp32,
                                int rows, int N, int K,
                                cudaStream_t stream) const {
    if (w->meta.qtype == QuantType::Q6_G32) {
        const auto* lo4 = w->sub_ptr(0);
        const auto* hi2 = w->sub_ptr(1);
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(2));
        // Row-class switch: 2..8 rows go to the tensor-core GEMM below (as 9..16 rows), not to the FP32 GEMV.
        if (rows >= 2 && rows <= 8 && !rowclass16_route()) {
            launch_gemv_batch_q6_g32(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream);
        } else {
            launch_gemm_q6_g32_prefill(x, lo4, hi2, sc, out_bf16, out_fp32, rows, N, K, stream);
        }
    } else if (w->meta.qtype == QuantType::Q8_G32) {
        const auto* codes = reinterpret_cast<const int8_t*>(w->sub_ptr(0));
        const auto* sc = reinterpret_cast<const __half*>(w->sub_ptr(1));
        if (rows >= 2 && rows <= 8) {
            launch_gemv_batch_q8_g32(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream);
        } else {
            launch_gemm_q8_g32_prefill(x, codes, sc, out_bf16, out_fp32, rows, N, K, stream);
        }
    } else {
        const auto* wf = reinterpret_cast<const __nv_bfloat16*>(w->ptr);
        launch_gemm_bf16_prefill(x, wf, out_bf16, out_fp32, rows, N, K, stream);
    }
}

void ModelRunner::launch_linears(const LinearJob* jobs, int n, int rows, int K, cudaStream_t stream) const {
    if (n <= kQ6GroupMax) {
        Q6LinearDesc d[kQ6GroupMax];
        bool all_q6 = true;
        for (int i = 0; i < n && all_q6; ++i) {
            const LoadedTensor* w = jobs[i].w;
            all_q6 = w->meta.qtype == QuantType::Q6_G32;
            if (all_q6)
                d[i] = Q6LinearDesc{jobs[i].x, w->sub_ptr(0), w->sub_ptr(1), reinterpret_cast<const __half*>(w->sub_ptr(2)),
                                    jobs[i].out_bf16, jobs[i].out_fp32, jobs[i].N};
        }
        if (all_q6 && launch_gemm_q6_g32_m16_group(d, n, rows, K, stream)) return;
        if (all_q6 && launch_gemm_q6_g32_prefill_group(d, n, rows, K, stream)) return;
        // INK4060_KDENSE: 1..8 rows of the FP32 class in one launch (same bits as the separate launches below)
        if (all_q6 && !rowclass16_on() && launch_gemv_q6_rt_group(d, n, rows, K, stream)) return;
    }
    for (int i = 0; i < n; ++i) launch_linear(jobs[i].x, jobs[i].w, jobs[i].out_bf16, jobs[i].out_fp32, rows, jobs[i].N, K, stream);
}

void ModelRunner::upload_block_table(const SequenceKvState& seq, cudaStream_t stream) {
    const int n = static_cast<int>(seq.global_blocks.size());
    if (n <= 0) return;
    std::memcpy(h_block_table_stage_, seq.global_blocks.data(), static_cast<size_t>(n) * sizeof(int32_t));
    cudaMemcpyAsync(d_block_table_, h_block_table_stage_, static_cast<size_t>(n) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream);
}

namespace {
// Host-time counters of the prefill calls (ModelRunner::host_times); one scheduler thread writes them.
std::atomic<uint64_t> g_host_embed_calls{0}, g_host_embed_rows{0}, g_host_embed_ns{0};
std::atomic<uint64_t> g_host_pair_calls{0}, g_host_pair_enqueue_ns{0}, g_host_pair_sync_ns{0};
std::atomic<uint64_t> g_host_single_calls{0}, g_host_single_enqueue_ns{0}, g_host_single_sync_ns{0};
inline uint64_t host_ns_since(std::chrono::steady_clock::time_point t0) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}
}  // namespace

RunnerHostTimes ModelRunner::host_times() {
    RunnerHostTimes t;
    t.embed_calls = g_host_embed_calls.load();
    t.embed_rows = g_host_embed_rows.load();
    t.embed_ns = g_host_embed_ns.load();
    t.pair_calls = g_host_pair_calls.load();
    t.pair_enqueue_ns = g_host_pair_enqueue_ns.load();
    t.pair_sync_ns = g_host_pair_sync_ns.load();
    t.single_calls = g_host_single_calls.load();
    t.single_enqueue_ns = g_host_single_enqueue_ns.load();
    t.single_sync_ns = g_host_single_sync_ns.load();
    return t;
}

void ModelRunner::copy_embed_rows(__nv_bfloat16* dst, const int32_t* tokens, int rows) const {
    const size_t C = static_cast<size_t>(cfg_.hidden_size);
    const size_t vocab_rows = static_cast<size_t>(t_embed_->meta.shape[0]);
    const auto* emb_table = reinterpret_cast<const __nv_bfloat16*>(t_embed_->ptr);
    for (int r = 0; r < rows; ++r) {
        int32_t tid = tokens[r];
        if (tid < 0 || static_cast<size_t>(tid) >= vocab_rows) tid = 0;
        std::memcpy(dst + static_cast<size_t>(r) * C,
                    emb_table + static_cast<size_t>(tid) * C,
                    C * sizeof(__nv_bfloat16));
    }
}

// slot >= 0 (prefill): when the spare host buffer of the slot holds the rows of exactly these tokens, it becomes the
// stage buffer and no row is copied. The buffer that it replaces is not in use: its H2D copy ended before the last
// synchronisation of the call that enqueued it.
void ModelRunner::lookup_embed_to_device(const int32_t* tokens, int rows, cudaStream_t stream, int slot) {
    const bool timed = rows > 1;  // not the 1-row decode step
    const auto embed_t0 = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const size_t C = static_cast<size_t>(cfg_.hidden_size);
    bool ready = false;
    if (slot >= 0 && slot < 2) {
        EmbedSpare& sp = embed_spare_[slot];
        if (sp.buf && rows > 0 && sp.tokens.size() == static_cast<size_t>(rows) &&
            std::memcmp(sp.tokens.data(), tokens, static_cast<size_t>(rows) * sizeof(int32_t)) == 0) {
            std::swap(h_embed_stage_, sp.buf);
            ready = true;
            g_embed_pre_hits.fetch_add(1);
        }
        sp.tokens.clear();
    }
    if (!ready) copy_embed_rows(h_embed_stage_, tokens, rows);
    cudaMemcpyAsync(d_embed_in_, h_embed_stage_,
                    static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16),
                    cudaMemcpyHostToDevice, stream);
    if (timed) {
        g_host_embed_calls.fetch_add(1);
        g_host_embed_rows.fetch_add(static_cast<uint64_t>(rows));
        g_host_embed_ns.fetch_add(host_ns_since(embed_t0));
    }
}

void ModelRunner::prestage_embed(int slot, const int32_t* tokens, int rows) {
    if (slot < 0 || slot >= 2) return;
    EmbedSpare& sp = embed_spare_[slot];
    sp.tokens.clear();
    if (!sp.buf || !tokens || rows <= 0 || rows > std::max(1, rcfg_.max_prefill_chunk)) return;
    copy_embed_rows(sp.buf, tokens, rows);
    sp.tokens.assign(tokens, tokens + rows);
}

void ModelRunner::hint_next_prefill(const int32_t* tokens, int rows, int slot) {
    if (slot < 0 || slot >= 2) return;
    embed_hint_[slot].clear();
    if (embed_spare_[slot].buf && tokens && rows > 0 && rows <= std::max(1, rcfg_.max_prefill_chunk))
        embed_hint_[slot].assign(tokens, tokens + rows);
}

void ModelRunner::swap_pair2_union_bufs() {
    Pair2Union& u = pair2_union_;
    std::swap(d_uq_, u.uq);
    d_embed_in_ = d_uq_;
    std::swap(d_uk_, u.uk);
    std::swap(d_uv_, u.uv);
    std::swap(d_ar_out_, u.ar_out);
    std::swap(d_msg_single_, u.msg_single);
    std::swap(d_gated_tmp_, u.gated_tmp);
    std::swap(d_zeta_, u.zeta);
    std::swap(d_ctrl_in_, u.ctrl_in);
    std::swap(d_q_raw_, u.q_raw);
    std::swap(d_k_raw_, u.k_raw);
    std::swap(d_v_raw_, u.v_raw);
    std::swap(d_k_conv_, u.k_conv);
    std::swap(d_v_conv_, u.v_conv);
    std::swap(d_k_dyn_, u.k_dyn);
    std::swap(d_v_dyn_, u.v_dyn);
    std::swap(d_rel_raw_, u.rel_raw);
    std::swap(d_gate_buf_, u.gate_buf);
    std::swap(d_sink_buf_, u.sink_buf);
    std::swap(d_attn_out_, u.attn_out);
    std::swap(d_proj_out_, u.proj_out);
    std::swap(d_swa_chunk_kv_, u.swa_chunk_kv);
    std::swap(d_router_scores_, u.router_scores);
}

// Orderings between the two CUDA streams of the pair prefill. Stream A is enqueued before stream B in each part
// of a visit, so an event is recorded before the other stream waits for it.
//   kPair2Rel, stream B: wait for the end of stream A's attention of this visit (A reads the shared d_rel_tab_
//       until then; B's next launches write it).
//   kPair2PostCtrl, stream A: when the MLP controller buffers of the first phase union lie in the rel table and
//       the alternate buffers are not in use, wait for the end of stream B's attention (B reads the table until
//       then). Not needed when all of A's part 2 waits (pair2_post_hits_tab_).
void ModelRunner::pair2_point(const PrefillPairCtx* pair, Pair2Point point, cudaStream_t stream) {
    if (!pair || !pair->two_streams) return;
    const bool is_b = pair->stream_idx == 1;
    if (point == kPair2Rel) {
        if (is_b) pair2_note(cudaStreamWaitEvent(stream, pair2_ev_[0][kPair2EvAttn], 0));
    } else if (!is_b && pair2_ctrl_hits_tab_ && !pair2_post_hits_tab_ && !pair2_ctrl_alt(pair)) {
        pair2_note(cudaStreamWaitEvent(stream, pair2_ev_[1][kPair2EvAttn], 0));
    }
}

// Stream A on two CUDA streams: the MLP controller role uses buffers of A's union that are free after A's Wo
// launch and do not lie in the rel table (see pair2_ctrl_alt_ok_). Schedule 5 (tests) keeps the event rule.
bool ModelRunner::pair2_ctrl_alt(const PrefillPairCtx* pair) const {
    return pair && pair->two_streams && pair->stream_idx == 0 && pair2_ctrl_hits_tab_ && pair2_ctrl_alt_ok_ &&
           (pair2_mask_ & 4) == 0;
}

void ModelRunner::enqueue_48_visits(int rows,
                                    int pos0,
                                    bool use_decode_meta,
                                    bool compute_logits,
                                    bool collect_taps,
                                    bool verify_all_rows,
                                    ActiveLocalSlot* slot,
                                    cudaStream_t stream,
                                    bool use_verify_meta,
                                    bool skip_embed_norm,
                                    const PrefillPairCtx* pair) {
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

    // The row-class switch (INK4060_ROWCLASS16) is for decode launches: a prefill chunk keeps its kernels.
    RowclassDecodeScope rowclass_scope(use_decode_meta || use_verify_meta || verify_all_rows);

    // 0. Embed RMSNorm -> blocks[0] (skipped when caller already normalized + injected multimodal image embeddings)
    if (!skip_embed_norm) {
        launch_rms_norm_bf16(d_embed_in_, nullptr,
                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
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
    // Pair prefill: only visit pair->visit, up to the router top-k (pair->visit == num_visits: no visit).
    const int v_first = pair ? pair->visit : 0;
    const int v_end = pair ? std::min(num_visits, pair->visit + 1) : num_visits;
    for (int v = v_first; v < v_end; ++v) {
        const VisitSpec& vs = cfg_.visits[v];
        const LayerWeights& lw = layers_[vs.physical_layer];
        const int blk_idx = vs.physical_layer / block_sz;
        const int pos_in_blk = vs.physical_layer % block_sz;

        // Snapshot previous pass's core blocks at start of core pass 1 and pass 2 (9 MiB BF16 vs 432 MiB FP32!)
        if (vs.uses_controller && vs.physical_layer == cfg_.loop.core_start) {
            const int b0 = core_start_blk + 1;
            const int b1 = (core_blks >= 2) ? (core_start_blk + 2) : b0;
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16);
            cudaMemcpyAsync(d_msg_bank0_, d_blocks_[b0], bank_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_msg_bank1_, d_blocks_[b1], bank_bytes, cudaMemcpyDeviceToDevice, stream);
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
            launch_dspark_scatter_tap(static_cast<const __nv_bfloat16*>(part_ptr), d_tap_buf_,
                                      rows, vs.drafter_tap_idx, 4, C, stream);
        }
        const float* attn_q = (vs.physical_layer == 0)
                                  ? nullptr
                                  : reinterpret_cast<const float*>(t_attn_queries_[vs.physical_layer - 1]->ptr);
        const int nq = vs.is_global ? 3 : 1;
        launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);

        // Optional loop controllers (attn, k, v) + pre-attention RMSNorms
        const __nv_bfloat16* uq_ptr = d_uq_;
        const __nv_bfloat16* uk_ptr = d_uk_;
        const __nv_bfloat16* uv_ptr = d_uv_;
        const size_t rc = static_cast<size_t>(rows) * C;

        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            // The three roles in one fused launch (prefill chunk of more than 16 rows; node-p7a); else, or when the
            // path is off, the reference launches. d_msg_single_, d_gated_tmp_, d_zeta_ and d_ctrl_in_ are not
            // written by the fused launch.
            CtrlPfArgs pa{};
            const float* const pf_h[3] = {hq_in, hk_in, hv_in};
            const float* const pf_q[3] = {qm + static_cast<size_t>(2 * j) * C, qkv + static_cast<size_t>(2 * j) * C,
                                          qkv + static_cast<size_t>(2 * j + 1) * C};
            const ControllerWeights* const pf_c[3] = {&lw.ctrl_attn, &lw.ctrl_k, &lw.ctrl_v};
            const __nv_bfloat16* const pf_n[3] = {nq_w, nk_w, nv_w};
            __nv_bfloat16* const pf_u[3] = {d_uq_, d_uk_, d_uv_};
            for (int r = 0; r < 3; ++r) {
                pa.query[r] = pf_q[r];
                pa.h[r] = pf_h[r];
                pa.down[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->down->ptr);
                pa.forget[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->forget->ptr);
                pa.gain[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->gain->ptr);
                pa.norm_w[r] = pf_n[r];
                pa.u[r] = pf_u[r];
            }
            if (!launch_loop_ctrl_prefill(d_msg_bank0_, d_msg_bank1_, pa, 3, rows, C, RANK, EPS, stream)) {
                // Role 0 (attn/q) -> d_uq_
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate(hq_in, d_msg_single_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.down->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.forget->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.gain->ptr),
                                 d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream);

                // Role 1 (k) -> d_uk_
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate(hk_in, d_msg_single_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.down->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.forget->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.gain->ptr),
                                 d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream);

                // Role 2 (v) -> d_uv_
                launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                          d_msg_single_, rows, C, EPS, stream);
                launch_loop_gate(hv_in, d_msg_single_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.down->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.forget->ptr),
                                 reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.gain->ptr),
                                 d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream, d_ctrl_in_);
                launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream);
            }
        } else if (vs.is_global) {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + rc,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream);
        } else {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream);
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }

        // Attention projections
        {
            const LinearJob jobs[5] = {{uq_ptr, lw.wq_du, d_q_raw_, nullptr, Q},
                                       {uk_ptr, lw.wk_dv, d_k_raw_, nullptr, KV},
                                       {uv_ptr, lw.wv_dv, d_v_raw_, nullptr, KV},
                                       {uq_ptr, lw.wr_du, d_rel_raw_, nullptr, H * DREL},
                                       {uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, Q}};
            launch_linears(jobs, 5, rows, C, stream);
        }
        launch_rowdot_bf16(uq_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.attn_sink_proj->ptr),
                           d_sink_buf_, nullptr, rows, H, C, 0, stream);

        // Visit ShortConv state pointers
        float* v_conv = conv_base + static_cast<size_t>(v) * conv_stride;
        float* k_conv_st = v_conv + 6 * C;
        float* v_conv_st = v_conv + 6 * C + 3 * KV;

        // If verifying a speculative block, record pre-conv inputs for bit-exact ShortConv rewind!
        constexpr size_t kMaxVerify = 8;
        __nv_bfloat16* v_saved_x =
            (verify_all_rows && d_verify_sconv_x_)
                ? (d_verify_sconv_x_ + static_cast<size_t>(v) * kMaxVerify * (2ULL * C + 2ULL * KV))
                : nullptr;
        if (v_saved_x) {
            cudaMemcpyAsync(v_saved_x + 2ULL * kMaxVerify * C, d_k_raw_,
                            static_cast<size_t>(rows) * KV * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(v_saved_x + 2ULL * kMaxVerify * C + kMaxVerify * KV, d_v_raw_,
                            static_cast<size_t>(rows) * KV * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }

        // K/V ShortConv (dynamic on global, static on local)
        if (vs.is_global) {
            launch_rowdot_bf16(uk_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_proj->ptr),
                               nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream);
            launch_rowdot_bf16(uv_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_proj->ptr),
                               nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream);
            launch_sconv_batch(d_k_raw_, k_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                               d_k_dyn_, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream);
            launch_sconv_batch(d_v_raw_, v_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                               d_v_dyn_, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream);
        } else {
            launch_sconv_batch(d_k_raw_, k_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                               nullptr, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream);
            launch_sconv_batch(d_v_raw_, v_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                               nullptr, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream);
        }

        // Rel table + KV write + Attention
        const auto* q_scale = reinterpret_cast<const __nv_bfloat16*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const __nv_bfloat16*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const __nv_bfloat16*>(lw.rel_logits_proj->ptr);

        if (use_decode_meta) {
            launch_rel_table_decode_meta(d_rel_raw_, rel_scale, rel_proj, d_step_meta_, d_rel_tab_,
                                         H, DREL, REXT, vs.is_global ? 1 : 0,
                                         cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                         stream);
            if (vs.is_global) {
                launch_kv_write_paged_k8v4_decode_meta(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                       d_step_meta_, vs.global_visit_idx, cfg_.num_global_visits,
                                                       KVH, cfg_.qk_l2_clip_threshold, EPS, stream,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4);
                launch_paged_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                   global_kv_slab, d_block_table_, d_step_meta_,
                                                   d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                   vs.global_visit_idx, cfg_.num_global_visits, H, KVH, REXT,
                                                   cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                                   cfg_.log_scaling_alpha, stream,
                                                   host_kv_slab, vram_blocks, kv_is_k4v4);
            } else {
                launch_kv_write_swa_k8v4_decode_meta(d_k_conv_, d_v_conv_, swa_rings, d_step_meta_,
                                                     vs.local_visit_idx, WIN, KVH,
                                                     cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
                launch_swa_attn_k8v4_decode_meta(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                                 swa_rings, d_step_meta_, d_attn_part_o_, d_attn_part_ml_, d_attn_out_,
                                                 vs.local_visit_idx, WIN, H, KVH, REXT,
                                                 cfg_.qk_l2_clip_threshold, stream, kv_is_k4v4);
            }
        } else {
            const DecodeStepMeta* v_meta = use_verify_meta ? d_step_meta_ : nullptr;
            pair2_point(pair, kPair2Rel, stream);
            // Prefill chunk: when the path is on for this visit kind, the attention launch makes the relative bias.
            const RelInlineSrc rel_src{d_rel_raw_, rel_scale, rel_proj, d_rel_tab_, DREL, cfg_.rel_l2_clip_threshold};
            const RelInlineSrc* rel_inl = (!use_verify_meta && rows > 8 && prefill_rel_inline_on(vs.is_global)) ? &rel_src : nullptr;
            if (!rel_inl) {
                launch_rel_table_prefill(d_rel_raw_, rel_scale, rel_proj, pos0, d_rel_tab_,
                                         rows, H, DREL, REXT, vs.is_global ? 1 : 0,
                                         cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                         stream, v_meta);
            }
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
                                             host_kv_slab, vram_blocks, kv_is_k4v4, nullptr, rel_inl);
                }
            } else {
                // Stage new chunk linearly so live past ring slots aren't overwritten before prefill attention reads them!
                launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                    cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
                // Verify launch (1..8 rows): the launcher of the fused round with one stream (same output bits as
                // launch_attn_k8v4_prefill; it uses the decode-round fast kernel). INK4060_SOLO_LOCAL_FAST=0: off.
                if ((use_verify_meta || verify_all_rows) && rows <= 8 && solo_local_fast_route()) {
                    AttnLocalMultiArgs la{};
                    la.q_raw[0] = d_q_raw_;
                    la.rel_tab[0] = d_rel_tab_;
                    la.sink[0] = d_sink_buf_;
                    la.gate[0] = d_gate_buf_;
                    la.ring[0] = swa_rings;
                    la.chunk[0] = d_swa_chunk_kv_;
                    la.out[0] = d_attn_out_;
                    la.meta[0] = v_meta;
                    la.pos0[0] = pos0;
                    la.rows[0] = rows;
                    launch_attn_k8v4_local_multi(la, 1, q_scale, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                                 H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                                 cfg_.log_scaling_alpha, kv_is_k4v4, stream);
                } else {
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             swa_rings, nullptr, d_swa_chunk_kv_, d_attn_out_,
                                             pos0, rows, 0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold,
                                             cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream,
                                             nullptr, 0, kv_is_k4v4, v_meta, rel_inl);
                }
                launch_swa_commit_chunk_k8v4(d_swa_chunk_kv_, swa_rings, pos0, rows,
                                             vs.local_visit_idx, WIN, KVH, stream, kv_is_k4v4, v_meta);
            }
        }

        // Two CUDA streams: the caller enqueues the rest of the visit (enqueue_post_attn) after the pre-attention
        // part of the other stream.
        if (pair && pair->pre_only) return;
        enqueue_post_attn(v, rows, slot, stream, v_saved_x, pair);
        // Pair prefill: the experts of this visit run for both streams in prefill_pair_with_taps.
        if (pair) return;
        if (d_moe_trace_) trace_moe_pick(v, rows, stream);

        const QuantType moe_qt = lw.moe_w13->meta.qtype;
        // One decision for the visit (the row-class switch counts it): m16 kernels, or the FP32 decode / verify kernels.
        const bool moe_m16 = rows <= 12 && moe_qt != QuantType::MXFP8 && moe_use_m16(rows);
        if (rows == 1 && !moe_m16) {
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
                    d_moe_w2_, d_moe_out_, KTOP, C, M, stream);
            } else if (moe_qt == QuantType::MXFP8) {
                launch_moe_mxfp8_w13_swiglu_decode(
                    d_uq_, d_moe_pick_,
                    lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
                    d_moe_act_, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
                launch_moe_mxfp8_w2_combine_decode(
                    d_moe_act_, d_moe_pick_, d_moe_wts_,
                    lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
                    d_moe_w2_, d_moe_out_, KTOP, C, M, stream);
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
                    d_moe_w2_, d_moe_out_, KTOP, C, M, stream);
            }
        } else if (rows <= 12) {
            launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                            rows, KTOP, E, 16, stream);
            const int max_items = std::min(rows * KTOP, E);
            if (moe_qt == QuantType::NVFP4 && moe_m16) {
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
            } else if (moe_qt == QuantType::NF3_G32_E4M3 && moe_m16) {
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
            launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream);
        } else {
            enqueue_moe_prefill(lw, d_uq_, d_moe_pick_, d_moe_wts_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                                d_moe_act_, d_moe_w2_, d_moe_out_, rows, stream);
        }

        if (v_saved_x) {
            cudaMemcpyAsync(v_saved_x + kMaxVerify * C, d_moe_out_,
                            static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
        }
        enqueue_mlp_sconv(v, rows, d_moe_out_, slot, stream);
    }

    // 2. Final output AttnRes + Norm (+ Tap 48 capture) + Unembed + Softcap + Top-1
    if (collect_taps || verify_all_rows) {
        AttnResBlocks fin_arb{};
        const int fin_n = std::min(8, max_phys_blocks);
        for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b];
        launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_, 1,
                           reinterpret_cast<const float*>(t_output_query_->ptr),
                           d_ar_out_, 1, rows, C, EPS, stream);
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr),
                             d_uq_, rows, C, EPS, stream);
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
        const __nv_bfloat16* fin_part = d_partial_bf16_ + last_off;
        launch_attn_res_ar(fin_arb, fin_n, fin_part, 1,
                           reinterpret_cast<const float*>(t_output_query_->ptr),
                           d_ar_out_, 1, 1, C, EPS, stream);
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr),
                             d_uq_, 1, C, EPS, stream);
        launch_linear(d_uq_, t_unembed_, nullptr, d_logits_, 1, VOCAB, C, stream);
        if (cfg_.final_logit_softcapping > 0.0f) {
            launch_softcap_fp32(d_logits_, VOCAB, cfg_.final_logit_softcapping, stream);
        }
        launch_top1_fp32(d_logits_, VOCAB, VOCAB, 1, d_top1_val_, d_top1_id_, stream);
    }
}

void ModelRunner::enqueue_post_attn(int v, int rows, ActiveLocalSlot* slot, cudaStream_t stream, __nv_bfloat16* saved_x,
                                    const PrefillPairCtx* pair) {
    const int C = cfg_.hidden_size;
    const int Q = cfg_.q_width();
    const int E = cfg_.n_routed_experts;
    const int KTOP = cfg_.num_experts_per_tok;
    const int RANK = cfg_.loop.gate_rank;
    const float EPS = cfg_.rms_norm_eps;
    const VisitSpec& vs = cfg_.visits[v];
    const LayerWeights& lw = layers_[vs.physical_layer];
    const int block_sz = cfg_.n_layers_per_attn_res_block;
    const int blk_idx = vs.physical_layer / block_sz;
    const int pos_in_blk = vs.physical_layer % block_sz;
    float* attn_conv_st = static_cast<float*>(slot->conv_state_vram) + static_cast<size_t>(v) * cfg_.conv_state_floats_per_visit();
    __nv_bfloat16* const moe_x = pair ? pair->x : d_uq_;

    // Output projection + attn_sconv (mode 1 -> resid_fp32)
    launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream);
    if (saved_x) {
        cudaMemcpyAsync(saved_x, d_proj_out_,
                        static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
    }
    const __nv_bfloat16* sconv_base = (pos_in_blk == 0) ? nullptr : d_partial_bf16_;
    launch_sconv_batch(d_proj_out_, attn_conv_st,
                       reinterpret_cast<const __nv_bfloat16*>(lw.attn_sconv_w->ptr),
                       nullptr, sconv_base, d_resid_fp32_, nullptr, rows, 0, C, 1, stream);

    // Pre-MLP Block AttnRes `ar` (blocks[0..blk_idx] + FP32 resid)
    AttnResBlocks mlp_arb{};
    const int mlp_n_blocks = blk_idx + 1;
    for (int b = 0; b < mlp_n_blocks; ++b) mlp_arb.ptr[b] = d_blocks_[b];
    launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0,
                       reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr),
                       d_ar_out_, 1, rows, C, EPS, stream);

    // MLP role: message, gate and RMSNorm in one fused launch for a prefill chunk of more than 16 rows (node-p7a).
    // The gate output is then not written to d_ar_out_; its only reader is the RMSNorm below, and the next AttnRes
    // launch writes d_ar_out_ again. Else, or when the path is off, the reference launches.
    bool ctrl_fused = false;
    if (vs.uses_controller) {
        const int j = vs.physical_layer - cfg_.loop.core_start;
        const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
        pair2_point(pair, kPair2PostCtrl, stream);
        CtrlPfArgs pm{};
        pm.query[0] = qm + static_cast<size_t>(2 * j + 1) * C;
        pm.h[0] = d_ar_out_;
        pm.down[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.down->ptr);
        pm.forget[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.forget->ptr);
        pm.gain[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.gain->ptr);
        pm.norm_w[0] = reinterpret_cast<const __nv_bfloat16*>(lw.mlp_norm->ptr);
        pm.u[0] = moe_x;
        ctrl_fused = launch_loop_ctrl_prefill(d_msg_bank0_, d_msg_bank1_, pm, 1, rows, C, RANK, EPS, stream);
        if (!ctrl_fused) {
            // Scratch of this role: message, zeta, norm-concat input (other places for stream A on two CUDA streams).
            const bool alt = pair2_ctrl_alt(pair);
            float* const msg = alt ? reinterpret_cast<float*>(d_uq_) : d_msg_single_;
            __nv_bfloat16* const zeta = alt ? d_uv_ : d_zeta_;
            __nv_bfloat16* const ctrl_in = alt ? d_gate_buf_ : d_ctrl_in_;
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                      msg, rows, C, EPS, stream);
            launch_loop_gate(d_ar_out_, msg,
                             reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.down->ptr),
                             reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.forget->ptr),
                             reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.gain->ptr),
                             zeta, d_ar_out_, rows, C, RANK, EPS, stream, ctrl_in);
        }
    }
    if (!ctrl_fused) {
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const __nv_bfloat16*>(lw.mlp_norm->ptr),
                             moe_x, rows, C, EPS, stream);
    }

    // MoE Router + Top-K + Experts
    launch_rowdot_bf16(moe_x, reinterpret_cast<const __nv_bfloat16*>(lw.moe_gate_w->ptr),
                       nullptr, d_router_scores_, rows, E, C, 1, stream);
    launch_moe_topk(d_router_scores_,
                    cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                    pair ? pair->pick : d_moe_pick_, pair ? pair->wts : d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
}

void ModelRunner::enqueue_moe_prefill(const LayerWeights& lw, const __nv_bfloat16* x, const int32_t* pick,
                                      const float* wts, int32_t* items, int32_t* members, int32_t* item_count,
                                      __nv_bfloat16* act, __nv_bfloat16* w2, __nv_bfloat16* out, int rows,
                                      cudaStream_t stream) {
    const int C = cfg_.hidden_size;
    const int E = cfg_.n_routed_experts;
    const int KTOP = cfg_.num_experts_per_tok;
    const int M = cfg_.intermediate_size;
    const QuantType moe_qt = lw.moe_w13->meta.qtype;
    launch_moe_plan(pick, items, members, item_count,
                    rows, KTOP, E, 64, stream);
    const int max_items = std::min(rows * KTOP, (rows * KTOP + 63) / 64 + E);
    if (moe_qt == QuantType::NVFP4) {
        launch_moe_nvfp4_w13_swiglu_prefill(
            x, items, item_count, members,
            lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
            reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(2)),
            reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
            act, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
        launch_moe_nvfp4_w2_prefill(
            act, items, item_count, members,
            lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
            reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(2)),
            reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
            w2, max_items, C, M, stream);
    } else if (moe_qt == QuantType::MXFP8) {
        launch_moe_mxfp8_w13_swiglu_prefill(
            x, items, item_count, members,
            lw.moe_w13->sub_ptr(0), lw.moe_w13->sub_ptr(1),
            act, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
        launch_moe_mxfp8_w2_prefill(
            act, items, item_count, members,
            lw.moe_w2->sub_ptr(0), lw.moe_w2->sub_ptr(1),
            w2, max_items, C, M, stream);
    } else {
        launch_moe_nf3_w13_swiglu_prefill(
            x, items, item_count, members,
            reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(0)),
            reinterpret_cast<const uint32_t*>(lw.moe_w13->sub_ptr(1)),
            lw.moe_w13->sub_ptr(2),
            reinterpret_cast<const float*>(lw.moe_w13->sub_ptr(3)),
            act, max_items, KTOP, M, C, cfg_.mlp_gate_softcap, cfg_.mlp_up_softcap, stream);
        launch_moe_nf3_w2_prefill(
            act, items, item_count, members,
            reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
            reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
            lw.moe_w2->sub_ptr(2),
            reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
            w2, max_items, C, M, stream);
    }
    launch_moe_combine_batch(w2, pick, wts, out, rows, KTOP, C, stream);
}

void ModelRunner::enqueue_mlp_sconv(int v, int rows, const __nv_bfloat16* moe_out, ActiveLocalSlot* slot,
                                    cudaStream_t stream) {
    const int C = cfg_.hidden_size;
    const VisitSpec& vs = cfg_.visits[v];
    const LayerWeights& lw = layers_[vs.physical_layer];
    const int block_sz = cfg_.n_layers_per_attn_res_block;
    const int blk_idx = vs.physical_layer / block_sz;
    const int max_phys_blocks = cfg_.num_hidden_layers / block_sz;
    float* mlp_conv_st = static_cast<float*>(slot->conv_state_vram) +
                         static_cast<size_t>(v) * cfg_.conv_state_floats_per_visit() + 3 * C;
    // mlp_sconv (mode 2): write directly to blocks[blk_idx+1] when closing a non-final physical block!
    __nv_bfloat16* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks))
                                 ? d_blocks_[blk_idx + 1]
                                 : d_partial_bf16_;
    launch_sconv_batch(moe_out, mlp_conv_st,
                       reinterpret_cast<const __nv_bfloat16*>(lw.mlp_sconv_w->ptr),
                       nullptr, nullptr, d_resid_fp32_, mlp_dst, rows, 0, C, 2, stream);
}

void ModelRunner::swap_pair_stream_bufs() {
    for (int i = 0; i < 8; ++i) std::swap(d_blocks_[i], d_pair_blocks_[i]);
    std::swap(d_partial_bf16_, d_pair_partial_);
    std::swap(d_resid_fp32_, d_pair_resid_);
    std::swap(d_msg_bank0_, d_pair_bank0_);
    std::swap(d_msg_bank1_, d_pair_bank1_);
    std::swap(d_tap_buf_, d_pair_taps_);
    std::swap(d_block_table_, d_pair_block_table_);
    std::swap(h_embed_stage_, h_pair_embed_stage_);
    std::swap(h_block_table_stage_, h_pair_block_table_stage_);
}

void ModelRunner::prefill_pair_with_taps(PrefillPairSlice& a, PrefillPairSlice& b, bool* batched) {
    if (batched) *batched = false;
    // Embed hints are for this call only (a call that does not get to its end drops them).
    const std::vector<int32_t> hint[2] = {std::move(embed_hint_[0]), std::move(embed_hint_[1])};
    embed_hint_[0].clear();
    embed_hint_[1].clear();
    PrefillPairSlice* sl[2] = {&a, &b};
    ActiveLocalSlot* slots[2] = {nullptr, nullptr};
    // Self pair (INK4060_PF_SELF): slice B is the chunk of the same sequence right after slice A. In each visit the
    // launches of A are enqueued before those of B, so B reads the KV, the local ring and the ShortConv state that
    // A wrote in that visit: the same inputs as in two calls of prefill_with_taps, one after the other.
    const bool self = a.seq && a.seq == b.seq && b.follows_a && b.tokens == a.tokens + a.num_tokens;
    bool pair_ok = moe_prefill_batch_ready() && !d_moe_trace_ && a.seq && b.seq && (a.seq != b.seq || self) &&
                   prefill_pair_rows_ok(a.num_tokens, b.num_tokens, rcfg_.max_prefill_chunk);
    if (pair_ok) {
        slots[0] = a.seq->pin_active_slot(*kv_pool_);
        slots[1] = self ? slots[0] : b.seq->pin_active_slot(*kv_pool_);
        // Both streams need their own resident slot at the same time (a virtual-slot swap for B can take A's).
        pair_ok = slots[0] && slots[1] &&
                  (self || (slots[0] != slots[1] && a.seq->pin_active_slot(*kv_pool_) == slots[0]));
    }
    if (pair_ok && self) {
        const int target_total = a.seq->num_tokens + a.num_tokens + b.num_tokens;
        pair_ok = target_total <= rcfg_.max_seq_len && ensure_seq_blocks(*a.seq, target_total);
    }
    for (int s = 0; s < 2 && pair_ok && !self; ++s) {
        const int target_total = sl[s]->seq->num_tokens + sl[s]->num_tokens;
        pair_ok = target_total <= rcfg_.max_seq_len && ensure_seq_blocks(*sl[s]->seq, target_total);
    }
    if (!pair_ok) {
        // Same calls as the scheduler makes without the switch; each call reports its own error.
        for (int s = 0; s < 2; ++s) {
            if (self && s == 1 && !sl[0]->ok) {
                // Self pair: chunk B starts where chunk A ends; without A it does not run.
                sl[1]->ok = false;
                sl[1]->err = sl[0]->err;
                continue;
            }
            sl[s]->err.clear();
            sl[s]->ok = sl[s]->seq && prefill_with_taps(*sl[s]->seq, sl[s]->tokens, sl[s]->num_tokens, false, sl[s]->tap_cb,
                                                        nullptr, nullptr, &sl[s]->err);
        }
        return;
    }

    const auto pair_t0 = std::chrono::steady_clock::now();
    const int C = cfg_.hidden_size;
    const int KTOP = cfg_.num_experts_per_tok;
    const int num_visits = cfg_.num_visits();
    const int rows[2] = {a.num_tokens, b.num_tokens};
    const int pos0[2] = {a.seq->num_tokens, self ? a.seq->num_tokens + a.num_tokens : b.seq->num_tokens};
    const bool taps[2] = {static_cast<bool>(a.tap_cb) && d_tap_buf_ != nullptr,
                          static_cast<bool>(b.tap_cb) && d_pair_taps_ != nullptr};
    const size_t row_off[2] = {0, static_cast<size_t>(rows[0])};

    // INK4060_PF_PAIR2: stream A on the engine's CUDA stream, stream B on the second one; else both on the first.
    // A self pair stays on one CUDA stream: B's launches of a visit depend on A's.
    const bool two = pair2_stream_ != nullptr && pair2_mask_ != 0 && !self;
    if (two) {
        cudaStream_t st[2] = {stream_, pair2_stream_};
        pair2_err_ = cudaSuccess;
        // Stream B uses the second buffer set and the second phase union: every launch of B is between two swaps.
        auto swap_b = [&](int s) {
            if (s == 1) {
                swap_pair_stream_bufs();
                swap_pair2_union_bufs();
            }
        };
        for (int s = 0; s < 2; ++s) {
            swap_b(s);
            upload_block_table(*sl[s]->seq, st[s]);
            swap_b(s);
        }
        for (int v = 0; v < num_visits; ++v) {
            const LayerWeights& lw = layers_[cfg_.visits[v].physical_layer];
            PrefillPairCtx ctx[2];
            for (int s = 0; s < 2; ++s) {
                ctx[s] = PrefillPairCtx{v, d_pair_x_ + row_off[s] * C, d_pair_pick_ + row_off[s] * KTOP,
                                        d_pair_wts_ + row_off[s] * KTOP, s, true, true};
            }
            // Part 1 of the visit, A then B: up to the end of the attention.
            for (int s = 0; s < 2; ++s) {
                swap_b(s);
                if (v == 0) lookup_embed_to_device(sl[s]->tokens, rows[s], st[s], s);
                enqueue_48_visits(rows[s], pos0[s], false, false, taps[s], false, slots[s], st[s], false, v != 0, &ctx[s]);
                pair2_note(cudaEventRecord(pair2_ev_[s][kPair2EvAttn], st[s]));
                swap_b(s);
            }
            // Part 2, A then B: Wo .. router top-k. A's part 2 runs beside B's part 1.
            for (int s = 0; s < 2; ++s) {
                swap_b(s);
                if (s == 0 && pair2_post_hits_tab_) pair2_note(cudaStreamWaitEvent(st[0], pair2_ev_[1][kPair2EvAttn], 0));
                enqueue_post_attn(v, rows[s], slots[s], st[s], nullptr, &ctx[s]);
                swap_b(s);
            }
            // Join: the batched MoE on the first CUDA stream after both streams; then the MLP ShortConv of each.
            pair2_note(cudaEventRecord(pair2_ev_[1][kPair2EvDone], st[1]));
            pair2_note(cudaStreamWaitEvent(st[0], pair2_ev_[1][kPair2EvDone], 0));
            enqueue_moe_prefill(lw, d_pair_x_, d_pair_pick_, d_pair_wts_, d_pair_items_, d_pair_members_, d_pair_item_count_,
                                d_pair_act_, d_pair_w2_, d_pair_out_, rows[0] + rows[1], st[0]);
            pair2_note(cudaEventRecord(pair2_ev_[0][kPair2EvJoin], st[0]));
            pair2_note(cudaStreamWaitEvent(st[1], pair2_ev_[0][kPair2EvJoin], 0));
            for (int s = 0; s < 2; ++s) {
                swap_b(s);
                enqueue_mlp_sconv(v, rows[s], d_pair_out_ + row_off[s] * C, slots[s], st[s]);
                swap_b(s);
            }
        }
        // The part after the visits and the tap callbacks use the first CUDA stream, after all work of the second.
        pair2_note(cudaEventRecord(pair2_ev_[1][kPair2EvDone], st[1]));
        pair2_note(cudaStreamWaitEvent(st[0], pair2_ev_[1][kPair2EvDone], 0));
        for (int s = 0; s < 2; ++s) {
            sl[s]->ok = true;
            sl[s]->err.clear();
            if (!taps[s]) continue;
            swap_b(s);
            const PrefillPairCtx fin{num_visits, nullptr, nullptr, nullptr};
            enqueue_48_visits(rows[s], pos0[s], false, false, true, false, slots[s], st[0], false, true, &fin);
            const __nv_bfloat16* tap_buf = d_tap_buf_;
            swap_b(s);
            if (!sl[s]->tap_cb(tap_buf, pos0[s], rows[s], &sl[s]->err)) sl[s]->ok = false;
        }
    } else {
        // Stream B uses the second buffer set: every launch of B is between two swaps.
        for (int s = 0; s < 2; ++s) {
            if (s == 1) swap_pair_stream_bufs();
            upload_block_table(*sl[s]->seq, stream_);
            if (s == 1) swap_pair_stream_bufs();
        }
        for (int v = 0; v < num_visits; ++v) {
            for (int s = 0; s < 2; ++s) {
                if (s == 1) swap_pair_stream_bufs();
                // d_embed_in_ is in the phase union: the embed lookup of a stream is right before its visit 0.
                if (v == 0) lookup_embed_to_device(sl[s]->tokens, rows[s], stream_, s);
                const PrefillPairCtx ctx{v, d_pair_x_ + row_off[s] * C, d_pair_pick_ + row_off[s] * KTOP,
                                         d_pair_wts_ + row_off[s] * KTOP};
                enqueue_48_visits(rows[s], pos0[s], false, false, taps[s], false, slots[s], stream_, false, v != 0, &ctx);
                if (s == 1) swap_pair_stream_bufs();
            }
            const LayerWeights& lw = layers_[cfg_.visits[v].physical_layer];
            enqueue_moe_prefill(lw, d_pair_x_, d_pair_pick_, d_pair_wts_, d_pair_items_, d_pair_members_, d_pair_item_count_,
                                d_pair_act_, d_pair_w2_, d_pair_out_, rows[0] + rows[1], stream_);
            for (int s = 0; s < 2; ++s) {
                if (s == 1) swap_pair_stream_bufs();
                enqueue_mlp_sconv(v, rows[s], d_pair_out_ + row_off[s] * C, slots[s], stream_);
                if (s == 1) swap_pair_stream_bufs();
            }
        }
        for (int s = 0; s < 2; ++s) {
            sl[s]->ok = true;
            sl[s]->err.clear();
            if (self && s == 1 && !sl[0]->ok) {
                // Self pair: the taps of B follow those of A in the drafter context.
                sl[1]->ok = false;
                sl[1]->err = sl[0]->err;
                continue;
            }
            if (!taps[s]) continue;
            if (s == 1) swap_pair_stream_bufs();
            // Part after the visits: final AttnRes + norm + tap 48 of this stream.
            const PrefillPairCtx fin{num_visits, nullptr, nullptr, nullptr};
            enqueue_48_visits(rows[s], pos0[s], false, false, true, false, slots[s], stream_, false, true, &fin);
            const __nv_bfloat16* tap_buf = d_tap_buf_;
            if (s == 1) swap_pair_stream_bufs();
            if (!sl[s]->tap_cb(tap_buf, pos0[s], rows[s], &sl[s]->err)) sl[s]->ok = false;
        }
    }
    // Embed double buffer: the rows of the next chunks while the GPU has the work of this call.
    for (int s = 0; s < 2; ++s) prestage_embed(s, hint[s].data(), static_cast<int>(hint[s].size()));
    std::string sync_err;
    const auto pair_t1 = std::chrono::steady_clock::now();
    bool synced = check_cuda(cudaStreamSynchronize(stream_), "prefill pair sync", &sync_err);
    if (two) {
        synced = check_cuda(cudaStreamSynchronize(pair2_stream_), "prefill pair sync (second stream)", &sync_err) && synced;
        // A failed event call means that an ordering was not in force: the chunk is not valid.
        synced = check_cuda(pair2_err_, "prefill pair event", &sync_err) && synced;
    }
    g_host_pair_calls.fetch_add(1);
    g_host_pair_enqueue_ns.fetch_add(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(pair_t1 - pair_t0).count()));
    g_host_pair_sync_ns.fetch_add(host_ns_since(pair_t1));
    if (!synced) {
        for (int s = 0; s < 2; ++s) {
            sl[s]->ok = false;
            sl[s]->err = sync_err;
        }
        return;
    }
    // As prefill_with_taps: the KV of the chunk is written; a tap callback error leaves the sequence not advanced.
    for (int s = 0; s < 2; ++s) {
        if (!sl[s]->ok) continue;
        sl[s]->seq->num_tokens = pos0[s] + rows[s];
        slots[s]->current_pos = pos0[s] + rows[s];
    }
    g_moe_pf_batch_pairs.fetch_add(1);
    if (two) g_pf_pair2_pairs.fetch_add(1);
    if (self) g_pf_self_pairs.fetch_add(1);
    if (batched) *batched = true;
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
    // Embed hint of slot 0: for this call only (a call that does not get to its end drops it).
    const std::vector<int32_t> hint = std::move(embed_hint_[0]);
    embed_hint_[0].clear();
    embed_hint_[1].clear();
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

    const auto single_t0 = std::chrono::steady_clock::now();
    uint64_t single_sync_ns = 0;
    // The syncs of this call are timed; the rest of the call is host time beside the GPU work.
    auto timed_sync = [&](const char* what) {
        const auto s0 = std::chrono::steady_clock::now();
        const bool ok = check_cuda(cudaStreamSynchronize(stream_), what, err);
        single_sync_ns += host_ns_since(s0);
        return ok;
    };
    auto publish_single = [&]() {
        const uint64_t total = host_ns_since(single_t0);
        g_host_single_calls.fetch_add(1);
        g_host_single_sync_ns.fetch_add(single_sync_ns);
        g_host_single_enqueue_ns.fetch_add(total > single_sync_ns ? total - single_sync_ns : 0);
    };
    upload_block_table(seq, stream_);

    const bool want_taps = static_cast<bool>(tap_cb) && (d_tap_buf_ != nullptr);
    const int max_chunk = std::max(1, rcfg_.max_prefill_chunk);
    const int C = cfg_.hidden_size;
    const int base_tokens = seq.num_tokens;
    const bool self_pairs = prefill_self_pair_calls_ && moe_prefill_batch_ready() && !d_moe_trace_ &&
                            (!image_embeds || image_embeds->empty());
    int done = 0;
    while (done < num_tokens) {
        const int chunk = std::min(max_chunk, num_tokens - done);
        const bool is_last = (done + chunk == num_tokens);
        const int pos0 = base_tokens + done;

        // INK4060_PF_SELF: this chunk and the next one of the call in lockstep, with the MoE launches of the two
        // batched (prefill_pair_with_taps, self pair). Not for a chunk that gives the logits of the call.
        if (self_pairs && !is_last) {
            const int chunk_b = std::min(max_chunk, num_tokens - done - chunk);
            const bool b_last = (done + chunk + chunk_b == num_tokens);
            if (!(b_last && compute_logits) && prefill_pair_rows_ok(chunk, chunk_b, max_chunk)) {
                PrefillPairSlice xa, xb;
                xa.seq = &seq; xa.tokens = tokens + done; xa.num_tokens = chunk; xa.tap_cb = tap_cb;
                xb.seq = &seq; xb.tokens = tokens + done + chunk; xb.num_tokens = chunk_b; xb.tap_cb = tap_cb;
                xb.follows_a = true;
                // Embed double buffer: the rows of the two chunks after this pair.
                const int left = num_tokens - done - chunk - chunk_b;
                if (left > 0) hint_next_prefill(tokens + done + chunk + chunk_b, std::min(max_chunk, left), 0);
                if (left > max_chunk) {
                    hint_next_prefill(tokens + done + chunk + chunk_b + max_chunk, std::min(max_chunk, left - max_chunk), 1);
                }
                seq.num_tokens = pos0;
                slot->current_pos = pos0;
                prefill_pair_with_taps(xa, xb, nullptr);
                seq.num_tokens = base_tokens;
                slot->current_pos = base_tokens;
                if (!xa.ok || !xb.ok) {
                    if (err) *err = !xa.ok ? xa.err : xb.err;
                    return false;
                }
                done += chunk + chunk_b;
                continue;
            }
        }

        lookup_embed_to_device(tokens + done, chunk, stream_, 0);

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
                                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                                             d_blocks_[0], chunk, C, cfg_.rms_norm_eps, stream_);
                        chunk_has_img = true;
                    }
                    const int dst_row = ov0 - pos0;
                    const int src_row = ov0 - sp.start_pos;
                    const int cnt = ov1 - ov0;
                    cudaMemcpyAsync(d_blocks_[0] + static_cast<size_t>(dst_row) * C,
                                    sp.bf16_embeds.data() + static_cast<size_t>(src_row) * C,
                                    static_cast<size_t>(cnt) * C * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, stream_);
                }
            }
        }

        enqueue_48_visits(chunk, pos0, false, compute_logits && is_last, want_taps, false, slot, stream_,
                          false, chunk_has_img);
        if (want_taps) {
            if (!tap_cb(d_tap_buf_, pos0, chunk, err)) return false;
        }
        // Sync between chunks because h_embed_stage_ is reused on the next chunk. Before it, while the GPU has the
        // work of this chunk: the embed rows of the next chunk into the spare host buffer.
        if (!is_last) {
            prestage_embed(0, tokens + done + chunk, std::min(max_chunk, num_tokens - done - chunk));
            if (!timed_sync("prefill chunk sync")) return false;
        }
        done += chunk;
    }

    seq.num_tokens = target_total;
    slot->current_pos = target_total;
    prestage_embed(0, hint.data(), static_cast<int>(hint.size()));

    if (compute_logits) {
        cudaMemcpyAsync(h_top1_id_stage_, d_top1_id_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (out_last_logits) {
            out_last_logits->resize(static_cast<size_t>(cfg_.unpadded_vocab_size));
            cudaMemcpyAsync(out_last_logits->data(), d_logits_,
                            static_cast<size_t>(cfg_.unpadded_vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, stream_);
        }
        if (!timed_sync("prefill final sync")) return false;
        if (out_next_token) *out_next_token = *h_top1_id_stage_;
    } else {
        if (!timed_sync("prefill sync")) return false;
        if (out_next_token) *out_next_token = -1;
    }
    publish_single();
    return true;
}

bool ModelRunner::decode_step(SequenceKvState& seq,
                              int32_t token_id,
                              const SamplingParams& sp,
                              int32_t* out_next_token,
                              std::vector<float>* out_logits,
                              std::string* err,
                              const std::unordered_map<int32_t, int>* token_counts) {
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
    cudaMemcpyAsync(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), cudaMemcpyHostToDevice, stream_);
    upload_block_table(seq, stream_);

    // Row-class switch (INK4060_ROWCLASS16=1): the step runs as a 1-row verify launch (the kernels of a verify
    // round, position from the step meta), so its row has the bits of the same row in a larger round.
    auto enqueue_step = [&] {
        RowclassDecodeScope rowclass_scope(true);
        if (rowclass16_route()) {
            enqueue_48_visits(1, pos, false, true, false, false, slot, stream_, true);
        } else {
            enqueue_48_visits(1, 0, true, true, false, false, slot, stream_);
        }
    };
    if (rcfg_.use_cuda_graph && single_graph_enabled() && !d_moe_trace_ && slot->slot_id >= 0 &&
        static_cast<size_t>(slot->slot_id) < decode_graphs_.size()) {
        DecodeCudaGraph& graph = *decode_graphs_[static_cast<size_t>(slot->slot_id)];
        if (!graph.is_captured() || graph.captured_slot_id() != slot->slot_id) {
            if (!check_cuda(cudaStreamSynchronize(stream_), "pre-capture sync", err)) return false;
            if (!graph.begin_capture(stream_, err)) return false;
            enqueue_step();
            if (!graph.end_capture(stream_, slot->slot_id, err)) return false;
        }
        graph.touch();
        if (!graph.launch(stream_, err)) return false;
    } else {
        enqueue_step();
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
        cudaMemcpyAsync(logits_dst, d_logits_,
                        static_cast<size_t>(cfg_.unpadded_vocab_size) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
    } else {
        cudaMemcpyAsync(h_top1_id_stage_, d_top1_id_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }

    if (!check_cuda(cudaStreamSynchronize(stream_), "decode sync", err)) return false;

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

bool ModelRunner::verify_block(SequenceKvState& seq,
                               const int32_t* tokens,
                               int count,
                               const SamplingParams& sp,
                               const std::vector<std::vector<float>>* draft_probs,
                               int* out_accepted_kv_count,
                               std::vector<int32_t>* out_emitted_tokens,
                               std::string* err) {
    if (!rcfg_.enable_dspark || !d_tap_buf_ || !d_swa_backup_ || !d_verify_sconv_x_ || !d_verify_logits_) {
        if (err) *err = "ModelRunner::verify_block requires RunnerConfig::enable_dspark = true";
        return false;
    }
    if (count <= 0 || count > 8) {
        if (err) *err = "ModelRunner::verify_block requires 1 <= count <= 8";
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
    cudaMemcpyAsync(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), cudaMemcpyHostToDevice, stream_);
    upload_block_table(seq, stream_);
    lookup_embed_to_device(tokens, count, stream_);

    // 2. Run Snapshot (ShortConv + SWA backup) + 48-visit target verify + taps + logits via WDDM CUDA Graph!
    auto enqueue_verify_body = [&](bool use_meta) {
        cudaMemcpyAsync(slot->conv_backup_vram, slot->conv_state_vram,
                        cfg_.conv_state_bytes_total(), cudaMemcpyDeviceToDevice, stream_);
        launch_swa_backup_slots(static_cast<const uint8_t*>(slot->swa_rings_vram),
                                d_swa_backup_, pos0, count,
                                cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                stream_, kv_is_k4v4, use_meta ? d_step_meta_ : nullptr);
        // The body of the fused round with one stream (INK4060_SOLO_FUSED, default on): the merged small-kernel
        // launches of that body (node-d10 chains, ShortConv with the rewind save in the launch) give the same bits
        // as the separate launches of enqueue_48_visits. The step meta, the block table and the rewind save of
        // stream 0 of the fused round are the buffers of the single stream.
        if (solo_fused_route(count)) {
            ActiveLocalSlot* const one_slot[1] = {slot};
            enqueue_48_visits_multi(1, &count, &pos0, one_slot, stream_, use_meta);
        } else {
            enqueue_48_visits(count, pos0, false, true, true, true, slot, stream_, use_meta, false);
        }
    };

    if (rcfg_.use_cuda_graph && single_graph_enabled() && !d_moe_trace_ && count >= 2 && count <= 8 && slot->slot_id >= 0 &&
        static_cast<size_t>(slot->slot_id) < verify_graphs_.size()) {
        DecodeCudaGraph& vgraph = *verify_graphs_[static_cast<size_t>(slot->slot_id)][static_cast<size_t>(count)];
        if (!vgraph.is_captured() || vgraph.captured_slot_id() != slot->slot_id) {
            if (!check_cuda(cudaStreamSynchronize(stream_), "verify pre-capture sync", err)) return false;
            if (!vgraph.begin_capture(stream_, err)) return false;
            enqueue_verify_body(true);
            if (!vgraph.end_capture(stream_, slot->slot_id, err)) return false;
            if (rprof_) rprof_->note_capture();
        }
        prof_launch_begin(rprof_, prof_t0, stream_);
        vgraph.touch();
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
        cudaMemcpyAsync(host_logits.data(), d_verify_logits_,
                        host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    } else {
        cudaMemcpyAsync(h_verify_top1_ids_, d_verify_top1_id_,
                        static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    }
    if (!check_cuda(cudaStreamSynchronize(stream_), "verify_block sync", err)) return false;
    prof_post.arm(prof_t1);

    // 3. Verify draft tokens [1..count-1] against target predictions [0..count-2] + bonus token!
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<size_t>(count));
    int accepted_kv = 1;  // tokens[0] (anchor at pos0) is always committed

    if (sp.temperature <= 0.0f) {
        // Exact greedy verification: bit-identical to plain 1-token decode!
        bool matched_all = true;
        for (int k = 0; k < count - 1; ++k) {
            const int32_t target_pred = h_verify_top1_ids_[k];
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
        if (!check_cuda(cudaGetLastError(), "verify_block rewind launch", err)) return false;
    }

    if (out_accepted_kv_count) *out_accepted_kv_count = accepted_kv;
    if (out_emitted_tokens) *out_emitted_tokens = std::move(emitted);
    return true;
}


MultiProf* MultiProf::create() {
    auto* p = new MultiProf();
    p->events_.resize(kMaxMarks + 1);
    for (auto& ev : p->events_) cudaEventCreate(&ev);
    cudaHostAlloc(reinterpret_cast<void**>(&p->h_items_), 64 * sizeof(int32_t), cudaHostAllocDefault);
    cudaMalloc(&p->d_items_, 64 * sizeof(int32_t));
    report_moe_m16_kernel_attrs();
    return p;
}

MultiProf* MultiProf::from_env() {
    const char* e = std::getenv("INK4060_MULTI_PROF");
    if (!(e && e[0] == '1')) return nullptr;
    return create();
}

void ModelRunner::set_multi_prof(bool on) {
    if (on && !mprof_) mprof_ = MultiProf::create();
    mprof_on_ = on && mprof_ != nullptr;
}

void MultiProf::note_items(int fmt, const int32_t* d_item_count, cudaStream_t stream) {
    if (n_items_ >= 64) return;
    item_fmt_[n_items_] = fmt;
    // Device-to-device, and one download at the end of the phase: a download between two kernels costs about
    // 0.1 ms on this host (WDDM) and delays the next kernel, which would be counted in the MoE classes.
    cudaMemcpyAsync(d_items_ + n_items_, d_item_count, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    ++n_items_;
}

void MultiProf::begin(cudaStream_t stream) {
    if (null_launch_us_ <= 0.0) {
        // Calibration with empty 1-block kernels: (a) queued eager launches, (b) the same with an event record after
        // each launch (the cost of a mark), (c) replay of a CUDA graph of the same launches (per-node cost of a graph).
        constexpr int kN = 512;
        float ms = 0.0f;
        launch_gpu_spin_us(30000, stream);
        cudaEventRecord(events_[0], stream);
        for (int i = 0; i < kN; ++i) launch_gpu_spin_us(0, stream);
        cudaEventRecord(events_[1], stream);
        cudaStreamSynchronize(stream);
        cudaEventElapsedTime(&ms, events_[0], events_[1]);
        null_launch_us_ = static_cast<double>(ms) * 1000.0 / kN;
        launch_gpu_spin_us(30000, stream);
        cudaEventRecord(events_[0], stream);
        for (int i = 0; i < kN; ++i) {
            launch_gpu_spin_us(0, stream);
            cudaEventRecord(events_[1 + i], stream);
        }
        cudaStreamSynchronize(stream);
        cudaEventElapsedTime(&ms, events_[0], events_[kN]);
        mark_us_ = static_cast<double>(ms) * 1000.0 / kN - null_launch_us_;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            for (int i = 0; i < kN; ++i) launch_gpu_spin_us(0, stream);
            if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g &&
                cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess && ge) {
                cudaGraphLaunch(ge, stream);   // warm-up replay
                cudaStreamSynchronize(stream);
                cudaEventRecord(events_[0], stream);
                cudaGraphLaunch(ge, stream);
                cudaEventRecord(events_[1], stream);
                cudaStreamSynchronize(stream);
                cudaEventElapsedTime(&ms, events_[0], events_[1]);
                graph_node_us_ = static_cast<double>(ms) * 1000.0 / kN;
            }
        }
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
        (void)cudaGetLastError();
    }
    // The spin kernel holds the stream until the host has queued the launches of the phase.
    launch_gpu_spin_us(30000, stream);
    n_items_ = 0;
    n_ = 0;
    cudaEventRecord(events_[0], stream);
}

void MultiProf::mark(int cls, cudaStream_t stream, int launches, double weight_bytes) {
    if (n_ >= kMaxMarks) return;
    cls_[n_] = cls;
    launches_[n_] = launches;
    bytes_[n_] = weight_bytes;
    ++n_;
    cudaEventRecord(events_[n_], stream);
}

void MultiProf::end_phase(cudaStream_t stream, bool is_verify) {
    if (n_items_ > 0) {
        cudaMemcpyAsync(h_items_, d_items_, static_cast<size_t>(n_items_) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    }
    cudaStreamSynchronize(stream);
    double phase_ms = 0.0;
    for (int i = 0; i < n_; ++i) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, events_[i], events_[i + 1]);
        sum_ms_[cls_[i]] += ms;
        sum_bytes_[cls_[i]] += bytes_[i];
        sum_launches_[cls_[i]] += launches_[i];
        ++count_[cls_[i]];
        phase_ms += ms;
    }
    phase_ms_[is_verify ? 1 : 0] += phase_ms;
    for (int i = 0; i < n_items_; ++i) moe_items_[item_fmt_[i]] += h_items_[i];
    n_ = 0;
    n_items_ = 0;
    if (!is_verify) return;
    ++rounds_;
    if (print_every_ > 0 && rounds_ % print_every_ == 0) print();
}

void MultiProf::reset_stats() {
    rounds_ = 0;
    for (double& v : phase_ms_) v = 0.0;
    for (double& v : sum_ms_) v = 0.0;
    for (double& v : sum_bytes_) v = 0.0;
    for (long long& v : sum_launches_) v = 0;
    for (long long& v : count_) v = 0;
    for (double& v : moe_items_) v = 0.0;
}

void MultiProf::print() const {
    static const char* names[kNumClasses] = {
        "v pre-attn AttnRes (+tap, bank copy)", "v pre-attn loop controllers", "v pre-attn RMSNorm",
        "v linears q/k/v/rel/gate (group)", "v rowdot sink/k_dyn/v_dyn", "v K/V ShortConv",
        "v local KV write", "v rel table", "v local attention", "v SWA commit", "v global KV write",
        "v global attention (split+merge)", "v linear Wo", "v attn-out ShortConv", "v pre-MLP AttnRes",
        "v pre-MLP loop controller", "v pre-MLP RMSNorm", "v router rowdot", "v router top-k", "v MoE plan",
        "v MoE NVFP4 W13", "v MoE NVFP4 W2", "v MoE NF3 W13", "v MoE NF3 W2", "v MoE combine", "v MLP ShortConv",
        "v final AttnRes+norm+tap", "v unembed", "v softcap+top1", "v conv/SWA backup",
        "d init (embed norm, mask rows)", "d norms + SiLU", "d linears q/k/v", "d RoPE + block attention",
        "d linear o", "d linears gate/up/down", "d unembed (base logits)", "d Markov ctx GEMM + bias",
        "d Markov step (lookup, GEMM, gate)", "d Markov Q8 top-1", "(profiler: item count copy)"};
    // bytes per distinct expert: NVFP4 W13+W2 codes + E4M3 scales; NF3_G32 3.25 bpw. W13 holds 2/3, W2 1/3.
    const double per_expert[2] = {4478976.0, 3234816.0};
    constexpr double kDramGBs = 270.0;
    const double r = rounds_ ? static_cast<double>(rounds_) : 1.0;
    std::printf("[MULTI-PROF] eager 4-way rounds=%d | draft %.3f ms/round | verify %.3f ms/round | bound = weight bytes / "
                "%.0f GB/s\n", rounds_, phase_ms_[0] / r, phase_ms_[1] / r, kDramGBs);
    std::printf("  calibration: empty kernel %.2f us eager (queued), %.2f us as a CUDA graph node; one mark (event record) "
                "adds %.2f us to its class (launch_ms = launches x eager empty kernel; class times include the marks)\n",
                null_launch_us_, graph_node_us_, mark_us_);
    std::printf("  %-38s %9s %9s %10s %9s %9s %9s %7s\n", "class", "ms/round", "launches", "launch_ms", "MB/round",
                "GB/s", "bound_ms", "bound%");
    double tot_ms = 0.0, tot_launch = 0.0, tot_bound = 0.0, tot_launch_ms = 0.0, tot_marks = 0.0;
    for (int c = 0; c < kNumClasses; ++c) {
        if (count_[c] == 0) continue;
        double bytes = sum_bytes_[c] / r;
        if (c == kMoeW13) bytes = moe_items_[0] / r * per_expert[0] * (2.0 / 3.0);
        if (c == kMoeW2) bytes = moe_items_[0] / r * per_expert[0] * (1.0 / 3.0);
        if (c == kMoeNf3W13) bytes = moe_items_[1] / r * per_expert[1] * (2.0 / 3.0);
        if (c == kMoeNf3W2) bytes = moe_items_[1] / r * per_expert[1] * (1.0 / 3.0);
        const double ms = sum_ms_[c] / r;
        const double ln = static_cast<double>(sum_launches_[c]) / r;
        const double launch_ms = ln * null_launch_us_ / 1000.0;
        const double bound_ms = bytes / (kDramGBs * 1e9) * 1e3;
        if (c == kProfCopy) {
            std::printf("  %-38s %9.3f %9.1f (not in the total)\n", names[c], ms, ln);
            continue;
        }
        tot_marks += static_cast<double>(count_[c]) / r;
        tot_ms += ms;
        tot_launch += ln;
        tot_launch_ms += launch_ms;
        tot_bound += bound_ms;
        if (bytes > 0.0) {
            std::printf("  %-38s %9.3f %9.1f %10.3f %9.1f %9.1f %9.3f %6.1f%%\n", names[c], ms, ln, launch_ms, bytes / 1e6,
                        bytes / (ms * 1e-3) / 1e9, bound_ms, 100.0 * bound_ms / ms);
        } else {
            std::printf("  %-38s %9.3f %9.1f %10.3f %9s %9s %9s %7s\n", names[c], ms, ln, launch_ms, "-", "-", "-", "-");
        }
    }
    std::printf("  %-38s %9.3f %9.1f %10.3f %9s %9s %9.3f\n", "total", tot_ms, tot_launch, tot_launch_ms, "", "", tot_bound);
    std::printf("  marks per round %.0f = %.3f ms of the total; graph replay of the same launches: %.3f ms of node cost\n",
                tot_marks, tot_marks * mark_us_ / 1000.0, tot_launch * graph_node_us_ / 1000.0);
    for (int f = 0; f < 2; ++f) {
        const int cw = f ? kMoeNf3W13 : kMoeW13;
        if (count_[cw] == 0) continue;
        std::printf("  MoE %s: distinct experts per visit %.1f (%lld visits/round)\n", f ? "NF3  " : "NVFP4",
                    moe_items_[f] / static_cast<double>(count_[cw]),
                    count_[cw] / std::max(1LL, static_cast<long long>(rounds_)));
    }
    std::fflush(stdout);
}

void ModelRunner::enqueue_48_visits_multi(int num_streams,
                                          const int* counts,
                                          const int* pos0s,
                                          ActiveLocalSlot* const* slots,
                                          cudaStream_t stream,
                                          bool use_verify_meta) {
    RowclassDecodeScope rowclass_scope(true);  // fused verify round: a decode launch for INK4060_ROWCLASS16
    int rows = 0;
    int row_offs[4] = {};
    for (int s = 0; s < num_streams; ++s) {
        row_offs[s] = rows;
        rows += counts[s];
    }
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
    const int RANK = cfg_.loop.gate_rank;
    const int WIN = cfg_.sliding_window_size;
    const int VOCAB = cfg_.unpadded_vocab_size;
    const float EPS = cfg_.rms_norm_eps;
    // INK4060_MULTI_PROF diagnostic: mark(cls) ends a timed segment of class cls (no-op otherwise).
    MultiProf* const mp = mprof_on_ ? mprof_ : nullptr;
    auto mark = [&](int cls, int launches = 1, double bytes = 0.0) { if (mp) mp->mark(cls, stream, launches, bytes); };
    auto wbytes = [](const LoadedTensor* t) { return t ? static_cast<double>(t->meta.data_bytes) : 0.0; };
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

    // perf/node-d10 fused small-kernel launches (INK4060_D10 bit 3). The 3 controller roles of a visit need their
    // own message / concat / zeta / gate buffers: role r uses rows [16 r, 16 r + 16) of the chunk-sized scratch.
    // Each launcher returns false when its path is off or the shape is not supported; the reference launches follow.
    const size_t kD10RoleRows = (rows <= 16) ? 16 : static_cast<size_t>(kMaxMultiVerifyRows);
    // Rounds of 17..32 rows: inside a VerifyRows32Scope (node SPEC-K) every launcher keeps the per-row bits of the
    // 16-row launch, the fused small-kernel launches take the rows and the dense linears use their 17..32 row shapes.
    // The 3 controller roles then need 3 x 32 rows of the chunk-sized scratch (kD10RoleRows above; a smaller chunk
    // keeps the halves and the reference launches). The scope acts when a launch is selected, so it is open for the
    // eager round and for the graph capture. Test override (set_spec_split_override): 2 = scope, 1 = halves,
    // 0 = one launch without the scope (other bits, diagnostic).
    static_assert(kVerifyClassMaxRows == kMaxMultiVerifyRows, "the scope must cover every row count of a fused round");
    const int split_mode = g_spec_split_override.load(std::memory_order_relaxed);
    const bool rows32 = rows > 16 && rows <= kVerifyClassMaxRows && static_cast<size_t>(rcfg_.max_prefill_chunk) >= 3 * kD10RoleRows &&
                        (split_mode == 2 || (split_mode < 0 && spec_rows32_env()));
    std::optional<VerifyRows32Scope> rows32_scope;
    if (rows32) rows32_scope.emplace();
    const bool d10_fuse = d10_on(kD10Fuse) && rows >= 1 && rows <= (rows32 ? kVerifyClassMaxRows : kD10FuseMaxRows) &&
                          static_cast<size_t>(rcfg_.max_prefill_chunk) >= 3 * kD10RoleRows;
    // INK4060_SPEC_DEPTH rounds above kRowClassChunk rows: the row-dot and the loop-gate launchers select other
    // kernels (tensor-core GEMM, other fp32 operation order) above 16 rows. Both make each output row from its own
    // input row only, so two launches of at most 16 rows give each row the bits it has in a 16-row round.
    const RowChunks rch = spec_row_chunks(rows, (rows32 || split_mode == 0) ? rows : kRowClassChunk);
    auto rowdot = [&](const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out_bf16, float* out_fp32, int J, int act) {
        for (int c = 0; c < rch.n; ++c) {
            const size_t r0 = static_cast<size_t>(rch.r0[c]);
            launch_rowdot_bf16(x + r0 * C, w, out_bf16 ? out_bf16 + r0 * J : nullptr, out_fp32 ? out_fp32 + r0 * J : nullptr,
                               rch.len[c], J, C, act, stream);
        }
        if (rch.n > 1) g_spec_split_launches.fetch_add(static_cast<uint64_t>(rch.n), std::memory_order_relaxed);
    };
    auto loop_gate = [&](const float* h, const ControllerWeights& cw, float* out) {
        for (int c = 0; c < rch.n; ++c) {
            const size_t r0 = static_cast<size_t>(rch.r0[c]);
            launch_loop_gate(h + r0 * C, d_msg_single_ + r0 * C,
                             reinterpret_cast<const __nv_bfloat16*>(cw.down->ptr),
                             reinterpret_cast<const __nv_bfloat16*>(cw.forget->ptr),
                             reinterpret_cast<const __nv_bfloat16*>(cw.gain->ptr),
                             d_zeta_ + r0 * RANK, out + r0 * C, rch.len[c], C, RANK, EPS, stream, d_ctrl_in_ + r0 * 2 * C);
        }
        if (rch.n > 1) g_spec_split_launches.fetch_add(static_cast<uint64_t>(rch.n), std::memory_order_relaxed);
    };
    auto d10_disjoint = [](const void* p, size_t pb, const void* q, size_t qb) {
        const auto* p0 = static_cast<const uint8_t*>(p);
        const auto* q0 = static_cast<const uint8_t*>(q);
        return p0 + pb <= q0 || q0 + qb <= p0;
    };
    // The fused tail writes the sink rowdot before the phase-A1 scratch is dead; use it only when the sink buffer
    // does not share memory with that scratch.
    const size_t d10_sink_bytes = static_cast<size_t>(rows) * H * sizeof(__nv_bfloat16);
    const bool d10_sink_ok =
        d10_disjoint(d_sink_buf_, d10_sink_bytes, d_ar_out_, 3ULL * rows * C * sizeof(float)) &&
        d10_disjoint(d_sink_buf_, d10_sink_bytes, d_msg_single_, 3 * kD10RoleRows * C * sizeof(float)) &&
        d10_disjoint(d_sink_buf_, d10_sink_bytes, d_gated_tmp_, 3 * kD10RoleRows * C * sizeof(float)) &&
        d10_disjoint(d_sink_buf_, d10_sink_bytes, d_zeta_, 3 * kD10RoleRows * RANK * sizeof(__nv_bfloat16)) &&
        d10_disjoint(d_sink_buf_, d10_sink_bytes, d_ctrl_in_, 3 * kD10RoleRows * 2 * C * sizeof(__nv_bfloat16));
    auto d10_sink_dot = [&](HeadTailArgs& t, const LayerWeights& lwr) {
        if (!d10_sink_ok) return;
        t.n_dot = 1;
        t.dot_w[0] = reinterpret_cast<const __nv_bfloat16*>(lwr.attn_sink_proj->ptr);
        t.dot_out_bf16[0] = d_sink_buf_;
        t.dot_j[0] = H;
        t.dot_act[0] = 0;
        t.dot_role[0] = 0;
    };

    auto* global_kv_slab = static_cast<uint8_t*>(kv_pool_->global_kv_slab());
    auto* host_kv_slab = static_cast<uint8_t*>(kv_pool_->host_global_kv_slab());
    const int32_t vram_blocks = static_cast<int32_t>(kv_pool_->vram_block_count());
    const int kv_is_k4v4 = kv_pool_->layout().kernel_code();

    uint8_t* swa_rings_s[4] = {};
    float* conv_base_s[4] = {};
    for (int s = 0; s < num_streams; ++s) {
        swa_rings_s[s] = static_cast<uint8_t*>(slots[s]->swa_rings_vram);
        conv_base_s[s] = static_cast<float*>(slots[s]->conv_state_vram);
    }
    const size_t conv_stride = cfg_.conv_state_floats_per_visit();
    const size_t swa_tok_bytes = static_cast<size_t>(KVH) * ((kv_is_k4v4 & 1) ? 144ULL : 208ULL);
    // INK4060_HASH_TRACE diagnostic: per-stream hash of a buffer after a step, slot (visit, site, stream).
    // INK4060_HASH_SITES=<bit mask over sites 0..11, bit 12 = final taps> limits the hashed sites (default all).
    static const int hash_mask = [] {
        const char* e = std::getenv("INK4060_HASH_SITES");
        return e ? std::atoi(e) : 0x1fff;
    }();
    auto hrows = [&](int hv, int site, const void* base, size_t row_bytes) {
        if (!d_hash_ || !((hash_mask >> (hv == cfg_.num_visits() ? 12 : site)) & 1)) return;
        HashJob4 j{};
        for (int s = 0; s < num_streams; ++s) {
            j.p[s] = static_cast<const char*>(base) + static_cast<size_t>(row_offs[s]) * row_bytes;
            j.bytes[s] = static_cast<size_t>(counts[s]) * row_bytes;
        }
        launch_hash4(j, num_streams, d_hash_ + (static_cast<size_t>(hv) * kHashSites + site) * 4, stream);
    };
    auto hslots = [&](int hv, int site, const void* const* ptrs, size_t bytes) {
        if (!d_hash_ || !((hash_mask >> site) & 1)) return;
        HashJob4 j{};
        for (int s = 0; s < num_streams; ++s) {
            j.p[s] = ptrs[s];
            j.bytes[s] = bytes;
        }
        launch_hash4(j, num_streams, d_hash_ + (static_cast<size_t>(hv) * kHashSites + site) * 4, stream);
    };

    // 0. Embed RMSNorm -> blocks[0] across all `rows`
    launch_rms_norm_bf16(d_embed_in_, nullptr,
                         reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
                         d_blocks_[0], rows, C, EPS, stream);
    mark(MultiProf::kNormPre);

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

        int ar_launches = 1;
        if (vs.uses_controller && vs.physical_layer == cfg_.loop.core_start) {
            ar_launches += 2;
            const int b0 = core_start_blk + 1;
            const int b1 = (core_blks >= 2) ? (core_start_blk + 2) : b0;
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16);
            cudaMemcpyAsync(d_msg_bank0_, d_blocks_[b0], bank_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_msg_bank1_, d_blocks_[b1], bank_bytes, cudaMemcpyDeviceToDevice, stream);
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
        if (d_tap_buf_ && vs.drafter_tap_idx >= 0) {
            ++ar_launches;
            launch_dspark_scatter_tap(static_cast<const __nv_bfloat16*>(part_ptr), d_tap_buf_,
                                      rows, vs.drafter_tap_idx, 4, C, stream);
        }
        const float* attn_q = (vs.physical_layer == 0)
                                  ? nullptr
                                  : reinterpret_cast<const float*>(t_attn_queries_[vs.physical_layer - 1]->ptr);
        const int nq = vs.is_global ? 3 : 1;
        const __nv_bfloat16* uq_ptr = d_uq_;
        const __nv_bfloat16* uk_ptr = d_uk_;
        const __nv_bfloat16* uv_ptr = d_uv_;
        const size_t rc = static_cast<size_t>(rows) * C;
        // node-d10: AttnRes + RMSNorm(s) + sink rowdot in one launch (visit without controller)
        bool d10_pre_done = false;
        bool d10_sink_done = false;
        if (d10_fuse && !vs.uses_controller) {
            ArNormArgs an{};
            an.t.norm_w[0] = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            an.t.u[0] = d_uq_;
            if (vs.is_global) {
                an.t.norm_w[1] = reinterpret_cast<const __nv_bfloat16*>(lw.k_input_norm->ptr);
                an.t.u[1] = d_uk_;
                an.t.norm_w[2] = reinterpret_cast<const __nv_bfloat16*>(lw.v_input_norm->ptr);
                an.t.u[2] = d_uv_;
            }
            d10_sink_dot(an.t, lw);
            d10_pre_done = launch_ar_norm(arb, n_blocks, part_ptr, 1, attn_q, an, nq, rows, C, EPS, stream);
            if (d10_pre_done) {
                d10_sink_done = an.t.n_dot == 1;
                mark(MultiProf::kArPre, ar_launches);
                if (!vs.is_global) {
                    uk_ptr = d_uq_;
                    uv_ptr = d_uq_;
                }
            }
        }
        if (!d10_pre_done) {
        launch_attn_res_ar(arb, n_blocks, part_ptr, 1, attn_q, d_ar_out_, nq, rows, C, EPS, stream);
        mark(MultiProf::kArPre, ar_launches);

        // Optional loop controllers (attn, k, v) + pre-attention RMSNorms
        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;

            const auto* nq_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            // node-d10: the 3 controllers + RMSNorms + sink rowdot in 4 launches
            bool d10_ctrl_done = false;
            if (d10_fuse) {
                CtrlMultiArgs ca{};
                const float* h_in[3] = {hq_in, hk_in, hv_in};
                const float* q_in[3] = {qm + static_cast<size_t>(2 * j) * C, qkv + static_cast<size_t>(2 * j) * C,
                                        qkv + static_cast<size_t>(2 * j + 1) * C};
                const ControllerWeights* cw[3] = {&lw.ctrl_attn, &lw.ctrl_k, &lw.ctrl_v};
                const __nv_bfloat16* n_w[3] = {nq_w, nk_w, nv_w};
                __nv_bfloat16* u_out[3] = {d_uq_, d_uk_, d_uv_};
                for (int r = 0; r < 3; ++r) {
                    ca.h[r] = h_in[r];
                    ca.query[r] = q_in[r];
                    ca.msg[r] = d_msg_single_ + r * kD10RoleRows * C;
                    ca.concat[r] = d_ctrl_in_ + r * kD10RoleRows * 2 * C;
                    ca.down[r] = reinterpret_cast<const __nv_bfloat16*>(cw[r]->down->ptr);
                    ca.forget[r] = reinterpret_cast<const __nv_bfloat16*>(cw[r]->forget->ptr);
                    ca.gain[r] = reinterpret_cast<const __nv_bfloat16*>(cw[r]->gain->ptr);
                    ca.zeta[r] = d_zeta_ + r * kD10RoleRows * RANK;
                    ca.gated[r] = d_gated_tmp_ + r * kD10RoleRows * C;
                    ca.t.norm_w[r] = n_w[r];
                    ca.t.u[r] = u_out[r];
                }
                d10_sink_dot(ca.t, lw);
                d10_ctrl_done = launch_loop_ctrl_multi(d_msg_bank0_, d_msg_bank1_, ca, 3, rows, C, RANK, EPS, stream);
                if (d10_ctrl_done) {
                    d10_sink_done = ca.t.n_dot == 1;
                    mark(MultiProf::kCtrlPre, 4);
                }
            }
            if (!d10_ctrl_done) {
            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            loop_gate(hq_in, lw.ctrl_attn, d_gated_tmp_);
            mark(MultiProf::kCtrlPre, 4);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream);
            mark(MultiProf::kNormPre);

            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            loop_gate(hk_in, lw.ctrl_k, d_gated_tmp_);
            mark(MultiProf::kCtrlPre, 4);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream);
            mark(MultiProf::kNormPre);

            launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C,
                                      d_msg_single_, rows, C, EPS, stream);
            loop_gate(hv_in, lw.ctrl_v, d_gated_tmp_);
            mark(MultiProf::kCtrlPre, 4);
            launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream);
            mark(MultiProf::kNormPre);
            }
        } else if (vs.is_global) {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + rc,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream);
            launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream);
        } else {
            launch_rms_norm_bf16(nullptr, d_ar_out_,
                                 reinterpret_cast<const __nv_bfloat16*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream);
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }

        if (!vs.uses_controller) mark(MultiProf::kNormPre, vs.is_global ? 3 : 1);
        }
        // Fused Attention projections across all `rows`
        {
            const LinearJob jobs[5] = {{uq_ptr, lw.wq_du, d_q_raw_, nullptr, Q},
                                       {uk_ptr, lw.wk_dv, d_k_raw_, nullptr, KV},
                                       {uv_ptr, lw.wv_dv, d_v_raw_, nullptr, KV},
                                       {uq_ptr, lw.wr_du, d_rel_raw_, nullptr, H * DREL},
                                       {uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, Q}};
            launch_linears(jobs, 5, rows, C, stream);
            mark(MultiProf::kLinQkvrg, 1,
                 wbytes(lw.wq_du) + wbytes(lw.wk_dv) + wbytes(lw.wv_dv) + wbytes(lw.wr_du) + wbytes(lw.gate_attn));
        }
        if (!d10_sink_done) {
            rowdot(uq_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.attn_sink_proj->ptr), d_sink_buf_, nullptr, H, 0);
        }

        constexpr size_t kMaxVerifyPerSeq = 8;
        if (vs.is_global) {
            rowdot(uk_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_proj->ptr), nullptr, d_k_dyn_, KVH * 4, 2);
            rowdot(uv_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_proj->ptr), nullptr, d_v_dyn_, KVH * 4, 2);
        }
        mark(MultiProf::kRowdot, vs.is_global ? 3 : 1);
        hrows(v, 10, d_q_raw_, static_cast<size_t>(Q) * 2);
        hrows(v, 11, d_k_raw_, static_cast<size_t>(KV) * 2);

        if (fuse_kv) {
            // K and V ShortConv (+ raw-input save) of all streams in one launch; same math as the loop below.
            SconvMultiArgs ka{}, va{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                float* v_conv = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
                __nv_bfloat16* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
                ka.x[s] = d_k_raw_ + roff * KV;
                ka.state[s] = v_conv + 6 * C;
                ka.dyn[s] = vs.is_global ? d_k_dyn_ + roff * KVH * 4 : nullptr;
                ka.out[s] = d_k_conv_ + roff * KV;
                ka.save[s] = v_saved + 2ULL * kMaxVerifyPerSeq * C;
                ka.rows[s] = counts[s];
                va.x[s] = d_v_raw_ + roff * KV;
                va.state[s] = v_conv + 6 * C + 3 * KV;
                va.dyn[s] = vs.is_global ? d_v_dyn_ + roff * KVH * 4 : nullptr;
                va.out[s] = d_v_conv_ + roff * KV;
                va.save[s] = v_saved + 2ULL * kMaxVerifyPerSeq * C + kMaxVerifyPerSeq * KV;
                va.rows[s] = counts[s];
            }
            launch_sconv_multi(ka, &va, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                               reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                               num_streams, KVH, KV, 0, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* v_conv = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            float* k_conv_st = v_conv + 6 * C;
            float* v_conv_st = v_conv + 6 * C + 3 * KV;
            __nv_bfloat16* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);

            cudaMemcpyAsync(v_saved + 2ULL * kMaxVerifyPerSeq * C, d_k_raw_ + roff * KV,
                            static_cast<size_t>(ns) * KV * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(v_saved + 2ULL * kMaxVerifyPerSeq * C + kMaxVerifyPerSeq * KV, d_v_raw_ + roff * KV,
                            static_cast<size_t>(ns) * KV * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);

            if (vs.is_global) {
                launch_sconv_batch(d_k_raw_ + roff * KV, k_conv_st,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                                   d_k_dyn_ + roff * KVH * 4, nullptr, nullptr,
                                   d_k_conv_ + roff * KV, ns, KVH, KV, 0, stream);
                launch_sconv_batch(d_v_raw_ + roff * KV, v_conv_st,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                                   d_v_dyn_ + roff * KVH * 4, nullptr, nullptr,
                                   d_v_conv_ + roff * KV, ns, KVH, KV, 0, stream);
            } else {
                launch_sconv_batch(d_k_raw_ + roff * KV, k_conv_st,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_k_conv_ + roff * KV, ns, KVH, KV, 0, stream);
                launch_sconv_batch(d_v_raw_ + roff * KV, v_conv_st,
                                   reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_v_conv_ + roff * KV, ns, KVH, KV, 0, stream);
            }
        }

        mark(MultiProf::kKvSconv, fuse_kv ? 1 : 4 * num_streams);
        hrows(v, 0, d_k_conv_, static_cast<size_t>(KV) * 2);
        hrows(v, 1, d_v_conv_, static_cast<size_t>(KV) * 2);
        // Rel table + KV write + Attention (split per stream 0..num_streams-1)
        const auto* q_scale = reinterpret_cast<const __nv_bfloat16*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const __nv_bfloat16*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const __nv_bfloat16*>(lw.rel_logits_proj->ptr);

        if (!vs.is_global) {
            launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                cfg_.qk_l2_clip_threshold, EPS, stream, kv_is_k4v4);
        }
        if (!vs.is_global) mark(MultiProf::kKvWriteLocal);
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
            mark(MultiProf::kRelTab);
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
                la.chunk[s] = d_swa_chunk_kv_ + roff * swa_tok_bytes;
                la.out[s] = d_attn_out_ + roff * Q;
                la.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                la.pos0[s] = pos0s[s];
                la.rows[s] = counts[s];
            }
            launch_attn_k8v4_local_multi(la, num_streams, q_scale, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                         H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor,
                                         cfg_.log_scaling_alpha, kv_is_k4v4, stream);
            mark(MultiProf::kAttnLocal);
        }

        // Global KV write of all streams in one launch (perf/decfix); the per-stream launches below stay as the
        // reference path. The streams write disjoint KV blocks, so the order against the attention launches of
        // the other streams does not change any value.
        bool kv_write_fused = false;
        if (vs.is_global) {
            KvWriteMultiArgs wa{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                wa.k_raw[s] = d_k_conv_ + roff * KV;
                wa.v_raw[s] = d_v_conv_ + roff * KV;
                wa.block_table[s] = d_block_table_multi_[s];
                wa.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                wa.pos0[s] = pos0s[s];
                wa.rows[s] = counts[s];
            }
            kv_write_fused = launch_kv_write_paged_k8v4_multi(wa, num_streams, global_kv_slab, host_kv_slab, vram_blocks,
                                                              vs.global_visit_idx, cfg_.num_global_visits, KVH,
                                                              cfg_.qk_l2_clip_threshold, EPS, kv_is_k4v4, stream);
            if (kv_write_fused) mark(MultiProf::kKvWriteGlobal);
        }
        // SWA ring commit of all streams in one launch, after the local attention of all streams.
        bool swa_commit_fused = false;
        if (!vs.is_global && local_attn_fused) {
            SwaCommitMultiArgs ca{};
            for (int s = 0; s < num_streams; ++s) {
                ca.chunk[s] = d_swa_chunk_kv_ + static_cast<size_t>(row_offs[s]) * swa_tok_bytes;
                ca.ring[s] = swa_rings_s[s];
                ca.meta[s] = use_verify_meta ? d_step_meta_multi_[s] : nullptr;
                ca.pos0[s] = pos0s[s];
                ca.rows[s] = counts[s];
            }
            swa_commit_fused = launch_swa_commit_chunk_k8v4_multi(ca, num_streams, vs.local_visit_idx, WIN, KVH,
                                                                  kv_is_k4v4, stream);
            if (swa_commit_fused) mark(MultiProf::kSwaCommit);
        }

        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const int pos0_s = pos0s[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            const DecodeStepMeta* v_meta_s = use_verify_meta ? d_step_meta_multi_[s] : nullptr;

            if (!fuse_rel)
            launch_rel_table_prefill(d_rel_raw_ + roff * H * DREL, rel_scale, rel_proj, pos0_s,
                                     d_rel_tab_ + roff * H * REXT,
                                     ns, H, DREL, REXT, vs.is_global ? 1 : 0,
                                     cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha,
                                     stream, v_meta_s);
            if (!fuse_rel) mark(MultiProf::kRelTab);

            if (vs.is_global) {
                if (!kv_write_fused) {
                    launch_kv_write_paged_k8v4_prefill(d_k_conv_ + roff * KV, d_v_conv_ + roff * KV,
                                                       global_kv_slab, d_block_table_multi_[s],
                                                       pos0_s, ns, vs.global_visit_idx, cfg_.num_global_visits,
                                                       KVH, cfg_.qk_l2_clip_threshold, EPS, stream,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4, v_meta_s);
                    mark(MultiProf::kKvWriteGlobal);
                }
                if (use_verify_meta || (pos0_s + ns) >= 256) {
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
                    // Diagnostic --dump-attn (eager profile rounds only, never in a graph capture)
                    cudaStreamCaptureStatus dump_cap = cudaStreamCaptureStatusActive;
                    if (!attn_dump_prefix_.empty() && mp && (kv_is_k4v4 & 2) && !host_kv_slab &&
                        (vs.global_visit_idx == 0 || vs.global_visit_idx == cfg_.num_global_visits - 1) &&
                        cudaStreamIsCapturing(stream, &dump_cap) == cudaSuccess && dump_cap == cudaStreamCaptureStatusNone) {
                        cudaStreamSynchronize(stream);
                        AttnDumpHeader dh;
                        dh.heads = H;
                        dh.kv_heads = KVH;
                        dh.rel_extent = REXT;
                        dh.kv_code = kv_is_k4v4;
                        dh.pos0 = pos0_s;
                        if (v_meta_s) {
                            DecodeStepMeta hm{};
                            cudaMemcpy(&hm, v_meta_s, sizeof(hm), cudaMemcpyDeviceToHost);
                            dh.pos0 = hm.pos;
                        }
                        dh.rows = ns;
                        dh.global_visit_idx = vs.global_visit_idx;
                        dh.num_global_visits = cfg_.num_global_visits;
                        dh.stream = s;
                        dh.qk_clip = cfg_.qk_l2_clip_threshold;
                        dh.floor_pos = cfg_.log_scaling_n_floor;
                        dh.alpha = cfg_.log_scaling_alpha;
                        dh.tok_bytes = static_cast<uint32_t>(KVH) * 104u;
                        AttnDumpData dd;
                        const std::string path = attn_dump_prefix_ + "-v" + std::to_string(vs.global_visit_idx) + "-s" +
                                                 std::to_string(s) + ".bin";
                        const bool ok = attn_dump_gather(dd, dh, d_q_raw_ + roff * Q, q_scale, d_rel_tab_ + roff * H * REXT,
                                                         d_sink_buf_ + roff * H, d_gate_buf_ + roff * Q, d_attn_out_ + roff * Q,
                                                         global_kv_slab, d_block_table_multi_[s]) &&
                                        attn_dump_save(path, dd);
                        std::printf("    [DUMP-ATTN] %s: %s, pos0=%d rows=%d, %.1f MB\n", path.c_str(), ok ? "ok" : "FAILED",
                                    dh.pos0, ns, static_cast<double>(dd.kv.size()) / 1e6);
                        if (ok) ++attn_dump_files_;
                        if (vs.global_visit_idx == cfg_.num_global_visits - 1 && s == num_streams - 1) attn_dump_prefix_.clear();
                    }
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
                mark(MultiProf::kAttnGlobal, 2);
            } else {
                uint8_t* swa_chunk_s = d_swa_chunk_kv_ + roff * swa_tok_bytes;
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
                if (!local_attn_fused) mark(MultiProf::kAttnLocal);
                if (!swa_commit_fused) {
                    launch_swa_commit_chunk_k8v4(swa_chunk_s, swa_rings_s[s], pos0_s, ns,
                                                 vs.local_visit_idx, WIN, KVH, stream, kv_is_k4v4, v_meta_s);
                    mark(MultiProf::kSwaCommit);
                }
            }
        }

        hrows(v, 3, d_rel_tab_, static_cast<size_t>(H) * REXT * 2);
        hrows(v, 4, d_attn_out_, static_cast<size_t>(Q) * 2);
        if (!vs.is_global && d_hash_) {
            const void* rp[4] = {};
            for (int s = 0; s < num_streams; ++s)
                rp[s] = swa_rings_s[s] + static_cast<size_t>(vs.local_visit_idx) * WIN * swa_tok_bytes;
            hslots(v, 9, rp, static_cast<size_t>(WIN) * swa_tok_bytes);
        }
        // Fused Output projection across all `rows`
        launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream);
        mark(MultiProf::kWo, 1, wbytes(lw.wo_ud));
        if (fuse_ao) {
            SconvMultiArgs aa{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                aa.x[s] = d_proj_out_ + roff * C;
                aa.state[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
                aa.base[s] = (pos_in_blk == 0) ? nullptr : (d_partial_bf16_ + roff * C);
                aa.resid[s] = d_resid_fp32_ + roff * C;
                aa.save[s] = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
                aa.rows[s] = counts[s];
            }
            launch_sconv_multi(aa, nullptr, reinterpret_cast<const __nv_bfloat16*>(lw.attn_sconv_w->ptr), nullptr,
                               num_streams, 0, C, 1, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* attn_conv_st = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            __nv_bfloat16* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
            cudaMemcpyAsync(v_saved, d_proj_out_ + roff * C,
                            static_cast<size_t>(ns) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            const __nv_bfloat16* sconv_base = (pos_in_blk == 0) ? nullptr : (d_partial_bf16_ + roff * C);
            launch_sconv_batch(d_proj_out_ + roff * C, attn_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.attn_sconv_w->ptr),
                               nullptr, sconv_base, d_resid_fp32_ + roff * C, nullptr, ns, 0, C, 1, stream);
        }

        mark(MultiProf::kAoSconv, fuse_ao ? 1 : 2 * num_streams);
        hrows(v, 5, d_resid_fp32_, static_cast<size_t>(C) * 4);
        // Pre-MLP Block AttnRes `ar` across all `rows`
        AttnResBlocks mlp_arb{};
        const int mlp_n_blocks = blk_idx + 1;
        for (int b = 0; b < mlp_n_blocks; ++b) mlp_arb.ptr[b] = d_blocks_[b];
        const float* mlp_q = reinterpret_cast<const float*>(t_mlp_queries_[vs.physical_layer]->ptr);
        const auto* mlp_norm_w = reinterpret_cast<const __nv_bfloat16*>(lw.mlp_norm->ptr);
        // node-d10: AttnRes + RMSNorm in one launch (no controller), or controller + RMSNorm in 4 launches
        bool d10_mlp_done = false;
        if (d10_fuse && !vs.uses_controller) {
            ArNormArgs an{};
            an.t.norm_w[0] = mlp_norm_w;
            an.t.u[0] = d_uq_;
            d10_mlp_done = launch_ar_norm(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0, mlp_q, an, 1, rows, C, EPS, stream);
            if (d10_mlp_done) mark(MultiProf::kArMlp);
        }
        if (!d10_mlp_done) {
            launch_attn_res_ar(mlp_arb, mlp_n_blocks, d_resid_fp32_, 0, mlp_q, d_ar_out_, 1, rows, C, EPS, stream);
            mark(MultiProf::kArMlp);

            if (vs.uses_controller) {
                const int j = vs.physical_layer - cfg_.loop.core_start;
                const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
                if (d10_fuse) {
                    CtrlMultiArgs ca{};
                    ca.h[0] = d_ar_out_;
                    ca.query[0] = qm + static_cast<size_t>(2 * j + 1) * C;
                    ca.msg[0] = d_msg_single_;
                    ca.concat[0] = d_ctrl_in_;
                    ca.down[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.down->ptr);
                    ca.forget[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.forget->ptr);
                    ca.gain[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.gain->ptr);
                    ca.zeta[0] = d_zeta_;
                    ca.gated[0] = d_ar_out_;
                    ca.t.norm_w[0] = mlp_norm_w;
                    ca.t.u[0] = d_uq_;
                    d10_mlp_done = launch_loop_ctrl_multi(d_msg_bank0_, d_msg_bank1_, ca, 1, rows, C, RANK, EPS, stream);
                    if (d10_mlp_done) mark(MultiProf::kCtrlMlp, 4);
                }
                if (!d10_mlp_done) {
                    launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                              d_msg_single_, rows, C, EPS, stream);
                    loop_gate(d_ar_out_, lw.ctrl_mlp, d_ar_out_);
                    mark(MultiProf::kCtrlMlp, 4);
                }
            }
            if (!d10_mlp_done) {
                launch_rms_norm_bf16(nullptr, d_ar_out_, mlp_norm_w, d_uq_, rows, C, EPS, stream);
                mark(MultiProf::kNormMlp);
            }
        }
        // Fused MoE Router + Top-K + Experts across all `rows` (pools expert weights across all active streams!)
        rowdot(d_uq_, reinterpret_cast<const __nv_bfloat16*>(lw.moe_gate_w->ptr), nullptr, d_router_scores_, E, 1);
        mark(MultiProf::kRouter);
        launch_moe_topk(d_router_scores_,
                        cfg_.use_gate_bias ? reinterpret_cast<const float*>(lw.moe_gate_b->ptr) : nullptr,
                        d_moe_pick_, d_moe_wts_, rows, E, KTOP, cfg_.route_scale, stream);
        if (d_moe_trace_) trace_moe_pick(v, rows, stream);
        mark(MultiProf::kTopk);

        const QuantType moe_qt = lw.moe_w13->meta.qtype;
        launch_moe_plan(d_moe_pick_, d_moe_items_, d_moe_members_, d_moe_item_count_,
                        rows, KTOP, E, 16, stream);
        mark(MultiProf::kPlan);
        const bool moe_nf3 = (moe_qt != QuantType::NVFP4 && moe_qt != QuantType::MXFP8);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
            mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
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
                mark(moe_nf3 ? MultiProf::kMoeNf3W13 : MultiProf::kMoeW13);
                launch_moe_nf3_w2_verify(
                    d_moe_act_, d_moe_items_, d_moe_item_count_, d_moe_members_,
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(0)),
                    reinterpret_cast<const uint32_t*>(lw.moe_w2->sub_ptr(1)),
                    lw.moe_w2->sub_ptr(2),
                    reinterpret_cast<const float*>(lw.moe_w2->sub_ptr(3)),
                    d_moe_w2_, max_items, C, M, stream);
            }
        }
        if (mp) {
            mark(moe_nf3 ? MultiProf::kMoeNf3W2 : MultiProf::kMoeW2);
            mp->note_items(moe_nf3 ? 1 : 0, d_moe_item_count_, stream);
            mark(MultiProf::kProfCopy);
        }
        launch_moe_combine_batch(d_moe_w2_, d_moe_pick_, d_moe_wts_, d_moe_out_, rows, KTOP, C, stream);

        mark(MultiProf::kCombine);
        hrows(v, 6, d_moe_out_, static_cast<size_t>(C) * 2);
        // mlp_sconv (mode 2) split per stream 0..num_streams-1
        __nv_bfloat16* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks))
                                     ? d_blocks_[blk_idx + 1]
                                     : d_partial_bf16_;
        if (fuse_mlp) {
            SconvMultiArgs ma{};
            for (int s = 0; s < num_streams; ++s) {
                const size_t roff = static_cast<size_t>(row_offs[s]);
                ma.x[s] = d_moe_out_ + roff * C;
                ma.state[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride + 3 * C;
                ma.resid[s] = d_resid_fp32_ + roff * C;
                ma.out[s] = mlp_dst + roff * C;
                ma.save[s] = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV) +
                             kMaxVerifyPerSeq * C;
                ma.rows[s] = counts[s];
            }
            launch_sconv_multi(ma, nullptr, reinterpret_cast<const __nv_bfloat16*>(lw.mlp_sconv_w->ptr), nullptr,
                               num_streams, 0, C, 2, stream);
        } else
        for (int s = 0; s < num_streams; ++s) {
            const int ns = counts[s];
            const size_t roff = static_cast<size_t>(row_offs[s]);
            float* mlp_conv_st = conv_base_s[s] + static_cast<size_t>(v) * conv_stride + 3 * C;
            __nv_bfloat16* v_saved = d_verify_sconv_x_multi_[s] + static_cast<size_t>(v) * kMaxVerifyPerSeq * (2ULL * C + 2ULL * KV);
            cudaMemcpyAsync(v_saved + kMaxVerifyPerSeq * C, d_moe_out_ + roff * C,
                            static_cast<size_t>(ns) * C * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            launch_sconv_batch(d_moe_out_ + roff * C, mlp_conv_st,
                               reinterpret_cast<const __nv_bfloat16*>(lw.mlp_sconv_w->ptr),
                               nullptr, nullptr, d_resid_fp32_ + roff * C,
                               mlp_dst + roff * C, ns, 0, C, 2, stream);
        }
        mark(MultiProf::kMlpSconv, fuse_mlp ? 1 : 2 * num_streams);
        hrows(v, 7, mlp_dst, static_cast<size_t>(C) * 2);
        if (d_hash_) {
            const void* cp[4] = {};
            for (int s = 0; s < num_streams; ++s) cp[s] = conv_base_s[s] + static_cast<size_t>(v) * conv_stride;
            hslots(v, 8, cp, (6ULL * C + 6ULL * KV) * sizeof(float));
        }
    }

    // 2. Final output AttnRes + Norm + Tap 48 capture + Fused Unembed + Softcap + Top-1 across `rows`
    AttnResBlocks fin_arb{};
    const int fin_n = std::min(8, max_phys_blocks);
    for (int b = 0; b < fin_n; ++b) fin_arb.ptr[b] = d_blocks_[b];
    bool d10_fin_done = false;
    if (d10_fuse) {
        ArNormArgs an{};
        an.t.norm_w[0] = reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr);
        an.t.u[0] = d_uq_;
        d10_fin_done = launch_ar_norm(fin_arb, fin_n, d_partial_bf16_, 1,
                                      reinterpret_cast<const float*>(t_output_query_->ptr), an, 1, rows, C, EPS, stream);
    }
    if (!d10_fin_done) {
        launch_attn_res_ar(fin_arb, fin_n, d_partial_bf16_, 1,
                           reinterpret_cast<const float*>(t_output_query_->ptr),
                           d_ar_out_, 1, rows, C, EPS, stream);
        launch_rms_norm_bf16(nullptr, d_ar_out_,
                             reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr),
                             d_uq_, rows, C, EPS, stream);
    }
    if (d_tap_buf_) {
        launch_dspark_scatter_tap(d_uq_, d_tap_buf_, rows, 3, 4, C, stream);
        hrows(num_visits, 0, d_tap_buf_, 4ULL * C * 2);
    }
    mark(MultiProf::kFinalAr, d_tap_buf_ ? 3 : 2);
    launch_linear(d_uq_, t_unembed_, nullptr, d_verify_logits_, rows, VOCAB, C, stream);
    mark(MultiProf::kUnembed, 1, wbytes(t_unembed_));
    if (cfg_.final_logit_softcapping > 0.0f) {
        launch_softcap_fp32(d_verify_logits_, static_cast<int64_t>(rows) * VOCAB,
                            cfg_.final_logit_softcapping, stream);
    }
    launch_top1_fp32(d_verify_logits_, VOCAB, VOCAB, rows, d_verify_top1_val_, d_verify_top1_id_, stream);
    mark(MultiProf::kTop1, cfg_.final_logit_softcapping > 0.0f ? 2 : 1);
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
    if (poison >= 0) cudaMemsetAsync(scratch_slab_, poison & 0xff, scratch_bytes_, stream_);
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

    for (int s = 0; s < num_streams; ++s) {
        // The SWA backup of streams 1..3 holds multi_rows_per_stream() rows; stream 0 has the same limit
        if (!slices[s].seq || slices[s].count <= 0 || slices[s].count > multi_rows_per_stream()) {
            if (err) *err = "ModelRunner::verify_block_multi: invalid slice count";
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
            if (err) *err = "DynamicKvPool exhausted during verify_block_multi";
            return false;
        }
        slots[s] = slices[s].seq->pin_active_slot(*kv_pool_);
    }
    if (total_rows > multi_verify_rows()) {
        if (err) *err = "ModelRunner::verify_block_multi requires total_rows <= multi_verify_rows()";
        return false;
    }
    if (total_rows > 16) g_spec_deep_rounds.fetch_add(1, std::memory_order_relaxed);

    // Check that all streams pinned distinct physical resident slots
    bool distinct_slots = true;
    int slot_key = num_streams << 8;
    for (int s = 0; s < num_streams; ++s) {
        if (!slots[s] || slots[s]->slot_id < 0 || slots[s]->slot_id >= 4) {
            distinct_slots = false;
            break;
        }
        slot_key |= ((slots[s]->slot_id & 3) << (2 * s));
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
        cudaMemcpyAsync(d_step_meta_multi_[s], &h_meta_stage_[s], sizeof(DecodeStepMeta),
                        cudaMemcpyHostToDevice, stream_);
        const int nblk = static_cast<int>(slices[s].seq->global_blocks.size());
        if (nblk > 0) {
            int32_t* h_bt = h_block_table_stage_ + static_cast<size_t>(s) * max_blocks_;
            std::memcpy(h_bt, slices[s].seq->global_blocks.data(), static_cast<size_t>(nblk) * sizeof(int32_t));
            cudaMemcpyAsync(d_block_table_multi_[s], h_bt, static_cast<size_t>(nblk) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
        }
        for (int i = 0; i < counts[s]; ++i) {
            combined_tokens[row_offs[s] + i] = slices[s].tokens[i];
        }
    }
    lookup_embed_to_device(combined_tokens, total_rows, stream_);

    // 2. Snapshot ShortConv + SWA rings for all slots + Fused 48-visit target verification via WDDM CUDA Graph!
    if (hash_trace_file() && !d_hash_) {
        cudaMalloc(&d_hash_, kHashSlots * sizeof(unsigned long long));
        cudaMallocHost(&h_hash_, kHashSlots * sizeof(unsigned long long));
    }
    auto enqueue_multi_body = [&](bool use_meta) {
        if (d_hash_) {
            cudaMemsetAsync(d_hash_, 0, kHashSlots * sizeof(unsigned long long), stream_);
            static const int start_mask = [] {
                const char* e = std::getenv("INK4060_HASH_SITES");
                return e ? std::atoi(e) : 0x1fff;
            }();
            if (start_mask & (1 << 13)) {
                // Persistent per-slot state at round start (written by earlier rounds, rewinds and restores).
                HashJob4 jc{}, jr{};
                const size_t ring_bytes = static_cast<size_t>(cfg_.num_local_visits) * cfg_.sliding_window_size *
                                          cfg_.num_key_value_heads * ((kv_is_k4v4 & 1) ? 144ULL : 208ULL);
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
            cudaMemcpyAsync(slots[s]->conv_backup_vram, slots[s]->conv_state_vram,
                            cfg_.conv_state_bytes_total(), cudaMemcpyDeviceToDevice, stream_);
            launch_swa_backup_slots(static_cast<const uint8_t*>(slots[s]->swa_rings_vram),
                                    d_swa_backup_multi_[s], pos0s[s], counts[s],
                                    cfg_.num_local_visits, cfg_.sliding_window_size, cfg_.num_key_value_heads,
                                    stream_, kv_is_k4v4, use_meta ? d_step_meta_multi_[s] : nullptr);
        }
        if (mprof_on_ && mprof_) mprof_->mark(MultiProf::kBackup, stream_, 2 * num_streams);
        enqueue_48_visits_multi(num_streams, counts, pos0s, slots, stream_, use_meta);
    };

    if (mprof_on_ && mprof_ && num_streams == 4) {
        // Eager diagnostic round: a spin kernel holds the GPU until all launches are queued, so the
        // per-segment event deltas measure GPU execution, not host launch rate.
        mprof_->begin(stream_);
        enqueue_multi_body(true);
        mprof_->end_phase(stream_, true);
    } else if (rcfg_.use_cuda_graph && !d_moe_trace_ && multi_verify_graph_mode() == 1) {
        // Graph key = slot tuple + per-stream row count (1..8), so adaptive draft lengths reuse their graphs.
        int graph_key = slot_key;
        for (int s = 0; s < num_streams; ++s) graph_key |= ((counts[s] - 1) & 7) << (12 + 3 * s);
        // the route of rounds above 16 rows (test override) is a part of the graph: one graph for each route
        graph_key |= ((g_spec_split_override.load(std::memory_order_relaxed) + 1) & 3) << 24;
        static uint64_t s_verify_graph_tick = 0;
        if (!verify_multi_graphs_[graph_key] || !verify_multi_graphs_[graph_key]->is_captured() ||
            verify_multi_graphs_[graph_key]->captured_slot_id() != graph_key) {
            if (!check_cuda(cudaStreamSynchronize(stream_), "verify_multi pre-capture sync", err)) return false;
            evict_lru_graphs(verify_multi_graphs_, kMaxMultiGraphs, graph_key);
            auto& g = verify_multi_graphs_[graph_key];
            if (!g) g = std::make_unique<DecodeCudaGraph>();
            g->set_budgeted(true);
            if (!g->begin_capture(stream_, err)) return false;
            enqueue_multi_body(true);
            if (!g->end_capture(stream_, graph_key, err)) return false;
            if (rprof_) rprof_->note_capture();
        }
        auto& gptr = verify_multi_graphs_[graph_key];
        gptr->lru_tick = ++s_verify_graph_tick;
        gptr->touch();
        prof_launch_begin(rprof_, prof_t0, stream_);
        if (!gptr->launch(stream_, err)) return false;
    } else {
        prof_launch_begin(rprof_, prof_t0, stream_);
        // INK4060_MULTI_VERIFY_GRAPH=0: eager rounds still read positions from the uploaded step meta (the same
        // kernel paths as the graph); the eager default (and =2) passes host positions.
        enqueue_multi_body(multi_verify_graph_mode() == 0);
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
        cudaMemcpyAsync(host_logits.data(), d_verify_logits_,
                        host_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    }
    cudaMemcpyAsync(h_verify_top1_ids_, d_verify_top1_id_,
                    static_cast<size_t>(total_rows) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (d_hash_) cudaMemcpyAsync(h_hash_, d_hash_, kHashSlots * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream_);
    if (!check_cuda(cudaStreamSynchronize(stream_), "verify_block_multi sync", err)) return false;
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
    if (!check_cuda(cudaGetLastError(), "verify_block_multi rewind launch", err)) return false;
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
        cudaMemcpyAsync(d_step_meta_, h_meta_stage_, sizeof(DecodeStepMeta), cudaMemcpyHostToDevice, stream_);
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    auto measure = [&](double& accum_ms, auto&& fn) {
        cudaEventRecord(ev0, stream_);
        fn();
        cudaEventRecord(ev1, stream_);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        accum_ms += ms;
    };

    double t_ar = 0, t_msg = 0, t_ctrl = 0, t_norm = 0, t_qkv_proj = 0, t_wo = 0;
    double t_sconv = 0, t_rel = 0, t_kv_attn = 0, t_kv_attn_g = 0, t_router = 0;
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
                             reinterpret_cast<const __nv_bfloat16*>(t_embed_norm_->ptr),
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
            const size_t bank_bytes = static_cast<size_t>(rows) * C * sizeof(__nv_bfloat16);
            measure(t_msg, [&] {
                cudaMemcpyAsync(d_msg_bank0_, d_blocks_[b0], bank_bytes, cudaMemcpyDeviceToDevice, stream_);
                cudaMemcpyAsync(d_msg_bank1_, d_blocks_[b1], bank_bytes, cudaMemcpyDeviceToDevice, stream_);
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

        const __nv_bfloat16* uq_ptr = d_uq_;
        const __nv_bfloat16* uk_ptr = d_uk_;
        const __nv_bfloat16* uv_ptr = d_uv_;
        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            const float* qkv = reinterpret_cast<const float*>(t_cross_pass_kv_q_->ptr);
            const float* hq_in = d_ar_out_;
            const float* hk_in = vs.is_global ? (d_ar_out_ + rc) : d_ar_out_;
            const float* hv_in = vs.is_global ? (d_ar_out_ + 2 * rc) : d_ar_out_;
            const auto* nq_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.q_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nk_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.k_input_norm->ptr : lw.attn_norm->ptr);
            const auto* nv_w = reinterpret_cast<const __nv_bfloat16*>(vs.is_global ? lw.v_input_norm->ptr : lw.attn_norm->ptr);

            // As enqueue_48_visits: the three roles in one fused launch when the path is on. Its time (message,
            // gate and RMSNorm of the three roles) is in t_ctrl.
            CtrlPfArgs pa{};
            const float* const pf_h[3] = {hq_in, hk_in, hv_in};
            const float* const pf_q[3] = {qm + static_cast<size_t>(2 * j) * C, qkv + static_cast<size_t>(2 * j) * C,
                                          qkv + static_cast<size_t>(2 * j + 1) * C};
            const ControllerWeights* const pf_c[3] = {&lw.ctrl_attn, &lw.ctrl_k, &lw.ctrl_v};
            const __nv_bfloat16* const pf_n[3] = {nq_w, nk_w, nv_w};
            __nv_bfloat16* const pf_u[3] = {d_uq_, d_uk_, d_uv_};
            for (int r = 0; r < 3; ++r) {
                pa.query[r] = pf_q[r];
                pa.h[r] = pf_h[r];
                pa.down[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->down->ptr);
                pa.forget[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->forget->ptr);
                pa.gain[r] = reinterpret_cast<const __nv_bfloat16*>(pf_c[r]->gain->ptr);
                pa.norm_w[r] = pf_n[r];
                pa.u[r] = pf_u[r];
            }
            bool ctrl3_fused = false;
            measure(t_ctrl, [&] {
                ctrl3_fused = launch_loop_ctrl_prefill(d_msg_bank0_, d_msg_bank1_, pa, 3, rows, C, RANK, EPS, stream_);
            });
            if (!ctrl3_fused) {
                measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j) * C, d_msg_single_, rows, C, EPS, stream_); });
                measure(t_ctrl, [&] { launch_loop_gate(hq_in, d_msg_single_, reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.down->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.forget->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_attn.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
                measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nq_w, d_uq_, rows, C, EPS, stream_); });

                measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j) * C, d_msg_single_, rows, C, EPS, stream_); });
                measure(t_ctrl, [&] { launch_loop_gate(hk_in, d_msg_single_, reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.down->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.forget->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_k.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
                measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nk_w, d_uk_, rows, C, EPS, stream_); });

                measure(t_msg, [&] { launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qkv + static_cast<size_t>(2 * j + 1) * C, d_msg_single_, rows, C, EPS, stream_); });
                measure(t_ctrl, [&] { launch_loop_gate(hv_in, d_msg_single_, reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.down->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.forget->ptr), reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_v.gain->ptr), d_zeta_, d_gated_tmp_, rows, C, RANK, EPS, stream_, d_ctrl_in_); });
                measure(t_norm, [&] { launch_rms_norm_bf16(nullptr, d_gated_tmp_, nv_w, d_uv_, rows, C, EPS, stream_); });
            }
        } else if (vs.is_global) {
            measure(t_norm, [&] {
                launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const __nv_bfloat16*>(lw.q_input_norm->ptr), d_uq_, rows, C, EPS, stream_);
                launch_rms_norm_bf16(nullptr, d_ar_out_ + rc, reinterpret_cast<const __nv_bfloat16*>(lw.k_input_norm->ptr), d_uk_, rows, C, EPS, stream_);
                launch_rms_norm_bf16(nullptr, d_ar_out_ + 2 * rc, reinterpret_cast<const __nv_bfloat16*>(lw.v_input_norm->ptr), d_uv_, rows, C, EPS, stream_);
            });
        } else {
            measure(t_norm, [&] {
                launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const __nv_bfloat16*>(lw.attn_norm->ptr), d_uq_, rows, C, EPS, stream_);
            });
            uk_ptr = d_uq_;
            uv_ptr = d_uq_;
        }

        measure(t_qkv_proj, [&] {
            // the same grouped launch as the prefill path (launch_linears), so the profile times the production kernels
            const LinearJob jobs[5] = {{uq_ptr, lw.wq_du, d_q_raw_, nullptr, Q},
                                       {uk_ptr, lw.wk_dv, d_k_raw_, nullptr, KV},
                                       {uv_ptr, lw.wv_dv, d_v_raw_, nullptr, KV},
                                       {uq_ptr, lw.wr_du, d_rel_raw_, nullptr, H * DREL},
                                       {uq_ptr, lw.gate_attn, d_gate_buf_, nullptr, Q}};
            launch_linears(jobs, 5, rows, C, stream_);
            launch_rowdot_bf16(uq_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.attn_sink_proj->ptr),
                               d_sink_buf_, nullptr, rows, H, C, 0, stream_);
        });

        float* v_conv = conv_base + static_cast<size_t>(v) * conv_stride;
        float* attn_conv_st = v_conv;
        float* mlp_conv_st = v_conv + 3 * C;
        float* k_conv_st = v_conv + 6 * C;
        float* v_conv_st = v_conv + 6 * C + 3 * KV;

        measure(t_sconv, [&] {
            if (vs.is_global) {
                launch_rowdot_bf16(uk_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_proj->ptr),
                                   nullptr, d_k_dyn_, rows, KVH * 4, C, 2, stream_);
                launch_rowdot_bf16(uv_ptr, reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_proj->ptr),
                                   nullptr, d_v_dyn_, rows, KVH * 4, C, 2, stream_);
                launch_sconv_batch(d_k_raw_, k_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                                   d_k_dyn_, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream_);
                launch_sconv_batch(d_v_raw_, v_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                                   d_v_dyn_, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream_);
            } else {
                launch_sconv_batch(d_k_raw_, k_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.k_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_k_conv_, rows, KVH, KV, 0, stream_);
                launch_sconv_batch(d_v_raw_, v_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.v_sconv_w->ptr),
                                   nullptr, nullptr, nullptr, d_v_conv_, rows, KVH, KV, 0, stream_);
            }
        });

        const auto* q_scale = reinterpret_cast<const __nv_bfloat16*>(lw.q_l2_clip_scale->ptr);
        const auto* rel_scale = reinterpret_cast<const __nv_bfloat16*>(lw.rel_l2_clip_scale->ptr);
        const auto* rel_proj = reinterpret_cast<const __nv_bfloat16*>(lw.rel_logits_proj->ptr);

        if (use_decode_meta) {
            measure(t_rel, [&] {
                launch_rel_table_decode_meta(d_rel_raw_, rel_scale, rel_proj, d_step_meta_, d_rel_tab_,
                                             H, DREL, REXT, vs.is_global ? 1 : 0,
                                             cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_);
            });
            measure(vs.is_global ? t_kv_attn_g : t_kv_attn, [&] {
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
            // As the prefill path: the attention launch makes the relative bias (then its time is in the attention line).
            const RelInlineSrc rel_src{d_rel_raw_, rel_scale, rel_proj, d_rel_tab_, DREL, cfg_.rel_l2_clip_threshold};
            const RelInlineSrc* rel_inl = (rows > 8 && prefill_rel_inline_on(vs.is_global)) ? &rel_src : nullptr;
            if (!rel_inl) {
                measure(t_rel, [&] {
                    launch_rel_table_prefill(d_rel_raw_, rel_scale, rel_proj, pos0, d_rel_tab_,
                                             rows, H, DREL, REXT, vs.is_global ? 1 : 0,
                                             cfg_.rel_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_);
                });
            }
            measure(vs.is_global ? t_kv_attn_g : t_kv_attn, [&] {
                if (vs.is_global) {
                    launch_kv_write_paged_k8v4_prefill(d_k_conv_, d_v_conv_, global_kv_slab, d_block_table_,
                                                       pos0, rows, vs.global_visit_idx, cfg_.num_global_visits,
                                                       KVH, cfg_.qk_l2_clip_threshold, EPS, stream_,
                                                       host_kv_slab, vram_blocks, kv_is_k4v4);
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             global_kv_slab, d_block_table_, nullptr, d_attn_out_,
                                             pos0, rows, 1, vs.global_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_,
                                             host_kv_slab, vram_blocks, kv_is_k4v4, nullptr, rel_inl);
                } else {
                    launch_kv_write_linear_k8v4_prefill(d_k_conv_, d_v_conv_, d_swa_chunk_kv_, rows, KVH,
                                                        cfg_.qk_l2_clip_threshold, EPS, stream_, kv_is_k4v4);
                    launch_attn_k8v4_prefill(d_q_raw_, q_scale, d_rel_tab_, d_sink_buf_, d_gate_buf_,
                                             swa_rings, nullptr, d_swa_chunk_kv_, d_attn_out_,
                                             pos0, rows, 0, vs.local_visit_idx, cfg_.num_global_visits, WIN,
                                             H, KVH, REXT, cfg_.qk_l2_clip_threshold, cfg_.log_scaling_n_floor, cfg_.log_scaling_alpha, stream_,
                                             nullptr, 0, kv_is_k4v4, nullptr, rel_inl);
                    launch_swa_commit_chunk_k8v4(d_swa_chunk_kv_, swa_rings, pos0, rows, vs.local_visit_idx, WIN, KVH, stream_, kv_is_k4v4);
                }
            });
        }

        measure(t_wo, [&] {
            launch_linear(d_attn_out_, lw.wo_ud, d_proj_out_, nullptr, rows, C, Q, stream_);
        });
        const __nv_bfloat16* sconv_base = (pos_in_blk == 0) ? nullptr : d_partial_bf16_;
        measure(t_sconv, [&] {
            launch_sconv_batch(d_proj_out_, attn_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.attn_sconv_w->ptr),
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
        bool ctrl_fused = false;
        if (vs.uses_controller) {
            const int j = vs.physical_layer - cfg_.loop.core_start;
            const float* qm = reinterpret_cast<const float*>(t_cross_pass_q_->ptr);
            CtrlPfArgs pm{};
            pm.query[0] = qm + static_cast<size_t>(2 * j + 1) * C;
            pm.h[0] = d_ar_out_;
            pm.down[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.down->ptr);
            pm.forget[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.forget->ptr);
            pm.gain[0] = reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.gain->ptr);
            pm.norm_w[0] = reinterpret_cast<const __nv_bfloat16*>(lw.mlp_norm->ptr);
            pm.u[0] = d_uq_;
            measure(t_ctrl, [&] {
                ctrl_fused = launch_loop_ctrl_prefill(d_msg_bank0_, d_msg_bank1_, pm, 1, rows, C, RANK, EPS, stream_);
            });
            if (!ctrl_fused) {
                measure(t_msg, [&] {
                    launch_loop_messages_role(d_msg_bank0_, d_msg_bank1_, qm + static_cast<size_t>(2 * j + 1) * C,
                                              d_msg_single_, rows, C, EPS, stream_);
                });
                measure(t_ctrl, [&] {
                    launch_loop_gate(d_ar_out_, d_msg_single_,
                                     reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.down->ptr),
                                     reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.forget->ptr),
                                     reinterpret_cast<const __nv_bfloat16*>(lw.ctrl_mlp.gain->ptr),
                                     d_zeta_, d_ar_out_, rows, C, RANK, EPS, stream_, d_ctrl_in_);
                });
            }
        }
        if (!ctrl_fused) {
            measure(t_norm, [&] {
                launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const __nv_bfloat16*>(lw.mlp_norm->ptr),
                                     d_uq_, rows, C, EPS, stream_);
            });
        }
        measure(t_router, [&] {
            launch_rowdot_bf16(d_uq_, reinterpret_cast<const __nv_bfloat16*>(lw.moe_gate_w->ptr),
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

        __nv_bfloat16* mlp_dst = (vs.closes_attn_res_block && (blk_idx + 1 < max_phys_blocks)) ? d_blocks_[blk_idx + 1] : d_partial_bf16_;
        measure(t_sconv, [&] {
            launch_sconv_batch(d_moe_out_, mlp_conv_st, reinterpret_cast<const __nv_bfloat16*>(lw.mlp_sconv_w->ptr),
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
            launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr), d_uq_, rows, C, EPS, stream_);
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
            launch_rms_norm_bf16(nullptr, d_ar_out_, reinterpret_cast<const __nv_bfloat16*>(t_final_norm_->ptr), d_uq_, 1, C, EPS, stream_);
            launch_linear(d_uq_, t_unembed_, nullptr, d_logits_, 1, VOCAB, C, stream_);
            if (cfg_.final_logit_softcapping > 0.0f) launch_softcap_fp32(d_logits_, VOCAB, cfg_.final_logit_softcapping, stream_);
            launch_top1_fp32(d_logits_, VOCAB, VOCAB, 1, d_top1_val_, d_top1_id_, stream_);
        }
    });

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    seq.num_tokens = target_total;
    slot->current_pos = target_total;

    const double tot = t_ar + t_msg + t_ctrl + t_norm + t_qkv_proj + t_wo + t_sconv + t_rel + t_kv_attn + t_kv_attn_g + t_router + t_moe_nvfp4 + t_moe_nf3 + t_moe_mxfp8 + t_moe_plan_comb + t_unembed;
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
    pr("KV+Attn local", t_kv_attn);
    pr("KV+Attn global", t_kv_attn_g);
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
