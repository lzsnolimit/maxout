#include "engine/qwen4_runner.hpp"

#include "cache/metal_backend.hpp"
#include "core/qwen4_hlo_config.hpp"
#include "engine/qwen4_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4 {

namespace {

inline double runner_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline bool timing_enabled() {
    static const bool en = (std::getenv("QWEN4_TIMING") && std::atoi(std::getenv("QWEN4_TIMING")) != 0);
    return en;
}

inline size_t align256(size_t n) {
    return (n + 255ULL) & ~255ULL;
}

template <typename T>
T* bump_alloc(uint8_t*& ptr, size_t count) {
    T* out = reinterpret_cast<T*>(ptr);
    ptr += align256(count * sizeof(T));
    return out;
}

}  // namespace

// =============================================================================
// Qwen4StreamState
// =============================================================================

Qwen4StreamState::~Qwen4StreamState() {
    free_all();
}

Qwen4StreamState::Qwen4StreamState(Qwen4StreamState&& o) noexcept {
    *this = std::move(o);
}

Qwen4StreamState& Qwen4StreamState::operator=(Qwen4StreamState&& o) noexcept {
    if (this == &o) return *this;
    free_all();
    seq_len = o.seq_len;
    max_seq_len = o.max_seq_len;
    mtp_seq_len = o.mtp_seq_len;
    gdn_conv_state = std::move(o.gdn_conv_state);
    gdn_ssm_state = std::move(o.gdn_ssm_state);
    kv_pool = o.kv_pool;
    pages = std::move(o.pages);
    d_block_table = o.d_block_table;
    max_pages = o.max_pages;
    qsa_idx_tail = std::move(o.qsa_idx_tail);
    qsa_k_cache = std::move(o.qsa_k_cache);
    qsa_v_cache = std::move(o.qsa_v_cache);
    qsa_idx_k_cache = std::move(o.qsa_idx_k_cache);
    qsa_pooled_k = std::move(o.qsa_pooled_k);
    qsa_pooled_blocks = std::move(o.qsa_pooled_blocks);
    ple_token_history[0] = o.ple_token_history[0];
    ple_token_history[1] = o.ple_token_history[1];
    ple_conv_state = o.ple_conv_state;
    mtp_k_cache = o.mtp_k_cache;
    mtp_v_cache = o.mtp_v_cache;
    mtp_idx_k_cache = o.mtp_idx_k_cache;
    mtp_pooled_k = o.mtp_pooled_k;
    mtp_pooled_blocks = o.mtp_pooled_blocks;
    mtp_max_seq_len = o.mtp_max_seq_len;
    last_backbone_hidden = o.last_backbone_hidden;
    slab = o.slab;
    slab_bytes = o.slab_bytes;
    o.kv_pool = nullptr;
    o.d_block_table = nullptr;
    o.max_pages = 0;
    o.slab = nullptr;
    o.slab_bytes = 0;
    return *this;
}

void Qwen4StreamState::free_all() {
    if (kv_pool && !pages.empty()) {
        kv_pool->release_pages(pages);
        pages.clear();
    }
    kv_pool = nullptr;
    d_block_table = nullptr;
    max_pages = 0;
    qsa_idx_tail.clear();
    if (slab) {
        metal_free_shared(slab);
        slab = nullptr;
        slab_bytes = 0;
    }
    gdn_conv_state.clear();
    gdn_ssm_state.clear();
    qsa_k_cache.clear();
    qsa_v_cache.clear();
    qsa_idx_k_cache.clear();
    qsa_pooled_k.clear();
    qsa_pooled_blocks.clear();
    ple_conv_state = nullptr;
    mtp_k_cache = nullptr;
    mtp_v_cache = nullptr;
    mtp_idx_k_cache = nullptr;
    mtp_pooled_k = nullptr;
    last_backbone_hidden = nullptr;
    seq_len = 0;
    mtp_seq_len = 0;
    mtp_max_seq_len = 0;
    max_seq_len = 0;
}

bool Qwen4StreamState::init(const Qwen4Config& cfg, int max_len, bool with_mtp, std::string* err) {
    free_all();
    max_seq_len = max_len;
    mtp_max_seq_len = with_mtp ? max_len : 0;

    const int n_lin = cfg.num_linear_layers();
    const int n_qsa = cfg.num_full_layers();
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    const size_t kv_elems = static_cast<size_t>(max_len) * cfg.num_key_value_heads * cfg.head_dim;
    const size_t idx_k_elems = static_cast<size_t>(max_len) * cfg.indexer_head_dim;
    const size_t max_blocks = static_cast<size_t>(max_len / cfg.indexer_compress_ratio + 1);
    const size_t pooled_k_elems = max_blocks * cfg.indexer_head_dim;
    const size_t ple_conv_elems = static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size();

    size_t total = 0;
    total += static_cast<size_t>(n_lin) * (align256(gdn_conv_elems * sizeof(bf16_t)) +
                                           align256(gdn_ssm_elems * sizeof(float)));
    total += static_cast<size_t>(n_qsa) * (2 * align256(kv_elems * sizeof(bf16_t)) +
                                           align256(idx_k_elems * sizeof(bf16_t)) +
                                           align256(pooled_k_elems * sizeof(bf16_t)));
    total += align256(ple_conv_elems * sizeof(bf16_t));
    total += align256(static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(bf16_t));
    if (with_mtp) {
        total += 2 * align256(kv_elems * sizeof(bf16_t)) +
                 align256(idx_k_elems * sizeof(bf16_t)) +
                 align256(pooled_k_elems * sizeof(bf16_t));
    }

    slab = metal_alloc_shared(total);
    if (!slab) {
        if (err) *err = "failed to allocate stream state Metal slab (" + std::to_string(total) + " B)";
        return false;
    }
    slab_bytes = total;
    std::memset(slab, 0, total);

    uint8_t* p = static_cast<uint8_t*>(slab);
    gdn_conv_state.resize(n_lin);
    gdn_ssm_state.resize(n_lin);
    for (int i = 0; i < n_lin; ++i) {
        gdn_conv_state[i] = bump_alloc<bf16_t>(p, gdn_conv_elems);
        gdn_ssm_state[i] = bump_alloc<float>(p, gdn_ssm_elems);
    }

    qsa_k_cache.resize(n_qsa);
    qsa_v_cache.resize(n_qsa);
    qsa_idx_k_cache.resize(n_qsa);
    qsa_pooled_k.resize(n_qsa);
    qsa_pooled_blocks.assign(n_qsa, 0);
    for (int i = 0; i < n_qsa; ++i) {
        qsa_k_cache[i] = bump_alloc<bf16_t>(p, kv_elems);
        qsa_v_cache[i] = bump_alloc<bf16_t>(p, kv_elems);
        qsa_idx_k_cache[i] = bump_alloc<bf16_t>(p, idx_k_elems);
        qsa_pooled_k[i] = bump_alloc<bf16_t>(p, pooled_k_elems);
    }

    ple_conv_state = bump_alloc<bf16_t>(p, ple_conv_elems);
    last_backbone_hidden = bump_alloc<bf16_t>(p, static_cast<size_t>(cfg.hc_hidden_size()));
    if (with_mtp) {
        mtp_k_cache = bump_alloc<bf16_t>(p, kv_elems);
        mtp_v_cache = bump_alloc<bf16_t>(p, kv_elems);
        mtp_idx_k_cache = bump_alloc<bf16_t>(p, idx_k_elems);
        mtp_pooled_k = bump_alloc<bf16_t>(p, pooled_k_elems);
    }

    reset(cfg);
    return true;
}

bool Qwen4StreamState::init_paged(const Qwen4Config& cfg, Qwen4KvPool* pool, int max_len,
                                  bool with_mtp, std::string* err) {
    free_all();
    if (!pool || pool->num_pages <= 0) {
        if (err) *err = "init_paged requires an initialized Qwen4KvPool";
        return false;
    }
    kv_pool = pool;
    max_seq_len = max_len;
    max_pages = (max_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;

    const int n_lin = cfg.num_linear_layers();
    const int n_qsa = cfg.num_full_layers();
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    const size_t ple_conv_elems = static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size();
    const size_t idx_tail_elems = 4ULL * static_cast<size_t>(cfg.indexer_head_dim);

    size_t total = 0;
    total += static_cast<size_t>(n_lin) * (align256(gdn_conv_elems * sizeof(bf16_t)) +
                                           align256(gdn_ssm_elems * sizeof(float)));
    total += align256(static_cast<size_t>(max_pages) * sizeof(int32_t));
    total += static_cast<size_t>(n_qsa) * align256(idx_tail_elems * sizeof(bf16_t));
    total += align256(ple_conv_elems * sizeof(bf16_t));
    total += align256(static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(bf16_t));

    // Optional MTP 1-layer cache (~2.3 KiB/tok -> ~37 MiB/slot at 16384 output cap)
    const int mtp_cap = std::min(max_len, 16384);
    mtp_max_seq_len = with_mtp ? mtp_cap : 0;
    const size_t mtp_kv_elems = static_cast<size_t>(mtp_cap) * cfg.num_key_value_heads * cfg.head_dim;
    const size_t mtp_idx_elems = static_cast<size_t>(mtp_cap) * cfg.indexer_head_dim;
    const size_t mtp_pk_elems = static_cast<size_t>(mtp_cap / cfg.indexer_compress_ratio + 1) * cfg.indexer_head_dim;
    if (with_mtp) {
        total += 2 * align256(mtp_kv_elems * sizeof(bf16_t)) +
                 align256(mtp_idx_elems * sizeof(bf16_t)) +
                 align256(mtp_pk_elems * sizeof(bf16_t));
    }

    slab = metal_alloc_shared(total);
    if (!slab) {
        kv_pool = nullptr;
        if (err) *err = "failed to allocate paged stream state slab (" + std::to_string(total) + " B)";
        return false;
    }
    slab_bytes = total;
    std::memset(slab, 0, total);

    uint8_t* p = static_cast<uint8_t*>(slab);
    gdn_conv_state.resize(n_lin);
    gdn_ssm_state.resize(n_lin);
    for (int i = 0; i < n_lin; ++i) {
        gdn_conv_state[i] = bump_alloc<bf16_t>(p, gdn_conv_elems);
        gdn_ssm_state[i] = bump_alloc<float>(p, gdn_ssm_elems);
    }
    d_block_table = bump_alloc<int32_t>(p, static_cast<size_t>(max_pages));
    qsa_idx_tail.resize(n_qsa);
    qsa_pooled_blocks.assign(n_qsa, 0);
    for (int i = 0; i < n_qsa; ++i) {
        qsa_idx_tail[i] = bump_alloc<bf16_t>(p, idx_tail_elems);
    }
    ple_conv_state = bump_alloc<bf16_t>(p, ple_conv_elems);
    last_backbone_hidden = bump_alloc<bf16_t>(p, static_cast<size_t>(cfg.hc_hidden_size()));
    if (with_mtp) {
        mtp_k_cache = bump_alloc<bf16_t>(p, mtp_kv_elems);
        mtp_v_cache = bump_alloc<bf16_t>(p, mtp_kv_elems);
        mtp_idx_k_cache = bump_alloc<bf16_t>(p, mtp_idx_elems);
        mtp_pooled_k = bump_alloc<bf16_t>(p, mtp_pk_elems);
    }

    reset(cfg);
    return true;
}

bool Qwen4StreamState::ensure_pages_for(int target_seq_len, std::string* err) {
    if (!kv_pool) return true;
    if (target_seq_len > max_seq_len) {
        if (err) *err = "target_seq_len exceeds stream max_seq_len";
        return false;
    }
    // Copy-on-Write check if appending into a shared partially-filled last page
    if (seq_len > 0 && (seq_len % Qwen4KvPool::kPageTokens) != 0 && !pages.empty()) {
        const int32_t last_pid = pages.back();
        if (kv_pool->ref_count(last_pid) > 1) {
            std::vector<int32_t> fresh;
            if (!kv_pool->alloc_pages(1, fresh)) {
                if (err) *err = "Qwen4KvPool out of pages during CoW";
                return false;
            }
            if (!kv_pool->copy_page_sync(fresh[0], last_pid, err)) {
                kv_pool->release_pages(fresh);
                return false;
            }
            kv_pool->release_pages({last_pid});
            pages.back() = fresh[0];
            d_block_table[pages.size() - 1] = fresh[0];
        }
    }
    const int needed = (target_seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
    const int have = static_cast<int>(pages.size());
    if (needed > have) {
        if (needed > max_pages) {
            if (err) *err = "page count exceeds stream block_table capacity";
            return false;
        }
        if (!kv_pool->alloc_pages(needed - have, pages)) {
            if (err) *err = "Qwen4KvPool exhausted (no free pages)";
            return false;
        }
        for (int i = have; i < needed; ++i) {
            d_block_table[i] = pages[i];
        }
    }
    return true;
}

bool Qwen4StreamState::snapshot_prefix(const Qwen4Config& cfg, const int32_t* tokens, int aligned_len,
                                       HybridPrefixEntry& out_entry, std::string* err) const {
    if (!kv_pool || !tokens || aligned_len <= 0 ||
        (aligned_len % Qwen4KvPool::kPageTokens) != 0 || aligned_len > seq_len) {
        if (err) *err = "snapshot_prefix requires paged state and page-aligned prefix length";
        return false;
    }
    if (!metal_sync(err)) return false;

    const int n_pages = aligned_len / Qwen4KvPool::kPageTokens;
    out_entry = HybridPrefixEntry{};
    out_entry.tokens.assign(tokens, tokens + aligned_len);
    out_entry.pages.assign(pages.begin(), pages.begin() + n_pages);

    const int n_lin = cfg.num_linear_layers();
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    out_entry.gdn_conv.resize(n_lin);
    out_entry.gdn_ssm.resize(n_lin);
    for (int i = 0; i < n_lin; ++i) {
        out_entry.gdn_conv[i].assign(gdn_conv_state[i], gdn_conv_state[i] + gdn_conv_elems);
        out_entry.gdn_ssm[i].assign(gdn_ssm_state[i], gdn_ssm_state[i] + gdn_ssm_elems);
    }
    out_entry.ple_token_history[0] = static_cast<int32_t>(ple_token_history[0]);
    out_entry.ple_token_history[1] = static_cast<int32_t>(ple_token_history[1]);
    const size_t ple_conv_elems = static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size();
    out_entry.ple_conv.assign(ple_conv_state, ple_conv_state + ple_conv_elems);
    return true;
}

bool Qwen4StreamState::restore_prefix(const Qwen4Config& cfg, const HybridPrefixEntry& entry, std::string* err) {
    if (!kv_pool || entry.pages.empty() || static_cast<int>(entry.pages.size()) > max_pages) {
        if (err) *err = "restore_prefix invalid entry or non-paged state";
        return false;
    }
    reset(cfg);
    pages = entry.pages;  // caller already retained pages in kv_pool!
    for (size_t i = 0; i < pages.size(); ++i) {
        d_block_table[i] = pages[i];
    }
    seq_len = static_cast<int>(entry.tokens.size());
    const int n_blocks = seq_len / cfg.indexer_compress_ratio;
    std::fill(qsa_pooled_blocks.begin(), qsa_pooled_blocks.end(), n_blocks);

    for (size_t i = 0; i < gdn_conv_state.size() && i < entry.gdn_conv.size(); ++i) {
        std::memcpy(gdn_conv_state[i], entry.gdn_conv[i].data(), entry.gdn_conv[i].size() * sizeof(bf16_t));
        std::memcpy(gdn_ssm_state[i], entry.gdn_ssm[i].data(), entry.gdn_ssm[i].size() * sizeof(float));
    }
    ple_token_history[0] = entry.ple_token_history[0];
    ple_token_history[1] = entry.ple_token_history[1];
    if (ple_conv_state && !entry.ple_conv.empty()) {
        std::memcpy(ple_conv_state, entry.ple_conv.data(), entry.ple_conv.size() * sizeof(bf16_t));
    }
    return true;
}

void Qwen4StreamState::reset(const Qwen4Config& cfg) {
    if (kv_pool && !pages.empty()) {
        (void)metal_sync(nullptr);
        kv_pool->release_pages(pages);
        pages.clear();
    }
    seq_len = 0;
    mtp_seq_len = 0;
    mtp_pooled_blocks = 0;
    std::fill(qsa_pooled_blocks.begin(), qsa_pooled_blocks.end(), 0);
    ple_token_history[0] = cfg.eos_token_id;
    ple_token_history[1] = cfg.eos_token_id;
    if (slab && slab_bytes > 0) {
        (void)metal_sync(nullptr);
        // Zero recurrent states (GDN conv + SSM + PLE conv + QSA 4-token raw tail).
        const size_t gdn_conv_bytes = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim() * sizeof(bf16_t);
        const size_t gdn_ssm_bytes = static_cast<size_t>(cfg.linear_num_value_heads) *
                                     cfg.linear_value_head_dim * cfg.linear_key_head_dim * sizeof(float);
        for (size_t i = 0; i < gdn_conv_state.size(); ++i) {
            std::memset(gdn_conv_state[i], 0, gdn_conv_bytes);
            std::memset(gdn_ssm_state[i], 0, gdn_ssm_bytes);
        }
        if (ple_conv_state) {
            std::memset(ple_conv_state, 0, static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size() * sizeof(bf16_t));
        }
        const size_t tail_bytes = 4ULL * static_cast<size_t>(cfg.indexer_head_dim) * sizeof(bf16_t);
        for (bf16_t* tptr : qsa_idx_tail) {
            if (tptr) std::memset(tptr, 0, tail_bytes);
        }
    }
}

// =============================================================================
// Qwen4Runner
// =============================================================================

Qwen4Runner::~Qwen4Runner() {
    shutdown();
}

void Qwen4Runner::wait_ple_prefetch() {
    if (ple_prefetch_fut_.valid()) {
        ple_prefetch_fut_.wait();
    }
}

void Qwen4Runner::prefetch_ple_async(const int64_t prev_hist[2], const int32_t* tokens, int T) {
    if (!w_ || !w_->ple.present || !tokens || T <= 0 || T > rcfg_.max_prefill_chunk) return;
    if (!HloConfig::get().use_async_ple_prefetch) return;
    wait_ple_prefetch();

    const int next_slot = 1 - active_ple_slot_;
    ple_prefetch_slot_ = next_slot;
    ple_prefetch_hist_in_[0] = prev_hist[0];
    ple_prefetch_hist_in_[1] = prev_hist[1];
    ple_prefetch_tokens_.assign(tokens, tokens + T);

    const auto& cfg = w_->cfg;
    auto ngram_ids = std::make_shared<std::vector<int64_t>>(static_cast<size_t>(T) * cfg.ple_ngram_heads());
    compute_ple_ngram_ids(prev_hist, tokens, T, ngram_ids->data(), ple_prefetch_hist_out_);

    const Qwen4Weights* w_ptr = w_;
    bf16_t* dst = d_ple_emb_[next_slot];
    ple_prefetch_fut_ = std::async(std::launch::async, [w_ptr, ngram_ids, T, dst]() {
        w_ptr->gather_ple_embeddings_cpu(ngram_ids->data(), T, dst);
    });
}

void Qwen4Runner::shutdown() {
    wait_ple_prefetch();
    ple_prefetch_slot_ = -1;
    ple_prefetch_tokens_.clear();
    if (scratch_slab_) {
        metal_free_shared(scratch_slab_);
        scratch_slab_ = nullptr;
        scratch_bytes_ = 0;
    }
    d_ple_emb_[0] = nullptr;
    d_ple_emb_[1] = nullptr;
    w_ = nullptr;
}

bool Qwen4Runner::init(const Qwen4Weights& weights, const Qwen4RunnerConfig& rcfg, std::string* err) {
    shutdown();
    w_ = &weights;
    rcfg_ = rcfg;
    const auto& cfg = w_->cfg;

    if (!metal_init_error().empty()) {
        if (err) *err = metal_init_error();
        return false;
    }

    layer_to_linear_.assign(cfg.num_hidden_layers, -1);
    layer_to_qsa_.assign(cfg.num_hidden_layers, -1);
    int lin_i = 0, qsa_i = 0;
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.is_linear_layer[i]) layer_to_linear_[i] = lin_i++;
        else layer_to_qsa_[i] = qsa_i++;
    }

    const size_t M = static_cast<size_t>(std::max(rcfg.max_prefill_chunk, kMaxMultiVerifyRows));
    const size_t H = static_cast<size_t>(cfg.hidden_size);         // 2048
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());   // 8192
    const size_t max_blocks = static_cast<size_t>(rcfg.max_seq_len / cfg.indexer_compress_ratio + 1);
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;

    size_t total = 0;
    auto add = [&](size_t elems, size_t esz) { total += align256(elems * esz); };

    const size_t max_moe_tiles = static_cast<size_t>(cfg.num_experts) + (M * cfg.num_experts_per_tok + 7) / 8;
    const size_t fused_proj_cols = static_cast<size_t>(cfg.gdn_conv_dim() + cfg.gdn_value_dim() + 2 * cfg.linear_num_value_heads);

    add(M, sizeof(int32_t));                                  // d_tokens_
    add(kMaxMultiVerifyRows, sizeof(int32_t));                // d_argmax_
    add(kMaxMultiVerifyRows * 64, sizeof(float));             // d_argmax_pv_
    add(kMaxMultiVerifyRows * 64, sizeof(int32_t));           // d_argmax_pi_
    add(M * HC, sizeof(bf16_t));                              // d_hyper_
    add(M * HC, sizeof(bf16_t));                              // d_normed_
    add(M * (cfg.hc_lowrank + cfg.hc_count), sizeof(bf16_t)); // d_hc_fused_
    add(M * cfg.hc_lowrank, sizeof(bf16_t));                  // d_mix_low_
    add(M * HC, sizeof(bf16_t));                              // d_mix_up_
    add(M * cfg.hc_count, sizeof(bf16_t));                    // d_raw_inj_
    add(M * cfg.hc_count, sizeof(float));                     // d_inj_w_
    add(M * H, sizeof(bf16_t));                               // d_mixed_
    add(M * H, sizeof(bf16_t));                               // d_branch_

    add(M * cfg.ple_embed_dim, sizeof(bf16_t));               // d_ple_emb_[0]
    add(M * cfg.ple_embed_dim, sizeof(bf16_t));               // d_ple_emb_[1]
    add(M * HC, sizeof(bf16_t));                              // d_ple_keys_
    add(M * H, sizeof(bf16_t));                               // d_ple_vals_
    add(M * HC, sizeof(bf16_t));                              // d_ple_gated_
    add(M * HC, sizeof(bf16_t));                              // d_ple_nconv_

    add(M * fused_proj_cols, sizeof(bf16_t));                 // d_proj_fused_
    add(M * HC, sizeof(bf16_t));                              // d_qkv_ (8192)
    add(M * HC, sizeof(bf16_t));                              // d_conv_out_ (8192)
    add(M * (cfg.num_attention_heads * cfg.head_dim), sizeof(bf16_t)); // d_z_or_q_ (4096)
    add(M * (cfg.num_attention_heads * cfg.head_dim), sizeof(bf16_t)); // d_y_or_gate_ (4096)
    add(M * (cfg.num_key_value_heads * cfg.head_dim), sizeof(bf16_t)); // d_a_or_k_ (512)
    add(M * (cfg.num_key_value_heads * cfg.head_dim), sizeof(bf16_t)); // d_b_or_v_ (512)
    add(M * (cfg.num_attention_heads * cfg.head_dim), sizeof(bf16_t)); // d_attn_out_ (4096)
    add(M * cfg.linear_num_value_heads, sizeof(float));       // d_g_
    add(M * cfg.linear_num_value_heads, sizeof(float));       // d_beta_
    bt_stride_ = (rcfg.max_seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
    add(M * (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, sizeof(bf16_t)); // d_idx_qk_ (640)
    add(M * cfg.indexer_n_heads * cfg.indexer_head_dim, sizeof(bf16_t));       // d_idx_q_ (512)
    add((M + 4) * cfg.indexer_head_dim, sizeof(bf16_t));                       // d_idx_k_chunk_
    add(M * max_blocks, sizeof(float));                       // d_idx_scores_
    add(M * cfg.indexer_block_topk(), sizeof(int32_t));       // d_sel_blocks_
    add(static_cast<size_t>(kMaxMultiVerifyRows) * bt_stride_, sizeof(int32_t));     // d_bt_multi_
    add(static_cast<size_t>(kMaxMultiVerifyRows) * cfg.num_attention_heads * 16 * cfg.head_dim, sizeof(float)); // d_qsa_part_o_
    add(static_cast<size_t>(kMaxMultiVerifyRows) * cfg.num_attention_heads * 16 * 2, sizeof(float));            // d_qsa_part_ml_

    add(M * cfg.num_experts, sizeof(float));                  // d_router_logits_
    add(M * cfg.num_experts_per_tok, sizeof(int32_t));        // d_topk_ids_
    add(M * cfg.num_experts_per_tok, sizeof(float));          // d_topk_w_
    add(M * cfg.num_experts_per_tok * cfg.moe_intermediate_size, sizeof(bf16_t)); // d_moe_inter_
    add(M * cfg.num_experts_per_tok * H, sizeof(bf16_t));     // d_moe_down_
    add(M * cfg.num_experts_per_tok, sizeof(int32_t));        // d_moe_sorted_
    add(static_cast<size_t>(cfg.num_experts + 1), sizeof(int32_t)); // d_moe_offsets_
    add(max_moe_tiles * 3, sizeof(int32_t));                  // d_moe_tiles_
    add(4, sizeof(int32_t));                                  // d_moe_tile_cnt_
    add(M * 2 * cfg.shared_expert_intermediate_size, sizeof(bf16_t)); // d_sh_gate_up_
    add(M * cfg.shared_expert_intermediate_size, sizeof(bf16_t)); // d_sh_gate_
    add(M * cfg.shared_expert_intermediate_size, sizeof(bf16_t)); // d_sh_up_
    add(M * H, sizeof(bf16_t));                               // d_sh_out_
    add(M, sizeof(bf16_t));                                   // d_sh_scalar_

    add(static_cast<size_t>(kMaxMultiVerifyRows) * cfg.vocab_size, sizeof(float)); // d_logits_

    if (rcfg.enable_mtp && w_->mtp.present) {
        add(kMaxMultiWays * H, sizeof(bf16_t));
        add(kMaxMultiWays * HC, sizeof(bf16_t));
        add(kMaxMultiWays * H, sizeof(bf16_t));
        add(kMaxMultiWays * HC, sizeof(bf16_t));
        add(kMaxMultiWays * HC, sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * gdn_conv_elems, sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * gdn_ssm_elems, sizeof(float));
        add(static_cast<size_t>(cfg.ple_conv_state_len()) * HC, sizeof(bf16_t));
        // Zero-backbone-replay stashes (1-way MTP)
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(kMaxMtpDraft) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(kMaxMtpDraft) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(qsa_i) * 8ULL * cfg.indexer_head_dim, sizeof(bf16_t));
        // Multi-way batched MTP draft-only commit stashes (~8.3 MiB, ZERO GDN backup!)
        add(static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(kMaxMultiWays) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(kMaxMultiWays) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(qsa_i) * kMaxMultiWays * 4ULL * cfg.indexer_head_dim, sizeof(bf16_t));
        add(static_cast<size_t>(kMaxMultiWays) * HC, sizeof(bf16_t));
    }

    scratch_slab_ = metal_alloc_shared(total);
    if (!scratch_slab_) {
        if (err) *err = "failed to allocate Qwen4Runner scratch slab (" + std::to_string(total) + " B)";
        return false;
    }
    scratch_bytes_ = total;
    std::memset(scratch_slab_, 0, total);

    uint8_t* p = static_cast<uint8_t*>(scratch_slab_);
    d_tokens_ = bump_alloc<int32_t>(p, M);
    d_argmax_ = bump_alloc<int32_t>(p, kMaxMultiVerifyRows);
    d_argmax_pv_ = bump_alloc<float>(p, kMaxMultiVerifyRows * 64);
    d_argmax_pi_ = bump_alloc<int32_t>(p, kMaxMultiVerifyRows * 64);
    d_hyper_ = bump_alloc<bf16_t>(p, M * HC);
    d_normed_ = bump_alloc<bf16_t>(p, M * HC);
    d_hc_fused_ = bump_alloc<bf16_t>(p, M * (cfg.hc_lowrank + cfg.hc_count));
    d_mix_low_ = bump_alloc<bf16_t>(p, M * cfg.hc_lowrank);
    d_mix_up_ = bump_alloc<bf16_t>(p, M * HC);
    d_raw_inj_ = bump_alloc<bf16_t>(p, M * cfg.hc_count);
    d_inj_w_ = bump_alloc<float>(p, M * cfg.hc_count);
    d_mixed_ = bump_alloc<bf16_t>(p, M * H);
    d_branch_ = bump_alloc<bf16_t>(p, M * H);

    d_ple_emb_[0] = bump_alloc<bf16_t>(p, M * cfg.ple_embed_dim);
    d_ple_emb_[1] = bump_alloc<bf16_t>(p, M * cfg.ple_embed_dim);
    active_ple_slot_ = 0;
    ple_prefetch_slot_ = -1;
    d_ple_keys_ = bump_alloc<bf16_t>(p, M * HC);
    d_ple_vals_ = bump_alloc<bf16_t>(p, M * H);
    d_ple_gated_ = bump_alloc<bf16_t>(p, M * HC);
    d_ple_nconv_ = bump_alloc<bf16_t>(p, M * HC);

    d_proj_fused_ = bump_alloc<bf16_t>(p, M * fused_proj_cols);
    d_qkv_ = bump_alloc<bf16_t>(p, M * HC);
    d_conv_out_ = bump_alloc<bf16_t>(p, M * HC);
    d_z_or_q_ = bump_alloc<bf16_t>(p, M * (cfg.num_attention_heads * cfg.head_dim));
    d_y_or_gate_ = bump_alloc<bf16_t>(p, M * (cfg.num_attention_heads * cfg.head_dim));
    d_a_or_k_ = bump_alloc<bf16_t>(p, M * (cfg.num_key_value_heads * cfg.head_dim));
    d_b_or_v_ = bump_alloc<bf16_t>(p, M * (cfg.num_key_value_heads * cfg.head_dim));
    d_attn_out_ = bump_alloc<bf16_t>(p, M * (cfg.num_attention_heads * cfg.head_dim));
    d_g_ = bump_alloc<float>(p, M * cfg.linear_num_value_heads);
    d_beta_ = bump_alloc<float>(p, M * cfg.linear_num_value_heads);
    d_idx_qk_ = bump_alloc<bf16_t>(p, M * (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
    d_idx_q_ = bump_alloc<bf16_t>(p, M * cfg.indexer_n_heads * cfg.indexer_head_dim);
    d_idx_k_chunk_ = bump_alloc<bf16_t>(p, (M + 4) * cfg.indexer_head_dim);
    d_idx_scores_ = bump_alloc<float>(p, M * max_blocks);
    d_sel_blocks_ = bump_alloc<int32_t>(p, M * cfg.indexer_block_topk());
    d_bt_multi_ = bump_alloc<int32_t>(p, static_cast<size_t>(kMaxMultiVerifyRows) * bt_stride_);
    d_qsa_part_o_ = bump_alloc<float>(p, static_cast<size_t>(kMaxMultiVerifyRows) * cfg.num_attention_heads * 16 * cfg.head_dim);
    d_qsa_part_ml_ = bump_alloc<float>(p, static_cast<size_t>(kMaxMultiVerifyRows) * cfg.num_attention_heads * 16 * 2);

    d_router_logits_ = bump_alloc<float>(p, M * cfg.num_experts);
    d_topk_ids_ = bump_alloc<int32_t>(p, M * cfg.num_experts_per_tok);
    d_topk_w_ = bump_alloc<float>(p, M * cfg.num_experts_per_tok);
    d_moe_inter_ = bump_alloc<bf16_t>(p, M * cfg.num_experts_per_tok * cfg.moe_intermediate_size);
    d_moe_down_ = bump_alloc<bf16_t>(p, M * cfg.num_experts_per_tok * H);
    d_moe_sorted_ = bump_alloc<int32_t>(p, M * cfg.num_experts_per_tok);
    d_moe_offsets_ = bump_alloc<int32_t>(p, static_cast<size_t>(cfg.num_experts + 1));
    d_moe_tiles_ = bump_alloc<int32_t>(p, max_moe_tiles * 3);
    d_moe_tile_cnt_ = bump_alloc<int32_t>(p, 4);
    d_sh_gate_up_ = bump_alloc<bf16_t>(p, M * 2 * cfg.shared_expert_intermediate_size);
    d_sh_gate_ = bump_alloc<bf16_t>(p, M * cfg.shared_expert_intermediate_size);
    d_sh_up_ = bump_alloc<bf16_t>(p, M * cfg.shared_expert_intermediate_size);
    d_sh_out_ = bump_alloc<bf16_t>(p, M * H);
    d_sh_scalar_ = bump_alloc<bf16_t>(p, M);

    d_logits_ = bump_alloc<float>(p, static_cast<size_t>(kMaxMultiVerifyRows) * cfg.vocab_size);

    if (rcfg.enable_mtp && w_->mtp.present) {
        d_mtp_emb_ = bump_alloc<bf16_t>(p, kMaxMultiWays * H);
        d_mtp_hid_norm_ = bump_alloc<bf16_t>(p, kMaxMultiWays * HC);
        d_mtp_proj_e_ = bump_alloc<bf16_t>(p, kMaxMultiWays * H);
        d_mtp_proj_h_ = bump_alloc<bf16_t>(p, kMaxMultiWays * HC);
        d_mtp_hyper_ = bump_alloc<bf16_t>(p, kMaxMultiWays * HC);
        d_mtp_backup_gdn_conv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * gdn_conv_elems);
        d_mtp_backup_gdn_ssm_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * gdn_ssm_elems);
        d_mtp_backup_ple_conv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(cfg.ple_conv_state_len()) * HC);
        d_mtp_stash_gdn_qkv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim());
        d_mtp_stash_gdn_conv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim());
        d_mtp_stash_gdn_g_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads);
        d_mtp_stash_gdn_beta_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads);
        d_mtp_stash_ple_gated_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMtpDraft) * HC);
        d_mtp_stash_ple_nconv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMtpDraft) * HC);
        d_mtp_stash_qsa_ik_ = bump_alloc<bf16_t>(p, static_cast<size_t>(qsa_i) * 8ULL * cfg.indexer_head_dim);
        d_multi_mtp_gdn_qkv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.gdn_conv_dim());
        d_multi_mtp_gdn_conv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.gdn_conv_dim());
        d_multi_mtp_gdn_g_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.linear_num_value_heads);
        d_multi_mtp_gdn_beta_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMultiWays * cfg.linear_num_value_heads);
        d_multi_mtp_ple_gated_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMultiWays) * HC);
        d_multi_mtp_ple_nconv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMultiWays) * HC);
        d_multi_mtp_qsa_tail_ = bump_alloc<bf16_t>(p, static_cast<size_t>(qsa_i) * kMaxMultiWays * 4ULL * cfg.indexer_head_dim);
        d_multi_mtp_hyper_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMultiWays) * HC);
    }

    return true;
}

void Qwen4Runner::compute_ple_ngram_ids(const int64_t* prev_hist, const int32_t* tokens, int T,
                                        int64_t* out_ids, int64_t* out_new_hist) const {
    const auto& cfg = w_->cfg;
    const auto& ple = w_->ple;
    const int ctx_len = cfg.ngram_size - 1;  // 2
    const int L = ctx_len + T;
    const int64_t eos = cfg.eos_token_id;
    const int h_per_ng = cfg.heads_per_ngram;  // 8
    const int n_heads = cfg.ple_ngram_heads(); // 16

    std::vector<int64_t> hist(L);
    for (int i = 0; i < ctx_len; ++i) hist[i] = prev_hist[i];
    for (int i = 0; i < T; ++i) hist[ctx_len + i] = tokens[i];

    if (out_new_hist) {
        for (int i = 0; i < ctx_len; ++i) out_new_hist[i] = hist[L - ctx_len + i];
    }

    // Track segment_start = (last eos strictly before i) + 1
    std::vector<int> seg_start(L, 0);
    int last_eos = -1;
    for (int i = 0; i < L; ++i) {
        seg_start[i] = last_eos + 1;
        if (hist[i] == eos) last_eos = i;
    }

    auto shifted = [&](int pos, int shift) -> int64_t {
        if (shift == 0) return hist[pos];
        const int pos_in_seg = pos - seg_start[pos];
        if (pos_in_seg >= shift && pos - shift >= 0) return hist[pos - shift];
        return eos;
    };

    for (int t = 0; t < T; ++t) {
        const int pos = ctx_len + t;
        int64_t* dst = out_ids + static_cast<size_t>(t) * n_heads;
        for (int ng = 2; ng <= cfg.ngram_size; ++ng) {
            const int start = (ng - 2) * h_per_ng;
            int64_t mixed = shifted(pos, 0) * ple.layer_multipliers[0];
            for (int k = 1; k < ng; ++k) {
                mixed ^= (shifted(pos, k) * ple.layer_multipliers[k]);
            }
            for (int j = 0; j < h_per_ng; ++j) {
                const int h = start + j;
                dst[h] = (mixed % ple.ngram_heads_vocab_sizes[h]) + ple.ngram_heads_offsets[h];
            }
        }
    }
}

void Qwen4Runner::run_hc_block(const HyperConnectionWeights& hc,
                               bf16_t* hyper_io,
                               const bf16_t* pending_branch,
                               const float* pending_inj_w,
                               bool has_pending_write,
                               bf16_t* mixed_out,
                               float* next_inj_w_out,
                               bool has_inject,
                               int M) {
    ScopedMetalProfTag ptag("hc_block");
    const auto& cfg = w_->cfg;
    op_hc_write_and_norm(hyper_io, d_normed_, pending_branch, pending_inj_w,
                         hc.hc_norm_scale, M, cfg.hc_count, cfg.hidden_size,
                         has_pending_write, cfg.rms_norm_eps);
    if (has_inject && hc.down_and_inject.valid()) {
        op_linear(d_hc_fused_, nullptr, d_normed_, hc.down_and_inject, M, false);
        op_hc_silu_inject_fused(d_mix_low_, next_inj_w_out, d_hc_fused_, M, cfg.hc_lowrank, cfg.hc_count);
    } else {
        op_linear(d_mix_low_, nullptr, d_normed_, hc.mix_down, M, false);
        if (has_inject) {
            op_linear(d_raw_inj_, nullptr, d_normed_, hc.block_inject, M, false);
        }
        op_hc_silu_inject(d_mix_low_, next_inj_w_out, d_raw_inj_, M,
                          cfg.hc_lowrank, cfg.hc_count, has_inject);
    }
    op_linear(d_mix_up_, nullptr, d_mix_low_, hc.mix_up, M, false);
    op_hc_mix_streams(mixed_out, d_normed_, d_mix_up_, M, cfg.hc_count, cfg.hidden_size);
}

void Qwen4Runner::run_moe_block(const MoeWeights& moe, const bf16_t* x_in, bf16_t* y_out, int M) {
    const auto& cfg = w_->cfg;
    {
        ScopedMetalProfTag ptag("moe_router_shared");
        op_linear(nullptr, d_router_logits_, x_in, moe.gate, M, true);
        if (moe.shared_gate_up.valid()) {
            op_linear(d_sh_gate_up_, nullptr, x_in, moe.shared_gate_up, M, false);
        } else {
            op_linear(d_sh_gate_, nullptr, x_in, moe.shared_gate_proj, M, false);
            op_linear(d_sh_up_, nullptr, x_in, moe.shared_up_proj, M, false);
        }
        op_linear(d_sh_scalar_, nullptr, x_in, moe.shared_expert_gate, M, false);

        op_moe_router_topk(d_topk_ids_, d_topk_w_, d_router_logits_, M,
                           cfg.num_experts, cfg.num_experts_per_tok, cfg.norm_topk_prob);
        if (moe.shared_gate_up.valid()) {
            op_swiglu_fused(d_sh_gate_, d_sh_gate_up_, M, cfg.shared_expert_intermediate_size);
        } else {
            op_swiglu(d_sh_gate_, d_sh_gate_, d_sh_up_, M * cfg.shared_expert_intermediate_size);
        }
        op_linear(d_sh_out_, nullptr, d_sh_gate_, moe.shared_down_proj, M, false);
    }

    {
        ScopedMetalProfTag ptag("moe_routed");
        if (M >= 2) {
            op_moe_prefill_grouped(y_out, d_moe_inter_, d_moe_down_,
                                   d_moe_sorted_, d_moe_offsets_, d_moe_tiles_, d_moe_tile_cnt_,
                                   x_in, d_topk_ids_, d_topk_w_,
                                   moe.switch_gate, moe.switch_up, moe.switch_down,
                                   d_sh_out_, d_sh_scalar_,
                                   M, cfg.num_experts, cfg.num_experts_per_tok);
        } else {
            op_moe_gate_up_swiglu(d_moe_inter_, x_in, d_topk_ids_, moe.switch_gate, moe.switch_up,
                                  M, cfg.num_experts_per_tok);
            op_moe_down_combine(y_out, d_moe_inter_, d_topk_ids_, d_topk_w_, moe.switch_down,
                                d_sh_out_, d_sh_scalar_, M, cfg.num_experts_per_tok);
        }
    }
}

bool Qwen4Runner::forward_chunk_single(Qwen4StreamState& state,
                                       const int32_t* tokens,
                                       int T,
                                       bool compute_logits,
                                       int logits_rows,
                                       bool capture_last_hidden,
                                       std::string* err,
                                       bool mtp_stash) {
    const auto& cfg = w_->cfg;
    if (state.seq_len + T > state.max_seq_len) {
        if (err) *err = "sequence length exceeds stream max_seq_len";
        return false;
    }
    if (state.is_paged()) {
        if (!state.ensure_pages_for(state.seq_len + T, err)) return false;
    }

    const bool do_time = timing_enabled();
    const double t0 = do_time ? runner_now_ms() : 0.0;
    // 0. Prepare PLE embeddings on CPU BEFORE GPU encoding (zero mid-step GPU sync!).
    //    If async double-buffered prefetch already loaded this exact chunk in parallel with
    //    the previous GPU chunk, consume it immediately with ~0 ms stall!
    if (w_->ple.present) {
        const bool prefetch_match =
            (ple_prefetch_slot_ >= 0) &&
            (ple_prefetch_hist_in_[0] == state.ple_token_history[0]) &&
            (ple_prefetch_hist_in_[1] == state.ple_token_history[1]) &&
            (static_cast<int>(ple_prefetch_tokens_.size()) == T) &&
            (std::memcmp(ple_prefetch_tokens_.data(), tokens, static_cast<size_t>(T) * sizeof(int32_t)) == 0);
        if (prefetch_match) {
            wait_ple_prefetch();
            active_ple_slot_ = ple_prefetch_slot_;
            ple_prefetch_slot_ = -1;
            state.ple_token_history[0] = ple_prefetch_hist_out_[0];
            state.ple_token_history[1] = ple_prefetch_hist_out_[1];
            HloCounters::get().async_ple_prefetch_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Preserve any unrelated in-flight prefetch by writing to the OTHER slot!
            if (ple_prefetch_slot_ >= 0) {
                active_ple_slot_ = 1 - ple_prefetch_slot_;
            } else {
                active_ple_slot_ = 0;
            }
            std::vector<int64_t> ngram_ids(static_cast<size_t>(T) * cfg.ple_ngram_heads());
            compute_ple_ngram_ids(state.ple_token_history, tokens, T, ngram_ids.data(), state.ple_token_history);
            w_->gather_ple_embeddings_cpu(ngram_ids.data(), T, d_ple_emb_[active_ple_slot_]);
        }
    }
    const double t1 = do_time ? runner_now_ms() : 0.0;

    std::memcpy(d_tokens_, tokens, static_cast<size_t>(T) * sizeof(int32_t));

    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("embed_gather");
        op_embed_gather(d_hyper_, d_tokens_, w_->embed_tokens, T, cfg.hc_count);
    }

    auto tap_if = [&](const std::string& name, const bf16_t* ptr, size_t elems) {
        if (!layer_tap_) return;
        metal_end_step_batch();
        (void)metal_sync(nullptr);
        layer_tap_(name, ptr, elems);
        metal_begin_step_batch();
    };
    tap_if("embed", d_hyper_, static_cast<size_t>(T) * cfg.hc_hidden_size());

    bool has_pending_write = false;
    const int pos0 = state.seq_len;
    const int stash_k = (mtp_stash && T > 1 && T - 1 <= kMaxMtpDraft && d_mtp_stash_gdn_qkv_) ? (T - 1) : 0;

    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w_->layers[li];

        // Layer 1 PLE injection (requires completed residual before reading hidden_states)
        if (lw.has_ple && w_->ple.present) {
            ScopedMetalProfTag ptag("ple_gpu");
            if (has_pending_write) {
                op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, T, cfg.hc_count, cfg.hidden_size);
                has_pending_write = false;
            }
            op_linear(d_ple_keys_, nullptr, d_ple_emb_[active_ple_slot_], w_->ple.key_proj, T, false);
            op_linear(d_ple_vals_, nullptr, d_ple_emb_[active_ple_slot_], w_->ple.value_proj, T, false);
            op_ple_gate_norm(d_ple_gated_, d_ple_nconv_, d_ple_keys_, d_ple_vals_, d_hyper_,
                             w_->ple.norm_key_scale, w_->ple.norm_query_scale, w_->ple.norm_conv_scale,
                             T, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
            if (stash_k > 0) {
                const size_t bytes = static_cast<size_t>(stash_k) * cfg.hc_hidden_size() * sizeof(bf16_t);
                (void)metal_copy_d2d_async(d_mtp_stash_ple_gated_, d_ple_gated_, bytes);
                (void)metal_copy_d2d_async(d_mtp_stash_ple_nconv_, d_ple_nconv_, bytes);
            }
            op_ple_dilated_conv_add(d_hyper_, state.ple_conv_state, d_ple_gated_, d_ple_nconv_,
                                    w_->ple.conv1d_w, T, cfg.hc_hidden_size(),
                                    cfg.ple_conv_kernel_size, cfg.ngram_size);
            tap_if("layer1_post_ple", d_hyper_, static_cast<size_t>(T) * cfg.hc_hidden_size());
        }

        // Attention Hyper-Connection (fuses previous layer's MLP residual writeback!)
        run_hc_block(lw.attn_hc, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                     d_mixed_, d_inj_w_, true, T);

        if (lw.is_linear) {
            const int g_idx = layer_to_linear_[li];
            const bf16_t* qkv_ptr = d_qkv_;
            const bf16_t* z_ptr = d_z_or_q_;
            const bf16_t* a_ptr = d_a_or_k_;
            const bf16_t* b_ptr = d_b_or_v_;
            int gdn_fused_stride = 0;
            {
                ScopedMetalProfTag ptag("gdn_in_proj");
                if (lw.gdn.in_proj_all.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.gdn.in_proj_all, T, false);
                    const int fused_cols = cfg.gdn_conv_dim() + cfg.gdn_value_dim() + 2 * cfg.linear_num_value_heads;
                    if (T == 1 || (HloConfig::get().use_p5_elem_fusions && stash_k == 0)) {
                        // Zero-copy strided slice! [T, 12352] = [qkv(8192), z(4096), a(32), b(32)]
                        qkv_ptr = d_proj_fused_;
                        z_ptr = d_proj_fused_ + cfg.gdn_conv_dim();
                        a_ptr = z_ptr + cfg.gdn_value_dim();
                        b_ptr = a_ptr + cfg.linear_num_value_heads;
                        gdn_fused_stride = (T > 1) ? fused_cols : 0;
                    } else {
                        op_split4_rows(d_qkv_, d_z_or_q_, d_a_or_k_, d_b_or_v_, d_proj_fused_, T,
                                       cfg.gdn_conv_dim(), cfg.gdn_value_dim(),
                                       cfg.linear_num_value_heads, cfg.linear_num_value_heads);
                    }
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.gdn.in_proj_qkv, T, false);
                    op_linear(d_z_or_q_, nullptr, d_mixed_, lw.gdn.in_proj_z, T, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.gdn.in_proj_a, T, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.gdn.in_proj_b, T, false);
                }
            }

            if (stash_k > 0) {
                const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                    qkv_ptr, static_cast<size_t>(stash_k) * cdim * sizeof(bf16_t));
            }
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                op_gdn_conv_silu(d_conv_out_, state.gdn_conv_state[g_idx], qkv_ptr,
                                 lw.gdn.conv1d_w, T, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim,
                                 gdn_fused_stride);
                op_gdn_qk_norm_gates(d_conv_out_, d_g_, d_beta_, a_ptr, b_ptr,
                                     lw.gdn.A_log, lw.gdn.dt_bias, T,
                                     cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     gdn_fused_stride);
            }
            if (stash_k > 0) {
                const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
                const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                    d_conv_out_, static_cast<size_t>(stash_k) * cdim * sizeof(bf16_t));
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                    d_g_, static_cast<size_t>(stash_k) * hv * sizeof(float));
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                    d_beta_, static_cast<size_t>(stash_k) * hv * sizeof(float));
            }
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                op_gdn_recurrence(d_y_or_gate_, state.gdn_ssm_state[g_idx], d_conv_out_, d_g_, d_beta_,
                                  T, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                  cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_norm_out");
                op_gdn_gated_rmsnorm(d_y_or_gate_, z_ptr, lw.gdn.norm_w, T,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     cfg.output_gate_sigmoid, cfg.rms_norm_eps, gdn_fused_stride);
                op_linear(d_branch_, nullptr, d_y_or_gate_, lw.gdn.out_proj, T, false);
            }
        } else {
            const int q_idx = layer_to_qsa_[li];
            const bf16_t* qp_ptr = d_qkv_;
            const bf16_t* kp_ptr = d_a_or_k_;
            const bf16_t* vp_ptr = d_b_or_v_;
            const bf16_t* ip_ptr = d_idx_qk_;
            const int q_cols = 2 * cfg.num_attention_heads * cfg.head_dim;
            const int kv_cols = cfg.num_key_value_heads * cfg.head_dim;
            const int idx_cols = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim;
            int qsa_fused_stride = 0;
            {
                ScopedMetalProfTag ptag("qsa_qkv_proj");
                if (lw.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, T, false);
                    const int fused_cols = q_cols + kv_cols + kv_cols + idx_cols;
                    if (T == 1 || HloConfig::get().use_p5_elem_fusions) {
                        qp_ptr = d_proj_fused_;
                        kp_ptr = qp_ptr + q_cols;
                        vp_ptr = kp_ptr + kv_cols;
                        ip_ptr = vp_ptr + kv_cols;
                        qsa_fused_stride = (T > 1) ? fused_cols : 0;
                    } else {
                        op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, T,
                                       q_cols, kv_cols, kv_cols, idx_cols);
                    }
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, T, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, T, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, T, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, T, false);
                }
            }

            const int new_kv_len = pos0 + T;
            const int complete_blocks = new_kv_len / cfg.indexer_compress_ratio;
            const bool has_sparse = (complete_blocks > cfg.indexer_block_topk());

            if (state.is_paged()) {
                auto* pool = state.kv_pool;
                const size_t kv_pool_bytes = pool->kv_layer_bytes();
                const size_t pk_pool_bytes = pool->pk_layer_bytes();
                const bool kv_q8 = pool->is_q8();
                const int n_bt = static_cast<int>(state.pages.size());

                {
                    ScopedMetalProfTag ptag("qsa_prep_pool");
                    op_qsa_qkv_prep_paged(d_z_or_q_, d_y_or_gate_,
                                          pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                          d_idx_q_, d_idx_k_chunk_,
                                          state.qsa_idx_tail[q_idx], state.d_block_table, n_bt,
                                          qp_ptr, kp_ptr, vp_ptr, ip_ptr,
                                          lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                                          T, pos0, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                          cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                          cfg.rope_theta, cfg.rms_norm_eps, kv_q8, qsa_fused_stride);
                    if (stash_k > 0) {
                        const int ik_rows = (pos0 & 3) + stash_k;
                        (void)metal_copy_d2d_async(
                            d_mtp_stash_qsa_ik_ + static_cast<size_t>(q_idx) * 8ULL * cfg.indexer_head_dim,
                            d_idx_k_chunk_,
                            static_cast<size_t>(ik_rows) * cfg.indexer_head_dim * sizeof(bf16_t));
                    }

                    // Always pool completed 4-token blocks & update the 4-token raw indexer tail!
                    op_qsa_pool_index_keys_paged(pool->pk_layers[q_idx], pk_pool_bytes,
                                                 state.qsa_idx_tail[q_idx], d_idx_k_chunk_,
                                                 state.d_block_table, n_bt,
                                                 lw.qsa.index_k_norm, pos0, T,
                                                 cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                                 cfg.rope_theta, cfg.rms_norm_eps);
                    state.qsa_pooled_blocks[q_idx] = complete_blocks;
                }

                if (has_sparse) {
                    ScopedMetalProfTag ptag("qsa_indexer");
                    op_qsa_indexer_select_paged(d_sel_blocks_, d_idx_scores_, d_idx_q_,
                                                pool->pk_layers[q_idx], pk_pool_bytes,
                                                state.d_block_table, n_bt,
                                                T, pos0, complete_blocks,
                                                cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                }

                {
                    ScopedMetalProfTag ptag("qsa_attn");
                    if (T == 1) {
                        op_qsa_decode_attn_paged(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                                                 pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                                 state.d_block_table, n_bt,
                                                 d_sel_blocks_, new_kv_len,
                                                 cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                                 cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
                    } else {
                        op_qsa_prefill_attn_paged(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                                                  pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                                  state.d_block_table, n_bt,
                                                  d_sel_blocks_, T, pos0,
                                                  cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk(), has_sparse, kv_q8);
                    }
                }
            } else {
                op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                                state.qsa_k_cache[q_idx], state.qsa_v_cache[q_idx],
                                d_idx_q_, state.qsa_idx_k_cache[q_idx],
                                qp_ptr, kp_ptr, vp_ptr, ip_ptr,
                                lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                                T, pos0, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                cfg.rope_theta, cfg.rms_norm_eps, qsa_fused_stride);

                if (has_sparse) {
                    const int start_blk = state.qsa_pooled_blocks[q_idx];
                    if (start_blk < complete_blocks) {
                        op_qsa_pool_index_keys(state.qsa_pooled_k[q_idx], state.qsa_idx_k_cache[q_idx],
                                               lw.qsa.index_k_norm, start_blk, complete_blocks - start_blk,
                                               cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                               cfg.rope_theta, cfg.rms_norm_eps);
                        state.qsa_pooled_blocks[q_idx] = complete_blocks;
                    }
                    op_qsa_indexer_select(d_sel_blocks_, d_idx_scores_, d_idx_q_,
                                          state.qsa_pooled_k[q_idx], T, pos0, complete_blocks,
                                          cfg.indexer_n_heads, cfg.indexer_head_dim,
                                          cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                }

                if (T == 1) {
                    op_qsa_decode_attn(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                                       state.qsa_k_cache[q_idx], state.qsa_v_cache[q_idx],
                                       d_sel_blocks_, new_kv_len,
                                       cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                       cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                } else {
                    op_qsa_prefill_attn(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                                        state.qsa_k_cache[q_idx], state.qsa_v_cache[q_idx],
                                        d_sel_blocks_, T, pos0,
                                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                        cfg.indexer_compress_ratio, cfg.indexer_block_topk(), has_sparse);
                }
            }
            {
                ScopedMetalProfTag ptag("qsa_o_proj");
                op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, T, false);
            }
        }

        // MLP Hyper-Connection (fuses attention residual writeback!)
        run_hc_block(lw.mlp_hc, d_hyper_, d_branch_, d_inj_w_, true,
                     d_mixed_, d_inj_w_, true, T);

        run_moe_block(lw.moe, d_mixed_, d_branch_, T);
        has_pending_write = true;

        if (layer_tap_ && (li == 0 || li == 1 || li == 3 || li == cfg.num_hidden_layers - 1)) {
            op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, T, cfg.hc_count, cfg.hidden_size);
            has_pending_write = false;
            tap_if("layer" + std::to_string(li), d_hyper_, static_cast<size_t>(T) * cfg.hc_hidden_size());
        }
    }

    // Final hyper_connection_mixer (fuses last layer's MLP residual writeback!)
    run_hc_block(w_->final_mixer, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                 d_mixed_, nullptr, false, T);

    if (capture_last_hidden && state.last_backbone_hidden) {
        const bf16_t* src_last = d_hyper_ + static_cast<size_t>(T - 1) * cfg.hc_hidden_size();
        (void)metal_copy_d2d_async(state.last_backbone_hidden, src_last,
                                   static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(bf16_t), err);
    }

    tap_if("final_mixed", d_mixed_, static_cast<size_t>(T) * cfg.hidden_size);

    if (compute_logits) {
        ScopedMetalProfTag ptag("lm_head_argmax");
        const int rows = std::clamp(logits_rows, 1, std::min(T, kMaxMultiWays));
        const bf16_t* logits_in = d_mixed_ + static_cast<size_t>(T - rows) * cfg.hidden_size;
        op_linear(nullptr, d_logits_, logits_in, w_->lm_head, rows, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, rows, cfg.vocab_size);
    }

    metal_end_step_batch();
    const double t2 = do_time ? runner_now_ms() : 0.0;
    if (do_time) {
        std::fprintf(stderr, "[TIMING chunk T=%d pos=%d] ple=%.2f ms enc+commit=%.2f ms\n",
                     T, pos0, t1 - t0, t2 - t1);
    }
    state.seq_len += T;
    return true;
}

bool Qwen4Runner::prefill(Qwen4StreamState& state,
                          const int32_t* tokens,
                          int num_tokens,
                          bool compute_logits,
                          int32_t* out_next_token,
                          std::vector<float>* out_last_logits,
                          std::string* err,
                          const SamplingParams* sp,
                          const int32_t* lookahead_tokens,
                          int lookahead_T) {
    if (!w_ || !tokens || num_tokens <= 0) {
        if (err) *err = "invalid prefill arguments";
        return false;
    }
    const int chunk_max = std::max(1, rcfg_.max_prefill_chunk);
    int offset = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(chunk_max, num_tokens - offset);
        const bool is_last = (offset + chunk == num_tokens);
        if (!forward_chunk_single(state, tokens + offset, chunk,
                                  compute_logits && is_last, 1, is_last, err)) {
            return false;
        }
        // Overlap next chunk's CPU+NVMe PLE gather WHILE GPU runs the current chunk!
        if (!is_last) {
            const int next_chunk = std::min(chunk_max, num_tokens - (offset + chunk));
            prefetch_ple_async(state.ple_token_history, tokens + offset + chunk, next_chunk);
        } else if (lookahead_tokens && lookahead_T > 0) {
            prefetch_ple_async(state.ple_token_history, lookahead_tokens, std::min(chunk_max, lookahead_T));
        }
        if (!metal_sync(err)) return false;
        offset += chunk;
    }
    if (compute_logits) {
        if (out_next_token) {
            if (sp && sp->needs_host_sampling()) {
                *out_next_token = sample_logits_host(
                    d_logits_, w_->cfg.vocab_size, *sp,
                    static_cast<uint64_t>(state.seq_len) + 0x9E3779B97F4A7C15ULL, nullptr);
            } else {
                *out_next_token = d_argmax_[0];
            }
        }
        if (out_last_logits) {
            out_last_logits->resize(w_->cfg.vocab_size);
            std::memcpy(out_last_logits->data(), d_logits_, static_cast<size_t>(w_->cfg.vocab_size) * sizeof(float));
        }
    }
    return true;
}

bool Qwen4Runner::decode_step(Qwen4StreamState& state,
                              int32_t token_id,
                              const SamplingParams& sp,
                              int32_t* out_next_token,
                              std::vector<float>* out_logits,
                              std::string* err,
                              const std::unordered_map<int32_t, int>* token_counts) {
    if (!w_) {
        if (err) *err = "runner not initialized";
        return false;
    }
    const bool do_time = timing_enabled();
    const double t0 = do_time ? runner_now_ms() : 0.0;
    if (!forward_chunk_single(state, &token_id, 1, true, 1, true, err)) return false;
    const double t1 = do_time ? runner_now_ms() : 0.0;
    if (!metal_sync(err)) return false;
    const double t2 = do_time ? runner_now_ms() : 0.0;
    if (do_time) {
        std::fprintf(stderr, "[TIMING decode pos=%d] fwd=%.2f ms sync=%.2f ms total=%.2f ms\n",
                     state.seq_len, t1 - t0, t2 - t1, t2 - t0);
    }

    if (out_logits) {
        out_logits->resize(w_->cfg.vocab_size);
        std::memcpy(out_logits->data(), d_logits_, static_cast<size_t>(w_->cfg.vocab_size) * sizeof(float));
    }
    if (out_next_token) {
        if (sp.needs_host_sampling()) {
            *out_next_token = sample_logits_host(d_logits_, w_->cfg.vocab_size, sp,
                                                 static_cast<uint64_t>(state.seq_len), token_counts);
        } else {
            *out_next_token = d_argmax_[0];
        }
    }
    return true;
}

bool Qwen4Runner::decode_step_multi(PlainDecodeItem* items, int num_streams, std::string* err) {
    if (!w_ || !items || num_streams <= 0 || num_streams > kMaxMultiWays) {
        if (err) *err = "invalid decode_step_multi arguments";
        return false;
    }
    if (num_streams == 1) {
        return decode_step(*items[0].state, items[0].token_id, items[0].sp,
                           items[0].out_next_token, items[0].out_logits, err, items[0].token_counts);
    }

    const auto& cfg = w_->cfg;
    const int W = num_streams;
    bool all_paged = true;
    Qwen4KvPool* shared_pool = nullptr;
    int pos_arr[8] = {0};
    int kv_len_arr[8] = {0};
    int use_sparse_arr[8] = {0};
    for (int s = 0; s < W; ++s) {
        if (!items[s].state || items[s].state->seq_len + 1 > items[s].state->max_seq_len) {
            if (err) *err = "multi-way stream state overflow";
            return false;
        }
        if (items[s].state->is_paged()) {
            if (!items[s].state->ensure_pages_for(items[s].state->seq_len + 1, err)) return false;
            if (!shared_pool) shared_pool = items[s].state->kv_pool;
            else if (shared_pool != items[s].state->kv_pool) all_paged = false;
        } else {
            all_paged = false;
        }
        pos_arr[s] = items[s].state->seq_len;
        kv_len_arr[s] = pos_arr[s] + 1;
        use_sparse_arr[s] = ((kv_len_arr[s] / cfg.indexer_compress_ratio) > cfg.indexer_block_topk()) ? 1 : 0;
        d_tokens_[s] = items[s].token_id;
    }
    if (all_paged && shared_pool) {
        for (int s = 0; s < W; ++s) {
            const auto& pgs = items[s].state->pages;
            if (static_cast<int>(pgs.size()) > bt_stride_) {
                if (err) *err = "multi-way block_table exceeds runner bt_stride";
                return false;
            }
            std::memcpy(d_bt_multi_ + static_cast<size_t>(s) * bt_stride_,
                        pgs.data(), pgs.size() * sizeof(int32_t));
        }
    }

    // 0. Gather PLE embeddings for all W streams on CPU (only W * 16 rows!)
    //    Write into the slot NOT occupied by any pending prefill prefetch!
    const int dec_ple_slot = (ple_prefetch_slot_ >= 0) ? (1 - ple_prefetch_slot_) : 0;
    if (w_->ple.present) {
        std::vector<int64_t> ngram_ids(static_cast<size_t>(W) * cfg.ple_ngram_heads());
        for (int s = 0; s < W; ++s) {
            compute_ple_ngram_ids(items[s].state->ple_token_history, &items[s].token_id, 1,
                                  ngram_ids.data() + static_cast<size_t>(s) * cfg.ple_ngram_heads(),
                                  items[s].state->ple_token_history);
        }
        w_->gather_ple_embeddings_cpu(ngram_ids.data(), W, d_ple_emb_[dec_ple_slot]);
    }

    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("embed_gather");
        op_embed_gather(d_hyper_, d_tokens_, w_->embed_tokens, W, cfg.hc_count);
    }

    bool has_pending_write = false;
    const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads * cfg.head_dim);
    const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads * cfg.head_dim);
    const size_t IDX_QK = static_cast<size_t>((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
    const size_t IDX_Q = static_cast<size_t>(cfg.indexer_n_heads * cfg.indexer_head_dim);

    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w_->layers[li];

        if (lw.has_ple && w_->ple.present) {
            ScopedMetalProfTag ptag("ple_gpu");
            if (has_pending_write) {
                op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, W, cfg.hc_count, cfg.hidden_size);
                has_pending_write = false;
            }
            op_linear(d_ple_keys_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.key_proj, W, false);
            op_linear(d_ple_vals_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.value_proj, W, false);
            op_ple_gate_norm(d_ple_gated_, d_ple_nconv_, d_ple_keys_, d_ple_vals_, d_hyper_,
                             w_->ple.norm_key_scale, w_->ple.norm_query_scale, w_->ple.norm_conv_scale,
                             W, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
            bf16_t* ple_states[8] = {nullptr};
            for (int s = 0; s < W; ++s) ple_states[s] = items[s].state->ple_conv_state;
            op_ple_dilated_conv_add_multi(d_hyper_, ple_states, W,
                                          d_ple_gated_, d_ple_nconv_,
                                          w_->ple.conv1d_w, cfg.hc_hidden_size(),
                                          cfg.ple_conv_kernel_size, cfg.ngram_size);
        }

        // Batched Attention Hyper-Connection across all W streams (1 shared weight sweep!)
        run_hc_block(lw.attn_hc, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                     d_mixed_, d_inj_w_, true, W);

        if (lw.is_linear) {
            const int g_idx = layer_to_linear_[li];
            {
                ScopedMetalProfTag ptag("gdn_in_proj");
                if (lw.gdn.in_proj_all.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.gdn.in_proj_all, W, false);
                    op_split4_rows(d_qkv_, d_z_or_q_, d_a_or_k_, d_b_or_v_, d_proj_fused_, W,
                                   cfg.gdn_conv_dim(), cfg.gdn_value_dim(),
                                   cfg.linear_num_value_heads, cfg.linear_num_value_heads);
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.gdn.in_proj_qkv, W, false);
                    op_linear(d_z_or_q_, nullptr, d_mixed_, lw.gdn.in_proj_z, W, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.gdn.in_proj_a, W, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.gdn.in_proj_b, W, false);
                }
            }

            bf16_t* gdn_convs[8] = {nullptr};
            float* gdn_ssms[8] = {nullptr};
            for (int s = 0; s < W; ++s) {
                gdn_convs[s] = items[s].state->gdn_conv_state[g_idx];
                gdn_ssms[s] = items[s].state->gdn_ssm_state[g_idx];
            }
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                op_gdn_conv_silu_multi(d_conv_out_, gdn_convs, W, d_qkv_, lw.gdn.conv1d_w,
                                       cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_qk_norm_gates(d_conv_out_, d_g_, d_beta_, d_a_or_k_, d_b_or_v_,
                                     lw.gdn.A_log, lw.gdn.dt_bias, W,
                                     cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                op_gdn_recurrence_multi(d_y_or_gate_, gdn_ssms, W, d_conv_out_, d_g_, d_beta_,
                                        cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                        cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_norm_out");
                op_gdn_gated_rmsnorm(d_y_or_gate_, d_z_or_q_, lw.gdn.norm_w, W,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     cfg.output_gate_sigmoid, cfg.rms_norm_eps);
                op_linear(d_branch_, nullptr, d_y_or_gate_, lw.gdn.out_proj, W, false);
            }
        } else {
            const int q_idx = layer_to_qsa_[li];
            {
                ScopedMetalProfTag ptag("qsa_qkv_proj");
                if (lw.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, W, false);
                    op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, W,
                                   2 * cfg.num_attention_heads * cfg.head_dim,
                                   cfg.num_key_value_heads * cfg.head_dim,
                                   cfg.num_key_value_heads * cfg.head_dim,
                                   (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, W, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, W, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, W, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, W, false);
                }
            }

            const size_t max_blocks = static_cast<size_t>(rcfg_.max_seq_len / cfg.indexer_compress_ratio + 1);
            if (all_paged && shared_pool) {
                const size_t kv_pool_bytes = shared_pool->kv_layer_bytes();
                const size_t pk_pool_bytes = shared_pool->pk_layer_bytes();
                const bool kv_q8 = shared_pool->is_q8();
                bf16_t* tails[8] = {nullptr};
                for (int s = 0; s < W; ++s) tails[s] = items[s].state->qsa_idx_tail[q_idx];

                {
                    ScopedMetalProfTag ptag("qsa_prep_pool");
                    op_qsa_qkv_prep_paged_multi(d_z_or_q_, d_y_or_gate_,
                                                shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                                shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                                d_idx_q_, d_bt_multi_, bt_stride_,
                                                d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_,
                                                lw.qsa.q_norm_scale, lw.qsa.k_norm_scale,
                                                lw.qsa.index_q_norm, lw.qsa.index_k_norm,
                                                tails, pos_arr, W,
                                                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                                cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
                }

                int complete_blocks_arr[8] = {0};
                for (int s = 0; s < W; ++s) {
                    const int cb = kv_len_arr[s] / cfg.indexer_compress_ratio;
                    complete_blocks_arr[s] = cb;
                    items[s].state->qsa_pooled_blocks[q_idx] = cb;
                }
                {
                    ScopedMetalProfTag ptag("qsa_indexer");
                    op_qsa_indexer_select_paged_multi(d_sel_blocks_, d_idx_scores_, static_cast<int>(max_blocks),
                                                      d_idx_q_, shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                                      d_bt_multi_, bt_stride_,
                                                      complete_blocks_arr, use_sparse_arr, W,
                                                      cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                      cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                }

                {
                    ScopedMetalProfTag ptag("qsa_attn");
                    op_qsa_decode_attn_paged_multi(d_attn_out_, d_qsa_part_o_, d_qsa_part_ml_,
                                                   d_z_or_q_, d_y_or_gate_,
                                                   shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                                   d_bt_multi_, bt_stride_, d_sel_blocks_,
                                                   kv_len_arr, use_sparse_arr, W,
                                                   cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                                   cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
                }
            } else {
                for (int s = 0; s < W; ++s) {
                    auto* st = items[s].state;
                    const int pos0 = st->seq_len;
                    op_qsa_qkv_prep(d_z_or_q_ + s * Q_DIM, d_y_or_gate_ + s * Q_DIM,
                                    st->qsa_k_cache[q_idx], st->qsa_v_cache[q_idx],
                                    d_idx_q_ + s * IDX_Q, st->qsa_idx_k_cache[q_idx],
                                    d_qkv_ + s * (2 * Q_DIM), d_a_or_k_ + s * KV_DIM,
                                    d_b_or_v_ + s * KV_DIM, d_idx_qk_ + s * IDX_QK,
                                    lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                                    1, pos0, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                    cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                    cfg.rope_theta, cfg.rms_norm_eps);

                    const int new_kv_len = pos0 + 1;
                    const int complete_blocks = new_kv_len / cfg.indexer_compress_ratio;
                    int32_t* sel_s = d_sel_blocks_ + static_cast<size_t>(s) * cfg.indexer_block_topk();
                    if (complete_blocks > cfg.indexer_block_topk()) {
                        const int start_blk = st->qsa_pooled_blocks[q_idx];
                        if (start_blk < complete_blocks) {
                            op_qsa_pool_index_keys(st->qsa_pooled_k[q_idx], st->qsa_idx_k_cache[q_idx],
                                                   lw.qsa.index_k_norm, start_blk, complete_blocks - start_blk,
                                                   cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                                   cfg.rope_theta, cfg.rms_norm_eps);
                            st->qsa_pooled_blocks[q_idx] = complete_blocks;
                        }
                        op_qsa_indexer_select(sel_s, d_idx_scores_ + static_cast<size_t>(s) * max_blocks,
                                              d_idx_q_ + s * IDX_Q, st->qsa_pooled_k[q_idx],
                                              1, pos0, complete_blocks,
                                              cfg.indexer_n_heads, cfg.indexer_head_dim,
                                              cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                    }
                    op_qsa_decode_attn(d_attn_out_ + s * Q_DIM, d_z_or_q_ + s * Q_DIM, d_y_or_gate_ + s * Q_DIM,
                                       st->qsa_k_cache[q_idx], st->qsa_v_cache[q_idx],
                                       sel_s, new_kv_len,
                                       cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                       cfg.indexer_compress_ratio, cfg.indexer_block_topk());
                }
            }
            {
                ScopedMetalProfTag ptag("qsa_o_proj");
                op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, W, false);
            }
        }

        // Batched MLP Hyper-Connection + MoE across all W streams
        run_hc_block(lw.mlp_hc, d_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, W);
        run_moe_block(lw.moe, d_mixed_, d_branch_, W);
        has_pending_write = true;
    }

    run_hc_block(w_->final_mixer, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                 d_mixed_, nullptr, false, W);
    {
        ScopedMetalProfTag ptag("lm_head_argmax");
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, W, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, W, cfg.vocab_size);
    }

    metal_end_step_batch();
    if (!metal_sync(err)) return false;

    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    for (int s = 0; s < W; ++s) {
        if (items[s].state->last_backbone_hidden) {
            std::memcpy(items[s].state->last_backbone_hidden,
                        d_hyper_ + static_cast<size_t>(s) * HC,
                        HC * sizeof(bf16_t));
        }
        items[s].state->seq_len += 1;
        const float* logits_s = d_logits_ + static_cast<size_t>(s) * cfg.vocab_size;
        if (items[s].out_logits) {
            items[s].out_logits->resize(cfg.vocab_size);
            std::memcpy(items[s].out_logits->data(), logits_s, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
        if (items[s].out_next_token) {
            if (items[s].sp.needs_host_sampling()) {
                *items[s].out_next_token = sample_logits_host(logits_s, cfg.vocab_size, items[s].sp,
                                                              static_cast<uint64_t>(items[s].state->seq_len),
                                                              items[s].token_counts);
            } else {
                *items[s].out_next_token = d_argmax_[s];
            }
        }
    }
    return true;
}

bool Qwen4Runner::mtp_decode_step(Qwen4StreamState& state,
                                  int32_t anchor_token,
                                  int draft_k,
                                  const SamplingParams& sp,
                                  std::vector<int32_t>& out_emitted_tokens,
                                  std::string* err) {
    out_emitted_tokens.clear();
    if (!w_ || !w_->mtp.present || !rcfg_.enable_mtp || !state.mtp_k_cache || draft_k <= 0) {
        int32_t tok = 0;
        if (!decode_step(state, anchor_token, sp, &tok, nullptr, err)) return false;
        out_emitted_tokens.push_back(tok);
        return true;
    }
    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const int K = std::clamp(draft_k, 1, 4);
    if (state.seq_len + K + 1 > state.max_seq_len ||
        state.mtp_seq_len + K + 1 > state.mtp_max_seq_len) {
        int32_t tok = 0;
        if (!decode_step(state, anchor_token, sp, &tok, nullptr, err)) return false;
        out_emitted_tokens.push_back(tok);
        return true;
    }

    // 1. Chain-draft K speculative tokens using mtp.layers.0 (zero backbone cost!).
    //    MTP step 0 takes (last_backbone_hidden, anchor_token) -> predicts draft[0].
    //    MTP step d takes (prev_mtp_hidden, draft[d-1]) -> predicts draft[d].
    std::vector<int32_t> drafts(K, 0);
    const int mtp_pos_saved = state.mtp_seq_len;
    const int mtp_pooled_saved = state.mtp_pooled_blocks;
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());

    // Copy initial backbone hidden into d_mtp_hyper_
    std::memcpy(d_mtp_hyper_, state.last_backbone_hidden, HC * sizeof(bf16_t));
    int32_t cur_tok = anchor_token;

    for (int d = 0; d < K; ++d) {
        d_tokens_[0] = cur_tok;
        metal_begin_step_batch();
        op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, 1, 1);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, 1, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, 1, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, 1, false);
        // fc_hidden applies [2048 -> 2048] independently to all 4 streams (M = hc_count = 4!)
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, cfg.hc_count, false);
        op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, 1, cfg.hc_count, cfg.hidden_size);

        // MTP layer 0 (QSA + MoE)
        const auto& lw = mtp.layer0;
        run_hc_block(lw.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, 1);

        const bf16_t* mqp = d_qkv_;
        const bf16_t* mkp = d_a_or_k_;
        const bf16_t* mvp = d_b_or_v_;
        const bf16_t* mip = d_idx_qk_;
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, 1, false);
            mqp = d_proj_fused_;
            mkp = mqp + 2 * cfg.num_attention_heads * cfg.head_dim;
            mvp = mkp + cfg.num_key_value_heads * cfg.head_dim;
            mip = mvp + cfg.num_key_value_heads * cfg.head_dim;
        } else {
            op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, 1, false);
            op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, 1, false);
            op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, 1, false);
            op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, 1, false);
        }

        const int mpos = state.mtp_seq_len;
        op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                        state.mtp_k_cache, state.mtp_v_cache,
                        d_idx_q_, state.mtp_idx_k_cache,
                        mqp, mkp, mvp, mip,
                        lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                        1, mpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                        cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.mtp_rope_theta, cfg.rms_norm_eps);
        const int new_mlen = mpos + 1;
        const int m_comp = new_mlen / cfg.indexer_compress_ratio;
        if (m_comp > cfg.indexer_block_topk()) {
            if (state.mtp_pooled_blocks < m_comp) {
                op_qsa_pool_index_keys(state.mtp_pooled_k, state.mtp_idx_k_cache,
                                       lw.qsa.index_k_norm, state.mtp_pooled_blocks,
                                       m_comp - state.mtp_pooled_blocks,
                                       cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                       cfg.mtp_rope_theta, cfg.rms_norm_eps);
                state.mtp_pooled_blocks = m_comp;
            }
            op_qsa_indexer_select(d_sel_blocks_, d_idx_scores_, d_idx_q_, state.mtp_pooled_k,
                                  1, mpos, m_comp, cfg.indexer_n_heads, cfg.indexer_head_dim,
                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk());
        }
        op_qsa_decode_attn(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                           state.mtp_k_cache, state.mtp_v_cache, d_sel_blocks_, new_mlen,
                           cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                           cfg.indexer_compress_ratio, cfg.indexer_block_topk());
        op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, 1, false);

        run_hc_block(lw.mlp_hc, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, 1);
        run_moe_block(lw.moe, d_mixed_, d_branch_, 1);
        run_hc_block(mtp.final_mixer, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, nullptr, false, 1);
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, 1, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, 1, cfg.vocab_size);
        metal_end_step_batch();
        if (!metal_sync(err)) return false;

        state.mtp_seq_len = new_mlen;
        drafts[d] = d_argmax_[0];
        cur_tok = drafts[d];
    }

    // 2. Snapshot recurrent states on GPU (parallel ~250 GB/s copy, ~0.25 ms!) BEFORE batched verify.
    const int base_seq_len = state.seq_len;
    const int64_t saved_ple_hist[2] = {state.ple_token_history[0], state.ple_token_history[1]};
    const int n_lin = cfg.num_linear_layers();
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    const size_t ple_conv_bytes = static_cast<size_t>(cfg.ple_conv_state_len()) * HC * sizeof(bf16_t);

    metal_begin_step_batch();
    for (int i = 0; i < n_lin; ++i) {
        (void)metal_copy_d2d_async(d_mtp_backup_gdn_conv_ + static_cast<size_t>(i) * gdn_conv_elems,
                                   state.gdn_conv_state[i], gdn_conv_elems * sizeof(bf16_t));
        (void)metal_copy_d2d_async(d_mtp_backup_gdn_ssm_ + static_cast<size_t>(i) * gdn_ssm_elems,
                                   state.gdn_ssm_state[i], gdn_ssm_elems * sizeof(float));
    }
    if (state.ple_conv_state) {
        (void)metal_copy_d2d_async(d_mtp_backup_ple_conv_, state.ple_conv_state, ple_conv_bytes);
    }
    metal_end_step_batch();

    // 3. Verify all K+1 tokens in ONE batched backbone sweep (stashing tiny recurrent inputs for zero-backbone replay!).
    std::vector<int32_t> verify_toks(K + 1);
    verify_toks[0] = anchor_token;
    for (int d = 0; d < K; ++d) verify_toks[d + 1] = drafts[d];

    if (!forward_chunk_single(state, verify_toks.data(), K + 1, true, K + 1, false, err, true)) return false;
    if (!metal_sync(err)) return false;

    // 4. Greedy / exact acceptance check on rows 0..K
    int accepted = 0;  // number of accepted drafts in [0..K]
    int32_t bonus_tok = 0;
    for (int d = 0; d <= K; ++d) {
        int32_t target_tok = d_argmax_[d];
        if (sp.needs_host_sampling()) {
            const float* row_logits = d_logits_ + static_cast<size_t>(d) * cfg.vocab_size;
            target_tok = sample_logits_host(row_logits, cfg.vocab_size, sp,
                                            static_cast<uint64_t>(base_seq_len + d + 1), nullptr);
        }
        out_emitted_tokens.push_back(target_tok);
        if (d < K && target_tok == drafts[d]) {
            ++accepted;
        } else {
            bonus_tok = target_tok;
            break;
        }
    }
    (void)bonus_tok;

    const int retained = accepted + 1;  // anchor + accepted drafts committed into backbone cache
    // Capture exact backbone pre-mixer hidden for row (retained - 1) for next MTP step!
    std::memcpy(state.last_backbone_hidden,
                d_hyper_ + static_cast<size_t>(retained - 1) * HC,
                HC * sizeof(bf16_t));

    // Keep MTP KV contiguous with zero unwritten holes:
    // Draft loop wrote positions [mtp_pos_saved .. mtp_pos_saved + K - 1] for [anchor, drafts[0..K-2]].
    // If all K drafts were accepted (retained == K + 1), write slot (mtp_pos_saved + K) for drafts[K - 1]!
    if (accepted == K) {
        const int fill_pos = mtp_pos_saved + K;
        std::memcpy(d_mtp_hyper_, d_hyper_ + static_cast<size_t>(K - 1) * HC, HC * sizeof(bf16_t));
        d_tokens_[0] = drafts[K - 1];
        metal_begin_step_batch();
        op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, 1, 1);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, 1, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, 1, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, 1, false);
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, cfg.hc_count, false);
        op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, 1, cfg.hc_count, cfg.hidden_size);
        const auto& lw = mtp.layer0;
        run_hc_block(lw.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, 1);
        const bf16_t* mqp = d_qkv_;
        const bf16_t* mkp = d_a_or_k_;
        const bf16_t* mvp = d_b_or_v_;
        const bf16_t* mip = d_idx_qk_;
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, 1, false);
            mqp = d_proj_fused_;
            mkp = mqp + 2 * cfg.num_attention_heads * cfg.head_dim;
            mvp = mkp + cfg.num_key_value_heads * cfg.head_dim;
            mip = mvp + cfg.num_key_value_heads * cfg.head_dim;
        } else {
            op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, 1, false);
            op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, 1, false);
            op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, 1, false);
            op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, 1, false);
        }
        op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                        state.mtp_k_cache, state.mtp_v_cache,
                        d_idx_q_, state.mtp_idx_k_cache,
                        mqp, mkp, mvp, mip,
                        lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                        1, fill_pos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                        cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.mtp_rope_theta, cfg.rms_norm_eps);
        const int m_comp = (fill_pos + 1) / cfg.indexer_compress_ratio;
        if (m_comp > cfg.indexer_block_topk() && state.mtp_pooled_blocks < m_comp) {
            op_qsa_pool_index_keys(state.mtp_pooled_k, state.mtp_idx_k_cache,
                                   lw.qsa.index_k_norm, state.mtp_pooled_blocks,
                                   m_comp - state.mtp_pooled_blocks,
                                   cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                   cfg.mtp_rope_theta, cfg.rms_norm_eps);
            state.mtp_pooled_blocks = m_comp;
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
    }

    // Roll back or advance MTP KV to match exact committed count (anchor + accepted drafts)
    state.mtp_seq_len = mtp_pos_saved + retained;
    state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
    (void)mtp_pooled_saved;

    if (retained < K + 1) {
        // Zero-Backbone-Replay exact transactional rollback (<1 ms on GPU vs ~20 ms full backbone replay!):
        // QSA KV & pooled indexer blocks for [base_seq_len .. base_seq_len + retained - 1] are ALREADY exact!
        // We restore only the recurrent states on GPU and replay ONLY PLE conv + 30 GDN recurrent updates + QSA tail.
        state.seq_len = base_seq_len + retained;
        state.ple_token_history[0] = saved_ple_hist[0];
        state.ple_token_history[1] = saved_ple_hist[1];
        for (int r = 0; r < retained; ++r) {
            state.ple_token_history[0] = state.ple_token_history[1];
            state.ple_token_history[1] = verify_toks[r];
        }
        for (size_t q = 0; q < state.qsa_pooled_blocks.size(); ++q) {
            state.qsa_pooled_blocks[q] = std::min(state.qsa_pooled_blocks[q], state.seq_len / cfg.indexer_compress_ratio);
        }

        const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
        const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
        metal_begin_step_batch();
        if (w_->ple.present && state.ple_conv_state) {
            (void)metal_copy_d2d_async(state.ple_conv_state, d_mtp_backup_ple_conv_, ple_conv_bytes);
            op_ple_dilated_conv_add(d_hyper_, state.ple_conv_state,
                                    d_mtp_stash_ple_gated_, d_mtp_stash_ple_nconv_,
                                    w_->ple.conv1d_w, retained, cfg.hc_hidden_size(),
                                    cfg.ple_conv_kernel_size, cfg.ngram_size);
        }
        for (int li = 0; li < cfg.num_hidden_layers; ++li) {
            const auto& lw = w_->layers[li];
            if (!lw.is_linear) continue;
            const int g_idx = layer_to_linear_[li];
            (void)metal_copy_d2d_async(state.gdn_conv_state[g_idx],
                                       d_mtp_backup_gdn_conv_ + static_cast<size_t>(g_idx) * gdn_conv_elems,
                                       gdn_conv_elems * sizeof(bf16_t));
            (void)metal_copy_d2d_async(state.gdn_ssm_state[g_idx],
                                       d_mtp_backup_gdn_ssm_ + static_cast<size_t>(g_idx) * gdn_ssm_elems,
                                       gdn_ssm_elems * sizeof(float));
            op_gdn_conv_silu(d_conv_out_, state.gdn_conv_state[g_idx],
                             d_mtp_stash_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                             lw.gdn.conv1d_w, retained, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
            op_gdn_recurrence(d_y_or_gate_, state.gdn_ssm_state[g_idx],
                              d_mtp_stash_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                              d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                              d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                              retained, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                              cfg.linear_num_value_heads, cfg.linear_value_head_dim);
        }
        if (state.is_paged()) {
            const int total_raw = (base_seq_len & 3) + retained;
            const int tail_start = (total_raw / 4) * 4;
            const int new_tail_len = total_raw - tail_start;
            if (new_tail_len > 0) {
                const size_t idim = static_cast<size_t>(cfg.indexer_head_dim);
                for (size_t q = 0; q < state.qsa_idx_tail.size(); ++q) {
                    (void)metal_copy_d2d_async(
                        state.qsa_idx_tail[q],
                        d_mtp_stash_qsa_ik_ + (q * 8ULL + static_cast<size_t>(tail_start)) * idim,
                        static_cast<size_t>(new_tail_len) * idim * sizeof(bf16_t));
                }
            }
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;

        if (state.is_paged()) {
            const int keep_pages = (state.seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
            if (static_cast<int>(state.pages.size()) > keep_pages) {
                std::vector<int32_t> extra(state.pages.begin() + keep_pages, state.pages.end());
                state.kv_pool->release_pages(extra);
                state.pages.resize(keep_pages);
            }
        }
    }

    return true;
}

bool Qwen4Runner::mtp_decode_step_multi(MultiMtpDecodeItem* items, int num_streams, std::string* err) {
    if (!w_ || !items || num_streams <= 0 || num_streams > kMaxMultiWays) {
        if (err) *err = "invalid mtp_decode_step_multi arguments";
        return false;
    }
    if (num_streams == 1) {
        if (!items[0].state || !items[0].out_emitted_tokens) {
            if (err) *err = "invalid single-stream mtp_decode_step_multi item";
            return false;
        }
        return mtp_decode_step(*items[0].state, items[0].anchor_token, 1,
                               items[0].sp, *items[0].out_emitted_tokens, err);
    }

    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const int W = num_streams;
    const int W2 = 2 * W;

    auto fallback_plain = [&]() -> bool {
        HloCounters::get().fallback_hits.fetch_add(1, std::memory_order_relaxed);
        std::vector<PlainDecodeItem> pitems(W);
        std::vector<int32_t> next_toks(W, 0);
        for (int s = 0; s < W; ++s) {
            pitems[s] = PlainDecodeItem{items[s].state, items[s].anchor_token, items[s].sp,
                                        &next_toks[s], nullptr, items[s].token_counts};
        }
        if (!decode_step_multi(pitems.data(), W, err)) return false;
        for (int s = 0; s < W; ++s) {
            if (items[s].out_emitted_tokens) {
                items[s].out_emitted_tokens->assign(1, next_toks[s]);
            }
        }
        return true;
    };

    if (!mtp.present || !rcfg_.enable_mtp || !HloConfig::get().use_multi_mtp || !d_multi_mtp_gdn_qkv_) {
        return fallback_plain();
    }

    Qwen4KvPool* shared_pool = nullptr;
    int pos_anchor[kMaxMultiWays] = {0};
    int pos_draft[kMaxMultiWays] = {0};
    int mtp_pos_saved[kMaxMultiWays] = {0};
    for (int s = 0; s < W; ++s) {
        auto* st = items[s].state;
        if (!st || !items[s].out_emitted_tokens || !st->is_paged() ||
            !st->mtp_k_cache || !st->last_backbone_hidden ||
            st->seq_len + 2 > st->max_seq_len ||
            st->mtp_seq_len + 2 > st->mtp_max_seq_len) {
            return fallback_plain();
        }
        if (!shared_pool) shared_pool = st->kv_pool;
        else if (shared_pool != st->kv_pool) return fallback_plain();
        if (!st->ensure_pages_for(st->seq_len + 2, err)) return false;
        if (static_cast<int>(st->pages.size()) > bt_stride_) {
            if (err) *err = "multi-way MTP block_table exceeds runner bt_stride";
            return false;
        }
        pos_anchor[s] = st->seq_len;
        pos_draft[s] = st->seq_len + 1;
        mtp_pos_saved[s] = st->mtp_seq_len;
    }

    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads * cfg.head_dim);
    const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads * cfg.head_dim);
    const size_t IDX_QK = static_cast<size_t>((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
    const size_t IDX_Q = static_cast<size_t>(cfg.indexer_n_heads * cfg.indexer_head_dim);
    const size_t ID = static_cast<size_t>(cfg.indexer_head_dim);
    const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
    const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
    const size_t max_blocks = static_cast<size_t>(rcfg_.max_seq_len / cfg.indexer_compress_ratio + 1);
    const int n_qsa = cfg.num_full_layers();

    // =========================================================================
    // Phase 1: Batched MTP Layer-0 Draft (M = W, 1 draft token per stream!)
    // =========================================================================
    const bool prof_all = metal_prof_is_armed();
    for (int s = 0; s < W; ++s) {
        std::memcpy(d_mtp_hyper_ + static_cast<size_t>(s) * HC,
                    items[s].state->last_backbone_hidden, HC * sizeof(bf16_t));
        d_tokens_[s] = items[s].anchor_token;
    }

    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("mtp_multi_draft");
        op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, W, 1);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, W, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, W, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, W, false);
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, W * cfg.hc_count, false);
        op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, W, cfg.hc_count, cfg.hidden_size);

        const auto& lw = mtp.layer0;
        run_hc_block(lw.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, W);
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, W, false);
            op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, W,
                           static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                           static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
        } else {
            op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, W, false);
            op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, W, false);
            op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, W, false);
            op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, W, false);
        }

        for (int s = 0; s < W; ++s) {
            auto* st = items[s].state;
            const int mpos = mtp_pos_saved[s];
            op_qsa_qkv_prep(d_z_or_q_ + static_cast<size_t>(s) * Q_DIM,
                            d_y_or_gate_ + static_cast<size_t>(s) * Q_DIM,
                            st->mtp_k_cache, st->mtp_v_cache,
                            d_idx_q_ + static_cast<size_t>(s) * IDX_Q, st->mtp_idx_k_cache,
                            d_qkv_ + static_cast<size_t>(s) * (2 * Q_DIM),
                            d_a_or_k_ + static_cast<size_t>(s) * KV_DIM,
                            d_b_or_v_ + static_cast<size_t>(s) * KV_DIM,
                            d_idx_qk_ + static_cast<size_t>(s) * IDX_QK,
                            lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                            1, mpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                            cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                            cfg.mtp_rope_theta, cfg.rms_norm_eps);
            const int new_mlen = mpos + 1;
            const int m_comp = new_mlen / cfg.indexer_compress_ratio;
            int32_t* sel_s = d_sel_blocks_ + static_cast<size_t>(s) * cfg.indexer_block_topk();
            if (m_comp > cfg.indexer_block_topk()) {
                if (st->mtp_pooled_blocks < m_comp) {
                    op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                           lw.qsa.index_k_norm, st->mtp_pooled_blocks,
                                           m_comp - st->mtp_pooled_blocks,
                                           cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                           cfg.mtp_rope_theta, cfg.rms_norm_eps);
                    st->mtp_pooled_blocks = m_comp;
                }
                op_qsa_indexer_select(sel_s, d_idx_scores_ + static_cast<size_t>(s) * max_blocks,
                                      d_idx_q_ + static_cast<size_t>(s) * IDX_Q, st->mtp_pooled_k,
                                      1, mpos, m_comp, cfg.indexer_n_heads, cfg.indexer_head_dim,
                                      cfg.indexer_compress_ratio, cfg.indexer_block_topk());
            }
            op_qsa_decode_attn(d_attn_out_ + static_cast<size_t>(s) * Q_DIM,
                               d_z_or_q_ + static_cast<size_t>(s) * Q_DIM,
                               d_y_or_gate_ + static_cast<size_t>(s) * Q_DIM,
                               st->mtp_k_cache, st->mtp_v_cache, sel_s, new_mlen,
                               cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                               cfg.indexer_compress_ratio, cfg.indexer_block_topk());
        }
        op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, W, false);
        run_hc_block(lw.mlp_hc, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, W);
        run_moe_block(lw.moe, d_mixed_, d_branch_, W);
        run_hc_block(mtp.final_mixer, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, nullptr, false, W);
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, W, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, W, cfg.vocab_size);
    }
    metal_end_step_batch();
    if (!metal_sync(err)) return false;

    int32_t drafts[kMaxMultiWays] = {0};
    for (int s = 0; s < W; ++s) {
        drafts[s] = d_argmax_[s];
        items[s].state->mtp_seq_len = mtp_pos_saved[s] + 1;
    }

    // =========================================================================
    // Phase 2: Zero-Backup Batched Backbone Verify (M = 2*W)
    //   Rows [0..W-1]   = anchor tokens (commits recurrent states in-place!)
    //   Rows [W..2*W-1] = draft tokens  (read-only recurrent states, ZERO backup!)
    // =========================================================================
    int kv_len_arr[kMaxMultiVerifyRows] = {0};
    int complete_blocks_arr[kMaxMultiVerifyRows] = {0};
    int use_sparse_arr[kMaxMultiVerifyRows] = {0};
    for (int s = 0; s < W; ++s) {
        d_tokens_[s] = items[s].anchor_token;
        d_tokens_[W + s] = drafts[s];
        const auto& pgs = items[s].state->pages;
        std::memcpy(d_bt_multi_ + static_cast<size_t>(s) * bt_stride_,
                    pgs.data(), pgs.size() * sizeof(int32_t));
        std::memcpy(d_bt_multi_ + static_cast<size_t>(W + s) * bt_stride_,
                    pgs.data(), pgs.size() * sizeof(int32_t));

        kv_len_arr[s] = pos_anchor[s] + 1;
        kv_len_arr[W + s] = pos_anchor[s] + 2;
        complete_blocks_arr[s] = kv_len_arr[s] / cfg.indexer_compress_ratio;
        complete_blocks_arr[W + s] = kv_len_arr[W + s] / cfg.indexer_compress_ratio;
        use_sparse_arr[s] = (complete_blocks_arr[s] > cfg.indexer_block_topk()) ? 1 : 0;
        use_sparse_arr[W + s] = (complete_blocks_arr[W + s] > cfg.indexer_block_topk()) ? 1 : 0;
    }

    int64_t new_hist_anchor[kMaxMultiWays][2] = {};
    int64_t new_hist_draft[kMaxMultiWays][2] = {};
    const int dec_ple_slot = (ple_prefetch_slot_ >= 0) ? (1 - ple_prefetch_slot_) : 0;
    if (w_->ple.present) {
        const int nh = cfg.ple_ngram_heads();
        std::vector<int64_t> ngram_ids(static_cast<size_t>(W2) * nh);
        std::vector<int64_t> tmp2(2 * static_cast<size_t>(nh));
        for (int s = 0; s < W; ++s) {
            const int64_t prev_h[2] = {items[s].state->ple_token_history[0],
                                       items[s].state->ple_token_history[1]};
            new_hist_anchor[s][0] = prev_h[1];
            new_hist_anchor[s][1] = items[s].anchor_token;
            const int32_t pair_tok[2] = {items[s].anchor_token, drafts[s]};
            compute_ple_ngram_ids(prev_h, pair_tok, 2, tmp2.data(), new_hist_draft[s]);
            std::memcpy(ngram_ids.data() + static_cast<size_t>(s) * nh,
                        tmp2.data(), static_cast<size_t>(nh) * sizeof(int64_t));
            std::memcpy(ngram_ids.data() + static_cast<size_t>(W + s) * nh,
                        tmp2.data() + nh, static_cast<size_t>(nh) * sizeof(int64_t));
        }
        w_->gather_ple_embeddings_cpu(ngram_ids.data(), W2, d_ple_emb_[dec_ple_slot]);
    } else {
        for (int s = 0; s < W; ++s) {
            new_hist_anchor[s][0] = items[s].state->ple_token_history[1];
            new_hist_anchor[s][1] = items[s].anchor_token;
            new_hist_draft[s][0] = items[s].anchor_token;
            new_hist_draft[s][1] = drafts[s];
        }
    }

    if (prof_all) metal_prof_arm_next_step();
    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("embed_gather");
        op_embed_gather(d_hyper_, d_tokens_, w_->embed_tokens, W2, cfg.hc_count);
    }

    bool has_pending_write = false;
    const size_t kv_pool_bytes = shared_pool->kv_layer_bytes();
    const size_t pk_pool_bytes = shared_pool->pk_layer_bytes();
    const bool kv_q8 = shared_pool->is_q8();

    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w_->layers[li];

        if (lw.has_ple && w_->ple.present) {
            ScopedMetalProfTag ptag("ple_gpu");
            if (has_pending_write) {
                op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, W2, cfg.hc_count, cfg.hidden_size);
                has_pending_write = false;
            }
            op_linear(d_ple_keys_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.key_proj, W2, false);
            op_linear(d_ple_vals_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.value_proj, W2, false);
            op_ple_gate_norm(d_ple_gated_, d_ple_nconv_, d_ple_keys_, d_ple_vals_, d_hyper_,
                             w_->ple.norm_key_scale, w_->ple.norm_query_scale, w_->ple.norm_conv_scale,
                             W2, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
            (void)metal_copy_d2d_async(d_multi_mtp_ple_gated_,
                                       d_ple_gated_ + static_cast<size_t>(W) * HC,
                                       static_cast<size_t>(W) * HC * sizeof(bf16_t));
            (void)metal_copy_d2d_async(d_multi_mtp_ple_nconv_,
                                       d_ple_nconv_ + static_cast<size_t>(W) * HC,
                                       static_cast<size_t>(W) * HC * sizeof(bf16_t));
            bf16_t* ple_states[kMaxMultiWays] = {nullptr};
            for (int s = 0; s < W; ++s) ple_states[s] = items[s].state->ple_conv_state;
            op_ple_dilated_conv_add_multi_verify2(d_hyper_, ple_states, W,
                                                  d_ple_gated_, d_ple_nconv_,
                                                  w_->ple.conv1d_w, cfg.hc_hidden_size(),
                                                  cfg.ple_conv_kernel_size, cfg.ngram_size);
        }

        run_hc_block(lw.attn_hc, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                     d_mixed_, d_inj_w_, true, W2);

        if (lw.is_linear) {
            const int g_idx = layer_to_linear_[li];
            {
                ScopedMetalProfTag ptag("gdn_in_proj");
                if (lw.gdn.in_proj_all.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.gdn.in_proj_all, W2, false);
                    op_split4_rows(d_qkv_, d_z_or_q_, d_a_or_k_, d_b_or_v_, d_proj_fused_, W2,
                                   cfg.gdn_conv_dim(), cfg.gdn_value_dim(),
                                   cfg.linear_num_value_heads, cfg.linear_num_value_heads);
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.gdn.in_proj_qkv, W2, false);
                    op_linear(d_z_or_q_, nullptr, d_mixed_, lw.gdn.in_proj_z, W2, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.gdn.in_proj_a, W2, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.gdn.in_proj_b, W2, false);
                }
            }
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMultiWays * cdim,
                d_qkv_ + static_cast<size_t>(W) * cdim,
                static_cast<size_t>(W) * cdim * sizeof(bf16_t));

            bf16_t* gdn_convs[kMaxMultiWays] = {nullptr};
            float* gdn_ssms[kMaxMultiWays] = {nullptr};
            for (int s = 0; s < W; ++s) {
                gdn_convs[s] = items[s].state->gdn_conv_state[g_idx];
                gdn_ssms[s] = items[s].state->gdn_ssm_state[g_idx];
            }
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                op_gdn_conv_silu_multi_verify2(d_conv_out_, gdn_convs, W, d_qkv_,
                                               lw.gdn.conv1d_w, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_qk_norm_gates(d_conv_out_, d_g_, d_beta_, d_a_or_k_, d_b_or_v_,
                                     lw.gdn.A_log, lw.gdn.dt_bias, W2,
                                     cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMultiWays * cdim,
                d_conv_out_ + static_cast<size_t>(W) * cdim,
                static_cast<size_t>(W) * cdim * sizeof(bf16_t));
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMultiWays * hv,
                d_g_ + static_cast<size_t>(W) * hv,
                static_cast<size_t>(W) * hv * sizeof(float));
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMultiWays * hv,
                d_beta_ + static_cast<size_t>(W) * hv,
                static_cast<size_t>(W) * hv * sizeof(float));
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                op_gdn_recurrence_multi_verify2(d_y_or_gate_, gdn_ssms, W, d_conv_out_, d_g_, d_beta_,
                                                cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                                cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_norm_out");
                op_gdn_gated_rmsnorm(d_y_or_gate_, d_z_or_q_, lw.gdn.norm_w, W2,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     cfg.output_gate_sigmoid, cfg.rms_norm_eps);
                op_linear(d_branch_, nullptr, d_y_or_gate_, lw.gdn.out_proj, W2, false);
            }
        } else {
            const int q_idx = layer_to_qsa_[li];
            {
                ScopedMetalProfTag ptag("qsa_qkv_proj");
                if (lw.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, W2, false);
                    op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, W2,
                                   static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                                   static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, W2, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, W2, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, W2, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, W2, false);
                }
            }

            bf16_t* anchor_tails[kMaxMultiWays] = {nullptr};
            bf16_t* draft_tails[kMaxMultiWays] = {nullptr};
            for (int s = 0; s < W; ++s) {
                anchor_tails[s] = items[s].state->qsa_idx_tail[q_idx];
                draft_tails[s] = d_multi_mtp_qsa_tail_ +
                                 (static_cast<size_t>(q_idx) * kMaxMultiWays + static_cast<size_t>(s)) * 4ULL * ID;
            }
            {
                ScopedMetalProfTag ptag("qsa_prep_pool");
                // Call 1: Anchor rows [0..W-1] at pos_anchor (updates state->qsa_idx_tail permanently!)
                op_qsa_qkv_prep_paged_multi(d_z_or_q_, d_y_or_gate_,
                                            shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                            shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                            d_idx_q_, d_bt_multi_, bt_stride_,
                                            d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_,
                                            lw.qsa.q_norm_scale, lw.qsa.k_norm_scale,
                                            lw.qsa.index_q_norm, lw.qsa.index_k_norm,
                                            anchor_tails, pos_anchor, W,
                                            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                            cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                            cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
                // Snapshot post-anchor 4-token tail (1 KiB/stream) so draft prep never mutates anchor tail!
                for (int s = 0; s < W; ++s) {
                    (void)metal_copy_d2d_async(draft_tails[s], anchor_tails[s], 4ULL * ID * sizeof(bf16_t));
                }
                // Call 2: Draft rows [W..2*W-1] at pos_draft (mutates only scratch draft_tails!)
                op_qsa_qkv_prep_paged_multi(d_z_or_q_ + static_cast<size_t>(W) * Q_DIM,
                                            d_y_or_gate_ + static_cast<size_t>(W) * Q_DIM,
                                            shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                            shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                            d_idx_q_ + static_cast<size_t>(W) * IDX_Q,
                                            d_bt_multi_ + static_cast<size_t>(W) * bt_stride_, bt_stride_,
                                            d_qkv_ + static_cast<size_t>(W) * (2 * Q_DIM),
                                            d_a_or_k_ + static_cast<size_t>(W) * KV_DIM,
                                            d_b_or_v_ + static_cast<size_t>(W) * KV_DIM,
                                            d_idx_qk_ + static_cast<size_t>(W) * IDX_QK,
                                            lw.qsa.q_norm_scale, lw.qsa.k_norm_scale,
                                            lw.qsa.index_q_norm, lw.qsa.index_k_norm,
                                            draft_tails, pos_draft, W,
                                            cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                            cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                            cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
            }
            {
                ScopedMetalProfTag ptag("qsa_indexer");
                op_qsa_indexer_select_paged_multi(d_sel_blocks_, d_idx_scores_, static_cast<int>(max_blocks),
                                                  d_idx_q_, shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                                  d_bt_multi_, bt_stride_,
                                                  complete_blocks_arr, use_sparse_arr, W2,
                                                  cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk());
            }
            {
                ScopedMetalProfTag ptag("qsa_attn");
                op_qsa_decode_attn_paged_multi(d_attn_out_, d_qsa_part_o_, d_qsa_part_ml_,
                                               d_z_or_q_, d_y_or_gate_,
                                               shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                               d_bt_multi_, bt_stride_, d_sel_blocks_,
                                               kv_len_arr, use_sparse_arr, W2,
                                               cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                               cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
            }
            {
                ScopedMetalProfTag ptag("qsa_o_proj");
                op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, W2, false);
            }
        }

        run_hc_block(lw.mlp_hc, d_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, W2);
        run_moe_block(lw.moe, d_mixed_, d_branch_, W2);
        has_pending_write = true;
    }

    run_hc_block(w_->final_mixer, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                 d_mixed_, nullptr, false, W2);
    {
        ScopedMetalProfTag ptag("lm_head_argmax");
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, W2, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, W2, cfg.vocab_size);
    }

    metal_end_step_batch();
    if (!metal_sync(err)) return false;

    // =========================================================================
    // Phase 3: Per-Stream Accept/Reject + Tiny Accepted-Only Commit!
    //   Rejected streams need ZERO recurrent rollback!
    //   Accepted streams commit 1 draft step of PLE + 30 GDN + MTP KV fill!
    // =========================================================================
    int acc_idx[kMaxMultiWays] = {0};
    int W_acc = 0;

    for (int s = 0; s < W; ++s) {
        auto* st = items[s].state;
        const float* row0 = d_logits_ + static_cast<size_t>(s) * cfg.vocab_size;
        int32_t tok0 = d_argmax_[s];
        if (items[s].sp.needs_host_sampling()) {
            tok0 = sample_logits_host(row0, cfg.vocab_size, items[s].sp,
                                      static_cast<uint64_t>(pos_anchor[s] + 1), items[s].token_counts);
        }
        items[s].out_emitted_tokens->clear();
        items[s].out_emitted_tokens->push_back(tok0);

        const bool can_accept = (tok0 == drafts[s]) &&
                                !(items[s].sp.needs_host_sampling() && items[s].token_counts != nullptr);
        if (can_accept) {
            const float* row1 = d_logits_ + static_cast<size_t>(W + s) * cfg.vocab_size;
            int32_t tok1 = d_argmax_[W + s];
            if (items[s].sp.needs_host_sampling()) {
                tok1 = sample_logits_host(row1, cfg.vocab_size, items[s].sp,
                                          static_cast<uint64_t>(pos_anchor[s] + 2), nullptr);
            }
            items[s].out_emitted_tokens->push_back(tok1);
            st->seq_len = pos_anchor[s] + 2;
            st->ple_token_history[0] = new_hist_draft[s][0];
            st->ple_token_history[1] = new_hist_draft[s][1];
            // Capture post-draft backbone hidden for NEXT step's MTP draft!
            std::memcpy(st->last_backbone_hidden,
                        d_hyper_ + static_cast<size_t>(W + s) * HC, HC * sizeof(bf16_t));
            // Save anchor backbone hidden for Phase 3 MTP KV fill at (mtp_pos_saved[s] + 1)!
            std::memcpy(d_multi_mtp_hyper_ + static_cast<size_t>(W_acc) * HC,
                        d_hyper_ + static_cast<size_t>(s) * HC, HC * sizeof(bf16_t));
            d_tokens_[W_acc] = drafts[s];
            for (int q = 0; q < n_qsa; ++q) {
                st->qsa_pooled_blocks[q] = complete_blocks_arr[W + s];
                std::memcpy(st->qsa_idx_tail[q],
                            d_multi_mtp_qsa_tail_ +
                                (static_cast<size_t>(q) * kMaxMultiWays + static_cast<size_t>(s)) * 4ULL * ID,
                            4ULL * ID * sizeof(bf16_t));
            }
            acc_idx[W_acc++] = s;
        } else {
            // REJECTED: anchor state is ALREADY committed in-place -> ZERO recurrent rollback!
            st->seq_len = pos_anchor[s] + 1;
            st->ple_token_history[0] = new_hist_anchor[s][0];
            st->ple_token_history[1] = new_hist_anchor[s][1];
            std::memcpy(st->last_backbone_hidden,
                        d_hyper_ + static_cast<size_t>(s) * HC, HC * sizeof(bf16_t));
            for (int q = 0; q < n_qsa; ++q) {
                st->qsa_pooled_blocks[q] = complete_blocks_arr[s];
            }
            const int keep_pages = (st->seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
            if (static_cast<int>(st->pages.size()) > keep_pages) {
                std::vector<int32_t> extra(st->pages.begin() + keep_pages, st->pages.end());
                st->kv_pool->release_pages(extra);
                st->pages.resize(keep_pages);
            }
        }
    }

    HloCounters::get().multi_mtp_steps.fetch_add(1, std::memory_order_relaxed);
    HloCounters::get().multi_mtp_drafts.fetch_add(static_cast<uint64_t>(W), std::memory_order_relaxed);
    HloCounters::get().multi_mtp_accepted.fetch_add(static_cast<uint64_t>(W_acc), std::memory_order_relaxed);

    if (W_acc > 0) {
        // In-place compaction of accepted draft rows (k <= acc_idx[k] always, zero overlap!)
        const int n_lin = cfg.num_linear_layers();
        for (int k = 0; k < W_acc; ++k) {
            const int s = acc_idx[k];
            if (k == s) continue;
            if (w_->ple.present) {
                std::memcpy(d_multi_mtp_ple_gated_ + static_cast<size_t>(k) * HC,
                            d_multi_mtp_ple_gated_ + static_cast<size_t>(s) * HC, HC * sizeof(bf16_t));
                std::memcpy(d_multi_mtp_ple_nconv_ + static_cast<size_t>(k) * HC,
                            d_multi_mtp_ple_nconv_ + static_cast<size_t>(s) * HC, HC * sizeof(bf16_t));
            }
            for (int g = 0; g < n_lin; ++g) {
                const size_t g_base = static_cast<size_t>(g) * kMaxMultiWays;
                std::memcpy(d_multi_mtp_gdn_qkv_ + (g_base + static_cast<size_t>(k)) * cdim,
                            d_multi_mtp_gdn_qkv_ + (g_base + static_cast<size_t>(s)) * cdim, cdim * sizeof(bf16_t));
                std::memcpy(d_multi_mtp_gdn_conv_ + (g_base + static_cast<size_t>(k)) * cdim,
                            d_multi_mtp_gdn_conv_ + (g_base + static_cast<size_t>(s)) * cdim, cdim * sizeof(bf16_t));
                std::memcpy(d_multi_mtp_gdn_g_ + (g_base + static_cast<size_t>(k)) * hv,
                            d_multi_mtp_gdn_g_ + (g_base + static_cast<size_t>(s)) * hv, hv * sizeof(float));
                std::memcpy(d_multi_mtp_gdn_beta_ + (g_base + static_cast<size_t>(k)) * hv,
                            d_multi_mtp_gdn_beta_ + (g_base + static_cast<size_t>(s)) * hv, hv * sizeof(float));
            }
        }

        if (prof_all) metal_prof_arm_next_step();
        metal_begin_step_batch();
        {
            ScopedMetalProfTag ptag("mtp_multi_commit");
            // 1. Commit accepted draft PLE conv state
            if (w_->ple.present) {
                bf16_t* acc_ple[kMaxMultiWays] = {nullptr};
                for (int k = 0; k < W_acc; ++k) acc_ple[k] = items[acc_idx[k]].state->ple_conv_state;
                op_ple_dilated_conv_add_multi(d_hyper_, acc_ple, W_acc,
                                              d_multi_mtp_ple_gated_, d_multi_mtp_ple_nconv_,
                                              w_->ple.conv1d_w, cfg.hc_hidden_size(),
                                              cfg.ple_conv_kernel_size, cfg.ngram_size);
            }
            // 2. Commit accepted draft GDN conv + SSM states across all 30 linear layers
            for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                const auto& lw = w_->layers[li];
                if (!lw.is_linear) continue;
                const int g_idx = layer_to_linear_[li];
                bf16_t* acc_convs[kMaxMultiWays] = {nullptr};
                float* acc_ssms[kMaxMultiWays] = {nullptr};
                for (int k = 0; k < W_acc; ++k) {
                    acc_convs[k] = items[acc_idx[k]].state->gdn_conv_state[g_idx];
                    acc_ssms[k] = items[acc_idx[k]].state->gdn_ssm_state[g_idx];
                }
                op_gdn_conv_silu_multi(d_conv_out_, acc_convs, W_acc,
                                       d_multi_mtp_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMultiWays * cdim,
                                       lw.gdn.conv1d_w, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_recurrence_multi(d_y_or_gate_, acc_ssms, W_acc,
                                        d_multi_mtp_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMultiWays * cdim,
                                        d_multi_mtp_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMultiWays * hv,
                                        d_multi_mtp_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMultiWays * hv,
                                        cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                        cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            // 3. Fill MTP KV at (mtp_pos_saved[s] + 1) for accepted streams (zero holes!)
            op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, W_acc, 1);
            op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, W_acc, cfg.hidden_size, cfg.rms_norm_eps);
            op_rmsnorm(d_mtp_hid_norm_, d_multi_mtp_hyper_, mtp.pre_fc_norm_hidden, W_acc, cfg.hc_hidden_size(), cfg.rms_norm_eps);
            op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, W_acc, false);
            op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, W_acc * cfg.hc_count, false);
            op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, W_acc, cfg.hc_count, cfg.hidden_size);
            const auto& lw0 = mtp.layer0;
            run_hc_block(lw0.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, W_acc);
            if (lw0.qsa.qkv_idx_proj.valid()) {
                op_linear(d_proj_fused_, nullptr, d_mixed_, lw0.qsa.qkv_idx_proj, W_acc, false);
                op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, W_acc,
                               static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                               static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
            } else {
                op_linear(d_qkv_, nullptr, d_mixed_, lw0.qsa.q_proj, W_acc, false);
                op_linear(d_a_or_k_, nullptr, d_mixed_, lw0.qsa.k_proj, W_acc, false);
                op_linear(d_b_or_v_, nullptr, d_mixed_, lw0.qsa.v_proj, W_acc, false);
                op_linear(d_idx_qk_, nullptr, d_mixed_, lw0.qsa.index_qk_proj, W_acc, false);
            }
            for (int k = 0; k < W_acc; ++k) {
                auto* st = items[acc_idx[k]].state;
                const int fill_pos = mtp_pos_saved[acc_idx[k]] + 1;
                op_qsa_qkv_prep(d_z_or_q_ + static_cast<size_t>(k) * Q_DIM,
                                d_y_or_gate_ + static_cast<size_t>(k) * Q_DIM,
                                st->mtp_k_cache, st->mtp_v_cache,
                                d_idx_q_ + static_cast<size_t>(k) * IDX_Q, st->mtp_idx_k_cache,
                                d_qkv_ + static_cast<size_t>(k) * (2 * Q_DIM),
                                d_a_or_k_ + static_cast<size_t>(k) * KV_DIM,
                                d_b_or_v_ + static_cast<size_t>(k) * KV_DIM,
                                d_idx_qk_ + static_cast<size_t>(k) * IDX_QK,
                                lw0.qsa.q_norm_scale, lw0.qsa.k_norm_scale, lw0.qsa.index_q_norm,
                                1, fill_pos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                cfg.mtp_rope_theta, cfg.rms_norm_eps);
                const int m_comp = (fill_pos + 1) / cfg.indexer_compress_ratio;
                if (m_comp > cfg.indexer_block_topk() && st->mtp_pooled_blocks < m_comp) {
                    op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                           lw0.qsa.index_k_norm, st->mtp_pooled_blocks,
                                           m_comp - st->mtp_pooled_blocks,
                                           cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                           cfg.mtp_rope_theta, cfg.rms_norm_eps);
                    st->mtp_pooled_blocks = m_comp;
                }
                st->mtp_seq_len = fill_pos + 1;
            }
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
    }

    return true;
}

}  // namespace qwen4
