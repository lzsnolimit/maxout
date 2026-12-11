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
    mtp_warm_seq_pos = o.mtp_warm_seq_pos;
    mtp_acc_ema = o.mtp_acc_ema;
    last_backbone_hidden = o.last_backbone_hidden;
    mtp_pending_fill = o.mtp_pending_fill;
    mtp_pending_fill_tok = o.mtp_pending_fill_tok;
    mtp_pending_fill_pos = o.mtp_pending_fill_pos;
    mtp_pending_fill_hidden = o.mtp_pending_fill_hidden;
    suffix_index = std::move(o.suffix_index);
    slab = o.slab;
    slab_bytes = o.slab_bytes;
    o.kv_pool = nullptr;
    o.d_block_table = nullptr;
    o.max_pages = 0;
    o.mtp_pending_fill = false;
    o.mtp_pending_fill_hidden = nullptr;
    o.mtp_warm_seq_pos = -1;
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
    mtp_pending_fill = false;
    mtp_pending_fill_tok = 0;
    mtp_pending_fill_pos = 0;
    mtp_pending_fill_hidden = nullptr;
    suffix_index.reset();
    seq_len = 0;
    mtp_seq_len = 0;
    mtp_max_seq_len = 0;
    mtp_warm_seq_pos = -1;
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
                 align256(pooled_k_elems * sizeof(bf16_t)) +
                 align256(static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(bf16_t));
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
        mtp_pending_fill_hidden = bump_alloc<bf16_t>(p, static_cast<size_t>(cfg.hc_hidden_size()));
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
                 align256(mtp_pk_elems * sizeof(bf16_t)) +
                 align256(static_cast<size_t>(cfg.hc_hidden_size()) * sizeof(bf16_t));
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
        mtp_pending_fill_hidden = bump_alloc<bf16_t>(p, static_cast<size_t>(cfg.hc_hidden_size()));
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

    // Wave M1: Persist warm MTP Layer-0 KV (<= 512 tokens = <= 1.15 MiB) + last_backbone_hidden
    // so prefix-cache hits start at full speculative speed from decode round 1.
    constexpr int kMaxCkptMtpTokens = 512;
    if (HloConfig::get().use_spec_warm_mtp_ckpt && mtp_k_cache != nullptr &&
        mtp_v_cache != nullptr && mtp_idx_k_cache != nullptr &&
        last_backbone_hidden != nullptr && !mtp_pending_fill &&
        mtp_seq_len > 0 && mtp_seq_len <= kMaxCkptMtpTokens &&
        mtp_warm_seq_pos == aligned_len) {
        const size_t kv_elems = static_cast<size_t>(mtp_seq_len) * cfg.num_key_value_heads * cfg.head_dim;
        const size_t ik_elems = static_cast<size_t>(mtp_seq_len) * cfg.indexer_head_dim;
        const size_t hc_elems = static_cast<size_t>(cfg.hc_hidden_size());
        out_entry.mtp_seq_len = mtp_seq_len;
        out_entry.mtp_k.assign(mtp_k_cache, mtp_k_cache + kv_elems);
        out_entry.mtp_v.assign(mtp_v_cache, mtp_v_cache + kv_elems);
        out_entry.mtp_idx_k.assign(mtp_idx_k_cache, mtp_idx_k_cache + ik_elems);
        out_entry.last_backbone_hidden.assign(last_backbone_hidden, last_backbone_hidden + hc_elems);
    }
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
    // Wave M1: Restore persisted warm MTP Layer-0 KV + last_backbone_hidden when present & compatible.
    if (HloConfig::get().use_spec_warm_mtp_ckpt && mtp_k_cache != nullptr &&
        mtp_v_cache != nullptr && mtp_idx_k_cache != nullptr &&
        last_backbone_hidden != nullptr &&
        entry.mtp_seq_len > 0 && entry.mtp_seq_len <= mtp_max_seq_len &&
        entry.mtp_seq_len <= 512) {
        const size_t kv_elems = static_cast<size_t>(entry.mtp_seq_len) * cfg.num_key_value_heads * cfg.head_dim;
        const size_t ik_elems = static_cast<size_t>(entry.mtp_seq_len) * cfg.indexer_head_dim;
        const size_t hc_elems = static_cast<size_t>(cfg.hc_hidden_size());
        if (entry.mtp_k.size() == kv_elems && entry.mtp_v.size() == kv_elems &&
            entry.mtp_idx_k.size() == ik_elems && entry.last_backbone_hidden.size() == hc_elems) {
            std::memcpy(mtp_k_cache, entry.mtp_k.data(), kv_elems * sizeof(bf16_t));
            std::memcpy(mtp_v_cache, entry.mtp_v.data(), kv_elems * sizeof(bf16_t));
            std::memcpy(mtp_idx_k_cache, entry.mtp_idx_k.data(), ik_elems * sizeof(bf16_t));
            std::memcpy(last_backbone_hidden, entry.last_backbone_hidden.data(), hc_elems * sizeof(bf16_t));
            mtp_seq_len = entry.mtp_seq_len;
            mtp_pooled_blocks = 0;  // mtp_seq_len <= 512 < 2048 sparse threshold
            mtp_pending_fill = false;
            mtp_warm_seq_pos = seq_len;
        }
    }
    suffix_index.reset();
    suffix_index.append_tokens(entry.tokens.data(), static_cast<int>(entry.tokens.size()));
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
    mtp_pending_fill = false;
    mtp_pending_fill_tok = 0;
    mtp_pending_fill_pos = 0;
    mtp_warm_seq_pos = -1;
    mtp_acc_ema = 0.65f;
    suffix_index.reset();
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
    add(kMaxMultiVerifyRows, sizeof(int32_t));                // d_mtp_top2_
    add(kMaxMultiVerifyRows, sizeof(float));                  // d_mtp_margins_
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
        // Zero-backbone-replay stashes (1-way MTP / Suffix Lookup, K <= 8)
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(lin_i) * kMaxMtpDraft * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(kMaxMtpDraft) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(kMaxMtpDraft) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(qsa_i) * 16ULL * cfg.indexer_head_dim, sizeof(bf16_t));
        add(8ULL * static_cast<size_t>(cfg.indexer_head_dim), sizeof(bf16_t));  // d_tree_pk_new_
        // Multi-way batched MTP / Multi-Suffix-K commit stashes (M <= 16, ZERO GDN backup!)
        add(static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.gdn_conv_dim(), sizeof(bf16_t));
        add(static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.linear_num_value_heads, sizeof(float));
        add(static_cast<size_t>(kMaxMultiVerifyRows) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(kMaxMultiVerifyRows) * HC, sizeof(bf16_t));
        add(static_cast<size_t>(qsa_i) * kMaxMultiWays * 12ULL * cfg.indexer_head_dim, sizeof(bf16_t));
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
    d_mtp_top2_ = bump_alloc<int32_t>(p, kMaxMultiVerifyRows);
    d_mtp_margins_ = bump_alloc<float>(p, kMaxMultiVerifyRows);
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
        d_mtp_stash_qsa_ik_ = bump_alloc<bf16_t>(p, static_cast<size_t>(qsa_i) * 16ULL * cfg.indexer_head_dim);
        d_tree_pk_new_ = bump_alloc<bf16_t>(p, 8ULL * static_cast<size_t>(cfg.indexer_head_dim));
        d_multi_mtp_gdn_qkv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.gdn_conv_dim());
        d_multi_mtp_gdn_conv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.gdn_conv_dim());
        d_multi_mtp_gdn_g_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.linear_num_value_heads);
        d_multi_mtp_gdn_beta_ = bump_alloc<float>(p, static_cast<size_t>(lin_i) * kMaxMultiVerifyRows * cfg.linear_num_value_heads);
        d_multi_mtp_ple_gated_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMultiVerifyRows) * HC);
        d_multi_mtp_ple_nconv_ = bump_alloc<bf16_t>(p, static_cast<size_t>(kMaxMultiVerifyRows) * HC);
        d_multi_mtp_qsa_tail_ = bump_alloc<bf16_t>(p, static_cast<size_t>(qsa_i) * kMaxMultiWays * 12ULL * cfg.indexer_head_dim);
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
                                       bool mtp_stash,
                                       bool zero_backup_verify) {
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
    const bool zb_verify = zero_backup_verify && (stash_k > 0);
    const size_t stash_row_off = zb_verify ? 1ULL : 0ULL;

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
                const size_t hc = static_cast<size_t>(cfg.hc_hidden_size());
                const size_t bytes = static_cast<size_t>(stash_k) * hc * sizeof(bf16_t);
                (void)metal_copy_d2d_async(d_mtp_stash_ple_gated_, d_ple_gated_ + stash_row_off * hc, bytes);
                (void)metal_copy_d2d_async(d_mtp_stash_ple_nconv_, d_ple_nconv_ + stash_row_off * hc, bytes);
            }
            if (zb_verify) {
                op_ple_dilated_conv_add_verify_k(d_hyper_, state.ple_conv_state, d_ple_gated_, d_ple_nconv_,
                                                 w_->ple.conv1d_w, T, cfg.hc_hidden_size(),
                                                 cfg.ple_conv_kernel_size, cfg.ngram_size);
            } else {
                op_ple_dilated_conv_add(d_hyper_, state.ple_conv_state, d_ple_gated_, d_ple_nconv_,
                                        w_->ple.conv1d_w, T, cfg.hc_hidden_size(),
                                        cfg.ple_conv_kernel_size, cfg.ngram_size);
            }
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
                    if (T == 1 || (HloConfig::get().use_p5_elem_fusions && stash_k == 0 && !zb_verify)) {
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
                    qkv_ptr + stash_row_off * cdim, static_cast<size_t>(stash_k) * cdim * sizeof(bf16_t));
            }
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                if (zb_verify) {
                    op_gdn_conv_silu_verify_k(d_conv_out_, state.gdn_conv_state[g_idx], qkv_ptr,
                                              lw.gdn.conv1d_w, T, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                } else {
                    op_gdn_conv_silu(d_conv_out_, state.gdn_conv_state[g_idx], qkv_ptr,
                                     lw.gdn.conv1d_w, T, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim,
                                     gdn_fused_stride);
                }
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
                    d_conv_out_ + stash_row_off * cdim, static_cast<size_t>(stash_k) * cdim * sizeof(bf16_t));
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                    d_g_ + stash_row_off * hv, static_cast<size_t>(stash_k) * hv * sizeof(float));
                (void)metal_copy_d2d_async(
                    d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                    d_beta_ + stash_row_off * hv, static_cast<size_t>(stash_k) * hv * sizeof(float));
            }
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                if (zb_verify) {
                    op_gdn_recurrence_verify_k(d_y_or_gate_, state.gdn_ssm_state[g_idx], d_conv_out_, d_g_, d_beta_,
                                               T, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                               cfg.linear_num_value_heads, cfg.linear_value_head_dim);
                } else {
                    op_gdn_recurrence(d_y_or_gate_, state.gdn_ssm_state[g_idx], d_conv_out_, d_g_, d_beta_,
                                      T, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                      cfg.linear_num_value_heads, cfg.linear_value_head_dim);
                }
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
                        const int ik_rows = (pos0 & 3) + T;
                        (void)metal_copy_d2d_async(
                            d_mtp_stash_qsa_ik_ + static_cast<size_t>(q_idx) * 16ULL * cfg.indexer_head_dim,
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
                    } else if (T <= kMaxMultiVerifyRows && HloConfig::get().use_spec_verify_splitk_qsa) {
                        int kv_len_arr[kMaxMultiVerifyRows] = {0};
                        int use_sparse_arr[kMaxMultiVerifyRows] = {0};
                        for (int t = 0; t < T; ++t) {
                            kv_len_arr[t] = pos0 + t + 1;
                            use_sparse_arr[t] =
                                ((kv_len_arr[t] / cfg.indexer_compress_ratio) > cfg.indexer_block_topk()) ? 1 : 0;
                        }
                        op_qsa_decode_attn_paged_multi(d_attn_out_, d_qsa_part_o_, d_qsa_part_ml_,
                                                       d_z_or_q_, d_y_or_gate_,
                                                       pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                                       state.d_block_table, 0, d_sel_blocks_,
                                                       kv_len_arr, use_sparse_arr, T,
                                                       cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                                       cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
                        HloCounters::get().spec_verify_splitk_hits.fetch_add(1, std::memory_order_relaxed);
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
        const int rows = std::clamp(logits_rows, 1, std::min(T, kMaxMultiVerifyRows));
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
                          int lookahead_T,
                          bool warm_mtp_kv) {
    if (!w_ || !tokens || num_tokens <= 0) {
        if (err) *err = "invalid prefill arguments";
        return false;
    }
    const int chunk_max = std::max(1, rcfg_.max_prefill_chunk);
    const bool do_warm_mtp = (compute_logits || warm_mtp_kv) &&
                             HloConfig::get().use_spec_mtp_prefill &&
                             w_->mtp.present && rcfg_.enable_mtp &&
                             state.mtp_k_cache != nullptr;
    const size_t HC = static_cast<size_t>(w_->cfg.hc_hidden_size());
    const int prefill_start_seq = state.seq_len;
    const bool can_warm_cont =
        do_warm_mtp && state.last_backbone_hidden != nullptr &&
        state.mtp_seq_len > 0 && !state.mtp_pending_fill &&
        state.mtp_warm_seq_pos == prefill_start_seq &&
        num_tokens <= chunk_max && num_tokens <= 256 &&
        (state.mtp_seq_len + num_tokens + 16 < state.mtp_max_seq_len) &&
        (compute_logits || (state.mtp_seq_len + num_tokens <= 512));
    std::vector<bf16_t> prev_last_hidden;
    if (can_warm_cont) {
        prev_last_hidden.assign(state.last_backbone_hidden, state.last_backbone_hidden + HC);
    }

    int offset = 0;
    int last_chunk = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(chunk_max, num_tokens - offset);
        const bool is_last = (offset + chunk == num_tokens);
        last_chunk = chunk;
        if (!forward_chunk_single(state, tokens + offset, chunk,
                                  compute_logits && is_last, 1,
                                  is_last && (compute_logits || do_warm_mtp), err)) {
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
    state.suffix_index.append_tokens(tokens, num_tokens);
    if (compute_logits) {
        if (out_next_token) {
            if (sp && sp->needs_host_sampling()) {
                *out_next_token = sample_logits_host(
                    d_logits_, w_->cfg.vocab_size, *sp,
                    static_cast<uint64_t>(state.seq_len) + 0x9E3779B97F4A7C15ULL, nullptr);
            } else {
                *out_next_token = d_argmax_[0];
            }
            state.suffix_index.mark_vocab_token(*out_next_token);
        }
        if (out_last_logits) {
            out_last_logits->resize(w_->cfg.vocab_size);
            std::memcpy(out_last_logits->data(), d_logits_, static_cast<size_t>(w_->cfg.vocab_size) * sizeof(float));
        }
    }
    // Warm MTP Layer-0 QSA KV cache from prompt tail OR seamlessly continue restored warm-MTP checkpoint!
    if (do_warm_mtp) {
        if (can_warm_cont) {
            std::memcpy(d_ple_keys_, prev_last_hidden.data(), HC * sizeof(bf16_t));
            std::memcpy(d_tokens_, tokens, static_cast<size_t>(num_tokens) * sizeof(int32_t));
            metal_begin_step_batch();
            encode_mtp_kv_fill_batch(state, d_ple_keys_, d_hyper_, num_tokens);
            metal_end_step_batch();
            if (!metal_sync(err)) return false;
            state.mtp_pending_fill = false;
            state.mtp_warm_seq_pos = state.seq_len;
        } else {
            state.mtp_seq_len = 0;
            state.mtp_pooled_blocks = 0;
            state.mtp_pending_fill = false;
            state.mtp_warm_seq_pos = -1;
            if (last_chunk >= 2) {
                const int mtp_room = state.mtp_max_seq_len - 16;
                const int warm_n = std::min(last_chunk - 1, std::min(128, mtp_room));
                if (warm_n >= 1) {
                    const int tok_start = num_tokens - warm_n;
                    const int hid_start = last_chunk - 1 - warm_n;
                    std::memcpy(d_tokens_, tokens + tok_start, static_cast<size_t>(warm_n) * sizeof(int32_t));
                    metal_begin_step_batch();
                    encode_mtp_kv_fill_batch(state, nullptr, d_hyper_ + static_cast<size_t>(hid_start) * HC, warm_n);
                    metal_end_step_batch();
                    if (!metal_sync(err)) return false;
                    state.mtp_pending_fill = false;
                    state.mtp_warm_seq_pos = state.seq_len;
                }
            }
        }
    } else if (state.mtp_warm_seq_pos >= 0 && state.mtp_warm_seq_pos != state.seq_len) {
        state.mtp_warm_seq_pos = -1;
    }
    return true;
}

void Qwen4Runner::encode_mtp_kv_fill_batch(Qwen4StreamState& state,
                                           const bf16_t* first_hidden,
                                           const bf16_t* rest_hiddens,
                                           int count) {
    if (count <= 0 || !w_ || !w_->mtp.present || !state.mtp_k_cache) return;
    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const auto& lw = mtp.layer0;
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const int q_cols = 2 * cfg.num_attention_heads * cfg.head_dim;
    const int kv_cols = cfg.num_key_value_heads * cfg.head_dim;
    const int idx_cols = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim;

    int done = 0;
    while (done < count) {
        const int B = std::min(count - done, kMaxMultiWays);
        if (state.mtp_seq_len + B > state.mtp_max_seq_len) break;
        if (done == 0 && first_hidden != nullptr) {
            (void)metal_copy_d2d_async(d_mtp_hyper_, first_hidden, HC * sizeof(bf16_t));
            if (B > 1 && rest_hiddens != nullptr) {
                (void)metal_copy_d2d_async(d_mtp_hyper_ + HC, rest_hiddens,
                                           static_cast<size_t>(B - 1) * HC * sizeof(bf16_t));
            }
        } else {
            const int rest_off = (first_hidden != nullptr) ? (done - 1) : done;
            (void)metal_copy_d2d_async(d_mtp_hyper_, rest_hiddens + static_cast<size_t>(rest_off) * HC,
                                       static_cast<size_t>(B) * HC * sizeof(bf16_t));
        }

        op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, B, 1, done);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, B, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, B, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, B, false);
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, B * cfg.hc_count, false);
        op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, B, cfg.hc_count, cfg.hidden_size);
        run_hc_block(lw.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, B);

        const bf16_t* mqp = d_qkv_;
        const bf16_t* mkp = d_a_or_k_;
        const bf16_t* mvp = d_b_or_v_;
        const bf16_t* mip = d_idx_qk_;
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, B, false);
            if (B == 1) {
                mqp = d_proj_fused_;
                mkp = mqp + q_cols;
                mvp = mkp + kv_cols;
                mip = mvp + kv_cols;
            } else {
                op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, B,
                               q_cols, kv_cols, kv_cols, idx_cols);
            }
        } else {
            op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, B, false);
            op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, B, false);
            op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, B, false);
            op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, B, false);
        }

        const int fill_pos = state.mtp_seq_len;
        op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                        state.mtp_k_cache, state.mtp_v_cache,
                        d_idx_q_, state.mtp_idx_k_cache,
                        mqp, mkp, mvp, mip,
                        lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                        B, fill_pos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                        cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.mtp_rope_theta, cfg.rms_norm_eps);
        state.mtp_seq_len = fill_pos + B;
        const int m_comp = state.mtp_seq_len / cfg.indexer_compress_ratio;
        if (m_comp > cfg.indexer_block_topk() && state.mtp_pooled_blocks < m_comp) {
            op_qsa_pool_index_keys(state.mtp_pooled_k, state.mtp_idx_k_cache,
                                   lw.qsa.index_k_norm, state.mtp_pooled_blocks,
                                   m_comp - state.mtp_pooled_blocks,
                                   cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                   cfg.mtp_rope_theta, cfg.rms_norm_eps);
            state.mtp_pooled_blocks = m_comp;
        }
        done += B;
    }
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
    state.mtp_pending_fill = false;
    const double t2 = do_time ? runner_now_ms() : 0.0;
    if (do_time) {
        std::fprintf(stderr, "[TIMING decode pos=%d] fwd=%.2f ms sync=%.2f ms total=%.2f ms\n",
                     state.seq_len, t1 - t0, t2 - t1, t2 - t0);
    }

    state.suffix_index.append_token(token_id);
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
        state.suffix_index.mark_vocab_token(*out_next_token);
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
        items[s].state->mtp_pending_fill = false;
        if (items[s].state->last_backbone_hidden) {
            std::memcpy(items[s].state->last_backbone_hidden,
                        d_hyper_ + static_cast<size_t>(s) * HC,
                        HC * sizeof(bf16_t));
        }
        items[s].state->seq_len += 1;
        items[s].state->suffix_index.append_token(items[s].token_id);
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
            items[s].state->suffix_index.mark_vocab_token(*items[s].out_next_token);
        }
    }
    return true;
}

namespace {

uint64_t active_chunks_mask_from_blocks(const uint64_t* blocks, int vocab_size) {
    // Core 64K BPE tokens (chunks 0..15) + Qwen4 special tokens (chunk 60 = 245760..248319),
    // plus any 4K chunk containing a prompt or generated token tracked in active_vocab_blocks().
    uint64_t mask = 0xFFFFULL | (1ULL << 60);
    if (!blocks) return mask;
    const int max_chunks = std::min(64, (vocab_size + 4095) / 4096);
    for (int c = 0; c < max_chunks; ++c) {
        const uint64_t w = blocks[c >> 1];
        const uint32_t half = (c & 1) ? static_cast<uint32_t>(w >> 32)
                                      : static_cast<uint32_t>(w & 0xFFFFFFFFULL);
        if (half != 0u) {
            mask |= (1ULL << c);
        }
    }
    return mask;
}

int build_active_vocab_chunks(uint64_t mask, int vocab_size, int32_t out_chunks[64]) {
    int n = 0;
    const int max_chunks = (vocab_size + 4095) / 4096;
    const int lim = std::min(64, max_chunks);
    for (int c = 0; c < lim; ++c) {
        if ((mask >> c) & 1ULL) {
            out_chunks[n++] = c;
        }
    }
    // Fall back to full lm_head once >68% of vocabulary chunks are active.
    if (n <= 0 || n >= 42) return 0;
    return n;
}

}  // namespace

bool Qwen4Runner::mtp_decode_step(Qwen4StreamState& state,
                                  int32_t anchor_token,
                                  int draft_k,
                                  const SamplingParams& sp,
                                  std::vector<int32_t>& out_emitted_tokens,
                                  std::string* err,
                                  const std::unordered_map<int32_t, int>* token_counts,
                                  int max_spec_budget) {
    out_emitted_tokens.clear();
    const auto& hlo = HloConfig::get();
    const bool has_mtp_head = w_ && w_->mtp.present && rcfg_.enable_mtp && (state.mtp_k_cache != nullptr);
    const bool can_suffix = w_ && hlo.use_spec_suffix && (d_mtp_stash_gdn_qkv_ != nullptr);
    if (!w_ || (!has_mtp_head && !can_suffix) || draft_k <= 0) {
        int32_t tok = 0;
        if (!decode_step(state, anchor_token, sp, &tok, nullptr, err, token_counts)) return false;
        out_emitted_tokens.push_back(tok);
        return true;
    }

    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const int seq_room = state.max_seq_len - state.seq_len - 1;
    if (seq_room < 1) {
        int32_t tok = 0;
        if (!decode_step(state, anchor_token, sp, &tok, nullptr, err, token_counts)) return false;
        out_emitted_tokens.push_back(tok);
        return true;
    }

    // 1. Hybrid Draft Selection:
    //    (a) Zero-GPU-cost Suffix / N-gram Lookup (K <= spec_suffix_max_k <= 8) when prompt/context matches!
    //    (b) Otherwise fast Active-Chunk Native MTP (K = draft_k <= 4, single-CB chained for greedy!).
    std::vector<int32_t> drafts;
    std::vector<std::vector<float>> draft_probs;  // populated only for stochastic MTP rejection sampling
    bool used_suffix = false;
    int matched_ng = 0;
    int mtp_pos_saved = state.mtp_seq_len;
    const int mtp_pooled_saved = state.mtp_pooled_blocks;

    if (state.mtp_pending_fill &&
        (state.mtp_pending_fill_hidden == nullptr ||
         state.mtp_pending_fill_pos != state.mtp_seq_len ||
         state.mtp_pending_fill_pos < 0 ||
         state.mtp_pending_fill_pos + 4 >= state.mtp_max_seq_len)) {
        state.mtp_pending_fill = false;
    }

    if (can_suffix) {
        int suf_cap = std::min(hlo.spec_suffix_max_k, std::min(kMaxMtpDraft, seq_room));
        if (max_spec_budget > 0) suf_cap = std::min(suf_cap, max_spec_budget);
        if (suf_cap >= 1) {
            const int got = state.suffix_index.draft(
                anchor_token, suf_cap, hlo.spec_suffix_min_ngram, drafts, false, &matched_ng);
            const int min_use = has_mtp_head ? 2 : 1;
            if (got >= min_use) {
                // For lower-confidence 3-gram matches, cap K<=4 so verify stays on ultra-fast
                // M<=5 2-row/sg GEMV (0.98x M=1 latency -> zero downside if a 3-gram misses!).
                if (matched_ng <= 3 && drafts.size() > 4) {
                    drafts.resize(4);
                }
                used_suffix = true;
                if (!hlo.use_spec_mtp_prefill) {
                    state.mtp_seq_len = 0;
                    state.mtp_pooled_blocks = 0;
                    state.mtp_pending_fill = false;
                }
            } else {
                drafts.clear();
                matched_ng = 0;
            }
        }
    }

    if (!used_suffix) {
        if (has_mtp_head && hlo.use_spec_tree_mtp && hlo.use_spec_zero_backup &&
            !sp.needs_host_sampling() && state.is_paged() && draft_k >= 2 &&
            d_mtp_stash_gdn_qkv_ != nullptr && d_tree_pk_new_ != nullptr) {
            const int tree_mode = hlo.spec_tree_mode;
            const int tree_T = (tree_mode == 1) ? 4 : ((tree_mode == 3) ? 5 : 6);
            const int need_depth = (tree_mode == 2) ? 3 : 2;
            const int extra_fill = state.mtp_pending_fill ? 1 : 0;
            const int eff_budget = (max_spec_budget > 0) ? max_spec_budget : 8;
            if (state.seq_len + tree_T <= state.max_seq_len &&
                seq_room >= need_depth && eff_budget >= need_depth &&
                state.mtp_seq_len + extra_fill + 4 < state.mtp_max_seq_len &&
                state.ensure_pages_for(state.seq_len + tree_T, nullptr)) {
                return mtp_decode_step_tree(state, anchor_token, tree_mode, out_emitted_tokens, err);
            }
        }
        if (!has_mtp_head) {
            int32_t tok = 0;
            if (!decode_step(state, anchor_token, sp, &tok, nullptr, err, token_counts)) return false;
            out_emitted_tokens.push_back(tok);
            return true;
        }
        int K_mtp = std::clamp(draft_k, 1, 4);
        K_mtp = std::min(K_mtp, seq_room);
        if (max_spec_budget > 0) K_mtp = std::min(K_mtp, max_spec_budget);
        const int extra_fill = state.mtp_pending_fill ? 1 : 0;
        if (K_mtp < 1 || state.mtp_seq_len + extra_fill + K_mtp + 1 > state.mtp_max_seq_len) {
            int32_t tok = 0;
            if (!decode_step(state, anchor_token, sp, &tok, nullptr, err, token_counts)) return false;
            out_emitted_tokens.push_back(tok);
            return true;
        }
        drafts.assign(static_cast<size_t>(K_mtp), 0);

        int32_t active_chunks[64] = {0};
        const int num_chunks = hlo.use_mtp_shortlist
            ? build_active_vocab_chunks(
                  active_chunks_mask_from_blocks(state.suffix_index.active_vocab_blocks(), cfg.vocab_size),
                  cfg.vocab_size, active_chunks)
            : 0;
        const int shortlist_v = num_chunks * 4096;

        auto encode_mtp_kv_fill = [&](int fill_pos, int32_t fill_tok_idx_in_dtokens, bf16_t* hid_buf) {
            op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, 1, 1, fill_tok_idx_in_dtokens);
            op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, 1, cfg.hidden_size, cfg.rms_norm_eps);
            op_rmsnorm(d_mtp_hid_norm_, hid_buf, mtp.pre_fc_norm_hidden, 1, cfg.hc_hidden_size(), cfg.rms_norm_eps);
            op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, 1, false);
            op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, cfg.hc_count, false);
            op_mtp_fuse_add(hid_buf, d_mtp_proj_e_, d_mtp_proj_h_, 1, cfg.hc_count, cfg.hidden_size);
            const auto& lw = mtp.layer0;
            run_hc_block(lw.attn_hc, hid_buf, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, 1);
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
        };

        auto encode_mtp_draft_one = [&](const int32_t* tok_buf, int tok_off, int mpos, int out_argmax_idx,
                                        bool record_margin = false) {
            op_embed_gather(d_mtp_emb_, tok_buf, w_->embed_tokens, 1, 1, tok_off);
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
            if (num_chunks > 0) {
                op_linear_chunks_f32(d_logits_, d_mixed_, w_->lm_head, 1, active_chunks, num_chunks);
                if (record_margin) {
                    op_top2_margin_indexed(d_argmax_, d_mtp_top2_, d_mtp_margins_, out_argmax_idx,
                                           d_argmax_pv_, d_argmax_pi_, d_logits_, 1, shortlist_v,
                                           active_chunks, num_chunks);
                } else {
                    op_argmax_indexed(d_argmax_, out_argmax_idx, d_argmax_pv_, d_argmax_pi_,
                                      d_logits_, 1, shortlist_v, active_chunks, num_chunks);
                }
            } else {
                op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, 1, true);
                if (record_margin) {
                    op_top2_margin_indexed(d_argmax_, d_mtp_top2_, d_mtp_margins_, out_argmax_idx,
                                           d_argmax_pv_, d_argmax_pi_, d_logits_, 1, cfg.vocab_size,
                                           nullptr, 0);
                } else {
                    op_argmax_indexed(d_argmax_, out_argmax_idx, d_argmax_pv_, d_argmax_pi_,
                                      d_logits_, 1, cfg.vocab_size, nullptr, 0);
                }
            }
        };

        std::memcpy(d_mtp_hyper_, state.last_backbone_hidden, HC * sizeof(bf16_t));
        const bool do_pending_fill =
            state.mtp_pending_fill &&
            (state.mtp_pending_fill_hidden != nullptr) &&
            (state.mtp_pending_fill_pos == state.mtp_seq_len) &&
            (state.mtp_pending_fill_pos >= 0) &&
            (state.mtp_pending_fill_pos + 4 < state.mtp_max_seq_len);
        state.mtp_pending_fill = false;
        if (do_pending_fill) {
            std::memcpy(d_mtp_hyper_ + HC, state.mtp_pending_fill_hidden, HC * sizeof(bf16_t));
            d_tokens_[1] = state.mtp_pending_fill_tok;
        }

        if (!sp.needs_host_sampling() && hlo.use_spec_single_cb_draft) {
            const int mtp_room_after_pf = state.mtp_max_seq_len - (state.mtp_seq_len + (do_pending_fill ? 1 : 0)) - 2;
            int max_adapt_k = std::min({kMaxMtpDraft, seq_room, mtp_room_after_pf});
            if (max_spec_budget > 0) max_adapt_k = std::min(max_adapt_k, max_spec_budget);
            const bool use_adapt = hlo.use_spec_adapt_depth && (K_mtp >= 3) && (max_adapt_k >= 3);

            d_tokens_[0] = anchor_token;
            if (use_adapt) {
                // Wave M1: Confidence-Gated Adaptive Depth / ADAPT-TREE!
                // Phase 1A: Single-CB L1=3 draft recording top1, top2, and logit margins.
                constexpr int L1 = 3;
                metal_begin_step_batch();
                if (do_pending_fill) {
                    encode_mtp_kv_fill(state.mtp_pending_fill_pos, 1, d_mtp_hyper_ + HC);
                    state.mtp_seq_len = state.mtp_pending_fill_pos + 1;
                }
                mtp_pos_saved = state.mtp_seq_len;
                for (int d = 0; d < L1; ++d) {
                    const int32_t* tok_src = (d == 0) ? d_tokens_ : d_argmax_;
                    const int tok_off = (d == 0) ? 0 : (d - 1);
                    encode_mtp_draft_one(tok_src, tok_off, mtp_pos_saved + d, d, true);
                }
                metal_end_step_batch();
                if (!metal_sync(err)) return false;

                const float m0 = d_mtp_margins_[0];
                const float m1 = d_mtp_margins_[1];
                const float m2 = d_mtp_margins_[2];
                const float min_m = std::min({m0, m1, m2});
                const int32_t d0 = d_argmax_[0];
                const int32_t d1 = d_argmax_[1];
                const int32_t d2 = d_argmax_[2];
                const int32_t alt0 = d_mtp_top2_[0];

                // Tier 0 Free-Leaf Tree: uncertain step-0 -> verify 5-node tree with ZERO extra MTP steps!
                if (hlo.use_spec_adapt_free_tree && m0 < hlo.spec_adapt_t_tree &&
                    alt0 != d0 && state.is_paged() && hlo.use_spec_zero_backup &&
                    d_tree_pk_new_ != nullptr && (state.seq_len + 5 <= state.max_seq_len) &&
                    state.ensure_pages_for(state.seq_len + 5, nullptr)) {
                    const int32_t tree_toks[5] = {anchor_token, d0, d1, d2, alt0};
                    const int parent[5] = {-1, 0, 1, 2, 0};
                    const int depth[5] = {0, 1, 2, 3, 1};
                    const int anc_slots[5][4] = {
                        {0, 0, 0, 0},
                        {0, 1, 0, 0},
                        {0, 1, 2, 0},
                        {0, 1, 2, 3},
                        {0, 4, 0, 0},
                    };
                    HloCounters::get().spec_adapt_tier0_tree.fetch_add(1, std::memory_order_relaxed);
                    return verify_and_commit_tree_single(state, mtp_pos_saved, 3, 5,
                                                         tree_toks, parent, depth, anc_slots,
                                                         out_emitted_tokens, err);
                }

                // Confidence-gated linear extension (Tier 1: K=5 M=6 @ 1.05x; Tier 2: K=high_k M<=8)
                int K_target = L1;
                int tier = 0;
                if (min_m >= hlo.spec_adapt_t_high && max_adapt_k >= 4) {
                    K_target = std::min(max_adapt_k, std::clamp(hlo.spec_adapt_high_k, 4, kMaxMtpDraft));
                    tier = 2;
                } else if (min_m >= hlo.spec_adapt_t_med && max_adapt_k >= 4) {
                    K_target = std::min(max_adapt_k, 5);
                    tier = 1;
                }
                if (K_target > L1 && state.is_paged()) {
                    while (K_target > L1 && !state.ensure_pages_for(state.seq_len + K_target + 1, nullptr)) {
                        --K_target;
                    }
                    if (K_target == L1) tier = 0;
                }
                if (tier == 2) {
                    HloCounters::get().spec_adapt_tier2_high.fetch_add(1, std::memory_order_relaxed);
                } else if (tier == 1) {
                    HloCounters::get().spec_adapt_tier1_med.fetch_add(1, std::memory_order_relaxed);
                } else {
                    HloCounters::get().spec_adapt_tier0_lin.fetch_add(1, std::memory_order_relaxed);
                }

                if (K_target > L1) {
                    // Phase 1B: Continue directly from warm d_mtp_hyper_ + d_argmax_[2] in ONE CB!
                    metal_begin_step_batch();
                    for (int d = L1; d < K_target; ++d) {
                        encode_mtp_draft_one(d_argmax_, d - 1, mtp_pos_saved + d, d, false);
                    }
                    metal_end_step_batch();
                    if (!metal_sync(err)) return false;
                }
                state.mtp_seq_len = mtp_pos_saved + K_target;
                drafts.resize(static_cast<size_t>(K_target));
                for (int d = 0; d < K_target; ++d) drafts[static_cast<size_t>(d)] = d_argmax_[d];
            } else {
                // Greedy Single-CB Chained Draft: ALL K drafts in ONE command buffer, ZERO mid-draft sync!
                metal_begin_step_batch();
                if (do_pending_fill) {
                    encode_mtp_kv_fill(state.mtp_pending_fill_pos, 1, d_mtp_hyper_ + HC);
                    state.mtp_seq_len = state.mtp_pending_fill_pos + 1;
                }
                mtp_pos_saved = state.mtp_seq_len;
                for (int d = 0; d < K_mtp; ++d) {
                    const int32_t* tok_src = (d == 0) ? d_tokens_ : d_argmax_;
                    const int tok_off = (d == 0) ? 0 : (d - 1);
                    encode_mtp_draft_one(tok_src, tok_off, mtp_pos_saved + d, d, false);
                }
                metal_end_step_batch();
                if (!metal_sync(err)) return false;

                state.mtp_seq_len = mtp_pos_saved + K_mtp;
                for (int d = 0; d < K_mtp; ++d) drafts[static_cast<size_t>(d)] = d_argmax_[d];
            }
        } else {
            // Stochastic MTP Draft (exact q_d for lossless rejection sampling) OR legacy serial greedy draft.
            const bool need_q = sp.needs_host_sampling();
            if (need_q) draft_probs.resize(static_cast<size_t>(K_mtp));
            std::unordered_map<int32_t, int> draft_counts;
            if (need_q && sp.has_penalties() && token_counts != nullptr) {
                draft_counts = *token_counts;
            }
            int32_t cur_tok = anchor_token;
            for (int d = 0; d < K_mtp; ++d) {
                d_tokens_[0] = cur_tok;
                metal_begin_step_batch();
                if (d == 0 && do_pending_fill) {
                    encode_mtp_kv_fill(state.mtp_pending_fill_pos, 1, d_mtp_hyper_ + HC);
                    state.mtp_seq_len = state.mtp_pending_fill_pos + 1;
                }
                if (d == 0) mtp_pos_saved = state.mtp_seq_len;
                encode_mtp_draft_one(d_tokens_, 0, mtp_pos_saved + d, 0);
                metal_end_step_batch();
                if (!metal_sync(err)) return false;

                state.mtp_seq_len = mtp_pos_saved + d + 1;
                if (need_q) {
                    const std::unordered_map<int32_t, int>* dc_ptr =
                        (sp.has_penalties() && token_counts != nullptr) ? &draft_counts : nullptr;
                    if (num_chunks > 0) {
                        // Compute exact softmax distribution over active chunks and expand to full vocab vector.
                        std::vector<float> full_logits(static_cast<size_t>(cfg.vocab_size), -1e30f);
                        for (int ci = 0; ci < num_chunks; ++ci) {
                            const int base_v = active_chunks[ci] * 4096;
                            const int cnt = std::min(4096, cfg.vocab_size - base_v);
                            if (cnt > 0) {
                                std::memcpy(full_logits.data() + static_cast<size_t>(base_v),
                                            d_logits_ + static_cast<size_t>(ci) * 4096ULL,
                                            static_cast<size_t>(cnt) * sizeof(float));
                            }
                        }
                        compute_sampling_probs(full_logits.data(), cfg.vocab_size, sp, draft_probs[static_cast<size_t>(d)], dc_ptr);
                    } else {
                        compute_sampling_probs(d_logits_, cfg.vocab_size, sp, draft_probs[static_cast<size_t>(d)], dc_ptr);
                    }
                    const int32_t sampled = sample_from_probs_host(
                        draft_probs[static_cast<size_t>(d)], sp.seed,
                        static_cast<uint64_t>(state.seq_len + d + 1) ^ 0xD1B54A32D192ED03ULL);
                    drafts[static_cast<size_t>(d)] = sampled;
                    if (dc_ptr) draft_counts[sampled] += 1;
                    cur_tok = sampled;
                } else {
                    drafts[static_cast<size_t>(d)] = d_argmax_[0];
                    cur_tok = drafts[static_cast<size_t>(d)];
                }
            }
        }
    }

    const int K = static_cast<int>(drafts.size());
    const int base_seq_len = state.seq_len;
    const int64_t saved_ple_hist[2] = {state.ple_token_history[0], state.ple_token_history[1]};
    const int n_lin = cfg.num_linear_layers();
    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    const size_t ple_conv_bytes = static_cast<size_t>(cfg.ple_conv_state_len()) * HC * sizeof(bf16_t);
    const bool use_zb = hlo.use_spec_zero_backup && (d_mtp_stash_gdn_qkv_ != nullptr);

    // 2. Legacy backup ONLY when zero-backup Verify-K is explicitly disabled (QWEN4_SPEC_ZERO_BACKUP=0 / REF=1).
    if (!use_zb) {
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
    }

    // 3. Verify all K+1 tokens in ONE batched backbone sweep!
    std::vector<int32_t> verify_toks(static_cast<size_t>(K + 1));
    verify_toks[0] = anchor_token;
    for (int d = 0; d < K; ++d) verify_toks[static_cast<size_t>(d + 1)] = drafts[static_cast<size_t>(d)];

    if (!forward_chunk_single(state, verify_toks.data(), K + 1, true, K + 1, false, err, true, use_zb)) return false;
    if (!metal_sync(err)) return false;

    // 4. Exact Rule A Acceptance Verification (bit-exact greedy OR exact rejection sampling for temp>0 / penalties!)
    int accepted = 0;
    if (!sp.needs_host_sampling()) {
        for (int d = 0; d <= K; ++d) {
            const int32_t target_tok = d_argmax_[d];
            out_emitted_tokens.push_back(target_tok);
            if (d < K && target_tok == drafts[static_cast<size_t>(d)]) {
                ++accepted;
            } else {
                break;
            }
        }
    } else {
        std::unordered_map<int32_t, int> running_counts;
        const bool use_pen = sp.has_penalties() && (token_counts != nullptr);
        if (use_pen) running_counts = *token_counts;
        std::vector<float> target_probs;
        for (int d = 0; d <= K; ++d) {
            const float* row_logits = d_logits_ + static_cast<size_t>(d) * cfg.vocab_size;
            compute_sampling_probs(row_logits, cfg.vocab_size, sp, target_probs, use_pen ? &running_counts : nullptr);
            if (d < K) {
                const std::vector<float>* q_ptr =
                    (!draft_probs.empty() && static_cast<size_t>(d) < draft_probs.size())
                        ? &draft_probs[static_cast<size_t>(d)]
                        : nullptr;
                const SpecVerifyResult vr = speculative_verify_step_probs(
                    target_probs, q_ptr, drafts[static_cast<size_t>(d)],
                    sp.seed, static_cast<uint64_t>(base_seq_len + d + 1));
                out_emitted_tokens.push_back(vr.emitted_token);
                if (vr.accepted) {
                    ++accepted;
                    if (use_pen) running_counts[vr.emitted_token] += 1;
                } else {
                    break;
                }
            } else {
                const int32_t bonus = sample_from_probs_host(
                    target_probs, sp.seed, static_cast<uint64_t>(base_seq_len + K + 1));
                out_emitted_tokens.push_back(bonus);
            }
        }
    }

    if (used_suffix) {
        HloCounters::get().spec_suffix_rounds.fetch_add(1, std::memory_order_relaxed);
        HloCounters::get().spec_suffix_drafts.fetch_add(static_cast<uint64_t>(K), std::memory_order_relaxed);
        HloCounters::get().spec_suffix_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
    } else {
        HloCounters::get().spec_mtp_rounds.fetch_add(1, std::memory_order_relaxed);
        HloCounters::get().spec_mtp_drafts.fetch_add(static_cast<uint64_t>(K), std::memory_order_relaxed);
        HloCounters::get().spec_mtp_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
    }

    const int retained = accepted + 1;  // anchor + accepted drafts committed into backbone cache
    const bool valid_suffix_pending_fill =
        state.mtp_pending_fill &&
        (state.mtp_pending_fill_hidden != nullptr) &&
        (state.mtp_pending_fill_pos == state.mtp_seq_len) &&
        (state.mtp_pending_fill_pos >= 0);
    const bool preserve_mtp_kv_on_suffix =
        used_suffix && has_mtp_head && hlo.use_spec_mtp_prefill &&
        state.last_backbone_hidden != nullptr &&
        (state.mtp_seq_len + retained + (valid_suffix_pending_fill ? 1 : 0) + 4 < state.mtp_max_seq_len);
    int suffix_fill_count = 0;
    if (preserve_mtp_kv_on_suffix) {
        // Stage all MTP KV fill hidden rows into d_ple_keys_ ([M_max, HC], completely unused here!)
        // and tokens into suffix_fill_toks BEFORE updating state.last_backbone_hidden.
        int off = 0;
        if (valid_suffix_pending_fill) {
            std::memcpy(d_ple_keys_ + static_cast<size_t>(off) * HC, state.mtp_pending_fill_hidden, HC * sizeof(bf16_t));
            d_tokens_[off] = state.mtp_pending_fill_tok;
            ++off;
        }
        state.mtp_pending_fill = false;
        std::memcpy(d_ple_keys_ + static_cast<size_t>(off) * HC, state.last_backbone_hidden, HC * sizeof(bf16_t));
        d_tokens_[off] = verify_toks[0];
        ++off;
        for (int r = 1; r < retained; ++r) {
            std::memcpy(d_ple_keys_ + static_cast<size_t>(off) * HC,
                        d_hyper_ + static_cast<size_t>(r - 1) * HC, HC * sizeof(bf16_t));
            d_tokens_[off] = verify_toks[static_cast<size_t>(r)];
            ++off;
        }
        suffix_fill_count = off;
    } else if (used_suffix) {
        state.mtp_seq_len = 0;
        state.mtp_pooled_blocks = 0;
        state.mtp_pending_fill = false;
    }
    // Capture exact backbone pre-mixer hidden for row (retained - 1) for next MTP step!
    std::memcpy(state.last_backbone_hidden,
                d_hyper_ + static_cast<size_t>(retained - 1) * HC,
                HC * sizeof(bf16_t));

    // Keep incremental suffix index & active vocab chunks synchronized with committed sequence!
    state.suffix_index.append_tokens(verify_toks.data(), retained);
    state.suffix_index.note_round_outcome(used_suffix, matched_ng, accepted);
    if (!out_emitted_tokens.empty()) {
        state.suffix_index.mark_vocab_token(out_emitted_tokens.back());
    }

    // Update MTP KV bookkeeping (lazy catchup when !used_suffix && accepted == K -> ZERO extra sync!).
    if (!used_suffix) {
        if (accepted == K) {
            state.mtp_seq_len = mtp_pos_saved + K;
            state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
            if (state.mtp_pending_fill_hidden) {
                std::memcpy(state.mtp_pending_fill_hidden,
                            d_hyper_ + static_cast<size_t>(K - 1) * HC, HC * sizeof(bf16_t));
                state.mtp_pending_fill_tok = drafts[static_cast<size_t>(K - 1)];
                state.mtp_pending_fill_pos = mtp_pos_saved + K;
                state.mtp_pending_fill = true;
            }
        } else {
            state.mtp_seq_len = mtp_pos_saved + retained;
            state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
            state.mtp_pending_fill = false;
        }
    }
    (void)mtp_pooled_saved;

    // 5. Commit / Rollback recurrent & paged KV metadata!
    state.seq_len = base_seq_len + retained;
    state.ple_token_history[0] = saved_ple_hist[0];
    state.ple_token_history[1] = saved_ple_hist[1];
    for (int r = 0; r < retained; ++r) {
        state.ple_token_history[0] = state.ple_token_history[1];
        state.ple_token_history[1] = verify_toks[static_cast<size_t>(r)];
    }
    for (size_t q = 0; q < state.qsa_pooled_blocks.size(); ++q) {
        state.qsa_pooled_blocks[q] = std::min(state.qsa_pooled_blocks[q], state.seq_len / cfg.indexer_compress_ratio);
    }
    if (state.is_paged() && retained < K + 1) {
        const int total_raw = (base_seq_len & 3) + retained;
        const int tail_start = (total_raw / 4) * 4;
        const int new_tail_len = total_raw - tail_start;
        if (new_tail_len > 0) {
            const size_t idim = static_cast<size_t>(cfg.indexer_head_dim);
            for (size_t q = 0; q < state.qsa_idx_tail.size(); ++q) {
                std::memcpy(state.qsa_idx_tail[q],
                            d_mtp_stash_qsa_ik_ + (q * 16ULL + static_cast<size_t>(tail_start)) * idim,
                            static_cast<size_t>(new_tail_len) * idim * sizeof(bf16_t));
            }
        }
        const int keep_pages = (state.seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
        if (static_cast<int>(state.pages.size()) > keep_pages) {
            std::vector<int32_t> extra(state.pages.begin() + keep_pages, state.pages.end());
            state.kv_pool->release_pages(extra);
            state.pages.resize(keep_pages);
        }
    }

    const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
    const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
    if (use_zb) {
        // Zero-Backup Verify-K: anchor (row 0) is ALREADY committed in-place!
        // accepted == 0 && suffix_fill_count == 0 -> ZERO GPU work!
        if (accepted > 0 || suffix_fill_count > 0) {
            metal_begin_step_batch();
            if (accepted > 0) {
                if (w_->ple.present && state.ple_conv_state) {
                    op_ple_dilated_conv_add(d_hyper_, state.ple_conv_state,
                                            d_mtp_stash_ple_gated_, d_mtp_stash_ple_nconv_,
                                            w_->ple.conv1d_w, accepted, cfg.hc_hidden_size(),
                                            cfg.ple_conv_kernel_size, cfg.ngram_size);
                }
                for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                    const auto& lw = w_->layers[li];
                    if (!lw.is_linear) continue;
                    const int g_idx = layer_to_linear_[li];
                    op_gdn_conv_silu(d_conv_out_, state.gdn_conv_state[g_idx],
                                     d_mtp_stash_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                                     lw.gdn.conv1d_w, accepted, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                    op_gdn_recurrence(d_y_or_gate_, state.gdn_ssm_state[g_idx],
                                      d_mtp_stash_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                                      d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                                      d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                                      accepted, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                      cfg.linear_num_value_heads, cfg.linear_value_head_dim);
                }
            }
            if (suffix_fill_count > 0) {
                encode_mtp_kv_fill_batch(state, nullptr, d_ple_keys_, suffix_fill_count);
            }
            metal_end_step_batch();
            if (!metal_sync(err)) return false;
        }
    } else if (retained < K + 1 || suffix_fill_count > 0) {
        // Legacy restore + replay path (when QWEN4_SPEC_ZERO_BACKUP=0 or QWEN4_REF=1)
        metal_begin_step_batch();
        if (retained < K + 1) {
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
        }
        if (suffix_fill_count > 0) {
            encode_mtp_kv_fill_batch(state, nullptr, d_ple_keys_, suffix_fill_count);
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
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

    // Wave M1: Dynamic Multi-Step 1207 MTP + Per-Stream Suffix for W=2..4 (W*(K+1) <= 16, zero-SRAM MoE)!
    {
        const auto& hlo = HloConfig::get();
        if (W >= 2 && W <= 4 && (hlo.use_spec_multi_mtp_k || (hlo.use_spec_suffix && hlo.use_spec_multi_suffix_k))) {
            const int cap_by_m = kMaxMultiVerifyRows / W - 1;
            int target_k = 1;
            if (hlo.use_spec_multi_mtp_k) {
                const int want_by_w = (W == 2) ? hlo.spec_multi_mtp_w2_k
                                    : (W == 3) ? hlo.spec_multi_mtp_w3_k
                                               : hlo.spec_multi_mtp_w4_k;
                target_k = std::min(want_by_w, cap_by_m);
            } else {
                target_k = std::min(hlo.spec_multi_suffix_max_k, cap_by_m);
            }
            for (int s = 0; s < W; ++s) {
                auto* st = items[s].state;
                const int room = st->max_seq_len - st->seq_len - 1;
                target_k = std::min(target_k, room);
                if (items[s].max_draft_k > 0) {
                    target_k = std::min(target_k, items[s].max_draft_k);
                }
            }
            if (target_k >= 2) {
                bool suf_hit[kMaxMultiWays] = {};
                int32_t suf_drafts[kMaxMultiWays][8] = {};
                int min_suf_got = target_k;
                bool all_suf_k2 = hlo.use_spec_suffix;
                std::vector<int32_t> sd;
                if (hlo.use_spec_suffix) {
                    for (int s = 0; s < W; ++s) {
                        int mng = 0;
                        const int got = items[s].state->suffix_index.draft(
                            items[s].anchor_token, target_k,
                            std::max(4, hlo.spec_suffix_min_ngram), sd, false, &mng);
                        if (got >= 2 && mng >= 4) {
                            min_suf_got = std::min(min_suf_got, got);
                            for (int d = 0; d < got && d < 8; ++d) {
                                suf_drafts[s][d] = sd[static_cast<size_t>(d)];
                            }
                            if (got >= target_k) suf_hit[s] = true;
                        } else {
                            all_suf_k2 = false;
                        }
                    }
                }
                bool all_suf_full = all_suf_k2 && (min_suf_got >= target_k);
                int run_k = target_k;
                if (!hlo.use_spec_multi_mtp_k) {
                    // Legacy suffix-only multi-K mode
                    if (all_suf_k2 && min_suf_got >= 2) {
                        run_k = min_suf_got;
                        all_suf_full = true;
                        for (int s = 0; s < W; ++s) suf_hit[s] = true;
                    } else {
                        run_k = 1;
                    }
                } else if (!all_suf_full) {
                    // Coupon-collector-aware dynamic K scaling for M4 Pro 256-expert MoE:
                    //  - Stochastic streams (temp>0/penalties) need serial GPU sync + 248K CPU softmax per step,
                    //    so stay on fast K=1 unless all_suf_k2 (zero GPU draft cost).
                    //  - Greedy W=2..4 scales K by unbiased step-0 acceptance EMA (acc >= 1, identical across K=1..5,
                    //    preventing K=1<->K=2 oscillation on ~55% prose while keeping ~85% code/JSON at full K):
                    //      avg_p >= 0.82 -> full K (W=2:5, W=3:4, W=4:3)
                    //      avg_p >= 0.75 -> medium K (W=2:3, W=3:2, W=4:2)
                    //      avg_p <  0.75 -> fast K=1 (M=2*W, avoids 102-expert MoE read bloat on hard prose!)
                    bool any_stoch = false;
                    float sum_p = 0.0f;
                    for (int s = 0; s < W; ++s) {
                        if (items[s].sp.needs_host_sampling()) any_stoch = true;
                        sum_p += suf_hit[s] ? 0.95f : items[s].state->mtp_acc_ema;
                    }
                    const float avg_p = sum_p / static_cast<float>(W);
                    if (any_stoch || avg_p < 0.75f) {
                        if (all_suf_k2 && min_suf_got >= 2) {
                            run_k = min_suf_got;
                            all_suf_full = true;
                            for (int s = 0; s < W; ++s) suf_hit[s] = true;
                        } else {
                            run_k = 1;
                        }
                    } else if (avg_p < 0.82f) {
                        run_k = std::min(run_k, (W == 2) ? 3 : 2);
                    }
                    // Ensure MTP KV room on all W streams
                    for (int s = 0; s < W; ++s) {
                        auto* st = items[s].state;
                        const int extra_pf = st->mtp_pending_fill ? 1 : 0;
                        const int mtp_room = st->mtp_max_seq_len - (st->mtp_seq_len + extra_pf) - 2;
                        run_k = std::min(run_k, mtp_room);
                    }
                }
                while (run_k >= 2) {
                    bool pages_ok = true;
                    for (int s = 0; s < W; ++s) {
                        if (!items[s].state->ensure_pages_for(items[s].state->seq_len + run_k + 1, nullptr)) {
                            pages_ok = false;
                            break;
                        }
                    }
                    if (pages_ok) break;
                    --run_k;
                }
                if (run_k >= 2) {
                    // Re-check suffix coverage if run_k was reduced below target_k
                    if (run_k < target_k && hlo.use_spec_suffix) {
                        all_suf_full = true;
                        for (int s = 0; s < W; ++s) {
                            int mng = 0;
                            const int got = items[s].state->suffix_index.draft(
                                items[s].anchor_token, run_k,
                                std::max(4, hlo.spec_suffix_min_ngram), sd, false, &mng);
                            if (got >= run_k && mng >= 4) {
                                suf_hit[s] = true;
                                for (int d = 0; d < run_k && d < 8; ++d) suf_drafts[s][d] = sd[static_cast<size_t>(d)];
                            } else {
                                suf_hit[s] = false;
                                all_suf_full = false;
                            }
                        }
                    }
                    return mtp_decode_step_multi_k(items, W, run_k, suf_hit, suf_drafts, all_suf_full, err);
                }
            }
        }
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
    // Phase 1: Hybrid Zero-GPU Suffix Lookup OR Batched MTP Layer-0 Draft (M = W)
    // =========================================================================
    const bool prof_all = metal_prof_is_armed();
    int32_t drafts[kMaxMultiWays] = {0};
    bool all_suffix_draft = false;
    if (HloConfig::get().use_spec_suffix) {
        all_suffix_draft = true;
        std::vector<int32_t> sd;
        for (int s = 0; s < W; ++s) {
            int mng = 0;
            const int got = items[s].state->suffix_index.draft(
                items[s].anchor_token, 1, std::max(4, HloConfig::get().spec_suffix_min_ngram), sd, false, &mng);
            if (got >= 1 && mng >= 4) {
                drafts[s] = sd[0];
            } else {
                all_suffix_draft = false;
                break;
            }
        }
    }

    if (all_suffix_draft) {
        for (int s = 0; s < W; ++s) {
            items[s].state->mtp_seq_len = 0;
            items[s].state->mtp_pooled_blocks = 0;
            items[s].state->mtp_pending_fill = false;
        }
    } else {
        for (int s = 0; s < W; ++s) {
            items[s].state->mtp_pending_fill = false;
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
            int32_t active_chunks[64] = {0};
            int num_chunks = 0;
            if (HloConfig::get().use_mtp_shortlist) {
                uint64_t union_mask = 0;
                for (int s = 0; s < W; ++s) {
                    union_mask |= active_chunks_mask_from_blocks(
                        items[s].state->suffix_index.active_vocab_blocks(), cfg.vocab_size);
                }
                num_chunks = build_active_vocab_chunks(union_mask, cfg.vocab_size, active_chunks);
            }
            if (num_chunks > 0) {
                op_linear_chunks_f32(d_logits_, d_mixed_, w_->lm_head, W, active_chunks, num_chunks);
                op_argmax_indexed(d_argmax_, 0, d_argmax_pv_, d_argmax_pi_,
                                  d_logits_, W, num_chunks * 4096, active_chunks, num_chunks);
            } else {
                op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, W, true);
                op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, W, cfg.vocab_size);
            }
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;

        for (int s = 0; s < W; ++s) {
            drafts[s] = d_argmax_[s];
            items[s].state->mtp_seq_len = mtp_pos_saved[s] + 1;
        }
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
        bool can_accept = false;
        std::vector<float> p0_probs;
        if (items[s].sp.needs_host_sampling()) {
            compute_sampling_probs(row0, cfg.vocab_size, items[s].sp, p0_probs, items[s].token_counts);
            const SpecVerifyResult vr = speculative_verify_step_probs(
                p0_probs, nullptr, drafts[s], items[s].sp.seed, static_cast<uint64_t>(pos_anchor[s] + 1));
            tok0 = vr.emitted_token;
            can_accept = vr.accepted;
        } else {
            can_accept = (tok0 == drafts[s]);
        }
        items[s].out_emitted_tokens->clear();
        items[s].out_emitted_tokens->push_back(tok0);
        if (!all_suffix_draft) {
            st->mtp_acc_ema = 0.65f * st->mtp_acc_ema + 0.35f * (can_accept ? 1.0f : 0.0f);
        }

        if (can_accept) {
            const float* row1 = d_logits_ + static_cast<size_t>(W + s) * cfg.vocab_size;
            int32_t tok1 = d_argmax_[W + s];
            if (items[s].sp.needs_host_sampling()) {
                std::unordered_map<int32_t, int> pen_counts;
                const std::unordered_map<int32_t, int>* pen_ptr = nullptr;
                if (items[s].sp.has_penalties() && items[s].token_counts != nullptr) {
                    pen_counts = *items[s].token_counts;
                    pen_counts[tok0] += 1;
                    pen_ptr = &pen_counts;
                }
                tok1 = sample_logits_host(row1, cfg.vocab_size, items[s].sp,
                                          static_cast<uint64_t>(pos_anchor[s] + 2), pen_ptr);
            }
            items[s].out_emitted_tokens->push_back(tok1);
            st->seq_len = pos_anchor[s] + 2;
            st->suffix_index.append_token(items[s].anchor_token);
            st->suffix_index.append_token(drafts[s]);
            st->suffix_index.mark_vocab_token(tok1);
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
            st->suffix_index.append_token(items[s].anchor_token);
            st->suffix_index.mark_vocab_token(tok0);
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
            // 3. Fill MTP KV at (mtp_pos_saved[s] + 1) for accepted streams (zero holes when MTP draft ran!)
            if (!all_suffix_draft) {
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
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
    }

    return true;
}

// =============================================================================
// Round 2-A: Zero-Loss Top-2 Tree MTP Speculative Decoding (1-way)
// =============================================================================

bool Qwen4Runner::forward_tree_single(Qwen4StreamState& state,
                                      const int32_t* tree_toks,
                                      int T,
                                      const int* parent,
                                      const int* depth,
                                      const int (*tree_anc_slots)[4],
                                      std::string* err) {
    if (!w_ || !tree_toks || T <= 0 || T > kMaxMtpDraft || !state.is_paged()) {
        if (err) *err = "invalid forward_tree_single arguments";
        return false;
    }
    const auto& cfg = w_->cfg;
    const int pos0 = state.seq_len;
    if (!state.ensure_pages_for(pos0 + T, err)) return false;

    const int n_bt = static_cast<int>(state.pages.size());
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads * cfg.head_dim);
    const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads * cfg.head_dim);
    const size_t IDX_QK = static_cast<size_t>((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
    const size_t ID = static_cast<size_t>(cfg.indexer_head_dim);
    const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
    const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
    const size_t max_blocks = static_cast<size_t>(rcfg_.max_seq_len / cfg.indexer_compress_ratio + 1);

    std::memcpy(d_tokens_, tree_toks, static_cast<size_t>(T) * sizeof(int32_t));

    // Exact per-node PLE n-gram gather using each node's true tree ancestor history!
    const int ple_slot = (ple_prefetch_slot_ >= 0) ? (1 - ple_prefetch_slot_) : 0;
    if (w_->ple.present) {
        const int nh = cfg.ple_ngram_heads();
        std::vector<int64_t> ngram_ids(static_cast<size_t>(T) * nh);
        const int64_t h0 = state.ple_token_history[0];
        const int64_t h1 = state.ple_token_history[1];
        for (int t = 0; t < T; ++t) {
            int64_t prev_t[2] = {h0, h1};
            if (depth[t] == 1) {
                prev_t[0] = h1;
                prev_t[1] = tree_toks[0];
            } else if (depth[t] == 2) {
                prev_t[0] = tree_toks[0];
                prev_t[1] = tree_toks[parent[t]];
            } else if (depth[t] >= 3) {
                const int p1 = parent[t];
                const int p2 = parent[p1];
                prev_t[0] = tree_toks[p2];
                prev_t[1] = tree_toks[p1];
            }
            int64_t dummy_out[2] = {0, 0};
            compute_ple_ngram_ids(prev_t, &tree_toks[t], 1, ngram_ids.data() + static_cast<size_t>(t) * nh, dummy_out);
        }
        w_->gather_ple_embeddings_cpu(ngram_ids.data(), T, d_ple_emb_[ple_slot]);
    }

    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("embed_gather");
        op_embed_gather(d_hyper_, d_tokens_, w_->embed_tokens, T, cfg.hc_count);
    }

    bool has_pending_write = false;
    Qwen4KvPool* pool = state.kv_pool;
    const size_t kv_pool_bytes = pool->kv_layer_bytes();
    const size_t pk_pool_bytes = pool->pk_layer_bytes();
    const bool kv_q8 = pool->is_q8();

    for (int li = 0; li < cfg.num_hidden_layers; ++li) {
        const auto& lw = w_->layers[li];

        if (lw.has_ple && w_->ple.present) {
            ScopedMetalProfTag ptag("ple_gpu");
            if (has_pending_write) {
                op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, T, cfg.hc_count, cfg.hidden_size);
                has_pending_write = false;
            }
            op_linear(d_ple_keys_, nullptr, d_ple_emb_[ple_slot], w_->ple.key_proj, T, false);
            op_linear(d_ple_vals_, nullptr, d_ple_emb_[ple_slot], w_->ple.value_proj, T, false);
            op_ple_gate_norm(d_ple_gated_, d_ple_nconv_, d_ple_keys_, d_ple_vals_, d_hyper_,
                             w_->ple.norm_key_scale, w_->ple.norm_query_scale, w_->ple.norm_conv_scale,
                             T, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
            (void)metal_copy_d2d_async(d_mtp_stash_ple_gated_, d_ple_gated_,
                                       static_cast<size_t>(T) * HC * sizeof(bf16_t));
            (void)metal_copy_d2d_async(d_mtp_stash_ple_nconv_, d_ple_nconv_,
                                       static_cast<size_t>(T) * HC * sizeof(bf16_t));
            op_ple_dilated_conv_add_tree(d_hyper_, state.ple_conv_state,
                                         d_ple_gated_, d_ple_nconv_,
                                         w_->ple.conv1d_w, T, parent,
                                         cfg.hc_hidden_size(), cfg.ple_conv_kernel_size, cfg.ngram_size);
        }

        run_hc_block(lw.attn_hc, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                     d_mixed_, d_inj_w_, true, T);

        if (lw.is_linear) {
            const int g_idx = layer_to_linear_[li];
            {
                ScopedMetalProfTag ptag("gdn_in_proj");
                if (lw.gdn.in_proj_all.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.gdn.in_proj_all, T, false);
                    op_split4_rows(d_qkv_, d_z_or_q_, d_a_or_k_, d_b_or_v_, d_proj_fused_, T,
                                   cfg.gdn_conv_dim(), cfg.gdn_value_dim(),
                                   cfg.linear_num_value_heads, cfg.linear_num_value_heads);
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.gdn.in_proj_qkv, T, false);
                    op_linear(d_z_or_q_, nullptr, d_mixed_, lw.gdn.in_proj_z, T, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.gdn.in_proj_a, T, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.gdn.in_proj_b, T, false);
                }
            }
            (void)metal_copy_d2d_async(
                d_mtp_stash_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                d_qkv_, static_cast<size_t>(T) * cdim * sizeof(bf16_t));
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                op_gdn_conv_silu_tree(d_conv_out_, state.gdn_conv_state[g_idx], d_qkv_,
                                      lw.gdn.conv1d_w, T, parent, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_qk_norm_gates(d_conv_out_, d_g_, d_beta_, d_a_or_k_, d_b_or_v_,
                                     lw.gdn.A_log, lw.gdn.dt_bias, T,
                                     cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            (void)metal_copy_d2d_async(
                d_mtp_stash_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                d_conv_out_, static_cast<size_t>(T) * cdim * sizeof(bf16_t));
            (void)metal_copy_d2d_async(
                d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                d_g_, static_cast<size_t>(T) * hv * sizeof(float));
            (void)metal_copy_d2d_async(
                d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                d_beta_, static_cast<size_t>(T) * hv * sizeof(float));
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                op_gdn_recurrence_tree(d_y_or_gate_, state.gdn_ssm_state[g_idx],
                                       d_conv_out_, d_g_, d_beta_, T, parent,
                                       cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                       cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_norm_out");
                op_gdn_gated_rmsnorm(d_y_or_gate_, d_z_or_q_, lw.gdn.norm_w, T,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     cfg.output_gate_sigmoid, cfg.rms_norm_eps);
                op_linear(d_branch_, nullptr, d_y_or_gate_, lw.gdn.out_proj, T, false);
            }
        } else {
            const int q_idx = layer_to_qsa_[li];
            {
                ScopedMetalProfTag ptag("qsa_qkv_proj");
                if (lw.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, T, false);
                    op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, T,
                                   static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                                   static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, T, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, T, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, T, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, T, false);
                }
            }
            // Stash raw tree indexer keys in upper half [8..8+T-1] of d_mtp_stash_qsa_ik_[q_idx]!
            bf16_t* ik_tree_q = d_mtp_stash_qsa_ik_ + (static_cast<size_t>(q_idx) * 16ULL + 8ULL) * ID;
            {
                ScopedMetalProfTag ptag("qsa_prep_pool");
                op_qsa_qkv_prep_paged_tree(d_z_or_q_, d_y_or_gate_,
                                           pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                           d_idx_q_, ik_tree_q,
                                           state.d_block_table, n_bt,
                                           d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_,
                                           lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                                           T, pos0, depth,
                                           cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                           cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                           cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
            }
            {
                ScopedMetalProfTag ptag("qsa_indexer");
                op_qsa_indexer_select_paged_tree(d_sel_blocks_, d_idx_scores_, static_cast<int>(max_blocks),
                                                 d_tree_pk_new_,
                                                 d_idx_q_, pool->pk_layers[q_idx], pk_pool_bytes,
                                                 state.qsa_idx_tail[q_idx], ik_tree_q,
                                                 lw.qsa.index_k_norm,
                                                 state.d_block_table, n_bt,
                                                 T, pos0, depth, tree_anc_slots,
                                                 cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                 cfg.indexer_compress_ratio, cfg.indexer_block_topk(),
                                                 cfg.rope_theta, cfg.rms_norm_eps);
                // Commit node 0 (anchor) indexer tail/pool in-place now so accepted==0 needs ZERO Phase 3 CB/sync!
                bf16_t* ik_stash_base = d_mtp_stash_qsa_ik_ + static_cast<size_t>(q_idx) * 16ULL * ID;
                const int prefix_tail = pos0 & 3;
                if (prefix_tail > 0) {
                    (void)metal_copy_d2d_async(ik_stash_base, state.qsa_idx_tail[q_idx],
                                               static_cast<size_t>(prefix_tail) * ID * sizeof(bf16_t));
                }
                (void)metal_copy_d2d_async(ik_stash_base + static_cast<size_t>(prefix_tail) * ID,
                                           ik_tree_q, ID * sizeof(bf16_t));
                op_qsa_pool_index_keys_paged(pool->pk_layers[q_idx], pk_pool_bytes,
                                             state.qsa_idx_tail[q_idx], ik_stash_base,
                                             state.d_block_table, n_bt, lw.qsa.index_k_norm,
                                             pos0, 1, cfg.indexer_compress_ratio,
                                             cfg.indexer_head_dim, cfg.rope_theta, cfg.rms_norm_eps);
            }
            {
                ScopedMetalProfTag ptag("qsa_attn");
                op_qsa_decode_attn_paged_tree(d_attn_out_, d_qsa_part_o_, d_qsa_part_ml_,
                                              d_z_or_q_, d_y_or_gate_,
                                              pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                              state.d_block_table, n_bt, d_sel_blocks_,
                                              T, pos0, depth, tree_anc_slots,
                                              cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                              cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
                HloCounters::get().spec_verify_splitk_hits.fetch_add(1, std::memory_order_relaxed);
            }
            {
                ScopedMetalProfTag ptag("qsa_o_proj");
                op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, T, false);
            }
        }

        run_hc_block(lw.mlp_hc, d_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, T);
        run_moe_block(lw.moe, d_mixed_, d_branch_, T);
        has_pending_write = true;
    }

    run_hc_block(w_->final_mixer, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                 d_mixed_, nullptr, false, T);
    {
        ScopedMetalProfTag ptag("lm_head_argmax");
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, T, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, T, cfg.vocab_size);
    }

    metal_end_step_batch();
    return true;
}

bool Qwen4Runner::mtp_decode_step_tree(Qwen4StreamState& state,
                                       int32_t anchor_token,
                                       int tree_mode,
                                       std::vector<int32_t>& out_emitted_tokens,
                                       std::string* err) {
    out_emitted_tokens.clear();
    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const auto& hlo = HloConfig::get();
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads * cfg.head_dim);
    const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads * cfg.head_dim);
    const size_t IDX_QK = static_cast<size_t>((cfg.indexer_n_heads + 1) * cfg.indexer_head_dim);
    const size_t IDX_Q = static_cast<size_t>(cfg.indexer_n_heads * cfg.indexer_head_dim);

    int32_t active_chunks[64] = {0};
    const int num_chunks = hlo.use_mtp_shortlist
        ? build_active_vocab_chunks(
              active_chunks_mask_from_blocks(state.suffix_index.active_vocab_blocks(), cfg.vocab_size),
              cfg.vocab_size, active_chunks)
        : 0;
    const int shortlist_v = num_chunks * 4096;

    // -------------------------------------------------------------------------
    // Phase 1: Single-CB Zero-Sync Top-2 Tree MTP Draft!
    //   Step 0 (M=1): anchor -> Top-2 (d_argmax_[0] = d0_a, d_argmax_[1] = d0_b)
    //   Step 1: mode 1 -> M=1 (d0_a -> d1_a); mode 2/3 -> M=2 (d0_a, d0_b -> d1_a, d1_b)
    //   Step 2 (mode 2 only, M=1): d1_a -> d2_a
    // -------------------------------------------------------------------------
    std::memcpy(d_mtp_hyper_, state.last_backbone_hidden, HC * sizeof(bf16_t));
    const bool do_pending_fill =
        state.mtp_pending_fill &&
        (state.mtp_pending_fill_hidden != nullptr) &&
        (state.mtp_pending_fill_pos == state.mtp_seq_len) &&
        (state.mtp_pending_fill_pos >= 0) &&
        (state.mtp_pending_fill_pos + 4 < state.mtp_max_seq_len);
    state.mtp_pending_fill = false;
    if (do_pending_fill) {
        std::memcpy(d_mtp_hyper_ + 2 * HC, state.mtp_pending_fill_hidden, HC * sizeof(bf16_t));
        d_tokens_[1] = state.mtp_pending_fill_tok;
    }
    d_tokens_[0] = anchor_token;

    auto encode_mtp_kv_fill = [&](int fill_pos, int fill_tok_idx, bf16_t* hid_buf) {
        op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, 1, 1, fill_tok_idx);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, 1, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, hid_buf, mtp.pre_fc_norm_hidden, 1, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, 1, false);
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, cfg.hc_count, false);
        op_mtp_fuse_add(hid_buf, d_mtp_proj_e_, d_mtp_proj_h_, 1, cfg.hc_count, cfg.hidden_size);
        const auto& lw = mtp.layer0;
        run_hc_block(lw.attn_hc, hid_buf, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, 1);
        const bf16_t* mqp = d_qkv_;
        const bf16_t* mkp = d_a_or_k_;
        const bf16_t* mvp = d_b_or_v_;
        const bf16_t* mip = d_idx_qk_;
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, 1, false);
            mqp = d_proj_fused_;
            mkp = mqp + 2 * Q_DIM;
            mvp = mkp + KV_DIM;
            mip = mvp + KV_DIM;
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
    };

    auto encode_mtp_step_m1 = [&](const int32_t* tok_buf, int tok_off, int mpos, int out_off, bool top2) {
        op_embed_gather(d_mtp_emb_, tok_buf, w_->embed_tokens, 1, 1, tok_off);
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
            mkp = mqp + 2 * Q_DIM;
            mvp = mkp + KV_DIM;
            mip = mvp + KV_DIM;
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
        if (num_chunks > 0) {
            op_linear_chunks_f32(d_logits_, d_mixed_, w_->lm_head, 1, active_chunks, num_chunks);
            if (top2) {
                op_top2_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                d_logits_, 1, shortlist_v, active_chunks, num_chunks);
            } else {
                op_argmax_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                  d_logits_, 1, shortlist_v, active_chunks, num_chunks);
            }
        } else {
            op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, 1, true);
            if (top2) {
                op_top2_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                d_logits_, 1, cfg.vocab_size, nullptr, 0);
            } else {
                op_argmax_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                  d_logits_, 1, cfg.vocab_size, nullptr, 0);
            }
        }
    };

    metal_begin_step_batch();
    if (do_pending_fill) {
        encode_mtp_kv_fill(state.mtp_pending_fill_pos, 1, d_mtp_hyper_ + 2 * HC);
        state.mtp_seq_len = state.mtp_pending_fill_pos + 1;
    }
    const int mtp_pos_saved = state.mtp_seq_len;

    // Step 0 (M=1): anchor -> d_argmax_[0] = d0_a, d_argmax_[1] = d0_b
    encode_mtp_step_m1(d_tokens_, 0, mtp_pos_saved, 0, true);

    if (tree_mode == 1) {
        // 4-node tree: only draft d1_a from d0_a (M=1)
        encode_mtp_step_m1(d_argmax_, 0, mtp_pos_saved + 1, 2, false);
    } else {
        // 5-node or 6-node tree: batched M=2 draft (d0_a, d0_b) -> (d1_a, d1_b) at logical pos (mpos+1)!
        (void)metal_copy_d2d_async(d_mtp_hyper_ + HC, d_mtp_hyper_, HC * sizeof(bf16_t));
        op_embed_gather(d_mtp_emb_, d_argmax_, w_->embed_tokens, 2, 1, 0);
        op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, 2, cfg.hidden_size, cfg.rms_norm_eps);
        op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, 2, cfg.hc_hidden_size(), cfg.rms_norm_eps);
        op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, 2, false);
        op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, 2 * cfg.hc_count, false);
        op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, 2, cfg.hc_count, cfg.hidden_size);
        const auto& lw = mtp.layer0;
        run_hc_block(lw.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, 2);
        if (lw.qsa.qkv_idx_proj.valid()) {
            op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, 2, false);
            op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, 2,
                           static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                           static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
        } else {
            op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, 2, false);
            op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, 2, false);
            op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, 2, false);
            op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, 2, false);
        }
        const int mpos1 = mtp_pos_saved + 1;
        // Row 0 (d0_a): write KV at mpos1, RoPE at mpos1, attend 0..mpos1
        op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                        state.mtp_k_cache, state.mtp_v_cache,
                        d_idx_q_, state.mtp_idx_k_cache,
                        d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_,
                        lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                        1, mpos1, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                        cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.mtp_rope_theta, cfg.rms_norm_eps, 0, mpos1);
        // Row 1 (d0_b): write KV at mpos1+1, RoPE at mpos1, attend 0..mpos1+1 SKIPPING mpos1!
        op_qsa_qkv_prep(d_z_or_q_ + Q_DIM, d_y_or_gate_ + Q_DIM,
                        state.mtp_k_cache, state.mtp_v_cache,
                        d_idx_q_ + IDX_Q, state.mtp_idx_k_cache,
                        d_qkv_ + 2 * Q_DIM, d_a_or_k_ + KV_DIM, d_b_or_v_ + KV_DIM, d_idx_qk_ + IDX_QK,
                        lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                        1, mpos1 + 1, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                        cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                        cfg.mtp_rope_theta, cfg.rms_norm_eps, 0, mpos1);

        const int m_comp0 = (mpos1 + 1) / cfg.indexer_compress_ratio;
        int32_t* sel0 = d_sel_blocks_;
        int32_t* sel1 = d_sel_blocks_ + cfg.indexer_block_topk();
        const bool sparse_step1 = (m_comp0 > cfg.indexer_block_topk());
        if (sparse_step1) {
            if (state.mtp_pooled_blocks < m_comp0) {
                op_qsa_pool_index_keys(state.mtp_pooled_k, state.mtp_idx_k_cache,
                                       lw.qsa.index_k_norm, state.mtp_pooled_blocks,
                                       m_comp0 - state.mtp_pooled_blocks,
                                       cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                       cfg.mtp_rope_theta, cfg.rms_norm_eps);
                state.mtp_pooled_blocks = m_comp0;
            }
            op_qsa_indexer_select(sel0, d_idx_scores_, d_idx_q_, state.mtp_pooled_k,
                                  1, mpos1, m_comp0, cfg.indexer_n_heads, cfg.indexer_head_dim,
                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk());
            op_qsa_indexer_select(sel1, d_idx_scores_ + static_cast<size_t>(m_comp0), d_idx_q_ + IDX_Q,
                                  state.mtp_pooled_k, 1, mpos1, m_comp0,
                                  cfg.indexer_n_heads, cfg.indexer_head_dim,
                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk());
        }
        // When m_comp0 <= block_topk (including mpos1 == 2050 where (mpos1+2)/4 == 513),
        // pass block_topk+1 to d0_b so both rows stay dense and sel1 is never read unwritten.
        const int topk_b = sparse_step1 ? cfg.indexer_block_topk() : (cfg.indexer_block_topk() + 1);
        op_qsa_decode_attn(d_attn_out_, d_z_or_q_, d_y_or_gate_,
                           state.mtp_k_cache, state.mtp_v_cache, sel0, mpos1 + 1,
                           cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                           cfg.indexer_compress_ratio, cfg.indexer_block_topk(), -1);
        op_qsa_decode_attn(d_attn_out_ + Q_DIM, d_z_or_q_ + Q_DIM, d_y_or_gate_ + Q_DIM,
                           state.mtp_k_cache, state.mtp_v_cache, sel1, mpos1 + 2,
                           cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                           cfg.indexer_compress_ratio, topk_b, mpos1);
        op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, 2, false);
        run_hc_block(lw.mlp_hc, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, 2);
        run_moe_block(lw.moe, d_mixed_, d_branch_, 2);
        run_hc_block(mtp.final_mixer, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, nullptr, false, 2);
        if (num_chunks > 0) {
            op_linear_chunks_f32(d_logits_, d_mixed_, w_->lm_head, 2, active_chunks, num_chunks);
            op_argmax_indexed(d_argmax_, 2, d_argmax_pv_, d_argmax_pi_,
                              d_logits_, 2, shortlist_v, active_chunks, num_chunks);
        } else {
            op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, 2, true);
            op_argmax_indexed(d_argmax_, 2, d_argmax_pv_, d_argmax_pi_,
                              d_logits_, 2, cfg.vocab_size, nullptr, 0);
        }

        if (tree_mode == 2) {
            // 6-node depth-3 tree: draft d2_a from d1_a (overwrites d0_b's temporary slot mpos+2 cleanly!)
            encode_mtp_step_m1(d_argmax_, 2, mtp_pos_saved + 2, 4, false);
        }
    }
    metal_end_step_batch();
    if (!metal_sync(err)) return false;

    const int32_t d0_a = d_argmax_[0];
    const int32_t d0_b = d_argmax_[1];
    const int32_t d1_a = d_argmax_[2];
    const int32_t d1_b = (tree_mode == 1) ? 0 : d_argmax_[3];
    const int32_t d2_a = (tree_mode == 2) ? d_argmax_[4] : 0;

    // Build DFS-ordered tree (parent[t] is ALWAYS t-1 or 0; primary branch at indices 0,1,2[,3] -> ZERO KV copy!)
    int T = 4;
    int32_t tree_toks[8] = {0};
    int parent[8] = {-1, 0, 1, 0, 0, 0, 0, 0};
    int depth[8] = {0};
    int anc_slots[8][4] = {};

    if (tree_mode == 1) {
        T = 4;
        tree_toks[0] = anchor_token; tree_toks[1] = d0_a; tree_toks[2] = d1_a; tree_toks[3] = d0_b;
        parent[0] = -1; parent[1] = 0; parent[2] = 1; parent[3] = 0;
        depth[0] = 0;   depth[1] = 1;  depth[2] = 2;  depth[3] = 1;
        anc_slots[0][0] = 0;
        anc_slots[1][0] = 0; anc_slots[1][1] = 1;
        anc_slots[2][0] = 0; anc_slots[2][1] = 1; anc_slots[2][2] = 2;
        anc_slots[3][0] = 0; anc_slots[3][1] = 3;
    } else if (tree_mode == 3) {
        T = 5;
        tree_toks[0] = anchor_token; tree_toks[1] = d0_a; tree_toks[2] = d1_a; tree_toks[3] = d0_b; tree_toks[4] = d1_b;
        parent[0] = -1; parent[1] = 0; parent[2] = 1; parent[3] = 0; parent[4] = 3;
        depth[0] = 0;   depth[1] = 1;  depth[2] = 2;  depth[3] = 1;  depth[4] = 2;
        anc_slots[0][0] = 0;
        anc_slots[1][0] = 0; anc_slots[1][1] = 1;
        anc_slots[2][0] = 0; anc_slots[2][1] = 1; anc_slots[2][2] = 2;
        anc_slots[3][0] = 0; anc_slots[3][1] = 3;
        anc_slots[4][0] = 0; anc_slots[4][1] = 3; anc_slots[4][2] = 4;
    } else {
        T = 6;
        tree_toks[0] = anchor_token; tree_toks[1] = d0_a; tree_toks[2] = d1_a; tree_toks[3] = d2_a;
        tree_toks[4] = d0_b; tree_toks[5] = d1_b;
        parent[0] = -1; parent[1] = 0; parent[2] = 1; parent[3] = 2; parent[4] = 0; parent[5] = 4;
        depth[0] = 0;   depth[1] = 1;  depth[2] = 2;  depth[3] = 3;  depth[4] = 1;  depth[5] = 2;
        anc_slots[0][0] = 0;
        anc_slots[1][0] = 0; anc_slots[1][1] = 1;
        anc_slots[2][0] = 0; anc_slots[2][1] = 1; anc_slots[2][2] = 2;
        anc_slots[3][0] = 0; anc_slots[3][1] = 1; anc_slots[3][2] = 2; anc_slots[3][3] = 3;
        anc_slots[4][0] = 0; anc_slots[4][1] = 4;
        anc_slots[5][0] = 0; anc_slots[5][1] = 4; anc_slots[5][2] = 5;
    }

    const int primary_max_depth = (tree_mode == 2) ? 3 : 2;
    return verify_and_commit_tree_single(state, mtp_pos_saved, primary_max_depth, T,
                                         tree_toks, parent, depth, anc_slots,
                                         out_emitted_tokens, err);
}

bool Qwen4Runner::verify_and_commit_tree_single(Qwen4StreamState& state,
                                                int mtp_pos_saved,
                                                int primary_max_depth,
                                                int T,
                                                const int32_t* tree_toks,
                                                const int* parent,
                                                const int* depth,
                                                const int (*anc_slots)[4],
                                                std::vector<int32_t>& out_emitted_tokens,
                                                std::string* err) {
    out_emitted_tokens.clear();
    const auto& cfg = w_->cfg;
    const size_t HC = static_cast<size_t>(cfg.hc_hidden_size());
    const size_t ID = static_cast<size_t>(cfg.indexer_head_dim);

    // -------------------------------------------------------------------------
    // Phase 2: Single Batched Tree Backbone Verify Pass (M = T <= 8)
    // -------------------------------------------------------------------------
    const int base_seq_len = state.seq_len;
    if (!forward_tree_single(state, tree_toks, T, parent, depth, anc_slots, err)) return false;
    if (!metal_sync(err)) return false;

    // -------------------------------------------------------------------------
    // Phase 3: Exact Greedy Tree Walk + Exact State Commit
    // -------------------------------------------------------------------------
    int path[8] = {0};
    int accepted = 0;
    int cur = 0;
    while (true) {
        const int32_t pred = d_argmax_[cur];
        out_emitted_tokens.push_back(pred);
        int matched_child = -1;
        for (int c = cur + 1; c < T; ++c) {
            if (parent[c] == cur && tree_toks[c] == pred) {
                matched_child = c;
                break;
            }
        }
        if (matched_child >= 0) {
            ++accepted;
            path[accepted] = matched_child;
            if (cur == 0 && matched_child != 1) {
                HloCounters::get().spec_tree_alt_hits.fetch_add(1, std::memory_order_relaxed);
            }
            cur = matched_child;
        } else {
            break;
        }
    }

    const int retained = accepted + 1;
    const bool took_alt_branch = (accepted >= 1 && path[1] != 1);

    HloCounters::get().spec_mtp_rounds.fetch_add(1, std::memory_order_relaxed);
    HloCounters::get().spec_mtp_drafts.fetch_add(static_cast<uint64_t>(primary_max_depth), std::memory_order_relaxed);
    HloCounters::get().spec_mtp_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
    HloCounters::get().spec_tree_rounds.fetch_add(1, std::memory_order_relaxed);
    HloCounters::get().spec_tree_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);

    // Update last_backbone_hidden, suffix_index, ple_token_history, seq_len
    std::memcpy(state.last_backbone_hidden,
                d_hyper_ + static_cast<size_t>(path[accepted]) * HC, HC * sizeof(bf16_t));
    for (int r = 0; r < retained; ++r) {
        const int32_t tk = tree_toks[path[r]];
        state.suffix_index.append_token(tk);
        state.ple_token_history[0] = state.ple_token_history[1];
        state.ple_token_history[1] = tk;
    }
    state.suffix_index.note_round_outcome(false, 0, accepted);
    if (!out_emitted_tokens.empty()) {
        state.suffix_index.mark_vocab_token(out_emitted_tokens.back());
    }
    state.seq_len = base_seq_len + retained;

    // MTP KV cache sync:
    //   - Primary branch: already filled for anchor + d0_a [+ d1_a if mode 2]; lazy fill if full depth accepted!
    //   - Alt branch: anchor is at mtp_pos_saved; refill path[1..accepted] inside Phase 3 CB!
    int alt_mtp_fill_count = 0;
    if (!took_alt_branch) {
        if (accepted == primary_max_depth) {
            state.mtp_seq_len = mtp_pos_saved + primary_max_depth;
            state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
            if (state.mtp_pending_fill_hidden) {
                std::memcpy(state.mtp_pending_fill_hidden,
                            d_hyper_ + static_cast<size_t>(path[accepted - 1]) * HC, HC * sizeof(bf16_t));
                state.mtp_pending_fill_tok = tree_toks[path[accepted]];
                state.mtp_pending_fill_pos = mtp_pos_saved + primary_max_depth;
                state.mtp_pending_fill = true;
            }
        } else {
            state.mtp_seq_len = mtp_pos_saved + retained;
            state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
            state.mtp_pending_fill = false;
        }
    } else {
        state.mtp_seq_len = mtp_pos_saved + 1;
        state.mtp_pooled_blocks = std::min(state.mtp_pooled_blocks, state.mtp_seq_len / cfg.indexer_compress_ratio);
        state.mtp_pending_fill = false;
        if (state.mtp_seq_len + accepted + 4 < state.mtp_max_seq_len) {
            for (int r = 1; r < retained; ++r) {
                std::memcpy(d_ple_keys_ + static_cast<size_t>(r - 1) * HC,
                            d_hyper_ + static_cast<size_t>(path[r - 1]) * HC, HC * sizeof(bf16_t));
                d_tokens_[r - 1] = tree_toks[path[r]];
            }
            alt_mtp_fill_count = accepted;
        }
    }

    // Compact stashed PLE/GDN rows path[1..accepted] -> [0..accepted-1] (path[r] >= r > r-1 -> zero overlap!)
    const int n_lin = cfg.num_linear_layers();
    const int n_qsa = cfg.num_full_layers();
    const size_t cdim = static_cast<size_t>(cfg.gdn_conv_dim());
    const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
    if (accepted > 0) {
        for (int r = 1; r <= accepted; ++r) {
            const int src = path[r];
            const int dst = r - 1;
            if (w_->ple.present) {
                std::memcpy(d_mtp_stash_ple_gated_ + static_cast<size_t>(dst) * HC,
                            d_mtp_stash_ple_gated_ + static_cast<size_t>(src) * HC, HC * sizeof(bf16_t));
                std::memcpy(d_mtp_stash_ple_nconv_ + static_cast<size_t>(dst) * HC,
                            d_mtp_stash_ple_nconv_ + static_cast<size_t>(src) * HC, HC * sizeof(bf16_t));
            }
            for (int g = 0; g < n_lin; ++g) {
                const size_t gb = static_cast<size_t>(g) * kMaxMtpDraft;
                std::memcpy(d_mtp_stash_gdn_qkv_ + (gb + static_cast<size_t>(dst)) * cdim,
                            d_mtp_stash_gdn_qkv_ + (gb + static_cast<size_t>(src)) * cdim, cdim * sizeof(bf16_t));
                std::memcpy(d_mtp_stash_gdn_conv_ + (gb + static_cast<size_t>(dst)) * cdim,
                            d_mtp_stash_gdn_conv_ + (gb + static_cast<size_t>(src)) * cdim, cdim * sizeof(bf16_t));
                std::memcpy(d_mtp_stash_gdn_g_ + (gb + static_cast<size_t>(dst)) * hv,
                            d_mtp_stash_gdn_g_ + (gb + static_cast<size_t>(src)) * hv, hv * sizeof(float));
                std::memcpy(d_mtp_stash_gdn_beta_ + (gb + static_cast<size_t>(dst)) * hv,
                            d_mtp_stash_gdn_beta_ + (gb + static_cast<size_t>(src)) * hv, hv * sizeof(float));
            }
        }
    }

    // Anchor (node 0) is ALREADY 100% committed in-place (PLE, GDN, QSA KV, QSA indexer tail)!
    // When accepted == 0 -> ZERO Phase 3 GPU CB and ZERO extra metal_sync!
    for (int q = 0; q < n_qsa; ++q) {
        state.qsa_pooled_blocks[q] = state.seq_len / cfg.indexer_compress_ratio;
    }

    if (accepted > 0 || alt_mtp_fill_count > 0) {
        // ik_stash_base[0..prefix_tail] already holds [pre_anchor_tail, idx_k_tree[0]]; append path[1..accepted]!
        const int prefix_tail = base_seq_len & 3;
        for (int q = 0; q < n_qsa; ++q) {
            bf16_t* dst_chunk = d_mtp_stash_qsa_ik_ + static_cast<size_t>(q) * 16ULL * ID;
            const bf16_t* src_tree = dst_chunk + 8ULL * ID;
            for (int r = 1; r < retained; ++r) {
                std::memcpy(dst_chunk + static_cast<size_t>(prefix_tail + r) * ID,
                            src_tree + static_cast<size_t>(path[r]) * ID, ID * sizeof(bf16_t));
            }
        }

        Qwen4KvPool* pool = state.kv_pool;
        const int n_bt = static_cast<int>(state.pages.size());
        const size_t kv_pool_bytes = pool->kv_layer_bytes();
        const size_t pk_pool_bytes = pool->pk_layer_bytes();
        const bool kv_q8 = pool->is_q8();

        metal_begin_step_batch();
        if (accepted > 0) {
            for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                const auto& lw = w_->layers[li];
                if (lw.is_linear) continue;
                const int q_idx = layer_to_qsa_[li];
                op_qsa_compact_paged_kv(pool->k_layers[q_idx], pool->v_layers[q_idx], kv_pool_bytes,
                                        state.d_block_table, n_bt, base_seq_len,
                                        cfg.num_key_value_heads, cfg.head_dim, accepted, path, kv_q8);
                op_qsa_pool_index_keys_paged(pool->pk_layers[q_idx], pk_pool_bytes,
                                             state.qsa_idx_tail[q_idx],
                                             d_mtp_stash_qsa_ik_ + static_cast<size_t>(q_idx) * 16ULL * ID,
                                             state.d_block_table, n_bt, lw.qsa.index_k_norm,
                                             base_seq_len, retained, cfg.indexer_compress_ratio,
                                             cfg.indexer_head_dim, cfg.rope_theta, cfg.rms_norm_eps);
            }
            if (w_->ple.present && state.ple_conv_state) {
                op_ple_dilated_conv_add(d_hyper_, state.ple_conv_state,
                                        d_mtp_stash_ple_gated_, d_mtp_stash_ple_nconv_,
                                        w_->ple.conv1d_w, accepted, cfg.hc_hidden_size(),
                                        cfg.ple_conv_kernel_size, cfg.ngram_size);
            }
            for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                const auto& lw = w_->layers[li];
                if (!lw.is_linear) continue;
                const int g_idx = layer_to_linear_[li];
                op_gdn_conv_silu(d_conv_out_, state.gdn_conv_state[g_idx],
                                 d_mtp_stash_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                                 lw.gdn.conv1d_w, accepted, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_recurrence(d_y_or_gate_, state.gdn_ssm_state[g_idx],
                                  d_mtp_stash_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * cdim,
                                  d_mtp_stash_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                                  d_mtp_stash_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMtpDraft * hv,
                                  accepted, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                  cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
        }
        if (alt_mtp_fill_count > 0) {
            encode_mtp_kv_fill_batch(state, nullptr, d_ple_keys_, alt_mtp_fill_count);
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
    }

    const int keep_pages = (state.seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
    if (static_cast<int>(state.pages.size()) > keep_pages) {
        std::vector<int32_t> extra(state.pages.begin() + keep_pages, state.pages.end());
        state.kv_pool->release_pages(extra);
        state.pages.resize(keep_pages);
    }

    return true;
}

// =============================================================================
// Wave M1: Dynamic Multi-Step 1207 MTP + Per-Stream Suffix (W=2..4, W*(K+1)<=16)
// =============================================================================

bool Qwen4Runner::mtp_decode_step_multi_k(MultiMtpDecodeItem* items,
                                          int num_streams,
                                          int K,
                                          const bool* suf_hit,
                                          const int32_t suf_drafts[][8],
                                          bool all_suf_hit,
                                          std::string* err) {
    const auto& cfg = w_->cfg;
    const auto& mtp = w_->mtp;
    const auto& hlo = HloConfig::get();
    const int W = num_streams;
    const int T_per = K + 1;
    const int M = W * T_per;
    if (W < 2 || W > 4 || K < 2 || M > kMaxMultiVerifyRows) {
        if (err) *err = "invalid mtp_decode_step_multi_k arguments";
        return false;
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

    Qwen4KvPool* shared_pool = items[0].state->kv_pool;
    int pos_anchor[kMaxMultiWays] = {0};
    int mtp_pos_saved[kMaxMultiWays] = {0};
    bool had_valid_pf[kMaxMultiWays] = {};
    int32_t pf_tok_saved[kMaxMultiWays] = {0};
    int pf_pos_saved[kMaxMultiWays] = {0};

    for (int s = 0; s < W; ++s) {
        auto* st = items[s].state;
        if (!st->ensure_pages_for(st->seq_len + T_per, err)) return false;
        if (static_cast<int>(st->pages.size()) > bt_stride_) {
            if (err) *err = "multi-K block_table exceeds runner bt_stride";
            return false;
        }
        pos_anchor[s] = st->seq_len;
        const bool vpf = st->mtp_pending_fill &&
                         (st->mtp_pending_fill_hidden != nullptr) &&
                         (st->mtp_pending_fill_pos == st->mtp_seq_len) &&
                         (st->mtp_pending_fill_pos >= 0) &&
                         (st->mtp_pending_fill_pos + K + 2 < st->mtp_max_seq_len);
        had_valid_pf[s] = vpf;
        if (vpf) {
            pf_tok_saved[s] = st->mtp_pending_fill_tok;
            pf_pos_saved[s] = st->mtp_pending_fill_pos;
        }
        st->mtp_pending_fill = false;
        mtp_pos_saved[s] = st->mtp_seq_len;
    }

    // -------------------------------------------------------------------------
    // Phase 1: Batched M=W K-Step 1207 MTP Draft (skipped completely if all_suf_hit!)
    //   - Greedy (all streams): Single-CB zero-sync K-step chain into d_argmax_[0..W*K-1].
    //   - Any stochastic stream: K serial batched steps capturing exact draft_probs[s][d].
    //   - Per-stream blending: streams with suf_hit[s] override with zero-cost Suffix draft.
    // -------------------------------------------------------------------------
    int32_t final_drafts[kMaxMultiWays][8] = {};
    bool stream_used_suffix[kMaxMultiWays] = {};
    std::vector<std::vector<float>> draft_probs[kMaxMultiWays];

    if (all_suf_hit) {
        for (int s = 0; s < W; ++s) {
            stream_used_suffix[s] = true;
            for (int d = 0; d < K; ++d) final_drafts[s][d] = suf_drafts[s][d];
        }
    } else {
        bool any_stochastic = false;
        for (int s = 0; s < W; ++s) {
            if (items[s].sp.needs_host_sampling()) any_stochastic = true;
            std::memcpy(d_mtp_hyper_ + static_cast<size_t>(s) * HC,
                        items[s].state->last_backbone_hidden, HC * sizeof(bf16_t));
            d_tokens_[s] = items[s].anchor_token;
        }

        // Stage any pending lazy MTP KV fills into d_multi_mtp_hyper_[0..pf_cnt-1] + d_tokens_[W..W+pf_cnt-1]
        int pf_streams[kMaxMultiWays] = {0};
        int pf_cnt = 0;
        for (int s = 0; s < W; ++s) {
            if (had_valid_pf[s]) {
                std::memcpy(d_multi_mtp_hyper_ + static_cast<size_t>(pf_cnt) * HC,
                            items[s].state->mtp_pending_fill_hidden, HC * sizeof(bf16_t));
                d_tokens_[W + pf_cnt] = pf_tok_saved[s];
                pf_streams[pf_cnt] = s;
                ++pf_cnt;
            }
        }

        int32_t active_chunks[64] = {0};
        int num_chunks = 0;
        if (hlo.use_mtp_shortlist) {
            uint64_t union_mask = 0;
            for (int s = 0; s < W; ++s) {
                union_mask |= active_chunks_mask_from_blocks(
                    items[s].state->suffix_index.active_vocab_blocks(), cfg.vocab_size);
            }
            num_chunks = build_active_vocab_chunks(union_mask, cfg.vocab_size, active_chunks);
        }
        const int shortlist_v = num_chunks * 4096;
        const auto& lw0 = mtp.layer0;

        auto encode_pending_fills = [&]() {
            if (pf_cnt <= 0) return;
            op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, pf_cnt, 1, W);
            op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, pf_cnt, cfg.hidden_size, cfg.rms_norm_eps);
            op_rmsnorm(d_mtp_hid_norm_, d_multi_mtp_hyper_, mtp.pre_fc_norm_hidden, pf_cnt, cfg.hc_hidden_size(), cfg.rms_norm_eps);
            op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, pf_cnt, false);
            op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, pf_cnt * cfg.hc_count, false);
            op_mtp_fuse_add(d_multi_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, pf_cnt, cfg.hc_count, cfg.hidden_size);
            run_hc_block(lw0.attn_hc, d_multi_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, pf_cnt);
            if (lw0.qsa.qkv_idx_proj.valid()) {
                op_linear(d_proj_fused_, nullptr, d_mixed_, lw0.qsa.qkv_idx_proj, pf_cnt, false);
                if (pf_cnt == 1) {
                    const bf16_t* mqp = d_proj_fused_;
                    const bf16_t* mkp = mqp + 2 * Q_DIM;
                    const bf16_t* mvp = mkp + KV_DIM;
                    const bf16_t* mip = mvp + KV_DIM;
                    auto* st = items[pf_streams[0]].state;
                    const int fpos = pf_pos_saved[pf_streams[0]];
                    op_qsa_qkv_prep(d_z_or_q_, d_y_or_gate_,
                                    st->mtp_k_cache, st->mtp_v_cache,
                                    d_idx_q_, st->mtp_idx_k_cache,
                                    mqp, mkp, mvp, mip,
                                    lw0.qsa.q_norm_scale, lw0.qsa.k_norm_scale, lw0.qsa.index_q_norm,
                                    1, fpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                    cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                    cfg.mtp_rope_theta, cfg.rms_norm_eps);
                    st->mtp_seq_len = fpos + 1;
                    mtp_pos_saved[pf_streams[0]] = st->mtp_seq_len;
                    const int m_comp = st->mtp_seq_len / cfg.indexer_compress_ratio;
                    if (m_comp > cfg.indexer_block_topk() && st->mtp_pooled_blocks < m_comp) {
                        op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                               lw0.qsa.index_k_norm, st->mtp_pooled_blocks,
                                               m_comp - st->mtp_pooled_blocks,
                                               cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                               cfg.mtp_rope_theta, cfg.rms_norm_eps);
                        st->mtp_pooled_blocks = m_comp;
                    }
                    return;
                }
                op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, pf_cnt,
                               static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                               static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
            } else {
                op_linear(d_qkv_, nullptr, d_mixed_, lw0.qsa.q_proj, pf_cnt, false);
                op_linear(d_a_or_k_, nullptr, d_mixed_, lw0.qsa.k_proj, pf_cnt, false);
                op_linear(d_b_or_v_, nullptr, d_mixed_, lw0.qsa.v_proj, pf_cnt, false);
                op_linear(d_idx_qk_, nullptr, d_mixed_, lw0.qsa.index_qk_proj, pf_cnt, false);
            }
            for (int k = 0; k < pf_cnt; ++k) {
                const int s = pf_streams[k];
                auto* st = items[s].state;
                const int fpos = pf_pos_saved[s];
                op_qsa_qkv_prep(d_z_or_q_ + static_cast<size_t>(k) * Q_DIM,
                                d_y_or_gate_ + static_cast<size_t>(k) * Q_DIM,
                                st->mtp_k_cache, st->mtp_v_cache,
                                d_idx_q_ + static_cast<size_t>(k) * IDX_Q, st->mtp_idx_k_cache,
                                d_qkv_ + static_cast<size_t>(k) * (2 * Q_DIM),
                                d_a_or_k_ + static_cast<size_t>(k) * KV_DIM,
                                d_b_or_v_ + static_cast<size_t>(k) * KV_DIM,
                                d_idx_qk_ + static_cast<size_t>(k) * IDX_QK,
                                lw0.qsa.q_norm_scale, lw0.qsa.k_norm_scale, lw0.qsa.index_q_norm,
                                1, fpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                cfg.mtp_rope_theta, cfg.rms_norm_eps);
                st->mtp_seq_len = fpos + 1;
                mtp_pos_saved[s] = st->mtp_seq_len;
                const int m_comp = st->mtp_seq_len / cfg.indexer_compress_ratio;
                if (m_comp > cfg.indexer_block_topk() && st->mtp_pooled_blocks < m_comp) {
                    op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                           lw0.qsa.index_k_norm, st->mtp_pooled_blocks,
                                           m_comp - st->mtp_pooled_blocks,
                                           cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                           cfg.mtp_rope_theta, cfg.rms_norm_eps);
                    st->mtp_pooled_blocks = m_comp;
                }
            }
        };

        auto encode_mtp_multi_step = [&](const int32_t* tok_buf, int tok_off, int step_d, int out_off) {
            op_embed_gather(d_mtp_emb_, tok_buf, w_->embed_tokens, W, 1, tok_off);
            op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, W, cfg.hidden_size, cfg.rms_norm_eps);
            op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, W, cfg.hc_hidden_size(), cfg.rms_norm_eps);
            op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, W, false);
            op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, W * cfg.hc_count, false);
            op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, W, cfg.hc_count, cfg.hidden_size);

            run_hc_block(lw0.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, W);
            if (lw0.qsa.qkv_idx_proj.valid()) {
                op_linear(d_proj_fused_, nullptr, d_mixed_, lw0.qsa.qkv_idx_proj, W, false);
                op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, W,
                               static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                               static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
            } else {
                op_linear(d_qkv_, nullptr, d_mixed_, lw0.qsa.q_proj, W, false);
                op_linear(d_a_or_k_, nullptr, d_mixed_, lw0.qsa.k_proj, W, false);
                op_linear(d_b_or_v_, nullptr, d_mixed_, lw0.qsa.v_proj, W, false);
                op_linear(d_idx_qk_, nullptr, d_mixed_, lw0.qsa.index_qk_proj, W, false);
            }

            for (int s = 0; s < W; ++s) {
                auto* st = items[s].state;
                const int mpos = mtp_pos_saved[s] + step_d;
                op_qsa_qkv_prep(d_z_or_q_ + static_cast<size_t>(s) * Q_DIM,
                                d_y_or_gate_ + static_cast<size_t>(s) * Q_DIM,
                                st->mtp_k_cache, st->mtp_v_cache,
                                d_idx_q_ + static_cast<size_t>(s) * IDX_Q, st->mtp_idx_k_cache,
                                d_qkv_ + static_cast<size_t>(s) * (2 * Q_DIM),
                                d_a_or_k_ + static_cast<size_t>(s) * KV_DIM,
                                d_b_or_v_ + static_cast<size_t>(s) * KV_DIM,
                                d_idx_qk_ + static_cast<size_t>(s) * IDX_QK,
                                lw0.qsa.q_norm_scale, lw0.qsa.k_norm_scale, lw0.qsa.index_q_norm,
                                1, mpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                cfg.mtp_rope_theta, cfg.rms_norm_eps);
                const int new_mlen = mpos + 1;
                const int m_comp = new_mlen / cfg.indexer_compress_ratio;
                int32_t* sel_s = d_sel_blocks_ + static_cast<size_t>(s) * cfg.indexer_block_topk();
                if (m_comp > cfg.indexer_block_topk()) {
                    if (st->mtp_pooled_blocks < m_comp) {
                        op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                               lw0.qsa.index_k_norm, st->mtp_pooled_blocks,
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
            op_linear(d_branch_, nullptr, d_attn_out_, lw0.qsa.o_proj, W, false);
            run_hc_block(lw0.mlp_hc, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, W);
            run_moe_block(lw0.moe, d_mixed_, d_branch_, W);
            run_hc_block(mtp.final_mixer, d_mtp_hyper_, d_branch_, d_inj_w_, true, d_mixed_, nullptr, false, W);
            if (num_chunks > 0) {
                op_linear_chunks_f32(d_logits_, d_mixed_, w_->lm_head, W, active_chunks, num_chunks);
                op_argmax_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                  d_logits_, W, shortlist_v, active_chunks, num_chunks);
            } else {
                op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, W, true);
                op_argmax_indexed(d_argmax_, out_off, d_argmax_pv_, d_argmax_pi_,
                                  d_logits_, W, cfg.vocab_size, nullptr, 0);
            }
        };

        if (!any_stochastic && hlo.use_spec_single_cb_draft) {
            // Greedy Single-CB Chained Batched K-Step Draft (ZERO mid-draft sync!)
            metal_begin_step_batch();
            {
                ScopedMetalProfTag ptag("mtp_multi_k_draft");
                encode_pending_fills();
                for (int d = 0; d < K; ++d) {
                    const int32_t* tok_src = (d == 0) ? d_tokens_ : d_argmax_;
                    const int tok_off = (d == 0) ? 0 : (d - 1) * W;
                    encode_mtp_multi_step(tok_src, tok_off, d, d * W);
                }
            }
            metal_end_step_batch();
            if (!metal_sync(err)) return false;

            for (int s = 0; s < W; ++s) {
                items[s].state->mtp_seq_len = mtp_pos_saved[s] + K;
                if (suf_hit[s]) {
                    stream_used_suffix[s] = true;
                    for (int d = 0; d < K; ++d) final_drafts[s][d] = suf_drafts[s][d];
                } else {
                    stream_used_suffix[s] = false;
                    for (int d = 0; d < K; ++d) final_drafts[s][d] = d_argmax_[d * W + s];
                }
            }
        } else {
            // Stochastic (exact q_d for lossless rejection sampling) OR serial multi-step draft
            std::unordered_map<int32_t, int> draft_counts[kMaxMultiWays];
            for (int s = 0; s < W; ++s) {
                if (items[s].sp.needs_host_sampling() && !suf_hit[s]) {
                    draft_probs[s].resize(static_cast<size_t>(K));
                    if (items[s].sp.has_penalties() && items[s].token_counts != nullptr) {
                        draft_counts[s] = *items[s].token_counts;
                    }
                }
            }
            const size_t logit_stride = static_cast<size_t>(num_chunks > 0 ? shortlist_v : cfg.vocab_size);
            int32_t cur_toks[kMaxMultiWays] = {0};
            for (int s = 0; s < W; ++s) cur_toks[s] = items[s].anchor_token;

            for (int d = 0; d < K; ++d) {
                for (int s = 0; s < W; ++s) d_tokens_[s] = cur_toks[s];
                metal_begin_step_batch();
                if (d == 0) encode_pending_fills();
                encode_mtp_multi_step(d_tokens_, 0, d, 0);
                metal_end_step_batch();
                if (!metal_sync(err)) return false;

                for (int s = 0; s < W; ++s) {
                    items[s].state->mtp_seq_len = mtp_pos_saved[s] + d + 1;
                    if (suf_hit[s]) {
                        cur_toks[s] = d_argmax_[s];
                    } else if (items[s].sp.needs_host_sampling()) {
                        const std::unordered_map<int32_t, int>* dc_ptr =
                            (items[s].sp.has_penalties() && items[s].token_counts != nullptr)
                                ? &draft_counts[s]
                                : nullptr;
                        const float* row_l = d_logits_ + static_cast<size_t>(s) * logit_stride;
                        if (num_chunks > 0) {
                            std::vector<float> full_logits(static_cast<size_t>(cfg.vocab_size), -1e30f);
                            for (int ci = 0; ci < num_chunks; ++ci) {
                                const int base_v = active_chunks[ci] * 4096;
                                const int cnt = std::min(4096, cfg.vocab_size - base_v);
                                if (cnt > 0) {
                                    std::memcpy(full_logits.data() + static_cast<size_t>(base_v),
                                                row_l + static_cast<size_t>(ci) * 4096ULL,
                                                static_cast<size_t>(cnt) * sizeof(float));
                                }
                            }
                            compute_sampling_probs(full_logits.data(), cfg.vocab_size, items[s].sp,
                                                   draft_probs[s][static_cast<size_t>(d)], dc_ptr);
                        } else {
                            compute_sampling_probs(row_l, cfg.vocab_size, items[s].sp,
                                                   draft_probs[s][static_cast<size_t>(d)], dc_ptr);
                        }
                        const int32_t sampled = sample_from_probs_host(
                            draft_probs[s][static_cast<size_t>(d)], items[s].sp.seed,
                            static_cast<uint64_t>(pos_anchor[s] + d + 1) ^ 0xD1B54A32D192ED03ULL);
                        final_drafts[s][d] = sampled;
                        if (dc_ptr) draft_counts[s][sampled] += 1;
                        cur_toks[s] = sampled;
                    } else {
                        final_drafts[s][d] = d_argmax_[s];
                        cur_toks[s] = d_argmax_[s];
                    }
                }
            }
            for (int s = 0; s < W; ++s) {
                if (suf_hit[s]) {
                    stream_used_suffix[s] = true;
                    for (int d = 0; d < K; ++d) final_drafts[s][d] = suf_drafts[s][d];
                } else {
                    stream_used_suffix[s] = false;
                }
            }
        }
    }

    int kv_len_arr[kMaxMultiVerifyRows] = {0};
    int complete_blocks_arr[kMaxMultiVerifyRows] = {0};
    int use_sparse_arr[kMaxMultiVerifyRows] = {0};

    for (int s = 0; s < W; ++s) {
        auto* st = items[s].state;
        for (int t = 0; t < T_per; ++t) {
            const int r = s * T_per + t;
            d_tokens_[r] = (t == 0) ? items[s].anchor_token : final_drafts[s][t - 1];
            std::memcpy(d_bt_multi_ + static_cast<size_t>(r) * bt_stride_,
                        st->pages.data(), st->pages.size() * sizeof(int32_t));
            kv_len_arr[r] = pos_anchor[s] + t + 1;
            complete_blocks_arr[r] = kv_len_arr[r] / cfg.indexer_compress_ratio;
            use_sparse_arr[r] = (complete_blocks_arr[r] > cfg.indexer_block_topk()) ? 1 : 0;
        }
    }

    // Gather PLE n-grams contiguously per stream
    const int dec_ple_slot = (ple_prefetch_slot_ >= 0) ? (1 - ple_prefetch_slot_) : 0;
    if (w_->ple.present) {
        const int nh = cfg.ple_ngram_heads();
        std::vector<int64_t> ngram_ids(static_cast<size_t>(M) * nh);
        for (int s = 0; s < W; ++s) {
            const int64_t prev_h[2] = {items[s].state->ple_token_history[0],
                                       items[s].state->ple_token_history[1]};
            int64_t dummy_h[2] = {0, 0};
            compute_ple_ngram_ids(prev_h, d_tokens_ + s * T_per, T_per,
                                  ngram_ids.data() + static_cast<size_t>(s * T_per) * nh, dummy_h);
        }
        w_->gather_ple_embeddings_cpu(ngram_ids.data(), M, d_ple_emb_[dec_ple_slot]);
    }

    // Phase 2: Zero-Backup Batched Backbone Verify (M = W * (K + 1) <= 16, zero-SRAM MoE!)
    metal_begin_step_batch();
    {
        ScopedMetalProfTag ptag("embed_gather");
        op_embed_gather(d_hyper_, d_tokens_, w_->embed_tokens, M, cfg.hc_count);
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
                op_hc_write_only(d_hyper_, d_branch_, d_inj_w_, M, cfg.hc_count, cfg.hidden_size);
                has_pending_write = false;
            }
            op_linear(d_ple_keys_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.key_proj, M, false);
            op_linear(d_ple_vals_, nullptr, d_ple_emb_[dec_ple_slot], w_->ple.value_proj, M, false);
            op_ple_gate_norm(d_ple_gated_, d_ple_nconv_, d_ple_keys_, d_ple_vals_, d_hyper_,
                             w_->ple.norm_key_scale, w_->ple.norm_query_scale, w_->ple.norm_conv_scale,
                             M, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
            (void)metal_copy_d2d_async(d_multi_mtp_ple_gated_, d_ple_gated_,
                                       static_cast<size_t>(M) * HC * sizeof(bf16_t));
            (void)metal_copy_d2d_async(d_multi_mtp_ple_nconv_, d_ple_nconv_,
                                       static_cast<size_t>(M) * HC * sizeof(bf16_t));
            bf16_t* ple_states[kMaxMultiWays] = {nullptr};
            for (int s = 0; s < W; ++s) ple_states[s] = items[s].state->ple_conv_state;
            op_ple_dilated_conv_add_multi_verify_k(d_hyper_, ple_states, W, T_per,
                                                   d_ple_gated_, d_ple_nconv_,
                                                   w_->ple.conv1d_w, cfg.hc_hidden_size(),
                                                   cfg.ple_conv_kernel_size, cfg.ngram_size);
        }

        run_hc_block(lw.attn_hc, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                     d_mixed_, d_inj_w_, true, M);

        if (lw.is_linear) {
            const int g_idx = layer_to_linear_[li];
            {
                ScopedMetalProfTag ptag("gdn_in_proj");
                if (lw.gdn.in_proj_all.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.gdn.in_proj_all, M, false);
                    op_split4_rows(d_qkv_, d_z_or_q_, d_a_or_k_, d_b_or_v_, d_proj_fused_, M,
                                   cfg.gdn_conv_dim(), cfg.gdn_value_dim(),
                                   cfg.linear_num_value_heads, cfg.linear_num_value_heads);
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.gdn.in_proj_qkv, M, false);
                    op_linear(d_z_or_q_, nullptr, d_mixed_, lw.gdn.in_proj_z, M, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.gdn.in_proj_a, M, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.gdn.in_proj_b, M, false);
                }
            }
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_qkv_ + static_cast<size_t>(g_idx) * kMaxMultiVerifyRows * cdim,
                d_qkv_, static_cast<size_t>(M) * cdim * sizeof(bf16_t));
            bf16_t* gdn_convs[kMaxMultiWays] = {nullptr};
            float* gdn_ssms[kMaxMultiWays] = {nullptr};
            for (int s = 0; s < W; ++s) {
                gdn_convs[s] = items[s].state->gdn_conv_state[g_idx];
                gdn_ssms[s] = items[s].state->gdn_ssm_state[g_idx];
            }
            {
                ScopedMetalProfTag ptag("gdn_conv_prep");
                op_gdn_conv_silu_multi_verify_k(d_conv_out_, gdn_convs, W, T_per, d_qkv_,
                                                lw.gdn.conv1d_w, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                op_gdn_qk_norm_gates(d_conv_out_, d_g_, d_beta_, d_a_or_k_, d_b_or_v_,
                                     lw.gdn.A_log, lw.gdn.dt_bias, M,
                                     cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_conv_ + static_cast<size_t>(g_idx) * kMaxMultiVerifyRows * cdim,
                d_conv_out_, static_cast<size_t>(M) * cdim * sizeof(bf16_t));
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_g_ + static_cast<size_t>(g_idx) * kMaxMultiVerifyRows * hv,
                d_g_, static_cast<size_t>(M) * hv * sizeof(float));
            (void)metal_copy_d2d_async(
                d_multi_mtp_gdn_beta_ + static_cast<size_t>(g_idx) * kMaxMultiVerifyRows * hv,
                d_beta_, static_cast<size_t>(M) * hv * sizeof(float));
            {
                ScopedMetalProfTag ptag("gdn_recurrence");
                op_gdn_recurrence_multi_verify_k(d_y_or_gate_, gdn_ssms, W, T_per,
                                                 d_conv_out_, d_g_, d_beta_,
                                                 cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                                 cfg.linear_num_value_heads, cfg.linear_value_head_dim);
            }
            {
                ScopedMetalProfTag ptag("gdn_norm_out");
                op_gdn_gated_rmsnorm(d_y_or_gate_, d_z_or_q_, lw.gdn.norm_w, M,
                                     cfg.linear_num_value_heads, cfg.linear_value_head_dim,
                                     cfg.output_gate_sigmoid, cfg.rms_norm_eps);
                op_linear(d_branch_, nullptr, d_y_or_gate_, lw.gdn.out_proj, M, false);
            }
        } else {
            const int q_idx = layer_to_qsa_[li];
            {
                ScopedMetalProfTag ptag("qsa_qkv_proj");
                if (lw.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw.qsa.qkv_idx_proj, M, false);
                    op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, M,
                                   static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                                   static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw.qsa.q_proj, M, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw.qsa.k_proj, M, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw.qsa.v_proj, M, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw.qsa.index_qk_proj, M, false);
                }
            }
            {
                ScopedMetalProfTag ptag("qsa_prep_pool");
                for (int s = 0; s < W; ++s) {
                    auto* st = items[s].state;
                    const size_t r0 = static_cast<size_t>(s * T_per);
                    const int n_bt = static_cast<int>(st->pages.size());
                    bf16_t* ik_stash_s = d_multi_mtp_qsa_tail_ +
                        (static_cast<size_t>(q_idx) * kMaxMultiWays + static_cast<size_t>(s)) * 12ULL * ID;
                    op_qsa_qkv_prep_paged(d_z_or_q_ + r0 * Q_DIM, d_y_or_gate_ + r0 * Q_DIM,
                                          shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                          d_idx_q_ + r0 * IDX_Q, ik_stash_s,
                                          st->qsa_idx_tail[q_idx], st->d_block_table, n_bt,
                                          d_qkv_ + r0 * (2 * Q_DIM), d_a_or_k_ + r0 * KV_DIM,
                                          d_b_or_v_ + r0 * KV_DIM, d_idx_qk_ + r0 * IDX_QK,
                                          lw.qsa.q_norm_scale, lw.qsa.k_norm_scale, lw.qsa.index_q_norm,
                                          T_per, pos_anchor[s], cfg.num_attention_heads, cfg.num_key_value_heads,
                                          cfg.head_dim, cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                          cfg.rope_theta, cfg.rms_norm_eps, kv_q8);
                    op_qsa_pool_index_keys_paged(shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                                 d_idx_k_chunk_, ik_stash_s,
                                                 st->d_block_table, n_bt, lw.qsa.index_k_norm,
                                                 pos_anchor[s], T_per, cfg.indexer_compress_ratio,
                                                 cfg.indexer_head_dim, cfg.rope_theta, cfg.rms_norm_eps);
                }
            }
            {
                ScopedMetalProfTag ptag("qsa_indexer");
                op_qsa_indexer_select_paged_multi(d_sel_blocks_, d_idx_scores_, static_cast<int>(max_blocks),
                                                  d_idx_q_, shared_pool->pk_layers[q_idx], pk_pool_bytes,
                                                  d_bt_multi_, bt_stride_,
                                                  complete_blocks_arr, use_sparse_arr, M,
                                                  cfg.indexer_n_heads, cfg.indexer_head_dim,
                                                  cfg.indexer_compress_ratio, cfg.indexer_block_topk());
            }
            {
                ScopedMetalProfTag ptag("qsa_attn");
                op_qsa_decode_attn_paged_multi(d_attn_out_, d_qsa_part_o_, d_qsa_part_ml_,
                                               d_z_or_q_, d_y_or_gate_,
                                               shared_pool->k_layers[q_idx], shared_pool->v_layers[q_idx], kv_pool_bytes,
                                               d_bt_multi_, bt_stride_, d_sel_blocks_,
                                               kv_len_arr, use_sparse_arr, M,
                                               cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                               cfg.indexer_compress_ratio, cfg.indexer_block_topk(), kv_q8);
            }
            {
                ScopedMetalProfTag ptag("qsa_o_proj");
                op_linear(d_branch_, nullptr, d_attn_out_, lw.qsa.o_proj, M, false);
            }
        }

        run_hc_block(lw.mlp_hc, d_hyper_, d_branch_, d_inj_w_, true, d_mixed_, d_inj_w_, true, M);
        run_moe_block(lw.moe, d_mixed_, d_branch_, M);
        has_pending_write = true;
    }

    run_hc_block(w_->final_mixer, d_hyper_, d_branch_, d_inj_w_, has_pending_write,
                 d_mixed_, nullptr, false, M);
    {
        ScopedMetalProfTag ptag("lm_head_argmax");
        op_linear(nullptr, d_logits_, d_mixed_, w_->lm_head, M, true);
        op_argmax(d_argmax_, d_argmax_pv_, d_argmax_pi_, d_logits_, M, cfg.vocab_size);
    }

    metal_end_step_batch();
    if (!metal_sync(err)) return false;

    // Phase 3: Independent Per-Stream Rule-A Verification + Accepted-Only Commit + Warm MTP KV Sync!
    int accepted_arr[kMaxMultiWays] = {0};
    bool any_accepted = false;
    int total_acc = 0;

    // Suffix-stream MTP KV preservation queue (staged into d_ple_keys_[0..fill_total-1] & fill_toks)
    int32_t fill_toks[32] = {0};
    int fill_stream[32] = {0};
    int fill_pos[32] = {0};
    int fill_total = 0;

    for (int s = 0; s < W; ++s) {
        auto* st = items[s].state;
        const int r0 = s * T_per;
        items[s].out_emitted_tokens->clear();
        int acc = 0;

        if (!items[s].sp.needs_host_sampling()) {
            for (int d = 0; d <= K; ++d) {
                const int32_t tok = d_argmax_[r0 + d];
                items[s].out_emitted_tokens->push_back(tok);
                if (d < K && tok == final_drafts[s][d]) {
                    ++acc;
                } else {
                    break;
                }
            }
        } else {
            std::unordered_map<int32_t, int> running_counts;
            const bool use_pen = items[s].sp.has_penalties() && (items[s].token_counts != nullptr);
            if (use_pen) running_counts = *items[s].token_counts;
            std::vector<float> target_probs;
            for (int d = 0; d <= K; ++d) {
                const float* row_logits = d_logits_ + static_cast<size_t>(r0 + d) * cfg.vocab_size;
                compute_sampling_probs(row_logits, cfg.vocab_size, items[s].sp, target_probs,
                                       use_pen ? &running_counts : nullptr);
                if (d < K) {
                    const std::vector<float>* q_ptr =
                        (!stream_used_suffix[s] && !draft_probs[s].empty() &&
                         static_cast<size_t>(d) < draft_probs[s].size())
                            ? &draft_probs[s][static_cast<size_t>(d)]
                            : nullptr;
                    const SpecVerifyResult vr = speculative_verify_step_probs(
                        target_probs, q_ptr, final_drafts[s][d],
                        items[s].sp.seed, static_cast<uint64_t>(pos_anchor[s] + d + 1));
                    items[s].out_emitted_tokens->push_back(vr.emitted_token);
                    if (vr.accepted) {
                        ++acc;
                        if (use_pen) running_counts[vr.emitted_token] += 1;
                    } else {
                        break;
                    }
                } else {
                    const int32_t bonus = sample_from_probs_host(
                        target_probs, items[s].sp.seed, static_cast<uint64_t>(pos_anchor[s] + K + 1));
                    items[s].out_emitted_tokens->push_back(bonus);
                }
            }
        }

        accepted_arr[s] = acc;
        if (acc > 0) any_accepted = true;
        total_acc += acc;

        const int retained = acc + 1;
        st->seq_len = pos_anchor[s] + retained;
        for (int t = 0; t < retained; ++t) {
            const int32_t tk = d_tokens_[r0 + t];
            st->suffix_index.append_token(tk);
            st->ple_token_history[0] = st->ple_token_history[1];
            st->ple_token_history[1] = tk;
        }
        st->suffix_index.note_round_outcome(stream_used_suffix[s], stream_used_suffix[s] ? 4 : 0, acc);
        if (!items[s].out_emitted_tokens->empty()) {
            st->suffix_index.mark_vocab_token(items[s].out_emitted_tokens->back());
        }

        // Warm MTP KV bookkeeping + unbiased step-0 acceptance EMA (BEFORE overwriting last_backbone_hidden!)
        if (!stream_used_suffix[s]) {
            const float d0_ok = (acc >= 1) ? 1.0f : 0.0f;
            st->mtp_acc_ema = 0.65f * st->mtp_acc_ema + 0.35f * d0_ok;
            if (acc == K) {
                st->mtp_seq_len = mtp_pos_saved[s] + K;
                st->mtp_pooled_blocks = std::min(st->mtp_pooled_blocks, st->mtp_seq_len / cfg.indexer_compress_ratio);
                if (st->mtp_pending_fill_hidden) {
                    std::memcpy(st->mtp_pending_fill_hidden,
                                d_hyper_ + static_cast<size_t>(r0 + K - 1) * HC, HC * sizeof(bf16_t));
                    st->mtp_pending_fill_tok = final_drafts[s][K - 1];
                    st->mtp_pending_fill_pos = mtp_pos_saved[s] + K;
                    st->mtp_pending_fill = true;
                }
            } else {
                st->mtp_seq_len = mtp_pos_saved[s] + retained;
                st->mtp_pooled_blocks = std::min(st->mtp_pooled_blocks, st->mtp_seq_len / cfg.indexer_compress_ratio);
                st->mtp_pending_fill = false;
            }
        } else {
            // Rewind MTP KV to exact pre-Phase-1 position and refill retained committed tokens!
            st->mtp_seq_len = mtp_pos_saved[s];
            st->mtp_pooled_blocks = std::min(st->mtp_pooled_blocks, st->mtp_seq_len / cfg.indexer_compress_ratio);
            st->mtp_pending_fill = false;
            const int need_pf = (all_suf_hit && had_valid_pf[s]) ? 1 : 0;
            if (hlo.use_spec_mtp_prefill && st->mtp_k_cache != nullptr &&
                st->last_backbone_hidden != nullptr &&
                st->mtp_seq_len + need_pf + retained + 4 < st->mtp_max_seq_len &&
                fill_total + need_pf + retained <= 32) {
                int cur_mpos = st->mtp_seq_len;
                if (need_pf) {
                    std::memcpy(d_ple_keys_ + static_cast<size_t>(fill_total) * HC,
                                st->mtp_pending_fill_hidden, HC * sizeof(bf16_t));
                    fill_toks[fill_total] = pf_tok_saved[s];
                    fill_stream[fill_total] = s;
                    fill_pos[fill_total] = cur_mpos++;
                    ++fill_total;
                }
                std::memcpy(d_ple_keys_ + static_cast<size_t>(fill_total) * HC,
                            st->last_backbone_hidden, HC * sizeof(bf16_t));
                fill_toks[fill_total] = d_tokens_[r0 + 0];
                fill_stream[fill_total] = s;
                fill_pos[fill_total] = cur_mpos++;
                ++fill_total;
                for (int r = 1; r < retained; ++r) {
                    std::memcpy(d_ple_keys_ + static_cast<size_t>(fill_total) * HC,
                                d_hyper_ + static_cast<size_t>(r0 + r - 1) * HC, HC * sizeof(bf16_t));
                    fill_toks[fill_total] = d_tokens_[r0 + r];
                    fill_stream[fill_total] = s;
                    fill_pos[fill_total] = cur_mpos++;
                    ++fill_total;
                }
                st->mtp_seq_len = cur_mpos;
            } else {
                st->mtp_seq_len = 0;
                st->mtp_pooled_blocks = 0;
            }
        }

        std::memcpy(st->last_backbone_hidden,
                    d_hyper_ + static_cast<size_t>(r0 + acc) * HC, HC * sizeof(bf16_t));

        const int total_raw = (pos_anchor[s] & 3) + retained;
        const int tail_start = (total_raw / 4) * 4;
        const int new_tail_len = total_raw - tail_start;
        for (int q = 0; q < n_qsa; ++q) {
            st->qsa_pooled_blocks[q] = st->seq_len / cfg.indexer_compress_ratio;
            if (new_tail_len > 0) {
                const bf16_t* ik_stash_s = d_multi_mtp_qsa_tail_ +
                    (static_cast<size_t>(q) * kMaxMultiWays + static_cast<size_t>(s)) * 12ULL * ID;
                std::memcpy(st->qsa_idx_tail[q],
                            ik_stash_s + static_cast<size_t>(tail_start) * ID,
                            static_cast<size_t>(new_tail_len) * ID * sizeof(bf16_t));
            }
        }
        const int keep_pages = (st->seq_len + Qwen4KvPool::kPageTokens - 1) / Qwen4KvPool::kPageTokens;
        if (static_cast<int>(st->pages.size()) > keep_pages) {
            std::vector<int32_t> extra(st->pages.begin() + keep_pages, st->pages.end());
            st->kv_pool->release_pages(extra);
            st->pages.resize(keep_pages);
        }
    }

    HloCounters::get().multi_mtp_steps.fetch_add(1, std::memory_order_relaxed);
    HloCounters::get().multi_mtp_drafts.fetch_add(static_cast<uint64_t>(W * K), std::memory_order_relaxed);
    HloCounters::get().multi_mtp_accepted.fetch_add(static_cast<uint64_t>(total_acc), std::memory_order_relaxed);
    if (all_suf_hit) {
        HloCounters::get().spec_multi_sufk_steps.fetch_add(1, std::memory_order_relaxed);
        HloCounters::get().spec_multi_sufk_accepted.fetch_add(static_cast<uint64_t>(total_acc), std::memory_order_relaxed);
    } else {
        HloCounters::get().spec_multi_mtpk_steps.fetch_add(1, std::memory_order_relaxed);
        HloCounters::get().spec_multi_mtpk_accepted.fetch_add(static_cast<uint64_t>(total_acc), std::memory_order_relaxed);
    }

    if (any_accepted || fill_total > 0) {
        if (fill_total > 0) {
            std::memcpy(d_tokens_, fill_toks, static_cast<size_t>(fill_total) * sizeof(int32_t));
        }
        metal_begin_step_batch();
        if (any_accepted) {
            for (int s = 0; s < W; ++s) {
                const int acc = accepted_arr[s];
                if (acc <= 0) continue;
                auto* st = items[s].state;
                const size_t r1 = static_cast<size_t>(s * T_per + 1);
                if (w_->ple.present && st->ple_conv_state) {
                    op_ple_dilated_conv_add(d_hyper_, st->ple_conv_state,
                                            d_multi_mtp_ple_gated_ + r1 * HC,
                                            d_multi_mtp_ple_nconv_ + r1 * HC,
                                            w_->ple.conv1d_w, acc, cfg.hc_hidden_size(),
                                            cfg.ple_conv_kernel_size, cfg.ngram_size);
                }
                for (int li = 0; li < cfg.num_hidden_layers; ++li) {
                    const auto& lw = w_->layers[li];
                    if (!lw.is_linear) continue;
                    const int g_idx = layer_to_linear_[li];
                    const size_t g_off = static_cast<size_t>(g_idx) * kMaxMultiVerifyRows + r1;
                    op_gdn_conv_silu(d_conv_out_, st->gdn_conv_state[g_idx],
                                     d_multi_mtp_gdn_qkv_ + g_off * cdim,
                                     lw.gdn.conv1d_w, acc, cfg.gdn_conv_dim(), cfg.linear_conv_kernel_dim);
                    op_gdn_recurrence(d_y_or_gate_, st->gdn_ssm_state[g_idx],
                                      d_multi_mtp_gdn_conv_ + g_off * cdim,
                                      d_multi_mtp_gdn_g_ + g_off * hv,
                                      d_multi_mtp_gdn_beta_ + g_off * hv,
                                      acc, cfg.linear_num_key_heads, cfg.linear_key_head_dim,
                                      cfg.linear_num_value_heads, cfg.linear_value_head_dim);
                }
            }
        }
        if (fill_total > 0) {
            const auto& lw0 = mtp.layer0;
            int done = 0;
            while (done < fill_total) {
                const int B = std::min(fill_total - done, kMaxMultiWays);
                (void)metal_copy_d2d_async(d_mtp_hyper_, d_ple_keys_ + static_cast<size_t>(done) * HC,
                                           static_cast<size_t>(B) * HC * sizeof(bf16_t));
                op_embed_gather(d_mtp_emb_, d_tokens_, w_->embed_tokens, B, 1, done);
                op_rmsnorm(d_mtp_emb_, d_mtp_emb_, mtp.pre_fc_norm_embedding, B, cfg.hidden_size, cfg.rms_norm_eps);
                op_rmsnorm(d_mtp_hid_norm_, d_mtp_hyper_, mtp.pre_fc_norm_hidden, B, cfg.hc_hidden_size(), cfg.rms_norm_eps);
                op_linear(d_mtp_proj_e_, nullptr, d_mtp_emb_, mtp.fc_embedding, B, false);
                op_linear(d_mtp_proj_h_, nullptr, d_mtp_hid_norm_, mtp.fc_hidden, B * cfg.hc_count, false);
                op_mtp_fuse_add(d_mtp_hyper_, d_mtp_proj_e_, d_mtp_proj_h_, B, cfg.hc_count, cfg.hidden_size);
                run_hc_block(lw0.attn_hc, d_mtp_hyper_, nullptr, nullptr, false, d_mixed_, d_inj_w_, true, B);
                const bf16_t* mqp = d_qkv_;
                const bf16_t* mkp = d_a_or_k_;
                const bf16_t* mvp = d_b_or_v_;
                const bf16_t* mip = d_idx_qk_;
                if (lw0.qsa.qkv_idx_proj.valid()) {
                    op_linear(d_proj_fused_, nullptr, d_mixed_, lw0.qsa.qkv_idx_proj, B, false);
                    if (B == 1) {
                        mqp = d_proj_fused_;
                        mkp = mqp + 2 * Q_DIM;
                        mvp = mkp + KV_DIM;
                        mip = mvp + KV_DIM;
                    } else {
                        op_split4_rows(d_qkv_, d_a_or_k_, d_b_or_v_, d_idx_qk_, d_proj_fused_, B,
                                       static_cast<int>(2 * Q_DIM), static_cast<int>(KV_DIM),
                                       static_cast<int>(KV_DIM), static_cast<int>(IDX_QK));
                    }
                } else {
                    op_linear(d_qkv_, nullptr, d_mixed_, lw0.qsa.q_proj, B, false);
                    op_linear(d_a_or_k_, nullptr, d_mixed_, lw0.qsa.k_proj, B, false);
                    op_linear(d_b_or_v_, nullptr, d_mixed_, lw0.qsa.v_proj, B, false);
                    op_linear(d_idx_qk_, nullptr, d_mixed_, lw0.qsa.index_qk_proj, B, false);
                }
                for (int b = 0; b < B; ++b) {
                    const int idx = done + b;
                    auto* st = items[fill_stream[idx]].state;
                    const int fpos = fill_pos[idx];
                    op_qsa_qkv_prep(d_z_or_q_ + static_cast<size_t>(b) * Q_DIM,
                                    d_y_or_gate_ + static_cast<size_t>(b) * Q_DIM,
                                    st->mtp_k_cache, st->mtp_v_cache,
                                    d_idx_q_ + static_cast<size_t>(b) * IDX_Q, st->mtp_idx_k_cache,
                                    mqp + static_cast<size_t>(b) * (2 * Q_DIM),
                                    mkp + static_cast<size_t>(b) * KV_DIM,
                                    mvp + static_cast<size_t>(b) * KV_DIM,
                                    mip + static_cast<size_t>(b) * IDX_QK,
                                    lw0.qsa.q_norm_scale, lw0.qsa.k_norm_scale, lw0.qsa.index_q_norm,
                                    1, fpos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                    cfg.rotary_dim(), cfg.indexer_n_heads, cfg.indexer_head_dim,
                                    cfg.mtp_rope_theta, cfg.rms_norm_eps);
                    const int m_comp = (fpos + 1) / cfg.indexer_compress_ratio;
                    if (m_comp > cfg.indexer_block_topk() && st->mtp_pooled_blocks < m_comp) {
                        op_qsa_pool_index_keys(st->mtp_pooled_k, st->mtp_idx_k_cache,
                                               lw0.qsa.index_k_norm, st->mtp_pooled_blocks,
                                               m_comp - st->mtp_pooled_blocks,
                                               cfg.indexer_compress_ratio, cfg.indexer_head_dim,
                                               cfg.mtp_rope_theta, cfg.rms_norm_eps);
                        st->mtp_pooled_blocks = m_comp;
                    }
                }
                done += B;
            }
        }
        metal_end_step_batch();
        if (!metal_sync(err)) return false;
    }

    return true;
}

}  // namespace qwen4
