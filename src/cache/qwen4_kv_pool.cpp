#include "cache/qwen4_kv_pool.hpp"

#include "cache/metal_backend.hpp"

#include <algorithm>
#include <cstring>

namespace qwen4 {

Qwen4KvPool::~Qwen4KvPool() {
    shutdown();
}

bool Qwen4KvPool::init(const Qwen4Config& cfg, int capacity_tokens, std::string* err) {
    shutdown();
    if (capacity_tokens <= 0) {
        if (err) *err = "Qwen4KvPool capacity_tokens must be > 0";
        return false;
    }

    num_qsa_layers = cfg.num_full_layers();
    n_kv_heads = cfg.num_key_value_heads;
    head_dim = cfg.head_dim;
    idx_head_dim = cfg.indexer_head_dim;
    num_pages = (capacity_tokens + kPageTokens - 1) / kPageTokens;

    const size_t k_bytes_per_layer = static_cast<size_t>(num_pages) * kv_page_elems() * sizeof(bf16_t);
    const size_t pk_bytes_per_layer = static_cast<size_t>(num_pages) * pk_page_elems() * sizeof(bf16_t);

    k_layers.assign(num_qsa_layers, nullptr);
    v_layers.assign(num_qsa_layers, nullptr);
    pk_layers.assign(num_qsa_layers, nullptr);
    total_bytes = 0;

    for (int q = 0; q < num_qsa_layers; ++q) {
        k_layers[q] = static_cast<bf16_t*>(metal_alloc_shared(k_bytes_per_layer));
        v_layers[q] = static_cast<bf16_t*>(metal_alloc_shared(k_bytes_per_layer));
        pk_layers[q] = static_cast<bf16_t*>(metal_alloc_shared(pk_bytes_per_layer));
        if (!k_layers[q] || !v_layers[q] || !pk_layers[q]) {
            shutdown();
            if (err) {
                *err = "Qwen4KvPool OOM allocating " + std::to_string(num_pages) + " pages (" +
                       std::to_string(capacity_tokens) + " tokens)";
            }
            return false;
        }
        total_bytes += 2 * k_bytes_per_layer + pk_bytes_per_layer;
    }

    free_pages.resize(num_pages);
    for (int i = 0; i < num_pages; ++i) {
        // Push in reverse so page 0 is allocated first for deterministic locality.
        free_pages[i] = num_pages - 1 - i;
    }
    ref_counts.assign(num_pages, 0);
    return true;
}

void Qwen4KvPool::shutdown() {
    std::lock_guard<std::mutex> lk(mu);
    for (bf16_t* p : k_layers) if (p) metal_free_shared(p);
    for (bf16_t* p : v_layers) if (p) metal_free_shared(p);
    for (bf16_t* p : pk_layers) if (p) metal_free_shared(p);
    k_layers.clear();
    v_layers.clear();
    pk_layers.clear();
    free_pages.clear();
    ref_counts.clear();
    num_qsa_layers = 0;
    num_pages = 0;
    total_bytes = 0;
}

int Qwen4KvPool::free_page_count() const {
    std::lock_guard<std::mutex> lk(mu);
    return static_cast<int>(free_pages.size());
}

int Qwen4KvPool::used_page_count() const {
    std::lock_guard<std::mutex> lk(mu);
    return num_pages - static_cast<int>(free_pages.size());
}

bool Qwen4KvPool::alloc_pages(int count, std::vector<int32_t>& out_pages) {
    if (count <= 0) return true;
    std::lock_guard<std::mutex> lk(mu);
    if (static_cast<int>(free_pages.size()) < count) return false;
    out_pages.reserve(out_pages.size() + static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const int32_t pid = free_pages.back();
        free_pages.pop_back();
        ref_counts[pid] = 1;
        out_pages.push_back(pid);
    }
    return true;
}

void Qwen4KvPool::retain_pages(const std::vector<int32_t>& pages) {
    if (pages.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < num_pages && ref_counts[pid] > 0) {
            ++ref_counts[pid];
        }
    }
}

void Qwen4KvPool::release_pages(const std::vector<int32_t>& pages) {
    if (pages.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < num_pages && ref_counts[pid] > 0) {
            if (--ref_counts[pid] == 0) {
                free_pages.push_back(pid);
            }
        }
    }
}

uint32_t Qwen4KvPool::ref_count(int32_t page_id) const {
    std::lock_guard<std::mutex> lk(mu);
    if (page_id < 0 || page_id >= num_pages) return 0;
    return ref_counts[page_id];
}

bool Qwen4KvPool::copy_page_sync(int32_t dst_page, int32_t src_page, std::string* err) {
    if (dst_page < 0 || dst_page >= num_pages || src_page < 0 || src_page >= num_pages) {
        if (err) *err = "copy_page_sync page_id out of range";
        return false;
    }
    if (!metal_sync(err)) return false;
    const size_t kv_e = kv_page_elems();
    const size_t pk_e = pk_page_elems();
    for (int q = 0; q < num_qsa_layers; ++q) {
        std::memcpy(k_layers[q] + static_cast<size_t>(dst_page) * kv_e,
                    k_layers[q] + static_cast<size_t>(src_page) * kv_e,
                    kv_e * sizeof(bf16_t));
        std::memcpy(v_layers[q] + static_cast<size_t>(dst_page) * kv_e,
                    v_layers[q] + static_cast<size_t>(src_page) * kv_e,
                    kv_e * sizeof(bf16_t));
        std::memcpy(pk_layers[q] + static_cast<size_t>(dst_page) * pk_e,
                    pk_layers[q] + static_cast<size_t>(src_page) * pk_e,
                    pk_e * sizeof(bf16_t));
    }
    return true;
}

// =============================================================================
// Qwen4HybridPrefixCache
// =============================================================================

Qwen4HybridPrefixCache::~Qwen4HybridPrefixCache() {
    clear();
}

void Qwen4HybridPrefixCache::init(Qwen4KvPool* pool, int max_entries) {
    clear();
    std::lock_guard<std::mutex> lk(mu_);
    pool_ = pool;
    max_entries_ = std::max(1, max_entries);
}

void Qwen4HybridPrefixCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    if (pool_) {
        for (auto& [k, e] : entries_) {
            pool_->release_pages(e.pages);
        }
    }
    entries_.clear();
}

uint64_t Qwen4HybridPrefixCache::hash_tokens(const int32_t* tokens, int len) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h *= 1099511628211ULL;
    }
    return h;
}

int Qwen4HybridPrefixCache::lookup_longest(const int32_t* tokens, int len, HybridPrefixEntry& out_entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || !tokens || len <= Qwen4KvPool::kPageTokens) return 0;

    // Leave at least 1 token to prefill so logits are computed freshly for the last token.
    const int max_match = ((len - 1) / Qwen4KvPool::kPageTokens) * Qwen4KvPool::kPageTokens;
    int best_len = 0;
    HybridPrefixEntry* best = nullptr;

    for (auto& [k, e] : entries_) {
        const int elen = static_cast<int>(e.tokens.size());
        if (elen <= best_len || elen > max_match) continue;
        if (std::memcmp(e.tokens.data(), tokens, static_cast<size_t>(elen) * sizeof(int32_t)) == 0) {
            best_len = elen;
            best = &e;
        }
    }
    if (!best) return 0;

    best->last_used_tick = ++tick_;
    out_entry = *best;
    pool_->retain_pages(out_entry.pages);
    return best_len;
}

void Qwen4HybridPrefixCache::insert(const HybridPrefixEntry& entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || entry.tokens.empty() ||
        (entry.tokens.size() % Qwen4KvPool::kPageTokens) != 0) {
        return;
    }
    const uint64_t h = hash_tokens(entry.tokens.data(), static_cast<int>(entry.tokens.size()));
    auto it = entries_.find(h);
    if (it != entries_.end()) {
        if (it->second.tokens == entry.tokens) {
            it->second.last_used_tick = ++tick_;
            return;
        }
        pool_->release_pages(it->second.pages);
        entries_.erase(it);
    }

    // Also enforce soft page budget: never let cached-only prefixes leave < 25% of pool free
    // (or exceed max_entries_) so active streams are never starved!
    const int min_free_pages = std::max(16, pool_->num_pages / 4);
    while (!entries_.empty() &&
           (static_cast<int>(entries_.size()) >= max_entries_ ||
            pool_->free_page_count() < min_free_pages)) {
        auto victim = entries_.begin();
        for (auto iter = entries_.begin(); iter != entries_.end(); ++iter) {
            if (iter->second.last_used_tick < victim->second.last_used_tick) {
                victim = iter;
            }
        }
        pool_->release_pages(victim->second.pages);
        entries_.erase(victim);
    }

    HybridPrefixEntry stored = entry;
    stored.hash = h;
    stored.last_used_tick = ++tick_;
    pool_->retain_pages(stored.pages);
    entries_.emplace(h, std::move(stored));
}

bool Qwen4HybridPrefixCache::evict_lru_one() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || entries_.empty()) return false;
    auto victim = entries_.begin();
    for (auto iter = entries_.begin(); iter != entries_.end(); ++iter) {
        if (iter->second.last_used_tick < victim->second.last_used_tick) {
            victim = iter;
        }
    }
    pool_->release_pages(victim->second.pages);
    entries_.erase(victim);
    return true;
}

void Qwen4HybridPrefixCache::evict_until_free_tokens(int target_free_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_) return;
    while (!entries_.empty() && pool_->free_token_capacity() < target_free_tokens) {
        auto victim = entries_.begin();
        for (auto iter = entries_.begin(); iter != entries_.end(); ++iter) {
            if (iter->second.last_used_tick < victim->second.last_used_tick) {
                victim = iter;
            }
        }
        pool_->release_pages(victim->second.pages);
        entries_.erase(victim);
    }
}

size_t Qwen4HybridPrefixCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

}  // namespace qwen4
