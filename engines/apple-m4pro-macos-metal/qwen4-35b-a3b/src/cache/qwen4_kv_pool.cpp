#include "cache/qwen4_kv_pool.hpp"

#include "cache/metal_backend.hpp"

#include <algorithm>
#include <cstring>

namespace qwen4 {

Qwen4KvPool::~Qwen4KvPool() {
    shutdown();
}

bool Qwen4KvPool::init(const Qwen4Config& cfg, int capacity_tokens, KvQuantMode quant, std::string* err) {
    shutdown();
    if (capacity_tokens <= 0) {
        if (err) *err = "Qwen4KvPool capacity_tokens must be > 0";
        return false;
    }
    if (quant == KvQuantMode::kQ8 && cfg.head_dim != 256) {
        if (err) *err = "Qwen4KvPool Q8 mode requires head_dim == 256";
        return false;
    }

    num_qsa_layers = cfg.num_full_layers();
    n_kv_heads = cfg.num_key_value_heads;
    head_dim = cfg.head_dim;
    idx_head_dim = cfg.indexer_head_dim;
    num_pages = (capacity_tokens + kPageTokens - 1) / kPageTokens;
    kv_quant = quant;

    const size_t k_bytes_per_layer = kv_layer_bytes();
    const size_t pk_bytes_per_layer = pk_layer_bytes();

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
    const size_t kv_b = kv_page_bytes();
    const size_t pk_e = pk_page_elems();
    for (int q = 0; q < num_qsa_layers; ++q) {
        auto* kb = reinterpret_cast<uint8_t*>(k_layers[q]);
        auto* vb = reinterpret_cast<uint8_t*>(v_layers[q]);
        std::memcpy(kb + static_cast<size_t>(dst_page) * kv_b,
                    kb + static_cast<size_t>(src_page) * kv_b,
                    kv_b);
        std::memcpy(vb + static_cast<size_t>(dst_page) * kv_b,
                    vb + static_cast<size_t>(src_page) * kv_b,
                    kv_b);
        std::memcpy(pk_layers[q] + static_cast<size_t>(dst_page) * pk_e,
                    pk_layers[q] + static_cast<size_t>(src_page) * pk_e,
                    pk_e * sizeof(bf16_t));
    }
    return true;
}

// =============================================================================
// Qwen4HybridPrefixCache (Page-Granularity Hybrid Prefix Trie)
// =============================================================================

Qwen4HybridPrefixCache::~Qwen4HybridPrefixCache() {
    clear();
}

void Qwen4HybridPrefixCache::init(Qwen4KvPool* pool, int max_entries) {
    clear();
    std::lock_guard<std::mutex> lk(mu_);
    pool_ = pool;
    max_entries_ = std::max(1, max_entries);
    nodes_.clear();
    free_node_ids_.clear();
    TrieNode root;
    root.alive = true;
    root.parent = -1;
    root.depth_pages = 0;
    root.page_id = -1;
    nodes_.push_back(std::move(root));
    ckpt_count_ = 0;
    live_nodes_ = 0;
}

void Qwen4HybridPrefixCache::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    if (pool_ && !nodes_.empty()) {
        std::vector<int32_t> to_release;
        to_release.reserve(live_nodes_);
        for (size_t i = 1; i < nodes_.size(); ++i) {
            if (nodes_[i].alive && nodes_[i].page_id >= 0) {
                to_release.push_back(nodes_[i].page_id);
            }
        }
        pool_->release_pages(to_release);
    }
    nodes_.clear();
    free_node_ids_.clear();
    if (pool_) {
        TrieNode root;
        root.alive = true;
        root.parent = -1;
        root.depth_pages = 0;
        root.page_id = -1;
        nodes_.push_back(std::move(root));
    }
    ckpt_count_ = 0;
    live_nodes_ = 0;
}

int Qwen4HybridPrefixCache::alloc_node_locked() {
    if (!free_node_ids_.empty()) {
        int id = free_node_ids_.back();
        free_node_ids_.pop_back();
        nodes_[id] = TrieNode{};
        nodes_[id].alive = true;
        return id;
    }
    int id = static_cast<int>(nodes_.size());
    TrieNode n;
    n.alive = true;
    nodes_.push_back(std::move(n));
    return id;
}

void Qwen4HybridPrefixCache::prune_upward_locked(int node_idx) {
    int cur = node_idx;
    while (cur > 0 && cur < static_cast<int>(nodes_.size())) {
        TrieNode& n = nodes_[cur];
        if (!n.alive || !n.children.empty() || n.ckpt != nullptr) break;
        const int parent = n.parent;
        if (parent >= 0 && parent < static_cast<int>(nodes_.size())) {
            nodes_[parent].children.erase(n.key);
        }
        if (pool_ && n.page_id >= 0) {
            std::vector<int32_t> single{n.page_id};
            pool_->release_pages(single);
        }
        n.alive = false;
        n.parent = -1;
        n.page_id = -1;
        n.children.clear();
        free_node_ids_.push_back(cur);
        if (live_nodes_ > 0) --live_nodes_;
        cur = parent;
    }
}

bool Qwen4HybridPrefixCache::evict_lru_checkpoint_locked(int skip_node) {
    // 3-tier eviction policy to prevent multi-turn linear-chain cache thrashing:
    //   tier 0: superseded linear-chain interior checkpoints (children.size() == 1) -- evict first (0 KV pages lost!)
    //   tier 1: leaf tip checkpoints (children.empty())                           -- evict second
    //   tier 2: shared branching checkpoints (children.size() > 1)                -- evict last
    // Within the same tier, evict the checkpoint with the oldest ckpt->last_used_tick.
    int victim = -1;
    int best_tier = 3;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 1; i < static_cast<int>(nodes_.size()); ++i) {
        if (i == skip_node) continue;
        const TrieNode& n = nodes_[i];
        if (!n.alive || !n.ckpt) continue;
        const size_t deg = n.children.size();
        const int tier = (deg == 1) ? 0 : (deg == 0 ? 1 : 2);
        const uint64_t tick = n.ckpt->last_used_tick;
        if (victim < 0 || tier < best_tier || (tier == best_tier && tick < best_tick)) {
            victim = i;
            best_tier = tier;
            best_tick = tick;
        }
    }
    if (victim < 0) return false;
    nodes_[victim].ckpt.reset();
    if (ckpt_count_ > 0) --ckpt_count_;
    prune_upward_locked(victim);
    return true;
}

bool Qwen4HybridPrefixCache::evict_lru_leaf_branch_locked(int skip_node, bool skip_pinned) {
    int victim = -1;
    uint64_t best_tick = UINT64_MAX;
    for (int i = 1; i < static_cast<int>(nodes_.size()); ++i) {
        if (i == skip_node) continue;
        const TrieNode& n = nodes_[i];
        if (!n.alive || !n.children.empty()) continue;
        if (skip_pinned && pool_ && n.page_id >= 0 && pool_->ref_count(n.page_id) > 1) continue;
        if (victim < 0 || n.last_used_tick < best_tick) {
            victim = i;
            best_tick = n.last_used_tick;
        }
    }
    if (victim < 0) return false;
    if (nodes_[victim].ckpt) {
        nodes_[victim].ckpt.reset();
        if (ckpt_count_ > 0) --ckpt_count_;
    }
    prune_upward_locked(victim);
    return true;
}

int Qwen4HybridPrefixCache::lookup_longest(const int32_t* tokens, int len, HybridPrefixEntry& out_entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || nodes_.empty() || !tokens || len <= Qwen4KvPool::kPageTokens) return 0;

    // Leave at least 1 token to prefill so logits are computed freshly for the last token.
    const int max_pages = (len - 1) / Qwen4KvPool::kPageTokens;
    int cur = 0;
    int best = -1;

    for (int p = 0; p < max_pages; ++p) {
        PageKey key;
        std::memcpy(key.toks.data(), tokens + static_cast<size_t>(p) * Qwen4KvPool::kPageTokens,
                    static_cast<size_t>(Qwen4KvPool::kPageTokens) * sizeof(int32_t));
        auto it = nodes_[cur].children.find(key);
        if (it == nodes_[cur].children.end()) break;
        cur = it->second;
        if (nodes_[cur].ckpt) {
            best = cur;
        }
    }
    if (best <= 0) return 0;

    const uint64_t now_tick = ++tick_;
    const int depth = nodes_[best].depth_pages;
    out_entry = HybridPrefixEntry{};
    out_entry.tokens.resize(static_cast<size_t>(depth) * Qwen4KvPool::kPageTokens);
    out_entry.pages.resize(static_cast<size_t>(depth));

    int walk = best;
    for (int p = depth - 1; p >= 0; --p) {
        TrieNode& n = nodes_[walk];
        n.last_used_tick = now_tick;
        out_entry.pages[p] = n.page_id;
        std::memcpy(out_entry.tokens.data() + static_cast<size_t>(p) * Qwen4KvPool::kPageTokens,
                    n.key.toks.data(),
                    static_cast<size_t>(Qwen4KvPool::kPageTokens) * sizeof(int32_t));
        walk = n.parent;
    }

    RecurrentCheckpoint& ck = *nodes_[best].ckpt;
    ck.last_used_tick = now_tick;
    out_entry.gdn_conv = ck.gdn_conv;
    out_entry.gdn_ssm = ck.gdn_ssm;
    out_entry.ple_token_history[0] = ck.ple_token_history[0];
    out_entry.ple_token_history[1] = ck.ple_token_history[1];
    out_entry.ple_conv = ck.ple_conv;
    out_entry.mtp_seq_len = ck.mtp_seq_len;
    out_entry.mtp_k = ck.mtp_k;
    out_entry.mtp_v = ck.mtp_v;
    out_entry.mtp_idx_k = ck.mtp_idx_k;
    out_entry.last_backbone_hidden = ck.last_backbone_hidden;
    out_entry.last_used_tick = now_tick;

    pool_->retain_pages(out_entry.pages);
    return depth * Qwen4KvPool::kPageTokens;
}

void Qwen4HybridPrefixCache::insert(const HybridPrefixEntry& entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || nodes_.empty() || entry.tokens.empty() ||
        (entry.tokens.size() % Qwen4KvPool::kPageTokens) != 0) {
        return;
    }
    const int n_pages = static_cast<int>(entry.tokens.size() / Qwen4KvPool::kPageTokens);
    if (static_cast<int>(entry.pages.size()) != n_pages) return;

    const uint64_t now_tick = ++tick_;
    int cur = 0;
    std::vector<int32_t> newly_retained;
    newly_retained.reserve(static_cast<size_t>(n_pages));

    for (int p = 0; p < n_pages; ++p) {
        PageKey key;
        std::memcpy(key.toks.data(), entry.tokens.data() + static_cast<size_t>(p) * Qwen4KvPool::kPageTokens,
                    static_cast<size_t>(Qwen4KvPool::kPageTokens) * sizeof(int32_t));
        auto it = nodes_[cur].children.find(key);
        if (it != nodes_[cur].children.end()) {
            cur = it->second;
            nodes_[cur].last_used_tick = now_tick;
        } else {
            const int child_id = alloc_node_locked();
            TrieNode& child = nodes_[child_id];
            child.parent = cur;
            child.depth_pages = p + 1;
            child.key = key;
            child.page_id = entry.pages[p];
            child.last_used_tick = now_tick;
            nodes_[cur].children.emplace(key, child_id);
            newly_retained.push_back(entry.pages[p]);
            ++live_nodes_;
            cur = child_id;
        }
    }
    if (!newly_retained.empty()) {
        pool_->retain_pages(newly_retained);
    }

    if (!nodes_[cur].ckpt) {
        nodes_[cur].ckpt = std::make_unique<RecurrentCheckpoint>();
        ++ckpt_count_;
    }
    RecurrentCheckpoint& ck = *nodes_[cur].ckpt;
    ck.gdn_conv = entry.gdn_conv;
    ck.gdn_ssm = entry.gdn_ssm;
    ck.ple_token_history[0] = entry.ple_token_history[0];
    ck.ple_token_history[1] = entry.ple_token_history[1];
    ck.ple_conv = entry.ple_conv;
    ck.mtp_seq_len = entry.mtp_seq_len;
    ck.mtp_k = entry.mtp_k;
    ck.mtp_v = entry.mtp_v;
    ck.mtp_idx_k = entry.mtp_idx_k;
    ck.last_backbone_hidden = entry.last_backbone_hidden;
    ck.last_used_tick = now_tick;
    nodes_[cur].last_used_tick = now_tick;

    // Enforce checkpoint RAM budget after path insertion (never evicting `cur` itself).
    while (static_cast<int>(ckpt_count_) > max_entries_) {
        if (!evict_lru_checkpoint_locked(cur)) break;
    }

    // Enforce soft KV pool free-page floor (>= 25% free), never evicting `cur` or pinned leaves.
    const int min_free_pages = std::max(16, pool_->num_pages / 4);
    while (live_nodes_ > 0 && pool_->free_page_count() < min_free_pages) {
        if (!evict_lru_leaf_branch_locked(cur, true)) break;
    }
}

bool Qwen4HybridPrefixCache::evict_lru_one() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || live_nodes_ == 0) return false;
    return evict_lru_leaf_branch_locked(-1, false);
}

void Qwen4HybridPrefixCache::evict_until_free_tokens(int target_free_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_) return;
    while (live_nodes_ > 0 && pool_->free_token_capacity() < target_free_tokens) {
        if (!evict_lru_leaf_branch_locked(-1, true)) break;
    }
}

size_t Qwen4HybridPrefixCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ckpt_count_;
}

size_t Qwen4HybridPrefixCache::node_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return live_nodes_;
}

int Qwen4HybridPrefixCache::evictable_token_capacity() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || live_nodes_ == 0) return 0;
    int unpinned_pages = 0;
    for (size_t i = 1; i < nodes_.size(); ++i) {
        if (nodes_[i].alive && nodes_[i].page_id >= 0 && pool_->ref_count(nodes_[i].page_id) == 1) {
            ++unpinned_pages;
        }
    }
    return unpinned_pages * Qwen4KvPool::kPageTokens;
}

}  // namespace qwen4
