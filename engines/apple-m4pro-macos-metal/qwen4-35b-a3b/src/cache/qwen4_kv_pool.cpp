#include "cache/qwen4_kv_pool.hpp"

#include "cache/metal_backend.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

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

int Qwen4HybridPrefixCache::lookup_longest_len(const int32_t* tokens, int len) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_ || nodes_.empty() || !tokens || len <= Qwen4KvPool::kPageTokens) return 0;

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
        if (nodes_[cur].ckpt) best = cur;
    }
    return (best > 0) ? (nodes_[best].depth_pages * Qwen4KvPool::kPageTokens) : 0;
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

// =============================================================================
// Wave M2: Apple NVMe SSD 3-Tier Persistent Prefix Cache Implementation
// =============================================================================
namespace {

constexpr char kSsdMagic[8] = {'Q', '4', 'M', 'P', 'F', 'X', '0', '1'};
constexpr uint32_t kSsdVersion = 1;

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

template <typename T>
uint64_t fnv1a_val(uint64_t h, const T& v) {
    return fnv1a_bytes(h, &v, sizeof(T));
}

std::string hex16_u64(uint64_t v) {
    char buf[20];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

bool ends_with_str(const std::string& s, const char* suf) {
    const size_t slen = std::strlen(suf);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

uint64_t file_mtime_u64(const std::filesystem::path& p) {
    std::error_code ec;
    auto ft = std::filesystem::last_write_time(p, ec);
    if (ec) return 0;
    return static_cast<uint64_t>(ft.time_since_epoch().count());
}

}  // namespace

uint64_t ssd_hash_tokens_fnv1a(const int32_t* tokens, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    if (tokens && count > 0) {
        h = fnv1a_bytes(h, tokens, count * sizeof(int32_t));
    }
    return h;
}

uint32_t ssd_crc32_update(uint32_t crc, const void* data, size_t len) {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = ~crc;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        c = kTable[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

uint64_t compute_model_ssd_fingerprint(const std::string& model_dir,
                                       const Qwen4Config& cfg,
                                       KvQuantMode quant) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_val(h, cfg.hidden_size);
    h = fnv1a_val(h, cfg.num_hidden_layers);
    h = fnv1a_val(h, cfg.num_attention_heads);
    h = fnv1a_val(h, cfg.num_key_value_heads);
    h = fnv1a_val(h, cfg.head_dim);
    h = fnv1a_val(h, cfg.indexer_head_dim);
    h = fnv1a_val(h, cfg.indexer_compress_ratio);
    h = fnv1a_val(h, cfg.linear_num_value_heads);
    h = fnv1a_val(h, cfg.linear_key_head_dim);
    h = fnv1a_val(h, cfg.linear_value_head_dim);
    h = fnv1a_val(h, cfg.linear_conv_kernel_dim);
    h = fnv1a_val(h, cfg.hc_count);
    const int ple_len = cfg.ple_conv_state_len();
    h = fnv1a_val(h, ple_len);
    h = fnv1a_val(h, cfg.vocab_size);
    const uint32_t qv = static_cast<uint32_t>(quant);
    h = fnv1a_val(h, qv);

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(model_dir);
    std::vector<std::pair<std::string, uint64_t>> files;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fe_ec;
        if (!it->is_regular_file(fe_ec) || fe_ec) continue;
        const std::string name = it->path().filename().string();
        if (name == "config.json" || name == "model.safetensors.index.json" || ends_with_str(name, ".safetensors")) {
            fe_ec.clear();
            const uint64_t fsz = it->file_size(fe_ec);
            if (!fe_ec) files.emplace_back(name, fsz);
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto& kv : files) {
        h = fnv1a_bytes(h, kv.first.data(), kv.first.size());
        h = fnv1a_val(h, kv.second);
    }
    // Mix in content of config.json and model.safetensors.index.json when present
    for (const char* meta : {"config.json", "model.safetensors.index.json"}) {
        std::ifstream ifs(dir / meta, std::ios::binary);
        if (ifs) {
            char buf[4096];
            while (ifs.read(buf, sizeof(buf)) || ifs.gcount() > 0) {
                h = fnv1a_bytes(h, buf, static_cast<size_t>(ifs.gcount()));
                if (!ifs) break;
            }
        }
    }
    if (h == 0) h = 1;
    return h;
}

bool export_ssd_checkpoint_payload(const Qwen4Config& cfg,
                                   const Qwen4KvPool& pool,
                                   const HybridPrefixEntry& entry,
                                   uint64_t model_fp,
                                   SsdCheckpointPayload& out,
                                   std::string* err) {
    if (entry.tokens.empty() || (entry.tokens.size() % Qwen4KvPool::kPageTokens) != 0) {
        if (err) *err = "export_ssd_checkpoint_payload: tokens must be non-empty and page-aligned";
        return false;
    }
    const size_t n_pages = entry.tokens.size() / Qwen4KvPool::kPageTokens;
    if (entry.pages.size() != n_pages) {
        if (err) *err = "export_ssd_checkpoint_payload: page count mismatch";
        return false;
    }
    const size_t n_qsa = static_cast<size_t>(pool.num_qsa_layers);
    const size_t n_lin = static_cast<size_t>(cfg.num_linear_layers());
    if (entry.gdn_conv.size() != n_lin || entry.gdn_ssm.size() != n_lin) {
        if (err) *err = "export_ssd_checkpoint_payload: GDN layer count mismatch";
        return false;
    }

    out = SsdCheckpointPayload{};
    out.model_fingerprint = model_fp;
    out.num_qsa_layers = static_cast<uint32_t>(n_qsa);
    out.num_lin_layers = static_cast<uint32_t>(n_lin);
    out.kv_quant = static_cast<uint32_t>(pool.kv_quant);
    out.kv_page_bytes = static_cast<uint32_t>(pool.kv_page_bytes());
    out.pk_page_bytes = static_cast<uint32_t>(pool.pk_page_elems() * sizeof(bf16_t));
    out.tokens = entry.tokens;
    out.gdn_conv = entry.gdn_conv;
    out.gdn_ssm = entry.gdn_ssm;
    out.ple_token_history[0] = entry.ple_token_history[0];
    out.ple_token_history[1] = entry.ple_token_history[1];
    out.ple_conv = entry.ple_conv;

    if (entry.mtp_seq_len > 0 && !entry.mtp_k.empty() && !entry.mtp_v.empty() &&
        !entry.mtp_idx_k.empty() && !entry.last_backbone_hidden.empty()) {
        out.mtp_seq_len = entry.mtp_seq_len;
        out.mtp_k = entry.mtp_k;
        out.mtp_v = entry.mtp_v;
        out.mtp_idx_k = entry.mtp_idx_k;
        out.last_backbone_hidden = entry.last_backbone_hidden;
    }

    const size_t kv_pb = pool.kv_page_bytes();
    const size_t pk_pb = pool.pk_page_elems() * sizeof(bf16_t);
    out.qsa_k.resize(n_qsa * n_pages * kv_pb);
    out.qsa_v.resize(n_qsa * n_pages * kv_pb);
    out.qsa_pk.resize(n_qsa * n_pages * pk_pb);

    for (size_t q = 0; q < n_qsa; ++q) {
        const auto* k_slab = reinterpret_cast<const uint8_t*>(pool.k_layers[q]);
        const auto* v_slab = reinterpret_cast<const uint8_t*>(pool.v_layers[q]);
        const auto* pk_slab = reinterpret_cast<const uint8_t*>(pool.pk_layers[q]);
        uint8_t* dk = out.qsa_k.data() + q * n_pages * kv_pb;
        uint8_t* dv = out.qsa_v.data() + q * n_pages * kv_pb;
        uint8_t* dpk = out.qsa_pk.data() + q * n_pages * pk_pb;
        for (size_t pi = 0; pi < n_pages; ++pi) {
            const int32_t pid = entry.pages[pi];
            if (pid < 0 || pid >= pool.num_pages) {
                out = SsdCheckpointPayload{};
                if (err) *err = "export_ssd_checkpoint_payload: invalid page id";
                return false;
            }
            std::memcpy(dk + pi * kv_pb, k_slab + static_cast<size_t>(pid) * kv_pb, kv_pb);
            std::memcpy(dv + pi * kv_pb, v_slab + static_cast<size_t>(pid) * kv_pb, kv_pb);
            std::memcpy(dpk + pi * pk_pb, pk_slab + static_cast<size_t>(pid) * pk_pb, pk_pb);
        }
    }
    return true;
}

uint64_t estimate_ssd_checkpoint_bytes(const SsdCheckpointPayload& snap) {
    uint64_t total = sizeof(SsdCheckpointHeader);
    total += static_cast<uint64_t>(snap.tokens.size()) * sizeof(int32_t);
    for (const auto& v : snap.gdn_conv) total += static_cast<uint64_t>(v.size()) * sizeof(bf16_t);
    for (const auto& v : snap.gdn_ssm) total += static_cast<uint64_t>(v.size()) * sizeof(float);
    total += static_cast<uint64_t>(snap.ple_conv.size()) * sizeof(bf16_t);
    if (snap.mtp_seq_len > 0) {
        total += static_cast<uint64_t>(snap.mtp_k.size()) * sizeof(bf16_t);
        total += static_cast<uint64_t>(snap.mtp_v.size()) * sizeof(bf16_t);
        total += static_cast<uint64_t>(snap.mtp_idx_k.size()) * sizeof(bf16_t);
        total += static_cast<uint64_t>(snap.last_backbone_hidden.size()) * sizeof(bf16_t);
    }
    total += static_cast<uint64_t>(snap.qsa_k.size());
    total += static_cast<uint64_t>(snap.qsa_v.size());
    total += static_cast<uint64_t>(snap.qsa_pk.size());
    return total;
}

bool write_ssd_checkpoint_file(const SsdCheckpointPayload& snap,
                               const std::string& path,
                               uint64_t* out_file_bytes,
                               std::string* err) {
    if (snap.tokens.empty() || (snap.tokens.size() % Qwen4KvPool::kPageTokens) != 0) {
        if (err) *err = "write_ssd_checkpoint_file: invalid tokens";
        return false;
    }
    const bool has_warm = (snap.mtp_seq_len > 0 && !snap.mtp_k.empty() && !snap.mtp_v.empty() &&
                           !snap.mtp_idx_k.empty() && !snap.last_backbone_hidden.empty());
    uint64_t payload_bytes = 0;
    uint32_t crc = 0;
    auto acc = [&](const void* p, uint64_t n) {
        if (n == 0) return;
        payload_bytes += n;
        crc = ssd_crc32_update(crc, p, static_cast<size_t>(n));
    };

    acc(snap.tokens.data(), static_cast<uint64_t>(snap.tokens.size()) * sizeof(int32_t));
    for (const auto& v : snap.gdn_conv) acc(v.data(), static_cast<uint64_t>(v.size()) * sizeof(bf16_t));
    for (const auto& v : snap.gdn_ssm) acc(v.data(), static_cast<uint64_t>(v.size()) * sizeof(float));
    acc(snap.ple_conv.data(), static_cast<uint64_t>(snap.ple_conv.size()) * sizeof(bf16_t));
    if (has_warm) {
        acc(snap.mtp_k.data(), static_cast<uint64_t>(snap.mtp_k.size()) * sizeof(bf16_t));
        acc(snap.mtp_v.data(), static_cast<uint64_t>(snap.mtp_v.size()) * sizeof(bf16_t));
        acc(snap.mtp_idx_k.data(), static_cast<uint64_t>(snap.mtp_idx_k.size()) * sizeof(bf16_t));
        acc(snap.last_backbone_hidden.data(), static_cast<uint64_t>(snap.last_backbone_hidden.size()) * sizeof(bf16_t));
    }
    acc(snap.qsa_k.data(), static_cast<uint64_t>(snap.qsa_k.size()));
    acc(snap.qsa_v.data(), static_cast<uint64_t>(snap.qsa_v.size()));
    acc(snap.qsa_pk.data(), static_cast<uint64_t>(snap.qsa_pk.size()));

    SsdCheckpointHeader hdr{};
    std::memcpy(hdr.magic, kSsdMagic, 8);
    hdr.version = kSsdVersion;
    hdr.header_bytes = sizeof(SsdCheckpointHeader);
    hdr.model_fingerprint = snap.model_fingerprint;
    hdr.token_hash = ssd_hash_tokens_fnv1a(snap.tokens.data(), snap.tokens.size());
    hdr.payload_bytes = payload_bytes;
    hdr.num_tokens = static_cast<uint32_t>(snap.tokens.size());
    hdr.num_pages = static_cast<uint32_t>(snap.tokens.size() / Qwen4KvPool::kPageTokens);
    hdr.num_qsa_layers = snap.num_qsa_layers;
    hdr.num_lin_layers = snap.num_lin_layers;
    hdr.kv_quant = snap.kv_quant;
    hdr.kv_page_bytes = snap.kv_page_bytes;
    hdr.pk_page_bytes = snap.pk_page_bytes;
    hdr.ple_token_history[0] = snap.ple_token_history[0];
    hdr.ple_token_history[1] = snap.ple_token_history[1];
    hdr.mtp_seq_len = has_warm ? static_cast<uint32_t>(snap.mtp_seq_len) : 0u;
    hdr.has_warm_mtp = has_warm ? 1u : 0u;
    hdr.payload_crc32 = crc;
    hdr.flags = 0;
    hdr.reserved = 0;

    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            if (err) *err = "failed to open temp SSD checkpoint for write: " + tmp_path;
            return false;
        }
        auto wr = [&](const void* p, uint64_t n) -> bool {
            if (n == 0) return true;
            ofs.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
            return static_cast<bool>(ofs);
        };
        bool ok = wr(&hdr, sizeof(hdr)) &&
                  wr(snap.tokens.data(), static_cast<uint64_t>(snap.tokens.size()) * sizeof(int32_t));
        for (size_t i = 0; ok && i < snap.gdn_conv.size(); ++i) {
            ok = wr(snap.gdn_conv[i].data(), static_cast<uint64_t>(snap.gdn_conv[i].size()) * sizeof(bf16_t));
        }
        for (size_t i = 0; ok && i < snap.gdn_ssm.size(); ++i) {
            ok = wr(snap.gdn_ssm[i].data(), static_cast<uint64_t>(snap.gdn_ssm[i].size()) * sizeof(float));
        }
        if (ok) ok = wr(snap.ple_conv.data(), static_cast<uint64_t>(snap.ple_conv.size()) * sizeof(bf16_t));
        if (ok && has_warm) {
            ok = wr(snap.mtp_k.data(), static_cast<uint64_t>(snap.mtp_k.size()) * sizeof(bf16_t)) &&
                 wr(snap.mtp_v.data(), static_cast<uint64_t>(snap.mtp_v.size()) * sizeof(bf16_t)) &&
                 wr(snap.mtp_idx_k.data(), static_cast<uint64_t>(snap.mtp_idx_k.size()) * sizeof(bf16_t)) &&
                 wr(snap.last_backbone_hidden.data(), static_cast<uint64_t>(snap.last_backbone_hidden.size()) * sizeof(bf16_t));
        }
        if (ok) {
            ok = wr(snap.qsa_k.data(), static_cast<uint64_t>(snap.qsa_k.size())) &&
                 wr(snap.qsa_v.data(), static_cast<uint64_t>(snap.qsa_v.size())) &&
                 wr(snap.qsa_pk.data(), static_cast<uint64_t>(snap.qsa_pk.size()));
        }
        ofs.flush();
        if (!ok || !ofs.good()) {
            ofs.close();
            std::error_code rm_ec;
            std::filesystem::remove(tmp_path, rm_ec);
            if (err) *err = "failed writing SSD checkpoint payload";
            return false;
        }
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        if (err) *err = "atomic rename failed for SSD checkpoint: " + path;
        return false;
    }
    if (out_file_bytes) *out_file_bytes = sizeof(SsdCheckpointHeader) + payload_bytes;
    return true;
}

bool peek_ssd_checkpoint_file(const std::string& path,
                              uint64_t expected_fp,
                              const Qwen4Config& cfg,
                              KvQuantMode quant,
                              std::vector<int32_t>& out_tokens,
                              uint64_t& out_file_bytes,
                              std::string* err) {
    out_tokens.clear();
    out_file_bytes = 0;
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < sizeof(SsdCheckpointHeader)) {
        if (err) *err = "SSD checkpoint missing or truncated";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open SSD checkpoint for peek";
        return false;
    }
    SsdCheckpointHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        if (err) *err = "failed to read SSD checkpoint header";
        return false;
    }
    if (std::memcmp(hdr.magic, kSsdMagic, 8) != 0 || hdr.version != kSsdVersion ||
        hdr.header_bytes != sizeof(SsdCheckpointHeader)) {
        if (err) *err = "invalid SSD checkpoint magic/version";
        return false;
    }
    if (expected_fp != 0 && hdr.model_fingerprint != expected_fp) {
        if (err) *err = "SSD checkpoint model fingerprint mismatch";
        return false;
    }
    if (hdr.num_tokens == 0 || hdr.num_tokens > 524288u ||
        (hdr.num_tokens % Qwen4KvPool::kPageTokens) != 0 ||
        hdr.num_pages != hdr.num_tokens / Qwen4KvPool::kPageTokens) {
        if (err) *err = "invalid SSD checkpoint token/page counts";
        return false;
    }
    if (hdr.num_qsa_layers != static_cast<uint32_t>(cfg.num_full_layers()) ||
        hdr.num_lin_layers != static_cast<uint32_t>(cfg.num_linear_layers()) ||
        hdr.kv_quant != static_cast<uint32_t>(quant)) {
        if (err) *err = "SSD checkpoint architecture/quant mismatch";
        return false;
    }
    if (fsz != sizeof(SsdCheckpointHeader) + hdr.payload_bytes) {
        if (err) *err = "SSD checkpoint file size mismatch";
        return false;
    }
    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
    if (tok_bytes > hdr.payload_bytes) {
        if (err) *err = "SSD checkpoint token section truncated";
        return false;
    }
    out_tokens.resize(hdr.num_tokens);
    if (!ifs.read(reinterpret_cast<char*>(out_tokens.data()), static_cast<std::streamsize>(tok_bytes))) {
        out_tokens.clear();
        if (err) *err = "failed to read SSD checkpoint tokens";
        return false;
    }
    if (ssd_hash_tokens_fnv1a(out_tokens.data(), out_tokens.size()) != hdr.token_hash) {
        out_tokens.clear();
        if (err) *err = "SSD checkpoint token hash mismatch";
        return false;
    }
    out_file_bytes = fsz;
    return true;
}

bool load_ssd_checkpoint_entry(const std::string& path,
                               uint64_t expected_fp,
                               const Qwen4Config& cfg,
                               Qwen4KvPool& pool,
                               HybridPrefixEntry& out_entry,
                               std::string* err,
                               bool* out_file_invalid) {
    if (out_file_invalid) *out_file_invalid = false;
    auto mark_invalid = [&](const char* msg) -> bool {
        if (out_file_invalid) *out_file_invalid = true;
        if (err) *err = msg;
        return false;
    };

    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < sizeof(SsdCheckpointHeader)) {
        return mark_invalid("SSD checkpoint missing or truncated");
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "failed to open SSD checkpoint for read";
        return false;
    }
    SsdCheckpointHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        return mark_invalid("failed to read SSD checkpoint header");
    }
    if (std::memcmp(hdr.magic, kSsdMagic, 8) != 0 || hdr.version != kSsdVersion ||
        hdr.header_bytes != sizeof(SsdCheckpointHeader)) {
        return mark_invalid("invalid SSD checkpoint magic/version");
    }
    if (expected_fp != 0 && hdr.model_fingerprint != expected_fp) {
        return mark_invalid("SSD checkpoint model fingerprint mismatch");
    }
    if (hdr.num_tokens == 0 || hdr.num_tokens > 524288u ||
        (hdr.num_tokens % Qwen4KvPool::kPageTokens) != 0 ||
        hdr.num_pages != hdr.num_tokens / Qwen4KvPool::kPageTokens) {
        return mark_invalid("invalid SSD checkpoint token/page counts");
    }
    const size_t n_qsa = static_cast<size_t>(pool.num_qsa_layers);
    const size_t n_lin = static_cast<size_t>(cfg.num_linear_layers());
    const size_t kv_pb = pool.kv_page_bytes();
    const size_t pk_pb = pool.pk_page_elems() * sizeof(bf16_t);
    if (hdr.num_qsa_layers != static_cast<uint32_t>(n_qsa) ||
        hdr.num_lin_layers != static_cast<uint32_t>(n_lin) ||
        hdr.kv_quant != static_cast<uint32_t>(pool.kv_quant) ||
        hdr.kv_page_bytes != static_cast<uint32_t>(kv_pb) ||
        hdr.pk_page_bytes != static_cast<uint32_t>(pk_pb)) {
        return mark_invalid("SSD checkpoint KV pool layout mismatch");
    }
    if (hdr.has_warm_mtp != 0 && (hdr.mtp_seq_len == 0 || hdr.mtp_seq_len > 512u)) {
        return mark_invalid("SSD checkpoint invalid warm MTP length");
    }

    const size_t gdn_conv_elems = static_cast<size_t>(cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
    const size_t gdn_ssm_elems = static_cast<size_t>(cfg.linear_num_value_heads) *
                                 cfg.linear_value_head_dim * cfg.linear_key_head_dim;
    const size_t ple_conv_elems = static_cast<size_t>(cfg.ple_conv_state_len()) * cfg.hc_hidden_size();
    const bool has_warm = (hdr.has_warm_mtp != 0);
    const size_t mtp_kv_elems = has_warm
        ? static_cast<size_t>(hdr.mtp_seq_len) * cfg.num_key_value_heads * cfg.head_dim
        : 0;
    const size_t mtp_ik_elems = has_warm
        ? static_cast<size_t>(hdr.mtp_seq_len) * cfg.indexer_head_dim
        : 0;
    const size_t hc_elems = has_warm ? static_cast<size_t>(cfg.hc_hidden_size()) : 0;

    const uint64_t tok_bytes = static_cast<uint64_t>(hdr.num_tokens) * sizeof(int32_t);
    const uint64_t gdn_conv_layer_bytes = static_cast<uint64_t>(gdn_conv_elems) * sizeof(bf16_t);
    const uint64_t gdn_ssm_layer_bytes = static_cast<uint64_t>(gdn_ssm_elems) * sizeof(float);
    const uint64_t ple_bytes = static_cast<uint64_t>(ple_conv_elems) * sizeof(bf16_t);
    const uint64_t mtp_kv_bytes = static_cast<uint64_t>(mtp_kv_elems) * sizeof(bf16_t);
    const uint64_t mtp_ik_bytes = static_cast<uint64_t>(mtp_ik_elems) * sizeof(bf16_t);
    const uint64_t hc_bytes = static_cast<uint64_t>(hc_elems) * sizeof(bf16_t);
    const uint64_t qk_bytes = static_cast<uint64_t>(n_qsa) * hdr.num_pages * kv_pb;
    const uint64_t qpk_bytes = static_cast<uint64_t>(n_qsa) * hdr.num_pages * pk_pb;

    const uint64_t expected_payload =
        tok_bytes +
        static_cast<uint64_t>(n_lin) * (gdn_conv_layer_bytes + gdn_ssm_layer_bytes) +
        ple_bytes +
        (has_warm ? (2ULL * mtp_kv_bytes + mtp_ik_bytes + hc_bytes) : 0ULL) +
        2ULL * qk_bytes + qpk_bytes;
    if (hdr.payload_bytes != expected_payload || fsz != sizeof(SsdCheckpointHeader) + expected_payload) {
        return mark_invalid("SSD checkpoint payload size mismatch");
    }

    HybridPrefixEntry tmp;
    tmp.hash = hdr.token_hash;
    tmp.tokens.resize(hdr.num_tokens);
    tmp.gdn_conv.resize(n_lin);
    tmp.gdn_ssm.resize(n_lin);
    for (size_t i = 0; i < n_lin; ++i) {
        tmp.gdn_conv[i].resize(gdn_conv_elems);
        tmp.gdn_ssm[i].resize(gdn_ssm_elems);
    }
    tmp.ple_token_history[0] = hdr.ple_token_history[0];
    tmp.ple_token_history[1] = hdr.ple_token_history[1];
    tmp.ple_conv.resize(ple_conv_elems);
    if (has_warm) {
        tmp.mtp_seq_len = static_cast<int>(hdr.mtp_seq_len);
        tmp.mtp_k.resize(mtp_kv_elems);
        tmp.mtp_v.resize(mtp_kv_elems);
        tmp.mtp_idx_k.resize(mtp_ik_elems);
        tmp.last_backbone_hidden.resize(hc_elems);
    }
    std::vector<uint8_t> qsa_k(static_cast<size_t>(qk_bytes));
    std::vector<uint8_t> qsa_v(static_cast<size_t>(qk_bytes));
    std::vector<uint8_t> qsa_pk(static_cast<size_t>(qpk_bytes));

    auto rd = [&](void* p, uint64_t n) -> bool {
        if (n == 0) return true;
        return static_cast<bool>(ifs.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n)));
    };
    bool ok = rd(tmp.tokens.data(), tok_bytes);
    for (size_t i = 0; ok && i < n_lin; ++i) ok = rd(tmp.gdn_conv[i].data(), gdn_conv_layer_bytes);
    for (size_t i = 0; ok && i < n_lin; ++i) ok = rd(tmp.gdn_ssm[i].data(), gdn_ssm_layer_bytes);
    if (ok) ok = rd(tmp.ple_conv.data(), ple_bytes);
    if (ok && has_warm) {
        ok = rd(tmp.mtp_k.data(), mtp_kv_bytes) &&
             rd(tmp.mtp_v.data(), mtp_kv_bytes) &&
             rd(tmp.mtp_idx_k.data(), mtp_ik_bytes) &&
             rd(tmp.last_backbone_hidden.data(), hc_bytes);
    }
    if (ok) {
        ok = rd(qsa_k.data(), qk_bytes) &&
             rd(qsa_v.data(), qk_bytes) &&
             rd(qsa_pk.data(), qpk_bytes);
    }
    if (!ok) return mark_invalid("failed to read SSD checkpoint payload");

    uint32_t crc = 0;
    crc = ssd_crc32_update(crc, tmp.tokens.data(), static_cast<size_t>(tok_bytes));
    for (size_t i = 0; i < n_lin; ++i) {
        crc = ssd_crc32_update(crc, tmp.gdn_conv[i].data(), static_cast<size_t>(gdn_conv_layer_bytes));
    }
    for (size_t i = 0; i < n_lin; ++i) {
        crc = ssd_crc32_update(crc, tmp.gdn_ssm[i].data(), static_cast<size_t>(gdn_ssm_layer_bytes));
    }
    crc = ssd_crc32_update(crc, tmp.ple_conv.data(), static_cast<size_t>(ple_bytes));
    if (has_warm) {
        crc = ssd_crc32_update(crc, tmp.mtp_k.data(), static_cast<size_t>(mtp_kv_bytes));
        crc = ssd_crc32_update(crc, tmp.mtp_v.data(), static_cast<size_t>(mtp_kv_bytes));
        crc = ssd_crc32_update(crc, tmp.mtp_idx_k.data(), static_cast<size_t>(mtp_ik_bytes));
        crc = ssd_crc32_update(crc, tmp.last_backbone_hidden.data(), static_cast<size_t>(hc_bytes));
    }
    crc = ssd_crc32_update(crc, qsa_k.data(), static_cast<size_t>(qk_bytes));
    crc = ssd_crc32_update(crc, qsa_v.data(), static_cast<size_t>(qk_bytes));
    crc = ssd_crc32_update(crc, qsa_pk.data(), static_cast<size_t>(qpk_bytes));
    if (crc != hdr.payload_crc32) {
        return mark_invalid("SSD checkpoint CRC32 mismatch");
    }
    if (ssd_hash_tokens_fnv1a(tmp.tokens.data(), tmp.tokens.size()) != hdr.token_hash) {
        return mark_invalid("SSD checkpoint token hash mismatch");
    }

    // Only allocate KV pool pages AFTER file integrity is 100% verified.
    // Transient KV pool exhaustion leaves *out_file_invalid == false so valid SSD files are never deleted!
    if (!pool.alloc_pages(static_cast<int>(hdr.num_pages), tmp.pages)) {
        if (err) *err = "Qwen4KvPool temporarily out of pages for SSD restore";
        return false;
    }

    const size_t n_pages = hdr.num_pages;
    for (size_t q = 0; q < n_qsa; ++q) {
        auto* k_slab = reinterpret_cast<uint8_t*>(pool.k_layers[q]);
        auto* v_slab = reinterpret_cast<uint8_t*>(pool.v_layers[q]);
        auto* pk_slab = reinterpret_cast<uint8_t*>(pool.pk_layers[q]);
        const uint8_t* sk = qsa_k.data() + q * n_pages * kv_pb;
        const uint8_t* sv = qsa_v.data() + q * n_pages * kv_pb;
        const uint8_t* spk = qsa_pk.data() + q * n_pages * pk_pb;
        for (size_t pi = 0; pi < n_pages; ++pi) {
            const size_t pid = static_cast<size_t>(tmp.pages[pi]);
            std::memcpy(k_slab + pid * kv_pb, sk + pi * kv_pb, kv_pb);
            std::memcpy(v_slab + pid * kv_pb, sv + pi * kv_pb, kv_pb);
            std::memcpy(pk_slab + pid * pk_pb, spk + pi * pk_pb, pk_pb);
        }
    }

    out_entry = std::move(tmp);
    return true;
}

Qwen4SsdPrefixStore::~Qwen4SsdPrefixStore() {
    shutdown();
}

bool Qwen4SsdPrefixStore::init(const std::string& root_dir,
                               uint64_t budget_bytes,
                               uint64_t model_fp,
                               const Qwen4Config& cfg,
                               KvQuantMode quant) {
    shutdown();
    if (root_dir.empty() || root_dir == "off" || root_dir == "none" || budget_bytes == 0 || model_fp == 0) {
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root_p(root_dir);
    const std::string ns_name = "q4_" + hex16_u64(model_fp);
    const fs::path ns_p = root_p / ns_name;
    fs::create_directories(ns_p, ec);
    if (ec) {
        std::fprintf(stderr, "[SSD-CACHE] Failed to create '%s': %s\n", ns_p.string().c_str(), ec.message().c_str());
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    root_dir_ = root_p.string();
    ns_name_ = ns_name;
    ns_dir_ = ns_p.string();
    model_fp_ = model_fp;
    entries_.clear();
    foreign_entries_.clear();
    pending_writes_.clear();
    pending_keys_.clear();
    own_bytes_ = 0;
    foreign_bytes_ = 0;
    tick_ = 0;
    hits_ = 0;
    writes_ = 0;
    evictions_ = 0;
    reused_tokens_ = 0;
    active_read_path_.clear();

    struct ScannedOwn { uint64_t mt; SsdEntry e; };
    struct ScannedFor { uint64_t mt; ForeignEntry e; };
    std::vector<ScannedOwn> own_list;
    std::vector<ScannedFor> for_list;

    std::error_code outer_ec;
    for (fs::directory_iterator dit(root_p, outer_ec), dend; !outer_ec && dit != dend; dit.increment(outer_ec)) {
        const auto& de = *dit;
        std::error_code de_ec;
        const std::string dname = de.path().filename().string();
        if (de.is_regular_file(de_ec) && !de_ec) {
            if (ends_with_str(dname, ".tmp")) {
                std::error_code rm_ec;
                fs::remove(de.path(), rm_ec);
            }
            continue;
        }
        de_ec.clear();
        if (!de.is_directory(de_ec) || de_ec) continue;
        const bool is_ours = (dname == ns_name);
        std::error_code inner_ec;
        for (fs::directory_iterator fit(de.path(), inner_ec), fend; !inner_ec && fit != fend; fit.increment(inner_ec)) {
            const auto& fe = *fit;
            std::error_code fe_ec;
            if (!fe.is_regular_file(fe_ec) || fe_ec) continue;
            const std::string fname = fe.path().filename().string();
            const std::string fpath = fe.path().string();
            if (is_ours && ends_with_str(fname, ".tmp")) {
                std::error_code rm_ec;
                fs::remove(fe.path(), rm_ec);
                continue;
            }
            if (!ends_with_str(fname, ".bin")) continue;
            fe_ec.clear();
            const uint64_t fsz = fe.file_size(fe_ec);
            if (fe_ec) continue;
            const uint64_t mt = file_mtime_u64(fe.path());
            if (!is_ours) {
                for_list.push_back(ScannedFor{mt, ForeignEntry{fpath, fsz, 0}});
                continue;
            }
            std::vector<int32_t> toks;
            uint64_t checked_sz = 0;
            if (!peek_ssd_checkpoint_file(fpath, model_fp, cfg, quant, toks, checked_sz, nullptr)) {
                std::error_code rm_ec;
                fs::remove(fe.path(), rm_ec);
                continue;
            }
            const uint64_t th = ssd_hash_tokens_fnv1a(toks.data(), toks.size());
            own_list.push_back(ScannedOwn{mt, SsdEntry{std::move(toks), th, fpath, checked_sz, 0}});
        }
    }

    std::sort(own_list.begin(), own_list.end(), [](const ScannedOwn& a, const ScannedOwn& b) { return a.mt < b.mt; });
    std::sort(for_list.begin(), for_list.end(), [](const ScannedFor& a, const ScannedFor& b) { return a.mt < b.mt; });
    size_t oi = 0, fi = 0;
    while (oi < own_list.size() || fi < for_list.size()) {
        const bool pick_own = (fi >= for_list.size()) || (oi < own_list.size() && own_list[oi].mt <= for_list[fi].mt);
        if (pick_own) {
            auto& item = own_list[oi++];
            item.e.lru_tick = ++tick_;
            own_bytes_ += item.e.file_bytes;
            entries_.push_back(std::move(item.e));
        } else {
            auto& item = for_list[fi++];
            item.e.lru_tick = ++tick_;
            foreign_bytes_ += item.e.file_bytes;
            foreign_entries_.push_back(std::move(item.e));
        }
    }

    const uint64_t existing_total = own_bytes_ + foreign_bytes_;
    uint64_t eff_budget = budget_bytes;
    fs::space_info sp = fs::space(root_p, ec);
    if (!ec) {
        const uint64_t max_safe = (sp.available + existing_total > kDriveFreeReserveBytes)
                                      ? (sp.available + existing_total - kDriveFreeReserveBytes)
                                      : 0ULL;
        if (max_safe < eff_budget) eff_budget = max_safe;
    }
    budget_bytes_ = eff_budget;
    evict_lru_locked(0);

    const bool en = (budget_bytes_ > 0);
    enabled_.store(en, std::memory_order_relaxed);
    if (en) {
        stop_ = false;
        writer_thread_ = std::thread(&Qwen4SsdPrefixStore::writer_loop, this);
    }
    std::printf("[SSD-CACHE] Ready dir=%s ns=%s | own=%zu (%.1f MiB) foreign=%zu (%.1f MiB) budget=%.1f GiB\n",
                root_dir_.c_str(), ns_name_.c_str(),
                entries_.size(), static_cast<double>(own_bytes_) / (1024.0 * 1024.0),
                foreign_entries_.size(), static_cast<double>(foreign_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(budget_bytes_) / (1024.0 * 1024.0 * 1024.0));
    return en;
}

void Qwen4SsdPrefixStore::shutdown() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (writer_thread_.joinable()) writer_thread_.join();
    enabled_.store(false, std::memory_order_relaxed);
}

void Qwen4SsdPrefixStore::enqueue_write(SsdCheckpointPayload&& payload) {
    if (!enabled_.load(std::memory_order_relaxed) || payload.tokens.empty()) return;
    const uint64_t th = ssd_hash_tokens_fnv1a(payload.tokens.data(), payload.tokens.size());
    const std::string key = "q4_" + hex16_u64(th) + "_" + std::to_string(payload.tokens.size());

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || budget_bytes_ == 0) return;
        for (auto& e : entries_) {
            if (e.token_hash == th && e.tokens == payload.tokens) {
                e.lru_tick = ++tick_;
                return;
            }
        }
        if (pending_keys_.count(key) != 0) return;
        if (pending_writes_.size() >= kMaxPendingWrites) return;
        const uint64_t est = estimate_ssd_checkpoint_bytes(payload);
        if (est > budget_bytes_) return;

        WriteJob job;
        job.key = key;
        job.path = (std::filesystem::path(ns_dir_) / (key + ".bin")).string();
        job.token_hash = th;
        job.payload = std::move(payload);
        pending_keys_.insert(key);
        pending_writes_.push_back(std::move(job));
    }
    cv_.notify_one();
}

int Qwen4SsdPrefixStore::begin_longest_read(const int32_t* tokens,
                                            int len,
                                            int min_beat_len,
                                            std::string& out_path,
                                            std::vector<int32_t>& out_tokens) {
    out_path.clear();
    out_tokens.clear();
    if (!enabled_.load(std::memory_order_relaxed) || !tokens || len <= Qwen4KvPool::kPageTokens) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    SsdEntry* best = nullptr;
    size_t best_len = static_cast<size_t>(std::max(0, min_beat_len));
    const size_t ulen = static_cast<size_t>(len);
    for (auto& e : entries_) {
        const size_t n = e.tokens.size();
        if (n == 0 || n >= ulen || n <= best_len) continue;
        if (std::memcmp(e.tokens.data(), tokens, n * sizeof(int32_t)) == 0) {
            best = &e;
            best_len = n;
        }
    }
    if (!best) return 0;
    best->lru_tick = ++tick_;
    out_path = best->path;
    out_tokens = best->tokens;
    active_read_path_ = out_path;
    return static_cast<int>(best_len);
}

void Qwen4SsdPrefixStore::finish_read(const std::string& path,
                                      bool loaded,
                                      bool file_invalid,
                                      size_t matched_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_read_path_ == path) active_read_path_.clear();
    if (loaded) {
        ++hits_;
        reused_tokens_ += matched_tokens;
        return;
    }
    if (file_invalid) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path == path) {
                if (own_bytes_ >= entries_[i].file_bytes) own_bytes_ -= entries_[i].file_bytes;
                else own_bytes_ = 0;
                entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
        std::error_code rm_ec;
        std::filesystem::remove(std::filesystem::path(path), rm_ec);
    }
}

void Qwen4SsdPrefixStore::evict_lru_locked(uint64_t need_bytes) {
    while (own_bytes_ + foreign_bytes_ + need_bytes > budget_bytes_) {
        size_t best_own = entries_.size();
        uint64_t best_own_tick = UINT64_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (!active_read_path_.empty() && entries_[i].path == active_read_path_) continue;
            if (entries_[i].lru_tick < best_own_tick) {
                best_own_tick = entries_[i].lru_tick;
                best_own = i;
            }
        }
        size_t best_for = foreign_entries_.size();
        uint64_t best_for_tick = UINT64_MAX;
        for (size_t i = 0; i < foreign_entries_.size(); ++i) {
            if (foreign_entries_[i].lru_tick < best_for_tick) {
                best_for_tick = foreign_entries_[i].lru_tick;
                best_for = i;
            }
        }
        if (best_own == entries_.size() && best_for == foreign_entries_.size()) break;
        const bool evict_own = (best_for == foreign_entries_.size()) ||
                               (best_own != entries_.size() && best_own_tick <= best_for_tick);
        std::error_code rm_ec;
        if (evict_own) {
            std::filesystem::remove(std::filesystem::path(entries_[best_own].path), rm_ec);
            if (own_bytes_ >= entries_[best_own].file_bytes) own_bytes_ -= entries_[best_own].file_bytes;
            else own_bytes_ = 0;
            entries_.erase(entries_.begin() + static_cast<ptrdiff_t>(best_own));
        } else {
            std::filesystem::remove(std::filesystem::path(foreign_entries_[best_for].path), rm_ec);
            if (foreign_bytes_ >= foreign_entries_[best_for].file_bytes) foreign_bytes_ -= foreign_entries_[best_for].file_bytes;
            else foreign_bytes_ = 0;
            foreign_entries_.erase(foreign_entries_.begin() + static_cast<ptrdiff_t>(best_for));
        }
        ++evictions_;
    }
}

void Qwen4SsdPrefixStore::writer_loop() {
    while (true) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return !pending_writes_.empty() || stop_; });
            if (pending_writes_.empty() && stop_) break;
            job = std::move(pending_writes_.front());
            pending_writes_.pop_front();
        }

        const uint64_t est_bytes = estimate_ssd_checkpoint_bytes(job.payload);
        bool can_write = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (est_bytes > budget_bytes_) {
                can_write = false;
            } else {
                // Respect >= 4 GiB volume free-space reserve before writing
                std::error_code sp_ec;
                auto sp = std::filesystem::space(std::filesystem::path(root_dir_), sp_ec);
                if (!sp_ec && sp.available < kDriveFreeReserveBytes + est_bytes) {
                    const uint64_t deficit = (kDriveFreeReserveBytes + est_bytes) - sp.available;
                    const uint64_t cur_used = own_bytes_ + foreign_bytes_;
                    const uint64_t cap = (cur_used > deficit) ? (cur_used - deficit) : 0ULL;
                    if (cap < budget_bytes_) budget_bytes_ = cap;
                }
                evict_lru_locked(est_bytes);
                if (own_bytes_ + foreign_bytes_ + est_bytes > budget_bytes_) {
                    can_write = false;
                }
            }
        }

        uint64_t written_bytes = 0;
        std::string werr;
        const bool ok = can_write && write_ssd_checkpoint_file(job.payload, job.path, &written_bytes, &werr);
        if (!ok && can_write && !werr.empty()) {
            std::fprintf(stderr, "[SSD-CACHE] Write failed (%s): %s\n", job.key.c_str(), werr.c_str());
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_keys_.erase(job.key);
            if (ok) {
                bool replaced = false;
                for (auto& e : entries_) {
                    if (e.path == job.path) {
                        if (own_bytes_ >= e.file_bytes) own_bytes_ -= e.file_bytes;
                        else own_bytes_ = 0;
                        e.file_bytes = written_bytes;
                        e.lru_tick = ++tick_;
                        own_bytes_ += written_bytes;
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) {
                    entries_.push_back(SsdEntry{std::move(job.payload.tokens), job.token_hash, job.path, written_bytes, ++tick_});
                    own_bytes_ += written_bytes;
                }
                ++writes_;
            }
        }
    }
}

SsdCacheTelemetry Qwen4SsdPrefixStore::telemetry() const {
    SsdCacheTelemetry t;
    std::lock_guard<std::mutex> lk(mu_);
    t.enabled = enabled_.load(std::memory_order_relaxed);
    t.dir = root_dir_;
    t.ns_name = ns_name_;
    t.entries = entries_.size();
    t.foreign_files = foreign_entries_.size();
    t.own_disk_mib = static_cast<double>(own_bytes_) / (1024.0 * 1024.0);
    t.foreign_disk_mib = static_cast<double>(foreign_bytes_) / (1024.0 * 1024.0);
    t.total_disk_mib = static_cast<double>(own_bytes_ + foreign_bytes_) / (1024.0 * 1024.0);
    t.budget_mib = static_cast<double>(budget_bytes_) / (1024.0 * 1024.0);
    t.hits = hits_;
    t.writes = writes_;
    t.evictions = evictions_;
    t.reused_tokens = reused_tokens_;
    t.pending_writes = pending_writes_.size();
    return t;
}

}  // namespace qwen4
