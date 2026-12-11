#pragma once

#include "core/qwen4_config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class KvQuantMode {
    kBf16 = 0,
    kQ8 = 1,
};

// =============================================================================
// Qwen4KvPool: Lossless BF16 or Group-32 Q8 Paged KV + Pooled Indexer Pool
// =============================================================================
// Physical page geometry:
//   - kPageTokens    = 16 tokens per page
//   - kPageIdxBlocks = 4 pooled indexer blocks per page (compress_ratio = 4)
//   - Per QSA layer (10 layers total):
//       BF16 mode:
//         K_pool[layer]  : [num_pages, 16, 2, 256] BF16 (16 KiB/page/layer)
//         V_pool[layer]  : [num_pages, 16, 2, 256] BF16 (16 KiB/page/layer)
//       Q8 mode (group-32 symmetric int8 + FP16 scale, 272 B/head for head_dim=256):
//         K_pool[layer]  : [num_pages, 16, 2, 272 B]    (8.5 KiB/page/layer)
//         V_pool[layer]  : [num_pages, 16, 2, 272 B]    (8.5 KiB/page/layer)
//       PK_pool[layer]   : [num_pages,  4, 128] BF16    (1.0 KiB/page/layer, always lossless BF16)
//   - BF16: 330 KiB/page = 20.625 KiB/token -> 500K tokens = 9.835 GiB.
//   - Q8  : 180 KiB/page = 11.250 KiB/token -> 500K tokens = 5.364 GiB, 1M tokens = 10.729 GiB!
//   - Supports Copy-on-Write (CoW) shared prefix pages via reference counting.
struct Qwen4KvPool {
    static constexpr int kPageTokens = 16;
    static constexpr int kPageIdxBlocks = 4;  // 16 / 4
    static constexpr size_t kQ8HeadBytes = 272;  // 256 int8 + 8 half scales (head_dim=256, 16-byte aligned)

    int num_qsa_layers = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int idx_head_dim = 0;
    int num_pages = 0;
    KvQuantMode kv_quant = KvQuantMode::kBf16;
    size_t total_bytes = 0;

    // Per-QSA-layer shared Metal slabs (each <= ~488 MiB even at 500K tokens).
    std::vector<bf16_t*> k_layers;   // [num_qsa_layers], each [num_pages, 16, n_kv_heads, head_dim]
    std::vector<bf16_t*> v_layers;   // [num_qsa_layers], each [num_pages, 16, n_kv_heads, head_dim]
    std::vector<bf16_t*> pk_layers;  // [num_qsa_layers], each [num_pages,  4, idx_head_dim]

    // Page allocator + Copy-on-Write refcounts (thread-safe).
    mutable std::mutex mu;
    std::vector<int32_t> free_pages;
    std::vector<uint32_t> ref_counts;

    Qwen4KvPool() = default;
    ~Qwen4KvPool();
    Qwen4KvPool(const Qwen4KvPool&) = delete;
    Qwen4KvPool& operator=(const Qwen4KvPool&) = delete;

    // Initialize pool for at least `capacity_tokens` tokens (rounded up to multiple of 16).
    bool init(const Qwen4Config& cfg, int capacity_tokens, std::string* err = nullptr) {
        return init(cfg, capacity_tokens, KvQuantMode::kBf16, err);
    }
    bool init(const Qwen4Config& cfg, int capacity_tokens, KvQuantMode quant, std::string* err = nullptr);
    void shutdown();

    bool is_q8() const { return kv_quant == KvQuantMode::kQ8; }
    const char* quant_name() const { return is_q8() ? "q8" : "bf16"; }

    int capacity_tokens() const { return num_pages * kPageTokens; }
    int free_page_count() const;
    int used_page_count() const;
    int free_token_capacity() const { return free_page_count() * kPageTokens; }

    // Allocate `count` new pages with ref_count = 1. Appends to `out_pages`.
    bool alloc_pages(int count, std::vector<int32_t>& out_pages);

    // Increment ref_count on existing shared prefix pages.
    void retain_pages(const std::vector<int32_t>& pages);

    // Decrement ref_count on pages and return zero-ref pages to free_pages.
    void release_pages(const std::vector<int32_t>& pages);

    // Query current ref_count of a physical page (for CoW checks).
    uint32_t ref_count(int32_t page_id) const;

    // Copy all 10 QSA layers' K, V, and PK data from src_page to dst_page (CPU/shared memcpy after sync).
    bool copy_page_sync(int32_t dst_page, int32_t src_page, std::string* err = nullptr);

    // Exact per-layer page element counts and byte strides.
    size_t kv_page_elems() const {
        return static_cast<size_t>(kPageTokens) * n_kv_heads * head_dim;
    }
    size_t kv_page_bytes() const {
        if (kv_quant == KvQuantMode::kQ8) {
            return static_cast<size_t>(kPageTokens) * static_cast<size_t>(n_kv_heads) * kQ8HeadBytes;
        }
        return kv_page_elems() * sizeof(bf16_t);
    }
    size_t kv_layer_bytes() const {
        return static_cast<size_t>(num_pages) * kv_page_bytes();
    }
    size_t pk_page_elems() const {
        return static_cast<size_t>(kPageIdxBlocks) * idx_head_dim;
    }
    size_t pk_layer_bytes() const {
        return static_cast<size_t>(num_pages) * pk_page_elems() * sizeof(bf16_t);
    }
};

// =============================================================================
// Qwen4HybridPrefixCache: Page-Granularity Hybrid Prefix Trie
// =============================================================================
// Organizes cached prefixes as a 16-token page-granularity Prefix Trie:
//   - QSA KV pages (16 tokens/page) are deduplicated and retained ONCE per trie node
//     via Copy-on-Write refcounting in Qwen4KvPool (zero redundant page retention!).
//   - Sparse recurrent checkpoints (30-layer GDN conv/SSM + PLE conv, ~61.5 MiB each)
//     are attached only at checkpoint nodes (turn boundaries, shared LCPs, and periodic
//     4K-token strides), bounded cleanly by `max_entries_`.
//   - `lookup_longest()` walks page-by-page in O(len / 16) time and restores from the
//     deepest matching checkpoint node, refreshing LRU ticks along the entire matched path.
struct HybridPrefixEntry {
    uint64_t hash = 0;
    std::vector<int32_t> tokens;        // exact prefix tokens (length is multiple of 16)
    std::vector<int32_t> pages;         // retained physical page IDs in Qwen4KvPool
    // Snapshot of recurrent states at exact length `tokens.size()` (CPU RAM, ~61.5 MiB/ckpt):
    std::vector<std::vector<bf16_t>> gdn_conv;
    std::vector<std::vector<float>> gdn_ssm;
    int32_t ple_token_history[2] = {0, 0};
    std::vector<bf16_t> ple_conv;
    // Optional warm MTP Layer-0 KV snapshot (<= 512 tokens = <= 1.15 MiB) + last_backbone_hidden [8192]
    int mtp_seq_len = 0;
    std::vector<bf16_t> mtp_k;
    std::vector<bf16_t> mtp_v;
    std::vector<bf16_t> mtp_idx_k;
    std::vector<bf16_t> last_backbone_hidden;
    uint64_t last_used_tick = 0;
};

class Qwen4HybridPrefixCache {
public:
    Qwen4HybridPrefixCache() = default;
    ~Qwen4HybridPrefixCache();

    void init(Qwen4KvPool* pool, int max_entries = 32);
    void clear();

    // Find the longest cached checkpoint prefix matching `tokens[0 .. len-1]` (leaving >= 1 token to prefill).
    // Returns matched token count (multiple of 16) and fills `out_entry` copy (retaining its pages).
    // Caller owns the retained pages in `out_entry.pages`!
    int lookup_longest(const int32_t* tokens, int len, HybridPrefixEntry& out_entry);

    // Insert a page-aligned prefix checkpoint into the Trie (retains new pages once; evicts LRU if full
    // or under KV pool page pressure).
    void insert(const HybridPrefixEntry& entry);

    // Evict least-recently-used cached checkpoint / leaf branch, returning true if anything was evicted.
    bool evict_lru_one();

    // Evict LRU cached leaf branches until pool_->free_token_capacity() >= target_free_tokens (or empty).
    void evict_until_free_tokens(int target_free_tokens);

    // Number of active recurrent checkpoints currently stored in the Trie.
    size_t size() const;

    // Number of non-root 16-token KV page nodes currently retained in the Trie.
    size_t node_count() const;

    // Exact count of tokens in Trie nodes whose physical pages are unpinned (ref_count == 1)
    // and would actually be freed back to Qwen4KvPool upon eviction.
    int evictable_token_capacity() const;

private:
    struct PageKey {
        std::array<int32_t, Qwen4KvPool::kPageTokens> toks{};
        bool operator==(const PageKey& o) const { return toks == o.toks; }
    };
    struct PageKeyHash {
        size_t operator()(const PageKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (int32_t t : k.toks) {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(t));
                h *= 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };

    struct RecurrentCheckpoint {
        std::vector<std::vector<bf16_t>> gdn_conv;
        std::vector<std::vector<float>> gdn_ssm;
        int32_t ple_token_history[2] = {0, 0};
        std::vector<bf16_t> ple_conv;
        int mtp_seq_len = 0;
        std::vector<bf16_t> mtp_k;
        std::vector<bf16_t> mtp_v;
        std::vector<bf16_t> mtp_idx_k;
        std::vector<bf16_t> last_backbone_hidden;
        uint64_t last_used_tick = 0;
    };

    struct TrieNode {
        bool alive = false;
        int parent = -1;
        int depth_pages = 0;
        PageKey key{};
        int32_t page_id = -1;
        uint64_t last_used_tick = 0;
        std::unordered_map<PageKey, int, PageKeyHash> children;
        std::unique_ptr<RecurrentCheckpoint> ckpt;
    };

    int alloc_node_locked();
    void prune_upward_locked(int node_idx);
    bool evict_lru_checkpoint_locked(int skip_node = -1);
    bool evict_lru_leaf_branch_locked(int skip_node = -1, bool skip_pinned = false);

    Qwen4KvPool* pool_ = nullptr;
    int max_entries_ = 32;
    uint64_t tick_ = 0;
    size_t ckpt_count_ = 0;
    size_t live_nodes_ = 0;  // excludes root (node 0)
    mutable std::mutex mu_;
    std::vector<TrieNode> nodes_;
    std::vector<int> free_node_ids_;
};

}  // namespace qwen4
