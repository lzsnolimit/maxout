#pragma once

#include "core/qwen4_config.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// =============================================================================
// Qwen4KvPool: Lossless BF16 Paged KV + Pooled Indexer Pool (500K+ tokens!)
// =============================================================================
// Physical page geometry:
//   - kPageTokens    = 16 tokens per page
//   - kPageIdxBlocks = 4 pooled indexer blocks per page (compress_ratio = 4)
//   - Per QSA layer (10 layers total):
//       K_pool[layer]  : [num_pages, 16, 2, 256] BF16 (16 KiB/page/layer)
//       V_pool[layer]  : [num_pages, 16, 2, 256] BF16 (16 KiB/page/layer)
//       PK_pool[layer] : [num_pages,  4, 128]    BF16 ( 1 KiB/page/layer)
//   - Total per 16-token page across all 10 QSA layers = 330 KiB = 20.625 KiB/token.
//   - 500,000 tokens = 31,250 pages = 9.835 GiB in 100% lossless BF16!
//   - Supports Copy-on-Write (CoW) shared prefix pages via reference counting.
struct Qwen4KvPool {
    static constexpr int kPageTokens = 16;
    static constexpr int kPageIdxBlocks = 4;  // 16 / 4

    int num_qsa_layers = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int idx_head_dim = 0;
    int num_pages = 0;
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
    bool init(const Qwen4Config& cfg, int capacity_tokens, std::string* err = nullptr);
    void shutdown();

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

    // Exact per-layer page byte strides.
    size_t kv_page_elems() const {
        return static_cast<size_t>(kPageTokens) * n_kv_heads * head_dim;
    }
    size_t pk_page_elems() const {
        return static_cast<size_t>(kPageIdxBlocks) * idx_head_dim;
    }
};

// =============================================================================
// Qwen4HybridPrefixCache: Hybrid Prefix Checkpoint Cache (QSA CoW Pages + GDN + PLE)
// =============================================================================
// Caches page-aligned (multiple of 16 tokens) prefixes so subsequent requests sharing
// the same system prompt / conversation prefix skip prefill in < 1 ms with ZERO KV copy!
struct HybridPrefixEntry {
    uint64_t hash = 0;
    std::vector<int32_t> tokens;        // exact prefix tokens (length is multiple of 16)
    std::vector<int32_t> pages;         // retained physical page IDs in Qwen4KvPool
    // Snapshot of recurrent states at exact length `tokens.size()` (CPU RAM, ~61.5 MiB/entry):
    std::vector<std::vector<bf16_t>> gdn_conv;
    std::vector<std::vector<float>> gdn_ssm;
    int32_t ple_token_history[2] = {0, 0};
    std::vector<bf16_t> ple_conv;
    uint64_t last_used_tick = 0;
};

class Qwen4HybridPrefixCache {
public:
    Qwen4HybridPrefixCache() = default;
    ~Qwen4HybridPrefixCache();

    void init(Qwen4KvPool* pool, int max_entries = 16);
    void clear();

    // Find the longest cached prefix matching `tokens[0 .. len-1]` (must leave >= 1 token to prefill).
    // Returns matched token count (multiple of 16) and fills `out_entry` copy (retaining its pages).
    // Caller owns the retained pages in `out_entry.pages`!
    int lookup_longest(const int32_t* tokens, int len, HybridPrefixEntry& out_entry);

    // Insert a page-aligned prefix checkpoint (retains pages in pool; evicts LRU if full or under page pressure).
    void insert(const HybridPrefixEntry& entry);

    // Evict least-recently-used cached prefix entry, returning true if an entry was evicted.
    bool evict_lru_one();

    // Evict LRU cached prefixes until pool_->free_token_capacity() >= target_free_tokens (or cache empty).
    void evict_until_free_tokens(int target_free_tokens);

    size_t size() const;

private:
    static uint64_t hash_tokens(const int32_t* tokens, int len);

    Qwen4KvPool* pool_ = nullptr;
    int max_entries_ = 16;
    uint64_t tick_ = 0;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, HybridPrefixEntry> entries_;
};

}  // namespace qwen4
