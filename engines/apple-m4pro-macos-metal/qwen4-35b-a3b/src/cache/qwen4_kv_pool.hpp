#pragma once

#include "core/qwen4_config.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

    // Read-only length query for longest matching checkpoint prefix (does not retain pages or mutate LRU).
    int lookup_longest_len(const int32_t* tokens, int len) const;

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

// =============================================================================
// Wave M2: Apple NVMe SSD 3-Tier Persistent Prefix Cache (RAM <-> NVMe SSD)
// =============================================================================
struct SsdCheckpointHeader {
    char magic[8];                // "Q4MPFX01"
    uint32_t version;             // 1
    uint32_t header_bytes;        // 96
    uint64_t model_fingerprint;   // deterministic model + kv_quant fingerprint
    uint64_t token_hash;          // FNV-1a 64-bit hash of tokens[0..num_tokens-1]
    uint64_t payload_bytes;       // exact byte count following header
    uint32_t num_tokens;          // page-aligned prefix length (>0, multiple of 16)
    uint32_t num_pages;           // num_tokens / 16
    uint32_t num_qsa_layers;      // QSA full-attention layer count (10)
    uint32_t num_lin_layers;      // GDN linear-attention layer count (30)
    uint32_t kv_quant;            // 0 = BF16, 1 = Q8
    uint32_t kv_page_bytes;       // per-layer KV page byte size
    uint32_t pk_page_bytes;       // per-layer lossless BF16 PK page byte size
    int32_t ple_token_history[2]; // 2-token PLE N-gram history
    uint32_t mtp_seq_len;         // 0..512 warm MTP Layer-0 tokens
    uint32_t has_warm_mtp;        // 0 or 1
    uint32_t payload_crc32;       // IEEE 802.3 CRC32 over entire payload
    uint32_t flags;               // reserved (0)
    uint32_t reserved;            // 8-byte alignment pad
};
static_assert(sizeof(SsdCheckpointHeader) == 96, "SsdCheckpointHeader must be 96 bytes");

struct SsdCheckpointPayload {
    uint64_t model_fingerprint = 0;
    uint32_t num_qsa_layers = 0;
    uint32_t num_lin_layers = 0;
    uint32_t kv_quant = 0;
    uint32_t kv_page_bytes = 0;
    uint32_t pk_page_bytes = 0;
    std::vector<int32_t> tokens;
    std::vector<std::vector<bf16_t>> gdn_conv;
    std::vector<std::vector<float>> gdn_ssm;
    int32_t ple_token_history[2] = {0, 0};
    std::vector<bf16_t> ple_conv;
    int mtp_seq_len = 0;
    std::vector<bf16_t> mtp_k;
    std::vector<bf16_t> mtp_v;
    std::vector<bf16_t> mtp_idx_k;
    std::vector<bf16_t> last_backbone_hidden;
    std::vector<uint8_t> qsa_k;   // [num_qsa_layers * num_pages * kv_page_bytes]
    std::vector<uint8_t> qsa_v;   // [num_qsa_layers * num_pages * kv_page_bytes]
    std::vector<uint8_t> qsa_pk;  // [num_qsa_layers * num_pages * pk_page_bytes] (always lossless BF16)
};

struct SsdCacheTelemetry {
    bool enabled = false;
    std::string dir;
    std::string ns_name;
    size_t entries = 0;
    size_t foreign_files = 0;
    double own_disk_mib = 0.0;
    double foreign_disk_mib = 0.0;
    double total_disk_mib = 0.0;
    double budget_mib = 0.0;
    uint64_t hits = 0;
    uint64_t writes = 0;
    uint64_t evictions = 0;
    uint64_t reused_tokens = 0;
    size_t pending_writes = 0;
};

uint64_t ssd_hash_tokens_fnv1a(const int32_t* tokens, size_t count);
uint32_t ssd_crc32_update(uint32_t crc, const void* data, size_t len);
uint64_t compute_model_ssd_fingerprint(const std::string& model_dir,
                                       const Qwen4Config& cfg,
                                       KvQuantMode quant);

bool export_ssd_checkpoint_payload(const Qwen4Config& cfg,
                                   const Qwen4KvPool& pool,
                                   const HybridPrefixEntry& entry,
                                   uint64_t model_fp,
                                   SsdCheckpointPayload& out,
                                   std::string* err = nullptr);

uint64_t estimate_ssd_checkpoint_bytes(const SsdCheckpointPayload& snap);

bool write_ssd_checkpoint_file(const SsdCheckpointPayload& snap,
                               const std::string& path,
                               uint64_t* out_file_bytes = nullptr,
                               std::string* err = nullptr);

bool peek_ssd_checkpoint_file(const std::string& path,
                              uint64_t expected_fp,
                              const Qwen4Config& cfg,
                              KvQuantMode quant,
                              std::vector<int32_t>& out_tokens,
                              uint64_t& out_file_bytes,
                              std::string* err = nullptr);

// Loads & validates a binary SSD checkpoint directly into newly allocated KV pool pages.
// Caller owns `out_entry.pages` on true return!
// Sets `*out_file_invalid = true` ONLY when the on-disk file fails header/size/CRC32/hash validation,
// never on transient KV pool exhaustion.
bool load_ssd_checkpoint_entry(const std::string& path,
                               uint64_t expected_fp,
                               const Qwen4Config& cfg,
                               Qwen4KvPool& pool,
                               HybridPrefixEntry& out_entry,
                               std::string* err = nullptr,
                               bool* out_file_invalid = nullptr);

class Qwen4SsdPrefixStore {
public:
    static constexpr size_t kMaxPendingWrites = 2;
    static constexpr uint64_t kDriveFreeReserveBytes = 4ULL << 30;  // Keep >= 4 GiB free on volume

    Qwen4SsdPrefixStore() = default;
    ~Qwen4SsdPrefixStore();
    Qwen4SsdPrefixStore(const Qwen4SsdPrefixStore&) = delete;
    Qwen4SsdPrefixStore& operator=(const Qwen4SsdPrefixStore&) = delete;

    bool init(const std::string& root_dir,
              uint64_t budget_bytes,
              uint64_t model_fp,
              const Qwen4Config& cfg,
              KvQuantMode quant);
    void shutdown();

    bool enabled() const { return enabled_.load(std::memory_order_relaxed); }

    // Non-blocking enqueue to background writer thread (bounded queue <= 2, deduplicated).
    void enqueue_write(SsdCheckpointPayload&& payload);

    // Pure-RAM index lookup: if SSD has an exact prefix strictly longer than `min_beat_len`
    // and strictly shorter than `len` (leaving >= 1 token to prefill), marks `active_read_path_`,
    // fills `out_path` & `out_tokens`, and returns matched token count. Caller MUST call
    // `finish_read()` after reading so `active_read_path_` is cleared.
    int begin_longest_read(const int32_t* tokens,
                           int len,
                           int min_beat_len,
                           std::string& out_path,
                           std::vector<int32_t>& out_tokens);

    void finish_read(const std::string& path, bool loaded, bool file_invalid, size_t matched_tokens);

    SsdCacheTelemetry telemetry() const;

private:
    struct SsdEntry {
        std::vector<int32_t> tokens;
        uint64_t token_hash = 0;
        std::string path;
        uint64_t file_bytes = 0;
        uint64_t lru_tick = 0;
    };
    struct ForeignEntry {
        std::string path;
        uint64_t file_bytes = 0;
        uint64_t lru_tick = 0;
    };
    struct WriteJob {
        std::string key;
        std::string path;
        uint64_t token_hash = 0;
        SsdCheckpointPayload payload;
    };

    void evict_lru_locked(uint64_t need_bytes);
    void writer_loop();

    std::atomic<bool> enabled_{false};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread writer_thread_;

    std::string root_dir_;
    std::string ns_name_;
    std::string ns_dir_;
    uint64_t model_fp_ = 0;
    uint64_t budget_bytes_ = 0;
    uint64_t own_bytes_ = 0;
    uint64_t foreign_bytes_ = 0;
    uint64_t tick_ = 0;
    uint64_t hits_ = 0;
    uint64_t writes_ = 0;
    uint64_t evictions_ = 0;
    uint64_t reused_tokens_ = 0;
    std::string active_read_path_;

    std::vector<SsdEntry> entries_;
    std::vector<ForeignEntry> foreign_entries_;
    std::deque<WriteJob> pending_writes_;
    std::unordered_set<std::string> pending_keys_;
};

}  // namespace qwen4
