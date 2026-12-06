#pragma once

#include "cache/kv_pool.hpp"
#include "cache/ssd_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ink4060 {

enum class BlockLocation : uint8_t {
    VRAM = 0,
    RAM_PARKED = 1,
    SSD_OFFLOADED = 2,
};

struct HybridCheckpoint {
    int pos = 0;
    int swa_tail_len = 0;         // min(pos, sliding_window)
    size_t swa_tail_bytes = 0;
    size_t conv_state_bytes = 0;
    void* swa_tail_ram = nullptr; // pinned host RAM (null when offloaded to SSD only)
    void* conv_state_ram = nullptr; // pinned host RAM (null when offloaded to SSD only)
};

struct PrefixAcquireResult {
    int reused_tokens = 0;
    size_t vram_hit_blocks = 0;
    size_t ram_promoted_blocks = 0;
    size_t ssd_promoted_blocks = 0;
    bool restored_checkpoint = false;
    bool checkpoint_from_ssd = false;
};

struct PrefixCacheStats {
    size_t cached_nodes = 0;
    size_t vram_blocks_cached = 0;
    size_t ram_blocks_parked = 0;
    size_t ssd_blocks_offloaded = 0;
    size_t ssd_blocks_stored = 0;
    size_t checkpoints_stored = 0;
    size_t ssd_checkpoints_stored = 0;
    size_t ssd_dspark_checkpoints_stored = 0;
    size_t ram_used_bytes = 0;
    size_t ram_budget_bytes = 0;
    uint64_t ssd_used_bytes = 0;
    uint64_t ssd_budget_bytes = 0;
    uint64_t total_acquires = 0;
    uint64_t total_reused_tokens = 0;
    uint64_t total_vram_to_ram_parks = 0;
    uint64_t total_ram_to_vram_promotions = 0;
    uint64_t total_ram_evictions = 0;
    uint64_t total_ram_to_ssd_offloads = 0;
    uint64_t total_ssd_hits = 0;
    uint64_t total_ssd_to_vram_promotions = 0;
    uint64_t total_ssd_dspark_hits = 0;
    uint64_t total_ssd_evictions = 0;
    uint64_t total_ssd_bytes_written = 0;
    uint64_t total_ssd_bytes_read = 0;
};

// Deterministic chained 64-bit hash over 16-token blocks.
uint64_t hash_token_block(uint64_t parent_hash, const int32_t* tokens_16);

// Dynamic Host RAM Prompt Cache budget (default: 25% of total physical system RAM,
// safely clamped against currently available RAM so it never starves the OS).
struct AutoRamCacheBudget {
    uint64_t total_phys_bytes = 0;
    uint64_t avail_phys_bytes = 0;
    size_t budget_bytes = 0;
    bool auto_sized = true;
    bool clamped_by_avail = false;
};

AutoRamCacheBudget compute_auto_ram_cache_budget(bool has_explicit_mib,
                                                 size_t explicit_ram_cache_mib,
                                                 double fraction_of_total_ram = 0.25);

namespace detail {

// Adds to `out_packs` the SSD pack id of each hash in `start_hashes` and of each of its ancestors.
// `lookup(hash, parent_hash, pack_id)` returns false when the hash has no node; pack id 0 means "not on SSD".
// A walk stops at a hash that an earlier walk of the same call already passed: that walk went on to its end
// (the root or a hash with no node), so the pack ids above it are in `out_packs` already. Each node is thus
// read one time per call. Without this stop, a start set that is a full parent chain of depth d (the usual
// case) costs d * (d + 1) / 2 lookups.
// The inserts into `out_packs` are the same and in the same order as with full walks.
template <class LookupFn>
void collect_chain_pack_ids(const std::unordered_set<uint64_t>& start_hashes,
                            LookupFn&& lookup,
                            std::unordered_set<uint64_t>& out_packs) {
    std::unordered_set<uint64_t> walked;
    walked.reserve(start_hashes.size());
    for (uint64_t start_h : start_hashes) {
        uint64_t cur = start_h;
        while (cur != 0) {
            if (!walked.insert(cur).second) break;
            uint64_t parent_hash = 0;
            uint64_t pack_id = 0;
            if (!lookup(cur, parent_hash, pack_id)) break;
            if (pack_id != 0) out_packs.insert(pack_id);
            cur = parent_hash;
        }
    }
}

}  // namespace detail

class PrefixCache {
public:
    PrefixCache(DynamicKvPool& pool, size_t ram_budget_bytes);
    ~PrefixCache();

    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    // Attach Tier-2 NVMe SSD store and hydrate any persisted prefix nodes & checkpoints
    // from previous runs. Returns number of prefix block nodes restored from SSD.
    size_t attach_ssd_store(std::shared_ptr<SsdCacheStore> store, bool write_through = true);
    bool has_ssd_store() const;
    void flush_ssd();
    void reconcile_ssd_evictions();
    void collect_prefix_ssd_protection(const std::vector<int32_t>& tokens,
                                       std::unordered_set<uint64_t>& out_packs,
                                       uint64_t& out_ckpt_hash) const;

    // Match longest cached prefix (multiple of 16 tokens) with a valid HybridCheckpoint.
    // Promotes any RAM-parked or SSD-offloaded global KV blocks into VRAM, retains VRAM refcounts
    // into `seq`, and restores SWA-1024 + ShortConv FP32 state into `seq.local_slot_id`.
    PrefixAcquireResult acquire_prefix(const std::vector<int32_t>& tokens, SequenceKvState& seq);

    // Record complete 16-token blocks from `seq` into the prefix tree and save a HybridCheckpoint
    // at the terminal full block (e.g. System Prompt boundary or end of turn).
    // When SSD store is attached with write_through, persists unpersisted blocks & checkpoint to SSD.
    // Returns number of tokens covered by the stored checkpoint (multiple of 16).
    int insert_checkpoint(const std::vector<int32_t>& tokens, SequenceKvState& seq);

    // Ensure `seq` has enough global KV blocks for `target_tokens`, automatically parking
    // idle cached VRAM prefixes into pinned Host RAM (and offloading RAM -> SSD) if VRAM is full.
    bool ensure_seq_capacity(SequenceKvState& seq, int target_tokens);

    // Explicitly park an idle prefix's unreferenced VRAM blocks into pinned host RAM.
    size_t park_prefix_to_ram(const std::vector<int32_t>& tokens);

    // Evict up to `target_blocks` oldest unreferenced blocks to pinned host RAM (LRU).
    // When `vram_tier_only` is true, evicts ONLY Tier-0 VRAM blocks (never Tier-1 mapped Host blocks).
    // Blocks in `protected_hashes` are never evicted.
    size_t evict_vram_to_ram(size_t target_blocks,
                             const std::unordered_set<uint64_t>* protected_hashes = nullptr,
                             bool vram_tier_only = false);

    // Free at least `needed_bytes` of Host RAM budget (offloading to SSD if attached, else dropping LRU leaves).
    size_t evict_ram_lru(size_t needed_bytes, const std::unordered_set<uint64_t>* protected_hashes = nullptr);

    PrefixCacheStats stats() const;

private:
    struct CachedNode {
        uint64_t hash = 0;
        uint64_t parent_hash = 0;
        int block_index = 0;
        int32_t tokens[kKvBlockTokens] = {};

        BlockLocation loc = BlockLocation::VRAM;
        BlockId vram_block_id = kInvalidBlock;
        void* ram_block_ptr = nullptr;

        uint64_t ssd_pack_id = 0;
        uint32_t ssd_slot_index = 0;

        bool has_checkpoint = false;
        bool ckpt_in_ram = false;
        bool ckpt_on_ssd = false;
        HybridCheckpoint ckpt;

        uint64_t last_access_tick = 0;
        std::unordered_set<uint64_t> children;
    };

    void update_node_index_sets_locked(const CachedNode& node);
    void bind_node_pack_locked(CachedNode& node, uint64_t pack_id, uint32_t slot_index);
    void unbind_node_pack_locked(CachedNode& node);
    void free_node_checkpoint_ram_locked(CachedNode& node, bool clear_ssd_flag);
    void free_node_storage_locked(CachedNode& node);
    void prune_node_subtree_locked(uint64_t root_hash);
    void reconcile_ssd_evictions_locked();
    void collect_protected_pack_ids_locked(const std::unordered_set<uint64_t>* protected_hashes,
                                           std::unordered_set<uint64_t>& out_packs) const;
    void restore_checkpoint_to_slot(ActiveLocalSlot* slot,
                                    const void* swa_ram,
                                    const void* conv_ram,
                                    int swa_tail_len,
                                    size_t swa_tail_bytes,
                                    size_t conv_state_bytes) const;

    bool ensure_ram_budget_locked(size_t needed_bytes, const std::unordered_set<uint64_t>* protected_hashes);
    size_t evict_vram_to_ram_locked(size_t target_blocks,
                                    const std::unordered_set<uint64_t>* protected_hashes,
                                    bool vram_tier_only = false);
    size_t evict_ram_lru_locked(size_t needed_bytes, const std::unordered_set<uint64_t>* protected_hashes);

    DynamicKvPool& pool_;
    size_t ram_budget_bytes_ = 0;
    size_t ram_used_bytes_ = 0;
    uint64_t clock_ = 0;

    std::shared_ptr<SsdCacheStore> ssd_store_;
    bool ssd_write_through_ = true;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, CachedNode> nodes_;
    std::unordered_set<uint64_t> vram_node_hashes_;
    std::unordered_set<uint64_t> ram_node_hashes_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> pack_to_nodes_;

    // Counters
    uint64_t total_acquires_ = 0;
    uint64_t total_reused_tokens_ = 0;
    uint64_t total_vram_to_ram_parks_ = 0;
    uint64_t total_ram_to_vram_promotions_ = 0;
    uint64_t total_ram_evictions_ = 0;
    uint64_t total_ram_to_ssd_offloads_ = 0;
    uint64_t total_ssd_hits_ = 0;
    uint64_t total_ssd_to_vram_promotions_ = 0;
};

}  // namespace ink4060
