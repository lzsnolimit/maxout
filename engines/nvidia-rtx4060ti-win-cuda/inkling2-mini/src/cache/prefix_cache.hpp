#pragma once

#include "cache/kv_pool.hpp"
#include "cache/ssd_cache.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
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

// A prefix acquire whose SSD data is read by another thread (PrefixCache::acquire_prefix_async).
// The owner thread is the thread that calls the PrefixCache (the GPU thread in the server). It makes the
// object, moves the read data into the reserved blocks (restore_pump) and completes it (restore_finish).
// The I/O thread only runs restore_read: file reads and checksums into the stage buffers, no backend call.
// The nodes of the prefix stay SSD_OFFLOADED until restore_finish, so a block is not visible to another
// acquire before its checksum is correct and its data is in its block.
struct PrefixRestore {
    // Called by the I/O thread, with no lock held, when a run is ready for restore_pump or the read has ended.
    std::function<void()> notify;

    // --- owner thread only ---
    std::vector<uint64_t> hashes;      // the matched prefix, block 0 .. checkpoint block
    std::vector<BlockId> blocks;       // one block reference per hash, owned by this object until the end
    std::vector<uint8_t> pending;      // 1: the block is reserved for SSD data (its node was SSD_OFFLOADED)
    size_t ram_promoted_blocks = 0;
    int ckpt_pos = 0;
    int ckpt_swa_tail_len = 0;
    size_t ckpt_swa_bytes = 0;
    size_t ckpt_conv_bytes = 0;
    bool need_ckpt_read = false;
    bool cancelled = false;
    std::vector<uint8_t*> stage_bufs;  // all stage buffers (pinned RAM), freed by restore_finish

    // --- written by the owner thread before restore_read starts, then read by the I/O thread ---
    std::shared_ptr<SsdCacheStore> store;
    std::vector<SsdReadBlockReq> ssd_reqs;
    uint64_t ckpt_hash = 0;
    void* ckpt_swa = nullptr;          // pinned RAM for the checkpoint read (need_ckpt_read)
    void* ckpt_conv = nullptr;
    size_t block_bytes = 0;

    // --- shared, guarded by mu ---
    struct Run {
        uint8_t* buf = nullptr;
        std::vector<BlockId> dst;      // block j of the run is at buf + j * block_bytes
    };
    std::mutex mu;
    std::condition_variable cv_free;
    std::vector<uint8_t*> free_bufs;
    std::deque<Run> ready;
    bool stop = false;                 // set by restore_cancel: the I/O thread ends at the next run
    bool io_done = false;
    bool io_ok = false;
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

// Host-side cost switches of the prefix cache. Each one gives the same cache decisions and the same block bytes
// as its "off" value; they change only the host time of the eviction calls. The server reads them from the
// environment (from_env); a test sets them with PrefixCache::set_tuning.
struct PrefixCacheTuning {
    // INK4060_EVICT_INDEX (default on; 0 = off): the eviction order (oldest access tick first, deepest block first)
    // comes from two ordered indexes that are kept up to date, not from a scan and a sort of all cached nodes at
    // each eviction call; the set of protected SSD packs is made only when an SSD write needs it.
    bool lru_index = true;
    // INK4060_EVICT_INDEX=2: each eviction call also makes the order with the scan and the sort and throws
    // std::logic_error when the two orders differ (tests).
    bool lru_index_check = false;
    // INK4060_EVICT_RECYCLE (default 256; 0 = off): pinned RAM buffers of freed block copies are kept (at most
    // this number) and used again for the next parked blocks, in place of one free and one allocation per block.
    size_t block_recycle_max = 256;
    // INK4060_EVICT_BATCH_COPY (default on; 0 = off): the VRAM -> RAM copies of one eviction call are queued and
    // completed with one synchronisation (before any step that reads or frees a RAM copy, and before the return),
    // in place of one synchronisation per block.
    bool batch_copy = true;
    // INK4060_CKPT_ASYNC (default 4; 0 = off): number of 16 MiB stage buffers of the deferred SSD write-through of
    // insert_checkpoint. With a value above 0, insert_checkpoint does not write the block packs and the
    // checkpoint file itself: the owner thread copies the blocks from VRAM into the stage buffers in later
    // persist_pump calls and a writer thread makes the checksums and the files. See PrefixCache::persist_pump.
    size_t persist_stage_bufs = 4;
    // INK4060_CKPT_PUMP_BUFS=<N> (default 1; 0 = no limit): the largest count of stage buffers that one
    // persist_pump(true) call fills (N x 16 MiB of VRAM -> RAM copy in the call). The scheduler uses the limit
    // between decode rounds. persist_pump(false) and a call that completes the pending writes have no limit.
    size_t persist_pump_bufs = 1;
    // INK4060_TURN_FAST bit 1 (on in from_env; off in this struct): the stage buffers of the deferred write stay
    // allocated when no write is pending (persist_stage_bufs x 16 MiB of pinned RAM), in place of one allocation
    // and one free of each buffer for each insert_checkpoint call. Same cache decisions and same files.
    bool persist_stage_keep = false;

    static PrefixCacheTuning from_env();
};

// Host time and work counters of the eviction calls (PrefixCache::host_stats).
struct PrefixCacheHostStats {
    uint64_t evict_calls = 0;            // evict_vram_to_ram_locked calls that had work
    uint64_t evict_ns = 0;               //   their wall time
    uint64_t ram_evict_calls = 0;        // evict_ram_lru_locked calls
    uint64_t ram_evict_ns = 0;           //   their wall time (part of evict_ns when called from an eviction)
    uint64_t insert_calls = 0;           // insert_checkpoint calls that stored a checkpoint
    uint64_t insert_ns = 0;              //   their wall time
    uint64_t insert_ssd_ns = 0;          //   part: SSD write-through (block packs + checkpoint file)
    uint64_t insert_d2h_ns = 0;          //   part: checkpoint copy from the slot (with the buffer allocation)
    uint64_t block_allocs = 0;           // pinned RAM buffers of block size taken from the backend
    uint64_t block_frees = 0;            //   ... given back to the backend
    uint64_t block_recycles = 0;         //   ... taken from the kept buffers
    uint64_t copy_syncs = 0;             // synchronisations of queued VRAM -> RAM copies
    uint64_t lru_scans = 0;              // eviction orders made by scan + sort (index off, or check mode)
    // Deferred SSD write-through (tuning.persist_stage_bufs > 0).
    uint64_t persist_jobs = 0;           // insert_checkpoint calls that deferred their SSD write
    uint64_t persist_done = 0;           //   ... completed (bound to the nodes)
    uint64_t persist_failed = 0;         //   ... completed with a failed pack or checkpoint write
    uint64_t persist_blocks = 0;         // blocks copied to the stage buffers
    uint64_t persist_sync = 0;           // insert_checkpoint calls with write-through that used the direct write
    uint64_t persist_drains = 0;         // deferred writes that a cache call had to complete before its own work
    uint64_t persist_orphan_ckpts = 0;   // checkpoints whose RAM copy was freed while their write was pending
    uint64_t persist_pump_ns = 0;        // owner thread: copies into the stage buffers and completion
    uint64_t persist_wait_ns = 0;        // owner thread: wait for the writer thread inside a drain
    uint64_t persist_stage_allocs = 0;   // stage buffers taken from the backend
    uint64_t persist_stage_keeps = 0;    // times that the stage buffers were kept when the last write ended (not
                                         // counted when the free list was not whole: the buffers are then freed)
    size_t persist_pending = 0;          // deferred writes not complete now
};

namespace detail {

// Eviction order of the cached nodes: oldest access tick first; at an equal tick the deepest block first (so that
// shared roots stay); the hash makes the order total.
struct LruKey {
    uint64_t tick = 0;
    int depth = 0;
    uint64_t hash = 0;
};
struct LruLess {
    bool operator()(const LruKey& a, const LruKey& b) const {
        if (a.tick != b.tick) return a.tick < b.tick;
        if (a.depth != b.depth) return a.depth > b.depth;
        return a.hash < b.hash;
    }
};
using LruSet = std::set<LruKey, LruLess>;

// true: the free list holds each stage buffer exactly one time (in any order). The kept stage buffers of the deferred
// write-through (INK4060_TURN_FAST bit 1) stay only in this state: a lost buffer or a buffer that is two times in
// the list would stay for the life of the cache.
inline bool stage_free_list_whole(std::vector<uint8_t*> stage, std::vector<uint8_t*> free_bufs) {
    if (stage.size() != free_bufs.size()) return false;
    std::sort(stage.begin(), stage.end());
    std::sort(free_bufs.begin(), free_bufs.end());
    return stage == free_bufs;
}

// true: the two candidate sequences are the same keys in the same order (check mode of the eviction index).
inline bool lru_keys_equal(const std::vector<LruKey>& a, const std::vector<LruKey>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].tick != b[i].tick || a[i].depth != b[i].depth || a[i].hash != b[i].hash) return false;
    }
    return true;
}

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

    // The same match as acquire_prefix. When the matched prefix needs no SSD read (or no SSD store is attached)
    // the call is acquire_prefix: it returns nullptr and `out` has the result. Else it returns a PrefixRestore
    // and `out` is empty: `seq` is not changed, the blocks of the prefix that are in VRAM are held, the blocks
    // parked in RAM are moved to VRAM and held, and one block is reserved for each SSD block. The caller then
    //   1. sets `notify` (optional) and runs restore_read on another thread,
    //   2. calls restore_pump on the owner thread until it returns true (it never blocks),
    //   3. calls restore_finish, which gives the result of the acquire. An empty result means that the restore
    //      was cancelled, a read failed or the cache changed in a way that the restore can not use; all blocks
    //      are released then and the caller can call acquire_prefix (the cache state is valid).
    // restore_cancel (owner thread) releases the blocks at once and stops the read; steps 2 and 3 stay necessary.
    // The cache mutex is not held between the calls: other acquires, inserts, evictions and stats() can run.
    static constexpr size_t kRestoreStageBuffers = 4;
    std::unique_ptr<PrefixRestore> acquire_prefix_async(const std::vector<int32_t>& tokens, SequenceKvState& seq,
                                                        PrefixAcquireResult& out);
    static void restore_read(PrefixRestore& r);
    bool restore_pump(PrefixRestore& r);
    void restore_cancel(PrefixRestore& r);
    // Takes `r` (it is null after the call) unless it throws std::logic_error: `seq` is not empty or has no slot,
    // or restore_pump has not returned true.
    PrefixAcquireResult restore_finish(std::unique_ptr<PrefixRestore>&& r, SequenceKvState& seq);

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

    // Host-side switches (default: PrefixCacheTuning::from_env at construction). Not for use beside another
    // thread that calls the cache.
    // Deferred SSD write-through of insert_checkpoint (tuning.persist_stage_bufs > 0).
    // insert_checkpoint then makes all decisions of the direct write at once: it reserves each block pack and the
    // checkpoint in the SSD store (budget eviction, ids, access ticks and byte counters as the direct write gives
    // them), binds the nodes to the reserved packs and marks the checkpoint as stored. Only the files are not
    // written: the call holds one more reference of each block to write and returns. persist_pump (owner
    // thread, never waits for the disk) copies the next blocks into the free stage buffers, gives them to the
    // writer thread and releases the references of a complete write. It returns true while a write is pending.
    // The writer thread makes no backend call, takes no cache mutex and makes no SSD index decision. `notify`
    // is called by the writer thread when persist_pump has new work; set_persist_notify returns only when no
    // call of the callback that it replaces runs (the callback must not call set_persist_notify).
    // An insert while an acquire_prefix_async restore is in work uses the direct write (the restore reads the
    // store on another thread with no cache lock).
    // So the cache state and the SSD index are those of the direct write at each moment. A cache call that needs
    // more than that completes the pending writes first, in the call: an acquire that reads from SSD (the
    // files must exist), an eviction of VRAM blocks when a held block has no other owner (the direct write
    // left such a block idle), flush_ssd, attach_ssd_store, set_tuning and the destructor. persist_drain
    // completes all pending writes now. A write that fails takes its reservation back (the nodes lose the
    // pack, the checkpoint loses its SSD mark), which is the state after a failed direct write.
    bool persist_pump(bool limited = false);
    void persist_drain();
    void set_persist_notify(std::function<void()> notify);

    void set_tuning(const PrefixCacheTuning& t);
    PrefixCacheTuning tuning() const;
    PrefixCacheHostStats host_stats() const;
    // Test aid (no caller in the engine): takes one buffer out of the free list of the stage buffers, the state
    // after a lost buffer. false when the list is empty.
    bool test_drop_free_stage_buffer();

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

        // Entry of this node in vram_lru_ / ram_lru_ (key: lru_tick, block_index, hash).
        bool in_vram_lru = false;
        bool in_ram_lru = false;
        uint64_t lru_tick = 0;
    };

    void update_node_index_sets_locked(CachedNode& node);
    void sync_node_lru_locked(CachedNode& node);
    void drop_node_lru_locked(CachedNode& node);
    void rebuild_lru_locked();
    bool vram_evictable_locked(const CachedNode& n, const std::unordered_set<uint64_t>* protected_hashes,
                               bool vram_tier_only) const;
    std::vector<detail::LruKey> sorted_vram_cands_locked(const std::unordered_set<uint64_t>* protected_hashes,
                                                         bool vram_tier_only) const;
    std::vector<detail::LruKey> sorted_ram_cands_locked(const std::unordered_set<uint64_t>* protected_hashes) const;
    void check_lru_order_locked(const detail::LruSet& index, const std::vector<detail::LruKey>& sorted,
                                const std::unordered_set<uint64_t>* protected_hashes, bool vram,
                                bool vram_tier_only) const;
    void* alloc_block_ram_locked();
    void free_block_ram_locked(void* ptr);

    // One deferred write-through.
    struct PersistJob {
        // --- owner thread, under mu_ ---
        uint64_t term_hash = 0;
        std::vector<BlockId> held;                          // one held reference per block to write, in pack order
        size_t fill_pack = 0;                               // next batch that the owner thread copies
        size_t fill_base = 0;
        void* orphan_swa = nullptr;                         // checkpoint buffers of a node that is gone: freed at the end
        void* orphan_conv = nullptr;
        // --- written before the job is given to the writer thread, then read by it ---
        std::shared_ptr<SsdCacheStore> store;
        std::vector<std::vector<SsdWriteBlockInput>> packs;
        std::vector<SsdCacheStore::SsdPackReservation> pack_resv;
        std::vector<size_t> pack_first;                     // index in `held` of the first block of each pack
        bool want_ckpt = false;
        SsdCacheStore::SsdCkptReservation ckpt_resv;
        const void* swa_ram = nullptr;
        const void* conv_ram = nullptr;
        // --- guarded by persist_mu_ ---
        struct Batch {
            uint8_t* buf = nullptr;
            size_t pack = 0;
            size_t base = 0;
        };
        std::deque<Batch> filled;                           // owner thread -> writer thread
        size_t packs_written = 0;                           // result: the first packs_written packs are complete
        bool ckpt_written = false;
        bool io_done = false;
    };
    void persist_thread_main();
    void persist_notify_owner();
    void persist_thread_start_locked();
    void persist_start_locked(std::shared_ptr<PersistJob> job);
    bool persist_fill_locked(PersistJob& job, size_t& bufs_left);
    void persist_finish_locked(std::shared_ptr<PersistJob> job);
    bool persist_pump_locked(size_t max_bufs);
    void persist_drain_locked();
    void persist_drain_idle_locked();
    int32_t block_owners_locked(BlockId id) const;
    void persist_release_stage_locked(bool force = false);
    void bind_node_pack_locked(CachedNode& node, uint64_t pack_id, uint32_t slot_index);
    void unbind_node_pack_locked(CachedNode& node);
    void free_node_checkpoint_ram_locked(CachedNode& node, bool clear_ssd_flag);
    void free_node_storage_locked(CachedNode& node);
    void prune_node_subtree_locked(uint64_t root_hash);
    void reconcile_ssd_evictions_locked();
    void collect_protected_pack_ids_locked(const std::unordered_set<uint64_t>* protected_hashes,
                                           std::unordered_set<uint64_t>& out_packs) const;
    PrefixAcquireResult acquire_prefix_impl(const std::vector<int32_t>& tokens, SequenceKvState& seq,
                                            std::unique_ptr<PrefixRestore>* out_restore);
    std::unique_ptr<PrefixRestore> begin_restore_locked(const std::vector<uint64_t>& matched_hashes,
                                                        size_t reuse_blocks,
                                                        const std::vector<BlockId>& assigned_bid,
                                                        std::vector<SsdReadBlockReq>&& ssd_reqs);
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

    PrefixCacheTuning tuning_;
    detail::LruSet vram_lru_;            // the nodes of vram_node_hashes_ in eviction order (tuning_.lru_index)
    detail::LruSet ram_lru_;             // the nodes of ram_node_hashes_ in eviction order
    std::vector<void*> ram_block_free_;  // kept pinned buffers of block size (tuning_.block_recycle_max)

    // Deferred write-through. persist_jobs_ / persist_terms_ / persist_stage_ are owner-thread state under mu_. The writer thread reads persist_queue_ and the shared part of each job
    // under persist_mu_ (lock order: mu_ before persist_mu_; the writer thread never takes mu_).
    std::deque<std::shared_ptr<PersistJob>> persist_jobs_;
    std::unordered_map<uint64_t, PersistJob*> persist_terms_;
    std::unordered_map<BlockId, uint32_t> persist_held_;    // references that the pending jobs hold, per block
    bool persist_drain_wanted_ = false;
    bool persist_keep_stage_ = false;
    size_t restores_active_ = 0;                            // acquire_prefix_async results not yet finished
    std::vector<uint8_t*> persist_stage_;                   // all stage buffers (pinned RAM)
    std::mutex persist_mu_;
    std::condition_variable persist_cv_writer_;             // a job or a filled batch for the writer thread
    std::condition_variable persist_cv_owner_;              // a free buffer or a finished job for a drain
    std::deque<std::shared_ptr<PersistJob>> persist_queue_;
    std::vector<uint8_t*> persist_free_bufs_;
    bool persist_stop_ = false;
    std::thread persist_thread_;
    std::mutex persist_notify_mu_;                          // guards persist_notify_ and each call of it
    std::function<void()> persist_notify_;
    mutable PrefixCacheHostStats host_;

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
