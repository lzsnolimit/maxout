#pragma once

#include "cache/kv_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ink4060 {

// Platform-aware default SSD prompt cache directory (no hardcoded user paths).
// On Windows: uses ".\\kv_cache".
// On POSIX: returns empty string (opt-in via --ssd-cache-dir).
std::string default_ssd_cache_dir();

struct SsdNamespaceKey {
    uint64_t fp_lo = 0;
    uint64_t fp_hi = 0;

    bool valid() const { return fp_lo != 0 || fp_hi != 0; }
    bool operator==(const SsdNamespaceKey& o) const { return fp_lo == o.fp_lo && fp_hi == o.fp_hi; }
    bool operator!=(const SsdNamespaceKey& o) const { return !(*this == o); }
    std::string hex() const;
};

// Bind SSD cache namespace to:
//   - 128-bit model file fingerprint (header + embedded config.json + tensor table + payload samples)
//   - exact KvLayout geometry and quantization (k4v4 vs k8v4, visits, heads, sliding window, conv bytes)
SsdNamespaceKey compute_ssd_namespace_key(uint64_t model_fp_lo,
                                          uint64_t model_fp_hi,
                                          const KvLayout& layout);

struct SsdBlockMeta {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    int32_t block_index = 0;
    int32_t tokens[kKvBlockTokens] = {};
    uint64_t pack_id = 0;
    uint32_t slot_index = 0;
    uint64_t payload_checksum = 0;
    uint64_t last_access_tick = 0;
};

struct SsdCkptMeta {
    uint64_t node_hash = 0;
    int32_t pos = 0;
    int32_t swa_tail_len = 0;
    size_t swa_tail_bytes = 0;
    size_t conv_state_bytes = 0;
    uint64_t last_access_tick = 0;
};

struct SsdDsparkMeta {
    uint64_t prefix_hash = 0;
    int32_t ctx_start = 0;
    int32_t ctx_len = 0;
    size_t global_data_bytes = 0;
    size_t local_ring_bytes = 0;
    size_t f_rnn_bytes = 0;
    uint64_t last_access_tick = 0;
};

struct SsdWriteBlockInput {
    uint64_t hash = 0;
    uint64_t parent_hash = 0;
    int32_t block_index = 0;
    int32_t tokens[kKvBlockTokens] = {};
    BlockId vram_block_id = kInvalidBlock;  // used when ram_ptr == nullptr
    const void* ram_ptr = nullptr;          // used when non-null (RAM -> SSD offload)
};

struct SsdReadBlockReq {
    uint64_t hash = 0;
    uint64_t pack_id = 0;
    uint32_t slot_index = 0;
    BlockId dst_block_id = kInvalidBlock;
};

struct SsdStoreStats {
    bool enabled = false;
    std::string cache_dir;
    std::string namespace_hex;
    uint64_t drive_free_bytes = 0;
    uint64_t drive_total_bytes = 0;
    uint64_t requested_budget_bytes = 0;
    uint64_t budget_bytes = 0;              // effective budget after drive free-space guard
    uint64_t used_bytes = 0;                // total across ALL namespaces in cache_dir
    uint64_t namespace_used_bytes = 0;      // bytes in current namespace
    size_t stored_packs = 0;
    size_t stored_blocks = 0;               // unique blocks in current namespace
    size_t stored_checkpoints = 0;          // Target HybridCheckpoints in current namespace
    size_t stored_dspark_checkpoints = 0;   // DSpark checkpoints in current namespace
    uint64_t total_evictions = 0;
    uint64_t total_bytes_written = 0;
    uint64_t total_bytes_read = 0;
    uint64_t total_dspark_hits = 0;
};

// Crash-safe, content-addressed, pack-streaming Tier-2 NVMe SSD store shared by
// Target PrefixCache (16-token Global KV packs + HybridCheckpoints) and DSparkPrefixCache.
class SsdCacheStore {
public:
    static constexpr size_t kMaxPackPayloadBytes = 256ULL * 1024ULL * 1024ULL;  // 256 MiB/pack
    static constexpr size_t kStageBufferBytes = 16ULL * 1024ULL * 1024ULL;      // 16 MiB bounded staging

    SsdCacheStore() = default;
    ~SsdCacheStore() = default;

    SsdCacheStore(const SsdCacheStore&) = delete;
    SsdCacheStore& operator=(const SsdCacheStore&) = delete;

    // Open or initialize `cache_dir` with `budget_bytes` (e.g. 200 GiB) for `ns_key` + `layout`.
    // Cleans stale .tmp / corrupt files, indexes existing valid packs & checkpoints for cross-restart
    // persistence, and enforces `budget_bytes` via global LRU eviction.
    bool open(const std::string& cache_dir,
              uint64_t budget_bytes,
              const SsdNamespaceKey& ns_key,
              const KvLayout& layout,
              std::string* err = nullptr);

    void flush();

    bool is_open() const { return open_; }
    const SsdNamespaceKey& namespace_key() const { return ns_key_; }
    const KvLayout& layout() const { return layout_; }
    SsdStoreStats stats() const;

    // Startup hydration helpers for PrefixCache
    std::vector<SsdBlockMeta> list_blocks() const;
    std::vector<SsdCkptMeta> list_checkpoints() const;

    // Drain IDs of current-namespace packs/checkpoints evicted by disk budget enforcement
    // (including evictions triggered by DSpark writes) so PrefixCache stays 100% consistent.
    void drain_evictions(std::vector<uint64_t>& out_packs, std::vector<uint64_t>& out_ckpts);

    // Target PrefixCache Global KV pack write & coalesced sequential read
    bool write_block_pack(DynamicKvPool& pool,
                          const std::vector<SsdWriteBlockInput>& inputs,
                          const std::unordered_set<uint64_t>* protected_pack_ids,
                          uint64_t& out_pack_id,
                          uint64_t* out_bytes_written = nullptr);

    // The same pack write with no pool and no backend call, so that a thread other than the GPU thread can run it.
    // The payload is taken in batches of at most stage_buffer_bytes() / global_block_bytes() blocks, in order:
    //   data = next_batch(base, count)   the blocks inputs[base .. base + count) one after the other
    //                                    (count * global_block_bytes() bytes); nullptr stops the write
    //                                    (returns false, no pack). The buffer is read before the next call.
    // write_block_pack is this function with a batch source that copies from the pool into its own buffer; the
    // file bytes of the two are the same for the same block data. `vram_block_id` and `ram_ptr` of the inputs
    // are not read here.
    using PackBatchFn = std::function<const uint8_t*(size_t base, size_t count)>;
    bool write_block_pack_staged(const std::vector<SsdWriteBlockInput>& inputs,
                                 const std::unordered_set<uint64_t>* protected_pack_ids,
                                 uint64_t& out_pack_id,
                                 const PackBatchFn& next_batch,
                                 uint64_t* out_bytes_written = nullptr);

    // A pack write in two steps, for a file write that runs later on another thread.
    //   reserve_block_pack          all index steps of write_block_pack_staged, in its order: budget eviction,
    //                               pack id, entry, access tick, byte counters. The store then has the state that
    //                               the complete write gives; only the file is not there yet.
    //   write_reserved_block_pack   the file (any thread, no index decision). false: the write failed.
    //   cancel_reserved_block_pack  after a failed write: the entry goes away.
    // A reserved pack must not be read before write_reserved_block_pack has returned true.
    struct SsdPackReservation {
        uint64_t pack_id = 0;
        uint64_t entry_id = 0;
        std::string path;
        int64_t reserved_at = 0;  // file clock ticks; the file gets this time: open() orders the files by it
    };
    bool reserve_block_pack(const std::vector<SsdWriteBlockInput>& inputs,
                            const std::unordered_set<uint64_t>* protected_pack_ids,
                            SsdPackReservation& out);
    bool write_reserved_block_pack(const SsdPackReservation& r,
                                   const std::vector<SsdWriteBlockInput>& inputs,
                                   const PackBatchFn& next_batch);
    void cancel_reserved_block_pack(const SsdPackReservation& r);

    bool read_blocks_to_pool(DynamicKvPool& pool,
                             const std::vector<SsdReadBlockReq>& reqs,
                             uint64_t* out_bytes_read = nullptr);

    // The same read as read_blocks_to_pool, but with no pool and no backend call, so that a thread other than
    // the GPU thread can run it. The blocks are read in runs of at most stage_buffer_bytes(). For each run:
    //   stage = begin_run()          a buffer of stage_buffer_bytes(); nullptr stops the read (returns false)
    //   read + checksum of each block of the run in `stage`
    //   end_run(stage, run_reqs, n)  block j of the run is at stage + j * global_block_bytes(); the callee owns
    //                                `stage` from this call on
    // end_run is called only for runs in which each block has the stored checksum. The packs of `reqs` are not
    // evicted by a write of another thread while this call runs.
    using StageBeginFn = std::function<uint8_t*()>;
    using StageEndFn = std::function<void(uint8_t* stage, const SsdReadBlockReq* run_reqs, size_t n)>;
    bool read_blocks_staged(const std::vector<SsdReadBlockReq>& reqs,
                            const StageBeginFn& begin_run,
                            const StageEndFn& end_run,
                            uint64_t* out_bytes_read = nullptr);
    size_t stage_buffer_bytes() const;

    // Target PrefixCache HybridCheckpoint write & read
    bool write_hybrid_checkpoint(uint64_t node_hash,
                                 int32_t pos,
                                 int32_t swa_tail_len,
                                 const void* swa_tail_ram,
                                 size_t swa_tail_bytes,
                                 const void* conv_state_ram,
                                 size_t conv_state_bytes,
                                 const std::unordered_set<uint64_t>* protected_pack_ids,
                                 uint64_t* out_bytes_written = nullptr);

    // write_hybrid_checkpoint in two steps, as the pack write above. kAlreadyStored: the same checkpoint is on
    // SSD (write_hybrid_checkpoint returns true without a write in this case); there is nothing to write.
    struct SsdCkptReservation {
        uint64_t node_hash = 0;
        uint64_t entry_id = 0;
        std::string path;
        int32_t pos = 0;
        int32_t swa_tail_len = 0;
        size_t swa_tail_bytes = 0;
        size_t conv_state_bytes = 0;
        int64_t reserved_at = 0;
    };
    enum class ReserveResult { kFailed, kAlreadyStored, kReserved };
    ReserveResult reserve_hybrid_checkpoint(uint64_t node_hash,
                                            int32_t pos,
                                            int32_t swa_tail_len,
                                            size_t swa_tail_bytes,
                                            size_t conv_state_bytes,
                                            const std::unordered_set<uint64_t>* protected_pack_ids,
                                            SsdCkptReservation& out);
    bool write_reserved_hybrid_checkpoint(const SsdCkptReservation& r,
                                          const void* swa_tail_ram,
                                          const void* conv_state_ram);
    void cancel_reserved_hybrid_checkpoint(const SsdCkptReservation& r);

    bool read_hybrid_checkpoint(uint64_t node_hash,
                                int32_t expected_pos,
                                void* dst_swa_ram,
                                size_t expected_swa_bytes,
                                void* dst_conv_ram,
                                size_t expected_conv_bytes,
                                uint64_t* out_bytes_read = nullptr);

    bool has_hybrid_checkpoint(uint64_t node_hash) const;

    // DSparkPrefixCache checkpoint write & read
    bool write_dspark_checkpoint(uint64_t prefix_hash,
                                 int32_t ctx_start,
                                 int32_t ctx_len,
                                 int32_t hidden_size,
                                 size_t global_block_bytes,
                                 const uint16_t* f_rnn_bf16,
                                 size_t f_rnn_count,
                                 const void* local_rings,
                                 size_t local_ring_bytes,
                                 const void* global_blocks_data,
                                 size_t global_data_bytes,
                                 uint64_t* out_bytes_written = nullptr,
                                 const std::unordered_set<uint64_t>* protected_pack_ids = nullptr,
                                 uint64_t protected_ckpt_hash = 0);

    bool read_dspark_checkpoint(uint64_t prefix_hash,
                                int32_t expected_ctx_len,
                                int32_t expected_hidden_size,
                                size_t expected_global_block_bytes,
                                size_t expected_local_ring_bytes,
                                int32_t& out_ctx_start,
                                int32_t& out_ctx_len,
                                std::vector<uint16_t>& out_f_rnn_bf16,
                                std::vector<uint8_t>& out_local_rings,
                                std::vector<uint8_t>& out_global_blocks_data,
                                uint64_t* out_bytes_read = nullptr);

    bool has_dspark_checkpoint(uint64_t prefix_hash) const;

private:
    enum class EntryKind : uint8_t {
        FOREIGN = 0,
        PACK = 1,
        CKPT = 2,
        DSPARK = 3,
    };

    struct DiskEntry {
        uint64_t entry_id = 0;  // internal unique ID in lru_entries_
        EntryKind kind = EntryKind::FOREIGN;
        uint64_t key = 0;       // pack_id for PACK, hash for CKPT/DSPARK
        std::string path;
        uint64_t file_bytes = 0;
        uint64_t last_access_tick = 0;
        int32_t max_block_index = 0;  // deepest block in pack (for deepest-first tie-break)
    };

    struct PackIndex {
        uint64_t pack_id = 0;
        uint64_t entry_id = 0;
        std::string path;
        uint64_t payload_offset = 0;
        uint64_t file_bytes = 0;
        uint64_t last_access_tick = 0;
        std::vector<SsdBlockMeta> blocks;
    };

    struct CkptIndex {
        SsdCkptMeta meta{};
        uint64_t entry_id = 0;
        std::string path;
        uint64_t payload_offset = 0;
        uint64_t file_bytes = 0;
        uint64_t payload_checksum = 0;
    };

    struct DsparkIndex {
        SsdDsparkMeta meta{};
        uint64_t entry_id = 0;
        std::string path;
        uint64_t payload_offset = 0;
        uint64_t file_bytes = 0;
        uint64_t payload_checksum = 0;
        int32_t hidden_size = 0;
        uint64_t global_block_bytes = 0;
    };

    bool evict_for_space_locked(uint64_t needed_bytes,
                                const std::unordered_set<uint64_t>* protected_pack_ids,
                                uint64_t protected_ckpt_hash = 0,
                                uint64_t protected_dspark_hash = 0);
    void remove_disk_entry_locked(uint64_t entry_id, bool count_eviction);
    void remove_pack_locked(uint64_t pack_id, bool count_eviction);
    void remove_ckpt_locked(uint64_t node_hash, bool count_eviction);
    void remove_dspark_locked(uint64_t prefix_hash, bool count_eviction);

    uint64_t alloc_pack_id_locked();

    // Parts of the pack and checkpoint writes that the direct and the reserved forms share (ssd_cache.cpp).
    bool write_pack_file(const std::string& dst_path,
                         uint64_t pack_id,
                         const std::vector<SsdWriteBlockInput>& inputs,
                         const PackBatchFn& next_batch,
                         std::vector<uint64_t>& checksums);
    uint64_t pack_payload_offset(uint32_t num_blks) const;
    uint64_t pack_file_bytes(uint32_t num_blks) const;
    uint64_t commit_pack_locked(uint64_t pack_id,
                                const std::string& dst_path,
                                const std::vector<SsdWriteBlockInput>& inputs,
                                const std::vector<uint64_t>* checksums,
                                const std::unordered_set<uint64_t>* protected_pack_ids);
    bool write_ckpt_file(const std::string& dst_path,
                         uint64_t node_hash,
                         int32_t pos,
                         int32_t swa_tail_len,
                         const void* swa_tail_ram,
                         size_t swa_tail_bytes,
                         const void* conv_state_ram,
                         size_t conv_state_bytes,
                         uint64_t& out_checksum,
                         std::string* out_tmp_path = nullptr);
    int begin_ckpt_locked(uint64_t node_hash,
                          int32_t pos,
                          size_t swa_tail_bytes,
                          size_t conv_state_bytes,
                          const std::unordered_set<uint64_t>* protected_pack_ids,
                          std::string& dst_path);
    uint64_t commit_ckpt_locked(uint64_t node_hash,
                                int32_t pos,
                                int32_t swa_tail_len,
                                size_t swa_tail_bytes,
                                size_t conv_state_bytes,
                                const std::string& dst_path,
                                uint64_t checksum,
                                const std::unordered_set<uint64_t>* protected_pack_ids,
                                bool remove_file_on_fail);

    std::string pack_path_locked(uint64_t pack_id) const;
    std::string ckpt_path_locked(uint64_t node_hash) const;
    std::string dspark_path_locked(uint64_t prefix_hash) const;

    bool open_ = false;
    std::string cache_dir_;
    std::string ns_dir_;
    SsdNamespaceKey ns_key_{};
    KvLayout layout_{};

    uint64_t drive_free_bytes_ = 0;
    uint64_t drive_total_bytes_ = 0;
    uint64_t requested_budget_bytes_ = 0;
    uint64_t budget_bytes_ = 0;

    mutable std::mutex mu_;
    uint64_t used_bytes_ = 0;
    uint64_t namespace_used_bytes_ = 0;
    uint64_t tick_ = 0;
    uint32_t pack_nonce_ = 1;
    uint32_t next_pack_seq_ = 1;
    uint64_t next_entry_id_ = 1;

    std::unordered_map<uint64_t, DiskEntry> disk_entries_;
    std::unordered_map<uint64_t, PackIndex> packs_;
    std::unordered_map<uint64_t, CkptIndex> ckpts_;
    std::unordered_map<uint64_t, DsparkIndex> dsparks_;

    std::vector<uint64_t> evicted_packs_queue_;
    std::vector<uint64_t> evicted_ckpts_queue_;

    // Disk entries (entry_id -> readers) that a read uses outside mu_. evict_for_space_locked skips them: a write
    // on another thread must not remove a file while it is read.
    std::unordered_map<uint64_t, uint32_t> reading_entries_;
    void pin_entry_locked(uint64_t entry_id);
    void unpin_entry_locked(uint64_t entry_id);

    // Common read loop of read_blocks_to_pool and read_blocks_staged (defined in ssd_cache.cpp).
    //   begin_run() -> stage buffer or nullptr (stop)
    //   on_block(block_ptr, req) for each block of the run, directly after its checksum was found correct
    //   end_run(stage, run_reqs, n, run_ok) at the end of each run that was read
    template <class BeginFn, class BlockFn, class EndFn>
    bool read_block_runs(const std::vector<SsdReadBlockReq>& reqs, BeginFn&& begin_run, BlockFn&& on_block,
                         EndFn&& end_run, uint64_t* out_bytes_read);

    uint64_t total_evictions_ = 0;
    uint64_t total_bytes_written_ = 0;
    uint64_t total_bytes_read_ = 0;
    uint64_t total_dspark_hits_ = 0;
};

}  // namespace ink4060
