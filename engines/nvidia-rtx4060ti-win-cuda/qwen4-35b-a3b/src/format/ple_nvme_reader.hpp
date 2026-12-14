#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace qwen4 {

// =============================================================================
// PleNvmeReader: Direct Unbuffered Async NVMe Reader for EXL3 NG8 PLE Table
// =============================================================================
// Reads 130-byte packed NG8 trellis rows directly from `ngram_embedding.safetensors`
// (19.37 GiB, 160,003,584 rows across 128 shards) using Windows:
//   CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) + IOCP
// Guarantees:
//   - 0 MiB VRAM footprint for the 20.48B N-gram table
//   - 0 MiB OS RAM page-cache bloat (completely bypasses Windows Standby List)
//   - Parallel QD=16..64 reads (~0.26 ms p50 for decode 1-way, hidden behind Layer 0+1)
class PleNvmeReader {
public:
    static constexpr int kNumHeads = 16;
    static constexpr int kRowDim = 128;
    static constexpr int kPackedWordsPerRow = 65;   // 1 fp16 scale + 64 uint16 trellis words (K=8)
    static constexpr int kPackedRowBytes = 130;     // 65 * 2 bytes
    static constexpr size_t kSectorBytes = 4096;

    PleNvmeReader();
    ~PleNvmeReader();

    PleNvmeReader(const PleNvmeReader&) = delete;
    PleNvmeReader& operator=(const PleNvmeReader&) = delete;

    // Parse safetensors header, load small metadata (head_bias/offsets/sizes/multipliers),
    // immediately close buffered handle, and open unbuffered overlapped NVMe handle.
    bool open(const std::string& ngram_safetensors_path, int64_t eos_token_id, std::string* err = nullptr);
    void close();

    bool is_open() const { return opened_; }

    // Metadata for GPU NG8 dequantization kernel (head_bias: [16, 128] FP16).
    const std::vector<uint16_t>& head_bias_f16() const { return head_bias_f16_; }
    const std::vector<int64_t>& head_offsets() const { return head_offsets_; }
    const std::vector<int64_t>& head_vocab_sizes() const { return head_vocab_sizes_; }
    const std::vector<int64_t>& layer_multipliers() const { return layer_multipliers_; }
    int64_t total_rows() const { return total_rows_; }
    int64_t shard_rows() const { return shard_rows_; }

    // Compute exact Qwen4 N-gram global row IDs for `out_len` tokens given
    // `token_history` of length `2 + out_len` (prefix of 2 carried tokens, eos-padded).
    // Output `out_row_ids` has `out_len * 16` row indices; `out_head_ids` has `out_len * 16` head IDs.
    void compute_ngram_ids(
        const int32_t* token_history,
        int history_len,
        int out_len,
        std::vector<int64_t>& out_row_ids,
        std::vector<uint8_t>& out_head_ids
    ) const;

    // Deduplicate `row_ids` and perform parallel unbuffered NVMe gather of unique rows.
    // `out_packed_rows` receives `num_unique * 65` uint16_t words (ready for H2D + GPU NG8 decode).
    // `out_unique_heads` receives `num_unique` head IDs (0..15).
    // `out_inverse` maps each of the `row_ids.size()` slots into `[0, num_unique)`.
    bool gather_unique_rows(
        const std::vector<int64_t>& row_ids,
        const std::vector<uint8_t>& head_ids,
        std::vector<uint16_t>& out_packed_rows,
        std::vector<uint8_t>& out_unique_heads,
        std::vector<int32_t>& out_inverse,
        int max_queue_depth = 64,
        std::string* err = nullptr
    );

    // Split form of gather_unique_rows for the decode rounds. begin_gather() removes duplicates, takes the cache hits,
    // starts the SSD reads of the misses and returns at once; finish_gather() waits for the reads and gives the same
    // outputs as gather_unique_rows. The caller can thus start the read of a draft token while the GPU still makes the
    // next draft tokens, and the reads of several open gathers run on the SSD at the same time. All calls come from
    // one thread. Returns a ticket >= 0, or -1 on an error or when no ticket is free (the callers keep fewer
    // than kNumAsyncGathers gathers open).
    static constexpr int kNumAsyncGathers = 16;
    int begin_gather(
        const std::vector<int64_t>& row_ids,
        const std::vector<uint8_t>& head_ids,
        std::string* err = nullptr
    );
    bool finish_gather(
        int ticket,
        std::vector<uint16_t>& out_packed_rows,
        std::vector<uint8_t>& out_unique_heads,
        std::vector<int32_t>& out_inverse,
        std::string* err = nullptr
    );

    // Waits for the reads of an open gather and drops its result (error paths of the caller).
    void cancel_gather(int ticket);

    // Statistics for HLO node profiling.
    struct Stats {
        uint64_t total_batches = 0;
        uint64_t total_unique_rows = 0;
        uint64_t total_nvme_reads = 0;
        uint64_t total_cache_hits = 0;
        double total_io_ms = 0.0;
    };
    Stats stats() const { std::lock_guard<std::mutex> lk(gather_mu_); return stats_; }
    void reset_stats() { std::lock_guard<std::mutex> lk(gather_mu_); stats_ = Stats{}; }
    size_t ram_cache_bytes() const { return hot_cache_.size() * sizeof(HotPleEntry); }
    void clear_ram_cache();

private:
    struct ShardSpan {
        uint64_t file_offset = 0;
        int64_t rows = 0;
    };

    uint64_t row_file_offset(int64_t global_row_id) const;

    bool opened_ = false;
    int64_t eos_token_id_ = 248044;
    int64_t total_rows_ = 0;
    int64_t shard_rows_ = 0;

    std::vector<uint16_t> head_bias_f16_;      // [16 * 128]
    std::vector<int64_t> head_offsets_;        // [16]
    std::vector<int64_t> head_vocab_sizes_;    // [16]
    std::vector<int64_t> layer_multipliers_;   // [3]
    std::vector<ShardSpan> shards_;            // [128]

    static constexpr int kNumIoWorkers = 8;
    static constexpr int kSlotsPerWorker = 64;

    // Platform handles (opaque pointers to avoid pulling <windows.h> into headers)
    void* win_file_handles_[kNumIoWorkers] = {};
    void* win_iocp_handles_[kNumIoWorkers] = {};
    int posix_fd_ = -1;

    // Reusable 4KB-aligned bounce buffers (8 workers x 32 slots x 8192 bytes = 2 MiB host RAM, 0 VRAM)
    void* aligned_bufs_[kNumIoWorkers] = {};
    size_t aligned_buf_bytes_ = 0;

    // Direct-mapped bounded-RAM hot PLE cache (0 VRAM, configurable via QWEN4_PLE_RAM_MIB, default 544 MiB).
    struct HotPleEntry {
        int32_t row_id = -1;
        uint16_t words[kPackedWordsPerRow];
    };
    std::vector<HotPleEntry> hot_cache_;
    size_t hot_cache_mask_ = 0;

    // Open gathers of begin_gather(): each has its own file handle, completion port and bounce buffer, so that
    // its completions cannot mix with the ones of gather_unique_rows or of another open gather.
    struct AsyncGather;
    std::unique_ptr<AsyncGather[]> async_;
    void* async_file_handles_[kNumAsyncGathers] = {};
    void* async_iocp_handles_[kNumAsyncGathers] = {};
    void* async_bufs_[kNumAsyncGathers] = {};
    bool drain_async(AsyncGather& g, int slot_idx, bool wait_all, std::string* err);

    // Persistent background I/O worker pool (zero per-call thread creation overhead!)
    struct WorkerPool;
    std::unique_ptr<WorkerPool> pool_;

    Stats stats_;
    // The hot cache and the statistics are shared by all gathers. gather_unique_rows holds this mutex for the whole
    // call; begin_gather and finish_gather hold it while they run (not between the two calls). A prefill lookahead
    // gather on another thread and a decode gather then never touch the cache at the same time.
    mutable std::mutex gather_mu_;
};

}  // namespace qwen4
