#include "format/ple_nvme_reader.hpp"
#include "core/json_lite.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace qwen4 {

namespace {

inline int64_t py_mod(int64_t a, int64_t m) {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}

void* alloc_aligned_4k(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, PleNvmeReader::kSectorBytes);
#else
    void* p = nullptr;
    if (posix_memalign(&p, PleNvmeReader::kSectorBytes, bytes) != 0) return nullptr;
    return p;
#endif
}

void free_aligned_4k(void* p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

}  // namespace

struct PleNvmeReader::WorkerPool {
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    std::function<void(int)> task_fn;
    int active_workers = 0;
    int remaining = 0;
    uint64_t generation = 0;
    bool stop = false;

    explicit WorkerPool(int num_bg) {
        threads.reserve(static_cast<size_t>(num_bg));
        for (int w = 0; w < num_bg; ++w) {
            threads.emplace_back([this, w]() {
                uint64_t my_gen = 0;
                while (true) {
                    std::function<void(int)> fn;
                    bool run_me = false;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_start.wait(lk, [&]() { return stop || generation != my_gen; });
                        if (stop) return;
                        my_gen = generation;
                        if (w < active_workers - 1) {
                            fn = task_fn;
                            run_me = true;
                        }
                    }
                    if (run_me && fn) {
                        fn(w);
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--remaining == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_start.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    void run(int n_workers, const std::function<void(int)>& fn) {
        if (n_workers <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            task_fn = fn;
            active_workers = n_workers;
            remaining = n_workers - 1;
            ++generation;
        }
        cv_start.notify_all();
        fn(n_workers - 1);
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return remaining == 0; });
        task_fn = nullptr;
    }
};

struct PleNvmeReader::AsyncGather {
    struct Job {
        uint64_t aligned_off = 0;
        uint32_t read_len = 0;
        uint32_t first_row = 0;
        uint32_t row_count = 0;
    };
#ifdef _WIN32
    struct SlotOp {
        OVERLAPPED ov;
        size_t job_idx;
        uint8_t* buf;
    };
    SlotOp slots[PleNvmeReader::kSlotsPerWorker];
    int free_slots[PleNvmeReader::kSlotsPerWorker];
    int n_free = 0;
#endif
    bool open = false;
    bool complete = false;   // all rows are in `packed` (cache hits only, or the reads are done)
    std::vector<int64_t> unique_rows;
    std::vector<uint8_t> unique_heads;
    std::vector<int32_t> inverse;
    std::vector<uint16_t> packed;
    std::vector<std::pair<uint64_t, size_t>> issue_order;  // (file offset, unique index) of the misses
    std::vector<Job> jobs;
    size_t next_job = 0;
    int in_flight = 0;
    uint64_t cache_hits = 0;
    std::chrono::steady_clock::time_point t0;
};

PleNvmeReader::PleNvmeReader() = default;

PleNvmeReader::~PleNvmeReader() {
    close();
}

void PleNvmeReader::close() {
    pool_.reset();
#ifdef _WIN32
    for (int w = 0; w < kNumIoWorkers; ++w) {
        if (win_iocp_handles_[w]) {
            CloseHandle(static_cast<HANDLE>(win_iocp_handles_[w]));
            win_iocp_handles_[w] = nullptr;
        }
        if (win_file_handles_[w] && win_file_handles_[w] != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(win_file_handles_[w]));
            win_file_handles_[w] = nullptr;
        }
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    for (int w = 0; w < kNumIoWorkers; ++w) {
        free_aligned_4k(aligned_bufs_[w]);
        aligned_bufs_[w] = nullptr;
    }
#ifdef _WIN32
    if (async_) {
        // Wait for reads that are still in flight before their buffers go away.
        for (int a = 0; a < kNumAsyncGathers; ++a) {
            if (async_[a].open && !async_[a].complete) (void)drain_async(async_[a], a, true, nullptr);
        }
    }
    for (int a = 0; a < kNumAsyncGathers; ++a) {
        if (async_iocp_handles_[a]) {
            CloseHandle(static_cast<HANDLE>(async_iocp_handles_[a]));
            async_iocp_handles_[a] = nullptr;
        }
        if (async_file_handles_[a] && async_file_handles_[a] != INVALID_HANDLE_VALUE) {
            CloseHandle(static_cast<HANDLE>(async_file_handles_[a]));
            async_file_handles_[a] = nullptr;
        }
    }
#endif
    for (int a = 0; a < kNumAsyncGathers; ++a) {
        free_aligned_4k(async_bufs_[a]);
        async_bufs_[a] = nullptr;
    }
    async_.reset();
    aligned_buf_bytes_ = 0;
    hot_cache_.clear();
    hot_cache_.shrink_to_fit();
    hot_cache_mask_ = 0;
    opened_ = false;
}

void PleNvmeReader::clear_ram_cache() {
    for (auto& e : hot_cache_) e.row_id = -1;
}

bool PleNvmeReader::open(const std::string& ngram_safetensors_path, int64_t eos_token_id, std::string* err) {
    close();
    eos_token_id_ = eos_token_id;

    // Scope buffered read handle so it is completely closed before opening FILE_FLAG_NO_BUFFERING
    // (on Windows an open buffered handle throttles unbuffered reads on the same file).
    {
        std::ifstream ifs(ngram_safetensors_path, std::ios::binary);
        if (!ifs) {
            if (err) *err = "failed to open ngram_embedding.safetensors: " + ngram_safetensors_path;
            return false;
        }
        uint64_t hdr_len = 0;
        ifs.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!ifs || hdr_len == 0 || hdr_len > (64ULL << 20)) {
            if (err) *err = "invalid safetensors header length in " + ngram_safetensors_path;
            return false;
        }
        std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
        ifs.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
        if (!ifs) {
            if (err) *err = "failed to read safetensors header in " + ngram_safetensors_path;
            return false;
        }
        const uint64_t data_base = 8ULL + hdr_len;

        JsonValue hdr;
        if (!parse_json(hdr_str, hdr, err) || !hdr.is_object()) {
            if (err) *err = "failed to parse ngram safetensors JSON header";
            return false;
        }

        auto read_tensor_bytes = [&](const std::string& suffix, std::vector<char>& out_bytes, std::vector<int64_t>* out_shape) -> bool {
            for (const auto& [k, v] : hdr.obj) {
                if (k == "__metadata__" || !v.is_object()) continue;
                if (k.size() >= suffix.size() && k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0) {
                    const auto* offs = v.get("data_offsets");
                    if (!offs || !offs->is_array() || offs->arr.size() != 2) return false;
                    uint64_t b0 = static_cast<uint64_t>(offs->arr[0].as_int(0));
                    uint64_t b1 = static_cast<uint64_t>(offs->arr[1].as_int(0));
                    if (b1 < b0) return false;
                    out_bytes.resize(static_cast<size_t>(b1 - b0));
                    ifs.seekg(static_cast<std::streamoff>(data_base + b0), std::ios::beg);
                    ifs.read(out_bytes.data(), static_cast<std::streamsize>(b1 - b0));
                    if (!ifs) return false;
                    if (out_shape) {
                        out_shape->clear();
                        if (const auto* sh = v.get("shape"); sh && sh->is_array()) {
                            for (const auto& d : sh->arr) out_shape->push_back(d.as_int(0));
                        }
                    }
                    return true;
                }
            }
            return false;
        };

        std::vector<char> raw;
        if (!read_tensor_bytes(".head_bias", raw, nullptr) || raw.size() != kNumHeads * kRowDim * sizeof(uint16_t)) {
            if (err) *err = "missing or malformed head_bias in ngram_embedding.safetensors";
            return false;
        }
        head_bias_f16_.resize(kNumHeads * kRowDim);
        std::memcpy(head_bias_f16_.data(), raw.data(), raw.size());

        if (!read_tensor_bytes(".head_offsets", raw, nullptr) || raw.size() != kNumHeads * sizeof(int64_t)) {
            if (err) *err = "missing or malformed head_offsets in ngram_embedding.safetensors";
            return false;
        }
        head_offsets_.resize(kNumHeads);
        std::memcpy(head_offsets_.data(), raw.data(), raw.size());

        if (!read_tensor_bytes(".head_vocab_sizes", raw, nullptr) || raw.size() != kNumHeads * sizeof(int64_t)) {
            if (err) *err = "missing or malformed head_vocab_sizes in ngram_embedding.safetensors";
            return false;
        }
        head_vocab_sizes_.resize(kNumHeads);
        std::memcpy(head_vocab_sizes_.data(), raw.data(), raw.size());

        if (!read_tensor_bytes(".layer_multipliers", raw, nullptr) || raw.size() != 3 * sizeof(int64_t)) {
            if (err) *err = "missing or malformed layer_multipliers in ngram_embedding.safetensors";
            return false;
        }
        layer_multipliers_.resize(3);
        std::memcpy(layer_multipliers_.data(), raw.data(), raw.size());

        // Collect all shard_<i>.trellis spans sorted by shard index
        std::vector<std::pair<int, ShardSpan>> shard_list;
        for (const auto& [k, v] : hdr.obj) {
            if (k == "__metadata__" || !v.is_object()) continue;
            const std::string tag = ".shard_";
            const std::string end = ".trellis";
            size_t pos = k.rfind(tag);
            if (pos == std::string::npos) continue;
            if (k.size() < end.size() || k.compare(k.size() - end.size(), end.size(), end) != 0) continue;
            int idx = std::atoi(k.substr(pos + tag.size(), k.size() - end.size() - (pos + tag.size())).c_str());
            const auto* offs = v.get("data_offsets");
            const auto* sh = v.get("shape");
            if (!offs || !offs->is_array() || offs->arr.size() != 2 || !sh || !sh->is_array() || sh->arr.size() != 2) {
                if (err) *err = "malformed shard entry: " + k;
                return false;
            }
            if (sh->arr[1].as_int(0) != kPackedWordsPerRow) {
                if (err) *err = "unexpected packed row width in " + k;
                return false;
            }
            ShardSpan sp;
            sp.file_offset = data_base + static_cast<uint64_t>(offs->arr[0].as_int(0));
            sp.rows = sh->arr[0].as_int(0);
            shard_list.emplace_back(idx, sp);
        }
        if (shard_list.empty()) {
            if (err) *err = "no shard_*.trellis tensors found in ngram_embedding.safetensors";
            return false;
        }
        std::sort(shard_list.begin(), shard_list.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        shards_.clear();
        shards_.reserve(shard_list.size());
        total_rows_ = 0;
        shard_rows_ = shard_list[0].second.rows;
        for (const auto& [idx, sp] : shard_list) {
            shards_.push_back(sp);
            total_rows_ += sp.rows;
        }
    }

    // Allocate bounded direct-mapped RAM hot-row cache (0 VRAM; default <= 1024 MiB -> 4M slots = 544 MiB).
    // Set QWEN4_PLE_RAM_MIB=0 to force 100% unbuffered Direct-NVMe reads.
    size_t ram_mib = 1024;
    if (const char* env_ram = std::getenv("QWEN4_PLE_RAM_MIB")) {
        int v = std::atoi(env_ram);
        ram_mib = (v > 0) ? static_cast<size_t>(v) : 0;
    }
    hot_cache_.clear();
    hot_cache_mask_ = 0;
    if (ram_mib > 0 && total_rows_ <= INT32_MAX) {
        const size_t max_bytes = ram_mib << 20;
        size_t slots = 1ULL << 16;
        while ((slots << 1) * sizeof(HotPleEntry) <= max_bytes) slots <<= 1;
        if (slots * sizeof(HotPleEntry) <= max_bytes) {
            hot_cache_.resize(slots);
            hot_cache_mask_ = slots - 1;
        }
    }

    // Allocate 4KB-aligned bounce buffers for 4 parallel NVMe workers x 64 slots x 8 KiB (2 MiB host RAM, 0 VRAM!)
    // (8 KiB handles any 130-byte row that straddles a 4096-byte sector boundary!).
    aligned_buf_bytes_ = static_cast<size_t>(kSlotsPerWorker) * (2ULL * kSectorBytes);
    for (int w = 0; w < kNumIoWorkers; ++w) {
        aligned_bufs_[w] = alloc_aligned_4k(aligned_buf_bytes_);
        if (!aligned_bufs_[w]) {
            if (err) *err = "failed to allocate 4KB-aligned NVMe bounce buffer";
            close();
            return false;
        }
    }

#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, ngram_safetensors_path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, ngram_safetensors_path.c_str(), -1, wpath.data(), wlen);

    for (int w = 0; w < kNumIoWorkers; ++w) {
        HANDLE hf = CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
            nullptr
        );
        if (hf == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileW(NO_BUFFERING|OVERLAPPED) failed for " + ngram_safetensors_path;
            close();
            return false;
        }
        SetFileCompletionNotificationModes(hf, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE);
        HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 1, 1);
        if (!iocp) {
            CloseHandle(hf);
            if (err) *err = "CreateIoCompletionPort failed";
            close();
            return false;
        }
        win_file_handles_[w] = hf;
        win_iocp_handles_[w] = iocp;
    }
    pool_ = std::make_unique<WorkerPool>(kNumIoWorkers - 1);
    for (int a = 0; a < kNumAsyncGathers; ++a) {
        async_bufs_[a] = alloc_aligned_4k(aligned_buf_bytes_);
        HANDLE hf = CreateFileW(
            wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (!async_bufs_[a] || hf == INVALID_HANDLE_VALUE) {
            if (hf != INVALID_HANDLE_VALUE) CloseHandle(hf);
            if (err) *err = "failed to open an async PLE gather handle for " + ngram_safetensors_path;
            close();
            return false;
        }
        SetFileCompletionNotificationModes(hf, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE);
        HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 1, 1);
        if (!iocp) {
            CloseHandle(hf);
            if (err) *err = "CreateIoCompletionPort failed (async PLE gather)";
            close();
            return false;
        }
        async_file_handles_[a] = hf;
        async_iocp_handles_[a] = iocp;
    }
#else
    posix_fd_ = ::open(ngram_safetensors_path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        if (err) *err = "open() failed for " + ngram_safetensors_path;
        close();
        return false;
    }
#endif
    async_ = std::make_unique<AsyncGather[]>(kNumAsyncGathers);

    opened_ = true;
    return true;
}

uint64_t PleNvmeReader::row_file_offset(int64_t global_row_id) const {
    const int64_t shard_idx = global_row_id / shard_rows_;
    const int64_t local_row = global_row_id % shard_rows_;
    return shards_[static_cast<size_t>(shard_idx)].file_offset +
           static_cast<uint64_t>(local_row) * static_cast<uint64_t>(kPackedRowBytes);
}

void PleNvmeReader::compute_ngram_ids(
    const int32_t* token_history,
    int history_len,
    int out_len,
    std::vector<int64_t>& out_row_ids,
    std::vector<uint8_t>& out_head_ids
) const {
    // Exact mirror of ExLlamaV3 NGramEmbedding.compute_ngram_ids:
    //   n-grams never cross an eos_token_id boundary; shifted positions crossing EOS read eos_token_id.
    const int start = history_len - out_len;
    out_row_ids.resize(static_cast<size_t>(out_len) * kNumHeads);
    out_head_ids.resize(static_cast<size_t>(out_len) * kNumHeads);

    // Precompute previous EOS index strictly before each position in token_history.
    std::vector<int> prev_eos(static_cast<size_t>(history_len), -1);
    int last_eos = -1;
    for (int i = 0; i < history_len; ++i) {
        prev_eos[static_cast<size_t>(i)] = last_eos;
        if (static_cast<int64_t>(token_history[i]) == eos_token_id_) {
            last_eos = i;
        }
    }

    const int64_t m0 = layer_multipliers_[0];
    const int64_t m1 = layer_multipliers_[1];
    const int64_t m2 = layer_multipliers_[2];

    for (int t = 0; t < out_len; ++t) {
        const int pos = start + t;
        const int pos_in_seg = pos - (prev_eos[static_cast<size_t>(pos)] + 1);
        const int64_t tok0 = static_cast<int64_t>(token_history[pos]);
        const int64_t tok1 = (pos_in_seg >= 1 && pos >= 1) ? static_cast<int64_t>(token_history[pos - 1]) : eos_token_id_;
        const int64_t tok2 = (pos_in_seg >= 2 && pos >= 2) ? static_cast<int64_t>(token_history[pos - 2]) : eos_token_id_;

        const int64_t mix2 = (tok0 * m0) ^ (tok1 * m1);
        const int64_t mix3 = mix2 ^ (tok2 * m2);

        const size_t base = static_cast<size_t>(t) * kNumHeads;
        for (int h = 0; h < 8; ++h) {
            out_row_ids[base + h] = py_mod(mix2, head_vocab_sizes_[h]) + head_offsets_[h];
            out_head_ids[base + h] = static_cast<uint8_t>(h);
        }
        for (int h = 8; h < 16; ++h) {
            out_row_ids[base + h] = py_mod(mix3, head_vocab_sizes_[h]) + head_offsets_[h];
            out_head_ids[base + h] = static_cast<uint8_t>(h);
        }
    }
}

bool PleNvmeReader::gather_unique_rows(
    const std::vector<int64_t>& row_ids,
    const std::vector<uint8_t>& head_ids,
    std::vector<uint16_t>& out_packed_rows,
    std::vector<uint8_t>& out_unique_heads,
    std::vector<int32_t>& out_inverse,
    int max_queue_depth,
    std::string* err
) {
    std::lock_guard<std::mutex> gather_lock(gather_mu_);
    if (!opened_) {
        if (err) *err = "PleNvmeReader is not open";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    const size_t n = row_ids.size();
    out_inverse.resize(n);
    std::vector<int64_t> unique_rows;
    unique_rows.reserve(n);
    out_unique_heads.clear();
    out_unique_heads.reserve(n);

    // Fast path for single-token decode (16 disjoint heads -> no hash table needed!)
    if (n == kNumHeads) {
        unique_rows = row_ids;
        out_unique_heads = head_ids;
        for (int i = 0; i < kNumHeads; ++i) out_inverse[i] = i;
    } else {
        // Zero-heap-node flat open-addressed power-of-2 hash table (~10x faster than std::unordered_map on MSVC!)
        size_t cap = 64;
        while (cap < n * 2) cap <<= 1;
        const size_t mask = cap - 1;
        std::vector<int64_t> ht_keys(cap, -1);
        std::vector<int32_t> ht_vals(cap, -1);
        for (size_t i = 0; i < n; ++i) {
            const int64_t rid = row_ids[i];
            size_t slot = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) & mask;
            while (true) {
                if (ht_keys[slot] == -1) {
                    const int32_t u = static_cast<int32_t>(unique_rows.size());
                    ht_keys[slot] = rid;
                    ht_vals[slot] = u;
                    unique_rows.push_back(rid);
                    out_unique_heads.push_back(head_ids[i]);
                    out_inverse[i] = u;
                    break;
                }
                if (ht_keys[slot] == rid) {
                    out_inverse[i] = ht_vals[slot];
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    const size_t U = unique_rows.size();
    out_packed_rows.resize(U * kPackedWordsPerRow);

    const int qd_per_worker = std::clamp(max_queue_depth, 1, kSlotsPerWorker);

    // Check bounded direct-mapped RAM hot-row cache first; dispatch ONLY misses to NVMe!
    std::vector<std::pair<uint64_t, size_t>> issue_order;
    issue_order.reserve(U);
    uint64_t cache_hits = 0;
    if (!hot_cache_.empty()) {
        const size_t cmask = hot_cache_mask_;
        for (size_t u = 0; u < U; ++u) {
            const int64_t rid64 = unique_rows[u];
            if (rid64 >= 0 && rid64 <= INT32_MAX) {
                const int32_t rid32 = static_cast<int32_t>(rid64);
                const size_t cslot = (static_cast<uint64_t>(rid64) * 11400714819323198485ULL) & cmask;
                const HotPleEntry& ce = hot_cache_[cslot];
                if (ce.row_id == rid32) {
                    std::memcpy(out_packed_rows.data() + u * kPackedWordsPerRow, ce.words, kPackedRowBytes);
                    ++cache_hits;
                    continue;
                }
            }
            issue_order.emplace_back(row_file_offset(rid64), u);
        }
    } else {
        for (size_t u = 0; u < U; ++u) {
            issue_order.emplace_back(row_file_offset(unique_rows[u]), u);
        }
    }

    const size_t M_miss = issue_order.size();
    if (M_miss == 0) {
        const auto t1 = std::chrono::steady_clock::now();
        stats_.total_batches += 1;
        stats_.total_unique_rows += U;
        stats_.total_cache_hits += cache_hits;
        stats_.total_io_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    // Sort miss issue order by ascending NVMe file offset (LBA) & coalesce rows sharing the same 4KB sector!
    if (M_miss > 1) {
        std::sort(issue_order.begin(), issue_order.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    struct SectorJob {
        uint64_t aligned_off;
        uint32_t read_len;
        uint32_t first_row;
        uint32_t row_count;
    };
    std::vector<SectorJob> jobs;
    jobs.reserve(M_miss);
    for (size_t i = 0; i < M_miss; ) {
        const uint64_t foff0 = issue_order[i].first;
        const uint64_t aoff = foff0 & ~(static_cast<uint64_t>(kSectorBytes) - 1ULL);
        uint32_t rlen = ((foff0 - aoff) + kPackedRowBytes > kSectorBytes)
                            ? static_cast<uint32_t>(2 * kSectorBytes)
                            : static_cast<uint32_t>(kSectorBytes);
        size_t j = i + 1;
        while (j < M_miss) {
            const uint64_t foff_j = issue_order[j].first;
            if (foff_j < aoff || foff_j >= aoff + rlen) break;
            if (foff_j + kPackedRowBytes <= aoff + rlen) {
                ++j;
            } else if (rlen == kSectorBytes && foff_j + kPackedRowBytes <= aoff + 2 * kSectorBytes) {
                rlen = static_cast<uint32_t>(2 * kSectorBytes);
                ++j;
            } else {
                break;
            }
        }
        jobs.push_back(SectorJob{aoff, rlen, static_cast<uint32_t>(i), static_cast<uint32_t>(j - i)});
        i = j;
    }
    const size_t num_jobs = jobs.size();

#ifdef _WIN32
    struct SlotOp {
        OVERLAPPED ov;
        size_t job_idx;
        uint8_t* buf;
    };

    auto run_worker_range = [&](int w, size_t j_begin, size_t j_end, int worker_qd, std::string* w_err) -> bool {
        if (j_begin >= j_end) return true;
        SlotOp slots[kSlotsPerWorker];
        HANDLE hf = static_cast<HANDLE>(win_file_handles_[w]);
        HANDLE iocp = static_cast<HANDLE>(win_iocp_handles_[w]);
        uint8_t* base_buf = static_cast<uint8_t*>(aligned_bufs_[w]);

        auto complete_slot = [&](SlotOp* op) {
            const SectorJob& jb = jobs[op->job_idx];
            for (uint32_t k = 0; k < jb.row_count; ++k) {
                const auto& ord = issue_order[jb.first_row + k];
                const size_t intra = static_cast<size_t>(ord.first - jb.aligned_off);
                std::memcpy(
                    out_packed_rows.data() + ord.second * kPackedWordsPerRow,
                    op->buf + intra,
                    kPackedRowBytes
                );
            }
        };

        // Returns 1 if pending on IOCP, 0 if completed synchronously, -1 on error.
        auto issue_slot = [&](int s, size_t j_idx) -> int {
            const SectorJob& jb = jobs[j_idx];
            SlotOp& op = slots[s];
            std::memset(&op.ov, 0, sizeof(OVERLAPPED));
            op.ov.Offset = static_cast<DWORD>(jb.aligned_off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(jb.aligned_off >> 32);
            op.job_idx = j_idx;
            op.buf = base_buf + static_cast<size_t>(s) * (2ULL * kSectorBytes);

            BOOL ok = ReadFile(hf, op.buf, static_cast<DWORD>(jb.read_len), nullptr, &op.ov);
            if (ok) {
                complete_slot(&op);
                return 0;
            }
            DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                if (w_err) *w_err = "ReadFile(OVERLAPPED) failed with error " + std::to_string(gle);
                return -1;
            }
            return 1;
        };

        size_t next_j = j_begin;
        int in_flight = 0;
        for (int s = 0; s < worker_qd && next_j < j_end; ) {
            int rc = issue_slot(s, next_j++);
            if (rc < 0) return false;
            if (rc == 1) { ++in_flight; ++s; }
        }

        OVERLAPPED_ENTRY entries[64];
        while (in_flight > 0) {
            ULONG n_done = 0;
            BOOL gq = GetQueuedCompletionStatusEx(iocp, entries, 64, &n_done, INFINITE, FALSE);
            if (!gq || n_done == 0) {
                if (w_err) *w_err = "GetQueuedCompletionStatusEx failed";
                return false;
            }
            for (ULONG i = 0; i < n_done; ++i) {
                LPOVERLAPPED pov = entries[i].lpOverlapped;
                if (!pov) {
                    if (w_err) *w_err = "GetQueuedCompletionStatusEx returned null OVERLAPPED";
                    return false;
                }
                SlotOp* op = reinterpret_cast<SlotOp*>(pov);
                complete_slot(op);
                --in_flight;
                int s = static_cast<int>(op - slots);
                while (next_j < j_end) {
                    int rc = issue_slot(s, next_j++);
                    if (rc < 0) return false;
                    if (rc == 1) { ++in_flight; break; }
                }
            }
        }
        return true;
    };

    // Persistent worker pool with contiguous LBA slices -> zero thread spawn AND preserved SSD LBA locality!
    if (num_jobs < 24 || !pool_) {
        if (!run_worker_range(0, 0, num_jobs, qd_per_worker, err)) return false;
    } else {
        const int active_workers = (num_jobs < 256) ? std::min(4, kNumIoWorkers) : kNumIoWorkers;
        const int worker_qd = (active_workers > 4) ? std::min(qd_per_worker, 32) : qd_per_worker;
        std::atomic<bool> all_ok{true};
        std::string w_errs[kNumIoWorkers];
        pool_->run(active_workers, [&](int w) {
            const size_t jb = (static_cast<size_t>(w) * num_jobs) / static_cast<size_t>(active_workers);
            const size_t je = (static_cast<size_t>(w + 1) * num_jobs) / static_cast<size_t>(active_workers);
            if (!run_worker_range(w, jb, je, worker_qd, &w_errs[w])) all_ok.store(false, std::memory_order_relaxed);
        });
        if (!all_ok.load(std::memory_order_relaxed)) {
            if (err) {
                for (int w = 0; w < active_workers; ++w) {
                    if (!w_errs[w].empty()) { *err = w_errs[w]; break; }
                }
            }
            return false;
        }
    }
#else
    for (size_t i = 0; i < M_miss; ++i) {
        const uint64_t foff = issue_order[i].first;
        const size_t u = issue_order[i].second;
        ssize_t got = ::pread(
            posix_fd_,
            out_packed_rows.data() + u * kPackedWordsPerRow,
            kPackedRowBytes,
            static_cast<off_t>(foff)
        );
        if (got != kPackedRowBytes) {
            if (err) *err = "pread() failed for ngram row";
            return false;
        }
    }
#endif

    // Insert newly fetched NVMe rows into direct-mapped RAM hot cache (single-threaded, zero contention!)
    if (!hot_cache_.empty()) {
        const size_t cmask = hot_cache_mask_;
        for (size_t i = 0; i < M_miss; ++i) {
            const size_t u = issue_order[i].second;
            const int64_t rid64 = unique_rows[u];
            if (rid64 >= 0 && rid64 <= INT32_MAX) {
                const size_t cslot = (static_cast<uint64_t>(rid64) * 11400714819323198485ULL) & cmask;
                HotPleEntry& ce = hot_cache_[cslot];
                ce.row_id = static_cast<int32_t>(rid64);
                std::memcpy(ce.words, out_packed_rows.data() + u * kPackedWordsPerRow, kPackedRowBytes);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats_.total_batches += 1;
    stats_.total_unique_rows += U;
    stats_.total_nvme_reads += M_miss;
    stats_.total_cache_hits += cache_hits;
    stats_.total_io_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

// Issues reads of open jobs into free slots and takes completions. With wait_all, returns when no read is in
// flight and no job is left.
bool PleNvmeReader::drain_async(AsyncGather& g, int slot_idx, bool wait_all, std::string* err) {
#ifdef _WIN32
    HANDLE hf = static_cast<HANDLE>(async_file_handles_[slot_idx]);
    HANDLE iocp = static_cast<HANDLE>(async_iocp_handles_[slot_idx]);
    uint8_t* base_buf = static_cast<uint8_t*>(async_bufs_[slot_idx]);

    auto complete_slot = [&](AsyncGather::SlotOp* op) {
        const AsyncGather::Job& jb = g.jobs[op->job_idx];
        for (uint32_t k = 0; k < jb.row_count; ++k) {
            const auto& ord = g.issue_order[jb.first_row + k];
            const size_t intra = static_cast<size_t>(ord.first - jb.aligned_off);
            std::memcpy(g.packed.data() + ord.second * kPackedWordsPerRow, op->buf + intra, kPackedRowBytes);
        }
    };
    auto issue_more = [&]() -> bool {
        while (g.next_job < g.jobs.size() && g.n_free > 0) {
            const int s = g.free_slots[g.n_free - 1];
            const AsyncGather::Job& jb = g.jobs[g.next_job];
            AsyncGather::SlotOp& op = g.slots[s];
            std::memset(&op.ov, 0, sizeof(OVERLAPPED));
            op.ov.Offset = static_cast<DWORD>(jb.aligned_off & 0xFFFFFFFFULL);
            op.ov.OffsetHigh = static_cast<DWORD>(jb.aligned_off >> 32);
            op.job_idx = g.next_job;
            op.buf = base_buf + static_cast<size_t>(s) * (2ULL * kSectorBytes);
            ++g.next_job;
            if (ReadFile(hf, op.buf, static_cast<DWORD>(jb.read_len), nullptr, &op.ov)) {
                complete_slot(&op);  // done at once: the slot stays free
                continue;
            }
            const DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                if (err) *err = "ReadFile(OVERLAPPED) failed with error " + std::to_string(gle);
                return false;
            }
            --g.n_free;
            ++g.in_flight;
        }
        return true;
    };

    if (!issue_more()) return false;
    OVERLAPPED_ENTRY entries[64];
    while (g.in_flight > 0) {
        ULONG n_done = 0;
        const BOOL gq = GetQueuedCompletionStatusEx(iocp, entries, 64, &n_done, wait_all ? INFINITE : 0, FALSE);
        if (!gq || n_done == 0) {
            if (!wait_all && GetLastError() == WAIT_TIMEOUT) break;
            if (err) *err = "GetQueuedCompletionStatusEx failed (async PLE gather)";
            return false;
        }
        for (ULONG i = 0; i < n_done; ++i) {
            AsyncGather::SlotOp* op = reinterpret_cast<AsyncGather::SlotOp*>(entries[i].lpOverlapped);
            if (!op) {
                if (err) *err = "GetQueuedCompletionStatusEx returned null OVERLAPPED (async PLE gather)";
                return false;
            }
            complete_slot(op);
            --g.in_flight;
            g.free_slots[g.n_free++] = static_cast<int>(op - g.slots);
        }
        if (!issue_more()) return false;
    }
    if (g.in_flight == 0 && g.next_job >= g.jobs.size()) g.complete = true;
    return true;
#else
    (void)g; (void)slot_idx; (void)wait_all; (void)err;
    return true;
#endif
}

int PleNvmeReader::begin_gather(
    const std::vector<int64_t>& row_ids,
    const std::vector<uint8_t>& head_ids,
    std::string* err
) {
    std::lock_guard<std::mutex> gather_lock(gather_mu_);
    if (!opened_ || !async_) {
        if (err) *err = "PleNvmeReader is not open";
        return -1;
    }
    int a = -1;
    for (int i = 0; i < kNumAsyncGathers; ++i) {
        if (!async_[i].open) { a = i; break; }
    }
    if (a < 0) {
        if (err) *err = "PleNvmeReader: no free async gather";
        return -1;
    }
    AsyncGather& g = async_[a];
    g.t0 = std::chrono::steady_clock::now();
    g.open = true;
    g.complete = false;
    g.next_job = 0;
    g.in_flight = 0;
    g.cache_hits = 0;
    g.unique_rows.clear();
    g.unique_heads.clear();
    g.issue_order.clear();
    g.jobs.clear();

    // Remove duplicates (the batches of a decode round have at most a few hundred rows).
    const size_t n = row_ids.size();
    g.inverse.resize(n);
    size_t cap = 64;
    while (cap < n * 2) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<int64_t> ht_keys(cap, -1);
    std::vector<int32_t> ht_vals(cap, -1);
    for (size_t i = 0; i < n; ++i) {
        const int64_t rid = row_ids[i];
        size_t slot = (static_cast<uint64_t>(rid) * 11400714819323198485ULL) & mask;
        while (true) {
            if (ht_keys[slot] == -1) {
                const int32_t u = static_cast<int32_t>(g.unique_rows.size());
                ht_keys[slot] = rid;
                ht_vals[slot] = u;
                g.unique_rows.push_back(rid);
                g.unique_heads.push_back(head_ids[i]);
                g.inverse[i] = u;
                break;
            }
            if (ht_keys[slot] == rid) {
                g.inverse[i] = ht_vals[slot];
                break;
            }
            slot = (slot + 1) & mask;
        }
    }

    const size_t U = g.unique_rows.size();
    g.packed.resize(U * kPackedWordsPerRow);
    for (size_t u = 0; u < U; ++u) {
        const int64_t rid64 = g.unique_rows[u];
        if (!hot_cache_.empty() && rid64 >= 0 && rid64 <= INT32_MAX) {
            const size_t cslot = (static_cast<uint64_t>(rid64) * 11400714819323198485ULL) & hot_cache_mask_;
            const HotPleEntry& ce = hot_cache_[cslot];
            if (ce.row_id == static_cast<int32_t>(rid64)) {
                std::memcpy(g.packed.data() + u * kPackedWordsPerRow, ce.words, kPackedRowBytes);
                ++g.cache_hits;
                continue;
            }
        }
        g.issue_order.emplace_back(row_file_offset(rid64), u);
    }
    if (g.issue_order.empty()) {
        g.complete = true;
        return a;
    }

#ifdef _WIN32
    // Ascending file offset; rows of one 4 KiB sector (or of two that follow) share one read.
    std::sort(g.issue_order.begin(), g.issue_order.end(),
              [](const auto& x, const auto& y) { return x.first < y.first; });
    const size_t n_miss = g.issue_order.size();
    for (size_t i = 0; i < n_miss; ) {
        const uint64_t foff0 = g.issue_order[i].first;
        const uint64_t aoff = foff0 & ~(static_cast<uint64_t>(kSectorBytes) - 1ULL);
        uint32_t rlen = ((foff0 - aoff) + kPackedRowBytes > kSectorBytes) ? static_cast<uint32_t>(2 * kSectorBytes)
                                                                           : static_cast<uint32_t>(kSectorBytes);
        size_t j = i + 1;
        while (j < n_miss) {
            const uint64_t foff_j = g.issue_order[j].first;
            if (foff_j < aoff || foff_j >= aoff + rlen) break;
            if (foff_j + kPackedRowBytes <= aoff + rlen) {
                ++j;
            } else if (rlen == kSectorBytes && foff_j + kPackedRowBytes <= aoff + 2 * kSectorBytes) {
                rlen = static_cast<uint32_t>(2 * kSectorBytes);
                ++j;
            } else {
                break;
            }
        }
        g.jobs.push_back(AsyncGather::Job{aoff, rlen, static_cast<uint32_t>(i), static_cast<uint32_t>(j - i)});
        i = j;
    }
    g.n_free = kSlotsPerWorker;
    for (int s = 0; s < kSlotsPerWorker; ++s) g.free_slots[s] = kSlotsPerWorker - 1 - s;
    if (!drain_async(g, a, false, err)) {
        (void)drain_async(g, a, true, nullptr);
        g.open = false;
        return -1;
    }
#else
    for (const auto& ord : g.issue_order) {
        if (::pread(posix_fd_, g.packed.data() + ord.second * kPackedWordsPerRow, kPackedRowBytes,
                    static_cast<off_t>(ord.first)) != kPackedRowBytes) {
            if (err) *err = "pread() failed for ngram row";
            g.open = false;
            return -1;
        }
    }
    g.complete = true;
#endif
    return a;
}

bool PleNvmeReader::finish_gather(
    int ticket,
    std::vector<uint16_t>& out_packed_rows,
    std::vector<uint8_t>& out_unique_heads,
    std::vector<int32_t>& out_inverse,
    std::string* err
) {
    std::lock_guard<std::mutex> gather_lock(gather_mu_);
    if (ticket < 0 || ticket >= kNumAsyncGathers || !async_ || !async_[ticket].open) {
        if (err) *err = "PleNvmeReader: finish_gather of a ticket that is not open";
        return false;
    }
    AsyncGather& g = async_[ticket];
    if (!g.complete) {
        if (!drain_async(g, ticket, true, err)) {
            (void)drain_async(g, ticket, true, nullptr);
            g.open = false;
            return false;
        }
    }
    if (!hot_cache_.empty()) {
        for (const auto& ord : g.issue_order) {
            const int64_t rid64 = g.unique_rows[ord.second];
            if (rid64 >= 0 && rid64 <= INT32_MAX) {
                const size_t cslot = (static_cast<uint64_t>(rid64) * 11400714819323198485ULL) & hot_cache_mask_;
                HotPleEntry& ce = hot_cache_[cslot];
                ce.row_id = static_cast<int32_t>(rid64);
                std::memcpy(ce.words, g.packed.data() + ord.second * kPackedWordsPerRow, kPackedRowBytes);
            }
        }
    }
    stats_.total_batches += 1;
    stats_.total_unique_rows += g.unique_rows.size();
    stats_.total_nvme_reads += g.issue_order.size();
    stats_.total_cache_hits += g.cache_hits;
    stats_.total_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g.t0).count();
    out_packed_rows.swap(g.packed);
    out_unique_heads.swap(g.unique_heads);
    out_inverse.swap(g.inverse);
    g.open = false;
    return true;
}

void PleNvmeReader::cancel_gather(int ticket) {
    if (ticket < 0 || ticket >= kNumAsyncGathers || !async_ || !async_[ticket].open) return;
    AsyncGather& g = async_[ticket];
    if (!g.complete) (void)drain_async(g, ticket, true, nullptr);
    g.open = false;
}

}  // namespace qwen4
