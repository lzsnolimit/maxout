#include "format/ple_nvme_reader.hpp"
#include "core/json_lite.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>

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

PleNvmeReader::~PleNvmeReader() {
    close();
}

void PleNvmeReader::close() {
#ifdef _WIN32
    if (win_iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(win_iocp_handle_));
        win_iocp_handle_ = nullptr;
    }
    if (win_file_handle_ && win_file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(win_file_handle_));
        win_file_handle_ = nullptr;
    }
#else
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    free_aligned_4k(aligned_buf_);
    aligned_buf_ = nullptr;
    aligned_buf_bytes_ = 0;
    opened_ = false;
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

    // Allocate 4KB-aligned bounce buffer for up to 64 concurrent reads x 8 KiB
    // (8 KiB handles any 130-byte row that straddles a 4096-byte sector boundary!).
    aligned_buf_bytes_ = 64ULL * (2ULL * kSectorBytes);
    aligned_buf_ = alloc_aligned_4k(aligned_buf_bytes_);
    if (!aligned_buf_) {
        if (err) *err = "failed to allocate 4KB-aligned NVMe bounce buffer";
        return false;
    }

#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, ngram_safetensors_path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, ngram_safetensors_path.c_str(), -1, wpath.data(), wlen);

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
    HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 1, 1);
    if (!iocp) {
        CloseHandle(hf);
        if (err) *err = "CreateIoCompletionPort failed";
        close();
        return false;
    }
    win_file_handle_ = hf;
    win_iocp_handle_ = iocp;
#else
    posix_fd_ = ::open(ngram_safetensors_path.c_str(), O_RDONLY);
    if (posix_fd_ < 0) {
        if (err) *err = "open() failed for " + ngram_safetensors_path;
        close();
        return false;
    }
#endif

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
        std::unordered_map<int64_t, int32_t> seen;
        seen.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            int64_t rid = row_ids[i];
            auto it = seen.find(rid);
            if (it == seen.end()) {
                int32_t u = static_cast<int32_t>(unique_rows.size());
                seen.emplace(rid, u);
                unique_rows.push_back(rid);
                out_unique_heads.push_back(head_ids[i]);
                out_inverse[i] = u;
            } else {
                out_inverse[i] = it->second;
            }
        }
    }

    const size_t U = unique_rows.size();
    out_packed_rows.resize(U * kPackedWordsPerRow);

    const int qd = std::clamp(max_queue_depth, 1, 64);

#ifdef _WIN32
    struct SlotOp {
        OVERLAPPED ov;
        size_t unique_idx;
        size_t intra_offset;
        uint8_t* buf;
    };
    std::vector<SlotOp> slots(static_cast<size_t>(qd));
    HANDLE hf = static_cast<HANDLE>(win_file_handle_);
    HANDLE iocp = static_cast<HANDLE>(win_iocp_handle_);
    uint8_t* base_buf = static_cast<uint8_t*>(aligned_buf_);

    auto issue_slot = [&](int s, size_t u_idx) -> bool {
        const uint64_t foff = row_file_offset(unique_rows[u_idx]);
        const uint64_t aligned_off = foff & ~(static_cast<uint64_t>(kSectorBytes) - 1ULL);
        const size_t intra = static_cast<size_t>(foff - aligned_off);
        const DWORD read_len = (intra + kPackedRowBytes > kSectorBytes)
                                   ? static_cast<DWORD>(2 * kSectorBytes)
                                   : static_cast<DWORD>(kSectorBytes);

        SlotOp& op = slots[static_cast<size_t>(s)];
        std::memset(&op.ov, 0, sizeof(OVERLAPPED));
        op.ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFULL);
        op.ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        op.unique_idx = u_idx;
        op.intra_offset = intra;
        op.buf = base_buf + static_cast<size_t>(s) * (2ULL * kSectorBytes);

        BOOL ok = ReadFile(hf, op.buf, read_len, nullptr, &op.ov);
        if (!ok) {
            DWORD gle = GetLastError();
            if (gle != ERROR_IO_PENDING) {
                if (err) *err = "ReadFile(OVERLAPPED) failed with error " + std::to_string(gle);
                return false;
            }
        }
        return true;
    };

    size_t next_issue = 0;
    int in_flight = 0;
    for (int s = 0; s < qd && next_issue < U; ++s) {
        if (!issue_slot(s, next_issue++)) return false;
        ++in_flight;
    }

    while (in_flight > 0) {
        DWORD bytes_xfer = 0;
        ULONG_PTR comp_key = 0;
        LPOVERLAPPED pov = nullptr;
        BOOL gq = GetQueuedCompletionStatus(iocp, &bytes_xfer, &comp_key, &pov, INFINITE);
        if (!gq || !pov) {
            if (err) *err = "GetQueuedCompletionStatus failed";
            return false;
        }
        SlotOp* op = reinterpret_cast<SlotOp*>(pov);
        std::memcpy(
            out_packed_rows.data() + op->unique_idx * kPackedWordsPerRow,
            op->buf + op->intra_offset,
            kPackedRowBytes
        );
        --in_flight;
        if (next_issue < U) {
            int s = static_cast<int>(op - slots.data());
            if (!issue_slot(s, next_issue++)) return false;
            ++in_flight;
        }
    }
#else
    for (size_t u = 0; u < U; ++u) {
        const uint64_t foff = row_file_offset(unique_rows[u]);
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

    const auto t1 = std::chrono::steady_clock::now();
    stats_.total_batches += 1;
    stats_.total_unique_rows += U;
    stats_.total_nvme_reads += U;
    stats_.total_io_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

}  // namespace qwen4
