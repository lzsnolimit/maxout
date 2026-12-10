#pragma once

// Drafter prefix checkpoint without the model: the RAM entry list, the layer-1 window of a restore, and the
// copies of a save and of a restore with the INK4060_TURN_FAST switch mask (bit 2: save through the pinned stage
// buffer, bit 4: restore through it; mask 0 = the copies of before). DSparkDrafter only calls this code.
// No model, no DSparkDrafter: tests/test_turn_fast.cu covers this file.

#include "cache/kv_pool.hpp"
#include "core/turn_fast.hpp"
#include "engine/dspark_ckpt_io.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink4060 {

// One entry of the RAM list: the recurrent context, the local rings and the layer-1 blocks of one prefix.
struct DSparkPrefixCheckpoint {
    uint64_t hash = 0;
    int ctx_start = 0;
    int ctx_len = 0;
    size_t total_bytes = 0;
    std::vector<uint16_t> f_rnn_bf16;
    std::vector<uint8_t> local_rings;
    std::vector<uint8_t> global_blocks_data;
};

// RAM entries, newest use first. An entry does not move in memory while it is in the list.
class DSparkCkptRamList {
public:
    // The entry of `hash`, or nullptr. The order does not change.
    const DSparkPrefixCheckpoint* find(uint64_t hash) const {
        auto it = map_.find(hash);
        return it == map_.end() ? nullptr : &*it->second;
    }

    // Moves the entry of `hash` to the front. false: no such entry.
    bool touch(uint64_t hash) {
        auto it = map_.find(hash);
        if (it == map_.end()) return false;
        lru_.splice(lru_.begin(), lru_, it->second);
        return true;
    }

    // Removes entries from the back until `ckpt` fits in `budget_bytes` (or the list is empty), then puts `ckpt`
    // at the front under ckpt.hash with its size ckpt.total_bytes. Returns the stored entry.
    const DSparkPrefixCheckpoint* insert(DSparkPrefixCheckpoint&& ckpt, size_t budget_bytes) {
        const uint64_t hash = ckpt.hash;
        const size_t entry_bytes = ckpt.total_bytes;
        while (!lru_.empty() && (bytes_ + entry_bytes > budget_bytes)) {
            const auto& tail = lru_.back();
            bytes_ -= tail.total_bytes;
            map_.erase(tail.hash);
            lru_.pop_back();
        }
        lru_.push_front(std::move(ckpt));
        map_[hash] = lru_.begin();
        bytes_ += entry_bytes;
        return &lru_.front();
    }

    void clear() {
        map_.clear();
        lru_.clear();
        bytes_ = 0;
    }

    size_t entries() const { return map_.size(); }
    size_t bytes() const { return bytes_; }

private:
    std::list<DSparkPrefixCheckpoint> lru_;
    std::unordered_map<uint64_t, std::list<DSparkPrefixCheckpoint>::iterator> map_;
    size_t bytes_ = 0;
};

// The part of a checkpoint that a restore uploads. With a layer-1 window only the newest blocks that the window
// can still read: `skip` blocks at the start of the checkpoint stay on the host, and the context of the sequence
// starts `skip` blocks later.
struct DSparkCkptWindow {
    size_t skip = 0;       // blocks of the checkpoint that are not uploaded
    size_t n_blocks = 0;   // blocks that are uploaded (the blocks skip .. skip + n_blocks - 1 of the checkpoint)
    int ctx_start = 0;     // context of the sequence after the restore
    int ctx_len = 0;
};

inline DSparkCkptWindow dspark_ckpt_window(size_t blocks_data_bytes, size_t block_bytes, int block_tokens,
                                           int global_window, int ckpt_ctx_start, int ckpt_ctx_len) {
    DSparkCkptWindow w;
    const size_t all_blocks = blocks_data_bytes / block_bytes;
    if (global_window > 0) {
        const size_t keep = static_cast<size_t>((global_window + block_tokens - 1) / block_tokens + 1);
        if (all_blocks > keep) w.skip = all_blocks - keep;
    }
    w.n_blocks = all_blocks - w.skip;
    w.ctx_start = ckpt_ctx_start + static_cast<int>(w.skip) * block_tokens;
    w.ctx_len = ckpt_ctx_len - static_cast<int>(w.skip) * block_tokens;
    return w;
}

// The copies of a checkpoint save and restore, the pinned stage buffer and the counters of the paths.
class DSparkCkptCopier {
public:
    DSparkCkptCopier() = default;
    DSparkCkptCopier(const DSparkCkptCopier&) = delete;
    DSparkCkptCopier& operator=(const DSparkCkptCopier&) = delete;

    // Save: the local rings (`ring_bytes`) and the blocks `ids` of the slab, in the order of `ids`, into
    // `out_rings` and `out_blocks`. The ring comes from the device (`ring_resident`, `d_ring`) or from the host
    // copy `ram_ring`. The caller has synchronised the stream.
    // `mask` bit 2 (kTurnFastSaveStage): through the pinned stage buffer with one synchronisation. Without the
    // bit, above the size limit of the stage buffer, or with no pinned memory: one blocking copy for the ring and
    // queued copies to pageable memory for the blocks (the path of before).
    // false: no ring source (nothing is done), or a CUDA error.
    bool save(MemoryBackend& be, cudaStream_t stream, int mask, bool ring_resident, const void* d_ring,
              const void* ram_ring, size_t ring_bytes, const uint8_t* d_slab, size_t block_bytes,
              const int32_t* ids, size_t n_blocks, std::vector<uint8_t>& out_rings,
              std::vector<uint8_t>& out_blocks) {
        if (!ring_resident && !ram_ring) return false;
        const size_t gbytes = n_blocks * block_bytes;
        bool staged = false;
        if ((mask & kTurnFastSaveStage) != 0 && stage_.ensure(be, ring_bytes + gbytes) != nullptr) {
            stage_bytes_.store(stage_.capacity());
            if (!stage_.snapshot(be, stream, ring_resident ? d_ring : nullptr, ring_bytes, d_slab, block_bytes, ids,
                                 n_blocks, ops_)) {
                return false;
            }
            const uint8_t* ring_src = ring_resident ? stage_.ring() : static_cast<const uint8_t*>(ram_ring);
            out_rings.assign(ring_src, ring_src + ring_bytes);
            const uint8_t* blk_src = stage_.blocks(ring_bytes);
            out_blocks.assign(blk_src, blk_src + gbytes);
            staged = true;
            save_stage_.fetch_add(1);
        }
        if (!staged) {
            save_plain_.fetch_add(1);
            out_rings.resize(ring_bytes);
            if (ring_resident) {
                be.copy_d2h(out_rings.data(), d_ring, ring_bytes);
            } else {
                std::memcpy(out_rings.data(), ram_ring, ring_bytes);
            }
            out_blocks.resize(gbytes);
            for (size_t i = 0; i < n_blocks; ++i) {
                ops_.copy(out_blocks.data() + i * block_bytes, d_slab + static_cast<size_t>(ids[i]) * block_bytes,
                          block_bytes, cudaMemcpyDeviceToHost, stream);
            }
            if (ops_.sync(stream) != cudaSuccess) return false;
        }
        return true;
    }

    // Restore: takes `n_blocks` block ids from the back of `free_blocks` to the end of `seq_blocks`, copies the blocks
    // skip .. skip + n_blocks - 1 of `h_blocks` (the block data of the whole checkpoint) to these blocks of the
    // slab, calls `pin_ring()` for the device ring of the sequence, copies `h_rings` (`ring_bytes`) to it and the
    // recurrent context (`f_rnn_count` values of 2 bytes; 0 = none) to `d_f_rnn`, then synchronises the stream.
    // `mask` bit 4 (kTurnFastUploadStage): the ring and the blocks go through the pinned stage buffer. Without the
    // bit, with a ring of another size, above the size limit, or with no pinned memory: queued copies from the
    // pageable memory of the checkpoint (the path of before).
    // The caller has made sure that `free_blocks` holds `n_blocks` ids. false: a CUDA error (the blocks are taken;
    // the caller releases the sequence).
    template <class PinRing>
    bool upload(MemoryBackend& be, cudaStream_t stream, int mask, const std::vector<uint8_t>& h_rings,
                size_t ring_bytes, const uint8_t* h_blocks, size_t skip, size_t n_blocks, size_t block_bytes,
                uint8_t* d_slab, std::vector<int32_t>& free_blocks, std::vector<int32_t>& seq_blocks,
                PinRing&& pin_ring, void* d_f_rnn, const uint16_t* h_f_rnn, size_t f_rnn_count) {
        const bool staged = (mask & kTurnFastUploadStage) != 0 && h_rings.size() == ring_bytes &&
                            stage_.ensure(be, ring_bytes + n_blocks * block_bytes) != nullptr;
        const size_t first = seq_blocks.size();   // 0 in the drafter (it releases the sequence before the call)
        seq_blocks.reserve(first + n_blocks);
        for (size_t i = 0; i < n_blocks; ++i) {
            const int32_t b = free_blocks.back();
            free_blocks.pop_back();
            seq_blocks.push_back(b);
            if (!staged) {
                ops_.copy(d_slab + static_cast<size_t>(b) * block_bytes, h_blocks + (skip + i) * block_bytes,
                          block_bytes, cudaMemcpyHostToDevice, stream);
            }
        }
        void* d_ring = pin_ring();
        bool copies_ok = true;
        if (staged) {
            stage_bytes_.store(stage_.capacity());
            upload_stage_.fetch_add(1);
            copies_ok = stage_.upload(be, stream, d_ring, h_rings.data(), ring_bytes, d_slab, block_bytes,
                                      seq_blocks.data() + first, n_blocks, h_blocks + skip * block_bytes, ops_);
        } else {
            upload_plain_.fetch_add(1);
            ops_.copy(d_ring, h_rings.data(), ring_bytes, cudaMemcpyHostToDevice, stream);
        }
        if (f_rnn_count > 0) {
            ops_.copy(d_f_rnn, h_f_rnn, f_rnn_count * sizeof(uint16_t), cudaMemcpyHostToDevice, stream);
        }
        return ops_.sync(stream) == cudaSuccess && copies_ok;
    }

    void release(MemoryBackend& be) { stage_.release(be); }

    // Counters (any thread).
    uint64_t save_stage() const { return save_stage_.load(); }
    uint64_t save_plain() const { return save_plain_.load(); }
    uint64_t upload_stage() const { return upload_stage_.load(); }
    uint64_t upload_plain() const { return upload_plain_.load(); }
    uint64_t stage_allocs() const { return stage_.allocs(); }
    uint64_t stage_bytes() const { return stage_bytes_.load(); }   // size of the stage buffer at its last use

    // Tests only: the CUDA calls of the copies (fault injection).
    void set_ops(const DSparkCkptOps& ops) { ops_ = ops; }

private:
    DSparkCkptStage stage_;
    DSparkCkptOps ops_;
    std::atomic<uint64_t> save_stage_{0}, save_plain_{0}, upload_stage_{0}, upload_plain_{0}, stage_bytes_{0};
};

}  // namespace ink4060
