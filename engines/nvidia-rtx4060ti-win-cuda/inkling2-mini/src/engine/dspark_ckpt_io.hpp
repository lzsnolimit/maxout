#pragma once

// Pinned stage buffer of the drafter prefix checkpoint (INK4060_TURN_FAST bits 2 and 4).
// A checkpoint is the local rings of one sequence plus its layer-1 KV blocks (16 tokens each, any place in the
// slab). The copies of before went block by block between the device and pageable host memory; each such copy is
// a blocking call. Through one pinned buffer the copies are queued and completed with one synchronisation.
// The bytes that reach the host (save) and the device (upload) are the bytes of the copies of before.
// tests/test_turn_fast.cu covers this file.

#include "cache/kv_pool.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ink4060 {

// The CUDA calls of the checkpoint copies. The default is the CUDA runtime; a test gives functions that fail.
struct DSparkCkptOps {
    static cudaError_t cuda_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
        return cudaMemcpyAsync(dst, src, bytes, kind, stream);
    }
    static cudaError_t cuda_sync(cudaStream_t stream) { return cudaStreamSynchronize(stream); }
    cudaError_t (*copy)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) = &cuda_copy;   // queued copy
    cudaError_t (*sync)(cudaStream_t) = &cuda_sync;
};

class DSparkCkptStage {
public:
    DSparkCkptStage() = default;
    DSparkCkptStage(const DSparkCkptStage&) = delete;
    DSparkCkptStage& operator=(const DSparkCkptStage&) = delete;

    // The largest buffer. A checkpoint above it (a drafter with no KV window and a context above about 56K
    // tokens) uses the copies of before.
    static constexpr size_t kMaxBytes = 72ULL * 1024ULL * 1024ULL;

    // A buffer of `bytes` or more. It is kept; when it must grow, the new size is `bytes` in steps of 4 MiB or
    // two times the old size (the larger; at most kMaxBytes), so a context that grows turn by turn gives few
    // allocations. nullptr: `bytes` is above kMaxBytes, or there is no pinned memory.
    uint8_t* ensure(MemoryBackend& be, size_t bytes) {
        if (bytes <= cap_ && buf_) return buf_;
        if (bytes > kMaxBytes) return nullptr;
        constexpr size_t kStep = 4ULL * 1024ULL * 1024ULL;
        size_t want = (bytes + kStep - 1) / kStep * kStep;
        if (want < 2 * cap_) want = 2 * cap_;
        if (want > kMaxBytes) want = kMaxBytes;
        auto* nb = static_cast<uint8_t*>(be.alloc_pinned_ram(want));
        if (!nb) return nullptr;
        be.free_pinned_ram(buf_);
        buf_ = nb;
        cap_ = want;
        allocs_.fetch_add(1);
        return buf_;
    }

    void release(MemoryBackend& be) {
        be.free_pinned_ram(buf_);
        buf_ = nullptr;
        cap_ = 0;
    }

    size_t capacity() const { return cap_; }
    uint64_t allocs() const { return allocs_.load(); }   // any thread
    // After snapshot(): the ring bytes, then the blocks in the order of `ids`.
    const uint8_t* ring() const { return buf_; }
    const uint8_t* blocks(size_t ring_bytes) const { return buf_ + ring_bytes; }

    // Device -> stage buffer: the ring (d_ring == nullptr: no ring copy; its place in the buffer stays) and the
    // blocks `ids` of the slab, one synchronisation. false: no buffer or a CUDA error.
    bool snapshot(MemoryBackend& be, cudaStream_t stream, const void* d_ring, size_t ring_bytes,
                  const uint8_t* d_slab, size_t block_bytes, const int32_t* ids, size_t n,
                  const DSparkCkptOps& ops = DSparkCkptOps{}) {
        uint8_t* s = ensure(be, ring_bytes + n * block_bytes);
        if (!s) return false;
        bool ok = true;
        if (d_ring && ring_bytes > 0) {
            ok = ops.copy(s, d_ring, ring_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        }
        for (size_t i = 0; ok && i < n; ++i) {
            ok = ops.copy(s + ring_bytes + i * block_bytes, d_slab + static_cast<size_t>(ids[i]) * block_bytes,
                          block_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        }
        // The synchronisation also when a copy call failed: no queued copy may write the buffer after the return.
        return (ops.sync(stream) == cudaSuccess) && ok;
    }

    // Host -> stage buffer -> device: the ring and the blocks `ids` of the slab (h_blocks holds them in the order
    // of `ids`). The copies are queued; the caller must synchronise the stream before the next use of this
    // object. false: no buffer or a CUDA error (the caller synchronises as after a good call).
    bool upload(MemoryBackend& be, cudaStream_t stream, void* d_ring, const uint8_t* h_ring, size_t ring_bytes,
                uint8_t* d_slab, size_t block_bytes, const int32_t* ids, size_t n, const uint8_t* h_blocks,
                const DSparkCkptOps& ops = DSparkCkptOps{}) {
        uint8_t* s = ensure(be, ring_bytes + n * block_bytes);
        if (!s) return false;
        if (ring_bytes > 0) std::memcpy(s, h_ring, ring_bytes);
        if (n > 0) std::memcpy(s + ring_bytes, h_blocks, n * block_bytes);
        bool ok = true;
        for (size_t i = 0; ok && i < n; ++i) {
            ok = ops.copy(d_slab + static_cast<size_t>(ids[i]) * block_bytes, s + ring_bytes + i * block_bytes,
                          block_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        }
        if (ok && ring_bytes > 0) {
            ok = ops.copy(d_ring, s, ring_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        }
        return ok;
    }

private:
    uint8_t* buf_ = nullptr;
    size_t cap_ = 0;
    std::atomic<uint64_t> allocs_{0};
};

}  // namespace ink4060
