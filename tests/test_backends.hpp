#pragma once

// Memory backends for the CPU tests of the cache.

#include "cache/kv_pool.hpp"

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace ink4060 {

// A host-memory backend whose asynchronous copies are queued and done at the next synchronisation, as a CUDA
// stream does them. Until then the destination holds 0xEE bytes, so a reader that does not wait for the
// synchronisation gets wrong data, and a copy whose source block was given to another owner before the
// synchronisation copies the bytes of that owner. `errors` counts frees of a buffer that a queued copy uses.
class DeferredCopyBackend final : public MemoryBackend {
public:
    void* alloc_vram(size_t bytes) override { return host_.alloc_vram(bytes); }
    void free_vram(void* ptr) override { host_.free_vram(ptr); }
    void* alloc_pinned_ram(size_t bytes) override {
        if (fail_pinned_bytes != 0 && bytes == fail_pinned_bytes) return nullptr;
        void* p = host_.alloc_pinned_ram(bytes);
        if (p) pinned_[p] = bytes;
        ++pinned_allocs;
        return p;
    }
    void free_pinned_ram(void* ptr) override {
        if (!ptr) return;
        const auto it = pinned_.find(ptr);
        const size_t bytes = (it != pinned_.end()) ? it->second : 0;
        const auto* lo = static_cast<const uint8_t*>(ptr);
        for (const Copy& c : queue_) {
            const auto* d = static_cast<const uint8_t*>(c.dst);
            const auto* s = static_cast<const uint8_t*>(c.src);
            if ((d >= lo && d < lo + bytes) || (s >= lo && s < lo + bytes)) ++errors;
        }
        if (it != pinned_.end()) pinned_.erase(it);
        ++pinned_frees;
        host_.free_pinned_ram(ptr);
    }
    void copy_d2h(void* dst, const void* src, size_t bytes) override {
        sync();
        std::memcpy(dst, src, bytes);
    }
    void copy_h2d(void* dst, const void* src, size_t bytes) override {
        sync();
        std::memcpy(dst, src, bytes);
    }
    void copy_d2h_async(void* dst, const void* src, size_t bytes) override { push(dst, src, bytes); }
    void copy_h2d_async(void* dst, const void* src, size_t bytes) override { push(dst, src, bytes); }
    void copy_d2d(void* dst, const void* src, size_t bytes) override {
        sync();
        std::memmove(dst, src, bytes);
    }
    void zero_vram(void* ptr, size_t bytes) override {
        sync();
        std::memset(ptr, 0, bytes);
    }
    void sync() override {
        ++syncs;
        for (const Copy& c : queue_) std::memcpy(c.dst, c.src, c.bytes);
        queue_.clear();
    }

    size_t queued() const { return queue_.size(); }
    uint64_t errors = 0;
    uint64_t syncs = 0;
    uint64_t async_copies = 0;
    uint64_t pinned_allocs = 0;
    uint64_t pinned_frees = 0;
    size_t fail_pinned_bytes = 0;  // alloc_pinned_ram of exactly this size fails (0 = none)

private:
    struct Copy {
        void* dst;
        const void* src;
        size_t bytes;
    };
    void push(void* dst, const void* src, size_t bytes) {
        std::memset(dst, 0xEE, bytes);
        queue_.push_back(Copy{dst, src, bytes});
        ++async_copies;
    }
    HostMemoryBackend host_;
    std::vector<Copy> queue_;
    std::unordered_map<void*, size_t> pinned_;
};

}  // namespace ink4060
