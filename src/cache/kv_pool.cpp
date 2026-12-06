#include "cache/kv_pool.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace ink4060 {

namespace {

void* aligned_alloc_bytes(size_t alignment, size_t bytes) {
    if (bytes == 0) return nullptr;
    const size_t padded = ((bytes + alignment - 1) / alignment) * alignment;
#if defined(_WIN32)
    return _aligned_malloc(padded, alignment);
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, padded) != 0) return nullptr;
    return p;
#endif
}

void aligned_free_bytes(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

}  // namespace

void* HostMemoryBackend::alloc_vram(size_t bytes) { return aligned_alloc_bytes(64, bytes); }
void HostMemoryBackend::free_vram(void* ptr) { aligned_free_bytes(ptr); }
void* HostMemoryBackend::alloc_pinned_ram(size_t bytes) { return aligned_alloc_bytes(64, bytes); }
void HostMemoryBackend::free_pinned_ram(void* ptr) { aligned_free_bytes(ptr); }
void HostMemoryBackend::copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) {
    if (bytes > 0) std::memcpy(dst_ram, src_vram, bytes);
}
void HostMemoryBackend::copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) {
    if (bytes > 0) std::memcpy(dst_vram, src_ram, bytes);
}
void HostMemoryBackend::copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) {
    if (bytes > 0) std::memcpy(dst_vram, src_vram, bytes);
}
void HostMemoryBackend::zero_vram(void* ptr, size_t bytes) {
    if (bytes > 0) std::memset(ptr, 0, bytes);
}

DynamicKvPool::DynamicKvPool(const KvLayout& layout,
                             size_t vram_global_kv_budget_bytes,
                             size_t max_active_local_slots,
                             std::shared_ptr<MemoryBackend> backend,
                             size_t host_global_kv_budget_bytes)
    : layout_(layout), backend_(std::move(backend)) {
    block_bytes_ = layout_.global_block_bytes();
    if (block_bytes_ == 0) {
        throw std::invalid_argument("DynamicKvPool: block_bytes_ is 0");
    }
    vram_blocks_ = vram_global_kv_budget_bytes / block_bytes_;
    host_blocks_ = host_global_kv_budget_bytes / block_bytes_;
    total_blocks_ = vram_blocks_ + host_blocks_;
    if (vram_blocks_ == 0) {
        throw std::invalid_argument("DynamicKvPool: vram_global_kv_budget_bytes too small for even 1 KV block");
    }

    const size_t total_vram_bytes = vram_blocks_ * block_bytes_;
    vram_global_slab_ = static_cast<uint8_t*>(backend_->alloc_vram(total_vram_bytes));
    if (!vram_global_slab_) {
        throw std::bad_alloc();
    }

    if (host_blocks_ > 0) {
        const size_t total_host_bytes = host_blocks_ * block_bytes_;
        host_global_slab_ = static_cast<uint8_t*>(backend_->alloc_mapped_ram(total_host_bytes));
        if (!host_global_slab_) {
            backend_->free_vram(vram_global_slab_);
            vram_global_slab_ = nullptr;
            throw std::bad_alloc();
        }
        host_global_dev_slab_ = static_cast<uint8_t*>(backend_->mapped_device_ptr(host_global_slab_));
    }

    refcounts_.assign(total_blocks_, 0);
    free_blocks_.reserve(vram_blocks_);
    for (size_t i = vram_blocks_; i > 0; --i) {
        free_blocks_.push_back(static_cast<BlockId>(i - 1));
    }
    free_host_blocks_.reserve(host_blocks_);
    for (size_t i = host_blocks_; i > 0; --i) {
        free_host_blocks_.push_back(static_cast<BlockId>(vram_blocks_ + i - 1));
    }

    local_slots_.resize(max_active_local_slots);
    local_slot_in_use_.assign(max_active_local_slots, false);
    phys_slot_owner_vslot_.assign(max_active_local_slots, -1);
    const size_t swa_bytes = layout_.local_ring_full_bytes();
    const size_t conv_bytes = layout_.conv_state_bytes;
    local_slot_bytes_ = swa_bytes + 2 * conv_bytes;

    for (size_t i = 0; i < max_active_local_slots; ++i) {
        local_slots_[i].slot_id = static_cast<int>(i);
        local_slots_[i].swa_rings_vram = backend_->alloc_vram(swa_bytes);
        local_slots_[i].conv_state_vram = backend_->alloc_vram(conv_bytes);
        local_slots_[i].conv_backup_vram = backend_->alloc_vram(conv_bytes);
        if (!local_slots_[i].swa_rings_vram || !local_slots_[i].conv_state_vram || !local_slots_[i].conv_backup_vram) {
            for (size_t j = 0; j <= i; ++j) {
                backend_->free_vram(local_slots_[j].swa_rings_vram);
                backend_->free_vram(local_slots_[j].conv_state_vram);
                backend_->free_vram(local_slots_[j].conv_backup_vram);
                local_slots_[j].swa_rings_vram = nullptr;
                local_slots_[j].conv_state_vram = nullptr;
                local_slots_[j].conv_backup_vram = nullptr;
            }
            backend_->free_vram(vram_global_slab_);
            vram_global_slab_ = nullptr;
            backend_->free_mapped_ram(host_global_slab_);
            host_global_slab_ = nullptr;
            host_global_dev_slab_ = nullptr;
            throw std::bad_alloc();
        }
        backend_->zero_vram(local_slots_[i].swa_rings_vram, swa_bytes);
        backend_->zero_vram(local_slots_[i].conv_state_vram, conv_bytes);
        backend_->zero_vram(local_slots_[i].conv_backup_vram, conv_bytes);
    }
}

DynamicKvPool::~DynamicKvPool() {
    for (auto& vs : virtual_slots_) {
        if (vs.ram_swa) backend_->free_cold_host_ram(vs.ram_swa);
        if (vs.ram_conv) backend_->free_cold_host_ram(vs.ram_conv);
    }
    for (auto& s : local_slots_) {
        backend_->free_vram(s.swa_rings_vram);
        backend_->free_vram(s.conv_state_vram);
        backend_->free_vram(s.conv_backup_vram);
    }
    backend_->free_vram(vram_global_slab_);
    backend_->free_mapped_ram(host_global_slab_);
}

BlockId DynamicKvPool::alloc_vram_only_block() {
    std::lock_guard<std::mutex> lk(mu_);
    if (free_blocks_.empty()) return kInvalidBlock;
    const BlockId id = free_blocks_.back();
    free_blocks_.pop_back();
    refcounts_[static_cast<size_t>(id)] = 1;
    return id;
}

BlockId DynamicKvPool::alloc_host_only_block() {
    std::lock_guard<std::mutex> lk(mu_);
    if (free_host_blocks_.empty()) return kInvalidBlock;
    const BlockId id = free_host_blocks_.back();
    free_host_blocks_.pop_back();
    refcounts_[static_cast<size_t>(id)] = 1;
    return id;
}

BlockId DynamicKvPool::alloc_vram_block() {
    std::lock_guard<std::mutex> lk(mu_);
    BlockId id = kInvalidBlock;
    if (!free_blocks_.empty()) {
        id = free_blocks_.back();
        free_blocks_.pop_back();
    } else if (!free_host_blocks_.empty()) {
        id = free_host_blocks_.back();
        free_host_blocks_.pop_back();
    } else {
        return kInvalidBlock;
    }
    refcounts_[static_cast<size_t>(id)] = 1;
    return id;
}

void DynamicKvPool::retain_vram_block(BlockId id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    if (refcounts_[static_cast<size_t>(id)] <= 0) {
        throw std::logic_error("DynamicKvPool: retaining a free block");
    }
    ++refcounts_[static_cast<size_t>(id)];
}

void DynamicKvPool::release_vram_block(BlockId id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    auto& rc = refcounts_[static_cast<size_t>(id)];
    if (rc <= 0) {
        throw std::logic_error("DynamicKvPool: double release of block");
    }
    if (--rc == 0) {
        if (static_cast<size_t>(id) < vram_blocks_) {
            free_blocks_.push_back(id);
        } else {
            free_host_blocks_.push_back(id);
        }
    }
}

int32_t DynamicKvPool::block_refcount(BlockId id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return 0;
    return refcounts_[static_cast<size_t>(id)];
}

void* DynamicKvPool::vram_block_ptr(BlockId id) const {
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return nullptr;
    if (static_cast<size_t>(id) < vram_blocks_) {
        return vram_global_slab_ + static_cast<size_t>(id) * block_bytes_;
    }
    return host_global_slab_ + (static_cast<size_t>(id) - vram_blocks_) * block_bytes_;
}

void DynamicKvPool::copy_block_to_ram(void* dst_ram, BlockId id) const {
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    if (static_cast<size_t>(id) < vram_blocks_) {
        backend_->copy_d2h(dst_ram, vram_global_slab_ + static_cast<size_t>(id) * block_bytes_, block_bytes_);
    } else {
        // Synchronize GPU stream before reading GPU-written mapped host KV block on CPU
        backend_->sync();
        std::memcpy(dst_ram, host_global_slab_ + (static_cast<size_t>(id) - vram_blocks_) * block_bytes_, block_bytes_);
    }
}

void DynamicKvPool::copy_ram_to_block(BlockId id, const void* src_ram) const {
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    if (static_cast<size_t>(id) < vram_blocks_) {
        backend_->copy_h2d(vram_global_slab_ + static_cast<size_t>(id) * block_bytes_, src_ram, block_bytes_);
    } else {
        // Synchronize GPU stream before overwriting mapped host KV block on CPU
        backend_->sync();
        std::memcpy(host_global_slab_ + (static_cast<size_t>(id) - vram_blocks_) * block_bytes_, src_ram, block_bytes_);
    }
}

void DynamicKvPool::copy_block_to_ram_async(void* dst_ram, BlockId id) const {
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    if (static_cast<size_t>(id) < vram_blocks_) {
        backend_->copy_d2h_async(dst_ram, vram_global_slab_ + static_cast<size_t>(id) * block_bytes_, block_bytes_);
    } else {
        backend_->sync();
        std::memcpy(dst_ram, host_global_slab_ + (static_cast<size_t>(id) - vram_blocks_) * block_bytes_, block_bytes_);
    }
}

void DynamicKvPool::copy_ram_to_block_async(BlockId id, const void* src_ram) const {
    if (id < 0 || static_cast<size_t>(id) >= total_blocks_) return;
    if (static_cast<size_t>(id) < vram_blocks_) {
        backend_->copy_h2d_async(vram_global_slab_ + static_cast<size_t>(id) * block_bytes_, src_ram, block_bytes_);
    } else {
        backend_->sync();
        std::memcpy(host_global_slab_ + (static_cast<size_t>(id) - vram_blocks_) * block_bytes_, src_ram, block_bytes_);
    }
}

int DynamicKvPool::acquire_local_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < local_slot_in_use_.size(); ++i) {
        if (!local_slot_in_use_[i]) {
            local_slot_in_use_[i] = true;
            local_slots_[i].current_pos = 0;
            backend_->zero_vram(local_slots_[i].swa_rings_vram, layout_.local_ring_full_bytes());
            backend_->zero_vram(local_slots_[i].conv_state_vram, layout_.conv_state_bytes);
            return static_cast<int>(i);
        }
    }
    return -1;
}

void DynamicKvPool::release_local_slot(int slot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= local_slot_in_use_.size()) return;
    local_slot_in_use_[static_cast<size_t>(slot_id)] = false;
    local_slots_[static_cast<size_t>(slot_id)].current_pos = 0;
}

ActiveLocalSlot* DynamicKvPool::local_slot(int slot_id) {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= local_slots_.size()) return nullptr;
    return &local_slots_[static_cast<size_t>(slot_id)];
}

const ActiveLocalSlot* DynamicKvPool::local_slot(int slot_id) const {
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= local_slots_.size()) return nullptr;
    return &local_slots_[static_cast<size_t>(slot_id)];
}

void DynamicKvPool::backup_conv_state(int slot_id) {
    auto* s = local_slot(slot_id);
    if (!s) return;
    backend_->copy_d2d(s->conv_backup_vram, s->conv_state_vram, layout_.conv_state_bytes);
}

void DynamicKvPool::restore_conv_state(int slot_id) {
    auto* s = local_slot(slot_id);
    if (!s) return;
    backend_->copy_d2d(s->conv_state_vram, s->conv_backup_vram, layout_.conv_state_bytes);
}

int DynamicKvPool::acquire_virtual_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    int vid = -1;
    for (size_t i = 0; i < virtual_slots_.size(); ++i) {
        if (!virtual_slots_[i].in_use) {
            vid = static_cast<int>(i);
            break;
        }
    }
    if (vid < 0) {
        vid = static_cast<int>(virtual_slots_.size());
        virtual_slots_.emplace_back();
    }
    VirtualSlotState& vs = virtual_slots_[static_cast<size_t>(vid)];
    vs = VirtualSlotState{};
    vs.in_use = true;
    vs.last_use_tick = ++vslot_clock_;

    // Opportunistically bind to a free resident VRAM slot if one is available right now.
    for (size_t i = 0; i < local_slot_in_use_.size(); ++i) {
        if (!local_slot_in_use_[i]) {
            local_slot_in_use_[i] = true;
            phys_slot_owner_vslot_[i] = vid;
            vs.bound_phys_slot = static_cast<int>(i);
            local_slots_[i].current_pos = 0;
            backend_->zero_vram(local_slots_[i].swa_rings_vram, layout_.local_ring_full_bytes());
            backend_->zero_vram(local_slots_[i].conv_state_vram, layout_.conv_state_bytes);
            break;
        }
    }
    return vid;
}

void DynamicKvPool::evict_phys_slot_locked(int phys_slot) {
    const int owner_vid = phys_slot_owner_vslot_[static_cast<size_t>(phys_slot)];
    if (owner_vid < 0) return;
    VirtualSlotState& vs = virtual_slots_[static_cast<size_t>(owner_vid)];
    ActiveLocalSlot& ps = local_slots_[static_cast<size_t>(phys_slot)];
    vs.current_pos = ps.current_pos;

    const int tail_len = (vs.current_pos > layout_.sliding_window) ? layout_.sliding_window : vs.current_pos;
    const size_t swa_bytes = layout_.local_ring_bytes_for_len(tail_len);
    const size_t conv_bytes = layout_.conv_state_bytes;

    if (vs.ram_swa) {
        backend_->free_cold_host_ram(vs.ram_swa);
        vslot_ram_bytes_ -= vs.saved_swa_bytes;
        vs.ram_swa = nullptr;
        vs.saved_swa_bytes = 0;
        vs.saved_swa_len = 0;
    }
    if (vs.ram_conv) {
        backend_->free_cold_host_ram(vs.ram_conv);
        vslot_ram_bytes_ -= conv_bytes;
        vs.ram_conv = nullptr;
    }

    if (vs.current_pos > 0) {
        vs.ram_conv = backend_->alloc_cold_host_ram(conv_bytes);
        if (!vs.ram_conv) throw std::bad_alloc();
        vslot_ram_bytes_ += conv_bytes;
        backend_->copy_d2h(vs.ram_conv, ps.conv_state_vram, conv_bytes);

        if (swa_bytes > 0) {
            vs.ram_swa = backend_->alloc_cold_host_ram(swa_bytes);
            if (!vs.ram_swa) throw std::bad_alloc();
            vs.saved_swa_len = tail_len;
            vs.saved_swa_bytes = swa_bytes;
            vslot_ram_bytes_ += swa_bytes;
            if (tail_len == layout_.sliding_window) {
                backend_->copy_d2h(vs.ram_swa, ps.swa_rings_vram, swa_bytes);
            } else {
                const size_t tok_bytes = layout_.bytes_per_token_per_visit();
                const size_t copy_per_visit = static_cast<size_t>(tail_len) * tok_bytes;
                const size_t src_stride = static_cast<size_t>(layout_.sliding_window) * tok_bytes;
                const auto* src_base = static_cast<const uint8_t*>(ps.swa_rings_vram);
                auto* dst_base = static_cast<uint8_t*>(vs.ram_swa);
                for (int lv = 0; lv < layout_.num_local_visits; ++lv) {
                    backend_->copy_d2h(dst_base + static_cast<size_t>(lv) * copy_per_visit,
                                       src_base + static_cast<size_t>(lv) * src_stride,
                                       copy_per_visit);
                }
            }
        }
    }

    vs.bound_phys_slot = -1;
    phys_slot_owner_vslot_[static_cast<size_t>(phys_slot)] = -1;
    local_slot_in_use_[static_cast<size_t>(phys_slot)] = false;
    ps.current_pos = 0;
}

int DynamicKvPool::bound_phys_slot(int vslot_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (vslot_id < 0 || static_cast<size_t>(vslot_id) >= virtual_slots_.size()) return -1;
    const VirtualSlotState& vs = virtual_slots_[static_cast<size_t>(vslot_id)];
    return vs.in_use ? vs.bound_phys_slot : -1;
}

ActiveLocalSlot* DynamicKvPool::pin_virtual_slot(int vslot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (vslot_id < 0 || static_cast<size_t>(vslot_id) >= virtual_slots_.size()) return nullptr;
    VirtualSlotState& vs = virtual_slots_[static_cast<size_t>(vslot_id)];
    if (!vs.in_use) return nullptr;

    vs.last_use_tick = ++vslot_clock_;
    if (vs.bound_phys_slot >= 0) {
        return &local_slots_[static_cast<size_t>(vs.bound_phys_slot)];
    }

    // Find a free physical VRAM slot first; otherwise evict the LRU virtual-owned VRAM slot to pinned RAM.
    int chosen_phys = -1;
    for (size_t i = 0; i < local_slot_in_use_.size(); ++i) {
        if (!local_slot_in_use_[i]) {
            chosen_phys = static_cast<int>(i);
            break;
        }
    }
    if (chosen_phys < 0) {
        uint64_t oldest_tick = UINT64_MAX;
        for (size_t i = 0; i < phys_slot_owner_vslot_.size(); ++i) {
            const int ov = phys_slot_owner_vslot_[i];
            if (ov >= 0 && virtual_slots_[static_cast<size_t>(ov)].last_use_tick < oldest_tick) {
                oldest_tick = virtual_slots_[static_cast<size_t>(ov)].last_use_tick;
                chosen_phys = static_cast<int>(i);
            }
        }
        if (chosen_phys < 0) return nullptr;  // all physical slots locked by legacy acquire_local_slot()
        evict_phys_slot_locked(chosen_phys);
        ++vslot_swaps_;
    }

    ActiveLocalSlot& ps = local_slots_[static_cast<size_t>(chosen_phys)];
    local_slot_in_use_[static_cast<size_t>(chosen_phys)] = true;
    phys_slot_owner_vslot_[static_cast<size_t>(chosen_phys)] = vslot_id;
    vs.bound_phys_slot = chosen_phys;
    ps.current_pos = vs.current_pos;

    const size_t conv_bytes = layout_.conv_state_bytes;
    if (vs.ram_conv) {
        backend_->copy_h2d(ps.conv_state_vram, vs.ram_conv, conv_bytes);
        backend_->free_cold_host_ram(vs.ram_conv);
        vslot_ram_bytes_ -= conv_bytes;
        vs.ram_conv = nullptr;
    } else {
        backend_->zero_vram(ps.conv_state_vram, conv_bytes);
    }

    if (vs.ram_swa && vs.saved_swa_len > 0) {
        if (vs.saved_swa_len == layout_.sliding_window) {
            backend_->copy_h2d(ps.swa_rings_vram, vs.ram_swa, vs.saved_swa_bytes);
        } else {
            const size_t tok_bytes = layout_.bytes_per_token_per_visit();
            const size_t copy_per_visit = static_cast<size_t>(vs.saved_swa_len) * tok_bytes;
            const size_t dst_stride = static_cast<size_t>(layout_.sliding_window) * tok_bytes;
            const auto* src_base = static_cast<const uint8_t*>(vs.ram_swa);
            auto* dst_base = static_cast<uint8_t*>(ps.swa_rings_vram);
            for (int lv = 0; lv < layout_.num_local_visits; ++lv) {
                backend_->copy_h2d(dst_base + static_cast<size_t>(lv) * dst_stride,
                                   src_base + static_cast<size_t>(lv) * copy_per_visit,
                                   copy_per_visit);
            }
        }
        backend_->free_cold_host_ram(vs.ram_swa);
        vslot_ram_bytes_ -= vs.saved_swa_bytes;
        vs.ram_swa = nullptr;
        vs.saved_swa_bytes = 0;
        vs.saved_swa_len = 0;
    } else {
        backend_->zero_vram(ps.swa_rings_vram, layout_.local_ring_full_bytes());
    }

    return &ps;
}

void DynamicKvPool::release_virtual_slot(int vslot_id) {
    std::lock_guard<std::mutex> lk(mu_);
    if (vslot_id < 0 || static_cast<size_t>(vslot_id) >= virtual_slots_.size()) return;
    VirtualSlotState& vs = virtual_slots_[static_cast<size_t>(vslot_id)];
    if (!vs.in_use) return;
    if (vs.bound_phys_slot >= 0) {
        const size_t pi = static_cast<size_t>(vs.bound_phys_slot);
        if (phys_slot_owner_vslot_[pi] == vslot_id) {
            phys_slot_owner_vslot_[pi] = -1;
            local_slot_in_use_[pi] = false;
            local_slots_[pi].current_pos = 0;
        }
        vs.bound_phys_slot = -1;
    }
    if (vs.ram_swa) {
        backend_->free_cold_host_ram(vs.ram_swa);
        vslot_ram_bytes_ -= vs.saved_swa_bytes;
        vs.ram_swa = nullptr;
        vs.saved_swa_bytes = 0;
        vs.saved_swa_len = 0;
    }
    if (vs.ram_conv) {
        backend_->free_cold_host_ram(vs.ram_conv);
        vslot_ram_bytes_ -= layout_.conv_state_bytes;
        vs.ram_conv = nullptr;
    }
    vs.in_use = false;
    vs.current_pos = 0;
}

KvPoolStats DynamicKvPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    KvPoolStats st{};
    st.total_vram_blocks = vram_blocks_;
    st.free_vram_blocks = free_blocks_.size();
    st.used_vram_blocks = vram_blocks_ - free_blocks_.size();
    st.total_vram_bytes = vram_blocks_ * block_bytes_;
    st.total_host_blocks = host_blocks_;
    st.free_host_blocks = free_host_blocks_.size();
    st.used_host_blocks = host_blocks_ - free_host_blocks_.size();
    st.total_host_bytes = host_blocks_ * block_bytes_;
    st.max_local_slots = local_slots_.size();
    for (bool u : local_slot_in_use_) {
        if (u) ++st.active_local_slots;
    }
    for (const auto& vs : virtual_slots_) {
        if (vs.in_use) ++st.active_virtual_slots;
    }
    st.virtual_slot_ram_bytes = vslot_ram_bytes_;
    st.virtual_slot_swaps = vslot_swaps_;
    st.global_block_bytes = block_bytes_;
    st.local_slot_bytes = local_slot_bytes_;
    return st;
}

ActiveLocalSlot* SequenceKvState::pin_active_slot(DynamicKvPool& pool) {
    if (virtual_slot_id >= 0) {
        ActiveLocalSlot* s = pool.pin_virtual_slot(virtual_slot_id);
        local_slot_id = s ? s->slot_id : -1;
        return s;
    }
    return pool.local_slot(local_slot_id);
}

bool SequenceKvState::ensure_capacity(DynamicKvPool& pool, int target_tokens) {
    if (target_tokens <= 0) return true;
    const size_t needed_blocks =
        static_cast<size_t>((target_tokens + kKvBlockTokens - 1) / kKvBlockTokens);
    while (global_blocks.size() < needed_blocks) {
        BlockId b = pool.alloc_vram_block();
        if (b == kInvalidBlock) return false;
        global_blocks.push_back(b);
    }
    return true;
}

void SequenceKvState::rewind_to(DynamicKvPool& pool, int new_tokens) {
    if (new_tokens < 0) new_tokens = 0;
    if (new_tokens >= num_tokens) return;
    const size_t keep_blocks =
        static_cast<size_t>((new_tokens + kKvBlockTokens - 1) / kKvBlockTokens);
    while (global_blocks.size() > keep_blocks) {
        pool.release_vram_block(global_blocks.back());
        global_blocks.pop_back();
    }
    num_tokens = new_tokens;
    if (auto* slot = pin_active_slot(pool)) {
        slot->current_pos = new_tokens;
    }
}

void SequenceKvState::release_all(DynamicKvPool& pool) {
    for (BlockId b : global_blocks) {
        pool.release_vram_block(b);
    }
    global_blocks.clear();
    if (virtual_slot_id >= 0) {
        pool.release_virtual_slot(virtual_slot_id);
        virtual_slot_id = -1;
        local_slot_id = -1;
    } else if (local_slot_id >= 0) {
        pool.release_local_slot(local_slot_id);
        local_slot_id = -1;
    }
    num_tokens = 0;
}

}  // namespace ink4060
