#pragma once

#include "core/config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ink4060 {

constexpr int kKvBlockTokens = 16;
constexpr int kKvScaleGroup = 32;  // 1 FP16 scale per 32 dims (4 scales per 128-dim head)

using BlockId = int32_t;
constexpr BlockId kInvalidBlock = -1;

// Exact k8v4 / k4v4 byte geometry for Inkling-2-Mini (8 KV heads, 128 head_dim):
// k8v4: K int8 (1024B) + K fp16 sc (64B) + V int4 (512B) + V fp16 sc (64B) = 1664 B/tok/visit -> 13.0 KiB/tok (128K = 1.625 GiB)
// k4v4: K int4 ( 512B) + K fp16 sc (64B) + V int4 (512B) + V fp16 sc (64B) = 1152 B/tok/visit ->  9.0 KiB/tok (200K = 1.758 GiB!)
struct KvLayout {
    int num_global_visits = 8;
    int num_local_visits = 40;
    int kv_heads = 8;
    int head_dim = 128;
    int sliding_window = 1024;
    int block_tokens = kKvBlockTokens;
    size_t conv_state_bytes = 0;
    bool k4v4 = false;          // local SWA rings format (and global paged KV unless global_k3v3)
    bool global_k3v3 = false;   // global paged KV: Hadamard-rotated K/V 3-bit codes + E4M3 group-32 scales (104 B/head/tok)
    bool local_bf16 = false;    // Metal M4 Pro: uncompressed BF16 local SWA rings (512 B/head/tok, decoupled from global KV)

    // Format code passed to the KV kernels: bit 0 = k4v4, bit 1 = global k3v3, bit 2 = local BF16 SWA.
    int kernel_code() const { return (k4v4 ? 1 : 0) | (global_k3v3 ? 2 : 0) | (local_bf16 ? 4 : 0); }
    const char* label() const {
        if (local_bf16) {
            if (global_k3v3) return "bf16swa+g3";
            return k4v4 ? "bf16swa+k4v4" : "bf16swa+k8v4";
        }
        if (global_k3v3) return k4v4 ? "k4v4-g3" : "k8v4-g3";
        return k4v4 ? "k4v4" : "k8v4";
    }

    size_t bytes_per_head_per_token() const {
        if (local_bf16) return static_cast<size_t>(head_dim) * 4ULL;  // [K: head_dim bf16][V: head_dim bf16] = 512 B
        return k4v4 ? 144ULL : 208ULL;
    }

    size_t bytes_per_token_per_visit() const {
        if (local_bf16) return static_cast<size_t>(kv_heads) * bytes_per_head_per_token();
        const size_t elems = static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim);
        const size_t groups = elems / kKvScaleGroup;
        const size_t k_bytes = (k4v4 ? (elems / 2) : elems) + groups * sizeof(uint16_t);
        const size_t v_bytes = (elems / 2) + groups * sizeof(uint16_t);
        return k_bytes + v_bytes;
    }

    // Global paged KV bytes per token per visit (decoupled from local_bf16):
    // k3v3 = per head K lo2 32 + K hi1 16 + V lo2 32 + V hi1 16 + 4 K and 4 V E4M3 scales = 104 B.
    size_t global_bytes_per_token_per_visit() const {
        if (global_k3v3) return static_cast<size_t>(kv_heads) * 104ULL;
        const size_t elems = static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim);
        const size_t groups = elems / kKvScaleGroup;
        const size_t k_bytes = (k4v4 ? (elems / 2) : elems) + groups * sizeof(uint16_t);
        const size_t v_bytes = (elems / 2) + groups * sizeof(uint16_t);
        return k_bytes + v_bytes;
    }

    size_t global_block_bytes() const {
        return static_cast<size_t>(num_global_visits) * static_cast<size_t>(block_tokens) * global_bytes_per_token_per_visit();
    }

    size_t local_ring_bytes_for_len(int len) const {
        const int clamped = (len < 0) ? 0 : (len > sliding_window ? sliding_window : len);
        return static_cast<size_t>(num_local_visits) * static_cast<size_t>(clamped) * bytes_per_token_per_visit();
    }

    size_t local_ring_full_bytes() const {
        return local_ring_bytes_for_len(sliding_window);
    }

    static KvLayout from_config(const InklingConfig& cfg,
                                bool use_k4v4 = false,
                                bool global_k3v3 = false,
                                bool use_local_bf16 = false) {
        KvLayout l;
        l.num_global_visits = cfg.num_global_visits;
        l.num_local_visits = cfg.num_local_visits;
        l.kv_heads = cfg.num_key_value_heads;
        l.head_dim = cfg.head_dim;
        l.sliding_window = cfg.sliding_window_size;
        l.block_tokens = kKvBlockTokens;
        l.conv_state_bytes = cfg.conv_state_bytes_total();
        l.k4v4 = use_k4v4;
        l.global_k3v3 = global_k3v3;
        l.local_bf16 = use_local_bf16;
        return l;
    }
};

// Opaque compute stream handle (CUDA cudaStream_t on CUDA, MetalStreamContext* on Metal, nullptr on CPU/Stub).
struct DeviceStream;
using DeviceStreamHandle = DeviceStream*;

// Storage abstraction: host memory for CPU tests, CUDA VRAM + pinned host RAM, or Metal unified memory.
class MemoryBackend {
public:
    virtual ~MemoryBackend() = default;
    virtual void* alloc_vram(size_t bytes) = 0;
    virtual void free_vram(void* ptr) = 0;
    virtual void* alloc_pinned_ram(size_t bytes) = 0;
    virtual void free_pinned_ram(void* ptr) = 0;
    // GPU-accessible zero-copy pinned host RAM (used ONLY for Tier-1 KV & mapped overflow weights).
    virtual void* alloc_mapped_ram(size_t bytes) { return alloc_pinned_ram(bytes); }
    virtual void free_mapped_ram(void* ptr) { free_pinned_ram(ptr); }
    // CPU-only cold host RAM (PrefixCache RAM checkpoints/blocks, virtual slots, SSD staging).
    // On Metal unified memory, plain aligned host RAM avoids inflating IOAccelerator working set
    // and avoids GPU sync stalls on eviction; on CUDA, defaults to pinned RAM for async DMA.
    virtual void* alloc_cold_host_ram(size_t bytes) { return alloc_pinned_ram(bytes); }
    virtual void free_cold_host_ram(void* ptr) { free_pinned_ram(ptr); }
    virtual void* mapped_device_ptr(void* host_ptr) { return host_ptr; }
    virtual void copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) = 0;
    virtual void copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) = 0;
    virtual void copy_d2h_async(void* dst_ram, const void* src_vram, size_t bytes) { copy_d2h(dst_ram, src_vram, bytes); }
    virtual void copy_h2d_async(void* dst_vram, const void* src_ram, size_t bytes) { copy_h2d(dst_vram, src_ram, bytes); }
    virtual void copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) = 0;
    virtual void zero_vram(void* ptr, size_t bytes) = 0;
    virtual void sync() {}

    // Device introspection & compute stream access (portable across CUDA / Metal / Host).
    virtual bool query_device_memory(size_t& free_bytes, size_t& total_bytes) const {
        free_bytes = 0;
        total_bytes = 0;
        return false;
    }
    virtual std::string device_name() const { return "CPU Host"; }
    virtual bool is_unified_memory() const { return true; }
    virtual DeviceStreamHandle compute_stream() const { return nullptr; }
};

class HostMemoryBackend final : public MemoryBackend {
public:
    void* alloc_vram(size_t bytes) override;
    void free_vram(void* ptr) override;
    void* alloc_pinned_ram(size_t bytes) override;
    void free_pinned_ram(void* ptr) override;
    void copy_d2h(void* dst_ram, const void* src_vram, size_t bytes) override;
    void copy_h2d(void* dst_vram, const void* src_ram, size_t bytes) override;
    void copy_d2d(void* dst_vram, const void* src_vram, size_t bytes) override;
    void zero_vram(void* ptr, size_t bytes) override;
};

// Active per-sequence local state (allocated on demand ONLY for actively running sequences).
struct ActiveLocalSlot {
    int slot_id = -1;
    void* swa_rings_vram = nullptr;       // [40 local visits, sliding_window, k8v4_bytes]
    void* conv_state_vram = nullptr;      // [48 visits, 3 taps, (2*C + 2*KV) fp32]
    void* conv_backup_vram = nullptr;     // backup before speculative block-8 verify
    int current_pos = 0;
};

struct KvPoolStats {
    size_t total_vram_blocks = 0;
    size_t free_vram_blocks = 0;
    size_t used_vram_blocks = 0;
    size_t total_vram_bytes = 0;
    size_t total_host_blocks = 0;
    size_t free_host_blocks = 0;
    size_t used_host_blocks = 0;
    size_t total_host_bytes = 0;
    size_t max_local_slots = 0;
    size_t active_local_slots = 0;
    size_t active_virtual_slots = 0;
    size_t virtual_slot_ram_bytes = 0;
    uint64_t virtual_slot_swaps = 0;
    size_t global_block_bytes = 0;
    size_t local_slot_bytes = 0;
    size_t total_blocks() const { return total_vram_blocks + total_host_blocks; }
    size_t free_blocks() const { return free_vram_blocks + free_host_blocks; }
    size_t max_tokens_capacity() const { return (total_vram_blocks + total_host_blocks) * kKvBlockTokens; }
};

class DynamicKvPool {
public:
    DynamicKvPool(const KvLayout& layout,
                  size_t vram_global_kv_budget_bytes,
                  size_t max_active_local_slots,
                  std::shared_ptr<MemoryBackend> backend,
                  size_t host_global_kv_budget_bytes = 0);
    ~DynamicKvPool();

    DynamicKvPool(const DynamicKvPool&) = delete;
    DynamicKvPool& operator=(const DynamicKvPool&) = delete;

    const KvLayout& layout() const { return layout_; }
    MemoryBackend& backend() { return *backend_; }

    // Global paged KV block management (refcounted CoW, Tier-0 VRAM first then Tier-1 GPU-mapped Host RAM)
    BlockId alloc_vram_block();
    BlockId alloc_vram_only_block();
    BlockId alloc_host_only_block();
    void retain_vram_block(BlockId id);
    void release_vram_block(BlockId id);
    int32_t block_refcount(BlockId id) const;
    bool is_host_block(BlockId id) const { return id >= static_cast<BlockId>(vram_blocks_) && static_cast<size_t>(id) < total_blocks_; }
    void* vram_block_ptr(BlockId id) const;
    void* global_kv_slab() const { return vram_global_slab_; }
    void* host_global_kv_slab() const { return host_global_dev_slab_; }
    int32_t vram_block_count() const { return static_cast<int32_t>(vram_blocks_); }
    void copy_block_to_ram(void* dst_ram, BlockId id) const;
    void copy_ram_to_block(BlockId id, const void* src_ram) const;
    void copy_block_to_ram_async(void* dst_ram, BlockId id) const;
    void copy_ram_to_block_async(BlockId id, const void* src_ram) const;

    // Fixed physical resident local state slot (legacy API, preserved for existing unit tests)
    int acquire_local_slot();
    void release_local_slot(int slot_id);
    ActiveLocalSlot* local_slot(int slot_id);
    const ActiveLocalSlot* local_slot(int slot_id) const;

    // Unbounded Virtual Local Slots: ZERO fixed --parallel cap!
    // Arbitrary concurrent sequences share the resident VRAM execution slots via compact
    // pinned-host-RAM LRU paging, so concurrency is bounded ONLY by the total context pool.
    int acquire_virtual_slot();
    ActiveLocalSlot* pin_virtual_slot(int vslot_id);
    void release_virtual_slot(int vslot_id);
    // Physical resident slot currently bound to `vslot_id`, or -1 (not bound / invalid).
    int bound_phys_slot(int vslot_id) const;

    // Speculative rewind helpers (snapshot before draft verify, restore on partial rejection)
    void backup_conv_state(int slot_id);
    void restore_conv_state(int slot_id);

    KvPoolStats stats() const;

private:
    struct VirtualSlotState {
        bool in_use = false;
        int bound_phys_slot = -1;  // -1 if parked in pinned RAM (or brand new)
        int current_pos = 0;
        int saved_swa_len = 0;     // min(current_pos, sliding_window)
        size_t saved_swa_bytes = 0;
        void* ram_swa = nullptr;   // compact pinned host RAM SWA tail
        void* ram_conv = nullptr;  // pinned host RAM ShortConv FP32 state
        uint64_t last_use_tick = 0;
    };

    void evict_phys_slot_locked(int phys_slot);

    KvLayout layout_;
    std::shared_ptr<MemoryBackend> backend_;
    size_t block_bytes_ = 0;
    size_t vram_blocks_ = 0;
    size_t host_blocks_ = 0;
    size_t total_blocks_ = 0;
    uint8_t* vram_global_slab_ = nullptr;
    uint8_t* host_global_slab_ = nullptr;
    uint8_t* host_global_dev_slab_ = nullptr;

    mutable std::mutex mu_;
    std::vector<int32_t> refcounts_;
    std::vector<BlockId> free_blocks_;       // Tier-0 VRAM free stack
    std::vector<BlockId> free_host_blocks_;  // Tier-1 GPU-mapped pinned Host RAM free stack

    std::vector<ActiveLocalSlot> local_slots_;
    std::vector<bool> local_slot_in_use_;
    std::vector<int> phys_slot_owner_vslot_;  // -1 if owned by legacy acquire_local_slot or free
    std::vector<VirtualSlotState> virtual_slots_;
    uint64_t vslot_clock_ = 0;
    size_t vslot_ram_bytes_ = 0;
    uint64_t vslot_swaps_ = 0;
    size_t local_slot_bytes_ = 0;
};

// Dynamic sequence handle: grows global KV blocks dynamically from the shared pool (no fixed --parallel).
struct SequenceKvState {
    uint64_t seq_id = 0;
    int local_slot_id = -1;
    int virtual_slot_id = -1;  // >= 0 when using unbounded virtual-slot multiplexing
    int num_tokens = 0;
    std::vector<BlockId> global_blocks;

    // Ensure this sequence has a pinned resident VRAM slot and return it.
    ActiveLocalSlot* pin_active_slot(DynamicKvPool& pool);
    bool ensure_capacity(DynamicKvPool& pool, int target_tokens);
    void rewind_to(DynamicKvPool& pool, int new_tokens);
    void release_all(DynamicKvPool& pool);
};

}  // namespace ink4060
