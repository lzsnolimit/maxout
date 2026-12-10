#pragma once

#include "core/qwen4_config.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace qwen4 {

// =============================================================================
// Qwen4CudaKvPool: Full-VRAM k4v4 Group-32 Paged KV + Lossless BF16 PK Pool
// =============================================================================
// Hard RTX 4060 Ti 16 GB design choices (eliminating ExLlamaV3's 805.7 MiB raw_k waste):
//   - kPageTokens    = 16 tokens per physical page
//   - kPageIdxBlocks = 4 pooled QSA indexer blocks per page (compress_ratio = 4)
//   - Per QSA layer (10 trunk layers + optional 1 MTP layer = 11 total):
//       K_pool[layer]  : [num_pages, 16, 2, 144 B]  (group-32 symmetric int4: 128 B nibbles + 8 FP16 scales)
//       V_pool[layer]  : [num_pages, 16, 2, 144 B]  (144 B/head is 16-byte aligned for ld.global.v4.u32!)
//       PK_pool[layer] : [num_pages,  4, 128] BF16  (lossless BF16 pooled indexer keys, 1.0 KiB/page)
//   - ZERO historical raw_k pool! Only a tiny 4-token per-stream raw_k tail (~10 KiB/stream) lives in
//     scratchpad, saving 805.7 MiB VRAM at 300K tokens vs ExLlamaV3!
//   - Exact VRAM footprint:
//       640 B/tok/layer = 10.0 KiB/page/layer
//       300,032 tokens (18,752 pages):
//         10 trunk layers = 1,831.25 MiB
//         1  MTP   layer  =   183.13 MiB
//         Total 11 layers = 2,014.38 MiB (100% VRAM, 0 MiB host offload!)
class Qwen4CudaKvPool {
public:
    static constexpr int kPageTokens = 16;
    static constexpr int kPageIdxBlocks = 4;
    static constexpr int kGroupSize = 32;
    static constexpr size_t kK4HeadBytes = 144;  // 256/2 = 128 B nibbles + 8 * 2 B fp16 scales (16-byte aligned)

    Qwen4CudaKvPool() = default;
    ~Qwen4CudaKvPool();

    Qwen4CudaKvPool(const Qwen4CudaKvPool&) = delete;
    Qwen4CudaKvPool& operator=(const Qwen4CudaKvPool&) = delete;

    // Allocate one flat contiguous CUDA slab for `num_trunk_qsa_layers` at `capacity_tokens`
    // plus optional 1 MTP layer at `mtp_capacity_tokens` (0 = same as capacity_tokens).
    bool init(
        const Qwen4Config& cfg,
        int capacity_tokens,
        bool include_mtp_layer = true,
        std::string* err = nullptr,
        int mtp_capacity_tokens = 16384
    );
    void shutdown();

    int num_layers() const { return num_layers_; }
    int num_trunk_qsa_layers() const { return num_trunk_qsa_layers_; }
    int mtp_layer_index() const { return has_mtp_layer_ ? num_trunk_qsa_layers_ : -1; }
    int num_pages() const { return num_pages_; }
    int mtp_num_pages() const { return mtp_num_pages_; }
    int capacity_tokens() const { return num_pages_ * kPageTokens; }
    int mtp_capacity_tokens() const { return mtp_num_pages_ * kPageTokens; }
    size_t total_vram_bytes() const { return total_bytes_; }

    int free_page_count() const;
    int used_page_count() const;
    int free_token_capacity() const { return free_page_count() * kPageTokens; }

    // Page allocator with Copy-on-Write reference counting (thread-safe).
    bool alloc_pages(int count, std::vector<int32_t>& out_pages);
    void retain_pages(const std::vector<int32_t>& pages);
    void release_pages(const std::vector<int32_t>& pages);
    uint32_t ref_count(int32_t page_id) const;

    // Async device-to-device copy of all layers for CoW page split.
    bool copy_page_async(int32_t dst_page, int32_t src_page, cudaStream_t stream, std::string* err = nullptr);

    // Wave S3: Export/import trunk QSA k4v4 + BF16 PK pages between VRAM and host buffers for SSD persistence.
    bool export_pages_to_host(
        const std::vector<int32_t>& pages,
        std::vector<uint8_t>& out_k,
        std::vector<uint8_t>& out_v,
        std::vector<uint8_t>& out_pk,
        cudaStream_t stream,
        std::string* err = nullptr
    ) const;
    bool import_pages_from_host(
        const std::vector<uint8_t>& in_k,
        const std::vector<uint8_t>& in_v,
        const std::vector<uint8_t>& in_pk,
        int num_pages,
        std::vector<int32_t>& out_pages,
        cudaStream_t stream,
        std::string* err = nullptr
    );

    // Device pointers for layer `l` in [0, num_layers_).
    uint8_t* k_layer_ptr(int l) const { return k_layers_[static_cast<size_t>(l)]; }
    uint8_t* v_layer_ptr(int l) const { return v_layers_[static_cast<size_t>(l)]; }
    uint16_t* pk_layer_ptr(int l) const { return pk_layers_[static_cast<size_t>(l)]; }

    size_t kv_page_bytes() const { return static_cast<size_t>(kPageTokens) * n_kv_heads_ * kK4HeadBytes; }
    size_t pk_page_bytes() const { return static_cast<size_t>(kPageIdxBlocks) * idx_head_dim_ * sizeof(uint16_t); }
    size_t kv_layer_bytes() const { return static_cast<size_t>(num_pages_) * kv_page_bytes(); }
    size_t pk_layer_bytes() const { return static_cast<size_t>(num_pages_) * pk_page_bytes(); }

private:
    int num_trunk_qsa_layers_ = 0;
    bool has_mtp_layer_ = false;
    int num_layers_ = 0;
    int n_kv_heads_ = 2;
    int head_dim_ = 256;
    int idx_head_dim_ = 128;
    int num_pages_ = 0;
    int mtp_num_pages_ = 0;

    void* slab_ = nullptr;
    size_t total_bytes_ = 0;
    std::vector<uint8_t*> k_layers_;
    std::vector<uint8_t*> v_layers_;
    std::vector<uint16_t*> pk_layers_;

    mutable std::mutex mu_;
    std::vector<int32_t> free_pages_;
    std::vector<uint32_t> ref_counts_;
};

}  // namespace qwen4
