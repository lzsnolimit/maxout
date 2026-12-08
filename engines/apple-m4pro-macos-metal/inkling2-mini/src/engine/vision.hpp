#pragma once

#include "cache/kv_pool.hpp"
#include "core/config.hpp"
#include "engine/ink4060_ops.hpp"
#include "engine/vision_cpu.hpp"
#include "format/ik4060_loader.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

// Native C++20 / CUDA Inkling-2-Mini Vision Encoder (PE-Lang ViT + 2D RoPE + 2x2 Spatial Merge + MLP Projector).
// Zero Python dependencies; zero permanent GPU VRAM penalty (lazy host slab + borrows idle ModelRunner scratch!).
class VisionEncoder {
public:
    VisionEncoder() = default;
    ~VisionEncoder() = default;

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Bind model weights metadata & CUDA backend WITHOUT allocating any VRAM or loading vision weights yet!
    bool init(const Ik4060ModelWeights& weights,
              std::shared_ptr<MemoryBackend> backend,
              std::string* err = nullptr);

    bool is_available() const { return weights_ != nullptr && weights_->has_vision() && vcfg_.enabled; }
    bool weights_loaded() const { return loaded_; }
    const VisionConfig& vision_config() const { return vcfg_; }

    // Pure C++20 helpers (also unit-testable without GPU)
    static bool decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string* err = nullptr);
    static bool decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err = nullptr);
    static bool decode_image_file(const std::string& path, RgbImage& out, std::string* err = nullptr);
    static bool decode_image_url_or_path(const std::string& url_or_path,
                                         RgbImage& out,
                                         std::string* err = nullptr,
                                         bool allow_local_files = true);

    // Compute safe max merged image tokens that fit inside `borrow_scratch_bytes` with 0 extra VRAM.
    static int max_tokens_for_scratch(size_t borrow_scratch_bytes, int max_cap = 1024);

    // Compute exact merged (Gh_m, Gw_m) token grid for an image (matches preprocess_image)
    static void compute_image_grid(int width, int height,
                                   const VisionConfig& vc,
                                   int max_image_tokens,
                                   int& out_gh_merged,
                                   int& out_gw_merged,
                                   int* out_resized_w = nullptr,
                                   int* out_resized_h = nullptr);

    // Exact Inkling-2 preprocessing: Lanczos3 downscale if > max_image_tokens, normalize [-1,1],
    // right/bottom pad to multiple of 40 with -1.0, extract [N_patches, 20*20*3] HWC BF16 patches
    // in block-major (my, mx, dy, dx) order + [1+N_patches, 2] (row, col) metadata.
    static void preprocess_image(const RgbImage& img,
                                 const VisionConfig& vc,
                                 int max_image_tokens,
                                 std::vector<uint16_t>& out_patches_bf16,
                                 std::vector<int32_t>& out_meta_rc,
                                 int& out_gh_merged,
                                 int& out_gw_merged);

    // Encode decoded RGB image into [num_tokens, text_hidden_size] BF16 visual embeddings.
    // If borrow_scratch_vram != nullptr and borrow_scratch_bytes >= needed, reuses that idle VRAM
    // for ZERO extra peak VRAM allocation! Otherwise allocates a transient buffer and frees it before return.
    bool encode_image(const RgbImage& img,
                      EncodedImage& out,
                      void* borrow_scratch_vram = nullptr,
                      size_t borrow_scratch_bytes = 0,
                      int max_image_tokens = 1024,
                      std::string* err = nullptr);

private:
    bool ensure_weights_loaded(std::string* err);
    const LoadedTensor* req_tensor(const std::string& name, std::string* err) const;

    const Ik4060ModelWeights* weights_ = nullptr;
    std::shared_ptr<MemoryBackend> cuda_backend_;
    VisionConfig vcfg_{};
    bool loaded_ = false;

    // Lazy pageable host slab (607 MiB loaded only when first image arrives; 0 GPU VRAM, 0 pinned RAM!)
    std::vector<uint8_t> host_slab_;
    std::unordered_map<std::string, LoadedTensor> tensors_;
};

}  // namespace ink4060
