#pragma once

#include "core/config.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ink4060 {

// Decoded RGB8 image buffer
struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // [height * width * 3] row-major RGB
    uint64_t content_hash = 0; // FNV-1a 64-bit hash for safe PrefixCache keys
};

// Visual token embeddings ready for injection into ModelRunner prefill
struct ImageEmbedSpan {
    int start_pos = 0;                   // token index in prompt_ids where <|unused_200054|> tokens begin
    int num_tokens = 0;                  // Gh_m * Gw_m (each token covers 40x40 pixels)
    std::vector<uint16_t> bf16_embeds;   // [num_tokens * text_hidden_size] BF16
    uint64_t content_hash = 0;           // content digest for PrefixCache disambiguation
};

// Encoded single-image output from VisionEncoder
struct EncodedImage {
    int grid_h_merged = 0;
    int grid_w_merged = 0;
    int num_tokens = 0;
    uint64_t content_hash = 0;
    double encode_ms = 0.0;
    std::vector<uint16_t> bf16_embeds;   // [num_tokens * text_hidden_size] BF16
};

// Pure C++20 Vision decoding, scratch-budgeting, and preprocessing helpers (GPU-independent).
bool vision_decode_base64(const std::string& b64, std::vector<uint8_t>& out, std::string* err = nullptr);
bool vision_decode_image_bytes(const uint8_t* data, size_t len, RgbImage& out, std::string* err = nullptr);
bool vision_decode_image_file(const std::string& path, RgbImage& out, std::string* err = nullptr);
bool vision_decode_image_url_or_path(const std::string& url_or_path,
                                     RgbImage& out,
                                     std::string* err = nullptr,
                                     bool allow_local_files = true);

int vision_max_tokens_for_scratch(size_t borrow_scratch_bytes, int max_cap = 1024);

void vision_compute_image_grid(int width, int height,
                               const VisionConfig& vc,
                               int max_image_tokens,
                               int& out_gh_merged,
                               int& out_gw_merged,
                               int* out_resized_w = nullptr,
                               int* out_resized_h = nullptr);

void vision_preprocess_image(const RgbImage& img,
                             const VisionConfig& vc,
                             int max_image_tokens,
                             std::vector<uint16_t>& out_patches_bf16,
                             std::vector<int32_t>& out_meta_rc,
                             int& out_gh_merged,
                             int& out_gw_merged);

}  // namespace ink4060
