#pragma once

#include "cache/kv_pool.hpp"
#include "core/config.hpp"
#include "format/ik4060_format.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink4060 {

struct LoadedTensor {
    Ik4060TensorEntry meta;
    uint8_t* ptr = nullptr;  // GPU VRAM pointer (if GPU_RESIDENT) or pinned host RAM (if HOST_PINNED)

    uint8_t* sub_ptr(int idx) const {
        return ptr ? (ptr + meta.sub_offset[idx]) : nullptr;
    }
};

struct ModelFingerprint {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool valid() const { return lo != 0 || hi != 0; }
};

struct ModelMemoryReport {
    size_t gpu_normal_bytes = 0;
    size_t gpu_l2_persist_bytes = 0;
    size_t gpu_drafter_bytes = 0;
    size_t host_pinned_bytes = 0;
    size_t host_mapped_weights_bytes = 0;
    size_t host_mapped_weight_tensors = 0;
    size_t vision_file_bytes = 0;
    size_t vision_tensor_count = 0;
    size_t total_gpu_bytes() const { return gpu_normal_bytes + gpu_l2_persist_bytes + gpu_drafter_bytes; }
};

class Ik4060ModelWeights {
public:
    Ik4060ModelWeights() = default;
    ~Ik4060ModelWeights();

    Ik4060ModelWeights(const Ik4060ModelWeights&) = delete;
    Ik4060ModelWeights& operator=(const Ik4060ModelWeights&) = delete;

    // Inspect header & tensor table without allocating VRAM (fast metadata check).
    static bool inspect(const std::string& path,
                        Ik4060Header& out_hdr,
                        InklingConfig& out_cfg,
                        std::vector<Ik4060TensorEntry>& out_entries,
                        std::string* err = nullptr);

    // Extract embedded tokenizer.json from a self-contained .ik4060 file (returns false if not embedded).
    static bool extract_embedded_tokenizer_json(const std::string& path,
                                                std::string& out_json,
                                                std::string* err = nullptr);

    // Stream-load model from .ik4060 into contiguous GPU VRAM slabs (normal + L2-persist + drafter)
    // and pinned host RAM slab (embed.weight). Uses bounded 16 MiB staging buffer.
    // If max_gpu_weight_bytes > 0 and GPU weights exceed that budget, outer-layer MoE experts
    // (layers 23..18, then 0..5 -- NEVER 3x Loop-Core 6..17) are automatically placed in
    // zero-copy GPU-mapped pinned host RAM instead of OOMing.
    bool load(const std::string& path,
              std::shared_ptr<MemoryBackend> backend,
              bool load_drafter = true,
              std::string* err = nullptr,
              size_t max_gpu_weight_bytes = 0);

    void unload();

    const InklingConfig& config() const { return config_; }
    const ModelMemoryReport& memory_report() const { return report_; }
    const ModelFingerprint& fingerprint() const { return fingerprint_; }

    // Contiguous L2-persistent VRAM region for cudaStreamAttributeAccessPolicyWindow on RTX 4060 Ti.
    void* l2_persist_base() const { return gpu_l2_slab_; }
    size_t l2_persist_bytes() const { return report_.gpu_l2_persist_bytes; }

    const LoadedTensor* find(const std::string& name) const;
    size_t num_tensors() const { return tensors_.size(); }

    // Reclaim temporary drafter tensors (hidden_out.weight, rnn_proj.weight) after DSparkDrafter::init_derived_weights!
    size_t release_drafter_init_only();

    // Vision tower metadata & lazy on-demand host slab loader (0 permanent VRAM / 0 pinned RAM until image arrives!)
    bool has_vision() const { return !vision_entries_.empty(); }
    size_t vision_tensor_count() const { return vision_entries_.size(); }
    size_t vision_file_bytes() const { return report_.vision_file_bytes; }
    const std::string& file_path() const { return file_path_; }
    bool load_vision_host_slab(std::vector<uint8_t>& out_slab,
                               std::unordered_map<std::string, LoadedTensor>& out_tensors,
                               std::string* err = nullptr) const;

private:
    std::string file_path_;
    InklingConfig config_;
    std::shared_ptr<MemoryBackend> backend_;
    ModelMemoryReport report_;
    ModelFingerprint fingerprint_{};

    uint8_t* gpu_normal_slab_ = nullptr;
    uint8_t* gpu_l2_slab_ = nullptr;
    uint8_t* gpu_drafter_slab_ = nullptr;
    uint8_t* gpu_drafter_init_slab_ = nullptr;
    size_t gpu_drafter_init_bytes_ = 0;
    uint8_t* host_pinned_slab_ = nullptr;
    uint8_t* host_mapped_slab_ = nullptr;
    uint8_t* host_mapped_dev_slab_ = nullptr;

    std::unordered_map<std::string, LoadedTensor> tensors_;
    std::vector<Ik4060TensorEntry> vision_entries_;
};

}  // namespace ink4060
