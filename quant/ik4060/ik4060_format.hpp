#pragma once

#include <cstdint>

namespace ink4060 {

constexpr uint64_t kIk4060Magic = 0x31303630344b4946ULL;  // "FIK40601"
constexpr uint32_t kIk4060Version = 1;
constexpr uint64_t kIk4060Align = 64;

enum class QuantType : uint32_t {
    BF16 = 0,
    FP32 = 1,
    NVFP4 = 2,          // Native checkpoint NVFP4: [codes U8][scales E4M3 U8][amax F32][outer_den F32]
    NF3_G32_E4M3 = 3,   // 3-bit NormalFloat group-32: [lo2 U32][hi1 U32][scales E4M3 U8][outer F32] (3.25 bpw)
    Q8_G32 = 4,         // Symmetric 8-bit group-32: [codes I8][scales FP16] (8.5 bpw)
    Q6_G32 = 5,         // Symmetric 6-bit group-32: [lo4 U8][hi2 U8][scales FP16] (6.5 bpw)
    MXFP8 = 6,          // Native checkpoint MXFP8: [codes E4M3 U8][scales E8M0 U8 group-32] (8.25 bpw)
};

enum TensorFlags : uint32_t {
    TENSOR_FLAG_NONE = 0,
    TENSOR_FLAG_GPU_RESIDENT = 1u << 0,
    TENSOR_FLAG_HOST_PINNED = 1u << 1,   // e.g. embed.weight (0 VRAM, <1 us PCIe lookup per decode tok)
    TENSOR_FLAG_L2_PERSIST = 1u << 2,    // Pin in 32 MB L2 cache (Loop-Core controllers, norms, routers)
    TENSOR_FLAG_DRAFTER = 1u << 3,       // DSpark Block-8 drafter tensor (from mtp.safetensors)
    TENSOR_FLAG_HOST_MAPPED = 1u << 4,   // Runtime overflow: placed in GPU-mapped zero-copy pinned RAM
    TENSOR_FLAG_VISION = 1u << 5,        // Vision tower (model.visual.*): lazy on-demand host slab (0 permanent VRAM!)
};

// Optimal 8-level symmetric Lloyd-Max Gaussian centroids scaled to [-1, +1] for NF3 (3-bit NormalFloat).
// Gives ~+1.8 dB higher SQNR than uniform 3-bit on Gaussian MoE weight distributions.
inline constexpr float kNf3Levels[8] = {
    -1.0000000f,
    -0.6197732f,
    -0.3489056f,
    -0.1128678f,
    +0.1128678f,
    +0.3489056f,
    +0.6197732f,
    +1.0000000f,
};

struct Ik4060Header {
    uint64_t magic = kIk4060Magic;
    uint32_t version = kIk4060Version;
    uint32_t num_tensors = 0;
    uint64_t config_json_offset = 0;
    uint64_t config_json_bytes = 0;
    uint64_t tensor_table_offset = 0;
    uint64_t data_offset = 0;
    uint64_t total_gpu_bytes = 0;
    uint64_t total_host_pinned_bytes = 0;
    uint64_t tokenizer_json_offset = 0;
    uint64_t tokenizer_json_bytes = 0;
    uint64_t reserved[2] = {};
};

struct Ik4060TensorEntry {
    char name[128] = {};
    QuantType qtype = QuantType::BF16;
    uint32_t flags = TENSOR_FLAG_GPU_RESIDENT;
    uint32_t ndim = 0;
    uint32_t group_size = 0;
    uint64_t shape[4] = {};
    uint64_t data_offset = 0;   // absolute byte offset from file start (64-byte aligned)
    uint64_t data_bytes = 0;    // total byte size of payload
    // Sub-section relative byte offsets inside payload (for split aligned layouts):
    //   NVFP4:        sub[0]=codes, sub[1]=scales, sub[2]=amax, sub[3]=outer_den
    //   NF3_G32_E4M3: sub[0]=lo2,   sub[1]=hi1,    sub[2]=scales, sub[3]=outer
    //   Q8_G32:       sub[0]=codes, sub[1]=scales
    //   Q6_G32:       sub[0]=lo4,   sub[1]=hi2,    sub[2]=scales
    uint64_t sub_offset[4] = {};
    float sqnr_db = 0.0f;       // +inf for lossless copy
    float cosine_sim = 1.0f;
};

static_assert(sizeof(Ik4060Header) == 96, "Ik4060Header size check");
static_assert(sizeof(Ik4060TensorEntry) == 232, "Ik4060TensorEntry size check");

}  // namespace ink4060
