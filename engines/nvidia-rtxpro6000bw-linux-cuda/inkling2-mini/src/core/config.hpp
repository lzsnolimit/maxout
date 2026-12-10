// Fixed dimensions of thinkingmachines/Inkling-2-Mini (commit fcd43a42) and the plan of the 48 layer applications.
// Values: config.json of the checkpoint (docs/MODEL_FACTS.md).
#pragma once
#include <array>
#include <cmath>
#include <cstdint>

namespace mx {

struct Model {
    static constexpr int kHidden = 2304;
    static constexpr int kLayers = 24;
    static constexpr int kVocabPadded = 201024;
    static constexpr int kVocab = 200058;
    static constexpr int kHeads = 24;
    static constexpr int kKvHeads = 8;
    static constexpr int kHeadDim = 128;
    static constexpr int kQDim = kHeads * kHeadDim;       // 3072
    static constexpr int kKvDim = kKvHeads * kHeadDim;    // 1024
    static constexpr int kDRel = 16;
    static constexpr int kRelExtent = 1024;
    static constexpr int kWindow = 1024;
    static constexpr int kConvTaps = 4;
    static constexpr int kBlockLayers = 6;                // layers per attention residual block
    static constexpr int kExperts = 128;
    static constexpr int kTopK = 8;
    static constexpr int kInter = 1152;
    static constexpr int kLoopStart = 6;
    static constexpr int kLoopEnd = 18;
    static constexpr int kPasses = 3;
    static constexpr int kGateRank = 64;
    static constexpr int kVisits = kLoopStart + (kLoopEnd - kLoopStart) * kPasses + (kLayers - kLoopEnd);  // 48
    static constexpr int kFirstMxfp8Layer = 20;           // layers 20..23 hold MXFP8 experts
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kQkClip = 22.627416997969522f;
    static constexpr float kRelClip = 8.0f;
    static constexpr float kLogScaleFloor = 8192.0f;
    static constexpr float kLogScaleAlpha = 0.1f;
    static constexpr float kGateCap = 4.0f;
    static constexpr float kUpCap = 25.0f;
    static constexpr float kRouteScale = 8.0f;
    static constexpr float kLogitCap = 30.0f;
    static constexpr int kEosToken = 200006;
};

constexpr bool layer_is_global(int layer) { return (layer + 1) % 6 == 0; }             // 5, 11, 17, 23
constexpr bool layer_is_loop(int layer) { return layer >= Model::kLoopStart && layer < Model::kLoopEnd; }
constexpr bool layer_is_mxfp8(int layer) { return layer >= Model::kFirstMxfp8Layer; }
constexpr bool layer_is_block_start(int layer) { return layer % Model::kBlockLayers == 0; }

// Scale of q and r in the global layers: 1 + alpha * log(max((position + 1) / floor, 1)), in FP32.
inline float log_scale_tau(int64_t position) {
    const float x = static_cast<float>(position + 1) / Model::kLogScaleFloor;
    return 1.0f + Model::kLogScaleAlpha * std::log(x > 1.0f ? x : 1.0f);
}

struct Visit {
    int layer;
    int pass;   // 0 for the layers before and after the loop
};

// Order of the layer applications: 0..5, then (6..17) three times, then 18..23.
constexpr std::array<Visit, Model::kVisits> make_visits() {
    std::array<Visit, Model::kVisits> v{};
    int n = 0;
    for (int i = 0; i < Model::kLoopStart; ++i) v[n++] = {i, 0};
    for (int p = 0; p < Model::kPasses; ++p)
        for (int i = Model::kLoopStart; i < Model::kLoopEnd; ++i) v[n++] = {i, p};
    for (int i = Model::kLoopEnd; i < Model::kLayers; ++i) v[n++] = {i, 0};
    return v;
}
inline constexpr std::array<Visit, Model::kVisits> kVisits = make_visits();

// Number of completed blocks that the block stack can hold, plus the running block.
// Before the loop: 1 block. In a pass: up to 3. After the loop: up to 4.
inline constexpr int kMaxStack = 5;

}  // namespace mx
