#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace ink4060 {

struct SamplingParams {
    float temperature = 0.0f;         // 0.0 => exact greedy Top-1 on GPU (when no penalties active)
    float top_p = 0.95f;
    int top_k = 0;                    // 0 => disabled
    float min_p = 0.0f;               // 0.0 => disabled (keep tokens with p >= min_p * p_max)
    float repetition_penalty = 1.0f;  // 1.0 => disabled
    float presence_penalty = 0.0f;    // 0.0 => disabled
    float frequency_penalty = 0.0f;   // 0.0 => disabled
    uint64_t seed = 42;

    bool has_penalties() const {
        return (repetition_penalty > 0.0f && repetition_penalty != 1.0f) ||
               (presence_penalty != 0.0f) || (frequency_penalty != 0.0f);
    }
    bool needs_host_sampling() const {
        return (temperature > 0.0f) || has_penalties();
    }
};

// Deterministic host temperature + top-k + min-p + top-p + repetition/presence/frequency penalty sampler.
void compute_sampling_probs(const float* logits, int vocab_size, float temperature, float top_p,
                            std::vector<float>& out_probs);
void compute_sampling_probs(const float* logits, int vocab_size, const SamplingParams& sp,
                            std::vector<float>& out_probs,
                            const std::unordered_map<int32_t, int>* token_counts = nullptr);
int32_t sample_logits_host(const float* logits, int vocab_size, const SamplingParams& sp,
                           uint64_t step_salt,
                           const std::unordered_map<int32_t, int>* token_counts = nullptr);

}  // namespace ink4060
