#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pinpoint {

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

// Exact lossless speculative rejection sampling (Leviathan et al. 2023):
//   - Given target probabilities `p` and optional draft probabilities `q` (nullptr => deterministic
//     delta distribution q(draft_tok)=1, e.g. Suffix Lookup), accepts `draft_tok` with probability
//     min(1, p[draft_tok] / q[draft_tok]) and on rejection resamples from norm(max(0, p - q)).
//   - Guarantees the emitted token has EXACT marginal distribution `p`.
struct SpecVerifyResult {
    bool accepted = false;
    int32_t emitted_token = 0;
};

SpecVerifyResult speculative_verify_step_probs(const std::vector<float>& target_probs,
                                               const std::vector<float>* draft_probs,
                                               int32_t draft_tok,
                                               uint64_t seed,
                                               uint64_t step_salt);

int32_t sample_from_probs_host(const std::vector<float>& probs, uint64_t seed, uint64_t step_salt);

}  // namespace pinpoint
