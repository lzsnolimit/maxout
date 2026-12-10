// Host sampling rules of a decode row: temperature, top-k, min-p, top-p, penalties, and the exact speculative
// rejection step. Ported from common/sampling.cpp of this repository (used by the RTX 4060 Ti engine) with one
// change: the random numbers come from a fixed SplitMix64 rule and not from std::uniform_real_distribution,
// whose output is not the same in libstdc++ (Linux) and libc++ (macOS). So a seed gives the same token on both.
// Header only. No device code.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mx {

struct SamplingParams {
    float temperature = 0.0f;         // 0 (or not finite): greedy, the first index of the largest logit
    float top_p = 1.0f;               // 1: no nucleus cut
    int top_k = 0;                    // 0: off
    float min_p = 0.0f;               // 0: off (keep tokens with p >= min_p * p_max)
    float repetition_penalty = 1.0f;  // 1: off
    float presence_penalty = 0.0f;    // 0: off
    float frequency_penalty = 0.0f;   // 0: off
    uint64_t seed = 0;

    bool has_penalties() const {
        return (repetition_penalty > 0.0f && repetition_penalty != 1.0f) || presence_penalty != 0.0f ||
               frequency_penalty != 0.0f;
    }
    bool greedy() const { return !(temperature > 0.0f) || !std::isfinite(temperature); }
};

// SplitMix64 step: a fixed, portable 64-bit mix.
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
// Uniform double in [0, 1) from (seed, salt, lane). 53 random bits.
inline double uniform01(uint64_t seed, uint64_t salt, uint64_t lane = 0) {
    const uint64_t r = splitmix64(splitmix64(seed ^ splitmix64(salt)) + lane);
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
}

namespace detail {
inline const float* apply_penalties(const float* logits, int vocab, const SamplingParams& sp,
                                    const std::unordered_map<int32_t, int>* counts, std::vector<float>& tmp) {
    if (!sp.has_penalties() || counts == nullptr || counts->empty()) return logits;
    tmp.assign(logits, logits + vocab);
    const bool rep = sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f;
    for (const auto& kv : *counts) {
        if (kv.first < 0 || kv.first >= vocab || kv.second <= 0) continue;
        float v = tmp[static_cast<size_t>(kv.first)];
        if (rep) v = v > 0.0f ? v / sp.repetition_penalty : v * sp.repetition_penalty;
        v -= sp.presence_penalty;
        v -= sp.frequency_penalty * static_cast<float>(kv.second);
        tmp[static_cast<size_t>(kv.first)] = v;
    }
    return tmp.data();
}
inline int32_t argmax(const float* x, int n) {
    int32_t best = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[best]) best = i;
    return best;
}
// Candidates after temperature, top-k, min-p and top-p, sorted by probability (descending; ties by index).
// Returns the unnormalised weights and their sum.
inline double candidates(const float* src, int vocab, const SamplingParams& sp,
                         std::vector<std::pair<float, int32_t>>& cand) {
    cand.clear();
    const float mx = src[argmax(src, vocab)];
    const float inv_t = 1.0f / sp.temperature;
    for (int i = 0; i < vocab; ++i) {
        const float z = (src[i] - mx) * inv_t;
        if (z > -18.0f) cand.emplace_back(std::exp(z), i);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    size_t limit = cand.size();
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < limit) limit = static_cast<size_t>(sp.top_k);
    if (sp.min_p > 0.0f && std::isfinite(sp.min_p)) {
        const float th = cand[0].first * std::clamp(sp.min_p, 0.0f, 1.0f);
        size_t k = 1;
        while (k < limit && cand[k].first >= th) ++k;
        limit = k;
    }
    double surv = 0.0;
    for (size_t i = 0; i < limit; ++i) surv += cand[i].first;
    const double tp = std::isfinite(sp.top_p) ? std::clamp(static_cast<double>(sp.top_p), 1e-6, 1.0) : 1.0;
    const double cutoff = tp * surv;
    double cum = 0.0;
    size_t keep = 0;
    while (keep < limit) {
        cum += cand[keep].first;
        ++keep;
        if (cum >= cutoff) break;
    }
    cand.resize(std::max<size_t>(keep, 1));
    return cum;
}
}  // namespace detail

// Probabilities after all filters (zero outside the kept set). Greedy: a one-hot vector.
inline void compute_sampling_probs(const float* logits, int vocab, const SamplingParams& sp, std::vector<float>& out,
                                   const std::unordered_map<int32_t, int>* counts = nullptr) {
    out.assign(static_cast<size_t>(std::max(0, vocab)), 0.0f);
    if (vocab <= 0) return;
    std::vector<float> tmp;
    const float* src = detail::apply_penalties(logits, vocab, sp, counts, tmp);
    if (sp.greedy()) {
        out[static_cast<size_t>(detail::argmax(src, vocab))] = 1.0f;
        return;
    }
    std::vector<std::pair<float, int32_t>> cand;
    const double cum = detail::candidates(src, vocab, sp, cand);
    const float inv = cum > 0.0 ? static_cast<float>(1.0 / cum) : 1.0f;
    for (const auto& c : cand) out[static_cast<size_t>(c.second)] = c.first * inv;
}

// One token from logits. `step_salt` must differ per generated position (for example the position).
inline int32_t sample_logits_host(const float* logits, int vocab, const SamplingParams& sp, uint64_t step_salt,
                                  const std::unordered_map<int32_t, int>* counts = nullptr) {
    if (vocab <= 0) return 0;
    std::vector<float> tmp;
    const float* src = detail::apply_penalties(logits, vocab, sp, counts, tmp);
    if (sp.greedy()) return detail::argmax(src, vocab);
    std::vector<std::pair<float, int32_t>> cand;
    const double cum = detail::candidates(src, vocab, sp, cand);
    const double r = uniform01(sp.seed, step_salt) * cum;
    double acc = 0.0;
    for (const auto& c : cand) {
        acc += c.first;
        if (r < acc) return c.second;
    }
    return cand.back().second;
}

// One token from a probability vector (entries <= 0 are skipped).
inline int32_t sample_from_probs_host(const std::vector<float>& probs, uint64_t seed, uint64_t step_salt) {
    double sum = 0.0;
    int32_t last = -1;
    for (size_t i = 0; i < probs.size(); ++i)
        if (probs[i] > 0.0f) {
            sum += probs[i];
            last = static_cast<int32_t>(i);
        }
    if (last < 0) return 0;
    const double r = uniform01(seed, step_salt) * sum;
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i)
        if (probs[i] > 0.0f) {
            acc += probs[i];
            if (r < acc) return static_cast<int32_t>(i);
        }
    return last;
}

// Exact speculative rejection step (Leviathan et al. 2023): accept `draft_tok` with probability
// min(1, p[x] / q[x]); on rejection sample from norm(max(0, p - q)). `draft_probs` null means a deterministic
// draft (q = one-hot at draft_tok). The emitted token has the distribution p.
struct SpecVerifyResult {
    bool accepted = false;
    int32_t emitted_token = 0;
};
inline SpecVerifyResult speculative_verify_step_probs(const std::vector<float>& p, const std::vector<float>* q,
                                                      int32_t draft_tok, uint64_t seed, uint64_t step_salt) {
    SpecVerifyResult res{};
    const int v = static_cast<int>(p.size());
    if (v <= 0) return res;
    const bool tok_ok = draft_tok >= 0 && draft_tok < v;
    const bool q_ok = q != nullptr && static_cast<int>(q->size()) == v;
    const double px = tok_ok ? p[static_cast<size_t>(draft_tok)] : 0.0;
    const double qx = (q_ok && tok_ok) ? (*q)[static_cast<size_t>(draft_tok)] : 1.0;
    const double accept = qx > 0.0 ? std::min(1.0, px / qx) : 0.0;
    if (uniform01(seed, step_salt, 1) < accept) {
        res.accepted = true;
        res.emitted_token = draft_tok;
        return res;
    }
    auto resid = [&](int i) -> double {
        const double d = static_cast<double>(p[static_cast<size_t>(i)]) -
                         (q_ok ? static_cast<double>((*q)[static_cast<size_t>(i)]) : (i == draft_tok ? 1.0 : 0.0));
        return d > 0.0 ? d : 0.0;
    };
    double sum = 0.0;
    int last = -1;
    for (int i = 0; i < v; ++i)
        if (resid(i) > 0.0) {
            sum += resid(i);
            last = i;
        }
    if (sum > 1e-12) {
        const double r = uniform01(seed, step_salt, 2) * sum;
        double acc = 0.0;
        for (int i = 0; i < v; ++i) {
            const double d = resid(i);
            if (d <= 0.0) continue;
            acc += d;
            if (r < acc) {
                res.emitted_token = i;
                return res;
            }
        }
        res.emitted_token = last;
        return res;
    }
    res.emitted_token = sample_from_probs_host(p, seed, step_salt ^ 0x5555555555555555ULL);  // p == q
    return res;
}

}  // namespace mx
