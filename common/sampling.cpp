#include <pinpoint/sampling.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

namespace pinpoint {

void compute_sampling_probs(const float* logits, int vocab_size, float temperature, float top_p,
                            std::vector<float>& out_probs) {
    SamplingParams sp{};
    sp.temperature = temperature;
    sp.top_p = top_p;
    compute_sampling_probs(logits, vocab_size, sp, out_probs, nullptr);
}

void compute_sampling_probs(const float* logits, int vocab_size, const SamplingParams& sp,
                            std::vector<float>& out_probs,
                            const std::unordered_map<int32_t, int>* token_counts) {
    out_probs.assign(static_cast<size_t>(std::max(0, vocab_size)), 0.0f);
    if (vocab_size <= 0) return;

    const bool apply_pen = sp.has_penalties() && token_counts != nullptr && !token_counts->empty();
    std::vector<float> adj_logits;
    const float* src = logits;
    if (apply_pen) {
        adj_logits.assign(logits, logits + vocab_size);
        const bool do_rep = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
        for (const auto& kv : *token_counts) {
            if (kv.first < 0 || kv.first >= vocab_size || kv.second <= 0) continue;
            float v = adj_logits[static_cast<size_t>(kv.first)];
            if (do_rep) {
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
            if (sp.presence_penalty != 0.0f) v -= sp.presence_penalty;
            if (sp.frequency_penalty != 0.0f) v -= sp.frequency_penalty * static_cast<float>(kv.second);
            adj_logits[static_cast<size_t>(kv.first)] = v;
        }
        src = adj_logits.data();
    }

    int32_t best = 0;
    float mx = src[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (src[i] > mx) {
            mx = src[i];
            best = i;
        }
    }
    if (sp.temperature <= 0.0f || !std::isfinite(sp.temperature)) {
        out_probs[static_cast<size_t>(best)] = 1.0f;
        return;
    }

    const float inv_t = 1.0f / sp.temperature;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(256);
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float z = (src[i] - mx) * inv_t;
        if (z > -18.0f) {
            const float p = std::exp(z);
            sum_exp += p;
            cand.emplace_back(p, i);
        }
    }
    if (cand.empty() || sum_exp <= 0.0) {
        out_probs[static_cast<size_t>(best)] = 1.0f;
        return;
    }

    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // 1. Optional top_k truncation
    size_t limit = cand.size();
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < limit) {
        limit = static_cast<size_t>(sp.top_k);
    }

    // 2. Optional min_p filter (relative to top candidate probability)
    if (sp.min_p > 0.0f && std::isfinite(sp.min_p)) {
        const float p_thresh = cand[0].first * std::clamp(sp.min_p, 0.0f, 1.0f);
        size_t minp_keep = 1;
        while (minp_keep < limit && cand[minp_keep].first >= p_thresh) {
            ++minp_keep;
        }
        limit = minp_keep;
    }

    // Recompute sum over surviving candidates before top_p nucleus cutoff
    double surv_sum = 0.0;
    for (size_t i = 0; i < limit; ++i) surv_sum += cand[i].first;
    const double clamped_tp = std::isfinite(sp.top_p) ? std::clamp(static_cast<double>(sp.top_p), 1e-6, 1.0) : 1.0;
    const double cutoff = clamped_tp * surv_sum;
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < limit; ++keep) {
        cum += cand[keep].first;
        if (cum >= cutoff) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;
    const float inv_cum = (cum > 0.0) ? static_cast<float>(1.0 / cum) : 1.0f;
    for (size_t i = 0; i < keep; ++i) {
        out_probs[static_cast<size_t>(cand[i].second)] = cand[i].first * inv_cum;
    }
}

int32_t sample_logits_host(const float* logits, int vocab_size, const SamplingParams& sp,
                           uint64_t step_salt,
                           const std::unordered_map<int32_t, int>* token_counts) {
    if (vocab_size <= 0) return 0;
    const bool apply_pen = sp.has_penalties() && token_counts != nullptr && !token_counts->empty();
    std::vector<float> adj_logits;
    const float* src = logits;
    if (apply_pen) {
        adj_logits.assign(logits, logits + vocab_size);
        const bool do_rep = (sp.repetition_penalty > 0.0f && sp.repetition_penalty != 1.0f);
        for (const auto& kv : *token_counts) {
            if (kv.first < 0 || kv.first >= vocab_size || kv.second <= 0) continue;
            float v = adj_logits[static_cast<size_t>(kv.first)];
            if (do_rep) {
                v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
            }
            if (sp.presence_penalty != 0.0f) v -= sp.presence_penalty;
            if (sp.frequency_penalty != 0.0f) v -= sp.frequency_penalty * static_cast<float>(kv.second);
            adj_logits[static_cast<size_t>(kv.first)] = v;
        }
        src = adj_logits.data();
    }

    if (sp.temperature <= 0.0f || !std::isfinite(sp.temperature)) {
        int32_t best = 0;
        float bv = src[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (src[i] > bv) {
                bv = src[i];
                best = i;
            }
        }
        return best;
    }

    const float inv_t = 1.0f / sp.temperature;
    int32_t best = 0;
    float mx = src[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (src[i] > mx) {
            mx = src[i];
            best = i;
        }
    }

    std::vector<std::pair<float, int32_t>> probs;
    probs.reserve(256);
    double sum_exp = 0.0;
    for (int i = 0; i < vocab_size; ++i) {
        const float z = (src[i] - mx) * inv_t;
        if (z > -18.0f) {
            const float p = std::exp(z);
            sum_exp += p;
            probs.emplace_back(p, i);
        }
    }
    if (probs.empty() || sum_exp <= 0.0) return best;

    std::sort(probs.begin(), probs.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    size_t limit = probs.size();
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < limit) {
        limit = static_cast<size_t>(sp.top_k);
    }
    if (sp.min_p > 0.0f && std::isfinite(sp.min_p)) {
        const float p_thresh = probs[0].first * std::clamp(sp.min_p, 0.0f, 1.0f);
        size_t minp_keep = 1;
        while (minp_keep < limit && probs[minp_keep].first >= p_thresh) {
            ++minp_keep;
        }
        limit = minp_keep;
    }

    double surv_sum = 0.0;
    for (size_t i = 0; i < limit; ++i) surv_sum += probs[i].first;
    const double clamped_tp = std::isfinite(sp.top_p) ? std::clamp(static_cast<double>(sp.top_p), 1e-6, 1.0) : 1.0;
    const double cutoff = clamped_tp * surv_sum;
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < limit; ++keep) {
        cum += probs[keep].first;
        if (cum >= cutoff) {
            ++keep;
            break;
        }
    }
    if (keep == 0) keep = 1;

    std::mt19937_64 rng(sp.seed ^ (step_salt * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL));
    std::uniform_real_distribution<double> dist(0.0, cum);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i].first;
        if (acc >= r) return probs[i].second;
    }
    return probs[keep - 1].second;
}

int32_t sample_from_probs_host(const std::vector<float>& probs, uint64_t seed, uint64_t step_salt) {
    if (probs.empty()) return 0;
    double sum = 0.0;
    int32_t last_nonzero = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            sum += static_cast<double>(probs[i]);
            last_nonzero = static_cast<int32_t>(i);
        }
    }
    if (sum <= 0.0) return 0;
    std::mt19937_64 rng(seed ^ (step_salt * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL));
    std::uniform_real_distribution<double> dist(0.0, sum);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0f) {
            acc += static_cast<double>(probs[i]);
            if (acc >= r) return static_cast<int32_t>(i);
        }
    }
    return last_nonzero;
}

SpecVerifyResult speculative_verify_step_probs(const std::vector<float>& target_probs,
                                               const std::vector<float>* draft_probs,
                                               int32_t draft_tok,
                                               uint64_t seed,
                                               uint64_t step_salt) {
    SpecVerifyResult res{};
    const int V = static_cast<int>(target_probs.size());
    if (V <= 0) return res;

    std::mt19937_64 rng(seed ^ (step_salt * 0x9E3779B97F4A7C15ULL + 0x94D049BB133111EBULL));
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    const double px = (draft_tok >= 0 && draft_tok < V) ? static_cast<double>(target_probs[static_cast<size_t>(draft_tok)]) : 0.0;
    double qx = 1.0;
    if (draft_probs && static_cast<int>(draft_probs->size()) == V && draft_tok >= 0 && draft_tok < V) {
        qx = static_cast<double>((*draft_probs)[static_cast<size_t>(draft_tok)]);
    }

    const double accept_prob = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
    if (u01(rng) < accept_prob) {
        res.accepted = true;
        res.emitted_token = draft_tok;
        return res;
    }

    // Rejected: resample from residual distribution norm(max(0, p - q)).
    double res_sum = 0.0;
    int32_t last_pos = 0;
    if (draft_probs && static_cast<int>(draft_probs->size()) == V) {
        for (int i = 0; i < V; ++i) {
            const double diff = static_cast<double>(target_probs[static_cast<size_t>(i)]) -
                                static_cast<double>((*draft_probs)[static_cast<size_t>(i)]);
            if (diff > 0.0) {
                res_sum += diff;
                last_pos = i;
            }
        }
        if (res_sum > 1e-12) {
            const double r = u01(rng) * res_sum;
            double acc = 0.0;
            for (int i = 0; i < V; ++i) {
                const double diff = static_cast<double>(target_probs[static_cast<size_t>(i)]) -
                                    static_cast<double>((*draft_probs)[static_cast<size_t>(i)]);
                if (diff > 0.0) {
                    acc += diff;
                    if (acc >= r) {
                        res.accepted = false;
                        res.emitted_token = i;
                        return res;
                    }
                }
            }
            res.accepted = false;
            res.emitted_token = last_pos;
            return res;
        }
    } else {
        // Deterministic draft q(draft_tok) = 1 => max(0, p - q) = p[i] for i != draft_tok, 0 for draft_tok.
        for (int i = 0; i < V; ++i) {
            if (i == draft_tok) continue;
            const double pi = static_cast<double>(target_probs[static_cast<size_t>(i)]);
            if (pi > 0.0) {
                res_sum += pi;
                last_pos = i;
            }
        }
        if (res_sum > 1e-12) {
            const double r = u01(rng) * res_sum;
            double acc = 0.0;
            for (int i = 0; i < V; ++i) {
                if (i == draft_tok) continue;
                const double pi = static_cast<double>(target_probs[static_cast<size_t>(i)]);
                if (pi > 0.0) {
                    acc += pi;
                    if (acc >= r) {
                        res.accepted = false;
                        res.emitted_token = i;
                        return res;
                    }
                }
            }
            res.accepted = false;
            res.emitted_token = last_pos;
            return res;
        }
    }

    // Degenerate numerical fallback (e.g. p == q everywhere): sample directly from p.
    res.accepted = false;
    res.emitted_token = sample_from_probs_host(target_probs, seed, step_salt ^ 0x5555555555555555ULL);
    return res;
}

}  // namespace pinpoint
