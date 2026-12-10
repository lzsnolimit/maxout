// Host rules of sampled speculative rounds (node S1): the parameters of a request in the device form, and the
// random values. A random value depends only on (seed, generated-token index, use), so it does not depend on the
// other streams of a round, on the round in which the token is decided or on the number of drafts.
// Why the values of a token index can be used again after a rejection: the token at index t is a function of the
// tokens before t and of the 3 values of index t (draft sample, test, final sample). The drafts after the first
// rejection are dropped before any test or sample reads them, so the tokens before t do not depend on the values
// of index t, and for fixed tokens before t the accept rule gives the target distribution (docs/DRAFT_MODEL.md
// section 5). tests/cpp/test_spec_sample.cpp checks the joint distribution of 3 tokens.
#pragma once
#include <cmath>
#include <cstdint>

#include "core/sampling.hpp"
#include "spec/sample_dev.hpp"

namespace mx::spec {

// Lanes of mx::uniform01(seed, token index, lane). Lane 0 is plain host sampling (mx::sample_logits_host).
inline constexpr uint64_t kSsLaneAccept = 1, kSsLaneFinal = 2, kSsLaneDraft = 3;

// Speculative rounds support temperature, top-k, min-p and top-p. A request with penalties must use plain rounds.
inline bool ss_supported(const SamplingParams& sp) { return !sp.has_penalties(); }

// Passes of the top-k / top-p bisection of a draft row (SsParams::coarse): after 6 passes the interval of
// the threshold is 0.42 of a binade, so the lowest kept weight is at most a factor of about 1.4 below the exact one.
inline constexpr int kSsDraftCoarse = 6;

// Device parameters of a request for its target rows. A greedy request gives inv_t = 0.
inline SsParams ss_params(const SamplingParams& sp) {
    SsParams p;
    if (sp.greedy()) return p;
    p.inv_t = 1.0f / sp.temperature;
    p.top_p = sp.top_p;
    p.min_p = sp.min_p;
    p.top_k = sp.top_k;
    return p;
}
// Device parameters of a request for its draft rows: temperature * t_factor (1: the temperature of the target),
// the same filters, top-k and top-p in the coarse form (coarse = 0: the exact form).
inline SsParams ss_draft_params(const SamplingParams& sp, float t_factor = 1.0f, int coarse = kSsDraftCoarse) {
    SsParams p = ss_params(sp);
    if (sp.greedy()) return p;
    p.inv_t = 1.0f / (sp.temperature * t_factor);
    p.coarse = coarse;
    return p;
}

// Uniform value of the draft sample for the token index gen.
inline double ss_draft_u(uint64_t seed, int64_t gen) { return uniform01(seed, static_cast<uint64_t>(gen), kSsLaneDraft); }

// Uniform values of a run whose first new token has the index gen0: draft i is a candidate for index gen0 + i.
inline void ss_run_keys(uint64_t seed, int64_t gen0, SsRun& run) {
    for (int i = 0; i < 7; ++i) run.u_acc[i] = uniform01(seed, static_cast<uint64_t>(gen0 + i), kSsLaneAccept);
    for (int k = 0; k < 8; ++k) run.u_fin[k] = uniform01(seed, static_cast<uint64_t>(gen0 + k), kSsLaneFinal);
}

}  // namespace mx::spec
