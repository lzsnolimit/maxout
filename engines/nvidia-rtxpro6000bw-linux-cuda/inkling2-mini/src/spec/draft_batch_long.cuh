// Block attention of the batched draft step at long context (node D6): switches, plan, counters and launch code.
// Kernels: kernels/draft_batch_long.cuh. Included by src/spec/draft_batch.cuh. Notes and numbers:
// docs/idea-log-D6.md.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "kernels/draft_batch_long.cuh"

namespace mx {

struct DraftLongSwitches {
    // MX_DRAFT_LONG: 0 = the present kernels (k_draft_attn_b) for the global layer at long context; 1 (default) =
    // the two launches of kernels/draft_batch_long.cuh; 2 = measurement aid: the draft steps at long context
    // alternate between both forms (the first one runs the present kernel), so one process gives both times.
    // MX_REF=1: 0.
    int mode = 1;
    // MX_DRAFT_LONG_LOCAL (default 1): the two launches also for the local layers and for the global layer at
    // short context (in place of k_draft_attn_s), in each draft step that uses them for the global layer at long
    // context and, in mode 1, in each draft step at short context. 0: k_draft_attn_s.
    bool local = true;
    // MX_DRAFT_PROF=1: measurement aid: a device synchronisation after each part of a draft step and the time of
    // each part in the counter line (the draft step is slower with it).
    bool prof = false;
    bool stats = false;   // MX_FAST_STATS=1: one JSON line with the counters when the draft model is destroyed
    int ns = 0;           // MX_DRAFT_LONG_NS: stripes of the logit launch, 1..32; 0 = by stream count
    int ds = 0;           // MX_DRAFT_LONG_DS: parts of the 128 dimensions of the value launch (1, 2, 4); 0 = by stream count
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr. A bad value is an error.
template <class Get>
DraftLongSwitches read_draft_long_switches(Get get) {
    auto num = [&](const char* name, int64_t dflt, int64_t lo, int64_t hi) {
        const char* v = get(name);
        if (!v || !*v) return dflt;
        char* end = nullptr;
        const long long x = std::strtoll(v, &end, 10);
        if (!end || *end != 0 || x < lo || x > hi) throw std::runtime_error(std::string(name) + ": bad value");
        return static_cast<int64_t>(x);
    };
    DraftLongSwitches s;
    s.mode = static_cast<int>(num("MX_DRAFT_LONG", 1, 0, 2));
    if (num("MX_REF", 0, 0, 1) == 1) s.mode = 0;
    s.local = num("MX_DRAFT_LONG_LOCAL", s.local ? 1 : 0, 0, 1) == 1;
    s.stats = num("MX_FAST_STATS", 0, 0, 1) == 1;
    s.prof = num("MX_DRAFT_PROF", 0, 0, 1) == 1;
    s.ns = static_cast<int>(num("MX_DRAFT_LONG_NS", 0, 0, 32));
    s.ds = static_cast<int>(num("MX_DRAFT_LONG_DS", 0, 0, 4));
    if (s.ds == 3) throw std::runtime_error("MX_DRAFT_LONG_DS must be 0, 1, 2 or 4");
    return s;
}

inline constexpr int kDraftLongMaxNs = 32;
inline constexpr int kDraftLongSms = 188;
inline constexpr int kDraftLongValueCtas = 96;
inline constexpr int kDraftLongShortNs = 2;

// Geometry of the two launches for S streams with kh key groups. A CTA has 640 threads and 91 KB of shared
// memory, so one CTA runs on an SM at a time and the CTAs of a launch run in waves of kDraftLongSms (the rule
// and its numbers: node D4, docs/idea-log-D4.md). Stripes: the smallest count whose waves / stripes is within
// 10 % of the best one; a launch with few key blocks (a local layer, the global layer at short context) has at
// most kDraftLongShortNs stripes. Value launch: 2 parts of the dimensions below kDraftLongValueCtas CTAs with 1 part, 4
// parts below half of it.
struct DraftLongPlan {
    int ns, ds;
};
constexpr int draft_long_cost(int ctas_per_stripe, int ns) { return ((ctas_per_stripe * ns + kDraftLongSms - 1) / kDraftLongSms) * 1000 / ns; }
constexpr DraftLongPlan draft_long_plan(int S, int kh, bool is_long, const DraftLongSwitches& sw) {
    DraftLongPlan p{1, 1};
    const int per = kh * S;
    const int cap = is_long ? kDraftLongMaxNs : kDraftLongShortNs;
    int best = draft_long_cost(per, 1);
    for (int ns = 2; ns <= cap; ++ns) best = draft_long_cost(per, ns) < best ? draft_long_cost(per, ns) : best;
    while (p.ns < cap && draft_long_cost(per, p.ns) * 10 > best * 11) ++p.ns;
    while (p.ds < 4 && per * p.ds < kDraftLongValueCtas) p.ds *= 2;
    if (sw.ns > 0) p.ns = sw.ns;
    if (sw.ds > 0) p.ds = sw.ds;
    return p;
}

// Does draft step number `step_index` (a count of the draft steps at long context, from 0) use the two launches
// for its global layer? long_ctx: one stream or more has kShortCtx positions or more (the rule of the draft step).
constexpr bool draft_long_use(const DraftLongSwitches& sw, bool long_ctx, int H, int KH, uint64_t step_index) {
    if (!long_ctx || H != 3 * KH) return false;
    return sw.mode == 1 || (sw.mode == 2 && (step_index & 1) == 1);
}
// The same question for the local layers and for the global layer at short context (MX_DRAFT_LONG_LOCAL).
constexpr bool draft_long_use_local(const DraftLongSwitches& sw, bool long_ctx, int H, int KH, uint64_t step_index) {
    if (!sw.local || H != 3 * KH) return false;
    return long_ctx ? draft_long_use(sw, true, H, KH, step_index) : sw.mode == 1;
}

struct DraftLongCounters {
    uint64_t steps[2] = {};   // draft steps at long context: [0] present kernel, [1] the two launches
    double ms[2] = {};        // their time (the full draft step)
    double ms_min[2] = {};    // the shortest one
    void add(bool is_long, double step_ms) {
        const int k = is_long ? 1 : 0;
        if (steps[k] == 0 || step_ms < ms_min[k]) ms_min[k] = step_ms;
        ++steps[k];
        ms[k] += step_ms;
    }
};
// Parts of a draft step for MX_DRAFT_PROF.
enum DraftPart { kDpSetup = 0, kDpDense, kDpAttnLocal, kDpAttnGlobal, kDpHead, kDpSteps, kDpOut, kDpCount };
struct DraftProf {
    uint64_t steps = 0;
    double ms[kDpCount] = {};
};
inline std::string draft_prof_json(const DraftProf& p) {
    const double n = p.steps ? static_cast<double>(p.steps) : 1.0;
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_draft_prof\": 1, \"steps\": %llu, \"setup_ms\": %.4f, \"layer_dense_ms\": %.4f, \"attn_local_ms\": %.4f, \"attn_global_ms\": %.4f, "
                  "\"head_dense_ms\": %.4f, \"recurrent_steps_ms\": %.4f, \"copy_out_ms\": %.4f}",
                  static_cast<unsigned long long>(p.steps), p.ms[kDpSetup] / n, p.ms[kDpDense] / n, p.ms[kDpAttnLocal] / n, p.ms[kDpAttnGlobal] / n, p.ms[kDpHead] / n,
                  p.ms[kDpSteps] / n, p.ms[kDpOut] / n);
    return buf;
}

inline std::string draft_long_counters_json(const DraftLongSwitches& sw, const DraftLongCounters& c) {
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_draft_long_stats\": 1, \"mode\": %d, \"local\": %d, \"ns\": %d, \"ds\": %d, \"steps_present\": %llu, \"steps_long\": %llu, "
                  "\"ms_present\": %.4f, \"ms_long\": %.4f, \"ms_min_present\": %.4f, \"ms_min_long\": %.4f}",
                  sw.mode, sw.local ? 1 : 0, sw.ns, sw.ds, static_cast<unsigned long long>(c.steps[0]), static_cast<unsigned long long>(c.steps[1]),
                  c.steps[0] ? c.ms[0] / static_cast<double>(c.steps[0]) : 0.0, c.steps[1] ? c.ms[1] / static_cast<double>(c.steps[1]) : 0.0, c.ms_min[0], c.ms_min[1]);
    return buf;
}

#ifdef __CUDACC__
// The two launches for S streams. segmax: [S * 8 * H, ns].
inline void draft_long_logits(const mxd::DraftAttnBArgs& a, int S, float* segmax, int ns) {
    mxd::k_draft_long_logits<3><<<dim3(static_cast<unsigned>(a.KH * ns), static_cast<unsigned>(S)), static_cast<unsigned>(mxd::kDlThreads)>>>(a, segmax, ns);
}
inline void draft_long_values(const mxd::DraftAttnBArgs& a, int S, const float* segmax, int ns, int ds) {
    const dim3 grid(static_cast<unsigned>(a.KH * ds), static_cast<unsigned>(S));
    const unsigned th = static_cast<unsigned>(mxd::kDlThreads);
    if (ds == 1) mxd::k_draft_long_values<3, 1><<<grid, th>>>(a, segmax, ns);
    else if (ds == 2) mxd::k_draft_long_values<3, 2><<<grid, th>>>(a, segmax, ns);
    else mxd::k_draft_long_values<3, 4><<<grid, th>>>(a, segmax, ns);
}
inline void draft_long_attn(const mxd::DraftAttnBArgs& a, int S, float* segmax, const DraftLongPlan& p) {
    draft_long_logits(a, S, segmax, p.ns);
    draft_long_values(a, S, segmax, p.ns, p.ds);
}

#endif   // __CUDACC__ (a host test includes this file for the rules above)

}  // namespace mx
