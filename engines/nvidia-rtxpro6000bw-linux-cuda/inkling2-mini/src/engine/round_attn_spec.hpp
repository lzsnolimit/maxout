// Attention of a verify round at long context (node D4): switches, plan and counters. Host code (no device
// call). Launch code: src/engine/round_attn_spec.cuh. Kernels: kernels/decode_attn_spec.cuh.
// Notes and numbers: docs/idea-log-D4.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx {

enum AttnSpecFallback { kAsSwitch = 0, kAsShape, kAsCount };

struct AttnSpecSwitches {
    bool ref = false;     // MX_REF=1: off
    bool on = true;       // MX_ATTN_SPEC=0: off (the present verify kernels run)
    bool local = true;    // MX_ATTN_SPEC_LOCAL=0: the local layers stay on the present kernels
    bool shrt = true;     // MX_ATTN_SPEC_SHORT=0: the global layers at short context (the rule of the engine) stay on the present kernels
    bool stats = false;   // MX_FAST_STATS=1: one JSON line with the counters when the engine is destroyed
    int ns = 0;           // MX_ATTN_SPEC_NS: stripes (CTAs per run and key group) of the logit launch, 1..32; 0 = by run count
    int ds = 0;           // MX_ATTN_SPEC_DS: parts of the 128 dimensions per CTA of the value launch (1, 2, 4); 0 = by run count
    // Node D7 (docs/idea-log-D4.md part 2): the compile-time instance of the kernels for a global layer.
    int glob = 1;         // MX_ATTN_SPEC_GLOBAL: 0 = the general instance for each layer; 1 = the global layers take their instance; 2 = measurement aid (see `alt`)
    int alt = 8;          // MX_ATTN_SPEC_ALT (1..4096), used with MX_ATTN_SPEC_GLOBAL=2: the calls for a global layer change between the
                          // general instance and the instance for global layers after each `alt` calls (8 = the global layer applications of a
                          // verify round), so ONE process gives both round times. Needs MX_SPEC_GRAPH=0 (a recorded graph keeps its kernels).
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr. A bad value is an error.
template <class Get>
AttnSpecSwitches read_attn_spec_switches(Get get) {
    auto flag = [&](const char* name, bool dflt) {
        const char* v = get(name);
        if (!v || !*v) return dflt;
        if (v[0] == '0' && v[1] == 0) return false;
        if (v[0] == '1' && v[1] == 0) return true;
        throw std::runtime_error(std::string(name) + " must be 0 or 1");
    };
    auto num = [&](const char* name, int64_t lo, int64_t hi) {
        const char* v = get(name);
        if (!v || !*v) return static_cast<int64_t>(0);
        char* end = nullptr;
        const long long x = std::strtoll(v, &end, 10);
        if (!end || *end != 0 || x < lo || x > hi) throw std::runtime_error(std::string(name) + ": bad value");
        return static_cast<int64_t>(x);
    };
    AttnSpecSwitches s;
    s.ref = flag("MX_REF", false);
    s.stats = flag("MX_FAST_STATS", false);
    s.on = flag("MX_ATTN_SPEC", true) && !s.ref;
    s.local = flag("MX_ATTN_SPEC_LOCAL", true);
    s.shrt = flag("MX_ATTN_SPEC_SHORT", true);
    s.ns = static_cast<int>(num("MX_ATTN_SPEC_NS", 0, 32));
    s.ds = static_cast<int>(num("MX_ATTN_SPEC_DS", 0, 4));
    if (s.ds == 3) throw std::runtime_error("MX_ATTN_SPEC_DS must be 0, 1, 2 or 4");
    {
        const char* v = get("MX_ATTN_SPEC_GLOBAL");
        if (v && *v) {
            if (v[1] != 0 || v[0] < '0' || v[0] > '2') throw std::runtime_error("MX_ATTN_SPEC_GLOBAL must be 0, 1 or 2");
            s.glob = v[0] - '0';
        }
    }
    if (const int64_t x = num("MX_ATTN_SPEC_ALT", 1, 4096); x > 0) s.alt = static_cast<int>(x);
    return s;
}

// Limits of the launch code (the size of the stripe maximum buffer).
inline constexpr int kAttnSpecMaxRuns = 64;
inline constexpr int kAttnSpecRunRows = 8;
inline constexpr int kAttnSpecMaxHeads = 64;
inline constexpr int kAttnSpecMaxNs = 32;

// Geometry of the two launches for a round of `runs` runs with kh key groups.
struct AttnSpecPlan {
    int ns;   // stripes of the logit launch: kh * ns * runs CTAs
    int ds;   // parts of the dimensions of the value launch: kh * ds * runs CTAs
};
// A CTA of these launches has 640 threads and 91 KB of shared memory, so one CTA runs on an SM at a time and the
// CTAs of a launch run in waves of kAttnSpecSms. Measured (docs/idea-log-D4.md): the time of the logit launch
// follows waves / stripes (8 runs x 19,000 keys: 1 stripe 1.19 ms, 2: 0.62, 3: 0.79, 6: 0.60, 8: 0.49, 16: 0.49).
// Rule for the stripes: the smallest count whose waves / stripes is within 10 % of the best one. A local layer
// and a global layer at short context have few key blocks: at most kAttnSpecShortNs stripes.
// Value launch: 2 parts of the dimensions below kAttnSpecValueCtas CTAs with 1 part, 4 parts below half of it.
inline constexpr int kAttnSpecSms = 188;
inline constexpr int kAttnSpecValueCtas = 96;
inline constexpr int kAttnSpecShortNs = 2;
// waves * 1000 / stripes for a launch of `ctas_per_stripe * ns` CTAs.
constexpr int attn_spec_cost(int ctas_per_stripe, int ns) { return ((ctas_per_stripe * ns + kAttnSpecSms - 1) / kAttnSpecSms) * 1000 / ns; }
constexpr AttnSpecPlan attn_spec_plan(int runs, int kh, bool is_long, const AttnSpecSwitches& sw) {
    AttnSpecPlan p{1, 1};
    const int per = kh * runs;
    const int cap = is_long ? kAttnSpecMaxNs : kAttnSpecShortNs;
    int best = attn_spec_cost(per, 1);
    for (int ns = 2; ns <= cap; ++ns) best = attn_spec_cost(per, ns) < best ? attn_spec_cost(per, ns) : best;
    while (p.ns < cap && attn_spec_cost(per, p.ns) * 10 > best * 11) ++p.ns;
    while (p.ds < 4 && per * p.ds < kAttnSpecValueCtas) p.ds *= 2;
    if (sw.ns > 0) p.ns = sw.ns;
    if (sw.ds > 0) p.ds = sw.ds;
    return p;
}

// What the launch code does with a call. 0: the kernels run; else 1 + AttnSpecFallback.
// global: a global layer (window 0). is_long: the engine counts the round as long context (its rule for the
// global layers). present_ok: the engine would run a staged verify kernel by its rule (the conditions of that
// kernel hold and no explicit kernel choice is set). max_pos: the largest position of a row.
constexpr int attn_spec_decide(const AttnSpecSwitches& sw, bool global, bool is_long, bool present_ok, int runs, int H, int KH, int window,
                               int64_t max_pos, int64_t cap, int64_t maxkeys) {
    if (!sw.on || (!global && !sw.local) || (global && !is_long && !sw.shrt)) return 1 + kAsSwitch;
    if (!present_ok || global != (window == 0) || runs < 1 || runs > kAttnSpecMaxRuns || KH < 1 || H != 3 * KH || H > kAttnSpecMaxHeads) return 1 + kAsShape;
    // A row has at most max_pos + 1 keys (global) or window keys (local); the scratch has maxkeys places per row.
    if (global ? (max_pos > cap || max_pos + 1 > maxkeys) : (window > cap + 1 || window > maxkeys)) return 1 + kAsShape;
    return 0;
}

// Node D7: true when a call that the launch code takes runs on the instance of the kernels for a global layer
// (GLOB = 1 of kernels/decode_attn_spec.cuh). The choice depends on the layer kind only, so a recorded launch
// graph (recorded per row count and context form) always holds the instance of its rounds.
// Not built, with numbers (docs/idea-log-D4.md part 2): an instance with the run length 8 at compile time too
// (5.79 against 5.62 ms at 16 runs x 83,000 keys: not faster, and it needs the rows of the round from the engine).
constexpr bool attn_spec_global_inst(const AttnSpecSwitches& sw, bool global) { return sw.glob != 0 && global; }

struct AttnSpecCounters {
    uint64_t calls = 0;                  // calls that ran on the kernels of this node
    uint64_t launches = 0;
    uint64_t fallback[kAsCount] = {};    // calls that went to the present kernels, by reason
    // Node D7.
    uint64_t calls_global = 0;           // calls that ran on the instance for a global layer
    std::vector<double> alt_ms[2];       // MX_ATTN_SPEC_GLOBAL=2: ms from the first call of a group of `alt` calls to the first call of the
                                         // next group ([0] groups on the general instance, [1] groups on the instance for a global layer)
};

// One JSON line.
inline std::string attn_spec_counters_json(const AttnSpecSwitches& sw, const AttnSpecCounters& c) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_attn_spec_stats\": 1, \"on\": %d, \"local\": %d, \"short\": %d, \"ns\": %d, \"ds\": %d, \"calls\": %llu, \"launches\": %llu, "
                  "\"fallback_switch\": %llu, \"fallback_shape\": %llu, \"global\": %d, \"alt\": %d, \"calls_global\": %llu",
                  sw.on ? 1 : 0, sw.local ? 1 : 0, sw.shrt ? 1 : 0, sw.ns, sw.ds, static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.launches),
                  static_cast<unsigned long long>(c.fallback[kAsSwitch]), static_cast<unsigned long long>(c.fallback[kAsShape]), sw.glob, sw.alt, static_cast<unsigned long long>(c.calls_global));
    std::string out = buf;
    if (sw.glob == 2) {
        // The group times of the measurement aid, in order (the first groups are the warm rounds of a tool).
        const char* names[2] = {"alt_ms_general", "alt_ms_global"};
        for (int k = 0; k < 2; ++k) {
            out += std::string(", \"") + names[k] + "\": [";
            for (size_t i = 0; i < c.alt_ms[k].size(); ++i) {
                std::snprintf(buf, sizeof(buf), i ? ", %.3f" : "%.3f", c.alt_ms[k][i]);
                out += buf;
            }
            out += "]";
        }
    }
    out += "}";
    return out;
}

}  // namespace mx
