// Attention of a verify round at long context (node D4): switches, plan and counters. Host code (no device
// call). Launch code: src/engine/round_attn_spec.cuh. Kernels: kernels/decode_attn_spec.cuh.
// Notes and numbers: docs/idea-log-D4.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mx {

enum AttnSpecFallback { kAsSwitch = 0, kAsShape, kAsCount };

struct AttnSpecSwitches {
    bool ref = false;     // MX_REF=1: off
    bool on = true;       // MX_ATTN_SPEC=0: off (the present verify kernels run)
    bool stats = false;   // MX_FAST_STATS=1: one JSON line with the counters when the engine is destroyed
    int ns = 0;           // MX_ATTN_SPEC_NS: stripes (CTAs per run and key group) of the logit launch, 1..32; 0 = by run count
    int ds = 0;           // MX_ATTN_SPEC_DS: parts of the 128 dimensions per CTA of the value launch (1, 2, 4); 0 = by run count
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
    s.ns = static_cast<int>(num("MX_ATTN_SPEC_NS", 0, 32));
    s.ds = static_cast<int>(num("MX_ATTN_SPEC_DS", 0, 4));
    if (s.ds == 3) throw std::runtime_error("MX_ATTN_SPEC_DS must be 0, 1, 2 or 4");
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
// Targets: CTAs of the logit launch (2 per SM of the card: a CTA has 1,024 threads, so 1 runs per SM and the
// others follow); CTAs of the value launch.
inline constexpr int kAttnSpecLogitCtas = 376;
inline constexpr int kAttnSpecValueCtas = 96;
constexpr AttnSpecPlan attn_spec_plan(int runs, int kh, const AttnSpecSwitches& sw) {
    AttnSpecPlan p{1, 1};
    const int per = kh * runs;
    p.ns = (kAttnSpecLogitCtas + per - 1) / per;
    if (p.ns > kAttnSpecMaxNs) p.ns = kAttnSpecMaxNs;
    while (p.ds < 4 && per * p.ds < kAttnSpecValueCtas) p.ds *= 2;
    if (sw.ns > 0) p.ns = sw.ns;
    if (sw.ds > 0) p.ds = sw.ds;
    return p;
}

// What the launch code does with a call. 0: the kernels run; else 1 + AttnSpecFallback.
// present_ok: the engine would run a staged verify kernel by its rule for a global layer at long context (its
// conditions hold and no explicit kernel choice is set).
constexpr int attn_spec_decide(const AttnSpecSwitches& sw, bool present_ok, int runs, int H, int KH, int window, int64_t max_pos, int64_t cap,
                               int64_t maxkeys) {
    if (!sw.on) return 1 + kAsSwitch;
    if (!present_ok || window != 0 || runs < 1 || runs > kAttnSpecMaxRuns || KH < 1 || H != 3 * KH || H > kAttnSpecMaxHeads || max_pos > cap ||
        max_pos + 1 > maxkeys)
        return 1 + kAsShape;
    return 0;
}

struct AttnSpecCounters {
    uint64_t calls = 0;                  // calls that ran on the kernels of this node
    uint64_t launches = 0;
    uint64_t fallback[kAsCount] = {};    // calls that went to the present kernels, by reason
};

// One JSON line.
inline std::string attn_spec_counters_json(const AttnSpecSwitches& sw, const AttnSpecCounters& c) {
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_attn_spec_stats\": 1, \"on\": %d, \"ns\": %d, \"ds\": %d, \"calls\": %llu, \"launches\": %llu, "
                  "\"fallback_switch\": %llu, \"fallback_shape\": %llu}",
                  sw.on ? 1 : 0, sw.ns, sw.ds, static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.launches),
                  static_cast<unsigned long long>(c.fallback[kAsSwitch]), static_cast<unsigned long long>(c.fallback[kAsShape]));
    return buf;
}

}  // namespace mx
