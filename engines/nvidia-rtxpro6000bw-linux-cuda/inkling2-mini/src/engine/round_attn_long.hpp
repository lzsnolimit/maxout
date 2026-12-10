// Attention of a decode round at long context (node D3): switches, plan and counters. Host code (no device
// call). Launch code: src/engine/round_attn_long.cuh. Kernels: kernels/decode_attn_long.cuh.
// Notes and numbers: docs/idea-log-D3.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mx {

enum AttnLongFallback { kAlSwitch = 0, kAlShape, kAlShort, kAlCount };

struct AttnLongSwitches {
    bool ref = false;          // MX_REF=1: off
    bool on = true;            // MX_ATTN_LONG=0: off (the present round kernel runs)
    bool stats = false;        // MX_FAST_STATS=1: one JSON line with the counters when the engine is destroyed
    bool aos = true;           // MX_ATTN_LONG_AOS=0: the logits in one array per head (the layout of the present kernel)
    int64_t min_keys = 4096;   // MX_ATTN_LONG_MIN: the kernels run when the longest row has this many keys or more
    int ns = 0;                // MX_ATTN_LONG_NS: stripes (CTAs per row and key group) of the logit launch, 1..32; 0 = by row count
    int ds = 0;                // MX_ATTN_LONG_DS: parts of the 128 dimensions per CTA of the value launch (1, 2, 4); 0 = by row count
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr. A bad value is an error.
template <class Get>
AttnLongSwitches read_attn_long_switches(Get get) {
    auto flag = [&](const char* name, bool dflt) {
        const char* v = get(name);
        if (!v || !*v) return dflt;
        if (v[0] == '0' && v[1] == 0) return false;
        if (v[0] == '1' && v[1] == 0) return true;
        throw std::runtime_error(std::string(name) + " must be 0 or 1");
    };
    auto num = [&](const char* name, int64_t dflt, int64_t lo, int64_t hi) {
        const char* v = get(name);
        if (!v || !*v) return dflt;
        char* end = nullptr;
        const long long x = std::strtoll(v, &end, 10);
        if (!end || *end != 0 || x < lo || x > hi) throw std::runtime_error(std::string(name) + ": bad value");
        return static_cast<int64_t>(x);
    };
    AttnLongSwitches s;
    s.ref = flag("MX_REF", false);
    s.stats = flag("MX_FAST_STATS", false);
    s.on = flag("MX_ATTN_LONG", true) && !s.ref;
    s.aos = flag("MX_ATTN_LONG_AOS", true);
    s.min_keys = num("MX_ATTN_LONG_MIN", s.min_keys, 1, INT64_MAX);
    s.ns = static_cast<int>(num("MX_ATTN_LONG_NS", 0, 0, 32));
    s.ds = static_cast<int>(num("MX_ATTN_LONG_DS", 0, 0, 4));
    if (s.ds == 3) throw std::runtime_error("MX_ATTN_LONG_DS must be 0, 1, 2 or 4");
    return s;
}

// Limits of the launch code (the size of the stripe maximum buffer).
inline constexpr int kAttnLongMaxRows = 64;
inline constexpr int kAttnLongMaxHeads = 64;
inline constexpr int kAttnLongMaxNs = 32;

// Geometry of the two launches for a round of `rows` rows with kh key groups (measured rules, docs/idea-log-D3.md).
struct AttnLongPlan {
    int ns;   // stripes of the logit launch: kh * ns * rows CTAs
    int ds;   // parts of the dimensions of the value launch: kh * ds * rows CTAs
};
// Targets: CTAs of the logit launch, CTAs of the value launch.
inline constexpr int kAttnLongLogitCtas = 128;
inline constexpr int kAttnLongValueCtas = 128;
constexpr AttnLongPlan attn_long_plan(int rows, int kh, const AttnLongSwitches& sw) {
    AttnLongPlan p{1, 1};
    const int per = kh * rows;
    p.ns = (kAttnLongLogitCtas + per - 1) / per;
    if (p.ns > kAttnLongMaxNs) p.ns = kAttnLongMaxNs;
    while (p.ds < 4 && per * p.ds < kAttnLongValueCtas) p.ds *= 2;
    if (sw.ns > 0) p.ns = sw.ns;
    if (sw.ds > 0) p.ds = sw.ds;
    return p;
}

// What the launch code does with a call. 0: the kernels run; else 1 + AttnLongFallback.
constexpr int attn_long_decide(const AttnLongSwitches& sw, bool present_is_blk, bool global, int rows, int H, int KH, int64_t max_pos) {
    if (!sw.on) return 1 + kAlSwitch;
    if (!present_is_blk || !global || rows < 1 || rows > kAttnLongMaxRows || KH < 1 || H != 3 * KH || H > kAttnLongMaxHeads) return 1 + kAlShape;
    if (max_pos + 1 < sw.min_keys) return 1 + kAlShort;
    return 0;
}

struct AttnLongCounters {
    uint64_t calls = 0;                  // calls that ran on the long-context kernels
    uint64_t launches = 0;
    uint64_t fallback[kAlCount] = {};    // calls that went to the present kernel, by reason
};

// One JSON line.
inline std::string attn_long_counters_json(const AttnLongSwitches& sw, const AttnLongCounters& c) {
    char buf[400];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_attn_long_stats\": 1, \"on\": %d, \"aos\": %d, \"min_keys\": %lld, \"ns\": %d, \"ds\": %d, "
                  "\"calls\": %llu, \"launches\": %llu, \"fallback_switch\": %llu, \"fallback_shape\": %llu, \"fallback_short\": %llu}",
                  sw.on ? 1 : 0, sw.aos ? 1 : 0, static_cast<long long>(sw.min_keys), sw.ns, sw.ds,
                  static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.launches),
                  static_cast<unsigned long long>(c.fallback[kAlSwitch]), static_cast<unsigned long long>(c.fallback[kAlShape]),
                  static_cast<unsigned long long>(c.fallback[kAlShort]));
    return buf;
}

}  // namespace mx
