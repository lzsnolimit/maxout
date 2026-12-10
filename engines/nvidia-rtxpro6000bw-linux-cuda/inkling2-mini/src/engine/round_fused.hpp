// Kernels of node D1 for a decode round: switches and counters. Host code (no device call).
// Launch code: src/engine/round_fused.cuh. Kernels: kernels/decode_fused.cuh. Notes: docs/idea-log-D1.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace mx {

enum FusedKernel {
    kFuDense = 0,   // dense GEMMs of a round with one small tile per CTA (k_fu_mgemm)
    kFuRoute,       // router top-8 with one thread per expert (k_fu_route)
    kFuQr,          // query clip, relative clip and relative logits in one launch (k_fu_qr)
    kFuCtrl3,       // the controller GEMMs of the 3 attention inputs in two launches of k_fu_mgemm
    kFuCount
};
inline const char* fused_kernel_name(int k) {
    static const char* names[kFuCount] = {"DENSE", "ROUTE", "QR", "CTRL3"};
    return (k >= 0 && k < kFuCount) ? names[k] : "?";
}
enum FusedFallback { kFfSwitch = 0, kFfShape, kFfAlign, kFfCount };

struct FusedSwitches {
    bool ref = false;     // MX_REF=1: all fused kernels off
    bool on[kFuCount] = {true, true, true, true};   // MX_FUSED=0: all off; MX_FUSED_<NAME>=0: one kernel off
    bool stats = false;   // MX_FAST_STATS=1: one JSON line with the counters when the engine is destroyed
};

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr.
// A value other than 0 or 1 is an error (as for the switches of fast_plan.hpp and fast_nodes.hpp).
template <class Get>
FusedSwitches read_fused_switches(Get get) {
    auto flag = [&](const std::string& name, bool dflt) {
        const char* v = get(name.c_str());
        if (!v || !*v) return dflt;
        if (v[0] == '0' && v[1] == 0) return false;
        if (v[0] == '1' && v[1] == 0) return true;
        throw std::runtime_error(name + " must be 0 or 1");
    };
    FusedSwitches s;
    s.ref = flag("MX_REF", false);
    s.stats = flag("MX_FAST_STATS", false);
    const bool all = flag("MX_FUSED", true);
    for (int k = 0; k < kFuCount; ++k) s.on[k] = flag(std::string("MX_FUSED_") + fused_kernel_name(k), true) && all && !s.ref;
    return s;
}

struct FusedCounters {
    uint64_t calls[kFuCount] = {};                 // calls that ran on the fused kernel
    uint64_t launches[kFuCount] = {};              // kernel launches of the fused path
    uint64_t fallback[kFuCount][kFfCount] = {};    // calls that went to the present path, by reason
};

// One JSON line.
inline std::string fused_counters_json(const FusedSwitches& sw, const FusedCounters& c) {
    std::string s = "{\"mx_fused_stats\": 1, \"MX_REF\": " + std::to_string(sw.ref ? 1 : 0);
    for (int k = 0; k < kFuCount; ++k) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      ", \"%s\": {\"on\": %d, \"calls\": %llu, \"launches\": %llu, \"fallback_switch\": %llu, \"fallback_shape\": %llu, "
                      "\"fallback_align\": %llu}",
                      fused_kernel_name(k), sw.on[k] ? 1 : 0, static_cast<unsigned long long>(c.calls[k]),
                      static_cast<unsigned long long>(c.launches[k]), static_cast<unsigned long long>(c.fallback[k][kFfSwitch]),
                      static_cast<unsigned long long>(c.fallback[k][kFfShape]), static_cast<unsigned long long>(c.fallback[k][kFfAlign]));
        s += buf;
    }
    s += "}";
    return s;
}

}  // namespace mx
