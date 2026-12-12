// Host-side parts of node E2 (the NVFP4 expert GEMM of a prefill chunk with the byte-permute decode,
// kernels/fast_gemm_rowsp.cuh): switch, rule, counters. No device code. Notes and numbers: docs/idea-log-E2.md.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "engine/fast_plan.hpp"

namespace mx {

// MX_E2=0: the present kernels run each call (k_nvr). Not set or 1: on. Any other value is an error.
// MX_REF=1 turns the fast expert kernels off before this node is asked.
struct E2Switch {
    bool on = true;
};
// get(name) returns the value of an environment variable or nullptr.
template <class Getenv>
E2Switch read_e2_switch(Getenv&& get) {
    E2Switch s;
    const char* v = get("MX_E2");
    if (!v || !*v) return s;
    if (std::strcmp(v, "0") == 0) s.on = false;
    else if (std::strcmp(v, "1") != 0) throw std::invalid_argument("MX_E2 must be 0 or 1");
    return s;
}

// The kernels of this node: the two forms of k_nvr that the engine rule uses for prefill chunks (the default map
// of MX_FAST_NVR), with the same tile, warps, K step and options.
enum E2Kernel { kE2R4K64 = 0, kE2R2K128, kE2KernelCount };
inline constexpr const char* e2_kernel_name(int k) { return k == kE2R4K64 ? "e2r4w8c2k64" : (k == kE2R2K128 ? "e2r2w8c2" : "?"); }
// The kernel of this node that has the form of the k_nvr variant v, or -1 (the variant has no form here).
inline constexpr int e2_kernel_of(const NvrVariant& v) {
    if (v.warps != 8 || v.ct != 2 || v.opt != 5) return -1;
    if (v.rt == 4 && v.kc == 64) return kE2R4K64;
    if (v.rt == 2 && v.kc == 128) return kE2R2K128;
    return -1;
}
static_assert(e2_kernel_of(kNvr[36]) == kE2R4K64 && e2_kernel_of(kNvr[37]) == kE2R2K128, "the default map of MX_FAST_NVR has a form in node E2");

// Why a call did not run here (the present kernel ran it).
enum E2Skip {
    kE2SkipSwitch = 0,   // MX_E2=0
    kE2SkipRound,        // the call is not a call of a prefill chunk (a decode or verify round, a benchmark)
    kE2SkipVariant,      // the rule gave a k_nvr variant that has no form here (another map of MX_FAST_NVR)
    kE2SkipWdef,         // the outer scale is not inside the weight (weight definition `exact`)
    kE2SkipTable,        // the table of the matrix set did not pass the sign check
    kE2SkipCount
};
inline constexpr const char* e2_skip_name(int s) {
    constexpr const char* names[kE2SkipCount] = {"switch", "round", "variant", "wdef", "table"};
    return (s >= 0 && s < kE2SkipCount) ? names[s] : "?";
}
// The decision for one NVFP4 expert call that the engine rule gave to the k_nvr variant `nvr`: the kernel of this
// node (0..) or -(1 + reason). table_ok: the table of the matrix set passed the sign check (asked only when the
// other conditions hold: pass true to get the decision before the table exists).
inline constexpr int e2_decide(const E2Switch& sw, bool chunk, int nvr, bool scale_in_weight, bool table_ok) {
    if (!sw.on) return -(1 + kE2SkipSwitch);
    if (!chunk) return -(1 + kE2SkipRound);
    const int k = (nvr >= 0 && nvr < kNvrCount) ? e2_kernel_of(kNvr[nvr]) : -1;
    if (k < 0) return -(1 + kE2SkipVariant);
    if (!scale_in_weight) return -(1 + kE2SkipWdef);
    if (!table_ok) return -(1 + kE2SkipTable);
    return k;
}

struct E2Counters {
    uint64_t calls = 0;                      // NVFP4 expert calls that the kernels of this node did
    uint64_t launches[kE2KernelCount] = {};  // by kernel
    uint64_t skip[kE2SkipCount] = {};        // calls that the present kernel did, by reason
    uint64_t tables = 0;                     // tables made (one for each set of expert matrices; 4 KiB for each expert)
    uint64_t table_bytes = 0;                // device bytes of the tables
    uint64_t tables_bad = 0;                 // tables that did not pass the sign check
    void clear() { *this = E2Counters{}; }
    uint64_t skips() const {
        uint64_t s = 0;
        for (uint64_t v : skip) s += v;
        return s;
    }
};
// Adds the decision of e2_decide to the counters. Returns true when a kernel of this node runs the call.
inline bool e2_count(E2Counters& c, int decision) {
    if (decision >= 0 && decision < kE2KernelCount) {
        c.calls++;
        c.launches[decision]++;
        return true;
    }
    const int reason = -decision - 1;
    if (reason < 0 || reason >= kE2SkipCount) throw std::invalid_argument("e2_count: no such decision");
    c.skip[reason]++;
    return false;
}
// One JSON object on one line.
inline std::string e2_counters_json(const E2Switch& sw, const E2Counters& c) {
    std::string j = "{\"mx_e2_stats\": 1, \"MX_E2\": " + std::to_string(sw.on ? 1 : 0) + ", \"calls\": " + std::to_string(c.calls);
    for (int k = 0; k < kE2KernelCount; ++k) j += std::string(", \"") + e2_kernel_name(k) + "\": " + std::to_string(c.launches[k]);
    for (int s = 0; s < kE2SkipCount; ++s) j += std::string(", \"skip_") + e2_skip_name(s) + "\": " + std::to_string(c.skip[s]);
    j += ", \"tables\": " + std::to_string(c.tables) + ", \"table_bytes\": " + std::to_string(c.table_bytes) + ", \"tables_bad\": " + std::to_string(c.tables_bad) + "}";
    return j;
}

// Grid of k_e2_codes for `per_expert` scale codes of each expert (strip: codes for each thread).
inline constexpr int64_t e2_code_blocks(int64_t per_expert, int strip) { return (per_expert + 256 * static_cast<int64_t>(strip) - 1) / (256 * static_cast<int64_t>(strip)); }

}  // namespace mx
