// Host-side parts of node E2 (the NVFP4 expert GEMM of a prefill chunk with the byte-permute decode,
// kernels/fast_gemm_rowsp.cuh, and its forms with fewer live registers, kernels/fast_gemm_rowsq.cuh, node H1b):
// switch, rule, counters. No device code. Notes and numbers: docs/idea-log-E2.md, docs/idea-log-H1b.md.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "engine/fast_plan.hpp"

namespace mx {

// Node H1b: the forms of k_nvq (kernels/fast_gemm_rowsq.cuh). A form runs a chunk call in place of
// k_nvp<4, 8, 2, 64> (kE2R4K64). 0: no form (k_nvp runs the call).
//   1: 128 rows x 128 columns, 8 warps, 2 CTAs for each SM (row tiles of 128 rows);
//   2: 128 rows x 128 columns, 4 warps with 4 column tiles, 2 CTAs for each SM (row tiles of 128 rows);
//   3: 64 rows x 128 columns, 8 warps, 3 CTAs for each SM (the row tiles of k_nvp).
inline constexpr int kE2QFormCount = 4;
// THE TWO CONSTANTS OF THE NODE: the form for the gate/up matrix and for the down matrix when MX_E2_Q is not set.
// Set them from the line "b_best" of the card script (H1b_card.sh); 0 = the matrix keeps k_nvp.
inline constexpr int kE2QFormGateUp = 1;
inline constexpr int kE2QFormDown = 1;
// A form runs a call only when the call has this mean of rows or more for each expert with rows. The card script
// measures the forms at chunks of 2,048 rows, where the mean is 128 or more (16,384 rows, 128 experts). A call with
// a smaller mean (the last chunk of a prompt) was not measured and keeps k_nvp.
inline constexpr int kE2QMinMean = 128;
enum E2Matrix { kE2MatGateUp = 0, kE2MatDown, kE2MatCount };
// The matrix of a call from its shape: gate/up has K = N (2,304 x 2,304), down has K < N (2,304 x 1,152).
inline constexpr int e2_matrix_of(int64_t N, int64_t K) { return K >= N ? kE2MatGateUp : kE2MatDown; }

// MX_E2=0: the present kernels run each call (k_nvr). Not set or 1: on. Any other value is an error.
// MX_REF=1 turns the fast expert kernels off before this node is asked.
// MX_E2_Q (node H1b): not set or 1: on, the forms of kE2QFormGateUp and kE2QFormDown. 0: off (each call runs the
// kernel that it runs without node H1b). Two digits "GD" (each 0..3): the form G for gate/up and the form D for
// down (measurements). Any other value is an error.
struct E2Switch {
    bool on = true;
    int q[kE2MatCount] = {kE2QFormGateUp, kE2QFormDown};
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
// The switch with MX_E2_Q too (the launch code uses this function).
template <class Getenv>
E2Switch read_e2_switches(Getenv&& get) {
    E2Switch s = read_e2_switch(get);
    const char* v = get("MX_E2_Q");
    if (!v || !*v || std::strcmp(v, "1") == 0) return s;
    if (std::strcmp(v, "0") == 0) {
        s.q[kE2MatGateUp] = s.q[kE2MatDown] = 0;
        return s;
    }
    if (v[0] < '0' || v[0] > '3' || v[1] < '0' || v[1] > '3' || v[2] != 0) throw std::invalid_argument("MX_E2_Q must be 0, 1 or two digits 0..3 (gate/up, down)");
    s.q[kE2MatGateUp] = v[0] - '0';
    s.q[kE2MatDown] = v[1] - '0';
    return s;
}

// The kernels of this node: the two forms of k_nvr that the engine rule uses for prefill chunks (the default map
// of MX_FAST_NVR), with the same tile, warps, K step and options.
// Node H1b (k_nvq): kE2Q8 = form 1, kE2Q8W4 = form 2, kE2Q4M3 = form 3. The rule of the engine does not give a call
// to these kernels; e2_q_form does.
enum E2Kernel { kE2R4K64 = 0, kE2R2K128, kE2Q8, kE2Q8W4, kE2Q4M3, kE2KernelCount };
inline constexpr const char* e2_kernel_name(int k) {
    constexpr const char* names[kE2KernelCount] = {"e2r4w8c2k64", "e2r2w8c2", "e2q8w8c2k64", "e2q8w4c4k64", "e2q4w8c2k64m3"};
    return (k >= 0 && k < kE2KernelCount) ? names[k] : "?";
}
// Threads of one CTA of the kernel.
inline constexpr int e2_kernel_threads(int k) { return k == kE2Q8W4 ? 32 * 4 : 32 * 8; }
// The kernel and the row tile of a form (1..3). The column tile of each form is that of k_nvp (128 columns).
inline constexpr int e2_form_kernel(int form) { return form == 1 ? kE2Q8 : (form == 2 ? kE2Q8W4 : kE2Q4M3); }
inline constexpr int e2_form_rows(int form) { return form == 3 ? 64 : 128; }
// The kernel of this node that has the grid and the tiles of the k_nvr variant v, or -1 (the variant has no form
// here).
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

// Node H1b. Why a call that k_nvp<4, 8, 2, 64> can run did not get a form of k_nvq (k_nvp ran it).
enum E2QSkip {
    kE2QSkipSwitch = 0,   // the form of the matrix is 0 (MX_E2_Q=0, or the constant of the matrix is 0)
    kE2QSkipMean,         // the call has fewer than kE2QMinMean rows for each expert with rows
    kE2QSkipCount
};
inline constexpr const char* e2_q_skip_name(int s) {
    constexpr const char* names[kE2QSkipCount] = {"switch", "mean"};
    return (s >= 0 && s < kE2QSkipCount) ? names[s] : "?";
}
// The form of k_nvq for one NVFP4 expert call (N, K) with `rows` sorted rows of `experts_used` experts that the
// engine rule gave to the k_nvr variant `nvr`, asked BEFORE the row tiles are made:
//   1..3: the form (the caller makes row tiles of e2_form_rows and, when the table of the matrix set passed its
//         check, launches e2_form_kernel);
//   0: node E2 does not run the call with k_nvp<4, 8, 2, 64> (the switch MX_E2, a round, another variant, the
//      weight definition): nothing changes, and e2_decide gives the reason;
//   -(1 + reason of E2QSkip): k_nvp<4, 8, 2, 64> runs the call.
// So a form is used only for a call that node E2 runs today with kE2R4K64, and each other call keeps its tiles and
// its kernel.
inline constexpr int e2_q_form(const E2Switch& sw, bool chunk, int nvr, bool scale_in_weight, int64_t N, int64_t K, int64_t rows, int64_t experts_used) {
    if (e2_decide(sw, chunk, nvr, scale_in_weight, true) != kE2R4K64) return 0;
    const int f = sw.q[e2_matrix_of(N, K)];
    if (f < 1 || f >= kE2QFormCount) return -(1 + kE2QSkipSwitch);
    if (experts_used < 1 || rows < static_cast<int64_t>(kE2QMinMean) * experts_used) return -(1 + kE2QSkipMean);
    return f;
}

struct E2Counters {
    uint64_t calls = 0;                      // NVFP4 expert calls that the kernels of this node did
    uint64_t launches[kE2KernelCount] = {};  // by kernel
    uint64_t skip[kE2SkipCount] = {};        // calls that the present kernel did, by reason
    uint64_t tables = 0;                     // tables made (one for each set of expert matrices; 4 KiB for each expert)
    uint64_t table_bytes = 0;                // device bytes of the tables
    uint64_t tables_bad = 0;                 // tables that did not pass the sign check
    uint64_t q_skip[kE2QSkipCount] = {};     // node H1b: calls of kE2R4K64 that did not get a form of k_nvq, by reason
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
// Adds the result of e2_q_form to the counters. Returns the form (0: no form).
inline int e2_q_count(E2Counters& c, int form) {
    if (form >= 0) return form;
    const int reason = -form - 1;
    if (reason >= kE2QSkipCount) throw std::invalid_argument("e2_q_count: no such result");
    c.q_skip[reason]++;
    return 0;
}
// One JSON object on one line. MX_E2_Q: 10 x form of gate/up + form of down.
inline std::string e2_counters_json(const E2Switch& sw, const E2Counters& c) {
    std::string j = "{\"mx_e2_stats\": 1, \"MX_E2\": " + std::to_string(sw.on ? 1 : 0) + ", \"MX_E2_Q\": " + std::to_string(10 * sw.q[kE2MatGateUp] + sw.q[kE2MatDown]) + ", \"calls\": " + std::to_string(c.calls);
    for (int k = 0; k < kE2KernelCount; ++k) j += std::string(", \"") + e2_kernel_name(k) + "\": " + std::to_string(c.launches[k]);
    for (int s = 0; s < kE2SkipCount; ++s) j += std::string(", \"skip_") + e2_skip_name(s) + "\": " + std::to_string(c.skip[s]);
    for (int s = 0; s < kE2QSkipCount; ++s) j += std::string(", \"q_skip_") + e2_q_skip_name(s) + "\": " + std::to_string(c.q_skip[s]);
    j += ", \"tables\": " + std::to_string(c.tables) + ", \"table_bytes\": " + std::to_string(c.table_bytes) + ", \"tables_bad\": " + std::to_string(c.tables_bad) + "}";
    return j;
}

// Grid of k_e2_codes for `per_expert` scale codes of each expert (strip: codes for each thread).
inline constexpr int64_t e2_code_blocks(int64_t per_expert, int strip) { return (per_expert + 256 * static_cast<int64_t>(strip) - 1) / (256 * static_cast<int64_t>(strip)); }

}  // namespace mx
