// Host rules of node Q1: the attention projections of one layer application of a prefill chunk in ONE launch of
// the stacked dense GEMM (kernels/fast_gemm_stack.cuh). No device code. Notes and numbers: docs/idea-log-Q1.md.
//
// Switches (environment):
//   MX_Q1=0            the present path (one dense GEMM launch for each projection). Default 1.
//   MX_REF=1           the reference path: node Q1 is off.
//   MX_Q1_MIN_ROWS=N   a chunk with fewer rows than N takes the present path (default kQ1MinRowsDefault).
//   MX_Q1_CHECK=1      compare mode (slow): after the stacked launch the present launches run on the same input
//                      and the device counts the output values that are different.
//   MX_FAST_STATS=1    one JSON line (mx_q1_stats) on stderr when the engine is destroyed.
// The output has the same bits for each value of these switches.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "core/hd.hpp"
#include "engine/fast_plan.hpp"

namespace mx {

// The CTA tile of the stacked launch: that of the dense variant "big2h" of mx::kDense2 (8 warps of 64 x 32,
// K step 32, 2 stages, 2 CTAs for each SM).
inline constexpr int kQ1Rows = 128;
inline constexpr int kQ1Cols = 128;
inline constexpr int kQ1Kc = 32;
inline constexpr int kQ1MaxParts = 8;
// Fewest rows of a chunk for the stacked launch. A decode round never takes it (rule of the hook). Not measured
// below 2,048 rows: 256 is the size where the model of docs/idea-log-Q1.md section 2 still gives a gain.
inline constexpr int kQ1MinRowsDefault = 256;

struct Q1Switches {
    bool ref = false;     // MX_REF=1
    bool on = true;       // MX_Q1 and not MX_REF
    bool stats = false;   // MX_FAST_STATS=1
    bool check = false;   // MX_Q1_CHECK=1
    int64_t min_rows = kQ1MinRowsDefault;
};

// Reads the switches. get(name) returns the value of an environment variable or nullptr. A flag value other
// than 0 or 1 is an error (as for the switches of fast_plan.hpp).
template <class Get>
Q1Switches read_q1_switches(Get&& get) {
    Q1Switches s;
    s.ref = read_switch(get, "MX_REF", false);
    s.on = read_switch(get, "MX_Q1", true) && !s.ref;
    s.stats = read_switch(get, "MX_FAST_STATS", false);
    s.check = read_switch(get, "MX_Q1_CHECK", false);
    const char* v = get("MX_Q1_MIN_ROWS");
    if (v && *v) {
        int64_t n = 0;
        for (const char* c = v; *c; ++c) {
            if (*c < '0' || *c > '9' || n > 100000000) throw std::invalid_argument("MX_Q1_MIN_ROWS must be a positive decimal integer");
            n = n * 10 + (*c - '0');
        }
        if (n < 1) throw std::invalid_argument("MX_Q1_MIN_ROWS must be a positive decimal integer");
        s.min_rows = n;
    }
    return s;
}

// For a measurement tool only (tools/mx_q1_prefill.cpp): -1 = the environment decides (default); 0 or 1 = the
// state of node Q1 for the next calls of this process. MX_REF=1 keeps the node off.
inline int& q1_force() {
    static int v = -1;
    return v;
}
MX_HD constexpr bool q1_enabled(bool sw_on, bool sw_ref, int force) { return force < 0 ? sw_on : (force != 0 && !sw_ref); }

// Reasons of the present launches in place of the stacked launch.
enum Q1Fallback { kQ1FbSwitch = 0, kQ1FbRows, kQ1FbShape, kQ1FbAlign, kQ1FbCount };
inline const char* q1_fallback_name(int f) {
    static const char* names[kQ1FbCount] = {"switch", "rows", "shape", "align"};
    return (f >= 0 && f < kQ1FbCount) ? names[f] : "?";
}

struct Q1Counters {
    uint64_t calls = 0;                    // layer applications that ran on the stacked launch
    uint64_t launches = 0;                 // stacked launches
    uint64_t parts = 0;                    // projections that these launches made
    uint64_t ctas = 0;                     // CTAs of these launches
    uint64_t fallback[kQ1FbCount] = {};    // layer applications that went to the present launches, by reason
    uint64_t check_runs = 0;               // compare runs of MX_Q1_CHECK (one for each projection)
};

// One JSON line. check_diffs: output values that were different in the compare runs (from the device).
inline std::string q1_counters_json(const Q1Switches& sw, const Q1Counters& c, uint64_t check_diffs) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_q1_stats\": 1, \"MX_REF\": %d, \"on\": %d, \"min_rows\": %lld, \"check\": %d, \"calls\": %llu, \"launches\": %llu, "
                  "\"parts\": %llu, \"ctas\": %llu, \"fallback_switch\": %llu, \"fallback_rows\": %llu, \"fallback_shape\": %llu, "
                  "\"fallback_align\": %llu, \"check_runs\": %llu, \"check_diffs\": %llu}",
                  sw.ref ? 1 : 0, sw.on ? 1 : 0, static_cast<long long>(sw.min_rows), sw.check ? 1 : 0, static_cast<unsigned long long>(c.calls),
                  static_cast<unsigned long long>(c.launches), static_cast<unsigned long long>(c.parts), static_cast<unsigned long long>(c.ctas),
                  static_cast<unsigned long long>(c.fallback[kQ1FbSwitch]), static_cast<unsigned long long>(c.fallback[kQ1FbRows]),
                  static_cast<unsigned long long>(c.fallback[kQ1FbShape]), static_cast<unsigned long long>(c.fallback[kQ1FbAlign]),
                  static_cast<unsigned long long>(c.check_runs), static_cast<unsigned long long>(check_diffs));
    return buf;
}

// One projection of the stack, as the host sees it (addresses as integers, so that host tests need no device).
struct Q1Part {
    uint64_t a_addr = 0;     // input, BF16 [M, a_stride]
    uint64_t w_addr = 0;     // weights, BF16 [N, K]
    uint64_t c_addr = 0;     // output, BF16 [M, c_stride]
    int64_t a_stride = 0;
    int64_t c_stride = 0;
    int64_t N = 0;
};

// Column tiles of a part with N outputs, and row tiles of a chunk of M rows.
MX_HD constexpr int64_t q1_col_tiles(int64_t N) { return (N + kQ1Cols - 1) / kQ1Cols; }
MX_HD constexpr int64_t q1_row_tiles(int64_t M) { return (M + kQ1Rows - 1) / kQ1Rows; }

struct Q1Plan {
    int reason = -1;                    // -1: the stacked launch can run; else a Q1Fallback
    int32_t tile0[kQ1MaxParts] = {};    // first grid column of each part
    int64_t col_tiles = 0;              // grid columns (sum of the column tiles of the parts)
    int64_t row_tiles = 0;              // grid rows
};

// The plan of one stacked launch, or the reason why the present launches must run.
//   rows:  M is at least min_rows.
//   shape: 1 .. kQ1MaxParts parts; the sizes are those of the fast dense kernel (fast_shape_ok); K is a multiple of
//          the K step; the strides hold a row; all 32-bit index values of the kernel fit.
//   align: the conditions of the fast dense kernel on the addresses (fast_align_ok); the output is a BF16 array.
// A host function (it uses the host rules of fast_plan.hpp).
inline constexpr Q1Plan q1_plan(const Q1Part* parts, int n, int64_t M, int64_t K, int64_t min_rows) {
    Q1Plan p;
    if (n < 1 || n > kQ1MaxParts || M < 1 || K < kQ1Kc || K % kQ1Kc != 0 || K > (1 << 24)) {
        p.reason = kQ1FbShape;
        return p;
    }
    if (M < min_rows) {
        p.reason = kQ1FbRows;
        return p;
    }
    int64_t tiles = 0;
    for (int i = 0; i < n; ++i) {
        const Q1Part& q = parts[i];
        if (!fast_shape_ok(M, q.N, K) || q.a_stride < K || q.c_stride < q.N || q.a_stride > 2147483647 || q.c_stride > 2147483647 ||
            q.N > (1 << 24) || M > (1 << 24)) {
            p.reason = kQ1FbShape;
            return p;
        }
        if (!fast_align_ok(q.a_addr, q.a_stride, q.w_addr, K * 2) || q.c_addr % 2 != 0 || q.a_addr == 0 || q.w_addr == 0 || q.c_addr == 0) {
            p.reason = kQ1FbAlign;
            return p;
        }
        p.tile0[i] = static_cast<int32_t>(tiles);
        tiles += q1_col_tiles(q.N);
    }
    p.col_tiles = tiles;
    p.row_tiles = q1_row_tiles(M);
    return p;
}

}  // namespace mx
