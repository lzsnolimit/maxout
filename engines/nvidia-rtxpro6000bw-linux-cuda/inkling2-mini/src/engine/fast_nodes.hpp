// Host side of the fast node kernels of the product path (node P2: the prefill chunk outside the GEMM
// kernels): switches, counters, and the index rules that host tests and device code share. No device code.
// Design and measured numbers: docs/idea-log-P2.md. Rules: docs/PRODUCT_PATH.md section 1 (each fast kernel is
// bit-identical to the reference kernel that it replaces, has a switch and a counter, and MX_REF=1 turns it off).
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "cache/kv_ring.hpp"
#include "core/hd.hpp"

namespace mx {

// Fast node kernels. Each one has the switch MX_FAST_<name> (default 1).
enum NodeKernel {
    kNkAttn = 0,   // attention kernel (replaces k_attn)
    kNkConv,       // short convolutions with their state update (replaces k_sconv + k_state_update)
    kNkAct,        // SwiGLU (replaces k_swiglu)
    kNkQr,         // q and r clip and relative logits (replaces 2 x k_l2_clip, k_rel_logits)
    kNkKv,         // K/V finish: key clip and value norm (replaces k_kv_finish)
    kNkMix,        // block attention residual mix (replaces k_mix)
    kNkCtrl,       // loop controllers: pair norm and blend + norm (replaces k_pair_rms, k_blend_norm)
    kNkCount
};
inline const char* node_kernel_name(int k) {
    static const char* names[kNkCount] = {"ATTN", "CONV", "ACT", "QR", "KV", "MIX", "CTRL"};
    return (k >= 0 && k < kNkCount) ? names[k] : "?";
}

enum NodeFallback { kNfSwitch = 0, kNfShape, kNfAlign, kNfCount };

struct NodeSwitches {
    bool ref = false;     // MX_REF=1: all fast node kernels off
    bool on[kNkCount] = {true, true, true, true, true, true, true};
    bool stats = false;   // MX_FAST_STATS=1: one JSON line with the counters when the engine is destroyed
    bool check = false;   // MX_FAST_CHECK=1: each fast node kernel is followed by its reference kernel on the
                          // same input and a device compare of the two outputs (slow; counts different values)
    int64_t attn_warps = 16;      // MX_FAST_ATTN_WARPS: warps of one CTA of the attention logit kernel, 1..32 (same output)
    int64_t attn_rw = 2;          // MX_FAST_ATTN_RW: rows of one warp of the fused attention kernel, 1, 2 or 4 (same output)
    int64_t attn_abl = 0;         // MX_FAST_ATTN_ABL: measurement only, parts of the fused kernel are left out (wrong output)
    bool attn_fused = true;       // MX_FAST_ATTN_FUSED: 1 = the fused attention kernel k_fast_attn2 (1 launch); 0 = the two
                                  // kernels k_fast_attn_logits and k_fast_attn_values (same output)
    bool attn3_reg = true;        // MX_FAST_ATTN3_REG: attention version 2: 1 = k_fast_attn3r (logits stay in registers); 0 = the
                                  // first kernel k_fast_attn3 (logits in the scratch); same output
    bool attn3_split = false;     // MX_FAST_ATTN3_SPLIT: 1 = k_fast_attn3r as two launches (sweeps 1 and 2, then sweep 3); 0 = one
                                  // launch (measured: 106.2 against 112.1 ms); same output
    int64_t logit_rows = 0;   // MX_LOGIT_ROWS=N: the logit buffer holds N rows (0: one row per chunk row, the
                              // reference size). A prefill needs the logits of the last row only.
    // N7 hook begin
    bool attn4 = true;            // MX_FAST_ATTN4: attention version 2, global layer with far keys (engine/fast_nodes_attn4.hpp):
                                  // 1 = the far keys on the kernels of kernels/fast_nodes_attn4.cuh (six launches); 0 =
                                  // k_fast_attn3r for all keys; same output
    int64_t attn4_variant = -1;   // MX_FAST_ATTN4_VARIANT: shape of the far kernels, 0..4 (mx::attn4_part; same output);
                                  // not set (-1): the shape for the row count of the chunk (mx::attn4_shape)
    // N7 hook end
    // N8 hook begin
    bool n8 = true;               // MX_N8: attention version 2, local layer (engine/fast_nodes_attn5.hpp): 1 = the kernel of
                                  // kernels/fast_nodes_attn5.cuh; 0 = k_fast_attn3r; same output
    int64_t n8_shape = -1;        // MX_N8_SHAPE: CTA shape of that kernel, 0..3 (mx::attn5_rt; same output); not set (-1): the
                                  // shape for the row count of the chunk (mx::attn5_shape)
    // N8 hook end
};

// Rows of the logit buffer for chunks of up to max_chunk rows.
MX_HD constexpr int64_t logit_rows_of(int64_t setting, int64_t max_chunk) { return setting > 0 && setting < max_chunk ? setting : max_chunk; }
// Device memory that the smaller logit buffer saves, in GiB (0 with the reference size).
MX_HD constexpr double logit_saved_gib(int64_t setting, int64_t max_chunk, int64_t vocab_padded) {
    return static_cast<double>(max_chunk - logit_rows_of(setting, max_chunk)) * static_cast<double>(vocab_padded) * 4.0 / 1073741824.0;
}

// Reads the switches. `get(name)` returns the value of an environment variable or nullptr.
// A value other than 0 or 1 is an error (as for the switches of fast_plan.hpp).
template <class Get>
NodeSwitches read_node_switches(Get get) {
    auto flag = [&](const std::string& name, bool dflt) {
        const char* v = get(name.c_str());
        if (!v || !*v) return dflt;
        if (v[0] == '0' && v[1] == 0) return false;
        if (v[0] == '1' && v[1] == 0) return true;
        throw std::runtime_error(name + " must be 0 or 1");
    };
    NodeSwitches s;
    s.ref = flag("MX_REF", false);
    s.stats = flag("MX_FAST_STATS", false);
    s.check = flag("MX_FAST_CHECK", false);
    s.attn_fused = flag("MX_FAST_ATTN_FUSED", true);
    s.attn3_reg = flag("MX_FAST_ATTN3_REG", true);
    s.attn3_split = flag("MX_FAST_ATTN3_SPLIT", false);
    // A decimal integer of an environment variable; -1 when the variable is not set.
    auto number = [&](const char* name) -> int64_t {
        const char* v = get(name);
        if (!v || !*v) return -1;
        int64_t n = 0;
        for (const char* c = v; *c; ++c) {
            if (*c < '0' || *c > '9' || n > 100000000) throw std::runtime_error(std::string(name) + " must be a decimal integer");
            n = n * 10 + (*c - '0');
        }
        return n;
    };
    if (const int64_t n = number("MX_LOGIT_ROWS"); n >= 0) {
        if (n < 1) throw std::runtime_error("MX_LOGIT_ROWS must be a positive integer");
        s.logit_rows = n;
    }
    if (const int64_t n = number("MX_FAST_ATTN_RW"); n >= 0) {
        if (n != 1 && n != 2 && n != 4) throw std::runtime_error("MX_FAST_ATTN_RW must be 1, 2 or 4");
        s.attn_rw = n;
    }
    if (const int64_t n = number("MX_FAST_ATTN_ABL"); n >= 0) s.attn_abl = n;
    // N7 hook begin
    s.attn4 = flag("MX_FAST_ATTN4", true);
    if (const int64_t n = number("MX_FAST_ATTN4_VARIANT"); n >= 0) {
        if (n > 4) throw std::runtime_error("MX_FAST_ATTN4_VARIANT must be 0..4");
        s.attn4_variant = n;
    }
    // N7 hook end
    // N8 hook begin
    s.n8 = flag("MX_N8", true);
    if (const int64_t n = number("MX_N8_SHAPE"); n >= 0) {
        if (n > 3) throw std::runtime_error("MX_N8_SHAPE must be 0..3");
        s.n8_shape = n;
    }
    // N8 hook end
    if (const int64_t n = number("MX_FAST_ATTN_WARPS"); n >= 0) {
        if (n < 1 || n > 32) throw std::runtime_error("MX_FAST_ATTN_WARPS must be 1..32");
        s.attn_warps = n;
    }
    for (int k = 0; k < kNkCount; ++k) s.on[k] = flag(std::string("MX_FAST_") + node_kernel_name(k), true) && !s.ref;
    return s;
}

struct NodeCounters {
    uint64_t calls[kNkCount] = {};                 // calls that ran on the fast kernel
    uint64_t launches[kNkCount] = {};              // kernel launches of the fast path
    uint64_t fallback[kNkCount][kNfCount] = {};    // calls that went to the reference kernel, by reason
    uint64_t check_runs[kNkCount] = {};            // compare runs of MX_FAST_CHECK
};

// One JSON line. check_diffs: values that were different in the compare runs (from the device), per kernel.
inline std::string node_counters_json(const NodeSwitches& sw, const NodeCounters& c, const uint64_t* check_diffs) {
    std::string s = "{\"mx_fast_node_stats\": 1, \"MX_REF\": " + std::to_string(sw.ref ? 1 : 0) + ", \"check\": " +
                    std::to_string(sw.check ? 1 : 0);
    for (int k = 0; k < kNkCount; ++k) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      ", \"%s\": {\"on\": %d, \"calls\": %llu, \"launches\": %llu, \"fallback_switch\": %llu, \"fallback_shape\": %llu, "
                      "\"fallback_align\": %llu, \"check_runs\": %llu, \"check_diffs\": %llu}",
                      node_kernel_name(k), sw.on[k] ? 1 : 0, static_cast<unsigned long long>(c.calls[k]),
                      static_cast<unsigned long long>(c.launches[k]), static_cast<unsigned long long>(c.fallback[k][kNfSwitch]),
                      static_cast<unsigned long long>(c.fallback[k][kNfShape]), static_cast<unsigned long long>(c.fallback[k][kNfAlign]),
                      static_cast<unsigned long long>(c.check_runs[k]), static_cast<unsigned long long>(check_diffs ? check_diffs[k] : 0));
        s += buf;
    }
    s += "}";
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Attention: the keys of one query as contiguous runs.
// The query at `pos` reads the key positions lo .. pos in ascending order (mx::key_range). Key index jj is the
// key position lo + jj. The keys before the chunk (position < pos0) are in the cache at slot = position mod cap:
// at most two contiguous slot runs. The other keys are rows of the chunk buffer.
//   jj in [0, n1):       cache slot s0 + jj
//   jj in [n1, ncache):  cache slot jj - n1
//   jj in [ncache, n):   chunk row c0 + jj - ncache
struct KeyRuns {
    int64_t n;        // number of keys
    int64_t n1;       // keys of the first cache run
    int64_t ncache;   // keys that come from the cache
    int64_t s0;       // first cache slot
    int64_t c0;       // chunk row of the first key that comes from the chunk
};
// Runs of the key positions lo .. pos (lo >= 0, pos0 - lo <= cap).
MX_HD constexpr KeyRuns key_runs_from(int64_t lo, int64_t pos, int64_t pos0, int64_t cap) {
    const int64_t ncache = lo < pos0 ? pos0 - lo : 0;
    const int64_t s0 = ncache > 0 ? cache_slot(lo, cap) : 0;
    const int64_t n1 = ncache < cap - s0 ? ncache : cap - s0;
    const int64_t c0 = (lo > pos0 ? lo : pos0) - pos0;
    return {pos - lo + 1, n1, ncache, s0, c0};
}
MX_HD constexpr KeyRuns key_runs(int64_t pos, int64_t pos0, int window, int64_t cap) {
    return key_runs_from(key_range(pos, window).lo, pos, pos0, cap);
}
// Row of key index jj: a cache slot (from_chunk = false) or a chunk row (from_chunk = true).
MX_HD constexpr int64_t key_row(const KeyRuns& r, int64_t jj, bool& from_chunk) {
    from_chunk = jj >= r.ncache;
    if (jj < r.n1) return r.s0 + jj;
    if (jj < r.ncache) return jj - r.n1;
    return r.c0 + jj - r.ncache;
}
// True when the runs above are the keys that the reference kernel reads for each query of a chunk of `rows`
// rows at pos0: no cache slot is used two times by one query.
MX_HD constexpr bool key_runs_ok(int64_t pos0, int64_t rows, int window, int64_t cap) {
    if (rows < 1 || cap < 1 || pos0 < 0) return false;
    if (window > 0) return ring_holds_window(cap, window);
    return pos0 <= cap;
}

// Fused attention kernel: keys of the logit scratch region of one CTA (rc rows per CTA), a multiple of 32: the most
// keys that the rows of one CTA read together.
MX_HD constexpr int64_t attn2_scratch_keys(int64_t pos0, int64_t rows, int window, int64_t rc) {
    const int64_t all = pos0 + rows;
    const int64_t n = (window > 0 && window - 1 + rc < all) ? window - 1 + rc : all;
    return (n + 31) / 32 * 32;
}
// True when the scratch of the reference path ([rows * heads][maxkeys] floats) holds the regions of all CTAs.
MX_HD constexpr bool attn2_scratch_fits(int64_t pos0, int64_t rows, int window, int64_t rc, int64_t heads, int64_t maxkeys) {
    const int64_t blocks = (rows + rc - 1) / rc;
    return blocks * rc * heads * attn2_scratch_keys(pos0, rows, window, rc) <= rows * heads * maxkeys;
}

// Fast attention kernel of version 2 of the attention numerics (kernels/fast_nodes_attn3.cuh). One CTA has the
// chunk rows of one block of kA3Rows positions of the absolute position grid.
inline constexpr int kA3Rows = 32;        // positions of one CTA (two operand tiles of 16 rows)
inline constexpr int kA3Warps = 6;        // 3 heads of the KV group x 2 tiles
inline constexpr int kA3Threads = 32 * kA3Warps;
inline constexpr int kA3KeyStage = 32;    // keys of one stage of the logit pass in shared memory
inline constexpr int kA3ValBlocks = 2;    // blocks of 16 keys of one stage of the value pass in shared memory
// CTAs per KV group for a chunk of `rows` rows at pos0 (rows >= 1).
MX_HD constexpr int64_t attn3_blocks(int64_t pos0, int64_t rows) { return (pos0 + rows - 1) / kA3Rows - pos0 / kA3Rows + 1; }
// True when each scratch row of the reference path ([maxkeys] floats) holds the BF16 logits of one query of
// version 2 (slot = key position - 16 * floor(first key / 16)) and starts at a 16-byte address.
MX_HD constexpr bool attn3_scratch_ok(int64_t pos0, int64_t rows, int window, int64_t maxkeys) {
    const int64_t pos = pos0 + rows - 1;
    const int64_t keys = (window > 0 && pos >= window) ? window : pos + 1;
    return maxkeys % 4 == 0 && keys + 30 <= 2 * maxkeys;
}

// True when k_fast_attn3r can run: 32-bit positions, and a cache slot of a stage of 32 keys needs at most two
// subtractions of the capacity.
MX_HD constexpr bool attn3r_ok(int64_t pos0, int64_t rows, int64_t cap) {
    return cap >= 16 && cap <= (int64_t{1} << 30) && pos0 >= 0 && rows >= 1 && pos0 + rows < (int64_t{1} << 30);
}

// Fewest rows of a chunk for the fast attention kernels.
inline constexpr int kAttnMinRows = 32;
}  // namespace mx
