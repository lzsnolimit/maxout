// Node G1: the row plan of the experts of a decode round or a verify round on the device, and the whole round as
// one launch graph. Host rules, switches and counters; no device code. Kernel: kernels/g1_route.cuh. Launch code:
// src/engine/g1_path.cuh, src/engine/g1_hooks.cuh. Notes and numbers: docs/idea-log-G1.md.
//
// The present path of a round reads the expert ids on the host in each of the 48 layer applications, sorts the
// rows by expert there, copies the row maps and two tile lists back, and chooses the expert kernel from the routed
// rows. With node G1 one kernel makes the same row maps and the tile lists on the device, and the expert kernels
// have a grid that depends only on the row count of the round: the tile list has the largest possible number of
// tiles, and a tile after the last real one has no rows (its CTAs return at once).
// The expert kernel of a call must then not depend on the routed rows. g1_choice gives the kernel that the present
// rule gives for the usual routing of a round (NVFP4: the 16-row kernels; MXFP8: by the row count of the round).
// Each expert kernel of the engine gives the bits of the reference kernels, so the choice changes no output bit.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"

namespace mx {

// Limits of the plan kernel: it keeps one byte for each flat row (token x 8 + slot) in the shared memory of its
// one CTA and has one thread for each expert.
inline constexpr int kG1MaxFlatRows = 4096;
inline constexpr int kG1MaxExperts = 128;
inline constexpr int kG1PlanThreads = 128;
// MXFP8: rounds of up to this number of flat rows use the CTAs of 16 x 64 (kExpert2TinyMx), larger rounds the
// tile of 64 x 64 (kExpert2SmallMx). The present rule chooses between the two from the routed rows; measured there:
// the small CTAs are 3 to 9 % faster up to about 8 streams x 8 rows and 3 % slower at 16 streams x 8 rows
// (src/engine/fast_plan.hpp, expert_shape2_rule).
inline constexpr int64_t kG1TinyMxMaxRows = 512;

enum G1Kernel { kG1Nvl = 0, kG1Nv16, kG1Gemm2, kG1KernelCount };
inline const char* g1_kernel_name(int k) {
    static const char* names[kG1KernelCount] = {"nvl", "nv16", "gemm2"};
    return (k >= 0 && k < kG1KernelCount) ? names[k] : "?";
}
struct G1Choice {
    int kernel = -1;     // G1Kernel, or -1: no kernel with a fixed grid for this call
    int variant = -1;    // index of kNvl, kNv16 or kExpert2
    int tile_rows = 0;   // rows of one tile of the tile list
    int cols = 0;        // columns of one CTA
};
// The expert kernel of a round call with a grid that does not depend on the routing. flat_rows: rows x 8 of the
// round. K: inputs of the GEMM (gate/up: 2,304; down: 1,152).
inline constexpr G1Choice g1_choice(const FastSwitches& sw, bool mxfp8, int64_t flat_rows, int64_t K) {
    if (sw.impl != 2 || flat_rows < 1) return {};
    if (mxfp8) {
        const int v = flat_rows <= kG1TinyMxMaxRows ? kExpert2TinyMx : kExpert2SmallMx;
        if (K % 128 != 0) return {};   // the K step of both variants
        return {kG1Gemm2, v, kExpert2[v].rows, kExpert2[v].cols};
    }
    if (!sw.nv16) return {};
    const int nl = nvl_rule_id(sw.nvl, K);
    if (nl >= 0) return {kG1Nvl, nl, 16, nvl_cols(kNvl[nl])};
    if (K % kNv16[kNv16Rule].kc != 0) return {};
    return {kG1Nv16, kNv16Rule, 16, nv16_cols(kNv16[kNv16Rule])};
}
// Tiles of the fixed tile list (the Y size of the expert grids) of a round with flat_rows flat rows.
inline constexpr int64_t g1_tile_cap(int64_t flat_rows, int64_t experts, int64_t tile_rows) { return max_row_tiles(flat_rows, experts, tile_rows); }
// The tile after the last real tile of a list: no rows.
inline constexpr GemmTile kG1PadTile{0, 0, 0, 0.0f};

// Reasons why a round keeps the present path (the host plan).
enum G1Skip {
    kG1SkipSwitch = 0,   // MX_G1=0
    kG1SkipFast,         // a fast expert kernel is off (MX_REF=1, MX_FAST_EXPERT_*=0), the scalar check path, or the native path
    kG1SkipForced,       // a kernel variant is set by hand (MX_DEC_V2, the benchmark), or MX_FAST_ROUTE_DUMP reads the routing
    kG1SkipRule,         // no kernel with a fixed grid for a call (g1_choice), or the two GEMMs of a layer differ in the tile rows
    kG1SkipShape,        // more flat rows or experts than the plan kernel holds, or a buffer is too small
    kG1SkipAlign,        // an address condition of the expert kernels is not met
    kG1SkipLaunch,       // an expert kernel could not start (device limit); node G1 stays off after that
    kG1SkipCount
};
inline const char* g1_skip_name(int s) {
    static const char* names[kG1SkipCount] = {"switch", "fast", "forced", "rule", "shape", "align", "launch"};
    return (s >= 0 && s < kG1SkipCount) ? names[s] : "?";
}
// What the host knows about the engine before a round. Returns the reason to keep the present path, or -1.
struct G1RoundFacts {
    bool on = false;             // MX_G1
    bool broken = false;         // a launch failed before
    bool fast_expert_on = false; // both fast expert kernels on, no scalar path, no native path
    bool forced = false;         // a variant is set by hand, or the route dump is open
    bool buffers = false;        // the device buffers of node G1 exist
    bool align = false;          // the address conditions hold for each layer
    int64_t flat_rows = 0, max_flat_rows = 0;
    int experts = 0;
    int64_t k_gate_up = 0, k_down = 0;
    bool any_nvfp4 = true, any_mxfp8 = true;   // formats of the layers of the model
};
inline constexpr int g1_round_skip(const FastSwitches& sw, const G1RoundFacts& f) {
    if (!f.on) return kG1SkipSwitch;
    if (f.broken) return kG1SkipLaunch;
    if (!f.fast_expert_on) return kG1SkipFast;
    if (f.forced) return kG1SkipForced;
    if (!f.buffers || f.flat_rows < 1 || f.flat_rows > f.max_flat_rows || f.flat_rows > kG1MaxFlatRows || f.experts < 1 || f.experts > kG1MaxExperts)
        return kG1SkipShape;
    for (int fmt = 0; fmt < 2; ++fmt) {
        if (!(fmt == 0 ? f.any_nvfp4 : f.any_mxfp8)) continue;
        const G1Choice a = g1_choice(sw, fmt == 1, f.flat_rows, f.k_gate_up), b = g1_choice(sw, fmt == 1, f.flat_rows, f.k_down);
        if (a.kernel < 0 || b.kernel < 0 || a.tile_rows != b.tile_rows) return kG1SkipRule;
    }
    if (!f.align) return kG1SkipAlign;
    return -1;
}

// Host model of the plan kernel (the functions of the present path and the fixed size of the tile list). The
// kernel must give these bytes. scale: per-expert factor of the tiles, or nullptr for 1. Returns the real tiles.
inline int g1_plan_host(const int32_t* ids, int tokens, int topk, int experts, int tile_rows, const float* scale, ExpertRows& rows,
                        std::vector<GemmTile>& tiles) {
    sort_rows_by_expert(ids, tokens, topk, experts, rows);
    make_row_tiles(rows.offs, scale, tile_rows, tiles);
    const int real = static_cast<int>(tiles.size());
    tiles.resize(static_cast<size_t>(g1_tile_cap(static_cast<int64_t>(tokens) * topk, experts, tile_rows)), kG1PadTile);
    return real;
}

// Counters of node G1. The dev_* values are counted by the plan kernel on the device (also in a replayed launch
// graph) and read when the counters are printed: dev_plans must be equal to plans.
enum G1Stat { kG1StatPlans = 0, kG1StatUsed, kG1StatTiles, kG1StatBadIds, kG1StatOverflow, kG1StatCount };
struct G1Counters {
    uint64_t rounds = 0;                    // rounds with the device plan
    uint64_t rounds_host = 0;               // rounds with the present path
    uint64_t skip[kG1SkipCount] = {};       // rounds with the present path, by reason
    uint64_t plans = 0;                     // layer applications with the device plan (launched or in a replayed graph)
    uint64_t calls[2] = {};                 // expert GEMM calls of node G1: NVFP4, MXFP8
    uint64_t launches[kG1KernelCount] = {}; // the same by kernel
    uint64_t graph_rounds = 0;              // rounds of node G1 that ran as one replayed launch graph
    uint64_t dev[kG1StatCount] = {};        // device counters (plans, experts with rows, real tiles, bad ids, lists too long)
};
inline std::string g1_counters_json(bool on, const G1Counters& c) {
    char buf[900];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_g1_stats\": 1, \"MX_G1\": %d, \"rounds\": %llu, \"rounds_host\": %llu, \"graph_rounds\": %llu, \"plans\": %llu, "
                  "\"calls_nvfp4\": %llu, \"calls_mxfp8\": %llu, \"launches_nvl\": %llu, \"launches_nv16\": %llu, \"launches_gemm2\": %llu, "
                  "\"dev_plans\": %llu, \"dev_experts_used\": %llu, \"dev_tiles\": %llu, \"dev_bad_ids\": %llu, \"dev_tile_overflow\": %llu",
                  on ? 1 : 0, static_cast<unsigned long long>(c.rounds), static_cast<unsigned long long>(c.rounds_host),
                  static_cast<unsigned long long>(c.graph_rounds), static_cast<unsigned long long>(c.plans), static_cast<unsigned long long>(c.calls[0]),
                  static_cast<unsigned long long>(c.calls[1]), static_cast<unsigned long long>(c.launches[kG1Nvl]),
                  static_cast<unsigned long long>(c.launches[kG1Nv16]), static_cast<unsigned long long>(c.launches[kG1Gemm2]),
                  static_cast<unsigned long long>(c.dev[kG1StatPlans]), static_cast<unsigned long long>(c.dev[kG1StatUsed]),
                  static_cast<unsigned long long>(c.dev[kG1StatTiles]), static_cast<unsigned long long>(c.dev[kG1StatBadIds]),
                  static_cast<unsigned long long>(c.dev[kG1StatOverflow]));
    std::string j = buf;
    for (int s = 0; s < kG1SkipCount; ++s) j += std::string(", \"skip_") + g1_skip_name(s) + "\": " + std::to_string(c.skip[s]);
    j += "}";
    return j;
}

}  // namespace mx
