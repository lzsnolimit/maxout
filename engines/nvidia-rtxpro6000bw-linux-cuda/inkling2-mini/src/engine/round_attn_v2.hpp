// Attention of a round with version 2 of the attention numerics (node D5): plan of the launches, conditions and
// counters. Host code (no device call). Launch code: src/engine/round_attn_v2.cuh. Kernels:
// kernels/decode_attn_v2.cuh. Notes and numbers: docs/idea-log-D5.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

namespace mx {

// Geometry of the launches of one layer application.
struct AttnV2Plan {
    int ns1 = 4;     // k_v2_logits: stripes (CTAs per run and key group)
    int nw1 = 8;     // k_v2_logits: warps of a CTA (1..8)
    int ns2 = 2;     // k_v2_bsum: stripes
    int nt2 = 256;   // k_v2_bsum: threads of a CTA
    int ns3 = 2;     // k_v2_prob: stripes
    int nt3 = 256;   // k_v2_prob: threads of a CTA
    int ntw = -1;    // -1: k_v2_values_st<1> (staged operands, probabilities made in the launch; no k_v2_prob). 0: k_v2_prob, then
                     // k_v2_values_st<0>. 4, 2 or 1: k_v2_prob, then k_v2_values with this count of tiles of 8 dimensions per warp
};

// Limits of the launch code in the engine (sizes of its buffers).
inline constexpr int kAttnV2MaxRuns = 64;     // runs of a round
inline constexpr int kAttnV2RunRows = 8;      // rows of a run
inline constexpr int kAttnV2MaxRows = kAttnV2MaxRuns * kAttnV2RunRows;
inline constexpr int kAttnV2MaxHeads = 64;
inline constexpr int kAttnV2MaxNs = 32;       // stripes of the logit launch

// The plan of the engine for a round of `runs` runs. is_long: a global layer at long context (the engine has one
// rule for it and drops its recorded launch graphs when the rule changes its answer). The output does not depend on
// the plan. Measured, isolated (docs/idea-log-D5.md): 16 runs x 83,000 keys with 32 logit stripes and 4 block sum
// stripes, 8 runs x 19,000 keys with 16 and 8, a local layer with 2 and 4.
constexpr AttnV2Plan attn_v2_plan(int runs, bool is_long) {
    AttnV2Plan p{};
    p.ns1 = !is_long ? 2 : (runs >= 12 ? 32 : 16);
    p.nw1 = 8;
    p.ns2 = !is_long ? 4 : (runs >= 12 ? 4 : 8);
    p.nt2 = 256;
    p.ntw = -1;
    return p;
}

// Most blocks of 16 absolute key positions of a run: a global layer with rows up to max_pos, a local layer with a
// run of at most kAttnV2RunRows rows.
constexpr int64_t attn_v2_max_blocks(bool global, int window, int64_t max_pos) {
    return global ? max_pos / 16 + 1 : (static_cast<int64_t>(window) + kAttnV2RunRows - 1 + 15) / 16 + 1;
}

enum AttnV2Why { kV2Ok = 0, kV2Count, kV2Heads, kV2Layer, kV2Cache, kV2Scratch, kV2Align, kV2WhyCount };
inline const char* attn_v2_why_text(int why) {
    constexpr const char* t[kV2WhyCount] = {"ok",
                                            "the number of runs or rows is out of range",
                                            "the heads are not 3 per key group",
                                            "the layer kind and the window do not agree",
                                            "the cache does not hold the keys of a row",
                                            "the logits of a run do not fit in the key scratch",
                                            "a buffer is not 16-byte aligned"};
    return why >= 0 && why < kV2WhyCount ? t[why] : "?";
}
// The conditions of the kernels for a round. 0: the kernels can run. There is no other kernel for a round with
// version 2 of the numerics: the caller stops with an error for another value.
// rows: rows of the round. global: a global layer (window 0). max_pos: the largest position of a row. cap: slots of
// the cache of a stream. fits: mxv2::v2_fits for attn_v2_max_blocks and each run length. aligned: the scratch, the
// round buffers of K and V and the caches are 16-byte aligned.
constexpr int attn_v2_decide(int runs, int rows, int H, int KH, bool global, int window, int64_t max_pos, int64_t cap, bool fits, bool aligned) {
    if (runs < 1 || runs > kAttnV2MaxRuns || rows < runs || rows > kAttnV2MaxRows || rows > runs * kAttnV2RunRows) return kV2Count;
    if (KH < 1 || H != 3 * KH || H > kAttnV2MaxHeads) return kV2Heads;
    if (global != (window == 0)) return kV2Layer;
    // A key before the first row of a run is in the cache: slot = position mod cap. Positions below 2^30.
    if (max_pos < 0 || max_pos >= (static_cast<int64_t>(1) << 30) || cap < 1 || (global ? max_pos > cap : window - 1 > cap)) return kV2Cache;
    if (!fits) return kV2Scratch;
    if (!aligned) return kV2Align;
    return kV2Ok;
}

struct AttnV2Counters {
    uint64_t calls = 0;      // layer applications of rounds on the kernels of this node
    uint64_t launches = 0;
    uint64_t long_calls = 0; // of them: global layers at long context
};
// One JSON line.
inline std::string attn_v2_counters_json(const AttnV2Counters& c) {
    char buf[200];
    std::snprintf(buf, sizeof(buf), "{\"mx_attn_v2_stats\": 1, \"calls\": %llu, \"launches\": %llu, \"long_calls\": %llu}",
                  static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.launches), static_cast<unsigned long long>(c.long_calls));
    return buf;
}

}  // namespace mx
