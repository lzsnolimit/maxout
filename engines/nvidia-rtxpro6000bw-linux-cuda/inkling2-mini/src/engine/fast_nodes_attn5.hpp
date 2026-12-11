// Host rules of the attention kernel of the local layers for version 2 of the attention numerics (node N8,
// kernels/fast_nodes_attn5.cuh). No device code. Design, bound and numbers: docs/idea-log-N8.md.
//
// A local layer has a window: the query at `pos` reads the keys pos - window + 1 .. pos. One CTA of the kernel
// has 16 rt positions of the absolute position grid (rt tiles of 16 positions) for one KV group.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

#include "core/hd.hpp"

namespace mx {

inline constexpr int kA5MaxStage = 96;   // most keys of one stage of the kernel (6 blocks of 16 keys)
inline constexpr int kA5Shapes = 4;      // shapes 0 .. 3 (mx::attn5_rt)

// Tiles of 16 grid positions that a chunk of `rows` rows at pos0 has rows in (rows >= 1).
MX_HD constexpr int64_t attn5_tiles(int64_t pos0, int64_t rows) { return (pos0 + rows - 1) / 16 - pos0 / 16 + 1; }
// Row tiles of one CTA for a shape: shapes 0 and 3 = 96 positions (one CTA on one SM), 1 = 48 positions (two
// CTAs), 2 = 32 positions (three CTAs).
MX_HD constexpr int attn5_rt(int shape) { return (shape == 0 || shape == 3) ? 6 : (shape == 1 ? 3 : 2); }
// Blocks of 16 keys of one stage: sweeps 1 and 2 (nba) and sweep 3 (nbv). Shape 0 has a stage of 32 keys in
// sweep 3 (one load job per thread: 8 registers less than shape 3 with its stage of 48 keys; the compiler report
// shows half of the stack loads of shape 3). Shape 3 is the stage plan of the far kernels of node N7 (96 / 48).
MX_HD constexpr int attn5_nba(int shape) { return (shape == 0 || shape == 3) ? 6 : 2; }
MX_HD constexpr int attn5_nbv(int shape) { return shape == 0 ? 2 : (shape == 3 ? 3 : 1); }
// CTAs per KV group.
MX_HD constexpr int64_t attn5_blocks(int64_t pos0, int64_t rows, int rt) { return (attn5_tiles(pos0, rows) + rt - 1) / rt; }
// Shared memory of one CTA, in bytes: the queries of 3 rt warps and one stage (keys of nba blocks in sweeps 1
// and 2; keys and values of nbv blocks in sweep 3).
MX_HD constexpr int attn5_smem(int rt, int nba, int nbv) { return 3 * rt * 4096 + (nba > 2 * nbv ? nba : 2 * nbv) * 4096; }
// The shape for a chunk of `rows` rows: the row limits of the far kernels of node N7 (mx::attn4_shape; measured
// there: a chunk with few rows is faster with small CTAs on many SMs). Not measured for this kernel.
MX_HD constexpr int attn5_shape(int64_t rows) { return rows > 1104 ? 0 : (rows > 736 ? 1 : 2); }
// True when the kernel can run: a local layer, 32-bit positions, and a cache slot of a stage of kA5MaxStage keys
// needs at most two subtractions of the capacity.
MX_HD constexpr bool attn5_ok(int64_t pos0, int64_t rows, int window, int extent, int64_t cap) {
    return window > 0 && extent >= 1 && cap >= kA5MaxStage && cap <= (int64_t{1} << 30) && pos0 >= 0 && rows >= 1 &&
           pos0 + rows < (int64_t{1} << 30);
}

// Why a call of the attention of version 2 did not run on the kernel of this node.
enum N8Skip {
    kN8Switch = 0,   // MX_N8=0, or a switch that asks for another kernel (MX_FAST_ATTN3_REG=0, MX_FAST_ATTN3_SPLIT=1, MX_FAST_ATTN_ABL)
    kN8Global,       // a global layer (window 0): not a case of this node
    kN8Shape,        // mx::attn5_ok is false
    kN8SkipCount
};
struct N8Counters {
    uint64_t calls = 0;                 // layer applications on the kernel of this node
    uint64_t launches = 0;              // its kernel launches
    uint64_t skip[kN8SkipCount] = {};   // layer applications of version 2 that went to the path before this node, by reason
};
// One JSON line with the counters of this node (written with MX_FAST_STATS=1).
inline std::string n8_counters_json(bool on, int shape, const N8Counters& c) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "{\"mx_n8_stats\": 1, \"on\": %d, \"shape\": %d, \"calls\": %llu, \"launches\": %llu, \"fallback_switch\": %llu, "
                  "\"fallback_global\": %llu, \"fallback_shape\": %llu}",
                  on ? 1 : 0, shape, static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.launches),
                  static_cast<unsigned long long>(c.skip[kN8Switch]), static_cast<unsigned long long>(c.skip[kN8Global]),
                  static_cast<unsigned long long>(c.skip[kN8Shape]));
    return buf;
}
// The reason, or -1 when the kernel runs. reg, split, abl: the switches MX_FAST_ATTN3_REG, the active two-launch
// form of k_fast_attn3r, and MX_FAST_ATTN_ABL.
MX_HD constexpr int n8_skip_reason(bool on, bool reg, bool split, int64_t abl, int64_t pos0, int64_t rows, int window, int extent, int64_t cap) {
    if (!on || !reg || split || abl != 0) return kN8Switch;
    if (window == 0) return kN8Global;
    if (!attn5_ok(pos0, rows, window, extent, cap)) return kN8Shape;
    return -1;
}

}  // namespace mx
