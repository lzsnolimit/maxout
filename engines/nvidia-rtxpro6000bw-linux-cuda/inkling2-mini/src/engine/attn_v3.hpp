// Host rules of definition 3 of the attention numerics (node A3; docs/ARCHITECTURE.md section 4.2): the valid
// values of the option, the switch MX_A3, the far-key rule of the fast kernel (kernels/fast_attn_v3.cuh) and the
// counters. No device code. Launch code: src/engine/attn_v3.cuh. Notes: docs/idea-log-A3.md.
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "core/hd.hpp"

namespace mx {

// The definitions of the attention numerics that the engine has (EngineOptions::attn_def, BatchOptions::attn_def).
inline constexpr int kAttnDefMax = 3;
MX_HD constexpr bool attn_def_valid(int v) { return v >= 1 && v <= kAttnDefMax; }

// The far kernel of definition 3: stages of kAv3Nbk blocks of 16 keys; the far key count is a multiple of one stage.
inline constexpr int kAv3Nbk = 3;
inline constexpr int kAv3Grid = 16 * kAv3Nbk;
inline constexpr int kAv3MinFar = 2048;   // fewer far keys: no far kernel (the tile kernel makes all keys)
// Tiles of 16 rows of one CTA of the far kernel for a chunk of `rows` rows (the measured rule of the far kernels
// of version 2, mx::attn4_shape: small CTAs on many SMs for few rows).
MX_HD constexpr int attn_v3_rt(int64_t rows) { return rows > 1104 ? 6 : (rows > 736 ? 3 : 2); }
// Far keys of a chunk at pos0: the keys 0 .. n - 1 that each row of the chunk reads with no relative term
// (n <= pos0 - extent + 1). 0 for a local layer or when the far part is too small.
MX_HD constexpr int64_t attn_v3_far_keys(int64_t pos0, int window, int extent, int64_t min_far = kAv3MinFar, int grid = kAv3Grid) {
    if (window != 0 || extent < 1 || grid < 16 || grid % 16 != 0) return 0;
    const int64_t n = (pos0 - extent + 1) / grid * grid;
    return n >= min_far && n >= grid ? n : 0;
}
// True when the far kernel can run on the keys 0 .. nfar - 1 of the cache: the slot of key j is j.
MX_HD constexpr bool attn_v3_far_ok(int64_t pos0, int64_t rows, int64_t cap, int64_t nfar, int grid = kAv3Grid) {
    return grid >= 16 && grid % 16 == 0 && nfar >= grid && nfar % grid == 0 && nfar <= pos0 && pos0 <= cap && rows >= 1 && cap <= (int64_t{1} << 30) &&
           pos0 + rows < (int64_t{1} << 30);
}

// CTAs per KV group of the tile kernel (one tile of 16 rows per CTA).
MX_HD constexpr int64_t attn_v3_tiles(int64_t rows) { return (rows + 15) / 16; }
// True when the tile kernel can run: 3 heads per key group, 32-bit positions, and the cache holds each key of a row
// that is before the chunk (a global layer keeps each position; a local layer needs a ring of window - 1 slots).
MX_HD constexpr bool attn_v3_tile_ok(int64_t pos0, int64_t rows, int window, int extent, int64_t cap, bool heads_ok) {
    return heads_ok && extent >= 1 && window >= 0 && pos0 >= 0 && rows >= 1 && pos0 + rows < (int64_t{1} << 30) && cap >= 1 && cap <= (int64_t{1} << 30) &&
           (window == 0 ? pos0 <= cap : cap >= window - 1);
}

// Why the far kernel does not run for one layer application of a chunk (the tile kernel or the reference kernel
// then makes all keys).
enum Av3Skip { kAv3Run = -1, kAv3SkipSwitch = 0, kAv3SkipRef, kAv3SkipLocal, kAv3SkipNoFar, kAv3SkipShape, kAv3SkipAlign, kAv3SkipCount };
inline const char* attn_v3_skip_name(int why) {
    constexpr const char* n[kAv3SkipCount] = {"skip_switch", "skip_ref", "skip_local", "skip_nofar", "skip_shape", "skip_align"};
    return why >= 0 && why < kAv3SkipCount ? n[why] : "?";
}
// a3_on: MX_A3. fast_on: the fast attention kernels of the engine are on (not MX_REF=1, not MX_FAST_ATTN=0).
// aligned: the caches are at 16-byte addresses. heads_ok: H = 3 KH and the head width is 128.
MX_HD constexpr int attn_v3_far_skip(bool a3_on, bool fast_on, int window, int extent, int64_t pos0, int64_t rows, int64_t cap, bool heads_ok,
                                     bool aligned) {
    if (!a3_on) return kAv3SkipSwitch;
    if (!fast_on) return kAv3SkipRef;
    if (window != 0) return kAv3SkipLocal;
    const int64_t nfar = attn_v3_far_keys(pos0, window, extent);
    if (nfar == 0) return kAv3SkipNoFar;
    if (!heads_ok || !attn_v3_far_ok(pos0, rows, cap, nfar)) return kAv3SkipShape;
    if (!aligned) return kAv3SkipAlign;
    return kAv3Run;
}

// MX_A3 (default 1): 1 = the far kernel of definition 3 where it can run; 0 = the reference kernels of definition
// 3 for all keys (the same output). It acts only with attention definition 3. `get(name)` returns the value of an
// environment variable or nullptr. A value other than 0 or 1 is an error.
template <class Get>
bool read_a3_switch(Get get) {
    const char* v = get("MX_A3");
    if (!v || !*v) return true;
    if (v[0] == '0' && v[1] == 0) return false;
    if (v[0] == '1' && v[1] == 0) return true;
    throw std::runtime_error("MX_A3 must be 0 or 1");
}

struct Av3Counters {
    uint64_t calls = 0;          // layer applications of chunks with definition 3
    uint64_t far_calls = 0;      // of them: the far keys on the far kernel
    uint64_t tile_calls = 0;     // of them: the other keys (or all keys) on the tile kernel; the rest: reference kernel
    uint64_t round_calls = 0;    // layer applications of rounds with definition 3 (reference kernel)
    uint64_t launches = 0;       // kernel launches of both
    uint64_t skip[kAv3SkipCount] = {};
    uint64_t check_runs = 0;     // compare runs (MX_FAST_CHECK=1)
};
// One JSON line. check_diffs: values that were different in the compare runs, or -1 when there is no device counter.
inline std::string attn_v3_counters_json(bool on, const Av3Counters& c, long long check_diffs) {
    char buf[512];
    int n = std::snprintf(buf, sizeof(buf), "{\"mx_a3_stats\": 1, \"on\": %d, \"calls\": %llu, \"far_calls\": %llu, \"tile_calls\": %llu, \"round_calls\": %llu, \"launches\": %llu",
                          on ? 1 : 0, static_cast<unsigned long long>(c.calls), static_cast<unsigned long long>(c.far_calls),
                          static_cast<unsigned long long>(c.tile_calls), static_cast<unsigned long long>(c.round_calls),
                          static_cast<unsigned long long>(c.launches));
    for (int k = 0; k < kAv3SkipCount; ++k)
        n += std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), ", \"%s\": %llu", attn_v3_skip_name(k), static_cast<unsigned long long>(c.skip[k]));
    std::snprintf(buf + n, sizeof(buf) - static_cast<size_t>(n), ", \"check_runs\": %llu, \"check_diffs\": %lld}",
                  static_cast<unsigned long long>(c.check_runs), check_diffs);
    return buf;
}

}  // namespace mx
