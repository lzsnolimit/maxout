// Host-side parts of the product (fast) path, stage 1: switches, counters, CTA tile shapes, the row-tile plan
// of the grouped expert GEMM, the conditions of the fast kernels, and the floor arithmetic of the benchmark.
// No device code. Design: docs/PRODUCT_PATH.md.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/expert_plan.hpp"

namespace mx {

// ---------------------------------------------------------------------------------------------------------------
// Fast kernels and their switches. MX_REF=1 turns all fast kernels off (the pure reference path).
// MX_FAST_<NAME>=0 turns one kernel off; not set or 1: on. Any other value is an error.
enum FastKernel { kFastDense = 0, kFastExpertNvfp4, kFastExpertMxfp8, kFastKernelCount };
inline const char* fast_kernel_name(int k) {
    static const char* names[kFastKernelCount] = {"DENSE", "EXPERT_NVFP4", "EXPERT_MXFP8"};
    return (k >= 0 && k < kFastKernelCount) ? names[k] : "?";
}

// Version of the fast GEMM kernels that runs when MX_FAST_IMPL is not set.
inline constexpr int kFastImplDefault = 2;
// Limit of the 16-row NVFP4 kernel when MX_FAST_NV16_TILES is not set (see nv16_rule_id). 150 since node N6 (250
// before): the calls above it go to k_nvr. Measured in situ, `hf`: one prefill chunk of 256 rows 57.35 -> 52.55 ms;
// verify round of 128 rows 46.98 -> 46.85 ms; no change in the other rounds (docs/idea-log-P1.md, part 4).
inline constexpr int kNv16TilesPctDefault = 150;
// MX_FAST_NVR and MX_FAST_CW when they are not set (see FastSwitches; measured: docs/idea-log-P1.md, part 3).
inline constexpr int kNvrMapMax = 4;
inline constexpr const char* kNvrMapDefault = "37:40,36:1000000";   // r2w8c2ps up to a mean of 40 rows, r4w8c2k64ps above
inline constexpr int kDenseCwDefault = -1;
// MX_FAST_NVL when it is not set (see FastSwitches; node N6; docs/idea-log-P1.md, part 4): 11 = x2w8c1. Measured in
// situ, `hf`, round p50, the defaults of node N6 against the old rule (MX_FAST_NVL=-1 MX_FAST_NV16_TILES=250):
// verify round of 64 rows 39.07 -> 37.34 ms, of 128 rows 46.95 -> 46.23 ms, plain round of 16 rows 24.04 -> 22.46
// ms, of 8 rows 19.94 -> 18.78 ms; traces and dumps byte-equal.
inline constexpr int kNvlDefault = 11;
// Limit of k_nvl when MX_FAST_NVL_TILES is not set (see nvl_rule_id).
inline constexpr int kNvlTilesPctDefault = 250;

struct FastSwitches {
    bool on[kFastKernelCount] = {true, true, true};
    bool ref = false;     // MX_REF=1
    bool stats = false;   // MX_FAST_STATS=1: print the counters when the engine is destroyed
    int impl = kFastImplDefault;   // MX_FAST_IMPL: 1 = kernels/fast_kernels.cuh, 2 = kernels/fast_gemm_v2.cuh
    bool nv16 = true;     // MX_FAST_NV16=0: no 16-row NVFP4 kernel (kernels/fast_gemm_rows16.cuh); the rule of
                          // version 2 then uses k_gemm2 for all expert calls
    int nv16_tiles_pct = kNv16TilesPctDefault;   // MX_FAST_NV16_TILES: the 16-row kernel runs a call when its 16-row
                                                 // tiles are at most this percent of the experts with rows (100..100000)
    // MX_FAST_NVR (node N5): the NVFP4 kernel with row tiles of 16 RT rows (kernels/fast_gemm_rowsn.cuh) for the
    // expert calls that the 16-row kernel does not run. "0": off. Else a list "variant:mean,variant:mean,...": the
    // first entry whose `mean` is at least the mean rows of the experts with rows gives the variant of kNvr; a
    // call above each `mean` uses the rule of k_gemm2. Not set: kNvrMapDefault (measured in situ, `hf`, ms for one
    // prefill chunk, map against "0": 512 rows 78.9 -> 72.6, 1,024: 116.3 -> 108.7, 2,048: 205.1 -> 179.2,
    // 8,192: 751.4 -> 696.1; byte-equal dumps; docs/idea-log-P1.md, part 3).
    int nvr_n = 0;
    int nvr_variant[kNvrMapMax] = {};
    int nvr_mean[kNvrMapMax] = {};
    // MX_FAST_CW (node N5): variant of the dense kernel with copy warps (kernels/fast_gemm_cw.cuh, kDenseCw) for
    // the calls that the dense rule gives to the big tile; -1: off. Not set: kDenseCwDefault.
    int cw = kDenseCwDefault;
    // MX_FAST_NVL (node N6): variant of the 16-row NVFP4 kernel with line bursts of the stored bytes
    // (kernels/fast_gemm_rowsl.cuh, kNvl) for the calls that the rule gives to the 16-row kernel and whose weight
    // rows are a multiple of 128 stored bytes (gate/up); -1: off (the 16-row kernel k_nv16 runs them). Not set:
    // kNvlDefault.
    int nvl = kNvlDefault;
    // MX_FAST_NVL_TILES: k_nvl runs a call only when its 16-row tiles are at most this percent of the experts
    // with rows (100..100000). Isolated with a cold L2 cache (part 4) the line loads gain 6 to 11 % for gate/up
    // up to a ratio of about 1.2 and lose 2 to 7 % above 1.3. In situ a limit of 250 is 0.2 ms faster than 125
    // in a verify round of 128 rows (46.39 against 46.59 ms), so the default is 250 (no limit below that of the
    // 16-row kernel).
    int nvl_tiles_pct = kNvlTilesPctDefault;
};

// Reads the value of MX_FAST_NVR into s ("0" or "variant:mean,..."; up to kNvrMapMax entries, `mean` ascending).
// The variant is checked against kNvr by the launch code (fast_nvr_map_ok).
inline void parse_nvr_map(const char* v, FastSwitches& s) {
    s.nvr_n = 0;
    if (std::strcmp(v, "0") == 0) return;
    const char* p = v;
    while (*p) {
        char* end = nullptr;
        const long var = std::strtol(p, &end, 10);
        if (end == p || *end != ':') throw std::invalid_argument("MX_FAST_NVR must be 0 or variant:mean,...");
        p = end + 1;
        const long mean = std::strtol(p, &end, 10);
        if (end == p || (*end != ',' && *end != 0) || (*end == ',' && end[1] == 0) || var < 0 || var > 255 || mean < 1 || mean > 1000000 || s.nvr_n >= kNvrMapMax ||
            (s.nvr_n > 0 && mean <= s.nvr_mean[s.nvr_n - 1]))
            throw std::invalid_argument("MX_FAST_NVR must be 0 or variant:mean,... (up to 4 entries, mean ascending)");
        s.nvr_variant[s.nvr_n] = static_cast<int>(var);
        s.nvr_mean[s.nvr_n] = static_cast<int>(mean);
        s.nvr_n++;
        p = *end ? end + 1 : end;
    }
    if (s.nvr_n == 0) throw std::invalid_argument("MX_FAST_NVR must be 0 or variant:mean,...");
}

// get(name) returns the value of an environment variable or nullptr.
template <class Getenv>
bool read_switch(Getenv&& get, const std::string& name, bool def) {
    const char* v = get(name.c_str());
    if (!v || !*v) return def;
    if (std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") == 0) return true;
    throw std::invalid_argument(name + " must be 0 or 1");
}
template <class Getenv>
FastSwitches read_fast_switches(Getenv&& get) {
    FastSwitches s;
    s.ref = read_switch(get, "MX_REF", false);
    s.stats = read_switch(get, "MX_FAST_STATS", false);
    for (int k = 0; k < kFastKernelCount; ++k) {
        const bool on = read_switch(get, std::string("MX_FAST_") + fast_kernel_name(k), true);
        s.on[k] = on && !s.ref;
    }
    s.nv16 = read_switch(get, "MX_FAST_NV16", true);
    const char* pct = get("MX_FAST_NV16_TILES");
    if (pct && *pct) {
        char* end = nullptr;
        const long v = std::strtol(pct, &end, 10);
        if (*end != 0 || v < 100 || v > 100000) throw std::invalid_argument("MX_FAST_NV16_TILES must be 100..100000");
        s.nv16_tiles_pct = static_cast<int>(v);
    }
    const char* nvr = get("MX_FAST_NVR");
    parse_nvr_map((nvr && *nvr) ? nvr : kNvrMapDefault, s);
    const char* cw = get("MX_FAST_CW");
    if (cw && *cw) {
        char* end = nullptr;
        const long v = std::strtol(cw, &end, 10);
        if (*end != 0 || v < -1 || v > 63) throw std::invalid_argument("MX_FAST_CW must be -1 or a variant of kDenseCw");
        s.cw = static_cast<int>(v);
    }
    const char* nvl = get("MX_FAST_NVL");
    if (nvl && *nvl) {
        char* end = nullptr;
        const long v = std::strtol(nvl, &end, 10);
        if (*end != 0 || v < -1 || v > 63) throw std::invalid_argument("MX_FAST_NVL must be -1 or a variant of kNvl");
        s.nvl = static_cast<int>(v);
    }
    const char* nvlp = get("MX_FAST_NVL_TILES");
    if (nvlp && *nvlp) {
        char* end = nullptr;
        const long v = std::strtol(nvlp, &end, 10);
        if (*end != 0 || v < 100 || v > 100000) throw std::invalid_argument("MX_FAST_NVL_TILES must be 100..100000");
        s.nvl_tiles_pct = static_cast<int>(v);
    }
    const char* impl = get("MX_FAST_IMPL");
    if (impl && *impl) {
        if (std::strcmp(impl, "1") == 0) s.impl = 1;
        else if (std::strcmp(impl, "2") == 0) s.impl = 2;
        else throw std::invalid_argument("MX_FAST_IMPL must be 1 or 2");
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// CTA tile shapes of the fast GEMM kernel (kernels/fast_kernels.cuh). Each CTA has 8 warps.
//   wide:   16 rows x 256 columns, K step 32. For 1..16 rows of one weight matrix.
//   square: 64 rows x 64 columns, K step 64. For 17 rows and more.
struct FastShape {
    int rows, cols, kc;
};
inline constexpr FastShape kFastWide{16, 256, 32};
inline constexpr FastShape kFastSquare{64, 64, 64};
inline constexpr int kFastWarps = 8;
enum FastShapeId { kShapeWide = 0, kShapeSquare, kShapeCount };
inline constexpr FastShape fast_shape(int id) { return id == kShapeWide ? kFastWide : kFastSquare; }
// Shape of a dense GEMM with M rows.
inline constexpr int dense_shape_id(int M) { return M <= kFastWide.rows ? kShapeWide : kShapeSquare; }

// Reasons of a reference launch in place of a fast launch.
// kFallbackWdef: NVFP4 with the outer scale inside the weight, and the kernel version or variant in use has no
// per-expert value table (version 1).
enum FastFallback { kFallbackSwitch = 0, kFallbackShape, kFallbackAlign, kFallbackWdef, kFallbackCount };
inline const char* fast_fallback_name(int f) {
    static const char* names[kFallbackCount] = {"switch", "shape", "align", "wdef"};
    return (f >= 0 && f < kFallbackCount) ? names[f] : "?";
}

// Conditions of the fast kernel on the sizes: K is a multiple of the K step of both shapes (64), N and the row
// count are positive, and the grid fits.
inline constexpr bool fast_shape_ok(int64_t rows, int64_t N, int64_t K) {
    return rows >= 1 && N >= 1 && K >= kFastSquare.kc && K % kFastSquare.kc == 0 && N <= 2147483647 / 2 && rows <= 2147483647 / 2;
}
// Conditions on the addresses: the kernel loads 16 bytes at a time from each activation row and each weight row.
// a_stride is in BF16 values. w_row_bytes is the size of one weight row (BF16: 2 K; NVFP4: K / 2; MXFP8: K).
inline constexpr bool fast_align_ok(uint64_t a_addr, int64_t a_stride, uint64_t w_addr, int64_t w_row_bytes) {
    return a_addr % 16 == 0 && a_stride % 8 == 0 && w_addr % 16 == 0 && w_row_bytes % 16 == 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Row tiles of the grouped expert GEMM for the fast kernel. offs: [experts + 1], rows sorted by expert
// (sort_rows_by_expert). The rows of one expert are cut into square tiles of up to 64 rows while more than
// 16 rows are left; a rest of 1..16 rows is one wide tile. In these tiles GemmTile::slot is the EXPERT ID (the
// fast kernel reads the stored weights of the expert; there is no weight scratch and no slot list).
// scale: per-expert factor (NVFP4 outer scale), or nullptr for 1.
struct FastTiles {
    std::vector<GemmTile> shape[kShapeCount];
    int experts_used = 0;
};
inline void make_fast_tiles(const std::vector<int32_t>& offs, const float* scale, FastTiles& out) {
    for (auto& v : out.shape) v.clear();
    out.experts_used = 0;
    const int experts = static_cast<int>(offs.size()) - 1;
    for (int e = 0; e < experts; ++e) {
        const int32_t first = offs[static_cast<size_t>(e)];
        const int32_t n = offs[static_cast<size_t>(e) + 1] - first;
        if (n < 0) throw std::invalid_argument("make_fast_tiles: offsets are not ascending");
        if (n == 0) continue;
        out.experts_used++;
        const float sc = scale ? scale[e] : 1.0f;
        int32_t r = 0;
        while (n - r > kFastWide.rows) {
            const int32_t rows = std::min<int32_t>(kFastSquare.rows, n - r);
            out.shape[kShapeSquare].push_back({e, first + r, rows, sc});
            r += rows;
        }
        if (n - r > 0) out.shape[kShapeWide].push_back({e, first + r, n - r, sc});
    }
}
// Largest number of tiles of each shape for `rows` sorted rows and `experts` experts.
inline constexpr int64_t max_wide_tiles(int64_t rows, int64_t experts) { return std::min(rows, experts); }
inline constexpr int64_t max_square_tiles(int64_t rows) { return rows / (kFastWide.rows + 1); }

// ---------------------------------------------------------------------------------------------------------------
// Version 2 of the fast GEMM kernel (kernels/fast_gemm_v2.cuh). One variant is one set of template arguments
// (CTA tile, warps, K step, stages of the shared-memory ring, option bits); the launch code with the template
// arguments is in src/engine/fast_path.cuh. `rows` and `cols` are the CTA tile.
struct Fast2Variant {
    int rows, cols;
    const char* name;
};
// Dense variants. The engine uses kDense2Low, kDense2Mid, kDense2MidY and kDense2Big (rule: dense_shape2_id).
// The others are in the build for the kernel benchmark (one idea each; docs/idea-log-P1.md).
// Class of a variant for the launch counters: by the rows of its CTA tile.
enum FastShape2Id { kS2Wide = 0, kS2Mid, kS2Big, kS2EngineCount };
inline constexpr Fast2Variant kDense2[] = {
    {16, 128, "wide2"},        //  0: 8 warps of 16 x 16, 4 stages
    {64, 64, "mid2"},          //  1: 8 warps of 32 x 16, 4 stages
    {128, 128, "big2"},        //  2: 8 warps of 64 x 32, 2 stages
    {128, 128, "big2e"},       //  3: as 2, output in pairs
    {128, 128, "big2s3"},      //  4: as 3, 3 stages
    {128, 128, "big2s4"},      //  5: as 3, 4 stages
    {64, 64, "mid2s8"},        //  6: as 1, output in pairs, 8 stages
    {64, 64, "mid2s16"},       //  7: as 6, 16 stages
    {16, 16, "nar2s16"},       //  8: 1 warp of 16 x 16, 16 stages
    {16, 16, "nar2s32"},       //  9: as 8, 32 stages
    {16, 128, "wide2s12"},     // 10: as 0, output in pairs, 12 stages
    {128, 64, "tall2s4"},      // 11: 8 warps of 64 x 16, 4 stages
    {128, 128, "w16s3"},       // 12: 16 warps of 32 x 32, 3 stages
    {256, 64, "w16tall"},      // 13: 16 warps of 64 x 16, 3 stages
    {32, 64, "low2s8"},        // 14: 8 warps of 16 x 16, 8 stages
    {64, 64, "mid2k64"},       // 15: as 1, output in pairs, K step 64
    {128, 256, "big3s3"},      // 16: 8 warps of 64 x 64, 3 stages
    {128, 256, "big3s2"},      // 17: as 16, 2 stages
    {128, 128, "big2h"},       // 18: as 3 (2 stages), addresses computed before the K loop (also in 19..27)
    {64, 64, "mid2h4"},        // 19: 8 warps of 32 x 16, 4 stages
    {64, 64, "mid2h2"},        // 20: 8 warps of 32 x 16, 2 stages (4 CTAs for each SM)
    {16, 128, "wide2h"},       // 21: 8 warps of 16 x 16, 4 stages
    {16, 16, "nar2h"},         // 22: 1 warp of 16 x 16, 16 stages
    {64, 64, "mid2hk64"},      // 23: as 20, K step 64
    {16, 128, "wide2hk64"},    // 24: as 21, K step 64, 2 stages
    {128, 256, "big3h"},       // 25: 8 warps of 64 x 64, 2 stages
    {32, 64, "low2h"},         // 26: 8 warps of 16 x 16, 4 stages
    {16, 32, "nar2hw2"},       // 27: 2 warps of 16 x 16, 8 stages
    {128, 128, "big2y"},       // 28: as 18, plain loads and one stage in place of the cp.async ring (also 29..33)
    {128, 64, "tall2y"},       // 29: 8 warps of 64 x 16
    {64, 64, "mid2y"},         // 30: 8 warps of 32 x 16
    {64, 64, "mid2yk64"},      // 31: as 30, K step 64
    {128, 128, "big2yk64"},    // 32: as 28, K step 64
    {32, 64, "low2y"},         // 33: 8 warps of 16 x 16
};
inline constexpr int kDense2Count = static_cast<int>(sizeof(kDense2) / sizeof(kDense2[0]));
// Expert variants (NVFP4 and MXFP8). The engine uses kExpert2SmallNv, kExpert2SmallMx, kExpert2MidMx and
// kExpert2Large (rule: expert_shape2_id).
inline constexpr Fast2Variant kExpert2[] = {
    {128, 128, "big2"},        // 0: 8 warps of 64 x 32, 2 stages, NVFP4 table of byte pairs
    {128, 128, "big2n"},       // 1: as 0, NVFP4 table of single values
    {128, 128, "big2ne"},      // 2: as 1, output in pairs
    {128, 128, "big2s4"},      // 3: as 2, 4 stages
    {128, 64, "tall2s4"},      // 4: 8 warps of 64 x 16, 4 stages
    {256, 64, "w16tall"},      // 5: 16 warps of 64 x 16, 3 stages
    {64, 64, "mid2s4"},        // 6: 8 warps of 32 x 16, 4 stages
    {128, 128, "big2k64"},     // 7: as 2, K step 64, 3 stages
    {128, 128, "big2r6"},      // 8: as 2, 6 stages of the stored bytes (2 of the activations)
    {128, 64, "tall2r8"},      // 9: 8 warps of 64 x 16, 2 stages of the activations, 8 of the stored bytes
    {64, 64, "mid2r8"},        // 10: 8 warps of 32 x 16, 2 stages of the activations, 8 of the stored bytes
    {128, 256, "big3r4"},      // 11: 8 warps of 64 x 64, 2 stages of the activations, 4 of the stored bytes
    {128, 128, "big2r4"},      // 12: as 8, 4 stages of the stored bytes
    {128, 128, "big2h"},       // 13: as 2, addresses computed before the K loop (also in 14..17)
    {128, 64, "tall2h"},       // 14: as 9
    {128, 128, "big2hk64"},    // 15: as 13, K step 64
    {64, 64, "mid2h"},         // 16: 8 warps of 32 x 16, 2 stages of the activations, 4 of the stored bytes
    {128, 128, "big2hr4"},     // 17: as 13, 4 stages of the stored bytes
    {128, 128, "big2y"},       // 18: as 13, plain loads and one stage in place of the cp.async ring (also 19..21)
    {128, 64, "tall2y"},       // 19: 8 warps of 64 x 16
    {64, 64, "mid2y"},         // 20: 8 warps of 32 x 16
    {128, 128, "big2yk64"},    // 21: as 18, K step 64
    {64, 64, "mid2yk128"},     // 22: as 20, K step 128 (K must be a multiple of 128)
    {128, 128, "big2yk128"},   // 23: as 18, K step 128 (K must be a multiple of 128)
    {64, 64, "mid2hk64"},      // 24: as 16, K step 64
    {16, 128, "wide2hk64"},    // 25: 8 warps of 16 x 16, copy ring, K step 64 (node N3: decode-round shapes, 25..28)
    {16, 128, "wide2yk128"},   // 26: 8 warps of 16 x 16, plain loads, K step 128
    {16, 64, "w4yk128"},       // 27: 4 warps of 16 x 16, plain loads, K step 128
    {32, 64, "low2yk128"},     // 28: 8 warps of 16 x 16 (2 x 4), plain loads, K step 128
    {128, 128, "big2hp"},      // 29: as 13, NVFP4 table of byte pairs (one read for two values; 29..34: idea F of node N3)
    {64, 64, "mid2hk64p"},     // 30: as 24, table of byte pairs
    {64, 64, "mid2yk128p"},    // 31: as 22, table of byte pairs
    {128, 128, "big2yk128p"},  // 32: as 23, table of byte pairs
    {128, 128, "big2hps"},     // 33: as 29, 16-byte stores of the decoded blocks
    {64, 64, "mid2hk64ps"},    // 34: as 30, 16-byte stores of the decoded blocks
    {128, 128, "big2hs"},      // 35: as 13, 16-byte stores of the decoded blocks
    {64, 64, "mid2yk128s"},    // 36: as 22, 16-byte stores of the decoded blocks
};
inline constexpr int kExpert2Count = static_cast<int>(sizeof(kExpert2) / sizeof(kExpert2[0]));
inline constexpr int kExpert2MinTileRows = 16;   // smallest `rows` of kExpert2 (size of the tile list)
// NVFP4 with the outer scale inside the weight: each variant has a per-expert table. The variants with the table
// of byte pairs (expert2_uses_pairs) read the pair tables of the experts, the others the tables of single values.
inline constexpr bool expert2_uses_pairs(int v) { return v == 0 || (v >= 29 && v <= 34); }
inline constexpr bool expert2_scaled_ok(int v) { return v >= 0 && v < kExpert2Count; }
inline constexpr int fast2_class(const Fast2Variant& v) { return v.rows <= 16 ? kS2Wide : (v.rows <= 64 ? kS2Mid : kS2Big); }
inline constexpr int64_t fast2_ctas(const Fast2Variant& v, int64_t M, int64_t N) {
    return ((M + v.rows - 1) / v.rows) * ((N + v.cols - 1) / v.cols);
}
// Rule of the engine for a dense GEMM with M rows, N columns and K inputs (measured: docs/idea-log-P1.md).
//   K of one K step (64) or less: 64 x 64 with plain loads (the copy ring has no later step to prepare).
//   else the smallest tile that does not give more CTAs than the limit of its shape (CTAs that wait for an SM
//   cost more than the larger tile): 32 x 64, then 64 x 64 with the copy ring (up to one CTA for each SM),
//   then 64 x 64 with plain loads (4 CTAs for each SM; up to 1,024 CTAs, or any number of CTAs for 1..16 rows:
//   the unembedding of the decode rounds), else the big tile (least bytes copied for each FLOP).
// The variant with one warp for each 16 columns (nar2h) is not in the rule: it is the fastest at 16 rows, but
// with 1..4 rows and many columns it is slower than the reference kernel (all CTAs read the same few rows).
inline constexpr int kDense2Low = 26;      // low2h
inline constexpr int kDense2Mid = 23;      // mid2hk64
inline constexpr int kDense2MidY = 31;     // mid2yk64
inline constexpr int kDense2Big = 18;      // big2h
inline constexpr int64_t kFast2LowMaxCtas = 188;    // one CTA for each SM
inline constexpr int64_t kFast2MidMaxCtas = 188;    // one CTA for each SM
inline constexpr int64_t kFast2MidYMaxCtas = 1024;
inline constexpr int64_t kFast2OneStepK = 64;       // the K step of kDense2MidY
inline constexpr int64_t kFast2FewRows = 16;
inline constexpr int dense_shape2_id(int64_t M, int64_t N, int64_t K) {
    if (K <= kFast2OneStepK) return kDense2MidY;
    if (fast2_ctas(kDense2[kDense2Low], M, N) <= kFast2LowMaxCtas) return kDense2Low;
    const int64_t mid = fast2_ctas(kDense2[kDense2Mid], M, N);
    if (mid <= kFast2MidMaxCtas) return kDense2Mid;
    if (mid <= kFast2MidYMaxCtas || M <= kFast2FewRows) return kDense2MidY;
    return kDense2Big;
}
// Rule of the engine for a grouped expert GEMM: `rows` sorted rows of `experts_used` experts (measured:
// docs/idea-log-P1.md). With a mean of less than 128 rows for each expert the time is the read and the decode
// of the stored weights: the tile of 64 x 64 with 2 to 4 CTAs for each SM and a long K step is the fastest
// (MXFP8: plain loads, K step 128; NVFP4: copy ring, K step 64). MXFP8 with a mean of less than 256 rows: the
// tile of 128 x 128 with plain loads and K step 128. Else the tile of 128 x 128 with the copy ring.
// The variants with K step 128 need K % 128 == 0: fast2_scale_ok gives this for MXFP8 (K / 32 is a multiple of 4).
inline constexpr int kExpert2SmallNv = 24;   // mid2hk64
inline constexpr int kExpert2SmallMx = 22;   // mid2yk128
inline constexpr int kExpert2MidMx = 23;     // big2yk128
inline constexpr int kExpert2Large = 13;     // big2h
inline constexpr int64_t kExpert2SmallMeanRows = 128;
inline constexpr int64_t kExpert2MidMeanRows = 256;
inline constexpr int expert_shape2_id(int64_t rows, int64_t experts_used, bool mxfp8) {
    if (rows < kExpert2SmallMeanRows * experts_used) return mxfp8 ? kExpert2SmallMx : kExpert2SmallNv;
    if (mxfp8 && rows < kExpert2MidMeanRows * experts_used) return kExpert2MidMx;
    return kExpert2Large;
}
// ---------------------------------------------------------------------------------------------------------------
// The 16-row NVFP4 kernel (kernels/fast_gemm_rows16.cuh, node N3): row tiles of 1..16 rows, the weights decoded
// to the operand registers with a table of byte pairs. CTA tile: 16 rows x (8 * ct * warps) columns.
struct Nv16Variant {
    int warps, ct, kc;
    const char* name;
    int opt = 0;   // OPT of k_nv16: 1 = all table reads of a K step before its instructions, 2 = touch of the next
                   // K step, 4 = tables of single values in place of the pair tables
};
inline constexpr Nv16Variant kNv16[] = {
    {8, 2, 128, "n16w8c2"},      // 0: 16 x 128
    {4, 2, 128, "n16w4c2"},      // 1: 16 x 64
    {8, 4, 128, "n16w8c4"},      // 2: 16 x 256
    {4, 4, 128, "n16w4c4"},      // 3: 16 x 128
    {2, 4, 128, "n16w2c4"},      // 4: 16 x 64
    {8, 2, 64, "n16w8c2k64"},    // 5: 16 x 128, K step 64
    {1, 4, 128, "n16w1c4"},      // 6: 16 x 32, one warp
    {8, 1, 128, "n16w8c1"},      // 7: 16 x 64
    {8, 2, 128, "n16w8c2b", 1},  // 8: as 0, table reads before the instructions
    {8, 2, 128, "n16w8c2t", 2},  // 9: as 0, touch of the next K step
    {8, 2, 128, "n16w8c2bt", 3}, // 10: as 0, both
    {8, 4, 128, "n16w8c4bt", 3}, // 11: as 2, both
    {4, 2, 128, "n16w4c2bt", 3}, // 12: as 1, both
    {8, 1, 128, "n16w8c1bt", 3}, // 13: as 7, both
    {8, 2, 128, "n16w8c2n", 4},  // 14: as 0, tables of single values (14..19)
    {8, 2, 128, "n16w8c2nb", 5}, // 15: as 14, table reads before the instructions
    {4, 2, 128, "n16w4c2n", 4},  // 16: 16 x 64
    {8, 4, 128, "n16w8c4n", 4},  // 17: 16 x 256
    {4, 4, 128, "n16w4c4n", 4},  // 18: 16 x 128
    {8, 1, 128, "n16w8c1n", 4},  // 19: 16 x 64
    {8, 1, 128, "n16w8c1nb", 5}, // 20: as 19, table reads before the instructions
    {8, 4, 128, "n16w8c4nb", 5}, // 21: as 17, table reads before the instructions
};
inline constexpr int kNv16Count = static_cast<int>(sizeof(kNv16) / sizeof(kNv16[0]));
inline constexpr int nv16_cols(const Nv16Variant& v) { return 8 * v.ct * v.warps; }
// Number of 16-row tiles of a grouped GEMM (each expert with rows has ceil(rows / 16) tiles).
inline int64_t count_row_tiles(const std::vector<int32_t>& offs, int max_rows) {
    int64_t n = 0;
    for (size_t e = 0; e + 1 < offs.size(); ++e) n += (offs[e + 1] - offs[e] + max_rows - 1) / max_rows;
    return n;
}
// Rule of the engine: the 16-row kernel runs an NVFP4 expert call when the 16-row tiles are at most tiles_pct
// percent of the experts with rows (FastSwitches::nv16_tiles_pct; few experts have more than 16 rows: each
// 16-row tile reads the stored weights of its expert again). Else the rule of k_gemm2 (expert_shape2_rule).
// Returns the variant of kNv16, or -1. K must be a multiple of the K step of the variant.
inline constexpr int kNv16Rule = 15;   // n16w8c2nb: 8 warps, 16 x 128, tables of single values, reads before the instructions
inline constexpr int nv16_rule_id(int64_t tiles16, int64_t experts_used, int64_t K, int64_t tiles_pct = kNv16TilesPctDefault) {
    if (experts_used < 1 || tiles16 * 100 > experts_used * tiles_pct) return -1;
    return K % kNv16[kNv16Rule].kc == 0 ? kNv16Rule : -1;
}

// Rule of the engine for a grouped expert GEMM that the 16-row NVFP4 kernel does not run (node N3): MXFP8 with
// few experts above 16 rows (16-row tiles at most kExpert2TinyTilesNum / kExpert2TinyTilesDen of the experts
// with rows: the plain decode rounds and the speculative rounds of up to about 8 streams; measured: 3 to 9 %
// faster there, 3 % slower at 16 streams x 8 rows): CTAs of 4 warps and 16 x 64 (more CTAs for each SM read
// the stored bytes). Else expert_shape2_id.
inline constexpr int kExpert2TinyMx = 27;    // w4yk128
inline constexpr int64_t kExpert2TinyTilesNum = 9, kExpert2TinyTilesDen = 8;
inline constexpr int expert_shape2_rule(int64_t rows, int64_t experts_used, int64_t tiles16, bool mxfp8) {
    if (mxfp8 && experts_used >= 1 && tiles16 * kExpert2TinyTilesDen <= experts_used * kExpert2TinyTilesNum) return kExpert2TinyMx;
    return expert_shape2_id(rows, experts_used, mxfp8);
}

// ---------------------------------------------------------------------------------------------------------------
// The NVFP4 kernel with row tiles of 16 RT rows (kernels/fast_gemm_rowsn.cuh, node N5): the form of the 16-row
// kernel with RT instruction tiles of 16 rows for each warp. CTA tile: 16 rt rows x (8 * ct * warps) columns.
struct NvrVariant {
    int rt, warps, ct, kc;
    const char* name;
    int opt = 0;   // OPT of k_nvr: 1 = stored bytes of the next K step loaded before the instructions, 2 = activation
                   // operands by direct loads (no shared memory, no barrier in the K loop), 4 = the ldmatrix of a row
                   // tile directly before its instructions, 8 = the table rows of the scale codes 64..127 of the
                   // expert in the shared memory of the CTA, 16 / 32 = touch of the stored bytes 2 / 4 K steps ahead,
                   // 64 = the table row of a block in registers (two 16-byte loads, values by select and shift)
};
inline constexpr NvrVariant kNvr[] = {
    {1, 8, 2, 128, "r1w8c2"},        // 0: 16 x 128 (the form of n16w8c2nb)
    {1, 8, 2, 128, "r1w8c2p", 1},    // 1: as 0, stored bytes one K step ahead
    {1, 8, 2, 128, "r1w8c2d", 2},    // 2: as 0, direct activation loads
    {1, 8, 2, 128, "r1w8c2dp", 3},   // 3: as 0, both
    {2, 8, 2, 128, "r2w8c2"},        // 4: 32 x 128
    {4, 8, 2, 128, "r4w8c2"},        // 5: 64 x 128
    {4, 8, 1, 128, "r4w8c1"},        // 6: 64 x 64
    {8, 8, 1, 128, "r8w8c1"},        // 7: 128 x 64
    {4, 8, 2, 64, "r4w8c2k64"},      // 8: 64 x 128, K step 64
    {8, 8, 2, 64, "r8w8c2k64"},      // 9: 128 x 128, K step 64
    {2, 8, 2, 128, "r2w8c2p", 1},    // 10: as 4, stored bytes one K step ahead
    {4, 8, 2, 128, "r4w8c2p", 1},    // 11: as 5, stored bytes one K step ahead
    {2, 4, 2, 128, "r2w4c2"},        // 12: 32 x 64, 4 warps
    {4, 4, 2, 128, "r4w4c2"},        // 13: 64 x 64, 4 warps
    {8, 8, 2, 128, "r8w8c2"},        // 14: 128 x 128
    {2, 8, 2, 128, "r2w8c2d", 2},    // 15: as 4, direct activation loads
    {8, 8, 1, 64, "r8w8c1k64"},      // 16: 128 x 64, K step 64
    {4, 8, 1, 64, "r4w8c1k64"},      // 17: 64 x 64, K step 64
    {4, 8, 2, 128, "r4w8c2s", 4},    // 18: as 5, ldmatrix of a row tile directly before its instructions (18..21)
    {8, 8, 2, 128, "r8w8c2s", 4},    // 19: as 14
    {8, 8, 2, 64, "r8w8c2k64s", 4},  // 20: as 9
    {2, 8, 2, 128, "r2w8c2s", 4},    // 21: as 4
    {1, 8, 2, 128, "r1w8c2m", 8},    // 22: as 0, table rows in shared memory (22, 23, 26..33)
    {1, 8, 2, 128, "r1w8c2pm", 9},   // 23: as 1
    {1, 8, 2, 128, "r1w8c2u2", 16},  // 24: as 0, touch 2 K steps ahead
    {1, 8, 2, 128, "r1w8c2u4", 32},  // 25: as 0, touch 4 K steps ahead
    {2, 4, 2, 128, "r2w4c2m", 8},    // 26: as 12
    {4, 8, 2, 64, "r4w8c2k64m", 8},  // 27: as 8
    {4, 8, 2, 128, "r4w8c2m", 8},    // 28: as 5
    {8, 8, 2, 64, "r8w8c2k64m", 8},  // 29: as 9
    {4, 4, 2, 128, "r4w4c2m", 8},    // 30: as 13
    {2, 8, 2, 128, "r2w8c2m", 8},    // 31: as 4
    {8, 8, 2, 128, "r8w8c2m", 8},    // 32: as 14
    {4, 8, 2, 64, "r4w8c2k64pm", 9}, // 33: as 27, stored bytes one K step ahead
    {4, 8, 2, 64, "r4w8c2k64p", 1},  // 34: as 8, stored bytes one K step ahead
    {4, 8, 2, 64, "r4w8c2k64s", 4},  // 35: as 8, ldmatrix of a row tile directly before its instructions
    {4, 8, 2, 64, "r4w8c2k64ps", 5}, // 36: as 8, both
    {2, 8, 2, 128, "r2w8c2ps", 5},   // 37: as 21, stored bytes one K step ahead
    {4, 8, 2, 64, "r4w8c2k64g", 64},     // 38: as 8, table rows in registers (38..43)
    {4, 8, 2, 64, "r4w8c2k64psg", 69},   // 39: as 36
    {4, 8, 2, 128, "r4w8c2sg", 68},      // 40: as 18
    {8, 8, 2, 128, "r8w8c2sg", 68},      // 41: as 19
    {2, 8, 2, 128, "r2w8c2sg", 68},      // 42: as 21
    {1, 8, 2, 128, "r1w8c2pg", 65},      // 43: as 1
    // Node N6, idea J: 4 column tiles for each warp (the activation rows of a row tile are staged one time for
    // 256 columns in place of 128).
    {4, 8, 4, 64, "r4w8c4k64ps", 5},     // 44: 64 x 256, K step 64
    {2, 8, 4, 64, "r2w8c4k64ps", 5},     // 45: 32 x 256, K step 64
    {2, 8, 4, 128, "r2w8c4ps", 5},       // 46: 32 x 256
};
inline constexpr int kNvrCount = static_cast<int>(sizeof(kNvr) / sizeof(kNvr[0]));
inline constexpr int nvr_cols(const NvrVariant& v) { return 8 * v.ct * v.warps; }
inline constexpr int nvr_rows(const NvrVariant& v) { return 16 * v.rt; }
inline constexpr bool nvr_has_abl(int v) { return v == 0 || v == 5 || v == 28 || v == 8 || v == 38; }   // variants with ablation builds (benchmark)
// True when each variant of the map of MX_FAST_NVR is a variant of kNvr.
inline constexpr bool fast_nvr_map_ok(const FastSwitches& s) {
    for (int i = 0; i < s.nvr_n; ++i)
        if (s.nvr_variant[i] < 0 || s.nvr_variant[i] >= kNvrCount) return false;
    return true;
}
// Rule of the engine: the variant of kNvr for an NVFP4 expert call with `rows` sorted rows of `experts_used`
// experts that the 16-row kernel does not run, or -1 (the rule of k_gemm2 then). The map is FastSwitches (MX_FAST_NVR):
// the first entry whose mean is at least rows / experts_used. K must be a multiple of the K step of the variant.
inline constexpr int nvr_rule_id(const FastSwitches& s, int64_t rows, int64_t experts_used, int64_t K) {
    if (experts_used < 1) return -1;
    for (int i = 0; i < s.nvr_n; ++i) {
        if (rows <= static_cast<int64_t>(s.nvr_mean[i]) * experts_used) {
            const int v = s.nvr_variant[i];
            return (v >= 0 && v < kNvrCount && K % kNvr[v].kc == 0) ? v : -1;
        }
    }
    return -1;
}

// The dense kernel with copy warps (kernels/fast_gemm_cw.cuh, node N5): wr x wc tensor-core warps of
// (16 rt) x (8 ct), `cw` copy warps, the cp.async ring with `st` stages.
struct CwVariant {
    int wr, wc, rt, ct, kc, st, cw;
    const char* name;
};
inline constexpr CwVariant kDenseCw[] = {
    {2, 3, 4, 4, 32, 2, 2, "cw6c2"},   // 0: 6 tensor-core warps of 64 x 32 (tile 128 x 96), 2 copy warps
    {2, 4, 4, 4, 32, 2, 2, "cw8c2"},   // 1: 8 tensor-core warps (tile 128 x 128), 2 copy warps
    {2, 4, 4, 4, 32, 2, 1, "cw8c1"},   // 2: 8 tensor-core warps, 1 copy warp
    {2, 3, 4, 4, 32, 2, 1, "cw6c1"},   // 3: 6 tensor-core warps, 1 copy warp
    {2, 4, 4, 4, 32, 2, 4, "cw8c4"},   // 4: 8 tensor-core warps, 4 copy warps
    {2, 2, 4, 4, 32, 2, 2, "cw4c2"},   // 5: 4 tensor-core warps (tile 128 x 64), 2 copy warps
};
inline constexpr int kDenseCwCount = static_cast<int>(sizeof(kDenseCw) / sizeof(kDenseCw[0]));
inline constexpr int cw_rows(const CwVariant& v) { return 16 * v.rt * v.wr; }
inline constexpr int cw_cols(const CwVariant& v) { return 8 * v.ct * v.wc; }
inline constexpr bool cw_has_abl(int v) { return v == 0 || v == 1; }
// Rule of the engine: the copy-warp variant `cw` (FastSwitches::cw) runs the dense calls that dense_shape2_id
// gives to the big tile; else -1. K must be a multiple of the K step of the variant.
inline constexpr int dense_cw_rule_id(int cw, int64_t M, int64_t N, int64_t K) {
    if (cw < 0 || cw >= kDenseCwCount) return -1;
    if (dense_shape2_id(M, N, K) != kDense2Big) return -1;
    return K % kDenseCw[cw].kc == 0 ? cw : -1;
}

// ---------------------------------------------------------------------------------------------------------------
// The 16-row NVFP4 kernel with load instructions that read full lines of the stored bytes
// (kernels/fast_gemm_rowsl.cuh, node N6): the form of n16w8c2nb. lb: K steps of 128 in one burst of loads (2: one
// line of 128 stored bytes of each weight row). lf: 0 = each lane loads all pieces of its weight row (k_nv16),
// 1 = the 4 lanes of a row load different pieces (64 bytes of a row in one instruction), 2 = 8 lanes load the 8
// pieces of a line of a row (128 bytes of a row in one instruction); 1 and 2: the lanes exchange the pieces by
// warp shuffles; 3 = the loads of 2, the lanes exchange the pieces through shared memory of the warp and read
// their bytes with byte loads. CTA tile: 16 rows x (8 * ct * warps) columns.
struct NvlVariant {
    int warps, ct, lb, lf;
    const char* name;
};
inline constexpr NvlVariant kNvl[] = {
    {8, 2, 1, 0, "l1w8c2"},   // 0: the loads of n16w8c2nb (control)
    {8, 2, 2, 0, "l2w8c2"},   // 1: bursts of one line, each lane loads all pieces
    {8, 2, 1, 1, "d1w8c2"},   // 2: 64 bytes of a row in one instruction, one K step
    {8, 2, 2, 1, "d2w8c2"},   // 3: 64 bytes of a row in one instruction, the two halves of a line back to back
    {8, 2, 2, 2, "q2w8c2"},   // 4: 128 bytes of a row in one instruction
    {8, 1, 2, 1, "d2w8c1"},   // 5: 16 x 64
    {8, 1, 2, 2, "q2w8c1"},   // 6
    {4, 2, 2, 1, "d2w4c2"},   // 7: 4 warps, 16 x 64
    {4, 2, 2, 2, "q2w4c2"},   // 8
    {4, 4, 2, 2, "q2w4c4"},   // 9: 4 warps, 16 x 128
    {8, 2, 2, 3, "x2w8c2"},   // 10: 128 bytes of a row in one instruction, exchange through shared memory of the warp
    {8, 1, 2, 3, "x2w8c1"},   // 11: 16 x 64
    {4, 2, 2, 3, "x2w4c2"},   // 12: 4 warps, 16 x 64
    {4, 4, 2, 3, "x2w4c4"},   // 13: 4 warps, 16 x 128
};
inline constexpr int kNvlCount = static_cast<int>(sizeof(kNvl) / sizeof(kNvl[0]));
inline constexpr int kNvlKc = 128;   // K step of k_nvl
inline constexpr int nvl_cols(const NvlVariant& v) { return 8 * v.ct * v.warps; }
inline constexpr bool nvl_has_abl(int v) { return v == 0 || v == 3 || v == 4 || v == 10; }   // variants with ablation builds (benchmark)
// Rule of the engine: the variant of kNvl that runs a call of the 16-row kernel (sw_nvl: FastSwitches::nvl), or
// -1 (k_nv16 runs it). K must be a multiple of the K step, and a weight row (K / 2 stored bytes) must be a
// multiple of the line of 128 bytes: only then each load of a line is one full line of each row (gate/up with
// K = 2,304: yes; down with K = 1,152: no, and the line forms are 5 to 15 % slower there; docs/idea-log-P1.md,
// part 4).
// tiles16, experts_used, tiles_pct: the limit of FastSwitches::nvl_tiles_pct.
inline constexpr int nvl_rule_id(int sw_nvl, int64_t K, int64_t tiles16 = 0, int64_t experts_used = 1, int64_t tiles_pct = kNvlTilesPctDefault) {
    if (experts_used < 1 || tiles16 * 100 > experts_used * tiles_pct) return -1;
    return (sw_nvl >= 0 && sw_nvl < kNvlCount && K % kNvlKc == 0 && (K / 2) % 128 == 0) ? sw_nvl : -1;
}

// Name of the kernel variant that did a call, for the benchmark lines: a call that version 2 gave to version 1
// (counter v2_to_v1) has the name of the version 1 shapes, not the name of the version 2 variant that was asked.
inline constexpr const char* fast_shape_label(int impl, bool v2_gave_to_v1, const char* v2_name, const char* v1_name) {
    return (impl == 2 && !v2_gave_to_v1) ? v2_name : v1_name;
}

// More conditions of the version 2 kernel for NVFP4 and MXFP8 weights: it copies the block scales in 4-byte
// words. s_addr: address of the scale array; scale_row_bytes: K / 16 (NVFP4) or K / 32 (MXFP8).
inline constexpr bool fast2_scale_ok(uint64_t s_addr, int64_t scale_row_bytes) { return s_addr % 4 == 0 && scale_row_bytes % 4 == 0; }

// Row tiles of the grouped expert GEMM for the version 2 kernel: the rows of one expert are cut into tiles of
// up to max_rows rows. GemmTile::slot is the EXPERT ID. scale: per-expert factor, or nullptr for 1.
// Returns the number of experts that have rows.
inline int make_row_tiles(const std::vector<int32_t>& offs, const float* scale, int max_rows, std::vector<GemmTile>& out) {
    if (max_rows < 1) throw std::invalid_argument("make_row_tiles: max_rows");
    out.clear();
    int used = 0;
    const int experts = static_cast<int>(offs.size()) - 1;
    for (int e = 0; e < experts; ++e) {
        const int32_t first = offs[static_cast<size_t>(e)];
        const int32_t n = offs[static_cast<size_t>(e) + 1] - first;
        if (n < 0) throw std::invalid_argument("make_row_tiles: offsets are not ascending");
        if (n == 0) continue;
        ++used;
        const float sc = scale ? scale[e] : 1.0f;
        for (int32_t r = 0; r < n; r += max_rows) out.push_back({e, first + r, std::min<int32_t>(max_rows, n - r), sc});
    }
    return used;
}
// Largest number of tiles of make_row_tiles for `rows` sorted rows of `experts` experts.
inline constexpr int64_t max_row_tiles(int64_t rows, int64_t experts, int64_t max_rows) { return std::min(rows, experts) + rows / max_rows; }

// ---------------------------------------------------------------------------------------------------------------
// Launch counters: per kernel and shape the fast launches, per kernel and reason the reference launches.
struct FastCounters {
    uint64_t calls[kFastKernelCount] = {};                     // GEMM calls that the fast path did
    uint64_t launches[kFastKernelCount][kShapeCount] = {};     // kernel launches of the fast path
    uint64_t fallback[kFastKernelCount][kFallbackCount] = {};  // GEMM calls that went to the reference kernel
    uint64_t launches2[kFastKernelCount][kS2EngineCount] = {}; // kernel launches of the version 2 kernel (experts
                                                               // and other variants: counted as kS2Big)
    uint64_t v2_to_v1[kFastKernelCount] = {};                  // calls that the version 2 kernel gave to version 1
    uint64_t scaled_tables = 0;                                // sets of per-expert NVFP4 value tables made (1 MiB for 128 experts)
    uint64_t pair_table_bytes = 0;                             // device bytes of the per-expert NVFP4 pair tables (16-row kernel)
    uint64_t nv16_calls = 0;                                   // NVFP4 expert calls that the 16-row kernel did
    uint64_t nvr_calls = 0;                                    // NVFP4 expert calls that the kernel k_nvr did (node N5)
    uint64_t cw_calls = 0;                                     // dense calls that the copy-warp kernel did (node N5)
    uint64_t nvl_calls = 0;                                    // NVFP4 expert calls that the kernel k_nvl did (node N6)
    void clear() { *this = FastCounters{}; }
    uint64_t fast_launches() const {
        uint64_t s = 0;
        for (const auto& k : launches)
            for (uint64_t v : k) s += v;
        for (const auto& k : launches2)
            for (uint64_t v : k) s += v;
        return s;
    }
    uint64_t fallbacks() const {
        uint64_t s = 0;
        for (const auto& k : fallback)
            for (uint64_t v : k) s += v;
        return s;
    }
};
// The map of MX_FAST_NVR as text ("0" or "variant:mean,...").
inline std::string fast_nvr_map_text(const FastSwitches& s) {
    if (s.nvr_n == 0) return "0";
    std::string t;
    for (int i = 0; i < s.nvr_n; ++i) t += (i ? "," : "") + std::to_string(s.nvr_variant[i]) + ":" + std::to_string(s.nvr_mean[i]);
    return t;
}
// One JSON object on one line.
inline std::string fast_counters_json(const FastSwitches& sw, const FastCounters& c) {
    std::string j = "{\"mx_fast_stats\": 1, \"MX_REF\": " + std::to_string(sw.ref ? 1 : 0) + ", \"MX_FAST_IMPL\": " + std::to_string(sw.impl) +
                    ", \"nv_scaled_tables\": " + std::to_string(c.scaled_tables) +
                    ", \"nv_pair_table_bytes\": " + std::to_string(c.pair_table_bytes) + ", \"nv16_calls\": " + std::to_string(c.nv16_calls) +
                    ", \"MX_FAST_NV16\": " + std::to_string(sw.nv16 ? 1 : 0) +
                    ", \"MX_FAST_NV16_TILES\": " + std::to_string(sw.nv16_tiles_pct) + ", \"nvr_calls\": " + std::to_string(c.nvr_calls) +
                    ", \"cw_calls\": " + std::to_string(c.cw_calls) + ", \"MX_FAST_NVR\": \"" + fast_nvr_map_text(sw) + "\", \"MX_FAST_CW\": " +
                    std::to_string(sw.cw) + ", \"nvl_calls\": " + std::to_string(c.nvl_calls) + ", \"MX_FAST_NVL\": " + std::to_string(sw.nvl);
    for (int k = 0; k < kFastKernelCount; ++k) {
        char buf[560];
        std::snprintf(buf, sizeof(buf),
                      ", \"%s\": {\"on\": %d, \"calls\": %llu, \"launches_wide\": %llu, \"launches_square\": %llu, "
                      "\"launches_wide2\": %llu, \"launches_mid2\": %llu, \"launches_big2\": %llu, \"v2_to_v1\": %llu, "
                      "\"fallback_switch\": %llu, \"fallback_shape\": %llu, \"fallback_align\": %llu, \"fallback_wdef\": %llu}",
                      fast_kernel_name(k), sw.on[k] ? 1 : 0, static_cast<unsigned long long>(c.calls[k]),
                      static_cast<unsigned long long>(c.launches[k][kShapeWide]), static_cast<unsigned long long>(c.launches[k][kShapeSquare]),
                      static_cast<unsigned long long>(c.launches2[k][kS2Wide]), static_cast<unsigned long long>(c.launches2[k][kS2Mid]),
                      static_cast<unsigned long long>(c.launches2[k][kS2Big]), static_cast<unsigned long long>(c.v2_to_v1[k]),
                      static_cast<unsigned long long>(c.fallback[k][kFallbackSwitch]), static_cast<unsigned long long>(c.fallback[k][kFallbackShape]),
                      static_cast<unsigned long long>(c.fallback[k][kFallbackAlign]), static_cast<unsigned long long>(c.fallback[k][kFallbackWdef]));
        j += buf;
    }
    j += "}";
    return j;
}

// ---------------------------------------------------------------------------------------------------------------
// Floor arithmetic of one GEMM call (hardware README, section 1; docs/NODE_TABLE.md, section 1).
inline constexpr double kPeakBf16Flops = 467.6e12;     // BF16 tensor core, 8 or more warps per SM [M]
inline constexpr double kPeakReadBytes = 1536.0e9;     // device memory read, loads of 16 or 32 B [M]
inline constexpr double gemm_flops(int64_t rows, int64_t N, int64_t K) {
    return 2.0 * static_cast<double>(rows) * static_cast<double>(N) * static_cast<double>(K);
}
// Stored bytes of one weight matrix [N, K] with its block scales.
inline constexpr int64_t weight_bytes_bf16(int64_t N, int64_t K) { return N * K * 2; }
inline constexpr int64_t weight_bytes_nvfp4(int64_t N, int64_t K) { return N * K / 2 + N * K / 16; }
inline constexpr int64_t weight_bytes_mxfp8(int64_t N, int64_t K) { return N * K + N * K / 32; }
struct GemmFloor {
    double compute_ms, bytes_ms, floor_ms;
};
// bytes: all bytes that the call must read from device memory one time (weights used + activations).
inline constexpr GemmFloor gemm_floor(double flops, double bytes) {
    const double c = flops / kPeakBf16Flops * 1e3, b = bytes / kPeakReadBytes * 1e3;
    return {c, b, c > b ? c : b};
}

}  // namespace mx
