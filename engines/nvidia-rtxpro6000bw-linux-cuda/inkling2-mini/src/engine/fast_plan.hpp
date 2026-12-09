// Host-side parts of the product (fast) path, stage 1: switches, counters, CTA tile shapes, the row-tile plan
// of the grouped expert GEMM, the conditions of the fast kernels, and the floor arithmetic of the benchmark.
// No device code. Design: docs/PRODUCT_PATH.md.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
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

struct FastSwitches {
    bool on[kFastKernelCount] = {true, true, true};
    bool ref = false;     // MX_REF=1
    bool stats = false;   // MX_FAST_STATS=1: print the counters when the engine is destroyed
    int impl = kFastImplDefault;   // MX_FAST_IMPL: 1 = kernels/fast_kernels.cuh, 2 = kernels/fast_gemm_v2.cuh
};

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
enum FastFallback { kFallbackSwitch = 0, kFallbackShape, kFallbackAlign, kFallbackCount };
inline const char* fast_fallback_name(int f) {
    static const char* names[kFallbackCount] = {"switch", "shape", "align"};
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
};
inline constexpr int kExpert2Count = static_cast<int>(sizeof(kExpert2) / sizeof(kExpert2[0]));
inline constexpr int kExpert2MinTileRows = 64;   // smallest `rows` of kExpert2 (size of the tile list)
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
// One JSON object on one line.
inline std::string fast_counters_json(const FastSwitches& sw, const FastCounters& c) {
    std::string j = "{\"mx_fast_stats\": 1, \"MX_REF\": " + std::to_string(sw.ref ? 1 : 0) + ", \"MX_FAST_IMPL\": " + std::to_string(sw.impl);
    for (int k = 0; k < kFastKernelCount; ++k) {
        char buf[480];
        std::snprintf(buf, sizeof(buf),
                      ", \"%s\": {\"on\": %d, \"calls\": %llu, \"launches_wide\": %llu, \"launches_square\": %llu, "
                      "\"launches_wide2\": %llu, \"launches_mid2\": %llu, \"launches_big2\": %llu, \"v2_to_v1\": %llu, "
                      "\"fallback_switch\": %llu, \"fallback_shape\": %llu, \"fallback_align\": %llu}",
                      fast_kernel_name(k), sw.on[k] ? 1 : 0, static_cast<unsigned long long>(c.calls[k]),
                      static_cast<unsigned long long>(c.launches[k][kShapeWide]), static_cast<unsigned long long>(c.launches[k][kShapeSquare]),
                      static_cast<unsigned long long>(c.launches2[k][kS2Wide]), static_cast<unsigned long long>(c.launches2[k][kS2Mid]),
                      static_cast<unsigned long long>(c.launches2[k][kS2Big]), static_cast<unsigned long long>(c.v2_to_v1[k]),
                      static_cast<unsigned long long>(c.fallback[k][kFallbackSwitch]), static_cast<unsigned long long>(c.fallback[k][kFallbackShape]),
                      static_cast<unsigned long long>(c.fallback[k][kFallbackAlign]));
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
