// Host tests of the host parts of the fast path (src/engine/fast_plan.hpp): switches, shapes, conditions, the
// row-tile plan of the grouped expert GEMM, counters and the floor arithmetic.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "engine/fast_plan.hpp"
#include "mini_test.hpp"

using namespace mx;

static FastSwitches switches_of(const std::map<std::string, std::string>& env) {
    return read_fast_switches([&env](const char* name) -> const char* {
        const auto it = env.find(name);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

static void test_switches() {
    FastSwitches s = switches_of({});
    CHECK(s.on[kFastDense] && s.on[kFastExpertNvfp4] && s.on[kFastExpertMxfp8] && !s.ref && !s.stats);   // default: fast on
    s = switches_of({{"MX_REF", "1"}});
    CHECK(!s.on[kFastDense] && !s.on[kFastExpertNvfp4] && !s.on[kFastExpertMxfp8] && s.ref);
    s = switches_of({{"MX_REF", "1"}, {"MX_FAST_DENSE", "1"}});   // the master switch wins
    CHECK(!s.on[kFastDense] && s.ref);
    s = switches_of({{"MX_REF", "0"}, {"MX_FAST_DENSE", "0"}, {"MX_FAST_STATS", "1"}});
    CHECK(!s.on[kFastDense] && s.on[kFastExpertNvfp4] && s.on[kFastExpertMxfp8] && !s.ref && s.stats);
    s = switches_of({{"MX_FAST_EXPERT_NVFP4", "0"}});
    CHECK(s.on[kFastDense] && !s.on[kFastExpertNvfp4] && s.on[kFastExpertMxfp8]);
    s = switches_of({{"MX_FAST_EXPERT_MXFP8", "0"}, {"MX_FAST_EXPERT_NVFP4", "1"}});
    CHECK(s.on[kFastDense] && s.on[kFastExpertNvfp4] && !s.on[kFastExpertMxfp8]);
    s = switches_of({{"MX_FAST_DENSE", ""}});   // an empty value is "not set"
    CHECK(s.on[kFastDense]);
    CHECK_THROWS(switches_of({{"MX_REF", "yes"}}));
    // Version of the fast kernels.
    CHECK(switches_of({}).impl == kFastImplDefault && (kFastImplDefault == 1 || kFastImplDefault == 2));
    CHECK(switches_of({{"MX_FAST_IMPL", "1"}}).impl == 1 && switches_of({{"MX_FAST_IMPL", "2"}}).impl == 2);
    CHECK(switches_of({{"MX_FAST_IMPL", ""}}).impl == kFastImplDefault);
    CHECK_THROWS(switches_of({{"MX_FAST_IMPL", "3"}}));
    CHECK_THROWS(switches_of({{"MX_FAST_IMPL", "0"}}));
    CHECK_THROWS(switches_of({{"MX_FAST_DENSE", "2"}}));
    CHECK_THROWS(switches_of({{"MX_FAST_STATS", "on"}}));
    CHECK(std::strcmp(fast_kernel_name(kFastDense), "DENSE") == 0 && std::strcmp(fast_kernel_name(kFastExpertNvfp4), "EXPERT_NVFP4") == 0);
    CHECK(std::strcmp(fast_kernel_name(kFastExpertMxfp8), "EXPERT_MXFP8") == 0 && std::strcmp(fast_kernel_name(-1), "?") == 0);
    CHECK(std::strcmp(fast_kernel_name(kFastKernelCount), "?") == 0);
    CHECK(std::strcmp(fast_fallback_name(kFallbackSwitch), "switch") == 0 && std::strcmp(fast_fallback_name(kFallbackShape), "shape") == 0);
    CHECK(std::strcmp(fast_fallback_name(kFallbackAlign), "align") == 0 && std::strcmp(fast_fallback_name(9), "?") == 0);
    CHECK(std::strcmp(fast_fallback_name(-1), "?") == 0);
}

static void test_shapes_and_conditions() {
    CHECK(kFastWide.rows == 16 && kFastWide.cols == 256 && kFastWide.kc == 32);
    CHECK(kFastSquare.rows == 64 && kFastSquare.cols == 64 && kFastSquare.kc == 64);
    CHECK(fast_shape(kShapeWide).cols == 256 && fast_shape(kShapeSquare).cols == 64);
    CHECK(kFastWarps == 8 && kFastWarps % 4 == 0);
    CHECK(dense_shape_id(1) == kShapeWide && dense_shape_id(16) == kShapeWide && dense_shape_id(17) == kShapeSquare && dense_shape_id(8192) == kShapeSquare);
    // All K values of the model are multiples of 64: 2304, 1152, 3072, 4608, 64.
    for (int64_t K : {2304, 1152, 3072, 4608, 64}) CHECK(fast_shape_ok(1, 24, K) && fast_shape_ok(8192, 201024, K));
    CHECK(!fast_shape_ok(0, 24, 2304) && !fast_shape_ok(1, 0, 2304) && !fast_shape_ok(1, 24, 0) && !fast_shape_ok(1, 24, 32));
    CHECK(!fast_shape_ok(1, 24, 96) && !fast_shape_ok(1, 24, 2304 + 16));
    CHECK(!fast_shape_ok(1, 2147483647, 64) && !fast_shape_ok(2147483647, 1, 64));
    CHECK(fast_align_ok(4096, 2304, 8192, 4608));
    CHECK(fast_align_ok(4096, 1152, 8192, 576) && fast_align_ok(0, 64, 16, 1152));
    CHECK(!fast_align_ok(4104, 2304, 8192, 4608));   // activations not at 16 bytes
    CHECK(!fast_align_ok(4096, 2308, 8192, 4608));   // row stride not a multiple of 8 values
    CHECK(!fast_align_ok(4096, 2304, 8200, 4608));   // weights not at 16 bytes
    CHECK(!fast_align_ok(4096, 2304, 8192, 72));     // weight row not a multiple of 16 bytes
}

// Checks the tiles against the offsets: each sorted row is in one tile, with the expert and the scale of its row.
static void check_tiles(const std::vector<int32_t>& offs, const float* scale, const FastTiles& t) {
    const int experts = static_cast<int>(offs.size()) - 1;
    const int rows = offs.back();
    std::vector<int> seen(static_cast<size_t>(rows), 0);
    int used = 0;
    for (int e = 0; e < experts; ++e) used += offs[static_cast<size_t>(e) + 1] > offs[static_cast<size_t>(e)] ? 1 : 0;
    CHECK(t.experts_used == used);
    std::vector<int> wide_per_expert(static_cast<size_t>(experts), 0);
    for (int s = 0; s < kShapeCount; ++s) {
        const FastShape sh = fast_shape(s);
        for (const GemmTile& g : t.shape[s]) {
            CHECK(g.slot >= 0 && g.slot < experts);
            CHECK(g.rows >= 1 && g.rows <= sh.rows);
            if (s == kShapeSquare) CHECK(g.rows > kFastWide.rows);
            else wide_per_expert[static_cast<size_t>(g.slot)]++;
            CHECK(g.row0 >= offs[static_cast<size_t>(g.slot)] && g.row0 + g.rows <= offs[static_cast<size_t>(g.slot) + 1]);
            CHECK(g.scale == (scale ? scale[g.slot] : 1.0f));
            for (int r = g.row0; r < g.row0 + g.rows; ++r) seen[static_cast<size_t>(r)]++;
        }
        // Tiles are in ascending row order (expert by expert).
        for (size_t i = 1; i < t.shape[s].size(); ++i) CHECK(t.shape[s][i].row0 > t.shape[s][i - 1].row0);
    }
    for (int r = 0; r < rows; ++r) CHECK(seen[static_cast<size_t>(r)] == 1);
    for (int e = 0; e < experts; ++e) CHECK(wide_per_expert[static_cast<size_t>(e)] <= 1);
    CHECK(static_cast<int64_t>(t.shape[kShapeWide].size()) <= max_wide_tiles(rows, experts));
    CHECK(static_cast<int64_t>(t.shape[kShapeSquare].size()) <= max_square_tiles(rows));
}

static void test_tiles() {
    FastTiles t;
    // Row counts per expert: 0, 1, 16, 17, 64, 65, 80, 81, 0, 200.
    const std::vector<int> counts = {0, 1, 16, 17, 64, 65, 80, 81, 0, 200};
    std::vector<int32_t> offs = {0};
    std::vector<float> scale;
    for (size_t e = 0; e < counts.size(); ++e) {
        offs.push_back(offs.back() + counts[e]);
        scale.push_back(0.5f + static_cast<float>(e));
    }
    make_fast_tiles(offs, scale.data(), t);
    check_tiles(offs, scale.data(), t);
    CHECK(t.experts_used == 8);
    // wide: experts 1 (1 row), 2 (16), 5 (65 = 64 + 1), 6 (80 = 64 + 16), 9 (200 = 3 * 64 + 8).
    CHECK(t.shape[kShapeWide].size() == 5);
    CHECK(t.shape[kShapeWide][0].slot == 1 && t.shape[kShapeWide][0].rows == 1 && t.shape[kShapeWide][0].row0 == 0);
    CHECK(t.shape[kShapeWide][1].slot == 2 && t.shape[kShapeWide][1].rows == 16);
    CHECK(t.shape[kShapeWide][2].slot == 5 && t.shape[kShapeWide][2].rows == 1);
    CHECK(t.shape[kShapeWide][3].slot == 6 && t.shape[kShapeWide][3].rows == 16);
    CHECK(t.shape[kShapeWide][4].slot == 9 && t.shape[kShapeWide][4].rows == 8 && t.shape[kShapeWide][4].scale == 9.5f);
    // square: 3 (17), 4 (64), 5 (64), 6 (64), 7 (64 + 17), 9 (3 * 64).
    CHECK(t.shape[kShapeSquare].size() == 1 + 1 + 1 + 1 + 2 + 3);
    CHECK(t.shape[kShapeSquare][0].slot == 3 && t.shape[kShapeSquare][0].rows == 17);
    CHECK(t.shape[kShapeSquare][4].slot == 7 && t.shape[kShapeSquare][4].rows == 64);
    CHECK(t.shape[kShapeSquare][5].slot == 7 && t.shape[kShapeSquare][5].rows == 17);
    // No scale: 1.
    make_fast_tiles(offs, nullptr, t);
    check_tiles(offs, nullptr, t);
    CHECK(t.shape[kShapeWide][0].scale == 1.0f);
    // No rows at all.
    make_fast_tiles({0, 0, 0}, nullptr, t);
    CHECK(t.shape[kShapeWide].empty() && t.shape[kShapeSquare].empty() && t.experts_used == 0);
    CHECK_THROWS(make_fast_tiles({0, 5, 3}, nullptr, t));
    // With the real sort: 300 tokens, 8 different experts per token, 128 experts (as the engine calls it).
    std::vector<int32_t> ids(300 * 8);
    uint64_t seed = 7;
    for (int tok = 0; tok < 300; ++tok) {
        bool used[128] = {};
        for (int k = 0; k < 8; ++k) {
            int e;
            do {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                // A skew: half of the draws come from the first 8 experts.
                e = static_cast<int>((seed >> 33) % ((seed >> 60) & 1 ? 8u : 128u));
            } while (used[e]);
            used[e] = true;
            ids[static_cast<size_t>(tok) * 8 + k] = e;
        }
    }
    ExpertRows rows;
    sort_rows_by_expert(ids.data(), 300, 8, 128, rows);
    std::vector<float> s128(128);
    for (int e = 0; e < 128; ++e) s128[static_cast<size_t>(e)] = 1.0f / static_cast<float>(e + 1);
    make_fast_tiles(rows.offs, s128.data(), t);
    check_tiles(rows.offs, s128.data(), t);
    CHECK(!t.shape[kShapeSquare].empty() && !t.shape[kShapeWide].empty());
    CHECK(max_wide_tiles(8, 128) == 8 && max_wide_tiles(65536, 128) == 128 && max_square_tiles(16) == 0 && max_square_tiles(17) == 1);
    CHECK(max_square_tiles(65536) == 3855);
}

// Row tiles of the version 2 expert kernel: each row is in one tile, in order; a tile has rows of one expert,
// 1..max_rows rows, the expert id as slot and the scale of the expert.
static void test_row_tiles() {
    const float scales[5] = {0.5f, 2.0f, 3.0f, 4.0f, 5.0f};
    const std::vector<int32_t> offs = {0, 0, 1, 129, 130 + 256, 130 + 256 + 300};   // rows per expert: 0, 1, 128, 257, 300
    for (int max_rows : {64, 128, 256}) {
        std::vector<GemmTile> t = {{9, 9, 9, 9.0f}};   // old content must go
        const int used = make_row_tiles(offs, scales, max_rows, t);
        CHECK(used == 4);
        int32_t next = 0;
        size_t want = 0;
        for (size_t e = 0; e + 1 < offs.size(); ++e) want += static_cast<size_t>((offs[e + 1] - offs[e] + max_rows - 1) / max_rows);
        CHECK(t.size() == want);
        for (const GemmTile& g : t) {
            CHECK(g.row0 == next && g.rows >= 1 && g.rows <= max_rows);
            CHECK(g.slot >= 1 && g.slot <= 4 && g.row0 >= offs[static_cast<size_t>(g.slot)] &&
                  g.row0 + g.rows <= offs[static_cast<size_t>(g.slot) + 1]);
            CHECK(g.scale == scales[g.slot]);
            // Only the last tile of an expert is not full.
            CHECK(g.rows == max_rows || g.row0 + g.rows == offs[static_cast<size_t>(g.slot) + 1]);
            next = g.row0 + g.rows;
        }
        CHECK(next == offs.back());
        CHECK(static_cast<int64_t>(t.size()) <= max_row_tiles(offs.back(), 5, max_rows));
    }
    std::vector<GemmTile> t;
    CHECK(make_row_tiles({0, 3}, nullptr, 128, t) == 1 && t.size() == 1 && t[0].scale == 1.0f && t[0].rows == 3 && t[0].slot == 0);
    CHECK(make_row_tiles({0, 0, 0}, nullptr, 128, t) == 0 && t.empty());
    CHECK_THROWS(make_row_tiles({0, 5, 3}, nullptr, 128, t));
    CHECK_THROWS(make_row_tiles({0, 5}, nullptr, 0, t));
    CHECK(max_row_tiles(8, 128, 128) == 8 && max_row_tiles(65536, 128, 64) == 128 + 1024 && max_row_tiles(0, 128, 64) == 0);
    // The scale words of the version 2 kernel.
    CHECK(fast2_scale_ok(64, 144) && fast2_scale_ok(4, 72) && !fast2_scale_ok(2, 144) && !fast2_scale_ok(64, 6) && !fast2_scale_ok(64, 2));
    // The variant tables: tiles of whole instruction tiles; the tile list is sized for the smallest expert tile.
    for (int i = 0; i < kDense2Count; ++i) CHECK(kDense2[i].rows % 16 == 0 && kDense2[i].cols % 16 == 0 && kDense2[i].rows >= 16 && kDense2[i].name[0] != 0);
    for (int i = 0; i < kExpert2Count; ++i) CHECK(kExpert2[i].rows % 16 == 0 && kExpert2[i].cols % 16 == 0 && kExpert2[i].rows >= kExpert2MinTileRows);
    CHECK(kS2Wide == 0 && kS2Mid == 1 && kS2Big == 2 && kS2EngineCount == 3);
    CHECK(fast2_class(Fast2Variant{16, 16, "a"}) == kS2Wide && fast2_class(Fast2Variant{32, 64, "b"}) == kS2Mid &&
          fast2_class(Fast2Variant{64, 64, "c"}) == kS2Mid && fast2_class(Fast2Variant{128, 64, "d"}) == kS2Big);
    CHECK(fast2_ctas(Fast2Variant{128, 128, "x"}, 2048, 3072) == 16 * 24 && fast2_ctas(Fast2Variant{128, 128, "x"}, 1, 1) == 1 &&
          fast2_ctas(Fast2Variant{64, 64, "x"}, 65, 64) == 2);
    // The rule of the engine. Dense: the variants are in the table, and each has the tile that the rule assumes.
    for (int v : {kDense2Low, kDense2Mid, kDense2MidY, kDense2Big}) CHECK(v >= 0 && v < kDense2Count);
    CHECK(kDense2[kDense2Low].rows < kDense2[kDense2Mid].rows + 1 && kDense2[kDense2Mid].rows <= kDense2[kDense2Big].rows);
    CHECK(kDense2[kDense2MidY].rows == kDense2[kDense2Mid].rows && kDense2[kDense2MidY].cols == kDense2[kDense2Mid].cols);
    CHECK(kFast2MidMaxCtas < kFast2MidYMaxCtas);
    for (int M : {1, 4, 16, 17, 64, 256, 2048, 8192}) {
        for (int N : {24, 32, 64, 128, 384, 1024, 2304, 3072, 201024}) {
            for (int K : {64, 128, 2304, 4608}) {
                const int v = dense_shape2_id(M, N, K);
                const int64_t low = fast2_ctas(kDense2[kDense2Low], M, N), mid = fast2_ctas(kDense2[kDense2Mid], M, N);
                CHECK(v == (K <= kFast2OneStepK ? kDense2MidY
                            : (low <= kFast2LowMaxCtas ? kDense2Low
                               : (mid <= kFast2MidMaxCtas ? kDense2Mid
                                  : ((mid <= kFast2MidYMaxCtas || M <= kFast2FewRows) ? kDense2MidY : kDense2Big)))));
            }
        }
    }
    // 1..16 rows (decode rounds): the tile of 32 x 64, and the tile of 64 x 64 with plain loads for the unembedding.
    CHECK(dense_shape2_id(1, 24, 2304) == kDense2Low && dense_shape2_id(1, 3072, 2304) == kDense2Low && dense_shape2_id(16, 2304, 3072) == kDense2Low);
    CHECK(dense_shape2_id(1, 201024, 2304) == kDense2MidY && dense_shape2_id(16, 201024, 2304) == kDense2MidY && dense_shape2_id(17, 201024, 2304) == kDense2Big);
    CHECK(dense_shape2_id(1, 2304, 64) == kDense2MidY && dense_shape2_id(16, 2304, 64) == kDense2MidY && kFast2FewRows == 16);
    // Production shapes (chunk rows x columns x inputs): the shape that was the fastest in the measurements.
    CHECK(dense_shape2_id(256, 128, 2304) == kDense2Low && dense_shape2_id(256, 1024, 2304) == kDense2Low && dense_shape2_id(256, 2304, 3072) == kDense2Mid);
    CHECK(dense_shape2_id(256, 3072, 2304) == kDense2MidY && dense_shape2_id(2048, 384, 2304) == kDense2MidY && dense_shape2_id(2048, 1024, 2304) == kDense2MidY);
    CHECK(dense_shape2_id(2048, 24, 2304) == kDense2Low && dense_shape2_id(2048, 2304, 3072) == kDense2Big && dense_shape2_id(2048, 3072, 2304) == kDense2Big);
    CHECK(dense_shape2_id(8192, 24, 2304) == kDense2Mid && dense_shape2_id(8192, 384, 2304) == kDense2MidY && dense_shape2_id(8192, 1024, 2304) == kDense2Big);
    CHECK(dense_shape2_id(8192, 3072, 2304) == kDense2Big && dense_shape2_id(256, 201024, 2304) == kDense2Big);
    CHECK(dense_shape2_id(256, 2304, 64) == kDense2MidY && dense_shape2_id(8192, 2304, 64) == kDense2MidY && dense_shape2_id(64, 64, 64) == kDense2MidY);
    CHECK(kDense2[kDense2MidY].rows == 64 && kFast2OneStepK == 64);
    // Experts: the mean number of rows for each expert and the format give the variant.
    for (int v : {kExpert2SmallNv, kExpert2SmallMx, kExpert2MidMx, kExpert2Large}) CHECK(v >= 0 && v < kExpert2Count);
    CHECK(kExpert2[kExpert2SmallNv].rows == 64 && kExpert2[kExpert2SmallMx].rows == 64 && kExpert2[kExpert2MidMx].rows == 128 && kExpert2[kExpert2Large].rows == 128);
    CHECK(kExpert2SmallMeanRows < kExpert2MidMeanRows);
    for (bool mx8 : {false, true}) {
        const int small = mx8 ? kExpert2SmallMx : kExpert2SmallNv;
        CHECK(expert_shape2_id(128, 60, mx8) == small && expert_shape2_id(2048, 128, mx8) == small && expert_shape2_id(8192, 128, mx8) == small);
        CHECK(expert_shape2_id(16383, 128, mx8) == small && expert_shape2_id(127, 1, mx8) == small);
        CHECK(expert_shape2_id(65536, 128, mx8) == kExpert2Large && expert_shape2_id(32768, 128, mx8) == kExpert2Large);
        CHECK(expert_shape2_id(256, 1, mx8) == kExpert2Large && expert_shape2_id(0, 0, mx8) == kExpert2Large);
    }
    CHECK(expert_shape2_id(16384, 128, true) == kExpert2MidMx && expert_shape2_id(32767, 128, true) == kExpert2MidMx && expert_shape2_id(128, 1, true) == kExpert2MidMx);
    CHECK(expert_shape2_id(16384, 128, false) == kExpert2Large && expert_shape2_id(128, 1, false) == kExpert2Large);
}

static void test_counters() {
    FastCounters c;
    CHECK(c.fast_launches() == 0 && c.fallbacks() == 0);
    c.calls[kFastDense] = 3;
    c.launches[kFastDense][kShapeSquare] = 3;
    c.launches[kFastExpertNvfp4][kShapeWide] = 2;
    c.launches[kFastExpertNvfp4][kShapeSquare] = 1;
    c.fallback[kFastExpertMxfp8][kFallbackSwitch] = 4;
    c.fallback[kFastDense][kFallbackAlign] = 1;
    CHECK(c.fast_launches() == 6 && c.fallbacks() == 5);
    FastSwitches sw;
    sw.on[kFastExpertMxfp8] = false;
    const std::string j = fast_counters_json(sw, c);
    CHECK(j.find('\n') == std::string::npos && j.front() == '{' && j.back() == '}');
    CHECK(j.find("\"MX_REF\": 0") != std::string::npos);
    CHECK(j.find("\"MX_FAST_IMPL\": " + std::to_string(kFastImplDefault)) != std::string::npos);
    CHECK(j.find("\"DENSE\": {\"on\": 1, \"calls\": 3, \"launches_wide\": 0, \"launches_square\": 3, \"launches_wide2\": 0, "
                 "\"launches_mid2\": 0, \"launches_big2\": 0, \"v2_to_v1\": 0, \"fallback_switch\": 0, "
                 "\"fallback_shape\": 0, \"fallback_align\": 1}") != std::string::npos);
    CHECK(j.find("\"EXPERT_NVFP4\": {\"on\": 1, \"calls\": 0, \"launches_wide\": 2, \"launches_square\": 1") != std::string::npos);
    CHECK(j.find("\"EXPERT_MXFP8\": {\"on\": 0, \"calls\": 0, \"launches_wide\": 0, \"launches_square\": 0, \"launches_wide2\": 0, "
                 "\"launches_mid2\": 0, \"launches_big2\": 0, \"v2_to_v1\": 0, \"fallback_switch\": 4") != std::string::npos);
    sw.ref = true;
    CHECK(fast_counters_json(sw, c).find("\"MX_REF\": 1") != std::string::npos);
    // Version 2 counters: in the sum of the fast launches and in the JSON line.
    c.launches2[kFastDense][kS2Wide] = 5;
    c.launches2[kFastDense][kS2Mid] = 6;
    c.launches2[kFastExpertMxfp8][kS2Big] = 7;
    c.v2_to_v1[kFastExpertNvfp4] = 2;
    CHECK(c.fast_launches() == 6 + 18);
    sw.impl = 2;
    const std::string j2 = fast_counters_json(sw, c);
    CHECK(j2.find("\"MX_FAST_IMPL\": 2") != std::string::npos);
    CHECK(j2.find("\"launches_wide2\": 5, \"launches_mid2\": 6, \"launches_big2\": 0, \"v2_to_v1\": 0") != std::string::npos);
    CHECK(j2.find("\"launches_wide2\": 0, \"launches_mid2\": 0, \"launches_big2\": 0, \"v2_to_v1\": 2") != std::string::npos);
    CHECK(j2.find("\"launches_wide2\": 0, \"launches_mid2\": 0, \"launches_big2\": 7, \"v2_to_v1\": 0") != std::string::npos);
    c.clear();
    CHECK(c.fast_launches() == 0 && c.fallbacks() == 0 && c.calls[kFastDense] == 0 && c.v2_to_v1[kFastExpertNvfp4] == 0);
}

static void test_floor() {
    // Expert GEMMs of one token and one layer application: 8 rows.
    CHECK(gemm_flops(8, 2304, 2304) == 84934656.0);
    CHECK(gemm_flops(8, 2304, 1152) == 42467328.0);
    // Stored bytes of one expert (docs/MODEL_FACTS.md: 4,478,984 and 8,211,456 with the 8 bytes of amax per expert).
    CHECK(weight_bytes_nvfp4(2304, 2304) == 2985984 && weight_bytes_nvfp4(2304, 1152) == 1492992);
    CHECK(weight_bytes_nvfp4(2304, 2304) + weight_bytes_nvfp4(2304, 1152) + 8 == 4478984);
    CHECK(weight_bytes_mxfp8(2304, 2304) + weight_bytes_mxfp8(2304, 1152) == 8211456);
    CHECK(weight_bytes_bf16(3072, 2304) == 14155776);
    const GemmFloor f = gemm_floor(467.6e12, 1536.0e9 * 2);   // 1 s of compute, 2 s of bytes
    CHECK(std::fabs(f.compute_ms - 1000.0) < 1e-6 && std::fabs(f.bytes_ms - 2000.0) < 1e-6 && f.floor_ms == f.bytes_ms);
    const GemmFloor g = gemm_floor(467.6e12 * 3, 1536.0e9);
    CHECK(g.floor_ms == g.compute_ms && std::fabs(g.floor_ms - 3000.0) < 1e-6);
}

int main(int, char**) {
    test_switches();
    test_shapes_and_conditions();
    test_tiles();
    test_row_tiles();
    test_counters();
    test_floor();
    return test_result("test_fast_plan");
}
