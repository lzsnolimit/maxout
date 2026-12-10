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
    CHECK(std::strcmp(fast_fallback_name(kFallbackWdef), "wdef") == 0 && kFallbackCount == 4);
    // The 16-row NVFP4 kernel: switch, variants, tile count, rule.
    {
        auto get = [](const char* n) -> const char* { return std::strcmp(n, "MX_FAST_NV16") == 0 ? "0" : nullptr; };
        CHECK(!read_fast_switches(get).nv16);
        CHECK(read_fast_switches([](const char*) -> const char* { return nullptr; }).nv16);
        bool threw = false;
        try {
            read_fast_switches([](const char* n) -> const char* { return std::strcmp(n, "MX_FAST_NV16") == 0 ? "2" : nullptr; });
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
        for (int v = 0; v < kNv16Count; ++v)
            CHECK(kNv16[v].warps >= 1 && kNv16[v].ct >= 1 && (kNv16[v].kc == 64 || kNv16[v].kc == 128) && nv16_cols(kNv16[v]) == 8 * kNv16[v].ct * kNv16[v].warps);
        CHECK(kNv16Rule >= 0 && kNv16Rule < kNv16Count && nv16_cols(kNv16[0]) == 128 && nv16_cols(kNv16[kNv16Rule]) == 128 && (kNv16[kNv16Rule].opt & 4) != 0);
        const std::vector<int32_t> offs = {0, 0, 1, 17, 49, 49, 65};   // rows per expert: 0, 1, 16, 32, 0, 16
        CHECK(count_row_tiles(offs, 16) == 5 && count_row_tiles(offs, 64) == 4 && count_row_tiles({0}, 16) == 0 && count_row_tiles({}, 16) == 0);
        const int kc = kNv16[kNv16Rule].kc;
        CHECK(nv16_rule_id(55, 55, 2304) == (2304 % kc == 0 ? kNv16Rule : -1) && nv16_rule_id(55, 55, 1152) == (1152 % kc == 0 ? kNv16Rule : -1));
        CHECK(nv16_rule_id(0, 0, 2304) == -1 && nv16_rule_id(1, 0, 2304) == -1 && nv16_rule_id(1000, 55, 2304) == -1);
        CHECK(nv16_rule_id(55, 55, kc + 16) == -1);
        // Rule with the 16-row tiles: MXFP8 with few experts above 16 rows; else expert_shape2_id.
        const int64_t tiny = 100 * kExpert2TinyTilesNum / kExpert2TinyTilesDen;
        CHECK(expert_shape2_rule(128, 100, tiny, true) == kExpert2TinyMx && expert_shape2_rule(128, 100, tiny + 1, true) == expert_shape2_id(128, 100, true));
        CHECK(expert_shape2_rule(128, 100, 100, false) == expert_shape2_id(128, 100, false) && expert_shape2_rule(0, 0, 0, true) == expert_shape2_id(0, 0, true));
        CHECK(expert_shape2_rule(65536, 128, 4096, true) == kExpert2Large && expert_shape2_rule(65536, 128, 4096, false) == kExpert2Large);
        CHECK(kExpert2TinyMx >= 0 && kExpert2TinyMx < kExpert2Count && kExpert2[kExpert2TinyMx].rows == 16);
        const int64_t edge = kNv16TilesPctDefault;   // 16-row tiles of 100 experts at the limit
        CHECK(nv16_rule_id(edge, 100, kc) == kNv16Rule && nv16_rule_id(edge + 1, 100, kc) == -1);
        CHECK(nv16_rule_id(300, 100, kc, 300) == kNv16Rule && nv16_rule_id(301, 100, kc, 300) == -1 && nv16_rule_id(101, 100, kc, 100) == -1);
        // The limit from the environment.
        CHECK(read_fast_switches([](const char*) -> const char* { return nullptr; }).nv16_tiles_pct == kNv16TilesPctDefault);
        CHECK(read_fast_switches([](const char* n) -> const char* { return std::strcmp(n, "MX_FAST_NV16_TILES") == 0 ? "250" : nullptr; }).nv16_tiles_pct == 250);
        CHECK(read_fast_switches([](const char* n) -> const char* { return std::strcmp(n, "MX_FAST_NV16_TILES") == 0 ? "" : nullptr; }).nv16_tiles_pct == kNv16TilesPctDefault);
        for (const char* bad : {"99", "100001", "12x", "abc"}) {
            bool t2 = false;
            try {
                read_fast_switches([bad](const char* n) -> const char* { return std::strcmp(n, "MX_FAST_NV16_TILES") == 0 ? bad : nullptr; });
            } catch (const std::invalid_argument&) {
                t2 = true;
            }
            CHECK(t2);
        }
    }
    // The per-expert NVFP4 tables: each version 2 expert variant has one (single values or byte pairs).
    CHECK(!expert2_scaled_ok(-1) && !expert2_scaled_ok(kExpert2Count));
    for (int v = 0; v < kExpert2Count; ++v) CHECK(expert2_scaled_ok(v));
    CHECK(expert2_uses_pairs(0) && expert2_uses_pairs(29) && expert2_uses_pairs(34) && !expert2_uses_pairs(13) && !expert2_uses_pairs(24) &&
          !expert2_uses_pairs(35) && !expert2_uses_pairs(28));
    for (int v = 0; v < kNv16Count; ++v) CHECK(kNv16[v].opt >= 0 && kNv16[v].opt < 8);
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
                 "\"fallback_shape\": 0, \"fallback_align\": 1, \"fallback_wdef\": 0}") != std::string::npos);
    CHECK(j.find("\"nv_scaled_tables\": 0, \"nv_pair_table_bytes\": 0, \"nv16_calls\": 0, \"MX_FAST_NV16\": 1, \"MX_FAST_NV16_TILES\": " + std::to_string(kNv16TilesPctDefault)) != std::string::npos);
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
    c.fallback[kFastExpertNvfp4][kFallbackWdef] = 9;
    c.scaled_tables = 40;
    c.pair_table_bytes = 1024;
    c.nv16_calls = 7;
    sw.nv16 = false;
    CHECK(c.fast_launches() == 6 + 18 && c.fallbacks() == 5 + 9);
    sw.impl = 2;
    const std::string j2 = fast_counters_json(sw, c);
    CHECK(j2.find("\"MX_FAST_IMPL\": 2, \"nv_scaled_tables\": 40, \"nv_pair_table_bytes\": 1024, \"nv16_calls\": 7, \"MX_FAST_NV16\": 0") != std::string::npos);
    CHECK(j2.find("\"v2_to_v1\": 2, \"fallback_switch\": 0, \"fallback_shape\": 0, \"fallback_align\": 0, \"fallback_wdef\": 9}") != std::string::npos);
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

// Node N5: the map of MX_FAST_NVR, the rule of the kernel with row tiles of 16 RT rows, the rule of the dense
// kernel with copy warps, the variant tables, the name of the kernel that ran, the new counters.
static void test_n5() {
    // The map: "0" = off; "variant:mean,..." with ascending means, up to kNvrMapMax entries.
    FastSwitches s = switches_of({{"MX_FAST_NVR", "0"}});
    CHECK(s.nvr_n == 0 && fast_nvr_map_text(s) == "0" && fast_nvr_map_ok(s));
    CHECK(nvr_rule_id(s, 4096, 128, 2304) == -1);
    s = switches_of({{"MX_FAST_NVR", "4:40,5:96"}});
    CHECK(s.nvr_n == 2 && s.nvr_variant[0] == 4 && s.nvr_mean[0] == 40 && s.nvr_variant[1] == 5 && s.nvr_mean[1] == 96);
    CHECK(fast_nvr_map_text(s) == "4:40,5:96" && fast_nvr_map_ok(s));
    // Mean rows of the experts with rows: up to 40 -> variant 4, up to 96 -> variant 5, above -> -1.
    CHECK(nvr_rule_id(s, 40 * 128, 128, 2304) == 4 && nvr_rule_id(s, 40 * 128 + 1, 128, 2304) == 5);
    CHECK(nvr_rule_id(s, 96 * 128, 128, 2304) == 5 && nvr_rule_id(s, 96 * 128 + 1, 128, 2304) == -1);
    CHECK(nvr_rule_id(s, 1, 1, 2304) == 4 && nvr_rule_id(s, 100, 2, 1152) == 5);
    CHECK(nvr_rule_id(s, 0, 0, 2304) == -1 && nvr_rule_id(s, 10, 0, 2304) == -1);   // no expert with rows
    CHECK(nvr_rule_id(s, 100, 10, kNvr[4].kc + 16) == -1);                          // K is not a multiple of the K step
    s = switches_of({{"MX_FAST_NVR", "17:64"}});                                    // a variant with a K step of 64
    CHECK(kNvr[17].kc == 64 && nvr_rule_id(s, 640, 10, 192) == 17 && nvr_rule_id(s, 640, 10, 96) == -1);
    s = switches_of({{"MX_FAST_NVR", "1:10,2:20,3:30,4:40"}});
    CHECK(s.nvr_n == kNvrMapMax && fast_nvr_map_text(s) == "1:10,2:20,3:30,4:40");
    s = switches_of({{"MX_FAST_NVR", ""}});   // empty: the default
    FastSwitches d;
    parse_nvr_map(kNvrMapDefault, d);
    CHECK(fast_nvr_map_text(s) == fast_nvr_map_text(d) && fast_nvr_map_text(switches_of({})) == fast_nvr_map_text(d) && fast_nvr_map_ok(d));
    // The default map (part 3 of the idea log): r2w8c2ps up to a mean of 40 rows for each expert, r4w8c2k64ps above.
    CHECK(fast_nvr_map_text(d) == "37:40,36:1000000" && std::strcmp(kNvr[37].name, "r2w8c2ps") == 0 && std::strcmp(kNvr[36].name, "r4w8c2k64ps") == 0);
    CHECK(nvr_rule_id(d, 32 * 128, 128, 2304) == 37 && nvr_rule_id(d, 40 * 128 + 1, 128, 2304) == 36 && nvr_rule_id(d, 65536, 128, 1152) == 36);
    CHECK(nvr_rule_id(d, 4096, 128, 2304 + 64) == -1 && nvr_rule_id(d, 128 * 128, 128, 2304 + 64) == 36);   // K step 128 or 64 of the variant
    for (const char* bad : {"1", "x", "4:", ":40", "4:40,", "4:40;5:96", "4:0", "-1:40", "4:40,5:40", "4:96,5:40", "1:1,2:2,3:3,4:4,5:5", "4:40 ", "256:40",
                            "4:1000001"}) {
        CHECK_THROWS(switches_of({{"MX_FAST_NVR", bad}}));
    }
    s = switches_of({{"MX_FAST_NVR", "200:40"}});   // the text is good; the launch code refuses the variant
    CHECK(!fast_nvr_map_ok(s) && nvr_rule_id(s, 10, 1, 2304) == -1);
    // Variant tables.
    CHECK(kNvrCount == 47 && kDenseCwCount == 6);
    for (int v = 0; v < kNvrCount; ++v) {
        CHECK(nvr_rows(kNvr[v]) == 16 * kNvr[v].rt && nvr_cols(kNvr[v]) == 8 * kNvr[v].ct * kNvr[v].warps);
        CHECK(kNvr[v].rt >= 1 && kNvr[v].rt <= 8 && (kNvr[v].kc == 64 || kNvr[v].kc == 128) && nvr_rows(kNvr[v]) >= kExpert2MinTileRows);
        for (int u = 0; u < v; ++u) CHECK(std::strcmp(kNvr[u].name, kNvr[v].name) != 0);
    }
    CHECK(nvr_has_abl(0) && nvr_has_abl(5) && nvr_has_abl(28) && nvr_has_abl(8) && nvr_has_abl(38) && !nvr_has_abl(4));
    CHECK(kNvr[38].opt == 64 && kNvr[36].opt == 5 && kNvr[39].opt == 69 && kNvr[43].rt == 1 && kNvr[43].opt == 65);
    CHECK(kNvr[27].opt == 8 && kNvr[27].kc == 64 && kNvr[27].rt == 4 && kNvr[24].opt == 16 && kNvr[25].opt == 32 && kNvr[33].opt == 9);
    CHECK(nvr_rows(kNvr[5]) == 64 && nvr_cols(kNvr[5]) == 128 && nvr_rows(kNvr[7]) == 128 && nvr_cols(kNvr[7]) == 64);
    for (int v = 0; v < kDenseCwCount; ++v) {
        CHECK(cw_rows(kDenseCw[v]) == 16 * kDenseCw[v].rt * kDenseCw[v].wr && cw_cols(kDenseCw[v]) == 8 * kDenseCw[v].ct * kDenseCw[v].wc);
        CHECK(kDenseCw[v].cw >= 1 && kDenseCw[v].st >= 2 && kDenseCw[v].ct % 2 == 0);
    }
    CHECK(cw_rows(kDenseCw[0]) == 128 && cw_cols(kDenseCw[0]) == 96 && cw_cols(kDenseCw[1]) == 128 && cw_has_abl(0) && !cw_has_abl(2));
    // MX_FAST_CW and the dense rule: the copy-warp variant runs only the calls of the big tile.
    CHECK(switches_of({}).cw == kDenseCwDefault && switches_of({{"MX_FAST_CW", "-1"}}).cw == -1 && switches_of({{"MX_FAST_CW", "1"}}).cw == 1);
    CHECK(switches_of({{"MX_FAST_CW", ""}}).cw == kDenseCwDefault);
    for (const char* bad : {"x", "-2", "64", "1x"}) CHECK_THROWS(switches_of({{"MX_FAST_CW", bad}}));
    CHECK(dense_shape2_id(8192, 3072, 2304) == kDense2Big && dense_cw_rule_id(1, 8192, 3072, 2304) == 1 && dense_cw_rule_id(0, 2048, 2304, 3072) == 0);
    CHECK(dense_cw_rule_id(-1, 8192, 3072, 2304) == -1 && dense_cw_rule_id(kDenseCwCount, 8192, 3072, 2304) == -1);
    CHECK(dense_shape2_id(16, 3072, 2304) != kDense2Big && dense_cw_rule_id(1, 16, 3072, 2304) == -1);      // a decode round
    CHECK(dense_shape2_id(8192, 2304, 64) != kDense2Big && dense_cw_rule_id(1, 8192, 2304, 64) == -1);      // one K step
    CHECK(dense_cw_rule_id(1, 8192, 3072, 2304 + 16) == -1);                                                // K step
    // The name of the kernel that ran (review R1, finding N8c).
    CHECK(std::strcmp(fast_shape_label(2, false, "big2h", "square"), "big2h") == 0);
    CHECK(std::strcmp(fast_shape_label(2, true, "mid2s16", "square"), "square") == 0);   // version 2 gave the call to version 1
    CHECK(std::strcmp(fast_shape_label(1, false, "big2h", "wide"), "wide") == 0);
    CHECK(std::strcmp(fast_shape_label(1, true, "big2h", "wide+square"), "wide+square") == 0);
    // Node N6: the variants of k_nvl, MX_FAST_NVL and the rule.
    CHECK(kNvlCount == 14 && kNvlKc == 128);
    for (int v = 0; v < kNvlCount; ++v) {
        CHECK(nvl_cols(kNvl[v]) == 8 * kNvl[v].ct * kNvl[v].warps && (kNvl[v].lb == 1 || kNvl[v].lb == 2) && kNvl[v].lf >= 0 && kNvl[v].lf <= 3);
        CHECK(kNvl[v].lf < 2 || kNvl[v].lb == 2);
        for (int u = 0; u < v; ++u) CHECK(std::strcmp(kNvl[u].name, kNvl[v].name) != 0);
    }
    CHECK(switches_of({}).nvl == kNvlDefault && switches_of({{"MX_FAST_NVL", "10"}}).nvl == 10 && switches_of({{"MX_FAST_NVL", "-1"}}).nvl == -1);
    CHECK(switches_of({{"MX_FAST_NVL", ""}}).nvl == kNvlDefault);
    for (const char* bad : {"x", "-2", "64", "1x"}) CHECK_THROWS(switches_of({{"MX_FAST_NVL", bad}}));
    CHECK(nvl_rule_id(-1, 2304) == -1 && nvl_rule_id(10, 2304) == 10 && nvl_rule_id(11, 256) == 11);
    CHECK(nvl_rule_id(11, 1152) == -1 && nvl_rule_id(11, 128) == -1);   // weight rows that are not a multiple of a line
    // The limit of the 16-row tiles (MX_FAST_NVL_TILES, default 125 percent of the experts with rows).
    CHECK(kNvlTilesPctDefault == 250 && switches_of({}).nvl_tiles_pct == 250 && switches_of({{"MX_FAST_NVL_TILES", "125"}}).nvl_tiles_pct == 125);
    CHECK(switches_of({{"MX_FAST_NVL_TILES", ""}}).nvl_tiles_pct == 250);
    for (const char* bad : {"x", "99", "100001", "1x"}) CHECK_THROWS(switches_of({{"MX_FAST_NVL_TILES", bad}}));
    CHECK(nvl_rule_id(11, 2304, 100, 80, 125) == 11 && nvl_rule_id(11, 2304, 101, 80, 125) == -1 && nvl_rule_id(11, 2304, 200, 80) == 11 && nvl_rule_id(11, 2304, 201, 80) == -1);
    CHECK(nvl_rule_id(11, 2304, 10, 0) == -1 && nvl_rule_id(11, 2304, 0, 0) == -1);   // no expert with rows
    CHECK(nvl_rule_id(10, 2304 + 64) == -1 && nvl_rule_id(kNvlCount, 2304) == -1);   // K step; no such variant
    CHECK(nvl_has_abl(0) && nvl_has_abl(10) && !nvl_has_abl(1) && std::strcmp(kNvl[10].name, "x2w8c2") == 0 && kNvl[10].lf == 3);
    // Counters and the JSON line.
    FastCounters c;
    c.nvl_calls = 7;
    c.nvr_calls = 3;
    c.cw_calls = 5;
    s = switches_of({{"MX_FAST_NVR", "4:40,5:96"}, {"MX_FAST_CW", "1"}, {"MX_FAST_NVL", "10"}});
    const std::string j = fast_counters_json(s, c);
    CHECK(j.find("\"MX_FAST_CW\": 1, \"nvl_calls\": 7, \"MX_FAST_NVL\": 10") != std::string::npos);
    CHECK(j.find("\"nvr_calls\": 3, \"cw_calls\": 5, \"MX_FAST_NVR\": \"4:40,5:96\", \"MX_FAST_CW\": 1") != std::string::npos);
    CHECK(j.front() == '{' && j.back() == '}' && j.find('\n') == std::string::npos);
    c.clear();
    CHECK(c.nvr_calls == 0 && c.cw_calls == 0 && c.nvl_calls == 0);
}

int main(int, char**) {
    test_n5();
    test_switches();
    test_shapes_and_conditions();
    test_tiles();
    test_row_tiles();
    test_counters();
    test_floor();
    return test_result("test_fast_plan");
}
