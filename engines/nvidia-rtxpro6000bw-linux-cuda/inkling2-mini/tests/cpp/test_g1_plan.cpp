// Host test of the rules of node G1 (src/engine/g1_plan.hpp): the kernel choice of a round call, the size of the
// fixed tile list, the reasons to keep the present path, the host model of the plan, and the counter line.
#include <cstring>
#include <string>
#include <vector>

#include "engine/g1_plan.hpp"
#include "mini_test.hpp"

using namespace mx;

namespace {

// Values that the compiler does not know (the functions are constexpr: a call with constants does not run).
G1Choice choice(const FastSwitches& sw, bool mxfp8, int64_t rows, int64_t K) {
    volatile int64_t v[2] = {rows, K};
    volatile bool m = mxfp8;
    return g1_choice(sw, m, v[0], v[1]);
}
int skip(const FastSwitches& sw, G1RoundFacts f) {
    volatile int64_t rows = f.flat_rows;
    f.flat_rows = rows;
    return g1_round_skip(sw, f);
}

void choice_cases() {
    const FastSwitches sw;
    // NVFP4, gate/up (K = 2,304: a weight row is a multiple of 128 stored bytes): the kernel with line loads.
    G1Choice c = choice(sw, false, 1024, 2304);
    CHECK(c.kernel == kG1Nvl && c.variant == kNvlDefault && c.tile_rows == 16 && c.cols == nvl_cols(kNvl[kNvlDefault]));
    // NVFP4, down (K = 1,152): the 16-row kernel of the rule.
    c = choice(sw, false, 1024, 1152);
    CHECK(c.kernel == kG1Nv16 && c.variant == kNv16Rule && c.tile_rows == 16 && c.cols == nv16_cols(kNv16[kNv16Rule]));
    CHECK(choice(sw, false, 8, 2304).kernel == kG1Nvl && choice(sw, false, 4096, 1152).kernel == kG1Nv16);
    // These are the kernels that the present rule gives when few experts have more than 16 rows.
    CHECK(nv16_rule_id(128, 128, 1152, sw.nv16_tiles_pct) == c.variant && nvl_rule_id(sw.nvl, 2304, 128, 128, sw.nvl_tiles_pct) == kNvlDefault);
    CHECK(nvl_rule_id(sw.nvl, 1152, 128, 128, sw.nvl_tiles_pct) == -1);
    // MXFP8: by the flat rows of the round.
    c = choice(sw, true, kG1TinyMxMaxRows, 2304);
    CHECK(c.kernel == kG1Gemm2 && c.variant == kExpert2TinyMx && c.tile_rows == 16 && c.cols == 64);
    c = choice(sw, true, kG1TinyMxMaxRows + 8, 1152);
    CHECK(c.kernel == kG1Gemm2 && c.variant == kExpert2SmallMx && c.tile_rows == 64 && c.cols == 64);
    CHECK(choice(sw, true, 128, 1152).variant == kExpert2TinyMx && choice(sw, true, 1024, 2304).variant == kExpert2SmallMx);
    // No kernel: version 1 of the fast kernels, no rows, a K that the K step does not divide, the 16-row kernel off.
    FastSwitches v1;
    v1.impl = 1;
    CHECK(choice(v1, false, 1024, 2304).kernel == -1 && choice(v1, true, 1024, 2304).kernel == -1);
    CHECK(choice(sw, false, 0, 2304).kernel == -1 && choice(sw, true, 0, 2304).kernel == -1);
    CHECK(choice(sw, true, 1024, 2304 + 64).kernel == -1 && choice(sw, true, 128, 64).kernel == -1);
    CHECK(choice(sw, false, 1024, 1152 + 64).kernel == -1);
    FastSwitches no16;
    no16.nv16 = false;
    CHECK(choice(no16, false, 1024, 2304).kernel == -1 && choice(no16, true, 1024, 2304).kernel == kG1Gemm2);
    // MX_FAST_NVL=-1: the 16-row kernel for gate/up too.
    FastSwitches nonvl;
    nonvl.nvl = -1;
    c = choice(nonvl, false, 1024, 2304);
    CHECK(c.kernel == kG1Nv16 && c.variant == kNv16Rule && c.tile_rows == 16);
    FastSwitches nvl4;
    nvl4.nvl = 4;
    c = choice(nvl4, false, 1024, 2304);
    CHECK(c.kernel == kG1Nvl && c.variant == 4 && c.cols == nvl_cols(kNvl[4]));

    volatile int name[5] = {kG1Nvl, kG1Nv16, kG1Gemm2, -1, kG1KernelCount};
    CHECK(std::string(g1_kernel_name(name[0])) == "nvl" && std::string(g1_kernel_name(name[1])) == "nv16" && std::string(g1_kernel_name(name[2])) == "gemm2");
    CHECK(std::string(g1_kernel_name(name[3])) == "?" && std::string(g1_kernel_name(name[4])) == "?");
    volatile int sn[3] = {-1, kG1SkipCount, kG1SkipLaunch};
    CHECK(std::string(g1_skip_name(sn[0])) == "?" && std::string(g1_skip_name(sn[1])) == "?" && std::string(g1_skip_name(sn[2])) == "launch");
    CHECK(std::string(g1_skip_name(kG1SkipSwitch)) == "switch" && std::string(g1_skip_name(kG1SkipAlign)) == "align");

    // The fixed tile list: the largest number of tiles of make_row_tiles.
    volatile int64_t r[3] = {1024, 128, 16};
    CHECK(g1_tile_cap(r[0], r[1], r[2]) == 192 && g1_tile_cap(r[1], r[1], r[2]) == 136 && g1_tile_cap(r[0], r[1], 64) == 144 && g1_tile_cap(8, r[1], r[2]) == 8);
    CHECK(kG1PadTile.rows == 0 && kG1PadTile.slot == 0 && kG1PadTile.row0 == 0);
}

void skip_cases() {
    const FastSwitches sw;
    G1RoundFacts ok;
    ok.on = true;
    ok.fast_expert_on = true;
    ok.buffers = true;
    ok.align = true;
    ok.flat_rows = 1024;
    ok.max_flat_rows = 1024;
    ok.experts = 128;
    ok.k_gate_up = 2304;
    ok.k_down = 1152;
    CHECK(skip(sw, ok) == -1);
    G1RoundFacts f = ok;
    f.flat_rows = 8;
    CHECK(skip(sw, f) == -1);
    f = ok;
    f.on = false;
    f.broken = true;
    f.fast_expert_on = false;
    CHECK(skip(sw, f) == kG1SkipSwitch);   // the switch is the first reason
    f.on = true;
    CHECK(skip(sw, f) == kG1SkipLaunch);
    f.broken = false;
    f.forced = true;
    CHECK(skip(sw, f) == kG1SkipFast);
    f.fast_expert_on = true;
    f.buffers = false;
    CHECK(skip(sw, f) == kG1SkipForced);
    f.forced = false;
    CHECK(skip(sw, f) == kG1SkipShape);
    for (int which = 0; which < 5; ++which) {
        f = ok;
        if (which == 0) f.flat_rows = 1032;   // above the buffers of the engine
        if (which == 1) f.flat_rows = 0;
        if (which == 2) f.experts = 129;
        if (which == 3) f.experts = 0;
        if (which == 4) {
            f.flat_rows = kG1MaxFlatRows + 8;   // above the plan kernel
            f.max_flat_rows = 100000;
        }
        CHECK(skip(sw, f) == kG1SkipShape);
    }
    f = ok;
    f.flat_rows = f.max_flat_rows = kG1MaxFlatRows;
    CHECK(skip(sw, f) == -1);
    // No kernel for one of the two GEMMs of a format.
    f = ok;
    f.k_down = 1152 + 64;
    f.align = false;
    CHECK(skip(sw, f) == kG1SkipRule);
    f.any_nvfp4 = false;
    CHECK(skip(sw, f) == kG1SkipRule);   // MXFP8 has no kernel for this K too
    f.any_mxfp8 = false;
    CHECK(skip(sw, f) == kG1SkipAlign);  // no layer needs a kernel: the next reason
    f = ok;
    FastSwitches v1;
    v1.impl = 1;
    CHECK(skip(v1, f) == kG1SkipRule);
    FastSwitches no16;
    no16.nv16 = false;
    CHECK(skip(no16, f) == kG1SkipRule);
    f.any_nvfp4 = false;
    CHECK(skip(no16, f) == -1);
    f = ok;
    f.align = false;
    CHECK(skip(sw, f) == kG1SkipAlign);
}

void host_plan_cases() {
    const std::vector<int32_t> ids = {2, 0, 2, 1, 2, 2, 2, 0};
    const float scale[4] = {0.5f, 0.25f, 2.0f, 4.0f};
    ExpertRows rows;
    std::vector<GemmTile> tiles;
    CHECK(g1_plan_host(ids.data(), 2, 4, 4, 2, scale, rows, tiles) == 5);
    CHECK(tiles.size() == 8);   // min(8 rows, 4 experts) + 8 / 2
    CHECK((rows.offs == std::vector<int32_t>{0, 2, 3, 8, 8}));
    CHECK((rows.rowflat == std::vector<int32_t>{1, 7, 3, 0, 2, 4, 5, 6}) && (rows.rowtok == std::vector<int32_t>{0, 1, 0, 0, 0, 1, 1, 1}));
    CHECK(tiles[0].slot == 0 && tiles[0].row0 == 0 && tiles[0].rows == 2 && tiles[0].scale == 0.5f);
    CHECK(tiles[1].slot == 1 && tiles[1].row0 == 2 && tiles[1].rows == 1 && tiles[1].scale == 0.25f);
    CHECK(tiles[2].slot == 2 && tiles[2].row0 == 3 && tiles[2].rows == 2 && tiles[4].row0 == 7 && tiles[4].rows == 1 && tiles[4].scale == 2.0f);
    for (int i = 5; i < 8; ++i) CHECK(std::memcmp(&tiles[static_cast<size_t>(i)], &kG1PadTile, sizeof(GemmTile)) == 0);
    CHECK(g1_plan_host(ids.data(), 2, 4, 4, 16, nullptr, rows, tiles) == 3 && tiles.size() == 4 && tiles[2].scale == 1.0f && tiles[3].rows == 0);
    const std::vector<int32_t> bad = {0, 4};
    CHECK_THROWS(g1_plan_host(bad.data(), 1, 2, 4, 16, nullptr, rows, tiles));
}

void counter_cases() {
    G1Counters c;
    c.rounds = 7;
    c.rounds_host = 3;
    c.graph_rounds = 5;
    c.plans = 336;
    c.calls[0] = 600;
    c.calls[1] = 72;
    c.launches[kG1Nvl] = 300;
    c.launches[kG1Nv16] = 300;
    c.launches[kG1Gemm2] = 72;
    for (int i = 0; i < kG1StatCount; ++i) c.dev[i] = static_cast<uint64_t>(1000 + i);
    for (int s = 0; s < kG1SkipCount; ++s) c.skip[s] = static_cast<uint64_t>(s + 1);
    CHECK(g1_counters_json(true, c) ==
          "{\"mx_g1_stats\": 1, \"MX_G1\": 1, \"rounds\": 7, \"rounds_host\": 3, \"graph_rounds\": 5, \"plans\": 336, \"calls_nvfp4\": 600, "
          "\"calls_mxfp8\": 72, \"launches_nvl\": 300, \"launches_nv16\": 300, \"launches_gemm2\": 72, \"dev_plans\": 1000, \"dev_experts_used\": 1001, "
          "\"dev_tiles\": 1002, \"dev_bad_ids\": 1003, \"dev_tile_overflow\": 1004, \"skip_switch\": 1, \"skip_fast\": 2, \"skip_forced\": 3, "
          "\"skip_rule\": 4, \"skip_shape\": 5, \"skip_align\": 6, \"skip_launch\": 7}");
    CHECK(g1_counters_json(false, G1Counters{}).find("\"MX_G1\": 0, \"rounds\": 0,") != std::string::npos);
}

}  // namespace

int main(int, char**) {
    choice_cases();
    skip_cases();
    host_plan_cases();
    counter_cases();
    return test_result("test_g1_plan");
}
