// Host test of node G1 with the CUDA emulation (tests/cpp/cuda_emu.hpp).
// 1. The plan kernel k_g1_plan (kernels/g1_route.cuh) against the host functions of the present path
//    (mx::sort_rows_by_expert, mx::make_row_tiles; mx::g1_plan_host): each byte of the row maps, the offsets, the
//    two tile lists with the tiles that have no rows, and the device counters.
// 2. One grouped expert GEMM of a round on the path of node G1 (the row maps and the tile list of the plan kernel,
//    the kernel of mx::g1_choice, the fixed grid with tiles that have no rows) against the present path (the host
//    plan, the kernel that the present rule of FastPath::expert chooses from the routed rows, its grid) and against
//    the reference kernels (dequantise to a scratch, k_gemm_group).
// What this test can show: the plan is the plan of the host; a tile with no rows writes nothing; each output value
// gets the same operands in the same order of instruction groups in each kernel. What it cannot show: the bits of
// the real tensor-core instruction, the launch graph of a round, and the time. The card check is the tool
// mx_decode_pt --bench --spec --g1-aba (docs/idea-log-G1.md).
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "engine/g1_plan.hpp"
#include "mini_test.hpp"

// The two macros turn the one PTX statement of mxk::mma_bf16 into a call of the emulated instruction (as in
// tests/cpp/test_fast_kernels_emu.cpp). MX_EMU: the kernel headers use host functions for the other instructions.
#define MX_EMU 1
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_gemm_rows16.cuh"
#include "kernels/fast_gemm_rowsl.cuh"
#include "kernels/fast_gemm_rowsn.cuh"
#undef volatile
#undef asm
#include "kernels/g1_route.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x243F6A8885A308D3ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
uint16_t rnd_bf16() {
    const uint32_t r = rnd32();
    if (r % 37 == 0) return 0x0000u;
    if (r % 41 == 0) return 0x8000u;
    return f32_to_bf16((static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * 2.0f);
}
std::vector<int32_t> ids_with_counts(const std::vector<int>& counts) {
    std::vector<int32_t> ids;
    for (size_t e = 0; e < counts.size(); ++e)
        for (int i = 0; i < counts[e]; ++i) ids.push_back(static_cast<int32_t>(e));
    for (size_t i = ids.size(); i > 1; --i) std::swap(ids[i - 1], ids[rnd32() % i]);
    return ids;
}
bool same_tiles(const GemmTile* a, const GemmTile* b, size_t n) { return std::memcmp(a, b, n * sizeof(GemmTile)) == 0; }

// The outputs of one launch of the plan kernel, each with guard values after its last element.
struct Plan {
    std::vector<int32_t> rowtok, rowflat, src2dst, offs;
    std::vector<GemmTile> ta, tb;
    unsigned long long stat[kG1StatCount] = {};
    int cap = 0;
};
constexpr int32_t kGuard = 0x5a5a5a5a;
const GemmTile kGuardTile{-7, -7, -7, -7.0f};
Plan run_plan(const std::vector<int32_t>& ids, int topk, int experts, int tile_rows, const float* sa, const float* sb, bool two) {
    Plan p;
    const size_t R = ids.size();
    p.cap = static_cast<int>(g1_tile_cap(static_cast<int64_t>(R), experts, tile_rows));
    p.rowtok.assign(R + 3, kGuard);
    p.rowflat.assign(R + 3, kGuard);
    p.src2dst.assign(R + 3, kGuard);
    p.offs.assign(static_cast<size_t>(experts) + 4, kGuard);
    p.ta.assign(static_cast<size_t>(p.cap) + 3, kGuardTile);
    p.tb.assign(static_cast<size_t>(p.cap) + 3, kGuardTile);
    mxg::G1PlanArgs a;
    a.ids = ids.data();
    a.rowtok = p.rowtok.data();
    a.rowflat = p.rowflat.data();
    a.src2dst = p.src2dst.data();
    a.offs = p.offs.data();
    a.tiles_a = p.ta.data();
    a.scale_a = sa;
    a.tiles_b = two ? p.tb.data() : nullptr;
    a.scale_b = sb;
    a.stat = p.stat;
    a.rows = static_cast<int>(R);
    a.topk = topk;
    a.experts = experts;
    a.tile_rows = tile_rows;
    a.cap = p.cap;
    mx_emu::launch(dim3(1), kG1PlanThreads, [&] { mxg::k_g1_plan(a); });
    return p;
}

int g_plan_cases = 0;
// One id list: the kernel against the host plan, for the tile sizes of the engine and with one or two lists.
void plan_case(const std::vector<int32_t>& ids, int topk, int experts) {
    const int R = static_cast<int>(ids.size());
    CHECK(R % topk == 0 && R >= 1 && R <= kG1MaxFlatRows && experts <= kG1MaxExperts);
    std::vector<float> sa(static_cast<size_t>(experts)), sb(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) {
        sa[static_cast<size_t>(e)] = 0.001f * static_cast<float>(e + 3);
        sb[static_cast<size_t>(e)] = -0.25f * static_cast<float>(e + 1);
    }
    for (int tile_rows : {16, 64, 1, 5}) {
        for (int form = 0; form < 3; ++form) {   // 0: one list, scale 1; 1: one list with a scale; 2: two lists with their scales
            const bool two = form == 2;
            const float* pa = form == 0 ? nullptr : sa.data();
            const float* pb = form == 2 ? sb.data() : nullptr;
            const Plan p = run_plan(ids, topk, experts, tile_rows, pa, pb, two);
            ExpertRows hr;
            std::vector<GemmTile> ha, hb;
            const int real = g1_plan_host(ids.data(), R / topk, topk, experts, tile_rows, pa, hr, ha);
            ExpertRows hr2;
            g1_plan_host(ids.data(), R / topk, topk, experts, tile_rows, pb, hr2, hb);
            CHECK(static_cast<int>(ha.size()) == p.cap && real <= p.cap);
            CHECK(std::equal(hr.rowtok.begin(), hr.rowtok.end(), p.rowtok.begin()));
            CHECK(std::equal(hr.rowflat.begin(), hr.rowflat.end(), p.rowflat.begin()));
            CHECK(std::equal(hr.src2dst.begin(), hr.src2dst.end(), p.src2dst.begin()));
            CHECK(std::equal(hr.offs.begin(), hr.offs.end(), p.offs.begin()));
            CHECK(same_tiles(ha.data(), p.ta.data(), ha.size()));
            if (two) CHECK(same_tiles(hb.data(), p.tb.data(), hb.size()));
            // Nothing is written after the last element of an array, and the second list stays when it is not asked.
            for (int g = 0; g < 3; ++g) {
                CHECK(p.rowtok[static_cast<size_t>(R + g)] == kGuard && p.rowflat[static_cast<size_t>(R + g)] == kGuard && p.src2dst[static_cast<size_t>(R + g)] == kGuard);
                CHECK(p.offs[static_cast<size_t>(experts + 1 + g)] == kGuard);
                CHECK(same_tiles(&p.ta[static_cast<size_t>(p.cap + g)], &kGuardTile, 1) && same_tiles(&p.tb[static_cast<size_t>(p.cap + g)], &kGuardTile, 1));
            }
            if (!two) CHECK(same_tiles(&p.tb[0], &kGuardTile, 1));
            // The tiles after the last real one have no rows; the real ones have 1 .. tile_rows rows.
            for (int i = 0; i < p.cap; ++i) CHECK(i < real ? (p.ta[static_cast<size_t>(i)].rows >= 1 && p.ta[static_cast<size_t>(i)].rows <= tile_rows) : p.ta[static_cast<size_t>(i)].rows == 0);
            int used = 0;
            for (int e = 0; e < experts; ++e) used += hr.offs[static_cast<size_t>(e) + 1] > hr.offs[static_cast<size_t>(e)] ? 1 : 0;
            CHECK(p.stat[kG1StatPlans] == 1 && p.stat[kG1StatUsed] == static_cast<unsigned long long>(used) && p.stat[kG1StatTiles] == static_cast<unsigned long long>(real));
            CHECK(p.stat[kG1StatBadIds] == 0 && p.stat[kG1StatOverflow] == 0);
            ++g_plan_cases;
        }
    }
}

void plan_cases() {
    // The match of one byte in a word: each byte place, each value, neighbours that differ in one bit or by one.
    for (uint32_t e : {0u, 1u, 2u, 63u, 64u, 127u, 128u, 254u, 255u}) {
        for (int trial = 0; trial < 4000; ++trial) {
            uint32_t w = rnd32();
            if (trial % 3 == 0) w = (w & 0xffff00ffu) | (e << 8);
            if (trial % 5 == 0) w = (w & 0x00ffffffu) | ((e ^ 1u) << 24);
            if (trial % 7 == 0) w = (w & 0xffffff00u) | ((e + 1u) & 0xffu);
            if (trial % 11 == 0) w = e * 0x01010101u;
            uint32_t want = 0;
            for (int b = 0; b < 4; ++b) want |= ((w >> (8 * b)) & 0xffu) == e ? 0x80u << (8 * b) : 0u;
            CHECK(mxg::g1_match(w, e) == want);
        }
    }
    CHECK(mxg::g1_popc(0x80808080u) == 4 && mxg::g1_popc(0u) == 0 && mxg::g1_ctz(0x80u) == 7 && mxg::g1_ctz(0x80000000u) == 31);

    plan_case(ids_with_counts({0, 1, 16, 17, 70, 0, 16}), 8, 7);
    plan_case(ids_with_counts({8}), 8, 1);                      // one expert
    plan_case(ids_with_counts({0, 0, 8, 0}), 8, 4);             // one expert with rows, the last expert with none
    plan_case(ids_with_counts({3, 0, 0, 2}), 1, 4);             // 5 rows: the last word of the id bytes is not full
    plan_case(ids_with_counts({1, 1, 1, 1, 1, 1, 1}), 7, 7);    // 7 rows, top-7
    plan_case(ids_with_counts({65, 4, 0, 31, 64, 128}), 4, 6);
    {
        // The shapes of the engine: 128 experts; 16 rows x 8 (a plain round of 16 streams), 128 rows x 8 (a verify
        // round of 16 streams), 100 rows x 8, and the largest plan (512 rows x 8). Random routing: each token has
        // 8 different experts, as the router gives. Skewed routing: most rows in a few experts.
        for (int tokens : {1, 16, 100, 128, 512}) {
            for (int skew = 0; skew < 2; ++skew) {
                std::vector<int32_t> ids;
                for (int t = 0; t < tokens; ++t) {
                    bool have[128] = {};
                    for (int s = 0; s < 8; ++s) {
                        int e;
                        do {
                            e = skew ? static_cast<int>(rnd32() % (rnd32() % 4 == 0 ? 128u : 11u)) : static_cast<int>(rnd32() % 128u);
                        } while (have[e]);
                        have[e] = true;
                        ids.push_back(e);
                    }
                }
                plan_case(ids, 8, 128);
            }
        }
        // All rows of all tokens in the same 8 experts, and expert 127 only in the last row.
        std::vector<int32_t> ids;
        for (int t = 0; t < 128; ++t)
            for (int s = 0; s < 8; ++s) ids.push_back((t == 127 && s == 7) ? 127 : 3 + 9 * s);
        plan_case(ids, 8, 128);
    }
    CHECK(g_plan_cases == (6 + 10 + 1) * 12);

    // A bad expert id (the router kernel gives none): the row gets no place, the counter counts the layer application.
    {
        std::vector<int32_t> ids = {2, 0, 9, 1, -1, 2, 2, 0};
        const Plan p = run_plan(ids, 8, 4, 16, nullptr, nullptr, false);
        CHECK(p.stat[kG1StatBadIds] == 1 && p.stat[kG1StatPlans] == 1 && p.stat[kG1StatUsed] == 3);
        CHECK(p.offs[0] == 0 && p.offs[1] == 2 && p.offs[2] == 3 && p.offs[3] == 6 && p.offs[4] == 6);
        CHECK(p.src2dst[2] == kGuard && p.src2dst[4] == kGuard && p.src2dst[0] == 3 && p.src2dst[7] == 1);
        CHECK(p.rowflat[0] == 1 && p.rowflat[1] == 7 && p.rowflat[2] == 3 && p.rowflat[3] == 0 && p.rowflat[4] == 5 && p.rowflat[5] == 6 && p.rowflat[6] == kGuard);
    }
    // The counters add up over launches (one array for all launches of the engine).
    {
        const std::vector<int32_t> ids = ids_with_counts({4, 0, 12});
        Plan p = run_plan(ids, 8, 3, 16, nullptr, nullptr, false);
        mxg::G1PlanArgs a;
        std::vector<int32_t> m(3 * 16 + 4);
        std::vector<GemmTile> t(static_cast<size_t>(p.cap));
        a.ids = ids.data();
        a.rowtok = m.data();
        a.rowflat = m.data() + 16;
        a.src2dst = m.data() + 32;
        a.offs = p.offs.data();
        a.tiles_a = t.data();
        a.stat = p.stat;
        a.rows = 16;
        a.experts = 3;
        a.cap = p.cap;
        mx_emu::launch(dim3(1), kG1PlanThreads, [&] { mxg::k_g1_plan(a); });
        CHECK(p.stat[kG1StatPlans] == 2 && p.stat[kG1StatUsed] == 4 && p.stat[kG1StatTiles] == 4);
        // A list that is too short (the launch code never gives one): no write after its end, and the counter.
        a.cap = 1;
        t.assign(t.size(), kGuardTile);
        mx_emu::launch(dim3(1), kG1PlanThreads, [&] { mxg::k_g1_plan(a); });
        CHECK(p.stat[kG1StatOverflow] == 1 && t[0].rows == 4 && same_tiles(&t[1], &kGuardTile, 1));
        // No counter array: the plan is made.
        a.stat = nullptr;
        a.cap = p.cap;
        mx_emu::launch(dim3(1), kG1PlanThreads, [&] { mxg::k_g1_plan(a); });
        CHECK(p.stat[kG1StatPlans] == 3 && t[0].rows == 4 && t[1].rows == 12 && t[2].rows == 0);
    }
}

// The kernels of the two paths in the emulation, by the variant numbers of src/engine/fast_plan.hpp.
void emu_nvl(int v, dim3 grid, const mxf::Nv16Args& q, const GemmTile* t) {
    if (v != 11) throw std::runtime_error("test_g1_emu: k_nvl variant");
    mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvl<8, 1, 2, 3>(q, t); });
}
void emu_nv16(int v, dim3 grid, const mxf::Nv16Args& q, const GemmTile* t) {
    if (v != 15) throw std::runtime_error("test_g1_emu: k_nv16 variant");
    mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nv16<8, 2, 128, 5>(q, t); });
}
void emu_nvr(int v, dim3 grid, const mxf::Nv16Args& q, const GemmTile* t) {
    if (v == 37) mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvr<2, 8, 2, 128, 5>(q, t); });
    else if (v == 36) mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvr<4, 8, 2, 64, 5>(q, t); });
    else throw std::runtime_error("test_g1_emu: k_nvr variant");
}
void emu_m8(int v, dim3 grid, const mxf::Gemm2Args& q, const GemmTile* t) {
    if (v == 27) mx_emu::launch(grid, 32 * 4, [&] { mxf::k_gemm2<mxf::kFmtMxfp8, 1, 4, 1, 2, 128, 1, 15>(q, t); });
    else if (v == 22) mx_emu::launch(grid, 32 * 8, [&] { mxf::k_gemm2<mxf::kFmtMxfp8, 2, 4, 2, 2, 128, 1, 15>(q, t); });
    else throw std::runtime_error("test_g1_emu: k_gemm2 variant");
}
static_assert(kNvlDefault == 11 && kNv16Rule == 15 && kExpert2TinyMx == 27 && kExpert2SmallMx == 22, "the variants that this test can run");

int g_pairs[8][kG1KernelCount] = {};   // [kernel of the present path: 0 nvl, 1 nv16, 2 nvr 37, 3 nvr 36, 4 k_gemm2 27, 5 k_gemm2 22][kernel of node G1]
int g_variant_m8[2] = {};              // runs of node G1 with k_gemm2 27 and 22
int g_same_kernel = 0;                 // cases in which both paths ran the same kernel variant

// One grouped expert GEMM. fmt: 0 = NVFP4 with the outer scale inside the weight (definitions hf and bf16),
// 1 = NVFP4 with the outer scale on the sum (definition exact), 2 = MXFP8. gate_up: the rows read the token rows
// through rowtok. choice_rows: the flat rows that mx::g1_choice gets (the rule of MXFP8 reads only this number).
void gemm_case(int fmt, const std::vector<int>& counts, int topk, int N, int K, bool gate_up, int64_t choice_rows) {
    const bool mxfp8 = fmt == 2, inw = fmt == 0;
    const int E = static_cast<int>(counts.size());
    const std::vector<int32_t> ids = ids_with_counts(counts);
    const int R = static_cast<int>(ids.size());
    CHECK(R % topk == 0);
    const int tokens = R / topk;
    ExpertRows rows;
    sort_rows_by_expert(ids.data(), tokens, topk, E, rows);
    const int row_bytes = mxfp8 ? K : K / 2, scale_per_row = mxfp8 ? K / 32 : K / 16;
    std::vector<uint8_t> w(static_cast<size_t>(E) * N * row_bytes), sc(static_cast<size_t>(E) * N * scale_per_row);
    for (auto& b : w) {
        b = static_cast<uint8_t>(rnd32());
        if (mxfp8 && (b & 0x7f) == 0x7f) b = 0x3a;   // no NaN code
    }
    for (auto& b : sc) b = mxfp8 ? static_cast<uint8_t>(113 + rnd32() % 5) : static_cast<uint8_t>(79 + rnd32() % 48);
    std::vector<float> outer(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = (e == 1 ? -0.004f : 0.001f) * static_cast<float>(e + 3);
    const float* scale = mxfp8 ? nullptr : outer.data();
    const int a_stride = K + (gate_up ? 8 : 0);
    const int a_rows = gate_up ? tokens : R;
    std::vector<uint16_t> A(static_cast<size_t>(a_rows) * a_stride);
    for (auto& x : A) x = rnd_bf16();
    const int c_stride = N + 8;   // 8 values after each output row that no kernel must write
    CHECK(fast_shape_ok(R, N, K));
    CHECK(fast_align_ok(reinterpret_cast<uintptr_t>(A.data()), a_stride, reinterpret_cast<uintptr_t>(w.data()), row_bytes));
    CHECK(fast2_scale_ok(reinterpret_cast<uintptr_t>(sc.data()), scale_per_row));
    const size_t out_n = static_cast<size_t>(R) * c_stride;
    std::vector<uint16_t> c_ref(out_n, 0xABCD), c_old(out_n, 0xABCD), c_new(out_n, 0xABCD);

    // Reference kernels (RefEngine::Impl::plan_tiles, dequant, gemm_group).
    {
        std::vector<GemmTile> tiles;
        std::vector<int32_t> slot_expert;
        const int slots = make_tiles(rows.offs, scale, tiles, slot_expert);
        std::vector<uint16_t> wscratch(static_cast<size_t>(slots) * N * K);
        unsigned inexact = 0;
        const int64_t per = static_cast<int64_t>(N) * row_bytes;
        const dim3 dg(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots));
        if (mxfp8) {
            mx_emu::launch_serial(dg, 256, [&] { mxk::k_dequant_mxfp8(w.data(), sc.data(), slot_expert.data(), wscratch.data(), N, K, &inexact); });
        } else if (inw) {
            std::vector<float> slot_scale(static_cast<size_t>(slots));
            for (int s = 0; s < slots; ++s) slot_scale[static_cast<size_t>(s)] = outer[static_cast<size_t>(slot_expert[static_cast<size_t>(s)])];
            mx_emu::launch_serial(dg, 256, [&] { mxk::k_dequant_nvfp4_scaled(w.data(), sc.data(), slot_expert.data(), slot_scale.data(), wscratch.data(), N, K); });
        } else {
            mx_emu::launch_serial(dg, 256, [&] { mxk::k_dequant_nvfp4(w.data(), sc.data(), slot_expert.data(), wscratch.data(), N, K); });
        }
        CHECK(inexact == 0);
        const mxk::GemmArgs p{A.data(), a_stride, gate_up ? rows.rowtok.data() : nullptr, wscratch.data(), 0, N, K, c_ref.data(), c_stride, 1, fmt == 1 ? 1 : 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(tiles.size())), 32 * warps, [&] { mxk::k_gemm_group(p, tiles.data()); });
    }
    // Decode tables (FastPath::make_dec_tables, FastPath::scaled_tables).
    static std::vector<uint32_t> dec_nv;
    static std::vector<uint16_t> dec_m8, dec_nv4;
    if (dec_nv.empty()) {
        dec_nv.resize(mxf::kDecTableEntries);
        dec_m8.resize(mxf::kDecTableEntries);
        dec_nv4.resize(mxf::kDecNibbleEntries);
        mx_emu::launch_serial(dim3(mxf::kDecTableEntries / 256), 256, [&] { mxf::k_make_dec_tables(dec_nv.data(), dec_m8.data(), dec_nv4.data()); });
    }
    std::vector<uint16_t> nvs;
    if (inw) {
        nvs.assign(static_cast<size_t>(E) * mxf::kDecNibbleEntries, 0xdeadu);
        mx_emu::launch_serial(dim3(mxf::kDecNibbleEntries / 256, static_cast<unsigned>(E)), 256, [&] { mxf::k_make_scaled_nv4(outer.data(), nvs.data()); });
    }
    const int use_scale = (scale && !inw) ? 1 : 0;
    const FastSwitches sw = read_fast_switches([](const char*) -> const char* { return nullptr; });   // the defaults of the engine (the map of MX_FAST_NVR too)

    // The present path: the statements of FastPath::expert for a round (no variant set by hand).
    int used = 0;
    for (int e = 0; e < E; ++e) used += rows.offs[static_cast<size_t>(e) + 1] > rows.offs[static_cast<size_t>(e)] ? 1 : 0;
    const int64_t tiles16 = count_row_tiles(rows.offs, 16);
    int old_kernel = -1, old_variant = -1;
    const uint64_t ins0 = mx_emu::g_instructions;
    {
        const mxf::FastGemmArgs a{A.data(), a_stride, gate_up ? rows.rowtok.data() : nullptr, w.data(), sc.data(), 0, N, K, c_old.data(), c_stride, 1, use_scale};
        std::vector<GemmTile> t;
        if (mxfp8) {
            const int v = expert_shape2_rule(R, used, tiles16, true);
            make_row_tiles(rows.offs, nullptr, kExpert2[v].rows, t);
            emu_m8(v, dim3(static_cast<unsigned>((N + kExpert2[v].cols - 1) / kExpert2[v].cols), static_cast<unsigned>(t.size())),
                   mxf::Gemm2Args{a, dec_nv.data(), dec_m8.data(), dec_nv4.data(), nullptr, nullptr}, t.data());
            old_kernel = v == 27 ? 4 : 5;
            old_variant = v;
        } else {
            const mxf::Nv16Args q{a, nullptr, nullptr, dec_nv4.data(), inw ? nvs.data() : nullptr};
            const int n16 = nv16_rule_id(tiles16, used, K, sw.nv16_tiles_pct);
            const int nl = n16 >= 0 ? nvl_rule_id(sw.nvl, K, tiles16, used, sw.nvl_tiles_pct) : -1;
            if (nl >= 0 || n16 >= 0) {
                make_row_tiles(rows.offs, inw ? nullptr : scale, 16, t);
                const int cols = nl >= 0 ? nvl_cols(kNvl[nl]) : nv16_cols(kNv16[n16]);
                const dim3 grid(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(t.size()));
                if (nl >= 0) emu_nvl(nl, grid, q, t.data());
                else emu_nv16(n16, grid, q, t.data());
                old_kernel = nl >= 0 ? 0 : 1;
                old_variant = nl >= 0 ? nl : n16;
            } else {
                const int nr = nvr_rule_id(sw, R, used, K);
                CHECK(nr == 36 || nr == 37);
                make_row_tiles(rows.offs, inw ? nullptr : scale, nvr_rows(kNvr[nr]), t);
                emu_nvr(nr, dim3(static_cast<unsigned>((N + nvr_cols(kNvr[nr]) - 1) / nvr_cols(kNvr[nr])), static_cast<unsigned>(t.size())), q, t.data());
                old_kernel = nr == 37 ? 2 : 3;
            }
        }
    }
    const uint64_t ins1 = mx_emu::g_instructions;
    // Node G1: the plan kernel, the kernel of g1_choice, the fixed grid.
    const G1Choice ch = g1_choice(sw, mxfp8, choice_rows, K);
    CHECK(ch.kernel >= 0);
    {
        const bool two = fmt == 1;
        std::vector<float> other(outer);
        for (float& x : other) x = -x;   // the scales of the other GEMM of the layer: this GEMM must not read them
        const bool second = two && !gate_up;   // the down GEMM reads the second list
        const Plan p = run_plan(ids, topk, E, ch.tile_rows, two ? (second ? other.data() : outer.data()) : nullptr, two ? (second ? outer.data() : other.data()) : nullptr, two);
        const GemmTile* tl = second ? p.tb.data() : p.ta.data();
        const mxf::FastGemmArgs a{A.data(), a_stride, gate_up ? p.rowtok.data() : nullptr, w.data(), sc.data(), 0, N, K, c_new.data(), c_stride, 1, use_scale};
        const dim3 grid(static_cast<unsigned>((N + ch.cols - 1) / ch.cols), static_cast<unsigned>(g1_tile_cap(R, E, ch.tile_rows)));
        CHECK(static_cast<int>(grid.y) == p.cap);
        if (ch.kernel == kG1Gemm2) emu_m8(ch.variant, grid, mxf::Gemm2Args{a, dec_nv.data(), dec_m8.data(), dec_nv4.data(), nullptr, nullptr}, tl);
        else if (ch.kernel == kG1Nvl) emu_nvl(ch.variant, grid, mxf::Nv16Args{a, nullptr, nullptr, dec_nv4.data(), inw ? nvs.data() : nullptr}, tl);
        else emu_nv16(ch.variant, grid, mxf::Nv16Args{a, nullptr, nullptr, dec_nv4.data(), inw ? nvs.data() : nullptr}, tl);
        if (ch.kernel == kG1Gemm2) g_variant_m8[ch.variant == 27 ? 0 : 1]++;
    }
    // The same kernel on both paths: the tiles with no rows of node G1 run no tensor-core instruction.
    const bool same_kernel = (old_kernel == 0 && ch.kernel == kG1Nvl) || (old_kernel == 1 && ch.kernel == kG1Nv16) || (old_kernel >= 4 && ch.kernel == kG1Gemm2 && old_variant == ch.variant);
    if (same_kernel) {
        CHECK(mx_emu::g_instructions - ins1 == ins1 - ins0 && ins1 > ins0);
        ++g_same_kernel;
    }
    CHECK(c_old == c_ref);
    CHECK(c_new == c_ref);
    CHECK(c_new == c_old);
    bool wrote = false, guard = true;
    for (int r = 0; r < R; ++r) {
        for (int n = 0; n < N; ++n) wrote = wrote || c_new[static_cast<size_t>(r) * c_stride + n] != 0xABCD;
        for (int n = N; n < c_stride; ++n) guard = guard && c_new[static_cast<size_t>(r) * c_stride + n] == 0xABCD;
    }
    CHECK(wrote && guard);
    g_pairs[old_kernel][ch.kernel]++;
}

void gemm_cases() {
    // NVFP4, both weight definitions. K = 256, 512: gate/up form of the kernel choice (k_nvl); K = 128, 384: the
    // form of the down matrix (k_nv16; K / 2 is not a multiple of 128).
    for (int fmt = 0; fmt < 2; ++fmt) {
        // Few rows for each expert: the present rule gives the kernel of node G1; the grid of node G1 has tiles with no rows.
        gemm_case(fmt, {5, 2, 9}, 8, 40, 256, true, 16);
        gemm_case(fmt, {5, 2, 9, 0, 16}, 8, 72, 128, false, 32);
        gemm_case(fmt, {1, 0, 0, 3}, 4, 136, 384, false, 4);      // 2 column blocks of k_nv16
        // Half of the experts above 16 rows: the present rule gives k_nvr with tiles of 32 rows.
        gemm_case(fmt, {0, 1, 16, 17, 70, 0, 16}, 2, 72, 256, true, 120);
        gemm_case(fmt, {0, 1, 16, 17, 70, 0, 16}, 2, 29, 128, false, 120);   // N = 29: the last column pair has one column
        // A mean above 40 rows: the present rule gives k_nvr with tiles of 64 rows.
        gemm_case(fmt, {140, 3, 0, 129}, 4, 24, 256, true, 272);
        gemm_case(fmt, {81, 3, 0, 64}, 4, 40, 384, false, 148);
    }
    // MXFP8. The present rule reads the routed rows; node G1 reads the row count of the round (choice_rows).
    gemm_case(2, {5, 2, 9}, 8, 40, 128, true, 16);              // present: 16 x 64; node G1: 16 x 64
    gemm_case(2, {5, 2, 9}, 8, 72, 256, false, 1024);           // present: 16 x 64; node G1: 64 x 64
    gemm_case(2, {3, 0, 17, 4}, 4, 40, 128, false, 24);         // present: 64 x 64; node G1: 16 x 64
    gemm_case(2, {3, 0, 17, 4, 70}, 2, 29, 256, true, 1024);    // present: 64 x 64; node G1: 64 x 64, part tiles
    CHECK(g_pairs[0][kG1Nvl] == 2 && g_pairs[1][kG1Nv16] == 4);   // the same kernel, another grid
    CHECK(g_pairs[2][kG1Nvl] == 2 && g_pairs[2][kG1Nv16] == 2);   // k_nvr of 32 rows against the kernels of node G1
    CHECK(g_pairs[3][kG1Nvl] == 2 && g_pairs[3][kG1Nv16] == 2);   // k_nvr of 64 rows against the kernels of node G1
    CHECK(g_pairs[4][kG1Gemm2] == 2 && g_pairs[5][kG1Gemm2] == 2 && g_variant_m8[0] == 2 && g_variant_m8[1] == 2);
    CHECK(g_same_kernel == 2 + 4 + 2);
}

}  // namespace

int main(int, char**) {
    plan_cases();
    gemm_cases();
    std::printf("plan cases: %d, emulated warp instructions: %llu\n", g_plan_cases, static_cast<unsigned long long>(mx_emu::g_instructions));
    return test_result("test_g1_emu");
}
