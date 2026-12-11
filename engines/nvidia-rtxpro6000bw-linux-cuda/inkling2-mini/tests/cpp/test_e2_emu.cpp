// Host test of node E2 with the CUDA emulation (tests/cpp/cuda_emu.hpp): the kernel k_nvp
// (kernels/fast_gemm_rowsp.cuh) against the present kernel k_nvr (the two variants of the engine rule) and against
// the reference kernels (dequantise to a scratch, k_gemm_group), the table kernels, the operand function for each
// stored byte, and the host rules of src/engine/e2_plan.hpp.
// What this test can show: each operand register of the weights has the two BF16 values that the table of single
// values gives, and the kernel gives each output value the instruction groups of k_nvr in the same order. What it
// cannot show: the bits of the real instructions (prmt.b32, the tensor core) on the card. The card check is
// tests/cpp/test_e2_card.cpp.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "engine/e2_plan.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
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
#include "kernels/fast_gemm_rowsn.cuh"
#include "kernels/fast_gemm_rowsp.cuh"
#undef volatile
#undef asm

using namespace mx;

namespace {

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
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

// The tables of one set of expert matrices, made with the kernels of the engine: the tables of single values
// (k_make_scaled_nv4), the list of the codes in use (k_e2_codes), the table of node E2 and its check (k_make_mag8).
struct Tables {
    std::vector<uint16_t> nvs;
    std::vector<uint32_t> used;
    std::vector<uint4> mag;   // 16-byte aligned rows
    unsigned bad = 0;
    const uint8_t* mag8() const { return reinterpret_cast<const uint8_t*>(mag.data()); }
};
Tables make_tables(const std::vector<float>& outer, const std::vector<uint8_t>& sc, int64_t per_expert) {
    const int E = static_cast<int>(outer.size());
    Tables t;
    t.nvs.assign(static_cast<size_t>(E) * mxf::kDecNibbleEntries, 0xdeadu);
    mx_emu::launch_serial(dim3(mxf::kDecNibbleEntries / 256, static_cast<unsigned>(E)), 256, [&] { mxf::k_make_scaled_nv4(outer.data(), t.nvs.data()); });
    t.used.assign(static_cast<size_t>(E) * mxf::kE2CodeWords, 0u);
    mx_emu::launch_serial(dim3(static_cast<unsigned>(e2_code_blocks(per_expert, mxf::kE2CodeStrip)), static_cast<unsigned>(E)), 256,
                          [&] { mxf::k_e2_codes(sc.data(), per_expert, t.used.data()); });
    t.mag.assign(static_cast<size_t>(E) * mxf::kMag8Codes, uint4{0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu});
    mx_emu::launch_serial(dim3(1, static_cast<unsigned>(E)), 256,
                          [&] { mxf::k_make_mag8(t.nvs.data(), t.used.data(), reinterpret_cast<uint8_t*>(t.mag.data()), &t.bad); });
    return t;
}

// The byte permute of the emulation: the generic form of prmt.b32.
void prmt_cases() {
    CHECK(mxf::e2_prmt(0x03020100u, 0x07060504u, 0x3210u) == 0x03020100u);
    CHECK(mxf::e2_prmt(0x03020100u, 0x07060504u, 0x7654u) == 0x07060504u);
    CHECK(mxf::e2_prmt(0xa3a2a1a0u, 0xb7b6b5b4u, 0x0415u) == 0xa0b4a1b5u);
    CHECK(mxf::e2_prmt(0xa3a2a1a0u, 0xb7b6b5b4u, 0xffff0415u) == 0xa0b4a1b5u);   // only 16 bits of the control are read
    CHECK(mxf::e2_prmt(0x7f80ff00u, 0u, 0xba98u) == 0x00ffff00u);                // selector with bit 3: the sign of the byte
    for (int tid = 0; tid < 4; ++tid) {
        const uint32_t ctl = mxf::e2_lane_ctl(tid);
        CHECK((ctl & 0x8888u) == 0u && (ctl >> 16) == 0u);   // only the copy meaning is used
        CHECK((mxf::e2_prmt(0x33221100u, 0x77665544u, ctl) & 0xffffu) == (0x11u * static_cast<uint32_t>(tid) | (0x1100u * static_cast<uint32_t>(tid + 4))));
    }
}

// e2_operands against the table of single values: for each expert, each block scale code, each stored byte in each
// of the two places of a lane, each lane place: the registers of k_nvr. A code whose row does not have the sign
// rule must be found by k_make_mag8 when it is in use, and only then.
void operand_cases() {
    const std::vector<float> outer = {0.0123f, -0.37f, 1.0f, 3.0e-5f, 7.25f};
    const int E = static_cast<int>(outer.size());
    // The weights use each code but 0x7f and 0xff (the two NaN codes of E4M3).
    const int64_t per = 254;
    std::vector<uint8_t> sc(static_cast<size_t>(E) * per);
    for (int e = 0; e < E; ++e) {
        int i = 0;
        for (int c = 0; c < 256; ++c)
            if (c != 0x7f && c != 0xff) sc[static_cast<size_t>(e) * per + i++] = static_cast<uint8_t>(c);
    }
    const Tables t = make_tables(outer, sc, per);
    CHECK(t.bad == 0);
    for (uint4 r : t.mag) CHECK(r.x != 0xdeadbeefu || r.y != 0xdeadbeefu);
    uint64_t rows_with_rule = 0, rows_without = 0;
    for (int e = 0; e < E; ++e) {
        CHECK(t.used[static_cast<size_t>(e) * mxf::kE2CodeWords + 3] == 0x7fffffffu && t.used[static_cast<size_t>(e) * mxf::kE2CodeWords + 7] == 0x7fffffffu);
        CHECK(t.used[static_cast<size_t>(e) * mxf::kE2CodeWords] == 0xffffffffu);
        for (int code = 0; code < 256; ++code) {
            const uint16_t* t4 = t.nvs.data() + static_cast<size_t>(e) * mxf::kDecNibbleEntries + (code << 4);
            bool rule = true;
            for (int m = 0; m < 8; ++m) rule = rule && t4[8 + m] == (t4[m] ^ 0x8000u);
            CHECK(rule == (code != 0x7f && code != 0xff));   // the host arithmetic: only the NaN codes do not have the rule
            rule ? ++rows_with_rule : ++rows_without;
            const uint4 row = t.mag[static_cast<size_t>(e) * mxf::kMag8Codes + code];
            for (int byte = 0; byte < 256; ++byte) {
                for (int tid = 0; tid < 4; ++tid) {
                    // The lane has the bytes tid and 4 + tid of the block: `byte` in one of them, a random byte in the other.
                    const uint32_t other = rnd32() & 0xffu;
                    for (int place = 0; place < 2; ++place) {
                        const uint32_t bl = place == 0 ? static_cast<uint32_t>(byte) : other, bh = place == 0 ? other : static_cast<uint32_t>(byte);
                        const uint32_t noise_l = rnd32() & ~(0xffu << (8 * tid)), noise_h = rnd32() & ~(0xffu << (8 * tid));
                        const uint32_t wl = noise_l | (bl << (8 * tid)), wh = noise_h | (bh << (8 * tid));
                        uint32_t b0 = 0, b1 = 0;
                        mxf::e2_operands(wl, wh, mxf::e2_lane_ctl(tid), row, b0, b1);
                        const uint32_t w0 = static_cast<uint32_t>(t4[bl & 15u]) | (static_cast<uint32_t>(t4[bl >> 4]) << 16);
                        const uint32_t w1 = static_cast<uint32_t>(t4[bh & 15u]) | (static_cast<uint32_t>(t4[bh >> 4]) << 16);
                        if (rule) {
                            CHECK(b0 == w0);
                            CHECK(b1 == w1);
                        } else if (place == 0 && (byte & 0x88) == 0) {
                            CHECK(b0 == w0);   // magnitudes only: the row itself is that of the table of single values
                        }
                    }
                }
            }
        }
    }
    CHECK(rows_with_rule == static_cast<uint64_t>(E) * 254 && rows_without == static_cast<uint64_t>(E) * 2);
    // A NaN code in use: the check counts its 8 entries. Not in use: nothing is counted (the case above).
    std::vector<uint8_t> sc2(sc);
    sc2[static_cast<size_t>(2) * per + 17] = 0x7f;
    const Tables t2 = make_tables(outer, sc2, per);
    CHECK(t2.bad == 8);
    CHECK((t2.used[static_cast<size_t>(2) * mxf::kE2CodeWords + 3] >> 31) == 1u);
    sc2[static_cast<size_t>(4) * per + 3] = 0xff;
    CHECK(make_tables(outer, sc2, per).bad == 16);
}

// k_e2_codes: the list of each expert against a host count, for sizes that end inside a strip, at the end of a
// strip and in a second block.
void code_cases() {
    for (int64_t per : {int64_t{1}, int64_t{63}, int64_t{64}, int64_t{65}, int64_t{4096}, int64_t{16384}, int64_t{16385}, int64_t{20000}}) {
        const int E = 3;
        std::vector<uint8_t> sc(static_cast<size_t>(E) * per);
        std::vector<uint32_t> want(static_cast<size_t>(E) * mxf::kE2CodeWords, 0u);
        for (int e = 0; e < E; ++e) {
            for (int64_t i = 0; i < per; ++i) {
                // Few codes for each expert, and one code only in the last place.
                const uint8_t c = i + 1 == per ? static_cast<uint8_t>(200 + e) : static_cast<uint8_t>(40 * e + rnd32() % 23);
                sc[static_cast<size_t>(e) * per + i] = c;
                want[static_cast<size_t>(e) * mxf::kE2CodeWords + (c >> 5)] |= 1u << (c & 31);
            }
        }
        std::vector<uint32_t> used(want.size(), 0u);
        const int64_t blocks = e2_code_blocks(per, mxf::kE2CodeStrip);
        CHECK(blocks * 256 * mxf::kE2CodeStrip >= per && (blocks - 1) * 256 * mxf::kE2CodeStrip < per);
        mx_emu::launch_serial(dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(E)), 256, [&] { mxf::k_e2_codes(sc.data(), per, used.data()); });
        CHECK(used == want);
    }
}

int g_runs[kE2KernelCount] = {0, 0};

// One grouped expert GEMM with the outer scale inside the weight: the reference kernels, the present kernel
// (k_nvr, the variant of the engine rule) and k_nvp with the same tiles and grid.
// gate_up: the rows read the token rows through rowtok; else row r reads A row r. code_lo, code_n: range of the
// block scale codes.
void gemm_case(const std::vector<int>& counts, int topk, int N, int K, bool gate_up, int code_lo, int code_n) {
    const int E = static_cast<int>(counts.size());
    const std::vector<int32_t> ids = ids_with_counts(counts);
    const int R = static_cast<int>(ids.size());
    CHECK(R % topk == 0);
    const int tokens = R / topk;
    ExpertRows rows;
    sort_rows_by_expert(ids.data(), tokens, topk, E, rows);
    const int row_bytes = K / 2, scale_per_row = K / 16;
    std::vector<uint8_t> w(static_cast<size_t>(E) * N * row_bytes), sc(static_cast<size_t>(E) * N * scale_per_row);
    for (auto& b : w) b = static_cast<uint8_t>(rnd32());
    for (auto& b : sc) b = static_cast<uint8_t>(code_lo + static_cast<int>(rnd32() % static_cast<uint32_t>(code_n)));
    std::vector<float> outer(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = (e == 1 ? -0.004f : 0.001f) * static_cast<float>(e + 3);
    const int a_stride = K + (gate_up ? 8 : 0);
    const int a_rows = gate_up ? tokens : R;
    std::vector<uint16_t> A(static_cast<size_t>(a_rows) * a_stride);
    for (auto& x : A) x = rnd_bf16();
    const int32_t* rowidx = gate_up ? rows.rowtok.data() : nullptr;
    const int c_stride = N;
    CHECK(fast_shape_ok(R, N, K));
    CHECK(fast_align_ok(reinterpret_cast<uintptr_t>(A.data()), a_stride, reinterpret_cast<uintptr_t>(w.data()), row_bytes));
    CHECK(fast2_scale_ok(reinterpret_cast<uintptr_t>(sc.data()), scale_per_row));

    // Reference: the weights with the outer scale inside (k_dequant_nvfp4_scaled), tiles of 16 rows, no output scale.
    std::vector<uint16_t> c_ref(static_cast<size_t>(R) * c_stride, 0xABCD);
    {
        std::vector<GemmTile> tiles;
        std::vector<int32_t> slot_expert;
        const int slots = make_tiles(rows.offs, outer.data(), tiles, slot_expert);
        std::vector<uint16_t> wscratch(static_cast<size_t>(slots) * N * K);
        std::vector<float> slot_scale(static_cast<size_t>(slots));
        for (int s = 0; s < slots; ++s) slot_scale[static_cast<size_t>(s)] = outer[static_cast<size_t>(slot_expert[static_cast<size_t>(s)])];
        const int64_t per = static_cast<int64_t>(N) * (K / 2);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(slots)), 256, [&] {
            mxk::k_dequant_nvfp4_scaled(w.data(), sc.data(), slot_expert.data(), slot_scale.data(), wscratch.data(), N, K);
        });
        const mxk::GemmArgs p{A.data(), a_stride, rowidx, wscratch.data(), 0, N, K, c_ref.data(), c_stride, 1, 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>(tiles.size())), 32 * warps,
                       [&] { mxk::k_gemm_group(p, tiles.data()); });
    }
    const Tables t = make_tables(outer, sc, static_cast<int64_t>(N) * scale_per_row);
    CHECK(t.bad == 0);
    for (int k = 0; k < kE2KernelCount; ++k) {
        const int nvr = k == kE2R4K64 ? 36 : 37;
        CHECK(e2_kernel_of(kNvr[nvr]) == k);
        if (K % kNvr[nvr].kc != 0) continue;
        std::vector<GemmTile> tiles;
        make_row_tiles(rows.offs, nullptr, nvr_rows(kNvr[nvr]), tiles);
        const dim3 grid(static_cast<unsigned>((N + nvr_cols(kNvr[nvr]) - 1) / nvr_cols(kNvr[nvr])), static_cast<unsigned>(tiles.size()));
        std::vector<uint16_t> c_old(static_cast<size_t>(R) * c_stride, 0x1234), c_new(static_cast<size_t>(R) * c_stride, 0x4321);
        mxf::FastGemmArgs a{A.data(), a_stride, rowidx, w.data(), sc.data(), 0, N, K, c_old.data(), c_stride, 1, 0};
        const mxf::Nv16Args q_old{a, nullptr, nullptr, nullptr, t.nvs.data()};
        if (k == kE2R4K64) mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvr<4, 8, 2, 64, 5>(q_old, tiles.data()); });
        else mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvr<2, 8, 2, 128, 5>(q_old, tiles.data()); });
        a.C = c_new.data();
        const mxf::NvpArgs q_new{a, t.mag8()};
        if (k == kE2R4K64) mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvp<4, 8, 2, 64>(q_new, tiles.data()); });
        else mx_emu::launch(grid, 32 * 8, [&] { mxf::k_nvp<2, 8, 2, 128>(q_new, tiles.data()); });
        CHECK(c_old == c_ref);
        CHECK(c_new == c_old);
        CHECK(c_new == c_ref);
        ++g_runs[k];
    }
}

// The host rules of src/engine/e2_plan.hpp.
void rule_cases() {
    auto env = [](const char* value) {
        return [value](const char* name) -> const char* { return std::strcmp(name, "MX_E2") == 0 ? value : nullptr; };
    };
    CHECK(read_e2_switch(env(nullptr)).on);
    CHECK(read_e2_switch(env("")).on);
    CHECK(read_e2_switch(env("1")).on);
    CHECK(!read_e2_switch(env("0")).on);
    CHECK_THROWS(read_e2_switch(env("2")));
    CHECK_THROWS(read_e2_switch(env("on")));

    int forms = 0;
    for (int v = 0; v < kNvrCount; ++v) {
        const int k = e2_kernel_of(kNvr[v]);
        CHECK(k == (v == 36 ? kE2R4K64 : (v == 37 ? kE2R2K128 : -1)));
        forms += k >= 0 ? 1 : 0;
    }
    CHECK(forms == 2);
    // Values that the compiler does not know (the functions are constexpr: a call with constants does not run).
    auto form = [](int rt, int warps, int ct, int kc, int opt) {
        volatile int v[5] = {rt, warps, ct, kc, opt};
        return e2_kernel_of(NvrVariant{v[0], v[1], v[2], v[3], "x", v[4]});
    };
    CHECK(form(4, 8, 2, 64, 5) == kE2R4K64);
    CHECK(form(2, 8, 2, 128, 5) == kE2R2K128);
    CHECK(form(4, 4, 2, 64, 5) == -1);    // 4 warps
    CHECK(form(4, 8, 4, 64, 5) == -1);    // 4 column tiles
    CHECK(form(4, 8, 2, 64, 4) == -1);    // other options
    CHECK(form(8, 8, 2, 64, 5) == -1);    // other row tile
    CHECK(form(4, 8, 2, 128, 5) == -1);   // other K step for the row tile
    CHECK(form(2, 8, 2, 64, 5) == -1);
    volatile int name_arg[6] = {kE2R4K64, kE2R2K128, 7, kE2SkipSwitch, -1, kE2SkipCount};
    CHECK(std::string(e2_kernel_name(name_arg[0])) == "e2r4w8c2k64");
    CHECK(std::string(e2_kernel_name(name_arg[1])) == "e2r2w8c2");
    CHECK(std::string(e2_kernel_name(name_arg[2])) == "?");
    CHECK(std::string(e2_skip_name(name_arg[3])) == "switch" && std::string(e2_skip_name(kE2SkipTable)) == "table");
    CHECK(std::string(e2_skip_name(name_arg[4])) == "?");
    CHECK(std::string(e2_skip_name(name_arg[5])) == "?");

    E2Switch on, off;
    off.on = false;
    CHECK(e2_decide(on, true, 36, true, true) == kE2R4K64);
    CHECK(e2_decide(on, true, 37, true, true) == kE2R2K128);
    CHECK(e2_decide(off, true, 36, true, true) == -(1 + kE2SkipSwitch));
    CHECK(e2_decide(on, false, 36, true, true) == -(1 + kE2SkipRound));
    CHECK(e2_decide(on, true, 8, true, true) == -(1 + kE2SkipVariant));
    CHECK(e2_decide(on, true, -1, true, true) == -(1 + kE2SkipVariant));
    CHECK(e2_decide(on, true, kNvrCount, true, true) == -(1 + kE2SkipVariant));
    CHECK(e2_decide(on, true, 36, false, true) == -(1 + kE2SkipWdef));
    CHECK(e2_decide(on, true, 36, true, false) == -(1 + kE2SkipTable));
    // The order of the reasons: the switch first, then the round, then the variant, then the weight definition.
    CHECK(e2_decide(off, false, 8, false, false) == -(1 + kE2SkipSwitch));
    CHECK(e2_decide(on, false, 8, false, false) == -(1 + kE2SkipRound));
    CHECK(e2_decide(on, true, 8, false, false) == -(1 + kE2SkipVariant));
    CHECK(e2_decide(on, true, 37, false, false) == -(1 + kE2SkipWdef));

    E2Counters c;
    CHECK(e2_count(c, kE2R4K64) && e2_count(c, kE2R2K128) && e2_count(c, kE2R4K64));
    for (int s = 0; s < kE2SkipCount; ++s)
        for (int i = 0; i <= s; ++i) CHECK(!e2_count(c, -(1 + s)));
    CHECK_THROWS(e2_count(c, kE2KernelCount));
    CHECK_THROWS(e2_count(c, -(1 + kE2SkipCount)));
    CHECK(c.calls == 3 && c.launches[kE2R4K64] == 2 && c.launches[kE2R2K128] == 1);
    CHECK(c.skip[kE2SkipSwitch] == 1 && c.skip[kE2SkipRound] == 2 && c.skip[kE2SkipVariant] == 3 && c.skip[kE2SkipWdef] == 4 && c.skip[kE2SkipTable] == 5);
    CHECK(c.skips() == 15);
    c.tables = 40;
    c.table_bytes = 40ull * 128 * 4096;
    c.tables_bad = 1;
    CHECK(e2_counters_json(on, c) ==
          "{\"mx_e2_stats\": 1, \"MX_E2\": 1, \"calls\": 3, \"e2r4w8c2k64\": 2, \"e2r2w8c2\": 1, \"skip_switch\": 1, \"skip_round\": 2, "
          "\"skip_variant\": 3, \"skip_wdef\": 4, \"skip_table\": 5, \"tables\": 40, \"table_bytes\": 20971520, \"tables_bad\": 1}");
    c.clear();
    CHECK(c.calls == 0 && c.skips() == 0 && c.tables == 0 && c.table_bytes == 0 && c.tables_bad == 0);
    CHECK(e2_counters_json(off, c).find("\"MX_E2\": 0, \"calls\": 0,") != std::string::npos);

    CHECK(e2_code_blocks(1, 64) == 1 && e2_code_blocks(16384, 64) == 1 && e2_code_blocks(16385, 64) == 2);
    CHECK(e2_code_blocks(static_cast<int64_t>(2304) * 144, mxf::kE2CodeStrip) == 21);   // gate/up of the model: 331,776 codes for each expert
    static_assert(mxf::kMag8ExpertBytes == 4096 && mxf::kE2CodeWords == 8, "table sizes");
}

}  // namespace

int main(int, char**) {
    prmt_cases();
    operand_cases();
    code_cases();
    rule_cases();
    // Codes of the checkpoint range (79..126) and a wide range with subnormal scales and negative scales; 0, 1, 16,
    // 17, 33, 64, 65, 70 and 129 and more rows for each expert (part tiles of each of the two row tiles); N that is
    // not a multiple of the CTA width (128) or of 8; K of 1 to 36 K steps; both activation forms.
    gemm_case({0, 1, 16, 17, 70, 0, 16}, 2, 72, 128, true, 79, 48);
    gemm_case({81, 3, 0, 64}, 4, 264, 64, false, 0x08, 0x68);
    gemm_case({5, 2, 9}, 8, 40, 192, true, 79, 48);              // K = 192: the kernel with the K step of 64 only
    gemm_case({33, 47}, 8, 16, 64, false, 0x80, 0x7f);           // negative block scales
    gemm_case({140, 3, 0, 129}, 4, 136, 256, true, 79, 48);      // more than one row tile for an expert, 2 column blocks
    gemm_case({130, 30}, 8, 24, 128, false, 0x00, 0x7f);         // scale codes 0..126: subnormal scales too
    gemm_case({65, 4, 0, 31}, 4, 29, 384, true, 79, 48);         // N = 29: the last column pair has one column, odd row starts
    gemm_case({3, 0, 17, 4}, 4, 40, 640, true, 79, 48);
    gemm_case({2, 16, 0, 6}, 2, 24, 1152, false, 79, 48);        // K of the down matrix
    gemm_case({1, 3}, 2, 24, 2304, true, 79, 48);                // K of the gate/up matrix: 36 and 18 K steps
    CHECK(g_runs[kE2R4K64] == 10);
    CHECK(g_runs[kE2R2K128] == 7);   // the cases with K a multiple of 128
    std::printf("emulated warp instructions: %llu\n", static_cast<unsigned long long>(mx_emu::g_instructions));
    return test_result("test_e2_emu");
}
