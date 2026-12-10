// Host test of the round attention kernels of node D5 (kernels/decode_attn_v2.cuh: version 2 of the attention
// numerics) with the CUDA emulation (tests/cpp/cuda_emu.hpp), against the reference kernel mxk::k_attn_v2, bit for
// bit, and of the host rules of src/engine/round_attn_v2.hpp.
// The reference runs each run of a round as one chunk of one stream (its keys before the run in the cache).
// What this test can show: the index maps (runs, stripes, tiles, blocks, stages, queries of the two A operands,
// keys of the run from the round buffer, row offsets, ring slots) and the order of the arithmetic statements.
// Both sides use the host math library and the instruction model of the emulation, so the test does not show the
// bits of the device. The card check is tests/cpp/test_round_attn_v2_card.cpp.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "mini_test.hpp"

#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "engine/round_attn_v2.hpp"
#include "kernels/decode_attn_v2.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x13198A2E03707344ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
std::vector<uint16_t> rnd_bf16(size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const uint32_t r = rnd32();
        x = r % 37 == 0 ? 0x0000u : r % 41 == 0 ? 0x8000u : f32_to_bf16(rndf(scale));
    }
    return v;
}

struct RunDef {
    int slot;       // stream
    int64_t pos0;   // position of the first row
    int len;        // rows (1..8)
};
enum Mode {
    kPlain = 0,
    kZeroKeys,    // keys and queries are zero and each relative logit is -0: each logit is zero (a zero maximum)
    kZeroVals,    // each value is +0 or -0: each reference output is a zero
    kPeaked,      // large logits: most probabilities are +0
    kGateOff,     // a part of the gates is -inf: these reference outputs are zeros with the sign of the sum
};

// The launches of src/engine/round_attn_v2.cuh (attn_v2_launch), in the emulation.
void launch_all(const mxk::AttnArgs& a, int runs, const int64_t* pos, const int64_t* off, const int32_t* t0, const int32_t* len, float* segmax, float* dm,
                float* dS, const AttnV2Plan& g) {
    const unsigned kh = static_cast<unsigned>(a.KH), nr = static_cast<unsigned>(runs);
    mx_emu::launch(dim3(kh * static_cast<unsigned>(g.ns1), nr), 32u * static_cast<unsigned>(g.nw1), [&] { mxv2::k_v2_logits<0>(a, pos, off, t0, len, segmax, g.ns1); });
    mx_emu::launch_serial(dim3(kh, nr), 32, [&] { mxv2::k_v2_max(a, pos, t0, len, segmax, g.ns1, dm); });
    mx_emu::launch_serial(dim3(kh * static_cast<unsigned>(g.ns2), nr), static_cast<unsigned>(g.nt2), [&] { mxv2::k_v2_bsum(a, pos, t0, len, dm, g.ns2); });
    mx_emu::launch_serial(dim3(kh, nr), 32, [&] { mxv2::k_v2_sum(a, pos, t0, len, dm, dS); });
    if (g.ntw == -1) {
        mx_emu::launch(dim3(kh, nr), static_cast<unsigned>(mxv2::kV2StPfThreads), [&] { mxv2::k_v2_values_st<1, 0>(a, pos, off, t0, len, dm, dS); });
        return;
    }
    mx_emu::launch_serial(dim3(kh * static_cast<unsigned>(g.ns3), nr), static_cast<unsigned>(g.nt3), [&] { mxv2::k_v2_prob(a, pos, t0, len, dm, dS, g.ns3); });
    if (g.ntw == 0) mx_emu::launch(dim3(kh, nr), static_cast<unsigned>(mxv2::kV2StThreads), [&] { mxv2::k_v2_values_st<0, 0>(a, pos, off, t0, len, dm, dS); });
    else if (g.ntw == 2) mx_emu::launch(dim3(kh, nr), 256, [&] { mxv2::k_v2_values<2, 0>(a, pos, off, t0, len); });
    else if (g.ntw == 1) mx_emu::launch(dim3(kh, nr), 512, [&] { mxv2::k_v2_values<1, 0>(a, pos, off, t0, len); });
    else mx_emu::launch(dim3(kh, nr), 128, [&] { mxv2::k_v2_values<4, 0>(a, pos, off, t0, len); });
}

// The runs in round order; S streams of cap slots (KH x 128 values per slot). window 0: a global layer; else a
// local layer with a ring of cap slots. Each plan must give the bits of the reference. Returns the number of
// reference outputs that are zeros.
size_t attn_case(const std::vector<RunDef>& runs, int S, int64_t cap, const std::vector<AttnV2Plan>& plans, Mode mode = kPlain, int window = 0) {
    const int H = 6, KH = 2, extent = 16;
    int R = 0;
    int64_t max_pos = 0;
    for (const RunDef& r : runs) {
        R += r.len;
        max_pos = std::max(max_pos, r.pos0 + r.len - 1);
    }
    const int64_t maxkeys = window > 0 ? std::max<int64_t>(window, 48) : cap;   // the scratch of the smallest engine
    const int64_t per = cap * KH * 128, stride = per + 64;
    const float ks = mode == kPeaked ? 12.0f : 1.0f;
    std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(R) * H * 128, ks), rel = rnd_bf16(static_cast<size_t>(R) * H * extent, 1.0f);
    std::vector<uint16_t> gate = rnd_bf16(static_cast<size_t>(R) * H * 128, 2.0f), sink = rnd_bf16(static_cast<size_t>(R) * H, 2.0f);
    std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(R) * KH * 128, ks), vc = rnd_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    std::vector<uint16_t> kcache = rnd_bf16(static_cast<size_t>(S) * stride, ks), vcache = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f);
    if (mode == kZeroKeys) {
        std::fill(kcache.begin(), kcache.end(), uint16_t{0});
        std::fill(kc.begin(), kc.end(), uint16_t{0});
        std::fill(rel.begin(), rel.end(), uint16_t{0x8000u});   // -0
    }
    if (mode == kZeroVals) {
        for (auto* v : {&vcache, &vc})
            for (uint16_t& x : *v) x = rnd32() % 3 == 0 ? 0x0000u : 0x8000u;
    }
    if (mode == kGateOff)
        for (uint16_t& x : gate)
            if (rnd32() % 3 == 0) x = 0xff80u;   // -inf: sigmoid = 0
    std::vector<int64_t> pos, off;
    std::vector<int32_t> t0s, lens;
    for (const RunDef& r : runs) {
        t0s.push_back(static_cast<int32_t>(pos.size()));
        lens.push_back(r.len);
        for (int j = 0; j < r.len; ++j) {
            pos.push_back(r.pos0 + j);
            off.push_back(r.slot * stride * 2);
        }
    }
    const int nruns = static_cast<int>(runs.size());
    std::vector<float> scratch(static_cast<size_t>(R) * H * maxkeys, 5.0f), ref_scratch(static_cast<size_t>(8) * H * maxkeys);
    std::vector<uint16_t> ref_out(static_cast<size_t>(R) * H * 128, 0x7fc0u), out(ref_out.size());
    mxk::AttnArgs a{};
    a.q = q.data();
    a.rel = rel.data();
    a.gate = gate.data();
    a.sink = sink.data();
    a.kc = kc.data();
    a.vc = vc.data();
    a.kcache = kcache.data();
    a.vcache = vcache.data();
    a.scratch = scratch.data();
    a.out = out.data();
    a.pos0 = -1;   // not read by the kernels of a round
    a.cap = cap;
    a.maxkeys = maxkeys;
    a.window = window;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    // The conditions of the launch code hold for the case.
    {
        const int64_t nb = attn_v2_max_blocks(window == 0, window, max_pos);
        bool fits = true;
        for (int len = 1; len <= kAttnV2RunRows; ++len) fits = fits && mxv2::v2_fits(static_cast<int>(nb), len, maxkeys);
        CHECK(attn_v2_decide(nruns, R, H, KH, window == 0, window, max_pos, cap, fits, (reinterpret_cast<uintptr_t>(scratch.data()) & 15u) == 0) == kV2Ok);
    }
    // Reference: each run is a chunk of its stream.
    for (int r = 0; r < nruns; ++r) {
        const int t0 = t0s[static_cast<size_t>(r)], len = lens[static_cast<size_t>(r)];
        mxk::AttnArgs b = a;
        b.q = a.q + static_cast<int64_t>(t0) * H * 128;
        b.rel = a.rel + static_cast<int64_t>(t0) * H * extent;
        b.gate = a.gate + static_cast<int64_t>(t0) * H * 128;
        b.sink = a.sink + static_cast<int64_t>(t0) * H;
        b.kc = a.kc + static_cast<int64_t>(t0) * KH * 128;
        b.vc = a.vc + static_cast<int64_t>(t0) * KH * 128;
        b.kcache = a.kcache + runs[static_cast<size_t>(r)].slot * stride;
        b.vcache = a.vcache + runs[static_cast<size_t>(r)].slot * stride;
        b.scratch = ref_scratch.data();
        b.out = ref_out.data() + static_cast<int64_t>(t0) * H * 128;
        b.pos0 = runs[static_cast<size_t>(r)].pos0;
        mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(len)), 128, [&] { mxk::k_attn_v2(b); });
    }
    size_t zeros = 0;
    for (uint16_t x : ref_out) zeros += (x & 0x7fffu) == 0;
    for (const AttnV2Plan& g : plans) {
        std::fill(scratch.begin(), scratch.end(), -7.0f);
        std::fill(out.begin(), out.end(), uint16_t{0x7fc1u});
        std::vector<float> segmax(static_cast<size_t>(R) * H * g.ns1, 1e30f), dm(static_cast<size_t>(R) * H, 1e30f), dS(static_cast<size_t>(R) * H, -1.0f);
        launch_all(a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), dm.data(), dS.data(), g);
        const bool same = out == ref_out;
        CHECK(same);
        if (!same) {
            size_t diff = 0, first = out.size();
            for (size_t i = 0; i < out.size(); ++i)
                if (out[i] != ref_out[i]) {
                    ++diff;
                    first = std::min(first, i);
                }
            std::fprintf(stderr, "attn_case runs=%d R=%d cap=%lld window=%d mode=%d plan=%d,%d,%d,%d,%d,%d,%d differs in %zu values (first: row %zu head %zu dim %zu)\n",
                         nruns, R, static_cast<long long>(cap), window, static_cast<int>(mode), g.ns1, g.nw1, g.ns2, g.nt2, g.ns3, g.nt3, g.ntw, diff,
                         first / (H * 128), first / 128 % H, first % 128);
        }
    }
    return zeros;
}

// The plan of the engine and the other forms of the kernels.
const AttnV2Plan kEngShort = attn_v2_plan(4, false), kEngLong8 = attn_v2_plan(8, true), kEngLong16 = attn_v2_plan(16, true);
const AttnV2Plan kA{1, 1, 1, 32, 1, 32, -1}, kB{4, 8, 2, 256, 2, 256, -1}, kC{5, 3, 3, 96, 7, 64, 0}, kD{2, 8, 4, 256, 2, 128, 4}, kE{3, 4, 1, 64, 3, 256, 2},
    kF{2, 2, 2, 128, 1, 96, 1};

void test_attn() {
    // Global layers.
    attn_case({{0, 0, 8}}, 1, 64, {kEngShort, kA, kC});                                   // empty cache: the keys of the run only; stripes with no tile
    attn_case({{0, 0, 1}}, 1, 64, {kEngShort, kD});                                       // one row, one key
    attn_case({{1, 5, 8}, {0, 40, 3}, {2, 0, 1}}, 3, 64, {kEngShort, kB, kE});            // runs of 8, 3 and 1 rows; keys not a multiple of the block; distances above the extent
    attn_case({{2, 9, 8}, {0, 15, 2}, {1, 31, 4}, {3, 33, 7}}, 4, 64, {kEngShort, kF, kC});   // runs across block edges of 16 positions
    attn_case({{5, 130, 8}, {1, 17, 5}, {3, 390, 8}, {0, 1, 2}}, 6, 400, {kEngShort, kEngLong8, kD});   // streams that are not adjacent; several stages
    attn_case({{2, 120, 8}, {0, 121, 6}, {1, 127, 8}, {3, 128, 8}}, 4, 300, {kEngShort, kA});   // the run crosses the edge of a stage of 8 blocks
    attn_case({{0, 291, 8}, {1, 298, 1}, {2, 297, 2}}, 3, 299, {kEngShort, kEngLong16, kE});     // the last position of the context
    attn_case({{0, 16, 1}, {1, 15, 1}, {2, 0, 1}, {3, 255, 1}, {4, 256, 1}, {5, 131, 1}}, 6, 257, {kEngShort, kEngLong8, kF});   // plain round: each row is a run
    attn_case({{0, 200, 8}, {1, 3, 4}}, 2, 300, {kEngShort, kB}, kZeroKeys);                      // zero logits: a zero maximum
    CHECK(attn_case({{0, 200, 8}, {1, 3, 4}, {2, 77, 1}}, 3, 300, {kEngShort, kB, kC, kD, kE, kF}, kZeroVals) == static_cast<size_t>(13) * 6 * 128);   // each reference output is a zero
    attn_case({{0, 150, 8}, {1, 7, 5}, {2, 250, 1}}, 3, 300, {kEngShort, kA, kC, kD}, kPeaked);   // many probabilities are +0
    CHECK(attn_case({{0, 90, 8}, {1, 33, 3}}, 2, 128, {kEngShort, kE, kF}, kGateOff) > 1000);     // zero outputs of both signs
    // Local layers: window 160, ring of 160 slots.
    attn_case({{0, 0, 8}, {1, 100, 5}, {2, 151, 8}}, 3, 160, {kEngShort, kA}, kPlain, 160);                    // window not full
    attn_case({{1, 152, 8}, {0, 155, 8}, {2, 159, 8}, {3, 160, 3}}, 4, 160, {kEngShort, kC}, kPlain, 160);     // the window gets full inside the run
    attn_case({{2, 1000, 8}, {0, 5003, 7}, {1, 317, 1}, {3, 639, 8}}, 4, 160, {kEngShort, kD, kE}, kPlain, 160);   // full window, the ring wraps
    attn_case({{0, 700, 8}, {1, 257, 8}}, 2, 257, {kEngShort, kF}, kPlain, 250);                                // ring larger than the window
    attn_case({{0, 900, 8}, {1, 131, 6}}, 2, 129, {kEngShort, kB}, kZeroKeys, 130);                             // zero maximum; ring of window - 1 slots
    CHECK(attn_case({{0, 300, 8}, {1, 121, 8}, {2, 127, 3}, {3, 4000, 1}}, 4, 128, {kEngShort, kA, kD}, kZeroVals, 128) == static_cast<size_t>(20) * 6 * 128);
    attn_case({{0, 640, 1}, {1, 159, 1}, {2, 160, 1}, {3, 4799, 1}}, 4, 160, {kEngShort, kE}, kPeaked, 160);  // plain round, ring wrap
}

void test_rules() {
    // Geometry of a run.
    {
        const mxv2::V2Run r = mxv2::v2_run_of(5, 8, 1000, 0);
        CHECK(r.t0 == 5 && r.len == 8 && r.nq == 24 && r.pos0 == 1000 && r.plast == 1007 && r.lo0 == 0 && r.blk0 == 0 && r.nblk == 63);
        const mxv2::V2Run l = mxv2::v2_run_of(0, 3, 5000, 1024);
        CHECK(l.lo0 == 3977 && l.blk0 == 248 && l.plast == 5002 && l.nblk == 312 - 248 + 1 && l.nq == 9);
        const mxv2::V2Run s = mxv2::v2_run_of(2, 1, 15, 1024);
        CHECK(s.lo0 == 0 && s.nblk == 1 && s.plast == 15);
        CHECK(mxv2::v2_rid(r, 0, 24, 0) == 5 * 24 && mxv2::v2_rid(r, 23, 24, 7) == 12 * 24 + 21 + 2 && mxv2::v2_rid(r, 4, 24, 2) == 6 * 24 + 6 + 1);
    }
    CHECK(mxv2::v2_group_units(8, 1024) == 8 * 6 * 1024 && mxv2::v2_group_units(1, 1021) == 6120 && mxv2::v2_group_units(3, 19457) % 8 == 0);
    CHECK(mxv2::v2_bs_stride(1) == 4 && mxv2::v2_bs_stride(4) == 4 && mxv2::v2_bs_stride(5) == 8 && mxv2::v2_bs_stride(5188) == 5188);
    // The engine: maxkeys = max(window, context); a global layer at the last position, a local layer.
    CHECK(mxv2::v2_fits(static_cast<int>(attn_v2_max_blocks(true, 0, 83967)), 8, 83968) && mxv2::v2_fits(static_cast<int>(attn_v2_max_blocks(true, 0, 1023)), 1, 1024));
    CHECK(mxv2::v2_fits(static_cast<int>(attn_v2_max_blocks(false, 1024, 83967)), 8, 1024));
    CHECK(!mxv2::v2_fits(4, 8, 32) && mxv2::v2_fits(4, 8, 48) && !mxv2::v2_fits(100, 1, 800) && mxv2::v2_fits(100, 1, 904));
    CHECK(attn_v2_max_blocks(true, 0, 0) == 1 && attn_v2_max_blocks(true, 0, 15) == 1 && attn_v2_max_blocks(true, 0, 16) == 2 && attn_v2_max_blocks(true, 0, 82999) == 5188);
    CHECK(attn_v2_max_blocks(false, 1024, 5) == 66 && attn_v2_max_blocks(false, 160, 999999) == 12);
    {
        // A local run of 8 rows has at most max_blocks blocks at each position.
        int64_t most = 0;
        for (int64_t p = 0; p < 5000; ++p) most = std::max<int64_t>(most, mxv2::v2_run_of(0, 8, p, 160).nblk);
        CHECK(most <= attn_v2_max_blocks(false, 160, 0) && most >= 11);
    }
    // The plan of the engine.
    {
        const AttnV2Plan s = attn_v2_plan(16, false), l8 = attn_v2_plan(8, true), l16 = attn_v2_plan(16, true), l1 = attn_v2_plan(1, true), l12 = attn_v2_plan(12, true);
        CHECK(s.ns1 == 2 && s.nw1 == 8 && s.ns2 == 4 && s.nt2 == 256 && s.ntw == -1);
        CHECK(l8.ns1 == 16 && l8.ns2 == 8 && l8.ntw == -1 && l16.ns1 == 32 && l16.ns2 == 4 && l1.ns1 == 16 && l12.ns1 == 32 && l12.nw1 == 8);
        CHECK(l16.ns1 <= kAttnV2MaxNs && l16.nw1 <= mxv2::kV2MaxWarps && kAttnV2MaxRows == 512 && kAttnV2RunRows == mxv2::kV2MaxRows);
        CHECK(mxv2::kV2StPfThreads == 512 && mxv2::kV2StThreads == 384);
    }
    // decide: runs, rows, H, KH, global, window, max_pos, cap, fits, aligned.
    CHECK(attn_v2_decide(16, 128, 24, 8, true, 0, 82999, 83968, true, true) == kV2Ok);
    CHECK(attn_v2_decide(16, 16, 24, 8, false, 1024, 82999, 1024, true, true) == kV2Ok);
    CHECK(attn_v2_decide(1, 1, 24, 8, true, 0, 0, 1024, true, true) == kV2Ok);
    CHECK(attn_v2_decide(0, 0, 24, 8, true, 0, 5, 1024, true, true) == kV2Count && attn_v2_decide(65, 65, 24, 8, true, 0, 5, 1024, true, true) == kV2Count);
    CHECK(attn_v2_decide(64, 512, 24, 8, true, 0, 5, 1024, true, true) == kV2Ok && attn_v2_decide(4, 33, 24, 8, true, 0, 5, 1024, true, true) == kV2Count);
    CHECK(attn_v2_decide(4, 3, 24, 8, true, 0, 5, 1024, true, true) == kV2Count);
    CHECK(attn_v2_decide(4, 4, 16, 8, true, 0, 5, 1024, true, true) == kV2Heads && attn_v2_decide(4, 4, 0, 0, true, 0, 5, 1024, true, true) == kV2Heads);
    CHECK(attn_v2_decide(4, 4, 66, 22, true, 0, 5, 1024, true, true) == kV2Heads);
    CHECK(attn_v2_decide(4, 4, 24, 8, true, 1024, 5, 1024, true, true) == kV2Layer && attn_v2_decide(4, 4, 24, 8, false, 0, 5, 1024, true, true) == kV2Layer);
    CHECK(attn_v2_decide(4, 4, 24, 8, true, 0, 1025, 1024, true, true) == kV2Cache && attn_v2_decide(4, 4, 24, 8, true, 0, 1024, 1024, true, true) == kV2Ok);
    CHECK(attn_v2_decide(4, 4, 24, 8, false, 1024, 99999, 1023, true, true) == kV2Ok && attn_v2_decide(4, 4, 24, 8, false, 1024, 99999, 1022, true, true) == kV2Cache);
    CHECK(attn_v2_decide(4, 4, 24, 8, true, 0, static_cast<int64_t>(1) << 30, static_cast<int64_t>(1) << 31, true, true) == kV2Cache);
    CHECK(attn_v2_decide(4, 4, 24, 8, true, 0, -1, 1024, true, true) == kV2Cache && attn_v2_decide(4, 4, 24, 8, true, 0, 0, 0, true, true) == kV2Cache);
    CHECK(attn_v2_decide(4, 4, 24, 8, true, 0, 5, 1024, false, true) == kV2Scratch && attn_v2_decide(4, 4, 24, 8, true, 0, 5, 1024, true, false) == kV2Align);
    for (int w = 0; w < kV2WhyCount; ++w) CHECK(std::string(attn_v2_why_text(w)).size() > 1);
    CHECK(std::string(attn_v2_why_text(-1)) == "?" && std::string(attn_v2_why_text(kV2WhyCount)) == "?");
    AttnV2Counters c;
    c.calls = 3;
    c.launches = 15;
    c.long_calls = 1;
    const std::string j = attn_v2_counters_json(c);
    CHECK(j.find("\"mx_attn_v2_stats\": 1") != std::string::npos && j.find("\"calls\": 3") != std::string::npos && j.find("\"launches\": 15") != std::string::npos &&
          j.find("\"long_calls\": 1") != std::string::npos && j.back() == '}');
}

}  // namespace

int main() {
    test_rules();
    test_attn();
    return test_result("test_round_attn_v2_emu");
}
