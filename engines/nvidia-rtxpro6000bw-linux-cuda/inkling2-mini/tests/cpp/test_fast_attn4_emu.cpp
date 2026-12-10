// Host test of the far-key attention kernels of version 2 of the attention numerics (node N7:
// kernels/fast_nodes_attn4.cuh, kernels/fast_nodes_attn4n.cuh) with the CUDA emulation (tests/cpp/cuda_emu.hpp):
// the six launches of one layer application against the reference kernel mxk::k_attn_v2, bit for bit, and the
// host rules of src/engine/fast_nodes_attn4.hpp.
// What this test can show: index maps, the stage layouts, the order of the statements, the start values that go
// from the far kernels to the near kernel. All kernels use the host math library and the instruction model of
// the emulation, so the test does not show the bits of the card. The card check is tests/cpp/test_fast_attn4_card.cpp
// and the compare mode of the engine (MX_FAST_CHECK=1).
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "engine/fast_nodes_attn4.hpp"
#include "mini_test.hpp"

// The one PTX statement of ref_kernels.cuh becomes a call of the emulated instruction (as in
// test_fast_nodes_emu.cpp).
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
#include "kernels/fast_nodes_attn4.cuh"
#include "kernels/fast_nodes_attn4n.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x243F6A8885A308D3ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
uint16_t rnd_bf16(float scale) {
    const uint32_t r = rnd32();
    if (r % 37 == 0) return 0x0000u;
    if (r % 41 == 0) return 0x8000u;
    return f32_to_bf16(rndf(scale));
}
// BF16 values at a 16-byte address.
struct Buf16 {
    std::vector<uint4> store;
    size_t n = 0;
    explicit Buf16(size_t elems = 0, float scale = 0.0f) : store(elems / 8 + 1), n(elems) {
        for (size_t i = 0; i < n; ++i) p()[i] = scale > 0.0f ? rnd_bf16(scale) : static_cast<uint16_t>(0);
    }
    uint16_t* p() { return reinterpret_cast<uint16_t*>(store.data()); }
};

// The far kernel of sweep `sweep` with the shape of `variant` (the shapes of mx::attn4_part in
// src/engine/fast_nodes_attn4.cuh, which is device code and is not a part of this host test).
void far_launch(const mxn::FastAttn4Args& p, int sweep, int variant) {
    const int rt = variant == 2 ? 2 : (variant == 3 ? 3 : 6);
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn4_blocks(p.rows, rt)));
    const unsigned thr = static_cast<unsigned>(96 * rt);
    if (sweep == 1) {
        if (variant == 0) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<1, 6, 4>(p); });
        else if (variant == 4) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<1, 6, 6>(p); });
        else if (variant == 1) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<1, 6, 2>(p); });
        else if (variant == 2) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<1, 2, 2>(p); });
        else mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<1, 3, 2>(p); });
    } else if (sweep == 2) {
        if (variant == 0) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<2, 6, 4>(p); });
        else if (variant == 4) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<2, 6, 6>(p); });
        else if (variant == 1) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<2, 6, 2>(p); });
        else if (variant == 2) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<2, 2, 2>(p); });
        else mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<2, 3, 2>(p); });
    } else {
        if (variant == 0 || variant == 1) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<3, 6, 2>(p); });
        else if (variant == 4) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<3, 6, 3>(p); });
        else if (variant == 2) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<3, 2, 1>(p); });
        else mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn4f<3, 3, 1>(p); });
    }
}

struct Seq {
    int N, KH, H, extent;
    int64_t cap;
    Buf16 q, rel, gate, sink, K, V;
    Seq(int n, int kh, int extent_, int64_t cap_)
        : N(n), KH(kh), H(3 * kh), extent(extent_), cap(cap_), q(static_cast<size_t>(n) * H * 128, 1.0f),
          rel(static_cast<size_t>(n) * H * extent_, 2.0f), gate(static_cast<size_t>(n) * H * 128, 3.0f), sink(static_cast<size_t>(n) * H, 3.0f),
          K(static_cast<size_t>(n) * kh * 128, 1.0f), V(static_cast<size_t>(n) * kh * 128, 2.0f) {}
};

// One chunk (pos0, T) of a global layer: the reference kernel, then the six launches with nfar far keys in each
// shape of the far kernels (nfar = 0: the three launches of the near kernel only).
// nan_class: a NaN in the output is compared as a NaN of any bits. The bits of a NaN on the host depend on the
// operand order that the host compiler takes for an add of two NaN values, so they are not a property of the kernels.
// only: one shape (its number) in place of the shapes 0 .. variants - 1.
void chunk_case(Seq& s, int64_t pos0, int T, int64_t nfar, int variants, bool nan_class = false, int only = -1) {
    const int H = s.H, KH = s.KH;
    const int64_t maxkeys = (s.N + 3) / 4 * 4;
    Buf16 kcache(static_cast<size_t>(s.cap) * KH * 128, 1.0f), vcache(static_cast<size_t>(s.cap) * KH * 128, 2.0f);   // stale values
    for (int64_t j = 0; j < pos0; ++j) {
        std::memcpy(kcache.p() + cache_slot(j, s.cap) * KH * 128, s.K.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
        std::memcpy(vcache.p() + cache_slot(j, s.cap) * KH * 128, s.V.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
    }
    std::vector<uint4> scratch_store(static_cast<size_t>(T) * H * maxkeys / 4 + 1);
    Buf16 want(static_cast<size_t>(T) * H * 128), out(static_cast<size_t>(T) * H * 128);
    mxk::AttnArgs a{};
    a.q = s.q.p() + pos0 * H * 128;
    a.rel = s.rel.p() + pos0 * H * s.extent;
    a.gate = s.gate.p() + pos0 * H * 128;
    a.sink = s.sink.p() + pos0 * H;
    a.kc = s.K.p() + pos0 * KH * 128;
    a.vc = s.V.p() + pos0 * KH * 128;
    a.kcache = kcache.p();
    a.vcache = vcache.p();
    a.scratch = reinterpret_cast<float*>(scratch_store.data());
    a.out = want.p();
    a.pos0 = pos0;
    a.cap = s.cap;
    a.maxkeys = maxkeys;
    a.window = 0;
    a.extent = s.extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    CHECK(key_runs_ok(pos0, T, 0, s.cap) && attn3r_ok(pos0, T, s.cap));
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v2(a); });
    if (nfar > 0) CHECK(attn4_ok(pos0, T, s.cap, nfar, attn4_grid(only < 0 ? 0 : only)) && nfar <= pos0 - s.extent + 1);
    const dim3 ngrid(static_cast<unsigned>(KH), static_cast<unsigned>(attn3_blocks(pos0, T)));
    for (int variant = only < 0 ? 0 : only; variant < (only < 0 ? variants : only + 1); ++variant) {
        std::vector<float> ms(2 * static_cast<size_t>(T) * H), oacc(static_cast<size_t>(T) * H * 128);
        // Start values when there is no far part; with a far part the far kernels must write each value.
        for (size_t r = 0; r < static_cast<size_t>(T) * H; ++r) {
            ms[2 * r] = nfar > 0 ? 77.0f : -INFINITY;
            ms[2 * r + 1] = nfar > 0 ? 77.0f : 0.0f;
        }
        std::fill(oacc.begin(), oacc.end(), nfar > 0 ? 77.0f : 0.0f);
        mxk::AttnArgs b = a;
        b.out = out.p();
        b.scratch = nullptr;   // not used by these kernels
        std::memset(out.p(), 0xff, out.n * 2);
        const mxn::FastAttn4Args p{b, ms.data(), oacc.data(), T, static_cast<int>(nfar), 0};
        if (nfar > 0) far_launch(p, 1, variant);
        mx_emu::launch(ngrid, kA3Threads, [&] { mxn::k_fast_attn4n<1>(p); });
        if (nfar > 0) far_launch(p, 2, variant);
        mx_emu::launch(ngrid, kA3Threads, [&] { mxn::k_fast_attn4n<2>(p); });
        if (nfar > 0) far_launch(p, 3, variant);
        bool untouched = true;
        for (size_t i = 0; i < out.n; ++i) untouched = untouched && out.p()[i] == 0xffffu;
        CHECK(untouched);   // only the last launch writes the output
        mx_emu::launch(ngrid, kA3Threads, [&] { mxn::k_fast_attn4n<3>(p); });
        bool same = std::memcmp(out.p(), want.p(), out.n * 2) == 0;
        if (!same && nan_class) {
            same = true;
            size_t nans = 0;
            for (size_t i = 0; i < out.n; ++i) {
                const bool na = (out.p()[i] & 0x7fffu) > 0x7f80u, nb = (want.p()[i] & 0x7fffu) > 0x7f80u;
                same = same && (na == nb) && (na || out.p()[i] == want.p()[i]);
                nans += na;
            }
            CHECK(nans > 0);
        }
        CHECK(same);
        if (!same) {
            size_t first = 0, cnt = 0;
            for (size_t i = out.n; i-- > 0;)
                if (out.p()[i] != want.p()[i]) {
                    first = i;
                    ++cnt;
                }
            std::fprintf(stderr, "attn4 pos0=%lld T=%d KH=%d nfar=%lld variant=%d: %zu values differ, first at row %zu head %zu dim %zu\n",
                         static_cast<long long>(pos0), T, KH, static_cast<long long>(nfar), variant, cnt, first / (static_cast<size_t>(H) * 128),
                         first / 128 % H, first % 128);
        }
    }
}

// The switches of the far kernels (the N7 hook blocks of src/engine/fast_nodes.hpp).
void test_switches() {
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    NodeSwitches s = read_node_switches(get);
    CHECK(s.attn4 && s.attn4_variant == -1);
    env["MX_FAST_ATTN4"] = "0";
    env["MX_FAST_ATTN4_VARIANT"] = "0";
    s = read_node_switches(get);
    CHECK(!s.attn4 && s.attn4_variant == 0);
    env["MX_FAST_ATTN4"] = "1";
    env["MX_FAST_ATTN4_VARIANT"] = "3";
    s = read_node_switches(get);
    CHECK(s.attn4 && s.attn4_variant == 3);
    env["MX_FAST_ATTN4_VARIANT"] = "4";
    CHECK(read_node_switches(get).attn4_variant == 4);
    env["MX_FAST_ATTN4_VARIANT"] = "5";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN4_VARIANT"] = "x";
    CHECK_THROWS(read_node_switches(get));
    env.erase("MX_FAST_ATTN4_VARIANT");
    env["MX_FAST_ATTN4"] = "2";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN4"] = "1";
    env["MX_REF"] = "1";   // the reference path: the attention switch is off, so the launch code does not reach the far kernels
    s = read_node_switches(get);
    CHECK(s.ref && !s.on[kNkAttn] && s.attn4);
}

void test_rules() {
    CHECK(attn4_far_keys(17408, 0, 1024) == 16384 && attn4_far_keys(17407, 0, 1024) == 16384 && attn4_far_keys(17406, 0, 1024) == 16320);
    CHECK(attn4_far_keys(16384, 0, 1024) == 15360 && attn4_far_keys(83000, 0, 1024) == 81920);
    CHECK(attn4_far_keys(3071, 0, 1024) == 2048 && attn4_far_keys(3070, 0, 1024) == 0);        // below kA4MinFar: none
    CHECK(attn4_far_keys(17408, 1024, 1024) == 0 && attn4_far_keys(0, 0, 1024) == 0 && attn4_far_keys(500, 0, 1024) == 0);
    CHECK(attn4_far_keys(270, 0, 8, 64) == 256 && attn4_far_keys(70, 0, 8, 64) == 0 && attn4_far_keys(71, 0, 8, 64) == 64);
    CHECK(attn4_far_keys(71, 0, 8, 1) == 64 && attn4_far_keys(70, 0, 8, 1) == 0 && attn4_far_keys(100, 0, 0, 1) == 0);
    CHECK(attn4_blocks(2048, 6) == 22 && attn4_blocks(2048, 2) == 64 && attn4_blocks(2048, 3) == 43 && attn4_blocks(1, 6) == 1 && attn4_blocks(97, 6) == 2);
    CHECK(attn4_smem(1, 6, 4) == 90112 && attn4_smem(3, 6, 2) == 90112 && attn4_smem(3, 2, 1) == 32768 && attn4_smem(2, 3, 2) == 45056);
    CHECK(attn4_ok(17408, 2048, 19456, 16384) && attn4_ok(64, 1, 64, 64));
    CHECK(!attn4_ok(17408, 2048, 19456, 0) && !attn4_ok(17408, 2048, 19456, 100) && !attn4_ok(100, 8, 256, 128) && !attn4_ok(300, 8, 256, 128));
    CHECK(!attn4_ok(300, 0, 512, 128) && !attn4_ok(300, 8, (int64_t{1} << 30) + 64, 128) && !attn4_ok((int64_t{1} << 30) - 8, 8, int64_t{1} << 30, 128));
    CHECK(kA4Rows == 96 && kA4FarGrid % 32 == 0);
    CHECK(attn4_grid(0) == 64 && attn4_grid(3) == 64 && attn4_grid(4) == 192);
    CHECK(attn4_shape(1) == 2 && attn4_shape(736) == 2 && attn4_shape(737) == 3 && attn4_shape(1104) == 3 && attn4_shape(1105) == 4 && attn4_shape(2048) == 4);
    CHECK(8 * attn4_blocks(736, 2) == 184 && 8 * attn4_blocks(737, 2) > 188 && 8 * attn4_blocks(1104, 3) == 184 && 8 * attn4_blocks(1105, 3) > 188 &&
          8 * attn4_blocks(2048, 6) <= 188);
    CHECK(attn4_far_keys(17408, 0, 1024, kA4MinFar, 192) == 16320 && attn4_far_keys(270, 0, 8, 64, 192) == 192 && attn4_far_keys(198, 0, 8, 64, 192) == 0);
    CHECK(attn4_far_keys(270, 0, 8, 64, 0) == 0);
    CHECK(attn4_ok(17408, 2048, 19456, 16320, 192) && !attn4_ok(17408, 2048, 19456, 16384, 192) && !attn4_ok(17408, 2048, 19456, 16384, 48) &&
          !attn4_ok(17408, 2048, 19456, 16384, 16));
    CHECK(attn4_smem(1, 6, 6) == 98304 && attn4_smem(3, 6, 3) == 98304);
}

// The arithmetic helpers of the far sweeps against the helpers of the reference kernel, value by value.
void test_arith() {
    const float scaling = 1.0f / std::sqrt(128.0f);
    // a4_rne: the BF16 rounding of each kind of value that is not a NaN.
    const uint32_t fixed[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x00007fffu, 0x00008000u, 0x00008001u, 0x00017fffu, 0x00018000u, 0x3f800000u,
                              0x3f807fffu, 0x3f808000u, 0x3f818000u, 0x7f7fffffu, 0x7f7f8000u, 0x7f7f7fffu, 0x7f800000u, 0xff800000u, 0xff7fffffu,
                              0x007fffffu, 0x00800000u, 0xbf80ffffu};
    bool rne_same = true;
    for (uint32_t u : fixed) rne_same = rne_same && (mxn::a4_rne(u) >> 16) == f32_to_bf16(bits_to_f32(u)) && (mxn::a4_rne(u) & 0xffffu) == 0u;
    for (int i = 0; i < 2000000; ++i) {
        const uint32_t u = rnd32();
        if ((u & 0x7fffffffu) > 0x7f800000u) continue;   // a NaN: not a case of a4_rne
        rne_same = rne_same && (mxn::a4_rne(u) >> 16) == f32_to_bf16(bits_to_f32(u));
    }
    CHECK(rne_same);
    // a4_logits: finite dots, zeros, infinities, a NaN in the tile, +infinity with -infinity, a scaling that is not usable.
    bool logit_same = true;
    int64_t rule_count = 0;
    const float inf = INFINITY, nan = bits_to_f32(0x7fc01234u);
    for (int i = 0; i < 400000; ++i) {
        float d[4], lf[4];
        for (float& x : d) x = (i % 3 == 0) ? bits_to_f32(rnd32()) : rndf(40.0f);
        if (i % 97 == 1) d[rnd32() % 4] = inf;
        if (i % 97 == 2) d[rnd32() % 4] = -inf;
        if (i % 97 == 3) {
            d[0] = inf;
            d[3] = -inf;
        }
        if (i % 97 == 4) d[rnd32() % 4] = nan;
        if (i % 97 == 5) d[rnd32() % 4] = -0.0f;
        const float sc = (i % 1001 == 7) ? inf : ((i % 1001 == 8) ? 0.0f : ((i % 1001 == 9) ? -scaling : ((i % 1001 == 10) ? nan : scaling)));
        const bool ok = sc > 0.0f && sc < INFINITY;
        const bool rule = mxn::a4_logits(d, sc, ok, lf);
        bool has_nan = false;
        for (float x : d) has_nan = has_nan || x != x;
        logit_same = logit_same && (rule || !ok || has_nan || (d[0] + d[1]) + (d[2] + d[3]) != (d[0] + d[1]) + (d[2] + d[3]));   // the rule holds for plain values
        logit_same = logit_same && !(rule && (has_nan || !ok));                                                               // and never for a NaN
        if (rule) ++rule_count;
        for (int v = 0; v < 4 && rule; ++v) logit_same = logit_same && f32_to_bits(lf[v]) == (static_cast<uint32_t>(mxk::attn2_logit(d[v], sc, false, 0)) << 16);
    }
    CHECK(logit_same);
    CHECK(rule_count > 300000);
    // a4_probs (the 4 values of a lane and tile with one test) against the helpers of the reference kernel.
    bool probs_same = true;
    for (int i = 0; i < 400000; ++i) {
        float acc[2][4], m[2], S[2], rs[2];
        for (auto& h : acc)
            for (float& x : h) x = rndf(30.0f);
        if (i % 53 == 1) acc[rnd32() % 2][rnd32() % 4] = nan;
        if (i % 53 == 2) acc[rnd32() % 2][rnd32() % 4] = inf;
        if (i % 53 == 3) acc[rnd32() % 2][rnd32() % 4] = -inf;
        for (int r = 0; r < 2; ++r) {
            m[r] = bf16_to_f32(f32_to_bf16(2.7f + rndf(1.0f)));
            S[r] = 1.0f + (rndf(1.0f) + 1.0f) * 50.0f;
            if (i % 211 == 5) S[r] = nan;
            if (i % 211 == 6) S[r] = 0.0f;
            rs[r] = mxn::a4_recip(S[r]);
        }
        uint32_t pa[4];
        mxn::a4_probs(acc, scaling, true, m, S, rs, pa);
        for (int half = 0; half < 2; ++half)
            for (int r = 0; r < 2; ++r) {
                const uint32_t w0 = mxk::attn2_prob(mxk::attn2_logit(acc[half][2 * r], scaling, false, 0), m[r], S[r]);
                const uint32_t w1 = mxk::attn2_prob(mxk::attn2_logit(acc[half][2 * r + 1], scaling, false, 0), m[r], S[r]);
                const uint32_t want = w0 | (w1 << 16), got = pa[2 * half + r];
                const bool n0 = (w0 & 0x7fffu) > 0x7f80u, n1 = (w1 & 0x7fffu) > 0x7f80u;   // a NaN: compared as a NaN of any bits
                const bool g0 = (got & 0x7fffu) > 0x7f80u, g1 = ((got >> 16) & 0x7fffu) > 0x7f80u;
                probs_same = probs_same && n0 == g0 && n1 == g1 && (n0 || (got & 0xffffu) == w0) && (n1 || (got >> 16) == w1);
                (void)want;
            }
    }
    CHECK(probs_same);
    // a4_prob with a4_recip against mxk::attn2_prob: random values; S of each kind; quotients at and near a BF16
    // rounding point (the true division must run there).
    bool prob_same = true;
    int64_t near_point = 0;
    auto one = [&](float lf, float m, float S) {
        const uint16_t l = static_cast<uint16_t>(f32_to_bits(lf) >> 16);
        const uint32_t got = mxn::a4_prob(lf, m, S, mxn::a4_recip(S)), want = mxk::attn2_prob(l, m, S);
        prob_same = prob_same && got == want;
        const uint32_t low = f32_to_bits(expf(lf - m) / S) & 0xffffu;
        if (low >= 0x7ff0u && low <= 0x8010u) ++near_point;
    };
    for (int i = 0; i < 3000000; ++i) {
        const float m = bf16_to_f32(f32_to_bf16(rndf(12.0f)));
        const float lf = bf16_to_f32(f32_to_bf16(m - (rndf(1.0f) + 1.0f) * ((i & 7) == 0 ? 60.0f : 6.0f)));
        float S = 1.0f + (rndf(1.0f) + 1.0f) * ((i & 3) == 0 ? 40000.0f : 30.0f);
        if (i % 5003 == 0) S = 0.0f;
        if (i % 5003 == 1) S = inf;
        if (i % 5003 == 2) S = nan;
        if (i % 5003 == 3) S = 1e-38f;
        if (i % 5003 == 4) S = 3e38f;
        if (i % 5003 == 5) S = -2.0f;
        if (i % 5003 == 6) S = 7.888609e-31f;
        if (i % 5003 == 7) S = 1.2676506e30f;
        one(lf, m, S);
        if (i % 7001 == 0) one(inf, m, S);
        if (i % 7001 == 1) one(nan, m, S);
        if (i % 7001 == 2) one(lf, inf, S);
        if (i % 7001 == 3) one(lf, lf + 250.0f, S);   // e = 0
        if (i % 7001 == 4) one(lf, lf + 100.0f, S);   // a subnormal e
    }
    // Quotients on a rounding point: e = 1 (l = m) and S = 1 / (a value with the lower bits 0x8000) is near it;
    // and S that are powers of two keep the bits of e.
    for (int i = 0; i < 200000; ++i) {
        const float tie = bits_to_f32((0x3d000000u + ((rnd32() & 0x3ffu) << 16)) | 0x8000u);
        const float m = bf16_to_f32(f32_to_bf16(rndf(8.0f)));
        one(m, m, 1.0f / tie);
        one(m, m, bits_to_f32(f32_to_bits(1.0f / tie) + (rnd32() % 9) - 4));
        one(bf16_to_f32(f32_to_bf16(m - (rndf(1.0f) + 1.0f) * 6.0f)), m, bits_to_f32(0x3f800000u + ((rnd32() % 40) << 23)));
    }
    CHECK(prob_same);
    CHECK(near_point > 1000);   // the rule of the true division was used in this test
    CHECK(mxn::a4_recip(2.0f) == 0.5f && mxn::a4_recip(7.888609e-31f) == 1.2676506e30f && mxn::a4_recip(1.2676506e30f) == 7.888609e-31f);
    CHECK(mxn::a4_recip(0.0f) != mxn::a4_recip(0.0f) && mxn::a4_recip(inf) != mxn::a4_recip(inf) && mxn::a4_recip(nan) != mxn::a4_recip(nan));
    CHECK(mxn::a4_recip(1e-31f) != mxn::a4_recip(1e-31f) && mxn::a4_recip(1e31f) != mxn::a4_recip(1e31f) && mxn::a4_recip(-1.0f) != mxn::a4_recip(-1.0f));
}

void test_chunks() {
    // One KV group, extent 8. 100 rows at position 270: 256 far keys; two CTAs of the far kernels of 96 rows, the
    // second with one live tile of 4 rows; each shape of the far kernels.
    {
        Seq s(380, 1, 8, 400);
        chunk_case(s, 270, 100, attn4_far_keys(270, 0, 8, 64), 4);
        // A chunk start that is not on the grid of 16 positions, fewer rows than one tile, 192 far keys.
        chunk_case(s, 203, 7, attn4_far_keys(203, 0, 8, 64), 4);
        // The shape with stages of 96 and 48 keys (grid of 192 far keys).
        chunk_case(s, 270, 100, attn4_far_keys(270, 0, 8, 64, attn4_grid(4)), 0, false, 4);
        chunk_case(s, 203, 7, attn4_far_keys(203, 0, 8, 64, attn4_grid(4)), 0, false, 4);
        // The far part is smaller than it can be (the near kernel makes far blocks too).
        chunk_case(s, 333, 40, 128, 1);
        // No far part: the three launches of the near kernel from the start values.
        chunk_case(s, 150, 37, 0, 1);
        chunk_case(s, 0, 50, 0, 1);
    }
    // Values that are not finite in the far keys (an infinity in one key, a NaN in another one) and in one query:
    // the helpers of the reference kernel run for these tiles and rows.
    {
        Seq s(200, 1, 8, 256);
        s.K.p()[static_cast<size_t>(37) * 128 + 5] = 0x7f80u;
        s.K.p()[static_cast<size_t>(90) * 128 + 77] = 0x7fc1u;
        s.K.p()[static_cast<size_t>(91) * 128 + 3] = 0xff80u;
        s.q.p()[(static_cast<size_t>(150) * 3 + 1) * 128 + 9] = 0x7f80u;
        chunk_case(s, 140, 40, attn4_far_keys(140, 0, 8, 64), 2, true);
    }
    // A far key with a dot of -infinity for each row (one key value is -infinity, the query values of that
    // dimension are positive): no NaN, the output is finite and must have the bits of the reference kernel.
    {
        Seq s(200, 1, 8, 256);
        s.K.p()[static_cast<size_t>(21) * 128 + 5] = 0xff80u;
        for (size_t r = 0; r < static_cast<size_t>(200) * 3; ++r) s.q.p()[r * 128 + 5] = f32_to_bf16(0.25f + 0.001f * static_cast<float>(r % 50));
        chunk_case(s, 140, 40, attn4_far_keys(140, 0, 8, 64), 1);
    }
    // Two KV groups, a full cache (capacity = pos0), extent 24.
    {
        Seq s(190, 2, 24, 150);
        chunk_case(s, 150, 40, attn4_far_keys(150, 0, 24, 64), 4);
    }
}

}  // namespace

int main() {
    test_switches();
    test_rules();
    test_arith();
    test_chunks();
    return test_result("fast_attn4_emu");
}
