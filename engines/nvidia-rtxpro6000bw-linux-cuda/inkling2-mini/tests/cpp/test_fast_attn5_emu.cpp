// Host test of the attention kernel of the local layers for version 2 of the attention numerics (node N8:
// kernels/fast_nodes_attn5.cuh) with the CUDA emulation (tests/cpp/cuda_emu.hpp): one launch of each kernel
// shape against the reference kernel mxk::k_attn_v2, bit for bit; the lean arithmetic of a near block against
// the helpers of the reference kernel, value by value; and the host rules of src/engine/fast_nodes_attn5.hpp
// with the N8 hook blocks of src/engine/fast_nodes.hpp.
// What this test can show: index maps, the stage layouts, the block kinds, the order of the statements. All
// kernels use the host math library and the instruction model of the emulation, so the test does not show the
// bits of the card. The card check is tests/cpp/test_fast_attn5_card.cpp and the compare mode of the engine
// (MX_FAST_CHECK=1).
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
#include "engine/fast_nodes_attn5.hpp"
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
#include "kernels/fast_nodes_attn5.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x13198A2E03707344ull;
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
bool is_nan16(uint32_t h) { return (h & 0x7fffu) > 0x7f80u; }
// BF16 values at a 16-byte address.
struct Buf16 {
    std::vector<uint4> store;
    size_t n = 0;
    explicit Buf16(size_t elems = 0, float scale = 0.0f) : store(elems / 8 + 1), n(elems) {
        for (size_t i = 0; i < n; ++i) p()[i] = scale > 0.0f ? rnd_bf16(scale) : static_cast<uint16_t>(0);
    }
    uint16_t* p() { return reinterpret_cast<uint16_t*>(store.data()); }
};

// The kernel of shape `shape` (the shapes of mx::attn5_run in src/engine/fast_nodes_attn5.cuh, which is device
// code and is not a part of this host test).
void launch5(const mxn::FastAttn5Args& p, int shape) {
    const int rt = attn5_rt(shape);
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn5_blocks(p.a.pos0, p.rows, rt)));
    const unsigned thr = static_cast<unsigned>(96 * rt);
    if (shape == 0) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn5<6, 6, 2>(p); });
    else if (shape == 3) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn5<6, 6, 3>(p); });
    else if (shape == 1) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn5<3, 2, 1>(p); });
    else mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn5<2, 2, 1>(p); });
}

struct Seq {
    int N, KH, H, window, extent;
    int64_t cap;
    Buf16 q, rel, gate, sink, K, V;
    Seq(int n, int kh, int window_, int extent_, int64_t cap_)
        : N(n), KH(kh), H(3 * kh), window(window_), extent(extent_), cap(cap_), q(static_cast<size_t>(n) * H * 128, 1.0f),
          rel(static_cast<size_t>(n) * H * extent_, 2.0f), gate(static_cast<size_t>(n) * H * 128, 3.0f), sink(static_cast<size_t>(n) * H, 3.0f),
          K(static_cast<size_t>(n) * kh * 128, 1.0f), V(static_cast<size_t>(n) * kh * 128, 2.0f) {}
};

// One chunk (pos0, T) of a local layer: the reference kernel, then one launch of each kernel shape of `shapes`
// (bit mask). nan_class: a NaN in the output is compared as a NaN of any bits (the bits of a NaN on the host
// depend on the operand order that the host compiler takes for an add of two NaN values).
void chunk_case(Seq& s, int64_t pos0, int T, int shapes = 15, bool nan_class = false) {
    const int H = s.H, KH = s.KH;
    const int64_t maxkeys = (s.N + 35) / 4 * 4;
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
    a.window = s.window;
    a.extent = s.extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    CHECK(pos0 + T <= s.N && key_runs_ok(pos0, T, s.window, s.cap) && attn5_ok(pos0, T, s.window, s.extent, s.cap));
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v2(a); });
    for (int shape = 0; shape < kA5Shapes; ++shape) {
        if (!((shapes >> shape) & 1)) continue;
        mxk::AttnArgs b = a;
        b.out = out.p();
        b.scratch = nullptr;   // not used by the kernel
        std::memset(out.p(), 0xff, out.n * 2);
        const mxn::FastAttn5Args p{b, T, 0};
        launch5(p, shape);
        bool same = std::memcmp(out.p(), want.p(), out.n * 2) == 0;
        if (!same && nan_class) {
            same = true;
            size_t nans = 0;
            for (size_t i = 0; i < out.n; ++i) {
                const bool na = is_nan16(out.p()[i]), nb = is_nan16(want.p()[i]);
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
            std::fprintf(stderr, "attn5 pos0=%lld T=%d KH=%d window=%d extent=%d cap=%lld shape=%d: %zu values differ, first at row %zu head %zu dim %zu\n",
                         static_cast<long long>(pos0), T, KH, s.window, s.extent, static_cast<long long>(s.cap), shape, cnt,
                         first / (static_cast<size_t>(H) * 128), first / 128 % H, first % 128);
        }
    }
}

// The switches of the kernel (the N8 hook blocks of src/engine/fast_nodes.hpp).
void test_switches() {
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    NodeSwitches s = read_node_switches(get);
    CHECK(s.n8 && s.n8_shape == -1);
    env["MX_N8"] = "0";
    env["MX_N8_SHAPE"] = "0";
    s = read_node_switches(get);
    CHECK(!s.n8 && s.n8_shape == 0);
    env["MX_N8"] = "1";
    env["MX_N8_SHAPE"] = "2";
    s = read_node_switches(get);
    CHECK(s.n8 && s.n8_shape == 2);
    env["MX_N8_SHAPE"] = "3";
    CHECK(read_node_switches(get).n8_shape == 3);
    env["MX_N8_SHAPE"] = "4";
    CHECK_THROWS(read_node_switches(get));
    env["MX_N8_SHAPE"] = "x";
    CHECK_THROWS(read_node_switches(get));
    env.erase("MX_N8_SHAPE");
    env["MX_N8"] = "2";
    CHECK_THROWS(read_node_switches(get));
    env["MX_N8"] = "1";
    env["MX_REF"] = "1";   // the reference path: the attention switch is off, so the launch code does not reach the kernel
    s = read_node_switches(get);
    CHECK(s.ref && !s.on[kNkAttn] && s.n8);
}

void test_rules() {
    CHECK(attn5_tiles(0, 1) == 1 && attn5_tiles(0, 16) == 1 && attn5_tiles(0, 17) == 2 && attn5_tiles(15, 2) == 2 && attn5_tiles(16384, 2048) == 128 &&
          attn5_tiles(16385, 2048) == 129);
    CHECK(attn5_rt(0) == 6 && attn5_rt(1) == 3 && attn5_rt(2) == 2 && attn5_rt(3) == 6);
    CHECK(attn5_nba(0) == 6 && attn5_nba(1) == 2 && attn5_nba(2) == 2 && attn5_nba(3) == 6);
    CHECK(attn5_nbv(0) == 2 && attn5_nbv(1) == 1 && attn5_nbv(2) == 1 && attn5_nbv(3) == 3);
    CHECK(attn5_blocks(16384, 2048, 6) == 22 && attn5_blocks(16385, 2048, 6) == 22 && attn5_blocks(16384, 2048, 3) == 43 &&
          attn5_blocks(16384, 2048, 2) == 64 && attn5_blocks(5, 1, 6) == 1 && attn5_blocks(0, 97, 6) == 2);
    // One CTA of shape 0 on one SM, two of shape 1, three of shape 2: registers and the 102,400 B of one SM.
    CHECK(attn5_smem(6, 6, 3) == 98304 && attn5_smem(6, 6, 2) == 98304 && 2 * attn5_smem(3, 2, 1) == 90112 && 3 * attn5_smem(2, 2, 1) == 98304);
    for (int shape = 0; shape < kA5Shapes; ++shape) CHECK(16 * attn5_nba(shape) <= kA5MaxStage && 16 * attn5_nbv(shape) <= kA5MaxStage);
    CHECK(attn5_shape(1) == 2 && attn5_shape(736) == 2 && attn5_shape(737) == 1 && attn5_shape(1104) == 1 && attn5_shape(1105) == 0 && attn5_shape(2048) == 0);
    CHECK(8 * attn5_blocks(0, 2048, attn5_rt(attn5_shape(2048))) <= 188);   // one wave for the chunk of 2,048 rows
    CHECK(attn5_ok(16384, 2048, 1024, 1024, 1024) && attn5_ok(0, 1, 16, 1, 96));
    CHECK(!attn5_ok(16384, 2048, 0, 1024, 20000) && !attn5_ok(16384, 2048, 1024, 0, 1024) && !attn5_ok(16384, 2048, 1024, 1024, 95) &&
          !attn5_ok(16384, 2048, 1024, 1024, (int64_t{1} << 30) + 1) && !attn5_ok(-1, 8, 1024, 1024, 1024) && !attn5_ok(0, 0, 1024, 1024, 1024) &&
          !attn5_ok((int64_t{1} << 30) - 8, 8, 1024, 1024, 1024));
    // The reason why a call does not run on the kernel, in the order of the tests.
    CHECK(n8_skip_reason(true, true, false, 0, 16384, 2048, 1024, 1024, 1024) == -1);
    CHECK(n8_skip_reason(false, true, false, 0, 16384, 2048, 1024, 1024, 1024) == kN8Switch);
    CHECK(n8_skip_reason(true, false, false, 0, 16384, 2048, 1024, 1024, 1024) == kN8Switch);
    CHECK(n8_skip_reason(true, true, true, 0, 16384, 2048, 1024, 1024, 1024) == kN8Switch);
    CHECK(n8_skip_reason(true, true, false, 12, 16384, 2048, 1024, 1024, 1024) == kN8Switch);
    CHECK(n8_skip_reason(true, true, false, 0, 16384, 2048, 0, 1024, 20000) == kN8Global);
    CHECK(n8_skip_reason(true, true, false, 0, 16384, 2048, 1024, 1024, 64) == kN8Shape);
    N8Counters c;
    c.calls = 40;
    c.launches = 41;
    c.skip[kN8Switch] = 1;
    c.skip[kN8Global] = 8;
    c.skip[kN8Shape] = 3;
    CHECK(n8_counters_json(true, -1, c) ==
          "{\"mx_n8_stats\": 1, \"on\": 1, \"shape\": -1, \"calls\": 40, \"launches\": 41, \"fallback_switch\": 1, \"fallback_global\": 8, "
          "\"fallback_shape\": 3}");
    CHECK(n8_counters_json(false, 2, N8Counters{}).find("\"on\": 0, \"shape\": 2, \"calls\": 0") != std::string::npos);
}

// The lean arithmetic of a near block against the helpers of the reference kernel, value by value.
void test_arith() {
    const float scaling = 1.0f / std::sqrt(128.0f);
    const float inf = INFINITY, nan = bits_to_f32(0x7fc01234u);
    // a5_logits and a5_logits_any: plain values, zeros, infinities, a NaN in a dot or in a relative term,
    // infinity - infinity in the add, a scaling that is not usable.
    bool logit_same = true, any_same = true;
    int64_t rule_count = 0, slow_count = 0;
    for (int i = 0; i < 600000; ++i) {
        float d[4], lf[4], la[4];
        uint16_t r[2][4];   // r[row][3 - key]: the helpers read r[-key] from the last element
        for (float& x : d) x = (i % 3 == 0) ? bits_to_f32(rnd32()) : rndf(40.0f);
        for (auto& row : r)
            for (uint16_t& x : row) x = (i % 5 == 0) ? static_cast<uint16_t>(rnd32()) : rnd_bf16(4.0f);
        if (i % 97 == 1) d[rnd32() % 4] = inf;
        if (i % 97 == 2) d[rnd32() % 4] = -inf;
        if (i % 97 == 3) {
            d[0] = inf;
            r[0][3] = 0xff80u;   // infinity - infinity in the add: a NaN logit
        }
        if (i % 97 == 4) d[rnd32() % 4] = nan;
        if (i % 97 == 5) r[rnd32() % 2][3 - rnd32() % 2] = 0x7fc1u;
        if (i % 97 == 6) r[rnd32() % 2][3 - rnd32() % 2] = 0x7f80u;
        if (i % 97 == 7) d[rnd32() % 4] = -0.0f;
        const float sc = (i % 1001 == 7) ? inf : ((i % 1001 == 8) ? 0.0f : ((i % 1001 == 9) ? -scaling : ((i % 1001 == 10) ? nan : scaling)));
        const bool ok = sc > 0.0f && sc < INFINITY;
        const bool rule = mxn::a5_logits(d, sc, ok, &r[0][3], &r[1][3], lf);
        mxn::a5_logits_any(d, sc, ok, &r[0][3], &r[1][3], la);
        bool want_nan = false;
        for (int v = 0; v < 4; ++v) {
            const uint16_t want = mxk::attn2_logit(d[v], sc, true, r[v >> 1][3 - (v & 1)]);
            want_nan = want_nan || is_nan16(want) || d[v] != d[v];
            if (rule) logit_same = logit_same && f32_to_bits(lf[v]) == (static_cast<uint32_t>(want) << 16);
            // The slow path gives the bits of the helper also for a NaN.
            any_same = any_same && f32_to_bits(la[v]) == (static_cast<uint32_t>(want) << 16);
        }
        logit_same = logit_same && !(rule && (want_nan || !ok));   // the rule never holds for a NaN or a scaling that is not usable
        if (rule) ++rule_count;
        else ++slow_count;
    }
    CHECK(logit_same);
    CHECK(any_same);
    CHECK(rule_count > 400000 && slow_count > 1000);
    // a5_max, a5_probs and (with one lane alone) the expf terms of a5_sum against the helpers of the reference kernel.
    bool max_same = true, probs_same = true;
    for (int i = 0; i < 400000; ++i) {
        float acc[2][4], m[2], S[2], rs[2];
        uint16_t r[2][16];   // r[row][15 - k]: the relative term of key k of the block (k = 8 half + n)
        for (auto& h : acc)
            for (float& x : h) x = rndf(30.0f);
        for (auto& row : r)
            for (uint16_t& x : row) x = rnd_bf16(4.0f);
        if (i % 53 == 1) acc[rnd32() % 2][rnd32() % 4] = nan;
        if (i % 53 == 2) acc[rnd32() % 2][rnd32() % 4] = inf;
        if (i % 53 == 3) acc[rnd32() % 2][rnd32() % 4] = -inf;
        if (i % 53 == 4) r[rnd32() % 2][15 - (8 * (rnd32() % 2) + rnd32() % 2)] = 0x7fc1u;
        if (i % 53 == 5) r[rnd32() % 2][15 - (8 * (rnd32() % 2) + rnd32() % 2)] = 0xff80u;
        for (int row = 0; row < 2; ++row) {
            m[row] = bf16_to_f32(f32_to_bf16(2.7f + rndf(1.0f)));
            S[row] = 1.0f + (rndf(1.0f) + 1.0f) * 50.0f;
            if (i % 211 == 5) S[row] = nan;
            if (i % 211 == 6) S[row] = 0.0f;
            rs[row] = mxn::a4_recip(S[row]);
        }
        uint32_t pa[4];
        mxn::a5_probs(acc, scaling, true, &r[0][15], &r[1][15], m, S, rs, pa);
        float lmax[2] = {-INFINITY, -INFINITY}, wmax[2] = {-INFINITY, -INFINITY};
        mxn::a5_max(acc, scaling, true, &r[0][15], &r[1][15], lmax);
        for (int half = 0; half < 2; ++half)
            for (int row = 0; row < 2; ++row) {
                uint32_t w[2];
                for (int n = 0; n < 2; ++n) {
                    const uint16_t l = mxk::attn2_logit(acc[half][2 * row + n], scaling, true, r[row][15 - (8 * half + n)]);
                    wmax[row] = fmaxf(wmax[row], bf16_to_f32(l));
                    w[n] = mxk::attn2_prob(l, m[row], S[row]);
                }
                const uint32_t got = pa[2 * half + row];
                const bool n0 = is_nan16(w[0]), n1 = is_nan16(w[1]);   // a NaN: compared as a NaN of any bits
                probs_same = probs_same && n0 == is_nan16(got & 0xffffu) && n1 == is_nan16(got >> 16) && (n0 || (got & 0xffffu) == w[0]) &&
                             (n1 || (got >> 16) == w[1]);
            }
        // The maximum: the same value (the sign of a zero maximum can differ, as in k_fast_attn3r).
        for (int row = 0; row < 2; ++row) max_same = max_same && (lmax[row] == wmax[row]);
    }
    CHECK(probs_same);
    CHECK(max_same);
}

void test_chunks() {
    // One KV group, window 128 = extent, a ring of window - 1 slots.
    {
        Seq s(420, 1, 128, 128, 127);
        chunk_case(s, 270, 100);        // two CTAs of 96 positions, the second with one live tile of 4 rows; each shape
        chunk_case(s, 203, 7);          // a chunk start that is not on the grid of 16 positions, fewer rows than one tile
        chunk_case(s, 0, 50);           // the start of a sequence: no cache key, no window edge
        chunk_case(s, 100, 60);         // the rows 127 and 128: the first row with a window edge
        chunk_case(s, 256, 96, 1 | 8);  // one full CTA of 96 positions on the grid
        chunk_case(s, 131, 150, 1 | 8); // the chunk has more rows than the ring has slots
    }
    // Two KV groups; a window that is not a multiple of 16; an extent below the window (keys with no relative term
    // in a local layer: general blocks); a ring with more slots than the window.
    {
        Seq s(300, 2, 112, 64, 150);
        chunk_case(s, 150, 40);
        chunk_case(s, 37, 90, 1 | 4 | 8);
    }
    // An extent above the window, a ring of exactly `window` slots.
    {
        Seq s(330, 1, 128, 200, 128);
        chunk_case(s, 190, 70, 1 | 2 | 8);
        chunk_case(s, 129, 33, 4);
    }
    // A small window (each block of a tile is general or near in turn) and a capacity above the positions (no wrap).
    {
        Seq s(260, 1, 48, 48, 400);
        chunk_case(s, 97, 110);
    }
    // The window, the extent and the ring of the model (1,024 each): 63 near blocks per tile, a chunk start off the
    // grid, a ring that is full, the two shapes with CTAs of 96 positions.
    {
        Seq s(2150, 1, 1024, 1024, 1024);
        chunk_case(s, 2043, 100, 1 | 8);
    }
    // Values that are not finite: an infinity and a NaN in keys of the cache and of the chunk, a NaN and an
    // infinity in relative terms, an infinity in one query: the helpers of the reference kernel run for these
    // tiles and rows.
    {
        Seq s(330, 1, 128, 128, 127);
        s.K.p()[static_cast<size_t>(137) * 128 + 5] = 0x7f80u;
        s.K.p()[static_cast<size_t>(190) * 128 + 77] = 0x7fc1u;
        s.K.p()[static_cast<size_t>(245) * 128 + 3] = 0xff80u;
        s.rel.p()[(static_cast<size_t>(250) * 3 + 2) * 128 + 40] = 0x7fc1u;
        s.rel.p()[(static_cast<size_t>(251) * 3 + 0) * 128 + 17] = 0x7f80u;
        s.q.p()[(static_cast<size_t>(262) * 3 + 1) * 128 + 9] = 0x7f80u;
        chunk_case(s, 240, 40, 1 | 4 | 8, true);
    }
    // A relative term of -infinity for one key of each row (no NaN: a logit of -infinity, e = 0): the output is
    // finite and must have the bits of the reference kernel.
    {
        Seq s(330, 1, 128, 128, 127);
        for (size_t r = 0; r < static_cast<size_t>(330) * 3; ++r) s.rel.p()[r * 128 + 30 + r % 50] = 0xff80u;
        chunk_case(s, 240, 40, 1 | 8);
    }
}

// The measurement stops of the kernel (abl 1 and 2: no output) end with no write.
void test_abl() {
    Seq s(200, 1, 128, 128, 127);
    Buf16 kcache(static_cast<size_t>(s.cap) * 128, 1.0f), vcache(static_cast<size_t>(s.cap) * 128, 2.0f), out(static_cast<size_t>(20) * 3 * 128);
    mxk::AttnArgs a{};
    a.q = s.q.p();
    a.rel = s.rel.p();
    a.gate = s.gate.p();
    a.sink = s.sink.p();
    a.kc = s.K.p();
    a.vc = s.V.p();
    a.kcache = kcache.p();
    a.vcache = vcache.p();
    a.out = out.p();
    a.pos0 = 0;
    a.cap = s.cap;
    a.window = s.window;
    a.extent = s.extent;
    a.H = 3;
    a.KH = 1;
    a.scaling = 1.0f / std::sqrt(128.0f);
    for (int abl = 1; abl <= 2; ++abl) {
        std::memset(out.p(), 0xff, out.n * 2);
        const mxn::FastAttn5Args p{a, 20, abl};
        launch5(p, 2);
        bool untouched = true;
        for (size_t i = 0; i < out.n; ++i) untouched = untouched && out.p()[i] == 0xffffu;
        CHECK(untouched);
    }
}

}  // namespace

int main() {
    test_switches();
    test_rules();
    test_arith();
    test_chunks();
    test_abl();
    return test_result("fast_attn5_emu");
}
