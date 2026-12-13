// Host test of definition 3 of the attention numerics (node A3; docs/ARCHITECTURE.md section 4.2) with the CUDA
// emulation (tests/cpp/cuda_emu.hpp):
//   - the reference kernels mxk::k_attn_v3 and mxk::k_attn_v3_round (kernels/attn_v3.cuh) against a scalar model of
//     the definition that is written in this file, statement by statement, bit for bit;
//   - the far kernel mxn::k_fast_attn_v3f (kernels/fast_attn_v3.cuh) with mxk::k_attn_v3 or with the tile kernel
//     mxn::k_fast_attn_v3t for the other keys, and the tile kernel for all keys, against mxk::k_attn_v3 for all
//     keys, bit for bit;
//   - the host rules of src/engine/attn_v3.hpp.
// What this test can show: index maps, the stage layouts, the order of the statements, the state that goes from
// the far kernel to the next kernel. All kernels use the host math library and the instruction model of the
// emulation (FP32 products added in ascending k), so the test does not show the bits of the card. The card check
// is tests/cpp/test_attn_v3_card.cpp and the compare mode of the engine (MX_FAST_CHECK=1).
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/attn_v3.hpp"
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
#include "kernels/attn_v3.cuh"
#include "kernels/fast_attn_v3.cuh"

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
// BF16 values at a 16-byte address.
struct Buf16 {
    std::vector<uint4> store;
    size_t n = 0;
    explicit Buf16(size_t elems = 0, float scale = 0.0f) : store(elems / 8 + 1), n(elems) {
        for (size_t i = 0; i < n; ++i) p()[i] = scale > 0.0f ? rnd_bf16(scale) : static_cast<uint16_t>(0);
    }
    uint16_t* p() { return reinterpret_cast<uint16_t*>(store.data()); }
};

float sig(float x) { return 1.0f / (1.0f + expf(-x)); }

// The definition of docs/ARCHITECTURE.md section 4.2 for one (query, head), as scalar statements. The products
// use the instruction model of the emulation (mx_emu::dot_step, ascending index, the accumulator as the start).
// key(j), val(j): the 128 BF16 values of key position j for the key group of the head.
// model_state: the state (m, l, 128 accumulators) after the blocks that start below key_end.
struct State {
    float m = -INFINITY, l = 0.0f, acc[128];
    State() {
        for (float& x : acc) x = 0.0f;
    }
};
using KeyFn = std::function<const uint16_t*(int64_t)>;
State model_state(const uint16_t* q, const uint16_t* rel, int64_t pos, int window, int extent, float scaling, const KeyFn& key, const KeyFn& val,
                  int64_t key_end) {
    const int64_t lo = key_range(pos, window).lo;
    State st;
    float& m = st.m;
    float& l = st.l;
    float* const acc = st.acc;
    for (int64_t j0 = lo / 16 * 16; j0 <= pos && j0 < key_end; j0 += 16) {
        float s[16], e[16];
        bool valid[16];
        uint16_t p[16];
        float mb = -INFINITY;
        for (int i = 0; i < 16; ++i) {
            const int64_t j = j0 + i;
            valid[i] = j >= lo && j <= pos;
            s[i] = 0.0f;
            if (!valid[i]) continue;
            float dot = 0.0f;
            const uint16_t* k = key(j);
            for (int d = 0; d < 128; ++d) dot = mx_emu::dot_step(dot, bf16_to_f32(q[d]), bf16_to_f32(k[d]));
            float x = dot * scaling;
            if (pos - j < extent) x = x + bf16_to_f32(rel[pos - j]);
            s[i] = x;
            mb = fmaxf(mb, x);
        }
        if (mb > m) {
            const float alpha = expf(m - mb);
            l = l * alpha;
            for (int d = 0; d < 128; ++d) acc[d] = acc[d] * alpha;
            m = mb;
        }
        for (int i = 0; i < 16; ++i) e[i] = valid[i] ? expf(s[i] - m) : 0.0f;
        const float u0 = (e[0] + e[1]) + (e[8] + e[9]), u1 = (e[2] + e[3]) + (e[10] + e[11]);
        const float u2 = (e[4] + e[5]) + (e[12] + e[13]), u3 = (e[6] + e[7]) + (e[14] + e[15]);
        l = l + ((u0 + u1) + (u2 + u3));
        for (int i = 0; i < 16; ++i) p[i] = f32_to_bf16(e[i]);
        for (int d = 0; d < 128; ++d) {
            float x = acc[d];
            for (int i = 0; i < 16; ++i) x = mx_emu::dot_step(x, bf16_to_f32(p[i]), valid[i] ? bf16_to_f32(val(j0 + i)[d]) : 0.0f);
            acc[d] = x;
        }
    }
    return st;
}
void model_query(const uint16_t* q, const uint16_t* rel, const uint16_t* gate, uint16_t sink, int64_t pos, int window, int extent, float scaling,
                 const KeyFn& key, const KeyFn& val, uint16_t* out) {
    const State st = model_state(q, rel, pos, window, extent, scaling, key, val, pos + 1);
    const float lse = st.m + logf(st.l);
    for (int d = 0; d < 128; ++d) {
        float res = (st.acc[d] / st.l) * sig(bf16_to_f32(gate[d]));
        res = res * sig(lse - bf16_to_f32(sink));
        out[d] = f32_to_bf16(res);
    }
}

// The state buffers of a launch (ms: m and l; oacc: 128 accumulators per (row, head)) against the model, in FP32
// bits. A zero m can have another sign (kernels/fast_attn_v3.cuh); all other values must have the same bits.
bool same_state(const std::vector<State>& want, const std::vector<float>& ms, const std::vector<float>& oacc, const char* what) {
    size_t bad_m = 0, bad_l = 0, bad_acc = 0;
    for (size_t r = 0; r < want.size(); ++r) {
        bad_m += !(ms[2 * r] == want[r].m);
        bad_l += f32_to_bits(ms[2 * r + 1]) != f32_to_bits(want[r].l);
        for (int d = 0; d < 128; ++d) bad_acc += f32_to_bits(oacc[r * 128 + static_cast<size_t>(d)]) != f32_to_bits(want[r].acc[d]);
    }
    if (bad_m + bad_l + bad_acc) std::fprintf(stderr, "%s: state differs: m %zu, l %zu of %zu rows; accumulators %zu of %zu\n", what, bad_m, bad_l, want.size(), bad_acc, want.size() * 128);
    return bad_m + bad_l + bad_acc == 0;
}

bool same_bits(const uint16_t* got, const uint16_t* want, size_t n, const char* what) {
    size_t cnt = 0, first = 0;
    for (size_t i = n; i-- > 0;)
        if (got[i] != want[i]) {
            ++cnt;
            first = i;
        }
    if (cnt) std::fprintf(stderr, "%s: %zu of %zu values differ, first at %zu (got %04x, want %04x)\n", what, cnt, n, first, got[first], want[first]);
    return cnt == 0;
}

// One stream: keys and values of the positions 0 .. N - 1, and the query inputs of each position.
struct Seq {
    int N, KH, H, extent;
    Buf16 q, rel, gate, sink, K, V;
    Seq(int n, int kh, int extent_)
        : N(n), KH(kh), H(3 * kh), extent(extent_), q(static_cast<size_t>(n) * H * 128, 1.0f), rel(static_cast<size_t>(n) * H * extent_, 2.0f),
          gate(static_cast<size_t>(n) * H * 128, 3.0f), sink(static_cast<size_t>(n) * H, 3.0f), K(static_cast<size_t>(n) * kh * 128, 1.0f),
          V(static_cast<size_t>(n) * kh * 128, 2.0f) {}
    // The model output of the rows pos0 .. pos0 + T - 1.
    std::vector<uint16_t> model(int64_t pos0, int T, int window, float scaling) {
        std::vector<uint16_t> out(static_cast<size_t>(T) * H * 128);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                const int64_t pos = pos0 + t, row = pos * H + h;
                const int g = h / 3;
                model_query(q.p() + row * 128, rel.p() + row * extent, gate.p() + row * 128, sink.p()[row], pos, window, extent, scaling,
                            [&](int64_t j) { return K.p() + (j * KH + g) * 128; }, [&](int64_t j) { return V.p() + (j * KH + g) * 128; },
                            out.data() + (static_cast<size_t>(t) * H + h) * 128);
            }
        return out;
    }
    // The model state of the rows pos0 .. pos0 + T - 1 after the blocks below key_end (row = chunk row * H + head).
    std::vector<State> states(int64_t pos0, int T, int window, float scaling, int64_t key_end) {
        std::vector<State> out(static_cast<size_t>(T) * H);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h) {
                const int64_t pos = pos0 + t, row = pos * H + h;
                const int g = h / 3;
                out[static_cast<size_t>(t) * H + h] =
                    model_state(q.p() + row * 128, rel.p() + row * extent, pos, window, extent, scaling, [&](int64_t j) { return K.p() + (j * KH + g) * 128; },
                                [&](int64_t j) { return V.p() + (j * KH + g) * 128; }, key_end < 0 ? pos + 1 : key_end);
            }
        return out;
    }
};

// The cache of a stream before a chunk at pos0: slot j mod cap holds position j (the last writer wins); the other
// slots hold stale values.
struct Cache {
    Buf16 k, v;
    Cache(Seq& s, int64_t pos0, int64_t cap) : k(static_cast<size_t>(cap) * s.KH * 128, 1.0f), v(static_cast<size_t>(cap) * s.KH * 128, 2.0f) {
        for (int64_t j = 0; j < pos0; ++j) {
            std::memcpy(k.p() + cache_slot(j, cap) * s.KH * 128, s.K.p() + j * s.KH * 128, static_cast<size_t>(s.KH) * 256);
            std::memcpy(v.p() + cache_slot(j, cap) * s.KH * 128, s.V.p() + j * s.KH * 128, static_cast<size_t>(s.KH) * 256);
        }
    }
};

mxk::AttnArgs chunk_args(Seq& s, Cache& c, int64_t pos0, int window, int64_t cap, uint16_t* out) {
    mxk::AttnArgs a{};
    a.q = s.q.p() + pos0 * s.H * 128;
    a.rel = s.rel.p() + pos0 * s.H * s.extent;
    a.gate = s.gate.p() + pos0 * s.H * 128;
    a.sink = s.sink.p() + pos0 * s.H;
    a.kc = s.K.p() + pos0 * s.KH * 128;
    a.vc = s.V.p() + pos0 * s.KH * 128;
    a.kcache = c.k.p();
    a.vcache = c.v.p();
    a.scratch = nullptr;   // definition 3 has no key scratch
    a.out = out;
    a.pos0 = pos0;
    a.cap = cap;
    a.maxkeys = 0;
    a.window = window;
    a.extent = s.extent;
    a.H = s.H;
    a.KH = s.KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    return a;
}

// The reference kernel for a chunk against the model.
void ref_chunk_case(Seq& s, int64_t pos0, int T, int window, int64_t cap) {
    Cache c(s, pos0, cap);
    Buf16 out(static_cast<size_t>(T) * s.H * 128);
    std::memset(out.p(), 0xff, out.n * 2);
    const mxk::AttnArgs a = chunk_args(s, c, pos0, window, cap, out.p());
    const mxk::Attn3Start none{nullptr, nullptr, 0};
    mx_emu::launch(dim3(static_cast<unsigned>(s.H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v3(a, none); });
    const std::vector<uint16_t> want = s.model(pos0, T, window, a.scaling);
    char what[96];
    std::snprintf(what, sizeof(what), "k_attn_v3 pos0=%lld T=%d window=%d cap=%lld", static_cast<long long>(pos0), T, window, static_cast<long long>(cap));
    CHECK(same_bits(out.p(), want.data(), out.n, what));
    // The tile kernel for all keys of the same chunk.
    CHECK(attn_v3_tile_ok(pos0, T, window, s.extent, cap, true));
    Buf16 out2(static_cast<size_t>(T) * s.H * 128);
    std::memset(out2.p(), 0xff, out2.n * 2);
    mxk::AttnArgs b = a;
    b.out = out2.p();
    const mxn::FastAttn4Args p{b, nullptr, nullptr, T, 0, 0};
    mx_emu::launch(dim3(static_cast<unsigned>(s.KH), static_cast<unsigned>(attn_v3_tiles(T))), 96, [&] { mxn::k_fast_attn_v3t(p); });
    std::snprintf(what, sizeof(what), "k_fast_attn_v3t pos0=%lld T=%d window=%d cap=%lld", static_cast<long long>(pos0), T, window, static_cast<long long>(cap));
    CHECK(same_bits(out2.p(), want.data(), out2.n, what));
    // The FP32 state of the tile kernel after the last block of each row (its test mode) against the model: the
    // BF16 output hides most differences of one FP32 step (a sum order), the state does not.
    std::vector<float> ms(2 * static_cast<size_t>(T) * s.H, 77.0f), oacc(static_cast<size_t>(T) * s.H * 128, 77.0f);
    const mxn::FastAttn4Args ps{b, ms.data(), oacc.data(), T, 0, 32};
    mx_emu::launch(dim3(static_cast<unsigned>(s.KH), static_cast<unsigned>(attn_v3_tiles(T))), 96, [&] { mxn::k_fast_attn_v3t(ps); });
    std::snprintf(what, sizeof(what), "k_fast_attn_v3t state pos0=%lld T=%d window=%d", static_cast<long long>(pos0), T, window);
    CHECK(same_state(s.states(pos0, T, window, a.scaling, -1), ms, oacc, what));
}

void far_launch(const mxn::FastAttn4Args& p, int rt) {
    const dim3 grid(static_cast<unsigned>(p.a.KH), static_cast<unsigned>(attn4_blocks(p.rows, rt)));
    const unsigned thr = static_cast<unsigned>(96 * rt);
    if (rt == 6) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn_v3f<6, kAv3Nbk>(p); });
    else if (rt == 3) mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn_v3f<3, kAv3Nbk>(p); });
    else mx_emu::launch(grid, thr, [&] { mxn::k_fast_attn_v3f<2, kAv3Nbk>(p); });
}

// A chunk of a global layer: the far kernel on nfar keys and the reference kernel from its state, against the
// reference kernel for all keys (and against the model when with_model).
void far_case(Seq& s, int64_t pos0, int T, int64_t nfar, int rt, bool with_model) {
    const int64_t cap = s.N + 16;
    Cache c(s, pos0, cap);
    Buf16 want(static_cast<size_t>(T) * s.H * 128), out(static_cast<size_t>(T) * s.H * 128);
    mxk::AttnArgs a = chunk_args(s, c, pos0, 0, cap, want.p());
    const mxk::Attn3Start none{nullptr, nullptr, 0};
    mx_emu::launch(dim3(static_cast<unsigned>(s.H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v3(a, none); });
    CHECK(attn_v3_far_ok(pos0, T, cap, nfar) && nfar <= pos0 - s.extent + 1);
    std::vector<float> ms(2 * static_cast<size_t>(T) * s.H, 77.0f), oacc(static_cast<size_t>(T) * s.H * 128, 77.0f);   // the far kernel must write each value
    a.out = out.p();
    std::memset(out.p(), 0xff, out.n * 2);
    const mxn::FastAttn4Args p{a, ms.data(), oacc.data(), T, static_cast<int>(nfar), 0};
    far_launch(p, rt);
    bool untouched = true, written = true;
    for (size_t i = 0; i < out.n; ++i) untouched = untouched && out.p()[i] == 0xffffu;
    for (float x : ms) written = written && x != 77.0f;
    CHECK(untouched);   // the far kernel does not write the output
    CHECK(written);
    char what[96];
    std::snprintf(what, sizeof(what), "far state pos0=%lld T=%d nfar=%lld rt=%d", static_cast<long long>(pos0), T, static_cast<long long>(nfar), rt);
    CHECK(same_state(s.states(pos0, T, 0, a.scaling, nfar), ms, oacc, what));   // FP32 bits of m, l and the accumulators
    const mxk::Attn3Start st{ms.data(), oacc.data(), nfar};
    mx_emu::launch(dim3(static_cast<unsigned>(s.H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v3(a, st); });
    std::snprintf(what, sizeof(what), "far pos0=%lld T=%d nfar=%lld rt=%d", static_cast<long long>(pos0), T, static_cast<long long>(nfar), rt);
    CHECK(same_bits(out.p(), want.p(), out.n, what));
    // The tile kernel from the state of the far kernel.
    std::memset(out.p(), 0xff, out.n * 2);
    mx_emu::launch(dim3(static_cast<unsigned>(s.KH), static_cast<unsigned>(attn_v3_tiles(T))), 96, [&] { mxn::k_fast_attn_v3t(p); });
    std::snprintf(what, sizeof(what), "far + tile pos0=%lld T=%d nfar=%lld rt=%d", static_cast<long long>(pos0), T, static_cast<long long>(nfar), rt);
    CHECK(same_bits(out.p(), want.p(), out.n, what));
    if (with_model) {
        // The FP32 state after all keys: the tile kernel from the state of the far kernel (test mode), against the
        // model. The test mode writes the state to the buffers that it reads (each lane reads at its start and
        // writes at its end, and the lanes of a warp go on in step).
        mxn::FastAttn4Args pst = p;
        pst.abl = 32;
        mx_emu::launch(dim3(static_cast<unsigned>(s.KH), static_cast<unsigned>(attn_v3_tiles(T))), 96, [&] { mxn::k_fast_attn_v3t(pst); });
        CHECK(same_state(s.states(pos0, T, 0, a.scaling, -1), ms, oacc, "far + tile state"));
    }
    if (with_model) {
        const std::vector<uint16_t> mod = s.model(pos0, T, 0, a.scaling);
        CHECK(same_bits(want.p(), mod.data(), out.n, "k_attn_v3 (far case) against the model"));
    }
}

// A value that the compiler cannot fold: the rule functions are constexpr, and a call with constant arguments is
// evaluated at compile time (correct, but a coverage tool then counts no execution of their lines).
template <class T>
T rt(T v) {
    volatile T x = v;
    return x;
}

void test_rules() {
    // Each branch of the rule functions with run-time arguments.
    CHECK(attn_def_valid(rt(1)) && attn_def_valid(rt(3)) && !attn_def_valid(rt(0)) && !attn_def_valid(rt(4)));
    CHECK(attn_v3_rt(rt<int64_t>(2048)) == 6 && attn_v3_rt(rt<int64_t>(1000)) == 3 && attn_v3_rt(rt<int64_t>(16)) == 2 && attn_v3_tiles(rt<int64_t>(33)) == 3);
    CHECK(attn_v3_far_keys(rt<int64_t>(17408), rt(0), rt(1024)) == 16368 && attn_v3_far_keys(rt<int64_t>(17408), rt(1024), rt(1024)) == 0 &&
          attn_v3_far_keys(rt<int64_t>(2048), rt(0), rt(1024)) == 0 && attn_v3_far_keys(rt<int64_t>(30), rt(0), rt(8), rt<int64_t>(16), rt(48)) == 0);
    CHECK(attn_v3_far_ok(rt<int64_t>(17408), rt<int64_t>(2048), rt<int64_t>(19456), rt<int64_t>(16368)) &&
          !attn_v3_far_ok(rt<int64_t>(17408), rt<int64_t>(2048), rt<int64_t>(19456), rt<int64_t>(100)));
    CHECK(attn_v3_tile_ok(rt<int64_t>(0), rt<int64_t>(2048), rt(0), rt(1024), rt<int64_t>(2048), rt(true)) &&
          attn_v3_tile_ok(rt<int64_t>(5000), rt<int64_t>(1), rt(1024), rt(1024), rt<int64_t>(1023), rt(true)) &&
          !attn_v3_tile_ok(rt<int64_t>(300), rt<int64_t>(8), rt(0), rt(1024), rt<int64_t>(256), rt(true)) &&
          !attn_v3_tile_ok(rt<int64_t>(0), rt<int64_t>(8), rt(0), rt(1024), rt<int64_t>(64), rt(false)));
    {
        struct Case {
            bool a3, fast;
            int window;
            int64_t pos0, cap;
            bool heads, aligned;
            int want;
        };
        const Case cases[] = {{false, true, 0, 17408, 19456, true, true, kAv3SkipSwitch}, {true, false, 0, 17408, 19456, true, true, kAv3SkipRef},
                              {true, true, 1024, 17408, 19456, true, true, kAv3SkipLocal}, {true, true, 0, 2048, 19456, true, true, kAv3SkipNoFar},
                              {true, true, 0, 17408, 19456, false, true, kAv3SkipShape},  {true, true, 0, 17408, 17000, true, true, kAv3SkipShape},
                              {true, true, 0, 17408, 19456, true, false, kAv3SkipAlign},  {true, true, 0, 17408, 19456, true, true, kAv3Run}};
        bool all = true;
        for (const Case& c : cases)
            all = all && attn_v3_far_skip(rt(c.a3), rt(c.fast), rt(c.window), rt(1024), rt(c.pos0), rt<int64_t>(2048), rt(c.cap), rt(c.heads), rt(c.aligned)) == c.want;
        CHECK(all);
    }
    CHECK(attn_def_valid(1) && attn_def_valid(2) && attn_def_valid(3) && !attn_def_valid(0) && !attn_def_valid(4) && !attn_def_valid(-1));
    CHECK(kAv3Grid == 48 && kAv3Grid == 16 * kAv3Nbk);
    CHECK(attn_v3_rt(1) == 2 && attn_v3_rt(736) == 2 && attn_v3_rt(737) == 3 && attn_v3_rt(1104) == 3 && attn_v3_rt(1105) == 6 && attn_v3_rt(2048) == 6);
    CHECK(attn4_smem(3, 6, kAv3Nbk) == 98304 && attn4_smem(3, 2, kAv3Nbk) == 49152 && attn4_smem(3, 3, kAv3Nbk) == 61440);
    CHECK(attn_v3_far_keys(17408, 0, 1024) == 16368 && attn_v3_far_keys(16384, 0, 1024) == 15360 && attn_v3_far_keys(83000, 0, 1024) == 81936);
    CHECK(attn_v3_far_keys(3071, 0, 1024) == 0 && attn_v3_far_keys(3135, 0, 1024) == 2112);   // below kAv3MinFar: none
    CHECK(attn_v3_far_keys(17408, 1024, 1024) == 0 && attn_v3_far_keys(0, 0, 1024) == 0 && attn_v3_far_keys(500, 0, 1024) == 0);
    CHECK(attn_v3_far_keys(270, 0, 8, 48) == 240 && attn_v3_far_keys(54, 0, 8, 48) == 0 && attn_v3_far_keys(55, 0, 8, 48) == 48);
    CHECK(attn_v3_far_keys(270, 0, 0, 48) == 0 && attn_v3_far_keys(270, 0, 8, 48, 8) == 0 && attn_v3_far_keys(270, 0, 8, 48, 40) == 0);
    CHECK(attn_v3_far_keys(270, 0, 8, 16, 16) == 256 && attn_v3_far_keys(20, 0, 8, 1, 16) == 0);
    CHECK(attn_v3_far_ok(17408, 2048, 19456, 16368) && attn_v3_far_ok(48, 1, 48, 48));
    CHECK(!attn_v3_far_ok(17408, 2048, 19456, 0) && !attn_v3_far_ok(17408, 2048, 19456, 100) && !attn_v3_far_ok(40, 8, 256, 48) &&
          !attn_v3_far_ok(300, 8, 256, 96));
    CHECK(!attn_v3_far_ok(300, 0, 512, 96) && !attn_v3_far_ok(300, 8, (int64_t{1} << 30) + 64, 96) &&
          !attn_v3_far_ok((int64_t{1} << 30) - 8, 8, int64_t{1} << 30, 96) && !attn_v3_far_ok(300, 8, 512, 96, 8) && !attn_v3_far_ok(300, 8, 512, 96, 40));
    CHECK(attn_v3_tiles(1) == 1 && attn_v3_tiles(16) == 1 && attn_v3_tiles(17) == 2 && attn_v3_tiles(2048) == 128);
    CHECK(attn_v3_tile_ok(0, 2048, 0, 1024, 2048, true) && attn_v3_tile_ok(17408, 2048, 0, 1024, 19456, true) && attn_v3_tile_ok(5000, 1, 1024, 1024, 1024, true) &&
          attn_v3_tile_ok(5000, 1, 1024, 1024, 1023, true));
    CHECK(!attn_v3_tile_ok(0, 2048, 0, 1024, 2048, false) && !attn_v3_tile_ok(0, 2048, 0, 0, 2048, true) && !attn_v3_tile_ok(0, 2048, -1, 1024, 2048, true) &&
          !attn_v3_tile_ok(-1, 2048, 0, 1024, 2048, true) && !attn_v3_tile_ok(0, 0, 0, 1024, 2048, true));
    CHECK(!attn_v3_tile_ok((int64_t{1} << 30) - 8, 8, 0, 1024, int64_t{1} << 30, true) && !attn_v3_tile_ok(0, 8, 0, 1024, 0, true) &&
          !attn_v3_tile_ok(0, 8, 0, 1024, (int64_t{1} << 30) + 1, true) && !attn_v3_tile_ok(300, 8, 0, 1024, 256, true) &&
          !attn_v3_tile_ok(5000, 8, 1024, 1024, 1022, true));
    // The reason for no far kernel, in the order of the tests.
    CHECK(attn_v3_far_skip(false, true, 0, 1024, 17408, 2048, 19456, true, true) == kAv3SkipSwitch);
    CHECK(attn_v3_far_skip(true, false, 0, 1024, 17408, 2048, 19456, true, true) == kAv3SkipRef);
    CHECK(attn_v3_far_skip(true, true, 1024, 1024, 17408, 2048, 19456, true, true) == kAv3SkipLocal);
    CHECK(attn_v3_far_skip(true, true, 0, 1024, 2048, 2048, 19456, true, true) == kAv3SkipNoFar);
    CHECK(attn_v3_far_skip(true, true, 0, 1024, 17408, 2048, 19456, false, true) == kAv3SkipShape);
    CHECK(attn_v3_far_skip(true, true, 0, 1024, 17408, 2048, 17000, true, true) == kAv3SkipShape);
    CHECK(attn_v3_far_skip(true, true, 0, 1024, 17408, 2048, 19456, true, false) == kAv3SkipAlign);
    CHECK(attn_v3_far_skip(true, true, 0, 1024, 17408, 2048, 19456, true, true) == kAv3Run);
    CHECK(std::string(attn_v3_skip_name(kAv3SkipSwitch)) == "skip_switch" && std::string(attn_v3_skip_name(kAv3SkipAlign)) == "skip_align" &&
          std::string(attn_v3_skip_name(-1)) == "?" && std::string(attn_v3_skip_name(kAv3SkipCount)) == "?");
    // The switch.
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    CHECK(read_a3_switch(get));
    env["MX_A3"] = "";
    CHECK(read_a3_switch(get));
    env["MX_A3"] = "0";
    CHECK(!read_a3_switch(get));
    env["MX_A3"] = "1";
    CHECK(read_a3_switch(get));
    for (const char* bad : {"2", "on", "01", "1 "}) {
        env["MX_A3"] = bad;
        CHECK_THROWS(read_a3_switch(get));
    }
    // The counter line.
    Av3Counters c;
    c.calls = 48;
    c.far_calls = 8;
    c.tile_calls = 48;
    c.round_calls = 3;
    c.launches = 59;
    c.skip[kAv3SkipLocal] = 40;
    c.check_runs = 2;
    CHECK(attn_v3_counters_json(true, c, 0) ==
          "{\"mx_a3_stats\": 1, \"on\": 1, \"calls\": 48, \"far_calls\": 8, \"tile_calls\": 48, \"round_calls\": 3, \"launches\": 59, \"skip_switch\": 0, \"skip_ref\": 0, "
          "\"skip_local\": 40, \"skip_nofar\": 0, \"skip_shape\": 0, \"skip_align\": 0, \"check_runs\": 2, \"check_diffs\": 0}");
    CHECK(attn_v3_counters_json(false, Av3Counters{}, -1).find("\"on\": 0, \"calls\": 0") != std::string::npos);
    CHECK(attn_v3_counters_json(false, Av3Counters{}, -1).find("\"check_diffs\": -1}") != std::string::npos);
}

// The helpers of the definition, value by value.
void test_helpers() {
    CHECK(mxk::attn3_logit(8.0f, 0.5f, false, 0x3f80u) == 4.0f && mxk::attn3_logit(8.0f, 0.5f, true, 0x3f80u) == 5.0f);
    // The logit is NOT rounded to BF16: a product with 24 significant bits stays.
    const float d = bits_to_f32(0x3f800001u);
    CHECK(f32_to_bits(mxk::attn3_logit(d, 1.0f, false, 0)) == 0x3f800001u);
    // The order of the block sum: the places of one lane first. With 2^24 at place 0 and 1 at the places 1, 8 and 9,
    // (2^24 + 1) + (1 + 1) = 2^24 + 2; an ascending sum gives 2^24.
    float e[16] = {};
    e[0] = 16777216.0f;
    e[1] = 1.0f;
    e[8] = 1.0f;
    e[9] = 1.0f;
    CHECK(mxk::attn3_sum16(e) == 16777218.0f);
    // The block step: the first block of a query (m = -infinity), a block with a larger maximum, a block with a
    // smaller maximum, places outside the key range.
    float s[16];
    for (int i = 0; i < 16; ++i) s[i] = -1.0f - static_cast<float>(i);
    float m = -INFINITY, l = 0.0f, alpha = 9.0f;
    uint16_t p[16];
    CHECK(mxk::attn3_block(s, 0xffffu, m, l, alpha, p) && m == -1.0f && alpha == 0.0f && p[0] == 0x3f80u && l > 1.0f && l < 1.6f);
    const float l1 = l;
    s[5] = 1.0f;
    CHECK(mxk::attn3_block(s, 0xffffu, m, l, alpha, p) && m == 1.0f && alpha == expf(-2.0f) && p[5] == 0x3f80u && p[0] == f32_to_bf16(expf(-2.0f)));
    CHECK(l > l1 * alpha + 1.0f && l < l1 * alpha + 1.3f);
    const float l2 = l;
    s[5] = 0.5f;
    CHECK(!mxk::attn3_block(s, 0xffffu, m, l, alpha, p) && m == 1.0f && alpha == 1.0f && p[5] == f32_to_bf16(expf(-0.5f)) && l > l2);
    s[7] = 50.0f;   // not in the key range: no maximum, no sum, p = +0
    const float l3 = l;
    CHECK(!mxk::attn3_block(s, 0x0001u, m, l, alpha, p) && m == 1.0f && p[7] == 0u && p[1] == 0u && p[0] == f32_to_bf16(expf(-2.0f)) &&
          l == l3 + expf(-2.0f));
    // The helpers against the statements of the definition written here again, FP32 bits, random values with a
    // wide range (a changed order of a sum changes the last bit of many of these results).
    {
        bool sum_same = true, block_same = true;
        int64_t ups = 0, order_cases = 0;
        for (int it = 0; it < 200000; ++it) {
            float x[16];
            for (float& v : x) v = expf(rndf(12.0f));
            const float u0 = (x[0] + x[1]) + (x[8] + x[9]), u1 = (x[2] + x[3]) + (x[10] + x[11]);
            const float u2 = (x[4] + x[5]) + (x[12] + x[13]), u3 = (x[6] + x[7]) + (x[14] + x[15]);
            const float want_sum = (u0 + u1) + (u2 + u3);
            sum_same = sum_same && f32_to_bits(mxk::attn3_sum16(x)) == f32_to_bits(want_sum);
            float asc = 0.0f;
            for (float v : x) asc += v;
            order_cases += f32_to_bits(asc) != f32_to_bits(want_sum) || f32_to_bits(((u0 + u1) + u2) + u3) != f32_to_bits(want_sum);
            // One block step from a random state.
            float sv[16];
            for (float& v : sv) v = rndf(9.0f);
            const uint32_t valid = (it % 5 == 0) ? (rnd32() | 1u) & 0xffffu : 0xffffu;
            // The state: the first block of a query; a maximum above each logit (no scaling); a maximum inside the logits.
            const float m0 = (it % 7 == 0) ? -INFINITY : ((it & 1) ? 20.0f + rndf(1.0f) : rndf(9.0f)), l0 = (it % 7 == 0) ? 0.0f : expf(rndf(3.0f));
            float m1 = m0, l1 = l0, alpha1 = 5.0f;
            uint16_t p1[16];
            const bool up1 = mxk::attn3_block(sv, valid, m1, l1, alpha1, p1);
            float mb = -INFINITY;
            for (int i = 0; i < 16; ++i)
                if ((valid >> i) & 1u) mb = fmaxf(mb, sv[i]);
            float m2 = m0, l2 = l0, alpha2 = 1.0f;
            const bool up2 = mb > m2;
            if (up2) {
                alpha2 = expf(m2 - mb);
                l2 = l2 * alpha2;
                m2 = mb;
            }
            float e[16];
            for (int i = 0; i < 16; ++i) e[i] = ((valid >> i) & 1u) ? expf(sv[i] - m2) : 0.0f;
            const float v0 = (e[0] + e[1]) + (e[8] + e[9]), v1 = (e[2] + e[3]) + (e[10] + e[11]);
            const float v2 = (e[4] + e[5]) + (e[12] + e[13]), v3 = (e[6] + e[7]) + (e[14] + e[15]);
            l2 = l2 + ((v0 + v1) + (v2 + v3));
            block_same = block_same && up1 == up2 && f32_to_bits(m1) == f32_to_bits(m2) && f32_to_bits(l1) == f32_to_bits(l2) &&
                         f32_to_bits(alpha1) == f32_to_bits(alpha2);
            for (int i = 0; i < 16; ++i) block_same = block_same && p1[i] == f32_to_bf16(e[i]);
            ups += up1;
        }
        CHECK(sum_same);
        CHECK(block_same);
        CHECK(ups > 60000 && ups < 140000);   // both branches of the maximum
        CHECK(order_cases > 50000);           // the order of the sum is visible in these values
    }
    // The output: one rounding after the two factors.
    const float want = (3.0f / 4.0f) * sig(0.5f) * sig((2.0f + logf(4.0f)) - 1.0f);
    CHECK(mxk::attn3_out(3.0f, 4.0f, 2.0f, f32_to_bf16(0.5f), f32_to_bf16(1.0f)) == f32_to_bf16(want));
}

void test_ref_chunks() {
    Seq s(150, 1, 8);
    ref_chunk_case(s, 0, 21, 0, 160);      // global layer from position 0: the first block of each row, rows in one block
    ref_chunk_case(s, 37, 9, 0, 160);      // a chunk start off the grid
    ref_chunk_case(s, 100, 5, 24, 32);     // local layer, ring cache: the first key of a row is off the grid
    ref_chunk_case(s, 20, 30, 24, 32);     // local layer: rows before and after the first full window
    ref_chunk_case(s, 149, 1, 0, 160);     // one row (a decode step of the single-stream engine)
    Seq s2(70, 2, 24);
    ref_chunk_case(s2, 50, 6, 0, 64);      // two key groups, extent above 16
    ref_chunk_case(s2, 40, 7, 16, 16);     // window = one block
    Seq s3(60, 1, 8);
    ref_chunk_case(s3, 0, 35, 0, 64);      // three tiles of the tile kernel, the last with 3 live rows
    ref_chunk_case(s3, 13, 33, 12, 16);    // window below one block, rows of one tile in three blocks
    // The split into chunks does not change a value: 13 rows as one chunk and as chunks of 5, 7 and 1 rows.
    {
        const float scaling = 1.0f / std::sqrt(128.0f);
        const std::vector<uint16_t> want = s.model(60, 13, 24, scaling);
        std::vector<uint16_t> got(want.size());
        int done = 0;
        for (int T : {5, 7, 1}) {
            Cache c(s, 60 + done, 32);
            const mxk::AttnArgs a = chunk_args(s, c, 60 + done, 24, 32, got.data() + static_cast<size_t>(done) * s.H * 128);
            const mxk::Attn3Start none{nullptr, nullptr, 0};
            mx_emu::launch(dim3(static_cast<unsigned>(s.H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v3(a, none); });
            done += T;
        }
        CHECK(same_bits(got.data(), want.data(), want.size(), "chunks of 5, 7, 1 rows"));
    }
}

// The round kernel: rows of two streams with their own caches. plain: each row is the next position of a stream
// (the key of the row itself is in the round buffer). verify: runs of successive positions of one stream.
void round_case(int window, int64_t cap, bool verify) {
    const int KH = 1, H = 3, extent = 8;
    Seq sa(120, KH, extent), sb(120, KH, extent);
    Seq* streams[2] = {&sa, &sb};
    // The rows: (stream, position, index in the run).
    struct Row {
        int stream;
        int64_t pos;
        int j;
    };
    std::vector<Row> rows;
    const int64_t pa = 77, pb = 101;
    if (verify) {
        for (int j = 0; j < 3; ++j) rows.push_back({0, pa + j, j});
        for (int j = 0; j < 2; ++j) rows.push_back({1, pb + j, j});
        rows.push_back({0, pa + 3, 3});   // not adjacent to its run in this test: a run is adjacent rows, so this is a new run of one row
        rows.back().j = 0;
    } else {
        rows = {{0, pa, 0}, {1, pb, 0}};
    }
    const int T = static_cast<int>(rows.size());
    // One buffer with the two caches. A verify run reads the keys of its rows from the round buffer, so the cache
    // of a stream holds the positions below the first row of its first run; for the last row of stream 0 (a new
    // run at pa + 3) the cache must hold pa .. pa + 2 too: build the cache of stream 0 up to pa + 3 for that row.
    const size_t cache_elems = static_cast<size_t>(cap) * KH * 128;
    Buf16 kcache(3 * cache_elems, 1.0f), vcache(3 * cache_elems, 2.0f);
    auto fill = [&](int slot, Seq& s, int64_t upto) {
        for (int64_t j = 0; j < upto; ++j) {
            std::memcpy(kcache.p() + slot * cache_elems + cache_slot(j, cap) * KH * 128, s.K.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
            std::memcpy(vcache.p() + slot * cache_elems + cache_slot(j, cap) * KH * 128, s.V.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
        }
    };
    fill(0, sa, pa);
    fill(1, sb, pb);
    fill(2, sa, pa + 3);
    Buf16 q(static_cast<size_t>(T) * H * 128), rel(static_cast<size_t>(T) * H * extent), gate(static_cast<size_t>(T) * H * 128), sink(static_cast<size_t>(T) * H);
    Buf16 kc(static_cast<size_t>(T) * KH * 128), vc(static_cast<size_t>(T) * KH * 128), out(static_cast<size_t>(T) * H * 128);
    std::vector<int64_t> row_pos(T), row_off(T);
    std::vector<int32_t> row_j(T);
    for (int t = 0; t < T; ++t) {
        Seq& s = *streams[rows[t].stream];
        const int64_t pos = rows[t].pos;
        std::memcpy(q.p() + static_cast<size_t>(t) * H * 128, s.q.p() + pos * H * 128, static_cast<size_t>(H) * 256);
        std::memcpy(rel.p() + static_cast<size_t>(t) * H * extent, s.rel.p() + pos * H * extent, static_cast<size_t>(H) * extent * 2);
        std::memcpy(gate.p() + static_cast<size_t>(t) * H * 128, s.gate.p() + pos * H * 128, static_cast<size_t>(H) * 256);
        std::memcpy(sink.p() + static_cast<size_t>(t) * H, s.sink.p() + pos * H, static_cast<size_t>(H) * 2);
        std::memcpy(kc.p() + static_cast<size_t>(t) * KH * 128, s.K.p() + pos * KH * 128, static_cast<size_t>(KH) * 256);
        std::memcpy(vc.p() + static_cast<size_t>(t) * KH * 128, s.V.p() + pos * KH * 128, static_cast<size_t>(KH) * 256);
        row_pos[t] = pos;
        const int slot = (verify && t == T - 1) ? 2 : rows[t].stream;
        row_off[t] = static_cast<int64_t>(slot * cache_elems * 2);
        row_j[t] = rows[t].j;
    }
    mxk::AttnArgs a{};
    a.q = q.p();
    a.rel = rel.p();
    a.gate = gate.p();
    a.sink = sink.p();
    a.kc = kc.p();
    a.vc = vc.p();
    a.kcache = kcache.p();
    a.vcache = vcache.p();
    a.out = out.p();
    a.cap = cap;
    a.window = window;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    std::memset(out.p(), 0xff, out.n * 2);
    const int32_t* rj = verify ? row_j.data() : nullptr;
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v3_round(a, row_pos.data(), row_off.data(), rj); });
    std::vector<uint16_t> want(out.n);
    for (int t = 0; t < T; ++t) {
        Seq& s = *streams[rows[t].stream];
        const std::vector<uint16_t> w = s.model(rows[t].pos, 1, window, a.scaling);
        std::memcpy(want.data() + static_cast<size_t>(t) * H * 128, w.data(), w.size() * 2);
    }
    char what[96];
    std::snprintf(what, sizeof(what), "k_attn_v3_round window=%d cap=%lld verify=%d", window, static_cast<long long>(cap), verify ? 1 : 0);
    CHECK(same_bits(out.p(), want.data(), out.n, what));
}

void test_rounds() {
    round_case(0, 128, false);   // decode round, global layer
    round_case(24, 32, false);   // decode round, local layer with a ring
    round_case(0, 128, true);    // verify round, global layer
    round_case(24, 32, true);    // verify round, local layer with a ring
}

void test_far() {
    // One KV group, extent 8.
    {
        Seq s(330, 1, 8);
        // 100 rows at position 200: 192 far keys; CTAs of 96 rows: two CTAs, the second with one live tile of 4 rows.
        far_case(s, 200, 100, attn_v3_far_keys(200, 0, 8, 48), 6, false);
        // A chunk start off the grid, fewer rows than one tile, CTAs of 32 rows; with the model.
        far_case(s, 203, 7, attn_v3_far_keys(203, 0, 8, 48), 2, true);
        // CTAs of 48 rows: two CTAs.
        far_case(s, 270, 50, attn_v3_far_keys(270, 0, 8, 48), 3, false);
        // The far part is smaller than it can be (the next kernel makes blocks with no relative term too).
        far_case(s, 290, 20, 96, 2, false);
    }
    // Rising maxima: the key of position j has the direction of the query with a size that goes up with j, so the
    // running maximum of each row goes up in many blocks and the accumulators are multiplied by alpha many times.
    {
        Seq s(200, 1, 8);
        for (int j = 0; j < 200; ++j)
            for (int d = 0; d < 128; ++d) s.K.p()[static_cast<size_t>(j) * 128 + d] = f32_to_bf16(0.02f * static_cast<float>(j % 97) * ((d % 3) ? 1.0f : -0.5f));
        for (size_t r = 0; r < static_cast<size_t>(200) * 3; ++r)
            for (int d = 0; d < 128; ++d) s.q.p()[r * 128 + d] = f32_to_bf16(((d % 3) ? 1.0f : -0.5f) * (0.5f + 0.01f * static_cast<float>(r % 7)));
        far_case(s, 160, 20, attn_v3_far_keys(160, 0, 8, 48), 2, true);
    }
    // A far key with a dot of -infinity for each row: e = +0 for this key, the output is finite.
    {
        Seq s(200, 1, 8);
        s.K.p()[static_cast<size_t>(21) * 128 + 5] = 0xff80u;
        for (size_t r = 0; r < static_cast<size_t>(200) * 3; ++r) s.q.p()[r * 128 + 5] = f32_to_bf16(0.25f + 0.001f * static_cast<float>(r % 50));
        far_case(s, 140, 20, attn_v3_far_keys(140, 0, 8, 48), 2, true);
    }
    // Two KV groups, a full cache is not needed here (capacity above the positions), extent 24.
    {
        Seq s(190, 2, 24);
        far_case(s, 150, 20, attn_v3_far_keys(150, 0, 24, 48), 2, false);
    }
}

// The measurement modes of the fast kernels (p.abl; wrong output by design): each mode runs to its end and
// writes the state of each row; the mode with no scaling gives another state than the kernel when the maxima rise.
void test_abl() {
    Seq s(200, 1, 8);
    for (int j = 0; j < 200; ++j)
        for (int d = 0; d < 128; ++d) s.K.p()[static_cast<size_t>(j) * 128 + d] = f32_to_bf16(0.02f * static_cast<float>(j % 97) * ((d % 3) ? 1.0f : -0.5f));
    for (size_t r = 0; r < static_cast<size_t>(200) * 3; ++r)
        for (int d = 0; d < 128; ++d) s.q.p()[r * 128 + d] = f32_to_bf16(((d % 3) ? 1.0f : -0.5f) * (0.5f + 0.01f * static_cast<float>(r % 7)));
    const int64_t pos0 = 160, cap = 216, nfar = attn_v3_far_keys(pos0, 0, 8, 48);
    const int T = 5;
    Cache c(s, pos0, cap);
    Buf16 out(static_cast<size_t>(T) * s.H * 128);
    const mxk::AttnArgs a = chunk_args(s, c, pos0, 0, cap, out.p());
    std::vector<float> ms0(2 * static_cast<size_t>(T) * s.H, 77.0f), oacc0(static_cast<size_t>(T) * s.H * 128, 77.0f);
    far_launch(mxn::FastAttn4Args{a, ms0.data(), oacc0.data(), T, static_cast<int>(nfar), 0}, 2);
    for (int abl : {1, 2, 4, 8, 16}) {
        std::vector<float> ms(ms0.size(), 77.0f), oacc(oacc0.size(), 77.0f);
        far_launch(mxn::FastAttn4Args{a, ms.data(), oacc.data(), T, static_cast<int>(nfar), abl}, 2);
        bool written = true;
        for (float x : oacc) written = written && x != 77.0f;
        CHECK(written);
        if (abl == 16) CHECK(ms == ms0 && oacc != oacc0);   // the same m and l, other accumulators
    }
    for (int abl : {1, 4}) {
        std::memset(out.p(), 0xff, out.n * 2);
        mx_emu::launch(dim3(static_cast<unsigned>(s.KH), static_cast<unsigned>(attn_v3_tiles(T))), 96,
                       [&] { mxn::k_fast_attn_v3t(mxn::FastAttn4Args{a, ms0.data(), oacc0.data(), T, static_cast<int>(nfar), abl}); });
        bool written = true;
        for (size_t i = 0; i < out.n; ++i) written = written && out.p()[i] != 0xffffu;
        CHECK(written);
    }
}

}  // namespace

int main() {
    test_rules();
    test_helpers();
    test_ref_chunks();
    test_rounds();
    test_far();
    test_abl();
    return test_result("attn_v3_emu");
}
