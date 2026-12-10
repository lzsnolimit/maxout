// Host test of the round kernels (kernels/decode_round.cuh) with the CUDA emulation (tests/cpp/cuda_emu.hpp):
// each round kernel on R rows of different streams against the reference kernels of kernels/ref_kernels.cuh
// run for each stream alone as a chunk of one row, bit for bit.
// What this test can show: the index maps (row offsets, ring slots, own key from the round buffer) and the
// order of the arithmetic statements. Both sides use the host math library, so the test does not show the bits
// of the device. The card check is tools/card_decode.sh.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "mini_test.hpp"

#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/decode_round.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x243F6A8885A308D3ull;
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

// R rows; row t belongs to stream slot_of[t] of S streams.
void sconv_case(int R, int S, int C, bool dyn, bool addend, bool residual, const std::vector<int>& slot_of) {
    const int HW = 4;                                    // head width of the dynamic taps
    const int64_t stride = 3 * C + 5;                    // BF16 values between the states of two streams
    std::vector<uint16_t> x = rnd_bf16(static_cast<size_t>(R) * C, 2.0f);
    std::vector<uint16_t> states = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f);
    std::vector<uint16_t> taps = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
    std::vector<uint16_t> dy = rnd_bf16(static_cast<size_t>(R) * (C / HW) * 4, 0.5f);
    std::vector<uint16_t> add = rnd_bf16(static_cast<size_t>(R) * C, 1.0f), res = rnd_bf16(static_cast<size_t>(R) * C, 1.0f);
    // Reference: each row alone as a chunk of one row with the state of its stream.
    std::vector<uint16_t> ref_states = states, ref_out(static_cast<size_t>(R) * C);
    for (int t = 0; t < R; ++t) {
        uint16_t* st = ref_states.data() + slot_of[static_cast<size_t>(t)] * stride;
        mxk::ConvArgs a{x.data() + static_cast<size_t>(t) * C, st, taps.data(), dyn ? dy.data() + static_cast<size_t>(t) * (C / HW) * 4 : nullptr, HW,
                        addend ? add.data() + static_cast<size_t>(t) * C : nullptr, (addend && residual) ? res.data() + static_cast<size_t>(t) * C : nullptr,
                        ref_out.data() + static_cast<size_t>(t) * C, 1, C};
        mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_sconv(a); });
        mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_state_update(a.x, st, 1, C); });
    }
    std::vector<uint16_t> out(static_cast<size_t>(R) * C);
    std::vector<int64_t> off(static_cast<size_t>(R));
    for (int t = 0; t < R; ++t) off[static_cast<size_t>(t)] = slot_of[static_cast<size_t>(t)] * stride * 2;
    mxk::ConvArgs a{x.data(), states.data(), taps.data(), dyn ? dy.data() : nullptr, HW, addend ? add.data() : nullptr,
                    (addend && residual) ? res.data() : nullptr, out.data(), R, C};
    mx_emu::launch_serial(dim3(static_cast<unsigned>((static_cast<int64_t>(R) * C + 63) / 64)), 64, [&] { mxd::k_dec_sconv(a, states.data(), off.data()); });
    CHECK(out == ref_out);
    CHECK(states == ref_states);
}

void test_sconv() {
    sconv_case(1, 1, 8, false, false, false, {0});
    sconv_case(3, 3, 24, false, false, false, {0, 1, 2});
    sconv_case(3, 5, 24, false, true, true, {4, 0, 2});      // rows of streams that are not adjacent
    sconv_case(4, 4, 16, true, false, false, {3, 2, 1, 0});  // dynamic taps
    sconv_case(2, 4, 16, false, true, false, {1, 3});        // addend without the running block
    // The residual buffer can be the output buffer (the engine does this).
    {
        const int R = 3, C = 8;
        const int64_t stride = 3 * C;
        std::vector<uint16_t> x = rnd_bf16(R * C, 2.0f), states = rnd_bf16(R * stride, 2.0f), taps = rnd_bf16(4 * C, 0.5f);
        std::vector<uint16_t> add = rnd_bf16(R * C, 1.0f), buf = rnd_bf16(R * C, 1.0f), buf2 = buf, out(R * C);
        std::vector<int64_t> off = {0, stride * 2, stride * 4};
        std::vector<uint16_t> st2 = states;
        mxk::ConvArgs a{x.data(), states.data(), taps.data(), nullptr, 4, add.data(), buf2.data(), out.data(), R, C};
        mx_emu::launch_serial(dim3(1), 64, [&] { mxd::k_dec_sconv(a, states.data(), off.data()); });
        mxk::ConvArgs b{x.data(), st2.data(), taps.data(), nullptr, 4, add.data(), buf.data(), buf.data(), R, C};
        mx_emu::launch_serial(dim3(1), 64, [&] { mxd::k_dec_sconv(b, st2.data(), off.data()); });
        CHECK(buf == out);
    }
}

// A cache per stream: cap slots of KH x 128 values, at a stride of `stride` BF16 values.
void attn_case(int R, int S, int window, int64_t cap, const std::vector<int>& slot_of, const std::vector<int64_t>& pos_of) {
    const int H = 6, KH = 2, extent = 16;
    const int64_t maxkeys = 640;   // most keys of one query in the cases below
    const int64_t per = cap * KH * 128, stride = per + 64;
    std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(R) * H * 128, 1.0f), rel = rnd_bf16(static_cast<size_t>(R) * H * extent, 1.0f);
    std::vector<uint16_t> gate = rnd_bf16(static_cast<size_t>(R) * H * 128, 2.0f), sink = rnd_bf16(static_cast<size_t>(R) * H, 2.0f);
    std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(R) * KH * 128, 1.0f), vc = rnd_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    std::vector<uint16_t> kcache = rnd_bf16(static_cast<size_t>(S) * stride, 1.0f), vcache = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f);
    std::vector<float> scratch(static_cast<size_t>(R) * H * maxkeys, 0.0f);
    std::vector<uint16_t> ref_out(static_cast<size_t>(R) * H * 128), out(ref_out.size());
    std::vector<uint16_t> ref_k = kcache, ref_v = vcache;
    std::vector<int64_t> off(static_cast<size_t>(R));
    for (int t = 0; t < R; ++t) {
        const int s = slot_of[static_cast<size_t>(t)];
        const int64_t pos = pos_of[static_cast<size_t>(t)];
        off[static_cast<size_t>(t)] = s * stride * 2;
        mxk::AttnArgs a{};
        a.q = q.data() + static_cast<size_t>(t) * H * 128;
        a.rel = rel.data() + static_cast<size_t>(t) * H * extent;
        a.gate = gate.data() + static_cast<size_t>(t) * H * 128;
        a.sink = sink.data() + static_cast<size_t>(t) * H;
        a.kc = kc.data() + static_cast<size_t>(t) * KH * 128;
        a.vc = vc.data() + static_cast<size_t>(t) * KH * 128;
        a.kcache = kcache.data() + s * stride;
        a.vcache = vcache.data() + s * stride;
        a.scratch = scratch.data();
        a.out = ref_out.data() + static_cast<size_t>(t) * H * 128;
        a.pos0 = pos;
        a.cap = cap;
        a.maxkeys = maxkeys;
        a.window = window;
        a.extent = extent;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(128.0f);
        mx_emu::launch(dim3(static_cast<unsigned>(H), 1), 128, [&] { mxk::k_attn(a); });
        // The cache write of the reference path for this row.
        mx_emu::launch_serial(dim3(static_cast<unsigned>((KH * 128 + 63) / 64)), 64,
                              [&] { mxk::k_kv_write(a.kc, a.vc, ref_k.data() + s * stride, ref_v.data() + s * stride, pos, 0, 1, cap, KH * 128); });
    }
    std::fill(scratch.begin(), scratch.end(), -3.0f);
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
    a.pos0 = -1;
    a.cap = cap;
    a.maxkeys = maxkeys;
    a.window = window;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(R)), 128, [&] { mxd::k_dec_attn(a, pos_of.data(), off.data()); });
    const bool same = out == ref_out;
    CHECK(same);
    // The form with one CTA per (row, key group).
    {
        int64_t max_pos = 0;
        for (int64_t p : pos_of) max_pos = std::max(max_pos, p);
        CHECK(mxd::dec_attn_grp_ok(H, KH, window, cap, max_pos));
        std::vector<uint16_t> out2(ref_out.size(), 0x7fc0u);
        std::fill(scratch.begin(), scratch.end(), 9.0f);
        a.out = out2.data();
        mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(R)), 128, [&] { mxd::k_dec_attn_grp<3>(a, pos_of.data(), off.data()); });
        const bool same2 = out2 == ref_out;
        CHECK(same2);
        if (!same2) std::fprintf(stderr, "attn_case (group form) R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
        // The form with staged blocks.
        std::vector<uint16_t> out3(ref_out.size(), 0x7fc0u);
        std::fill(scratch.begin(), scratch.end(), -11.0f);
        a.out = out3.data();
        mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(R)), 128, [&] { mxd::k_dec_attn_blk<3>(a, pos_of.data(), off.data()); });
        const bool same3 = out3 == ref_out;
        CHECK(same3);
        if (!same3) std::fprintf(stderr, "attn_case (block form) R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
        a.out = out.data();
    }
    if (!same) std::fprintf(stderr, "attn_case R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
    // The cache write of the round, all rows, and with a row that is not written.
    std::vector<uint16_t> k2 = kcache, v2 = vcache;
    mx_emu::launch_serial(dim3(static_cast<unsigned>((static_cast<int64_t>(R) * KH * 128 + 63) / 64)), 64, [&] {
        mxd::k_dec_kv_write(kc.data(), vc.data(), k2.data(), v2.data(), pos_of.data(), off.data(), nullptr, R, cap, KH * 128);
    });
    CHECK(k2 == ref_k && v2 == ref_v);
    if (R > 1) {
        std::vector<uint8_t> flags(static_cast<size_t>(R), 1);
        flags[0] = 0;
        std::vector<uint16_t> k3 = kcache, v3 = vcache;
        mx_emu::launch_serial(dim3(static_cast<unsigned>((static_cast<int64_t>(R) * KH * 128 + 63) / 64)), 64, [&] {
            mxd::k_dec_kv_write(kc.data(), vc.data(), k3.data(), v3.data(), pos_of.data(), off.data(), flags.data(), R, cap, KH * 128);
        });
        // Row 0 keeps the old content of its slot; the other rows are equal to the full write.
        const int s0 = slot_of[0];
        const int64_t slot0 = cache_slot(pos_of[0], cap) * KH * 128;
        bool ok = true;
        for (int64_t i = 0; i < static_cast<int64_t>(k3.size()); ++i) {
            const bool in_row0 = i >= s0 * stride + slot0 && i < s0 * stride + slot0 + KH * 128;
            ok = ok && k3[static_cast<size_t>(i)] == (in_row0 ? kcache : ref_k)[static_cast<size_t>(i)] &&
                 v3[static_cast<size_t>(i)] == (in_row0 ? vcache : ref_v)[static_cast<size_t>(i)];
        }
        CHECK(ok);
    }
}

void test_attn() {
    attn_case(1, 1, 0, 64, {0}, {0});                              // one key: the own key only
    attn_case(3, 3, 0, 64, {0, 1, 2}, {5, 0, 40});                 // global, different positions, distances above the extent
    attn_case(4, 6, 0, 200, {5, 1, 3, 0}, {130, 17, 199, 1});      // global, streams that are not adjacent, 2 key strides of 128
    attn_case(3, 3, 8, 8, {2, 0, 1}, {3, 7, 8});                   // local: before the window is full, at the ring size
    attn_case(4, 4, 8, 8, {0, 1, 2, 3}, {9, 16, 23, 100});         // local: the ring has wrapped
    attn_case(2, 2, 16, 16, {1, 0}, {15, 31});
    attn_case(3, 3, 0, 200, {0, 1, 2}, {127, 128, 129});           // global: at the edges of a key stride
    attn_case(2, 2, 0, 600, {1, 0}, {255, 300});                   // global: 2 and 3 key blocks
    {
        const uint4 v{0x22221111u, 0x44443333u, 0x66665555u, 0x88887777u};
        for (int e = 0; e < 8; ++e) CHECK(mxd::u4_bf16(v, e) == static_cast<uint16_t>(0x1111u * (e + 1)));
    }
    CHECK(mxd::dec_attn_grp_ok(24, 8, 1024, 1024, 1 << 20) && mxd::dec_attn_grp_ok(24, 8, 0, 4096, 4096));
    CHECK(!mxd::dec_attn_grp_ok(24, 8, 0, 4096, 4097) && !mxd::dec_attn_grp_ok(24, 8, 1026, 1024, 0) && !mxd::dec_attn_grp_ok(24, 4, 0, 64, 1) &&
          !mxd::dec_attn_grp_ok(24, 5, 0, 64, 1) && !mxd::dec_attn_grp_ok(24, 0, 0, 64, 1) && !mxd::dec_attn_grp_ok(24, 6, 0, 64, 1));
}

// Several GEMMs in one launch against one launch of the reference kernel per job.
void mgemm_case(int M, const std::vector<int>& Ns, int K, bool fp32_last) {
    const int64_t a_stride = K + 16;
    std::vector<std::vector<uint16_t>> A, W;
    std::vector<std::vector<uint16_t>> c16_ref, c16;
    std::vector<std::vector<float>> c32_ref, c32;
    mxd::MGemmArgs q{};
    int tiles = 0;
    for (size_t j = 0; j < Ns.size(); ++j) {
        const int N = Ns[j];
        A.push_back(rnd_bf16(static_cast<size_t>(M) * a_stride, 1.0f));
        W.push_back(rnd_bf16(static_cast<size_t>(N) * K, 0.2f));
        c16_ref.emplace_back(static_cast<size_t>(M) * (N + 3), 0x1234u);
        c16.emplace_back(static_cast<size_t>(M) * (N + 3), 0x1234u);
        c32_ref.emplace_back(static_cast<size_t>(M) * (N + 3), -7.0f);
        c32.emplace_back(static_cast<size_t>(M) * (N + 3), -7.0f);
    }
    for (size_t j = 0; j < Ns.size(); ++j) {
        const int N = Ns[j];
        const bool f32 = fp32_last && j + 1 == Ns.size();
        mxk::GemmArgs p{A[j].data(), a_stride, nullptr, W[j].data(), M, N, K, f32 ? static_cast<void*>(c32_ref[j].data()) : static_cast<void*>(c16_ref[j].data()),
                        N + 3, f32 ? 0 : 1, 0, 1.0f};
        mx_emu::launch(dim3(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16)), 128, [&] { mxk::k_gemm_mma(p); });
        q.job[q.jobs++] = mxd::MGemmJob{A[j].data(), W[j].data(), f32 ? static_cast<void*>(c32[j].data()) : static_cast<void*>(c16[j].data()), a_stride, N + 3, N, K,
                                        f32 ? 0 : 1, tiles};
        tiles += mxd::mgemm_tiles(N);
    }
    q.M = M;
    mx_emu::launch(dim3(static_cast<unsigned>((tiles + 3) / 4)), 128, [&] { mxd::k_dec_mgemm(q); });
    for (size_t j = 0; j < Ns.size(); ++j) {
        CHECK(c16[j] == c16_ref[j]);
        CHECK(memcmp(c32[j].data(), c32_ref[j].data(), c32[j].size() * 4) == 0);
    }
}

void test_mgemm() {
    CHECK(mxd::mgemm_tiles(1) == 1 && mxd::mgemm_tiles(8) == 1 && mxd::mgemm_tiles(9) == 2 && mxd::mgemm_tiles(3072) == 384);
    mgemm_case(1, {24}, 64, false);                 // one job, one row, K below one load group
    mgemm_case(3, {40, 8, 13}, 128, false);         // K = one load group; a job with a column count that is not a multiple of 8
    mgemm_case(16, {24, 64, 5, 32}, 144, true);     // K is not a multiple of the load group; FP32 output of the last job
    mgemm_case(9, {72, 3, 3, 3, 3, 3, 3, 3}, 272, false);   // 8 jobs; rows in both halves of the tile
}

std::vector<float> rnd_f32(size_t n, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) x = rndf(scale);
    return v;
}

// The fused launches of a round against the reference kernels that they replace.
void test_fused() {
    // Pair norms and blends of 3 streams.
    {
        const int T = 3, D = 96;
        std::vector<float> dest[3], msg[3], gain[3], forget[3];
        std::vector<uint16_t> w[3], pair_ref[3], pair[3], out_ref[3], out[3];
        mxd::Pair3Args pa{};
        mxd::Blend3Args ba{};
        for (int st = 0; st < 3; ++st) {
            dest[st] = rnd_f32(static_cast<size_t>(T) * D, 3.0f);
            msg[st] = rnd_f32(static_cast<size_t>(T) * D, 2.0f);
            gain[st] = rnd_f32(static_cast<size_t>(T) * D, 1.5f);
            forget[st] = rnd_f32(static_cast<size_t>(T) * D, 1.5f);
            w[st] = rnd_bf16(D, 1.0f);
            pair_ref[st].assign(static_cast<size_t>(T) * 2 * D, 0);
            pair[st].assign(static_cast<size_t>(T) * 2 * D, 1);
            out_ref[st].assign(static_cast<size_t>(T) * D, 0);
            out[st].assign(static_cast<size_t>(T) * D, 1);
            mx_emu::launch(dim3(T), 256, [&] { mxk::k_pair_rms(dest[st].data(), msg[st].data(), pair_ref[st].data(), D, 1e-6f); });
            mx_emu::launch(dim3(T), 256, [&] { mxk::k_blend_norm(dest[st].data(), msg[st].data(), gain[st].data(), forget[st].data(), w[st].data(), out_ref[st].data(), D, 1e-6f); });
            pa.dest[st] = ba.dest[st] = dest[st].data();
            pa.msg[st] = ba.msg[st] = msg[st].data();
            pa.out[st] = pair[st].data();
            ba.gain[st] = gain[st].data();
            ba.forget[st] = forget[st].data();
            ba.w[st] = w[st].data();
            ba.out[st] = out[st].data();
        }
        pa.D = ba.D = D;
        pa.eps = ba.eps = 1e-6f;
        mx_emu::launch(dim3(T, 3), 256, [&] { mxd::k_dec_pair3(pa); });
        mx_emu::launch(dim3(T, 3), 256, [&] { mxd::k_dec_blend3(ba); });
        for (int st = 0; st < 3; ++st) {
            CHECK(pair[st] == pair_ref[st]);
            CHECK(out[st] == out_ref[st]);
        }
    }
    // Keys and values: convolution, state, finish, cache write. Static and dynamic taps; streams that are not adjacent.
    for (int dynamic = 0; dynamic < 2; ++dynamic) {
        const int T = 3, S = 5, KH = 2, C = KH * 128;
        const int64_t cap = 8, st_stride = 3 * C + 16, cache_stride = cap * C + 32;
        const std::vector<int> slot_of = {4, 0, 2};
        const std::vector<int64_t> pos_of = {3, 8, 21};
        std::vector<uint16_t> x[2], taps[2], dyn[2], states[2], ref_states[2], cache[2], ref_cache[2], y[2], out_ref[2], out[2];
        for (int side = 0; side < 2; ++side) {
            x[side] = rnd_bf16(static_cast<size_t>(T) * C, 2.0f);
            taps[side] = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
            dyn[side] = rnd_bf16(static_cast<size_t>(T) * KH * 4, 0.5f);
            states[side] = rnd_bf16(static_cast<size_t>(S) * st_stride, 2.0f);
            ref_states[side] = states[side];
            cache[side] = rnd_bf16(static_cast<size_t>(S) * cache_stride, 1.0f);
            ref_cache[side] = cache[side];
            y[side].assign(static_cast<size_t>(T) * C, 0);
            out_ref[side].assign(static_cast<size_t>(T) * C, 0);
            out[side].assign(static_cast<size_t>(T) * C, 1);
        }
        for (int t = 0; t < T; ++t) {
            const int sl = slot_of[static_cast<size_t>(t)];
            for (int side = 0; side < 2; ++side) {
                uint16_t* st = ref_states[side].data() + sl * st_stride;
                mxk::ConvArgs a{x[side].data() + static_cast<size_t>(t) * C, st, taps[side].data(), dynamic ? dyn[side].data() + static_cast<size_t>(t) * KH * 4 : nullptr, 128,
                                nullptr, nullptr, y[side].data() + static_cast<size_t>(t) * C, 1, C};
                mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_sconv(a); });
                mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_state_update(a.x, st, 1, C); });
            }
            mx_emu::launch_serial(dim3(static_cast<unsigned>((2 * KH + 63) / 64)), 64, [&] {
                mxk::k_kv_finish(y[0].data() + static_cast<size_t>(t) * C, y[1].data() + static_cast<size_t>(t) * C, out_ref[0].data() + static_cast<size_t>(t) * C,
                                 out_ref[1].data() + static_cast<size_t>(t) * C, 1, KH, 128, 22.627417f, 1e-6f);
            });
            mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] {
                mxk::k_kv_write(out_ref[0].data() + static_cast<size_t>(t) * C, out_ref[1].data() + static_cast<size_t>(t) * C, ref_cache[0].data() + sl * cache_stride,
                                ref_cache[1].data() + sl * cache_stride, pos_of[static_cast<size_t>(t)], 0, 1, cap, C);
            });
        }
        std::vector<int64_t> st_off(T), c_off(T);
        for (int t = 0; t < T; ++t) {
            st_off[static_cast<size_t>(t)] = slot_of[static_cast<size_t>(t)] * st_stride * 2;
            c_off[static_cast<size_t>(t)] = slot_of[static_cast<size_t>(t)] * cache_stride * 2;
        }
        mxd::DecKvArgs a{};
        for (int side = 0; side < 2; ++side) {
            a.x[side] = x[side].data();
            a.state[side] = states[side].data();
            a.taps[side] = taps[side].data();
            a.dyn[side] = dynamic ? dyn[side].data() : nullptr;
            a.out[side] = out[side].data();
            a.cache[side] = cache[side].data();
        }
        a.row_pos = pos_of.data();
        a.state_off = st_off.data();
        a.cache_off = c_off.data();
        a.write = nullptr;
        a.cap = cap;
        a.KH = KH;
        a.threshold = 22.627417f;
        a.eps = 1e-6f;
        mx_emu::launch(dim3(static_cast<unsigned>(2 * KH), static_cast<unsigned>(T)), 128, [&] { mxd::k_dec_kv(a); });
        for (int side = 0; side < 2; ++side) {
            CHECK(out[side] == out_ref[side]);
            CHECK(states[side] == ref_states[side]);
            CHECK(cache[side] == ref_cache[side]);
        }
    }
    // Sum of the expert rows and the convolution after the experts.
    {
        const int T = 3, S = 4, C = 40;
        const int64_t stride = 3 * C + 8;
        const std::vector<int> slot_of = {3, 0, 2};
        std::vector<uint16_t> down = rnd_bf16(static_cast<size_t>(T) * 8 * C, 1.0f), taps = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
        std::vector<uint16_t> add = rnd_bf16(static_cast<size_t>(T) * C, 1.0f), res = rnd_bf16(static_cast<size_t>(T) * C, 1.0f);
        std::vector<uint16_t> states = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f), ref_states = states;
        std::vector<int32_t> src2dst(static_cast<size_t>(T) * 8);
        for (size_t i = 0; i < src2dst.size(); ++i) src2dst[i] = static_cast<int32_t>((i * 7 + 3) % src2dst.size());   // a permutation (7 and 24 are coprime)
        std::vector<uint16_t> x(static_cast<size_t>(T) * C), out_ref(static_cast<size_t>(T) * C), out(static_cast<size_t>(T) * C, 1);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((T * C + 63) / 64)), 64, [&] { mxk::k_combine(down.data(), src2dst.data(), x.data(), T, C); });
        for (int t = 0; t < T; ++t) {
            uint16_t* st = ref_states.data() + slot_of[static_cast<size_t>(t)] * stride;
            mxk::ConvArgs a{x.data() + static_cast<size_t>(t) * C, st, taps.data(), nullptr, 4, add.data() + static_cast<size_t>(t) * C, res.data() + static_cast<size_t>(t) * C,
                            out_ref.data() + static_cast<size_t>(t) * C, 1, C};
            mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_sconv(a); });
            mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxk::k_state_update(a.x, st, 1, C); });
        }
        std::vector<int64_t> off(T);
        for (int t = 0; t < T; ++t) off[static_cast<size_t>(t)] = slot_of[static_cast<size_t>(t)] * stride * 2;
        mxk::ConvArgs a{nullptr, states.data(), taps.data(), nullptr, 4, add.data(), res.data(), out.data(), T, C};
        mx_emu::launch_serial(dim3(static_cast<unsigned>((T * C + 63) / 64)), 64, [&] { mxd::k_dec_combine_sconv(down.data(), src2dst.data(), a, states.data(), off.data()); });
        CHECK(out == out_ref);
        CHECK(states == ref_states);
    }
}

int host_argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (v[i] > v[best]) best = i;
    return best;
}

void test_argmax() {
    const int rows = 6, vocab = 1000, stride = 1024;
    std::vector<float> lg(static_cast<size_t>(rows) * stride, 1e30f);   // the padded columns hold a larger value
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < vocab; ++i) lg[static_cast<size_t>(r) * stride + i] = rndf(30.0f);
    // Ties: the lowest index wins. Row 1: two equal maxima; row 2: all equal; row 3: -0 before +0 at the maximum 0;
    // row 4: all -infinity; row 5: the maximum is the last column.
    lg[static_cast<size_t>(1) * stride + 700] = 99.0f;
    lg[static_cast<size_t>(1) * stride + 33] = 99.0f;
    for (int i = 0; i < vocab; ++i) lg[static_cast<size_t>(2) * stride + i] = 0.5f;
    for (int i = 0; i < vocab; ++i) lg[static_cast<size_t>(3) * stride + i] = -1.0f - static_cast<float>(i % 7);
    lg[static_cast<size_t>(3) * stride + 400] = -0.0f;
    lg[static_cast<size_t>(3) * stride + 900] = 0.0f;
    for (int i = 0; i < vocab; ++i) lg[static_cast<size_t>(4) * stride + i] = -INFINITY;
    lg[static_cast<size_t>(5) * stride + vocab - 1] = 77.0f;
    for (unsigned block : {32u, 64u, 256u, 1024u}) {
        std::vector<int32_t> out(rows, -5);
        mx_emu::launch(dim3(static_cast<unsigned>(rows)), block, [&] { mxd::k_dec_argmax(lg.data(), stride, vocab, out.data()); });
        for (int r = 0; r < rows; ++r) CHECK(out[static_cast<size_t>(r)] == host_argmax(lg.data() + static_cast<size_t>(r) * stride, vocab));
        CHECK(out[1] == 33 && out[2] == 0 && out[3] == 400 && out[4] == 0 && out[5] == vocab - 1);
    }
    // Fewer columns than threads.
    std::vector<int32_t> out(rows, -5);
    mx_emu::launch(dim3(static_cast<unsigned>(rows)), 64, [&] { mxd::k_dec_argmax(lg.data(), stride, 5, out.data()); });
    for (int r = 0; r < rows; ++r) CHECK(out[static_cast<size_t>(r)] == host_argmax(lg.data() + static_cast<size_t>(r) * stride, 5));
}

}  // namespace

int main() {
    test_sconv();
    test_attn();
    test_argmax();
    test_mgemm();
    test_fused();
    return test_result("test_decode_round_emu");
}
