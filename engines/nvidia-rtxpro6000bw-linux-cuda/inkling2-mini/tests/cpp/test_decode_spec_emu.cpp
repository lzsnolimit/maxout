// Host test of the kernels of a speculative verify round and its commit (kernels/decode_round.cuh, node D2) with
// the CUDA emulation: a verify round of runs of 1 to 8 rows per stream against plain rounds (the plain round
// kernels, one row of a stream per round, in order), bit for bit: the output of each row, that the verify round
// writes no stream state, and the state after the commit of the first `kept` rows of each run.
// The emulation shows the index maps and the statement order, not the bits of the device (tools/card_decode.sh).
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

uint64_t g_seed = 0x13198A2E03707344ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
std::vector<uint16_t> rnd_bf16(size_t n, float scale) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(rndf(scale));
    return v;
}

struct Runs {
    std::vector<int> slot, len, kept, t0;   // per run
    std::vector<int32_t> row_j;
    std::vector<int> row_run;
    int R = 0;
    Runs(const std::vector<int>& slots, const std::vector<int>& lens, const std::vector<int>& kepts) : slot(slots), len(lens), kept(kepts) {
        for (size_t i = 0; i < slot.size(); ++i) {
            t0.push_back(R);
            for (int j = 0; j < len[i]; ++j) {
                row_j.push_back(j);
                row_run.push_back(static_cast<int>(i));
            }
            R += len[i];
        }
    }
};

// Convolutions: `visits` layer applications with the 4 convolutions each (channels kv, kv, hid, hid), state layout
// and save layout of the engine. Reference: k_dec_sconv, one row per launch.
void conv_case(const Runs& rn, int S, int visits, int kv, int hid, int rmax, bool dyn_kv) {
    const int per = 2 * kv + 2 * hid, HW = 4;
    const int64_t slab = 3 * static_cast<int64_t>(visits) * per + 7;   // BF16 values per stream
    std::vector<uint16_t> state0 = rnd_bf16(static_cast<size_t>(S) * slab, 2.0f);
    std::vector<uint16_t> spec_state = state0, kept_state = state0;
    std::vector<uint16_t> save(static_cast<size_t>(visits) * per * rmax, 0x7fc0u);
    std::vector<int64_t> off(static_cast<size_t>(rn.R));
    for (int t = 0; t < rn.R; ++t) off[static_cast<size_t>(t)] = rn.slot[static_cast<size_t>(rn.row_run[static_cast<size_t>(t)])] * slab * 2;
    bool out_same = true;
    for (int v = 0; v < visits; ++v)
        for (int which = 0; which < 4; ++which) {
            const int C = which < 2 ? kv : hid;
            const int cb0 = which == 0 ? 0 : (which == 1 ? kv : (which == 2 ? 2 * kv : 2 * kv + hid));
            const int64_t cb = static_cast<int64_t>(v) * per + cb0;
            const bool dyn = dyn_kv && which < 2;
            std::vector<uint16_t> x = rnd_bf16(static_cast<size_t>(rn.R) * C, 2.0f), taps = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
            std::vector<uint16_t> dy = rnd_bf16(static_cast<size_t>(rn.R) * (C / HW) * 4, 0.5f), add = rnd_bf16(static_cast<size_t>(rn.R) * C, 1.0f);
            std::vector<uint16_t> ref_out(static_cast<size_t>(rn.R) * C), out(ref_out.size(), 0x7fc0u);
            // Plain rounds: all rows of each run (outputs), and the kept rows only (state).
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<uint16_t> st = state0;
                for (int t = 0; t < rn.R; ++t) {
                    const int run = rn.row_run[static_cast<size_t>(t)];
                    if (pass == 1 && rn.row_j[static_cast<size_t>(t)] >= rn.kept[static_cast<size_t>(run)]) continue;
                    std::vector<uint16_t> o(static_cast<size_t>(C));
                    mxk::ConvArgs a{x.data() + static_cast<size_t>(t) * C, nullptr, taps.data(), dyn ? dy.data() + static_cast<size_t>(t) * (C / HW) * 4 : nullptr, HW,
                                    which == 3 ? add.data() + static_cast<size_t>(t) * C : nullptr, nullptr, o.data(), 1, C};
                    const int64_t one = off[static_cast<size_t>(t)];
                    mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxd::k_dec_sconv(a, st.data() + 3 * cb, &one); });
                    if (pass == 0) std::copy(o.begin(), o.end(), ref_out.begin() + static_cast<long>(t) * C);
                }
                if (pass == 1)
                    for (int s = 0; s < S; ++s)
                        std::copy(st.begin() + s * slab + 3 * cb, st.begin() + s * slab + 3 * cb + 3 * C, kept_state.begin() + s * slab + 3 * cb);
            }
            mxk::ConvArgs a{x.data(), nullptr, taps.data(), dyn ? dy.data() : nullptr, HW, which == 3 ? add.data() : nullptr, nullptr, out.data(), rn.R, C};
            mx_emu::launch_serial(dim3(static_cast<unsigned>((static_cast<int64_t>(rn.R) * C + 63) / 64)), 64,
                                  [&] { mxd::k_spec_sconv(a, spec_state.data() + 3 * cb, off.data(), rn.row_j.data(), save.data() + cb * rmax); });
            out_same = out_same && out == ref_out;
        }
    CHECK(out_same);
    CHECK(spec_state == state0);   // the verify round writes no state
    std::vector<mxd::SpecRun> runs;
    for (size_t i = 0; i < rn.slot.size(); ++i)
        if (rn.kept[i] > 0) runs.push_back(mxd::SpecRun{rn.slot[i] * slab * 2, rn.t0[i], rn.kept[i]});
    const int64_t chans = static_cast<int64_t>(visits) * per;
    mx_emu::launch_serial(dim3(static_cast<unsigned>((chans + 63) / 64), static_cast<unsigned>(runs.size())), 64,
                          [&] { mxd::k_spec_conv_commit(spec_state.data(), save.data(), runs.data(), rmax, visits, kv, hid); });
    CHECK(spec_state == kept_state);
    if (spec_state != kept_state) std::fprintf(stderr, "conv_case: state after the commit differs (R=%d)\n", rn.R);
}

// Attention and the K/V commit of one local and one global layer application. pos0[i]: position of the first row
// of run i. Reference: k_dec_attn and k_dec_kv_write, one row per launch.
void attn_case(const Runs& rn, int S, int window, int64_t cap, const std::vector<int64_t>& pos0, int rmax) {
    const int H = 6, KH = 2, extent = 16, kv = KH * 128;
    const int64_t maxkeys = 640;
    const int64_t per = cap * kv, stride = per + 64;
    const int R = rn.R;
    std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(R) * H * 128, 1.0f), rel = rnd_bf16(static_cast<size_t>(R) * H * extent, 1.0f);
    std::vector<uint16_t> gate = rnd_bf16(static_cast<size_t>(R) * H * 128, 2.0f), sink = rnd_bf16(static_cast<size_t>(R) * H, 2.0f);
    std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(R) * kv, 1.0f), vc = rnd_bf16(static_cast<size_t>(R) * kv, 2.0f);
    const std::vector<uint16_t> kcache = rnd_bf16(static_cast<size_t>(S) * stride, 1.0f), vcache = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f);
    std::vector<float> scratch(static_cast<size_t>(R) * H * maxkeys, 0.0f);
    std::vector<uint16_t> ref_out(static_cast<size_t>(R) * H * 128), out(ref_out.size(), 0x7fc0u);
    std::vector<int64_t> off(static_cast<size_t>(R)), pos(static_cast<size_t>(R));
    for (int t = 0; t < R; ++t) {
        const int run = rn.row_run[static_cast<size_t>(t)];
        off[static_cast<size_t>(t)] = rn.slot[static_cast<size_t>(run)] * stride * 2;
        pos[static_cast<size_t>(t)] = pos0[static_cast<size_t>(run)] + rn.row_j[static_cast<size_t>(t)];
    }
    auto args = [&](uint16_t* kcc, uint16_t* vcc, uint16_t* o) {
        mxk::AttnArgs a{};
        a.q = q.data();
        a.rel = rel.data();
        a.gate = gate.data();
        a.sink = sink.data();
        a.kc = kc.data();
        a.vc = vc.data();
        a.kcache = kcc;
        a.vcache = vcc;
        a.scratch = scratch.data();
        a.out = o;
        a.pos0 = -1;
        a.cap = cap;
        a.maxkeys = maxkeys;
        a.window = window;
        a.extent = extent;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(128.0f);
        return a;
    };
    // Plain rounds: pass 0 all rows (outputs), pass 1 the kept rows only (caches).
    std::vector<uint16_t> kept_k, kept_v;
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<uint16_t> k1 = kcache, v1 = vcache;
        for (int t = 0; t < R; ++t) {
            if (pass == 1 && rn.row_j[static_cast<size_t>(t)] >= rn.kept[static_cast<size_t>(rn.row_run[static_cast<size_t>(t)])]) continue;
            mxk::AttnArgs a = args(k1.data(), v1.data(), ref_out.data() + static_cast<size_t>(t) * H * 128);
            a.q += static_cast<size_t>(t) * H * 128;
            a.rel += static_cast<size_t>(t) * H * extent;
            a.gate += static_cast<size_t>(t) * H * 128;
            a.sink += static_cast<size_t>(t) * H;
            a.kc += static_cast<size_t>(t) * kv;
            a.vc += static_cast<size_t>(t) * kv;
            if (pass == 0) mx_emu::launch(dim3(static_cast<unsigned>(H), 1), 128, [&] { mxd::k_dec_attn(a, &pos[static_cast<size_t>(t)], &off[static_cast<size_t>(t)]); });
            mx_emu::launch_serial(dim3(static_cast<unsigned>((kv + 63) / 64)), 64, [&] {
                mxd::k_dec_kv_write(a.kc, a.vc, k1.data(), v1.data(), &pos[static_cast<size_t>(t)], &off[static_cast<size_t>(t)], nullptr, 1, cap, kv);
            });
        }
        if (pass == 1) {
            kept_k = k1;
            kept_v = v1;
        }
    }
    std::vector<uint16_t> k2 = kcache, v2 = vcache;
    {
        mxk::AttnArgs a = args(k2.data(), v2.data(), out.data());
        mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(R)), 128, [&] { mxd::k_spec_attn(a, pos.data(), off.data(), rn.row_j.data()); });
        const bool same = out == ref_out;
        CHECK(same);
        if (!same) std::fprintf(stderr, "attn_case (reference structure) R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
        std::vector<uint16_t> out3(ref_out.size(), 0x7fc0u);
        std::fill(scratch.begin(), scratch.end(), -11.0f);
        a.out = out3.data();
        mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(R)), 128, [&] { mxd::k_spec_attn_blk<3>(a, pos.data(), off.data(), rn.row_j.data()); });
        const bool same3 = out3 == ref_out;
        CHECK(same3);
        if (!same3) std::fprintf(stderr, "attn_case (block form) R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
        // One CTA per (run, key group).
        std::vector<uint16_t> out4(ref_out.size(), 0x7fc0u);
        std::fill(scratch.begin(), scratch.end(), 5.0f);
        a.out = out4.data();
        std::vector<int32_t> rt0(rn.t0.begin(), rn.t0.end()), rj0(rn.t0.size(), 0), rlen(rn.len.begin(), rn.len.end());
        mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(rt0.size())), 8 * 128,
                       [&] { mxd::k_spec_attn_run<3, 8>(a, pos.data(), off.data(), rt0.data(), rj0.data(), rlen.data()); });
        const bool same4 = out4 == ref_out;
        CHECK(same4);
        if (!same4) std::fprintf(stderr, "attn_case (run form) R=%d window=%d cap=%lld differs\n", R, window, static_cast<long long>(cap));
        // CTAs for parts of 4 rows and of 2 rows of a run.
        for (int nr : {4, 2}) {
            std::vector<uint16_t> out5(ref_out.size(), 0x7fc0u);
            std::fill(scratch.begin(), scratch.end(), -2.0f);
            a.out = out5.data();
            std::vector<int32_t> pt0, pj0, plen;
            for (size_t i = 0; i < rn.t0.size(); ++i)
                for (int j0 = 0; j0 < rn.len[i]; j0 += nr) {
                    pt0.push_back(rn.t0[i]);
                    pj0.push_back(j0);
                    plen.push_back(std::min(nr, rn.len[i] - j0));
                }
            mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(pt0.size())), static_cast<unsigned>(nr * 128), [&] {
                if (nr == 4) mxd::k_spec_attn_run<3, 4>(a, pos.data(), off.data(), pt0.data(), pj0.data(), plen.data());
                else mxd::k_spec_attn_run<3, 2>(a, pos.data(), off.data(), pt0.data(), pj0.data(), plen.data());
            });
            const bool same5 = out5 == ref_out;
            CHECK(same5);
            if (!same5) std::fprintf(stderr, "attn_case (run form, parts of %d) R=%d window=%d cap=%lld differs\n", nr, R, window, static_cast<long long>(cap));
        }
    }
    CHECK(k2 == kcache && v2 == vcache);   // the verify round writes no cache
    // Commit of the kept rows: this application is "visit 1" of 2 in the save buffer; side 0 K, side 1 V.
    std::vector<uint16_t> save(static_cast<size_t>(2) * 2 * rmax * kv, 0x7fc0u);
    std::copy(kc.begin(), kc.end(), save.begin() + static_cast<long>(2) * rmax * kv);
    std::copy(vc.begin(), vc.end(), save.begin() + static_cast<long>(3) * rmax * kv);
    std::vector<mxd::SpecRow> rows;
    for (int t = 0; t < R; ++t) {
        const int run = rn.row_run[static_cast<size_t>(t)];
        if (rn.row_j[static_cast<size_t>(t)] >= rn.kept[static_cast<size_t>(run)]) continue;
        const int64_t o = off[static_cast<size_t>(t)];
        rows.push_back(mxd::SpecRow{pos[static_cast<size_t>(t)], window ? o : 0, window ? 0 : o, t, 0});
    }
    mxd::SpecKvCommitArgs c{};
    c.save = save.data();
    c.slab = reinterpret_cast<char*>(k2.data());   // local: K cache at offset 0, V cache relative to it
    c.glob = reinterpret_cast<char*>(k2.data());
    c.cache_off[2] = 0;
    c.cache_off[3] = reinterpret_cast<char*>(v2.data()) - reinterpret_cast<char*>(k2.data());
    c.global[1] = window ? 0 : 1;
    c.ring_cap = cap;
    c.glob_cap = cap;
    c.rmax = rmax;
    c.kv = kv;
    if (!rows.empty())
        mx_emu::launch_serial(dim3(static_cast<unsigned>(rows.size()), 2), 64, [&] {
            mxd::SpecKvCommitArgs cc = c;
            // Only visit 1 is in this test: map the grid rows 0, 1 to the table entries 2, 3.
            cc.cache_off[0] = c.cache_off[2];
            cc.cache_off[1] = c.cache_off[3];
            cc.global[0] = c.global[1];
            cc.save = save.data() + static_cast<long>(2) * rmax * kv;
            mxd::k_spec_kv_commit(cc, rows.data());
        });
    CHECK(k2 == kept_k && v2 == kept_v);
    if (!(k2 == kept_k && v2 == kept_v)) std::fprintf(stderr, "attn_case: caches after the commit differ (R=%d window=%d)\n", R, window);
}

void test_conv() {
    conv_case(Runs({0}, {1}, {1}), 1, 1, 8, 12, 8, false);
    conv_case(Runs({0}, {8}, {8}), 1, 2, 8, 12, 8, false);
    conv_case(Runs({2, 0, 1}, {8, 8, 8}, {1, 2, 3}), 3, 2, 8, 12, 24, true);
    conv_case(Runs({0, 3, 1, 2}, {8, 5, 1, 3}, {5, 0, 1, 2}), 4, 3, 8, 12, 40, true);
    for (int kept = 0; kept <= 8; ++kept) conv_case(Runs({1, 0}, {8, 8}, {kept, 8 - kept}), 2, 1, 4, 8, 16, false);
}

void test_attn() {
    // Local layer (window = ring): short contexts, a run that passes the end of the ring, rejected rows whose slots held live keys.
    attn_case(Runs({0}, {8}, {8}), 1, 64, 64, {0}, 8);
    attn_case(Runs({1, 0}, {8, 8}, {1, 8}), 2, 64, 64, {5, 61}, 16);
    attn_case(Runs({0, 2, 1}, {8, 3, 8}, {3, 0, 5}), 3, 64, 64, {60, 200, 1021}, 24);
    attn_case(Runs({0, 1}, {8, 8}, {2, 7}), 2, 64, 64, {127, 128}, 16);
    // Global layer (window 0): all positions; more than 128 keys.
    attn_case(Runs({0}, {8}, {4}), 1, 0, 512, {0}, 8);
    attn_case(Runs({1, 0}, {8, 6}, {8, 1}), 2, 0, 512, {130, 300}, 16);
    for (int kept = 0; kept <= 8; ++kept) attn_case(Runs({0, 1}, {8, 8}, {kept, 8 - kept}), 2, 64, 64, {250 + kept, 59}, 16);
}

void test_tap() {
    const int T = 5, D = 12;
    std::vector<uint16_t> src = rnd_bf16(static_cast<size_t>(T) * D, 1.0f), dst(static_cast<size_t>(T) * 4 * D, 0);
    for (int tap = 0; tap < 4; ++tap) {
        for (auto& v : src) v = static_cast<uint16_t>(v + 1);
        mx_emu::launch_serial(dim3(1), 64, [&] { mxd::k_spec_tap(src.data(), dst.data(), T, D, tap); });
        bool ok = true;
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < D; ++d) ok = ok && dst[(static_cast<size_t>(t) * 4 + tap) * D + d] == src[static_cast<size_t>(t) * D + d];
        CHECK(ok);
    }
}

// Fused launches of a verify round (idea F4) against the plain fused round kernels, one row per launch.
void test_fused() {
    for (int dynamic = 0; dynamic < 2; ++dynamic) {
        const Runs rn({2, 0}, {8, 5}, {3, 5});
        const int T = rn.R, S = 3, KH = 2, C = KH * 128;
        const int64_t st_stride = 3 * C + 16;
        std::vector<uint16_t> x[2], taps[2], dyn[2], states[2], st_plain[2], out_ref[2], out[2], sx[2], skv[2];
        for (int side = 0; side < 2; ++side) {
            x[side] = rnd_bf16(static_cast<size_t>(T) * C, 2.0f);
            taps[side] = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
            dyn[side] = rnd_bf16(static_cast<size_t>(T) * KH * 4, 0.5f);
            states[side] = rnd_bf16(static_cast<size_t>(S) * st_stride, 2.0f);
            st_plain[side] = states[side];
            out_ref[side].assign(static_cast<size_t>(T) * C, 0);
            out[side].assign(static_cast<size_t>(T) * C, 1);
            sx[side].assign(static_cast<size_t>(T) * C, 2);
            skv[side].assign(static_cast<size_t>(T) * C, 3);
        }
        std::vector<int64_t> st_off(static_cast<size_t>(T)), pos(static_cast<size_t>(T), 0);
        for (int t = 0; t < T; ++t) st_off[static_cast<size_t>(t)] = rn.slot[static_cast<size_t>(rn.row_run[static_cast<size_t>(t)])] * st_stride * 2;
        auto args = [&](std::vector<uint16_t>* st, std::vector<uint16_t>* o, int t) {
            mxd::DecKvArgs a{};
            for (int side = 0; side < 2; ++side) {
                a.x[side] = x[side].data() + static_cast<size_t>(t) * C;
                a.state[side] = st[side].data();
                a.taps[side] = taps[side].data();
                a.dyn[side] = dynamic ? dyn[side].data() + static_cast<size_t>(t) * KH * 4 : nullptr;
                a.out[side] = o[side].data() + static_cast<size_t>(t) * C;
                a.cache[side] = nullptr;
            }
            a.row_pos = pos.data();
            a.state_off = st_off.data() + t;
            a.cache_off = st_off.data();
            a.cap = 8;
            a.KH = KH;
            a.threshold = 22.627417f;
            a.eps = 1e-6f;
            return a;
        };
        for (int t = 0; t < T; ++t) {
            const mxd::DecKvArgs a = args(st_plain, out_ref, t);
            mx_emu::launch(dim3(static_cast<unsigned>(2 * KH), 1), 128, [&] { mxd::k_dec_kv(a); });
        }
        const std::vector<uint16_t> before[2] = {states[0], states[1]};
        const mxd::DecKvArgs a = args(states, out, 0);
        mx_emu::launch(dim3(static_cast<unsigned>(2 * KH), static_cast<unsigned>(T)), 128,
                       [&] { mxd::k_spec_kv(a, rn.row_j.data(), sx[0].data(), sx[1].data(), skv[0].data(), skv[1].data()); });
        for (int side = 0; side < 2; ++side) {
            CHECK(out[side] == out_ref[side]);
            CHECK(skv[side] == out_ref[side]);
            CHECK(sx[side] == x[side]);
            CHECK(states[side] == before[side]);
        }
    }
    {
        const Runs rn({1, 0, 2}, {8, 2, 4}, {8, 1, 2});
        const int T = rn.R, S = 3, C = 40;
        const int64_t stride = 3 * C + 8;
        std::vector<uint16_t> down = rnd_bf16(static_cast<size_t>(T) * 8 * C, 1.0f), taps = rnd_bf16(static_cast<size_t>(4) * C, 0.5f);
        std::vector<uint16_t> add = rnd_bf16(static_cast<size_t>(T) * C, 1.0f), res = rnd_bf16(static_cast<size_t>(T) * C, 1.0f);
        std::vector<uint16_t> states = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f), st_plain = states;
        const std::vector<uint16_t> before = states;
        std::vector<int32_t> src2dst(static_cast<size_t>(T) * 8);
        for (size_t i = 0; i < src2dst.size(); ++i) src2dst[i] = static_cast<int32_t>((i * 5 + 3) % src2dst.size());   // a permutation (5 and 112 are coprime)
        std::vector<uint16_t> x(static_cast<size_t>(T) * C), out_ref(static_cast<size_t>(T) * C), out(static_cast<size_t>(T) * C, 1), save(static_cast<size_t>(T) * C, 2);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((T * C + 63) / 64)), 64, [&] { mxk::k_combine(down.data(), src2dst.data(), x.data(), T, C); });
        std::vector<int64_t> off(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) off[static_cast<size_t>(t)] = rn.slot[static_cast<size_t>(rn.row_run[static_cast<size_t>(t)])] * stride * 2;
        for (int t = 0; t < T; ++t) {
            mxk::ConvArgs a{x.data() + static_cast<size_t>(t) * C, nullptr, taps.data(), nullptr, 4, add.data() + static_cast<size_t>(t) * C, res.data() + static_cast<size_t>(t) * C,
                            out_ref.data() + static_cast<size_t>(t) * C, 1, C};
            mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64)), 64, [&] { mxd::k_dec_sconv(a, st_plain.data(), &off[static_cast<size_t>(t)]); });
        }
        mxk::ConvArgs a{nullptr, nullptr, taps.data(), nullptr, 4, add.data(), res.data(), out.data(), T, C};
        mx_emu::launch_serial(dim3(static_cast<unsigned>((T * C + 63) / 64)), 64,
                              [&] { mxd::k_spec_combine_sconv(down.data(), src2dst.data(), a, states.data(), off.data(), rn.row_j.data(), save.data()); });
        CHECK(out == out_ref);
        CHECK(save == x);
        CHECK(states == before);
    }
}

// k_dec_mgemm_rb (idea F3) against the reference GEMM kernel, for more than 16 rows.
void mgemm_rb_case(int M, const std::vector<int>& Ns, int K) {
    const int64_t a_stride = K + 16;
    mxd::MGemmArgs q{};
    int tiles = 0;
    std::vector<std::vector<uint16_t>> A, W, c16_ref, c16;
    std::vector<float> c32_ref, c32;
    for (size_t j = 0; j < Ns.size(); ++j) {
        A.push_back(rnd_bf16(static_cast<size_t>(M) * a_stride, 1.0f));
        W.push_back(rnd_bf16(static_cast<size_t>(Ns[j]) * K, 0.2f));
        c16_ref.emplace_back(static_cast<size_t>(M) * (Ns[j] + 3), 0x1234u);
        c16.emplace_back(static_cast<size_t>(M) * (Ns[j] + 3), 0x1234u);
    }
    c32_ref.assign(static_cast<size_t>(M) * (Ns.back() + 3), -7.0f);
    c32 = c32_ref;
    for (size_t j = 0; j < Ns.size(); ++j) {
        const int N = Ns[j];
        const bool f32 = j + 1 == Ns.size();
        mxk::GemmArgs p{A[j].data(), a_stride, nullptr, W[j].data(), M, N, K, f32 ? static_cast<void*>(c32_ref.data()) : static_cast<void*>(c16_ref[j].data()), N + 3,
                        f32 ? 0 : 1, 0, 1.0f};
        mx_emu::launch(dim3(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16)), 128, [&] { mxk::k_gemm_mma(p); });
        q.job[q.jobs++] = mxd::MGemmJob{A[j].data(), W[j].data(), f32 ? static_cast<void*>(c32.data()) : static_cast<void*>(c16[j].data()), a_stride, N + 3, N, K, f32 ? 0 : 1, tiles};
        tiles += mxd::mgemm_tiles(N);
    }
    q.M = M;
    mx_emu::launch(dim3(static_cast<unsigned>((tiles + 3) / 4), static_cast<unsigned>((M + 15) / 16)), 128, [&] { mxd::k_dec_mgemm_rb(q); });
    for (size_t j = 0; j + 1 < Ns.size(); ++j) CHECK(c16[j] == c16_ref[j]);
    CHECK(memcmp(c32.data(), c32_ref.data(), c32.size() * 4) == 0);
}
void test_mgemm_rb() {
    mgemm_rb_case(17, {8, 24}, 32);
    mgemm_rb_case(40, {40, 9, 33}, 48);
    mgemm_rb_case(128, {16, 5}, 16);
    mgemm_rb_case(5, {12, 8}, 32);
}

}  // namespace

int main() {
    test_conv();
    test_attn();
    test_tap();
    test_fused();
    test_mgemm_rb();
    return test_result("test_decode_spec_emu");
}
