// Host test of the kernels of the batched draft step (kernels/draft_batch.cuh, node D2) with the CUDA emulation:
// each batched kernel for S streams against the reference kernel of kernels/draft_ref_kernels.cuh run for each
// stream alone, bit for bit (both sides use the host math library, so the test shows the index maps, the key
// order and the statement order, not the bits of the device).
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
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"

#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/draft_batch.cuh"

using namespace mx;
using namespace mx::spec;

namespace {

SplitMix64Source g_rng(20261210);
float rnd(float lo, float hi) { return lo + static_cast<float>(g_rng.uniform()) * (hi - lo); }
std::vector<uint16_t> rnd_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(rnd(lo, hi));
    return v;
}

// S streams; stream i uses slot slot[i] with the context positions lo[i]..hi[i] - 1 in a cache of `cap` slots.
void attn_case(const std::vector<int>& slot, const std::vector<int64_t>& lo, const std::vector<int64_t>& hi, int64_t cap, int slots) {
    const int S = static_cast<int>(slot.size()), H = 6, KH = 2, B = 8;
    const int64_t maxkeys = 400, stride = cap * KH * 128 + 64;   // BF16 values between the caches of two slots
    const std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(S) * B * H * 128, -1, 1), kb = rnd_bf16(static_cast<size_t>(S) * B * KH * 128, -1, 1);
    const std::vector<uint16_t> vb = rnd_bf16(static_cast<size_t>(S) * B * KH * 128, -2, 2);
    const std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(slots) * stride, -1, 1), vc = rnd_bf16(static_cast<size_t>(slots) * stride, -2, 2);
    std::vector<float> scratch(static_cast<size_t>(S) * B * H * maxkeys, 0.0f);
    std::vector<uint16_t> ref(static_cast<size_t>(S) * B * H * 128), out(ref.size(), 0x7fc0u), out2(ref.size(), 0x7fc0u);
    const float scaling = 1.0f / std::sqrt(128.0f);
    std::vector<mxd::DraftStreamInfo> info;
    for (int i = 0; i < S; ++i) {
        mxd::DraftAttnArgs a{q.data() + static_cast<size_t>(i) * B * H * 128, kb.data() + static_cast<size_t>(i) * B * KH * 128, vb.data() + static_cast<size_t>(i) * B * KH * 128,
                             kc.data() + slot[static_cast<size_t>(i)] * stride, vc.data() + slot[static_cast<size_t>(i)] * stride, scratch.data(),
                             ref.data() + static_cast<size_t>(i) * B * H * 128, lo[static_cast<size_t>(i)], hi[static_cast<size_t>(i)], cap, maxkeys, B, H, KH, scaling};
        mx_emu::launch(dim3(H, B), 128, [&] { mxd::k_draft_attn(a); });
        info.push_back(mxd::DraftStreamInfo{lo[static_cast<size_t>(i)], hi[static_cast<size_t>(i)], slot[static_cast<size_t>(i)] * stride * 2});
    }
    mxd::DraftAttnBArgs b{q.data(), kb.data(), vb.data(), kc.data(), vc.data(), info.data(), scratch.data(), out.data(), cap, maxkeys, H, KH, scaling};
    std::fill(scratch.begin(), scratch.end(), 7.0f);
    mx_emu::launch(dim3(KH, static_cast<unsigned>(S * B)), 128, [&] { mxd::k_draft_attn_b<3>(b); });
    CHECK(out == ref);
    b.out = out2.data();
    std::fill(scratch.begin(), scratch.end(), -7.0f);
    mx_emu::launch(dim3(KH, static_cast<unsigned>(S)), 128, [&] { mxd::k_draft_attn_s<3>(b); });
    CHECK(out2 == ref);
    if (out != ref || out2 != ref) std::fprintf(stderr, "attn_case S=%d cap=%lld differs (rows form %d, stream form %d)\n", S, static_cast<long long>(cap), out == ref, out2 == ref);
}

void test_attn() {
    {
        const uint4 v{0x22221111u, 0x44443333u, 0x66665555u, 0x88887777u};
        for (int e = 0; e < 8; ++e) CHECK(mxd::draft_u4(v, e) == static_cast<uint16_t>(0x1111u * (e + 1)));
    }
    attn_case({0}, {0}, {1}, 64, 1);                               // one context key
    attn_case({2, 0}, {0, 0}, {5, 130}, 256, 3);                   // global: short and more than 128 keys
    attn_case({1, 0, 2}, {36, 0, 936}, {100, 64, 1000}, 64, 3);    // local ring: full window, slots that wrap
}

void test_block_in() {
    const int S = 3, D = 20;
    const std::vector<uint16_t> anchor = rnd_bf16(static_cast<size_t>(S) * D, -1, 1), mask = rnd_bf16(D, -1, 1);
    std::vector<uint16_t> x(static_cast<size_t>(S) * 8 * D, 0);
    mx_emu::launch_serial(dim3(static_cast<unsigned>((S * 8 * D + 63) / 64)), 64, [&] { mxd::k_draft_block_in(anchor.data(), mask.data(), x.data(), S, D); });
    bool ok = true;
    for (int r = 0; r < S * 8; ++r)
        for (int d = 0; d < D; ++d) ok = ok && x[static_cast<size_t>(r) * D + d] == (r % 8 == 0 ? anchor[static_cast<size_t>(r / 8) * D + d] : mask[static_cast<size_t>(d)]);
    CHECK(ok);
}

void test_head() {
    const int S = 3, D = 24, R = 16, V = 301, VP = 320, ST = 7;
    const std::vector<int32_t> slot = {2, 0, 3};
    const std::vector<uint16_t> xn = rnd_bf16(static_cast<size_t>(S) * 8 * D, -1, 1), frnn = rnd_bf16(static_cast<size_t>(4) * D, -1, 1);
    // k_draft_cat_b against k_cat_hidden_frnn of each stream.
    std::vector<uint16_t> cat(static_cast<size_t>(S) * ST * 2 * D, 0), cat_ref(cat.size(), 1);
    for (int s = 0; s < S; ++s)
        mx_emu::launch_serial(dim3(static_cast<unsigned>((ST * 2 * D + 63) / 64)), 64, [&] {
            mxd::k_cat_hidden_frnn(xn.data() + (static_cast<size_t>(s) * 8 + 1) * D, frnn.data() + static_cast<size_t>(slot[static_cast<size_t>(s)]) * D,
                                   cat_ref.data() + static_cast<size_t>(s) * ST * 2 * D, ST, D);
        });
    mx_emu::launch_serial(dim3(static_cast<unsigned>((S * ST * 2 * D + 63) / 64)), 64, [&] { mxd::k_draft_cat_b(xn.data(), frnn.data(), slot.data(), cat.data(), S, D); });
    CHECK(cat == cat_ref);
    // Step input and gate.
    const std::vector<uint16_t> w1 = rnd_bf16(static_cast<size_t>(50) * R, -1, 1);
    std::vector<uint16_t> state = rnd_bf16(static_cast<size_t>(S) * R, -1, 1), state_ref = state;
    const std::vector<int32_t> prev = {7, 49, 0};
    std::vector<uint16_t> sp(static_cast<size_t>(S) * 2 * R, 0), sp_ref(sp.size(), 1), latent(static_cast<size_t>(S) * R, 0), latent_ref(latent.size(), 1);
    for (int s = 0; s < S; ++s)
        mx_emu::launch_serial(dim3(1), 64, [&] {
            mxd::k_cat_state_prev(state.data() + static_cast<size_t>(s) * R, w1.data(), prev[static_cast<size_t>(s)], sp_ref.data() + static_cast<size_t>(s) * 2 * R, R);
        });
    mx_emu::launch_serial(dim3(static_cast<unsigned>((S * 2 * R + 63) / 64)), 64, [&] { mxd::k_draft_cat_prev_b(state.data(), w1.data(), prev.data(), sp.data(), S, R); });
    CHECK(sp == sp_ref);
    std::vector<float> ctx(static_cast<size_t>(S) * ST * 3 * R), raw(static_cast<size_t>(S) * 3 * R);
    for (float& v : ctx) v = rnd(-2, 2);
    for (float& v : raw) v = rnd(-2, 2);
    for (int i : {0, 3, 6}) {
        std::vector<uint16_t> st_b = state, st_r = state;
        for (int s = 0; s < S; ++s)
            mx_emu::launch_serial(dim3(1), 64, [&] {
                mxd::k_markov_gate(ctx.data() + static_cast<size_t>(s * ST + i) * 3 * R, raw.data() + static_cast<size_t>(s) * 3 * R, st_r.data() + static_cast<size_t>(s) * R,
                                   latent_ref.data() + static_cast<size_t>(s) * R, R);
            });
        mx_emu::launch_serial(dim3(1), 64, [&] { mxd::k_draft_gate_b(ctx.data(), raw.data(), st_b.data(), latent.data(), S, R, i); });
        CHECK(st_b == st_r && latent == latent_ref);
    }
    // Draft logits and their argmax: against k_draft_logits and the host argmax (lowest index at a tie).
    std::vector<uint16_t> base = rnd_bf16(static_cast<size_t>(S) * ST * VP, -3, 3), fb = rnd_bf16(V, -1, 1);
    std::vector<float> bs(static_cast<size_t>(S) * V);
    for (float& v : bs) v = rnd(-3, 3);
    const int i = 4;
    // A tie of the largest logit in stream 1: two tokens with the same inputs and a large base value.
    base[static_cast<size_t>(1 * ST + i) * VP + 200] = base[static_cast<size_t>(1 * ST + i) * VP + 90] = f32_to_bf16(29.0f);
    bs[static_cast<size_t>(1) * V + 200] = bs[static_cast<size_t>(1) * V + 90] = 0.5f;
    fb[200] = fb[90];
    std::vector<int32_t> tok(static_cast<size_t>(S), -1);
    mx_emu::launch(dim3(static_cast<unsigned>(S)), 64, [&] { mxd::k_draft_pick_b(base.data(), VP, bs.data(), fb.data(), tok.data(), V, 30.0f, i); });
    for (int s = 0; s < S; ++s) {
        std::vector<float> lg(static_cast<size_t>(V));
        mx_emu::launch_serial(dim3(static_cast<unsigned>((V + 63) / 64)), 64, [&] {
            mxd::k_draft_logits(base.data() + static_cast<size_t>(s * ST + i) * VP, bs.data() + static_cast<size_t>(s) * V, fb.data(), lg.data(), V, 30.0f);
        });
        CHECK(tok[static_cast<size_t>(s)] == argmax_token(lg.data(), V));
    }
    CHECK(tok[1] == 90);
}

void test_commit() {
    const int D = 24, taps = 4, n = 5, kv = 16;
    const std::vector<uint16_t> feat = rnd_bf16(static_cast<size_t>(9) * taps * D, -1, 1), w = rnd_bf16(D, 0.5f, 1.5f);
    const std::vector<float> alpha = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<mxd::DraftCommitRow> rows(static_cast<size_t>(n));
    const int src[5] = {7, 2, 3, 8, 0};
    for (int i = 0; i < n; ++i) rows[static_cast<size_t>(i)] = mxd::DraftCommitRow{(i * 3 + 1) * kv * 2, (20 - i * 2) * kv * 2, src[i], i == 2 ? 0 : 1};
    std::vector<uint16_t> out(static_cast<size_t>(n) * D, 0), ref(out.size(), 1);
    for (int i = 0; i < n; ++i)
        mx_emu::launch(dim3(1), 256, [&] { mxd::k_fuse_norm(feat.data() + static_cast<size_t>(src[i]) * taps * D, alpha.data(), w.data(), ref.data() + static_cast<size_t>(i) * D, taps, D, 1e-6f); });
    mx_emu::launch(dim3(static_cast<unsigned>(n)), 256, [&] { mxd::k_draft_fuse_rows(feat.data(), rows.data(), alpha.data(), w.data(), out.data(), taps, D, 1e-6f); });
    CHECK(out == ref);
    // f_rnn of 2 streams.
    const std::vector<int32_t> fsrc = {8, 3}, fdst = {2, 0};
    std::vector<uint16_t> frnn(static_cast<size_t>(3) * D, 0x1234u), frnn_ref = frnn;
    for (int i = 0; i < 2; ++i)
        mx_emu::launch(dim3(1), 256, [&] {
            mxd::k_fuse_norm(feat.data() + static_cast<size_t>(fsrc[static_cast<size_t>(i)]) * taps * D, alpha.data(), w.data(),
                             frnn_ref.data() + static_cast<size_t>(fdst[static_cast<size_t>(i)]) * D, taps, D, 1e-6f);
        });
    mx_emu::launch(dim3(2), 256, [&] { mxd::k_draft_frnn(feat.data(), fsrc.data(), fdst.data(), alpha.data(), w.data(), frnn.data(), taps, D, 1e-6f); });
    CHECK(frnn == frnn_ref);
    // Cache write: local (with the row that is not written) and global.
    const std::vector<uint16_t> ck = rnd_bf16(static_cast<size_t>(n) * kv, -1, 1), cv = rnd_bf16(static_cast<size_t>(n) * kv, -1, 1);
    for (int local = 0; local < 2; ++local) {
        std::vector<uint16_t> kc(static_cast<size_t>(32) * kv, 0x4321u), vc(kc.size(), 0x8765u), kr = kc, vr = vc;
        for (int i = 0; i < n; ++i) {
            if (local && !rows[static_cast<size_t>(i)].write_local) continue;
            const int64_t off = (local ? rows[static_cast<size_t>(i)].local_off : rows[static_cast<size_t>(i)].global_off) / 2;
            for (int e = 0; e < kv; ++e) {
                kr[static_cast<size_t>(off + e)] = ck[static_cast<size_t>(i) * kv + e];
                vr[static_cast<size_t>(off + e)] = cv[static_cast<size_t>(i) * kv + e];
            }
        }
        mx_emu::launch_serial(dim3(static_cast<unsigned>((n * kv + 63) / 64)), 64, [&] { mxd::k_draft_ctx_write(ck.data(), cv.data(), kc.data(), vc.data(), rows.data(), n, kv, local); });
        CHECK(kc == kr && vc == vr);
    }
}

}  // namespace

int main() {
    test_attn();
    test_block_in();
    test_head();
    test_commit();
    return test_result("test_spec_draft_batch_emu");
}
