// Host test of the draft model kernels (kernels/draft_ref_kernels.cuh) with the CUDA emulation of
// tests/cpp/cuda_emu.hpp: each kernel runs on the host and is compared with a plain host computation that does
// not use the kernel code.
// What this test can show: the index maps, the layouts, the key order and the formulas of the kernels.
// What it cannot show: the bits of the device (math library, compiler). Values that pass a sum of many terms are
// compared with a tolerance of one BF16 step; copies and element formulas are compared bit for bit.
// The whole draft step (src/engine/draft_ref.cu) is not in this test; its check is tools/card_spec.sh.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "mini_test.hpp"
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"

// kernels/ref_kernels.cuh holds one PTX statement (mxk::mma_bf16). These two macros turn it into a call of the
// emulated instruction, as tests/cpp/test_fast_kernels_emu.cpp does. This test does not launch a GEMM.
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/draft_ref_kernels.cuh"

using namespace mx;
using namespace mx::spec;

namespace {

SplitMix64Source g_rng(20261209);
float rnd(float lo, float hi) { return lo + static_cast<float>(g_rng.uniform()) * (hi - lo); }
std::vector<uint16_t> rnd_bf16(size_t n, float lo, float hi) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f32_to_bf16(rnd(lo, hi));
    return v;
}
double f(uint16_t h) { return bf16_to_f32(h); }
// True when the BF16 value is within one BF16 step of the double value (plus a small absolute term).
bool close_bf16(uint16_t got, double want) { return std::fabs(f(got) - want) <= std::fabs(want) * (1.0 / 128.0) + 1e-6; }

void test_fuse_norm() {
    const int T = 3, taps = 4, D = 768;
    const std::vector<uint16_t> feat = rnd_bf16(static_cast<size_t>(T) * taps * D, -3.0f, 3.0f), w = rnd_bf16(D, 0.5f, 1.5f);
    const float alpha[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<uint16_t> out(static_cast<size_t>(T) * D, 0xffff);
    mx_emu::launch(dim3(T), 256, [&] { mxd::k_fuse_norm(feat.data(), alpha, w.data(), out.data(), taps, D, 1e-6f); });
    int bad = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> mixed(D);
        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            double m = 0.0;
            for (int k = 0; k < taps; ++k) m += f(feat[(static_cast<size_t>(t) * taps + k) * D + d]) * alpha[k];
            mixed[static_cast<size_t>(d)] = m;
            ss += m * m;
        }
        const double rstd = 1.0 / std::sqrt(ss / D + 1e-6);
        for (int d = 0; d < D; ++d) bad += close_bf16(out[static_cast<size_t>(t) * D + d], mixed[static_cast<size_t>(d)] * rstd * f(w[d])) ? 0 : 1;
    }
    CHECK(bad == 0);
    // One tap with weight 1 and a unit norm weight: the output is the RMS-normalised tap.
    const float one[4] = {0.0f, 0.0f, 1.0f, 0.0f};
    const std::vector<uint16_t> unit(D, f32_to_bf16(1.0f));
    mx_emu::launch(dim3(T), 256, [&] { mxd::k_fuse_norm(feat.data(), one, unit.data(), out.data(), taps, D, 1e-6f); });
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += f(out[static_cast<size_t>(t) * D + d]) * f(out[static_cast<size_t>(t) * D + d]);
        CHECK(std::fabs(ss / D - 1.0) < 0.01);
    }
}

void test_fill_and_cat() {
    const int D = 96;
    const std::vector<uint16_t> src = rnd_bf16(D, -1.0f, 1.0f);
    std::vector<uint16_t> out(static_cast<size_t>(8) * D, 0x1234);
    const int rows = 7;
    mx_emu::launch_serial(dim3((rows * D + 255) / 256), 256, [&] { mxd::k_fill_rows(src.data(), out.data(), 1, rows, D); });
    int bad = 0;
    for (int d = 0; d < D; ++d) bad += out[static_cast<size_t>(d)] != 0x1234 ? 1 : 0;   // row 0 is not written
    for (int r = 1; r < 8; ++r)
        for (int d = 0; d < D; ++d) bad += out[static_cast<size_t>(r) * D + d] != src[static_cast<size_t>(d)] ? 1 : 0;
    CHECK(bad == 0);

    const int S = 7;
    const std::vector<uint16_t> hidden = rnd_bf16(static_cast<size_t>(S) * D, -1.0f, 1.0f), frnn = rnd_bf16(D, -1.0f, 1.0f);
    std::vector<uint16_t> cat(static_cast<size_t>(S) * 2 * D, 0);
    mx_emu::launch_serial(dim3((S * 2 * D + 255) / 256), 256, [&] { mxd::k_cat_hidden_frnn(hidden.data(), frnn.data(), cat.data(), S, D); });
    bad = 0;
    for (int s = 0; s < S; ++s)
        for (int c = 0; c < 2 * D; ++c) {
            const uint16_t want = c < D ? hidden[static_cast<size_t>(s) * D + c] : frnn[static_cast<size_t>(c - D)];
            bad += cat[static_cast<size_t>(s) * 2 * D + c] != want ? 1 : 0;
        }
    CHECK(bad == 0);

    const int R = 256, vocab = 5;
    const std::vector<uint16_t> state = rnd_bf16(R, -1.0f, 1.0f), w1 = rnd_bf16(static_cast<size_t>(vocab) * R, -1.0f, 1.0f);
    std::vector<uint16_t> sp(2 * R, 0);
    mx_emu::launch_serial(dim3(2), 256, [&] { mxd::k_cat_state_prev(state.data(), w1.data(), 3, sp.data(), R); });
    bad = 0;
    for (int c = 0; c < 2 * R; ++c) bad += sp[static_cast<size_t>(c)] != (c < R ? state[static_cast<size_t>(c)] : w1[static_cast<size_t>(3) * R + (c - R)]) ? 1 : 0;
    CHECK(bad == 0);

    const int rows2 = 7, n = 768;
    std::vector<float> x(static_cast<size_t>(rows2) * n), x0;
    for (auto& v : x) v = rnd(-2.0f, 2.0f);
    x0 = x;
    const std::vector<uint16_t> bias = rnd_bf16(n, -1.0f, 1.0f);
    mx_emu::launch_serial(dim3((rows2 * n + 255) / 256), 256, [&] { mxd::k_add_bias(x.data(), bias.data(), rows2, n); });
    bad = 0;
    for (int r = 0; r < rows2; ++r)
        for (int c = 0; c < n; ++c) bad += x[static_cast<size_t>(r) * n + c] != x0[static_cast<size_t>(r) * n + c] + bf16_to_f32(bias[static_cast<size_t>(c)]) ? 1 : 0;
    CHECK(bad == 0);
}

void test_add_norm() {
    const int T = 8, D = 512;
    const std::vector<uint16_t> x0 = rnd_bf16(static_cast<size_t>(T) * D, -2.0f, 2.0f), r0 = rnd_bf16(static_cast<size_t>(T) * D, -2.0f, 2.0f);
    const std::vector<uint16_t> w = rnd_bf16(D, 0.5f, 1.5f);
    for (int alias = 0; alias < 2; ++alias) {
        std::vector<uint16_t> x = x0, res = r0, out(static_cast<size_t>(T) * D, 0);
        uint16_t* o = alias ? x.data() : out.data();   // out can be the buffer of x
        mx_emu::launch(dim3(T), 256, [&] { mxd::k_add_norm(x.data(), res.data(), w.data(), o, D, 1e-6f); });
        int bad_res = 0, bad_out = 0;
        for (int t = 0; t < T; ++t) {
            double ss = 0.0;
            for (int d = 0; d < D; ++d) {
                const size_t i = static_cast<size_t>(t) * D + d;
                const float s = bf16_to_f32(r0[i]) + bf16_to_f32(x0[i]);
                bad_res += res[i] != f32_to_bf16(s) ? 1 : 0;   // the residual is the rounded sum, bit for bit
                ss += static_cast<double>(s) * s;
            }
            const double rstd = 1.0 / std::sqrt(ss / D + 1e-6);
            for (int d = 0; d < D; ++d) {
                const size_t i = static_cast<size_t>(t) * D + d;
                // The norm reads the sum before its rounding.
                const double s = static_cast<double>(bf16_to_f32(r0[i])) + bf16_to_f32(x0[i]);
                bad_out += close_bf16(o[i], s * rstd * f(w[static_cast<size_t>(d)])) ? 0 : 1;
            }
        }
        CHECK(bad_res == 0);
        CHECK(bad_out == 0);
    }
}

void test_head_norm_rope() {
    // Layout as the block queries: rows of `stride` values, heads of 128 values from column col0.
    const int T = 3, heads = 4, col0 = 128, stride = col0 + heads * 128 + 64;
    const std::vector<uint16_t> x0 = rnd_bf16(static_cast<size_t>(T) * stride, -2.0f, 2.0f), w = rnd_bf16(128, 0.5f, 1.5f);
    std::vector<float> cs(static_cast<size_t>(T) * 128);
    const int64_t pos[3] = {0, 17, 5000};
    for (int t = 0; t < T; ++t) rope_row(pos[t], cs.data() + static_cast<size_t>(t) * 128);
    for (int with_norm = 0; with_norm < 2; ++with_norm) {
        std::vector<uint16_t> x = x0;
        mx_emu::launch_serial(dim3(1), 64, [&] { mxd::k_head_norm_rope(x.data(), stride, col0, heads, with_norm ? w.data() : nullptr, cs.data(), T, 1e-6f); });
        int bad = 0, touched = 0;
        for (int t = 0; t < T; ++t) {
            // Values outside the heads are not changed.
            for (int c = 0; c < stride; ++c)
                if (c < col0 || c >= col0 + heads * 128) touched += x[static_cast<size_t>(t) * stride + c] != x0[static_cast<size_t>(t) * stride + c] ? 1 : 0;
            for (int h = 0; h < heads; ++h) {
                const size_t base = static_cast<size_t>(t) * stride + col0 + static_cast<size_t>(h) * 128;
                double ss = 0.0;
                for (int d = 0; d < 128; ++d) ss += f(x0[base + d]) * f(x0[base + d]);
                const double inv = with_norm ? 1.0 / std::sqrt(ss / 128.0 + 1e-6) : 1.0;
                for (int i = 0; i < 64; ++i) {
                    const double angle = static_cast<double>(pos[t]) * std::pow(1.0e6, -2.0 * i / 128.0);
                    double y1 = f(x0[base + i]) * inv * (with_norm ? f(w[static_cast<size_t>(i)]) : 1.0);
                    double y2 = f(x0[base + 64 + i]) * inv * (with_norm ? f(w[static_cast<size_t>(64 + i)]) : 1.0);
                    // Tolerance: one BF16 step of each input of the rotation, and the FP32 angle.
                    const double tol = (std::fabs(y1) + std::fabs(y2)) * (1.0 / 64.0) + 1e-3 * (std::fabs(y1) + std::fabs(y2)) * (pos[t] > 1000 ? 30.0 : 1.0) + 1e-6;
                    const double o1 = y1 * std::cos(angle) - y2 * std::sin(angle), o2 = y2 * std::cos(angle) + y1 * std::sin(angle);
                    bad += std::fabs(f(x[base + i]) - o1) <= tol && std::fabs(f(x[base + 64 + i]) - o2) <= tol ? 0 : 1;
                }
            }
        }
        CHECK(bad == 0);
        CHECK(touched == 0);
        if (!with_norm) {
            // Position 0 has the angle 0: the values do not change. Without a norm the kernel is the element
            // formula, bit for bit.
            int diff0 = 0, diff = 0;
            for (int c = col0; c < col0 + heads * 128; ++c) diff0 += x[static_cast<size_t>(c)] != x0[static_cast<size_t>(c)] ? 1 : 0;
            CHECK(diff0 == 0);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < heads; ++h)
                    for (int i = 0; i < 64; ++i) {
                        const size_t base = static_cast<size_t>(t) * stride + col0 + static_cast<size_t>(h) * 128;
                        const RopePair r = rope_rotate(bf16_to_f32(x0[base + i]), bf16_to_f32(x0[base + 64 + i]), cs[static_cast<size_t>(t) * 128 + i],
                                                       cs[static_cast<size_t>(t) * 128 + 64 + i]);
                        diff += x[base + i] != f32_to_bf16(r.o1) || x[base + 64 + i] != f32_to_bf16(r.o2) ? 1 : 0;
                    }
            CHECK(diff == 0);
        }
    }
}

// Block attention against a plain softmax in double precision. Each key is at its own cache slot or block row.
void run_attn(int64_t ctx_lo, int64_t ctx_hi, int64_t cap) {
    const int Bq = 8, H = 6, KH = 2;
    const int64_t maxkeys = (ctx_hi - ctx_lo) + Bq;
    const std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(Bq) * H * 128, -1.0f, 1.0f);
    const std::vector<uint16_t> kb = rnd_bf16(static_cast<size_t>(Bq) * KH * 128, -1.0f, 1.0f), vb = rnd_bf16(static_cast<size_t>(Bq) * KH * 128, -1.0f, 1.0f);
    const std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(cap) * KH * 128, -1.0f, 1.0f), vc = rnd_bf16(static_cast<size_t>(cap) * KH * 128, -1.0f, 1.0f);
    std::vector<float> scratch(static_cast<size_t>(Bq) * H * static_cast<size_t>(maxkeys));
    std::vector<uint16_t> out(static_cast<size_t>(Bq) * H * 128, 0xffff);
    const float scaling = 1.0f / std::sqrt(128.0f);
    mxd::DraftAttnArgs a{q.data(), kb.data(), vb.data(), kc.data(), vc.data(), scratch.data(), out.data(), ctx_lo, ctx_hi, cap, maxkeys, Bq, H, KH, scaling};
    mx_emu::launch(dim3(H, Bq), 128, [&] { mxd::k_draft_attn(a); });
    int bad = 0;
    for (int t = 0; t < Bq; ++t)
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / KH);
            const uint16_t* qv = q.data() + (static_cast<size_t>(t) * H + h) * 128;
            std::vector<const uint16_t*> keys, vals;
            for (int64_t p = ctx_lo; p < ctx_hi; ++p) {   // context: slot = position mod cap
                keys.push_back(kc.data() + (static_cast<size_t>(p % cap) * KH + g) * 128);
                vals.push_back(vc.data() + (static_cast<size_t>(p % cap) * KH + g) * 128);
            }
            for (int r = 0; r < Bq; ++r) {                // the block: all rows, for each query row
                keys.push_back(kb.data() + (static_cast<size_t>(r) * KH + g) * 128);
                vals.push_back(vb.data() + (static_cast<size_t>(r) * KH + g) * 128);
            }
            std::vector<double> l(keys.size());
            double m = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += f(qv[d]) * f(keys[j][d]);
                l[j] = dot * static_cast<double>(scaling);
                m = std::max(m, l[j]);
            }
            double s = 0.0;
            for (double& x : l) {
                x = std::exp(x - m);
                s += x;
            }
            for (int d = 0; d < 128; ++d) {
                double acc = 0.0;
                for (size_t j = 0; j < keys.size(); ++j) acc += l[j] * f(vals[j][d]);
                const double want = acc / s;
                bad += std::fabs(f(out[(static_cast<size_t>(t) * H + h) * 128 + d]) - want) <= std::fabs(want) * (1.0 / 128.0) + 1e-4 ? 0 : 1;
            }
        }
    CHECK(bad == 0);
}

void test_attention() {
    run_attn(0, 0, 16);        // no context: the block only
    run_attn(0, 5, 16);        // a short context
    run_attn(40, 56, 16);      // a full ring of 16 slots; the slots wrap (40 mod 16 = 8)
    run_attn(0, 300, 512);     // more than 128 keys (each thread has more than one key)
}

void test_elementwise() {
    const int64_t n = 1000;
    const std::vector<uint16_t> g = rnd_bf16(static_cast<size_t>(n), -6.0f, 6.0f), u = rnd_bf16(static_cast<size_t>(n), -3.0f, 3.0f);
    std::vector<uint16_t> out(static_cast<size_t>(n), 0);
    mx_emu::launch_serial(dim3(4), 256, [&] { mxd::k_silu_mul(g.data(), u.data(), out.data(), n); });
    int bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double gg = f(g[static_cast<size_t>(i)]);
        bad += close_bf16(out[static_cast<size_t>(i)], gg / (1.0 + std::exp(-gg)) * f(u[static_cast<size_t>(i)])) ? 0 : 1;
    }
    CHECK(bad == 0);

    // Recurrent gate: the kernel adds the context and the step part, then uses the element rule.
    const int R = 256;
    std::vector<float> ctx(3 * R), step(3 * R);
    for (auto& v : ctx) v = rnd(-2.0f, 2.0f);
    for (auto& v : step) v = rnd(-2.0f, 2.0f);
    const std::vector<uint16_t> state0 = rnd_bf16(R, -1.0f, 1.0f);
    std::vector<uint16_t> state = state0, latent(R, 0);
    mx_emu::launch_serial(dim3(1), 256, [&] { mxd::k_markov_gate(ctx.data(), step.data(), state.data(), latent.data(), R); });
    bad = 0;
    for (int c = 0; c < R; ++c) {
        const size_t i = static_cast<size_t>(c);
        const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(ctx[i] + step[i])));
        const double cand = std::tanh(static_cast<double>(ctx[R + i] + step[R + i]));
        const double want_state = gate * f(state0[i]) + (1.0 - gate) * cand;
        const double want_latent = std::tanh(static_cast<double>(ctx[2 * R + i] + step[2 * R + i]));
        // Several roundings to BF16 inside the rule: 4 BF16 steps of the largest term.
        bad += std::fabs(f(state[i]) - want_state) <= 4.0 / 128.0 && std::fabs(f(latent[i]) - want_latent) <= 2.0 / 128.0 ? 0 : 1;
        const MarkovElem e = markov_gate_elem(ctx[i] + step[i], ctx[R + i] + step[R + i], ctx[2 * R + i] + step[2 * R + i], state0[i]);
        bad += e.state != state[i] || e.latent != latent[i] ? 1 : 0;
    }
    CHECK(bad == 0);

    // Draft logits: per token; the output is the BF16 value as FP32.
    const int Vt = 700;
    const std::vector<uint16_t> base = rnd_bf16(Vt, -40.0f, 40.0f), fb = rnd_bf16(Vt, -1.0f, 1.0f);
    std::vector<float> bs(Vt), lg(Vt, 0.0f);
    for (auto& v : bs) v = rnd(-3.0f, 3.0f);
    mx_emu::launch_serial(dim3(3), 256, [&] { mxd::k_draft_logits(base.data(), bs.data(), fb.data(), lg.data(), Vt, 30.0f); });
    bad = 0;
    for (int v = 0; v < Vt; ++v) {
        const size_t i = static_cast<size_t>(v);
        const double want = 30.0 * std::tanh((f(base[i]) + static_cast<double>(bs[i]) + f(fb[i])) / 30.0);
        bad += std::fabs(lg[i] - want) <= 0.5 && f32_is_bf16_exact(lg[i]) && std::fabs(lg[i]) <= 30.0f ? 0 : 1;
        bad += lg[i] != bf16_to_f32(draft_logit(base[i], bs[i], fb[i], 30.0f)) ? 1 : 0;
    }
    CHECK(bad == 0);
}

}  // namespace

int main(int, char**) {
    test_fuse_norm();
    test_fill_and_cat();
    test_add_norm();
    test_head_norm_rope();
    test_attention();
    test_elementwise();
    return test_result("spec_draft_emu");
}
