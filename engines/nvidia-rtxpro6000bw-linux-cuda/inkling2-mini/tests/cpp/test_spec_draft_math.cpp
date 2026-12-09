// Host tests of the element formulas and the derived weights of the draft model (src/spec/draft_math.hpp).
// The device kernels call the same MX_HD functions.
#include <cmath>
#include <cstdint>
#include <vector>

#include "mini_test.hpp"
#include "spec/accept.hpp"
#include "spec/draft_math.hpp"

using namespace mx;
using namespace mx::spec;

namespace {

uint16_t b(float x) { return f32_to_bf16(x); }
float f(uint16_t h) { return bf16_to_f32(h); }

// Nearest BF16 of a double by a search over the two neighbours of the FP32 rounding (test oracle with long double).
uint16_t oracle_bf16(double v) {
    uint16_t best = 0;
    long double best_d = -1.0L;
    const uint16_t c = f32_to_bf16(static_cast<float>(v));
    for (int delta = -1; delta <= 1; ++delta) {
        const uint16_t h = static_cast<uint16_t>(c + delta);
        const float x = bf16_to_f32(h);
        if (x != x || std::isinf(x)) continue;
        const long double d = std::fabs(static_cast<long double>(x) - static_cast<long double>(v));
        if (best_d < 0.0L || d < best_d || (d == best_d && (h & 1u) == 0u)) {
            best = h;
            best_d = d;
        }
    }
    return best;
}

void test_constants() {
    CHECK(Draft::kRnnIn == 5120 && Draft::kRnnOut == 768 && Draft::kQDim == 3072 && Draft::kKvDim == 1024);
    CHECK(Draft::kSteps == kMaxDrafts && Draft::kBlock == kBlock);
    CHECK(draft_layer_is_local(0) && !draft_layer_is_local(1) && draft_layer_is_local(2));
    volatile int layer = 1;   // a run-time call too (the calls above are evaluated by the compiler)
    CHECK(!draft_layer_is_local(layer));
    CHECK(Draft::kTapDumpEntry[0] == 5 && Draft::kTapDumpEntry[1] == 23 && Draft::kTapDumpEntry[2] == 41 && Draft::kTapDumpEntry[3] == 49);
    // Bytes of the per-stream state.
    CHECK(DraftStateBytes::kPerLayerPosition == 4096 && DraftStateBytes::kGlobalPerToken == 4096);
    CHECK(DraftStateBytes::kLocalRings == 8388608 && DraftStateBytes::kFRnn == 4608);
    // K values of the tensor-core GEMM must be multiples of 16.
    CHECK(Draft::kHidden % 16 == 0 && Draft::kInter % 16 == 0 && (2 * Draft::kRank) % 16 == 0 && (2 * Draft::kHidden) % 16 == 0 &&
          Draft::kRank % 16 == 0 && Draft::kQDim % 16 == 0);
}

void test_elements() {
    CHECK(round_bf16(1.0f) == 1.0f);
    CHECK(round_bf16(1.0f + std::ldexp(1.0f, -8)) == 1.0f);   // tie to even
    CHECK(round_bf16(1.0f + 3 * std::ldexp(1.0f, -8)) == 1.0f + std::ldexp(1.0f, -6));

    // silu(g) * u against the double formula, one BF16 step of tolerance.
    const float gs[6] = {-8.0f, -1.0f, 0.0f, 0.5f, 2.0f, 10.0f}, us[3] = {-1.5f, 0.25f, 3.0f};
    for (float g : gs)
        for (float u : us) {
            const double want = static_cast<double>(g) / (1.0 + std::exp(-static_cast<double>(g))) * u;
            const double got = f(silu_mul(b(g), b(u)));
            CHECK(std::fabs(got - want) <= std::fabs(want) * (1.0 / 128.0) + 1e-30);
        }
    CHECK(silu_mul(b(0.0f), b(3.0f)) == b(0.0f));

    // Recurrent head. A large gate keeps the state; a very negative gate takes tanh(candidate).
    const MarkovElem keep = markov_gate_elem(40.0f, 3.0f, 0.5f, b(0.75f));
    CHECK(keep.state == b(0.75f));
    CHECK(keep.latent == b(std::tanh(0.5f)));
    const MarkovElem take = markov_gate_elem(-40.0f, 0.5f, -2.0f, b(0.75f));
    CHECK(take.state == b(round_bf16(std::tanh(0.5f))));
    CHECK(take.latent == b(std::tanh(-2.0f)));
    // A middle case, step by step with the rounding points of the rule.
    {
        const float rg = 0.3f, rc = -0.7f, ro = 1.1f;
        const uint16_t s0 = b(-0.4f);
        const float g = round_bf16(1.0f / (1.0f + std::exp(-round_bf16(rg))));
        const float c = round_bf16(std::tanh(round_bf16(rc)));
        const float want_state = round_bf16(g * f(s0)) + round_bf16(round_bf16(1.0f - g) * c);
        const MarkovElem m = markov_gate_elem(rg, rc, ro, s0);
        CHECK(m.state == b(want_state));
        CHECK(m.latent == b(std::tanh(round_bf16(ro))));
        // The state is a mix of the old state and tanh(candidate): it stays between them (one BF16 step of slack).
        const float lo = std::fmin(f(s0), c), hi = std::fmax(f(s0), c);
        CHECK(f(m.state) >= lo - 0.01f && f(m.state) <= hi + 0.01f);
    }
    // From the zero state (the start of each draft step) the state is (1 - gate) * tanh(candidate).
    const MarkovElem z = markov_gate_elem(0.0f, 40.0f, 0.0f, b(0.0f));
    CHECK(z.state == b(0.5f) && z.latent == b(0.0f));

    // Draft logit: soft cap at 30, odd, rising.
    CHECK(draft_logit(b(0.0f), 0.0f, b(0.0f), 30.0f) == b(0.0f));
    CHECK(f(draft_logit(b(1000.0f), 0.0f, b(0.0f), 30.0f)) == 30.0f);
    CHECK(f(draft_logit(b(-1000.0f), 0.0f, b(0.0f), 30.0f)) == -30.0f);
    CHECK(draft_logit(b(2.0f), 1.0f, b(0.5f), 30.0f) == b(30.0f * std::tanh(3.5f / 30.0f)));
    float last = -31.0f;
    for (float x = -100.0f; x <= 100.0f; x += 0.37f) {
        const float y = f(draft_logit(b(x), 0.25f, b(-0.125f), 30.0f));
        CHECK(y >= last && std::fabs(y) <= 30.0f);
        last = y;
    }

    // Rotation: keeps the length of the pair; angle 0 changes nothing; a quarter turn.
    const RopePair r0 = rope_rotate(0.3f, -0.8f, 1.0f, 0.0f);
    CHECK(r0.o1 == 0.3f && r0.o2 == -0.8f);
    const RopePair r90 = rope_rotate(1.0f, 0.0f, 0.0f, 1.0f);
    CHECK(r90.o1 == 0.0f && r90.o2 == 1.0f);
    const RopePair r = rope_rotate(0.6f, 0.8f, std::cos(1.1f), std::sin(1.1f));
    CHECK(std::fabs(r.o1 * r.o1 + r.o2 * r.o2 - 1.0f) < 1e-6f);
}

void test_rope_row() {
    float row[Draft::kHeadDim];
    rope_row(0, row);
    for (int i = 0; i < 64; ++i) CHECK(row[i] == 1.0f && row[64 + i] == 0.0f);
    rope_row(1, row);
    CHECK(row[0] == std::cos(1.0f) && row[64] == std::sin(1.0f));   // frequency 0 has the angle = position
    // The last frequency is theta^-(126 / 128).
    const double inv_last = std::pow(1.0e6, -126.0 / 128.0);
    rope_row(1000, row);
    CHECK(std::fabs(row[63] - std::cos(1000.0 * inv_last)) < 1e-5 && std::fabs(row[127] - std::sin(1000.0 * inv_last)) < 1e-5);
    rope_row(123456, row);
    for (int i = 0; i < 64; ++i) CHECK(std::fabs(row[i] * row[i] + row[64 + i] * row[64 + i] - 1.0f) < 1e-5f);
}

void test_fuse_alpha() {
    // The checkpoint tensor is [4, 4]: rows for the 3 layers and for the recurrent head.
    std::vector<uint16_t> w(16);
    for (int t = 0; t < 4; ++t) w[static_cast<size_t>(t)] = b(0.5f);                               // equal -> 0.25 each
    const float l1[4] = {0.0f, std::log(2.0f), std::log(4.0f), std::log(8.0f)};                      // 1 : 2 : 4 : 8
    for (int t = 0; t < 4; ++t) w[static_cast<size_t>(4 + t)] = b(l1[t]);
    const float l2[4] = {-200.0f, 0.0f, 200.0f, 0.0f};
    for (int t = 0; t < 4; ++t) w[static_cast<size_t>(8 + t)] = b(l2[t]);
    for (int t = 0; t < 4; ++t) w[static_cast<size_t>(12 + t)] = b(t == 3 ? 1000.0f : 996.0f);       // no overflow; both exact in BF16
    const std::vector<float> a = fuse_alpha(w.data(), 4, 4);
    for (int t = 0; t < 4; ++t) CHECK(a[static_cast<size_t>(t)] == 0.25f);
    for (int t = 0; t < 4; ++t) {
        // The BF16 form of the logarithm changes the ratio by less than 1 %.
        const double want = std::exp(static_cast<double>(f(b(l1[t]))));
        const double total = std::exp(static_cast<double>(f(b(l1[0])))) + std::exp(static_cast<double>(f(b(l1[1])))) +
                             std::exp(static_cast<double>(f(b(l1[2])))) + std::exp(static_cast<double>(f(b(l1[3]))));
        CHECK(std::fabs(a[static_cast<size_t>(4 + t)] - want / total) < 1e-6);
    }
    CHECK(a[8] == 0.0f && a[10] == 1.0f);
    for (int r = 0; r < 4; ++r) {
        float sum = 0.0f;
        for (int t = 0; t < 4; ++t) sum += a[static_cast<size_t>(r * 4 + t)];
        CHECK(std::fabs(sum - 1.0f) < 1e-6f);
    }
    CHECK(a[15] > a[14] && std::fabs(a[15] / a[14] - std::exp(4.0f)) < 1e-2f);
}

void test_f64_to_bf16() {
    CHECK(f64_to_bf16(1.0) == 0x3f80 && f64_to_bf16(-2.0) == 0xc000 && f64_to_bf16(0.0) == 0x0000);
    // Double rounding: 1 + 2^-8 + 2^-30 is above the tie. The step through FP32 gives 1.0; the correct value is 1 + 2^-7.
    const double above_tie = 1.0 + std::ldexp(1.0, -8) + std::ldexp(1.0, -30);
    CHECK(f32_to_bf16(static_cast<float>(above_tie)) == 0x3f80);
    CHECK(f64_to_bf16(above_tie) == 0x3f81);
    CHECK(f64_to_bf16(-above_tie) == 0xbf81);
    const double below_tie = 1.0 + 3 * std::ldexp(1.0, -8) - std::ldexp(1.0, -30);   // FP32 step gives the tie -> even 1 + 2^-6
    CHECK(f64_to_bf16(below_tie) == 0x3f81);
    CHECK(f64_to_bf16(1.0 + std::ldexp(1.0, -8)) == 0x3f80);        // exact tie: even
    CHECK(f64_to_bf16(1.0 + 3 * std::ldexp(1.0, -8)) == 0x3f82);    // exact tie: even
    CHECK(f64_to_bf16(1e300) == 0x7f80 && f64_to_bf16(-1e300) == 0xff80);
    CHECK(f64_to_bf16(std::nan("")) == 0x7fc0);
    CHECK(f64_to_bf16(1e-300) == 0x0000 && f64_to_bf16(-1e-300) == 0x8000);
    // The largest finite BF16 and a value just above it.
    const double max_bf16 = bf16_to_f32(0x7f7f);
    CHECK(f64_to_bf16(max_bf16) == 0x7f7f && f64_to_bf16(max_bf16 * (1.0 + 1e-9)) == 0x7f7f);
    SplitMix64Source rng(5);
    int diff = 0;
    for (int i = 0; i < 200000; ++i) {
        const double mant = 1.0 + rng.uniform();
        const int e = static_cast<int>(rng.next_u64() % 60) - 30;
        // Half of the cases are near a tie of BF16 (8 mantissa bits).
        double v = std::ldexp(mant, e);
        if (i % 2 == 0) {
            const double step = std::ldexp(1.0, e - 7);
            v = std::ldexp(1.0, e) + step * (static_cast<double>(rng.next_u64() % 127) + 0.5) + step * (rng.uniform() - 0.5) * 1e-9;
        }
        if (rng.next_u64() & 1u) v = -v;
        diff += f64_to_bf16(v) != oracle_bf16(v) ? 1 : 0;
    }
    CHECK(diff == 0);
}

void test_split_and_fold() {
    // rnn_proj split: the value of an element is its (row, column) code.
    std::vector<uint16_t> w(static_cast<size_t>(Draft::kRnnOut) * Draft::kRnnIn);
    for (int r = 0; r < Draft::kRnnOut; ++r)
        for (int c = 0; c < Draft::kRnnIn; ++c) w[static_cast<size_t>(r) * Draft::kRnnIn + static_cast<size_t>(c)] = static_cast<uint16_t>((r * 7 + c * 13) & 0xffff);
    std::vector<uint16_t> step, ctx;
    split_rnn_proj(w.data(), step, ctx);
    CHECK(step.size() == 768u * 512u && ctx.size() == 768u * 4608u);
    int bad = 0;
    for (int r = 0; r < Draft::kRnnOut; r += 97)
        for (int c = 0; c < Draft::kRnnIn; ++c) {
            const uint16_t want = static_cast<uint16_t>((r * 7 + c * 13) & 0xffff);
            const uint16_t got = c < 512 ? step[static_cast<size_t>(r) * 512 + static_cast<size_t>(c)] : ctx[static_cast<size_t>(r) * 4608 + static_cast<size_t>(c - 512)];
            bad += want != got ? 1 : 0;
        }
    CHECK(bad == 0);

    // Fold on small sizes against the direct double sum.
    const int V = 5, H = 6, R = 3;
    std::vector<uint16_t> un(static_cast<size_t>(V * H)), hw(static_cast<size_t>(H * R)), hb(static_cast<size_t>(H));
    SplitMix64Source rng(11);
    for (auto& x : un) x = b(static_cast<float>(rng.uniform() * 2.0 - 1.0));
    for (auto& x : hw) x = b(static_cast<float>(rng.uniform() * 2.0 - 1.0));
    for (auto& x : hb) x = b(static_cast<float>(rng.uniform() * 2.0 - 1.0));
    std::vector<uint16_t> fw(static_cast<size_t>(V * R), 0xffff), fb(static_cast<size_t>(V), 0xffff);
    fold_head_rows(un.data(), hw.data(), hb.data(), H, R, 1, 4, fw.data(), fb.data());   // rows 1..3 only
    for (int v = 0; v < V; ++v) {
        const bool in = v >= 1 && v < 4;
        double bias = 0.0;
        for (int h = 0; h < H; ++h) bias += static_cast<double>(f(un[static_cast<size_t>(v * H + h)])) * f(hb[static_cast<size_t>(h)]);
        CHECK(fb[static_cast<size_t>(v)] == (in ? f64_to_bf16(bias) : 0xffff));
        for (int r = 0; r < R; ++r) {
            double acc = 0.0;
            for (int h = 0; h < H; ++h) acc += static_cast<double>(f(un[static_cast<size_t>(v * H + h)])) * f(hw[static_cast<size_t>(h * R + r)]);
            CHECK(fw[static_cast<size_t>(v * R + r)] == (in ? f64_to_bf16(acc) : 0xffff));
        }
    }
    CHECK_THROWS(fold_head_rows(un.data(), hw.data(), hb.data(), 0, R, 0, 1, fw.data(), fb.data()));
    CHECK_THROWS(fold_head_rows(un.data(), hw.data(), hb.data(), H, 0, 0, 1, fw.data(), fb.data()));
    CHECK_THROWS(fold_head_rows(un.data(), hw.data(), hb.data(), H, R, -1, 1, fw.data(), fb.data()));
    CHECK_THROWS(fold_head_rows(un.data(), hw.data(), hb.data(), H, R, 3, 2, fw.data(), fb.data()));
}

void test_context_keys() {
    // Global layer: all committed positions. Local layers: the last 1,024.
    CHECK(draft_context_keys(0, true).lo == 0 && draft_context_keys(0, true).hi == 0);
    CHECK(draft_context_keys(500, true).lo == 0 && draft_context_keys(500, true).hi == 500);
    CHECK(draft_context_keys(1024, true).lo == 0);
    CHECK(draft_context_keys(1025, true).lo == 1 && draft_context_keys(1025, true).hi == 1025);
    CHECK(draft_context_keys(70000, true).lo == 70000 - 1024);
    CHECK(draft_context_keys(70000, false).lo == 0 && draft_context_keys(70000, false).hi == 70000);
    volatile int64_t len = 3000;   // run-time calls too
    const DraftKeyRange local = draft_context_keys(len, true), global = draft_context_keys(len, false);
    CHECK(local.lo == 3000 - 1024 && local.hi == 3000 && global.lo == 0 && global.hi == 3000);
}

}  // namespace

int main(int, char**) {
    test_constants();
    test_elements();
    test_rope_row();
    test_fuse_alpha();
    test_f64_to_bf16();
    test_split_and_fold();
    test_context_keys();
    return test_result("spec_draft_math");
}
