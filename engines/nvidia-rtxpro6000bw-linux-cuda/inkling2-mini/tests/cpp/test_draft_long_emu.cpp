// Host test of the long-context block attention of the batched draft step (node D6,
// kernels/draft_batch_long.cuh) with the CUDA emulation, against the present kernel mxd::k_draft_attn_b<3>, bit
// for bit, and of the host rules of src/spec/draft_batch_long.cuh.
// What this test can show: the index maps (streams, slots, stripes, parts of the dimensions, staged blocks, block
// keys, ring slots) and the order of the arithmetic statements. Both sides use the host math library, so the
// test does not show the bits of the device. The card check is tests/cpp/test_draft_long_card.cpp.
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
#include "mini_test.hpp"

#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/draft_batch.cuh"
#include "kernels/draft_batch_long.cuh"
#include "spec/draft_batch_long.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x243F6A8885A308D3ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
std::vector<uint16_t> rnd_bf16(size_t n, float scale, bool zero = false) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const uint32_t r = rnd32();
        x = zero ? (r % 2 ? 0x0000u : 0x8000u) : r % 37 == 0 ? 0x0000u : r % 41 == 0 ? 0x8000u : f32_to_bf16(rndf(scale));
    }
    return v;
}

template <int DS>
void run_values(const mxd::DraftAttnBArgs& a, int S, const float* segmax, int ns) {
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH * DS), static_cast<unsigned>(S)), static_cast<unsigned>(mxd::kDlThreads),
                   [&] { mxd::k_draft_long_values<3, DS>(a, segmax, ns); });
}

// S streams; stream i uses slot slot[i] with the context positions lo[i] .. hi[i] - 1 in a cache of `cap` slots.
// zero_keys: all keys and queries are zeros of both signs (a zero maximum). shift: the scratch starts at a place
// that is not 16-byte aligned. abl: also run the ablation forms of the benchmark (no compare).
void attn_case(const std::vector<int>& slot, const std::vector<int64_t>& lo, const std::vector<int64_t>& hi, int64_t cap, int slots, const std::vector<int>& stripes,
               bool zero_keys = false, bool shift = false, bool abl = false) {
    const int S = static_cast<int>(slot.size()), H = 6, KH = 2, B = 8;
    int64_t maxkeys = B;
    for (int i = 0; i < S; ++i) maxkeys = std::max(maxkeys, hi[static_cast<size_t>(i)] - lo[static_cast<size_t>(i)] + B);
    maxkeys += 3;
    const int64_t stride = cap * KH * 128 + 64;   // BF16 values between the caches of two slots
    const std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(S) * B * H * 128, 1.0f, zero_keys), kb = rnd_bf16(static_cast<size_t>(S) * B * KH * 128, 1.0f, zero_keys);
    const std::vector<uint16_t> vb = rnd_bf16(static_cast<size_t>(S) * B * KH * 128, 2.0f);
    const std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(slots) * stride, 1.0f, zero_keys), vc = rnd_bf16(static_cast<size_t>(slots) * stride, 2.0f);
    std::vector<float> scratch_mem(static_cast<size_t>(S) * B * H * maxkeys + 8, 7.0f);
    // A 16-byte aligned start (the heap gives one), or 4 B after it.
    float* scratch = scratch_mem.data() + (((reinterpret_cast<uintptr_t>(scratch_mem.data()) & 15) == 0) == shift ? 1 : 0);
    CHECK(((reinterpret_cast<uintptr_t>(scratch) & 15) == 0) == !shift);
    std::vector<uint16_t> ref(static_cast<size_t>(S) * B * H * 128, 0x7fc0u);
    std::vector<float> segmax(static_cast<size_t>(S) * B * H * kDraftLongMaxNs, 3.0f);
    const float scaling = 1.0f / std::sqrt(128.0f);
    std::vector<mxd::DraftStreamInfo> info;
    for (int i = 0; i < S; ++i) info.push_back(mxd::DraftStreamInfo{lo[static_cast<size_t>(i)], hi[static_cast<size_t>(i)], slot[static_cast<size_t>(i)] * stride * 2});
    mxd::DraftAttnBArgs a{q.data(), kb.data(), vb.data(), kc.data(), vc.data(), info.data(), scratch, ref.data(), cap, maxkeys, H, KH, scaling};
    mx_emu::launch(dim3(KH, static_cast<unsigned>(S * B)), 128, [&] { mxd::k_draft_attn_b<3>(a); });
    bool first = true;
    for (int ns : stripes) {
        std::fill(scratch_mem.begin(), scratch_mem.end(), -7.0f);
        std::fill(segmax.begin(), segmax.end(), 3.0f);
        mx_emu::launch(dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(S)), static_cast<unsigned>(mxd::kDlThreads),
                       [&] { mxd::k_draft_long_logits<3>(a, segmax.data(), ns); });
        for (int ds : {1, 2, 4}) {
            if (!first && ds != 1 + (ns % 3 == 0 ? 3 : ns % 3 - 1)) continue;   // all parts with the first stripe count, then one of them
            std::vector<uint16_t> out(ref.size(), 0x7fc0u);
            mxd::DraftAttnBArgs b = a;
            b.out = out.data();
            if (ds == 1) run_values<1>(b, S, segmax.data(), ns);
            else if (ds == 2) run_values<2>(b, S, segmax.data(), ns);
            else run_values<4>(b, S, segmax.data(), ns);
            CHECK(out == ref);
            if (out != ref) std::fprintf(stderr, "attn_case S=%d cap=%lld ns=%d ds=%d differs\n", S, static_cast<long long>(cap), ns, ds);
        }
        first = false;
    }
    if (zero_keys) {
        // Each logit is a zero, so each weight is 1 and each output is the mean of the values in key order.
        bool finite = true;
        for (uint16_t x : ref) finite = finite && (x & 0x7f80u) != 0x7f80u;
        CHECK(finite);
    }
    if (abl) {
        std::vector<uint16_t> out(ref.size(), 0x7fc0u);
        mxd::DraftAttnBArgs b = a;
        b.out = out.data();
        const dim3 grid(static_cast<unsigned>(KH), static_cast<unsigned>(S));
        mx_emu::launch(grid, static_cast<unsigned>(mxd::kDlThreads), [&] { mxd::k_draft_long_logits<3, 1>(a, segmax.data(), 1); });
        mx_emu::launch(grid, static_cast<unsigned>(mxd::kDlThreads), [&] { mxd::k_draft_long_logits<3, 2>(a, segmax.data(), 1); });
        mx_emu::launch(grid, static_cast<unsigned>(mxd::kDlThreads), [&] { mxd::k_draft_long_values<3, 1, 2>(b, segmax.data(), 1); });
        bool written = true;
        for (uint16_t x : out) written = written && x != 0x7fc0u;
        CHECK(written);
    }
}

void test_attn() {
    attn_case({0}, {0}, {1}, 64, 1, {1, 2});                                  // one context key; a stripe with no key
    attn_case({2, 0}, {0, 0}, {120, 130}, 256, 3, {1, 3});                     // exactly one block; a block and a part
    attn_case({1, 0, 2}, {36, 0, 936}, {100, 64, 1000}, 64, 3, {2});           // ring: full window, slots that wrap
    attn_case({0}, {0}, {300}, 512, 1, {1, 2, 5}, false, true, true);          // 3 blocks, 5 stripes, scratch not aligned, ablations
    attn_case({1, 0}, {0, 0}, {140, 20}, 256, 2, {2}, true);                   // zero maximum
}

void test_rules() {
    CHECK(mxd::draft_long_l(0, 0, 0, 0, 24, 100) == 0);
    CHECK(mxd::draft_long_l(2, 3, 5, 7, 24, 100) == 2 * 8 * 24 * 100 + 3 * 24 * 100 + 5 * 24 + 7);
    CHECK(mxd::draft_long_l(1, 7, 99, 23, 24, 100) == 2 * 8 * 24 * 100 - 1);   // the last place of stream 1
    const DraftLongSwitches d;
    CHECK(d.mode == 1 && d.local && !d.prof && !d.stats && d.ns == 0 && d.ds == 0);
    // Plan: stripes by waves of 188 CTAs, parts by the CTA count.
    CHECK(draft_long_cost(128, 1) == 1000 && draft_long_cost(128, 7) == 714 && draft_long_cost(64, 8) == 375);
    DraftLongPlan p = draft_long_plan(16, 8, true, d);
    CHECK(p.ns == 7 && p.ds == 1);
    p = draft_long_plan(8, 8, true, d);
    CHECK(p.ns == 8 && p.ds == 2);
    p = draft_long_plan(2, 8, true, d);
    CHECK(p.ns == 11 && p.ds == 4);
    p = draft_long_plan(12, 8, true, d);
    CHECK(p.ds == 1);
    p = draft_long_plan(1, 8, true, d);
    CHECK(p.ns >= 1 && p.ns <= kDraftLongMaxNs && p.ds == 4);
    // Few key blocks: at most 2 stripes.
    p = draft_long_plan(16, 8, false, d);
    CHECK(p.ns == 1 && p.ds == 1);
    p = draft_long_plan(8, 8, false, d);
    CHECK(p.ns == 2 && p.ds == 2);
    p = draft_long_plan(2, 8, false, d);
    CHECK(p.ns == 2 && p.ds == 4);
    DraftLongSwitches g = d;
    g.ns = 5;
    g.ds = 2;
    p = draft_long_plan(16, 8, true, g);
    CHECK(p.ns == 5 && p.ds == 2);
    // Use: only at long context, only with 3 heads per key group; mode 2 alternates from the present kernel.
    CHECK(draft_long_use(d, true, 24, 8, 0) && draft_long_use(d, true, 24, 8, 1));
    CHECK(!draft_long_use(d, false, 24, 8, 0) && !draft_long_use(d, true, 16, 8, 0));
    DraftLongSwitches off = d;
    off.mode = 0;
    CHECK(!draft_long_use(off, true, 24, 8, 0) && !draft_long_use(off, true, 24, 8, 1));
    DraftLongSwitches alt = d;
    alt.mode = 2;
    CHECK(!draft_long_use(alt, true, 24, 8, 0) && draft_long_use(alt, true, 24, 8, 1) && !draft_long_use(alt, true, 24, 8, 2) && !draft_long_use(alt, false, 24, 8, 1));
    // The local layers and the global layer at short context: not with MX_DRAFT_LONG_LOCAL=0.
    DraftLongSwitches noloc = d;
    noloc.local = false;
    CHECK(!draft_long_use_local(noloc, true, 24, 8, 1) && !draft_long_use_local(noloc, false, 24, 8, 1));
    DraftLongSwitches loc = d;
    CHECK(draft_long_use_local(loc, true, 24, 8, 0) && draft_long_use_local(loc, false, 24, 8, 0) && !draft_long_use_local(loc, false, 16, 8, 0));
    loc.mode = 2;
    CHECK(!draft_long_use_local(loc, true, 24, 8, 0) && draft_long_use_local(loc, true, 24, 8, 1) && !draft_long_use_local(loc, false, 24, 8, 1));
    loc.mode = 0;
    CHECK(!draft_long_use_local(loc, true, 24, 8, 1) && !draft_long_use_local(loc, false, 24, 8, 1));
    // Switches from the environment.
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    DraftLongSwitches s = read_draft_long_switches(get);
    CHECK(s.mode == 1 && s.local && !s.prof && !s.stats && s.ns == 0 && s.ds == 0);
    env = {{"MX_DRAFT_LONG_LOCAL", "0"}, {"MX_DRAFT_PROF", "1"}};
    s = read_draft_long_switches(get);
    CHECK(!s.local && s.prof);
    env = {{"MX_DRAFT_LONG", "2"}, {"MX_FAST_STATS", "1"}, {"MX_DRAFT_LONG_NS", "32"}, {"MX_DRAFT_LONG_DS", "4"}, {"MX_REF", ""}};
    s = read_draft_long_switches(get);
    CHECK(s.mode == 2 && s.stats && s.ns == 32 && s.ds == 4);
    env = {{"MX_DRAFT_LONG", "0"}};
    CHECK(read_draft_long_switches(get).mode == 0);
    env = {{"MX_REF", "1"}};
    CHECK(read_draft_long_switches(get).mode == 0);
    env = {{"MX_REF", "0"}, {"MX_DRAFT_LONG", "1"}};
    CHECK(read_draft_long_switches(get).mode == 1);
    for (const char* bad : {"MX_DRAFT_LONG=3", "MX_DRAFT_LONG=x", "MX_DRAFT_LONG=-1", "MX_DRAFT_LONG_LOCAL=2", "MX_DRAFT_PROF=2", "MX_DRAFT_LONG_NS=33", "MX_DRAFT_LONG_DS=3", "MX_DRAFT_LONG_DS=5", "MX_FAST_STATS=2", "MX_REF=1x"}) {
        const std::string b = bad;
        env = {{b.substr(0, b.find('=')), b.substr(b.find('=') + 1)}};
        bool threw = false;
        try {
            read_draft_long_switches(get);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    // Counters.
    DraftLongCounters c;
    CHECK(draft_long_counters_json(alt, c) ==
          "{\"mx_draft_long_stats\": 1, \"mode\": 2, \"local\": 1, \"ns\": 0, \"ds\": 0, \"steps_present\": 0, \"steps_long\": 0, \"ms_present\": 0.0000, \"ms_long\": 0.0000, \"ms_min_present\": 0.0000, \"ms_min_long\": 0.0000}");
    c.add(false, 16.0);
    c.add(false, 14.0);
    c.add(true, 2.0);
    c.add(true, 3.0);
    c.add(true, 1.5);
    c.add(true, 3.5);
    CHECK(c.steps[0] == 2 && c.steps[1] == 4 && c.ms[0] == 30.0 && c.ms[1] == 10.0);
    CHECK(draft_long_counters_json(g, c) ==
          "{\"mx_draft_long_stats\": 1, \"mode\": 1, \"local\": 1, \"ns\": 5, \"ds\": 2, \"steps_present\": 2, \"steps_long\": 4, \"ms_present\": 15.0000, \"ms_long\": 2.5000, \"ms_min_present\": 14.0000, \"ms_min_long\": 1.5000}");
    // Parts of a draft step (MX_DRAFT_PROF).
    DraftProf pr;
    CHECK(draft_prof_json(pr) ==
          "{\"mx_draft_prof\": 1, \"steps\": 0, \"setup_ms\": 0.0000, \"layer_dense_ms\": 0.0000, \"attn_local_ms\": 0.0000, \"attn_global_ms\": 0.0000, "
          "\"head_dense_ms\": 0.0000, \"recurrent_steps_ms\": 0.0000, \"copy_out_ms\": 0.0000}");
    pr.steps = 2;
    for (int k = 0; k < kDpCount; ++k) pr.ms[k] = 2.0 * (k + 1);
    CHECK(draft_prof_json(pr) ==
          "{\"mx_draft_prof\": 1, \"steps\": 2, \"setup_ms\": 1.0000, \"layer_dense_ms\": 2.0000, \"attn_local_ms\": 3.0000, \"attn_global_ms\": 4.0000, "
          "\"head_dense_ms\": 5.0000, \"recurrent_steps_ms\": 6.0000, \"copy_out_ms\": 7.0000}");
}

}  // namespace

int main() {
    test_rules();
    test_attn();
    return test_result("test_draft_long_emu");
}
