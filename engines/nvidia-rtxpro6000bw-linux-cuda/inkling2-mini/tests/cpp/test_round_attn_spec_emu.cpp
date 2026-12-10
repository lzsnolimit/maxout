// Host test of the verify-round attention kernels of node D4 (kernels/decode_attn_spec.cuh) with the CUDA
// emulation (tests/cpp/cuda_emu.hpp), against the present verify kernel mxd::k_spec_attn_blk<3>, bit for bit,
// and of the host rules of src/engine/round_attn_spec.hpp.
// What this test can show: the index maps (runs, stripes, parts of the dimensions, staged blocks, keys of the
// run from the round buffer, row offsets) and the order of the arithmetic statements. Both sides use the host
// math library, so the test does not show the bits of the device. The card check is
// tests/cpp/test_round_attn_spec_card.cpp.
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
#include "kernels/decode_round.cuh"
#include "kernels/decode_attn_spec.cuh"
#include "engine/round_attn_spec.hpp"

using namespace mx;

namespace {

uint64_t g_seed = 0x452821E638D01377ull;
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

// GLOB: the instance of the kernel (node D7): 0 general, 1 a global layer.
template <int DS, int GLOB = 0>
void run_values(const mxk::AttnArgs& a, int runs, const int64_t* pos, const int64_t* off, const int32_t* t0, const int32_t* len, const float* segmax,
                int ns) {
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH * DS), static_cast<unsigned>(runs)), static_cast<unsigned>(mxsl::kSpecThreads),
                   [&] { mxsl::k_spec_long_values<3, DS, 0, GLOB>(a, pos, off, t0, len, segmax, ns); });
}
template <int GLOB>
void run_logits(const mxk::AttnArgs& a, int runs, const int64_t* pos, const int64_t* off, const int32_t* t0, const int32_t* len, float* segmax, int ns) {
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH * ns), static_cast<unsigned>(runs)), static_cast<unsigned>(mxsl::kSpecThreads),
                   [&] { mxsl::k_spec_long_logits<3, 0, GLOB>(a, pos, off, t0, len, segmax, ns); });
}
template <int GLOB>
void run_values_ds(int v, const mxk::AttnArgs& a, int runs, const int64_t* pos, const int64_t* off, const int32_t* t0, const int32_t* len,
                   const float* segmax, int ns) {
    if (v == 0) run_values<1, GLOB>(a, runs, pos, off, t0, len, segmax, ns);
    else if (v == 1) run_values<2, GLOB>(a, runs, pos, off, t0, len, segmax, ns);
    else run_values<4, GLOB>(a, runs, pos, off, t0, len, segmax, ns);
}

struct RunDef {
    int slot;       // stream
    int64_t pos0;   // position of the first row
    int len;        // rows (1..8)
};

// The runs in round order; S streams of cap slots (KH x 128 values per slot).
// zero_keys: all keys and queries are zero, so each logit is zero or a relative logit (a zero maximum).
// window 0: a global layer; else a local layer with a ring of cap slots.
void attn_case(const std::vector<RunDef>& runs, int S, int64_t cap, const std::vector<int>& stripes, bool zero_keys = false, int window = 0) {
    const int H = 6, KH = 2, extent = 16;
    int R = 0;
    for (const RunDef& r : runs) R += r.len;
    const int64_t maxkeys = window > 0 ? window + (cap % 3 == 0 ? 7 : 0) : cap + 1;   // local: the scratch of a small engine (window keys) or a larger one
    const int64_t per = cap * KH * 128, stride = per + 64;
    std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(R) * H * 128, 1.0f), rel = rnd_bf16(static_cast<size_t>(R) * H * extent, 1.0f);
    std::vector<uint16_t> gate = rnd_bf16(static_cast<size_t>(R) * H * 128, 2.0f), sink = rnd_bf16(static_cast<size_t>(R) * H, 2.0f);
    std::vector<uint16_t> kc = rnd_bf16(static_cast<size_t>(R) * KH * 128, 1.0f), vc = rnd_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    std::vector<uint16_t> kcache = rnd_bf16(static_cast<size_t>(S) * stride, 1.0f), vcache = rnd_bf16(static_cast<size_t>(S) * stride, 2.0f);
    if (zero_keys) {
        std::fill(kcache.begin(), kcache.end(), uint16_t{0});
        std::fill(kc.begin(), kc.end(), uint16_t{0});
        std::fill(rel.begin(), rel.end(), uint16_t{0x8000u});   // -0
    }
    std::vector<float> scratch(static_cast<size_t>(R) * H * maxkeys, 5.0f);
    std::vector<uint16_t> ref_out(static_cast<size_t>(R) * H * 128, 0x7fc0u), out(ref_out.size());
    std::vector<int64_t> pos, off;
    std::vector<int32_t> rowj, t0s, lens;
    for (const RunDef& r : runs) {
        t0s.push_back(static_cast<int32_t>(pos.size()));
        lens.push_back(r.len);
        for (int j = 0; j < r.len; ++j) {
            pos.push_back(r.pos0 + j);
            off.push_back(r.slot * stride * 2);
            rowj.push_back(j);
        }
    }
    const int nruns = static_cast<int>(runs.size());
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
    a.out = ref_out.data();
    a.pos0 = -1;
    a.cap = cap;
    a.maxkeys = maxkeys;
    a.window = window;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(R)), 128, [&] { mxd::k_spec_attn_blk<3>(a, pos.data(), off.data(), rowj.data()); });
    a.out = out.data();
    int variant = 0;
    for (int ns : stripes) {
        // One value kernel per stripe count, in rotation.
        std::fill(scratch.begin(), scratch.end(), -7.0f);
        std::fill(out.begin(), out.end(), uint16_t{0x7fc1u});
        std::vector<float> segmax(static_cast<size_t>(R) * H * ns, 1e30f);   // a wrong value where no stripe writes
        mx_emu::launch(dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(nruns)), static_cast<unsigned>(mxsl::kSpecThreads),
                       [&] { mxsl::k_spec_long_logits<3>(a, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns); });
        const int v = variant++ % 3;
        if (v == 0) run_values<1>(a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns);
        else if (v == 1) run_values<2>(a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns);
        else run_values<4>(a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns);
        const bool same = out == ref_out;
        CHECK(same);
        if (!same) {
            size_t diff = 0;
            for (size_t i = 0; i < out.size(); ++i) diff += out[i] != ref_out[i];
            std::fprintf(stderr, "attn_case runs=%d R=%d cap=%lld ns=%d ds=%d differs in %zu values\n", nruns, R, static_cast<long long>(cap), ns, 1 << v, diff);
        }
        if (window != 0) continue;
        // Node D7, a global layer: the instance of the kernels for a global layer gives the bits of the reference.
        std::fill(scratch.begin(), scratch.end(), -7.0f);
        std::fill(out.begin(), out.end(), uint16_t{0x7fc1u});
        std::fill(segmax.begin(), segmax.end(), 1e30f);
        run_logits<1>(a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns);
        run_values_ds<1>(v, a, nruns, pos.data(), off.data(), t0s.data(), lens.data(), segmax.data(), ns);
        const bool same_global = out == ref_out;
        CHECK(same_global);
        if (!same_global)
            std::fprintf(stderr, "attn_case (instance for a global layer) runs=%d R=%d cap=%lld ns=%d ds=%d differs\n", nruns, R,
                         static_cast<long long>(cap), ns, 1 << v);
    }
}

void test_attn() {
    attn_case({{0, 0, 8}}, 1, 64, {1, 3, 2});                                       // empty cache: the keys of the run only; stripes with no key
    attn_case({{0, 0, 1}}, 1, 64, {1, 2, 3});                                       // one row, one key
    attn_case({{1, 5, 8}, {0, 40, 3}, {2, 0, 1}}, 3, 64, {1, 2, 3});                // runs of 8, 3 and 1 rows; distances above the extent
    attn_case({{5, 130, 8}, {1, 17, 5}, {3, 1290, 8}, {0, 1, 2}}, 6, 1300, {1, 2, 3, 5, 4, 7});   // streams that are not adjacent; several blocks
    attn_case({{2, 120, 8}, {0, 121, 8}, {1, 127, 8}}, 3, 600, {1, 2, 3});          // the run crosses the block edge at 128 keys
    attn_case({{1, 128, 8}, {0, 248, 8}, {2, 256, 7}}, 3, 600, {2, 4, 1});          // run at the start of a block; run that ends at a block edge
    attn_case({{0, 376, 8}, {1, 383, 2}, {2, 504, 8}, {3, 63, 6}}, 4, 600, {1, 2, 5});   // edges of the piece loads
    attn_case({{0, 200, 8}, {1, 3, 4}}, 2, 300, {2, 1, 3}, true);                   // zero logits: a zero maximum
    attn_case({{0, 291, 8}}, 1, 299, {1, 2, 3});                                    // last position of the cache
    attn_case({{2, 0, 8}, {0, 120, 8}, {1, 249, 8}, {3, 391, 8}}, 4, 400, {2, 3, 1});   // node D7: each run has 8 rows (empty cache, block edges)
    attn_case({{1, 30, 7}, {0, 200, 1}, {2, 0, 4}}, 3, 300, {1, 2, 3});              // node D7: no run of 8 rows
    // Local layers: window 160, ring of 160 slots.
    attn_case({{0, 0, 8}, {1, 100, 5}, {2, 151, 8}}, 3, 160, {1, 2, 3}, false, 160);              // window not full
    attn_case({{1, 152, 8}, {0, 155, 8}, {2, 159, 8}, {3, 160, 3}}, 4, 160, {1, 2, 3}, false, 160);   // the window gets full inside the run
    attn_case({{2, 1000, 8}, {0, 5003, 7}, {1, 317, 1}, {3, 639, 8}}, 4, 160, {2, 1, 3}, false, 160);  // full window, the ring wraps
    attn_case({{0, 700, 8}, {1, 257, 8}}, 2, 257, {1, 2, 3}, false, 250);                         // ring larger than the window; 2 blocks
    attn_case({{0, 900, 8}, {1, 131, 6}}, 2, 129, {3, 2, 1}, true, 130);                          // zero maximum; window at a block edge
    attn_case({{0, 300, 8}, {1, 121, 8}, {2, 127, 3}, {3, 128, 8}, {4, 4000, 5}}, 5, 128, {1, 2}, false, 128);   // scratch of window keys, one block
}

void test_rules() {
    CHECK(mxsl::kSpecThreads == 640 && mxsl::kSpecWorkers == 384 && mxsl::kSpecNr == kAttnSpecRunRows);
    CHECK(mxsl::spec_l(2, 8, 5, 7, 23, 3, 24, 1000) == 2 * 24 * 1000 + 5 * 8 * 3 * 1000 + 7 * 24 + 23);
    CHECK(mxsl::spec_l(0, 1, 7, 999, 2, 3, 24, 1000) == 24 * 1000 - 1);   // the last value of the scratch rows of a run of one row
    CHECK(mxsl::spec_l(2, 8, 5, 1006, 23, 3, 24, 1000) == mxsl::spec_l(2, 8, 5, 6, 23, 3, 24, 1000));   // union key above maxkeys: place u - maxkeys
    CHECK(mxsl::spec_l(3, 8, 0, 0, 0, 3, 24, 1000) % 4 == 0 && mxsl::spec_l(3, 8, 5, 77, 4, 3, 24, 1001) % 4 == 0);   // 16-byte pieces of a full run
    AttnSpecSwitches sw;
    CHECK(sw.on && sw.local && sw.shrt && !sw.ref && !sw.stats && sw.ns == 0 && sw.ds == 0);
    CHECK(sw.glob == 1 && sw.alt == 8);
    {
        // Node D7: the instance of the kernels by the layer kind.
        CHECK(attn_spec_global_inst(sw, true) && !attn_spec_global_inst(sw, false));
        AttnSpecSwitches f = sw;
        f.glob = 0;
        CHECK(!attn_spec_global_inst(f, true) && !attn_spec_global_inst(f, false));
        f.glob = 2;
        CHECK(attn_spec_global_inst(f, true) && !attn_spec_global_inst(f, false));
    }
    {
        // Stripes: waves / stripes within 10 % of the best count (188 SMs).
        CHECK(attn_spec_cost(64, 1) == 1000 && attn_spec_cost(64, 2) == 500 && attn_spec_cost(64, 3) == 666 && attn_spec_cost(64, 8) == 375);
        const AttnSpecPlan p8 = attn_spec_plan(8, 8, true, sw), p16 = attn_spec_plan(16, 8, true, sw), p1 = attn_spec_plan(1, 8, true, sw),
                           p64 = attn_spec_plan(64, 8, true, sw), p2 = attn_spec_plan(2, 8, true, sw);
        CHECK(p8.ns == 8 && p16.ns == 7 && p2.ns == 11 && p1.ns == 21 && p64.ns == 4);
        CHECK(p1.ds == 4 && p2.ds == 4 && p64.ds == 1 && p16.ds == 1 && p8.ds == 2);
        const AttnSpecPlan s8 = attn_spec_plan(8, 8, false, sw), s16 = attn_spec_plan(16, 8, false, sw), s64 = attn_spec_plan(64, 8, false, sw);
        CHECK(s8.ns == kAttnSpecShortNs && s8.ds == 2 && s16.ns == 1 && s16.ds == 1 && s64.ns == 1 && s64.ds == 1);
        AttnSpecSwitches f = sw;
        f.ns = 5;
        f.ds = 2;
        const AttnSpecPlan pf = attn_spec_plan(16, 8, false, f);
        CHECK(pf.ns == 5 && pf.ds == 2);
    }
    // decide: 0 = run. Arguments: global, is_long, present_ok, runs, H, KH, window, max_pos, cap, maxkeys.
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 0, 19000, 20000, 20000) == 0);
    CHECK(attn_spec_decide(sw, true, false, true, 8, 24, 8, 0, 600, 20000, 20000) == 0);            // global layer at short context
    CHECK(attn_spec_decide(sw, false, false, true, 8, 24, 8, 1024, 19000, 1024, 20000) == 0);       // local layer
    CHECK(attn_spec_decide(sw, false, true, true, 8, 24, 8, 1024, 19000, 1023, 20000) == 0);        // ring of window - 1 slots
    CHECK(attn_spec_decide(sw, false, true, true, 8, 24, 8, 1024, 19000, 1022, 20000) == 1 + kAsShape);
    CHECK(attn_spec_decide(sw, false, true, true, 8, 24, 8, 1024, 19000, 1024, 1023) == 1 + kAsShape);   // a row does not fit the scratch
    CHECK(attn_spec_decide(sw, false, true, true, 8, 24, 8, 1024, 19000, 1024, 1024) == 0);
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 1024, 19000, 20000, 20000) == 1 + kAsShape);  // layer kind and window do not fit
    CHECK(attn_spec_decide(sw, false, true, true, 8, 24, 8, 0, 19000, 20000, 20000) == 1 + kAsShape);
    CHECK(attn_spec_decide(sw, true, true, false, 8, 24, 8, 0, 19000, 20000, 20000) == 1 + kAsShape);    // the engine would not run a staged verify kernel
    CHECK(attn_spec_decide(sw, true, true, true, 0, 24, 8, 0, 19000, 20000, 20000) == 1 + kAsShape);
    CHECK(attn_spec_decide(sw, true, true, true, kAttnSpecMaxRuns + 1, 24, 8, 0, 19000, 20000, 20000) == 1 + kAsShape);
    CHECK(attn_spec_decide(sw, true, true, true, kAttnSpecMaxRuns, 24, 8, 0, 19000, 20000, 20000) == 0);
    CHECK(attn_spec_decide(sw, true, true, true, 8, 16, 8, 0, 19000, 20000, 20000) == 1 + kAsShape);     // not 3 heads per key group
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 0, 0, 19000, 20000, 20000) == 1 + kAsShape);
    CHECK(attn_spec_decide(sw, true, true, true, 8, 3 * 22, 22, 0, 19000, 20000, 20000) == 1 + kAsShape);  // more heads than the buffer holds
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 0, 20001, 20000, 30000) == 1 + kAsShape);     // position above the cache
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 0, 20000, 20000, 30000) == 0);
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 0, 20000, 30000, 20000) == 1 + kAsShape);     // more keys than the scratch holds
    CHECK(attn_spec_decide(sw, true, true, true, 8, 24, 8, 0, 19999, 30000, 20000) == 0);
    AttnSpecSwitches off = sw;
    off.on = false;
    CHECK(attn_spec_decide(off, true, true, true, 8, 24, 8, 0, 19000, 20000, 20000) == 1 + kAsSwitch);
    off = sw;
    off.local = false;
    CHECK(attn_spec_decide(off, false, false, true, 8, 24, 8, 1024, 19000, 1024, 20000) == 1 + kAsSwitch);
    CHECK(attn_spec_decide(off, true, false, true, 8, 24, 8, 0, 600, 20000, 20000) == 0);
    off = sw;
    off.shrt = false;
    CHECK(attn_spec_decide(off, true, false, true, 8, 24, 8, 0, 600, 20000, 20000) == 1 + kAsSwitch);
    CHECK(attn_spec_decide(off, true, true, true, 8, 24, 8, 0, 19000, 20000, 20000) == 0);
    CHECK(attn_spec_decide(off, false, false, true, 8, 24, 8, 1024, 19000, 1024, 20000) == 0);

    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    AttnSpecSwitches s = read_attn_spec_switches(get);
    CHECK(s.on && s.local && s.shrt && !s.ref && !s.stats && s.ns == 0 && s.ds == 0);
    env = {{"MX_REF", "1"}};
    s = read_attn_spec_switches(get);
    CHECK(s.ref && !s.on);
    env = {{"MX_ATTN_SPEC", "0"}, {"MX_FAST_STATS", "1"}};
    s = read_attn_spec_switches(get);
    CHECK(!s.on && s.stats);
    env = {{"MX_ATTN_SPEC_LOCAL", "0"}, {"MX_ATTN_SPEC_SHORT", "0"}};
    s = read_attn_spec_switches(get);
    CHECK(s.on && !s.local && !s.shrt);
    env = {{"MX_ATTN_SPEC", "1"}, {"MX_ATTN_SPEC_NS", "4"}, {"MX_ATTN_SPEC_DS", "4"}, {"MX_REF", ""}};
    s = read_attn_spec_switches(get);
    CHECK(s.on && s.ns == 4 && s.ds == 4);
    CHECK(s.glob == 1 && s.alt == 8);
    env = {{"MX_ATTN_SPEC_GLOBAL", "0"}};
    s = read_attn_spec_switches(get);
    CHECK(s.on && s.glob == 0 && s.alt == 8);
    env = {{"MX_ATTN_SPEC_GLOBAL", "2"}, {"MX_ATTN_SPEC_ALT", "16"}};
    s = read_attn_spec_switches(get);
    CHECK(s.glob == 2 && s.alt == 16);
    env = {{"MX_ATTN_SPEC_GLOBAL", "1"}, {"MX_ATTN_SPEC_ALT", ""}};
    s = read_attn_spec_switches(get);
    CHECK(s.glob == 1 && s.alt == 8);
    for (const char* bad : {"MX_ATTN_SPEC=2", "MX_ATTN_SPEC=x", "MX_REF=11", "MX_ATTN_SPEC_NS=33", "MX_ATTN_SPEC_NS=2k", "MX_ATTN_SPEC_NS=-1",
                            "MX_ATTN_SPEC_DS=3", "MX_ATTN_SPEC_DS=5", "MX_ATTN_SPEC_LOCAL=2", "MX_ATTN_SPEC_SHORT=y", "MX_ATTN_SPEC_GLOBAL=3",
                            "MX_ATTN_SPEC_GLOBAL=10", "MX_ATTN_SPEC_GLOBAL=x", "MX_ATTN_SPEC_ALT=0", "MX_ATTN_SPEC_ALT=4097",
                            "MX_ATTN_SPEC_ALT=8x"}) {
        const std::string kv = bad;
        const size_t eq = kv.find('=');
        env = {{kv.substr(0, eq), kv.substr(eq + 1)}};
        CHECK_THROWS(read_attn_spec_switches(get));
    }
    AttnSpecCounters c;
    c.calls = 3;
    c.launches = 6;
    c.fallback[kAsShape] = 2;
    const std::string j = attn_spec_counters_json(sw, c);
    CHECK(j.find("\"mx_attn_spec_stats\": 1") != std::string::npos && j.find("\"calls\": 3") != std::string::npos &&
          j.find("\"launches\": 6") != std::string::npos && j.find("\"fallback_shape\": 2") != std::string::npos && j.back() == '}');
    CHECK(j.find("\"global\": 1, \"alt\": 8, \"calls_global\": 0}") != std::string::npos && j.find("alt_ms") == std::string::npos);
    c.calls_global = 5;
    c.alt_ms[0] = {1.5, 2.25};
    c.alt_ms[1] = {0.5};
    AttnSpecSwitches a2 = sw;
    a2.glob = 2;
    const std::string j2 = attn_spec_counters_json(a2, c);
    CHECK(j2.find("\"global\": 2, \"alt\": 8, \"calls_global\": 5, \"alt_ms_general\": [1.500, 2.250], \"alt_ms_global\": [0.500]}") != std::string::npos);
}

}  // namespace

int main() {
    test_attn();
    test_rules();
    return test_result("test_round_attn_spec_emu");
}
