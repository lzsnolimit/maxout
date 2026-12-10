// Host test of the long-context attention kernels of node D3 (kernels/decode_attn_long.cuh) with the CUDA
// emulation (tests/cpp/cuda_emu.hpp), against the present round kernel mxd::k_dec_attn_blk<3>, bit for bit, and
// of the host rules of src/engine/round_attn_long.hpp.
// What this test can show: the index maps (stripes, parts of the dimensions, staged blocks, own key and value,
// row offsets) and the order of the arithmetic statements. Both sides use the host math library, so the test
// does not show the bits of the device. The card check is tests/cpp/test_round_attn_long_card.cpp.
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
#include "kernels/decode_attn_long.cuh"
#include "engine/round_attn_long.hpp"

using namespace mx;

namespace {

uint64_t g_seed = 0xA4093822299F31D0ull;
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

template <int DS>
void run_values(const mxk::AttnArgs& a, int R, const int64_t* pos, const int64_t* off, const float* segmax, int ns, int aos) {
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH * DS), static_cast<unsigned>(R)), static_cast<unsigned>(mxl::long_values_threads(3, DS)),
                   [&] { mxl::k_long_values<3, DS>(a, pos, off, segmax, ns, aos); });
}

// R rows; row t reads the cache of stream slot_of[t] (S streams of cap slots, KH x 128 values per slot).
// zero_keys: all keys and queries are zero, so each logit is zero or a relative logit (a zero maximum).
void attn_case(int R, int S, int64_t cap, const std::vector<int>& slot_of, const std::vector<int64_t>& pos_of, const std::vector<int>& stripes,
               bool zero_keys = false) {
    const int H = 6, KH = 2, extent = 16;
    const int64_t maxkeys = cap + 1;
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
    std::vector<int64_t> off(static_cast<size_t>(R));
    for (int t = 0; t < R; ++t) off[static_cast<size_t>(t)] = slot_of[static_cast<size_t>(t)] * stride * 2;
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
    a.window = 0;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(R)), 128, [&] { mxd::k_dec_attn_blk<3>(a, pos_of.data(), off.data()); });
    a.out = out.data();
    int variant = 0;
    for (int ns : stripes) {
        for (int aos : {0, 1}) {
            // One value kernel per logit variant, in rotation: each DS is used with each layout in a case with 2 stripe counts or more.
            std::fill(scratch.begin(), scratch.end(), -7.0f);
            std::fill(out.begin(), out.end(), uint16_t{0x7fc1u});
            std::vector<float> segmax(static_cast<size_t>(R) * H * ns, 1e30f);   // a wrong value where no stripe writes
            mx_emu::launch(dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(R)), static_cast<unsigned>(mxl::long_logits_threads(3)),
                           [&] { mxl::k_long_logits<3>(a, pos_of.data(), off.data(), segmax.data(), ns, aos); });
            const int v = variant++ % 3;
            if (v == 0) run_values<1>(a, R, pos_of.data(), off.data(), segmax.data(), ns, aos);
            else if (v == 1) run_values<2>(a, R, pos_of.data(), off.data(), segmax.data(), ns, aos);
            else run_values<4>(a, R, pos_of.data(), off.data(), segmax.data(), ns, aos);
            const bool same = out == ref_out;
            CHECK(same);
            if (!same) std::fprintf(stderr, "attn_case R=%d cap=%lld ns=%d aos=%d ds=%d differs\n", R, static_cast<long long>(cap), ns, aos, 1 << v);
        }
    }
}

void test_attn() {
    attn_case(1, 1, 64, {0}, {0}, {1, 3, 2});                               // one key: the own key only; stripes with no key
    attn_case(3, 3, 64, {0, 1, 2}, {5, 0, 40}, {1, 2});                     // different positions, distances above the extent
    attn_case(4, 6, 1300, {5, 1, 3, 0}, {130, 17, 1299, 1}, {1, 2, 3, 5});  // streams that are not adjacent; full cache; several blocks and stripes
    attn_case(3, 3, 600, {2, 0, 1}, {127, 128, 255}, {1, 2, 3});            // block edges: 128, 129 and 256 keys
    attn_case(3, 3, 600, {1, 0, 2}, {256, 383, 511}, {2, 4});               // 257 keys (own key alone in a block), 384 and 512 keys
    attn_case(4, 4, 600, {0, 1, 2, 3}, {31, 32, 63, 95}, {1, 2});           // edges of the loader rounds: 32, 33, 64 and 96 keys
    attn_case(2, 2, 300, {0, 1}, {200, 3}, {2, 1, 3}, true);                // zero logits: a zero maximum
}

void test_rules() {
    CHECK(mxl::long_logits_threads(3) == 896 && mxl::long_values_threads(3, 1) == 896 && mxl::long_values_threads(3, 2) == 704 && mxl::long_values_threads(3, 4) == 608);
    {
        const mxl::LongL s = mxl::long_l(0, 2, 5, 3, 24, 1000), o = mxl::long_l(1, 2, 5, 3, 24, 1000);
        CHECK(s.base == (2 * 24 + 15) * 1000 && s.sh == 1000 && s.sj == 1);
        CHECK(o.base == 2 * 24 * 1000 + 15 && o.sh == 1 && o.sj == 24);
    }
    AttnLongSwitches sw;
    CHECK(sw.on && !sw.ref && sw.aos && sw.ns == 0 && sw.ds == 0);
    // plan: the CTA targets of the two launches.
    {
        const AttnLongPlan p16 = attn_long_plan(16, 8, sw), p1 = attn_long_plan(1, 8, sw), p4 = attn_long_plan(4, 8, sw), p64 = attn_long_plan(64, 8, sw);
        CHECK(p16.ns * 8 * 16 >= kAttnLongLogitCtas && (p16.ns - 1) * 8 * 16 < kAttnLongLogitCtas);
        CHECK(p4.ns * 8 * 4 >= kAttnLongLogitCtas && p1.ns == 16 && p64.ns == 1 && attn_long_plan(1, 2, sw).ns == kAttnLongMaxNs);
        CHECK(p16.ds * 8 * 16 >= kAttnLongValueCtas && p64.ds == 1 && p1.ds == 4 && (p4.ds * 32 >= kAttnLongValueCtas || p4.ds == 4));
        AttnLongSwitches f = sw;
        f.ns = 5;
        f.ds = 2;
        const AttnLongPlan pf = attn_long_plan(16, 8, f);
        CHECK(pf.ns == 5 && pf.ds == 2);
    }
    // decide: 0 = run.
    CHECK(attn_long_decide(sw, true, true, 16, 24, 8, 83000) == 0);
    CHECK(attn_long_decide(sw, true, true, 16, 24, 8, sw.min_keys - 1) == 0);
    CHECK(attn_long_decide(sw, true, true, 16, 24, 8, sw.min_keys - 2) == 1 + kAlShort);
    CHECK(attn_long_decide(sw, false, true, 16, 24, 8, 83000) == 1 + kAlShape);    // the engine would not run the block kernel
    CHECK(attn_long_decide(sw, true, false, 16, 24, 8, 83000) == 1 + kAlShape);    // local layer
    CHECK(attn_long_decide(sw, true, true, 0, 24, 8, 83000) == 1 + kAlShape);
    CHECK(attn_long_decide(sw, true, true, kAttnLongMaxRows + 1, 24, 8, 83000) == 1 + kAlShape);
    CHECK(attn_long_decide(sw, true, true, kAttnLongMaxRows, 24, 8, 83000) == 0);
    CHECK(attn_long_decide(sw, true, true, 16, 16, 8, 83000) == 1 + kAlShape);     // not 3 heads per key group
    CHECK(attn_long_decide(sw, true, true, 16, 24, 0, 83000) == 1 + kAlShape);
    CHECK(attn_long_decide(sw, true, true, 16, 3 * 22, 22, 83000) == 1 + kAlShape);   // more heads than the buffer holds
    AttnLongSwitches off = sw;
    off.on = false;
    CHECK(attn_long_decide(off, true, true, 16, 24, 8, 83000) == 1 + kAlSwitch);

    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    AttnLongSwitches s = read_attn_long_switches(get);
    CHECK(s.on && !s.ref && !s.stats && s.aos && s.min_keys == sw.min_keys && s.ns == 0 && s.ds == 0);
    env = {{"MX_REF", "1"}};
    s = read_attn_long_switches(get);
    CHECK(s.ref && !s.on);
    env = {{"MX_ATTN_LONG", "0"}, {"MX_FAST_STATS", "1"}};
    s = read_attn_long_switches(get);
    CHECK(!s.on && s.stats);
    env = {{"MX_ATTN_LONG", "1"}, {"MX_ATTN_LONG_NS", "4"}, {"MX_ATTN_LONG_MIN", "100"}, {"MX_ATTN_LONG_DS", "4"},
           {"MX_ATTN_LONG_AOS", "0"}, {"MX_REF", ""}};
    s = read_attn_long_switches(get);
    CHECK(s.on && s.ns == 4 && s.min_keys == 100 && s.ds == 4 && !s.aos);
    for (const char* bad : {"MX_ATTN_LONG=2", "MX_ATTN_LONG=x", "MX_REF=11", "MX_ATTN_LONG_NS=33", "MX_ATTN_LONG_NS=2k", "MX_ATTN_LONG_NS=-1",
                            "MX_ATTN_LONG_MIN=0", "MX_ATTN_LONG_DS=3", "MX_ATTN_LONG_DS=5", "MX_ATTN_LONG_AOS=2"}) {
        const std::string kv = bad;
        const size_t eq = kv.find('=');
        env = {{kv.substr(0, eq), kv.substr(eq + 1)}};
        CHECK_THROWS(read_attn_long_switches(get));
    }
    AttnLongCounters c;
    c.calls = 3;
    c.launches = 6;
    c.fallback[kAlShort] = 2;
    const std::string j = attn_long_counters_json(sw, c);
    CHECK(j.find("\"mx_attn_long_stats\": 1") != std::string::npos && j.find("\"calls\": 3") != std::string::npos &&
          j.find("\"launches\": 6") != std::string::npos && j.find("\"fallback_short\": 2") != std::string::npos && j.back() == '}');
}

}  // namespace

int main() {
    test_attn();
    test_rules();
    return test_result("test_round_attn_long_emu");
}
