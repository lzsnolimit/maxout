// Host test of the fast node kernels (kernels/fast_nodes_attn.cuh, kernels/fast_nodes_elem.cuh) with the CUDA
// emulation (tests/cpp/cuda_emu.hpp): each fast kernel against the reference kernel that it replaces
// (kernels/ref_kernels.cuh), bit for bit, and the host rules of src/engine/fast_nodes.hpp.
// What this test can show: index maps, key runs, the order of the arithmetic statements. Both kernels use the
// host math library here, so the test does not show the bits of the device math library or what the device
// compiler makes. The card check is MX_FAST_CHECK=1 and the end-to-end dump compare (tools/card_stage3.sh).
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/kv_ring.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_nodes.hpp"
#include "mini_test.hpp"

// The one PTX statement of ref_kernels.cuh becomes a call of the emulated instruction (as in
// test_fast_kernels_emu.cpp). The kernels of this test do not use it.
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_elem.cuh"

using namespace mx;

namespace {

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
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
// 8-byte and 16-byte loads need 16-byte addresses: a vector of uint4 (alignas(16)) gives them.
struct Buf16 {
    std::vector<uint4> store;
    size_t n = 0;
    explicit Buf16(size_t elems = 0, float scale = 0.0f) { reset(elems, scale); }
    void reset(size_t elems, float scale) {
        n = elems;
        store.assign(elems / 8 + 2, uint4{0, 0, 0, 0});
        if (scale > 0.0f)
            for (size_t i = 0; i < n; ++i) p()[i] = rnd_bf16(scale);
    }
    uint16_t* p() { return reinterpret_cast<uint16_t*>(store.data()); }
    bool same(Buf16& o) { return n == o.n && std::memcmp(p(), o.p(), n * 2) == 0; }
};

// --- host rules -------------------------------------------------------------------------------------------
void test_switches() {
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    NodeSwitches s = read_node_switches(get);
    CHECK(!s.ref && !s.stats && !s.check && s.logit_rows == 0);
    for (int k = 0; k < kNkCount; ++k) CHECK(s.on[k]);
    env["MX_FAST_ATTN"] = "0";
    env["MX_FAST_STATS"] = "1";
    env["MX_FAST_CHECK"] = "1";
    env["MX_LOGIT_ROWS"] = "16";
    s = read_node_switches(get);
    CHECK(!s.on[kNkAttn] && s.on[kNkConv] && s.stats && s.check && s.logit_rows == 16 && s.attn_warps == 16);
    env["MX_FAST_ATTN_WARPS"] = "32";
    CHECK(read_node_switches(get).attn_warps == 32);
    env["MX_FAST_ATTN_WARPS"] = "33";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN_WARPS"] = "0";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN_WARPS"] = "";
    env["MX_REF"] = "1";
    s = read_node_switches(get);
    for (int k = 0; k < kNkCount; ++k) CHECK(!s.on[k]);
    CHECK(s.ref);
    env["MX_FAST_QR"] = "2";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_QR"] = "";
    env["MX_LOGIT_ROWS"] = "0";
    CHECK_THROWS(read_node_switches(get));
    env["MX_LOGIT_ROWS"] = "1x";
    CHECK_THROWS(read_node_switches(get));
    env["MX_LOGIT_ROWS"] = "9999999999";
    CHECK_THROWS(read_node_switches(get));

    CHECK(logit_rows_of(0, 256) == 256 && logit_rows_of(1, 256) == 1 && logit_rows_of(300, 256) == 256);
    CHECK(logit_saved_gib(0, 8192, 201024) == 0.0);
    CHECK(std::fabs(logit_saved_gib(1, 8192, 201024) - 8191.0 * 201024.0 * 4.0 / 1073741824.0) < 1e-12);
    CHECK(std::string(node_kernel_name(kNkAttn)) == "ATTN" && std::string(node_kernel_name(kNkQr)) == "QR");
    CHECK(std::string(node_kernel_name(-1)) == "?" && std::string(node_kernel_name(kNkCount)) == "?");

    NodeCounters c;
    c.calls[kNkAttn] = 3;
    c.launches[kNkAttn] = 3;
    c.fallback[kNkConv][kNfShape] = 2;
    c.check_runs[kNkAct] = 5;
    uint64_t d[kNkCount] = {};
    d[kNkAct] = 4;
    const std::string j = node_counters_json(s, c, d);
    CHECK(j.find("\"ATTN\": {\"on\": 0, \"calls\": 3, \"launches\": 3") != std::string::npos);
    CHECK(j.find("\"fallback_shape\": 2") != std::string::npos);
    CHECK(j.find("\"check_runs\": 5, \"check_diffs\": 4") != std::string::npos);
    CHECK(node_counters_json(s, c, nullptr).find("\"check_diffs\": 4") == std::string::npos);
}

// key_runs against the rules of kv_ring.hpp, key by key.
void test_key_runs() {
    struct Case {
        int64_t pos0;
        int rows, window;
        int64_t cap;
    };
    const Case cases[] = {{0, 5, 0, 64}, {7, 9, 0, 64}, {0, 40, 16, 16}, {13, 40, 16, 16}, {100, 7, 16, 16}, {30, 3, 16, 15},
                          {1000, 4, 1024, 1024}, {5000, 3, 1024, 1024}, {0, 1, 0, 1}, {17, 20, 8, 32}};
    for (const Case& c : cases) {
        CHECK(key_runs_ok(c.pos0, c.rows, c.window, c.cap));
        for (int t = 0; t < c.rows; ++t) {
            const int64_t pos = c.pos0 + t;
            const KeyRange kr = key_range(pos, c.window);
            const KeyRuns r = key_runs(pos, c.pos0, c.window, c.cap);
            CHECK(r.n == pos - kr.lo + 1);
            CHECK(r.n1 >= 0 && r.n1 <= r.ncache && r.ncache <= r.n);
            for (int64_t jj = 0; jj < r.n; ++jj) {
                const int64_t j = kr.lo + jj;
                bool from_chunk = false;
                const int64_t row = key_row(r, jj, from_chunk);
                CHECK(from_chunk == key_in_chunk(j, c.pos0));
                CHECK(row == (from_chunk ? j - c.pos0 : cache_slot(j, c.cap)));
            }
        }
    }
    CHECK(!key_runs_ok(0, 0, 0, 8));
    CHECK(!key_runs_ok(0, 4, 0, 0));
    CHECK(!key_runs_ok(-1, 4, 0, 8));
    CHECK(!key_runs_ok(9, 4, 0, 8));      // global: more earlier positions than slots
    CHECK(!key_runs_ok(0, 4, 16, 14));    // ring too small for the window
    CHECK(key_runs_ok(8, 4, 0, 8));
}

// --- attention --------------------------------------------------------------------------------------------
void attn_case(int T, int64_t pos0, int window, int64_t cap, int KH, int extent, int warps = mxn::kAttnLogitWarps) {
    const int H = 3 * KH;
    const int64_t maxkeys = std::max<int64_t>(pos0 + T, 8);
    Buf16 q(static_cast<size_t>(T) * H * 128, 1.0f), rel(static_cast<size_t>(T) * H * extent, 2.0f), gate(static_cast<size_t>(T) * H * 128, 3.0f);
    Buf16 sink(static_cast<size_t>(T) * H, 3.0f), kc(static_cast<size_t>(T) * KH * 128, 1.0f), vc(static_cast<size_t>(T) * KH * 128, 2.0f);
    Buf16 kcache(static_cast<size_t>(cap) * KH * 128, 1.0f), vcache(static_cast<size_t>(cap) * KH * 128, 2.0f);
    Buf16 out_ref(static_cast<size_t>(T) * H * 128), out_fast(static_cast<size_t>(T) * H * 128);
    std::vector<float> scratch(static_cast<size_t>(T) * H * maxkeys, 0.0f);
    mxk::AttnArgs a{};
    a.q = q.p();
    a.rel = rel.p();
    a.gate = gate.p();
    a.sink = sink.p();
    a.kc = kc.p();
    a.vc = vc.p();
    a.kcache = kcache.p();
    a.vcache = vcache.p();
    a.scratch = scratch.data();
    a.pos0 = pos0;
    a.cap = cap;
    a.maxkeys = maxkeys;
    a.window = window;
    a.extent = extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    CHECK(key_runs_ok(pos0, T, window, cap));
    a.out = out_ref.p();
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn(a); });
    a.out = out_fast.p();
    std::fill(scratch.begin(), scratch.end(), -7.0f);
    std::vector<float> rowmax(static_cast<size_t>(T) * H, 123.0f);
    const mxn::FastAttnArgs p{a, rowmax.data(), T};
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>((T + 31) / 32)), static_cast<unsigned>(mxn::kAttnThreads * warps),
                   [&] { mxn::k_fast_attn_logits(p); });
    mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(T)), mxn::kAttnThreads, [&] { mxn::k_fast_attn_values(p); });
    const bool same = out_ref.same(out_fast);
    CHECK(same);
    if (!same) std::fprintf(stderr, "attn_case T=%d pos0=%lld window=%d cap=%lld KH=%d differs\n", T, static_cast<long long>(pos0), window,
                            static_cast<long long>(cap), KH);
    // The compare kernel: equal buffers give 0; one changed value gives 1.
    unsigned int diff = 0;
    mx_emu::launch_serial(dim3(3), 64, [&] { mxn::k_cmp16(out_ref.p(), out_fast.p(), static_cast<int64_t>(out_ref.n), &diff); });
    CHECK(diff == (same ? 0u : diff));
    out_fast.p()[out_fast.n / 2] ^= 1u;
    unsigned int diff2 = 0;
    mx_emu::launch_serial(dim3(3), 64, [&] { mxn::k_cmp16(out_ref.p(), out_fast.p(), static_cast<int64_t>(out_ref.n), &diff2); });
    CHECK(diff2 == diff + 1u);
}

void test_attn() {
    attn_case(1, 0, 0, 64, 1, 16);          // one key
    attn_case(6, 0, 0, 64, 2, 4);           // global, start of the context, distance above the extent
    attn_case(5, 11, 0, 64, 1, 32);         // global, keys from the cache and from the chunk
    attn_case(9, 0, 8, 8, 1, 8);            // local, the window is smaller than the chunk
    attn_case(7, 13, 8, 8, 2, 8);           // local, the ring wraps
    attn_case(3, 21, 16, 15, 1, 16);        // ring of window - 1 slots
    attn_case(40, 0, 0, 64, 1, 16);         // two row blocks in the logit kernel, the second one partial
    attn_case(70, 5, 16, 16, 1, 16);        // three row blocks, ring wraps inside the key range of a block
    attn_case(2, 1030, 0, 1100, 1, 1024);   // more than 1,024 keys
    attn_case(5, 2, 0, 64, 1, 16);          // 3 to 7 keys: partial groups of 4 in both kernels
    attn_case(6, 9, 8, 8, 1, 8);            // the key runs change inside a group of 4 keys
    for (int warps : {1, 2, 3, 4, 8, 32}) attn_case(37, 9, 16, 16, 1, 16, warps);   // other warp counts of the logit kernel
    attn_case(100, 2048, 0, 2200, 1, 64);   // 4 row blocks, 2,148 keys
    const KeyRuns r = key_runs_from(3, 20, 10, 8);   // keys 3..20, chunk from 10, ring of 8: slots 3..7, 0..1, rows 0..10
    CHECK(r.n == 18 && r.ncache == 7 && r.s0 == 3 && r.n1 == 5 && r.c0 == 0);
}

// --- short convolution ------------------------------------------------------------------------------------
void conv_case(int T, int C, bool dynamic, bool with_addend, bool with_residual, bool residual_is_out) {
    const int head_width = 4;
    Buf16 x(static_cast<size_t>(T) * C, 2.0f), taps(static_cast<size_t>(C) * 4, 1.0f), dyn(static_cast<size_t>(T) * (C / head_width) * 4, 1.0f);
    Buf16 addend(static_cast<size_t>(T) * C, 2.0f), residual(static_cast<size_t>(T) * C, 2.0f);
    Buf16 st_ref(3 * static_cast<size_t>(C), 2.0f), st_fast(3 * static_cast<size_t>(C)), out_ref(static_cast<size_t>(T) * C), out_fast(static_cast<size_t>(T) * C);
    std::memcpy(st_fast.p(), st_ref.p(), st_ref.n * 2);
    if (residual_is_out) {
        std::memcpy(out_ref.p(), residual.p(), residual.n * 2);
        std::memcpy(out_fast.p(), residual.p(), residual.n * 2);
    }
    mxk::ConvArgs a{x.p(), st_ref.p(), taps.p(), dynamic ? dyn.p() : nullptr, head_width, with_addend ? addend.p() : nullptr,
                    with_residual ? (residual_is_out ? out_ref.p() : residual.p()) : nullptr, out_ref.p(), T, C};
    const int64_t total = static_cast<int64_t>(T) * C;
    mx_emu::launch_serial(dim3(static_cast<unsigned>((total + 255) / 256)), 256, [&] { mxk::k_sconv(a); });
    mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 255) / 256)), 256, [&] { mxk::k_state_update(x.p(), st_ref.p(), T, C); });
    mxk::ConvArgs b = a;
    b.state = st_fast.p();
    b.out = out_fast.p();
    if (with_residual && residual_is_out) b.residual = out_fast.p();
    mx_emu::launch_serial(dim3(static_cast<unsigned>((C + 63) / 64), static_cast<unsigned>((T + mxn::kConvRows - 1) / mxn::kConvRows)), 64,
                          [&] { mxn::k_fast_sconv(b, st_fast.p()); });
    CHECK(out_ref.same(out_fast));
    CHECK(st_ref.same(st_fast));
}

void test_conv() {
    for (int T : {1, 2, 3, 4, 31, 32, 33, 70})
        for (int mode = 0; mode < 5; ++mode) {
            conv_case(T, 72, false, mode >= 1, mode >= 2, mode == 3);
            conv_case(T, 72, true, mode >= 1, mode >= 2, mode == 3);
        }
}

// --- SwiGLU -----------------------------------------------------------------------------------------------
void test_act() {
    for (int tokens : {1, 3, 9}) {
        const int R = tokens * 8, J = 144;
        Buf16 gu(static_cast<size_t>(R) * 2 * J, 6.0f), act_ref(static_cast<size_t>(R) * J), act_fast(static_cast<size_t>(R) * J);
        std::vector<float> gamma(static_cast<size_t>(R));
        std::vector<int32_t> rowflat(static_cast<size_t>(R));
        for (int r = 0; r < R; ++r) {
            gamma[static_cast<size_t>(r)] = rndf(1.0f) + 1.5f;
            rowflat[static_cast<size_t>(r)] = (r * 5 + 3) % R;
        }
        const int64_t total = static_cast<int64_t>(R) * J;
        mx_emu::launch_serial(dim3(static_cast<unsigned>((total + 255) / 256)), 256,
                              [&] { mxk::k_swiglu(gu.p(), gamma.data(), rowflat.data(), act_ref.p(), R, J, 4.0f, 25.0f); });
        mx_emu::launch_serial(dim3(static_cast<unsigned>((J + 127) / 128), static_cast<unsigned>((R + mxn::kActRows - 1) / mxn::kActRows)), 128,
                              [&] { mxn::k_fast_swiglu(gu.p(), gamma.data(), rowflat.data(), act_fast.p(), R, J, 4.0f, 25.0f); });
        CHECK(act_ref.same(act_fast));

    }
}

// --- q and r clip, relative logits --------------------------------------------------------------------------
void test_qr() {
    for (int T : {1, 3, 11}) {
        const int H = 6, E = 300;
        for (int Wd : {128, 16}) {
            for (int with_tau = 0; with_tau < 2; ++with_tau) {
                Buf16 x(static_cast<size_t>(T) * H * Wd, Wd == 128 ? 6.0f : 3.0f), scale(static_cast<size_t>(H) * Wd, 1.5f);
                Buf16 o_ref(x.n), o_fast(x.n);
                std::vector<float> tau(static_cast<size_t>(T));
                for (auto& v : tau) v = 1.0f + rndf(0.2f);
                // Row 0 is all zero (norm 0); the other rows are sometimes above and sometimes below the threshold.
                std::memset(x.p(), 0, static_cast<size_t>(Wd) * 2);
                const float thr = Wd == 128 ? 22.627417f : 8.0f;
                const int64_t rows = static_cast<int64_t>(T) * H;
                const unsigned blocks = static_cast<unsigned>((rows + 127) / 128);
                mx_emu::launch_serial(dim3(blocks), 128, [&] { mxk::k_l2_clip(x.p(), scale.p(), with_tau ? tau.data() : nullptr, o_ref.p(), T, H, Wd, thr, 1e-6f); });
                mx_emu::launch_serial(dim3(blocks), 128,
                                      [&] { mxn::k_fast_l2_clip(x.p(), scale.p(), with_tau ? tau.data() : nullptr, o_fast.p(), T, H, Wd, thr, 1e-6f); });
                CHECK(o_ref.same(o_fast));
            }
        }
        const int64_t rows = static_cast<int64_t>(T) * H + (T == 11 ? 70 : 0);   // also more rows than one row block
        Buf16 r(static_cast<size_t>(rows) * 16, 2.0f), proj(static_cast<size_t>(16) * E, 1.0f), rel_ref(static_cast<size_t>(rows) * E), rel_fast(static_cast<size_t>(rows) * E);
        mx_emu::launch_serial(dim3(static_cast<unsigned>((rows * E + 255) / 256)), 256, [&] { mxk::k_rel_logits(r.p(), proj.p(), rel_ref.p(), rows, 16, E); });
        mx_emu::launch_serial(dim3(static_cast<unsigned>((E + 255) / 256), static_cast<unsigned>((rows + mxn::kRelRows - 1) / mxn::kRelRows)), 256,
                              [&] { mxn::k_fast_rel_logits(r.p(), proj.p(), rel_fast.p(), rows, E); });
        CHECK(rel_ref.same(rel_fast));
    }
}

}  // namespace

int main() {
    test_switches();
    test_key_runs();
    test_attn();
    test_conv();
    test_act();
    test_qr();
    return test_result("fast_nodes_emu");
}
