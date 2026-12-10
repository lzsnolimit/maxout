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
#include "kernels/fast_nodes_attn2.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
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
    CHECK(s.attn_fused);
    env["MX_FAST_ATTN_FUSED"] = "0";
    CHECK(!read_node_switches(get).attn_fused);
    env["MX_FAST_ATTN_FUSED"] = "2";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN_FUSED"] = "";
    CHECK(s.attn3_reg);
    env["MX_FAST_ATTN3_REG"] = "0";
    CHECK(!read_node_switches(get).attn3_reg);
    env["MX_FAST_ATTN3_REG"] = "";
    CHECK(!s.attn3_split);
    env["MX_FAST_ATTN3_SPLIT"] = "1";
    CHECK(read_node_switches(get).attn3_split);
    env["MX_FAST_ATTN3_SPLIT"] = "";
    CHECK(s.attn_rw == 2);
    env["MX_FAST_ATTN_RW"] = "4";
    CHECK(read_node_switches(get).attn_rw == 4);
    env["MX_FAST_ATTN_RW"] = "3";
    CHECK_THROWS(read_node_switches(get));
    env["MX_FAST_ATTN_RW"] = "";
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
    const mxn::FastAttnArgs p{a, rowmax.data(), T, 0, 0};
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>((T + 31) / 32)), static_cast<unsigned>(mxn::kAttnThreads * warps),
                   [&] { mxn::k_fast_attn_logits(p); });
    mx_emu::launch(dim3(static_cast<unsigned>(KH), static_cast<unsigned>(T)), mxn::kAttnThreads, [&] { mxn::k_fast_attn_values(p); });
    // The fused kernel (second round) on the same input.
    Buf16 out_fused(static_cast<size_t>(T) * H * 128);
    a.out = out_fused.p();
    std::fill(scratch.begin(), scratch.end(), -7.0f);
    for (int rw : {4, 2, 1}) {
        // The logit scratch of the fused kernel: one region per CTA.
        const int64_t rc = 8 * rw, blocks = (T + rc - 1) / rc, scrw = attn2_scratch_keys(pos0, T, window, rc);
        CHECK(scrw % 32 == 0 && scrw >= std::min<int64_t>(pos0 + T, window > 0 ? window - 1 + rc : pos0 + T));
        std::vector<float> scratch2(static_cast<size_t>(blocks * rc * H * scrw), -7.0f);
        mxk::AttnArgs a2 = a;
        a2.scratch = scratch2.data();
        const mxn::FastAttnArgs p2{a2, nullptr, T, static_cast<int>(scrw), 0};
        std::memset(out_fused.p(), 0xff, out_fused.n * 2);
        const dim3 grid2(static_cast<unsigned>(KH), static_cast<unsigned>((T + 8 * rw - 1) / (8 * rw)));
        if (rw == 4) mx_emu::launch(grid2, mxn::kA2Threads, [&] { mxn::k_fast_attn2<4>(p2); });
        else if (rw == 2) mx_emu::launch(grid2, mxn::kA2Threads, [&] { mxn::k_fast_attn2<2>(p2); });
        else mx_emu::launch(grid2, mxn::kA2Threads, [&] { mxn::k_fast_attn2<1>(p2); });
        const bool same2 = out_ref.same(out_fused);
        CHECK(same2);
        if (!same2) std::fprintf(stderr, "attn_case fused rw=%d T=%d pos0=%lld window=%d cap=%lld KH=%d differs\n", rw, T, static_cast<long long>(pos0),
                                 window, static_cast<long long>(cap), KH);
    }
    a.out = out_fast.p();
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
    // Cases of the fused kernel: full windows (shifted mode) with and without a ring wrap, a window that is not a
    // multiple of the tile, the change from the start of the context to full windows inside one CTA, rows that
    // are not a multiple of 4 or 32, a window above one key tile, keys in the cache and in the chunk.
    attn_case(45, 300, 136, 136, 1, 136);
    attn_case(64, 1000, 256, 255, 1, 64);
    attn_case(50, 120, 136, 140, 2, 136);
    attn_case(33, 0, 40, 40, 1, 40);
    attn_case(130, 0, 0, 200, 1, 16);
    attn_case(35, 290, 0, 400, 1, 300);
    // Scratch rule of the fused kernel.
    CHECK(attn2_scratch_keys(0, 2048, 0, 16) == 2048 && attn2_scratch_keys(16384, 2048, 0, 16) == 18432);
    CHECK(attn2_scratch_keys(0, 2048, 1024, 16) == 1056 && attn2_scratch_keys(0, 256, 1024, 32) == 256 && attn2_scratch_keys(5, 40, 0, 16) == 64);
    CHECK(attn2_scratch_fits(0, 2048, 0, 16, 24, 2112) && attn2_scratch_fits(0, 2048, 1024, 16, 24, 2112));
    CHECK(!attn2_scratch_fits(0, 40, 0, 16, 24, 40));     // 48 rows of regions, 64 keys each, in 40 x 40
    CHECK(!attn2_scratch_fits(0, 2048, 1024, 16, 24, 1024));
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

// --- K/V finish ---------------------------------------------------------------------------------------------
void test_kvfin() {
    for (int T : {1, 5, 40}) {
        const int H = 3, Wd = 128;
        Buf16 yk(static_cast<size_t>(T) * H * Wd, 4.0f), yv(static_cast<size_t>(T) * H * Wd, 2.0f);
        std::memset(yk.p(), 0, static_cast<size_t>(Wd) * 2);   // a row of zeros: norm 0
        std::memset(yv.p(), 0, static_cast<size_t>(Wd) * 2);
        for (int d = 0; d < Wd; ++d) yk.p()[Wd + d] = f32_to_bf16(rndf(0.05f));   // a row below the threshold
        Buf16 k_ref(yk.n), v_ref(yv.n), k_fast(yk.n), v_fast(yv.n);
        const unsigned blocks = static_cast<unsigned>((2 * static_cast<int64_t>(T) * H + 127) / 128);
        mx_emu::launch_serial(dim3(blocks), 128, [&] { mxk::k_kv_finish(yk.p(), yv.p(), k_ref.p(), v_ref.p(), T, H, Wd, 22.627417f, 1e-6f); });
        mx_emu::launch_serial(dim3(blocks), 128, [&] { mxn::k_fast_kv_finish(yk.p(), yv.p(), k_fast.p(), v_fast.p(), T, H, Wd, 22.627417f, 1e-6f); });
        CHECK(k_ref.same(k_fast));
        CHECK(v_ref.same(v_fast));
    }
}

// --- block mix ------------------------------------------------------------------------------------------------
void mix_case(int T, int Q, int n, bool with_addend, int norm_mask, int D) {
    std::vector<Buf16> src;
    for (int i = 0; i < n; ++i) src.emplace_back(static_cast<size_t>(T) * D, 2.0f + static_cast<float>(i));
    Buf16 addend(static_cast<size_t>(T) * D, 1.0f), normw(static_cast<size_t>(D), 1.5f);
    std::vector<float> query(static_cast<size_t>(Q) * D);
    for (auto& v : query) v = rndf(0.05f);
    std::vector<std::vector<uint32_t>> o_ref(static_cast<size_t>(Q)), o_fast(static_cast<size_t>(Q));
    mxk::MixArgs a{};
    for (int i = 0; i < n; ++i) a.src[i] = src[static_cast<size_t>(i)].p();
    a.addend = with_addend ? addend.p() : nullptr;
    a.n = n;
    a.query = query.data();
    a.D = D;
    a.eps = 1e-6f;
    a.norm_eps = 1e-5f;
    mxk::MixArgs b = a;
    for (int q = 0; q < Q; ++q) {
        o_ref[static_cast<size_t>(q)].assign(static_cast<size_t>(T) * D, 0xdeadbeefu);
        o_fast[static_cast<size_t>(q)].assign(static_cast<size_t>(T) * D, 0xdeadbeefu);
        a.normw[q] = b.normw[q] = ((norm_mask >> q) & 1) ? normw.p() : nullptr;
        a.out[q] = o_ref[static_cast<size_t>(q)].data();
        b.out[q] = o_fast[static_cast<size_t>(q)].data();
    }
    mx_emu::launch(dim3(static_cast<unsigned>(T), static_cast<unsigned>(Q)), 256, [&] { mxk::k_mix(a); });
    mx_emu::launch(dim3(static_cast<unsigned>(T), static_cast<unsigned>(Q)), mxn::kMixThreads, [&] { mxn::k_fast_mix(b); });
    for (int q = 0; q < Q; ++q) {
        const size_t bytes = static_cast<size_t>(T) * D * (((norm_mask >> q) & 1) ? 2 : 4);
        CHECK(std::memcmp(o_ref[static_cast<size_t>(q)].data(), o_fast[static_cast<size_t>(q)].data(), bytes) == 0);
    }
}

void test_mix() {
    mix_case(2, 1, 1, false, 0, 2304);   // one source
    mix_case(2, 1, 6, false, 0, 2304);   // six sources, FP32 output
    mix_case(1, 4, 2, false, 0, 2304);   // the message mix: 4 queries
    mix_case(2, 1, 3, true, 0, 2304);    // addend of the last source
    mix_case(2, 1, 3, true, 1, 2304);    // with the norm: BF16 output
    mix_case(1, 3, 4, false, 5, 2304);   // queries with and without a norm
    mix_case(1, 2, 2, false, 2, 700);    // a width that is not a multiple of 256
    mix_case(1, 1, 2, false, 1, 100);    // fewer values than threads
    // The tree order: one large value at one place, small values at the other places.
    float v[256], c[32];
    for (int i = 0; i < 256; ++i) v[i] = (i == 77) ? 16777216.0f : 0.75f + 0.001f * static_cast<float>(i);
    float ref[256];
    std::memcpy(ref, v, sizeof(ref));
    for (int s = 128; s > 0; s >>= 1)
        for (int i = 0; i < s; ++i) ref[i] += ref[i + s];
    for (int i = 0; i < 32; ++i) c[i] = mxn::mix_tree_a(v, i);
    CHECK(mxn::mix_tree_b(c) == ref[0]);
}

// --- loop controllers -----------------------------------------------------------------------------------------
void test_ctrl() {
    for (int D : {2304, 700, 100}) {
        const int T = 2;
        std::vector<float> dest(static_cast<size_t>(T) * D), msg(dest.size()), gain(dest.size()), forget(dest.size());
        for (size_t i = 0; i < dest.size(); ++i) {
            dest[i] = rndf(3.0f);
            msg[i] = rndf(2.0f);
            gain[i] = rndf(4.0f);
            forget[i] = rndf(4.0f);
        }
        Buf16 w(static_cast<size_t>(D), 1.5f), p_ref(static_cast<size_t>(T) * 2 * D), p_fast(static_cast<size_t>(T) * 2 * D);
        Buf16 b_ref(static_cast<size_t>(T) * D), b_fast(static_cast<size_t>(T) * D);
        mx_emu::launch(dim3(static_cast<unsigned>(T)), 256, [&] { mxk::k_pair_rms(dest.data(), msg.data(), p_ref.p(), D, 1e-6f); });
        mx_emu::launch(dim3(static_cast<unsigned>(T)), mxn::kMixThreads, [&] { mxn::k_fast_pair_rms(dest.data(), msg.data(), p_fast.p(), D, 1e-6f); });
        CHECK(p_ref.same(p_fast));
        mx_emu::launch(dim3(static_cast<unsigned>(T)), 256,
                       [&] { mxk::k_blend_norm(dest.data(), msg.data(), gain.data(), forget.data(), w.p(), b_ref.p(), D, 1e-5f); });
        mx_emu::launch(dim3(static_cast<unsigned>(T)), mxn::kMixThreads,
                       [&] { mxn::k_fast_blend_norm(dest.data(), msg.data(), gain.data(), forget.data(), w.p(), b_fast.p(), D, 1e-5f); });
        CHECK(b_ref.same(b_fast));
    }
}


// --- attention, version 2 of the numerics --------------------------------------------------------------------
// One sequence of N positions with its inputs. A chunk (pos0, T) reads the keys before pos0 from a cache that
// this test fills by the slot rule, so each chunk split of the sequence must give the bits of the host model.
struct Attn2Seq {
    int N, window, KH, H, extent;
    int64_t cap;
    Buf16 q, rel, gate, sink, K, V;
    Buf16 model;   // [N, H, 128]: the definition, value by value (attn2_model)
    Attn2Seq(int n, int window_, int64_t cap_, int kh, int extent_)
        : N(n), window(window_), KH(kh), H(3 * kh), extent(extent_), cap(cap_), q(static_cast<size_t>(n) * H * 128, 1.0f),
          rel(static_cast<size_t>(n) * H * extent_, 2.0f), gate(static_cast<size_t>(n) * H * 128, 3.0f), sink(static_cast<size_t>(n) * H, 3.0f),
          K(static_cast<size_t>(n) * kh * 128, 1.0f), V(static_cast<size_t>(n) * kh * 128, 2.0f), model(static_cast<size_t>(n) * H * 128) {}
};
// The definition of docs/ARCHITECTURE.md section 4.1 for one query, with the instruction model of the emulation
// (products added in ascending k). Written from the text of the definition, not from the kernel.
void attn2_model(Attn2Seq& s, int64_t pos, int h) {
    const int g = h / 3;
    const int64_t row = pos * s.H + h;
    const int64_t lo = key_range(pos, s.window).lo, base = lo / 16 * 16;
    const float scaling = 1.0f / std::sqrt(128.0f);
    const float sinkf = bf16_to_f32(s.sink.p()[row]);
    std::vector<float> l(static_cast<size_t>(pos - lo + 1));
    float m = sinkf;
    for (int64_t j = lo; j <= pos; ++j) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d)
            acc = mx_emu::dot_step(acc, bf16_to_f32(s.q.p()[row * 128 + d]), bf16_to_f32(s.K.p()[(j * s.KH + g) * 128 + d]));
        float y = bf16_to_f32(f32_to_bf16(acc));
        y = bf16_to_f32(f32_to_bf16(y * scaling));
        if (pos - j < s.extent) y = bf16_to_f32(f32_to_bf16(y + bf16_to_f32(s.rel.p()[row * s.extent + (pos - j)])));
        l[static_cast<size_t>(j - lo)] = y;
        m = std::max(m, y);
    }
    float S = 0.0f;
    for (int64_t b = base; b <= pos; b += 16) {
        float e[16];
        for (int i = 0; i < 16; ++i) e[i] = (b + i >= lo && b + i <= pos) ? expf(l[static_cast<size_t>(b + i - lo)] - m) : 0.0f;
        const float lo8 = ((e[0] + e[1]) + (e[2] + e[3])) + ((e[4] + e[5]) + (e[6] + e[7]));
        const float hi8 = ((e[8] + e[9]) + (e[10] + e[11])) + ((e[12] + e[13]) + (e[14] + e[15]));
        S += lo8 + hi8;
    }
    S += expf(sinkf - m);
    for (int d = 0; d < 128; ++d) {
        float acc = 0.0f;
        for (int64_t b = base; b <= pos; b += 16) {
            for (int i = 0; i < 16; ++i) {
                const int64_t j = b + i;
                const bool in = j >= lo && j <= pos;
                const float p = in ? bf16_to_f32(f32_to_bf16(expf(l[static_cast<size_t>(j - lo)] - m) / S)) : 0.0f;
                const float v = in ? bf16_to_f32(s.V.p()[(j * s.KH + g) * 128 + d]) : 0.0f;
                acc = mx_emu::dot_step(acc, p, v);
            }
        }
        const float gt = bf16_to_f32(s.gate.p()[row * 128 + d]);
        s.model.p()[row * 128 + d] = f32_to_bf16(bf16_to_f32(f32_to_bf16(acc)) * (1.0f / (1.0f + expf(-gt))));
    }
}
// The fast kernels of version 2 on the arguments of one chunk, against the model.
void attn2_fast(Attn2Seq& s, const mxk::AttnArgs& a, int T, const uint16_t* want) {
    CHECK(attn3_scratch_ok(a.pos0, T, a.window, a.maxkeys));
    Buf16 out(static_cast<size_t>(T) * a.H * 128);
    std::memset(out.p(), 0xff, out.n * 2);
    std::fill(a.scratch, a.scratch + static_cast<size_t>(T) * a.H * a.maxkeys, -7.0f);
    mxk::AttnArgs b = a;
    b.out = out.p();
    const mxn::FastAttnArgs p{b, nullptr, T, 0, 0};
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn3_blocks(a.pos0, T))), kA3Threads, [&] { mxn::k_fast_attn3(p); });
    const bool same = std::memcmp(out.p(), want, out.n * 2) == 0;
    CHECK(same);
    if (!same) std::fprintf(stderr, "attn2_fast pos0=%lld T=%d window=%d cap=%lld differs\n", static_cast<long long>(a.pos0), T, s.window,
                            static_cast<long long>(s.cap));
    // The second kernel (no scratch): the scratch must stay as it is.
    CHECK(attn3r_ok(a.pos0, T, a.cap));
    std::memset(out.p(), 0xff, out.n * 2);
    std::fill(a.scratch, a.scratch + static_cast<size_t>(T) * a.H * a.maxkeys, -7.0f);
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn3_blocks(a.pos0, T))), kA3Threads, [&] { mxn::k_fast_attn3r<0>(p); });
    bool same_r = std::memcmp(out.p(), want, out.n * 2) == 0;
    CHECK(same_r);
    // The same kernel as two launches: sweeps 1 and 2 (m and S of each row to a buffer), then sweep 3.
    std::vector<float> ms(2 * static_cast<size_t>(T) * a.H, -3.0f);
    const mxn::FastAttnArgs p2{b, ms.data(), T, 0, 0};
    std::memset(out.p(), 0xff, out.n * 2);
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn3_blocks(a.pos0, T))), kA3Threads, [&] { mxn::k_fast_attn3r<1>(p2); });
    bool untouched = true;
    for (size_t i = 0; i < out.n; ++i) untouched = untouched && out.p()[i] == 0xffffu;
    CHECK(untouched);   // part 1 writes no output
    mx_emu::launch(dim3(static_cast<unsigned>(a.KH), static_cast<unsigned>(attn3_blocks(a.pos0, T))), kA3Threads, [&] { mxn::k_fast_attn3r<2>(p2); });
    const bool same_split = std::memcmp(out.p(), want, out.n * 2) == 0;
    CHECK(same_split);
    same_r = same_r && same_split;
    if (!same_r) std::fprintf(stderr, "attn2_fast (attn3r) pos0=%lld T=%d window=%d cap=%lld differs\n", static_cast<long long>(a.pos0), T, s.window,
                              static_cast<long long>(s.cap));
    bool scratch_same = true;
    for (size_t i = 0; i < static_cast<size_t>(T) * a.H * a.maxkeys; ++i) scratch_same = scratch_same && a.scratch[i] == -7.0f;
    CHECK(scratch_same);
}
// One chunk (pos0, T) of the sequence: the reference kernel of version 2 and the fast kernels against the model.
// stale: the cache slots and chunk rows that no query of the chunk reads as an in-range key hold this pattern
// (hypothesis H2 in the model of the emulation: a zero probability hides the value operand).
void attn2_chunk(Attn2Seq& s, int64_t pos0, int T) {
    const int H = s.H, KH = s.KH;
    const int64_t maxkeys = (std::max<int64_t>(std::max<int64_t>(s.N, s.window), 64) + 3) / 4 * 4;
    Buf16 kcache(static_cast<size_t>(s.cap) * KH * 128, 1.0f), vcache(static_cast<size_t>(s.cap) * KH * 128, 2.0f);   // stale values
    const int64_t first = pos0 - s.cap > 0 ? pos0 - s.cap : 0;
    for (int64_t j = first; j < pos0; ++j) {
        std::memcpy(kcache.p() + cache_slot(j, s.cap) * KH * 128, s.K.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
        std::memcpy(vcache.p() + cache_slot(j, s.cap) * KH * 128, s.V.p() + j * KH * 128, static_cast<size_t>(KH) * 256);
    }
    std::vector<uint4> scratch_store(static_cast<size_t>(T) * H * maxkeys / 4 + 1);   // 16-byte address
    float* scratch = reinterpret_cast<float*>(scratch_store.data());
    std::fill(scratch, scratch + static_cast<size_t>(T) * H * maxkeys, -7.0f);
    Buf16 out(static_cast<size_t>(T) * H * 128);
    mxk::AttnArgs a{};
    a.q = s.q.p() + pos0 * H * 128;
    a.rel = s.rel.p() + pos0 * H * s.extent;
    a.gate = s.gate.p() + pos0 * H * 128;
    a.sink = s.sink.p() + pos0 * H;
    a.kc = s.K.p() + pos0 * KH * 128;
    a.vc = s.V.p() + pos0 * KH * 128;
    a.kcache = kcache.p();
    a.vcache = vcache.p();
    a.scratch = scratch;
    a.out = out.p();
    a.pos0 = pos0;
    a.cap = s.cap;
    a.maxkeys = maxkeys;
    a.window = s.window;
    a.extent = s.extent;
    a.H = H;
    a.KH = KH;
    a.scaling = 1.0f / std::sqrt(128.0f);
    CHECK(key_runs_ok(pos0, T, s.window, s.cap));
    const uint16_t* want = s.model.p() + pos0 * H * 128;
    std::memset(out.p(), 0xff, out.n * 2);
    mx_emu::launch(dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)), 128, [&] { mxk::k_attn_v2(a); });
    const bool same_ref = std::memcmp(out.p(), want, out.n * 2) == 0;
    CHECK(same_ref);
    if (!same_ref) std::fprintf(stderr, "attn2_chunk reference pos0=%lld T=%d window=%d cap=%lld differs\n", static_cast<long long>(pos0), T, s.window,
                                static_cast<long long>(s.cap));
    attn2_fast(s, a, T, want);
}
void attn2_seq(int N, int window, int64_t cap, int KH, int extent, const std::vector<std::vector<int>>& splits) {
    Attn2Seq s(N, window, cap, KH, extent);
    for (int64_t pos = 0; pos < N; ++pos)
        for (int h = 0; h < s.H; ++h) attn2_model(s, pos, h);
    for (const std::vector<int>& sp : splits) {
        int64_t pos0 = 0;
        for (int T : sp) {
            if (T > 0) attn2_chunk(s, pos0, T);   // a negative entry skips rows (the cache rule fills the cache)
            pos0 += T > 0 ? T : -T;
        }
        CHECK(pos0 <= N);
    }
}
void test_attn_v2() {
    CHECK(attn3_blocks(0, 1) == 1 && attn3_blocks(0, 32) == 1 && attn3_blocks(0, 33) == 2 && attn3_blocks(31, 2) == 2 && attn3_blocks(16384, 2048) == 64);
    CHECK(attn3_scratch_ok(0, 2048, 0, 2048) && attn3_scratch_ok(16384, 2048, 0, 18432) && attn3_scratch_ok(5000, 256, 1024, 1024));
    CHECK(!attn3_scratch_ok(0, 64, 0, 70) && !attn3_scratch_ok(0, 100, 0, 32));
    // Global layer: one chunk, two chunks, rows of 1 (decode rounds), a chunk that starts inside a block of 16 keys.
    attn2_seq(70, 0, 128, 1, 24, {{70}, {37, 33}, {-16, 1, 1, 1, -13, 5, 33}, {-69, 1}});
    // Local layer, the window is not a multiple of 16 and the ring has window - 1 slots; 2 KV groups.
    attn2_seq(60, 21, 20, 2, 21, {{60}, {19, 41}, {-40, 1, 19}});
    // Local layer with a full ring, window = extent = 32.
    attn2_seq(100, 32, 32, 1, 32, {{100}, {-33, 67}, {-64, 1, 2, 33}});
    // One position.
    attn2_seq(1, 0, 16, 1, 4, {{1}});
    // The cases below were added after the other tests of this file. They put the random source back, so that the
    // later tests get the same data as before (test_qr compares two sum forms and depends on the data on a host
    // compiler that contracts a * b + c).
    const uint64_t seed_before = g_seed;
    // Global layer with keys with and without a relative term in one chunk (extent 40: blocks of the three kinds),
    // a chunk start that is not on the grid of 32, and a ring wrap of the cache slots.
    attn2_seq(150, 0, 160, 1, 40, {{150}, {-50, 100}, {-77, 73}});
    attn2_seq(90, 0, 64, 2, 24, {{-20, 44, 26}});
    // Local layer with interior blocks (window 72 = extent), ring of window - 1 slots.
    attn2_seq(200, 72, 71, 1, 72, {{-71, 129}, {-100, 37, 63}});
    CHECK(attn3r_ok(16384, 2048, 18432) && attn3r_ok(0, 1, 16) && !attn3r_ok(0, 32, 15) && !attn3r_ok(-1, 32, 64) && !attn3r_ok(0, 0, 64) &&
          !attn3r_ok((int64_t{1} << 30) - 8, 8, 64));
    g_seed = seed_before;
}

}  // namespace

int main() {
    test_switches();
    test_key_runs();
    test_attn();
    test_attn_v2();
    test_conv();
    test_act();
    test_qr();
    test_kvfin();
    test_mix();
    test_ctrl();
    return test_result("fast_nodes_emu");
}
