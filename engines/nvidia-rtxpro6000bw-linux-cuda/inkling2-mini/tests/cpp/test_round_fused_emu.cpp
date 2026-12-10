// Host test of the round kernels of node D1 (kernels/decode_fused.cuh) with the CUDA emulation
// (tests/cpp/cuda_emu.hpp): each kernel against the reference kernel that it replaces (kernels/ref_kernels.cuh),
// bit for bit, and the host rules of src/engine/round_fused.hpp.
// What this test can show: the index maps, the operands of each tile and the order of the arithmetic statements.
// Both sides use the host math library, so the test does not show the bits of the device. The card check is
// tests/cpp/test_round_fused_card.cpp and the gate of tools/card_decode.sh.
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
#include "engine/round_fused.hpp"
#include "mini_test.hpp"

#define MX_EMU 1
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#undef volatile
#undef asm
#include "kernels/decode_fused.cuh"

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
    for (auto& x : v) {
        const uint32_t r = rnd32();
        x = r % 37 == 0 ? 0x0000u : r % 41 == 0 ? 0x8000u : f32_to_bf16(rndf(scale));
    }
    return v;
}
std::vector<float> rnd_f32(size_t n, float scale) {
    std::vector<float> v(n);
    for (auto& x : v) x = rndf(scale);
    return v;
}

// One dense GEMM with the reference kernel (4 warps per CTA, row tiles of 16).
void ref_gemm(const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16) {
    mxk::GemmArgs p{A, a_stride, nullptr, W, M, N, K, C, c_stride, out_bf16 ? 1 : 0, 0, 1.0f};
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    mx_emu::launch(dim3(static_cast<unsigned>((N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16)), 32 * warps, [&] { mxk::k_gemm_mma(p); });
}

// One GEMM with k_fu_mgemm and a given tile shape, `warps` warps per CTA.
void fu_gemm(const uint16_t* A, int64_t a_stride, const uint16_t* W, int M, int N, int K, void* C, int64_t c_stride, bool out_bf16, int rows, int cols,
             int warps) {
    static const std::vector<uint16_t> zeros(static_cast<size_t>(mxu::kFuMaxK) + 32, 0);
    mxu::FuGemmArgs q{};
    q.zero = zeros.data();
    q.M = M;
    q.jobs = 1;
    q.job[0] = mxu::FuGemmJob{A, W, C, a_stride, c_stride, N, K, out_bf16 ? 1 : 0, rows, cols, 0, mxu::fu_div_up(N, cols)};
    const int tiles = mxu::fu_gemm_tiles(M, N, rows, cols);
    mx_emu::launch(dim3(static_cast<unsigned>((tiles + warps - 1) / warps)), 32 * static_cast<unsigned>(warps), [&] { mxu::k_fu_mgemm(q); });
}

void gemm_case(int M, int N, int K, bool out_bf16, int rows, int cols, int warps) {
    const int64_t a_stride = K + 6, c_stride = N + 3;
    const std::vector<uint16_t> A = rnd_bf16(static_cast<size_t>(M) * a_stride, 1.5f), W = rnd_bf16(static_cast<size_t>(N) * K, 0.3f);
    const size_t n = static_cast<size_t>(M) * c_stride;
    std::vector<uint32_t> ref(n, 0x5a5a5a5au), got(n, 0x5a5a5a5au);   // 4 bytes per place: BF16 outputs use the first half of the buffer
    ref_gemm(A.data(), a_stride, W.data(), M, N, K, ref.data(), c_stride, out_bf16);
    fu_gemm(A.data(), a_stride, W.data(), M, N, K, got.data(), c_stride, out_bf16, rows, cols, warps);
    const bool same = ref == got;
    if (!same) std::fprintf(stderr, "gemm_case M=%d N=%d K=%d bf16=%d rows=%d cols=%d warps=%d: different\n", M, N, K, out_bf16 ? 1 : 0, rows, cols, warps);
    CHECK(same);
}

void test_gemm() {
    const int shapes[][2] = {{16, 8}, {8, 8}, {4, 4}, {2, 2}, {1, 1}, {4, 8}, {16, 1}, {1, 8}, {2, 4}, {8, 2}};
    for (const auto& sh : shapes) {
        gemm_case(1, 24, 64, true, sh[0], sh[1], 1);
        gemm_case(5, 19, 48, false, sh[0], sh[1], 1);     // N not a multiple of the tile columns
        gemm_case(16, 16, 32, true, sh[0], sh[1], 1);
        gemm_case(11, 9, 160, false, sh[0], sh[1], 4);    // more warps per CTA; K above one load block (128)
    }
    gemm_case(3, 8, 16 * (2 * mxu::kFuPf + 3), true, 4, 2, 1);   // 2 load blocks and 3 single instructions
    gemm_case(9, 8, 16 * (3 * mxu::kFuPf), false, 16, 8, 1);     // 3 load blocks (an odd number), rows 8..15 in use
    gemm_case(2, 16, 16 * mxu::kFuPf, true, 2, 8, 1);            // exactly one load block
    gemm_case(2, 16, 16 * (4 * mxu::kFuPf + 1), true, 1, 4, 1);  // 4 load blocks and 1 instruction
    // The shape rule on a few calls.
    for (int M : {1, 2, 7, 16}) {
        const mxu::FuTile t = mxu::fu_tile_shape(M, 40, 96);
        gemm_case(M, 40, 96, M % 2 == 0, t.rows, t.cols, 1);
    }
}

// Several jobs in one launch: different shapes, tile shapes and output types.
void test_gemm_jobs() {
    const int M = 6;
    struct J {
        int N, K;
        bool bf16;
        int rows, cols;
    };
    const J jobs[4] = {{24, 64, true, 8, 8}, {7, 128, false, 2, 1}, {64, 32, false, 4, 4}, {3, 48, true, 1, 2}};
    std::vector<std::vector<uint16_t>> A, W;
    std::vector<std::vector<uint32_t>> ref, got;
    const std::vector<uint16_t> zeros(static_cast<size_t>(mxu::kFuMaxK) + 32, 0);
    mxu::FuGemmArgs q{};
    q.zero = zeros.data();
    q.M = M;
    int tiles = 0;
    for (const J& j : jobs) {
        A.push_back(rnd_bf16(static_cast<size_t>(M) * j.K, 1.5f));
        W.push_back(rnd_bf16(static_cast<size_t>(j.N) * j.K, 0.3f));
        ref.emplace_back(static_cast<size_t>(M) * j.N, 0x11111111u);
        got.emplace_back(static_cast<size_t>(M) * j.N, 0x11111111u);
    }
    for (size_t i = 0; i < 4; ++i) {
        const J& j = jobs[i];
        ref_gemm(A[i].data(), j.K, W[i].data(), M, j.N, j.K, ref[i].data(), j.N, j.bf16);
        q.job[q.jobs++] = mxu::FuGemmJob{A[i].data(), W[i].data(), got[i].data(), j.K, j.N, j.N, j.K, j.bf16 ? 1 : 0, j.rows, j.cols, tiles, mxu::fu_div_up(j.N, j.cols)};
        tiles += mxu::fu_gemm_tiles(M, j.N, j.rows, j.cols);
    }
    mx_emu::launch(dim3(static_cast<unsigned>(tiles)), 32, [&] { mxu::k_fu_mgemm(q); });
    for (size_t i = 0; i < 4; ++i) CHECK(ref[i] == got[i]);
    // The same list with 4 warps per CTA (the last CTA has warps without a tile).
    for (auto& g : got) std::fill(g.begin(), g.end(), 0x11111111u);
    mx_emu::launch(dim3(static_cast<unsigned>((tiles + 3) / 4)), 128, [&] { mxu::k_fu_mgemm(q); });
    for (size_t i = 0; i < 4; ++i) CHECK(ref[i] == got[i]);
}

void route_case(int T, int E, bool ties) {
    std::vector<float> logits = rnd_f32(static_cast<size_t>(T) * E, 3.0f), bias = rnd_f32(static_cast<size_t>(E), 0.2f);
    if (ties) {
        // Equal selection values: equal logits and equal bias in groups of experts, also at the edge of the top 8.
        for (int e = 0; e < E; ++e) bias[static_cast<size_t>(e)] = 0.125f;
        for (int t = 0; t < T; ++t)
            for (int e = 0; e < E; ++e) logits[static_cast<size_t>(t) * E + e] = static_cast<float>((e * 7 + t) % 5) - 2.0f;
        logits[3] = -0.0f;
        logits[4] = 0.0f;
    }
    std::vector<int32_t> ids_ref(static_cast<size_t>(T) * 8 + 2, -7), ids(ids_ref);
    std::vector<float> g_ref(static_cast<size_t>(T) * 8 + 2, -7.0f), g(g_ref);
    mx_emu::launch_serial(dim3(static_cast<unsigned>((T + 63) / 64)), 64, [&] { mxk::k_route(logits.data(), bias.data(), ids_ref.data(), g_ref.data(), T, E, 1.25f); });
    mx_emu::launch(dim3(static_cast<unsigned>(T)), mxu::kFuRouteThreads, [&] { mxu::k_fu_route(logits.data(), bias.data(), ids.data(), g.data(), E, 1.25f); });
    CHECK(ids == ids_ref);
    CHECK(std::memcmp(g.data(), g_ref.data(), g.size() * 4) == 0);
}

void test_route() {
    route_case(1, 128, false);
    route_case(5, 128, false);
    route_case(3, 128, true);
    route_case(2, 64, false);    // fewer experts than threads
    route_case(2, 8, true);      // all experts are selected
}

// k_fu_qr against 2 x mxk::k_l2_clip and mxk::k_rel_logits.
void qr_case(int T, int H, int HD, int E, bool with_tau, float q_scale_size) {
    const int DR = mxu::kFuRelDims;
    const int64_t rows = static_cast<int64_t>(T) * H;
    const std::vector<uint16_t> q = rnd_bf16(static_cast<size_t>(rows) * HD, q_scale_size), qs = rnd_bf16(static_cast<size_t>(H) * HD, 1.0f);
    const std::vector<uint16_t> r = rnd_bf16(static_cast<size_t>(rows) * DR, 2.0f), rs = rnd_bf16(static_cast<size_t>(H) * DR, 1.0f);
    const std::vector<uint16_t> proj = rnd_bf16(static_cast<size_t>(DR) * E, 0.5f);
    const std::vector<float> tau = rnd_f32(static_cast<size_t>(T), 2.0f);
    const float* tp = with_tau ? tau.data() : nullptr;
    std::vector<uint16_t> qc(q.size() + 2, 0x7fc1u), rc(r.size() + 2, 0x7fc1u), rel(static_cast<size_t>(rows) * E + 2, 0x7fc1u);
    std::vector<uint16_t> qc2 = qc, rc2 = rc, rel2 = rel;
    mx_emu::launch_serial(dim3(static_cast<unsigned>((rows + 127) / 128)), 128, [&] { mxk::k_l2_clip(q.data(), qs.data(), tp, qc.data(), T, H, HD, 1.5f, 1e-5f); });
    mx_emu::launch_serial(dim3(static_cast<unsigned>((rows + 127) / 128)), 128, [&] { mxk::k_l2_clip(r.data(), rs.data(), tp, rc.data(), T, H, DR, 2.5f, 1e-5f); });
    mx_emu::launch_serial(dim3(static_cast<unsigned>((rows * E + 255) / 256)), 256, [&] { mxk::k_rel_logits(rc.data(), proj.data(), rel.data(), rows, DR, E); });
    CHECK(mxu::fu_qr_ok(T, H, HD, DR, E));
    const mxu::FuQrArgs a{q.data(), qs.data(), r.data(), rs.data(), tp, qc2.data(), rc2.data(), proj.data(), rel2.data(), H, HD, DR, E, 1.5f, 2.5f, 1e-5f};
    mx_emu::launch(dim3(static_cast<unsigned>(rows)), mxu::kFuQrThreads, [&] { mxu::k_fu_qr(a); });
    CHECK(qc == qc2);
    CHECK(rc == rc2);
    CHECK(rel == rel2);
}

void test_qr() {
    qr_case(1, 6, 128, 1024, false, 1.0f);    // the widths of the model; the clip is active (norm above the threshold)
    qr_case(3, 4, 128, 1024, true, 1.0f);     // with the scale tau of a global layer
    qr_case(2, 3, 128, 300, false, 0.01f);    // the clip is not active (factor 1); E not a multiple of the threads
    qr_case(2, 2, 64, 40, true, 1.0f);        // narrow heads; less distances than threads
    {
        // A row of zeros: norm 0.
        const int T = 1, H = 2, HD = 128, E = 64, DR = mxu::kFuRelDims;
        std::vector<uint16_t> q(static_cast<size_t>(H) * HD, 0), qs = rnd_bf16(static_cast<size_t>(H) * HD, 1.0f), r(static_cast<size_t>(H) * DR, 0),
                              rs = rnd_bf16(static_cast<size_t>(H) * DR, 1.0f), proj = rnd_bf16(static_cast<size_t>(DR) * E, 0.5f);
        std::vector<uint16_t> qc(q.size(), 1), rc(r.size(), 1), rel(static_cast<size_t>(H) * E, 1), qc2 = qc, rc2 = rc, rel2 = rel;
        mx_emu::launch_serial(dim3(1), 128, [&] { mxk::k_l2_clip(q.data(), qs.data(), nullptr, qc.data(), T, H, HD, 1.5f, 1e-5f); });
        mx_emu::launch_serial(dim3(1), 128, [&] { mxk::k_l2_clip(r.data(), rs.data(), nullptr, rc.data(), T, H, DR, 2.5f, 1e-5f); });
        mx_emu::launch_serial(dim3(1), 256, [&] { mxk::k_rel_logits(rc.data(), proj.data(), rel.data(), H, DR, E); });
        const mxu::FuQrArgs a{q.data(), qs.data(), r.data(), rs.data(), nullptr, qc2.data(), rc2.data(), proj.data(), rel2.data(), H, HD, DR, E, 1.5f, 2.5f, 1e-5f};
        mx_emu::launch(dim3(static_cast<unsigned>(H)), mxu::kFuQrThreads, [&] { mxu::k_fu_qr(a); });
        CHECK(qc == qc2 && rc == rc2 && rel == rel2);
    }
    CHECK(!mxu::fu_qr_ok(0, 24, 128, 16, 1024));
    CHECK(!mxu::fu_qr_ok(1, 0, 128, 16, 1024));
    CHECK(!mxu::fu_qr_ok(1, 24, 0, 16, 1024));
    CHECK(!mxu::fu_qr_ok(1, 24, 257, 16, 1024));
    CHECK(!mxu::fu_qr_ok(1, 24, 128, 8, 1024));
    CHECK(!mxu::fu_qr_ok(1, 24, 128, 16, 0));
    CHECK(!mxu::fu_qr_ok(1, 24, 128, 16, 1025));
    CHECK(mxu::fu_qr_ok(16, 24, 128, 16, 1024));
}

void test_conditions() {
    CHECK(mxu::fu_gemm_ok(1, 64, 4608));
    CHECK(mxu::fu_gemm_ok(16, 2304, 64));
    CHECK(!mxu::fu_gemm_ok(0, 64, 4608));
    CHECK(!mxu::fu_gemm_ok(17, 64, 4608));
    CHECK(!mxu::fu_gemm_ok(1, 0, 4608));
    CHECK(!mxu::fu_gemm_ok(1, 64, 0));
    CHECK(!mxu::fu_gemm_ok(1, 64, 24));
    CHECK(!mxu::fu_gemm_ok(1, 64, mxu::kFuMaxK + 16));
    CHECK(mxu::fu_gemm_ok(1, 64, mxu::kFuMaxK));
    CHECK(mxu::fu_div_up(9, 8) == 2 && mxu::fu_div_up(8, 8) == 1);
    CHECK(mxu::fu_gemm_tiles(5, 19, 2, 4) == 5 * 3);
    // The shape rule: a GEMM with few columns gets narrow tiles; a wide GEMM gets full column tiles.
    const mxu::FuTile down = mxu::fu_tile_shape(1, 64, 4608), router = mxu::fu_tile_shape(1, 128, 2304), wo = mxu::fu_tile_shape(1, 2304, 3072);
    CHECK(down.rows == 1 && down.cols == 1);
    CHECK(router.rows == 1 && router.cols == 2);
    CHECK(wo.rows == 1 && wo.cols == 8);
    for (int M = 1; M <= 16; ++M)
        for (int N : {8, 64, 128, 2304, 3072})
            for (int K : {64, 2304, 4608}) {
                const mxu::FuTile t = mxu::fu_tile_shape(M, N, K);
                CHECK(t.rows >= 1 && t.rows <= 16 && (t.rows & (t.rows - 1)) == 0 && t.cols >= 1 && t.cols <= 8 && (t.cols & (t.cols - 1)) == 0);
                CHECK(t.rows < 2 * M || t.rows == 1);
                CHECK(mxu::fu_tile_bound_us(M, N, K, t.rows, t.cols) <= mxu::fu_tile_bound_us(M, N, K, 16, 8));
            }
    CHECK(mxu::fu_tile_bound_us(1, 64, 4608, 1, 8) > 3.0 && mxu::fu_tile_bound_us(1, 64, 4608, 1, 8) < 4.0);     // 82.9 KB in one SM
    CHECK(mxu::fu_tile_bound_us(1, 2304, 3072, 1, 8) > 8.0 && mxu::fu_tile_bound_us(1, 2304, 3072, 1, 8) < 9.5); // the device rate is the bound
}

void test_switches() {
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    FusedSwitches s = read_fused_switches(get);
    CHECK(!s.ref && !s.stats && s.on[kFuDense] && s.on[kFuRoute]);
    env["MX_FUSED_DENSE"] = "0";
    s = read_fused_switches(get);
    CHECK(!s.on[kFuDense] && s.on[kFuRoute]);
    env["MX_FUSED_CTRL3"] = "0";
    s = read_fused_switches(get);
    CHECK(!s.on[kFuCtrl3] && s.on[kFuQr] && s.on[kFuRoute]);
    env.erase("MX_FUSED_CTRL3");
    CHECK(read_fused_switches(get).on[kFuCtrl3]);
    env["MX_FUSED_DENSE"] = "1";
    env["MX_FUSED_ROUTE"] = "0";
    s = read_fused_switches(get);
    CHECK(s.on[kFuDense] && !s.on[kFuRoute]);
    env.erase("MX_FUSED_ROUTE");
    env["MX_FUSED"] = "0";
    s = read_fused_switches(get);
    CHECK(!s.on[kFuDense] && !s.on[kFuRoute]);
    env["MX_FUSED"] = "1";
    env["MX_REF"] = "1";
    s = read_fused_switches(get);
    CHECK(s.ref && !s.on[kFuDense] && !s.on[kFuRoute]);
    env["MX_REF"] = "";
    env["MX_FAST_STATS"] = "1";
    s = read_fused_switches(get);
    CHECK(!s.ref && s.stats && s.on[kFuDense] && s.on[kFuRoute]);
    env["MX_FUSED"] = "2";
    CHECK_THROWS(read_fused_switches(get));
    env["MX_FUSED"] = "10";
    CHECK_THROWS(read_fused_switches(get));
    env.erase("MX_FUSED");

    CHECK(std::string(fused_kernel_name(kFuDense)) == "DENSE");
    CHECK(std::string(fused_kernel_name(kFuRoute)) == "ROUTE");
    CHECK(std::string(fused_kernel_name(kFuQr)) == "QR");
    CHECK(std::string(fused_kernel_name(kFuCtrl3)) == "CTRL3");
    CHECK(std::string(fused_kernel_name(-1)) == "?");
    CHECK(std::string(fused_kernel_name(kFuCount)) == "?");
    FusedCounters c;
    c.calls[kFuRoute] = 3;
    c.launches[kFuRoute] = 3;
    c.fallback[kFuRoute][kFfShape] = 2;
    c.fallback[kFuDense][kFfAlign] = 4;
    const std::string j = fused_counters_json(s, c);
    CHECK(j.find("\"mx_fused_stats\": 1") != std::string::npos);
    CHECK(j.find("\"ROUTE\": {\"on\": 1, \"calls\": 3, \"launches\": 3, \"fallback_switch\": 0, \"fallback_shape\": 2, \"fallback_align\": 0}") != std::string::npos);
    CHECK(j.find("\"DENSE\": {\"on\": 1, \"calls\": 0, \"launches\": 0, \"fallback_switch\": 0, \"fallback_shape\": 0, \"fallback_align\": 4}") != std::string::npos);
    s.ref = true;
    CHECK(fused_counters_json(s, c).find("\"MX_REF\": 1") != std::string::npos);
}

}  // namespace

int main() {
    test_conditions();
    test_switches();
    test_gemm();
    test_gemm_jobs();
    test_route();
    test_qr();
    return test_result("test_round_fused_emu");
}
