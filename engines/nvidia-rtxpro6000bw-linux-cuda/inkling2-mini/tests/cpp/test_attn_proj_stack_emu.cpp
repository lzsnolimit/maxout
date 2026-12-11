// Host test of node Q1 with the CUDA emulation (tests/cpp/cuda_emu.hpp): the stacked dense GEMM
// (kernels/fast_gemm_stack.cuh) against the present dense kernel (mxf::k_gemm2, the variants that the engine uses
// for the attention projections), against the reference kernel (mxk::k_gemm_mma) and against a plain host sum; and
// the host rules of src/engine/attn_proj_stack.hpp (switches, plan, counters).
// What this test can show: the part table, the tile cut, the staging and the output map of the stacked kernel are
// correct, each output value gets the instruction groups of the reference kernel in the same order, and a stacked
// launch runs the same number of warp instructions as the launches of the dense variant "big2h" for its parts.
// What it cannot show: the bits of the real tensor-core instruction and the behaviour of the device. The card
// check is tests/cpp/test_attn_proj_stack_card.cpp.
#include <cuda_runtime.h>   // tests/cpp/emu/cuda_runtime.h: the emulation

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "engine/attn_proj_stack.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "mini_test.hpp"

// The kernel headers hold one PTX statement, in mxk::mma_bf16. These two macros turn it into a call of the
// emulated instruction (as in tests/cpp/test_fast_kernels_emu.cpp). MX_EMU: the kernel headers then use host
// functions with the meaning of cp.async and ldmatrix.
#define MX_EMU 1
#define asm
#define volatile(...) mx_emu::mma(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c)
#include "kernels/ref_kernels.cuh"
#include "kernels/fast_kernels.cuh"
#include "kernels/fast_gemm_v2.cuh"
#include "kernels/fast_gemm_stack.cuh"
#undef volatile
#undef asm

using namespace mx;

namespace {

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
// A BF16 value in about [-2, 2], with some exact zeros and negative zeros.
uint16_t rnd_bf16() {
    const uint32_t r = rnd32();
    if (r % 37 == 0) return 0x0000u;
    if (r % 41 == 0) return 0x8000u;
    return f32_to_bf16((static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * 2.0f);
}

// BF16 values at a 16-byte address (the kernels copy 16 bytes at a time from each input row and weight row).
struct Buf {
    std::vector<uint16_t> store;
    uint16_t* p = nullptr;
    size_t n = 0;
    explicit Buf(size_t count, bool random = true, uint16_t fill = 0) : store(count + 8), n(count) {
        size_t off = 0;
        while ((reinterpret_cast<uintptr_t>(store.data() + off) & 15u) != 0) ++off;
        p = store.data() + off;
        for (size_t i = 0; i < n; ++i) p[i] = random ? rnd_bf16() : fill;
    }
    std::vector<uint16_t> copy() const { return std::vector<uint16_t>(p, p + n); }
};

// The model sum of one output value: one accumulator, k ascending.
float model_dot(const uint16_t* a, const uint16_t* w, int K) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc = mx_emu::dot_step(acc, bf16_to_f32(a[k]), bf16_to_f32(w[k]));
    return acc;
}

struct PartSpec {
    int input;    // index of the input buffer
    int N;
    int extra;    // c_stride = N + extra: the kernels must not write the extra values
};

constexpr uint16_t kMark = 0xABCDu;

// The launch of mx::q1_launch (src/engine/attn_proj_stack.cuh). Returns the number of warp instructions.
uint64_t emu_launch_stack(const mxf::StackArgs& a, const Q1Plan& p) {
    const dim3 grid(static_cast<unsigned>(p.col_tiles), static_cast<unsigned>(p.row_tiles));
    const uint64_t i0 = mx_emu::g_instructions;
    mx_emu::launch(grid, 256, [&] { mxf::k_gemm_stack<2, 4, 4, 4, 32, 2, 0>(a); });
    return mx_emu::g_instructions - i0;
}

int g_cases = 0, g_parts = 0;

// One stacked launch of the parts `specs` over `inputs` input buffers with M rows, against: the dense variant
// "big2h" for each part alone (and, with `others`, the variants mid2yk64 and low2h), the reference kernel, the model.
void stack_case(int M, int K, const std::vector<int>& a_strides, const std::vector<PartSpec>& specs, bool others) {
    ++g_cases;
    std::vector<Buf> A;
    for (int st : a_strides) A.emplace_back(static_cast<size_t>(M) * st);
    std::vector<Buf> W, C_stack, C_big, C_ref;
    for (const PartSpec& s : specs) {
        W.emplace_back(static_cast<size_t>(s.N) * K);
        const size_t n = static_cast<size_t>(M) * (s.N + s.extra);
        C_stack.emplace_back(n, false, kMark);
        C_big.emplace_back(n, false, kMark);
        C_ref.emplace_back(n, false, kMark);
    }
    mxf::StackArgs a{};
    Q1Part hp[kQ1MaxParts];
    for (size_t i = 0; i < specs.size(); ++i) {
        const PartSpec& s = specs[i];
        a.part[i] = mxf::StackPart{A[s.input].p, W[i].p, C_stack[i].p, a_strides[s.input], s.N + s.extra, s.N, 0};
        hp[i] = Q1Part{reinterpret_cast<uintptr_t>(A[s.input].p), reinterpret_cast<uintptr_t>(W[i].p), reinterpret_cast<uintptr_t>(C_stack[i].p),
                       a_strides[s.input], s.N + s.extra, s.N};
    }
    a.parts = static_cast<int32_t>(specs.size());
    a.M = M;
    a.K = K;
    const Q1Plan plan = q1_plan(hp, a.parts, M, K, 1);
    CHECK(plan.reason == -1);
    if (plan.reason != -1) return;
    int64_t want_tiles = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        CHECK(plan.tile0[i] == want_tiles);
        a.part[i].tile0 = plan.tile0[i];
        want_tiles += (specs[i].N + 127) / 128;
    }
    CHECK(plan.col_tiles == want_tiles && plan.row_tiles == (M + 127) / 128);
    const uint64_t ins_stack = emu_launch_stack(a, plan);

    uint64_t ins_big = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        ++g_parts;
        const PartSpec& s = specs[i];
        const int cs = s.N + s.extra, as = a_strides[s.input];
        const uint16_t* Ap = A[s.input].p;
        // The present dense kernel, variant "big2h" (launch_dense2, case 18), for this part alone.
        const mxf::FastGemmArgs g{Ap, as, nullptr, W[i].p, nullptr, M, s.N, K, C_big[i].p, cs, 1, 0};
        const uint64_t i0 = mx_emu::g_instructions;
        mx_emu::launch(dim3(static_cast<unsigned>((s.N + 127) / 128), static_cast<unsigned>((M + 127) / 128)), 256,
                       [&] { mxf::k_gemm2<mxf::kFmtBf16, 2, 4, 4, 4, 32, 2, 5>(mxf::Gemm2Args{g, nullptr, nullptr, nullptr}, nullptr); });
        ins_big += mx_emu::g_instructions - i0;
        // The reference kernel, as RefEngine::Impl::gemm launches it.
        const mxk::GemmArgs r{Ap, as, nullptr, W[i].p, M, s.N, K, C_ref[i].p, cs, 1, 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mx_emu::launch(dim3(static_cast<unsigned>((s.N + cols - 1) / cols), static_cast<unsigned>((M + 15) / 16)), 32 * warps, [&] { mxk::k_gemm_mma(r); });
        // The model, and the marks of the places that no kernel may write.
        std::vector<uint16_t> model(static_cast<size_t>(M) * cs, kMark);
        for (int row = 0; row < M; ++row)
            for (int n = 0; n < s.N; ++n)
                model[static_cast<size_t>(row) * cs + n] = f32_to_bf16(model_dot(Ap + static_cast<size_t>(row) * as, W[i].p + static_cast<size_t>(n) * K, K));
        CHECK(C_stack[i].copy() == C_big[i].copy());
        CHECK(C_stack[i].copy() == C_ref[i].copy());
        CHECK(C_stack[i].copy() == model);
        if (others) {
            // The variants that the rule of the engine gives to the small projections at 2,048 rows:
            // mid2yk64 (case 31) and low2h (case 26).
            Buf c31(static_cast<size_t>(M) * cs, false, kMark), c26(static_cast<size_t>(M) * cs, false, kMark);
            mxf::FastGemmArgs g2 = g;
            g2.C = c31.p;
            mx_emu::launch(dim3(static_cast<unsigned>((s.N + 63) / 64), static_cast<unsigned>((M + 63) / 64)), 256,
                           [&] { mxf::k_gemm2<mxf::kFmtBf16, 2, 4, 2, 2, 64, 1, 13>(mxf::Gemm2Args{g2, nullptr, nullptr, nullptr}, nullptr); });
            g2.C = c26.p;
            mx_emu::launch(dim3(static_cast<unsigned>((s.N + 63) / 64), static_cast<unsigned>((M + 31) / 32)), 256,
                           [&] { mxf::k_gemm2<mxf::kFmtBf16, 2, 4, 1, 2, 32, 4, 5>(mxf::Gemm2Args{g2, nullptr, nullptr, nullptr}, nullptr); });
            CHECK(C_stack[i].copy() == c31.copy());
            CHECK(C_stack[i].copy() == c26.copy());
        }
    }
    // The stacked launch runs the warp instructions of the big2h launches of its parts, no more and no fewer.
    CHECK(ins_stack == ins_big);
    CHECK(ins_stack > 0);
}

void test_kernel() {
    // One part: the kernel is then the dense kernel with one more table read.
    stack_case(16, 64, {64}, {{0, 24, 5}}, false);
    // The structure of a local layer application in small: parts q, gate, r from input 0, k from input 1, v from
    // input 2, sink from input 0. Full tiles, partial column tiles (24, 40 and 7 columns; an odd count has a
    // last pair with one value), one row tile with 1 row and 17 rows (copies of the last row in the unused places).
    const std::vector<PartSpec> local = {{0, 128, 0}, {0, 130, 3}, {0, 40, 0}, {1, 128, 1}, {2, 64, 0}, {0, 24, 6}};
    stack_case(1, 64, {64, 72, 64}, local, false);
    stack_case(17, 128, {128, 128, 136}, local, true);
    // Two row tiles (128 rows and 2 rows) and 8 parts (a global layer application: two more parts with one
    // partial tile each). The inputs have different strides.
    const std::vector<PartSpec> global = {{0, 128, 0}, {0, 128, 0}, {0, 48, 0}, {1, 136, 2}, {2, 128, 0}, {0, 24, 0}, {1, 32, 0}, {2, 7, 1}};
    stack_case(130, 64, {64, 80, 64}, global, false);
    // A part that starts after a part with a partial last tile must start at its own tile (K with 3 K steps of 32
    // more than the ring has stages).
    stack_case(33, 192, {192}, {{0, 9, 0}, {0, 129, 0}, {0, 1, 2}}, true);
    CHECK(g_cases == 5 && g_parts == 1 + 6 + 6 + 8 + 3);

    // A CTA outside the plan (a grid column after the last tile of the last part, a row tile after the last row)
    // writes nothing and ends.
    {
        Buf A(16 * 64), W(24 * 64), C(16 * 24, false, kMark);
        mxf::StackArgs a{};
        a.part[0] = mxf::StackPart{A.p, W.p, C.p, 64, 24, 24, 0};
        a.parts = 1;
        a.M = 16;
        a.K = 64;
        const uint64_t i0 = mx_emu::g_instructions;
        mx_emu::launch(dim3(2, 2), 256, [&] {
            if (blockIdx.x == 0 && blockIdx.y == 0) return;   // only the three CTAs outside the plan run the kernel
            mxf::k_gemm_stack<2, 4, 4, 4, 32, 2, 0>(a);
        });
        CHECK(mx_emu::g_instructions == i0);
        CHECK(C.copy() == std::vector<uint16_t>(16 * 24, kMark));
    }
}

void test_diff_kernel() {
    const int64_t n = 256 * 64 + 77;   // two CTAs; the last thread with work has 13 values
    std::vector<uint16_t> a(static_cast<size_t>(n)), b;
    for (auto& x : a) x = rnd_bf16();
    b = a;
    unsigned diffs = 0;
    const dim3 grid(static_cast<unsigned>((n + 256 * 64 - 1) / (256 * 64)));
    CHECK(grid.x == 2);
    mx_emu::launch_serial(grid, 256, [&] { mxf::k_stack_diff(a.data(), b.data(), n, &diffs); });
    CHECK(diffs == 0);
    b[0] ^= 1u;
    b[63] ^= 0x8000u;
    b[64] ^= 1u;
    b[static_cast<size_t>(n) - 1] ^= 2u;
    b[256 * 64] ^= 4u;
    mx_emu::launch_serial(grid, 256, [&] { mxf::k_stack_diff(a.data(), b.data(), n, &diffs); });
    CHECK(diffs == 5);
    // +0 and -0 have different bits: they count.
    std::vector<uint16_t> z0(64, 0x0000u), z1(64, 0x8000u);
    diffs = 0;
    mx_emu::launch_serial(dim3(1), 256, [&] { mxf::k_stack_diff(z0.data(), z1.data(), 64, &diffs); });
    CHECK(diffs == 64);
}

Q1Switches switches(const std::map<std::string, std::string>& env) {
    return read_q1_switches([&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    });
}

void test_switches() {
    Q1Switches s = switches({});
    CHECK(s.on && !s.ref && !s.stats && !s.check && s.min_rows == kQ1MinRowsDefault);
    s = switches({{"MX_Q1", ""}, {"MX_Q1_MIN_ROWS", ""}});
    CHECK(s.on && s.min_rows == kQ1MinRowsDefault);
    s = switches({{"MX_Q1", "0"}});
    CHECK(!s.on && !s.ref);
    s = switches({{"MX_Q1", "1"}, {"MX_FAST_STATS", "1"}, {"MX_Q1_CHECK", "1"}, {"MX_Q1_MIN_ROWS", "2048"}});
    CHECK(s.on && s.stats && s.check && s.min_rows == 2048);
    s = switches({{"MX_REF", "1"}, {"MX_Q1", "1"}});
    CHECK(!s.on && s.ref);
    s = switches({{"MX_Q1_MIN_ROWS", "1"}});
    CHECK(s.min_rows == 1);
    CHECK_THROWS(switches({{"MX_Q1", "2"}}));
    CHECK_THROWS(switches({{"MX_Q1", "on"}}));
    CHECK_THROWS(switches({{"MX_Q1_CHECK", "yes"}}));
    CHECK_THROWS(switches({{"MX_REF", "x"}}));
    CHECK_THROWS(switches({{"MX_FAST_STATS", "2"}}));
    CHECK_THROWS(switches({{"MX_Q1_MIN_ROWS", "0"}}));
    CHECK_THROWS(switches({{"MX_Q1_MIN_ROWS", "-4"}}));
    CHECK_THROWS(switches({{"MX_Q1_MIN_ROWS", "12a"}}));
    CHECK_THROWS(switches({{"MX_Q1_MIN_ROWS", "99999999999"}}));

    // The override of the measurement tool.
    CHECK(q1_force() == -1);
    CHECK(q1_enabled(true, false, -1) && !q1_enabled(false, false, -1) && !q1_enabled(false, true, -1));
    CHECK(q1_enabled(false, false, 1) && !q1_enabled(true, false, 0));
    CHECK(!q1_enabled(false, true, 1) && !q1_enabled(false, true, 0));   // MX_REF=1 keeps the node off
    q1_force() = 1;
    CHECK(q1_force() == 1);
    q1_force() = -1;

    CHECK(std::string(q1_fallback_name(kQ1FbSwitch)) == "switch" && std::string(q1_fallback_name(kQ1FbRows)) == "rows");
    CHECK(std::string(q1_fallback_name(kQ1FbShape)) == "shape" && std::string(q1_fallback_name(kQ1FbAlign)) == "align");
    CHECK(std::string(q1_fallback_name(-1)) == "?" && std::string(q1_fallback_name(kQ1FbCount)) == "?");

    Q1Counters c;
    c.calls = 48;
    c.launches = 48;
    c.parts = 304;
    c.ctas = 52480;
    c.fallback[kQ1FbSwitch] = 1;
    c.fallback[kQ1FbRows] = 2;
    c.fallback[kQ1FbShape] = 3;
    c.fallback[kQ1FbAlign] = 4;
    c.check_runs = 5;
    Q1Switches sw;
    sw.check = true;
    const std::string j = q1_counters_json(sw, c, 6);
    CHECK(j ==
          "{\"mx_q1_stats\": 1, \"MX_REF\": 0, \"on\": 1, \"min_rows\": 256, \"check\": 1, \"calls\": 48, \"launches\": 48, \"parts\": 304, "
          "\"ctas\": 52480, \"fallback_switch\": 1, \"fallback_rows\": 2, \"fallback_shape\": 3, \"fallback_align\": 4, \"check_runs\": 5, "
          "\"check_diffs\": 6}");
    sw.ref = true;
    sw.on = false;
    sw.check = false;
    CHECK(q1_counters_json(sw, Q1Counters{}, 0).find("\"MX_REF\": 1, \"on\": 0, \"min_rows\": 256, \"check\": 0, \"calls\": 0") != std::string::npos);
}

void test_plan() {
    CHECK(q1_col_tiles(1) == 1 && q1_col_tiles(128) == 1 && q1_col_tiles(129) == 2 && q1_col_tiles(3072) == 24);
    CHECK(q1_row_tiles(1) == 1 && q1_row_tiles(2048) == 16 && q1_row_tiles(2049) == 17);

    // The projections of the model: local layer application 68 column tiles, global 70; 16 row tiles at 2,048 rows.
    const int64_t D = 2304;
    auto part = [&](int64_t N, uint64_t slot) { return Q1Part{0x10000u + 0x100000u * slot, 0x20000000u + 0x4000000u * slot, 0x60000000u + 0x4000000u * slot, D, N, N}; };
    const Q1Part model[8] = {part(3072, 0), part(3072, 1), part(384, 2), part(1024, 3), part(1024, 4), part(24, 5), part(32, 6), part(32, 7)};
    Q1Plan p = q1_plan(model, 6, 2048, D, kQ1MinRowsDefault);
    CHECK(p.reason == -1 && p.col_tiles == 68 && p.row_tiles == 16);
    CHECK(p.tile0[0] == 0 && p.tile0[1] == 24 && p.tile0[2] == 48 && p.tile0[3] == 51 && p.tile0[4] == 59 && p.tile0[5] == 67);
    p = q1_plan(model, 8, 2048, D, kQ1MinRowsDefault);
    CHECK(p.reason == -1 && p.col_tiles == 70 && p.row_tiles == 16 && p.tile0[6] == 68 && p.tile0[7] == 69);
    static_assert(q1_plan(nullptr, 0, 2048, 2304, 1).reason == kQ1FbShape, "the plan is a constant expression");

    // rows
    CHECK(q1_plan(model, 6, 255, D, 256).reason == kQ1FbRows);
    CHECK(q1_plan(model, 6, 256, D, 256).reason == -1 && q1_plan(model, 6, 256, D, 256).row_tiles == 2);
    CHECK(q1_plan(model, 6, 1, D, 1).reason == -1);
    CHECK(q1_plan(model, 6, 2048, D, 4096).reason == kQ1FbRows);
    // shape: part count, rows, K
    CHECK(q1_plan(model, 0, 2048, D, 1).reason == kQ1FbShape);
    CHECK(q1_plan(model, 9, 2048, D, 1).reason == kQ1FbShape);
    CHECK(q1_plan(model, 6, 0, D, 1).reason == kQ1FbShape);
    CHECK(q1_plan(model, 6, 2048, 0, 1).reason == kQ1FbShape);
    CHECK(q1_plan(model, 6, 2048, 2304 + 16, 1).reason == kQ1FbShape);       // not a multiple of the K step
    CHECK(q1_plan(model, 6, 2048, 2304 + 32, 1).reason == kQ1FbShape);       // a multiple of 32, not of the 64 of fast_shape_ok (and above the stride)
    CHECK(q1_plan(model, 6, 2048, (1 << 24) + 64, 1).reason == kQ1FbShape);
    CHECK(q1_plan(model, 6, (1 << 24) + 1, D, 1).reason == kQ1FbShape);
    // shape: one part
    auto one = [&](const Q1Part& q, int64_t K = 2304) { return q1_plan(&q, 1, 2048, K, 1).reason; };
    Q1Part q = part(1024, 0);
    CHECK(one(q) == -1);
    q.N = 0;
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.N = (1 << 24) + 1;
    q.c_stride = q.N;
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.a_stride = 2296;   // below K
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.c_stride = 1023;   // below N
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.a_stride = int64_t{1} << 31;
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.c_stride = int64_t{1} << 31;
    CHECK(one(q) == kQ1FbShape);
    q = part(1024, 0);
    q.c_stride = 1029;   // a wider output row is permitted
    CHECK(one(q) == -1);
    // align
    q = part(1024, 0);
    q.a_addr += 8;
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.w_addr += 2;
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.c_addr += 1;
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.c_addr += 2;       // an output at an address that is not a multiple of 4: single stores (kernel test, N = 7)
    CHECK(one(q) == -1);
    q = part(1024, 0);
    q.a_stride = 2308;   // not a multiple of 8
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.a_addr = 0;
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.w_addr = 0;
    CHECK(one(q) == kQ1FbAlign);
    q = part(1024, 0);
    q.c_addr = 0;
    CHECK(one(q) == kQ1FbAlign);
    // The second part has the fault: the reason is that of the part.
    Q1Part two[2] = {part(1024, 0), part(1024, 1)};
    two[1].w_addr += 4;
    CHECK(q1_plan(two, 2, 2048, D, 1).reason == kQ1FbAlign);
    two[1] = part(0, 1);
    CHECK(q1_plan(two, 2, 2048, D, 1).reason == kQ1FbShape);
}

}  // namespace

int main() {
    test_switches();
    test_plan();
    test_diff_kernel();
    test_kernel();
    return test_result("attn_proj_stack_emu");
}
