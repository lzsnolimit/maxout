// Bit-identity tests of the small-kernel fast paths of perf/node-d10 against the reference launches that they
// replace. Each case runs the reference launch sequence with set_d10_override(0) and the fast path with its bit
// selected, from the same inputs, and compares every output buffer bit for bit (unwritten regions included: both
// runs start from the same fill pattern). The launch counters (d10_launches) check that the reference run used no
// fast kernel and that the fast run used one; the fall-back cases check that an unsupported shape, the switch and
// the master switch give the reference path.
//
//   ink4060_test_d10            all suites (CTest)
#include "ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <vector>

using namespace ink4060;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

cudaStream_t g_stream;
std::mt19937 g_rng(4060u);
std::vector<void*> g_allocs;
int g_fail = 0;
int g_cases = 0;

template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    g_allocs.push_back(p);
    return p;
}
void free_all() {
    for (void* p : g_allocs) cudaFree(p);
    g_allocs.clear();
}
__nv_bfloat16* rand_bf(size_t n, float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<__nv_bfloat16> h(n);
    for (auto& v : h) v = __float2bfloat16(d(g_rng));
    auto* p = dalloc<__nv_bfloat16>(n);
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    return p;
}
float* rand_f(size_t n, float sd = 1.0f) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> h(n);
    for (auto& v : h) v = d(g_rng);
    auto* p = dalloc<float>(n);
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}
template <class T> T* upload(const std::vector<T>& h) {
    auto* p = dalloc<T>(h.size());
    CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct Out {
    void* p;
    size_t bytes;
};
using Fn = std::function<void()>;

std::vector<uint8_t> grab_all(const std::vector<Out>& outs) {
    CUDA_CHECK(cudaStreamSynchronize(g_stream));
    std::vector<uint8_t> all;
    for (const Out& o : outs) {
        std::vector<uint8_t> h(o.bytes);
        CUDA_CHECK(cudaMemcpy(h.data(), o.p, o.bytes, cudaMemcpyDeviceToHost));
        all.insert(all.end(), h.begin(), h.end());
    }
    return all;
}
uint64_t launches_total() {
    uint64_t n = 0;
    for (int b = 0; b < kD10NumBits; ++b) n += d10_launches(b);
    return n;
}
uint64_t g_fast_delta[kD10NumBits];   // launches per fast path in the fast run of the last compare()
void fail(const char* name, const char* what) {
    ++g_fail;
    std::printf("FAIL %s: %s\n", name, what);
    std::fflush(stdout);
}

// ref and fast are run from the same state (reset() restores inputs that a run changes). expect_fast: the fast
// run must use a fast kernel (true) or must not (false: fall-back case).
void compare(const char* name, const Fn& ref, const Fn& fast, const std::vector<Out>& outs, int mask,
             bool expect_fast = true, const Fn& reset = nullptr) {
    ++g_cases;
    for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0x5a, o.bytes));
    if (reset) reset();
    set_d10_override(0);
    const uint64_t n0 = launches_total();
    ref();
    const auto a = grab_all(outs);
    const uint64_t n1 = launches_total();
    for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0x5a, o.bytes));
    if (reset) reset();
    set_d10_override(mask);
    for (int i = 0; i < kD10NumBits; ++i) g_fast_delta[i] = d10_launches(i);
    fast();
    const auto b = grab_all(outs);
    const uint64_t n2 = launches_total();
    for (int i = 0; i < kD10NumBits; ++i) g_fast_delta[i] = d10_launches(i) - g_fast_delta[i];
    set_d10_override(0);
    if (n1 != n0) fail(name, "the reference run used a fast kernel");
    if (expect_fast && n2 == n1) fail(name, "the fast run used no fast kernel");
    if (!expect_fast && n2 != n1) fail(name, "the fall-back run used a fast kernel");
    if (a != b) {
        size_t nd = 0, first = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) {
                if (!nd) first = i;
                ++nd;
            }
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "%zu of %zu bytes differ (first at %zu)", nd, a.size(), first);
        fail(name, msg);
    }
}

constexpr float kEps = 1e-6f;

// ---- rel table ----
void test_rel_table() {
    const int H = 24, DREL = 16, REXT = 1024;
    const int counts[4] = {4, 1, 3, 2};
    int R = 0, row_off[4];
    for (int s = 0; s < 4; ++s) {
        row_off[s] = R;
        R += counts[s];
    }
    __nv_bfloat16* rr = rand_bf(static_cast<size_t>(64) * H * DREL);
    __nv_bfloat16* rs = rand_bf(static_cast<size_t>(H) * DREL);
    __nv_bfloat16* rp = rand_bf(static_cast<size_t>(DREL) * REXT + 8);
    __nv_bfloat16* rt = dalloc<__nv_bfloat16>(static_cast<size_t>(64) * H * REXT + 8);
    DecodeStepMeta* meta = upload<DecodeStepMeta>({{777, 778}, {5, 6}});
    const int posv[][4] = {{72000, 71003, 70500, 72111}, {0, 5, 1000, 1019}, {1021, 1023, 1024, 3}, {7, 8, 9, 15}};
    for (int pc = 0; pc < 4; ++pc) {
        for (int glob = 0; glob < 2; ++glob) {
            for (int use_meta = 0; use_meta < 2; ++use_meta) {
                const Fn f = [&] {
                    RelMultiArgs ra{};
                    ra.num_streams = 4;
                    for (int s = 0; s < 4; ++s) {
                        ra.pos0[s] = posv[pc][s];
                        ra.row_off[s] = row_off[s];
                        ra.meta[s] = (use_meta && s < 2) ? meta + s : nullptr;
                    }
                    launch_rel_table_multi(rr, rs, rp, ra, R, rt, H, DREL, REXT, glob, 8.0f, 8192.0f, 0.1f, g_stream);
                };
                compare("rel table multi", f, f, {{rt, static_cast<size_t>(R) * H * REXT * 2}}, kD10Rel);
            }
        }
    }
    for (int rows : {1, 7, 16, 17, 40}) {
        for (int pos0 : {0, 1000, REXT - 2, REXT - 1, 36000}) {
            for (int glob = 0; glob < 2; ++glob) {
                const DecodeStepMeta* m = pos0 == 1000 ? meta : nullptr;
                const Fn f = [&] {
                    launch_rel_table_prefill(rr, rs, rp, pos0, rt, rows, H, DREL, REXT, glob, 8.0f, 8192.0f, 0.1f, g_stream, m);
                };
                // a chunk (more than 16 rows, no meta) that starts before position rel_extent - 1 keeps the reference kernel
                const bool fast = !(m == nullptr && rows > 16 && pos0 + 1 < REXT);
                compare("rel table prefill", f, f, {{rt, static_cast<size_t>(rows) * H * REXT * 2}}, kD10Rel, fast);
            }
        }
    }
    // perf/node-p7a: a launch of one stream without verify meta uses the kernel without a stack frame
    // (rel_nostack_launches); set_rel_nostack_override(0) gives the kernel with the argument structure
    for (int ns = 0; ns < 2; ++ns) {
        set_rel_nostack_override(ns);
        for (int rows : {7, 17, 40}) {
            for (int pos0 : {5, REXT - 1, 36000}) {
                for (int glob = 0; glob < 2; ++glob) {
                    const Fn f = [&] {
                        launch_rel_table_prefill(rr, rs, rp, pos0, rt, rows, H, DREL, REXT, glob, 8.0f, 8192.0f, 0.1f, g_stream, nullptr);
                    };
                    const bool fast = !(rows > 16 && pos0 + 1 < REXT);
                    const uint64_t c0 = rel_nostack_launches();
                    compare("rel table prefill, no stack frame", f, f, {{rt, static_cast<size_t>(rows) * H * REXT * 2}}, kD10Rel, fast);
                    if (rel_nostack_launches() - c0 != ((ns && fast) ? 1u : 0u)) fail("rel table prefill, no stack frame", "launch count");
                }
            }
        }
        {
            const uint64_t c0 = rel_nostack_launches();
            const Fn fm = [&] { launch_rel_table_prefill(rr, rs, rp, 1000, rt, 4, H, DREL, REXT, 1, 8.0f, 8192.0f, 0.1f, g_stream, meta); };
            compare("rel table with meta", fm, fm, {{rt, 4ULL * H * REXT * 2}}, kD10Rel);
            if (rel_nostack_launches() != c0) fail("rel table with meta", "the kernel without meta was used");
            const Fn f1 = [&] {
                RelMultiArgs ra{};
                ra.num_streams = 1;
                ra.pos0[0] = 5000;
                launch_rel_table_multi(rr, rs, rp, ra, 5, rt, H, DREL, REXT, 1, 8.0f, 8192.0f, 0.1f, g_stream);
            };
            compare("rel table, one stream", f1, f1, {{rt, 5ULL * H * REXT * 2}}, kD10Rel);
            if (rel_nostack_launches() - c0 != static_cast<uint64_t>(ns)) fail("rel table, one stream", "launch count");
        }
    }
    set_rel_nostack_override(-1);
    {
        // the environment value: default on, INK4060_REL_NOSTACK=0 off
        const char* e = std::getenv("INK4060_REL_NOSTACK");
        const bool want = !(e && e[0]) || std::atoi(e) != 0;
        const uint64_t c0 = rel_nostack_launches();
        const Fn f = [&] { launch_rel_table_prefill(rr, rs, rp, 3000, rt, 3, H, DREL, REXT, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table, environment value", f, f, {{rt, 3ULL * H * REXT * 2}}, kD10Rel);
        if (rel_nostack_launches() - c0 != (want ? 1u : 0u)) fail("rel table, environment value", "launch count");
    }
    // fewer rel dimensions than 16
    {
        const Fn f = [&] { launch_rel_table_prefill(rr, rs, rp, 500, rt, 3, H, 12, REXT, 1, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table d_rel 12", f, f, {{rt, 3ULL * H * REXT * 2}}, kD10Rel);
    }
    // fall-back: table or projection not 16 B aligned, extent not a multiple of 8, wrong bit, master switch
    {
        const Fn f1 = [&] { launch_rel_table_prefill(rr, rs, rp, 2000, rt + 1, 2, H, DREL, REXT, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table unaligned table", f1, f1, {{rt, 2ULL * H * REXT * 2 + 16}}, kD10Rel, false);
        const Fn f2 = [&] { launch_rel_table_prefill(rr, rs, rp + 1, 2000, rt, 2, H, DREL, REXT, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table unaligned proj", f2, f2, {{rt, 2ULL * H * REXT * 2}}, kD10Rel, false);
        const Fn f3 = [&] { launch_rel_table_prefill(rr, rs, rp, 2000, rt, 2, H, DREL, 1020, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table extent 1020", f3, f3, {{rt, 2ULL * H * 1020 * 2}}, kD10Rel, false);
        const Fn f4 = [&] { launch_rel_table_prefill(rr, rs, rp, 2000, rt, 2, H, DREL, REXT, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table other bit", f4, f4, {{rt, 2ULL * H * REXT * 2}}, kD10Moe | kD10Ar | kD10Fuse | kD10PfTc, false);
        set_reference_kernels_override(1);
        compare("rel table master switch", f4, f4, {{rt, 2ULL * H * REXT * 2}}, kD10Rel, false);
        set_reference_kernels_override(-1);
        const Fn f5 = [&] { launch_rel_table_prefill(rr, rs, rp, 2000, rt, 0, H, DREL, REXT, 0, 8.0f, 8192.0f, 0.1f, g_stream, nullptr); };
        compare("rel table 0 rows", f5, f5, {{rt, 64}}, kD10Rel, false);
    }
    free_all();
}

// ---- router top-k, MoE plan, MoE combine ----
void test_moe_small() {
    const int E = 128, KTOP = 8, C = 2304;
    for (int rows : {1, 7, 16, 40, 300}) {
        std::vector<float> h(static_cast<size_t>(rows) * E);
        std::uniform_real_distribution<float> d(0.0f, 1.0f);
        for (auto& v : h) v = d(g_rng);
        for (int i = 0; i < 12 && i * 9 + 3 < rows * E; ++i) h[i * 9 + 3] = h[1];   // equal values: the smaller id wins
        if (rows >= 7) {
            for (int e = 0; e < E; ++e) h[2 * E + e] = 0.25f;                        // a row of equal values
            h[3 * E + 5] = std::numeric_limits<float>::quiet_NaN();                  // NaN is never picked
            h[3 * E + 77] = std::numeric_limits<float>::quiet_NaN();
            h[4 * E + 9] = -std::numeric_limits<float>::infinity();
            h[5 * E + 100] = std::numeric_limits<float>::infinity();
        }
        float* sc = upload(h);
        float* bias = rand_f(E, 0.01f);
        int32_t* pick = dalloc<int32_t>(static_cast<size_t>(rows) * 32);
        float* wts = dalloc<float>(static_cast<size_t>(rows) * 32);
        for (int K : {KTOP, 1, 32}) {
            for (int with_bias = 0; with_bias < 2; ++with_bias) {
                const Fn tk = [&] { launch_moe_topk(sc, with_bias ? bias : nullptr, pick, wts, rows, E, K, with_bias ? 1.0f : 2.5f, g_stream); };
                compare("router top-k", tk, tk, {{pick, static_cast<size_t>(rows) * K * 4}, {wts, static_cast<size_t>(rows) * K * 4}}, kD10Moe);
            }
        }
        // E = 100 (not a multiple of 32) and E = 31
        for (int e2 : {100, 31}) {
            const Fn tk = [&] { launch_moe_topk(sc, bias, pick, wts, rows, e2, 4, 1.0f, g_stream); };
            compare("router top-k E", tk, tk, {{pick, static_cast<size_t>(rows) * 4 * 4}, {wts, static_cast<size_t>(rows) * 4 * 4}}, kD10Moe);
        }
        set_d10_override(0);
        launch_moe_topk(sc, bias, pick, wts, rows, E, KTOP, 1.0f, g_stream);
        CUDA_CHECK(cudaStreamSynchronize(g_stream));
        const size_t max_items = static_cast<size_t>(rows) * KTOP + E + 64;
        int32_t* items = dalloc<int32_t>(3 * max_items);
        int32_t* members = dalloc<int32_t>(static_cast<size_t>(rows) * KTOP);
        int32_t* icnt = dalloc<int32_t>(1);
        for (int tile : {16, 64, 5}) {
            const Fn pl = [&] { launch_moe_plan(pick, items, members, icnt, rows, KTOP, E, tile, g_stream); };
            compare("MoE plan", pl, pl, {{items, 3 * max_items * 4}, {members, static_cast<size_t>(rows) * KTOP * 4}, {icnt, 4}}, kD10Moe);
        }
        if (rows <= 40) {
            __nv_bfloat16* w2 = rand_bf(static_cast<size_t>(rows) * KTOP * C);
            __nv_bfloat16* mo = dalloc<__nv_bfloat16>(static_cast<size_t>(rows) * C);
            const Fn cb = [&] { launch_moe_combine_batch(w2, pick, wts, mo, rows, KTOP, C, g_stream); };
            compare("MoE combine", cb, cb, {{mo, static_cast<size_t>(rows) * C * 2}}, kD10Moe);
            // unsorted picks with repeats and empty slots (-1), and N that is not a multiple of 256
            std::vector<int32_t> hp(static_cast<size_t>(rows) * 12);
            std::uniform_int_distribution<int> de(-1, 20);
            for (auto& v : hp) v = de(g_rng);
            int32_t* pick2 = upload(hp);
            float* wts2 = rand_f(static_cast<size_t>(rows) * 12);
            __nv_bfloat16* w3 = rand_bf(static_cast<size_t>(rows) * 12 * 1000);
            const Fn cb2 = [&] { launch_moe_combine_batch(w3, pick2, wts2, mo, rows, 12, 1000, g_stream); };
            compare("MoE combine 12 slots", cb2, cb2, {{mo, static_cast<size_t>(rows) * 1000 * 2}}, kD10Moe);
        }
        free_all();
    }
    // fall-back: more experts than one warp holds, K above 32, more experts than the plan arrays, 0 rows, other bit
    {
        const int rows = 5, E2 = 200;
        float* sc = rand_f(static_cast<size_t>(rows) * 320);
        int32_t* pick = dalloc<int32_t>(static_cast<size_t>(rows) * 40);
        float* wts = dalloc<float>(static_cast<size_t>(rows) * 40);
        const Fn t1 = [&] { launch_moe_topk(sc, nullptr, pick, wts, rows, E2, 8, 1.0f, g_stream); };
        compare("router top-k E 200", t1, t1, {{pick, rows * 8 * 4ULL}, {wts, rows * 8 * 4ULL}}, kD10Moe, false);
        const Fn t2 = [&] { launch_moe_topk(sc, nullptr, pick, wts, rows, 128, 8, 1.0f, g_stream); };
        compare("router top-k other bit", t2, t2, {{pick, rows * 8 * 4ULL}, {wts, rows * 8 * 4ULL}}, kD10Rel | kD10Ar | kD10Fuse | kD10PfTc, false);
        const Fn t3 = [&] { launch_moe_topk(sc, nullptr, pick, wts, 0, 128, 8, 1.0f, g_stream); };
        compare("router top-k 0 rows", t3, t3, {{pick, 64}}, kD10Moe, false);
        set_d10_override(0);
        t2();
        int32_t* items = dalloc<int32_t>(3 * 400);
        int32_t* members = dalloc<int32_t>(rows * 8);
        int32_t* icnt = dalloc<int32_t>(1);
        const Fn p2 = [&] { launch_moe_plan(pick, items, members, icnt, rows, 8, 128, 16, g_stream); };
        compare("MoE plan other bit", p2, p2, {{items, 3 * 400 * 4ULL}, {members, rows * 8 * 4ULL}, {icnt, 4}}, kD10Rel, false);
        const Fn p3 = [&] { launch_moe_plan(pick, items, members, icnt, 0, 8, 128, 16, g_stream); };
        compare("MoE plan 0 rows", p3, p3, {{icnt, 4}}, kD10Moe, false);
        __nv_bfloat16* w2 = rand_bf(static_cast<size_t>(rows) * 8 * 512);
        __nv_bfloat16* mo = dalloc<__nv_bfloat16>(static_cast<size_t>(rows) * 512);
        const Fn c2 = [&] { launch_moe_combine_batch(w2, pick, wts, mo, rows, 8, 512, g_stream); };
        compare("MoE combine other bit", c2, c2, {{mo, rows * 512 * 2ULL}}, kD10Rel, false);
        set_reference_kernels_override(1);
        compare("MoE combine master switch", c2, c2, {{mo, rows * 512 * 2ULL}}, kD10Moe, false);
        compare("router top-k master switch", t2, t2, {{pick, rows * 8 * 4ULL}, {wts, rows * 8 * 4ULL}}, kD10Moe, false);
        compare("MoE plan master switch", p2, p2, {{items, 3 * 400 * 4ULL}, {members, rows * 8 * 4ULL}, {icnt, 4}}, kD10Moe, false);
        set_reference_kernels_override(-1);
        free_all();
    }
}

struct Chain {
    int C, R, H = 24, KVH = 8, E = 128, KTOP = 8, RANK = 64;
    size_t RC;
    __nv_bfloat16* blocks[4];
    __nv_bfloat16* partial_bf;
    float* resid;
    float* query;
    __nv_bfloat16* norm_w[3];
    float* ar_out;
    float* h_src;
    __nv_bfloat16* u[3];
    __nv_bfloat16 *sink_w, *sink, *dyn_w, *vdyn_w, *gate_w;
    float *k_dyn, *v_dyn, *scores, *tbias, *wts;
    int32_t* pick;
    __nv_bfloat16 *bank0, *bank1;
    float* qm;
    __nv_bfloat16 *down[3], *forget[3], *gain[3], *zeta[3], *concat[3];
    float *msg[3], *gated[3];
    AttnResBlocks arb{};

    Chain(int C_, int R_) : C(C_), R(R_), RC(static_cast<size_t>(R_) * C_) {
        for (auto& b : blocks) b = rand_bf(RC);
        partial_bf = rand_bf(RC);
        resid = rand_f(RC);
        query = rand_f(3ULL * C, 0.5f);
        for (auto& w : norm_w) w = rand_bf(C);
        ar_out = dalloc<float>(3 * RC);
        h_src = rand_f(3 * RC);
        for (auto& x : u) x = dalloc<__nv_bfloat16>(RC);
        sink_w = rand_bf(static_cast<size_t>(H) * C, 0.05f);
        sink = dalloc<__nv_bfloat16>(static_cast<size_t>(R) * H);
        dyn_w = rand_bf(static_cast<size_t>(KVH) * 4 * C, 0.05f);
        vdyn_w = rand_bf(static_cast<size_t>(KVH) * 4 * C, 0.05f);
        gate_w = rand_bf(static_cast<size_t>(E) * C, 0.05f);
        k_dyn = dalloc<float>(static_cast<size_t>(R) * KVH * 4);
        v_dyn = dalloc<float>(static_cast<size_t>(R) * KVH * 4);
        scores = dalloc<float>(static_cast<size_t>(R) * E);
        tbias = rand_f(E, 0.01f);
        pick = dalloc<int32_t>(static_cast<size_t>(R) * KTOP);
        wts = dalloc<float>(static_cast<size_t>(R) * KTOP);
        bank0 = rand_bf(RC);
        bank1 = rand_bf(RC);
        qm = rand_f(3ULL * C, 0.5f);
        for (int r = 0; r < 3; ++r) {
            down[r] = rand_bf(static_cast<size_t>(RANK) * 2 * C, 0.02f);
            forget[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
            gain[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
            zeta[r] = dalloc<__nv_bfloat16>(static_cast<size_t>(R) * RANK);
            concat[r] = dalloc<__nv_bfloat16>(2 * RC);
            msg[r] = dalloc<float>(RC);
            gated[r] = dalloc<float>(RC);
        }
        for (int b = 0; b < 4; ++b) arb.ptr[b] = blocks[b];
    }
    // kind 0: sink rowdot; 1: sink + k dyn + v dyn (3 roles); 2: router + top-k; 3: no rowdot
    void tail_ref(int kind, int roles) const {
        if (kind == 0 || kind == 1) launch_rowdot_bf16(u[0], sink_w, sink, nullptr, R, H, C, 0, g_stream);
        if (kind == 1 && roles == 3) {
            launch_rowdot_bf16(u[1], dyn_w, nullptr, k_dyn, R, KVH * 4, C, 2, g_stream);
            launch_rowdot_bf16(u[2], vdyn_w, nullptr, v_dyn, R, KVH * 4, C, 2, g_stream);
        }
        if (kind == 2) {
            launch_rowdot_bf16(u[0], gate_w, nullptr, scores, R, E, C, 1, g_stream);
            launch_moe_topk(scores, tbias, pick, wts, R, E, KTOP, 1.5f, g_stream);
        }
    }
    void tail_args(HeadTailArgs& t, int kind, int roles) const {
        for (int q = 0; q < 3; ++q) {
            t.norm_w[q] = norm_w[q];
            t.u[q] = u[q];
        }
        if (kind == 0 || kind == 1) {
            t.n_dot = 1;
            t.dot_w[0] = sink_w; t.dot_out_bf16[0] = sink; t.dot_j[0] = H; t.dot_act[0] = 0; t.dot_role[0] = 0;
        }
        if (kind == 1 && roles == 3) {
            t.n_dot = 3;
            t.dot_w[1] = dyn_w; t.dot_out_fp32[1] = k_dyn; t.dot_j[1] = KVH * 4; t.dot_act[1] = 2; t.dot_role[1] = 1;
            t.dot_w[2] = vdyn_w; t.dot_out_fp32[2] = v_dyn; t.dot_j[2] = KVH * 4; t.dot_act[2] = 2; t.dot_role[2] = 2;
        }
        if (kind == 2) {
            t.n_dot = 1;
            t.dot_w[0] = gate_w; t.dot_out_fp32[0] = scores; t.dot_j[0] = E; t.dot_act[0] = 1; t.dot_role[0] = 0;
            t.topk_bias = tbias; t.pick = pick; t.wts = wts; t.top_k = KTOP; t.route_scale = 1.5f;
        }
    }
    std::vector<Out> tail_outs(int kind, int roles) const {
        std::vector<Out> outs;
        for (int q = 0; q < roles; ++q) outs.push_back({u[q], RC * 2});
        if (kind == 0 || kind == 1) outs.push_back({sink, static_cast<size_t>(R) * H * 2});
        if (kind == 1 && roles == 3) {
            outs.push_back({k_dyn, static_cast<size_t>(R) * KVH * 16});
            outs.push_back({v_dyn, static_cast<size_t>(R) * KVH * 16});
        }
        if (kind == 2) {
            outs.push_back({scores, static_cast<size_t>(R) * E * 4});
            outs.push_back({pick, static_cast<size_t>(R) * KTOP * 4});
            outs.push_back({wts, static_cast<size_t>(R) * KTOP * 4});
        }
        return outs;
    }
};

// ---- AttnRes kernels with fixed source / query counts ----
void test_attn_res() {
    for (int C : {2304, 1000}) {
        for (int R : {1, 5, 16, 37}) {
            Chain ch(C, R);
            for (int nb = 0; nb <= 4; ++nb) {
                for (int nq : {1, 3}) {
                    for (int pbf = 0; pbf < 2; ++pbf) {
                        const void* part = pbf ? static_cast<const void*>(ch.partial_bf) : static_cast<const void*>(ch.resid);
                        const Fn f = [&] { launch_attn_res_ar(ch.arb, nb, part, pbf, ch.query, ch.ar_out, nq, R, C, kEps, g_stream); };
                        compare("AttnRes", f, f, {{ch.ar_out, 3 * ch.RC * 4}}, kD10Ar);
                    }
                }
            }
            // fall-back: no query, 2 queries, other bit, master switch
            const Fn f0 = [&] { launch_attn_res_ar(ch.arb, 0, ch.partial_bf, 1, nullptr, ch.ar_out, 1, R, C, kEps, g_stream); };
            compare("AttnRes no query", f0, f0, {{ch.ar_out, 3 * ch.RC * 4}}, kD10Ar, false);
            const Fn f2 = [&] { launch_attn_res_ar(ch.arb, 2, ch.partial_bf, 1, ch.query, ch.ar_out, 2, R, C, kEps, g_stream); };
            compare("AttnRes 2 queries", f2, f2, {{ch.ar_out, 3 * ch.RC * 4}}, kD10Ar, false);
            const Fn f3 = [&] { launch_attn_res_ar(ch.arb, 2, ch.partial_bf, 1, ch.query, ch.ar_out, 1, R, C, kEps, g_stream); };
            compare("AttnRes other bit", f3, f3, {{ch.ar_out, 3 * ch.RC * 4}}, kD10Rel | kD10Moe | kD10Fuse | kD10PfTc, false);
            set_reference_kernels_override(1);
            compare("AttnRes master switch", f3, f3, {{ch.ar_out, 3 * ch.RC * 4}}, kD10Ar, false);
            set_reference_kernels_override(-1);
            free_all();
        }
    }
}

// ---- AttnRes + RMSNorm + rowdots (+ top-k) in one launch ----
void test_ar_norm() {
    for (int C : {2304, 1000}) {
        for (int R : {1, 5, 16}) {
            Chain ch(C, R);
            for (int kind = 0; kind < 4; ++kind) {
                for (int nb = 0; nb <= 4; ++nb) {
                    for (int store_ar = 0; store_ar < 2; ++store_ar) {
                        const int nq = (kind == 1) ? 3 : 1;
                        const int pbf = (kind == 2) ? 0 : 1;
                        const void* part = pbf ? static_cast<const void*>(ch.partial_bf) : static_cast<const void*>(ch.resid);
                        const Fn ref = [&] {
                            launch_attn_res_ar(ch.arb, nb, part, pbf, ch.query, ch.ar_out, nq, R, C, kEps, g_stream);
                            for (int q = 0; q < nq; ++q) {
                                launch_rms_norm_bf16(nullptr, ch.ar_out + q * ch.RC, ch.norm_w[q], ch.u[q], R, C, kEps, g_stream);
                            }
                            ch.tail_ref(kind, nq);
                        };
                        bool ok = true;
                        const Fn fast = [&] {
                            ArNormArgs a{};
                            ch.tail_args(a.t, kind, nq);
                            a.ar_out = store_ar ? ch.ar_out : nullptr;
                            ok = launch_ar_norm(ch.arb, nb, part, pbf, ch.query, a, nq, R, C, kEps, g_stream);
                        };
                        std::vector<Out> outs = ch.tail_outs(kind, nq);
                        if (store_ar) outs.push_back({ch.ar_out, static_cast<size_t>(nq) * ch.RC * 4});
                        compare("AttnRes + norm", ref, fast, outs, kD10Fuse | kD10Moe);
                        if (!ok) fail("AttnRes + norm", "launch_ar_norm returned false");
                    }
                }
            }
            // visit 0: no query, the partial rows are the AttnRes output
            {
                const Fn ref = [&] {
                    launch_attn_res_ar(ch.arb, 0, ch.partial_bf, 1, nullptr, ch.ar_out, 1, R, C, kEps, g_stream);
                    launch_rms_norm_bf16(nullptr, ch.ar_out, ch.norm_w[0], ch.u[0], R, C, kEps, g_stream);
                    ch.tail_ref(0, 1);
                };
                for (int pbf = 0; pbf < 2; ++pbf) {
                    const void* part = pbf ? static_cast<const void*>(ch.partial_bf) : static_cast<const void*>(ch.resid);
                    const Fn ref2 = [&] {
                        launch_attn_res_ar(ch.arb, 0, part, pbf, nullptr, ch.ar_out, 1, R, C, kEps, g_stream);
                        launch_rms_norm_bf16(nullptr, ch.ar_out, ch.norm_w[0], ch.u[0], R, C, kEps, g_stream);
                        ch.tail_ref(0, 1);
                    };
                    const Fn fast = [&] {
                        ArNormArgs a{};
                        ch.tail_args(a.t, 0, 1);
                        a.ar_out = ch.ar_out;
                        if (!launch_ar_norm(ch.arb, 0, part, pbf, nullptr, a, 1, R, C, kEps, g_stream)) fail("visit 0", "returned false");
                    };
                    std::vector<Out> outs = ch.tail_outs(0, 1);
                    outs.push_back({ch.ar_out, ch.RC * 4});
                    compare("AttnRes + norm, no query", pbf ? ref : ref2, fast, outs, kD10Fuse);
                }
            }
            // every unsupported request returns false and launches nothing
            {
                ArNormArgs a{};
                ch.tail_args(a.t, 0, 1);
                set_d10_override(kD10Fuse);
                const uint64_t n0 = launches_total();
                bool any = false;
                any |= launch_ar_norm(ch.arb, 5, ch.partial_bf, 1, ch.query, a, 1, R, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, -1, ch.partial_bf, 1, ch.query, a, 1, R, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 2, R, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, 0, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, R, 2308, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, R, 1004, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, nullptr, a, 1, R, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 0, ch.partial_bf, 1, nullptr, a, 3, R, C, kEps, g_stream);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, 17, C, kEps, g_stream);   // rowdot above 16 rows
                ArNormArgs b = a;
                b.t.n_dot = 4;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b = a;
                b.t.norm_w[0] = nullptr;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b = a;
                b.t.u[0] = ch.u[0] + 1;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b = a;
                b.t.dot_role[0] = 1;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b = a;
                b.t.dot_j[0] = 0;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b = a;
                b.t.pick = ch.pick;   // top-k without weights buffer
                b.t.top_k = 8;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b.t.wts = ch.wts;
                b.t.top_k = 33;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                b.t.top_k = 8;
                b.t.dot_j[0] = 129;
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, b, 1, R, C, kEps, g_stream);
                set_d10_override(kD10Rel | kD10Moe | kD10Ar | kD10PfTc);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, R, C, kEps, g_stream);
                set_d10_override(kD10Fuse);
                set_reference_kernels_override(1);
                any |= launch_ar_norm(ch.arb, 2, ch.partial_bf, 1, ch.query, a, 1, R, C, kEps, g_stream);
                set_reference_kernels_override(-1);
                set_d10_override(0);
                ++g_cases;
                if (any || launches_total() != n0) fail("AttnRes + norm", "an unsupported request was launched");
            }
            free_all();
        }
    }
}

// ---- loop controllers of 1..3 roles ----
void test_ctrl() {
    for (int C : {2304, 1000}) {
        for (int R : {2, 3, 4, 5, 8, 9, 13, 16}) {
            Chain ch(C, R);
            // The scratch of all roles gets a fill value before each run: a store that a kernel does not make shows.
            const Fn reset = [&] {
                CUDA_CHECK(cudaMemcpy(ch.ar_out, ch.h_src, 3 * ch.RC * 4, cudaMemcpyDeviceToDevice));
                for (int r = 0; r < 3; ++r) {
                    CUDA_CHECK(cudaMemset(ch.msg[r], 0x5a, ch.RC * 4));
                    CUDA_CHECK(cudaMemset(ch.concat[r], 0x5a, 2 * ch.RC * 2));
                    CUDA_CHECK(cudaMemset(ch.zeta[r], 0x5a, static_cast<size_t>(R) * ch.RANK * 2));
                    CUDA_CHECK(cudaMemset(ch.gated[r], 0x5a, ch.RC * 4));
                }
            };
            // variant 0: 3 roles, one h; 1: 3 roles, 3 h, sink + dyn rowdots; 2: 1 role in place, router + top-k;
            // 3: 2 roles, no rowdot; 4: 1 role in place without tail (the caller makes the RMSNorm)
            for (int variant = 0; variant < 5; ++variant) {
                const int roles = (variant < 2) ? 3 : (variant == 3 ? 2 : 1);
                const int kind = (variant == 3 || variant == 4) ? 3 : variant;
                const bool in_place = roles == 1;
                const bool with_tail = variant != 4;
                float* h_in[3];
                for (int r = 0; r < 3; ++r) h_in[r] = (variant == 1) ? ch.ar_out + r * ch.RC : ch.ar_out;
                const Fn ref = [&] {
                    for (int r = 0; r < roles; ++r) {
                        float* outp = in_place ? ch.ar_out : ch.gated[0];
                        launch_loop_messages_role(ch.bank0, ch.bank1, ch.qm + static_cast<size_t>(r) * C, ch.msg[0], R, C, kEps, g_stream);
                        launch_loop_gate(h_in[r], ch.msg[0], ch.down[r], ch.forget[r], ch.gain[r], ch.zeta[0], outp, R, C, ch.RANK, kEps,
                                         g_stream, ch.concat[0]);
                        if (with_tail) launch_rms_norm_bf16(nullptr, outp, ch.norm_w[r], ch.u[r], R, C, kEps, g_stream);
                    }
                    if (with_tail) ch.tail_ref(kind, roles);
                };
                bool ok = true;
                const Fn fast = [&] {
                    CtrlMultiArgs a{};
                    for (int r = 0; r < roles; ++r) {
                        a.h[r] = h_in[r];
                        a.query[r] = ch.qm + static_cast<size_t>(r) * C;
                        a.msg[r] = ch.msg[r];
                        a.concat[r] = ch.concat[r];
                        a.down[r] = ch.down[r];
                        a.forget[r] = ch.forget[r];
                        a.gain[r] = ch.gain[r];
                        a.zeta[r] = ch.zeta[r];
                        a.gated[r] = in_place ? ch.ar_out : ch.gated[r];
                    }
                    if (with_tail) ch.tail_args(a.t, kind, roles);
                    ok = launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, roles, R, C, ch.RANK, kEps, g_stream);
                };
                std::vector<Out> outs;
                if (with_tail) outs = ch.tail_outs(kind, roles);
                if (in_place) outs.push_back({ch.ar_out, ch.RC * 4});
                compare("controller", ref, fast, outs, kD10Fuse | kD10Moe, true, reset);
                if (!ok) fail("controller", "launch_loop_ctrl_multi returned false");
            }
            // rank 32
            {
                const Fn ref = [&] {
                    launch_loop_messages_role(ch.bank0, ch.bank1, ch.qm, ch.msg[0], R, C, kEps, g_stream);
                    launch_loop_gate(ch.ar_out, ch.msg[0], ch.down[0], ch.forget[0], ch.gain[0], ch.zeta[0], ch.gated[0], R, C, 32, kEps,
                                     g_stream, ch.concat[0]);
                };
                const Fn fast = [&] {
                    CtrlMultiArgs a{};
                    a.h[0] = ch.ar_out; a.query[0] = ch.qm; a.msg[0] = ch.msg[1]; a.concat[0] = ch.concat[1];
                    a.down[0] = ch.down[0]; a.forget[0] = ch.forget[0]; a.gain[0] = ch.gain[0]; a.zeta[0] = ch.zeta[1];
                    a.gated[0] = ch.gated[0];
                    if (!launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 1, R, C, 32, kEps, g_stream)) fail("controller rank 32", "returned false");
                };
                compare("controller rank 32", ref, fast, {{ch.gated[0], ch.RC * 4}}, kD10Fuse, true, reset);
            }
            // every unsupported request returns false and launches nothing
            {
                CtrlMultiArgs a{};
                for (int r = 0; r < 3; ++r) {
                    a.h[r] = ch.ar_out; a.query[r] = ch.qm; a.msg[r] = ch.msg[r]; a.concat[r] = ch.concat[r];
                    a.down[r] = ch.down[r]; a.forget[r] = ch.forget[r]; a.gain[r] = ch.gain[r]; a.zeta[r] = ch.zeta[r];
                    a.gated[r] = ch.gated[r];
                }
                set_d10_override(kD10Fuse);
                const uint64_t n0 = launches_total();
                bool any = false;
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 0, R, C, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 4, R, C, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 1, C, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 17, C, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, 2312, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, 1004, ch.RANK, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, C, 60, kEps, g_stream);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, C, 72, kEps, g_stream);
                CtrlMultiArgs b = a;
                ch.tail_args(b.t, 0, 3);
                b.t.dot_role[0] = 3;
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, b, 3, R, C, ch.RANK, kEps, g_stream);
                set_d10_override(kD10Rel | kD10Moe | kD10Ar | kD10PfTc);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, C, ch.RANK, kEps, g_stream);
                set_d10_override(kD10Fuse);
                set_reference_kernels_override(1);
                any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, R, C, ch.RANK, kEps, g_stream);
                set_reference_kernels_override(-1);
                set_d10_override(0);
                ++g_cases;
                if (any || launches_total() != n0) fail("controller", "an unsupported request was launched");
            }
            free_all();
        }
    }
}

// ---- prefill loop gate (rows above 16): staged gate down GEMM and staged gate up ----
void test_prefill_gate() {
    const int C = 2304;
    for (int R : {17, 40, 64, 100, 200}) {
        Chain ch(C, R);
        const Fn reset = [&] { CUDA_CHECK(cudaMemcpy(ch.ar_out, ch.h_src, 3 * ch.RC * 4, cudaMemcpyDeviceToDevice)); };
        for (int rank : {64, 32}) {
            for (int in_place = 0; in_place < 2; ++in_place) {
                float* outp = in_place ? ch.ar_out : ch.gated[0];
                const Fn f = [&] {
                    launch_loop_gate(ch.ar_out, ch.resid, ch.down[0], ch.forget[0], ch.gain[0], ch.zeta[0], outp, R, C, rank, kEps,
                                     g_stream, ch.concat[0]);
                };
                compare("prefill loop gate", f, f, {{outp, ch.RC * 4}, {ch.zeta[0], static_cast<size_t>(R) * ch.RANK * 2}}, kD10PfTc, true, reset);
                if (g_fast_delta[4] != 2) fail("prefill loop gate", "gate down and gate up must both use the staged kernel");
            }
        }
        // fall-back: other bit, master switch
        const Fn f = [&] {
            launch_loop_gate(ch.ar_out, ch.resid, ch.down[0], ch.forget[0], ch.gain[0], ch.zeta[0], ch.gated[0], R, C, 64, kEps, g_stream,
                             ch.concat[0]);
        };
        compare("prefill loop gate other bit", f, f, {{ch.gated[0], ch.RC * 4}}, kD10Rel | kD10Moe | kD10Ar | kD10Fuse, false, reset);
        set_reference_kernels_override(1);
        compare("prefill loop gate master switch", f, f, {{ch.gated[0], ch.RC * 4}}, kD10PfTc, false, reset);
        set_reference_kernels_override(-1);
        free_all();
    }
    // shapes that only one of the two staged kernels takes: C not a multiple of 64 (gate up falls back), rank 48
    // (gate up falls back: not a multiple of 32)
    {
        const int R = 40, C2 = 2288;
        Chain ch(C2, R);
        const Fn reset = [&] { CUDA_CHECK(cudaMemcpy(ch.ar_out, ch.h_src, 3 * ch.RC * 4, cudaMemcpyDeviceToDevice)); };
        const Fn f = [&] {
            launch_loop_gate(ch.ar_out, ch.resid, ch.down[0], ch.forget[0], ch.gain[0], ch.zeta[0], ch.gated[0], R, C2, 64, kEps, g_stream,
                             ch.concat[0]);
        };
        compare("prefill loop gate C 2288", f, f, {{ch.gated[0], ch.RC * 4}}, kD10PfTc, true, reset);
        const Fn f2 = [&] {
            launch_loop_gate(ch.ar_out, ch.resid, ch.down[0], ch.forget[0], ch.gain[0], ch.zeta[0], ch.gated[0], R, C2, 48, kEps, g_stream,
                             ch.concat[0]);
        };
        compare("prefill loop gate rank 48", f2, f2, {{ch.gated[0], ch.RC * 4}}, kD10PfTc, true, reset);
        free_all();
    }
}

// ---- perf/node-p7a: fused prefill loop controller (launch_loop_ctrl_prefill) against the reference launches of a
// role: launch_loop_messages_role + launch_loop_gate (rows above 16) + launch_rms_norm_bf16 ----
void test_ctrl_prefill() {
    const int C = 2304, RANK = 64;
    const int full = (1 << kD10NumBits) - 1;
    // last tile with 1, 1, 15, 16 and 4 valid rows
    for (int R : {17, 33, 47, 48, 100}) {
        for (int stress = 0; stress < 2; ++stress) {
            const size_t RC = static_cast<size_t>(R) * C;
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<__nv_bfloat16> b0(RC), b1(RC);
            std::vector<float> hh[3];
            for (auto& v : b0) v = __float2bfloat16(nd(g_rng));
            for (auto& v : b1) v = __float2bfloat16(nd(g_rng));
            for (auto& h : hh) {
                h.resize(RC);
                for (auto& v : h) v = nd(g_rng);
            }
            if (stress) {
                // rows with a zero bank, two zero banks, equal banks, zero / huge / tiny / denormal h, negative zeros
                for (int row = 0; row < R; ++row) {
                    const int kind = row % 11;
                    for (int i = 0; i < C; ++i) {
                        const size_t o = static_cast<size_t>(row) * C + i;
                        if (kind == 1 || kind == 2) b0[o] = __float2bfloat16(0.0f);
                        if (kind == 2) b1[o] = __float2bfloat16(0.0f);
                        if (kind == 3) b1[o] = b0[o];
                        if (kind == 4) hh[0][o] = hh[1][o] = hh[2][o] = 0.0f;
                        if (kind == 5) { hh[0][o] *= 1e-20f; hh[1][o] *= 1e20f; hh[2][o] *= 1e-30f; }
                        if (kind == 6) b0[o] = __float2bfloat16(__bfloat162float(b0[o]) * 1e4f);
                        if (kind == 7) b1[o] = __float2bfloat16(__bfloat162float(b1[o]) * 1e-18f);
                        if (kind == 8 && i % 7 == 0) hh[0][o] = hh[1][o] = -0.0f;
                        if (kind == 9) { hh[0][o] = 1e-42f; hh[1][o] = -1e-41f; }
                    }
                }
            }
            __nv_bfloat16* bank0 = upload(b0);
            __nv_bfloat16* bank1 = upload(b1);
            float* h[3];
            const float* q[3];
            const __nv_bfloat16 *down[3], *forget[3], *gain[3], *normw[3];
            __nv_bfloat16* u[3];
            for (int r = 0; r < 3; ++r) {
                h[r] = upload(hh[r]);
                q[r] = rand_f(C, stress ? 3.0f : 0.05f);
                down[r] = rand_bf(static_cast<size_t>(RANK) * 2 * C, stress ? 0.2f : 0.02f);
                forget[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.05f);
                gain[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.05f);
                normw[r] = rand_bf(C, 1.0f);
                u[r] = dalloc<__nv_bfloat16>(RC);
            }
            float* h_work = dalloc<float>(RC);        // input and output of the in-place case
            float* msg = dalloc<float>(RC);
            __nv_bfloat16* concat = dalloc<__nv_bfloat16>(2 * RC);
            __nv_bfloat16* zeta = dalloc<__nv_bfloat16>(static_cast<size_t>(R) * RANK);
            float* gated = dalloc<float>(RC);
            __nv_bfloat16* zeta_tmp = dalloc<__nv_bfloat16>(static_cast<size_t>(R) * RANK);
            float* gated_tmp = dalloc<float>(RC);

            // one case: reference launches (d10 mask ref_mask) against the fused launch; outs are compared bit for bit
            const auto run_case = [&](const char* name, const Fn& ref, const std::function<bool()>& fused, const std::vector<Out>& outs,
                                      int ref_mask) {
                ++g_cases;
                for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0x5a, o.bytes));
                CUDA_CHECK(cudaMemcpy(h_work, h[1], RC * 4, cudaMemcpyDeviceToDevice));
                set_d10_override(ref_mask);
                const uint64_t n0 = ctrl_pf_launches();
                ref();
                const auto a = grab_all(outs);
                const uint64_t n1 = ctrl_pf_launches();
                for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0x5a, o.bytes));
                CUDA_CHECK(cudaMemcpy(h_work, h[1], RC * 4, cudaMemcpyDeviceToDevice));
                set_ctrl_pf_override(1);
                const bool ok = fused();
                const auto b = grab_all(outs);
                const uint64_t n2 = ctrl_pf_launches();
                set_ctrl_pf_override(-1);
                set_d10_override(0);
                if (n1 != n0) fail(name, "the reference run used the fused kernel");
                if (!ok || n2 != n1 + 1) fail(name, "the fused launch did not run");
                if (a != b) {
                    size_t ndiff = 0, first = 0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        if (a[i] != b[i]) {
                            if (!ndiff) first = i;
                            ++ndiff;
                        }
                    }
                    char m[128];
                    std::snprintf(m, sizeof(m), "%zu of %zu bytes differ (first at %zu), rows %d stress %d", ndiff, a.size(), first, R, stress);
                    fail(name, m);
                }
            };
            // reference chain of role r: gate input hin, gate output gout (may be hin)
            const auto ref_role = [&](int r, const float* hin, float* gout, __nv_bfloat16* z) {
                launch_loop_messages_role(bank0, bank1, q[r], msg, R, C, kEps, g_stream);
                launch_loop_gate(hin, msg, down[r], forget[r], gain[r], z, gout, R, C, RANK, kEps, g_stream, concat);
                launch_rms_norm_bf16(nullptr, gout, normw[r], u[r], R, C, kEps, g_stream);
            };
            const auto fill = [&](CtrlPfArgs& a, int slot, int r, const float* hin) {
                a.query[slot] = q[r];
                a.h[slot] = hin;
                a.down[slot] = down[r];
                a.forget[slot] = forget[r];
                a.gain[slot] = gain[r];
                a.norm_w[slot] = normw[r];
                a.u[slot] = u[r];
            };
            for (int ref_mask : {full, 0}) {
                // one role with zeta and the gate output
                run_case("prefill controller, zeta and gate output", [&] { ref_role(0, h[0], gated, zeta); },
                         [&] {
                             CtrlPfArgs a{};
                             fill(a, 0, 0, h[0]);
                             a.zeta[0] = zeta;
                             a.gated[0] = gated;
                             return launch_loop_ctrl_prefill(bank0, bank1, a, 1, R, C, RANK, kEps, g_stream);
                         },
                         {{u[0], RC * 2}, {zeta, static_cast<size_t>(R) * RANK * 2}, {gated, RC * 4}}, ref_mask);
                // one role, gate output in place
                run_case("prefill controller, in place", [&] { ref_role(1, h_work, h_work, zeta_tmp); },
                         [&] {
                             CtrlPfArgs a{};
                             fill(a, 0, 1, h_work);
                             a.gated[0] = h_work;
                             return launch_loop_ctrl_prefill(bank0, bank1, a, 1, R, C, RANK, kEps, g_stream);
                         },
                         {{u[1], RC * 2}, {h_work, RC * 4}}, ref_mask);
                // one role, no optional output
                run_case("prefill controller, u only", [&] { ref_role(2, h[2], gated_tmp, zeta_tmp); },
                         [&] {
                             CtrlPfArgs a{};
                             fill(a, 0, 2, h[2]);
                             return launch_loop_ctrl_prefill(bank0, bank1, a, 1, R, C, RANK, kEps, g_stream);
                         },
                         {{u[2], RC * 2}}, ref_mask);
                // two and three roles in one launch, own h and shared h
                for (int roles = 2; roles <= 3; ++roles) {
                    for (int shared = 0; shared < 2; ++shared) {
                        run_case("prefill controller, roles in one launch",
                                 [&] {
                                     for (int r = 0; r < roles; ++r) ref_role(r, shared ? h[0] : h[r], gated_tmp, zeta_tmp);
                                 },
                                 [&] {
                                     CtrlPfArgs a{};
                                     for (int r = 0; r < roles; ++r) fill(a, r, r, shared ? h[0] : h[r]);
                                     return launch_loop_ctrl_prefill(bank0, bank1, a, roles, R, C, RANK, kEps, g_stream);
                                 },
                                 {{u[0], RC * 2}, {u[1], RC * 2}, {u[2], RC * 2}}, ref_mask);
                    }
                }
            }
            // requests that the launcher must refuse (nothing launched, no count)
            if (R == 33 && !stress) {
                CtrlPfArgs ok3{};
                for (int r = 0; r < 3; ++r) fill(ok3, r, r, h[r]);
                const uint64_t n0 = ctrl_pf_launches();
                int launched = 0;
                const auto refuse = [&](const CtrlPfArgs& a, int roles, int rows, int c, int rank, const __nv_bfloat16* bk0, const __nv_bfloat16* bk1) {
                    ++g_cases;
                    if (launch_loop_ctrl_prefill(bk0, bk1, a, roles, rows, c, rank, kEps, g_stream)) ++launched;
                };
                set_ctrl_pf_override(1);
                refuse(ok3, 0, R, C, RANK, bank0, bank1);
                refuse(ok3, 4, R, C, RANK, bank0, bank1);
                refuse(ok3, 3, 16, C, RANK, bank0, bank1);
                refuse(ok3, 3, R, 2288, RANK, bank0, bank1);
                refuse(ok3, 3, R, C, 32, bank0, bank1);
                refuse(ok3, 3, R, C, RANK, nullptr, bank1);
                refuse(ok3, 3, R, C, RANK, bank0, nullptr);
                refuse(ok3, 3, R, C, RANK, bank0 + 1, bank1);
                refuse(ok3, 3, R, C, RANK, bank0, bank1 + 1);
                {
                    CtrlPfArgs a = ok3; a.query[1] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.h[2] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.down[0] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.forget[0] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.gain[1] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.norm_w[2] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.u[2] = nullptr; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.query[0] = q[0] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.h[0] = h[0] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.down[1] = down[1] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.forget[1] = forget[1] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.gain[2] = gain[2] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.norm_w[0] = normw[0] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.u[1] = u[1] + 1; refuse(a, 3, R, C, RANK, bank0, bank1);
                    a = ok3; a.gated[0] = gated + 1; refuse(a, 1, R, C, RANK, bank0, bank1);
                    a = ok3; a.zeta[0] = zeta + 1; refuse(a, 1, R, C, RANK, bank0, bank1);
                    a = ok3; a.gated[1] = gated; refuse(a, 3, R, C, RANK, bank0, bank1);    // optional output with more than one role
                    a = ok3; a.zeta[0] = zeta; refuse(a, 2, R, C, RANK, bank0, bank1);
                }
                set_ctrl_pf_override(0);
                refuse(ok3, 3, R, C, RANK, bank0, bank1);                                   // switch off
                set_ctrl_pf_override(1);
                set_reference_kernels_override(1);
                refuse(ok3, 3, R, C, RANK, bank0, bank1);                                   // master switch
                set_reference_kernels_override(-1);
                set_ctrl_pf_override(-1);
                if (launched || ctrl_pf_launches() != n0) fail("prefill controller", "an unsupported request was launched");
                // the environment value: default on, INK4060_CTRL_PF=0 off, off under the master switch
                ++g_cases;
                const char* e = std::getenv("INK4060_CTRL_PF");
                const char* m = std::getenv("INK4060_REFERENCE_KERNELS");
                const bool want = !(m && std::atoi(m) != 0) && (!(e && e[0]) || std::atoi(e) != 0);
                const bool got = launch_loop_ctrl_prefill(bank0, bank1, ok3, 3, R, C, RANK, kEps, g_stream);
                CUDA_CHECK(cudaStreamSynchronize(g_stream));
                if (got != want || ctrl_pf_launches() != n0 + (want ? 1 : 0)) fail("prefill controller", "environment value");
            }
            free_all();
        }
    }
}

// ---- switch semantics ----
void test_switch() {
    ++g_cases;
    set_reference_kernels_override(-1);
    set_d10_override(0);
    for (int b = 0; b < kD10NumBits; ++b) {
        if (d10_on(1 << b)) fail("switch", "a bit is on with mask 0");
    }
    set_d10_override((1 << kD10NumBits) - 1);
    for (int b = 0; b < kD10NumBits; ++b) {
        if (!d10_on(1 << b)) fail("switch", "a bit is off with the full mask");
    }
    set_reference_kernels_override(1);
    for (int b = 0; b < kD10NumBits; ++b) {
        if (d10_on(1 << b)) fail("switch", "a bit is on under the master switch");
    }
    set_reference_kernels_override(-1);
    if (d10_launches(-1) != 0 || d10_launches(kD10NumBits) != 0) fail("switch", "counter index out of range");
    // back to the environment value (default: all on unless INK4060_D10 or INK4060_REFERENCE_KERNELS says otherwise)
    set_d10_override(-1);
    const char* e = std::getenv("INK4060_D10");
    const char* m = std::getenv("INK4060_REFERENCE_KERNELS");
    const int want = (m && std::atoi(m) != 0) ? 0 : ((e && e[0]) ? std::atoi(e) : (1 << kD10NumBits) - 1);
    for (int b = 0; b < kD10NumBits; ++b) {
        if (d10_on(1 << b) != (((want >> b) & 1) != 0)) fail("switch", "environment value");
    }
    set_d10_override(0);
}

}  // namespace

int main() {
    CUDA_CHECK(cudaStreamCreate(&g_stream));
    test_switch();
    test_rel_table();
    test_moe_small();
    test_attn_res();
    test_ar_norm();
    test_ctrl();
    test_prefill_gate();
    test_ctrl_prefill();
    cudaStreamDestroy(g_stream);
    if (g_fail) {
        std::printf("D10 TESTS FAILED: %d failures in %d cases\n", g_fail, g_cases);
        return 1;
    }
    std::printf("ALL D10 TESTS PASSED (%d cases)\n", g_cases);
    return 0;
}
