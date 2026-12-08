// perf/node-speck: kernels of a fused verify round with 17..32 rows (4 streams x 5..8 rows).
// Requirement: each row of a launch of 17..32 rows has the output bits of the same row in a launch of 16 rows (the
// "16-row class": some launchers select other kernels above 16 rows, and the dense linears use other kernels for
// 2..8 rows). Each test runs a launcher on rows [0, 16) and on the last 16 rows (two launches of 16 rows; a row of
// the second launch has another position than in the launch under test), checks that the rows that the two
// launches share have equal bits, and compares every row of the launch of 17..32 rows inside a VerifyRows32Scope.
// Rows past the launch must stay untouched.
//
// Local verify attention with 5..8 rows per stream, the global KV write and the SWA commit of all streams are
// tested in tests/test_decfix_round.cu (row counts 1..8 per stream, all block shapes).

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
std::mt19937 g_rng(4061u);
std::vector<void*> g_allocs;
int g_fail = 0;
int g_cases = 0;

constexpr int kR = 32;          // rows of every row-indexed buffer
constexpr float kEps = 1e-6f;
constexpr int kAllBits = (1 << kSpeckNumBits) - 1;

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
template <class T> T* rand_bits(size_t n) {
    std::vector<T> h(n);
    for (auto& v : h) v = static_cast<T>(g_rng());
    auto* p = dalloc<T>(n);
    CUDA_CHECK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> T* upload(const std::vector<T>& h) {
    auto* p = dalloc<T>(h.size());
    CUDA_CHECK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

void fail(const char* name, int rows, const char* what) {
    ++g_fail;
    std::printf("FAIL %s (rows %d): %s\n", name, rows, what);
    std::fflush(stdout);
}

// A row-indexed output buffer: kR rows of row_bytes bytes.
struct Out {
    void* p;
    size_t row_bytes;
};
using Fn = std::function<void()>;
using RowFn = std::function<void(int row0, int n)>;   // launches on rows [row0, row0 + n)

void fill(const std::vector<Out>& outs) {
    for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0x5a, o.row_bytes * kR));
}
std::vector<std::vector<uint8_t>> grab(const std::vector<Out>& outs) {
    CUDA_CHECK(cudaStreamSynchronize(g_stream));
    CUDA_CHECK(cudaGetLastError());
    std::vector<std::vector<uint8_t>> all;
    for (const Out& o : outs) {
        std::vector<uint8_t> h(o.row_bytes * kR);
        CUDA_CHECK(cudaMemcpy(h.data(), o.p, h.size(), cudaMemcpyDeviceToHost));
        all.push_back(std::move(h));
    }
    return all;
}
size_t diff_rows(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t rb, int r0, int r1) {
    size_t n = 0;
    for (int r = r0; r < r1; ++r) n += std::memcmp(a.data() + r * rb, b.data() + r * rb, rb) != 0;
    return n;
}

// ref: the launcher on 16 rows (outside the scope). test: the launcher on `rows` rows inside the scope (default:
// the same launcher). reset() restores inputs that a run changes.
void class_compare(const char* name, const std::vector<Out>& outs, int rows, const RowFn& ref, const Fn& reset = nullptr,
                   const RowFn* test = nullptr) {
    ++g_cases;
    const int tail0 = rows - 16;
    std::vector<std::vector<uint8_t>> base;   // the buffers before the launch under test (an output can be an input)
    auto run = [&](const RowFn& f, int r0, int n, bool scope) {
        fill(outs);
        if (reset) reset();
        if (scope) {
            base = grab(outs);
            VerifyRows32Scope sc;
            f(r0, n);
        } else {
            f(r0, n);
        }
        return grab(outs);
    };
    const auto a = run(ref, 0, 16, false);
    const auto b = run(ref, tail0, 16, false);
    const auto t = run(test ? *test : ref, 0, rows, true);
    char msg[160];
    for (size_t i = 0; i < outs.size(); ++i) {
        const size_t rb = outs[i].row_bytes;
        if (const size_t n = diff_rows(a[i], b[i], rb, tail0, 16)) {
            std::snprintf(msg, sizeof(msg), "output %zu: %zu rows differ between the two launches of 16 rows (row position changes bits)", i, n);
            fail(name, rows, msg);
        }
        const size_t n0 = diff_rows(t[i], a[i], rb, 0, 16), n1 = diff_rows(t[i], b[i], rb, 16, rows);
        if (n0 || n1) {
            std::snprintf(msg, sizeof(msg), "output %zu: %zu rows of [0, 16) and %zu rows of [16, rows) differ from the launch of 16 rows", i, n0, n1);
            fail(name, rows, msg);
        }
        const bool touched = diff_rows(t[i], base[i], rb, rows, kR) != 0;
        const bool written = diff_rows(t[i], base[i], rb, 0, rows) != 0;
        if (touched) fail(name, rows, "a row past the launch was written");
        if (!written) fail(name, rows, "the launch wrote nothing (empty comparison)");
    }
}

// Two launch sequences on the same rows, both inside the scope: all bytes equal.
void same_compare(const char* name, const std::vector<Out>& outs, int rows, const Fn& ref, const Fn& test, const Fn& reset = nullptr) {
    ++g_cases;
    auto run = [&](const Fn& f) {
        fill(outs);
        if (reset) reset();
        {
            VerifyRows32Scope sc;
            f();
        }
        return grab(outs);
    };
    const auto a = run(ref);
    const auto b = run(test);
    for (size_t i = 0; i < outs.size(); ++i) {
        if (a[i] != b[i]) {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "output %zu: %zu rows differ", i, diff_rows(a[i], b[i], outs[i].row_bytes, 0, kR));
            fail(name, rows, msg);
        }
    }
}

uint64_t speck_total() {
    uint64_t n = 0;
    for (int b = 0; b < kSpeckNumBits; ++b) n += speck_launches(b);
    return n;
}

// ---- switch, scope and counter semantics ----
void test_switch() {
    ++g_cases;
    set_reference_kernels_override(-1);
    set_speck_override(0);
    for (int b = 0; b < kSpeckNumBits; ++b) {
        if (speck_on(1 << b)) fail("switch", 0, "a bit is on with mask 0");
    }
    set_speck_override(kAllBits);
    for (int b = 0; b < kSpeckNumBits; ++b) {
        if (!speck_on(1 << b)) fail("switch", 0, "a bit is off with the full mask");
    }
    if (verify_rows32_active()) fail("switch", 0, "active without a scope");
    {
        VerifyRows32Scope s0;
        if (!verify_rows32_active()) fail("switch", 0, "not active inside a scope");
        {
            VerifyRows32Scope s1;
            if (!verify_rows32_active()) fail("switch", 0, "not active inside a nested scope");
        }
        if (!verify_rows32_active()) fail("switch", 0, "not active after the nested scope closed");
        set_speck_override(kAllBits & ~kSpeckClass);
        if (verify_rows32_active()) fail("switch", 0, "active with the class bit off");
        set_speck_override(kAllBits);
        // the master switch turns the fast-path bits off and keeps the row class (it selects reference kernels)
        set_reference_kernels_override(1);
        if (!speck_on(kSpeckClass) || !verify_rows32_active()) fail("switch", 0, "the master switch turned the row class off");
        for (int b = 1; b < kSpeckNumBits; ++b) {
            if (speck_on(1 << b)) fail("switch", 0, "a fast-path bit is on under the master switch");
        }
        set_reference_kernels_override(-1);
    }
    if (verify_rows32_active()) fail("switch", 0, "active after the scope closed");
    if (speck_launches(-1) != 0 || speck_launches(kSpeckNumBits) != 0) fail("switch", 0, "counter index out of range");
    // back to the environment value (default: all on)
    set_speck_override(-1);
    const char* e = std::getenv("INK4060_SPECK");
    const int env = (e && e[0]) ? std::atoi(e) : kAllBits;
    const bool forced = reference_kernels_forced();
    for (int b = 0; b < kSpeckNumBits; ++b) {
        const bool want = b == 0 || (((env >> b) & 1) != 0 && !forced);  // the environment cannot turn the row class off
        if (speck_on(1 << b) != want) fail("switch", 0, "environment value");
    }
    set_speck_override(kAllBits);
}

// ---- launch_rowdot_bf16: router (J 128, sigmoid, fp32), sink (J 24, bf16), dynamic taps (J 32, bf16 round) ----
void test_rowdot() {
    const int C = 2304;
    __nv_bfloat16* x = rand_bf(static_cast<size_t>(kR) * C);
    struct Cfg { int J, act; };
    const Cfg cfgs[] = {{128, 1}, {24, 0}, {32, 2}, {130, 0}};
    for (const Cfg& c : cfgs) {
        __nv_bfloat16* W = rand_bf(static_cast<size_t>(c.J) * C, 0.05f);
        __nv_bfloat16* ob = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * c.J);
        float* of = dalloc<float>(static_cast<size_t>(kR) * c.J);
        const std::vector<Out> outs = {{ob, static_cast<size_t>(c.J) * 2}, {of, static_cast<size_t>(c.J) * 4}};
        const RowFn fn = [&](int r0, int n) {
            launch_rowdot_bf16(x + static_cast<size_t>(r0) * C, W, ob + static_cast<size_t>(r0) * c.J, of + static_cast<size_t>(r0) * c.J, n, c.J, C,
                               c.act, g_stream);
        };
        for (int rows = 17; rows <= 32; ++rows) {
            const uint64_t c0 = speck_launches(0), t0 = speck_total();
            class_compare("rowdot", outs, rows, fn);
            if (speck_launches(0) != c0 + 1 || speck_total() != t0 + 1) fail("rowdot", rows, "class launch counter");
        }
        // 16 rows inside the scope, 32 rows without the scope or with the class bit off: the launch rule of the
        // code before this node (no count)
        const uint64_t t0 = speck_total();
        fill(outs);
        fn(0, 32);
        const auto no_scope = grab(outs);
        set_speck_override(kAllBits & ~kSpeckClass);
        fill(outs);
        {
            VerifyRows32Scope sc;
            fn(0, 32);
        }
        const auto bit_off = grab(outs);
        set_speck_override(kAllBits);
        fill(outs);
        {
            VerifyRows32Scope sc;
            fn(0, 16);
        }
        CUDA_CHECK(cudaStreamSynchronize(g_stream));
        ++g_cases;
        if (speck_total() != t0) fail("rowdot", 32, "a launch outside the class rule was counted");
        if (no_scope != bit_off) fail("rowdot", 32, "the class bit off must give the launch without the scope");
        fill(outs);
        {
            VerifyRows32Scope sc;
            fn(0, 32);
        }
        const auto cls = grab(outs);
        std::printf("  rowdot J %d act %d: 32 rows, tensor-core kernel (no scope) against the 16-row class: %zu of 32 rows differ (fp32 output)\n",
                    c.J, c.act, diff_rows(no_scope[1], cls[1], outs[1].row_bytes, 0, 32));
    }
    // A CUDA graph captured inside the scope keeps the class kernels when it is replayed without the scope.
    {
        const int J = 128;
        __nv_bfloat16* W = rand_bf(static_cast<size_t>(J) * C, 0.05f);
        float* of = dalloc<float>(static_cast<size_t>(kR) * J);
        const std::vector<Out> outs = {{of, static_cast<size_t>(J) * 4}};
        fill(outs);
        {
            VerifyRows32Scope sc;
            launch_rowdot_bf16(x, W, nullptr, of, 29, J, C, 1, g_stream);
        }
        const auto direct = grab(outs);
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CUDA_CHECK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
        {
            VerifyRows32Scope sc;
            launch_rowdot_bf16(x, W, nullptr, of, 29, J, C, 1, g_stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(g_stream, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
        fill(outs);
        CUDA_CHECK(cudaGraphLaunch(ge, g_stream));
        const auto replay = grab(outs);
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(gr));
        ++g_cases;
        if (direct != replay) fail("rowdot graph", 29, "the graph replay differs from the launch inside the scope");
    }
    // C that is not a multiple of 32: every row count uses the same kernel, the class rule does not apply
    {
        const int C2 = 1000, J = 24;
        __nv_bfloat16* x2 = rand_bf(static_cast<size_t>(kR) * C2);
        __nv_bfloat16* W = rand_bf(static_cast<size_t>(J) * C2, 0.05f);
        float* of = dalloc<float>(static_cast<size_t>(kR) * J);
        const RowFn fn = [&](int r0, int n) {
            launch_rowdot_bf16(x2 + static_cast<size_t>(r0) * C2, W, nullptr, of + static_cast<size_t>(r0) * J, n, J, C2, 0, g_stream);
        };
        const uint64_t t0 = speck_total();
        class_compare("rowdot C 1000", {{of, static_cast<size_t>(J) * 4}}, 27, fn);
        if (speck_total() != t0) fail("rowdot C 1000", 27, "counted");
    }
    free_all();
}

// ---- launch_loop_gate (the reference launches of a controller) ----
void test_loop_gate() {
    const int C = 2304, RANK = 64;
    const size_t RC = static_cast<size_t>(kR) * C;
    float* h_src = rand_f(RC);
    float* h = dalloc<float>(RC);
    float* m = rand_f(RC);
    __nv_bfloat16* down = rand_bf(static_cast<size_t>(RANK) * 2 * C, 0.02f);
    __nv_bfloat16* forget = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
    __nv_bfloat16* gain = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
    __nv_bfloat16* zeta = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * RANK);
    __nv_bfloat16* concat = dalloc<__nv_bfloat16>(2 * RC);
    float* out = dalloc<float>(RC);
    const Fn reset = [&] { CUDA_CHECK(cudaMemcpy(h, h_src, RC * 4, cudaMemcpyDeviceToDevice)); };
    for (int rank : {64, 32}) {
        for (int in_place = 0; in_place < 2; ++in_place) {
            float* outp = in_place ? h : out;
            const RowFn fn = [&](int r0, int n) {
                const size_t o = static_cast<size_t>(r0) * C;
                launch_loop_gate(h + o, m + o, down, forget, gain, zeta + static_cast<size_t>(r0) * rank, outp + o, n, C, rank, kEps, g_stream,
                                 concat + 2 * o);
            };
            // zeta rows have `rank` entries in this launch: the row stride of the buffer is rank
            const std::vector<Out> outs = {{outp, static_cast<size_t>(C) * 4}, {zeta, static_cast<size_t>(rank) * 2}};
            for (int rows = 17; rows <= 32; ++rows) {
                const uint64_t c0 = speck_launches(0), t0 = speck_total();
                class_compare("loop gate", outs, rows, fn, reset);
                if (speck_launches(0) != c0 + 1 || speck_total() != t0 + 1) fail("loop gate", rows, "class launch counter");
            }
        }
    }
    // Not the class path: no scratch buffer (the code before this node has no batch kernels then), 16 and 33 rows,
    // no scope, class bit off.
    {
        ++g_cases;
        const uint64_t t0 = speck_total();
        {
            VerifyRows32Scope sc;
            reset();
            launch_loop_gate(h, m, down, forget, gain, zeta, out, 20, C, RANK, kEps, g_stream, nullptr);
            launch_loop_gate(h, m, down, forget, gain, zeta, out, 16, C, RANK, kEps, g_stream, concat);
        }
        launch_loop_gate(h, m, down, forget, gain, zeta, out, 20, C, RANK, kEps, g_stream, concat);
        set_speck_override(kAllBits & ~kSpeckClass);
        {
            VerifyRows32Scope sc;
            launch_loop_gate(h, m, down, forget, gain, zeta, out, 20, C, RANK, kEps, g_stream, concat);
        }
        set_speck_override(kAllBits);
        CUDA_CHECK(cudaStreamSynchronize(g_stream));
        CUDA_CHECK(cudaGetLastError());
        if (speck_total() != t0) fail("loop gate", 20, "a launch outside the class rule was counted");
    }
    free_all();
}

// Buffers of a pre-attention / pre-MLP chain (as tests/test_d10_chain.cu), kR rows.
struct Chain {
    int C, H = 24, KVH = 8, E = 128, KTOP = 8, RANK = 64;
    size_t RC;
    __nv_bfloat16* blocks[4];
    __nv_bfloat16* partial_bf;
    float* resid;
    float* query;
    __nv_bfloat16* norm_w[3];
    float* ar_out;   // [3, kR, C]
    float* h_src;    // [3, kR, C]
    float* h_work;   // [3, kR, C]
    __nv_bfloat16* u[3];
    __nv_bfloat16 *sink_w, *sink, *dyn_w, *vdyn_w, *gate_w;
    float *k_dyn, *v_dyn, *scores, *tbias, *wts;
    int32_t* pick;
    __nv_bfloat16 *bank0, *bank1;
    float* qm;
    __nv_bfloat16 *down[3], *forget[3], *gain[3], *zeta[3], *concat[3];
    float *msg[3], *gated[3];

    explicit Chain(int C_) : C(C_), RC(static_cast<size_t>(kR) * C_) {
        for (auto& b : blocks) b = rand_bf(RC);
        partial_bf = rand_bf(RC);
        resid = rand_f(RC);
        query = rand_f(3ULL * C, 0.5f);
        for (auto& w : norm_w) w = rand_bf(C);
        ar_out = dalloc<float>(3 * RC);
        h_src = rand_f(3 * RC);
        h_work = dalloc<float>(3 * RC);
        for (auto& x : u) x = dalloc<__nv_bfloat16>(RC);
        sink_w = rand_bf(static_cast<size_t>(H) * C, 0.05f);
        sink = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * H);
        dyn_w = rand_bf(static_cast<size_t>(KVH) * 4 * C, 0.05f);
        vdyn_w = rand_bf(static_cast<size_t>(KVH) * 4 * C, 0.05f);
        gate_w = rand_bf(static_cast<size_t>(E) * C, 0.05f);
        k_dyn = dalloc<float>(static_cast<size_t>(kR) * KVH * 4);
        v_dyn = dalloc<float>(static_cast<size_t>(kR) * KVH * 4);
        scores = dalloc<float>(static_cast<size_t>(kR) * E);
        tbias = rand_f(E, 0.01f);
        pick = dalloc<int32_t>(static_cast<size_t>(kR) * KTOP);
        wts = dalloc<float>(static_cast<size_t>(kR) * KTOP);
        bank0 = rand_bf(RC);
        bank1 = rand_bf(RC);
        qm = rand_f(3ULL * C, 0.5f);
        for (int r = 0; r < 3; ++r) {
            down[r] = rand_bf(static_cast<size_t>(RANK) * 2 * C, 0.02f);
            forget[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
            gain[r] = rand_bf(static_cast<size_t>(C) * RANK, 0.1f);
            zeta[r] = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * RANK);
            concat[r] = dalloc<__nv_bfloat16>(2 * RC);
            msg[r] = dalloc<float>(RC);
            gated[r] = dalloc<float>(RC);
        }
    }
    AttnResBlocks arb(int r0) const {
        AttnResBlocks a{};
        for (int b = 0; b < 4; ++b) a.ptr[b] = blocks[b] + static_cast<size_t>(r0) * C;
        return a;
    }
    // kind 0: sink rowdot; 1: sink + k dyn + v dyn (3 roles); 2: router + top-k; 3: no rowdot. Rows [r0, r0 + n).
    void tail_ref(int kind, int roles, int r0, int n) const {
        const size_t o = static_cast<size_t>(r0) * C, r = static_cast<size_t>(r0);
        if (kind == 0 || kind == 1) launch_rowdot_bf16(u[0] + o, sink_w, sink + r * H, nullptr, n, H, C, 0, g_stream);
        if (kind == 1 && roles == 3) {
            launch_rowdot_bf16(u[1] + o, dyn_w, nullptr, k_dyn + r * KVH * 4, n, KVH * 4, C, 2, g_stream);
            launch_rowdot_bf16(u[2] + o, vdyn_w, nullptr, v_dyn + r * KVH * 4, n, KVH * 4, C, 2, g_stream);
        }
        if (kind == 2) {
            launch_rowdot_bf16(u[0] + o, gate_w, nullptr, scores + r * E, n, E, C, 1, g_stream);
            launch_moe_topk(scores + r * E, tbias, pick + r * KTOP, wts + r * KTOP, n, E, KTOP, 1.5f, g_stream);
        }
    }
    void tail_args(HeadTailArgs& t, int kind, int roles, int r0) const {
        const size_t o = static_cast<size_t>(r0) * C, r = static_cast<size_t>(r0);
        for (int q = 0; q < 3; ++q) {
            t.norm_w[q] = norm_w[q];
            t.u[q] = u[q] + o;
        }
        if (kind == 0 || kind == 1) {
            t.n_dot = 1;
            t.dot_w[0] = sink_w; t.dot_out_bf16[0] = sink + r * H; t.dot_j[0] = H; t.dot_act[0] = 0; t.dot_role[0] = 0;
        }
        if (kind == 1 && roles == 3) {
            t.n_dot = 3;
            t.dot_w[1] = dyn_w; t.dot_out_fp32[1] = k_dyn + r * KVH * 4; t.dot_j[1] = KVH * 4; t.dot_act[1] = 2; t.dot_role[1] = 1;
            t.dot_w[2] = vdyn_w; t.dot_out_fp32[2] = v_dyn + r * KVH * 4; t.dot_j[2] = KVH * 4; t.dot_act[2] = 2; t.dot_role[2] = 2;
        }
        if (kind == 2) {
            t.n_dot = 1;
            t.dot_w[0] = gate_w; t.dot_out_fp32[0] = scores + r * E; t.dot_j[0] = E; t.dot_act[0] = 1; t.dot_role[0] = 0;
            t.topk_bias = tbias; t.pick = pick + r * KTOP; t.wts = wts + r * KTOP; t.top_k = KTOP; t.route_scale = 1.5f;
        }
    }
    std::vector<Out> tail_outs(int kind, int roles) const {
        std::vector<Out> outs;
        for (int q = 0; q < roles; ++q) outs.push_back({u[q], static_cast<size_t>(C) * 2});
        if (kind == 0 || kind == 1) outs.push_back({sink, static_cast<size_t>(H) * 2});
        if (kind == 1 && roles == 3) {
            outs.push_back({k_dyn, static_cast<size_t>(KVH) * 16});
            outs.push_back({v_dyn, static_cast<size_t>(KVH) * 16});
        }
        if (kind == 2) {
            outs.push_back({scores, static_cast<size_t>(E) * 4});
            outs.push_back({pick, static_cast<size_t>(KTOP) * 4});
            outs.push_back({wts, static_cast<size_t>(KTOP) * 4});
        }
        return outs;
    }
};

// ---- launch_ar_norm: AttnRes + RMSNorm(s) + rowdots (+ top-k) in one launch ----
void test_ar_norm() {
    const int C = 2304;
    Chain ch(C);
    set_d10_override((1 << kD10NumBits) - 1);
    for (int rows : {17, 20, 23, 28, 31, 32}) {
        for (int kind = 0; kind < 3; ++kind) {
            for (int nb : {0, 2, 4}) {
                const int nq = (kind == 1) ? 3 : 1;
                const int pbf = (kind == 2) ? 0 : 1;
                const void* part = pbf ? static_cast<const void*>(ch.partial_bf) : static_cast<const void*>(ch.resid);
                const size_t part_row = pbf ? static_cast<size_t>(C) * 2 : static_cast<size_t>(C) * 4;
                bool ok = true;
                // the fused launch on rows [r0, r0 + n), AttnRes rows not stored (their layout depends on n)
                const RowFn fused = [&](int r0, int n) {
                    ArNormArgs a{};
                    ch.tail_args(a.t, kind, nq, r0);
                    ok &= launch_ar_norm(ch.arb(r0), nb, static_cast<const uint8_t*>(part) + r0 * part_row, pbf, ch.query, a, nq, n, C, kEps, g_stream);
                };
                const uint64_t f0 = speck_launches(1), d0 = d10_launches(3);
                class_compare("AttnRes + norm", ch.tail_outs(kind, nq), rows, fused);
                if (!ok) fail("AttnRes + norm", rows, "launch_ar_norm returned false");
                if (speck_launches(1) != f0 + 1 || d10_launches(3) != d0 + 3) fail("AttnRes + norm", rows, "launch counters");
                // against the reference launches of the same rows inside the scope, with the AttnRes rows
                const Fn ref = [&] {
                    launch_attn_res_ar(ch.arb(0), nb, part, pbf, ch.query, ch.ar_out, nq, rows, C, kEps, g_stream);
                    for (int q = 0; q < nq; ++q) {
                        launch_rms_norm_bf16(nullptr, ch.ar_out + q * static_cast<size_t>(rows) * C, ch.norm_w[q], ch.u[q], rows, C, kEps, g_stream);
                    }
                    ch.tail_ref(kind, nq, 0, rows);
                };
                const Fn fast = [&] {
                    ArNormArgs a{};
                    ch.tail_args(a.t, kind, nq, 0);
                    a.ar_out = ch.ar_out;
                    ok &= launch_ar_norm(ch.arb(0), nb, part, pbf, ch.query, a, nq, rows, C, kEps, g_stream);
                };
                std::vector<Out> outs = ch.tail_outs(kind, nq);
                outs.push_back({ch.ar_out, 3 * static_cast<size_t>(C) * 4});   // [nq, rows, C] inside [3 kR C] bytes
                same_compare("AttnRes + norm against the reference launches", outs, rows, ref, fast);
                if (!ok) fail("AttnRes + norm", rows, "launch_ar_norm returned false");
            }
        }
    }
    // refusals: no scope, fuse bit off, master switch, 33 rows; without rowdots more than 16 rows were always taken
    {
        ++g_cases;
        ArNormArgs a{};
        ch.tail_args(a.t, 0, 1, 0);
        const uint64_t t0 = speck_total(), d0 = d10_launches(3);
        bool any = launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, a, 1, 17, C, kEps, g_stream);
        {
            VerifyRows32Scope sc;
            set_speck_override(kAllBits & ~kSpeckFuse);
            any |= launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, a, 1, 17, C, kEps, g_stream);
            set_speck_override(kAllBits & ~kSpeckClass);
            any |= launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, a, 1, 17, C, kEps, g_stream);
            set_speck_override(kAllBits);
            set_reference_kernels_override(1);
            any |= launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, a, 1, 17, C, kEps, g_stream);
            set_reference_kernels_override(-1);
            any |= launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, a, 1, 33, C, kEps, g_stream);
        }
        if (any || speck_total() != t0 || d10_launches(3) != d0) fail("AttnRes + norm", 17, "an unsupported request was launched");
        ArNormArgs b{};
        ch.tail_args(b.t, 3, 1, 0);   // no rowdot
        if (!launch_ar_norm(ch.arb(0), 2, ch.partial_bf, 1, ch.query, b, 1, 20, C, kEps, g_stream)) fail("AttnRes + norm", 20, "no rowdot: refused");
        CUDA_CHECK(cudaStreamSynchronize(g_stream));
        if (speck_total() != t0) fail("AttnRes + norm", 20, "a launch without rowdots was counted");
    }
    set_d10_override(-1);
    free_all();
}

// ---- launch_loop_ctrl_multi: loop controllers of 1..3 roles ----
void test_ctrl() {
    const int C = 2304;
    Chain ch(C);
    set_d10_override((1 << kD10NumBits) - 1);
    const Fn reset = [&] {
        CUDA_CHECK(cudaMemcpy(ch.h_work, ch.h_src, 3 * ch.RC * 4, cudaMemcpyDeviceToDevice));
        for (int r = 0; r < 3; ++r) {
            CUDA_CHECK(cudaMemset(ch.msg[r], 0x5a, ch.RC * 4));
            CUDA_CHECK(cudaMemset(ch.concat[r], 0x5a, 2 * ch.RC * 2));
            CUDA_CHECK(cudaMemset(ch.zeta[r], 0x5a, static_cast<size_t>(kR) * ch.RANK * 2));
        }
    };
    // variant 0: 3 roles with 3 h buffers, sink + dyn rowdots; 1: 1 role in place, router + top-k; 2: 1 role in place
    // without tail (the caller makes the RMSNorm); 3: 2 roles, sink rowdot
    for (int rows = 17; rows <= 32; ++rows) {
        for (int variant = 0; variant < 4; ++variant) {
            if (variant == 3 && (rows % 5) != 0) continue;
            const int roles = (variant == 0) ? 3 : (variant == 3 ? 2 : 1);
            const int kind = (variant == 0) ? 1 : (variant == 1 ? 2 : (variant == 3 ? 0 : 3));
            const bool in_place = roles == 1;
            const bool with_tail = variant != 2;
            bool ok = true;
            auto fused_args = [&](int r0) {
                const size_t o = static_cast<size_t>(r0) * C;
                CtrlMultiArgs a{};
                for (int r = 0; r < roles; ++r) {
                    a.h[r] = ch.h_work + r * ch.RC + o;
                    a.query[r] = ch.qm + static_cast<size_t>(r) * C;
                    a.msg[r] = ch.msg[r] + o;
                    a.concat[r] = ch.concat[r] + 2 * o;
                    a.down[r] = ch.down[r];
                    a.forget[r] = ch.forget[r];
                    a.gain[r] = ch.gain[r];
                    a.zeta[r] = ch.zeta[r] + static_cast<size_t>(r0) * ch.RANK;
                    a.gated[r] = in_place ? ch.h_work + o : ch.gated[r] + o;
                }
                if (with_tail) ch.tail_args(a.t, kind, roles, r0);
                return a;
            };
            const RowFn fused = [&](int r0, int n) {
                const CtrlMultiArgs a = fused_args(r0);
                const size_t o = static_cast<size_t>(r0) * C;
                ok &= launch_loop_ctrl_multi(ch.bank0 + o, ch.bank1 + o, a, roles, n, C, ch.RANK, kEps, g_stream);
            };
            std::vector<Out> outs;
            if (with_tail) outs = ch.tail_outs(kind, roles);
            for (int r = 0; r < roles; ++r) {
                outs.push_back({in_place ? ch.h_work : ch.gated[r], static_cast<size_t>(C) * 4});
                outs.push_back({ch.zeta[r], static_cast<size_t>(ch.RANK) * 2});
                outs.push_back({ch.msg[r], static_cast<size_t>(C) * 4});
                outs.push_back({ch.concat[r], 2 * static_cast<size_t>(C) * 2});
            }
            const uint64_t f0 = speck_launches(1);
            class_compare("controller", outs, rows, fused, reset);
            if (!ok) fail("controller", rows, "launch_loop_ctrl_multi returned false");
            if (speck_launches(1) != f0 + 1) fail("controller", rows, "launch counter");   // the launch of 17..32 rows
            // against the reference launches of the same rows inside the scope (final outputs; the reference uses one
            // scratch set for all roles)
            const Fn ref = [&] {
                for (int r = 0; r < roles; ++r) {
                    float* outp = in_place ? ch.h_work : ch.gated[r];
                    launch_loop_messages_role(ch.bank0, ch.bank1, ch.qm + static_cast<size_t>(r) * C, ch.msg[0], rows, C, kEps, g_stream);
                    launch_loop_gate(ch.h_work + r * ch.RC, ch.msg[0], ch.down[r], ch.forget[r], ch.gain[r], ch.zeta[0], outp, rows, C, ch.RANK, kEps,
                                     g_stream, ch.concat[0]);
                    if (with_tail) launch_rms_norm_bf16(nullptr, outp, ch.norm_w[r], ch.u[r], rows, C, kEps, g_stream);
                }
                if (with_tail) ch.tail_ref(kind, roles, 0, rows);
            };
            const Fn fast = [&] { fused(0, rows); };
            std::vector<Out> fin;
            if (with_tail) fin = ch.tail_outs(kind, roles);
            for (int r = 0; r < roles; ++r) fin.push_back({in_place ? ch.h_work : ch.gated[r], static_cast<size_t>(C) * 4});
            same_compare("controller against the reference launches", fin, rows, ref, fast, reset);
            if (!ok) fail("controller", rows, "launch_loop_ctrl_multi returned false");
        }
    }
    // refusals
    {
        ++g_cases;
        reset();
        CtrlMultiArgs a{};
        for (int r = 0; r < 3; ++r) {
            a.h[r] = ch.h_work; a.query[r] = ch.qm; a.msg[r] = ch.msg[r]; a.concat[r] = ch.concat[r];
            a.down[r] = ch.down[r]; a.forget[r] = ch.forget[r]; a.gain[r] = ch.gain[r]; a.zeta[r] = ch.zeta[r];
            a.gated[r] = ch.gated[r];
        }
        const uint64_t t0 = speck_total(), d0 = d10_launches(3);
        bool any = launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 17, C, ch.RANK, kEps, g_stream);
        {
            VerifyRows32Scope sc;
            any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 33, C, ch.RANK, kEps, g_stream);
            set_speck_override(kAllBits & ~kSpeckFuse);
            any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 24, C, ch.RANK, kEps, g_stream);
            set_speck_override(kAllBits & ~kSpeckClass);
            any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 24, C, ch.RANK, kEps, g_stream);
            set_speck_override(kAllBits);
            set_reference_kernels_override(1);
            any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 24, C, ch.RANK, kEps, g_stream);
            set_reference_kernels_override(-1);
            set_d10_override(0);
            any |= launch_loop_ctrl_multi(ch.bank0, ch.bank1, a, 3, 24, C, ch.RANK, kEps, g_stream);
            set_d10_override((1 << kD10NumBits) - 1);
        }
        if (any || speck_total() != t0 || d10_launches(3) != d0) fail("controller", 17, "an unsupported request was launched");
    }
    set_d10_override(-1);
    free_all();
}

// ---- Dense Q6 linears: the route of ModelRunner::launch_linears / launch_linear for 9 rows or more ----
void dense_route(const Q6LinearDesc* d, int n, int rows, int K) {
    if (n > 1) {
        if (launch_gemm_q6_g32_m16_group(d, n, rows, K, g_stream)) return;
        if (launch_gemm_q6_g32_prefill_group(d, n, rows, K, g_stream)) return;
    }
    for (int i = 0; i < n; ++i) {
        launch_gemm_q6_g32_prefill(d[i].x, d[i].lo4, d[i].hi2, d[i].scales, d[i].out_bf16, d[i].out_fp32, rows, d[i].N, K, g_stream);
    }
}

struct Q6Mat {
    int N;
    uint8_t* lo4;
    uint8_t* hi2;
    __half* sc;
    __nv_bfloat16* ob;
    float* of;
    void init(int n, int K) {
        N = n;
        lo4 = rand_bits<uint8_t>(static_cast<size_t>(N) * K / 2);
        hi2 = rand_bits<uint8_t>(static_cast<size_t>(N) * K / 4);
        std::vector<__half> h(static_cast<size_t>(N) * K / 32);
        std::uniform_real_distribution<float> u(0.001f, 0.02f);
        for (auto& v : h) v = __float2half(u(g_rng));
        // some zero, negative and subnormal scales (the wide kernel has a second decode path for them)
        for (size_t i = 0; i < h.size(); i += 97) h[i] = __float2half(i % 3 == 0 ? 0.0f : (i % 3 == 1 ? -0.01f : 1e-7f));
        sc = upload(h);
        ob = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * N);
        of = dalloc<float>(static_cast<size_t>(kR) * N);
    }
};

void test_dense() {
    // group shapes with a partial n8 tile (260) and with tails of the wider tiles; K of the q/k/v/rel/gate group
    // (2304) and of Wo (3072); a matrix above 16384 columns (the route of the unembed)
    struct Set { int K; std::vector<int> Ns; };
    const std::vector<Set> sets = {{2304, {1000, 384, 260, 3072, 1024}}, {3072, {2304}}, {2304, {1000}}, {2304, {16500}}, {256, {72, 8, 130}}};
    for (const Set& s : sets) {
        const int K = s.K, n = static_cast<int>(s.Ns.size());
        __nv_bfloat16* x = rand_bf(static_cast<size_t>(kR) * K);
        std::vector<Q6Mat> m(n);
        for (int i = 0; i < n; ++i) m[i].init(s.Ns[i], K);
        for (int fp = 0; fp < 2; ++fp) {
            const RowFn fn = [&](int r0, int rows) {
                Q6LinearDesc d[kQ6GroupMax];
                for (int i = 0; i < n; ++i) {
                    d[i] = Q6LinearDesc{x + static_cast<size_t>(r0) * K, m[i].lo4, m[i].hi2, m[i].sc, fp ? nullptr : m[i].ob + static_cast<size_t>(r0) * m[i].N,
                                        fp ? m[i].of + static_cast<size_t>(r0) * m[i].N : nullptr, m[i].N};
                }
                dense_route(d, n, rows, K);
            };
            std::vector<Out> outs;
            for (int i = 0; i < n; ++i) {
                if (fp) outs.push_back({m[i].of, static_cast<size_t>(m[i].N) * 4});
                else outs.push_back({m[i].ob, static_cast<size_t>(m[i].N) * 2});
            }
            for (int rows = 17; rows <= 32; ++rows) {
                if (s.Ns[0] > 16384 && rows != 17 && rows != 20 && rows != 28 && rows != 32) continue;
                // the dense shapes of this node: one launch for the group, one for each single matrix
                const uint64_t c0 = speck_launches(2), w0 = dense_pf_wide_launches();
                class_compare(n > 1 ? "dense group" : "dense single", outs, rows, fn);
                if (speck_launches(2) != c0 + 1 || dense_pf_wide_launches() != w0) fail("dense", rows, "dense launch counter");
                if (rows % 5 == 0) {
                    // dense bit off, and the master switch: the route of the code before this node, same bits
                    for (int how = 0; how < 2; ++how) {
                        if (how == 0) set_speck_override(kAllBits & ~kSpeckDense);
                        else set_reference_kernels_override(1);
                        const uint64_t c1 = speck_launches(2);
                        class_compare("dense, path off", outs, rows, fn);
                        if (speck_launches(2) != c1) fail("dense, path off", rows, "counted");
                        set_speck_override(kAllBits);
                        set_reference_kernels_override(-1);
                    }
                    // no scope: not this path
                    const uint64_t c2 = speck_launches(2);
                    fn(0, rows);
                    CUDA_CHECK(cudaStreamSynchronize(g_stream));
                    ++g_cases;
                    if (speck_launches(2) != c2) fail("dense, no scope", rows, "counted");
                }
            }
        }
        // refusals of the path: unaligned x, K that is not a multiple of 64 (the older routes take the launch)
        if (n > 1 && K == 2304) {
            ++g_cases;
            Q6LinearDesc d[2];
            for (int i = 0; i < 2; ++i) d[i] = Q6LinearDesc{x + 1, m[i].lo4, m[i].hi2, m[i].sc, m[i].ob, nullptr, m[i].N};
            const uint64_t c0 = speck_launches(2);
            {
                VerifyRows32Scope sc;
                if (launch_gemm_q6_g32_m16_group(d, 2, 20, K, g_stream)) fail("dense", 20, "unaligned x was taken");
                for (int i = 0; i < 2; ++i) d[i].x = x;
                if (launch_gemm_q6_g32_m16_group(d, 2, 20, K - 32, g_stream)) fail("dense", 20, "K 2272 was taken");
                if (launch_gemm_q6_g32_m16_group(d, 0, 20, K, g_stream)) fail("dense", 20, "0 matrices were taken");
                if (launch_gemm_q6_g32_m16_group(d, 2, 33, K, g_stream)) fail("dense", 33, "33 rows were taken");
            }
            CUDA_CHECK(cudaStreamSynchronize(g_stream));
            CUDA_CHECK(cudaGetLastError());
            if (speck_launches(2) != c0) fail("dense", 20, "a refused launch was counted");
        }
        free_all();
    }
}

// ---- MoE of a round: plan (tile 16) + m16 W13 + m16 W2 + combine, NVFP4 and NF3 ----
// 16 experts, 8 picks per row: at 17..32 rows most experts have more than 16 rows and get two plan items.
void test_moe() {
    const int E = 16, KTOP = 8, M = 288, C = 2304;
    std::vector<int32_t> hp(static_cast<size_t>(kR) * KTOP);
    for (int r = 0; r < kR; ++r) {
        int perm[16];
        for (int i = 0; i < E; ++i) perm[i] = i;
        for (int i = E - 1; i > 0; --i) std::swap(perm[i], perm[g_rng() % (i + 1)]);
        for (int k = 0; k < KTOP; ++k) hp[static_cast<size_t>(r) * KTOP + k] = perm[k];
    }
    // expert 0 in every row of the first 20 rows: one expert with 16 + 4 rows
    for (int r = 0; r < 20; ++r) {
        bool has = false;
        for (int k = 0; k < KTOP; ++k) has |= hp[static_cast<size_t>(r) * KTOP + k] == 0;
        if (!has) hp[static_cast<size_t>(r) * KTOP] = 0;
    }
    int32_t* pick = upload(hp);
    float* wts = rand_f(static_cast<size_t>(kR) * KTOP, 0.3f);
    __nv_bfloat16* x = rand_bf(static_cast<size_t>(kR) * C, 0.3f);
    int32_t* items = dalloc<int32_t>(3 * 512);
    int32_t* members = dalloc<int32_t>(static_cast<size_t>(kR) * KTOP);
    int32_t* icnt = dalloc<int32_t>(1);
    __nv_bfloat16* act = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * KTOP * M);
    __nv_bfloat16* w2o = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * KTOP * C);
    __nv_bfloat16* mo = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * C);
    auto e4m3 = [&](size_t n) {
        std::vector<uint8_t> h(n);
        for (auto& b : h) {
            b = static_cast<uint8_t>(g_rng() & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b = static_cast<uint8_t>(b - 1u);   // no NaN scale
        }
        return upload(h);
    };
    const size_t n13 = static_cast<size_t>(E) * 2 * M, n2 = static_cast<size_t>(E) * C;
    // NVFP4
    uint8_t* c13 = rand_bits<uint8_t>(n13 * (C / 2));
    uint8_t* s13 = e4m3(n13 * (C / 16));
    uint8_t* c2 = rand_bits<uint8_t>(n2 * (M / 2));
    uint8_t* s2 = e4m3(n2 * (M / 16));
    std::vector<float> hamax(E);
    for (int e = 0; e < E; ++e) hamax[e] = 0.5f + 0.05f * e;
    float* amax = upload(hamax);
    float* den = upload(std::vector<float>{16.0f});
    // NF3
    uint32_t* lo13 = rand_bits<uint32_t>(n13 * (C / 32) * 2);
    uint32_t* hi13 = rand_bits<uint32_t>(n13 * (C / 32));
    uint8_t* sc13 = e4m3(n13 * (C / 32));
    uint32_t* lo2 = rand_bits<uint32_t>(n2 * (M / 32) * 2);
    uint32_t* hi2 = rand_bits<uint32_t>(n2 * (M / 32));
    uint8_t* sc2 = e4m3(n2 * (M / 32));
    std::vector<float> houter(E);
    for (int e = 0; e < E; ++e) houter[e] = 0.01f + 0.001f * e;
    float* outer = upload(houter);

    const std::vector<Out> outs = {{act, static_cast<size_t>(KTOP) * M * 2}, {w2o, static_cast<size_t>(KTOP) * C * 2}, {mo, static_cast<size_t>(C) * 2}};
    for (int nf3 = 0; nf3 < 2; ++nf3) {
        const RowFn fn = [&](int r0, int n) {
            const size_t p0 = static_cast<size_t>(r0) * KTOP;
            // the bound of ModelRunner::enqueue_48_visits_multi
            const int max_items = std::min(n * KTOP, E + (n * KTOP + 15) / 16);
            launch_moe_plan(pick + p0, items, members, icnt, n, KTOP, E, 16, g_stream);
            if (!nf3) {
                launch_moe_nvfp4_w13_swiglu_m16(x + static_cast<size_t>(r0) * C, items, icnt, members, c13, s13, amax, den, act + p0 * M, max_items, KTOP, M,
                                                C, 4.0f, 25.0f, g_stream);
                launch_moe_nvfp4_w2_m16(act + p0 * M, items, icnt, members, c2, s2, amax, den, w2o + p0 * C, max_items, C, M, g_stream);
            } else {
                launch_moe_nf3_w13_swiglu_m16(x + static_cast<size_t>(r0) * C, items, icnt, members, lo13, hi13, sc13, outer, act + p0 * M, max_items, KTOP,
                                              M, C, 4.0f, 25.0f, g_stream);
                launch_moe_nf3_w2_m16(act + p0 * M, items, icnt, members, lo2, hi2, sc2, outer, w2o + p0 * C, max_items, C, M, g_stream);
            }
            launch_moe_combine_batch(w2o + p0 * C, pick + p0, wts + p0, mo + static_cast<size_t>(r0) * C, n, KTOP, C, g_stream);
        };
        for (int d10 : {(1 << kD10NumBits) - 1, 0}) {
            set_d10_override(d10);   // the plan and the combine of perf/node-d10, and their reference kernels
            for (int rows = 17; rows <= 32; ++rows) {
                if (d10 == 0 && rows != 17 && rows != 25 && rows != 32) continue;
                class_compare(nf3 ? "MoE NF3" : "MoE NVFP4", outs, rows, fn);
                // the plan of this launch must hold an expert with two items (more than 16 rows)
                int32_t hi[3 * 64 + 1] = {};
                CUDA_CHECK(cudaMemcpy(hi + 1, items, 3 * 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hi, icnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
                bool two = false;
                for (int i = 1; i < hi[0] && i < 64; ++i) two |= hi[1 + 3 * i] == hi[1 + 3 * (i - 1)];
                if (rows >= 20 && !two) fail("MoE", rows, "no expert with two plan items in this case");
            }
        }
    }
    set_d10_override(-1);
    free_all();
}

// ---- Per-row kernels of the round that have one launch rule for every row count ----
void test_per_row() {
    const int C = 2304, E = 128, KTOP = 8, V = 5000;
    Chain ch(C);
    for (int d10 : {(1 << kD10NumBits) - 1, 0}) {
        set_d10_override(d10);
        for (int rows : {17, 20, 28, 32}) {
            // RMSNorm, bf16 and fp32 input
            const RowFn n0 = [&](int r0, int n) {
                launch_rms_norm_bf16(ch.partial_bf + static_cast<size_t>(r0) * C, nullptr, ch.norm_w[0], ch.u[0] + static_cast<size_t>(r0) * C, n, C, kEps, g_stream);
                launch_rms_norm_bf16(nullptr, ch.resid + static_cast<size_t>(r0) * C, ch.norm_w[1], ch.u[1] + static_cast<size_t>(r0) * C, n, C, kEps, g_stream);
            };
            class_compare("RMSNorm", {{ch.u[0], static_cast<size_t>(C) * 2}, {ch.u[1], static_cast<size_t>(C) * 2}}, rows, n0);
            // AttnRes (1 query: the row layout of the output does not depend on the row count)
            for (int nb : {0, 3, 4}) {
                const RowFn ar = [&](int r0, int n) {
                    launch_attn_res_ar(ch.arb(r0), nb, ch.partial_bf + static_cast<size_t>(r0) * C, 1, ch.query, ch.ar_out + static_cast<size_t>(r0) * C, 1, n, C,
                                       kEps, g_stream);
                };
                class_compare("AttnRes", {{ch.ar_out, static_cast<size_t>(C) * 4}}, rows, ar);
            }
            // loop message of one role
            const RowFn ms = [&](int r0, int n) {
                const size_t o = static_cast<size_t>(r0) * C;
                launch_loop_messages_role(ch.bank0 + o, ch.bank1 + o, ch.qm, ch.msg[0] + o, n, C, kEps, g_stream);
            };
            class_compare("loop message", {{ch.msg[0], static_cast<size_t>(C) * 4}}, rows, ms);
            // router top-k
            float* sc = rand_f(static_cast<size_t>(kR) * E);
            const RowFn tk = [&](int r0, int n) {
                launch_moe_topk(sc + static_cast<size_t>(r0) * E, ch.tbias, ch.pick + static_cast<size_t>(r0) * KTOP, ch.wts + static_cast<size_t>(r0) * KTOP, n, E,
                                KTOP, 1.5f, g_stream);
            };
            class_compare("router top-k", {{ch.pick, static_cast<size_t>(KTOP) * 4}, {ch.wts, static_cast<size_t>(KTOP) * 4}}, rows, tk);
        }
    }
    set_d10_override(-1);
    // softcap + top-1 of the verify logits
    {
        float* src = rand_f(static_cast<size_t>(kR) * V, 12.0f);
        float* lg = dalloc<float>(static_cast<size_t>(kR) * V);
        float* tv = dalloc<float>(kR);
        int32_t* ti = dalloc<int32_t>(kR);
        const Fn reset = [&] { CUDA_CHECK(cudaMemcpy(lg, src, static_cast<size_t>(kR) * V * 4, cudaMemcpyDeviceToDevice)); };
        const RowFn fn = [&](int r0, int n) {
            launch_softcap_fp32(lg + static_cast<size_t>(r0) * V, static_cast<int64_t>(n) * V, 30.0f, g_stream);
            launch_top1_fp32(lg + static_cast<size_t>(r0) * V, V, V, n, tv + r0, ti + r0, g_stream);
        };
        for (int rows : {17, 20, 28, 32}) {
            // the reference launches change rows [0, 16) or the last 16 rows of lg; the compared lg rows are those rows
            class_compare("softcap + top-1", {{tv, 4}, {ti, 4}}, rows, fn, reset);
        }
    }
    free_all();
}

// ---- Rel table and ShortConv of 4 streams with 5..8 rows per stream against launches of 4 rows per stream ----
void test_streams() {
    const int H = 24, DREL = 16, REXT = 1024, C = 2304, KVH = 8, KV = 1024, NS = 4;
    __nv_bfloat16* rel_raw = rand_bf(static_cast<size_t>(kR) * H * DREL);
    __nv_bfloat16* rel_scale = rand_bf(static_cast<size_t>(H) * DREL);
    __nv_bfloat16* rel_proj = rand_bf(static_cast<size_t>(DREL) * REXT);
    __nv_bfloat16* tab[2] = {dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * H * REXT), dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * H * REXT)};
    DecodeStepMeta* d_meta = dalloc<DecodeStepMeta>(4);
    const int pos0[4] = {72000, 5, 1020, 300};
    for (int d10 : {(1 << kD10NumBits) - 1, 0}) {
        set_d10_override(d10);
        for (int per = 5; per <= 8; ++per) {
            for (int is_global = 0; is_global < 2; ++is_global) {
                for (int use_meta = 0; use_meta < 2; ++use_meta) {
                    ++g_cases;
                    const int rows = NS * per;
                    DecodeStepMeta hm[4];
                    for (int s = 0; s < NS; ++s) hm[s] = {pos0[s], pos0[s] + per};
                    CUDA_CHECK(cudaMemcpy(d_meta, hm, sizeof(hm), cudaMemcpyHostToDevice));
                    for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMemset(tab[k], 0x5a, static_cast<size_t>(kR) * H * REXT * 2));
                    // one launch of 4 x per rows (stream s at rows [s per, s per + per))
                    RelMultiArgs ra{};
                    ra.num_streams = NS;
                    for (int s = 0; s < NS; ++s) {
                        ra.meta[s] = use_meta ? d_meta + s : nullptr;
                        ra.pos0[s] = pos0[s];
                        ra.row_off[s] = s * per;
                    }
                    {
                        VerifyRows32Scope sc;
                        launch_rel_table_multi(rel_raw, rel_scale, rel_proj, ra, rows, tab[0], H, DREL, REXT, is_global, 8.0f, 8192.0f, 0.1f, g_stream);
                    }
                    // the same rows in launches of 4 x 4 rows: rows 0..3 of each stream, then its last 4 rows
                    for (int part = 0; part < 2; ++part) {
                        const int first = part ? per - 4 : 0;
                        std::vector<__nv_bfloat16> hraw(static_cast<size_t>(16) * H * DREL);
                        std::vector<__nv_bfloat16> hall(static_cast<size_t>(kR) * H * DREL);
                        CUDA_CHECK(cudaMemcpy(hall.data(), rel_raw, hall.size() * 2, cudaMemcpyDeviceToHost));
                        DecodeStepMeta pm[4];
                        RelMultiArgs rb{};
                        rb.num_streams = NS;
                        for (int s = 0; s < NS; ++s) {
                            std::memcpy(&hraw[static_cast<size_t>(s) * 4 * H * DREL], &hall[static_cast<size_t>(s * per + first) * H * DREL],
                                        static_cast<size_t>(4) * H * DREL * 2);
                            pm[s] = {pos0[s] + first, pos0[s] + per};
                            rb.pos0[s] = pos0[s] + first;
                            rb.row_off[s] = s * 4;
                        }
                        __nv_bfloat16* d_raw16 = upload(hraw);
                        DecodeStepMeta* d_pm = dalloc<DecodeStepMeta>(4);
                        CUDA_CHECK(cudaMemcpy(d_pm, pm, sizeof(pm), cudaMemcpyHostToDevice));
                        for (int s = 0; s < NS; ++s) rb.meta[s] = use_meta ? d_pm + s : nullptr;
                        CUDA_CHECK(cudaMemset(tab[1], 0x5a, static_cast<size_t>(kR) * H * REXT * 2));
                        launch_rel_table_multi(d_raw16, rel_scale, rel_proj, rb, 16, tab[1], H, DREL, REXT, is_global, 8.0f, 8192.0f, 0.1f, g_stream);
                        CUDA_CHECK(cudaStreamSynchronize(g_stream));
                        const size_t rb_bytes = static_cast<size_t>(H) * REXT * 2;
                        std::vector<uint8_t> a(static_cast<size_t>(kR) * rb_bytes), b(static_cast<size_t>(16) * rb_bytes);
                        CUDA_CHECK(cudaMemcpy(a.data(), tab[0], a.size(), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(b.data(), tab[1], b.size(), cudaMemcpyDeviceToHost));
                        size_t bad = 0;
                        for (int s = 0; s < NS; ++s) {
                            for (int i = 0; i < 4; ++i) {
                                bad += std::memcmp(a.data() + static_cast<size_t>(s * per + first + i) * rb_bytes, b.data() + static_cast<size_t>(s * 4 + i) * rb_bytes,
                                                   rb_bytes) != 0;
                            }
                        }
                        if (bad) fail("rel table 4 streams", rows, "rows differ from the launch of 4 x 4 rows");
                    }
                }
            }
        }
    }
    set_d10_override(-1);
    free_all();

    // ShortConv of 4 streams: one launch with `per` rows per stream against two launches (4 rows, then the other
    // rows) that carry the state; K / V pair with dynamic taps (mode 0) and the MLP mode (mode 2, 1 tensor).
    for (int mode : {0, 2}) {
        const int W = mode == 0 ? KV : C;
        const int heads = mode == 0 ? KVH : 0;
        const size_t st_n = 3ULL * W;
        __nv_bfloat16* xk = rand_bf(static_cast<size_t>(kR) * W);
        __nv_bfloat16* xv = rand_bf(static_cast<size_t>(kR) * W);
        __nv_bfloat16* wk = rand_bf(static_cast<size_t>(W) * 4, 0.3f);
        __nv_bfloat16* wv = rand_bf(static_cast<size_t>(W) * 4, 0.3f);
        float* dynk = rand_f(static_cast<size_t>(kR) * KVH * 4, 0.1f);
        float* dynv = rand_f(static_cast<size_t>(kR) * KVH * 4, 0.1f);
        float* st_src = rand_f(2 * NS * st_n);
        float* st[2] = {dalloc<float>(2 * NS * st_n), dalloc<float>(2 * NS * st_n)};
        float* resid_src = rand_f(static_cast<size_t>(kR) * W);
        float* resid[2] = {dalloc<float>(static_cast<size_t>(kR) * W), dalloc<float>(static_cast<size_t>(kR) * W)};
        __nv_bfloat16* out[2][2];
        __nv_bfloat16* save[2][2];
        for (int k = 0; k < 2; ++k) {
            for (int t = 0; t < 2; ++t) {
                out[k][t] = dalloc<__nv_bfloat16>(static_cast<size_t>(kR) * W);
                save[k][t] = dalloc<__nv_bfloat16>(static_cast<size_t>(NS) * 8 * W);
            }
        }
        for (int per = 5; per <= 8; ++per) {
            ++g_cases;
            for (int k = 0; k < 2; ++k) {
                CUDA_CHECK(cudaMemcpy(st[k], st_src, 2 * NS * st_n * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(resid[k], resid_src, static_cast<size_t>(kR) * W * 4, cudaMemcpyDeviceToDevice));
                for (int t = 0; t < 2; ++t) {
                    CUDA_CHECK(cudaMemset(out[k][t], 0x5a, static_cast<size_t>(kR) * W * 2));
                    CUDA_CHECK(cudaMemset(save[k][t], 0x5a, static_cast<size_t>(NS) * 8 * W * 2));
                }
            }
            auto launch = [&](int k, int first, int n) {
                SconvMultiArgs a{}, b{};
                for (int s = 0; s < NS; ++s) {
                    const size_t ro = static_cast<size_t>(s * per + first);
                    a.x[s] = xk + ro * W; a.state[s] = st[k] + (2 * s) * st_n; a.out[s] = out[k][0] + ro * W;
                    a.save[s] = save[k][0] + (static_cast<size_t>(s) * 8 + first) * W; a.rows[s] = n;
                    b.x[s] = xv + ro * W; b.state[s] = st[k] + (2 * s + 1) * st_n; b.out[s] = out[k][1] + ro * W;
                    b.save[s] = save[k][1] + (static_cast<size_t>(s) * 8 + first) * W; b.rows[s] = n;
                    if (mode == 0) {
                        a.dyn[s] = dynk + ro * KVH * 4;
                        b.dyn[s] = dynv + ro * KVH * 4;
                    } else {
                        a.resid[s] = resid[k] + ro * W;
                    }
                }
                if (mode == 0) launch_sconv_multi(a, &b, wk, wv, NS, heads, W, 0, g_stream);
                else launch_sconv_multi(a, nullptr, wk, nullptr, NS, 0, W, 2, g_stream);
            };
            launch(0, 0, per);
            launch(1, 0, 4);
            launch(1, 4, per - 4);
            CUDA_CHECK(cudaStreamSynchronize(g_stream));
            CUDA_CHECK(cudaGetLastError());
            auto same = [&](const void* p, const void* q, size_t bytes) {
                std::vector<uint8_t> a(bytes), b(bytes);
                CUDA_CHECK(cudaMemcpy(a.data(), p, bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(b.data(), q, bytes, cudaMemcpyDeviceToHost));
                return a == b;
            };
            bool ok = same(st[0], st[1], 2 * NS * st_n * 4);
            for (int t = 0; t < (mode == 0 ? 2 : 1); ++t) {
                ok &= same(out[0][t], out[1][t], static_cast<size_t>(kR) * W * 2);
                ok &= same(save[0][t], save[1][t], static_cast<size_t>(NS) * 8 * W * 2);
            }
            if (!ok) fail("ShortConv 4 streams", NS * per, "one launch differs from the launches of 4 rows and of the other rows");
        }
        free_all();
    }
}

}  // namespace

int main() {
    CUDA_CHECK(cudaStreamCreate(&g_stream));
    set_speck_override(kAllBits);
    test_switch();
    test_rowdot();
    test_loop_gate();
    test_ar_norm();
    test_ctrl();
    test_dense();
    test_moe();
    test_per_row();
    test_streams();
    set_speck_override(-1);
    cudaStreamDestroy(g_stream);
    std::printf("speck counters: class %llu, fuse %llu, dense %llu\n", static_cast<unsigned long long>(speck_launches(0)),
                static_cast<unsigned long long>(speck_launches(1)), static_cast<unsigned long long>(speck_launches(2)));
    if (g_fail) {
        std::printf("SPECK TESTS FAILED: %d failures in %d cases\n", g_fail, g_cases);
        return 1;
    }
    std::printf("ALL SPECK TESTS PASSED (%d cases)\n", g_cases);
    return 0;
}
