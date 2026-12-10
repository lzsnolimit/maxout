// Row-class tests (perf/node-rowclass): with INK4060_ROWCLASS16=1 a launch of 1..15 rows uses the kernels of a
// 16-row verify round, and a row must have the bits of the same row in a 16-row launch for each row count and each
// row index. Each suite makes a 16-row reference launch, then launches of 1..15 rows that hold a random subset of
// the 16 rows in a random order, and compares every output row bit for bit with its row of the reference.
//
//   switch        set_rowclass16_override / master switch / counters; the same for INK4060_SOLO_LOCAL_FAST
//   dense Q6      launch_gemm_q6_g32_prefill and launch_gemm_q6_g32_m16_group (m16 shared-memory kernel, m16
//                 direct-load kernel, 64x64-tile kernel for N > 16384 = the unembed shape); switch off: old routes
//   loop gate     launch_loop_gate with 1 row (batch kernels) against the rows of a 16-row launch
//   MoE           NVFP4 and NF3 m16 kernels (W13, W2) and the combine, rows 1..15 against the 16-row round
//   local attn    launch_attn_k8v4_local_multi with one stream (the call of the single-stream verify launch)
//                 against launch_attn_k8v4_prefill, 1..8 rows; the 1-row layout (INK4060_ROW1 bit 0) against both,
//                 with 1 and 3 streams; switch, master switch and counter of INK4060_ROW1
//
//   ink4060_test_rowclass            all suites (CTest)
//   ink4060_test_rowclass --bench    adds isolated timings of the kernels of today's path and of the switch path
//                                    for 1..8 rows (buffers: about 210 MiB at the peak)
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
#include <string>
#include <thread>
#include <vector>

using namespace ink4060;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

struct Rng {
    uint64_t s = 0x243f6a8885a308d3ULL;
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<uint32_t>(s >> 16);
    }
    int next_int(int lo, int hi) { return lo + static_cast<int>(next_u32() % static_cast<uint32_t>(hi - lo + 1)); }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f);
    }
};

template <typename T>
int upload(T** d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMalloc(d, h.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(*d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

template <typename T>
int put(T* d, const std::vector<T>& h) {
    CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

template <typename T>
int fetch(std::vector<T>& h, const T* d, size_t n, cudaStream_t stream) {
    h.resize(n);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return 0;
}

std::vector<__nv_bfloat16> rand_bf(Rng& rng, size_t n, float lo, float hi) {
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16_rn(rng.next_f32(lo, hi));
    return v;
}

void rand_bytes(Rng& rng, void* p, size_t n) {
    auto* b = static_cast<uint8_t*>(p);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32_t v = rng.next_u32() ^ (rng.next_u32() << 16);
        std::memcpy(b + i, &v, 4);
    }
    for (; i < n; ++i) b[i] = static_cast<uint8_t>(rng.next_u32() & 0xffu);
}

// E4M3 scale byte with a value in [0.5, 3.75]: exponent field 6..8, any mantissa.
uint8_t e4m3_mid(Rng& rng) {
    return static_cast<uint8_t>(((6u + rng.next_u32() % 3u) << 3) | (rng.next_u32() & 7u));
}

// n distinct rows of 0..total-1 in a random order.
std::vector<int> pick_rows(Rng& rng, int n, int total) {
    std::vector<int> p(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) p[static_cast<size_t>(i)] = i;
    for (int i = total - 1; i > 0; --i) std::swap(p[static_cast<size_t>(i)], p[rng.next_u32() % static_cast<uint32_t>(i + 1)]);
    p.resize(static_cast<size_t>(n));
    return p;
}

// Rows perm[i] of src (row_elems elements each) as rows i of the result.
template <typename T>
std::vector<T> gather(const std::vector<T>& src, const std::vector<int>& perm, size_t row_elems) {
    std::vector<T> out(perm.size() * row_elems);
    for (size_t i = 0; i < perm.size(); ++i) {
        std::memcpy(out.data() + i * row_elems, src.data() + static_cast<size_t>(perm[i]) * row_elems, row_elems * sizeof(T));
    }
    return out;
}

// Row i of out against row perm[i] of ref, bit for bit.
template <typename T>
bool rows_match(const std::vector<T>& out, const std::vector<T>& ref, const std::vector<int>& perm, size_t row_elems) {
    for (size_t i = 0; i < perm.size(); ++i) {
        if (std::memcmp(out.data() + i * row_elems, ref.data() + static_cast<size_t>(perm[i]) * row_elems,
                        row_elems * sizeof(T)) != 0) {
            return false;
        }
    }
    return true;
}

template <typename T>
size_t count_diff(const std::vector<T>& a, const std::vector<T>& b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += (std::memcmp(&a[i], &b[i], sizeof(T)) != 0);
    return d;
}

// ---------------------------------------------------------------------------------------------------------
// Switch, master switch and counters
// ---------------------------------------------------------------------------------------------------------
int test_switch() {
    set_reference_kernels_override(0);
    set_rowclass16_override(-1);
    // On by default: off only when the text of INK4060_ROWCLASS16 starts with '0'.
    CHECK(rowclass16_from_text(nullptr));
    CHECK(rowclass16_from_text("1"));
    CHECK(rowclass16_from_text(""));
    CHECK(!rowclass16_from_text("0"));
    CHECK(!rowclass16_from_text("00"));
    CHECK(rowclass16_on() == rowclass16_from_text(std::getenv("INK4060_ROWCLASS16")));
    set_rowclass16_override(0);
    uint64_t c0 = rowclass16_launches();
    CHECK(!rowclass16_on());
    CHECK(!rowclass16_route());
    CHECK(rowclass16_launches() == c0);
    set_rowclass16_override(1);
    CHECK(rowclass16_on());
    CHECK(rowclass16_launches() == c0);          // rowclass16_on does not count
    CHECK(rowclass16_route());
    CHECK(rowclass16_launches() == c0 + 1);
    set_reference_kernels_override(1);           // the master switch wins over the override
    CHECK(!rowclass16_on());
    CHECK(!rowclass16_route());
    CHECK(rowclass16_launches() == c0 + 1);
    set_reference_kernels_override(0);
    CHECK(rowclass16_on());
    CHECK(set_rowclass16_decode_scope(false));   // outside a decode scope: off, no count; returns the previous value
    CHECK(!rowclass16_on());
    CHECK(!rowclass16_route());
    CHECK(rowclass16_launches() == c0 + 1);
    CHECK(!set_rowclass16_decode_scope(true));
    CHECK(rowclass16_on());
    {   // the scope is thread-local: another thread starts outside it
        bool other_on = true;
        std::thread([&] { other_on = rowclass16_on(); }).join();
        CHECK(!other_on);
    }

    set_solo_local_fast_override(-1);
    const char* e = std::getenv("INK4060_SOLO_LOCAL_FAST");
    uint64_t s0 = solo_local_fast_launches();
    CHECK(solo_local_fast_route() == !(e && e[0] == '0'));   // on by default
    s0 = solo_local_fast_launches();
    set_solo_local_fast_override(0);
    CHECK(!solo_local_fast_route());
    CHECK(solo_local_fast_launches() == s0);
    set_solo_local_fast_override(1);
    CHECK(solo_local_fast_route());
    CHECK(solo_local_fast_launches() == s0 + 1);
    set_reference_kernels_override(1);
    CHECK(!solo_local_fast_route());
    CHECK(solo_local_fast_launches() == s0 + 1);
    set_reference_kernels_override(-1);
    set_solo_local_fast_override(-1);
    set_rowclass16_override(-1);
    std::printf("[PASS] switches: INK4060_ROWCLASS16 on by default, override, master switch, counters | "
                "INK4060_SOLO_LOCAL_FAST on by default, override, master switch, counter\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Dense Q6_G32
// ---------------------------------------------------------------------------------------------------------
struct Q6Mat {
    int N = 0, K = 0;
    uint8_t* lo = nullptr;
    uint8_t* hi = nullptr;
    __half* sc = nullptr;
    int init(Rng& rng, int n, int k) {
        N = n;
        K = k;
        const size_t p = static_cast<size_t>(N) * K;
        std::vector<uint8_t> hlo(p / 2), hhi(p / 4);
        std::vector<__half> hsc(p / 32);
        rand_bytes(rng, hlo.data(), hlo.size());
        rand_bytes(rng, hhi.data(), hhi.size());
        for (auto& v : hsc) v = __float2half(rng.next_f32(0.001f, 0.02f));
        if (upload(&lo, hlo) || upload(&hi, hhi) || upload(&sc, hsc)) return 1;
        return 0;
    }
    void free_all() {
        cudaFree(lo);
        cudaFree(hi);
        cudaFree(sc);
    }
};

int test_dense_q6(cudaStream_t stream) {
    Rng rng;
    set_reference_kernels_override(0);
    // {N, K}: m16 shared-memory kernel with an N tail; a second matrix for the group; m16 direct-load kernel
    // (K % 256 != 0); the 64x64-tile kernel (N > 16384: the shape class of the unembed).
    const int shapes[4][2] = {{1000, 2304}, {384, 2304}, {200, 2272}, {16640, 2304}};
    int n_cmp = 0;
    size_t old_diff = 0, old_total = 0;
    double old_max_abs = 0.0;
    for (int si = 0; si < 4; ++si) {
        const int N = shapes[si][0], K = shapes[si][1];
        Q6Mat w;
        if (w.init(rng, N, K)) return 1;
        const bool group_ok = (K % 256) == 0 && N <= 16384;
        const auto x16 = rand_bf(rng, static_cast<size_t>(16) * K, -1.0f, 1.0f);
        __nv_bfloat16 *d_x = nullptr, *d_ob = nullptr;
        float* d_of = nullptr;
        const size_t on = static_cast<size_t>(16) * N;
        if (upload(&d_x, x16)) return 1;
        CUDA_CHECK(cudaMalloc(&d_ob, on * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_of, on * sizeof(float)));
        auto clear = [&]() -> int {
            CUDA_CHECK(cudaMemsetAsync(d_ob, 0xA5, on * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_of, 0xA5, on * sizeof(float), stream));
            return 0;
        };
        std::vector<__nv_bfloat16> ref_b, out_b;
        std::vector<float> ref_f, out_f;
        // reference: the 16-row launch (the switch does not change a 16-row launch: checked with it off and on)
        set_rowclass16_override(0);
        if (clear()) return 1;
        launch_gemm_q6_g32_prefill(d_x, w.lo, w.hi, w.sc, d_ob, d_of, 16, N, K, stream);
        if (fetch(ref_b, d_ob, on, stream) || fetch(ref_f, d_of, on, stream)) return 1;
        set_rowclass16_override(1);
        if (clear()) return 1;
        launch_gemm_q6_g32_prefill(d_x, w.lo, w.hi, w.sc, d_ob, d_of, 16, N, K, stream);
        if (fetch(out_b, d_ob, on, stream) || fetch(out_f, d_of, on, stream)) return 1;
        CHECK(std::memcmp(ref_b.data(), out_b.data(), on * sizeof(__nv_bfloat16)) == 0);
        CHECK(std::memcmp(ref_f.data(), out_f.data(), on * sizeof(float)) == 0);

        for (int n = 1; n <= 15; ++n) {
            for (int trial = 0; trial < 3; ++trial) {
                const std::vector<int> perm = pick_rows(rng, n, 16);
                const auto xn = gather(x16, perm, static_cast<size_t>(K));
                if (put(d_x, xn)) return 1;
                // switch on: the single launch
                set_rowclass16_override(1);
                uint64_t c0 = rowclass16_launches();
                if (clear()) return 1;
                launch_gemm_q6_g32_prefill(d_x, w.lo, w.hi, w.sc, d_ob, d_of, n, N, K, stream);
                if (fetch(out_b, d_ob, on, stream) || fetch(out_f, d_of, on, stream)) return 1;
                CHECK(rows_match(out_b, ref_b, perm, static_cast<size_t>(N)));
                CHECK(rows_match(out_f, ref_f, perm, static_cast<size_t>(N)));
                CHECK(rowclass16_launches() == c0 + (n == 1 ? 1u : 0u));   // only the 1-row route is in this launcher
                ++n_cmp;
                if (n <= 2) {
                    // INK4060_ROW1 bit 1: a 1-row launch of the unembed shape (N > 16384) runs on the m16 smem kernel
                    // (off: the 64x64-tile kernel); other shapes and 2 rows are not moved and are not counted
                    for (int m = 0; m < 2; ++m) {
                        set_row1_override(m ? kRow1Unembed : 0);
                        const uint64_t r0 = row1_launches();
                        if (clear()) return 1;
                        launch_gemm_q6_g32_prefill(d_x, w.lo, w.hi, w.sc, d_ob, d_of, n, N, K, stream);
                        if (fetch(out_b, d_ob, on, stream) || fetch(out_f, d_of, on, stream)) return 1;
                        CHECK(rows_match(out_b, ref_b, perm, static_cast<size_t>(N)));
                        CHECK(rows_match(out_f, ref_f, perm, static_cast<size_t>(N)));
                        CHECK(row1_launches() == r0 + ((m == 1 && n == 1 && N > 16384) ? 1u : 0u));
                    }
                    set_row1_override(-1);
                }
                // switch on: the grouped launch (two descriptors of the same matrix, as the engine groups q/k/v/rel/gate)
                if (group_ok) {
                    __nv_bfloat16* d_ob2 = nullptr;
                    CUDA_CHECK(cudaMalloc(&d_ob2, on * sizeof(__nv_bfloat16)));
                    CUDA_CHECK(cudaMemsetAsync(d_ob2, 0xA5, on * sizeof(__nv_bfloat16), stream));
                    if (clear()) return 1;
                    const Q6LinearDesc d[2] = {{d_x, w.lo, w.hi, w.sc, d_ob, d_of, N}, {d_x, w.lo, w.hi, w.sc, d_ob2, nullptr, N}};
                    c0 = rowclass16_launches();
                    CHECK(launch_gemm_q6_g32_m16_group(d, 2, n, K, stream));
                    CHECK(rowclass16_launches() == c0 + (n < 9 ? 1u : 0u));
                    std::vector<__nv_bfloat16> out_b2;
                    if (fetch(out_b, d_ob, on, stream) || fetch(out_f, d_of, on, stream) || fetch(out_b2, d_ob2, on, stream)) return 1;
                    CHECK(rows_match(out_b, ref_b, perm, static_cast<size_t>(N)));
                    CHECK(rows_match(out_f, ref_f, perm, static_cast<size_t>(N)));
                    CHECK(rows_match(out_b2, ref_b, perm, static_cast<size_t>(N)));
                    cudaFree(d_ob2);
                    ++n_cmp;
                    // switch off: the group takes 9..16 rows only
                    set_rowclass16_override(0);
                    c0 = rowclass16_launches();
                    CHECK(launch_gemm_q6_g32_m16_group(d, 2, n, K, stream) == (n >= 9));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CHECK(rowclass16_launches() == c0);
                }
                // today's path for these rows (FP32 GEMV kernels): how far it is from the tensor-core class
                if (n <= 8 && trial == 0 && (K % 256) == 0) {
                    std::vector<float> old_f;
                    if (clear()) return 1;
                    if (n == 1) launch_gemv_q6_g32(d_x, w.lo, w.hi, w.sc, d_ob, d_of, N, K, stream);
                    else launch_gemv_batch_q6_g32(d_x, w.lo, w.hi, w.sc, d_ob, d_of, n, N, K, stream);
                    if (fetch(old_f, d_of, on, stream)) return 1;
                    for (int i = 0; i < n; ++i) {
                        for (int c = 0; c < N; ++c) {
                            const float a = old_f[static_cast<size_t>(i) * N + c];
                            const float b = ref_f[static_cast<size_t>(perm[static_cast<size_t>(i)]) * N + c];
                            old_diff += (std::memcmp(&a, &b, 4) != 0);
                            old_max_abs = std::max(old_max_abs, static_cast<double>(std::fabs(a - b)));
                        }
                    }
                    old_total += static_cast<size_t>(n) * N;
                }
            }
        }
        // switch off: 1 row is the FP32 GEMV kernel (the old route), bit for bit
        if ((K % 256) == 0) {
            std::vector<__nv_bfloat16> a_b, g_b;
            std::vector<float> a_f, g_f;
            if (put(d_x, x16)) return 1;
            // 0: switch off; 1: switch on under the master switch; 2: switch on outside a decode scope (the drafter,
            // a prefill chunk)
            for (int mode = 0; mode < 3; ++mode) {
                set_rowclass16_override(mode != 0);
                set_reference_kernels_override(mode == 1);
                const bool prev_scope = set_rowclass16_decode_scope(mode != 2);
                const uint64_t c0 = rowclass16_launches();
                set_row1_override(kRow1Unembed);   // INK4060_ROW1 does not act when the row class is off
                const uint64_t r1 = row1_launches();
                if (clear()) return 1;
                launch_gemm_q6_g32_prefill(d_x, w.lo, w.hi, w.sc, d_ob, d_of, 1, N, K, stream);
                if (fetch(a_b, d_ob, on, stream) || fetch(a_f, d_of, on, stream)) return 1;
                CHECK(rowclass16_launches() == c0);
                CHECK(row1_launches() == r1);
                set_row1_override(-1);
                if (clear()) return 1;
                launch_gemv_q6_g32(d_x, w.lo, w.hi, w.sc, d_ob, d_of, N, K, stream);
                if (fetch(g_b, d_ob, on, stream) || fetch(g_f, d_of, on, stream)) return 1;
                CHECK(std::memcmp(a_b.data(), g_b.data(), on * sizeof(__nv_bfloat16)) == 0);
                CHECK(std::memcmp(a_f.data(), g_f.data(), on * sizeof(float)) == 0);
                if (group_ok) {
                    const Q6LinearDesc d1{d_x, w.lo, w.hi, w.sc, d_ob, d_of, N};
                    CHECK(!launch_gemm_q6_g32_m16_group(&d1, 1, 1, K, stream));
                    CHECK(!launch_gemm_q6_g32_m16_group(&d1, 1, 8, K, stream));
                    CHECK(launch_gemm_q6_g32_m16_group(&d1, 1, 9, K, stream));
                }
                set_reference_kernels_override(0);
                set_rowclass16_decode_scope(prev_scope);
            }
            // switch on: the row limits of the group
            set_rowclass16_override(1);
            if (group_ok) {
                const Q6LinearDesc d1{d_x, w.lo, w.hi, w.sc, d_ob, d_of, N};
                CHECK(!launch_gemm_q6_g32_m16_group(&d1, 1, 0, K, stream));
                CHECK(!launch_gemm_q6_g32_m16_group(&d1, 1, 17, K, stream));
                CHECK(launch_gemm_q6_g32_m16_group(&d1, 1, 1, K, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cudaFree(d_x);
        cudaFree(d_ob);
        cudaFree(d_of);
        w.free_all();
    }
    set_rowclass16_override(-1);
    set_reference_kernels_override(-1);
    CHECK(old_diff > 0);   // the FP32 GEMV path is another arithmetic class (the comparison above is not old against old)
    std::printf("[PASS] dense Q6 row class: %d launches of 1..15 rows (random row subsets and orders) bit-identical to the "
                "rows of the 16-row launch | m16 smem, m16 direct, 64x64 (N 16640), grouped | switch off and master switch: "
                "old routes, also outside a decode scope | FP32 GEMV path against the class: %.1f %% of the fp32 outputs differ, max abs %.3g\n",
                n_cmp, 100.0 * static_cast<double>(old_diff) / static_cast<double>(old_total), old_max_abs);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Loop gate: 1 row on the batch kernels
// ---------------------------------------------------------------------------------------------------------
int test_loop_gate(cudaStream_t stream) {
    Rng rng;
    set_reference_kernels_override(0);
    const int C = 2304, RANK = 64, R = 16;
    const float EPS = 1e-6f;
    std::vector<float> h(static_cast<size_t>(R) * C), m(h.size());
    for (auto& v : h) v = rng.next_f32(-2.0f, 2.0f);
    for (auto& v : m) v = rng.next_f32(-2.0f, 2.0f);
    const auto down = rand_bf(rng, static_cast<size_t>(RANK) * 2 * C, -0.05f, 0.05f);
    const auto forget = rand_bf(rng, static_cast<size_t>(C) * RANK, -0.1f, 0.1f);
    const auto gain = rand_bf(rng, static_cast<size_t>(C) * RANK, -0.1f, 0.1f);
    float *d_h = nullptr, *d_m = nullptr, *d_out = nullptr;
    __nv_bfloat16 *d_down = nullptr, *d_forget = nullptr, *d_gain = nullptr, *d_zeta = nullptr, *d_scr = nullptr;
    if (upload(&d_h, h) || upload(&d_m, m) || upload(&d_down, down) || upload(&d_forget, forget) || upload(&d_gain, gain)) return 1;
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(R) * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zeta, static_cast<size_t>(R) * RANK * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_scr, static_cast<size_t>(R) * 2 * C * sizeof(__nv_bfloat16)));
    std::vector<float> ref_o, out_o;
    std::vector<__nv_bfloat16> ref_z, out_z;
    set_rowclass16_override(0);
    launch_loop_gate(d_h, d_m, d_down, d_forget, d_gain, d_zeta, d_out, R, C, RANK, EPS, stream, d_scr);
    if (fetch(ref_o, d_out, static_cast<size_t>(R) * C, stream) || fetch(ref_z, d_zeta, static_cast<size_t>(R) * RANK, stream)) return 1;
    size_t scalar_diff = 0;
    for (int r = 0; r < R; ++r) {
        const std::vector<int> one = {r};
        // switch on: batch kernels, the bits of row r of the 16-row launch
        set_rowclass16_override(1);
        uint64_t c0 = rowclass16_launches();
        CUDA_CHECK(cudaMemsetAsync(d_out, 0xA5, static_cast<size_t>(C) * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_zeta, 0xA5, static_cast<size_t>(RANK) * sizeof(__nv_bfloat16), stream));
        launch_loop_gate(d_h + static_cast<size_t>(r) * C, d_m + static_cast<size_t>(r) * C, d_down, d_forget, d_gain, d_zeta,
                         d_out, 1, C, RANK, EPS, stream, d_scr);
        if (fetch(out_o, d_out, static_cast<size_t>(C), stream) || fetch(out_z, d_zeta, static_cast<size_t>(RANK), stream)) return 1;
        CHECK(rowclass16_launches() == c0 + 1);
        CHECK(rows_match(out_o, ref_o, one, static_cast<size_t>(C)));
        CHECK(rows_match(out_z, ref_z, one, static_cast<size_t>(RANK)));
        // switch off: the scalar kernels (old route; the counter does not move)
        set_rowclass16_override(0);
        c0 = rowclass16_launches();
        launch_loop_gate(d_h + static_cast<size_t>(r) * C, d_m + static_cast<size_t>(r) * C, d_down, d_forget, d_gain, d_zeta,
                         d_out, 1, C, RANK, EPS, stream, d_scr);
        if (fetch(out_o, d_out, static_cast<size_t>(C), stream)) return 1;
        CHECK(rowclass16_launches() == c0);
        for (int c = 0; c < C; ++c) scalar_diff += (std::memcmp(&out_o[static_cast<size_t>(c)], &ref_o[static_cast<size_t>(r) * C + c], 4) != 0);
    }
    // switch on, a shape outside the batch kernels (no scratch buffer): the scalar kernels, no count
    set_rowclass16_override(1);
    const uint64_t c1 = rowclass16_launches();
    launch_loop_gate(d_h, d_m, d_down, d_forget, d_gain, d_zeta, d_out, 1, C, RANK, EPS, stream, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(rowclass16_launches() == c1);
    set_rowclass16_override(-1);
    set_reference_kernels_override(-1);
    cudaFree(d_h); cudaFree(d_m); cudaFree(d_out); cudaFree(d_down); cudaFree(d_forget); cudaFree(d_gain);
    cudaFree(d_zeta); cudaFree(d_scr);
    std::printf("[PASS] loop gate row class: 1-row launches bit-identical to the 16 rows of a 16-row launch (zeta and output) | "
                "switch off: scalar kernels, %zu of %d outputs have other bits\n", scalar_diff, R * C);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// MoE experts (NVFP4 and NF3)
// ---------------------------------------------------------------------------------------------------------
constexpr int kTopK = 8, kM = 1152, kC = 2304;
constexpr float kGateCap = 4.0f, kUpCap = 25.0f;

struct MoeW {
    bool nf3 = false;
    int E = 0;
    uint8_t *c13 = nullptr, *s13 = nullptr, *c2 = nullptr, *s2 = nullptr;      // NVFP4 codes / scales
    float *amax = nullptr, *den = nullptr;
    uint32_t *lo13 = nullptr, *hi13 = nullptr, *lo2 = nullptr, *hi2 = nullptr;   // NF3
    uint8_t *sc13 = nullptr, *sc2 = nullptr;
    float* outer = nullptr;

    int init(Rng& rng, bool is_nf3, int experts) {
        nf3 = is_nf3;
        E = experts;
        const size_t e = static_cast<size_t>(E);
        if (!nf3) {
            std::vector<uint8_t> h13(e * 2 * kM * (kC / 2)), hs13(e * 2 * kM * (kC / 16)), h2(e * kC * (kM / 2)), hs2(e * kC * (kM / 16));
            rand_bytes(rng, h13.data(), h13.size());
            rand_bytes(rng, h2.data(), h2.size());
            for (auto& b : hs13) b = e4m3_mid(rng);
            for (auto& b : hs2) b = e4m3_mid(rng);
            std::vector<float> ha(e), hd(1, 16.0f);
            for (size_t i = 0; i < e; ++i) ha[i] = 0.5f + 0.01f * static_cast<float>(i);
            if (upload(&c13, h13) || upload(&s13, hs13) || upload(&c2, h2) || upload(&s2, hs2) || upload(&amax, ha) || upload(&den, hd)) return 1;
        } else {
            const size_t g13 = e * 2 * kM * (kC / 32), g2 = e * kC * (kM / 32);
            std::vector<uint32_t> hl13(g13 * 2), hh13(g13), hl2(g2 * 2), hh2(g2);
            std::vector<uint8_t> hs13(g13), hs2(g2);
            rand_bytes(rng, hl13.data(), hl13.size() * 4);
            rand_bytes(rng, hh13.data(), hh13.size() * 4);
            rand_bytes(rng, hl2.data(), hl2.size() * 4);
            rand_bytes(rng, hh2.data(), hh2.size() * 4);
            for (auto& b : hs13) b = e4m3_mid(rng);
            for (auto& b : hs2) b = e4m3_mid(rng);
            std::vector<float> ho(e);
            for (size_t i = 0; i < e; ++i) ho[i] = 0.01f + 0.0002f * static_cast<float>(i);
            if (upload(&lo13, hl13) || upload(&hi13, hh13) || upload(&lo2, hl2) || upload(&hi2, hh2) || upload(&sc13, hs13) ||
                upload(&sc2, hs2) || upload(&outer, ho)) return 1;
        }
        return 0;
    }
    void free_all() {
        cudaFree(c13); cudaFree(s13); cudaFree(c2); cudaFree(s2); cudaFree(amax); cudaFree(den);
        cudaFree(lo13); cudaFree(hi13); cudaFree(lo2); cudaFree(hi2); cudaFree(sc13); cudaFree(sc2); cudaFree(outer);
    }
    double bytes_per_expert() const {
        return nf3 ? (2.0 * kM * (kC / 32) * 13.0 + 1.0 * kC * (kM / 32) * 13.0)
                   : (2.0 * kM * (kC / 2 + kC / 16) + 1.0 * kC * (kM / 2 + kM / 16));
    }
    // m16 = true: the m16 kernels (the 16-row class); false: the FP32 verify kernels (today's path below 16 rows)
    void w13(bool m16, const __nv_bfloat16* x, const int32_t* items, const int32_t* icnt, const int32_t* members,
             __nv_bfloat16* act, int max_items, cudaStream_t stream) const {
        if (!nf3 && m16) launch_moe_nvfp4_w13_swiglu_m16(x, items, icnt, members, c13, s13, amax, den, act, max_items, kTopK, kM, kC, kGateCap, kUpCap, stream);
        else if (!nf3) launch_moe_nvfp4_w13_swiglu_verify(x, items, icnt, members, c13, s13, amax, den, act, max_items, kTopK, kM, kC, kGateCap, kUpCap, stream);
        else if (m16) launch_moe_nf3_w13_swiglu_m16(x, items, icnt, members, lo13, hi13, sc13, outer, act, max_items, kTopK, kM, kC, kGateCap, kUpCap, stream);
        else launch_moe_nf3_w13_swiglu_verify(x, items, icnt, members, lo13, hi13, sc13, outer, act, max_items, kTopK, kM, kC, kGateCap, kUpCap, stream);
    }
    void w2(bool m16, const __nv_bfloat16* act, const int32_t* items, const int32_t* icnt, const int32_t* members,
            __nv_bfloat16* out, int max_items, cudaStream_t stream) const {
        if (!nf3 && m16) launch_moe_nvfp4_w2_m16(act, items, icnt, members, c2, s2, amax, den, out, max_items, kC, kM, stream);
        else if (!nf3) launch_moe_nvfp4_w2_verify(act, items, icnt, members, c2, s2, amax, den, out, max_items, kC, kM, stream);
        else if (m16) launch_moe_nf3_w2_m16(act, items, icnt, members, lo2, hi2, sc2, outer, out, max_items, kC, kM, stream);
        else launch_moe_nf3_w2_verify(act, items, icnt, members, lo2, hi2, sc2, outer, out, max_items, kC, kM, stream);
    }
    // The FP32 decode kernels of a 1-row step (today's path for 1 row)
    void decode1(const __nv_bfloat16* x, const int32_t* pick, const float* wts, __nv_bfloat16* act, __nv_bfloat16* w2s,
                 __nv_bfloat16* out, cudaStream_t stream) const {
        if (!nf3) {
            launch_moe_nvfp4_w13_swiglu_decode(x, pick, c13, s13, amax, den, act, kTopK, kM, kC, kGateCap, kUpCap, stream);
            launch_moe_nvfp4_w2_combine_decode(act, pick, wts, c2, s2, amax, den, w2s, out, kTopK, kC, kM, stream);
        } else {
            launch_moe_nf3_w13_swiglu_decode(x, pick, lo13, hi13, sc13, outer, act, kTopK, kM, kC, kGateCap, kUpCap, stream);
            launch_moe_nf3_w2_combine_decode(act, pick, wts, lo2, hi2, sc2, outer, w2s, out, kTopK, kC, kM, stream);
        }
    }
};

struct MoeBufs {
    int32_t *d_pick = nullptr, *d_items = nullptr, *d_members = nullptr, *d_icnt = nullptr;
    float* d_wts = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act_in = nullptr, *d_act = nullptr, *d_w2 = nullptr, *d_out = nullptr;
    size_t act_n = 0, w2_n = 0, out_n = 0;
    int init(int rows, int max_items_cap) {
        act_n = static_cast<size_t>(rows) * kTopK * kM;
        w2_n = static_cast<size_t>(rows) * kTopK * kC;
        out_n = static_cast<size_t>(rows) * kC;
        CUDA_CHECK(cudaMalloc(&d_pick, static_cast<size_t>(rows) * kTopK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_items, 3ULL * static_cast<size_t>(max_items_cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_members, static_cast<size_t>(rows) * kTopK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_icnt, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts, static_cast<size_t>(rows) * kTopK * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(rows) * kC * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_act_in, act_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_act, act_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_w2, w2_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out, out_n * sizeof(__nv_bfloat16)));
        return 0;
    }
    void free_all() {
        cudaFree(d_pick); cudaFree(d_items); cudaFree(d_members); cudaFree(d_icnt); cudaFree(d_wts);
        cudaFree(d_x); cudaFree(d_act_in); cudaFree(d_act); cudaFree(d_w2); cudaFree(d_out);
    }
};

int test_moe(cudaStream_t stream, bool nf3) {
    Rng rng;
    rng.s ^= nf3 ? 0x5555aaaa1234ULL : 0;
    const int E = 16, R = 16;
    MoeW w;
    if (w.init(rng, nf3, E)) return 1;
    MoeBufs b;
    if (b.init(R, 128)) return 1;
    // 16-row round: each row picks 8 of the 16 experts, so each expert item holds rows at many member slots
    std::vector<int32_t> pick16(static_cast<size_t>(R) * kTopK);
    std::vector<float> wts16(pick16.size());
    for (int r = 0; r < R; ++r) {
        const std::vector<int> p = pick_rows(rng, kTopK, E);
        for (int k = 0; k < kTopK; ++k) {
            pick16[static_cast<size_t>(r) * kTopK + k] = p[static_cast<size_t>(k)];
            wts16[static_cast<size_t>(r) * kTopK + k] = rng.next_f32(0.02f, 0.4f);
        }
    }
    const auto x16 = rand_bf(rng, static_cast<size_t>(R) * kC, -0.5f, 0.5f);
    std::vector<__nv_bfloat16> act16, w2_16, out16, act_n, w2_n, out_n, act_v;
    auto run = [&](bool m16, int rows, bool act_from_input) -> int {
        const int max_items = std::min(rows * kTopK, E);
        CUDA_CHECK(cudaMemsetAsync(b.d_act, 0xA5, b.act_n * sizeof(__nv_bfloat16), stream));
        CUDA_CHECK(cudaMemsetAsync(b.d_w2, 0xA5, b.w2_n * sizeof(__nv_bfloat16), stream));
        CUDA_CHECK(cudaMemsetAsync(b.d_out, 0xA5, b.out_n * sizeof(__nv_bfloat16), stream));
        launch_moe_plan(b.d_pick, b.d_items, b.d_members, b.d_icnt, rows, kTopK, E, 16, stream);
        w.w13(m16, b.d_x, b.d_items, b.d_icnt, b.d_members, b.d_act, max_items, stream);
        w.w2(m16, act_from_input ? b.d_act_in : b.d_act, b.d_items, b.d_icnt, b.d_members, b.d_w2, max_items, stream);
        launch_moe_combine_batch(b.d_w2, b.d_pick, b.d_wts, b.d_out, rows, kTopK, kC, stream);
        CUDA_CHECK(cudaGetLastError());
        return 0;
    };
    if (put(b.d_pick, pick16) || put(b.d_wts, wts16) || put(b.d_x, x16)) return 1;
    if (run(true, R, false)) return 1;
    if (fetch(act16, b.d_act, b.act_n, stream) || fetch(w2_16, b.d_w2, b.w2_n, stream) || fetch(out16, b.d_out, b.out_n, stream)) return 1;
    {   // the reference wrote every element (guards against an empty comparison)
        size_t untouched = 0;
        const uint16_t fill = 0xA5A5u;
        for (size_t i = 0; i < b.out_n; ++i) {
            uint16_t v;
            std::memcpy(&v, &out16[i], 2);
            untouched += (v == fill);
        }
        CHECK(untouched < b.out_n / 64);
    }
    int n_cmp = 0;
    size_t v_diff = 0, v_total = 0;
    for (int n = 1; n <= 15; ++n) {
        for (int trial = 0; trial < 2; ++trial) {
            const std::vector<int> perm = pick_rows(rng, n, R);
            // pair p = row * top_k + k: rows of the pick list, of the weights, of act and of the W2 output
            std::vector<int> pair_perm(static_cast<size_t>(n) * kTopK);
            for (int i = 0; i < n; ++i)
                for (int k = 0; k < kTopK; ++k) pair_perm[static_cast<size_t>(i) * kTopK + k] = perm[static_cast<size_t>(i)] * kTopK + k;
            if (put(b.d_pick, gather(pick16, perm, static_cast<size_t>(kTopK))) || put(b.d_wts, gather(wts16, perm, static_cast<size_t>(kTopK))) ||
                put(b.d_x, gather(x16, perm, static_cast<size_t>(kC))) || put(b.d_act_in, gather(act16, pair_perm, static_cast<size_t>(kM)))) return 1;
            if (run(true, n, true)) return 1;
            if (fetch(act_n, b.d_act, b.act_n, stream) || fetch(w2_n, b.d_w2, b.w2_n, stream) || fetch(out_n, b.d_out, b.out_n, stream)) return 1;
            CHECK(rows_match(act_n, act16, pair_perm, static_cast<size_t>(kM)));   // W13 + SwiGLU
            CHECK(rows_match(w2_n, w2_16, pair_perm, static_cast<size_t>(kC)));    // W2
            CHECK(rows_match(out_n, out16, perm, static_cast<size_t>(kC)));        // combine
            n_cmp += 3;
            if (trial == 0 && n >= 2 && n <= 8) {
                // today's path for these rows (FP32 verify kernels): another arithmetic class
                if (run(false, n, true)) return 1;
                if (fetch(act_v, b.d_act, b.act_n, stream)) return 1;
                const size_t cnt = static_cast<size_t>(n) * kTopK * kM;
                v_diff += count_diff(act_v, act_n, cnt);
                v_total += cnt;
            }
        }
    }
    CHECK(v_diff > 0);
    b.free_all();
    w.free_all();
    std::printf("[PASS] MoE %s row class: %d comparisons, launches of 1..15 rows (random row subsets and orders) bit-identical "
                "to the rows of the 16-row round (W13 + SwiGLU, W2, combine) | FP32 verify kernels against the class: %.1f %% "
                "of the activations have other bits\n",
                nf3 ? "NF3" : "NVFP4", n_cmp, 100.0 * static_cast<double>(v_diff) / static_cast<double>(v_total));
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Local (SWA) attention of a single-stream verify launch: launch_attn_k8v4_local_multi with one stream against
// launch_attn_k8v4_prefill (the call that it replaces in ModelRunner::enqueue_48_visits)
// ---------------------------------------------------------------------------------------------------------
constexpr int H = 24, KVH = 8, REXT = 1024, WIN = 1024, QW = H * 128;
constexpr size_t TOK = static_cast<size_t>(KVH) * 144;
constexpr float QK_CLIP = 22.627417f, FLOOR_POS = 8192.0f, ALPHA = 0.1f;

void fill_tokens(Rng& rng, std::vector<uint8_t>& buf, bool peaked) {
    const size_t ntok = buf.size() / TOK;
    rand_bytes(rng, buf.data(), buf.size());
    for (size_t t = 0; t < ntok; ++t) {
        for (int which = 0; which < 2; ++which) {
            uint8_t* sc = buf.data() + t * TOK + (which ? static_cast<size_t>(KVH) * 136 : static_cast<size_t>(KVH) * 64);
            for (int i = 0; i < KVH * 4; ++i) {
                const __half hv = __float2half(peaked ? rng.next_f32(0.05f, 2.0f) : rng.next_f32(0.004f, 0.06f));
                std::memcpy(sc + 2 * i, &hv, 2);
            }
        }
    }
}

struct LocalRig {
    static constexpr int kVisits = 2, kMaxRows = 8;
    __nv_bfloat16 *d_q = nullptr, *d_qs = nullptr, *d_sink = nullptr, *d_gate = nullptr, *d_rel = nullptr;
    __nv_bfloat16* d_out[2] = {};
    uint8_t *d_ring = nullptr, *d_chunk = nullptr;
    DecodeStepMeta* d_meta = nullptr;
    size_t out_n = static_cast<size_t>(kMaxRows) * QW;
    int init(Rng& rng, bool peaked) {
        std::vector<uint8_t> ring(static_cast<size_t>(kVisits) * WIN * TOK), chunk(static_cast<size_t>(kMaxRows) * TOK);
        fill_tokens(rng, ring, peaked);
        fill_tokens(rng, chunk, peaked);
        if (upload(&d_q, rand_bf(rng, out_n, -1.0f, 1.0f)) || upload(&d_qs, rand_bf(rng, QW, 0.5f, 1.5f)) ||
            upload(&d_sink, rand_bf(rng, static_cast<size_t>(kMaxRows) * H, -2.0f, 2.0f)) ||
            upload(&d_gate, rand_bf(rng, out_n, -3.0f, 3.0f)) ||
            upload(&d_rel, rand_bf(rng, static_cast<size_t>(kMaxRows) * H * REXT, -2.0f, 2.0f)) || upload(&d_ring, ring) ||
            upload(&d_chunk, chunk)) return 1;
        CUDA_CHECK(cudaMalloc(&d_meta, sizeof(DecodeStepMeta)));
        for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMalloc(&d_out[k], out_n * sizeof(__nv_bfloat16)));
        return 0;
    }
    void free_all() {
        cudaFree(d_q); cudaFree(d_qs); cudaFree(d_sink); cudaFree(d_gate); cudaFree(d_rel); cudaFree(d_ring);
        cudaFree(d_chunk); cudaFree(d_meta);
        for (int k = 0; k < 2; ++k) cudaFree(d_out[k]);
    }
    // the reference call of the single-stream verify launch
    void launch_prefill(int pos0, int rows, bool use_meta, int visit, int which, cudaStream_t stream) const {
        launch_attn_k8v4_prefill(d_q, d_qs, d_rel, d_sink, d_gate, d_ring, nullptr, d_chunk, d_out[which], pos0, rows, 0, visit,
                                 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, stream, nullptr, 0, 3,
                                 use_meta ? d_meta : nullptr, nullptr);
    }
    // the call with INK4060_SOLO_LOCAL_FAST on (the arguments of ModelRunner::enqueue_48_visits)
    void launch_multi(int pos0, int rows, bool use_meta, int visit, int which, cudaStream_t stream) const {
        AttnLocalMultiArgs la{};
        la.q_raw[0] = d_q;
        la.rel_tab[0] = d_rel;
        la.sink[0] = d_sink;
        la.gate[0] = d_gate;
        la.ring[0] = d_ring;
        la.chunk[0] = d_chunk;
        la.out[0] = d_out[which];
        la.meta[0] = use_meta ? d_meta : nullptr;
        la.pos0[0] = pos0;
        la.rows[0] = rows;
        launch_attn_k8v4_local_multi(la, 1, d_qs, visit, 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
    }
};

int test_local_solo(cudaStream_t stream) {
    Rng rng;
    set_reference_kernels_override(0);
    set_decfix_override(-1);
    const int pos_list[] = {0, 1, 7, 8, 300, 1016, 1020, 1023, 1024, 1025, 2047, 4093, 72000, 74999, 299990};
    int n_cmp = 0, n_one = 0, n_one_multi = 0;
    uint64_t fast = 0;
    std::vector<__nv_bfloat16> o_ref, o_new;
    set_row1_override(0);   // first the layout for all rows; the 1-row layout is compared below
    for (int mode = 0; mode < 2; ++mode) {
        LocalRig rig;
        if (rig.init(rng, mode == 1)) return 1;
        // 3 streams of 1 row each (rows s of the rig buffers; outputs in a buffer of 3 rows for each setting)
        __nv_bfloat16* d_o3[2] = {};
        for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMalloc(&d_o3[k], 3 * static_cast<size_t>(QW) * sizeof(__nv_bfloat16)));
        auto launch3 = [&](int pos0, const int* rows3, int visit, int which) {
            AttnLocalMultiArgs la{};
            for (int s = 0; s < 3; ++s) {
                la.q_raw[s] = rig.d_q + static_cast<size_t>(s) * QW;
                la.rel_tab[s] = rig.d_rel + static_cast<size_t>(s) * H * REXT;
                la.sink[s] = rig.d_sink + static_cast<size_t>(s) * H;
                la.gate[s] = rig.d_gate + static_cast<size_t>(s) * QW;
                la.ring[s] = rig.d_ring;
                la.chunk[s] = rig.d_chunk + static_cast<size_t>(s) * TOK;
                la.out[s] = d_o3[which] + static_cast<size_t>(s) * QW;
                la.meta[s] = nullptr;
                la.pos0[s] = pos0 + 37 * s;
                la.rows[s] = rows3[s];
            }
            launch_attn_k8v4_local_multi(la, 3, rig.d_qs, visit, 8, WIN, H, KVH, REXT, QK_CLIP, FLOOR_POS, ALPHA, 3, stream);
        };
        for (int pos0 : pos_list) {
            for (int rows = 1; rows <= 8; ++rows) {
                const bool use_meta = ((pos0 + rows) & 1) != 0;
                const int visit = rows % LocalRig::kVisits;
                const DecodeStepMeta hm{pos0, pos0 + rows};
                CUDA_CHECK(cudaMemcpy(rig.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice));
                for (int k = 0; k < 2; ++k) CUDA_CHECK(cudaMemsetAsync(rig.d_out[k], 0xA5, rig.out_n * sizeof(__nv_bfloat16), stream));
                rig.launch_prefill(pos0, rows, use_meta, visit, 0, stream);
                const uint64_t f0 = decfix_launches(0);
                rig.launch_multi(pos0, rows, use_meta, visit, 1, stream);
                CUDA_CHECK(cudaGetLastError());
                if (fetch(o_ref, rig.d_out[0], rig.out_n, stream) || fetch(o_new, rig.d_out[1], rig.out_n, stream)) return 1;
                fast += decfix_launches(0) - f0;
                if (std::memcmp(o_ref.data(), o_new.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                    std::fprintf(stderr, "FAIL local attention solo: pos0 %d rows %d meta %d visit %d mode %d: %zu words differ\n",
                                 pos0, rows, use_meta ? 1 : 0, visit, mode, count_diff(o_ref, o_new, rig.out_n));
                    return 1;
                }
                ++n_cmp;
                if (rows <= 2) {
                    // INK4060_ROW1 bit 0. 1 row: the 1-row layout, against the reference kernel (the layout for all
                    // rows gave the same bytes above). 2 rows: the switch does not act and the counter does not move.
                    set_row1_override(kRow1Local);
                    const uint64_t r0 = row1_launches();
                    CUDA_CHECK(cudaMemsetAsync(rig.d_out[1], 0xA5, rig.out_n * sizeof(__nv_bfloat16), stream));
                    rig.launch_multi(pos0, rows, use_meta, visit, 1, stream);
                    CUDA_CHECK(cudaGetLastError());
                    if (fetch(o_new, rig.d_out[1], rig.out_n, stream)) return 1;
                    set_row1_override(0);
                    CHECK(row1_launches() == r0 + (rows == 1 ? 1u : 0u));
                    if (std::memcmp(o_ref.data(), o_new.data(), rig.out_n * sizeof(__nv_bfloat16)) != 0) {
                        std::fprintf(stderr, "FAIL local attention 1-row layout: pos0 %d rows %d meta %d visit %d mode %d: %zu words differ\n",
                                     pos0, rows, use_meta ? 1 : 0, visit, mode, count_diff(o_ref, o_new, rig.out_n));
                        return 1;
                    }
                    n_one += (rows == 1) ? 1 : 0;
                }
            }
            // 3 streams with 1 row each, and with a stream that has no row: the 1-row layout against the layout for all rows
            const int shapes[2][3] = {{1, 1, 1}, {1, 0, 1}};
            for (const auto& rows3 : shapes) {
                std::vector<__nv_bfloat16> o3[2];
                uint64_t took[2] = {};
                for (int k = 0; k < 2; ++k) {
                    set_row1_override(k ? kRow1Local : 0);
                    const uint64_t r0 = row1_launches();
                    CUDA_CHECK(cudaMemsetAsync(d_o3[k], 0xA5, 3 * static_cast<size_t>(QW) * sizeof(__nv_bfloat16), stream));
                    launch3(pos0, rows3, 1, k);
                    CUDA_CHECK(cudaGetLastError());
                    if (fetch(o3[k], d_o3[k], 3 * static_cast<size_t>(QW), stream)) return 1;
                    took[k] = row1_launches() - r0;
                }
                set_row1_override(0);
                CHECK(took[0] == 0 && took[1] == 1);
                if (std::memcmp(o3[0].data(), o3[1].data(), o3[0].size() * sizeof(__nv_bfloat16)) != 0) {
                    std::fprintf(stderr, "FAIL local attention 1-row layout, 3 streams (%d, %d, %d rows): pos0 %d mode %d: %zu words differ\n",
                                 rows3[0], rows3[1], rows3[2], pos0, mode, count_diff(o3[0], o3[1], o3[0].size()));
                    return 1;
                }
                // the launch wrote the rows of the streams that have a row (guards against an empty comparison)
                size_t fill = 0;
                for (size_t i = 0; i < static_cast<size_t>(QW); ++i) {
                    uint16_t w;
                    std::memcpy(&w, &o3[1][i], 2);
                    fill += (w == 0xA5A5u);
                }
                CHECK(fill < static_cast<size_t>(QW) / 64);
                ++n_one_multi;
            }
        }
        {   // switch: the layouts other than wide V2 and the master switch keep their kernels; the counter does not move
            const DecodeStepMeta hm{300, 301};
            CUDA_CHECK(cudaMemcpy(rig.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice));
            set_row1_override(kRow1Local);
            uint64_t r0 = row1_launches();
            set_decfix_local_split(2);
            rig.launch_multi(300, 1, true, 0, 1, stream);
            set_decfix_local_split(-1);
            CHECK(row1_launches() == r0);
            set_reference_kernels_override(1);
            rig.launch_multi(300, 1, true, 0, 1, stream);
            set_reference_kernels_override(0);
            CHECK(row1_launches() == r0);
            set_row1_override(-1);   // the environment value: on unless INK4060_ROW1 has no bit 0
            const char* e1 = std::getenv("INK4060_ROW1");
            rig.launch_multi(300, 1, true, 0, 1, stream);
            CHECK(row1_launches() == r0 + (((e1 ? std::atoi(e1) : kRow1Default) & kRow1Local) ? 1u : 0u));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGetLastError());
            set_row1_override(0);
        }
        for (int k = 0; k < 2; ++k) cudaFree(d_o3[k]);
        rig.free_all();
    }
    set_row1_override(-1);
    set_reference_kernels_override(-1);
    CHECK(n_one == 2 * 15 && n_one_multi == 2 * 15 * 2);
    CHECK(fast > 0);   // the comparison is not reference against reference
    std::printf("[PASS] local attention of a single-stream verify launch: launch_attn_k8v4_local_multi (1 stream) bit-identical "
                "to launch_attn_k8v4_prefill | %d cases (1..8 rows, 15 positions, device and host position, 2 scale ranges), "
                "%llu of them on the decode-round fast kernel | 1-row layout (INK4060_ROW1): %d one-stream cases bit-identical "
                "to the reference kernel, %d launches of 3 streams bit-identical to the layout for all rows\n",
                n_cmp, static_cast<unsigned long long>(fast), n_one, n_one_multi);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Isolated timings (--bench)
// ---------------------------------------------------------------------------------------------------------
struct Timer {
    cudaEvent_t e0{}, e1{};
    cudaStream_t stream;
    explicit Timer(cudaStream_t s) : stream(s) {
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
    }
    ~Timer() {
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    // Mean microseconds for one call of f (queued launches; the GPU runs them back to back).
    template <typename F>
    double us(int warm, int reps, F&& f) {
        for (int i = 0; i < warm; ++i) f();
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return static_cast<double>(ms) * 1000.0 / reps;
    }
};

// rows x 8 picks that use exactly `distinct` experts (ids 0..distinct-1), each row 8 different experts.
std::vector<int32_t> make_picks(Rng& rng, int rows, int distinct) {
    std::vector<int32_t> pick(static_cast<size_t>(rows) * kTopK);
    std::vector<std::vector<int>> rowset(static_cast<size_t>(rows));
    for (int k = 0; k < kTopK; ++k) rowset[0].push_back(k);
    int next = kTopK;
    for (int r = 1; r < rows; ++r) {
        const int share = (distinct - next + (rows - r) - 1) / (rows - r);   // new experts of this row
        for (int k = 0; k < share && next < distinct; ++k) rowset[static_cast<size_t>(r)].push_back(next++);
        while (static_cast<int>(rowset[static_cast<size_t>(r)].size()) < kTopK) {
            const int cand = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(next));
            auto& rs = rowset[static_cast<size_t>(r)];
            if (std::find(rs.begin(), rs.end(), cand) == rs.end()) rs.push_back(cand);
        }
    }
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < kTopK; ++k) pick[static_cast<size_t>(r) * kTopK + k] = rowset[static_cast<size_t>(r)][static_cast<size_t>(k)];
    return pick;
}

int bench(cudaStream_t stream) {
    Rng rng;
    Timer tm(stream);
    set_reference_kernels_override(0);
    const int K = 2304;
    std::printf("[BENCH] isolated launches, eager, queued back to back; us per visit (or per launch); round = visits per round "
                "of the production model (48 visits: 36 NVFP4 + 12 NF3 experts, 40 local attention visits)\n");

    // ---- dense: q/k/v/rel/gate group (16.05 MB per visit), Wo (5.75 MB), unembed (half of the 200,058 rows) ----
    {
        const int Ns[5] = {3072, 1024, 1024, 384, 3072};
        Q6Mat w[5], wo, un;
        for (int i = 0; i < 5; ++i)
            if (w[i].init(rng, Ns[i], K)) return 1;
        if (wo.init(rng, 2304, 3072)) return 1;
        const int UN = 100029;
        if (un.init(rng, UN, K)) return 1;
        __nv_bfloat16 *d_x = nullptr, *d_ob[5] = {};
        float* d_of = nullptr;
        if (upload(&d_x, rand_bf(rng, static_cast<size_t>(16) * 3072, -1.0f, 1.0f))) return 1;
        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaMalloc(&d_ob[i], static_cast<size_t>(16) * 3072 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_of, static_cast<size_t>(16) * UN * sizeof(float)));
        Q6LinearDesc d[5];
        for (int i = 0; i < 5; ++i) d[i] = Q6LinearDesc{d_x, w[i].lo, w[i].hi, w[i].sc, d_ob[i], nullptr, Ns[i]};
        auto calib = [&]() {
            set_rowclass16_override(0);
            return tm.us(20, 200, [&] { launch_gemm_q6_g32_m16_group(d, 5, 16, K, stream); });
        };
        std::printf("[BENCH] calibration (dense group, 16 rows): %.1f us\n", calib());
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
            set_rowclass16_override(0);
            const double g_old = tm.us(10, 100, [&] {
                if (rows >= 9) {
                    launch_gemm_q6_g32_m16_group(d, 5, rows, K, stream);
                } else {
                    for (int i = 0; i < 5; ++i) {
                        if (rows == 1) launch_gemv_q6_g32(d_x, w[i].lo, w[i].hi, w[i].sc, d_ob[i], nullptr, Ns[i], K, stream);
                        else launch_gemv_batch_q6_g32(d_x, w[i].lo, w[i].hi, w[i].sc, d_ob[i], nullptr, rows, Ns[i], K, stream);
                    }
                }
            });
            const double o_old = tm.us(10, 100, [&] {
                if (rows >= 9) launch_gemm_q6_g32_prefill(d_x, wo.lo, wo.hi, wo.sc, d_ob[0], nullptr, rows, wo.N, wo.K, stream);
                else if (rows == 1) launch_gemv_q6_g32(d_x, wo.lo, wo.hi, wo.sc, d_ob[0], nullptr, wo.N, wo.K, stream);
                else launch_gemv_batch_q6_g32(d_x, wo.lo, wo.hi, wo.sc, d_ob[0], nullptr, rows, wo.N, wo.K, stream);
            });
            const double u_old = tm.us(5, 30, [&] {
                if (rows >= 9) launch_gemm_q6_g32_prefill(d_x, un.lo, un.hi, un.sc, nullptr, d_of, rows, UN, K, stream);
                else if (rows == 1) launch_gemv_q6_g32(d_x, un.lo, un.hi, un.sc, nullptr, d_of, UN, K, stream);
                else launch_gemv_batch_q6_g32(d_x, un.lo, un.hi, un.sc, nullptr, d_of, rows, UN, K, stream);
            });
            set_rowclass16_override(1);
            const double g_new = tm.us(10, 100, [&] { launch_gemm_q6_g32_m16_group(d, 5, rows, K, stream); });
            const double o_new = tm.us(10, 100, [&] { launch_gemm_q6_g32_prefill(d_x, wo.lo, wo.hi, wo.sc, d_ob[0], nullptr, rows, wo.N, wo.K, stream); });
            const double u_new = tm.us(5, 30, [&] { launch_gemm_q6_g32_prefill(d_x, un.lo, un.hi, un.sc, nullptr, d_of, rows, UN, K, stream); });
            std::printf("[BENCH] dense rows=%2d | q/k/v/rel/gate today %7.1f us, switch %7.1f us (round x48: %6.3f -> %6.3f ms) | "
                        "Wo today %6.1f, switch %6.1f (x48: %6.3f -> %6.3f ms) | unembed (half) today %7.1f, switch %7.1f "
                        "(full x2: %6.3f -> %6.3f ms)\n",
                        rows, g_old, g_new, g_old * 48e-3, g_new * 48e-3, o_old, o_new, o_old * 48e-3, o_new * 48e-3, u_old, u_new,
                        u_old * 2e-3, u_new * 2e-3);
        }
        std::printf("[BENCH] calibration (dense group, 16 rows): %.1f us\n", calib());
        for (int i = 0; i < 5; ++i) {
            w[i].free_all();
            cudaFree(d_ob[i]);
        }
        wo.free_all();
        un.free_all();
        cudaFree(d_x);
        cudaFree(d_of);
    }

    // ---- MoE: one visit at the measured expert unions of S streams x d rows (d250 window 1, s37.picks) ----
    struct Pt { int streams, rows, u_nvfp4, u_nf3; };
    const Pt pts[] = {{1, 1, 8, 8},   {1, 2, 14, 14}, {1, 3, 18, 18}, {1, 4, 22, 23}, {1, 5, 26, 27}, {1, 6, 29, 30}, {1, 7, 32, 33},
                      {1, 8, 34, 37}, {2, 2, 15, 15}, {2, 4, 24, 24}, {2, 6, 31, 32}, {2, 8, 37, 39}, {3, 3, 20, 21}, {3, 6, 32, 33}};
    for (int f = 0; f < 2; ++f) {
        const bool nf3 = f == 1;
        const int E = 40;
        MoeW w;
        if (w.init(rng, nf3, E)) return 1;
        MoeBufs b;
        if (b.init(8, 128)) return 1;
        if (put(b.d_x, rand_bf(rng, static_cast<size_t>(8) * kC, -0.5f, 0.5f))) return 1;
        std::vector<float> wts(static_cast<size_t>(8) * kTopK, 0.125f);
        if (put(b.d_wts, wts)) return 1;
        for (const Pt& p : pts) {
            const int u = nf3 ? p.u_nf3 : p.u_nvfp4;
            if (put(b.d_pick, make_picks(rng, p.rows, u))) return 1;
            const int max_items = std::min(p.rows * kTopK, 128);
            auto visit = [&](bool m16) {
                launch_moe_plan(b.d_pick, b.d_items, b.d_members, b.d_icnt, p.rows, kTopK, 128, 16, stream);
                w.w13(m16, b.d_x, b.d_items, b.d_icnt, b.d_members, b.d_act, max_items, stream);
                w.w2(m16, b.d_act, b.d_items, b.d_icnt, b.d_members, b.d_w2, max_items, stream);
                launch_moe_combine_batch(b.d_w2, b.d_pick, b.d_wts, b.d_out, p.rows, kTopK, kC, stream);
            };
            const double t_old = (p.rows == 1)
                                     ? tm.us(5, 30, [&] { w.decode1(b.d_x, b.d_pick, b.d_wts, b.d_act, b.d_w2, b.d_out, stream); })
                                     : tm.us(5, 30, [&] { visit(false); });
            const double t_new = tm.us(5, 30, [&] { visit(true); });
            const double mb = u * w.bytes_per_expert() / 1e6;
            const int visits = nf3 ? 12 : 36;
            std::printf("[BENCH] MoE %-5s streams=%d rows=%d experts=%2d (%6.1f MB) | today (FP32 %s) %7.1f us = %5.1f GB/s | m16 %7.1f us "
                        "= %5.1f GB/s | round x%d: %6.3f -> %6.3f ms\n",
                        nf3 ? "NF3" : "NVFP4", p.streams, p.rows, u, mb, p.rows == 1 ? "decode" : "verify", t_old, mb / t_old * 1e3,
                        t_new, mb / t_new * 1e3, visits, t_old * visits * 1e-3, t_new * visits * 1e-3);
        }
        b.free_all();
        w.free_all();
    }

    // ---- local attention of a single-stream verify launch: reference kernel against the fused-round launcher ----
    {
        LocalRig rig;
        if (rig.init(rng, false)) return 1;
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8}) {
            const DecodeStepMeta hm{72000, 72000 + rows};
            CUDA_CHECK(cudaMemcpy(rig.d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice));
            const double t_ref = tm.us(10, 100, [&] { rig.launch_prefill(0, rows, true, 1, 0, stream); });
            const double t_new = tm.us(10, 100, [&] { rig.launch_multi(0, rows, true, 1, 1, stream); });
            std::printf("[BENCH] local attention 1 stream x %d rows, window 1024: reference %7.1f us, fused-round launcher %6.1f us | "
                        "round x40: %6.3f -> %6.3f ms\n", rows, t_ref, t_new, t_ref * 40e-3, t_new * 40e-3);
        }
        rig.free_all();
    }
    set_rowclass16_override(-1);
    set_reference_kernels_override(-1);
    CUDA_CHECK(cudaGetLastError());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    // The switch acts in a decode scope only (ModelRunner opens it for decode launches): this test calls the
    // launchers directly, so the main thread is in the scope for the whole run.
    set_rowclass16_decode_scope(true);
    if (test_switch()) return 1;
    if (test_dense_q6(stream)) return 1;
    if (test_loop_gate(stream)) return 1;
    if (test_moe(stream, false)) return 1;
    if (test_moe(stream, true)) return 1;
    if (test_local_solo(stream)) return 1;
    if (do_bench && bench(stream)) return 1;
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("[PASS] ALL ROW-CLASS TESTS PASSED\n");
    return 0;
}
