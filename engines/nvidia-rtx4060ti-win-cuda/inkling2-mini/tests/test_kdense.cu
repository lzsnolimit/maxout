// FP32 Q6_G32 row-tile GEMV tests (perf/pw-kdense, INK4060_KDENSE): launches of 1..8 rows of the dense Q6 linears
// (q / k / v / rel / gate, Wo, unembed, drafter linears) must have the bits of gemv_q6_g32_kernel (1 row) and of
// gemv_batch_q6_g32_kernel (2..8 rows) for every output element.
//
//   switch     INK4060_KDENSE mask, override, master switch, counter, layout override and selection, refused requests
//   single     launch_gemv_q6_g32 / launch_gemv_batch_q6_g32 with the path on against off: rows 1..8, every thread
//              layout, shapes of the model and of the drafter, N tails, K with a group tail, bf16 / fp32 outputs
//   group      launch_gemv_q6_rt_group (one launch for the linears of a visit) against separate old launches
//   special    +Inf, NaN, -Inf inputs; negative and zero scales (all suites); guard elements after each output;
//              an x that is not 16 B aligned
//   rows 9..16 launch_gemv_batch_q6_g32 keeps the old kernel
//
//   ink4060_test_kdense            all suites (CTest)
//   ink4060_test_kdense --unembed-full   only the unembed shape of the model in one launch (N = 200,058, K = 2,304;
//                                  CTest kdense_unembed_full; about 390 MiB of device memory)
//   ink4060_test_kdense --bench    adds isolated timings (eager and inside a CUDA graph; weights of 6 visits in
//                                  rotation so that the L2 cache does not hold them; about 360 MiB at the peak)
#include "ink4060_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
    float next_f32(float lo, float hi) { return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xffffffu) / 16777216.0f); }
};

void rand_bytes(Rng& rng, void* p, size_t n) {
    auto* b = static_cast<uint8_t*>(p);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32_t v = rng.next_u32() ^ (rng.next_u32() << 16);
        std::memcpy(b + i, &v, 4);
    }
    for (; i < n; ++i) b[i] = static_cast<uint8_t>(rng.next_u32() & 0xffu);
}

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
        std::vector<__half> hsc(static_cast<size_t>(N) * (K / 32));
        rand_bytes(rng, hlo.data(), hlo.size());
        rand_bytes(rng, hhi.data(), hhi.size());
        for (size_t i = 0; i < hsc.size(); ++i) {   // positive, negative and zero group scales
            const float v = rng.next_f32(0.001f, 0.02f);
            hsc[i] = __float2half(i % 13 == 5 ? 0.0f : (i % 7 == 3 ? -v : v));
        }
        CUDA_CHECK(cudaMalloc(&lo, hlo.size()));
        CUDA_CHECK(cudaMalloc(&hi, hhi.size()));
        CUDA_CHECK(cudaMalloc(&sc, hsc.size() * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(lo, hlo.data(), hlo.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(hi, hhi.data(), hhi.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(sc, hsc.data(), hsc.size() * sizeof(__half), cudaMemcpyHostToDevice));
        return 0;
    }
    void free_all() {
        cudaFree(lo);
        cudaFree(hi);
        cudaFree(sc);
    }
};

// The launches of ModelRunner::launch_linear for 1..8 rows without the row-class switch.
void launch_public(const Q6LinearDesc& d, int rows, int K, cudaStream_t stream) {
    if (rows == 1) launch_gemv_q6_g32(d.x, d.lo4, d.hi2, d.scales, d.out_bf16, d.out_fp32, d.N, K, stream);
    else launch_gemv_batch_q6_g32(d.x, d.lo4, d.hi2, d.scales, d.out_bf16, d.out_fp32, rows, d.N, K, stream);
}

struct Outs {
    std::vector<std::vector<uint16_t>> b;
    std::vector<std::vector<float>> f;
};

constexpr size_t kGuard = 64;   // elements after each output that no launch may write (each output buffer has them)

// Fill value in the outputs and in the guard elements after them.
int clear_outs(const Q6LinearDesc* d, int n, int rows, int fill, cudaStream_t stream) {
    for (int i = 0; i < n; ++i) {
        const size_t on = static_cast<size_t>(rows) * d[i].N + kGuard;
        if (d[i].out_bf16) CUDA_CHECK(cudaMemsetAsync(d[i].out_bf16, fill, on * 2, stream));
        if (d[i].out_fp32) CUDA_CHECK(cudaMemsetAsync(d[i].out_fp32, fill, on * 4, stream));
    }
    return 0;
}

// Copies the outputs to the host; fails when a guard element does not hold the fill value of clear_outs.
int grab(Outs& o, const Q6LinearDesc* d, int n, int rows, int fill, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    o.b.assign(static_cast<size_t>(n), {});
    o.f.assign(static_cast<size_t>(n), {});
    for (int i = 0; i < n; ++i) {
        const size_t on = static_cast<size_t>(rows) * d[i].N;
        uint8_t guard[kGuard * 4];
        if (d[i].out_bf16) {
            o.b[static_cast<size_t>(i)].resize(on);
            CUDA_CHECK(cudaMemcpy(o.b[static_cast<size_t>(i)].data(), d[i].out_bf16, on * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(guard, d[i].out_bf16 + on, kGuard * 2, cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < kGuard * 2; ++k) CHECK(guard[k] == static_cast<uint8_t>(fill));
        }
        if (d[i].out_fp32) {
            o.f[static_cast<size_t>(i)].resize(on);
            CUDA_CHECK(cudaMemcpy(o.f[static_cast<size_t>(i)].data(), d[i].out_fp32, on * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(guard, d[i].out_fp32 + on, kGuard * 4, cudaMemcpyDeviceToHost));
            for (size_t k = 0; k < kGuard * 4; ++k) CHECK(guard[k] == static_cast<uint8_t>(fill));
        }
    }
    return 0;
}

bool same(const Outs& a, const Outs& b, size_t* n_values) {
    for (size_t i = 0; i < a.b.size(); ++i) {
        if (a.b[i].size() != b.b[i].size() || a.f[i].size() != b.f[i].size()) return false;
        if (!a.b[i].empty() && std::memcmp(a.b[i].data(), b.b[i].data(), a.b[i].size() * 2) != 0) return false;
        if (!a.f[i].empty() && std::memcmp(a.f[i].data(), b.f[i].data(), a.f[i].size() * 4) != 0) return false;
        *n_values += a.b[i].size() + a.f[i].size();
    }
    return true;
}

// Old kernels (path off) for the n linears, one launch each.
int run_old(Outs& o, const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream) {
    if (clear_outs(d, n, rows, 0xA5, stream)) return 1;
    set_kdense_override(0);
    const uint64_t c0 = kdense_launches();
    for (int i = 0; i < n; ++i) launch_public(d[i], rows, K, stream);
    CHECK(kdense_launches() == c0);
    set_kdense_override(-1);
    return grab(o, d, n, rows, 0xA5, stream);
}

constexpr int kLayouts = 3;
const int kLayoutNN[kLayouts] = {1, 2, 4};

int test_switch(cudaStream_t stream) {
    Rng rng;
    Q6Mat w;
    if (w.init(rng, 100, 256)) return 1;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(16) * 256);
    for (auto& v : hx) v = __float2bfloat16_rn(rng.next_f32(-1.0f, 1.0f));
    __nv_bfloat16 *d_x = nullptr, *d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_o, static_cast<size_t>(16) * 100 * 2));
    const Q6LinearDesc d{d_x, w.lo, w.hi, w.sc, d_o, nullptr, w.N};
    auto single = [&](int rows) { return launch_gemv_q6_rt(d_x, w.lo, w.hi, w.sc, d_o, nullptr, rows, w.N, w.K, stream); };
    set_reference_kernels_override(0);
    // environment default: both bits on unless INK4060_KDENSE says otherwise
    const char* e = std::getenv("INK4060_KDENSE");
    const int env_mask = e ? std::atoi(e) : (kKdenseSingle | kKdenseGroup);
    set_kdense_override(-1);
    uint64_t c = kdense_launches();
    CHECK(single(4) == ((env_mask & kKdenseSingle) != 0));
    CHECK(launch_gemv_q6_rt_group(&d, 1, 4, w.K, stream) == ((env_mask & kKdenseGroup) != 0));
    CHECK(kdense_launches() == c + ((env_mask & kKdenseSingle) ? 1 : 0) + ((env_mask & kKdenseGroup) ? 1 : 0));
    // override: each bit alone
    set_kdense_override(kKdenseSingle);
    c = kdense_launches();
    CHECK(single(1) && single(8));
    CHECK(!launch_gemv_q6_rt_group(&d, 1, 4, w.K, stream));
    CHECK(kdense_launches() == c + 2);
    set_kdense_override(kKdenseGroup);
    c = kdense_launches();
    CHECK(!single(4));
    CHECK(launch_gemv_q6_rt_group(&d, 1, 4, w.K, stream));
    CHECK(kdense_launches() == c + 1);
    set_kdense_override(0);
    CHECK(!single(4) && !launch_gemv_q6_rt_group(&d, 1, 4, w.K, stream));
    // refused requests launch nothing
    set_kdense_override(kKdenseSingle | kKdenseGroup);
    c = kdense_launches();
    CHECK(!single(0) && !single(9) && !single(16));
    CHECK(!launch_gemv_q6_rt(d_x, w.lo, w.hi, w.sc, d_o, nullptr, 4, 0, w.K, stream));
    CHECK(!launch_gemv_q6_rt(d_x, w.lo, w.hi, w.sc, d_o, nullptr, 4, w.N, 0, stream));
    CHECK(!launch_gemv_q6_rt_group(&d, 0, 4, w.K, stream));
    CHECK(!launch_gemv_q6_rt_group(&d, kQ6GroupMax + 1, 4, w.K, stream));
    CHECK(!launch_gemv_q6_rt_group(&d, 1, 9, w.K, stream));
    CHECK(!launch_gemv_q6_rt_group(&d, 1, 0, w.K, stream));
    CHECK(!launch_gemv_q6_rt_group(&d, 1, 4, 0, stream));
    {
        Q6LinearDesc bad[2] = {d, d};
        bad[1].N = 0;
        CHECK(!launch_gemv_q6_rt_group(bad, 2, 4, w.K, stream));
    }
    CHECK(kdense_launches() == c);
    // master switch
    set_reference_kernels_override(1);
    CHECK(!single(4) && !launch_gemv_q6_rt_group(&d, 1, 4, w.K, stream));
    CHECK(kdense_launches() == c);
    set_reference_kernels_override(0);
    // the public launchers count when the path is on; rows 9..16 keep the old kernel
    c = kdense_launches();
    launch_gemv_q6_g32(d_x, w.lo, w.hi, w.sc, d_o, nullptr, w.N, w.K, stream);
    launch_gemv_batch_q6_g32(d_x, w.lo, w.hi, w.sc, d_o, nullptr, 8, w.N, w.K, stream);
    CHECK(kdense_launches() == c + 2);
    launch_gemv_batch_q6_g32(d_x, w.lo, w.hi, w.sc, d_o, nullptr, 9, w.N, w.K, stream);
    launch_gemv_batch_q6_g32(d_x, w.lo, w.hi, w.sc, d_o, nullptr, 16, w.N, w.K, stream);
    CHECK(kdense_launches() == c + 2);
    // layout override: accepted values only
    CHECK(set_kdense_layout_override(1) && set_kdense_layout_override(2) && set_kdense_layout_override(4));
    CHECK(!set_kdense_layout_override(3) && !set_kdense_layout_override(8) && !set_kdense_layout_override(-1));
    CHECK(set_kdense_layout_override(0));
    // layout selection {outputs, rows, outputs for each thread}: the unembed 4; the linears of a visit 2 (8 rows: 4);
    // Wo and single linears 2 (2 and 3 rows: 1); fewer than 512 outputs 1
    {
        const int cases[12][3] = {{200058, 1, 4}, {16384, 3, 4}, {8576, 8, 4}, {8576, 7, 2}, {8576, 2, 2}, {8192, 1, 2}, {2304, 8, 2},
                                  {2304, 3, 1}, {2304, 2, 1}, {2304, 1, 2}, {512, 4, 2}, {511, 8, 1}};
        for (const auto& cse : cases) CHECK(kdense_select_layout(cse[0], cse[1]) == cse[2]);
    }
    set_kdense_override(-1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_x);
    cudaFree(d_o);
    w.free_all();
    std::printf("[PASS] switch: INK4060_KDENSE mask (environment %d), override, master switch, refused requests, counter, "
                "rows 9..16 on the old kernel, layout override\n", env_mask);
    return 0;
}

int test_bits(cudaStream_t stream, bool big) {
    Rng rng;
    set_reference_kernels_override(0);
    constexpr int KMAX = 9216;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(16) * KMAX + 64);
    for (auto& v : hx) v = __float2bfloat16_rn(rng.next_f32(-1.0f, 1.0f));
    // values that make exact cancellation, zeros and large magnitudes
    for (size_t i = 0; i < hx.size(); i += 97) hx[i] = __float2bfloat16_rn(0.0f);
    for (size_t i = 5; i < hx.size(); i += 131) hx[i] = __float2bfloat16_rn(-0.0f);
    for (size_t i = 11; i < hx.size(); i += 257) hx[i] = __float2bfloat16_rn(3.0e4f);
    __nv_bfloat16 *d_x = nullptr, *d_ob[kQ6GroupMax] = {};
    float* d_of[kQ6GroupMax] = {};
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    const int NMAX = big ? 100029 : 16640;
    CUDA_CHECK(cudaMalloc(&d_ob[0], (static_cast<size_t>(8) * NMAX + kGuard) * 2));
    CUDA_CHECK(cudaMalloc(&d_of[0], (static_cast<size_t>(8) * NMAX + kGuard) * 4));
    for (int i = 1; i < kQ6GroupMax; ++i) {
        CUDA_CHECK(cudaMalloc(&d_ob[i], (static_cast<size_t>(8) * 3072 + kGuard) * 2));
        CUDA_CHECK(cudaMalloc(&d_of[i], (static_cast<size_t>(8) * 3072 + kGuard) * 4));
    }

    // ---- single launches: {N, K}. Model: q / gate 3072, k / v 1024, rel 384 (K 2304), Wo 2304 x 3072, the unembed
    // class (N > 16384; --bench: half of the real 200,058 rows). Drafter: gate / up 9216 x 2304, down 2304 x 9216.
    // Tails: N 1, 37, 1000 (N % 4, N % 16), K 2272 (71 groups: lanes with 9 and 8 groups), K 96 (3 groups: lanes
    // without a group), K 32 (1 group). K is a multiple of 32, as in
    // the weight files (the old kernels load 16 bytes at lo4 + row * K / 2).
    {
        std::vector<std::pair<int, int>> shapes = {{3072, 2304}, {1024, 2304}, {384, 2304}, {2304, 3072}, {16640, 2304}, {9216, 2304},
                                                   {2304, 9216}, {1, 2304}, {37, 3072}, {1000, 2304}, {200, 2272}, {67, 96}, {5, 32}};
        if (big) shapes.push_back({100029, 2304});
        size_t n_values = 0;
        int n_cmp = 0;
        for (const auto& sh : shapes) {
            Q6Mat w;
            if (w.init(rng, sh.first, sh.second)) return 1;
            const bool heavy = static_cast<size_t>(w.N) * w.K > (size_t{1} << 27);
            for (int rows = 1; rows <= 8; ++rows) {
                if (heavy && rows != 1 && rows != 5 && rows != 8) continue;
                for (int outs = 0; outs < 3; ++outs) {   // both outputs, bf16 only, fp32 only (x with an offset)
                    if (heavy && outs != 2) continue;
                    const Q6LinearDesc d{d_x + (outs == 2 ? 64 : 0), w.lo, w.hi, w.sc, outs == 2 ? nullptr : d_ob[0],
                                         outs == 1 ? nullptr : d_of[0], w.N};
                    Outs ref;
                    if (run_old(ref, &d, 1, rows, w.K, stream)) return 1;
                    for (int lay = -1; lay < kLayouts; ++lay) {   // -1: the layout that the launcher selects
                        if (heavy && lay >= 0) continue;
                        CHECK(set_kdense_layout_override(lay < 0 ? 0 : kLayoutNN[lay]));
                        set_kdense_override(kKdenseSingle);
                        if (clear_outs(&d, 1, rows, 0x5A, stream)) return 1;
                        const uint64_t c0 = kdense_launches();
                        launch_public(d, rows, w.K, stream);
                        CHECK(kdense_launches() == c0 + 1);
                        Outs got;
                        if (grab(got, &d, 1, rows, 0x5A, stream)) return 1;
                        if (!same(ref, got, &n_values)) {
                            std::fprintf(stderr, "FAIL single: N=%d K=%d rows=%d outs=%d layout=%d\n", w.N, w.K, rows, outs, lay);
                            return 1;
                        }
                        ++n_cmp;
                    }
                }
            }
            w.free_all();
        }
        set_kdense_layout_override(0);
        set_kdense_override(-1);
        std::printf("[PASS] single launches: %d comparisons, %zu values bit-identical to the old kernels (rows 1..8, %zu shapes, "
                    "3 layouts + the selected one)\n", n_cmp, n_values, shapes.size());
    }

    // ---- inputs with +Inf, NaN and -Inf (rows 2, 4, 6), and an x that is not 16 B aligned (1 row: the path refuses
    // it and the public launcher runs the 1-row kernel) ----
    {
        std::vector<__nv_bfloat16> hy(hx.begin(), hx.begin() + 8 * 2304);
        const uint16_t special[3] = {0x7f80, 0x7fc1, 0xff80};
        for (int k = 0; k < 3; ++k) std::memcpy(&hy[static_cast<size_t>(2 + 2 * k) * 2304 + 37 + 600 * k], &special[k], 2);
        __nv_bfloat16* d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_y, hy.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_y, hy.data(), hy.size() * 2, cudaMemcpyHostToDevice));
        Q6Mat w;
        if (w.init(rng, 1000, 2304)) return 1;
        size_t n_values = 0;
        const Q6LinearDesc d{d_y, w.lo, w.hi, w.sc, d_ob[0], d_of[0], w.N};
        Outs ref;
        if (run_old(ref, &d, 1, 8, w.K, stream)) return 1;
        size_t n_nan = 0;
        for (float v : ref.f[0]) n_nan += (v != v) ? 1 : 0;
        CHECK(n_nan >= 1000 && n_nan < 8000);   // the row with a NaN and the outputs with 0 x Inf, not all rows
        for (int lay = 0; lay < kLayouts; ++lay) {
            CHECK(set_kdense_layout_override(kLayoutNN[lay]));
            set_kdense_override(kKdenseSingle);
            if (clear_outs(&d, 1, 8, 0x5A, stream)) return 1;
            launch_public(d, 8, w.K, stream);
            Outs got;
            if (grab(got, &d, 1, 8, 0x5A, stream)) return 1;
            CHECK(same(ref, got, &n_values));
        }
        set_kdense_layout_override(0);
        const Q6LinearDesc du{d_x + 1, w.lo, w.hi, w.sc, d_ob[0], d_of[0], w.N};
        Outs ref1, got1;
        if (run_old(ref1, &du, 1, 1, w.K, stream)) return 1;
        set_kdense_override(kKdenseSingle | kKdenseGroup);
        const uint64_t c0 = kdense_launches();
        CHECK(!launch_gemv_q6_rt(du.x, w.lo, w.hi, w.sc, d_ob[0], d_of[0], 1, w.N, w.K, stream));
        CHECK(!launch_gemv_q6_rt_group(&du, 1, 1, w.K, stream));
        if (clear_outs(&du, 1, 1, 0x5A, stream)) return 1;
        launch_public(du, 1, w.K, stream);
        CHECK(kdense_launches() == c0);
        if (grab(got1, &du, 1, 1, 0x5A, stream)) return 1;
        CHECK(same(ref1, got1, &n_values));
        set_kdense_override(-1);
        cudaFree(d_y);
        w.free_all();
        std::printf("[PASS] special inputs: +Inf / NaN / -Inf in x (%zu NaN outputs), 3 layouts; unaligned x with 1 row keeps the "
                    "1-row kernel; %zu values\n", n_nan, n_values);
    }

    // ---- grouped launch: the 5 linears of a visit (different x for k / v), then groups of 1..6 with tails ----
    {
        size_t n_values = 0;
        int n_cmp = 0;
        const int sets[4][kQ6GroupMax] = {{3072, 1024, 1024, 384, 3072, 0}, {5, 1, 37, 1000, 2, 3}, {384, 0, 0, 0, 0, 0}, {16, 16, 0, 0, 0, 0}};
        const int set_n[4] = {5, 6, 1, 2};
        for (int K : {2304, 2272}) {
            for (int si = 0; si < 4; ++si) {
                const int n = set_n[si];
                Q6Mat w[kQ6GroupMax];
                Q6LinearDesc d[kQ6GroupMax];
                for (int i = 0; i < n; ++i) {
                    if (w[i].init(rng, sets[si][i], K)) return 1;
                    d[i] = Q6LinearDesc{d_x + (i == 1 || i == 2 ? 4 * KMAX : 0), w[i].lo, w[i].hi, w[i].sc, (i % 3 == 2) ? nullptr : d_ob[i],
                                        (i % 3 == 1) ? nullptr : d_of[i], w[i].N};
                }
                for (int rows = 1; rows <= 8; ++rows) {
                    Outs ref;
                    if (run_old(ref, d, n, rows, K, stream)) return 1;
                    for (int lay = -1; lay < kLayouts; ++lay) {
                        CHECK(set_kdense_layout_override(lay < 0 ? 0 : kLayoutNN[lay]));
                        set_kdense_override(kKdenseGroup);
                        if (clear_outs(d, n, rows, 0x5A, stream)) return 1;
                        const uint64_t c0 = kdense_launches();
                        CHECK(launch_gemv_q6_rt_group(d, n, rows, K, stream));
                        CHECK(kdense_launches() == c0 + 1);
                        Outs got;
                        if (grab(got, d, n, rows, 0x5A, stream)) return 1;
                        if (!same(ref, got, &n_values)) {
                            std::fprintf(stderr, "FAIL group: set=%d K=%d rows=%d layout=%d\n", si, K, rows, lay);
                            return 1;
                        }
                        ++n_cmp;
                    }
                }
                for (int i = 0; i < n; ++i) w[i].free_all();
            }
        }
        set_kdense_layout_override(0);
        set_kdense_override(-1);
        std::printf("[PASS] grouped launch: %d comparisons, %zu values bit-identical to separate old launches (rows 1..8, groups of "
                    "1, 2, 5, 6 linears, K 2304 and 2272)\n", n_cmp, n_values);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_x);
    for (int i = 0; i < kQ6GroupMax; ++i) {
        cudaFree(d_ob[i]);
        cudaFree(d_of[i]);
    }
    return 0;
}

// The unembed of the model in one launch: N = 200,058 outputs (N % 4 == 2: the last thread of the 4-output layout
// has a tail), K = 2,304. Rows 1..8, the fp32-only output of the model and both outputs, the selected layout and
// each override. About 375 MiB of weights; the suite has its own CTest entry so that the default suite stays small.
int test_unembed_full(cudaStream_t stream) {
    Rng rng;
    rng.s = 0x9e3779b97f4a7c15ULL;
    set_reference_kernels_override(0);
    constexpr int N = 200058, K = 2304;
    std::vector<__nv_bfloat16> hx(static_cast<size_t>(8) * K + 64);
    for (auto& v : hx) v = __float2bfloat16_rn(rng.next_f32(-1.0f, 1.0f));
    for (size_t i = 0; i < hx.size(); i += 97) hx[i] = __float2bfloat16_rn(0.0f);
    for (size_t i = 11; i < hx.size(); i += 257) hx[i] = __float2bfloat16_rn(3.0e4f);
    __nv_bfloat16 *d_x = nullptr, *d_ob = nullptr;
    float* d_of = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
    CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_ob, (static_cast<size_t>(8) * N + kGuard) * 2));
    CUDA_CHECK(cudaMalloc(&d_of, (static_cast<size_t>(8) * N + kGuard) * 4));
    Q6Mat w;
    if (w.init(rng, N, K)) return 1;
    CHECK(kdense_select_layout(N, 1) == 4 && kdense_select_layout(N, 8) == 4);
    size_t n_values = 0;
    int n_cmp = 0;
    for (int rows = 1; rows <= 8; ++rows) {
        for (int outs = 0; outs < 2; ++outs) {   // 0: fp32 only (the model; x with an offset), 1: bf16 and fp32
            const Q6LinearDesc d{d_x + (outs == 0 ? 64 : 0), w.lo, w.hi, w.sc, outs == 0 ? nullptr : d_ob, d_of, w.N};
            Outs ref;
            if (run_old(ref, &d, 1, rows, K, stream)) return 1;
            for (int lay = -1; lay < kLayouts; ++lay) {   // -1: the layout that the launcher selects
                CHECK(set_kdense_layout_override(lay < 0 ? 0 : kLayoutNN[lay]));
                set_kdense_override(kKdenseSingle);
                if (clear_outs(&d, 1, rows, 0x5A, stream)) return 1;
                const uint64_t c0 = kdense_launches();
                launch_public(d, rows, K, stream);
                CHECK(kdense_launches() == c0 + 1);
                Outs got;
                if (grab(got, &d, 1, rows, 0x5A, stream)) return 1;
                if (!same(ref, got, &n_values)) {
                    std::fprintf(stderr, "FAIL unembed: N=%d K=%d rows=%d outs=%d layout=%d\n", N, K, rows, outs, lay);
                    return 1;
                }
                ++n_cmp;
            }
        }
    }
    // the outputs are not one constant: the last output of the last row differs from the first output of the first row
    {
        const Q6LinearDesc d{d_x, w.lo, w.hi, w.sc, nullptr, d_of, w.N};
        Outs ref;
        if (run_old(ref, &d, 1, 8, K, stream)) return 1;
        CHECK(ref.f[0].size() == static_cast<size_t>(8) * N);
        size_t n_distinct = 0;
        for (size_t i = 1; i < ref.f[0].size(); ++i) n_distinct += (ref.f[0][i] != ref.f[0][i - 1]) ? 1 : 0;
        CHECK(n_distinct > ref.f[0].size() / 2);
    }
    set_kdense_layout_override(0);
    set_kdense_override(-1);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_x);
    cudaFree(d_ob);
    cudaFree(d_of);
    w.free_all();
    std::printf("[PASS] unembed in one launch: N=%d K=%d, %d comparisons, %zu values bit-identical to the old kernels (rows 1..8, "
                "fp32 only and both outputs, 3 layouts + the selected one)\n", N, K, n_cmp, n_values);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Isolated timings (--bench)
// ---------------------------------------------------------------------------------------------------------
struct Stat {
    double mn, med;
};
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
    template <typename F>
    double once(int reps, F&& f) {
        cudaEventRecord(e0, stream);
        for (int i = 0; i < reps; ++i) f(i);
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return static_cast<double>(ms) * 1000.0 / reps;
    }
    // eager: queued launches, f(i) = the launches of visit i; minimum and median of 5 repeats (us for each call)
    template <typename F>
    Stat us(int warm, int reps, F&& f) {
        for (int i = 0; i < warm; ++i) f(i);
        cudaStreamSynchronize(stream);
        double t[5];
        for (double& v : t) v = once(reps, f);
        std::sort(t, t + 5);
        return Stat{t[0], t[2]};
    }
    // `per` calls of f in one CUDA graph, the graph launched `launches` times
    template <typename F>
    Stat graph_us(int per, int launches, F&& f) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return Stat{-1.0, -1.0};
        for (int i = 0; i < per; ++i) f(i);
        if (cudaStreamEndCapture(stream, &g) != cudaSuccess) return Stat{-1.0, -1.0};
        if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) return Stat{-1.0, -1.0};
        cudaGraphLaunch(ge, stream);
        cudaStreamSynchronize(stream);
        double t[5];
        for (double& v : t) v = once(launches, [&](int) { cudaGraphLaunch(ge, stream); }) / per;
        std::sort(t, t + 5);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return Stat{t[0], t[2]};
    }
};

int bench(cudaStream_t stream) {
    Rng rng;
    Timer tm(stream);
    set_reference_kernels_override(0);
    set_rowclass16_decode_scope(true);   // for the timings of the tensor-core class (INK4060_ROWCLASS16, other bits)
    const int K = 2304, V = 6, VW = 12;
    const int Ns[5] = {3072, 1024, 1024, 384, 3072};
    __nv_bfloat16 *d_x = nullptr, *d_ob[5] = {};
    float* d_of = nullptr;
    {
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(16) * 3072);
        for (auto& v : hx) v = __float2bfloat16_rn(rng.next_f32(-1.0f, 1.0f));
        CUDA_CHECK(cudaMalloc(&d_x, hx.size() * 2));
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaMalloc(&d_ob[i], static_cast<size_t>(16) * 3072 * 2));
    const int UN = 100029;
    CUDA_CHECK(cudaMalloc(&d_of, static_cast<size_t>(16) * UN * 4));
    std::vector<Q6Mat> gw(static_cast<size_t>(V) * 5), wo(static_cast<size_t>(VW));
    for (auto& m : gw)
        if (m.init(rng, Ns[(&m - gw.data()) % 5], K)) return 1;
    for (auto& m : wo)
        if (m.init(rng, 2304, 3072)) return 1;
    auto gdesc = [&](int v, Q6LinearDesc* d) {
        for (int i = 0; i < 5; ++i) {
            const Q6Mat& m = gw[static_cast<size_t>(v * 5 + i)];
            d[i] = Q6LinearDesc{d_x + (i == 1 || i == 2 ? 2304 : 0), m.lo, m.hi, m.sc, d_ob[i], nullptr, Ns[i]};
        }
    };
    // what ModelRunner::launch_linears does for 1..8 rows (the grouped launch, else one launch for each linear)
    auto group = [&](int rows) {
        return [&, rows](int it) {
            Q6LinearDesc d[5];
            gdesc(it % V, d);
            if (launch_gemv_q6_rt_group(d, 5, rows, K, stream)) return;
            for (int i = 0; i < 5; ++i) launch_public(d[i], rows, K, stream);
        };
    };
    auto wof = [&](int rows) {
        return [&, rows](int it) {
            const Q6Mat& m = wo[static_cast<size_t>(it % VW)];
            launch_public(Q6LinearDesc{d_x, m.lo, m.hi, m.sc, d_ob[0], nullptr, m.N}, rows, m.K, stream);
        };
    };
    auto m16g = [&](int rows) {
        return [&, rows](int it) {
            Q6LinearDesc d[5];
            gdesc(it % V, d);
            launch_gemm_q6_g32_m16_group(d, 5, rows, K, stream);
        };
    };
    auto m16o = [&](int rows) {
        return [&, rows](int it) {
            const Q6Mat& m = wo[static_cast<size_t>(it % VW)];
            launch_gemm_q6_g32_prefill(d_x, m.lo, m.hi, m.sc, d_ob[0], nullptr, rows, m.N, m.K, stream);
        };
    };
    set_kdense_override(0);
    for (int k = 0; k < 40; ++k) (void)tm.once(V * 20, group(8));   // warm-up, about 2 s (SM clock)
    auto calib = [&]() {
        const Stat c = tm.us(V, V * 20, m16g(16));
        std::printf("[BENCH] calibration (tensor-core group, 16 rows): %.1f / %.1f us\n", c.mn, c.med);
    };
    std::printf("[BENCH] isolated; weights of %d visits in rotation (group %.0f MB, Wo %d x 5.75 MB); us for each visit, minimum / "
                "median of 5 repeats; old = INK4060_KDENSE=0, new = default, class = INK4060_ROWCLASS16 kernels (other bits)\n",
                V, V * 16.05, VW);
    calib();
    for (int rows = 1; rows <= 8; ++rows) {
        for (int mode = 0; mode < 2; ++mode) {
            auto t = [&](auto&& f, int n) { return mode ? tm.graph_us(n * 4, 5, f) : tm.us(n, n * 10, f); };
            set_kdense_override(0);
            const Stat g0 = t(group(rows), V), o0 = t(wof(rows), VW);
            set_kdense_override(kKdenseSingle);
            const Stat g1 = t(group(rows), V);
            set_kdense_override(kKdenseSingle | kKdenseGroup);
            const Stat g2 = t(group(rows), V), o2 = t(wof(rows), VW);
            set_kdense_override(0);
            set_rowclass16_override(1);
            const Stat gc = t(m16g(rows), V), oc = t(m16o(rows), VW);
            set_rowclass16_override(0);
            std::printf("[BENCH] %s rows=%d | q/k/v/rel/gate old %.1f/%.1f, new separate %.1f/%.1f, new grouped %.1f/%.1f, class "
                        "%.1f/%.1f | Wo old %.1f/%.1f, new %.1f/%.1f, class %.1f/%.1f\n",
                        mode ? "graph" : "eager", rows, g0.mn, g0.med, g1.mn, g1.med, g2.mn, g2.med, gc.mn, gc.med, o0.mn, o0.med, o2.mn,
                        o2.med, oc.mn, oc.med);
            std::fflush(stdout);
        }
    }
    // layout sweep (the launcher's choice is kdense_select_layout): graph mode, minimum of 5
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8}) {
        std::printf("[BENCH] graph rows=%d, outputs for each thread: ", rows);
        for (int lay = 0; lay < kLayouts; ++lay) {
            set_kdense_layout_override(kLayoutNN[lay]);
            set_kdense_override(kKdenseSingle | kKdenseGroup);
            const Stat g = tm.graph_us(V * 4, 5, group(rows)), o = tm.graph_us(VW * 4, 5, wof(rows));
            std::printf(" %d: group %.1f Wo %.1f |", kLayoutNN[lay], g.mn, o.mn);
        }
        set_kdense_layout_override(0);
        std::printf("\n");
        std::fflush(stdout);
    }
    calib();
    for (auto& m : gw) m.free_all();
    for (auto& m : wo) m.free_all();
    {
        Q6Mat un;
        if (un.init(rng, UN, K)) return 1;
        const Q6LinearDesc d{d_x, un.lo, un.hi, un.sc, nullptr, d_of, UN};
        for (int rows = 1; rows <= 8; ++rows) {
            set_kdense_override(0);
            const Stat u0 = tm.us(2, 6, [&](int) { launch_public(d, rows, K, stream); });
            set_kdense_override(kKdenseSingle);
            const Stat u1 = tm.us(2, 6, [&](int) { launch_public(d, rows, K, stream); });
            set_kdense_override(0);
            set_rowclass16_override(1);
            const Stat uc = tm.us(2, 6, [&](int) { launch_gemm_q6_g32_prefill(d_x, un.lo, un.hi, un.sc, nullptr, d_of, rows, UN, K, stream); });
            set_rowclass16_override(0);
            std::printf("[BENCH] eager rows=%d | unembed, half (N %d) old %.0f/%.0f, new %.0f/%.0f, class %.0f/%.0f us\n", rows, UN, u0.mn,
                        u0.med, u1.mn, u1.med, uc.mn, uc.med);
            std::fflush(stdout);
        }
        un.free_all();
    }
    // the two launches after the unembed (not changed by this path): softcap of rows x 200,058 logits, top-1 for each row
    {
        const int VOC = 2 * UN;
        float* d_val = nullptr;
        int32_t* d_id = nullptr;
        CUDA_CHECK(cudaMalloc(&d_val, 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_id, 16 * sizeof(int32_t)));
        for (int rows : {1, 4, 5, 8}) {
            const Stat sc = tm.us(3, 20, [&](int) { launch_softcap_fp32(d_of, static_cast<int64_t>(rows) * VOC, 30.0f, stream); });
            const Stat t1 = tm.us(3, 20, [&](int) { launch_top1_fp32(d_of, VOC, VOC, rows, d_val, d_id, stream); });
            std::printf("[BENCH] eager rows=%d | softcap %.1f/%.1f us | top-1 %.1f/%.1f us\n", rows, sc.mn, sc.med, t1.mn, t1.med);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_val);
        cudaFree(d_id);
    }
    set_kdense_override(-1);
    set_rowclass16_decode_scope(false);
    cudaFree(d_x);
    for (int i = 0; i < 5; ++i) cudaFree(d_ob[i]);
    cudaFree(d_of);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, unembed_full = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        if (std::string(argv[i]) == "--unembed-full") unembed_full = true;
    }
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    if (unembed_full) {
        if (test_unembed_full(stream)) return 1;
        cudaStreamDestroy(stream);
        std::printf("KDENSE UNEMBED TEST PASSED\n");
        return 0;
    }
    if (test_switch(stream)) return 1;
    if (test_bits(stream, do_bench)) return 1;
    if (do_bench && bench(stream)) return 1;
    cudaStreamDestroy(stream);
    std::printf("ALL KDENSE TESTS PASSED\n");
    return 0;
}
