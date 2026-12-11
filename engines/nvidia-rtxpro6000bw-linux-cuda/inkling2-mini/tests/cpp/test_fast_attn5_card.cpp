// Card test and isolated benchmark of the attention kernel of the local layers for version 2 of the attention
// numerics (node N8: kernels/fast_nodes_attn5.cuh) on synthetic inputs (no checkpoint).
// One layer application of a local layer (window 1,024, ring of 1,024 slots): `rows` chunk rows at position
// pos0, 24 heads, 8 KV groups. Compiled as CUDA (cmake/n8.cmake).
// Usage: test_fast_attn5_card [--pos0 P] [--rows R] [--reps K] [--shapes LIST] [--abl] [--no-ref] [--seed S] [--special]
//   check  mxn::k_fast_attn3r<0> and the kernel of this node (each shape of LIST, default 0123) against
//          mxk::k_attn_v2, bit for bit (--no-ref: the kernel of this node against k_fast_attn3r). Exit code 1
//          when a value is different.
//   bench  K timed runs after 1 warm-up, one synchronisation per launch, in the order old / new / old. Run it
//          under the exclusive card lock. Lines "bench NAME pos0 rows ms_min ms_median ms_per_chunk_of_40".
//   --abl  the sweeps of the two kernels: stop after sweep 1 and after sweep 2 (wrong output; the split by sweep).
//   --special  an infinity, a NaN and a negative infinity in three keys of the window, a NaN and an infinity in
//          two relative terms.
// Memory: scratch of the reference kernel rows x 24 x 1,056 x 4 B (0.2 GiB at 2,048 rows).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "engine/fast_nodes.hpp"
#include "kernels/ref_kernels.cuh"
#include "kernels/fast_nodes_attn.cuh"
#include "kernels/fast_nodes_attn3.cuh"
#include "kernels/fast_nodes_attn3r.cuh"
#include "engine/fast_nodes_attn5.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, EXT = 1024, WIN = 1024;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(p);
}
// Pseudo-random BF16 values in (-scale, scale) on the device.
__global__ void k_fill5(uint16_t* p, int64_t n, uint64_t seed, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = (static_cast<uint64_t>(i) + seed) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    const float f = (static_cast<float>(static_cast<uint32_t>(x) >> 8) / 8388608.0f - 1.0f) * scale;
    p[i] = f32_to_bf16(f);
}
uint16_t* dev_bf16(size_t n, uint64_t seed, float scale) {
    uint16_t* p = dev<uint16_t>(n);
    k_fill5<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, static_cast<int64_t>(n), seed, scale);
    cu(cudaGetLastError(), "k_fill5");
    return p;
}
void sync(const char* what) {
    cu(cudaDeviceSynchronize(), what);
    cu(cudaGetLastError(), what);
}
template <class F>
double timed_ms(F&& f, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    sync(what);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
struct Stat {
    double mn, med;
};
template <class F>
Stat bench(F&& f, int reps, const char* what) {
    timed_ms(f, what);   // warm-up
    std::vector<double> v;
    for (int r = 0; r < reps; ++r) v.push_back(timed_ms(f, what));
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2]};
}
size_t diffs(const uint16_t* d_a, const std::vector<uint16_t>& want, size_t n) {
    std::vector<uint16_t> h(n);
    cu(cudaMemcpy(h.data(), d_a, n * 2, cudaMemcpyDeviceToHost), "copy out");
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += h[i] != want[i];
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t pos0 = 16384;
    int rows = 2048, reps = 5;
    bool abl = false, no_ref = false, special = false;
    uint64_t seed = 1;
    std::vector<int> shapes = {0, 1, 2, 3};
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--pos0") pos0 = std::atoll(val().c_str());
        else if (k == "--rows") rows = std::atoi(val().c_str());
        else if (k == "--reps") reps = std::atoi(val().c_str());
        else if (k == "--seed") seed = static_cast<uint64_t>(std::atoll(val().c_str()));
        else if (k == "--abl") abl = true;
        else if (k == "--no-ref") no_ref = true;
        else if (k == "--special") special = true;
        else if (k == "--shapes") {
            shapes.clear();
            for (char c : val())
                if (c >= '0' && c < '0' + kA5Shapes) shapes.push_back(c - '0');
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    try {
        const int64_t cap = WIN, maxkeys = WIN + 32;
        const size_t nout = static_cast<size_t>(rows) * H * 128;
        if (reps < 1 || rows < kAttnMinRows || !key_runs_ok(pos0, rows, WIN, cap) || !attn3r_ok(pos0, rows, cap) || !attn5_ok(pos0, rows, WIN, EXT, cap))
            throw std::runtime_error("shape");
        mxk::AttnArgs a{};
        a.q = dev_bf16(nout, seed * 1000 + 1, 4.0f);
        a.rel = dev_bf16(static_cast<size_t>(rows) * H * EXT, seed * 1000 + 2, 2.0f);
        a.gate = dev_bf16(nout, seed * 1000 + 3, 3.0f);
        a.sink = dev_bf16(static_cast<size_t>(rows) * H, seed * 1000 + 4, 3.0f);
        a.kc = dev_bf16(static_cast<size_t>(rows) * KH * 128, seed * 1000 + 5, 1.0f);
        a.vc = dev_bf16(static_cast<size_t>(rows) * KH * 128, seed * 1000 + 6, 2.0f);
        a.kcache = dev_bf16(static_cast<size_t>(cap) * KH * 128, seed * 1000 + 7, 1.0f);
        a.vcache = dev_bf16(static_cast<size_t>(cap) * KH * 128, seed * 1000 + 8, 2.0f);
        a.scratch = no_ref ? nullptr : dev<float>(static_cast<size_t>(rows) * H * maxkeys);
        uint16_t* const o_ref = dev<uint16_t>(nout);
        uint16_t* const o_3r = dev<uint16_t>(nout);
        uint16_t* const o_new = dev<uint16_t>(nout);
        a.pos0 = pos0;
        a.cap = cap;
        a.maxkeys = maxkeys;
        a.window = WIN;
        a.extent = EXT;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(128.0f);
        sync("fill");
        if (special) {
            // Values that are not finite: the helpers of the reference kernel run for these tiles and rows. The
            // check then shows the bits of the device for a NaN.
            auto put = [&](const uint16_t* base, int64_t index, uint16_t v) {
                cu(cudaMemcpy(const_cast<uint16_t*>(base) + index, &v, 2, cudaMemcpyHostToDevice), "special");
            };
            put(a.kcache, (static_cast<int64_t>(37) * KH + 0) * 128 + 5, 0x7f80u);
            put(a.kcache, (static_cast<int64_t>(590) * KH + 0) * 128 + 77, 0x7fc1u);
            put(a.kc, (static_cast<int64_t>(rows / 2) * KH + 3) * 128 + 3, 0xff80u);
            put(a.rel, (static_cast<int64_t>(rows / 3) * H + 7) * EXT + 400, 0x7fc1u);
            put(a.rel, (static_cast<int64_t>(rows / 3 + 1) * H + 8) * EXT + 17, 0x7f80u);
        }
        std::printf("shape pos0 %lld rows %d window %d reps %d seed %llu\n", static_cast<long long>(pos0), rows, WIN, reps,
                    static_cast<unsigned long long>(seed));
        int bad = 0;
        // The present kernel.
        mxk::AttnArgs a3 = a;
        a3.out = o_3r;
        const dim3 grid3(KH, static_cast<unsigned>(attn3_blocks(pos0, rows)));
        auto run3 = [&](int ab) {
            const mxn::FastAttnArgs p3{a3, nullptr, rows, 0, ab};
            mxn::k_fast_attn3r<0><<<grid3, kA3Threads>>>(p3);
        };
        timed_ms([&] { run3(0); }, "attn3r");
        std::vector<uint16_t> want(nout);
        if (!no_ref) {
            mxk::AttnArgs ar = a;
            ar.out = o_ref;
            const double t = timed_ms([&] { mxk::k_attn_v2<<<dim3(H, static_cast<unsigned>(rows)), 128>>>(ar); }, "k_attn_v2");
            cu(cudaMemcpy(want.data(), o_ref, nout * 2, cudaMemcpyDeviceToHost), "copy ref");
            std::printf("reference k_attn_v2 %.1f ms\n", t);
            const size_t d = diffs(o_3r, want, nout);
            std::printf("check attn3r_vs_ref diffs %zu of %zu\n", d, nout);
            bad += d != 0;
        } else {
            cu(cudaMemcpy(want.data(), o_3r, nout * 2, cudaMemcpyDeviceToHost), "copy 3r");
        }
        auto line = [&](const char* name, const Stat& s) {
            std::printf("bench %s %lld %d %.3f %.3f %.2f\n", name, static_cast<long long>(pos0), rows, s.mn, s.med, 40.0 * s.mn);
        };
        const Stat old1 = bench([&] { run3(0); }, reps, "attn3r");
        line("attn3r", old1);
        mxk::AttnArgs an = a;
        an.out = o_new;
        an.scratch = nullptr;
        // One product over the keys that the definition needs (1,024 per row at a position of 1,023 or more).
        double keys = 0.0;
        for (int r = 0; r < rows; ++r) keys += static_cast<double>(std::min<int64_t>(pos0 + r + 1, WIN));
        const double flop = keys * H * 128.0 * 2.0;
        double best = 1e30;
        for (int shape : shapes) {
            const mxn::FastAttn5Args p{an, rows, 0};
            cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
            timed_ms([&] { attn5_run(p, shape); }, "attn5");
            const size_t d = diffs(o_new, want, nout);
            std::printf("check attn5_s%d diffs %zu of %zu\n", shape, d, nout);
            bad += d != 0;
            const Stat s = bench([&] { attn5_run(p, shape); }, reps, "attn5");
            const std::string name = "attn5_s" + std::to_string(shape);
            line(name.c_str(), s);
            std::printf("rate attn5_s%d %.1f TFLOPS of 4 products (peak 467.6), ratio to attn3r %.2f\n", shape, 4.0 * flop / (s.mn * 1e-3) / 1e12,
                        old1.mn / s.mn);
            best = std::min(best, s.mn);
        }
        const Stat old2 = bench([&] { run3(0); }, reps, "attn3r");
        line("attn3r_again", old2);
        if (!shapes.empty())
            std::printf("summary old %.3f / new %.3f / old %.3f ms per application; per chunk of 40: %.2f -> %.2f ms\n", old1.mn, best, old2.mn,
                        40.0 * std::min(old1.mn, old2.mn), 40.0 * best);
        if (abl) {
            // Stops after sweep 1 and after sweep 2 (no output). Sweep n = the time to its stop less the time to the stop before it.
            for (int ab = 1; ab <= 2; ++ab) {
                const Stat s3 = bench([&] { run3(ab); }, reps, "abl attn3r");
                std::printf("abl attn3r stop_after_sweep %d %.3f %.3f\n", ab, s3.mn, s3.med);
                for (int shape : shapes) {
                    const mxn::FastAttn5Args p{an, rows, ab};
                    const Stat s = bench([&] { attn5_run(p, shape); }, reps, "abl attn5");
                    std::printf("abl attn5_s%d stop_after_sweep %d %.3f %.3f\n", shape, ab, s.mn, s.med);
                }
            }
        }
        std::printf("%s\n", bad ? "CARD_TEST_FAIL" : "CARD_TEST_PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 3;
    }
}
