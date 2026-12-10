// Card test and isolated benchmark of the far-key attention kernels of version 2 of the attention numerics
// (node N7: kernels/fast_nodes_attn4.cuh, kernels/fast_nodes_attn4n.cuh) on synthetic inputs (no checkpoint).
// One layer application of a global layer: `rows` chunk rows at position pos0, 24 heads, 8 KV groups.
// Compiled as CUDA (cmake/n7.cmake).
// Usage: test_fast_attn4_card [--pos0 P] [--rows R] [--reps K] [--variants LIST] [--nfar N] [--abl] [--no-ref] [--seed S] [--special]
//   check  the six launches (each shape of LIST, default 0,1,2,3) and mxn::k_fast_attn3r<0> against
//          mxk::k_attn_v2, bit for bit (--no-ref: against k_fast_attn3r). Exit code 1 when a value is different.
//   bench  K timed runs after 1 warm-up, one synchronisation per launch. Run it under the exclusive card lock.
//          Lines "bench NAME pos0 rows nfar ms_min ms_median". The far kernels also as
//          "far NAME ms_min ms_per_1000_keys_8_applications TFLOPS_of_its_products".
//   --abl  the far kernels of the first shape of LIST with parts left out (wrong output; the limiting-factor split).
//   --special  an infinity, a NaN and a negative infinity in three far keys (KV groups 0 and 3).
// Memory: scratch of the reference kernel rows x 24 x (P + rows) x 4 B (3.8 GiB at P = 17,408).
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
#include "engine/fast_nodes_attn4.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, EXT = 1024;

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
__global__ void k_fill(uint16_t* p, int64_t n, uint64_t seed, float scale) {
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
    k_fill<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, static_cast<int64_t>(n), seed, scale);
    cu(cudaGetLastError(), "k_fill");
    return p;
}
// Start values of the near kernel when there is no far part.
__global__ void k_start(float* ms, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ms[2 * i] = -INFINITY;
    ms[2 * i + 1] = 0.0f;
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
Stat stat(std::vector<double> v) {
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
    int64_t pos0 = 17408, nfar_arg = -1;
    int rows = 2048, reps = 3;
    bool abl = false, no_ref = false, special = false;
    uint64_t seed = 1;
    std::vector<int> variants = {0, 1, 2, 3, 4};
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--pos0") pos0 = std::atoll(val().c_str());
        else if (k == "--rows") rows = std::atoi(val().c_str());
        else if (k == "--reps") reps = std::atoi(val().c_str());
        else if (k == "--nfar") nfar_arg = std::atoll(val().c_str());
        else if (k == "--seed") seed = static_cast<uint64_t>(std::atoll(val().c_str()));
        else if (k == "--abl") abl = true;
        else if (k == "--no-ref") no_ref = true;
        else if (k == "--special") special = true;
        else if (k == "--variants") {
            variants.clear();
            for (char c : val())
                if (c >= '0' && c < '0' + kA4Variants) variants.push_back(c - '0');
        } else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    try {
        const int64_t cap = pos0 + rows, maxkeys = (pos0 + rows + 3) / 4 * 4;
        const int64_t nfar = nfar_arg >= 0 ? nfar_arg : attn4_far_keys(pos0, 0, EXT);   // shape 4 has its own count below
        const size_t nout = static_cast<size_t>(rows) * H * 128;
        if (rows < kAttnMinRows || !key_runs_ok(pos0, rows, 0, cap) || !attn3r_ok(pos0, rows, cap)) throw std::runtime_error("shape");
        if (nfar > 0 && (!attn4_ok(pos0, rows, cap, nfar) || nfar > pos0 - EXT + 1)) throw std::runtime_error("far key count");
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
        float* const ms = dev<float>(2 * static_cast<size_t>(rows) * H);
        float* const oacc = dev<float>(nout);
        a.pos0 = pos0;
        a.cap = cap;
        a.maxkeys = maxkeys;
        a.window = 0;
        a.extent = EXT;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(128.0f);
        sync("fill");
        if (special) {
            // Values that are not finite in three far keys of KV group 0 and group 3: the helpers of the reference
            // kernel run for these tiles and rows. The check then shows the bits of the device for a NaN.
            auto put = [&](int64_t key, int g, int dim, uint16_t v) {
                cu(cudaMemcpy(const_cast<uint16_t*>(a.kcache) + (key * KH + g) * 128 + dim, &v, 2, cudaMemcpyHostToDevice), "special");
            };
            put(37, 0, 5, 0x7f80u);
            put(90, 0, 77, 0x7fc1u);
            put(91, 3, 3, 0xff80u);
        }
        std::printf("shape pos0 %lld rows %d nfar %lld reps %d seed %llu\n", static_cast<long long>(pos0), rows, static_cast<long long>(nfar), reps,
                    static_cast<unsigned long long>(seed));
        int bad = 0;
        // The present kernel.
        mxk::AttnArgs a3 = a;
        a3.out = o_3r;
        const mxn::FastAttnArgs p3{a3, nullptr, rows, 0, 0};
        const dim3 grid3(KH, static_cast<unsigned>(attn3_blocks(pos0, rows)));
        auto run3 = [&] { mxn::k_fast_attn3r<0><<<grid3, kA3Threads>>>(p3); };
        timed_ms(run3, "attn3r");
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
        {
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) t.push_back(timed_ms(run3, "attn3r"));
            const Stat s = stat(t);
            std::printf("bench attn3r %lld %d %lld %.3f %.3f\n", static_cast<long long>(pos0), rows, static_cast<long long>(nfar), s.mn, s.med);
        }
        mxk::AttnArgs an = a;
        an.out = o_new;
        an.scratch = nullptr;
        static const char* const kPart[kA4Launches] = {"far1", "near1", "far2", "near2", "far3", "near3"};
        const double flop = static_cast<double>(rows) * H * static_cast<double>(nfar) * 128.0 * 2.0;   // one product over the far keys
        // The near kernel alone from the start values (no far part): the bits of k_fast_attn3r.
        {
            const mxn::FastAttn4Args p{an, ms, oacc, rows, 0, 0};
            auto run = [&] {
                k_start<<<static_cast<unsigned>((static_cast<size_t>(rows) * H + 255) / 256), 256>>>(ms, static_cast<int64_t>(rows) * H);
                cu(cudaMemsetAsync(oacc, 0, nout * 4), "memset");
                for (int part = 1; part < kA4Launches; part += 2) attn4_part(p, part, 0);
            };
            cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
            timed_ms(run, "near only");
            const size_t d = diffs(o_new, want, nout);
            std::printf("check near_only diffs %zu of %zu\n", d, nout);
            bad += d != 0;
            std::vector<double> t;
            for (int r = 0; r < reps; ++r) t.push_back(timed_ms(run, "near only"));
            const Stat s = stat(t);
            std::printf("bench near_only %lld %d 0 %.3f %.3f\n", static_cast<long long>(pos0), rows, s.mn, s.med);
        }
        if (nfar > 0) {
            for (int variant : variants) {
                const int64_t nfar_all = nfar;
                const int64_t nfar = variant == 4 ? nfar_all / kA4FarGridWide * kA4FarGridWide : nfar_all;
                if (!attn4_ok(pos0, rows, cap, nfar, attn4_grid(variant))) throw std::runtime_error("far key count of the shape");
                const double flop = static_cast<double>(rows) * H * static_cast<double>(nfar) * 128.0 * 2.0;
                const mxn::FastAttn4Args p{an, ms, oacc, rows, static_cast<int>(nfar), 0};
                cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
                cu(cudaMemset(ms, 0xff, 2 * static_cast<size_t>(rows) * H * 4), "memset");
                cu(cudaMemset(oacc, 0xff, nout * 4), "memset");
                timed_ms([&] { attn4_run(p, variant); }, "attn4");
                const size_t d = diffs(o_new, want, nout);
                std::printf("check attn4_v%d diffs %zu of %zu\n", variant, d, nout);
                bad += d != 0;
                std::vector<double> tall, tp[kA4Launches];
                for (int r = 0; r < reps; ++r) {
                    double sum = 0.0;
                    for (int part = 0; part < kA4Launches; ++part) {
                        const double t = timed_ms([&] { attn4_part(p, part, variant); }, kPart[part]);
                        tp[part].push_back(t);
                        sum += t;
                    }
                    tall.push_back(sum);
                }
                const Stat s = stat(tall);
                std::printf("bench attn4_v%d %lld %d %lld %.3f %.3f\n", variant, static_cast<long long>(pos0), rows, static_cast<long long>(nfar), s.mn, s.med);
                double far_ms = 0.0, near_ms = 0.0;
                for (int part = 0; part < kA4Launches; ++part) {
                    const Stat sp = stat(tp[part]);
                    std::printf("bench attn4_v%d_%s %lld %d %lld %.3f %.3f\n", variant, kPart[part], static_cast<long long>(pos0), rows,
                                static_cast<long long>(nfar), sp.mn, sp.med);
                    if (part % 2 == 0) {
                        far_ms += sp.mn;
                        const double prod = part == 4 ? 2.0 : 1.0;
                        std::printf("far v%d_%s %.3f ms, %.3f ms per 1000 keys x 8 applications, %.1f TFLOPS of %d product(s)\n", variant, kPart[part],
                                    sp.mn, sp.mn * 8.0 * 1000.0 / static_cast<double>(nfar), prod * flop / (sp.mn * 1e-3) / 1e12, static_cast<int>(prod));
                    } else {
                        near_ms += sp.mn;
                    }
                }
                std::printf("far v%d_all %.3f ms, %.3f ms per 1000 keys x 8 applications, %.1f TFLOPS of 4 products; near %.3f ms\n", variant, far_ms,
                            far_ms * 8.0 * 1000.0 / static_cast<double>(nfar), 4.0 * flop / (far_ms * 1e-3) / 1e12, near_ms);
            }
            if (abl) {
                // Parts left out. Sweep 3 first, then 2, then 1: each one needs the right m and S of the
                // sweeps before it, and writes wrong values for the sweeps after it.
                const int av = variants.empty() ? 0 : variants.front();   // the first shape of the list
                const int64_t nfar_a = av == 4 ? nfar / kA4FarGridWide * kA4FarGridWide : nfar;
                const mxn::FastAttn4Args p0{an, ms, oacc, rows, static_cast<int>(nfar_a), 0};
                attn4_run(p0, av);
                sync("attn4");
                static const int kAbl[] = {0, 1, 2, 4, 8, 3, 6, 7, 15};
                for (int part = 4; part >= 0; part -= 2) {
                    for (int ab : kAbl) {
                        if (part != 4 && (ab & 4)) continue;
                        if (part == 0 && (ab & 2)) continue;
                        mxn::FastAttn4Args p = p0;
                        p.abl = ab;
                        timed_ms([&] { attn4_part(p, part, av); }, "abl");
                        std::vector<double> t;
                        for (int r = 0; r < reps; ++r) t.push_back(timed_ms([&] { attn4_part(p, part, av); }, "abl"));
                        const Stat s = stat(t);
                        std::printf("abl v%d_%s abl %d (1 no score, 2 no arithmetic, 4 no value, 8 no loads) %.3f %.3f\n", av, kPart[part], ab, s.mn, s.med);
                    }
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
