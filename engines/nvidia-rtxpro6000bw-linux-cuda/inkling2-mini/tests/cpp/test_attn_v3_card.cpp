// Card test and isolated benchmark of definition 3 of the attention numerics (node A3: kernels/attn_v3.cuh,
// kernels/fast_attn_v3.cuh) on synthetic inputs (no checkpoint). One layer application: `rows` chunk rows at
// position pos0, 24 heads, 8 KV groups; a global layer, or with --window W a local layer (ring cache of W slots).
// Compiled as CUDA (cmake/attn_v3.cmake).
// Usage: test_attn_v3_card [--pos0 P] [--rows R] [--window W] [--reps K] [--nfar N] [--abl] [--no-check] [--seed S]
//   check  mxk::k_attn_v3 for all keys = the reference. Against it, bit for bit: the tile kernel for all keys; (global
//          layer with far keys) the far kernel in each CTA shape (32, 48, 96 rows) with mxk::k_attn_v3 from its
//          state, and the far kernel with the tile kernel (the product path); mxk::k_attn_v3_round for the first
//          rows of the chunk as one verify run of one stream. Each output and state buffer is set to 0xff bytes
//          before the launches. Exit code 1 when a value is different. --no-check: no reference run (timing only).
//   bench  K timed runs after 1 warm-up, one synchronisation per launch, in the order old / new / old. Run it
//          under the exclusive card lock. Global layer: "far": old = the three far sweeps of version 2
//          (kernels/fast_nodes_attn4.cuh, shape 4), new = the far kernel of definition 3; "near": old = the three
//          near launches of version 2, new = the tile kernel from the state of the far kernel. Local layer:
//          "local": old = the kernel of node N8 (kernels/fast_nodes_attn5.cuh), new = the tile kernel. Lines
//          "far|near|local NAME ms_min ms_median ...".
//   --abl  the far kernel of definition 3 with parts left out (wrong output; the limiting-factor split).
//   --nfar N  far keys (a multiple of 192 for the old kernels; default: the count of each definition for pos0).
// Memory: caches (P + R) x 8 x 128 x 2 B each (local layer: W slots); no key scratch.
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
#include "engine/fast_nodes_attn5.cuh"
#include "engine/attn_v3.cuh"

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
size_t diffs(const uint16_t* d_a, const uint16_t* want, size_t n) {
    std::vector<uint16_t> h(n);
    cu(cudaMemcpy(h.data(), d_a, n * 2, cudaMemcpyDeviceToHost), "copy out");
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += h[i] != want[i];
    return c;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t pos0 = 17408, nfar_arg = -1;
    int rows = 2048, reps = 3, window = 0;
    bool abl = false, no_check = false;
    uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--pos0") pos0 = std::atoll(val().c_str());
        else if (k == "--rows") rows = std::atoi(val().c_str());
        else if (k == "--reps") reps = std::atoi(val().c_str());
        else if (k == "--window") window = std::atoi(val().c_str());
        else if (k == "--nfar") nfar_arg = std::atoll(val().c_str());
        else if (k == "--seed") seed = static_cast<uint64_t>(std::atoll(val().c_str()));
        else if (k == "--abl") abl = true;
        else if (k == "--no-check") no_check = true;
        else {
            std::fprintf(stderr, "unknown option %s\n", k.c_str());
            return 2;
        }
    }
    try {
        const bool local = window > 0;
        const int64_t cap = local ? window : pos0 + rows;
        const int64_t nfar3 = local ? 0 : (nfar_arg >= 0 ? nfar_arg : attn_v3_far_keys(pos0, 0, EXT));
        const int64_t nfar2 = local ? 0 : (nfar_arg >= 0 ? nfar_arg : attn4_far_keys(pos0, 0, EXT, kA4MinFar, kA4FarGridWide));
        const size_t nout = static_cast<size_t>(rows) * H * 128, nrh = static_cast<size_t>(rows) * H;
        if (rows < 1 || reps < 1 || window < 0 || !attn_v3_tile_ok(pos0, rows, window, EXT, cap, true)) throw std::runtime_error("shape");
        if (nfar3 > 0 && (!attn_v3_far_ok(pos0, rows, cap, nfar3) || nfar3 > pos0 - EXT + 1)) throw std::runtime_error("far key count (definition 3)");
        const bool old_ok = !local && rows >= kAttnMinRows && key_runs_ok(pos0, rows, 0, cap) && attn3r_ok(pos0, rows, cap) && nfar2 > 0 &&
                            attn4_ok(pos0, rows, cap, nfar2, kA4FarGridWide) && nfar2 <= pos0 - EXT + 1;
        const bool old_local_ok = local && rows >= kAttnMinRows && key_runs_ok(pos0, rows, window, cap) && attn3r_ok(pos0, rows, cap) &&
                                  attn5_ok(pos0, rows, window, EXT, cap);
        mxk::AttnArgs a{};
        a.q = dev_bf16(nout, seed * 1000 + 1, 4.0f);
        a.rel = dev_bf16(nrh * EXT, seed * 1000 + 2, 2.0f);
        a.gate = dev_bf16(nout, seed * 1000 + 3, 3.0f);
        a.sink = dev_bf16(nrh, seed * 1000 + 4, 3.0f);
        a.kc = dev_bf16(static_cast<size_t>(rows) * KH * 128, seed * 1000 + 5, 1.0f);
        a.vc = dev_bf16(static_cast<size_t>(rows) * KH * 128, seed * 1000 + 6, 2.0f);
        a.kcache = dev_bf16(static_cast<size_t>(cap) * KH * 128, seed * 1000 + 7, 1.0f);
        a.vcache = dev_bf16(static_cast<size_t>(cap) * KH * 128, seed * 1000 + 8, 2.0f);
        a.scratch = nullptr;
        uint16_t* const o_ref = dev<uint16_t>(nout);
        uint16_t* const o_new = dev<uint16_t>(nout);
        float* const ms = dev<float>(2 * nrh);
        float* const oacc = dev<float>(nout);
        a.pos0 = pos0;
        a.cap = cap;
        a.maxkeys = 0;
        a.window = window;
        a.extent = EXT;
        a.H = H;
        a.KH = KH;
        a.scaling = 1.0f / std::sqrt(128.0f);
        sync("fill");
        std::printf("shape pos0 %lld rows %d window %d nfar_v3 %lld nfar_v2 %lld reps %d seed %llu old_kernels %d\n", static_cast<long long>(pos0), rows, window,
                    static_cast<long long>(nfar3), static_cast<long long>(nfar2), reps, static_cast<unsigned long long>(seed), (old_ok || old_local_ok) ? 1 : 0);
        int bad = 0;
        const dim3 rgrid(H, static_cast<unsigned>(rows));
        const dim3 tgrid(KH, static_cast<unsigned>(attn_v3_tiles(rows)));
        const mxk::Attn3Start none{nullptr, nullptr, 0};
        mxk::AttnArgs an = a;
        an.out = o_new;
        const mxn::FastAttn4Args p3{an, ms, oacc, rows, static_cast<int>(nfar3), 0};   // the far kernel, and the tile kernel from its state
        const mxn::FastAttn4Args pt{an, nullptr, nullptr, rows, 0, 0};                  // the tile kernel for all keys
        const int rt = attn_v3_rt(rows);
        if (!no_check) {
            mxk::AttnArgs ar = a;
            ar.out = o_ref;
            cu(cudaMemset(o_ref, 0xff, nout * 2), "memset");
            const double t = timed_ms([&] { mxk::k_attn_v3<<<rgrid, 128>>>(ar, none); }, "k_attn_v3");
            std::vector<uint16_t> want(nout);
            cu(cudaMemcpy(want.data(), o_ref, nout * 2, cudaMemcpyDeviceToHost), "copy ref");
            size_t ff = 0, nan = 0;
            for (size_t i = 0; i < nout; ++i) {
                ff += want[i] == 0xffffu;
                nan += (want[i] & 0x7fffu) > 0x7f80u;
            }
            std::printf("reference k_attn_v3 %.1f ms (values that are still 0xffff: %zu; NaN values: %zu)\n", t, ff, nan);
            bad += ff != 0 || nan != 0;
            auto check = [&](const char* name, size_t n) {
                const size_t d = diffs(o_new, want.data(), n);
                std::printf("check %s diffs %zu of %zu\n", name, d, n);
                bad += d != 0;
            };
            cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
            mxn::k_fast_attn_v3t<<<tgrid, 96>>>(pt);
            sync("tile");
            check("v3_tile_all_keys", nout);
            if (nfar3 > 0) {
                for (int r : {2, 3, 6}) {
                    cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
                    cu(cudaMemset(ms, 0xff, 2 * nrh * 4), "memset");
                    cu(cudaMemset(oacc, 0xff, nout * 4), "memset");
                    attn_v3_far_rt(p3, r);
                    mxk::k_attn_v3<<<rgrid, 128>>>(an, mxk::Attn3Start{ms, oacc, nfar3});
                    sync("far + reference");
                    char name[48];
                    std::snprintf(name, sizeof(name), "v3_far_rt%d_then_reference", r);
                    check(name, nout);
                }
                cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
                cu(cudaMemset(ms, 0xff, 2 * nrh * 4), "memset");
                cu(cudaMemset(oacc, 0xff, nout * 4), "memset");
                attn_v3_far_rt(p3, rt);
                mxn::k_fast_attn_v3t<<<tgrid, 96>>>(p3);
                sync("far + tile");
                check("v3_far_then_tile", nout);
            }
            // The round kernel: the first rows of the chunk as one verify run of one stream (cache offset 0).
            {
                const int R = rows < 128 ? rows : 128;
                std::vector<int64_t> hp(static_cast<size_t>(R)), ho(static_cast<size_t>(R), 0);
                std::vector<int32_t> hj(static_cast<size_t>(R));
                for (int t = 0; t < R; ++t) {
                    hp[static_cast<size_t>(t)] = pos0 + t;
                    hj[static_cast<size_t>(t)] = t;   // the keys of the positions pos0 .. are the rows 0 .. of the buffer
                }
                int64_t* dp = dev<int64_t>(static_cast<size_t>(R));
                int64_t* dofs = dev<int64_t>(static_cast<size_t>(R));
                int32_t* dj = dev<int32_t>(static_cast<size_t>(R));
                cu(cudaMemcpy(dp, hp.data(), static_cast<size_t>(R) * 8, cudaMemcpyHostToDevice), "copy pos");
                cu(cudaMemcpy(dofs, ho.data(), static_cast<size_t>(R) * 8, cudaMemcpyHostToDevice), "copy off");
                cu(cudaMemcpy(dj, hj.data(), static_cast<size_t>(R) * 4, cudaMemcpyHostToDevice), "copy j");
                cu(cudaMemset(o_new, 0xff, nout * 2), "memset");
                mxk::k_attn_v3_round<<<dim3(H, static_cast<unsigned>(R)), 128>>>(an, dp, dofs, dj);
                sync("round");
                char name[48];
                std::snprintf(name, sizeof(name), "v3_round_rows%d", R);
                check(name, static_cast<size_t>(R) * H * 128);
            }
        }
        // Timing: old / new / old.
        auto report = [&](const char* kind, const char* tag, std::vector<double> t, int64_t keys, double products) {
            const Stat s = stat(std::move(t));
            const double flop = static_cast<double>(rows) * H * static_cast<double>(keys) * 128.0 * 2.0;   // one product over the keys
            std::printf("%s %s %.3f %.3f ms, %.3f ms per 1000 keys x 8 applications, %.1f TFLOPS of %d products\n", kind, tag, s.mn, s.med,
                        s.mn * 8.0 * 1000.0 / static_cast<double>(keys), products * flop / (s.mn * 1e-3) / 1e12, static_cast<int>(products));
        };
        if (local) {
            const mxn::FastAttn5Args p5{an, rows, 0};
            const int shape5 = attn5_shape(rows);
            const int64_t keys = window < pos0 + rows ? window : pos0 + rows;   // keys of a row with a full window
            auto bench_old = [&](const char* tag) {
                if (!old_local_ok) {
                    std::printf("local %s not run (the shape has no kernel of node N8)\n", tag);
                    return;
                }
                timed_ms([&] { attn5_run(p5, shape5); }, "v2 local");
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) t.push_back(timed_ms([&] { attn5_run(p5, shape5); }, "v2 local"));
                report("local", tag, t, keys, 4.0);
            };
            bench_old("v2_n8_a");
            {
                timed_ms([&] { mxn::k_fast_attn_v3t<<<tgrid, 96>>>(pt); }, "v3 tile");
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) t.push_back(timed_ms([&] { mxn::k_fast_attn_v3t<<<tgrid, 96>>>(pt); }, "v3 tile"));
                report("local", "v3_tile", t, keys, 2.0);
            }
            bench_old("v2_n8_b");
        } else if (nfar3 > 0) {
            const mxn::FastAttn4Args p2{an, ms, oacc, rows, static_cast<int>(nfar2), 0};
            const int64_t near2 = pos0 - nfar2 + rows / 2, near3 = pos0 - nfar3 + rows / 2;   // mean near keys of a row
            auto bench_old = [&](const char* tag, int first_part, const char* kind, int64_t keys, double products) {
                if (!old_ok) {
                    std::printf("%s %s not run (the shape has no version 2 far kernel)\n", kind, tag);
                    return;
                }
                attn4_run(p2, 4);   // m and S of each row for the sweeps 2 and 3
                sync("attn4");
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) {
                    double sum = 0.0;
                    for (int part = first_part; part < kA4Launches; part += 2) sum += timed_ms([&] { attn4_part(p2, part, 4); }, "v2 part");
                    t.push_back(sum);
                }
                report(kind, tag, t, keys, products);
            };
            auto bench_far = [&](const mxn::FastAttn4Args& p, const char* tag) {
                timed_ms([&] { attn_v3_far_rt(p, rt); }, "v3 far");
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) t.push_back(timed_ms([&] { attn_v3_far_rt(p, rt); }, "v3 far"));
                report("far", tag, t, nfar3, 2.0);
            };
            bench_old("v2_3sweeps_a", 0, "far", nfar2, 4.0);
            bench_far(p3, "v3_onepass");
            bench_old("v2_3sweeps_b", 0, "far", nfar2, 4.0);
            bench_old("v2_3launches_a", 1, "near", near2, 4.0);
            {
                attn_v3_far_rt(p3, rt);   // the state of the rows for the tile kernel
                timed_ms([&] { mxn::k_fast_attn_v3t<<<tgrid, 96>>>(p3); }, "v3 tile");
                std::vector<double> t;
                for (int r = 0; r < reps; ++r) t.push_back(timed_ms([&] { mxn::k_fast_attn_v3t<<<tgrid, 96>>>(p3); }, "v3 tile"));
                report("near", "v3_tile", t, near3, 2.0);
            }
            bench_old("v2_3launches_b", 1, "near", near2, 4.0);
            if (abl) {
                static const int kAbl[] = {0, 1, 2, 4, 8, 16, 3, 6, 7, 15};
                for (int ab : kAbl) {
                    mxn::FastAttn4Args p = p3;
                    p.abl = ab;
                    char tag[96];
                    std::snprintf(tag, sizeof(tag), "v3_abl_%d(1_no_score,2_no_block_step,4_no_value,8_no_loads,16_no_rescale)", ab);
                    bench_far(p, tag);
                }
            }
        } else {
            std::printf("far not run (the chunk has no far keys)\n");
        }
        std::printf("%s\n", bad ? "CARD_TEST_FAIL" : "CARD_TEST_PASS");
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 3;
    }
}
