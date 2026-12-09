// Kernel benchmark of the product path, stage 1: runs each fast kernel and its reference kernel on synthetic
// inputs of the production shapes, checks that the outputs are bit-equal, and prints one JSON line per case with
// time, operations, bytes and percent of the floor. This is the smallest-scope A/B of the method. It needs the
// card, but no checkpoint. This file is compiled as CUDA (CMakeLists.txt).
//
// Usage: mx_bench_kernels [--quick] [--tokens T1,T2,...] [--reps N] [--only dense|nvfp4|mxfp8] [--no-unembed]
//                         [--impl 1,2] [--v2 I1,I2,...|all] [--e2 I1,...|all] [--abl A1,A2,...] [--case TEXT]
//   --impl     versions of the fast kernels to run for each case (default: the version of the engine). Each
//              version is compared with the reference and timed in the same batch
//   --v2       version 2, dense: also run these variants (indexes of mx::kDense2; "all" = each one)
//   --e2       version 2, experts: also run these variants (indexes of mx::kExpert2)
//   --abl      also time ablation variants of the kernels (lines with "abl"; no output check; see the ABL
//              argument of the kernels). Needs a build with MX_BENCH_ABL (this file sets it)
//   --case     only cases whose name contains TEXT
//   --rounds   timed rounds per case (default 1). Each round is --reps launches between two synchronisations;
//              the time is the least round mean, and "fast_med_ms" is the median round (for a shared card)
//   --quick    small shapes only (a first bit check in seconds); the times of this mode have no meaning
//   --tokens   chunk sizes T (rows of the dense GEMMs; the expert GEMMs have 8 T rows). Default 16,256,2048,8192
//   --reps     timed launches per case (default 5; the time is the mean of the launches between two synchronisations)
// Exit code: 0 all cases bit-equal and on the fast path; 1 a bit difference; 2 a fast kernel did not run; 3 error.
// Floor of one case (docs/NODE_TABLE.md, section 1): max(operations / 467.6 TFLOPS, read bytes / 1,536 GB/s),
// where the read bytes are the stored weights that the call uses and the activation rows, one time each.
// "pct_of_floor" is fast time / floor (100 = at the floor).
#define MX_BENCH_ABL 1
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config.hpp"
#include "core/numeric.hpp"
#include "engine/expert_plan.hpp"
#include "engine/fast_plan.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"

namespace {

using Clock = std::chrono::steady_clock;
using mx::Model;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Device buffer with a host copy for the upload.
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    Dev() = default;
    explicit Dev(size_t count) { alloc(count); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() {
        if (p) cudaFree(p);
    }
    void alloc(size_t count) {
        if (p) cudaFree(p);
        p = nullptr;
        n = count;
        void* v = nullptr;
        cu(cudaMalloc(&v, std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
        p = static_cast<T*>(v);
    }
    void upload(const std::vector<T>& h) {
        if (h.size() != n) throw std::runtime_error("upload: size");
        cu(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> download() const {
        std::vector<T> h(n);
        cu(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
    void fill(int byte) { cu(cudaMemset(p, byte, n * sizeof(T)), "cudaMemset"); }
};

uint64_t g_seed = 0x9E3779B97F4A7C15ull;
inline uint64_t rnd64() {
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return g_seed;
}
// BF16 values in about [-1, 1] with some zeros and negative zeros (activations), times `gain`.
std::vector<uint16_t> random_bf16(size_t n, float gain) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const uint64_t r = rnd64();
        if (r % 61 == 0) x = 0x0000u;
        else if (r % 67 == 0) x = 0x8000u;
        else x = mx::f32_to_bf16((static_cast<float>((r >> 20) & 0xffffffu) / 8388608.0f - 1.0f) * gain);
    }
    return v;
}
std::vector<uint8_t> random_bytes(size_t n, bool no_e4m3_nan) {
    std::vector<uint8_t> v(n);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t r = rnd64();
        std::memcpy(&v[i], &r, 8);
    }
    for (; i < n; ++i) v[i] = static_cast<uint8_t>(rnd64());
    if (no_e4m3_nan)
        for (auto& b : v)
            if ((b & 0x7f) == 0x7f) b = 0x3a;
    return v;
}

struct Options {
    bool quick = false, unembed = true;
    int reps = 5;
    std::string only, name_filter;
    std::vector<int> tokens = {16, 256, 2048, 8192};
    std::vector<int> impls = {mx::kFastImplDefault};
    std::vector<int> abls, v2, e2;
};

struct Totals {
    int cases = 0, bit_equal = 0, not_fast = 0;
};

int g_rounds = 1;          // --rounds
double g_last_med_ms = 0;  // median round of the last time_ms call

// Least round mean of g_rounds rounds; one round is `reps` launches between two synchronisations.
template <class F>
double time_ms(int reps, F&& run) {
    std::vector<double> ms;
    for (int r = 0; r < g_rounds; ++r) {
        cu(cudaDeviceSynchronize(), "sync");
        const auto t0 = Clock::now();
        for (int i = 0; i < reps; ++i) run();
        cu(cudaDeviceSynchronize(), "sync");
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / reps);
    }
    std::sort(ms.begin(), ms.end());
    g_last_med_ms = ms[ms.size() / 2];
    return ms.front();
}

// Number of elements that differ, and the first one.
template <class T>
int64_t count_diff(const std::vector<T>& a, const std::vector<T>& b, int64_t* first) {
    int64_t n = 0;
    *first = -1;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
            if (n == 0) *first = static_cast<int64_t>(i);
            ++n;
        }
    return n;
}

// abl < 0: a product kernel (output compared). abl >= 0: an ablation variant (time only; "abl_case" in place of "case").
void print_case(const char* kernel, const char* name, const char* shape, int M, int rows, int N, int K, int experts_used, int64_t diff,
                int64_t first_diff, double fast_ms, double ref_ms, double flops, double read_bytes, int fast_launches, Totals& tot,
                int impl = 1, int abl = -1, double fast_med = 0) {
    const mx::GemmFloor f = mx::gemm_floor(flops, read_bytes);
    if (abl >= 0) {
        std::printf("{\"bench\": \"mx_bench_kernels\", \"kernel\": \"%s\", \"abl_case\": \"%s\", \"impl\": %d, \"abl\": %d, \"shape\": \"%s\", "
                    "\"tokens\": %d, \"rows\": %d, \"N\": %d, \"K\": %d, \"fast_ms\": %.5f, \"fast_med_ms\": %.5f, \"floor_ms\": %.5f, "
                    "\"pct_of_floor\": %.1f}\n",
                    kernel, name, impl, abl, shape, M, rows, N, K, fast_ms, g_last_med_ms, f.floor_ms, 100.0 * fast_ms / f.floor_ms);
        std::fflush(stdout);
        return;
    }
    std::printf("{\"bench\": \"mx_bench_kernels\", \"kernel\": \"%s\", \"case\": \"%s\", \"impl\": %d, \"shape\": \"%s\", \"tokens\": %d, \"rows\": %d, "
                "\"N\": %d, \"K\": %d, \"experts_used\": %d, \"bit_equal\": %s, \"diff_values\": %lld, \"first_diff\": %lld, "
                "\"fast_launches\": %d, \"fast_ms\": %.5f, \"fast_med_ms\": %.5f, \"ref_ms\": %.5f, \"speedup\": %.2f, \"flops\": %.6e, \"read_bytes\": %.6e, "
                "\"floor_compute_ms\": %.5f, \"floor_bytes_ms\": %.5f, \"floor_ms\": %.5f, \"limit\": \"%s\", \"pct_of_floor\": %.1f, "
                "\"fast_tflops\": %.1f}\n",
                kernel, name, impl, shape, M, rows, N, K, experts_used, diff == 0 ? "true" : "false", static_cast<long long>(diff),
                static_cast<long long>(first_diff), fast_launches, fast_ms, fast_med, ref_ms, fast_ms > 0 ? ref_ms / fast_ms : 0.0, flops, read_bytes,
                f.compute_ms, f.bytes_ms, f.floor_ms, f.compute_ms >= f.bytes_ms ? "tensor_core" : "memory_read",
                fast_ms > 0 ? 100.0 * fast_ms / f.floor_ms : 0.0, fast_ms > 0 ? flops / (fast_ms * 1e-3) / 1e12 : 0.0);
    std::fflush(stdout);
    tot.cases++;
    tot.bit_equal += diff == 0 ? 1 : 0;
    tot.not_fast += fast_launches > 0 ? 0 : 1;
}

// The reference dense launch (RefEngine::Impl::gemm).
void ref_dense(const mxk::GemmArgs& p) {
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    dim3 grid(static_cast<unsigned>((p.N + cols - 1) / cols), static_cast<unsigned>((p.M + 15) / 16));
    mxk::k_gemm_mma<<<grid, 32 * warps>>>(p);
}

void bench_dense(const char* name, int M, int N, int K, bool out_bf16, const Options& opt, mx::FastPath& fp, Totals& tot) {
    Dev<uint16_t> A(static_cast<size_t>(M) * K), W(static_cast<size_t>(N) * K);
    A.upload(random_bf16(A.n, 1.0f));
    W.upload(random_bf16(W.n, 0.05f));
    const size_t out_elems = static_cast<size_t>(M) * N;
    Dev<uint8_t> c_ref(out_elems * (out_bf16 ? 2 : 4)), c_fast(out_elems * (out_bf16 ? 2 : 4));
    c_ref.fill(0xA5);
    c_fast.fill(0x5A);
    const mxk::GemmArgs pr{A.p, K, nullptr, W.p, M, N, K, c_ref.p, N, out_bf16 ? 1 : 0, 0, 1.0f};
    const mxk::GemmArgs pf{A.p, K, nullptr, W.p, M, N, K, c_fast.p, N, out_bf16 ? 1 : 0, 0, 1.0f};
    ref_dense(pr);
    cu(cudaDeviceSynchronize(), "dense ref");
    const std::vector<uint8_t> h_ref = c_ref.download();
    const double bytes = static_cast<double>(mx::weight_bytes_bf16(N, K)) + static_cast<double>(M) * K * 2.0;
    const double flops = mx::gemm_flops(M, N, K);
    double ref_ms = -1;
    for (int impl : opt.impls) {
        // Variants of one version: the rule of the engine, then (--v2) the given variants of version 2.
        const int variants = impl == 2 ? 1 + static_cast<int>(opt.v2.size()) : 1;
        for (int v = 0; v < variants; ++v) {
            fp.sw.impl = impl;
            fp.abl = 0;
            fp.force_dense2 = v > 0 ? opt.v2[static_cast<size_t>(v) - 1] : -1;
            const int s2 = v > 0 ? fp.force_dense2 : mx::dense_shape2_id(M, N, K);
            const char* shape = impl == 2 ? mx::kDense2[s2].name : (mx::dense_shape_id(M) == mx::kShapeWide ? "wide" : "square");
            const bool has_abl = impl == 2 ? mx::dense2_has_abl(s2) : mx::dense_shape_id(M) == mx::kShapeSquare;
            c_fast.fill(0x5A);
            const int launches = fp.dense(pf);
            cu(cudaDeviceSynchronize(), "dense");
            cu(cudaGetLastError(), "dense kernels");
            int64_t first = -1;
            const int64_t diff = launches > 0 ? count_diff(h_ref, c_fast.download(), &first) : -1;
            double fast_ms = 0, fast_med = 0;
            if (launches > 0 && !opt.quick) {
                fast_ms = time_ms(opt.reps, [&] { fp.dense(pf); });
                fast_med = g_last_med_ms;
                if (ref_ms < 0) ref_ms = time_ms(opt.reps, [&] { ref_dense(pr); });
            }
            print_case("DENSE", name, shape, M, M, N, K, 0, diff, first, fast_ms, ref_ms < 0 ? 0.0 : ref_ms, flops, bytes, launches, tot, impl, -1, fast_med);
            if (has_abl && launches > 0 && !opt.quick) {
                for (int a : opt.abls) {
                    fp.abl = a;
                    const double ms = time_ms(opt.reps, [&] { fp.dense(pf); });
                    print_case("DENSE", name, shape, M, M, N, K, 0, 0, -1, ms, 0.0, flops, bytes, 1, tot, impl, a);
                }
                fp.abl = 0;
            }
        }
    }
    fp.force_dense2 = -1;
}

// Synthetic routing: 8 different experts per token, with a skew to the low expert ids (real routing is not uniform).
std::vector<int32_t> synthetic_ids(int tokens, int topk, int experts) {
    std::vector<int32_t> ids(static_cast<size_t>(tokens) * topk);
    std::vector<char> used(static_cast<size_t>(experts));
    for (int t = 0; t < tokens; ++t) {
        std::fill(used.begin(), used.end(), 0);
        for (int k = 0; k < topk; ++k) {
            int e;
            do {
                const double u = static_cast<double>(rnd64() >> 11) / 9007199254740992.0;
                e = static_cast<int>(u * u * experts);
                if (e >= experts) e = experts - 1;
            } while (used[static_cast<size_t>(e)]);
            used[static_cast<size_t>(e)] = 1;
            ids[static_cast<size_t>(t) * topk + k] = e;
        }
    }
    return ids;
}

// One expert weight set on the device: stored weights and scales of all experts, and the scratch of the
// reference path.
struct ExpertWeights {
    bool mxfp8 = false;
    int E = 0, N = 0, K = 0;
    Dev<uint8_t> w, sc;
    Dev<uint16_t> wscratch;
    Dev<int32_t> d_slot_expert;
    Dev<unsigned int> d_inexact;
    std::vector<float> outer;
    void make(bool mx8, int experts, int n, int k) {
        mxfp8 = mx8;
        E = experts;
        N = n;
        K = k;
        const size_t rows = static_cast<size_t>(E) * N;
        w.alloc(rows * (mxfp8 ? K : K / 2));
        sc.alloc(rows * (mxfp8 ? K / 32 : K / 16));
        w.upload(random_bytes(w.n, mxfp8));
        std::vector<uint8_t> hs(sc.n);
        // MXFP8: the scale bytes of the checkpoint are 113..117. NVFP4: positive E4M3 codes, no NaN code.
        for (auto& b : hs) b = mxfp8 ? static_cast<uint8_t>(113 + rnd64() % 5) : static_cast<uint8_t>(0x08 + rnd64() % 0x68);
        sc.upload(hs);
        wscratch.alloc(rows * K);
        d_slot_expert.alloc(static_cast<size_t>(E));
        d_inexact.alloc(1);
        d_inexact.fill(0);
        outer.resize(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = 1.0e-4f * static_cast<float>(1 + (rnd64() % 1000));
    }
    const float* scale() const { return mxfp8 ? nullptr : outer.data(); }
};

// The reference expert launches (RefEngine::Impl::plan_tiles, dequant, gemm_group).
void ref_expert(ExpertWeights& ew, const std::vector<int32_t>& offs, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, uint16_t* C,
                mx::GemmTile* d_tiles, std::vector<mx::GemmTile>& h_tiles, std::vector<int32_t>& h_slot_expert) {
    const int slots = mx::make_tiles(offs, ew.scale(), h_tiles, h_slot_expert);
    cu(cudaMemcpy(ew.d_slot_expert.p, h_slot_expert.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slots");
    cu(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(mx::GemmTile), cudaMemcpyHostToDevice), "copy tiles");
    if (ew.mxfp8) {
        const int64_t per = static_cast<int64_t>(ew.N) * ew.K;
        mxk::k_dequant_mxfp8<<<dim3(static_cast<unsigned>((per + 255) / 256), slots), 256>>>(ew.w.p, ew.sc.p, ew.d_slot_expert.p, ew.wscratch.p,
                                                                                               ew.N, ew.K, ew.d_inexact.p);
    } else {
        const int64_t per = static_cast<int64_t>(ew.N) * (ew.K / 2);
        mxk::k_dequant_nvfp4<<<dim3(static_cast<unsigned>((per + 255) / 256), slots), 256>>>(ew.w.p, ew.sc.p, ew.d_slot_expert.p, ew.wscratch.p,
                                                                                               ew.N, ew.K);
    }
    mxk::GemmArgs p{A, a_stride, rowidx, ew.wscratch.p, 0, ew.N, ew.K, C, ew.N, 1, ew.mxfp8 ? 0 : 1, 1.0f};
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    dim3 grid(static_cast<unsigned>((ew.N + cols - 1) / cols), static_cast<unsigned>(h_tiles.size()));
    mxk::k_gemm_group<<<grid, 32 * warps>>>(p, d_tiles);
}

// gate_up: the sorted rows read the token rows through rowtok (K = hidden size). Else row r reads A row r.
void bench_expert(const char* name, ExpertWeights& ew, int tokens, int topk, bool gate_up, const Options& opt, mx::FastPath& fp, Totals& tot) {
    const int R = tokens * topk;
    const std::vector<int32_t> ids = synthetic_ids(tokens, topk, ew.E);
    mx::ExpertRows rows;
    mx::sort_rows_by_expert(ids.data(), tokens, topk, ew.E, rows);
    Dev<uint16_t> A(static_cast<size_t>(gate_up ? tokens : R) * ew.K);
    A.upload(random_bf16(A.n, 1.0f));
    Dev<int32_t> d_rowtok(static_cast<size_t>(R));
    d_rowtok.upload(rows.rowtok);
    const int32_t* rowidx = gate_up ? d_rowtok.p : nullptr;
    Dev<uint16_t> c_ref(static_cast<size_t>(R) * ew.N), c_fast(static_cast<size_t>(R) * ew.N);
    c_ref.fill(0xA5);
    c_fast.fill(0x5A);
    Dev<mx::GemmTile> d_tiles(static_cast<size_t>(R));
    std::vector<mx::GemmTile> h_tiles;
    std::vector<int32_t> h_slot_expert;
    fp.init(R, ew.E);
    ref_expert(ew, rows.offs, A.p, ew.K, rowidx, c_ref.p, d_tiles.p, h_tiles, h_slot_expert);
    cu(cudaDeviceSynchronize(), "expert ref");
    const std::vector<uint16_t> h_ref = c_ref.download();
    int used = 0;
    for (int e = 0; e < ew.E; ++e) used += rows.offs[static_cast<size_t>(e) + 1] > rows.offs[static_cast<size_t>(e)] ? 1 : 0;
    const double wbytes = static_cast<double>(ew.mxfp8 ? mx::weight_bytes_mxfp8(ew.N, ew.K) : mx::weight_bytes_nvfp4(ew.N, ew.K));
    const double bytes = used * wbytes + static_cast<double>(gate_up ? tokens : R) * ew.K * 2.0;
    const double flops = mx::gemm_flops(R, ew.N, ew.K);
    const char* kernel = ew.mxfp8 ? "EXPERT_MXFP8" : "EXPERT_NVFP4";
    auto run_fast = [&] { return fp.expert(ew.mxfp8, A.p, ew.K, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.scale(), ew.N, ew.K, c_fast.p, ew.N); };
    double ref_ms = -1;
    for (int impl : opt.impls) {
        const int variants = impl == 2 ? 1 + static_cast<int>(opt.e2.size()) : 1;
        for (int v = 0; v < variants; ++v) {
            fp.sw.impl = impl;
            fp.abl = 0;
            fp.force_expert2 = v > 0 ? opt.e2[static_cast<size_t>(v) - 1] : -1;
            const int e2 = v > 0 ? fp.force_expert2 : mx::expert_shape2_id(R, used, ew.mxfp8);
            const int kid = ew.mxfp8 ? mx::kFastExpertMxfp8 : mx::kFastExpertNvfp4;
            const uint64_t to_v1 = fp.cnt.v2_to_v1[kid];
            c_fast.fill(0x5A);
            const int launches = run_fast();
            cu(cudaDeviceSynchronize(), "expert");
            cu(cudaGetLastError(), "expert kernels");
            const bool is_v2 = impl == 2 && fp.cnt.v2_to_v1[kid] == to_v1;
            const char* shape = is_v2 ? mx::kExpert2[e2].name : "wide+square";
            int64_t first = -1;
            const int64_t diff = launches > 0 ? count_diff(h_ref, c_fast.download(), &first) : -1;
            double fast_ms = 0, fast_med = 0;
            if (launches > 0 && !opt.quick) {
                fast_ms = time_ms(opt.reps, [&] { run_fast(); });
                fast_med = g_last_med_ms;
                if (ref_ms < 0) ref_ms = time_ms(opt.reps, [&] { ref_expert(ew, rows.offs, A.p, ew.K, rowidx, c_ref.p, d_tiles.p, h_tiles, h_slot_expert); });
            }
            print_case(kernel, name, shape, tokens, R, ew.N, ew.K, used, diff, first, fast_ms, ref_ms < 0 ? 0.0 : ref_ms, flops, bytes, launches, tot, impl, -1, fast_med);
            if ((is_v2 ? mx::expert2_has_abl(e2) : impl == 1) && launches > 0 && !opt.quick) {
                for (int a : opt.abls) {
                    fp.abl = a;
                    const double ms = time_ms(opt.reps, [&] { run_fast(); });
                    print_case(kernel, name, shape, tokens, R, ew.N, ew.K, used, 0, -1, ms, 0.0, flops, bytes, 1, tot, impl, a);
                }
                fp.abl = 0;
            }
        }
    }
    fp.force_expert2 = -1;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--quick") o.quick = true;
        else if (k == "--no-unembed") o.unembed = false;
        else if (k == "--reps") o.reps = std::max(1, std::atoi(val().c_str()));
        else if (k == "--rounds") g_rounds = std::max(1, std::atoi(val().c_str()));
        else if (k == "--only") o.only = val();
        else if (k == "--case") o.name_filter = val();
        else if (k == "--impl" || k == "--abl" || k == "--v2" || k == "--e2") {
            std::vector<int>& dst = k == "--impl" ? o.impls : k == "--abl" ? o.abls : k == "--v2" ? o.v2 : o.e2;
            dst.clear();
            const std::string v = val();
            if (v == "all" && (k == "--v2" || k == "--e2")) {
                for (int i = 0; i < (k == "--v2" ? mx::kDense2Count : mx::kExpert2Count); ++i) dst.push_back(i);
                continue;
            }
            size_t p = 0;
            while (p < v.size()) {
                const size_t c = v.find(',', p);
                const int x = std::atoi(v.substr(p, c == std::string::npos ? std::string::npos : c - p).c_str());
                if (k == "--impl" && x != 1 && x != 2) throw std::runtime_error("--impl: each value must be 1 or 2");
                if ((k == "--v2" && (x < 0 || x >= mx::kDense2Count)) || (k == "--e2" && (x < 0 || x >= mx::kExpert2Count)))
                    throw std::runtime_error(k + ": no such variant");
                dst.push_back(x);
                if (c == std::string::npos) break;
                p = c + 1;
            }
            if (dst.empty()) throw std::runtime_error("empty list of " + k);
        }
        else if (k == "--tokens") {
            o.tokens.clear();
            const std::string v = val();
            size_t p = 0;
            while (p < v.size()) {
                const size_t c = v.find(',', p);
                const int t = std::atoi(v.substr(p, c == std::string::npos ? std::string::npos : c - p).c_str());
                if (t < 1 || t > 8192) throw std::runtime_error("--tokens: each value must be 1..8192");
                o.tokens.push_back(t);
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else throw std::runtime_error("unknown option " + k);
    }
    if (!o.only.empty() && o.only != "dense" && o.only != "nvfp4" && o.only != "mxfp8") throw std::runtime_error("--only: dense, nvfp4 or mxfp8");
    return o;
}

int run(const Options& opt) {
    cudaDeviceProp prop;
    cu(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    mx::FastSwitches sw;   // all fast kernels on: this tool compares the two paths itself
    mx::FastPath fp(sw);
    Totals tot;
    std::printf("{\"bench\": \"mx_bench_kernels\", \"device\": \"%s\", \"sms\": %d, \"mode\": \"%s\", \"reps\": %d, "
                "\"peak_bf16_tflops\": %.1f, \"peak_read_gb_s\": %.0f, \"smem_per_block_optin\": %zu, \"smem_per_sm\": %zu, "
                "\"regs_per_sm\": %d, \"l2_bytes\": %d}\n",
                prop.name, prop.multiProcessorCount, opt.quick ? "quick" : "full", opt.reps, mx::kPeakBf16Flops / 1e12, mx::kPeakReadBytes / 1e9,
                prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor, prop.l2CacheSize);
    const int D = Model::kHidden, J = Model::kInter;
    auto want = [&](const char* name) { return opt.name_filter.empty() || std::string(name).find(opt.name_filter) != std::string::npos; };
    if (opt.quick) {
        // Small shapes: partial tiles in each direction, both CTA shapes, both output types.
        if (opt.only.empty() || opt.only == "dense") {
            bench_dense("q_1x24", 1, 24, 64, true, opt, fp, tot);
            bench_dense("q_16x40", 16, 40, 128, false, opt, fp, tot);
            bench_dense("q_17x300", 17, 300, 128, true, opt, fp, tot);
            bench_dense("q_70x67", 70, 67, 192, false, opt, fp, tot);
            bench_dense("q_37x200", 37, 200, D, true, opt, fp, tot);
        }
        for (int m = 0; m < 2; ++m) {
            if (!opt.only.empty() && opt.only != (m ? "mxfp8" : "nvfp4")) continue;
            ExpertWeights ew;
            ew.make(m != 0, 8, 72, 128);
            bench_expert("q_gate_up", ew, 40, 4, true, opt, fp, tot);
            bench_expert("q_down", ew, 3, 4, false, opt, fp, tot);
            ExpertWeights ew2;
            ew2.make(m != 0, 16, 264, 64);
            bench_expert("q_gate_up_2", ew2, 100, 8, true, opt, fp, tot);
            bench_expert("q_down_2", ew2, 100, 8, false, opt, fp, tot);
        }
    } else {
        struct DenseCase {
            const char* name;
            int N, K;
            bool out_bf16;
        };
        // The dense GEMMs of one layer application (RefEngine::Impl::attention, blend, moe).
        const DenseCase dense[] = {{"attn_wq", Model::kQDim, D, true},
                                   {"attn_wr", Model::kHeads * Model::kDRel, D, true},
                                   {"attn_wsink", Model::kHeads, D, true},
                                   {"attn_wk", Model::kKvDim, D, true},
                                   {"attn_wo", D, Model::kQDim, true},
                                   {"conv_tap_proj", Model::kKvHeads * 4, D, true},
                                   {"router", Model::kExperts, D, false},
                                   {"ctrl_down", Model::kGateRank, 2 * D, true},
                                   {"ctrl_gain", D, Model::kGateRank, false}};
        if (opt.only.empty() || opt.only == "dense") {
            for (int T : opt.tokens)
                for (const DenseCase& c : dense)
                    if (want(c.name)) bench_dense(c.name, T, c.N, c.K, c.out_bf16, opt, fp, tot);
            // Unembedding of decode rounds (16..256 rows). 0.93 GB of weights.
            if (opt.unembed && want("unembed"))
                for (int T : opt.tokens)
                    if (T <= 256) bench_dense("unembed", T, Model::kVocabPadded, D, false, opt, fp, tot);
        }
        for (int m = 0; m < 2; ++m) {
            if (!opt.only.empty() && opt.only != (m ? "mxfp8" : "nvfp4")) continue;
            if (want("gate_up_w13")) {
                ExpertWeights w13;
                w13.make(m != 0, Model::kExperts, 2 * J, D);
                for (int T : opt.tokens) bench_expert("gate_up_w13", w13, T, Model::kTopK, true, opt, fp, tot);
            }
            if (want("down_w2")) {
                ExpertWeights w2;
                w2.make(m != 0, Model::kExperts, D, J);
                for (int T : opt.tokens) bench_expert("down_w2", w2, T, Model::kTopK, false, opt, fp, tot);
            }
        }
    }
    std::printf("{\"bench\": \"mx_bench_kernels\", \"summary\": 1, \"cases\": %d, \"bit_equal\": %d, \"not_on_fast_path\": %d, \"counters\": %s}\n",
                tot.cases, tot.bit_equal, tot.not_fast, mx::fast_counters_json(fp.sw, fp.cnt).c_str());
    if (tot.bit_equal != tot.cases - tot.not_fast) return 1;
    if (tot.not_fast) return 2;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mx_bench_kernels: error: %s\n", e.what());
        return 3;
    }
}
