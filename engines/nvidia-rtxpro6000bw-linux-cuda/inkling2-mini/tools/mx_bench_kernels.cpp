// Kernel benchmark of the product path, stage 1: runs each fast kernel and its reference kernel on synthetic
// inputs of the production shapes, checks that the outputs are bit-equal, and prints one JSON line per case with
// time, operations, bytes and percent of the floor. This is the smallest-scope A/B of the method. It needs the
// card, but no checkpoint. This file is compiled as CUDA (CMakeLists.txt).
//
// Usage: mx_bench_kernels [--quick] [--tokens T1,T2,...] [--reps N] [--only dense|nvfp4|mxfp8] [--no-unembed]
//                         [--impl 1,2] [--v2 I1,I2,...|all] [--e2 I1,...|all] [--abl A1,A2,...] [--case TEXT]
//                         [--wdef exact,hf] [--decode] [--n16 I1,...|all] [--nv-codes wide|real]
//                         [--nvr I1,...|all] [--cw I1,...|all] [--nvr-map TEXT] [--cw-rule V]
//                         [--routes FILE] [--rd I1,...|all] [--rd-flags F1,...] [--nvl I1,...|all]
//   --nvl      NVFP4: also run these variants of the 16-row kernel with line bursts (indexes of mx::kNvl)
//   --routes   with --decode: more expert cases with the routing of FILE. Each line: NAME TOKENS and one row count
//              for each expert (128 numbers; their sum is 8 TOKENS, each is at most TOKENS). Lines that start
//              with # are skipped. For the routing of real rounds (MX_FAST_ROUTE_DUMP of the engine)
//   --rd       NVFP4 expert cases: also time these patterns of the read-only kernel (indexes of mxf::kRd,
//              kernels/fast_gemm_rd.cuh) on the 16-row tiles of the case (lines with "kernel": "RD")
//   --rd-flags the flag values of the read-only kernel to run for each pattern (default 0,3,4)
//   --nvr      NVFP4: also run these variants of the kernel with row tiles of 16 RT rows (indexes of mx::kNvr)
//   --cw       dense: also run these variants of the kernel with copy warps (indexes of mx::kDenseCw)
//   --nvr-map  the value of MX_FAST_NVR for the rule of the engine in this run (default: mx::kNvrMapDefault)
//   --cw-rule  the value of MX_FAST_CW for the rule of the engine in this run (default: mx::kDenseCwDefault)
//   --n16      NVFP4: also run these variants of the 16-row kernel (indexes of mx::kNv16)
//   --cold     before each timed round, a kernel reads 192 MiB of other device memory (not timed), so that the
//              weights of the round do not come from the L2 cache (128 MiB). This is the state of a layer
//              application in the engine: each application reads other weights. Without it, a repeated call
//              whose weights fit in L2 (decode rounds: 37 to 55 experts) is faster than the byte floor. Sets --reps 1
//   --nv-codes NVFP4 block scale codes of the synthetic weights. wide (default of --quick): 104 codes with equal
//              weight (0x08..0x6f). real (default of the other modes): codes 79..126 with the statistics of one expert matrix of the checkpoint
//              (measured 2026-12-09: 25 to 43 codes for each expert, the 16 most frequent cover 99.5 %): each expert
//              has a bell of codes with its own centre. The tables of the decode then have the cache behaviour of the model
//   --wdef     NVFP4 weight definitions to run (default exact,hf). exact: weight = bf16(inner value), the outer
//              scale multiplies the sum. hf: weight = bf16(inner value * outer scale) (the definitions `hf` and
//              `bf16` of mx_ref; the reference is k_dequant_nvfp4_scaled and no output scale). The JSON lines
//              have "wdef"
//   --decode   only the expert cases with the routing of decode rounds (docs/NODE_TABLE.md, sections 9 and 10):
//              dec8 (8 tokens, 37 distinct experts), dec16 (16, 55), spec8 (64, 78), spec16 (128, 90); each used
//              expert has 1 row or more, most have 1 to 3 rows in the plain rounds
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
#include <cmath>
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
#include "kernels/fast_gemm_rd.cuh"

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
    std::vector<int> abls, v2, e2, n16, nvr, cw, rd, nvl;
    std::vector<int> rd_flags = {0, 3, 4};
    std::string routes;
    std::string nvr_map = mx::kNvrMapDefault;
    int cw_rule = mx::kDenseCwDefault;
    bool real_codes = false, cold = false;
    int nv_codes = -1;   // --nv-codes: 0 wide, 1 real, -1 not given
    std::vector<int> wdefs = {0, 1};   // 0 = exact, 1 = hf (outer scale inside the weight)
    bool decode = false;
};

struct Totals {
    int cases = 0, bit_equal = 0, not_fast = 0;
};

const char* g_wdef = "exact";   // weight definition of the case in print_case
int g_rounds = 1;          // --rounds
// --cold: the buffer that k_flush reads before each timed round, or nullptr.
uint32_t* g_flush = nullptr;
constexpr int64_t kFlushWords = 192ll * 1024 * 1024 / 4;
uint32_t* g_flush_out = nullptr;
double g_last_med_ms = 0;  // median round of the last time_ms call

// Reads one word of each 32 bytes of the flush buffer.
__global__ void k_flush(const uint32_t* p, int64_t words, uint32_t* out) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (i < words && p[i] == 0xdeadbeefu) out[0] = 1u;
}

// Least round mean of g_rounds rounds; one round is `reps` launches between two synchronisations.
template <class F>
double time_ms(int reps, F&& run) {
    std::vector<double> ms;
    for (int r = 0; r < g_rounds; ++r) {
        if (g_flush) k_flush<<<static_cast<unsigned>((kFlushWords / 8 + 255) / 256), 256>>>(g_flush, kFlushWords, g_flush_out);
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
        std::printf("{\"bench\": \"mx_bench_kernels\", \"kernel\": \"%s\", \"abl_case\": \"%s\", \"impl\": %d, \"abl\": %d, \"shape\": \"%s\", \"wdef\": \"%s\", "
                    "\"tokens\": %d, \"rows\": %d, \"N\": %d, \"K\": %d, \"fast_ms\": %.5f, \"fast_med_ms\": %.5f, \"floor_ms\": %.5f, "
                    "\"pct_of_floor\": %.1f}\n",
                    kernel, name, impl, abl, shape, g_wdef, M, rows, N, K, fast_ms, g_last_med_ms, f.floor_ms, 100.0 * fast_ms / f.floor_ms);
        std::fflush(stdout);
        return;
    }
    std::printf("{\"bench\": \"mx_bench_kernels\", \"kernel\": \"%s\", \"case\": \"%s\", \"impl\": %d, \"shape\": \"%s\", \"wdef\": \"%s\", \"tokens\": %d, \"rows\": %d, "
                "\"N\": %d, \"K\": %d, \"experts_used\": %d, \"bit_equal\": %s, \"diff_values\": %lld, \"first_diff\": %lld, "
                "\"fast_launches\": %d, \"fast_ms\": %.5f, \"fast_med_ms\": %.5f, \"ref_ms\": %.5f, \"speedup\": %.2f, \"flops\": %.6e, \"read_bytes\": %.6e, "
                "\"floor_compute_ms\": %.5f, \"floor_bytes_ms\": %.5f, \"floor_ms\": %.5f, \"limit\": \"%s\", \"pct_of_floor\": %.1f, "
                "\"fast_tflops\": %.1f}\n",
                kernel, name, impl, shape, g_wdef, M, rows, N, K, experts_used, diff == 0 ? "true" : "false", static_cast<long long>(diff),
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
        // Then (--cw) the given variants of the kernel with copy warps.
        const int nv2 = static_cast<int>(opt.v2.size()), ncw = static_cast<int>(opt.cw.size());
        const int variants = impl == 2 ? 1 + nv2 + ncw : 1;
        for (int v = 0; v < variants; ++v) {
            fp.sw.impl = impl;
            fp.abl = 0;
            fp.force_dense2 = (v > 0 && v <= nv2) ? opt.v2[static_cast<size_t>(v) - 1] : -1;
            fp.force_cw = v > nv2 ? opt.cw[static_cast<size_t>(v - nv2) - 1] : (v > 0 ? -2 : -1);
            const int s2 = fp.force_dense2 >= 0 ? fp.force_dense2 : mx::dense_shape2_id(M, N, K);
            const uint64_t to_v1 = fp.cnt.v2_to_v1[mx::kFastDense], cw_before = fp.cnt.cw_calls;
            c_fast.fill(0x5A);
            const int launches = fp.dense(pf);
            cu(cudaDeviceSynchronize(), "dense");
            cu(cudaGetLastError(), "dense kernels");
            if (v > nv2 && fp.cnt.cw_calls == cw_before) continue;   // a forced copy-warp variant that cannot run this K
            // The name of the kernel that ran: a call that version 2 gave to version 1 has the version 1 name.
            const bool gave = fp.cnt.v2_to_v1[mx::kFastDense] != to_v1;
            const bool is_cw = fp.cnt.cw_calls != cw_before;
            const std::string shape_s = mx::fast_shape_label(impl, gave, fp.last_shape, mx::dense_shape_id(M) == mx::kShapeWide ? "wide" : "square");
            const char* shape = shape_s.c_str();
            const bool has_abl = is_cw ? mx::cw_has_abl(fp.force_cw >= 0 ? fp.force_cw : fp.sw.cw)
                                       : ((impl == 2 && !gave) ? mx::dense2_has_abl(s2) : mx::dense_shape_id(M) == mx::kShapeSquare);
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
                    if (is_cw && a != 2) continue;
                    fp.abl = a;
                    const double ms = time_ms(opt.reps, [&] { fp.dense(pf); });
                    print_case("DENSE", name, shape, M, M, N, K, 0, 0, -1, ms, 0.0, flops, bytes, 1, tot, impl, a);
                }
                fp.abl = 0;
            }
        }
    }
    fp.force_dense2 = -1;
    fp.force_cw = -1;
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

// Routing of a decode round: exactly `distinct` experts of `experts` have rows (a random subset). Each token has
// topk different experts. Each used expert gets one row first (in turn over the tokens); the other slots of a
// token get experts of the subset with a skew, so that most experts have few rows and some have many.
std::vector<int32_t> routed_ids(int tokens, int topk, int experts, int distinct) {
    if (distinct < topk || distinct > experts || distinct > tokens * topk) throw std::runtime_error("routed_ids: distinct");
    std::vector<int32_t> pool(static_cast<size_t>(experts));
    for (int e = 0; e < experts; ++e) pool[static_cast<size_t>(e)] = e;
    for (int i = experts - 1; i > 0; --i) std::swap(pool[static_cast<size_t>(i)], pool[rnd64() % static_cast<uint64_t>(i + 1)]);
    pool.resize(static_cast<size_t>(distinct));
    std::vector<std::vector<int32_t>> tok(static_cast<size_t>(tokens));
    for (int i = 0; i < distinct; ++i) tok[static_cast<size_t>(i % tokens)].push_back(pool[static_cast<size_t>(i)]);
    std::vector<int32_t> ids;
    for (int t = 0; t < tokens; ++t) {
        std::vector<int32_t>& v = tok[static_cast<size_t>(t)];
        while (static_cast<int>(v.size()) < topk) {
            const double u = static_cast<double>(rnd64() >> 11) / 9007199254740992.0;
            const int32_t e = pool[std::min<size_t>(static_cast<size_t>(u * u * distinct), static_cast<size_t>(distinct) - 1)];
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
        ids.insert(ids.end(), v.begin(), v.end());
    }
    return ids;
}

// Routing with a given row count for each expert: each token gets topk different experts. The experts are
// placed in descending order of their count, each one on the tokens that have the fewest experts so far.
std::vector<int32_t> ids_from_counts(const std::vector<int32_t>& counts, int tokens, int topk) {
    int64_t sum = 0;
    for (int32_t c : counts) {
        if (c < 0 || c > tokens) throw std::runtime_error("ids_from_counts: a count is below 0 or above the tokens");
        sum += c;
    }
    if (sum != static_cast<int64_t>(tokens) * topk) throw std::runtime_error("ids_from_counts: the counts do not sum to tokens * topk");
    std::vector<int> order(counts.size()), tord(static_cast<size_t>(tokens));
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[static_cast<size_t>(a)] > counts[static_cast<size_t>(b)]; });
    for (int t = 0; t < tokens; ++t) tord[static_cast<size_t>(t)] = t;
    std::vector<std::vector<int32_t>> tok(static_cast<size_t>(tokens));
    for (int e : order) {
        std::stable_sort(tord.begin(), tord.end(), [&](int a, int b) { return tok[static_cast<size_t>(a)].size() < tok[static_cast<size_t>(b)].size(); });
        for (int i = 0; i < counts[static_cast<size_t>(e)]; ++i) tok[static_cast<size_t>(tord[static_cast<size_t>(i)])].push_back(e);
    }
    std::vector<int32_t> ids;
    for (const auto& v : tok) {
        if (static_cast<int>(v.size()) != topk) throw std::runtime_error("ids_from_counts: no routing with these counts");
        ids.insert(ids.end(), v.begin(), v.end());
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
    Dev<float> d_slot_scale;
    Dev<unsigned int> d_inexact;
    std::vector<float> outer;
    void make(bool mx8, int experts, int n, int k, bool real_codes = false) {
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
        if (!mxfp8 && real_codes) {
            // Each expert has its own bell of codes: centre 100..114, standard deviation 3 codes, range 79..126.
            // This gives the measured statistics of one expert matrix of the checkpoint: about 27 codes in use,
            // the 8 most frequent codes cover about 86 % of the blocks and the 16 most frequent 99.5 %.
            const size_t per = static_cast<size_t>(N) * static_cast<size_t>(K / 16);
            for (int e = 0; e < E; ++e) {
                const double centre = 100.0 + static_cast<double>(rnd64() % 1401) / 100.0;
                double w[48], total = 0.0;
                for (int i = 0; i < 48; ++i) {
                    const double z = (79.0 + i - centre) / 3.0;
                    total += w[i] = std::exp(-0.5 * z * z);
                }
                uint32_t cum[48];
                double run = 0.0;
                for (int i = 0; i < 48; ++i) {
                    run += w[i];
                    cum[i] = static_cast<uint32_t>(run / total * 4294967295.0);
                }
                cum[47] = 0xffffffffu;
                uint8_t* b = hs.data() + static_cast<size_t>(e) * per;
                for (size_t i = 0; i < per; ++i) {
                    const uint32_t r = static_cast<uint32_t>(rnd64() >> 32);
                    b[i] = static_cast<uint8_t>(79 + (std::lower_bound(cum, cum + 48, r) - cum));
                }
            }
        }
        sc.upload(hs);
        wscratch.alloc(rows * K);
        d_slot_expert.alloc(static_cast<size_t>(E));
        d_slot_scale.alloc(static_cast<size_t>(E));
        d_inexact.alloc(1);
        d_inexact.fill(0);
        outer.resize(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) outer[static_cast<size_t>(e)] = 1.0e-4f * static_cast<float>(1 + (rnd64() % 1000));
    }
    const float* scale() const { return mxfp8 ? nullptr : outer.data(); }
};

// The reference expert launches (RefEngine::Impl::plan_tiles, dequant, gemm_group). inw (NVFP4): the outer scale
// is inside the weight (k_dequant_nvfp4_scaled, no output scale).
void ref_expert(ExpertWeights& ew, const std::vector<int32_t>& offs, const uint16_t* A, int64_t a_stride, const int32_t* rowidx, uint16_t* C,
                mx::GemmTile* d_tiles, std::vector<mx::GemmTile>& h_tiles, std::vector<int32_t>& h_slot_expert, bool inw = false) {
    const int slots = mx::make_tiles(offs, ew.scale(), h_tiles, h_slot_expert);
    cu(cudaMemcpy(ew.d_slot_expert.p, h_slot_expert.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slots");
    if (inw) {
        std::vector<float> h_slot_scale(static_cast<size_t>(slots));
        for (int s = 0; s < slots; ++s) h_slot_scale[static_cast<size_t>(s)] = ew.outer[static_cast<size_t>(h_slot_expert[static_cast<size_t>(s)])];
        cu(cudaMemcpy(ew.d_slot_scale.p, h_slot_scale.data(), static_cast<size_t>(slots) * 4, cudaMemcpyHostToDevice), "copy slot scales");
    }
    cu(cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(mx::GemmTile), cudaMemcpyHostToDevice), "copy tiles");
    if (ew.mxfp8) {
        const int64_t per = static_cast<int64_t>(ew.N) * ew.K;
        mxk::k_dequant_mxfp8<<<dim3(static_cast<unsigned>((per + 255) / 256), slots), 256>>>(ew.w.p, ew.sc.p, ew.d_slot_expert.p, ew.wscratch.p,
                                                                                               ew.N, ew.K, ew.d_inexact.p);
    } else {
        const int64_t per = static_cast<int64_t>(ew.N) * (ew.K / 2);
        const dim3 grid(static_cast<unsigned>((per + 255) / 256), slots);
        if (inw) mxk::k_dequant_nvfp4_scaled<<<grid, 256>>>(ew.w.p, ew.sc.p, ew.d_slot_expert.p, ew.d_slot_scale.p, ew.wscratch.p, ew.N, ew.K);
        else mxk::k_dequant_nvfp4<<<grid, 256>>>(ew.w.p, ew.sc.p, ew.d_slot_expert.p, ew.wscratch.p, ew.N, ew.K);
    }
    mxk::GemmArgs p{A, a_stride, rowidx, ew.wscratch.p, 0, ew.N, ew.K, C, ew.N, 1, (ew.mxfp8 || inw) ? 0 : 1, 1.0f};
    const int warps = 4, cols = MXK_GEMM_COLS * warps;
    dim3 grid(static_cast<unsigned>((ew.N + cols - 1) / cols), static_cast<unsigned>(h_tiles.size()));
    mxk::k_gemm_group<<<grid, 32 * warps>>>(p, d_tiles);
}

// gate_up: the sorted rows read the token rows through rowtok (K = hidden size). Else row r reads A row r.
// distinct > 0: the routing of a decode round with this number of used experts (routed_ids).
// counts: the row count of each expert (ids_from_counts), or nullptr.
void bench_expert(const char* name, ExpertWeights& ew, int tokens, int topk, bool gate_up, const Options& opt, mx::FastPath& fp, Totals& tot,
                  int distinct = 0, const std::vector<int32_t>* counts = nullptr) {
    const int R = tokens * topk;
    const std::vector<int32_t> ids = counts ? ids_from_counts(*counts, tokens, topk)
                                            : (distinct > 0 ? routed_ids(tokens, topk, ew.E, distinct) : synthetic_ids(tokens, topk, ew.E));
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
    int used = 0;
    for (int e = 0; e < ew.E; ++e) used += rows.offs[static_cast<size_t>(e) + 1] > rows.offs[static_cast<size_t>(e)] ? 1 : 0;
    const double wbytes = static_cast<double>(ew.mxfp8 ? mx::weight_bytes_mxfp8(ew.N, ew.K) : mx::weight_bytes_nvfp4(ew.N, ew.K));
    const double bytes = used * wbytes + static_cast<double>(gate_up ? tokens : R) * ew.K * 2.0;
    const double flops = mx::gemm_flops(R, ew.N, ew.K);
    const char* kernel = ew.mxfp8 ? "EXPERT_MXFP8" : "EXPERT_NVFP4";
    {
        // The routing of the case: experts with rows, 16-row tiles, and the experts by row count.
        int h[5] = {0, 0, 0, 0, 0}, most = 0;
        for (int e = 0; e < ew.E; ++e) {
            const int n = rows.offs[static_cast<size_t>(e) + 1] - rows.offs[static_cast<size_t>(e)];
            most = n > most ? n : most;
            if (n > 0) h[n <= 4 ? 0 : (n <= 16 ? 1 : (n <= 32 ? 2 : (n <= 64 ? 3 : 4)))]++;
        }
        std::printf("{\"bench\": \"mx_bench_kernels\", \"route\": \"%s\", \"tokens\": %d, \"rows\": %d, \"experts_used\": %d, \"tiles16\": %lld, "
                    "\"most_rows\": %d, \"experts_1_4\": %d, \"experts_5_16\": %d, \"experts_17_32\": %d, \"experts_33_64\": %d, \"experts_65_up\": %d}\n",
                    name, tokens, R, used, static_cast<long long>(mx::count_row_tiles(rows.offs, 16)), most, h[0], h[1], h[2], h[3], h[4]);
    }
    if (!ew.mxfp8 && !opt.rd.empty() && !opt.quick) {
        // Read-only kernel on the 16-row tiles of the case (kernels/fast_gemm_rd.cuh).
        std::vector<mx::GemmTile> tl;
        mx::make_row_tiles(rows.offs, nullptr, 16, tl);
        Dev<mx::GemmTile> d_tl(tl.size());
        d_tl.upload(tl);
        const dim3 grid(static_cast<unsigned>((ew.N + 127) / 128), static_cast<unsigned>(tl.size()));
        Dev<uint32_t> sink(static_cast<size_t>(grid.x) * grid.y);
        const mxf::FastGemmArgs a{A.p, ew.K, rowidx, ew.w.p, ew.sc.p, 0, ew.N, ew.K, c_fast.p, ew.N, 1, 0};
        const mxf::Nv16Args na{a, nullptr, nullptr, nullptr, nullptr};
        for (int v : opt.rd) {
            for (int f : opt.rd_flags) {
                const double ms = time_ms(opt.reps, [&] { mxf::launch_nv_rd(v, grid, na, d_tl.p, f, ew.E, sink.p); });
                cu(cudaGetLastError(), "read-only kernel");
                const double code = static_cast<double>(ew.N) * (ew.K / 2), sc = (f & 1) ? static_cast<double>(ew.N) * (ew.K / 16) : 0.0;
                const double distinct_bytes = used * (code + sc), asked_bytes = static_cast<double>(tl.size()) * (code + sc);
                std::printf("{\"bench\": \"mx_bench_kernels\", \"kernel\": \"RD\", \"abl_case\": \"%s\", \"shape\": \"%s\", \"flags\": %d, \"tokens\": %d, "
                            "\"rows\": %d, \"N\": %d, \"K\": %d, \"experts_used\": %d, \"tiles16\": %zu, \"fast_ms\": %.5f, \"fast_med_ms\": %.5f, "
                            "\"distinct_bytes\": %.0f, \"gb_s_distinct\": %.1f, \"gb_s_asked\": %.1f, \"pct_of_byte_floor\": %.1f}\n",
                            name, mxf::kRd[v].name, f, tokens, R, ew.N, ew.K, used, tl.size(), ms, g_last_med_ms, distinct_bytes,
                            distinct_bytes / (ms * 1e-3) / 1e9, asked_bytes / (ms * 1e-3) / 1e9, 100.0 * ms / (distinct_bytes / mx::kPeakReadBytes * 1e3));
                std::fflush(stdout);
            }
        }
    }
  for (int wd : opt.wdefs) {
    const bool inw = wd == 1;
    if (ew.mxfp8 && wd != opt.wdefs[0]) continue;   // MXFP8 has one definition: run it one time
    if (inw && ew.mxfp8) g_wdef = "exact";
    else g_wdef = inw ? "hf" : "exact";
    const bool inw_k = inw && !ew.mxfp8;
    c_ref.fill(0xA5);
    ref_expert(ew, rows.offs, A.p, ew.K, rowidx, c_ref.p, d_tiles.p, h_tiles, h_slot_expert, inw_k);
    cu(cudaDeviceSynchronize(), "expert ref");
    const std::vector<uint16_t> h_ref = c_ref.download();
    auto run_fast = [&] { return fp.expert(ew.mxfp8, A.p, ew.K, rowidx, ew.w.p, ew.sc.p, rows.offs, ew.scale(), ew.N, ew.K, c_fast.p, ew.N, inw_k); };
    double ref_ms = -1;
    for (int impl : opt.impls) {
        if (inw_k && impl != 2) continue;   // version 1 has no kernel for this definition
        const int ne2 = static_cast<int>(opt.e2.size()), nn16 = ew.mxfp8 ? 0 : static_cast<int>(opt.n16.size());
        const int nnvr = ew.mxfp8 ? 0 : static_cast<int>(opt.nvr.size());
        const int nnvl = ew.mxfp8 ? 0 : static_cast<int>(opt.nvl.size());
        const int variants = impl == 2 ? 1 + ne2 + nn16 + nnvr + nnvl : 1;
        for (int v = 0; v < variants; ++v) {
            fp.sw.impl = impl;
            fp.abl = 0;
            // v = 0: the rule of the engine. Then the forced k_gemm2 variants, then the forced 16-row variants.
            fp.force_expert2 = (v > 0 && v <= ne2) ? opt.e2[static_cast<size_t>(v) - 1] : -1;
            fp.force_nv16 = (v > ne2 && v <= ne2 + nn16) ? opt.n16[static_cast<size_t>(v - ne2) - 1] : (v > 0 ? -2 : -1);
            // Then the forced variants of the kernel with row tiles of 16 RT rows.
            fp.force_nvr = (v > ne2 + nn16 && v <= ne2 + nn16 + nnvr) ? opt.nvr[static_cast<size_t>(v - ne2 - nn16) - 1] : (v > 0 ? -2 : -1);
            // Then the forced variants of the 16-row kernel with line bursts.
            fp.force_nvl = v > ne2 + nn16 + nnvr ? opt.nvl[static_cast<size_t>(v - ne2 - nn16 - nnvr) - 1] : (v > 0 ? -2 : -1);
            const int e2 = fp.force_expert2 >= 0 ? fp.force_expert2 : mx::expert_shape2_rule(R, used, mx::count_row_tiles(rows.offs, 16), ew.mxfp8);
            if (inw_k && fp.force_expert2 >= 0 && !mx::expert2_scaled_ok(e2)) continue;
            const int kid = ew.mxfp8 ? mx::kFastExpertMxfp8 : mx::kFastExpertNvfp4;
            const uint64_t to_v1 = fp.cnt.v2_to_v1[kid];
            c_fast.fill(0x5A);
            const int launches = run_fast();
            cu(cudaDeviceSynchronize(), "expert");
            cu(cudaGetLastError(), "expert kernels");
            if (inw_k && v > 0 && launches == 0) continue;   // a forced variant that cannot run this K
            const bool is_v2 = impl == 2 && fp.cnt.v2_to_v1[kid] == to_v1;
            const std::string shape_s = mx::fast_shape_label(impl, !is_v2, fp.last_shape, "wide+square");
            const char* shape = shape_s.c_str();
            const bool is_n16 = is_v2 && shape_s.rfind("n16", 0) == 0;
            bool is_nvr = false, nvr_abl = false;
            for (int i = 0; is_v2 && i < mx::kNvrCount; ++i)
                if (shape_s == mx::kNvr[i].name) {
                    is_nvr = true;
                    nvr_abl = mx::nvr_has_abl(i);
                }
            bool is_nvl = false, nvl_abl = false;
            for (int i = 0; is_v2 && i < mx::kNvlCount; ++i)
                if (shape_s == mx::kNvl[i].name) {
                    is_nvl = true;
                    nvl_abl = mx::nvl_has_abl(i);
                }
            if (v > ne2 + nn16 && v <= ne2 + nn16 + nnvr && !is_nvr) continue;   // a forced variant that cannot run this K
            if (v > ne2 + nn16 + nnvr && !is_nvl) continue;
            int64_t first = -1;
            const int64_t diff = launches > 0 ? count_diff(h_ref, c_fast.download(), &first) : -1;
            double fast_ms = 0, fast_med = 0;
            if (launches > 0 && !opt.quick) {
                fast_ms = time_ms(opt.reps, [&] { run_fast(); });
                fast_med = g_last_med_ms;
                if (ref_ms < 0) ref_ms = time_ms(opt.reps, [&] { ref_expert(ew, rows.offs, A.p, ew.K, rowidx, c_ref.p, d_tiles.p, h_tiles, h_slot_expert, inw_k); });
            }
            print_case(kernel, name, shape, tokens, R, ew.N, ew.K, used, diff, first, fast_ms, ref_ms < 0 ? 0.0 : ref_ms, flops, bytes, launches, tot, impl, -1, fast_med);
            if ((is_n16 || (is_nvl ? nvl_abl : (is_nvr ? nvr_abl : (is_v2 ? mx::expert2_has_abl(e2) : impl == 1)))) && launches > 0 && !opt.quick) {
                for (int a : opt.abls) {
                    if (is_n16 && a != 1) continue;
                    if (is_nvl && a != 1 && a != 4 && a != 5) continue;
                    if (is_nvr && a != 1 && a != 2 && a != 4 && a != 5 && a != 8 && a != 16 && a != 17 && a != 21 && a != 29 && a != 32 && a != 33) continue;
                    fp.abl = a;
                    const double ms = time_ms(opt.reps, [&] { run_fast(); });
                    print_case(kernel, name, shape, tokens, R, ew.N, ew.K, used, 0, -1, ms, 0.0, flops, bytes, 1, tot, impl, a);
                }
                fp.abl = 0;
            }
        }
    }
  }
    g_wdef = "exact";
    fp.force_nv16 = -1;
    fp.force_nvr = -1;
    fp.force_nvl = -1;
    fp.force_expert2 = -1;
}

// The cases of --routes.
struct RouteCase {
    std::string name;
    int tokens = 0;
    std::vector<int32_t> counts;
};
std::vector<RouteCase> read_routes(const std::string& path, int experts) {
    std::vector<RouteCase> out;
    if (path.empty()) return out;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) throw std::runtime_error("--routes: cannot open " + path);
    std::vector<char> line(1 << 16);
    while (std::fgets(line.data(), static_cast<int>(line.size()), f)) {
        char* s = line.data();
        while (*s == ' ' || *s == '\t') ++s;
        if (*s == '#' || *s == '\n' || *s == 0) continue;
        RouteCase rc;
        char nm[128];
        int used = 0;
        if (std::sscanf(s, "%127s %d%n", nm, &rc.tokens, &used) != 2) {
            std::fclose(f);
            throw std::runtime_error("--routes: bad line in " + path);
        }
        rc.name = nm;
        s += used;
        for (int e = 0; e < experts; ++e) {
            char* end = nullptr;
            const long v = std::strtol(s, &end, 10);
            if (end == s) {
                std::fclose(f);
                throw std::runtime_error("--routes: too few counts for " + rc.name);
            }
            rc.counts.push_back(static_cast<int32_t>(v));
            s = end;
        }
        out.push_back(rc);
    }
    std::fclose(f);
    return out;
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
        else if (k == "--decode") o.decode = true;
        else if (k == "--cold") o.cold = true;
        else if (k == "--nv-codes") {
            const std::string v = val();
            if (v != "wide" && v != "real") throw std::runtime_error("--nv-codes: wide or real");
            o.nv_codes = v == "real" ? 1 : 0;
        }
        else if (k == "--wdef") {
            const std::string v = val();
            o.wdefs.clear();
            if (v.find("exact") != std::string::npos) o.wdefs.push_back(0);
            if (v.find("hf") != std::string::npos) o.wdefs.push_back(1);
            if (o.wdefs.empty()) throw std::runtime_error("--wdef: exact, hf or exact,hf");
        }
        else if (k == "--nvr-map") o.nvr_map = val();
        else if (k == "--routes") o.routes = val();
        else if (k == "--cw-rule") o.cw_rule = std::atoi(val().c_str());
        else if (k == "--no-unembed") o.unembed = false;
        else if (k == "--reps") o.reps = std::max(1, std::atoi(val().c_str()));
        else if (k == "--rounds") g_rounds = std::max(1, std::atoi(val().c_str()));
        else if (k == "--only") o.only = val();
        else if (k == "--case") o.name_filter = val();
        else if (k == "--impl" || k == "--abl" || k == "--v2" || k == "--e2" || k == "--n16" || k == "--nvr" || k == "--cw" || k == "--rd" || k == "--rd-flags" || k == "--nvl") {
            std::vector<int>& dst = k == "--impl" ? o.impls : k == "--abl" ? o.abls : k == "--v2" ? o.v2 : k == "--e2" ? o.e2 : k == "--n16" ? o.n16 : k == "--nvr" ? o.nvr : k == "--rd" ? o.rd : k == "--rd-flags" ? o.rd_flags : k == "--nvl" ? o.nvl : o.cw;
            dst.clear();
            const std::string v = val();
            const int count = k == "--v2" ? mx::kDense2Count : k == "--e2" ? mx::kExpert2Count : k == "--n16" ? mx::kNv16Count : k == "--nvr" ? mx::kNvrCount : k == "--cw" ? mx::kDenseCwCount : k == "--rd" ? mxf::kRdCount : k == "--nvl" ? mx::kNvlCount : 0;
            if (v == "all" && count > 0) {
                for (int i = 0; i < count; ++i) dst.push_back(i);
                continue;
            }
            size_t p = 0;
            while (p < v.size()) {
                const size_t c = v.find(',', p);
                const int x = std::atoi(v.substr(p, c == std::string::npos ? std::string::npos : c - p).c_str());
                if (k == "--impl" && x != 1 && x != 2) throw std::runtime_error("--impl: each value must be 1 or 2");
                if (count > 0 && (x < 0 || x >= count))
                    throw std::runtime_error(k + ": no such variant");
                if (k == "--rd-flags" && (x < 0 || x > 7)) throw std::runtime_error("--rd-flags: each value must be 0..7");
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
    if (o.cold) o.reps = 1;
    o.real_codes = o.nv_codes < 0 ? !o.quick : o.nv_codes == 1;
    if (!o.only.empty() && o.only != "dense" && o.only != "nvfp4" && o.only != "mxfp8") throw std::runtime_error("--only: dense, nvfp4 or mxfp8");
    return o;
}

int run(const Options& opt) {
    cudaDeviceProp prop;
    cu(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    mx::FastSwitches sw;   // all fast kernels on: this tool compares the two paths itself
    mx::parse_nvr_map(opt.nvr_map.c_str(), sw);
    sw.cw = opt.cw_rule;
    mx::FastPath fp(sw);
    Totals tot;
    Dev<uint32_t> flush_buf, flush_out;
    if (opt.cold) {
        flush_buf.alloc(static_cast<size_t>(kFlushWords));
        flush_buf.fill(0);
        flush_out.alloc(1);
        g_flush = flush_buf.p;
        g_flush_out = flush_out.p;
    }
    std::printf("{\"bench\": \"mx_bench_kernels\", \"cold\": %d, \"nv_codes\": \"%s\", \"device\": \"%s\", \"sms\": %d, \"mode\": \"%s\", \"reps\": %d, "
                "\"peak_bf16_tflops\": %.1f, \"peak_read_gb_s\": %.0f, \"smem_per_block_optin\": %zu, \"smem_per_sm\": %zu, "
                "\"regs_per_sm\": %d, \"l2_bytes\": %d}\n",
                opt.cold ? 1 : 0, opt.real_codes ? "real" : "wide", prop.name, prop.multiProcessorCount, opt.quick ? "quick" : "full", opt.reps, mx::kPeakBf16Flops / 1e12, mx::kPeakReadBytes / 1e9,
                prop.sharedMemPerBlockOptin, prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor, prop.l2CacheSize);
    const int D = Model::kHidden, J = Model::kInter;
    auto want = [&](const char* name) { return opt.name_filter.empty() || std::string(name).find(opt.name_filter) != std::string::npos; };
    if (opt.decode) {
        struct DecodeCase {
            const char* name;
            int tokens, distinct;
        };
        const DecodeCase dc[] = {{"dec8", 8, 37}, {"dec16", 16, 55}, {"spec8", 64, 78}, {"spec16", 128, 90}};
        const std::vector<RouteCase> routes = read_routes(opt.routes, Model::kExperts);
        for (int m = 0; m < 2; ++m) {
            if (!opt.only.empty() && opt.only != (m ? "mxfp8" : "nvfp4")) continue;
            ExpertWeights w13, w2;
            w13.make(m != 0, Model::kExperts, 2 * J, D, opt.real_codes);
            w2.make(m != 0, Model::kExperts, D, J, opt.real_codes);
            for (const DecodeCase& c : dc) {
                const std::string n13 = std::string(c.name) + "_gate_up_w13", n2 = std::string(c.name) + "_down_w2";
                if (want(n13.c_str())) bench_expert(n13.c_str(), w13, c.tokens, Model::kTopK, true, opt, fp, tot, c.distinct);
                if (want(n2.c_str())) bench_expert(n2.c_str(), w2, c.tokens, Model::kTopK, false, opt, fp, tot, c.distinct);
            }
            for (const RouteCase& rc : routes) {
                const std::string n13 = rc.name + "_gate_up_w13", n2 = rc.name + "_down_w2";
                if (want(n13.c_str())) bench_expert(n13.c_str(), w13, rc.tokens, Model::kTopK, true, opt, fp, tot, 0, &rc.counts);
                if (want(n2.c_str())) bench_expert(n2.c_str(), w2, rc.tokens, Model::kTopK, false, opt, fp, tot, 0, &rc.counts);
            }
        }
    } else if (opt.quick) {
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
                w13.make(m != 0, Model::kExperts, 2 * J, D, opt.real_codes);
                for (int T : opt.tokens) bench_expert("gate_up_w13", w13, T, Model::kTopK, true, opt, fp, tot);
            }
            if (want("down_w2")) {
                ExpertWeights w2;
                w2.make(m != 0, Model::kExperts, D, J, opt.real_codes);
                for (int T : opt.tokens) bench_expert("down_w2", w2, T, Model::kTopK, false, opt, fp, tot);
            }
        }
    }
    g_flush = nullptr;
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
