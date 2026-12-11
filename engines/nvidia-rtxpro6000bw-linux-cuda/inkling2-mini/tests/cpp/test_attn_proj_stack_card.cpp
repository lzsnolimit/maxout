// Card test and isolated benchmark of node Q1 (kernels/fast_gemm_stack.cuh, src/engine/attn_proj_stack.cuh) on
// synthetic inputs (no checkpoint): the attention projections of one layer application of a prefill chunk with
// the sizes of the model (K = 2,304; outputs 3,072 + 3,072 + 384 + 1,024 + 1,024 + 24, and 32 + 32 more in a
// global layer; three inputs). Compiled as CUDA (cmake/q1.cmake).
// Usage: test_attn_proj_stack_card [--rows LIST] [--reps K] [--wsets N] [--seed S] [--no-bench] [--abl]
//   check  for each row count of LIST (default 2048,300,1) and for the local and the global part list: the stacked
//          launch and the present launches (mx::FastPath::dense with the rule of the engine, one launch for each
//          projection) against the reference kernel mxk::k_gemm_mma, bit for bit, and the stacked launch against
//          the present launches. Lines "check NAME rows R parts P diffs D of N". Exit code 1 when a value is
//          different.
//   bench  for each row count of LIST with at least 32 rows: K timed layer applications (default 20) after 2
//          warm-up runs, one synchronisation for each layer application, in the order present, stack, present.
//          "warm": one weight set (the weights stay in the L2 cache, as in tools/mx_bench_kernels). "cold": N weight
//          sets (default 6, about 240 MB: more than the L2 cache) used in turn, so that each layer application
//          reads its weights from device memory, as a prefill chunk does. Run it under the exclusive card lock.
//          Lines "bench NAME rows R parts P us_min us_median TFLOPS_of_min".
//          Lines "part NAME N us_min" give each present launch alone (warm).
//   --abl  the stacked launch with no tensor-core instruction (wrong output): the time of the copies, the operand
//          loads and the barriers alone (2 CTAs on each SM, as the product kernel).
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

#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"
#include "engine/fast_path.cuh"
#include "engine/attn_proj_stack.cuh"

namespace {

using namespace mx;
constexpr int D = 2304;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(p);
}
// Pseudo-random BF16 values in (-scale, scale) on the device, with some zeros and negative zeros.
__global__ void k_fill(uint16_t* p, int64_t n, uint64_t seed, float scale) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t x = (static_cast<uint64_t>(i) + seed) * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    const uint32_t r = static_cast<uint32_t>(x);
    const float f = (static_cast<float>(r >> 8) / 8388608.0f - 1.0f) * scale;
    p[i] = (x >> 32) % 37 == 0 ? 0x0000u : ((x >> 32) % 41 == 0 ? 0x8000u : f32_to_bf16(f));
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
double timed_us(F&& f, const char* what) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    sync(what);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}
struct Stat {
    double mn, med;
};
Stat stat(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2]};
}
std::vector<uint16_t> host(const uint16_t* d, size_t n) {
    std::vector<uint16_t> h(n);
    cu(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost), "copy out");
    return h;
}
size_t diffs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t c = a.size() == b.size() ? 0 : 1;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) c += a[i] != b[i];
    return c;
}

struct Proj {
    const char* name;
    int input;   // 0 = q input, 1 = k input, 2 = v input
    int N;
};
// The order of the hook of the engine (RefEngine::Impl::q1_attn_proj).
const Proj kProj[8] = {{"wq", 0, 3072}, {"wgate", 0, 3072}, {"wr", 0, 384}, {"wk", 1, 1024}, {"wv", 2, 1024}, {"wsink", 0, 24}, {"k_dynw", 1, 32}, {"v_dynw", 2, 32}};

struct Set {
    const uint16_t* W[8];   // one weight set
};

// The parts of one layer application: inputs x, weights of set s, outputs c.
mxf::StackArgs stack_args(int parts, int rows, const uint16_t* const* x, const Set& s, uint16_t* const* c) {
    mxf::StackArgs a{};
    for (int i = 0; i < parts; ++i) a.part[a.parts++] = mxf::StackPart{x[kProj[i].input], s.W[i], c[i], D, kProj[i].N, kProj[i].N, 0};
    a.M = rows;
    a.K = D;
    return a;
}
// The present launches (one for each projection). Returns the number of launches.
int present(FastPath& fast, int parts, int rows, const uint16_t* const* x, const Set& s, uint16_t* const* c) {
    int n = 0;
    for (int i = 0; i < parts; ++i) {
        const mxk::GemmArgs p{x[kProj[i].input], D, nullptr, s.W[i], rows, kProj[i].N, D, c[i], kProj[i].N, 1, 0, 1.0f};
        if (fast.dense(p) == 0) throw std::runtime_error("the fast dense kernel did not run (switches?)");
        ++n;
    }
    return n;
}
void reference(int parts, int rows, const uint16_t* const* x, const Set& s, uint16_t* const* c) {
    for (int i = 0; i < parts; ++i) {
        const mxk::GemmArgs p{x[kProj[i].input], D, nullptr, s.W[i], rows, kProj[i].N, D, c[i], kProj[i].N, 1, 0, 1.0f};
        const int warps = 4, cols = MXK_GEMM_COLS * warps;
        mxk::k_gemm_mma<<<dim3(static_cast<unsigned>((p.N + cols - 1) / cols), static_cast<unsigned>((rows + 15) / 16)), 32 * warps>>>(p);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows_list = {2048, 300, 1};
    int reps = 20, wsets = 6;
    uint64_t seed = 1;
    bool bench = true, abl = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
                return argv[++i];
            };
            if (k == "--rows") {
                rows_list.clear();
                const std::string v = val();
                for (size_t p = 0; p < v.size();) {
                    const size_t e = v.find(',', p) == std::string::npos ? v.size() : v.find(',', p);
                    rows_list.push_back(std::atoi(v.substr(p, e - p).c_str()));
                    p = e + 1;
                }
            } else if (k == "--reps") reps = std::atoi(val().c_str());
            else if (k == "--wsets") wsets = std::atoi(val().c_str());
            else if (k == "--seed") seed = std::strtoull(val().c_str(), nullptr, 10);
            else if (k == "--no-bench") bench = false;
            else if (k == "--abl") abl = true;
            else throw std::runtime_error("unknown option " + k);
        }
        if (rows_list.empty() || reps < 1 || wsets < 1 || wsets > 64) throw std::runtime_error("bad number");
        int max_rows = 0;
        for (int r : rows_list) {
            if (r < 1 || r > 65536) throw std::runtime_error("rows must be 1..65536");
            max_rows = std::max(max_rows, r);
        }

        int sms = 0;
        cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "attribute");
        std::printf("device: %d SMs; stacked tile %d x %d, shared memory %d B, %d threads\n", sms, kQ1Rows, kQ1Cols, Q1Layout::bytes, Q1Layout::NT);

        // Inputs: three, as in a global layer or a loop pass (in a local layer of pass 0 they are one buffer).
        const uint16_t* x[3];
        for (int i = 0; i < 3; ++i) x[i] = dev_bf16(static_cast<size_t>(max_rows) * D, seed * 1000 + i, 1.0f);
        std::vector<Set> sets(static_cast<size_t>(wsets));
        for (int s = 0; s < wsets; ++s)
            for (int i = 0; i < 8; ++i) sets[s].W[i] = dev_bf16(static_cast<size_t>(kProj[i].N) * D, seed * 1000 + 100 + s * 8 + i, 0.05f);
        uint16_t *c_new[8], *c_old[8], *c_ref[8];
        for (int i = 0; i < 8; ++i) {
            const size_t n = static_cast<size_t>(max_rows) * kProj[i].N;
            c_new[i] = dev<uint16_t>(n);
            c_old[i] = dev<uint16_t>(n);
            c_ref[i] = dev<uint16_t>(n);
        }
        sync("setup");

        FastPath fast;                // the switches of the environment (default: the rule of the engine)
        Q1Switches qs;
        qs.min_rows = 1;              // the test runs the stacked launch at each row count
        AttnProjStack q1(qs);
        int bad = 0;

        for (int rows : rows_list) {
            for (int parts : {6, 8}) {
                for (int i = 0; i < parts; ++i) {
                    const size_t bytes = static_cast<size_t>(rows) * kProj[i].N * 2;
                    cu(cudaMemset(c_new[i], 0xff, bytes), "memset");
                    cu(cudaMemset(c_old[i], 0xee, bytes), "memset");
                    cu(cudaMemset(c_ref[i], 0xdd, bytes), "memset");
                }
                mxf::StackArgs a = stack_args(parts, rows, x, sets[0], c_new);
                if (q1.run(a) != 1) throw std::runtime_error("the stacked launch did not run");
                sync("stack");
                present(fast, parts, rows, x, sets[0], c_old);
                sync("present");
                reference(parts, rows, x, sets[0], c_ref);
                sync("reference");
                size_t d_nr = 0, d_or = 0, d_no = 0, total = 0;
                for (int i = 0; i < parts; ++i) {
                    const size_t n = static_cast<size_t>(rows) * kProj[i].N;
                    const std::vector<uint16_t> hn = host(c_new[i], n), ho = host(c_old[i], n), hr = host(c_ref[i], n);
                    d_nr += diffs(hn, hr);
                    d_or += diffs(ho, hr);
                    d_no += diffs(hn, ho);
                    total += n;
                }
                std::printf("check stack_vs_ref rows %d parts %d diffs %zu of %zu\n", rows, parts, d_nr, total);
                std::printf("check present_vs_ref rows %d parts %d diffs %zu of %zu\n", rows, parts, d_or, total);
                std::printf("check stack_vs_present rows %d parts %d diffs %zu of %zu\n", rows, parts, d_no, total);
                bad += (d_nr != 0) + (d_or != 0) + (d_no != 0);
                // The compare mode of the engine on the same data: 0 different values on the device.
                q1.check_save(a);
                present(fast, parts, rows, x, sets[0], c_new);
                q1.check_compare(a);
                sync("compare mode");
            }
        }
        const uint64_t cd = q1.check_diffs();
        std::printf("check compare_mode runs %llu diffs %llu\n", static_cast<unsigned long long>(q1.cnt.check_runs), static_cast<unsigned long long>(cd));
        bad += cd != 0;
        // The compare mode counts a changed value.
        {
            const int rows = rows_list.front();
            mxf::StackArgs a = stack_args(6, rows, x, sets[0], c_new);
            q1.run(a);
            q1.check_save(a);
            sync("stack");
            uint16_t v = 0;   // one value of the last part gets another low bit
            cu(cudaMemcpy(&v, c_new[5], 2, cudaMemcpyDeviceToHost), "copy out");
            v ^= 1u;
            cu(cudaMemcpy(c_new[5], &v, 2, cudaMemcpyHostToDevice), "copy in");
            q1.check_compare(a);
            sync("compare mode");
            const uint64_t cd2 = q1.check_diffs();
            std::printf("check compare_mode_counts_a_change diffs %llu (expected %llu)\n", static_cast<unsigned long long>(cd2), static_cast<unsigned long long>(cd + 1));
            bad += cd2 != cd + 1;
        }

        if (bench) {
            for (int rows : rows_list) {
                if (rows < 32) continue;
                for (int parts : {6, 8}) {
                    double cols = 0;
                    for (int i = 0; i < parts; ++i) cols += kProj[i].N;
                    const double flop = 2.0 * rows * D * cols;
                    for (int cold = 0; cold < 2; ++cold) {
                        const int ns = cold ? wsets : 1;
                        std::vector<double> t_old1, t_new, t_old2;
                        auto run_old = [&](int r) { present(fast, parts, rows, x, sets[static_cast<size_t>(r % ns)], c_old); };
                        auto run_new = [&](int r) {
                            mxf::StackArgs a = stack_args(parts, rows, x, sets[static_cast<size_t>(r % ns)], c_new);
                            if (q1.run(a) != 1) throw std::runtime_error("the stacked launch did not run");
                        };
                        for (int r = 0; r < 2; ++r) timed_us([&] { run_old(r); }, "warm-up");
                        for (int r = 0; r < reps; ++r) t_old1.push_back(timed_us([&] { run_old(r); }, "present"));
                        for (int r = 0; r < 2; ++r) timed_us([&] { run_new(r); }, "warm-up");
                        for (int r = 0; r < reps; ++r) t_new.push_back(timed_us([&] { run_new(r); }, "stack"));
                        for (int r = 0; r < reps; ++r) t_old2.push_back(timed_us([&] { run_old(r); }, "present"));
                        const Stat o1 = stat(t_old1), nw = stat(t_new), o2 = stat(t_old2);
                        const char* tag = cold ? "cold" : "warm";
                        std::printf("bench present_%s_1 rows %d parts %d %.1f %.1f %.1f\n", tag, rows, parts, o1.mn, o1.med, flop / (o1.mn * 1e-6) / 1e12);
                        std::printf("bench stack_%s rows %d parts %d %.1f %.1f %.1f\n", tag, rows, parts, nw.mn, nw.med, flop / (nw.mn * 1e-6) / 1e12);
                        std::printf("bench present_%s_2 rows %d parts %d %.1f %.1f %.1f\n", tag, rows, parts, o2.mn, o2.med, flop / (o2.mn * 1e-6) / 1e12);
                        const double om = std::min(o1.mn, o2.mn);
                        std::printf("gain %s rows %d parts %d: present %.1f us, stack %.1f us, saved %.1f us for each layer application (ratio %.3f)\n", tag, rows,
                                    parts, om, nw.mn, om - nw.mn, om / nw.mn);
                    }
                }
                // Each present launch alone (warm), with the variant that the rule gave it.
                for (int i = 0; i < 8; ++i) {
                    const mxk::GemmArgs p{x[kProj[i].input], D, nullptr, sets[0].W[i], rows, kProj[i].N, D, c_old[i], kProj[i].N, 1, 0, 1.0f};
                    std::vector<double> t;
                    timed_us([&] { fast.dense(p); }, "warm-up");
                    for (int r = 0; r < reps; ++r) t.push_back(timed_us([&] { fast.dense(p); }, "part"));
                    std::printf("part %s rows %d N %d variant %s %.1f\n", kProj[i].name, rows, kProj[i].N, fast.last_shape, stat(t).mn);
                }
                if (abl) {
                    mxf::StackArgs a = stack_args(6, rows, x, sets[0], c_new);
                    Q1Part hp[kQ1MaxParts];
                    q1_host_parts(a, hp);
                    const Q1Plan plan = q1_plan(hp, a.parts, a.M, a.K, 1);
                    for (int i = 0; i < a.parts; ++i) a.part[i].tile0 = plan.tile0[i];
                    for (int ab : {0, 4}) {
                        std::vector<double> t;
                        timed_us([&] { q1_launch(a, plan, ab); }, "warm-up");
                        for (int r = 0; r < reps; ++r) t.push_back(timed_us([&] { q1_launch(a, plan, ab); }, "abl"));
                        std::printf("abl stack rows %d abl %d (4 = no tensor-core instruction) %.1f\n", rows, ab, stat(t).mn);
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
