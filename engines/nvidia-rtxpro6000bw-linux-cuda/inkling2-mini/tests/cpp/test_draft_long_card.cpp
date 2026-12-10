// Card test and isolated benchmark of the long-context block attention of the batched draft step (node D6,
// kernels/draft_batch_long.cuh) against the present kernels mxd::k_draft_attn_b<3> and mxd::k_draft_attn_s<3>,
// on synthetic inputs (no checkpoint). Compiled as CUDA (cmake/d6.cmake).
// Usage: test_draft_long_card [--streams S] [--ctx N] [--cap C] [--reps K] [--no-check] [--no-bench] [--full]
//   check  the two launches against k_draft_attn_b<3>, bit for bit, for several stream sets, stripe counts and
//          dimension splits, and the launch code with its plan. Exit code 1 when a value is different.
//   bench  time of one launch (K launches queued, one synchronisation; 1 warm-up before). S streams with N context
//          keys each. Run it under the exclusive card lock. Lines "bench NAME streams keys ms floor_ms pct_of_floor".
//          The byte floor of a line is ONE read of the key and value bytes of each stream (4,096 B per key) at
//          1,536 GB/s.
//   --full the ablations and the geometry sweep.
// Memory: 2 x S x C x 2,048 B + scratch S x 8 x 24 x (C + 8) x 4 B.
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/numeric.hpp"
#include "kernels/ref_kernels.cuh"
#include "kernels/draft_batch.cuh"
#include "kernels/draft_batch_long.cuh"
#include "spec/draft_batch_long.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, B = 8;
constexpr double kPeak = 1536e9;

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
uint16_t* dev_fill(size_t n, uint64_t seed, float scale) {
    uint16_t* p = dev<uint16_t>(n);
    k_fill<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, static_cast<int64_t>(n), seed, scale);
    return p;
}

struct StreamDef {
    int slot;
    int64_t lo, hi;   // context positions lo .. hi - 1
};

struct Case {
    int S = 0, slots = 0;
    int64_t cap = 0;
    mxd::DraftAttnBArgs a{};
    mxd::DraftStreamInfo* d_info = nullptr;
    uint16_t *out0 = nullptr, *out1 = nullptr;
    float* segmax = nullptr;
    std::vector<void*> fixed;
    int64_t max_keys = 0;
    void set_streams(const std::vector<StreamDef>& defs) {
        if (static_cast<int>(defs.size()) > slots) throw std::runtime_error("more streams than the case holds");
        std::vector<mxd::DraftStreamInfo> info;
        max_keys = 0;
        for (const StreamDef& d : defs) {
            if (d.hi - d.lo > cap || d.hi - d.lo + B > a.maxkeys) throw std::runtime_error("stream does not fit");
            info.push_back(mxd::DraftStreamInfo{d.lo, d.hi, static_cast<int64_t>(d.slot) * cap * KH * 128 * 2});
            max_keys = max_keys > d.hi - d.lo ? max_keys : d.hi - d.lo;
        }
        S = static_cast<int>(defs.size());
        cu(cudaMemcpy(d_info, info.data(), info.size() * sizeof(mxd::DraftStreamInfo), cudaMemcpyHostToDevice), "info");
    }
    void free_all() {
        for (void* p : fixed) cudaFree(p);
        fixed.clear();
    }
};

Case make_case(int slots, int64_t cap) {
    Case c;
    c.slots = slots;
    c.cap = cap;
    const size_t cache_n = static_cast<size_t>(slots) * static_cast<size_t>(cap) * KH * 128, R = static_cast<size_t>(slots) * B;
    uint16_t* kc = dev_fill(cache_n, 1, 1.0f);
    uint16_t* vc = dev_fill(cache_n, 0x1234567, 2.0f);
    uint16_t* q = dev_fill(R * H * 128, 77, 1.5f);
    uint16_t* kb = dev_fill(R * KH * 128, 78, 1.0f);
    uint16_t* vb = dev_fill(R * KH * 128, 79, 2.0f);
    c.d_info = dev<mxd::DraftStreamInfo>(static_cast<size_t>(slots));
    const int64_t maxkeys = cap + B;
    float* scratch = dev<float>(R * H * static_cast<size_t>(maxkeys));
    c.out0 = dev<uint16_t>(R * H * 128);
    c.out1 = dev<uint16_t>(R * H * 128);
    c.segmax = dev<float>(R * H * kDraftLongMaxNs);
    c.a = mxd::DraftAttnBArgs{q, kb, vb, kc, vc, c.d_info, scratch, c.out0, cap, maxkeys, H, KH, 1.0f / std::sqrt(128.0f)};
    c.fixed = {kc, vc, q, kb, vb, c.d_info, scratch, c.out0, c.out1, c.segmax};
    cu(cudaDeviceSynchronize(), "fill");
    return c;
}

// form 0: k_draft_attn_b (one CTA per block row and key group); 1: k_draft_attn_s (one per stream and key group).
void launch_present(const Case& c, int form, uint16_t* out) {
    mxd::DraftAttnBArgs a = c.a;
    a.out = out;
    if (form == 0) mxd::k_draft_attn_b<3><<<dim3(KH, static_cast<unsigned>(c.S * B)), 128>>>(a);
    else mxd::k_draft_attn_s<3><<<dim3(KH, static_cast<unsigned>(c.S)), 128>>>(a);
}
template <int ABL>
void launch_logits_abl(const Case& c, int ns) {
    mxd::k_draft_long_logits<3, ABL><<<dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(c.S)), static_cast<unsigned>(mxd::kDlThreads)>>>(c.a, c.segmax, ns);
}
template <int DS>
void launch_values_abl(const Case& c, int ns, uint16_t* out) {
    mxd::DraftAttnBArgs a = c.a;
    a.out = out;
    mxd::k_draft_long_values<3, DS, 2><<<dim3(static_cast<unsigned>(KH * DS), static_cast<unsigned>(c.S)), static_cast<unsigned>(mxd::kDlThreads)>>>(a, c.segmax, ns);
}
void launch_values(const Case& c, int ns, int ds, uint16_t* out) {
    mxd::DraftAttnBArgs a = c.a;
    a.out = out;
    draft_long_values(a, c.S, c.segmax, ns, ds);
}

int g_bad = 0, g_checks = 0;
void check_one(Case& c, const std::vector<StreamDef>& defs, const char* name) {
    c.set_streams(defs);
    const size_t n = static_cast<size_t>(c.S) * B * H * 128;
    cu(cudaMemset(c.out0, 0x55, n * 2), "memset");
    launch_present(c, 0, c.out0);
    cu(cudaDeviceSynchronize(), "present");
    std::vector<uint16_t> ref(n), got(n);
    cu(cudaMemcpy(ref.data(), c.out0, n * 2, cudaMemcpyDeviceToHost), "copy");
    auto compare = [&](const char* what, int ns, int ds) {
        cu(cudaGetLastError(), what);
        cu(cudaDeviceSynchronize(), what);
        cu(cudaMemcpy(got.data(), c.out1, n * 2, cudaMemcpyDeviceToHost), "copy");
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += ref[i] != got[i];
        ++g_checks;
        if (diff) {
            ++g_bad;
            std::printf("check %s streams=%d %s ns=%d ds=%d: DIFF in %zu of %zu values\n", name, c.S, what, ns, ds, diff, n);
        }
    };
    cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
    launch_present(c, 1, c.out1);   // a check of the test inputs
    compare("present stream kernel", 0, 0);
    const size_t scratch_bytes = static_cast<size_t>(c.S) * B * H * static_cast<size_t>(c.a.maxkeys) * 4;
    for (int ns : {1, 2, 5, 32}) {
        for (int ds : {1, 2, 4}) {
            cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
            cu(cudaMemset(c.a.scratch, 0x7f, scratch_bytes), "memset");
            draft_long_logits(c.a, c.S, c.segmax, ns);
            launch_values(c, ns, ds, c.out1);
            compare("kernels", ns, ds);
        }
    }
    {
        const DraftLongSwitches sw;
        for (bool is_long : {true, false}) {
            const DraftLongPlan p = draft_long_plan(c.S, KH, is_long, sw);
            mxd::DraftAttnBArgs a = c.a;
            a.out = c.out1;
            cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
            draft_long_attn(a, c.S, c.segmax, p);
            compare("launch code", p.ns, p.ds);
        }
    }
    size_t zero = 0;
    for (size_t i = 0; i < n; ++i) zero += (ref[i] & 0x7fffu) == 0;
    std::printf("check %s streams=%d: done (reference zeros %zu of %zu)\n", name, c.S, zero, n);
}

double time_ms(int reps, const std::function<void()>& f) {
    f();
    cu(cudaDeviceSynchronize(), "warm");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cu(cudaGetLastError(), "launch");
    cu(cudaDeviceSynchronize(), "run");
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}
void line(const std::string& name, const Case& c, int64_t keys, double ms) {
    const double bytes = static_cast<double>(c.S) * static_cast<double>(keys) * KH * 256.0 * 2;
    const double floor_ms = bytes / kPeak * 1e3;
    std::printf("bench %-26s streams=%2d keys=%6lld ms=%8.3f floor_ms=%6.3f pct_of_floor=%7.1f\n", name.c_str(), c.S, static_cast<long long>(keys), ms, floor_ms,
                100.0 * ms / floor_ms);
    std::fflush(stdout);
}
std::string nm(const char* fmt, int a = 0, int b = 0) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt, a, b);
    return buf;
}

void bench(Case& c, int S, int64_t keys, int reps, bool full) {
    std::vector<StreamDef> defs;
    for (int s = 0; s < S; ++s) defs.push_back(StreamDef{S - 1 - s, 0, keys});
    c.set_streams(defs);
    const DraftLongSwitches sw;
    const bool is_long = keys >= 2048;   // the rule of the draft step for the global layer
    const DraftLongPlan plan = draft_long_plan(S, KH, is_long, sw);
    line("present_b", c, keys, time_ms(reps, [&] { launch_present(c, 0, c.out0); }));
    if (full || !is_long) line("present_s", c, keys, time_ms(reps, [&] { launch_present(c, 1, c.out0); }));
    for (int ns : {1, 2, 3, 4, 6, 7, 8, 11, 12, 16, 22, 32}) {
        if (!(ns == plan.ns || (full && ns <= 4 * plan.ns) || (!is_long && ns <= 4))) continue;
        line(nm("logits_ns%d", ns), c, keys, time_ms(reps, [&] { draft_long_logits(c.a, c.S, c.segmax, ns); }));
    }
    if (full) {
        line(nm("logits_ns%d_stage_only", plan.ns), c, keys, time_ms(reps, [&] { launch_logits_abl<1>(c, plan.ns); }));
        line(nm("logits_ns%d_dots_only", plan.ns), c, keys, time_ms(reps, [&] { launch_logits_abl<2>(c, plan.ns); }));
    }
    draft_long_logits(c.a, c.S, c.segmax, plan.ns);   // valid logits and maxima for the value launches
    cu(cudaDeviceSynchronize(), "logits");
    for (int ds : {1, 2, 4}) {
        if (!full && is_long && ds != plan.ds) continue;
        line(nm("values_ds%d", ds), c, keys, time_ms(reps, [&] { launch_values(c, plan.ns, ds, c.out1); }));
    }
    if (full) {
        line("values_ds1_sums_only", c, keys, time_ms(reps, [&] { launch_values_abl<1>(c, plan.ns, c.out1); }));
        line("values_ds2_sums_only", c, keys, time_ms(reps, [&] { launch_values_abl<2>(c, plan.ns, c.out1); }));
    }
    line(nm("long_plan_ns%d_ds%d", plan.ns, plan.ds), c, keys, time_ms(reps, [&] {
             mxd::DraftAttnBArgs a = c.a;
             a.out = c.out1;
             draft_long_attn(a, c.S, c.segmax, plan);
         }));
    if (!is_long) {
        for (int ns : {1, 2}) {
            for (int ds : {1, 2}) {
                line(nm("long_ns%d_ds%d", ns, ds), c, keys, time_ms(reps, [&] {
                         mxd::DraftAttnBArgs a = c.a;
                         a.out = c.out1;
                         draft_long_attn(a, c.S, c.segmax, DraftLongPlan{ns, ds});
                     }));
            }
        }
        line("present_s_again", c, keys, time_ms(reps, [&] { launch_present(c, 1, c.out0); }));
    }
    line("present_b_again", c, keys, time_ms(reps, [&] { launch_present(c, 0, c.out0); }));
}

}  // namespace

int main(int argc, char** argv) {
    int streams = 8, reps = 3;
    int64_t ctx = 19000, cap = 19456;
    bool do_check = true, do_bench = true, full = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--streams") streams = std::atoi(val());
        else if (k == "--ctx") ctx = std::atoll(val());
        else if (k == "--cap") cap = std::atoll(val());
        else if (k == "--reps") reps = std::atoi(val());
        else if (k == "--no-check") do_check = false;
        else if (k == "--no-bench") do_bench = false;
        else if (k == "--full") full = true;
        else {
            std::fprintf(stderr, "unknown argument %s\n", k.c_str());
            return 2;
        }
    }
    try {
        if (streams < 1 || streams > 64 || ctx < 1 || ctx > cap || reps < 1) throw std::runtime_error("bad number");
        if (do_check) {
            {
                Case c = make_case(6, 9000);
                check_one(c, {{0, 0, 1}, {1, 0, 120}, {2, 0, 121}, {3, 0, 127}, {4, 0, 4500}, {5, 0, 8992}}, "small");
                check_one(c, {{5, 0, 248}, {1, 0, 2048}, {0, 0, 9000}, {3, 0, 376}}, "edges");
                check_one(c, {{2, 0, 5}}, "one stream");
                c.free_all();
            }
            {
                Case c = make_case(2, 86016);
                check_one(c, {{1, 0, 83000}, {0, 0, 20000}}, "long");
                c.free_all();
            }
            {
                Case c = make_case(16, 3000);
                std::vector<StreamDef> defs;
                for (int s = 0; s < 16; ++s) defs.push_back(StreamDef{15 - s, 0, 2992 - 177 * s});
                check_one(c, defs, "streams16");
                c.free_all();
            }
            {
                // A ring of 1,024 slots (the form of a local layer): full window, slots that wrap.
                Case c = make_case(4, 1024);
                check_one(c, {{0, 0, 500}, {1, 4000, 5024}, {2, 1023, 2047}, {3, 77, 1000}}, "ring");
                c.free_all();
            }
            std::printf("check: %d of %d comparisons differ: %s\n", g_bad, g_checks, g_bad ? "FAIL" : "PASS");
        }
        if (do_bench) {
            Case c = make_case(streams, cap);
            bench(c, streams, ctx, reps, full);
            c.free_all();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return g_bad ? 1 : 0;
}
