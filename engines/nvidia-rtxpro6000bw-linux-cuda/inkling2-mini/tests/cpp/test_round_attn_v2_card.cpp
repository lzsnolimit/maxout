// Card test and isolated benchmark of the round attention kernels of node D5 (kernels/decode_attn_v2.cuh,
// attention numerics version 2) against the reference kernel mxk::k_attn_v2, on synthetic inputs (no checkpoint).
// Compiled as CUDA (cmake/d5.cmake).
// Usage: test_round_attn_v2_card [--runs S] [--rows R] [--ctx N] [--cap C] [--reps K] [--no-check] [--no-bench] [--full] [--local]
//                                [--plan ns1,nw1,ns2,nt2,ns3,nt3,ntw] [--no-verify]
//   check  the launches against k_attn_v2 (one chunk of len rows per run), bit for bit, for several run sets and
//          geometries. Exit code 1 when a value is different.
//   bench  time of each launch and of all launches of one layer application (K times queued, one
//          synchronisation; 1 warm-up before). S runs of R rows; the last row of each run has N keys. Run it under
//          the exclusive card lock. Lines "bench NAME runs rows keys ms GB/s floor_ms pct_of_floor". The byte floor
//          of a line is ONE read of the key or value bytes of each run (256 B per key and key group and side) at
//          1,536 GB/s. After the timing the output of the bench shape is compared with k_attn_v2 (--no-verify: not).
//   --full   the ablations and the geometry sweeps.
//   --local  also a local layer (window 1,024, ring of 1,024 slots).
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
#include "kernels/decode_attn_v2.cuh"
#include "engine/round_attn_v2.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, EXT = 1024, NSMAX = 64;
constexpr double kPeak = 1536e9;

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
uint64_t g_seed = 0x13198A2E03707344ull;
uint32_t rnd32() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(g_seed >> 32);
}
float rndf(float scale) { return (static_cast<float>(rnd32() >> 8) / 8388608.0f - 1.0f) * scale; }
template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cu(cudaMalloc(&p, (n ? n : 1) * sizeof(T)), "cudaMalloc");
    return static_cast<T*>(p);
}
uint16_t* dev_bf16(size_t n, float scale) {
    std::vector<uint16_t> h(n);
    for (auto& x : h) x = f32_to_bf16(rndf(scale));
    uint16_t* p = dev<uint16_t>(n);
    cu(cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice), "copy");
    return p;
}
template <class T>
T* dev_copy(const std::vector<T>& h) {
    T* p = dev<T>(h.size());
    cu(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return p;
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

struct RunDef {
    int slot;
    int64_t pos0;
    int len;
};

struct Case {
    int S = 0, R = 0, runs = 0, rows_now = 0;
    int64_t cap = 0;
    mxk::AttnArgs a{};
    int64_t *d_pos = nullptr, *d_off = nullptr;
    int32_t *d_t0 = nullptr, *d_len = nullptr;
    uint16_t *out0 = nullptr, *out1 = nullptr;
    float *segmax = nullptr, *d_m = nullptr, *d_S = nullptr, *ref_scratch = nullptr;
    std::vector<void*> fixed, per_set;
    std::vector<int64_t> pos, off;
    std::vector<int32_t> t0, len;
    void set_runs(const std::vector<RunDef>& defs) {
        for (void* p : per_set) cudaFree(p);
        per_set.clear();
        pos.clear();
        off.clear();
        t0.clear();
        len.clear();
        for (const RunDef& r : defs) {
            t0.push_back(static_cast<int32_t>(pos.size()));
            len.push_back(r.len);
            for (int j = 0; j < r.len; ++j) {
                pos.push_back(r.pos0 + j);
                off.push_back(static_cast<int64_t>(r.slot) * cap * KH * 128 * 2);
            }
        }
        if (static_cast<int>(pos.size()) > R) throw std::runtime_error("more rows than the case holds");
        runs = static_cast<int>(defs.size());
        d_pos = dev_copy(pos);
        d_off = dev_copy(off);
        d_t0 = dev_copy(t0);
        d_len = dev_copy(len);
        per_set = {d_pos, d_off, d_t0, d_len};
        rows_now = static_cast<int>(pos.size());
        for (int r = 0; r < runs; ++r) {
            const mxv2::V2Run v = mxv2::v2_run_of(t0[r], len[r], pos[t0[r]], a.window);
            if (!mxv2::v2_fits(v.nblk, v.len, a.maxkeys)) throw std::runtime_error("the scratch is too small for a run");
        }
    }
    void free_all() {
        for (void* p : per_set) cudaFree(p);
        for (void* p : fixed) cudaFree(p);
        per_set.clear();
        fixed.clear();
    }
};

// S streams of cap slots; at most R round rows. window 0: a global layer. peak: larger queries (some keys get
// most of the probability, many probabilities round to zero).
Case make_case(int S, int R, int64_t cap, int window, float qscale = 1.5f) {
    Case c;
    c.S = S;
    c.R = R;
    c.cap = cap;
    const size_t cache_n = static_cast<size_t>(S) * static_cast<size_t>(cap) * KH * 128;
    uint16_t* kcache = dev<uint16_t>(cache_n);
    uint16_t* vcache = dev<uint16_t>(cache_n);
    const unsigned blocks = static_cast<unsigned>((cache_n + 255) / 256);
    k_fill<<<blocks, 256>>>(kcache, static_cast<int64_t>(cache_n), 1, 1.0f);
    k_fill<<<blocks, 256>>>(vcache, static_cast<int64_t>(cache_n), 0x1234567, 2.0f);
    c.a.q = dev_bf16(static_cast<size_t>(R) * H * 128, qscale);
    c.a.rel = dev_bf16(static_cast<size_t>(R) * H * EXT, 1.0f);
    c.a.gate = dev_bf16(static_cast<size_t>(R) * H * 128, 2.0f);
    c.a.sink = dev_bf16(static_cast<size_t>(R) * H, 2.0f);
    c.a.kc = dev_bf16(static_cast<size_t>(R) * KH * 128, 1.0f);
    c.a.vc = dev_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    c.a.kcache = kcache;
    c.a.vcache = vcache;
    c.a.maxkeys = window > 0 ? window : cap + 1;   // local: the scratch of an engine with a stream context of 1,024
    c.a.scratch = dev<float>(static_cast<size_t>(R) * H * static_cast<size_t>(c.a.maxkeys));
    c.ref_scratch = dev<float>(static_cast<size_t>(8) * H * static_cast<size_t>(c.a.maxkeys));
    c.out0 = dev<uint16_t>(static_cast<size_t>(R) * H * 128);
    c.out1 = dev<uint16_t>(static_cast<size_t>(R) * H * 128);
    c.a.out = c.out0;
    c.a.pos0 = -1;
    c.a.cap = cap;
    c.a.window = window;
    c.a.extent = EXT;
    c.a.H = H;
    c.a.KH = KH;
    c.a.scaling = 1.0f / std::sqrt(128.0f);
    c.segmax = dev<float>(static_cast<size_t>(R) * H * NSMAX);
    c.d_m = dev<float>(static_cast<size_t>(R) * H);
    c.d_S = dev<float>(static_cast<size_t>(R) * H);
    c.fixed = {kcache, vcache, const_cast<uint16_t*>(c.a.q), const_cast<uint16_t*>(c.a.rel), const_cast<uint16_t*>(c.a.gate),
               const_cast<uint16_t*>(c.a.sink), const_cast<uint16_t*>(c.a.kc), const_cast<uint16_t*>(c.a.vc), c.a.scratch, c.ref_scratch, c.out0, c.out1,
               c.segmax, c.d_m, c.d_S};
    cu(cudaDeviceSynchronize(), "fill");
    return c;
}

// The reference: k_attn_v2 on one chunk of len rows per run (the rows of the run are the chunk).
void launch_ref(const Case& c, uint16_t* out) {
    for (int r = 0; r < c.runs; ++r) {
        const int64_t t0 = c.t0[r];
        mxk::AttnArgs b = c.a;
        b.q += t0 * H * 128;
        b.rel += t0 * H * EXT;
        b.gate += t0 * H * 128;
        b.sink += t0 * H;
        b.kc += t0 * KH * 128;
        b.vc += t0 * KH * 128;
        b.kcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(c.a.kcache) + c.off[t0]);
        b.vcache = reinterpret_cast<const uint16_t*>(reinterpret_cast<const char*>(c.a.vcache) + c.off[t0]);
        b.scratch = c.ref_scratch;
        b.out = out + t0 * H * 128;
        b.pos0 = c.pos[t0];
        mxk::k_attn_v2<<<dim3(H, static_cast<unsigned>(c.len[r])), 128>>>(b);
    }
}
void launch_all(const Case& c, const AttnV2Plan& g, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    attn_v2_launch(a, c.runs, c.d_pos, c.d_off, c.d_t0, c.d_len, c.segmax, c.d_m, c.d_S, g);
}

int g_bad = 0, g_checks = 0;
bool compare(const Case& c, const std::vector<uint16_t>& ref, const char* name, const AttnV2Plan& g) {
    const size_t n = static_cast<size_t>(c.rows_now) * H * 128;
    std::vector<uint16_t> got(n);
    cu(cudaGetLastError(), name);
    cu(cudaDeviceSynchronize(), name);
    cu(cudaMemcpy(got.data(), c.out1, n * 2, cudaMemcpyDeviceToHost), "copy");
    size_t diff = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) {
            ++diff;
            if (first == n) first = i;
        }
    }
    ++g_checks;
    if (diff) {
        ++g_bad;
        std::printf("check %s rows=%d plan=%d,%d,%d,%d,%d,%d,%d: DIFF in %zu of %zu values (first: row %zu head %zu dim %zu ref %04x got %04x)\n", name,
                    c.rows_now, g.ns1, g.nw1, g.ns2, g.nt2, g.ns3, g.nt3, g.ntw, diff, n, first / (H * 128), first / 128 % H, first % 128, ref[first],
                    got[first]);
    }
    return diff == 0;
}
std::vector<uint16_t> reference(Case& c) {
    const size_t n = static_cast<size_t>(c.rows_now) * H * 128;
    cu(cudaMemset(c.out0, 0x55, n * 2), "memset");
    launch_ref(c, c.out0);
    cu(cudaGetLastError(), "reference");
    cu(cudaDeviceSynchronize(), "reference");
    std::vector<uint16_t> ref(n);
    cu(cudaMemcpy(ref.data(), c.out0, n * 2, cudaMemcpyDeviceToHost), "copy");
    return ref;
}
void check_one(Case& c, const std::vector<RunDef>& defs, const char* name) {
    c.set_runs(defs);
    const size_t n = static_cast<size_t>(c.rows_now) * H * 128;
    const std::vector<uint16_t> ref = reference(c);
    const AttnV2Plan plans[6] = {{1, 1, 1, 32, 1, 32, 4}, {4, 8, 2, 256, 2, 256, 0}, {5, 3, 3, 96, 7, 64, 2}, {32, 8, 5, 512, 3, 128, 1}, {16, 4, 8, 256, 8, 256, -1},
                                 {1, 8, 1, 64, 1, 64, -1}};
    for (const AttnV2Plan& g : plans) {
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        cu(cudaMemset(c.a.scratch, 0x7f, static_cast<size_t>(c.R) * H * static_cast<size_t>(c.a.maxkeys) * 4), "memset");
        launch_all(c, g, c.out1);
        compare(c, ref, name, g);
    }
    size_t zero = 0;
    for (size_t i = 0; i < n; ++i) zero += (ref[i] & 0x7fffu) == 0;
    std::printf("check %s rows=%d runs=%d: done (reference zeros %zu of %zu)\n", name, c.rows_now, c.runs, zero, n);
    std::fflush(stdout);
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
// The floor is one read of the keys and the values per run (2 sides).
void line(const std::string& name, const Case& c, int64_t keys, double ms) {
    const double bytes = static_cast<double>(c.runs) * static_cast<double>(keys) * KH * 256.0 * 2;
    const double floor_ms = bytes / kPeak * 1e3;
    std::printf("bench %-30s runs=%2d rows=%3d keys=%6lld ms=%8.3f floor_ms=%6.3f pct_of_floor=%7.1f\n", name.c_str(), c.runs, c.rows_now,
                static_cast<long long>(keys), ms, floor_ms, 100.0 * ms / floor_ms);
    std::fflush(stdout);
}
std::string nm(const char* fmt, int a = 0, int b = 0) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt, a, b);
    return buf;
}

template <int ABL>
void launch_logits(const Case& c, int ns, int nw) {
    mxv2::k_v2_logits<ABL><<<dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(c.runs)), 32u * nw>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.segmax,
                                                                                                           ns);
}
template <int NTW, int ABL>
void launch_values(const Case& c, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    mxv2::k_v2_values<NTW, ABL><<<dim3(KH, static_cast<unsigned>(c.runs)), 32u * 16 / NTW>>>(a, c.d_pos, c.d_off, c.d_t0, c.d_len);
}

// S runs of `rows` rows; the last row of a run has `keys` keys. window 0: global.
void bench(Case& c, int S, int rows, int64_t keys, int reps, bool full, bool verify, const AttnV2Plan& plan, const char* tag) {
    std::vector<RunDef> defs;
    for (int s = 0; s < S; ++s) defs.push_back(RunDef{S - 1 - s, keys - rows - (c.a.window > 0 ? 131 * s : 0), rows});
    c.set_runs(defs);
    const unsigned kh = KH, nr = static_cast<unsigned>(S);
    const int64_t fk = c.a.window > 0 ? c.a.window : keys;
    auto L = [&](const std::string& n, double ms) { line(std::string(tag) + n, c, fk, ms); };
    L("all", time_ms(reps, [&] { launch_all(c, plan, c.out1); }));
    L(nm("logits_ns%d_nw%d", plan.ns1, plan.nw1), time_ms(reps, [&] { launch_logits<0>(c, plan.ns1, plan.nw1); }));
    if (full) {
        for (int nw : {4, 8})
            for (int ns : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48})
                if (!(nw == plan.nw1 && ns == plan.ns1) && ns * nw >= 16 && ns * nw <= 400)
                    L(nm("logits_ns%d_nw%d", ns, nw), time_ms(reps, [&] { launch_logits<0>(c, ns, nw); }));
        L(nm("logits_ns%d_nw%d_no_mma", plan.ns1, plan.nw1), time_ms(reps, [&] { launch_logits<1>(c, plan.ns1, plan.nw1); }));
        L(nm("logits_ns%d_nw%d_no_load", plan.ns1, plan.nw1), time_ms(reps, [&] { launch_logits<2>(c, plan.ns1, plan.nw1); }));
        launch_logits<0>(c, plan.ns1, plan.nw1);
    }
    L("max", time_ms(reps, [&] { mxv2::k_v2_max<<<dim3(kh, nr), 32>>>(c.a, c.d_pos, c.d_t0, c.d_len, c.segmax, plan.ns1, c.d_m); }));
    for (int ns : {1, 2, 3, 4, 6, 8, 12, 16})
        if (ns == plan.ns2 || full)
            L(nm("bsum_ns%d_nt%d", ns, plan.nt2), time_ms(reps, [&] {
                  mxv2::k_v2_bsum<<<dim3(kh * ns, nr), static_cast<unsigned>(plan.nt2)>>>(c.a, c.d_pos, c.d_t0, c.d_len, c.d_m, ns);
              }));
    L("sum", time_ms(reps, [&] { mxv2::k_v2_sum<<<dim3(kh, nr), 32>>>(c.a, c.d_pos, c.d_t0, c.d_len, c.d_m, c.d_S); }));
    // The probability launch works in place: a repeat reads probabilities as logits (same work, other values).
    // The value launches below need the logits (PF 1) or the probabilities (PF 0) in the scratch.
    auto relogit = [&] {
        launch_logits<0>(c, plan.ns1, plan.nw1);
        cu(cudaDeviceSynchronize(), "logits");
    };
    const unsigned th0 = static_cast<unsigned>(mxv2::kV2StThreads), th1 = static_cast<unsigned>(mxv2::kV2StPfThreads);
    relogit();
    if (plan.ntw == -1 || full)
        L("values_staged_pf", time_ms(reps, [&] { mxv2::k_v2_values_st<1, 0><<<dim3(kh, nr), th1>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
    if (full) {
        L("values_staged_pf_no_mma", time_ms(reps, [&] { mxv2::k_v2_values_st<1, 1><<<dim3(kh, nr), th1>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
        L("values_staged_pf_no_load", time_ms(reps, [&] { mxv2::k_v2_values_st<1, 2><<<dim3(kh, nr), th1>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
    }
    for (int ns : {1, 2, 3, 4, 6, 8, 12, 16})
        if ((plan.ntw != -1 && ns == plan.ns3) || full)
            L(nm("prob_ns%d_nt%d", ns, plan.nt3), time_ms(reps, [&] {
                  mxv2::k_v2_prob<<<dim3(kh * ns, nr), static_cast<unsigned>(plan.nt3)>>>(c.a, c.d_pos, c.d_t0, c.d_len, c.d_m, c.d_S, ns);
              }));
    if (plan.ntw == 0 || full)
        L("values_staged", time_ms(reps, [&] { mxv2::k_v2_values_st<0, 0><<<dim3(kh, nr), th0>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
    if (full) {
        L("values_staged_no_mma", time_ms(reps, [&] { mxv2::k_v2_values_st<0, 1><<<dim3(kh, nr), th0>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
        L("values_staged_no_load", time_ms(reps, [&] { mxv2::k_v2_values_st<0, 2><<<dim3(kh, nr), th0>>>(c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.d_m, c.d_S); }));
    }
    if (plan.ntw == 4 || full) L("values_ntw4", time_ms(reps, [&] { launch_values<4, 0>(c, c.out1); }));
    if (plan.ntw == 2 || full) L("values_ntw2", time_ms(reps, [&] { launch_values<2, 0>(c, c.out1); }));
    if (plan.ntw == 1 || full) L("values_ntw1", time_ms(reps, [&] { launch_values<1, 0>(c, c.out1); }));
    if (full) {
        L("values_ntw4_no_mma", time_ms(reps, [&] { launch_values<4, 1>(c, c.out1); }));
        L("values_ntw4_no_load", time_ms(reps, [&] { launch_values<4, 2>(c, c.out1); }));
        L("values_ntw2_no_mma", time_ms(reps, [&] { launch_values<2, 1>(c, c.out1); }));
        L("values_ntw2_no_load", time_ms(reps, [&] { launch_values<2, 2>(c, c.out1); }));
    }
    L("all_again", time_ms(reps, [&] { launch_all(c, plan, c.out1); }));
    if (verify) {
        const std::vector<uint16_t> ref = reference(c);
        launch_all(c, plan, c.out1);
        const bool ok = compare(c, ref, "bench shape", plan);
        std::printf("verify %sruns=%d rows=%d keys=%lld: %s\n", tag, c.runs, c.rows_now, static_cast<long long>(fk), ok ? "equal to k_attn_v2" : "DIFF");
    }
}

}  // namespace

int main(int argc, char** argv) {
    int runs = 8, rows = 8, reps = 3;
    int64_t ctx = 19000, cap = 19456;
    bool do_check = true, do_bench = true, full = false, local = false, verify = true;
    AttnV2Plan plan;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--runs") runs = std::atoi(val());
        else if (k == "--rows") rows = std::atoi(val());
        else if (k == "--ctx") ctx = std::atoll(val());
        else if (k == "--cap") cap = std::atoll(val());
        else if (k == "--reps") reps = std::atoi(val());
        else if (k == "--no-check") do_check = false;
        else if (k == "--no-bench") do_bench = false;
        else if (k == "--no-verify") verify = false;
        else if (k == "--full") full = true;
        else if (k == "--local") local = true;
        else if (k == "--plan") {
            if (std::sscanf(val(), "%d,%d,%d,%d,%d,%d,%d", &plan.ns1, &plan.nw1, &plan.ns2, &plan.nt2, &plan.ns3, &plan.nt3, &plan.ntw) != 7) {
                std::fprintf(stderr, "bad --plan\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "unknown argument %s\n", k.c_str());
            return 2;
        }
    }
    try {
        if (runs < 1 || runs > 64 || rows < 1 || rows > 8 || ctx < 9 || ctx > cap || reps < 1 || plan.ns1 < 1 || plan.ns1 > NSMAX || plan.nw1 < 1 ||
            plan.nw1 > mxv2::kV2MaxWarps)
            throw std::runtime_error("bad number");
        if (do_check) {
            {
                Case c = make_case(6, 40, 9000, 0);
                check_one(c, {{0, 0, 8}, {1, 1, 1}, {2, 127, 8}, {3, 121, 8}, {4, 4500, 5}}, "small");
                check_one(c, {{5, 129, 8}, {1, 248, 8}, {0, 256, 7}, {3, 8185, 8}, {2, 8192, 3}}, "edges");
                check_one(c, {{2, 8992, 8}, {0, 4089, 8}, {4, 4096, 2}, {1, 300, 6}, {5, 0, 1}}, "cap");
                check_one(c, {{2, 8999, 1}, {0, 15, 1}, {4, 16, 1}, {1, 1023, 1}, {5, 1024, 1}, {3, 5000, 1}}, "plain");
                check_one(c, {{2, 9, 8}, {0, 15, 2}, {4, 1017, 8}, {1, 1023, 4}, {5, 1040, 8}, {3, 2047, 2}}, "block edges");
                c.free_all();
            }
            {
                Case c = make_case(6, 40, 9000, 0, 12.0f);
                check_one(c, {{0, 0, 8}, {1, 1, 1}, {2, 127, 8}, {3, 3121, 8}, {4, 4500, 5}}, "peaked");
                c.free_all();
            }
            {
                Case c = make_case(2, 16, 86016, 0);
                check_one(c, {{1, 82992, 8}, {0, 20000, 8}}, "long");
                c.free_all();
            }
            {
                Case c = make_case(16, 128, 3000, 0);
                std::vector<RunDef> defs;
                for (int s = 0; s < 16; ++s) defs.push_back(RunDef{15 - s, 2992 - 177 * s, 8});
                check_one(c, defs, "runs16");
                c.free_all();
            }
            {
                // Local layers: window 1,024, ring of 1,024 slots.
                Case c = make_case(6, 40, 1024, 1024);
                check_one(c, {{0, 0, 8}, {1, 500, 8}, {2, 1015, 8}, {3, 1016, 8}, {4, 1020, 5}}, "local window not full");
                check_one(c, {{5, 1023, 8}, {1, 1024, 8}, {0, 5000, 7}, {3, 8185, 8}, {2, 2047, 3}}, "local window full");
                check_one(c, {{5, 1033, 8}, {1, 1039, 8}, {0, 5001, 1}, {3, 8191, 1}, {2, 2040, 8}, {4, 3000, 8}}, "local block edges");
                c.free_all();
            }
            std::printf("check: %d of %d comparisons differ: %s\n", g_bad, g_checks, g_bad ? "FAIL" : "PASS");
        }
        if (do_bench) {
            {
                Case c = make_case(runs, runs * rows, cap, 0);
                bench(c, runs, rows, ctx, reps, full, verify, plan, "");
                c.free_all();
            }
            if (local) {
                Case c = make_case(runs, runs * rows, 1024, 1024);
                AttnV2Plan lp = plan;
                lp.ns1 = 2;
                lp.ns2 = lp.ns3 = 4;
                bench(c, runs, rows, 5000 + rows, 20, full, verify, lp, "local_");
                c.free_all();
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return g_bad ? 1 : 0;
}
