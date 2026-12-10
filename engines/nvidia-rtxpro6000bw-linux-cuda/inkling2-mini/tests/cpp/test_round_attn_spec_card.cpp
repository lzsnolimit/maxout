// Card test and isolated benchmark of the verify-round attention kernels of node D4
// (kernels/decode_attn_spec.cuh) against the present verify kernels (mxd::k_spec_attn_blk<3>,
// mxd::k_spec_attn_run<3, 4 / 8>), on synthetic inputs (no checkpoint). Compiled as CUDA (cmake/d4.cmake).
// Usage: test_round_attn_spec_card [--runs S] [--ctx N] [--cap C] [--reps K] [--no-check] [--no-bench] [--full] [--local] [--local-only] [--short K]
//   check  the two launches against k_spec_attn_blk<3>, bit for bit, for several run sets, stripe counts and
//          dimension splits, and the launch code. Exit code 1 when a value is different.
//   bench  time of one launch (K launches queued, one synchronisation; 1 warm-up before). S runs of 8 rows; the
//          last row of each run has N keys. Run it under the exclusive card lock.
//          Lines "bench NAME runs rows keys ms GB/s floor_ms pct_of_floor". The byte floor of a line is ONE read
//          of the key or value bytes of each run (256 B per key and key group and side) at 1,536 GB/s.
//   --full   the ablations and the geometry sweep.
//   --local  also a local layer (window 1,024) for S runs: the present kernels and the new launches.
//   --local-only  the local layer only.
//   --short K  (node D7) the last K runs of the bench have 5 rows (a round near the end of K requests): the
//          general instance and the instance for a global layer.
// Node D7: the lines with "global" are the instance of the kernels for a global layer (GLOB = 1 of
// kernels/decode_attn_spec.cuh), in the same batch as the general instance.
// Memory: 2 x S x C x 2,048 B + scratch S x 8 x 24 x (C + 1) x 4 B.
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
#include "kernels/decode_round.cuh"
#include "kernels/decode_attn_spec.cuh"
#include "engine/round_attn_spec.cuh"

namespace {

using namespace mx;
constexpr int H = 24, KH = 8, HG = 3, EXT = 1024;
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
    int S = 0, R = 0, runs = 0;
    int64_t cap = 0;
    mxk::AttnArgs a{};
    int64_t *d_pos = nullptr, *d_off = nullptr;
    int32_t *d_rowj = nullptr, *d_t0 = nullptr, *d_len = nullptr;
    int32_t* d_sub4 = nullptr;   // [3][parts]: first row of the run, first row of the part, rows of the part
    int n_sub4 = 0;
    int32_t* d_j0 = nullptr;     // zeros
    uint16_t *out0 = nullptr, *out1 = nullptr;
    float* segmax = nullptr;
    std::vector<void*> fixed, per_set;
    int64_t max_pos = 0;
    void set_runs(const std::vector<RunDef>& defs) {
        for (void* p : per_set) cudaFree(p);
        per_set.clear();
        std::vector<int64_t> pos, off;
        std::vector<int32_t> rowj, t0, len, s4a, s4b, s4c;
        max_pos = 0;
        for (const RunDef& r : defs) {
            t0.push_back(static_cast<int32_t>(pos.size()));
            len.push_back(r.len);
            for (int j0 = 0; j0 < r.len; j0 += 4) {
                s4a.push_back(t0.back());
                s4b.push_back(j0);
                s4c.push_back(r.len - j0 < 4 ? r.len - j0 : 4);
            }
            for (int j = 0; j < r.len; ++j) {
                pos.push_back(r.pos0 + j);
                off.push_back(static_cast<int64_t>(r.slot) * cap * KH * 128 * 2);
                rowj.push_back(j);
                max_pos = max_pos > r.pos0 + j ? max_pos : r.pos0 + j;
            }
        }
        if (static_cast<int>(pos.size()) > R) throw std::runtime_error("more rows than the case holds");
        runs = static_cast<int>(defs.size());
        n_sub4 = static_cast<int>(s4a.size());
        std::vector<int32_t> s4 = s4a;
        s4.insert(s4.end(), s4b.begin(), s4b.end());
        s4.insert(s4.end(), s4c.begin(), s4c.end());
        d_pos = dev_copy(pos);
        d_off = dev_copy(off);
        d_rowj = dev_copy(rowj);
        d_t0 = dev_copy(t0);
        d_len = dev_copy(len);
        d_sub4 = dev_copy(s4);
        d_j0 = dev_copy(std::vector<int32_t>(t0.size(), 0));
        per_set = {d_pos, d_off, d_rowj, d_t0, d_len, d_sub4, d_j0};
        rows_now = static_cast<int>(pos.size());
    }
    int rows_now = 0;
    void free_all() {
        for (void* p : per_set) cudaFree(p);
        for (void* p : fixed) cudaFree(p);
        per_set.clear();
        fixed.clear();
    }
};

// S streams of cap slots; at most R round rows. window 0: a global layer.
Case make_case(int S, int R, int64_t cap, int window) {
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
    c.a.q = dev_bf16(static_cast<size_t>(R) * H * 128, 1.5f);
    c.a.rel = dev_bf16(static_cast<size_t>(R) * H * EXT, 1.0f);
    c.a.gate = dev_bf16(static_cast<size_t>(R) * H * 128, 2.0f);
    c.a.sink = dev_bf16(static_cast<size_t>(R) * H, 2.0f);
    c.a.kc = dev_bf16(static_cast<size_t>(R) * KH * 128, 1.0f);
    c.a.vc = dev_bf16(static_cast<size_t>(R) * KH * 128, 2.0f);
    c.a.kcache = kcache;
    c.a.vcache = vcache;
    c.a.maxkeys = window > 0 ? window : cap + 1;   // local: the scratch of an engine with a stream context of 1,024
    c.a.scratch = dev<float>(static_cast<size_t>(R) * H * static_cast<size_t>(c.a.maxkeys));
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
    c.segmax = dev<float>(static_cast<size_t>(R) * H * 32);
    c.fixed = {kcache, vcache, const_cast<uint16_t*>(c.a.q), const_cast<uint16_t*>(c.a.rel), const_cast<uint16_t*>(c.a.gate),
               const_cast<uint16_t*>(c.a.sink), const_cast<uint16_t*>(c.a.kc), const_cast<uint16_t*>(c.a.vc), c.a.scratch, c.out0, c.out1, c.segmax};
    cu(cudaDeviceSynchronize(), "fill");
    return c;
}

// The present kernels. nr: rows of a run per CTA (0 = one CTA per row and key group).
void launch_present(const Case& c, int nr, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    if (nr == 0) mxd::k_spec_attn_blk<HG><<<dim3(KH, static_cast<unsigned>(c.rows_now)), 128>>>(a, c.d_pos, c.d_off, c.d_rowj);
    else if (nr == 4)
        mxd::k_spec_attn_run<HG, 4><<<dim3(KH, static_cast<unsigned>(c.n_sub4)), 4 * 128>>>(a, c.d_pos, c.d_off, c.d_sub4, c.d_sub4 + c.n_sub4, c.d_sub4 + 2 * c.n_sub4);
    else mxd::k_spec_attn_run<HG, 8><<<dim3(KH, static_cast<unsigned>(c.runs)), 8 * 128>>>(a, c.d_pos, c.d_off, c.d_t0, c.d_j0, c.d_len);
}
template <int ABL = 0, int GLOB = 0>
void launch_logits(const Case& c, int ns) {
    mxsl::k_spec_long_logits<HG, ABL, GLOB><<<dim3(static_cast<unsigned>(KH * ns), static_cast<unsigned>(c.runs)), static_cast<unsigned>(mxsl::kSpecThreads)>>>(
        c.a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.segmax, ns);
}
// glob: the instance of the kernel for a global layer.
void launch_values(const Case& c, int ds, int ns, uint16_t* out, bool glob = false) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    attn_spec_values(a, c.runs, c.d_pos, c.d_off, c.d_t0, c.d_len, c.segmax, ns, ds, glob);
}
template <int DS, int ABL, int GLOB = 0>
void launch_values_abl(const Case& c, int ns, uint16_t* out) {
    mxk::AttnArgs a = c.a;
    a.out = out;
    mxsl::k_spec_long_values<HG, DS, ABL, GLOB><<<dim3(static_cast<unsigned>(KH * DS), static_cast<unsigned>(c.runs)), static_cast<unsigned>(mxsl::kSpecThreads)>>>(
        a, c.d_pos, c.d_off, c.d_t0, c.d_len, c.segmax, ns);
}

int g_bad = 0, g_checks = 0;
void check_one(Case& c, const std::vector<RunDef>& defs, const char* name) {
    c.set_runs(defs);
    const size_t n = static_cast<size_t>(c.rows_now) * H * 128;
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
            std::printf("check %s rows=%d %s ns=%d ds=%d: DIFF in %zu of %zu values\n", name, c.rows_now, what, ns, ds, diff, n);
        }
    };
    // The present run kernels give the same bits (a check of the test inputs).
    for (int nr : {4, 8}) {
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        launch_present(c, nr, c.out1);
        compare("present run kernel", nr, 0);
    }
    for (int ns : {1, 2, 5, 32}) {
        for (int ds : {1, 2, 4}) {
            cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
            cu(cudaMemset(c.a.scratch, 0x7f, static_cast<size_t>(c.R) * H * static_cast<size_t>(c.a.maxkeys) * 4), "memset");
            launch_logits<0>(c, ns);
            launch_values(c, ds, ns, c.out1);
            compare("kernels", ns, ds);
        }
    }
    // Node D7: the instance of the kernels for a global layer (each run length).
    const bool global_set = c.a.window == 0;
    if (global_set) {
        for (int ns : {1, 2, 5, 32}) {
            for (int ds : {1, 2, 4}) {
                cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
                cu(cudaMemset(c.a.scratch, 0x7f, static_cast<size_t>(c.R) * H * static_cast<size_t>(c.a.maxkeys) * 4), "memset");
                launch_logits<0, 1>(c, ns);
                launch_values(c, ds, ns, c.out1, true);
                compare("global instance", ns, ds);
            }
        }
    }
    // The launch code with each value of the switch: the instance by the layer kind, the same bits.
    for (int glob = 0; glob < 2; ++glob) {
        for (int is_long = 0; is_long < (global_set ? 2 : 1); ++is_long) {
            AttnSpecSwitches sw;
            sw.glob = glob;
            RoundAttnSpec d7(sw);
            mxk::AttnArgs a = c.a;
            a.out = c.out1;
            cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
            cu(cudaMemset(c.a.scratch, 0x7f, static_cast<size_t>(c.R) * H * static_cast<size_t>(c.a.maxkeys) * 4), "memset");
            const int nl = d7.attn(a, global_set, is_long != 0, true, c.max_pos, c.d_pos, c.d_off, c.d_t0, c.d_len, c.runs);
            const AttnSpecPlan p = attn_spec_plan(c.runs, KH, is_long != 0, sw);
            compare("launch code by switch", p.ns, p.ds);
            ++g_checks;
            if (nl != 2 || d7.cnt.calls != 1 || d7.cnt.launches != 2 || d7.cnt.calls_global != ((glob && global_set) ? 1u : 0u)) {
                ++g_bad;
                std::printf("check %s launch code by switch: launches=%d switch=%d\n", name, nl, glob);
            }
        }
    }
    // The launch code of the engine (RoundAttnSpec) with its default switches.
    {
        AttnSpecSwitches sw;
        RoundAttnSpec d4(sw);
        mxk::AttnArgs a = c.a;
        a.out = c.out1;
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        const bool global = c.a.window == 0;
        const int nl = d4.attn(a, global, global, true, c.max_pos, c.d_pos, c.d_off, c.d_t0, c.d_len, c.runs);
        const AttnSpecPlan p = attn_spec_plan(c.runs, KH, global, sw);
        compare("launch code", p.ns, p.ds);
        ++g_checks;
        if (nl != 2 || d4.cnt.calls != 1 || d4.cnt.launches != 2 || d4.cnt.calls_global != (global ? 1u : 0u)) {
            ++g_bad;
            std::printf("check %s launch code: launches=%d\n", name, nl);
        }
        // Calls that the launch code does not take: 0 launches, the counter of the reason, no write to the output.
        RoundAttnSpec d4s(sw);
        sw.on = false;
        RoundAttnSpec d4o(sw);
        cu(cudaMemset(c.out1, 0xAA, n * 2), "memset");
        const int n_shape = d4s.attn(a, global, global, false, c.max_pos, c.d_pos, c.d_off, c.d_t0, c.d_len, c.runs);
        const int n_off = d4o.attn(a, global, global, true, c.max_pos, c.d_pos, c.d_off, c.d_t0, c.d_len, c.runs);
        cu(cudaDeviceSynchronize(), "fallback");
        cu(cudaMemcpy(got.data(), c.out1, n * 2, cudaMemcpyDeviceToHost), "copy");
        size_t touched = 0;
        for (size_t i = 0; i < n; ++i) touched += got[i] != 0xAAAAu;
        ++g_checks;
        if (n_shape != 0 || n_off != 0 || touched != 0 || d4s.cnt.fallback[kAsShape] != 1 || d4o.cnt.fallback[kAsSwitch] != 1 || d4s.cnt.calls != 0 ||
            d4s.segmax == nullptr || d4o.segmax != nullptr) {
            ++g_bad;
            std::printf("check %s launch code, calls not taken: %d %d touched=%zu\n", name, n_shape, n_off, touched);
        }
    }
    size_t zero = 0;
    for (size_t i = 0; i < n; ++i) zero += (ref[i] & 0x7fffu) == 0;
    std::printf("check %s rows=%d runs=%d: done (reference zeros %zu of %zu)\n", name, c.rows_now, c.runs, zero, n);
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
// sides: 1 = the launches read the keys or the values, 2 = both. The floor is one read per run.
void line(const std::string& name, const Case& c, int64_t keys, int sides, double ms) {
    const double bytes = static_cast<double>(c.runs) * static_cast<double>(keys) * KH * 256.0 * sides;
    const double floor_ms = bytes / kPeak * 1e3;
    std::printf("bench %-28s runs=%2d rows=%3d keys=%6lld ms=%8.3f GBps=%7.1f floor_ms=%6.3f pct_of_floor=%7.1f\n", name.c_str(), c.runs, c.rows_now,
                static_cast<long long>(keys), ms, bytes / (ms * 1e-3) / 1e9, floor_ms, 100.0 * ms / floor_ms);
    std::fflush(stdout);
}
std::string nm(const char* fmt, int a = 0, int b = 0) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), fmt, a, b);
    return buf;
}

// S runs of 8 rows; the last row of a run has `keys` keys. n_short: the last n_short runs have 5 rows.
void bench(Case& c, int S, int64_t keys, int reps, bool full, int n_short) {
    std::vector<RunDef> defs;
    for (int s = 0; s < S; ++s) defs.push_back(RunDef{S - 1 - s, keys - 8, s >= S - n_short ? 5 : 8});
    c.set_runs(defs);
    if (n_short > 0) {
        // Node D7: a round in which only some runs have 8 rows: the general instance, the instance for a global
        // layer, the general instance again.
        const AttnSpecSwitches sw0;
        const AttnSpecPlan pl = attn_spec_plan(S, KH, keys >= 2048, sw0);
        auto general = [&] {
            launch_logits<0>(c, pl.ns);
            launch_values(c, pl.ds, pl.ns, c.out1);
        };
        line(nm("short%d_general", n_short), c, keys, 2, time_ms(reps, general));
        line(nm("short%d_general_logits", n_short), c, keys, 1, time_ms(reps, [&] { launch_logits<0>(c, pl.ns); }));
        line(nm("short%d_general_values", n_short), c, keys, 1, time_ms(reps, [&] { launch_values(c, pl.ds, pl.ns, c.out1); }));
        line(nm("short%d_global_logits", n_short), c, keys, 1, time_ms(reps, [&] { launch_logits<0, 1>(c, pl.ns); }));
        line(nm("short%d_global_values", n_short), c, keys, 1, time_ms(reps, [&] { launch_values(c, pl.ds, pl.ns, c.out1, true); }));
        line(nm("short%d_global", n_short), c, keys, 2, time_ms(reps, [&] {
                 launch_logits<0, 1>(c, pl.ns);
                 launch_values(c, pl.ds, pl.ns, c.out1, true);
             }));
        line(nm("short%d_general_again", n_short), c, keys, 2, time_ms(reps, general));
        return;
    }
    const AttnSpecSwitches sw;
    const bool is_long = keys >= 2048;   // the rule of the engine for the global layers
    const AttnSpecPlan plan = attn_spec_plan(S, KH, is_long, sw);
    line("present_row", c, keys, 2, time_ms(reps, [&] { launch_present(c, 0, c.out0); }));
    line("present_run4", c, keys, 2, time_ms(reps, [&] { launch_present(c, 4, c.out0); }));
    if (full || !is_long) line("present_run8", c, keys, 2, time_ms(reps, [&] { launch_present(c, 8, c.out0); }));
    for (int ns : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) {
        if (!(full ? ns <= 4 * plan.ns : (ns == plan.ns || (!is_long && ns <= 4)))) continue;
        line(nm("logits_ns%d", ns), c, keys, 1, time_ms(reps, [&] { launch_logits<0>(c, ns); }));
    }
    if (full) {
        line(nm("logits_ns%d_stage_only", plan.ns), c, keys, 1, time_ms(reps, [&] { launch_logits<1>(c, plan.ns); }));
        line(nm("logits_ns%d_dots_only", plan.ns), c, keys, 1, time_ms(reps, [&] { launch_logits<2>(c, plan.ns); }));
    }
    launch_logits<0>(c, plan.ns);   // valid logits and maxima for the value launches
    cu(cudaDeviceSynchronize(), "logits");
    for (int ds : {1, 2, 4}) {
        if (!full && is_long && ds != plan.ds) continue;
        line(nm("values_ds%d", ds), c, keys, 1, time_ms(reps, [&] { launch_values(c, ds, plan.ns, c.out1); }));
    }
    if (full) {
        line("values_ds1_sums_only", c, keys, 1, time_ms(reps, [&] { launch_values_abl<1, 2>(c, plan.ns, c.out1); }));
        line("values_ds2_sums_only", c, keys, 1, time_ms(reps, [&] { launch_values_abl<2, 2>(c, plan.ns, c.out1); }));
        line("values_ds4_sums_only", c, keys, 1, time_ms(reps, [&] { launch_values_abl<4, 2>(c, plan.ns, c.out1); }));
        line("values_ds1_fma_registers", c, keys, 1, time_ms(reps, [&] { launch_values_abl<1, 3>(c, plan.ns, c.out1); }));
        line("values_ds2_fma_registers", c, keys, 1, time_ms(reps, [&] { launch_values_abl<2, 3>(c, plan.ns, c.out1); }));
    }
    line(nm("spec_plan_ns%d_ds%d", plan.ns, plan.ds), c, keys, 2, time_ms(reps, [&] {
             launch_logits<0>(c, plan.ns);
             launch_values(c, plan.ds, plan.ns, c.out1);
         }));
    // Node D7: the instance for a global layer, same batch; then the general instance again.
    line(nm("global_logits_ns%d", plan.ns), c, keys, 1, time_ms(reps, [&] { launch_logits<0, 1>(c, plan.ns); }));
    line(nm("global_values_ds%d", plan.ds), c, keys, 1, time_ms(reps, [&] { launch_values(c, plan.ds, plan.ns, c.out1, true); }));
    if (full) {
        line(nm("global_logits_ns%d_stage_only", plan.ns), c, keys, 1, time_ms(reps, [&] { launch_logits<1, 1>(c, plan.ns); }));
        line(nm("global_logits_ns%d_dots_only", plan.ns), c, keys, 1, time_ms(reps, [&] { launch_logits<2, 1>(c, plan.ns); }));
        line("global_values_ds1_sums_only", c, keys, 1, time_ms(reps, [&] { launch_values_abl<1, 2, 1>(c, plan.ns, c.out1); }));
        line("global_values_ds2_sums_only", c, keys, 1, time_ms(reps, [&] { launch_values_abl<2, 2, 1>(c, plan.ns, c.out1); }));
        for (int ds : {1, 2, 4}) {
            if (ds != plan.ds) line(nm("global_values_ds%d", ds), c, keys, 1, time_ms(reps, [&] { launch_values(c, ds, plan.ns, c.out1, true); }));
        }
        for (int ns : {4, 7, 8, 11, 16, 22}) {
            if (ns != plan.ns && is_long) line(nm("global_logits_ns%d", ns), c, keys, 1, time_ms(reps, [&] { launch_logits<0, 1>(c, ns); }));
        }
        launch_logits<0, 1>(c, plan.ns);   // the stripe maxima of the plan again
        cu(cudaDeviceSynchronize(), "logits");
    }
    line(nm("global_plan_ns%d_ds%d", plan.ns, plan.ds), c, keys, 2, time_ms(reps, [&] {
             launch_logits<0, 1>(c, plan.ns);
             launch_values(c, plan.ds, plan.ns, c.out1, true);
         }));
    line(nm("spec_plan_ns%d_ds%d_again", plan.ns, plan.ds), c, keys, 2, time_ms(reps, [&] {
             launch_logits<0>(c, plan.ns);
             launch_values(c, plan.ds, plan.ns, c.out1);
         }));
    line("present_run4_again", c, keys, 2, time_ms(reps, [&] { launch_present(c, 4, c.out0); }));
}

// A local layer (window 1,024, ring of 1,024 slots) for S runs of 8 rows: the present kernels and the new launches.
void bench_local(int S, int reps) {
    Case c = make_case(S, S * 8, 1024, 1024);
    std::vector<RunDef> defs;
    for (int s = 0; s < S; ++s) defs.push_back(RunDef{S - 1 - s, 5000 + 131 * s, 8});
    c.set_runs(defs);
    const AttnSpecSwitches sw;
    const AttnSpecPlan plan = attn_spec_plan(S, KH, false, sw);
    line("local_present_run8", c, 1024, 2, time_ms(reps, [&] { launch_present(c, 8, c.out0); }));
    line("local_present_run4", c, 1024, 2, time_ms(reps, [&] { launch_present(c, 4, c.out0); }));
    line("local_present_row", c, 1024, 2, time_ms(reps, [&] { launch_present(c, 0, c.out0); }));
    for (int ns : {1, 2, 3, 4}) line(nm("local_logits_ns%d", ns), c, 1024, 1, time_ms(reps, [&] { launch_logits<0>(c, ns); }));
    launch_logits<0>(c, plan.ns);
    cu(cudaDeviceSynchronize(), "logits");
    for (int ds : {1, 2, 4}) line(nm("local_values_ds%d", ds), c, 1024, 1, time_ms(reps, [&] { launch_values(c, ds, plan.ns, c.out1); }));
    for (int ns : {1, 2}) {
        for (int ds : {1, 2}) {
            line(nm("local_spec_ns%d_ds%d", ns, ds), c, 1024, 2, time_ms(reps, [&] {
                     launch_logits<0>(c, ns);
                     launch_values(c, ds, ns, c.out1);
                 }));
        }
    }
    line("local_present_run8_again", c, 1024, 2, time_ms(reps, [&] { launch_present(c, 8, c.out0); }));
    c.free_all();
}

}  // namespace

int main(int argc, char** argv) {
    int runs = 8, reps = 3, n_short = 0;
    int64_t ctx = 19000, cap = 19456;
    bool do_check = true, do_bench = true, full = false, local = false, local_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error("missing value of " + k);
            return argv[++i];
        };
        if (k == "--runs") runs = std::atoi(val());
        else if (k == "--ctx") ctx = std::atoll(val());
        else if (k == "--cap") cap = std::atoll(val());
        else if (k == "--reps") reps = std::atoi(val());
        else if (k == "--no-check") do_check = false;
        else if (k == "--no-bench") do_bench = false;
        else if (k == "--full") full = true;
        else if (k == "--local") local = true;
        else if (k == "--local-only") local = local_only = true;
        else if (k == "--short") n_short = std::atoi(val());
        else {
            std::fprintf(stderr, "unknown argument %s\n", k.c_str());
            return 2;
        }
    }
    try {
        if (runs < 1 || runs > 64 || ctx < 9 || ctx > cap || reps < 1 || n_short < 0 || n_short > runs) throw std::runtime_error("bad number");
        if (do_check) {
            {
                Case c = make_case(6, 40, 9000, 0);
                check_one(c, {{0, 0, 8}, {1, 1, 1}, {2, 127, 8}, {3, 121, 8}, {4, 4500, 5}}, "small");
                check_one(c, {{5, 129, 8}, {1, 248, 8}, {0, 256, 7}, {3, 8185, 8}, {2, 8192, 3}}, "edges");
                check_one(c, {{2, 8992, 8}, {0, 4089, 8}, {4, 4096, 2}, {1, 300, 6}, {5, 0, 1}}, "cap");
                // Node D7: more run sets for the instance of a global layer.
                check_one(c, {{0, 0, 8}, {2, 127, 8}, {3, 121, 8}, {1, 8185, 8}, {5, 8992, 8}}, "full8");
                check_one(c, {{4, 1, 8}, {0, 120, 8}, {1, 2040, 8}}, "full8 short context");
                check_one(c, {{3, 700, 7}, {1, 5000, 1}, {2, 0, 4}}, "no run of 8");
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
                c.free_all();
            }
            std::printf("check: %d of %d comparisons differ: %s\n", g_bad, g_checks, g_bad ? "FAIL" : "PASS");
        }
        if (do_bench) {
            if (!local_only) {
                Case c = make_case(runs, runs * 8, cap, 0);
                bench(c, runs, ctx, reps, full, n_short);
                c.free_all();
            }
            if (local) bench_local(runs, 20);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
    return g_bad ? 1 : 0;
}
