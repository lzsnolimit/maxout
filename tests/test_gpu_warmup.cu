// GpuWarmup (INK4060_ADMIT_WARMUP): unit tests of the start / stop rules, and with --bench the micro-test of the
// mechanism: time to the first full-clock kernel after an idle time, with and without the warm-up.
//
//   ink4060_test_gpu_warmup                     unit tests (about 3 s, a few MiB of VRAM)
//   ink4060_test_gpu_warmup --bench [idle_s] [reps]
//
// The bench "model work" is a register-only tensor-core kernel (about 0.9 ms at 2.8 GHz) that records the GPU
// timer and the SM cycle counter, so each kernel gives its own SM clock.
#include "engine/gpu_warmup.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace ink4060;
using Clk = std::chrono::steady_clock;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

namespace {

void sleep_ms(double ms) { std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
template <class F>
bool wait_until(F&& f, int ms) {
    const auto e = Clk::now() + std::chrono::milliseconds(ms);
    while (!f()) {
        if (Clk::now() > e) return false;
        std::this_thread::yield();
    }
    return true;
}

int test_rules() {
    {   // off: nothing starts
        GpuWarmup w;
        GpuWarmup::Options o{};
        o.enabled = false;
        CHECK(w.start(o));
        CHECK(!w.enabled() && !w.kick() && !w.running() && w.starts() == 0 && w.kernels() == 0);
        w.work_begin();
        w.work_end();
        w.stop();
    }
    {   // a grid that the device refuses: start reports the error and the object stays off
        GpuWarmup w;
        GpuWarmup::Options o{};
        o.threads = 4096;
        std::string err;
        CHECK(!w.start(o, &err) && !err.empty() && !w.enabled() && !w.kick());
        CHECK(!w.start(o));   // also without an error text
    }
    GpuWarmup w;
    GpuWarmup::Options o{};
    o.min_idle_ms = 150;
    o.hold_ms = 250;
    std::string err;
    CHECK(w.start(o, &err));
    CHECK(w.start(o));   // a second start changes nothing
    CHECK(w.enabled() && !w.running());
    // 1. The GPU worked a moment ago (start counts as work): no warm-up.
    CHECK(!w.kick() && w.skipped_warm() == 1 && w.starts() == 0);
    // 2. After the idle time a kick starts the loop; it launches spin kernels and ends hold_ms after the kick.
    sleep_ms(200);
    const auto t0 = Clk::now();
    CHECK(w.kick() && w.starts() == 1);
    CHECK(wait_until([&]() { return w.running() && w.kernels() >= 3; }, 2000));
    CHECK(wait_until([&]() { return !w.running(); }, 2000));
    const double held_ms = std::chrono::duration<double, std::milli>(Clk::now() - t0).count();
    const uint64_t k_hold = w.kernels();
    CHECK(held_ms >= 230.0 && held_ms < 2000.0);
    CHECK(k_hold >= 10 && k_hold <= 800);   // 250 ms of (0.4 ms spin + 0.1 ms gap): about 500 at most
    sleep_ms(30);
    CHECK(w.kernels() == k_hold);            // nothing after the end
    // 3. The end of a warm-up counts as GPU work: a kick right after it is refused.
    CHECK(!w.kick() && w.skipped_warm() == 2);
    // 4. A kick while the loop runs moves the end (one start, a longer run).
    sleep_ms(200);
    const auto t1 = Clk::now();
    CHECK(w.kick() && w.starts() == 2);
    for (int i = 0; i < 4; ++i) {
        sleep_ms(60);
        CHECK(w.kick());
    }
    CHECK(w.starts() == 2 && w.running());
    CHECK(wait_until([&]() { return !w.running(); }, 2000));
    const double extended_ms = std::chrono::duration<double, std::milli>(Clk::now() - t1).count();
    CHECK(extended_ms >= 400.0);
    // 5. Model work stops the loop at once and refuses kicks; after the work the idle time counts again.
    sleep_ms(200);
    const uint64_t k_before = w.kernels();
    CHECK(w.kick() && w.starts() == 3);
    CHECK(wait_until([&]() { return w.running() && w.kernels() > k_before; }, 2000));
    const auto tb = Clk::now();
    w.work_begin();
    const double begin_us = std::chrono::duration<double, std::micro>(Clk::now() - tb).count();
    CHECK(wait_until([&]() { return !w.running(); }, 100));
    const double stop_ms = std::chrono::duration<double, std::milli>(Clk::now() - tb).count();
    const uint64_t k_stop = w.kernels();
    sleep_ms(50);
    CHECK(w.kernels() == k_stop);
    CHECK(!w.kick() && w.skipped_busy() == 1 && w.starts() == 3);
    w.work_end();
    w.work_end();   // idle already: no effect
    CHECK(!w.kick() && w.skipped_warm() == 3);   // idle for less than min_idle_ms
    sleep_ms(200);
    CHECK(w.kick() && w.starts() == 4);
    // 6. A kick that races the start of model work: the loop ends by itself.
    w.work_begin();
    CHECK(wait_until([&]() { return !w.running(); }, 100));
    w.work_end();
    // 7. stop() while the loop runs.
    sleep_ms(200);
    CHECK(w.kick());
    CHECK(wait_until([&]() { return w.running(); }, 2000));
    w.stop();
    CHECK(!w.enabled() && !w.kick());
    w.stop();   // second stop: no effect
    std::printf("[PASS] GpuWarmup rules (hold %.0f ms with %llu spin kernels; work_begin call %.1f us, loop ended %.2f ms after it)\n",
                held_ms, static_cast<unsigned long long>(k_hold), begin_us, stop_ms);
    return 0;
}

int test_env() {
#if defined(_WIN32)
    auto set = [](const char* v) { _putenv_s("INK4060_ADMIT_WARMUP", v ? v : ""); };
#else
    auto set = [](const char* v) { if (v) setenv("INK4060_ADMIT_WARMUP", v, 1); else unsetenv("INK4060_ADMIT_WARMUP"); };
#endif
    set(nullptr);
    CHECK(GpuWarmup::env_enabled());   // default on
    set("0");
    CHECK(!GpuWarmup::env_enabled());
    set("1");
    CHECK(GpuWarmup::env_enabled());
    set(nullptr);
    std::printf("[PASS] INK4060_ADMIT_WARMUP switch (default on, 0 = off)\n");
    return 0;
}

// ---------------------------------------------------------------------------------------------------------
// Bench
// ---------------------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long gt() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a), "r"(b));
}
struct Rec { unsigned long long t0, t1; long long c0, c1; };
constexpr int NB = 34, NT = 256, ITERS = 10000, NK = 400;
__global__ void __launch_bounds__(NT) probe(int iters, Rec* out, float* sink) {
    const unsigned long long t0 = gt();
    const long long c0 = clock64();
    float c[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j][0] = c[j][1] = c[j][2] = c[j][3] = 0.f;
    const uint32_t a = 0x3a003a00u + (threadIdx.x & 3u), b = 0x3a003a00u + (blockIdx.x & 3u);
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) mma_bf16(c[j], a, b);
    }
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    __syncthreads();
    const long long c1 = clock64();
    const unsigned long long t1 = gt();
    if (threadIdx.x == 0) out[blockIdx.x] = Rec{t0, t1, c0, c1};
    if (acc == 12345.f) sink[0] = acc;
}

struct Burst { double first_ghz = 0, t_full_ms = -1, wall_ms = 0, host_ms = 0, steady_ghz = 0; };

// NK probe kernels back to back. t_full_ms: start of the first kernel at >= 97 % of full_ghz, after the start of
// kernel 0 (-1: none). wall_ms: start of kernel 0 to the end of the last kernel (GPU timer).
bool run_burst(Rec* d_rec, float* d_sink, double full_ghz, Burst& r) {
    const auto h0 = Clk::now();
    for (int k = 0; k < NK; ++k) probe<<<NB, NT>>>(ITERS, d_rec + static_cast<size_t>(k) * NB, d_sink);
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    r.host_ms = std::chrono::duration<double, std::milli>(Clk::now() - h0).count();
    std::vector<Rec> h(static_cast<size_t>(NK) * NB);
    if (cudaMemcpy(h.data(), d_rec, h.size() * sizeof(Rec), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    unsigned long long first = ~0ull, last = 0;
    std::vector<double> ghz_all;
    for (int k = 0; k < NK; ++k) {
        unsigned long long tmin = ~0ull, tmax = 0;
        double ghz = 0;
        for (int b = 0; b < NB; ++b) {
            const Rec& x = h[static_cast<size_t>(k) * NB + b];
            tmin = std::min(tmin, x.t0);
            tmax = std::max(tmax, x.t1);
            ghz += static_cast<double>(x.c1 - x.c0) / static_cast<double>(x.t1 - x.t0);
        }
        ghz /= NB;
        if (k == 0) { first = tmin; r.first_ghz = ghz; }
        last = std::max(last, tmax);
        if (r.t_full_ms < 0 && full_ghz > 0 && ghz >= 0.97 * full_ghz) r.t_full_ms = static_cast<double>(tmin - first) / 1e6;
        ghz_all.push_back(ghz);
    }
    r.wall_ms = static_cast<double>(last - first) / 1e6;
    std::sort(ghz_all.begin(), ghz_all.end());
    r.steady_ghz = ghz_all[ghz_all.size() * 9 / 10];
    return true;
}

int run_bench(double idle_s, int reps) {
    Rec* d_rec = nullptr;
    float* d_sink = nullptr;
    CHECK(cudaMalloc(&d_rec, sizeof(Rec) * NK * NB) == cudaSuccess);
    CHECK(cudaMalloc(&d_sink, 4) == cudaSuccess);
    GpuWarmup w1, w34;
    GpuWarmup::Options o1{}, o34{};   // o1: the production options
    o34.blocks = 34;
    o34.threads = 256;
    CHECK(w1.start(o1) && w34.start(o34));
    // Full clock of this session: three warm bursts, the last one counts.
    Burst warm{};
    for (int i = 0; i < 3; ++i) { warm = Burst{}; CHECK(run_burst(d_rec, d_sink, 0.0, warm)); }
    const double full = warm.steady_ghz;
    std::printf("BENCH idle %.1f s, %d reps, %d probe kernels per burst; warm burst %.2f ms, full clock %.3f GHz\n", idle_s, reps, NK,
                warm.wall_ms, full);
    std::printf("HDR,WU,variant,host_ms_before_work,rep,first_kernel_ghz,ms_to_full_clock,burst_ms,lost_ms,warm_burst_ms,spin_kernels\n");
    struct Var { const char* name; GpuWarmup* w; double host_ms; };
    const Var vars[] = {
        {"none", nullptr, 0},     {"warm1", &w1, 0},     {"warm34", &w34, 0},
        {"warm1", &w1, 150},      {"warm34", &w34, 150},
        {"none", nullptr, 400},   {"warm1", &w1, 400},   {"warm34", &w34, 400},
        {"warm1", &w1, 2500},     {"warm34", &w34, 2500},
    };
    for (int rep = 0; rep < reps; ++rep) {
        for (const Var& v : vars) {
            w1.work_end();
            w34.work_end();
            sleep_ms(idle_s * 1000.0);
            const uint64_t k0 = v.w ? v.w->kernels() : 0;
            if (v.w) CHECK(v.w->kick());
            // Host work before the first model kernel (tokenise, restore). The scheduler kicks again while a
            // restore runs: here one kick each 50 ms.
            const auto e = Clk::now() + std::chrono::duration_cast<Clk::duration>(std::chrono::duration<double, std::milli>(v.host_ms));
            auto next_kick = Clk::now() + std::chrono::milliseconds(50);
            while (Clk::now() < e) {
                if (v.w && Clk::now() >= next_kick) { v.w->kick(); next_kick += std::chrono::milliseconds(50); }
                std::this_thread::yield();
            }
            w1.work_begin();
            w34.work_begin();
            Burst b{}, after{};
            CHECK(run_burst(d_rec, d_sink, full, b));
            CHECK(run_burst(d_rec, d_sink, full, after));   // warm reference of this trial
            std::printf("WU,%s,%.0f,%d,%.3f,%.1f,%.2f,%.2f,%.2f,%llu\n", v.name, v.host_ms, rep, b.first_ghz, b.t_full_ms, b.wall_ms,
                        b.wall_ms - after.wall_ms, after.wall_ms, static_cast<unsigned long long>(v.w ? v.w->kernels() - k0 : 0));
            std::fflush(stdout);
        }
    }
    // Cost when the GPU is warm: the loop must not start (kick refused), so there is nothing to measure but the call.
    w1.work_end();
    const auto c0 = Clk::now();
    const bool started = w1.kick();
    const double kick_us = std::chrono::duration<double, std::micro>(Clk::now() - c0).count();
    std::printf("WARM-KICK started=%d (expected 0: the GPU worked less than min_idle_ms ago), call %.2f us\n", started ? 1 : 0, kick_us);
    w1.stop();
    w34.stop();
    cudaFree(d_rec);
    cudaFree(d_sink);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (cudaFree(nullptr) != cudaSuccess) {
        std::fprintf(stderr, "no CUDA device\n");
        return 1;
    }
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        const double idle_s = (argc >= 3) ? std::atof(argv[2]) : 5.0;
        const int reps = (argc >= 4) ? std::atoi(argv[3]) : 3;
        return run_bench(idle_s, reps);
    }
    if (test_env() != 0) return 1;
    if (test_rules() != 0) return 1;
    std::printf("\nALL GPU WARM-UP UNIT TESTS PASSED!\n");
    return 0;
}
