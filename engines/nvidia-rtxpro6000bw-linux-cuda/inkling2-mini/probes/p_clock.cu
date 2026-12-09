// p_clock.cu - clock behaviour of the device (pitfall M17). Usage: p_clock [ramp|duty|sustain|all]
//   ramp_idle_<s>s    : fixed-work kernels back to back after an idle time of 0.1 / 0.5 / 2 / 5 s
//   duty_<p>ms        : one 1 ms kernel every p ms (2, 5, 10, 20, 50, 100) for PROBE_DUTY_S seconds
//   sustain_sample    : one line per about 1 s of full tensor-core load, for PROBE_SUSTAIN_S seconds
//   sustain_summary   : clock, rate, temperature and power over the sustained run
// Clock formula (README "clock"):
//   sm_clock_mhz = 1000 * (clock64 at kernel end - clock64 at kernel start) / (globaltimer ns)
//   read by thread 0 of block 0 inside each kernel. Hypothesis: clock64 counts SM clock cycles.
//   The NVML graphics clock is printed beside it as a second method.
// Rate formula of the sustained run: TFLOPS = blocks * warps * iters * 2 chains * 2 * 16 * 8 * 16
//   / kernel seconds / 1e12  (BF16 m16n8k16, see p_tc_peak.cu).
#define PROBE_NAME "clock"
#include "probe_common.h"
#include "mma_variants.h"

static const int kRecMax = 4096;

// Fixed FP32 work on every thread. rec[3*idx + 0] = cycles, [1] = ns, [2] = start time (ns).
__global__ void work_kernel(unsigned long long* __restrict__ rec, int idx, int iters, float* __restrict__ sink) {
    const unsigned long long t0 = gtimer_ns();
    const long long c0 = clock64();
    float x = threadIdx.x * 1e-3f, y = x + 0.5f;
    for (int i = 0; i < iters; ++i) {
        x = __fmaf_rn(x, 0.9999f, 0.0001f);
        y = __fmaf_rn(y, 0.9999f, 0.0001f);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        rec[3 * idx + 0] = static_cast<unsigned long long>(clock64() - c0);
        rec[3 * idx + 1] = gtimer_ns() - t0;
        rec[3 * idx + 2] = t0;
        sink[0] = x + y;
    }
}

// Fixed tensor-core work (2 chains) on every warp, for the sustained load.
__global__ void tc_work_kernel(unsigned long long* __restrict__ rec, int idx, int iters,
                               const unsigned* __restrict__ frag, acc_t* __restrict__ sink) {
    const unsigned long long t0 = gtimer_ns();
    const long long c0 = clock64();
    const unsigned a0 = frag[0], a1 = frag[1], a2 = frag[2], a3 = frag[3];
    const unsigned b0 = frag[4], b1 = frag[5], sfa = frag[6], sfb = frag[7];
    acc_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    for (int i = 0; i < iters; ++i) {
        mma1(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1, sfa, sfb);
        mma1(q0, q1, q2, q3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        rec[3 * idx + 0] = static_cast<unsigned long long>(clock64() - c0);
        rec[3 * idx + 1] = gtimer_ns() - t0;
        rec[3 * idx + 2] = t0;
        sink[0] = p0 + p1 + p2 + p3 + q0 + q1 + q2 + q3;
    }
}

struct Rec { std::vector<double> mhz, dur_ms, start_ms; };

static Rec read_rec(const unsigned long long* d_rec, int n) {
    std::vector<unsigned long long> h(static_cast<size_t>(n) * 3);
    CK(cudaMemcpy(h.data(), d_rec, h.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    Rec r;
    for (int i = 0; i < n; ++i) {
        const double cyc = static_cast<double>(h[3 * i]), ns = static_cast<double>(h[3 * i + 1]);
        r.mhz.push_back(ns > 0 ? 1000.0 * cyc / ns : -1.0);
        r.dur_ms.push_back(ns * 1e-6);
        r.start_ms.push_back(static_cast<double>(h[3 * i + 2] - h[2]) * 1e-6);
    }
    return r;
}

static double med_range(const std::vector<double>& v, size_t from, size_t to) {
    if (to > v.size()) to = v.size();
    if (from >= to) return -1.0;
    return stat_of(std::vector<double>(v.begin() + from, v.begin() + to)).med;
}

// iterations of work_kernel for about target_ms at the warm clock
static int calibrate_work(Ctx& c, unsigned long long* d_rec, int blocks, int threads, double target_ms) {
    const int iters0 = 100000;
    warm(c);
    work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, 0, iters0, c.d_sink);
    work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, 1, iters0, c.d_sink);
    CK(cudaStreamSynchronize(c.stream));
    const Rec r = read_rec(d_rec, 2);
    if (r.dur_ms[1] <= 0) return iters0;
    return static_cast<int>(std::min(2.0e9, std::max(100.0, iters0 * target_ms / r.dur_ms[1])));
}

static void run_ramp(Ctx& c, unsigned long long* d_rec) {
    const int blocks = c.sms, threads = 256;
    const int iters = calibrate_work(c, d_rec, blocks, threads, 2.0);
    const int n = static_cast<int>(std::min<long long>(env_i("PROBE_RAMP_KERNELS", 500), kRecMax));
    const double idles[] = {0.1, 0.5, 2.0, 5.0};
    for (double idle : idles) {
        warm(c);
        CK(cudaStreamSynchronize(c.stream));
        const GpuState pre = read_state();  // read before the idle time, not inside it
        sleep_s(idle);
        for (int i = 0; i < n; ++i) work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, i, iters, c.d_sink);
        CK(cudaStreamSynchronize(c.stream));
        const GpuState post = read_state();
        const Rec r = read_rec(d_rec, n);
        const double mhz_final = med_range(r.mhz, n - n / 10, n);
        const double dur_final = med_range(r.dur_ms, n - n / 10, n);
        double t97 = -1.0, lost = 0.0;
        for (int i = 0; i < n; ++i) {
            if (t97 < 0 && r.mhz[i] >= 0.97 * mhz_final) t97 = r.start_ms[i];
            lost += std::max(0.0, r.dur_ms[i] - dur_final);
        }
        char name[64];
        std::snprintf(name, sizeof name, "ramp_idle_%gs", idle);
        J j(name);
        j.n("idle_s", idle).i("kernels", n).i("iters", iters);
        add_grid(j, blocks, threads);
        j.n("first_kernel_mhz", r.mhz[0]).n("first_kernel_ms", r.dur_ms[0])
            .n("final_mhz", mhz_final).n("final_kernel_ms", dur_final)
            .n("ms_to_97pct_clock", t97).n("lost_ms", lost)
            .n("min", stat_of(r.mhz).mn).n("median", stat_of(r.mhz).med).n("max", stat_of(r.mhz).mx)
            .t("unit", "MHz")
            .raw("start_ms_series", arr_json(r.start_ms)).raw("mhz_series", arr_json(r.mhz))
            .raw("pre", state_json(pre)).raw("post", state_json(post));
        j.emit();
    }
}

static void run_duty(Ctx& c, unsigned long long* d_rec) {
    const int blocks = c.sms, threads = 256;
    const int iters = calibrate_work(c, d_rec, blocks, threads, 1.0);
    const double dur_s = env_d("PROBE_DUTY_S", 4.0);
    const double periods_ms[] = {2, 5, 10, 20, 50, 100};
    for (double p : periods_ms) {
        const int n = static_cast<int>(std::min<double>(kRecMax, dur_s * 1000.0 / p));
        warm(c);
        CK(cudaStreamSynchronize(c.stream));
        const GpuState pre = read_state();
        const double t0 = now_s();
        for (int i = 0; i < n; ++i) {
            const double wait = t0 + i * p * 1e-3 - now_s();
            if (wait > 0) sleep_s(wait);
            work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, i, iters, c.d_sink);
        }
        CK(cudaStreamSynchronize(c.stream));
        const GpuState post = read_state();
        const Rec r = read_rec(d_rec, n);
        const int k = std::max(1, std::min(10, n / 4));
        const double mhz_first = med_range(r.mhz, 0, k), mhz_last = med_range(r.mhz, n - k, n);
        const double dur_first = med_range(r.dur_ms, 0, k), dur_last = med_range(r.dur_ms, n - k, n);
        char name[64];
        std::snprintf(name, sizeof name, "duty_%gms", p);
        J j(name);
        j.n("period_ms", p).i("kernels", n).i("iters", iters).n("run_s", dur_s);
        add_grid(j, blocks, threads);
        j.n("mhz_first", mhz_first).n("mhz_last", mhz_last)
            .n("kernel_ms_first", dur_first).n("kernel_ms_last", dur_last)
            .n("slowdown_last_over_first", dur_first > 0 ? dur_last / dur_first : -1.0)
            .n("min", stat_of(r.mhz).mn).n("median", stat_of(r.mhz).med).n("max", stat_of(r.mhz).mx)
            .t("unit", "MHz")
            .raw("start_ms_series", arr_json(r.start_ms)).raw("mhz_series", arr_json(r.mhz))
            .raw("pre", state_json(pre)).raw("post", state_json(post));
        j.emit();
    }
}

static void run_sustain(Ctx& c, unsigned long long* d_rec) {
    const int blocks = c.sms, wpb = static_cast<int>(env_i("PROBE_SUSTAIN_WARPS", 32)), threads = wpb * 32;
    const double total_s = env_d("PROBE_SUSTAIN_S", 180.0);
    unsigned h_frag[8] = {TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_B, TC_FRAG_B, TC_FRAG_S, TC_FRAG_S};
    unsigned* d_frag = nullptr;
    acc_t* d_sinkf = nullptr;
    dmalloc(&d_frag, sizeof h_frag);
    CK(cudaMemcpy(d_frag, h_frag, sizeof h_frag, cudaMemcpyHostToDevice));
    dmalloc(&d_sinkf, sizeof(acc_t) * 16);
    // about 50 ms per kernel
    int iters = 20000;
    warm(c);
    tc_work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, 0, iters, d_frag, d_sinkf);
    tc_work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, 1, iters, d_frag, d_sinkf);
    CK(cudaStreamSynchronize(c.stream));
    {
        const Rec r = read_rec(d_rec, 2);
        if (r.dur_ms[1] > 0) iters = static_cast<int>(std::min(2.0e9, std::max(1000.0, iters * 50.0 / r.dur_ms[1])));
    }
    const int batch = 20;  // about 1 s
    const double flop_per_kernel = static_cast<double>(blocks) * wpb * static_cast<double>(iters) * 2.0 * TC_FLOP_PER_MMA;
    std::vector<double> all_mhz, all_tf, all_temp, all_power;
    const double t0 = now_s();
    const GpuState first = read_state();
    while (now_s() - t0 < total_s) {
        for (int i = 0; i < batch; ++i) {
            tc_work_kernel<<<blocks, threads, 0, c.stream>>>(d_rec, i, iters, d_frag, d_sinkf);
        }
        const GpuState st = read_state();  // read while the batch runs
        CK(cudaStreamSynchronize(c.stream));
        const Rec r = read_rec(d_rec, batch);
        const double mhz = stat_of(r.mhz).med;
        const double kms = stat_of(r.dur_ms).med;
        const double tf = kms > 0 ? flop_per_kernel / (kms * 1e-3) * 1e-12 : -1.0;
        all_mhz.push_back(mhz);
        all_tf.push_back(tf);
        all_temp.push_back(st.temp_c);
        all_power.push_back(st.power_w);
        J j("sustain_sample");
        j.n("t_s", now_s() - t0).n("sm_clock_mhz", mhz).n("kernel_ms_median", kms).n("tflops", tf)
            .raw("during", state_json(st));
        j.emit();
    }
    const size_t n = all_tf.size();
    J j("sustain_summary");
    j.t("variant", TC_NAME).n("run_s", now_s() - t0).i("samples", static_cast<long long>(n)).i("iters", iters);
    add_grid(j, blocks, threads);
    j.n("tflops_first_10s", med_range(all_tf, 0, 10)).n("tflops_last_30s", med_range(all_tf, n > 30 ? n - 30 : 0, n))
        .n("mhz_first_10s", med_range(all_mhz, 0, 10)).n("mhz_last_30s", med_range(all_mhz, n > 30 ? n - 30 : 0, n))
        .n("min", stat_of(all_mhz).mn).n("median", stat_of(all_mhz).med).n("max", stat_of(all_mhz).mx).t("unit", "MHz")
        .n("temp_c_max", stat_of(all_temp).mx).n("power_w_median", stat_of(all_power).med)
        .n("power_w_max", stat_of(all_power).mx).n("power_limit_w", first.power_limit_w)
        .raw("pre", state_json(first)).raw("post", state_json(read_state()));
    j.emit();
    CK(cudaFree(d_frag));
    CK(cudaFree(d_sinkf));
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    Ctx c = ctx_init();
    unsigned long long* d_rec = nullptr;
    dmalloc(&d_rec, sizeof(unsigned long long) * 3 * kRecMax);
    CK(cudaMemset(d_rec, 0, sizeof(unsigned long long) * 3 * kRecMax));
    if (mode == "ramp" || mode == "all") run_ramp(c, d_rec);
    if (mode == "duty" || mode == "all") run_duty(c, d_rec);
    if (mode == "sustain" || mode == "all") run_sustain(c, d_rec);
    CK(cudaFree(d_rec));
    return 0;
}
