// p_tc_peak.cu - tensor-core peak of ONE mma.sync form (-DTC_VARIANT, see mma_variants.h).
// Registers only: no global or shared memory load in the timed loop.
// Sweep 1: warps per SM 1..64 on every SM. Sweep 2: number of blocks (SMs) at 8 warps.
//
// Operation count (README "tc_peak"):
//   mma_total = blocks * warps_per_block * iters * TC_NCH
//   MAC       = mma_total * 16 * 8 * TC_K          (m16n8kK: M x N x K multiply-accumulates)
//   FLOP      = 2 * MAC                             (1 multiply + 1 add)
//   TFLOPS    = FLOP / seconds / 1e12
//   cycles_per_mma_per_sm = sm_clock_hz * min(blocks, sm_count) / (mma_total / seconds)
#define PROBE_NAME "tc_peak"
#include "probe_common.h"
#include "mma_variants.h"

#ifndef TC_NCH
#define TC_NCH 4  // independent accumulator chains in one warp
#endif

__global__ void tc_kernel(const unsigned* __restrict__ frag, acc_t* __restrict__ sink, int iters) {
    const unsigned a0 = frag[0], a1 = frag[1], a2 = frag[2], a3 = frag[3];
    const unsigned b0 = frag[4], b1 = frag[5], sfa = frag[6], sfb = frag[7];
    acc_t c[TC_NCH][4];
#pragma unroll
    for (int ch = 0; ch < TC_NCH; ++ch) {
        c[ch][0] = 0; c[ch][1] = 0; c[ch][2] = 0; c[ch][3] = 0;
    }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int ch = 0; ch < TC_NCH; ++ch) {
            mma1(c[ch][0], c[ch][1], c[ch][2], c[ch][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    }
    acc_t s = 0;
#pragma unroll
    for (int ch = 0; ch < TC_NCH; ++ch) s += c[ch][0] + c[ch][1] + c[ch][2] + c[ch][3];
    if (threadIdx.x == 0) sink[blockIdx.x] = s;
}

struct Point { double tflops_med; int wps; };

static Point run_point(Ctx& c, const unsigned* d_frag, acc_t* d_sink, int blocks, int wpb,
                       const std::string& name, int warps_per_sm_nominal) {
    const int threads = wpb * 32;
    // calibrate the iteration count to about PROBE_TC_MS (default 25 ms) per launch
    const double target_ms = env_d("PROBE_TC_MS", 25.0);
    int iters = 20000;
    {
        warm(c);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        tc_kernel<<<blocks, threads, 0, c.stream>>>(d_frag, d_sink, iters);
        CK(cudaEventRecord(e0, c.stream));
        tc_kernel<<<blocks, threads, 0, c.stream>>>(d_frag, d_sink, iters);
        CK(cudaEventRecord(e1, c.stream));
        CK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        if (ms > 0.f) iters = static_cast<int>(std::min(2.0e9, std::max(1000.0, iters * target_ms / ms)));
    }
    const int reps = static_cast<int>(env_i("PROBE_REPS", 10));
    Meas m = measure(c, reps, [&] { tc_kernel<<<blocks, threads, 0, c.stream>>>(d_frag, d_sink, iters); });
    const double mma_total = static_cast<double>(blocks) * wpb * static_cast<double>(iters) * TC_NCH;
    const Stat tf = rate_stat(m, mma_total * TC_FLOP_PER_MMA, 1e-12);
    const double mma_per_s = m.t.med > 0 ? mma_total / (m.t.med * 1e-3) : 0.0;
    const int sms_used = std::min(blocks, c.sms);
    J j(name);
    j.t("variant", TC_NAME).t("instruction", TC_INS).i("mma_form", MMA_FORM)
        .i("k", TC_K).i("chains", TC_NCH).i("iters", iters)
        .i("warps_per_sm_nominal", warps_per_sm_nominal).i("sms_used_assumed", sms_used)
        .i("fits_max_threads_per_sm", warps_per_sm_nominal * 32 <= c.prop.maxThreadsPerMultiProcessor ? 1 : 0);
    add_grid(j, blocks, threads);
    j.stat(tf, "TFLOPS")
        .n("mma_per_s_median", mma_per_s)
        .n("mac_per_s_median", mma_per_s * TC_MAC_PER_MMA)
        .n("flop_per_mma", TC_FLOP_PER_MMA)
        .n("cycles_per_mma_per_sm", mma_per_s > 0 ? m.sm_clock_mhz * 1e6 * sms_used / mma_per_s : -1.0)
        .n("cycles_per_mma_per_warp",
           mma_per_s > 0 ? m.sm_clock_mhz * 1e6 * blocks * wpb / mma_per_s : -1.0);
    add_meas(j, m);
    j.emit();
    return Point{tf.med, warps_per_sm_nominal};
}

int main() {
    Ctx c = ctx_init();
    unsigned h_frag[8] = {TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_B, TC_FRAG_B, TC_FRAG_S, TC_FRAG_S};
    unsigned* d_frag = nullptr;
    acc_t* d_sink = nullptr;
    dmalloc(&d_frag, sizeof h_frag);
    CK(cudaMemcpy(d_frag, h_frag, sizeof h_frag, cudaMemcpyHostToDevice));
    dmalloc(&d_sink, sizeof(acc_t) * static_cast<size_t>(c.sms) * 4);

    // Sweep 1: warps per SM. Up to 32: one block on each SM (assumed placement, not readable).
    // 48 and 64: two blocks on each SM. A point with fits_max_threads_per_sm = 0 cannot be
    // resident at one time (device limit of threads per SM): it runs in waves and is not a
    // "64 warps per SM" measurement. Two blocks also need <= 65536 / (2 * threads) registers
    // per thread (see the register count of tc_kernel in bin/build.log).
    const int wps_list[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64};
    Point best{0.0, 0};
    for (int wps : wps_list) {
        const int bps = wps > 32 ? 2 : 1;
        const int wpb = wps / bps;
        char name[64];
        std::snprintf(name, sizeof name, "%s_w%d", TC_NAME, wps);
        const Point p = run_point(c, d_frag, d_sink, c.sms * bps, wpb, name, wps);
        if (p.tflops_med > best.tflops_med) best = p;
    }
    // Sweep 2: number of blocks at 8 warps per block (scaling over the SMs).
    const int blk_list[] = {1, 2, c.sms / 4, c.sms / 2, c.sms};
    for (int b : blk_list) {
        if (b < 1) continue;
        char name[64];
        std::snprintf(name, sizeof name, "%s_blocks%d_w8", TC_NAME, b);
        run_point(c, d_frag, d_sink, b, 8, name, 8);
    }
    J("peak_" TC_NAME).t("variant", TC_NAME).n("tflops_median_best", best.tflops_med)
        .i("at_warps_per_sm", best.wps).t("unit", "TFLOPS").emit();
    CK(cudaFree(d_frag));
    CK(cudaFree(d_sink));
    return 0;
}
