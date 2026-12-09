// p_arith.cu - ordinary (non tensor-core) arithmetic peaks, registers only.
//   fma_w<warps_per_sm>          : FP32 fused multiply-add, 8 independent chains per thread
//   nib_mask_w<warps_per_sm>     : unpack 8 nibbles of a 32-bit word (shift + mask), integer add
//   nib_lut_w<warps_per_sm>      : the same + E2M1 magnitude from a 64-bit in-register table + sign
// Operation count (README "arith"):
//   fma  : FLOP = blocks * threads * iters * 8 chains * 2        (1 multiply + 1 add per FMA)
//   nib  : nibbles = blocks * threads * iters * 8                (8 nibbles of one word per iter)
//          bytes_of_packed_weights = nibbles / 2
// The machine instructions per nibble are the compiler's choice: the probe gives a rate for this
// source pattern, not a cycle count per instruction.
#define PROBE_NAME "arith"
#include "probe_common.h"

__global__ void fma_kernel(float* __restrict__ sink, int iters, float a, float b) {
    float x0 = threadIdx.x * 1e-3f, x1 = x0 + 0.1f, x2 = x0 + 0.2f, x3 = x0 + 0.3f;
    float x4 = x0 + 0.4f, x5 = x0 + 0.5f, x6 = x0 + 0.6f, x7 = x0 + 0.7f;
    for (int i = 0; i < iters; ++i) {
        x0 = __fmaf_rn(x0, a, b); x1 = __fmaf_rn(x1, a, b); x2 = __fmaf_rn(x2, a, b); x3 = __fmaf_rn(x3, a, b);
        x4 = __fmaf_rn(x4, a, b); x5 = __fmaf_rn(x5, a, b); x6 = __fmaf_rn(x6, a, b); x7 = __fmaf_rn(x7, a, b);
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

// mode 0: shift + mask + add. mode 1: + table lookup (E2M1 magnitudes x2: 0,1,2,3,4,6,8,12) + sign.
template <int MODE>
__global__ void nib_kernel(unsigned* __restrict__ sink, int iters, unsigned seed) {
    unsigned w = seed ^ (threadIdx.x * 2654435761u) ^ (blockIdx.x * 40503u);
    unsigned acc = 0;
    const unsigned long long lut = 0x0C08060403020100ULL;
    for (int i = 0; i < iters; ++i) {
        w = w * 1664525u + 1013904223u;  // the next packed word (stands for a loaded word)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const unsigned nib = (w >> (4 * k)) & 15u;
            if (MODE == 0) {
                acc += nib;
            } else {
                const int mag = static_cast<int>((lut >> ((nib & 7u) * 8u)) & 0xFFu);
                acc += static_cast<unsigned>((nib & 8u) ? -mag : mag);
            }
        }
    }
    if (threadIdx.x == 0) sink[blockIdx.x] = acc;
}

template <class L>
static int calibrate(Ctx& c, int iters0, double target_ms, L&& launch_with) {
    warm(c);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    launch_with(iters0);
    CK(cudaEventRecord(e0, c.stream));
    launch_with(iters0);
    CK(cudaEventRecord(e1, c.stream));
    CK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    if (ms <= 0.f) return iters0;
    return static_cast<int>(std::min(2.0e9, std::max(1000.0, iters0 * target_ms / ms)));
}

int main() {
    Ctx c = ctx_init();
    const int reps = static_cast<int>(env_i("PROBE_REPS", 10));
    const double target_ms = env_d("PROBE_TC_MS", 25.0);
    float* d_f = nullptr;
    unsigned* d_u = nullptr;
    dmalloc(&d_f, sizeof(float) * c.sms * 4);
    dmalloc(&d_u, sizeof(unsigned) * c.sms * 4);
    const float fa = static_cast<float>(env_d("PROBE_FMA_A", 0.9999));
    const float fb = static_cast<float>(env_d("PROBE_FMA_B", 0.0001));
    const int wps_list[] = {1, 2, 4, 8, 16, 32, 64};
    double best_fma = 0, best_mask = 0, best_lut = 0;
    for (int wps : wps_list) {
        const int bps = wps > 32 ? 2 : 1;
        const int blocks = c.sms * bps, threads = (wps / bps) * 32;
        char name[64];
        {
            const int iters = calibrate(c, 20000, target_ms, [&](int it) {
                fma_kernel<<<blocks, threads, 0, c.stream>>>(d_f, it, fa, fb);
            });
            Meas m = measure(c, reps, [&] { fma_kernel<<<blocks, threads, 0, c.stream>>>(d_f, iters, fa, fb); });
            const double flop = static_cast<double>(blocks) * threads * static_cast<double>(iters) * 8.0 * 2.0;
            const Stat r = rate_stat(m, flop, 1e-12);
            std::snprintf(name, sizeof name, "fma_w%d", wps);
            J j(name);
            j.i("iters", iters).i("chains", 8).i("warps_per_sm_nominal", wps).n("flop_per_rep", flop)
                .i("fits_max_threads_per_sm", wps * 32 <= c.prop.maxThreadsPerMultiProcessor ? 1 : 0);
            add_grid(j, blocks, threads);
            j.stat(r, "TFLOPS");
            add_meas(j, m);
            j.emit();
            best_fma = std::max(best_fma, r.med);
        }
        for (int mode = 0; mode < 2; ++mode) {
            auto launch = [&](int it) {
                if (mode == 0) {
                    nib_kernel<0><<<blocks, threads, 0, c.stream>>>(d_u, it, 12345u);
                } else {
                    nib_kernel<1><<<blocks, threads, 0, c.stream>>>(d_u, it, 12345u);
                }
            };
            const int iters = calibrate(c, 20000, target_ms, launch);
            Meas m = measure(c, reps, [&] { launch(iters); });
            const double nibs = static_cast<double>(blocks) * threads * static_cast<double>(iters) * 8.0;
            const Stat r = rate_stat(m, nibs, 1e-12);  // 1e12 nibbles per second
            std::snprintf(name, sizeof name, "%s_w%d", mode == 0 ? "nib_mask" : "nib_lut", wps);
            J j(name);
            j.i("iters", iters).i("warps_per_sm_nominal", wps).n("nibbles_per_rep", nibs)
                .i("fits_max_threads_per_sm", wps * 32 <= c.prop.maxThreadsPerMultiProcessor ? 1 : 0)
                .n("packed_gbps_median", r.med * 1e12 / 2.0 / 1e9);
            add_grid(j, blocks, threads);
            j.stat(r, "1e12 nibbles/s");
            add_meas(j, m);
            j.emit();
            if (mode == 0) best_mask = std::max(best_mask, r.med);
            else best_lut = std::max(best_lut, r.med);
        }
    }
    J("peak_fma").n("tflops_median_best", best_fma).t("unit", "TFLOPS").emit();
    J("peak_nib_mask").n("tnib_per_s_median_best", best_mask).n("packed_gbps", best_mask * 500.0)
        .t("unit", "1e12 nibbles/s").emit();
    J("peak_nib_lut").n("tnib_per_s_median_best", best_lut).n("packed_gbps", best_lut * 500.0)
        .t("unit", "1e12 nibbles/s").emit();
    CK(cudaFree(d_f));
    CK(cudaFree(d_u));
    return 0;
}
