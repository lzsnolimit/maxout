// p_overlap.cu - do two kinds of work overlap on one SM, or do their times add?
// Tensor-core instructions (-DTC_VARIANT, default BF16) together with
//   mem : 16-byte global loads from a buffer much larger than L2
//   int : nibble unpack with table lookup (integer and bit operations)
// placement:
//   samewarp  : every warp does both kinds in the same loop
//   otherwarp : even warps do the tensor work, odd warps do the other work
// The same kernel body runs three times with the same iteration count: tensor alone, other alone,
// both. Result ov_<mem|int>_<samewarp|otherwarp>_w<warps_per_sm>_r<mma_per_iter>:
//   overlap = (t_tc + t_other - t_both) / min(t_tc, t_other)     1 = full overlap, 0 = times add
//   both_over_max = t_both / max(t_tc, t_other)                  1 = floor is max(compute, other)
// Work counts (README "overlap"):
//   mma_total = blocks * tc_warps_per_block * iters * 2 * mma_per_iter
//   other_iters = ceil(iters / other_every_iters)   (the other work runs on 1 of N iterations,
//                 N chosen by the probe so that the two alone-times are of the same order)
//   bytes     = blocks * other_warps_per_block * 32 * other_iters * 16  (mem)
//   nibbles   = blocks * other_warps_per_block * 32 * other_iters * 8   (int)
//   tc_warps = other_warps = warps_per_block (samewarp) or warps_per_block / 2 (otherwarp)
#define PROBE_NAME "overlap"
#include "probe_common.h"
#include "mma_variants.h"

// WHAT bits: 1 tensor, 2 memory loads, 4 integer unpack
template <int WHAT>
__global__ void ov_kernel(const unsigned* __restrict__ frag, const uint4* __restrict__ buf, size_t n16,
                          unsigned* __restrict__ sink, acc_t* __restrict__ sinkf, int iters, int split,
                          int mma_per_iter, int other_mask) {
    const unsigned warp = threadIdx.x >> 5;
    const bool tc_role = (split == 0) || ((warp & 1u) == 0u);
    const bool ot_role = (split == 0) || ((warp & 1u) == 1u);
    const bool do_tc = ((WHAT & 1) != 0) && tc_role;
    const bool do_mem = ((WHAT & 2) != 0) && ot_role;
    const bool do_int = ((WHAT & 4) != 0) && ot_role;
    // A warp with no work in this run leaves at once: it must not spin beside the measured warps.
    if (!do_tc && !do_mem && !do_int) return;
    const unsigned a0 = frag[0], a1 = frag[1], a2 = frag[2], a3 = frag[3];
    const unsigned b0 = frag[4], b1 = frag[5], sfa = frag[6], sfb = frag[7];
    acc_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t i = gid;
    unsigned acc = 0;
    unsigned w = 12345u ^ (threadIdx.x * 2654435761u) ^ (blockIdx.x * 40503u);
    const unsigned long long lut = 0x0C08060403020100ULL;
    for (int it = 0; it < iters; ++it) {
        if (do_tc) {
            for (int r = 0; r < mma_per_iter; ++r) {
                mma1(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1, sfa, sfb);
                mma1(q0, q1, q2, q3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }
        const bool ot_now = (it & other_mask) == 0;  // the other work runs on 1 of (other_mask + 1) iterations
        if (do_mem && ot_now) {
            const uint4 v = __ldg(buf + i);
            acc += v.x ^ v.y ^ v.z ^ v.w;
            i += stride;
            if (i >= n16) i = gid;
        }
        if (do_int && ot_now) {
            w = w * 1664525u + 1013904223u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const unsigned nib = (w >> (4 * k)) & 15u;
                const int mag = static_cast<int>((lut >> ((nib & 7u) * 8u)) & 0xFFu);
                acc += static_cast<unsigned>((nib & 8u) ? -mag : mag);
            }
        }
    }
    if (threadIdx.x == 0) {
        sink[blockIdx.x] = acc;
        sinkf[blockIdx.x] = p0 + p1 + p2 + p3 + q0 + q1 + q2 + q3;
    }
}

struct Dev {
    unsigned* frag;
    uint4* buf;
    size_t n16;
    unsigned* sink;
    acc_t* sinkf;
};

static void launch_what(Ctx& c, const Dev& d, int what, int blocks, int threads, int iters, int split, int mpi, int omask) {
    switch (what) {
        case 1: ov_kernel<1><<<blocks, threads, 0, c.stream>>>(d.frag, d.buf, d.n16, d.sink, d.sinkf, iters, split, mpi, omask); break;
        case 2: ov_kernel<2><<<blocks, threads, 0, c.stream>>>(d.frag, d.buf, d.n16, d.sink, d.sinkf, iters, split, mpi, omask); break;
        case 3: ov_kernel<3><<<blocks, threads, 0, c.stream>>>(d.frag, d.buf, d.n16, d.sink, d.sinkf, iters, split, mpi, omask); break;
        case 4: ov_kernel<4><<<blocks, threads, 0, c.stream>>>(d.frag, d.buf, d.n16, d.sink, d.sinkf, iters, split, mpi, omask); break;
        default: ov_kernel<5><<<blocks, threads, 0, c.stream>>>(d.frag, d.buf, d.n16, d.sink, d.sinkf, iters, split, mpi, omask); break;
    }
}

int main() {
    Ctx c = ctx_init();
    const int reps = static_cast<int>(env_i("PROBE_REPS", 7));
    const double target_ms = env_d("PROBE_TC_MS", 25.0);
    Dev d{};
    const size_t bytes = static_cast<size_t>(env_d("PROBE_BUF_GIB", 4.0) * (1ULL << 30)) & ~static_cast<size_t>(4095);
    d.n16 = bytes / 16;
    unsigned h_frag[8] = {TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_A, TC_FRAG_B, TC_FRAG_B, TC_FRAG_S, TC_FRAG_S};
    dmalloc(&d.frag, sizeof h_frag);
    CK(cudaMemcpy(d.frag, h_frag, sizeof h_frag, cudaMemcpyHostToDevice));
    dmalloc(&d.buf, bytes);
    CK(cudaMemset(d.buf, 0x5A, bytes));
    dmalloc(&d.sink, sizeof(unsigned) * c.sms * 4);
    dmalloc(&d.sinkf, sizeof(acc_t) * c.sms * 4);

    const int wps_list[] = {8, 32};
    const int mpi_list[] = {1, 4};
    for (int wps : wps_list) {
        const int blocks = c.sms, threads = wps * 32;
        for (int split = 0; split < 2; ++split) {
            for (int mpi : mpi_list) {
                auto time_one = [&](int what, int iters, int omask) -> double {
                    warm(c);
                    cudaEvent_t e0, e1;
                    CK(cudaEventCreate(&e0));
                    CK(cudaEventCreate(&e1));
                    launch_what(c, d, what, blocks, threads, iters, split, mpi, omask);
                    CK(cudaEventRecord(e0, c.stream));
                    launch_what(c, d, what, blocks, threads, iters, split, mpi, omask);
                    CK(cudaEventRecord(e1, c.stream));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0.f;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    CK(cudaEventDestroy(e0));
                    CK(cudaEventDestroy(e1));
                    return ms;
                };
                // iteration count from the tensor-alone run
                const int iters0 = 20000;
                const double t_tc0 = time_one(1, iters0, 0);
                const int iters = t_tc0 > 0 ? static_cast<int>(std::min(2.0e9, std::max(1000.0, iters0 * target_ms / t_tc0)))
                                            : iters0;
                Meas m_tc = measure(c, reps, [&] { launch_what(c, d, 1, blocks, threads, iters, split, mpi, 0); });
                for (int kind = 0; kind < 2; ++kind) {  // 0 mem, 1 int
                    const int other = kind == 0 ? 2 : 4;
                    // balance: when the other work is slower than the tensor work, do it on 1 of
                    // (omask + 1) iterations so that the two alone-times are of the same order
                    const double t_ot0 = time_one(other, iters0, 0);
                    int omask = 0;
                    while (t_tc0 > 0 && (omask + 1) < t_ot0 / t_tc0 && omask < 4095) omask = omask * 2 + 1;
                    const double other_iters = static_cast<double>((static_cast<long long>(iters) + omask) / (omask + 1));
                    Meas m_ot = measure(c, reps, [&] { launch_what(c, d, other, blocks, threads, iters, split, mpi, omask); });
                    Meas m_bo = measure(c, reps, [&] { launch_what(c, d, other | 1, blocks, threads, iters, split, mpi, omask); });
                    const double t_tc = m_tc.t.med, t_ot = m_ot.t.med, t_bo = m_bo.t.med;
                    const int role_warps = split ? wps / 2 : wps;
                    char name[96];
                    std::snprintf(name, sizeof name, "ov_%s_%s_w%d_r%d", kind == 0 ? "mem" : "int",
                                  split ? "otherwarp" : "samewarp", wps, mpi);
                    J j(name);
                    j.t("variant", TC_NAME).i("iters", iters).i("mma_per_iter", 2 * mpi)
                        .i("other_every_iters", omask + 1).n("other_iters", other_iters)
                        .i("warps_per_sm_nominal", wps).i("tc_warps_per_block", role_warps)
                        .i("other_warps_per_block", role_warps);
                    add_grid(j, blocks, threads);
                    j.n("t_tc_ms", t_tc).n("t_other_ms", t_ot).n("t_both_ms", t_bo)
                        .n("overlap", std::min(t_tc, t_ot) > 0 ? (t_tc + t_ot - t_bo) / std::min(t_tc, t_ot) : -1.0)
                        .n("both_over_max", std::max(t_tc, t_ot) > 0 ? t_bo / std::max(t_tc, t_ot) : -1.0)
                        .n("both_over_sum", (t_tc + t_ot) > 0 ? t_bo / (t_tc + t_ot) : -1.0)
                        .n("mma_total", static_cast<double>(blocks) * role_warps * static_cast<double>(iters) * 2.0 * mpi)
                        .n("other_units_total", static_cast<double>(blocks) * role_warps * 32.0 * other_iters *
                                                    (kind == 0 ? 16.0 : 8.0))
                        .t("other_unit", kind == 0 ? "bytes" : "nibbles")
                        .n("sm_clock_mhz_tc", m_tc.sm_clock_mhz).n("sm_clock_mhz_other", m_ot.sm_clock_mhz)
                        .t("unit", "ratio");
                    add_meas(j, m_bo);
                    j.emit();
                }
            }
        }
    }
    CK(cudaFree(d.sinkf));
    CK(cudaFree(d.sink));
    CK(cudaFree(d.buf));
    CK(cudaFree(d.frag));
    return 0;
}
