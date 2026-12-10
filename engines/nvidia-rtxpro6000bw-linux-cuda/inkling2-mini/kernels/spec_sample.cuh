// Kernels of sampled speculative rounds (node S1): the filtered distribution of each logit row, the draft sample
// of each stream and the exact accept rule of each run, all on the device; only tokens go to the host.
// The statements are the CTA programs of src/spec/sample_dev.hpp (one device thread per `tid`); this file has the
// phase loop only (work, reduce, control). One CTA per row or run, up to 1,024 threads. Design: docs/DECODE_PATH.md section 7.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "spec/sample_dev.hpp"

namespace mxd {

// Phase loop of the row program. sh: the shared state of the CTA.
template <class Src>
__device__ inline void ss_row_cta(mx::spec::SsShared& sh, const Src& src, float* w, const mx::spec::SsRowJob& job, mx::spec::SsDesc* desc, int V) {
    const int tid = threadIdx.x, nt = blockDim.x;
    if (tid == 0) sh.phase = mx::spec::kSsMax;
    __syncthreads();
    while (sh.phase >= 0) {
        mx::spec::ss_row_work(sh, tid, nt, V, src, w, job.prm);
        __syncthreads();
        mx::spec::ss_reduce(sh, tid, nt);
        __syncthreads();
        if (tid == 0) mx::spec::ss_row_ctrl(sh, nt, job, desc);
        __syncthreads();
    }
}

// Target rows. logits: FP32 [rows, stride] (the soft-capped logits of the round); jobs [rows]; w: FP32 [rows, V];
// desc [rows]. Grid = rows.
__global__ void k_ss_rows(const float* logits, int64_t stride, const mx::spec::SsRowJob* jobs, float* w, mx::spec::SsDesc* desc, int V) {
    __shared__ mx::spec::SsShared sh;
    const int64_t r = blockIdx.x;
    const mx::spec::SsRowJob job = jobs[r];
    if (!job.active) return;
    const mx::spec::SsSrcF32 src{logits + r * stride};
    ss_row_cta(sh, src, w + r * V, job, desc + r, V);
}

// Draft rows of step i for S streams (the logits of k_draft_pick_b). base: BF16 [S * 7, base_stride], row
// s * 7 + i; bias_sum: FP32 [S, V]; fold_bias: BF16 [V]; jobs [S]; w: FP32 [S, V] and desc [S] of this step;
// tok [S]: the token of each stream (the sample, or the index of the largest logit for a greedy job). Grid = S.
__global__ void k_ss_draft_pick(const uint16_t* base, int64_t base_stride, const float* bias_sum, const uint16_t* fold_bias, const mx::spec::SsRowJob* jobs, float* w,
                                mx::spec::SsDesc* desc, int32_t* tok, int V, float cap, int i) {
    __shared__ mx::spec::SsShared sh;
    const int64_t s = blockIdx.x;
    const mx::spec::SsRowJob job = jobs[s];
    if (!job.active) return;
    const mx::spec::SsSrcDraft src{base + (s * 7 + i) * base_stride, bias_sum + s * V, fold_bias, cap};
    ss_row_cta(sh, src, w + s * V, job, desc + s, V);
    if (threadIdx.x == 0) tok[s] = desc[s].tok;
}

// Accept rule of each run. Grid = runs.
__global__ void k_ss_accept(mx::spec::SsAcceptArgs a, const mx::spec::SsRun* runs, mx::spec::SsRunOut* out) {
    __shared__ mx::spec::SsShared sh;
    const int tid = threadIdx.x, nt = blockDim.x;
    const mx::spec::SsRun& run = runs[blockIdx.x];
    if (!run.active) return;
    if (tid == 0) sh.phase = mx::spec::kSsTest;
    __syncthreads();
    while (sh.phase >= 0) {
        mx::spec::ss_accept_work(sh, tid, nt, a, run);
        __syncthreads();
        mx::spec::ss_reduce(sh, tid, nt);
        __syncthreads();
        if (tid == 0) mx::spec::ss_accept_ctrl(sh, nt, a, run, out + blockIdx.x);
        __syncthreads();
    }
}

}  // namespace mxd
