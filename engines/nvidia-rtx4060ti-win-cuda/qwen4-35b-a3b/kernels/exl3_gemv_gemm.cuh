#pragma once

#include "format/exl3_loader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define KPROF_BEGIN(var, name, stream) ::qwen4::KProfScope* var = ::qwen4::kprof_enabled() ? new ::qwen4::KProfScope(name, stream) : nullptr
#define KPROF_END(var) delete var

namespace qwen4 {

// Reference switch (env QWEN4_CUDA_REF=1) + launch counters for HLO verification.
struct Exl3KernelCounters {
    uint64_t gemv_fast = 0;
    uint64_t gemm_recon_cublas = 0;
    uint64_t moe_fused = 0;
    uint64_t ref_fallbacks = 0;
};

Exl3KernelCounters& exl3_counters();
bool exl3_force_reference();
void exl3_set_force_reference(bool force);

// Diagnostic kernel sub-profiler (env QWEN4_KPROF=1). A scope synchronizes the stream before and after,
// so the time of the kernels launched inside is isolated. It changes the launch pattern: diagnosis only.
bool kprof_enabled();
void kprof_add(const char* name, double ms);
void kprof_dump();
void kprof_reset();
struct KProfScope {
    const char* name;
    cudaStream_t stream;
    bool enabled;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    KProfScope(const char* n, cudaStream_t st) : name(n), stream(st), enabled(kprof_enabled()) {
        if (enabled) {
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
        }
    }
    ~KProfScope() {
        if (enabled) {
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            kprof_add(name, static_cast<double>(ms));
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
};

// 128-wide orthonormal Walsh-Hadamard transform with pre-scale `suh`:
//   out[r, i] = WHT128(in[r, ...] * suh[...])[i]
void launch_wht128_pre_f16(
    const half* x,
    const half* suh,
    half* xh,
    int rows,
    int dim,
    cudaStream_t stream
);

// 128-wide orthonormal Walsh-Hadamard transform with post-scale `svh`:
//   out[r, j] = WHT128(yh[r, ...])[j] * svh[j]
void launch_wht128_post_f16(
    const half* yh,
    const half* svh,
    half* y,
    int rows,
    int dim,
    cudaStream_t stream
);

// Exact EXL3 trellis tile reconstruction to row-major [in_features, out_features] FP16
// (used for prefill cuBLAS Tensor Core GEMM slices and QWEN4_CUDA_REF=1 verification).
void launch_exl3_reconstruct_f16(
    const Exl3Matrix& w,
    half* out_kn,
    int n_tile_start,
    int n_tile_count,
    cudaStream_t stream
);

// EXL3 Linear projection: y[rows, N] = x[rows, K] @ W_exl3[K, N]
// Uses direct register-dequant GEMV for small rows (1..8) and sliced reconstruct + cuBLAS
// Tensor Core GEMM for prefill (or when QWEN4_CUDA_REF=1).
void launch_exl3_linear_f16(
    cublasHandle_t cublas,
    const Exl3Matrix& w,
    const half* x,          // [rows, K]
    half* y,                // [rows, N]
    half* scratch_xh,       // [rows, K]
    half* scratch_yh,       // [rows, N]
    half* scratch_w_recon,  // at least K * min(N, 128) halfs for ref fallback
    int rows,
    cudaStream_t stream
);

// Active-vocab-chunk masked M=1 EXL3 lm_head for lossless MTP draft speedup:
// Only evaluates 4K-row chunks whose bit in *d_active_chunks_mask is 1 (3.6x fewer DRAM reads!).
// Trunk verify always uses the full unmasked launch_exl3_linear_f16 -> 100% lossless greedy parity.
void launch_exl3_lm_head_masked_m1(
    const Exl3Matrix& w,
    const half* x,
    half* y,
    half* scratch_xh,
    const uint64_t* d_active_chunks_mask,
    cudaStream_t stream
);

// Wave D8: Batched M=1..16 active-vocab-block masked EXL3 lm_head (BM=16 TC MMA -> M=3 beams at M=1 cost!).
void launch_exl3_lm_head_masked_m16(
    const Exl3Matrix& w,
    const half* x,
    half* y,
    half* scratch_xh,
    const uint64_t* d_active_blocks_mask,
    int rows,
    cudaStream_t stream
);

// Decode token embeddings from EXL3 trellis table:
//   embed_tokens.trellis: [vocab, 776] (8 groups of 256 -> 97 u16/group: 1 fp16 scale + 96 u16 K=6 ring)
//   embed_tokens.signs:   [8, 256] fp16
//   group = signs[g] * WHT256(decode_mul1(states) * scale)
void launch_exl3_embed_lookup_f16(
    const Exl3EmbeddingTable& emb,
    const int32_t* token_ids,
    half* out_hidden,       // [num_tokens, 2048]
    int num_tokens,
    cudaStream_t stream
);

// Decode NG8 PLE rows from packed NVMe gather buffer:
//   packed: [num_unique, 65] uint16 (word 0 = fp16 scale, words 1..64 = K=8 ring for 128 elems)
//   row[i] = decode_mul1(state_i) * scale + head_bias[head, i]
void launch_ng8_ple_dequant_f16(
    const uint16_t* packed_rows,
    const uint8_t* unique_heads,
    const half* head_bias,  // [16, 128]
    half* out_rows,         // [num_unique, 128]
    int num_unique,
    cudaStream_t stream
);

}  // namespace qwen4
