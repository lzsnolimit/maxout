#pragma once

#include "format/exl3_loader.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qwen4 {

// =============================================================================
// Hyper-Connections (4-Stream Gated Residual, FP32 streams [M, 4, 2048])
// =============================================================================
// Expand [M, 2048] FP16 token embeddings into [M, 4, 2048] FP32 stream stack.
void launch_hc_expand_f32(
    const half* emb_f16,
    float* streams_f32,
    int M,
    int hidden_size,
    cudaStream_t stream
);

// Per-stream GemmaRMSNorm (add_one=true) on [M, 4, 2048] FP32 -> [M, 8192] FP16 normed.
void launch_hc_norm_f32_to_f16(
    const float* streams_f32,
    const uint16_t* norm_w_f16,
    half* normed_f16,
    int M,
    int hc_count,
    int hidden_size,
    float eps,
    cudaStream_t stream
);

// Low-rank SiLU gate + inject + mix:
//   t = silu((normed @ down^T) / 4) -> [M, 256]
//   w = sigmoid(t @ up^T)           -> [M, 4, 2048]
//   mixed = mean_h(w[h] * normed[h]) -> [M, 2048] FP16
//   post = 2 * sigmoid((normed @ inject^T) / 4) -> [M, 4] FP32 (optional)
void launch_hc_mix_f16(
    cublasHandle_t cublas,
    const HyperConnectionWeights& hc,
    const float* streams_f32,
    half* mixed_out_f16,       // [M, 2048]
    float* post_out_f32,       // [M, 4] or nullptr for final_mixer
    half* scratch_normed,      // [M, 8192]
    half* scratch_lowrank,     // [M, 256]
    half* scratch_up,          // [M, 8192]
    half* scratch_inj,         // [M, 4]
    int M,
    float eps,
    cudaStream_t stream
);

// Fused residual apply + next-site GemmaRMSNorm (eliminates 80 launches & 1/2 streams_f32 traffic!).
void launch_hc_apply_and_mix_f16(
    cublasHandle_t cublas,
    const HyperConnectionWeights& hc,
    float* streams_f32_io,
    const half* prev_branch_f16,
    const float* prev_post_f32,
    half* mixed_out_f16,
    float* post_out_f32,
    half* scratch_normed,
    half* scratch_lowrank,
    half* scratch_up,
    half* scratch_inj,
    int M,
    float eps,
    cudaStream_t stream
);

// Apply sublayer branch output back into 4 FP32 streams:
//   streams[m, h, d] += post[m, h] * branch_f16[m, d]
void launch_hc_apply_f32(
    float* streams_f32,
    const half* branch_f16,
    const float* post_f32,
    int M,
    int hc_count,
    int hidden_size,
    cudaStream_t stream
);

// =============================================================================
// Gated DeltaNet (GDN) Linear Attention (30 layers)
// =============================================================================
// Fused M=1 GDN in_proj_a [32, 2048] + in_proj_b [32, 2048] (replaces 60 cuBLAS calls/tok!).
void launch_gdn_proj_ab_m1_fast(
    const half* x_in,
    const half* w_a,
    const half* w_b,
    half* out_a,
    half* out_b,
    cudaStream_t stream
);

// Depthwise causal conv1d (K=4) + SiLU on [T, 8192] FP16 with rolling state [8192, 3] FP16.
// Fused M=1..5 GDN in_proj_a + in_proj_b GEMV (reads weights ONCE for all M rows, zero cuBLAS!).
void launch_gdn_proj_ab_m_fast(
    const half* x_in,          // [M, 2048]
    const half* w_a,           // [32, 2048]
    const half* w_b,           // [32, 2048]
    half* out_a,               // [M, 32]
    half* out_b,               // [M, 32]
    int M,
    cudaStream_t stream
);

void launch_gdn_conv1d_silu_f16(
    const half* in_qkv,        // [T, 8192]
    const uint16_t* conv_w_bf16, // [8192, 4] BF16
    half* conv_state_io,       // [8192, 3] FP16
    half* out_qkv,             // [T, 8192]
    int T,
    int channels,
    cudaStream_t stream
);

// L2-norm Q/K + compute decay g and beta + exact GDN delta-rule recurrence on FP32 state [32, 128, 128].
void launch_gdn_recurrence_f32(
    const half* conv_qkv,      // [T, 8192] (Q: 16*128, K: 16*128, V: 32*128)
    const half* in_a,          // [T, 32]
    const half* in_b,          // [T, 32]
    const uint16_t* A_log_bf16,// [32]
    const uint16_t* dt_bias_bf16, // [32]
    float* ssm_state_io,       // [32, 128, 128] FP32
    half* y_out,               // [T, 4096] FP16
    int T,
    cudaStream_t stream
);

// Sigmoid-gated RMSNorm (add_one=false) on GDN output [M, 32, 128]:
//   y[m, h, d] = rms_norm(y[m, h, :]) * norm_w[d] * sigmoid(z[m, h, d])
void launch_gdn_gated_rmsnorm_f16(
    half* y_io,                // [M, 4096]
    const half* z_in,          // [M, 4096]
    const uint16_t* norm_w_bf16, // [128]
    int M,
    float eps,
    cudaStream_t stream
);

// =============================================================================
// Qwen Sparse Attention (QSA) + Group-32 k4v4 Paged KV (NO raw_k bloat!)
// =============================================================================
// Quantize & write K, V into paged k4v4 pool (144 B/head), apply Q/K GemmaRMSNorm + partial RoPE (rot=64),
// and update 4-token raw_k tail -> write BF16 pooled indexer key whenever a 4-token block completes!
void launch_qsa_prep_and_write_k4v4(
    const half* q_proj_in,       // [T, 8192] (16*256 Q interleaved with 16*256 gate per head)
    const half* k_proj_in,       // [T, 512]
    const half* v_proj_in,       // [T, 512]
    const half* idx_qk_in,       // [T, 640]  (4*128 Q + 1*128 K)
    const uint16_t* q_norm_bf16, // [256]
    const uint16_t* k_norm_bf16, // [256]
    const uint16_t* iq_norm_bf16,// [128]
    const uint16_t* ik_norm_bf16,// [128]
    half* q_out,                 // [T, 16, 256]
    half* gate_out,              // [T, 16, 256]
    half* idx_q_out,             // [T, 4, 128]
    uint8_t* k_pool_layer,       // [num_pages, 16, 2, 144 B]
    uint8_t* v_pool_layer,       // [num_pages, 16, 2, 144 B]
    uint16_t* pk_pool_layer,     // [num_pages, 4, 128] BF16
    half* raw_k_tail_io,         // [4, 128] FP16 per stream (ONLY 1 KiB per layer!)
    const int32_t* block_table,  // [num_pages_seq]
    int T,
    int pos_offset,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

// Score BF16 pooled indexer keys for query token t and select top-K blocks (block_topk <= 512).
void launch_qsa_indexer_topk(
    const half* idx_q,           // [T, 4, 128]
    const uint16_t* pk_pool_layer, // [num_pages, 4, 128] BF16
    const int32_t* block_table,
    float* scores_scratch,       // [T, max_blocks]
    int32_t* sel_blocks_out,     // [T, block_topk]
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream
);

// Decode / verify QSA sparse FlashAttention over paged k4v4 KV pool with output sigmoid gate:
//   out[t, h, d] = attn_out[t, h, d] * sigmoid(gate[t, h, d])
void launch_qsa_attn_k4v4_paged(
    const half* q_in,            // [T, 16, 256]
    const half* gate_in,         // [T, 16, 256]
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    const int32_t* sel_blocks,   // [T, block_topk] or nullptr when kv_len <= budget
    half* out_f16,               // [T, 16, 256]
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream
);

// =============================================================================
// MoE Router (Top-8 Softmax) + Fused Top-8 EXL3 Expert GEMV (K=2.5 / K=2.0)
// =============================================================================
// Fused M=1 single-launch MoE router GEMV + softmax + top-8 (replaces cuBLAS + top8 kernel).
// Fused M=1..5 MoE router GEMV + softmax + top-8 (reads router_w ONCE for all M rows, zero cuBLAS!).
void launch_moe_router_m_fast(
    const half* x_in,
    const half* router_w,
    float* scratch_logits_m256_f32,
    int32_t* top8_ids,
    float* top8_weights,
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
);

void launch_moe_router_m1_fast(
    const half* x_in,
    const half* router_w,
    float* scratch_logits_256_f32,
    int32_t* top8_ids,
    float* top8_weights,
    bool norm_topk_prob,
    cudaStream_t stream
);

void launch_moe_router_top8_f32(
    const float* router_logits_f32, // [M, 256] FP32
    int32_t* top8_ids,              // [M, 8]
    float* top8_weights,            // [M, 8]
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
);

void launch_dense_linear_f16_to_f32(
    cublasHandle_t cublas,
    const half* x,
    const half* w_nk,
    float* y_f32,
    int M,
    int K,
    int N,
    cudaStream_t stream
);

void launch_moe_router_gemv_top8_m1(
    const half* x_in,            // [1, 2048]
    const half* router_w,        // [256, 2048]
    int32_t* top8_ids,           // [1, 8]
    float* top8_weights,         // [1, 8]
    bool norm_topk_prob,
    cudaStream_t stream
);

// Device-pointer position variants for WDDM CUDA Graph decode capture (M=1, static graph!).
void launch_qsa_prep_and_write_k4v4_devpos(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    const uint16_t* ik_norm_bf16,
    half* q_out,
    half* gate_out,
    half* idx_q_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    const int32_t* d_pos,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_attn_k4v4_paged_devpos(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    const int32_t* sel_blocks,
    half* out_f16,
    const int32_t* d_pos,
    int block_topk,
    cudaStream_t stream
);

// Ring-offset devpos QSA variants for CUDA-Graphed chained 1207 MTP drafts (pos = (*d_pos + pos_add) % mod_cap).
void launch_qsa_prep_and_write_k4v4_devpos_ring(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    const uint16_t* ik_norm_bf16,
    half* q_out,
    half* gate_out,
    half* idx_q_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    const int32_t* d_pos,
    int pos_add,
    int mod_cap,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_attn_k4v4_paged_devpos_ring(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    half* out_f16,
    const int32_t* d_pos,
    int pos_add,
    int mod_cap,
    int block_topk,
    cudaStream_t stream
);

// Batched T-row devpos QSA variants for CUDA-Graphed speculative Verify-K (T = 2..5)!
void launch_qsa_prep_and_write_k4v4_batch_devpos(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    const uint16_t* ik_norm_bf16,
    half* q_out,
    half* gate_out,
    half* idx_q_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    int T,
    const int32_t* d_pos_offset,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_attn_k4v4_paged_batch_devpos(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    half* out_f16,
    int T,
    const int32_t* d_pos_offset,
    int block_topk,
    cudaStream_t stream
);

void launch_moe_router_top8_f16(
    const half* router_logits,   // [M, 256]
    int32_t* top8_ids,           // [M, 8]
    float* top8_weights,         // [M, 8]
    int M,
    bool norm_topk_prob,
    cudaStream_t stream
);

// Fused Top-8 MoE experts forward for small M (1..8), with optional GPU unique-expert deduplication (M=2..5):
//   out[m, :] = sum_{k=0..7} w[m, k] * down_e(silu(gate_e(x[m])) * up_e(x[m]))
//   When M in [2..5] and scratch_u_buf != nullptr (>= 280 int32s), deduplicates shared experts across M tokens
//   inside a 100% static CUDA Graph so each unique expert trellis is read from VRAM EXACTLY ONCE!
void launch_moe_top8_exl3_gemv(
    const MoeWeights& moe,
    const half* x_in,            // [M, 2048]
    const int32_t* top8_ids,     // [M, 8]
    const float* top8_weights,   // [M, 8]
    half* out_f16,               // [M, 2048]
    half* scratch_mid,           // [M, 8, 512]
    half* scratch_xh,            // [2 * M * 8, 2048]
    half* scratch_yh,            // [M * 8, 2048]
    int M,
    cudaStream_t stream,
    int32_t* scratch_u_buf = nullptr
);

void launch_silu_mul_f16(
    const half* gate,
    const half* up,
    half* out,
    int n,
    cudaStream_t stream
);

// Add sigmoid-gated shared expert output into MoE output:
//   moe_out[m, d] += sigmoid(shared_gate_logit[m]) * shared_out[m, d]
void launch_moe_add_shared_f16(
    half* moe_out_io,            // [M, 2048]
    const half* shared_out,      // [M, 2048]
    const half* shared_gate_logit, // [M]
    int M,
    cudaStream_t stream
);

// Fused M=1..5 Shared Expert (K=6 gate/up/down + sigmoid gate + residual add into moe_out_io):
// Reads 90.74 MiB shared weights ONCE for all M rows (5 lean kernels, zero memsets, zero cuBLAS!).
void launch_moe_shared_m_fast(
    const MoeWeights& moe,
    const half* x_in,            // [M, 2048]
    half* moe_out_io,            // [M, 2048] accumulated in-place
    half* scratch_xh,            // >= M * 4096 halfs
    half* scratch_yh,            // >= M * 2048 halfs
    half* scratch_gate_scalar,   // [M] half
    int M,
    cudaStream_t stream
);

inline void launch_moe_shared_m1_fast(
    const MoeWeights& moe,
    const half* x_in,
    half* moe_out_io,
    half* scratch_xh,
    half* scratch_yh,
    half* scratch_gate_scalar,
    cudaStream_t stream
) {
    launch_moe_shared_m_fast(moe, x_in, moe_out_io, scratch_xh, scratch_yh, scratch_gate_scalar, 1, stream);
}

// =============================================================================
// PLE (Engram) Scatter + Signed-Sqrt Gate-Norm + Dilated Causal Conv1D (K=4, d=3)
// =============================================================================
// Scatter unique decoded NG8 rows [U, 128] via inverse [T * 16] into [T, 2048] FP16.
void launch_ple_scatter_f16(
    const half* unique_rows,     // [U, 128]
    const int32_t* inverse,      // [T * 16]
    half* ple_emb_out,           // [T, 2048]
    int T,
    cudaStream_t stream
);

void launch_ple_gate_norm_f16(
    const half* raw_keys,        // [M, 4, 2048]
    const half* values,          // [M, 2048]
    const float* streams_f32,    // [M, 4, 2048]
    const uint16_t* norm_key_bf16,
    const uint16_t* norm_query_bf16,
    const uint16_t* norm_conv_bf16,
    half* gated_val_out,         // [M, 4, 2048]
    half* normed_conv_out,       // [M, 4, 2048]
    int M,
    float eps,
    cudaStream_t stream
);

void launch_ple_dilated_conv_add_f32(
    float* streams_f32_io,       // [T, 8192]
    half* conv_state_io,         // [9, 8192] (state_len = (4-1)*3 = 9)
    const half* gated_val,       // [T, 8192]
    const half* normed_conv,     // [T, 8192]
    const uint16_t* conv_w_f16,  // [8192, 4] F16
    int T,
    cudaStream_t stream
);

// =============================================================================
// 1207 MTP Input Combine & Argmax
// =============================================================================
// Zero-backup speculative verify-K GDN & PLE kernels (commits row 0 in-place; rows 1..T-1 read-only in registers!).
void launch_gdn_conv1d_silu_verify_k_f16(
    const half* in_qkv,
    const uint16_t* conv_w_bf16,
    half* conv_state_io,
    half* out_qkv,
    int T,
    int channels,
    cudaStream_t stream
);

void launch_gdn_recurrence_verify_k_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    int T,
    cudaStream_t stream
);

// Single-pass 1024-thread float4 GDN commit for accepted speculative rows (commits t == T - 1 into ssm_state_io!).
void launch_gdn_recurrence_commit_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    int T,
    cudaStream_t stream
);

struct GdnCommitLayerEntry {
    const uint16_t* conv_w_bf16;
    const uint16_t* A_log_bf16;
    const uint16_t* dt_bias_bf16;
    half* conv_state_io;
    float* ssm_state_io;
    const half* spec_qkv_row1;   // &d_spec_gdn_qkv_[g * kMaxSpecT * 8192 + 8192]
    const half* spec_conv_row1;  // &d_spec_gdn_conv_[g * kMaxSpecT * 8192 + 8192]
    const half* spec_a_row1;     // &d_spec_gdn_a_[g * kMaxSpecT * 32 + 32]
    const half* spec_b_row1;     // &d_spec_gdn_b_[g * kMaxSpecT * 32 + 32]
};

// Commit ALL 30 GDN layers' conv_state + ssm_state for accepted rows [1..n_acc] in 2 GPU launches total!
void launch_gdn_commit_all30_f32(
    const GdnCommitLayerEntry* entries_dev,
    int num_gdn_layers,
    int n_acc,
    cudaStream_t stream
);

void launch_ple_dilated_conv_verify_k_f32(
    float* streams_f32_io,
    half* conv_state_io,
    const half* gated_val,
    const half* normed_conv,
    const uint16_t* conv_w_f16,
    int T,
    cudaStream_t stream
);

void launch_rmsnorm_gemma_f32_to_f16(
    const float* in_f32,
    const uint16_t* norm_w_f16,
    half* out_f16,
    int M,
    int D,
    float eps,
    cudaStream_t stream
);

void launch_rmsnorm_gemma_f16(
    const half* in_f16,
    const uint16_t* norm_w,
    bool weight_is_bf16,
    half* out_f16,
    int M,
    int D,
    float eps,
    cudaStream_t stream
);

void launch_mtp_combine_streams_f32(
    const half* proj_hidden_4x,  // [M, 4, 2048]
    const half* proj_emb,        // [M, 2048]
    float* streams_out_f32,      // [M, 4, 2048]
    int M,
    cudaStream_t stream
);

void launch_argmax_f16(
    const half* logits,          // [M, vocab_size]
    int32_t* out_ids,            // [M]
    int M,
    int vocab_size,
    cudaStream_t stream
);

// =============================================================================
// Dense F16 Matrix Multiply helper via cuBLAS Tensor Core (for HC, router, PLE, in_proj_a/b)
// =============================================================================
// Row-major: y[M, N] = x[M, K] @ W[N, K]^T  (standard PyTorch F.linear layout!)
void launch_dense_linear_f16(
    cublasHandle_t cublas,
    const half* x,               // [M, K]
    const half* w_nk,            // [N, K]
    half* y,                     // [M, N]
    int M,
    int K,
    int N,
    cudaStream_t stream
);

}  // namespace qwen4
