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
// Optional parallel branch for the inject reduce kernel of an HC mixer (M <= 16 path). The caller owns the
// stream and the events; inside a stream capture the reduce kernel becomes a branch beside down -> SiLU -> up.
struct HcInjectFork {
    cudaStream_t aux = nullptr;
    cudaEvent_t fork_ev = nullptr;
    cudaEvent_t join_ev = nullptr;
};

// L2 prefetch: reads each 16-byte word of up to 4 device regions (no output). Measurement tool: with the weights
// of a node in the L2 cache, the node time is its compute and launch floor (bench --node-floor). As a graph branch
// in front of the decode kernels it made decode slower (task Y5), so the runner does not use it.
// `sink` is a device int that no other kernel uses.
struct L2Region {
    const void* ptr = nullptr;
    size_t bytes = 0;
};
void launch_l2_prefetch(const L2Region* regions, int n_regions, uint32_t* sink, cudaStream_t stream);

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
    cudaStream_t stream,
    const HcInjectFork* inj_fork = nullptr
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
    cudaStream_t stream,
    const HcInjectFork* inj_fork = nullptr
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
// Fused M=1..9 GDN in_proj_a + in_proj_b GEMV (reads weights ONCE for all M rows, bit-identical M=1..9, zero cuBLAS!).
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

// Exact Chunkwise Parallel WY-Form GDN (BT=64, Ada FP16->FP32 Tensor Cores):
// When T >= 256 and scratch_small_64kb != nullptr, batches NC=4 chunks (batchCount=128) in 16 MiB scratch!
void launch_gdn_recurrence_chunk64_wy(
    cublasHandle_t cublas,
    const half* conv_qkv,      // [T, 8192]
    const half* in_a,          // [T, 32]
    const half* in_b,          // [T, 32]
    const uint16_t* A_log_bf16,// [32]
    const uint16_t* dt_bias_bf16, // [32]
    float* ssm_state_io,       // [32, 128, 128] FP32
    half* y_out,               // [T, 4096] FP16
    void* scratch_workspace,   // >= 8 MiB (or >= 16 MiB when scratch_small_64kb != nullptr)
    int T,
    cudaStream_t stream,
    void* scratch_small_64kb = nullptr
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

// Lean KV-only write for MTP KV cache refresh (skips dead 12.58 MB q_proj, q_norm, and iq_norm!).
void launch_qsa_kv_only_write_k4v4(
    const half* k_proj_in,
    const half* v_proj_in,
    const half* idx_qk_in,
    const uint16_t* k_norm_bf16,
    const uint16_t* ik_norm_bf16,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    uint16_t* pk_pool_layer,
    half* raw_k_tail_io,
    const int32_t* block_table,
    int T,
    int pos_offset,
    float rope_theta,
    float eps,
    cudaStream_t stream,
    int mod_cap = 0
);

// Score BF16 pooled indexer keys for query token t and select top-K blocks (block_topk <= 512).
// score_kernel: kIndexerScoreAuto = Tensor Core kernel for T >= 16, scalar kernel below; the two other values name
// the kernel (the reference switch still gives the scalar kernel). A row has the same score bits in each batch of
// one kernel; the two kernels differ in the last bits.
enum IndexerScoreKernel : int { kIndexerScoreAuto = 0, kIndexerScoreTc = 1, kIndexerScoreScalar = 2 };
void launch_qsa_indexer_topk(
    const half* idx_q,           // [T, 4, 128]
    const uint16_t* pk_pool_layer, // [num_pages, 4, 128] BF16
    const int32_t* block_table,
    float* scores_scratch,       // [T, max_blocks]
    int32_t* sel_blocks_out,     // [T, block_topk]
    int T,
    int pos_offset,
    int block_topk,
    cudaStream_t stream,
    int score_kernel = kIndexerScoreAuto
);

// Top-K block selection only (no scoring): row t of `scores` has `max_blocks` values, of which the first
// (pos_offset + t + 1) / 4 are valid. Output row t: `block_topk` block indices in ascending order, -1 for no block.
void launch_qsa_select_topk_only(
    const float* scores,
    int32_t* sel_blocks_out,
    int T,
    int pos_offset,
    int max_blocks,
    int block_topk,
    cudaStream_t stream,
    int variant = 0   // 0 = production (radix histogram), 1 = reference (binary search)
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
    cudaStream_t stream,
    half* spec_idx_k_out = nullptr
);

void launch_qsa_attn_k4v4_paged_batch_devpos(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_table,
    const int32_t* sel_blocks,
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

struct MoeWorkTile {
    int32_t eid;
    int32_t row_start;
    int32_t row_cnt;
};

// GPU-driven Bucketed Tensor-Core (mma.sync.m16n8k16) Top-8 MoE for prefill (T up to 512, 0 host syncs!):
// Fuses on-the-fly Pre-WHT128 (Gate/Up) & Epilogue Post-WHT128+ScatterAdd (Down):
//   scratch_meta: >= 64 KiB (holds num_tiles[1] + MoeWorkTile[512] + sorted_tok/w/eid[4096])
//   scratch_act : >= 16 MiB (holds yh_g[4M] + yh_u[4M] + xh_d[4M] + out_f32[4M])
void launch_moe_top8_prefill_mma(
    const MoeWeights& moe,
    const half* x_in,            // [T, 2048]
    const int32_t* top8_ids,     // [T, 8]
    const float* top8_weights,   // [T, 8]
    half* out_f16,               // [T, 2048]
    void* scratch_meta,          // >= 192 KiB (T <= 1024) or >= 272 KiB (T <= 2048)
    void* scratch_act,           // >= 24 MiB (T <= 1024) or >= 32 MiB (T <= 2048)
    int T,
    cudaStream_t stream
);

// Column groups (of 128 output columns) for each block of the prefill gate/up kernel: 1, 2 or 4 (default 4). The
// output bits are the same for all values. Any other value gives back the choice to QWEN4_MOE_GU_NG / the default.
void set_moe_gate_up_groups(int ng);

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
    cudaStream_t stream,
    int phase = 0                // 0: all 5 kernels; 1: the 4 kernels that do not touch moe_out_io; 2: the add into moe_out_io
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

// Fused deterministic M=1..9 PLE key_proj [8192, 2048] + value_proj [2048, 2048] GEMV (bit-identical M=1..9!).
void launch_ple_kv_proj_m_fast(
    const half* ple_emb,       // [M, 2048]
    const half* key_w,         // [8192, 2048]
    const half* val_w,         // [2048, 2048]
    half* keys_out,            // [M, 8192]
    half* vals_out,            // [M, 2048]
    int M,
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

// Wave D8: Zero-Extra-VRAM Lossless Dynamic 1-Fork / 2-Fork Speculative Tree Verify (T <= 13)!
struct SpecTreeMeta {
    int8_t   parent[13];          // parent[0] = -1, parent[t] in 0..t-1
    int8_t   depth[13];           // depth[0] = 0, depth[t] = depth[parent[t]] + 1
    uint16_t anc_mask[13];        // bit j set iff node j is ancestor of t (including j == t)
    int8_t   gdn_anc[13][3];      // [3-ago, 2-ago, 1-ago]: >=0 -> in_qkv row, <0 -> state_io[3 + val]
    int8_t   ple_anc[13][3];      // [9-ago, 6-ago, 3-ago]: >=0 -> normed_conv row, <0 -> conv_state[9 + val]
    int8_t   fork_save_at[2];     // save GDN SSM state into s_fork[s] after t == fork_save_at[s] (-1 if unused)
    int8_t   fork_load_at[2];     // restore GDN SSM state before t == fork_load_at[f] (-1 if unused)
    int8_t   fork_load_slot[2];   // save slot (0 or 1) restored at fork_load_at[f]
    int8_t   pad[2];
};

// Wave D8: Parallel Batched M=3 MTP Phase-2 Beam Metadata (32 bytes, static CUDA-Graph compatible!)
struct MtpBeamMeta {
    int32_t prefix_len[3];        // MTP KV prefix length before step 0 for beams 0, 1, 2
    int32_t base_write_pos;       // step s writes beam b to (base_write_pos + s*3 + b) % mod_cap
    int32_t pad[4];
};

struct QsaCompactLayerEntry {
    uint8_t* k_pool_layer;
    uint8_t* v_pool_layer;
};

void launch_gdn_conv1d_silu_verify_tree_f16(
    const half* in_qkv,
    const uint16_t* conv_w_bf16,
    half* conv_state_io,
    half* out_qkv,
    const SpecTreeMeta* d_meta,
    int T,
    int channels,
    cudaStream_t stream
);

void launch_gdn_recurrence_verify_tree_f32(
    const half* conv_qkv,
    const half* in_a,
    const half* in_b,
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    float* ssm_state_io,
    half* y_out,
    const SpecTreeMeta* d_meta,
    int T,
    cudaStream_t stream
);

void launch_ple_dilated_conv_verify_tree_f32(
    float* streams_f32_io,
    half* conv_state_io,
    const half* gated_val,
    const half* normed_conv,
    const uint16_t* conv_w_f16,
    const SpecTreeMeta* d_meta,
    int T,
    cudaStream_t stream
);

void launch_qsa_prep_and_write_k4v4_batch_tree(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16, const uint16_t* ik_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer, uint16_t* pk_pool_layer, half* raw_k_tail_io,
    const int32_t* block_table, int T, const int32_t* d_pos_offset, const SpecTreeMeta* d_meta,
    float rope_theta, float eps, cudaStream_t stream,
    half* spec_idx_k_out = nullptr
);

void launch_qsa_attn_k4v4_paged_batch_tree(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, const int32_t* sel_blocks,
    half* out_f16, int T, const int32_t* d_pos_offset, const SpecTreeMeta* d_meta,
    int block_topk, cudaStream_t stream
);

// Wave D8/D9: Batched M=2/3 Parallel-Beam MTP QSA Prep/Write & Causal Ring Attention (skips dead idx_qk!)
void launch_qsa_prep_and_write_k4v4_mtp_beam(
    const half* q_proj_in, const half* k_proj_in, const half* v_proj_in, const half* idx_qk_in,
    const uint16_t* q_norm_bf16, const uint16_t* k_norm_bf16,
    const uint16_t* iq_norm_bf16,
    half* q_out, half* gate_out, half* idx_q_out,
    uint8_t* k_pool_layer, uint8_t* v_pool_layer,
    const int32_t* block_table, const MtpBeamMeta* d_beam, int step_idx, int mod_cap,
    float rope_theta, float eps, cudaStream_t stream, int num_beams = 3
);

void launch_qsa_attn_k4v4_paged_mtp_beam(
    const half* q_in, const half* gate_in, const uint8_t* k_pool_layer, const uint8_t* v_pool_layer,
    const int32_t* block_table, half* out_f16, const MtpBeamMeta* d_beam, int step_idx, int mod_cap,
    cudaStream_t stream, int num_beams = 3
);

// Wave D8: Batched M-row active-vocab-block masked argmax (for parallel M=3 MTP drafting!)
void launch_argmax_f16_masked_batch(
    const half* logits,                    // [M, vocab_size]
    int32_t* out_ids,                      // [M]
    int M,
    int vocab_size,
    const uint64_t* d_active_blocks_mask,
    cudaStream_t stream
);

void launch_gdn_commit_all30_tree_f32(
    const GdnCommitLayerEntry* entries_dev,
    const int8_t* d_win_nodes,
    int num_gdn_layers,
    int n_acc,
    cudaStream_t stream
);

void launch_ple_dilated_conv_commit_tree_f32(
    half* conv_state_io,
    const half* spec_normed_conv,
    const int8_t* d_win_nodes,
    int n_acc,
    cudaStream_t stream
);

void launch_qsa_kv_compact_tree(
    const QsaCompactLayerEntry* entries_dev,
    const int32_t* block_table,
    const int8_t* d_win_nodes,
    int num_qsa_layers,
    int base_pos,
    int n_acc,
    cudaStream_t stream
);

// Active-vocab-block masked M=1 Top-2 argmax + margin (0.000 ms extra cost over Top-1!)
void launch_argmax_f16_masked_top2(
    const half* logits,                    // [1, vocab_size]
    int32_t* out_top1_id,                  // [1]
    int32_t* out_top2_id,                  // [1]
    float* out_margin,                     // [1] (top1_val - top2_val)
    int vocab_size,
    const uint64_t* d_active_blocks_mask,
    cudaStream_t stream
);

// Active-vocab-chunk masked M=1 argmax for 3.6x faster MTP draft (100% lossless; Trunk verify stays unmasked!).
void launch_argmax_f16_masked(
    const half* logits,                    // [1, vocab_size]
    int32_t* out_ids,                      // [1]
    int vocab_size,
    const uint64_t* d_active_chunks_mask,  // 64-bit mask of 4K-row chunks
    cudaStream_t stream
);

// =============================================================================
// Wave S1: 4-Way Multi-Slot Concurrent Fused Decode & Lossless MTP Verify (W <= 4, M = W*T <= 16)
// =============================================================================
struct MultiSlotBatchMeta {
    int32_t num_streams;           // W in {1, 2, 3, 4}
    int32_t t_per_stream;          // 1 (plain W-way) or 4 (1 + K=3 fused spec verify)
    int32_t slot_id[4];            // physical slot id in [0, max_slots)
    int32_t seq_pos[4];            // trunk seq_pos for stream w
    int32_t mtp_pos[4];            // MTP ring seq_pos for stream w
    int32_t n_acc[4];              // accepted draft count (0..t_per_stream-1) for commit
    int32_t block_table_stride;    // stride (in int32_t) between per-slot block tables
    int32_t mtp_ring_stride;       // isolated MTP ring tokens per slot (1024 -> 4 x 1024 = 4096)
};

struct GdnLayerWeightEntry {
    const uint16_t* A_log_bf16;
    const uint16_t* dt_bias_bf16;
};

void launch_ple_dilated_conv_multi_w_f32(
    float* streams_f32_io,          // [W * T_w, 8192]
    half* ple_conv_pool_io,         // [max_slots, 9, 8192]
    const half* gated_val,          // [W * T_w, 8192]
    const half* normed_conv,        // [W * T_w, 8192]
    const uint16_t* conv_w_f16,
    const MultiSlotBatchMeta* d_meta,
    int W,
    cudaStream_t stream
);

void launch_ple_dilated_conv_commit_multi_w_f32(
    half* ple_conv_pool_io,         // [max_slots, 9, 8192]
    const half* spec_normed_conv,   // [W * T_w, 8192]
    const MultiSlotBatchMeta* d_meta,
    int W,
    cudaStream_t stream
);

void launch_gdn_conv_and_ssm_multi_w_f32(
    const half* in_qkv,             // [W * T_w, 8192]
    const uint16_t* conv_w_bf16,
    const half* in_a,               // [W * T_w, 32]
    const half* in_b,               // [W * T_w, 32]
    const uint16_t* A_log_bf16,
    const uint16_t* dt_bias_bf16,
    half* gdn_conv_pool_io,         // [max_slots, num_gdn_layers, 8192, 3]
    float* gdn_ssm_pool_io,         // [max_slots, num_gdn_layers, 32, 128, 128]
    half* conv_qkv_out,             // [W * T_w, 8192]
    half* y_out,                    // [W * T_w, 4096]
    int gdn_layer_idx,
    const MultiSlotBatchMeta* d_meta,
    int W,
    cudaStream_t stream,
    int num_gdn_layers = 30         // GDN layers of the model = layers of one slot in the two pools
);

void launch_gdn_commit_all30_multi_w_f32(
    const GdnLayerWeightEntry* layer_weights_dev, // [30]
    half* gdn_conv_pool_io,                       // [max_slots, 30, 8192, 3]
    float* gdn_ssm_pool_io,                       // [max_slots, 30, 32, 128, 128]
    const half* spec_qkv_all,                     // [30, kMaxSpecT, 8192]
    const half* spec_conv_all,                    // [30, kMaxSpecT, 8192]
    const half* spec_a_all,                       // [30, kMaxSpecT, 32]
    const half* spec_b_all,                       // [30, kMaxSpecT, 32]
    int spec_row_stride,                          // kMaxSpecT (16)
    const MultiSlotBatchMeta* d_meta,
    int num_gdn_layers,
    int W,
    cudaStream_t stream
);

struct QsaIdxCommitLayerEntry {
    const uint16_t* ik_norm_bf16;
    uint16_t* pk_pool_layer;
};

void launch_qsa_prep_and_write_k4v4_multi_w(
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
    half* qsa_tail_pool_io,
    half* spec_idx_k_out,
    int qsa_layer_idx,
    int num_qsa_layers,
    const int32_t* block_tables_all,
    const MultiSlotBatchMeta* d_meta,
    int W,
    int T_w,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_pool_index_keys_commit_all10_multi_w(
    const QsaIdxCommitLayerEntry* qsa_entries_dev,
    half* qsa_tail_pool_io,
    const half* spec_idx_k_all,
    int spec_row_stride,
    const int32_t* block_tables_all,
    const MultiSlotBatchMeta* d_meta,
    int num_trunk_qsa_layers,
    int num_qsa_layers,
    int W,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_attn_k4v4_paged_multi_w(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* block_tables_all,
    const int32_t* sel_blocks,
    half* out_f16,
    const MultiSlotBatchMeta* d_meta,
    int W,
    int T_w,
    int block_topk,
    cudaStream_t stream
);

void launch_qsa_prep_and_write_k4v4_mtp_multi_w(
    const half* q_proj_in,
    const half* k_proj_in,
    const half* v_proj_in,
    const uint16_t* q_norm_bf16,
    const uint16_t* k_norm_bf16,
    half* q_out,
    half* gate_out,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    const int32_t* mtp_block_table,
    const MultiSlotBatchMeta* d_meta,
    int W,
    int step_idx,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_attn_k4v4_paged_mtp_multi_w(
    const half* q_in,
    const half* gate_in,
    const uint8_t* k_pool_layer,
    const uint8_t* v_pool_layer,
    const int32_t* mtp_block_table,
    half* out_f16,
    const MultiSlotBatchMeta* d_meta,
    int W,
    int step_idx,
    cudaStream_t stream
);

void launch_qsa_kv_only_write_k4v4_mtp_multi_w(
    const half* k_proj_in,          // [W * T_w, 512]
    const half* v_proj_in,          // [W * T_w, 512]
    const uint16_t* k_norm_bf16,
    uint8_t* k_pool_layer,
    uint8_t* v_pool_layer,
    const int32_t* mtp_block_table,
    const MultiSlotBatchMeta* d_meta,
    int W,
    int T_w,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

// =============================================================================
// Wave S4: Graph-Safe Deterministic >2K Sparse QSA Indexer + Single-Stream QSA Commit
// =============================================================================
void launch_qsa_indexer_topk_devpos(
    const half* idx_q,
    const uint16_t* pk_pool_layer,
    const int32_t* block_table,
    float* scores_scratch,          // [T, score_stride]
    int32_t* sel_blocks_out,        // [T, block_topk]
    int T,
    const int32_t* d_pos,
    int score_stride,
    int block_topk,
    cudaStream_t stream
);

void launch_qsa_indexer_topk_tree_devpos(
    const half* idx_q,
    const half* idx_qk_in,
    const uint16_t* ik_norm_bf16,
    const half* raw_k_tail_io,
    const uint16_t* pk_pool_layer,
    const int32_t* block_table,
    float* scores_scratch,          // [T, score_stride]
    int32_t* sel_blocks_out,        // [T, block_topk]
    int T,
    const int32_t* d_pos,
    const SpecTreeMeta* d_meta,
    int score_stride,
    int block_topk,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

void launch_qsa_indexer_topk_multi_w(
    const half* idx_q,              // [W * T_w, 4, 128]
    const uint16_t* pk_pool_layer,
    const int32_t* block_tables_all,
    float* scores_scratch,          // [W * T_w, score_stride]
    int32_t* sel_blocks_out,        // [W * T_w, block_topk]
    const MultiSlotBatchMeta* d_meta,
    int W,
    int T_w,
    int score_stride,
    int block_topk,
    cudaStream_t stream
);

void launch_qsa_pool_index_keys_commit_all10_tree(
    const QsaIdxCommitLayerEntry* qsa_entries_dev,
    half* active_slot_qsa_tail_io,  // [num_qsa_layers, 4, 128] for active slot
    const half* spec_idx_k_all,     // [num_trunk_qsa, spec_row_stride, 128]
    int spec_row_stride,
    const int32_t* block_table,
    const int8_t* d_win_nodes,      // nullptr => linear rows 1..n_acc
    int num_trunk_qsa_layers,
    int base_pos,
    int n_acc,
    float rope_theta,
    float eps,
    cudaStream_t stream
);

// =============================================================================
// Wave S4: Exact Lossless GPU Speculative Rejection Sampling (temperature > 0)
// =============================================================================
struct GpuSamplingParams {
    float temperature;
    float top_p;
    int32_t top_k;
    float min_p;
    float repetition_penalty;
    float presence_penalty;
    float frequency_penalty;
    uint64_t seed;
};

struct MultiSlotSampleMeta {
    int32_t num_streams;
    int32_t k_draft;                // K drafts per stream (T_w = K + 1)
    int32_t vocab_size;
    int32_t pen_stride;             // stride in int32_t per stream in penalty tables
    GpuSamplingParams sp[4];
    uint64_t step_salt[4];          // base salt per stream for this round
    int32_t draft_is_delta[4];      // 1 = Suffix deterministic delta q(x_d)=1, 0 = MTP stochastic q
    int32_t pen_count[4];           // active penalty entry count per stream
};

// Compute exact draft distribution q_k (into draft_probs_out[w, V]) and sample draft token into
// out_draft_tokens[w] on GPU with zero CPU sync between draft steps.
void launch_mtp_sample_draft_step_multi_w(
    const half* logits_f16,         // [W, vocab_size]
    const uint64_t* active_blocks_mask,
    float* draft_probs_out,         // [W, vocab_size] FP32
    int32_t* out_draft_tokens,      // [W]
    const MultiSlotSampleMeta* d_smeta,
    const int32_t* pen_ids,         // [4, pen_stride] or nullptr
    const int32_t* pen_counts,      // [4, pen_stride] or nullptr
    int W,
    int step_k,
    cudaStream_t stream
);

// Exact lossless speculative rejection sampling across W streams on GPU:
//   - Accepts draft x_d with prob min(1, p(x_d)/q(x_d)), else draws from norm(max(0, p - q)).
//   - If all K drafts accepted, draws bonus token from p_K.
//   - Supports greedy streams (temp<=0 && no penalties), Suffix delta q, and per-token penalties.
void launch_spec_verify_reject_multi_w(
    const half* verify_logits_f16,  // [W * (K + 1), vocab_size]
    const float* draft_probs_all,   // [K, W, vocab_size] FP32
    const int32_t* batch_tokens,    // [W * (K + 1)]
    float* target_probs_scratch,    // [W, vocab_size] FP32
    int32_t* pen_ids_io,            // [4, pen_stride] mutable for accepted-token penalty updates
    int32_t* pen_counts_io,         // [4, pen_stride]
    int32_t* out_emitted,           // [W * (K + 1)]
    int32_t* out_n_acc,             // [W]
    const MultiSlotSampleMeta* d_smeta,
    int W,
    cudaStream_t stream
);

// Standalone GPU probability computation wrapper for exact GPU-vs-CPU parity unit tests.
void launch_compute_sampling_probs_f16(
    const half* logits_f16,
    float* probs_out,
    int vocab_size,
    const GpuSamplingParams& sp,
    const int32_t* pen_ids,
    const int32_t* pen_counts,
    int n_pen,
    cudaStream_t stream
);

// Standalone GPU Monte Carlo rejection-sampling test harness (runs N trials using exact device logic).
void launch_test_spec_rejection_mc(
    const float* d_target_probs,    // [V]
    const float* d_draft_probs,     // [V] or nullptr for deterministic delta
    int32_t fixed_draft_tok,        // used only when d_draft_probs == nullptr
    int V,
    int num_trials,
    uint64_t seed,
    int32_t* d_out_hist,            // [V] (zero-initialized by caller)
    int32_t* d_out_accepts,         // [1] (zero-initialized by caller)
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
