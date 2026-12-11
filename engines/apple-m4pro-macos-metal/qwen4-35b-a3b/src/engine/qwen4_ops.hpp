#pragma once

#include "core/qwen4_config.hpp"
#include "format/mlx_safetensors_loader.hpp"

#include <cstdint>
#include <string>

namespace qwen4 {

// All ops enqueue asynchronously into the default MetalStreamContext using
// MTLDispatchTypeConcurrent + exact [lo, hi) RAW/WAR/WAW memory barrier tracking.

void op_embed_gather(bf16_t* out, const int32_t* d_token_ids, const QuantLinear& emb,
                     int M, int tile_count, int id_offset = 0);

void op_linear(bf16_t* out_bf16, float* out_f32, const bf16_t* x, const QuantLinear& w,
               int M, bool write_f32 = false);

void op_linear_chunks_f32(float* out_f32, const bf16_t* x, const QuantLinear& w,
                          int M, const int32_t* chunk_ids, int num_chunks);

void op_argmax(int32_t* d_out_ids, float* d_part_val, int32_t* d_part_idx,
               const float* d_logits, int M, int vocab_size);

void op_argmax_indexed(int32_t* d_out_ids, int out_offset, float* d_part_val, int32_t* d_part_idx,
                       const float* d_logits, int M, int vocab_size,
                       const int32_t* chunk_ids = nullptr, int num_chunks = 0);

void op_top2_indexed(int32_t* d_out_ids, int out_offset, float* d_part_val, int32_t* d_part_idx,
                     const float* d_logits, int M, int vocab_size,
                     const int32_t* chunk_ids = nullptr, int num_chunks = 0);

void op_top2_margin_indexed(int32_t* d_out_top1, int32_t* d_out_top2, float* d_out_margin,
                            int out_offset, float* d_part_val, int32_t* d_part_idx,
                            const float* d_logits, int M, int vocab_size,
                            const int32_t* chunk_ids = nullptr, int num_chunks = 0);

void op_split4_rows(bf16_t* o0, bf16_t* o1, bf16_t* o2, bf16_t* o3,
                    const bf16_t* src, int M, int n0, int n1, int n2, int n3);

// Hyper-Connections
void op_hc_write_and_norm(bf16_t* hyper_io, bf16_t* normed_out,
                          const bf16_t* branch, const float* inj_w,
                          const float* norm_scale, int M, int hc_count, int hidden_size,
                          bool has_write, float eps);

void op_hc_write_only(bf16_t* hyper_io, const bf16_t* branch, const float* inj_w,
                      int M, int hc_count, int hidden_size);

void op_hc_silu_inject(bf16_t* mix_io, float* inj_w_out, const bf16_t* raw_inj,
                       int M, int hc_lowrank, int hc_count, bool has_inject);

void op_hc_silu_inject_fused(bf16_t* mix_out, float* inj_w_out, const bf16_t* fused_in,
                             int M, int hc_lowrank, int hc_count);

void op_hc_mix_streams(bf16_t* mixed_out, const bf16_t* normed, const bf16_t* mix_up,
                       int M, int hc_count, int hidden_size);

// PLE (Per-Layer Embedding / Engram)
void op_ple_gate_norm(bf16_t* gated_val_out, bf16_t* normed_conv_out,
                      const bf16_t* raw_keys, const bf16_t* values, const bf16_t* hidden_states,
                      const float* norm_key_sc, const float* norm_query_sc, const float* norm_conv_sc,
                      int M, int hc_count, int hidden_size, float eps);

void op_ple_dilated_conv_add(bf16_t* hidden_io, bf16_t* conv_state_io,
                             const bf16_t* gated_val, const bf16_t* normed_conv,
                             const bf16_t* conv_w, int T, int C, int K, int dilation);

void op_ple_dilated_conv_add_verify_k(bf16_t* hidden_io, bf16_t* conv_state_io,
                                      const bf16_t* gated_val, const bf16_t* normed_conv,
                                      const bf16_t* conv_w, int T, int C, int K, int dilation);

void op_ple_dilated_conv_add_tree(bf16_t* hidden_io, bf16_t* conv_state_io,
                                  const bf16_t* gated_val, const bf16_t* normed_conv,
                                  const bf16_t* conv_w, int T, const int* parent,
                                  int C, int K, int dilation);

// General RMSNorm & MTP input fusion
void op_rmsnorm(bf16_t* out, const bf16_t* in, const float* scale, int M, int D, float eps);
void op_mtp_fuse_add(bf16_t* out, const bf16_t* proj_emb, const bf16_t* proj_hid,
                     int M, int hc_count, int hidden_size);

// Gated DeltaNet (GDN)
void op_gdn_conv_silu(bf16_t* conv_out, bf16_t* conv_state_io,
                      const bf16_t* mixed_qkv, const bf16_t* conv_w,
                      int T, int C, int K, int in_stride = 0);

void op_gdn_conv_silu_verify_k(bf16_t* conv_out, bf16_t* conv_state_io,
                               const bf16_t* mixed_qkv, const bf16_t* conv_w,
                               int T, int C, int K);

void op_gdn_conv_silu_tree(bf16_t* conv_out, bf16_t* conv_state_io,
                           const bf16_t* mixed_qkv, const bf16_t* conv_w,
                           int T, const int* parent, int C, int K);

void op_gdn_qk_norm_gates(bf16_t* conv_io, float* g_out, float* beta_out,
                          const bf16_t* a_in, const bf16_t* b_in,
                          const float* A_log, const float* dt_bias,
                          int M, int Hk, int Dk, int Hv, int Dv, int ab_stride = 0);

void op_gdn_recurrence(bf16_t* y_out, float* state_io,
                       const bf16_t* conv_out, const float* g_in, const float* beta_in,
                       int T, int Hk, int Dk, int Hv, int Dv);

void op_gdn_recurrence_verify_k(bf16_t* y_out, float* state_io,
                                const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                int T, int Hk, int Dk, int Hv, int Dv);

void op_gdn_recurrence_tree(bf16_t* y_out, float* state_io,
                            const bf16_t* conv_out, const float* g_in, const float* beta_in,
                            int T, const int* parent, int Hk, int Dk, int Hv, int Dv);

void op_gdn_gated_rmsnorm(bf16_t* y_io, const bf16_t* z_in, const float* norm_w,
                          int M, int Hv, int Dv, bool use_sigmoid, float eps, int z_stride = 0);

// Qwen Sparse Attention (QSA) + Indexer
void op_qsa_qkv_prep(bf16_t* q_out, bf16_t* gate_out,
                     bf16_t* k_cache, bf16_t* v_cache,
                     bf16_t* idx_q_out, bf16_t* idx_k_cache,
                     const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                     const bf16_t* idx_qk_in,
                     const float* q_norm_sc, const float* k_norm_sc, const float* iq_norm_sc,
                     int T, int pos_offset, int n_q_heads, int n_kv_heads, int head_dim,
                     int rotary_dim, int idx_q_heads, int idx_head_dim,
                     float rope_theta, float eps, int src_stride = 0, int rope_pos_offset = -1);

void op_qsa_pool_index_keys(bf16_t* pooled_k_cache, const bf16_t* raw_k_cache,
                            const float* ik_norm_sc, int start_block, int num_blocks,
                            int compress_ratio, int idx_head_dim, float rope_theta, float eps);

void op_qsa_indexer_select(int32_t* sel_blocks_out, float* scores_scratch,
                           const bf16_t* idx_q, const bf16_t* pooled_k_cache,
                           int T, int pos_offset, int max_blocks,
                           int idx_q_heads, int idx_head_dim,
                           int compress_ratio, int block_topk);

void op_qsa_decode_attn(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                        const bf16_t* k_cache, const bf16_t* v_cache,
                        const int32_t* sel_blocks, int kv_len,
                        int n_q_heads, int n_kv_heads, int head_dim,
                        int compress_ratio, int block_topk, int skip_pos = -1);

void op_qsa_prefill_attn(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                         const bf16_t* k_cache, const bf16_t* v_cache,
                         const int32_t* sel_blocks, int T, int pos_offset,
                         int n_q_heads, int n_kv_heads, int head_dim,
                         int compress_ratio, int block_topk, bool has_sparse);

// Paged BF16 KV Pool + Pooled Indexer Ops (500K+ tokens!)
void op_qsa_qkv_prep_paged(bf16_t* q_out, bf16_t* gate_out,
                           bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                           bf16_t* idx_q_out, bf16_t* idx_k_chunk,
                           const bf16_t* idx_tail, const int32_t* block_table, int num_bt_pages,
                           const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                           const bf16_t* idx_qk_in,
                           const float* q_norm_sc, const float* k_norm_sc, const float* iq_norm_sc,
                           int T, int pos_offset, int n_q_heads, int n_kv_heads, int head_dim,
                           int rotary_dim, int idx_q_heads, int idx_head_dim,
                           float rope_theta, float eps, bool kv_is_q8 = false, int src_stride = 0);

void op_qsa_pool_index_keys_paged(bf16_t* pk_pool, size_t pk_pool_bytes,
                                  bf16_t* idx_tail_out, const bf16_t* idx_k_chunk,
                                  const int32_t* block_table, int num_bt_pages,
                                  const float* ik_norm_sc,
                                  int pos_offset, int T,
                                  int compress_ratio, int idx_head_dim,
                                  float rope_theta, float eps);

void op_qsa_indexer_select_paged(int32_t* sel_blocks_out, float* scores_scratch,
                                 const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                 const int32_t* block_table, int num_bt_pages,
                                 int T, int pos_offset, int max_blocks,
                                 int idx_q_heads, int idx_head_dim,
                                 int compress_ratio, int block_topk);

void op_qsa_decode_attn_paged(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                              const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                              const int32_t* block_table, int num_bt_pages,
                              const int32_t* sel_blocks, int kv_len,
                              int n_q_heads, int n_kv_heads, int head_dim,
                              int compress_ratio, int block_topk, bool kv_is_q8 = false);

void op_qsa_prefill_attn_paged(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                               const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                               const int32_t* block_table, int num_bt_pages,
                               const int32_t* sel_blocks, int T, int pos_offset,
                               int n_q_heads, int n_kv_heads, int head_dim,
                               int compress_ratio, int block_topk, bool has_sparse, bool kv_is_q8 = false);

// Single-Dispatch Multi-Stream (W = 1..8) Decode Ops!
void op_ple_dilated_conv_add_multi(bf16_t* hidden_io, bf16_t* const* conv_states, int W,
                                   const bf16_t* gated_val, const bf16_t* normed_conv,
                                   const bf16_t* conv_w, int C, int K, int dilation);

void op_gdn_conv_silu_multi(bf16_t* conv_out, bf16_t* const* conv_states, int W,
                            const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K);

void op_gdn_recurrence_multi(bf16_t* y_out, float* const* ssm_states, int W,
                             const bf16_t* conv_out, const float* g_in, const float* beta_in,
                             int Hk, int Dk, int Hv, int Dv);

// Zero-backup Multi-Stream (W = 1..8) MTP Verify-2 Ops (blocked [2*W]: rows 0..W-1 anchor in-place, W..2W-1 draft read-only!)
void op_ple_dilated_conv_add_multi_verify2(bf16_t* hidden_io, bf16_t* const* conv_states, int W,
                                           const bf16_t* gated_val, const bf16_t* normed_conv,
                                           const bf16_t* conv_w, int C, int K, int dilation);

void op_gdn_conv_silu_multi_verify2(bf16_t* conv_out, bf16_t* const* conv_states, int W,
                                    const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K);

void op_gdn_recurrence_multi_verify2(bf16_t* y_out, float* const* ssm_states, int W,
                                     const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                     int Hk, int Dk, int Hv, int Dv);

// Round 2: Zero-backup Multi-Stream Verify-K Ops (contiguous [W, T_per], W*T_per <= 16)
void op_ple_dilated_conv_add_multi_verify_k(bf16_t* hidden_io, bf16_t* const* conv_states,
                                            int W, int T_per,
                                            const bf16_t* gated_val, const bf16_t* normed_conv,
                                            const bf16_t* conv_w, int C, int K, int dilation);

void op_gdn_conv_silu_multi_verify_k(bf16_t* conv_out, bf16_t* const* conv_states,
                                     int W, int T_per,
                                     const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K);

void op_gdn_recurrence_multi_verify_k(bf16_t* y_out, float* const* ssm_states,
                                      int W, int T_per,
                                      const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                      int Hk, int Dk, int Hv, int Dv);

// Round 2: Zero-Loss Speculative Tree Paged QSA Ops (T = 1..8 nodes)
void op_qsa_qkv_prep_paged_tree(bf16_t* q_out, bf16_t* gate_out,
                                bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                                bf16_t* idx_q_out, bf16_t* idx_k_tree,
                                const int32_t* block_table, int num_bt_pages,
                                const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                                const bf16_t* idx_qk_in,
                                const float* q_norm_sc, const float* k_norm_sc, const float* iq_norm_sc,
                                int T, int pos0, const int* depth,
                                int n_q_heads, int n_kv_heads, int head_dim,
                                int rotary_dim, int idx_q_heads, int idx_head_dim,
                                float rope_theta, float eps, bool kv_is_q8 = false);

void op_qsa_indexer_select_paged_tree(int32_t* sel_multi_out, float* scores_scratch, int score_stride,
                                      bf16_t* pk_new_scratch,
                                      const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                      const bf16_t* idx_tail, const bf16_t* idx_k_tree,
                                      const float* ik_norm_sc,
                                      const int32_t* block_table, int num_bt_pages,
                                      int T, int pos0, const int* depth, const int (*tree_anc_slots)[4],
                                      int idx_q_heads, int idx_head_dim,
                                      int compress_ratio, int block_topk,
                                      float rope_theta, float eps);

void op_qsa_decode_attn_paged_tree(bf16_t* out, float* part_o_scratch, float* part_ml_scratch,
                                   const bf16_t* q_in, const bf16_t* gate_in,
                                   const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                                   const int32_t* block_table, int num_bt_pages,
                                   const int32_t* sel_multi,
                                   int T, int pos0, const int* depth, const int (*tree_anc_slots)[4],
                                   int n_q_heads, int n_kv_heads, int head_dim,
                                   int compress_ratio, int block_topk, bool kv_is_q8 = false);

void op_qsa_compact_paged_kv(bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                             const int32_t* block_table, int num_bt_pages,
                             int pos0, int n_kv_heads, int head_dim,
                             int accepted, const int* path, bool kv_is_q8 = false);

void op_qsa_qkv_prep_paged_multi(bf16_t* q_out, bf16_t* gate_out,
                                 bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                                 bf16_t* pk_pool, size_t pk_pool_bytes,
                                 bf16_t* idx_q_out,
                                 const int32_t* bt_multi, int bt_stride,
                                 const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                                 const bf16_t* idx_qk_in,
                                 const float* q_norm_sc, const float* k_norm_sc,
                                 const float* iq_norm_sc, const float* ik_norm_sc,
                                 bf16_t* const* idx_tails, const int* pos_arr, int W,
                                 int n_q_heads, int n_kv_heads, int head_dim,
                                 int rotary_dim, int idx_q_heads, int idx_head_dim,
                                 float rope_theta, float eps, bool kv_is_q8 = false);

void op_qsa_indexer_select_paged_multi(int32_t* sel_multi_out, float* scores_scratch, int score_stride,
                                       const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                       const int32_t* bt_multi, int bt_stride,
                                       const int* complete_blocks_arr, const int* use_sparse_arr, int W,
                                       int idx_q_heads, int idx_head_dim,
                                       int compress_ratio, int block_topk);

void op_qsa_decode_attn_paged_multi(bf16_t* out, float* part_o_scratch, float* part_ml_scratch,
                                    const bf16_t* q_in, const bf16_t* gate_in,
                                    const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                                    const int32_t* bt_multi, int bt_stride,
                                    const int32_t* sel_multi,
                                    const int* kv_len_arr, const int* use_sparse_arr, int W,
                                    int n_q_heads, int n_kv_heads, int head_dim,
                                    int compress_ratio, int block_topk, bool kv_is_q8 = false);

// MoE + Shared Expert
void op_moe_router_topk(int32_t* topk_ids, float* topk_w, const float* router_logits,
                        int M, int num_experts, int top_k, bool norm_topk);

void op_moe_gate_up_swiglu(bf16_t* inter_out, const bf16_t* x, const int32_t* topk_ids,
                           const QuantLinear& switch_gate, const QuantLinear& switch_up,
                           int M, int top_k);

void op_moe_down_combine(bf16_t* out, const bf16_t* inter_in,
                         const int32_t* topk_ids, const float* topk_w,
                         const QuantLinear& switch_down,
                         const bf16_t* shared_out, const bf16_t* shared_gate,
                         int M, int top_k);

void op_moe_prefill_grouped(bf16_t* out,
                            bf16_t* inter_scratch,
                            bf16_t* down_scratch,
                            int32_t* sorted_pairs,
                            int32_t* expert_offsets,
                            int32_t* tile_meta,
                            int32_t* tile_count,
                            const bf16_t* x,
                            const int32_t* topk_ids,
                            const float* topk_w,
                            const QuantLinear& switch_gate,
                            const QuantLinear& switch_up,
                            const QuantLinear& switch_down,
                            const bf16_t* shared_out,
                            const bf16_t* shared_gate,
                            int M, int num_experts, int top_k);

void op_swiglu(bf16_t* out, const bf16_t* gate, const bf16_t* up, int count);
void op_swiglu_fused(bf16_t* out, const bf16_t* gate_up, int M, int inter_size);

}  // namespace qwen4
