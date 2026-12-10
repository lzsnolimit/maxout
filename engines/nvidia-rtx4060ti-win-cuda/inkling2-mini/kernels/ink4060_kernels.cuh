#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace ink4060 {

// -----------------------------------------------------------------------------
// Device-side step metadata for zero-recapture WDDM CUDA Graph decode
// -----------------------------------------------------------------------------
struct DecodeStepMeta {
    int32_t pos;      // 0-based position of current token
    int32_t seq_len;  // pos + 1
};

// Pointer array passed by value to Block AttnRes kernel (max 8 completed blocks)
struct AttnResBlocks {
    const __nv_bfloat16* ptr[8];
};

// -----------------------------------------------------------------------------
// Existing Step 3 MoE Decode Kernels (Fused W13+SwiGLU & High-Occupancy W2+Combine)
// -----------------------------------------------------------------------------
void launch_moe_nvfp4_w13_swiglu_decode(
    const __nv_bfloat16* x,
    const int32_t* expert_ids,
    const uint8_t* codes,       // [E, 2*M, K/2]
    const uint8_t* scales,      // [E, 2*M, K/16] E4M3
    const float* amax,          // [E]
    const float* outer_den,     // [1]
    __nv_bfloat16* out,         // [top_k, M]
    int top_k, int M, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nvfp4_w2_combine_decode(
    const __nv_bfloat16* act,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* codes,       // [E, N, K/2]
    const uint8_t* scales,      // [E, N, K/16] E4M3
    const float* amax,          // [E]
    const float* outer_den,     // [1]
    __nv_bfloat16* scratch_w2,  // [top_k, N]
    __nv_bfloat16* out,         // [N]
    int top_k, int N, int K,
    cudaStream_t stream);

void launch_moe_nf3_w13_swiglu_decode(
    const __nv_bfloat16* x,
    const int32_t* expert_ids,
    const uint32_t* lo2,        // [E, 2*M, K/16]
    const uint32_t* hi1,        // [E, 2*M, K/32]
    const uint8_t* scales,      // [E, 2*M, K/32] E4M3
    const float* outer,         // [E]
    __nv_bfloat16* out,         // [top_k, M]
    int top_k, int M, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nf3_w2_combine_decode(
    const __nv_bfloat16* act,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint32_t* lo2,        // [E, N, K/16]
    const uint32_t* hi1,        // [E, N, K/32]
    const uint8_t* scales,      // [E, N, K/32] E4M3
    const float* outer,         // [E]
    __nv_bfloat16* scratch_w2,  // [top_k, N]
    __nv_bfloat16* out,         // [N]
    int top_k, int N, int K,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// Existing Step 3 Dense Q6_G32 & Q8_G32 GEMV (Decode batch=1)
// -----------------------------------------------------------------------------
void launch_gemv_q6_g32(
    const __nv_bfloat16* x,
    const uint8_t* lo4,
    const uint8_t* hi2,
    const __half* scales,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int N, int K,
    cudaStream_t stream);

void launch_gemv_q8_g32(
    const __nv_bfloat16* x,
    const int8_t* codes,
    const __half* scales,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int N, int K,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// Existing Step 3 Dynamic Paged k8v4 KV Write & FlashDecoding Decode
// -----------------------------------------------------------------------------
void launch_kv_write_paged_k8v4(
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    int pos,
    int global_visit_idx,
    int num_global_visits,
    int kv_heads, int head_dim,
    float qk_clip, float eps,
    cudaStream_t stream);

constexpr int kAttnMaxSplits = 16;

void launch_paged_attn_k8v4_decode(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale,
    const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink,
    const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab,
    const int32_t* block_table,
    float* part_o,              // [heads, kAttnMaxSplits, 128]
    float2* part_ml,            // [heads, kAttnMaxSplits]
    __nv_bfloat16* out,
    int seq_len,
    int global_visit_idx,
    int num_global_visits,
    int heads, int kv_heads, int head_dim, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream);

void launch_sconv_decode_step(
    const __nv_bfloat16* x,
    float* state,
    const __nv_bfloat16* w,
    const float* dyn_taps,
    __nv_bfloat16* out,
    int heads, int C,
    cudaStream_t stream);

// =============================================================================
// Phase 4 Kernels: Full 48-Visit Loop Math, SWA-1024, Router, Batched Prefill,
//                  CUDA-Graph-Safe Decode, Softcap & Top-1
// =============================================================================

// RMSNorm: reads either in_bf16 (if non-null) or in_fp32, outputs out_bf16 [rows, C]
void launch_rms_norm_bf16(
    const __nv_bfloat16* in_bf16,
    const float* in_fp32,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* out_bf16,
    int rows, int C, float eps,
    cudaStream_t stream);

// Block Attention Residual (ar): Inkling-2-Mini loop architecture
// query == nullptr -> pass-through partial to out (layer 0 attn)
void launch_attn_res_ar(
    AttnResBlocks blocks,
    int n_blocks,
    const void* partial,        // BF16 if partial_bf16 != 0, else FP32
    int partial_bf16,
    const float* query,         // FP32 [nq, C] or nullptr
    float* out_fp32,            // FP32 [nq, rows, C]
    int nq, int rows, int C, float eps,
    cudaStream_t stream);

// Two-bank cross-pass messages: Inkling-2-Mini loop architecture
// Writes plane-major out_fp32[core_layers][4][rows][C]
void launch_loop_messages(
    const __nv_bfloat16* bank0,
    const __nv_bfloat16* bank1,
    const float* qm,            // [2 * core_layers, C]
    const float* qkv,           // [2 * core_layers, C]
    float* out_fp32,            // [core_layers * 4 * rows * C]
    int rows, int core_layers, int C, float eps,
    cudaStream_t stream);

// Single-layer, single-role on-the-fly cross-pass message (eliminates 432 MiB d_msg_buf_ at chunk=1024!)
void launch_loop_messages_role(
    const __nv_bfloat16* bank0,
    const __nv_bfloat16* bank1,
    const float* query_vec,     // [C] FP32
    float* out_fp32,            // [rows, C] FP32
    int rows, int C, float eps,
    cudaStream_t stream);

// Rank-R loop controller gate (gate_down + gate_up): Inkling-2-Mini loop architecture
// out_fp32 may alias h_fp32 in place.
void launch_loop_gate(
    const float* h_fp32,
    const float* m_fp32,
    const __nv_bfloat16* down_bf16,    // [rank, 2*C]
    const __nv_bfloat16* forget_bf16,  // [C, rank]
    const __nv_bfloat16* gain_bf16,    // [C, rank]
    __nv_bfloat16* zeta_bf16,          // scratch [rows, rank]
    float* out_fp32,                   // [rows, C]
    int rows, int C, int rank, float eps,
    cudaStream_t stream,
    __nv_bfloat16* norm_concat_2c_scratch = nullptr);

// RowDot BF16: out[row, j] = x[row] . W[j]
// act_mode: 0 = raw, 1 = sigmoid (MoE router), 2 = bf16-rounded fp32 (dynamic sconv taps)
void launch_rowdot_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int rows, int J, int C, int act_mode,
    cudaStream_t stream);

// Top-K MoE router: Inkling-2-Mini MoE routing contract
void launch_moe_topk(
    const float* scores,        // [rows, E]
    const float* bias,          // [E] (may be nullptr)
    int32_t* pick,              // [rows, K]
    float* wts,                 // [rows, K]
    int rows, int E, int K, float route_scale,
    cudaStream_t stream);

// ShortConv 4-tap causal batched + residual modes (Inkling-2-Mini causal ShortConv)
// mode 0: out = tobf(y)
// mode 1: resid = (base ? bf(base) : 0.0f) + bfr(y)
// mode 2: out = tobf(resid + bfr(y))
void launch_sconv_batch(
    const __nv_bfloat16* x,
    float* state,               // [3, C] FP32
    const __nv_bfloat16* w,     // static [C, 4] or dynamic [4, C]
    const float* dyn_taps,      // [rows, heads * 4] or nullptr
    const __nv_bfloat16* base,  // [rows, C] or nullptr (mode 1)
    float* resid,               // [rows, C] (modes 1 and 2)
    __nv_bfloat16* out,         // [rows, C] (modes 0 and 2)
    int rows, int heads, int C, int mode,
    cudaStream_t stream);

// Relative bias table prep (rel_raw * rel_scale -> L2 clip -> * tau -> dot rel_proj -> rel_tab)
// Decode variant reads pos from d_meta (CUDA-Graph safe); prefill uses pos = pos0 + row.
void launch_rel_table_decode_meta(
    const __nv_bfloat16* rel_raw,     // [heads, d_rel]
    const __nv_bfloat16* rel_scale,   // [heads, d_rel]
    const __nv_bfloat16* rel_proj,    // [d_rel, rel_extent]
    const DecodeStepMeta* d_meta,
    __nv_bfloat16* rel_tab,           // [heads, rel_extent]
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream);

void launch_rel_table_prefill(
    const __nv_bfloat16* rel_raw,     // [rows, heads, d_rel]
    const __nv_bfloat16* rel_scale,   // [heads, d_rel]
    const __nv_bfloat16* rel_proj,    // [d_rel, rel_extent]
    int pos0,
    __nv_bfloat16* rel_tab,           // [rows, heads, rel_extent]
    int rows, int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const DecodeStepMeta* d_meta = nullptr);

// Generalized k8v4/k4v4 KV write (supports Two-Tier VRAM + GPU-mapped Host RAM global blocks)
// Decode variants read pos from d_meta (CUDA-Graph safe).
void launch_kv_write_paged_k8v4_decode_meta(
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    const DecodeStepMeta* d_meta,
    int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0);

void launch_kv_write_paged_k8v4_prefill(
    const __nv_bfloat16* k_raw,       // [rows, kv_heads * 128]
    const __nv_bfloat16* v_raw,       // [rows, kv_heads * 128]
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    int pos0, int rows,
    int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_kv_write_swa_k8v4_decode_meta(
    const __nv_bfloat16* k_raw,
    const __nv_bfloat16* v_raw,
    uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta,
    int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    int kv_is_k4v4 = 0);

void launch_kv_write_swa_k8v4_prefill(
    const __nv_bfloat16* k_raw,       // [rows, kv_heads * 128]
    const __nv_bfloat16* v_raw,       // [rows, kv_heads * 128]
    uint8_t* swa_rings_vram,
    int pos0, int rows,
    int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    int kv_is_k4v4 = 0);

// Linear k8v4/k4v4 staging for SWA prefill (prevents overwriting live ring tokens when pos0 + rows > window)
void launch_kv_write_linear_k8v4_prefill(
    const __nv_bfloat16* k_raw,       // [rows, kv_heads * 128]
    const __nv_bfloat16* v_raw,       // [rows, kv_heads * 128]
    uint8_t* linear_kv_buf,           // [rows, kv_heads * (k4v4 ? 144 : 208)]
    int rows, int kv_heads, float qk_clip, float eps,
    cudaStream_t stream,
    int kv_is_k4v4 = 0);

void launch_swa_commit_chunk_k8v4(
    const uint8_t* linear_kv_buf,     // [rows, kv_heads * (k4v4 ? 144 : 208)]
    uint8_t* swa_rings_vram,
    int pos0, int rows,
    int local_visit_idx, int window, int kv_heads,
    cudaStream_t stream,
    int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

// CUDA-Graph-safe Global Paged & Local SWA-1024 Decode Attention (reads seq_len from d_meta)
void launch_paged_attn_k8v4_decode_meta(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale,
    const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink,
    const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab,
    const int32_t* block_table,
    const DecodeStepMeta* d_meta,
    float* part_o,              // [heads, kAttnMaxSplits, 128]
    float2* part_ml,            // [heads, kAttnMaxSplits]
    __nv_bfloat16* out,
    int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0);

void launch_swa_attn_k8v4_decode_meta(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* q_scale,
    const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink,
    const __nv_bfloat16* gate,
    const uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta,
    float* part_o,              // [heads, kAttnMaxSplits, 128]
    float2* part_ml,            // [heads, kAttnMaxSplits]
    __nv_bfloat16* out,
    int local_visit_idx, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip,
    cudaStream_t stream,
    int kv_is_k4v4 = 0);

// Source of the relative bias for launch_attn_k8v4_prefill when the caller did not make the rel table: the
// arguments of launch_rel_table_prefill. scratch is the rel table buffer ([rows, heads, rel_extent], written by the
// launch; its content after the launch is not specified).
struct RelInlineSrc {
    const __nv_bfloat16* rel_raw;     // [rows, heads, d_rel]
    const __nv_bfloat16* rel_scale;   // [heads, d_rel]
    const __nv_bfloat16* rel_proj;    // [d_rel, rel_extent]
    __nv_bfloat16* scratch;
    int d_rel;
    float rel_clip;
};
// Relative bias made in the prefill attention kernels instead of the materialised rel table (same output bits; no
// 50 MB table written and read per visit of a 1024-row chunk). INK4060_REL_INLINE=<mask>: bit 0 = local visits,
// bit 1 = global visits; default 1 (local only). False under the prefill reference selection and
// INK4060_REFERENCE_KERNELS=1. Override: -1 = environment, else the mask.
// A caller passes rel_src only when prefill_rel_inline_on(is_global) is true; else it calls
// launch_rel_table_prefill. Counter: launches that made the bias in the attention kernel.
bool prefill_rel_inline_on(bool is_global);
void set_prefill_rel_inline_override(int mask);
uint64_t prefill_rel_inline_launches();

// Batched Prefill Attention (supports both Global Paged and Local SWA-1024, rows >= 1)
// rel_src != nullptr: rel_tab is ignored and the launch makes the relative bias itself: in the attention kernel when
// the route can (staged local kernel, interleaved global kernel, d_rel 16), else with launch_rel_table_prefill into
// rel_src->scratch before the attention kernel. The output bits are those of launch_rel_table_prefill followed by
// this launch with the table.
void launch_attn_k8v4_prefill(
    const __nv_bfloat16* q_raw,       // [rows, heads * 128]
    const __nv_bfloat16* q_scale,     // [heads * 128]
    const __nv_bfloat16* rel_tab,     // [rows, heads, rel_extent]
    const __nv_bfloat16* sink,        // [rows, heads]
    const __nv_bfloat16* gate,        // [rows, heads * 128]
    const uint8_t* kv_base,           // global_kv_slab (if is_global) or swa_rings_vram
    const int32_t* block_table,       // non-null if is_global
    const uint8_t* swa_chunk_kv,      // non-null for local prefill: linear [rows, kv_heads*(144|208)]
    __nv_bfloat16* out,               // [rows, heads * 128]
    int pos0, int rows,
    int is_global, int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr, const RelInlineSrc* rel_src = nullptr);

// Global k3v3 attention (decode, and verify with 1..8 rows): -1 = INK4060_ATTN_FAST environment
// (default on), 0 = reference kernels, 1 = fast kernels (bit-identical). For tests and A/B runs.
void set_attn_global_fast_override(int mode);
// Master switch: true when INK4060_REFERENCE_KERNELS=1 (or the override) forces the reference kernel of every
// path that has a kernel switch (global attention, prefill, transposed MoE tile, decode-round fast paths). It wins
// over the individual switches and their overrides. Override: -1 = environment, 0 = not forced, 1 = forced.
void set_reference_kernels_override(int mode);
bool reference_kernels_forced();
// Number of launches that used a fast kernel (tests check that a comparison is not reference against reference).
uint64_t attn_global_fast_launches();

// Tensor-core global k3v3 verify attention for decode rounds (1..kAttnTcMaxRows rows per stream). On by default
// (kAttnTcDecodeDefault) since 2026-12-09: with the row-class switch below it makes the bits of a decode row
// independent of its launch, so that speculative decode gives the tokens of plain greedy decode. Its output bits
// differ from the reference kernels (BF16 tensor-core arithmetic, the class of the prefill attention kernel).
// INK4060_ATTN_TC_DECODE=<v> selects it at start: bit 0 = on, bit 1 = Q as a BF16 pair, bit 2 = P as a BF16 pair
// (1 = fastest, 7 = smallest deviation; an even or negative value is off, 0 = the FP32 kernels). The master switch
// INK4060_REFERENCE_KERNELS=1 and INK4060_ATTN_FAST=0 force it off. set_attn_tc_decode_override: -1 = environment,
// else the value as above. attn_tc_decode_mode() returns the selection in effect (0 = off).
// When the selection is not 0, launch_attn_k8v4_global_verify_split uses it for rows <= kAttnTcMaxRows and
// launch_paged_attn_k8v4_decode_meta uses it as a 1-row launch at d_meta->pos (seq_len must be pos + 1). The result
// of a position has the same bits on these paths for each row count, row index and stream count of the launch.
constexpr int kAttnTcSplits = 4;     // split entries per (row, head) that the kernel writes to part_o / part_ml
constexpr int kAttnTcTileRows = 5;   // 3 q heads per KV head: 15 of the 16 rows of one mma row tile
constexpr int kAttnTcMaxRows = 8;    // above kAttnTcTileRows: the kernel with two mma row tiles
constexpr int kAttnTcDecodeDefault = 7;   // value in force when INK4060_ATTN_TC_DECODE is not set
// Value of the INK4060_ATTN_TC_DECODE text: no variable = kAttnTcDecodeDefault, else its number (atoi rules: text that
// is not a number is 0 = off). attn_tc_decode_mode() applies the bit rule to it.
inline int attn_tc_decode_from_text(const char* text) { return text ? std::atoi(text) : kAttnTcDecodeDefault; }
void set_attn_tc_decode_override(int mode);
int attn_tc_decode_mode();
uint64_t attn_tc_decode_launches();
// n-tile kernel of the tensor-core path: the same output bits with fewer HMMA (attn_k3v3_global_verify_tcn_kernel).
// INK4060_ATTN_TC_NTILE=<mask>: bit 0 = launches of 6..8 rows, bit 1 = launches of 1..2 rows and the decode step,
// bit 2 = launches of 3..5 rows; 0 = the row-tile kernels for all row counts. It has an effect only when the
// tensor-core path is on. set_attn_tc_ntile_override: negative = environment, else the mask.
// attn_tc_ntile_launches() counts its launches (they are counted in attn_tc_decode_launches() too).
// The bit equality rests on a device property (an mma result does not depend on the operand that holds each
// factor). Before its first launch of a selection the n-tile kernel is checked against the row-tile kernel on fixed
// inputs; on a difference the row-tile kernels stay in use and attn_tc_ntile_selfcheck_fallbacks() counts the
// launches that the mask gave to the n-tile kernel. set_attn_tc_ntile_selfcheck_override(0) acts as a failed check
// (tests); a negative value gives the real result. attn_tc_ntile_selfcheck_ms(): wall time of the last check.
constexpr int kAttnTcNtileDefault = 3;   // 6..8 rows and 1..2 rows (the 3..5-row class has no gain at long contexts)
void set_attn_tc_ntile_override(int mask);
int attn_tc_ntile_mask();
uint64_t attn_tc_ntile_launches();
uint64_t attn_tc_ntile_selfcheck_fallbacks();
void set_attn_tc_ntile_selfcheck_override(int v);
float attn_tc_ntile_selfcheck_ms();
// The self-check of a selection (1, 3, 5, 7) now, not cached (a call at model load; tests). perturb = true gives
// different inputs to the two kernels: the result must be false.
bool attn_tc_ntile_selfcheck_probe(int selection, bool perturb = false);
// Start-up form of the self-check, for a call at model load: when the tensor-core path is on and the mask is not 0,
// the self-check of the selection in force runs now (not in the first request) and its result is the one that the
// launcher uses for the life of the process. Returns 1 = passed, 0 = not necessary (path or mask off), -1 = failed
// (the row-tile kernels stay in use; each launch that the mask gave to the n-tile kernel raises
// attn_tc_ntile_selfcheck_fallbacks()). attn_tc_ntile_selfcheck_state(): the last result of this call (0 before it).
int attn_tc_ntile_startup_check();
int attn_tc_ntile_selfcheck_state();
struct AttnTcVerifyStream {
    const __nv_bfloat16* q_raw;       // [rows, heads * 128]
    const __nv_bfloat16* rel_tab;     // [rows, heads, rel_extent] or nullptr
    const int32_t* block_table;
    float* part_o;                    // [rows, heads, kAttnMaxSplits, 128], not shared with another stream
    float2* part_ml;                  // [rows, heads, kAttnMaxSplits]
    const DecodeStepMeta* meta;       // position from meta->pos when not nullptr, else pos0
    int32_t pos0;
    int32_t rows;
};
struct AttnTcVerifyArgs {
    AttnTcVerifyStream s[4];
};
struct AttnTcVerifyOut {
    const __nv_bfloat16* sink;        // [rows, heads]
    const __nv_bfloat16* gate;        // [rows, heads * 128]
    __nv_bfloat16* out;               // [rows, heads * 128]
};
// All streams of a verify visit in one launch (grid z = stream) plus one merge launch per stream. Each stream gets
// the output bits of its own launch_attn_k8v4_global_verify_split call with the tensor-core path on. Returns false
// and launches nothing when the tensor-core path is off or the launch is outside its configuration (the caller
// then uses the per-stream launches). Not used by the engine yet.
bool launch_attn_k3v3_global_verify_tc_multi(
    const AttnTcVerifyArgs& a, const AttnTcVerifyOut* outs, int num_streams,
    const __nv_bfloat16* q_scale, const uint8_t* global_kv_slab,
    int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab = nullptr, int kv_is_k4v4 = 0);

// Prefill kernel selection for A/B runs and bit-identity tests: true routes the global k3v3 prefill attention and
// the sm_89 NVFP4 / NF3 MoE prefill to the reference kernels (same output bits, slower). Default: false, or true
// when INK4060_PREFILL_REFERENCE=1 is set. Returns the previous selection.
bool set_prefill_reference_kernels(bool on);
// Number of launches that used the cp.async-staged global k3v3 prefill attention kernel, and the table-decode
// NVFP4 / NF3 MoE prefill kernels (W13 and W2 count separately). For tests and A/B evidence.
uint64_t prefill_staged_attn_launches();
// Interleaved variant of the staged global k3v3 prefill attention (double-buffered tiles, table dequant between
// the mma of the previous tile; same output bits). Default: on, or off when INK4060_PREFILL_ATTN_IL=0 is set. The
// reference selections (set_prefill_reference_kernels, INK4060_REFERENCE_KERNELS=1) win. Returns the previous
// selection. prefill_il_attn_launches() counts its launches; prefill_staged_attn_launches() counts them too.
bool set_prefill_attn_interleaved(bool on);
uint64_t prefill_il_attn_launches();
// Tail split of the interleaved global k3v3 prefill attention: a prefix launch runs the first key tiles of the last
// CTAs of the grid and keeps their state, so that the last wave of the main launch has no idle SM (same output
// bits). Default: on (compute capability 8.9, bias from the rel table), or off when INK4060_PREFILL_ATTN_TAIL=0 is
// set; off when the interleaved kernel is off; the reference selections win. set_prefill_attn_tail_split: -1 =
// environment, 0 = off, 1 = on; returns the previous value. prefill_tail_attn_launches() counts the split launches
// (prefill_il_attn_launches() counts them too). Scratch: 2.26 MiB of device memory per CUDA stream that runs a
// split launch (34 SMs), made at the first split launch; release_prefill_attn_tail_buffers() frees them (no launch
// may be in flight) and returns their count. The scratch is per stream: do not capture a split launch in a CUDA
// graph that is replayed on another stream or more than once at a time.
// set_prefill_attn_tail_plan (tests): number of SMs the plan uses (0 = the device; never more than the device)
// and the smallest short part in 64-key tiles (0 = default 64).
int set_prefill_attn_tail_split(int mode);
void set_prefill_attn_tail_plan(int sms, int min_tiles);
uint64_t prefill_tail_attn_launches();
size_t release_prefill_attn_tail_buffers();
uint64_t prefill_lut_moe_launches();
// Local (SWA) prefill attention with cp.async-staged raw KV and relative bias (bit-identical to the previous TC
// kernel). On by default; off with INK4060_LOCAL_PF_STAGED=0, the prefill reference selection or
// INK4060_REFERENCE_KERNELS=1. Override: -1 = environment, 0 = off, 1 = on. Counter: launches of the staged kernel.
void set_local_prefill_staged_override(int mode);
uint64_t prefill_staged_local_launches();
// Transposed remainder tile of the table-decode MoE prefill kernels: an item with 1..8 rows after its last full
// 16-row tile computes these rows with the weights as the mma A operand and the rows as the B operand (same
// products, same k order, same output bits; half of the mma work for that tile). Mask: bit 0 = NF3, bit 1 = NVFP4.
// Default: NF3 only, or the value of INK4060_MOE_PF_TR when set. Returns the previous mask.
int set_moe_prefill_transposed(int mask);
// Number of MoE prefill launches (W13 and W2 count separately) with the transposed remainder tile enabled.
uint64_t prefill_tr_moe_launches();
// Wide MoE prefill kernel (256 threads: two 64-column groups share one x tile load; per-block scale decode tables;
// ldmatrix A fragments; 64 registers). Same output bits as the 128-thread kernels. Mask: bit 0 = NF3, bit 1 = NVFP4,
// bit 2 = two-pair fragment decode in the wide kernel (two BF16 pairs per table lookup; same fragment words).
// Default 7, or the value of INK4060_MOE_PF_WIDE when set; 0 under INK4060_REFERENCE_KERNELS=1. A negative mask
// selects the default / environment value again. Returns the previous mask.
int set_moe_prefill_wide(int mask);
// Number of MoE prefill launches (W13 and W2 count separately) that used the wide kernel.
uint64_t prefill_wide_moe_launches();
// Number of those launches that used the two-pair fragment decode (mask bit 2).
uint64_t prefill_dec4_moe_launches();

void launch_attn_k8v4_global_verify_split(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* q_scale, const __nv_bfloat16* rel_tab,
    const __nv_bfloat16* sink, const __nv_bfloat16* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, float2* part_ml, __nv_bfloat16* out,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    cudaStream_t stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

// One Q6_G32 linear of a grouped small-M launch: out[rows, N] = x[rows, K] * W^T (out_bf16 and/or out_fp32).
struct Q6LinearDesc {
    const __nv_bfloat16* x;
    const uint8_t* lo4;
    const uint8_t* hi2;
    const __half* scales;
    __nv_bfloat16* out_bf16;
    float* out_fp32;
    int N;
};
constexpr int kQ6GroupMax = 6;
// Runs up to kQ6GroupMax Q6 linears with the same rows and K in one launch, bit-identical to separate
// launch_gemm_q6_g32_prefill calls. Returns false (nothing launched) unless rows is 9..16 (1..16 with the row-class
// switch below), K > 0, K % 256 == 0, every N <= 16384 and every weight pointer is 16 B aligned; the caller then
// launches them one by one.
bool launch_gemm_q6_g32_m16_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream);

// FP32 row-tile GEMV for Q6_G32 launches of 1..kKdenseMaxRows rows (perf/pw-kdense, ink4060_kdense_kernels.cu): same
// output bits as gemv_q6_g32_kernel (1 row) and gemv_batch_q6_g32_kernel (2..8 rows), fewer loads of x for each FMA.
// INK4060_KDENSE=<mask> (default 3; read at the first use): bit 0 = launch_gemv_q6_g32 and launch_gemv_batch_q6_g32
// (1..8 rows) use it; bit 1 = the grouped launch of up to kQ6GroupMax linears with the same rows and K
// (ModelRunner::launch_linears). 0 = the old kernels. INK4060_REFERENCE_KERNELS=1 forces 0.
constexpr int kKdenseSingle = 1;
constexpr int kKdenseGroup = 2;
constexpr int kKdenseMaxRows = 8;
// Both return false (nothing launched) when their bit is off, the request is outside 1..kKdenseMaxRows rows, N > 0,
// K > 0 (group: 1..kQ6GroupMax linears), or an x pointer is not 16 B aligned (the 1-row kernel takes such an x). The
// weight pointers have the requirements of the old kernels (16 B aligned lo4 and hi2, K a multiple of 32). In a
// decode scope with INK4060_ROWCLASS16=1 the caller does not use the grouped launch (the row-class kernels take it).
bool launch_gemv_q6_rt(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream);
bool launch_gemv_q6_rt_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream);
// Override of the mask: -1 = environment. Launch counter (one for each launch of the row-tile kernel).
void set_kdense_override(int mask);
uint64_t kdense_launches();
// Outputs for each thread (1, 2 or 4) of a launch with out_total outputs (all linears of the launch) and `rows` rows.
int kdense_select_layout(int out_total, int rows);
// Tests: force 1, 2 or 4 outputs for each thread; 0 = selected by the launcher. Returns false (nothing changed) for
// another value.
bool set_kdense_layout_override(int nn);

// Row-class switch (perf/node-rowclass). On by default since 2026-12-09 (it was off before: it changes the output
// bits of decode launches with 1..15 rows). INK4060_ROWCLASS16=0 (text that starts with the character 0) turns it off
// at start and gives the row rules of before; INK4060_REFERENCE_KERNELS=1 forces it off.
// It applies to decode launches only (decode step, verify blocks, fused verify rounds): it is on only while the
// calling thread is in a decode scope (set_rowclass16_decode_scope, opened by ModelRunner around the launches of
// a decode step or a verify round). Prefill chunks, the drafter and all other callers are outside the scope, so
// their bits (and the cached prefix KV) do not change. When it is on, a decode launch of 1..15 rows uses the
// kernels of a 16-row verify round (BF16 tensor-core arithmetic), so that the bits of a row do not depend on the
// number of rows in its launch or on its index in the launch:
//   - Q6_G32 dense linears and the unembed: the tensor-core GEMM kernels for 1..8 rows, not the FP32 GEMV kernels
//     (launch_gemm_q6_g32_prefill, launch_gemm_q6_g32_m16_group, ModelRunner::launch_linear);
//   - NVFP4 / NF3 MoE experts: the m16 kernels for 1..15 rows, not the FP32 decode / verify kernels (ModelRunner);
//   - loop gate: the batch kernels for 1 row, not the scalar kernels (launch_loop_gate);
//   - the single-token decode step runs as a 1-row verify launch (ModelRunner::decode_step).
// Not changed: Q8_G32 dense tensors and MXFP8 experts (not in the production model) keep their row rules; the
// drafter keeps its own row rule (it selects draft tokens only).
// set_rowclass16_override: -1 = environment, 0 = off, 1 = on (the master switch still wins). A captured CUDA graph
// keeps the selection of its capture. rowclass16_route() returns rowclass16_on() and counts the call when it is
// true: call it only where the switch changes the kernel choice. rowclass16_launches() returns that count.
void set_rowclass16_override(int mode);
// Value of the INK4060_ROWCLASS16 text: on when the variable is not set; off only when the text starts with '0'.
inline bool rowclass16_from_text(const char* text) { return !(text && text[0] == '0'); }
// Decode scope of the calling thread (thread-local, false at start): rowclass16_on() is false outside it.
// Returns the previous value.
bool set_rowclass16_decode_scope(bool decode);
bool rowclass16_on();
bool rowclass16_route();
// perf/w4-row1 (INK4060_ROW1=<mask>, default kRow1Default, 0 = off): kernels for a decode launch in which each
// stream has 1 row (the plain decode step), with the output bits of the kernels of the row class. Bit 0: not used
// (the narrow kernel of INK4060_LOCAL_NARROW serves the 1-row local attention launch). Bit 1: the unembed (a Q6 linear
// with N > 16384) of a 1-row launch on the m16 shared-memory kernel, not on the 64x64-tile kernel. set_row1_override: -1 = environment, else the mask. Off under
// INK4060_REFERENCE_KERNELS=1. row1_launches(): launches that took a 1-row kernel (a graph capture counts once).
constexpr int kRow1Unembed = 2;
constexpr int kRow1Default = kRow1Unembed;
void set_row1_override(int mask);
uint64_t row1_launches();
uint64_t rowclass16_launches();

// Local (SWA) attention of a single-stream verify launch (step meta, 1..8 rows) through the launcher of the fused
// round (launch_attn_k8v4_local_multi with one stream: the decode-round fast kernel when its configuration holds,
// else the kernel with the body of launch_attn_k8v4_prefill). Same output bits as launch_attn_k8v4_prefill.
// On by default; INK4060_SOLO_LOCAL_FAST=0 or INK4060_REFERENCE_KERNELS=1 keeps launch_attn_k8v4_prefill.
// set_solo_local_fast_override: -1 = environment, 0 = off, 1 = on (the master switch still wins).
// solo_local_fast_route() returns the selection and counts the call when it is true; solo_local_fast_launches()
// returns that count (a graph capture counts once).
void set_solo_local_fast_override(int mode);
bool solo_local_fast_route();
uint64_t solo_local_fast_launches();
// Runs up to kQ6GroupMax Q6 linears with the same rows (> 16) and K in one launch of the wide-tile prefill GEMM,
// bit-identical to separate launch_gemm_q6_g32_prefill calls. Returns false (nothing launched) unless rows > 16,
// K % 64 == 0, x / lo4 / hi2 are 16 B aligned, scales 4 B aligned, the GPU is sm_89 and the wide path is on
// (INK4060_DENSE_PF != 0, no INK4060_REFERENCE_KERNELS=1); the caller then launches them one by one.
bool launch_gemm_q6_g32_prefill_group(const Q6LinearDesc* d, int n, int rows, int K, cudaStream_t stream);
// Wide-tile Q6 prefill GEMM selection (launch_gemm_q6_g32_prefill with rows > 16, and the group launch): -1 = INK4060_DENSE_PF environment (default on), 0 = 64x64-tile kernel,
// 1 = wide-tile kernel (same bits). Launch counter for tests and A/B evidence.
void set_dense_pf_wide_override(int mode);
uint64_t dense_pf_wide_launches();

// Batched Prefill Dense GEMM (Q6_G32, Q8_G32, BF16) — weight-reusing 16-token tiles
void launch_gemm_q6_g32_prefill(
    const __nv_bfloat16* x,           // [rows, K]
    const uint8_t* lo4,
    const uint8_t* hi2,
    const __half* scales,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    cudaStream_t stream);

void launch_gemm_q8_g32_prefill(
    const __nv_bfloat16* x,           // [rows, K]
    const int8_t* codes,
    const __half* scales,
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    cudaStream_t stream);

void launch_gemm_bf16_prefill(
    const __nv_bfloat16* x,           // [rows, K]
    const __nv_bfloat16* w,           // [N, K]
    __nv_bfloat16* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    cudaStream_t stream);

// Batched Prefill Expert-Grouped MoE (NVFP4 & NF3_G32)
void launch_moe_plan(
    const int32_t* pick,              // [rows, top_k]
    int32_t* items,                   // [3 * max_items]
    int32_t* members,                 // [rows * top_k]
    int32_t* item_count,              // [1]
    int rows, int top_k, int E, int tile,
    cudaStream_t stream);

void launch_moe_nvfp4_w13_swiglu_prefill(
    const __nv_bfloat16* x,           // [rows, K]
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    __nv_bfloat16* act_out,           // [rows * top_k, M]
    int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nvfp4_w2_prefill(
    const __nv_bfloat16* act,         // [rows * top_k, K]
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    __nv_bfloat16* scratch_w2,        // [rows * top_k, N]
    int max_items, int N, int K,
    cudaStream_t stream);

// Per-stream ShortConv of up to 4 verify streams in one launch (+ raw-input save for rewind). Bit-identical to
// launch_sconv_batch per stream for rows <= 16.
struct SconvMultiArgs {
    const __nv_bfloat16* x[4];
    float* state[4];
    const float* dyn[4];
    const __nv_bfloat16* base[4];
    float* resid[4];
    __nv_bfloat16* out[4];
    __nv_bfloat16* save[4];
    int rows[4];
};
void launch_sconv_multi(const SconvMultiArgs& a0, const SconvMultiArgs* a1,
                        const __nv_bfloat16* w0, const __nv_bfloat16* w1,
                        int num_streams, int heads, int C, int mode, cudaStream_t stream);

// Rel tables of up to 4 stacked verify streams in one launch (bit-identical to launch_rel_table_prefill per stream).
struct RelMultiArgs {
    const DecodeStepMeta* meta[4];
    int pos0[4];
    int row_off[4];
    int num_streams;
};
void launch_rel_table_multi(
    const __nv_bfloat16* rel_raw, const __nv_bfloat16* rel_scale, const __nv_bfloat16* rel_proj,
    const RelMultiArgs& a, int total_rows, __nv_bfloat16* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    cudaStream_t stream);

// Local SWA attention of up to 4 verify streams (each <= 8 rows) in one launch; same body as the per-stream
// launch_attn_k8v4_prefill non-TC path (bit-identical).
struct AttnLocalMultiArgs {
    const __nv_bfloat16* q_raw[4];
    const __nv_bfloat16* rel_tab[4];
    const __nv_bfloat16* sink[4];
    const __nv_bfloat16* gate[4];
    const uint8_t* ring[4];
    const uint8_t* chunk[4];
    __nv_bfloat16* out[4];
    const DecodeStepMeta* meta[4];
    int pos0[4];
    int rows[4];
};
// Decode-round fast paths (perf/decfix), each bit-identical to the reference launch that it replaces.
// INK4060_DECFIX=<bit mask> selects them at start (default: all; 0 = reference paths only).
// set_decfix_override(mask) selects them at run time (-1 = back to the environment value); a captured CUDA graph
// keeps the selection of its capture. decfix_launches(bit index) counts the launches of one fast path (a graph
// capture counts once, a replay does not count).
constexpr int kDecfixLocalAttn = 1;   // bit index 0: local (SWA) verify attention as a tile pipeline
constexpr int kDecfixKvMulti = 2;     // bit index 1: global KV write and SWA commit of all verify streams in one launch each
constexpr int kDecfixMoeTab = 4;      // bit index 2: m16 MoE kernels (NVFP4 W13, NF3 W2) load per-item scale tables from shared memory
constexpr int kDecfixNumBits = 3;
void set_decfix_override(int mask);
bool decfix_on(int bit);
uint64_t decfix_launches(int bit_index);
// Test / tuning hook: rows per block of the fast local attention (1..8; 0 = default, INK4060_LOCAL_RPB or 4).
void set_decfix_local_rows_per_block(int rpb);
// Test / tuning hook: warp layout of the fast local attention for blocks of <= 4 rows (3 wide kernel V2, 2 wide
// kernel, 1 split, 0 not split, -1 default = INK4060_LOCAL_SPLIT or 3).
void set_decfix_local_split(int split);
// Launches of the wide kernel V2 (layout 3) of the fast local attention (a graph capture counts once).
uint64_t decfix_local_wide2_launches();
// Narrow kernel of the fast local attention (perf/w4-lattn; same output bits). Mask: bit 0 = 1 or 2 rows for each block
// when each block still gets an SM, bit 1 = full-tile paths; 0 = the wide kernel V2; -1 = default = INK4060_LOCAL_NARROW
// or 3. It replaces the wide kernel V2 only with layout 3 and the default rows for each block.
void set_decfix_local_narrow(int mask);
// Launches of the narrow kernel, and those of them with rows for each block from the row-adaptive rule.
uint64_t decfix_local_narrow_launches();
uint64_t decfix_local_rowfit_launches();
// The row-adaptive rule: rows for each block (1 or 2) for a launch with these rows, 0 = no change.
int decfix_local_plan_rpb(const int* rows, int num_streams, int kv_heads);
// Test hook: which m16 MoE kernels use the per-item scale table (mask: 1 NVFP4 W13, 2 NVFP4 W2, 4 NF3 W13,
// 8 NF3 W2; -1 = default, INK4060_MOE_M16_TAB or 9). Needs the kDecfixMoeTab bit.
void set_decfix_moe_tab_mask(int mask);

// Global KV write of up to 4 verify streams in one launch (blockIdx.z = stream); each stream runs the body of
// kv_write_paged_k8v4_gen_kernel with its own rows, block table and position. Returns false when the fast path is
// off (the caller then launches per stream).
struct KvWriteMultiArgs {
    const __nv_bfloat16* k_raw[4];
    const __nv_bfloat16* v_raw[4];
    const int32_t* block_table[4];
    const DecodeStepMeta* meta[4];
    int pos0[4];
    int rows[4];
};
bool launch_kv_write_paged_k8v4_multi(
    const KvWriteMultiArgs& a, int num_streams, uint8_t* global_kv_slab, uint8_t* host_kv_slab, int32_t vram_blocks,
    int global_visit_idx, int num_global_visits, int kv_heads, float qk_clip, float eps, int kv_is_k4v4,
    cudaStream_t stream);
// SWA ring commit (chunk tokens -> ring slots, a byte copy) of up to 4 verify streams in one launch. Returns false
// when the fast path is off or a stream has more rows than the window.
struct SwaCommitMultiArgs {
    const uint8_t* chunk[4];
    uint8_t* ring[4];
    const DecodeStepMeta* meta[4];
    int pos0[4];
    int rows[4];
};
bool launch_swa_commit_chunk_k8v4_multi(
    const SwaCommitMultiArgs& a, int num_streams, int local_visit_idx, int window, int kv_heads, int kv_is_k4v4,
    cudaStream_t stream);

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const __nv_bfloat16* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, cudaStream_t stream);

// Diagnostic: print registers / local memory / occupancy of the m16 MoE kernels (INK4060_MULTI_PROF).
void report_moe_m16_kernel_attrs();

// Diagnostic spin kernel (INK4060_MULTI_PROF).
void launch_gpu_spin_us(int us, cudaStream_t stream);

// Diagnostic (INK4060_HASH_TRACE): out[s] = order-independent hash of bytes[s] bytes at p[s] (bytes % 4 == 0).
struct HashJob4 {
    const void* p[4];
    size_t bytes[4];
};
void launch_hash4(const HashJob4& j, int n, unsigned long long* out, cudaStream_t stream);

// moe2 kernels (perf/node-moe2): replace the m16 MoE kernels below inside their launchers, same output bits.
// INK4060_MOE2=<mask> (default 7): bit 0 NVFP4 W2, bit 1 NF3 W13, bit 2 NF3 W2, bit 3 NVFP4 W13; 0 = m16 kernels.
// set_moe2_override: -1 = environment value. INK4060_REFERENCE_KERNELS=1 switches them off.
void set_moe2_override(int mask);
uint64_t moe2_launches();   // launches of a moe2 kernel (a graph capture counts once)

// Grouped NVFP4 MoE for items of <= 16 rows (plan tile 16); bit-identical to the prefill kernels for such items.
void launch_moe_nvfp4_w13_swiglu_m16(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nvfp4_w2_m16(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream);

void launch_moe_nf3_w13_swiglu_m16(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nf3_w2_m16(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream);

void launch_moe_nf3_w13_swiglu_prefill(
    const __nv_bfloat16* x,           // [rows, K]
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    __nv_bfloat16* act_out,           // [rows * top_k, M]
    int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_nf3_w2_prefill(
    const __nv_bfloat16* act,         // [rows * top_k, K]
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    __nv_bfloat16* scratch_w2,        // [rows * top_k, N]
    int max_items, int N, int K,
    cudaStream_t stream);

void launch_moe_combine_batch(
    const __nv_bfloat16* scratch_w2,  // [rows * top_k, N]
    const int32_t* pick,              // [rows, top_k]
    const float* wts,                 // [rows, top_k]
    __nv_bfloat16* out,               // [rows, N]
    int rows, int top_k, int N,
    cudaStream_t stream);

// Final logit softcap & greedy Top-1
void launch_softcap_fp32(float* x, int64_t n, float cap, cudaStream_t stream);
void launch_top1_fp32(const float* x, int64_t stride, int n, int rows,
                      float* out_val, int32_t* out_id, cudaStream_t stream);

// =============================================================================
// Phase 5 Kernels: Exact Block-8 ShortConv/SWA Rewind & DSpark Block-8 Drafter
// =============================================================================
constexpr int kDsparkBlockTokens = 16;  // paged global KV block size for DSpark layer 1

// Exact SWA-1024 ring slot backup/restore for speculative verification rewind
void launch_swa_backup_slots(
    const uint8_t* swa_rings_vram,
    uint8_t* backup_buf,           // [num_local_visits, count, kv_heads * (144|208)]
    int pos0, int count,
    int num_local_visits, int window, int kv_heads,
    cudaStream_t stream,
    int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_swa_restore_slots(
    const uint8_t* backup_buf,
    uint8_t* swa_rings_vram,
    int pos0, int accepted, int count,
    int num_local_visits, int window, int kv_heads,
    cudaStream_t stream,
    int kv_is_k4v4 = 0);

// Exact 3-tap FP32 ShortConv state reconstruction after partial acceptance A in [0..count]
void launch_sconv_rewind_from_history(
    float* conv_state_vram,        // [num_visits, 3*(2*C + 2*KV)]
    const float* conv_backup_vram, // [num_visits, 3*(2*C + 2*KV)]
    const __nv_bfloat16* saved_x,  // [num_visits, max_count * (2*C + 2*KV)]
    int accepted, int max_count,
    int num_visits, int C, int kv_width,
    cudaStream_t stream);

// Scatter a [rows, C] BF16 hidden state into taps[row, tap_idx, c]
void launch_dspark_scatter_tap(
    const __nv_bfloat16* src_bf16,
    __nv_bfloat16* dst_taps,       // [rows, num_taps, C]
    int rows, int tap_idx, int num_taps, int C,
    cudaStream_t stream);

// Mix 4 target taps with softmax(fuse_weight[row]) + RMSNorm (exact match to vLLM ops/dspark.py)
void launch_dspark_mix_rmsnorm(
    const __nv_bfloat16* targets,  // [rows, num_taps, C]
    const float* alpha,            // [num_taps]
    const __nv_bfloat16* weight,   // [C]
    __nv_bfloat16* out,            // [rows, C]
    int rows, int num_taps, int C, float eps,
    cudaStream_t stream);

// Per-head Q/K RMSNorm (bf16 rounded) + NeoX half-split RoPE (theta = 1e6)
// q_bf16 may be nullptr for K_ctx-only normalization + RoPE.
void launch_dspark_qk_norm_rope(
    __nv_bfloat16* q_bf16,         // [rows, num_q_heads * head_dim] or nullptr
    __nv_bfloat16* k_bf16,         // [rows, num_kv_heads * head_dim]
    const __nv_bfloat16* q_norm_w, // [head_dim] or nullptr
    const __nv_bfloat16* k_norm_w, // [head_dim]
    int pos0, int rows,
    int num_q_heads, int num_kv_heads, int head_dim,
    float rope_theta, float eps,
    cudaStream_t stream,
    const DecodeStepMeta* d_meta = nullptr);

// In-place residual += x; out = rmsnorm(unrounded_sum, norm_w, eps)
void launch_dspark_add_rmsnorm(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    int rows, int C, float eps,
    cudaStream_t stream);

// Fused SiLU(gate) * up in FP32 -> BF16
void launch_dspark_silu_mul(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int64_t n_elems,
    cudaStream_t stream);

// DSpark context KV writers (local layers 0,2 BF16 SWA ring; global layer 1 paged Q8_0)
void launch_dspark_kv_write_local_bf16(
    const __nv_bfloat16* k_bf16,   // [rows, kv_heads * head_dim]
    const __nv_bfloat16* v_bf16,   // [rows, kv_heads * head_dim]
    __nv_bfloat16* local_ring,     // [2, window, 2, kv_heads * head_dim]
    int pos0, int rows, int local_idx, int window, int kv_heads, int head_dim,
    cudaStream_t stream);

void launch_dspark_kv_write_global_q8(
    const __nv_bfloat16* k_bf16,   // [rows, kv_heads * head_dim]
    const __nv_bfloat16* v_bf16,   // [rows, kv_heads * head_dim]
    uint8_t* global_kv_slab,       // paged 16-tok blocks of [16, kv_heads * 272]
    const int32_t* block_table,
    int rel_pos0, int rows, int kv_heads, int head_dim,
    cudaStream_t stream);

// Multi-stream drafter ingest (up to 4 streams x 4 accepted rows): gathered rows with per-row source / position /
// stream. The row kernels run the same per-row code as the per-sequence kernels (same bits).
constexpr int kDsparkIngestMaxRows = 16;
struct DsparkMixRows {
    int n;
    const __nv_bfloat16* src[kDsparkIngestMaxRows];  // tap row (num_taps x C)
    __nv_bfloat16* dst[kDsparkIngestMaxRows];        // C outputs
};
struct DsparkIngestRows {
    int n;
    int pos[kDsparkIngestMaxRows];       // absolute position (RoPE, local ring slot)
    int rel_pos[kDsparkIngestMaxRows];   // position - ctx_start of the stream (global block table index)
    int stream[kDsparkIngestMaxRows];    // 0..3
    __nv_bfloat16* ring[4];              // local SWA rings of the streams
    const int32_t* btab[4];              // global block tables of the streams
};
void launch_dspark_mix_rmsnorm_rows(const DsparkMixRows& rows, const float* alpha, const __nv_bfloat16* weight,
                                    int num_taps, int C, float eps, cudaStream_t stream);
void launch_dspark_k_norm_rope_rows(__nv_bfloat16* k_bf16, const __nv_bfloat16* k_norm_w, const DsparkIngestRows& rows,
                                    int num_kv_heads, int head_dim, float rope_theta, float eps, cudaStream_t stream);
void launch_dspark_kv_write_local_bf16_rows(const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
                                            const DsparkIngestRows& rows, int local_idx, int window, int kv_heads,
                                            int head_dim, cudaStream_t stream);
void launch_dspark_kv_write_global_q8_rows(const __nv_bfloat16* k_bf16, const __nv_bfloat16* v_bf16,
                                           uint8_t* global_kv_slab, const DsparkIngestRows& rows, int kv_heads,
                                           cudaStream_t stream);

// Bidirectional block-8 attention over [ctx_kv (max(ctx_start, lo)..pos0-1)] UNION [blk_kv (0..block_size-1)]
void launch_dspark_block_attn(
    const __nv_bfloat16* q_bf16,   // [block_size, heads * 128]
    const __nv_bfloat16* blk_k,    // [block_size, kv_heads * 128]
    const __nv_bfloat16* blk_v,    // [block_size, kv_heads * 128]
    const void* ctx_kv_base,       // local_ring (BF16) if is_local, else global_kv_slab (Q8_0)
    const int32_t* block_table,    // non-null if !is_local (indexed by (kp_pos - ctx_start) >> 4)
    float* part_o,                 // [block_size * heads * kAttnMaxSplits * 128]
    float2* part_ml,               // [block_size * heads * kAttnMaxSplits]
    __nv_bfloat16* out_bf16,       // [block_size, heads * 128]
    int ctx_start, int pos0, int block_size,
    int is_local, int local_idx, int window,
    int heads, int kv_heads,
    cudaStream_t stream,
    const DecodeStepMeta* d_meta = nullptr);
// Drafter block attention kernel choice: -1 = INK4060_DSPARK_ATTN_FAST environment (default on), 0 = reference,
// 1 = fast (same part_o / part_ml bits). Launch counter of the fast kernel (tests, A/B evidence).
void set_dspark_attn_fast_override(int mode);
uint64_t dspark_attn_fast_launches();

// DSpark init helpers: dequant Q6/Q8 rows to BF16, quantize FP32 to Q8_G32, transpose BF16, split Q8 rnn_proj
void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const __half* sc,
    __nv_bfloat16* out_bf16,
    int row_start, int num_rows, int K,
    cudaStream_t stream);

void launch_dspark_dequant_q8_rows(
    const int8_t* codes, const __half* sc,
    __nv_bfloat16* out_bf16,
    int row_start, int num_rows, int K,
    cudaStream_t stream);

void launch_dspark_quant_fp32_to_q8_rows(
    const float* in_fp32,
    int8_t* out_codes, __half* out_sc,
    int row_start, int num_rows, int K,
    cudaStream_t stream);

void launch_dspark_transpose_bf16(
    const __nv_bfloat16* in, __nv_bfloat16* out,
    int rows, int cols, cudaStream_t stream);

void launch_dspark_split_rnn_proj_q8(
    const int8_t* codes, const __half* sc,
    __nv_bfloat16* out_w_state,    // [3*r, 2*r]
    __nv_bfloat16* out_w_ctx,      // [3*r, 2*C]
    int out_rows, int two_r, int two_c,
    cudaStream_t stream);

// Markov head kernels (exact match to vLLM Inkling2MarkovHead + ops/dspark.py)
void launch_dspark_build_markov_ctx_inputs(
    const __nv_bfloat16* hidden,   // [n_spec, C]
    const __nv_bfloat16* f_rnn,    // [C]
    __nv_bfloat16* out_concat,     // [n_spec, 2*C]
    int n_spec, int C, cudaStream_t stream);

void launch_dspark_add_bias_bf16_to_fp32(
    float* x, const __nv_bfloat16* bias,
    int rows, int cols, cudaStream_t stream);

void launch_dspark_markov_w1_lookup(
    const int8_t* w1_codes, const __half* w1_sc,
    const __nv_bfloat16* w1_bf16,  // non-null if stored as BF16
    int32_t token_id, int vocab_size, int rank,
    __nv_bfloat16* out_vec,        // [rank]
    cudaStream_t stream,
    const int32_t* d_token_id = nullptr);

void launch_dspark_markov_gate(
    const float* raw_step,         // [3 * rank] = context[step] + [state, w1] @ W_state^T
    const float* ctx_step,         // [3 * rank]
    __nv_bfloat16* state_io,       // [rank] in/out
    __nv_bfloat16* latent_out,     // [rank] out
    int rank, cudaStream_t stream);

void launch_dspark_add_softcap_fp32(
    const float* base_logits,      // [vocab]
    const float* step_bias,        // [vocab]
    const float* fold_bias,        // [vocab]
    float* out_logits,             // [vocab]
    int vocab, float softcap,
    cudaStream_t stream);

// Fused Greedy Markov Step: Q8_G32 GEMV(latent, fold_q8) + base_logits + fold_bias + softcap + Top-1 Argmax
// Eliminates 3.2 MiB DRAM traffic + 2 full-vocab kernel launches per Markov step (0 extra VRAM, bit-exact).
void launch_dspark_markov_q8_top1(
    const __nv_bfloat16* latent,   // [rank]
    const int8_t* fold_codes,      // [vocab, rank]
    const __half* fold_sc,         // [vocab, rank/32]
    const float* base_logits,      // [vocab]
    const float* fold_bias,        // [vocab]
    float* scratch_part_vals,      // [>= (vocab + 31) / 32]
    int32_t* scratch_part_ids,     // [>= (vocab + 31) / 32]
    int32_t* out_top1_id,          // [1]
    int vocab, int rank, float softcap,
    cudaStream_t stream);

// Dual-Stream Fused Greedy Markov Step: reads 51 MiB fold_q8 ONCE for both streams A and B!
void launch_dspark_markov_q8_pair_top1(
    const __nv_bfloat16* latentA,  // [rank]
    const __nv_bfloat16* latentB,  // [rank]
    const int8_t* fold_codes,      // [vocab, rank]
    const __half* fold_sc,         // [vocab, rank/32]
    const float* base_logitsA,     // [vocab]
    const float* base_logitsB,     // [vocab]
    const float* fold_bias,        // [vocab]
    float* scratch_part_valsA,     // [>= (vocab + 31) / 32]
    int32_t* scratch_part_idsA,    // [>= (vocab + 31) / 32]
    float* scratch_part_valsB,     // [>= (vocab + 31) / 32]
    int32_t* scratch_part_idsB,    // [>= (vocab + 31) / 32]
    int32_t* out_top1_idA,         // [1]
    int32_t* out_top1_idB,         // [1]
    int vocab, int rank, float softcap,
    cudaStream_t stream);

// N-Way (2 <= N <= 4) Fused Greedy Markov Step: reads 51 MiB fold_q8 ONCE for up to 4 streams!
void launch_dspark_markov_q8_multi_top1(
    int n_streams,                 // 2..4
    const __nv_bfloat16* latent0,
    const __nv_bfloat16* latent1,
    const __nv_bfloat16* latent2,
    const __nv_bfloat16* latent3,
    const int8_t* fold_codes,      // [vocab, rank]
    const __half* fold_sc,         // [vocab, rank/32]
    const float* base_logits0,     // [vocab]
    const float* base_logits1,     // [vocab]
    const float* base_logits2,     // [vocab]
    const float* base_logits3,     // [vocab]
    const float* fold_bias,        // [vocab]
    float* scratch_part_vals0,
    int32_t* scratch_part_ids0,
    float* scratch_part_vals1,
    int32_t* scratch_part_ids1,
    float* scratch_part_vals2,
    int32_t* scratch_part_ids2,
    float* scratch_part_vals3,
    int32_t* scratch_part_ids3,
    int32_t* out_top1_id0,
    int32_t* out_top1_id1,
    int32_t* out_top1_id2,
    int32_t* out_top1_id3,
    int vocab, int rank, float softcap,
    cudaStream_t stream);
// Markov top-1 kernel choice: -1 = INK4060_DSPARK_MARKOV_FAST environment (default on), 0 = reference, 1 = fast
// (padded latent smem, exact byte conversion: same bits). Launch counter of the fast kernel.
void set_dspark_markov_fast_override(int mode);
// Persistent fast Markov kernel + one reduce launch (rank 256): -1 = INK4060_DSPARK_MARKOV_PERSIST (default on), 0, 1.
void set_dspark_markov_persist_override(int mode);
uint64_t dspark_markov_fast_launches();

// Coalesced 128-bit Multi-Row (2 <= rows <= 16) Dense & MoE Verify/Draft Kernels
// Eliminates BM=32 TC tile waste & uncoalesced byte loads AND preserves exact FP32 decode(1) parity!
// Drafter Q6 linear for 17..32 rows, N <= 4096, K >= 8192 (the down projection), bit-identical to
// launch_gemm_q6_g32_prefill for these rows.
// Returns false (nothing launched) when the shape or the switch does not allow it: -1 = INK4060_DSPARK_LINEAR_M32
// (default on), 0 = off, 1 = on; INK4060_REFERENCE_KERNELS=1 forces off. Launch counter for tests.
bool launch_dspark_q6_m32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream);
void set_dspark_linear_m32_override(int mode);
void set_dspark_linear_m32_split(int on);  // 1 (default) = two warps per n8 tile, 0 = one warp (A/B)
uint64_t dspark_linear_m32_launches();

void launch_gemv_batch_q6_g32(
    const __nv_bfloat16* x, const uint8_t* lo4, const uint8_t* hi2, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream);

void launch_gemv_batch_q8_g32(
    const __nv_bfloat16* x, const int8_t* codes, const __half* scales,
    __nv_bfloat16* out_bf16, float* out_fp32, int rows, int N, int K, cudaStream_t stream);

void launch_moe_nvfp4_w13_swiglu_verify(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream);

void launch_moe_nvfp4_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream);

void launch_moe_nf3_w13_swiglu_verify(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream);

void launch_moe_nf3_w2_verify(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream);

// kmoe kernels (perf/pw-kmoe): replace the FP32 MoE kernels of decode launches with 1..15 rows inside the four
// launch_moe_*_verify launchers above and inside the 1-row launch_moe_*_decode launchers, same output bits.
// INK4060_KMOE=<mask>: bit 0 NVFP4 W13, bit 1 NVFP4 W2, bit 2 NF3 W13, bit 3 NF3 W2, bit 4 the 1-row decode
// launchers (with the bit of the stage); default 31, 0 = reference kernels. set_kmoe_override: -1 = environment
// value. INK4060_REFERENCE_KERNELS=1 switches them off. Compute capability 8.9 only.
void set_kmoe_override(int mask);
uint64_t kmoe_launches();   // launches of a kmoe kernel (a graph capture counts once)
// Direct mode for the 1-row decode launchers (expert_ids = the pick list). false: not selected or the activation
// row is not 16-byte aligned or K is not a multiple of 8 or a dimension is not positive; nothing was launched and
// the caller uses its own kernel.
bool launch_kmoe_nvfp4_w13_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den, __nv_bfloat16* out, int top_k, int M, int K,
    float gate_cap, float up_cap, cudaStream_t stream);
bool launch_kmoe_nvfp4_w2_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den, __nv_bfloat16* scratch_w2, int top_k, int N, int K, cudaStream_t stream);
bool launch_kmoe_nf3_w13_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids, const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales,
    const float* outer, __nv_bfloat16* out, int top_k, int M, int K, float gate_cap, float up_cap, cudaStream_t stream);
bool launch_kmoe_nf3_w2_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales,
    const float* outer, __nv_bfloat16* scratch_w2, int top_k, int N, int K, cudaStream_t stream);

// Native Checkpoint MXFP8 (E4M3 codes + E8M0 group-32 scales) MoE Kernels (Decode, Verify, Prefill)
void launch_moe_mxfp8_w13_swiglu_decode(
    const __nv_bfloat16* x, const int32_t* expert_ids,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* out, int top_k, int M, int K, float gate_cap, float up_cap, cudaStream_t stream);

void launch_moe_mxfp8_w2_combine_decode(
    const __nv_bfloat16* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* scratch_w2, __nv_bfloat16* out, int top_k, int N, int K, cudaStream_t stream);

void launch_moe_mxfp8_w13_swiglu_prefill(
    const __nv_bfloat16* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    cudaStream_t stream);

void launch_moe_mxfp8_w2_prefill(
    const __nv_bfloat16* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    __nv_bfloat16* scratch_w2, int max_items, int N, int K, cudaStream_t stream);

// =============================================================================
// Inkling-2 Native Vision Encoder Kernels (PE-Lang ViT + 2D RoPE + 2x2 Merge Projector)
// =============================================================================
void launch_vision_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream);

void launch_vision_add_posemb_and_cls(
    const __nv_bfloat16* patch_emb,      // [N_patches, D]
    const __nv_bfloat16* class_emb,      // [D]
    const __nv_bfloat16* cls_pos_emb,    // [D]
    const __nv_bfloat16* pos_grid,       // [G * G, D]
    const int32_t* meta_rc,              // [T, 2] = (row, col), row < 0 for CLS
    __nv_bfloat16* out_x,                // [T, D] where T = 1 + N_patches
    int T, int D, int G, int Gh, int Gw,
    cudaStream_t stream);

void launch_vision_add_bias_bf16(
    __nv_bfloat16* x,                    // [T, N] in-place
    const __nv_bfloat16* bias,           // [N]
    int T, int N,
    cudaStream_t stream);

void launch_vision_rope2d_inplace(
    __nv_bfloat16* q,                    // [T, H * head_dim]
    __nv_bfloat16* k,                    // [T, H * head_dim]
    const int32_t* meta_rc,              // [T, 2] = (row, col), row < 0 for CLS (unrotated)
    int T, int H, int head_dim, float theta,
    cudaStream_t stream);

void launch_vision_bidir_attn_bf16(
    const __nv_bfloat16* q,              // [T, H * 64]
    const __nv_bfloat16* k,              // [T, H * 64]
    const __nv_bfloat16* v,              // [T, H * 64]
    __nv_bfloat16* out,                  // [T, H * 64]
    int T, int H, int head_dim,
    cudaStream_t stream);

void launch_vision_layerscale_residual_bf16(
    __nv_bfloat16* x,                    // [T, D] in/out
    const __nv_bfloat16* y,              // [T, D]
    const __nv_bfloat16* gamma,          // [D]
    int T, int D,
    cudaStream_t stream);

void launch_vision_gelu_bf16(
    __nv_bfloat16* x,
    int64_t count,
    cudaStream_t stream);

// =============================================================================
// perf/node-d10: small-kernel chain of a verify round and of a prefill chunk
// =============================================================================
// Fast paths, each bit-identical to the reference launch (or launch sequence) that it replaces.
// INK4060_D10=<bit mask> selects them at start (default: all; 0 = reference paths only);
// set_d10_override(mask) selects them at run time (-1 = back to the environment value); a captured CUDA graph keeps
// the selection of its capture. INK4060_REFERENCE_KERNELS=1 forces the reference paths. d10_launches(bit index)
// counts the launches of one fast path (a graph capture counts once, a replay does not count).
constexpr int kD10Rel = 1;       // bit index 0: rel table, 8 distances per thread (verify round and prefill)
constexpr int kD10Moe = 2;       // bit index 1: router top-k in one warp, MoE plan with prefix scans, combine with parallel pair rank
constexpr int kD10Ar = 4;        // bit index 2: AttnRes kernels with a fixed number of sources and queries
constexpr int kD10Fuse = 8;      // bit index 3: verify round: fused small-kernel launches (launch_ar_norm, launch_loop_ctrl_multi)
constexpr int kD10PfTc = 16;     // bit index 4: prefill: loop gate GEMMs with more columns staged per step
constexpr int kD10NumBits = 5;
void set_d10_override(int mask);
bool d10_on(int bit);
uint64_t d10_launches(int bit_index);
// Tail of a pre-attention or pre-MLP chain, per row: RMSNorm of each role, then up to 3 rowdots of norm outputs,
// then (pick != nullptr) the router top-k of the fp32 output of rowdot 0. Same arithmetic as launch_rms_norm_bf16
// (fp32 input), launch_rowdot_bf16 (rows <= 16; with rowdots the launch needs rows <= 16) and launch_moe_topk.
struct HeadTailArgs {
    const __nv_bfloat16* norm_w[3];   // RMSNorm weight of role r
    __nv_bfloat16* u[3];              // [rows, C] RMSNorm output of role r
    int n_dot;
    const __nv_bfloat16* dot_w[3];    // [dot_j, C]
    __nv_bfloat16* dot_out_bf16[3];   // [rows, dot_j] or nullptr
    float* dot_out_fp32[3];           // [rows, dot_j] or nullptr
    int dot_j[3];
    int dot_act[3];
    int dot_role[3];                  // the rowdot input is u[dot_role]
    const float* topk_bias;           // [dot_j[0]] or nullptr
    int32_t* pick;                    // [rows, top_k] or nullptr (no top-k)
    float* wts;                       // [rows, top_k]
    int top_k;
    float route_scale;
};

// AttnRes + tail in one launch: replaces launch_attn_res_ar + nq x launch_rms_norm_bf16 (+ rowdots, + top-k).
struct ArNormArgs {
    float* ar_out;                    // [nq, rows, C] or nullptr (the AttnRes rows are then not stored)
    HeadTailArgs t;                   // roles = nq
};
// Returns false (nothing launched) when the fast path is off or the shape is not supported.
bool launch_ar_norm(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16, const float* query,
    const ArNormArgs& a, int nq, int rows, int C, float eps, cudaStream_t stream);

// Loop controllers of 1..3 roles in 4 launches: message + norm/concat, gate down, gate up, tail. Replaces, per
// role, launch_loop_messages_role + launch_loop_gate (2..16 rows) + launch_rms_norm_bf16 (+ rowdots, + top-k).
// The buffers of different roles must not overlap; gated[r] may be h[r].
struct CtrlMultiArgs {
    const float* h[3];                // [rows, C] gate input
    const float* query[3];            // [C] message query
    float* msg[3];                    // [rows, C] scratch
    __nv_bfloat16* concat[3];         // [rows, 2C] scratch
    const __nv_bfloat16* down[3];
    const __nv_bfloat16* forget[3];
    const __nv_bfloat16* gain[3];
    __nv_bfloat16* zeta[3];           // [rows, rank] scratch
    float* gated[3];                  // [rows, C] gate output
    HeadTailArgs t;                   // t.norm_w[0] == nullptr: no tail launch
};
bool launch_loop_ctrl_multi(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1, const CtrlMultiArgs& a, int roles,
    int rows, int C, int rank, float eps, cudaStream_t stream);

// =============================================================================
// perf/node-speck: fused verify rounds of 17..32 rows (4 streams x 5..8 rows)
// =============================================================================
// Row class: while a VerifyRows32Scope is open on the calling thread, each launch of 17..kVerifyClassMaxRows rows
// uses kernels that give each row the output bits of the same row in a launch of 16 rows (launch_rowdot_bf16 and
// launch_loop_gate select tensor-core kernels with other bits above 16 rows without the scope; launch_ar_norm and
// launch_loop_ctrl_multi refuse more than 16 rows without it). Open the scope around the launches (or the graph
// capture) of a fused verify round; do not open it around prefill launches. Launches of <= 16 rows do not change.
// INK4060_SPECK=<bit mask> selects the paths at start (default: all); set_speck_override(mask) at run time (-1 =
// environment). INK4060_REFERENCE_KERNELS=1 turns the fast-path bits off, not the row class.
constexpr int kVerifyClassMaxRows = 32;
constexpr int kSpeckClass = 1;   // bit index 0: 16-row class kernels for 17..32 rows in the scope (off: diagnostic, other bits)
constexpr int kSpeckFuse = 2;    // bit index 1: launch_ar_norm (with rowdots) and launch_loop_ctrl_multi take 17..32 rows in the scope
constexpr int kSpeckDense = 4;   // bit index 2: dense Q6 kernel shapes for 17..32 rows in the scope (group, single, N > 16384)
constexpr int kSpeckNumBits = 3;
void set_speck_override(int mask);
bool speck_on(int bit);
uint64_t speck_launches(int bit_index);
struct VerifyRows32Scope {
    VerifyRows32Scope();
    ~VerifyRows32Scope();
    VerifyRows32Scope(const VerifyRows32Scope&) = delete;
    VerifyRows32Scope& operator=(const VerifyRows32Scope&) = delete;
};
bool verify_rows32_active();

// perf/node-p7a: loop controller of 1..3 roles of a prefill chunk (rows > 16, C = 2304, rank = 64) in one launch:
// one block per role and 16-row tile makes the message, the gate (down and up GEMM on tensor cores) and the RMSNorm
// of the gate output. Replaces, per role, launch_loop_messages_role + launch_loop_gate + launch_rms_norm_bf16
// (fp32 input) with the same output bits in u[r]. The message and the norm-concat input are not written.
// gated[r] (optional, one role per launch): the gate output [rows, C], may be h[r]. zeta[r] (optional, one role per
// launch): [rows, rank]. The u buffers of different roles must not overlap; no u buffer may overlap an input.
// Returns false (nothing launched) when the path is off or the shape is not supported: the caller then makes the
// reference launches. Switch: INK4060_CTRL_PF=0 (default on), set_ctrl_pf_override (-1 environment, 0 off, 1 on);
// off under INK4060_REFERENCE_KERNELS=1. Counter: ctrl_pf_launches().
struct CtrlPfArgs {
    const float* query[3];            // [C] message query of role r
    const float* h[3];                // [rows, C] gate input
    const __nv_bfloat16* down[3];     // [rank, 2C]
    const __nv_bfloat16* forget[3];   // [C, rank]
    const __nv_bfloat16* gain[3];     // [C, rank]
    const __nv_bfloat16* norm_w[3];   // [C] RMSNorm weight
    __nv_bfloat16* u[3];              // [rows, C] RMSNorm output
    float* gated[3];                  // [rows, C] gate output or nullptr
    __nv_bfloat16* zeta[3];           // [rows, rank] or nullptr
};
bool launch_loop_ctrl_prefill(
    const __nv_bfloat16* bank0, const __nv_bfloat16* bank1, const CtrlPfArgs& a, int roles,
    int rows, int C, int rank, float eps, cudaStream_t stream);
void set_ctrl_pf_override(int mode);
uint64_t ctrl_pf_launches();

// perf/node-p7a: the 8-distance rel table kernel without a stack frame, for a launch of one stream without verify
// meta (the prefill chunk). Part of bit 0 of INK4060_D10; INK4060_REL_NOSTACK=0 (default on) gives the kernel with
// the RelMultiArgs argument again. Same output bits.
void set_rel_nostack_override(int mode);
uint64_t rel_nostack_launches();

}  // namespace ink4060
