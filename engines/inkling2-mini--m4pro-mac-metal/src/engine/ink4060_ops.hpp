#pragma once

#include "cache/kv_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ink4060 {

// Portable 16-bit floating-point storage types (binary-identical to __nv_bfloat16 / __half / MSL bfloat / half).
using bf16_t = uint16_t;
using fp16_t = uint16_t;

// Portable 2-float vector (binary-identical to CUDA float2 / MSL float2).
struct DeviceFloat2 {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(DeviceFloat2) == 8, "DeviceFloat2 size check");

// Opaque GPU timing/sync event handle (cudaEvent_t on CUDA, MetalEvent* on Metal, nullptr on Stub).
struct DeviceEvent;
using DeviceEventHandle = DeviceEvent*;

namespace ops {

// =============================================================================
// Backend Factory & Device Introspection
// =============================================================================
std::shared_ptr<MemoryBackend> create_default_memory_backend();
bool query_device_memory(size_t& free_bytes, size_t& total_bytes);
std::string query_device_name();
bool is_unified_memory();
bool supports_graph_capture();

// =============================================================================
// Portable Device Memory, Stream, Event & Single-Encoder Batching Primitives
// =============================================================================
bool memcpy_h2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err = nullptr);
bool memcpy_d2h_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err = nullptr);
bool memcpy_d2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err = nullptr);
bool memcpy_d2h_sync(void* dst, const void* src, size_t bytes, std::string* err = nullptr);
bool memset_async(void* dst, int value, size_t bytes, DeviceStreamHandle stream, std::string* err = nullptr);
bool stream_sync(DeviceStreamHandle stream, std::string* err = nullptr);
bool check_last_error(const char* what, std::string* err = nullptr);
void* alloc_device(size_t bytes);
void free_device(void* ptr);

DeviceEventHandle event_create();
void event_destroy(DeviceEventHandle ev);
void event_record(DeviceEventHandle ev, DeviceStreamHandle stream);
void event_sync(DeviceEventHandle ev);
bool event_elapsed_ms(DeviceEventHandle ev0, DeviceEventHandle ev1, float& out_ms);

// Single-encoder dispatch batching hooks:
// On Metal, begin_step_batch() opens (or nests) a single MTLCommandBuffer + MTLComputeCommandEncoder
// across an entire 48-visit decode/verify/prefill/draft step; end_step_batch() closes & commits it.
// On CUDA and Stub, these are zero-overhead no-ops.
void begin_step_batch(DeviceStreamHandle stream);
void end_step_batch(DeviceStreamHandle stream);

struct ScopedStepBatch {
    DeviceStreamHandle stream = nullptr;
    explicit ScopedStepBatch(DeviceStreamHandle s) : stream(s) { begin_step_batch(stream); }
    ~ScopedStepBatch() { end_step_batch(stream); }
    ScopedStepBatch(const ScopedStepBatch&) = delete;
    ScopedStepBatch& operator=(const ScopedStepBatch&) = delete;
};

// =============================================================================
// Kernel Constants & Argument Structs (100% Backend-Agnostic)
// =============================================================================
constexpr int kAttnMaxSplits = 16;
constexpr int kDsparkBlockTokens = 16;

struct DecodeStepMeta {
    int32_t pos;      // 0-based position of current token
    int32_t seq_len;  // pos + 1
};

struct AttnResBlocks {
    const bf16_t* ptr[8];
};

static constexpr int kMaxMultiStreams = 8;

struct SconvMultiArgs {
    const bf16_t* x[kMaxMultiStreams];
    float* state[kMaxMultiStreams];
    const float* dyn[kMaxMultiStreams];
    const bf16_t* base[kMaxMultiStreams];
    float* resid[kMaxMultiStreams];
    bf16_t* out[kMaxMultiStreams];
    bf16_t* save[kMaxMultiStreams];
    int rows[kMaxMultiStreams];
};

struct RelMultiArgs {
    const DecodeStepMeta* meta[kMaxMultiStreams];
    int pos0[kMaxMultiStreams];
    int row_off[kMaxMultiStreams];
    int num_streams;
};

struct AttnLocalMultiArgs {
    const bf16_t* q_raw[kMaxMultiStreams];
    const bf16_t* rel_tab[kMaxMultiStreams];
    const bf16_t* sink[kMaxMultiStreams];
    const bf16_t* gate[kMaxMultiStreams];
    const uint8_t* ring[kMaxMultiStreams];
    const uint8_t* chunk[kMaxMultiStreams];
    bf16_t* out[kMaxMultiStreams];
    const DecodeStepMeta* meta[kMaxMultiStreams];
    int pos0[kMaxMultiStreams];
    int rows[kMaxMultiStreams];
};

struct HashJob4 {
    const void* p[4];
    size_t bytes[4];
};

// =============================================================================
// Step 3 MoE Decode & Dense GEMV & KV/Attention Kernels
// =============================================================================
void launch_moe_nvfp4_w13_swiglu_decode(
    const bf16_t* x,
    const int32_t* expert_ids,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    bf16_t* out,
    int top_k, int M, int K,
    float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nvfp4_w2_combine_decode(
    const bf16_t* act,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    bf16_t* scratch_w2,
    bf16_t* out,
    int top_k, int N, int K,
    DeviceStreamHandle stream);

void launch_moe_nf3_w13_swiglu_decode(
    const bf16_t* x,
    const int32_t* expert_ids,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    bf16_t* out,
    int top_k, int M, int K,
    float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nf3_w2_combine_decode(
    const bf16_t* act,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    bf16_t* scratch_w2,
    bf16_t* out,
    int top_k, int N, int K,
    DeviceStreamHandle stream);

void launch_gemv_q6_g32(
    const bf16_t* x,
    const uint8_t* lo4,
    const uint8_t* hi2,
    const fp16_t* scales,
    bf16_t* out_bf16,
    float* out_fp32,
    int N, int K,
    DeviceStreamHandle stream);

void launch_gemv_q8_g32(
    const bf16_t* x,
    const int8_t* codes,
    const fp16_t* scales,
    bf16_t* out_bf16,
    float* out_fp32,
    int N, int K,
    DeviceStreamHandle stream);

void launch_kv_write_paged_k8v4(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    int pos,
    int global_visit_idx,
    int num_global_visits,
    int kv_heads, int head_dim,
    float qk_clip, float eps,
    DeviceStreamHandle stream);

void launch_paged_attn_k8v4_decode(
    const bf16_t* q_raw,
    const bf16_t* q_scale,
    const bf16_t* rel_tab,
    const bf16_t* sink,
    const bf16_t* gate,
    const uint8_t* global_kv_slab,
    const int32_t* block_table,
    float* part_o,
    DeviceFloat2* part_ml,
    bf16_t* out,
    int seq_len,
    int global_visit_idx,
    int num_global_visits,
    int heads, int kv_heads, int head_dim, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream);

void launch_sconv_decode_step(
    const bf16_t* x,
    float* state,
    const bf16_t* w,
    const float* dyn_taps,
    bf16_t* out,
    int heads, int C,
    DeviceStreamHandle stream);

// =============================================================================
// Phase 4 Kernels: Full 48-Visit Loop Math, SWA-1024, Router, Batched Prefill
// =============================================================================
void launch_rms_norm_bf16(
    const bf16_t* in_bf16,
    const float* in_fp32,
    const bf16_t* w_bf16,
    bf16_t* out_bf16,
    int rows, int C, float eps,
    DeviceStreamHandle stream);

void launch_attn_res_ar(
    AttnResBlocks blocks,
    int n_blocks,
    const void* partial,
    int partial_bf16,
    const float* query,
    float* out_fp32,
    int nq, int rows, int C, float eps,
    DeviceStreamHandle stream);

void launch_loop_messages(
    const bf16_t* bank0,
    const bf16_t* bank1,
    const float* qm,
    const float* qkv,
    float* out_fp32,
    int rows, int core_layers, int C, float eps,
    DeviceStreamHandle stream);

void launch_loop_messages_role(
    const bf16_t* bank0,
    const bf16_t* bank1,
    const float* query_vec,
    float* out_fp32,
    int rows, int C, float eps,
    DeviceStreamHandle stream);

void launch_loop_gate(
    const float* h_fp32,
    const float* m_fp32,
    const bf16_t* down_bf16,
    const bf16_t* forget_bf16,
    const bf16_t* gain_bf16,
    bf16_t* zeta_bf16,
    float* out_fp32,
    int rows, int C, int rank, float eps,
    DeviceStreamHandle stream,
    bf16_t* norm_concat_2c_scratch = nullptr);

void launch_rowdot_bf16(
    const bf16_t* x,
    const bf16_t* W,
    bf16_t* out_bf16,
    float* out_fp32,
    int rows, int J, int C, int act_mode,
    DeviceStreamHandle stream);

void launch_moe_topk(
    const float* scores,
    const float* bias,
    int32_t* pick,
    float* wts,
    int rows, int E, int K, float route_scale,
    DeviceStreamHandle stream);

void launch_sconv_batch(
    const bf16_t* x,
    float* state,
    const bf16_t* w,
    const float* dyn_taps,
    const bf16_t* base,
    float* resid,
    bf16_t* out,
    int rows, int heads, int C, int mode,
    DeviceStreamHandle stream);

void launch_rel_table_decode_meta(
    const bf16_t* rel_raw,
    const bf16_t* rel_scale,
    const bf16_t* rel_proj,
    const DecodeStepMeta* d_meta,
    bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream);

void launch_rel_table_prefill(
    const bf16_t* rel_raw,
    const bf16_t* rel_scale,
    const bf16_t* rel_proj,
    int pos0,
    bf16_t* rel_tab,
    int rows, int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream,
    const DecodeStepMeta* d_meta = nullptr);

void launch_kv_write_paged_k8v4_decode_meta(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    const DecodeStepMeta* d_meta,
    int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream,
    uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0);

void launch_kv_write_paged_k8v4_prefill(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    int pos0, int rows,
    int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream,
    uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_kv_write_swa_k8v4_decode_meta(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta,
    int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0);

void launch_kv_write_swa_k8v4_prefill(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* swa_rings_vram,
    int pos0, int rows,
    int local_visit_idx, int window,
    int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0);

void launch_kv_write_linear_k8v4_prefill(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    uint8_t* linear_kv_buf,
    int rows, int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0);

void launch_swa_commit_chunk_k8v4(
    const uint8_t* linear_kv_buf,
    uint8_t* swa_rings_vram,
    int pos0, int rows,
    int local_visit_idx, int window, int kv_heads,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_paged_attn_k8v4_decode_meta(
    const bf16_t* q_raw,
    const bf16_t* q_scale,
    const bf16_t* rel_tab,
    const bf16_t* sink,
    const bf16_t* gate,
    const uint8_t* global_kv_slab,
    const int32_t* block_table,
    const DecodeStepMeta* d_meta,
    float* part_o,
    DeviceFloat2* part_ml,
    bf16_t* out,
    int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0);

void launch_swa_attn_k8v4_decode_meta(
    const bf16_t* q_raw,
    const bf16_t* q_scale,
    const bf16_t* rel_tab,
    const bf16_t* sink,
    const bf16_t* gate,
    const uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta,
    float* part_o,
    DeviceFloat2* part_ml,
    bf16_t* out,
    int local_visit_idx, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0);

void launch_attn_k8v4_prefill(
    const bf16_t* q_raw,
    const bf16_t* q_scale,
    const bf16_t* rel_tab,
    const bf16_t* sink,
    const bf16_t* gate,
    const uint8_t* kv_base,
    const int32_t* block_table,
    const uint8_t* swa_chunk_kv,
    bf16_t* out,
    int pos0, int rows,
    int is_global, int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_attn_k8v4_global_verify_split(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream,
    const uint8_t* host_kv_slab = nullptr, int32_t vram_blocks = 0, int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_gemm_q6_g32_prefill(
    const bf16_t* x,
    const uint8_t* lo4,
    const uint8_t* hi2,
    const fp16_t* scales,
    bf16_t* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    DeviceStreamHandle stream);

void launch_gemm_q8_g32_prefill(
    const bf16_t* x,
    const int8_t* codes,
    const fp16_t* scales,
    bf16_t* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    DeviceStreamHandle stream);

void launch_gemm_bf16_prefill(
    const bf16_t* x,
    const bf16_t* w,
    bf16_t* out_bf16,
    float* out_fp32,
    int rows, int N, int K,
    DeviceStreamHandle stream);

void launch_moe_plan(
    const int32_t* pick,
    int32_t* items,
    int32_t* members,
    int32_t* item_count,
    int rows, int top_k, int E, int tile,
    DeviceStreamHandle stream);

void launch_moe_nvfp4_w13_swiglu_prefill(
    const bf16_t* x,
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    bf16_t* act_out,
    int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nvfp4_w2_prefill(
    const bf16_t* act,
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint8_t* codes,
    const uint8_t* scales,
    const float* amax,
    const float* outer_den,
    bf16_t* scratch_w2,
    int max_items, int N, int K,
    DeviceStreamHandle stream);

void launch_sconv_multi(
    const SconvMultiArgs& a0, const SconvMultiArgs* a1,
    const bf16_t* w0, const bf16_t* w1,
    int num_streams, int heads, int C, int mode, DeviceStreamHandle stream);

void launch_rel_table_multi(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    const RelMultiArgs& a, int total_rows, bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream);

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const bf16_t* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, DeviceStreamHandle stream);

void report_moe_m16_kernel_attrs();
void launch_gpu_spin_us(int us, DeviceStreamHandle stream);
void launch_hash4(const HashJob4& j, int n, unsigned long long* out, DeviceStreamHandle stream);

void launch_moe_nvfp4_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nvfp4_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream);

void launch_moe_nf3_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nf3_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream);

void launch_moe_nf3_w13_swiglu_prefill(
    const bf16_t* x,
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    bf16_t* act_out,
    int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_nf3_w2_prefill(
    const bf16_t* act,
    const int32_t* items,
    const int32_t* item_count,
    const int32_t* members,
    const uint32_t* lo2,
    const uint32_t* hi1,
    const uint8_t* scales,
    const float* outer,
    bf16_t* scratch_w2,
    int max_items, int N, int K,
    DeviceStreamHandle stream);

void launch_moe_combine_batch(
    const bf16_t* scratch_w2,
    const int32_t* pick,
    const float* wts,
    bf16_t* out,
    int rows, int top_k, int N,
    DeviceStreamHandle stream);

void launch_softcap_fp32(float* x, int64_t n, float cap, DeviceStreamHandle stream);
void launch_top1_fp32(const float* x, int64_t stride, int n, int rows,
                      float* out_val, int32_t* out_id, DeviceStreamHandle stream);

// =============================================================================
// Phase 5 Kernels: Rewind & DSpark Block-8 Drafter
// =============================================================================
void launch_swa_backup_slots(
    const uint8_t* swa_rings_vram,
    uint8_t* backup_buf,
    int pos0, int count,
    int num_local_visits, int window, int kv_heads,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0,
    const DecodeStepMeta* d_meta = nullptr);

void launch_swa_restore_slots(
    const uint8_t* backup_buf,
    uint8_t* swa_rings_vram,
    int pos0, int accepted, int count,
    int num_local_visits, int window, int kv_heads,
    DeviceStreamHandle stream,
    int kv_is_k4v4 = 0);

void launch_sconv_rewind_from_history(
    float* conv_state_vram,
    const float* conv_backup_vram,
    const bf16_t* saved_x,
    int accepted, int max_count,
    int num_visits, int C, int kv_width,
    DeviceStreamHandle stream);

void launch_dspark_scatter_tap(
    const bf16_t* src_bf16,
    bf16_t* dst_taps,
    int rows, int tap_idx, int num_taps, int C,
    DeviceStreamHandle stream);

void launch_dspark_mix_rmsnorm(
    const bf16_t* targets,
    const float* alpha,
    const bf16_t* weight,
    bf16_t* out,
    int rows, int num_taps, int C, float eps,
    DeviceStreamHandle stream);

void launch_dspark_qk_norm_rope(
    bf16_t* q_bf16,
    bf16_t* k_bf16,
    const bf16_t* q_norm_w,
    const bf16_t* k_norm_w,
    int pos0, int rows,
    int num_q_heads, int num_kv_heads, int head_dim,
    float rope_theta, float eps,
    DeviceStreamHandle stream,
    const DecodeStepMeta* d_meta = nullptr);

void launch_dspark_add_rmsnorm(
    const bf16_t* x,
    bf16_t* residual,
    const bf16_t* norm_w,
    bf16_t* out,
    int rows, int C, float eps,
    DeviceStreamHandle stream);

void launch_dspark_silu_mul(
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    int64_t n_elems,
    DeviceStreamHandle stream);

void launch_dspark_kv_write_local_bf16(
    const bf16_t* k_bf16,
    const bf16_t* v_bf16,
    bf16_t* local_ring,
    int pos0, int rows, int local_idx, int window, int kv_heads, int head_dim,
    DeviceStreamHandle stream);

void launch_dspark_kv_write_global_q8(
    const bf16_t* k_bf16,
    const bf16_t* v_bf16,
    uint8_t* global_kv_slab,
    const int32_t* block_table,
    int rel_pos0, int rows, int kv_heads, int head_dim,
    DeviceStreamHandle stream);

void launch_dspark_block_attn(
    const bf16_t* q_bf16,
    const bf16_t* blk_k,
    const bf16_t* blk_v,
    const void* ctx_kv_base,
    const int32_t* block_table,
    float* part_o,
    DeviceFloat2* part_ml,
    bf16_t* out_bf16,
    int ctx_start, int pos0, int block_size,
    int is_local, int local_idx, int window,
    int heads, int kv_heads,
    DeviceStreamHandle stream,
    const DecodeStepMeta* d_meta = nullptr);

void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const fp16_t* sc,
    bf16_t* out_bf16,
    int row_start, int num_rows, int K,
    DeviceStreamHandle stream);

void launch_dspark_dequant_q8_rows(
    const int8_t* codes, const fp16_t* sc,
    bf16_t* out_bf16,
    int row_start, int num_rows, int K,
    DeviceStreamHandle stream);

void launch_dspark_quant_fp32_to_q8_rows(
    const float* in_fp32,
    int8_t* out_codes, fp16_t* out_sc,
    int row_start, int num_rows, int K,
    DeviceStreamHandle stream);

void launch_dspark_transpose_bf16(
    const bf16_t* in, bf16_t* out,
    int rows, int cols, DeviceStreamHandle stream);

void launch_dspark_split_rnn_proj_q8(
    const int8_t* codes, const fp16_t* sc,
    bf16_t* out_w_state,
    bf16_t* out_w_ctx,
    int out_rows, int two_r, int two_c,
    DeviceStreamHandle stream);

void launch_dspark_build_markov_ctx_inputs(
    const bf16_t* hidden,
    const bf16_t* f_rnn,
    bf16_t* out_concat,
    int n_spec, int C, DeviceStreamHandle stream);

void launch_dspark_add_bias_bf16_to_fp32(
    float* x, const bf16_t* bias,
    int rows, int cols, DeviceStreamHandle stream);

void launch_dspark_markov_w1_lookup(
    const int8_t* w1_codes, const fp16_t* w1_sc,
    const bf16_t* w1_bf16,
    int32_t token_id, int vocab_size, int rank,
    bf16_t* out_vec,
    DeviceStreamHandle stream,
    const int32_t* d_token_id = nullptr);

void launch_dspark_markov_gate(
    const float* raw_step,
    const float* ctx_step,
    bf16_t* state_io,
    bf16_t* latent_out,
    int rank, DeviceStreamHandle stream);

void launch_dspark_add_softcap_fp32(
    const float* base_logits,
    const float* step_bias,
    const float* fold_bias,
    float* out_logits,
    int vocab, float softcap,
    DeviceStreamHandle stream);

void launch_dspark_markov_q8_top1(
    const bf16_t* latent,
    const int8_t* fold_codes,
    const fp16_t* fold_sc,
    const float* base_logits,
    const float* fold_bias,
    float* scratch_part_vals,
    int32_t* scratch_part_ids,
    int32_t* out_top1_id,
    int vocab, int rank, float softcap,
    DeviceStreamHandle stream);

void launch_dspark_markov_q8_pair_top1(
    const bf16_t* latentA,
    const bf16_t* latentB,
    const int8_t* fold_codes,
    const fp16_t* fold_sc,
    const float* base_logitsA,
    const float* base_logitsB,
    const float* fold_bias,
    float* scratch_part_valsA,
    int32_t* scratch_part_idsA,
    float* scratch_part_valsB,
    int32_t* scratch_part_idsB,
    int32_t* out_top1_idA,
    int32_t* out_top1_idB,
    int vocab, int rank, float softcap,
    DeviceStreamHandle stream);

void launch_dspark_markov_q8_multi_top1(
    int n_streams,
    const bf16_t* latent0,
    const bf16_t* latent1,
    const bf16_t* latent2,
    const bf16_t* latent3,
    const int8_t* fold_codes,
    const fp16_t* fold_sc,
    const float* base_logits0,
    const float* base_logits1,
    const float* base_logits2,
    const float* base_logits3,
    const float* fold_bias,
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
    DeviceStreamHandle stream);

void launch_gemv_batch_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream);

void launch_gemv_batch_q8_g32(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream);

void launch_moe_nvfp4_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, DeviceStreamHandle stream);

void launch_moe_nvfp4_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream);

void launch_moe_nf3_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K,
    float gate_cap, float up_cap, DeviceStreamHandle stream);

void launch_moe_nf3_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream);

void launch_moe_mxfp8_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids,
    const uint8_t* codes, const uint8_t* scales,
    bf16_t* out, int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream);

void launch_moe_mxfp8_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K, DeviceStreamHandle stream);

void launch_moe_mxfp8_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream);

void launch_moe_mxfp8_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream);

// =============================================================================
// Vision Encoder Kernels (PE-Lang ViT + 2D RoPE + 2x2 Merge Projector)
// =============================================================================
void launch_vision_layernorm_bf16(
    const bf16_t* x,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* out,
    int T, int D, float eps,
    DeviceStreamHandle stream);

void launch_vision_add_posemb_and_cls(
    const bf16_t* patch_emb,
    const bf16_t* class_emb,
    const bf16_t* cls_pos_emb,
    const bf16_t* pos_grid,
    const int32_t* meta_rc,
    bf16_t* out_x,
    int T, int D, int G, int Gh, int Gw,
    DeviceStreamHandle stream);

void launch_vision_add_bias_bf16(
    bf16_t* x,
    const bf16_t* bias,
    int T, int N,
    DeviceStreamHandle stream);

void launch_vision_rope2d_inplace(
    bf16_t* q,
    bf16_t* k,
    const int32_t* meta_rc,
    int T, int H, int head_dim, float theta,
    DeviceStreamHandle stream);

void launch_vision_bidir_attn_bf16(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    int T, int H, int head_dim,
    DeviceStreamHandle stream);

void launch_vision_layerscale_residual_bf16(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* gamma,
    int T, int D,
    DeviceStreamHandle stream);

void launch_vision_gelu_bf16(
    bf16_t* x,
    int64_t count,
    DeviceStreamHandle stream);

#if defined(INK4060_BACKEND_METAL)
// =============================================================================
// Pass 11 Metal Fused Ops (zero CUDA impact, strict IEEE-754 parity)
// =============================================================================
struct FusedQ6Proj {
    const uint8_t* lo4 = nullptr;
    const uint8_t* hi2 = nullptr;
    const fp16_t* scales = nullptr;
    bf16_t* out_bf16 = nullptr;
    int N = 0;
};

// 1. Fused AttnRes + RMSNorm -> BF16 (nq = 1 or 3; supports query == nullptr for layer 0)
void launch_attn_res_ar_norm(
    const AttnResBlocks& blocks,
    int n_blocks,
    const void* partial,
    int partial_is_bf16,
    const float* query,
    const bf16_t* norm_w0,
    const bf16_t* norm_w1,
    const bf16_t* norm_w2,
    bf16_t* out0_bf16,
    bf16_t* out1_bf16,
    bf16_t* out2_bf16,
    int nq,
    int rows,
    int C,
    float eps,
    DeviceStreamHandle stream);

// 2a. Fused Loop Gate + RMSNorm -> BF16 (single role, e.g. ctrl_mlp; gated_tmp_fp32 used on wide-grid path)
void launch_loop_gate_norm(
    const float* h_fp32,
    const float* m_fp32,
    const bf16_t* down_bf16,
    const bf16_t* forget_bf16,
    const bf16_t* gain_bf16,
    const bf16_t* norm_w_bf16,
    bf16_t* zeta_bf16,
    float* gated_tmp_fp32,
    bf16_t* out_bf16,
    int rows,
    int C,
    int rank,
    float eps,
    DeviceStreamHandle stream,
    bf16_t* norm_concat_2c_scratch = nullptr);

// 2b. 3-Role Batched Loop Controllers (Q/K/V messages + down + up + norm in 4 dispatches vs 12!)
// msg_3rc_scratch needs >= 3*rows*C floats, gated_3rc_scratch needs >= 3*rows*C floats,
// zeta_3rr_scratch needs >= 3*rows*rank bf16_t (all fit in existing scratch when 3*rows <= max_rows).
void launch_loop_ctrl_qkv_norm(
    const bf16_t* bank0,
    const bf16_t* bank1,
    const float* q0, const float* q1, const float* q2,
    const float* h0, const float* h1, const float* h2,
    const bf16_t* down0, const bf16_t* down1, const bf16_t* down2,
    const bf16_t* forget0, const bf16_t* forget1, const bf16_t* forget2,
    const bf16_t* gain0, const bf16_t* gain1, const bf16_t* gain2,
    const bf16_t* norm_w0, const bf16_t* norm_w1, const bf16_t* norm_w2,
    float* msg_3rc_scratch,
    bf16_t* zeta_3rr_scratch,
    float* gated_3rc_scratch,
    bf16_t* out0_bf16, bf16_t* out1_bf16, bf16_t* out2_bf16,
    int rows,
    int C,
    int rank,
    float eps,
    DeviceStreamHandle stream,
    bf16_t* norm_concat_2c_scratch = nullptr);

// 3a. Fused MoE Combine (ascending-expert-ID order) + MLP ShortConv (mode 2) + optional save (1 stream, rows <= 16)
void launch_moe_combine_sconv(
    const bf16_t* scratch_w2,
    const int32_t* pick,
    const float* wts,
    float* state,
    const bf16_t* w,
    const float* resid,
    bf16_t* out,
    bf16_t* save,
    int rows,
    int top_k,
    int C,
    DeviceStreamHandle stream);

// 3b. Fused MoE Combine + MLP ShortConv (mode 2) + optional save across 1..8 streams in ONE dispatch!
struct MoeCombineSconvMultiArgs {
    int row_offs[kMaxMultiStreams] = {};
    int counts[kMaxMultiStreams] = {};
    float* state[kMaxMultiStreams] = {};
    bf16_t* save[kMaxMultiStreams] = {};  // streams 0..3
};

void launch_moe_combine_sconv_multi(
    const bf16_t* scratch_w2,
    const int32_t* pick,
    const float* wts,
    const bf16_t* w,
    const float* resid,
    bf16_t* out,
    const MoeCombineSconvMultiArgs& a,
    int num_streams,
    int top_k,
    int C,
    DeviceStreamHandle stream);

// 4. Fused Router BF16 + Sigmoid + Bias + Top-K (E <= 128; automatically picks fastest Metal path per rows)
void launch_router_topk_bf16(
    const bf16_t* x,
    const bf16_t* W,
    const float* bias,
    float* scores_scratch,
    int32_t* pick,
    float* wts,
    int rows,
    int E,
    int C,
    int K,
    float route_scale,
    DeviceStreamHandle stream);

// 5. Multi-Pointer Zero-Repack Fused Q6 in_proj (2..5 projections sharing x in ONE dispatch for rows <= 12!)
void launch_gemv_q6_fused_inproj(
    const bf16_t* x,
    const FusedQ6Proj* projs,
    int num_projs,
    int rows,
    int K,
    DeviceStreamHandle stream);

// 5b. Pass 14C: 3-Input Unified 5-Way Fused Q6 in_proj (x_q, x_k, x_v with per-proj x_idx in {0,1,2}!)
// Collapses ALL 5 projections (Q, K, V, Rel, Gate) into ONE dispatch even when uk != uq or uv != uq!
void launch_gemv_q6_fused_inproj_3x(
    const bf16_t* x_q,
    const bf16_t* x_k,
    const bf16_t* x_v,
    const FusedQ6Proj* projs,
    const int* x_idx,
    int num_projs,
    int rows,
    int K,
    DeviceStreamHandle stream);

// 6. Single-stream ShortConv with fused pre-conv save (eliminates 192 serial memcpy_d2d_async on 1-way verify!)
void launch_sconv_batch_save(
    const bf16_t* x,
    float* state,
    const bf16_t* w,
    const float* dyn_taps,
    const bf16_t* base,
    float* resid,
    bf16_t* out,
    bf16_t* save,
    int rows,
    int heads,
    int C,
    int mode,
    DeviceStreamHandle stream);

// 7. Pass 14A: Single-dispatch multi-stream Global paged attention (1..8 streams in 1 dispatch + 0..1 merge!)
struct AttnGlobalMultiArgs {
    const bf16_t* q_raw[kMaxMultiStreams] = {};
    const bf16_t* rel_tab[kMaxMultiStreams] = {};
    const bf16_t* sink[kMaxMultiStreams] = {};
    const bf16_t* gate[kMaxMultiStreams] = {};
    const int32_t* block_table[kMaxMultiStreams] = {};
    bf16_t* out[kMaxMultiStreams] = {};
    const DecodeStepMeta* meta[kMaxMultiStreams] = {};
    int pos0[kMaxMultiStreams] = {};
    int rows[kMaxMultiStreams] = {};
};

void launch_attn_global_multi_decode1(
    const AttnGlobalMultiArgs& a,
    int num_streams,
    const bf16_t* q_scale,
    const uint8_t* global_kv_slab,
    float* part_o,
    DeviceFloat2* part_ml,
    int global_visit_idx,
    int num_global_visits,
    int heads,
    int kv_heads,
    int rel_extent,
    float qk_clip,
    float floor_pos,
    float alpha,
    DeviceStreamHandle stream,
    const uint8_t* host_kv_slab = nullptr,
    int32_t vram_blocks = 0,
    int kv_is_k4v4 = 0);

// 8. Pass 14D: Fused K+V ShortConv (mode=0) + KV-Write (Local SWA or Global Paged, rows==1, 0 bit_diffs!)
// Collapses 3 dispatches (k_sconv + v_sconv + kv_write) into 1 dispatch on all 48 visits (-96 dispatches/step)!
void launch_sconv_kv_write_decode1(
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    float* k_state,
    float* v_state,
    const bf16_t* k_w,
    const bf16_t* v_w,
    const float* k_dyn,
    const float* v_dyn,
    uint8_t* kv_slab,
    const int32_t* block_table,
    const DecodeStepMeta* d_meta,
    int pos0,
    int is_global,
    int visit_idx,
    int num_global_visits,
    int window,
    int kv_heads,
    float qk_clip,
    float eps,
    DeviceStreamHandle stream,
    uint8_t* host_kv_slab = nullptr,
    int32_t vram_blocks = 0,
    int kv_is_k4v4 = 0);

// 8b. Pass 15: Multi-Stream Fused K+V ShortConv + KV-Write (1..8 streams in ONE dispatch!)
//     Collapses 6..10 launches/visit (sconv_multi + linear_kv_write + 4..8 kv_write/swa_commit) into 1!
struct SconvKvWriteMultiArgs {
    const bf16_t* k_raw[kMaxMultiStreams] = {};
    const bf16_t* v_raw[kMaxMultiStreams] = {};
    float* k_state[kMaxMultiStreams] = {};
    float* v_state[kMaxMultiStreams] = {};
    const float* k_dyn[kMaxMultiStreams] = {};
    const float* v_dyn[kMaxMultiStreams] = {};
    uint8_t* swa_ring[kMaxMultiStreams] = {};       // used when is_global == 0
    const int32_t* block_table[kMaxMultiStreams] = {};  // used when is_global != 0
    const DecodeStepMeta* meta[kMaxMultiStreams] = {};
    int pos0[kMaxMultiStreams] = {};
};

void launch_sconv_kv_write_multi_decode1(
    const SconvKvWriteMultiArgs& a,
    int num_streams,
    const bf16_t* k_w,
    const bf16_t* v_w,
    uint8_t* global_kv_slab,
    int is_global,
    int visit_idx,
    int num_global_visits,
    int window,
    int kv_heads,
    float qk_clip,
    float eps,
    DeviceStreamHandle stream,
    uint8_t* host_kv_slab = nullptr,
    int32_t vram_blocks = 0,
    int kv_is_k4v4 = 0);

// 9. Pass 14D: GPU Direct Embed Gather from storageModeShared HostEmbed (zero CPU memcpy + H2D!)
// Pass either d_token_ids != nullptr (device int32_t[rows]) OR d_token_ids == nullptr with single_token_id (rows == 1).
void launch_embed_gather_bf16(
    const bf16_t* embed_table,
    const int32_t* d_token_ids,
    int32_t single_token_id,
    bf16_t* out_bf16,
    int rows,
    int C,
    int vocab_size,
    DeviceStreamHandle stream);
#endif

}  // namespace ops

// Re-export key constants into ink4060 namespace for source compatibility.
using ops::kAttnMaxSplits;
using ops::kDsparkBlockTokens;

}  // namespace ink4060
