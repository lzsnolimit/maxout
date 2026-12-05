#include "engine/ink4060_ops.hpp"
#include "cache/cuda_backend.hpp"
#include "kernels/ink4060_kernels.cuh"

#include <cuda_runtime.h>
#include <cstdio>

namespace ink4060::ops {

namespace {

inline cudaStream_t to_cu(DeviceStreamHandle s) { return reinterpret_cast<cudaStream_t>(s); }
inline cudaEvent_t to_ev(DeviceEventHandle e) { return reinterpret_cast<cudaEvent_t>(e); }
inline const __nv_bfloat16* to_cbf16(const bf16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }
inline __nv_bfloat16* to_bf16(bf16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }
inline const __half* to_cfp16(const fp16_t* p) { return reinterpret_cast<const __half*>(p); }
inline __half* to_fp16(fp16_t* p) { return reinterpret_cast<__half*>(p); }
inline float2* to_f2(DeviceFloat2* p) { return reinterpret_cast<float2*>(p); }
inline const ink4060::DecodeStepMeta* to_meta(const DecodeStepMeta* p) {
    return reinterpret_cast<const ink4060::DecodeStepMeta*>(p);
}

inline bool check_cu(cudaError_t ce, const char* what, std::string* err) {
    if (ce == cudaSuccess) return true;
    if (err) *err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

inline ink4060::SconvMultiArgs to_cu_sconv(const SconvMultiArgs& a) {
    ink4060::SconvMultiArgs out{};
    for (int i = 0; i < 4; ++i) {
        out.x[i] = to_cbf16(a.x[i]);
        out.state[i] = a.state[i];
        out.dyn[i] = a.dyn[i];
        out.base[i] = to_cbf16(a.base[i]);
        out.resid[i] = a.resid[i];
        out.out[i] = to_bf16(a.out[i]);
        out.save[i] = to_bf16(a.save[i]);
        out.rows[i] = a.rows[i];
    }
    return out;
}

inline ink4060::RelMultiArgs to_cu_rel(const RelMultiArgs& a) {
    ink4060::RelMultiArgs out{};
    for (int i = 0; i < 4; ++i) {
        out.meta[i] = to_meta(a.meta[i]);
        out.pos0[i] = a.pos0[i];
        out.row_off[i] = a.row_off[i];
    }
    out.num_streams = a.num_streams;
    return out;
}

inline ink4060::AttnLocalMultiArgs to_cu_attn_local(const AttnLocalMultiArgs& a) {
    ink4060::AttnLocalMultiArgs out{};
    for (int i = 0; i < 4; ++i) {
        out.q_raw[i] = to_cbf16(a.q_raw[i]);
        out.rel_tab[i] = to_cbf16(a.rel_tab[i]);
        out.sink[i] = to_cbf16(a.sink[i]);
        out.gate[i] = to_cbf16(a.gate[i]);
        out.ring[i] = a.ring[i];
        out.chunk[i] = a.chunk[i];
        out.out[i] = to_bf16(a.out[i]);
        out.meta[i] = to_meta(a.meta[i]);
        out.pos0[i] = a.pos0[i];
        out.rows[i] = a.rows[i];
    }
    return out;
}

}  // namespace

std::shared_ptr<MemoryBackend> create_default_memory_backend() {
    return std::make_shared<CudaMemoryBackend>();
}

bool query_device_memory(size_t& free_bytes, size_t& total_bytes) {
    return cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
}

std::string query_device_name() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
        return std::string(buf);
    }
    return "CUDA GPU";
}

bool is_unified_memory() { return false; }
bool supports_graph_capture() { return true; }

bool memcpy_h2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    if (bytes == 0) return true;
    return check_cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, to_cu(stream)), "cudaMemcpyAsync(H2D)", err);
}

bool memcpy_d2h_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    if (bytes == 0) return true;
    return check_cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, to_cu(stream)), "cudaMemcpyAsync(D2H)", err);
}

bool memcpy_d2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    if (bytes == 0) return true;
    return check_cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, to_cu(stream)), "cudaMemcpyAsync(D2D)", err);
}

bool memcpy_d2h_sync(void* dst, const void* src, size_t bytes, std::string* err) {
    if (bytes == 0) return true;
    return check_cu(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)", err);
}

bool memset_async(void* dst, int value, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    if (bytes == 0) return true;
    return check_cu(cudaMemsetAsync(dst, value, bytes, to_cu(stream)), "cudaMemsetAsync", err);
}

bool stream_sync(DeviceStreamHandle stream, std::string* err) {
    return check_cu(cudaStreamSynchronize(to_cu(stream)), "cudaStreamSynchronize", err);
}

bool check_last_error(const char* what, std::string* err) {
    return check_cu(cudaGetLastError(), what, err);
}

void* alloc_device(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    return p;
}

void free_device(void* ptr) {
    if (ptr) cudaFree(ptr);
}

DeviceEventHandle event_create() {
    cudaEvent_t e = nullptr;
    if (cudaEventCreate(&e) != cudaSuccess) return nullptr;
    return reinterpret_cast<DeviceEventHandle>(e);
}

void event_destroy(DeviceEventHandle ev) {
    if (ev) cudaEventDestroy(to_ev(ev));
}

void event_record(DeviceEventHandle ev, DeviceStreamHandle stream) {
    if (ev) cudaEventRecord(to_ev(ev), to_cu(stream));
}

void event_sync(DeviceEventHandle ev) {
    if (ev) cudaEventSynchronize(to_ev(ev));
}

bool event_elapsed_ms(DeviceEventHandle ev0, DeviceEventHandle ev1, float& out_ms) {
    if (!ev0 || !ev1) return false;
    return cudaEventElapsedTime(&out_ms, to_ev(ev0), to_ev(ev1)) == cudaSuccess;
}

void begin_step_batch(DeviceStreamHandle) {}
void end_step_batch(DeviceStreamHandle) {}

// =============================================================================
// Kernel Launch Forwarders
// =============================================================================
void launch_moe_nvfp4_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den, bf16_t* out,
    int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w13_swiglu_decode(
        to_cbf16(x), expert_ids, codes, scales, amax, outer_den, to_bf16(out),
        top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nvfp4_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w2_combine_decode(
        to_cbf16(act), expert_ids, expert_weights, codes, scales, amax, outer_den,
        to_bf16(scratch_w2), to_bf16(out), top_k, N, K, to_cu(stream));
}

void launch_moe_nf3_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids, const uint32_t* lo2, const uint32_t* hi1,
    const uint8_t* scales, const float* outer, bf16_t* out,
    int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w13_swiglu_decode(
        to_cbf16(x), expert_ids, lo2, hi1, scales, outer, to_bf16(out),
        top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nf3_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w2_combine_decode(
        to_cbf16(act), expert_ids, expert_weights, lo2, hi1, scales, outer,
        to_bf16(scratch_w2), to_bf16(out), top_k, N, K, to_cu(stream));
}

void launch_gemv_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemv_q6_g32(to_cbf16(x), lo4, hi2, to_cfp16(scales), to_bf16(out_bf16), out_fp32, N, K, to_cu(stream));
}

void launch_gemv_q8_g32(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemv_q8_g32(to_cbf16(x), codes, to_cfp16(scales), to_bf16(out_bf16), out_fp32, N, K, to_cu(stream));
}

void launch_kv_write_paged_k8v4(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    int pos, int global_visit_idx, int num_global_visits, int kv_heads, int head_dim,
    float qk_clip, float eps, DeviceStreamHandle stream) {
    ink4060::launch_kv_write_paged_k8v4(
        to_cbf16(k_raw), to_cbf16(v_raw), global_kv_slab, block_table,
        pos, global_visit_idx, num_global_visits, kv_heads, head_dim, qk_clip, eps, to_cu(stream));
}

void launch_paged_attn_k8v4_decode(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab, const bf16_t* sink, const bf16_t* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int seq_len, int global_visit_idx, int num_global_visits, int heads, int kv_heads, int head_dim, int rel_extent,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream) {
    ink4060::launch_paged_attn_k8v4_decode(
        to_cbf16(q_raw), to_cbf16(q_scale), to_cbf16(rel_tab), to_cbf16(sink), to_cbf16(gate),
        global_kv_slab, block_table, part_o, to_f2(part_ml), to_bf16(out),
        seq_len, global_visit_idx, num_global_visits, heads, kv_heads, head_dim, rel_extent,
        qk_clip, floor_pos, alpha, to_cu(stream));
}

void launch_sconv_decode_step(
    const bf16_t* x, float* state, const bf16_t* w, const float* dyn_taps,
    bf16_t* out, int heads, int C, DeviceStreamHandle stream) {
    ink4060::launch_sconv_decode_step(to_cbf16(x), state, to_cbf16(w), dyn_taps, to_bf16(out), heads, C, to_cu(stream));
}

void launch_rms_norm_bf16(
    const bf16_t* in_bf16, const float* in_fp32, const bf16_t* w_bf16, bf16_t* out_bf16,
    int rows, int C, float eps, DeviceStreamHandle stream) {
    ink4060::launch_rms_norm_bf16(to_cbf16(in_bf16), in_fp32, to_cbf16(w_bf16), to_bf16(out_bf16), rows, C, eps, to_cu(stream));
}

void launch_attn_res_ar(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16,
    const float* query, float* out_fp32, int nq, int rows, int C, float eps, DeviceStreamHandle stream) {
    ink4060::AttnResBlocks cb{};
    for (int i = 0; i < 8; ++i) cb.ptr[i] = to_cbf16(blocks.ptr[i]);
    ink4060::launch_attn_res_ar(cb, n_blocks, partial, partial_bf16, query, out_fp32, nq, rows, C, eps, to_cu(stream));
}

void launch_loop_messages(
    const bf16_t* bank0, const bf16_t* bank1, const float* qm, const float* qkv,
    float* out_fp32, int rows, int core_layers, int C, float eps, DeviceStreamHandle stream) {
    ink4060::launch_loop_messages(to_cbf16(bank0), to_cbf16(bank1), qm, qkv, out_fp32, rows, core_layers, C, eps, to_cu(stream));
}

void launch_loop_messages_role(
    const bf16_t* bank0, const bf16_t* bank1, const float* query_vec,
    float* out_fp32, int rows, int C, float eps, DeviceStreamHandle stream) {
    ink4060::launch_loop_messages_role(to_cbf16(bank0), to_cbf16(bank1), query_vec, out_fp32, rows, C, eps, to_cu(stream));
}

void launch_loop_gate(
    const float* h_fp32, const float* m_fp32,
    const bf16_t* down_bf16, const bf16_t* forget_bf16, const bf16_t* gain_bf16,
    bf16_t* zeta_bf16, float* out_fp32, int rows, int C, int rank, float eps,
    DeviceStreamHandle stream, bf16_t* norm_concat_2c_scratch) {
    ink4060::launch_loop_gate(
        h_fp32, m_fp32, to_cbf16(down_bf16), to_cbf16(forget_bf16), to_cbf16(gain_bf16),
        to_bf16(zeta_bf16), out_fp32, rows, C, rank, eps, to_cu(stream), to_bf16(norm_concat_2c_scratch));
}

void launch_rowdot_bf16(
    const bf16_t* x, const bf16_t* W, bf16_t* out_bf16, float* out_fp32,
    int rows, int J, int C, int act_mode, DeviceStreamHandle stream) {
    ink4060::launch_rowdot_bf16(to_cbf16(x), to_cbf16(W), to_bf16(out_bf16), out_fp32, rows, J, C, act_mode, to_cu(stream));
}

void launch_moe_topk(
    const float* scores, const float* bias, int32_t* pick, float* wts,
    int rows, int E, int K, float route_scale, DeviceStreamHandle stream) {
    ink4060::launch_moe_topk(scores, bias, pick, wts, rows, E, K, route_scale, to_cu(stream));
}

void launch_sconv_batch(
    const bf16_t* x, float* state, const bf16_t* w, const float* dyn_taps,
    const bf16_t* base, float* resid, bf16_t* out,
    int rows, int heads, int C, int mode, DeviceStreamHandle stream) {
    ink4060::launch_sconv_batch(
        to_cbf16(x), state, to_cbf16(w), dyn_taps, to_cbf16(base), resid, to_bf16(out),
        rows, heads, C, mode, to_cu(stream));
}

void launch_rel_table_decode_meta(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    const DecodeStepMeta* d_meta, bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream) {
    ink4060::launch_rel_table_decode_meta(
        to_cbf16(rel_raw), to_cbf16(rel_scale), to_cbf16(rel_proj), to_meta(d_meta), to_bf16(rel_tab),
        heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha, to_cu(stream));
}

void launch_rel_table_prefill(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    int pos0, bf16_t* rel_tab, int rows, int heads, int d_rel, int rel_extent,
    int is_global, float rel_clip, float floor_pos, float alpha, DeviceStreamHandle stream,
    const DecodeStepMeta* d_meta) {
    ink4060::launch_rel_table_prefill(
        to_cbf16(rel_raw), to_cbf16(rel_scale), to_cbf16(rel_proj), pos0, to_bf16(rel_tab),
        rows, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha, to_cu(stream), to_meta(d_meta));
}

void launch_kv_write_paged_k8v4_decode_meta(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    const DecodeStepMeta* d_meta, int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps, DeviceStreamHandle stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    ink4060::launch_kv_write_paged_k8v4_decode_meta(
        to_cbf16(k_raw), to_cbf16(v_raw), global_kv_slab, block_table, to_meta(d_meta),
        global_visit_idx, num_global_visits, kv_heads, qk_clip, eps, to_cu(stream),
        host_kv_slab, vram_blocks, kv_is_k4v4);
}

void launch_kv_write_paged_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int kv_heads, float qk_clip, float eps, DeviceStreamHandle stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    ink4060::launch_kv_write_paged_k8v4_prefill(
        to_cbf16(k_raw), to_cbf16(v_raw), global_kv_slab, block_table, pos0, rows,
        global_visit_idx, num_global_visits, kv_heads, qk_clip, eps, to_cu(stream),
        host_kv_slab, vram_blocks, kv_is_k4v4, to_meta(d_meta));
}

void launch_kv_write_swa_k8v4_decode_meta(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* swa_rings_vram, const DecodeStepMeta* d_meta,
    int local_visit_idx, int window, int kv_heads, float qk_clip, float eps, DeviceStreamHandle stream,
    int kv_is_k4v4) {
    ink4060::launch_kv_write_swa_k8v4_decode_meta(
        to_cbf16(k_raw), to_cbf16(v_raw), swa_rings_vram, to_meta(d_meta),
        local_visit_idx, window, kv_heads, qk_clip, eps, to_cu(stream), kv_is_k4v4);
}

void launch_kv_write_swa_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* swa_rings_vram,
    int pos0, int rows, int local_visit_idx, int window, int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream, int kv_is_k4v4) {
    ink4060::launch_kv_write_swa_k8v4_prefill(
        to_cbf16(k_raw), to_cbf16(v_raw), swa_rings_vram, pos0, rows,
        local_visit_idx, window, kv_heads, qk_clip, eps, to_cu(stream), kv_is_k4v4);
}

void launch_kv_write_linear_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* linear_kv_buf,
    int rows, int kv_heads, float qk_clip, float eps, DeviceStreamHandle stream, int kv_is_k4v4) {
    ink4060::launch_kv_write_linear_k8v4_prefill(
        to_cbf16(k_raw), to_cbf16(v_raw), linear_kv_buf, rows, kv_heads, qk_clip, eps, to_cu(stream), kv_is_k4v4);
}

void launch_swa_commit_chunk_k8v4(
    const uint8_t* linear_kv_buf, uint8_t* swa_rings_vram,
    int pos0, int rows, int local_visit_idx, int window, int kv_heads,
    DeviceStreamHandle stream, int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    ink4060::launch_swa_commit_chunk_k8v4(
        linear_kv_buf, swa_rings_vram, pos0, rows, local_visit_idx, window, kv_heads,
        to_cu(stream), kv_is_k4v4, to_meta(d_meta));
}

void launch_paged_attn_k8v4_decode_meta(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab, const bf16_t* sink, const bf16_t* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table, const DecodeStepMeta* d_meta,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int global_visit_idx, int num_global_visits, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    ink4060::launch_paged_attn_k8v4_decode_meta(
        to_cbf16(q_raw), to_cbf16(q_scale), to_cbf16(rel_tab), to_cbf16(sink), to_cbf16(gate),
        global_kv_slab, block_table, to_meta(d_meta), part_o, to_f2(part_ml), to_bf16(out),
        global_visit_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha,
        to_cu(stream), host_kv_slab, vram_blocks, kv_is_k4v4);
}

void launch_swa_attn_k8v4_decode_meta(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab, const bf16_t* sink, const bf16_t* gate,
    const uint8_t* swa_rings_vram, const DecodeStepMeta* d_meta,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int local_visit_idx, int window, int heads, int kv_heads, int rel_extent, float qk_clip,
    DeviceStreamHandle stream, int kv_is_k4v4) {
    ink4060::launch_swa_attn_k8v4_decode_meta(
        to_cbf16(q_raw), to_cbf16(q_scale), to_cbf16(rel_tab), to_cbf16(sink), to_cbf16(gate),
        swa_rings_vram, to_meta(d_meta), part_o, to_f2(part_ml), to_bf16(out),
        local_visit_idx, window, heads, kv_heads, rel_extent, qk_clip, to_cu(stream), kv_is_k4v4);
}

void launch_attn_k8v4_prefill(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab, const bf16_t* sink, const bf16_t* gate,
    const uint8_t* kv_base, const int32_t* block_table, const uint8_t* swa_chunk_kv, bf16_t* out,
    int pos0, int rows, int is_global, int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream, const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    ink4060::launch_attn_k8v4_prefill(
        to_cbf16(q_raw), to_cbf16(q_scale), to_cbf16(rel_tab), to_cbf16(sink), to_cbf16(gate),
        kv_base, block_table, swa_chunk_kv, to_bf16(out),
        pos0, rows, is_global, visit_sub_idx, num_global_visits, window,
        heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha,
        to_cu(stream), host_kv_slab, vram_blocks, kv_is_k4v4, to_meta(d_meta));
}

void launch_attn_k8v4_global_verify_split(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab, const bf16_t* sink, const bf16_t* gate,
    const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream, const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    ink4060::launch_attn_k8v4_global_verify_split(
        to_cbf16(q_raw), to_cbf16(q_scale), to_cbf16(rel_tab), to_cbf16(sink), to_cbf16(gate),
        global_kv_slab, block_table, part_o, to_f2(part_ml), to_bf16(out),
        pos0, rows, global_visit_idx, num_global_visits, heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha,
        to_cu(stream), host_kv_slab, vram_blocks, kv_is_k4v4, to_meta(d_meta));
}

void launch_gemm_q6_g32_prefill(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemm_q6_g32_prefill(
        to_cbf16(x), lo4, hi2, to_cfp16(scales), to_bf16(out_bf16), out_fp32, rows, N, K, to_cu(stream));
}

void launch_gemm_q8_g32_prefill(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemm_q8_g32_prefill(
        to_cbf16(x), codes, to_cfp16(scales), to_bf16(out_bf16), out_fp32, rows, N, K, to_cu(stream));
}

void launch_gemm_bf16_prefill(
    const bf16_t* x, const bf16_t* w, bf16_t* out_bf16, float* out_fp32,
    int rows, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemm_bf16_prefill(to_cbf16(x), to_cbf16(w), to_bf16(out_bf16), out_fp32, rows, N, K, to_cu(stream));
}

void launch_moe_plan(
    const int32_t* pick, int32_t* items, int32_t* members, int32_t* item_count,
    int rows, int top_k, int E, int tile, DeviceStreamHandle stream) {
    ink4060::launch_moe_plan(pick, items, members, item_count, rows, top_k, E, tile, to_cu(stream));
}

void launch_moe_nvfp4_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w13_swiglu_prefill(
        to_cbf16(x), items, item_count, members, codes, scales, amax, outer_den, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nvfp4_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w2_prefill(
        to_cbf16(act), items, item_count, members, codes, scales, amax, outer_den, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_sconv_multi(
    const SconvMultiArgs& a0, const SconvMultiArgs* a1, const bf16_t* w0, const bf16_t* w1,
    int num_streams, int heads, int C, int mode, DeviceStreamHandle stream) {
    ink4060::SconvMultiArgs ca0 = to_cu_sconv(a0);
    ink4060::SconvMultiArgs ca1{};
    if (a1) ca1 = to_cu_sconv(*a1);
    ink4060::launch_sconv_multi(ca0, a1 ? &ca1 : nullptr, to_cbf16(w0), to_cbf16(w1),
                                num_streams, heads, C, mode, to_cu(stream));
}

void launch_rel_table_multi(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    const RelMultiArgs& a, int total_rows, bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream) {
    ink4060::RelMultiArgs ca = to_cu_rel(a);
    ink4060::launch_rel_table_multi(
        to_cbf16(rel_raw), to_cbf16(rel_scale), to_cbf16(rel_proj), ca, total_rows, to_bf16(rel_tab),
        heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha, to_cu(stream));
}

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const bf16_t* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, DeviceStreamHandle stream) {
    ink4060::AttnLocalMultiArgs ca = to_cu_attn_local(a);
    ink4060::launch_attn_k8v4_local_multi(
        ca, num_streams, to_cbf16(q_scale), visit_sub_idx, num_global_visits, window,
        heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, kv_is_k4v4, to_cu(stream));
}

void report_moe_m16_kernel_attrs() { ink4060::report_moe_m16_kernel_attrs(); }
void launch_gpu_spin_us(int us, DeviceStreamHandle stream) { ink4060::launch_gpu_spin_us(us, to_cu(stream)); }

void launch_hash4(const HashJob4& j, int n, unsigned long long* out, DeviceStreamHandle stream) {
    ink4060::HashJob4 cj{};
    for (int i = 0; i < 4; ++i) {
        cj.p[i] = j.p[i];
        cj.bytes[i] = j.bytes[i];
    }
    ink4060::launch_hash4(cj, n, out, to_cu(stream));
}

void launch_moe_nvfp4_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w13_swiglu_m16(
        to_cbf16(x), items, item_count, members, codes, scales, amax, outer_den, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nvfp4_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w2_m16(
        to_cbf16(act), items, item_count, members, codes, scales, amax, outer_den, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_moe_nf3_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w13_swiglu_m16(
        to_cbf16(x), items, item_count, members, lo2, hi1, scales, outer, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nf3_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w2_m16(
        to_cbf16(act), items, item_count, members, lo2, hi1, scales, outer, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_moe_nf3_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w13_swiglu_prefill(
        to_cbf16(x), items, item_count, members, lo2, hi1, scales, outer, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nf3_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w2_prefill(
        to_cbf16(act), items, item_count, members, lo2, hi1, scales, outer, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_moe_combine_batch(
    const bf16_t* scratch_w2, const int32_t* pick, const float* wts, bf16_t* out,
    int rows, int top_k, int N, DeviceStreamHandle stream) {
    ink4060::launch_moe_combine_batch(to_cbf16(scratch_w2), pick, wts, to_bf16(out), rows, top_k, N, to_cu(stream));
}

void launch_softcap_fp32(float* x, int64_t n, float cap, DeviceStreamHandle stream) {
    ink4060::launch_softcap_fp32(x, n, cap, to_cu(stream));
}

void launch_top1_fp32(const float* x, int64_t stride, int n, int rows,
                      float* out_val, int32_t* out_id, DeviceStreamHandle stream) {
    ink4060::launch_top1_fp32(x, stride, n, rows, out_val, out_id, to_cu(stream));
}

void launch_swa_backup_slots(
    const uint8_t* swa_rings_vram, uint8_t* backup_buf, int pos0, int count,
    int num_local_visits, int window, int kv_heads, DeviceStreamHandle stream,
    int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    ink4060::launch_swa_backup_slots(
        swa_rings_vram, backup_buf, pos0, count, num_local_visits, window, kv_heads,
        to_cu(stream), kv_is_k4v4, to_meta(d_meta));
}

void launch_swa_restore_slots(
    const uint8_t* backup_buf, uint8_t* swa_rings_vram, int pos0, int accepted, int count,
    int num_local_visits, int window, int kv_heads, DeviceStreamHandle stream, int kv_is_k4v4) {
    ink4060::launch_swa_restore_slots(
        backup_buf, swa_rings_vram, pos0, accepted, count, num_local_visits, window, kv_heads,
        to_cu(stream), kv_is_k4v4);
}

void launch_sconv_rewind_from_history(
    float* conv_state_vram, const float* conv_backup_vram, const bf16_t* saved_x,
    int accepted, int max_count, int num_visits, int C, int kv_width, DeviceStreamHandle stream) {
    ink4060::launch_sconv_rewind_from_history(
        conv_state_vram, conv_backup_vram, to_cbf16(saved_x), accepted, max_count, num_visits, C, kv_width, to_cu(stream));
}

void launch_dspark_scatter_tap(
    const bf16_t* src_bf16, bf16_t* dst_taps, int rows, int tap_idx, int num_taps, int C, DeviceStreamHandle stream) {
    ink4060::launch_dspark_scatter_tap(to_cbf16(src_bf16), to_bf16(dst_taps), rows, tap_idx, num_taps, C, to_cu(stream));
}

void launch_dspark_mix_rmsnorm(
    const bf16_t* targets, const float* alpha, const bf16_t* weight, bf16_t* out,
    int rows, int num_taps, int C, float eps, DeviceStreamHandle stream) {
    ink4060::launch_dspark_mix_rmsnorm(to_cbf16(targets), alpha, to_cbf16(weight), to_bf16(out), rows, num_taps, C, eps, to_cu(stream));
}

void launch_dspark_qk_norm_rope(
    bf16_t* q_bf16, bf16_t* k_bf16, const bf16_t* q_norm_w, const bf16_t* k_norm_w,
    int pos0, int rows, int num_q_heads, int num_kv_heads, int head_dim, float rope_theta, float eps,
    DeviceStreamHandle stream, const DecodeStepMeta* d_meta) {
    ink4060::launch_dspark_qk_norm_rope(
        to_bf16(q_bf16), to_bf16(k_bf16), to_cbf16(q_norm_w), to_cbf16(k_norm_w),
        pos0, rows, num_q_heads, num_kv_heads, head_dim, rope_theta, eps, to_cu(stream), to_meta(d_meta));
}

void launch_dspark_add_rmsnorm(
    const bf16_t* x, bf16_t* residual, const bf16_t* norm_w, bf16_t* out,
    int rows, int C, float eps, DeviceStreamHandle stream) {
    ink4060::launch_dspark_add_rmsnorm(to_cbf16(x), to_bf16(residual), to_cbf16(norm_w), to_bf16(out), rows, C, eps, to_cu(stream));
}

void launch_dspark_silu_mul(const bf16_t* gate, const bf16_t* up, bf16_t* out, int64_t n_elems, DeviceStreamHandle stream) {
    ink4060::launch_dspark_silu_mul(to_cbf16(gate), to_cbf16(up), to_bf16(out), n_elems, to_cu(stream));
}

void launch_dspark_kv_write_local_bf16(
    const bf16_t* k_bf16, const bf16_t* v_bf16, bf16_t* local_ring,
    int pos0, int rows, int local_idx, int window, int kv_heads, int head_dim, DeviceStreamHandle stream) {
    ink4060::launch_dspark_kv_write_local_bf16(
        to_cbf16(k_bf16), to_cbf16(v_bf16), to_bf16(local_ring),
        pos0, rows, local_idx, window, kv_heads, head_dim, to_cu(stream));
}

void launch_dspark_kv_write_global_q8(
    const bf16_t* k_bf16, const bf16_t* v_bf16, uint8_t* global_kv_slab, const int32_t* block_table,
    int rel_pos0, int rows, int kv_heads, int head_dim, DeviceStreamHandle stream) {
    ink4060::launch_dspark_kv_write_global_q8(
        to_cbf16(k_bf16), to_cbf16(v_bf16), global_kv_slab, block_table, rel_pos0, rows, kv_heads, head_dim, to_cu(stream));
}

void launch_dspark_block_attn(
    const bf16_t* q_bf16, const bf16_t* blk_k, const bf16_t* blk_v,
    const void* ctx_kv_base, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out_bf16,
    int ctx_start, int pos0, int block_size, int is_local, int local_idx, int window,
    int heads, int kv_heads, DeviceStreamHandle stream, const DecodeStepMeta* d_meta) {
    ink4060::launch_dspark_block_attn(
        to_cbf16(q_bf16), to_cbf16(blk_k), to_cbf16(blk_v), ctx_kv_base, block_table,
        part_o, to_f2(part_ml), to_bf16(out_bf16),
        ctx_start, pos0, block_size, is_local, local_idx, window, heads, kv_heads, to_cu(stream), to_meta(d_meta));
}

void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const fp16_t* sc, bf16_t* out_bf16,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    ink4060::launch_dspark_dequant_q6_rows(lo4, hi2, to_cfp16(sc), to_bf16(out_bf16), row_start, num_rows, K, to_cu(stream));
}

void launch_dspark_dequant_q8_rows(
    const int8_t* codes, const fp16_t* sc, bf16_t* out_bf16,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    ink4060::launch_dspark_dequant_q8_rows(codes, to_cfp16(sc), to_bf16(out_bf16), row_start, num_rows, K, to_cu(stream));
}

void launch_dspark_quant_fp32_to_q8_rows(
    const float* in_fp32, int8_t* out_codes, fp16_t* out_sc,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    ink4060::launch_dspark_quant_fp32_to_q8_rows(in_fp32, out_codes, to_fp16(out_sc), row_start, num_rows, K, to_cu(stream));
}

void launch_dspark_transpose_bf16(const bf16_t* in, bf16_t* out, int rows, int cols, DeviceStreamHandle stream) {
    ink4060::launch_dspark_transpose_bf16(to_cbf16(in), to_bf16(out), rows, cols, to_cu(stream));
}

void launch_dspark_split_rnn_proj_q8(
    const int8_t* codes, const fp16_t* sc, bf16_t* out_w_state, bf16_t* out_w_ctx,
    int out_rows, int two_r, int two_c, DeviceStreamHandle stream) {
    ink4060::launch_dspark_split_rnn_proj_q8(codes, to_cfp16(sc), to_bf16(out_w_state), to_bf16(out_w_ctx),
                                             out_rows, two_r, two_c, to_cu(stream));
}

void launch_dspark_build_markov_ctx_inputs(
    const bf16_t* hidden, const bf16_t* f_rnn, bf16_t* out_concat,
    int n_spec, int C, DeviceStreamHandle stream) {
    ink4060::launch_dspark_build_markov_ctx_inputs(to_cbf16(hidden), to_cbf16(f_rnn), to_bf16(out_concat), n_spec, C, to_cu(stream));
}

void launch_dspark_add_bias_bf16_to_fp32(float* x, const bf16_t* bias, int rows, int cols, DeviceStreamHandle stream) {
    ink4060::launch_dspark_add_bias_bf16_to_fp32(x, to_cbf16(bias), rows, cols, to_cu(stream));
}

void launch_dspark_markov_w1_lookup(
    const int8_t* w1_codes, const fp16_t* w1_sc, const bf16_t* w1_bf16,
    int32_t token_id, int vocab_size, int rank, bf16_t* out_vec, DeviceStreamHandle stream, const int32_t* d_token_id) {
    ink4060::launch_dspark_markov_w1_lookup(w1_codes, to_cfp16(w1_sc), to_cbf16(w1_bf16),
                                            token_id, vocab_size, rank, to_bf16(out_vec), to_cu(stream), d_token_id);
}

void launch_dspark_markov_gate(
    const float* raw_step, const float* ctx_step, bf16_t* state_io, bf16_t* latent_out,
    int rank, DeviceStreamHandle stream) {
    ink4060::launch_dspark_markov_gate(raw_step, ctx_step, to_bf16(state_io), to_bf16(latent_out), rank, to_cu(stream));
}

void launch_dspark_add_softcap_fp32(
    const float* base_logits, const float* step_bias, const float* fold_bias, float* out_logits,
    int vocab, float softcap, DeviceStreamHandle stream) {
    ink4060::launch_dspark_add_softcap_fp32(base_logits, step_bias, fold_bias, out_logits, vocab, softcap, to_cu(stream));
}

void launch_dspark_markov_q8_top1(
    const bf16_t* latent, const int8_t* fold_codes, const fp16_t* fold_sc,
    const float* base_logits, const float* fold_bias,
    float* scratch_part_vals, int32_t* scratch_part_ids, int32_t* out_top1_id,
    int vocab, int rank, float softcap, DeviceStreamHandle stream) {
    ink4060::launch_dspark_markov_q8_top1(
        to_cbf16(latent), fold_codes, to_cfp16(fold_sc), base_logits, fold_bias,
        scratch_part_vals, scratch_part_ids, out_top1_id, vocab, rank, softcap, to_cu(stream));
}

void launch_dspark_markov_q8_pair_top1(
    const bf16_t* latentA, const bf16_t* latentB, const int8_t* fold_codes, const fp16_t* fold_sc,
    const float* base_logitsA, const float* base_logitsB, const float* fold_bias,
    float* scratch_part_valsA, int32_t* scratch_part_idsA,
    float* scratch_part_valsB, int32_t* scratch_part_idsB,
    int32_t* out_top1_idA, int32_t* out_top1_idB,
    int vocab, int rank, float softcap, DeviceStreamHandle stream) {
    ink4060::launch_dspark_markov_q8_pair_top1(
        to_cbf16(latentA), to_cbf16(latentB), fold_codes, to_cfp16(fold_sc),
        base_logitsA, base_logitsB, fold_bias,
        scratch_part_valsA, scratch_part_idsA, scratch_part_valsB, scratch_part_idsB,
        out_top1_idA, out_top1_idB, vocab, rank, softcap, to_cu(stream));
}

void launch_dspark_markov_q8_multi_top1(
    int n_streams,
    const bf16_t* latent0, const bf16_t* latent1, const bf16_t* latent2, const bf16_t* latent3,
    const int8_t* fold_codes, const fp16_t* fold_sc,
    const float* base_logits0, const float* base_logits1, const float* base_logits2, const float* base_logits3,
    const float* fold_bias,
    float* scratch_part_vals0, int32_t* scratch_part_ids0,
    float* scratch_part_vals1, int32_t* scratch_part_ids1,
    float* scratch_part_vals2, int32_t* scratch_part_ids2,
    float* scratch_part_vals3, int32_t* scratch_part_ids3,
    int32_t* out_top1_id0, int32_t* out_top1_id1, int32_t* out_top1_id2, int32_t* out_top1_id3,
    int vocab, int rank, float softcap, DeviceStreamHandle stream) {
    ink4060::launch_dspark_markov_q8_multi_top1(
        n_streams, to_cbf16(latent0), to_cbf16(latent1), to_cbf16(latent2), to_cbf16(latent3),
        fold_codes, to_cfp16(fold_sc), base_logits0, base_logits1, base_logits2, base_logits3, fold_bias,
        scratch_part_vals0, scratch_part_ids0, scratch_part_vals1, scratch_part_ids1,
        scratch_part_vals2, scratch_part_ids2, scratch_part_vals3, scratch_part_ids3,
        out_top1_id0, out_top1_id1, out_top1_id2, out_top1_id3, vocab, rank, softcap, to_cu(stream));
}

void launch_gemv_batch_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemv_batch_q6_g32(to_cbf16(x), lo4, hi2, to_cfp16(scales), to_bf16(out_bf16), out_fp32, rows, N, K, to_cu(stream));
}

void launch_gemv_batch_q8_g32(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_gemv_batch_q8_g32(to_cbf16(x), codes, to_cfp16(scales), to_bf16(out_bf16), out_fp32, rows, N, K, to_cu(stream));
}

void launch_moe_nvfp4_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w13_swiglu_verify(
        to_cbf16(x), items, item_count, members, codes, scales, amax, outer_den, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nvfp4_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nvfp4_w2_verify(
        to_cbf16(act), items, item_count, members, codes, scales, amax, outer_den, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_moe_nf3_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w13_swiglu_verify(
        to_cbf16(x), items, item_count, members, lo2, hi1, scales, outer, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_nf3_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_nf3_w2_verify(
        to_cbf16(act), items, item_count, members, lo2, hi1, scales, outer, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_moe_mxfp8_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    bf16_t* out, int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    ink4060::launch_moe_mxfp8_w13_swiglu_decode(
        to_cbf16(x), expert_ids, codes, scales, to_bf16(out), top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_mxfp8_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales, bf16_t* scratch_w2, bf16_t* out,
    int top_k, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_mxfp8_w2_combine_decode(
        to_cbf16(act), expert_ids, expert_weights, codes, scales, to_bf16(scratch_w2), to_bf16(out),
        top_k, N, K, to_cu(stream));
}

void launch_moe_mxfp8_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, bf16_t* act_out,
    int max_items, int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    ink4060::launch_moe_mxfp8_w13_swiglu_prefill(
        to_cbf16(x), items, item_count, members, codes, scales, to_bf16(act_out),
        max_items, top_k, M, K, gate_cap, up_cap, to_cu(stream));
}

void launch_moe_mxfp8_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, bf16_t* scratch_w2,
    int max_items, int N, int K, DeviceStreamHandle stream) {
    ink4060::launch_moe_mxfp8_w2_prefill(
        to_cbf16(act), items, item_count, members, codes, scales, to_bf16(scratch_w2),
        max_items, N, K, to_cu(stream));
}

void launch_vision_layernorm_bf16(
    const bf16_t* x, const bf16_t* weight, const bf16_t* bias, bf16_t* out,
    int T, int D, float eps, DeviceStreamHandle stream) {
    ink4060::launch_vision_layernorm_bf16(to_cbf16(x), to_cbf16(weight), to_cbf16(bias), to_bf16(out), T, D, eps, to_cu(stream));
}

void launch_vision_add_posemb_and_cls(
    const bf16_t* patch_emb, const bf16_t* class_emb, const bf16_t* cls_pos_emb,
    const bf16_t* pos_grid, const int32_t* meta_rc, bf16_t* out_x,
    int T, int D, int G, int Gh, int Gw, DeviceStreamHandle stream) {
    ink4060::launch_vision_add_posemb_and_cls(
        to_cbf16(patch_emb), to_cbf16(class_emb), to_cbf16(cls_pos_emb), to_cbf16(pos_grid),
        meta_rc, to_bf16(out_x), T, D, G, Gh, Gw, to_cu(stream));
}

void launch_vision_add_bias_bf16(bf16_t* x, const bf16_t* bias, int T, int N, DeviceStreamHandle stream) {
    ink4060::launch_vision_add_bias_bf16(to_bf16(x), to_cbf16(bias), T, N, to_cu(stream));
}

void launch_vision_rope2d_inplace(
    bf16_t* q, bf16_t* k, const int32_t* meta_rc, int T, int H, int head_dim, float theta, DeviceStreamHandle stream) {
    ink4060::launch_vision_rope2d_inplace(to_bf16(q), to_bf16(k), meta_rc, T, H, head_dim, theta, to_cu(stream));
}

void launch_vision_bidir_attn_bf16(
    const bf16_t* q, const bf16_t* k, const bf16_t* v, bf16_t* out,
    int T, int H, int head_dim, DeviceStreamHandle stream) {
    ink4060::launch_vision_bidir_attn_bf16(to_cbf16(q), to_cbf16(k), to_cbf16(v), to_bf16(out), T, H, head_dim, to_cu(stream));
}

void launch_vision_layerscale_residual_bf16(
    bf16_t* x, const bf16_t* y, const bf16_t* gamma, int T, int D, DeviceStreamHandle stream) {
    ink4060::launch_vision_layerscale_residual_bf16(to_bf16(x), to_cbf16(y), to_cbf16(gamma), T, D, to_cu(stream));
}

void launch_vision_gelu_bf16(bf16_t* x, int64_t count, DeviceStreamHandle stream) {
    ink4060::launch_vision_gelu_bf16(to_bf16(x), count, to_cu(stream));
}

}  // namespace ink4060::ops
