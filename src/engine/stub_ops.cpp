#include "engine/cuda_graph.hpp"
#include "engine/ink4060_ops.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace ink4060 {

// =============================================================================
// Stub L2PersistController & DecodeCudaGraph (no-ops when CUDA is absent)
// =============================================================================
bool L2PersistController::apply(DeviceStreamHandle, void*, size_t, bool, std::string*) {
    enabled_ = false;
    pinned_bytes_ = 0;
    max_persist_bytes_ = 0;
    return true;
}

DecodeCudaGraph::~DecodeCudaGraph() { reset(); }
void DecodeCudaGraph::reset() {
    graph_ = nullptr;
    exec_ = nullptr;
    captured_slot_id_ = -1;
    num_nodes_ = 0;
}
bool DecodeCudaGraph::begin_capture(DeviceStreamHandle, std::string*) { return false; }
bool DecodeCudaGraph::end_capture(DeviceStreamHandle, int, std::string*) { return false; }
bool DecodeCudaGraph::launch(DeviceStreamHandle, std::string*) const { return false; }
uint64_t DecodeCudaGraph::total_captures() { return 0; }
double DecodeCudaGraph::total_capture_ms() { return 0.0; }

namespace ops {

namespace {

struct StubEvent {
    std::chrono::steady_clock::time_point tp{};
};

}  // namespace

std::shared_ptr<MemoryBackend> create_default_memory_backend() {
    return std::make_shared<HostMemoryBackend>();
}

bool query_device_memory(size_t& free_bytes, size_t& total_bytes) {
#if defined(__APPLE__)
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0 && memsize > 0) {
        // Report ~75% of unified memory as GPU working set budget (matching Metal recommendedMaxWorkingSetSize).
        total_bytes = static_cast<size_t>((memsize * 3ULL) / 4ULL);
        vm_size_t page_size = 0;
        vm_statistics64_data_t vm_stat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
            host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
            const uint64_t avail = static_cast<uint64_t>(vm_stat.free_count + vm_stat.inactive_count +
                                                         vm_stat.speculative_count + vm_stat.purgeable_count) *
                                   static_cast<uint64_t>(page_size);
            free_bytes = static_cast<size_t>(avail < total_bytes ? avail : total_bytes);
        } else {
            free_bytes = total_bytes / 2;
        }
        return true;
    }
#endif
    free_bytes = 0;
    total_bytes = 0;
    return false;
}

std::string query_device_name() {
#if defined(__APPLE__)
    return "Apple Silicon (Stub Backend)";
#else
    return "CPU Stub Backend";
#endif
}

bool is_unified_memory() { return true; }
bool supports_graph_capture() { return false; }

bool memcpy_h2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle, std::string*) {
    if (bytes > 0 && dst != src) std::memcpy(dst, src, bytes);
    return true;
}

bool memcpy_d2h_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle, std::string*) {
    if (bytes > 0 && dst != src) std::memcpy(dst, src, bytes);
    return true;
}

bool memcpy_d2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle, std::string*) {
    if (bytes > 0 && dst != src) std::memmove(dst, src, bytes);
    return true;
}

bool memcpy_d2h_sync(void* dst, const void* src, size_t bytes, std::string*) {
    if (bytes > 0 && dst != src) std::memcpy(dst, src, bytes);
    return true;
}

bool memset_async(void* dst, int value, size_t bytes, DeviceStreamHandle, std::string*) {
    if (bytes > 0) std::memset(dst, value, bytes);
    return true;
}

bool stream_sync(DeviceStreamHandle, std::string*) { return true; }
bool check_last_error(const char*, std::string*) { return true; }
void* alloc_device(size_t bytes) { return bytes ? std::calloc(1, bytes) : nullptr; }
void free_device(void* ptr) { std::free(ptr); }

DeviceEventHandle event_create() { return reinterpret_cast<DeviceEventHandle>(new StubEvent{}); }
void event_destroy(DeviceEventHandle ev) { delete reinterpret_cast<StubEvent*>(ev); }
void event_record(DeviceEventHandle ev, DeviceStreamHandle) {
    if (ev) reinterpret_cast<StubEvent*>(ev)->tp = std::chrono::steady_clock::now();
}
void event_sync(DeviceEventHandle) {}
bool event_elapsed_ms(DeviceEventHandle ev0, DeviceEventHandle ev1, float& out_ms) {
    if (!ev0 || !ev1) return false;
    auto* a = reinterpret_cast<StubEvent*>(ev0);
    auto* b = reinterpret_cast<StubEvent*>(ev1);
    out_ms = static_cast<float>(std::chrono::duration<double, std::milli>(b->tp - a->tp).count());
    return true;
}

void begin_step_batch(DeviceStreamHandle) {}
void end_step_batch(DeviceStreamHandle) {}

// =============================================================================
// Stub Kernel Launchers (compile/link target for host-only STUB build)
// =============================================================================
void launch_moe_nvfp4_w13_swiglu_decode(const bf16_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nvfp4_w2_combine_decode(const bf16_t*, const int32_t*, const float*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_nf3_w13_swiglu_decode(const bf16_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nf3_w2_combine_decode(const bf16_t*, const int32_t*, const float*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_gemv_q6_g32(const bf16_t*, const uint8_t*, const uint8_t*, const fp16_t*, bf16_t*, float*, int, int, DeviceStreamHandle) {}
void launch_gemv_q8_g32(const bf16_t*, const int8_t*, const fp16_t*, bf16_t*, float*, int, int, DeviceStreamHandle) {}
void launch_kv_write_paged_k8v4(const bf16_t*, const bf16_t*, uint8_t*, const int32_t*, int, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_paged_attn_k8v4_decode(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const uint8_t*, const int32_t*, float*, DeviceFloat2*, bf16_t*, int, int, int, int, int, int, int, float, float, float, DeviceStreamHandle) {}
void launch_sconv_decode_step(const bf16_t*, float*, const bf16_t*, const float*, bf16_t*, int, int, DeviceStreamHandle) {}
void launch_rms_norm_bf16(const bf16_t*, const float*, const bf16_t*, bf16_t*, int, int, float, DeviceStreamHandle) {}
void launch_attn_res_ar(AttnResBlocks, int, const void*, int, const float*, float*, int, int, int, float, DeviceStreamHandle) {}
void launch_loop_messages(const bf16_t*, const bf16_t*, const float*, const float*, float*, int, int, int, float, DeviceStreamHandle) {}
void launch_loop_messages_role(const bf16_t*, const bf16_t*, const float*, float*, int, int, float, DeviceStreamHandle) {}
void launch_loop_gate(const float*, const float*, const bf16_t*, const bf16_t*, const bf16_t*, bf16_t*, float*, int, int, int, float, DeviceStreamHandle, bf16_t*) {}
void launch_rowdot_bf16(const bf16_t*, const bf16_t*, bf16_t*, float*, int, int, int, int, DeviceStreamHandle) {}
void launch_moe_topk(const float*, const float*, int32_t*, float*, int, int, int, float, DeviceStreamHandle) {}
void launch_sconv_batch(const bf16_t*, float*, const bf16_t*, const float*, const bf16_t*, float*, bf16_t*, int, int, int, int, DeviceStreamHandle) {}
void launch_rel_table_decode_meta(const bf16_t*, const bf16_t*, const bf16_t*, const DecodeStepMeta*, bf16_t*, int, int, int, int, float, float, float, DeviceStreamHandle) {}
void launch_rel_table_prefill(const bf16_t*, const bf16_t*, const bf16_t*, int, bf16_t*, int, int, int, int, int, float, float, float, DeviceStreamHandle, const DecodeStepMeta*) {}
void launch_kv_write_paged_k8v4_decode_meta(const bf16_t*, const bf16_t*, uint8_t*, const int32_t*, const DecodeStepMeta*, int, int, int, float, float, DeviceStreamHandle, uint8_t*, int32_t, int) {}
void launch_kv_write_paged_k8v4_prefill(const bf16_t*, const bf16_t*, uint8_t*, const int32_t*, int, int, int, int, int, float, float, DeviceStreamHandle, uint8_t*, int32_t, int, const DecodeStepMeta*) {}
void launch_kv_write_swa_k8v4_decode_meta(const bf16_t*, const bf16_t*, uint8_t*, const DecodeStepMeta*, int, int, int, float, float, DeviceStreamHandle, int) {}
void launch_kv_write_swa_k8v4_prefill(const bf16_t*, const bf16_t*, uint8_t*, int, int, int, int, int, float, float, DeviceStreamHandle, int) {}
void launch_kv_write_linear_k8v4_prefill(const bf16_t*, const bf16_t*, uint8_t*, int, int, float, float, DeviceStreamHandle, int) {}
void launch_swa_commit_chunk_k8v4(const uint8_t*, uint8_t*, int, int, int, int, int, DeviceStreamHandle, int, const DecodeStepMeta*) {}
void launch_paged_attn_k8v4_decode_meta(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const uint8_t*, const int32_t*, const DecodeStepMeta*, float*, DeviceFloat2*, bf16_t*, int, int, int, int, int, float, float, float, DeviceStreamHandle, const uint8_t*, int32_t, int) {}
void launch_swa_attn_k8v4_decode_meta(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const uint8_t*, const DecodeStepMeta*, float*, DeviceFloat2*, bf16_t*, int, int, int, int, int, float, DeviceStreamHandle, int) {}
void launch_attn_k8v4_prefill(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const uint8_t*, const int32_t*, const uint8_t*, bf16_t*, int, int, int, int, int, int, int, int, int, float, float, float, DeviceStreamHandle, const uint8_t*, int32_t, int, const DecodeStepMeta*) {}
void launch_attn_k8v4_global_verify_split(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const uint8_t*, const int32_t*, float*, DeviceFloat2*, bf16_t*, int, int, int, int, int, int, int, float, float, float, DeviceStreamHandle, const uint8_t*, int32_t, int, const DecodeStepMeta*) {}
void launch_gemm_q6_g32_prefill(const bf16_t*, const uint8_t*, const uint8_t*, const fp16_t*, bf16_t*, float*, int, int, int, DeviceStreamHandle) {}
void launch_gemm_q8_g32_prefill(const bf16_t*, const int8_t*, const fp16_t*, bf16_t*, float*, int, int, int, DeviceStreamHandle) {}
void launch_gemm_bf16_prefill(const bf16_t*, const bf16_t*, bf16_t*, float*, int, int, int, DeviceStreamHandle) {}
void launch_moe_plan(const int32_t*, int32_t*, int32_t*, int32_t*, int, int, int, int, DeviceStreamHandle) {}
void launch_moe_nvfp4_w13_swiglu_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nvfp4_w2_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_sconv_multi(const SconvMultiArgs&, const SconvMultiArgs*, const bf16_t*, const bf16_t*, int, int, int, int, DeviceStreamHandle) {}
void launch_rel_table_multi(const bf16_t*, const bf16_t*, const bf16_t*, const RelMultiArgs&, int, bf16_t*, int, int, int, int, float, float, float, DeviceStreamHandle) {}
void launch_attn_k8v4_local_multi(const AttnLocalMultiArgs&, int, const bf16_t*, int, int, int, int, int, int, float, float, float, int, DeviceStreamHandle) {}
void report_moe_m16_kernel_attrs() {}
void launch_gpu_spin_us(int, DeviceStreamHandle) {}
void launch_hash4(const HashJob4&, int, unsigned long long*, DeviceStreamHandle) {}
void launch_moe_nvfp4_w13_swiglu_m16(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nvfp4_w2_m16(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_nf3_w13_swiglu_m16(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nf3_w2_m16(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_nf3_w13_swiglu_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nf3_w2_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_combine_batch(const bf16_t*, const int32_t*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_softcap_fp32(float*, int64_t, float, DeviceStreamHandle) {}
void launch_top1_fp32(const float*, int64_t, int, int, float*, int32_t*, DeviceStreamHandle) {}
void launch_swa_backup_slots(const uint8_t*, uint8_t*, int, int, int, int, int, DeviceStreamHandle, int, const DecodeStepMeta*) {}
void launch_swa_restore_slots(const uint8_t*, uint8_t*, int, int, int, int, int, int, DeviceStreamHandle, int) {}
void launch_sconv_rewind_from_history(float*, const float*, const bf16_t*, int, int, int, int, int, DeviceStreamHandle) {}
void launch_dspark_scatter_tap(const bf16_t*, bf16_t*, int, int, int, int, DeviceStreamHandle) {}
void launch_dspark_mix_rmsnorm(const bf16_t*, const float*, const bf16_t*, bf16_t*, int, int, int, float, DeviceStreamHandle) {}
void launch_dspark_qk_norm_rope(bf16_t*, bf16_t*, const bf16_t*, const bf16_t*, int, int, int, int, int, float, float, DeviceStreamHandle, const DecodeStepMeta*) {}
void launch_dspark_add_rmsnorm(const bf16_t*, bf16_t*, const bf16_t*, bf16_t*, int, int, float, DeviceStreamHandle) {}
void launch_dspark_silu_mul(const bf16_t*, const bf16_t*, bf16_t*, int64_t, DeviceStreamHandle) {}
void launch_dspark_kv_write_local_bf16(const bf16_t*, const bf16_t*, bf16_t*, int, int, int, int, int, int, DeviceStreamHandle) {}
void launch_dspark_kv_write_global_q8(const bf16_t*, const bf16_t*, uint8_t*, const int32_t*, int, int, int, int, DeviceStreamHandle) {}
void launch_dspark_block_attn(const bf16_t*, const bf16_t*, const bf16_t*, const void*, const int32_t*, float*, DeviceFloat2*, bf16_t*, int, int, int, int, int, int, int, int, DeviceStreamHandle, const DecodeStepMeta*) {}
void launch_dspark_dequant_q6_rows(const uint8_t*, const uint8_t*, const fp16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_dspark_dequant_q8_rows(const int8_t*, const fp16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_dspark_quant_fp32_to_q8_rows(const float*, int8_t*, fp16_t*, int, int, int, DeviceStreamHandle) {}
void launch_dspark_transpose_bf16(const bf16_t*, bf16_t*, int, int, DeviceStreamHandle) {}
void launch_dspark_split_rnn_proj_q8(const int8_t*, const fp16_t*, bf16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_dspark_build_markov_ctx_inputs(const bf16_t*, const bf16_t*, bf16_t*, int, int, DeviceStreamHandle) {}
void launch_dspark_add_bias_bf16_to_fp32(float*, const bf16_t*, int, int, DeviceStreamHandle) {}
void launch_dspark_markov_w1_lookup(const int8_t*, const fp16_t*, const bf16_t*, int32_t, int, int, bf16_t*, DeviceStreamHandle, const int32_t*) {}
void launch_dspark_markov_gate(const float*, const float*, bf16_t*, bf16_t*, int, DeviceStreamHandle) {}
void launch_dspark_add_softcap_fp32(const float*, const float*, const float*, float*, int, float, DeviceStreamHandle) {}
void launch_dspark_markov_q8_top1(const bf16_t*, const int8_t*, const fp16_t*, const float*, const float*, float*, int32_t*, int32_t*, int, int, float, DeviceStreamHandle) {}
void launch_dspark_markov_q8_pair_top1(const bf16_t*, const bf16_t*, const int8_t*, const fp16_t*, const float*, const float*, const float*, float*, int32_t*, float*, int32_t*, int32_t*, int32_t*, int, int, float, DeviceStreamHandle) {}
void launch_dspark_markov_q8_multi_top1(int, const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const int8_t*, const fp16_t*, const float*, const float*, const float*, const float*, const float*, float*, int32_t*, float*, int32_t*, float*, int32_t*, float*, int32_t*, int32_t*, int32_t*, int32_t*, int32_t*, int, int, float, DeviceStreamHandle) {}
void launch_gemv_batch_q6_g32(const bf16_t*, const uint8_t*, const uint8_t*, const fp16_t*, bf16_t*, float*, int, int, int, DeviceStreamHandle) {}
void launch_gemv_batch_q8_g32(const bf16_t*, const int8_t*, const fp16_t*, bf16_t*, float*, int, int, int, DeviceStreamHandle) {}
void launch_moe_nvfp4_w13_swiglu_verify(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nvfp4_w2_verify(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, const float*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_nf3_w13_swiglu_verify(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_nf3_w2_verify(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint32_t*, const uint32_t*, const uint8_t*, const float*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_mxfp8_w13_swiglu_decode(const bf16_t*, const int32_t*, const uint8_t*, const uint8_t*, bf16_t*, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_mxfp8_w2_combine_decode(const bf16_t*, const int32_t*, const float*, const uint8_t*, const uint8_t*, bf16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_moe_mxfp8_w13_swiglu_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, bf16_t*, int, int, int, int, float, float, DeviceStreamHandle) {}
void launch_moe_mxfp8_w2_prefill(const bf16_t*, const int32_t*, const int32_t*, const int32_t*, const uint8_t*, const uint8_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_vision_layernorm_bf16(const bf16_t*, const bf16_t*, const bf16_t*, bf16_t*, int, int, float, DeviceStreamHandle) {}
void launch_vision_add_posemb_and_cls(const bf16_t*, const bf16_t*, const bf16_t*, const bf16_t*, const int32_t*, bf16_t*, int, int, int, int, int, DeviceStreamHandle) {}
void launch_vision_add_bias_bf16(bf16_t*, const bf16_t*, int, int, DeviceStreamHandle) {}
void launch_vision_rope2d_inplace(bf16_t*, bf16_t*, const int32_t*, int, int, int, float, DeviceStreamHandle) {}
void launch_vision_bidir_attn_bf16(const bf16_t*, const bf16_t*, const bf16_t*, bf16_t*, int, int, int, DeviceStreamHandle) {}
void launch_vision_layerscale_residual_bf16(bf16_t*, const bf16_t*, const bf16_t*, int, int, DeviceStreamHandle) {}
void launch_vision_gelu_bf16(bf16_t*, int64_t, DeviceStreamHandle) {}

}  // namespace ops
}  // namespace ink4060
