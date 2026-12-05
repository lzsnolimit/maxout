#import "cache/metal_backend.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/ink4060_ops.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace ink4060 {

// =============================================================================
// L2PersistController & DecodeCudaGraph (Apple Silicon SLC + Single-Encoder)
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

inline MetalStreamContext* get_ctx(DeviceStreamHandle stream) {
    if (stream) return reinterpret_cast<MetalStreamContext*>(stream);
    return MetalRegistry::instance().default_stream();
}

inline void bind_buf(id<MTLComputeCommandEncoder> enc, MetalStreamContext* ctx, const void* ptr, NSUInteger idx) {
    auto& reg = MetalRegistry::instance();
    MetalSlabRef ref{};
    if (ptr) {
        if (!reg.resolve(ptr, ref)) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[MetalOps] WARNING: non-Metal pointer %p bound at slot %lu; substituting dummy\n",
                             ptr, static_cast<unsigned long>(idx));
            }
            ref.buffer = ctx->dummy_buffer();
            ref.offset = 0;
        }
    } else {
        ref.buffer = ctx->dummy_buffer();
        ref.offset = 0;
    }
    [enc setBuffer:ref.buffer offset:ref.offset atIndex:idx];
}

struct MetalEventObj {
    id<MTLCommandBuffer> marker = nil;
    double fallback_sec = 0.0;
};

// Mirror structs matching Metal shader constant buffers
struct MtlGemvArgs {
    int rows;
    int N;
    int K;
    int flags;
};

struct MtlMoeTopkArgs {
    int rows;
    int E;
    int K;
    int has_bias;
    float route_scale;
};

struct MtlMoePlanArgs {
    int rows;
    int top_k;
    int E;
    int tile;
};

struct MtlMoeDecodeArgs {
    int top_k;
    int M_or_N;
    int K;
    int pad;
    float gate_cap;
    float up_cap;
};

struct MtlMoeCombineArgs {
    int rows;
    int top_k;
    int N;
    int pad;
};

struct MtlMoeGroupArgs {
    int top_k;
    int M_or_N;
    int K;
    int is_w13;
    float gate_cap;
    float up_cap;
};

struct MtlRmsNormArgs {
    int C;
    int in_is_bf16;
    float eps;
};

struct MtlAttnResArgs {
    int n_blocks;
    int partial_bf16;
    int has_query;
    int nq;
    int rows;
    int C;
    float eps;
};

struct MtlLoopMsgArgs {
    int rows;
    int core_layers;
    int C;
    float eps;
};

struct MtlLoopGateArgs {
    int rows;
    int C;
    int rank;
    float eps;
};

struct MtlRowDotArgs {
    int rows;
    int J;
    int C;
    int act_mode;
    int flags;
};

struct MtlSconvArgs {
    int rows;
    int heads;
    int C;
    int mode;
    int has_dyn;
    int has_base;
    int has_save;
    int pad;
};

struct MtlRelTableArgs {
    int pos0;
    int has_meta;
    int heads;
    int d_rel;
    int rel_extent;
    int is_global;
    float rel_clip;
    float floor_pos;
    float alpha;
};

struct MtlKvWriteArgs {
    int pos0;
    int has_meta;
    int has_host;
    int vram_blocks;
    int visit_idx;
    int num_global_visits;
    int window;
    int kv_heads;
    int k4v4;
    int start_r;
    int count_r;
    float qk_clip;
    float eps;
};

struct MtlAttnArgs {
    int pos0;
    int seq_len;
    int rows;
    int num_splits;
    int is_global;
    int visit_sub_idx;
    int num_global_visits;
    int window;
    int heads;
    int kv_heads;
    int rel_extent;
    int k4v4;
    int vram_blocks;
    int flags;
    float qk_clip;
    float floor_pos;
    float alpha;
};

struct MtlAttnMergeArgs {
    int heads;
    int num_splits;
};

struct MtlSoftcapArgs {
    int64_t n;
    float cap;
};

struct MtlTop1Args {
    int64_t stride;
    int n;
    int has_out_val;
};

struct MtlSwaRewindArgs {
    int pos0;
    int accepted;
    int count;
    int num_local_visits;
    int window;
    int tok_bytes;
    int has_meta;
};

struct MtlSconvRewindArgs {
    int accepted;
    int max_count;
    int num_visits;
    int C;
    int kv_width;
};

struct MtlDsparkTapArgs {
    int rows;
    int tap_idx;
    int num_taps;
    int C;
    float eps;
};

struct MtlDsparkRopeArgs {
    int pos0;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int has_q;
    int has_meta;
    float rope_theta;
    float eps;
};

struct MtlDsparkKvArgs {
    int pos0;
    int rows;
    int local_idx;
    int window;
    int kv_width;
    int kv_heads;
};

struct MtlDsparkAttnArgs {
    int ctx_start;
    int pos0;
    int block_size;
    int is_local;
    int local_idx;
    int window;
    int heads;
    int kv_heads;
    int num_splits;
    int has_meta;
};

struct MtlDsparkMiscArgs {
    int a;
    int b;
    int c;
    int d;
    float f;
};

struct MtlMarkovTop1Args {
    int n_streams;
    int vocab;
    int rank;
    float softcap;
};

struct MtlVisionArgs {
    int T;
    int D_or_N;
    int G;
    int Gh;
    int Gw;
    int H;
    int head_dim;
    int flags;
    float f0;
};

void dispatch_sconv_batch_impl(
    const bf16_t* x, float* state, const bf16_t* w, const float* dyn_taps,
    const bf16_t* base, float* resid, bf16_t* out, bf16_t* save,
    int rows, int heads, int C, int mode, DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    MtlSconvArgs p{rows, heads, C, mode, dyn_taps ? 1 : 0, base ? 1 : 0, save ? 1 : 0, 0};

    if (rows > 16 && save == nullptr) {
        id<MTLComputePipelineState> pso = ctx->pipeline("sconv_batch_parallel_kernel");
        id<MTLComputePipelineState> pso_upd = ctx->pipeline("sconv_state_update_kernel");
        if (!pso || !pso_upd) return;
        auto se = ctx->acquire_encoder();
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, state, 1);
        bind_buf(enc, ctx, w, 2);
        bind_buf(enc, ctx, dyn_taps, 3);
        bind_buf(enc, ctx, base, 4);
        bind_buf(enc, ctx, resid, 5);
        bind_buf(enc, ctx, out, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((C + 127) / 128, (rows + 15) / 16, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ctx->emit_barrier_if_concurrent(enc);
        [enc setComputePipelineState:pso_upd];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, state, 1);
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((C + 127) / 128, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_batch_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const size_t st4 = static_cast<size_t>(3) * static_cast<size_t>(C) * 4;
    const MetalMemRange reads[5] = {
        MetalMemRange::make(x, rc2),
        MetalMemRange::make(state, st4),
        MetalMemRange::make(dyn_taps, static_cast<size_t>(rows) * static_cast<size_t>(heads) * 16),
        MetalMemRange::make(base, rc2),
        MetalMemRange::make(mode == 2 ? resid : nullptr, rc4),
    };
    const MetalMemRange writes[4] = {
        MetalMemRange::make(state, st4),
        MetalMemRange::make(mode == 1 ? resid : nullptr, rc4),
        MetalMemRange::make(mode != 1 ? out : nullptr, rc2),
        MetalMemRange::make(save, rc2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 5, writes, 4);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, state, 1);
    bind_buf(enc, ctx, w, 2);
    bind_buf(enc, ctx, dyn_taps, 3);
    bind_buf(enc, ctx, base, 4);
    bind_buf(enc, ctx, resid, 5);
    bind_buf(enc, ctx, out, 6);
    bind_buf(enc, ctx, save, 7);
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((C + 127) / 128, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

}  // namespace

// =============================================================================
// Backend Factory & Introspection
// =============================================================================
std::shared_ptr<MemoryBackend> create_default_memory_backend() {
    return std::make_shared<MetalMemoryBackend>();
}

bool query_device_memory(size_t& free_bytes, size_t& total_bytes) {
    return MetalRegistry::instance().query_memory(free_bytes, total_bytes);
}

std::string query_device_name() {
    return MetalRegistry::instance().device_name();
}

bool is_unified_memory() { return true; }
bool supports_graph_capture() { return false; }

// =============================================================================
// Device Memory, Stream, Event & Single-Encoder Batching Primitives
// =============================================================================
bool memcpy_h2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    return get_ctx(stream)->copy_h2d_async(dst, src, bytes, err);
}

bool memcpy_d2h_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    return get_ctx(stream)->copy_d2h_async(dst, src, bytes, err);
}

bool memcpy_d2d_async(void* dst, const void* src, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    return get_ctx(stream)->copy_d2d_async(dst, src, bytes, err);
}

bool memcpy_d2h_sync(void* dst, const void* src, size_t bytes, std::string* err) {
    if (!get_ctx(nullptr)->sync(err)) return false;
    if (bytes > 0 && dst != src) std::memcpy(dst, src, bytes);
    return true;
}

bool memset_async(void* dst, int value, size_t bytes, DeviceStreamHandle stream, std::string* err) {
    return get_ctx(stream)->memset_async(dst, value, bytes, err);
}

bool stream_sync(DeviceStreamHandle stream, std::string* err) {
    return get_ctx(stream)->sync(err);
}

bool check_last_error(const char* what, std::string* err) {
    auto* ctx = get_ctx(nullptr);
    if (!ctx) return true;
    const std::string e = ctx->last_error();
    if (!e.empty()) {
        if (err) *err = std::string(what ? what : "Metal") + ": " + e;
        ctx->clear_error();
        return false;
    }
    return true;
}

void* alloc_device(size_t bytes) {
    return MetalRegistry::instance().alloc_shared(bytes);
}

void free_device(void* ptr) {
    MetalRegistry::instance().free_shared(ptr);
}

DeviceEventHandle event_create() {
    return reinterpret_cast<DeviceEventHandle>(new MetalEventObj{});
}

void event_destroy(DeviceEventHandle ev) {
    @autoreleasepool {
        delete reinterpret_cast<MetalEventObj*>(ev);
    }
}

void event_record(DeviceEventHandle ev, DeviceStreamHandle stream) {
    if (!ev) return;
    @autoreleasepool {
        auto* e = reinterpret_cast<MetalEventObj*>(ev);
        auto* ctx = get_ctx(stream);
        e->marker = ctx->commit_and_get_marker();
        e->fallback_sec = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
}

void event_sync(DeviceEventHandle ev) {
    if (!ev) return;
    @autoreleasepool {
        auto* e = reinterpret_cast<MetalEventObj*>(ev);
        if (e->marker) [e->marker waitUntilCompleted];
    }
}

bool event_elapsed_ms(DeviceEventHandle ev0, DeviceEventHandle ev1, float& out_ms) {
    if (!ev0 || !ev1) return false;
    @autoreleasepool {
        auto* a = reinterpret_cast<MetalEventObj*>(ev0);
        auto* b = reinterpret_cast<MetalEventObj*>(ev1);
        if (a->marker && b->marker) {
            [a->marker waitUntilCompleted];
            [b->marker waitUntilCompleted];
            const double t0 = [a->marker GPUEndTime];
            const double t1 = [b->marker GPUEndTime];
            if (t0 > 0.0 && t1 >= t0) {
                out_ms = static_cast<float>((t1 - t0) * 1000.0);
                return true;
            }
        }
        out_ms = static_cast<float>((b->fallback_sec - a->fallback_sec) * 1000.0);
        return true;
    }
}

void begin_step_batch(DeviceStreamHandle stream) {
    get_ctx(stream)->begin_step_batch();
}

void end_step_batch(DeviceStreamHandle stream) {
    get_ctx(stream)->end_step_batch();
}

// =============================================================================
// Step 3 MoE Decode, Dense GEMV, KV/Attention & ShortConv
// =============================================================================
void launch_moe_nvfp4_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids,
    const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den,
    bf16_t* out, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_nvfp4_w13_swiglu_decode_kernel");
    if (!pso) return;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(x, static_cast<size_t>(K) * 2),
        MetalMemRange::make(expert_ids, static_cast<size_t>(top_k) * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, static_cast<size_t>(top_k) * static_cast<size_t>(M) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoeDecodeArgs p{top_k, M, K, 0, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, expert_ids, 1);
    bind_buf(enc, ctx, codes, 2);
    bind_buf(enc, ctx, scales, 3);
    bind_buf(enc, ctx, amax, 4);
    bind_buf(enc, ctx, outer_den, 5);
    bind_buf(enc, ctx, out, 6);
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((M + 7) / 8, top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_moe_nvfp4_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    const float* amax, const float* outer_den,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K,
    DeviceStreamHandle stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_nvfp4_w2_split_decode_kernel");
    if (!pso) return;
    {
        const MetalMemRange reads[2] = {
            MetalMemRange::make(act, static_cast<size_t>(top_k) * static_cast<size_t>(K) * 2),
            MetalMemRange::make(expert_ids, static_cast<size_t>(top_k) * 4),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(scratch_w2, static_cast<size_t>(top_k) * static_cast<size_t>(N) * 2),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlMoeDecodeArgs p{top_k, N, K, 0, 0.0f, 0.0f};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, act, 0);
        bind_buf(enc, ctx, expert_ids, 1);
        bind_buf(enc, ctx, codes, 2);
        bind_buf(enc, ctx, scales, 3);
        bind_buf(enc, ctx, amax, 4);
        bind_buf(enc, ctx, outer_den, 5);
        bind_buf(enc, ctx, scratch_w2, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
}

void launch_moe_nf3_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* out, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_nf3_w13_swiglu_decode_kernel");
    if (!pso) return;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(x, static_cast<size_t>(K) * 2),
        MetalMemRange::make(expert_ids, static_cast<size_t>(top_k) * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, static_cast<size_t>(top_k) * static_cast<size_t>(M) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoeDecodeArgs p{top_k, M, K, 0, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, expert_ids, 1);
    bind_buf(enc, ctx, lo2, 2);
    bind_buf(enc, ctx, hi1, 3);
    bind_buf(enc, ctx, scales, 4);
    bind_buf(enc, ctx, outer, 5);
    bind_buf(enc, ctx, out, 6);
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_moe_nf3_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K,
    DeviceStreamHandle stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_nf3_w2_split_decode_kernel");
    if (!pso) return;
    {
        const MetalMemRange reads[2] = {
            MetalMemRange::make(act, static_cast<size_t>(top_k) * static_cast<size_t>(K) * 2),
            MetalMemRange::make(expert_ids, static_cast<size_t>(top_k) * 4),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(scratch_w2, static_cast<size_t>(top_k) * static_cast<size_t>(N) * 2),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlMoeDecodeArgs p{top_k, N, K, 0, 0.0f, 0.0f};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, act, 0);
        bind_buf(enc, ctx, expert_ids, 1);
        bind_buf(enc, ctx, lo2, 2);
        bind_buf(enc, ctx, hi1, 3);
        bind_buf(enc, ctx, scales, 4);
        bind_buf(enc, ctx, outer, 5);
        bind_buf(enc, ctx, scratch_w2, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
}

void launch_gemv_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int N, int K, DeviceStreamHandle stream) {
    if (N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    const bool use_w32 = (N <= 4096);
    id<MTLComputePipelineState> pso = ctx->pipeline(use_w32 ? "gemv_q6_g32_w32_kernel" : "gemv_q6_g32_kernel");
    if (!pso) return;
    const MetalMemRange reads[1] = {MetalMemRange::make(x, static_cast<size_t>(K) * 2)};
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(N) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(N) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlGemvArgs p{1, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, lo4, 1);
    bind_buf(enc, ctx, hi2, 2);
    bind_buf(enc, ctx, scales, 3);
    bind_buf(enc, ctx, out_bf16, 4);
    bind_buf(enc, ctx, out_fp32, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    const NSUInteger tg = 64;
    const int rows_per_tg = use_w32 ? 2 : 8;
    [enc dispatchThreadgroups:MTLSizeMake((N + rows_per_tg - 1) / rows_per_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

void launch_gemv_q8_g32(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int N, int K, DeviceStreamHandle stream) {
    if (N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("gemv_q8_g32_kernel");
    if (!pso) return;
    const MetalMemRange reads[1] = {MetalMemRange::make(x, static_cast<size_t>(K) * 2)};
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(N) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(N) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlGemvArgs p{1, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, codes, 1);
    bind_buf(enc, ctx, scales, 2);
    bind_buf(enc, ctx, out_bf16, 3);
    bind_buf(enc, ctx, out_fp32, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void launch_kv_write_paged_k8v4(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    int pos, int global_visit_idx, int num_global_visits, int kv_heads, int,
    float qk_clip, float eps, DeviceStreamHandle stream) {
    launch_kv_write_paged_k8v4_prefill(k_raw, v_raw, global_kv_slab, block_table, pos, 1,
                                       global_visit_idx, num_global_visits, kv_heads, qk_clip, eps,
                                       stream, nullptr, 0, 0, nullptr);
}

void launch_paged_attn_k8v4_decode(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int seq_len, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int, int rel_extent,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream) {
    if (seq_len <= 0) return;
    const int num_splits = std::clamp((seq_len + 255) / 256, 1, kAttnMaxSplits);
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlAttnArgs p{0, seq_len, 1, num_splits, 1, global_visit_idx, num_global_visits, 0,
                  heads, kv_heads, rel_extent, 0, 0, (rel_tab ? 2 : 0), qk_clip, floor_pos, alpha};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_raw, 0);
    bind_buf(enc, ctx, q_scale, 1);
    bind_buf(enc, ctx, rel_tab, 2);
    bind_buf(enc, ctx, global_kv_slab, 3);
    bind_buf(enc, ctx, nullptr, 4);
    bind_buf(enc, ctx, block_table, 5);
    bind_buf(enc, ctx, nullptr, 6);
    bind_buf(enc, ctx, part_o, 7);
    bind_buf(enc, ctx, part_ml, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    ctx->emit_barrier_if_concurrent(enc);
    MtlAttnMergeArgs mp{heads, num_splits};
    [enc setComputePipelineState:pso_m];
    bind_buf(enc, ctx, part_o, 0);
    bind_buf(enc, ctx, part_ml, 1);
    bind_buf(enc, ctx, sink, 2);
    bind_buf(enc, ctx, gate, 3);
    bind_buf(enc, ctx, out, 4);
    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_sconv_decode_step(
    const bf16_t* x, float* state, const bf16_t* w, const float* dyn_taps,
    bf16_t* out, int heads, int C, DeviceStreamHandle stream) {
    if (C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_decode_step_kernel");
    if (!pso) return;
    const size_t c2 = static_cast<size_t>(C) * 2;
    const size_t st4 = static_cast<size_t>(3) * static_cast<size_t>(C) * 4;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(x, c2),
        MetalMemRange::make(state, st4),
        MetalMemRange::make(dyn_taps, static_cast<size_t>(heads) * 16),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(state, st4),
        MetalMemRange::make(out, c2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlSconvArgs p{1, heads, C, 0, dyn_taps ? 1 : 0, 0, 0, 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, state, 1);
    bind_buf(enc, ctx, w, 2);
    bind_buf(enc, ctx, dyn_taps, 3);
    bind_buf(enc, ctx, out, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// =============================================================================
// Phase 4 Kernels: Loop Math, SWA-1024, Router, Batched Prefill, Grouped MoE
// =============================================================================
void launch_rms_norm_bf16(
    const bf16_t* in_bf16, const float* in_fp32, const bf16_t* w_bf16,
    bf16_t* out_bf16, int rows, int C, float eps, DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("rms_norm_bf16_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(in_bf16, rc2),
        MetalMemRange::make(in_fp32, rc4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_bf16, rc2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlRmsNormArgs p{C, in_bf16 ? 1 : 0, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, in_bf16, 0);
    bind_buf(enc, ctx, in_fp32, 1);
    bind_buf(enc, ctx, w_bf16, 2);
    bind_buf(enc, ctx, out_bf16, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_attn_res_ar(
    AttnResBlocks blocks, int n_blocks, const void* partial, int partial_bf16,
    const float* query, float* out_fp32, int nq, int rows, int C, float eps,
    DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_res_ar_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const int eff_nq = query ? std::max(1, nq) : 1;
    MetalMemRange reads[10];
    int n_reads = 0;
    for (int i = 0; i < n_blocks && i < 8; ++i) {
        if (blocks.ptr[i]) reads[n_reads++] = MetalMemRange::make(blocks.ptr[i], rc2);
    }
    reads[n_reads++] = MetalMemRange::make(partial, partial_bf16 ? rc2 : rc4);
    if (query) reads[n_reads++] = MetalMemRange::make(query, static_cast<size_t>(eff_nq) * static_cast<size_t>(C) * 4);
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_fp32, static_cast<size_t>(eff_nq) * rc4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, n_reads, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlAttnResArgs p{n_blocks, partial_bf16, query ? 1 : 0, nq, rows, C, eps};
    [enc setComputePipelineState:pso];
    for (int i = 0; i < 8; ++i) {
        bind_buf(enc, ctx, (i < n_blocks) ? blocks.ptr[i] : nullptr, static_cast<NSUInteger>(i));
    }
    bind_buf(enc, ctx, partial, 8);
    bind_buf(enc, ctx, query, 9);
    bind_buf(enc, ctx, out_fp32, 10);
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_loop_messages(
    const bf16_t* bank0, const bf16_t* bank1, const float* qm, const float* qkv,
    float* out_fp32, int rows, int core_layers, int C, float eps, DeviceStreamHandle stream) {
    if (rows <= 0 || core_layers <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("loop_messages_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t q_bytes = static_cast<size_t>(2 * core_layers) * static_cast<size_t>(C) * 4;
    const MetalMemRange reads[4] = {
        MetalMemRange::make(bank0, rc2),
        MetalMemRange::make(bank1, rc2),
        MetalMemRange::make(qm, q_bytes),
        MetalMemRange::make(qkv, q_bytes),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_fp32, static_cast<size_t>(4 * core_layers) * static_cast<size_t>(rows) * static_cast<size_t>(C) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlLoopMsgArgs p{rows, core_layers, C, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, bank0, 0);
    bind_buf(enc, ctx, bank1, 1);
    bind_buf(enc, ctx, qm, 2);
    bind_buf(enc, ctx, qkv, 3);
    bind_buf(enc, ctx, out_fp32, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 4, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_loop_messages_role(
    const bf16_t* bank0, const bf16_t* bank1, const float* query_vec,
    float* out_fp32, int rows, int C, float eps, DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("loop_messages_role_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(bank0, rc2),
        MetalMemRange::make(bank1, rc2),
        MetalMemRange::make(query_vec, static_cast<size_t>(C) * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_fp32, rc4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlLoopMsgArgs p{rows, 1, C, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, bank0, 0);
    bind_buf(enc, ctx, bank1, 1);
    bind_buf(enc, ctx, query_vec, 2);
    bind_buf(enc, ctx, out_fp32, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_loop_gate(
    const float* h_fp32, const float* m_fp32,
    const bf16_t* down_bf16, const bf16_t* forget_bf16, const bf16_t* gain_bf16,
    bf16_t* zeta_bf16, float* out_fp32,
    int rows, int C, int rank, float eps, DeviceStreamHandle stream,
    bf16_t* norm_concat_2c_scratch) {
    if (rows <= 0 || C <= 0 || rank <= 0) return;
    auto* ctx = get_ctx(stream);
    MtlLoopGateArgs p{rows, C, rank, eps};
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const size_t rz2 = static_cast<size_t>(rows) * static_cast<size_t>(rank) * 2;

    if (rows > 4 && norm_concat_2c_scratch != nullptr && ((2 * C) % 4 == 0)) {
        id<MTLComputePipelineState> pso_nc = ctx->pipeline("loop_gate_norm_concat_kernel");
        if (!pso_nc) return;
        {
            const MetalMemRange reads[2] = {
                MetalMemRange::make(h_fp32, rc4),
                MetalMemRange::make(m_fp32, rc4),
            };
            const MetalMemRange writes[1] = {
                MetalMemRange::make(norm_concat_2c_scratch, static_cast<size_t>(rows) * static_cast<size_t>(2 * C) * 2),
            };
            auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return;
            [enc setComputePipelineState:pso_nc];
            bind_buf(enc, ctx, h_fp32, 0);
            bind_buf(enc, ctx, m_fp32, 1);
            bind_buf(enc, ctx, norm_concat_2c_scratch, 2);
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        launch_gemm_bf16_prefill(norm_concat_2c_scratch, down_bf16, zeta_bf16, nullptr, rows, rank, 2 * C, stream);
    } else {
        id<MTLComputePipelineState> pso_dn = ctx->pipeline("loop_gate_down_kernel");
        if (!pso_dn) return;
        const MetalMemRange reads[2] = {
            MetalMemRange::make(h_fp32, rc4),
            MetalMemRange::make(m_fp32, rc4),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(zeta_bf16, rz2),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_dn];
        bind_buf(enc, ctx, h_fp32, 0);
        bind_buf(enc, ctx, m_fp32, 1);
        bind_buf(enc, ctx, down_bf16, 2);
        bind_buf(enc, ctx, zeta_bf16, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        const NSUInteger dn_tg = ((C & 3) == 0) ? 64 : 256;
        [enc dispatchThreadgroups:MTLSizeMake(rows, (rank + 1) / 2, 1)
            threadsPerThreadgroup:MTLSizeMake(dn_tg, 1, 1)];
    }

    const MetalMemRange up_reads[3] = {
        MetalMemRange::make(h_fp32, rc4),
        MetalMemRange::make(m_fp32, rc4),
        MetalMemRange::make(zeta_bf16, rz2),
    };
    const MetalMemRange up_writes[1] = {
        MetalMemRange::make(out_fp32, rc4),
    };
    if (rows > 16 && (rank & 31) == 0) {
        id<MTLComputePipelineState> pso_up = ctx->pipeline("loop_gate_up_prefill_kernel");
        if (!pso_up) return;
        auto se = ctx->acquire_encoder_concurrent(up_reads, 3, up_writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_up];
        bind_buf(enc, ctx, h_fp32, 0);
        bind_buf(enc, ctx, m_fp32, 1);
        bind_buf(enc, ctx, zeta_bf16, 2);
        bind_buf(enc, ctx, forget_bf16, 3);
        bind_buf(enc, ctx, gain_bf16, 4);
        bind_buf(enc, ctx, out_fp32, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((C + 63) / 64, (rows + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    id<MTLComputePipelineState> pso_up = ctx->pipeline("loop_gate_up_kernel");
    if (!pso_up) return;
    auto se = ctx->acquire_encoder_concurrent(up_reads, 3, up_writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso_up];
    bind_buf(enc, ctx, h_fp32, 0);
    bind_buf(enc, ctx, m_fp32, 1);
    bind_buf(enc, ctx, zeta_bf16, 2);
    bind_buf(enc, ctx, forget_bf16, 3);
    bind_buf(enc, ctx, gain_bf16, 4);
    bind_buf(enc, ctx, out_fp32, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, (C + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_rowdot_bf16(
    const bf16_t* x, const bf16_t* W, bf16_t* out_bf16, float* out_fp32,
    int rows, int J, int C, int act_mode, DeviceStreamHandle stream) {
    if (rows <= 0 || J <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    if (rows >= 2) {
        const int act_flags = (act_mode == 1) ? 4 : ((act_mode == 2) ? 8 : 0);
        MtlGemvArgs p{rows, J, C, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0) | act_flags};
        const MetalMemRange reads[1] = {
            MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(J) * 2),
            MetalMemRange::make(out_fp32, static_cast<size_t>(rows) * static_cast<size_t>(J) * 4),
        };
        if (rows <= 16 || (rows <= 32 && J <= 256) || ((C & 31) != 0)) {
            id<MTLComputePipelineState> pso = ctx->pipeline("gemv_batch_bf16_kernel");
            if (!pso) return;
            auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return;
            [enc setComputePipelineState:pso];
            bind_buf(enc, ctx, x, 0);
            bind_buf(enc, ctx, W, 1);
            bind_buf(enc, ctx, out_bf16, 2);
            bind_buf(enc, ctx, out_fp32, 3);
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(J, (rows + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        id<MTLComputePipelineState> pso = ctx->pipeline("gemm_bf16_prefill_kernel");
        if (!pso) return;
        auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, W, 1);
        bind_buf(enc, ctx, out_bf16, 2);
        bind_buf(enc, ctx, out_fp32, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((J + 63) / 64, (rows + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> pso = ctx->pipeline("rowdot_bf16_kernel");
    if (!pso) return;
    const MetalMemRange reads[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(J) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(rows) * static_cast<size_t>(J) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlRowDotArgs p{rows, J, C, act_mode, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, W, 1);
    bind_buf(enc, ctx, out_bf16, 2);
    bind_buf(enc, ctx, out_fp32, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, (J + 3) / 4, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_moe_topk(
    const float* scores, const float* bias, int32_t* pick, float* wts,
    int rows, int E, int K, float route_scale, DeviceStreamHandle stream) {
    if (rows <= 0 || E <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_topk_kernel");
    if (!pso) return;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(scores, static_cast<size_t>(rows) * static_cast<size_t>(E) * 4),
        MetalMemRange::make(bias, static_cast<size_t>(E) * 4),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(pick, static_cast<size_t>(rows) * static_cast<size_t>(K) * 4),
        MetalMemRange::make(wts, static_cast<size_t>(rows) * static_cast<size_t>(K) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoeTopkArgs p{rows, E, K, bias ? 1 : 0, route_scale};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, scores, 0);
    bind_buf(enc, ctx, bias, 1);
    bind_buf(enc, ctx, pick, 2);
    bind_buf(enc, ctx, wts, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    const NSUInteger tg = (E <= 128) ? 32 : 256;
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

void launch_sconv_batch(
    const bf16_t* x, float* state, const bf16_t* w, const float* dyn_taps,
    const bf16_t* base, float* resid, bf16_t* out,
    int rows, int heads, int C, int mode, DeviceStreamHandle stream) {
    dispatch_sconv_batch_impl(x, state, w, dyn_taps, base, resid, out, nullptr, rows, heads, C, mode, stream);
}

void launch_sconv_multi(
    const SconvMultiArgs& a0, const SconvMultiArgs* a1,
    const bf16_t* w0, const bf16_t* w1,
    int num_streams, int heads, int C, int mode, DeviceStreamHandle stream) {
    if (num_streams <= 0 || num_streams > kMaxMultiStreams || C <= 0) return;
    for (int s = 0; s < num_streams; ++s) {
        if (a0.rows[s] > 0) {
            dispatch_sconv_batch_impl(a0.x[s], a0.state[s], w0, a0.dyn[s], a0.base[s], a0.resid[s],
                                      a0.out[s], a0.save[s], a0.rows[s], heads, C, mode, stream);
        }
    }
    if (a1) {
        for (int s = 0; s < num_streams; ++s) {
            if (a1->rows[s] > 0) {
                dispatch_sconv_batch_impl(a1->x[s], a1->state[s], w1, a1->dyn[s], a1->base[s], a1->resid[s],
                                          a1->out[s], a1->save[s], a1->rows[s], heads, C, mode, stream);
            }
        }
    }
}

void launch_rel_table_decode_meta(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    const DecodeStepMeta* d_meta, bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream) {
    launch_rel_table_prefill(rel_raw, rel_scale, rel_proj, 0, rel_tab, 1, heads, d_rel, rel_extent,
                             is_global, rel_clip, floor_pos, alpha, stream, d_meta);
}

void launch_rel_table_prefill(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    int pos0, bf16_t* rel_tab,
    int rows, int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream, const DecodeStepMeta* d_meta) {
    if (rows <= 0 || heads <= 0) return;
    auto* ctx = get_ctx(stream);
    const int total_rh = rows * heads;
    const bool use_mma = (total_rh >= 24 && d_rel <= 32);
    const bool use_tiled = (!use_mma && rows >= 4 && d_rel <= 32);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        use_mma ? "rel_table_mma_kernel" : (use_tiled ? "rel_table_tiled_kernel" : "rel_table_kernel"));
    if (!pso) return;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(rel_raw, static_cast<size_t>(total_rh) * static_cast<size_t>(d_rel) * 2),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(rel_tab, static_cast<size_t>(total_rh) * static_cast<size_t>(rel_extent) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlRelTableArgs p{pos0, d_meta ? 1 : 0, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, rel_raw, 0);
    bind_buf(enc, ctx, rel_scale, 1);
    bind_buf(enc, ctx, rel_proj, 2);
    bind_buf(enc, ctx, d_meta, 3);
    bind_buf(enc, ctx, rel_tab, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    if (use_mma) {
        [enc setBytes:&total_rh length:sizeof(total_rh) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((rel_extent + 63) / 64, (total_rh + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (use_tiled) {
        [enc setBytes:&total_rh length:sizeof(total_rh) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((total_rh + 7) / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake(total_rh, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void launch_rel_table_multi(
    const bf16_t* rel_raw, const bf16_t* rel_scale, const bf16_t* rel_proj,
    const RelMultiArgs& a, int total_rows, bf16_t* rel_tab,
    int heads, int d_rel, int rel_extent, int is_global, float rel_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream) {
    if (total_rows <= 0 || heads <= 0 || a.num_streams <= 0 || a.num_streams > kMaxMultiStreams) return;
    bool any_meta = false;
    for (int s = 0; s < a.num_streams; ++s) {
        if (a.meta[s] != nullptr) { any_meta = true; break; }
    }
    const int total_rh = total_rows * heads;
    if (!any_meta && total_rh >= 24 && d_rel <= 32) {
        auto* ctx = get_ctx(stream);
        id<MTLComputePipelineState> pso = ctx->pipeline("rel_table_mma_multi_kernel");
        if (pso) {
            struct MtlRelMultiPosArgs {
                int total_rh;
                int total_rows;
                int max_pos;
                int num_streams;
                int pos0[kMaxMultiStreams];
                int row_off[kMaxMultiStreams];
            } mp{};
            mp.total_rh = total_rh;
            mp.total_rows = total_rows;
            mp.num_streams = a.num_streams;
            int max_pos = 0;
            for (int s = 0; s < a.num_streams; ++s) {
                mp.pos0[s] = a.pos0[s];
                mp.row_off[s] = a.row_off[s];
                const int r1 = (s + 1 < a.num_streams) ? a.row_off[s + 1] : total_rows;
                if (r1 > a.row_off[s]) {
                    const int sp_max = a.pos0[s] + (r1 - a.row_off[s] - 1);
                    if (sp_max > max_pos) max_pos = sp_max;
                }
            }
            mp.max_pos = max_pos;
            const MetalMemRange reads[1] = {
                MetalMemRange::make(rel_raw, static_cast<size_t>(total_rh) * static_cast<size_t>(d_rel) * 2),
            };
            const MetalMemRange writes[1] = {
                MetalMemRange::make(rel_tab, static_cast<size_t>(total_rh) * static_cast<size_t>(rel_extent) * 2),
            };
            auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return;
            MtlRelTableArgs p{0, 0, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha};
            [enc setComputePipelineState:pso];
            bind_buf(enc, ctx, rel_raw, 0);
            bind_buf(enc, ctx, rel_scale, 1);
            bind_buf(enc, ctx, rel_proj, 2);
            bind_buf(enc, ctx, rel_tab, 3);
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((rel_extent + 63) / 64, (total_rh + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    for (int s = 0; s < a.num_streams; ++s) {
        const int r0 = a.row_off[s];
        const int r1 = (s + 1 < a.num_streams) ? a.row_off[s + 1] : total_rows;
        const int s_rows = r1 - r0;
        if (s_rows <= 0) continue;
        launch_rel_table_prefill(
            rel_raw + static_cast<size_t>(r0) * heads * d_rel,
            rel_scale, rel_proj, a.pos0[s],
            rel_tab + static_cast<size_t>(r0) * heads * rel_extent,
            s_rows, heads, d_rel, rel_extent, is_global, rel_clip, floor_pos, alpha, stream, a.meta[s]);
    }
}

void launch_kv_write_paged_k8v4_decode_meta(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    const DecodeStepMeta* d_meta, int global_visit_idx, int num_global_visits, int kv_heads,
    float qk_clip, float eps, DeviceStreamHandle stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    launch_kv_write_paged_k8v4_prefill(k_raw, v_raw, global_kv_slab, block_table, 0, 1,
                                       global_visit_idx, num_global_visits, kv_heads, qk_clip, eps,
                                       stream, host_kv_slab, vram_blocks, kv_is_k4v4, d_meta);
}

void launch_kv_write_paged_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* global_kv_slab, const int32_t* block_table,
    int pos0, int rows, int global_visit_idx, int num_global_visits, int kv_heads,
    float qk_clip, float eps, DeviceStreamHandle stream,
    uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    if (rows <= 0 || kv_heads <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("kv_write_paged_k8v4_gen_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlKvWriteArgs p{pos0, d_meta ? 1 : 0, host_kv_slab ? 1 : 0, vram_blocks,
                     global_visit_idx, num_global_visits, 0, kv_heads, kv_is_k4v4, 0, 0, qk_clip, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_raw, 0);
    bind_buf(enc, ctx, v_raw, 1);
    bind_buf(enc, ctx, global_kv_slab, 2);
    bind_buf(enc, ctx, host_kv_slab, 3);
    bind_buf(enc, ctx, block_table, 4);
    bind_buf(enc, ctx, d_meta, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void launch_kv_write_swa_k8v4_decode_meta(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* swa_rings_vram, const DecodeStepMeta* d_meta,
    int local_visit_idx, int window, int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream, int kv_is_k4v4) {
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("kv_write_swa_k8v4_gen_kernel");
    if (!pso) return;
    const size_t kv_in_bytes = static_cast<size_t>(kv_heads) * 128 * 2;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
    const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(k_raw, kv_in_bytes),
        MetalMemRange::make(v_raw, kv_in_bytes),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(swa_rings_vram ? (swa_rings_vram + static_cast<size_t>(local_visit_idx) * ring_bytes) : nullptr, ring_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlKvWriteArgs p{0, d_meta ? 1 : 0, 0, 0, local_visit_idx, 0, window, kv_heads, kv_is_k4v4, 0, 0, qk_clip, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_raw, 0);
    bind_buf(enc, ctx, v_raw, 1);
    bind_buf(enc, ctx, swa_rings_vram, 2);
    bind_buf(enc, ctx, d_meta, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void launch_kv_write_swa_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* swa_rings_vram,
    int pos0, int rows, int local_visit_idx, int window, int kv_heads, float qk_clip, float eps,
    DeviceStreamHandle stream, int kv_is_k4v4) {
    if (rows <= 0 || kv_heads <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("kv_write_swa_k8v4_gen_kernel");
    if (!pso) return;
    const size_t kv_in_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 128 * 2;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
    const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(k_raw, kv_in_bytes),
        MetalMemRange::make(v_raw, kv_in_bytes),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(swa_rings_vram ? (swa_rings_vram + static_cast<size_t>(local_visit_idx) * ring_bytes) : nullptr, ring_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlKvWriteArgs p{pos0, 0, 0, 0, local_visit_idx, 0, window, kv_heads, kv_is_k4v4, 0, 0, qk_clip, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_raw, 0);
    bind_buf(enc, ctx, v_raw, 1);
    bind_buf(enc, ctx, swa_rings_vram, 2);
    bind_buf(enc, ctx, nullptr, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void launch_kv_write_linear_k8v4_prefill(
    const bf16_t* k_raw, const bf16_t* v_raw, uint8_t* linear_kv_buf,
    int rows, int kv_heads, float qk_clip, float eps, DeviceStreamHandle stream, int kv_is_k4v4) {
    if (rows <= 0 || kv_heads <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("kv_write_linear_k8v4_kernel");
    if (!pso) return;
    const size_t kv_in_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 128 * 2;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
    const MetalMemRange reads[2] = {
        MetalMemRange::make(k_raw, kv_in_bytes),
        MetalMemRange::make(v_raw, kv_in_bytes),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(linear_kv_buf, static_cast<size_t>(rows) * tok_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlKvWriteArgs p{0, 0, 0, 0, 0, 0, 0, kv_heads, kv_is_k4v4, 0, 0, qk_clip, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_raw, 0);
    bind_buf(enc, ctx, v_raw, 1);
    bind_buf(enc, ctx, linear_kv_buf, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void launch_swa_commit_chunk_k8v4(
    const uint8_t* linear_kv_buf, uint8_t* swa_rings_vram,
    int pos0, int rows, int local_visit_idx, int window, int kv_heads,
    DeviceStreamHandle stream, int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    if (rows <= 0 || kv_heads <= 0) return;
    const int start_r = (rows > window) ? (rows - window) : 0;
    const int count_r = rows - start_r;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
    const int words = static_cast<int>(tok_bytes / 16);
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("swa_commit_chunk_k8v4_kernel");
    if (!pso) return;
    const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(linear_kv_buf, static_cast<size_t>(rows) * tok_bytes),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(swa_rings_vram ? (swa_rings_vram + static_cast<size_t>(local_visit_idx) * ring_bytes) : nullptr, ring_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlKvWriteArgs p{pos0, d_meta ? 1 : 0, 0, 0, local_visit_idx, 0, window, kv_heads, kv_is_k4v4,
                     start_r, count_r, 0.0f, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, linear_kv_buf, 0);
    bind_buf(enc, ctx, swa_rings_vram, 1);
    bind_buf(enc, ctx, d_meta, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((words + 255) / 256, count_r, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_paged_attn_k8v4_decode_meta(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* global_kv_slab, const int32_t* block_table,
    const DecodeStepMeta* d_meta, float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int global_visit_idx, int num_global_visits, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    const int num_splits = kAttnMaxSplits;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int flags = 1 | (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0);
    MtlAttnArgs p{0, 0, 1, num_splits, 1, global_visit_idx, num_global_visits, 0,
                  heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_raw, 0);
    bind_buf(enc, ctx, q_scale, 1);
    bind_buf(enc, ctx, rel_tab, 2);
    bind_buf(enc, ctx, global_kv_slab, 3);
    bind_buf(enc, ctx, host_kv_slab, 4);
    bind_buf(enc, ctx, block_table, 5);
    bind_buf(enc, ctx, d_meta, 6);
    bind_buf(enc, ctx, part_o, 7);
    bind_buf(enc, ctx, part_ml, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    ctx->emit_barrier_if_concurrent(enc);
    MtlAttnMergeArgs mp{heads, num_splits};
    [enc setComputePipelineState:pso_m];
    bind_buf(enc, ctx, part_o, 0);
    bind_buf(enc, ctx, part_ml, 1);
    bind_buf(enc, ctx, sink, 2);
    bind_buf(enc, ctx, gate, 3);
    bind_buf(enc, ctx, out, 4);
    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_swa_attn_k8v4_decode_meta(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta, float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int local_visit_idx, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, DeviceStreamHandle stream, int kv_is_k4v4) {
    const int num_splits = 8;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
    const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
    const size_t part_o_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float);
    const size_t part_ml_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2);
    {
        const MetalMemRange reads[4] = {
            MetalMemRange::make(q_raw, static_cast<size_t>(heads) * 128 * 2),
            MetalMemRange::make(rel_tab, static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2),
            MetalMemRange::make(swa_rings_vram ? (swa_rings_vram + static_cast<size_t>(local_visit_idx) * ring_bytes) : nullptr, ring_bytes),
            MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(part_o, part_o_bytes),
            MetalMemRange::make(part_ml, part_ml_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        const int flags = 1 | (rel_tab ? 2 : 0);
        MtlAttnArgs p{0, 0, 1, num_splits, 0, local_visit_idx, 0, window,
                      heads, kv_heads, rel_extent, kv_is_k4v4, 0, flags, qk_clip, 8192.0f, 0.0f};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, q_raw, 0);
        bind_buf(enc, ctx, q_scale, 1);
        bind_buf(enc, ctx, rel_tab, 2);
        bind_buf(enc, ctx, swa_rings_vram, 3);
        bind_buf(enc, ctx, nullptr, 4);
        bind_buf(enc, ctx, nullptr, 5);
        bind_buf(enc, ctx, d_meta, 6);
        bind_buf(enc, ctx, part_o, 7);
        bind_buf(enc, ctx, part_ml, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        const MetalMemRange reads[4] = {
            MetalMemRange::make(part_o, part_o_bytes),
            MetalMemRange::make(part_ml, part_ml_bytes),
            MetalMemRange::make(sink, static_cast<size_t>(heads) * 2),
            MetalMemRange::make(gate, static_cast<size_t>(heads) * 128 * 2),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(out, static_cast<size_t>(heads) * 128 * 2),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlAttnMergeArgs mp{heads, num_splits};
        [enc setComputePipelineState:pso_m];
        bind_buf(enc, ctx, part_o, 0);
        bind_buf(enc, ctx, part_ml, 1);
        bind_buf(enc, ctx, sink, 2);
        bind_buf(enc, ctx, gate, 3);
        bind_buf(enc, ctx, out, 4);
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void launch_attn_k8v4_prefill(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* kv_base, const int32_t* block_table,
    const uint8_t* swa_chunk_kv, bf16_t* out,
    int pos0, int rows, int is_global, int visit_sub_idx, int num_global_visits, int window,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream, const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    auto* ctx = get_ctx(stream);
    const int G = (kv_heads > 0) ? (heads / kv_heads) : 0;

    // Split-K SWA fast path for solo rows=1..8 at pos>=128 (or dynamic d_meta): 32 TGs across 20 cores instead of 4 TGs!
    if (is_global == 0 && rows <= 8 && heads <= 16 && kv_heads > 0 && G >= 1 && G <= 3 &&
        (d_meta != nullptr || pos0 >= 128)) {
        auto slot = ctx->swa_split_slot(0);
        if (slot) {
            const int num_splits = d_meta ? 8 : std::clamp((std::min(pos0 + rows, window) + 127) / 128, 2, 8);
            id<MTLComputePipelineState> pso = ctx->pipeline(
                rows == 1 ? "attn_k8v4_swa_split1_kernel" : "attn_k8v4_swa_split_kernel");
            id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
            if (pso && pso_m) {
                const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
                const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
                const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
                const size_t rel_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
                const int flags = (d_meta ? 1 : 0) | (rel_tab ? 2 : 0) | (swa_chunk_kv ? 8 : 0);
                MtlAttnArgs p{pos0, 0, rows, num_splits, 0, visit_sub_idx, num_global_visits, window,
                              heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
                {
                    const MetalMemRange r1[5] = {
                        MetalMemRange::make(q_raw, q_bytes),
                        MetalMemRange::make(rel_tab, rel_bytes),
                        MetalMemRange::make(kv_base ? (kv_base + static_cast<size_t>(visit_sub_idx) * ring_bytes) : nullptr, ring_bytes),
                        MetalMemRange::make(swa_chunk_kv, static_cast<size_t>(rows) * tok_bytes),
                        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
                    };
                    const MetalMemRange w1[2] = {
                        MetalMemRange::make(slot.o_ptr, slot.o_bytes),
                        MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
                    };
                    auto se = ctx->acquire_encoder_concurrent(r1, 5, w1, 2);
                    id<MTLComputeCommandEncoder> enc = se.enc;
                    if (!enc) return;
                    [enc setComputePipelineState:pso];
                    bind_buf(enc, ctx, q_raw, 0);
                    bind_buf(enc, ctx, q_scale, 1);
                    bind_buf(enc, ctx, rel_tab, 2);
                    bind_buf(enc, ctx, kv_base, 3);
                    bind_buf(enc, ctx, swa_chunk_kv, 4);
                    bind_buf(enc, ctx, d_meta, 5);
                    [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:6];
                    [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:7];
                    [enc setBytes:&p length:sizeof(p) atIndex:8];
                    const NSUInteger stg = (rows <= 4) ? 128 : 256;
                    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                }
                {
                    const MetalMemRange r2[4] = {
                        MetalMemRange::make(slot.o_ptr, slot.o_bytes),
                        MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
                        MetalMemRange::make(sink, static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2),
                        MetalMemRange::make(gate, q_bytes),
                    };
                    const MetalMemRange w2[1] = {
                        MetalMemRange::make(out, q_bytes),
                    };
                    auto se = ctx->acquire_encoder_concurrent(r2, 4, w2, 1);
                    id<MTLComputeCommandEncoder> enc = se.enc;
                    if (!enc) return;
                    MtlAttnMergeArgs mp{heads, num_splits};
                    [enc setComputePipelineState:pso_m];
                    [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
                    [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
                    bind_buf(enc, ctx, sink, 2);
                    bind_buf(enc, ctx, gate, 3);
                    bind_buf(enc, ctx, out, 4);
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return;
            }
        }
    }

    const bool use_flash_gqa = (rows >= 16 && kv_heads > 0 && (heads % kv_heads) == 0 && G >= 1 && G <= 3);
    const bool use_flash = (!use_flash_gqa && rows >= 32);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        use_flash_gqa ? "attn_k8v4_prefill_flash_gqa_kernel"
                      : (use_flash ? "attn_k8v4_prefill_flash_kernel" : "attn_k8v4_prefill_kernel"));
    if (!pso) return;
    auto se = [&]() {
        if (is_global == 0 && swa_chunk_kv != nullptr && kv_heads > 0) {
            const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
            const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
            const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
            const MetalMemRange reads[7] = {
                MetalMemRange::make(q_raw, q_bytes),
                MetalMemRange::make(rel_tab, static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2),
                MetalMemRange::make(sink, static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2),
                MetalMemRange::make(gate, q_bytes),
                MetalMemRange::make(kv_base ? (kv_base + static_cast<size_t>(visit_sub_idx) * ring_bytes) : nullptr, ring_bytes),
                MetalMemRange::make(swa_chunk_kv, static_cast<size_t>(rows) * tok_bytes),
                MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
            };
            const MetalMemRange writes[1] = {
                MetalMemRange::make(out, q_bytes),
            };
            return ctx->acquire_encoder_concurrent(reads, 7, writes, 1);
        }
        return ctx->acquire_encoder();
    }();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int flags = (d_meta ? 1 : 0) | (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0) | (swa_chunk_kv ? 8 : 0);
    MtlAttnArgs p{pos0, 0, rows, 1, is_global, visit_sub_idx, num_global_visits, window,
                  heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_raw, 0);
    bind_buf(enc, ctx, q_scale, 1);
    bind_buf(enc, ctx, rel_tab, 2);
    bind_buf(enc, ctx, sink, 3);
    bind_buf(enc, ctx, gate, 4);
    bind_buf(enc, ctx, kv_base, 5);
    bind_buf(enc, ctx, host_kv_slab, 6);
    bind_buf(enc, ctx, block_table, 7);
    bind_buf(enc, ctx, swa_chunk_kv, 8);
    bind_buf(enc, ctx, out, 9);
    bind_buf(enc, ctx, d_meta, 10);
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    if (use_flash_gqa) {
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31) / 32, kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(G * 128), 1, 1)];
    } else if (use_flash) {
        [enc dispatchThreadgroups:MTLSizeMake((rows + 31) / 32, heads, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const NSUInteger ptg = (rows <= 4) ? 128 : 256;
        const int n_warps = static_cast<int>(ptg >> 5);
        [enc dispatchThreadgroups:MTLSizeMake((rows + n_warps - 1) / n_warps, kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(ptg, 1, 1)];
    }
}

void launch_attn_k8v4_global_verify_split(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* global_kv_slab, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int pos0, int rows, int global_visit_idx, int num_global_visits,
    int heads, int kv_heads, int rel_extent, float qk_clip, float floor_pos, float alpha,
    DeviceStreamHandle stream, const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4,
    const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    int num_splits = kAttnMaxSplits;
    if (!d_meta) {
        num_splits = std::clamp((pos0 + rows + 255) / 256, 1, kAttnMaxSplits);
    }
    auto* ctx = get_ctx(stream);
    // Fast 4-warp zero-SMEM register decode path for rows==1 (4-Way Batched Plain at 8K/30K!)
    if (rows == 1 && d_meta == nullptr) {
        id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
        id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
        if (!pso || !pso_m) return;
        auto se = ctx->acquire_encoder();
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        const int flags = (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0);
        MtlAttnArgs p{pos0, pos0 + 1, 1, num_splits, 1, global_visit_idx, num_global_visits, 0,
                      heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, q_raw, 0);
        bind_buf(enc, ctx, q_scale, 1);
        bind_buf(enc, ctx, rel_tab, 2);
        bind_buf(enc, ctx, global_kv_slab, 3);
        bind_buf(enc, ctx, host_kv_slab, 4);
        bind_buf(enc, ctx, block_table, 5);
        bind_buf(enc, ctx, nullptr, 6);
        bind_buf(enc, ctx, part_o, 7);
        bind_buf(enc, ctx, part_ml, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        ctx->emit_barrier_if_concurrent(enc);
        MtlAttnMergeArgs mp{heads, num_splits};
        [enc setComputePipelineState:pso_m];
        bind_buf(enc, ctx, part_o, 0);
        bind_buf(enc, ctx, part_ml, 1);
        bind_buf(enc, ctx, sink, 2);
        bind_buf(enc, ctx, gate, 3);
        bind_buf(enc, ctx, out, 4);
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_global_verify_split_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int flags = (d_meta ? 1 : 0) | (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0);
    MtlAttnArgs p{pos0, 0, rows, num_splits, 1, global_visit_idx, num_global_visits, 0,
                  heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_raw, 0);
    bind_buf(enc, ctx, q_scale, 1);
    bind_buf(enc, ctx, rel_tab, 2);
    bind_buf(enc, ctx, global_kv_slab, 3);
    bind_buf(enc, ctx, host_kv_slab, 4);
    bind_buf(enc, ctx, block_table, 5);
    bind_buf(enc, ctx, part_o, 6);
    bind_buf(enc, ctx, part_ml, 7);
    bind_buf(enc, ctx, d_meta, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    const NSUInteger split_tg = (rows <= 4) ? 128 : 256;
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(split_tg, 1, 1)];

    ctx->emit_barrier_if_concurrent(enc);
    MtlAttnMergeArgs mp{heads, num_splits};
    [enc setComputePipelineState:pso_m];
    bind_buf(enc, ctx, part_o, 0);
    bind_buf(enc, ctx, part_ml, 1);
    bind_buf(enc, ctx, sink, 2);
    bind_buf(enc, ctx, gate, 3);
    bind_buf(enc, ctx, out, 4);
    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const bf16_t* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, DeviceStreamHandle stream) {
    if (num_streams <= 0 || num_streams > kMaxMultiStreams) return;
    auto* ctx = get_ctx(stream);
    const int G = (kv_heads > 0) ? (heads / kv_heads) : 0;

    // Concurrent multi-stream Split-K SWA: Pass 1 runs ALL streams (up to 8) into disjoint split slots -> 1 barrier -> Pass 2 merges ALL streams!
    bool use_multi_split = (num_streams <= kMaxMultiStreams && heads <= 16 && kv_heads > 0 && G >= 1 && G <= 3);
    bool any_split_worthy = false;
    if (use_multi_split) {
        for (int s = 0; s < num_streams; ++s) {
            if (a.rows[s] <= 0) continue;
            if (a.rows[s] > 8) { use_multi_split = false; break; }
            if (a.meta[s] != nullptr || a.pos0[s] >= 128) any_split_worthy = true;
        }
    }
    if (use_multi_split && any_split_worthy) {
        id<MTLComputePipelineState> pso1 = ctx->pipeline("attn_k8v4_swa_split1_kernel");
        id<MTLComputePipelineState> psoN = ctx->pipeline("attn_k8v4_swa_split_kernel");
        id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
        if (pso1 && psoN && pso_m) {
            MetalStreamContext::SwaSplitSlot slots[kMaxMultiStreams];
            int nsplits[kMaxMultiStreams] = {1, 1, 1, 1, 1, 1, 1, 1};
            bool slots_ok = true;
            for (int s = 0; s < num_streams; ++s) {
                if (a.rows[s] <= 0) continue;
                slots[s] = ctx->swa_split_slot(s);
                if (!slots[s]) { slots_ok = false; break; }
                const int max_sp = (num_streams >= 3) ? 4 : 8;
                nsplits[s] = a.meta[s] ? max_sp
                                       : std::clamp((std::min(a.pos0[s] + a.rows[s], window) + 127) / 128, 1, max_sp);
            }
            if (slots_ok) {
                const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
                const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
                // Pass 1: all active streams compute split partials concurrently into disjoint slots[s]
                for (int s = 0; s < num_streams; ++s) {
                    const int r = a.rows[s];
                    if (r <= 0) continue;
                    const size_t q_bytes = static_cast<size_t>(r) * static_cast<size_t>(heads) * 128 * 2;
                    const size_t rel_bytes = static_cast<size_t>(r) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
                    const MetalMemRange r1[5] = {
                        MetalMemRange::make(a.q_raw[s], q_bytes),
                        MetalMemRange::make(a.rel_tab[s], rel_bytes),
                        MetalMemRange::make(a.ring[s] ? (a.ring[s] + static_cast<size_t>(visit_sub_idx) * ring_bytes) : nullptr, ring_bytes),
                        MetalMemRange::make(a.chunk[s], static_cast<size_t>(r) * tok_bytes),
                        MetalMemRange::make(a.meta[s], sizeof(DecodeStepMeta)),
                    };
                    const MetalMemRange w1[2] = {
                        MetalMemRange::make(slots[s].o_ptr, slots[s].o_bytes),
                        MetalMemRange::make(slots[s].ml_ptr, slots[s].ml_bytes),
                    };
                    auto se = ctx->acquire_encoder_concurrent(r1, 5, w1, 2);
                    id<MTLComputeCommandEncoder> enc = se.enc;
                    if (!enc) return;
                    const int flags = (a.meta[s] ? 1 : 0) | (a.rel_tab[s] ? 2 : 0) | (a.chunk[s] ? 8 : 0);
                    MtlAttnArgs p{a.pos0[s], 0, r, nsplits[s], 0, visit_sub_idx, num_global_visits, window,
                                  heads, kv_heads, rel_extent, kv_is_k4v4, 0, flags, qk_clip, floor_pos, alpha};
                    [enc setComputePipelineState:(r == 1 ? pso1 : psoN)];
                    bind_buf(enc, ctx, a.q_raw[s], 0);
                    bind_buf(enc, ctx, q_scale, 1);
                    bind_buf(enc, ctx, a.rel_tab[s], 2);
                    bind_buf(enc, ctx, a.ring[s], 3);
                    bind_buf(enc, ctx, a.chunk[s], 4);
                    bind_buf(enc, ctx, a.meta[s], 5);
                    [enc setBuffer:slots[s].o_buf offset:slots[s].o_off atIndex:6];
                    [enc setBuffer:slots[s].ml_buf offset:slots[s].ml_off atIndex:7];
                    [enc setBytes:&p length:sizeof(p) atIndex:8];
                    const NSUInteger stg = (r <= 4) ? 128 : 256;
                    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, nsplits[s], 1)
                        threadsPerThreadgroup:MTLSizeMake(stg, 1, 1)];
                }
                // Pass 2: all active streams merge concurrently (1 single RAW barrier on slots[0] covers all!)
                for (int s = 0; s < num_streams; ++s) {
                    const int r = a.rows[s];
                    if (r <= 0) continue;
                    const size_t q_bytes = static_cast<size_t>(r) * static_cast<size_t>(heads) * 128 * 2;
                    const MetalMemRange r2[4] = {
                        MetalMemRange::make(slots[s].o_ptr, slots[s].o_bytes),
                        MetalMemRange::make(slots[s].ml_ptr, slots[s].ml_bytes),
                        MetalMemRange::make(a.sink[s], static_cast<size_t>(r) * static_cast<size_t>(heads) * 2),
                        MetalMemRange::make(a.gate[s], q_bytes),
                    };
                    const MetalMemRange w2[1] = {
                        MetalMemRange::make(a.out[s], q_bytes),
                    };
                    auto se = ctx->acquire_encoder_concurrent(r2, 4, w2, 1);
                    id<MTLComputeCommandEncoder> enc = se.enc;
                    if (!enc) return;
                    MtlAttnMergeArgs mp{heads, nsplits[s]};
                    [enc setComputePipelineState:pso_m];
                    [enc setBuffer:slots[s].o_buf offset:slots[s].o_off atIndex:0];
                    [enc setBuffer:slots[s].ml_buf offset:slots[s].ml_off atIndex:1];
                    bind_buf(enc, ctx, a.sink[s], 2);
                    bind_buf(enc, ctx, a.gate[s], 3);
                    bind_buf(enc, ctx, a.out[s], 4);
                    [enc setBytes:&mp length:sizeof(mp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(heads, r, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return;
            }
        }
    }

    for (int s = 0; s < num_streams; ++s) {
        if (a.rows[s] <= 0) continue;
        launch_attn_k8v4_prefill(
            a.q_raw[s], q_scale, a.rel_tab[s], a.sink[s], a.gate[s], a.ring[s], nullptr, a.chunk[s],
            a.out[s], a.pos0[s], a.rows[s], 0, visit_sub_idx, num_global_visits, window,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, stream, nullptr, 0, kv_is_k4v4, a.meta[s]);
    }
}

void launch_gemm_q6_g32_prefill(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    if (rows == 1) {
        launch_gemv_q6_g32(x, lo4, hi2, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    if ((K & 63) != 0) {
        launch_gemv_batch_q6_g32(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K, stream);
        return;
    }
    auto* ctx = get_ctx(stream);
    MtlGemvArgs p{rows, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    const MetalMemRange reads[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(K) * 2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(N) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(rows) * static_cast<size_t>(N) * 4),
    };
    if (rows <= 16) {
        const NSUInteger vec_tg = (N <= 1024) ? 32 : 64;
        const int vec_rows_per_tg = static_cast<int>(vec_tg >> 3);
        const char* kname = "gemm_q6_g32_m16_kernel";
        MTLSize grid = MTLSizeMake((N + 15) / 16, 1, 1);
        MTLSize tg = MTLSizeMake(64, 1, 1);
        if (rows == 2) {
            if (N > 1024 && N <= 4096) {
                kname = "gemv_q6_g32_r2_w32_kernel";
                grid = MTLSizeMake((N + 1) / 2, 1, 1);
                tg = MTLSizeMake(64, 1, 1);
            } else {
                kname = "gemv_q6_g32_r2_kernel";
                grid = MTLSizeMake((N + 7) / 8, 1, 1);
                tg = MTLSizeMake(64, 1, 1);
            }
        } else if (rows <= 4) {
            kname = "gemv_q6_g32_r4_kernel";
            grid = MTLSizeMake((N + vec_rows_per_tg - 1) / vec_rows_per_tg, 1, 1);
            tg = MTLSizeMake(vec_tg, 1, 1);
        } else if (rows == 5 && N <= 4096) {
            kname = "gemv_q6_g32_r5_kernel";
            grid = MTLSizeMake((N + vec_rows_per_tg - 1) / vec_rows_per_tg, 1, 1);
            tg = MTLSizeMake(vec_tg, 1, 1);
        } else if (N > 4096) {
            kname = "gemm_q6_g32_m16_bn32_kernel";
            grid = MTLSizeMake((N + 31) / 32, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else if (rows <= 12 || N <= 1536) {
            kname = "gemv_q6_g32_r4_kernel";
            grid = MTLSizeMake((N + vec_rows_per_tg - 1) / vec_rows_per_tg, (rows + 3) / 4, 1);
            tg = MTLSizeMake(vec_tg, 1, 1);
        }
        id<MTLComputePipelineState> pso = ctx->pipeline(kname);
        if (!pso) return;
        auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, lo4, 1);
        bind_buf(enc, ctx, hi2, 2);
        bind_buf(enc, ctx, scales, 3);
        bind_buf(enc, ctx, out_bf16, 4);
        bind_buf(enc, ctx, out_fp32, 5);
        [enc setBytes:&p length:sizeof(p) atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }
    const bool use_m64 = (rows >= 64);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        use_m64 ? "gemm_q6_g32_prefill_m64_kernel" : "gemm_q6_g32_prefill_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, lo4, 1);
    bind_buf(enc, ctx, hi2, 2);
    bind_buf(enc, ctx, scales, 3);
    bind_buf(enc, ctx, out_bf16, 4);
    bind_buf(enc, ctx, out_fp32, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, use_m64 ? ((rows + 63) / 64) : ((rows + 31) / 32), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_gemm_q8_g32_prefill(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    if (rows == 1) {
        launch_gemv_q8_g32(x, codes, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    if ((K & 63) != 0) {
        launch_gemv_batch_q8_g32(x, codes, scales, out_bf16, out_fp32, rows, N, K, stream);
        return;
    }
    auto* ctx = get_ctx(stream);
    MtlGemvArgs p{rows, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    const MetalMemRange reads[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(K) * 2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(N) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(rows) * static_cast<size_t>(N) * 4),
    };
    if (rows <= 16) {
        id<MTLComputePipelineState> pso = ctx->pipeline("gemm_q8_g32_m16_kernel");
        if (!pso) return;
        auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, codes, 1);
        bind_buf(enc, ctx, scales, 2);
        bind_buf(enc, ctx, out_bf16, 3);
        bind_buf(enc, ctx, out_fp32, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> pso = ctx->pipeline("gemm_q8_g32_prefill_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, codes, 1);
    bind_buf(enc, ctx, scales, 2);
    bind_buf(enc, ctx, out_bf16, 3);
    bind_buf(enc, ctx, out_fp32, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (rows + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_gemm_bf16_prefill(
    const bf16_t* x, const bf16_t* w, bf16_t* out_bf16, float* out_fp32,
    int rows, int N, int K, DeviceStreamHandle stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    MtlGemvArgs p{rows, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    const MetalMemRange reads[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(K) * 2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(N) * 2),
        MetalMemRange::make(out_fp32, static_cast<size_t>(rows) * static_cast<size_t>(N) * 4),
    };
    if (rows <= 16 || (rows <= 32 && N <= 256) || ((K & 31) != 0)) {
        id<MTLComputePipelineState> pso = ctx->pipeline("gemv_batch_bf16_kernel");
        if (!pso) return;
        auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, w, 1);
        bind_buf(enc, ctx, out_bf16, 2);
        bind_buf(enc, ctx, out_fp32, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N, (rows + 3) / 4, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    id<MTLComputePipelineState> pso = ctx->pipeline("gemm_bf16_prefill_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, w, 1);
    bind_buf(enc, ctx, out_bf16, 2);
    bind_buf(enc, ctx, out_fp32, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (rows + 31) / 32, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_moe_plan(
    const int32_t* pick, int32_t* items, int32_t* members, int32_t* item_count,
    int rows, int top_k, int E, int tile, DeviceStreamHandle stream) {
    if (rows <= 0 || top_k <= 0 || E <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_plan_kernel");
    if (!pso) return;
    const size_t total_pairs = static_cast<size_t>(rows) * static_cast<size_t>(top_k);
    const size_t eff_tile = static_cast<size_t>(std::max(1, tile));
    const size_t max_items_ub = static_cast<size_t>(E) + (total_pairs + eff_tile - 1) / eff_tile;
    const MetalMemRange reads[1] = {
        MetalMemRange::make(pick, total_pairs * 4),
    };
    const MetalMemRange writes[3] = {
        MetalMemRange::make(items, max_items_ub * 12),
        MetalMemRange::make(members, total_pairs * 4),
        MetalMemRange::make(item_count, 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 3);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoePlanArgs p{rows, top_k, E, tile};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, pick, 0);
    bind_buf(enc, ctx, items, 1);
    bind_buf(enc, ctx, members, 2);
    bind_buf(enc, ctx, item_count, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

namespace {
void dispatch_moe_nvfp4_grouped(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* out, int max_items, int top_k, int M_or_N, int K, int is_w13,
    float gate_cap, float up_cap, bool is_m16, DeviceStreamHandle stream) {
    if (max_items <= 0 || M_or_N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        is_m16 ? "moe_nvfp4_grouped_m16_kernel" : "moe_nvfp4_grouped_kernel");
    if (!pso) return;
    const size_t max_pairs = static_cast<size_t>(max_items) * static_cast<size_t>(is_m16 ? 16 : 64);
    const size_t x_rows_ub = is_w13 ? std::max<size_t>(1, max_pairs / static_cast<size_t>(std::max(1, top_k))) : max_pairs;
    const MetalMemRange reads[4] = {
        MetalMemRange::make(x, x_rows_ub * static_cast<size_t>(K) * 2),
        MetalMemRange::make(items, static_cast<size_t>(max_items) * 12),
        MetalMemRange::make(item_count, 4),
        MetalMemRange::make(members, max_pairs * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, max_pairs * static_cast<size_t>(M_or_N) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int N_tot = is_w13 ? (2 * M_or_N) : M_or_N;
    MtlMoeGroupArgs p{top_k, M_or_N, K, is_w13, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, items, 1);
    bind_buf(enc, ctx, item_count, 2);
    bind_buf(enc, ctx, members, 3);
    bind_buf(enc, ctx, codes, 4);
    bind_buf(enc, ctx, scales, 5);
    bind_buf(enc, ctx, amax, 6);
    bind_buf(enc, ctx, outer_den, 7);
    bind_buf(enc, ctx, out, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    if (is_m16) {
        [enc dispatchThreadgroups:MTLSizeMake((N_tot + 15) / 16, max_items, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((N_tot + 63) / 64, max_items, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void dispatch_moe_nf3_grouped(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* out, int max_items, int top_k, int M_or_N, int K, int is_w13,
    float gate_cap, float up_cap, bool is_m16, DeviceStreamHandle stream) {
    if (max_items <= 0 || M_or_N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        is_m16 ? "moe_nf3_grouped_m16_kernel" : "moe_nf3_grouped_kernel");
    if (!pso) return;
    const size_t max_pairs = static_cast<size_t>(max_items) * static_cast<size_t>(is_m16 ? 16 : 64);
    const size_t x_rows_ub = is_w13 ? std::max<size_t>(1, max_pairs / static_cast<size_t>(std::max(1, top_k))) : max_pairs;
    const MetalMemRange reads[4] = {
        MetalMemRange::make(x, x_rows_ub * static_cast<size_t>(K) * 2),
        MetalMemRange::make(items, static_cast<size_t>(max_items) * 12),
        MetalMemRange::make(item_count, 4),
        MetalMemRange::make(members, max_pairs * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, max_pairs * static_cast<size_t>(M_or_N) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int N_tot = is_w13 ? (2 * M_or_N) : M_or_N;
    MtlMoeGroupArgs p{top_k, M_or_N, K, is_w13, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, items, 1);
    bind_buf(enc, ctx, item_count, 2);
    bind_buf(enc, ctx, members, 3);
    bind_buf(enc, ctx, lo2, 4);
    bind_buf(enc, ctx, hi1, 5);
    bind_buf(enc, ctx, scales, 6);
    bind_buf(enc, ctx, outer, 7);
    bind_buf(enc, ctx, out, 8);
    [enc setBytes:&p length:sizeof(p) atIndex:9];
    if (is_m16) {
        [enc dispatchThreadgroups:MTLSizeMake((N_tot + 31) / 32, max_items, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((N_tot + 63) / 64, max_items, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void dispatch_moe_mxfp8_grouped(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, bf16_t* out,
    int max_items, int top_k, int M_or_N, int K, int is_w13,
    float gate_cap, float up_cap, DeviceStreamHandle stream) {
    if (max_items <= 0 || M_or_N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_mxfp8_grouped_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int N_tot = is_w13 ? (2 * M_or_N) : M_or_N;
    MtlMoeGroupArgs p{top_k, M_or_N, K, is_w13, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, items, 1);
    bind_buf(enc, ctx, item_count, 2);
    bind_buf(enc, ctx, members, 3);
    bind_buf(enc, ctx, codes, 4);
    bind_buf(enc, ctx, scales, 5);
    bind_buf(enc, ctx, out, 6);
    [enc setBytes:&p length:sizeof(p) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((N_tot + 63) / 64, max_items, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
}  // namespace

void launch_moe_nvfp4_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    // E=128 experts: rows<=64 (max_items<=136) -> hybrid m16; rows>=128 (incl. --chunk 512, max_items=192) -> BM=64xBN=64 MMA!
    const bool use_m16 = (max_items <= 136);
    dispatch_moe_nvfp4_grouped(x, items, item_count, members, codes, scales, amax, outer_den,
                               act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, use_m16, stream);
}

void launch_moe_nvfp4_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    const bool use_m16 = (max_items <= 136);
    dispatch_moe_nvfp4_grouped(act, items, item_count, members, codes, scales, amax, outer_den,
                               scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, use_m16, stream);
}

void launch_moe_nvfp4_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    dispatch_moe_nvfp4_grouped(x, items, item_count, members, codes, scales, amax, outer_den,
                               act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, true, stream);
}

void launch_moe_nvfp4_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    dispatch_moe_nvfp4_grouped(act, items, item_count, members, codes, scales, amax, outer_den,
                               scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, true, stream);
}

void launch_moe_nf3_w13_swiglu_m16(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    dispatch_moe_nf3_grouped(x, items, item_count, members, lo2, hi1, scales, outer,
                             act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, true, stream);
}

void launch_moe_nf3_w2_m16(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    dispatch_moe_nf3_grouped(act, items, item_count, members, lo2, hi1, scales, outer,
                             scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, true, stream);
}

void launch_moe_nf3_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    const bool use_m16 = (max_items <= 136);
    dispatch_moe_nf3_grouped(x, items, item_count, members, lo2, hi1, scales, outer,
                             act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, use_m16, stream);
}

void launch_moe_nf3_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    const bool use_m16 = (max_items <= 136);
    dispatch_moe_nf3_grouped(act, items, item_count, members, lo2, hi1, scales, outer,
                             scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, use_m16, stream);
}

void launch_moe_nvfp4_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    dispatch_moe_nvfp4_grouped(x, items, item_count, members, codes, scales, amax, outer_den,
                               act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, true, stream);
}

void launch_moe_nvfp4_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, const float* amax, const float* outer_den,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    dispatch_moe_nvfp4_grouped(act, items, item_count, members, codes, scales, amax, outer_den,
                               scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, true, stream);
}

void launch_moe_nf3_w13_swiglu_verify(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* act_out, int max_items, int top_k, int M, int K, float gate_cap, float up_cap,
    DeviceStreamHandle stream) {
    dispatch_moe_nf3_grouped(x, items, item_count, members, lo2, hi1, scales, outer,
                             act_out, max_items, top_k, M, K, 1, gate_cap, up_cap, true, stream);
}

void launch_moe_nf3_w2_verify(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint32_t* lo2, const uint32_t* hi1, const uint8_t* scales, const float* outer,
    bf16_t* scratch_w2, int max_items, int N, int K, DeviceStreamHandle stream) {
    dispatch_moe_nf3_grouped(act, items, item_count, members, lo2, hi1, scales, outer,
                             scratch_w2, max_items, 1, N, K, 0, 0.0f, 0.0f, true, stream);
}

void launch_moe_mxfp8_w13_swiglu_decode(
    const bf16_t* x, const int32_t* expert_ids, const uint8_t* codes, const uint8_t* scales,
    bf16_t* out, int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    if (top_k <= 0 || M <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_mxfp8_w13_swiglu_decode_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoeDecodeArgs p{top_k, M, K, 0, gate_cap, up_cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, expert_ids, 1);
    bind_buf(enc, ctx, codes, 2);
    bind_buf(enc, ctx, scales, 3);
    bind_buf(enc, ctx, out, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((M + 15) / 16, top_k, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_moe_mxfp8_w2_combine_decode(
    const bf16_t* act, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* codes, const uint8_t* scales,
    bf16_t* scratch_w2, bf16_t* out, int top_k, int N, int K, DeviceStreamHandle stream) {
    if (top_k <= 0 || N <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_mxfp8_w2_decode_kernel");
    if (!pso) return;
    {
        auto se = ctx->acquire_encoder();
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlMoeDecodeArgs p{top_k, N, K, 0, 0.0f, 0.0f};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, act, 0);
        bind_buf(enc, ctx, expert_ids, 1);
        bind_buf(enc, ctx, codes, 2);
        bind_buf(enc, ctx, scales, 3);
        bind_buf(enc, ctx, scratch_w2, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
}

void launch_moe_mxfp8_w13_swiglu_prefill(
    const bf16_t* x, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, bf16_t* act_out,
    int max_items, int top_k, int M, int K, float gate_cap, float up_cap, DeviceStreamHandle stream) {
    dispatch_moe_mxfp8_grouped(x, items, item_count, members, codes, scales, act_out,
                               max_items, top_k, M, K, 1, gate_cap, up_cap, stream);
}

void launch_moe_mxfp8_w2_prefill(
    const bf16_t* act, const int32_t* items, const int32_t* item_count, const int32_t* members,
    const uint8_t* codes, const uint8_t* scales, bf16_t* scratch_w2,
    int max_items, int N, int K, DeviceStreamHandle stream) {
    dispatch_moe_mxfp8_grouped(act, items, item_count, members, codes, scales, scratch_w2,
                               max_items, 1, N, K, 0, 0.0f, 0.0f, stream);
}

void launch_moe_combine_batch(
    const bf16_t* scratch_w2, const int32_t* pick, const float* wts,
    bf16_t* out, int rows, int top_k, int N, DeviceStreamHandle stream) {
    if (rows <= 0 || top_k <= 0 || N <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_combine_batch_kernel");
    if (!pso) return;
    const size_t rk = static_cast<size_t>(rows) * static_cast<size_t>(top_k);
    const MetalMemRange reads[3] = {
        MetalMemRange::make(scratch_w2, rk * static_cast<size_t>(N) * 2),
        MetalMemRange::make(pick, rk * 4),
        MetalMemRange::make(wts, rk * 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, static_cast<size_t>(rows) * static_cast<size_t>(N) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlMoeCombineArgs p{rows, top_k, N, 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, scratch_w2, 0);
    bind_buf(enc, ctx, pick, 1);
    bind_buf(enc, ctx, wts, 2);
    bind_buf(enc, ctx, out, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255) / 256, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_softcap_fp32(float* x, int64_t n, float cap, DeviceStreamHandle stream) {
    if (n <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("softcap_fp32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlSoftcapArgs p{n, cap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_top1_fp32(
    const float* x, int64_t stride, int n, int rows,
    float* out_val, int32_t* out_id, DeviceStreamHandle stream) {
    if (rows <= 0 || n <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("top1_fp32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlTop1Args p{stride, n, out_val ? 1 : 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, out_val, 1);
    bind_buf(enc, ctx, out_id, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

void report_moe_m16_kernel_attrs() {
    std::printf("[MetalBackend] Grouped MoE uses coalesced FP32 LUT verify + Apple9 simdgroup_matrix BM32xBN64 prefill (7.75 KiB SRAM)\n");
}

void launch_gpu_spin_us(int us, DeviceStreamHandle) {
    if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
}

void launch_hash4(const HashJob4& j, int n, unsigned long long* out, DeviceStreamHandle stream) {
    if (n <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("hash1_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    for (int s = 0; s < n && s < 4; ++s) {
        const uint64_t n_u32 = static_cast<uint64_t>(j.bytes[s] / 4);
        bind_buf(enc, ctx, j.p[s], 0);
        bind_buf(enc, ctx, out + s, 1);
        [enc setBytes:&n_u32 length:sizeof(n_u32) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

// =============================================================================
// Phase 5 Kernels: Rewind & DSpark Block-8 Drafter
// =============================================================================
void launch_swa_backup_slots(
    const uint8_t* swa_rings_vram, uint8_t* backup_buf,
    int pos0, int count, int num_local_visits, int window, int kv_heads,
    DeviceStreamHandle stream, int kv_is_k4v4, const DecodeStepMeta* d_meta) {
    if (count <= 0 || num_local_visits <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("swa_backup_slots_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int tok_bytes = kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208);
    MtlSwaRewindArgs p{pos0, 0, count, num_local_visits, window, tok_bytes, d_meta ? 1 : 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, swa_rings_vram, 0);
    bind_buf(enc, ctx, backup_buf, 1);
    bind_buf(enc, ctx, d_meta, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(count, num_local_visits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_swa_restore_slots(
    const uint8_t* backup_buf, uint8_t* swa_rings_vram,
    int pos0, int accepted, int count, int num_local_visits, int window, int kv_heads,
    DeviceStreamHandle stream, int kv_is_k4v4) {
    const int rem = count - accepted;
    if (rem <= 0 || num_local_visits <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("swa_restore_slots_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int tok_bytes = kv_heads * ((kv_is_k4v4 & 1) ? 144 : 208);
    MtlSwaRewindArgs p{pos0, accepted, count, num_local_visits, window, tok_bytes, 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, backup_buf, 0);
    bind_buf(enc, ctx, swa_rings_vram, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rem, num_local_visits, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_sconv_rewind_from_history(
    float* conv_state_vram, const float* conv_backup_vram, const bf16_t* saved_x,
    int accepted, int max_count, int num_visits, int C, int kv_width,
    DeviceStreamHandle stream) {
    if (num_visits <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_rewind_from_history_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int total_ch = 2 * C + 2 * kv_width;
    MtlSconvRewindArgs p{accepted, max_count, num_visits, C, kv_width};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, conv_state_vram, 0);
    bind_buf(enc, ctx, conv_backup_vram, 1);
    bind_buf(enc, ctx, saved_x, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((total_ch + 255) / 256, num_visits, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_scatter_tap(
    const bf16_t* src_bf16, bf16_t* dst_taps, int rows, int tap_idx, int num_taps, int C,
    DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_scatter_tap_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkTapArgs p{rows, tap_idx, num_taps, C, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, src_bf16, 0);
    bind_buf(enc, ctx, dst_taps, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_mix_rmsnorm(
    const bf16_t* targets, const float* alpha, const bf16_t* weight, bf16_t* out,
    int rows, int num_taps, int C, float eps, DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_mix_rmsnorm_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkTapArgs p{rows, 0, num_taps, C, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, targets, 0);
    bind_buf(enc, ctx, alpha, 1);
    bind_buf(enc, ctx, weight, 2);
    bind_buf(enc, ctx, out, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_qk_norm_rope(
    bf16_t* q_bf16, bf16_t* k_bf16, const bf16_t* q_norm_w, const bf16_t* k_norm_w,
    int pos0, int rows, int num_q_heads, int num_kv_heads, int head_dim,
    float rope_theta, float eps, DeviceStreamHandle stream, const DecodeStepMeta* d_meta) {
    if (rows <= 0) return;
    const int total_h = (q_bf16 ? num_q_heads : 0) + (k_bf16 ? num_kv_heads : 0);
    if (total_h <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_qk_norm_rope_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkRopeArgs p{pos0, num_q_heads, num_kv_heads, head_dim, q_bf16 ? 1 : 0, d_meta ? 1 : 0, rope_theta, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_bf16, 0);
    bind_buf(enc, ctx, k_bf16, 1);
    bind_buf(enc, ctx, q_norm_w, 2);
    bind_buf(enc, ctx, k_norm_w, 3);
    bind_buf(enc, ctx, d_meta, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, total_h, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim / 2, 1, 1)];
}

void launch_dspark_add_rmsnorm(
    const bf16_t* x, bf16_t* residual, const bf16_t* norm_w, bf16_t* out,
    int rows, int C, float eps, DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_add_rmsnorm_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkTapArgs p{rows, 0, 0, C, eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, residual, 1);
    bind_buf(enc, ctx, norm_w, 2);
    bind_buf(enc, ctx, out, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_silu_mul(
    const bf16_t* gate, const bf16_t* up, bf16_t* out, int64_t n_elems, DeviceStreamHandle stream) {
    if (n_elems <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_silu_mul_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, gate, 0);
    bind_buf(enc, ctx, up, 1);
    bind_buf(enc, ctx, out, 2);
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_elems + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_kv_write_local_bf16(
    const bf16_t* k_bf16, const bf16_t* v_bf16, bf16_t* local_ring,
    int pos0, int rows, int local_idx, int window, int kv_heads, int head_dim, DeviceStreamHandle stream) {
    if (rows <= 0) return;
    const int kv_width = kv_heads * head_dim;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_kv_write_local_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkKvArgs p{pos0, rows, local_idx, window, kv_width, kv_heads};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_bf16, 0);
    bind_buf(enc, ctx, v_bf16, 1);
    bind_buf(enc, ctx, local_ring, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((kv_width + 255) / 256, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_kv_write_global_q8(
    const bf16_t* k_bf16, const bf16_t* v_bf16, uint8_t* global_kv_slab, const int32_t* block_table,
    int rel_pos0, int rows, int kv_heads, int, DeviceStreamHandle stream) {
    if (rows <= 0 || kv_heads <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_kv_write_global_q8_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkKvArgs p{rel_pos0, rows, 0, 0, kv_heads * 128, kv_heads};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_bf16, 0);
    bind_buf(enc, ctx, v_bf16, 1);
    bind_buf(enc, ctx, global_kv_slab, 2);
    bind_buf(enc, ctx, block_table, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, kv_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_dspark_block_attn(
    const bf16_t* q_bf16, const bf16_t* blk_k, const bf16_t* blk_v,
    const void* ctx_kv_base, const int32_t* block_table,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out_bf16,
    int ctx_start, int pos0, int block_size, int is_local, int local_idx, int window,
    int heads, int kv_heads, DeviceStreamHandle stream, const DecodeStepMeta* d_meta) {
    if (block_size <= 0) return;
    int num_splits = kAttnMaxSplits;
    if (!d_meta) {
        const int ctx_lo = std::max(ctx_start, is_local ? std::max(0, pos0 - window) : 0);
        const int total_keys = std::max(0, pos0 - ctx_lo) + block_size;
        num_splits = std::clamp((total_keys + 255) / 256, 1, is_local ? 8 : kAttnMaxSplits);
    } else if (is_local) {
        num_splits = 8;
    }
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_block_attn_split_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("dspark_block_attn_merge_kernel");
    if (!pso || !pso_m) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkAttnArgs p{ctx_start, pos0, block_size, is_local, local_idx, window, heads, kv_heads, num_splits, d_meta ? 1 : 0};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q_bf16, 0);
    bind_buf(enc, ctx, blk_k, 1);
    bind_buf(enc, ctx, blk_v, 2);
    bind_buf(enc, ctx, ctx_kv_base, 3);
    bind_buf(enc, ctx, block_table, 4);
    bind_buf(enc, ctx, part_o, 5);
    bind_buf(enc, ctx, part_ml, 6);
    bind_buf(enc, ctx, d_meta, 7);
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    ctx->emit_barrier_if_concurrent(enc);
    [enc setComputePipelineState:pso_m];
    bind_buf(enc, ctx, part_o, 0);
    bind_buf(enc, ctx, part_ml, 1);
    bind_buf(enc, ctx, out_bf16, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(heads, block_size, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const fp16_t* sc, bf16_t* out_bf16,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    if (num_rows <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_dequant_q6_rows_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{row_start, num_rows, K, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, lo4, 0);
    bind_buf(enc, ctx, hi2, 1);
    bind_buf(enc, ctx, sc, 2);
    bind_buf(enc, ctx, out_bf16, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((K + 255) / 256, num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_dequant_q8_rows(
    const int8_t* codes, const fp16_t* sc, bf16_t* out_bf16,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    if (num_rows <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_dequant_q8_rows_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{row_start, num_rows, K, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, codes, 0);
    bind_buf(enc, ctx, sc, 1);
    bind_buf(enc, ctx, out_bf16, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((K + 255) / 256, num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_quant_fp32_to_q8_rows(
    const float* in_fp32, int8_t* out_codes, fp16_t* out_sc,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    if (num_rows <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_quant_fp32_to_q8_rows_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    const int ngrp = K >> 5;
    MtlDsparkMiscArgs p{row_start, num_rows, K, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, in_fp32, 0);
    bind_buf(enc, ctx, out_codes, 1);
    bind_buf(enc, ctx, out_sc, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((ngrp + 7) / 8, num_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_transpose_bf16(
    const bf16_t* in, bf16_t* out, int rows, int cols, DeviceStreamHandle stream) {
    if (rows <= 0 || cols <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_transpose_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{rows, cols, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, in, 0);
    bind_buf(enc, ctx, out, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cols + 15) / 16, (rows + 15) / 16, 1)
        threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
}

void launch_dspark_split_rnn_proj_q8(
    const int8_t* codes, const fp16_t* sc, bf16_t* out_w_state, bf16_t* out_w_ctx,
    int out_rows, int two_r, int two_c, DeviceStreamHandle stream) {
    if (out_rows <= 0) return;
    const int total_k = two_r + two_c;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_split_rnn_proj_q8_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{out_rows, two_r, two_c, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, codes, 0);
    bind_buf(enc, ctx, sc, 1);
    bind_buf(enc, ctx, out_w_state, 2);
    bind_buf(enc, ctx, out_w_ctx, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((total_k + 255) / 256, out_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_build_markov_ctx_inputs(
    const bf16_t* hidden, const bf16_t* f_rnn, bf16_t* out_concat,
    int n_spec, int C, DeviceStreamHandle stream) {
    if (n_spec <= 0 || C <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_build_markov_ctx_inputs_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{n_spec, C, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, hidden, 0);
    bind_buf(enc, ctx, f_rnn, 1);
    bind_buf(enc, ctx, out_concat, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((C + 255) / 256, n_spec, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_add_bias_bf16_to_fp32(
    float* x, const bf16_t* bias, int rows, int cols, DeviceStreamHandle stream) {
    if (rows <= 0 || cols <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_add_bias_bf16_to_fp32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{rows, cols, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, bias, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((cols + 255) / 256, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_markov_w1_lookup(
    const int8_t* w1_codes, const fp16_t* w1_sc, const bf16_t* w1_bf16,
    int32_t token_id, int vocab_size, int rank, bf16_t* out_vec,
    DeviceStreamHandle stream, const int32_t* d_token_id) {
    if (rank <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_markov_w1_lookup_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{token_id, vocab_size, rank, (w1_bf16 ? 1 : 0) | (d_token_id ? 2 : 0), 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, w1_codes, 0);
    bind_buf(enc, ctx, w1_sc, 1);
    bind_buf(enc, ctx, w1_bf16, 2);
    bind_buf(enc, ctx, d_token_id, 3);
    bind_buf(enc, ctx, out_vec, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((rank + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_markov_gate(
    const float* raw_step, const float* ctx_step, bf16_t* state_io, bf16_t* latent_out,
    int rank, DeviceStreamHandle stream) {
    if (rank <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_markov_gate_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, raw_step, 0);
    bind_buf(enc, ctx, ctx_step, 1);
    bind_buf(enc, ctx, state_io, 2);
    bind_buf(enc, ctx, latent_out, 3);
    [enc setBytes:&rank length:sizeof(rank) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((rank + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_dspark_add_softcap_fp32(
    const float* base_logits, const float* step_bias, const float* fold_bias,
    float* out_logits, int vocab, float softcap, DeviceStreamHandle stream) {
    if (vocab <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_add_softcap_fp32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlDsparkMiscArgs p{vocab, 0, 0, 0, softcap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, base_logits, 0);
    bind_buf(enc, ctx, step_bias, 1);
    bind_buf(enc, ctx, fold_bias, 2);
    bind_buf(enc, ctx, out_logits, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((vocab + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
    if (n_streams <= 0 || vocab <= 0 || rank <= 0) return;
    const int ns = std::min(n_streams, 4);
    const int n_blocks = (vocab + 31) / 32;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_markov_q8_multi_block_top1_kernel");
    id<MTLComputePipelineState> pso_r = ctx->pipeline("dspark_markov_reduce_top1_kernel");
    if (!pso || !pso_r) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;

    MtlMarkovTop1Args p{ns, vocab, rank, softcap};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, latent0, 0);
    bind_buf(enc, ctx, ns >= 2 ? latent1 : nullptr, 1);
    bind_buf(enc, ctx, ns >= 3 ? latent2 : nullptr, 2);
    bind_buf(enc, ctx, ns >= 4 ? latent3 : nullptr, 3);
    bind_buf(enc, ctx, fold_codes, 4);
    bind_buf(enc, ctx, fold_sc, 5);
    bind_buf(enc, ctx, base_logits0, 6);
    bind_buf(enc, ctx, ns >= 2 ? base_logits1 : nullptr, 7);
    bind_buf(enc, ctx, ns >= 3 ? base_logits2 : nullptr, 8);
    bind_buf(enc, ctx, ns >= 4 ? base_logits3 : nullptr, 9);
    bind_buf(enc, ctx, fold_bias, 10);
    bind_buf(enc, ctx, scratch_part_vals0, 11);
    bind_buf(enc, ctx, scratch_part_ids0, 12);
    bind_buf(enc, ctx, ns >= 2 ? scratch_part_vals1 : nullptr, 13);
    bind_buf(enc, ctx, ns >= 2 ? scratch_part_ids1 : nullptr, 14);
    bind_buf(enc, ctx, ns >= 3 ? scratch_part_vals2 : nullptr, 15);
    bind_buf(enc, ctx, ns >= 3 ? scratch_part_ids2 : nullptr, 16);
    bind_buf(enc, ctx, ns >= 4 ? scratch_part_vals3 : nullptr, 17);
    bind_buf(enc, ctx, ns >= 4 ? scratch_part_ids3 : nullptr, 18);
    [enc setBytes:&p length:sizeof(p) atIndex:19];
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(ns * rank) * sizeof(float) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    ctx->emit_barrier_if_concurrent(enc);
    float* pv[4] = {scratch_part_vals0, scratch_part_vals1, scratch_part_vals2, scratch_part_vals3};
    int32_t* pi[4] = {scratch_part_ids0, scratch_part_ids1, scratch_part_ids2, scratch_part_ids3};
    int32_t* po[4] = {out_top1_id0, out_top1_id1, out_top1_id2, out_top1_id3};
    [enc setComputePipelineState:pso_r];
    for (int s = 0; s < ns; ++s) {
        bind_buf(enc, ctx, pv[s], 0);
        bind_buf(enc, ctx, pi[s], 1);
        bind_buf(enc, ctx, po[s], 2);
        [enc setBytes:&n_blocks length:sizeof(n_blocks) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void launch_dspark_markov_q8_top1(
    const bf16_t* latent, const int8_t* fold_codes, const fp16_t* fold_sc,
    const float* base_logits, const float* fold_bias,
    float* scratch_part_vals, int32_t* scratch_part_ids, int32_t* out_top1_id,
    int vocab, int rank, float softcap, DeviceStreamHandle stream) {
    launch_dspark_markov_q8_multi_top1(
        1, latent, nullptr, nullptr, nullptr, fold_codes, fold_sc,
        base_logits, nullptr, nullptr, nullptr, fold_bias,
        scratch_part_vals, scratch_part_ids, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        out_top1_id, nullptr, nullptr, nullptr, vocab, rank, softcap, stream);
}

void launch_dspark_markov_q8_pair_top1(
    const bf16_t* latentA, const bf16_t* latentB, const int8_t* fold_codes, const fp16_t* fold_sc,
    const float* base_logitsA, const float* base_logitsB, const float* fold_bias,
    float* scratch_part_valsA, int32_t* scratch_part_idsA,
    float* scratch_part_valsB, int32_t* scratch_part_idsB,
    int32_t* out_top1_idA, int32_t* out_top1_idB,
    int vocab, int rank, float softcap, DeviceStreamHandle stream) {
    launch_dspark_markov_q8_multi_top1(
        2, latentA, latentB, nullptr, nullptr, fold_codes, fold_sc,
        base_logitsA, base_logitsB, nullptr, nullptr, fold_bias,
        scratch_part_valsA, scratch_part_idsA, scratch_part_valsB, scratch_part_idsB,
        nullptr, nullptr, nullptr, nullptr,
        out_top1_idA, out_top1_idB, nullptr, nullptr, vocab, rank, softcap, stream);
}

void launch_gemv_batch_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    if (rows == 1) {
        launch_gemv_q6_g32(x, lo4, hi2, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    if (rows >= 2 && rows <= 16 && ((K & 63) == 0)) {
        launch_gemm_q6_g32_prefill(x, lo4, hi2, scales, out_bf16, out_fp32, rows, N, K, stream);
        return;
    }
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("gemv_batch_q6_g32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlGemvArgs p{rows, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, lo4, 1);
    bind_buf(enc, ctx, hi2, 2);
    bind_buf(enc, ctx, scales, 3);
    bind_buf(enc, ctx, out_bf16, 4);
    bind_buf(enc, ctx, out_fp32, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

void launch_gemv_batch_q8_g32(
    const bf16_t* x, const int8_t* codes, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int rows, int N, int K, DeviceStreamHandle stream) {
    if (rows <= 0 || N <= 0 || K <= 0) return;
    if (rows == 1) {
        launch_gemv_q8_g32(x, codes, scales, out_bf16, out_fp32, N, K, stream);
        return;
    }
    if (rows >= 2 && rows <= 16 && ((K & 63) == 0)) {
        launch_gemm_q8_g32_prefill(x, codes, scales, out_bf16, out_fp32, rows, N, K, stream);
        return;
    }
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("gemv_batch_q8_g32_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlGemvArgs p{rows, N, K, (out_bf16 ? 1 : 0) | (out_fp32 ? 2 : 0)};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, codes, 1);
    bind_buf(enc, ctx, scales, 2);
    bind_buf(enc, ctx, out_bf16, 3);
    bind_buf(enc, ctx, out_fp32, 4);
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// =============================================================================
// Vision Encoder Kernels
// =============================================================================
void launch_vision_layernorm_bf16(
    const bf16_t* x, const bf16_t* weight, const bf16_t* bias, bf16_t* out,
    int T, int D, float eps, DeviceStreamHandle stream) {
    if (T <= 0 || D <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_layernorm_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, D, 0, 0, 0, 0, 0, (weight ? 1 : 0) | (bias ? 2 : 0), eps};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, weight, 1);
    bind_buf(enc, ctx, bias, 2);
    bind_buf(enc, ctx, out, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_vision_add_posemb_and_cls(
    const bf16_t* patch_emb, const bf16_t* class_emb, const bf16_t* cls_pos_emb,
    const bf16_t* pos_grid, const int32_t* meta_rc, bf16_t* out_x,
    int T, int D, int G, int Gh, int Gw, DeviceStreamHandle stream) {
    if (T <= 0 || D <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_add_posemb_and_cls_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, D, G, Gh, Gw, 0, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, patch_emb, 0);
    bind_buf(enc, ctx, class_emb, 1);
    bind_buf(enc, ctx, cls_pos_emb, 2);
    bind_buf(enc, ctx, pos_grid, 3);
    bind_buf(enc, ctx, meta_rc, 4);
    bind_buf(enc, ctx, out_x, 5);
    [enc setBytes:&p length:sizeof(p) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_vision_add_bias_bf16(bf16_t* x, const bf16_t* bias, int T, int N, DeviceStreamHandle stream) {
    const int64_t total = static_cast<int64_t>(T) * N;
    if (total <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_add_bias_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, N, 0, 0, 0, 0, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, bias, 1);
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((total + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_vision_rope2d_inplace(
    bf16_t* q, bf16_t* k, const int32_t* meta_rc, int T, int H, int head_dim, float theta,
    DeviceStreamHandle stream) {
    if (T <= 0 || H <= 0 || head_dim <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_rope2d_inplace_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, 0, 0, 0, 0, H, head_dim, 0, theta};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q, 0);
    bind_buf(enc, ctx, k, 1);
    bind_buf(enc, ctx, meta_rc, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, H, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim / 2, 1, 1)];
}

void launch_vision_bidir_attn_bf16(
    const bf16_t* q, const bf16_t* k, const bf16_t* v, bf16_t* out,
    int T, int H, int head_dim, DeviceStreamHandle stream) {
    if (T <= 0 || H <= 0 || head_dim != 64) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_bidir_attn_d64_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, 0, 0, 0, 0, H, head_dim, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, q, 0);
    bind_buf(enc, ctx, k, 1);
    bind_buf(enc, ctx, v, 2);
    bind_buf(enc, ctx, out, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((T + 3) / 4, H, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void launch_vision_layerscale_residual_bf16(
    bf16_t* x, const bf16_t* y, const bf16_t* gamma, int T, int D, DeviceStreamHandle stream) {
    const int64_t total = static_cast<int64_t>(T) * D;
    if (total <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_layerscale_residual_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlVisionArgs p{T, D, 0, 0, 0, 0, 0, 0, 0.0f};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    bind_buf(enc, ctx, y, 1);
    bind_buf(enc, ctx, gamma, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((total + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void launch_vision_gelu_bf16(bf16_t* x, int64_t count, DeviceStreamHandle stream) {
    if (count <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("vision_gelu_bf16_kernel");
    if (!pso) return;
    auto se = ctx->acquire_encoder();
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((count + 255) / 256), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace ops
}  // namespace ink4060
