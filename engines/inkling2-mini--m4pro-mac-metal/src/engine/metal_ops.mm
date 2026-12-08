#import "cache/metal_backend.hpp"
#include "engine/cuda_graph.hpp"
#include "engine/ink4060_ops.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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

struct MtlSconvMultiKernelArgs {
    int num_streams;
    int heads;
    int C;
    int mode;
    int has_dyn;
    int has_base;
    int pad0;
    int pad1;
    int row_offs[8];
    int counts[8];
    int has_save[8];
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

struct MtlAttnSwaMultiArgs {
    int num_streams;
    int num_splits;
    int visit_sub_idx;
    int window;
    int heads;
    int kv_heads;
    int rel_extent;
    int k4v4;
    int has_rel;
    int has_swa_chunk;
    float qk_clip;
    int pad;
    int pos0[8];
    int row_offs[8];
    int has_meta[8];
};

struct MtlRepackQ6Args {
    int N;
    int K;
    int dst_row_off;
    int pad;
};

struct MtlRepackQ8GemvArgs {
    int rows;
    int K;
    int num_projs;
    int total_N;
    int off[6];
};

inline size_t swa_tok_bytes_for(int kv_heads, int kv_is_k4v4) {
    if ((kv_is_k4v4 & 4) != 0) return static_cast<size_t>(kv_heads) * 512;
    return static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 1) ? 144 : 208);
}

inline bool metal_q6_repack_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("INK4060_METAL_Q6_REPACK");
        return (e && e[0] == '1' && e[1] == '\0');
    }();
    return enabled;
}

inline bool metal_attn_mma_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("INK4060_METAL_ATTN_MMA");
        return (e && e[0] == '1' && e[1] == '\0');
    }();
    return enabled;
}

inline bool metal_q6_w8_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("INK4060_METAL_Q6_W8");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

bool dispatch_q6_repacked_gemv(
    const bf16_t* x, const FusedQ6Proj* projs, int num_projs, int rows, int K,
    DeviceStreamHandle stream) {
    if (!metal_q6_repack_enabled() || !x || !projs) return false;
    if (num_projs <= 0 || num_projs > 5 || rows <= 0 || rows > 12 || K < 1024 || (K & 31) != 0) return false;
    MtlRepackQ8GemvArgs args{};
    args.rows = rows;
    args.K = K;
    args.num_projs = num_projs;
    args.off[0] = 0;
    MetalRegistry::Q6RepackKey key{};
    key.num_projs = num_projs;
    key.K = K;
    for (int i = 0; i < num_projs; ++i) {
        if (!projs[i].lo4 || !projs[i].hi2 || !projs[i].scales || !projs[i].out_bf16 || projs[i].N <= 0) return false;
        key.ptrs[i] = reinterpret_cast<uintptr_t>(projs[i].lo4);
        key.Ns[i] = projs[i].N;
        args.off[i + 1] = args.off[i] + projs[i].N;
    }
    args.total_N = args.off[num_projs];
    if (args.total_N < 256 || args.total_N > 12288) return false;

    auto slab = MetalRegistry::instance().get_or_alloc_q6_repack(key, args.total_N, K);
    if (!slab) return false;

    auto* ctx = get_ctx(stream);
    if (slab.newly_created) {
        id<MTLComputePipelineState> pso_rp = ctx->pipeline("repack_q6_to_q8_kernel");
        if (!pso_rp) return false;
        const int ng = K >> 5;
        for (int i = 0; i < num_projs; ++i) {
            const int Np = projs[i].N;
            const size_t c_off = static_cast<size_t>(args.off[i]) * static_cast<size_t>(K);
            const size_t s_off = static_cast<size_t>(args.off[i]) * static_cast<size_t>(ng) * 2;
            const MetalMemRange rp_reads[3] = {
                MetalMemRange::make(projs[i].lo4, static_cast<size_t>(Np) * static_cast<size_t>(K >> 1)),
                MetalMemRange::make(projs[i].hi2, static_cast<size_t>(Np) * static_cast<size_t>(K >> 2)),
                MetalMemRange::make(projs[i].scales, static_cast<size_t>(Np) * static_cast<size_t>(ng) * 2),
            };
            const MetalMemRange rp_writes[2] = {
                MetalMemRange::make(static_cast<const uint8_t*>(slab.codes_ptr) + c_off,
                                    static_cast<size_t>(Np) * static_cast<size_t>(K)),
                MetalMemRange::make(static_cast<const uint8_t*>(slab.scales_ptr) + s_off,
                                    static_cast<size_t>(Np) * static_cast<size_t>(ng) * 2),
            };
            auto se = ctx->acquire_encoder_concurrent(rp_reads, 3, rp_writes, 2);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return false;
            MtlRepackQ6Args rp{Np, K, args.off[i], 0};
            [enc setComputePipelineState:pso_rp];
            bind_buf(enc, ctx, projs[i].lo4, 0);
            bind_buf(enc, ctx, projs[i].hi2, 1);
            bind_buf(enc, ctx, projs[i].scales, 2);
            [enc setBuffer:slab.codes_buf offset:0 atIndex:3];
            [enc setBuffer:slab.scales_buf offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((ng + 63) / 64, Np, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    const NSUInteger tg_x = (args.total_N <= 1024) ? 64 : 128;
    const int rows_per_tg = static_cast<int>(tg_x >> 3);
    const char* kname = nullptr;
    MTLSize grid{};
    if (rows == 1) {
        kname = "gemv_q8_repack_w8_r1_kernel";
        grid = MTLSizeMake((args.total_N + rows_per_tg - 1) / rows_per_tg, 1, 1);
    } else if (rows == 2) {
        kname = "gemv_q8_repack_w8_r2_kernel";
        grid = MTLSizeMake((args.total_N + rows_per_tg - 1) / rows_per_tg, 1, 1);
    } else if (rows == 5) {
        kname = "gemv_q8_repack_w8_r5_kernel";
        grid = MTLSizeMake((args.total_N + rows_per_tg - 1) / rows_per_tg, 1, 1);
    } else {
        kname = "gemv_q8_repack_w8_r4_kernel";
        grid = MTLSizeMake((args.total_N + rows_per_tg - 1) / rows_per_tg, (rows + 3) / 4, 1);
    }
    id<MTLComputePipelineState> pso = ctx->pipeline(kname);
    if (!pso) return false;

    const MetalMemRange reads[3] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(K) * 2),
        MetalMemRange::make(slab.codes_ptr, slab.codes_bytes),
        MetalMemRange::make(slab.scales_ptr, slab.scales_bytes),
    };
    MetalMemRange writes[5];
    for (int i = 0; i < num_projs; ++i) {
        writes[i] = MetalMemRange::make(projs[i].out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(projs[i].N) * 2);
    }
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, num_projs);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x, 0);
    [enc setBuffer:slab.codes_buf offset:0 atIndex:1];
    [enc setBuffer:slab.scales_buf offset:0 atIndex:2];
    for (int i = 0; i < 5; ++i) {
        bind_buf(enc, ctx, (i < num_projs) ? projs[i].out_bf16 : nullptr, 3 + i);
    }
    [enc setBytes:&args length:sizeof(args) atIndex:8];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
    return true;
}

bool dispatch_attn_mma_split(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* kv_base, const uint8_t* host_kv_slab,
    const int32_t* block_table, const uint8_t* swa_chunk_kv, const DecodeStepMeta* d_meta,
    float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    const MetalStreamContext::SwaSplitSlot& slot,
    int pos0, int seq_len, int rows, int num_splits, int is_global,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads,
    int rel_extent, int kv_is_k4v4, int32_t vram_blocks,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream) {
    if (!metal_attn_mma_enabled()) return false;
    if (rows < 1 || rows > 2 || heads <= 0 || heads > 32 || kv_heads <= 0) return false;
    if ((heads % kv_heads) != 0) return false;
    const int G = heads / kv_heads;
    if (G < 1 || G > 3 || rows * G > 8) return false;
    if (is_global) {
        if ((kv_is_k4v4 & 3) != 1) return false;  // global k4v4 only (not k8v4 or k4v4-g3)
    } else {
        if ((kv_is_k4v4 & 5) == 0) return false;  // local_bf16 (bit 2) or k4v4 (bit 0)
    }

    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k4v4_mma_split_kernel");
    if (!pso) return false;

    const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
    const size_t rel_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
    const size_t sink_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2;
    const size_t tok_bytes = is_global
        ? (static_cast<size_t>(kv_heads) * 144)
        : swa_tok_bytes_for(kv_heads, kv_is_k4v4);
    const size_t kv_bytes = is_global
        ? ((vram_blocks > 0) ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes) : 1)
        : (static_cast<size_t>(window) * tok_bytes);
    const void* kv_range_ptr = (is_global || !kv_base)
        ? static_cast<const void*>(kv_base)
        : static_cast<const void*>(kv_base + static_cast<size_t>(visit_sub_idx) * kv_bytes);

    const void* use_o_ptr = slot ? slot.o_ptr : static_cast<const void*>(part_o);
    const size_t use_o_bytes = slot ? slot.o_bytes
        : (static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float));
    const void* use_ml_ptr = slot ? slot.ml_ptr : static_cast<const void*>(part_ml);
    const size_t use_ml_bytes = slot ? slot.ml_bytes
        : (static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2));

    const int flags = (d_meta ? 1 : 0) | (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0) | (swa_chunk_kv ? 8 : 0);
    MtlAttnArgs p{pos0, seq_len, rows, num_splits, is_global, visit_sub_idx, num_global_visits, window,
                  heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};

    {
        MetalMemRange reads[9];
        int nr = 0;
        reads[nr++] = MetalMemRange::make(q_raw, q_bytes);
        reads[nr++] = MetalMemRange::make(rel_tab, rel_bytes);
        reads[nr++] = MetalMemRange::make(kv_range_ptr, kv_bytes);
        reads[nr++] = MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0);
        reads[nr++] = MetalMemRange::make(block_table, 4);
        reads[nr++] = MetalMemRange::make(swa_chunk_kv, static_cast<size_t>(rows) * tok_bytes);
        reads[nr++] = MetalMemRange::make(d_meta, sizeof(DecodeStepMeta));
        if (num_splits == 1) {
            reads[nr++] = MetalMemRange::make(sink, sink_bytes);
            reads[nr++] = MetalMemRange::make(gate, q_bytes);
        }
        MetalMemRange writes[2];
        int nw = 0;
        if (num_splits == 1) {
            writes[nw++] = MetalMemRange::make(out, q_bytes);
        } else {
            writes[nw++] = MetalMemRange::make(use_o_ptr, use_o_bytes);
            writes[nw++] = MetalMemRange::make(use_ml_ptr, use_ml_bytes);
        }
        auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return false;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, q_raw, 0);
        bind_buf(enc, ctx, q_scale, 1);
        bind_buf(enc, ctx, rel_tab, 2);
        bind_buf(enc, ctx, kv_base, 3);
        bind_buf(enc, ctx, host_kv_slab, 4);
        bind_buf(enc, ctx, block_table, 5);
        bind_buf(enc, ctx, swa_chunk_kv, 6);
        bind_buf(enc, ctx, d_meta, 7);
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:8];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:9];
        } else {
            bind_buf(enc, ctx, part_o, 8);
            bind_buf(enc, ctx, part_ml, 9);
        }
        bind_buf(enc, ctx, sink, 10);
        bind_buf(enc, ctx, gate, 11);
        bind_buf(enc, ctx, out, 12);
        [enc setBytes:&p length:sizeof(p) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    if (num_splits > 1) {
        id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
        if (!pso_m) return false;
        const MetalMemRange r2[4] = {
            MetalMemRange::make(use_o_ptr, use_o_bytes),
            MetalMemRange::make(use_ml_ptr, use_ml_bytes),
            MetalMemRange::make(sink, sink_bytes),
            MetalMemRange::make(gate, q_bytes),
        };
        const MetalMemRange w2[1] = {MetalMemRange::make(out, q_bytes)};
        auto se = ctx->acquire_encoder_concurrent(r2, 4, w2, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return false;
        MtlAttnMergeArgs mp{heads, num_splits};
        [enc setComputePipelineState:pso_m];
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
        } else {
            bind_buf(enc, ctx, part_o, 0);
            bind_buf(enc, ctx, part_ml, 1);
        }
        bind_buf(enc, ctx, sink, 2);
        bind_buf(enc, ctx, gate, 3);
        bind_buf(enc, ctx, out, 4);
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    return true;
}

bool try_dispatch_sconv_multi_one(
    const SconvMultiArgs& a, const bf16_t* w, int num_streams, int heads, int C, int mode,
    DeviceStreamHandle stream) {
    int act_idx[kMaxMultiStreams];
    int n_act = 0;
    for (int s = 0; s < num_streams; ++s) {
        if (a.rows[s] > 0) {
            if (a.rows[s] > 16) return false;
            act_idx[n_act++] = s;
        }
    }
    if (n_act < 2) return false;

    const int s0 = act_idx[0];
    const bf16_t* x_base = a.x[s0];
    const float* dyn_base = a.dyn[s0];
    const bf16_t* base_base = a.base[s0];
    float* resid_base = a.resid[s0];
    bf16_t* out_base = a.out[s0];
    if (!x_base) return false;

    MtlSconvMultiKernelArgs p{};
    p.num_streams = n_act;
    p.heads = heads;
    p.C = C;
    p.mode = mode;
    p.has_dyn = dyn_base ? 1 : 0;
    p.has_base = base_base ? 1 : 0;

    int total_rows = 0;
    for (int i = 0; i < n_act; ++i) {
        const int s = act_idx[i];
        if (!a.x[s] || !a.state[s]) return false;
        const ptrdiff_t dx = a.x[s] - x_base;
        if (dx < 0 || (dx % C) != 0) return false;
        const int roff = static_cast<int>(dx / C);
        if ((a.dyn[s] != nullptr) != (dyn_base != nullptr)) return false;
        if (dyn_base && a.dyn[s] != dyn_base + static_cast<ptrdiff_t>(roff) * heads * 4) return false;
        if ((a.base[s] != nullptr) != (base_base != nullptr)) return false;
        if (base_base && a.base[s] != base_base + static_cast<ptrdiff_t>(roff) * C) return false;
        if (mode != 0) {
            if (!resid_base || a.resid[s] != resid_base + static_cast<ptrdiff_t>(roff) * C) return false;
        }
        if (mode != 1) {
            if (!out_base || a.out[s] != out_base + static_cast<ptrdiff_t>(roff) * C) return false;
        }
        if (i >= 4 && a.save[s] != nullptr) return false;
        p.row_offs[i] = roff;
        p.counts[i] = a.rows[s];
        p.has_save[i] = (i < 4 && a.save[s] != nullptr) ? 1 : 0;
        total_rows = std::max(total_rows, roff + a.rows[s]);
    }

    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_batch_multi_kernel");
    if (!pso) return false;

    const size_t rc2 = static_cast<size_t>(total_rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(total_rows) * static_cast<size_t>(C) * 4;
    const size_t st4 = static_cast<size_t>(3) * static_cast<size_t>(C) * 4;

    MetalMemRange reads[13];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(x_base, rc2);
    if (dyn_base) reads[nr++] = MetalMemRange::make(dyn_base, static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * 16);
    if (base_base) reads[nr++] = MetalMemRange::make(base_base, rc2);
    if (mode == 2 && resid_base) reads[nr++] = MetalMemRange::make(resid_base, rc4);
    for (int i = 0; i < n_act; ++i) {
        reads[nr++] = MetalMemRange::make(a.state[act_idx[i]], st4);
    }

    MetalMemRange writes[14];
    int nw = 0;
    if (mode == 1 && resid_base) writes[nw++] = MetalMemRange::make(resid_base, rc4);
    if (mode != 1 && out_base) writes[nw++] = MetalMemRange::make(out_base, rc2);
    for (int i = 0; i < n_act; ++i) {
        writes[nw++] = MetalMemRange::make(a.state[act_idx[i]], st4);
    }
    for (int i = 0; i < n_act && i < 4; ++i) {
        const int s = act_idx[i];
        if (a.save[s]) writes[nw++] = MetalMemRange::make(a.save[s], static_cast<size_t>(a.rows[s]) * static_cast<size_t>(C) * 2);
    }

    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x_base, 0);
    bind_buf(enc, ctx, w, 1);
    bind_buf(enc, ctx, dyn_base, 2);
    bind_buf(enc, ctx, base_base, 3);
    bind_buf(enc, ctx, resid_base, 4);
    bind_buf(enc, ctx, out_base, 5);
    for (int i = 0; i < 8; ++i) {
        bind_buf(enc, ctx, (i < n_act) ? a.state[act_idx[i]] : nullptr, 6 + i);
    }
    for (int i = 0; i < 4; ++i) {
        bind_buf(enc, ctx, (i < n_act) ? a.save[act_idx[i]] : nullptr, 14 + i);
    }
    [enc setBytes:&p length:sizeof(p) atIndex:18];
    [enc dispatchThreadgroups:MTLSizeMake((C + 127) / 128, n_act, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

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
        const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
        const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
        const size_t st4 = static_cast<size_t>(3) * static_cast<size_t>(C) * 4;
        {
            const MetalMemRange reads[5] = {
                MetalMemRange::make(x, rc2),
                MetalMemRange::make(state, st4),
                MetalMemRange::make(dyn_taps, static_cast<size_t>(rows) * static_cast<size_t>(heads) * 16),
                MetalMemRange::make(base, rc2),
                MetalMemRange::make(mode == 2 ? resid : nullptr, rc4),
            };
            const MetalMemRange writes[2] = {
                MetalMemRange::make(mode == 1 ? resid : nullptr, rc4),
                MetalMemRange::make(mode != 1 ? out : nullptr, rc2),
            };
            auto se = ctx->acquire_encoder_concurrent(reads, 5, writes, 2);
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
        }
        {
            const MetalMemRange reads[1] = {MetalMemRange::make(x, rc2)};
            const MetalMemRange writes[1] = {MetalMemRange::make(state, st4)};
            auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return;
            [enc setComputePipelineState:pso_upd];
            bind_buf(enc, ctx, x, 0);
            bind_buf(enc, ctx, state, 1);
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((C + 127) / 128, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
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
    if (out) {
        launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
    }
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
    if (out) {
        launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
    }
}

void launch_gemv_q6_g32(
    const bf16_t* x, const uint8_t* lo4, const uint8_t* hi2, const fp16_t* scales,
    bf16_t* out_bf16, float* out_fp32, int N, int K, DeviceStreamHandle stream) {
    if (N <= 0 || K <= 0) return;
    if (out_bf16 && !out_fp32) {
        FusedQ6Proj p0{lo4, hi2, scales, out_bf16, N};
        if (dispatch_q6_repacked_gemv(x, &p0, 1, 1, K, stream)) return;
    }
    auto* ctx = get_ctx(stream);
    const bool use_w32 = (N <= 4096) && !(metal_q6_w8_enabled() && N >= 2048 && K >= 3072);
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
    const size_t part_o_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float);
    const size_t part_ml_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2);
    {
        const MetalMemRange reads[4] = {
            MetalMemRange::make(q_raw, static_cast<size_t>(heads) * 128 * 2),
            MetalMemRange::make(rel_tab, static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2),
            MetalMemRange::make(global_kv_slab, 1),
            MetalMemRange::make(block_table, 4),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(part_o, part_o_bytes),
            MetalMemRange::make(part_ml, part_ml_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 2);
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
    if (!try_dispatch_sconv_multi_one(a0, w0, num_streams, heads, C, mode, stream)) {
        for (int s = 0; s < num_streams; ++s) {
            if (a0.rows[s] > 0) {
                dispatch_sconv_batch_impl(a0.x[s], a0.state[s], w0, a0.dyn[s], a0.base[s], a0.resid[s],
                                          a0.out[s], a0.save[s], a0.rows[s], heads, C, mode, stream);
            }
        }
    }
    if (a1) {
        if (!try_dispatch_sconv_multi_one(*a1, w1, num_streams, heads, C, mode, stream)) {
            for (int s = 0; s < num_streams; ++s) {
                if (a1->rows[s] > 0) {
                    dispatch_sconv_batch_impl(a1->x[s], a1->state[s], w1, a1->dyn[s], a1->base[s], a1->resid[s],
                                              a1->out[s], a1->save[s], a1->rows[s], heads, C, mode, stream);
                }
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
    const size_t kv_in_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 128 * 2;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208));
    const size_t vram_bytes = (vram_blocks > 0)
        ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes)
        : 1;
    const MetalMemRange reads[4] = {
        MetalMemRange::make(k_raw, kv_in_bytes),
        MetalMemRange::make(v_raw, kv_in_bytes),
        MetalMemRange::make(block_table, 4),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(global_kv_slab, vram_bytes),
        MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 2);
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
    const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
    const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
    const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
    const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
    MetalStreamContext::SwaSplitSlot empty_slot{};
    if (dispatch_attn_mma_split(
            q_raw, q_scale, rel_tab, sink, gate, global_kv_slab, host_kv_slab, block_table, nullptr, d_meta,
            part_o, part_ml, out, empty_slot, 0, 0, 1, num_splits, 1, global_visit_idx, num_global_visits, 0,
            heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, qk_clip, floor_pos, alpha, stream)) {
        return;
    }
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208));
    const size_t vram_bytes = (vram_blocks > 0)
        ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes)
        : 1;
    const size_t part_o_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float);
    const size_t part_ml_bytes = static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2);
    {
        const MetalMemRange reads[6] = {
            MetalMemRange::make(q_raw, static_cast<size_t>(heads) * 128 * 2),
            MetalMemRange::make(rel_tab, static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2),
            MetalMemRange::make(global_kv_slab, vram_bytes),
            MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0),
            MetalMemRange::make(block_table, 4),
            MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(part_o, part_o_bytes),
            MetalMemRange::make(part_ml, part_ml_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 6, writes, 2);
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

void launch_swa_attn_k8v4_decode_meta(
    const bf16_t* q_raw, const bf16_t* q_scale, const bf16_t* rel_tab,
    const bf16_t* sink, const bf16_t* gate, const uint8_t* swa_rings_vram,
    const DecodeStepMeta* d_meta, float* part_o, DeviceFloat2* part_ml, bf16_t* out,
    int local_visit_idx, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, DeviceStreamHandle stream, int kv_is_k4v4) {
    const int num_splits = 8;
    MetalStreamContext::SwaSplitSlot empty_slot{};
    if (dispatch_attn_mma_split(
            q_raw, q_scale, rel_tab, sink, gate, swa_rings_vram, nullptr, nullptr, nullptr, d_meta,
            part_o, part_ml, out, empty_slot, 0, 0, 1, num_splits, 0, local_visit_idx, 0, window,
            heads, kv_heads, rel_extent, kv_is_k4v4, 0, qk_clip, 8192.0f, 0.0f, stream)) {
        return;
    }
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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

    // Pass 13/15: Small-Row Verify Attention (rows=1: zero-SMEM; rows=2..4: shared-KV 16-tok tile!)
    if (rows >= 1 && rows <= 4 && heads <= 32 && kv_heads > 0 && (heads % kv_heads) == 0 && G >= 1 && G <= 3) {
        const int span = d_meta ? (is_global ? 4096 : window)
                                : (is_global ? (pos0 + rows) : std::min(pos0 + rows, window));
        // Only use shared-KV 8 KiB tile on Global KV (heavy k3v3/k4v4 dequant); keep zero-SMEM on Local BF16 SWA!
        const bool use_shared_kv = (is_global != 0 && rows >= 2 && span > 512);
        int num_splits = 1;
        if (use_shared_kv) {
            num_splits = std::clamp((span + 255) / 256, 4, (span >= 2048) ? 16 : 8);
        } else if (span > ((kv_heads * rows >= 16) ? 384 : 256)) {
            num_splits = std::clamp((span + 255) / 256, 2, (rows == 1) ? 8 : 4);
        }
        MetalStreamContext::SwaSplitSlot slot{};
        if (num_splits > 1) {
            slot = ctx->swa_split_slot(ctx->next_split_slot());
            if (!slot) num_splits = 1;
        }
        id<MTLComputePipelineState> pso = ctx->pipeline(
            use_shared_kv ? "attn_k8v4_verify_shared_kv_kernel" : "attn_k8v4_verify_small_kernel");
        id<MTLComputePipelineState> pso_m = (num_splits > 1) ? ctx->pipeline("attn_k8v4_merge_meta_kernel") : nil;
        if (pso && (num_splits == 1 || pso_m)) {
            const size_t tok_bytes = is_global
                ? (static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208)))
                : swa_tok_bytes_for(kv_heads, kv_is_k4v4);
            const size_t kv_bytes = is_global
                ? ((vram_blocks > 0) ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes) : 1)
                : (static_cast<size_t>(window) * tok_bytes);
            const void* kv_range_ptr = (is_global || !kv_base)
                ? static_cast<const void*>(kv_base)
                : static_cast<const void*>(kv_base + static_cast<size_t>(visit_sub_idx) * kv_bytes);
            const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
            const size_t rel_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
            const size_t sink_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2;
            const int flags = (d_meta ? 1 : 0) | (rel_tab ? 2 : 0) | (host_kv_slab ? 4 : 0) | (swa_chunk_kv ? 8 : 0);
            MtlAttnArgs p{pos0, 0, rows, num_splits, is_global, visit_sub_idx, num_global_visits, window,
                          heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, flags, qk_clip, floor_pos, alpha};
            {
                MetalMemRange r1[9];
                int nr = 0;
                r1[nr++] = MetalMemRange::make(q_raw, q_bytes);
                r1[nr++] = MetalMemRange::make(rel_tab, rel_bytes);
                r1[nr++] = MetalMemRange::make(kv_range_ptr, kv_bytes);
                r1[nr++] = MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0);
                r1[nr++] = MetalMemRange::make(block_table, 4);
                r1[nr++] = MetalMemRange::make(swa_chunk_kv, static_cast<size_t>(rows) * tok_bytes);
                r1[nr++] = MetalMemRange::make(d_meta, sizeof(DecodeStepMeta));
                if (num_splits == 1) {
                    r1[nr++] = MetalMemRange::make(sink, sink_bytes);
                    r1[nr++] = MetalMemRange::make(gate, q_bytes);
                }
                MetalMemRange w1[2];
                int nw = 0;
                if (num_splits == 1) {
                    w1[nw++] = MetalMemRange::make(out, q_bytes);
                } else {
                    w1[nw++] = MetalMemRange::make(slot.o_ptr, slot.o_bytes);
                    w1[nw++] = MetalMemRange::make(slot.ml_ptr, slot.ml_bytes);
                }
                auto se = ctx->acquire_encoder_concurrent(r1, nr, w1, nw);
                id<MTLComputeCommandEncoder> enc = se.enc;
                if (!enc) return;
                [enc setComputePipelineState:pso];
                bind_buf(enc, ctx, q_raw, 0);
                bind_buf(enc, ctx, q_scale, 1);
                bind_buf(enc, ctx, rel_tab, 2);
                bind_buf(enc, ctx, kv_base, 3);
                bind_buf(enc, ctx, host_kv_slab, 4);
                bind_buf(enc, ctx, block_table, 5);
                bind_buf(enc, ctx, swa_chunk_kv, 6);
                bind_buf(enc, ctx, d_meta, 7);
                if (slot) {
                    [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:8];
                    [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:9];
                } else {
                    bind_buf(enc, ctx, nullptr, 8);
                    bind_buf(enc, ctx, nullptr, 9);
                }
                bind_buf(enc, ctx, sink, 10);
                bind_buf(enc, ctx, gate, 11);
                bind_buf(enc, ctx, out, 12);
                [enc setBytes:&p length:sizeof(p) atIndex:13];
                if (use_shared_kv) {
                    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, rows)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            if (num_splits > 1) {
                const MetalMemRange r2[4] = {
                    MetalMemRange::make(slot.o_ptr, slot.o_bytes),
                    MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
                    MetalMemRange::make(sink, sink_bytes),
                    MetalMemRange::make(gate, q_bytes),
                };
                const MetalMemRange w2[1] = {MetalMemRange::make(out, q_bytes)};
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

    // Split-K SWA fast path for solo rows=5..8 at pos>=128 (or dynamic d_meta): 32 TGs across 20 cores instead of 4 TGs!
    if (is_global == 0 && rows <= 8 && heads <= 32 && kv_heads > 0 && G >= 1 && G <= 3 &&
        (d_meta != nullptr || pos0 >= 128)) {
        auto slot = ctx->swa_split_slot(0);
        if (slot) {
            const int num_splits = d_meta ? 8 : std::clamp((std::min(pos0 + rows, window) + 127) / 128, 2, 8);
            id<MTLComputePipelineState> pso = ctx->pipeline(
                rows == 1 ? "attn_k8v4_swa_split1_kernel" : "attn_k8v4_swa_split_kernel");
            id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
            if (pso && pso_m) {
                const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
            const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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
        if (is_global != 0 && kv_heads > 0 && kv_base != nullptr) {
            const size_t tok_bytes = static_cast<size_t>(kv_heads) *
                ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208));
            const size_t vram_bytes = (vram_blocks > 0)
                ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes)
                : 1;
            const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
            MetalMemRange reads[8];
            int nr = 0;
            reads[nr++] = MetalMemRange::make(q_raw, q_bytes);
            if (rel_tab) {
                reads[nr++] = MetalMemRange::make(
                    rel_tab, static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2);
            }
            reads[nr++] = MetalMemRange::make(sink, static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2);
            reads[nr++] = MetalMemRange::make(gate, q_bytes);
            reads[nr++] = MetalMemRange::make(kv_base, vram_bytes);
            if (host_kv_slab) reads[nr++] = MetalMemRange::make(host_kv_slab, 1);
            if (block_table) reads[nr++] = MetalMemRange::make(block_table, 4);
            if (d_meta) reads[nr++] = MetalMemRange::make(d_meta, sizeof(DecodeStepMeta));
            const MetalMemRange writes[1] = {
                MetalMemRange::make(out, q_bytes),
            };
            return ctx->acquire_encoder_concurrent(reads, nr, writes, 1);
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
    const size_t tok_bytes = static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208));
    const size_t vram_bytes = (vram_blocks > 0)
        ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes)
        : 1;
    const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 128 * 2;
    const size_t rel_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
    const size_t sink_bytes = static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2;

    // Use disjoint private split slots (0..7) so 4..8 concurrent streams overlap with ZERO split-buffer hazards!
    MetalStreamContext::SwaSplitSlot slot{};
    if (rows <= 8 && heads <= 32) {
        slot = ctx->swa_split_slot(ctx->next_split_slot());
    }
    const void* use_o_ptr = slot ? slot.o_ptr : static_cast<const void*>(part_o);
    const size_t use_o_bytes = slot ? slot.o_bytes
        : (static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float));
    const void* use_ml_ptr = slot ? slot.ml_ptr : static_cast<const void*>(part_ml);
    const size_t use_ml_bytes = slot ? slot.ml_bytes
        : (static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2));

    // Pass 12: Zero-SMEM Transposed simdgroup_float8x8 MMA for Global k4v4 rows=1..2!
    if (rows <= 2 && (kv_is_k4v4 & 3) == 1) {
        const int mma_splits = d_meta ? kAttnMaxSplits
            : ((pos0 + rows <= 512) ? 1 : std::clamp((pos0 + rows + 511) / 512, 2, kAttnMaxSplits));
        if (dispatch_attn_mma_split(
                q_raw, q_scale, rel_tab, sink, gate, global_kv_slab, host_kv_slab, block_table, nullptr, d_meta,
                part_o, part_ml, out, slot, pos0, 0, rows, mma_splits, 1, global_visit_idx, num_global_visits, 0,
                heads, kv_heads, rel_extent, kv_is_k4v4, vram_blocks, qk_clip, floor_pos, alpha, stream)) {
            return;
        }
    }

    // Pass 15: Multi-Row Shared-KV Verify Attention for rows=2..4 (1.5x-2.0x faster than 17.5 KiB split!)
    const int G_gv = (kv_heads > 0) ? (heads / kv_heads) : 0;
    if (rows >= 2 && rows <= 4 && heads <= 32 && kv_heads > 0 && (heads % kv_heads) == 0 && G_gv >= 1 && G_gv <= 3) {
        launch_attn_k8v4_prefill(
            q_raw, q_scale, rel_tab, sink, gate, global_kv_slab, block_table, nullptr, out,
            pos0, rows, 1, global_visit_idx, num_global_visits, 0,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, stream,
            host_kv_slab, vram_blocks, kv_is_k4v4, d_meta);
        return;
    }

    // Fast 4-warp zero-SMEM register decode path for rows==1 (4-Way Batched Plain at 8K/30K!)
    if (rows == 1 && d_meta == nullptr) {
        id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_decode_meta_kernel");
        id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
        if (!pso || !pso_m) return;
        {
            const MetalMemRange reads[5] = {
                MetalMemRange::make(q_raw, q_bytes),
                MetalMemRange::make(rel_tab, rel_bytes),
                MetalMemRange::make(global_kv_slab, vram_bytes),
                MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0),
                MetalMemRange::make(block_table, 4),
            };
            const MetalMemRange writes[2] = {
                MetalMemRange::make(use_o_ptr, use_o_bytes),
                MetalMemRange::make(use_ml_ptr, use_ml_bytes),
            };
            auto se = ctx->acquire_encoder_concurrent(reads, 5, writes, 2);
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
            if (slot) {
                [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:7];
                [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:8];
            } else {
                bind_buf(enc, ctx, part_o, 7);
                bind_buf(enc, ctx, part_ml, 8);
            }
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
            const MetalMemRange reads[4] = {
                MetalMemRange::make(use_o_ptr, use_o_bytes),
                MetalMemRange::make(use_ml_ptr, use_ml_bytes),
                MetalMemRange::make(sink, sink_bytes),
                MetalMemRange::make(gate, q_bytes),
            };
            const MetalMemRange writes[1] = {
                MetalMemRange::make(out, q_bytes),
            };
            auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
            id<MTLComputeCommandEncoder> enc = se.enc;
            if (!enc) return;
            MtlAttnMergeArgs mp{heads, num_splits};
            [enc setComputePipelineState:pso_m];
            if (slot) {
                [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
                [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
            } else {
                bind_buf(enc, ctx, part_o, 0);
                bind_buf(enc, ctx, part_ml, 1);
            }
            bind_buf(enc, ctx, sink, 2);
            bind_buf(enc, ctx, gate, 3);
            bind_buf(enc, ctx, out, 4);
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_k8v4_global_verify_split_kernel");
    id<MTLComputePipelineState> pso_m = ctx->pipeline("attn_k8v4_merge_meta_kernel");
    if (!pso || !pso_m) return;
    {
        const MetalMemRange reads[6] = {
            MetalMemRange::make(q_raw, q_bytes),
            MetalMemRange::make(rel_tab, rel_bytes),
            MetalMemRange::make(global_kv_slab, vram_bytes),
            MetalMemRange::make(host_kv_slab, host_kv_slab ? 1 : 0),
            MetalMemRange::make(block_table, 4),
            MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(use_o_ptr, use_o_bytes),
            MetalMemRange::make(use_ml_ptr, use_ml_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 6, writes, 2);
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
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:6];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:7];
        } else {
            bind_buf(enc, ctx, part_o, 6);
            bind_buf(enc, ctx, part_ml, 7);
        }
        bind_buf(enc, ctx, d_meta, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        const NSUInteger split_tg = (rows <= 4) ? 128 : 256;
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(split_tg, 1, 1)];
    }
    {
        const MetalMemRange reads[4] = {
            MetalMemRange::make(use_o_ptr, use_o_bytes),
            MetalMemRange::make(use_ml_ptr, use_ml_bytes),
            MetalMemRange::make(sink, sink_bytes),
            MetalMemRange::make(gate, q_bytes),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(out, q_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlAttnMergeArgs mp{heads, num_splits};
        [enc setComputePipelineState:pso_m];
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
        } else {
            bind_buf(enc, ctx, part_o, 0);
            bind_buf(enc, ctx, part_ml, 1);
        }
        bind_buf(enc, ctx, sink, 2);
        bind_buf(enc, ctx, gate, 3);
        bind_buf(enc, ctx, out, 4);
        [enc setBytes:&mp length:sizeof(mp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void launch_attn_k8v4_local_multi(
    const AttnLocalMultiArgs& a, int num_streams, const bf16_t* q_scale,
    int visit_sub_idx, int num_global_visits, int window, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, int kv_is_k4v4, DeviceStreamHandle stream) {
    if (num_streams <= 0 || num_streams > kMaxMultiStreams) return;
    auto* ctx = get_ctx(stream);
    const int G = (kv_heads > 0) ? (heads / kv_heads) : 0;

    // Pass 12: Single-dispatch multi-stream SWA for all-rows==1 (eliminates 160->40 dispatches on 4-way!)
    if (heads <= 32 && kv_heads > 0 && (heads % kv_heads) == 0 && G >= 1 && G <= 3) {
        int act_idx[kMaxMultiStreams];
        int n_act = 0;
        bool all_r1 = true;
        for (int s = 0; s < num_streams; ++s) {
            if (a.rows[s] > 0) {
                if (a.rows[s] != 1) { all_r1 = false; break; }
                act_idx[n_act++] = s;
            }
        }
        if (all_r1 && n_act >= 1) {
            const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
            const size_t ring_bytes = static_cast<size_t>(window) * tok_bytes;
            const int s0 = act_idx[0];
            const bf16_t* q_base = a.q_raw[s0];
            const bf16_t* rel_base = a.rel_tab[s0];
            const bf16_t* sink_base = a.sink[s0];
            const bf16_t* gate_base = a.gate[s0];
            const uint8_t* chunk_base = a.chunk[s0];
            bf16_t* out_base = a.out[s0];
            bool layout_ok = (q_base && sink_base && gate_base && out_base);
            bool contiguous_rows = true;
            int total_rows = 0;
            int max_span = 0;
            MtlAttnSwaMultiArgs mp{};
            mp.num_streams = n_act;
            mp.visit_sub_idx = visit_sub_idx;
            mp.window = window;
            mp.heads = heads;
            mp.kv_heads = kv_heads;
            mp.rel_extent = rel_extent;
            mp.k4v4 = kv_is_k4v4;
            mp.has_rel = rel_base ? 1 : 0;
            mp.has_swa_chunk = chunk_base ? 1 : 0;
            mp.qk_clip = qk_clip;
            for (int i = 0; i < n_act && layout_ok; ++i) {
                const int s = act_idx[i];
                if (!a.q_raw[s] || !a.ring[s] || !a.sink[s] || !a.gate[s] || !a.out[s]) { layout_ok = false; break; }
                const ptrdiff_t dq = a.q_raw[s] - q_base;
                const ptrdiff_t q_stride = static_cast<ptrdiff_t>(heads) * 128;
                if (dq < 0 || (dq % q_stride) != 0) { layout_ok = false; break; }
                const int roff = static_cast<int>(dq / q_stride);
                if (roff != i) contiguous_rows = false;
                if ((a.rel_tab[s] != nullptr) != (rel_base != nullptr)) { layout_ok = false; break; }
                if (rel_base && a.rel_tab[s] != rel_base + static_cast<ptrdiff_t>(roff) * heads * rel_extent) { layout_ok = false; break; }
                if (a.sink[s] != sink_base + static_cast<ptrdiff_t>(roff) * heads) { layout_ok = false; break; }
                if (a.gate[s] != gate_base + static_cast<ptrdiff_t>(roff) * q_stride) { layout_ok = false; break; }
                if (a.out[s] != out_base + static_cast<ptrdiff_t>(roff) * q_stride) { layout_ok = false; break; }
                if ((a.chunk[s] != nullptr) != (chunk_base != nullptr)) { layout_ok = false; break; }
                if (chunk_base && a.chunk[s] != chunk_base + static_cast<ptrdiff_t>(roff) * static_cast<ptrdiff_t>(tok_bytes)) { layout_ok = false; break; }
                mp.pos0[i] = a.pos0[s];
                mp.row_offs[i] = roff;
                mp.has_meta[i] = a.meta[s] ? 1 : 0;
                total_rows = std::max(total_rows, roff + 1);
                const int sp = a.meta[s] ? window : std::min(a.pos0[s] + 1, window);
                max_span = std::max(max_span, sp);
            }
            if (layout_ok) {
                int num_splits = 1;
                if (n_act == 1 && max_span > 256) {
                    num_splits = std::clamp((max_span + 127) / 128, 2, (kv_heads >= 8) ? 4 : 8);
                } else if (n_act == 2 && max_span > 256) {
                    num_splits = std::clamp((max_span + 255) / 256, 2, (kv_heads >= 8) ? 2 : 4);
                } else if (n_act == 3 && max_span > 384) {
                    num_splits = 2;
                } else if (n_act == 4 && kv_heads < 8 && max_span > 384) {
                    num_splits = 2;
                }
                if (num_splits > 1 && (!contiguous_rows || total_rows > 8)) {
                    num_splits = 1;
                }
                MetalStreamContext::SwaSplitSlot slot{};
                if (num_splits > 1) {
                    slot = ctx->swa_split_slot(0);
                    if (!slot) num_splits = 1;
                }
                mp.num_splits = num_splits;
                id<MTLComputePipelineState> pso = ctx->pipeline("attn_swa_multi_decode1_kernel");
                id<MTLComputePipelineState> pso_m = (num_splits > 1) ? ctx->pipeline("attn_k8v4_merge_meta_kernel") : nil;
                if (pso && (num_splits == 1 || pso_m)) {
                    const size_t q_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * 128 * 2;
                    const size_t rel_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
                    const size_t sink_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * 2;
                    {
                        MetalMemRange reads[24];
                        int nr = 0;
                        reads[nr++] = MetalMemRange::make(q_base, q_bytes);
                        if (rel_base) reads[nr++] = MetalMemRange::make(rel_base, rel_bytes);
                        if (chunk_base) reads[nr++] = MetalMemRange::make(chunk_base, static_cast<size_t>(total_rows) * tok_bytes);
                        for (int i = 0; i < n_act; ++i) {
                            const int s = act_idx[i];
                            reads[nr++] = MetalMemRange::make(a.ring[s] + static_cast<size_t>(visit_sub_idx) * ring_bytes, ring_bytes);
                            if (a.meta[s]) reads[nr++] = MetalMemRange::make(a.meta[s], sizeof(DecodeStepMeta));
                        }
                        if (num_splits == 1) {
                            reads[nr++] = MetalMemRange::make(sink_base, sink_bytes);
                            reads[nr++] = MetalMemRange::make(gate_base, q_bytes);
                        }
                        MetalMemRange writes[2];
                        int nw = 0;
                        if (num_splits == 1) {
                            writes[nw++] = MetalMemRange::make(out_base, q_bytes);
                        } else {
                            writes[nw++] = MetalMemRange::make(slot.o_ptr, slot.o_bytes);
                            writes[nw++] = MetalMemRange::make(slot.ml_ptr, slot.ml_bytes);
                        }
                        auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
                        id<MTLComputeCommandEncoder> enc = se.enc;
                        if (!enc) return;
                        [enc setComputePipelineState:pso];
                        bind_buf(enc, ctx, q_base, 0);
                        bind_buf(enc, ctx, q_scale, 1);
                        bind_buf(enc, ctx, rel_base, 2);
                        bind_buf(enc, ctx, chunk_base, 3);
                        bind_buf(enc, ctx, sink_base, 4);
                        bind_buf(enc, ctx, gate_base, 5);
                        bind_buf(enc, ctx, out_base, 6);
                        if (slot) {
                            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:7];
                            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:8];
                        } else {
                            bind_buf(enc, ctx, nullptr, 7);
                            bind_buf(enc, ctx, nullptr, 8);
                        }
                        for (int i = 0; i < 8; ++i) {
                            bind_buf(enc, ctx, (i < n_act) ? a.ring[act_idx[i]] : nullptr, 9 + i);
                        }
                        for (int i = 0; i < 8; ++i) {
                            bind_buf(enc, ctx, (i < n_act) ? a.meta[act_idx[i]] : nullptr, 17 + i);
                        }
                        [enc setBytes:&mp length:sizeof(mp) atIndex:25];
                        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, n_act)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (num_splits > 1) {
                        const MetalMemRange r2[4] = {
                            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
                            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
                            MetalMemRange::make(sink_base, sink_bytes),
                            MetalMemRange::make(gate_base, q_bytes),
                        };
                        const MetalMemRange w2[1] = {MetalMemRange::make(out_base, q_bytes)};
                        auto se = ctx->acquire_encoder_concurrent(r2, 4, w2, 1);
                        id<MTLComputeCommandEncoder> enc = se.enc;
                        if (!enc) return;
                        MtlAttnMergeArgs mg{heads, num_splits};
                        [enc setComputePipelineState:pso_m];
                        [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
                        [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
                        bind_buf(enc, ctx, sink_base, 2);
                        bind_buf(enc, ctx, gate_base, 3);
                        bind_buf(enc, ctx, out_base, 4);
                        [enc setBytes:&mg length:sizeof(mg) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(heads, total_rows, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    return;
                }
            }
        }
    }

    // Concurrent multi-stream Split-K SWA: Pass 1 runs ALL streams (up to 8) into disjoint split slots -> 1 barrier -> Pass 2 merges ALL streams!
    bool use_multi_split = (num_streams <= kMaxMultiStreams && heads <= 32 && kv_heads > 0 && G >= 1 && G <= 3);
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
                const size_t tok_bytes = swa_tok_bytes_for(kv_heads, kv_is_k4v4);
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

void launch_attn_global_multi_decode1(
    const AttnGlobalMultiArgs& a, int num_streams, const bf16_t* q_scale,
    const uint8_t* global_kv_slab, float* part_o, DeviceFloat2* part_ml,
    int global_visit_idx, int num_global_visits, int heads, int kv_heads, int rel_extent,
    float qk_clip, float floor_pos, float alpha, DeviceStreamHandle stream,
    const uint8_t* host_kv_slab, int32_t vram_blocks, int kv_is_k4v4) {
    if (num_streams <= 0 || num_streams > kMaxMultiStreams) return;
    auto* ctx = get_ctx(stream);
    const int G = (kv_heads > 0) ? (heads / kv_heads) : 0;

    if (heads <= 32 && kv_heads > 0 && (heads % kv_heads) == 0 && G >= 1 && G <= 3) {
        int act_idx[kMaxMultiStreams];
        int n_act = 0;
        bool all_r1 = true;
        for (int s = 0; s < num_streams; ++s) {
            if (a.rows[s] > 0) {
                if (a.rows[s] != 1) { all_r1 = false; break; }
                act_idx[n_act++] = s;
            }
        }
        if (all_r1 && n_act >= 1) {
            const size_t tok_bytes = static_cast<size_t>(kv_heads) *
                ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208));
            const size_t vram_bytes = (vram_blocks > 0)
                ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes)
                : 1;
            const int s0 = act_idx[0];
            const bf16_t* q_base = a.q_raw[s0];
            const bf16_t* rel_base = a.rel_tab[s0];
            const bf16_t* sink_base = a.sink[s0];
            const bf16_t* gate_base = a.gate[s0];
            bf16_t* out_base = a.out[s0];
            bool layout_ok = (q_base && sink_base && gate_base && out_base && global_kv_slab);
            bool contiguous_rows = true;
            bool any_meta = false;
            int total_rows = 0;
            int max_seq = 0;
            int min_seq = INT32_MAX;
            struct MtlAttnGlobalMultiArgs {
                int num_streams;
                int num_splits;
                int visit_sub_idx;
                int num_global_visits;
                int heads;
                int kv_heads;
                int rel_extent;
                int k4v4;
                int vram_blocks;
                int has_rel;
                int has_host;
                float qk_clip;
                float floor_pos;
                float alpha;
                int pos0[8];
                int row_offs[8];
                int has_meta[8];
            } mp{};
            mp.num_streams = n_act;
            mp.visit_sub_idx = global_visit_idx;
            mp.num_global_visits = num_global_visits;
            mp.heads = heads;
            mp.kv_heads = kv_heads;
            mp.rel_extent = rel_extent;
            mp.k4v4 = kv_is_k4v4;
            mp.vram_blocks = vram_blocks;
            mp.has_rel = rel_base ? 1 : 0;
            mp.has_host = host_kv_slab ? 1 : 0;
            mp.qk_clip = qk_clip;
            mp.floor_pos = floor_pos;
            mp.alpha = alpha;

            for (int i = 0; i < n_act && layout_ok; ++i) {
                const int s = act_idx[i];
                if (!a.q_raw[s] || !a.block_table[s] || !a.sink[s] || !a.gate[s] || !a.out[s]) {
                    layout_ok = false; break;
                }
                const ptrdiff_t dq = a.q_raw[s] - q_base;
                const ptrdiff_t q_stride = static_cast<ptrdiff_t>(heads) * 128;
                if (dq < 0 || (dq % q_stride) != 0) { layout_ok = false; break; }
                const int roff = static_cast<int>(dq / q_stride);
                if (roff != i) contiguous_rows = false;
                if ((a.rel_tab[s] != nullptr) != (rel_base != nullptr)) { layout_ok = false; break; }
                if (rel_base && a.rel_tab[s] != rel_base + static_cast<ptrdiff_t>(roff) * heads * rel_extent) {
                    layout_ok = false; break;
                }
                if (a.sink[s] != sink_base + static_cast<ptrdiff_t>(roff) * heads) { layout_ok = false; break; }
                if (a.gate[s] != gate_base + static_cast<ptrdiff_t>(roff) * q_stride) { layout_ok = false; break; }
                if (a.out[s] != out_base + static_cast<ptrdiff_t>(roff) * q_stride) { layout_ok = false; break; }
                mp.pos0[i] = a.pos0[s];
                mp.row_offs[i] = roff;
                mp.has_meta[i] = a.meta[s] ? 1 : 0;
                if (a.meta[s]) any_meta = true;
                total_rows = std::max(total_rows, roff + 1);
                const int seq_i = a.pos0[s] + 1;
                max_seq = std::max(max_seq, seq_i);
                min_seq = std::min(min_seq, seq_i);
            }

            if (layout_ok) {
                int num_splits = 1;
                if (any_meta) {
                    num_splits = (n_act >= 4) ? 8 : kAttnMaxSplits;
                } else if (max_seq > 512 || (n_act == 1 && max_seq > 256)) {
                    // Target ~128 total TGs across (kv_heads * num_splits * n_act), <= kAttnMaxSplits.
                    const int base_tgs = std::max(1, n_act * kv_heads);
                    const int tg_splits = (128 + base_tgs - 1) / base_tgs;
                    const int len_splits = std::max(1, (max_seq + 255) / 256);
                    num_splits = std::clamp(std::min(tg_splits, len_splits), 1, kAttnMaxSplits);
                    // Pass 16: Scale Split-K up to kAttnMaxSplits (16) for long contexts (16K-75K+)
                    // and heterogeneous batches (proven 157.2 GB/s on 8x75K M4 Pro!).
                    if (max_seq >= 16384) {
                        num_splits = kAttnMaxSplits;
                    } else if (max_seq >= 4096 || (min_seq > 0 && max_seq >= 1024 && max_seq > min_seq * 2)) {
                        num_splits = std::max(num_splits, std::min(8, kAttnMaxSplits));
                    }
                }
                if (num_splits > 1 && (!contiguous_rows || total_rows > 8)) {
                    num_splits = 1;
                }
                MetalStreamContext::SwaSplitSlot slot{};
                if (num_splits > 1) {
                    slot = ctx->swa_split_slot(0);
                    if (!slot) num_splits = 1;
                }
                mp.num_splits = num_splits;
                id<MTLComputePipelineState> pso = ctx->pipeline(
                    ((kv_is_k4v4 & 2) != 0) ? "attn_global_multi_decode1_g3_kernel"
                                            : "attn_global_multi_decode1_kernel");
                id<MTLComputePipelineState> pso_m = (num_splits > 1) ? ctx->pipeline("attn_k8v4_merge_meta_kernel") : nil;
                if (pso && (num_splits == 1 || pso_m)) {
                    const size_t q_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * 128 * 2;
                    const size_t rel_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * static_cast<size_t>(rel_extent) * 2;
                    const size_t sink_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(heads) * 2;
                    {
                        MetalMemRange reads[24];
                        int nr = 0;
                        reads[nr++] = MetalMemRange::make(q_base, q_bytes);
                        if (rel_base) reads[nr++] = MetalMemRange::make(rel_base, rel_bytes);
                        reads[nr++] = MetalMemRange::make(global_kv_slab, vram_bytes);
                        if (host_kv_slab) reads[nr++] = MetalMemRange::make(host_kv_slab, 1);
                        for (int i = 0; i < n_act; ++i) {
                            const int s = act_idx[i];
                            reads[nr++] = MetalMemRange::make(a.block_table[s], 4);
                            if (a.meta[s]) reads[nr++] = MetalMemRange::make(a.meta[s], sizeof(DecodeStepMeta));
                        }
                        if (num_splits == 1) {
                            reads[nr++] = MetalMemRange::make(sink_base, sink_bytes);
                            reads[nr++] = MetalMemRange::make(gate_base, q_bytes);
                        }
                        MetalMemRange writes[2];
                        int nw = 0;
                        if (num_splits == 1) {
                            writes[nw++] = MetalMemRange::make(out_base, q_bytes);
                        } else {
                            writes[nw++] = MetalMemRange::make(slot.o_ptr, slot.o_bytes);
                            writes[nw++] = MetalMemRange::make(slot.ml_ptr, slot.ml_bytes);
                        }
                        auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
                        id<MTLComputeCommandEncoder> enc = se.enc;
                        if (!enc) return;
                        [enc setComputePipelineState:pso];
                        bind_buf(enc, ctx, q_base, 0);
                        bind_buf(enc, ctx, q_scale, 1);
                        bind_buf(enc, ctx, rel_base, 2);
                        bind_buf(enc, ctx, global_kv_slab, 3);
                        bind_buf(enc, ctx, host_kv_slab, 4);
                        bind_buf(enc, ctx, sink_base, 5);
                        bind_buf(enc, ctx, gate_base, 6);
                        bind_buf(enc, ctx, out_base, 7);
                        if (slot) {
                            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:8];
                            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:9];
                        } else {
                            bind_buf(enc, ctx, nullptr, 8);
                            bind_buf(enc, ctx, nullptr, 9);
                        }
                        for (int i = 0; i < 8; ++i) {
                            bind_buf(enc, ctx, (i < n_act) ? a.block_table[act_idx[i]] : nullptr, 10 + i);
                        }
                        for (int i = 0; i < 8; ++i) {
                            bind_buf(enc, ctx, (i < n_act) ? a.meta[act_idx[i]] : nullptr, 18 + i);
                        }
                        [enc setBytes:&mp length:sizeof(mp) atIndex:26];
                        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, n_act)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    if (num_splits > 1) {
                        const MetalMemRange r2[4] = {
                            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
                            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
                            MetalMemRange::make(sink_base, sink_bytes),
                            MetalMemRange::make(gate_base, q_bytes),
                        };
                        const MetalMemRange w2[1] = {MetalMemRange::make(out_base, q_bytes)};
                        auto se = ctx->acquire_encoder_concurrent(r2, 4, w2, 1);
                        id<MTLComputeCommandEncoder> enc = se.enc;
                        if (!enc) return;
                        MtlAttnMergeArgs mg{heads, num_splits};
                        [enc setComputePipelineState:pso_m];
                        [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
                        [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
                        bind_buf(enc, ctx, sink_base, 2);
                        bind_buf(enc, ctx, gate_base, 3);
                        bind_buf(enc, ctx, out_base, 4);
                        [enc setBytes:&mg length:sizeof(mg) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(heads, total_rows, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    return;
                }
            }
        }
    }

    for (int s = 0; s < num_streams; ++s) {
        if (a.rows[s] <= 0) continue;
        launch_attn_k8v4_global_verify_split(
            a.q_raw[s], q_scale, a.rel_tab[s], a.sink[s], a.gate[s], global_kv_slab, a.block_table[s],
            part_o, part_ml, a.out[s], a.pos0[s], a.rows[s], global_visit_idx, num_global_visits,
            heads, kv_heads, rel_extent, qk_clip, floor_pos, alpha, stream, host_kv_slab, vram_blocks,
            kv_is_k4v4, a.meta[s]);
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
    if (rows <= 12 && out_bf16 && !out_fp32) {
        FusedQ6Proj p0{lo4, hi2, scales, out_bf16, N};
        if (dispatch_q6_repacked_gemv(x, &p0, 1, rows, K, stream)) return;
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
        const NSUInteger w16_tg = 64;
        const int w16_rows_per_tg = static_cast<int>(w16_tg >> 4);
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
        } else if (rows == 3) {
            kname = "gemv_q6_g32_r3_kernel";
            grid = MTLSizeMake((N + w16_rows_per_tg - 1) / w16_rows_per_tg, 1, 1);
            tg = MTLSizeMake(w16_tg, 1, 1);
        } else if (rows <= 4) {
            kname = "gemv_q6_g32_r4_kernel";
            grid = MTLSizeMake((N + w16_rows_per_tg - 1) / w16_rows_per_tg, 1, 1);
            tg = MTLSizeMake(w16_tg, 1, 1);
        } else if (rows == 5 && N <= 4096) {
            kname = "gemv_q6_g32_r5_kernel";
            grid = MTLSizeMake((N + vec_rows_per_tg - 1) / vec_rows_per_tg, 1, 1);
            tg = MTLSizeMake(vec_tg, 1, 1);
        } else if (rows <= 12 && N <= 16384) {
            kname = "gemv_q6_g32_r4_kernel";
            grid = MTLSizeMake((N + w16_rows_per_tg - 1) / w16_rows_per_tg, (rows + 3) / 4, 1);
            tg = MTLSizeMake(w16_tg, 1, 1);
        } else if (N > 4096) {
            kname = "gemm_q6_g32_m16_bn32_kernel";
            grid = MTLSizeMake((N + 31) / 32, 1, 1);
            tg = MTLSizeMake(64, 1, 1);
        } else if (rows <= 12 || N <= 1536) {
            kname = "gemv_q6_g32_r4_kernel";
            grid = MTLSizeMake((N + w16_rows_per_tg - 1) / w16_rows_per_tg, (rows + 3) / 4, 1);
            tg = MTLSizeMake(w16_tg, 1, 1);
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
        bind_buf(enc, ctx, scratch_w2, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, top_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    if (out) {
        launch_moe_combine_batch(scratch_w2, expert_ids, expert_weights, out, 1, top_k, N, stream);
    }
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
    const MetalMemRange rw[1] = {MetalMemRange::make(x, static_cast<size_t>(n) * 4)};
    auto se = ctx->acquire_encoder_concurrent(rw, 1, rw, 1);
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
    const MetalMemRange reads[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(stride) * 4),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_val, static_cast<size_t>(rows) * 4),
        MetalMemRange::make(out_id, static_cast<size_t>(rows) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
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
    const int tok_bytes = static_cast<int>(swa_tok_bytes_for(kv_heads, kv_is_k4v4));
    const MetalMemRange reads[2] = {
        MetalMemRange::make(swa_rings_vram, static_cast<size_t>(num_local_visits) * static_cast<size_t>(window) * static_cast<size_t>(tok_bytes)),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(backup_buf, static_cast<size_t>(num_local_visits) * static_cast<size_t>(count) * static_cast<size_t>(tok_bytes)),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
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
    const int tok_bytes = static_cast<int>(swa_tok_bytes_for(kv_heads, kv_is_k4v4));
    const MetalMemRange reads[1] = {
        MetalMemRange::make(backup_buf, static_cast<size_t>(num_local_visits) * static_cast<size_t>(count) * static_cast<size_t>(tok_bytes)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(swa_rings_vram, static_cast<size_t>(num_local_visits) * static_cast<size_t>(window) * static_cast<size_t>(tok_bytes)),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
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
    const size_t conv_bytes = static_cast<size_t>(num_visits) * static_cast<size_t>(6 * C + 6 * kv_width) * sizeof(float);
    const size_t saved_bytes = static_cast<size_t>(num_visits) * static_cast<size_t>(max_count) * static_cast<size_t>(2 * C + 2 * kv_width) * 2;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(conv_backup_vram, conv_bytes),
        MetalMemRange::make(saved_x, saved_bytes),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(conv_state_vram, conv_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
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
    const MetalMemRange reads[1] = {
        MetalMemRange::make(src_bf16, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(dst_taps, static_cast<size_t>(rows) * static_cast<size_t>(num_taps) * static_cast<size_t>(C) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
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
    const MetalMemRange reads[1] = {
        MetalMemRange::make(targets, static_cast<size_t>(rows) * static_cast<size_t>(num_taps) * static_cast<size_t>(C) * 2),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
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
    const size_t q_bytes = static_cast<size_t>(rows) * static_cast<size_t>(num_q_heads) * static_cast<size_t>(head_dim) * 2;
    const size_t k_bytes = static_cast<size_t>(rows) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(head_dim) * 2;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(q_bf16, q_bytes),
        MetalMemRange::make(k_bf16, k_bytes),
        MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(q_bf16, q_bytes),
        MetalMemRange::make(k_bf16, k_bytes),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 2);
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
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(x, rc2),
        MetalMemRange::make(residual, rc2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(residual, rc2),
        MetalMemRange::make(out, rc2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 2);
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
    const size_t nb = static_cast<size_t>(n_elems) * 2;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(gate, nb),
        MetalMemRange::make(up, nb),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out, nb),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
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
    const size_t in_b = static_cast<size_t>(rows) * static_cast<size_t>(kv_width) * 2;
    const size_t ring_b = static_cast<size_t>(window) * static_cast<size_t>(2 * kv_width) * 2;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(k_bf16, in_b),
        MetalMemRange::make(v_bf16, in_b),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(local_ring ? (local_ring + static_cast<size_t>(local_idx) * static_cast<size_t>(window) * static_cast<size_t>(2 * kv_width)) : nullptr, ring_b),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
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
    const size_t in_b = static_cast<size_t>(rows) * static_cast<size_t>(kv_heads) * 128 * 2;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(k_bf16, in_b),
        MetalMemRange::make(v_bf16, in_b),
        MetalMemRange::make(block_table, 4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(global_kv_slab, 1),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 1);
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
    id<MTLComputePipelineState> pso_m = (num_splits > 1) ? ctx->pipeline("dspark_block_attn_merge_kernel") : nil;
    if (!pso || (num_splits > 1 && !pso_m)) return;

    const size_t q_b = static_cast<size_t>(block_size) * static_cast<size_t>(heads) * 128 * 2;
    const size_t kv_b = static_cast<size_t>(block_size) * static_cast<size_t>(kv_heads) * 128 * 2;
    MetalMemRange ctx_range{};
    if (is_local) {
        const size_t ring_b = static_cast<size_t>(window) * static_cast<size_t>(2 * kv_heads * 128) * 2;
        const auto* ring = static_cast<const bf16_t*>(ctx_kv_base);
        ctx_range = MetalMemRange::make(
            ring ? (ring + static_cast<size_t>(local_idx) * static_cast<size_t>(window) * static_cast<size_t>(2 * kv_heads * 128)) : nullptr,
            ring_b);
    } else {
        ctx_range = MetalMemRange::make(ctx_kv_base, ctx_kv_base ? 1 : 0);
    }

    MtlDsparkAttnArgs p{ctx_start, pos0, block_size, is_local, local_idx, window, heads, kv_heads, num_splits, d_meta ? 1 : 0};

    if (num_splits == 1) {
        // Single-split fast path: writes directly to out_bf16 and skips merge dispatch!
        const MetalMemRange reads[6] = {
            MetalMemRange::make(q_bf16, q_b),
            MetalMemRange::make(blk_k, kv_b),
            MetalMemRange::make(blk_v, kv_b),
            ctx_range,
            MetalMemRange::make(block_table, 4),
            MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(out_bf16, q_b),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 6, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, q_bf16, 0);
        bind_buf(enc, ctx, blk_k, 1);
        bind_buf(enc, ctx, blk_v, 2);
        bind_buf(enc, ctx, ctx_kv_base, 3);
        bind_buf(enc, ctx, block_table, 4);
        bind_buf(enc, ctx, part_o, 5);
        bind_buf(enc, ctx, part_ml, 6);
        bind_buf(enc, ctx, d_meta, 7);
        bind_buf(enc, ctx, out_bf16, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    MetalStreamContext::SwaSplitSlot slot{};
    if (block_size <= 8 && heads <= 32) {
        slot = ctx->swa_split_slot(ctx->next_split_slot());
    }
    const void* use_o_ptr = slot ? slot.o_ptr : static_cast<const void*>(part_o);
    const size_t use_o_bytes = slot ? slot.o_bytes
        : (static_cast<size_t>(block_size) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * 128 * sizeof(float));
    const void* use_ml_ptr = slot ? slot.ml_ptr : static_cast<const void*>(part_ml);
    const size_t use_ml_bytes = slot ? slot.ml_bytes
        : (static_cast<size_t>(block_size) * static_cast<size_t>(heads) * static_cast<size_t>(kAttnMaxSplits) * sizeof(DeviceFloat2));

    {
        const MetalMemRange reads[6] = {
            MetalMemRange::make(q_bf16, q_b),
            MetalMemRange::make(blk_k, kv_b),
            MetalMemRange::make(blk_v, kv_b),
            ctx_range,
            MetalMemRange::make(block_table, 4),
            MetalMemRange::make(d_meta, sizeof(DecodeStepMeta)),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(use_o_ptr, use_o_bytes),
            MetalMemRange::make(use_ml_ptr, use_ml_bytes),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 6, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, q_bf16, 0);
        bind_buf(enc, ctx, blk_k, 1);
        bind_buf(enc, ctx, blk_v, 2);
        bind_buf(enc, ctx, ctx_kv_base, 3);
        bind_buf(enc, ctx, block_table, 4);
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:5];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:6];
        } else {
            bind_buf(enc, ctx, part_o, 5);
            bind_buf(enc, ctx, part_ml, 6);
        }
        bind_buf(enc, ctx, d_meta, 7);
        bind_buf(enc, ctx, out_bf16, 8);
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_splits, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        const MetalMemRange reads[2] = {
            MetalMemRange::make(use_o_ptr, use_o_bytes),
            MetalMemRange::make(use_ml_ptr, use_ml_bytes),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(out_bf16, q_b),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_m];
        if (slot) {
            [enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
            [enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
        } else {
            bind_buf(enc, ctx, part_o, 0);
            bind_buf(enc, ctx, part_ml, 1);
        }
        bind_buf(enc, ctx, out_bf16, 2);
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(heads, block_size, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void launch_dspark_dequant_q6_rows(
    const uint8_t* lo4, const uint8_t* hi2, const fp16_t* sc, bf16_t* out_bf16,
    int row_start, int num_rows, int K, DeviceStreamHandle stream) {
    if (num_rows <= 0 || K <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("dspark_dequant_q6_rows_kernel");
    if (!pso) return;
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(num_rows) * static_cast<size_t>(K) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(nullptr, 0, writes, 1);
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
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(num_rows) * static_cast<size_t>(K) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(nullptr, 0, writes, 1);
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
    const int ngrp = K >> 5;
    const MetalMemRange reads[1] = {
        MetalMemRange::make(in_fp32, static_cast<size_t>(num_rows) * static_cast<size_t>(K) * 4),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_codes ? (out_codes + static_cast<size_t>(row_start) * static_cast<size_t>(K)) : nullptr,
                            static_cast<size_t>(num_rows) * static_cast<size_t>(K)),
        MetalMemRange::make(out_sc ? (out_sc + static_cast<size_t>(row_start) * static_cast<size_t>(ngrp)) : nullptr,
                            static_cast<size_t>(num_rows) * static_cast<size_t>(ngrp) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 2);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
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
    const size_t nb = static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2;
    const MetalMemRange reads[1] = {MetalMemRange::make(in, nb)};
    const MetalMemRange writes[1] = {MetalMemRange::make(out, nb)};
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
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
    const MetalMemRange writes[2] = {
        MetalMemRange::make(out_w_state, static_cast<size_t>(out_rows) * static_cast<size_t>(two_r) * 2),
        MetalMemRange::make(out_w_ctx, static_cast<size_t>(out_rows) * static_cast<size_t>(two_c) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(nullptr, 0, writes, 2);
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
    const MetalMemRange reads[2] = {
        MetalMemRange::make(hidden, static_cast<size_t>(n_spec) * static_cast<size_t>(C) * 2),
        MetalMemRange::make(f_rnn, static_cast<size_t>(C) * 2),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_concat, static_cast<size_t>(n_spec) * static_cast<size_t>(2 * C) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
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
    const MetalMemRange rw[1] = {
        MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(cols) * 4),
    };
    auto se = ctx->acquire_encoder_concurrent(rw, 1, rw, 1);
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
    const MetalMemRange reads[1] = {
        MetalMemRange::make(d_token_id, sizeof(int32_t)),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_vec, static_cast<size_t>(rank) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 1);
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
    const size_t r4 = static_cast<size_t>(rank) * 4;
    const size_t r2 = static_cast<size_t>(rank) * 2;
    const MetalMemRange reads[3] = {
        MetalMemRange::make(raw_step, 3 * r4),
        MetalMemRange::make(ctx_step, 3 * r4),
        MetalMemRange::make(state_io, r2),
    };
    const MetalMemRange writes[2] = {
        MetalMemRange::make(state_io, r2),
        MetalMemRange::make(latent_out, r2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 2);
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
    const size_t v4 = static_cast<size_t>(vocab) * 4;
    const MetalMemRange reads[2] = {
        MetalMemRange::make(base_logits, v4),
        MetalMemRange::make(step_bias, v4),
    };
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_logits, v4),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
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
    const bool use_r64 = (rank == 64);
    const int n_blocks = use_r64 ? ((vocab + 127) / 128) : ((vocab + 31) / 32);
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline(
        use_r64 ? "dspark_markov_q8_multi_r64_top1_kernel" : "dspark_markov_q8_multi_block_top1_kernel");
    id<MTLComputePipelineState> pso_r = ctx->pipeline("dspark_markov_reduce_top1_kernel");
    if (!pso || !pso_r) return;

    const size_t r2 = static_cast<size_t>(rank) * 2;
    const size_t v4 = static_cast<size_t>(vocab) * 4;
    const size_t b4 = static_cast<size_t>(n_blocks) * 4;
    float* pv[4] = {scratch_part_vals0, scratch_part_vals1, scratch_part_vals2, scratch_part_vals3};
    int32_t* pi[4] = {scratch_part_ids0, scratch_part_ids1, scratch_part_ids2, scratch_part_ids3};
    int32_t* po[4] = {out_top1_id0, out_top1_id1, out_top1_id2, out_top1_id3};

    {
        const MetalMemRange reads[8] = {
            MetalMemRange::make(latent0, r2),
            MetalMemRange::make(ns >= 2 ? latent1 : nullptr, r2),
            MetalMemRange::make(ns >= 3 ? latent2 : nullptr, r2),
            MetalMemRange::make(ns >= 4 ? latent3 : nullptr, r2),
            MetalMemRange::make(base_logits0, v4),
            MetalMemRange::make(ns >= 2 ? base_logits1 : nullptr, v4),
            MetalMemRange::make(ns >= 3 ? base_logits2 : nullptr, v4),
            MetalMemRange::make(ns >= 4 ? base_logits3 : nullptr, v4),
        };
        const MetalMemRange writes[8] = {
            MetalMemRange::make(pv[0], b4),
            MetalMemRange::make(pi[0], b4),
            MetalMemRange::make(ns >= 2 ? pv[1] : nullptr, b4),
            MetalMemRange::make(ns >= 2 ? pi[1] : nullptr, b4),
            MetalMemRange::make(ns >= 3 ? pv[2] : nullptr, b4),
            MetalMemRange::make(ns >= 3 ? pi[2] : nullptr, b4),
            MetalMemRange::make(ns >= 4 ? pv[3] : nullptr, b4),
            MetalMemRange::make(ns >= 4 ? pi[3] : nullptr, b4),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 8, writes, 8);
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
    }

    for (int s = 0; s < ns; ++s) {
        const MetalMemRange reads[2] = {
            MetalMemRange::make(pv[s], b4),
            MetalMemRange::make(pi[s], b4),
        };
        const MetalMemRange writes[1] = {
            MetalMemRange::make(po[s], sizeof(int32_t)),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_r];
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
    if (rows <= 12 && out_bf16 && !out_fp32) {
        FusedQ6Proj p0{lo4, hi2, scales, out_bf16, N};
        if (dispatch_q6_repacked_gemv(x, &p0, 1, rows, K, stream)) return;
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

// =============================================================================
// Pass 11 Metal Fused Ops (strict IEEE-754 parity, 100% sound concurrency)
// =============================================================================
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
    DeviceStreamHandle stream) {
    if (rows <= 0 || C <= 0 || nq <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("attn_res_ar_norm_kernel");
    if (!pso) return;
    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc_part = static_cast<size_t>(rows) * static_cast<size_t>(C) * (partial_is_bf16 ? 2 : 4);
    MetalMemRange reads[9];
    int nr = 0;
    for (int b = 0; b < n_blocks && b < 8; ++b) {
        reads[nr++] = MetalMemRange::make(blocks.ptr[b], rc2);
    }
    reads[nr++] = MetalMemRange::make(partial, rc_part);
    const MetalMemRange writes[3] = {
        MetalMemRange::make(out0_bf16, rc2),
        MetalMemRange::make(nq > 1 ? out1_bf16 : nullptr, rc2),
        MetalMemRange::make(nq > 2 ? out2_bf16 : nullptr, rc2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, 3);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    MtlAttnResArgs p{n_blocks, partial_is_bf16, query ? 1 : 0, nq, rows, C, eps};
    [enc setComputePipelineState:pso];
    for (int b = 0; b < 8; ++b) {
        bind_buf(enc, ctx, (b < n_blocks) ? blocks.ptr[b] : nullptr, b);
    }
    bind_buf(enc, ctx, partial, 8);
    bind_buf(enc, ctx, query, 9);
    bind_buf(enc, ctx, norm_w0, 10);
    bind_buf(enc, ctx, nq > 1 ? norm_w1 : nullptr, 11);
    bind_buf(enc, ctx, nq > 2 ? norm_w2 : nullptr, 12);
    bind_buf(enc, ctx, out0_bf16, 13);
    bind_buf(enc, ctx, nq > 1 ? out1_bf16 : nullptr, 14);
    bind_buf(enc, ctx, nq > 2 ? out2_bf16 : nullptr, 15);
    [enc setBytes:&p length:sizeof(p) atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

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
    bf16_t* norm_concat_2c_scratch) {
    if (rows <= 0 || C <= 0 || rank <= 0) return;
    // Empirical M4 Pro calibration: wide-grid 144-TG loop_gate_up + rms_norm_bf16 beats 1-TG/row loop_gate_up_norm
    // across rows=1..16 (34-58us vs 70-89us); use single-TG kernel only when caller passes gated_tmp_fp32 == nullptr.
    if (gated_tmp_fp32 == nullptr && rows <= 16) {
        auto* ctx = get_ctx(stream);
        MtlLoopGateArgs p{rows, C, rank, eps};
        const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
        const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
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
            const MetalMemRange writes[1] = {MetalMemRange::make(zeta_bf16, rz2)};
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
        id<MTLComputePipelineState> pso_un = ctx->pipeline("loop_gate_up_norm_kernel");
        if (!pso_un) return;
        const MetalMemRange reads[3] = {
            MetalMemRange::make(h_fp32, rc4),
            MetalMemRange::make(m_fp32, rc4),
            MetalMemRange::make(zeta_bf16, rz2),
        };
        const MetalMemRange writes[1] = {MetalMemRange::make(out_bf16, rc2)};
        auto se = ctx->acquire_encoder_concurrent(reads, 3, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_un];
        bind_buf(enc, ctx, h_fp32, 0);
        bind_buf(enc, ctx, m_fp32, 1);
        bind_buf(enc, ctx, zeta_bf16, 2);
        bind_buf(enc, ctx, forget_bf16, 3);
        bind_buf(enc, ctx, gain_bf16, 4);
        bind_buf(enc, ctx, norm_w_bf16, 5);
        bind_buf(enc, ctx, out_bf16, 6);
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    launch_loop_gate(h_fp32, m_fp32, down_bf16, forget_bf16, gain_bf16,
                     zeta_bf16, gated_tmp_fp32, rows, C, rank, eps, stream, norm_concat_2c_scratch);
    launch_rms_norm_bf16(nullptr, gated_tmp_fp32, norm_w_bf16, out_bf16, rows, C, eps, stream);
}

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
    bf16_t* norm_concat_2c_scratch) {
    if (rows <= 0 || C <= 0 || rank <= 0) return;
    if (rows > 16 || ((C & 3) != 0)) {
        // Large prefill fallback: reuse existing MMA-accelerated paths
        launch_loop_messages_role(bank0, bank1, q0, msg_3rc_scratch, rows, C, eps, stream);
        launch_loop_gate(h0, msg_3rc_scratch, down0, forget0, gain0, zeta_3rr_scratch, gated_3rc_scratch,
                         rows, C, rank, eps, stream, norm_concat_2c_scratch);
        launch_rms_norm_bf16(nullptr, gated_3rc_scratch, norm_w0, out0_bf16, rows, C, eps, stream);

        launch_loop_messages_role(bank0, bank1, q1, msg_3rc_scratch, rows, C, eps, stream);
        launch_loop_gate(h1, msg_3rc_scratch, down1, forget1, gain1, zeta_3rr_scratch, gated_3rc_scratch,
                         rows, C, rank, eps, stream, norm_concat_2c_scratch);
        launch_rms_norm_bf16(nullptr, gated_3rc_scratch, norm_w1, out1_bf16, rows, C, eps, stream);

        launch_loop_messages_role(bank0, bank1, q2, msg_3rc_scratch, rows, C, eps, stream);
        launch_loop_gate(h2, msg_3rc_scratch, down2, forget2, gain2, zeta_3rr_scratch, gated_3rc_scratch,
                         rows, C, rank, eps, stream, norm_concat_2c_scratch);
        launch_rms_norm_bf16(nullptr, gated_3rc_scratch, norm_w2, out2_bf16, rows, C, eps, stream);
        return;
    }

    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso_msg = ctx->pipeline("loop_messages_3role_kernel");
    id<MTLComputePipelineState> pso_dn = ctx->pipeline("loop_gate_down_3role_kernel");
    id<MTLComputePipelineState> pso_up = ctx->pipeline("loop_gate_up_3role_kernel");
    id<MTLComputePipelineState> pso_rn = ctx->pipeline("rms_norm_3role_kernel");
    if (!pso_msg || !pso_dn || !pso_up || !pso_rn) return;

    const size_t rc2 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 2;
    const size_t rc4 = static_cast<size_t>(rows) * static_cast<size_t>(C) * 4;
    const size_t msg3 = 3 * rc4;
    const size_t z3 = 3 * static_cast<size_t>(rows) * static_cast<size_t>(rank) * 2;
    MtlLoopMsgArgs mp{rows, 3, C, eps};
    MtlLoopGateArgs gp{rows, C, rank, eps};

    // 1. 3-role cross-pass messages
    {
        const MetalMemRange reads[2] = {MetalMemRange::make(bank0, rc2), MetalMemRange::make(bank1, rc2)};
        const MetalMemRange writes[1] = {MetalMemRange::make(msg_3rc_scratch, msg3)};
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_msg];
        bind_buf(enc, ctx, bank0, 0);
        bind_buf(enc, ctx, bank1, 1);
        bind_buf(enc, ctx, q0, 2);
        bind_buf(enc, ctx, q1, 3);
        bind_buf(enc, ctx, q2, 4);
        bind_buf(enc, ctx, msg_3rc_scratch, 5);
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 3, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 2. 3-role loop gate down
    {
        const MetalMemRange reads[4] = {
            MetalMemRange::make(h0, rc4),
            MetalMemRange::make(h1, rc4),
            MetalMemRange::make(h2, rc4),
            MetalMemRange::make(msg_3rc_scratch, msg3),
        };
        const MetalMemRange writes[1] = {MetalMemRange::make(zeta_3rr_scratch, z3)};
        auto se = ctx->acquire_encoder_concurrent(reads, 4, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_dn];
        bind_buf(enc, ctx, h0, 0);
        bind_buf(enc, ctx, h1, 1);
        bind_buf(enc, ctx, h2, 2);
        bind_buf(enc, ctx, msg_3rc_scratch, 3);
        bind_buf(enc, ctx, down0, 4);
        bind_buf(enc, ctx, down1, 5);
        bind_buf(enc, ctx, down2, 6);
        bind_buf(enc, ctx, zeta_3rr_scratch, 7);
        [enc setBytes:&gp length:sizeof(gp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rows, (rank + 1) / 2, 3)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    // 3. 3-role loop gate up
    {
        const MetalMemRange reads[5] = {
            MetalMemRange::make(h0, rc4),
            MetalMemRange::make(h1, rc4),
            MetalMemRange::make(h2, rc4),
            MetalMemRange::make(msg_3rc_scratch, msg3),
            MetalMemRange::make(zeta_3rr_scratch, z3),
        };
        const MetalMemRange writes[1] = {MetalMemRange::make(gated_3rc_scratch, msg3)};
        auto se = ctx->acquire_encoder_concurrent(reads, 5, writes, 1);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_up];
        bind_buf(enc, ctx, h0, 0);
        bind_buf(enc, ctx, h1, 1);
        bind_buf(enc, ctx, h2, 2);
        bind_buf(enc, ctx, msg_3rc_scratch, 3);
        bind_buf(enc, ctx, zeta_3rr_scratch, 4);
        bind_buf(enc, ctx, forget0, 5);
        bind_buf(enc, ctx, forget1, 6);
        bind_buf(enc, ctx, forget2, 7);
        bind_buf(enc, ctx, gain0, 8);
        bind_buf(enc, ctx, gain1, 9);
        bind_buf(enc, ctx, gain2, 10);
        bind_buf(enc, ctx, gated_3rc_scratch, 11);
        [enc setBytes:&gp length:sizeof(gp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3) / 4, (C + 15) / 16, 3)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // 4. 3-role RMSNorm -> out0, out1, out2
    {
        const MetalMemRange reads[1] = {MetalMemRange::make(gated_3rc_scratch, msg3)};
        const MetalMemRange writes[3] = {
            MetalMemRange::make(out0_bf16, rc2),
            MetalMemRange::make(out1_bf16, rc2),
            MetalMemRange::make(out2_bf16, rc2),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 1, writes, 3);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        [enc setComputePipelineState:pso_rn];
        bind_buf(enc, ctx, gated_3rc_scratch, 0);
        bind_buf(enc, ctx, norm_w0, 1);
        bind_buf(enc, ctx, norm_w1, 2);
        bind_buf(enc, ctx, norm_w2, 3);
        bind_buf(enc, ctx, out0_bf16, 4);
        bind_buf(enc, ctx, out1_bf16, 5);
        bind_buf(enc, ctx, out2_bf16, 6);
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 3, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

struct MtlMoeCombineSconvArgs {
    int num_streams;
    int top_k;
    int C;
    int pad;
    int row_offs[8];
    int counts[8];
    int has_save[8];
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
    DeviceStreamHandle stream) {
    if (num_streams <= 0 || num_streams > kMaxMultiStreams || top_k <= 0 || C <= 0) return;
    int total_rows = 0;
    for (int s = 0; s < num_streams; ++s) {
        total_rows = std::max(total_rows, a.row_offs[s] + a.counts[s]);
        if (a.counts[s] > 16) return;
    }
    if (total_rows <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("moe_combine_sconv_kernel");
    if (!pso) return;

    const size_t rk = static_cast<size_t>(total_rows) * static_cast<size_t>(top_k);
    const size_t st4 = static_cast<size_t>(3) * static_cast<size_t>(C) * 4;
    MetalMemRange reads[12];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(scratch_w2, rk * static_cast<size_t>(C) * 2);
    reads[nr++] = MetalMemRange::make(pick, rk * 4);
    reads[nr++] = MetalMemRange::make(wts, rk * 4);
    reads[nr++] = MetalMemRange::make(resid, static_cast<size_t>(total_rows) * static_cast<size_t>(C) * 4);
    for (int s = 0; s < num_streams; ++s) {
        reads[nr++] = MetalMemRange::make(a.state[s], st4);
    }

    MetalMemRange writes[13];
    int nw = 0;
    writes[nw++] = MetalMemRange::make(out, static_cast<size_t>(total_rows) * static_cast<size_t>(C) * 2);
    for (int s = 0; s < num_streams; ++s) {
        writes[nw++] = MetalMemRange::make(a.state[s], st4);
    }
    for (int s = 0; s < num_streams && s < 4; ++s) {
        if (a.save[s] && a.counts[s] > 0) {
            writes[nw++] = MetalMemRange::make(a.save[s], static_cast<size_t>(a.counts[s]) * static_cast<size_t>(C) * 2);
        }
    }

    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;

    MtlMoeCombineSconvArgs p{};
    p.num_streams = num_streams;
    p.top_k = top_k;
    p.C = C;
    for (int s = 0; s < num_streams; ++s) {
        p.row_offs[s] = a.row_offs[s];
        p.counts[s] = a.counts[s];
        p.has_save[s] = (s < 4 && a.save[s] != nullptr) ? 1 : 0;
    }

    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, scratch_w2, 0);
    bind_buf(enc, ctx, pick, 1);
    bind_buf(enc, ctx, wts, 2);
    bind_buf(enc, ctx, w, 3);
    bind_buf(enc, ctx, resid, 4);
    bind_buf(enc, ctx, out, 5);
    for (int s = 0; s < 8; ++s) {
        bind_buf(enc, ctx, (s < num_streams) ? a.state[s] : nullptr, 6 + s);
    }
    for (int s = 0; s < 4; ++s) {
        bind_buf(enc, ctx, (s < num_streams) ? a.save[s] : nullptr, 14 + s);
    }
    [enc setBytes:&p length:sizeof(p) atIndex:18];
    [enc dispatchThreadgroups:MTLSizeMake((C + 63) / 64, num_streams, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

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
    DeviceStreamHandle stream) {
    if (rows <= 0 || top_k <= 0 || C <= 0) return;
    MoeCombineSconvMultiArgs a{};
    a.row_offs[0] = 0;
    a.counts[0] = rows;
    a.state[0] = state;
    a.save[0] = save;
    launch_moe_combine_sconv_multi(scratch_w2, pick, wts, w, resid, out, a, 1, top_k, C, stream);
}

struct MtlRouterTopkArgs {
    int rows;
    int E;
    int C;
    int K;
    int has_bias;
    float route_scale;
};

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
    DeviceStreamHandle stream) {
    if (rows <= 0 || E <= 0 || C <= 0 || K <= 0) return;
    // Only use 1-TG router_topk_bf16_kernel when caller provides no scratch; for E=64, C=2304 (295 KiB W),
    // multi-TG rowdot_bf16 (16..64 TGs across 20 cores) + zero-barrier moe_topk is 2.3x-3.1x faster!
    if (scores_scratch == nullptr && E <= 128 && K <= 32) {
        auto* ctx = get_ctx(stream);
        id<MTLComputePipelineState> pso = ctx->pipeline("router_topk_bf16_kernel");
        if (!pso) return;
        const MetalMemRange reads[2] = {
            MetalMemRange::make(x, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
            MetalMemRange::make(bias, static_cast<size_t>(E) * 4),
        };
        const MetalMemRange writes[2] = {
            MetalMemRange::make(pick, static_cast<size_t>(rows) * static_cast<size_t>(K) * 4),
            MetalMemRange::make(wts, static_cast<size_t>(rows) * static_cast<size_t>(K) * 4),
        };
        auto se = ctx->acquire_encoder_concurrent(reads, 2, writes, 2);
        id<MTLComputeCommandEncoder> enc = se.enc;
        if (!enc) return;
        MtlRouterTopkArgs p{rows, E, C, K, bias ? 1 : 0, route_scale};
        [enc setComputePipelineState:pso];
        bind_buf(enc, ctx, x, 0);
        bind_buf(enc, ctx, W, 1);
        bind_buf(enc, ctx, bias, 2);
        bind_buf(enc, ctx, pick, 3);
        bind_buf(enc, ctx, wts, 4);
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    launch_rowdot_bf16(x, W, nullptr, scores_scratch, rows, E, C, 1, stream);
    launch_moe_topk(scores_scratch, bias, pick, wts, rows, E, K, route_scale, stream);
}

struct MtlFusedQ6Args {
    int rows;
    int K;
    int num_projs;
    int total_N;
    int off[6];
    int x_idx[6];
};

void launch_gemv_q6_fused_inproj_3x(
    const bf16_t* x_q,
    const bf16_t* x_k,
    const bf16_t* x_v,
    const FusedQ6Proj* projs,
    const int* x_idx,
    int num_projs,
    int rows,
    int K,
    DeviceStreamHandle stream) {
    if (!x_q || !projs || num_projs <= 0 || rows <= 0 || K <= 0) return;
    if (!x_k) x_k = x_q;
    if (!x_v) x_v = x_q;
    const bool single_x = (x_k == x_q && x_v == x_q);
    if (single_x && dispatch_q6_repacked_gemv(x_q, projs, num_projs, rows, K, stream)) return;
    if (num_projs == 1 || num_projs > 5 || rows > 12 || ((K & 31) != 0)) {
        for (int p = 0; p < num_projs; ++p) {
            if (projs[p].N > 0) {
                const int xi = x_idx ? x_idx[p] : 0;
                const bf16_t* xp = (xi == 0) ? x_q : ((xi == 1) ? x_k : x_v);
                launch_gemv_batch_q6_g32(xp, projs[p].lo4, projs[p].hi2, projs[p].scales,
                                         projs[p].out_bf16, nullptr, rows, projs[p].N, K, stream);
            }
        }
        return;
    }

    MtlFusedQ6Args args{};
    args.rows = rows;
    args.K = K;
    args.num_projs = num_projs;
    args.off[0] = 0;
    for (int i = 0; i < num_projs; ++i) {
        args.off[i + 1] = args.off[i] + projs[i].N;
        args.x_idx[i] = x_idx ? x_idx[i] : 0;
    }
    args.total_N = args.off[num_projs];
    if (args.total_N <= 0) return;

    auto* ctx = get_ctx(stream);
    const char* kname = nullptr;
    MTLSize grid{};
    MTLSize tg{};
    if (rows == 1) {
        kname = "gemv_q6_g32_fused5_w32_kernel";
        grid = MTLSizeMake((args.total_N + 1) / 2, 1, 1);
        tg = MTLSizeMake(64, 1, 1);
    } else if (rows == 2) {
        kname = "gemv_q6_g32_fused5_r2_w32_kernel";
        grid = MTLSizeMake((args.total_N + 1) / 2, 1, 1);
        tg = MTLSizeMake(64, 1, 1);
    } else if (rows == 3) {
        kname = "gemv_q6_g32_fused5_r3_kernel";
        grid = MTLSizeMake((args.total_N + 7) / 8, 1, 1);
        tg = MTLSizeMake(128, 1, 1);
    } else if (rows == 5) {
        kname = "gemv_q6_g32_fused5_r5_kernel";
        grid = MTLSizeMake((args.total_N + 15) / 16, 1, 1);
        tg = MTLSizeMake(128, 1, 1);
    } else {
        // W=16 r4 with grid.y = ceil(rows/4): +6.2% on in_proj vs W=8, zero register spill!
        kname = "gemv_q6_g32_fused5_r4_kernel";
        grid = MTLSizeMake((args.total_N + 7) / 8, (rows + 3) / 4, 1);
        tg = MTLSizeMake(128, 1, 1);
    }
    id<MTLComputePipelineState> pso = ctx->pipeline(kname);
    if (!pso) return;

    const size_t x_bytes = static_cast<size_t>(rows) * static_cast<size_t>(K) * 2;
    MetalMemRange reads[3];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(x_q, x_bytes);
    if (x_k != x_q) reads[nr++] = MetalMemRange::make(x_k, x_bytes);
    if (x_v != x_q && x_v != x_k) reads[nr++] = MetalMemRange::make(x_v, x_bytes);
    MetalMemRange writes[5];
    for (int i = 0; i < num_projs; ++i) {
        writes[i] = MetalMemRange::make(projs[i].out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(projs[i].N) * 2);
    }
    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, num_projs);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;

    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, x_q, 0);
    for (int i = 0; i < 5; ++i) {
        const bool ok = (i < num_projs);
        bind_buf(enc, ctx, ok ? projs[i].lo4 : nullptr, 1 + i * 4 + 0);
        bind_buf(enc, ctx, ok ? projs[i].hi2 : nullptr, 1 + i * 4 + 1);
        bind_buf(enc, ctx, ok ? projs[i].scales : nullptr, 1 + i * 4 + 2);
        bind_buf(enc, ctx, ok ? projs[i].out_bf16 : nullptr, 1 + i * 4 + 3);
    }
    [enc setBytes:&args length:sizeof(args) atIndex:21];
    bind_buf(enc, ctx, x_k, 22);
    bind_buf(enc, ctx, x_v, 23);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void launch_gemv_q6_fused_inproj(
    const bf16_t* x,
    const FusedQ6Proj* projs,
    int num_projs,
    int rows,
    int K,
    DeviceStreamHandle stream) {
    static constexpr int kZeroIdx[5] = {0, 0, 0, 0, 0};
    launch_gemv_q6_fused_inproj_3x(x, x, x, projs, kZeroIdx, num_projs, rows, K, stream);
}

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
    DeviceStreamHandle stream) {
    dispatch_sconv_batch_impl(x, state, w, dyn_taps, base, resid, out, save, rows, heads, C, mode, stream);
}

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
    uint8_t* host_kv_slab,
    int32_t vram_blocks,
    int kv_is_k4v4) {
    if (kv_heads <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_kv_write_decode1_kernel");
    if (!pso) return;

    const size_t kv_elem_bytes = static_cast<size_t>(kv_heads) * 128 * 2;
    const size_t state_bytes = static_cast<size_t>(kv_heads) * 128 * 3 * sizeof(float);
    const size_t dyn_bytes = static_cast<size_t>(kv_heads) * 4 * sizeof(float);
    const size_t tok_bytes = is_global
        ? (static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208)))
        : swa_tok_bytes_for(kv_heads, kv_is_k4v4);
    const size_t slab_bytes = is_global
        ? ((vram_blocks > 0) ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes) : 1)
        : (static_cast<size_t>(window) * tok_bytes);
    const void* slab_range_ptr = (is_global || !kv_slab)
        ? static_cast<const void*>(kv_slab)
        : static_cast<const void*>(kv_slab + static_cast<size_t>(visit_idx) * slab_bytes);

    MetalMemRange reads[8];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(k_raw, kv_elem_bytes);
    reads[nr++] = MetalMemRange::make(v_raw, kv_elem_bytes);
    reads[nr++] = MetalMemRange::make(k_state, state_bytes);
    reads[nr++] = MetalMemRange::make(v_state, state_bytes);
    if (k_dyn) reads[nr++] = MetalMemRange::make(k_dyn, dyn_bytes);
    if (v_dyn) reads[nr++] = MetalMemRange::make(v_dyn, dyn_bytes);
    if (block_table) reads[nr++] = MetalMemRange::make(block_table, 4);
    if (d_meta) reads[nr++] = MetalMemRange::make(d_meta, sizeof(DecodeStepMeta));

    MetalMemRange writes[4];
    int nw = 0;
    writes[nw++] = MetalMemRange::make(k_state, state_bytes);
    writes[nw++] = MetalMemRange::make(v_state, state_bytes);
    writes[nw++] = MetalMemRange::make(slab_range_ptr, slab_bytes);
    if (host_kv_slab) writes[nw++] = MetalMemRange::make(host_kv_slab, 1);

    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;

    struct MtlSconvKvWriteArgs {
        int pos0;
        int has_meta;
        int is_global;
        int visit_idx;
        int num_global_visits;
        int window;
        int kv_heads;
        int k4v4;
        int has_host;
        int vram_blocks;
        int has_dyn;
        float qk_clip;
        float eps;
    } p{pos0, d_meta ? 1 : 0, is_global, visit_idx, num_global_visits, window, kv_heads,
        kv_is_k4v4, host_kv_slab ? 1 : 0, vram_blocks, (k_dyn && v_dyn) ? 1 : 0, qk_clip, eps};

    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_raw, 0);
    bind_buf(enc, ctx, v_raw, 1);
    bind_buf(enc, ctx, k_state, 2);
    bind_buf(enc, ctx, v_state, 3);
    bind_buf(enc, ctx, k_w, 4);
    bind_buf(enc, ctx, v_w, 5);
    bind_buf(enc, ctx, k_dyn, 6);
    bind_buf(enc, ctx, v_dyn, 7);
    bind_buf(enc, ctx, kv_slab, 8);
    bind_buf(enc, ctx, host_kv_slab, 9);
    bind_buf(enc, ctx, block_table, 10);
    bind_buf(enc, ctx, d_meta, 11);
    [enc setBytes:&p length:sizeof(p) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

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
    uint8_t* host_kv_slab,
    int32_t vram_blocks,
    int kv_is_k4v4) {
    if (num_streams <= 0 || kv_heads <= 0) return;
    const int KV = kv_heads * 128;

    auto run_fallback = [&]() {
        for (int s = 0; s < num_streams; ++s) {
            uint8_t* slab = is_global ? global_kv_slab : a.swa_ring[s];
            launch_sconv_kv_write_decode1(
                a.k_raw[s], a.v_raw[s], a.k_state[s], a.v_state[s], k_w, v_w,
                a.k_dyn[s], a.v_dyn[s], slab, is_global ? a.block_table[s] : nullptr,
                a.meta[s], a.pos0[s], is_global, visit_idx, num_global_visits, window,
                kv_heads, qk_clip, eps, stream, is_global ? host_kv_slab : nullptr,
                is_global ? vram_blocks : 0, kv_is_k4v4);
        }
    };

    if (num_streams > 8 || (is_global && !global_kv_slab)) {
        run_fallback();
        return;
    }

    const bf16_t* k_base = a.k_raw[0];
    const bf16_t* v_base = a.v_raw[0];
    const float* kd_base = a.k_dyn[0];
    const float* vd_base = a.v_dyn[0];
    bool layout_ok = (k_base != nullptr && v_base != nullptr &&
                      ((kd_base != nullptr) == (vd_base != nullptr)));
    int total_rows = 0;

    struct MtlSconvKvWriteMultiArgs {
        int num_streams;
        int is_global;
        int visit_idx;
        int num_global_visits;
        int window;
        int kv_heads;
        int k4v4;
        int has_host;
        int vram_blocks;
        int has_dyn;
        float qk_clip;
        float eps;
        int pos0[8];
        int row_offs[8];
    } mp{};
    mp.num_streams = num_streams;
    mp.is_global = is_global;
    mp.visit_idx = visit_idx;
    mp.num_global_visits = num_global_visits;
    mp.window = window;
    mp.kv_heads = kv_heads;
    mp.k4v4 = kv_is_k4v4;
    mp.has_host = (is_global && host_kv_slab) ? 1 : 0;
    mp.vram_blocks = is_global ? vram_blocks : 0;
    mp.has_dyn = (kd_base && vd_base) ? 1 : 0;
    mp.qk_clip = qk_clip;
    mp.eps = eps;

    for (int s = 0; s < num_streams && layout_ok; ++s) {
        if (!a.k_raw[s] || !a.v_raw[s] || !a.k_state[s] || a.v_state[s] != a.k_state[s] + 3 * KV) {
            layout_ok = false; break;
        }
        if (a.meta[s] != nullptr) { layout_ok = false; break; }
        if (is_global ? (a.block_table[s] == nullptr) : (a.swa_ring[s] == nullptr)) {
            layout_ok = false; break;
        }
        const ptrdiff_t dk = a.k_raw[s] - k_base;
        const ptrdiff_t dv = a.v_raw[s] - v_base;
        if (dk < 0 || (dk % KV) != 0 || dv != dk) { layout_ok = false; break; }
        const int roff = static_cast<int>(dk / KV);
        if ((a.k_dyn[s] != nullptr) != (kd_base != nullptr) ||
            (a.v_dyn[s] != nullptr) != (vd_base != nullptr)) {
            layout_ok = false; break;
        }
        if (kd_base) {
            const ptrdiff_t dyn_off = static_cast<ptrdiff_t>(roff) * kv_heads * 4;
            if (a.k_dyn[s] != kd_base + dyn_off || a.v_dyn[s] != vd_base + dyn_off) {
                layout_ok = false; break;
            }
        }
        mp.pos0[s] = a.pos0[s];
        mp.row_offs[s] = roff;
        total_rows = std::max(total_rows, roff + 1);
    }

    if (!layout_ok) {
        run_fallback();
        return;
    }

    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("sconv_kv_write_multi_decode1_kernel");
    if (!pso) {
        run_fallback();
        return;
    }

    const size_t kv_rows_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(KV) * 2;
    const size_t dyn_rows_bytes = static_cast<size_t>(total_rows) * static_cast<size_t>(kv_heads) * 4 * sizeof(float);
    const size_t kv_state_bytes = static_cast<size_t>(KV) * 6 * sizeof(float);
    const size_t tok_bytes = is_global
        ? (static_cast<size_t>(kv_heads) * ((kv_is_k4v4 & 2) ? 104 : ((kv_is_k4v4 & 1) ? 144 : 208)))
        : swa_tok_bytes_for(kv_heads, kv_is_k4v4);
    const size_t slab_bytes = is_global
        ? ((vram_blocks > 0) ? (static_cast<size_t>(vram_blocks) * static_cast<size_t>(std::max(1, num_global_visits)) * 16 * tok_bytes) : 1)
        : (static_cast<size_t>(window) * tok_bytes);

    MetalMemRange reads[24];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(k_base, kv_rows_bytes);
    reads[nr++] = MetalMemRange::make(v_base, kv_rows_bytes);
    if (kd_base) reads[nr++] = MetalMemRange::make(kd_base, dyn_rows_bytes);
    if (vd_base) reads[nr++] = MetalMemRange::make(vd_base, dyn_rows_bytes);
    for (int s = 0; s < num_streams; ++s) {
        reads[nr++] = MetalMemRange::make(a.k_state[s], kv_state_bytes);
        if (is_global) reads[nr++] = MetalMemRange::make(a.block_table[s], 4);
    }

    MetalMemRange writes[18];
    int nw = 0;
    for (int s = 0; s < num_streams; ++s) {
        writes[nw++] = MetalMemRange::make(a.k_state[s], kv_state_bytes);
        if (!is_global) {
            writes[nw++] = MetalMemRange::make(a.swa_ring[s] + static_cast<size_t>(visit_idx) * slab_bytes, slab_bytes);
        }
    }
    if (is_global) {
        writes[nw++] = MetalMemRange::make(global_kv_slab, slab_bytes);
        if (host_kv_slab) writes[nw++] = MetalMemRange::make(host_kv_slab, 1);
    }

    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, nw);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;

    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, k_base, 0);
    bind_buf(enc, ctx, v_base, 1);
    bind_buf(enc, ctx, k_w, 2);
    bind_buf(enc, ctx, v_w, 3);
    bind_buf(enc, ctx, kd_base, 4);
    bind_buf(enc, ctx, vd_base, 5);
    bind_buf(enc, ctx, is_global ? global_kv_slab : nullptr, 6);
    bind_buf(enc, ctx, is_global ? host_kv_slab : nullptr, 7);
    for (int s = 0; s < 8; ++s) {
        bind_buf(enc, ctx, (s < num_streams) ? a.k_state[s] : nullptr, 8 + s);
    }
    for (int s = 0; s < 8; ++s) {
        const void* tgt = (s < num_streams)
            ? (is_global ? static_cast<const void*>(a.block_table[s]) : static_cast<const void*>(a.swa_ring[s]))
            : nullptr;
        bind_buf(enc, ctx, tgt, 16 + s);
    }
    [enc setBytes:&mp length:sizeof(mp) atIndex:24];
    [enc dispatchThreadgroups:MTLSizeMake(kv_heads, num_streams, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void launch_embed_gather_bf16(
    const bf16_t* embed_table,
    const int32_t* d_token_ids,
    int32_t single_token_id,
    bf16_t* out_bf16,
    int rows,
    int C,
    int vocab_size,
    DeviceStreamHandle stream) {
    if (!embed_table || !out_bf16 || rows <= 0 || C <= 0 || vocab_size <= 0) return;
    auto* ctx = get_ctx(stream);
    id<MTLComputePipelineState> pso = ctx->pipeline("embed_gather_bf16_kernel");
    if (!pso) return;
    MetalMemRange reads[2];
    int nr = 0;
    reads[nr++] = MetalMemRange::make(embed_table, static_cast<size_t>(vocab_size) * static_cast<size_t>(C) * 2);
    if (d_token_ids) reads[nr++] = MetalMemRange::make(d_token_ids, static_cast<size_t>(rows) * sizeof(int32_t));
    const MetalMemRange writes[1] = {
        MetalMemRange::make(out_bf16, static_cast<size_t>(rows) * static_cast<size_t>(C) * 2),
    };
    auto se = ctx->acquire_encoder_concurrent(reads, nr, writes, 1);
    id<MTLComputeCommandEncoder> enc = se.enc;
    if (!enc) return;
    struct MtlEmbedGatherArgs {
        int rows;
        int C;
        int vocab_size;
        int has_dev_ids;
        int single_id;
    } p{rows, C, vocab_size, d_token_ids ? 1 : 0, single_token_id};
    [enc setComputePipelineState:pso];
    bind_buf(enc, ctx, embed_table, 0);
    bind_buf(enc, ctx, d_token_ids, 1);
    bind_buf(enc, ctx, out_bf16, 2);
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    const int work_x = ((C & 3) == 0) ? (C >> 2) : C;
    const NSUInteger tg_x = (work_x >= 256) ? 256 : 64;
    [enc dispatchThreadgroups:MTLSizeMake((work_x + static_cast<int>(tg_x) - 1) / static_cast<int>(tg_x), rows, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_x, 1, 1)];
}

}  // namespace ops
}  // namespace ink4060
