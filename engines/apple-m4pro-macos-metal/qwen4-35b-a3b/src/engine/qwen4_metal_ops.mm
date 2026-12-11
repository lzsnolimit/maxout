#import "engine/qwen4_ops.hpp"
#import "cache/metal_backend.hpp"
#include "core/qwen4_hlo_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace qwen4 {

namespace {

inline MetalStreamContext* ctx() {
    return MetalRegistry::instance().default_stream();
}

inline MetalSlabRef res(const void* ptr) {
    auto& reg = MetalRegistry::instance();
    return reg.resolve_or_dummy(ptr, reg.default_stream()->dummy_buffer());
}

inline void set_buf(id<MTLComputeCommandEncoder> enc, const void* ptr, NSUInteger idx) {
    MetalSlabRef r = res(ptr);
    [enc setBuffer:r.buffer offset:r.offset atIndex:idx];
}

struct EmbedGatherArgs {
    int M, hidden_size, tile_count, bits, group_size, packed_k_u32, groups_per_row, vocab_size, id_offset;
};
struct ArgmaxArgs {
    int M, vocab_size, num_parts;
};
struct ChunkLinearArgs {
    int M, N, K, bits, group_size, packed_k_u32, groups_per_row, num_chunks;
    int chunk_ids[64];
};
struct ArgmaxChunksArgs {
    int M, vocab_size, num_parts, out_offset, num_chunks;
    int chunk_ids[64];
};
struct Split4Args {
    int M, n0, n1, n2, n3, total_n;
};
struct LinearArgs {
    int M, N, K, bits, group_size, packed_k_u32, groups_per_row, out_f32;
};
struct RouterArgs {
    int M, num_experts, top_k, norm_topk;
};
struct MoeGateUpArgs {
    int M, top_k, inter_size, hidden_size, bits, group_size, packed_k_u32, groups_per_row;
};
struct MoeDownArgs {
    int M, top_k, hidden_size, inter_size, bits, group_size, packed_k_u32, groups_per_row;
};
struct MoeSortArgs {
    int M, top_k, num_experts, tile_m;
};
struct MoeGroupedArgs {
    int M, top_k, N, K, bits, group_size, packed_k_u32, groups_per_row, max_tiles;
};
struct MoeReduceArgs {
    int M, top_k, hidden_size;
};
struct FusedSwigluArgs {
    int M, inter_size;
};
struct HcWriteNormArgs {
    int M, hc_count, hidden_size, has_write;
    float eps;
};
struct HcActArgs {
    int M, hc_lowrank, hc_count, has_inject;
};
struct HcMixArgs {
    int M, hc_count, hidden_size;
};
struct PleGateArgs {
    int M, hc_count, hidden_size;
    float eps;
};
struct PleConvArgs {
    int T, C, K, dilation, state_len;
};
struct RmsNormArgs {
    int M, D;
    float eps;
};
struct GdnConvArgs {
    int T, C, K, in_stride;
};
struct GdnPrepArgs {
    int M, Hk, Dk, Hv, Dv, C, ab_stride;
};
struct GdnRecurArgs {
    int T, Hk, Dk, Hv, Dv, C;
};
struct GdnWyArgs {
    int T, Hk, Dk, Hv, Dv, C, num_chunks, pad;
};
struct GdnGatedNormArgs {
    int M, Hv, Dv, use_sigmoid;
    float eps;
    int z_stride;
};
struct QsaPrepArgs {
    int T, pos_offset, n_q_heads, n_kv_heads, head_dim, rotary_dim, idx_q_heads, idx_head_dim;
    float rope_theta, eps;
    int q_stride, k_stride, v_stride, idx_stride;
    int rope_pos_offset;
};
struct QsaPrepPagedArgs {
    int T, pos_offset, n_q_heads, n_kv_heads, head_dim, rotary_dim, idx_q_heads, idx_head_dim;
    float rope_theta, eps;
    int q_stride, k_stride, v_stride, idx_stride;
};
struct PoolIndexArgs {
    int start_block, num_blocks, compress_ratio, idx_head_dim;
    float rope_theta, eps;
};
struct IndexerScoreArgs {
    int T, pos_offset, max_blocks, idx_q_heads, idx_head_dim, compress_ratio, block_topk;
};
struct QsaDecodeArgs {
    int n_q_heads, n_kv_heads, head_dim, kv_len, num_splits, use_sparse, block_topk, compress_ratio;
    float scale;
    int skip_pos;
};
struct QsaPrefillArgs {
    int T, pos_offset, n_q_heads, n_kv_heads, head_dim, block_topk, compress_ratio, has_sparse;
    float scale;
};
struct PoolIndexPagedArgs {
    int start_block, num_blocks, total_chunk_raw, compress_ratio, idx_head_dim;
    float rope_theta, eps;
};
struct QsaPrepMultiArgs {
    int W, n_q_heads, n_kv_heads, head_dim, rotary_dim, idx_q_heads, idx_head_dim, bt_stride;
    float rope_theta, eps;
    int pos[8];
};
struct IndexerMultiArgs {
    int W, bt_stride, score_stride, idx_q_heads, idx_head_dim, compress_ratio, block_topk, max_blocks;
    int complete_blocks[16];
    int use_sparse[16];
};
struct QsaDecodeMultiArgs {
    int W, n_q_heads, n_kv_heads, head_dim, num_splits, block_topk, compress_ratio, bt_stride;
    float scale;
    int kv_len[16];
    int use_sparse[16];
};
struct GdnMultiArgs {
    int W, Hk, Dk, Hv, Dv, C, K;
};
struct PleConvMultiArgs {
    int W, C, K, dilation, state_len;
};
struct PleConvTreeArgs {
    int T, C, K, dilation, state_len;
    int parent[8];
};
struct PleConvMultiKArgs {
    int W, T_per, C, K, dilation, state_len;
};
struct GdnTreeArgs {
    int T, Hk, Dk, Hv, Dv, C, K;
    int parent[8];
};
struct GdnMultiKArgs {
    int W, T_per, Hk, Dk, Hv, Dv, C, K;
};
struct QsaPrepTreeArgs {
    int T, pos0, n_q_heads, n_kv_heads, head_dim, rotary_dim, idx_q_heads, idx_head_dim;
    float rope_theta, eps;
    int depth[8];
};
struct QsaTreePoolNewBlkArgs {
    int T, pos0, compress_ratio, idx_head_dim;
    float rope_theta, eps;
    int depth[8];
    int tree_anc_slots[8][4];
};
struct QsaTreeIndexerArgs {
    int T, base_complete_blocks, score_stride, idx_q_heads, idx_head_dim, max_blocks;
    int complete_blocks[8];
    int use_sparse[8];
};
struct QsaDecodeTreeArgs {
    int T, pos0, n_q_heads, n_kv_heads, head_dim, num_splits, block_topk, compress_ratio;
    float scale;
    int kv_len[8];
    int use_sparse[8];
    int tree_anc_slots[8][4];
};
struct QsaCompactKvArgs {
    int pos0, n_kv_heads, head_dim, accepted;
    int path[8];
};

}  // namespace

void op_embed_gather(bf16_t* out, const int32_t* d_token_ids, const QuantLinear& emb,
                     int M, int tile_count, int id_offset) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_embed_gather_kernel");
    if (!pso) return;

    const size_t out_bytes = static_cast<size_t>(M) * tile_count * emb.K * sizeof(bf16_t);
    MetalMemRange r[1] = {MetalMemRange::make(d_token_ids + id_offset, static_cast<size_t>(M) * sizeof(int32_t))};
    MetalMemRange w[1] = {MetalMemRange::make(out, out_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
    if (!se) return;

    EmbedGatherArgs args{M, emb.K, tile_count, emb.bits, emb.group_size,
                         emb.packed_k_u32, emb.groups_per_row, emb.N, id_offset};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, d_token_ids, 1);
    set_buf(se.enc, emb.weight, 2);
    set_buf(se.enc, emb.scales, 3);
    set_buf(se.enc, emb.biases, 4);
    set_buf(se.enc, emb.bf16_weight, 5);
    [se.enc setBytes:&args length:sizeof(args) atIndex:6];
    const NSUInteger gx = static_cast<NSUInteger>((emb.K + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_linear(bf16_t* out_bf16, float* out_f32, const bf16_t* x, const QuantLinear& w,
               int M, bool write_f32) {
    if (M <= 0) return;
    auto* c = ctx();
    const size_t x_bytes = static_cast<size_t>(M) * w.K * sizeof(bf16_t);
    const size_t y_bytes = static_cast<size_t>(M) * w.N * (write_f32 ? sizeof(float) : sizeof(bf16_t));
    const void* y_ptr = write_f32 ? static_cast<const void*>(out_f32) : static_cast<const void*>(out_bf16);

    MetalMemRange r[1] = {MetalMemRange::make(x, x_bytes)};
    MetalMemRange wr[1] = {MetalMemRange::make(y_ptr, y_bytes)};
    LinearArgs args{M, w.N, w.K, w.bits, w.group_size, w.packed_k_u32, w.groups_per_row, write_f32 ? 1 : 0};

    if (M == 1) {
        const char* kname = (w.bits == 8) ? "qwen4_gemv_m1_q8_kernel" :
                            (w.bits == 4) ? "qwen4_gemv_m1_q4_kernel" :
                            (w.bits == 6) ? "qwen4_gemv_m1_q6_kernel" :
                                            "qwen4_gemv_m1_bf16_kernel";
        id<MTLComputePipelineState> pso = c->pipeline(kname);
        if (!pso) return;
        auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso];
        set_buf(se.enc, out_bf16, 0);
        set_buf(se.enc, out_f32, 1);
        set_buf(se.enc, x, 2);
        if (w.bits == 0) {
            set_buf(se.enc, w.bf16_weight, 3);
            [se.enc setBytes:&args length:sizeof(args) atIndex:4];
        } else {
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
        }
        const NSUInteger gx = (w.bits == 0)
            ? static_cast<NSUInteger>((w.N + 3) / 4)
            : static_cast<NSUInteger>((w.N + 7) / 8);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    const auto& hlo = HloConfig::get();
    const bool use_gemv = hlo.ref_mode ? (M <= 8) : (M <= 16);

    // S3.1: Peak-BW 2-Row/SG Unpack-Once Q8 & Q6 GEMV (M=2..3, N >= 1024, K >= 512)
    // At M=2..3 register footprint stays low (high occupancy, bit-exact speed win for 1-way MTP=1..2);
    // M=4..6 uses 1-row/sg gemv_multi (38 regs -> full occupancy on W=4/W=6 plain decode!).
    if (hlo.use_spec_gemv_2r && M >= 2 && M <= 3 &&
        (w.bits == 8 || w.bits == 6) &&
        w.N >= 1024 && w.K >= 512 && (w.K % 16 == 0)) {
        static const char* k2rQ8[7] = {
            nullptr, nullptr,
            "qwen4_gemv_2r_q8_m2_kernel", "qwen4_gemv_2r_q8_m3_kernel",
            "qwen4_gemv_2r_q8_m4_kernel", "qwen4_gemv_2r_q8_m5_kernel",
            "qwen4_gemv_2r_q8_m6_kernel",
        };
        static const char* k2rQ6[7] = {
            nullptr, nullptr,
            "qwen4_gemv_2r_q6_m2_kernel", "qwen4_gemv_2r_q6_m3_kernel",
            "qwen4_gemv_2r_q6_m4_kernel", "qwen4_gemv_2r_q6_m5_kernel",
            "qwen4_gemv_2r_q6_m6_kernel",
        };
        id<MTLComputePipelineState> pso = c->pipeline((w.bits == 8) ? k2rQ8[M] : k2rQ6[M]);
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 7) / 8);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().spec_gemv_2r_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // S3.2A: Batched Verify / Multi-Way (7 <= M <= 16, N >= 4096) BF16-MMA GEMM: BM=16 x BN=64 x BK=64!
    // Uses simdgroup_bfloat8x8 (8.00 TF = identical to FP16, ZERO FP16 drift!).
    if ((hlo.use_smallm_mma || hlo.use_spec_smallm_mma) && M >= 7 && M <= 16 && w.N >= 4096 &&
        (w.K % 64 == 0) && w.group_size >= 32 && (w.bits == 8 || w.bits == 6)) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_mma_16x64_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 63) / 64);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().smallm_mma_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // S3.2B: Medium-N Verify FP16-MMA GEMM: BM=16 x BN=32 x BK=64 (7.9 KiB SRAM -> 4 TGs/core!)
    // Targets M=7..16 on gdn_out_proj (2048 -> 64 TGs), qsa_o_proj (2048 -> 64 TGs),
    // moe_shared_gu (1024 -> 32 TGs), moe_shared_down (2048 -> 64 TGs).
    // Keeps narrow N < 1024 (hc_down_inj N=260) on 65-TG gemv_multi to avoid 9-TG wave underfill!
    if (hlo.use_spec_smallm_mma && M >= 7 && M <= 16 &&
        w.N >= 1024 && w.N < 4096 &&
        (w.K % 64 == 0) && w.group_size >= 32 && (w.bits == 8 || w.bits == 6)) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_mma_16x32_bf16_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().spec_smallm_mma_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    // HLO Track 1: Small-M (4 <= M <= 7) lean BF16-MMA GEMV where in-situ wins:
    //   - hc_mix_up (Q8 K=256, M in 4..7): -0.65 ms/step (2.16 -> 1.45 ms)
    //   - lm_head   (Q6 N>=8192, M in 5..7): -0.54 ms/step at W=6 (2.73 -> 2.10 ms)
    const bool use_smallm_mma_path =
        hlo.use_smallm_mma && M <= 7 && (w.K % 64 == 0) &&
        ((w.bits == 8 && w.K == 256 && M >= 4) || (w.bits == 6 && w.N >= 8192 && M >= 5));
    if (use_smallm_mma_path) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemv_smallm_mma32_bf16_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().smallm_mma_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }

    if (!use_gemv && w.bits == 8 && w.N <= 16) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_small_n_q8_kernel");
        if (!pso) return;
        auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso];
        set_buf(se.enc, out_bf16, 0);
        set_buf(se.enc, out_f32, 1);
        set_buf(se.enc, x, 2);
        set_buf(se.enc, w.weight, 3);
        set_buf(se.enc, w.scales, 4);
        set_buf(se.enc, w.biases, 5);
        [se.enc setBytes:&args length:sizeof(args) atIndex:6];
        const NSUInteger gx = static_cast<NSUInteger>((M + 3) / 4);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(w.N), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    // Pass 5 HLO Blueprint B: Direct-Register Repacked Narrow-N Q8_g64 (BM=32 x BN=64 x BK=64, 4.6 KiB SRAM)
    // Faster on hc.down_and_inject [260, 8192] at M >= 384 (-3.1 ms vs 64x32, -6.5 ms vs v2; bit-exact 0.000000).
    // Gated to M >= 384 to avoid T=256 wave under-occupancy (where 32x32 wins by 5.9 ms).
    if (!use_gemv && w.bits == 8 && w.repack_w && w.repack_sb && hlo.use_p5_repack_gemm &&
        M >= 384 && w.group_size == 64 && (w.K % 64 == 0)) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_mma_q8_rp_32x64_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.repack_w, 3);
            set_buf(se.enc, w.repack_sb, 4);
            [se.enc setBytes:&args length:sizeof(args) atIndex:5];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 63) / 64);
            const NSUInteger gy = static_cast<NSUInteger>((M + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().p5_repack_gemm_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    // HLO Track 4 / P4: Narrow-N Q8 Prefill MMA for N < 1024 (or N == 1024 with M < 512)
    // At N == 1024 && M >= 512 (moe_shared_gate_up), 64x64 v2 has 128..256 TGs & higher AI (6.85 vs 6.23 TF).
    if (!use_gemv && w.bits == 8 && hlo.use_gemm_q8_32x32 && (w.N < 1024 || (w.N == 1024 && M < 512)) && (w.K % 64 == 0)) {
        const bool use_64x32 = hlo.use_p4_gemm_64x32 && (M >= 384) && (w.group_size >= 32);
        id<MTLComputePipelineState> pso = c->pipeline(
            use_64x32 ? "qwen4_gemm_mma_q8_64x32_k64_kernel" : "qwen4_gemm_mma_q8_32x32_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.weight, 3);
            set_buf(se.enc, w.scales, 4);
            set_buf(se.enc, w.biases, 5);
            [se.enc setBytes:&args length:sizeof(args) atIndex:6];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 31) / 32);
            const NSUInteger gy = use_64x32
                ? static_cast<NSUInteger>((M + 63) / 64)
                : static_cast<NSUInteger>((M + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (use_64x32) HloCounters::get().p4_gemm_64x32_hits.fetch_add(1, std::memory_order_relaxed);
            else HloCounters::get().gemm_q8_32x32_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    // Pass 5 HLO: Metal 4.0 MPP BF16xBF16->FP32 GEMM (7.57 TF!) for BF16 moe_gate router (M >= 64)
    if (!use_gemv && w.bits == 0 && write_f32 && hlo.use_p5_repack_gemm && M >= 64 && w.N >= 64 && w.K >= 64) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_bf16_mpp_f32_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            int32_t dims[4] = {M, w.N, w.K, 0};
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_f32, 0);
            set_buf(se.enc, x, 1);
            set_buf(se.enc, w.bf16_weight, 2);
            [se.enc setBytes:dims length:sizeof(dims) atIndex:3];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 63) / 64);
            const NSUInteger gy = static_cast<NSUInteger>((M + 63) / 64);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().p5_repack_gemm_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    // HLO Pass 3F: Narrow-N BF16 Prefill MMA (BM=32 x BN=32 x BK=64) for moe_gate (N=256 K=2048 BF16)
    if (!use_gemv && w.bits == 0 && hlo.use_p3_bf16_32x32 && w.N <= 1024 && (w.K % 64 == 0)) {
        id<MTLComputePipelineState> pso = c->pipeline("qwen4_gemm_mma_bf16_32x32_k64_kernel");
        if (pso) {
            auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso];
            set_buf(se.enc, out_bf16, 0);
            set_buf(se.enc, out_f32, 1);
            set_buf(se.enc, x, 2);
            set_buf(se.enc, w.bf16_weight, 3);
            [se.enc setBytes:&args length:sizeof(args) atIndex:4];
            const NSUInteger gx = static_cast<NSUInteger>((w.N + 31) / 32);
            const NSUInteger gy = static_cast<NSUInteger>((M + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            HloCounters::get().p3_bf16_32x32_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    if (!use_gemv && w.bits == 8) {
        const bool use_q8_v3 = hlo.use_p5_q8_v3 && hlo.use_p3_gemm_q8_v2 && (w.group_size == 64) && (w.K % 64 == 0);
        const bool use_q8_v2 = hlo.use_p3_gemm_q8_v2 && (w.K % 32 == 0) && (w.group_size >= 32);
        id<MTLComputePipelineState> pso = c->pipeline(
            use_q8_v3 ? "qwen4_gemm_mma_q8_v3_kernel"
                      : (use_q8_v2 ? "qwen4_gemm_mma_q8_v2_kernel" : "qwen4_gemm_mma_q8_kernel"));
        if (!pso) return;
        if (use_q8_v3) HloCounters::get().p5_q8_v3_hits.fetch_add(1, std::memory_order_relaxed);
        else if (use_q8_v2) HloCounters::get().p3_gemm_q8_v2_hits.fetch_add(1, std::memory_order_relaxed);
        auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso];
        set_buf(se.enc, out_bf16, 0);
        set_buf(se.enc, out_f32, 1);
        set_buf(se.enc, x, 2);
        set_buf(se.enc, w.weight, 3);
        set_buf(se.enc, w.scales, 4);
        set_buf(se.enc, w.biases, 5);
        [se.enc setBytes:&args length:sizeof(args) atIndex:6];
        const NSUInteger gx = static_cast<NSUInteger>((w.N + 63) / 64);
        const NSUInteger gy = static_cast<NSUInteger>((M + 63) / 64);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    static const char* kMultiNames[17] = {
        nullptr, nullptr,
        "qwen4_gemv_multi_m2_kernel",  "qwen4_gemv_multi_m3_kernel",
        "qwen4_gemv_multi_m4_kernel",  "qwen4_gemv_multi_m5_kernel",
        "qwen4_gemv_multi_m6_kernel",  "qwen4_gemv_multi_m7_kernel",
        "qwen4_gemv_multi_m8_kernel",  "qwen4_gemv_multi_m9_kernel",
        "qwen4_gemv_multi_m10_kernel", "qwen4_gemv_multi_m11_kernel",
        "qwen4_gemv_multi_m12_kernel", "qwen4_gemv_multi_m13_kernel",
        "qwen4_gemv_multi_m14_kernel", "qwen4_gemv_multi_m15_kernel",
        "qwen4_gemv_multi_m16_kernel",
    };
    id<MTLComputePipelineState> pso = c->pipeline(
        use_gemv ? kMultiNames[M] : "qwen4_affine_gemm_mma_kernel");
    if (!pso) return;

    auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
    if (!se) return;

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out_bf16, 0);
    set_buf(se.enc, out_f32, 1);
    set_buf(se.enc, x, 2);
    set_buf(se.enc, w.weight, 3);
    set_buf(se.enc, w.scales, 4);
    set_buf(se.enc, w.biases, 5);
    set_buf(se.enc, w.bf16_weight, 6);
    [se.enc setBytes:&args length:sizeof(args) atIndex:7];

    if (use_gemv) {
        const NSUInteger gx = static_cast<NSUInteger>((w.N + 3) / 4);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const NSUInteger gx = static_cast<NSUInteger>((w.N + 63) / 64);
        const NSUInteger gy = static_cast<NSUInteger>((M + 63) / 64);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void op_linear_chunks_f32(float* out_f32, const bf16_t* x, const QuantLinear& w,
                          int M, const int32_t* chunk_ids, int num_chunks) {
    if (M <= 0 || M > 8 || num_chunks <= 0 || num_chunks > 64 || !chunk_ids) return;
    auto* c = ctx();
    static const char* kChunkMulti[9] = {
        nullptr, "qwen4_gemv_m1_chunks_kernel",
        "qwen4_gemv_multi_chunks_m2_kernel", "qwen4_gemv_multi_chunks_m3_kernel",
        "qwen4_gemv_multi_chunks_m4_kernel", "qwen4_gemv_multi_chunks_m5_kernel",
        "qwen4_gemv_multi_chunks_m6_kernel", "qwen4_gemv_multi_chunks_m7_kernel",
        "qwen4_gemv_multi_chunks_m8_kernel",
    };
    id<MTLComputePipelineState> pso = c->pipeline(kChunkMulti[M]);
    if (!pso) return;

    const int total_local = num_chunks * 4096;
    const size_t x_bytes = static_cast<size_t>(M) * w.K * sizeof(bf16_t);
    const size_t y_bytes = static_cast<size_t>(M) * total_local * sizeof(float);
    MetalMemRange r[1] = {MetalMemRange::make(x, x_bytes)};
    MetalMemRange wr[1] = {MetalMemRange::make(out_f32, y_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 1, wr, 1);
    if (!se) return;

    ChunkLinearArgs args{};
    args.M = M;
    args.N = w.N;
    args.K = w.K;
    args.bits = w.bits;
    args.group_size = w.group_size;
    args.packed_k_u32 = w.packed_k_u32;
    args.groups_per_row = w.groups_per_row;
    args.num_chunks = num_chunks;
    for (int i = 0; i < num_chunks; ++i) args.chunk_ids[i] = chunk_ids[i];

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out_f32, 0);
    set_buf(se.enc, x, 1);
    set_buf(se.enc, w.weight, 2);
    set_buf(se.enc, w.scales, 3);
    set_buf(se.enc, w.biases, 4);
    set_buf(se.enc, w.bf16_weight, 5);
    [se.enc setBytes:&args length:sizeof(args) atIndex:6];
    const NSUInteger gx = (M == 1)
        ? static_cast<NSUInteger>((total_local + 7) / 8)
        : static_cast<NSUInteger>((total_local + 3) / 4);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    HloCounters::get().spec_shortlist_hits.fetch_add(1, std::memory_order_relaxed);
}

void op_argmax(int32_t* d_out_ids, float* d_part_val, int32_t* d_part_idx,
               const float* d_logits, int M, int vocab_size) {
    op_argmax_indexed(d_out_ids, 0, d_part_val, d_part_idx, d_logits, M, vocab_size, nullptr, 0);
}

void op_argmax_indexed(int32_t* d_out_ids, int out_offset, float* d_part_val, int32_t* d_part_idx,
                       const float* d_logits, int M, int vocab_size,
                       const int32_t* chunk_ids, int num_chunks) {
    if (M <= 0) return;
    auto* c = ctx();

    constexpr int kParts = 64;
    ArgmaxArgs args{M, vocab_size, kParts};
    const size_t pv_bytes = static_cast<size_t>(M) * kParts * sizeof(float);
    const size_t pi_bytes = static_cast<size_t>(M) * kParts * sizeof(int32_t);
    {
        id<MTLComputePipelineState> pso1 = c->pipeline("qwen4_argmax_stage1_kernel");
        if (!pso1) return;
        MetalMemRange r[1] = {MetalMemRange::make(d_logits, static_cast<size_t>(M) * vocab_size * sizeof(float))};
        MetalMemRange w[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso1];
        set_buf(se.enc, d_part_val, 0);
        set_buf(se.enc, d_part_idx, 1);
        set_buf(se.enc, d_logits, 2);
        [se.enc setBytes:&args length:sizeof(args) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(kParts, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (out_offset == 0 && (!chunk_ids || num_chunks <= 0)) {
        id<MTLComputePipelineState> pso2 = c->pipeline("qwen4_argmax_stage2_kernel");
        if (!pso2) return;
        MetalMemRange r[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(d_out_ids, static_cast<size_t>(M) * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso2];
        set_buf(se.enc, d_out_ids, 0);
        set_buf(se.enc, d_part_val, 1);
        set_buf(se.enc, d_part_idx, 2);
        [se.enc setBytes:&args length:sizeof(args) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    } else {
        id<MTLComputePipelineState> pso2 = c->pipeline("qwen4_argmax_stage2_chunks_kernel");
        if (!pso2) return;
        MetalMemRange r[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(d_out_ids + out_offset, static_cast<size_t>(M) * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
        if (!se) return;
        ArgmaxChunksArgs cargs{};
        cargs.M = M;
        cargs.vocab_size = vocab_size;
        cargs.num_parts = kParts;
        cargs.out_offset = out_offset;
        cargs.num_chunks = (chunk_ids && num_chunks > 0) ? std::min(num_chunks, 64) : 0;
        for (int i = 0; i < cargs.num_chunks; ++i) cargs.chunk_ids[i] = chunk_ids[i];
        [se.enc setComputePipelineState:pso2];
        set_buf(se.enc, d_out_ids, 0);
        set_buf(se.enc, d_part_val, 1);
        set_buf(se.enc, d_part_idx, 2);
        [se.enc setBytes:&cargs length:sizeof(cargs) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

void op_top2_indexed(int32_t* d_out_ids, int out_offset, float* d_part_val, int32_t* d_part_idx,
                     const float* d_logits, int M, int vocab_size,
                     const int32_t* chunk_ids, int num_chunks) {
    if (M <= 0) return;
    auto* c = ctx();

    constexpr int kParts = 64;
    ArgmaxArgs args{M, vocab_size, kParts};
    const size_t pv_bytes = static_cast<size_t>(M) * kParts * 2ULL * sizeof(float);
    const size_t pi_bytes = static_cast<size_t>(M) * kParts * 2ULL * sizeof(int32_t);
    {
        id<MTLComputePipelineState> pso1 = c->pipeline("qwen4_top2_stage1_kernel");
        if (!pso1) return;
        MetalMemRange r[1] = {MetalMemRange::make(d_logits, static_cast<size_t>(M) * vocab_size * sizeof(float))};
        MetalMemRange w[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso1];
        set_buf(se.enc, d_part_val, 0);
        set_buf(se.enc, d_part_idx, 1);
        set_buf(se.enc, d_logits, 2);
        [se.enc setBytes:&args length:sizeof(args) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(kParts, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        id<MTLComputePipelineState> pso2 = c->pipeline("qwen4_top2_stage2_chunks_kernel");
        if (!pso2) return;
        MetalMemRange r[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(d_out_ids + out_offset, static_cast<size_t>(M) * 2ULL * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
        if (!se) return;
        ArgmaxChunksArgs cargs{};
        cargs.M = M;
        cargs.vocab_size = vocab_size;
        cargs.num_parts = kParts;
        cargs.out_offset = out_offset;
        cargs.num_chunks = (chunk_ids && num_chunks > 0) ? std::min(num_chunks, 64) : 0;
        for (int i = 0; i < cargs.num_chunks; ++i) cargs.chunk_ids[i] = chunk_ids[i];
        [se.enc setComputePipelineState:pso2];
        set_buf(se.enc, d_out_ids, 0);
        set_buf(se.enc, d_part_val, 1);
        set_buf(se.enc, d_part_idx, 2);
        [se.enc setBytes:&cargs length:sizeof(cargs) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

void op_top2_margin_indexed(int32_t* d_out_top1, int32_t* d_out_top2, float* d_out_margin,
                            int out_offset, float* d_part_val, int32_t* d_part_idx,
                            const float* d_logits, int M, int vocab_size,
                            const int32_t* chunk_ids, int num_chunks) {
    if (M <= 0) return;
    auto* c = ctx();

    constexpr int kParts = 64;
    ArgmaxArgs args{M, vocab_size, kParts};
    const size_t pv_bytes = static_cast<size_t>(M) * kParts * 2ULL * sizeof(float);
    const size_t pi_bytes = static_cast<size_t>(M) * kParts * 2ULL * sizeof(int32_t);
    {
        id<MTLComputePipelineState> pso1 = c->pipeline("qwen4_top2_stage1_kernel");
        if (!pso1) return;
        MetalMemRange r[1] = {MetalMemRange::make(d_logits, static_cast<size_t>(M) * vocab_size * sizeof(float))};
        MetalMemRange w[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso1];
        set_buf(se.enc, d_part_val, 0);
        set_buf(se.enc, d_part_idx, 1);
        set_buf(se.enc, d_logits, 2);
        [se.enc setBytes:&args length:sizeof(args) atIndex:3];
        [se.enc dispatchThreadgroups:MTLSizeMake(kParts, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    {
        id<MTLComputePipelineState> pso2 = c->pipeline("qwen4_top2_margin_stage2_chunks_kernel");
        if (!pso2) return;
        MetalMemRange r[2] = {MetalMemRange::make(d_part_val, pv_bytes), MetalMemRange::make(d_part_idx, pi_bytes)};
        MetalMemRange w[3] = {
            MetalMemRange::make(d_out_top1 + out_offset, static_cast<size_t>(M) * sizeof(int32_t)),
            MetalMemRange::make(d_out_top2 + out_offset, static_cast<size_t>(M) * sizeof(int32_t)),
            MetalMemRange::make(d_out_margin + out_offset, static_cast<size_t>(M) * sizeof(float)),
        };
        auto se = c->acquire_encoder_concurrent(r, 2, w, 3);
        if (!se) return;
        ArgmaxChunksArgs cargs{};
        cargs.M = M;
        cargs.vocab_size = vocab_size;
        cargs.num_parts = kParts;
        cargs.out_offset = out_offset;
        cargs.num_chunks = (chunk_ids && num_chunks > 0) ? std::min(num_chunks, 64) : 0;
        for (int i = 0; i < cargs.num_chunks; ++i) cargs.chunk_ids[i] = chunk_ids[i];
        [se.enc setComputePipelineState:pso2];
        set_buf(se.enc, d_out_top1, 0);
        set_buf(se.enc, d_out_top2, 1);
        set_buf(se.enc, d_out_margin, 2);
        set_buf(se.enc, d_part_val, 3);
        set_buf(se.enc, d_part_idx, 4);
        [se.enc setBytes:&cargs length:sizeof(cargs) atIndex:5];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

void op_split4_rows(bf16_t* o0, bf16_t* o1, bf16_t* o2, bf16_t* o3,
                    const bf16_t* src, int M, int n0, int n1, int n2, int n3) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_split4_rows_kernel");
    if (!pso) return;
    const int tot = n0 + n1 + n2 + n3;
    MetalMemRange r[1] = {MetalMemRange::make(src, static_cast<size_t>(M) * tot * sizeof(bf16_t))};
    MetalMemRange w[4] = {
        MetalMemRange::make(o0, static_cast<size_t>(M) * n0 * sizeof(bf16_t)),
        MetalMemRange::make(o1, static_cast<size_t>(M) * n1 * sizeof(bf16_t)),
        MetalMemRange::make(o2, static_cast<size_t>(M) * n2 * sizeof(bf16_t)),
        MetalMemRange::make(o3, static_cast<size_t>(M) * n3 * sizeof(bf16_t)),
    };
    auto se = c->acquire_encoder_concurrent(r, 1, w, 4);
    if (!se) return;
    Split4Args args{M, n0, n1, n2, n3, tot};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, o0, 0);
    set_buf(se.enc, o1, 1);
    set_buf(se.enc, o2, 2);
    set_buf(se.enc, o3, 3);
    set_buf(se.enc, src, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gx = static_cast<NSUInteger>((tot + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_hc_write_and_norm(bf16_t* hyper_io, bf16_t* normed_out,
                          const bf16_t* branch, const float* inj_w,
                          const float* norm_scale, int M, int hc_count, int hidden_size,
                          bool has_write, float eps) {
    if (M <= 0) return;
    auto* c = ctx();
    const bool use_vec4 = HloConfig::get().use_p5_elem_fusions && ((hidden_size & 3) == 0);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_vec4 ? "qwen4_hc_write_and_norm_vec4_kernel" : "qwen4_hc_write_and_norm_kernel");
    if (!pso) return;
    if (use_vec4) HloCounters::get().p5_elem_fusions_hits.fetch_add(1, std::memory_order_relaxed);

    const size_t h_bytes = static_cast<size_t>(M) * hc_count * hidden_size * sizeof(bf16_t);
    MetalMemRange r[3] = {
        MetalMemRange::make(hyper_io, h_bytes),
        has_write ? MetalMemRange::make(branch, static_cast<size_t>(M) * hidden_size * sizeof(bf16_t)) : MetalMemRange{},
        has_write ? MetalMemRange::make(inj_w, static_cast<size_t>(M) * hc_count * sizeof(float)) : MetalMemRange{},
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(normed_out, h_bytes),
        has_write ? MetalMemRange::make(hyper_io, h_bytes) : MetalMemRange{},
    };
    auto se = c->acquire_encoder_concurrent(r, has_write ? 3 : 1, w, has_write ? 2 : 1);
    if (!se) return;

    HcWriteNormArgs args{M, hc_count, hidden_size, has_write ? 1 : 0, eps};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hyper_io, 0);
    set_buf(se.enc, normed_out, 1);
    set_buf(se.enc, branch, 2);
    set_buf(se.enc, inj_w, 3);
    set_buf(se.enc, norm_scale, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_count), static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_hc_write_only(bf16_t* hyper_io, const bf16_t* branch, const float* inj_w,
                      int M, int hc_count, int hidden_size) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_hc_write_only_kernel");
    if (!pso) return;

    const size_t h_bytes = static_cast<size_t>(M) * hc_count * hidden_size * sizeof(bf16_t);
    MetalMemRange r[3] = {
        MetalMemRange::make(hyper_io, h_bytes),
        MetalMemRange::make(branch, static_cast<size_t>(M) * hidden_size * sizeof(bf16_t)),
        MetalMemRange::make(inj_w, static_cast<size_t>(M) * hc_count * sizeof(float)),
    };
    MetalMemRange w[1] = {MetalMemRange::make(hyper_io, h_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
    if (!se) return;

    HcWriteNormArgs args{M, hc_count, hidden_size, 1, 0.0f};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hyper_io, 0);
    set_buf(se.enc, branch, 1);
    set_buf(se.enc, inj_w, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    const NSUInteger gx = static_cast<NSUInteger>((hidden_size + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_hc_silu_inject(bf16_t* mix_io, float* inj_w_out, const bf16_t* raw_inj,
                       int M, int hc_lowrank, int hc_count, bool has_inject) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_hc_silu_inject_kernel");
    if (!pso) return;

    const size_t mix_bytes = static_cast<size_t>(M) * hc_lowrank * sizeof(bf16_t);
    MetalMemRange r[2] = {
        MetalMemRange::make(mix_io, mix_bytes),
        has_inject ? MetalMemRange::make(raw_inj, static_cast<size_t>(M) * hc_count * sizeof(bf16_t)) : MetalMemRange{},
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(mix_io, mix_bytes),
        has_inject ? MetalMemRange::make(inj_w_out, static_cast<size_t>(M) * hc_count * sizeof(float)) : MetalMemRange{},
    };
    auto se = c->acquire_encoder_concurrent(r, has_inject ? 2 : 1, w, has_inject ? 2 : 1);
    if (!se) return;

    HcActArgs args{M, hc_lowrank, hc_count, has_inject ? 1 : 0};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, mix_io, 0);
    set_buf(se.enc, inj_w_out, 1);
    set_buf(se.enc, raw_inj, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_hc_silu_inject_fused(bf16_t* mix_out, float* inj_w_out, const bf16_t* fused_in,
                             int M, int hc_lowrank, int hc_count) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_hc_silu_inject_fused_kernel");
    if (!pso) return;
    MetalMemRange r[1] = {MetalMemRange::make(fused_in, static_cast<size_t>(M) * (hc_lowrank + hc_count) * sizeof(bf16_t))};
    MetalMemRange w[2] = {
        MetalMemRange::make(mix_out, static_cast<size_t>(M) * hc_lowrank * sizeof(bf16_t)),
        MetalMemRange::make(inj_w_out, static_cast<size_t>(M) * hc_count * sizeof(float)),
    };
    auto se = c->acquire_encoder_concurrent(r, 1, w, 2);
    if (!se) return;
    HcActArgs args{M, hc_lowrank, hc_count, 1};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, mix_out, 0);
    set_buf(se.enc, inj_w_out, 1);
    set_buf(se.enc, fused_in, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_hc_mix_streams(bf16_t* mixed_out, const bf16_t* normed, const bf16_t* mix_up,
                       int M, int hc_count, int hidden_size) {
    if (M <= 0) return;
    auto* c = ctx();
    const bool use_vec4 = HloConfig::get().use_p5_elem_fusions && ((hidden_size & 3) == 0);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_vec4 ? "qwen4_hc_mix_streams_vec4_kernel" : "qwen4_hc_mix_streams_kernel");
    if (!pso) return;
    if (use_vec4) HloCounters::get().p5_elem_fusions_hits.fetch_add(1, std::memory_order_relaxed);

    const size_t h_bytes = static_cast<size_t>(M) * hc_count * hidden_size * sizeof(bf16_t);
    MetalMemRange r[2] = {MetalMemRange::make(normed, h_bytes), MetalMemRange::make(mix_up, h_bytes)};
    MetalMemRange w[1] = {MetalMemRange::make(mixed_out, static_cast<size_t>(M) * hidden_size * sizeof(bf16_t))};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
    if (!se) return;

    HcMixArgs args{M, hc_count, hidden_size};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, mixed_out, 0);
    set_buf(se.enc, normed, 1);
    set_buf(se.enc, mix_up, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    const int width = use_vec4 ? (hidden_size >> 2) : hidden_size;
    const NSUInteger gx = static_cast<NSUInteger>((width + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_ple_gate_norm(bf16_t* gated_val_out, bf16_t* normed_conv_out,
                      const bf16_t* raw_keys, const bf16_t* values, const bf16_t* hidden_states,
                      const float* norm_key_sc, const float* norm_query_sc, const float* norm_conv_sc,
                      int M, int hc_count, int hidden_size, float eps) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_gate_norm_kernel");
    if (!pso) return;

    const size_t h_bytes = static_cast<size_t>(M) * hc_count * hidden_size * sizeof(bf16_t);
    MetalMemRange r[3] = {
        MetalMemRange::make(raw_keys, h_bytes),
        MetalMemRange::make(values, static_cast<size_t>(M) * hidden_size * sizeof(bf16_t)),
        MetalMemRange::make(hidden_states, h_bytes),
    };
    MetalMemRange w[2] = {MetalMemRange::make(gated_val_out, h_bytes), MetalMemRange::make(normed_conv_out, h_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 3, w, 2);
    if (!se) return;

    PleGateArgs args{M, hc_count, hidden_size, eps};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, gated_val_out, 0);
    set_buf(se.enc, normed_conv_out, 1);
    set_buf(se.enc, raw_keys, 2);
    set_buf(se.enc, values, 3);
    set_buf(se.enc, hidden_states, 4);
    set_buf(se.enc, norm_key_sc, 5);
    set_buf(se.enc, norm_query_sc, 6);
    set_buf(se.enc, norm_conv_sc, 7);
    [se.enc setBytes:&args length:sizeof(args) atIndex:8];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(hc_count), static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_ple_dilated_conv_add(bf16_t* hidden_io, bf16_t* conv_state_io,
                             const bf16_t* gated_val, const bf16_t* normed_conv,
                             const bf16_t* conv_w, int T, int C, int K, int dilation) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t h_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t s_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);
    MetalMemRange r[4] = {
        MetalMemRange::make(hidden_io, h_bytes),
        MetalMemRange::make(conv_state_io, s_bytes),
        MetalMemRange::make(gated_val, h_bytes),
        MetalMemRange::make(normed_conv, h_bytes),
    };
    MetalMemRange w[2] = {MetalMemRange::make(hidden_io, h_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    PleConvArgs args{T, C, K, dilation, state_len};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, gated_val, 2);
    set_buf(se.enc, normed_conv, 3);
    set_buf(se.enc, conv_w, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_ple_dilated_conv_add_verify_k(bf16_t* hidden_io, bf16_t* conv_state_io,
                                      const bf16_t* gated_val, const bf16_t* normed_conv,
                                      const bf16_t* conv_w, int T, int C, int K, int dilation) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_verify_k_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t h_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t s_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);
    MetalMemRange r[4] = {
        MetalMemRange::make(hidden_io, h_bytes),
        MetalMemRange::make(conv_state_io, s_bytes),
        MetalMemRange::make(gated_val, h_bytes),
        MetalMemRange::make(normed_conv, h_bytes),
    };
    MetalMemRange w[2] = {MetalMemRange::make(hidden_io, h_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    PleConvArgs args{T, C, K, dilation, state_len};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, gated_val, 2);
    set_buf(se.enc, normed_conv, 3);
    set_buf(se.enc, conv_w, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_rmsnorm(bf16_t* out, const bf16_t* in, const float* scale, int M, int D, float eps) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_rmsnorm_kernel");
    if (!pso) return;

    const size_t bytes = static_cast<size_t>(M) * D * sizeof(bf16_t);
    MetalMemRange r[1] = {MetalMemRange::make(in, bytes)};
    MetalMemRange w[1] = {MetalMemRange::make(out, bytes)};
    auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
    if (!se) return;

    RmsNormArgs args{M, D, eps};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, in, 1);
    set_buf(se.enc, scale, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_mtp_fuse_add(bf16_t* out, const bf16_t* proj_emb, const bf16_t* proj_hid,
                     int M, int hc_count, int hidden_size) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_mtp_fuse_add_kernel");
    if (!pso) return;

    const size_t h_bytes = static_cast<size_t>(M) * hc_count * hidden_size * sizeof(bf16_t);
    MetalMemRange r[2] = {
        MetalMemRange::make(proj_emb, static_cast<size_t>(M) * hidden_size * sizeof(bf16_t)),
        MetalMemRange::make(proj_hid, h_bytes),
    };
    MetalMemRange w[1] = {MetalMemRange::make(out, h_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
    if (!se) return;

    HcMixArgs args{M, hc_count, hidden_size};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, proj_emb, 1);
    set_buf(se.enc, proj_hid, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    const NSUInteger gx = static_cast<NSUInteger>((hidden_size + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu(bf16_t* conv_out, bf16_t* conv_state_io,
                      const bf16_t* mixed_qkv, const bf16_t* conv_w,
                      int T, int C, int K, int in_stride) {
    if (T <= 0) return;
    auto* c = ctx();
    const int eff_stride = (in_stride > 0) ? in_stride : C;
    const size_t in_bytes = static_cast<size_t>(T) * eff_stride * sizeof(bf16_t);
    const size_t out_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t s_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    GdnConvArgs args{T, C, K, eff_stride};

    const bool use_par = HloConfig::get().use_p5_elem_fusions && T >= 16 && K == 4 &&
                         ((C & 3) == 0) && ((eff_stride & 3) == 0);
    if (use_par) {
        id<MTLComputePipelineState> pso_conv = c->pipeline("qwen4_gdn_conv_silu_par_vec4_kernel");
        id<MTLComputePipelineState> pso_save = c->pipeline("qwen4_gdn_conv_state_save_vec4_kernel");
        if (pso_conv && pso_save) {
            HloCounters::get().p5_elem_fusions_hits.fetch_add(1, std::memory_order_relaxed);
            {
                MetalMemRange r[2] = {MetalMemRange::make(mixed_qkv, in_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
                MetalMemRange w[1] = {MetalMemRange::make(conv_out, out_bytes)};
                auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
                if (!se) return;
                [se.enc setComputePipelineState:pso_conv];
                set_buf(se.enc, conv_out, 0);
                set_buf(se.enc, conv_state_io, 1);
                set_buf(se.enc, mixed_qkv, 2);
                set_buf(se.enc, conv_w, 3);
                [se.enc setBytes:&args length:sizeof(args) atIndex:4];
                const NSUInteger gx = static_cast<NSUInteger>(((C >> 2) + 63) / 64);
                const NSUInteger gy = static_cast<NSUInteger>((T + 15) / 16);
                [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            {
                MetalMemRange r[1] = {MetalMemRange::make(mixed_qkv, in_bytes)};
                MetalMemRange w[1] = {MetalMemRange::make(conv_state_io, s_bytes)};
                auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
                if (!se) return;
                [se.enc setComputePipelineState:pso_save];
                set_buf(se.enc, conv_state_io, 0);
                set_buf(se.enc, mixed_qkv, 1);
                [se.enc setBytes:&args length:sizeof(args) atIndex:2];
                const NSUInteger gx = static_cast<NSUInteger>(((C >> 2) + 63) / 64);
                [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            return;
        }
    }

    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_kernel");
    if (!pso) return;

    MetalMemRange r[2] = {MetalMemRange::make(mixed_qkv, in_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    MetalMemRange w[2] = {MetalMemRange::make(conv_out, out_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 2);
    if (!se) return;

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, mixed_qkv, 2);
    set_buf(se.enc, conv_w, 3);
    [se.enc setBytes:&args length:sizeof(args) atIndex:4];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu_verify_k(bf16_t* conv_out, bf16_t* conv_state_io,
                               const bf16_t* mixed_qkv, const bf16_t* conv_w,
                               int T, int C, int K) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_verify_k_kernel");
    if (!pso) return;

    const size_t x_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t s_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    MetalMemRange r[2] = {MetalMemRange::make(mixed_qkv, x_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    MetalMemRange w[2] = {MetalMemRange::make(conv_out, x_bytes), MetalMemRange::make(conv_state_io, s_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 2);
    if (!se) return;

    GdnConvArgs args{T, C, K, C};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, mixed_qkv, 2);
    set_buf(se.enc, conv_w, 3);
    [se.enc setBytes:&args length:sizeof(args) atIndex:4];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_qk_norm_gates(bf16_t* conv_io, float* g_out, float* beta_out,
                          const bf16_t* a_in, const bf16_t* b_in,
                          const float* A_log, const float* dt_bias,
                          int M, int Hk, int Dk, int Hv, int Dv, int ab_stride) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_qk_norm_gates_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const int eff_ab = (ab_stride > 0) ? ab_stride : Hv;
    const size_t c_bytes = static_cast<size_t>(M) * C * sizeof(bf16_t);
    const size_t ab_bytes = (static_cast<size_t>(M - 1) * eff_ab + Hv) * sizeof(bf16_t);
    const size_t gb_bytes = static_cast<size_t>(M) * Hv * sizeof(float);
    MetalMemRange r[3] = {MetalMemRange::make(conv_io, c_bytes),
                          MetalMemRange::make(a_in, ab_bytes),
                          MetalMemRange::make(b_in, ab_bytes)};
    MetalMemRange w[3] = {MetalMemRange::make(conv_io, c_bytes),
                          MetalMemRange::make(g_out, gb_bytes),
                          MetalMemRange::make(beta_out, gb_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 3, w, 3);
    if (!se) return;

    GdnPrepArgs args{M, Hk, Dk, Hv, Dv, C, eff_ab};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_io, 0);
    set_buf(se.enc, g_out, 1);
    set_buf(se.enc, beta_out, 2);
    set_buf(se.enc, a_in, 3);
    set_buf(se.enc, b_in, 4);
    set_buf(se.enc, A_log, 5);
    set_buf(se.enc, dt_bias, 6);
    [se.enc setBytes:&args length:sizeof(args) atIndex:7];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(2 * Hk + 1), static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_gdn_recurrence(bf16_t* y_out, float* state_io,
                       const bf16_t* conv_out, const float* g_in, const float* beta_in,
                       int T, int Hk, int Dk, int Hv, int Dv) {
    if (T <= 0) return;
    auto* c = ctx();
    const int C = 2 * Hk * Dk + Hv * Dv;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);

    // Pass 5 HLO: Zero-SRAM, Zero-Barrier Vectorized (bfloat4/float4) GDN Recurrence (T >= 16, Dk=Dv=128)
    const bool use_vec4_nosram = HloConfig::get().use_p5_gdn_wy && T >= 16 &&
                                 Dk == 128 && Dv == 128 && Hk > 0 && ((Hv % Hk) == 0);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_vec4_nosram ? "qwen4_gdn_recurrence_vec4_nosram_kernel" : "qwen4_gdn_recurrence_kernel");
    if (!pso) return;
    if (use_vec4_nosram) HloCounters::get().p5_gdn_wy_hits.fetch_add(1, std::memory_order_relaxed);
    MetalMemRange r[4] = {
        MetalMemRange::make(state_io, st_bytes),
        MetalMemRange::make(conv_out, static_cast<size_t>(T) * C * sizeof(bf16_t)),
        MetalMemRange::make(g_in, static_cast<size_t>(T) * Hv * sizeof(float)),
        MetalMemRange::make(beta_in, static_cast<size_t>(T) * Hv * sizeof(float)),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(y_out, static_cast<size_t>(T) * Hv * Dv * sizeof(bf16_t)),
        MetalMemRange::make(state_io, st_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    GdnRecurArgs args{T, Hk, Dk, Hv, Dv, C};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, state_io, 1);
    set_buf(se.enc, conv_out, 2);
    set_buf(se.enc, g_in, 3);
    set_buf(se.enc, beta_in, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    // 4 simdgroups * 8 rows/sg = 32 Dv rows per TG => Dv/32 = 4 TGs in y, Hv=32 in z
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(1, gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void op_gdn_recurrence_verify_k(bf16_t* y_out, float* state_io,
                                const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                int T, int Hk, int Dk, int Hv, int Dv) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_recurrence_verify_k_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);
    MetalMemRange r[4] = {
        MetalMemRange::make(state_io, st_bytes),
        MetalMemRange::make(conv_out, static_cast<size_t>(T) * C * sizeof(bf16_t)),
        MetalMemRange::make(g_in, static_cast<size_t>(T) * Hv * sizeof(float)),
        MetalMemRange::make(beta_in, static_cast<size_t>(T) * Hv * sizeof(float)),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(y_out, static_cast<size_t>(T) * Hv * Dv * sizeof(bf16_t)),
        MetalMemRange::make(state_io, st_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    GdnRecurArgs args{T, Hk, Dk, Hv, Dv, C};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, state_io, 1);
    set_buf(se.enc, conv_out, 2);
    set_buf(se.enc, g_in, 3);
    set_buf(se.enc, beta_in, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(1, gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void op_gdn_gated_rmsnorm(bf16_t* y_io, const bf16_t* z_in, const float* norm_w,
                          int M, int Hv, int Dv, bool use_sigmoid, float eps, int z_stride) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_gated_rmsnorm_kernel");
    if (!pso) return;

    const int eff_zs = (z_stride > 0) ? z_stride : (Hv * Dv);
    const size_t y_bytes = static_cast<size_t>(M) * Hv * Dv * sizeof(bf16_t);
    const size_t z_bytes = (static_cast<size_t>(M - 1) * eff_zs + Hv * Dv) * sizeof(bf16_t);
    MetalMemRange r[2] = {MetalMemRange::make(y_io, y_bytes), MetalMemRange::make(z_in, z_bytes)};
    MetalMemRange w[1] = {MetalMemRange::make(y_io, y_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
    if (!se) return;

    GdnGatedNormArgs args{M, Hv, Dv, use_sigmoid ? 1 : 0, eps, eff_zs};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_io, 0);
    set_buf(se.enc, z_in, 1);
    set_buf(se.enc, norm_w, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Hv), static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_qkv_prep(bf16_t* q_out, bf16_t* gate_out,
                     bf16_t* k_cache, bf16_t* v_cache,
                     bf16_t* idx_q_out, bf16_t* idx_k_cache,
                     const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                     const bf16_t* idx_qk_in,
                     const float* q_norm_sc, const float* k_norm_sc, const float* iq_norm_sc,
                     int T, int pos_offset, int n_q_heads, int n_kv_heads, int head_dim,
                     int rotary_dim, int idx_q_heads, int idx_head_dim,
                     float rope_theta, float eps, int src_stride, int rope_pos_offset) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_qsa_qkv_prep_kernel");
    if (!pso) return;

    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t kv_stride = static_cast<size_t>(n_kv_heads) * head_dim * sizeof(bf16_t);
    const size_t iq_bytes = static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t);
    const size_t ik_stride = static_cast<size_t>(idx_head_dim) * sizeof(bf16_t);
    const int qs = (src_stride > 0) ? src_stride : (n_q_heads * 2 * head_dim);
    const int ks = (src_stride > 0) ? src_stride : (n_kv_heads * head_dim);
    const int vs = (src_stride > 0) ? src_stride : (n_kv_heads * head_dim);
    const int is = (src_stride > 0) ? src_stride : ((idx_q_heads + 1) * idx_head_dim);

    MetalMemRange r[4] = {
        MetalMemRange::make(q_proj_in, (static_cast<size_t>(T - 1) * qs + n_q_heads * 2 * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(k_proj_in, (static_cast<size_t>(T - 1) * ks + n_kv_heads * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(v_proj_in, (static_cast<size_t>(T - 1) * vs + n_kv_heads * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(idx_qk_in, (static_cast<size_t>(T - 1) * is + (idx_q_heads + 1) * idx_head_dim) * sizeof(bf16_t)),
    };
    MetalMemRange w[6] = {
        MetalMemRange::make(q_out, q_bytes),
        MetalMemRange::make(gate_out, q_bytes),
        MetalMemRange::make(reinterpret_cast<const uint8_t*>(k_cache) + static_cast<size_t>(pos_offset) * kv_stride, static_cast<size_t>(T) * kv_stride),
        MetalMemRange::make(reinterpret_cast<const uint8_t*>(v_cache) + static_cast<size_t>(pos_offset) * kv_stride, static_cast<size_t>(T) * kv_stride),
        MetalMemRange::make(idx_q_out, iq_bytes),
        MetalMemRange::make(reinterpret_cast<const uint8_t*>(idx_k_cache) + static_cast<size_t>(pos_offset) * ik_stride, static_cast<size_t>(T) * ik_stride),
    };
    auto se = c->acquire_encoder_concurrent(r, 4, w, 6);
    if (!se) return;

    QsaPrepArgs args{T, pos_offset, n_q_heads, n_kv_heads, head_dim, rotary_dim,
                     idx_q_heads, idx_head_dim, rope_theta, eps, qs, ks, vs, is, rope_pos_offset};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, q_out, 0);
    set_buf(se.enc, gate_out, 1);
    set_buf(se.enc, k_cache, 2);
    set_buf(se.enc, v_cache, 3);
    set_buf(se.enc, idx_q_out, 4);
    set_buf(se.enc, idx_k_cache, 5);
    set_buf(se.enc, q_proj_in, 6);
    set_buf(se.enc, k_proj_in, 7);
    set_buf(se.enc, v_proj_in, 8);
    set_buf(se.enc, idx_qk_in, 9);
    set_buf(se.enc, q_norm_sc, 10);
    set_buf(se.enc, k_norm_sc, 11);
    set_buf(se.enc, iq_norm_sc, 12);
    [se.enc setBytes:&args length:sizeof(args) atIndex:13];
    const NSUInteger gx = static_cast<NSUInteger>(n_q_heads + n_kv_heads + idx_q_heads + 1);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_pool_index_keys(bf16_t* pooled_k_cache, const bf16_t* raw_k_cache,
                            const float* ik_norm_sc, int start_block, int num_blocks,
                            int compress_ratio, int idx_head_dim, float rope_theta, float eps) {
    if (num_blocks <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_qsa_pool_index_keys_kernel");
    if (!pso) return;

    const size_t row_bytes = static_cast<size_t>(idx_head_dim) * sizeof(bf16_t);
    MetalMemRange r[1] = {MetalMemRange::make(
        reinterpret_cast<const uint8_t*>(raw_k_cache) + static_cast<size_t>(start_block * compress_ratio) * row_bytes,
        static_cast<size_t>(num_blocks * compress_ratio) * row_bytes)};
    MetalMemRange w[1] = {MetalMemRange::make(
        reinterpret_cast<const uint8_t*>(pooled_k_cache) + static_cast<size_t>(start_block) * row_bytes,
        static_cast<size_t>(num_blocks) * row_bytes)};
    auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
    if (!se) return;

    PoolIndexArgs args{start_block, num_blocks, compress_ratio, idx_head_dim, rope_theta, eps};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, pooled_k_cache, 0);
    set_buf(se.enc, raw_k_cache, 1);
    set_buf(se.enc, ik_norm_sc, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_blocks), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_indexer_select(int32_t* sel_blocks_out, float* scores_scratch,
                           const bf16_t* idx_q, const bf16_t* pooled_k_cache,
                           int T, int pos_offset, int max_blocks,
                           int idx_q_heads, int idx_head_dim,
                           int compress_ratio, int block_topk) {
    if (T <= 0 || max_blocks <= block_topk) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso_sc = c->pipeline("qwen4_qsa_indexer_scores_kernel");
    id<MTLComputePipelineState> pso_tk = c->pipeline("qwen4_qsa_indexer_topk_kernel");
    if (!pso_sc || !pso_tk) return;

    IndexerScoreArgs args{T, pos_offset, max_blocks, idx_q_heads, idx_head_dim, compress_ratio, block_topk};
    const size_t sc_bytes = static_cast<size_t>(T) * max_blocks * sizeof(float);

    {
        MetalMemRange r[2] = {
            MetalMemRange::make(idx_q, static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t)),
            MetalMemRange::make(pooled_k_cache, static_cast<size_t>(max_blocks) * idx_head_dim * sizeof(bf16_t)),
        };
        MetalMemRange w[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sc];
        set_buf(se.enc, scores_scratch, 0);
        set_buf(se.enc, idx_q, 1);
        set_buf(se.enc, pooled_k_cache, 2);
        [se.enc setBytes:&args length:sizeof(args) atIndex:3];
        const NSUInteger gx = static_cast<NSUInteger>((max_blocks + 3) / 4);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    {
        MetalMemRange r[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(sel_blocks_out, static_cast<size_t>(T) * block_topk * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_tk];
        set_buf(se.enc, sel_blocks_out, 0);
        set_buf(se.enc, scores_scratch, 1);
        [se.enc setBytes:&args length:sizeof(args) atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

void op_qsa_decode_attn(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                        const bf16_t* k_cache, const bf16_t* v_cache,
                        const int32_t* sel_blocks, int kv_len,
                        int n_q_heads, int n_kv_heads, int head_dim,
                        int compress_ratio, int block_topk, int skip_pos) {
    auto* c = ctx();
    id<MTLComputePipelineState> pso_sp = c->pipeline("qwen4_qsa_decode_splitk_kernel");
    id<MTLComputePipelineState> pso_rd = c->pipeline("qwen4_qsa_decode_reduce_kernel");
    if (!pso_sp || !pso_rd) return;

    const bool use_sparse = (kv_len / compress_ratio) > block_topk;
    const int extra_tail = (use_sparse && skip_pos >= 0 && skip_pos == kv_len - 2 &&
                            (kv_len % compress_ratio) == 0 && kv_len >= compress_ratio)
                               ? compress_ratio
                               : 0;
    const int attended = use_sparse ? (block_topk * compress_ratio + (kv_len % compress_ratio) + extra_tail) : kv_len;
    const int num_splits = std::clamp((attended + 127) / 128, 1, 16);
    const auto slot = c->qsa_split_slot(c->next_split_slot());
    if (!slot) return;

    QsaDecodeArgs args{n_q_heads, n_kv_heads, head_dim, kv_len, num_splits,
                       use_sparse ? 1 : 0, block_topk, compress_ratio,
                       1.0f / std::sqrt(static_cast<float>(head_dim)), skip_pos};
    const size_t q_bytes = static_cast<size_t>(n_q_heads) * head_dim * sizeof(bf16_t);
    const size_t kv_bytes = static_cast<size_t>(kv_len) * n_kv_heads * head_dim * sizeof(bf16_t);

    {
        MetalMemRange r[4] = {
            MetalMemRange::make(q_in, q_bytes),
            MetalMemRange::make(k_cache, kv_bytes),
            MetalMemRange::make(v_cache, kv_bytes),
            use_sparse ? MetalMemRange::make(sel_blocks, static_cast<size_t>(block_topk) * sizeof(int32_t)) : MetalMemRange{},
        };
        MetalMemRange w[2] = {
            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
        };
        auto se = c->acquire_encoder_concurrent(r, use_sparse ? 4 : 3, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sp];
        [se.enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
        [se.enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
        set_buf(se.enc, q_in, 2);
        set_buf(se.enc, k_cache, 3);
        set_buf(se.enc, v_cache, 4);
        set_buf(se.enc, sel_blocks, 5);
        [se.enc setBytes:&args length:sizeof(args) atIndex:6];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_splits), static_cast<NSUInteger>(n_q_heads), 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    {
        MetalMemRange r[3] = {
            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
            MetalMemRange::make(gate_in, q_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_rd];
        set_buf(se.enc, out, 0);
        [se.enc setBuffer:slot.o_buf offset:slot.o_off atIndex:1];
        [se.enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:2];
        set_buf(se.enc, gate_in, 3);
        [se.enc setBytes:&args length:sizeof(args) atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_q_heads), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void op_qsa_prefill_attn(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                         const bf16_t* k_cache, const bf16_t* v_cache,
                         const int32_t* sel_blocks, int T, int pos_offset,
                         int n_q_heads, int n_kv_heads, int head_dim,
                         int compress_ratio, int block_topk, bool has_sparse) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_qsa_prefill_flash_kernel");
    if (!pso) return;

    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t kv_bytes = static_cast<size_t>(pos_offset + T) * n_kv_heads * head_dim * sizeof(bf16_t);
    MetalMemRange r[5] = {
        MetalMemRange::make(q_in, q_bytes),
        MetalMemRange::make(gate_in, q_bytes),
        MetalMemRange::make(k_cache, kv_bytes),
        MetalMemRange::make(v_cache, kv_bytes),
        has_sparse ? MetalMemRange::make(sel_blocks, static_cast<size_t>(T) * block_topk * sizeof(int32_t)) : MetalMemRange{},
    };
    MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
    auto se = c->acquire_encoder_concurrent(r, has_sparse ? 5 : 4, w, 1);
    if (!se) return;

    QsaPrefillArgs args{T, pos_offset, n_q_heads, n_kv_heads, head_dim, block_topk, compress_ratio,
                        has_sparse ? 1 : 0, 1.0f / std::sqrt(static_cast<float>(head_dim))};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, q_in, 1);
    set_buf(se.enc, gate_in, 2);
    set_buf(se.enc, k_cache, 3);
    set_buf(se.enc, v_cache, 4);
    set_buf(se.enc, sel_blocks, 5);
    [se.enc setBytes:&args length:sizeof(args) atIndex:6];
    const NSUInteger gy = static_cast<NSUInteger>((T + 3) / 4);
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_q_heads), gy, 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void op_moe_router_topk(int32_t* topk_ids, float* topk_w, const float* router_logits,
                        int M, int num_experts, int top_k, bool norm_topk) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_moe_router_topk_kernel");
    if (!pso) return;

    MetalMemRange r[1] = {MetalMemRange::make(router_logits, static_cast<size_t>(M) * num_experts * sizeof(float))};
    MetalMemRange w[2] = {
        MetalMemRange::make(topk_ids, static_cast<size_t>(M) * top_k * sizeof(int32_t)),
        MetalMemRange::make(topk_w, static_cast<size_t>(M) * top_k * sizeof(float)),
    };
    auto se = c->acquire_encoder_concurrent(r, 1, w, 2);
    if (!se) return;

    RouterArgs args{M, num_experts, top_k, norm_topk ? 1 : 0};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, topk_ids, 0);
    set_buf(se.enc, topk_w, 1);
    set_buf(se.enc, router_logits, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_moe_gate_up_swiglu(bf16_t* inter_out, const bf16_t* x, const int32_t* topk_ids,
                           const QuantLinear& switch_gate, const QuantLinear& switch_up,
                           int M, int top_k) {
    if (M <= 0) return;
    auto* c = ctx();
    const bool use_rp = (switch_gate.repack_w != nullptr && switch_gate.repack_sb != nullptr);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_rp ? "qwen4_moe_gate_up_swiglu_repack_kernel" : "qwen4_moe_gate_up_swiglu_kernel");
    if (!pso) return;

    MetalMemRange r[2] = {
        MetalMemRange::make(x, static_cast<size_t>(M) * switch_gate.K * sizeof(bf16_t)),
        MetalMemRange::make(topk_ids, static_cast<size_t>(M) * top_k * sizeof(int32_t)),
    };
    MetalMemRange w[1] = {
        MetalMemRange::make(inter_out, static_cast<size_t>(M) * top_k * switch_gate.N * sizeof(bf16_t)),
    };
    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
    if (!se) return;

    MoeGateUpArgs args{M, top_k, switch_gate.N, switch_gate.K, switch_gate.bits,
                       switch_gate.group_size, switch_gate.packed_k_u32, switch_gate.groups_per_row};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, inter_out, 0);
    set_buf(se.enc, x, 1);
    set_buf(se.enc, topk_ids, 2);
    if (use_rp) {
        set_buf(se.enc, switch_gate.repack_w, 3);
        set_buf(se.enc, switch_gate.repack_sb, 4);
        [se.enc setBytes:&args length:sizeof(args) atIndex:5];
        const NSUInteger gx = static_cast<NSUInteger>((switch_gate.N + 31) / 32);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M * top_k), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        set_buf(se.enc, switch_gate.weight, 3);
        set_buf(se.enc, switch_gate.scales, 4);
        set_buf(se.enc, switch_gate.biases, 5);
        set_buf(se.enc, switch_up.weight, 6);
        set_buf(se.enc, switch_up.scales, 7);
        set_buf(se.enc, switch_up.biases, 8);
        [se.enc setBytes:&args length:sizeof(args) atIndex:9];
        const NSUInteger gx = static_cast<NSUInteger>((switch_gate.N + 3) / 4);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M * top_k), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void op_moe_down_combine(bf16_t* out, const bf16_t* inter_in,
                         const int32_t* topk_ids, const float* topk_w,
                         const QuantLinear& switch_down,
                         const bf16_t* shared_out, const bf16_t* shared_gate,
                         int M, int top_k) {
    if (M <= 0) return;
    auto* c = ctx();
    const bool use_rp = (switch_down.repack_w != nullptr && switch_down.repack_sb != nullptr);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_rp ? "qwen4_moe_down_combine_repack_kernel" : "qwen4_moe_down_combine_kernel");
    if (!pso) return;

    MetalMemRange r[5] = {
        MetalMemRange::make(inter_in, static_cast<size_t>(M) * top_k * switch_down.K * sizeof(bf16_t)),
        MetalMemRange::make(topk_ids, static_cast<size_t>(M) * top_k * sizeof(int32_t)),
        MetalMemRange::make(topk_w, static_cast<size_t>(M) * top_k * sizeof(float)),
        MetalMemRange::make(shared_out, static_cast<size_t>(M) * switch_down.N * sizeof(bf16_t)),
        MetalMemRange::make(shared_gate, static_cast<size_t>(M) * sizeof(bf16_t)),
    };
    MetalMemRange w[1] = {
        MetalMemRange::make(out, static_cast<size_t>(M) * switch_down.N * sizeof(bf16_t)),
    };
    auto se = c->acquire_encoder_concurrent(r, 5, w, 1);
    if (!se) return;

    MoeDownArgs args{M, top_k, switch_down.N, switch_down.K, switch_down.bits,
                     switch_down.group_size, switch_down.packed_k_u32, switch_down.groups_per_row};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, inter_in, 1);
    set_buf(se.enc, topk_ids, 2);
    set_buf(se.enc, topk_w, 3);
    if (use_rp) {
        set_buf(se.enc, switch_down.repack_w, 4);
        set_buf(se.enc, switch_down.repack_sb, 5);
        set_buf(se.enc, shared_out, 6);
        set_buf(se.enc, shared_gate, 7);
        [se.enc setBytes:&args length:sizeof(args) atIndex:8];
        const NSUInteger gx = static_cast<NSUInteger>((switch_down.N + 31) / 32);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        set_buf(se.enc, switch_down.weight, 4);
        set_buf(se.enc, switch_down.scales, 5);
        set_buf(se.enc, switch_down.biases, 6);
        set_buf(se.enc, shared_out, 7);
        set_buf(se.enc, shared_gate, 8);
        [se.enc setBytes:&args length:sizeof(args) atIndex:9];
        const NSUInteger gx = static_cast<NSUInteger>((switch_down.N + 3) / 4);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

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
                            int M, int num_experts, int top_k) {
    if (M <= 0) return;
    auto* c = ctx();
    const auto& hlo = HloConfig::get();
    const bool use_mma = hlo.use_moe_dec_down_fast ? (M >= 17) : (M >= 9);
    const bool use_pf32 = use_mma && hlo.use_moe_pf_16x64 &&
                          switch_gate.bits == 4 && switch_down.bits == 4 &&
                          (switch_gate.K % 64 == 0) && (switch_gate.N % 64 == 0) &&
                          (switch_down.K % 64 == 0) && (switch_down.N % 64 == 0);
    const bool use_dec_dn_fast = (!use_mma) && hlo.use_moe_dec_down_fast &&
                                 switch_down.bits == 4 && switch_down.K == 512 && switch_down.group_size >= 32;
    const bool use_sort_par = hlo.use_moe_sort_par && num_experts <= 256;

    const int tile_m = use_mma ? 32 : 8;
    const int total_pairs = M * top_k;
    const int max_tiles = std::min(total_pairs, num_experts + (total_pairs + tile_m - 1) / tile_m);

    const size_t sp_bytes = static_cast<size_t>(total_pairs) * sizeof(int32_t);
    const size_t eo_bytes = static_cast<size_t>(num_experts + 1) * sizeof(int32_t);
    const size_t tm_bytes = static_cast<size_t>(max_tiles) * 3 * sizeof(int32_t);
    const size_t tc_bytes = sizeof(int32_t);
    const size_t inter_bytes = static_cast<size_t>(total_pairs) * switch_gate.N * sizeof(bf16_t);
    const size_t down_bytes = static_cast<size_t>(total_pairs) * switch_down.N * sizeof(bf16_t);

    // 1. Sort & build expert tile plan on GPU
    {
        id<MTLComputePipelineState> pso_sort = c->pipeline(
            use_sort_par ? "qwen4_moe_plan_sort_par_kernel" : "qwen4_moe_plan_sort_kernel");
        if (!pso_sort) return;
        if (use_sort_par) HloCounters::get().moe_sort_par_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[1] = {MetalMemRange::make(topk_ids, sp_bytes)};
        MetalMemRange w[4] = {
            MetalMemRange::make(sorted_pairs, sp_bytes),
            MetalMemRange::make(expert_offsets, eo_bytes),
            MetalMemRange::make(tile_meta, tm_bytes),
            MetalMemRange::make(tile_count, tc_bytes),
        };
        auto se = c->acquire_encoder_concurrent(r, 1, w, 4);
        if (!se) return;
        MoeSortArgs sargs{M, top_k, num_experts, tile_m};
        [se.enc setComputePipelineState:pso_sort];
        set_buf(se.enc, sorted_pairs, 0);
        set_buf(se.enc, expert_offsets, 1);
        set_buf(se.enc, tile_meta, 2);
        set_buf(se.enc, tile_count, 3);
        set_buf(se.enc, topk_ids, 4);
        [se.enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
        [se.enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // 2. Grouped Gate+Up+SwiGLU (repacked if present, else proven v2/base; uchar4 unpack regresses gate_up)
    {
        const bool use_gu_rp = (switch_gate.repack_w != nullptr && switch_gate.repack_sb != nullptr);
        const bool use_gu_v2 = use_pf32 && hlo.use_p3_moe_pf_v2;
        id<MTLComputePipelineState> pso_gu = c->pipeline(
            use_gu_rp
                ? (use_mma ? "qwen4_moe_grouped_gate_up_repack_32x64_k64_kernel"
                           : "qwen4_moe_grouped_decode_gate_up_repack_kernel")
                : (use_mma
                       ? (use_gu_v2 ? "qwen4_moe_grouped_gate_up_mma_32x64_v2_kernel"
                                    : (use_pf32 ? "qwen4_moe_grouped_gate_up_mma_32x64_kernel"
                                                : "qwen4_moe_grouped_gate_up_mma_kernel"))
                       : "qwen4_moe_grouped_decode_gate_up_kernel"));
        if (!pso_gu) return;
        if (use_gu_rp) HloCounters::get().p5_repack_gemm_hits.fetch_add(1, std::memory_order_relaxed);
        else if (use_gu_v2) HloCounters::get().p3_moe_pf_v2_hits.fetch_add(1, std::memory_order_relaxed);
        else if (use_pf32) HloCounters::get().moe_pf_16x64_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[4] = {
            MetalMemRange::make(x, static_cast<size_t>(M) * switch_gate.K * sizeof(bf16_t)),
            MetalMemRange::make(sorted_pairs, sp_bytes),
            MetalMemRange::make(tile_meta, tm_bytes),
            MetalMemRange::make(tile_count, tc_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(inter_scratch, inter_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 4, w, 1);
        if (!se) return;
        MoeGroupedArgs gargs{M, top_k, switch_gate.N, switch_gate.K, switch_gate.bits,
                             switch_gate.group_size, switch_gate.packed_k_u32,
                             switch_gate.groups_per_row, max_tiles};
        [se.enc setComputePipelineState:pso_gu];
        set_buf(se.enc, inter_scratch, 0);
        set_buf(se.enc, x, 1);
        set_buf(se.enc, sorted_pairs, 2);
        set_buf(se.enc, tile_meta, 3);
        set_buf(se.enc, tile_count, 4);
        if (use_gu_rp) {
            set_buf(se.enc, switch_gate.repack_w, 5);
            set_buf(se.enc, switch_gate.repack_sb, 6);
            [se.enc setBytes:&gargs length:sizeof(gargs) atIndex:7];
            const NSUInteger gx = use_mma
                ? static_cast<NSUInteger>((switch_gate.N + 63) / 64)
                : static_cast<NSUInteger>((switch_gate.N + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(max_tiles), 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            set_buf(se.enc, switch_gate.weight, 5);
            set_buf(se.enc, switch_gate.scales, 6);
            set_buf(se.enc, switch_gate.biases, 7);
            set_buf(se.enc, switch_up.weight, 8);
            set_buf(se.enc, switch_up.scales, 9);
            set_buf(se.enc, switch_up.biases, 10);
            [se.enc setBytes:&gargs length:sizeof(gargs) atIndex:11];
            const NSUInteger gx = use_mma
                ? static_cast<NSUInteger>(use_pf32 ? ((switch_gate.N + 63) / 64)
                                                   : ((switch_gate.N + 31) / 32))
                : static_cast<NSUInteger>((switch_gate.N + 3) / 4);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(max_tiles), 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // 3. Grouped Down (Pass 4 uchar4 SIMD unpack + named accumulators + coalesced bfloat4 epilogue!)
    {
        const bool use_dn_rp = (switch_down.repack_w != nullptr && switch_down.repack_sb != nullptr);
        const bool use_dn_p4 = use_pf32 && hlo.use_p4_moe_down_q4vec && (switch_down.group_size >= 32);
        const bool use_dn_v2 = use_pf32 && hlo.use_p3_moe_pf_v2;
        id<MTLComputePipelineState> pso_dn = c->pipeline(
            use_dn_rp
                ? (use_mma ? "qwen4_moe_grouped_down_repack_32x64_k64_kernel"
                           : "qwen4_moe_grouped_decode_down_repack_kernel")
                : (use_mma
                       ? (use_dn_p4 ? "qwen4_moe_grouped_down_mma_32x64_k64_p4_kernel"
                                    : (use_dn_v2 ? "qwen4_moe_grouped_down_mma_32x64_k64_v2_kernel"
                                                 : (use_pf32 ? "qwen4_moe_grouped_down_mma_32x64_k64_kernel"
                                                             : "qwen4_moe_grouped_down_mma_kernel")))
                       : (use_dec_dn_fast ? "qwen4_moe_grouped_decode_down_q4_k512_kernel" : "qwen4_moe_grouped_decode_down_kernel")));
        if (!pso_dn) return;
        if (use_dn_rp) HloCounters::get().p5_repack_gemm_hits.fetch_add(1, std::memory_order_relaxed);
        else if (use_dn_p4) HloCounters::get().p4_moe_down_q4vec_hits.fetch_add(1, std::memory_order_relaxed);
        else if (use_dec_dn_fast) HloCounters::get().moe_dec_down_fast_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[4] = {
            MetalMemRange::make(inter_scratch, inter_bytes),
            MetalMemRange::make(sorted_pairs, sp_bytes),
            MetalMemRange::make(tile_meta, tm_bytes),
            MetalMemRange::make(tile_count, tc_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(down_scratch, down_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 4, w, 1);
        if (!se) return;
        MoeGroupedArgs dargs{M, top_k, switch_down.N, switch_down.K, switch_down.bits,
                             switch_down.group_size, switch_down.packed_k_u32,
                             switch_down.groups_per_row, max_tiles};
        [se.enc setComputePipelineState:pso_dn];
        set_buf(se.enc, down_scratch, 0);
        set_buf(se.enc, inter_scratch, 1);
        set_buf(se.enc, sorted_pairs, 2);
        set_buf(se.enc, tile_meta, 3);
        set_buf(se.enc, tile_count, 4);
        if (use_dn_rp) {
            set_buf(se.enc, switch_down.repack_w, 5);
            set_buf(se.enc, switch_down.repack_sb, 6);
            [se.enc setBytes:&dargs length:sizeof(dargs) atIndex:7];
            const NSUInteger gx = use_mma
                ? static_cast<NSUInteger>((switch_down.N + 63) / 64)
                : static_cast<NSUInteger>((switch_down.N + 31) / 32);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(max_tiles), 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            set_buf(se.enc, switch_down.weight, 5);
            set_buf(se.enc, switch_down.scales, 6);
            set_buf(se.enc, switch_down.biases, 7);
            [se.enc setBytes:&dargs length:sizeof(dargs) atIndex:8];
            const NSUInteger gx = use_mma
                ? static_cast<NSUInteger>((switch_down.N + 63) / 64)
                : static_cast<NSUInteger>(use_dec_dn_fast ? ((switch_down.N + 15) / 16) : ((switch_down.N + 3) / 4));
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(max_tiles), 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // 4. Deterministic top-8 combine + shared expert residual
    {
        const bool use_vec4 = hlo.use_p5_elem_fusions && ((switch_down.N & 3) == 0);
        id<MTLComputePipelineState> pso_rd = c->pipeline(
            use_vec4 ? "qwen4_moe_reduce_combine_vec4_kernel" : "qwen4_moe_reduce_combine_kernel");
        if (!pso_rd) return;
        if (use_vec4) HloCounters::get().p5_elem_fusions_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[4] = {
            MetalMemRange::make(down_scratch, down_bytes),
            MetalMemRange::make(topk_w, static_cast<size_t>(total_pairs) * sizeof(float)),
            MetalMemRange::make(shared_out, static_cast<size_t>(M) * switch_down.N * sizeof(bf16_t)),
            MetalMemRange::make(shared_gate, static_cast<size_t>(M) * sizeof(bf16_t)),
        };
        MetalMemRange w[1] = {MetalMemRange::make(out, static_cast<size_t>(M) * switch_down.N * sizeof(bf16_t))};
        auto se = c->acquire_encoder_concurrent(r, 4, w, 1);
        if (!se) return;
        MoeReduceArgs rargs{M, top_k, switch_down.N};
        [se.enc setComputePipelineState:pso_rd];
        set_buf(se.enc, out, 0);
        set_buf(se.enc, down_scratch, 1);
        set_buf(se.enc, topk_w, 2);
        set_buf(se.enc, shared_out, 3);
        set_buf(se.enc, shared_gate, 4);
        [se.enc setBytes:&rargs length:sizeof(rargs) atIndex:5];
        const int width = use_vec4 ? (switch_down.N >> 2) : switch_down.N;
        const NSUInteger gx = static_cast<NSUInteger>((width + 255) / 256);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void op_swiglu_fused(bf16_t* out, const bf16_t* gate_up, int M, int inter_size) {
    if (M <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_swiglu_fused_kernel");
    if (!pso) return;
    MetalMemRange r[1] = {MetalMemRange::make(gate_up, static_cast<size_t>(M) * 2 * inter_size * sizeof(bf16_t))};
    MetalMemRange w[1] = {MetalMemRange::make(out, static_cast<size_t>(M) * inter_size * sizeof(bf16_t))};
    auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
    if (!se) return;
    FusedSwigluArgs args{M, inter_size};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, gate_up, 1);
    [se.enc setBytes:&args length:sizeof(args) atIndex:2];
    const NSUInteger gx = static_cast<NSUInteger>((inter_size + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(M), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_swiglu(bf16_t* out, const bf16_t* gate, const bf16_t* up, int count) {
    if (count <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_swiglu_kernel");
    if (!pso) return;

    const size_t bytes = static_cast<size_t>(count) * sizeof(bf16_t);
    MetalMemRange r[2] = {MetalMemRange::make(gate, bytes), MetalMemRange::make(up, bytes)};
    MetalMemRange w[1] = {MetalMemRange::make(out, bytes)};
    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
    if (!se) return;

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, gate, 1);
    set_buf(se.enc, up, 2);
    [se.enc setBytes:&count length:sizeof(count) atIndex:3];
    const NSUInteger gx = static_cast<NSUInteger>((count + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// =============================================================================
// Paged BF16 KV Pool + Pooled Indexer Ops
// =============================================================================

void op_qsa_qkv_prep_paged(bf16_t* q_out, bf16_t* gate_out,
                           bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                           bf16_t* idx_q_out, bf16_t* idx_k_chunk,
                           const bf16_t* idx_tail, const int32_t* block_table, int num_bt_pages,
                           const bf16_t* q_proj_in, const bf16_t* k_proj_in, const bf16_t* v_proj_in,
                           const bf16_t* idx_qk_in,
                           const float* q_norm_sc, const float* k_norm_sc, const float* iq_norm_sc,
                           int T, int pos_offset, int n_q_heads, int n_kv_heads, int head_dim,
                           int rotary_dim, int idx_q_heads, int idx_head_dim,
                           float rope_theta, float eps, bool kv_is_q8, int src_stride) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline(
        kv_is_q8 ? "qwen4_qsa_qkv_prep_paged_q8_kernel" : "qwen4_qsa_qkv_prep_paged_kernel");
    if (!pso) return;

    const int tail_prefix = pos_offset & 3;
    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t iq_bytes = static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t);
    const size_t ik_chunk_bytes = static_cast<size_t>(tail_prefix + T) * idx_head_dim * sizeof(bf16_t);
    const size_t tail_bytes = 4ULL * static_cast<size_t>(idx_head_dim) * sizeof(bf16_t);
    const int qs = (src_stride > 0) ? src_stride : (n_q_heads * 2 * head_dim);
    const int ks = (src_stride > 0) ? src_stride : (n_kv_heads * head_dim);
    const int vs = (src_stride > 0) ? src_stride : (n_kv_heads * head_dim);
    const int is = (src_stride > 0) ? src_stride : ((idx_q_heads + 1) * idx_head_dim);

    MetalMemRange r[6] = {
        MetalMemRange::make(q_proj_in, (static_cast<size_t>(T - 1) * qs + n_q_heads * 2 * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(k_proj_in, (static_cast<size_t>(T - 1) * ks + n_kv_heads * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(v_proj_in, (static_cast<size_t>(T - 1) * vs + n_kv_heads * head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(idx_qk_in, (static_cast<size_t>(T - 1) * is + (idx_q_heads + 1) * idx_head_dim) * sizeof(bf16_t)),
        MetalMemRange::make(idx_tail, tail_bytes),
        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
    };
    MetalMemRange w[6] = {
        MetalMemRange::make(q_out, q_bytes),
        MetalMemRange::make(gate_out, q_bytes),
        MetalMemRange::make(k_pool, kv_pool_bytes),
        MetalMemRange::make(v_pool, kv_pool_bytes),
        MetalMemRange::make(idx_q_out, iq_bytes),
        MetalMemRange::make(idx_k_chunk, ik_chunk_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 6, w, 6);
    if (!se) return;

    QsaPrepPagedArgs args{T, pos_offset, n_q_heads, n_kv_heads, head_dim, rotary_dim,
                          idx_q_heads, idx_head_dim, rope_theta, eps, qs, ks, vs, is};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, q_out, 0);
    set_buf(se.enc, gate_out, 1);
    set_buf(se.enc, k_pool, 2);
    set_buf(se.enc, v_pool, 3);
    set_buf(se.enc, idx_q_out, 4);
    set_buf(se.enc, idx_k_chunk, 5);
    set_buf(se.enc, idx_tail, 6);
    set_buf(se.enc, block_table, 7);
    set_buf(se.enc, q_proj_in, 8);
    set_buf(se.enc, k_proj_in, 9);
    set_buf(se.enc, v_proj_in, 10);
    set_buf(se.enc, idx_qk_in, 11);
    set_buf(se.enc, q_norm_sc, 12);
    set_buf(se.enc, k_norm_sc, 13);
    set_buf(se.enc, iq_norm_sc, 14);
    [se.enc setBytes:&args length:sizeof(args) atIndex:15];
    const NSUInteger gx = static_cast<NSUInteger>(n_q_heads + n_kv_heads + idx_q_heads + 1);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_pool_index_keys_paged(bf16_t* pk_pool, size_t pk_pool_bytes,
                                  bf16_t* idx_tail_out, const bf16_t* idx_k_chunk,
                                  const int32_t* block_table, int num_bt_pages,
                                  const float* ik_norm_sc,
                                  int pos_offset, int T,
                                  int compress_ratio, int idx_head_dim,
                                  float rope_theta, float eps) {
    if (T <= 0) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_qsa_pool_index_keys_paged_kernel");
    if (!pso) return;

    const int start_blk = pos_offset / compress_ratio;
    const int end_blk = (pos_offset + T) / compress_ratio;
    const int num_blocks = std::max(0, end_blk - start_blk);
    const int total_raw = (pos_offset & (compress_ratio - 1)) + T;

    const size_t chunk_bytes = static_cast<size_t>(total_raw) * idx_head_dim * sizeof(bf16_t);
    const size_t tail_bytes = 4ULL * static_cast<size_t>(idx_head_dim) * sizeof(bf16_t);

    MetalMemRange r[2] = {
        MetalMemRange::make(idx_k_chunk, chunk_bytes),
        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(pk_pool, pk_pool_bytes),
        MetalMemRange::make(idx_tail_out, tail_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 2, w, 2);
    if (!se) return;

    PoolIndexPagedArgs args{start_blk, num_blocks, total_raw, compress_ratio, idx_head_dim, rope_theta, eps};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, pk_pool, 0);
    set_buf(se.enc, idx_tail_out, 1);
    set_buf(se.enc, idx_k_chunk, 2);
    set_buf(se.enc, block_table, 3);
    set_buf(se.enc, ik_norm_sc, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_blocks + 1), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_indexer_select_paged(int32_t* sel_blocks_out, float* scores_scratch,
                                 const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                 const int32_t* block_table, int num_bt_pages,
                                 int T, int pos_offset, int max_blocks,
                                 int idx_q_heads, int idx_head_dim,
                                 int compress_ratio, int block_topk) {
    if (T <= 0 || max_blocks <= block_topk) return;
    auto* c = ctx();

    IndexerScoreArgs args{T, pos_offset, max_blocks, idx_q_heads, idx_head_dim, compress_ratio, block_topk};
    const size_t sc_bytes = static_cast<size_t>(T) * max_blocks * sizeof(float);

    {
        const auto& hlo = HloConfig::get();
        const bool use_idx_mpp = hlo.use_p5_idx_mpp && hlo.use_qsa_indexer_mma &&
                                 T >= 64 && max_blocks >= 4096 && idx_q_heads == 4 && idx_head_dim == 128;
        bool dispatched_mpp = false;
        if (use_idx_mpp) {
            const size_t pk_bytes = static_cast<size_t>(max_blocks) * 128ULL * sizeof(bf16_t);
            const size_t iq_bytes = static_cast<size_t>(T) * 4ULL * 128ULL * sizeof(bf16_t);
            auto pk_sc = c->ensure_private_scratch(2, pk_bytes);
            auto iq_sc = c->ensure_private_scratch(3, iq_bytes);
            const bool tile32 = (hlo.p5_idx_mpp_tile == 32);
            id<MTLComputePipelineState> pso_gpk = c->pipeline("qwen4_qsa_gather_pk_kernel");
            id<MTLComputePipelineState> pso_tiq = c->pipeline("qwen4_qsa_transpose_iq_kernel");
            id<MTLComputePipelineState> pso_mpp = c->pipeline(
                tile32 ? "qwen4_qsa_indexer_scores_mpp_32x64_kernel"
                       : "qwen4_qsa_indexer_scores_mpp_v2_kernel");
            if (pk_sc && iq_sc && pso_gpk && pso_tiq && pso_mpp) {
                // 1a. Gather paged pk_pool -> contiguous Private scratch pk_contig[max_blocks, 128]
                {
                    MetalMemRange r[2] = {
                        MetalMemRange::make(pk_pool, pk_pool_bytes),
                        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
                    };
                    MetalMemRange w[1] = {MetalMemRange::make(pk_sc.hazard_key, pk_bytes)};
                    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
                    if (!se) return;
                    [se.enc setComputePipelineState:pso_gpk];
                    [se.enc setBuffer:pk_sc.buf offset:0 atIndex:0];
                    set_buf(se.enc, pk_pool, 1);
                    set_buf(se.enc, block_table, 2);
                    [se.enc setBytes:&max_blocks length:sizeof(int) atIndex:3];
                    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(max_blocks), 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                // 1b. Transpose idx_q[T, 4, 128] -> idx_q_ht[4, T, 128] (runs concurrently with 1a!)
                {
                    MetalMemRange r[1] = {MetalMemRange::make(idx_q, iq_bytes)};
                    MetalMemRange w[1] = {MetalMemRange::make(iq_sc.hazard_key, iq_bytes)};
                    auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
                    if (!se) return;
                    [se.enc setComputePipelineState:pso_tiq];
                    [se.enc setBuffer:iq_sc.buf offset:0 atIndex:0];
                    set_buf(se.enc, idx_q, 1);
                    [se.enc setBytes:&T length:sizeof(int) atIndex:2];
                    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 4, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                // 1c. Zero-SRAM-C Metal 4 MPP matmul2d 4-head ReLU scores (7.57 TF!)
                {
                    struct MppIdxArgsHost {
                        int T, max_blocks, idx_q_heads, idx_head_dim;
                        float inv_sqrt_d;
                    } margs{T, max_blocks, idx_q_heads, idx_head_dim,
                            1.0f / std::sqrt(static_cast<float>(idx_head_dim))};
                    MetalMemRange r[2] = {
                        MetalMemRange::make(iq_sc.hazard_key, iq_bytes),
                        MetalMemRange::make(pk_sc.hazard_key, pk_bytes),
                    };
                    MetalMemRange w[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
                    auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
                    if (!se) return;
                    [se.enc setComputePipelineState:pso_mpp];
                    set_buf(se.enc, scores_scratch, 0);
                    [se.enc setBuffer:iq_sc.buf offset:0 atIndex:1];
                    [se.enc setBuffer:pk_sc.buf offset:0 atIndex:2];
                    [se.enc setBytes:&margs length:sizeof(margs) atIndex:3];
                    const NSUInteger gx = static_cast<NSUInteger>((max_blocks + 63) / 64);
                    const NSUInteger gy = tile32
                        ? static_cast<NSUInteger>((T + 31) / 32)
                        : static_cast<NSUInteger>((T + 63) / 64);
                    [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                HloCounters::get().p5_idx_mpp_hits.fetch_add(1, std::memory_order_relaxed);
                dispatched_mpp = true;
            }
        }
        if (!dispatched_mpp) {
            const bool use_idx_mma = hlo.use_qsa_indexer_mma &&
                                     T >= 16 && idx_q_heads == 4 && idx_head_dim == 128;
            const bool use_idx_regred = use_idx_mma && hlo.use_p4_idx_fast && hlo.use_p5_repack_gemm;
            const bool use_idx_p4 = use_idx_mma && hlo.use_p4_idx_fast;
            id<MTLComputePipelineState> pso_sc = c->pipeline(
                use_idx_regred ? "qwen4_qsa_indexer_scores_paged_regred_kernel"
                               : (use_idx_p4 ? "qwen4_qsa_indexer_scores_paged_mma_v2_kernel"
                                             : (use_idx_mma ? "qwen4_qsa_indexer_scores_paged_mma_kernel"
                                                            : "qwen4_qsa_indexer_scores_paged_kernel")));
            if (!pso_sc) return;
            if (use_idx_regred || use_idx_p4) HloCounters::get().p4_idx_fast_hits.fetch_add(1, std::memory_order_relaxed);
            else if (use_idx_mma) HloCounters::get().qsa_indexer_mma_hits.fetch_add(1, std::memory_order_relaxed);
            MetalMemRange r[3] = {
                MetalMemRange::make(idx_q, static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t)),
                MetalMemRange::make(pk_pool, pk_pool_bytes),
                MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
            };
            MetalMemRange w[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
            auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
            if (!se) return;
            [se.enc setComputePipelineState:pso_sc];
            set_buf(se.enc, scores_scratch, 0);
            set_buf(se.enc, idx_q, 1);
            set_buf(se.enc, pk_pool, 2);
            set_buf(se.enc, block_table, 3);
            [se.enc setBytes:&args length:sizeof(args) atIndex:4];
            const NSUInteger gx = static_cast<NSUInteger>((max_blocks + 63) / 64);
            const NSUInteger gy = use_idx_mma
                ? static_cast<NSUInteger>((T + 15) / 16)
                : static_cast<NSUInteger>(T);
            [se.enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    {
        const bool use_p4_topk = HloConfig::get().use_p4_idx_fast && block_topk == 512 && max_blocks > 512;
        const bool use_fast_topk = HloConfig::get().use_qsa_indexer_mma &&
                                   block_topk == 512 && max_blocks > 4096;
        id<MTLComputePipelineState> pso_tk = c->pipeline(
            use_p4_topk ? "qwen4_qsa_indexer_topk_p4_kernel"
                        : (use_fast_topk ? "qwen4_qsa_indexer_topk_fast_kernel" : "qwen4_qsa_indexer_topk_kernel"));
        if (!pso_tk) return;
        if (use_p4_topk) HloCounters::get().p4_idx_fast_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(sel_blocks_out, static_cast<size_t>(T) * block_topk * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_tk];
        set_buf(se.enc, sel_blocks_out, 0);
        set_buf(se.enc, scores_scratch, 1);
        [se.enc setBytes:&args length:sizeof(args) atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

void op_qsa_decode_attn_paged(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                              const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                              const int32_t* block_table, int num_bt_pages,
                              const int32_t* sel_blocks, int kv_len,
                              int n_q_heads, int n_kv_heads, int head_dim,
                              int compress_ratio, int block_topk, bool kv_is_q8) {
    auto* c = ctx();
    const bool use_dec_mma = kv_is_q8 && HloConfig::get().use_qsa_decode_mma &&
                             head_dim == 256 && n_kv_heads > 0 &&
                             (n_q_heads / n_kv_heads == 8) && (n_q_heads % n_kv_heads == 0);
    const bool use_sparse = (kv_len / compress_ratio) > block_topk;
    const int attended = use_sparse ? (block_topk * compress_ratio + (kv_len % compress_ratio)) : kv_len;
    const int num_splits = std::clamp((attended + 127) / 128, 1, 16);
    const auto slot = c->qsa_split_slot(c->next_split_slot());
    if (!slot) return;

    QsaDecodeArgs args{n_q_heads, n_kv_heads, head_dim, kv_len, num_splits,
                       use_sparse ? 1 : 0, block_topk, compress_ratio,
                       1.0f / std::sqrt(static_cast<float>(head_dim)), -1};
    const size_t q_bytes = static_cast<size_t>(n_q_heads) * head_dim * sizeof(bf16_t);

    {
        id<MTLComputePipelineState> pso_sp = c->pipeline(
            use_dec_mma
                ? "qwen4_qsa_decode_splitk_paged_multi_q8_mma_kernel"
                : (kv_is_q8 ? "qwen4_qsa_decode_splitk_paged_q8_kernel" : "qwen4_qsa_decode_splitk_paged_kernel"));
        if (!pso_sp) return;
        if (use_dec_mma) HloCounters::get().qsa_decode_mma_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[5] = {
            MetalMemRange::make(q_in, q_bytes),
            MetalMemRange::make(k_pool, kv_pool_bytes),
            MetalMemRange::make(v_pool, kv_pool_bytes),
            MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
            use_sparse ? MetalMemRange::make(sel_blocks, static_cast<size_t>(block_topk) * sizeof(int32_t)) : MetalMemRange{},
        };
        MetalMemRange w[2] = {
            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
        };
        auto se = c->acquire_encoder_concurrent(r, use_sparse ? 5 : 4, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sp];
        [se.enc setBuffer:slot.o_buf offset:slot.o_off atIndex:0];
        [se.enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:1];
        set_buf(se.enc, q_in, 2);
        set_buf(se.enc, k_pool, 3);
        set_buf(se.enc, v_pool, 4);
        set_buf(se.enc, block_table, 5);
        set_buf(se.enc, sel_blocks, 6);
        if (use_dec_mma) {
            QsaDecodeMultiArgs margs{};
            margs.W = 1;
            margs.n_q_heads = n_q_heads;
            margs.n_kv_heads = n_kv_heads;
            margs.head_dim = head_dim;
            margs.num_splits = num_splits;
            margs.block_topk = block_topk;
            margs.compress_ratio = compress_ratio;
            margs.bt_stride = num_bt_pages;
            margs.scale = args.scale;
            margs.kv_len[0] = kv_len;
            margs.use_sparse[0] = use_sparse ? 1 : 0;
            [se.enc setBytes:&margs length:sizeof(margs) atIndex:7];
        } else {
            [se.enc setBytes:&args length:sizeof(args) atIndex:7];
        }
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_splits),
                                                 static_cast<NSUInteger>(n_kv_heads), 1)
               threadsPerThreadgroup:MTLSizeMake(use_dec_mma ? 128 : 256, 1, 1)];
    }

    {
        id<MTLComputePipelineState> pso_rd = c->pipeline("qwen4_qsa_decode_reduce_kernel");
        if (!pso_rd) return;
        MetalMemRange r[3] = {
            MetalMemRange::make(slot.o_ptr, slot.o_bytes),
            MetalMemRange::make(slot.ml_ptr, slot.ml_bytes),
            MetalMemRange::make(gate_in, q_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_rd];
        set_buf(se.enc, out, 0);
        [se.enc setBuffer:slot.o_buf offset:slot.o_off atIndex:1];
        [se.enc setBuffer:slot.ml_buf offset:slot.ml_off atIndex:2];
        set_buf(se.enc, gate_in, 3);
        [se.enc setBytes:&args length:sizeof(args) atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_q_heads), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void op_qsa_prefill_attn_paged(bf16_t* out, const bf16_t* q_in, const bf16_t* gate_in,
                               const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                               const int32_t* block_table, int num_bt_pages,
                               const int32_t* sel_blocks, int T, int pos_offset,
                               int n_q_heads, int n_kv_heads, int head_dim,
                               int compress_ratio, int block_topk, bool has_sparse, bool kv_is_q8) {
    if (T <= 0) return;
    auto* c = ctx();
    const auto& hlo = HloConfig::get();
    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    QsaPrefillArgs args{T, pos_offset, n_q_heads, n_kv_heads, head_dim, block_topk,
                        compress_ratio, has_sparse ? 1 : 0,
                        1.0f / std::sqrt(static_cast<float>(head_dim))};

    // Pass 5 HLO Hybrid BF16-MMA QSA Prefill:
    //   - Pure dense (!has_sparse || max_complete_blocks <= block_topk): MQ4 (BM_Q=4, 12.3 KiB SRAM -> ~2x faster!)
    //   - Sparse (pos >= 2048): Single-Query P5 (ZERO union bloat, ZERO myDiag 8x FP32 MMA/tile, ZERO sC epilogue!)
    const bool pure_dense = (!has_sparse) || (((pos_offset + T) / compress_ratio) <= block_topk);
    const bool use_mq4 = kv_is_q8 && pure_dense && hlo.use_p5_qsa_mq && hlo.use_qsa_prefill_mma &&
                         T >= 4 && head_dim == 256 && compress_ratio == 4 && block_topk == 512 &&
                         n_kv_heads > 0 && (n_q_heads / n_kv_heads == 8) && (n_q_heads % n_kv_heads == 0);
    if (use_mq4) {
        const int num_groups = (T + 3) / 4;
        const size_t entries_bytes = static_cast<size_t>(num_groups) * 4ULL * static_cast<size_t>(block_topk) * sizeof(uint32_t);
        const size_t counts_off = (entries_bytes + 255ULL) & ~255ULL;
        const size_t counts_bytes = static_cast<size_t>(num_groups) * sizeof(int32_t);
        const size_t total_union = counts_off + counts_bytes;
        auto scratch = c->ensure_private_scratch(1, total_union);
        id<MTLComputePipelineState> pso_u4 = c->pipeline("qwen4_qsa_block_union4_kernel");
        id<MTLComputePipelineState> pso_mq = c->pipeline("qwen4_qsa_prefill_mq4_paged_q8_mma_kernel");
        if (scratch && pso_u4 && pso_mq) {
            HloCounters::get().p5_qsa_mq_hits.fetch_add(1, std::memory_order_relaxed);
            if (has_sparse) {
                MetalMemRange r[1] = {
                    MetalMemRange::make(sel_blocks, static_cast<size_t>(T) * block_topk * sizeof(int32_t)),
                };
                MetalMemRange w[1] = {MetalMemRange::make(scratch.hazard_key, total_union)};
                auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
                if (!se) return;
                [se.enc setComputePipelineState:pso_u4];
                [se.enc setBuffer:scratch.buf offset:0 atIndex:0];
                [se.enc setBuffer:scratch.buf offset:counts_off atIndex:1];
                set_buf(se.enc, sel_blocks, 2);
                [se.enc setBytes:&args length:sizeof(args) atIndex:3];
                [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_groups), 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            {
                MetalMemRange r[6] = {
                    MetalMemRange::make(q_in, q_bytes),
                    MetalMemRange::make(gate_in, q_bytes),
                    MetalMemRange::make(k_pool, kv_pool_bytes),
                    MetalMemRange::make(v_pool, kv_pool_bytes),
                    MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
                    has_sparse ? MetalMemRange::make(scratch.hazard_key, total_union) : MetalMemRange{},
                };
                MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
                auto se = c->acquire_encoder_concurrent(r, has_sparse ? 6 : 5, w, 1);
                if (!se) return;
                [se.enc setComputePipelineState:pso_mq];
                set_buf(se.enc, out, 0);
                set_buf(se.enc, q_in, 1);
                set_buf(se.enc, gate_in, 2);
                set_buf(se.enc, k_pool, 3);
                set_buf(se.enc, v_pool, 4);
                set_buf(se.enc, block_table, 5);
                [se.enc setBuffer:scratch.buf offset:0 atIndex:6];
                [se.enc setBuffer:scratch.buf offset:counts_off atIndex:7];
                [se.enc setBytes:&args length:sizeof(args) atIndex:8];
                [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_kv_heads),
                                                         static_cast<NSUInteger>(num_groups), 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            return;
        }
    }

    const bool use_pf_mma = kv_is_q8 && hlo.use_qsa_prefill_mma &&
                            head_dim == 256 && n_kv_heads > 0 && (n_q_heads / n_kv_heads == 8) && (n_q_heads % n_kv_heads == 0);
    id<MTLComputePipelineState> pso = c->pipeline(
        use_pf_mma ? "qwen4_qsa_prefill_flash_paged_q8_mma_kernel"
                   : (kv_is_q8 ? "qwen4_qsa_prefill_flash_paged_q8_kernel" : "qwen4_qsa_prefill_flash_paged_kernel"));
    if (!pso) return;
    if (use_pf_mma) HloCounters::get().qsa_prefill_mma_hits.fetch_add(1, std::memory_order_relaxed);

    MetalMemRange r[6] = {
        MetalMemRange::make(q_in, q_bytes),
        MetalMemRange::make(gate_in, q_bytes),
        MetalMemRange::make(k_pool, kv_pool_bytes),
        MetalMemRange::make(v_pool, kv_pool_bytes),
        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
        has_sparse ? MetalMemRange::make(sel_blocks, static_cast<size_t>(T) * block_topk * sizeof(int32_t)) : MetalMemRange{},
    };
    MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
    auto se = c->acquire_encoder_concurrent(r, has_sparse ? 6 : 5, w, 1);
    if (!se) return;

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, out, 0);
    set_buf(se.enc, q_in, 1);
    set_buf(se.enc, gate_in, 2);
    set_buf(se.enc, k_pool, 3);
    set_buf(se.enc, v_pool, 4);
    set_buf(se.enc, block_table, 5);
    set_buf(se.enc, sel_blocks, 6);
    [se.enc setBytes:&args length:sizeof(args) atIndex:7];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_kv_heads), static_cast<NSUInteger>(T), 1)
           threadsPerThreadgroup:MTLSizeMake(use_pf_mma ? 128 : 256, 1, 1)];
}

// =============================================================================
// Single-Dispatch Multi-Stream (W = 1..8) Decode Ops
// =============================================================================

void op_ple_dilated_conv_add_multi(bf16_t* hidden_io, bf16_t* const* conv_states, int W,
                                   const bf16_t* gated_val, const bf16_t* normed_conv,
                                   const bf16_t* conv_w, int C, int K, int dilation) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_multi_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t io_bytes = static_cast<size_t>(W) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);

    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(hidden_io, io_bytes);
    r[1] = MetalMemRange::make(gated_val, io_bytes);
    r[2] = MetalMemRange::make(normed_conv, io_bytes);
    w[0] = MetalMemRange::make(hidden_io, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    PleConvMultiArgs args{W, C, K, dilation, state_len};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, gated_val, 1);
    set_buf(se.enc, normed_conv, 2);
    set_buf(se.enc, conv_w, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu_multi(bf16_t* conv_out, bf16_t* const* conv_states, int W,
                            const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_multi_kernel");
    if (!pso) return;

    const size_t io_bytes = static_cast<size_t>(W) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    MetalMemRange r[9];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(mixed_qkv, io_bytes);
    w[0] = MetalMemRange::make(conv_out, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 1 + W, w, 1 + W);
    if (!se) return;

    GdnMultiArgs args{W, 0, 0, 0, 0, C, K};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, mixed_qkv, 1);
    set_buf(se.enc, conv_w, 2);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(3 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:11];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_recurrence_multi(bf16_t* y_out, float* const* ssm_states, int W,
                             const bf16_t* conv_out, const float* g_in, const float* beta_in,
                             int Hk, int Dk, int Hv, int Dv) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_recurrence_multi_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);
    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(conv_out, static_cast<size_t>(W) * C * sizeof(bf16_t));
    r[1] = MetalMemRange::make(g_in, static_cast<size_t>(W) * Hv * sizeof(float));
    r[2] = MetalMemRange::make(beta_in, static_cast<size_t>(W) * Hv * sizeof(float));
    w[0] = MetalMemRange::make(y_out, static_cast<size_t>(W) * Hv * Dv * sizeof(bf16_t));
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    GdnMultiArgs args{W, Hk, Dk, Hv, Dv, C, 4};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, conv_out, 1);
    set_buf(se.enc, g_in, 2);
    set_buf(se.enc, beta_in, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? ssm_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W), gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void op_ple_dilated_conv_add_multi_verify2(bf16_t* hidden_io, bf16_t* const* conv_states, int W,
                                           const bf16_t* gated_val, const bf16_t* normed_conv,
                                           const bf16_t* conv_w, int C, int K, int dilation) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_multi_verify2_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t io_bytes = static_cast<size_t>(2 * W) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);
    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(hidden_io, io_bytes);
    r[1] = MetalMemRange::make(gated_val, io_bytes);
    r[2] = MetalMemRange::make(normed_conv, io_bytes);
    w[0] = MetalMemRange::make(hidden_io, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    PleConvMultiArgs args{W, C, K, dilation, state_len};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, gated_val, 1);
    set_buf(se.enc, normed_conv, 2);
    set_buf(se.enc, conv_w, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu_multi_verify2(bf16_t* conv_out, bf16_t* const* conv_states, int W,
                                    const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_multi_verify2_kernel");
    if (!pso) return;

    const size_t io_bytes = static_cast<size_t>(2 * W) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    MetalMemRange r[9];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(mixed_qkv, io_bytes);
    w[0] = MetalMemRange::make(conv_out, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 1 + W, w, 1 + W);
    if (!se) return;

    GdnMultiArgs args{W, 0, 0, 0, 0, C, K};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, mixed_qkv, 1);
    set_buf(se.enc, conv_w, 2);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(3 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:11];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_recurrence_multi_verify2(bf16_t* y_out, float* const* ssm_states, int W,
                                     const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                     int Hk, int Dk, int Hv, int Dv) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_recurrence_multi_verify2_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);
    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(conv_out, static_cast<size_t>(2 * W) * C * sizeof(bf16_t));
    r[1] = MetalMemRange::make(g_in, static_cast<size_t>(2 * W) * Hv * sizeof(float));
    r[2] = MetalMemRange::make(beta_in, static_cast<size_t>(2 * W) * Hv * sizeof(float));
    w[0] = MetalMemRange::make(y_out, static_cast<size_t>(2 * W) * Hv * Dv * sizeof(bf16_t));
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    GdnMultiArgs args{W, Hk, Dk, Hv, Dv, C, 4};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, conv_out, 1);
    set_buf(se.enc, g_in, 2);
    set_buf(se.enc, beta_in, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? ssm_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W), gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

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
                                 float rope_theta, float eps, bool kv_is_q8) {
    if (W <= 0 || W > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline(
        kv_is_q8 ? "qwen4_qsa_qkv_prep_paged_multi_q8_kernel" : "qwen4_qsa_qkv_prep_paged_multi_kernel");
    if (!pso) return;

    const size_t q_bytes = static_cast<size_t>(W) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t kv_in_bytes = static_cast<size_t>(W) * n_kv_heads * head_dim * sizeof(bf16_t);
    const size_t iq_bytes = static_cast<size_t>(W) * idx_q_heads * idx_head_dim * sizeof(bf16_t);
    const size_t tail_bytes = 4ULL * static_cast<size_t>(idx_head_dim) * sizeof(bf16_t);

    MetalMemRange r[13];
    MetalMemRange w[14];
    r[0] = MetalMemRange::make(q_proj_in, 2 * q_bytes);
    r[1] = MetalMemRange::make(k_proj_in, kv_in_bytes);
    r[2] = MetalMemRange::make(v_proj_in, kv_in_bytes);
    r[3] = MetalMemRange::make(idx_qk_in, static_cast<size_t>(W) * (idx_q_heads + 1) * idx_head_dim * sizeof(bf16_t));
    r[4] = MetalMemRange::make(bt_multi, static_cast<size_t>(W) * bt_stride * sizeof(int32_t));
    w[0] = MetalMemRange::make(q_out, q_bytes);
    w[1] = MetalMemRange::make(gate_out, q_bytes);
    w[2] = MetalMemRange::make(k_pool, kv_pool_bytes);
    w[3] = MetalMemRange::make(v_pool, kv_pool_bytes);
    w[4] = MetalMemRange::make(pk_pool, pk_pool_bytes);
    w[5] = MetalMemRange::make(idx_q_out, iq_bytes);
    for (int s = 0; s < W; ++s) {
        r[5 + s] = MetalMemRange::make(idx_tails[s], tail_bytes);
        w[6 + s] = MetalMemRange::make(idx_tails[s], tail_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 5 + W, w, 6 + W);
    if (!se) return;

    QsaPrepMultiArgs args{};
    args.W = W;
    args.n_q_heads = n_q_heads;
    args.n_kv_heads = n_kv_heads;
    args.head_dim = head_dim;
    args.rotary_dim = rotary_dim;
    args.idx_q_heads = idx_q_heads;
    args.idx_head_dim = idx_head_dim;
    args.bt_stride = bt_stride;
    args.rope_theta = rope_theta;
    args.eps = eps;
    for (int s = 0; s < W; ++s) args.pos[s] = pos_arr[s];

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, q_out, 0);
    set_buf(se.enc, gate_out, 1);
    set_buf(se.enc, k_pool, 2);
    set_buf(se.enc, v_pool, 3);
    set_buf(se.enc, pk_pool, 4);
    set_buf(se.enc, idx_q_out, 5);
    set_buf(se.enc, bt_multi, 6);
    set_buf(se.enc, q_proj_in, 7);
    set_buf(se.enc, k_proj_in, 8);
    set_buf(se.enc, v_proj_in, 9);
    set_buf(se.enc, idx_qk_in, 10);
    set_buf(se.enc, q_norm_sc, 11);
    set_buf(se.enc, k_norm_sc, 12);
    set_buf(se.enc, iq_norm_sc, 13);
    set_buf(se.enc, ik_norm_sc, 14);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? idx_tails[s] : nullptr, static_cast<NSUInteger>(15 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:23];
    const NSUInteger gx = static_cast<NSUInteger>(n_q_heads + n_kv_heads + idx_q_heads + 1);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_indexer_select_paged_multi(int32_t* sel_multi_out, float* scores_scratch, int score_stride,
                                       const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                       const int32_t* bt_multi, int bt_stride,
                                       const int* complete_blocks_arr, const int* use_sparse_arr, int W,
                                       int idx_q_heads, int idx_head_dim,
                                       int compress_ratio, int block_topk) {
    if (W <= 0 || W > 16) return;
    int max_blk = 0;
    bool any_sparse = false;
    IndexerMultiArgs args{};
    args.W = W;
    args.bt_stride = bt_stride;
    args.score_stride = score_stride;
    args.idx_q_heads = idx_q_heads;
    args.idx_head_dim = idx_head_dim;
    args.compress_ratio = compress_ratio;
    args.block_topk = block_topk;
    for (int s = 0; s < W; ++s) {
        args.complete_blocks[s] = complete_blocks_arr[s];
        args.use_sparse[s] = use_sparse_arr[s];
        if (use_sparse_arr[s]) {
            any_sparse = true;
            max_blk = std::max(max_blk, complete_blocks_arr[s]);
        }
    }
    if (!any_sparse || max_blk <= block_topk) return;
    args.max_blocks = max_blk;

    auto* c = ctx();
    const size_t sc_bytes = static_cast<size_t>(W) * score_stride * sizeof(float);
    {
        id<MTLComputePipelineState> pso_sc = c->pipeline("qwen4_qsa_indexer_scores_paged_multi_kernel");
        if (!pso_sc) return;
        MetalMemRange r[3] = {
            MetalMemRange::make(idx_q, static_cast<size_t>(W) * idx_q_heads * idx_head_dim * sizeof(bf16_t)),
            MetalMemRange::make(pk_pool, pk_pool_bytes),
            MetalMemRange::make(bt_multi, static_cast<size_t>(W) * bt_stride * sizeof(int32_t)),
        };
        MetalMemRange w[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sc];
        set_buf(se.enc, scores_scratch, 0);
        set_buf(se.enc, idx_q, 1);
        set_buf(se.enc, pk_pool, 2);
        set_buf(se.enc, bt_multi, 3);
        [se.enc setBytes:&args length:sizeof(args) atIndex:4];
        const NSUInteger gx = static_cast<NSUInteger>((max_blk + 63) / 64);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    {
        const bool use_p4_topk = HloConfig::get().use_p4_idx_fast && block_topk == 512 && max_blk > 512;
        const bool use_fast_topk = HloConfig::get().use_qsa_indexer_mma &&
                                   block_topk == 512 && max_blk > 4096;
        id<MTLComputePipelineState> pso_tk = c->pipeline(
            use_p4_topk ? "qwen4_qsa_indexer_topk_multi_p4_kernel"
                        : (use_fast_topk ? "qwen4_qsa_indexer_topk_multi_fast_kernel" : "qwen4_qsa_indexer_topk_multi_kernel"));
        if (!pso_tk) return;
        if (use_p4_topk) HloCounters::get().p4_idx_fast_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(sel_multi_out, static_cast<size_t>(W) * block_topk * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_tk];
        set_buf(se.enc, sel_multi_out, 0);
        set_buf(se.enc, scores_scratch, 1);
        [se.enc setBytes:&args length:sizeof(args) atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

void op_qsa_decode_attn_paged_multi(bf16_t* out, float* part_o_scratch, float* part_ml_scratch,
                                    const bf16_t* q_in, const bf16_t* gate_in,
                                    const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                                    const int32_t* bt_multi, int bt_stride,
                                    const int32_t* sel_multi,
                                    const int* kv_len_arr, const int* use_sparse_arr, int W,
                                    int n_q_heads, int n_kv_heads, int head_dim,
                                    int compress_ratio, int block_topk, bool kv_is_q8) {
    if (W <= 0 || W > 16) return;
    auto* c = ctx();

    int max_attended = 1;
    bool any_sparse = false;
    QsaDecodeMultiArgs args{};
    args.W = W;
    args.n_q_heads = n_q_heads;
    args.n_kv_heads = n_kv_heads;
    args.head_dim = head_dim;
    args.block_topk = block_topk;
    args.compress_ratio = compress_ratio;
    args.bt_stride = bt_stride;
    args.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int s = 0; s < W; ++s) {
        args.kv_len[s] = kv_len_arr[s];
        args.use_sparse[s] = use_sparse_arr[s];
        if (use_sparse_arr[s]) any_sparse = true;
        const int att = use_sparse_arr[s]
            ? (block_topk * compress_ratio + (kv_len_arr[s] % compress_ratio))
            : kv_len_arr[s];
        max_attended = std::max(max_attended, att);
    }
    const int num_splits = std::clamp((max_attended + 127) / 128, 1, 16);
    args.num_splits = num_splits;

    const size_t q_bytes = static_cast<size_t>(W) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t po_bytes = static_cast<size_t>(W) * n_q_heads * num_splits * head_dim * sizeof(float);
    const size_t pml_bytes = static_cast<size_t>(W) * n_q_heads * num_splits * 2ULL * sizeof(float);

    {
        const bool use_dec_mma = kv_is_q8 && HloConfig::get().use_qsa_decode_mma &&
                                 head_dim == 256 && n_kv_heads > 0 && (n_q_heads / n_kv_heads == 8) && (n_q_heads % n_kv_heads == 0);
        id<MTLComputePipelineState> pso_sp = c->pipeline(
            use_dec_mma
                ? "qwen4_qsa_decode_splitk_paged_multi_q8_mma_kernel"
                : (kv_is_q8 ? "qwen4_qsa_decode_splitk_paged_multi_q8_kernel" : "qwen4_qsa_decode_splitk_paged_multi_kernel"));
        if (!pso_sp) return;
        if (use_dec_mma) HloCounters::get().qsa_decode_mma_hits.fetch_add(1, std::memory_order_relaxed);
        const size_t bt_bytes = (bt_stride > 0)
            ? (static_cast<size_t>(W) * bt_stride * sizeof(int32_t))
            : sizeof(int32_t);
        MetalMemRange r[5] = {
            MetalMemRange::make(q_in, q_bytes),
            MetalMemRange::make(k_pool, kv_pool_bytes),
            MetalMemRange::make(v_pool, kv_pool_bytes),
            MetalMemRange::make(bt_multi, bt_bytes),
            any_sparse ? MetalMemRange::make(sel_multi, static_cast<size_t>(W) * block_topk * sizeof(int32_t)) : MetalMemRange{},
        };
        MetalMemRange w[2] = {
            MetalMemRange::make(part_o_scratch, po_bytes),
            MetalMemRange::make(part_ml_scratch, pml_bytes),
        };
        auto se = c->acquire_encoder_concurrent(r, any_sparse ? 5 : 4, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sp];
        set_buf(se.enc, part_o_scratch, 0);
        set_buf(se.enc, part_ml_scratch, 1);
        set_buf(se.enc, q_in, 2);
        set_buf(se.enc, k_pool, 3);
        set_buf(se.enc, v_pool, 4);
        set_buf(se.enc, bt_multi, 5);
        set_buf(se.enc, sel_multi, 6);
        [se.enc setBytes:&args length:sizeof(args) atIndex:7];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_splits),
                                                 static_cast<NSUInteger>(n_kv_heads),
                                                 static_cast<NSUInteger>(W))
               threadsPerThreadgroup:MTLSizeMake(use_dec_mma ? 128 : 256, 1, 1)];
    }

    {
        id<MTLComputePipelineState> pso_rd = c->pipeline("qwen4_qsa_decode_reduce_multi_kernel");
        if (!pso_rd) return;
        MetalMemRange r[3] = {
            MetalMemRange::make(part_o_scratch, po_bytes),
            MetalMemRange::make(part_ml_scratch, pml_bytes),
            MetalMemRange::make(gate_in, q_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_rd];
        set_buf(se.enc, out, 0);
        set_buf(se.enc, part_o_scratch, 1);
        set_buf(se.enc, part_ml_scratch, 2);
        set_buf(se.enc, gate_in, 3);
        [se.enc setBytes:&args length:sizeof(args) atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_q_heads),
                                                 static_cast<NSUInteger>(W), 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

// =============================================================================
// Round 2: Tree-Verify PLE/GDN/QSA & Multi-Stream Verify-K PLE/GDN Ops
// =============================================================================

void op_ple_dilated_conv_add_tree(bf16_t* hidden_io, bf16_t* conv_state_io,
                                  const bf16_t* gated_val, const bf16_t* normed_conv,
                                  const bf16_t* conv_w, int T, const int* parent,
                                  int C, int K, int dilation) {
    if (T <= 0 || T > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_tree_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t io_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);
    MetalMemRange r[4] = {
        MetalMemRange::make(hidden_io, io_bytes),
        MetalMemRange::make(conv_state_io, st_bytes),
        MetalMemRange::make(gated_val, io_bytes),
        MetalMemRange::make(normed_conv, io_bytes),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(hidden_io, io_bytes),
        MetalMemRange::make(conv_state_io, st_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    PleConvTreeArgs args{};
    args.T = T; args.C = C; args.K = K; args.dilation = dilation; args.state_len = state_len;
    for (int i = 0; i < T; ++i) args.parent[i] = parent[i];
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, gated_val, 2);
    set_buf(se.enc, normed_conv, 3);
    set_buf(se.enc, conv_w, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu_tree(bf16_t* conv_out, bf16_t* conv_state_io,
                           const bf16_t* mixed_qkv, const bf16_t* conv_w,
                           int T, const int* parent, int C, int K) {
    if (T <= 0 || T > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_tree_kernel");
    if (!pso) return;

    const size_t io_bytes = static_cast<size_t>(T) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    MetalMemRange r[2] = {
        MetalMemRange::make(mixed_qkv, io_bytes),
        MetalMemRange::make(conv_state_io, st_bytes),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(conv_out, io_bytes),
        MetalMemRange::make(conv_state_io, st_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 2, w, 2);
    if (!se) return;

    GdnTreeArgs args{};
    args.T = T; args.C = C; args.K = K;
    for (int i = 0; i < T; ++i) args.parent[i] = parent[i];
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, conv_state_io, 1);
    set_buf(se.enc, mixed_qkv, 2);
    set_buf(se.enc, conv_w, 3);
    [se.enc setBytes:&args length:sizeof(args) atIndex:4];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_recurrence_tree(bf16_t* y_out, float* state_io,
                            const bf16_t* conv_out, const float* g_in, const float* beta_in,
                            int T, const int* parent, int Hk, int Dk, int Hv, int Dv) {
    if (T <= 0 || T > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_recurrence_tree_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);
    MetalMemRange r[4] = {
        MetalMemRange::make(state_io, st_bytes),
        MetalMemRange::make(conv_out, static_cast<size_t>(T) * C * sizeof(bf16_t)),
        MetalMemRange::make(g_in, static_cast<size_t>(T) * Hv * sizeof(float)),
        MetalMemRange::make(beta_in, static_cast<size_t>(T) * Hv * sizeof(float)),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(y_out, static_cast<size_t>(T) * Hv * Dv * sizeof(bf16_t)),
        MetalMemRange::make(state_io, st_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 4, w, 2);
    if (!se) return;

    GdnTreeArgs args{};
    args.T = T; args.Hk = Hk; args.Dk = Dk; args.Hv = Hv; args.Dv = Dv; args.C = C; args.K = 4;
    for (int i = 0; i < T; ++i) args.parent[i] = parent[i];
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, state_io, 1);
    set_buf(se.enc, conv_out, 2);
    set_buf(se.enc, g_in, 3);
    set_buf(se.enc, beta_in, 4);
    [se.enc setBytes:&args length:sizeof(args) atIndex:5];
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(1, gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void op_ple_dilated_conv_add_multi_verify_k(bf16_t* hidden_io, bf16_t* const* conv_states,
                                            int W, int T_per,
                                            const bf16_t* gated_val, const bf16_t* normed_conv,
                                            const bf16_t* conv_w, int C, int K, int dilation) {
    if (W <= 0 || W > 8 || T_per <= 0 || W * T_per > 16) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_ple_dilated_conv_add_multi_verify_k_kernel");
    if (!pso) return;

    const int state_len = (K - 1) * dilation;
    const size_t io_bytes = static_cast<size_t>(W * T_per) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(state_len) * C * sizeof(bf16_t);
    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(hidden_io, io_bytes);
    r[1] = MetalMemRange::make(gated_val, io_bytes);
    r[2] = MetalMemRange::make(normed_conv, io_bytes);
    w[0] = MetalMemRange::make(hidden_io, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    PleConvMultiKArgs args{W, T_per, C, K, dilation, state_len};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, hidden_io, 0);
    set_buf(se.enc, gated_val, 1);
    set_buf(se.enc, normed_conv, 2);
    set_buf(se.enc, conv_w, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_conv_silu_multi_verify_k(bf16_t* conv_out, bf16_t* const* conv_states,
                                     int W, int T_per,
                                     const bf16_t* mixed_qkv, const bf16_t* conv_w, int C, int K) {
    if (W <= 0 || W > 8 || T_per <= 0 || W * T_per > 16) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_conv_silu_multi_verify_k_kernel");
    if (!pso) return;

    const size_t io_bytes = static_cast<size_t>(W * T_per) * C * sizeof(bf16_t);
    const size_t st_bytes = static_cast<size_t>(K - 1) * C * sizeof(bf16_t);
    MetalMemRange r[9];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(mixed_qkv, io_bytes);
    w[0] = MetalMemRange::make(conv_out, io_bytes);
    for (int s = 0; s < W; ++s) {
        r[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(conv_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 1 + W, w, 1 + W);
    if (!se) return;

    GdnMultiKArgs args{W, T_per, 0, 0, 0, 0, C, K};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, conv_out, 0);
    set_buf(se.enc, mixed_qkv, 1);
    set_buf(se.enc, conv_w, 2);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? conv_states[s] : nullptr, static_cast<NSUInteger>(3 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:11];
    const NSUInteger gx = static_cast<NSUInteger>((C + 255) / 256);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(W), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void op_gdn_recurrence_multi_verify_k(bf16_t* y_out, float* const* ssm_states,
                                      int W, int T_per,
                                      const bf16_t* conv_out, const float* g_in, const float* beta_in,
                                      int Hk, int Dk, int Hv, int Dv) {
    if (W <= 0 || W > 8 || T_per <= 0 || W * T_per > 16) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline("qwen4_gdn_recurrence_multi_verify_k_kernel");
    if (!pso) return;

    const int C = 2 * Hk * Dk + Hv * Dv;
    const int M = W * T_per;
    const size_t st_bytes = static_cast<size_t>(Hv) * Dv * Dk * sizeof(float);
    MetalMemRange r[11];
    MetalMemRange w[9];
    r[0] = MetalMemRange::make(conv_out, static_cast<size_t>(M) * C * sizeof(bf16_t));
    r[1] = MetalMemRange::make(g_in, static_cast<size_t>(M) * Hv * sizeof(float));
    r[2] = MetalMemRange::make(beta_in, static_cast<size_t>(M) * Hv * sizeof(float));
    w[0] = MetalMemRange::make(y_out, static_cast<size_t>(M) * Hv * Dv * sizeof(bf16_t));
    for (int s = 0; s < W; ++s) {
        r[3 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
        w[1 + s] = MetalMemRange::make(ssm_states[s], st_bytes);
    }
    auto se = c->acquire_encoder_concurrent(r, 3 + W, w, 1 + W);
    if (!se) return;

    GdnMultiKArgs args{W, T_per, Hk, Dk, Hv, Dv, C, 4};
    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, y_out, 0);
    set_buf(se.enc, conv_out, 1);
    set_buf(se.enc, g_in, 2);
    set_buf(se.enc, beta_in, 3);
    for (int s = 0; s < 8; ++s) {
        set_buf(se.enc, (s < W) ? ssm_states[s] : nullptr, static_cast<NSUInteger>(4 + s));
    }
    [se.enc setBytes:&args length:sizeof(args) atIndex:12];
    const NSUInteger gy = static_cast<NSUInteger>((Dv + 31) / 32);
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W), gy, static_cast<NSUInteger>(Hv))
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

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
                                float rope_theta, float eps, bool kv_is_q8) {
    if (T <= 0 || T > 8) return;
    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline(
        kv_is_q8 ? "qwen4_qsa_qkv_prep_paged_tree_q8_kernel" : "qwen4_qsa_qkv_prep_paged_tree_kernel");
    if (!pso) return;

    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t kv_in_bytes = static_cast<size_t>(T) * n_kv_heads * head_dim * sizeof(bf16_t);
    const size_t iq_bytes = static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t);
    const size_t ik_tree_bytes = static_cast<size_t>(T) * idx_head_dim * sizeof(bf16_t);

    MetalMemRange r[5] = {
        MetalMemRange::make(q_proj_in, 2 * q_bytes),
        MetalMemRange::make(k_proj_in, kv_in_bytes),
        MetalMemRange::make(v_proj_in, kv_in_bytes),
        MetalMemRange::make(idx_qk_in, static_cast<size_t>(T) * (idx_q_heads + 1) * idx_head_dim * sizeof(bf16_t)),
        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
    };
    MetalMemRange w[6] = {
        MetalMemRange::make(q_out, q_bytes),
        MetalMemRange::make(gate_out, q_bytes),
        MetalMemRange::make(k_pool, kv_pool_bytes),
        MetalMemRange::make(v_pool, kv_pool_bytes),
        MetalMemRange::make(idx_q_out, iq_bytes),
        MetalMemRange::make(idx_k_tree, ik_tree_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 5, w, 6);
    if (!se) return;

    QsaPrepTreeArgs args{};
    args.T = T; args.pos0 = pos0;
    args.n_q_heads = n_q_heads; args.n_kv_heads = n_kv_heads;
    args.head_dim = head_dim; args.rotary_dim = rotary_dim;
    args.idx_q_heads = idx_q_heads; args.idx_head_dim = idx_head_dim;
    args.rope_theta = rope_theta; args.eps = eps;
    for (int i = 0; i < T; ++i) args.depth[i] = depth[i];

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, q_out, 0);
    set_buf(se.enc, gate_out, 1);
    set_buf(se.enc, k_pool, 2);
    set_buf(se.enc, v_pool, 3);
    set_buf(se.enc, idx_q_out, 4);
    set_buf(se.enc, idx_k_tree, 5);
    set_buf(se.enc, block_table, 6);
    set_buf(se.enc, q_proj_in, 7);
    set_buf(se.enc, k_proj_in, 8);
    set_buf(se.enc, v_proj_in, 9);
    set_buf(se.enc, idx_qk_in, 10);
    set_buf(se.enc, q_norm_sc, 11);
    set_buf(se.enc, k_norm_sc, 12);
    set_buf(se.enc, iq_norm_sc, 13);
    [se.enc setBytes:&args length:sizeof(args) atIndex:14];
    const NSUInteger gx = static_cast<NSUInteger>(n_q_heads + n_kv_heads + idx_q_heads + 1);
    [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void op_qsa_indexer_select_paged_tree(int32_t* sel_multi_out, float* scores_scratch, int score_stride,
                                      bf16_t* pk_new_scratch,
                                      const bf16_t* idx_q, const bf16_t* pk_pool, size_t pk_pool_bytes,
                                      const bf16_t* idx_tail, const bf16_t* idx_k_tree,
                                      const float* ik_norm_sc,
                                      const int32_t* block_table, int num_bt_pages,
                                      int T, int pos0, const int* depth, const int (*tree_anc_slots)[4],
                                      int idx_q_heads, int idx_head_dim,
                                      int compress_ratio, int block_topk,
                                      float rope_theta, float eps) {
    if (T <= 0 || T > 8) return;
    const int base_blk = pos0 / compress_ratio;
    int max_blk = 0;
    bool any_sparse = false;
    bool any_new_blk = false;
    QsaTreeIndexerArgs sargs{};
    sargs.T = T;
    sargs.base_complete_blocks = base_blk;
    sargs.score_stride = score_stride;
    sargs.idx_q_heads = idx_q_heads;
    sargs.idx_head_dim = idx_head_dim;
    IndexerMultiArgs tkargs{};
    tkargs.W = T;
    tkargs.bt_stride = 0;
    tkargs.score_stride = score_stride;
    tkargs.idx_q_heads = idx_q_heads;
    tkargs.idx_head_dim = idx_head_dim;
    tkargs.compress_ratio = compress_ratio;
    tkargs.block_topk = block_topk;
    for (int t = 0; t < T; ++t) {
        const int cb = (pos0 + depth[t] + 1) / compress_ratio;
        const int sp = (cb > block_topk) ? 1 : 0;
        sargs.complete_blocks[t] = cb;
        sargs.use_sparse[t] = sp;
        tkargs.complete_blocks[t] = cb;
        tkargs.use_sparse[t] = sp;
        if (sp) {
            any_sparse = true;
            max_blk = std::max(max_blk, cb);
            if (cb > base_blk) any_new_blk = true;
        }
    }
    if (!any_sparse || max_blk <= block_topk) return;
    sargs.max_blocks = max_blk;
    tkargs.max_blocks = max_blk;

    auto* c = ctx();
    const size_t pk_new_bytes = static_cast<size_t>(T) * idx_head_dim * sizeof(bf16_t);
    const size_t sc_bytes = static_cast<size_t>(T) * score_stride * sizeof(float);

    if (any_new_blk) {
        id<MTLComputePipelineState> pso_nb = c->pipeline("qwen4_qsa_pool_tree_newblk_kernel");
        if (!pso_nb) return;
        MetalMemRange r[2] = {
            MetalMemRange::make(idx_tail, 4ULL * static_cast<size_t>(idx_head_dim) * sizeof(bf16_t)),
            MetalMemRange::make(idx_k_tree, static_cast<size_t>(T) * idx_head_dim * sizeof(bf16_t)),
        };
        MetalMemRange w[1] = {MetalMemRange::make(pk_new_scratch, pk_new_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 2, w, 1);
        if (!se) return;
        QsaTreePoolNewBlkArgs nargs{};
        nargs.T = T; nargs.pos0 = pos0; nargs.compress_ratio = compress_ratio;
        nargs.idx_head_dim = idx_head_dim; nargs.rope_theta = rope_theta; nargs.eps = eps;
        for (int t = 0; t < T; ++t) {
            nargs.depth[t] = depth[t];
            for (int d = 0; d < 4; ++d) nargs.tree_anc_slots[t][d] = tree_anc_slots[t][d];
        }
        [se.enc setComputePipelineState:pso_nb];
        set_buf(se.enc, pk_new_scratch, 0);
        set_buf(se.enc, idx_tail, 1);
        set_buf(se.enc, idx_k_tree, 2);
        set_buf(se.enc, ik_norm_sc, 3);
        [se.enc setBytes:&nargs length:sizeof(nargs) atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    {
        id<MTLComputePipelineState> pso_sc = c->pipeline("qwen4_qsa_indexer_scores_paged_tree_kernel");
        if (!pso_sc) return;
        MetalMemRange r[4] = {
            MetalMemRange::make(idx_q, static_cast<size_t>(T) * idx_q_heads * idx_head_dim * sizeof(bf16_t)),
            MetalMemRange::make(pk_pool, pk_pool_bytes),
            MetalMemRange::make(pk_new_scratch, pk_new_bytes),
            MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
        };
        MetalMemRange w[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 4, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sc];
        set_buf(se.enc, scores_scratch, 0);
        set_buf(se.enc, idx_q, 1);
        set_buf(se.enc, pk_pool, 2);
        set_buf(se.enc, pk_new_scratch, 3);
        set_buf(se.enc, block_table, 4);
        [se.enc setBytes:&sargs length:sizeof(sargs) atIndex:5];
        const NSUInteger gx = static_cast<NSUInteger>((max_blk + 63) / 64);
        [se.enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    {
        const bool use_fast_topk = HloConfig::get().use_qsa_indexer_mma &&
                                   block_topk == 512 && max_blk > 4096;
        id<MTLComputePipelineState> pso_tk = c->pipeline(
            use_fast_topk ? "qwen4_qsa_indexer_topk_multi_fast_kernel" : "qwen4_qsa_indexer_topk_multi_kernel");
        if (!pso_tk) return;
        MetalMemRange r[1] = {MetalMemRange::make(scores_scratch, sc_bytes)};
        MetalMemRange w[1] = {MetalMemRange::make(sel_multi_out, static_cast<size_t>(T) * block_topk * sizeof(int32_t))};
        auto se = c->acquire_encoder_concurrent(r, 1, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_tk];
        set_buf(se.enc, sel_multi_out, 0);
        set_buf(se.enc, scores_scratch, 1);
        [se.enc setBytes:&tkargs length:sizeof(tkargs) atIndex:2];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
}

void op_qsa_decode_attn_paged_tree(bf16_t* out, float* part_o_scratch, float* part_ml_scratch,
                                   const bf16_t* q_in, const bf16_t* gate_in,
                                   const bf16_t* k_pool, const bf16_t* v_pool, size_t kv_pool_bytes,
                                   const int32_t* block_table, int num_bt_pages,
                                   const int32_t* sel_multi,
                                   int T, int pos0, const int* depth, const int (*tree_anc_slots)[4],
                                   int n_q_heads, int n_kv_heads, int head_dim,
                                   int compress_ratio, int block_topk, bool kv_is_q8) {
    if (T <= 0 || T > 8) return;
    auto* c = ctx();

    int max_attended = 1;
    bool any_sparse = false;
    QsaDecodeTreeArgs args{};
    args.T = T;
    args.pos0 = pos0;
    args.n_q_heads = n_q_heads;
    args.n_kv_heads = n_kv_heads;
    args.head_dim = head_dim;
    args.block_topk = block_topk;
    args.compress_ratio = compress_ratio;
    args.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int s = 0; s < T; ++s) {
        const int kl = pos0 + depth[s] + 1;
        const int sp = ((kl / compress_ratio) > block_topk) ? 1 : 0;
        args.kv_len[s] = kl;
        args.use_sparse[s] = sp;
        for (int d = 0; d < 4; ++d) args.tree_anc_slots[s][d] = tree_anc_slots[s][d];
        if (sp) any_sparse = true;
        const int att = sp ? (block_topk * compress_ratio + (kl % compress_ratio)) : kl;
        max_attended = std::max(max_attended, att);
    }
    const int num_splits = std::clamp((max_attended + 127) / 128, 1, 16);
    args.num_splits = num_splits;

    const size_t q_bytes = static_cast<size_t>(T) * n_q_heads * head_dim * sizeof(bf16_t);
    const size_t po_bytes = static_cast<size_t>(T) * n_q_heads * num_splits * head_dim * sizeof(float);
    const size_t pml_bytes = static_cast<size_t>(T) * n_q_heads * num_splits * 2ULL * sizeof(float);

    {
        const bool use_dec_mma = kv_is_q8 && HloConfig::get().use_qsa_decode_mma &&
                                 head_dim == 256 && n_kv_heads > 0 && (n_q_heads / n_kv_heads == 8) && (n_q_heads % n_kv_heads == 0);
        id<MTLComputePipelineState> pso_sp = c->pipeline(
            use_dec_mma
                ? "qwen4_qsa_decode_splitk_paged_tree_q8_mma_kernel"
                : (kv_is_q8 ? "qwen4_qsa_decode_splitk_paged_tree_q8_kernel" : "qwen4_qsa_decode_splitk_paged_tree_kernel"));
        if (!pso_sp) return;
        if (use_dec_mma) HloCounters::get().qsa_decode_mma_hits.fetch_add(1, std::memory_order_relaxed);
        MetalMemRange r[5] = {
            MetalMemRange::make(q_in, q_bytes),
            MetalMemRange::make(k_pool, kv_pool_bytes),
            MetalMemRange::make(v_pool, kv_pool_bytes),
            MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
            any_sparse ? MetalMemRange::make(sel_multi, static_cast<size_t>(T) * block_topk * sizeof(int32_t)) : MetalMemRange{},
        };
        MetalMemRange w[2] = {
            MetalMemRange::make(part_o_scratch, po_bytes),
            MetalMemRange::make(part_ml_scratch, pml_bytes),
        };
        auto se = c->acquire_encoder_concurrent(r, any_sparse ? 5 : 4, w, 2);
        if (!se) return;
        [se.enc setComputePipelineState:pso_sp];
        set_buf(se.enc, part_o_scratch, 0);
        set_buf(se.enc, part_ml_scratch, 1);
        set_buf(se.enc, q_in, 2);
        set_buf(se.enc, k_pool, 3);
        set_buf(se.enc, v_pool, 4);
        set_buf(se.enc, block_table, 5);
        set_buf(se.enc, sel_multi, 6);
        [se.enc setBytes:&args length:sizeof(args) atIndex:7];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_splits),
                                                 static_cast<NSUInteger>(n_kv_heads),
                                                 static_cast<NSUInteger>(T))
               threadsPerThreadgroup:MTLSizeMake(use_dec_mma ? 128 : 256, 1, 1)];
    }

    {
        id<MTLComputePipelineState> pso_rd = c->pipeline("qwen4_qsa_decode_reduce_multi_kernel");
        if (!pso_rd) return;
        QsaDecodeMultiArgs rargs{};
        rargs.W = T;
        rargs.n_q_heads = n_q_heads;
        rargs.n_kv_heads = n_kv_heads;
        rargs.head_dim = head_dim;
        rargs.num_splits = num_splits;
        MetalMemRange r[3] = {
            MetalMemRange::make(part_o_scratch, po_bytes),
            MetalMemRange::make(part_ml_scratch, pml_bytes),
            MetalMemRange::make(gate_in, q_bytes),
        };
        MetalMemRange w[1] = {MetalMemRange::make(out, q_bytes)};
        auto se = c->acquire_encoder_concurrent(r, 3, w, 1);
        if (!se) return;
        [se.enc setComputePipelineState:pso_rd];
        set_buf(se.enc, out, 0);
        set_buf(se.enc, part_o_scratch, 1);
        set_buf(se.enc, part_ml_scratch, 2);
        set_buf(se.enc, gate_in, 3);
        [se.enc setBytes:&rargs length:sizeof(rargs) atIndex:4];
        [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_q_heads),
                                                 static_cast<NSUInteger>(T), 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
}

void op_qsa_compact_paged_kv(bf16_t* k_pool, bf16_t* v_pool, size_t kv_pool_bytes,
                             const int32_t* block_table, int num_bt_pages,
                             int pos0, int n_kv_heads, int head_dim,
                             int accepted, const int* path, bool kv_is_q8) {
    if (accepted <= 0 || accepted > 7) return;
    bool needs_copy = false;
    for (int r = 1; r <= accepted; ++r) {
        if (path[r] != r) { needs_copy = true; break; }
    }
    if (!needs_copy) return;

    auto* c = ctx();
    id<MTLComputePipelineState> pso = c->pipeline(
        kv_is_q8 ? "qwen4_qsa_compact_paged_kv_q8_kernel" : "qwen4_qsa_compact_paged_kv_bf16_kernel");
    if (!pso) return;

    MetalMemRange r[3] = {
        MetalMemRange::make(k_pool, kv_pool_bytes),
        MetalMemRange::make(v_pool, kv_pool_bytes),
        MetalMemRange::make(block_table, static_cast<size_t>(num_bt_pages) * sizeof(int32_t)),
    };
    MetalMemRange w[2] = {
        MetalMemRange::make(k_pool, kv_pool_bytes),
        MetalMemRange::make(v_pool, kv_pool_bytes),
    };
    auto se = c->acquire_encoder_concurrent(r, 3, w, 2);
    if (!se) return;

    QsaCompactKvArgs args{};
    args.pos0 = pos0;
    args.n_kv_heads = n_kv_heads;
    args.head_dim = head_dim;
    args.accepted = accepted;
    for (int r_i = 0; r_i <= accepted; ++r_i) args.path[r_i] = path[r_i];

    [se.enc setComputePipelineState:pso];
    set_buf(se.enc, k_pool, 0);
    set_buf(se.enc, v_pool, 1);
    set_buf(se.enc, block_table, 2);
    [se.enc setBytes:&args length:sizeof(args) atIndex:3];
    [se.enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_kv_heads), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(kv_is_q8 ? 64 : static_cast<NSUInteger>(head_dim), 1, 1)];
}

}  // namespace qwen4
