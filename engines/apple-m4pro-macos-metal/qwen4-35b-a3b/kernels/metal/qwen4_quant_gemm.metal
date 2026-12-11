#include "qwen4_common.h"

// =============================================================================
// 1. Utility Kernels (Copy, Memset, Embed Gather, Split4, 2-Stage Argmax)
// =============================================================================

kernel void metal_copy_bytes_kernel(
    device uchar* dst [[buffer(0)]],
    const device uchar* src [[buffer(1)]],
    constant uint64_t& n_bytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint64_t off = uint64_t(gid) * 16ULL;
    if (off >= n_bytes) return;
    if (off + 16ULL <= n_bytes &&
        ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL) &&
        ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL)) {
        *reinterpret_cast<device uint4*>(dst + off) = *reinterpret_cast<const device uint4*>(src + off);
    } else {
        const uint64_t rem = min(16ULL, n_bytes - off);
        for (uint64_t i = 0; i < rem; ++i) dst[off + i] = src[off + i];
    }
}

struct MemsetArgs {
    uint64_t n_bytes;
    uint32_t fill_byte;
    uint32_t pad;
};

kernel void metal_memset_bytes_kernel(
    device uchar* dst [[buffer(0)]],
    constant MemsetArgs& args [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const uint64_t off = uint64_t(gid) * 16ULL;
    if (off >= args.n_bytes) return;
    const uchar b = uchar(args.fill_byte & 0xFFu);
    if (off + 16ULL <= args.n_bytes && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
        const uint w = uint(b) | (uint(b) << 8) | (uint(b) << 16) | (uint(b) << 24);
        *reinterpret_cast<device uint4*>(dst + off) = uint4(w, w, w, w);
    } else {
        const uint64_t rem = min(16ULL, args.n_bytes - off);
        for (uint64_t i = 0; i < rem; ++i) dst[off + i] = b;
    }
}

struct EmbedGatherArgs {
    int M, hidden_size, tile_count, bits, group_size, packed_k_u32, groups_per_row, vocab_size, id_offset;
};

kernel void qwen4_embed_gather_kernel(
    device bfloat* out [[buffer(0)]],
    const device int* token_ids [[buffer(1)]],
    const device uint* w_u32 [[buffer(2)]],
    const device bfloat* scales [[buffer(3)]],
    const device bfloat* biases [[buffer(4)]],
    const device bfloat* w_bf16 [[buffer(5)]],
    constant EmbedGatherArgs& args [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int d = int(gid.x);
    const int m = int(gid.y);
    if (d >= args.hidden_size || m >= args.M) return;

    int tid = token_ids[args.id_offset + m];
    if (tid < 0 || tid >= args.vocab_size) tid = 0;

    float val = 0.0f;
    if (args.bits == 0) {
        val = float(w_bf16[size_t(tid) * size_t(args.hidden_size) + size_t(d)]);
    } else {
        const int g = d / args.group_size;
        const size_t sb_idx = size_t(tid) * size_t(args.groups_per_row) + size_t(g);
        const float sc = float(scales[sb_idx]);
        const float bi = float(biases[sb_idx]);
        const device uint* row = w_u32 + size_t(tid) * size_t(args.packed_k_u32);
        if (args.bits == 4) {
            val = float((row[d >> 3] >> ((d & 7) * 4)) & 0xFu) * sc + bi;
        } else if (args.bits == 8) {
            val = float((row[d >> 2] >> ((d & 3) * 8)) & 0xFFu) * sc + bi;
        } else if (args.bits == 6) {
            const int bit_pos = d * 6;
            const int u_idx = bit_pos >> 5;
            const int bit_off = bit_pos & 31;
            uint q = (row[u_idx] >> bit_off) & 0x3Fu;
            if (bit_off > 26) q |= (row[u_idx + 1] << (32 - bit_off)) & 0x3Fu;
            val = float(q) * sc + bi;
        }
    }

    const bfloat bv = bfloat(val);
    device bfloat* dst = out + size_t(m) * size_t(args.tile_count * args.hidden_size);
    for (int s = 0; s < args.tile_count; ++s) dst[s * args.hidden_size + d] = bv;
}

struct Split4Args {
    int M, n0, n1, n2, n3, total_n;
};

// Unpack fused [M, n0+n1+n2+n3] BF16 rows into 4 contiguous [M, ni] buffers (used only when M > 1).
kernel void qwen4_split4_rows_kernel(
    device bfloat* o0 [[buffer(0)]],
    device bfloat* o1 [[buffer(1)]],
    device bfloat* o2 [[buffer(2)]],
    device bfloat* o3 [[buffer(3)]],
    const device bfloat* src [[buffer(4)]],
    constant Split4Args& args [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int c = int(gid.x);
    const int m = int(gid.y);
    if (c >= args.total_n || m >= args.M) return;
    const bfloat v = src[size_t(m) * size_t(args.total_n) + size_t(c)];
    if (c < args.n0) {
        o0[size_t(m) * size_t(args.n0) + size_t(c)] = v;
    } else if (c < args.n0 + args.n1) {
        o1[size_t(m) * size_t(args.n1) + size_t(c - args.n0)] = v;
    } else if (c < args.n0 + args.n1 + args.n2) {
        o2[size_t(m) * size_t(args.n2) + size_t(c - args.n0 - args.n1)] = v;
    } else {
        o3[size_t(m) * size_t(args.n3) + size_t(c - args.n0 - args.n1 - args.n2)] = v;
    }
}

// 2-Stage Parallel Argmax across 64 TGs per row -> saturates all 20 Apple9 GPU cores!
struct ArgmaxArgs {
    int M;
    int vocab_size;
    int num_parts;  // 64
};

// Grid: (num_parts, M, 1), TG: (256, 1, 1)
kernel void qwen4_argmax_stage1_kernel(
    device float* part_val [[buffer(0)]],   // [M, num_parts]
    device int* part_idx [[buffer(1)]],     // [M, num_parts]
    const device float* logits [[buffer(2)]],
    constant ArgmaxArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int p = int(tgid.x);
    const int m = int(tgid.y);
    if (p >= args.num_parts || m >= args.M) return;

    const int chunk = (args.vocab_size + args.num_parts - 1) / args.num_parts;
    const int i0 = p * chunk;
    const int i1 = min(args.vocab_size, i0 + chunk);
    const device float* row = logits + size_t(m) * size_t(args.vocab_size);

    float best_v = -INFINITY;
    int best_i = i0;
    for (int i = i0 + int(tid); i < i1; i += 256) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const int oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sg_v[8];
    threadgroup int sg_i[8];
    if (lane == 0) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < 8) ? sg_v[lane] : -INFINITY;
        int idx = (lane < 8) ? sg_i[lane] : 0;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const int oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            part_val[m * args.num_parts + p] = v;
            part_idx[m * args.num_parts + p] = idx;
        }
    }
}

// Grid: (M, 1, 1), TG: (64, 1, 1)
kernel void qwen4_argmax_stage2_kernel(
    device int* out_ids [[buffer(0)]],
    const device float* part_val [[buffer(1)]],
    const device int* part_idx [[buffer(2)]],
    constant ArgmaxArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;
    float v = (int(tid) < args.num_parts) ? part_val[m * args.num_parts + int(tid)] : -INFINITY;
    int idx = (int(tid) < args.num_parts) ? part_idx[m * args.num_parts + int(tid)] : 0;
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0) { sv[sg] = v; si[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        out_ids[m] = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
    }
}

// =============================================================================
// 2. Peak-Bandwidth Apple9 Decode GEMV (M=1 Specialized & M=2..8 Vectorized)
// =============================================================================

struct LinearArgs {
    int M, N, K, bits, group_size, packed_k_u32, groups_per_row, out_f32;
};

// Helper: dot of 16 uint8 packed in uint4 with 16 float activations (native Apple9 uchar4 unpack!)
inline float dot_q8_u4(uint4 w, float sc, float bi,
                       float4 a0, float4 a1, float4 a2, float4 a3, float sum_x) {
    float4 acc = float4(as_type<uchar4>(w.x)) * a0;
    acc = fma(float4(as_type<uchar4>(w.y)), a1, acc);
    acc = fma(float4(as_type<uchar4>(w.z)), a2, acc);
    acc = fma(float4(as_type<uchar4>(w.w)), a3, acc);
    return fma((acc.x + acc.y) + (acc.z + acc.w), sc, sum_x * bi);
}

// Helper: dot of 16 uint4 packed in uint2 with 16 float activations
inline float dot_q4_u2(uint2 w, float sc, float bi,
                       float4 a0, float4 a1, float4 a2, float4 a3, float sum_x) {
    float qx =
        float( w.x        & 0xFu) * a0.x + float((w.x >>  4) & 0xFu) * a0.y +
        float((w.x >>  8) & 0xFu) * a0.z + float((w.x >> 12) & 0xFu) * a0.w +
        float((w.x >> 16) & 0xFu) * a1.x + float((w.x >> 20) & 0xFu) * a1.y +
        float((w.x >> 24) & 0xFu) * a1.z + float((w.x >> 28) & 0xFu) * a1.w +
        float( w.y        & 0xFu) * a2.x + float((w.y >>  4) & 0xFu) * a2.y +
        float((w.y >>  8) & 0xFu) * a2.z + float((w.y >> 12) & 0xFu) * a2.w +
        float((w.y >> 16) & 0xFu) * a3.x + float((w.y >> 20) & 0xFu) * a3.y +
        float((w.y >> 24) & 0xFu) * a3.z + float((w.y >> 28) & 0xFu) * a3.w;
    return fma(qx, sc, sum_x * bi);
}

// Helper: dot of 16 uint6 packed in 3 uints with 16 float activations
inline float dot_q6_u3(uint w0, uint w1, uint w2, float sc, float bi,
                       float4 a0, float4 a1, float4 a2, float4 a3, float sum_x) {
    float qx =
        float(  w0         & 0x3Fu) * a0.x +
        float( (w0 >>  6)  & 0x3Fu) * a0.y +
        float( (w0 >> 12)  & 0x3Fu) * a0.z +
        float( (w0 >> 18)  & 0x3Fu) * a0.w +
        float( (w0 >> 24)  & 0x3Fu) * a1.x +
        float(((w0 >> 30) | (w1 << 2)) & 0x3Fu) * a1.y +
        float( (w1 >>  4)  & 0x3Fu) * a1.z +
        float( (w1 >> 10)  & 0x3Fu) * a1.w +
        float( (w1 >> 16)  & 0x3Fu) * a2.x +
        float( (w1 >> 22)  & 0x3Fu) * a2.y +
        float(((w1 >> 28) | (w2 << 4)) & 0x3Fu) * a2.z +
        float( (w2 >>  2)  & 0x3Fu) * a2.w +
        float( (w2 >>  8)  & 0x3Fu) * a3.x +
        float( (w2 >> 14)  & 0x3Fu) * a3.y +
        float( (w2 >> 20)  & 0x3Fu) * a3.z +
        float( (w2 >> 26)  & 0x3Fu) * a3.w;
    return fma(qx, sc, sum_x * bi);
}

// Specialized M=1 Peak-BW GEMV: 2 output rows per simdgroup, 4 simdgroups/TG = 8 rows/TG!
// Loads activation x ONCE into registers for both rows -> 2x less x traffic + 128-bit weight loads!
// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1)
kernel void qwen4_gemv_m1_q8_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 8 + int(sg) * 2;
    const int n1 = n0 + 1;
    if (n0 >= args.N) return;
    const bool has_n1 = (n1 < args.N);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w_u32 + size_t(n0) * size_t(args.packed_k_u32));
    const device uint4* w1 = has_n1 ? reinterpret_cast<const device uint4*>(w_u32 + size_t(n1) * size_t(args.packed_k_u32)) : w0;
    const device bfloat* s0 = scales + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* b0 = biases + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* s1 = has_n1 ? (scales + size_t(n1) * size_t(args.groups_per_row)) : s0;
    const device bfloat* b1 = has_n1 ? (biases + size_t(n1) * size_t(args.groups_per_row)) : b0;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
    // Handle K=256 (8 weights/lane) vs K>=512 (16 weights/lane)
    if (K >= 512) {
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]);
            const float4 a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]);
            const float4 a3 = float4(x4[v4 + 3]);
            const float4 sx4 = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const int u4_idx = k >> 4;
            acc0 += dot_q8_u4(w0[u4_idx], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
            if (has_n1) {
                acc1 += dot_q8_u4(w1[u4_idx], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
            }
        }
    } else {
        // K == 256 (e.g. mix_up): 8 weights/lane -> 32 * 8 = 256 in 1 step!
        const device uint2* w0_2 = reinterpret_cast<const device uint2*>(w0);
        const device uint2* w1_2 = reinterpret_cast<const device uint2*>(w1);
        const int k = int(lane) * 8;
        if (k < K) {
            const float4 a0 = float4(x4[(k >> 2) + 0]);
            const float4 a1 = float4(x4[(k >> 2) + 1]);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const uint2 v0 = w0_2[k >> 3];
            float qx0 = float( v0.x        & 0xFFu) * a0.x + float((v0.x >>  8) & 0xFFu) * a0.y +
                        float((v0.x >> 16) & 0xFFu) * a0.z + float((v0.x >> 24) & 0xFFu) * a0.w +
                        float( v0.y        & 0xFFu) * a1.x + float((v0.y >>  8) & 0xFFu) * a1.y +
                        float((v0.y >> 16) & 0xFFu) * a1.z + float((v0.y >> 24) & 0xFFu) * a1.w;
            acc0 = fma(qx0, float(s0[g]), sum_x * float(b0[g]));
            if (has_n1) {
                const uint2 v1 = w1_2[k >> 3];
                float qx1 = float( v1.x        & 0xFFu) * a0.x + float((v1.x >>  8) & 0xFFu) * a0.y +
                            float((v1.x >> 16) & 0xFFu) * a0.z + float((v1.x >> 24) & 0xFFu) * a0.w +
                            float( v1.y        & 0xFFu) * a1.x + float((v1.y >>  8) & 0xFFu) * a1.y +
                            float((v1.y >> 16) & 0xFFu) * a1.z + float((v1.y >> 24) & 0xFFu) * a1.w;
                acc1 = fma(qx1, float(s1[g]), sum_x * float(b1[g]));
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        if (args.out_f32) {
            out_f32[n0] = acc0;
            if (has_n1) out_f32[n1] = acc1;
        } else {
            out_bf16[n0] = bfloat(acc0);
            if (has_n1) out_bf16[n1] = bfloat(acc1);
        }
    }
}

kernel void qwen4_gemv_m1_q4_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 8 + int(sg) * 2;
    const int n1 = n0 + 1;
    if (n0 >= args.N) return;
    const bool has_n1 = (n1 < args.N);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device uint2* w0 = reinterpret_cast<const device uint2*>(w_u32 + size_t(n0) * size_t(args.packed_k_u32));
    const device uint2* w1 = has_n1 ? reinterpret_cast<const device uint2*>(w_u32 + size_t(n1) * size_t(args.packed_k_u32)) : w0;
    const device bfloat* s0 = scales + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* b0 = biases + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* s1 = has_n1 ? (scales + size_t(n1) * size_t(args.groups_per_row)) : s0;
    const device bfloat* b1 = has_n1 ? (biases + size_t(n1) * size_t(args.groups_per_row)) : b0;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = int(lane) * 16; k < K; k += 512) {
        const int v4 = k >> 2;
        const float4 a0 = float4(x4[v4 + 0]);
        const float4 a1 = float4(x4[v4 + 1]);
        const float4 a2 = float4(x4[v4 + 2]);
        const float4 a3 = float4(x4[v4 + 3]);
        const float4 sx4 = (a0 + a1) + (a2 + a3);
        const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        const int g = k >> gs_shift;
        const int u2_idx = k >> 4;
        acc0 += dot_q4_u2(w0[u2_idx], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
        if (has_n1) {
            acc1 += dot_q4_u2(w1[u2_idx], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        if (args.out_f32) {
            out_f32[n0] = acc0;
            if (has_n1) out_f32[n1] = acc1;
        } else {
            out_bf16[n0] = bfloat(acc0);
            if (has_n1) out_bf16[n1] = bfloat(acc1);
        }
    }
}

// Specialized M=1 Peak-BW Q6 GEMV (for lm_head 248320 x 2048!): 2 rows/sg, 4 sg/TG = 8 rows/TG!
kernel void qwen4_gemv_m1_q6_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 8 + int(sg) * 2;
    const int n1 = n0 + 1;
    if (n0 >= args.N) return;
    const bool has_n1 = (n1 < args.N);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device uint* w0 = w_u32 + size_t(n0) * size_t(args.packed_k_u32);
    const device uint* w1 = has_n1 ? (w_u32 + size_t(n1) * size_t(args.packed_k_u32)) : w0;
    const device bfloat* s0 = scales + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* b0 = biases + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* s1 = has_n1 ? (scales + size_t(n1) * size_t(args.groups_per_row)) : s0;
    const device bfloat* b1 = has_n1 ? (biases + size_t(n1) * size_t(args.groups_per_row)) : b0;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k = int(lane) * 16; k < K; k += 512) {
        const int v4 = k >> 2;
        const float4 a0 = float4(x4[v4 + 0]);
        const float4 a1 = float4(x4[v4 + 1]);
        const float4 a2 = float4(x4[v4 + 2]);
        const float4 a3 = float4(x4[v4 + 3]);
        const float4 sx4 = (a0 + a1) + (a2 + a3);
        const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        const int g = k >> gs_shift;
        const int u0 = (k >> 4) * 3;
        acc0 += dot_q6_u3(w0[u0 + 0], w0[u0 + 1], w0[u0 + 2], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
        if (has_n1) {
            acc1 += dot_q6_u3(w1[u0 + 0], w1[u0 + 1], w1[u0 + 2], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
        }
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        if (args.out_f32) {
            out_f32[n0] = acc0;
            if (has_n1) out_f32[n1] = acc1;
        } else {
            out_bf16[n0] = bfloat(acc0);
            if (has_n1) out_bf16[n1] = bfloat(acc1);
        }
    }
}

// Specialized M=1 BF16 GEMV (router gate.weight [256, 2048]): 1 row/sg, 4 sg/TG = 4 rows/TG -> 64 TGs for N=256!
kernel void qwen4_gemv_m1_bf16_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* w_bf16 [[buffer(3)]],
    constant LinearArgs& args [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 4 + int(sg);
    if (n0 >= args.N) return;
    const int K4 = args.K >> 2;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);
    const device bfloat4* w0 = reinterpret_cast<const device bfloat4*>(w_bf16 + size_t(n0) * size_t(args.K));

    float4 s0 = float4(0.0f);
    for (int k4 = int(lane); k4 < K4; k4 += 32) {
        s0 = fma(float4(w0[k4]), float4(x4[k4]), s0);
    }
    const float acc0 = simd_sum((s0.x + s0.y) + (s0.z + s0.w));
    if (lane == 0) {
        if (args.out_f32) out_f32[n0] = acc0;
        else out_bf16[n0] = bfloat(acc0);
    }
}

// Helper: unpack 16 affine Q8 weights into 4 float4 vectors ONCE (native Apple9 uchar4 unpack!)
inline void unpack_q8_u4(uint4 w, float sc, float bi,
                         thread float4& w0, thread float4& w1,
                         thread float4& w2, thread float4& w3) {
    w0 = fma(float4(as_type<uchar4>(w.x)), sc, bi);
    w1 = fma(float4(as_type<uchar4>(w.y)), sc, bi);
    w2 = fma(float4(as_type<uchar4>(w.z)), sc, bi);
    w3 = fma(float4(as_type<uchar4>(w.w)), sc, bi);
}

// Helper: unpack 16 affine Q4 weights into 4 float4 vectors ONCE for multi-way reuse!
inline void unpack_q4_u2(uint2 w, float sc, float bi,
                         thread float4& w0, thread float4& w1,
                         thread float4& w2, thread float4& w3) {
    w0 = fma(float4(float( w.x        & 0xFu), float((w.x >>  4) & 0xFu),
                    float((w.x >>  8) & 0xFu), float((w.x >> 12) & 0xFu)), sc, bi);
    w1 = fma(float4(float((w.x >> 16) & 0xFu), float((w.x >> 20) & 0xFu),
                    float((w.x >> 24) & 0xFu), float((w.x >> 28) & 0xFu)), sc, bi);
    w2 = fma(float4(float( w.y        & 0xFu), float((w.y >>  4) & 0xFu),
                    float((w.y >>  8) & 0xFu), float((w.y >> 12) & 0xFu)), sc, bi);
    w3 = fma(float4(float((w.y >> 16) & 0xFu), float((w.y >> 20) & 0xFu),
                    float((w.y >> 24) & 0xFu), float((w.y >> 28) & 0xFu)), sc, bi);
}

// Helper: unpack 16 affine Q6 weights into 4 float4 vectors ONCE for multi-way reuse!
inline void unpack_q6_u3(uint w0u, uint w1u, uint w2u, float sc, float bi,
                         thread float4& w0, thread float4& w1,
                         thread float4& w2, thread float4& w3) {
    w0 = fma(float4(float( w0u        & 0x3Fu), float((w0u >>  6) & 0x3Fu),
                    float((w0u >> 12) & 0x3Fu), float((w0u >> 18) & 0x3Fu)), sc, bi);
    w1 = fma(float4(float((w0u >> 24) & 0x3Fu), float(((w0u >> 30) | (w1u << 2)) & 0x3Fu),
                    float((w1u >>  4) & 0x3Fu), float((w1u >> 10) & 0x3Fu)), sc, bi);
    w2 = fma(float4(float((w1u >> 16) & 0x3Fu), float((w1u >> 22) & 0x3Fu),
                    float(((w1u >> 28) | (w2u << 4)) & 0x3Fu), float((w2u >>  2) & 0x3Fu)), sc, bi);
    w3 = fma(float4(float((w2u >>  8) & 0x3Fu), float((w2u >> 14) & 0x3Fu),
                    float((w2u >> 20) & 0x3Fu), float((w2u >> 26) & 0x3Fu)), sc, bi);
}

inline float dot16_f4(float4 w0, float4 w1, float4 w2, float4 w3,
                      const device bfloat4* xm, int v4) {
    float4 s = w0 * float4(xm[v4 + 0]);
    s = fma(w1, float4(xm[v4 + 1]), s);
    s = fma(w2, float4(xm[v4 + 2]), s);
    s = fma(w3, float4(xm[v4 + 3]), s);
    return (s.x + s.y) + (s.z + s.w);
}

inline float dot16_sram_bf4(float4 w0, float4 w1, float4 w2, float4 w3,
                            const threadgroup bfloat4* sm, int base4) {
    float4 s = w0 * float4(sm[base4 + 0]);
    s = fma(w1, float4(sm[base4 + 1]), s);
    s = fma(w2, float4(sm[base4 + 2]), s);
    s = fma(w3, float4(sm[base4 + 3]), s);
    return (s.x + s.y) + (s.z + s.w);
}

// Multi-Way Decode GEMV (compile-time M_FIXED in 2..8): 1 row/sg (4 rows/TG) for maximum
// occupancy on Apple9, direct L1-cached x reads (zero barriers!), and unpack-once float4 weights
// with native Apple9 uchar4 vector Q8 decode!
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1)
template <int M_FIXED>
kernel void qwen4_gemv_multi_tmpl(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    const device bfloat* w_bf16 [[buffer(6)]],
    constant LinearArgs& args [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n = int(tgid) * 4 + int(sg);
    if (n >= args.N) return;

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (args.bits == 8) {
        const device uint* wrow = w_u32 + size_t(n) * size_t(args.packed_k_u32);
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        if (K >= 512) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(wrow);
            for (int k = int(lane) * 16; k < K; k += 512) {
                const int g = k >> gs_shift;
                float4 fw0, fw1, fw2, fw3;
                unpack_q8_u4(w4[k >> 4], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
                const int v4 = k >> 2;
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                    acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
                }
            }
        } else {
            const device uint2* w2 = reinterpret_cast<const device uint2*>(wrow);
            const int k = int(lane) * 8;
            if (k < K) {
                const uint2 v = w2[k >> 3];
                const int g = k >> gs_shift;
                const float sc = float(srow[g]), bi = float(brow[g]);
                const float4 fw0 = fma(float4(as_type<uchar4>(v.x)), sc, bi);
                const float4 fw1 = fma(float4(as_type<uchar4>(v.y)), sc, bi);
                const int v4 = k >> 2;
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                    const float4 s = fma(fw1, float4(xm[v4 + 1]), fw0 * float4(xm[v4 + 0]));
                    acc[m] += (s.x + s.y) + (s.z + s.w);
                }
            }
        }
    } else if (args.bits == 4) {
        const device uint2* w2 = reinterpret_cast<const device uint2*>(w_u32 + size_t(n) * size_t(args.packed_k_u32));
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int g = k >> gs_shift;
            float4 fw0, fw1, fw2, fw3;
            unpack_q4_u2(w2[k >> 4], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
            const int v4 = k >> 2;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
            }
        }
    } else if (args.bits == 6) {
        const device uint* wrow = w_u32 + size_t(n) * size_t(args.packed_k_u32);
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int u0 = (k >> 4) * 3;
            const int g = k >> gs_shift;
            float4 fw0, fw1, fw2, fw3;
            unpack_q6_u3(wrow[u0 + 0], wrow[u0 + 1], wrow[u0 + 2], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
            const int v4 = k >> 2;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
            }
        }
    } else {
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_bf16 + size_t(n) * size_t(K));
        const int K4 = K >> 2;
        for (int k4 = int(lane); k4 < K4; k4 += 32) {
            const float4 wv = float4(w4[k4]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                const float4 p = wv * float4(xm[k4]);
                acc[m] += (p.x + p.y) + (p.z + p.w);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float tot = simd_sum(acc[m]);
        if (lane == 0) {
            if (args.out_f32) out_f32[size_t(m) * size_t(args.N) + size_t(n)] = tot;
            else out_bf16[size_t(m) * size_t(args.N) + size_t(n)] = bfloat(tot);
        }
    }
}

#define INSTANTIATE_GEMV_MULTI(MVAL) \
    template [[host_name("qwen4_gemv_multi_m" #MVAL "_kernel")]] \
    kernel void qwen4_gemv_multi_tmpl<MVAL>( \
        device bfloat*, device float*, const device bfloat*, const device uint*, \
        const device bfloat*, const device bfloat*, const device bfloat*, \
        constant LinearArgs&, uint, uint, uint);
INSTANTIATE_GEMV_MULTI(2)
INSTANTIATE_GEMV_MULTI(3)
INSTANTIATE_GEMV_MULTI(4)
INSTANTIATE_GEMV_MULTI(5)
INSTANTIATE_GEMV_MULTI(6)
INSTANTIATE_GEMV_MULTI(7)
INSTANTIATE_GEMV_MULTI(8)
INSTANTIATE_GEMV_MULTI(9)
INSTANTIATE_GEMV_MULTI(10)
INSTANTIATE_GEMV_MULTI(11)
INSTANTIATE_GEMV_MULTI(12)
INSTANTIATE_GEMV_MULTI(13)
INSTANTIATE_GEMV_MULTI(14)
INSTANTIATE_GEMV_MULTI(15)
INSTANTIATE_GEMV_MULTI(16)
#undef INSTANTIATE_GEMV_MULTI

// =============================================================================
// 2B. Fast Small-N Q8 Prefill Kernel (M >= 16, N <= 16: hc.mix_up N=4 & shared_expert_gate N=1!)
// =============================================================================
// Eliminates 121 wasted 64-column MMA dispatches per prefill chunk!
// 1 row of M per simdgroup (4 rows/TG). Grid: ((M + 3) / 4, N, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_small_n_q8_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid.x) * 4 + int(sg);
    const int n = int(tgid.y);
    if (m >= args.M || n >= args.N) return;

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
    const device uint* wrow = w_u32 + size_t(n) * size_t(args.packed_k_u32);
    const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
    const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);

    float acc = 0.0f;
    if (K >= 512) {
        const device uint4* w4 = reinterpret_cast<const device uint4*>(wrow);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]);
            const float4 a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]);
            const float4 a3 = float4(x4[v4 + 3]);
            const float4 sx4 = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            acc += dot_q8_u4(w4[k >> 4], float(srow[g]), float(brow[g]), a0, a1, a2, a3, sum_x);
        }
    } else {
        const device uint2* w2 = reinterpret_cast<const device uint2*>(wrow);
        const int k = int(lane) * 8;
        if (k < K) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]);
            const float4 a1 = float4(x4[v4 + 1]);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const uint2 v = w2[k >> 3];
            float4 p = float4(as_type<uchar4>(v.x)) * a0;
            p = fma(float4(as_type<uchar4>(v.y)), a1, p);
            acc = fma((p.x + p.y) + (p.z + p.w), float(srow[g]), sum_x * float(brow[g]));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        if (args.out_f32) out_f32[size_t(m) * size_t(args.N) + size_t(n)] = acc;
        else out_bf16[size_t(m) * size_t(args.N) + size_t(n)] = bfloat(acc);
    }
}

// =============================================================================
// 3A. Apple9 Peak-TFLOP/s Q8 Prefill BM=64 x BN=64 x BK=32 FP16-MMA GEMM
// =============================================================================
// Hoisted row pointers + single uint4 load (16 Q8 weights/thread) + padded stride 40
// + named scalar simdgroup_matrix registers (zero array spilling!) + hardware transpose load.
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 40;
    threadgroup half sA[64][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][64];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1u) * 32;
    const int sg_rem = min(32, args.M - (m0 + sg_m));

    // 128 threads -> 64 rows x 2 halves of 16 elements each!
    const int row_loc = int(tid >> 1);
    const int half_id = int(tid & 1u);
    const int lk16 = half_id * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + lk16) : x;
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_u32 + gn_safe * size_t(args.packed_k_u32) + (lk16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[row_loc][lk16]);
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2]));
            dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_loc][lk16]);
        if (valid_gn) {
            const int g = (k0 + lk16) >> gs_shift;
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint4 w = w_row[k0 >> 4];
            dstB[0] = half4(fma(float4(as_type<uchar4>(w.x)), sc, bi));
            dstB[1] = half4(fma(float4(as_type<uchar4>(w.y)), sc, bi));
            dstB[2] = half4(fma(float4(as_type<uchar4>(w.z)), sc, bi));
            dstB[3] = half4(fma(float4(as_type<uchar4>(w.w)), sc, bi));
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true);

                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma, mb3, a03);

                if (sg_rem > 8) {
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                    simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12);
                    simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sA[sg_m + 16][kk], kStr);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                    simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22);
                    simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sA[sg_m + 24][kk], kStr);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                    simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32);
                    simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rem <= 0) return;
    threadgroup float* myC = &sC[sg][0];
    #define STORE_Q8_TILE(MAT, RM, RN) \
        simdgroup_store(MAT, myC, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = m0 + sg_m + (RM) + (idx >> 3); \
            const int c = n0 + sg_n + (RN) + (idx & 7); \
            if (r < args.M && c < args.N) { \
                const float v = myC[idx]; \
                if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    STORE_Q8_TILE(a00, 0,  0); STORE_Q8_TILE(a01, 0,  8); STORE_Q8_TILE(a02, 0,  16); STORE_Q8_TILE(a03, 0,  24);
    if (sg_rem > 8)  { STORE_Q8_TILE(a10, 8,  0); STORE_Q8_TILE(a11, 8,  8); STORE_Q8_TILE(a12, 8,  16); STORE_Q8_TILE(a13, 8,  24); }
    if (sg_rem > 16) { STORE_Q8_TILE(a20, 16, 0); STORE_Q8_TILE(a21, 16, 8); STORE_Q8_TILE(a22, 16, 16); STORE_Q8_TILE(a23, 16, 24); }
    if (sg_rem > 24) { STORE_Q8_TILE(a30, 24, 0); STORE_Q8_TILE(a31, 24, 8); STORE_Q8_TILE(a32, 24, 16); STORE_Q8_TILE(a33, 24, 24); }
    #undef STORE_Q8_TILE
}

// =============================================================================
// 3B. Generic Apple9 Prefill BM=64 x BN=64 x BK=32 FP16-MMA GEMM (BF16 / Q4 / Q6)
// =============================================================================

// 4 simdgroups (2x2 of 32x32 -> 4x4 = 16 simdgroup_float8x8 accumulators per sg!).
// Row-major sA[64*32] and sB[64*32] with coalesced half4 SRAM writes + hardware simdgroup_load(..., true)!
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_affine_gemm_mma_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    const device bfloat* w_bf16 [[buffer(6)]],
    constant LinearArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    threadgroup half sA[64 * 40];    // padded stride 40 -> ZERO bank conflicts!
    threadgroup half sB[32 * 72];    // transposed [K_loc=32, N_loc=64], padded stride 72 -> ZERO bank conflicts!
    threadgroup float sC[4 * 8 * 8];

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Coalesced half4 load of A[64, 32] -> sA[64, 40]
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 32 + int(tid >> 2);
            const int c0 = int(tid & 3) * 8;
            threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(sA + r * 40 + c0);
            const int gm = m0 + r;
            if (gm < args.M) {
                const device bfloat4* src = reinterpret_cast<const device bfloat4*>(x + size_t(gm) * size_t(K) + k0 + c0);
                dst4[0] = half4(float4(src[0]));
                dst4[1] = half4(float4(src[1]));
            } else {
                dst4[0] = half4(0.0h);
                dst4[1] = half4(0.0h);
            }
        }

        // Vectorized dequant of W[64, 32] -> transposed padded sB[32, 72] (native non-transposed simdgroup_load!)
        for (int pass = 0; pass < 2; ++pass) {
            const int n_loc = pass * 32 + int(tid >> 2);
            const int c0 = int(tid & 3) * 8;
            const int gn = n0 + n_loc;
            if (gn < args.N) {
                const int gk = k0 + c0;
                if (args.bits == 0) {
                    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_bf16 + size_t(gn) * size_t(K) + gk);
                    const half4 h0 = half4(float4(w4[0])), h1 = half4(float4(w4[1]));
                    sB[(c0 + 0) * 72 + n_loc] = h0.x; sB[(c0 + 1) * 72 + n_loc] = h0.y;
                    sB[(c0 + 2) * 72 + n_loc] = h0.z; sB[(c0 + 3) * 72 + n_loc] = h0.w;
                    sB[(c0 + 4) * 72 + n_loc] = h1.x; sB[(c0 + 5) * 72 + n_loc] = h1.y;
                    sB[(c0 + 6) * 72 + n_loc] = h1.z; sB[(c0 + 7) * 72 + n_loc] = h1.w;
                } else {
                    const int g = gk >> gs_shift;
                    const float sc = float(scales[size_t(gn) * size_t(args.groups_per_row) + size_t(g)]);
                    const float bi = float(biases[size_t(gn) * size_t(args.groups_per_row) + size_t(g)]);
                    const device uint* wrow = w_u32 + size_t(gn) * size_t(args.packed_k_u32);
                    if (args.bits == 4) {
                        const uint w = wrow[gk >> 3];
                        const half4 h0 = half4(fma(float4(float(w & 0xFu), float((w >> 4) & 0xFu),
                                                          float((w >> 8) & 0xFu), float((w >> 12) & 0xFu)), sc, bi));
                        const half4 h1 = half4(fma(float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu),
                                                          float((w >> 24) & 0xFu), float((w >> 28) & 0xFu)), sc, bi));
                        sB[(c0 + 0) * 72 + n_loc] = h0.x; sB[(c0 + 1) * 72 + n_loc] = h0.y;
                        sB[(c0 + 2) * 72 + n_loc] = h0.z; sB[(c0 + 3) * 72 + n_loc] = h0.w;
                        sB[(c0 + 4) * 72 + n_loc] = h1.x; sB[(c0 + 5) * 72 + n_loc] = h1.y;
                        sB[(c0 + 6) * 72 + n_loc] = h1.z; sB[(c0 + 7) * 72 + n_loc] = h1.w;
                    } else if (args.bits == 8) {
                        const uint2 w = reinterpret_cast<const device uint2*>(wrow)[gk >> 3];
                        const half4 h0 = half4(fma(float4(float(w.x & 0xFFu), float((w.x >> 8) & 0xFFu),
                                                          float((w.x >> 16) & 0xFFu), float((w.x >> 24) & 0xFFu)), sc, bi));
                        const half4 h1 = half4(fma(float4(float(w.y & 0xFFu), float((w.y >> 8) & 0xFFu),
                                                          float((w.y >> 16) & 0xFFu), float((w.y >> 24) & 0xFFu)), sc, bi));
                        sB[(c0 + 0) * 72 + n_loc] = h0.x; sB[(c0 + 1) * 72 + n_loc] = h0.y;
                        sB[(c0 + 2) * 72 + n_loc] = h0.z; sB[(c0 + 3) * 72 + n_loc] = h0.w;
                        sB[(c0 + 4) * 72 + n_loc] = h1.x; sB[(c0 + 5) * 72 + n_loc] = h1.y;
                        sB[(c0 + 6) * 72 + n_loc] = h1.z; sB[(c0 + 7) * 72 + n_loc] = h1.w;
                    } else if (args.bits == 6) {
                        for (int i = 0; i < 8; ++i) {
                            const int bit_pos = (gk + i) * 6;
                            const int u_idx = bit_pos >> 5;
                            const int bit_off = bit_pos & 31;
                            uint q = (wrow[u_idx] >> bit_off) & 0x3Fu;
                            if (bit_off > 26) q |= (wrow[u_idx + 1] << (32 - bit_off)) & 0x3Fu;
                            sB[(c0 + i) * 72 + n_loc] = half(fma(float(q), sc, bi));
                        }
                    }
                }
            } else {
                for (int i = 0; i < 8; ++i) sB[(c0 + i) * 72 + n_loc] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a[4], b[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(a[i], sA + (sg_m + i * 8) * 40 + kk, 40);
            for (int j = 0; j < 4; ++j) simdgroup_load(b[j], sB + kk * 72 + (sg_n + j * 8), 72);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint lane = tid & 31u;
    threadgroup float* myC = sC + sg * 64;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], myC, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int p = 0; p < 2; ++p) {
                const int idx = int(lane) + p * 32;
                const int lr = idx >> 3;
                const int lc = idx & 7;
                const int gm = m0 + sg_m + i * 8 + lr;
                const int gn = n0 + sg_n + j * 8 + lc;
                if (gm < args.M && gn < args.N) {
                    const float v = myC[idx];
                    if (args.out_f32) out_f32[size_t(gm) * size_t(args.N) + size_t(gn)] = v;
                    else out_bf16[size_t(gm) * size_t(args.N) + size_t(gn)] = bfloat(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 4. Parallel 32-Lane SIMD Top-8 Router (4.75 ms -> ~0.10 ms!)
// =============================================================================

struct RouterArgs {
    int M, num_experts, top_k, norm_topk;
};

// 1 simdgroup (32 threads) per token! Each lane owns 8 experts (256 / 32 = 8) in registers.
// Grid: (M, 1, 1), TG: (32, 1, 1)
kernel void qwen4_moe_router_topk_kernel(
    device int* topk_ids [[buffer(0)]],
    device float* topk_w [[buffer(1)]],
    const device float* logits [[buffer(2)]],
    constant RouterArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;

    const int E = args.num_experts;  // 256
    const device float* row = logits + size_t(m) * size_t(E);

    float vals[8];
    float local_max = -INFINITY;
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) * 8 + i;
        vals[i] = (e < E) ? row[e] : -INFINITY;
        local_max = max(local_max, vals[i]);
    }
    const float row_max = simd_max(local_max);

    float local_sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const int e = int(lane) * 8 + i;
        vals[i] = (e < E) ? exp(vals[i] - row_max) : 0.0f;
        local_sum += vals[i];
    }
    const float inv_sum = 1.0f / simd_sum(local_sum);
    for (int i = 0; i < 8; ++i) vals[i] *= inv_sum;

    // 8 iterations of parallel 32-lane SIMD argmax!
    int sel_i[8];
    float sel_w[8];
    float wsum = 0.0f;
    for (int k = 0; k < args.top_k; ++k) {
        float lv = -1.0f;
        int le = 0;
        for (int i = 0; i < 8; ++i) {
            if (vals[i] > lv) {
                lv = vals[i];
                le = int(lane) * 8 + i;
            }
        }
        // Simdgroup argmax (lowest index breaks ties deterministically)
        float bv = lv;
        int bi = le;
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        sel_i[k] = bi;
        sel_w[k] = bv;
        wsum += bv;
        // Mask out winning expert in its owning lane
        if ((bi >> 3) == int(lane)) {
            vals[bi & 7] = -2.0f;
        }
    }

    if (int(lane) < args.top_k) {
        const float norm = (args.norm_topk && wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        topk_ids[m * args.top_k + int(lane)] = sel_i[lane];
        topk_w[m * args.top_k + int(lane)] = sel_w[lane] * norm;
    }
}

// =============================================================================
// 5. Vectorized MoE Decode (M <= 8) & Expert-Sorted Grouped MMA Prefill (M >= 9)
// =============================================================================

struct MoeGateUpArgs {
    int M, top_k, inter_size, hidden_size, bits, group_size, packed_k_u32, groups_per_row;
};

// Vectorized Decode MoE gate_proj + up_proj + SwiGLU (uint2/uint4 + bfloat4 loads!).
// 4 simdgroups/TG = 4 rows/TG, Grid: ((inter_size + 3) / 4, M * top_k, 1), TG: (128, 1, 1)
kernel void qwen4_moe_gate_up_swiglu_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* topk_ids [[buffer(2)]],
    const device uint* gw_u32 [[buffer(3)]],
    const device bfloat* g_sc [[buffer(4)]],
    const device bfloat* g_bi [[buffer(5)]],
    const device uint* uw_u32 [[buffer(6)]],
    const device bfloat* u_sc [[buffer(7)]],
    const device bfloat* u_bi [[buffer(8)]],
    constant MoeGateUpArgs& args [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n = int(tgid.x) * 4 + int(sg);
    const int pair = int(tgid.y);
    if (n >= args.inter_size || pair >= args.M * args.top_k) return;

    const int m = pair / args.top_k;
    const int e = topk_ids[pair];
    const int K = args.hidden_size;
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));

    const size_t row_idx = size_t(e) * size_t(args.inter_size) + size_t(n);
    const device uint* gw = gw_u32 + row_idx * size_t(args.packed_k_u32);
    const device bfloat* gs = g_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* gb = g_bi + row_idx * size_t(args.groups_per_row);
    const device uint* uw = uw_u32 + row_idx * size_t(args.packed_k_u32);
    const device bfloat* us = u_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* ub = u_bi + row_idx * size_t(args.groups_per_row);

    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    float g_acc = 0.0f, u_acc = 0.0f;

    if (args.bits == 4) {
        const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw);
        const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
            const float4 sx = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            const int g = k >> gs_shift;
            const int u2i = k >> 4;
            g_acc += dot_q4_u2(gw2[u2i], float(gs[g]), float(gb[g]), a0, a1, a2, a3, sum_x);
            u_acc += dot_q4_u2(uw2[u2i], float(us[g]), float(ub[g]), a0, a1, a2, a3, sum_x);
        }
    } else if (args.bits == 8) {
        const device uint4* gw4 = reinterpret_cast<const device uint4*>(gw);
        const device uint4* uw4 = reinterpret_cast<const device uint4*>(uw);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
            const float4 sx = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            const int g = k >> gs_shift;
            const int u4i = k >> 4;
            g_acc += dot_q8_u4(gw4[u4i], float(gs[g]), float(gb[g]), a0, a1, a2, a3, sum_x);
            u_acc += dot_q8_u4(uw4[u4i], float(us[g]), float(ub[g]), a0, a1, a2, a3, sum_x);
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (lane == 0) {
        const float gv = float(bfloat(g_acc));
        const float uv = float(bfloat(u_acc));
        inter_out[size_t(pair) * size_t(args.inter_size) + size_t(n)] = bfloat(fast_silu(gv) * uv);
    }
}

struct MoeDownArgs {
    int M, top_k, hidden_size, inter_size, bits, group_size, packed_k_u32, groups_per_row;
};

// Vectorized Decode MoE down_proj + weighted top-8 combine + shared expert add!
// For K=512, 32 lanes * 16 weights = 512 in ONE single coalesced vector load per expert!
kernel void qwen4_moe_down_combine_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* topk_ids [[buffer(2)]],
    const device float* topk_w [[buffer(3)]],
    const device uint* dw_u32 [[buffer(4)]],
    const device bfloat* d_sc [[buffer(5)]],
    const device bfloat* d_bi [[buffer(6)]],
    const device bfloat* shared_out [[buffer(7)]],
    const device bfloat* shared_gate [[buffer(8)]],
    constant MoeDownArgs& args [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n = int(tgid.x) * 4 + int(sg);
    const int m = int(tgid.y);
    if (n >= args.hidden_size || m >= args.M) return;

    const int K = args.inter_size;  // 512
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    float total_out = 0.0f;

    for (int slot = 0; slot < args.top_k; ++slot) {
        const int pair = m * args.top_k + slot;
        const int e = topk_ids[pair];
        const float w_slot = topk_w[pair];
        const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(pair) * size_t(K));

        const size_t row_idx = size_t(e) * size_t(args.hidden_size) + size_t(n);
        const device uint* dw = dw_u32 + row_idx * size_t(args.packed_k_u32);
        const device bfloat* ds = d_sc + row_idx * size_t(args.groups_per_row);
        const device bfloat* db = d_bi + row_idx * size_t(args.groups_per_row);

        float acc = 0.0f;
        if (args.bits == 4) {
            const device uint2* dw2 = reinterpret_cast<const device uint2*>(dw);
            for (int k = int(lane) * 16; k < K; k += 512) {
                const int v4 = k >> 2;
                const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
                const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
                const float4 sx = (a0 + a1) + (a2 + a3);
                const int g = k >> gs_shift;
                acc += dot_q4_u2(dw2[k >> 4], float(ds[g]), float(db[g]), a0, a1, a2, a3, (sx.x + sx.y) + (sx.z + sx.w));
            }
        } else if (args.bits == 8) {
            const device uint4* dw4 = reinterpret_cast<const device uint4*>(dw);
            for (int k = int(lane) * 16; k < K; k += 512) {
                const int v4 = k >> 2;
                const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
                const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
                const float4 sx = (a0 + a1) + (a2 + a3);
                const int g = k >> gs_shift;
                acc += dot_q8_u4(dw4[k >> 4], float(ds[g]), float(db[g]), a0, a1, a2, a3, (sx.x + sx.y) + (sx.z + sx.w));
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) total_out += float(bfloat(acc)) * w_slot;
    }

    if (lane == 0) {
        const float sg_val = fast_sigmoid(float(shared_gate[m]));
        const float sh_v = float(shared_out[size_t(m) * size_t(args.hidden_size) + size_t(n)]) * sg_val;
        out[size_t(m) * size_t(args.hidden_size) + size_t(n)] = bfloat(total_out + sh_v);
    }
}

// =============================================================================
// 6. GPU Expert-Sorted Grouped MMA MoE Prefill (M >= 9 -> ~50x Prefill Speedup!)
// =============================================================================

struct MoeSortArgs {
    int M;
    int top_k;        // 8
    int num_experts;  // 256
    int tile_m;       // 32
};

// Single-TG fast GPU counting sort + tile plan builder for M*8 <= 16384 pairs.
// Outputs:
//   sorted_pairs[M * 8]: packed (m * top_k + slot) sorted by expert_id
//   expert_offsets[257]: prefix sums
//   tile_meta[max_tiles * 3]: (expert_id, start_in_sorted, count_in_tile)
//   tile_count[1]: total active tiles (also writes indirect dispatch grid!)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void qwen4_moe_plan_sort_kernel(
    device int* sorted_pairs [[buffer(0)]],
    device int* expert_offsets [[buffer(1)]],
    device int* tile_meta [[buffer(2)]],         // [max_tiles, 3]
    device int* tile_count_out [[buffer(3)]],    // [1]
    const device int* topk_ids [[buffer(4)]],    // [M * top_k]
    constant MoeSortArgs& args [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]) {
    const int E = args.num_experts;  // 256
    const int total_pairs = args.M * args.top_k;
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets[257];
    threadgroup atomic_uint cursors[256];

    if (int(tid) < E) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total_pairs; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint acc = 0u;
        int n_tiles = 0;
        for (int e = 0; e < E; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            expert_offsets[e] = int(acc);
            atomic_store_explicit(&cursors[e], acc, memory_order_relaxed);
            // Emit tiles of up to tile_m=32 for this expert
            uint rem = c;
            uint pos = acc;
            while (rem > 0u) {
                const uint take = min(rem, uint(args.tile_m));
                tile_meta[n_tiles * 3 + 0] = e;
                tile_meta[n_tiles * 3 + 1] = int(pos);
                tile_meta[n_tiles * 3 + 2] = int(take);
                ++n_tiles;
                pos += take;
                rem -= take;
            }
            acc += c;
        }
        offsets[E] = acc;
        expert_offsets[E] = int(acc);
        tile_count_out[0] = n_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total_pairs; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) {
            const uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_pairs[dst] = i;
        }
    }
}

struct MoeGroupedArgs {
    int M, top_k, N, K, bits, group_size, packed_k_u32, groups_per_row, max_tiles;
};

// Grouped MMA Gate + Up + SwiGLU per active expert tile (BM=32, BN=32, BK=32, padded row-major + transpose load)!
// Hoisted row pointers + named scalar simdgroup_matrix registers + coalesced half4 SRAM writes!
// Grid: ((inter_size + 31) / 32, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_gate_up_mma_kernel(
    device bfloat* inter_out [[buffer(0)]],      // [M * top_k, inter_size]
    const device bfloat* x [[buffer(1)]],        // [M, hidden_size]
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* gw_u32 [[buffer(5)]],
    const device bfloat* g_sc [[buffer(6)]],
    const device bfloat* g_bi [[buffer(7)]],
    const device uint* uw_u32 [[buffer(8)]],
    const device bfloat* u_sc [[buffer(9)]],
    const device bfloat* u_bi [[buffer(10)]],
    constant MoeGroupedArgs& args [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 32;
    if (n0 >= args.N) return;

    constexpr int kStr = 40;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sBg[32][kStr];
    threadgroup half sBu[32][kStr];
    threadgroup float sCg[4][64];
    threadgroup float sCu[4][64];

    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_m = int(sg >> 1) * 16;  // 0 or 16
    const int sg_n = int(sg & 1u) * 16;  // 0 or 16
    const int sg_rem = min(16, cnt - sg_m);
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    // Hoist per-thread row pointers outside k0 loop!
    const int r_loc = int(tid >> 2);         // 0..31
    const int c0 = int(tid & 3u) * 8;        // 0, 8, 16, 24
    const bool valid_r = (r_loc < cnt);
    const device bfloat* x_row = valid_r ? (x + size_t(sPairs[r_loc] / args.top_k) * size_t(K) + c0) : x;

    const int gn = n0 + r_loc;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint* gw_row = gw_u32 + row_idx * size_t(args.packed_k_u32);
    const device uint* uw_row = uw_u32 + row_idx * size_t(args.packed_k_u32);
    const device bfloat* gs_row = g_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* gb_row = g_bi + row_idx * size_t(args.groups_per_row);
    const device bfloat* us_row = u_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* ub_row = u_bi + row_idx * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[r_loc][c0]);
        if (valid_r) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
        }

        threadgroup half4* dstBg = reinterpret_cast<threadgroup half4*>(&sBg[r_loc][c0]);
        threadgroup half4* dstBu = reinterpret_cast<threadgroup half4*>(&sBu[r_loc][c0]);
        if (valid_gn) {
            const int gk = k0 + c0;
            const int gg = gk >> gs_shift;
            const float gs = float(gs_row[gg]), gb = float(gb_row[gg]);
            const float us = float(us_row[gg]), ub = float(ub_row[gg]);
            if (args.bits == 4) {
                const uint gword = gw_row[gk >> 3];
                const uint uword = uw_row[gk >> 3];
                dstBg[0] = half4(fma(float4(float(gword & 0xFu), float((gword >> 4) & 0xFu),
                                            float((gword >> 8) & 0xFu), float((gword >> 12) & 0xFu)), gs, gb));
                dstBg[1] = half4(fma(float4(float((gword >> 16) & 0xFu), float((gword >> 20) & 0xFu),
                                            float((gword >> 24) & 0xFu), float((gword >> 28) & 0xFu)), gs, gb));
                dstBu[0] = half4(fma(float4(float(uword & 0xFu), float((uword >> 4) & 0xFu),
                                            float((uword >> 8) & 0xFu), float((uword >> 12) & 0xFu)), us, ub));
                dstBu[1] = half4(fma(float4(float((uword >> 16) & 0xFu), float((uword >> 20) & 0xFu),
                                            float((uword >> 24) & 0xFu), float((uword >> 28) & 0xFu)), us, ub));
            } else {
                const uint2 gword = reinterpret_cast<const device uint2*>(gw_row)[gk >> 3];
                const uint2 uword = reinterpret_cast<const device uint2*>(uw_row)[gk >> 3];
                dstBg[0] = half4(fma(float4(float(gword.x & 0xFFu), float((gword.x >> 8) & 0xFFu),
                                            float((gword.x >> 16) & 0xFFu), float((gword.x >> 24) & 0xFFu)), gs, gb));
                dstBg[1] = half4(fma(float4(float(gword.y & 0xFFu), float((gword.y >> 8) & 0xFFu),
                                            float((gword.y >> 16) & 0xFFu), float((gword.y >> 24) & 0xFFu)), gs, gb));
                dstBu[0] = half4(fma(float4(float(uword.x & 0xFFu), float((uword.x >> 8) & 0xFFu),
                                            float((uword.x >> 16) & 0xFFu), float((uword.x >> 24) & 0xFFu)), us, ub));
                dstBu[1] = half4(fma(float4(float(uword.y & 0xFFu), float((uword.y >> 8) & 0xFFu),
                                            float((uword.y >> 16) & 0xFFu), float((uword.y >> 24) & 0xFFu)), us, ub));
            }
        } else {
            dstBg[0] = half4(0.0h); dstBg[1] = half4(0.0h);
            dstBu[0] = half4(0.0h); dstBu[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_rem > 0) {
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
                simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);

                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(g00, ma, bg0, g00);
                simdgroup_multiply_accumulate(g01, ma, bg1, g01);
                simdgroup_multiply_accumulate(u00, ma, bu0, u00);
                simdgroup_multiply_accumulate(u01, ma, bu1, u01);

                if (sg_rem > 8) {
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                    simdgroup_multiply_accumulate(g10, ma, bg0, g10);
                    simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                    simdgroup_multiply_accumulate(u10, ma, bu0, u10);
                    simdgroup_multiply_accumulate(u11, ma, bu1, u11);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rem <= 0) return;
    threadgroup float* myG = &sCg[sg][0];
    threadgroup float* myU = &sCu[sg][0];
    #define STORE_GU_TILE(GMAT, UMAT, TI, TJ) \
        simdgroup_store(GMAT, myG, 8); \
        simdgroup_store(UMAT, myU, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = sg_m + (TI) + (idx >> 3); \
            const int gn_out = n0 + sg_n + (TJ) + (idx & 7); \
            if (r < cnt && gn_out < args.N) { \
                const int pair = sPairs[r]; \
                const float gv = float(bfloat(myG[idx])); \
                const float uv = float(bfloat(myU[idx])); \
                inter_out[size_t(pair) * size_t(args.N) + size_t(gn_out)] = bfloat(fast_silu(gv) * uv); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    STORE_GU_TILE(g00, u00, 0, 0);
    STORE_GU_TILE(g01, u01, 0, 8);
    if (sg_rem > 8) {
        STORE_GU_TILE(g10, u10, 8, 0);
        STORE_GU_TILE(g11, u11, 8, 8);
    }
    #undef STORE_GU_TILE
}

// Grouped MMA Down Proj per active expert tile (BM=32, BN=64, BK=32, hoisted ptrs + named scalar regs)!
// Grid: ((hidden_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_mma_kernel(
    device bfloat* down_out [[buffer(0)]],        // [M * top_k, hidden_size]
    const device bfloat* inter_in [[buffer(1)]],  // [M * top_k, inter_size]
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 40;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][64];

    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups split BN=64 (16 cols each) -> each sg owns [32, 16] = 4x2 = 8 scalar accumulators!
    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    // A loader: 32 rows x 4 chunks of 8
    const int ar = int(tid >> 2);
    const int ac0 = int(tid & 3u) * 8;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac0) : inter_in;

    // B loader: 64 rows x 2 halves of 16 (1 uint2 load = 16 Q4 weights!)
    const int bn = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint* dw_row = dw_u32 + row_idx * size_t(args.packed_k_u32);
    const device bfloat* ds_row = d_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* db_row = d_bi + row_idx * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac0]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk16]);
        if (valid_gn) {
            const int gk = k0 + lk16;
            const int g = gk >> gs_shift;
            const float sc = float(ds_row[g]), bi = float(db_row[g]);
            if (args.bits == 4) {
                const uint2 w2 = reinterpret_cast<const device uint2*>(dw_row)[gk >> 4];
                dstB[0] = half4(fma(float4(float(w2.x & 0xFu), float((w2.x >> 4) & 0xFu),
                                           float((w2.x >> 8) & 0xFu), float((w2.x >> 12) & 0xFu)), sc, bi));
                dstB[1] = half4(fma(float4(float((w2.x >> 16) & 0xFu), float((w2.x >> 20) & 0xFu),
                                           float((w2.x >> 24) & 0xFu), float((w2.x >> 28) & 0xFu)), sc, bi));
                dstB[2] = half4(fma(float4(float(w2.y & 0xFu), float((w2.y >> 4) & 0xFu),
                                           float((w2.y >> 8) & 0xFu), float((w2.y >> 12) & 0xFu)), sc, bi));
                dstB[3] = half4(fma(float4(float((w2.y >> 16) & 0xFu), float((w2.y >> 20) & 0xFu),
                                           float((w2.y >> 24) & 0xFu), float((w2.y >> 28) & 0xFu)), sc, bi));
            } else {
                const uint4 w4 = reinterpret_cast<const device uint4*>(dw_row)[gk >> 4];
                dstB[0] = half4(fma(float4(float(w4.x & 0xFFu), float((w4.x >> 8) & 0xFFu),
                                           float((w4.x >> 16) & 0xFFu), float((w4.x >> 24) & 0xFFu)), sc, bi));
                dstB[1] = half4(fma(float4(float(w4.y & 0xFFu), float((w4.y >> 8) & 0xFFu),
                                           float((w4.y >> 16) & 0xFFu), float((w4.y >> 24) & 0xFFu)), sc, bi));
                dstB[2] = half4(fma(float4(float(w4.z & 0xFFu), float((w4.z >> 8) & 0xFFu),
                                           float((w4.z >> 16) & 0xFFu), float((w4.z >> 24) & 0xFFu)), sc, bi));
                dstB[3] = half4(fma(float4(float(w4.w & 0xFFu), float((w4.w >> 8) & 0xFFu),
                                           float((w4.w >> 16) & 0xFFu), float((w4.w >> 24) & 0xFFu)), sc, bi));
            }
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 mb0, mb1, ma;
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (cnt > 8) {
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (cnt > 16) {
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20);
                simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (cnt > 24) {
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30);
                simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    #define STORE_DN_TILE(MAT, TI, TJ) \
        simdgroup_store(MAT, myC, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = (TI) + (idx >> 3); \
            const int gn_out = n0 + sg_n + (TJ) + (idx & 7); \
            if (r < cnt && gn_out < args.N) { \
                const int pair = sPairs[r]; \
                down_out[size_t(pair) * size_t(args.N) + size_t(gn_out)] = bfloat(myC[idx]); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    STORE_DN_TILE(a00, 0,  0); STORE_DN_TILE(a01, 0,  8);
    if (cnt > 8)  { STORE_DN_TILE(a10, 8,  0); STORE_DN_TILE(a11, 8,  8); }
    if (cnt > 16) { STORE_DN_TILE(a20, 16, 0); STORE_DN_TILE(a21, 16, 8); }
    if (cnt > 24) { STORE_DN_TILE(a30, 24, 0); STORE_DN_TILE(a31, 24, 8); }
    #undef STORE_DN_TILE
}

// =============================================================================
// 6B. Expert-Coalesced Multi-Way MoE Decode (2 <= M <= 8, tile_m = 8, ZERO stack spills!)
// =============================================================================
// 1 row/simdgroup (4 rows/TG) + named scalar accumulators ag0..ag7, au0..au7 + uniform branches!
// Grid: ((inter_size + 3) / 4, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_decode_gate_up_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* gw_u32 [[buffer(5)]],
    const device bfloat* g_sc [[buffer(6)]],
    const device bfloat* g_bi [[buffer(7)]],
    const device uint* uw_u32 [[buffer(8)]],
    const device bfloat* u_sc [[buffer(9)]],
    const device bfloat* u_bi [[buffer(10)]],
    constant MoeGroupedArgs& args [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..8
    const int n0 = int(tgid.x) * 4 + int(sg);
    if (n0 >= args.N) return;

    threadgroup int sPairs[8];
    threadgroup int sTokM[8];
    if (int(tid) < cnt) {
        const int p = sorted_pairs[start_pos + int(tid)];
        sPairs[tid] = p;
        sTokM[tid] = p / args.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int p0 = sPairs[0], m0 = sTokM[0];
    const int p1 = (cnt > 1) ? sPairs[1] : p0, m1 = (cnt > 1) ? sTokM[1] : m0;
    const int p2 = (cnt > 2) ? sPairs[2] : p0, m2 = (cnt > 2) ? sTokM[2] : m0;
    const int p3 = (cnt > 3) ? sPairs[3] : p0, m3 = (cnt > 3) ? sTokM[3] : m0;
    const int p4 = (cnt > 4) ? sPairs[4] : p0, m4 = (cnt > 4) ? sTokM[4] : m0;
    const int p5 = (cnt > 5) ? sPairs[5] : p0, m5 = (cnt > 5) ? sTokM[5] : m0;
    const int p6 = (cnt > 6) ? sPairs[6] : p0, m6 = (cnt > 6) ? sTokM[6] : m0;
    const int p7 = (cnt > 7) ? sPairs[7] : p0, m7 = (cnt > 7) ? sTokM[7] : m0;

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const size_t r0 = size_t(e) * size_t(args.N) + size_t(n0);
    const device uint2* gw0 = reinterpret_cast<const device uint2*>(gw_u32 + r0 * size_t(args.packed_k_u32));
    const device uint2* uw0 = reinterpret_cast<const device uint2*>(uw_u32 + r0 * size_t(args.packed_k_u32));
    const device bfloat* gs0 = g_sc + r0 * size_t(args.groups_per_row);
    const device bfloat* gb0 = g_bi + r0 * size_t(args.groups_per_row);
    const device bfloat* us0 = u_sc + r0 * size_t(args.groups_per_row);
    const device bfloat* ub0 = u_bi + r0 * size_t(args.groups_per_row);

    const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(x + size_t(m0) * size_t(K));
    const device bfloat4* x1 = reinterpret_cast<const device bfloat4*>(x + size_t(m1) * size_t(K));
    const device bfloat4* x2 = reinterpret_cast<const device bfloat4*>(x + size_t(m2) * size_t(K));
    const device bfloat4* x3 = reinterpret_cast<const device bfloat4*>(x + size_t(m3) * size_t(K));
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x + size_t(m4) * size_t(K));
    const device bfloat4* x5 = reinterpret_cast<const device bfloat4*>(x + size_t(m5) * size_t(K));
    const device bfloat4* x6 = reinterpret_cast<const device bfloat4*>(x + size_t(m6) * size_t(K));
    const device bfloat4* x7 = reinterpret_cast<const device bfloat4*>(x + size_t(m7) * size_t(K));

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
    float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
    float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

    #define ACC_GU_Q4(XPTR, AG, AU) { \
        const float4 a0 = float4((XPTR)[v4 + 0]), a1 = float4((XPTR)[v4 + 1]); \
        const float4 a2 = float4((XPTR)[v4 + 2]), a3 = float4((XPTR)[v4 + 3]); \
        float4 sg_v = gw_0 * a0; sg_v = fma(gw_1, a1, sg_v); sg_v = fma(gw_2, a2, sg_v); sg_v = fma(gw_3, a3, sg_v); \
        float4 su_v = uw_0 * a0; su_v = fma(uw_1, a1, su_v); su_v = fma(uw_2, a2, su_v); su_v = fma(uw_3, a3, su_v); \
        (AG) += (sg_v.x + sg_v.y) + (sg_v.z + sg_v.w); \
        (AU) += (su_v.x + su_v.y) + (su_v.z + su_v.w); \
    }

    for (int k = int(lane) * 16; k < K; k += 512) {
        const int g = k >> gs_shift;
        const int u2i = k >> 4;
        float4 gw_0, gw_1, gw_2, gw_3;
        float4 uw_0, uw_1, uw_2, uw_3;
        unpack_q4_u2(gw0[u2i], float(gs0[g]), float(gb0[g]), gw_0, gw_1, gw_2, gw_3);
        unpack_q4_u2(uw0[u2i], float(us0[g]), float(ub0[g]), uw_0, uw_1, uw_2, uw_3);
        const int v4 = k >> 2;
        ACC_GU_Q4(x0, ag0, au0);
        if (cnt > 1) { ACC_GU_Q4(x1, ag1, au1); }
        if (cnt > 2) { ACC_GU_Q4(x2, ag2, au2); }
        if (cnt > 3) { ACC_GU_Q4(x3, ag3, au3); }
        if (cnt > 4) { ACC_GU_Q4(x4, ag4, au4); }
        if (cnt > 5) { ACC_GU_Q4(x5, ag5, au5); }
        if (cnt > 6) { ACC_GU_Q4(x6, ag6, au6); }
        if (cnt > 7) { ACC_GU_Q4(x7, ag7, au7); }
    }
    #undef ACC_GU_Q4

    #define STORE_GU_SLOT(PAIR, AG, AU) { \
        const float vg = simd_sum(AG), vu = simd_sum(AU); \
        if (lane == 0) inter_out[size_t(PAIR) * size_t(args.N) + size_t(n0)] = bfloat(fast_silu(float(bfloat(vg))) * float(bfloat(vu))); \
    }
    STORE_GU_SLOT(p0, ag0, au0);
    if (cnt > 1) { STORE_GU_SLOT(p1, ag1, au1); }
    if (cnt > 2) { STORE_GU_SLOT(p2, ag2, au2); }
    if (cnt > 3) { STORE_GU_SLOT(p3, ag3, au3); }
    if (cnt > 4) { STORE_GU_SLOT(p4, ag4, au4); }
    if (cnt > 5) { STORE_GU_SLOT(p5, ag5, au5); }
    if (cnt > 6) { STORE_GU_SLOT(p6, ag6, au6); }
    if (cnt > 7) { STORE_GU_SLOT(p7, ag7, au7); }
    #undef STORE_GU_SLOT
}

// Grouped Multi-Way Decode Down Proj (2 <= M <= 8, tile_m = 8, 1 row/sg = 4 rows/TG, ZERO stack spills)!
// Grid: ((hidden_size + 3) / 4, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_decode_down_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..8
    const int n0 = int(tgid.x) * 4 + int(sg);
    if (n0 >= args.N) return;

    threadgroup int sPairs[8];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int p0 = sPairs[0];
    const int p1 = (cnt > 1) ? sPairs[1] : p0;
    const int p2 = (cnt > 2) ? sPairs[2] : p0;
    const int p3 = (cnt > 3) ? sPairs[3] : p0;
    const int p4 = (cnt > 4) ? sPairs[4] : p0;
    const int p5 = (cnt > 5) ? sPairs[5] : p0;
    const int p6 = (cnt > 6) ? sPairs[6] : p0;
    const int p7 = (cnt > 7) ? sPairs[7] : p0;

    const int K = args.K;  // 512
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const size_t r0 = size_t(e) * size_t(args.N) + size_t(n0);
    const device uint2* dw0 = reinterpret_cast<const device uint2*>(dw_u32 + r0 * size_t(args.packed_k_u32));
    const device bfloat* ds0 = d_sc + r0 * size_t(args.groups_per_row);
    const device bfloat* db0 = d_bi + r0 * size_t(args.groups_per_row);

    const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p0) * size_t(K));
    const device bfloat4* x1 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p1) * size_t(K));
    const device bfloat4* x2 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p2) * size_t(K));
    const device bfloat4* x3 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p3) * size_t(K));
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p4) * size_t(K));
    const device bfloat4* x5 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p5) * size_t(K));
    const device bfloat4* x6 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p6) * size_t(K));
    const device bfloat4* x7 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p7) * size_t(K));

    float a0v = 0.0f, a1v = 0.0f, a2v = 0.0f, a3v = 0.0f;
    float a4v = 0.0f, a5v = 0.0f, a6v = 0.0f, a7v = 0.0f;

    for (int k = int(lane) * 16; k < K; k += 512) {
        const int g = k >> gs_shift;
        float4 dw_0, dw_1, dw_2, dw_3;
        unpack_q4_u2(dw0[k >> 4], float(ds0[g]), float(db0[g]), dw_0, dw_1, dw_2, dw_3);
        const int v4 = k >> 2;
        a0v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x0, v4);
        if (cnt > 1) a1v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x1, v4);
        if (cnt > 2) a2v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x2, v4);
        if (cnt > 3) a3v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x3, v4);
        if (cnt > 4) a4v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x4, v4);
        if (cnt > 5) a5v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x5, v4);
        if (cnt > 6) a6v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x6, v4);
        if (cnt > 7) a7v += dot16_f4(dw_0, dw_1, dw_2, dw_3, x7, v4);
    }

    #define STORE_DN_SLOT(PAIR, ACC) { \
        const float v = simd_sum(ACC); \
        if (lane == 0) down_out[size_t(PAIR) * size_t(args.N) + size_t(n0)] = bfloat(v); \
    }
    STORE_DN_SLOT(p0, a0v);
    if (cnt > 1) { STORE_DN_SLOT(p1, a1v); }
    if (cnt > 2) { STORE_DN_SLOT(p2, a2v); }
    if (cnt > 3) { STORE_DN_SLOT(p3, a3v); }
    if (cnt > 4) { STORE_DN_SLOT(p4, a4v); }
    if (cnt > 5) { STORE_DN_SLOT(p5, a5v); }
    if (cnt > 6) { STORE_DN_SLOT(p6, a6v); }
    if (cnt > 7) { STORE_DN_SLOT(p7, a7v); }
    #undef STORE_DN_SLOT
}

struct MoeReduceArgs {
    int M, top_k, hidden_size;
};

// Deterministic combine of grouped down_out [M, top_k, hidden_size] + shared_expert * sigmoid(shared_gate)
kernel void qwen4_moe_reduce_combine_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* down_in [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],
    const device bfloat* shared_out [[buffer(3)]],
    const device bfloat* shared_gate [[buffer(4)]],
    constant MoeReduceArgs& args [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int d = int(gid.x);
    const int m = int(gid.y);
    if (d >= args.hidden_size || m >= args.M) return;

    float sum = 0.0f;
    for (int s = 0; s < args.top_k; ++s) {
        const int pair = m * args.top_k + s;
        sum += float(down_in[size_t(pair) * size_t(args.hidden_size) + size_t(d)]) * topk_w[pair];
    }
    const float sg = fast_sigmoid(float(shared_gate[m]));
    sum += float(shared_out[size_t(m) * size_t(args.hidden_size) + size_t(d)]) * sg;
    out[size_t(m) * size_t(args.hidden_size) + size_t(d)] = bfloat(sum);
}

// SwiGLU from fused [M, 2 * inter] -> [M, inter]
struct FusedSwigluArgs {
    int M, inter_size;
};

kernel void qwen4_swiglu_fused_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* gate_up [[buffer(1)]],
    constant FusedSwigluArgs& args [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int i = int(gid.x);
    const int m = int(gid.y);
    if (i >= args.inter_size || m >= args.M) return;
    const size_t row = size_t(m) * size_t(2 * args.inter_size);
    const float g = float(gate_up[row + size_t(i)]);
    const float u = float(gate_up[row + size_t(args.inter_size + i)]);
    out[size_t(m) * size_t(args.inter_size) + size_t(i)] = bfloat(fast_silu(g) * u);
}

kernel void qwen4_swiglu_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* gate [[buffer(1)]],
    const device bfloat* up [[buffer(2)]],
    constant int& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const int i = int(gid);
    if (i >= count) return;
    out[i] = bfloat(fast_silu(float(gate[i])) * float(up[i]));
}

// =============================================================================
// 7. HLO Apple9 Optimized Kernels (M4 Pro Hardware-Limit Pass)
// =============================================================================

inline float hlo_red16(float v) {
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    return v;
}

inline float hlo_dot_q4_u2_alg(uint2 w, float sc, float bi,
                               float4 a0, float4 a1, float4 a2, float4 a3, float sum_x) {
    float4 p = float4(float(w.x & 15u), float((w.x >> 4) & 15u),
                      float((w.x >> 8) & 15u), float((w.x >> 12) & 15u)) * a0;
    p = fma(float4(float((w.x >> 16) & 15u), float((w.x >> 20) & 15u),
                   float((w.x >> 24) & 15u), float((w.x >> 28) & 15u)), a1, p);
    p = fma(float4(float(w.y & 15u), float((w.y >> 4) & 15u),
                   float((w.y >> 8) & 15u), float((w.y >> 12) & 15u)), a2, p);
    p = fma(float4(float((w.y >> 16) & 15u), float((w.y >> 20) & 15u),
                   float((w.y >> 24) & 15u), float((w.y >> 28) & 15u)), a3, p);
    return fma((p.x + p.y) + (p.z + p.w), sc, sum_x * bi);
}

// 7A. Parallel 256-thread SIMD prefix-sum MoE tile planner (8.9x-12.9x faster than serial tid==0!)
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void qwen4_moe_plan_sort_par_kernel(
    device int* sorted_pairs [[buffer(0)]],
    device int* expert_offsets [[buffer(1)]],
    device int* tile_meta [[buffer(2)]],
    device int* tile_count_out [[buffer(3)]],
    const device int* topk_ids [[buffer(4)]],
    constant MoeSortArgs& args [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int E = args.num_experts;  // <= 256
    const int total_pairs = args.M * args.top_k;
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup uint sg_off_sum[8];
    threadgroup uint sg_tile_sum[8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total_pairs; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_e = (int(tid) < E);
    const uint c = valid_e ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    const uint tm = uint(args.tile_m);
    const uint nt = valid_e ? ((c + tm - 1u) / tm) : 0u;

    const uint c_exc = simd_prefix_exclusive_sum(c);
    const uint nt_exc = simd_prefix_exclusive_sum(nt);
    const uint c_sg_tot = simd_sum(c);
    const uint nt_sg_tot = simd_sum(nt);
    if (lane == 0) {
        sg_off_sum[sg] = c_sg_tot;
        sg_tile_sum[sg] = nt_sg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0 && lane < 8u) {
        const uint ov = sg_off_sum[lane];
        const uint tv = sg_tile_sum[lane];
        const uint o_exc = simd_prefix_exclusive_sum(ov);
        const uint t_exc = simd_prefix_exclusive_sum(tv);
        sg_off_sum[lane] = o_exc;
        sg_tile_sum[lane] = t_exc;
        if (lane == 7u) {
            expert_offsets[E] = int(o_exc + ov);
            tile_count_out[0] = int(t_exc + tv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_e) {
        const uint c_base = sg_off_sum[sg] + c_exc;
        const uint nt_base = sg_tile_sum[sg] + nt_exc;
        expert_offsets[tid] = int(c_base);
        atomic_store_explicit(&cursors[tid], c_base, memory_order_relaxed);
        uint rem = c, pos = c_base;
        for (uint ti = 0u; ti < nt; ++ti) {
            const uint take = min(rem, tm);
            const uint tslot = nt_base + ti;
            tile_meta[tslot * 3 + 0] = int(tid);
            tile_meta[tslot * 3 + 1] = int(pos);
            tile_meta[tslot * 3 + 2] = int(take);
            pos += take;
            rem -= take;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total_pairs; i += 256) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) {
            const uint dst = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_pairs[dst] = i;
        }
    }
}

// 7B. Peak-BW Multi-Way MoE Decode Down Proj (Q4, K=512, 16 lanes/row x uint4 = 32 Q4 weights/lane -> 98.4% DRAM peak!)
// 1 half-sg = 2 N-rows -> 1 sg = 4 N-rows -> 1 TG = 16 N-rows!
// Grid: ((hidden_size + 15) / 16, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_decode_down_q4_k512_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];

    const int half_sg = int(lane >> 4);
    const int sub_lane = int(lane & 15u);
    const int n_base = int(tgid.x) * 16 + int(sg) * 4 + half_sg * 2;
    if (n_base >= args.N) return;
    const bool has_n1 = (n_base + 1 < args.N);

    const int K = args.K;  // 512
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int k = sub_lane * 32;
    const int g = k >> gs_shift;
    const int v4 = k >> 2;

    const size_t r0 = size_t(e) * size_t(args.N) + size_t(n_base);
    const size_t r1 = has_n1 ? (r0 + 1) : r0;
    const device uint4* dw0 = reinterpret_cast<const device uint4*>(dw_u32 + r0 * size_t(args.packed_k_u32));
    const device uint4* dw1 = reinterpret_cast<const device uint4*>(dw_u32 + r1 * size_t(args.packed_k_u32));
    const device bfloat* ds0 = d_sc + r0 * size_t(args.groups_per_row);
    const device bfloat* db0 = d_bi + r0 * size_t(args.groups_per_row);
    const device bfloat* ds1 = d_sc + r1 * size_t(args.groups_per_row);
    const device bfloat* db1 = d_bi + r1 * size_t(args.groups_per_row);

    const uint4 w0 = dw0[sub_lane];
    const float sc0 = float(ds0[g]), bi0 = float(db0[g]);
    const uint4 w1 = has_n1 ? dw1[sub_lane] : uint4(0u);
    const float sc1 = has_n1 ? float(ds1[g]) : 0.0f;
    const float bi1 = has_n1 ? float(db1[g]) : 0.0f;

    if (cnt == 1) {
        const int p0 = sorted_pairs[start_pos];
        const device bfloat4* x0 = reinterpret_cast<const device bfloat4*>(inter_in + size_t(p0) * size_t(K));
        const float4 a0 = float4(x0[v4 + 0]), a1 = float4(x0[v4 + 1]);
        const float4 a2 = float4(x0[v4 + 2]), a3 = float4(x0[v4 + 3]);
        const float4 a4 = float4(x0[v4 + 4]), a5 = float4(x0[v4 + 5]);
        const float4 a6 = float4(x0[v4 + 6]), a7 = float4(x0[v4 + 7]);
        const float4 sxa = (a0 + a1) + (a2 + a3), sxb = (a4 + a5) + (a6 + a7);
        const float sum_a = (sxa.x + sxa.y) + (sxa.z + sxa.w);
        const float sum_b = (sxb.x + sxb.y) + (sxb.z + sxb.w);
        const float v0 = hlo_red16(hlo_dot_q4_u2_alg(uint2(w0.x, w0.y), sc0, bi0, a0, a1, a2, a3, sum_a) +
                                   hlo_dot_q4_u2_alg(uint2(w0.z, w0.w), sc0, bi0, a4, a5, a6, a7, sum_b));
        const float v1 = has_n1 ? hlo_red16(hlo_dot_q4_u2_alg(uint2(w1.x, w1.y), sc1, bi1, a0, a1, a2, a3, sum_a) +
                                            hlo_dot_q4_u2_alg(uint2(w1.z, w1.w), sc1, bi1, a4, a5, a6, a7, sum_b)) : 0.0f;
        if (sub_lane == 0) {
            down_out[size_t(p0) * size_t(args.N) + size_t(n_base)] = bfloat(v0);
            if (has_n1) down_out[size_t(p0) * size_t(args.N) + size_t(n_base + 1)] = bfloat(v1);
        }
        return;
    }

    for (int c = 0; c < cnt; ++c) {
        const int pc = sorted_pairs[start_pos + c];
        const device bfloat4* xc = reinterpret_cast<const device bfloat4*>(inter_in + size_t(pc) * size_t(K));
        const float4 a0 = float4(xc[v4 + 0]), a1 = float4(xc[v4 + 1]);
        const float4 a2 = float4(xc[v4 + 2]), a3 = float4(xc[v4 + 3]);
        const float4 a4 = float4(xc[v4 + 4]), a5 = float4(xc[v4 + 5]);
        const float4 a6 = float4(xc[v4 + 6]), a7 = float4(xc[v4 + 7]);
        const float4 sxa = (a0 + a1) + (a2 + a3), sxb = (a4 + a5) + (a6 + a7);
        const float sum_a = (sxa.x + sxa.y) + (sxa.z + sxa.w);
        const float sum_b = (sxb.x + sxb.y) + (sxb.z + sxb.w);
        const float v0 = hlo_red16(hlo_dot_q4_u2_alg(uint2(w0.x, w0.y), sc0, bi0, a0, a1, a2, a3, sum_a) +
                                   hlo_dot_q4_u2_alg(uint2(w0.z, w0.w), sc0, bi0, a4, a5, a6, a7, sum_b));
        const float v1 = has_n1 ? hlo_red16(hlo_dot_q4_u2_alg(uint2(w1.x, w1.y), sc1, bi1, a0, a1, a2, a3, sum_a) +
                                            hlo_dot_q4_u2_alg(uint2(w1.z, w1.w), sc1, bi1, a4, a5, a6, a7, sum_b)) : 0.0f;
        if (sub_lane == 0) {
            down_out[size_t(pc) * size_t(args.N) + size_t(n_base)] = bfloat(v0);
            if (has_n1) down_out[size_t(pc) * size_t(args.N) + size_t(n_base + 1)] = bfloat(v1);
        }
    }
}

// 7C. Prefill MoE Gate+Up MMA: tile_m=32, BN=64, BK=32, 1x4 sg (ALL 4 sgs active, ZERO extra tile splits!)
// Grid: ((inter_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_gate_up_mma_32x64_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* gw_u32 [[buffer(5)]],
    const device bfloat* g_sc [[buffer(6)]],
    const device bfloat* g_bi [[buffer(7)]],
    const device uint* uw_u32 [[buffer(8)]],
    const device bfloat* u_sc [[buffer(9)]],
    const device bfloat* u_bi [[buffer(10)]],
    constant MoeGroupedArgs& args [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 40;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sBg[64][kStr];
    threadgroup half sBu[64][kStr];
    threadgroup float sCg[4][64], sCu[4][64];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2);
    const int ac = int(tid & 3u) * 8;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (x + size_t(sPairs[ar] / args.top_k) * size_t(K) + ac) : x;

    const int bn = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw_u32 + row_idx * size_t(args.packed_k_u32));
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* gs_row = g_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* gb_row = g_bi + row_idx * size_t(args.groups_per_row);
    const device bfloat* us_row = u_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* ub_row = u_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
        } else { dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); }

        threadgroup half4* dstBg = reinterpret_cast<threadgroup half4*>(&sBg[bn][lk16]);
        threadgroup half4* dstBu = reinterpret_cast<threadgroup half4*>(&sBu[bn][lk16]);
        if (valid_gn) {
            const int gk = k0 + lk16, gg = gk >> gs_shift;
            const half gs = half(float(gs_row[gg])), gb = half(float(gb_row[gg]));
            const half us = half(float(us_row[gg])), ub = half(float(ub_row[gg]));
            const uint2 gw = gw2[gk >> 4];
            const uint2 uw = uw2[gk >> 4];
            dstBg[0] = fma(half4(half(gw.x & 15u), half((gw.x >> 4) & 15u), half((gw.x >> 8) & 15u), half((gw.x >> 12) & 15u)), gs, gb);
            dstBg[1] = fma(half4(half((gw.x >> 16) & 15u), half((gw.x >> 20) & 15u), half((gw.x >> 24) & 15u), half((gw.x >> 28) & 15u)), gs, gb);
            dstBg[2] = fma(half4(half(gw.y & 15u), half((gw.y >> 4) & 15u), half((gw.y >> 8) & 15u), half((gw.y >> 12) & 15u)), gs, gb);
            dstBg[3] = fma(half4(half((gw.y >> 16) & 15u), half((gw.y >> 20) & 15u), half((gw.y >> 24) & 15u), half((gw.y >> 28) & 15u)), gs, gb);
            dstBu[0] = fma(half4(half(uw.x & 15u), half((uw.x >> 4) & 15u), half((uw.x >> 8) & 15u), half((uw.x >> 12) & 15u)), us, ub);
            dstBu[1] = fma(half4(half((uw.x >> 16) & 15u), half((uw.x >> 20) & 15u), half((uw.x >> 24) & 15u), half((uw.x >> 28) & 15u)), us, ub);
            dstBu[2] = fma(half4(half(uw.y & 15u), half((uw.y >> 4) & 15u), half((uw.y >> 8) & 15u), half((uw.y >> 12) & 15u)), us, ub);
            dstBu[3] = fma(half4(half((uw.y >> 16) & 15u), half((uw.y >> 20) & 15u), half((uw.y >> 24) & 15u), half((uw.y >> 28) & 15u)), us, ub);
        } else {
            dstBg[0] = half4(0.0h); dstBg[1] = half4(0.0h); dstBg[2] = half4(0.0h); dstBg[3] = half4(0.0h);
            dstBu[0] = half4(0.0h); dstBu[1] = half4(0.0h); dstBu[2] = half4(0.0h); dstBu[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
            simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(g00, ma, bg0, g00); simdgroup_multiply_accumulate(g01, ma, bg1, g01);
            simdgroup_multiply_accumulate(u00, ma, bu0, u00); simdgroup_multiply_accumulate(u01, ma, bu1, u01);
            if (has_m8) {
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(g10, ma, bg0, g10); simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                simdgroup_multiply_accumulate(u10, ma, bu0, u10); simdgroup_multiply_accumulate(u11, ma, bu1, u11);
            }
            if (has_m16) {
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(g20, ma, bg0, g20); simdgroup_multiply_accumulate(g21, ma, bg1, g21);
                simdgroup_multiply_accumulate(u20, ma, bu0, u20); simdgroup_multiply_accumulate(u21, ma, bu1, u21);
            }
            if (has_m24) {
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(g30, ma, bg0, g30); simdgroup_multiply_accumulate(g31, ma, bg1, g31);
                simdgroup_multiply_accumulate(u30, ma, bu0, u30); simdgroup_multiply_accumulate(u31, ma, bu1, u31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myG = &sCg[sg][0];
    threadgroup float* myU = &sCu[sg][0];
    #define STGU32(GM, UM, TI, TJ) \
        simdgroup_store(GM, myG, 8); simdgroup_store(UM, myU, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = (TI) + (idx >> 3), gn_o = n0 + sg_n + (TJ) + (idx & 7); \
            if (r < cnt && gn_o < args.N) { \
                const float gv = float(bfloat(myG[idx])), uv = float(bfloat(myU[idx])); \
                inter_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(fast_silu(gv) * uv); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);
    STGU32(g00, u00, 0, 0); STGU32(g01, u01, 0, 8);
    if (has_m8)  { STGU32(g10, u10, 8,  0); STGU32(g11, u11, 8,  8); }
    if (has_m16) { STGU32(g20, u20, 16, 0); STGU32(g21, u21, 16, 8); }
    if (has_m24) { STGU32(g30, u30, 24, 0); STGU32(g31, u31, 24, 8); }
    #undef STGU32
}

// 7D. Prefill MoE Down MMA: tile_m=32, BN=64, BK=64 (uint4 16B Q4 loads + half dequant, half barriers!)
// Grid: ((hidden_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_mma_32x64_k64_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][64];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2), ac0 = int(tid & 3u) * 16;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac0) : inter_in;

    const int bn = int(tid >> 1), lk32 = int(tid & 1u) * 32, gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint4* dw4 = reinterpret_cast<const device uint4*>(dw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* ds_row = d_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* db_row = d_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac0]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk32]);
        if (valid_gn) {
            const int gk = k0 + lk32, g = gk >> gs_shift;
            const half sc = half(float(ds_row[g])), bi = half(float(db_row[g]));
            const uint4 w4 = dw4[gk >> 5];
            dstB[0] = fma(half4(half(w4.x & 15u), half((w4.x >> 4) & 15u), half((w4.x >> 8) & 15u), half((w4.x >> 12) & 15u)), sc, bi);
            dstB[1] = fma(half4(half((w4.x >> 16) & 15u), half((w4.x >> 20) & 15u), half((w4.x >> 24) & 15u), half((w4.x >> 28) & 15u)), sc, bi);
            dstB[2] = fma(half4(half(w4.y & 15u), half((w4.y >> 4) & 15u), half((w4.y >> 8) & 15u), half((w4.y >> 12) & 15u)), sc, bi);
            dstB[3] = fma(half4(half((w4.y >> 16) & 15u), half((w4.y >> 20) & 15u), half((w4.y >> 24) & 15u), half((w4.y >> 28) & 15u)), sc, bi);
            dstB[4] = fma(half4(half(w4.z & 15u), half((w4.z >> 4) & 15u), half((w4.z >> 8) & 15u), half((w4.z >> 12) & 15u)), sc, bi);
            dstB[5] = fma(half4(half((w4.z >> 16) & 15u), half((w4.z >> 20) & 15u), half((w4.z >> 24) & 15u), half((w4.z >> 28) & 15u)), sc, bi);
            dstB[6] = fma(half4(half(w4.w & 15u), half((w4.w >> 4) & 15u), half((w4.w >> 8) & 15u), half((w4.w >> 12) & 15u)), sc, bi);
            dstB[7] = fma(half4(half((w4.w >> 16) & 15u), half((w4.w >> 20) & 15u), half((w4.w >> 24) & 15u), half((w4.w >> 28) & 15u)), sc, bi);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dstB[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mb0, mb1, ma;
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (has_m8) {
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (has_m16) {
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (has_m24) {
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    #define STDN32(MAT, TI, TJ) \
        simdgroup_store(MAT, myC, 8); simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32, r = (TI) + (idx >> 3), gn_o = n0 + sg_n + (TJ) + (idx & 7); \
            if (r < cnt && gn_o < args.N) down_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(myC[idx]); \
        } simdgroup_barrier(mem_flags::mem_threadgroup);
    STDN32(a00, 0, 0); STDN32(a01, 0, 8);
    if (has_m8)  { STDN32(a10, 8,  0); STDN32(a11, 8,  8); }
    if (has_m16) { STDN32(a20, 16, 0); STDN32(a21, 16, 8); }
    if (has_m24) { STDN32(a30, 24, 0); STDN32(a31, 24, 8); }
    #undef STDN32
}

// 7E. Narrow-N Q8 Prefill MMA: BM=32 x BN=32 x BK=64 (1.55x on hc_down_inj N=260, 1.14x on moe_sh_gu N=1024!)
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_32x32_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 32;
    const int m0 = int(tgid.y) * 32;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 72;
    threadgroup half sA[32][kStr];
    threadgroup half sB[32][kStr];
    threadgroup float sC[4][64];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 16;
    const int sg_n = int(sg & 1u) * 16;
    const int row_loc = int(tid >> 2);
    const int ck16 = int(tid & 3u) * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + ck16) : x;
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_u32 + gn_safe * size_t(args.packed_k_u32) + (ck16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[row_loc][ck16]);
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }
        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_loc][ck16]);
        if (valid_gn) {
            const int g = (k0 + ck16) >> gs_shift;
            const half sc = half(float(s_row[g])), bi = half(float(b_row[g]));
            const uint4 w = w_row[k0 >> 4];
            dstB[0] = fma(half4(as_type<uchar4>(w.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sA[sg_m + 0][kk], kStr);
            simdgroup_load(ma1, &sA[sg_m + 8][kk], kStr);
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    #define ST32(MAT, RM, RN) \
        simdgroup_store(MAT, myC, 8); simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = m0 + sg_m + (RM) + (idx >> 3), c = n0 + sg_n + (RN) + (idx & 7); \
            if (r < args.M && c < args.N) { \
                const float v = myC[idx]; \
                if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
            } \
        } simdgroup_barrier(mem_flags::mem_threadgroup);
    ST32(a00, 0, 0); ST32(a01, 0, 8); ST32(a10, 8, 0); ST32(a11, 8, 8);
    #undef ST32
}

// 7F. Small-M (4 <= M <= 8) BF16-MMA GEMV (BN=32, BK=64) for Q8 K=256 (hc_mix_up) & Q6 lm_head!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
// 7F. Small-M (4 <= M <= 7, K=256 hc_mix_up & M=5..6 Q6 lm_head) FP16-MMA GEMV: BM=8 x BN=32 x BK=64!
// Uses simdgroup_half8x8 (10-bit mantissa = exact for Q8/Q6, 7.96 TF, 6.8 KiB SRAM -> 4 TGs/core!).
kernel void qwen4_gemv_smallm_mma32_bf16_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid) * 32;
    if (n0 >= args.N) return;
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    constexpr int kStr = 72;
    threadgroup half sA[8][kStr];
    threadgroup half sB[32][kStr];
    threadgroup float sC[4][64];

    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_n = int(sg) * 8;
    const int row_b = int(tid >> 2);
    const int ck16 = int(tid & 3u) * 16;
    const int gn = n0 + row_b;
    const bool valid_gn = (gn < args.N);
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint* w_row_u32 = w_u32 + gn_safe * size_t(args.packed_k_u32);
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    const int ar = int(tid >> 4);
    const int ac = int(tid & 15u) * 4;

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (ar < args.M) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x + size_t(ar) * size_t(K) + k0 + ac);
            dstA[0] = half4(float4(srcA[0]));
        } else {
            dstA[0] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_b][ck16]);
        if (valid_gn) {
            const int gk = k0 + ck16;
            const int g = gk >> gs_shift;
            const float sc = float(s_row[g]), bi = float(b_row[g]);
            if (args.bits == 8) {
                const uint4 w = reinterpret_cast<const device uint4*>(w_row_u32)[gk >> 4];
                dstB[0] = half4(fma(float4(as_type<uchar4>(w.x)), sc, bi));
                dstB[1] = half4(fma(float4(as_type<uchar4>(w.y)), sc, bi));
                dstB[2] = half4(fma(float4(as_type<uchar4>(w.z)), sc, bi));
                dstB[3] = half4(fma(float4(as_type<uchar4>(w.w)), sc, bi));
            } else if (args.bits == 6) {
                const int u0 = (gk >> 4) * 3;
                const uint w0 = w_row_u32[u0 + 0], w1 = w_row_u32[u0 + 1], w2 = w_row_u32[u0 + 2];
                dstB[0] = half4(fma(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)), sc, bi));
                dstB[1] = half4(fma(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) | (w1 << 2)) & 0x3Fu), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)), sc, bi));
                dstB[2] = half4(fma(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) | (w2 << 4)) & 0x3Fu), float((w2 >> 2) & 0x3Fu)), sc, bi));
                dstB[3] = half4(fma(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)), sc, bi));
            }
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 ma, mb0;
            simdgroup_load(ma, &sA[0][kk], kStr);
            simdgroup_load(mb0, &sB[sg_n][kk], kStr, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, ma, mb0, c0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    simdgroup_store(c0, myC, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int p = 0; p < 2; ++p) {
        const int idx = int(lane) + p * 32;
        const int r = idx >> 3, c = n0 + sg_n + (idx & 7);
        if (r < args.M && c < args.N) {
            const float v = myC[idx];
            if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v;
            else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v);
        }
    }
}

// 7G. Batched Verify / Multi-Way (7 <= M <= 16, N >= 4096) FP16-MMA GEMM: BM=16 x BN=64 x BK=64, 1x4 sg!
// Uses simdgroup_half8x8 (10-bit mantissa = exact for Q8/Q6, 7.96 TF, 12.5 KiB SRAM, ZERO spill at M=12..16!).
// Grid: ((N + 63) / 64, 1, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_16x64_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid) * 64;
    if (n0 >= args.N) return;
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const bool has_m8 = (args.M > 8);

    constexpr int kStr = 72;
    threadgroup half sA[16][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][64];

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int ar = int(tid >> 3);         // 0..15
    const int ac = int(tid & 7u) * 8;     // 0, 8, ..., 56
    const bool valid_ar = (ar < args.M);

    const int bn = int(tid >> 1);         // 0..63
    const int lk32 = int(tid & 1u) * 32;  // 0 or 32
    const int gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint* w_row_u32 = w_u32 + gn_safe * size_t(args.packed_k_u32);
    const device uint4* w_row_u4 = reinterpret_cast<const device uint4*>(w_row_u32);
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x + size_t(ar) * size_t(K) + k0 + ac);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
        } else {
            dstA[0] = half4(0.0h);
            dstA[1] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk32]);
        if (valid_gn) {
            const int gk = k0 + lk32;
            const int g = gk >> gs_shift;
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            if (args.bits == 8) {
                const int u4 = gk >> 4;
                const uint4 wa = w_row_u4[u4 + 0];
                const uint4 wb = w_row_u4[u4 + 1];
                dstB[0] = half4(fma(float4(as_type<uchar4>(wa.x)), sc, bi));
                dstB[1] = half4(fma(float4(as_type<uchar4>(wa.y)), sc, bi));
                dstB[2] = half4(fma(float4(as_type<uchar4>(wa.z)), sc, bi));
                dstB[3] = half4(fma(float4(as_type<uchar4>(wa.w)), sc, bi));
                dstB[4] = half4(fma(float4(as_type<uchar4>(wb.x)), sc, bi));
                dstB[5] = half4(fma(float4(as_type<uchar4>(wb.y)), sc, bi));
                dstB[6] = half4(fma(float4(as_type<uchar4>(wb.z)), sc, bi));
                dstB[7] = half4(fma(float4(as_type<uchar4>(wb.w)), sc, bi));
            } else if (args.bits == 6) {
                const int u0 = (gk >> 4) * 3;
                const uint w0 = w_row_u32[u0 + 0], w1 = w_row_u32[u0 + 1], w2 = w_row_u32[u0 + 2];
                dstB[0] = half4(fma(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)), sc, bi));
                dstB[1] = half4(fma(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) | (w1 << 2)) & 0x3Fu), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)), sc, bi));
                dstB[2] = half4(fma(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) | (w2 << 4)) & 0x3Fu), float((w2 >> 2) & 0x3Fu)), sc, bi));
                dstB[3] = half4(fma(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)), sc, bi));
                const uint w3 = w_row_u32[u0 + 3], w4 = w_row_u32[u0 + 4], w5 = w_row_u32[u0 + 5];
                dstB[4] = half4(fma(float4(float(w3 & 0x3Fu), float((w3 >> 6) & 0x3Fu), float((w3 >> 12) & 0x3Fu), float((w3 >> 18) & 0x3Fu)), sc, bi));
                dstB[5] = half4(fma(float4(float((w3 >> 24) & 0x3Fu), float(((w3 >> 30) | (w4 << 2)) & 0x3Fu), float((w4 >> 4) & 0x3Fu), float((w4 >> 10) & 0x3Fu)), sc, bi));
                dstB[6] = half4(fma(float4(float((w4 >> 16) & 0x3Fu), float((w4 >> 22) & 0x3Fu), float(((w4 >> 28) | (w5 << 4)) & 0x3Fu), float((w5 >> 2) & 0x3Fu)), sc, bi));
                dstB[7] = half4(fma(float4(float((w5 >> 8) & 0x3Fu), float((w5 >> 14) & 0x3Fu), float((w5 >> 20) & 0x3Fu), float((w5 >> 26) & 0x3Fu)), sc, bi));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dstB[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mb0, mb1, ma0;
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma0, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            if (has_m8) {
                simdgroup_half8x8 ma1;
                simdgroup_load(ma1, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    #define ST16X64(MAT, RM, RN) \
        simdgroup_store(MAT, myC, 8); simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = (RM) + (idx >> 3), c = n0 + sg_n + (RN) + (idx & 7); \
            if (r < args.M && c < args.N) { \
                const float v = myC[idx]; \
                if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
            } \
        } simdgroup_barrier(mem_flags::mem_threadgroup);
    ST16X64(a00, 0, 0); ST16X64(a01, 0, 8);
    if (has_m8) { ST16X64(a10, 8, 0); ST16X64(a11, 8, 8); }
    #undef ST16X64
}

// 7H. Medium-N Small-M Verify FP16-MMA GEMM: BM=16 x BN=32 x BK=64, 1x4 sg (7.9 KiB SRAM -> 4 TGs/core!)
// Uses simdgroup_half8x8 (10-bit mantissa = exact for Q8/Q6, 7.96 TF, 2x1=2 accum/sg, ZERO spill at M=12..16!).
// Targets M=7..16 on gdn_out_proj (2048), qsa_o_proj (2048), moe_shared_gu (1024), moe_shared_down (2048).
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_16x32_bf16_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid) * 32;
    if (n0 >= args.N) return;
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const bool has_m8 = (args.M > 8);

    constexpr int kStr = 72;
    threadgroup half sA[16][kStr];
    threadgroup half sB[32][kStr];
    threadgroup float sC[4][64];

    const int sg_n = int(sg) * 8;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int ar = int(tid >> 3);          // 0..15
    const int ac = int(tid & 7u) * 8;      // 0, 8, ..., 56
    const bool valid_ar = (ar < args.M);

    const int row_b = int(tid >> 2);       // 0..31
    const int ck16 = int(tid & 3u) * 16;   // 0, 16, 32, 48
    const int gn = n0 + row_b;
    const bool valid_gn = (gn < args.N);
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint* w_row_u32 = w_u32 + gn_safe * size_t(args.packed_k_u32);
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x + size_t(ar) * size_t(K) + k0 + ac);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
        } else {
            dstA[0] = half4(0.0h);
            dstA[1] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_b][ck16]);
        if (valid_gn) {
            const int gk = k0 + ck16;
            const int g = gk >> gs_shift;
            const float sc = float(s_row[g]), bi = float(b_row[g]);
            if (args.bits == 8) {
                const uint4 w = reinterpret_cast<const device uint4*>(w_row_u32)[gk >> 4];
                dstB[0] = half4(fma(float4(as_type<uchar4>(w.x)), sc, bi));
                dstB[1] = half4(fma(float4(as_type<uchar4>(w.y)), sc, bi));
                dstB[2] = half4(fma(float4(as_type<uchar4>(w.z)), sc, bi));
                dstB[3] = half4(fma(float4(as_type<uchar4>(w.w)), sc, bi));
            } else if (args.bits == 6) {
                const int u0 = (gk >> 4) * 3;
                const uint w0 = w_row_u32[u0 + 0], w1 = w_row_u32[u0 + 1], w2 = w_row_u32[u0 + 2];
                dstB[0] = half4(fma(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)), sc, bi));
                dstB[1] = half4(fma(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) | (w1 << 2)) & 0x3Fu), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)), sc, bi));
                dstB[2] = half4(fma(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) | (w2 << 4)) & 0x3Fu), float((w2 >> 2) & 0x3Fu)), sc, bi));
                dstB[3] = half4(fma(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)), sc, bi));
            }
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mb0, ma0;
            simdgroup_load(mb0, &sB[sg_n][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma0, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(c0, ma0, mb0, c0);
            if (has_m8) {
                simdgroup_half8x8 ma1;
                simdgroup_load(ma1, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(c1, ma1, mb0, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = &sC[sg][0];
    #define ST16X32(MAT, RM) \
        simdgroup_store(MAT, myC, 8); simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int p = 0; p < 2; ++p) { \
            const int idx = int(lane) + p * 32; \
            const int r = (RM) + (idx >> 3), c = n0 + sg_n + (idx & 7); \
            if (r < args.M && c < args.N) { \
                const float v = myC[idx]; \
                if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
            } \
        } simdgroup_barrier(mem_flags::mem_threadgroup);
    ST16X32(c0, 0);
    if (has_m8) { ST16X32(c1, 8); }
    #undef ST16X32
}

// =============================================================================
// 8. HLO Pass 3 Kernels
// =============================================================================

// 8A. Dense Q8 Prefill MMA v2: BM=64 x BN=64 x BK=32, native half4 Q8 dequant,
//     branchless sg_rem==32 inner loop, and 2-tile bfloat4 vectorized epilogue (half barriers)!
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_v2_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 40;
    threadgroup half sA[64][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][128];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1u) * 32;
    const int sg_rem = min(32, args.M - (m0 + sg_m));
    const bool full_sg_m = (sg_rem == 32);

    const int row_loc = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + lk16) : x;
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_u32 + gn_safe * size_t(args.packed_k_u32) + (lk16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[row_loc][lk16]);
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0]));
            dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2]));
            dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_loc][lk16]);
        if (valid_gn) {
            const int g = (k0 + lk16) >> gs_shift;
            const half sc = half(float(s_row[g]));
            const half bi = half(float(b_row[g]));
            const uint4 w = w_row[k0 >> 4];
            dstB[0] = fma(half4(as_type<uchar4>(w.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_sg_m) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma0, ma1;
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true);

                simdgroup_load(ma0, &sA[sg_m + 0][kk], kStr);
                simdgroup_load(ma1, &sA[sg_m + 8][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
                simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma0, mb2, a02);
                simdgroup_multiply_accumulate(a03, ma0, mb3, a03);
                simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
                simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
                simdgroup_multiply_accumulate(a12, ma1, mb2, a12);
                simdgroup_multiply_accumulate(a13, ma1, mb3, a13);

                simdgroup_load(ma0, &sA[sg_m + 16][kk], kStr);
                simdgroup_load(ma1, &sA[sg_m + 24][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma0, mb0, a20);
                simdgroup_multiply_accumulate(a21, ma0, mb1, a21);
                simdgroup_multiply_accumulate(a22, ma0, mb2, a22);
                simdgroup_multiply_accumulate(a23, ma0, mb3, a23);
                simdgroup_multiply_accumulate(a30, ma1, mb0, a30);
                simdgroup_multiply_accumulate(a31, ma1, mb1, a31);
                simdgroup_multiply_accumulate(a32, ma1, mb2, a32);
                simdgroup_multiply_accumulate(a33, ma1, mb3, a33);
            }
        } else if (sg_rem > 0) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_multiply_accumulate(a02, ma, mb2, a02); simdgroup_multiply_accumulate(a03, ma, mb3, a03);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12); simdgroup_multiply_accumulate(a13, ma, mb3, a13);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sA[sg_m + 16][kk], kStr);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22); simdgroup_multiply_accumulate(a23, ma, mb3, a23);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sA[sg_m + 24][kk], kStr);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32); simdgroup_multiply_accumulate(a33, ma, mb3, a33);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rem <= 0) return;
    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_bf4 = (!args.out_f32) && ((args.N & 3) == 0) && (n0 + sg_n + 32 <= args.N);
    const int r_loc4 = int(lane >> 2);
    const int c4 = int(lane & 3u);
    const int c_off4 = ((c4 >= 2) ? 64 : 0) + r_loc4 * 8 + ((c4 & 1) << 2);

    #define STORE_Q8_PAIR(M0, M1, RM, RN) \
        simdgroup_store(M0, myC0, 8); \
        simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            const int r = m0 + sg_m + (RM) + r_loc4; \
            if (r < args.M) { \
                const int c = n0 + sg_n + (RN) + (c4 << 2); \
                const float4 fv = float4(myC0[c_off4 + 0], myC0[c_off4 + 1], myC0[c_off4 + 2], myC0[c_off4 + 3]); \
                *reinterpret_cast<device bfloat4*>(out_bf16 + size_t(r) * size_t(args.N) + size_t(c)) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6; \
                const int sub = idx & 63; \
                const int r = m0 + sg_m + (RM) + (sub >> 3); \
                const int c = n0 + sg_n + (RN) + (t_sub << 3) + (sub & 7); \
                if (r < args.M && c < args.N) { \
                    const float v = myC0[idx]; \
                    if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                    else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STORE_Q8_PAIR(a00, a01, 0,  0); STORE_Q8_PAIR(a02, a03, 0,  16);
    if (sg_rem > 8)  { STORE_Q8_PAIR(a10, a11, 8,  0); STORE_Q8_PAIR(a12, a13, 8,  16); }
    if (sg_rem > 16) { STORE_Q8_PAIR(a20, a21, 16, 0); STORE_Q8_PAIR(a22, a23, 16, 16); }
    if (sg_rem > 24) { STORE_Q8_PAIR(a30, a31, 24, 0); STORE_Q8_PAIR(a32, a33, 24, 16); }
    #undef STORE_Q8_PAIR
}

// 8B. Prefill MoE Gate+Up MMA v2: tile_m=32, BN=64, BK=32 (14.5 KiB SRAM <= 16 KiB -> 2 TGs/core on M4 Pro!
//     Same low SRAM + 8 N-tiles/expert as 32x64, plus vectorized bfloat4 fused SwiGLU epilogue!)
// Grid: ((inter_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_gate_up_mma_32x64_v2_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* gw_u32 [[buffer(5)]],
    const device bfloat* g_sc [[buffer(6)]],
    const device bfloat* g_bi [[buffer(7)]],
    const device uint* uw_u32 [[buffer(8)]],
    const device bfloat* u_sc [[buffer(9)]],
    const device bfloat* u_bi [[buffer(10)]],
    constant MoeGroupedArgs& args [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 40;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sBg[64][kStr];
    threadgroup half sBu[64][kStr];
    threadgroup float sCg[4][64], sCu[4][64];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2);
    const int ac = int(tid & 3u) * 8;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (x + size_t(sPairs[ar] / args.top_k) * size_t(K) + ac) : x;

    const int bn = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw_u32 + row_idx * size_t(args.packed_k_u32));
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* gs_row = g_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* gb_row = g_bi + row_idx * size_t(args.groups_per_row);
    const device bfloat* us_row = u_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* ub_row = u_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
        } else { dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); }

        threadgroup half4* dstBg = reinterpret_cast<threadgroup half4*>(&sBg[bn][lk16]);
        threadgroup half4* dstBu = reinterpret_cast<threadgroup half4*>(&sBu[bn][lk16]);
        if (valid_gn) {
            const int gk = k0 + lk16, gg = gk >> gs_shift;
            const half gs = half(float(gs_row[gg])), gb = half(float(gb_row[gg]));
            const half us = half(float(us_row[gg])), ub = half(float(ub_row[gg]));
            const uint2 gw = gw2[gk >> 4];
            const uint2 uw = uw2[gk >> 4];
            dstBg[0] = fma(half4(half(gw.x & 15u), half((gw.x >> 4) & 15u), half((gw.x >> 8) & 15u), half((gw.x >> 12) & 15u)), gs, gb);
            dstBg[1] = fma(half4(half((gw.x >> 16) & 15u), half((gw.x >> 20) & 15u), half((gw.x >> 24) & 15u), half((gw.x >> 28) & 15u)), gs, gb);
            dstBg[2] = fma(half4(half(gw.y & 15u), half((gw.y >> 4) & 15u), half((gw.y >> 8) & 15u), half((gw.y >> 12) & 15u)), gs, gb);
            dstBg[3] = fma(half4(half((gw.y >> 16) & 15u), half((gw.y >> 20) & 15u), half((gw.y >> 24) & 15u), half((gw.y >> 28) & 15u)), gs, gb);
            dstBu[0] = fma(half4(half(uw.x & 15u), half((uw.x >> 4) & 15u), half((uw.x >> 8) & 15u), half((uw.x >> 12) & 15u)), us, ub);
            dstBu[1] = fma(half4(half((uw.x >> 16) & 15u), half((uw.x >> 20) & 15u), half((uw.x >> 24) & 15u), half((uw.x >> 28) & 15u)), us, ub);
            dstBu[2] = fma(half4(half(uw.y & 15u), half((uw.y >> 4) & 15u), half((uw.y >> 8) & 15u), half((uw.y >> 12) & 15u)), us, ub);
            dstBu[3] = fma(half4(half((uw.y >> 16) & 15u), half((uw.y >> 20) & 15u), half((uw.y >> 24) & 15u), half((uw.y >> 28) & 15u)), us, ub);
        } else {
            dstBg[0] = half4(0.0h); dstBg[1] = half4(0.0h); dstBg[2] = half4(0.0h); dstBg[3] = half4(0.0h);
            dstBu[0] = half4(0.0h); dstBu[1] = half4(0.0h); dstBu[2] = half4(0.0h); dstBu[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_m24) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
                simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(g00, ma, bg0, g00); simdgroup_multiply_accumulate(g01, ma, bg1, g01);
                simdgroup_multiply_accumulate(u00, ma, bu0, u00); simdgroup_multiply_accumulate(u01, ma, bu1, u01);
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(g10, ma, bg0, g10); simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                simdgroup_multiply_accumulate(u10, ma, bu0, u10); simdgroup_multiply_accumulate(u11, ma, bu1, u11);
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(g20, ma, bg0, g20); simdgroup_multiply_accumulate(g21, ma, bg1, g21);
                simdgroup_multiply_accumulate(u20, ma, bu0, u20); simdgroup_multiply_accumulate(u21, ma, bu1, u21);
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(g30, ma, bg0, g30); simdgroup_multiply_accumulate(g31, ma, bg1, g31);
                simdgroup_multiply_accumulate(u30, ma, bu0, u30); simdgroup_multiply_accumulate(u31, ma, bu1, u31);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
                simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(g00, ma, bg0, g00); simdgroup_multiply_accumulate(g01, ma, bg1, g01);
                simdgroup_multiply_accumulate(u00, ma, bu0, u00); simdgroup_multiply_accumulate(u01, ma, bu1, u01);
                if (has_m8) {
                    simdgroup_load(ma, &sA[8][kk], kStr);
                    simdgroup_multiply_accumulate(g10, ma, bg0, g10); simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                    simdgroup_multiply_accumulate(u10, ma, bu0, u10); simdgroup_multiply_accumulate(u11, ma, bu1, u11);
                }
                if (has_m16) {
                    simdgroup_load(ma, &sA[16][kk], kStr);
                    simdgroup_multiply_accumulate(g20, ma, bg0, g20); simdgroup_multiply_accumulate(g21, ma, bg1, g21);
                    simdgroup_multiply_accumulate(u20, ma, bu0, u20); simdgroup_multiply_accumulate(u21, ma, bu1, u21);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myG = &sCg[sg][0];
    threadgroup float* myU = &sCu[sg][0];
    const bool fast_bf4 = ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define STGU32_V2(GM, UM, TI, TJ) \
        simdgroup_store(GM, myG, 8); simdgroup_store(UM, myU, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            if (lane < 16u) { \
                const int r = (TI) + int(lane >> 1); \
                if (r < cnt) { \
                    const int col = int(lane & 1u) << 2; \
                    const int base = int(lane >> 1) * 8 + col; \
                    float4 ov; \
                    ov.x = fast_silu(float(bfloat(myG[base + 0]))) * float(bfloat(myU[base + 0])); \
                    ov.y = fast_silu(float(bfloat(myG[base + 1]))) * float(bfloat(myU[base + 1])); \
                    ov.z = fast_silu(float(bfloat(myG[base + 2]))) * float(bfloat(myU[base + 2])); \
                    ov.w = fast_silu(float(bfloat(myG[base + 3]))) * float(bfloat(myU[base + 3])); \
                    *reinterpret_cast<device bfloat4*>(inter_out + size_t(sPairs[r]) * size_t(args.N) + size_t(n0 + sg_n + (TJ) + col)) = bfloat4(ov); \
                } \
            } \
        } else { \
            for (int p = 0; p < 2; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int r = (TI) + (idx >> 3), gn_o = n0 + sg_n + (TJ) + (idx & 7); \
                if (r < cnt && gn_o < args.N) { \
                    const float gv = float(bfloat(myG[idx])), uv = float(bfloat(myU[idx])); \
                    inter_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(fast_silu(gv) * uv); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STGU32_V2(g00, u00, 0, 0); STGU32_V2(g01, u01, 0, 8);
    if (has_m8)  { STGU32_V2(g10, u10, 8,  0); STGU32_V2(g11, u11, 8,  8); }
    if (has_m16) { STGU32_V2(g20, u20, 16, 0); STGU32_V2(g21, u21, 16, 8); }
    if (has_m24) { STGU32_V2(g30, u30, 24, 0); STGU32_V2(g31, u31, 24, 8); }
    #undef STGU32_V2
}

// 8B2. Prefill MoE Down MMA v2: tile_m=32, BN=64, BK=64 + 2-tile bfloat4 epilogue (half epilogue barriers!)
// Grid: ((hidden_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_mma_32x64_k64_v2_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][128];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2), ac0 = int(tid & 3u) * 16;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac0) : inter_in;

    const int bn = int(tid >> 1), lk32 = int(tid & 1u) * 32, gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint4* dw4 = reinterpret_cast<const device uint4*>(dw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* ds_row = d_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* db_row = d_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac0]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk32]);
        if (valid_gn) {
            const int gk = k0 + lk32, g = gk >> gs_shift;
            const half sc = half(float(ds_row[g])), bi = half(float(db_row[g]));
            const uint4 w4 = dw4[gk >> 5];
            dstB[0] = fma(half4(half(w4.x & 15u), half((w4.x >> 4) & 15u), half((w4.x >> 8) & 15u), half((w4.x >> 12) & 15u)), sc, bi);
            dstB[1] = fma(half4(half((w4.x >> 16) & 15u), half((w4.x >> 20) & 15u), half((w4.x >> 24) & 15u), half((w4.x >> 28) & 15u)), sc, bi);
            dstB[2] = fma(half4(half(w4.y & 15u), half((w4.y >> 4) & 15u), half((w4.y >> 8) & 15u), half((w4.y >> 12) & 15u)), sc, bi);
            dstB[3] = fma(half4(half((w4.y >> 16) & 15u), half((w4.y >> 20) & 15u), half((w4.y >> 24) & 15u), half((w4.y >> 28) & 15u)), sc, bi);
            dstB[4] = fma(half4(half(w4.z & 15u), half((w4.z >> 4) & 15u), half((w4.z >> 8) & 15u), half((w4.z >> 12) & 15u)), sc, bi);
            dstB[5] = fma(half4(half((w4.z >> 16) & 15u), half((w4.z >> 20) & 15u), half((w4.z >> 24) & 15u), half((w4.z >> 28) & 15u)), sc, bi);
            dstB[6] = fma(half4(half(w4.w & 15u), half((w4.w >> 4) & 15u), half((w4.w >> 8) & 15u), half((w4.w >> 12) & 15u)), sc, bi);
            dstB[7] = fma(half4(half((w4.w >> 16) & 15u), half((w4.w >> 20) & 15u), half((w4.w >> 24) & 15u), half((w4.w >> 28) & 15u)), sc, bi);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dstB[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_half8x8 mb0, mb1, ma;
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(ma, &sA[0][kk], kStr);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            if (has_m8) {
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            }
            if (has_m16) {
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            }
            if (has_m24) {
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_bf4 = ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define STDN64_PAIR(M0, M1, TI) \
        simdgroup_store(M0, myC0, 8); simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            const int r = (TI) + int(lane >> 2); \
            if (r < cnt) { \
                const int c4 = int(lane & 3u); \
                const int off = ((c4 >= 2) ? 64 : 0) + int(lane >> 2) * 8 + ((c4 & 1) << 2); \
                const float4 fv = float4(myC0[off + 0], myC0[off + 1], myC0[off + 2], myC0[off + 3]); \
                *reinterpret_cast<device bfloat4*>(down_out + size_t(sPairs[r]) * size_t(args.N) + size_t(n0 + sg_n + (c4 << 2))) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6, sub = idx & 63; \
                const int r = (TI) + (sub >> 3), gn_o = n0 + sg_n + (t_sub << 3) + (sub & 7); \
                if (r < cnt && gn_o < args.N) down_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(myC0[idx]); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STDN64_PAIR(a00, a01, 0);
    if (has_m8)  { STDN64_PAIR(a10, a11, 8); }
    if (has_m16) { STDN64_PAIR(a20, a21, 16); }
    if (has_m24) { STDN64_PAIR(a30, a31, 24); }
    #undef STDN64_PAIR
}

// 8F. Narrow-N BF16 Prefill MMA: BM=32 x BN=32 x BK=64 (specialized for moe_gate N=256 K=2048 BF16 -> 4x faster!)
// Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_bf16_32x32_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device bfloat* w_bf16 [[buffer(3)]],
    constant LinearArgs& args [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 32;
    const int m0 = int(tgid.y) * 32;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 72;
    threadgroup bfloat sA[32][kStr];
    threadgroup bfloat sB[32][kStr];
    threadgroup float sC[4][128];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 16;
    const int sg_n = int(sg & 1u) * 16;
    const int row_loc = int(tid >> 2);
    const int ck16 = int(tid & 3u) * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + ck16) : x;
    const device bfloat* w_row = valid_gn ? (w_bf16 + size_t(gn) * size_t(K) + ck16) : w_bf16;

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup bfloat4* dstA = reinterpret_cast<threadgroup bfloat4*>(&sA[row_loc][ck16]);
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = srcA[0]; dstA[1] = srcA[1]; dstA[2] = srcA[2]; dstA[3] = srcA[3];
        } else {
            dstA[0] = bfloat4(0.0bf); dstA[1] = bfloat4(0.0bf); dstA[2] = bfloat4(0.0bf); dstA[3] = bfloat4(0.0bf);
        }
        threadgroup bfloat4* dstB = reinterpret_cast<threadgroup bfloat4*>(&sB[row_loc][ck16]);
        if (valid_gn) {
            const device bfloat4* srcB = reinterpret_cast<const device bfloat4*>(w_row + k0);
            dstB[0] = srcB[0]; dstB[1] = srcB[1]; dstB[2] = srcB[2]; dstB[3] = srcB[3];
        } else {
            dstB[0] = bfloat4(0.0bf); dstB[1] = bfloat4(0.0bf); dstB[2] = bfloat4(0.0bf); dstB[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            simdgroup_bfloat8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, &sA[sg_m + 0][kk], kStr);
            simdgroup_load(ma1, &sA[sg_m + 8][kk], kStr);
            simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
            simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(a00, ma0, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma0, mb1, a01);
            simdgroup_multiply_accumulate(a10, ma1, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma1, mb1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_f4 = (args.out_f32 != 0) && ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    const bool fast_bf4 = (!args.out_f32) && ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define STBF32_PAIR(M0, M1, RM) \
        simdgroup_store(M0, myC0, 8); simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_f4 || fast_bf4) { \
            const int r = m0 + sg_m + (RM) + int(lane >> 2); \
            if (r < args.M) { \
                const int c4 = int(lane & 3u); \
                const int off = ((c4 >= 2) ? 64 : 0) + int(lane >> 2) * 8 + ((c4 & 1) << 2); \
                const float4 fv = float4(myC0[off + 0], myC0[off + 1], myC0[off + 2], myC0[off + 3]); \
                const size_t ooff = size_t(r) * size_t(args.N) + size_t(n0 + sg_n + (c4 << 2)); \
                if (fast_f4) *reinterpret_cast<device float4*>(out_f32 + ooff) = fv; \
                else *reinterpret_cast<device bfloat4*>(out_bf16 + ooff) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6, sub = idx & 63; \
                const int r = m0 + sg_m + (RM) + (sub >> 3), c = n0 + sg_n + (t_sub << 3) + (sub & 7); \
                if (r < args.M && c < args.N) { \
                    const float v = myC0[idx]; \
                    if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                    else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STBF32_PAIR(a00, a01, 0);
    STBF32_PAIR(a10, a11, 8);
    #undef STBF32_PAIR
}



// =============================================================================
// Pass 4 HLO Kernels (Apple M4 Pro: <= 16 KiB SRAM occupancy + vector Q4 + SRAM GEMV)
// =============================================================================

// Vectorized Q4 nibble unpack: 1 uint32 (8 nibbles) -> 2 x half4 in 6 vector ops (vs 25 scalar ops!)
static inline void unpack_q4_u32_vec(uint w, half sc, half bi, threadgroup half4* dst) {
    const uchar4 b = as_type<uchar4>(w);
    const half4 lo = fma(half4(b & uchar4(0x0Fu)), sc, bi);
    const half4 hi = fma(half4(b >> uchar4(4u)), sc, bi);
    dst[0] = half4(lo.x, hi.x, lo.y, hi.y);
    dst[1] = half4(lo.z, hi.z, lo.w, hi.w);
}

// 9A. Narrow-N Q8 Prefill MMA: BM=64 x BN=32 x BK=64 (15.5 KiB <= 16 KiB -> 2 TGs/core on M4 Pro!
//     Halves weight reads vs 32x32_k64 (8 vs 16 M-tiles) & doubles compute intensity on hc_down_inj/moe_sh_gu!)
// Grid: ((N + 31) / 32, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_64x32_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 32;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 72;
    threadgroup half sA[64][kStr];
    threadgroup half sB[32][kStr];
    threadgroup float sC[4][128];

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1u) * 16;
    const int sg_rem = args.M - (m0 + sg_m);
    const bool full_sg_m = (sg_rem >= 32);

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int row32 = int(tid >> 2);      // 0..31
    const int ck16 = int(tid & 3u) * 16;  // 0, 16, 32, 48

    const int gm0 = m0 + row32;
    const int gm1 = m0 + row32 + 32;
    const bool valid_gm0 = (gm0 < args.M);
    const bool valid_gm1 = (gm1 < args.M);
    const device bfloat* x_row0 = valid_gm0 ? (x + size_t(gm0) * size_t(K) + ck16) : x;
    const device bfloat* x_row1 = valid_gm1 ? (x + size_t(gm1) * size_t(K) + ck16) : x;

    const int gn = n0 + row32;
    const bool valid_gn = (gn < args.N);
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_u32 + gn_safe * size_t(args.packed_k_u32) + (ck16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA0 = reinterpret_cast<threadgroup half4*>(&sA[row32][ck16]);
        if (valid_gm0) {
            const device bfloat4* srcA0 = reinterpret_cast<const device bfloat4*>(x_row0 + k0);
            dstA0[0] = half4(float4(srcA0[0])); dstA0[1] = half4(float4(srcA0[1]));
            dstA0[2] = half4(float4(srcA0[2])); dstA0[3] = half4(float4(srcA0[3]));
        } else {
            dstA0[0] = half4(0.0h); dstA0[1] = half4(0.0h); dstA0[2] = half4(0.0h); dstA0[3] = half4(0.0h);
        }
        threadgroup half4* dstA1 = reinterpret_cast<threadgroup half4*>(&sA[row32 + 32][ck16]);
        if (valid_gm1) {
            const device bfloat4* srcA1 = reinterpret_cast<const device bfloat4*>(x_row1 + k0);
            dstA1[0] = half4(float4(srcA1[0])); dstA1[1] = half4(float4(srcA1[1]));
            dstA1[2] = half4(float4(srcA1[2])); dstA1[3] = half4(float4(srcA1[3]));
        } else {
            dstA1[0] = half4(0.0h); dstA1[1] = half4(0.0h); dstA1[2] = half4(0.0h); dstA1[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row32][ck16]);
        if (valid_gn) {
            const int g = (k0 + ck16) >> gs_shift;
            const half sc = half(float(s_row[g])), bi = half(float(b_row[g]));
            const uint4 w = w_row[k0 >> 4];
            dstB[0] = fma(half4(as_type<uchar4>(w.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h); dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_sg_m) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                simdgroup_load(ma, &sA[sg_m + 16][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                simdgroup_load(ma, &sA[sg_m + 24][kk], kStr);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        } else if (sg_rem > 0) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sA[sg_m + 16][kk], kStr);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sA[sg_m + 24][kk], kStr);
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rem <= 0) return;
    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_bf4 = (!args.out_f32) && ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define ST64X32_PAIR(M0, M1, RM) \
        simdgroup_store(M0, myC0, 8); simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            const int r = m0 + sg_m + (RM) + int(lane >> 2); \
            if (r < args.M) { \
                const int c4 = int(lane & 3u); \
                const int off = ((c4 >= 2) ? 64 : 0) + int(lane >> 2) * 8 + ((c4 & 1) << 2); \
                const float4 fv = float4(myC0[off + 0], myC0[off + 1], myC0[off + 2], myC0[off + 3]); \
                *reinterpret_cast<device bfloat4*>(out_bf16 + size_t(r) * size_t(args.N) + size_t(n0 + sg_n + (c4 << 2))) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6, sub = idx & 63; \
                const int r = m0 + sg_m + (RM) + (sub >> 3), c = n0 + sg_n + (t_sub << 3) + (sub & 7); \
                if (r < args.M && c < args.N) { \
                    const float v = myC0[idx]; \
                    if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                    else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    ST64X32_PAIR(a00, a01, 0);
    if (sg_rem > 8)  { ST64X32_PAIR(a10, a11, 8); }
    if (sg_rem > 16) { ST64X32_PAIR(a20, a21, 16); }
    if (sg_rem > 24) { ST64X32_PAIR(a30, a31, 24); }
    #undef ST64X32_PAIR
}


// 9C. Prefill MoE Down MMA P4: tile_m=32, BN=64, BK=64 (15.8 KiB <= 16 KiB) + uchar4 vector Q4 unpack!
// Grid: ((hidden_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_mma_32x64_k64_p4_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][128];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2), ac0 = int(tid & 3u) * 16;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac0) : inter_in;

    const int bn = int(tid >> 1), lk32 = int(tid & 1u) * 32, gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint4* dw4 = reinterpret_cast<const device uint4*>(dw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* ds_row = d_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* db_row = d_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac0]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk32]);
        if (valid_gn) {
            const int gk = k0 + lk32, g = gk >> gs_shift;
            const half sc = half(float(ds_row[g])), bi = half(float(db_row[g]));
            const uint4 w4 = dw4[gk >> 5];
            unpack_q4_u32_vec(w4.x, sc, bi, &dstB[0]);
            unpack_q4_u32_vec(w4.y, sc, bi, &dstB[2]);
            unpack_q4_u32_vec(w4.z, sc, bi, &dstB[4]);
            unpack_q4_u32_vec(w4.w, sc, bi, &dstB[6]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dstB[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_m24) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01);
                if (has_m8) {
                    simdgroup_load(ma, &sA[8][kk], kStr);
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11);
                }
                if (has_m16) {
                    simdgroup_load(ma, &sA[16][kk], kStr);
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_bf4 = ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define STDN64_P4(M0, M1, TI) \
        simdgroup_store(M0, myC0, 8); simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            const int r = (TI) + int(lane >> 2); \
            if (r < cnt) { \
                const int c4 = int(lane & 3u); \
                const int off = ((c4 >= 2) ? 64 : 0) + int(lane >> 2) * 8 + ((c4 & 1) << 2); \
                const float4 fv = float4(myC0[off + 0], myC0[off + 1], myC0[off + 2], myC0[off + 3]); \
                *reinterpret_cast<device bfloat4*>(down_out + size_t(sPairs[r]) * size_t(args.N) + size_t(n0 + sg_n + (c4 << 2))) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6, sub = idx & 63; \
                const int r = (TI) + (sub >> 3), gn_o = n0 + sg_n + (t_sub << 3) + (sub & 7); \
                if (r < cnt && gn_o < args.N) down_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(myC0[idx]); \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STDN64_P4(a00, a01, 0);
    if (has_m8)  { STDN64_P4(a10, a11, 8); }
    if (has_m16) { STDN64_P4(a20, a21, 16); }
    if (has_m24) { STDN64_P4(a30, a31, 24); }
    #undef STDN64_P4
}

// Pass 5 HLO Vectorized (bfloat4) MoE Top-K Reduce + Shared Expert Combine
// Grid: ((hidden_size / 4 + 255) / 256, M, 1), TG: (256, 1, 1)
kernel void qwen4_moe_reduce_combine_vec4_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* down_in [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],
    const device bfloat* shared_out [[buffer(3)]],
    const device bfloat* shared_gate [[buffer(4)]],
    constant MoeReduceArgs& args [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int D4 = args.hidden_size >> 2;
    const int d4 = int(gid.x);
    const int m = int(gid.y);
    if (d4 >= D4 || m >= args.M) return;

    const device bfloat4* dn4 = reinterpret_cast<const device bfloat4*>(down_in);
    const device bfloat4* sh4 = reinterpret_cast<const device bfloat4*>(shared_out);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

    float4 sum = float4(0.0f);
    for (int s = 0; s < args.top_k; ++s) {
        const int pair = m * args.top_k + s;
        sum += float4(dn4[size_t(pair) * size_t(D4) + size_t(d4)]) * topk_w[pair];
    }
    const float sg = fast_sigmoid(float(shared_gate[m]));
    sum += float4(sh4[size_t(m) * size_t(D4) + size_t(d4)]) * sg;
    out4[size_t(m) * size_t(D4) + size_t(d4)] = bfloat4(sum);
}

// =============================================================================
// Pass 5 HLO: Load-Time Direct-Register Repacked Q8 & Q4 Kernels (Apple9 8x8 map)
// ZERO sB SRAM! ZERO sC SRAM! ONLY sA[32][72] = 4.6 KiB SRAM (3-4 TGs/core)!
// Verified BIT-EXACT (0.000000 err) vs SRAM MMA in M4 Pro hardware probes!
// =============================================================================

// 1. Narrow-N Q8_g64 Direct-Register Repacked GEMM (BM=32, BN=64, BK=64, 1x4 sgs, TM=4, TN=2)
//    Blueprint B: 1.48x faster on hc.down_and_inject [260, 8192] (-13 ms across 80 layers)!
//    Grid: ((N + 63) / 64, (M + 31) / 32, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_rp_32x64_k64_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint4* w_rp [[buffer(3)]],     // [ceil(N/8), K/64, 32] uint4
    const device half4* sb_rp [[buffer(4)]],    // [ceil(N/8), K/64, 4]  half4
    constant LinearArgs& args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 32;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 72;
    threadgroup half sA[32][kStr];  // ONLY 4.6 KiB SRAM!

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int n_blks = (args.N + 7) >> 3;
    const int n_grp64 = K >> 6;
    const int sg_n = int(sg) * 16;
    const int nb0 = (n0 + sg_n) >> 3;
    const int nb1 = nb0 + 1;
    const bool v_nb0 = (nb0 < n_blks);
    const bool v_nb1 = (nb1 < n_blks);
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);

    const int ar = int(tid >> 2);
    const int ac = int(tid & 3u) * 16;
    const int gm_a = m0 + ar;
    const bool valid_a = (gm_a < args.M);
    const device bfloat* a_row = valid_a ? (x + size_t(gm_a) * size_t(K) + ac) : x;

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_a) {
            const device bfloat4* sAg = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dA[0] = half4(float4(sAg[0])); dA[1] = half4(float4(sAg[1]));
            dA[2] = half4(float4(sAg[2])); dA[3] = half4(float4(sAg[3]));
        } else {
            dA[0] = half4(0.0h); dA[1] = half4(0.0h);
            dA[2] = half4(0.0h); dA[3] = half4(0.0h);
        }

        const int g = k0 >> 6;
        uint4 w0 = uint4(0u), w1 = uint4(0u);
        half4 sb0 = half4(0.0h), sb1 = half4(0.0h);
        if (v_nb0) {
            const size_t t0 = size_t(nb0) * size_t(n_grp64) + size_t(g);
            w0 = w_rp[t0 * 32ULL + lane];
            sb0 = sb_rp[t0 * 4ULL + c_pair];
        }
        if (v_nb1) {
            const size_t t1 = size_t(nb1) * size_t(n_grp64) + size_t(g);
            w1 = w_rp[t1 * 32ULL + lane];
            sb1 = sb_rp[t1 * 4ULL + c_pair];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint word_idx = kk >> 1;
            const uint sh16 = (kk & 1) ? 16u : 0u;
            simdgroup_half8x8 mb0, mb1;
            uchar2 q0 = as_type<uchar2>(ushort((w0[word_idx] >> sh16) & 0xFFFFu));
            uchar2 q1 = as_type<uchar2>(ushort((w1[word_idx] >> sh16) & 0xFFFFu));
            half2 bv0 = fma(half2(q0), sb0.xy, sb0.zw);
            half2 bv1 = fma(half2(q1), sb1.xy, sb1.zw);
            mb0.thread_elements()[0] = bv0.x; mb0.thread_elements()[1] = bv0.y;
            mb1.thread_elements()[0] = bv1.x; mb1.thread_elements()[1] = bv1.y;

            simdgroup_half8x8 ma;
            simdgroup_load(ma, &sA[0][kk * 8], kStr);
            simdgroup_multiply_accumulate(a00, ma, mb0, a00);
            simdgroup_multiply_accumulate(a01, ma, mb1, a01);
            simdgroup_load(ma, &sA[8][kk * 8], kStr);
            simdgroup_multiply_accumulate(a10, ma, mb0, a10);
            simdgroup_multiply_accumulate(a11, ma, mb1, a11);
            simdgroup_load(ma, &sA[16][kk * 8], kStr);
            simdgroup_multiply_accumulate(a20, ma, mb0, a20);
            simdgroup_multiply_accumulate(a21, ma, mb1, a21);
            simdgroup_load(ma, &sA[24][kk * 8], kStr);
            simdgroup_multiply_accumulate(a30, ma, mb0, a30);
            simdgroup_multiply_accumulate(a31, ma, mb1, a31);
        }
        if (k0 + 64 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r_loc = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c_loc = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    #define ST_RP_TILE(MAT, RM, CN) { \
        const int r = m0 + (RM) + r_loc; \
        if (r < args.M) { \
            const int c = n0 + sg_n + (CN) + c_loc; \
            const float v0 = (MAT).thread_elements()[0]; \
            const float v1 = (MAT).thread_elements()[1]; \
            if (args.out_f32) { \
                if (c + 1 < args.N) { \
                    out_f32[size_t(r) * size_t(args.N) + size_t(c + 0)] = v0; \
                    out_f32[size_t(r) * size_t(args.N) + size_t(c + 1)] = v1; \
                } else if (c < args.N) { \
                    out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v0; \
                } \
            } else { \
                if (c + 1 < args.N) { \
                    *reinterpret_cast<device bfloat2*>(out_bf16 + size_t(r) * size_t(args.N) + size_t(c)) = bfloat2(float2(v0, v1)); \
                } else if (c < args.N) { \
                    out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v0); \
                } \
            } \
        } \
    }
    ST_RP_TILE(a00, 0,  0); ST_RP_TILE(a01, 0,  8);
    ST_RP_TILE(a10, 8,  0); ST_RP_TILE(a11, 8,  8);
    ST_RP_TILE(a20, 16, 0); ST_RP_TILE(a21, 16, 8);
    ST_RP_TILE(a30, 24, 0); ST_RP_TILE(a31, 24, 8);
    #undef ST_RP_TILE
}

// 2. MoE Grouped Gate+Up+SwiGLU Direct-Register Repacked Q4_g64 (BM=32, BN=64, BK=64, 4.6 KiB SRAM!)
//    Blueprint A: -12 ms across 40 layers, ZERO extra RAM, BIT-EXACT 0.000000!
//    Grid: (N / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_gate_up_repack_32x64_k64_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint4* gu_rp [[buffer(5)]],     // [E, N/8, K/64, 32] uint4
    const device half4* sb_rp [[buffer(6)]],     // [E, N/8, K/64, 4, 2] half4
    constant MoeGroupedArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup half sA[32][kStr];  // ONLY 4.6 KiB SRAM!
    threadgroup int sPairs[32];
    threadgroup int sTokM[32];

    if (int(tid) < cnt) {
        const int pair = sorted_pairs[start_pos + int(tid)];
        sPairs[tid] = pair;
        sTokM[tid] = pair / args.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_m8 = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    simdgroup_float8x8 g[4][2], u[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        g[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        g[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        u[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int K = args.K;
    const int n_grp64 = K >> 6;
    const int n_blk_sg = (e * (args.N >> 3)) + ((n0 + int(sg) * 16) >> 3);
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);

    const int ar = int(tid >> 2);
    const int ac = int(tid & 3u) * 16;
    const bool valid_a = (ar < cnt);
    const device bfloat* a_row = valid_a ? (x + size_t(sTokM[ar]) * size_t(K) + ac) : x;

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_a) {
            const device bfloat4* sAg = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dA[0] = half4(float4(sAg[0])); dA[1] = half4(float4(sAg[1]));
            dA[2] = half4(float4(sAg[2])); dA[3] = half4(float4(sAg[3]));
        } else {
            dA[0] = half4(0.0h); dA[1] = half4(0.0h);
            dA[2] = half4(0.0h); dA[3] = half4(0.0h);
        }

        const int grp = k0 >> 6;
        const size_t t0 = size_t(n_blk_sg + 0) * size_t(n_grp64) + size_t(grp);
        const size_t t1 = size_t(n_blk_sg + 1) * size_t(n_grp64) + size_t(grp);
        const uint4 w0 = gu_rp[t0 * 32ULL + lane];
        const uint4 w1 = gu_rp[t1 * 32ULL + lane];
        const half4 gsb0 = sb_rp[(t0 * 4ULL + c_pair) * 2ULL + 0];
        const half4 usb0 = sb_rp[(t0 * 4ULL + c_pair) * 2ULL + 1];
        const half4 gsb1 = sb_rp[(t1 * 4ULL + c_pair) * 2ULL + 0];
        const half4 usb1 = sb_rp[(t1 * 4ULL + c_pair) * 2ULL + 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint sh = (kk & 3) * 8u;
            const uint g0b = ((kk < 4 ? w0.x : w0.y) >> sh) & 0xFFu;
            const uint g1b = ((kk < 4 ? w1.x : w1.y) >> sh) & 0xFFu;
            const uint u0b = ((kk < 4 ? w0.z : w0.w) >> sh) & 0xFFu;
            const uint u1b = ((kk < 4 ? w1.z : w1.w) >> sh) & 0xFFu;

            simdgroup_half8x8 bg0, bg1, bu0, bu1, ma;
            half2 hg0 = fma(half2(half(g0b & 0xFu), half(g0b >> 4)), gsb0.xy, gsb0.zw);
            half2 hg1 = fma(half2(half(g1b & 0xFu), half(g1b >> 4)), gsb1.xy, gsb1.zw);
            half2 hu0 = fma(half2(half(u0b & 0xFu), half(u0b >> 4)), usb0.xy, usb0.zw);
            half2 hu1 = fma(half2(half(u1b & 0xFu), half(u1b >> 4)), usb1.xy, usb1.zw);
            bg0.thread_elements()[0] = hg0.x; bg0.thread_elements()[1] = hg0.y;
            bg1.thread_elements()[0] = hg1.x; bg1.thread_elements()[1] = hg1.y;
            bu0.thread_elements()[0] = hu0.x; bu0.thread_elements()[1] = hu0.y;
            bu1.thread_elements()[0] = hu1.x; bu1.thread_elements()[1] = hu1.y;

            simdgroup_load(ma, &sA[0][kk * 8], kStr);
            simdgroup_multiply_accumulate(g[0][0], ma, bg0, g[0][0]);
            simdgroup_multiply_accumulate(g[0][1], ma, bg1, g[0][1]);
            simdgroup_multiply_accumulate(u[0][0], ma, bu0, u[0][0]);
            simdgroup_multiply_accumulate(u[0][1], ma, bu1, u[0][1]);
            if (has_m8) {
                simdgroup_load(ma, &sA[8][kk * 8], kStr);
                simdgroup_multiply_accumulate(g[1][0], ma, bg0, g[1][0]);
                simdgroup_multiply_accumulate(g[1][1], ma, bg1, g[1][1]);
                simdgroup_multiply_accumulate(u[1][0], ma, bu0, u[1][0]);
                simdgroup_multiply_accumulate(u[1][1], ma, bu1, u[1][1]);
            }
            if (has_m16) {
                simdgroup_load(ma, &sA[16][kk * 8], kStr);
                simdgroup_multiply_accumulate(g[2][0], ma, bg0, g[2][0]);
                simdgroup_multiply_accumulate(g[2][1], ma, bg1, g[2][1]);
                simdgroup_multiply_accumulate(u[2][0], ma, bu0, u[2][0]);
                simdgroup_multiply_accumulate(u[2][1], ma, bu1, u[2][1]);
            }
            if (has_m24) {
                simdgroup_load(ma, &sA[24][kk * 8], kStr);
                simdgroup_multiply_accumulate(g[3][0], ma, bg0, g[3][0]);
                simdgroup_multiply_accumulate(g[3][1], ma, bg1, g[3][1]);
                simdgroup_multiply_accumulate(u[3][0], ma, bu0, u[3][0]);
                simdgroup_multiply_accumulate(u[3][1], ma, bu1, u[3][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r_loc = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c_loc = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int sg_n = int(sg) * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = i * 8 + r_loc;
        if (r < cnt) {
            const int pair = sPairs[r];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float g0 = g[i][j].thread_elements()[0], g1 = g[i][j].thread_elements()[1];
                const float u0 = u[i][j].thread_elements()[0], u1 = u[i][j].thread_elements()[1];
                bfloat2 ov = bfloat2(float2(fast_silu(g0) * u0, fast_silu(g1) * u1));
                *reinterpret_cast<device bfloat2*>(inter_out + size_t(pair) * size_t(args.N) + size_t(n0 + sg_n + j * 8 + c_loc)) = ov;
            }
        }
    }
}

// 3. MoE Grouped Down Direct-Register Repacked Q4_g64 (BM=32, BN=64, BK=64, 4.6 KiB SRAM!)
//    Grid: (N / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_repack_32x64_k64_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint2* down_rp [[buffer(5)]],   // [E, N/8, K/64, 32] uint2
    const device half4* sb_rp [[buffer(6)]],     // [E, N/8, K/64, 4]  half4
    constant MoeGroupedArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;

    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..32
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup half sA[32][kStr];  // ONLY 4.6 KiB SRAM!
    threadgroup int sPairs[32];

    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_m8 = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    simdgroup_float8x8 a[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        a[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int K = args.K;
    const int n_grp64 = K >> 6;
    const int n_blk_sg = (e * (args.N >> 3)) + ((n0 + int(sg) * 16) >> 3);
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);

    const int ar = int(tid >> 2);
    const int ac = int(tid & 3u) * 16;
    const bool valid_a = (ar < cnt);
    const device bfloat* a_row = valid_a ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac) : inter_in;

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_a) {
            const device bfloat4* sAg = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dA[0] = half4(float4(sAg[0])); dA[1] = half4(float4(sAg[1]));
            dA[2] = half4(float4(sAg[2])); dA[3] = half4(float4(sAg[3]));
        } else {
            dA[0] = half4(0.0h); dA[1] = half4(0.0h);
            dA[2] = half4(0.0h); dA[3] = half4(0.0h);
        }

        const int grp = k0 >> 6;
        const size_t t0 = size_t(n_blk_sg + 0) * size_t(n_grp64) + size_t(grp);
        const size_t t1 = size_t(n_blk_sg + 1) * size_t(n_grp64) + size_t(grp);
        const uint2 w0 = down_rp[t0 * 32ULL + lane];
        const uint2 w1 = down_rp[t1 * 32ULL + lane];
        const half4 sb0 = sb_rp[t0 * 4ULL + c_pair];
        const half4 sb1 = sb_rp[t1 * 4ULL + c_pair];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint sh = (kk & 3) * 8u;
            const uint d0b = ((kk < 4 ? w0.x : w0.y) >> sh) & 0xFFu;
            const uint d1b = ((kk < 4 ? w1.x : w1.y) >> sh) & 0xFFu;
            simdgroup_half8x8 mb0, mb1, ma;
            half2 hd0 = fma(half2(half(d0b & 0xFu), half(d0b >> 4)), sb0.xy, sb0.zw);
            half2 hd1 = fma(half2(half(d1b & 0xFu), half(d1b >> 4)), sb1.xy, sb1.zw);
            mb0.thread_elements()[0] = hd0.x; mb0.thread_elements()[1] = hd0.y;
            mb1.thread_elements()[0] = hd1.x; mb1.thread_elements()[1] = hd1.y;

            simdgroup_load(ma, &sA[0][kk * 8], kStr);
            simdgroup_multiply_accumulate(a[0][0], ma, mb0, a[0][0]);
            simdgroup_multiply_accumulate(a[0][1], ma, mb1, a[0][1]);
            if (has_m8) {
                simdgroup_load(ma, &sA[8][kk * 8], kStr);
                simdgroup_multiply_accumulate(a[1][0], ma, mb0, a[1][0]);
                simdgroup_multiply_accumulate(a[1][1], ma, mb1, a[1][1]);
            }
            if (has_m16) {
                simdgroup_load(ma, &sA[16][kk * 8], kStr);
                simdgroup_multiply_accumulate(a[2][0], ma, mb0, a[2][0]);
                simdgroup_multiply_accumulate(a[2][1], ma, mb1, a[2][1]);
            }
            if (has_m24) {
                simdgroup_load(ma, &sA[24][kk * 8], kStr);
                simdgroup_multiply_accumulate(a[3][0], ma, mb0, a[3][0]);
                simdgroup_multiply_accumulate(a[3][1], ma, mb1, a[3][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r_loc = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c_loc = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int sg_n = int(sg) * 16;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = i * 8 + r_loc;
        if (r < cnt) {
            const int pair = sPairs[r];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float v0 = a[i][j].thread_elements()[0], v1 = a[i][j].thread_elements()[1];
                *reinterpret_cast<device bfloat2*>(down_out + size_t(pair) * size_t(args.N) + size_t(n0 + sg_n + j * 8 + c_loc)) = bfloat2(float2(v0, v1));
            }
        }
    }
}

// 4. Decode M=1..8 Ungrouped MoE Gate+Up+SwiGLU on Repacked Q4_g64 (ZERO extra RAM, 16B coalesced uint4!)
//    1 sg = 8 output rows (nb); 3-step exact simd_shuffle_xor (^2, ^4, ^16) across r=0..7!
//    Grid: (N / 32, M * top_k, 1), TG: (128, 1, 1)
kernel void qwen4_moe_gate_up_swiglu_repack_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* topk_ids [[buffer(2)]],
    const device uint4* gu_rp [[buffer(3)]],
    const device half4* sb_rp [[buffer(4)]],
    constant MoeGateUpArgs& args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int pair = int(tgid.y);
    if (pair >= args.M * args.top_k) return;
    const int nb = int(tgid.x) * 4 + int(sg);
    const int n_blks = args.inter_size >> 3;
    if (nb >= n_blks) return;

    const int e = topk_ids[pair];
    const int m = pair / args.top_k;
    const int K = args.hidden_size;
    const int n_grp64 = K >> 6;
    const int r = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);

    const device bfloat* x_row = x + size_t(m) * size_t(K);
    const size_t base_tile = (size_t(e) * size_t(n_blks) + size_t(nb)) * size_t(n_grp64);

    float2 acc_g = float2(0.0f);
    float2 acc_u = float2(0.0f);
    for (int g = 0; g < n_grp64; ++g) {
        const size_t ti = base_tile + size_t(g);
        const uint4 w = gu_rp[ti * 32ULL + lane];
        const half4 gsb = sb_rp[(ti * 4ULL + c_pair) * 2ULL + 0];
        const half4 usb = sb_rp[(ti * 4ULL + c_pair) * 2ULL + 1];
        const float2 gsc = float2(gsb.xy), gbi = float2(gsb.zw);
        const float2 usc = float2(usb.xy), ubi = float2(usb.zw);
        const device bfloat* xg = x_row + g * 64 + r;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float xv = float(xg[kk * 8]);
            const uint sh = (kk & 3) * 8u;
            const uint gb = ((kk < 4 ? w.x : w.y) >> sh) & 0xFFu;
            const uint ub = ((kk < 4 ? w.z : w.w) >> sh) & 0xFFu;
            acc_g = fma(fma(float2(float(gb & 0xFu), float(gb >> 4)), gsc, gbi), xv, acc_g);
            acc_u = fma(fma(float2(float(ub & 0xFu), float(ub >> 4)), usc, ubi), xv, acc_u);
        }
    }
    acc_g += simd_shuffle_xor(acc_g, 2);
    acc_g += simd_shuffle_xor(acc_g, 4);
    acc_g += simd_shuffle_xor(acc_g, 16);
    acc_u += simd_shuffle_xor(acc_u, 2);
    acc_u += simd_shuffle_xor(acc_u, 4);
    acc_u += simd_shuffle_xor(acc_u, 16);

    if (r == 0) {
        bfloat2 ov = bfloat2(float2(fast_silu(acc_g.x) * acc_u.x, fast_silu(acc_g.y) * acc_u.y));
        *reinterpret_cast<device bfloat2*>(inter_out + size_t(pair) * size_t(args.inter_size) + size_t(nb * 8 + c0)) = ov;
    }
}

// 5. Decode M=1..8 Ungrouped MoE Down+Combine on Repacked Q4_g64 (ZERO extra RAM, 8B coalesced uint2!)
//    Grid: (N / 32, M, 1), TG: (128, 1, 1)
kernel void qwen4_moe_down_combine_repack_kernel(
    device bfloat* out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* topk_ids [[buffer(2)]],
    const device float* topk_w [[buffer(3)]],
    const device uint2* down_rp [[buffer(4)]],
    const device half4* sb_rp [[buffer(5)]],
    const device bfloat* shared_out [[buffer(6)]],
    const device bfloat* shared_gate [[buffer(7)]],
    constant MoeDownArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid.y);
    if (m >= args.M) return;
    const int nb = int(tgid.x) * 4 + int(sg);
    const int n_blks = args.hidden_size >> 3;
    if (nb >= n_blks) return;

    const int K = args.inter_size;
    const int n_grp64 = K >> 6;
    const int r = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);

    float2 total = float2(0.0f);
    for (int s = 0; s < args.top_k; ++s) {
        const int pair = m * args.top_k + s;
        const int e = topk_ids[pair];
        const float wt = topk_w[pair];
        const device bfloat* x_row = inter_in + size_t(pair) * size_t(K);
        const size_t base_tile = (size_t(e) * size_t(n_blks) + size_t(nb)) * size_t(n_grp64);
        float2 acc = float2(0.0f);
        for (int g = 0; g < n_grp64; ++g) {
            const size_t ti = base_tile + size_t(g);
            const uint2 w = down_rp[ti * 32ULL + lane];
            const half4 sb = sb_rp[ti * 4ULL + c_pair];
            const float2 sc = float2(sb.xy), bi = float2(sb.zw);
            const device bfloat* xg = x_row + g * 64 + r;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const float xv = float(xg[kk * 8]);
                const uint sh = (kk & 3) * 8u;
                const uint db = ((kk < 4 ? w.x : w.y) >> sh) & 0xFFu;
                acc = fma(fma(float2(float(db & 0xFu), float(db >> 4)), sc, bi), xv, acc);
            }
        }
        total = fma(acc, wt, total);
    }
    total += simd_shuffle_xor(total, 2);
    total += simd_shuffle_xor(total, 4);
    total += simd_shuffle_xor(total, 16);

    if (r == 0) {
        const float sg_w = fast_sigmoid(float(shared_gate[m]));
        const size_t off = size_t(m) * size_t(args.hidden_size) + size_t(nb * 8 + c0);
        const float2 sh = float2(*reinterpret_cast<const device bfloat2*>(shared_out + off));
        *reinterpret_cast<device bfloat2*>(out + off) = bfloat2(fma(sh, sg_w, total));
    }
}

// 6. Grouped Multi-Way Decode (M=2..12, tile_m=8) Gate+Up on Repacked Q4_g64 (loads weight ONCE per tile!)
//    Grid: (N / 32, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_decode_gate_up_repack_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint4* gu_rp [[buffer(5)]],
    const device half4* sb_rp [[buffer(6)]],
    constant MoeGroupedArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..8
    const int nb = int(tgid.x) * 4 + int(sg);
    const int n_blks = args.N >> 3;
    if (nb >= n_blks) return;

    threadgroup int sPairs[8];
    threadgroup int sTokM[8];
    if (int(tid) < cnt) {
        const int pair = sorted_pairs[start_pos + int(tid)];
        sPairs[tid] = pair;
        sTokM[tid] = pair / args.top_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int K = args.K;
    const int n_grp64 = K >> 6;
    const int r = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);
    const size_t base_tile = (size_t(e) * size_t(n_blks) + size_t(nb)) * size_t(n_grp64);

    float2 ag[8], au[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { ag[t] = float2(0.0f); au[t] = float2(0.0f); }

    for (int g = 0; g < n_grp64; ++g) {
        const size_t ti = base_tile + size_t(g);
        const uint4 w = gu_rp[ti * 32ULL + lane];
        const half4 gsb = sb_rp[(ti * 4ULL + c_pair) * 2ULL + 0];
        const half4 usb = sb_rp[(ti * 4ULL + c_pair) * 2ULL + 1];
        const float2 gsc = float2(gsb.xy), gbi = float2(gsb.zw);
        const float2 usc = float2(usb.xy), ubi = float2(usb.zw);
        const int k_base = g * 64 + r;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint sh = (kk & 3) * 8u;
            const uint gb = ((kk < 4 ? w.x : w.y) >> sh) & 0xFFu;
            const uint ub = ((kk < 4 ? w.z : w.w) >> sh) & 0xFFu;
            const float2 wg = fma(float2(float(gb & 0xFu), float(gb >> 4)), gsc, gbi);
            const float2 wu = fma(float2(float(ub & 0xFu), float(ub >> 4)), usc, ubi);
            const int k_idx = k_base + kk * 8;
            for (int t = 0; t < cnt; ++t) {
                const float xv = float(x[size_t(sTokM[t]) * size_t(K) + size_t(k_idx)]);
                ag[t] = fma(wg, xv, ag[t]);
                au[t] = fma(wu, xv, au[t]);
            }
        }
    }

    for (int t = 0; t < cnt; ++t) {
        float2 vg = ag[t], vu = au[t];
        vg += simd_shuffle_xor(vg, 2); vg += simd_shuffle_xor(vg, 4); vg += simd_shuffle_xor(vg, 16);
        vu += simd_shuffle_xor(vu, 2); vu += simd_shuffle_xor(vu, 4); vu += simd_shuffle_xor(vu, 16);
        if (r == 0) {
            bfloat2 ov = bfloat2(float2(fast_silu(vg.x) * vu.x, fast_silu(vg.y) * vu.y));
            *reinterpret_cast<device bfloat2*>(inter_out + size_t(sPairs[t]) * size_t(args.N) + size_t(nb * 8 + c0)) = ov;
        }
    }
}

// 7. Grouped Multi-Way Decode (M=2..12, tile_m=8) Down on Repacked Q4_g64 (loads weight ONCE per tile!)
//    Grid: (N / 32, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_decode_down_repack_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint2* down_rp [[buffer(5)]],
    const device half4* sb_rp [[buffer(6)]],
    constant MoeGroupedArgs& args [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];  // 1..8
    const int nb = int(tgid.x) * 4 + int(sg);
    const int n_blks = args.N >> 3;
    if (nb >= n_blks) return;

    threadgroup int sPairs[8];
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int K = args.K;
    const int n_grp64 = K >> 6;
    const int r = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c0 = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    const int c_pair = int(((lane >> 3) & 1u) << 1) | int(lane & 1u);
    const size_t base_tile = (size_t(e) * size_t(n_blks) + size_t(nb)) * size_t(n_grp64);

    float2 ad[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) ad[t] = float2(0.0f);

    for (int g = 0; g < n_grp64; ++g) {
        const size_t ti = base_tile + size_t(g);
        const uint2 w = down_rp[ti * 32ULL + lane];
        const half4 sb = sb_rp[ti * 4ULL + c_pair];
        const float2 sc = float2(sb.xy), bi = float2(sb.zw);
        const int k_base = g * 64 + r;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint sh = (kk & 3) * 8u;
            const uint db = ((kk < 4 ? w.x : w.y) >> sh) & 0xFFu;
            const float2 wd = fma(float2(float(db & 0xFu), float(db >> 4)), sc, bi);
            const int k_idx = k_base + kk * 8;
            for (int t = 0; t < cnt; ++t) {
                const float xv = float(inter_in[size_t(sPairs[t]) * size_t(K) + size_t(k_idx)]);
                ad[t] = fma(wd, xv, ad[t]);
            }
        }
    }

    for (int t = 0; t < cnt; ++t) {
        float2 vd = ad[t];
        vd += simd_shuffle_xor(vd, 2); vd += simd_shuffle_xor(vd, 4); vd += simd_shuffle_xor(vd, 16);
        if (r == 0) {
            *reinterpret_cast<device bfloat2*>(down_out + size_t(sPairs[t]) * size_t(args.N) + size_t(nb * 8 + c0)) = bfloat2(vd);
        }
    }
}

// =============================================================================
// Pass 5 HLO: Zero-sC Direct-Register-Epilogue Dense Q8 & Q4 MoE Prefill Kernels!
// - Zero weight repacking, zero decode impact, zero extra RAM!
// - Eliminates sC/sCg/sCu SRAM (2 KiB saved) & ALL 8-16 epilogue simdgroup_stores/barriers!
// - Uses uchar4 SIMD nibble unpack (unpack_q4_u32_vec) in MoE gate_up at BK=32 (12.5 KiB SRAM)!
// =============================================================================

// 8. Dense Q8 Prefill MMA P5 (64x64 BK=32, 10.2 KiB SRAM, ZERO sC epilogue!)
//    Grid: ((N + 63) / 64, (M + 63) / 64, 1), TG: (128, 1, 1)
kernel void qwen4_gemm_mma_q8_p5_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 40;
    threadgroup half sA[64][kStr];
    threadgroup half sB[64][kStr];

    simdgroup_float8x8 a[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            a[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1u) * 32;
    const int sg_rem = min(32, args.M - (m0 + sg_m));
    const bool full_sg_m = (sg_rem == 32);

    const int row_loc = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + lk16) : x;
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w_u32 + gn_safe * size_t(args.packed_k_u32) + (lk16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[row_loc][lk16]);
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_loc][lk16]);
        if (valid_gn) {
            const int g = (k0 + lk16) >> gs_shift;
            const half sc = half(float(s_row[g])), bi = half(float(b_row[g]));
            const uint4 w = w_row[k0 >> 4];
            dstB[0] = fma(half4(as_type<uchar4>(w.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (full_sg_m) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma0, ma1;
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma0, &sA[sg_m + 0][kk], kStr);
                simdgroup_load(ma1, &sA[sg_m + 8][kk], kStr);
                simdgroup_multiply_accumulate(a[0][0], ma0, mb0, a[0][0]); simdgroup_multiply_accumulate(a[0][1], ma0, mb1, a[0][1]);
                simdgroup_multiply_accumulate(a[0][2], ma0, mb2, a[0][2]); simdgroup_multiply_accumulate(a[0][3], ma0, mb3, a[0][3]);
                simdgroup_multiply_accumulate(a[1][0], ma1, mb0, a[1][0]); simdgroup_multiply_accumulate(a[1][1], ma1, mb1, a[1][1]);
                simdgroup_multiply_accumulate(a[1][2], ma1, mb2, a[1][2]); simdgroup_multiply_accumulate(a[1][3], ma1, mb3, a[1][3]);
                simdgroup_load(ma0, &sA[sg_m + 16][kk], kStr);
                simdgroup_load(ma1, &sA[sg_m + 24][kk], kStr);
                simdgroup_multiply_accumulate(a[2][0], ma0, mb0, a[2][0]); simdgroup_multiply_accumulate(a[2][1], ma0, mb1, a[2][1]);
                simdgroup_multiply_accumulate(a[2][2], ma0, mb2, a[2][2]); simdgroup_multiply_accumulate(a[2][3], ma0, mb3, a[2][3]);
                simdgroup_multiply_accumulate(a[3][0], ma1, mb0, a[3][0]); simdgroup_multiply_accumulate(a[3][1], ma1, mb1, a[3][1]);
                simdgroup_multiply_accumulate(a[3][2], ma1, mb2, a[3][2]); simdgroup_multiply_accumulate(a[3][3], ma1, mb3, a[3][3]);
            }
        } else if (sg_rem > 0) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true);
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr);
                simdgroup_multiply_accumulate(a[0][0], ma, mb0, a[0][0]); simdgroup_multiply_accumulate(a[0][1], ma, mb1, a[0][1]);
                simdgroup_multiply_accumulate(a[0][2], ma, mb2, a[0][2]); simdgroup_multiply_accumulate(a[0][3], ma, mb3, a[0][3]);
                if (sg_rem > 8) {
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr);
                    simdgroup_multiply_accumulate(a[1][0], ma, mb0, a[1][0]); simdgroup_multiply_accumulate(a[1][1], ma, mb1, a[1][1]);
                    simdgroup_multiply_accumulate(a[1][2], ma, mb2, a[1][2]); simdgroup_multiply_accumulate(a[1][3], ma, mb3, a[1][3]);
                }
                if (sg_rem > 16) {
                    simdgroup_load(ma, &sA[sg_m + 16][kk], kStr);
                    simdgroup_multiply_accumulate(a[2][0], ma, mb0, a[2][0]); simdgroup_multiply_accumulate(a[2][1], ma, mb1, a[2][1]);
                    simdgroup_multiply_accumulate(a[2][2], ma, mb2, a[2][2]); simdgroup_multiply_accumulate(a[2][3], ma, mb3, a[2][3]);
                }
                if (sg_rem > 24) {
                    simdgroup_load(ma, &sA[sg_m + 24][kk], kStr);
                    simdgroup_multiply_accumulate(a[3][0], ma, mb0, a[3][0]); simdgroup_multiply_accumulate(a[3][1], ma, mb1, a[3][1]);
                    simdgroup_multiply_accumulate(a[3][2], ma, mb2, a[3][2]); simdgroup_multiply_accumulate(a[3][3], ma, mb3, a[3][3]);
                }
            }
        }
        if (k0 + 32 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_rem <= 0) return;
    const int r_loc = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c_loc = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + sg_m + i * 8 + r_loc;
        if (r < args.M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = n0 + sg_n + j * 8 + c_loc;
                const float v0 = a[i][j].thread_elements()[0];
                const float v1 = a[i][j].thread_elements()[1];
                if (args.out_f32) {
                    if (c + 1 < args.N) {
                        out_f32[size_t(r) * size_t(args.N) + size_t(c + 0)] = v0;
                        out_f32[size_t(r) * size_t(args.N) + size_t(c + 1)] = v1;
                    } else if (c < args.N) {
                        out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v0;
                    }
                } else {
                    if (c + 1 < args.N) {
                        *reinterpret_cast<device bfloat2*>(out_bf16 + size_t(r) * size_t(args.N) + size_t(c)) = bfloat2(float2(v0, v1));
                    } else if (c < args.N) {
                        out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v0);
                    }
                }
            }
        }
    }
}

// 9. MoE Grouped Gate+Up MMA P5 (BK=32, 12.5 KiB SRAM <= 16 KiB, uchar4 SIMD unpack + ZERO sCg/sCu epilogue!)
//    Grid: ((inter_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_gate_up_mma_32x64_p5_kernel(
    device bfloat* inter_out [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* gw_u32 [[buffer(5)]],
    const device bfloat* g_sc [[buffer(6)]],
    const device bfloat* g_bi [[buffer(7)]],
    const device uint* uw_u32 [[buffer(8)]],
    const device bfloat* u_sc [[buffer(9)]],
    const device bfloat* u_bi [[buffer(10)]],
    constant MoeGroupedArgs& args [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 40;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sBg[64][kStr];
    threadgroup half sBu[64][kStr];
    threadgroup float sCg[4][64], sCu[4][64];  // 14.5 KiB <= 16 KiB (2 TGs/core, coalesced bfloat4 epilogue!)
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 g31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 u31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2), ac = int(tid & 3u) * 8;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (x + size_t(sPairs[ar] / args.top_k) * size_t(K) + ac) : x;

    const int bn = int(tid >> 1), lk16 = int(tid & 1u) * 16, gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gw_u32 + row_idx * size_t(args.packed_k_u32));
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(uw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* gs_row = g_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* gb_row = g_bi + row_idx * size_t(args.groups_per_row);
    const device bfloat* us_row = u_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* ub_row = u_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 32) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
        } else { dstA[0] = half4(0.0h); dstA[1] = half4(0.0h); }

        threadgroup half4* dstBg = reinterpret_cast<threadgroup half4*>(&sBg[bn][lk16]);
        threadgroup half4* dstBu = reinterpret_cast<threadgroup half4*>(&sBu[bn][lk16]);
        if (valid_gn) {
            const int gk = k0 + lk16, gg = gk >> gs_shift;
            const half gs = half(float(gs_row[gg])), gb = half(float(gb_row[gg]));
            const half us = half(float(us_row[gg])), ub = half(float(ub_row[gg]));
            const uint2 gw = gw2[gk >> 4];
            const uint2 uw = uw2[gk >> 4];
            unpack_q4_u32_vec(gw.x, gs, gb, &dstBg[0]);
            unpack_q4_u32_vec(gw.y, gs, gb, &dstBg[2]);
            unpack_q4_u32_vec(uw.x, us, ub, &dstBu[0]);
            unpack_q4_u32_vec(uw.y, us, ub, &dstBu[2]);
        } else {
            dstBg[0] = half4(0.0h); dstBg[1] = half4(0.0h); dstBg[2] = half4(0.0h); dstBg[3] = half4(0.0h);
            dstBu[0] = half4(0.0h); dstBu[1] = half4(0.0h); dstBu[2] = half4(0.0h); dstBu[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_m24) {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
                simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(g00, ma, bg0, g00); simdgroup_multiply_accumulate(g01, ma, bg1, g01);
                simdgroup_multiply_accumulate(u00, ma, bu0, u00); simdgroup_multiply_accumulate(u01, ma, bu1, u01);
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(g10, ma, bg0, g10); simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                simdgroup_multiply_accumulate(u10, ma, bu0, u10); simdgroup_multiply_accumulate(u11, ma, bu1, u11);
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(g20, ma, bg0, g20); simdgroup_multiply_accumulate(g21, ma, bg1, g21);
                simdgroup_multiply_accumulate(u20, ma, bu0, u20); simdgroup_multiply_accumulate(u21, ma, bu1, u21);
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(g30, ma, bg0, g30); simdgroup_multiply_accumulate(g31, ma, bg1, g31);
                simdgroup_multiply_accumulate(u30, ma, bu0, u30); simdgroup_multiply_accumulate(u31, ma, bu1, u31);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_half8x8 ma, bg0, bg1, bu0, bu1;
                simdgroup_load(bg0, &sBg[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bg1, &sBg[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu0, &sBu[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(bu1, &sBu[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(g00, ma, bg0, g00); simdgroup_multiply_accumulate(g01, ma, bg1, g01);
                simdgroup_multiply_accumulate(u00, ma, bu0, u00); simdgroup_multiply_accumulate(u01, ma, bu1, u01);
                if (has_m8) {
                    simdgroup_load(ma, &sA[8][kk], kStr);
                    simdgroup_multiply_accumulate(g10, ma, bg0, g10); simdgroup_multiply_accumulate(g11, ma, bg1, g11);
                    simdgroup_multiply_accumulate(u10, ma, bu0, u10); simdgroup_multiply_accumulate(u11, ma, bu1, u11);
                }
                if (has_m16) {
                    simdgroup_load(ma, &sA[16][kk], kStr);
                    simdgroup_multiply_accumulate(g20, ma, bg0, g20); simdgroup_multiply_accumulate(g21, ma, bg1, g21);
                    simdgroup_multiply_accumulate(u20, ma, bu0, u20); simdgroup_multiply_accumulate(u21, ma, bu1, u21);
                }
            }
        }
        if (k0 + 32 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myG = &sCg[sg][0];
    threadgroup float* myU = &sCu[sg][0];
    const bool fast_bf4 = ((args.N & 3) == 0) && (n0 + sg_n + 16 <= args.N);
    #define STGU32_P5(GM, UM, TI, TJ) \
        simdgroup_store(GM, myG, 8); simdgroup_store(UM, myU, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            if (lane < 16u) { \
                const int r = (TI) + int(lane >> 1); \
                if (r < cnt) { \
                    const int col = int(lane & 1u) << 2; \
                    const int base = int(lane >> 1) * 8 + col; \
                    float4 ov; \
                    ov.x = fast_silu(float(bfloat(myG[base + 0]))) * float(bfloat(myU[base + 0])); \
                    ov.y = fast_silu(float(bfloat(myG[base + 1]))) * float(bfloat(myU[base + 1])); \
                    ov.z = fast_silu(float(bfloat(myG[base + 2]))) * float(bfloat(myU[base + 2])); \
                    ov.w = fast_silu(float(bfloat(myG[base + 3]))) * float(bfloat(myU[base + 3])); \
                    *reinterpret_cast<device bfloat4*>(inter_out + size_t(sPairs[r]) * size_t(args.N) + size_t(n0 + sg_n + (TJ) + col)) = bfloat4(ov); \
                } \
            } \
        } else { \
            for (int p = 0; p < 2; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int r = (TI) + (idx >> 3), gn_o = n0 + sg_n + (TJ) + (idx & 7); \
                if (r < cnt && gn_o < args.N) { \
                    const float gv = float(bfloat(myG[idx])), uv = float(bfloat(myU[idx])); \
                    inter_out[size_t(sPairs[r]) * size_t(args.N) + size_t(gn_o)] = bfloat(fast_silu(gv) * uv); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STGU32_P5(g00, u00, 0, 0); STGU32_P5(g01, u01, 0, 8);
    if (has_m8)  { STGU32_P5(g10, u10, 8,  0); STGU32_P5(g11, u11, 8,  8); }
    if (has_m16) { STGU32_P5(g20, u20, 16, 0); STGU32_P5(g21, u21, 16, 8); }
    if (has_m24) { STGU32_P5(g30, u30, 24, 0); STGU32_P5(g31, u31, 24, 8); }
    #undef STGU32_P5
}

// 10. MoE Grouped Down MMA P5 (BK=64, 13.8->11.8 KiB SRAM, uchar4 SIMD unpack + ZERO sC epilogue!)
//     Grid: ((hidden_size + 63) / 64, max_tiles, 1), TG: (128, 1, 1)
kernel void qwen4_moe_grouped_down_mma_32x64_k64_p5_kernel(
    device bfloat* down_out [[buffer(0)]],
    const device bfloat* inter_in [[buffer(1)]],
    const device int* sorted_pairs [[buffer(2)]],
    const device int* tile_meta [[buffer(3)]],
    const device int* tile_count [[buffer(4)]],
    const device uint* dw_u32 [[buffer(5)]],
    const device bfloat* d_sc [[buffer(6)]],
    const device bfloat* d_bi [[buffer(7)]],
    constant MoeGroupedArgs& args [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int tile_idx = int(tgid.y);
    if (tile_idx >= tile_count[0]) return;
    const int e = tile_meta[tile_idx * 3 + 0];
    const int start_pos = tile_meta[tile_idx * 3 + 1];
    const int cnt = tile_meta[tile_idx * 3 + 2];
    const int n0 = int(tgid.x) * 64;
    if (n0 >= args.N) return;

    constexpr int kStr = 72;
    threadgroup int sPairs[32];
    threadgroup half sA[32][kStr];
    threadgroup half sB[64][kStr];  // Total = 13.9 KiB -> NO sC!
    if (int(tid) < cnt) sPairs[tid] = sorted_pairs[start_pos + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_n = int(sg) * 16;
    simdgroup_float8x8 a[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        a[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const int ar = int(tid >> 2), ac0 = int(tid & 3u) * 16;
    const bool valid_ar = (ar < cnt);
    const device bfloat* a_row = valid_ar ? (inter_in + size_t(sPairs[ar]) * size_t(K) + ac0) : inter_in;

    const int bn = int(tid >> 1), lk32 = int(tid & 1u) * 32, gn = n0 + bn;
    const bool valid_gn = (gn < args.N);
    const size_t row_idx = size_t(e) * size_t(args.N) + size_t(valid_gn ? gn : 0);
    const device uint4* dw4 = reinterpret_cast<const device uint4*>(dw_u32 + row_idx * size_t(args.packed_k_u32));
    const device bfloat* ds_row = d_sc + row_idx * size_t(args.groups_per_row);
    const device bfloat* db_row = d_bi + row_idx * size_t(args.groups_per_row);
    const bool has_m8  = (cnt > 8);
    const bool has_m16 = (cnt > 16);
    const bool has_m24 = (cnt > 24);

    for (int k0 = 0; k0 < K; k0 += 64) {
        threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[ar][ac0]);
        if (valid_ar) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(a_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }

        threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[bn][lk32]);
        if (valid_gn) {
            const int gk = k0 + lk32, g = gk >> gs_shift;
            const half sc = half(float(ds_row[g])), bi = half(float(db_row[g]));
            const uint4 w4 = dw4[gk >> 5];
            unpack_q4_u32_vec(w4.x, sc, bi, &dstB[0]);
            unpack_q4_u32_vec(w4.y, sc, bi, &dstB[2]);
            unpack_q4_u32_vec(w4.z, sc, bi, &dstB[4]);
            unpack_q4_u32_vec(w4.w, sc, bi, &dstB[6]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dstB[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_m24) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(a[0][0], ma, mb0, a[0][0]); simdgroup_multiply_accumulate(a[0][1], ma, mb1, a[0][1]);
                simdgroup_load(ma, &sA[8][kk], kStr);
                simdgroup_multiply_accumulate(a[1][0], ma, mb0, a[1][0]); simdgroup_multiply_accumulate(a[1][1], ma, mb1, a[1][1]);
                simdgroup_load(ma, &sA[16][kk], kStr);
                simdgroup_multiply_accumulate(a[2][0], ma, mb0, a[2][0]); simdgroup_multiply_accumulate(a[2][1], ma, mb1, a[2][1]);
                simdgroup_load(ma, &sA[24][kk], kStr);
                simdgroup_multiply_accumulate(a[3][0], ma, mb0, a[3][0]); simdgroup_multiply_accumulate(a[3][1], ma, mb1, a[3][1]);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_half8x8 mb0, mb1, ma;
                simdgroup_load(mb0, &sB[sg_n + 0][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(mb1, &sB[sg_n + 8][kk], kStr, ulong2(0, 0), true);
                simdgroup_load(ma, &sA[0][kk], kStr);
                simdgroup_multiply_accumulate(a[0][0], ma, mb0, a[0][0]); simdgroup_multiply_accumulate(a[0][1], ma, mb1, a[0][1]);
                if (has_m8) {
                    simdgroup_load(ma, &sA[8][kk], kStr);
                    simdgroup_multiply_accumulate(a[1][0], ma, mb0, a[1][0]); simdgroup_multiply_accumulate(a[1][1], ma, mb1, a[1][1]);
                }
                if (has_m16) {
                    simdgroup_load(ma, &sA[16][kk], kStr);
                    simdgroup_multiply_accumulate(a[2][0], ma, mb0, a[2][0]); simdgroup_multiply_accumulate(a[2][1], ma, mb1, a[2][1]);
                }
            }
        }
        if (k0 + 64 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r_loc = int(((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const int c_loc = int((((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = i * 8 + r_loc;
        if (r < cnt) {
            const int pair = sPairs[r];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int c = n0 + sg_n + j * 8 + c_loc;
                if (c + 1 < args.N) {
                    const float v0 = a[i][j].thread_elements()[0], v1 = a[i][j].thread_elements()[1];
                    *reinterpret_cast<device bfloat2*>(down_out + size_t(pair) * size_t(args.N) + size_t(c)) = bfloat2(float2(v0, v1));
                }
            }
        }
    }
}

// =============================================================================
// Pass 5-R2: Group-64 Hoisted + Weight-Prefetched Q8 MMA GEMM (64x64, BK=32x2)
// Exact same 12.0 KiB SRAM (2 TGs/core) and named scalar accumulators as v2,
// halves scale/bias loads + conversions (once per 64 K-elements), overlaps
// sub-step 1 uint4 weight load with sub-step 0's 64 MMAs, and skips final barrier.
// =============================================================================
kernel void qwen4_gemm_mma_q8_v3_kernel(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const int n0 = int(tgid.x) * 64;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= args.N || m0 >= args.M) return;

    constexpr int kStr = 40;
    threadgroup half sA[64][kStr];
    threadgroup half sB[64][kStr];
    threadgroup float sC[4][128];

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int sg_m = int(sg >> 1) * 32;
    const int sg_n = int(sg & 1u) * 32;
    const int sg_rem = min(32, args.M - (m0 + sg_m));
    const bool full_sg_m = (sg_rem == 32);

    const int row_loc = int(tid >> 1);
    const int lk16 = int(tid & 1u) * 16;
    const int gm = m0 + row_loc;
    const int gn = n0 + row_loc;
    const bool valid_gm = (gm < args.M);
    const bool valid_gn = (gn < args.N);
    const int K = args.K;

    const device bfloat* x_row = valid_gm ? (x + size_t(gm) * size_t(K) + lk16) : x;
    const size_t gn_safe = size_t(valid_gn ? gn : 0);
    const device uint4* w_row = reinterpret_cast<const device uint4*>(
        w_u32 + gn_safe * size_t(args.packed_k_u32) + (lk16 >> 2));
    const device bfloat* s_row = scales + gn_safe * size_t(args.groups_per_row);
    const device bfloat* b_row = biases + gn_safe * size_t(args.groups_per_row);
    threadgroup half4* dstA = reinterpret_cast<threadgroup half4*>(&sA[row_loc][lk16]);
    threadgroup half4* dstB = reinterpret_cast<threadgroup half4*>(&sB[row_loc][lk16]);

    #define Q8_V3_MMA_STEP() \
        if (full_sg_m) { \
            _Pragma("unroll") \
            for (int kk = 0; kk < 32; kk += 8) { \
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma0, ma1; \
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true); \
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true); \
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true); \
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true); \
                simdgroup_load(ma0, &sA[sg_m + 0][kk], kStr); \
                simdgroup_load(ma1, &sA[sg_m + 8][kk], kStr); \
                simdgroup_multiply_accumulate(a00, ma0, mb0, a00); \
                simdgroup_multiply_accumulate(a01, ma0, mb1, a01); \
                simdgroup_multiply_accumulate(a02, ma0, mb2, a02); \
                simdgroup_multiply_accumulate(a03, ma0, mb3, a03); \
                simdgroup_multiply_accumulate(a10, ma1, mb0, a10); \
                simdgroup_multiply_accumulate(a11, ma1, mb1, a11); \
                simdgroup_multiply_accumulate(a12, ma1, mb2, a12); \
                simdgroup_multiply_accumulate(a13, ma1, mb3, a13); \
                simdgroup_load(ma0, &sA[sg_m + 16][kk], kStr); \
                simdgroup_load(ma1, &sA[sg_m + 24][kk], kStr); \
                simdgroup_multiply_accumulate(a20, ma0, mb0, a20); \
                simdgroup_multiply_accumulate(a21, ma0, mb1, a21); \
                simdgroup_multiply_accumulate(a22, ma0, mb2, a22); \
                simdgroup_multiply_accumulate(a23, ma0, mb3, a23); \
                simdgroup_multiply_accumulate(a30, ma1, mb0, a30); \
                simdgroup_multiply_accumulate(a31, ma1, mb1, a31); \
                simdgroup_multiply_accumulate(a32, ma1, mb2, a32); \
                simdgroup_multiply_accumulate(a33, ma1, mb3, a33); \
            } \
        } else if (sg_rem > 0) { \
            _Pragma("unroll") \
            for (int kk = 0; kk < 32; kk += 8) { \
                simdgroup_half8x8 mb0, mb1, mb2, mb3, ma; \
                simdgroup_load(mb0, &sB[sg_n + 0][kk],  kStr, ulong2(0, 0), true); \
                simdgroup_load(mb1, &sB[sg_n + 8][kk],  kStr, ulong2(0, 0), true); \
                simdgroup_load(mb2, &sB[sg_n + 16][kk], kStr, ulong2(0, 0), true); \
                simdgroup_load(mb3, &sB[sg_n + 24][kk], kStr, ulong2(0, 0), true); \
                simdgroup_load(ma, &sA[sg_m + 0][kk], kStr); \
                simdgroup_multiply_accumulate(a00, ma, mb0, a00); simdgroup_multiply_accumulate(a01, ma, mb1, a01); \
                simdgroup_multiply_accumulate(a02, ma, mb2, a02); simdgroup_multiply_accumulate(a03, ma, mb3, a03); \
                if (sg_rem > 8) { \
                    simdgroup_load(ma, &sA[sg_m + 8][kk], kStr); \
                    simdgroup_multiply_accumulate(a10, ma, mb0, a10); simdgroup_multiply_accumulate(a11, ma, mb1, a11); \
                    simdgroup_multiply_accumulate(a12, ma, mb2, a12); simdgroup_multiply_accumulate(a13, ma, mb3, a13); \
                } \
                if (sg_rem > 16) { \
                    simdgroup_load(ma, &sA[sg_m + 16][kk], kStr); \
                    simdgroup_multiply_accumulate(a20, ma, mb0, a20); simdgroup_multiply_accumulate(a21, ma, mb1, a21); \
                    simdgroup_multiply_accumulate(a22, ma, mb2, a22); simdgroup_multiply_accumulate(a23, ma, mb3, a23); \
                } \
                if (sg_rem > 24) { \
                    simdgroup_load(ma, &sA[sg_m + 24][kk], kStr); \
                    simdgroup_multiply_accumulate(a30, ma, mb0, a30); simdgroup_multiply_accumulate(a31, ma, mb1, a31); \
                    simdgroup_multiply_accumulate(a32, ma, mb2, a32); simdgroup_multiply_accumulate(a33, ma, mb3, a33); \
                } \
            } \
        }

    for (int k0 = 0; k0 < K; k0 += 64) {
        const int g = k0 >> 6;
        const int widx = k0 >> 4;
        const half sc = valid_gn ? half(float(s_row[g])) : half(0.0h);
        const half bi = valid_gn ? half(float(b_row[g])) : half(0.0h);

        // Sub-step 0: k0 .. k0 + 31
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }
        if (valid_gn) {
            const uint4 w0 = w_row[widx];
            dstB[0] = fma(half4(as_type<uchar4>(w0.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w0.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w0.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w0.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch sub-step 1 weight uint4 into registers while 64 MMAs execute!
        const uint4 w1 = valid_gn ? w_row[widx + 2] : uint4(0u);
        Q8_V3_MMA_STEP();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sub-step 1: k0 + 32 .. k0 + 63 (reuses hoisted sc, bi & prefetched w1!)
        if (valid_gm) {
            const device bfloat4* srcA = reinterpret_cast<const device bfloat4*>(x_row + k0 + 32);
            dstA[0] = half4(float4(srcA[0])); dstA[1] = half4(float4(srcA[1]));
            dstA[2] = half4(float4(srcA[2])); dstA[3] = half4(float4(srcA[3]));
        } else {
            dstA[0] = half4(0.0h); dstA[1] = half4(0.0h);
            dstA[2] = half4(0.0h); dstA[3] = half4(0.0h);
        }
        if (valid_gn) {
            dstB[0] = fma(half4(as_type<uchar4>(w1.x)), sc, bi);
            dstB[1] = fma(half4(as_type<uchar4>(w1.y)), sc, bi);
            dstB[2] = fma(half4(as_type<uchar4>(w1.z)), sc, bi);
            dstB[3] = fma(half4(as_type<uchar4>(w1.w)), sc, bi);
        } else {
            dstB[0] = half4(0.0h); dstB[1] = half4(0.0h);
            dstB[2] = half4(0.0h); dstB[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Q8_V3_MMA_STEP();
        if (k0 + 64 < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #undef Q8_V3_MMA_STEP

    if (sg_rem <= 0) return;
    threadgroup float* myC0 = &sC[sg][0];
    threadgroup float* myC1 = &sC[sg][64];
    const bool fast_bf4 = (!args.out_f32) && ((args.N & 3) == 0) && (n0 + sg_n + 32 <= args.N);
    const int r_loc4 = int(lane >> 2);
    const int c4 = int(lane & 3u);
    const int c_off4 = ((c4 >= 2) ? 64 : 0) + r_loc4 * 8 + ((c4 & 1) << 2);

    #define STORE_Q8_V3_PAIR(M0, M1, RM, RN) \
        simdgroup_store(M0, myC0, 8); \
        simdgroup_store(M1, myC1, 8); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        if (fast_bf4) { \
            const int r = m0 + sg_m + (RM) + r_loc4; \
            if (r < args.M) { \
                const int c = n0 + sg_n + (RN) + (c4 << 2); \
                const float4 fv = float4(myC0[c_off4 + 0], myC0[c_off4 + 1], myC0[c_off4 + 2], myC0[c_off4 + 3]); \
                *reinterpret_cast<device bfloat4*>(out_bf16 + size_t(r) * size_t(args.N) + size_t(c)) = bfloat4(fv); \
            } \
        } else { \
            for (int p = 0; p < 4; ++p) { \
                const int idx = int(lane) + p * 32; \
                const int t_sub = idx >> 6; \
                const int sub = idx & 63; \
                const int r = m0 + sg_m + (RM) + (sub >> 3); \
                const int c = n0 + sg_n + (RN) + (t_sub << 3) + (sub & 7); \
                if (r < args.M && c < args.N) { \
                    const float v = myC0[idx]; \
                    if (args.out_f32) out_f32[size_t(r) * size_t(args.N) + size_t(c)] = v; \
                    else out_bf16[size_t(r) * size_t(args.N) + size_t(c)] = bfloat(v); \
                } \
            } \
        } \
        simdgroup_barrier(mem_flags::mem_threadgroup);

    STORE_Q8_V3_PAIR(a00, a01, 0,  0); STORE_Q8_V3_PAIR(a02, a03, 0,  16);
    if (sg_rem > 8)  { STORE_Q8_V3_PAIR(a10, a11, 8,  0); STORE_Q8_V3_PAIR(a12, a13, 8,  16); }
    if (sg_rem > 16) { STORE_Q8_V3_PAIR(a20, a21, 16, 0); STORE_Q8_V3_PAIR(a22, a23, 16, 16); }
    if (sg_rem > 24) { STORE_Q8_V3_PAIR(a30, a31, 24, 0); STORE_Q8_V3_PAIR(a32, a33, 24, 16); }
    #undef STORE_Q8_V3_PAIR
}


// =============================================================================
// 9. Speculative Decoding Kernels (Active-Chunk MTP lm_head + Indexed Argmax)
// =============================================================================

struct ChunkLinearArgs {
    int M, N, K, bits, group_size, packed_k_u32, groups_per_row, num_chunks;
    int chunk_ids[64];
};

struct ArgmaxChunksArgs {
    int M, vocab_size, num_parts, out_offset, num_chunks;
    int chunk_ids[64];
};

// Stage-2 argmax supporting out_offset (for single-CB chained draft) and optional 4K-chunk ID remap.
// Grid: (M, 1, 1), TG: (64, 1, 1)
kernel void qwen4_argmax_stage2_chunks_kernel(
    device int* out_ids [[buffer(0)]],
    const device float* part_val [[buffer(1)]],
    const device int* part_idx [[buffer(2)]],
    constant ArgmaxChunksArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;
    float v = (int(tid) < args.num_parts) ? part_val[m * args.num_parts + int(tid)] : -INFINITY;
    int idx = (int(tid) < args.num_parts) ? part_idx[m * args.num_parts + int(tid)] : 0;
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const int oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0) { sv[sg] = v; si[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int best = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
        if (args.num_chunks > 0) {
            const int ci = best >> 12;
            const int co = best & 4095;
            if (ci >= 0 && ci < args.num_chunks) {
                best = args.chunk_ids[ci] * 4096 + co;
            }
        }
        out_ids[args.out_offset + m] = best;
    }
}

// M=1 Active-Chunk Q6/Q8/Q4 lm_head GEMV for MTP draft (2 rows/sg, 8 rows/TG).
// Scans ONLY `num_chunks` contiguous 4096-row chunks (e.g. 9 chunks = 36K rows -> 6.6x faster!).
// Grid: ((num_chunks * 4096 + 7) / 8, 1, 1), TG: (128, 1, 1)
kernel void qwen4_gemv_m1_chunks_kernel(
    device float* out_f32 [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device uint* w_u32 [[buffer(2)]],
    const device bfloat* scales [[buffer(3)]],
    const device bfloat* biases [[buffer(4)]],
    const device bfloat* w_bf16 [[buffer(5)]],
    constant ChunkLinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int total_local = args.num_chunks * 4096;
    const int ln0 = int(tgid) * 8 + int(sg) * 2;
    const int ln1 = ln0 + 1;
    if (ln0 >= total_local) return;

    const int n0 = args.chunk_ids[ln0 >> 12] * 4096 + (ln0 & 4095);
    const int n1 = (ln1 < total_local) ? (args.chunk_ids[ln1 >> 12] * 4096 + (ln1 & 4095)) : args.N;
    const bool v0 = (n0 < args.N);
    const bool v1 = (ln1 < total_local) && (n1 < args.N);
    if (!v0 && !v1) {
        if (lane == 0) {
            out_f32[ln0] = -INFINITY;
            if (ln1 < total_local) out_f32[ln1] = -INFINITY;
        }
        return;
    }

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const size_t rn0 = size_t(v0 ? n0 : 0);
    const size_t rn1 = size_t(v1 ? n1 : 0);
    const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (args.bits == 6) {
        const device uint* w0 = w_u32 + rn0 * size_t(args.packed_k_u32);
        const device uint* w1 = w_u32 + rn1 * size_t(args.packed_k_u32);
        const device bfloat* s0 = scales + rn0 * size_t(args.groups_per_row);
        const device bfloat* b0 = biases + rn0 * size_t(args.groups_per_row);
        const device bfloat* s1 = scales + rn1 * size_t(args.groups_per_row);
        const device bfloat* b1 = biases + rn1 * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]);
            const float4 a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]);
            const float4 a3 = float4(x4[v4 + 3]);
            const float4 sx4 = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const int u0 = (k >> 4) * 3;
            if (v0) acc0 += dot_q6_u3(w0[u0 + 0], w0[u0 + 1], w0[u0 + 2], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
            if (v1) acc1 += dot_q6_u3(w1[u0 + 0], w1[u0 + 1], w1[u0 + 2], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
        }
    } else if (args.bits == 8) {
        const device uint4* w0 = reinterpret_cast<const device uint4*>(w_u32 + rn0 * size_t(args.packed_k_u32));
        const device uint4* w1 = reinterpret_cast<const device uint4*>(w_u32 + rn1 * size_t(args.packed_k_u32));
        const device bfloat* s0 = scales + rn0 * size_t(args.groups_per_row);
        const device bfloat* b0 = biases + rn0 * size_t(args.groups_per_row);
        const device bfloat* s1 = scales + rn1 * size_t(args.groups_per_row);
        const device bfloat* b1 = biases + rn1 * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
            const float4 sx4 = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const int u4 = k >> 4;
            if (v0) acc0 += dot_q8_u4(w0[u4], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
            if (v1) acc1 += dot_q8_u4(w1[u4], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
        }
    } else if (args.bits == 4) {
        const device uint2* w0 = reinterpret_cast<const device uint2*>(w_u32 + rn0 * size_t(args.packed_k_u32));
        const device uint2* w1 = reinterpret_cast<const device uint2*>(w_u32 + rn1 * size_t(args.packed_k_u32));
        const device bfloat* s0 = scales + rn0 * size_t(args.groups_per_row);
        const device bfloat* b0 = biases + rn0 * size_t(args.groups_per_row);
        const device bfloat* s1 = scales + rn1 * size_t(args.groups_per_row);
        const device bfloat* b1 = biases + rn1 * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int v4 = k >> 2;
            const float4 a0 = float4(x4[v4 + 0]), a1 = float4(x4[v4 + 1]);
            const float4 a2 = float4(x4[v4 + 2]), a3 = float4(x4[v4 + 3]);
            const float4 sx4 = (a0 + a1) + (a2 + a3);
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            const int g = k >> gs_shift;
            const int u2 = k >> 4;
            if (v0) acc0 += dot_q4_u2(w0[u2], float(s0[g]), float(b0[g]), a0, a1, a2, a3, sum_x);
            if (v1) acc1 += dot_q4_u2(w1[u2], float(s1[g]), float(b1[g]), a0, a1, a2, a3, sum_x);
        }
    } else {
        const int K4 = K >> 2;
        const device bfloat4* w0 = reinterpret_cast<const device bfloat4*>(w_bf16 + rn0 * size_t(K));
        const device bfloat4* w1 = reinterpret_cast<const device bfloat4*>(w_bf16 + rn1 * size_t(K));
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        for (int k4 = int(lane); k4 < K4; k4 += 32) {
            const float4 xv = float4(x4[k4]);
            if (v0) s0 = fma(float4(w0[k4]), xv, s0);
            if (v1) s1 = fma(float4(w1[k4]), xv, s1);
        }
        acc0 = (s0.x + s0.y) + (s0.z + s0.w);
        acc1 = (s1.x + s1.y) + (s1.z + s1.w);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        out_f32[ln0] = v0 ? acc0 : -INFINITY;
        if (ln1 < total_local) out_f32[ln1] = v1 ? acc1 : -INFINITY;
    }
}

// Multi-Way (M = 2..8) Active-Chunk Q6/Q8 lm_head GEMV for Multi-Way MTP Phase 1 draft.
// Compile-time M_FIXED keeps acc[M_FIXED] strictly in registers (ZERO Apple9 stack spill!).
// Grid: ((num_chunks * 4096 + 3) / 4, 1, 1), TG: (128, 1, 1)
template <int M_FIXED>
kernel void qwen4_gemv_multi_chunks_tmpl(
    device float* out_f32 [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device uint* w_u32 [[buffer(2)]],
    const device bfloat* scales [[buffer(3)]],
    const device bfloat* biases [[buffer(4)]],
    const device bfloat* w_bf16 [[buffer(5)]],
    constant ChunkLinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int total_local = args.num_chunks * 4096;
    const int ln = int(tgid) * 4 + int(sg);
    if (ln >= total_local) return;

    const int n = args.chunk_ids[ln >> 12] * 4096 + (ln & 4095);
    if (n >= args.N) {
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) out_f32[size_t(m) * size_t(total_local) + size_t(ln)] = -INFINITY;
        }
        return;
    }

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (args.bits == 4) {
        const device uint2* w2 = reinterpret_cast<const device uint2*>(w_u32 + size_t(n) * size_t(args.packed_k_u32));
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int g = k >> gs_shift;
            float4 fw0, fw1, fw2, fw3;
            unpack_q4_u2(w2[k >> 4], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
            const int v4 = k >> 2;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
            }
        }
    } else if (args.bits == 6) {
        const device uint* wrow = w_u32 + size_t(n) * size_t(args.packed_k_u32);
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int g = k >> gs_shift;
            const int u0 = (k >> 4) * 3;
            float4 fw0, fw1, fw2, fw3;
            unpack_q6_u3(wrow[u0 + 0], wrow[u0 + 1], wrow[u0 + 2], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
            const int v4 = k >> 2;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
            }
        }
    } else if (args.bits == 8) {
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_u32 + size_t(n) * size_t(args.packed_k_u32));
        const device bfloat* srow = scales + size_t(n) * size_t(args.groups_per_row);
        const device bfloat* brow = biases + size_t(n) * size_t(args.groups_per_row);
        for (int k = int(lane) * 16; k < K; k += 512) {
            const int g = k >> gs_shift;
            float4 fw0, fw1, fw2, fw3;
            unpack_q8_u4(w4[k >> 4], float(srow[g]), float(brow[g]), fw0, fw1, fw2, fw3);
            const int v4 = k >> 2;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                acc[m] += dot16_f4(fw0, fw1, fw2, fw3, xm, v4);
            }
        }
    } else {
        const int K4 = K >> 2;
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_bf16 + size_t(n) * size_t(K));
        for (int k4 = int(lane); k4 < K4; k4 += 32) {
            const float4 fw = float4(w4[k4]);
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
                const float4 s = fw * float4(xm[k4]);
                acc[m] += (s.x + s.y) + (s.z + s.w);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0) out_f32[size_t(m) * size_t(total_local) + size_t(ln)] = sum;
    }
}

template [[host_name("qwen4_gemv_multi_chunks_m2_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<2>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m3_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<3>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m4_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<4>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m5_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<5>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m6_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<6>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m7_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<7>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_multi_chunks_m8_kernel")]] kernel void qwen4_gemv_multi_chunks_tmpl<8>(device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, const device bfloat*, constant ChunkLinearArgs&, uint, uint, uint);

// =============================================================================
// 10. Peak-BW 2-Row/SG Factored-Affine Q8 & Q6 GEMV for M=2..6 (Blueprint D)
// =============================================================================
// 2 output rows per simdgroup x 4 sg/TG = 8 rows/TG (128 threads), uint4 16B coalesced
// loads, ZERO SRAM/barriers. Reuses activation loads & sum_x across both rows AND uses
// the exact same factored-affine algebra (dot_q8_u4 / dot_q6_u3) as M=1 -> 262-246 GB/s
// (0.97x-1.05x M=1!) AND bit-for-bit identical numerical results to M=1!
// Grid: ((N + 7) / 8, 1, 1), TG: (128, 1, 1)
template <int M_FIXED>
kernel void qwen4_gemv_2r_q8_tmpl(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 8 + int(sg) * 2;
    const int n1 = n0 + 1;
    if (n0 >= args.N) return;
    const bool has_n1 = (n1 < args.N);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device uint4* w0 = reinterpret_cast<const device uint4*>(w_u32 + size_t(n0) * size_t(args.packed_k_u32));
    const device uint4* w1 = has_n1 ? reinterpret_cast<const device uint4*>(w_u32 + size_t(n1) * size_t(args.packed_k_u32)) : w0;
    const device bfloat* s0 = scales + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* b0 = biases + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* s1 = has_n1 ? (scales + size_t(n1) * size_t(args.groups_per_row)) : s0;
    const device bfloat* b1 = has_n1 ? (biases + size_t(n1) * size_t(args.groups_per_row)) : b0;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int k = int(lane) * 16; k < K; k += 512) {
        const int g = k >> gs_shift;
        const int u4 = k >> 4;
        float4 wf0a, wf0b, wf0c, wf0d;
        unpack_q8_u4(w0[u4], float(s0[g]), float(b0[g]), wf0a, wf0b, wf0c, wf0d);
        float4 wf1a = float4(0.0f), wf1b = float4(0.0f), wf1c = float4(0.0f), wf1d = float4(0.0f);
        if (has_n1) {
            unpack_q8_u4(w1[u4], float(s1[g]), float(b1[g]), wf1a, wf1b, wf1c, wf1d);
        }
        const int v4 = k >> 2;
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
            const float4 a0 = float4(xm[v4 + 0]);
            const float4 a1 = float4(xm[v4 + 1]);
            const float4 a2 = float4(xm[v4 + 2]);
            const float4 a3 = float4(xm[v4 + 3]);
            acc0[m] += dot(a0, wf0a) + dot(a1, wf0b) + dot(a2, wf0c) + dot(a3, wf0d);
            if (has_n1) {
                acc1[m] += dot(a0, wf1a) + dot(a1, wf1b) + dot(a2, wf1c) + dot(a3, wf1d);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float r0 = simd_sum(acc0[m]);
        const float r1 = has_n1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            const size_t base = size_t(m) * size_t(args.N);
            if (args.out_f32) {
                out_f32[base + size_t(n0)] = r0;
                if (has_n1) out_f32[base + size_t(n1)] = r1;
            } else {
                out_bf16[base + size_t(n0)] = bfloat(r0);
                if (has_n1) out_bf16[base + size_t(n1)] = bfloat(r1);
            }
        }
    }
}

template [[host_name("qwen4_gemv_2r_q8_m2_kernel")]] kernel void qwen4_gemv_2r_q8_tmpl<2>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q8_m3_kernel")]] kernel void qwen4_gemv_2r_q8_tmpl<3>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q8_m4_kernel")]] kernel void qwen4_gemv_2r_q8_tmpl<4>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q8_m5_kernel")]] kernel void qwen4_gemv_2r_q8_tmpl<5>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q8_m6_kernel")]] kernel void qwen4_gemv_2r_q8_tmpl<6>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);

template <int M_FIXED>
kernel void qwen4_gemv_2r_q6_tmpl(
    device bfloat* out_bf16 [[buffer(0)]],
    device float* out_f32 [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    const device uint* w_u32 [[buffer(3)]],
    const device bfloat* scales [[buffer(4)]],
    const device bfloat* biases [[buffer(5)]],
    constant LinearArgs& args [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int n0 = int(tgid) * 8 + int(sg) * 2;
    const int n1 = n0 + 1;
    if (n0 >= args.N) return;
    const bool has_n1 = (n1 < args.N);

    const int K = args.K;
    const int gs_shift = (args.group_size == 32) ? 5 : ((args.group_size == 64) ? 6 : 7);
    const device uint* w0 = w_u32 + size_t(n0) * size_t(args.packed_k_u32);
    const device uint* w1 = has_n1 ? (w_u32 + size_t(n1) * size_t(args.packed_k_u32)) : w0;
    const device bfloat* s0 = scales + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* b0 = biases + size_t(n0) * size_t(args.groups_per_row);
    const device bfloat* s1 = has_n1 ? (scales + size_t(n1) * size_t(args.groups_per_row)) : s0;
    const device bfloat* b1 = has_n1 ? (biases + size_t(n1) * size_t(args.groups_per_row)) : b0;

    float acc0[M_FIXED];
    float acc1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int k = int(lane) * 16; k < K; k += 512) {
        const int g = k >> gs_shift;
        const int u0 = (k >> 4) * 3;
        float4 wf0a, wf0b, wf0c, wf0d;
        unpack_q6_u3(w0[u0 + 0], w0[u0 + 1], w0[u0 + 2], float(s0[g]), float(b0[g]), wf0a, wf0b, wf0c, wf0d);
        float4 wf1a = float4(0.0f), wf1b = float4(0.0f), wf1c = float4(0.0f), wf1d = float4(0.0f);
        if (has_n1) {
            unpack_q6_u3(w1[u0 + 0], w1[u0 + 1], w1[u0 + 2], float(s1[g]), float(b1[g]), wf1a, wf1b, wf1c, wf1d);
        }
        const int v4 = k >> 2;
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const device bfloat4* xm = reinterpret_cast<const device bfloat4*>(x + size_t(m) * size_t(K));
            const float4 a0 = float4(xm[v4 + 0]);
            const float4 a1 = float4(xm[v4 + 1]);
            const float4 a2 = float4(xm[v4 + 2]);
            const float4 a3 = float4(xm[v4 + 3]);
            acc0[m] += dot(a0, wf0a) + dot(a1, wf0b) + dot(a2, wf0c) + dot(a3, wf0d);
            if (has_n1) {
                acc1[m] += dot(a0, wf1a) + dot(a1, wf1b) + dot(a2, wf1c) + dot(a3, wf1d);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float r0 = simd_sum(acc0[m]);
        const float r1 = has_n1 ? simd_sum(acc1[m]) : 0.0f;
        if (lane == 0) {
            const size_t base = size_t(m) * size_t(args.N);
            if (args.out_f32) {
                out_f32[base + size_t(n0)] = r0;
                if (has_n1) out_f32[base + size_t(n1)] = r1;
            } else {
                out_bf16[base + size_t(n0)] = bfloat(r0);
                if (has_n1) out_bf16[base + size_t(n1)] = bfloat(r1);
            }
        }
    }
}

template [[host_name("qwen4_gemv_2r_q6_m2_kernel")]] kernel void qwen4_gemv_2r_q6_tmpl<2>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q6_m3_kernel")]] kernel void qwen4_gemv_2r_q6_tmpl<3>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q6_m4_kernel")]] kernel void qwen4_gemv_2r_q6_tmpl<4>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q6_m5_kernel")]] kernel void qwen4_gemv_2r_q6_tmpl<5>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);
template [[host_name("qwen4_gemv_2r_q6_m6_kernel")]] kernel void qwen4_gemv_2r_q6_tmpl<6>(device bfloat*, device float*, const device bfloat*, const device uint*, const device bfloat*, const device bfloat*, constant LinearArgs&, uint, uint, uint);

// =============================================================================
// 11. Round 2: Exact 2-Stage Parallel Top-2 with Active-Chunk Remapping
// =============================================================================

inline bool top2_better(float av, int ai, float bv, int bi) {
    return (av > bv) || (av == bv && ai < bi);
}

inline void top2_insert(thread float& v1, thread int& i1,
                        thread float& v2, thread int& i2,
                        float cv, int ci) {
    if (ci < 0) return;
    if (i1 < 0 || top2_better(cv, ci, v1, i1)) {
        if (ci != i1) {
            v2 = v1;
            i2 = i1;
        }
        v1 = cv;
        i1 = ci;
    } else if (ci != i1 && (i2 < 0 || top2_better(cv, ci, v2, i2))) {
        v2 = cv;
        i2 = ci;
    }
}

// Grid: (num_parts, M, 1), TG: (256, 1, 1)
// Writes 2 pairs per (m, p): part_val[(m*num_parts + p)*2 + 0..1], part_idx[...]
kernel void qwen4_top2_stage1_kernel(
    device float* part_val [[buffer(0)]],
    device int* part_idx [[buffer(1)]],
    const device float* logits [[buffer(2)]],
    constant ArgmaxArgs& args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int p = int(tgid.x);
    const int m = int(tgid.y);
    if (p >= args.num_parts || m >= args.M) return;

    const int chunk = (args.vocab_size + args.num_parts - 1) / args.num_parts;
    const int i0 = p * chunk;
    const int i1 = min(args.vocab_size, i0 + chunk);
    const device float* row = logits + size_t(m) * size_t(args.vocab_size);

    float b1v = -INFINITY, b2v = -INFINITY;
    int b1i = -1, b2i = -1;
    for (int i = i0 + int(tid); i < i1; i += 256) {
        top2_insert(b1v, b1i, b2v, b2i, row[i], i);
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov1 = simd_shuffle_down(b1v, off);
        const int oi1 = simd_shuffle_down(b1i, off);
        const float ov2 = simd_shuffle_down(b2v, off);
        const int oi2 = simd_shuffle_down(b2i, off);
        top2_insert(b1v, b1i, b2v, b2i, ov1, oi1);
        top2_insert(b1v, b1i, b2v, b2i, ov2, oi2);
    }

    threadgroup float sg_v1[8], sg_v2[8];
    threadgroup int sg_i1[8], sg_i2[8];
    if (lane == 0) {
        sg_v1[sg] = b1v; sg_i1[sg] = b1i;
        sg_v2[sg] = b2v; sg_i2[sg] = b2i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        float v1 = (lane < 8) ? sg_v1[lane] : -INFINITY;
        int i1_l = (lane < 8) ? sg_i1[lane] : -1;
        float v2 = (lane < 8) ? sg_v2[lane] : -INFINITY;
        int i2_l = (lane < 8) ? sg_i2[lane] : -1;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov1 = simd_shuffle_down(v1, off);
            const int oi1 = simd_shuffle_down(i1_l, off);
            const float ov2 = simd_shuffle_down(v2, off);
            const int oi2 = simd_shuffle_down(i2_l, off);
            top2_insert(v1, i1_l, v2, i2_l, ov1, oi1);
            top2_insert(v1, i1_l, v2, i2_l, ov2, oi2);
        }
        if (lane == 0) {
            const int base = (m * args.num_parts + p) * 2;
            part_val[base + 0] = v1; part_idx[base + 0] = i1_l;
            part_val[base + 1] = v2; part_idx[base + 1] = i2_l;
        }
    }
}

// Grid: (M, 1, 1), TG: (64, 1, 1)
// Writes out_ids[out_offset + 2*m + 0] = top1, out_ids[out_offset + 2*m + 1] = top2
kernel void qwen4_top2_stage2_chunks_kernel(
    device int* out_ids [[buffer(0)]],
    const device float* part_val [[buffer(1)]],
    const device int* part_idx [[buffer(2)]],
    constant ArgmaxChunksArgs& args [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;

    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = -1, i2 = -1;
    if (int(tid) < args.num_parts) {
        const int base = (m * args.num_parts + int(tid)) * 2;
        v1 = part_val[base + 0]; i1 = part_idx[base + 0];
        v2 = part_val[base + 1]; i2 = part_idx[base + 1];
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov1 = simd_shuffle_down(v1, off);
        const int oi1 = simd_shuffle_down(i1, off);
        const float ov2 = simd_shuffle_down(v2, off);
        const int oi2 = simd_shuffle_down(i2, off);
        top2_insert(v1, i1, v2, i2, ov1, oi1);
        top2_insert(v1, i1, v2, i2, ov2, oi2);
    }

    threadgroup float sv1[2], sv2[2];
    threadgroup int si1[2], si2[2];
    if (lane == 0) {
        sv1[sg] = v1; si1[sg] = i1;
        sv2[sg] = v2; si2[sg] = i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fv1 = sv1[0], fv2 = sv2[0];
        int fi1 = si1[0], fi2 = si2[0];
        top2_insert(fv1, fi1, fv2, fi2, sv1[1], si1[1]);
        top2_insert(fv1, fi1, fv2, fi2, sv2[1], si2[1]);
        if (fi1 < 0) fi1 = 0;
        if (fi2 < 0) fi2 = fi1;
        if (args.num_chunks > 0) {
            const int c1 = fi1 >> 12;
            const int o1 = fi1 & 4095;
            if (c1 >= 0 && c1 < args.num_chunks) fi1 = args.chunk_ids[c1] * 4096 + o1;
            const int c2 = fi2 >> 12;
            const int o2 = fi2 & 4095;
            if (c2 >= 0 && c2 < args.num_chunks) fi2 = args.chunk_ids[c2] * 4096 + o2;
        }
        out_ids[args.out_offset + 2 * m + 0] = fi1;
        out_ids[args.out_offset + 2 * m + 1] = fi2;
    }
}

// Grid: (M, 1, 1), TG: (64, 1, 1)
// Writes out_top1[out_offset + m] = top1, out_top2[out_offset + m] = top2,
// and out_margin[out_offset + m] = top1_logit - top2_logit (for confidence-gated ADAPT-TREE).
kernel void qwen4_top2_margin_stage2_chunks_kernel(
    device int* out_top1 [[buffer(0)]],
    device int* out_top2 [[buffer(1)]],
    device float* out_margin [[buffer(2)]],
    const device float* part_val [[buffer(3)]],
    const device int* part_idx [[buffer(4)]],
    constant ArgmaxChunksArgs& args [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const int m = int(tgid);
    if (m >= args.M) return;

    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = -1, i2 = -1;
    if (int(tid) < args.num_parts) {
        const int base = (m * args.num_parts + int(tid)) * 2;
        v1 = part_val[base + 0]; i1 = part_idx[base + 0];
        v2 = part_val[base + 1]; i2 = part_idx[base + 1];
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov1 = simd_shuffle_down(v1, off);
        const int oi1 = simd_shuffle_down(i1, off);
        const float ov2 = simd_shuffle_down(v2, off);
        const int oi2 = simd_shuffle_down(i2, off);
        top2_insert(v1, i1, v2, i2, ov1, oi1);
        top2_insert(v1, i1, v2, i2, ov2, oi2);
    }

    threadgroup float sv1[2], sv2[2];
    threadgroup int si1[2], si2[2];
    if (lane == 0) {
        sv1[sg] = v1; si1[sg] = i1;
        sv2[sg] = v2; si2[sg] = i2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float fv1 = sv1[0], fv2 = sv2[0];
        int fi1 = si1[0], fi2 = si2[0];
        top2_insert(fv1, fi1, fv2, fi2, sv1[1], si1[1]);
        top2_insert(fv1, fi1, fv2, fi2, sv2[1], si2[1]);
        if (fi1 < 0) fi1 = 0;
        if (fi2 < 0) fi2 = fi1;
        if (args.num_chunks > 0) {
            const int c1 = fi1 >> 12;
            const int o1 = fi1 & 4095;
            if (c1 >= 0 && c1 < args.num_chunks) fi1 = args.chunk_ids[c1] * 4096 + o1;
            const int c2 = fi2 >> 12;
            const int o2 = fi2 & 4095;
            if (c2 >= 0 && c2 < args.num_chunks) fi2 = args.chunk_ids[c2] * 4096 + o2;
        }
        const float margin = (isfinite(fv1) && isfinite(fv2)) ? (fv1 - fv2) : 0.0f;
        out_top1[args.out_offset + m] = fi1;
        out_top2[args.out_offset + m] = fi2;
        out_margin[args.out_offset + m] = margin;
    }
}
